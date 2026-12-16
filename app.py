"""Gradio inference app for Ball Python Morph Identifier + v4 Same-Clutch Differential Screener.

Features:
  - Tab 1 (Identify Single Snake): v4 ConvNeXt-Large multi-label morph identifier
    (base head with flip TTA + val-recalibrated thresholds & Platt Bayesian calibration),
    optional extra head/belly angles, and optional Sire & Dam Mendelian filtering.
  - Tab 2 (Clutch Screening, 2–10 Hatchlings): v4 `ClutchDifferentialNet` jointly
    encodes 2–10 sibling hatchlings through a trained Residual Cross-Sibling Transformer
    to cancel shared clutch lighting/background/base-combo effects, then applies exact
    Mendelian genetics + calibrated Bayesian triage to rank the top 1–2 extra-gene /
    anomaly candidates before lab shed sequencing, with a calibrated Null-Clutch check.

Supports Hugging Face ZeroGPU, dedicated CUDA GPUs, and CPU execution seamlessly.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class _DummySpaces:
    @staticmethod
    def GPU(duration: int = 60):
        def _wrap(fn):
            return fn

        return _wrap


# Must be imported before torch on Hugging Face ZeroGPU Spaces
try:
    import spaces
except ImportError:
    spaces = _DummySpaces()

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from src.mendelian import (
    INCOMPLETE_DOM_SUPER_ELIGIBLE,
    RECESSIVE_MORPHS,
    SUBTLE_STACK_MORPHS,
    apply_mendelian_bayes,
    compute_mendelian_offspring_priors,
    load_calibration,
    screen_clutch,
)
from src.model import load_model_from_checkpoint
from src.transforms import get_eval_transform, predict_probs_tta
from v4.model import ClutchDifferentialNet, load_v4_checkpoint

USE_OPTIMIZED_THRESHOLD = True
TTA_MODE_ENV = os.getenv("TTA_MODE")

REPO_ID = os.getenv("HF_REPO_ID", "samfhy/morphmarket_model")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "v4_clutch_diff_best.pt")
THRESHOLDS_FILENAME = os.getenv("THRESHOLDS_FILENAME", "v4_clutch_diff_thresholds.json")
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH")
LOCAL_THRESHOLDS_PATH = os.getenv("LOCAL_THRESHOLDS_PATH")
LOCAL_CALIBRATION_PATH = os.getenv("LOCAL_CALIBRATION_PATH")

hf_token = os.getenv("HF_TOKEN") or os.getenv("HF_token")

model_path = LOCAL_MODEL_PATH or hf_hub_download(
    repo_id=REPO_ID, filename=MODEL_FILENAME, token=hf_token
)
thresholds_path = LOCAL_THRESHOLDS_PATH or hf_hub_download(
    repo_id=REPO_ID, filename=THRESHOLDS_FILENAME, token=hf_token
)


def _load_any_model(path: str) -> tuple[torch.nn.Module, dict[str, Any], bool]:
    """Load v4 ClutchDifferentialNet or v3/legacy MorphClassifier on CPU for ZeroGPU startup."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    is_v4 = (
        isinstance(ckpt, dict)
        and (
            int(ckpt.get("format_version", 0)) == 4
            or any(k.startswith("clutch_head.") for k in ckpt.get("model_state_dict", {}))
        )
    )
    del ckpt
    if is_v4:
        m, meta_dict = load_v4_checkpoint(path, device="cpu", use_ema=False)
        return m, meta_dict, True
    m, meta_dict = load_model_from_checkpoint(path, device="cpu", weights="auto")
    return m, meta_dict, False


# Load weights on CPU at module scope so ZeroGPU's CPU-only main process never
# initializes CUDA during startup. Inside @spaces.GPU handlers, the model moves
# to the active GPU device once per worker.
model, meta, IS_V4 = _load_any_model(model_path)
labels: list[str] = list(meta["labels"])

with open(thresholds_path, "r", encoding="utf-8") as f:
    optimal_thresholds: dict[str, float] = json.load(f)

_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_CAL_PATH = str(
    _REPO_ROOT / "src" / ("v4_calibration.json" if IS_V4 else "v3_calibration.json")
)
calibration = load_calibration(LOCAL_CALIBRATION_PATH or _DEFAULT_CAL_PATH) or load_calibration()
CAL_BASE = calibration.get("base", calibration) if calibration else None
CAL_CLUTCH = calibration.get("clutch", calibration) if calibration else None
PRIOR_WEIGHT = float(calibration.get("recommended_prior_weight", 0.75)) if calibration else 0.75
CLUTCH_PRIOR_WEIGHT = float(calibration.get("clutch_prior_weight", 0.65 if IS_V4 else PRIOR_WEIGHT)) if calibration else 0.65
LLR_SCALE = float(calibration.get("recommended_llr_scale", 1.0)) if calibration else 1.0
STRONG_SPREAD_THRESH = 4.0 if IS_V4 else 2.5
MODERATE_SPREAD_THRESH = 2.2 if IS_V4 else 1.2

eval_transform = get_eval_transform(
    image_size=meta["image_size"],
    mean=meta["norm_mean"],
    std=meta["norm_std"],
    crop_mode=meta["crop_mode"],
)

VISUAL_MORPH_CHOICES = sorted(m for m in labels if m != "Normal")
RECESSIVE_CHOICES = sorted(m for m in RECESSIVE_MORPHS if m in labels)
SUPER_CHOICES = sorted(m for m in INCOMPLETE_DOM_SUPER_ELIGIBLE if m in labels)


def _extract_file_path(fobj: Any) -> str | None:
    if isinstance(fobj, str):
        return fobj
    if isinstance(fobj, dict):
        return fobj.get("path") or fobj.get("name")
    return getattr(fobj, "name", None)


def _encode_batch_tta(
    images: list[Image.Image],
) -> tuple[torch.Tensor | None, torch.Tensor | None, np.ndarray]:
    """Run batched inference with TTA on GPU/CPU.

    Returns:
      - feats_tta: (N, C) float32 tensor on active device (None for v3/legacy)
      - z_base_tta: (N, K) float32 tensor on active device (None for v3/legacy)
      - probs_base: (N, K) float32 numpy array of single-snake probabilities
    """
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device != run_device:
        model.to(run_device)

    tta_mode = TTA_MODE_ENV or ("hvflip" if run_device.type == "cuda" else "hflip")
    batch = torch.stack([eval_transform(im) for im in images], dim=0).to(
        run_device, non_blocking=(run_device.type == "cuda")
    )

    with torch.inference_mode():
        if not IS_V4 or not isinstance(model, ClutchDifferentialNet):
            if run_device.type == "cuda":
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast("cuda", dtype=amp_dtype):
                    _, probs = predict_probs_tta(model, batch, tta_mode=tta_mode)
            else:
                _, probs = predict_probs_tta(model, batch, tta_mode=tta_mode)
            return None, None, probs.float().cpu().numpy()

        # v4 ClutchDifferentialNet: collect flip-averaged features + base logits
        def _fwd(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if run_device.type == "cuda":
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast("cuda", dtype=amp_dtype):
                    f_out, z_out = model.encode_images(x_in)
            else:
                f_out, z_out = model.encode_images(x_in)
            return f_out.float(), z_out.float()

        views = [batch]
        if tta_mode == "hflip":
            views.append(torch.flip(batch, dims=[3]))
        elif tta_mode == "hvflip":
            views.extend([
                torch.flip(batch, dims=[3]),
                torch.flip(batch, dims=[2]),
                torch.flip(batch, dims=[2, 3]),
            ])
        elif tta_mode != "none":
            raise ValueError(f"Unknown tta_mode '{tta_mode}'")

        feats_acc: torch.Tensor | None = None
        zb_acc: torch.Tensor | None = None
        pb_acc: torch.Tensor | None = None
        inv_n = 1.0 / len(views)
        for v in views:
            fv, zv = _fwd(v)
            pv = torch.sigmoid(zv)
            feats_acc = fv * inv_n if feats_acc is None else feats_acc + fv * inv_n
            zb_acc = zv * inv_n if zb_acc is None else zb_acc + zv * inv_n
            pb_acc = pv * inv_n if pb_acc is None else pb_acc + pv * inv_n

        assert feats_acc is not None and zb_acc is not None and pb_acc is not None
        return feats_acc, zb_acc, pb_acc.cpu().numpy()


def _run_clutch_probs(images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode N sibling hatchlings and run v4's Cross-Sibling Residual Transformer."""
    feats_tta, z_base_tta, probs_base = _encode_batch_tta(images)
    if not IS_V4 or not isinstance(model, ClutchDifferentialNet) or feats_tta is None or z_base_tta is None:
        return probs_base, None

    with torch.inference_mode():
        clutch_mask = torch.ones((1, len(images)), dtype=torch.bool, device=feats_tta.device)
        z_final, _, delta_z = model.forward_clutch_features(
            feats_tta.unsqueeze(0), z_base_tta.unsqueeze(0), clutch_mask
        )
        probs_final = torch.sigmoid(z_final[0]).float().cpu().numpy()
        delta_z_np = delta_z[0].float().cpu().numpy()
    return probs_final, delta_z_np


def _format_single_mendelian_md(
    mendelian: dict[str, Any],
    post_probs: np.ndarray,
    raw_probs: np.ndarray,
) -> str:
    lbl_to_i = {m: i for i, m in enumerate(labels)}
    lines: list[str] = ["### Mendelian Parent-Calibrated Breakdown"]

    if mendelian["warnings"]:
        for w in mendelian["warnings"]:
            lines.append(f"> **Note:** {w}")
        lines.append("")

    if mendelian["guaranteed"]:
        lines.append(f"- **Guaranteed by parents (100%):** {', '.join(mendelian['guaranteed'])}")

    if mendelian["segregating"]:
        lines.append("")
        lines.append("| Candidate Morph | Mendelian Prior | Bayesian Posterior | Status |")
        lines.append("|---|---:|---:|---|")
        seg_rows = sorted(
            mendelian["segregating"],
            key=lambda m: -float(post_probs[lbl_to_i[m]]),
        )
        for m in seg_rows:
            i = lbl_to_i[m]
            pr = mendelian["priors"][m]
            po = float(post_probs[i])
            if po >= 0.80:
                status = "Likely present"
            elif po >= 0.50:
                status = "Moderately likely"
            elif po >= 0.25:
                status = "Uncertain / subtle"
            else:
                status = "Likely absent"
            if m in SUBTLE_STACK_MORPHS and 0.20 <= po <= 0.85:
                status += " *(subtle — belly/head angle or shed test helps)*"
            lines.append(f"| {m} | {pr * 100:.0f}% | {po * 100:.1f}% | {status} |")
    elif not mendelian["guaranteed"]:
        lines.append(f"- Both parents are wild-type (`Normal`) across the {len(labels)} tracked morphs.")

    if mendelian["possible_hets"]:
        het_notes = []
        for m, hprob in sorted(mendelian["possible_hets"].items()):
            if float(post_probs[lbl_to_i[m]]) < 0.50:
                het_notes.append(f"**{hprob * 100:.0f}% Het {m}**")
        if het_notes:
            lines.append("")
            lines.append(
                "- **Possible silent recessive carriers** *(not visible in photos — requires shed DNA test)*: "
                + ", ".join(het_notes)
            )

    n_elim = len(mendelian["impossible"])
    engine_lbl = "v4 ConvNeXt-Large" if IS_V4 else "v3 ConvNeXt-Large"
    lines.append(
        f"\n*Powered by {engine_lbl} + exact Mendelian inheritance & Platt Bayesian calibration "
        f"({n_elim} biologically impossible morphs filtered out).* "
    )
    return "\n".join(lines)


@spaces.GPU(duration=30)
def predict_single(
    img: Image.Image | None,
    extra_files: list | None = None,
    sire_visual: list[str] | None = None,
    sire_hets: list[str] | None = None,
    sire_supers: list[str] | None = None,
    dam_visual: list[str] | None = None,
    dam_hets: list[str] | None = None,
    dam_supers: list[str] | None = None,
) -> tuple[dict[str, float], str]:
    images: list[Image.Image] = []
    if img is not None:
        images.append(img.convert("RGB"))
    if extra_files:
        for fobj in extra_files:
            path = _extract_file_path(fobj)
            if path and os.path.exists(path):
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
    if not images:
        return {}, "Upload a photo to run morph identification."

    _, _, probs_batch = _encode_batch_tta(images)
    # Average probabilities across all uploaded angles of the same snake
    mean_probs = probs_batch.mean(axis=0)

    has_parents = any([
        sire_visual, sire_hets, sire_supers,
        dam_visual, dam_hets, dam_supers,
    ])

    if not has_parents:
        prediction_dict: dict[str, float] = {}
        for i, label in enumerate(labels):
            thresh = optimal_thresholds.get(label, 0.5) if USE_OPTIMIZED_THRESHOLD else 0.5
            if float(mean_probs[i]) >= thresh:
                prediction_dict[label] = float(mean_probs[i])
        engine_lbl = "**v4 ConvNeXt-Large**" if IS_V4 else "**v3 ConvNeXt-Large**"
        note = (
            f"Ran {engine_lbl} **blind mode** across all {len(labels)} morphs ({len(images)} photo(s)). "
            "Tip: expand **Optional: Sire & Dam Morphs** on the left to eliminate impossible genes "
            "and boost accuracy on subtle or allelic-twin morphs."
        )
        return prediction_dict, note

    mendelian = compute_mendelian_offspring_priors(
        labels=labels,
        sire_visual=sire_visual or (),
        sire_hets=sire_hets or (),
        sire_supers=sire_supers or (),
        dam_visual=dam_visual or (),
        dam_hets=dam_hets or (),
        dam_supers=dam_supers or (),
    )
    bayes = apply_mendelian_bayes(
        mean_probs,
        labels=labels,
        mendelian=mendelian,
        calibration=CAL_BASE,
        llr_scale=LLR_SCALE,
        prior_weight=PRIOR_WEIGHT,
        enable_twin_transfer=False,
    )
    post = bayes["posterior_probs"]

    prediction_dict = {}
    for i, label in enumerate(labels):
        if label == "Normal":
            continue
        if float(post[i]) >= 0.50:
            prediction_dict[label] = float(post[i])

    if not prediction_dict and "Normal" in labels:
        ni = labels.index("Normal")
        if mendelian["priors"]["Normal"] > 1e-9:
            prediction_dict["Normal"] = float(post[ni])

    if not prediction_dict:
        poss = [(labels[i], float(post[i])) for i in range(len(labels)) if mendelian["priors"][labels[i]] > 1e-9]
        poss.sort(key=lambda x: -x[1])
        for lbl, val in poss[:3]:
            prediction_dict[lbl] = val

    md = _format_single_mendelian_md(mendelian, post, mean_probs)
    return prediction_dict, md


@spaces.GPU(duration=60)
def predict_clutch(
    clutch_files: list | None,
    sire_visual: list[str] | None = None,
    sire_hets: list[str] | None = None,
    sire_supers: list[str] | None = None,
    dam_visual: list[str] | None = None,
    dam_hets: list[str] | None = None,
    dam_supers: list[str] | None = None,
) -> tuple[str, list[tuple[Image.Image, str]], pd.DataFrame, pd.DataFrame]:
    empty_babies = pd.DataFrame(columns=[
        "Rank", "Hatchling", "Likely Morphs (>=50%)", "Expected # Genes",
        "Top Standout vs. Siblings", "Uncertain / Check", "Triage Score",
    ])
    empty_genes = pd.DataFrame(columns=[
        "Candidate Morph", "Mendelian Prior", "Expected Count", "Called >=50%",
        "Max Posterior", "Min Posterior", "Sibling LLR Spread", "Top Hatchling", "Note",
    ])

    if not clutch_files:
        return "Upload **2 to 10** hatchling photos (1 photo per baby in the clutch) to run screening.", [], empty_babies, empty_genes

    images: list[Image.Image] = []
    names: list[str] = []
    for idx_f, fobj in enumerate(clutch_files, 1):
        path = _extract_file_path(fobj)
        if path and os.path.exists(path):
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
            names.append(os.path.basename(path) or f"Hatchling {idx_f}")

    if len(images) < 2:
        return (
            f"Only **{len(images)}** valid photo found. Clutch screening requires **at least 2 hatchlings** (up to 10).",
            [],
            empty_babies,
            empty_genes,
        )
    if len(images) > 10:
        images = images[:10]
        names = names[:10]
        trunc_note = "> **Note:** More than 10 photos were uploaded — screening the first 10 hatchlings.\n\n"
    else:
        trunc_note = ""

    probs_mat, delta_z_mat = _run_clutch_probs(images)

    has_parents = any([
        sire_visual, sire_hets, sire_supers,
        dam_visual, dam_hets, dam_supers,
    ])
    mendelian = compute_mendelian_offspring_priors(
        labels=labels,
        sire_visual=sire_visual or (),
        sire_hets=sire_hets or (),
        sire_supers=sire_supers or (),
        dam_visual=dam_visual or (),
        dam_hets=dam_hets or (),
        dam_supers=dam_supers or (),
    )
    if not has_parents:
        mendelian = {
            "priors": {m: 0.5 for m in labels},
            "guaranteed": [],
            "segregating": [],
            "impossible": [],
            "possible_hets": {},
            "warnings": [
                f"No Sire/Dam morphs were entered — running unguided across all {len(labels)} morphs. "
                "Entering confirmed parent morphs improves Top-2 clutch screening recall by +10 to +12 points."
            ],
        }

    result = screen_clutch(
        baby_names=names,
        raw_probs_matrix=probs_mat,
        labels=labels,
        mendelian=mendelian,
        calibration=CAL_CLUTCH,
        llr_scale=LLR_SCALE,
        prior_weight=CLUTCH_PRIOR_WEIGHT if has_parents else 0.0,
        enable_twin_transfer=False,
        strong_spread_thresh=STRONG_SPREAD_THRESH,
        moderate_spread_thresh=MODERATE_SPREAD_THRESH,
    )

    engine_tag = "v4 Same-Clutch Differential Transformer (`ClutchDifferentialNet`)" if (IS_V4 and delta_z_mat is not None) else "v3 ConvNeXt-Large"
    verdict_lines = [trunc_note + f"### Clutch Triage Summary ({result['n_babies']} Hatchlings — {engine_tag})"]
    verdict_lines.append(f"**{result['clutch_verdict']}**")
    if result["guaranteed_morphs"]:
        verdict_lines.append(f"- **Guaranteed in every baby (100%):** {', '.join(result['guaranteed_morphs'])}")
    if result["segregating_morphs"]:
        verdict_lines.append(f"- **Segregating candidate genes checked:** {', '.join(result['segregating_morphs'])}")
    if result["possible_hets"]:
        het_txt = ", ".join(f"{p * 100:.0f}% Het {m}" for m, p in sorted(result["possible_hets"].items()))
        verdict_lines.append(f"- **Possible silent hets (among non-visuals, shed test only):** {het_txt}")
    for w in result["warnings"]:
        verdict_lines.append(f"> **Note:** {w}")

    gallery_items: list[tuple[Image.Image, str]] = []
    baby_table_rows = []
    for row in result["ranked_babies"]:
        bi = row["baby_idx"]
        standout_txt = "; ".join(row["standout_details"]) if row["standout_details"] else (
            f"{row['top_standout_gene']} ({row['top_standout_excess_llr']:+.1f} LLR)" if row["top_standout_gene"] else "—"
        )
        uncertain_txt = ", ".join(row["uncertain_details"]) if row["uncertain_details"] else "—"
        tag = (
            "TOP LAB PICK"
            if row["rank"] <= min(2, result["n_babies"] - 1) and result["max_llr_spread"] >= MODERATE_SPREAD_THRESH
            else f"Rank #{row['rank']}"
        )
        caption = f"#{row['rank']} ({tag}) | {row['baby_name']} | {row['called_str']} | Score {row['triage_score']:.2f}"
        gallery_items.append((images[bi], caption))
        baby_table_rows.append({
            "Rank": row["rank"],
            "Hatchling": row["baby_name"],
            "Likely Morphs (>=50%)": row["called_str"],
            "Expected # Genes": row["expected_total_genes"],
            "Top Standout vs. Siblings": standout_txt,
            "Uncertain / Check": uncertain_txt,
            "Triage Score": row["triage_score"],
        })

    gene_table_rows = []
    for g in result["gene_summaries"]:
        if not has_parents and g["max_posterior"] < 0.25 and g["llr_spread"] < MODERATE_SPREAD_THRESH:
            continue
        note = "Subtle in 3–5 gene stacks (belly/head shot or shed test helps)" if g["is_subtle_in_stacks"] else ""
        gene_table_rows.append({
            "Candidate Morph": g["morph"],
            "Mendelian Prior": f"{g['mendelian_prior'] * 100:.0f}%" if g["mendelian_prior"] is not None else "—",
            "Expected Count": f"{g['expected_in_clutch']:.1f} / {result['n_babies']}" if g["expected_in_clutch"] is not None else "—",
            "Called >=50%": g["called_ge_50pct"],
            "Max Posterior": f"{g['max_posterior'] * 100:.1f}%",
            "Min Posterior": f"{g['min_posterior'] * 100:.1f}%",
            "Sibling LLR Spread": g["llr_spread"],
            "Top Hatchling": g["top_baby"],
            "Note": note,
        })

    return (
        "\n".join(verdict_lines),
        gallery_items,
        pd.DataFrame(baby_table_rows) if baby_table_rows else empty_babies,
        pd.DataFrame(gene_table_rows) if gene_table_rows else empty_genes,
    )


def _parent_selector_block(prefix: str):
    """Reusable Sire & Dam multi-select inputs."""
    with gr.Row():
        with gr.Column():
            sire_v = gr.Dropdown(
                choices=VISUAL_MORPH_CHOICES,
                multiselect=True,
                label=f"{prefix}Sire (Male) — Visual Morphs",
                info="Leave empty if Normal / wild-type. Pick 'Super Pastel' directly if homozygous Pastel.",
            )
            sire_h = gr.Dropdown(
                choices=RECESSIVE_CHOICES,
                multiselect=True,
                label=f"{prefix}Sire — Het Recessives (optional)",
            )
        with gr.Column():
            dam_v = gr.Dropdown(
                choices=VISUAL_MORPH_CHOICES,
                multiselect=True,
                label=f"{prefix}Dam (Female) — Visual Morphs",
                info="Leave empty if Normal / wild-type.",
            )
            dam_h = gr.Dropdown(
                choices=RECESSIVE_CHOICES,
                multiselect=True,
                label=f"{prefix}Dam — Het Recessives (optional)",
            )
    with gr.Accordion("Advanced: Homozygous (Super) incomplete-dominant parent genes", open=False):
        with gr.Row():
            sire_s = gr.Dropdown(
                choices=SUPER_CHOICES,
                multiselect=True,
                label="Sire Homozygous (Super) Morphs",
                info="Passes this morph to 100% of offspring (e.g., Ivory = Yellow Belly).",
            )
            dam_s = gr.Dropdown(
                choices=SUPER_CHOICES,
                multiselect=True,
                label="Dam Homozygous (Super) Morphs",
            )
    return sire_v, sire_h, sire_s, dam_v, dam_h, dam_s


morph_list_md = ", ".join(sorted(labels))
example_rows = [
    ["enchi_albino_clown.png"],
    ["mojave_ghi.png"],
    ["hypo_banana_pastel_enchi.png"],
    ["yb_pastel_gravel.png"],
    ["ivory.png"],
]
existing_examples = [row for row in example_rows if os.path.exists(row[0])]
_MODEL_DESC = (
    "**v4 Same-Clutch Differential (`ClutchDifferentialNet` — ConvNeXt-Large + Cross-Sibling Transformer)**"
    if IS_V4
    else "**v3 ConvNeXt-Large**"
)

with gr.Blocks(title="Ball Python Morph Identifier & v4 Clutch Screener") as demo:
    gr.Markdown("# Ball Python Morph Identifier & v4 Clutch Screener")
    gr.Markdown(
        f"Identify ball python morphs from photos with our {_MODEL_DESC} model, "
        "optionally guided by **confirmed Sire & Dam Mendelian genetics**, or screen an entire "
        "**2–10 hatchling clutch** jointly across siblings to prioritize which babies to send for lab shed sequencing."
    )

    with gr.Accordion(f"Click here to show all {len(labels)} identifiable morphs", open=False):
        gr.Markdown(morph_list_md)

    with gr.Tabs():
        # -------------------- TAB 1: SINGLE SNAKE --------------------
        with gr.Tab("Identify Single Snake"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="Upload/Paste Main Image")
                    with gr.Accordion("Optional: add extra angles (head / belly)", open=False):
                        extra_input = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="Additional photos of the same snake",
                        )
                    with gr.Accordion("Optional: Sire & Dam Morphs (Mendelian Filter & Calibration)", open=False):
                        gr.Markdown(
                            "Enter the confirmed parent pairing to eliminate biologically impossible morphs "
                            "and apply Bayesian Mendelian prior calibration (especially helpful for allelic twins "
                            "like **Butter/Lesser**, **Fire/Vanilla**, **Black Pastel/Cinnamon**, and **YB/Gravel/Asphalt**)."
                        )
                        s1_sv, s1_sh, s1_ss, s1_dv, s1_dh, s1_ds = _parent_selector_block("")
                    if existing_examples:
                        gr.Examples(examples=existing_examples, inputs=[img_input])
                    predict_btn = gr.Button("Identify Morphs", variant="primary")

                with gr.Column(scale=1):
                    label_output = gr.Label(label="Predicted Morphs")
                    single_md_output = gr.Markdown("")

            predict_btn.click(
                fn=predict_single,
                inputs=[img_input, extra_input, s1_sv, s1_sh, s1_ss, s1_dv, s1_dh, s1_ds],
                outputs=[label_output, single_md_output],
            )

        # -------------------- TAB 2: CLUTCH SCREENING (2-10 HATCHLINGS) --------------------
        with gr.Tab("Clutch Screening (2–10 Hatchlings)"):
            gr.Markdown(
                "### Early Screening Before Lab Shed Sequencing (v4 Cross-Sibling Transformer)\n"
                "Upload **2 to 10 hatchling photos** (1 photo per baby from the same clutch, ideally under similar lighting) "
                "and enter the confirmed **Sire & Dam morphs**. The v4 Cross-Sibling Transformer compares siblings directly "
                "against their clutch baseline to cancel lighting/background variation and ranks the strongest extra-gene "
                "candidates so you can prioritize which 1–2 sheds to send to a lab."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    clutch_files_in = gr.File(
                        file_count="multiple",
                        file_types=["image"],
                        label="Upload 2–10 Hatchling Photos (1 photo per baby in the clutch)",
                    )
                    c_sv, c_sh, c_ss, c_dv, c_dh, c_ds = _parent_selector_block("")
                    screen_btn = gr.Button("Screen Clutch for Lab Priority", variant="primary")

                with gr.Column(scale=1):
                    clutch_verdict_md = gr.Markdown("")
                    clutch_gallery = gr.Gallery(
                        label="Hatchlings Ranked by Lab-Sequencing Priority (#1 = Top Candidate)",
                        columns=3,
                        height="auto",
                        object_fit="contain",
                    )

            clutch_babies_df = gr.Dataframe(
                label="Per-Hatchling Triage Breakdown",
                interactive=False,
                wrap=True,
            )
            clutch_genes_df = gr.Dataframe(
                label="Per-Gene Clutch Summary (Expected Mendelian Count vs. Observed Spread)",
                interactive=False,
                wrap=True,
            )

            screen_btn.click(
                fn=predict_clutch,
                inputs=[clutch_files_in, c_sv, c_sh, c_ss, c_dv, c_dh, c_ds],
                outputs=[clutch_verdict_md, clutch_gallery, clutch_babies_df, clutch_genes_df],
            )

if __name__ == "__main__":
    demo.launch()
