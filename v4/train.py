#!/usr/bin/env python
"""Two-Stage Training & Real-Clutch Evaluation Pipeline for v4 (`ClutchDifferentialNet`).

Stage A (Frozen v3 ConvNeXt-Large Backbone):
  Trains the zero-initialized Residual Cross-Sibling Transformer (`clutch_head`) and
  gently adapts the base linear head on whole-clutch batches with BiRefNet background
  randomization.

Stage B (Gentle Full-Network Fine-Tuning with LLRD + L2-SP + EMA):
  Unfreezes the ConvNeXt-Large backbone with layer-wise LR decay, gradient checkpointing,
  L2-SP proximity anchoring to v3 weights (preventing forgetting on rare morphs), and
  exponential moving average (EMA) weight tracking.

Evaluates after EVERY epoch directly on the held-out seller-disjoint `val` split (240
v3-unseen-seller clutches) using the exact real-clutch metrics from `v4/eval_real_clutches.py`,
and runs a full final `gold_test` + `rgi_confirmed` evaluation when training completes.

Usage (local smoke test):
    .venv\\Scripts\\python.exe v4\\train.py --out-dir results/v4_smoke --stage1-epochs 1 --stage2-epochs 1 --max-steps-per-epoch 12

Usage (full Colab training):
    python v4/train.py --data-root /content/data/lineage_1024 --v3-ckpt /content/data/v3_convnext_large_best.pt --out-dir /content/drive/MyDrive/bp_runs/v4
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.model import _assign_backbone_stage_id, _is_no_decay
from v4.dataset import (
    ClutchTrainDataset,
    EvalImageDataset,
    build_clutch_records,
    collate_clutches,
    load_masks_for_ids,
    normalize_visual_traits,
)
from v4.eval_real_clutches import eval_multilabel_classification, eval_real_clutch_screening, l2_norm
from v4.losses import ClutchDifferentialLoss, L2SPAnchor, masked_to_raw_distill_loss
from v4.model import VIEW_TO_ID, ClutchDifferentialNet, build_v4_from_v3_checkpoint


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(src.detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(src)


def build_v4_param_groups(
    model: ClutchDifferentialNet,
    backbone_lr: float,
    base_head_lr: float,
    clutch_head_lr: float,
    weight_decay: float = 0.01,
    layer_decay: float = 0.75,
) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[torch.Tensor]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if _is_no_decay(name, p) else weight_decay
        if name.startswith(("clutch_head.", "view_pooler.")):
            lr = clutch_head_lr
        elif name.startswith("base_model.head."):
            lr = base_head_lr
        else:
            sub = name.removeprefix("base_model.backbone.")
            stage_id, max_stage = _assign_backbone_stage_id(sub)
            lr = backbone_lr * (layer_decay ** (max_stage - stage_id))
        groups.setdefault((lr, wd), []).append(p)
    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]


def cosine_lr_factor(step: int, total_steps: int, warmup_steps: int, min_factor: float = 0.05) -> float:
    if total_steps <= 1:
        return 1.0
    if step < warmup_steps:
        return max(0.05, float(step + 1) / max(warmup_steps, 1))
    prog = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
    prog = min(max(prog, 0.0), 1.0)
    return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * prog))


@torch.inference_mode()
def evaluate_v4_on_split(
    model: ClutchDifferentialNet,
    meta: dict[str, Any],
    df_eval: pd.DataFrame,
    qa_df: pd.DataFrame,
    images_dir: Path,
    masks_lookup: dict[str, np.ndarray],
    fallbacks_lookup: dict[str, bool],
    thresholds: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
    eval_raw_also: bool = True,
    verdicts: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run exact multi-photo pooled + full-clutch inference on a dataframe of usable clutches."""
    model.eval()
    if verdicts is None:
        verdicts = ("keep_dorsal", "keep_belly", "keep_head") if getattr(model, "use_view_embed", False) else ("keep_dorsal",)
    eval_lids = set(df_eval["morphmarket_id"].astype(str))
    qa_sub = qa_df[(qa_df["qa_verdict"].isin(verdicts)) & (qa_df["morphmarket_id"].astype(str).isin(eval_lids))]
    qa_sub = qa_sub.sort_values(["morphmarket_id", "img_idx"]).reset_index(drop=True)
    # Only evaluate listings that have at least one dorsal anchor photo
    dorsal_lids = set(qa_sub.loc[qa_sub["qa_verdict"] == "keep_dorsal", "morphmarket_id"].astype(str))
    qa_sub = qa_sub[qa_sub["morphmarket_id"].astype(str).isin(dorsal_lids)].reset_index(drop=True)
    records = [
        (str(iid), str(mid), str(images_dir / str(f)), VIEW_TO_ID.get(str(v), 0))
        for iid, mid, f, v in zip(qa_sub["image_id"], qa_sub["morphmarket_id"], qa_sub["file"], qa_sub["qa_verdict"])
    ]

    def _run_mode(use_masks: bool):
        ds = EvalImageDataset(
            records=records,
            image_size=meta["image_size"],
            mean=meta["norm_mean"],
            std=meta["norm_std"],
            masks_lookup=masks_lookup if use_masks else None,
            fallbacks_lookup=fallbacks_lookup if use_masks else None,
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
        n = len(records)
        all_feat = np.zeros((n, model.in_features), dtype=np.float32)
        all_zb = np.zeros((n, model.num_labels), dtype=np.float32)
        for x, idxs in dl:
            x = x.to(device, non_blocking=True)
            with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                feat, zb = model.encode_images(x)
            idxs_np = idxs.numpy()
            all_feat[idxs_np] = feat.float().cpu().numpy()
            all_zb[idxs_np] = zb.float().cpu().numpy()

        # Pool features & base logits per listing (view-aware attention if enabled, else mean across dorsal)
        b_idxs: dict[str, list[int]] = defaultdict(list)
        for i, (_, mid, _, _) in enumerate(records):
            b_idxs[mid].append(i)

        feat_by_lid: dict[str, np.ndarray] = {}
        zb_by_lid: dict[str, np.ndarray] = {}
        emb_by_lid: dict[str, np.ndarray] = {}
        for mid, idxs_l in b_idxs.items():
            f_arr = all_feat[idxs_l]
            z_arr = all_zb[idxs_l]
            if model.view_pooler is not None:
                v_arr = np.array([records[k][3] for k in idxs_l], dtype=np.int64)
                pf_t, pz_t = model.view_pooler.pool_listing_views(
                    torch.from_numpy(f_arr).to(device),
                    torch.from_numpy(z_arr).to(device),
                    torch.from_numpy(v_arr).to(device),
                )
                mf = pf_t.cpu().numpy()
                mz = pz_t.cpu().numpy()
            else:
                mf = np.mean(f_arr, axis=0)
                mz = np.mean(z_arr, axis=0)
            feat_by_lid[mid] = mf
            zb_by_lid[mid] = mz
            emb_by_lid[mid] = l2_norm(mf)

        # Run ClutchContextHead on every full clutch (zero subsampling!)
        zf_by_lid: dict[str, np.ndarray] = {}
        pf_by_lid: dict[str, np.ndarray] = {}
        pb_by_lid: dict[str, np.ndarray] = {}
        for cid, g in df_eval.groupby("clutch_id"):
            mids = [m for m in g["morphmarket_id"].astype(str) if m in feat_by_lid]
            if not mids:
                continue
            f_t = torch.from_numpy(np.stack([feat_by_lid[m] for m in mids], axis=0)).unsqueeze(0).to(device)
            zb_t = torch.from_numpy(np.stack([zb_by_lid[m] for m in mids], axis=0)).unsqueeze(0).to(device)
            cm_t = torch.ones((1, len(mids)), dtype=torch.bool, device=device)
            zf_t, _, _ = model.forward_clutch_features(f_t, zb_t, cm_t)
            zf_np = zf_t[0].cpu().numpy()
            for m, zf, zb in zip(mids, zf_np, [zb_by_lid[m] for m in mids]):
                zf_by_lid[m] = zf
                pf_by_lid[m] = 1.0 / (1.0 + np.exp(-np.clip(zf, -30.0, 30.0)))
                pb_by_lid[m] = 1.0 / (1.0 + np.exp(-np.clip(zb, -30.0, 30.0)))

        return zf_by_lid, pf_by_lid, zb_by_lid, pb_by_lid, emb_by_lid

    labels = meta["labels"]
    msk_zf, msk_pf, msk_zb, msk_pb, msk_emb = _run_mode(use_masks=True)

    results: dict[str, Any] = {}
    results["v4_masked"] = {
        "classification": eval_multilabel_classification(df_eval, labels, msk_pf, thresholds),
        "screening": eval_real_clutch_screening(df_eval, labels, msk_zf, msk_emb),
    }
    results["v4_masked_base_only"] = {
        "classification": eval_multilabel_classification(df_eval, labels, msk_pb, thresholds),
        "screening": eval_real_clutch_screening(df_eval, labels, msk_zb, msk_emb),
    }

    if eval_raw_also:
        raw_zf, raw_pf, _, _, raw_emb = _run_mode(use_masks=False)
        results["v4_raw"] = {
            "classification": eval_multilabel_classification(df_eval, labels, raw_pf, thresholds),
            "screening": eval_real_clutch_screening(df_eval, labels, raw_zf, raw_emb),
        }
        ens_zf = {}
        ens_pf = {}
        ens_emb = {}
        for m in msk_zf:
            z = 0.5 * msk_zf[m] + 0.5 * raw_zf[m]
            ens_zf[m] = z
            ens_pf[m] = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            ens_emb[m] = l2_norm(0.5 * msk_emb[m] + 0.5 * raw_emb[m])
        results["v4_raw_plus_masked"] = {
            "classification": eval_multilabel_classification(df_eval, labels, ens_pf, thresholds),
            "screening": eval_real_clutch_screening(df_eval, labels, ens_zf, ens_emb),
        }

    return results


def composite_val_score(eval_block: dict[str, Any]) -> tuple[float, dict[str, float]]:
    cls = eval_block["classification"]
    scr = eval_block["screening"]
    c_auc = float(scr["task_c_clutch_ranking"]["mean_within_clutch_auroc"] or 0.0)
    p_acc = float(scr["task_b_delta1_pairs"]["overall_pair_acc"] or 0.0)
    p3_acc = float(scr["task_b_delta1_pairs"]["clutch_macro_3plus_pair_acc"] or 0.0)
    n_auc = float(scr["task_d_null_calibration"]["macro_per_morph_null_auroc"] or 0.0)
    m_ap = float(cls["macro_mAP"] or 0.0)
    score = 0.40 * c_auc + 0.30 * p_acc + 0.15 * n_auc + 0.15 * m_ap
    return score, {
        "composite": round(score, 5),
        "clutch_auroc": round(c_auc, 4),
        "delta1_acc": round(p_acc, 4),
        "delta1_3plus_acc": round(p3_acc, 4),
        "null_auroc": round(n_auc, 4),
        "macro_mAP": round(m_ap, 4),
        "micro_f1": round(float(cls["micro_f1"]), 4),
    }


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.data_root is not None:
        root = Path(args.data_root)
        return {
            "listings_csv": args.listings_csv or (root / "metadata" / "listings_clean.csv"),
            "splits_csv": args.splits_csv or (root / "metadata" / "v4_splits.csv"),
            "qa_parquet": args.qa_parquet or (root / "metadata" / "image_qa_flags.parquet"),
            "images_dir": args.images_dir or (root / "images"),
            "masks_dir": args.masks_dir or (root / "masks_128"),
        }
    return {
        "listings_csv": args.listings_csv or Path("scraper/claude_chrome_lineage_scrape/output/processed/listings_clean.csv"),
        "splits_csv": args.splits_csv or Path("results/v4_baseline/v4_splits.csv"),
        "qa_parquet": args.qa_parquet or Path("scraper/claude_chrome_lineage_scrape/output/cleaned/image_qa_flags.parquet"),
        "images_dir": args.images_dir or Path("scraper/claude_chrome_lineage_scrape/output/images_1024/images"),
        "masks_dir": args.masks_dir or Path("scraper/claude_chrome_lineage_scrape/output/cleaned/masks_128"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=None, help="Colab unpacked dataset root containing metadata/, images/, masks_128/")
    p.add_argument("--listings-csv", type=Path, default=None)
    p.add_argument("--splits-csv", type=Path, default=None)
    p.add_argument("--qa-parquet", type=Path, default=None)
    p.add_argument("--images-dir", type=Path, default=None)
    p.add_argument("--masks-dir", type=Path, default=None)
    p.add_argument("--v3-ckpt", type=Path, default=Path("v3/v3_convnext_large/best.pt"))
    p.add_argument("--v3-thresholds", type=Path, default=Path("v3/v3_convnext_large/optimal_thresholds.json"))
    p.add_argument("--out-dir", type=Path, default=Path("results/v4_run"))

    # Architecture
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--use-multiview", action="store_true",
                   help="Enable v4.1 MultiViewPooler (dorsal + belly + head per-morph attention pooling)")
    p.add_argument("--d-view", type=int, default=128)
    p.add_argument("--max-views-per-sib", type=int, default=2)
    p.add_argument("--aux-view-drop-prob", type=float, default=0.25)

    # Loss weights & regularization
    p.add_argument("--w-null", type=float, default=0.45)
    p.add_argument("--rgi-boost", type=float, default=1.8)
    p.add_argument("--pair-loss-cap", type=float, default=4.0,
                   help="Smooth tanh cap on non-both-RGI pairwise margin loss (0 disables)")
    p.add_argument("--w-distill", type=float, default=0.30,
                   help="Masked->Raw self-distillation loss weight (0 disables)")
    p.add_argument("--distill-prob", type=float, default=0.25,
                   help="Fraction of masked training views paired with an identical-aug raw view for distillation")

    # Training schedule
    p.add_argument("--stage1-epochs", type=int, default=6)
    p.add_argument("--stage2-epochs", type=int, default=8)
    p.add_argument("--batch-clutches", type=int, default=4, help="Clutches per micro-batch")
    p.add_argument("--grad-accum", type=int, default=2, help="Micro-batches per optimizer step")
    p.add_argument("--max-sibs", type=int, default=8, help="Max siblings sampled per clutch per step")
    p.add_argument("--usable-oversample", type=int, default=1, help="Oversample usable >=3-sib clutches per epoch")
    p.add_argument("--mask-prob", type=float, default=0.80)
    p.add_argument("--stage1-lr", type=float, default=3e-4)
    p.add_argument("--stage2-backbone-lr", type=float, default=6e-6)
    p.add_argument("--stage2-head-lr", type=float, default=1.5e-4)
    p.add_argument("--freeze-early-stages", type=int, default=0,
                   help="Keep backbone stages <= N frozen in Stage 2 (e.g. 2 freezes ConvNeXt stem + stages 0-1)")
    p.add_argument("--layer-decay", type=float, default=0.75)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--l2sp-weight", type=float, default=0.05,
                   help="True L2-SP weight (0.5 * w * sum((w-w0)^2); v4.0 bug had 1e-4/N ~ 0)")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--save-fp32-best", action="store_true", help="Save best.pt in fp32 instead of compact fp16")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=4, help="Early-stop a stage after N epochs without a new best (0 disables)")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help=">0 caps steps/epoch for local smoke testing")
    p.add_argument("--resume", type=Path, default=None, help="Resume from an existing v4 last.pt checkpoint")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_paths(args)

    print(f"=== v4.1 Same-Clutch Differential Training on {device} (multiview={args.use_multiview}) ===", flush=True)
    model, meta = build_v4_from_v3_checkpoint(
        str(args.v3_ckpt),
        device=device,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_view_embed=args.use_multiview,
        d_view=args.d_view,
    )
    if args.grad_ckpt:
        model.set_grad_checkpointing(True)
    labels = meta["labels"]
    print(f"Loaded base checkpoint: {len(labels)} morph labels | model={meta['model_name']} | img={meta['image_size']}px", flush=True)

    # Load thresholds (fallback 0.5 if file absent)
    if args.v3_thresholds.exists():
        tmap = json.loads(args.v3_thresholds.read_text(encoding="utf-8"))
        thresholds = np.array([float(tmap.get(m, 0.5)) for m in labels], dtype=np.float32)
    else:
        thresholds = np.full(len(labels), 0.5, dtype=np.float32)

    active_verdicts = ("keep_dorsal", "keep_belly", "keep_head") if args.use_multiview else ("keep_dorsal",)

    # Build train clutches & load BiRefNet masks
    train_clutches, train_img_ids = build_clutch_records(
        paths["listings_csv"], paths["splits_csv"], paths["qa_parquet"], paths["images_dir"],
        labels=labels, split="train", verdicts=active_verdicts,
        min_siblings=1, usable_oversample=args.usable_oversample, drop_contradictions=True,
    )
    # Prepare eval dataframes (val, test, rgi_val_test) with Coral Glow -> Banana alias normalization
    df_all = pd.read_csv(paths["listings_csv"], dtype={"morphmarket_id": str, "clutch_id": str})
    sp_all = pd.read_csv(paths["splits_csv"], dtype={"morphmarket_id": str, "clutch_id": str})
    qa_df = pd.read_parquet(paths["qa_parquet"])
    df_all = df_all.merge(
        sp_all[["morphmarket_id", "v4_split", "in_usable_clutch", "clutch_v3_clean", "seller_v3_clean"]],
        on="morphmarket_id", how="inner",
    )
    df_all["vis_list"] = df_all["own_traits_visual"].apply(lambda s: normalize_visual_traits(s)[0])
    df_all["vis_set"] = df_all["vis_list"].apply(frozenset)

    df_val = df_all[(df_all["v4_split"] == "val") & (df_all["in_usable_clutch"] == True)].copy()
    df_test = df_all[(df_all["v4_split"] == "test") & (df_all["in_usable_clutch"] == True)].copy()
    eval_img_ids = set(
        qa_df.loc[
            (qa_df["qa_verdict"].isin(active_verdicts))
            & (qa_df["morphmarket_id"].astype(str).isin(set(df_val["morphmarket_id"]) | set(df_test["morphmarket_id"]))),
            "image_id",
        ].astype(str)
    )
    all_needed_masks = train_img_ids | eval_img_ids
    print(f"Loading BiRefNet masks for {len(all_needed_masks):,} images (verdicts={active_verdicts}) ...", flush=True)
    masks_lookup, fallbacks_lookup = load_masks_for_ids(paths["masks_dir"], all_needed_masks)
    print(f"Loaded {len(masks_lookup):,} masks | train clutches={len(train_clutches):,} | val usable clutches={df_val['clutch_id'].nunique()} | test usable clutches={df_test['clutch_id'].nunique()}", flush=True)

    train_ds = ClutchTrainDataset(
        clutches=train_clutches,
        masks_lookup=masks_lookup,
        fallbacks_lookup=fallbacks_lookup,
        image_size=meta["image_size"],
        mean=meta["norm_mean"],
        std=meta["norm_std"],
        num_labels=len(labels),
        labels=labels,
        max_sibs=args.max_sibs,
        mask_prob=args.mask_prob,
        max_views_per_sib=args.max_views_per_sib if args.use_multiview else 1,
        aux_view_drop_prob=args.aux_view_drop_prob,
        distill_prob=args.distill_prob if args.w_distill > 0.0 else 0.0,
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_clutches,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_clutches,
        drop_last=False,
    )

    criterion = ClutchDifferentialLoss(
        labels=labels,
        w_null=args.w_null,
        rgi_boost=args.rgi_boost,
        pair_loss_cap=args.pair_loss_cap,
    ).to(device)
    # Capture L2-SP anchor strictly from the initial base checkpoint (before --resume overwrites weights!)
    model.set_backbone_trainable(True, freeze_early_stages=args.freeze_early_stages)
    l2sp_anchor = L2SPAnchor(model.base_model.backbone, weight=args.l2sp_weight, fp32_ref=True, only_trainable=True)
    if args.l2sp_weight > 0.0:
        print(f"L2-SP anchor ready: {l2sp_anchor.num_anchored/1e6:.1f}M trainable backbone params anchored (weight={args.l2sp_weight}, freeze_early_stages={args.freeze_early_stages})", flush=True)

    best_score = -1.0
    best_summary: dict[str, Any] = {}
    metrics_rows: list[dict[str, Any]] = []
    start_global_epoch = 0
    resumed_ema_state = None
    metrics_csv = args.out_dir / "metrics.csv"

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        resumed_ema_state = ckpt.get("ema_state_dict")
        best_score = float(ckpt.get("best_score", -1.0))
        start_global_epoch = int(ckpt.get("global_epoch", 0))
        if metrics_csv.exists():
            metrics_rows = pd.read_csv(metrics_csv).to_dict("records")
        print(f"Resumed from {args.resume} at global_epoch={start_global_epoch}, best_score={best_score:.5f}", flush=True)

    # Evaluate Step-0 (exact v3 baseline) on val so improvements are directly logged
    t0_eval = time.perf_counter()
    step0_val = evaluate_v4_on_split(
        model, meta, df_val, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
        thresholds, device, batch_size=args.eval_batch_size, num_workers=min(2, args.num_workers), eval_raw_also=True,
    )
    s0_msk, d0_msk = composite_val_score(step0_val["v4_masked"])
    s0_ens, d0_ens = composite_val_score(step0_val["v4_raw_plus_masked"])
    print(f"[Epoch 0 / v3 Init] val(masked)={d0_msk} | val(raw+masked)={d0_ens} ({time.perf_counter()-t0_eval:.1f}s)", flush=True)

    stages = [
        ("stage1_frozen", args.stage1_epochs, False),
        ("stage2_finetune", args.stage2_epochs, True),
    ]

    ema: ModelEMA | None = None
    global_epoch = 0

    for stage_name, n_epochs, unfreeze_backbone in stages:
        if n_epochs <= 0:
            continue
        if global_epoch + n_epochs <= start_global_epoch:
            global_epoch += n_epochs
            continue

        print(f"\n================ {stage_name.upper()} ({n_epochs} epochs, backbone_trainable={unfreeze_backbone}) ================", flush=True)
        model.set_backbone_trainable(
            trainable=unfreeze_backbone,
            base_head_trainable=True,
            freeze_early_stages=(args.freeze_early_stages if unfreeze_backbone else 0),
        )

        if not unfreeze_backbone:
            param_groups = build_v4_param_groups(
                model,
                backbone_lr=0.0,
                base_head_lr=args.stage1_lr * 0.2,
                clutch_head_lr=args.stage1_lr,
                weight_decay=args.weight_decay,
            )
        else:
            param_groups = build_v4_param_groups(
                model,
                backbone_lr=args.stage2_backbone_lr,
                base_head_lr=args.stage2_head_lr * 0.5,
                clutch_head_lr=args.stage2_head_lr,
                weight_decay=args.weight_decay,
                layer_decay=args.layer_decay,
            )
            ema = ModelEMA(model, decay=args.ema_decay)
            if resumed_ema_state is not None:
                ema.ema.load_state_dict(resumed_ema_state)
                resumed_ema_state = None

        optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
        base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        steps_per_ep = args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else len(train_dl)
        opt_steps_per_ep = max(1, math.ceil(steps_per_ep / args.grad_accum))
        total_opt_steps = opt_steps_per_ep * n_epochs
        warmup_steps = max(1, int(0.10 * total_opt_steps))
        opt_step = 0
        no_improve = 0

        for ep in range(1, n_epochs + 1):
            global_epoch += 1
            if global_epoch <= start_global_epoch:
                continue

            model.train()
            optimizer.zero_grad(set_to_none=True)
            running = defaultdict(float)
            n_batches = 0
            n_snakes_ep = 0
            t_ep = time.perf_counter()

            for step_i, batch in enumerate(train_dl, 1):
                flat_imgs = batch["flat_images"].to(device, non_blocking=True)
                c_idx = batch["clutch_index"].to(device, non_blocking=True)
                s_idx = batch["slot_index"].to(device, non_blocking=True)
                v_ids = batch["view_ids"].to(device, non_blocking=True) if args.use_multiview else None
                targets = batch["targets"].to(device, non_blocking=True)
                n_genes = batch["n_genes"].to(device, non_blocking=True)
                rgi_mask = batch["rgi_mask"].to(device, non_blocking=True)
                delta1 = batch["delta1"].to(device, non_blocking=True)
                dist_raw = batch["distill_raw_images"]
                dist_idx = batch["distill_flat_indices"]
                want_distill = (args.w_distill > 0.0) and (dist_raw is not None) and (dist_idx is not None) and unfreeze_backbone

                with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        flat_imgs, c_idx, s_idx, batch["batch_clutches"], batch["max_sibs"],
                        view_ids=v_ids, return_flat=want_distill,
                    )
                    if want_distill:
                        z_final, z_base, delta_z, clutch_mask, feat_flat, z_flat = out
                    else:
                        z_final, z_base, delta_z, clutch_mask = out

                loss, parts = criterion(z_final, z_base, delta_z, targets, clutch_mask, n_genes, delta1, rgi_mask=rgi_mask)

                if want_distill:
                    dist_raw_d = dist_raw.to(device, non_blocking=True)
                    dist_idx_d = dist_idx.to(device, non_blocking=True)
                    with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        feat_r, z_r = model.encode_images(dist_raw_d)
                    l_dist = masked_to_raw_distill_loss(feat_r, z_r, feat_flat[dist_idx_d], z_flat[dist_idx_d])
                    loss = loss + args.w_distill * l_dist
                    parts["distill"] = float(l_dist.detach().item())
                else:
                    parts["distill"] = 0.0

                if unfreeze_backbone and args.l2sp_weight > 0.0:
                    l2sp = l2sp_anchor.penalty(model.base_model.backbone)
                    loss = loss + l2sp
                    parts["l2sp"] = float(l2sp.detach().item())
                else:
                    parts["l2sp"] = 0.0

                (loss / args.grad_accum).backward()
                for k, v in parts.items():
                    running[k] += v
                n_batches += 1
                n_snakes_ep += int(flat_imgs.size(0))

                do_step = (step_i % args.grad_accum == 0) or (step_i == steps_per_ep) or (step_i == len(train_dl))
                if do_step:
                    factor = cosine_lr_factor(opt_step, total_opt_steps, warmup_steps)
                    for pg, blr in zip(optimizer.param_groups, base_lrs):
                        pg["lr"] = blr * factor
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(model)
                    opt_step += 1

                if args.max_steps_per_epoch > 0 and step_i >= args.max_steps_per_epoch:
                    break

            train_sec = time.perf_counter() - t_ep
            avg_loss = {k: round(v / max(n_batches, 1), 6 if k == "l2sp" else 4) for k, v in running.items()}

            # Validate live model (and EMA in Stage 2) on held-out unseen-seller val clutches (masked pass for 2x speed)
            eval_target_live = evaluate_v4_on_split(
                model, meta, df_val, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
                thresholds, device, batch_size=args.eval_batch_size, num_workers=min(2, args.num_workers), eval_raw_also=False,
            )
            live_msk_s, live_msk_d = composite_val_score(eval_target_live["v4_masked"])
            cand_score = live_msk_s
            cand_src = "live"
            cand_mode = "masked"
            cand_dict = live_msk_d

            if ema is not None:
                eval_ema = evaluate_v4_on_split(
                    ema.ema, meta, df_val, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
                    thresholds, device, batch_size=args.eval_batch_size, num_workers=min(2, args.num_workers), eval_raw_also=False,
                )
                ema_msk_s, ema_msk_d = composite_val_score(eval_ema["v4_masked"])
                if ema_msk_s > cand_score:
                    cand_score = ema_msk_s
                    cand_src = "ema"
                    cand_mode = "masked"
                    cand_dict = ema_msk_d

            row = {
                "global_epoch": global_epoch,
                "stage": stage_name,
                "stage_epoch": ep,
                "snakes_seen": n_snakes_ep,
                "train_sec": round(train_sec, 1),
                **{f"loss_{k}": v for k, v in avg_loss.items()},
                "val_live_masked_comp": live_msk_d["composite"],
                "val_best_src": cand_src,
                "val_best_mode": cand_mode,
                **{f"val_{k}": v for k, v in cand_dict.items()},
            }
            metrics_rows.append(row)
            pd.DataFrame(metrics_rows).to_csv(metrics_csv, index=False)

            print(
                f"  [{stage_name} ep {ep:2d}/{n_epochs}] {train_sec:5.1f}s ({n_snakes_ep:,} views) "
                f"| loss={avg_loss['total']:.3f} (asl={avg_loss['asl_f']:.3f} pair={avg_loss['pair_f']:.3f} null={avg_loss['null']:.3f} dist={avg_loss['distill']:.3f} l2sp={avg_loss['l2sp']:.5f}) "
                f"| VAL({cand_src}/{cand_mode}): comp={cand_dict['composite']:.4f} "
                f"AUC={cand_dict['clutch_auroc']*100:.1f}% +1={cand_dict['delta1_acc']*100:.1f}% (3+={cand_dict['delta1_3plus_acc']*100:.1f}%) "
                f"Null={cand_dict['null_auroc']*100:.1f}% mAP={cand_dict['macro_mAP']:.4f}",
                flush=True,
            )

            # Save resumable last.pt
            ckpt_payload = {
                **meta,
                "global_epoch": global_epoch,
                "stage": stage_name,
                "best_score": max(best_score, cand_score),
                "model_state_dict": model.state_dict(),
            }
            if ema is not None:
                ckpt_payload["ema_state_dict"] = ema.ema.state_dict()
            torch.save(ckpt_payload, args.out_dir / "last.pt")

            if cand_score > best_score:
                best_score = cand_score
                best_state = ema.ema.state_dict() if (cand_src == "ema" and ema is not None) else model.state_dict()
                if not args.save_fp32_best:
                    best_state = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in best_state.items()}
                best_payload = {
                    **meta,
                    "global_epoch": global_epoch,
                    "stage": stage_name,
                    "best_source": cand_src,
                    "best_eval_mode": cand_mode,
                    "best_score": best_score,
                    "val_metrics": cand_dict,
                    "model_state_dict": best_state,
                }
                torch.save(best_payload, args.out_dir / "best.pt")
                best_summary = dict(row)
                no_improve = 0
                print(f"    -> NEW BEST saved ({cand_src}/{cand_mode}, comp={best_score:.5f})", flush=True)
            else:
                no_improve += 1
                if args.patience > 0 and no_improve >= args.patience:
                    print(f"    -> Early stopping {stage_name}: no improvement for {no_improve} epochs.", flush=True)
                    break

    # ---------------- Final Head-to-Head Gold Test Evaluation ----------------
    print("\n================ FINAL GOLD TEST EVALUATION (best.pt) ================", flush=True)
    best_ckpt = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_res = evaluate_v4_on_split(
        model, meta, df_test, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
        thresholds, device, batch_size=args.eval_batch_size, num_workers=min(2, args.num_workers), eval_raw_also=True,
    )

    # Also evaluate on RGI-confirmed val+test slice (double-zero-leakage lab-tested clutches!)
    df_vt = df_all[(df_all["v4_split"].isin(["val", "test"])) & (df_all["in_usable_clutch"] == True)].copy()
    rgi_vt_cids = set(df_vt.groupby("clutch_id")["rgi_status"].apply(lambda s: (s == "confirmed_self").any()).loc[lambda s: s].index)
    df_rgi_vt = df_vt[df_vt["clutch_id"].isin(rgi_vt_cids)].copy()
    rgi_res = evaluate_v4_on_split(
        model, meta, df_rgi_vt, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
        thresholds, device, batch_size=args.eval_batch_size, num_workers=min(2, args.num_workers), eval_raw_also=True,
    )

    final_summary = {
        "best_epoch": best_summary.get("global_epoch"),
        "best_stage": best_summary.get("stage"),
        "best_source": best_ckpt.get("best_source"),
        "best_eval_mode": best_ckpt.get("best_eval_mode"),
        "step0_v3_val_masked": d0_msk,
        "step0_v3_val_ens": d0_ens,
        "best_v4_val": best_ckpt.get("val_metrics"),
        "gold_test_scores": {k: composite_val_score(v)[1] for k, v in test_res.items()},
        "rgi_val_test_scores": {k: composite_val_score(v)[1] for k, v in rgi_res.items()},
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "gold_test_full_report.json").write_text(
        json.dumps({"gold_test": test_res, "rgi_val_test": rgi_res}, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
