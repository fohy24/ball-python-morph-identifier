#!/usr/bin/env python
"""Local GPU Cleaning, v4 Label-Noise Auditing, BiRefNet Masking & Split Pipeline for Top-60 v4.1.

Runs completely locally on GPU (0 Colab CU) against extracted `512px` images from
`samfhy/morphmarket-512` and `data/top60_raw_df.csv`:

  Stage 1 (`siglip`): Resumable zero-shot SigLIP (`ViT-SO400M-14-SigLIP-384`) visual QA
      classifying every image into `keep_dorsal`, `keep_belly`, `keep_head`,
      `reject_non_snake`, `flag_multi_snake`, `flag_suspected_parent`, or
      `reject_corrupt_or_tiny`, including GPU-accelerated cross-listing pixel-verified
      duplicate detection (shared Sire/Dam/egg/promo photos) and visual QA contact sheets.
  Stage 2 (`audit`): Out-of-sample / high-precision Confident Learning label audit using
      the trained `v4` checkpoint (`z_base`) across all kept images to flag phantom
      high-confidence visual morphs and mislabeled `Normal`s (used to exclude noisy
      listings from Stage A `train` split ONLY — never touching `val`/`test`).
  Stage 3 (`birefnet`): Reuses all matching Phase-1 precomputed `128x128` BiRefNet masks
      and computes missing masks for all remaining kept Top-60 images in resumable chunks,
      writing clean `masks_top60_128/mask_chunk_XXX.npz`.
  Stage 4 (`finalize`): Builds `top60_clean_df.csv` (strict 7-meta + 60-gene schema;
      `qa_verdict` stays in `top60_image_qa.parquet`), verifies zero overlap with `v4`
      lineage `val`/`test` listing IDs, and generates leak-free iterative multi-label
      stratified `top60_clean_splits.csv`.

Usage:
    .venv\\Scripts\\python.exe v4\\prepare_top60_dataset.py --stage siglip
    .venv\\Scripts\\python.exe v4\\prepare_top60_dataset.py --stage audit --v4-ckpt <path>
    .venv\\Scripts\\python.exe v4\\prepare_top60_dataset.py --stage birefnet
    .venv\\Scripts\\python.exe v4\\prepare_top60_dataset.py --stage finalize
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFile
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scraper.claude_chrome_lineage_scrape.clean_lineage_images import (
    BiRefNetDataset,
    CleanImageDataset,
    PROMPT_GROUPS,
    clean_single_mask,
)
from src.dataset import extract_listing_ids, get_gene_columns, get_splits
from src.transforms import get_eval_transform
from v4.model import load_v4_checkpoint

ImageFile.LOAD_TRUNCATED_IMAGES = True

HIGH_CONF_VISUAL_MORPHS = (
    "Clown", "Piebald", "Banana", "Pinstripe", "Ultramel",
    "Axanthic (VPI)", "Spider", "Desert Ghost", "GHI",
    "Lavender Albino", "Albino",
)

# Narrower set of unmistakable morphs for phantom-label checks (excludes subtle/easily-masked ones)
PHANTOM_CHECK_MORPHS = (
    "Clown", "Piebald", "Banana", "Pinstripe", "Spider",
    "Albino", "Lavender Albino", "Ultramel",
)

BEL_ALLELES = frozenset({"Lesser", "Butter", "Mojave", "Bamboo", "Russo", "Special", "Phantom", "Mystic"})
LEUCISTIC_SUBSTRINGS = (
    "super fire", "super lesser", "super butter", "super mojave",
    "super bamboo", "super russo", "super mystic", "super yellow belly", "ivory",
)

KEPT_VERDICTS = ("keep_dorsal", "keep_belly", "keep_head")


def _extract_img_idx(index_series: pd.Series) -> np.ndarray:
    parts = index_series.astype(str).str.split("-")
    return parts.apply(lambda p: int(p[1]) if len(p) > 1 and p[1].isdigit() else 0).to_numpy(dtype=np.int32)


def _load_top60_existing_df(raw_csv: Path, images_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv, low_memory=False)
    df["index"] = df["index"].astype(str)
    existing = {os.path.splitext(e.name)[0] for e in os.scandir(images_dir) if e.is_file() and e.name.endswith(".jpg")}
    before = len(df)
    df = df.loc[df["index"].isin(existing)].reset_index(drop=True)
    print(f"Loaded {raw_csv}: {before:,} rows -> {len(df):,} present on disk in {images_dir}", flush=True)
    return df


def _build_contact_sheet(
    sub_df: pd.DataFrame,
    images_dir: Path,
    out_png: Path,
    title: str,
    max_items: int = 50,
    cols: int = 10,
) -> None:
    sub = sub_df.head(max_items)
    if sub.empty:
        return
    rows = math.ceil(len(sub) / cols)
    tw, th = 185, 210
    img_h = 165
    header_h = 28
    sheet = Image.new("RGB", (cols * tw, header_h + rows * th), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"{title} (showing {len(sub)} of {len(sub_df):,})", fill=(255, 255, 255))
    for idx, r in enumerate(sub.itertuples(index=False)):
        cx = (idx % cols) * tw
        cy = header_h + (idx // cols) * th
        fp = images_dir / f"{r.index}.jpg"
        try:
            with Image.open(fp) as im:
                im = im.convert("RGB")
                im.thumbnail((tw - 6, img_h - 6))
                sheet.paste(im, (cx + (tw - im.width) // 2, cy + (img_h - im.height) // 2))
        except Exception:
            draw.text((cx + 6, cy + 6), "OPEN ERR", fill=(255, 90, 90))
        l1 = f"{r.index} ({str(getattr(r, 'qa_verdict', ''))[:12]})"
        l2 = f"m={getattr(r, 'snake_margin', 0.0):+.3f} doc={getattr(r, 'siglip_prob_non_snake_document', 0.0):.2f}"
        l3 = f"{str(getattr(r, 'qa_reason', ''))[:24]}"
        draw.text((cx + 3, cy + img_h + 1), l1[:28], fill=(255, 240, 150))
        draw.text((cx + 3, cy + img_h + 15), l2[:28], fill=(170, 225, 255))
        draw.text((cx + 3, cy + img_h + 29), l3[:28], fill=(200, 200, 200))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, quality=90)


def run_stage_siglip(args: argparse.Namespace) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import open_clip
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir: Path = args.out_dir
    chunk_dir = out_dir / "siglip_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    df = _load_top60_existing_df(args.raw_csv, args.images_dir)
    ids = df["index"].tolist()
    file_paths = [str(args.images_dir / f"{iid}.jpg") for iid in ids]
    lids = extract_listing_ids(df).to_numpy()
    img_idxs = _extract_img_idx(df["index"])
    n = len(ids)

    # Check if all chunks are already done
    chunk_size = args.siglip_chunk
    n_chunks = math.ceil(n / chunk_size)
    missing_chunks = []
    for ci in range(n_chunks):
        lo, hi = ci * chunk_size, min(n, (ci + 1) * chunk_size)
        cfp = chunk_dir / f"siglip_chunk_{ci:03d}.npz"
        if not cfp.exists():
            missing_chunks.append((ci, lo, hi, cfp))
        else:
            d = np.load(cfp, allow_pickle=False)
            if len(d["image_ids"]) != (hi - lo):
                missing_chunks.append((ci, lo, hi, cfp))

    if missing_chunks:
        print(
            f"\n[Stage 1: SigLIP] Processing {len(missing_chunks)}/{n_chunks} chunks on {device} "
            f"(model={args.siglip_model}, bs={args.siglip_batch}) ...",
            flush=True,
        )
        model, _, preprocess = open_clip.create_model_and_transforms(args.siglip_model, pretrained=args.siglip_pretrained)
        tokenizer = open_clip.get_tokenizer(args.siglip_model)
        model = model.to(device).eval()

        group_text_feats: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for gname, prompts in PROMPT_GROUPS.items():
                toks = tokenizer(prompts).to(device)
                tfeat = F.normalize(model.encode_text(toks).float(), dim=-1)
                group_text_feats[gname] = tfeat
            logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
            logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") and model.logit_bias is not None else -10.0

        emb_dim = next(iter(group_text_feats.values())).shape[-1]
        t_all = time.perf_counter()
        done_imgs = 0

        for ci, lo, hi, cfp in missing_chunks:
            sub_paths = file_paths[lo:hi]
            sub_ids = np.asarray(ids[lo:hi], dtype=str)
            m = hi - lo
            ds = CleanImageDataset(sub_paths, preprocess)
            dl = DataLoader(
                ds,
                batch_size=args.siglip_batch,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(args.num_workers > 0),
            )
            embs = np.zeros((m, emb_dim), dtype=np.float16)
            g_probs = {g: np.zeros(m, dtype=np.float32) for g in PROMPT_GROUPS}
            g_cos = {g: np.zeros(m, dtype=np.float32) for g in PROMPT_GROUPS}
            oks = np.ones(m, dtype=bool)
            t0 = time.perf_counter()

            with torch.inference_mode():
                for imgs, lidxs, ok_b in dl:
                    li_np = lidxs.numpy()
                    oks[li_np] = ok_b.numpy().astype(bool)
                    imgs = imgs.to(device, non_blocking=True)
                    with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        ifeat = model.encode_image(imgs)
                    ifeat = F.normalize(ifeat.float(), dim=-1)
                    embs[li_np] = ifeat.cpu().numpy().astype(np.float16)
                    for gname, tfeat in group_text_feats.items():
                        max_c = (ifeat @ tfeat.T).max(dim=1).values
                        prob = torch.sigmoid(max_c * logit_scale + logit_bias)
                        g_cos[gname][li_np] = max_c.cpu().numpy()
                        g_probs[gname][li_np] = prob.cpu().numpy()

            payload = {"image_ids": sub_ids, "embeddings": embs, "decode_ok": oks}
            for gname in PROMPT_GROUPS:
                payload[f"siglip_prob_{gname}"] = g_probs[gname]
                payload[f"siglip_cos_{gname}"] = g_cos[gname]
            np.savez(cfp, **payload)  # uncompressed for fast local I/O; deleted/ignored after QA
            done_imgs += m
            dt = max(time.perf_counter() - t0, 1e-6)
            tot_dt = max(time.perf_counter() - t_all, 1e-6)
            print(
                f"  SigLIP chunk {ci+1:2d}/{n_chunks} ({m:,} imgs) in {dt:5.1f}s ({m/dt:5.1f} img/s) "
                f"| session avg {done_imgs/tot_dt:5.1f} img/s",
                flush=True,
            )

        del model, group_text_feats
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Reassemble all scores + embeddings for intra-listing & cross-listing duplicate checks
    print("\n[Stage 1] Reassembling SigLIP chunks & running intra/cross-listing outlier checks ...", flush=True)
    score_cols: dict[str, list[np.ndarray]] = {f"siglip_{k}_{g}": [] for g in PROMPT_GROUPS for k in ("prob", "cos")}
    decode_list: list[np.ndarray] = []
    emb_list: list[np.ndarray] = []
    for ci in range(n_chunks):
        d = np.load(chunk_dir / f"siglip_chunk_{ci:03d}.npz", allow_pickle=False)
        decode_list.append(d["decode_ok"])
        emb_list.append(d["embeddings"])
        for col in score_cols:
            score_cols[col].append(d[col])

    decode_ok = np.concatenate(decode_list)
    embs_fp16 = np.concatenate(emb_list, axis=0)
    qa = pd.DataFrame({
        "index": ids,
        "listing_id": lids,
        "img_idx": img_idxs,
        "decode_ok": decode_ok,
    })
    for col, parts in score_cols.items():
        qa[col] = np.concatenate(parts)

    # Check dimensions/aspect ratio quickly via PIL header read (lazy — doesn't decode pixels!)
    widths = np.zeros(n, dtype=np.int32)
    heights = np.zeros(n, dtype=np.int32)
    for i, fp in enumerate(file_paths):
        try:
            with Image.open(fp) as im:
                widths[i], heights[i] = im.size
        except Exception:
            qa.at[i, "decode_ok"] = False
    qa["width"] = widths
    qa["height"] = heights
    qa["aspect_ratio"] = np.maximum(widths, heights) / np.maximum(np.minimum(widths, heights), 1.0)
    qa["min_dim"] = np.minimum(widths, heights)
    qa["flag_extreme_aspect"] = qa["aspect_ratio"] > 3.2
    qa["flag_tiny_image"] = qa["min_dim"] < 160

    snake_cos = np.maximum.reduce([
        qa["siglip_cos_dorsal_snake"].to_numpy(),
        qa["siglip_cos_belly_view"].to_numpy(),
        qa["siglip_cos_head_closeup"].to_numpy(),
    ])
    non_snake_cos = np.maximum(
        qa["siglip_cos_non_snake_document"].to_numpy(),
        qa["siglip_cos_non_snake_other"].to_numpy(),
    )
    qa["snake_cos"] = snake_cos
    qa["non_snake_cos"] = non_snake_cos
    qa["snake_margin"] = snake_cos - non_snake_cos

    # Intra-listing similarity to cover photo (img_idx == 0)
    idx0_row: dict[str, int] = {}
    for i, (lid, ii) in enumerate(zip(lids, img_idxs)):
        if ii == 0 and lid not in idx0_row:
            idx0_row[lid] = i
    sim_to_idx0 = np.full(n, 1.0, dtype=np.float32)
    for i, (lid, ii) in enumerate(zip(lids, img_idxs)):
        if ii > 0 and lid in idx0_row:
            r0 = idx0_row[lid]
            sim_to_idx0[i] = float(np.dot(embs_fp16[i].astype(np.float32), embs_fp16[r0].astype(np.float32)))
    qa["sim_to_idx0"] = sim_to_idx0

    # Fast GPU blockwise cross-listing duplicate search on secondary photos (img_idx >= 1)
    # Catches Sire/Dam, mating-pair, dam-on-eggs, and store banner images reused across listings!
    sec_mask = (img_idxs >= 1) & decode_ok
    sec_rows = np.flatnonzero(sec_mask)
    print(f"  Running GPU cross-listing duplicate scan across {len(sec_rows):,} secondary photos ...", flush=True)
    t_dup = time.perf_counter()
    E_gpu = torch.from_numpy(embs_fp16[sec_rows]).to(device=device, dtype=torch.float16)
    sec_lids = lids[sec_rows]
    # Encode listing_id as integer for fast GPU same-listing masking
    _, sec_lid_codes = np.unique(sec_lids, return_inverse=True)
    lid_gpu = torch.from_numpy(sec_lid_codes).to(device=device)

    max_cross_sim_sec = np.zeros(len(sec_rows), dtype=np.float32)
    cross_match_sec = np.full(len(sec_rows), -1, dtype=np.int32)
    block = 4096
    with torch.inference_mode():
        for b0 in range(0, len(sec_rows), block):
            b1 = min(len(sec_rows), b0 + block)
            sims = E_gpu[b0:b1] @ E_gpu.T  # (B, M) fp16
            same = lid_gpu[b0:b1].unsqueeze(1) == lid_gpu.unsqueeze(0)
            sims.masked_fill_(same, -1.0)
            vals, idxs_m = sims.max(dim=1)
            max_cross_sim_sec[b0:b1] = vals.float().cpu().numpy()
            cross_match_sec[b0:b1] = idxs_m.cpu().numpy()

    del E_gpu, lid_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Pixel-verify candidates with cos >= 0.992 (24x24 grayscale L1 <= 5.0)
    cand_local = np.flatnonzero(max_cross_sim_sec >= 0.992)
    print(
        f"  GPU scan done in {time.perf_counter()-t_dup:.1f}s -> {len(cand_local):,} high-cosine candidates; pixel-verifying ...",
        flush=True,
    )
    shared_dup = np.zeros(n, dtype=bool)
    max_cross_sim = np.zeros(n, dtype=np.float32)
    max_cross_sim[sec_rows] = max_cross_sim_sec
    tiny_cache: dict[int, np.ndarray] = {}

    def _tiny_gray(ridx: int) -> np.ndarray:
        if ridx not in tiny_cache:
            with Image.open(file_paths[ridx]) as im:
                tiny_cache[ridx] = np.asarray(
                    im.convert("L").resize((24, 24), Image.Resampling.BILINEAR), dtype=np.float32
                ).ravel()
        return tiny_cache[ridx]

    for li in cand_local:
        r_a = int(sec_rows[li])
        r_b = int(sec_rows[int(cross_match_sec[li])])
        try:
            if float(np.mean(np.abs(_tiny_gray(r_a) - _tiny_gray(r_b)))) <= 5.0:
                shared_dup[r_a] = True
        except Exception:
            pass

    qa["max_cross_sim"] = max_cross_sim
    qa["shared_cross_listing_dup"] = shared_dup
    print(f"  Verified {int(shared_dup.sum()):,} cross-listing pixel duplicates (shared parent/egg/promo photos).", flush=True)

    # Final Verdict Assignment (identical calibrated rules to clean_lineage_images.py!)
    verdicts: list[str] = []
    reasons: list[str] = []
    for r in qa.itertuples(index=False):
        if not r.decode_ok or r.flag_tiny_image:
            verdicts.append("reject_corrupt_or_tiny")
            reasons.append("decode_fail_or_tiny")
            continue

        sim0 = float(r.sim_to_idx0)
        is_nonsnake = False
        reason = ""
        if r.snake_margin < args.non_snake_margin_thresh:
            is_nonsnake = True
            reason = "siglip_non_snake"
        elif r.flag_extreme_aspect and r.snake_margin < 0.04:
            is_nonsnake = True
            reason = "extreme_aspect_banner"
        elif int(r.img_idx) >= 1 and sim0 < 0.50 and r.snake_margin < 0.035:
            is_nonsnake = True
            reason = "outlier_card_or_banner_vs_idx0"
        elif r.siglip_prob_non_snake_document >= 0.35 and r.siglip_prob_dorsal_snake < 0.05:
            is_nonsnake = True
            reason = "high_doc_prob_low_snake_prob"

        if is_nonsnake:
            verdicts.append("reject_non_snake")
            reasons.append(reason)
            continue

        c_dorsal = r.siglip_cos_dorsal_snake
        c_belly = r.siglip_cos_belly_view
        c_head = r.siglip_cos_head_closeup
        c_multi = r.siglip_cos_multi_snake

        is_head = (
            int(r.img_idx) >= 1
            and (c_head > c_dorsal + 0.008)
            and (r.siglip_prob_head_closeup >= 0.018)
            and (c_head >= c_belly - 0.002)
        )
        is_belly = (
            not is_head
            and int(r.img_idx) >= 1
            and (c_belly > c_dorsal + 0.008)
            and (r.siglip_prob_belly_view >= 0.40)
        )
        is_multi = (
            not is_head
            and not is_belly
            and int(r.img_idx) >= 1
            and (c_multi > c_dorsal + 0.025)
            and (r.siglip_prob_multi_snake >= 0.05)
        )

        suspected_parent = False
        parent_reason = ""
        if int(r.img_idx) >= 1 and r.shared_cross_listing_dup:
            suspected_parent = True
            parent_reason = "shared_cross_listing_dup"
        elif int(r.img_idx) >= 1 and not is_belly and not is_head and sim0 < 0.56:
            suspected_parent = True
            parent_reason = "extreme_outlier_vs_idx0"

        if is_multi:
            verdicts.append("flag_multi_snake")
            reasons.append("siglip_multi_snake")
        elif suspected_parent:
            verdicts.append("flag_suspected_parent")
            reasons.append(parent_reason)
        elif is_belly:
            verdicts.append("keep_belly")
            reasons.append("siglip_belly")
        elif is_head:
            verdicts.append("keep_head")
            reasons.append("siglip_head")
        else:
            verdicts.append("keep_dorsal")
            reasons.append("clean_dorsal")

    qa["qa_verdict"] = verdicts
    qa["qa_reason"] = reasons

    out_pq = out_dir / "top60_image_qa.parquet"
    qa.to_parquet(out_pq, index=False)

    # Save visual contact sheets for human spot-check
    cs_dir = out_dir / "qa_contact_sheets"
    _build_contact_sheet(qa[qa["qa_verdict"] == "reject_non_snake"].sample(frac=1, random_state=42), args.images_dir, cs_dir / "reject_non_snake.jpg", "Rejected Non-Snake")
    _build_contact_sheet(qa[qa["qa_verdict"] == "flag_suspected_parent"].sample(frac=1, random_state=42), args.images_dir, cs_dir / "flag_suspected_parent.jpg", "Flagged Suspected Parent/Dup")
    _build_contact_sheet(qa[qa["qa_verdict"] == "flag_multi_snake"].sample(frac=1, random_state=42), args.images_dir, cs_dir / "flag_multi_snake.jpg", "Flagged Multi-Snake")
    _build_contact_sheet(qa[qa["qa_verdict"] == "keep_belly"].sample(frac=1, random_state=42), args.images_dir, cs_dir / "keep_belly.jpg", "Tagged Keep-Belly")
    _build_contact_sheet(qa[qa["qa_verdict"] == "keep_head"].sample(frac=1, random_state=42), args.images_dir, cs_dir / "keep_head.jpg", "Tagged Keep-Head")
    _build_contact_sheet(qa[(qa["qa_verdict"] == "keep_dorsal") & (qa["snake_margin"] < 0.03)].sort_values("snake_margin"), args.images_dir, cs_dir / "borderline_kept.jpg", "Borderline Kept Dorsal")

    summary = {
        "total_images": int(n),
        "verdict_counts": {k: int(v) for k, v in qa["qa_verdict"].value_counts().items()},
        "reason_counts": {k: int(v) for k, v in qa["qa_reason"].value_counts().items()},
        "idx0_verdicts": {k: int(v) for k, v in qa[qa["img_idx"] == 0]["qa_verdict"].value_counts().items()},
        "idx_ge1_verdicts": {k: int(v) for k, v in qa[qa["img_idx"] >= 1]["qa_verdict"].value_counts().items()},
        "kept_images": int(qa["qa_verdict"].isin(KEPT_VERDICTS).sum()),
        "kept_listings": int(qa[qa["qa_verdict"].isin(KEPT_VERDICTS)]["listing_id"].nunique()),
        "total_listings": int(qa["listing_id"].nunique()),
    }
    (out_dir / "siglip_qa_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== Stage 1 (SigLIP) Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


class _V4AuditDataset(Dataset):
    def __init__(self, paths: list[str], tf):
        self.paths = paths
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            x = self.tf(im)
        return x, idx


def run_stage_audit(args: argparse.Namespace) -> None:
    """Use trained v4 (z_base) + Platt calibration to flag ultra-high-precision phantom morphs & mislabeled Normals.

    Phantom checks are strictly restricted to listings whose visual morphs lie entirely inside v4's
    37-morph training vocabulary (in-distribution), have <= 4 genes, and exclude leucistic/Pied/albino
    masking combos so valid rare combos are never falsely dropped.
    """
    import ast as _ast

    out_dir: Path = args.out_dir
    qa = pd.read_parquet(out_dir / "top60_image_qa.parquet")
    df = _load_top60_existing_df(args.raw_csv, args.images_dir)
    df = df.merge(qa[["index", "listing_id", "img_idx", "qa_verdict"]], on="index", how="inner")

    # Audit dorsal kept photos (ventral/head closeups may naturally miss dorsal pattern morphs)
    df_aud = df[df["qa_verdict"] == "keep_dorsal"].reset_index(drop=True)
    paths = [str(args.images_dir / f"{iid}.jpg") for iid in df_aud["index"]]

    probs_cache = out_dir / "v4_audit_dorsal_probs_fp16.npz"
    probs = None
    v4_labels: list[str] | None = None
    if probs_cache.exists():
        c = np.load(probs_cache, allow_pickle=False)
        if len(c["image_ids"]) == len(df_aud):
            probs = c["probs"].astype(np.float32)
            v4_labels = [str(x) for x in c["labels"]]
            print(f"[Stage 2: v4 Audit] Resumed cached v4 probs ({len(probs):,} dorsal images; 0 GPU needed).", flush=True)

    if probs is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, meta = load_v4_checkpoint(str(args.v4_ckpt), device=device, use_ema=False)
        v4_labels = list(meta["labels"])
        tf = get_eval_transform(
            image_size=meta["image_size"],
            mean=meta["norm_mean"],
            std=meta["norm_std"],
            crop_mode=meta["crop_mode"],
        )
        ds = _V4AuditDataset(paths, tf)
        dl = DataLoader(
            ds,
            batch_size=args.audit_batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
        probs = np.zeros((len(df_aud), len(v4_labels)), dtype=np.float32)
        t0 = time.perf_counter()
        done = 0
        print(f"\n[Stage 2: v4 Audit] Scoring {len(df_aud):,} dorsal images with v4 z_base on {device} ...", flush=True)
        with torch.inference_mode():
            for x, idxs in dl:
                x = x.to(device, non_blocking=True)
                with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, zb = model.encode_images(x)
                p = torch.sigmoid(zb.float()).cpu().numpy()
                probs[idxs.numpy()] = p
                done += len(idxs)
                if done % 20000 < args.audit_batch or done == len(df_aud):
                    el = max(time.perf_counter() - t0, 1e-6)
                    print(f"  v4 audit [{done:>7,}/{len(df_aud):,}] {done/el:6.1f} img/s | elapsed {el:.1f}s", flush=True)
        np.savez(probs_cache, image_ids=df_aud["index"].to_numpy(dtype=str), labels=np.asarray(v4_labels, dtype=str), probs=probs.astype(np.float16))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert v4_labels is not None
    v4_idx = {m: i for i, m in enumerate(v4_labels)}
    v4_vocab = set(v4_labels)

    # Apply per-morph Platt calibration if available (fixes ASL clip=0.02 negative probability floor)
    use_cal = bool(args.v4_cal and args.v4_cal.exists())
    if use_cal:
        cal_pm = json.loads(args.v4_cal.read_text(encoding="utf-8")).get("per_morph", {})
        p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
        z_raw = np.log(p_clip / (1.0 - p_clip))
        p_eval = np.empty_like(probs)
        for m, j in v4_idx.items():
            entry = cal_pm.get(m, {})
            a, b = float(entry.get("a", 1.0)), float(entry.get("b", 0.0))
            p_eval[:, j] = 1.0 / (1.0 + np.exp(-np.clip(a * z_raw[:, j] + b, -30.0, 30.0)))
        print(f"  Applied Platt calibration from {args.v4_cal} ({len(cal_pm)} morphs).", flush=True)
    else:
        p_eval = probs
        print("  WARNING: v4 calibration JSON not found; using raw ASL probabilities.", flush=True)

    # Aggregate listing-level MAX and MEAN calibrated probs across all clean dorsal photos
    hi_morphs = [m for m in HIGH_CONF_VISUAL_MORPHS if m in v4_idx and m in df_aud.columns]
    ph_morphs = [m for m in PHANTOM_CHECK_MORPHS if m in v4_idx and m in df_aud.columns]
    all_check = list(dict.fromkeys(hi_morphs + ph_morphs))
    chk_to_k = {m: k for k, m in enumerate(all_check)}
    chk_cols_j = [v4_idx[m] for m in all_check]

    lids = df_aud["listing_id"].astype(str).to_numpy()
    uniq_lids, inv = np.unique(lids, return_inverse=True)
    n_l = len(uniq_lids)
    first_idx = np.zeros(n_l, dtype=np.int64)
    for row_i in range(len(lids) - 1, -1, -1):
        first_idx[inv[row_i]] = row_i
    df_l = df_aud.iloc[first_idx].reset_index(drop=True)

    max_p = np.full((n_l, len(all_check)), -1.0, dtype=np.float32)
    sum_p = np.zeros((n_l, len(all_check)), dtype=np.float64)
    cnt_l = np.bincount(inv, minlength=n_l).astype(np.float64)
    for k, j in enumerate(chk_cols_j):
        np.maximum.at(max_p[:, k], inv, p_eval[:, j])
        sum_p[:, k] = np.bincount(inv, weights=p_eval[:, j], minlength=n_l)
    mean_p = (sum_p / np.maximum(cnt_l[:, None], 1.0)).astype(np.float32)

    flagged_rows = []
    reason_cnt = Counter()
    for li in range(n_l):
        lid = str(uniq_lids[li])
        n_photos = int(cnt_l[li])
        genes_str = str(df_l.at[li, "genes"])
        genes_lower = genes_str.lower()
        is_norm = int(df_l.at[li, "Normal"]) == 1 if "Normal" in df_l.columns else False

        try:
            gset = {str(x).strip() for x in _ast.literal_eval(genes_str)}
        except Exception:
            gset = set()
        in_v4 = len(gset) > 0 and gset.issubset(v4_vocab)
        is_leuc = (len(gset & BEL_ALLELES) >= 2) or any(t in genes_lower for t in LEUCISTIC_SUBSTRINGS)
        has_pied = "Piebald" in gset
        has_alb = bool(gset & {"Albino", "Lavender Albino", "Ultramel"})

        phantoms = []
        if in_v4 and (not is_leuc) and len(gset) <= 4:
            for m in ph_morphs:
                if m == "Banana" and "coral glow" in genes_lower:
                    continue
                if has_pied and m != "Piebald":
                    continue
                if has_alb and m not in ("Albino", "Lavender Albino", "Ultramel", "Piebald"):
                    continue
                k = chk_to_k[m]
                if int(df_l.at[li, m]) == 1 and max_p[li, k] < args.audit_phantom_thresh:
                    phantoms.append((m, float(max_p[li, k])))

        missed_on_norm = []
        if is_norm:
            for m in hi_morphs:
                k = chk_to_k[m]
                if mean_p[li, k] >= args.audit_normal_thresh:
                    missed_on_norm.append((m, float(mean_p[li, k])))

        if phantoms or missed_on_norm:
            reasons_l = []
            if phantoms:
                reasons_l.append("phantom:" + ",".join(f"{m}({p:.4f})" for m, p in phantoms))
                for m, _ in phantoms:
                    reason_cnt[f"phantom_{m}"] += 1
            if missed_on_norm:
                reasons_l.append("mislabeled_normal:" + ",".join(f"{m}({p:.3f})" for m, p in missed_on_norm))
                reason_cnt["mislabeled_normal"] += 1
            flagged_rows.append({
                "listing_id": lid,
                "n_dorsal_photos": n_photos,
                "genes": genes_str,
                "flag_reason": "; ".join(reasons_l),
            })

    flag_df = pd.DataFrame(flagged_rows, columns=["listing_id", "n_dorsal_photos", "genes", "flag_reason"])
    out_csv = out_dir / "top60_v4_label_audit.csv"
    flag_df.to_csv(out_csv, index=False)
    print(f"\n=== Stage 2 (v4 Label Audit) Summary ===", flush=True)
    print(f"Audited {n_l:,} listings -> Flagged {len(flag_df):,} listings ({len(flag_df)/max(n_l,1)*100:.2f}%) -> {out_csv}", flush=True)
    for k, v in reason_cnt.most_common(15):
        print(f"  {k:28s}: {v:5,d}")


def run_stage_birefnet(args: argparse.Namespace) -> None:
    """Reuse Phase 1 masks + compute BiRefNet 128x128 masks for all remaining kept Top-60 images."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForImageSegmentation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir: Path = args.out_dir
    qa = pd.read_parquet(out_dir / "top60_image_qa.parquet")
    kept = qa[qa["qa_verdict"].isin(KEPT_VERDICTS)].reset_index(drop=True)
    kept_ids = kept["index"].astype(str).tolist()
    kept_set = set(kept_ids)

    # 1) Identify matching Phase-1 precomputed masks (only keep IDs in memory; stream arrays during consolidation)
    reused_ids: set[str] = set()
    if args.phase1_masks_dir.exists():
        for fp in sorted(args.phase1_masks_dir.glob("*.npz")):
            with np.load(fp, allow_pickle=False) as d:
                id_key = "image_ids" if "image_ids" in d.files else ("img_ids" if "img_ids" in d.files else d.files[0])
                for iid in d[id_key]:
                    s = str(iid)
                    if s in kept_set:
                        reused_ids.add(s)
    print(f"\n[Stage 3: BiRefNet] Kept Top-60 images: {len(kept_ids):,} | Reused from Phase 1: {len(reused_ids):,}", flush=True)

    # 2) Compute missing masks in resumable chunks
    todo_ids = [iid for iid in kept_ids if iid not in reused_ids]
    print(f"  Remaining images needing BiRefNet: {len(todo_ids):,}", flush=True)

    new_chunks_dir = out_dir / "birefnet_new_chunks"
    new_chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = args.birefnet_chunk
    n_new_chunks = math.ceil(len(todo_ids) / chunk_size) if todo_ids else 0

    missing_chunks = []
    for ci in range(n_new_chunks):
        lo, hi = ci * chunk_size, min(len(todo_ids), (ci + 1) * chunk_size)
        cfp = new_chunks_dir / f"new_mask_{ci:03d}.npz"
        if not cfp.exists():
            missing_chunks.append((ci, lo, hi, cfp))
        else:
            with np.load(cfp, allow_pickle=False) as d:
                if len(d["image_ids"]) != (hi - lo):
                    missing_chunks.append((ci, lo, hi, cfp))

    if missing_chunks:
        print(f"  Loading BiRefNet ({args.birefnet_model}) on {device} (bs={args.birefnet_batch}) ...", flush=True)
        model = AutoModelForImageSegmentation.from_pretrained(args.birefnet_model, trust_remote_code=True)
        model = model.to(device).float().eval()
        t_all = time.perf_counter()
        done_tot = 0

        for ci, lo, hi, cfp in missing_chunks:
            sub_ids = todo_ids[lo:hi]
            sub_paths = [str(args.images_dir / f"{iid}.jpg") for iid in sub_ids]
            m = hi - lo
            ds = BiRefNetDataset(sub_paths, seg_size=512)
            dl = DataLoader(
                ds,
                batch_size=args.birefnet_batch,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(args.num_workers > 0),
            )
            c_masks = np.zeros((m, 128, 128), dtype=np.uint8)
            c_fg = np.zeros(m, dtype=np.float32)
            c_fb = np.zeros(m, dtype=bool)
            t0 = time.perf_counter()
            with torch.inference_mode():
                for x, boxes, local_idxs in dl:
                    x = x.to(device, non_blocking=True)
                    with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        preds = model(x)[-1].sigmoid()
                    p128_b = F.interpolate(preds.float(), size=(128, 128), mode="bilinear", align_corners=False)
                    p128_np = p128_b.squeeze(1).cpu().numpy()
                    for p128, box, li in zip(p128_np, boxes.numpy(), local_idxs.numpy()):
                        m8, fg, fb = clean_single_mask(p128, box)
                        c_masks[li] = m8
                        c_fg[li] = fg
                        c_fb[li] = fb
            np.savez_compressed(
                cfp,
                image_ids=np.asarray(sub_ids, dtype=str),
                masks=c_masks,
                fg_frac=c_fg,
                fallback=c_fb,
            )
            done_tot += m
            dt = max(time.perf_counter() - t0, 1e-6)
            tot_dt = max(time.perf_counter() - t_all, 1e-6)
            print(
                f"  BiRefNet chunk {ci+1:2d}/{n_new_chunks} ({m:,} imgs) in {dt:5.1f}s ({m/dt:5.1f} img/s) "
                f"| avg {done_tot/tot_dt:5.1f} img/s | mean_fg={c_fg.mean():.3f} fb={c_fb.mean()*100:.2f}%",
                flush=True,
            )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3) Stream-consolidate all kept Top-60 masks into clean 20k chunks (< 400 MB peak RAM, zero duplicate IDs)
    final_dir = out_dir / "masks_top60_128"
    final_dir.mkdir(parents=True, exist_ok=True)
    for old_f in final_dir.glob("mask_chunk_*.npz"):
        old_f.unlink()

    pack_chunk = 20000
    buf_ids: list[str] = []
    buf_m: list[np.ndarray] = []
    buf_fg: list[np.ndarray] = []
    buf_fb: list[np.ndarray] = []
    seen_out: set[str] = set()
    n_final = 0
    total_written = 0
    fg_sum = 0.0
    fb_sum = 0

    def _flush_buf() -> None:
        nonlocal n_final, total_written, fg_sum, fb_sum
        if not buf_ids:
            return
        ids_a = np.asarray(buf_ids, dtype=str)
        m_a = np.concatenate(buf_m, axis=0)
        fg_a = np.concatenate(buf_fg, axis=0).astype(np.float32)
        fb_a = np.concatenate(buf_fb, axis=0).astype(bool)
        np.savez_compressed(
            final_dir / f"mask_chunk_{n_final:03d}.npz",
            image_ids=ids_a,
            masks=m_a,
            fg_frac=fg_a,
            fallback=fb_a,
        )
        n_final += 1
        total_written += len(ids_a)
        fg_sum += float(fg_a.sum())
        fb_sum += int(fb_a.sum())
        buf_ids.clear()
        buf_m.clear()
        buf_fg.clear()
        buf_fb.clear()

    def _append_source(fp: Path) -> None:
        with np.load(fp, allow_pickle=False) as d:
            id_key = "image_ids" if "image_ids" in d.files else ("img_ids" if "img_ids" in d.files else d.files[0])
            ids_c = [str(x) for x in d[id_key]]
            keep_pos = [i for i, s in enumerate(ids_c) if s in kept_set and s not in seen_out]
            if not keep_pos:
                return
            pos_arr = np.asarray(keep_pos, dtype=np.int64)
            m_c = d["masks"][pos_arr].copy()
            fg_key = "fg_frac" if "fg_frac" in d.files else "fg_fraction"
            fb_key = "fallback" if "fallback" in d.files else "mask_fallback"
            fg_c = d[fg_key][pos_arr].astype(np.float32).copy()
            fb_c = d[fb_key][pos_arr].astype(bool).copy()
        sel_ids = [ids_c[i] for i in keep_pos]
        seen_out.update(sel_ids)
        cur = 0
        while cur < len(sel_ids):
            take = min(len(sel_ids) - cur, pack_chunk - len(buf_ids))
            buf_ids.extend(sel_ids[cur : cur + take])
            buf_m.append(m_c[cur : cur + take])
            buf_fg.append(fg_c[cur : cur + take])
            buf_fb.append(fb_c[cur : cur + take])
            cur += take
            if len(buf_ids) >= pack_chunk:
                _flush_buf()

    print("\n[Stage 3: BiRefNet] Stream-consolidating Phase-1 + new mask chunks ...", flush=True)
    if args.phase1_masks_dir.exists():
        for fp in sorted(args.phase1_masks_dir.glob("*.npz")):
            _append_source(fp)
    for ci in range(n_new_chunks):
        _append_source(new_chunks_dir / f"new_mask_{ci:03d}.npz")
    _flush_buf()

    assert total_written == len(kept_ids), f"Mask count mismatch: {total_written} vs {len(kept_ids)}"
    tot_mb = sum(f.stat().st_size for f in final_dir.glob("*.npz")) / 1e6
    print(
        f"[Stage 3: BiRefNet] Consolidated {total_written:,} masks into {n_final} chunks ({tot_mb:.1f} MB) "
        f"| mean_fg={fg_sum/max(total_written,1):.3f} | fallback={fb_sum/max(total_written,1)*100:.2f}%",
        flush=True,
    )


def run_stage_finalize(args: argparse.Namespace) -> None:
    """Build final `top60_clean_df.csv` + leak-free `top60_clean_splits.csv` (checked vs v4 val/test!)."""
    out_dir: Path = args.out_dir
    qa = pd.read_parquet(out_dir / "top60_image_qa.parquet")
    df = _load_top60_existing_df(args.raw_csv, args.images_dir)

    kept_qa = qa[qa["qa_verdict"].isin(KEPT_VERDICTS)][["index", "qa_verdict", "qa_reason"]].copy()
    clean_df = df.merge(kept_qa, on="index", how="inner").reset_index(drop=True)

    # Move qa_verdict / qa_reason? NO — keep get_gene_columns(df) strictly working (`df.columns[7:]` are gene cols)!
    # Wait: `get_gene_columns` returns `df.columns[7:]`! So DO NOT append non-gene columns to `top60_clean_df.csv`!
    # Keep `top60_clean_df.csv` in the EXACT 7-meta + 60-gene schema, and join `qa_verdict` from `top60_image_qa.parquet`!
    gene_cols = get_gene_columns(df)
    assert len(gene_cols) == 60, f"Expected 60 gene cols, got {len(gene_cols)}"
    meta_cols = list(df.columns[:7])
    clean_csv_df = clean_df[meta_cols + gene_cols].copy()

    # Check overlap with v4 lineage val/test MorphMarket URLs / IDs to preserve double-zero-leakage!
    v4_splits_p = _REPO_ROOT / "results/v4_baseline/v4_splits.csv"
    v4_vt_urls: set[str] = set()
    if v4_splits_p.exists():
        sp_v4 = pd.read_csv(v4_splits_p, dtype={"morphmarket_id": str})
        vt_mids = set(sp_v4.loc[sp_v4["v4_split"].isin(["val", "test"]), "morphmarket_id"])
        # Extract MorphMarket listing ID from URL (`.../all/<id>` or `/<id>/`)
        url_ids = clean_csv_df["url"].astype(str).str.extract(r"/(\d+)/?$")[0].fillna("")
        overlap_mask = url_ids.isin(vt_mids)
        n_overlap = int(overlap_mask.sum())
        if n_overlap > 0:
            print(f"[Zero-Leakage Guard] Dropping {n_overlap:,} images matching v4 val/test MorphMarket IDs!", flush=True)
            clean_csv_df = clean_csv_df.loc[~overlap_mask].reset_index(drop=True)
        else:
            print("[Zero-Leakage Guard] Confirmed 0 images in top60_clean_df overlap v4 val/test MorphMarket IDs!", flush=True)

    out_csv = _REPO_ROOT / "data" / "top60_clean_df.csv"
    out_splits = _REPO_ROOT / "data" / "top60_clean_splits.csv"
    clean_csv_df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}: {clean_csv_df.shape} ({extract_listing_ids(clean_csv_df).nunique():,} listings)", flush=True)

    # Generate deterministic iterative multi-label listing-level stratified splits (68/17/15)
    if out_splits.exists():
        out_splits.unlink()
    tr, va, te = get_splits(clean_csv_df, gene_cols, split_csv=str(out_splits), seed=123)
    print(f"Wrote {out_splits} -> Train: {len(tr):,} | Val: {len(va):,} | Test: {len(te):,}", flush=True)

    # Verify every single one of the 60 morphs has strong support in train, val, and test
    min_tr = int(clean_csv_df.iloc[tr][gene_cols].sum().min())
    min_va = int(clean_csv_df.iloc[va][gene_cols].sum().min())
    min_te = int(clean_csv_df.iloc[te][gene_cols].sum().min())
    print(f"Min per-morph image count -> Train: {min_tr} | Val: {min_va} | Test: {min_te}", flush=True)

    # Check how many v4-audited noisy listings fall in train vs val/test
    audit_csv = out_dir / "top60_v4_label_audit.csv"
    if audit_csv.exists():
        aud = pd.read_csv(audit_csv, dtype={"listing_id": str})
        aud_ids = set(aud["listing_id"])
        tr_lids = set(extract_listing_ids(clean_csv_df.iloc[tr]))
        print(f"v4-flagged noisy listings in TRAIN split (to exclude via --exclude-listings): {len(aud_ids & tr_lids):,}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["siglip", "audit", "birefnet", "finalize", "all"], required=True)
    p.add_argument("--raw-csv", type=Path, default=_REPO_ROOT / "data/top60_raw_df.csv")
    p.add_argument("--images-dir", type=Path, default=_REPO_ROOT / "data/tmp_512_top60/images")
    p.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "data/top60_prep")
    p.add_argument("--phase1-masks-dir", type=Path, default=_REPO_ROOT / "data/top60_prep/phase1_masks")
    p.add_argument("--v4-ckpt", type=Path, default=_REPO_ROOT / "results/v4_clutch_diff/best.pt",
                   help="Path to trained v4 best.pt checkpoint (used by --stage audit)")
    p.add_argument("--siglip-model", default="ViT-SO400M-14-SigLIP-384")
    p.add_argument("--siglip-pretrained", default="webli")
    p.add_argument("--siglip-batch", type=int, default=64)
    p.add_argument("--siglip-chunk", type=int, default=25000)
    p.add_argument("--v4-cal", type=Path, default=_REPO_ROOT / "src/v4_calibration.json",
                   help="Optional per-morph Platt calibration JSON for --stage audit")
    p.add_argument("--audit-phantom-thresh", type=float, default=0.003,
                   help="Max calibrated dorsal prob below which an in-v4 non-masking morph is flagged as phantom")
    p.add_argument("--audit-normal-thresh", type=float, default=0.80,
                   help="Mean calibrated dorsal prob above which a Normal listing is flagged as mislabeled")
    p.add_argument("--audit-batch", type=int, default=96)
    p.add_argument("--birefnet-model", default="ZhengPeng7/BiRefNet_512x512")
    p.add_argument("--birefnet-batch", type=int, default=12)
    p.add_argument("--birefnet-chunk", type=int, default=10000)
    p.add_argument("--non-snake-margin-thresh", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("siglip", "all"):
        run_stage_siglip(args)
    if args.stage in ("audit", "all"):
        run_stage_audit(args)
    if args.stage in ("birefnet", "all"):
        run_stage_birefnet(args)
    if args.stage in ("finalize", "all"):
        run_stage_finalize(args)


if __name__ == "__main__":
    main()
