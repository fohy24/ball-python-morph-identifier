#!/usr/bin/env python
"""3-Stage GPU Image Cleaner & BiRefNet Mask Precomputer for MorphMarket Lineage Images.

Runs locally on GPU against downloaded 1024px lineage images:
  Stage 0: Fast metadata + URL filename + geometry heuristics (aspect ratio, tiny size).
  Stage 1: Zero-shot SigLIP (`ViT-SO400M-14-SigLIP-384` via open_clip) view & junk
           classifier distinguishing:
             - dorsal_snake (keep)
             - belly_view (keep & tag)
             - head_closeup (keep & tag)
             - non_snake_document (reject: RGI/shed-test screenshots, pedigree/tub cards, logos)
             - non_snake_other (reject: eggs, empty tubs/boxes, non-snake objects)
             - multi_snake (tag)
  Stage 2: BiRefNet (`ZhengPeng7/BiRefNet_512x512`) foreground mask extraction + QA
           (saves 128x128 uint8 masks in `.npz` chunks for downstream v4 training) AND
           intra-listing parent-photo / wrong-snake outlier detection using SigLIP
           embeddings + listing description/filename clues.

Never deletes raw images — writes `image_qa_flags.csv/.parquet`, `cleaning_summary.json`,
`siglip_embeddings_fp16.npz`, `masks_128/mask_chunk_*.npz`, and visual QA contact sheets
for rapid human spot-checking.

Usage:
    .venv\\Scripts\\python.exe scraper\\claude_chrome_lineage_scrape\\clean_lineage_images.py
    .venv\\Scripts\\python.exe scraper\\claude_chrome_lineage_scrape\\clean_lineage_images.py --manifest output/images_test/manifest.csv --images-dir output/images_test/images --out-dir output/cleaned_test --skip-birefnet
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFile
from scipy import ndimage
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.transforms import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "output" / "images_1024" / "download_manifest.csv"
DEFAULT_IMAGES_DIR = HERE / "output" / "images_1024" / "images"
DEFAULT_LISTINGS_CSV = HERE / "output" / "processed" / "listings_clean.csv"
DEFAULT_OUT_DIR = HERE / "output" / "cleaned"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

URL_SCREENSHOT_RE = re.compile(r"screenshot|screen[\s_-]*shot", re.IGNORECASE)
URL_PARENT_RE = re.compile(r"(?:^|[^a-z])(?:sire|dam|dad|mom|father|mother|parent)(?:$|[^a-z])", re.IGNORECASE)
URL_TEST_RE = re.compile(r"(?:^|[^a-z])(?:rgi|shed[\s_-]*test|dna[\s_-]*test|genetic[\s_-]*test|test[\s_-]*result)(?:$|[^a-z])", re.IGNORECASE)

# Carefully curated zero-shot prompt bank for SigLIP
PROMPT_GROUPS: dict[str, list[str]] = {
    "dorsal_snake": [
        "a photograph of a ball python snake coiled on a table or mat",
        "a top-down photograph of a live pet python snake",
        "a photograph of a ball python snake held in a person's hand",
        "a studio photograph of a coiled snake on a plain white or dark background",
        "a photograph of a solid white or albino ball python snake",
    ],
    "belly_view": [
        "a photograph showing the pale white underside belly scales of a snake turned upside down",
        "a ventral belly photograph of a ball python held upside down in hands",
    ],
    "head_closeup": [
        "an extreme macro close-up photograph zoomed tightly onto only a snake's head and eye",
        "a tight close-up portrait of just a ball python's head",
    ],
    "non_snake_document": [
        "a mobile phone or computer screenshot of a web page, app, or genetic test result",
        "a screenshot containing text, tables, or a user interface with no live snake",
        "a photograph of a printed paper label, pedigree card, tub card, or document with text",
        "a graphic store logo, promotional banner, or text price list without a live snake",
    ],
    "non_snake_other": [
        "a photograph of white reptile eggs in an incubator tub without a hatched snake",
        "a photograph of an empty plastic tub, shipping box, or cage with no snake",
        "a photograph of everyday objects, a chart, or a room with no snake",
    ],
    "multi_snake": [
        "a photograph showing multiple separate snakes together in the same tub or photo",
        "a clutch photograph with three or more baby snakes side by side",
    ],
}


class CleanImageDataset(Dataset):
    def __init__(self, file_paths: list[str], transform):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        fp = self.file_paths[idx]
        try:
            with Image.open(fp) as im:
                im = im.convert("RGB")
                tensor = self.transform(im)
            return tensor, idx, True
        except Exception:
            # Return blank tensor on corrupt file; marked False
            return torch.zeros(3, 384, 384, dtype=torch.float32), idx, False


class BiRefNetDataset(Dataset):
    def __init__(self, file_paths: list[str], seg_size: int = 512):
        self.file_paths = file_paths
        self.pad = PadToSquare(fill=128)
        self.transform = v2.Compose([
            v2.ToImage(),
            self.pad,
            v2.Resize((seg_size, seg_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        fp = self.file_paths[idx]
        with Image.open(fp) as im:
            im = im.convert("RGB")
            w, h = im.size
            tensor = self.transform(im)
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_top = (max_side - h) // 2
        box = np.array([
            pad_top / max_side,
            (pad_top + h) / max_side,
            pad_left / max_side,
            (pad_left + w) / max_side,
        ], dtype=np.float32)
        return tensor, box, idx


def clean_single_mask(
    prob_128: np.ndarray,
    valid_box: np.ndarray,
    min_fg_frac: float = 0.03,
    max_fg_frac: float = 0.97,
    min_comp_ratio: float = 0.12,
) -> tuple[np.ndarray, float, bool]:
    h, w = prob_128.shape
    y0 = max(0, int(math.floor(float(valid_box[0]) * h)))
    y1 = min(h, max(y0 + 1, int(math.ceil(float(valid_box[1]) * h))))
    x0 = max(0, int(math.floor(float(valid_box[2]) * w)))
    x1 = min(w, max(x0 + 1, int(math.ceil(float(valid_box[3]) * w))))

    valid_mask = np.zeros((h, w), dtype=bool)
    valid_mask[y0:y1, x0:x1] = True
    valid_area = max(int(valid_mask.sum()), 1)

    soft = np.where(valid_mask, np.clip(prob_128, 0.0, 1.0), 0.0)
    binary = soft >= 0.5

    if binary.any():
        labeled, n_comp = ndimage.label(binary)
        if n_comp > 1:
            sizes = np.bincount(labeled.ravel())[1:]
            max_sz = int(sizes.max())
            keep_ids = np.flatnonzero(sizes >= max(16, int(max_sz * min_comp_ratio))) + 1
            keep_mask = np.isin(labeled, keep_ids)
            keep_dilated = ndimage.binary_dilation(keep_mask, iterations=2)
            soft = np.where(keep_dilated & valid_mask, soft, 0.0)
            binary = soft >= 0.5

    fg_frac = float(binary.sum() / valid_area)
    fallback = False
    if fg_frac < min_fg_frac or fg_frac > max_fg_frac:
        fallback = True
        soft = valid_mask.astype(np.float32)

    mask_u8 = np.clip(np.rint(soft * 255.0), 0, 255).astype(np.uint8)
    return mask_u8, fg_frac, fallback


def run_siglip_stage(
    file_paths: list[str],
    model_name: str,
    pretrained: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    import open_clip

    print(f"\n[Stage 1] Loading SigLIP: {model_name} ({pretrained}) on {device} ...", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()

    # Encode text prompts per group
    group_text_feats: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for gname, prompts in PROMPT_GROUPS.items():
            toks = tokenizer(prompts).to(device)
            tfeat = model.encode_text(toks)
            tfeat = F.normalize(tfeat.float(), dim=-1)
            group_text_feats[gname] = tfeat

        logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
        logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") and model.logit_bias is not None else -10.0
    print(f"  SigLIP logit_scale={logit_scale:.2f}, logit_bias={logit_bias:.2f}", flush=True)

    ds = CleanImageDataset(file_paths, preprocess)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    n = len(file_paths)
    emb_dim = next(iter(group_text_feats.values())).shape[-1]
    all_embs = np.zeros((n, emb_dim), dtype=np.float16)
    group_max_probs: dict[str, np.ndarray] = {g: np.zeros(n, dtype=np.float32) for g in PROMPT_GROUPS}
    group_max_cos: dict[str, np.ndarray] = {g: np.zeros(n, dtype=np.float32) for g in PROMPT_GROUPS}
    decode_ok = np.ones(n, dtype=bool)

    t0 = time.perf_counter()
    done = 0
    with torch.no_grad():
        for imgs, idxs, oks in dl:
            idxs_np = idxs.numpy()
            oks_np = oks.numpy().astype(bool)
            decode_ok[idxs_np] = oks_np

            imgs = imgs.to(device, non_blocking=True)
            with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ifeat = model.encode_image(imgs)
            ifeat = F.normalize(ifeat.float(), dim=-1)
            all_embs[idxs_np] = ifeat.cpu().numpy().astype(np.float16)

            for gname, tfeat in group_text_feats.items():
                cos = ifeat @ tfeat.T  # (B, n_prompts)
                max_cos = cos.max(dim=1).values
                prob = torch.sigmoid(max_cos * logit_scale + logit_bias)
                group_max_cos[gname][idxs_np] = max_cos.cpu().numpy()
                group_max_probs[gname][idxs_np] = prob.cpu().numpy()

            done += len(idxs_np)
            if done % 4000 < batch_size or done == n:
                el = max(time.perf_counter() - t0, 1e-6)
                print(f"  SigLIP [{done:>6}/{n:,}] {done/el:6.1f} img/s | elapsed {el:.1f}s", flush=True)

    del model, group_text_feats
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scores = {}
    for gname in PROMPT_GROUPS:
        scores[f"siglip_prob_{gname}"] = group_max_probs[gname]
        scores[f"siglip_cos_{gname}"] = group_max_cos[gname]
    return all_embs, scores, decode_ok


def run_birefnet_stage(
    file_paths: list[str],
    image_ids: list[str],
    out_masks_dir: Path,
    model_id: str,
    batch_size: int,
    num_workers: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    from transformers import AutoModelForImageSegmentation

    print(f"\n[Stage 2] Loading BiRefNet: {model_id} on {device} ...", flush=True)
    # Explicit .float() prevents BatchNorm FP16/FP32 dtype collision under bf16 autocast
    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)
    model = model.to(device).float().eval()

    out_masks_dir.mkdir(parents=True, exist_ok=True)
    n = len(file_paths)
    fg_fracs = np.full(n, np.nan, dtype=np.float32)
    fallbacks = np.zeros(n, dtype=bool)

    n_chunks = math.ceil(n / chunk_size)
    t0 = time.perf_counter()
    processed_total = 0

    for cidx in range(n_chunks):
        lo = cidx * chunk_size
        hi = min(n, lo + chunk_size)
        chunk_fp = out_masks_dir / f"mask_chunk_{cidx:03d}.npz"

        if chunk_fp.exists():
            data = np.load(chunk_fp, allow_pickle=False)
            if len(data["image_ids"]) == (hi - lo):
                fg_fracs[lo:hi] = data["fg_frac"]
                fallbacks[lo:hi] = data["fallback"]
                processed_total += (hi - lo)
                print(f"  Chunk {cidx+1}/{n_chunks} resumed from {chunk_fp.name}", flush=True)
                continue

        sub_paths = file_paths[lo:hi]
        sub_ids = np.asarray(image_ids[lo:hi], dtype=str)
        ds = BiRefNetDataset(sub_paths, seg_size=512)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )

        chunk_masks = np.zeros((hi - lo, 128, 128), dtype=np.uint8)
        chunk_fg = np.zeros(hi - lo, dtype=np.float32)
        chunk_fb = np.zeros(hi - lo, dtype=bool)

        with torch.no_grad():
            for x, boxes, local_idxs in dl:
                x = x.to(device, non_blocking=True)
                with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    preds = model(x)[-1].sigmoid()
                preds_128 = F.interpolate(preds.float(), size=(128, 128), mode="bilinear", align_corners=False)
                preds_np = preds_128.squeeze(1).cpu().numpy()
                boxes_np = boxes.numpy()
                lidxs_np = local_idxs.numpy()
                for p128, box, li in zip(preds_np, boxes_np, lidxs_np):
                    m8, fg, fb = clean_single_mask(p128, box)
                    chunk_masks[li] = m8
                    chunk_fg[li] = fg
                    chunk_fb[li] = fb

        np.savez_compressed(
            chunk_fp,
            image_ids=sub_ids,
            masks=chunk_masks,
            fg_frac=chunk_fg,
            fallback=chunk_fb,
        )
        fg_fracs[lo:hi] = chunk_fg
        fallbacks[lo:hi] = chunk_fb
        processed_total += (hi - lo)
        el = max(time.perf_counter() - t0, 1e-6)
        print(
            f"  BiRefNet chunk {cidx+1}/{n_chunks} ({processed_total:,}/{n:,}) "
            f"| {processed_total/el:5.1f} img/s | mean_fg={chunk_fg.mean():.3f} | fb={chunk_fb.mean()*100:.2f}%",
            flush=True,
        )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return fg_fracs, fallbacks


def build_contact_sheet(
    rows_df: pd.DataFrame,
    images_dir: Path,
    out_png: Path,
    title: str,
    max_items: int = 50,
    cols: int = 10,
) -> None:
    sub = rows_df.head(max_items)
    if sub.empty:
        return
    rows = math.ceil(len(sub) / cols)
    tw, th = 185, 210
    img_h = 165
    header_h = 28
    sheet = Image.new("RGB", (cols * tw, header_h + rows * th), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"{title} (showing {len(sub)} of {len(rows_df)})", fill=(255, 255, 255))

    for idx, (_, r) in enumerate(sub.iterrows()):
        cx = (idx % cols) * tw
        cy = header_h + (idx // cols) * th
        fp = images_dir / str(r["file"])
        try:
            with Image.open(fp) as im:
                im = im.convert("RGB")
                im.thumbnail((tw - 6, img_h - 6))
                sheet.paste(im, (cx + (tw - im.width) // 2, cy + (img_h - im.height) // 2))
        except Exception:
            draw.text((cx + 6, cy + 6), "OPEN ERR", fill=(255, 90, 90))
        l1 = f"{r['image_id']} ({r.get('qa_verdict','')[:14]})"
        l2 = f"snk={r.get('snake_margin', 0):+.3f} doc={r.get('siglip_prob_non_snake_document', 0):.2f}"
        l3 = f"fg={r.get('birefnet_fg_frac', float('nan')):.2f} s0={r.get('sim_to_idx0', float('nan')):.2f}"
        draw.text((cx + 3, cy + img_h + 1), l1[:28], fill=(255, 240, 150))
        draw.text((cx + 3, cy + img_h + 15), l2[:28], fill=(170, 225, 255))
        draw.text((cx + 3, cy + img_h + 29), l3[:28], fill=(200, 200, 200))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, quality=90)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    p.add_argument("--listings-csv", type=Path, default=DEFAULT_LISTINGS_CSV)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--siglip-model", default="ViT-SO400M-14-SigLIP-384")
    p.add_argument("--siglip-pretrained", default="webli")
    p.add_argument("--siglip-batch", type=int, default=64)
    p.add_argument("--birefnet-model", default="ZhengPeng7/BiRefNet_512x512")
    p.add_argument("--birefnet-batch", type=int, default=12)
    p.add_argument("--birefnet-chunk", type=int, default=4000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--skip-birefnet", action="store_true", help="Skip Stage 2 BiRefNet (useful for rapid Stage 1 calibration)")
    p.add_argument("--non-snake-margin-thresh", type=float, default=0.0, help="Reject when snake_cos - non_snake_cos < thresh")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load manifest (supports both download_manifest.csv and images_test/manifest.csv)
    mdf = pd.read_csv(args.manifest, dtype={"morphmarket_id": str})
    if "image_id" not in mdf.columns:
        mdf["image_id"] = mdf["morphmarket_id"].astype(str) + "-" + mdf["img_idx"].astype(str)
    if "image_url" not in mdf.columns and "url" in mdf.columns:
        mdf["image_url"] = mdf["url"]
    if "orig_w" not in mdf.columns and "width" in mdf.columns:
        mdf["orig_w"] = mdf["width"]
        mdf["orig_h"] = mdf["height"]
        mdf["orig_format"] = mdf.get("pil_format", "")

    # Keep rows with valid file on disk
    ok_mask = mdf["file"].notna() & (mdf["file"].astype(str).str.len() > 0)
    mdf = mdf[ok_mask].copy().reset_index(drop=True)
    mdf["full_path"] = mdf["file"].apply(lambda f: str(args.images_dir / str(f)))
    exists_mask = mdf["full_path"].apply(os.path.exists)
    mdf = mdf[exists_mask].copy().reset_index(drop=True)
    print(f"Loaded {len(mdf):,} downloaded images from {args.manifest}", flush=True)

    # Merge listing-level description clues & seller_handle
    if args.listings_csv.exists():
        ldf = pd.read_csv(
            args.listings_csv,
            usecols=["morphmarket_id", "clutch_id", "seller_handle", "n_images", "desc_mentions_parent_photo", "desc_mentions_test_photo", "rgi_status"],
            dtype={"morphmarket_id": str, "clutch_id": str, "seller_handle": str},
        ).drop_duplicates("morphmarket_id")
        for col in ["clutch_id", "n_images", "seller_handle"]:
            if col in mdf.columns:
                ldf = ldf.drop(columns=[col])
        mdf = mdf.merge(ldf, on="morphmarket_id", how="left")
    else:
        mdf["seller_handle"] = ""
        mdf["desc_mentions_parent_photo"] = False
        mdf["desc_mentions_test_photo"] = False
        mdf["rgi_status"] = "none"

    mdf["seller_handle"] = mdf["seller_handle"].fillna("").astype(str)
    mdf["desc_mentions_parent_photo"] = mdf["desc_mentions_parent_photo"].fillna(False).astype(bool)
    mdf["desc_mentions_test_photo"] = mdf["desc_mentions_test_photo"].fillna(False).astype(bool)

    # ---------------- Stage 0: Fast Metadata & Filename Heuristics ----------------
    w = mdf["orig_w"].fillna(mdf.get("saved_w", 512)).astype(float)
    h = mdf["orig_h"].fillna(mdf.get("saved_h", 512)).astype(float)
    mdf["aspect_ratio"] = np.maximum(w, h) / np.maximum(np.minimum(w, h), 1.0)
    mdf["min_dim"] = np.minimum(w, h)
    mdf["flag_extreme_aspect"] = mdf["aspect_ratio"] > 3.2
    mdf["flag_tiny_image"] = mdf["min_dim"] < 160

    url_basenames = mdf["image_url"].fillna("").apply(lambda u: urlparse(str(u)).path.rsplit("/", 1)[-1])
    mdf["url_hint_screenshot"] = url_basenames.str.contains(URL_SCREENSHOT_RE)
    mdf["url_hint_parent"] = url_basenames.str.contains(URL_PARENT_RE)
    mdf["url_hint_test"] = url_basenames.str.contains(URL_TEST_RE)

    file_paths = mdf["full_path"].tolist()
    image_ids = mdf["image_id"].tolist()

    # ---------------- Stage 1: SigLIP Zero-Shot Classifier & Embeddings ----------------
    siglip_cache_fp = args.out_dir / "siglip_cache.npz"
    emb_fp = args.out_dir / "siglip_embeddings_fp16.npz"
    resumed_siglip = False
    if siglip_cache_fp.exists() and emb_fp.exists():
        emb_data = np.load(emb_fp, allow_pickle=False)
        sc_data = np.load(siglip_cache_fp, allow_pickle=False)
        if len(emb_data["image_ids"]) == len(image_ids) and np.array_equal(emb_data["image_ids"], np.asarray(image_ids, dtype=str)):
            embs_fp16 = emb_data["embeddings"]
            decode_ok = sc_data["decode_ok"]
            sig_scores = {k: sc_data[k] for k in sc_data.files if k != "decode_ok"}
            resumed_siglip = True
            print(f"\n[Stage 1] Resumed SigLIP embeddings & scores ({len(image_ids):,} images) from cache", flush=True)

    if not resumed_siglip:
        embs_fp16, sig_scores, decode_ok = run_siglip_stage(
            file_paths=file_paths,
            model_name=args.siglip_model,
            pretrained=args.siglip_pretrained,
            batch_size=args.siglip_batch,
            num_workers=args.num_workers,
            device=device,
        )
        np.savez_compressed(
            emb_fp,
            image_ids=np.asarray(image_ids, dtype=str),
            embeddings=embs_fp16,
        )
        np.savez_compressed(siglip_cache_fp, decode_ok=decode_ok, **sig_scores)

    mdf["decode_ok"] = decode_ok
    for k, arr in sig_scores.items():
        mdf[k] = arr

    snake_cos = np.maximum.reduce([
        mdf["siglip_cos_dorsal_snake"].to_numpy(),
        mdf["siglip_cos_belly_view"].to_numpy(),
        mdf["siglip_cos_head_closeup"].to_numpy(),
    ])
    non_snake_cos = np.maximum(
        mdf["siglip_cos_non_snake_document"].to_numpy(),
        mdf["siglip_cos_non_snake_other"].to_numpy(),
    )
    mdf["snake_cos"] = snake_cos
    mdf["non_snake_cos"] = non_snake_cos
    mdf["snake_margin"] = snake_cos - non_snake_cos
    mdf["p_non_snake_max"] = np.maximum(
        mdf["siglip_prob_non_snake_document"].to_numpy(),
        mdf["siglip_prob_non_snake_other"].to_numpy(),
    )

    # ---------------- Stage 2A: BiRefNet Foreground Mask QA ----------------
    if not args.skip_birefnet:
        fg_fracs, fallbacks = run_birefnet_stage(
            file_paths=file_paths,
            image_ids=image_ids,
            out_masks_dir=args.out_dir / "masks_128",
            model_id=args.birefnet_model,
            batch_size=args.birefnet_batch,
            num_workers=args.num_workers,
            chunk_size=args.birefnet_chunk,
            device=device,
        )
        mdf["birefnet_fg_frac"] = fg_fracs
        mdf["birefnet_fallback"] = fallbacks
    else:
        mdf["birefnet_fg_frac"] = np.nan
        mdf["birefnet_fallback"] = False

    # ---------------- Stage 2B: Intra-Listing Similarity (Parent-Photo Outlier Detector) ----------------
    embs_f32 = embs_fp16.astype(np.float32)
    idx0_emb_by_listing: dict[str, np.ndarray] = {}
    for row_i, (mid, img_i) in enumerate(zip(mdf["morphmarket_id"], mdf["img_idx"])):
        if int(img_i) == 0:
            idx0_emb_by_listing[mid] = embs_f32[row_i]

    sim_to_idx0 = np.full(len(mdf), np.nan, dtype=np.float32)
    for row_i, (mid, img_i) in enumerate(zip(mdf["morphmarket_id"], mdf["img_idx"])):
        if int(img_i) == 0:
            sim_to_idx0[row_i] = 1.0
        elif mid in idx0_emb_by_listing:
            sim_to_idx0[row_i] = float(np.dot(embs_f32[row_i], idx0_emb_by_listing[mid]))
    mdf["sim_to_idx0"] = sim_to_idx0

    # ---------------- Stage 2C: Cross-Listing Pixel-Exact Duplicate Detector ----------------
    # Catches Sire/Dam, Dam-on-eggs, mating-pair, and promo photos uploaded to multiple siblings.
    max_cross_sim = np.zeros(len(mdf), dtype=np.float32)
    cross_match_idx = np.full(len(mdf), -1, dtype=np.int32)
    for seller, g in mdf.groupby("seller_handle"):
        if not seller or g["morphmarket_id"].nunique() < 2:
            continue
        idxs = g.index.to_numpy()
        mids = g["morphmarket_id"].to_numpy()
        E = embs_f32[idxs]
        sim = E @ E.T
        sim[mids[:, None] == mids[None, :]] = -1.0
        best_j = sim.argmax(axis=1)
        best_v = sim[np.arange(len(idxs)), best_j]
        max_cross_sim[idxs] = best_v
        cross_match_idx[idxs] = idxs[best_j]

    # Verify pixel-level match (24x24 grayscale L1 <= 5.0) for high-cosine candidates so studio
    # photos of different snakes on identical white lightboxes are never falsely flagged.
    shared_cross_dup = np.zeros(len(mdf), dtype=bool)
    cand_idxs = np.flatnonzero((max_cross_sim >= 0.990) & (mdf["img_idx"].to_numpy() >= 1))
    tiny_cache: dict[int, np.ndarray] = {}

    def _tiny_gray(ridx: int) -> np.ndarray:
        if ridx not in tiny_cache:
            with Image.open(file_paths[ridx]) as im:
                tiny_cache[ridx] = np.asarray(
                    im.convert("L").resize((24, 24), Image.Resampling.BILINEAR), dtype=np.float32
                ).ravel()
        return tiny_cache[ridx]

    for ridx in cand_idxs:
        other = int(cross_match_idx[ridx])
        if other >= 0:
            try:
                l1 = float(np.mean(np.abs(_tiny_gray(int(ridx)) - _tiny_gray(other))))
                if l1 <= 5.0:
                    shared_cross_dup[ridx] = True
            except Exception:
                pass

    mdf["max_cross_sim"] = max_cross_sim
    mdf["shared_cross_listing_dup"] = shared_cross_dup

    # ---------------- Final Verdict Assignment ----------------
    verdicts: list[str] = []
    reasons: list[str] = []

    for r in mdf.itertuples(index=False):
        if not r.decode_ok or r.flag_tiny_image:
            verdicts.append("reject_corrupt_or_tiny")
            reasons.append("decode_fail_or_tiny")
            continue

        sim0 = float(r.sim_to_idx0) if pd.notna(r.sim_to_idx0) else 1.0

        # Strong non-snake detection:
        # 1) SigLIP clearly prefers non-snake over snake (snake_margin < thresh), OR
        # 2) Extreme banner aspect ratio (>3.2:1) AND not strongly snake (snake_margin < 0.04), OR
        # 3) Borderline SigLIP (snake_margin < 0.015) corroborated by BiRefNet fallback or screenshot URL/PNG, OR
        # 4) Extreme visual outlier vs cover photo (sim0 < 0.50) with low snake_margin (< 0.035) — catches
        #    printed paper tub cards & colorful text promo banners that score near 0 in SigLIP!
        is_doc_or_nonsnake = False
        reason = ""
        if r.snake_margin < args.non_snake_margin_thresh:
            is_doc_or_nonsnake = True
            reason = "siglip_non_snake"
        elif r.flag_extreme_aspect and r.snake_margin < 0.04:
            is_doc_or_nonsnake = True
            reason = "extreme_aspect_banner"
        elif r.snake_margin < 0.015 and (r.birefnet_fallback or r.url_hint_screenshot or r.url_hint_test):
            is_doc_or_nonsnake = True
            reason = "borderline_siglip_plus_heuristic"
        elif int(r.img_idx) >= 1 and sim0 < 0.50 and r.snake_margin < 0.035:
            is_doc_or_nonsnake = True
            reason = "outlier_card_or_banner_vs_idx0"
        elif r.siglip_prob_non_snake_document >= 0.35 and r.siglip_prob_dorsal_snake < 0.05:
            is_doc_or_nonsnake = True
            reason = "high_doc_prob_low_snake_prob"

        if is_doc_or_nonsnake:
            verdicts.append("reject_non_snake")
            reasons.append(reason)
            continue

        # View classification among valid snake images (calibrated on 100-image pilot)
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

        # Parent / shared-clutch photo detector (only on secondary photos img_idx >= 1)
        is_last = (int(r.img_idx) == int(r.n_images) - 1) if pd.notna(r.n_images) and int(r.n_images) >= 2 else False
        suspected_parent = False
        parent_reason = ""
        if int(r.img_idx) >= 1 and r.shared_cross_listing_dup:
            suspected_parent = True
            parent_reason = "shared_cross_listing_dup"
        elif int(r.img_idx) >= 1 and r.url_hint_parent:
            suspected_parent = True
            parent_reason = "url_filename_parent"
        elif int(r.img_idx) >= 1 and r.desc_mentions_parent_photo and is_last and sim0 < 0.78 and not is_belly and not is_head:
            suspected_parent = True
            parent_reason = "desc_parent_last_photo"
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

    mdf["qa_verdict"] = verdicts
    mdf["qa_reason"] = reasons
    mdf["is_clean_dorsal"] = mdf["qa_verdict"] == "keep_dorsal"
    mdf["is_kept_snake"] = mdf["qa_verdict"].isin(["keep_dorsal", "keep_belly", "keep_head"])

    # Drop temporary full_path before export
    out_df = mdf.drop(columns=["full_path"])
    out_df.to_csv(args.out_dir / "image_qa_flags.csv", index=False)
    out_df.to_parquet(args.out_dir / "image_qa_flags.parquet", index=False)

    # Build QA contact sheets for rapid human audit
    qa_dir = args.out_dir / "qa_contact_sheets"
    rej = out_df[out_df["qa_verdict"] == "reject_non_snake"].sort_values("snake_margin", ascending=True)
    rej_border = out_df[out_df["qa_verdict"] == "reject_non_snake"].sort_values("snake_margin", ascending=False)
    kept_border = out_df[out_df["is_kept_snake"]].sort_values("snake_margin", ascending=True)
    belly_head = out_df[out_df["qa_verdict"].isin(["keep_belly", "keep_head"])].sort_values("siglip_cos_belly_view", ascending=False)
    parents = out_df[out_df["qa_verdict"] == "flag_suspected_parent"].sort_values("sim_to_idx0", ascending=True)
    multi = out_df[out_df["qa_verdict"] == "flag_multi_snake"].sort_values("siglip_cos_multi_snake", ascending=False)

    build_contact_sheet(rej, args.images_dir, qa_dir / "01_rejected_non_snake_confident.png", "Rejected Non-Snake (Most Confident)")
    build_contact_sheet(rej_border, args.images_dir, qa_dir / "02_rejected_non_snake_borderline.png", "Rejected Non-Snake (Borderline - Check False Rejects)")
    build_contact_sheet(kept_border, args.images_dir, qa_dir / "03_kept_snake_borderline.png", "Kept Snake (Lowest Margin - Check Missed Junk)")
    build_contact_sheet(belly_head, args.images_dir, qa_dir / "04_tagged_belly_and_head.png", "Tagged Belly & Head Close-up Views")
    build_contact_sheet(parents, args.images_dir, qa_dir / "05_flagged_suspected_parent.png", "Flagged Suspected Parent / Outlier Photos")
    build_contact_sheet(multi, args.images_dir, qa_dir / "06_flagged_multi_snake.png", "Flagged Multi-Snake / Clutch Photos")

    verdict_counts = Counter(out_df["qa_verdict"])
    idx0_verdicts = Counter(out_df.loc[out_df["img_idx"] == 0, "qa_verdict"])
    idx1p_verdicts = Counter(out_df.loc[out_df["img_idx"] >= 1, "qa_verdict"])
    summary = {
        "total_images_scored": len(out_df),
        "verdict_counts": dict(verdict_counts),
        "verdict_counts_img_idx_0": dict(idx0_verdicts),
        "verdict_counts_img_idx_ge1": dict(idx1p_verdicts),
        "reason_counts": dict(Counter(out_df["qa_reason"])),
        "birefnet_ran": not args.skip_birefnet,
        "birefnet_fallback_count": int(out_df["birefnet_fallback"].sum()),
        "birefnet_mean_fg_kept": round(float(out_df.loc[out_df["is_kept_snake"], "birefnet_fg_frac"].mean()), 4)
        if not args.skip_birefnet and out_df["is_kept_snake"].any()
        else None,
        "clean_dorsal_listings_covered": int(out_df.loc[out_df["is_clean_dorsal"], "morphmarket_id"].nunique()),
        "kept_snake_listings_covered": int(out_df.loc[out_df["is_kept_snake"], "morphmarket_id"].nunique()),
    }
    (args.out_dir / "cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Image Cleaning Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
