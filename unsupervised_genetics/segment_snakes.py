"""Zero-shot foreground snake segmentation using BiRefNet (512x512).

Segments every image in the Cohort A + B manifest in letterboxed square space
(matching `src.transforms.PadToSquare(fill=128)`), applies connected-component
speck cleanup and a degenerate-mask fallback guard (so white Piebald/BEL snakes
on white lightboxes are never silently erased), saves compact 128x128 uint8
masks in resumable `.npz` chunks to Google Drive, and exports a 25-image visual
QA grid across light, dark, pattern, subtle, and edge-case snakes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from scipy import ndimage
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.transforms import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _detect_img_ext(img_dir: str, sample_id: str) -> str:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        if os.path.exists(os.path.join(img_dir, f"{sample_id}{ext}")):
            return ext
    return ".jpg"


class LetterboxImageDataset(Dataset):
    """Loads images letterboxed to square (fill=128) and tracks original valid-box coords."""

    def __init__(self, img_ids: np.ndarray, img_dir: str, seg_size: int = 512):
        self.img_ids = np.asarray(img_ids, dtype=str)
        self.img_dir = img_dir
        self.seg_size = seg_size
        self.img_ext = _detect_img_ext(img_dir, self.img_ids[0]) if len(self.img_ids) > 0 else ".jpg"
        self.pad = PadToSquare(fill=128)
        self.transform = v2.Compose([
            v2.ToImage(),
            self.pad,
            v2.Resize((seg_size, seg_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int):
        iid = self.img_ids[idx]
        path = os.path.join(self.img_dir, f"{iid}{self.img_ext}")
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            tensor = self.transform(im)
        # Valid (non-padded) normalized box in letterboxed square [y0, y1, x0, x1] in [0, 1]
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
    """Post-process a 128x128 soft mask: zero padding bars, drop tiny specks, guard collapse."""
    h, w = prob_128.shape
    y0 = int(math.floor(float(valid_box[0]) * h))
    y1 = int(math.ceil(float(valid_box[1]) * h))
    x0 = int(math.floor(float(valid_box[2]) * w))
    x1 = int(math.ceil(float(valid_box[3]) * w))
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(h, max(y0 + 1, y1)), min(w, max(x0 + 1, x1))

    valid_mask = np.zeros((h, w), dtype=bool)
    valid_mask[y0:y1, x0:x1] = True
    valid_area = max(int(valid_mask.sum()), 1)

    soft = np.where(valid_mask, np.clip(prob_128, 0.0, 1.0), 0.0)
    binary = soft >= 0.5

    # Remove tiny disconnected specks (e.g. breeder watermarks/logos) while keeping multiple snake coils
    if binary.any():
        labeled, n_comp = ndimage.label(binary)
        if n_comp > 1:
            sizes = np.bincount(labeled.ravel())[1:]
            max_sz = int(sizes.max())
            keep_ids = np.flatnonzero(sizes >= max(16, int(max_sz * min_comp_ratio))) + 1
            keep_mask = np.isin(labeled, keep_ids)
            # Dilate keep_mask slightly by 2px so soft boundary alpha stays smooth
            keep_dilated = ndimage.binary_dilation(keep_mask, iterations=2)
            soft = np.where(keep_dilated & valid_mask, soft, 0.0)
            binary = soft >= 0.5

    fg_frac = float(binary.sum() / valid_area)
    fallback = False
    if fg_frac < min_fg_frac or fg_frac > max_fg_frac:
        # Degenerate segmentation (e.g., all-white snake on white studio lightbox):
        # keep full non-padded image so we never erase the animal.
        fallback = True
        soft = valid_mask.astype(np.float32)

    mask_u8 = np.clip(np.rint(soft * 255.0), 0, 255).astype(np.uint8)
    return mask_u8, fg_frac, fallback


def load_birefnet(model_id: str, fallback_model_id: str, device: torch.device):
    from transformers import AutoModelForImageSegmentation

    for mid in (model_id, fallback_model_id):
        if not mid:
            continue
        try:
            print(f"Loading segmentation model: {mid} ...", flush=True)
            model = AutoModelForImageSegmentation.from_pretrained(mid, trust_remote_code=True)
            # Keep weights/BN params in FP32 so autocast(bf16/fp16) never hits Half-vs-Float BN mismatch
            model = model.float().to(device).eval()
            print(f"Loaded {mid} successfully.", flush=True)
            return model, mid
        except Exception as exc:
            print(f"Warning: failed to load '{mid}': {exc}", flush=True)
    raise RuntimeError(f"Could not load BiRefNet from '{model_id}' or '{fallback_model_id}'.")


def save_qa_grid(
    manifest: pd.DataFrame,
    mask_meta: pd.DataFrame,
    chunks_dir: str,
    img_dir: str,
    out_path: str,
    n_samples: int = 25,
) -> None:
    """Render a 25-snake QA grid covering white/light, dark, pattern, subtle, and edge-case masks."""
    merged = manifest[["index", "primary_morph", "pair_key", "cohort"]].merge(
        mask_meta, on="index", how="inner"
    )
    if len(merged) == 0:
        return

    rng = np.random.default_rng(123)
    buckets = [
        ("Piebald", 2),
        ("Albino", 2),
        ("Lavender Albino", 1),
        ("Super Pastel", 1),
        ("Black Pastel", 2),
        ("GHI", 1),
        ("Cinnamon", 1),
        ("Mahogany", 1),
        ("Black Head", 1),
        ("Clown", 2),
        ("Spider", 1),
        ("Pinstripe", 1),
        ("Axanthic (VPI)", 1),
        ("Yellow Belly", 1),
        ("Normal", 2),
    ]
    chosen_rows: list[pd.Series] = []
    chosen_ids: set[str] = set()

    # Include 2 BEL compound snakes if present (hardest white-on-white test!)
    bel_sub = merged[merged["pair_key"].isin(["Lesser + Mojave", "Butter + Mojave", "Butter + Lesser"])]
    if len(bel_sub) > 0:
        for _, r in bel_sub.sample(n=min(2, len(bel_sub)), random_state=42).iterrows():
            chosen_rows.append(r)
            chosen_ids.add(str(r["index"]))

    for morph, k in buckets:
        sub = merged[(merged["primary_morph"] == morph) & (~merged["index"].astype(str).isin(chosen_ids))]
        if len(sub) > 0:
            for _, r in sub.sample(n=min(k, len(sub)), random_state=int(rng.integers(0, 10000))).iterrows():
                chosen_rows.append(r)
                chosen_ids.add(str(r["index"]))

    # Always include 3 lowest-fg_fraction edge cases so failures are impossible to hide!
    rem = merged[~merged["index"].astype(str).isin(chosen_ids)].sort_values("fg_fraction", ascending=True)
    for _, r in rem.head(3).iterrows():
        chosen_rows.append(r)
        chosen_ids.add(str(r["index"]))

    chosen_rows = chosen_rows[:n_samples]
    img_ext = _detect_img_ext(img_dir, str(chosen_rows[0]["index"]))
    pad = PadToSquare(fill=128)

    # Cache open chunk files
    chunk_cache: dict[int, np.ndarray] = {}
    ncols = 5
    nrows = math.ceil(len(chosen_rows) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.4, nrows * 2.5), dpi=140)
    axes = np.atleast_2d(axes)

    for ax in axes.ravel():
        ax.axis("off")

    for idx_i, row in enumerate(chosen_rows):
        cid = int(row["chunk_id"])
        cpos = int(row["chunk_pos"])
        if cid not in chunk_cache:
            chunk_cache[cid] = np.load(os.path.join(chunks_dir, f"masks_chunk_{cid:03d}.npz"))["masks"]
        mask_u8 = chunk_cache[cid][cpos]

        iid = str(row["index"])
        with Image.open(os.path.join(img_dir, f"{iid}{img_ext}")) as im:
            sq = pad(im.convert("RGB")).resize((256, 256), Image.Resampling.BICUBIC)
        orig_np = np.asarray(sq, dtype=np.float32)

        mask_256 = np.asarray(
            Image.fromarray(mask_u8).resize((256, 256), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        cutout = orig_np * mask_256[:, :, None] + 128.0 * (1.0 - mask_256[:, :, None])
        side_by_side = np.concatenate([orig_np, cutout], axis=1).clip(0, 255).astype(np.uint8)

        ax = axes[idx_i // ncols, idx_i % ncols]
        ax.imshow(side_by_side)
        label = row["primary_morph"] if row["primary_morph"] else row["pair_key"]
        fb_tag = " [FALLBACK]" if bool(row["mask_fallback"]) else ""
        ax.set_title(f"{label} | fg={row['fg_fraction']*100:.0f}%{fb_tag}", fontsize=8.5)
        ax.axis("off")

    fig.suptitle(
        "BiRefNet Foreground Snake Segmentation QA (Left: Original | Right: Gray-128 Cutout)",
        fontsize=12,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 25-image segmentation QA grid -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="Path to cohort_manifest.csv")
    p.add_argument("--img-dir", required=True, help="Directory with 512px images")
    p.add_argument("--out-dir", required=True, help="Output directory for masks & QA stats")
    p.add_argument("--model-id", default="ZhengPeng7/BiRefNet_512x512")
    p.add_argument("--fallback-model-id", default="ZhengPeng7/BiRefNet")
    p.add_argument("--seg-size", type=int, default=512)
    p.add_argument("--mask-size", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    chunks_dir = os.path.join(args.out_dir, "mask_chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    manifest = pd.read_csv(args.manifest, dtype={"index": str, "listing_id": str}, low_memory=False)
    img_ids = manifest["index"].to_numpy(dtype=str)
    n_total = len(img_ids)
    n_chunks = math.ceil(n_total / args.chunk_size)
    print(f"Segmenting {n_total:,} images in {n_chunks} chunks of {args.chunk_size:,} -> {args.out_dir}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # Check which chunks are already done so we don't even load the model if complete
    pending_chunks = []
    for cid in range(n_chunks):
        cpath = os.path.join(chunks_dir, f"masks_chunk_{cid:03d}.npz")
        if args.overwrite or not os.path.exists(cpath):
            pending_chunks.append(cid)

    used_model_id = args.model_id
    if pending_chunks:
        model, used_model_id = load_birefnet(args.model_id, args.fallback_model_id, device)
        t_start = time.time()
        done_imgs = (n_chunks - len(pending_chunks)) * args.chunk_size

        for cid in pending_chunks:
            lo = cid * args.chunk_size
            hi = min(n_total, (cid + 1) * args.chunk_size)
            sub_ids = img_ids[lo:hi]
            ds = LetterboxImageDataset(sub_ids, args.img_dir, seg_size=args.seg_size)
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(args.num_workers > 0),
                prefetch_factor=2 if args.num_workers > 0 else None,
            )

            chunk_masks = np.empty((len(sub_ids), args.mask_size, args.mask_size), dtype=np.uint8)
            chunk_fg = np.empty(len(sub_ids), dtype=np.float32)
            chunk_fb = np.zeros(len(sub_ids), dtype=bool)

            t_c0 = time.time()
            with torch.no_grad():
                for x, boxes, local_idxs in loader:
                    x = x.to(device, non_blocking=True)
                    with autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        preds = model(x)
                    if isinstance(preds, (list, tuple)):
                        preds = preds[-1]
                    if preds.ndim == 3:
                        preds = preds.unsqueeze(1)
                    probs_128 = F.interpolate(
                        preds.float().sigmoid(),
                        size=(args.mask_size, args.mask_size),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1).cpu().numpy()
                    boxes_np = boxes.numpy()
                    idxs_np = local_idxs.numpy()
                    for k in range(len(idxs_np)):
                        pos = int(idxs_np[k])
                        m_u8, fg, fb = clean_single_mask(probs_128[k], boxes_np[k])
                        chunk_masks[pos] = m_u8
                        chunk_fg[pos] = fg
                        chunk_fb[pos] = fb

            cpath = os.path.join(chunks_dir, f"masks_chunk_{cid:03d}.npz")
            tmp_path = cpath + ".tmp.npz"
            np.savez_compressed(
                tmp_path,
                img_ids=sub_ids,
                masks=chunk_masks,
                fg_fraction=chunk_fg,
                mask_fallback=chunk_fb,
            )
            os.replace(tmp_path, cpath)
            done_imgs += len(sub_ids)
            el = time.time() - t_c0
            print(
                f"  Chunk {cid + 1:2d}/{n_chunks} ({len(sub_ids):,} imgs in {el:.1f}s, "
                f"{len(sub_ids)/max(el,1e-6):.1f} img/s | mean_fg={chunk_fg.mean():.3f} | "
                f"fallbacks={int(chunk_fb.sum())}) | total elapsed={(time.time()-t_start)/60:.1f}m",
                flush=True,
            )
    else:
        print("All mask chunks already exist on disk — skipping inference.", flush=True)

    # Assemble unified mask metadata table + per-morph QA stats
    rows = []
    for cid in range(n_chunks):
        cpath = os.path.join(chunks_dir, f"masks_chunk_{cid:03d}.npz")
        z = np.load(cpath, allow_pickle=False)
        c_ids = z["img_ids"].astype(str)
        c_fg = z["fg_fraction"].astype(np.float32)
        c_fb = z["mask_fallback"].astype(bool)
        for pos in range(len(c_ids)):
            rows.append((c_ids[pos], float(c_fg[pos]), bool(c_fb[pos]), cid, pos))

    mask_meta = pd.DataFrame(rows, columns=["index", "fg_fraction", "mask_fallback", "chunk_id", "chunk_pos"])
    meta_path = os.path.join(args.out_dir, "mask_metadata.parquet")
    mask_meta.to_parquet(meta_path, index=False)

    merged = manifest[["index", "cohort", "primary_morph", "pair_key"]].merge(mask_meta, on="index", how="inner")
    single = merged[merged["cohort"] == "single_gene"]
    per_morph_qa: dict[str, Any] = {}
    for morph, grp in single.groupby("primary_morph"):
        per_morph_qa[str(morph)] = {
            "n_images": int(len(grp)),
            "mean_fg_fraction": round(float(grp["fg_fraction"].mean()), 4),
            "std_fg_fraction": round(float(grp["fg_fraction"].std()), 4),
            "fallback_count": int(grp["mask_fallback"].sum()),
            "fallback_rate": round(float(grp["mask_fallback"].mean()), 4),
        }

    qa_stats = {
        "model_id": used_model_id,
        "seg_size": args.seg_size,
        "mask_size": args.mask_size,
        "n_images": int(len(mask_meta)),
        "overall_mean_fg_fraction": round(float(mask_meta["fg_fraction"].mean()), 4),
        "overall_fallback_count": int(mask_meta["mask_fallback"].sum()),
        "overall_fallback_rate": round(float(mask_meta["mask_fallback"].mean()), 4),
        "per_morph_single_gene": per_morph_qa,
    }
    qa_json_path = os.path.join(args.out_dir, "segmentation_qa_stats.json")
    with open(qa_json_path, "w", encoding="utf-8") as f:
        json.dump(qa_stats, f, indent=2)
    print(
        f"Segmentation QA: {qa_stats['n_images']:,} masks | "
        f"mean fg={qa_stats['overall_mean_fg_fraction']:.3f} | "
        f"fallbacks={qa_stats['overall_fallback_count']:,} ({qa_stats['overall_fallback_rate']*100:.2f}%)",
        flush=True,
    )

    save_qa_grid(
        manifest=manifest,
        mask_meta=mask_meta,
        chunks_dir=chunks_dir,
        img_dir=args.img_dir,
        out_path=os.path.join(args.out_dir, "segmentation_qa_grid.png"),
    )


if __name__ == "__main__":
    main()
