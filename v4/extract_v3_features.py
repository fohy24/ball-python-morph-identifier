#!/usr/bin/env python
"""Extract v3_convnext_large logits and 1536-d embeddings on all clean dorsal lineage images.

Runs two inference passes on local GPU (RTX 5070 Ti):
  1. `raw`: standard letterboxed RGB (exact v3 eval transform, fill=128, 384x384).
  2. `masked`: soft BiRefNet foreground compositing in letterboxed space onto neutral gray
     (using precomputed 128x128 masks in `masks_128/mask_chunk_*.npz`), measuring whether
     zero-shot background removal helps or hurts v3 before v4 fine-tuning.

Saves resumable `.npz` caches:
  - `results/v4_baseline/v3_raw_dorsal.npz`
  - `results/v4_baseline/v3_masked_dorsal.npz`
Each contains: `image_ids`, `morphmarket_ids`, `labels`, `logits` (fp32, N x 37),
`probs` (fp32, N x 37), `embeddings` (fp16, N x 1536).

Usage:
    .venv\\Scripts\\python.exe v4\\extract_v3_features.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.model import load_model_from_checkpoint
from src.transforms import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_CKPT = Path("v3/v3_convnext_large/best.pt")
DEFAULT_QA = Path("scraper/claude_chrome_lineage_scrape/output/cleaned/image_qa_flags.parquet")
DEFAULT_IMAGES_DIR = Path("scraper/claude_chrome_lineage_scrape/output/images_1024/images")
DEFAULT_MASKS_DIR = Path("scraper/claude_chrome_lineage_scrape/output/cleaned/masks_128")
DEFAULT_OUT_DIR = Path("results/v4_baseline")


def load_masks_lookup(masks_dir: Path, needed_ids: set[str]) -> dict[str, np.ndarray]:
    lookup: dict[str, np.ndarray] = {}
    for fp in sorted(masks_dir.glob("mask_chunk_*.npz")):
        d = np.load(fp, allow_pickle=False)
        ids = d["image_ids"]
        masks = d["masks"]
        for i, iid in enumerate(ids):
            s = str(iid)
            if s in needed_ids:
                lookup[s] = masks[i]
    return lookup


class LineageDorsalDataset(Dataset):
    def __init__(
        self,
        image_ids: list[str],
        file_paths: list[str],
        image_size: int,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        masks_lookup: dict[str, np.ndarray] | None = None,
    ):
        self.image_ids = image_ids
        self.file_paths = file_paths
        self.image_size = image_size
        self.masks_lookup = masks_lookup
        self.base_tf = v2.Compose([
            v2.ToImage(),
            PadToSquare(fill=128),
            v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ])
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        with Image.open(self.file_paths[idx]) as im:
            x = self.base_tf(im.convert("RGB"))  # (3, H, W) in [0, 1]

        if self.masks_lookup is not None:
            m_u8 = self.masks_lookup.get(self.image_ids[idx])
            if m_u8 is not None:
                m = torch.from_numpy(m_u8.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
                m = F.interpolate(m, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)[0]
                x = m * x + (1.0 - m) * 0.5

        x = (x - self.mean) / self.std
        return x, idx


def extract_pass(
    model: torch.nn.Module,
    meta: dict,
    image_ids: list[str],
    mm_ids: list[str],
    file_paths: list[str],
    masks_lookup: dict[str, np.ndarray] | None,
    out_npz: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    tag: str,
) -> None:
    if out_npz.exists():
        d = np.load(out_npz, allow_pickle=False)
        if len(d["image_ids"]) == len(image_ids):
            print(f"[{tag}] Resuming from existing {out_npz} ({len(image_ids):,} images)", flush=True)
            return

    ds = LineageDorsalDataset(
        image_ids=image_ids,
        file_paths=file_paths,
        image_size=meta["image_size"],
        mean=meta["norm_mean"],
        std=meta["norm_std"],
        masks_lookup=masks_lookup,
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    n = len(image_ids)
    num_labels = meta["num_labels"]
    emb_dim = model.backbone.num_features
    all_logits = np.zeros((n, num_labels), dtype=np.float32)
    all_embs = np.zeros((n, emb_dim), dtype=np.float16)

    t0 = time.perf_counter()
    done = 0
    with torch.no_grad():
        for x, idxs in dl:
            x = x.to(device, non_blocking=True)
            with autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                feat = model.backbone(x)
                logits = model.head(feat)
            idxs_np = idxs.numpy()
            all_logits[idxs_np] = logits.float().cpu().numpy()
            all_embs[idxs_np] = feat.float().cpu().numpy().astype(np.float16)
            done += len(idxs_np)
            if done % 4000 < batch_size or done == n:
                el = max(time.perf_counter() - t0, 1e-6)
                print(f"  [{tag}] {done:>6}/{n:,} | {done/el:6.1f} img/s | elapsed {el:.1f}s", flush=True)

    probs = (1.0 / (1.0 + np.exp(-np.clip(all_logits, -30.0, 30.0)))).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        image_ids=np.asarray(image_ids, dtype=str),
        morphmarket_ids=np.asarray(mm_ids, dtype=str),
        labels=np.asarray(meta["labels"], dtype=str),
        logits=all_logits,
        probs=probs,
        embeddings=all_embs,
    )
    print(f"[{tag}] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--qa-parquet", type=Path, default=DEFAULT_QA)
    p.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    p.add_argument("--masks-dir", type=Path, default=DEFAULT_MASKS_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--verdicts", nargs="+", default=["keep_dorsal"], help="QA verdicts to score")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading v3 checkpoint {args.ckpt} on {device} ...", flush=True)
    model, meta = load_model_from_checkpoint(str(args.ckpt), device=device, weights="auto")
    model.eval()
    print(
        f"Loaded {meta['model_name']} | head={meta['head_type']} | size={meta['image_size']} "
        f"| labels={meta['num_labels']} | epoch={meta['epoch']}",
        flush=True,
    )

    qa = pd.read_parquet(args.qa_parquet)
    sub = qa[qa["qa_verdict"].isin(args.verdicts)].sort_values(["morphmarket_id", "img_idx"]).reset_index(drop=True)
    image_ids = sub["image_id"].astype(str).tolist()
    mm_ids = sub["morphmarket_id"].astype(str).tolist()
    file_paths = [str(args.images_dir / str(f)) for f in sub["file"]]
    print(f"Scoring {len(image_ids):,} images ({sub['morphmarket_id'].nunique():,} unique listings) for verdicts={args.verdicts}", flush=True)

    # Pass 1: Raw letterboxed RGB (exact v3 eval pipeline)
    extract_pass(
        model=model,
        meta=meta,
        image_ids=image_ids,
        mm_ids=mm_ids,
        file_paths=file_paths,
        masks_lookup=None,
        out_npz=args.out_dir / "v3_raw_dorsal.npz",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        tag="v3_raw",
    )

    # Pass 2: BiRefNet soft-masked RGB onto neutral gray
    print("Loading precomputed 128x128 BiRefNet masks ...", flush=True)
    masks_lookup = load_masks_lookup(args.masks_dir, set(image_ids))
    print(f"Loaded {len(masks_lookup):,} / {len(image_ids):,} masks", flush=True)
    extract_pass(
        model=model,
        meta=meta,
        image_ids=image_ids,
        mm_ids=mm_ids,
        file_paths=file_paths,
        masks_lookup=masks_lookup,
        out_npz=args.out_dir / "v3_masked_dorsal.npz",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        tag="v3_masked",
    )


if __name__ == "__main__":
    main()
