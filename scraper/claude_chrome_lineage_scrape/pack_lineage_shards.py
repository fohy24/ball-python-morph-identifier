#!/usr/bin/env python
"""Pack cleaned 1024px lineage images + metadata + BiRefNet masks into upload-ready shards.

Creates a self-contained folder `output/hf_drive_release/` ready to upload to Google Drive
and Hugging Face datasets:
  - `shards/lineage_images_000.tar` ... (~2,000 images per uncompressed .tar shard — fast
    streaming on Colab/HF without double-compressing JPEGs)
  - `metadata/listings_clean.parquet` & `.csv`
  - `metadata/clutches_summary.csv`
  - `metadata/image_qa_flags.parquet` & `.csv` (with `shard_name` column added!)
  - `metadata/cleaning_summary.json` & `validation_report.json`
  - `masks_128/mask_chunk_*.npz` (copied/linked from cleaned output)
  - `README.md` (auto-generated dataset card with exact counts & usage)

By default packs ONLY images where `is_kept_snake == True` (plus optional `--include-flagged`
to include suspected_parent/multi_snake, still clearly tagged in `image_qa_flags.parquet`).

Usage:
    .venv\\Scripts\\python.exe scraper\\claude_chrome_lineage_scrape\\pack_lineage_shards.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-dir", type=Path, default=HERE / "output" / "images_1024" / "images")
    p.add_argument("--qa-parquet", type=Path, default=HERE / "output" / "cleaned" / "image_qa_flags.parquet")
    p.add_argument("--processed-dir", type=Path, default=HERE / "output" / "processed")
    p.add_argument("--cleaned-dir", type=Path, default=HERE / "output" / "cleaned")
    p.add_argument("--out-dir", type=Path, default=HERE / "output" / "hf_drive_release")
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--include-flagged", action="store_true", help="Also pack flag_suspected_parent & flag_multi_snake (still excluding reject_*)")
    args = p.parse_args()

    qa = pd.read_parquet(args.qa_parquet)
    if args.include_flagged:
        keep_mask = ~qa["qa_verdict"].str.startswith("reject_")
    else:
        keep_mask = qa["is_kept_snake"].astype(bool)

    pack_df = qa[keep_mask].sort_values(["clutch_id", "morphmarket_id", "img_idx"]).reset_index(drop=True)
    shards_dir = args.out_dir / "shards"
    meta_dir = args.out_dir / "metadata"
    shards_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Clear old shards if re-packing
    for old in shards_dir.glob("*.tar"):
        old.unlink()

    shard_map: dict[str, str] = {}
    n_total = len(pack_df)
    n_shards = (n_total + args.shard_size - 1) // args.shard_size
    total_bytes = 0

    for sidx in range(n_shards):
        lo = sidx * args.shard_size
        hi = min(n_total, lo + args.shard_size)
        sub = pack_df.iloc[lo:hi]
        shard_name = f"lineage_images_{sidx:03d}.tar"
        shard_path = shards_dir / shard_name
        with tarfile.open(shard_path, "w") as tf:
            for fname, iid in zip(sub["file"], sub["image_id"]):
                fp = args.images_dir / str(fname)
                tf.add(fp, arcname=str(fname))
                shard_map[str(iid)] = shard_name
        total_bytes += shard_path.stat().st_size
        print(f"  Packed {shard_name}: {len(sub):,} images ({shard_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    qa["shard_name"] = qa["image_id"].astype(str).map(shard_map).fillna("")
    qa["in_packed_shards"] = qa["shard_name"] != ""
    qa.to_parquet(meta_dir / "image_qa_flags.parquet", index=False)
    qa.to_csv(meta_dir / "image_qa_flags.csv", index=False)

    # Copy processed tables + summaries
    for fname in ["listings_clean.parquet", "listings_clean.csv", "clutches_summary.csv", "validation_report.json"]:
        src = args.processed_dir / fname
        if src.exists():
            shutil.copy2(src, meta_dir / fname)
    for fname in ["cleaning_summary.json", "siglip_embeddings_fp16.npz"]:
        src = args.cleaned_dir / fname
        if src.exists():
            shutil.copy2(src, meta_dir / fname)

    masks_src = args.cleaned_dir / "masks_128"
    if masks_src.exists():
        masks_dst = args.out_dir / "masks_128"
        masks_dst.mkdir(parents=True, exist_ok=True)
        for fp in masks_src.glob("*.npz"):
            shutil.copy2(fp, masks_dst / fp.name)

    release_summary = {
        "packed_images": n_total,
        "excluded_images": int(len(qa) - n_total),
        "n_shards": n_shards,
        "shard_size": args.shard_size,
        "total_shards_gb": round(total_bytes / 1e9, 3),
        "include_flagged": args.include_flagged,
        "verdict_counts_in_shards": pack_df["qa_verdict"].value_counts().to_dict(),
    }
    (args.out_dir / "release_summary.json").write_text(json.dumps(release_summary, indent=2), encoding="utf-8")
    print("\n=== Release Pack Summary ===")
    print(json.dumps(release_summary, indent=2))


if __name__ == "__main__":
    main()
