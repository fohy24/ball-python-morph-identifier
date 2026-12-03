"""Pack pre-resized 512px 4:4:4 JPEG shards for fast Colab training without GCP buckets.

Raw 1420x1420 PNGs (~80 GB) bottleneck DataLoader workers to ~70 img/s even on a
fast local SSD. Pre-resizing once offline to max-side 512px JPEG (quality=95,
subsampling=0 / 4:4:4 chroma so color morphs have zero chroma subsampling loss)
shrinks the dataset to ~10-14 GB (~10x faster decoding) and splits it into
~1 GB .tar shards you can upload to a FREE private HuggingFace Dataset repo
(or Google Drive) and unpack to Colab's local NVMe `/content/data/img_512` in ~60s.

Usage:
    python prepare_colab_dataset.py --csv data/top37_gene_df.csv --img-dir data/img \
        --out-dir data/colab_shards_512 --max-size 512 --shard-size 10000
"""
from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _encode_one(args: tuple[str, str, int, int]) -> tuple[str, bytes | None]:
    img_id, img_dir, max_size, quality = args
    src = os.path.join(img_dir, f"{img_id}.png")
    if not os.path.exists(src):
        src = os.path.join(img_dir, f"{img_id}.jpg")
        if not os.path.exists(src):
            return img_id, None
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_size:
                scale = max_size / max(w, h)
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            # subsampling=0 (4:4:4) preserves exact chroma for color-sensitive morphs
            im.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
            return img_id, buf.getvalue()
    except Exception:
        return img_id, None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="data/top37_gene_df.csv")
    p.add_argument("--img-dir", default="data/img")
    p.add_argument("--out-dir", default="data/colab_shards_512")
    p.add_argument("--max-size", type=int, default=512)
    p.add_argument("--quality", type=int, default=95)
    p.add_argument("--shard-size", type=int, default=10000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--overwrite", action="store_true", help="Rebuild shards even if already present.")
    p.add_argument(
        "--out-csv",
        default=None,
        help="Optional path to write CSV filtered to only successfully packed images.",
    )
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df_ids = pd.read_csv(args.csv, usecols=["index"])
    img_ids = df_ids["index"].astype(str).tolist()
    print(f"Packing {len(img_ids):,} images -> {args.out_dir} (max_size={args.max_size}, q={args.quality}, 4:4:4, workers={args.workers})")

    n_shards = (len(img_ids) + args.shard_size - 1) // args.shard_size
    failed_ids: list[str] = []
    packed_ids: set[str] = set()
    total_bytes = 0
    shard_files: list[str] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s_idx in range(n_shards):
            chunk = img_ids[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
            tar_name = f"img_512_{s_idx:03d}.tar"
            tar_path = os.path.join(args.out_dir, tar_name)
            shard_files.append(tar_name)

            if os.path.exists(tar_path) and not args.overwrite:
                with tarfile.open(tar_path, "r") as tf:
                    names = {os.path.splitext(m.name)[0] for m in tf.getmembers()}
                packed_ids.update(names)
                shard_missing = [iid for iid in chunk if iid not in names]
                failed_ids.extend(shard_missing)
                total_bytes += os.path.getsize(tar_path)
                print(f"Shard {s_idx + 1}/{n_shards}: reusing existing {tar_name} ({len(names):,} imgs, missing={len(shard_missing)})")
                continue

            tmp_path = tar_path + ".tmp"
            tasks = [(iid, args.img_dir, args.max_size, args.quality) for iid in chunk]
            with tarfile.open(tmp_path, "w") as tf:
                for iid, data in tqdm(
                    pool.map(_encode_one, tasks, chunksize=32),
                    total=len(tasks),
                    desc=f"Shard {s_idx + 1}/{n_shards}",
                    unit="img",
                ):
                    if data is None:
                        failed_ids.append(iid)
                        continue
                    info = tarfile.TarInfo(name=f"{iid}.jpg")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                    packed_ids.add(iid)
                    total_bytes += len(data)
            os.replace(tmp_path, tar_path)

    manifest = {
        "source_csv": args.csv,
        "max_size": args.max_size,
        "quality": args.quality,
        "subsampling": "4:4:4",
        "num_shards": n_shards,
        "shards": shard_files,
        "num_packed": len(packed_ids),
        "num_failed": len(failed_ids),
        "failed_ids": failed_ids,
        "total_bytes": total_bytes,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if args.out_csv:
        full_df = pd.read_csv(args.csv)
        filtered = full_df.loc[full_df["index"].astype(str).isin(packed_ids)].reset_index(drop=True)
        filtered.to_csv(args.out_csv, index=False)
        print(f"Wrote verified CSV ({len(filtered):,} rows, dropped {len(full_df) - len(filtered):,}) -> {args.out_csv}")

    print(f"Done! Wrote {n_shards} tar shards ({total_bytes / 1e9:.2f} GB, packed={len(packed_ids):,}, missing/corrupt={len(failed_ids):,})")
    print("Upload to a private HuggingFace Dataset repo (free, fast Colab download):")
    print(f"  huggingface-cli upload <your-user>/morphmarket-512 {args.out_dir} shards --repo-type dataset")


if __name__ == "__main__":
    main()
