#!/usr/bin/env python
"""Upload the packed lineage dataset (`output/hf_drive_release/`) to a private Hugging Face Dataset repo."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
DEFAULT_FOLDER = HERE / "output" / "hf_drive_release"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default="samfhy/morphmarket-lineage-1024")
    p.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    p.add_argument("--public", action="store_true", help="Create public repo (default: private)")
    p.add_argument("--commit-message", default="Upload cleaned 1024px MorphMarket sibling-lineage dataset (32,808 images, 1,959 usable clutches, BiRefNet masks)")
    args = p.parse_args()

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}", flush=True)

    url = api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=not args.public,
        exist_ok=True,
    )
    print(f"Target dataset repo ready (private={not args.public}): {url}", flush=True)

    files = [f for f in args.folder.rglob("*") if f.is_file()]
    total_gb = sum(f.stat().st_size for f in files) / 1e9
    print(f"Uploading {len(files)} files ({total_gb:.3f} GB) from {args.folder} ...", flush=True)

    t0 = time.perf_counter()
    commit = api.upload_folder(
        folder_path=str(args.folder),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=args.commit_message,
        ignore_patterns=["*.tmp", "*.part", ".cache/**"],
    )
    elapsed = time.perf_counter() - t0
    print(f"\nUpload complete in {elapsed/60:.1f} min ({total_gb*1000/max(elapsed,1e-6):.1f} MB/s)!", flush=True)
    print(f"Commit URL: {commit.commit_url}", flush=True)


if __name__ == "__main__":
    main()
