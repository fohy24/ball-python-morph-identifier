"""Compute optimal per-class thresholds from any saved checkpoint (legacy v1/v2 or v3 timm).

Automatically reads architecture, image size, normalization, and crop mode from
the checkpoint via `src.model.load_model_from_checkpoint`, runs exact PR-curve
F1 optimization (`precision_recall_curve`), and only refreshes BatchNorm stats
if the checkpoint contains un-refreshed BatchNorm layers (optionally saving the
updated BN stats back into a new checkpoint so deployment matches thresholds).

Usage:
    python compute_thresholds_from_checkpoint.py --checkpoint runs/v3_convnext_large/best.pt
    python compute_thresholds_from_checkpoint.py --checkpoint model/model_v2_epoch26.pt --legacy-split
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.optim.swa_utils import update_bn
from torch.utils.data import DataLoader

from src.dataset import PythonGeneDataset, get_gene_columns, get_splits
from src.evaluation import evaluate, optimize_thresholds_pr
from src.model import has_batchnorm, load_model_from_checkpoint
from src.transforms import get_eval_transform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--csv", default="data/top37_gene_df.csv")
    parser.add_argument("--img-dir", default="data/img")
    parser.add_argument("--split-csv", default="data/top37_splits.csv")
    parser.add_argument("--legacy-split", action="store_true",
                        help="Use v1/v2 GroupShuffleSplit(random_state=123) (auto-enabled for legacy checkpoints)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/optimal_thresholds_<stem>.json)")
    parser.add_argument("--weights", choices=["auto", "ema", "live"], default="auto")
    parser.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="hflip")
    parser.add_argument("--no-update-bn", action="store_true",
                        help="Skip BatchNorm refresh even for legacy EMA checkpoints")
    parser.add_argument("--save-updated-checkpoint", default=None,
                        help="If update_bn runs, optionally save the BN-refreshed checkpoint to this path")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--subset", type=float, default=None)
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if args.output is None:
        stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        args.output = f"results/optimal_thresholds_{stem}.json"
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels_last = not args.no_channels_last
    autocast_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    model, meta = load_model_from_checkpoint(args.checkpoint, device=device, weights=args.weights)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    print(
        f"Loaded {args.checkpoint} -> {meta['model_name']} (head={meta['head_type']}, "
        f"weights={meta['weights_key']}, size={meta['image_size']}px, crop={meta['crop_mode']}, "
        f"epoch={meta['epoch']}, valid_mAP={meta['valid_mAP']}, ema_valid_mAP={meta['ema_valid_mAP']})"
    )

    use_legacy_split = args.legacy_split or meta["is_legacy"]
    split_csv = None if (use_legacy_split or args.subset is not None) else args.split_csv

    df = pd.read_csv(args.csv)
    if args.subset is not None:
        df = df.sample(frac=args.subset, random_state=args.seed).reset_index(drop=True)
    gene_cols = get_gene_columns(df)
    if len(gene_cols) != meta["num_labels"]:
        raise SystemExit(f"Label count mismatch: CSV has {len(gene_cols)}, checkpoint has {meta['num_labels']}")

    train_idx, val_idx, _ = get_splits(
        df, gene_cols, split_csv=split_csv, legacy_split=use_legacy_split, seed=args.seed
    )
    eval_tf = get_eval_transform(meta["image_size"], meta["norm_mean"], meta["norm_std"], crop_mode=meta["crop_mode"])

    # Only run update_bn when model actually has BatchNorm layers and stats aren't already refreshed
    needs_bn = (
        has_batchnorm(model)
        and meta["weights_key"] == "ema_state_dict"
        and not meta["bn_updated"]
        and not args.no_update_bn
    )
    if needs_bn:
        print(f"Recomputing BatchNorm stats over {len(train_idx):,} training images...")
        bn_ds = PythonGeneDataset(df, args.img_dir, gene_cols=gene_cols, indices=train_idx, transform=eval_tf)
        bn_loader = DataLoader(bn_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        update_bn(bn_loader, model, device=device)
        model.eval()
        if args.save_updated_checkpoint:
            raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            raw_ckpt[meta["weights_key"]] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            raw_ckpt["bn_updated"] = True
            torch.save(raw_ckpt, args.save_updated_checkpoint)
            print(f"Saved BN-refreshed checkpoint to {args.save_updated_checkpoint}")

    val_ds = PythonGeneDataset(df, args.img_dir, gene_cols=gene_cols, indices=val_idx, transform=eval_tf)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f"Evaluating on {len(val_ds):,} validation images (TTA={args.tta})...")

    val_res = evaluate(
        model, val_loader, device, criterion=None,
        autocast_dtype=autocast_dtype, tta_mode=args.tta, channels_last=channels_last,
    )
    print(f"Validation mAP (TTA={args.tta}): {val_res['mAP']:.4f}")

    thresholds_dict, val_f1_dict = optimize_thresholds_pr(val_res["probs"], val_res["targets"], gene_cols)
    for gene in gene_cols:
        print(f"  {gene:20s}: threshold={thresholds_dict[gene]:.4f}, val_F1={val_f1_dict[gene]:.4f}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(thresholds_dict, f, indent=2)
    print(f"\nSaved exact PR-curve thresholds to {args.output}")


if __name__ == "__main__":
    main()
