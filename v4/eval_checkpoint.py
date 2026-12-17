#!/usr/bin/env python
"""Standalone evaluation script for any saved v4 checkpoint (`best.pt` or `last.pt`).

Runs the exact `val`, `gold_test` (240 clutches, 80 v3-unseen sellers), and `rgi_val_test`
evaluations across all 4 modes (`v4_masked`, `v4_masked_base_only`, `v4_raw`,
`v4_raw_plus_masked`) and writes `summary.json` + `gold_test_full_report.json` into `--out-dir`
(matching `v4/train.py` so Cell 4 of `colab_train_v4.ipynb` works immediately after an early stop).

Usage (Colab):
    python v4/eval_checkpoint.py \
        --ckpt /content/drive/MyDrive/bp_runs/v4_clutch_diff/best.pt \
        --data-root /content/data/lineage_1024 \
        --v3-thresholds /content/data/v3_weights/v3_convnext_large_thresholds.json \
        --out-dir /content/drive/MyDrive/bp_runs/v4_clutch_diff
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from v4.dataset import load_masks_for_ids, normalize_visual_traits
from v4.model import load_v4_checkpoint
from v4.train import composite_val_score, evaluate_v4_on_split, resolve_paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True, help="Path to v4 best.pt or last.pt")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--listings-csv", type=Path, default=None)
    p.add_argument("--splits-csv", type=Path, default=None)
    p.add_argument("--qa-parquet", type=Path, default=None)
    p.add_argument("--images-dir", type=Path, default=None)
    p.add_argument("--masks-dir", type=Path, default=None)
    p.add_argument("--v3-thresholds", type=Path, default=Path("v3/v3_convnext_large/optimal_thresholds.json"))
    p.add_argument("--out-dir", type=Path, default=None, help="Defaults to ckpt parent directory")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    out_dir = args.out_dir or args.ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_paths(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    print(f"Loading v4 checkpoint {args.ckpt} on {device} ...", flush=True)
    model, meta = load_v4_checkpoint(str(args.ckpt), device=device, use_ema=False)
    labels = meta["labels"]

    if args.v3_thresholds.exists():
        tmap = json.loads(args.v3_thresholds.read_text(encoding="utf-8"))
        thresholds = np.array([float(tmap.get(m, 0.5)) for m in labels], dtype=np.float32)
    else:
        thresholds = np.full(len(labels), 0.5, dtype=np.float32)

    df_all = pd.read_csv(paths["listings_csv"], dtype={"morphmarket_id": str, "clutch_id": str})
    sp_all = pd.read_csv(paths["splits_csv"], dtype={"morphmarket_id": str, "clutch_id": str})
    qa_df = pd.read_parquet(paths["qa_parquet"])
    df_all = df_all.merge(
        sp_all[["morphmarket_id", "v4_split", "in_usable_clutch", "clutch_v3_clean", "seller_v3_clean"]],
        on="morphmarket_id",
        how="inner",
    )
    df_all["vis_list"] = df_all["own_traits_visual"].apply(lambda s: normalize_visual_traits(s)[0])
    df_all["vis_set"] = df_all["vis_list"].apply(frozenset)

    df_val = df_all[(df_all["v4_split"] == "val") & (df_all["in_usable_clutch"] == True)].copy()
    df_test = df_all[(df_all["v4_split"] == "test") & (df_all["in_usable_clutch"] == True)].copy()
    df_vt = df_all[(df_all["v4_split"].isin(["val", "test"])) & (df_all["in_usable_clutch"] == True)].copy()
    rgi_vt_cids = set(
        df_vt.groupby("clutch_id")["rgi_status"].apply(lambda s: (s == "confirmed_self").any()).loc[lambda s: s].index
    )
    df_rgi_vt = df_vt[df_vt["clutch_id"].isin(rgi_vt_cids)].copy()

    active_verdicts = ("keep_dorsal", "keep_belly", "keep_head") if getattr(model, "use_view_embed", False) else ("keep_dorsal",)
    eval_lids = set(df_val["morphmarket_id"]) | set(df_test["morphmarket_id"])
    eval_img_ids = set(
        qa_df.loc[
            (qa_df["qa_verdict"].isin(active_verdicts)) & (qa_df["morphmarket_id"].astype(str).isin(eval_lids)),
            "image_id",
        ].astype(str)
    )
    masks_lookup, fallbacks_lookup = load_masks_for_ids(paths["masks_dir"], eval_img_ids)
    print(f"Loaded {len(masks_lookup):,} masks | val={df_val['clutch_id'].nunique()} cl | test={df_test['clutch_id'].nunique()} cl | rgi_vt={df_rgi_vt['clutch_id'].nunique()} cl", flush=True)

    print("Evaluating val ...", flush=True)
    val_res = evaluate_v4_on_split(
        model, meta, df_val, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
        thresholds, device, batch_size=args.batch_size, num_workers=args.num_workers, eval_raw_also=True,
    )
    print("Evaluating gold_test (240 unseen-seller clutches) ...", flush=True)
    test_res = evaluate_v4_on_split(
        model, meta, df_test, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
        thresholds, device, batch_size=args.batch_size, num_workers=args.num_workers, eval_raw_also=True,
    )
    print("Evaluating rgi_val_test (83 lab-confirmed unseen-seller clutches) ...", flush=True)
    rgi_res = evaluate_v4_on_split(
        model, meta, df_rgi_vt, qa_df, paths["images_dir"], masks_lookup, fallbacks_lookup,
        thresholds, device, batch_size=args.batch_size, num_workers=args.num_workers, eval_raw_also=True,
    )

    # Hardcoded Step-0 v3 baseline applies strictly to the 37-morph vocabulary
    if len(labels) == 37:
        step0_val_masked = {"composite": 0.85584, "clutch_auroc": 0.8763, "delta1_acc": 0.9270, "delta1_3plus_acc": 0.8771, "null_auroc": 0.8431, "macro_mAP": 0.6717, "micro_f1": 0.7266}
        step0_val_ens = {"composite": 0.85888, "clutch_auroc": 0.8791, "delta1_acc": 0.9309, "delta1_3plus_acc": 0.8732, "null_auroc": 0.8434, "macro_mAP": 0.6764, "micro_f1": 0.7337}
    else:
        step0_val_masked = None
        step0_val_ens = None

    summary = {
        "evaluated_ckpt": str(args.ckpt),
        "best_epoch": meta.get("global_epoch"),
        "best_stage": meta.get("stage"),
        "best_source": meta.get("best_source", "live"),
        "best_eval_mode": meta.get("best_eval_mode", "masked"),
        "step0_v3_val_masked": step0_val_masked,
        "step0_v3_val_ens": step0_val_ens,
        "val_scores": {k: composite_val_score(v)[1] for k, v in val_res.items()},
        "best_v4_val": meta.get("val_metrics") or composite_val_score(val_res["v4_masked"])[1],
        "gold_test_scores": {k: composite_val_score(v)[1] for k, v in test_res.items()},
        "rgi_val_test_scores": {k: composite_val_score(v)[1] for k, v in rgi_res.items()},
        "eval_seconds": round(time.perf_counter() - t0, 1),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "gold_test_full_report.json").write_text(
        json.dumps({"val": val_res, "gold_test": test_res, "rgi_val_test": rgi_res}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nDone in {time.perf_counter()-t0:.1f}s! Wrote {out_dir / 'summary.json'} & gold_test_full_report.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
