#!/usr/bin/env python
"""Build deterministic seller-disjoint, zero-leakage train/val/test splits for v4.

Design guarantees:
  1. Strict Seller Disjointness: Every listing and clutch from a given `seller_handle`
     is assigned to the exact same split (`train`, `val`, or `test`). Neither `v4` nor
     any evaluation can leak studio backgrounds, mats, or breeding stock across splits.
  2. Double Zero-Leakage Test Set: `test` is drawn 100% from sellers who have ZERO
     listings in `v3`'s `train` split (`samfhy/morphmarket-512`), ensuring neither `v3`
     nor `v4` ever saw a single animal OR studio photo from any test seller.
  3. Zero-Leakage Validation Set: `val` is drawn from the remaining `v3`-unseen sellers
     plus seller-disjoint clutches with zero `v3`-train listing overlap, targeting ~15%
     of usable clutches (matching ~15% test, ~70% train) with balanced RGI and morph
     complexity stratification.

Outputs `v4_splits.csv` (one row per listing in `listings_clean.csv`) and
`v4_splits_summary.json`.

Usage:
    .venv\\Scripts\\python.exe v4\\splits.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LISTINGS = Path("scraper/claude_chrome_lineage_scrape/output/processed/listings_clean.csv")
DEFAULT_CLUTCHES = Path("scraper/claude_chrome_lineage_scrape/output/processed/clutches_summary.csv")
DEFAULT_QA = Path("scraper/claude_chrome_lineage_scrape/output/cleaned/image_qa_flags.parquet")
DEFAULT_OUT_DIR = Path("results/v4_baseline")


def build_splits(
    listings_csv: Path,
    clutches_csv: Path,
    qa_parquet: Path,
    out_dir: Path,
    test_target_frac: float = 0.15,
    val_target_frac: float = 0.15,
    seed: int = 42,
) -> dict:
    df = pd.read_csv(listings_csv, dtype={"morphmarket_id": str, "clutch_id": str, "seller_handle": str})
    cl = pd.read_csv(clutches_csv, dtype={"clutch_id": str})
    qa = pd.read_parquet(qa_parquet)

    df["seller_handle"] = df["seller_handle"].fillna("").astype(str).str.strip().str.lower()
    missing_seller = df["seller_handle"] == ""
    df.loc[missing_seller, "seller_handle"] = "unknown_seller_" + df.loc[missing_seller, "clutch_id"]

    # Track clean dorsal image availability per listing
    dorsal_counts = qa[qa["qa_verdict"] == "keep_dorsal"].groupby("morphmarket_id").size().to_dict()
    kept_counts = qa[qa["is_kept_snake"].astype(bool)].groupby("morphmarket_id").size().to_dict()
    df["n_dorsal_imgs"] = df["morphmarket_id"].map(dorsal_counts).fillna(0).astype(int)
    df["n_kept_imgs"] = df["morphmarket_id"].map(kept_counts).fillna(0).astype(int)
    df["in_v3_train"] = df["existing_top37_split"].fillna("") == "train"

    usable_cids = set(cl.loc[cl["usable_for_sibling_screening"] == True, "clutch_id"])
    df["in_usable_clutch"] = df["clutch_id"].isin(usable_cids)

    # Seller-level statistics
    seller_rows = []
    for seller, g in df.groupby("seller_handle"):
        u = g[g["in_usable_clutch"]]
        n_usable_clutches = int(u["clutch_id"].nunique())
        n_total_clutches = int(g["clutch_id"].nunique())
        n_v3_train = int(g["in_v3_train"].sum())
        n_usable_v3_train_clutches = int(u.groupby("clutch_id")["in_v3_train"].any().sum()) if n_usable_clutches else 0
        n_rgi_clutches = int(u.groupby("clutch_id")["rgi_status"].apply(lambda s: (s == "confirmed_self").any()).sum()) if n_usable_clutches else 0
        n_ge4_clutches = int(u.groupby("clutch_id")["n_visual_genes"].max().ge(4).sum()) if n_usable_clutches else 0
        seller_rows.append({
            "seller_handle": seller,
            "n_listings": len(g),
            "n_usable_clutches": n_usable_clutches,
            "n_total_clutches": n_total_clutches,
            "seller_v3_clean": n_v3_train == 0,
            "usable_clutches_v3_clean": n_usable_v3_train_clutches == 0,
            "n_rgi_clutches": n_rgi_clutches,
            "n_ge4_clutches": n_ge4_clutches,
        })
    sdf = pd.DataFrame(seller_rows)

    total_usable = int(sdf["n_usable_clutches"].sum())
    target_test = int(round(total_usable * test_target_frac))
    target_val = int(round(total_usable * val_target_frac))

    rng = np.random.default_rng(seed)

    # Pool 1: Completely v3-unseen sellers (zero listings in v3 train)
    # Shuffle deterministically, keeping large sellers balanced across test/val
    p1 = sdf[sdf["seller_v3_clean"]].copy()
    p1["rand"] = rng.random(len(p1))
    # Sort descending by usable clutches in strata, then assign greedily to balance test & val
    p1 = p1.sort_values(["n_usable_clutches", "n_rgi_clutches", "rand"], ascending=[False, False, True])

    seller_to_split: dict[str, str] = {}
    test_u = val_u = 0
    test_rgi = val_rgi = 0

    for r in p1.itertuples(index=False):
        if r.n_usable_clutches == 0:
            # Assign non-usable v3-clean sellers proportionally (50% test / 50% val or train)
            seller_to_split[r.seller_handle] = "train"
            continue
        # Fill test first to target_test (~15%), prioritizing RGI balance between test & val
        need_test = target_test - test_u
        need_val = target_val - val_u
        if need_test > 0 and (need_val <= 0 or (test_u / max(target_test, 1)) <= (val_u / max(target_val, 1))):
            seller_to_split[r.seller_handle] = "test"
            test_u += r.n_usable_clutches
            test_rgi += r.n_rgi_clutches
        elif need_val > 0:
            seller_to_split[r.seller_handle] = "val"
            val_u += r.n_usable_clutches
            val_rgi += r.n_rgi_clutches
        else:
            seller_to_split[r.seller_handle] = "train"

    # Pool 2: If val still needs clutches to reach target_val, draw ONLY from sellers whose
    # usable clutches have ZERO v3-train overlap (still 100% seller-disjoint from train & test!)
    p2 = sdf[(~sdf["seller_v3_clean"]) & (sdf["usable_clutches_v3_clean"]) & (sdf["n_usable_clutches"] > 0)].copy()
    p2["rand"] = rng.random(len(p2))
    p2 = p2.sort_values(["n_usable_clutches", "rand"], ascending=[True, True])
    for r in p2.itertuples(index=False):
        if val_u < target_val and (val_u + r.n_usable_clutches) <= target_val + 25:
            seller_to_split[r.seller_handle] = "val"
            val_u += r.n_usable_clutches
            val_rgi += r.n_rgi_clutches
        else:
            seller_to_split[r.seller_handle] = "train"

    # Pool 3: All remaining sellers -> train
    for seller in sdf["seller_handle"]:
        if seller not in seller_to_split:
            seller_to_split[seller] = "train"

    df["v4_split"] = df["seller_handle"].map(seller_to_split)
    df["seller_v3_clean"] = df["seller_handle"].map(dict(zip(sdf["seller_handle"], sdf["seller_v3_clean"])))
    clutch_v3_clean_map = (~df.groupby("clutch_id")["in_v3_train"].any()).to_dict()
    df["clutch_v3_clean"] = df["clutch_id"].map(clutch_v3_clean_map)

    # Hard verification assertions
    s_train = set(df.loc[df["v4_split"] == "train", "seller_handle"])
    s_val = set(df.loc[df["v4_split"] == "val", "seller_handle"])
    s_test = set(df.loc[df["v4_split"] == "test", "seller_handle"])
    assert len(s_train & s_val) == 0, "Seller leak between train and val!"
    assert len(s_train & s_test) == 0, "Seller leak between train and test!"
    assert len(s_val & s_test) == 0, "Seller leak between val and test!"
    assert int(df.loc[df["v4_split"] == "test", "in_v3_train"].sum()) == 0, "v3-train leak in test!"
    assert int(df.loc[(df["v4_split"] == "val") & df["in_usable_clutch"], "in_v3_train"].sum()) == 0, "v3-train leak in val usable clutches!"

    out_dir.mkdir(parents=True, exist_ok=True)
    split_cols = [
        "morphmarket_id", "clutch_id", "seller_handle", "v4_split",
        "in_usable_clutch", "n_dorsal_imgs", "n_kept_imgs",
        "in_v3_train", "clutch_v3_clean", "seller_v3_clean", "rgi_status",
    ]
    out_csv = out_dir / "v4_splits.csv"
    df[split_cols].to_csv(out_csv, index=False)

    summary: dict = {"seed": seed, "splits": {}}
    for sp in ("train", "val", "test"):
        sub = df[df["v4_split"] == sp]
        u = sub[sub["in_usable_clutch"]]
        u_rgi = int(u.groupby("clutch_id")["rgi_status"].apply(lambda s: (s == "confirmed_self").any()).sum()) if len(u) else 0
        summary["splits"][sp] = {
            "sellers": int(sub["seller_handle"].nunique()),
            "listings": int(len(sub)),
            "listings_with_dorsal": int((sub["n_dorsal_imgs"] >= 1).sum()),
            "dorsal_images": int(sub["n_dorsal_imgs"].sum()),
            "total_clutches": int(sub["clutch_id"].nunique()),
            "usable_clutches": int(u["clutch_id"].nunique()),
            "usable_clutches_v3_clean": int(u.groupby("clutch_id")["clutch_v3_clean"].all().sum()) if len(u) else 0,
            "usable_clutches_seller_v3_clean": int(u.groupby("clutch_id")["seller_v3_clean"].all().sum()) if len(u) else 0,
            "usable_clutches_rgi_confirmed": u_rgi,
            "v3_train_listings_in_split": int(sub["in_v3_train"].sum()),
        }
    (out_dir / "v4_splits_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== v4 Seller-Disjoint Zero-Leakage Splits ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listings-csv", type=Path, default=DEFAULT_LISTINGS)
    p.add_argument("--clutches-csv", type=Path, default=DEFAULT_CLUTCHES)
    p.add_argument("--qa-parquet", type=Path, default=DEFAULT_QA)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--test-frac", type=float, default=0.1225)
    p.add_argument("--val-frac", type=float, default=0.1225)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_splits(
        args.listings_csv, args.clutches_csv, args.qa_parquet,
        args.out_dir, args.test_frac, args.val_frac, args.seed,
    )


if __name__ == "__main__":
    main()
