"""Deterministic cohort builder for the unsupervised visual-genetic morphospace experiment.

Builds Cohort A (all single-gene listings across all 37 morphs) and Cohort B
(curated exact 2-gene combos: ALL allelic compound pairs + masking recessive
pairs + rich independent 2-gene pairs capped per pair for balanced runtime),
strictly preserving listing-level splits from `top37_clean_splits.csv`.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.dataset import extract_listing_ids, get_gene_columns

KEY_MASKING_PAIRS = frozenset({
    ("Albino", "Piebald"),
    ("Lavender Albino", "Piebald"),
    ("Axanthic (VPI)", "Piebald"),
    ("Clown", "Piebald"),
    ("Hypo", "Piebald"),
    ("Albino", "Lavender Albino"),
    ("Albino", "Ultramel"),
    ("Lavender Albino", "Ultramel"),
    ("Albino", "Axanthic (VPI)"),
    ("Albino", "Clown"),
    ("Albino", "Hypo"),
})


DEFAULT_METADATA_PATH = str(Path(__file__).resolve().parent / "morph_genetics_metadata.json")


def load_genetics_metadata(path: str = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_allelic_pair_map(meta: dict[str, Any]) -> dict[tuple[str, str], str]:
    """Map sorted (morph_a, morph_b) -> confirmed allelic complex name."""
    pair_to_complex: dict[tuple[str, str], str] = {}
    for cname, info in meta["confirmed_allelic_complexes"].items():
        members = info["members_in_top37"]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair = tuple(sorted((members[i], members[j])))
                pair_to_complex[pair] = cname
    return pair_to_complex


def build_cohort_manifest(
    csv_path: str = "data/top37_clean_df.csv",
    split_csv: str = "data/top37_clean_splits.csv",
    metadata_path: str = DEFAULT_METADATA_PATH,
    balanced_listings_per_morph: int = 150,
    min_combo_listings: int = 25,
    max_listings_per_combo: int = 80,
    max_listings_per_allelic_combo: int = 250,
    pilot: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct the deterministic Cohort A + Cohort B image manifest."""
    rng = np.random.default_rng(seed)
    meta = load_genetics_metadata(metadata_path)
    allelic_pair_map = get_allelic_pair_map(meta)

    df = pd.read_csv(csv_path)
    gene_cols = get_gene_columns(df)
    df["listing_id"] = extract_listing_ids(df).astype(str)

    if split_csv and os.path.exists(split_csv):
        sp = pd.read_csv(split_csv, dtype={"listing_id": str, "split": str})
        lid_to_split = dict(zip(sp["listing_id"], sp["split"]))
        df["split"] = df["listing_id"].map(lid_to_split).fillna("unknown")
    else:
        df["split"] = "unknown"

    df["n_genes"] = df[gene_cols].sum(axis=1).astype(int)

    # ---- Cohort A: Single-gene listings (all 37 morphs) ----
    single = df[df["n_genes"] == 1].copy()
    # Identify the single active morph directly from the binary matrix
    single_mat = single[gene_cols].to_numpy(dtype=np.int8)
    morph_idx = np.argmax(single_mat, axis=1)
    single["primary_morph"] = [gene_cols[i] for i in morph_idx]
    single["cohort"] = "single_gene"
    single["pair_key"] = ""
    single["gene_a"] = single["primary_morph"]
    single["gene_b"] = ""
    single["is_allelic_compound"] = False
    single["is_masking_pair"] = False
    single["allelic_complex"] = single["primary_morph"].map(
        lambda m: meta["morphs"][m]["allelic_complex"] or ""
    )

    # Mark balanced single-gene subset (up to K listings per morph)
    balanced_lids: set[str] = set()
    for m in gene_cols:
        lids = np.sort(single.loc[single["primary_morph"] == m, "listing_id"].unique())
        if len(lids) <= balanced_listings_per_morph:
            chosen = lids
        else:
            chosen = rng.choice(lids, size=balanced_listings_per_morph, replace=False)
        balanced_lids.update(chosen.tolist())
    single["in_balanced_single"] = single["listing_id"].isin(balanced_lids)

    if pilot:
        single = single[single["in_balanced_single"]].copy()

    # ---- Cohort B: Exact 2-gene combos (allelic compounds + masking + additive) ----
    two = df[df["n_genes"] == 2].copy()
    parsed_pairs = [tuple(sorted(ast.literal_eval(g))) for g in two["genes"]]
    two["gene_a"] = [p[0] for p in parsed_pairs]
    two["gene_b"] = [p[1] for p in parsed_pairs]
    two["pair_key"] = [f"{a} + {b}" for a, b in parsed_pairs]
    two["primary_morph"] = ""
    two["cohort"] = "two_gene"
    two["allelic_complex"] = [allelic_pair_map.get(p, "") for p in parsed_pairs]
    two["is_allelic_compound"] = two["allelic_complex"] != ""
    two["is_masking_pair"] = [p in KEY_MASKING_PAIRS for p in parsed_pairs]
    two["in_balanced_single"] = False

    pair_listing_counts = (
        two.groupby("pair_key")["listing_id"].nunique().sort_values(ascending=False)
    )
    selected_two_lids: set[str] = set()
    kept_pairs: list[dict[str, Any]] = []

    non_special_kept = 0
    for pair_key, n_lids in pair_listing_counts.items():
        a, b = pair_key.split(" + ")
        pair_tuple = (a, b)
        is_allelic = pair_tuple in allelic_pair_map
        is_masking = pair_tuple in KEY_MASKING_PAIRS

        if is_allelic:
            # Keep every confirmed allelic compound with >= 5 listings
            if n_lids < 5:
                continue
            cap = max_listings_per_allelic_combo
        elif is_masking:
            if n_lids < 5:
                continue
            cap = max_listings_per_combo if not pilot else 40
        else:
            if n_lids < min_combo_listings:
                continue
            if pilot and non_special_kept >= 25:
                continue
            cap = max_listings_per_combo if not pilot else 40
            non_special_kept += 1

        lids = np.sort(two.loc[two["pair_key"] == pair_key, "listing_id"].unique())
        if len(lids) > cap:
            chosen = rng.choice(lids, size=cap, replace=False)
        else:
            chosen = lids
        selected_two_lids.update(chosen.tolist())
        kept_pairs.append({
            "pair_key": pair_key,
            "total_listings": int(n_lids),
            "selected_listings": int(len(chosen)),
            "is_allelic_compound": is_allelic,
            "allelic_complex": allelic_pair_map.get(pair_tuple, ""),
            "is_masking_pair": is_masking,
        })

    two_sel = two[two["listing_id"].isin(selected_two_lids)].copy()

    # Combine and order cleanly
    meta_cols = [
        "index", "listing_id", "split", "cohort", "n_genes",
        "primary_morph", "pair_key", "gene_a", "gene_b",
        "is_allelic_compound", "is_masking_pair", "allelic_complex",
        "in_balanced_single", "price", "birth", "origin", "url",
    ]
    manifest = pd.concat([single, two_sel], ignore_index=True)
    # Deduplicate defensively on index
    manifest = manifest.drop_duplicates(subset=["index"]).reset_index(drop=True)
    ordered_cols = [c for c in meta_cols if c in manifest.columns] + gene_cols
    manifest = manifest[ordered_cols]

    summary = {
        "pilot": pilot,
        "seed": seed,
        "total_images": int(len(manifest)),
        "total_listings": int(manifest["listing_id"].nunique()),
        "single_gene_images": int((manifest["cohort"] == "single_gene").sum()),
        "single_gene_listings": int(manifest.loc[manifest["cohort"] == "single_gene", "listing_id"].nunique()),
        "balanced_single_images": int(manifest["in_balanced_single"].sum()),
        "balanced_single_listings": int(manifest.loc[manifest["in_balanced_single"], "listing_id"].nunique()),
        "two_gene_images": int((manifest["cohort"] == "two_gene").sum()),
        "two_gene_listings": int(manifest.loc[manifest["cohort"] == "two_gene", "listing_id"].nunique()),
        "num_two_gene_pairs": len(kept_pairs),
        "num_allelic_pairs": sum(1 for x in kept_pairs if x["is_allelic_compound"]),
        "num_masking_pairs": sum(1 for x in kept_pairs if x["is_masking_pair"]),
        "single_gene_test_images": int(((manifest["cohort"] == "single_gene") & (manifest["split"] == "test")).sum()),
        "single_gene_test_listings": int(
            manifest.loc[(manifest["cohort"] == "single_gene") & (manifest["split"] == "test"), "listing_id"].nunique()
        ),
        "kept_two_gene_pairs": kept_pairs,
    }
    return manifest, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="data/top37_clean_df.csv")
    p.add_argument("--split-csv", default="data/top37_clean_splits.csv")
    p.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    p.add_argument("--out-csv", default="results/unsupervised_genetics/cohort_manifest.csv")
    p.add_argument("--out-summary", default="results/unsupervised_genetics/cohort_summary.json")
    p.add_argument("--balanced-per-morph", type=int, default=150)
    p.add_argument("--min-combo-listings", type=int, default=25)
    p.add_argument("--max-listings-per-combo", type=int, default=80)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    manifest, summary = build_cohort_manifest(
        csv_path=args.csv,
        split_csv=args.split_csv,
        metadata_path=args.metadata,
        balanced_listings_per_morph=args.balanced_per_morph,
        min_combo_listings=args.min_combo_listings,
        max_listings_per_combo=args.max_listings_per_combo,
        pilot=args.pilot,
        seed=args.seed,
    )
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    manifest.to_csv(args.out_csv, index=False)
    with open(args.out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Cohort manifest ready: {summary['total_images']:,} images "
        f"({summary['total_listings']:,} listings)\n"
        f"  Cohort A (single-gene): {summary['single_gene_images']:,} imgs / "
        f"{summary['single_gene_listings']:,} listings "
        f"(balanced subset: {summary['balanced_single_listings']:,} listings)\n"
        f"  Cohort B (2-gene):      {summary['two_gene_images']:,} imgs / "
        f"{summary['two_gene_listings']:,} listings across {summary['num_two_gene_pairs']} pairs "
        f"({summary['num_allelic_pairs']} allelic, {summary['num_masking_pairs']} masking)\n"
        f"Saved -> {args.out_csv}"
    )


if __name__ == "__main__":
    main()
