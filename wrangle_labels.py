"""Wrangle all CSVs in data/labels/ into the one-hot format used for training.

Columns H onwards (index 7+) are one-hot binary columns, one per unique visual
gene found across the union of the `genes` lists (recessive heterozygous tags
excluded, while visual morphs whose names contain 'Het'—such as 'Het Red
Axanthic'—are preserved).
"""
import argparse
import ast
import os
import re

import numpy as np
import pandas as pd

# Visual incomplete-dominant morphs whose canonical MorphMarket names start with
# "Het " even though they are visually expressed (not silent recessive carriers).
VISUAL_HET_WHITELIST = frozenset({
    "het red axanthic",
    "het daddy",
    "het russo",
})

# Matches recessive carrier tags like "Het Clown", "100% Het Piebald",
# "66% Het Hypo", "50% Het Albino", "Pos Het Desert Ghost".
RECESSIVE_HET_RE = re.compile(
    r"^(?:\d+%\s+|pos(?:sible)?\s+)?het\s+",
    re.IGNORECASE,
)


def is_recessive_het(gene: str) -> bool:
    name = gene.strip().lower()
    if name in VISUAL_HET_WHITELIST:
        return False
    return bool(RECESSIVE_HET_RE.match(name)) or " het " in name


def load_labels(folder_path: str) -> pd.DataFrame:
    frames = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(folder_path, filename)))
    return pd.concat(frames, ignore_index=True)


def clean_genes(
    labels: pd.DataFrame,
    drop_contradictions: bool = True,
    merge_butter_lesser: bool = False,
    merge_coral_glow: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    labels = labels.copy()
    labels.loc[labels["genes"].isna() | (labels["genes"] == "[]"), "genes"] = '["Normal"]'

    parsed = [ast.literal_eval(g) for g in labels["genes"]]
    cleaned = []
    for lst in parsed:
        visual = [item.strip() for item in lst if item and not is_recessive_het(item)]
        if merge_butter_lesser:
            # Optional legacy merge (off by default — RGI confirmed Butter and Lesser
            # are genetically distinct variants, so keep them separate unless requested).
            visual = ["Lesser/Butter" if g in ("Butter", "Lesser") else g for g in visual]
        if merge_coral_glow:
            # Banana and Coral Glow are confirmed the exact same sex-linked allele
            # (two breeder line names for one mutation); normalize to Banana.
            visual = [
                "Banana" if g == "Coral Glow" else ("Super Banana" if g == "Super Coral Glow" else g)
                for g in visual
            ]
        # Preserve order while deduplicating
        visual = list(dict.fromkeys(visual))
        if not visual:
            visual = ["Normal"]
        cleaned.append(visual)

    labels["genes"] = cleaned

    if drop_contradictions:
        # Biologically impossible combos are a high-precision signature of
        # scraper parent-trait leakage (Sire/Dam chips merged onto the baby):
        #   1) "Normal" co-occurring with any visual morph
        #   2) Any "<Morph>" and "Super <Morph>" on the same snake (e.g. Pastel + Super Pastel,
        #      Orange Dream + Super Orange Dream, Enchi + Super Enchi, Yellow Belly + Super Yellow Belly)
        def _is_contradiction(g_list: list[str]) -> bool:
            s = set(g_list)
            if "Normal" in s and len(s) > 1:
                return True
            for g in s:
                if g.startswith("Super ") and g[6:] in s:
                    return True
            return False

        bad_mask = labels["genes"].apply(_is_contradiction)
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            print(f"Dropped {n_bad:,} biologically contradictory rows "
                  f"(Normal+morph or any <Morph>+Super <Morph>)")
            labels = labels.loc[~bad_mask].reset_index(drop=True)

    union = sorted({gene for lst in labels["genes"] for gene in lst})
    return labels, union


def expand_genes(labels: pd.DataFrame, gene_columns: list[str]) -> pd.DataFrame:
    col_to_idx = {g: i for i, g in enumerate(gene_columns)}
    mat = np.zeros((len(labels), len(gene_columns)), dtype=np.int8)
    for row_idx, gene_list in enumerate(labels["genes"]):
        for gene in gene_list:
            mat[row_idx, col_to_idx[gene]] = 1

    extension = pd.DataFrame(mat, columns=gene_columns)
    extended = pd.concat([labels.reset_index(drop=True), extension], axis=1)
    assert np.array_equal(mat.sum(axis=1), np.array([len(lst) for lst in labels["genes"]]))
    return extended


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/labels/")
    parser.add_argument("--output", default="data/wrangled_gene_df.csv")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Keep only the K most common morphs as columns; drop listings with any morph outside that set.",
    )
    parser.add_argument(
        "--keep-contradictions",
        action="store_true",
        help="Keep biologically impossible rows (Normal+morph, Pastel+Super Pastel).",
    )
    parser.add_argument(
        "--merge-butter-lesser",
        action="store_true",
        help="Optional legacy merge of Butter and Lesser into 'Lesser/Butter' (off by default; genetically distinct).",
    )
    parser.add_argument(
        "--merge-coral-glow",
        action="store_true",
        help="Merge Coral Glow into Banana (and Super Coral Glow into Super Banana; same sex-linked allele).",
    )
    parser.add_argument(
        "--img-dir",
        default=None,
        help="If set, drop rows whose corresponding <index>.png or <index>.jpg does not exist in this directory.",
    )
    args = parser.parse_args()

    labels = load_labels(args.input_dir)
    print(f"Loaded {labels.shape[0]:,} rows from {args.input_dir}")

    if args.img_dir:
        existing = {
            os.path.splitext(f)[0]
            for f in os.listdir(args.img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        before = len(labels)
        labels = labels.loc[labels["index"].astype(str).isin(existing)].reset_index(drop=True)
        print(f"Filtered to existing images in {args.img_dir}: dropped {before - len(labels):,} missing rows ({len(labels):,} kept)")

    labels, gene_columns = clean_genes(
        labels,
        drop_contradictions=not args.keep_contradictions,
        merge_butter_lesser=args.merge_butter_lesser,
        merge_coral_glow=args.merge_coral_glow,
    )
    print(f"Found {len(gene_columns)} unique visual genes (recessive hets excluded)")

    if args.top_k is not None:
        gene_counts = pd.Series(
            [g for lst in labels["genes"] for g in lst]
        ).value_counts()
        top_k = list(gene_counts.head(args.top_k).index)
        top_k_set = set(top_k)
        mask = labels["genes"].apply(lambda lst: set(lst).issubset(top_k_set))
        labels = labels.loc[mask].reset_index(drop=True)
        gene_columns = top_k
        print(f"Filtered to top-{args.top_k} morphs: {labels.shape[0]:,} rows kept")

    extended = expand_genes(labels, gene_columns)
    extended.to_csv(args.output, index=False)
    print(f"Wrote {extended.shape} to {args.output}")


if __name__ == "__main__":
    main()
