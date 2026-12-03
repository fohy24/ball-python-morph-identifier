"""Fast dataset & deterministic multi-label stratified group splitting."""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

META_COLUMNS = frozenset({"index", "genes", "sex", "origin", "price", "birth", "url", "split"})


def get_gene_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered binary morph label columns (backward-compatible with top37_gene_df.csv)."""
    return [c for c in df.columns if c not in META_COLUMNS]


def extract_listing_ids(df: pd.DataFrame) -> pd.Series:
    return df["index"].astype(str).str.split("-").str[0]


def _detect_img_ext(img_dir: str, sample_id: str) -> str:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        if os.path.exists(os.path.join(img_dir, f"{sample_id}{ext}")):
            return ext
    return ".png"


class PythonGeneDataset(Dataset):
    """Fast NumPy-backed multi-label image dataset (no per-item pandas .iloc overhead)."""

    def __init__(
        self,
        labels_df: pd.DataFrame,
        img_dir: str,
        gene_cols: Sequence[str] | None = None,
        indices: np.ndarray | Sequence[int] | None = None,
        transform=None,
        img_ext: str = "auto",
    ):
        sub_df = labels_df.iloc[indices] if indices is not None else labels_df
        gene_cols = list(gene_cols) if gene_cols is not None else get_gene_columns(sub_df)

        self.img_ids = sub_df["index"].astype(str).to_numpy()
        self.labels = np.ascontiguousarray(sub_df[gene_cols].to_numpy(dtype=np.float32))
        self.img_dir = img_dir
        self.transform = transform
        self.gene_cols = gene_cols
        if img_ext == "auto" and len(self.img_ids) > 0:
            self.img_ext = _detect_img_ext(img_dir, self.img_ids[0])
        else:
            self.img_ext = img_ext if img_ext.startswith(".") else f".{img_ext}"

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int):
        img_path = os.path.join(self.img_dir, f"{self.img_ids[idx]}{self.img_ext}")
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        labels = torch.from_numpy(self.labels[idx].copy())
        return image, labels


def _stratified_group_split_indices(
    listing_ids: np.ndarray,
    label_matrix: np.ndarray,
    ratios: tuple[float, float, float] = (0.68, 0.17, 0.15),
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterative multi-label stratified split at the listing level (zero leakage).

    Assigns whole listings (groups) to train/val/test by greedily balancing the
    rarest remaining morph first, matching `ratios` across every class.
    """
    rng = np.random.default_rng(seed)
    unique_lids, inv = np.unique(listing_ids, return_inverse=True)
    n_groups = len(unique_lids)
    n_classes = label_matrix.shape[1]

    # Listing-level binary label matrix + image count per listing
    group_counts = np.bincount(inv, minlength=n_groups).astype(np.float64)
    group_labels = np.zeros((n_groups, n_classes), dtype=np.float64)
    # Weight each listing by its image count so image-level class ratios balance
    for c in range(n_classes):
        group_labels[:, c] = np.bincount(inv, weights=label_matrix[:, c], minlength=n_groups)

    ratios_arr = np.asarray(ratios, dtype=np.float64)
    ratios_arr = ratios_arr / ratios_arr.sum()
    n_splits = len(ratios_arr)

    desired_total = ratios_arr * len(listing_ids)
    desired_class = np.outer(ratios_arr, group_labels.sum(axis=0))  # (S, C)
    assigned = np.full(n_groups, -1, dtype=np.int32)
    remaining_groups = np.ones(n_groups, dtype=bool)

    # Shuffle group order once for deterministic tie-breaking
    perm = rng.permutation(n_groups)
    order_rank = np.empty(n_groups, dtype=np.int64)
    order_rank[perm] = np.arange(n_groups)

    # Greedily assign groups carrying the rarest remaining positive class first
    while remaining_groups.any():
        rem_idx = np.flatnonzero(remaining_groups)
        rem_class_totals = group_labels[rem_idx].sum(axis=0)
        pos_classes = np.flatnonzero(rem_class_totals > 0)
        if len(pos_classes) == 0:
            # All-zero label rows (if any)
            for g in rem_idx[np.argsort(order_rank[rem_idx])]:
                s = int(np.argmax(desired_total))
                assigned[g] = s
                remaining_groups[g] = False
                desired_total[s] -= group_counts[g]
            break

        rarest_c = pos_classes[int(np.argmin(rem_class_totals[pos_classes]))]
        cand = rem_idx[group_labels[rem_idx, rarest_c] > 0]
        cand = cand[np.argsort(order_rank[cand])]

        for g in cand:
            # Pick split with largest remaining need for rarest_c (tie-break by total need)
            scores = desired_class[:, rarest_c]
            max_score = scores.max()
            best_splits = np.flatnonzero(np.isclose(scores, max_score, atol=1e-9))
            if len(best_splits) > 1:
                s = int(best_splits[int(np.argmax(desired_total[best_splits]))])
            else:
                s = int(best_splits[0])

            assigned[g] = s
            remaining_groups[g] = False
            desired_total[s] -= group_counts[g]
            desired_class[s] -= group_labels[g]

    row_splits = assigned[inv]
    return (
        np.flatnonzero(row_splits == 0),
        np.flatnonzero(row_splits == 1),
        np.flatnonzero(row_splits == 2),
    )


def get_splits(
    df: pd.DataFrame,
    gene_cols: Sequence[str],
    split_csv: str | None = None,
    legacy_split: bool = False,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) grouped strictly by listing_id.

    - If `split_csv` exists, loads the saved listing_id -> split mapping so splits
      never drift if rows are later filtered.
    - If `legacy_split=True`, reproduces the exact GroupShuffleSplit(random_state=123)
      used to train v1/v2 checkpoints.
    - Otherwise builds a multi-label stratified group split (68% / 17% / 15%) and
      persists it to `split_csv` if provided.
    """
    listing_ids = extract_listing_ids(df).to_numpy()

    if split_csv and os.path.exists(split_csv):
        sp = pd.read_csv(split_csv, dtype={"listing_id": str, "split": str})
        lid_to_split = dict(zip(sp["listing_id"], sp["split"]))
        mapped = pd.Series(listing_ids).map(lid_to_split)
        missing = int(mapped.isna().sum())
        if missing > 0:
            raise ValueError(
                f"Split file {split_csv} is missing {missing} rows from the CSV. "
                f"Delete or regenerate the split file."
            )
        train_idx = np.flatnonzero(mapped.to_numpy() == "train")
        val_idx = np.flatnonzero(mapped.to_numpy() == "val")
        test_idx = np.flatnonzero(mapped.to_numpy() == "test")
        return train_idx, val_idx, test_idx

    if legacy_split:
        gss = GroupShuffleSplit(n_splits=1, train_size=0.85, random_state=seed)
        train_val_idx, test_idx = next(gss.split(df, groups=listing_ids))
        train_val_lids = listing_ids[train_val_idx]
        gss_val = GroupShuffleSplit(n_splits=1, train_size=0.80, random_state=seed)
        tr_sub, va_sub = next(gss_val.split(train_val_idx, groups=train_val_lids))
        train_idx = train_val_idx[tr_sub]
        val_idx = train_val_idx[va_sub]
    else:
        label_mat = df[list(gene_cols)].to_numpy(dtype=np.float32)
        train_idx, val_idx, test_idx = _stratified_group_split_indices(
            listing_ids, label_mat, ratios=(0.68, 0.17, 0.15), seed=seed
        )

    if split_csv:
        os.makedirs(os.path.dirname(split_csv) or ".", exist_ok=True)
        rows = []
        for split_name, idxs in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            for lid in np.unique(listing_ids[idxs]):
                rows.append((lid, split_name))
        pd.DataFrame(rows, columns=["listing_id", "split"]).to_csv(split_csv, index=False)

    return train_idx, val_idx, test_idx
