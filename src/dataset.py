"""Fast dataset & deterministic multi-label stratified group splitting."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, v2

from src.transforms import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True

META_COLUMNS = frozenset({"index", "genes", "sex", "origin", "price", "birth", "url", "split"})


def load_masks_aligned(
    masks_dir: str | Path,
    img_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load 128x128 uint8 BiRefNet masks aligned 1:1 to `img_ids` (zero dict overhead in forked workers).

    Returns:
      - masks_arr: (N, 128, 128) uint8
      - has_valid_mask: (N,) bool (True when mask exists and was NOT a fallback)
    """
    n = len(img_ids)
    masks_arr = np.zeros((n, 128, 128), dtype=np.uint8)
    has_valid = np.zeros(n, dtype=bool)
    id_to_rows: dict[str, list[int]] = {}
    for i, iid in enumerate(img_ids):
        id_to_rows.setdefault(str(iid), []).append(i)

    mdir = Path(masks_dir)
    if not mdir.exists():
        return masks_arr, has_valid

    matched = 0
    for fp in sorted(mdir.glob("*.npz")):
        d = np.load(fp, allow_pickle=False)
        id_key = "image_ids" if "image_ids" in d.files else ("img_ids" if "img_ids" in d.files else d.files[0])
        fb_key = "fallback" if "fallback" in d.files else ("mask_fallback" if "mask_fallback" in d.files else None)
        ids_c = d[id_key]
        m_c = d["masks"]
        fb_c = d[fb_key] if fb_key is not None else np.zeros(len(ids_c), dtype=bool)
        for j, iid in enumerate(ids_c):
            rows = id_to_rows.get(str(iid))
            if rows is not None and not bool(fb_c[j]):
                mj = m_c[j]
                for r in rows:
                    if not has_valid[r]:
                        masks_arr[r] = mj
                        has_valid[r] = True
                        matched += 1
    print(f"Loaded {matched:,}/{n:,} valid BiRefNet 128x128 masks from {mdir} ({masks_arr.nbytes / 1e9:.2f} GB RAM)", flush=True)
    return masks_arr, has_valid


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
    """Fast NumPy-backed multi-label image dataset with optional BiRefNet background randomization."""

    def __init__(
        self,
        labels_df: pd.DataFrame,
        img_dir: str,
        gene_cols: Sequence[str] | None = None,
        indices: np.ndarray | Sequence[int] | None = None,
        transform=None,
        img_ext: str = "auto",
        masks_arr: np.ndarray | None = None,
        has_valid_mask: np.ndarray | None = None,
        mask_prob: float = 0.0,
        random_bg_prob: float = 0.70,
        image_size: int = 384,
        norm_mean: Sequence[float] | None = None,
        norm_std: Sequence[float] | None = None,
        blur_prob: float = 0.15,
    ):
        sub_df = labels_df.iloc[indices] if indices is not None else labels_df
        gene_cols = list(gene_cols) if gene_cols is not None else get_gene_columns(sub_df)

        self.img_ids = sub_df["index"].astype(str).to_numpy()
        self.labels = np.ascontiguousarray(sub_df[gene_cols].to_numpy(dtype=np.float32))
        self.img_dir = img_dir
        self.transform = transform
        self.gene_cols = gene_cols
        self.masks_arr = masks_arr
        self.has_valid_mask = has_valid_mask
        self.mask_prob = float(mask_prob)
        self.random_bg_prob = float(random_bg_prob)
        self.image_size = int(image_size)
        if img_ext == "auto" and len(self.img_ids) > 0:
            self.img_ext = _detect_img_ext(img_dir, self.img_ids[0])
        else:
            self.img_ext = img_ext if img_ext.startswith(".") else f".{img_ext}"

        # Mask-aware split pipeline: letterbox -> resize -> soft-mask composite -> geo/color aug -> normalize
        self._use_mask_pipeline = (self.masks_arr is not None and self.has_valid_mask is not None and self.mask_prob > 0.0)
        if self._use_mask_pipeline:
            assert norm_mean is not None and norm_std is not None
            self.mean = torch.tensor(list(norm_mean), dtype=torch.float32).view(3, 1, 1)
            self.std = torch.tensor(list(norm_std), dtype=torch.float32).view(3, 1, 1)
            self.pre_tf = v2.Compose([
                v2.ToImage(),
                PadToSquare(fill=128),
                v2.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
            ])
            post_ops: list = [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.5),
                v2.RandomAffine(
                    degrees=20,
                    translate=(0.06, 0.06),
                    scale=(0.90, 1.10),
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.5,
                ),
                v2.ColorJitter(brightness=0.14, contrast=0.14, saturation=0.06, hue=0.0),
            ]
            if blur_prob > 0.0:
                post_ops.append(v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=blur_prob))
            post_ops.append(v2.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.5))
            self.post_tf = v2.Compose(post_ops)

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int):
        img_path = os.path.join(self.img_dir, f"{self.img_ids[idx]}{self.img_ext}")
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        if self._use_mask_pipeline:
            x = self.pre_tf(image)  # (3, H, W) in [0, 1]
            if self.has_valid_mask[idx] and random.random() < self.mask_prob:
                m = torch.from_numpy(self.masks_arr[idx].astype(np.float32) * (1.0 / 255.0)).unsqueeze(0).unsqueeze(0)
                m = F.interpolate(m, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)[0]
                if random.random() < self.random_bg_prob:
                    bv = random.uniform(0.08, 0.94)
                    bg = torch.tensor([
                        min(1.0, max(0.0, bv + random.uniform(-0.03, 0.03))),
                        min(1.0, max(0.0, bv + random.uniform(-0.03, 0.03))),
                        min(1.0, max(0.0, bv + random.uniform(-0.03, 0.03))),
                    ], dtype=torch.float32).view(3, 1, 1)
                else:
                    bg = 0.5
                x = m * x + (1.0 - m) * bg
            x = self.post_tf(x)
            image = (x - self.mean) / self.std
        elif self.transform is not None:
            image = self.transform(image)
        labels = torch.from_numpy(self.labels[idx].copy())
        return image, labels


class CachedValDataset(Dataset):
    """RAM-cached uint8 letterboxed validation dataset (eliminates repeated JPEG decode every epoch).

    For 39k images @ 384px uint8, uses ~17.2 GB RAM (fits cleanly on Colab A100 80 GB High-RAM).
    Returns uint8 `(3, H, W)` tensors to be normalized on-GPU inside `evaluate` / `evaluate_dual`.
    """

    def __init__(self, images_u8: torch.Tensor, labels: np.ndarray):
        self.images_u8 = images_u8  # (N, 3, H, W) uint8
        self.labels = np.ascontiguousarray(labels, dtype=np.float32)

    @classmethod
    def build(
        cls,
        labels_df: pd.DataFrame,
        img_dir: str,
        gene_cols: Sequence[str],
        indices: np.ndarray,
        image_size: int,
        crop_mode: str = "letterbox",
        num_workers: int = 8,
    ) -> "CachedValDataset":
        import time as _time
        from torch.utils.data import DataLoader as _DL

        ops: list = [v2.ToImage()]
        if crop_mode == "letterbox":
            ops.append(PadToSquare(fill=128))
            ops.append(v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True))
        elif crop_mode == "squash":
            ops.append(v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True))
        else:
            ops.append(v2.Resize(int(image_size * 1.14), antialias=True))
            ops.append(v2.CenterCrop(image_size))
        tf_u8 = v2.Compose(ops)

        tmp_ds = PythonGeneDataset(labels_df, img_dir, gene_cols=gene_cols, indices=indices, transform=tf_u8)
        n = len(tmp_ds)
        t0 = _time.perf_counter()
        print(f"Pre-caching {n:,} val images @ {image_size}px uint8 into RAM (~{n*3*image_size*image_size/1e9:.1f} GB) ...", flush=True)
        buf = torch.empty((n, 3, image_size, image_size), dtype=torch.uint8)
        dl = _DL(tmp_ds, batch_size=128, shuffle=False, num_workers=num_workers, pin_memory=False)
        pos = 0
        for imgs_b, _ in dl:
            b = imgs_b.size(0)
            buf[pos : pos + b] = imgs_b
            pos += b
        print(f"Cached {n:,} val images in RAM in {_time.perf_counter()-t0:.1f}s.", flush=True)
        return cls(buf, tmp_ds.labels)

    def __len__(self) -> int:
        return self.images_u8.size(0)

    def __getitem__(self, idx: int):
        return self.images_u8[idx], torch.from_numpy(self.labels[idx])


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
