"""Whole-Clutch Dataset, BiRefNet Background Randomization, and Packed Collation for v4.

Samples complete sibling clutches per training item so `ClutchDifferentialNet` sees all
clutchmates together in the same batch while packing only valid images into the ConvNeXt
backbone (zero wasted compute on padding slots!).

Key augmentations:
  - Soft BiRefNet foreground compositing onto randomized studio neutral backgrounds
    (black/charcoal/gray/off-white/warm paper) to eliminate breeder-mat shortcuts while
    preserving exact snake hue (`hue=0.0`).
  - Random raw-background retention (`1 - mask_prob`, default 15%) so inference stays
    robust even without segmentation.
  - Random photo sampling across each listing's clean `keep_dorsal` photos each epoch.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, v2

from src.transforms import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_masks_for_ids(masks_dir: Path, needed_ids: set[str]) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Load 128x128 uint8 BiRefNet masks and fallback flags for a set of image_ids."""
    masks: dict[str, np.ndarray] = {}
    fallbacks: dict[str, bool] = {}
    for fp in sorted(masks_dir.glob("mask_chunk_*.npz")):
        d = np.load(fp, allow_pickle=False)
        ids = d["image_ids"]
        m_arr = d["masks"]
        fb_arr = d["fallback"]
        for i, iid in enumerate(ids):
            s = str(iid)
            if s in needed_ids:
                masks[s] = m_arr[i]
                fallbacks[s] = bool(fb_arr[i])
    return masks, fallbacks


def build_clutch_records(
    listings_csv: Path,
    splits_csv: Path,
    qa_parquet: Path,
    images_dir: Path,
    labels: list[str],
    split: str,
    verdicts: tuple[str, ...] = ("keep_dorsal",),
    min_siblings: int = 1,
    usable_oversample: int = 1,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Build per-clutch metadata structures for a split (`train`, `val`, or `test`)."""
    df = pd.read_csv(listings_csv, dtype={"morphmarket_id": str, "clutch_id": str})
    sp = pd.read_csv(splits_csv, dtype={"morphmarket_id": str, "clutch_id": str})
    qa = pd.read_parquet(qa_parquet)

    df = df.merge(
        sp[["morphmarket_id", "v4_split", "in_usable_clutch", "clutch_v3_clean"]],
        on="morphmarket_id",
        how="inner",
    )
    df = df[df["v4_split"] == split].copy()

    qa_sub = qa[qa["qa_verdict"].isin(verdicts)].sort_values(["morphmarket_id", "img_idx"])
    imgs_by_lid: dict[str, list[tuple[str, str]]] = {}
    for mid, iid, fname in zip(qa_sub["morphmarket_id"].astype(str), qa_sub["image_id"].astype(str), qa_sub["file"].astype(str)):
        fp = str(images_dir / fname)
        imgs_by_lid.setdefault(mid, []).append((iid, fp))

    lbl_to_j = {m: j for j, m in enumerate(labels)}
    num_labels = len(labels)

    clutches: list[dict[str, Any]] = []
    needed_img_ids: set[str] = set()

    for cid, g in df.groupby("clutch_id"):
        members = []
        for r in g.itertuples(index=False):
            img_list = imgs_by_lid.get(r.morphmarket_id)
            if not img_list:
                continue
            vis = json.loads(r.own_traits_visual) if isinstance(r.own_traits_visual, str) and r.own_traits_visual.strip() else ["Normal"]
            target = np.zeros(num_labels, dtype=np.float32)
            for m in vis:
                if m in lbl_to_j:
                    target[lbl_to_j[m]] = 1.0
            # Keep `Normal` strictly 0 when any non-Normal visual gene is present
            if "Normal" in lbl_to_j and len(vis) > 0 and vis != ["Normal"]:
                target[lbl_to_j["Normal"]] = 0.0
            members.append({
                "morphmarket_id": r.morphmarket_id,
                "images": img_list,  # list of (image_id, full_path)
                "target": target,
                "vis_set": frozenset(vis),
                "n_visual_genes": int(r.n_visual_genes),
                "rgi_confirmed": (r.rgi_status == "confirmed_self"),
            })
            for iid, _ in img_list:
                needed_img_ids.add(iid)

        if len(members) < min_siblings:
            continue

        is_usable = bool(g["in_usable_clutch"].iloc[0])
        rec = {
            "clutch_id": str(cid),
            "is_usable": is_usable,
            "members": members,
        }
        clutches.append(rec)
        if is_usable and usable_oversample > 1:
            for _ in range(usable_oversample - 1):
                clutches.append(rec)

    return clutches, needed_img_ids


class ClutchTrainDataset(Dataset):
    """Yields one whole clutch per item (subsampled to `max_sibs` if larger)."""

    def __init__(
        self,
        clutches: list[dict[str, Any]],
        masks_lookup: dict[str, np.ndarray],
        fallbacks_lookup: dict[str, bool],
        image_size: int,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        num_labels: int,
        labels: list[str],
        max_sibs: int = 8,
        mask_prob: float = 0.85,
        random_bg_prob: float = 0.70,
        singleton_drop_prob: float = 0.05,
    ):
        self.clutches = clutches
        self.masks_lookup = masks_lookup
        self.fallbacks_lookup = fallbacks_lookup
        self.image_size = image_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.num_labels = num_labels
        self.lbl_to_j = {m: j for j, m in enumerate(labels)}
        self.max_sibs = max_sibs
        self.mask_prob = mask_prob
        self.random_bg_prob = random_bg_prob
        self.singleton_drop_prob = singleton_drop_prob

        self.pre_tf = v2.Compose([
            v2.ToImage(),
            PadToSquare(fill=128),
            v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ])
        self.geo_color_tf = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomAffine(
                degrees=18,
                translate=(0.05, 0.05),
                scale=(0.92, 1.08),
                interpolation=InterpolationMode.BILINEAR,
                fill=0.5,
            ),
            # Preserve hue strictly (hue=0.0) so subtle color morphs stay faithful
            v2.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.06, hue=0.0),
        ])

    def __len__(self) -> int:
        return len(self.clutches)

    def _load_and_augment(self, image_id: str, file_path: str) -> torch.Tensor:
        with Image.open(file_path) as im:
            x = self.pre_tf(im.convert("RGB"))  # (3, H, W) in [0, 1]

        # Soft BiRefNet background compositing BEFORE geometric augmentations so mask & image stay aligned
        if self.mask_prob > 0.0 and random.random() < self.mask_prob:
            m_u8 = self.masks_lookup.get(image_id)
            is_fb = self.fallbacks_lookup.get(image_id, True)
            if m_u8 is not None and not is_fb:
                m = torch.from_numpy(m_u8.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
                m = F.interpolate(m, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)[0]
                if random.random() < self.random_bg_prob:
                    # Realistic studio backdrop (black/charcoal/gray/white/warm neutral)
                    base_val = random.uniform(0.08, 0.94)
                    bg = torch.tensor([
                        min(1.0, max(0.0, base_val + random.uniform(-0.03, 0.03))),
                        min(1.0, max(0.0, base_val + random.uniform(-0.03, 0.03))),
                        min(1.0, max(0.0, base_val + random.uniform(-0.03, 0.03))),
                    ], dtype=torch.float32).view(3, 1, 1)
                else:
                    bg = 0.5
                x = m * x + (1.0 - m) * bg

        x = self.geo_color_tf(x)
        x = (x - self.mean) / self.std
        return x

    def __getitem__(self, idx: int) -> dict[str, Any]:
        c = self.clutches[idx]
        members = list(c["members"])
        random.shuffle(members)

        # Occasional singleton dropout keeps single-snake inference well-calibrated
        if len(members) > 1 and random.random() < self.singleton_drop_prob:
            members = members[:1]
        elif len(members) > self.max_sibs:
            members = members[: self.max_sibs]

        imgs = []
        targets = []
        vis_sets = []
        n_genes = []
        for m in members:
            iid, fp = random.choice(m["images"])
            imgs.append(self._load_and_augment(iid, fp))
            targets.append(m["target"])
            vis_sets.append(m["vis_set"])
            n_genes.append(m["n_visual_genes"])

        # Precompute exact +1 visual gene pair matrix (S, S, K) for extra ranking weight
        s = len(members)
        delta1 = np.zeros((s, s, self.num_labels), dtype=np.bool_)
        for i in range(s):
            si = vis_sets[i]
            for j in range(s):
                if i == j:
                    continue
                sj = vis_sets[j]
                added = None
                if len(si) == len(sj) + 1 and sj.issubset(si) and "Normal" not in sj:
                    added = next(iter(si - sj))
                elif sj == frozenset({"Normal"}) and len(si) == 1 and si != sj:
                    added = next(iter(si))
                if added is not None and added in self.lbl_to_j:
                    delta1[i, j, self.lbl_to_j[added]] = True

        return {
            "images": imgs,  # list of (3, H, W)
            "targets": torch.from_numpy(np.stack(targets, axis=0)),  # (S, K)
            "n_genes": torch.tensor(n_genes, dtype=torch.long),      # (S,)
            "delta1": torch.from_numpy(delta1),                      # (S, S, K)
        }


def collate_clutches(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pack variable-size clutches tightly for backbone forward + padded target tensors."""
    B = len(batch)
    max_s = max(len(item["images"]) for item in batch)
    K = batch[0]["targets"].shape[-1]

    flat_imgs = []
    clutch_idx = []
    slot_idx = []
    targets = torch.zeros((B, max_s, K), dtype=torch.float32)
    n_genes = torch.zeros((B, max_s), dtype=torch.long)
    clutch_mask = torch.zeros((B, max_s), dtype=torch.bool)
    delta1 = torch.zeros((B, max_s, max_s, K), dtype=torch.bool)

    for b, item in enumerate(batch):
        s = len(item["images"])
        for slot, im in enumerate(item["images"]):
            flat_imgs.append(im)
            clutch_idx.append(b)
            slot_idx.append(slot)
        targets[b, :s] = item["targets"]
        n_genes[b, :s] = item["n_genes"]
        clutch_mask[b, :s] = True
        delta1[b, :s, :s] = item["delta1"]

    return {
        "flat_images": torch.stack(flat_imgs, dim=0),
        "clutch_index": torch.tensor(clutch_idx, dtype=torch.long),
        "slot_index": torch.tensor(slot_idx, dtype=torch.long),
        "batch_clutches": B,
        "max_sibs": max_s,
        "targets": targets,
        "n_genes": n_genes,
        "clutch_mask": clutch_mask,
        "delta1": delta1,
    }


class EvalImageDataset(Dataset):
    """Flat evaluation dataset over all clean dorsal images (raw or BiRefNet-masked)."""

    def __init__(
        self,
        records: list[tuple[str, str, str]],  # (image_id, morphmarket_id, file_path)
        image_size: int,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        masks_lookup: dict[str, np.ndarray] | None = None,
        fallbacks_lookup: dict[str, bool] | None = None,
    ):
        self.records = records
        self.image_size = image_size
        self.masks_lookup = masks_lookup
        self.fallbacks_lookup = fallbacks_lookup or {}
        self.pre_tf = v2.Compose([
            v2.ToImage(),
            PadToSquare(fill=128),
            v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ])
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        iid, mid, fp = self.records[idx]
        with Image.open(fp) as im:
            x = self.pre_tf(im.convert("RGB"))
        if self.masks_lookup is not None and not self.fallbacks_lookup.get(iid, False):
            m_u8 = self.masks_lookup.get(iid)
            if m_u8 is not None:
                m = torch.from_numpy(m_u8.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
                m = F.interpolate(m, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)[0]
                x = m * x + (1.0 - m) * 0.5
        x = (x - self.mean) / self.std
        return x, idx
