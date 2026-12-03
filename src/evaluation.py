"""Fast vectorized evaluation, exact PR-curve thresholding, and listing aggregation."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.amp import autocast

from src.transforms import predict_probs_tta


def compute_map_from_arrays(
    targets: np.ndarray,
    probs: np.ndarray,
) -> tuple[float, list[float], list[int]]:
    """Fast exact Average Precision per class using scikit-learn."""
    aps: list[float] = []
    kept: list[int] = []
    for i in range(targets.shape[1]):
        if targets[:, i].sum() == 0:
            continue
        aps.append(float(average_precision_score(targets[:, i], probs[:, i])))
        kept.append(i)
    mAP = float(np.mean(aps)) if aps else 0.0
    return mAP, aps, kept


def evaluate(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    criterion: torch.nn.Module | None = None,
    autocast_dtype: torch.dtype = torch.bfloat16,
    tta_mode: str = "none",
    channels_last: bool = True,
) -> dict:
    """Single-pass evaluation returning loss, mAP, per-class AP, probs, and targets."""
    model.eval()
    use_amp = device.type == "cuda"
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format

    all_probs, all_targets = [], []
    total_loss = 0.0
    n_seen = 0

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device, non_blocking=True, memory_format=mem_fmt)
            targets_dev = targets.to(device, non_blocking=True)
            with autocast(device.type, dtype=autocast_dtype, enabled=use_amp):
                logits, probs = predict_probs_tta(model, inputs, tta_mode=tta_mode)
            if criterion is not None:
                loss = criterion(logits, targets_dev)
                total_loss += float(loss.item()) * inputs.size(0)
            n_seen += inputs.size(0)
            all_probs.append(probs.float().cpu().numpy())
            all_targets.append(targets.numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    mAP, aps, kept = compute_map_from_arrays(targets_np, probs_np)

    preds_05 = (probs_np >= 0.5).astype(np.float32)
    tp = (preds_05 * targets_np).sum(axis=0)
    fp = (preds_05 * (1.0 - targets_np)).sum(axis=0)
    fn = ((1.0 - preds_05) * targets_np).sum(axis=0)
    f1_micro = float(2.0 * tp.sum() / max(2.0 * tp.sum() + fp.sum() + fn.sum(), 1e-10))
    denom = 2.0 * tp + fp + fn
    valid_c = targets_np.sum(axis=0) > 0
    f1_per_class = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-10), 0.0)
    f1_macro = float(f1_per_class[valid_c].mean()) if valid_c.any() else 0.0
    exact_match = float(np.mean(np.all(preds_05 == targets_np, axis=1)))

    return {
        "loss": total_loss / max(n_seen, 1) if criterion is not None else float("nan"),
        "mAP": mAP,
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "exact_match": exact_match,
        "per_class_ap": aps,
        "kept_classes": kept,
        "probs": probs_np,
        "targets": targets_np,
    }


def optimize_thresholds_pr(
    probs: np.ndarray,
    targets: np.ndarray,
    gene_names: Sequence[str],
    min_thresh: float = 0.05,
    max_thresh: float = 0.95,
) -> tuple[dict[str, float], dict[str, float]]:
    """Exact F1-maximizing per-class threshold from the PR curve (clipped)."""
    thresholds_dict: dict[str, float] = {}
    val_f1_dict: dict[str, float] = {}

    for i, gene in enumerate(gene_names):
        y = targets[:, i]
        p = probs[:, i]
        if y.sum() == 0:
            thresholds_dict[gene] = 0.5
            val_f1_dict[gene] = 0.0
            continue
        precision, recall, thresholds = precision_recall_curve(y, p)
        f1 = 2.0 * precision * recall / np.clip(precision + recall, 1e-10, None)
        best_idx = int(np.argmax(f1[:-1]))
        best_thresh = float(np.clip(thresholds[best_idx], min_thresh, max_thresh))
        thresholds_dict[gene] = round(best_thresh, 4)
        val_f1_dict[gene] = float(f1[best_idx])

    return thresholds_dict, val_f1_dict


def evaluate_listing_level(
    probs: np.ndarray,
    targets: np.ndarray,
    listing_ids: Sequence[str],
    thresholds: np.ndarray,
) -> dict[str, float]:
    """Aggregate predictions per listing by averaging probabilities (not binary OR!)."""
    lids = np.asarray(listing_ids, dtype=str)
    unique_lids, inv = np.unique(lids, return_inverse=True)
    n_groups = len(unique_lids)
    n_classes = probs.shape[1]

    counts = np.bincount(inv, minlength=n_groups).astype(np.float64)[:, None]
    mean_probs = np.zeros((n_groups, n_classes), dtype=np.float64)
    true_labels = np.zeros((n_groups, n_classes), dtype=np.float64)
    for c in range(n_classes):
        mean_probs[:, c] = np.bincount(inv, weights=probs[:, c], minlength=n_groups)
        true_labels[:, c] = np.bincount(inv, weights=targets[:, c], minlength=n_groups)
    mean_probs /= counts
    true_labels = (true_labels > 0).astype(np.float64)

    preds = (mean_probs >= thresholds[None, :]).astype(np.float64)
    exact = float(np.mean(np.all(preds == true_labels, axis=1)))
    mAP, _, _ = compute_map_from_arrays(true_labels, mean_probs)
    return {"listing_mAP": mAP, "listing_exact_match": exact, "n_listings": n_groups}
