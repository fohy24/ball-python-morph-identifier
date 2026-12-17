"""Unified training pipeline for Ball Python Morph Identifier (local GPU + Google Colab).

Key fixes & upgrades over legacy v2/v3 scripts:
  - Single flagship backbone default: ConvNeXt-Large CLIP/IN12k
    (`convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384`) + Query2Label
    per-morph spatial cross-attention head (zero BatchNorm layers).
  - Pulls normalization mean/std directly from timm's model config (fixes 4x
    variance mismatch on tf_efficientnetv2 / CLIP models).
  - Letterbox (`PadToSquare`) framing preserves headstamps and pied tails.
  - Loss always computed in float32 (fixes bfloat16 ASL gradient distortion).
  - Phase 1 keeps frozen backbone in `.eval()` (no BN stat drift).
  - Standard uniform shuffling (drops WeightedRandomSampler that skipped 44.6%
    of images/epoch and undersampled Normal to 0.60x).
  - Clean EMA (`ModelEmaV3` with warmup, initialized at Phase 2, `exclude_buffers=True`).
  - Automatic best-of-(live, EMA) selection, BN refresh saved back into `best.pt`
    (when backbone uses BN), compact fp16 `best.pt` + resumable `last.pt` for Colab.
  - Optional 2-stage progressive resizing (e.g. 384px -> 480px) to cut Colab CU spend.
  - Zero GCP/GCS dependency: pure local / Google Drive / optional HuggingFace Hub sync.

Example (Colab A100):
    python train.py \
        --csv /content/data/top37_gene_df.csv \
        --img-dir /content/data/img_512 \
        --output-dir /content/drive/MyDrive/bp_runs/v3_convnext \
        --image-size 384 --progressive-size 480 --progressive-epochs 4 \
        --batch-size 32 --compile

Example (Local smoke test):
    python train.py --subset 0.005 --head-epochs 1 --finetune-epochs 2 \
        --progressive-epochs 0 --batch-size 8 --grad-ckpt --num-workers 2 \
        --output-dir runs/smoke_test
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
import random
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from timm.utils import ModelEmaV3
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import update_bn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    CachedValDataset,
    PythonGeneDataset,
    extract_listing_ids,
    get_gene_columns,
    get_splits,
    load_masks_aligned,
)
from src.evaluation import (
    evaluate,
    evaluate_dual,
    evaluate_listing_level,
    optimize_thresholds_pr,
)
from src.losses import build_loss
from src.model import (
    DEFAULT_MODEL_NAME,
    MorphClassifier,
    build_param_groups,
    has_batchnorm,
    strip_compile_prefix,
)
from src.transforms import get_eval_transform, get_train_transform


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rand_bbox(size, lam: float, rng: np.random.Generator):
    _, _, H, W = size
    cut_rat = (1.0 - lam) ** 0.5
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = int(rng.integers(W))
    cy = int(rng.integers(H))
    x1 = int(np.clip(cx - cut_w // 2, 0, W))
    y1 = int(np.clip(cy - cut_h // 2, 0, H))
    x2 = int(np.clip(cx + cut_w // 2, 0, W))
    y2 = int(np.clip(cy + cut_h // 2, 0, H))
    return x1, y1, x2, y2


def apply_mixup_or_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    rng: np.random.Generator,
    p: float = 0.0,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
):
    if p <= 0.0 or rng.random() > p:
        return images, targets
    perm = torch.randperm(images.size(0), device=images.device)
    if rng.random() < 0.5:
        lam = float(rng.beta(mixup_alpha, mixup_alpha))
        images = lam * images + (1.0 - lam) * images[perm]
        targets = lam * targets + (1.0 - lam) * targets[perm]
    else:
        lam = float(rng.beta(cutmix_alpha, cutmix_alpha))
        x1, y1, x2, y2 = _rand_bbox(images.size(), lam, rng)
        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        actual_lam = 1.0 - ((x2 - x1) * (y2 - y1) / max(images.size(-1) * images.size(-2), 1))
        targets = actual_lam * targets + (1.0 - actual_lam) * targets[perm]
    return images, targets


def _to_storage_state_dict(state_dict: dict[str, torch.Tensor], fp16: bool) -> dict[str, torch.Tensor]:
    clean = strip_compile_prefix(state_dict)
    out = {}
    for k, v in clean.items():
        t = v.detach().cpu()
        if fp16 and t.is_floating_point():
            t = t.half()
        out[k] = t
    return out


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_duration(sec: float | None) -> str:
    if sec is None or not np.isfinite(sec) or sec < 0:
        return "n/a"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _subsample_split_by_listing(
    df: pd.DataFrame,
    indices: np.ndarray,
    frac: float,
    seed: int,
) -> np.ndarray:
    """Deterministically keep `frac` of unique listings inside a split (zero leakage)."""
    if frac >= 1.0 or len(indices) == 0:
        return indices
    lids = extract_listing_ids(df.iloc[indices]).to_numpy()
    uniq = np.unique(lids)
    k = max(1, int(round(len(uniq) * frac)))
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(uniq, size=k, replace=False).tolist())
    keep_mask = np.fromiter((lid in chosen for lid in lids), dtype=bool, count=len(lids))
    return indices[keep_mask]


class RunTracker:
    """Writes live progress/ETA telemetry to status.json for unattended/Colab supervision."""

    STAGE_WEIGHTS = {"head": 0.38, "finetune": 1.0, "progressive": 1.65}

    def __init__(
        self,
        status_path: str,
        run_name: str,
        gpu_name: str,
        gpu_mem_gb: float,
        stage_plan: dict[str, int],
        config: dict[str, Any],
    ):
        self.status_path = status_path
        self.run_name = run_name
        self.gpu_name = gpu_name
        self.gpu_mem_gb = round(gpu_mem_gb, 2)
        self.stage_plan = {k: max(0, int(v)) for k, v in stage_plan.items()}
        self.stage_done = {k: 0 for k in self.stage_plan}
        self.stage_sec_hist: dict[str, list[float]] = {k: [] for k in self.stage_plan}
        self.config = config
        self.start_time = time.time()
        self.started_utc = _utc_iso(self.start_time)
        self.total_planned_epochs = sum(self.stage_plan.values())
        self.total_weight = sum(self.STAGE_WEIGHTS[k] * v for k, v in self.stage_plan.items()) + 0.15
        self.latest_metrics: dict[str, Any] = {}

    def record_epoch_done(self, stage: str, stage_epoch: int, elapsed_sec: float, metrics: dict[str, Any]) -> None:
        self.stage_done[stage] = max(self.stage_done.get(stage, 0), stage_epoch)
        self.stage_sec_hist.setdefault(stage, []).append(float(elapsed_sec))
        self.latest_metrics = dict(metrics)

    def _estimate_stage_epoch_sec(self, stage: str, cur_stage: str | None = None, cur_est_sec: float | None = None) -> float | None:
        if self.stage_sec_hist.get(stage):
            return float(np.mean(self.stage_sec_hist[stage]))
        if cur_stage == stage and cur_est_sec is not None:
            return float(cur_est_sec)
        # Prefer actual finetune/progressive measurements (completed or live) over extrapolating from head
        base_ft: float | None = None
        for ref in ("finetune", "progressive"):
            if self.stage_sec_hist.get(ref):
                base_ft = float(np.mean(self.stage_sec_hist[ref])) / self.STAGE_WEIGHTS[ref]
                break
            if cur_stage == ref and cur_est_sec is not None:
                base_ft = float(cur_est_sec) / self.STAGE_WEIGHTS[ref]
                break
        if base_ft is None and self.stage_sec_hist.get("head"):
            base_ft = float(np.mean(self.stage_sec_hist["head"])) / self.STAGE_WEIGHTS["head"]
        if base_ft is None and cur_stage and cur_est_sec is not None:
            base_ft = float(cur_est_sec) / self.STAGE_WEIGHTS.get(cur_stage, 1.0)
        if base_ft is None:
            return None
        return base_ft * self.STAGE_WEIGHTS[stage]

    def _compute_progress_and_eta(
        self,
        stage: str,
        stage_epoch: int,
        epoch_frac: float,
        cur_epoch_rem_sec: float | None = None,
        cur_epoch_full_est_sec: float | None = None,
    ) -> tuple[float, float | None]:
        if stage == "completed":
            return 100.0, 0.0
        if stage == "final_eval":
            base_ft = self._estimate_stage_epoch_sec("finetune")
            eta = (0.15 * base_ft) if base_ft is not None else None
            pct = min(99.0, 100.0 * (self.total_weight - 0.15) / max(self.total_weight, 1e-6))
            return round(pct, 2), eta

        order = ("head", "finetune", "progressive")
        done_w = 0.0
        rem_sec = 0.0
        has_eta = cur_epoch_full_est_sec is not None or any(self.stage_sec_hist.values())

        for s in order:
            planned = self.stage_plan.get(s, 0)
            if planned <= 0:
                continue
            w = self.STAGE_WEIGHTS[s]
            if s == stage:
                done_ep = max(0, stage_epoch - 1)
                done_w += w * (done_ep + max(0.0, min(1.0, epoch_frac)))
                rem_after_cur = max(0, planned - stage_epoch)
                if cur_epoch_rem_sec is not None:
                    rem_sec += max(0.0, cur_epoch_rem_sec)
                est_s = self._estimate_stage_epoch_sec(s, cur_stage=stage, cur_est_sec=cur_epoch_full_est_sec)
                if est_s is not None:
                    rem_sec += rem_after_cur * est_s
            else:
                if order.index(s) < order.index(stage):
                    done_w += w * planned
                else:
                    est_s = self._estimate_stage_epoch_sec(s, cur_stage=stage, cur_est_sec=cur_epoch_full_est_sec)
                    if est_s is not None:
                        rem_sec += planned * est_s

        # Add final eval estimate
        base_ft = self._estimate_stage_epoch_sec("finetune", cur_stage=stage, cur_est_sec=cur_epoch_full_est_sec)
        if base_ft is not None:
            rem_sec += 0.15 * base_ft

        pct = 100.0 * done_w / max(self.total_weight, 1e-6)
        return round(min(99.5, max(0.0, pct)), 2), (round(rem_sec, 1) if has_eta else None)

    def write(
        self,
        *,
        status: str,
        stage: str,
        stage_epoch: int,
        stage_total_epochs: int,
        global_epoch: int,
        step: int = 0,
        num_batches: int = 0,
        train_loss: float | None = None,
        img_per_sec: float | None = None,
        best_mAP: float = 0.0,
        best_source: str = "live",
        best_epoch: int = 0,
        cur_epoch_rem_sec: float | None = None,
        cur_epoch_full_est_sec: float | None = None,
        final_metrics: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        epoch_frac = (step / num_batches) if num_batches > 0 else (1.0 if status in ("epoch_done", "completed") else 0.0)
        overall_pct, eta_sec = self._compute_progress_and_eta(
            stage,
            stage_epoch,
            epoch_frac,
            cur_epoch_rem_sec=cur_epoch_rem_sec,
            cur_epoch_full_est_sec=cur_epoch_full_est_sec,
        )
        payload: dict[str, Any] = {
            "run_name": self.run_name,
            "status": status,
            "gpu_name": self.gpu_name,
            "gpu_mem_gb": self.gpu_mem_gb,
            "stage": stage,
            "stage_epoch": stage_epoch,
            "stage_total_epochs": stage_total_epochs,
            "global_epoch": global_epoch,
            "total_planned_epochs": self.total_planned_epochs,
            "step": step,
            "num_batches": num_batches,
            "epoch_progress_pct": round(100.0 * epoch_frac, 1),
            "overall_progress_pct": overall_pct,
            "train_loss": round(float(train_loss), 5) if train_loss is not None else None,
            "img_per_sec": round(float(img_per_sec), 1) if img_per_sec is not None else None,
            "best_mAP": round(float(best_mAP), 5),
            "best_source": best_source,
            "best_epoch": best_epoch,
            "latest_epoch_metrics": self.latest_metrics,
            "started_utc": self.started_utc,
            "updated_utc": _utc_iso(now),
            "elapsed_sec": round(now - self.start_time, 1),
            "eta_sec": eta_sec,
            "eta_human": _fmt_duration(eta_sec),
            "est_finish_utc": _utc_iso(now + eta_sec) if eta_sec is not None else None,
            "config": self.config,
        }
        if final_metrics is not None:
            payload["final_metrics"] = final_metrics
        if error is not None:
            payload["error"] = error
        try:
            _write_json_atomic(self.status_path, payload)
        except OSError:
            pass
        return payload


def _build_loaders(
    df: pd.DataFrame,
    gene_cols: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    img_dir: str,
    image_size: int,
    norm_mean: tuple[float, ...],
    norm_std: tuple[float, ...],
    crop_mode: str,
    blur_prob: float,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    eval_batch_size: int | None = None,
    cache_val_ram: bool = False,
    masks_arr: np.ndarray | None = None,
    has_valid_mask: np.ndarray | None = None,
    mask_prob: float = 0.0,
    random_bg_prob: float = 0.70,
):
    train_tf = get_train_transform(image_size, norm_mean, norm_std, crop_mode=crop_mode, blur_prob=blur_prob)
    eval_tf = get_eval_transform(image_size, norm_mean, norm_std, crop_mode=crop_mode)
    eval_bs = eval_batch_size or batch_size

    train_ds = PythonGeneDataset(
        df, img_dir, gene_cols=gene_cols, indices=train_idx, transform=train_tf,
        masks_arr=masks_arr, has_valid_mask=has_valid_mask,
        mask_prob=mask_prob, random_bg_prob=random_bg_prob,
        image_size=image_size, norm_mean=norm_mean, norm_std=norm_std, blur_prob=blur_prob,
    )
    if cache_val_ram:
        val_ds = CachedValDataset.build(
            df, img_dir, gene_cols=gene_cols, indices=val_idx,
            image_size=image_size, crop_mode=crop_mode, num_workers=num_workers,
        )
    else:
        val_ds = PythonGeneDataset(df, img_dir, gene_cols=gene_cols, indices=val_idx, transform=eval_tf)

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_ds) >= batch_size),
        **loader_kwargs,
    )
    if cache_val_ram:
        # Cached tensors live in RAM; num_workers=0 + pin_memory=True avoids cross-process IPC duplication
        val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=0, pin_memory=True)
    else:
        val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, eval_tf


def _train_one_epoch(
    model: torch.nn.Module,
    underlying: MorphClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    scaler: GradScaler,
    device: torch.device,
    autocast_dtype: torch.dtype,
    channels_last: bool,
    grad_accum: int,
    max_grad_norm: float,
    ema: ModelEmaV3 | None,
    mixup_prob: float,
    rng: np.random.Generator,
    desc: str,
    status_cb: Callable[[int, int, float, float | None, float | None, float | None], None] | None = None,
    val_overhead_ratio: float = 0.30,
) -> float:
    model.train()
    use_amp = device.type == "cuda"
    mem_fmt = torch.channels_last if channels_last else torch.contiguous_format

    loss_gpu_acc = torch.zeros((), dtype=torch.float64, device=device)
    n_seen = 0
    optimizer.zero_grad(set_to_none=True)

    num_batches = len(loader)
    steady_step = min(5, max(1, num_batches // 25))
    t_epoch_start = time.time()
    t_steady: float | None = None
    n_steady_imgs = 0
    status_every = max(25, num_batches // 20)
    log_every = max(50, num_batches // 10)
    use_tty = sys.stdout.isatty()
    eta_announced = False

    with tqdm(loader, desc=desc, unit="batch", disable=not use_tty, mininterval=10.0) as pbar:
        for step, (inputs, labels) in enumerate(pbar, 1):
            inputs = inputs.to(device, non_blocking=True, memory_format=mem_fmt)
            labels = labels.to(device, non_blocking=True)

            if mixup_prob > 0.0:
                inputs, labels = apply_mixup_or_cutmix(inputs, labels, rng, p=mixup_prob)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with autocast(device.type, dtype=autocast_dtype, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels) / grad_accum

            scaler.scale(loss).backward()

            if step % grad_accum == 0 or step == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(underlying.parameters(), max_norm=max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(underlying)

            bs = inputs.size(0)
            # Accumulate loss on GPU to avoid per-step CPU-GPU sync stalls (v3 Note B)
            loss_gpu_acc += loss.detach().double() * (grad_accum * bs)
            n_seen += bs

            if step == steady_step:
                t_steady = time.time()
                n_steady_imgs = 0
            elif t_steady is not None:
                n_steady_imgs += bs

            want_early_eta = (not eta_announced) and step >= min(num_batches, steady_step + 20)
            want_status = want_early_eta or (step % status_every == 0) or (step == num_batches)
            want_pbar = use_tty and (step % 20 == 0 or step == num_batches)
            avg_loss = float(loss_gpu_acc.item()) / max(n_seen, 1) if (want_status or want_pbar) else 0.0

            if want_pbar:
                pbar.set_postfix(loss=f"{avg_loss:.4f}")

            if status_cb is not None and want_status:
                now = time.time()
                img_per_sec: float | None = None
                cur_rem: float | None = None
                cur_full: float | None = None
                if t_steady is not None and step > steady_step and (now - t_steady) > 0.5:
                    dt = now - t_steady
                    sec_per_batch = dt / (step - steady_step)
                    img_per_sec = n_steady_imgs / dt
                    est_train_sec = sec_per_batch * num_batches
                    cur_full = est_train_sec * (1.0 + val_overhead_ratio)
                    cur_rem = (num_batches - step) * sec_per_batch + est_train_sec * val_overhead_ratio
                elif (now - t_epoch_start) > 1.0 and step > 0:
                    dt = now - t_epoch_start
                    sec_per_batch = dt / step
                    img_per_sec = n_seen / dt
                    est_train_sec = sec_per_batch * num_batches
                    cur_full = est_train_sec * (1.0 + val_overhead_ratio)
                    cur_rem = (num_batches - step) * sec_per_batch + est_train_sec * val_overhead_ratio

                payload = status_cb(step, num_batches, avg_loss, img_per_sec, cur_rem, cur_full)
                if want_early_eta:
                    eta_announced = True
                    if isinstance(payload, dict) and payload.get("eta_human"):
                        print(
                            f"  [ETA] {desc} step {step}/{num_batches} | "
                            f"{(img_per_sec or 0):.1f} img/s | loss={avg_loss:.5f} | "
                            f"overall={payload.get('overall_progress_pct', 0):.1f}% | "
                            f"est_rem={payload['eta_human']} | est_finish_utc={payload.get('est_finish_utc')}",
                            flush=True,
                        )
                elif (not use_tty) and (step % log_every == 0 or step == num_batches):
                    eta_str = payload.get("eta_human", "n/a") if isinstance(payload, dict) else "n/a"
                    pct_str = f"{payload.get('overall_progress_pct', 0):.1f}%" if isinstance(payload, dict) else "?"
                    print(
                        f"  [PROGRESS] {desc} | {step}/{num_batches} ({100.0*step/max(num_batches,1):.0f}%) | "
                        f"loss={avg_loss:.5f} | {(img_per_sec or 0):.1f} img/s | overall={pct_str} | eta={eta_str}",
                        flush=True,
                    )

    return float(loss_gpu_acc.item()) / max(n_seen, 1)


def _save_best_checkpoint(
    path: str,
    state_dict: dict[str, torch.Tensor],
    meta: dict,
    save_fp16: bool,
) -> None:
    payload = {
        "format_version": 2,
        **meta,
        "model_state_dict": _to_storage_state_dict(state_dict, fp16=save_fp16),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _save_resume_checkpoint(
    path: str,
    stage: str,
    stage_epoch: int,
    global_epoch: int,
    underlying: MorphClassifier,
    ema: ModelEmaV3 | None,
    optimizer: torch.optim.Optimizer,
    scheduler,
    best_mAP: float,
    best_source: str,
    best_epoch: int,
    patience_counter: int,
    history: list[dict],
    meta: dict,
    executor: ThreadPoolExecutor | None = None,
    pending_future: list[Future | None] | None = None,
) -> None:
    if pending_future and pending_future[0] is not None:
        pending_future[0].result()
        pending_future[0] = None

    def _to_cpu(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _to_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu(v) for v in obj]
        return obj

    payload = {
        "format_version": 2,
        "stage": stage,
        "stage_epoch": stage_epoch,
        "global_epoch": global_epoch,
        "live_state_dict": {k: v.detach().cpu().clone() for k, v in strip_compile_prefix(underlying.state_dict()).items()},
        "ema_state_dict": {k: v.detach().cpu().clone() for k, v in strip_compile_prefix(ema.module.state_dict()).items()} if ema is not None else None,
        "ema_updates": getattr(ema, "updates", 0) if ema is not None else 0,
        "optimizer_state_dict": _to_cpu(optimizer.state_dict()) if executor is not None else optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_mAP": best_mAP,
        "best_source": best_source,
        "best_epoch": best_epoch,
        "patience_counter": patience_counter,
        "history": list(history),
        "meta": dict(meta),
    }

    def _write_now():
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    if executor is not None and pending_future is not None:
        pending_future[0] = executor.submit(_write_now)
    else:
        _write_now()


def _warm_start_from_checkpoint(
    model: MorphClassifier,
    ckpt_path: str,
    target_labels: list[str],
    new_class_bias: float = -3.0,
) -> None:
    """Warm-start backbone and all matching linear-head morph rows from a prior v3/v4 checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = strip_compile_prefix(ckpt.get("model_state_dict") or ckpt.get("ema_state_dict") or ckpt)
    src_labels = list(ckpt.get("labels", []))
    src_l_to_i = {m: i for i, m in enumerate(src_labels)}

    # Support both v3 (`backbone.*`, `head.*`) and v4 (`base_model.backbone.*`, `base_model.head.*`)
    cleaned_src = {}
    for k, v in src_sd.items():
        if k.startswith("base_model."):
            cleaned_src[k[len("base_model."):]] = v.float()
        elif not k.startswith("clutch_head."):
            cleaned_src[k] = v.float()

    dst_sd = model.state_dict()
    loaded_bb = 0
    for k, v in cleaned_src.items():
        if k.startswith("backbone.") and k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)
            loaded_bb += 1
        elif k.startswith("head.0.") and k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)

    # Transfer matching linear head rows (head.2.weight / head.2.bias)
    matched_rows = 0
    if "head.2.weight" in cleaned_src and "head.2.weight" in dst_sd and src_labels:
        sw, sb = cleaned_src["head.2.weight"], cleaned_src["head.2.bias"]
        dw, db = dst_sd["head.2.weight"], dst_sd["head.2.bias"]
        if sw.shape[1] == dw.shape[1]:
            db.fill_(new_class_bias)
            for di, m in enumerate(target_labels):
                si = src_l_to_i.get(m)
                if si is not None:
                    dw[di].copy_(sw[si])
                    db[di].copy_(sb[si])
                    matched_rows += 1
    model.load_state_dict(dst_sd)
    print(
        f"Warm-started from {ckpt_path}: loaded {loaded_bb} backbone tensors + "
        f"{matched_rows}/{len(target_labels)} matching linear-head morph rows "
        f"({len(target_labels)-matched_rows} new morph rows initialized with bias={new_class_bias}).",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # Paths
    p.add_argument("--csv", default="data/top37_gene_df.csv")
    p.add_argument("--img-dir", default="data/img")
    p.add_argument("--split-csv", default="data/top37_splits.csv",
                   help="Persisted listing_id -> split CSV (created once, reused thereafter)")
    p.add_argument("--legacy-split", action="store_true",
                   help="Reproduce v1/v2 GroupShuffleSplit(random_state=123) instead of stratified group split")
    p.add_argument("--exclude-listings", default=None,
                   help="Optional CSV with a 'listing_id' column to exclude from TRAIN only (e.g. noisy listings)")
    p.add_argument("--output-dir", default="runs/v3_convnext_large")
    p.add_argument("--subset", type=float, default=None,
                   help="Sample fraction of dataset (e.g. 0.005 for quick smoke test)")

    # Model
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p.add_argument("--head", choices=["attention", "linear"], default="attention")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--drop-path", type=float, default=0.2)
    p.add_argument("--head-dropout", type=float, default=0.2)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--init-from", default=None,
                   help="Optional prior v3/v4 checkpoint to warm-start backbone + matching linear-head morph rows")
    p.add_argument("--masks-dir", default=None,
                   help="Optional directory of 128x128 BiRefNet mask_chunk_*.npz files for background randomization")
    p.add_argument("--mask-prob", type=float, default=0.0,
                   help="Probability of BiRefNet background randomization per training image (e.g. 0.50)")
    p.add_argument("--random-bg-prob", type=float, default=0.70,
                   help="Within masked training images, probability of random neutral studio bg vs mid-gray")

    # Resolution & transforms
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--progressive-size", type=int, default=480,
                   help="Stage-3 high-res fine-tune size (set 0 or <= image-size to disable)")
    p.add_argument("--progressive-epochs", type=int, default=4)
    p.add_argument("--crop-mode", choices=["letterbox", "squash", "center_crop"], default="letterbox")
    p.add_argument("--blur-prob", type=float, default=0.15)

    # Loss & augmentation
    p.add_argument("--loss", choices=["asl", "bce"], default="asl")
    p.add_argument("--asl-gamma-neg", type=float, default=2.0)
    p.add_argument("--asl-gamma-pos", type=float, default=0.0)
    p.add_argument("--asl-clip", type=float, default=0.02)
    p.add_argument("--pos-label-smoothing", type=float, default=0.02)
    p.add_argument("--mixup-prob", type=float, default=0.0)

    # Optimization
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--head-epochs", type=int, default=2)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--finetune-epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1.5e-4, help="Peak backbone LR in Phase 2")
    p.add_argument("--head-finetune-lr", type=float, default=5e-4)
    p.add_argument("--layer-decay", type=float, default=0.8)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--ema-decay", type=float, default=0.9995)

    # Eval / runtime
    p.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="hvflip")
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--cache-val-ram", action="store_true",
                   help="Pre-cache decoded uint8 val images in RAM (~17 GB @ 39k x 384px) for ~3x faster val (v3 Note A)")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=4)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", choices=["default", "reduce-overhead"], default="default")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-channels-last", action="store_true")
    p.add_argument("--save-fp32-best", action="store_true",
                   help="Save best.pt in fp32 instead of compact fp16")
    p.add_argument("--resume", action="store_true",
                   help="Resume from <output-dir>/last.pt if present")
    p.add_argument("--cleanup-last", action="store_true",
                   help="Remove last.pt after training & final evaluation finish cleanly")
    p.add_argument("--seed", type=int, default=123)

    # Optional HuggingFace Hub upload (replaces GCP buckets)
    p.add_argument("--hf-repo", default=None,
                   help="Optional HF Hub repo id (e.g. samfhy/morphmarket_model) to upload best.pt + thresholds")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    run_name = os.path.basename(os.path.normpath(args.output_dir))
    best_path = os.path.join(args.output_dir, "best.pt")
    last_path = os.path.join(args.output_dir, "last.pt")
    metrics_csv = os.path.join(args.output_dir, "metrics.csv")
    thresholds_json = os.path.join(args.output_dir, "optimal_thresholds.json")
    status_json = os.path.join(args.output_dir, "status.json")
    summary_json = os.path.join(args.output_dir, "summary.json")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    gpu_mem_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    use_bf16 = (not args.no_bf16) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = GradScaler("cuda", enabled=(device.type == "cuda" and autocast_dtype == torch.float16))
    channels_last = not args.no_channels_last
    print(
        f"Device: {device} ({gpu_name}, {gpu_mem_gb:.1f} GB) | "
        f"autocast={autocast_dtype} | grad_scaler={scaler.is_enabled()} | channels_last={channels_last}",
        flush=True,
    )

    # --- Data & splits ---
    df = pd.read_csv(args.csv, low_memory=False)
    gene_cols = get_gene_columns(df)
    num_labels = len(gene_cols)

    if args.subset is not None and args.subset < 1.0:
        if args.split_csv and os.path.exists(args.split_csv):
            full_tr, full_va, full_te = get_splits(
                df, gene_cols, split_csv=args.split_csv, legacy_split=args.legacy_split, seed=args.seed
            )
            train_idx = _subsample_split_by_listing(df, full_tr, args.subset, args.seed)
            val_idx = _subsample_split_by_listing(df, full_va, args.subset, args.seed + 1)
            test_idx = _subsample_split_by_listing(df, full_te, args.subset, args.seed + 2)
            print(
                f"Subsampled {args.subset:.0%} of listings from persisted splits ({args.split_csv}) -> "
                f"{len(train_idx) + len(val_idx) + len(test_idx):,} images | {num_labels} morph labels",
                flush=True,
            )
        else:
            df = df.sample(frac=args.subset, random_state=args.seed).reset_index(drop=True)
            print(f"Loaded {len(df):,} images (subset={args.subset}) | {num_labels} morph labels", flush=True)
            train_idx, val_idx, test_idx = get_splits(
                df, gene_cols, split_csv=None, legacy_split=args.legacy_split, seed=args.seed
            )
    else:
        print(f"Loaded {len(df):,} images | {num_labels} morph labels", flush=True)
        train_idx, val_idx, test_idx = get_splits(
            df, gene_cols, split_csv=args.split_csv, legacy_split=args.legacy_split, seed=args.seed
        )

    # Optional exclusion of noisy listings from TRAIN split only
    if args.exclude_listings:
        excl = pd.read_csv(args.exclude_listings, dtype={"listing_id": str})
        excl_ids = set(excl["listing_id"].astype(str))
        train_lids = extract_listing_ids(df.iloc[train_idx]).to_numpy()
        keep_mask = ~np.isin(train_lids, list(excl_ids))
        n_dropped = int((~keep_mask).sum())
        train_idx = train_idx[keep_mask]
        print(f"Excluded {n_dropped:,} flagged training images ({len(excl_ids):,} listing IDs)", flush=True)

    print(f"Splits -> Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}", flush=True)

    # --- Build model & resolve backbone-native normalization ---
    will_resume = bool(args.resume and os.path.exists(last_path))
    underlying = MorphClassifier(
        model_name=args.model_name,
        num_labels=num_labels,
        head_type=args.head,
        pretrained=(not args.no_pretrained) and (not args.init_from) and (not will_resume),
        drop_path_rate=args.drop_path,
        head_dropout=args.head_dropout,
        d_model=args.d_model,
    )
    if args.init_from and not will_resume:
        _warm_start_from_checkpoint(underlying, args.init_from, gene_cols)
    underlying = underlying.to(device)

    data_cfg = underlying.data_config()
    norm_mean = tuple(float(x) for x in data_cfg["mean"])
    norm_std = tuple(float(x) for x in data_cfg["std"])
    print(
        f"Model: {args.model_name} (head={args.head}, loss={args.loss}, "
        f"params={sum(p.numel() for p in underlying.parameters())/1e6:.1f}M)",
        flush=True,
    )
    print(f"Resolved backbone normalization -> mean={norm_mean}, std={norm_std} | crop_mode={args.crop_mode}", flush=True)

    if channels_last:
        underlying = underlying.to(memory_format=torch.channels_last)

    model: torch.nn.Module = underlying
    compiled_model: torch.nn.Module | None = None

    criterion = build_loss(
        loss_name=args.loss,
        gamma_neg=args.asl_gamma_neg,
        gamma_pos=args.asl_gamma_pos,
        clip=args.asl_clip,
        pos_label_smoothing=args.pos_label_smoothing,
    )

    # --- Resume state if requested ---
    resume_state = None
    if will_resume:
        print(f"Resuming from {last_path}...", flush=True)
        resume_state = torch.load(last_path, map_location=device, weights_only=False)
        underlying.load_state_dict(resume_state["live_state_dict"])

    history: list[dict] = list(resume_state["history"]) if resume_state else []
    best_mAP = float(resume_state["best_mAP"]) if resume_state else 0.0
    best_source = str(resume_state["best_source"]) if resume_state else "live"
    best_epoch = int(resume_state["best_epoch"]) if resume_state else 0
    global_epoch = int(resume_state["global_epoch"]) if resume_state else 0

    do_prog = args.progressive_size > args.image_size and args.progressive_epochs > 0
    tracker = RunTracker(
        status_path=status_json,
        run_name=run_name,
        gpu_name=gpu_name,
        gpu_mem_gb=gpu_mem_gb,
        stage_plan={
            "head": args.head_epochs,
            "finetune": args.finetune_epochs,
            "progressive": args.progressive_epochs if do_prog else 0,
        },
        config={
            "model_name": args.model_name,
            "head": args.head,
            "loss": args.loss,
            "image_size": args.image_size,
            "progressive_size": args.progressive_size if do_prog else None,
            "progressive_epochs": args.progressive_epochs if do_prog else 0,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum": args.grad_accum,
            "subset": args.subset,
            "tta": args.tta,
            "compile": args.compile,
            "compile_mode": args.compile_mode,
            "grad_ckpt": args.grad_ckpt,
            "cache_val_ram": args.cache_val_ram,
            "init_from": args.init_from,
            "masks_dir": args.masks_dir,
            "mask_prob": args.mask_prob,
            "train_images": int(len(train_idx)),
            "val_images": int(len(val_idx)),
            "test_images": int(len(test_idx)),
        },
    )
    for h_row in history:
        st = str(h_row.get("stage", ""))
        if st in tracker.stage_sec_hist and "sec" in h_row:
            tracker.stage_sec_hist[st].append(float(h_row["sec"]))
    if history:
        tracker.latest_metrics = dict(history[-1])

    tracker.write(
        status="starting",
        stage="head" if args.head_epochs > 0 else "finetune",
        stage_epoch=1,
        stage_total_epochs=args.head_epochs if args.head_epochs > 0 else args.finetune_epochs,
        global_epoch=global_epoch,
        best_mAP=best_mAP,
        best_source=best_source,
        best_epoch=best_epoch,
    )

    def current_meta(img_size: int, epoch: int, phase: str, valid_mAP: float, ema_mAP: float, src: str, bn_updated: bool):
        return {
            "model_name": args.model_name,
            "head_type": args.head,
            "d_model": args.d_model,
            "labels": gene_cols,
            "num_labels": num_labels,
            "image_size": img_size,
            "crop_mode": args.crop_mode,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "epoch": epoch,
            "phase": phase,
            "valid_mAP": valid_mAP,
            "ema_valid_mAP": ema_mAP,
            "best_weights_source": src,
            "bn_updated": bn_updated,
        }

    live_eval_compiled: torch.nn.Module | None = None

    def get_active_train_model() -> torch.nn.Module:
        nonlocal compiled_model
        if args.compile and device.type == "cuda":
            if compiled_model is None:
                compiled_model = torch.compile(underlying, mode=args.compile_mode)
            return compiled_model
        return underlying

    def get_eval_model(mod: torch.nn.Module, is_live: bool = False) -> torch.nn.Module:
        nonlocal live_eval_compiled
        if not (args.compile and device.type == "cuda"):
            return mod
        if is_live and args.compile_mode == "default" and compiled_model is not None:
            return compiled_model
        # Use mode="default" for eval (avoids CUDAGraph recapture on variable tail batch & in-place EMA updates)
        if is_live:
            if live_eval_compiled is None:
                live_eval_compiled = torch.compile(underlying, mode="default")
            return live_eval_compiled
        return torch.compile(mod, mode="default")

    use_fused_adam = device.type == "cuda"
    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_save: list[Future | None] = [None]

    def _flush_pending_save() -> None:
        if pending_save[0] is not None:
            pending_save[0].result()
            pending_save[0] = None

    try:
        # Optional aligned 128x128 BiRefNet masks for background randomization (contiguous uint8 -> zero fork CoW)
        masks_arr, has_valid_mask = None, None
        if args.masks_dir and args.mask_prob > 0.0:
            train_img_ids = df.iloc[train_idx]["index"].astype(str).to_numpy()
            masks_arr, has_valid_mask = load_masks_aligned(args.masks_dir, train_img_ids)

        # --- Build stage 1 & 2 loaders ---
        active_loader_size = args.image_size
        train_loader, val_loader, eval_tf = _build_loaders(
            df, gene_cols, train_idx, val_idx, args.img_dir,
            args.image_size, norm_mean, norm_std, args.crop_mode, args.blur_prob,
            args.batch_size, args.num_workers, args.prefetch_factor,
            eval_batch_size=args.eval_batch_size, cache_val_ram=args.cache_val_ram,
            masks_arr=masks_arr, has_valid_mask=has_valid_mask,
            mask_prob=args.mask_prob, random_bg_prob=args.random_bg_prob,
        )

        # =====================================================
        # Stage 1: Head warmup (backbone frozen + .eval())
        # =====================================================
        skip_stage1 = resume_state is not None and resume_state["stage"] in ("finetune", "progressive")
        start_s1 = (resume_state["stage_epoch"] + 1) if (resume_state and resume_state["stage"] == "head") else 1

        if not skip_stage1 and args.head_epochs > 0 and start_s1 <= args.head_epochs:
            print(f"\n=== Stage 1: Head warmup ({args.head_epochs} epochs @ {args.image_size}px, backbone frozen) ===", flush=True)
            underlying.set_backbone_trainable(False)
            head_params = build_param_groups(
                underlying, backbone_lr=0.0, head_lr=args.head_lr, weight_decay=args.weight_decay
            )
            head_opt = torch.optim.AdamW(head_params, fused=use_fused_adam)
            if resume_state and resume_state["stage"] == "head":
                head_opt.load_state_dict(resume_state["optimizer_state_dict"])

            for ep in range(start_s1, args.head_epochs + 1):
                global_epoch += 1
                t0 = time.time()

                def _s1_cb(step, n_b, avg_loss, ips, cur_rem, cur_full):
                    return tracker.write(
                        status="training", stage="head", stage_epoch=ep,
                        stage_total_epochs=args.head_epochs, global_epoch=global_epoch,
                        step=step, num_batches=n_b, train_loss=avg_loss, img_per_sec=ips,
                        best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
                        cur_epoch_rem_sec=cur_rem, cur_epoch_full_est_sec=cur_full,
                    )

                train_loss = _train_one_epoch(
                    model, underlying, train_loader, head_opt, criterion, scaler,
                    device, autocast_dtype, channels_last, args.grad_accum,
                    args.max_grad_norm, ema=None, mixup_prob=0.0, rng=rng,
                    desc=f"Stage 1 (head) {ep}/{args.head_epochs}",
                    status_cb=_s1_cb, val_overhead_ratio=0.25,
                )
                val_res = evaluate(
                    model, val_loader, device, criterion, autocast_dtype, "none", channels_last,
                    norm_mean=norm_mean, norm_std=norm_std,
                )
                elapsed = time.time() - t0

                row = {
                    "epoch": global_epoch, "stage": "head", "image_size": args.image_size,
                    "train_loss": train_loss,
                    "valid_loss": val_res["loss"], "valid_mAP": val_res["mAP"],
                    "valid_f1_micro": val_res["f1_micro"], "valid_f1_macro": val_res["f1_macro"],
                    "valid_exact_match": val_res["exact_match"],
                    "valid_loss_ema": float("nan"), "valid_mAP_ema": float("nan"),
                    "valid_f1_micro_ema": float("nan"), "valid_f1_macro_ema": float("nan"),
                    "valid_exact_match_ema": float("nan"),
                    "lr_head": args.head_lr, "lr_backbone": 0.0, "sec": round(elapsed, 1),
                }
                history.append(row)
                pd.DataFrame(history).to_csv(metrics_csv, index=False)

                if val_res["mAP"] > best_mAP:
                    best_mAP = val_res["mAP"]
                    best_source = "live"
                    best_epoch = global_epoch
                    _save_best_checkpoint(
                        best_path, underlying.state_dict(),
                        current_meta(args.image_size, global_epoch, "head", val_res["mAP"], float("nan"), "live", True),
                        save_fp16=not args.save_fp32_best,
                    )

                tracker.record_epoch_done("head", ep, elapsed, row)
                st_payload = tracker.write(
                    status="epoch_done", stage="head", stage_epoch=ep,
                    stage_total_epochs=args.head_epochs, global_epoch=global_epoch,
                    step=len(train_loader), num_batches=len(train_loader),
                    train_loss=train_loss, best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
                    cur_epoch_rem_sec=0.0, cur_epoch_full_est_sec=elapsed,
                )
                print(
                    f"[Head {ep}/{args.head_epochs}] train_loss={train_loss:.5f} | "
                    f"val_loss={val_res['loss']:.5f} | val_mAP={val_res['mAP']:.4f} | "
                    f"f1_micro={val_res['f1_micro']:.4f} | f1_macro={val_res['f1_macro']:.4f} | "
                    f"em={val_res['exact_match']:.2%} ({elapsed:.0f}s | overall={st_payload['overall_progress_pct']:.1f}% | "
                    f"eta={st_payload['eta_human']})",
                    flush=True,
                )

                _save_resume_checkpoint(
                    last_path, "head", ep, global_epoch, underlying, None, head_opt, None,
                    best_mAP, best_source, best_epoch, 0, history,
                    current_meta(args.image_size, global_epoch, "head", val_res["mAP"], float("nan"), best_source, True),
                    executor=save_executor, pending_future=pending_save,
                )

        # =====================================================
        # Stage 2: Full fine-tuning (layer-wise LR + clean EMA)
        # =====================================================
        skip_stage2 = resume_state is not None and resume_state["stage"] == "progressive"
        start_s2 = (resume_state["stage_epoch"] + 1) if (resume_state and resume_state["stage"] == "finetune") else 1

        if not skip_stage2 and args.finetune_epochs > 0 and start_s2 <= args.finetune_epochs:
            print(f"\n=== Stage 2: Full fine-tuning ({args.finetune_epochs} epochs @ {args.image_size}px) ===", flush=True)
            underlying.set_backbone_trainable(True)
            if args.grad_ckpt:
                underlying.set_grad_checkpointing(True)
            model = get_active_train_model()

            # Initialize EMA cleanly at Stage 2 start (with warmup & exclude_buffers=True)
            ema = ModelEmaV3(
                underlying,
                decay=args.ema_decay,
                use_warmup=True,
                exclude_buffers=True,
                device=device,
            )
            if resume_state and resume_state["stage"] == "finetune" and resume_state.get("ema_state_dict"):
                ema.module.load_state_dict(resume_state["ema_state_dict"])
                ema.updates = int(resume_state.get("ema_updates", 0))

            param_groups = build_param_groups(
                underlying,
                backbone_lr=args.lr,
                head_lr=args.head_finetune_lr,
                weight_decay=args.weight_decay,
                layer_decay=args.layer_decay,
            )
            opt = torch.optim.AdamW(param_groups, fused=use_fused_adam)
            live_eval_model = get_eval_model(underlying, is_live=True)
            ema_eval_model = get_eval_model(ema.module, is_live=False)
            warmup_ep = min(2, max(1, args.finetune_epochs // 5))
            if args.finetune_epochs > warmup_ep:
                s_warm = LinearLR(opt, start_factor=0.1, total_iters=warmup_ep)
                s_cos = CosineAnnealingLR(opt, T_max=args.finetune_epochs - warmup_ep, eta_min=args.lr * 0.01)
                sched = SequentialLR(opt, schedulers=[s_warm, s_cos], milestones=[warmup_ep])
            else:
                sched = CosineAnnealingLR(opt, T_max=max(args.finetune_epochs, 1), eta_min=args.lr * 0.01)

            patience_counter = 0
            if resume_state and resume_state["stage"] == "finetune":
                opt.load_state_dict(resume_state["optimizer_state_dict"])
                if resume_state.get("scheduler_state_dict"):
                    sched.load_state_dict(resume_state["scheduler_state_dict"])
                patience_counter = int(resume_state.get("patience_counter", 0))

            for ep in range(start_s2, args.finetune_epochs + 1):
                global_epoch += 1
                t0 = time.time()
                # Record LRs *used* during this epoch (before scheduler.step())
                lrs_this_epoch = [pg["lr"] for pg in opt.param_groups]
                lr_backbone_used = min(lrs_this_epoch)
                lr_head_used = max(lrs_this_epoch)

                def _s2_cb(step, n_b, avg_loss, ips, cur_rem, cur_full):
                    return tracker.write(
                        status="training", stage="finetune", stage_epoch=ep,
                        stage_total_epochs=args.finetune_epochs, global_epoch=global_epoch,
                        step=step, num_batches=n_b, train_loss=avg_loss, img_per_sec=ips,
                        best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
                        cur_epoch_rem_sec=cur_rem, cur_epoch_full_est_sec=cur_full,
                    )

                train_loss = _train_one_epoch(
                    model, underlying, train_loader, opt, criterion, scaler,
                    device, autocast_dtype, channels_last, args.grad_accum,
                    args.max_grad_norm, ema=ema, mixup_prob=args.mixup_prob, rng=rng,
                    desc=f"Stage 2 (ft {args.image_size}px) {ep}/{args.finetune_epochs}",
                    status_cb=_s2_cb, val_overhead_ratio=(0.15 if args.cache_val_ram else 0.35),
                )
                val_live, val_ema = evaluate_dual(
                    live_eval_model, ema_eval_model, val_loader, device, criterion,
                    autocast_dtype, "none", channels_last, norm_mean=norm_mean, norm_std=norm_std,
                )
                sched.step()
                elapsed = time.time() - t0

                row = {
                    "epoch": global_epoch, "stage": "finetune", "image_size": args.image_size,
                    "train_loss": train_loss,
                    "valid_loss": val_live["loss"], "valid_mAP": val_live["mAP"],
                    "valid_f1_micro": val_live["f1_micro"], "valid_f1_macro": val_live["f1_macro"],
                    "valid_exact_match": val_live["exact_match"],
                    "valid_loss_ema": val_ema["loss"], "valid_mAP_ema": val_ema["mAP"],
                    "valid_f1_micro_ema": val_ema["f1_micro"], "valid_f1_macro_ema": val_ema["f1_macro"],
                    "valid_exact_match_ema": val_ema["exact_match"],
                    "lr_head": lr_head_used, "lr_backbone": lr_backbone_used, "sec": round(elapsed, 1),
                }
                history.append(row)
                pd.DataFrame(history).to_csv(metrics_csv, index=False)

                epoch_best_mAP = max(val_live["mAP"], val_ema["mAP"])
                epoch_src = "ema" if val_ema["mAP"] >= val_live["mAP"] else "live"
                if epoch_best_mAP > best_mAP:
                    best_mAP = epoch_best_mAP
                    best_source = epoch_src
                    best_epoch = global_epoch
                    patience_counter = 0
                    winner_sd = ema.module.state_dict() if epoch_src == "ema" else underlying.state_dict()
                    _save_best_checkpoint(
                        best_path, winner_sd,
                        current_meta(
                            args.image_size, global_epoch, "finetune",
                            val_live["mAP"], val_ema["mAP"], epoch_src,
                            bn_updated=(not has_batchnorm(underlying)) or (epoch_src == "live"),
                        ),
                        save_fp16=not args.save_fp32_best,
                    )
                else:
                    patience_counter += 1

                tracker.record_epoch_done("finetune", ep, elapsed, row)
                st_payload = tracker.write(
                    status="epoch_done", stage="finetune", stage_epoch=ep,
                    stage_total_epochs=args.finetune_epochs, global_epoch=global_epoch,
                    step=len(train_loader), num_batches=len(train_loader),
                    train_loss=train_loss, best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
                    cur_epoch_rem_sec=0.0, cur_epoch_full_est_sec=elapsed,
                )
                print(
                    f"[FT {ep}/{args.finetune_epochs} @{args.image_size}px] "
                    f"train={train_loss:.5f} | live_mAP={val_live['mAP']:.4f} | "
                    f"ema_mAP={val_ema['mAP']:.4f} | f1_micro={max(val_live['f1_micro'], val_ema['f1_micro']):.4f} | "
                    f"em={max(val_live['exact_match'], val_ema['exact_match']):.2%} | "
                    f"lr=[{lr_backbone_used:.1e}..{lr_head_used:.1e}] ({elapsed:.0f}s | "
                    f"overall={st_payload['overall_progress_pct']:.1f}% | eta={st_payload['eta_human']})",
                    flush=True,
                )

                _save_resume_checkpoint(
                    last_path, "finetune", ep, global_epoch, underlying, ema, opt, sched,
                    best_mAP, best_source, best_epoch, patience_counter, history,
                    current_meta(args.image_size, global_epoch, "finetune", val_live["mAP"], val_ema["mAP"], best_source, True),
                    executor=save_executor, pending_future=pending_save,
                )

                if patience_counter >= args.patience:
                    print(f"Early stopping Stage 2 after {args.patience} epochs without mAP improvement.", flush=True)
                    break

        # =====================================================
        # Stage 3 (Optional): High-Res Progressive Fine-Tuning
        # =====================================================
        final_image_size = args.image_size
        start_s3 = (resume_state["stage_epoch"] + 1) if (resume_state and resume_state["stage"] == "progressive") else 1

        if do_prog and start_s3 <= args.progressive_epochs:
            final_image_size = args.progressive_size
            print(f"\n=== Stage 3: Progressive high-res fine-tuning ({args.progressive_epochs} epochs @ {final_image_size}px) ===", flush=True)
            if not (resume_state and resume_state["stage"] == "progressive") and os.path.exists(best_path):
                best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
                underlying.load_state_dict(best_ckpt["model_state_dict"])
                print(f"Loaded Stage-2 best weights (epoch {best_ckpt['epoch']}, mAP={best_mAP:.4f}) for high-res stage.", flush=True)

            underlying.set_backbone_trainable(True)
            if args.grad_ckpt:
                underlying.set_grad_checkpointing(True)
            model = get_active_train_model()

            active_loader_size = final_image_size
            train_loader, val_loader, eval_tf = _build_loaders(
                df, gene_cols, train_idx, val_idx, args.img_dir,
                final_image_size, norm_mean, norm_std, args.crop_mode, args.blur_prob,
                args.batch_size, args.num_workers, args.prefetch_factor,
                eval_batch_size=args.eval_batch_size, cache_val_ram=args.cache_val_ram,
                masks_arr=masks_arr, has_valid_mask=has_valid_mask,
                mask_prob=args.mask_prob, random_bg_prob=args.random_bg_prob,
            )

            ema = ModelEmaV3(
                underlying,
                decay=min(args.ema_decay, 0.999),
                use_warmup=True,
                exclude_buffers=True,
                device=device,
            )
            if resume_state and resume_state["stage"] == "progressive" and resume_state.get("ema_state_dict"):
                ema.module.load_state_dict(resume_state["ema_state_dict"])
                ema.updates = int(resume_state.get("ema_updates", 0))

            prog_groups = build_param_groups(
                underlying,
                backbone_lr=args.lr * 0.25,
                head_lr=args.head_finetune_lr * 0.25,
                weight_decay=args.weight_decay,
                layer_decay=args.layer_decay,
            )
            opt_p = torch.optim.AdamW(prog_groups, fused=use_fused_adam)
            live_eval_model_p = get_eval_model(underlying, is_live=True)
            ema_eval_model_p = get_eval_model(ema.module, is_live=False)
            sched_p = CosineAnnealingLR(opt_p, T_max=args.progressive_epochs, eta_min=args.lr * 0.005)
            if resume_state and resume_state["stage"] == "progressive":
                opt_p.load_state_dict(resume_state["optimizer_state_dict"])
                if resume_state.get("scheduler_state_dict"):
                    sched_p.load_state_dict(resume_state["scheduler_state_dict"])

            for ep in range(start_s3, args.progressive_epochs + 1):
                global_epoch += 1
                t0 = time.time()
                lrs_this_epoch = [pg["lr"] for pg in opt_p.param_groups]

                def _s3_cb(step, n_b, avg_loss, ips, cur_rem, cur_full):
                    return tracker.write(
                        status="training", stage="progressive", stage_epoch=ep,
                        stage_total_epochs=args.progressive_epochs, global_epoch=global_epoch,
                        step=step, num_batches=n_b, train_loss=avg_loss, img_per_sec=ips,
                        best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
                        cur_epoch_rem_sec=cur_rem, cur_epoch_full_est_sec=cur_full,
                    )

                train_loss = _train_one_epoch(
                    model, underlying, train_loader, opt_p, criterion, scaler,
                    device, autocast_dtype, channels_last, args.grad_accum,
                    args.max_grad_norm, ema=ema, mixup_prob=args.mixup_prob, rng=rng,
                    desc=f"Stage 3 (hi-res {final_image_size}px) {ep}/{args.progressive_epochs}",
                    status_cb=_s3_cb, val_overhead_ratio=(0.15 if args.cache_val_ram else 0.35),
                )
                val_live, val_ema = evaluate_dual(
                    live_eval_model_p, ema_eval_model_p, val_loader, device, criterion,
                    autocast_dtype, "none", channels_last, norm_mean=norm_mean, norm_std=norm_std,
                )
                sched_p.step()
                elapsed = time.time() - t0

                row = {
                    "epoch": global_epoch, "stage": "progressive", "image_size": final_image_size,
                    "train_loss": train_loss,
                    "valid_loss": val_live["loss"], "valid_mAP": val_live["mAP"],
                    "valid_f1_micro": val_live["f1_micro"], "valid_f1_macro": val_live["f1_macro"],
                    "valid_exact_match": val_live["exact_match"],
                    "valid_loss_ema": val_ema["loss"], "valid_mAP_ema": val_ema["mAP"],
                    "valid_f1_micro_ema": val_ema["f1_micro"], "valid_f1_macro_ema": val_ema["f1_macro"],
                    "valid_exact_match_ema": val_ema["exact_match"],
                    "lr_head": max(lrs_this_epoch), "lr_backbone": min(lrs_this_epoch), "sec": round(elapsed, 1),
                }
                history.append(row)
                pd.DataFrame(history).to_csv(metrics_csv, index=False)

                epoch_best_mAP = max(val_live["mAP"], val_ema["mAP"])
                epoch_src = "ema" if val_ema["mAP"] >= val_live["mAP"] else "live"
                if epoch_best_mAP > best_mAP:
                    best_mAP = epoch_best_mAP
                    best_source = epoch_src
                    best_epoch = global_epoch
                    winner_sd = ema.module.state_dict() if epoch_src == "ema" else underlying.state_dict()
                    _save_best_checkpoint(
                        best_path, winner_sd,
                        current_meta(
                            final_image_size, global_epoch, "progressive",
                            val_live["mAP"], val_ema["mAP"], epoch_src,
                            bn_updated=(not has_batchnorm(underlying)) or (epoch_src == "live"),
                        ),
                        save_fp16=not args.save_fp32_best,
                    )

                tracker.record_epoch_done("progressive", ep, elapsed, row)
                st_payload = tracker.write(
                    status="epoch_done", stage="progressive", stage_epoch=ep,
                    stage_total_epochs=args.progressive_epochs, global_epoch=global_epoch,
                    step=len(train_loader), num_batches=len(train_loader),
                    train_loss=train_loss, best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
                    cur_epoch_rem_sec=0.0, cur_epoch_full_est_sec=elapsed,
                )
                print(
                    f"[HiRes {ep}/{args.progressive_epochs} @{final_image_size}px] "
                    f"train={train_loss:.5f} | live_mAP={val_live['mAP']:.4f} | "
                    f"ema_mAP={val_ema['mAP']:.4f} | f1_micro={max(val_live['f1_micro'], val_ema['f1_micro']):.4f} | "
                    f"em={max(val_live['exact_match'], val_ema['exact_match']):.2%} ({elapsed:.0f}s | "
                    f"overall={st_payload['overall_progress_pct']:.1f}% | eta={st_payload['eta_human']})",
                    flush=True,
                )

                _save_resume_checkpoint(
                    last_path, "progressive", ep, global_epoch, underlying, ema, opt_p, sched_p,
                    best_mAP, best_source, best_epoch, 0, history,
                    current_meta(final_image_size, global_epoch, "progressive", val_live["mAP"], val_ema["mAP"], best_source, True),
                    executor=save_executor, pending_future=pending_save,
                )

        # =====================================================
        # Final Eval, Optional BN Refresh (Saved!), Thresholds
        # =====================================================
        tracker.write(
            status="final_eval", stage="final_eval", stage_epoch=0,
            stage_total_epochs=0, global_epoch=global_epoch,
            best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
        )
        print(f"\n=== Final Evaluation (best epoch={best_epoch}, source={best_source}, val_mAP={best_mAP:.4f}) ===", flush=True)
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        eval_img_size = int(best_ckpt["image_size"])
        eval_tf = get_eval_transform(eval_img_size, norm_mean, norm_std, crop_mode=args.crop_mode)

        final_model = MorphClassifier(
            model_name=args.model_name,
            num_labels=num_labels,
            head_type=args.head,
            pretrained=False,
            drop_path_rate=0.0,
            d_model=args.d_model,
        ).to(device)
        final_model.load_state_dict(best_ckpt["model_state_dict"])
        if channels_last:
            final_model = final_model.to(memory_format=torch.channels_last)
        final_model.eval()

        # Refresh BN running stats ONLY if the backbone actually uses BatchNorm AND EMA won,
        # and persist the updated stats straight back into best.pt so deployment matches thresholds!
        if has_batchnorm(final_model) and not best_ckpt.get("bn_updated", True):
            print("Refreshing BatchNorm stats for EMA winner and saving back to best.pt...", flush=True)
            bn_ds = PythonGeneDataset(df, args.img_dir, gene_cols=gene_cols, indices=train_idx, transform=eval_tf)
            bn_loader = DataLoader(bn_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            update_bn(bn_loader, final_model, device=device)
            final_model.eval()
            best_ckpt["bn_updated"] = True
            best_ckpt["model_state_dict"] = _to_storage_state_dict(final_model.state_dict(), fp16=not args.save_fp32_best)
            torch.save(best_ckpt, best_path)

        _flush_pending_save()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if not (args.cache_val_ram and eval_img_size == active_loader_size):
            val_ds = PythonGeneDataset(df, args.img_dir, gene_cols=gene_cols, indices=val_idx, transform=eval_tf)
            val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        test_ds = PythonGeneDataset(df, args.img_dir, gene_cols=gene_cols, indices=test_idx, transform=eval_tf)
        test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        val_tta = evaluate(
            final_model, val_loader, device, criterion, autocast_dtype, args.tta, channels_last,
            norm_mean=norm_mean, norm_std=norm_std,
        )
        print(f"Val mAP (TTA={args.tta}): {val_tta['mAP']:.4f}", flush=True)

        thresholds_dict, val_f1_dict = optimize_thresholds_pr(val_tta["probs"], val_tta["targets"], gene_cols)
        with open(thresholds_json, "w", encoding="utf-8") as f:
            json.dump(thresholds_dict, f, indent=2)
        print(f"Saved PR-curve optimal thresholds to {thresholds_json}", flush=True)

        test_tta = evaluate(
            final_model, test_loader, device, criterion, autocast_dtype, args.tta, channels_last,
            norm_mean=norm_mean, norm_std=norm_std,
        )
        print(f"\nTest mAP (TTA={args.tta}): {test_tta['mAP']:.4f} | Test loss: {test_tta['loss']:.5f}", flush=True)

        thresh_arr = np.array([thresholds_dict[g] for g in gene_cols], dtype=np.float32)
        test_preds_bin = (test_tta["probs"] >= thresh_arr[None, :]).astype(np.float32)
        print("\n=== Test Classification Report (PR-optimized thresholds + TTA) ===", flush=True)
        print(classification_report(test_tta["targets"], test_preds_bin, target_names=gene_cols, zero_division=0, digits=4), flush=True)

        test_lids = extract_listing_ids(df.iloc[test_idx]).to_numpy()
        listing_metrics = evaluate_listing_level(test_tta["probs"], test_tta["targets"], test_lids, thresh_arr)
        img_exact = float(np.mean(np.all(test_preds_bin == test_tta["targets"], axis=1)))
        test_f1_micro = float(f1_score(test_tta["targets"], test_preds_bin, average="micro", zero_division=0))
        test_f1_macro = float(f1_score(test_tta["targets"], test_preds_bin, average="macro", zero_division=0))

        aucs = []
        for c in range(num_labels):
            y_c = test_tta["targets"][:, c]
            if y_c.sum() > 0 and y_c.sum() < len(y_c):
                aucs.append(float(roc_auc_score(y_c, test_tta["probs"][:, c])))
        test_roc_auc = float(np.mean(aucs)) if aucs else float("nan")

        print(f"Test F1 micro/macro: {test_f1_micro:.4f} / {test_f1_macro:.4f} | ROC-AUC: {test_roc_auc:.4f}", flush=True)
        print(f"Image exact match:   {img_exact:.2%}", flush=True)
        print(
            f"Listing exact match: {listing_metrics['listing_exact_match']:.2%} "
            f"(listing mAP={listing_metrics['listing_mAP']:.4f} across {listing_metrics['n_listings']:,} listings)",
            flush=True,
        )

        total_elapsed = time.time() - tracker.start_time
        final_summary = {
            "run_name": run_name,
            "completed_utc": _utc_iso(),
            "elapsed_sec": round(total_elapsed, 1),
            "elapsed_human": _fmt_duration(total_elapsed),
            "gpu_name": gpu_name,
            "gpu_mem_gb": round(gpu_mem_gb, 2),
            "best_epoch": best_epoch,
            "best_source": best_source,
            "best_val_mAP_no_tta": round(float(best_mAP), 5),
            "val_mAP_tta": round(float(val_tta["mAP"]), 5),
            "test_mAP_tta": round(float(test_tta["mAP"]), 5),
            "test_loss_tta": round(float(test_tta["loss"]), 5),
            "test_roc_auc_macro": round(float(test_roc_auc), 5) if np.isfinite(test_roc_auc) else None,
            "test_f1_micro": round(test_f1_micro, 5),
            "test_f1_macro": round(test_f1_macro, 5),
            "img_exact_match": round(img_exact, 5),
            "listing_mAP": round(float(listing_metrics["listing_mAP"]), 5),
            "listing_exact_match": round(float(listing_metrics["listing_exact_match"]), 5),
            "n_test_listings": int(listing_metrics["n_listings"]),
            "eval_image_size": eval_img_size,
            "config": tracker.config,
        }
        _write_json_atomic(summary_json, final_summary)
        tracker.write(
            status="completed", stage="completed", stage_epoch=0,
            stage_total_epochs=0, global_epoch=global_epoch,
            best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
            final_metrics=final_summary,
        )

        # Optional HuggingFace Hub sync (free storage replacement for GCP buckets)
        if args.hf_repo:
            from huggingface_hub import HfApi
            token = os.getenv("HF_TOKEN") or os.getenv("HF_token")
            api = HfApi(token=token)
            run_tag = os.path.basename(os.path.normpath(args.output_dir))
            for local_f, remote_name in [
                (best_path, f"{run_tag}_best.pt"),
                (thresholds_json, f"{run_tag}_thresholds.json"),
                (metrics_csv, f"{run_tag}_metrics.csv"),
                (summary_json, f"{run_tag}_summary.json"),
            ]:
                if os.path.exists(local_f):
                    api.upload_file(path_or_fileobj=local_f, path_in_repo=remote_name, repo_id=args.hf_repo)
                    print(f"Uploaded {remote_name} -> hf://{args.hf_repo}", flush=True)

        if args.cleanup_last and os.path.exists(last_path):
            _flush_pending_save()
            os.remove(last_path)
            print(f"Removed resumable checkpoint {last_path} after clean completion.", flush=True)

    except Exception as exc:
        tracker.write(
            status="failed", stage="failed", stage_epoch=0,
            stage_total_epochs=0, global_epoch=global_epoch,
            best_mAP=best_mAP, best_source=best_source, best_epoch=best_epoch,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        try:
            _flush_pending_save()
        finally:
            save_executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
