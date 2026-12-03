"""Stage 1 Fast Ablations runner (Colab / local GPU).

Runs 3 controlled ablations on a deterministic 25% listing-stratified subset of
`top37_clean_df.csv` using the persisted `top37_clean_splits.csv` (zero leakage,
identical train/val/test splits across all 3 runs):

  1. s1_asl_attention  (ASL loss + Query2Label spatial attention head) [baseline]
  2. s1_bce_attention  (BCE loss + Query2Label spatial attention head) [loss ablation]
  3. s1_asl_linear     (ASL loss + LayerNorm/Linear head)              [head ablation]

Resumable across Colab disconnects: any ablation that already wrote `summary.json`
is skipped automatically; an in-progress ablation resumes from `last.pt`.
Selects the winning (loss, head) strictly on validation `val_mAP_tta` and writes
`stage1_comparison.csv` + `stage1_winner.json` into `--output-root`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import time
from typing import Any

import pandas as pd
import torch


ABLATIONS = [
    {"name": "s1_asl_attention", "loss": "asl", "head": "attention"},
    {"name": "s1_bce_attention", "loss": "bce", "head": "attention"},
    {"name": "s1_asl_linear", "loss": "asl", "head": "linear"},
]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def detect_gpu_profile() -> dict[str, Any]:
    cpu_count = os.cpu_count() or 4
    num_workers = min(8, max(2, cpu_count - 2))
    if not torch.cuda.is_available():
        return {
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "batch_size": 8,
            "grad_accum": 4,
            "grad_ckpt": False,
            "compile": False,
            "no_bf16": True,
            "num_workers": num_workers,
        }
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name
    bf16_ok = torch.cuda.is_bf16_supported()
    if vram_gb >= 35.0:
        # Colab A100 40GB / 80GB
        return {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "batch_size": 32,
            "grad_accum": 1,
            "grad_ckpt": False,
            "compile": True,
            "no_bf16": not bf16_ok,
            "num_workers": num_workers,
        }
    if vram_gb >= 20.0:
        # Colab L4 24GB
        return {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "batch_size": 16,
            "grad_accum": 2,
            "grad_ckpt": True,
            "compile": True,
            "no_bf16": not bf16_ok,
            "num_workers": num_workers,
        }
    # Colab T4 15GB or 16GB local GPU
    return {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "batch_size": 8,
        "grad_accum": 4,
        "grad_ckpt": True,
        "compile": False,
        "no_bf16": not bf16_ok,
        "num_workers": num_workers,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="/content/data/top37_clean_df.csv")
    p.add_argument("--img-dir", default="/content/data/img_512")
    p.add_argument("--split-csv", default="/content/data/top37_clean_splits.csv")
    p.add_argument("--output-root", default="/content/drive/MyDrive/bp_runs/stage1_ablations")
    p.add_argument("--subset", type=float, default=0.25)
    p.add_argument("--head-epochs", type=int, default=1)
    p.add_argument("--finetune-epochs", type=int, default=5)
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="hflip")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_root, exist_ok=True)
    status_path = os.path.join(args.output_root, "stage1_status.json")
    comparison_csv = os.path.join(args.output_root, "stage1_comparison.csv")
    winner_json = os.path.join(args.output_root, "stage1_winner.json")

    profile = detect_gpu_profile()
    batch_size = args.batch_size or profile["batch_size"]
    grad_accum = args.grad_accum or profile["grad_accum"]
    num_workers = args.num_workers if args.num_workers is not None else profile["num_workers"]
    use_compile = (not args.no_compile) and profile["compile"]
    use_grad_ckpt = args.grad_ckpt or profile["grad_ckpt"]
    no_bf16 = profile["no_bf16"]

    print(
        f"=== Stage 1 Fast Ablations ===\n"
        f"GPU: {profile['gpu_name']} ({profile['vram_gb']} GB) | "
        f"bs={batch_size} x accum={grad_accum} | grad_ckpt={use_grad_ckpt} | "
        f"compile={use_compile} | workers={num_workers}\n"
        f"Subset={args.subset:.0%} | epochs={args.head_epochs} head + {args.finetune_epochs} ft @{args.image_size}px | TTA={args.tta}",
        flush=True,
    )

    stage_start = time.time()
    completed_summaries: list[dict[str, Any]] = []

    def update_stage_status(state: str, current_idx: int, current_name: str | None, error: str | None = None) -> None:
        payload: dict[str, Any] = {
            "stage": "stage1_ablations",
            "status": state,
            "gpu_name": profile["gpu_name"],
            "gpu_mem_gb": profile["vram_gb"],
            "total_runs": len(ABLATIONS),
            "completed_runs": len(completed_summaries),
            "current_run_index": current_idx,
            "current_run_name": current_name,
            "started_utc": datetime.fromtimestamp(stage_start, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "updated_utc": _utc_iso(),
            "elapsed_sec": round(time.time() - stage_start, 1),
            "runs": [
                {
                    "name": s["run_name"],
                    "loss": s["config"]["loss"],
                    "head": s["config"]["head"],
                    "val_mAP_tta": s["val_mAP_tta"],
                    "test_mAP_tta": s["test_mAP_tta"],
                    "listing_mAP": s["listing_mAP"],
                    "test_f1_micro": s["test_f1_micro"],
                    "test_f1_macro": s["test_f1_macro"],
                    "img_exact_match": s["img_exact_match"],
                    "listing_exact_match": s["listing_exact_match"],
                    "elapsed_sec": s["elapsed_sec"],
                }
                for s in completed_summaries
            ],
        }
        if error:
            payload["error"] = error
        _write_json_atomic(status_path, payload)

    for idx, spec in enumerate(ABLATIONS, 1):
        run_name = spec["name"]
        run_dir = os.path.join(args.output_root, run_name)
        summary_path = os.path.join(run_dir, "summary.json")

        if os.path.exists(summary_path):
            print(f"\n[{idx}/{len(ABLATIONS)}] Skipping completed ablation: {run_name} ({summary_path})", flush=True)
            with open(summary_path, encoding="utf-8") as f:
                completed_summaries.append(json.load(f))
            update_stage_status("running", idx, run_name)
            continue

        print(
            f"\n{'=' * 70}\n"
            f"[{idx}/{len(ABLATIONS)}] Starting ablation: {run_name} "
            f"(loss={spec['loss']}, head={spec['head']})\n"
            f"{'=' * 70}",
            flush=True,
        )
        update_stage_status("running", idx, run_name)

        cmd = [
            sys.executable, "-u", "train.py",
            "--csv", args.csv,
            "--img-dir", args.img_dir,
            "--split-csv", args.split_csv,
            "--output-dir", run_dir,
            "--subset", str(args.subset),
            "--loss", spec["loss"],
            "--head", spec["head"],
            "--image-size", str(args.image_size),
            "--progressive-epochs", "0",
            "--head-epochs", str(args.head_epochs),
            "--finetune-epochs", str(args.finetune_epochs),
            "--batch-size", str(batch_size),
            "--grad-accum", str(grad_accum),
            "--num-workers", str(num_workers),
            "--tta", args.tta,
            "--seed", str(args.seed),
            "--resume",
            "--cleanup-last",
        ]
        if use_compile:
            cmd.append("--compile")
        if use_grad_ckpt:
            cmd.append("--grad-ckpt")
        if no_bf16:
            cmd.append("--no-bf16")

        print("Command:", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            err_msg = f"Ablation {run_name} failed with exit code {proc.returncode}"
            update_stage_status("failed", idx, run_name, error=err_msg)
            raise SystemExit(err_msg)

        with open(summary_path, encoding="utf-8") as f:
            completed_summaries.append(json.load(f))
        update_stage_status("running", idx, run_name)

    # Rank strictly by validation val_mAP_tta (no test leakage in selection)
    rows = []
    for s in completed_summaries:
        rows.append({
            "run_name": s["run_name"],
            "loss": s["config"]["loss"],
            "head": s["config"]["head"],
            "val_mAP_tta": s["val_mAP_tta"],
            "best_val_mAP_no_tta": s["best_val_mAP_no_tta"],
            "test_mAP_tta": s["test_mAP_tta"],
            "listing_mAP": s["listing_mAP"],
            "test_f1_micro": s["test_f1_micro"],
            "test_f1_macro": s["test_f1_macro"],
            "test_roc_auc_macro": s.get("test_roc_auc_macro"),
            "img_exact_match": s["img_exact_match"],
            "listing_exact_match": s["listing_exact_match"],
            "best_epoch": s["best_epoch"],
            "best_source": s["best_source"],
            "elapsed_sec": s["elapsed_sec"],
        })
    comp_df = pd.DataFrame(rows).sort_values("val_mAP_tta", ascending=False).reset_index(drop=True)
    comp_df.to_csv(comparison_csv, index=False)

    winner_row = comp_df.iloc[0].to_dict()
    winner_payload = {
        "selected_utc": _utc_iso(),
        "selection_metric": "val_mAP_tta",
        "winner_run_name": winner_row["run_name"],
        "loss": winner_row["loss"],
        "head": winner_row["head"],
        "val_mAP_tta": float(winner_row["val_mAP_tta"]),
        "test_mAP_tta": float(winner_row["test_mAP_tta"]),
        "listing_mAP": float(winner_row["listing_mAP"]),
        "comparison": rows,
        "total_stage1_elapsed_sec": round(time.time() - stage_start, 1),
    }
    _write_json_atomic(winner_json, winner_payload)
    update_stage_status("completed", len(ABLATIONS), None)

    print("\n=== Stage 1 Ablation Comparison (sorted by Val mAP TTA) ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print(
        f"\nSelected Stage 2 configuration: loss={winner_payload['loss']} | head={winner_payload['head']} "
        f"(val_mAP_tta={winner_payload['val_mAP_tta']:.4f}, test_mAP_tta={winner_payload['test_mAP_tta']:.4f}, "
        f"listing_mAP={winner_payload['listing_mAP']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
