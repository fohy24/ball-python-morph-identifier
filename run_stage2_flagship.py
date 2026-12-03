"""Stage 2 Flagship Single-Model runner (Colab / local GPU).

Reads the winning (loss, head) from Stage 1 (`stage1_winner.json`, defaulting to
`loss=asl, head=attention` if absent or overridden), auto-configures batch size /
gradient checkpointing for the attached GPU, and runs full training:
  - 2 epochs head warmup @ 384px (backbone frozen + .eval())
  - 12 epochs full fine-tune @ 384px (layer-wise LR decay + clean EMA)
  - 4 epochs progressive high-res fine-tune @ 480px
  - Final hvflip TTA evaluation, PR-curve thresholds, listing-level metrics,
    and automatic HuggingFace Hub upload to `samfhy/morphmarket_model`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import torch

from run_stage1_ablations import detect_gpu_profile


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="/content/data/top37_clean_df.csv")
    p.add_argument("--img-dir", default="/content/data/img_512")
    p.add_argument("--split-csv", default="/content/data/top37_clean_splits.csv")
    p.add_argument("--stage1-winner", default="/content/drive/MyDrive/bp_runs/stage1_ablations/stage1_winner.json")
    p.add_argument("--output-dir", default="/content/drive/MyDrive/bp_runs/v3_convnext_large")
    p.add_argument("--loss", choices=["asl", "bce"], default=None, help="Override Stage 1 winning loss")
    p.add_argument("--head", choices=["attention", "linear"], default=None, help="Override Stage 1 winning head")
    p.add_argument("--head-epochs", type=int, default=2)
    p.add_argument("--finetune-epochs", type=int, default=12)
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--progressive-size", type=int, default=480)
    p.add_argument("--progressive-epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--grad-ckpt", action="store_true", help="Force gradient checkpointing even on A100")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable auto gradient checkpointing")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="hvflip")
    p.add_argument("--hf-repo", default="samfhy/morphmarket_model")
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    loss = args.loss
    head = args.head

    if (loss is None or head is None) and args.stage1_winner and os.path.exists(args.stage1_winner):
        with open(args.stage1_winner, encoding="utf-8") as f:
            w = json.load(f)
        loss = loss or w.get("loss", "asl")
        head = head or w.get("head", "attention")
        print(
            f"Loaded Stage 1 winner from {args.stage1_winner}: "
            f"loss={loss}, head={head} (val_mAP_tta={w.get('val_mAP_tta')})",
            flush=True,
        )
    else:
        loss = loss or "asl"
        head = head or "attention"
        print(f"Using Stage 2 config: loss={loss}, head={head}", flush=True)

    profile = detect_gpu_profile()
    batch_size = args.batch_size or profile["batch_size"]
    grad_accum = args.grad_accum or profile["grad_accum"]
    num_workers = args.num_workers if args.num_workers is not None else profile["num_workers"]
    use_compile = (not args.no_compile) and profile["compile"]

    # Empirically measured on ConvNeXt-Large BF16: 480px @ bs=32 peaks ~26 GB,
    # fitting cleanly on A100 40GB/80GB without gradient checkpointing (~30% faster).
    # Automatically enable grad_ckpt only on <35 GB GPUs (L4 24GB / T4 15GB).
    auto_grad_ckpt = profile["grad_ckpt"] or (profile["vram_gb"] < 35.0)
    use_grad_ckpt = False if args.no_grad_ckpt else (args.grad_ckpt or auto_grad_ckpt)
    no_bf16 = profile["no_bf16"]

    print(
        f"=== Stage 2 Flagship Single Model ===\n"
        f"GPU: {profile['gpu_name']} ({profile['vram_gb']} GB) | "
        f"bs={batch_size} x accum={grad_accum} | grad_ckpt={use_grad_ckpt} | "
        f"compile={use_compile} | workers={num_workers}\n"
        f"Schedule: {args.head_epochs} head + {args.finetune_epochs} ft @{args.image_size}px + "
        f"{args.progressive_epochs} prog @{args.progressive_size}px | TTA={args.tta}",
        flush=True,
    )

    cmd = [
        sys.executable, "-u", "train.py",
        "--csv", args.csv,
        "--img-dir", args.img_dir,
        "--split-csv", args.split_csv,
        "--output-dir", args.output_dir,
        "--loss", loss,
        "--head", head,
        "--image-size", str(args.image_size),
        "--progressive-size", str(args.progressive_size),
        "--progressive-epochs", str(args.progressive_epochs),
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
    if (not args.no_hf_upload) and args.hf_repo:
        cmd.extend(["--hf-repo", args.hf_repo])

    print("Command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"Stage 2 training exited with code {proc.returncode}")


if __name__ == "__main__":
    main()
