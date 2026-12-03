"""Default configuration for unified ball python morph training."""
from dataclasses import dataclass

from src.model import DEFAULT_MODEL_NAME


@dataclass
class TrainingConfig:
    # Data (pure local / Colab paths — no GCS bucket dependency)
    csv_path: str = "data/top37_gene_df.csv"
    img_dir: str = "data/img"
    split_csv: str = "data/top37_splits.csv"
    exclude_listings_csv: str | None = None
    output_dir: str = "runs/v3_convnext_large"
    subset_frac: float | None = None
    legacy_split: bool = False

    # Model
    model_name: str = DEFAULT_MODEL_NAME
    head_type: str = "attention"  # "attention" (Query2Label) or "linear"
    d_model: int = 512
    drop_path_rate: float = 0.2
    head_dropout: float = 0.2

    # Image & transforms
    image_size: int = 384
    progressive_size: int = 480
    progressive_epochs: int = 4
    crop_mode: str = "letterbox"  # "letterbox", "squash", or "center_crop"
    blur_prob: float = 0.15

    # Loss & regularization
    loss_name: str = "asl"  # "asl" or "bce"
    asl_gamma_neg: float = 2.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.02
    pos_label_smoothing: float = 0.02
    mixup_prob: float = 0.0  # Off by default: Mixup distorts subtle color morphs

    # Optimization
    batch_size: int = 32
    grad_accum: int = 1
    head_warmup_epochs: int = 2
    head_warmup_lr: float = 1e-3
    finetune_epochs: int = 12
    backbone_lr: float = 1.5e-4
    head_finetune_lr: float = 5e-4
    layer_decay: float = 0.8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 4

    # EMA & TTA
    ema_decay: float = 0.9995
    tta_mode: str = "hvflip"  # "none", "hflip", or "hvflip"

    # Runtime / Hardware
    num_workers: int = 8
    prefetch_factor: int = 4
    use_bf16: bool = True
    use_channels_last: bool = True
    use_grad_ckpt: bool = False  # Not needed on Colab A100 40/80GB; enable on L4/5070Ti if OOM
    use_compile: bool = False
    save_fp16_best: bool = True
    seed: int = 123
