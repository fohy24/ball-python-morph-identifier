"""Unified model definitions, spatial attention head, and checkpoint loader.

Supports:
  - Any timm backbone (default: convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384)
    with either a per-morph spatial cross-attention head (`attention`, Query2Label /
    ML-Decoder style) or a clean LayerNorm + Linear head (`linear`).
  - Automatic loading of both new format_version>=2 checkpoints AND legacy v1/v2
    torchvision EfficientNetV2-L checkpoints so thresholding and app.py stay in sync.
"""
from __future__ import annotations

import math
from typing import Any

import timm
import torch
import torch.nn as nn
from torchvision import models

from src.transforms import LEGACY_DATASET_MEAN, LEGACY_DATASET_STD

DEFAULT_MODEL_NAME = "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384"

# Legacy 37-morph label order (fallback if a legacy v2 checkpoint has no embedded labels)
DEFAULT_TOP37_LABELS = [
    "Pastel", "Clown", "Yellow Belly", "Enchi", "Piebald", "Leopard",
    "Orange Dream", "Fire", "Mojave", "Spotnose", "Banana", "Desert Ghost",
    "Black Pastel", "Hypo", "Normal", "Pinstripe", "GHI", "Lesser",
    "Cinnamon", "Red Stripe", "Black Head", "Super Pastel", "Chocolate",
    "Axanthic (VPI)", "Cypress", "Vanilla", "Gravel", "Butter", "Ultramel",
    "Asphalt", "Calico", "Stranger", "Spider", "Lavender Albino",
    "Hurricane", "Mahogany", "Albino",
]


class Query2LabelHead(nn.Module):
    """Per-morph spatial cross-attention head (Query2Label / ML-Decoder style).

    Instead of collapsing the entire snake into one global average pooled vector,
    each of the `num_labels` learnable morph queries attends over the spatial
    feature grid/tokens so headstamp morphs (Spotnose, Clown, Fire), belly-edge
    morphs (Yellow Belly, Gravel, Asphalt), and saddle/pattern morphs (Piebald,
    Pinstripe, Leopard) can attend to their own diagnostic regions.
    Zero BatchNorm layers.
    """

    def __init__(
        self,
        in_features: int,
        num_labels: int,
        d_model: int = 512,
        num_heads: int = 8,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.d_model = d_model

        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
        )
        self.query_embed = nn.Parameter(torch.empty(1, num_labels, d_model))
        nn.init.trunc_normal_(self.query_embed, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.out_drop = nn.Dropout(dropout)

        # Independent linear projection per morph query: (K, D) -> K logits
        self.class_weight = nn.Parameter(torch.empty(num_labels, d_model))
        self.class_bias = nn.Parameter(torch.zeros(num_labels))
        nn.init.kaiming_uniform_(self.class_weight, a=math.sqrt(5))

    def _to_tokens(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim == 4:
            # Handle both (B, C, H, W) [ConvNeXt, EffNet] and (B, H, W, C) [Swin]
            if feat.shape[1] == self.input_proj[0].normalized_shape[0]:
                # (B, C, H, W) -> (B, H*W, C)
                return feat.flatten(2).transpose(1, 2)
            # (B, H, W, C) -> (B, H*W, C)
            return feat.flatten(1, 2)
        if feat.ndim == 3:
            return feat
        raise ValueError(f"Unexpected spatial feature shape: {tuple(feat.shape)}")

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        tokens = self.input_proj(self._to_tokens(feat))  # (B, N, D)
        queries = self.query_embed.expand(tokens.size(0), -1, -1)  # (B, K, D)
        attn_out, _ = self.cross_attn(queries, tokens, tokens, need_weights=False)
        h = self.norm1(queries + attn_out)
        h = self.norm2(h + self.ffn(h))
        h = self.out_drop(h)
        logits = (h * self.class_weight.unsqueeze(0)).sum(dim=-1) + self.class_bias
        return logits


class MorphClassifier(nn.Module):
    """Unified timm backbone + multi-label head."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        head_type: str = "attention",
        pretrained: bool = True,
        drop_path_rate: float = 0.2,
        head_dropout: float = 0.2,
        d_model: int = 512,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.head_type = head_type
        self._backbone_frozen = False

        create_kwargs: dict[str, Any] = {
            "pretrained": pretrained,
            "num_classes": 0,
        }
        if drop_path_rate > 0:
            create_kwargs["drop_path_rate"] = drop_path_rate

        if head_type == "attention":
            # Do NOT pass global_pool="" before loading pretrained weights: timm's
            # convnext_large_mlp switches head.pre_logits.fc from Linear to 1x1 Conv2d
            # when global_pool="", breaking strict pretrained state_dict loading.
            self.backbone = timm.create_model(model_name, **create_kwargs)
            # Query2Label uses backbone.forward_features() directly, so drop unused
            # classifier/pre_logits head after pretrained weights are loaded.
            if hasattr(self.backbone, "head"):
                self.backbone.head = nn.Identity()
            self.head = Query2LabelHead(
                in_features=self.backbone.num_features,
                num_labels=num_labels,
                d_model=d_model,
                num_heads=8,
                dropout=head_dropout,
            )
        elif head_type == "linear":
            self.backbone = timm.create_model(model_name, **create_kwargs)
            self.head = nn.Sequential(
                nn.LayerNorm(self.backbone.num_features),
                nn.Dropout(head_dropout),
                nn.Linear(self.backbone.num_features, num_labels),
            )
        else:
            raise ValueError(f"Unknown head_type '{head_type}'. Expected 'attention' or 'linear'.")

    def data_config(self) -> dict[str, Any]:
        return timm.data.resolve_model_data_config(self.backbone)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(enable)

    def set_backbone_trainable(self, trainable: bool) -> None:
        self._backbone_frozen = not trainable
        for p in self.backbone.parameters():
            p.requires_grad = trainable
        if not trainable:
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen backbone in eval() so BatchNorm running stats never drift in Phase 1
        if mode and self._backbone_frozen:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_type == "attention":
            feat = self.backbone.forward_features(x)
            return self.head(feat)
        feat = self.backbone(x)
        return self.head(feat)


def has_batchnorm(model: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    no_decay_tokens = ("pos_embed", "cls_token", "reg_token", "query_embed", "gamma", "norm")
    return any(tok in name.lower() for tok in no_decay_tokens)


def _assign_backbone_stage_id(param_name: str) -> tuple[int, int]:
    """Map backbone parameter name to (stage_idx, num_stages) for layer-wise LR decay."""
    # ConvNeXt: stem (0), stages.0..3 (1..4), head/norm (5)
    if param_name.startswith("stem"):
        return 0, 5
    if param_name.startswith("stages."):
        parts = param_name.split(".")
        stage = int(parts[1])
        return stage + 1, 5
    # Swin: patch_embed (0), layers.0..3 (1..4)
    if param_name.startswith("layers."):
        stage = int(param_name.split(".")[1])
        return stage + 1, 5
    # ViT / EVA-02 / DINOv2: patch_embed (0), blocks.0..23 (bucketed into 6 stages)
    if param_name.startswith(("patch_embed", "cls_token", "pos_embed", "reg_token")):
        return 0, 6
    if param_name.startswith("blocks."):
        blk = int(param_name.split(".")[1])
        # Works for both 7-block EfficientNetV2 (0..6) and 12/24-block ViT
        if blk <= 6:
            return min(blk // 2 + 1, 5), 6
        return min(blk // 4 + 1, 5), 6
    if param_name.startswith(("conv_stem", "bn1")):
        return 0, 6
    return 5, 6


def build_param_groups(
    model: MorphClassifier,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 0.01,
    layer_decay: float = 0.8,
) -> list[dict[str, Any]]:
    """Build optimizer param groups with layer-wise LR decay + no-decay split."""
    groups: dict[tuple[float, float], list[torch.Tensor]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if _is_no_decay(name, p) else weight_decay
        if name.startswith("head."):
            lr = head_lr
        else:
            sub = name.removeprefix("backbone.")
            stage_id, max_stage = _assign_backbone_stage_id(sub)
            scale = layer_decay ** (max_stage - stage_id)
            lr = backbone_lr * scale
        groups.setdefault((lr, wd), []).append(p)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]


def strip_compile_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def _build_legacy_torchvision_model(num_labels: int) -> nn.Module:
    m = models.efficientnet_v2_l(weights=None)
    m.classifier = nn.Sequential(
        nn.Linear(1280, 2048),
        nn.BatchNorm1d(2048),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(2048, num_labels),
    )
    return m


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device | str = "cpu",
    weights: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load either a new timm MorphClassifier checkpoint or a legacy torchvision v1/v2 checkpoint.

    `weights`:
      - 'auto': uses 'model_state_dict' for format_version>=2 (best.pt already stores
        the best EMA/live winner with refreshed BN), or 'ema_state_dict' (falling back
        to 'model_state_dict') for legacy checkpoints.
      - 'ema' / 'live': explicitly choose 'ema_state_dict' or 'model_state_dict'.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    is_new_format = ckpt.get("format_version", 1) >= 2 and "model_name" in ckpt

    if weights == "auto":
        if is_new_format:
            state_key = "model_state_dict"
        else:
            state_key = "ema_state_dict" if "ema_state_dict" in ckpt else "model_state_dict"
    elif weights == "ema":
        state_key = "ema_state_dict"
    elif weights == "live":
        state_key = "model_state_dict"
    else:
        raise ValueError(f"Unknown weights='{weights}'")

    if state_key not in ckpt:
        raise KeyError(
            f"Checkpoint {checkpoint_path} has no '{state_key}'. "
            f"Available keys: {sorted(ckpt.keys())}"
        )

    state_dict = strip_compile_prefix(ckpt[state_key])

    if is_new_format:
        labels = list(ckpt["labels"])
        model = MorphClassifier(
            model_name=ckpt["model_name"],
            num_labels=len(labels),
            head_type=ckpt.get("head_type", "attention"),
            pretrained=False,
            drop_path_rate=0.0,
            d_model=int(ckpt.get("d_model", 512)),
        )
        model.load_state_dict(state_dict)
        meta = {
            "format_version": ckpt["format_version"],
            "is_legacy": False,
            "model_name": ckpt["model_name"],
            "head_type": ckpt.get("head_type", "attention"),
            "labels": labels,
            "num_labels": len(labels),
            "image_size": int(ckpt["image_size"]),
            "crop_mode": ckpt.get("crop_mode", "letterbox"),
            "norm_mean": tuple(ckpt["norm_mean"]),
            "norm_std": tuple(ckpt["norm_std"]),
            "epoch": ckpt.get("epoch"),
            "phase": ckpt.get("phase"),
            "valid_mAP": ckpt.get("valid_mAP"),
            "ema_valid_mAP": ckpt.get("ema_valid_mAP"),
            "weights_key": state_key,
            "bn_updated": bool(ckpt.get("bn_updated", True)),
        }
    else:
        # Legacy v1/v2 torchvision EfficientNetV2-L checkpoint
        out_weight = state_dict["classifier.4.weight"]
        num_labels = int(out_weight.shape[0])
        labels = list(ckpt["labels"]) if "labels" in ckpt else (
            DEFAULT_TOP37_LABELS if num_labels == len(DEFAULT_TOP37_LABELS)
            else [f"morph_{i}" for i in range(num_labels)]
        )
        model = _build_legacy_torchvision_model(num_labels)
        model.load_state_dict(state_dict)
        image_size = int(ckpt.get("image_size", 480))
        crop_mode = "center_crop" if image_size >= 480 else "squash"
        meta = {
            "format_version": 1,
            "is_legacy": True,
            "model_name": "torchvision.efficientnet_v2_l",
            "head_type": "legacy_mlp_bn",
            "labels": labels,
            "num_labels": num_labels,
            "image_size": image_size,
            "crop_mode": crop_mode,
            "norm_mean": LEGACY_DATASET_MEAN,
            "norm_std": LEGACY_DATASET_STD,
            "epoch": ckpt.get("epoch"),
            "phase": ckpt.get("phase"),
            "valid_mAP": ckpt.get("valid_mAP"),
            "ema_valid_mAP": ckpt.get("ema_valid_mAP"),
            "weights_key": state_key,
            "bn_updated": False,
        }

    model.to(device).eval()
    return model, meta
