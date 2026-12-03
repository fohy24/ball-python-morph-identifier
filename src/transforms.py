"""Image transforms and TTA helpers for ball python morph classification.

Preserves whole-snake framing (headstamps, belly flames, pied tails) via
letterbox padding or squash resizing, uses gentle color-preserving jitter
(hue=0.0), and pulls normalization stats from the chosen backbone.
"""
from typing import Sequence

import torch
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms.v2 import functional as F

# Legacy dataset normalization (kept only for loading pre-v3 checkpoints)
LEGACY_DATASET_MEAN = (0.6007, 0.5679, 0.5206)
LEGACY_DATASET_STD = (0.2411, 0.2392, 0.2479)
LEGACY_RESIZE_RATIO = 1.14


class PadToSquare:
    """Pad an image tensor (C, H, W) or PIL Image to square without cropping."""

    def __init__(self, fill: int = 128):
        self.fill = fill

    def __call__(self, img):
        if isinstance(img, torch.Tensor):
            _, h, w = img.shape
        else:
            w, h = img.size
        if h == w:
            return img
        max_side = max(h, w)
        pad_left = (max_side - w) // 2
        pad_right = max_side - w - pad_left
        pad_top = (max_side - h) // 2
        pad_bottom = max_side - h - pad_top
        return F.pad(img, [pad_left, pad_top, pad_right, pad_bottom], fill=self.fill)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fill={self.fill})"


def get_train_transform(
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    crop_mode: str = "letterbox",
    blur_prob: float = 0.15,
) -> v2.Compose:
    ops: list = [v2.ToImage()]

    if crop_mode == "letterbox":
        ops.append(PadToSquare(fill=128))
        ops.append(
            v2.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
    elif crop_mode == "squash":
        ops.append(
            v2.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
    elif crop_mode == "center_crop":
        ops.append(
            v2.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
    else:
        raise ValueError(f"Unknown crop_mode '{crop_mode}'")

    ops.extend([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        # Single affine resampling pass (avoids double-blurring from Rotation + Affine)
        v2.RandomAffine(
            degrees=20,
            translate=(0.06, 0.06),
            scale=(0.90, 1.10),
            interpolation=InterpolationMode.BILINEAR,
            fill=128,
        ),
        # Color defines morphs: keep hue=0.0 and saturation gentle
        v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.08, hue=0.0),
    ])

    if blur_prob > 0.0:
        ops.append(
            v2.RandomApply(
                [v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
                p=blur_prob,
            )
        )

    ops.extend([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
        v2.RandomErasing(p=0.15, scale=(0.02, 0.10)),
    ])
    return v2.Compose(ops)


def get_eval_transform(
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    crop_mode: str = "letterbox",
) -> v2.Compose:
    ops: list = [v2.ToImage()]
    if crop_mode == "letterbox":
        ops.append(PadToSquare(fill=128))
        ops.append(
            v2.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
    elif crop_mode == "squash":
        ops.append(
            v2.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
    elif crop_mode == "center_crop":
        ops.append(v2.Resize(int(image_size * LEGACY_RESIZE_RATIO), antialias=True))
        ops.append(v2.CenterCrop(image_size))
    else:
        raise ValueError(f"Unknown crop_mode '{crop_mode}'")

    ops.extend([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
    ])
    return v2.Compose(ops)


def predict_probs_tta(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    tta_mode: str = "hflip",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass with optional flip TTA.

    Returns (base_logits, tta_probs) where tta_probs are averaged in float32.
    """
    base_logits = model(inputs)
    if tta_mode == "none":
        return base_logits, torch.sigmoid(base_logits.float())

    probs = torch.sigmoid(base_logits.float())
    if tta_mode == "hflip":
        logits_h = model(torch.flip(inputs, dims=[3]))
        probs = 0.5 * (probs + torch.sigmoid(logits_h.float()))
        return base_logits, probs

    if tta_mode == "hvflip":
        logits_h = model(torch.flip(inputs, dims=[3]))
        logits_v = model(torch.flip(inputs, dims=[2]))
        logits_hv = model(torch.flip(inputs, dims=[2, 3]))
        probs = 0.25 * (
            probs
            + torch.sigmoid(logits_h.float())
            + torch.sigmoid(logits_v.float())
            + torch.sigmoid(logits_hv.float())
        )
        return base_logits, probs

    raise ValueError(f"Unknown tta_mode '{tta_mode}'. Expected 'none', 'hflip', or 'hvflip'.")
