"""Multi-backbone unsupervised & reference feature extraction for ball python morphs.

Extracts compact fp16 embeddings for all images in `cohort_manifest.csv` using
cached BiRefNet foreground masks (composited onto neutral gray 128), saving
each representation independently to Drive so runs are crash-resumable:

  1. dinov2_seg_rgb_patch  - DINOv2-Large foreground-masked mean patch token (1024-d, primary!)
  2. dinov2_seg_rgb_cls    - DINOv2-Large CLS token on segmented RGB snake (1024-d)
  3. dinov2_seg_gray_patch - DINOv2-Large foreground-masked patch token on grayscale snake (pattern-only)
  4. dinov2_raw_rgb_cls    - DINOv2-Large CLS token on UNSEGMENTED letterbox image (background control)
  5. bioclip_seg_rgb       - BioCLIP-2 (fallback: BioCLIP) on segmented RGB snake (768-d)
  6. cielab_fg_color       - Pure perceptual CIELAB + HSV foreground color signature (0 learned params)
  7. v3_convnext_ref       - Supervised v3 ConvNeXt-Large penultimate features (1536-d) + 37-class probs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.model import load_model_from_checkpoint
from src.transforms import PadToSquare

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _detect_img_ext(img_dir: str, sample_id: str) -> str:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        if os.path.exists(os.path.join(img_dir, f"{sample_id}{ext}")):
            return ext
    return ".jpg"


def _load_all_masks_in_ram(mask_meta: pd.DataFrame, chunks_dir: str, img_ids: np.ndarray) -> np.ndarray:
    """Load all 128x128 uint8 masks into contiguous RAM aligned with `img_ids` (~1.2 GB for 75k imgs)."""
    id_to_row = {str(iid): i for i, iid in enumerate(img_ids)}
    n = len(img_ids)
    # Peek mask size from first chunk
    first_cid = int(mask_meta["chunk_id"].iloc[0])
    sample = np.load(os.path.join(chunks_dir, f"masks_chunk_{first_cid:03d}.npz"))["masks"]
    msz = int(sample.shape[1])
    out = np.full((n, msz, msz), 255, dtype=np.uint8)

    for cid, grp in mask_meta.groupby("chunk_id"):
        z = np.load(os.path.join(chunks_dir, f"masks_chunk_{int(cid):03d}.npz"))
        masks = z["masks"]
        c_ids = z["img_ids"].astype(str)
        for pos, iid in enumerate(c_ids):
            r = id_to_row.get(iid)
            if r is not None:
                out[r] = masks[pos]
    return out


class MaskedSnakeDataset(Dataset):
    """Yields raw letterboxed image [0,1] and aligned soft mask [0,1] at `image_size`."""

    def __init__(
        self,
        img_ids: np.ndarray,
        img_dir: str,
        masks_u8: np.ndarray | None,
        image_size: int,
    ):
        self.img_ids = np.asarray(img_ids, dtype=str)
        self.img_dir = img_dir
        self.masks_u8 = masks_u8
        self.image_size = image_size
        self.img_ext = _detect_img_ext(img_dir, self.img_ids[0]) if len(self.img_ids) > 0 else ".jpg"
        self.pad = PadToSquare(fill=128)
        self.to_tensor = v2.Compose([
            v2.ToImage(),
            self.pad,
            v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ])

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int):
        iid = self.img_ids[idx]
        with Image.open(os.path.join(self.img_dir, f"{iid}{self.img_ext}")) as im:
            img_t = self.to_tensor(im.convert("RGB"))  # (3, S, S) in [0, 1]
        if self.masks_u8 is not None:
            m = torch.from_numpy(self.masks_u8[idx]).unsqueeze(0).float().div_(255.0)  # (1, M, M)
        else:
            m = torch.ones((1, 128, 128), dtype=torch.float32)
        return img_t, m, idx


def _normalize_batch(x: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


def _composite_gray128(img_01: torch.Tensor, mask_01: torch.Tensor) -> torch.Tensor:
    """Alpha-composite image [0,1] onto neutral mid-gray (128/255) using resized mask."""
    if mask_01.shape[-2:] != img_01.shape[-2:]:
        mask_01 = F.interpolate(mask_01, size=img_01.shape[-2:], mode="bilinear", align_corners=False)
    gray = 128.0 / 255.0
    return img_01 * mask_01 + gray * (1.0 - mask_01)


def _to_grayscale_3ch(img_01: torch.Tensor) -> torch.Tensor:
    luma = 0.299 * img_01[:, 0:1] + 0.587 * img_01[:, 1:2] + 0.114 * img_01[:, 2:3]
    return luma.expand(-1, 3, -1, -1)


def _masked_patch_pool(
    tokens: torch.Tensor,
    mask_01: torch.Tensor,
    num_prefix: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Pool only snake-foreground ViT patch tokens weighted by mask area per patch."""
    patch_tokens = tokens[:, num_prefix:, :]  # (B, H*W, D)
    patch_w = F.interpolate(mask_01, size=(grid_h, grid_w), mode="area").flatten(1)  # (B, H*W)
    # Threshold faint edge bleed, fall back to uniform weights if snake area tiny
    patch_w = torch.where(patch_w >= 0.10, patch_w, torch.zeros_like(patch_w))
    denom = patch_w.sum(dim=1, keepdim=True)
    fallback = denom < 1e-4
    weights = torch.where(
        fallback,
        torch.full_like(patch_w, 1.0 / patch_w.shape[1]),
        patch_w / denom.clamp(min=1e-6),
    )
    pooled = torch.bmm(weights.unsqueeze(1), patch_tokens.float()).squeeze(1)
    return F.normalize(pooled, dim=-1)


def _save_embed_npz(path: str, img_ids: np.ndarray, embeddings: np.ndarray, meta: dict[str, Any], extra: dict[str, np.ndarray] | None = None) -> None:
    tmp = path + ".tmp.npz"
    arrays: dict[str, Any] = {
        "img_ids": img_ids,
        "embeddings": embeddings.astype(np.float16),
        "meta_json": np.array(json.dumps(meta)),
    }
    if extra:
        arrays.update(extra)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    print(f"Saved {path} | shape={embeddings.shape} | {os.path.getsize(path)/1e6:.1f} MB", flush=True)


def extract_dinov2(
    img_ids: np.ndarray,
    img_dir: str,
    masks_u8: np.ndarray,
    out_dir: str,
    model_name: str = "vit_large_patch14_reg4_dinov2.lvd142m",
    image_size: int = 392,
    batch_size: int = 64,
    num_workers: int = 4,
    overwrite: bool = False,
) -> None:
    paths = {
        "seg_rgb_patch": os.path.join(out_dir, "dinov2_seg_rgb_patch.npz"),
        "seg_rgb_cls": os.path.join(out_dir, "dinov2_seg_rgb_cls.npz"),
        "seg_gray_patch": os.path.join(out_dir, "dinov2_seg_gray_patch.npz"),
        "raw_rgb_cls": os.path.join(out_dir, "dinov2_raw_rgb_cls.npz"),
    }
    if not overwrite and all(os.path.exists(p) for p in paths.values()):
        print("DINOv2 embeddings already cached — skipping.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    print(f"\n=== Extracting DINOv2 ({model_name} @ {image_size}px) ===", flush=True)
    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0,
        img_size=image_size,
        dynamic_img_size=True,
    ).float().to(device).eval()

    data_cfg = timm.data.resolve_model_data_config(model)
    mean = tuple(data_cfg["mean"])
    std = tuple(data_cfg["std"])
    num_prefix = int(getattr(model, "num_prefix_tokens", 5))
    patch_size = int(model.patch_embed.patch_size[0])
    grid = image_size // patch_size
    embed_dim = int(model.num_features)
    print(f"  embed_dim={embed_dim} | prefix_tokens={num_prefix} | patch_grid={grid}x{grid}", flush=True)

    ds = MaskedSnakeDataset(img_ids, img_dir, masks_u8, image_size=image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    n = len(img_ids)
    emb_seg_rgb_patch = np.empty((n, embed_dim), dtype=np.float16)
    emb_seg_rgb_cls = np.empty((n, embed_dim), dtype=np.float16)
    emb_seg_gray_patch = np.empty((n, embed_dim), dtype=np.float16)
    emb_raw_rgb_cls = np.empty((n, embed_dim), dtype=np.float16)

    t0 = time.time()
    with torch.no_grad():
        for bi, (img_01, mask_01, idxs) in enumerate(loader, 1):
            img_01 = img_01.to(device, non_blocking=True)
            mask_01 = mask_01.to(device, non_blocking=True)

            seg_rgb = _composite_gray128(img_01, mask_01)
            seg_gray = _to_grayscale_3ch(seg_rgb)

            x_seg_rgb = _normalize_batch(seg_rgb, mean, std)
            x_seg_gray = _normalize_batch(seg_gray, mean, std)
            x_raw_rgb = _normalize_batch(img_01, mean, std)

            with autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                tok_seg_rgb = model.forward_features(x_seg_rgb)
                tok_seg_gray = model.forward_features(x_seg_gray)
                tok_raw_rgb = model.forward_features(x_raw_rgb)

            cls_seg = F.normalize(tok_seg_rgb[:, 0].float(), dim=-1)
            patch_seg = _masked_patch_pool(tok_seg_rgb, mask_01, num_prefix, grid, grid)
            patch_gray = _masked_patch_pool(tok_seg_gray, mask_01, num_prefix, grid, grid)
            cls_raw = F.normalize(tok_raw_rgb[:, 0].float(), dim=-1)

            idx_np = idxs.numpy()
            emb_seg_rgb_patch[idx_np] = patch_seg.cpu().numpy().astype(np.float16)
            emb_seg_rgb_cls[idx_np] = cls_seg.cpu().numpy().astype(np.float16)
            emb_seg_gray_patch[idx_np] = patch_gray.cpu().numpy().astype(np.float16)
            emb_raw_rgb_cls[idx_np] = cls_raw.cpu().numpy().astype(np.float16)

            if bi % 100 == 0 or bi == len(loader):
                done = min(bi * batch_size, n)
                el = time.time() - t0
                print(f"  DINOv2 [{bi}/{len(loader)}] {done:,}/{n:,} ({done/max(el,1e-6):.1f} img/s | {el/60:.1f}m)", flush=True)

    base_meta = {"backbone": model_name, "image_size": image_size, "embed_dim": embed_dim}
    _save_embed_npz(paths["seg_rgb_patch"], img_ids, emb_seg_rgb_patch, {**base_meta, "variant": "seg_rgb_masked_patch"})
    _save_embed_npz(paths["seg_rgb_cls"], img_ids, emb_seg_rgb_cls, {**base_meta, "variant": "seg_rgb_cls"})
    _save_embed_npz(paths["seg_gray_patch"], img_ids, emb_seg_gray_patch, {**base_meta, "variant": "seg_gray_masked_patch"})
    _save_embed_npz(paths["raw_rgb_cls"], img_ids, emb_raw_rgb_cls, {**base_meta, "variant": "raw_rgb_cls"})


def extract_bioclip(
    img_ids: np.ndarray,
    img_dir: str,
    masks_u8: np.ndarray,
    out_dir: str,
    model_id: str = "hf-hub:imageomics/bioclip-2",
    fallback_model_id: str = "hf-hub:imageomics/bioclip",
    batch_size: int = 128,
    num_workers: int = 4,
    overwrite: bool = False,
) -> None:
    out_path = os.path.join(out_dir, "bioclip_seg_rgb.npz")
    if not overwrite and os.path.exists(out_path):
        print("BioCLIP embeddings already cached — skipping.", flush=True)
        return

    import open_clip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    model = None
    used_id = None
    for mid in (model_id, fallback_model_id):
        try:
            print(f"\n=== Loading BioCLIP ({mid}) ===", flush=True)
            model, _, preprocess = open_clip.create_model_and_transforms(mid)
            used_id = mid
            break
        except Exception as exc:
            print(f"Warning: failed to load '{mid}': {exc}", flush=True)
    if model is None:
        raise RuntimeError(f"Failed to load BioCLIP ({model_id} / {fallback_model_id}).")

    model = model.float().to(device).eval()
    # Read target resolution and normalization from open_clip visual model
    img_size = getattr(model.visual, "image_size", 224)
    if isinstance(img_size, (tuple, list)):
        img_size = int(img_size[0])
    else:
        img_size = int(img_size)
    mean = tuple(getattr(model.visual, "image_mean", CLIP_MEAN) or CLIP_MEAN)
    std = tuple(getattr(model.visual, "image_std", CLIP_STD) or CLIP_STD)

    with torch.no_grad():
        dummy = torch.zeros(1, 3, img_size, img_size, device=device)
        embed_dim = int(model.encode_image(dummy).shape[-1])
    print(f"  BioCLIP ready: {used_id} | img_size={img_size} | embed_dim={embed_dim}", flush=True)

    ds = MaskedSnakeDataset(img_ids, img_dir, masks_u8, image_size=img_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    n = len(img_ids)
    emb = np.empty((n, embed_dim), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for bi, (img_01, mask_01, idxs) in enumerate(loader, 1):
            img_01 = img_01.to(device, non_blocking=True)
            mask_01 = mask_01.to(device, non_blocking=True)
            seg_rgb = _composite_gray128(img_01, mask_01)
            x = _normalize_batch(seg_rgb, mean, std)
            with autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                feat = model.encode_image(x)
            feat = F.normalize(feat.float(), dim=-1)
            emb[idxs.numpy()] = feat.cpu().numpy().astype(np.float16)
            if bi % 100 == 0 or bi == len(loader):
                done = min(bi * batch_size, n)
                el = time.time() - t0
                print(f"  BioCLIP [{bi}/{len(loader)}] {done:,}/{n:,} ({done/max(el,1e-6):.1f} img/s | {el/60:.1f}m)", flush=True)

    _save_embed_npz(
        out_path,
        img_ids,
        emb,
        {"backbone": used_id, "image_size": img_size, "embed_dim": embed_dim, "variant": "seg_rgb"},
    )


def _srgb_to_lab_np(rgb_01: np.ndarray) -> np.ndarray:
    """Exact sRGB [0,1] (N, 3) -> CIE L*a*b* (D65) in pure NumPy."""
    # Inverse sRGB companding
    lin = np.where(rgb_01 <= 0.04045, rgb_01 / 12.92, ((rgb_01 + 0.055) / 1.055) ** 2.4)
    # sRGB -> XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = lin @ M.T
    # Normalize by D65 white point
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.clip(xyz, 0.0, None)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=-1)


def _rgb_to_hsv_np(rgb_01: np.ndarray) -> np.ndarray:
    """Exact RGB [0,1] (N, 3) -> HSV [0,1] in pure NumPy."""
    r, g, b = rgb_01[:, 0], rgb_01[:, 1], rgb_01[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm]) + 4.0
    h = (h / 6.0) % 1.0
    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1)


def compute_cielab_color_vector(img_hwc_01: np.ndarray, mask_hw_01: np.ndarray) -> np.ndarray:
    """Compute a 246-d perceptual CIELAB + HSV color signature strictly over foreground snake pixels."""
    fg = mask_hw_01 >= 0.5
    if fg.sum() < 16:
        fg = np.ones_like(fg, dtype=bool)
    pixels = img_hwc_01[fg]  # (P, 3)
    lab = _srgb_to_lab_np(pixels)
    hsv = _rgb_to_hsv_np(pixels)

    # 3D CIELAB histogram (6 x 6 x 6 = 216 bins tuned to ball python pigment gamut)
    L_edges = np.array([0.0, 20.0, 35.0, 50.0, 65.0, 82.0, 101.0], dtype=np.float32)
    a_edges = np.array([-40.0, -8.0, 0.0, 8.0, 18.0, 32.0, 80.0], dtype=np.float32)
    b_edges = np.array([-40.0, -5.0, 8.0, 22.0, 40.0, 60.0, 100.0], dtype=np.float32)
    hist, _ = np.histogramdd(lab, bins=(L_edges, a_edges, b_edges))
    hist = (hist.ravel() / max(hist.sum(), 1.0)).astype(np.float32)
    # Hellinger root-transform makes L2 distance match Bhattacharyya/Hellinger color distance
    hist = np.sqrt(np.clip(hist, 0.0, None))

    # Quantiles (10, 25, 50, 75, 90) of L*, a*, b*, Saturation, Value -> 25 features
    qs = [10, 25, 50, 75, 90]
    q_L = np.percentile(lab[:, 0], qs) / 100.0
    q_a = np.percentile(lab[:, 1], qs) / 60.0
    q_b = np.percentile(lab[:, 2], qs) / 60.0
    q_S = np.percentile(hsv[:, 1], qs)
    q_V = np.percentile(hsv[:, 2], qs)

    # Diagnostic pigmentation regime fractions -> 5 features
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    frac_white = float(np.mean((lab[:, 0] > 80.0) & (chroma < 14.0)))      # Piebald / BEL / Ivory
    frac_black = float(np.mean(lab[:, 0] < 24.0))                           # 8-Ball / GHI / Black Pastel
    frac_yellow = float(np.mean((lab[:, 2] > 26.0) & (lab[:, 0] > 45.0)))   # Albino / Pastel / Banana vs Axanthic
    frac_lavender = float(np.mean((lab[:, 1] > 4.0) & (lab[:, 2] < 10.0) & (lab[:, 0] > 45.0)))  # Lavender / Banana
    mean_chroma = float(np.mean(chroma) / 60.0)                             # Axanthic (low) vs Albino/OD (high)

    vec = np.concatenate([
        hist,
        q_L, q_a, q_b, q_S, q_V,
        np.array([frac_white, frac_black, frac_yellow, frac_lavender, mean_chroma], dtype=np.float32),
    ]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def extract_cielab_color(
    img_ids: np.ndarray,
    img_dir: str,
    masks_u8: np.ndarray,
    out_dir: str,
    image_size: int = 128,
    num_workers: int = 4,
    overwrite: bool = False,
) -> None:
    out_path = os.path.join(out_dir, "cielab_fg_color.npz")
    if not overwrite and os.path.exists(out_path):
        print("CIELAB color embeddings already cached — skipping.", flush=True)
        return

    print(f"\n=== Extracting Masked CIELAB+HSV Foreground Color Features @ {image_size}px ===", flush=True)
    ds = MaskedSnakeDataset(img_ids, img_dir, masks_u8, image_size=image_size)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=num_workers)

    n = len(img_ids)
    emb = np.empty((n, 246), dtype=np.float16)
    t0 = time.time()
    for bi, (img_01, mask_01, idxs) in enumerate(loader, 1):
        imgs_np = img_01.permute(0, 2, 3, 1).numpy()
        masks_np = mask_01.squeeze(1).numpy()
        idx_np = idxs.numpy()
        for k in range(len(idx_np)):
            emb[idx_np[k]] = compute_cielab_color_vector(imgs_np[k], masks_np[k]).astype(np.float16)
        if bi % 100 == 0 or bi == len(loader):
            done = min(bi * 128, n)
            el = time.time() - t0
            print(f"  CIELAB [{bi}/{len(loader)}] {done:,}/{n:,} ({done/max(el,1e-6):.0f} img/s | {el:.1f}s)", flush=True)

    _save_embed_npz(
        out_path,
        img_ids,
        emb,
        {"backbone": "cielab_hsv_fg_analytical", "image_size": image_size, "embed_dim": 246},
    )


def extract_v3_reference(
    img_ids: np.ndarray,
    img_dir: str,
    out_dir: str,
    checkpoint_path: str | None = None,
    hf_repo: str | None = "samfhy/morphmarket_model",
    batch_size: int = 64,
    num_workers: int = 4,
    overwrite: bool = False,
) -> None:
    out_path = os.path.join(out_dir, "v3_convnext_ref.npz")
    if not overwrite and os.path.exists(out_path):
        print("Supervised v3 reference embeddings already cached — skipping.", flush=True)
        return

    ckpt_path = checkpoint_path
    if not ckpt_path or not os.path.exists(ckpt_path):
        if hf_repo:
            from huggingface_hub import hf_hub_download
            token = os.environ.get("HF_TOKEN")
            for candidate in ("v3_convnext_large_best.pt", "best.pt", "v3_convnext_large/best.pt", "model.pt"):
                try:
                    ckpt_path = hf_hub_download(repo_id=hf_repo, filename=candidate, token=token)
                    print(f"Downloaded v3 checkpoint from {hf_repo}:{candidate}", flush=True)
                    break
                except Exception:
                    continue
    if not ckpt_path or not os.path.exists(ckpt_path):
        print("Warning: v3 checkpoint not found locally or on HF — skipping supervised reference.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"\n=== Extracting Supervised v3 Reference ({ckpt_path}) ===", flush=True)
    model, meta = load_model_from_checkpoint(ckpt_path, device=device)
    model = model.float().eval()
    image_size = int(meta["image_size"])
    mean = tuple(meta["norm_mean"])
    std = tuple(meta["norm_std"])
    labels = list(meta["labels"])

    ds = MaskedSnakeDataset(img_ids, img_dir, masks_u8=None, image_size=image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    n = len(img_ids)
    embed_dim = int(model.backbone.num_features)
    emb = np.empty((n, embed_dim), dtype=np.float16)
    probs_all = np.empty((n, len(labels)), dtype=np.float16)

    t0 = time.time()
    with torch.no_grad():
        for bi, (img_01, _, idxs) in enumerate(loader, 1):
            x = _normalize_batch(img_01.to(device, non_blocking=True), mean, std)
            with autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                if getattr(model, "head_type", "linear") == "attention":
                    spatial = model.backbone.forward_features(x)
                    logits = model.head(spatial)
                    feat = spatial.mean(dim=(2, 3)) if spatial.ndim == 4 else spatial.mean(dim=1)
                    logits_f = model(torch.flip(x, dims=[3]))
                else:
                    feat = model.backbone(x)
                    logits = model.head(feat)
                    logits_f = model.head(model.backbone(torch.flip(x, dims=[3])))
            feat_n = F.normalize(feat.float(), dim=-1)
            probs = 0.5 * (torch.sigmoid(logits.float()) + torch.sigmoid(logits_f.float()))
            idx_np = idxs.numpy()
            emb[idx_np] = feat_n.cpu().numpy().astype(np.float16)
            probs_all[idx_np] = probs.cpu().numpy().astype(np.float16)
            if bi % 100 == 0 or bi == len(loader):
                done = min(bi * batch_size, n)
                el = time.time() - t0
                print(f"  v3_ref [{bi}/{len(loader)}] {done:,}/{n:,} ({done/max(el,1e-6):.1f} img/s | {el/60:.1f}m)", flush=True)

    _save_embed_npz(
        out_path,
        img_ids,
        emb,
        {
            "backbone": meta["model_name"],
            "image_size": image_size,
            "embed_dim": embed_dim,
            "labels": labels,
            "variant": "supervised_v3_penultimate",
        },
        extra={"probs": probs_all, "labels": np.array(labels)},
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--mask-dir", required=True, help="Directory produced by segment_snakes.py")
    p.add_argument("--out-dir", required=True, help="Directory to store fp16 .npz embeddings")
    p.add_argument("--dinov2-model", default="vit_large_patch14_reg4_dinov2.lvd142m")
    p.add_argument("--dinov2-size", type=int, default=392)
    p.add_argument("--bioclip-model", default="hf-hub:imageomics/bioclip-2")
    p.add_argument("--v3-checkpoint", default=None)
    p.add_argument("--v3-hf-repo", default="samfhy/morphmarket_model")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--skip-bioclip", action="store_true")
    p.add_argument("--skip-v3", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = pd.read_csv(args.manifest, dtype={"index": str, "listing_id": str}, low_memory=False)
    img_ids = manifest["index"].to_numpy(dtype=str)
    mask_meta = pd.read_parquet(os.path.join(args.mask_dir, "mask_metadata.parquet"))
    chunks_dir = os.path.join(args.mask_dir, "mask_chunks")

    print(f"Loading {len(img_ids):,} cached foreground masks into RAM...", flush=True)
    masks_u8 = _load_all_masks_in_ram(mask_meta, chunks_dir, img_ids)
    print(f"Masks loaded: {masks_u8.shape} ({masks_u8.nbytes / 1e6:.1f} MB)", flush=True)

    extract_cielab_color(
        img_ids, args.img_dir, masks_u8, args.out_dir,
        num_workers=args.num_workers, overwrite=args.overwrite,
    )
    extract_dinov2(
        img_ids, args.img_dir, masks_u8, args.out_dir,
        model_name=args.dinov2_model, image_size=args.dinov2_size,
        batch_size=args.batch_size, num_workers=args.num_workers, overwrite=args.overwrite,
    )
    if not args.skip_bioclip:
        extract_bioclip(
            img_ids, args.img_dir, masks_u8, args.out_dir,
            model_id=args.bioclip_model,
            batch_size=max(args.batch_size, 64), num_workers=args.num_workers, overwrite=args.overwrite,
        )
    if not args.skip_v3:
        extract_v3_reference(
            img_ids, args.img_dir, args.out_dir,
            checkpoint_path=args.v3_checkpoint, hf_repo=args.v3_hf_repo,
            batch_size=args.batch_size, num_workers=args.num_workers, overwrite=args.overwrite,
        )
    print("\nAll embedding extractions complete!", flush=True)


if __name__ == "__main__":
    main()
