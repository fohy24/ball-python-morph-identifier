"""v4 Same-Clutch Differential Morph Screening Model.

Wraps the trained `v3` ConvNeXt-Large MorphClassifier with a zero-initialized
Residual Cross-Sibling Transformer (`ClutchContextHead`):

    x_snake -> v3 ConvNeXt-Large Backbone -> feat (1536-d)
                                              ├─> v3 Linear Head -> z_base (37-d)
                                              └─> ClutchContextHead(feat, z_base, clutch_mask)
                                                    -> delta_z (37-d, zero-init)
    z_final = z_base + delta_z

Key properties:
  - Starts at exact v3 accuracy on step 0 (zero cold-start regression on rare morphs).
  - Compares each sibling against its own clutch's mean visual embedding & base logits
    via 2-layer Pre-Norm Transformer self-attention across clutchmates, cancelling out
    shared lighting, hatch age, and base morph background.
  - Supports multi-photo pooling per listing before cross-sibling attention, and reduces
    gracefully to single-snake inference (N=1) when no siblings are provided.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.model import MorphClassifier, _assign_backbone_stage_id, load_model_from_checkpoint, strip_compile_prefix

VIEW_TO_ID: dict[str, int] = {
    "keep_dorsal": 0,
    "keep_belly": 1,
    "keep_head": 2,
}


class MultiViewPooler(nn.Module):
    """Per-morph view-aware attention pooler across dorsal/belly/head photos of the same snake.

    Zero-initialized at step 0 so multi-view reduces to exact mean pooling and single-view
    dorsal-only input reduces to exact identity with Stage A.
    """

    def __init__(self, in_features: int, num_labels: int, num_views: int = 3, d_view: int = 128):
        super().__init__()
        self.in_features = in_features
        self.num_labels = num_labels
        self.num_views = num_views
        self.d_view = d_view

        self.view_embed = nn.Embedding(num_views, d_view)
        self.view_feat_proj = nn.Linear(d_view, in_features)
        self.attn_scorer = nn.Sequential(
            nn.LayerNorm(in_features + d_view),
            nn.Linear(in_features + d_view, d_view),
            nn.Tanh(),
            nn.Linear(d_view, num_labels + 1),  # K per-morph logit weights + 1 feature weight
        )
        nn.init.zeros_(self.view_embed.weight)
        nn.init.zeros_(self.view_feat_proj.weight)
        nn.init.zeros_(self.view_feat_proj.bias)
        nn.init.zeros_(self.attn_scorer[-1].weight)
        nn.init.zeros_(self.attn_scorer[-1].bias)

    def pool_packed(
        self,
        feat_flat: torch.Tensor,    # (N_imgs, C)
        z_flat: torch.Tensor,       # (N_imgs, K)
        view_ids: torch.Tensor,     # (N_imgs,) long in [0, num_views)
        clutch_index: torch.Tensor, # (N_imgs,) long in [0, B_c)
        slot_index: torch.Tensor,   # (N_imgs,) long in [0, S_max)
        batch_clutches: int,
        max_sibs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = feat_flat.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            feat_f = feat_flat.float()
            z_f = z_flat.float()
            v_emb = self.view_embed(view_ids.to(device=device, dtype=torch.long).clamp(0, self.num_views - 1)).float()
            feat_v = (feat_f + self.view_feat_proj(v_emb)).float()

            scores = self.attn_scorer(torch.cat([feat_f, v_emb], dim=-1)).float()  # (N_imgs, K+1)
            sib_key = clutch_index * max_sibs + slot_index
            num_slots = batch_clutches * max_sibs

            # Numerically stable segment-softmax across all views of each sibling slot
            s_max = torch.full((num_slots, self.num_labels + 1), -1e9, dtype=torch.float32, device=device)
            s_max.scatter_reduce_(0, sib_key.unsqueeze(-1).expand_as(scores), scores.detach(), reduce="amax", include_self=True)
            w_unnorm = torch.exp((scores - s_max[sib_key]).clamp(max=20.0))
            w_sum = torch.zeros((num_slots, self.num_labels + 1), dtype=torch.float32, device=device)
            w_sum.index_add_(0, sib_key, w_unnorm)
            w = w_unnorm / w_sum[sib_key].clamp(min=1e-8)

            w_z = w[:, : self.num_labels]
            w_f = w[:, self.num_labels :]

            feats_out = torch.zeros((num_slots, self.in_features), dtype=torch.float32, device=device)
            feats_out.index_add_(0, sib_key, feat_v * w_f)
            z_out = torch.zeros((num_slots, self.num_labels), dtype=torch.float32, device=device)
            z_out.index_add_(0, sib_key, z_f * w_z)
            mask_out = torch.zeros((num_slots,), dtype=torch.bool, device=device)
            mask_out[sib_key] = True

        return (
            feats_out.view(batch_clutches, max_sibs, self.in_features),
            z_out.view(batch_clutches, max_sibs, self.num_labels),
            mask_out.view(batch_clutches, max_sibs),
        )

    def pool_listing_views(
        self,
        feats: torch.Tensor,    # (V, C)
        z_base: torch.Tensor,   # (V, K)
        view_ids: torch.Tensor, # (V,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v = feats.size(0)
        zeros = torch.zeros((v,), dtype=torch.long, device=feats.device)
        f_out, z_out, _ = self.pool_packed(feats, z_base, view_ids, zeros, zeros, 1, 1)
        return f_out[0, 0], z_out[0, 0]


class ClutchContextHead(nn.Module):
    """Residual cross-sibling attention module operating in fp32 for numeric stability."""

    def __init__(
        self,
        in_features: int,
        num_labels: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_labels = num_labels
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

        self.feat_proj = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        # Concatenate [h_i, h_i - mean_h, z_base_i, z_base_i - mean_z]
        self.fuse = nn.Sequential(
            nn.Linear(2 * d_model + 2 * num_labels, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_drop = nn.Dropout(dropout)

        # Zero-initialized residual projection so step-0 output == exact v3 z_base
        self.delta_proj = nn.Linear(d_model, num_labels)
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

    def forward(
        self,
        feats: torch.Tensor,
        z_base: torch.Tensor,
        clutch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feats: (B, S, C) float tensor of per-sibling embeddings
            z_base: (B, S, K) float tensor of per-sibling base logits
            clutch_mask: (B, S) bool tensor (True = valid sibling, False = pad)
        Returns:
            delta_z: (B, S, K) fp32 clutch-aware residual logits
            h_ctx:   (B, S, D) fp32 clutch-contextualized sibling embeddings
        """
        feats = feats.float()
        z_base = z_base.float()
        mask_f = clutch_mask.unsqueeze(-1).float()  # (B, S, 1)
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        h = self.feat_proj(feats) * mask_f  # (B, S, D)
        h_mean = h.sum(dim=1, keepdim=True) / denom
        h_rel = (h - h_mean) * mask_f

        z_masked = z_base * mask_f
        z_mean = z_masked.sum(dim=1, keepdim=True) / denom
        z_rel = (z_masked - z_mean) * mask_f

        tok = self.fuse(torch.cat([h, h_rel, z_masked, z_rel], dim=-1))
        # Ensure padding tokens are zeroed before attention; mask pads via src_key_padding_mask
        tok = tok * mask_f
        key_pad_mask = ~clutch_mask  # True = ignore
        h_ctx = self.encoder(tok, src_key_padding_mask=key_pad_mask)
        h_ctx = self.out_norm(h_ctx) * mask_f
        delta_z = self.delta_proj(self.out_drop(h_ctx)) * mask_f
        return delta_z, h_ctx


class ClutchDifferentialNet(nn.Module):
    """End-to-end v4 model: v3 MorphClassifier + Residual Cross-Sibling Transformer."""

    def __init__(
        self,
        base_model: MorphClassifier,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_view_embed: bool = False,
        d_view: int = 128,
    ):
        super().__init__()
        self.base_model = base_model
        self.in_features = int(base_model.backbone.num_features)
        self.num_labels = int(base_model.num_labels)
        self.use_view_embed = bool(use_view_embed)
        self.d_view = int(d_view)
        self.view_pooler = (
            MultiViewPooler(self.in_features, self.num_labels, num_views=len(VIEW_TO_ID), d_view=d_view)
            if self.use_view_embed
            else None
        )
        self.clutch_head = ClutchContextHead(
            in_features=self.in_features,
            num_labels=self.num_labels,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        self._backbone_frozen = False

    def set_backbone_trainable(
        self,
        trainable: bool,
        base_head_trainable: bool = True,
        freeze_early_stages: int = 0,
    ) -> None:
        self._backbone_frozen = not trainable
        for name, p in self.base_model.backbone.named_parameters():
            if not trainable:
                p.requires_grad = False
            elif freeze_early_stages > 0:
                stage_id, _ = _assign_backbone_stage_id(name)
                p.requires_grad = stage_id > freeze_early_stages
            else:
                p.requires_grad = True
        for p in self.base_model.head.parameters():
            p.requires_grad = base_head_trainable
        if not trainable:
            self.base_model.backbone.eval()

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        self.base_model.set_grad_checkpointing(enable)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._backbone_frozen:
            self.base_model.backbone.eval()
        return self

    def encode_images(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a flat batch of images (N, 3, H, W) -> (feat [N, C], z_base [N, K])."""
        if self._backbone_frozen:
            with torch.no_grad():
                feat = self.base_model.backbone(x)
        else:
            feat = self.base_model.backbone(x)
        z_base = self.base_model.head(feat)
        return feat, z_base

    def forward_clutch_features(
        self,
        feats: torch.Tensor,
        z_base: torch.Tensor,
        clutch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run clutch context head on padded sibling features -> (z_final, z_base_f32, delta_z)."""
        delta_z, _ = self.clutch_head(feats, z_base, clutch_mask)
        z_base_f32 = z_base.float()
        z_final = z_base_f32 + delta_z
        return z_final, z_base_f32, delta_z

    def forward(
        self,
        flat_images: torch.Tensor,
        clutch_index: torch.Tensor,
        slot_index: torch.Tensor,
        batch_clutches: int,
        max_sibs: int,
        view_ids: torch.Tensor | None = None,
        return_flat: bool = False,
    ):
        """Forward a packed batch of variable-size clutches without computing padded images!

        Supports both single-view-per-sibling (v4.0) and multiple-views-per-sibling (v4.1,
        multiple entries sharing the same `(clutch_index, slot_index)` pooled via `MultiViewPooler`).
        """
        feat_flat, z_flat = self.encode_images(flat_images)
        device = feat_flat.device
        if self.view_pooler is not None:
            if view_ids is None:
                view_ids = torch.zeros((feat_flat.size(0),), dtype=torch.long, device=device)
            feats, z_base, clutch_mask = self.view_pooler.pool_packed(
                feat_flat, z_flat, view_ids, clutch_index, slot_index, batch_clutches, max_sibs
            )
        else:
            feats = torch.zeros((batch_clutches, max_sibs, self.in_features), dtype=torch.float32, device=device)
            z_base = torch.zeros((batch_clutches, max_sibs, self.num_labels), dtype=torch.float32, device=device)
            clutch_mask = torch.zeros((batch_clutches, max_sibs), dtype=torch.bool, device=device)
            feats[clutch_index, slot_index] = feat_flat.float()
            z_base[clutch_index, slot_index] = z_flat.float()
            clutch_mask[clutch_index, slot_index] = True

        z_final, z_base, delta_z = self.forward_clutch_features(feats, z_base, clutch_mask)
        if return_flat:
            return z_final, z_base, delta_z, clutch_mask, feat_flat, z_flat
        return z_final, z_base, delta_z, clutch_mask


def build_v4_from_v3_checkpoint(
    v3_ckpt_path: str,
    device: torch.device | str = "cpu",
    d_model: int = 512,
    num_heads: int = 8,
    num_layers: int = 2,
    dropout: float = 0.2,
    use_view_embed: bool = False,
    d_view: int = 128,
) -> tuple[ClutchDifferentialNet, dict[str, Any]]:
    base_model, meta = load_model_from_checkpoint(v3_ckpt_path, device=device, weights="auto")
    if not isinstance(base_model, MorphClassifier):
        raise TypeError(f"Expected MorphClassifier from base checkpoint, got {type(base_model)}")
    model = ClutchDifferentialNet(
        base_model=base_model,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        use_view_embed=use_view_embed,
        d_view=d_view,
    ).to(device)
    meta = dict(meta)
    meta.update({
        "format_version": 4,
        "model_version": "4.1" if use_view_embed else "4.0",
        "use_view_embed": bool(use_view_embed),
        "d_view": int(d_view),
        "d_model": d_model,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dropout": dropout,
        "v3_init_ckpt": str(v3_ckpt_path),
    })
    return model, meta


def load_v4_checkpoint(
    ckpt_path: str,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> tuple[ClutchDifferentialNet, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    labels = list(ckpt["labels"])
    base_model = MorphClassifier(
        model_name=ckpt["model_name"],
        num_labels=len(labels),
        head_type=ckpt.get("head_type", "linear"),
        pretrained=False,
        drop_path_rate=0.0,
    )
    model = ClutchDifferentialNet(
        base_model=base_model,
        d_model=int(ckpt.get("d_model", 512)),
        num_heads=int(ckpt.get("num_heads", 8)),
        num_layers=int(ckpt.get("num_layers", 2)),
        dropout=float(ckpt.get("dropout", 0.2)),
        use_view_embed=bool(ckpt.get("use_view_embed", False)),
        d_view=int(ckpt.get("d_view", 128)),
    )
    state_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ckpt) else "model_state_dict"
    model.load_state_dict(strip_compile_prefix(ckpt[state_key]))
    model = model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("model_state_dict", "ema_state_dict", "optimizer_state_dict")}
    return model, meta
