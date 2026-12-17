"""Multi-task within-clutch differential losses for v4 (always computed in fp32).

Combines four complementary objectives aligned directly with breeder clutch screening:
  1. `L_asl`  : Multi-label Asymmetric Loss on `z_final` and `z_base` across all 37 morphs.
  2. `L_pair` : Within-clutch pairwise ranking margin loss over all segregating sibling pairs
                (i has morph m, j lacks morph m), up-weighted for isolated `+1 visual gene`
                pairs, `3+` gene multi-morph combos, and subtle Red/Orange morphs.
  3. `L_null` : Null-clutch zero-spread calibration loss penalizing logit spread across
                siblings on morphs that are constant (all 0 or all 1) within a clutch.
  4. `L_reg`  : Light L2 regularization on `delta_z` so the clutch residual stays calibrated.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import AsymmetricLoss

# Morphs scoring <85% within-clutch AUROC in Step 1 real-clutch baseline + subtle Top-60 additions
SUBTLE_BOOST_MORPHS = frozenset({
    "Vanilla", "Gravel", "Chocolate", "Orange Dream", "Red Stripe",
    "Yellow Belly", "Fire", "Enchi", "Asphalt", "Hurricane", "Mahogany",
    "Specter", "Blade", "Special", "Russo", "Het Red Axanthic", "Cypress",
    "Calico", "Sugar",
})


class ClutchDifferentialLoss(nn.Module):
    def __init__(
        self,
        labels: list[str],
        w_asl_final: float = 1.0,
        w_asl_base: float = 0.5,
        w_pair_final: float = 1.0,
        w_pair_base: float = 0.35,
        w_null: float = 0.45,
        w_delta_reg: float = 0.005,
        pair_margin: float = 2.5,
        pair_loss_cap: float = 4.0,
        delta1_boost: float = 2.0,
        high_k_boost: float = 1.4,
        subtle_morph_boost: float = 1.25,
        rgi_boost: float = 1.8,
        null_deadband: float = 0.40,
        gamma_neg: float = 2.0,
        clip: float = 0.02,
        pos_label_smoothing: float = 0.02,
    ):
        super().__init__()
        self.labels = list(labels)
        self.num_labels = len(labels)
        self.w_asl_final = w_asl_final
        self.w_asl_base = w_asl_base
        self.w_pair_final = w_pair_final
        self.w_pair_base = w_pair_base
        self.w_null = w_null
        self.w_delta_reg = w_delta_reg
        self.pair_margin = pair_margin
        self.pair_loss_cap = float(pair_loss_cap)
        self.delta1_boost = delta1_boost
        self.high_k_boost = high_k_boost
        self.rgi_boost = float(rgi_boost)
        self.null_deadband = null_deadband

        self.asl = AsymmetricLoss(
            gamma_neg=gamma_neg,
            gamma_pos=0.0,
            clip=clip,
            pos_label_smoothing=pos_label_smoothing,
            reduction="none",
        )

        # Mask out 'Normal' from pairwise ranking & null spread (Normal is absence of morphs)
        non_normal = torch.tensor([0.0 if m == "Normal" else 1.0 for m in labels], dtype=torch.float32)
        morph_w = torch.tensor(
            [0.0 if m == "Normal" else (subtle_morph_boost if m in SUBTLE_BOOST_MORPHS else 1.0) for m in labels],
            dtype=torch.float32,
        )
        self.register_buffer("non_normal_mask", non_normal)
        self.register_buffer("morph_weights", morph_w)

    def _pairwise_ranking_loss(
        self,
        logits: torch.Tensor,               # (B, S, K)
        targets: torch.Tensor,              # (B, S, K)
        clutch_mask: torch.Tensor,          # (B, S)
        n_genes: torch.Tensor,              # (B, S)
        delta1: torch.Tensor,               # (B, S, S, K)
        rgi_mask: torch.Tensor | None = None,  # (B, S)
    ) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        # Valid sibling pair mask (B, S, S, 1)
        valid_pair = (clutch_mask.unsqueeze(2) & clutch_mask.unsqueeze(1)).unsqueeze(-1)
        # Positive-over-negative mask: i has morph k, j lacks morph k -> (B, S, S, K)
        pos_i = targets.unsqueeze(2) > 0.5
        neg_j = targets.unsqueeze(1) < 0.5
        active = valid_pair & pos_i & neg_j & (self.non_normal_mask.view(1, 1, 1, -1) > 0.5)

        if not active.any():
            return logits.new_zeros(())

        # Pairwise weights
        w = torch.ones_like(logits.unsqueeze(2).expand(-1, -1, logits.size(1), -1))
        w = w * self.morph_weights.view(1, 1, 1, -1)
        if self.delta1_boost != 1.0:
            w = torch.where(delta1, w * self.delta1_boost, w)
        if self.high_k_boost != 1.0:
            # High-complexity pair when base sibling >= 3 genes or carrier >= 4 genes
            hi_k = ((n_genes.unsqueeze(1) >= 3) | (n_genes.unsqueeze(2) >= 4)).unsqueeze(-1)
            w = torch.where(hi_k, w * self.high_k_boost, w)
        if rgi_mask is not None and self.rgi_boost != 1.0:
            rgi_either = (rgi_mask.unsqueeze(2) | rgi_mask.unsqueeze(1)).unsqueeze(-1)
            w = torch.where(rgi_either, w * self.rgi_boost, w)

        diff = logits.unsqueeze(2) - logits.unsqueeze(1)  # z_i - z_j: (B, S, S, K)
        raw_pair = F.softplus(self.pair_margin - diff)
        if self.pair_loss_cap > 0.0:
            # Noise-robust smooth cap (tanh) prevents extreme breeder mislabels from dominating gradients,
            # while keeping full uncapped margin when BOTH siblings are RGI lab-confirmed.
            capped = self.pair_loss_cap * torch.tanh(raw_pair / self.pair_loss_cap)
            if rgi_mask is not None:
                rgi_both = (rgi_mask.unsqueeze(2) & rgi_mask.unsqueeze(1)).unsqueeze(-1)
                pair_loss = torch.where(rgi_both, raw_pair, capped)
            else:
                pair_loss = capped
        else:
            pair_loss = raw_pair
        w_active = torch.where(active, w, torch.zeros_like(w))
        return (pair_loss * w_active).sum() / w_active.sum().clamp(min=1e-6)

    def _null_spread_loss(
        self,
        logits: torch.Tensor,      # (B, S, K)
        targets: torch.Tensor,     # (B, S, K)
        clutch_mask: torch.Tensor, # (B, S)
    ) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        mask_f = clutch_mask.unsqueeze(-1).float()  # (B, S, 1)
        n_valid = mask_f.sum(dim=1, keepdim=True)   # (B, 1, 1)
        has_multi = n_valid >= 2.0                  # (B, 1, 1)

        # Morph k is constant within clutch b if sum(y) == 0 or sum(y) == n_valid
        y_sum = (targets * mask_f).sum(dim=1, keepdim=True)  # (B, 1, K)
        is_const = ((y_sum < 0.5) | (y_sum > n_valid - 0.5)) & has_multi & (self.non_normal_mask.view(1, 1, -1) > 0.5)

        if not is_const.any():
            return logits.new_zeros(())

        z_mean = (logits * mask_f).sum(dim=1, keepdim=True) / n_valid.clamp(min=1.0)
        dev = (logits - z_mean).abs()
        excess = F.relu(dev - self.null_deadband).pow(2)

        active = is_const & clutch_mask.unsqueeze(-1)  # (B, S, K)
        active_f = active.float()
        return (excess * active_f).sum() / active_f.sum().clamp(min=1e-6)

    def forward(
        self,
        z_final: torch.Tensor,
        z_base: torch.Tensor,
        delta_z: torch.Tensor,
        targets: torch.Tensor,
        clutch_mask: torch.Tensor,
        n_genes: torch.Tensor,
        delta1: torch.Tensor,
        rgi_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Flatten valid siblings for multi-label ASL (optionally up-weighting RGI-confirmed snakes)
        valid = clutch_mask
        zf_flat = z_final[valid]
        zb_flat = z_base[valid]
        y_flat = targets[valid]

        asl_f_per = self.asl(zf_flat, y_flat).mean(dim=-1)
        asl_b_per = self.asl(zb_flat, y_flat).mean(dim=-1)
        if rgi_mask is not None and self.rgi_boost != 1.0:
            w_sib = torch.where(rgi_mask[valid], self.rgi_boost, 1.0).float()
            denom = w_sib.sum().clamp(min=1e-6)
            l_asl_f = (asl_f_per * w_sib).sum() / denom
            l_asl_b = (asl_b_per * w_sib).sum() / denom
        else:
            l_asl_f = asl_f_per.mean()
            l_asl_b = asl_b_per.mean()

        l_pair_f = self._pairwise_ranking_loss(z_final, targets, clutch_mask, n_genes, delta1, rgi_mask=rgi_mask)
        l_pair_b = self._pairwise_ranking_loss(z_base, targets, clutch_mask, n_genes, delta1, rgi_mask=rgi_mask)
        l_null = self._null_spread_loss(z_final, targets, clutch_mask)
        l_reg = delta_z[valid].float().pow(2).mean()

        total = (
            self.w_asl_final * l_asl_f
            + self.w_asl_base * l_asl_b
            + self.w_pair_final * l_pair_f
            + self.w_pair_base * l_pair_b
            + self.w_null * l_null
            + self.w_delta_reg * l_reg
        )
        parts = {
            "total": float(total.detach().item()),
            "asl_f": float(l_asl_f.detach().item()),
            "asl_b": float(l_asl_b.detach().item()),
            "pair_f": float(l_pair_f.detach().item()),
            "pair_b": float(l_pair_b.detach().item()),
            "null": float(l_null.detach().item()),
            "reg": float(l_reg.detach().item()),
        }
        return total, parts


def masked_to_raw_distill_loss(
    feat_raw: torch.Tensor,
    z_raw: torch.Tensor,
    feat_msk_teacher: torch.Tensor,
    z_msk_teacher: torch.Tensor,
    logit_weight: float = 0.25,
) -> torch.Tensor:
    """Self-distillation pushing unmasked raw features & logits toward BiRefNet-masked teacher (detached).

    Lets unmasked production inference (e.g. HF Space uploads without BiRefNet at runtime) capture
    the foreground-focus gains of masked evaluation at zero serving cost.
    """
    if feat_raw.numel() == 0:
        return feat_raw.new_zeros((), dtype=torch.float32)
    l_feat = (1.0 - F.cosine_similarity(feat_raw.float(), feat_msk_teacher.detach().float(), dim=-1)).mean()
    l_logit = F.smooth_l1_loss(z_raw.float(), z_msk_teacher.detach().float(), beta=1.0)
    return l_feat + logit_weight * l_logit


class L2SPAnchor:
    """True L2-SP regularization (Li et al. 2018): 0.5 * weight * sum((w - w0)^2).

    Fixes the v4.0 scaling bug where dividing by total parameter count (~2e8) drove the
    penalty to ~1e-9 (effectively disabling anchoring). Stores reference weights in fp32
    by default to eliminate fp16 quantization floor and keeps them on-device (no PCIe copy).
    """

    def __init__(self, backbone: nn.Module, weight: float = 0.05, fp32_ref: bool = True, only_trainable: bool = True):
        self.weight = float(weight)
        self.ref_params: dict[str, torch.Tensor] = {}
        self.num_anchored = 0
        if self.weight > 0.0:
            ref_dtype = torch.float32 if fp32_ref else torch.float16
            for name, p in backbone.named_parameters():
                if p.ndim > 1 and (not only_trainable or p.requires_grad):
                    self.ref_params[name] = p.detach().to(device=p.device, dtype=ref_dtype).clone()
                    self.num_anchored += p.numel()

    def penalty(self, backbone: nn.Module) -> torch.Tensor:
        if self.weight <= 0.0 or not self.ref_params:
            p0 = next(backbone.parameters())
            return p0.new_zeros((), dtype=torch.float32)
        acc = None
        for name, p in backbone.named_parameters():
            ref = self.ref_params.get(name)
            if ref is not None and p.requires_grad:
                diff = (p.float() - ref.to(device=p.device, dtype=torch.float32)).pow(2).sum()
                acc = diff if acc is None else acc + diff
        if acc is None:
            p0 = next(backbone.parameters())
            return p0.new_zeros((), dtype=torch.float32)
        return 0.5 * self.weight * acc
