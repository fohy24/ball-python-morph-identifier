"""Loss functions for multi-label morph classification (always computed in fp32)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    """Ridnik et al. 2021 Asymmetric Loss for multi-label classification.

    Always upcasts logits/targets to float32 to prevent bfloat16 quantization
    error in sigmoid/log/pow under autocast. Optional `pos_label_smoothing`
    softens positive targets (1 -> 1 - eps) to reduce memorization of noisy
    false-positive labels (e.g. parent-trait leakage) without injecting noise
    into the ~35 negative classes per image.
    """

    def __init__(
        self,
        gamma_neg: float = 2.0,
        gamma_pos: float = 0.0,
        clip: float = 0.02,
        eps: float = 1e-8,
        pos_label_smoothing: float = 0.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.pos_label_smoothing = pos_label_smoothing
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        if self.pos_label_smoothing > 0.0 and self.training:
            targets = targets * (1.0 - self.pos_label_smoothing)

        x_sigmoid = torch.sigmoid(logits)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid
        if self.clip is not None and self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma).detach()
            loss = loss * one_sided_w

        if self.alpha is not None:
            loss = self.alpha.to(logits.device, dtype=torch.float32) * loss

        loss = -loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class BCEWithLabelSmoothing(nn.Module):
    """Multi-label BCEWithLogitsLoss in fp32 with one-sided positive smoothing."""

    def __init__(self, pos_label_smoothing: float = 0.02, reduction: str = "mean"):
        super().__init__()
        self.pos_label_smoothing = pos_label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        if self.pos_label_smoothing > 0.0 and self.training:
            targets = targets * (1.0 - self.pos_label_smoothing)
        return F.binary_cross_entropy_with_logits(logits, targets, reduction=self.reduction)


def build_loss(
    loss_name: str = "asl",
    gamma_neg: float = 2.0,
    gamma_pos: float = 0.0,
    clip: float = 0.02,
    pos_label_smoothing: float = 0.02,
) -> nn.Module:
    name = loss_name.lower()
    if name == "asl":
        return AsymmetricLoss(
            gamma_neg=gamma_neg,
            gamma_pos=gamma_pos,
            clip=clip,
            pos_label_smoothing=pos_label_smoothing,
        )
    if name == "bce":
        return BCEWithLabelSmoothing(pos_label_smoothing=pos_label_smoothing)
    raise ValueError(f"Unknown loss '{loss_name}'. Expected 'asl' or 'bce'.")
