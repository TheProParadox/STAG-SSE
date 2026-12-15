"""Fine-tuning losses: focal classification and boundary regression (MSE + soft IoU)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(prob, label, pos_weight: float, alpha: float = 0.3, gamma: float = 2.5):
    """Focal BCE; positives weighted by ``alpha * pos_weight``, negatives by ``1 - alpha``."""
    prob = prob.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(prob, label, reduction="none")
    pt = torch.where(label == 1, prob, 1 - prob)
    weight = torch.where(label == 1, alpha * pos_weight, 1 - alpha)
    return ((1 - pt) ** gamma * weight * bce).mean()


def soft_iou(pred, target):
    """Differentiable IoU of 1-D intervals [start, end] in [0, 1]; returns (B,)."""
    inter = (torch.minimum(pred[:, 1], target[:, 1]) - torch.maximum(pred[:, 0], target[:, 0])).clamp(min=0)
    union = (pred[:, 1] - pred[:, 0]).clamp(min=0) + (target[:, 1] - target[:, 0]).clamp(min=0) - inter
    return inter / (union + 1e-6)


def boundary_loss(pred, target, pos_mask, iou_weight: float = 1.0):
    """MSE + iou_weight * (1 - soft IoU), on positive windows only."""
    if pos_mask.sum() == 0:
        return pred.new_zeros(())
    p, t = pred[pos_mask].float(), target[pos_mask].float()
    return F.mse_loss(p, t) + iou_weight * (1.0 - soft_iou(p, t).mean())
