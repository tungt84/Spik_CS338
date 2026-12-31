"""Binary segmentation loss for independent soft masks, including overlapping ROIs."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SegmentationLoss(nn.Module):
    """Average BCE plus weighted soft Dice, with one vote per ROI.

    Logits are [B, 1, H, W]. Targets and optional validity masks are [R, 1, H, W].
    Use image_ids[r] to select a logit map for ROI r. Without image_ids the
    inputs must already be aligned. The default reduction returns a scalar.
    """

    def __init__(self, dice_weight=1.0, reduction="mean", eps=1e-6):
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError("reduction must be 'none', 'mean' or 'sum'")
        if not math.isfinite(dice_weight) or dice_weight < 0:
            raise ValueError("dice_weight must be finite and non-negative")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.dice_weight = dice_weight
        self.reduction = reduction
        self.eps = eps

    def _reduce(self, values, num_rois):
        if self.reduction == "none":
            return values
        if self.reduction == "sum":
            return values.sum()
        return values.sum() / num_rois.clamp_min(1)

    def forward(self, logits, mask, valid=None, *, image_ids=None, return_components=False):
        """Optionally return (total, BCE, unweighted Dice loss) with the same reduction."""
        if logits.ndim != 4 or logits.shape[1] != 1 or not logits.is_floating_point():
            raise ValueError("Expected floating point logits [B, 1, H, W]")
        if image_ids is not None:
            if image_ids.ndim != 1 or image_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("image_ids must be a 1D integer tensor")
            logits = logits.index_select(0, image_ids)
        if mask.shape != logits.shape or (valid is not None and valid.shape != logits.shape):
            raise ValueError("Expected identical [R, 1, H, W] tensors after ROI selection")

        # Accumulating 256 x 256 pixels can overflow float16 under AMP.
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        mask = mask.to(dtype=logits.dtype)
        if valid is None:
            valid = torch.ones_like(mask)
        else:
            valid = valid.to(dtype=logits.dtype)
            # Exclude padding before BCE and sigmoid, since NaN * 0 is still NaN.
            ignored = valid == 0
            logits = logits.masked_fill(ignored, 0)
            mask = mask.masked_fill(ignored, 0)

        count = valid.flatten(1).sum(1)
        num_rois = (count > 0).sum()
        pixel_bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
        bce = (pixel_bce * valid).flatten(1).sum(1) / count.clamp_min(1)
        prob = logits.sigmoid()
        intersection = (2 * prob * mask * valid).sum((1, 2, 3))
        union = ((prob + mask) * valid).sum((1, 2, 3))
        dice = 1 - (intersection + self.eps) / (union + self.eps)
        loss = self._reduce(bce + self.dice_weight * dice, num_rois)
        if return_components:
            return loss, self._reduce(bce, num_rois), self._reduce(dice, num_rois)
        return loss
