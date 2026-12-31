"""Two-scale segmentation head. All inputs are ordinary PyTorch tensors."""

import torch
from torch import nn
from torch.nn import functional as F

from .losses import SegmentationLoss


class FixedResize(torch.autograd.Function):
    """2× bilinear interpolation with the experiment's fixed backward stencil."""

    @staticmethod
    def forward(ctx, x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    @staticmethod
    def backward(ctx, grad):
        vec = grad.new_tensor([0.25, 0.75, 0.75, 0.25])
        kernel = torch.outer(vec, vec)[None, None]
        n, c, h, w = grad.shape
        flat = F.pad(grad.reshape(n * c, 1, h, w), (1, 1, 1, 1), mode="replicate")
        return F.conv2d(flat, kernel, stride=2).reshape(n, c, h // 2, w // 2)


class SegmentationHead(nn.Module):
    """Fuse fine and coarse features into one foreground map per image.

    The fine map has twice the spatial resolution of the coarse map. The
    output has twice the resolution of the fine map. Inputs are ordered
    from fine to coarse. Channel counts are supplied by the caller.
    """

    def __init__(self, in_channels, dice_weight=1.0):
        super().__init__()
        fine, coarse = in_channels
        if fine <= 0 or coarse <= 0:
            raise ValueError("Both feature maps must have at least one channel")
        self.in_channels = (fine, coarse)
        self.conv = nn.Sequential(
            nn.Conv2d(fine + coarse, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )
        self.criterion = SegmentationLoss(dice_weight=dice_weight)

    def forward(self, features, targets=None):
        """Return (raw logits, loss dictionary or None), as in YOLOXHead."""
        fine, coarse = features
        if fine.ndim != 4 or coarse.ndim != 4 or fine.shape[0] != coarse.shape[0]:
            raise ValueError("Expected two [B, C, H, W] feature maps with the same batch size")
        if (fine.shape[1], coarse.shape[1]) != self.in_channels:
            raise ValueError(f"Expected feature channels {self.in_channels}")
        if fine.shape[2:] != tuple(n * 2 for n in coarse.shape[2:]):
            raise ValueError("Expected the fine map to have twice the coarse map resolution")
        fused = torch.cat([fine, FixedResize.apply(coarse)], dim=1)
        logits = FixedResize.apply(self.conv(fused))
        losses = None if targets is None else self.get_losses(logits, targets)
        return logits, losses

    def get_losses(self, logits, targets):
        """Targets are (image_ids, soft_mask, valid). Image IDs may repeat."""
        image_ids, mask, valid = targets
        loss, bce, dice = self.criterion(
            logits, mask, valid, image_ids=image_ids, return_components=True
        )
        return {"loss": loss, "bce_loss": bce, "dice_loss": dice, "num_rois": len(mask)}
