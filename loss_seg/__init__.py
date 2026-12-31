"""Reusable PyTorch components for binary mask supervision."""

from .head import SegmentationHead
from .losses import SegmentationLoss

__all__ = ["SegmentationHead", "SegmentationLoss"]
