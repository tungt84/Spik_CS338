"""Bridge Spikformer spike features to the reusable loss_seg package."""

from contextlib import contextmanager, nullcontext

from loss_seg import SegmentationHead, SegmentationLoss
from loss_seg.head import FixedResize

__all__ = ["MaskHead", "capture", "training_losses", "components", "FixedResize"]


@contextmanager
def capture(model):
    """Retain a differentiable time mean of pre-pool spikes from SPS2 and SPS3."""
    layers, handles = {}, []
    try:
        for level in (2, 3):
            block = getattr(model.backbone, f"sps{level}")
            channels = block.conv.out_channels

            def hook(_module, _inputs, spikes, n=level, c=channels):
                if n in layers or spikes.ndim != 5 or spikes.shape[2] != c:
                    raise RuntimeError(f"Unexpected SPS{n} output {tuple(spikes.shape)}")
                layers[n] = spikes.float().mean(0)

            handles.append(block.lif.register_forward_hook(hook))
        yield layers
    finally:
        for handle in handles:
            handle.remove()


class MaskHead(SegmentationHead):
    """Adapt the existing SPS2/SPS3 interface and keep the original conv.* checkpoint keys."""

    def __init__(self, backbone):
        super().__init__((backbone.sps2.conv.out_channels, backbone.sps3.conv.out_channels))

    def forward(self, layers, targets=None):
        logits, losses = super().forward((layers[2], layers[3]), targets)
        # Existing Spikformer callers without targets expect a tensor.
        return logits if targets is None else (logits, losses)


def components(z, mask, valid):
    """Backward-compatible entry point for preselected ROI logits."""
    return SegmentationLoss()(z, mask, valid, return_components=True)


def training_losses(model, images, labels, head=None, target=None, weight=0.0):
    """Run one detector forward. Validation calls the detector directly."""
    active = head is not None and target is not None
    with capture(model) if active else nullcontext() as layers:
        _, losses = model(images, labels=labels)
    if losses is None:
        raise RuntimeError("YOLOX must return training losses when given labels")
    if head is None:
        return losses

    det = losses["loss"]
    seg = bce = dice = det.new_zeros(())
    num_rois = 0
    if active:
        _, aux = head(layers, targets=target)
        seg = aux["loss"]
        bce = aux["bce_loss"]
        dice = aux["dice_loss"]
        num_rois = aux["num_rois"]

    return dict(
        losses,
        loss=det + weight * seg,
        loss_yolo=det,
        loss_seg=seg,
        seg_bce=bce,
        seg_dice=dice,
        seg_rois=num_rois,
    )
