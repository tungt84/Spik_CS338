# Binary segmentation supervision

Copy `loss_seg/` into any PyTorch project to use both modules. The only runtime
dependency is PyTorch. If the model already produces logits, you can also copy
[`losses.py`](losses.py) alone and import `SegmentationLoss` from that file.

## Existing logits

```python
import torch
from loss_seg import SegmentationLoss

logits = torch.randn(2, 1, 32, 32, requires_grad=True)
mask = torch.rand_like(logits)
criterion = SegmentationLoss(dice_weight=1.0)
loss = criterion(logits, mask)
loss.backward()
```

The loss uses raw logits. Each ROI contributes its mean binary cross-entropy
plus `dice_weight` times its soft Dice loss. Each mask value is in [0, 1].
The optional `valid` tensor has the same shape as the mask. Use ones inside
the ROI and zeros elsewhere. Omitting it includes every pixel.

Set `reduction` to `"mean"` (default), `"sum"` or `"none"` to return the mean,
sum or a vector with one value per ROI. The mean counts only ROIs with valid
pixels. An entirely ignored ROI contributes zero in the vector. When no valid
pixels remain, mean and sum return a differentiable zero. Pass
`return_components=True` for a tuple of total loss, BCE and unweighted Dice loss.

## Two feature maps and multiple ROIs

```python
import torch
from loss_seg import SegmentationHead

head = SegmentationHead(in_channels=(16, 32))
fine = torch.randn(2, 16, 16, 16, requires_grad=True)
coarse = torch.randn(2, 32, 8, 8, requires_grad=True)
image_ids = torch.tensor([0, 0, 1])
mask = torch.rand(3, 1, 32, 32)
valid = torch.ones_like(mask)
valid[0, :, :, 20:] = 0
valid[1, :, :, :12] = 0
logits, losses = head((fine, coarse), (image_ids, mask, valid))
losses["loss"].backward()
```

The fine map has twice the height and width of the coarse map. The output
logits have twice the height and width of the fine map, with one channel per
image. Here the first two ROIs overlap on image 0. Their targets remain
separate and their gradients accumulate on the same logit map.

The loss dictionary contains `loss`, `bce_loss`, `dice_loss` and `num_rois`.
Calling `head((fine, coarse))` returns `(logits, None)`. To reuse predictions,
call `head.get_losses(logits, (image_ids, mask, valid))` or
`criterion(logits, mask, valid, image_ids=image_ids)`. Use integer image
indices and keep inputs and modules on the same device.

## Spikformer integration

The repo's `spikformer/lseg.py` collects the temporal mean at SPS2 and SPS3.
Its `MaskHead` adapter uses the channel counts from the backbone. It preserves
the old `conv.*` weights and the existing `components(z, mask, valid)` call.
The trainer applies `lambda_seg` once when adding the auxiliary loss to YOLOX.
This multiplier is separate from `dice_weight`. The detector skips this head
during validation and inference.

Run `python -m unittest discover -s experiments/tests -p test_loss_seg.py -v`
from the repository root for the standalone tests.
