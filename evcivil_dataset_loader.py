import torch
from torch.nn import functional as F

from evcivil_dataset import (
    EVCivilCumulativeDetectionDataset,
    EVCivilCumulativeDetectionDatasetV2,
    EVCivilDetectionDataset,
    EVCivilRawEventDetectionDataset,
)

__all__ = [
    "EVCivilCumulativeDetectionDataset",
    "EVCivilCumulativeDetectionDatasetV2",
    "EVCivilDetectionDataset",
    "EVCivilRawEventDetectionDataset",
    "detection_collate_yolox_fn",
    "segmentation_batch",
    "xyxy_to_cxcywh",
]


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: [N, 4] in xyxy pixel format.
    return: [N, 4] in cxcywh pixel format.
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))

    out = boxes.clone()
    out[:, 2] = boxes[:, 2] - boxes[:, 0]  # w
    out[:, 3] = boxes[:, 3] - boxes[:, 1]  # h
    out[:, 0] = boxes[:, 0] + out[:, 2] * 0.5  # cx
    out[:, 1] = boxes[:, 1] + out[:, 3] * 0.5  # cy
    return out


def detection_collate_yolox_fn(batch):
    """
    Return:
        images: [B, T, 2, H, W]
        targets: list[dict]
        yolox_labels: [B, max_boxes, 5]

    YOLOX label format:
        [class_id, cx, cy, w, h]
    in pixel coordinates after resize.
    """
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    targets = list(targets)

    max_boxes = 0
    per_sample_labels = []

    for target in targets:
        boxes = target["boxes"]
        labels = target["labels"]

        if boxes.numel() == 0:
            y = torch.zeros((0, 5), dtype=torch.float32)
        else:
            boxes_cxcywh = xyxy_to_cxcywh(boxes).float()
            cls = labels.float().view(-1, 1)
            y = torch.cat([cls, boxes_cxcywh], dim=1)

        per_sample_labels.append(y)
        max_boxes = max(max_boxes, y.shape[0])

    if max_boxes == 0:
        yolox_labels = torch.zeros((len(targets), 1, 5), dtype=torch.float32)
    else:
        yolox_labels = torch.zeros((len(targets), max_boxes, 5), dtype=torch.float32)
        for i, y in enumerate(per_sample_labels):
            n = y.shape[0]
            if n > 0:
                yolox_labels[i, :n] = y

    return images, targets, yolox_labels


def segmentation_batch(targets, size, device):
    """Build a separate ROI batch without changing the YOLOX collate contract."""
    planes = [t["seg_planes"] for t in targets]
    image_ids = [i for i, rois in enumerate(planes) for _ in range(len(rois))]
    if not image_ids:
        return None
    native = torch.cat(planes).to(device=device, dtype=torch.float32, non_blocking=True)
    resized = F.interpolate(native / 255, size=size, mode="area")
    masks = resized[:, :1]
    valid = (resized[:, 1:] > 0).float()
    return torch.tensor(image_ids, device=device), masks, valid
