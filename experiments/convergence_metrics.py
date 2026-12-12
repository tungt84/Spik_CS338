"""COCO evaluator and probability decoder from the matched W60 benchmark."""
import contextlib
import io

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms

from val_det import clip_boxes, xywh_to_xyxy

CLASS_NAMES = ("Crack", "Spalling")
IMAGE_SIZE = (256, 256)


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def coco_payload(targets, predictions):
    images = [{"id": i, "height": IMAGE_SIZE[0], "width": IMAGE_SIZE[1]} for i in range(len(targets))]
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(CLASS_NAMES)]
    annotations, detections = [], []
    for image, target, predicted in zip(images, targets, predictions, strict=True):
        image_id = image["id"]
        for box, label in zip(target["boxes"].tolist(), target["labels"].tolist(), strict=True):
            bbox = xywh(box)
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": label + 1,
                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
            })
        for box, label, score in zip(
            predicted["boxes"].tolist(), predicted["labels"].tolist(), predicted["scores"].tolist(), strict=True,
        ):
            detections.append({"image_id": image_id, "category_id": label + 1, "bbox": xywh(box), "score": score})
    return {"info": {}, "images": images, "categories": categories, "annotations": annotations}, detections


def coco_metrics(ground_truth, detections):
    def valid_mean(values):
        values = values[values >= 0]
        return float(values.mean()) if values.size else None

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = ground_truth
        gt.createIndex()
        if detections:
            dt = gt.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {
                "images": ground_truth["images"], "categories": ground_truth["categories"], "annotations": [],
            }
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    iou50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.5))[0])
    iou75 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])
    return {
        "status": "coco_bbox", "ap50_95": valid_mean(precision),
        "ap50": valid_mean(precision[iou50]), "ap75": valid_mean(precision[iou75]),
        "ap50_by_class": {
            name: valid_mean(precision[iou50, :, index]) for index, name in enumerate(CLASS_NAMES)
        },
        "coco_max_dets": list(evaluator.params.maxDets),
    }


def decode_benchmark(outputs):
    results = []
    for output in outputs:
        boxes = clip_boxes(xywh_to_xyxy(output[:, :4]), IMAGE_SIZE)
        pair_scores = output[:, 4:5] * output[:, 5:]
        valid = (pair_scores >= 0.001) & (boxes[:, 2:] > boxes[:, :2]).all(1)[:, None]
        index, labels = torch.where(valid)
        scores = pair_scores[index, labels]
        selected = batched_nms(boxes[index], scores, labels, 0.5)[:300]
        results.append(dict(boxes=boxes[index[selected]].cpu(), scores=scores[selected].cpu(),
                            labels=labels[selected].cpu()))
    return results
