"""Train a Spikformer YOLOX detector on ev-CIVIL with optional mask supervision."""

import argparse
import datetime
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from spikingjelly.clock_driven import functional
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Support both python spikformer/train.py and python -m spikformer.train.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import utils
from evcivil_dataset import (
    EVCivilCumulativeDetectionDataset,
    EVCivilDetectionDataset,
    EVCivilRawEventDetectionDataset,
)
from evcivil_dataset_loader import detection_collate_yolox_fn, segmentation_batch
from spikformer.lseg import MaskHead, training_losses
from spikformer.model import SpikformerYOLOXDetector
from val_det import (
    SOPSEstimator,
    SpikeActivityMonitor,
    box_iou_xyxy,
    compute_ap_metrics,
    decode_yolox_predictions,
)


DATASETS = {
    "evcivil": EVCivilDetectionDataset,
    "evcivil-lif": EVCivilCumulativeDetectionDataset,
    "evcivil-lif2": EVCivilRawEventDetectionDataset,
}
YOLOX_METRICS = ("loss", "giou_loss", "conf_loss", "cls_loss", "l1_loss", "num_fg")
SEG_METRICS = ("loss_yolo", "loss_seg", "seg_bce", "seg_dice", "seg_rois")


def load_py_config(config_path: str):
    if config_path is None or config_path == "":
        return {}

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    spec = importlib.util.spec_from_file_location("train_config", str(config_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "CONFIG"):
        cfg = module.CONFIG
    elif hasattr(module, "config"):
        cfg = module.config
    elif hasattr(module, "get_config"):
        cfg = module.get_config()
    else:
        raise ValueError(
            f"Config file {config_path} must define CONFIG, config, or get_config()."
        )

    if not isinstance(cfg, dict):
        raise TypeError(f"Config must be a dict, got {type(cfg)}")

    return cfg


def parse_args(argv=None):
    # First pass: only read --config.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default="")
    config_args, _ = config_parser.parse_known_args(argv)

    cfg = load_py_config(config_args.config)

    parser = argparse.ArgumentParser(
        "ev-CIVIL Spikformer + YOLOX detection",
        parents=[config_parser],
    )

    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="./logs_evcivil_det_yolox")

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--T", type=int, default=16)
    parser.add_argument("--input-height", type=int, default=256)
    parser.add_argument("--input-width", type=int, default=256)
    parser.add_argument("--window-ms", type=float, default=30.0)
    parser.add_argument("--event-tau-ms", type=float, default=3.112)
    parser.add_argument("--event-weight", type=float, default=0.8)
    parser.add_argument("--event-v-th", type=float, default=1.0)

    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    # Auxiliary segmentation loss
    parser.add_argument(
        "--use-lseg",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the V3 split and causal windows. Set --lambda-seg 0 for paired YOLOX.",
    )
    parser.add_argument("--lambda-seg", type=float, default=0.2)
    parser.add_argument("--lseg-lr", type=float, default=0.002)
    parser.add_argument("--lseg-seed", type=int, default=11027)

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-train-sequences", type=int, default=None)
    parser.add_argument("--max-val-sequences", type=int, default=None)
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Clear the train/validation sample and sequence limits from the config.",
    )

    parser.add_argument("--print-freq", type=int, default=100)
    parser.add_argument("--log-every-iters", type=int, default=50)
    parser.add_argument("--save-every-iters", type=int, default=1000)
    parser.add_argument("--keep-last-k-iters", type=int, default=3)

    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_const",
        const="",
        help="Ignore an existing checkpoint path in the config.",
    )

    parser.add_argument("--dataset", default="evcivil", choices=tuple(DATASETS))

    # Accept older launch commands without advertising frame options for event data.
    parser.add_argument(
        "--representation",
        type=str,
        default="grayscale_dup",
        choices=["grayscale_dup", "grayscale_zero", "frame_diff"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--frame-stride", type=int, default=1, help=argparse.SUPPRESS)

    parser.add_argument("--eval-metrics-every", type=int, default=1)
    parser.add_argument("--disable-eval-metrics", action="store_true", default=False)

    parser.add_argument("--score-thr", type=float, default=0.001)
    parser.add_argument("--nms-thr", type=float, default=0.5)
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--class-names", type=str, default=None)

    # SNN metrics
    parser.add_argument("--disable-snn-metrics", action="store_true", default=False)
    parser.add_argument("--spike-thr", type=float, default=0.0)
    parser.add_argument("--sops-spike-thr", type=float, default=0.0)
    parser.add_argument("--sops-include-prefix", type=str, default="backbone")
    parser.add_argument("--snn-layer-topk", type=int, default=20)

    # Model config
    parser.add_argument("--model-in-channels", type=int, default=2)
    parser.add_argument("--model-embed-dims", type=int, default=256)
    parser.add_argument("--model-num-heads", type=int, default=16)
    parser.add_argument("--model-depths", type=str, default="2")
    parser.add_argument("--model-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--model-drop-path-rate", type=float, default=0.1)

    # Spiking neuron config
    parser.add_argument(
        "--neuron-type",
        type=str,
        default="lif",
        choices=["lif", "plif"],
    )
    parser.add_argument("--neuron-tau", type=float, default=2.0)
    parser.add_argument("--neuron-v-threshold", type=float, default=1.0)
    parser.add_argument("--neuron-attn-v-threshold", type=float, default=0.5)
    parser.add_argument("--neuron-v-reset", type=str, default="0.0")
    parser.add_argument("--neuron-detach-reset", action="store_true", default=True)
    parser.add_argument(
        "--neuron-backend", type=str, default="cupy", choices=["torch", "cupy"]
    )

    # Keep config-only fields such as metric_score_thrs. CLI flags take precedence.
    cfg = dict(cfg)
    configured_resume = cfg.pop("resume", "")
    parser.set_defaults(**cfg)
    args = parser.parse_args(argv)

    if args.full_data:
        args.max_train_samples = args.max_val_samples = None
        args.max_train_sequences = args.max_val_sequences = None
    if args.resume is None:
        # A baseline checkpoint is only used for Lseg when explicitly requested.
        args.resume = "" if args.use_lseg else configured_resume

    if not args.data_path:
        parser.error("--data-path is required unless provided in --config")
    if args.dataset not in DATASETS:
        parser.error(f"Unsupported dataset {args.dataset!r}. Choose from {', '.join(DATASETS)}.")
    if args.class_names is None:
        args.class_names = ",".join(f"class{i}" for i in range(args.num_classes))
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.print_freq <= 0 or args.log_every_iters <= 0:
        parser.error("--print-freq and --log-every-iters must be positive")

    if args.use_lseg:
        if not math.isfinite(args.lambda_seg) or args.lambda_seg < 0:
            parser.error("--lambda-seg must be finite and non-negative")
        if not math.isfinite(args.lseg_lr) or args.lseg_lr <= 0:
            parser.error("--lseg-lr must be finite and positive")
        if any(size <= 0 or size % 32 for size in (args.input_height, args.input_width)):
            parser.error("--use-lseg requires positive height and width divisible by 32")

    return args


def atomic_save(obj, path):
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def cleanup_iter_checkpoints(output_dir, keep_last_k):
    if keep_last_k is None or keep_last_k <= 0:
        return

    output_dir = Path(output_dir)
    files = list(output_dir.glob("checkpoint_iter_*.pth"))

    def get_step(p):
        try:
            return int(p.stem.split("_")[-1])
        except ValueError:
            return -1

    files = sorted(files, key=get_step)
    for p in files[:-keep_last_k]:
        try:
            p.unlink()
        except OSError:
            pass


def build_checkpoint(
    model,
    optimizer,
    epoch,
    global_step,
    args,
    best_val_loss,
    scaler=None,
    iter_in_epoch=None,
    finished_epoch=False,
    mask_head=None,
    best_map50=-1.0,
):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "iter_in_epoch": iter_in_epoch,
        "global_step": global_step,
        "args": args,
        "best_val_loss": best_val_loss,
        "best_map50": best_map50,
        "finished_epoch": finished_epoch,
    }

    if args.use_lseg:
        if (args.lambda_seg > 0) != (mask_head is not None):
            raise ValueError("Inconsistent Lseg head and loss weight")
        ckpt["lseg"] = {
            "weight": args.lambda_seg,
            "signature": args.lseg_signature,
            "head": mask_head.state_dict() if mask_head is not None else None,
        }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()

    return ckpt


def restore_lseg(ckpt, args, mask_head):
    """Return True for a detector-only warm start into a new experiment."""
    if "lseg" not in ckpt:
        return args.use_lseg
    saved = ckpt["lseg"]
    if (
        not args.use_lseg
        or saved["weight"] != args.lambda_seg
        or saved["signature"] != args.lseg_signature
    ):
        raise ValueError(
            "Lseg settings or data changed. Resume with the original configuration."
        )
    if (saved["head"] is not None) != (mask_head is not None):
        raise ValueError("Lseg checkpoint has an incompatible mask head")
    if mask_head is not None:
        mask_head.load_state_dict(saved["head"])
    return False


@dataclass
class TrainingState:
    start_epoch: int = 0
    global_step: int = 0
    best_val_loss: float = float("inf")
    best_map50: float = -1.0
    partial: dict | None = None


def load_detector_weights(model, weights):
    """Allow a fresh event encoder only when the checkpoint has no encoder weights."""
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if not missing and not unexpected:
        return False

    if model.event_encoder is not None and not unexpected:
        encoder_keys = {f"event_encoder.{key}" for key in model.event_encoder.state_dict()}
        if set(missing) == encoder_keys:
            return True
        if encoder_keys.intersection(missing) and not encoder_keys.issubset(missing):
            raise RuntimeError(
                f"Checkpoint has partial event_encoder parameters. Missing: {missing}"
            )

    raise RuntimeError(
        "Checkpoint model parameters do not match this model. "
        f"Missing keys: {missing}, unexpected keys: {unexpected}"
    )


def resume_training(args, model, optimizer, scaler, mask_head):
    state = TrainingState()
    if not args.resume:
        return state

    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    new_encoder = load_detector_weights(model, ckpt["model"])
    new_lseg = restore_lseg(ckpt, args, mask_head)
    if new_encoder or new_lseg:
        print("Loaded detector weights. Starting a fresh optimizer at epoch 0.")
        return state

    optimizer.load_state_dict(ckpt["optimizer"])
    # Use the requested learning rates even when restoring AdamW moments.
    optimizer.param_groups[0]["lr"] = args.lr
    if mask_head is not None:
        optimizer.param_groups[1]["lr"] = args.lseg_lr
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])

    state.global_step = ckpt.get("global_step", 0)
    state.best_val_loss = ckpt.get("best_val_loss", state.best_val_loss)
    state.best_map50 = ckpt.get("best_map50", state.best_map50)
    state.start_epoch = ckpt["epoch"]
    if ckpt.get("finished_epoch", True):
        state.start_epoch += 1
    elif args.use_lseg:
        state.partial = ckpt["lseg"]["partial"]

    print(
        f"Resumed from {args.resume}, "
        f"start_epoch={state.start_epoch}, global_step={state.global_step}, "
        f"best_val_loss={state.best_val_loss}, new_lr={args.lr}"
    )
    return state


def to_float(x):
    if torch.is_tensor(x):
        return float(x.detach().item())
    return float(x)


def log_loss_dict(metric_logger, loss_dict, lr=None):
    metrics = {key: to_float(loss_dict[key]) for key in YOLOX_METRICS}
    if lr is not None:
        metrics["lr"] = lr
    if "loss_seg" in loss_dict:
        metrics.update({key: to_float(loss_dict[key]) for key in SEG_METRICS})

    metric_logger.update(**metrics)
    return metrics


def event_encoder_metrics(model):
    encoder = model.event_encoder
    if encoder is None:
        return {}
    return {
        "tau_ms": to_float(encoder.tau_ms),
        "event_weight": to_float(encoder.event_weight),
        "v_th": to_float(encoder.v_th),
    }


def train_one_epoch(
    model,
    optimizer,
    data_loader,
    device,
    epoch,
    print_freq,
    scaler,
    output_dir,
    args,
    global_step,
    best_val_loss,
    writer=None,
    mask_head=None,
    partial=None,
    best_map50=-1.0,
):
    model.train()
    if mask_head is not None:
        mask_head.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value}"))
    metric_logger.add_meter("img/s", utils.SmoothedValue(window_size=10, fmt="{value}"))
    first_iter = 0
    if partial:
        first_iter = partial["next_iter"]
        for key, (total, count) in partial["meters"].items():
            metric_logger.meters[key].total = total
            metric_logger.meters[key].count = count

    header = f"Epoch: [{epoch}]"
    output_dir = Path(output_dir)

    for iter_idx, (images, targets, labels) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header), start=first_iter
    ):
        start_time = time.perf_counter()
        if args.use_lseg:
            # Keep the detector's stochastic layers paired, including after a restart.
            torch.manual_seed(lseg_epoch_seed(args, epoch) + iter_idx * args.batch_size)

        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)

        seg_target = None
        if mask_head is not None:
            seg_target = segmentation_batch(targets, images.shape[-2:], device)

        try:
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                loss_dict = training_losses(
                    model,
                    images,
                    labels,
                    head=mask_head,
                    target=seg_target,
                    weight=args.lambda_seg,
                )
                loss = loss_dict["loss"]

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        finally:
            functional.reset_net(model)

        global_step += 1
        metrics = log_loss_dict(metric_logger, loss_dict, lr=optimizer.param_groups[0]["lr"])
        encoder_metrics = {
            f"event_encoder_{name}": value for name, value in event_encoder_metrics(model).items()
        }
        metric_logger.update(**encoder_metrics)
        metric_logger.meters["img/s"].update(images.shape[0] / (time.perf_counter() - start_time))

        if writer is not None and global_step % args.log_every_iters == 0:
            for name, value in {**metrics, **encoder_metrics}.items():
                writer.add_scalar(f"train_iter/{name}", value, global_step)

        # The epoch checkpoint includes validation and supersedes the last Lseg batch.
        last_lseg_batch = args.use_lseg and iter_idx + 1 == first_iter + len(data_loader)
        save_iter = args.save_every_iters > 0 and global_step % args.save_every_iters == 0
        if save_iter and not last_lseg_batch:
            ckpt = build_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                args=args,
                best_val_loss=best_val_loss,
                best_map50=best_map50,
                scaler=scaler,
                iter_in_epoch=iter_idx,
                finished_epoch=False,
                mask_head=mask_head,
            )
            if args.use_lseg:
                ckpt["lseg"]["partial"] = {
                    "next_iter": iter_idx + 1,
                    "meters": {
                        key: (meter.total, meter.count)
                        for key, meter in metric_logger.meters.items()
                        if key == "loss" or key in SEG_METRICS
                    },
                }

            atomic_save(ckpt, output_dir / "checkpoint_latest.pth")
            atomic_save(ckpt, output_dir / f"checkpoint_iter_{global_step}.pth")
            cleanup_iter_checkpoints(output_dir, args.keep_last_k_iters)

            print(
                f"[checkpoint] saved latest at epoch={epoch}, "
                f"iter={iter_idx}, global_step={global_step}"
            )

    metric_logger.synchronize_between_processes()
    if mask_head is not None:
        rois = int(metric_logger.meters["seg_rois"].total)
        print(f"[Lseg] epoch={epoch} supervised ROIs={rois}")
        if not rois:
            print("[Lseg] No eligible ROIs this epoch. Only the detector was updated.")
        if writer is not None:
            for key in SEG_METRICS:
                meter = metric_logger.meters[key]
                value = meter.total if key == "seg_rois" else meter.global_avg
                writer.add_scalar(f"train_epoch/{key}", value, epoch)

    return metric_logger.loss.global_avg, global_step


@torch.no_grad()
def evaluate_loss(model, data_loader, device, print_freq):
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Val:"

    for images, _, labels in metric_logger.log_every(data_loader, print_freq, header):
        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True).float()

        try:
            _, loss_dict = model(images, labels=labels)
        finally:
            functional.reset_net(model)
        if loss_dict is None:
            raise RuntimeError("YOLOX must return validation losses when given labels")

        log_loss_dict(metric_logger, loss_dict)

    metric_logger.synchronize_between_processes()

    print(
        f"* Val loss={metric_logger.loss.global_avg:.4f}, "
        f"giou={metric_logger.giou_loss.global_avg:.4f}, "
        f"conf={metric_logger.conf_loss.global_avg:.4f}, "
        f"cls={metric_logger.cls_loss.global_avg:.4f}, "
        f"num_fg={metric_logger.num_fg.global_avg:.4f}"
    )

    return metric_logger.loss.global_avg


def compute_mean_best_iou(predictions, targets, num_classes):
    """
    Debug-friendly localization metric.

    For each GT box, find the best predicted box of the same class.
    If no prediction exists for that class/image, best IoU = 0.

    This is not COCO mIoU. It is mainly useful for checking whether
    predicted boxes are spatially close to ground truth.
    """
    class_stats = {}
    all_ious = []

    for cls_id in range(num_classes):
        cls_ious = []

        for pred, target in zip(predictions, targets):
            gt_boxes = target["boxes"]
            gt_labels = target["labels"]
            pred_boxes = pred["boxes"]
            pred_labels = pred["labels"]

            gt_mask = gt_labels == cls_id
            pred_mask = pred_labels == cls_id

            gt_cls = gt_boxes[gt_mask]
            pred_cls = pred_boxes[pred_mask]

            if gt_cls.numel() == 0:
                continue

            if pred_cls.numel() == 0:
                cls_ious.extend([0.0] * gt_cls.shape[0])
                continue

            ious = box_iou_xyxy(gt_cls, pred_cls)
            best_ious = ious.max(dim=1).values
            cls_ious.extend(best_ious.tolist())

        if len(cls_ious) == 0:
            mean_iou = 0.0
        else:
            mean_iou = float(sum(cls_ious) / len(cls_ious))

        class_stats[str(cls_id)] = {
            "mean_best_iou": mean_iou,
            "num_gt": len(cls_ious),
        }

        all_ious.extend(cls_ious)

    overall = float(sum(all_ious) / len(all_ious)) if len(all_ious) > 0 else 0.0

    return {
        "mean_best_iou": overall,
        "classes": class_stats,
    }


def parse_score_thresholds(value):
    """
    Read score thresholds from config.

    Accepted formats:
        "0.001,0.01,0.05,0.1"
        [0.001, 0.01, 0.05, 0.1]
        (0.001, 0.01, 0.05, 0.1)
    """
    if value is None:
        return [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return []
        return [float(x.strip()) for x in value.split(",") if x.strip()]

    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]

    raise TypeError(f"Unsupported metric_score_thrs type: {type(value)}")


def filter_predictions_by_score(predictions, score_thr):
    """
    Filter decoded predictions by score threshold.

    predictions: list[dict]
        each dict has:
            boxes:  Tensor [N, 4]
            scores: Tensor [N]
            labels: Tensor [N]
    """
    filtered = []

    for pred in predictions:
        scores = pred["scores"]
        keep = scores >= score_thr

        filtered.append({
            "boxes": pred["boxes"][keep],
            "scores": pred["scores"][keep],
            "labels": pred["labels"][keep],
        })

    return filtered


def compute_threshold_sweep(predictions, targets, num_classes, iou_thr, score_thrs):
    """
    Compute detection metrics under multiple score thresholds.

    This is mainly for debugging:
        low threshold  -> high recall, many false positives
        high threshold -> lower recall, fewer false positives
    """
    sweep = {}

    for thr in score_thrs:
        preds_thr = filter_predictions_by_score(
            predictions=predictions,
            score_thr=thr,
        )

        metrics_thr = compute_ap_metrics(
            predictions=preds_thr,
            targets=targets,
            num_classes=num_classes,
            iou_thr=iou_thr,
        )

        n_images = max(len(targets), 1)

        sweep[str(thr)] = {
            "map50": metrics_thr["map50"],
            "precision_micro": metrics_thr["precision_micro"],
            "recall_micro": metrics_thr["recall_micro"],
            "f1_micro": metrics_thr["f1_micro"],
            "num_gt": metrics_thr["num_gt"],
            "num_pred": metrics_thr["num_pred"],
            "pred_per_image": metrics_thr["num_pred"] / n_images,
            "tp": metrics_thr["tp"],
            "fp": metrics_thr["fp"],
        }

    return sweep


def collect_predictions(model, data_loader, device, image_size, args, epoch):
    all_predictions = []
    all_targets = []
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = f"Val metrics epoch [{epoch}]:"

    for batch in metric_logger.log_every(data_loader, args.print_freq, header):
        # Both collate functions return images and targets first.
        images, targets = batch[:2]
        images = images.to(device, non_blocking=True).float()
        try:
            outputs, _ = model(images, labels=None)
        finally:
            if isinstance(model, SpikformerYOLOXDetector):
                functional.reset_net(model)

        batch_preds = decode_yolox_predictions(
            outputs=outputs,
            image_size=image_size,
            score_thr=args.score_thr,
            nms_thr=args.nms_thr,
            max_det=args.max_det,
            num_classes=args.num_classes,
        )

        for prediction, target in zip(batch_preds, targets):
            all_predictions.append(prediction)
            all_targets.append(
                {
                    "boxes": target["boxes"].detach().cpu(),
                    "labels": target["labels"].detach().cpu(),
                }
            )

    return all_predictions, all_targets


@torch.no_grad()
def evaluate_detection_metrics(
    model,
    data_loader,
    device,
    image_size,
    args,
    epoch,
    output_dir,
    writer=None,
):
    model.eval()

    snn_enabled = isinstance(model, SpikformerYOLOXDetector) and not args.disable_snn_metrics
    with ExitStack() as monitors:
        if snn_enabled:
            spike_monitor = SpikeActivityMonitor(model, spike_thr=args.spike_thr)
            monitors.callback(spike_monitor.close)
            sops_monitor = SOPSEstimator(
                model,
                spike_thr=args.sops_spike_thr,
                include_prefix=args.sops_include_prefix,
            )
            monitors.callback(sops_monitor.close)

        all_predictions, all_targets = collect_predictions(
            model, data_loader, device, image_size, args, epoch
        )

    detection_metrics = compute_ap_metrics(
        predictions=all_predictions,
        targets=all_targets,
        num_classes=args.num_classes,
        iou_thr=args.iou_thr,
    )

    iou_metrics = compute_mean_best_iou(
        predictions=all_predictions,
        targets=all_targets,
        num_classes=args.num_classes,
    )

    score_thrs = parse_score_thresholds(getattr(args, "metric_score_thrs", None))
    threshold_sweep = compute_threshold_sweep(
        predictions=all_predictions,
        targets=all_targets,
        num_classes=args.num_classes,
        iou_thr=args.iou_thr,
        score_thrs=score_thrs,
    )

    if snn_enabled:
        firing_metrics = spike_monitor.summary(topk=args.snn_layer_topk)
        sops_metrics = sops_monitor.summary(
            n_images=len(all_targets),
            topk=args.snn_layer_topk,
        )
    else:
        firing_metrics = {
            "enabled": False,
            "avg_firing_rate": None,
            "total_spike_count": None,
            "total_neuron_events": None,
        }
        sops_metrics = {
            "enabled": False,
            "sops_estimate_total": None,
            "sops_estimate_per_image": None,
            "dense_macs_backbone_estimate_per_image": None,
            "sops_to_dense_ratio": None,
        }

    metrics = {
        "epoch": epoch,
        "score_thr": args.score_thr,
        "nms_thr": args.nms_thr,
        "iou_thr": args.iou_thr,
        "num_classes": args.num_classes,
        "class_names": args.class_names,
        "detection": detection_metrics,
        "iou": iou_metrics,
        "snn": {
            "enabled": snn_enabled,
            "firing_rate": firing_metrics,
            "sops": sops_metrics,
        },
        # convenient top-level fields
        "map50": detection_metrics["map50"],
        "precision_micro": detection_metrics["precision_micro"],
        "recall_micro": detection_metrics["recall_micro"],
        "f1_micro": detection_metrics["f1_micro"],
        "mean_best_iou": iou_metrics["mean_best_iou"],
        "threshold_sweep": threshold_sweep,
    }

    output_dir = Path(output_dir)
    metrics_path = output_dir / f"eval_metrics_epoch_{epoch}.json"
    history_path = output_dir / "eval_metrics_history.jsonl"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

    print()
    print("=" * 80)
    print(f"Detection eval epoch {epoch}")
    print("=" * 80)
    print(f"mAP50:          {metrics['map50']:.6f}")
    print(f"Precision:      {metrics['precision_micro']:.6f}")
    print(f"Recall:         {metrics['recall_micro']:.6f}")
    print(f"F1:             {metrics['f1_micro']:.6f}")
    print(f"Mean best IoU:  {metrics['mean_best_iou']:.6f}")
    print(f"GT boxes:       {detection_metrics['num_gt']}")
    print(f"Pred boxes:     {detection_metrics['num_pred']}")
    print(f"TP / FP:        {detection_metrics['tp']} / {detection_metrics['fp']}")

    print()
    print("[Threshold sweep]")
    for thr, m in threshold_sweep.items():
        print(
            f"thr={thr:>5} | "
            f"mAP50={m['map50']:.4f} | "
            f"P={m['precision_micro']:.4f} | "
            f"R={m['recall_micro']:.4f} | "
            f"F1={m['f1_micro']:.4f} | "
            f"pred/img={m['pred_per_image']:.2f} | "
            f"TP={m['tp']} FP={m['fp']}"
        )

    if snn_enabled:
        print()
        print("[SNN]")
        print(f"Avg firing rate: {firing_metrics['avg_firing_rate']:.8f}")
        print(f"SOPs / image:    {sops_metrics['sops_estimate_per_image']:.2f}")
        print(f"SOP/Dense ratio: {sops_metrics['sops_to_dense_ratio']:.8f}")

    print("Saved:")
    print(f"  {metrics_path}")
    print(f"  {history_path}")
    print()

    if writer is not None:
        for name in ("map50", "precision_micro", "recall_micro", "f1_micro", "mean_best_iou"):
            writer.add_scalar(f"val_det/{name}", metrics[name], epoch)
        for name in ("num_gt", "num_pred", "tp", "fp"):
            writer.add_scalar(f"val_det/{name}", detection_metrics[name], epoch)

        if snn_enabled:
            snn_metrics = {
                "avg_firing_rate": firing_metrics["avg_firing_rate"],
                "total_spike_count": firing_metrics["total_spike_count"],
                "sops_per_image": sops_metrics["sops_estimate_per_image"],
                "sops_to_dense_ratio": sops_metrics["sops_to_dense_ratio"],
            }
            for name, value in snn_metrics.items():
                writer.add_scalar(f"val_snn/{name}", value, epoch)

    return metrics


def build_output_dir(args):
    depth_tag = args.model_depths
    if isinstance(depth_tag, (list, tuple)):
        depth_tag = "x".join(str(x) for x in depth_tag)

    run_name = (
        f"{args.dataset}_spikformer_{args.neuron_type}_yolox_"
        f"T{args.T}_win{args.window_ms}ms_"
        f"{args.input_height}x{args.input_width}_"
        f"ed{args.model_embed_dims}_d{depth_tag}_"
        f"lr{args.lr}"
    )
    if args.use_lseg:
        run_name += f"_lseg_v3_w{args.lambda_seg}_s{args.lseg_seed}"

    output_dir = Path(args.output_dir) / run_name
    utils.mkdir(output_dir)
    return output_dir


def build_datasets(args, image_size):
    dataset_cls = DATASETS[args.dataset]
    common = {
        "root": args.data_path,
        "T": args.T,
        "input_size": image_size,
        "window_ms": args.window_ms,
        "use_lseg": args.use_lseg,
    }
    dataset_train = dataset_cls(
        **common,
        split="train",
        max_samples=args.max_train_samples,
        max_sequences=args.max_train_sequences,
        load_masks=args.use_lseg and args.lambda_seg > 0,
    )
    dataset_val = dataset_cls(
        **common,
        split="val",
        max_samples=args.max_val_samples,
        max_sequences=args.max_val_sequences,
        load_masks=False,
    )

    if args.use_lseg:
        # Keep the field order compatible with existing V3 checkpoints.
        args.lseg_signature = (
            *dataset_train.mask_index.signature,
            args.dataset,
            args.T,
            image_size,
            args.window_ms,
            args.lseg_seed,
            args.batch_size,
            args.max_train_samples,
            args.max_train_sequences,
            args.max_val_samples,
            args.max_val_sequences,
        )
        n_rois = sum(len(sample["mask_rows"]) for sample in dataset_train.samples)
        print(
            f"[Lseg] causal windows, V2 ROI selection, V3 masks, "
            f"eligible train ROIs={n_rois}, weight={args.lambda_seg}"
        )
        if args.lambda_seg > 0 and not n_rois:
            raise ValueError("No eligible training masks. Increase the training subset.")

    return dataset_train, dataset_val


def lseg_epoch_seed(args, epoch):
    return args.lseg_seed + 1_000_003 * epoch


def build_data_loader(dataset, args, device, *, train, epoch=0, partial=None):
    sampler = None
    if train and args.use_lseg:
        # Replay the same order without reading already consumed H5 windows.
        offset = partial["next_iter"] * args.batch_size if partial else 0
        if not 0 <= offset < len(dataset):
            raise ValueError("Invalid checkpoint offset for the current training set")
        generator = torch.Generator().manual_seed(lseg_epoch_seed(args, epoch))
        sampler = torch.randperm(len(dataset), generator=generator).tolist()[offset:]

    drop_last = train and not args.use_lseg
    if drop_last and len(dataset) < args.batch_size:
        raise ValueError(
            "No full training batch. Reduce --batch-size or increase the training subset."
        )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=drop_last,
        collate_fn=detection_collate_yolox_fn,
    )


def parse_model_depths(value):
    """
    Accept:
        2
        "2"
        "2,2,2"
        [2, 2, 2]
        (2, 2, 2)
    """
    if isinstance(value, int):
        return value

    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return int(value[0])
        if len(value) == 3:
            return tuple(int(x) for x in value)
        raise ValueError(f"model_depths must be int or 3 values, got {value}")

    if isinstance(value, str):
        value = value.strip()
        if "," not in value:
            return int(value)

        parts = [int(x.strip()) for x in value.split(",") if x.strip()]
        if len(parts) != 3:
            raise ValueError(f"model_depths string must have 3 values, got {value}")
        return tuple(parts)

    raise TypeError(f"Unsupported model_depths type: {type(value)}")


def parse_v_reset(value):
    """
    Accept:
        0.0
        "0.0"
        None
        "none"
    """
    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"none", "null"}:
            return None
        return float(value)

    return float(value)


def build_neuron_cfg_from_args(args):
    return {
        "type": args.neuron_type,
        "tau": args.neuron_tau,
        "v_threshold": args.neuron_v_threshold,
        "attn_v_threshold": args.neuron_attn_v_threshold,
        "v_reset": parse_v_reset(args.neuron_v_reset),
        "detach_reset": args.neuron_detach_reset,
        "backend": args.neuron_backend,
    }


def build_model(args, device):
    neuron_cfg = build_neuron_cfg_from_args(args)
    print("Neuron config:", neuron_cfg)

    event_encoder_cfg = None
    if args.dataset == "evcivil-lif2":
        event_encoder_cfg = {
            "window_ms": args.window_ms,
            "T": args.T,
            "tau_ms": args.event_tau_ms,
            "event_weight": args.event_weight,
            "v_th": args.event_v_th,
        }

    model = SpikformerYOLOXDetector(
        num_classes=args.num_classes,
        in_channels=args.model_in_channels,
        embed_dims=args.model_embed_dims,
        num_heads=args.model_num_heads,
        depths=parse_model_depths(args.model_depths),
        mlp_ratio=args.model_mlp_ratio,
        drop_path_rate=args.model_drop_path_rate,
        neuron_cfg=neuron_cfg,
        event_encoder_cfg=event_encoder_cfg,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of params:", n_params)
    return model


def build_optimizer(model, args, device):
    groups = [{"params": model.parameters(), "lr": args.lr}]
    mask_head = None
    if args.use_lseg and args.lambda_seg > 0:
        # The extra head must not change shuffling or stochastic layers in the detector.
        with torch.random.fork_rng(devices=[]):
            mask_head = MaskHead(model.backbone).to(device)
        groups.append({"params": mask_head.parameters(), "lr": args.lseg_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    return optimizer, mask_head


def log_epoch(writer, model, epoch, train_loss, val_loss, state, eval_metrics, start_time):
    writer.add_scalar("train_epoch/loss", train_loss, epoch)
    writer.add_scalar("val/loss", val_loss, epoch)
    writer.add_scalar("val/best_val_loss", state.best_val_loss, epoch)
    encoder_metrics = event_encoder_metrics(model)
    for name, value in encoder_metrics.items():
        writer.add_scalar(f"event_encoder/{name}", value, epoch)

    det_msg = ""
    if eval_metrics is not None:
        det_msg = (
            f", mAP50={eval_metrics['map50']:.4f}, "
            f"P={eval_metrics['precision_micro']:.4f}, "
            f"R={eval_metrics['recall_micro']:.4f}, "
            f"IoU={eval_metrics['mean_best_iou']:.4f}"
        )

    encoder_msg = "".join(
        f", event_encoder_{name}={value:.4f}" for name, value in encoder_metrics.items()
    )
    total_time = datetime.timedelta(seconds=int(time.time() - start_time))
    print(
        f"Epoch {epoch}: train_loss={train_loss:.4f}, "
        f"val_loss={val_loss:.4f}, best_val_loss={state.best_val_loss:.4f}, "
        f"best_map50={state.best_map50:.4f}, "
        f"global_step={state.global_step}{det_msg}{encoder_msg}, time={total_time}"
    )


def main(args):
    device = torch.device(args.device)
    image_size = (args.input_height, args.input_width)
    if args.use_lseg:
        torch.manual_seed(args.lseg_seed)

    print(args)
    print("Building datasets")
    dataset_train, dataset_val = build_datasets(args, image_size)
    data_loader_val = build_data_loader(dataset_val, args, device, train=False)

    print("Creating model")
    model = build_model(args, device)
    optimizer, mask_head = build_optimizer(model, args, device)
    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None
    state = resume_training(args, model, optimizer, scaler, mask_head)

    print("Start training")
    start_time = time.time()
    output_dir = build_output_dir(args)
    with SummaryWriter(output_dir / "tb") as writer:
        for epoch in range(state.start_epoch, args.epochs):
            data_loader_train = build_data_loader(
                dataset_train,
                args,
                device,
                train=True,
                epoch=epoch,
                partial=state.partial,
            )
            train_loss, state.global_step = train_one_epoch(
                model=model,
                optimizer=optimizer,
                data_loader=data_loader_train,
                device=device,
                epoch=epoch,
                print_freq=args.print_freq,
                scaler=scaler,
                output_dir=output_dir,
                args=args,
                global_step=state.global_step,
                best_val_loss=state.best_val_loss,
                writer=writer,
                mask_head=mask_head,
                partial=state.partial,
                best_map50=state.best_map50,
            )
            state.partial = None

            val_loss = evaluate_loss(
                model=model,
                data_loader=data_loader_val,
                device=device,
                print_freq=args.print_freq,
            )

            eval_metrics = None
            if (
                not args.disable_eval_metrics
                and args.eval_metrics_every > 0
                and (epoch % args.eval_metrics_every == 0 or epoch == args.epochs - 1)
            ):
                eval_metrics = evaluate_detection_metrics(
                    model=model,
                    data_loader=data_loader_val,
                    device=device,
                    image_size=image_size,
                    args=args,
                    epoch=epoch,
                    output_dir=output_dir,
                    writer=writer,
                )

            save_best_loss = val_loss < state.best_val_loss
            save_best_map = eval_metrics is not None and eval_metrics["map50"] > state.best_map50
            if save_best_loss:
                state.best_val_loss = val_loss
            if save_best_map:
                state.best_map50 = eval_metrics["map50"]

            checkpoint = build_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=state.global_step,
                args=args,
                best_val_loss=state.best_val_loss,
                best_map50=state.best_map50,
                scaler=scaler,
                finished_epoch=True,
                mask_head=mask_head,
            )
            checkpoint["last_eval_metrics"] = eval_metrics
            atomic_save(checkpoint, output_dir / f"checkpoint_{epoch}.pth")
            atomic_save(checkpoint, output_dir / "checkpoint_latest.pth")
            if save_best_loss:
                atomic_save(checkpoint, output_dir / "checkpoint_best_val_loss.pth")
            if save_best_map:
                atomic_save(checkpoint, output_dir / "checkpoint_best_map50.pth")
                print(f"[checkpoint] saved best mAP50 checkpoint: {state.best_map50:.6f}")

            log_epoch(writer, model, epoch, train_loss, val_loss, state, eval_metrics, start_time)

    print("Done")


if __name__ == "__main__":
    args = parse_args()
    main(args)
