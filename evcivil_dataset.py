import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


EVENT_BLOCK_SIZE = 65_536


class EVCivilDetectionDataset(Dataset):
    """
    ev-CIVIL detection dataset.

    Expected sequence files:
        *_events.h5:
            event_timestamp, x, y, polarity
        *_label.npy:
            [timestamp, class_id, bbox_x, bbox_y, bbox_w, bbox_h]

    Output:
        image: Tensor [T, 2, input_h, input_w]
        target:
            boxes:  Tensor [N, 4] in resized xyxy pixel coordinates
            labels: Tensor [N]
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        train_ratio: float = 0.8,
        T: int = 16,
        input_size: Tuple[int, int] = (256, 256),
        window_ms: float = 30.0,
        use_field: bool = True,
        use_lab: bool = True,
        seed: int = 2021,
        min_boxes: int = 1,
        verbose: bool = True,
        max_samples=None,
        max_sequences=None,
        use_lseg: bool = False,
        load_masks: bool = True,
    ):
        self.root = Path(root)
        self.split = split
        self.train_ratio = train_ratio
        self.T = int(T)
        self.input_h = int(input_size[0])
        self.input_w = int(input_size[1])
        self.window_us = int(window_ms * 1000)
        self.use_field = use_field
        self.use_lab = use_lab
        self.seed = seed
        self.min_boxes = min_boxes

        if self.input_h % 16 != 0 or self.input_w % 16 != 0:
            raise ValueError(
                f"input_size must be divisible by 16, got {(self.input_h, self.input_w)}"
            )

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self.mask_index = None
        self._event_bounds = {}
        self.load_masks = use_lseg and load_masks and split == "train"
        if use_lseg:
            from spikformer.lseg_data import MaskIndex

            self.mask_index = MaskIndex(self.root, split)
            self.seq_items = self.mask_index.sequences(use_field, use_lab)
        else:
            self.seq_items = self._split_sequences(self._collect_sequences())

        if max_sequences is not None:
            rng = np.random.RandomState(self.seed)
            indices = np.arange(len(self.seq_items))
            rng.shuffle(indices)
            indices = indices[:max_sequences]
            indices = sorted(indices)
            self.seq_items = [self.seq_items[i] for i in indices]

        self.samples = self._build_samples()

        if max_samples is not None:
            rng = np.random.RandomState(self.seed)
            indices = np.arange(len(self.samples))
            rng.shuffle(indices)
            indices = indices[:max_samples]
            indices = sorted(indices)
            self.samples = [self.samples[i] for i in indices]

        if verbose:
            print(f"[EVCivilDetectionDataset] root={self.root}")
            print(f"[EVCivilDetectionDataset] split={self.split}")
            print(f"[EVCivilDetectionDataset] num_sequences={len(self.seq_items)}")
            print(f"[EVCivilDetectionDataset] num_samples={len(self.samples)}")
            print(f"[EVCivilDetectionDataset] T={self.T}, input={(self.input_h, self.input_w)}")
            print(f"[EVCivilDetectionDataset] window_us={self.window_us}")

        if len(self.samples) == 0:
            raise RuntimeError("No detection samples found. Check dataset root and label files.")

    def rglob_with_symlinks(self, root: Path, pattern: str):
        if sys.version_info >= (3, 13):
            yield from root.rglob(pattern, recurse_symlinks=True)
        else:
            for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
                base = Path(dirpath)
                for name in filenames + dirnames:
                    full_path = base / name
                    if full_path.match(pattern):
                        yield full_path

    def _collect_sequences(self) -> List[Dict]:
        label_files = sorted(self.rglob_with_symlinks(self.root, "*_label.npy"))

        items = []
        for label_path in label_files:
            # For event-based detection, skip frame-only labels.
            if label_path.name.endswith("_frame_label.npy"):
                continue

            parts = label_path.parts
            is_field = "Field_dataset" in parts
            is_lab = "Laboratory_dataset" in parts

            if is_field and not self.use_field:
                continue
            if is_lab and not self.use_lab:
                continue

            stem = label_path.name.replace("_label.npy", "")
            seq_dir = label_path.parent
            event_path = seq_dir / f"{stem}_events.h5"

            if not event_path.exists():
                # Some names can be unusual; fallback to glob.
                event_candidates = list(seq_dir.glob("*_events.h5"))
                if len(event_candidates) == 0:
                    continue
                event_path = event_candidates[0]

            items.append({
                "seq_dir": seq_dir,
                "event_path": event_path,
                "label_path": label_path,
                "seq_name": stem,
                "domain": "field" if is_field else "lab" if is_lab else "unknown",
            })

        return items

    def _split_sequences(self, items: List[Dict]) -> List[Dict]:
        rng = np.random.RandomState(self.seed)
        indices = np.arange(len(items))
        rng.shuffle(indices)

        cut = int(len(indices) * self.train_ratio)
        if self.split == "train":
            keep = set(indices[:cut].tolist())
        elif self.split in ["val", "test"]:
            keep = set(indices[cut:].tolist())
        else:
            raise ValueError(f"Unknown split: {self.split}")

        return [item for i, item in enumerate(items) if i in keep]

    def _build_samples(self) -> List[Dict]:
        samples = []

        for item in self.seq_items:
            if self.mask_index is not None:
                samples.extend(
                    self.mask_index.samples(
                        item, self.window_us, (self.input_h, self.input_w), self.min_boxes
                    )
                )
                continue
            labels = np.load(item["label_path"], allow_pickle=True)

            if labels.ndim != 2 or labels.shape[1] < 6:
                continue

            # Unique annotation timestamps become sample centers.
            timestamps = np.unique(labels[:, 0].astype(np.int64))

            for ts in timestamps:
                lo = ts - self.window_us // 2
                hi = ts + self.window_us // 2

                mask = (labels[:, 0] >= lo) & (labels[:, 0] <= hi)
                active = labels[mask]

                if len(active) < self.min_boxes:
                    continue

                samples.append({
                    "event_path": str(item["event_path"]),
                    "label_path": str(item["label_path"]),
                    "timestamp": int(ts),
                    "t0": int(lo),
                    "t1": int(hi),
                    "seq_name": item["seq_name"],
                    "domain": item["domain"],
                })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]

        events = self._load_events_window(
            sample["event_path"],
            sample["t0"],
            sample["t1"],
        )

        image = self._events_to_tensor(events, sample["t0"], sample["t1"])

        labels_np = np.load(sample["label_path"], allow_pickle=self.mask_index is None)
        if self.mask_index is not None:
            active = labels_np[list(sample["rows"])]
        else:
            mask = (labels_np[:, 0] >= sample["t0"]) & (labels_np[:, 0] <= sample["t1"])
            active = labels_np[mask]

        boxes, labels = self._labels_to_target(active)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.long),
            "timestamp": torch.tensor([sample["timestamp"]], dtype=torch.long),
        }

        if self.load_masks:
            target["seg_planes"] = self.mask_index.planes(sample, labels_np)
        return image, target

    def _event_selection(self, event_path, timestamps, t0, t1):
        """Find the inclusive window, keeping source order for out-of-order events."""
        # Each worker keeps only two timestamps per block, never an open H5 handle.
        if event_path not in self._event_bounds:
            ts = timestamps[:]
            starts = np.arange(0, len(ts), EVENT_BLOCK_SIZE)
            self._event_bounds[event_path] = (
                np.minimum.reduceat(ts, starts),
                np.maximum.reduceat(ts, starts),
            )
        lower, upper = self._event_bounds[event_path]
        blocks = np.flatnonzero((lower <= t1) & (upper >= t0))
        if not len(blocks):
            return slice(0, 0)

        start = int(blocks[0]) * EVENT_BLOCK_SIZE
        stop = (int(blocks[-1]) + 1) * EVENT_BLOCK_SIZE
        ts = timestamps[start:stop]
        indices = np.flatnonzero((ts >= t0) & (ts <= t1))
        if not len(indices):
            return slice(0, 0)
        if indices[-1] - indices[0] + 1 == len(indices):
            return slice(start + indices[0], start + indices[-1] + 1)
        return start + indices

    def _load_events_window(self, event_path: str, t0: int, t1: int) -> Dict[str, np.ndarray]:
        with h5py.File(event_path, "r") as f:
            selection = self._event_selection(event_path, f["event_timestamp"], t0, t1)
            return {
                "t": f["event_timestamp"][selection].astype(np.int64),
                "x": f["x"][selection].astype(np.float32),
                "y": f["y"][selection].astype(np.float32),
                "p": f["polarity"][selection].astype(np.int64),
            }

    def _events_to_tensor(self, events: Dict[str, np.ndarray], t0: int, t1: int) -> torch.Tensor:
        frames = np.zeros((self.T, 2, self.input_h, self.input_w), dtype=np.float32)

        if len(events["t"]) == 0:
            return torch.from_numpy(frames)

        # Original DAVIS346 resolution from inspect/paper: W=346, H=260.
        orig_w, orig_h = 346.0, 260.0

        x = np.clip((events["x"] / orig_w) * self.input_w, 0, self.input_w - 1).astype(np.int64)
        y = np.clip((events["y"] / orig_h) * self.input_h, 0, self.input_h - 1).astype(np.int64)
        p = np.clip(events["p"], 0, 1).astype(np.int64)

        denom = max(t1 - t0, 1)
        tb = ((events["t"] - t0) / denom * self.T).astype(np.int64)
        tb = np.clip(tb, 0, self.T - 1)

        np.add.at(frames, (tb, p, y, x), 1.0)

        # Binary spikes are safer for a first SNN baseline.
        frames = (frames > 0).astype(np.float32)

        return torch.from_numpy(frames)

    def _labels_to_target(self, active: np.ndarray):
        boxes = []
        labels = []

        scale_x = self.input_w / 346.0
        scale_y = self.input_h / 260.0

        for row in active:
            cls = int(row[1])
            x, y, w, h = row[2], row[3], row[4], row[5]

            x1 = x * scale_x
            y1 = y * scale_y
            x2 = (x + w) * scale_x
            y2 = (y + h) * scale_y

            # Clip boxes. Some labels may exceed sensor boundary.
            x1 = float(np.clip(x1, 0, self.input_w - 1))
            y1 = float(np.clip(y1, 0, self.input_h - 1))
            x2 = float(np.clip(x2, 0, self.input_w - 1))
            y2 = float(np.clip(y2, 0, self.input_h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(cls)

        if len(boxes) == 0:
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long),
            )

        return (
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )


class EVCivilCumulativeDetectionDataset(EVCivilDetectionDataset):
    """Event dataset encoding leaky membrane potential as thresholded spikes."""

    decay = 0.3
    event_weight = 0.8
    v_th = 1.0

    def _events_to_tensor(self, events: Dict[str, np.ndarray], t0: int, t1: int) -> torch.Tensor:
        stimuli = np.zeros((self.T, 2, self.input_h, self.input_w), dtype=np.float32)

        if len(events["t"]) == 0:
            return torch.from_numpy(stimuli)

        orig_w, orig_h = 346.0, 260.0
        x = np.clip((events["x"] / orig_w) * self.input_w, 0, self.input_w - 1).astype(np.int64)
        y = np.clip((events["y"] / orig_h) * self.input_h, 0, self.input_h - 1).astype(np.int64)
        p = np.clip(events["p"], 0, 1).astype(np.int64)

        denom = max(t1 - t0, 1)
        tb = ((events["t"] - t0) / denom * self.T).astype(np.int64)
        tb = np.clip(tb, 0, self.T - 1)

        np.add.at(stimuli, (tb, p, y, x), self.event_weight)

        membrane_potential = np.zeros_like(stimuli)
        if self.T > 0:
            membrane_potential[0] = stimuli[0]
        for time_bin in range(1, self.T):
            membrane_potential[time_bin] = (
                self.decay * membrane_potential[time_bin - 1] + stimuli[time_bin]
            )

        spikes = (membrane_potential > self.v_th).astype(np.float32)
        return torch.from_numpy(spikes)


class EVCivilCumulativeDetectionDatasetV2(EVCivilDetectionDataset):
    """Cumulative events with time-based decay.

    The default tau_ms reproduces decay=0.3 for a 60 ms window with T=16.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        train_ratio: float = 0.8,
        T: int = 16,
        input_size: Tuple[int, int] = (256, 256),
        window_ms: float = 30.0,
        use_field: bool = True,
        use_lab: bool = True,
        seed: int = 2021,
        min_boxes: int = 1,
        verbose: bool = True,
        max_samples=None,
        max_sequences=None,
        tau_ms: float = 3.112,
        event_weight: float = 0.8,
        v_th: float = 1.0,
    ):
        if not np.isfinite(tau_ms) or tau_ms <= 0:
            raise ValueError(f"tau_ms must be a positive finite number, got {tau_ms}")
        if not np.isfinite(event_weight) or event_weight < 0:
            raise ValueError(
                f"event_weight must be a non-negative finite number, got {event_weight}"
            )
        if not np.isfinite(v_th) or v_th <= 0:
            raise ValueError(f"v_th must be a positive finite number, got {v_th}")
        if int(T) <= 0:
            raise ValueError(f"T must be a positive integer, got {T}")

        super().__init__(
            root=root,
            split=split,
            train_ratio=train_ratio,
            T=T,
            input_size=input_size,
            window_ms=window_ms,
            use_field=use_field,
            use_lab=use_lab,
            seed=seed,
            min_boxes=min_boxes,
            verbose=verbose,
            max_samples=max_samples,
            max_sequences=max_sequences,
        )
        self.tau_ms = float(tau_ms)
        self.event_weight = float(event_weight)
        self.v_th = float(v_th)

    def _events_to_tensor(self, events: Dict[str, np.ndarray], t0: int, t1: int) -> torch.Tensor:
        stimuli = np.zeros((self.T, 2, self.input_h, self.input_w), dtype=np.float32)

        if len(events["t"]) == 0:
            return torch.from_numpy(stimuli)

        orig_w, orig_h = 346.0, 260.0
        x = np.clip((events["x"] / orig_w) * self.input_w, 0, self.input_w - 1).astype(np.int64)
        y = np.clip((events["y"] / orig_h) * self.input_h, 0, self.input_h - 1).astype(np.int64)
        p = np.clip(events["p"], 0, 1).astype(np.int64)

        denom = max(t1 - t0, 1)
        tb = ((events["t"] - t0) / denom * self.T).astype(np.int64)
        tb = np.clip(tb, 0, self.T - 1)

        np.add.at(stimuli, (tb, p, y, x), self.event_weight)

        delta_t_ms = denom / (1000.0 * self.T)
        decay = float(np.exp(-delta_t_ms / self.tau_ms))

        membrane_potential = np.zeros_like(stimuli)
        membrane_potential[0] = stimuli[0]
        for time_bin in range(1, self.T):
            membrane_potential[time_bin] = (
                decay * membrane_potential[time_bin - 1] + stimuli[time_bin]
            )

        spikes = (membrane_potential > self.v_th).astype(np.float32)
        return torch.from_numpy(spikes)


class EVCivilRawEventDetectionDataset(EVCivilDetectionDataset):
    """Event dataset returning binned event counts before leaky integration."""

    def _events_to_tensor(self, events: Dict[str, np.ndarray], t0: int, t1: int) -> torch.Tensor:
        counts = np.zeros((self.T, 2, self.input_h, self.input_w), dtype=np.float32)

        if len(events["t"]) == 0:
            return torch.from_numpy(counts)

        orig_w, orig_h = 346.0, 260.0
        x = np.clip((events["x"] / orig_w) * self.input_w, 0, self.input_w - 1).astype(np.int64)
        y = np.clip((events["y"] / orig_h) * self.input_h, 0, self.input_h - 1).astype(np.int64)
        p = np.clip(events["p"], 0, 1).astype(np.int64)

        denom = max(t1 - t0, 1)
        tb = ((events["t"] - t0) / denom * self.T).astype(np.int64)
        tb = np.clip(tb, 0, self.T - 1)

        np.add.at(counts, (tb, p, y, x), 1.0)
        return torch.from_numpy(counts)


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    targets = list(targets)
    return images, targets
