"""Portable, checksum-verified ev-CIVIL W60/T16 binary windows."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

from evcivil_dataset import EVCivilDetectionDataset


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_domains(root):
    result = {}
    for name in ("Field_dataset", "Laboratory_dataset"):
        direct = root / name
        candidates = [direct] if direct.is_dir() else sorted(
            path for path in root.rglob(name) if path.is_dir())
        if len(candidates) != 1:
            raise ValueError(f"Expected one {name} under {root}, found {candidates}")
        result[name] = candidates[0]
    return result


def binary_indices(handle, timestamp, times, order):
    start = timestamp - 60000
    lo = np.searchsorted(times, max(0, start), side="left")
    hi = np.searchsorted(times, timestamp, side="right")
    bins = np.searchsorted(np.linspace(start, timestamp, 17)[1:-1], times[lo:hi], side="right")
    if order is None:
        polarity, y, x = (handle[k][lo:hi] for k in ("polarity", "y", "x"))
    else:
        polarity, y, x = (values[lo:hi] for values in order)
    y = np.minimum((y * (256.0 / 260)).astype(np.int64), 255)
    x = np.minimum((x * (256.0 / 346)).astype(np.int64), 255)
    return torch.from_numpy(np.unique(((bins * 2 + polarity) * 256 + y) * 256 + x).astype(np.int32))


class BinaryWindows(torch.utils.data.Dataset):
    def __init__(self, rows, records, domains, cohort_hash):
        self.items = [None] * len(rows)
        groups = defaultdict(list)
        for i, (record, ts, target_hash) in enumerate(rows):
            groups[record].append((i, ts, target_hash))
        transform = EVCivilDetectionDataset.__new__(EVCivilDetectionDataset)
        transform.input_h = transform.input_w = 256
        for record, samples in groups.items():
            entry = records[record]
            rel = Path(entry["label"])
            if ".." in rel.parts or rel.parts[0] not in domains:
                raise ValueError(f"Invalid recording path {rel}")
            labels = domains[rel.parts[0]].joinpath(*rel.parts[1:])
            events = labels.with_name(labels.name.removesuffix("_label.npy") + "_events.h5")
            for path, key in ((labels, "label_sha256"), (events, "event_sha256")):
                if file_digest(path) != entry[key]:
                    raise ValueError(f"Checksum mismatch: {path}")
            annotations = np.load(labels, allow_pickle=False)
            with h5py.File(events) as h:
                times = h["event_timestamp"][:]
                fields = None
                if np.any(times[1:] < times[:-1]):
                    order = times.argsort(kind="stable")
                    times = times[order]
                    fields = tuple(h[k][:][order] for k in ("polarity", "y", "x"))
                for i, ts, target_hash in samples:
                    boxes, classes = transform._labels_to_target(annotations[annotations[:, 0] == ts])
                    if digest([boxes.tolist(), classes.tolist()]) != target_hash:
                        raise ValueError(f"Ground truth mismatch: {record} at {ts}")
                    target = dict(boxes=boxes, labels=classes, id=f"{rel.as_posix()}:{ts}")
                    self.items[i] = binary_indices(h, ts, times, fields), target
        ids = [item[1]["id"] for item in self.items]
        if len(set(ids)) != len(ids) or digest(list(zip(ids, (r[2] for r in rows)))) != cohort_hash:
            raise ValueError("Ordered window IDs or target hashes differ from the reference cohort")
        self.ids = ids

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        indices, target = self.items[i]
        x = torch.zeros(16, 2, 256, 256)
        x.view(-1)[indices.long()] = 1
        return x, target


def load_splits(manifest, root):
    domains = find_domains(root)
    data = json.loads(manifest.read_bytes())
    split_records = {k: {r[0] for r in rows} for k, rows in data["splits"].items()}
    if split_records["train"] & split_records["val"]:
        raise ValueError("Overlapping validation recordings")
    result = []
    for split, size, recordings in (("train", 1024, 128), ("val", 192, 24)):
        if len(data["splits"][split]) != size or len(split_records[split]) != recordings:
            raise ValueError(f"Unexpected {split} size")
        result.append(BinaryWindows(data["splits"][split], data["records"], domains,
                                    data["cohort_hashes"][split]))
    return result
