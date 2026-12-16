"""Count-preserving fixed and equal-event views of the original causal W60 cohort."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

import evcivil_loss_convergence as bench
from adaptive_windows import PIXELS, STEPS, event_bins
from convergence_data import digest, file_digest, find_domains
from evcivil_dataset import EVCivilDetectionDataset


# Hash of (window ID, nonzero indices) from the paired binary W60 protocol.
# We preserve those positions AND feed their multiplicities to the new encoder.
REFERENCE_SUPPORT = {
    "fixed": {
        "train": "219e7be002b1765712792dc34892465aa070f8561a237129b0ad3f11af88ff0c",
        "val": "cedf291059e2bfb07349b178a8c9296f242ab8086d0e28b8d665ef537344ea35",
    },
    "adaptive": {
        "train": "a2de5c7371d9fcc849e43ed54b899264f7316e662d7ed67f99936fe2fc086567",
        "val": "1b0047abe4e54389339de6b609271a5f0f0c408e10fa3a3f3286c18c2fa86187",
    },
}


def sparse_counts(bins, pixels):
    indices, counts = np.unique(bins * (2 * PIXELS) + pixels, return_counts=True)
    return torch.from_numpy(indices.astype(np.int32)), torch.from_numpy(counts.astype(np.float32))


def count_views(fields, times, timestamp):
    start = timestamp - 60000
    lo = np.searchsorted(times, max(0, start), side="left")
    hi = np.searchsorted(times, timestamp, side="right")
    t = times[lo:hi]
    p = fields["polarity"][lo:hi].astype(np.int64)
    y = np.minimum((fields["y"][lo:hi] * (256. / 260)).astype(np.int64), 255)
    x = np.minimum((fields["x"][lo:hi] * (256. / 346)).astype(np.int64), 255)
    pixels = p * PIXELS + y * 256 + x
    fixed = np.searchsorted(np.linspace(start, timestamp, STEPS+1)[1:-1], t, side="right")
    views = {"fixed": sparse_counts(fixed, pixels), "adaptive": sparse_counts(event_bins(t), pixels)}
    if any(int(values.double().sum()) != len(t) for _, values in views.values()):
        raise ValueError(f"Lost events at timestamp {timestamp}")
    return views


class CountWindows(torch.utils.data.Dataset):
    def __init__(self, items, name, split, smoke):
        self.items = items
        self.ids = [target["id"] for _, _, target in items]
        support, raw = hashlib.sha256(), hashlib.sha256()
        events = occupied = 0
        for idx, counts, target in items:
            for hasher in (support, raw):
                hasher.update(target["id"].encode())
                hasher.update(idx.numpy().tobytes())
            raw.update(counts.numpy().tobytes())
            events += int(counts.double().sum())
            occupied += len(idx)
        if not smoke and support.hexdigest() != REFERENCE_SUPPORT[name][split]:
            raise ValueError(f"Changed W60 support or sample order for {name} {split}")
        self.stats = dict(windows=len(self), events=events, occupied=occupied,
                          density=occupied / (len(self) * STEPS * 2 * PIXELS),
                          support_sha256=support.hexdigest(), sha256=raw.hexdigest())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        indices, counts, target = self.items[i]
        x = torch.zeros(STEPS, 2, 256, 256)
        x.view(-1)[indices.long()] = counts
        return x, target


def load_views(root, smoke=False):
    manifest = json.loads(bench.MANIFEST.read_bytes())
    domains = find_domains(root)
    splits = manifest["splits"]
    if {r[0] for r in splits["train"]} & {r[0] for r in splits["val"]}:
        raise ValueError("Overlapping train and validation recordings")
    transform = EVCivilDetectionDataset.__new__(EVCivilDetectionDataset)
    transform.input_h = transform.input_w = 256
    result = {name: [] for name in REFERENCE_SUPPORT}
    for split, size, recordings, tiny in (("train", 1024, 128, 8), ("val", 192, 24, 4)):
        rows = splits[split]
        if len(rows) != size or len({row[0] for row in rows}) != recordings:
            raise ValueError(f"Unexpected size for {split}")
        if smoke:
            rows = rows[:tiny]
        groups = defaultdict(list)
        for i, (record, ts, target_hash) in enumerate(rows):
            groups[record].append((i, ts, target_hash))
        items = {key: [None] * len(rows) for key in result}
        for number, (record, samples) in enumerate(groups.items(), 1):
            entry = manifest["records"][record]
            rel = Path(entry["label"])
            if ".." in rel.parts or rel.parts[0] not in domains:
                raise ValueError(f"Invalid path {rel}")
            labels = domains[rel.parts[0]].joinpath(*rel.parts[1:])
            events = labels.with_name(labels.name.removesuffix("_label.npy") + "_events.h5")
            for path, key in ((labels, "label_sha256"), (events, "event_sha256")):
                if file_digest(path) != entry[key]:
                    raise ValueError(f"Checksum mismatch: {path}")
            annotations = np.load(labels, allow_pickle=False)
            with h5py.File(events) as h:
                times = h["event_timestamp"][:]
                fields = h
                if np.any(times[1:] < times[:-1]):
                    order = times.argsort(kind="stable")
                    times = times[order]
                    fields = {k: h[k][:][order] for k in ("polarity", "y", "x")}
                for i, ts, gt_hash in samples:
                    boxes, classes = transform._labels_to_target(annotations[annotations[:, 0] == ts])
                    if digest([boxes.tolist(), classes.tolist()]) != gt_hash:
                        raise ValueError(f"Ground truth mismatch: {record} at {ts}")
                    target = dict(boxes=boxes, labels=classes, id=f"{rel.as_posix()}:{ts}")
                    for key, (idx, values) in count_views(fields, times, ts).items():
                        items[key][i] = idx, values, target
            if number % 32 == 0 or number == len(groups):
                print(f"{split}: verified and binned {number}/{len(groups)} recordings", flush=True)
        for name in result:
            dataset = CountWindows(items[name], name, split, smoke)
            keys = [(identifier, row[2]) for identifier, row in zip(dataset.ids, rows, strict=True)]
            if not smoke and digest(keys) != manifest["cohort_hashes"][split]:
                raise ValueError(f"Changed window/target pairing: {name} {split}")
            result[name].append(dataset)
    return result
