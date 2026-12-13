"""Centered ev-CIVIL windows and train-only, matched-positive LIF2 weighting."""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

import evcivil_loss_convergence as bench
from convergence_data import digest, file_digest, find_domains
from evcivil_dataset import EVCivilRawEventDetectionDataset


def box_regions(target):
    for x0, y0, x1, y1 in target["boxes"].tolist():
        yield (slice(math.floor(y0), math.ceil(y1)), slice(math.floor(x0), math.ceil(x1)))


class CenteredWindows:
    """Reuse audited centers, then rebuild raw counts and all in-window labels as in LIF2."""

    @classmethod
    def build(cls, rows, records, domains, windows):
        loader = EVCivilRawEventDetectionDataset.__new__(EVCivilRawEventDetectionDataset)
        loader.input_h = loader.input_w = 256
        loader.T = 16
        half = max(windows) * 500
        groups = defaultdict(list)
        for i, (record, ts, target_hash) in enumerate(rows):
            groups[record].append((i, ts, target_hash))
        datasets = {ms: cls() for ms in windows}
        for dataset in datasets.values():
            dataset.items = [None] * len(rows)
        for number, (record, samples) in enumerate(groups.items(), 1):
            info = records[record]
            rel = Path(info["label"])
            if ".." in rel.parts or rel.parts[0] not in domains:
                raise ValueError(f"Invalid label path {rel}")
            lab = domains[rel.parts[0]].joinpath(*rel.parts[1:])
            ev = lab.with_name(lab.name.removesuffix("_label.npy") + "_events.h5")
            for file, key in ((ev, "event_sha256"), (lab, "label_sha256")):
                if file_digest(file) != info[key]:
                    raise ValueError(f"Checksum mismatch: {file}")
            annotations = np.load(lab, allow_pickle=False)
            with h5py.File(ev) as h:
                times = h["event_timestamp"][:]
                fields = h
                if np.any(times[1:] < times[:-1]):
                    order = times.argsort(kind="stable")
                    times = times[order]
                    fields = {k: h[k][:][order] for k in ("x", "y", "polarity")}
                for i, ts, target_hash in samples:
                    center = loader._labels_to_target(annotations[annotations[:, 0] == ts])
                    if digest([v.tolist() for v in center]) != target_hash:
                        raise ValueError(f"Center label mismatch: {record} at {ts}")
                    left, right = ts - half, ts + half
                    start = np.searchsorted(times, left, side="left")
                    stop = np.searchsorted(times, right, side="right")
                    events = dict(t=times[start:stop].astype(np.int64),
                                  x=fields["x"][start:stop].astype(np.float32),
                                  y=fields["y"][start:stop].astype(np.float32),
                                  p=fields["polarity"][start:stop].astype(np.int64))
                    for ms, dataset in datasets.items():
                        dataset.items[i] = cls.make_item(loader, events, annotations, record, ts, ms)
            if number % 32 == 0 or number == len(groups):
                print(f"Verified and loaded {number}/{len(groups)} recordings", flush=True)
        for dataset in datasets.values():
            dataset.summarize(len(groups))
        return datasets

    @staticmethod
    def make_item(loader, events, annotations, record, ts, ms):
        left, right = ts - ms * 500, ts + ms * 500
        select = (annotations[:, 0] >= left) & (annotations[:, 0] <= right)
        boxes, labels = loader._labels_to_target(annotations[select])
        start = np.searchsorted(events["t"], left, side="left")
        stop = np.searchsorted(events["t"], right, side="right")
        raw = loader._events_to_tensor({k: v[start:stop] for k, v in events.items()}, left, right)
        target = dict(boxes=boxes, labels=labels, id=f"{record}:{ts}")
        target["density"] = [float(raw[..., y, x].mean()) for y, x in box_regions(target)]
        idx = raw.flatten().nonzero().flatten()
        values = raw.flatten()[idx]
        if int(values.sum()) != stop - start:
            raise ValueError(f"Event count changed: {record} at {ts}")
        return idx, values, target

    def summarize(self, recordings):
        fingerprint = hashlib.sha256()
        for i, (idx, values, t) in enumerate(self.items):
            fingerprint.update(digest([i, t["id"], t["boxes"].tolist(), t["labels"].tolist()]).encode())
            fingerprint.update(idx.numpy().tobytes())
            fingerprint.update(values.numpy().tobytes())
        self.ids = [target["id"] for _, _, target in self.items]
        if len(set(self.ids)) != len(self):
            raise ValueError("Duplicate annotation centers")
        self.stats = dict(sha256=fingerprint.hexdigest(), windows=len(self), recordings=recordings,
                          boxes=sum(len(t["boxes"]) for _, _, t in self.items),
                          events=sum(int(v.sum()) for _, v, _ in self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        idx, values, target = self.items[index]
        raw = torch.zeros(16, 2, 256, 256)
        raw.view(-1)[idx] = values
        return raw, target


def load_data(root, windows, train_size, val_size):
    manifest = json.loads(bench.MANIFEST.read_bytes())
    domains = find_domains(root)
    splits = manifest["splits"]
    if {r[0] for r in splits["train"]} & {r[0] for r in splits["val"]}:
        raise ValueError("Train and validation recordings must be disjoint")
    if not (0 < train_size <= len(splits["train"]) and 0 < val_size <= len(splits["val"])):
        raise ValueError("Requested size outside manifest")
    return [CenteredWindows.build(splits[name][:size], manifest["records"], domains, windows)
            for name, size in (("train", train_size), ("val", val_size))]


def fit_density(train):
    """Midrank percentiles fitted exclusively on nonempty training boxes."""
    values = np.sort([d for _, _, t in train.items for d in t["density"] if d > 0])
    if not len(values):
        raise ValueError("No training events inside boxes")
    for _, _, target in train.items:
        d = np.asarray(target["density"])
        rank = (values.searchsorted(d) + values.searchsorted(d, side="right")) / (2 * len(values))
        target["priority"] = np.where(d > 0, 1 - rank, -1).tolist()


@torch.no_grad()
def retention_priority(raw, encoded, targets):
    """Use this forward's LIF2 spikes. A negative priority means neutral weight."""
    priorities = []
    for counts, spikes, target in zip(raw, encoded, targets, strict=True):
        values = []
        for y, x in box_regions(target):
            region = counts[..., y, x]
            kept = (region * spikes[..., y, x]).sum()
            values.append(torch.where(kept > 0, 1 - kept / region.sum().clamp_min(1), -1.))
        priorities.append(torch.stack(values) if values else counts.new_empty(0))
    return priorities


def balanced_weights(priority):
    """Center and scale valid matched anchors over the whole minibatch."""
    weights = torch.ones_like(priority)
    valid = priority >= 0
    values = priority[valid]
    if values.numel():
        z = values - values.mean()
        avg, peak = z.abs().mean(), z.abs().max()
        scale = torch.minimum(.1 / avg.clamp_min(1e-8), .5 / peak.clamp_min(1e-8))
        weights[valid] = 1 + torch.where(avg > 1e-8, z * scale, 0.)
    return weights


class BoxObjectness(torch.nn.Module):
    """Apply priorities only after SimOTA has selected the GT for each foreground anchor."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.matches = {}
        self.targets = None
        self.priorities = None
        self.positive = self.changed = 0
        self.total_delta = 0.

    def encode(self, module, inputs, output):
        self.matches.clear()
        if self.arm == "retention":
            self.priorities = retention_priority(inputs[0], output, self.targets)
        else:
            self.priorities = [output.new_tensor(t["priority"]) for t in self.targets]

    def forward(self, logits, labels):
        priority = logits.new_full((len(self.priorities), logits.numel() // len(self.priorities)), -1.)
        foreground = torch.zeros_like(priority, dtype=torch.bool)
        for image, (mask, matched) in self.matches.items():
            foreground[image] = mask
            priority[image, mask] = self.priorities[image][matched]
        if not torch.equal(foreground.reshape_as(labels), labels.bool()):
            raise ValueError("SimOTA and objectness foreground differ")
        weights = balanced_weights(priority)
        delta = (weights - 1).abs()
        self.positive += int(foreground.sum())
        self.changed += int((delta > 1e-6).sum())
        self.total_delta += float(delta.sum())
        return F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights.view_as(labels)


@contextmanager
def box_weighting(model, arm):
    """Scope the assignment observer to training, leaving existing W60 sources intact."""
    if arm not in ("density", "retention"):
        yield None
        return
    head = model.head
    if head.objectness_loss is not None or "get_assignments" in vars(head):
        raise ValueError("Expected the original YOLOX objective and assignment method")
    objective = BoxObjectness(arm)
    original = head.get_assignments

    def collect(batch_idx, *args, **kwargs):
        result = original(batch_idx, *args, **kwargs)
        objective.matches[batch_idx] = result[1], result[3]
        return result

    hook = model.event_encoder.register_forward_hook(objective.encode)
    head.get_assignments = collect
    head.objectness_loss = objective
    try:
        yield objective
    finally:
        hook.remove()
        del head.get_assignments
        head.objectness_loss = None
