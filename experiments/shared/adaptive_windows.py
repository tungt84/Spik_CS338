"""Equal-event time bins for the checksum-verified W60 binary cohort."""
import hashlib
from collections import defaultdict
from copy import copy

import h5py
import numpy as np
import torch

from convergence_data import find_domains


STEPS = 16
PIXELS = 256 * 256


def event_bins(times):
    """Quantize each timestamp's midpoint rank, keeping simultaneous events together."""
    if not len(times):
        return np.empty(0, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    ends = np.r_[starts[1:], len(times)]
    bins = (starts + ends) * STEPS // (2 * len(times))
    return np.repeat(bins, ends - starts)


def adaptive_view(fixed, root):
    """Reuse the exact targets and check the spatial support against the fixed encoding."""
    domains = find_domains(root)
    groups = defaultdict(list)
    for index, identity in enumerate(fixed.ids):
        label, timestamp = identity.rsplit(":", 1)
        domain, relative = label.split("/", 1)
        path = domains[domain] / relative.removesuffix("_label.npy")
        groups[path.with_name(path.name + "_events.h5")].append((index, int(timestamp)))

    adaptive = copy(fixed)
    adaptive.items = [None] * len(fixed)
    for path, windows in groups.items():
        with h5py.File(path) as handle:
            times = handle["event_timestamp"][:]
            fields = {name: handle[name] for name in ("polarity", "y", "x")}
            if np.any(times[1:] < times[:-1]):
                order = times.argsort(kind="stable")
                times = times[order]
                fields = {name: dataset[:][order] for name, dataset in fields.items()}
            for index, timestamp in windows:
                start = np.searchsorted(times, max(0, timestamp - 60000), side="left")
                end = np.searchsorted(times, timestamp, side="right")
                bins = event_bins(times[start:end])
                y = np.minimum((fields["y"][start:end] * (256.0 / 260)).astype(np.int64), 255)
                x = np.minimum((fields["x"][start:end] * (256.0 / 346)).astype(np.int64), 255)
                pixels = fields["polarity"][start:end].astype(np.int64) * PIXELS + y * 256 + x
                original, target = fixed.items[index]
                if not np.array_equal(np.unique(original.numpy() % (2 * PIXELS)), np.unique(pixels)):
                    raise ValueError(f"Changed polarity or pixel support for {target['id']}")
                indices = np.unique(bins * (2 * PIXELS) + pixels).astype(np.int32)
                adaptive.items[index] = torch.from_numpy(indices), target
    return adaptive


def input_stats(dataset):
    counts = np.stack([np.bincount(x.numpy() // (2 * PIXELS), minlength=STEPS)
                       for x, _ in dataset.items])
    fingerprint = hashlib.sha256()
    for indices, target in dataset.items:
        fingerprint.update(target["id"].encode())
        fingerprint.update(indices.numpy().tobytes())
    return dict(windows=len(dataset), sha256=fingerprint.hexdigest(),
                density=float(counts.mean() / (2 * PIXELS)),
                empty_bin_fraction=float((counts == 0).mean()),
                mean_bin_std=float(counts.std(axis=1).mean()))
