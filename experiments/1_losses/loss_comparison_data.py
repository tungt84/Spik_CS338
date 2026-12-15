"""Fixed E00 inputs, immutable sparse cache and train-only GT priorities."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

import evcivil_loss_convergence as bench
from convergence_data import digest, file_digest, find_domains
from convergence_metrics import CLASS_NAMES
from evcivil_dataset import EVCivilDetectionDataset
from evcivil_spike_efficiency import save_state
from leaky_windows import count_views, load_views
from loss_comparison_field import lighting


def read(path):
    return json.loads(path.read_bytes())


def e00(counts):
    v = torch.zeros_like(counts[0])
    spikes = []
    for c in counts:
        v = .3 * v + .8 * c
        spikes.append(v > 1.)
    return torch.stack(spikes)


def signals(counts, spikes, boxes):
    result = []
    height, width = counts.shape[-2:]
    for x0, y0, x1, y1 in boxes.tolist():
        left, top = max(0, math.floor(x0)), max(0, math.floor(y0))
        right, bottom = min(width, math.ceil(x1)), min(height, math.ceil(y1))
        if right <= left or bottom <= top:
            raise ValueError("Filter zero-area GT before computing priorities")
        region = counts[..., top:bottom, left:right]
        active = spikes[..., top:bottom, left:right]
        n, k = int(region.sum()), int((region * active).sum())
        result.append(dict(A=(right-left)*(bottom-top), N=n, K=k,
                           density=n/region.numel(), retention=k/n if n else None))
    return result


def fit_train(targets):
    table, hist, cut = [], {}, {}
    for cls, name in enumerate(CLASS_NAMES):
        rows = [(s, t["record"]) for t in targets
                for s, label in zip(t["signals"], t["labels"].tolist(), strict=True) if label == cls]
        values = [s["retention"] for s, _ in rows if s["N"]]
        table.extend(s["density"] for s, _ in rows if s["N"])
        cut[name] = float(np.median(values)) if values else None
        hist[name] = dict(boxes=len(rows), recordings=len({rid for _, rid in rows}),
                          contributing_recordings=len({rid for s, rid in rows if s["K"]}),
                          no_events=sum(s["N"] == 0 for s, _ in rows),
                          lost=sum(s["N"] > 0 and not s["K"] for s, _ in rows),
                          neutral_R=sum(not s["K"] for s, _ in rows) / max(1, len(rows)),
                          neutral_D=sum(not s["N"] for s, _ in rows) / max(1, len(rows)),
                          distinct=len(set(values)), bins_0_to_1=np.histogram(values, 10, (0, 1))[0].tolist())
    if not table:
        raise ValueError("No eligible density values in train")
    return dict(sorted_density=sorted(table), retention_median=cut, histogram=hist)


def attach(target, fit):
    table = np.asarray(fit["sorted_density"])
    for signal in target["signals"]:
        d = signal["density"]
        rank = (table.searchsorted(d) + table.searchsorted(d, side="right")) / (2*len(table))
        signal["D"] = float(1-rank) if signal["N"] else -1.
        signal["R"] = 1-signal["retention"] if signal["K"] else -1.


def encoded(raw, truth, record, light):
    spikes = e00(raw)
    target = dict(**truth, record=record, lighting=light)
    target["signals"] = signals(raw, spikes, target["boxes"])
    indices = spikes.view(-1).nonzero().flatten().int()
    return indices, target


def describe(items):
    h = hashlib.sha256()
    for indices, t in items:
        h.update(t["id"].encode())
        h.update(indices.numpy().tobytes())
        h.update(digest([t["boxes"].tolist(), t["labels"].tolist(), t["signals"], t["record"], t["lighting"]]).encode())
    ids = [t["id"] for _, t in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated window")
    return dict(sha256=h.hexdigest(), windows=len(items), recordings=len({t["record"] for _, t in items}),
                active=sum(len(idx) for idx, _ in items), ids_hash=digest(ids))


class Windows:
    def __init__(self, items, expected):
        self.items = items
        self.ids = [t["id"] for _, t in items]
        self.stats = describe(items)
        if self.stats != expected:
            raise ValueError("E00 tensor, target, priorities or window order changed")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        idx, t = self.items[index]
        x = torch.zeros(16, 2, 256, 256)
        x.view(-1)[idx.long()] = 1.
        return x, t


def build_cache(data, folder, smoke=False):
    manifest = read(bench.MANIFEST)
    # Only the verified causal equal-time count view is passed to E00.
    train, val = load_views(data, smoke)["fixed"]
    cache = {}
    for name, split in (("train",train), ("val",val)):
        rows = manifest["splits"][name][:len(split)]
        items = []
        for i, (record, ts, _) in enumerate(rows):
            raw, t = split[i]
            label = manifest["records"][record]["label"]
            if t["id"] != f"{label}:{ts}":
                raise ValueError("Window order mismatch")
            items.append(encoded(raw, t, record, lighting(label)))
        if name == "train":
            fit = fit_train([t for _, t in items])
            for _, target in items:
                attach(target, fit)
            bench.write_json(folder/"train_fit.json", fit)
        cache[name] = describe(items)
        cache[name]["counts"] = split.stats["sha256"]
        save_state(folder/(name+".pt"), items)
        print(name, cache[name], flush=True)
    info = dict(splits=cache, train_fit=digest(fit), manifest=digest(manifest), smoke=smoke,
                data_source=source_id())
    bench.write_json(folder/"cache.json", info)
    return info


def source_id():
    paths = [Path(__file__), Path(__file__).with_name("leaky_windows.py"), bench.ROOT/"evcivil_dataset.py"]
    return digest([p.read_text(encoding="utf8") for p in paths])


def cached(folder, info, split):
    if digest(read(bench.MANIFEST)) != info["manifest"] or info["data_source"] != source_id():
        raise ValueError("Manifest or E00 source changed")
    if digest(read(folder/"train_fit.json")) != info["train_fit"]:
        raise ValueError("Train-only density/retention fit changed")
    expected = dict(info["splits"][split])
    expected.pop("counts")
    items = torch.load(folder/(split+".pt"), map_location="cpu", weights_only=True)
    return Windows(items, expected)


def load_field(data, manifest):
    """Called only after checkpoint selection has been sealed."""
    domains = find_domains(data)
    groups = defaultdict(list)
    items = [None] * len(manifest["rows"])
    transform = EVCivilDetectionDataset.__new__(EVCivilDetectionDataset)
    transform.input_h = transform.input_w = 256
    for i, (rec, ts, target_hash) in enumerate(manifest["rows"]):
        groups[rec].append((i, ts, target_hash))
    for rec, entries in groups.items():
        info = manifest["records"][rec]
        rel = Path(info["label"])
        if ".." in rel.parts or rel.parts[0] != "Field_dataset":
            raise ValueError("Invalid Field path")
        labels = domains["Field_dataset"].joinpath(*rel.parts[1:])
        ev = labels.with_name(labels.name.removesuffix("_label.npy")+"_events.h5")
        if file_digest(ev) != info["event_sha256"] or file_digest(labels) != info["label_sha256"]:
            raise ValueError(f"Changed Field recording {rec}")
        annotations = np.load(labels, allow_pickle=False)
        with h5py.File(ev) as h:
            times = h["event_timestamp"][:]
            fields = h
            if np.any(times[1:] < times[:-1]):
                order = times.argsort(kind="stable")
                times = times[order]
                fields = {k:h[k][:][order] for k in ("polarity","x","y")}
            for i, ts, target_hash in entries:
                boxes, labels_ = transform._labels_to_target(annotations[annotations[:,0] == ts])
                if digest([boxes.tolist(),labels_.tolist()]) != target_hash:
                    raise ValueError(f"Changed Field GT: {rec} at {ts}")
                idx, values = count_views(fields, times, ts)["fixed"]
                raw = torch.zeros(16, 2, 256, 256)
                raw.view(-1)[idx.long()] = values
                t = dict(boxes=boxes, labels=labels_, id=f"{rel.as_posix()}:{ts}")
                items[i] = encoded(raw, t, rec, info["lighting"])
    return Windows(items, describe(items))
