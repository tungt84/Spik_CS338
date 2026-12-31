"""Join ev-CIVIL V3 targets to native annotation rows using the teacher's split."""

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch


def checked(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def under(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid mask path: {name}")
    return path


def geometry(raw):
    lo = np.maximum(0, np.floor(raw[:, 2:4]))
    hi = np.minimum([346, 260], np.ceil(raw[:, 2:4] + raw[:, 4:6]))
    return np.column_stack((lo, hi)).astype(np.int32)


def check_rows(shard, raw, key):
    if not (
        np.array_equal(shard["ts"], raw[:, 0])
        and np.array_equal(shard["cls"], raw[:, 1])
        and np.array_equal(shard["xyxy"], geometry(raw))
    ):
        raise ValueError(f"Mask row alignment failed for {key}")


def event_sources(manifest):
    """Reject duplicate records before filtering by split or joining mask versions."""
    sources = {}
    records = set()
    for row in manifest["sources"]:
        if row["kind"] != "event":
            continue
        key = row["label"]
        if key in sources or row["record"] in records:
            raise ValueError(f"Duplicate event source: {key}")
        sources[key] = row
        records.add(row["record"])
    return sources


class MaskIndex:
    """V2 fixes eligibility. Only V3 supplies target values. Never use validation masks."""

    def __init__(self, data, split):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.root = Path(data).resolve()
        self.train = split == "train"
        self.v3 = self.root / "evcivil_masks_v3"
        index = json.loads((self.v3 / "index.json").read_bytes())
        schema = json.loads(checked(self.v3 / "schema.json", index["schema"]).read_bytes())
        if schema["shape"] != [260, 346] or schema["schema"] != 1:
            raise ValueError("Expected native DAVIS346 masks")
        traces = checked(self.root / "evcivil_traces_v1/sources.json", schema["trace_index"])
        original = json.loads(traces.read_bytes())
        if original["split_sha"] != index["split"]:
            raise ValueError("Teacher and mask splits differ")
        self.signature = (index["split"], index["schema"], index["teacher"]["sha256"])
        self.sources = event_sources(index)
        self.selected = {}
        requested_split = "train" if self.train else "val"
        for key, row in event_sources(original).items():
            if row["split"] != requested_split:
                continue
            source = self.sources.get(key)
            if source is None or any(
                source[field] != row[field] for field in ("record", "domain", "n", "sha256")
            ):
                raise ValueError(f"Inconsistent source {key}")
            self.selected[key] = row
        self.cache = OrderedDict()
        self.verified = set()

    def __getstate__(self):
        return {**vars(self), "cache": OrderedDict()}

    def sequences(self, use_field, use_lab):
        items = []
        for key, row in self.selected.items():
            if row["domain"] == "field" and not use_field:
                continue
            if row["domain"] == "lab" and not use_lab:
                continue
            record = row["record"]
            items.append({
                "label_path": under(self.root, key),
                "mask_key": key,
                "event_path": under(self.root, record + "_events.h5"),
                "seq_name": Path(record).name,
                "domain": row["domain"],
            })
        return items

    def samples(self, item, window_us, input_size, min_boxes):
        """Use the timestamp of the label as the right edge of a causal window."""
        key = item["mask_key"]
        row = self.selected[key]
        if not item["event_path"].is_file():
            raise FileNotFoundError(item["event_path"])
        labels = np.load(checked(item["label_path"], row["sha256"]), allow_pickle=False)
        if labels.shape != (row["n"], 6) or not np.isfinite(labels).all():
            raise ValueError(f"Invalid labels for {key}")
        if self.train:
            shard = under(self.root / "evcivil_masks_v2", row["file"])
            with np.load(checked(shard, row["masks_sha256"]), allow_pickle=False) as old:
                check_rows(old, labels, key)
                usable = old["flags"] == 0
                if usable.shape != (len(labels),):
                    raise ValueError(f"Invalid eligibility flags for {key}")
        else:
            usable = np.zeros(len(labels), dtype=bool)

        h, w = input_size
        xy = np.column_stack((labels[:, 2:4], labels[:, 2:4] + labels[:, 4:6]))
        xy = xy * np.array([w / 346, h / 260] * 2)
        xy = xy.clip(0, [w - 1, h - 1] * 2).astype(np.float32)
        groups = {}
        for i, (cls, box) in enumerate(zip(labels[:, 1], xy)):
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            # Duplicate boxes share a single detection label. Prefer an eligible original row.
            boxes = groups.setdefault(int(labels[i, 0]), {})
            identity = (int(cls), *box)
            if identity not in boxes or (usable[i] and not usable[boxes[identity]]):
                boxes[identity] = i
        for ts, boxes in sorted(groups.items()):
            if len(boxes) >= min_boxes:
                rows = tuple(boxes.values())
                yield {
                    **item,
                    "timestamp": ts,
                    "t0": ts - window_us,
                    "t1": ts,
                    "rows": rows,
                    "mask_rows": tuple(i for i in rows if usable[i]),
                }

    def planes(self, sample, labels):
        if not self.train:
            raise RuntimeError("Validation must use only events and bounding boxes")
        rows = sample["mask_rows"]
        planes = torch.zeros((len(rows), 2, 260, 346), dtype=torch.uint8)
        if not rows:
            return planes
        key = sample["mask_key"]
        if key not in self.cache:
            spec = self.sources[key]
            path = under(self.v3, spec["file"])
            if key not in self.verified:
                checked(path, spec["masks_sha256"])
            with np.load(path, allow_pickle=False) as shard:
                check_rows(shard, labels, key)
                xy, ptr, soft = shard["xyxy"], shard["ptr"], shard["soft"]
            sizes = np.prod(xy[:, 2:] - xy[:, :2], axis=1)
            if (
                ptr.shape != (len(labels) + 1,)
                or not np.issubdtype(ptr.dtype, np.integer)
                or ptr[0] != 0
                or not np.array_equal(np.diff(ptr), sizes)
                or ptr[-1] != len(soft)
            ):
                raise ValueError(f"Invalid mask offsets for {key}")
            if soft.ndim != 1 or soft.dtype != np.uint8:
                raise ValueError(f"Expected flat uint8 mask data for {key}")
            self.verified.add(key)
            self.cache[key] = xy, ptr, soft
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        xy, ptr, soft = self.cache[key]
        for k, r in enumerate(rows):
            x1, y1, x2, y2 = xy[r]
            crop = soft[ptr[r]:ptr[r + 1]].reshape(y2 - y1, x2 - x1)
            planes[k, 0, y1:y2, x1:x2] = torch.from_numpy(crop)
            planes[k, 1, y1:y2, x1:x2] = 255
        return planes
