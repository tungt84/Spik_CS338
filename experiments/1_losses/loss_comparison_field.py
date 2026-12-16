"""Pre-training Field census. Only labels, metadata and content fingerprints are used."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np

import evcivil_loss_convergence as bench
from convergence_data import digest, file_digest, find_domains
from evcivil_dataset import EVCivilDetectionDataset

HISTORY = "evcivil-factorial-w60-20261210-080427-517888"
FIELD_SEED = 73013


def normalized(value):
    stem = value.replace("\\", "/").split("/")[-1].casefold()
    stem = stem.removesuffix("_events.h5").removesuffix("_label.npy")
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", stem))


def lighting(label):
    path = label.lower()
    if "night" in path or "tunnel" in path:
        return "low_light"
    if "day" in path:
        return "daylight"
    return "unknown"


def exclusions(root, manifest):
    names, hashes, files = set(), set(), {}
    def visit(item):
        if isinstance(item, dict):
            for k, v in item.items():
                if k in ("id", "recording") and isinstance(v, str) and v.startswith("field/"):
                    names.add(normalized(v))
                if k in ("event_sha256", "label_sha256") and isinstance(v, str):
                    hashes.add(v)
                if k == "event_hashes" and isinstance(v, list):
                    hashes.update(v)
                visit(v)
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, str) and item.lower().endswith(("_events.h5", "_label.npy")):
            names.add(normalized(item))
    visit(manifest)
    sources = set()
    for pattern in ("*manifest*.json", "*cohort*.json", "prior_recordings.json", "*test*recording*.json"):
        sources.update(p for p in root.rglob(pattern) if "loss-comparison-w60" not in p.parts)
    for p in sorted(sources):
        files[p.relative_to(root).as_posix()] = file_digest(p)
        visit(json.loads(p.read_bytes()))
    return dict(names=sorted(names), content=sorted(hashes), files=files)


def classify(record, names, hashes, sessions):
    reasons = []
    if normalized(record["id"]) in names:
        reasons.append("prior_identity")
    for kind in ("event_sha256", "label_sha256"):
        if record[kind] in hashes:
            reasons.append("prior_" + kind)
    if record.get("session") and record["session"] in sessions:
        reasons.append("prior_session")
    return reasons


def choose(records, seed=FIELD_SEED):
    """Alternate lighting within each class, without replacement of content or session."""
    rng = random.Random(seed)
    selected, used, sessions = [], set(), set()
    for cls in (0, 1):
        pools = defaultdict(list)
        for row in sorted(records, key=lambda x: x["label"]):
            if row["dominant_class"] == cls and not row["excluded"] and row.get("session"):
                pools[row["lighting"]].append(row)
        for pool in pools.values():
            rng.shuffle(pool)
        count = 0
        while count < 16 and any(pools.values()):
            for key in sorted(pools):
                if not pools[key] or count == 16:
                    continue
                row = pools[key].pop()
                content = {row["event_sha256"], row["label_sha256"]}
                if content & used or row["session"] in sessions:
                    row["excluded"].append("duplicate_selected")
                    continue
                used.update(content)
                sessions.add(row["session"])
                selected.append(row)
                count += 1
    return selected


def field_level(enough, prior_ok):
    if enough:
        return "field_independent"
    return "field_reused" if prior_ok else "validation_only"


def sample_new(records, root):
    transform = EVCivilDetectionDataset.__new__(EVCivilDetectionDataset)
    transform.input_w = transform.input_h = 256
    rng = random.Random(FIELD_SEED)
    pools = []
    for row in records:
        annotations = np.load(root.parent / row["label"], allow_pickle=False)
        windows = []
        for ts in np.unique(annotations[:, 0]):
            boxes, labels = transform._labels_to_target(annotations[annotations[:, 0] == ts])
            if len(boxes):
                windows.append([row["id"], int(ts), digest([boxes.tolist(), labels.tolist()])])
        rng.shuffle(windows)
        if not windows:
            return []
        pools.append(windows)
    rows = []
    while len(rows) < 256 and any(pools):
        for group in pools:
            if group and len(rows) < 256:
                rows.append(group.pop())
    return rows


def census(data, folder, history):
    manifest = json.loads(bench.MANIFEST.read_bytes())
    field = find_domains(data)["Field_dataset"]
    excluded = exclusions(history, manifest)
    names = set(excluded["names"])
    hashes = set(excluded["content"])
    # Only explicit acquisition-session IDs can establish session independence.
    sessions_file = data / "recording_sessions.json"
    sessions = json.loads(sessions_file.read_bytes()) if sessions_file.exists() else {}
    candidates = []
    for i, event in enumerate(sorted(field.rglob("*_events.h5")), 1):
        if i % 50 == 0:
            print(f"Field census {i} files", flush=True)
        stem = event.name.removesuffix("_events.h5")
        label = event.with_name(stem + "_label.npy")
        rel = label.relative_to(field.parent).as_posix()
        record = dict(id="field/" + stem.casefold(), label=rel, lighting=lighting(rel),
                      event_sha256=file_digest(event), label_sha256=file_digest(label) if label.exists() else None,
                      session=sessions.get(rel), dominant_class=None, excluded=[])
        try:
            a = np.load(label, allow_pickle=False)
            if a.ndim != 2 or a.shape[1] < 6 or not len(a) or not np.isin(a[:, 1], [0, 1]).all():
                raise ValueError("Invalid annotation schema")
            counts = np.bincount(a[:, 1].astype(int), minlength=2)
            record.update(gt_by_class=counts.tolist(), dominant_class=int(counts.argmax()))
        except (ValueError, OSError) as exc:
            record["excluded"].append(type(exc).__name__)
        candidates.append(record)
    for row in candidates:
        if normalized(row["id"]) in names:
            hashes.update([row["event_sha256"], row["label_sha256"]])
    old_sessions = {r["session"] for r in candidates if r["session"] and classify(r, names, hashes, set())}
    for row in candidates:
        row["excluded"].extend(classify(row, names, hashes, old_sessions))
    counts = Counter(r["dominant_class"] for r in candidates if not r["excluded"])
    selected = choose(candidates)
    missing_sessions = sum(not r.get("session") and not r["excluded"] for r in candidates)
    reasons = []
    for cls, name in enumerate(("Crack", "Spalling")):
        if counts[cls] < 16:
            reasons.append(f"{name}: {counts[cls]}/16 by identity and content")
    if missing_sessions or any(not r["session"] and r["excluded"] for r in candidates):
        reasons.append("Acquisition sessions not fully documented")
    if not (history / "notebook-train" / HISTORY / "prior_recordings.json").is_file():
        reasons.append("Missing exclusion history")
    if len(selected) != 32:
        reasons.append(f"Only {len(selected)} eligible recordings with verified sessions")
    rows = sample_new(selected, field) if not reasons else []
    if not reasons and len(rows) < 256:
        reasons.append("Insufficient valid timestamps")
    current = {k:v for k,v in manifest["records"].items() if any(
        row[0] == k for rows_ in manifest["splits"].values() for row in rows_)}
    current_names = {normalized(r) for r in current}
    current_hash = {entry[k] for entry in current.values() for k in ("event_sha256", "label_sha256")}
    prior = history / "notebook-train" / HISTORY / "manifest.json"
    fallback, error = [], None
    if reasons:
        try:
            old = json.loads(prior.read_bytes())
            fallback = old["records"]["test"]
            rows = [[r["recording"], r["timestamp"], r["target_sha256"]] for r in old["splits"]["test"]]
            if (len(fallback) != 32 or len(rows) != 256 or len({(x[0], x[1]) for x in rows}) != 256
                    or {r["id"] for r in fallback} != {r[0] for r in rows}):
                raise ValueError("Incomplete historical Field manifest")
            by_path = {r["label"]:r for r in candidates}
            for r in fallback:
                if normalized(r["id"]) in current_names:
                    raise ValueError("Train/validation identity overlap")
                for key in ("event_sha256", "label_sha256"):
                    if r[key] in current_hash or by_path[r["label"]][key] != r[key]:
                        raise ValueError(f"Overlap or changed {key}")
                if sessions.get(r["label"]) and sessions[r["label"]] in {
                        sessions.get(v["label"]) for v in current.values()}:
                    raise ValueError("Train/validation acquisition overlap")
            selected = fallback
        except (ValueError, OSError, KeyError) as exc:
            error = str(exc)
            rows, selected = [], []
    level = field_level(not reasons, bool(rows))
    candidates.sort(key=lambda r: r["label"])
    for row in candidates:
        if not row["excluded"] and not row["session"]:
            row["excluded"].append("unknown_session")
    audit = dict(level=level, independent="BLOCKED" if reasons else "eligible", reasons=reasons,
                 historical_error=error, split_seed=FIELD_SEED, eligible_by_content=[counts[0], counts[1]],
                 records={r["id"]:{k:r[k] for k in ("label","event_sha256","label_sha256","lighting","dominant_class")}
                          for r in selected}, rows=rows, exclusion_hash=digest(excluded),
                 candidates_hash=digest(candidates), historical_manifest=file_digest(prior) if prior.exists() else None)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in (("candidates", candidates), ("exclusions", excluded), ("field_manifest", audit)):
        path = folder / (name+".json")
        if path.exists() and json.loads(path.read_bytes()) != content:
            raise ValueError(f"Different audit at {path}. Choose a new run.")
        bench.write_json(path, content)
    print(f"Field: {level}, {reasons}, {len(rows)} samples, historical issue={error}", flush=True)
    return audit
