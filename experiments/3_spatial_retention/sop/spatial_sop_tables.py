"""Summarize saved Phase 3 backbone counts without loading Torch or the dataset."""
import csv
from io import StringIO
import json
from math import isclose
from statistics import mean


# The original CSVs group the controls differently in the two views.
ARMS = ("BCE", "S", "EQ", "R", "DEN", "SP", "PAD", "H")
LAYER_ORDER = ("BCE", "S", "EQ", "SP", "PAD", "R", "DEN", "H")
PAIR = ("BCE", "EQ")
BATCH = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def reduction(baseline, value):
    return 100 * (1 - value / baseline)


def observation(record, run, results, split, estimator):
    """Bind one set of per-layer counts to its checkpoint and prediction set."""
    arm, seed = run["arm"], run["seed"]
    metrics = results[split]["seeds"][str(seed)][arm]
    windows = results[split]["windows"]
    validation = split == "val"
    key = "latest_sha256" if validation else "sha256"
    label = f"{split}/{arm}/{seed}"
    require(record["protocol"] == results["protocol"] and record["estimator"] == estimator
            and record["checkpoint"] == run[key] and record["images"] == windows
            and record["prediction_digest"] == metrics["prediction_hash"], f"Different evidence for {label}")
    counts = record["counts"]
    layers = counts["layers"]
    require(len(layers) == counts["num_counted_layers"] > 0, f"Missing layers for {label}")
    for name, layer in layers.items():
        require(layer["num_forwards"] * BATCH == windows
                and 0 <= layer["input_nonzero"] <= layer["input_numel"]
                and layer["sops_estimate"] >= 0, f"Invalid counts for {label}/{name}")
    total = sum(layer["sops_estimate"] for layer in layers.values())
    require(total == counts["sops_estimate_total"] > 0
            and total / windows == counts["sops_estimate_per_image"], f"SOP mismatch for {label}")
    row = dict(split=results[split]["split"], arm=arm, seed=seed,
               epoch=run["epochs"] if validation else run["epoch"], windows=windows,
               firing_pct=metrics["firing"] * 100, map50_95_pct=metrics["ap50_95"] * 100,
               SOP_per_window=total / windows,
               dense_MAC_per_window=counts["dense_macs_backbone_estimate_per_image"],
               counted_layers=len(layers))
    return row, layers


def summarize(rows, baseline):
    """Use a ratio of paired means, so each seed contributes equally to each mean."""
    seeds = [r["seed"] for r in rows]
    require(len(set(seeds)) == len(rows) and seeds == [r["seed"] for r in baseline], "Unpaired seeds")
    first = rows[0]
    require(all(r["split"] == first["split"] and r["windows"] == first["windows"]
                for r in rows + baseline), "Mismatched cohorts")
    firing = mean(r["firing_pct"] for r in rows)
    sop = mean(r["SOP_per_window"] for r in rows)
    return dict(split=first["split"], arm=first["arm"], seeds=len(rows), windows=first["windows"],
                firing_pct=firing, firing_reduction_pct=reduction(mean(r["firing_pct"] for r in baseline), firing),
                map50_95_pct=mean(r["map50_95_pct"] for r in rows), SOP_per_window=sop,
                SOP_reduction_pct=reduction(mean(r["SOP_per_window"] for r in baseline), sop))


def layer_rows(summary, samples, baseline):
    windows = summary["windows"]
    rows = []
    for name in samples[0]:
        sop = mean(s[name]["sops_estimate"] for s in samples) / windows
        activity = mean(s[name]["input_nonzero"] for s in samples) / windows
        ref = mean(s[name]["sops_estimate"] for s in baseline) / windows
        rows.append(dict(split=summary["split"], arm=summary["arm"], layer=name,
                         nonzero_per_window=activity, fanout=round(sop / activity) if activity else None,
                         SOP_per_window=sop, SOP_saved_vs_BCE_per_window=ref - sop,
                         reduction_vs_BCE_pct=100 * (ref - sop) / ref if ref else None))
    require(isclose(sum(r["SOP_per_window"] for r in rows), summary["SOP_per_window"], rel_tol=1e-12),
            "Layer averages disagree with total SOPs")
    return rows


def check_csv(path, rows, *, save):
    """Compare an existing export, or write a missing one only during replay."""
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if path.exists():
        require(path.read_bytes() == buffer.getvalue().encode(), f"Conflicting export: {path}")
    elif save:
        with path.open("xb") as stream:
            stream.write(buffer.getvalue().encode())


def show_pairs(rows, averages, emit):
    def fmt(value):
        return f"{value:.2f}".replace(".", ",")

    emit("Validation   BCE (M)   EQ (M)   SOP reduction")
    for base, eq in zip(rows["BCE"], rows["EQ"], strict=True):
        b, q = base["SOP_per_window"], eq["SOP_per_window"]
        emit(f"{base['seed']:<12} {fmt(b / 1e6):>7}  {fmt(q / 1e6):>7}   {fmt(reduction(b, q))}%")
    b, q = averages["BCE"], averages["EQ"]
    emit(f"MEAN         {fmt(b['SOP_per_window'] / 1e6):>7}  {fmt(q['SOP_per_window'] / 1e6):>7}")
    emit(f"Firing {fmt(b['firing_pct'])}% -> {fmt(q['firing_pct'])}% | reduction {fmt(q['firing_reduction_pct'])}%")
    emit(f"EQ vs BCE | Backbone SOP reduction = {fmt(q['SOP_reduction_pct'])}%")
