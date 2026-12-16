"""Inspect saved SOPs, verify BCE/EQ by fresh inference, or replay Phase 3."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

from spatial_sop_tables import (
    ARMS, LAYER_ORDER, PAIR, check_csv, layer_rows, observation, read, require, show_pairs, summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def check_study(study, results):
    path = study / "candidates_locked.json"
    lock = read(path)
    require(sha256(path.read_bytes()).hexdigest() == results["candidate_sha256"]
            and lock["protocol"] == results["protocol"], "Different Phase 3 lock")
    require(lock["encoder"] == results["encoder"] == "learnable"
            and lock["seeds"] == results["seeds"] and len(set(lock["seeds"])) == 3,
            "Expected three paired Learnable Leaky seeds")
    runs = {(r["arm"], r["seed"]): r for r in results["runs"]}
    require(len(runs) == len(results["runs"]) == len(lock["runs"]), "Incomplete Phase 3 matrix")
    for entry in lock["runs"]:
        run = runs[entry["arm"], entry["seed"]]
        require(run["epochs"] == 8 and all(run[k] == v for k, v in entry.items()), "Run differs from lock")
    return lock, runs


def prepare_replay(study, results, lock):
    """Import the training stack only for the two inference commands."""
    sys.path.insert(0, str(ROOT))
    import torch
    import spatial_evaluation as se

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    protocol = se.verify(study, False)
    require(protocol["id"] == results["protocol"] and se.base.runtime() == protocol["runtime"]
            and se.evaluator() == lock["evaluator"], "Runtime or evaluator changed")
    require(se.index(study, lock) == results["files"] == read(study / "evidence.json"),
            "Phase 3 evidence changed")
    return se


def dataset(se, study, data, split, lock):
    truth = read(study / split / "targets.json")
    if split == "val":
        seal = read(study / "screening.json")["matrix"]
        require(truth["binding"] == seal, "Different validation matrix")
        ds = se.cached(study, False)[1]
    else:
        seal = lock
        require(truth["binding"] == se.digest(lock), "Different evaluation lock")
        if truth["split"] == "validation_only":
            ds = se.cached(study, False)[1]
        else:
            ds = se.field_counts(data, read(study / "field_manifest.json"))
        require(ds.stats["sha256"] == truth["counts"], "Different evaluation counts")
    require(se.targets(ds) == truth["targets"], f"Different {split} targets")
    return ds, truth, seal


def infer(se, study, split, run, cohort, estimator, expected_firing):
    import torch
    from val_det import SOPSEstimator

    ds, truth, seal = cohort
    entry = se.validation_entry(run) if split == "val" else run
    path = study / entry["path"]
    require(se.file_digest(path) == entry["sha256"], f"Changed checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if split == "val":
        require(state["history"][-1]["epoch"] == run["epochs"], "Unexpected validation epoch")
    model = se.make_model(entry["seed"], "learnable")
    model.load_state_dict(state["model"])
    require(se.bench.weight_hash(model) == entry["weights"], "Different weights")
    monitor = SOPSEstimator(model, enabled=True, spike_thr=0., include_prefix="backbone")
    try:
        predictions = se.ev.infer(model, ds)
        counts = monitor.summary(n_images=len(ds), topk=0)
    finally:
        monitor.close()
    saved = se.ev.evidence_path(study / split, entry)
    previous, runtime = se.ev.load_predictions(saved, seal, entry, truth)
    require(predictions == previous and runtime == se.base.runtime() and model.calls * se.bench.BATCH == len(ds),
            f"Prediction replay mismatch: {path}")
    firing = sum(p["spikes"] for p in predictions) / sum(p["elements"] for p in predictions)
    require(firing == expected_firing, f"Firing rate changed: {path}")
    return dict(protocol=seal["protocol"], checkpoint=entry["sha256"], prediction_digest=se.digest(predictions),
                estimator=estimator, images=len(ds), counts=counts)


def collect_split(args, results, lock, runs, split, se, emit):
    """Reuse validated counts for replay. Verification always runs both arms afresh."""
    verify = args.action == "verify"
    arms = PAIR if verify else ARMS
    estimator = sha256((ROOT / "val_det.py").read_bytes()).hexdigest()
    rows = {arm: [] for arm in arms}
    samples = {arm: [] for arm in arms}
    cohort = None
    for arm in arms:
        for seed in lock["seeds"]:
            run = runs[arm, seed]
            path = args.output / f"{split}-{arm}-{seed}.json"
            cached = read(path) if path.is_file() else None
            if cached is None and args.action == "summary":
                raise FileNotFoundError(f"Missing {path}. Run sop replay to compute missing counts.")
            if verify or cached is None:
                if cohort is None:
                    cohort = dataset(se, args.study, args.data, split, lock)
                emit(f"Inference | {split} {arm} {seed} | {len(cohort[0])} windows")
                firing = results[split]["seeds"][str(seed)][arm]["firing"]
                record = infer(se, args.study, split, run, cohort, estimator, firing)
                require(cached is None or record == cached, f"Fresh SOPs disagree with {path}")
            else:
                record = cached
            row, counts = observation(record, run, results, split, estimator)
            if cached is None:
                with path.open("x", encoding="utf8") as stream:
                    json.dump(record, stream, indent=2, allow_nan=False)
            rows[arm].append(row)
            samples[arm].append(counts)
    return rows, samples


def process(args, emit):
    results = read(args.study / "results.json")
    lock, runs = check_study(args.study, results)
    verify = args.action == "verify"
    se = None if args.action == "summary" else prepare_replay(args.study, results, lock)
    by_seed, summary, layers = [], [], []
    emit(f"{args.action} | Learnable Leaky W60 | backbone SOP estimates per window | {results['protocol']}")
    splits = ("val",) if verify else ("val", "evaluation")
    for split in splits:
        rows, samples = collect_split(args, results, lock, runs, split, se, emit)
        averages = {arm: summarize(group, rows["BCE"]) for arm, group in rows.items()}
        by_seed.extend(row for group in rows.values() for row in group)
        summary.extend(averages.values())
        if split == "val":
            show_pairs(rows, averages, emit)
        if not verify:
            for arm in LAYER_ORDER:
                layers.extend(layer_rows(averages[arm], samples[arm], samples["BCE"]))
    require(len({row["dense_MAC_per_window"] for row in by_seed}) == 1, "Backbone size changed")
    if not verify:
        for name, rows in (("by-seed", by_seed), ("summary", summary), ("layer-summary", layers)):
            check_csv(args.output / f"{name}.csv", rows, save=args.action == "replay")
        emit("Split          Arm    mAP50-95    Firing   SOP (M)    Saved vs BCE")
        for row in summary:
            emit(f"{row['split']:<14} {row['arm']:<4} {row['map50_95_pct']:>8.3f}% "
                 f"{row['firing_pct']:>8.3f}% {row['SOP_per_window'] / 1e6:>9.3f} "
                 f"{row['SOP_reduction_pct']:>10.2f}%")
    emit(f"[PASS] {len(by_seed)} observations | {args.action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["summary", "verify", "replay"])
    parser.add_argument("--study", type=Path, required=True, help="Completed Phase 3 directory")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Field data for replay")
    parser.add_argument("--output", type=Path, help="Defaults to <study>-sop")
    args = parser.parse_args()
    args.study = args.study.resolve()
    args.output = (args.output or args.study.with_name(args.study.name + "-sop")).resolve()
    if args.output.is_relative_to(args.study) or args.study.is_relative_to(args.output):
        parser.error("Keep SOP exports separate from the original study")
    try:
        if args.action != "summary":
            args.output.mkdir(parents=True, exist_ok=True)
        if args.action == "verify":
            path = args.output / f"eq-validation-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
            print(f"Log: {path}")
            with path.open("x", encoding="utf8") as log:
                def emit(line):
                    print(line)
                    print(line, file=log, flush=True)
                process(args, emit)
        else:
            process(args, print)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
