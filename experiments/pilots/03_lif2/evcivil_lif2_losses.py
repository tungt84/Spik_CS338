"""Paired local CUDA pilot for the three learnable LIF2 windows and four loss arms."""
import argparse
import gc
import hashlib
import json
import math
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from spikingjelly.clock_driven import functional

import evcivil_loss_convergence as bench
from configs.spikformer_kaggle_lifv2 import CONFIG
from convergence_data import digest
from evcivil_spike_efficiency import save_state, source_hashes, spike_rate, spike_sums
from experiment_detector import ExperimentDetector
from lif2_signals import box_weighting, fit_density, load_data


ARMS = ("bce", "spike", "retention", "density")
WARMUP = 2


def make_model(window, seed, backend):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = {k.removeprefix("model_"): v for k, v in CONFIG.items() if k.startswith("model_")}
    neuron = {k.removeprefix("neuron_"): v for k, v in CONFIG.items() if k.startswith("neuron_")}
    neuron["backend"] = backend
    encoder = dict(window_ms=window, T=CONFIG["T"], tau_ms=CONFIG["event_tau_ms"],
                   event_weight=CONFIG["event_weight"], v_th=CONFIG["event_v_th"])
    return ExperimentDetector(num_classes=CONFIG["num_classes"], **cfg,
                              neuron_cfg=neuron, event_encoder_cfg=encoder).cuda()


def encoder_params(model):
    return {key: float(getattr(model.event_encoder, key).detach())
            for key in ("tau_ms", "event_weight", "v_th")}


def train_epoch(model, optimizer, data, seed, epoch, arm, target):
    model.train()
    generator = torch.Generator().manual_seed(seed + epoch - 1)
    order = torch.randperm(len(data), generator=generator).tolist()
    stats = torch.zeros(5, dtype=torch.float64, device="cuda")
    grad = torch.zeros(3, device="cuda")
    with spike_sums(model) as totals, box_weighting(model, arm) as objective:
        for start in range(0, len(order), bench.BATCH):
            images, truth, labels = bench.batch_at(data, order[start:start + bench.BATCH])
            if objective is not None:
                objective.targets = truth
            optimizer.zero_grad(set_to_none=True)
            totals.clear()
            _, losses = model(images.cuda(), labels=labels.cuda())
            rate = spike_rate(totals)
            penalty = 100 * torch.relu(rate - target) if arm == "spike" else rate.new_zeros(())
            detection = losses["loss"]
            loss = detection + penalty
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {arm} loss at epoch {epoch}, sample {start}")
            loss.backward()
            grad += torch.stack([p.grad.detach().abs() for p in model.event_encoder.parameters()])
            if not torch.isfinite(grad).all():
                raise FloatingPointError("Nonfinite LIF2 encoder gradient")
            optimizer.step()
            functional.reset_net(model)
            stats += torch.stack((detection, penalty, rate, (penalty > 0).float(), loss)).detach()
    batches = len(data) // bench.BATCH
    detection, penalty, rate, fraction, total = (stats / batches).tolist()
    row = dict(order_hash=digest([data.ids[i] for i in order]), detection_loss=detection,
               penalty=penalty, total_loss=total, train_firing=rate, penalized_fraction=fraction,
               encoder=encoder_params(model), encoder_mean_abs_grad=(grad / batches).tolist())
    if objective is not None:
        row.update(positives=objective.positive, changed=objective.changed,
                   mean_abs_weight_delta=objective.total_delta / max(objective.positive, 1))
    return row


def run_stage(train, val, folder, window, seed, arm, protocol, config, shared=None):
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "latest.pth"
    start_epoch = 0 if shared is None else WARMUP
    stop = WARMUP if shared is None else config["epochs"]
    model = make_model(window, seed, config["backend"])
    initial = bench.weight_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    signature = (protocol, window, seed, arm, initial)
    rows = []
    source = checkpoint if checkpoint.exists() else shared
    if source is not None:
        state = torch.load(source, weights_only=True, map_location="cpu")
        expected = signature if source == checkpoint else (protocol, window, seed, "warmup", initial)
        if state["signature"] != expected:
            raise ValueError(f"Checkpoint mismatch: {source}")
        rows = state["rows"]
        if not start_epoch <= len(rows) <= stop or (source == shared and len(rows) != WARMUP):
            raise ValueError(f"Invalid epoch boundary: {source}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        bench.restore_rng(state["rng"])
        print(f"Restored {source} at epoch {len(rows)} for {arm}", flush=True)
        del state
    reference = None
    if shared is not None:
        # All batches have the same number of LIF output elements.
        reference = sum(r["train_firing"] for r in rows[:WARMUP]) / WARMUP
        if not 0 < reference <= 1:
            raise ValueError("Invalid warm-up reference")
    for epoch in range(len(rows) + 1, stop + 1):
        started = time.perf_counter()
        target = .8 * reference if reference is not None else None
        stats = train_epoch(model, optimizer, train, seed, epoch, arm, target)
        metrics, rate = bench.evaluate(model, val, "cuda")
        if not math.isfinite(metrics["ap50_95"]) or not 0 <= rate <= 1:
            raise FloatingPointError("Invalid validation result")
        row = dict(epoch=epoch, arm=arm, steps=epoch * (len(train) // bench.BATCH), coco=metrics,
                   firing_rate=rate, reference=reference, target=target, weights=bench.weight_hash(model),
                   elapsed_s=time.perf_counter() - started, **stats)
        rows.append(row)
        save_state(checkpoint, dict(signature=signature, model=model.state_dict(),
                                    optimizer=optimizer.state_dict(), rows=rows, rng=bench.rng_state()))
        print(f"W{window} {seed} {arm} epoch {epoch} AP {metrics['ap50_95']:.5%} "
              f"firing {rate:.4%} penalty {stats['penalty']:.4f} "
              f"changed {stats.get('changed', 0)} {row['elapsed_s']:.1f}s", flush=True)
        bench.write_json(folder / "history.json", rows)
    bench.write_json(folder / "history.json", rows)
    return rows


def check_pairing(histories, common):
    baseline = histories["bce"]
    for arm, rows in histories.items():
        if rows[:WARMUP] != common or [r["order_hash"] for r in rows] != [r["order_hash"] for r in baseline]:
            raise ValueError(f"Unmatched batches or warm-up for {arm}")
        if not all(r["arm"] == arm for r in rows[WARMUP:]):
            raise ValueError(f"Wrong intervention: {arm}")


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.train_size % bench.BATCH or args.epochs <= WARMUP:
        raise ValueError("Use a multiple of four training windows and at least three epochs")
    if len(set(args.windows)) != len(args.windows) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate window or seed")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sources = source_hashes()
    for file in ("experiments/evcivil_lif2_losses.py", "experiments/lif2_signals.py",
                 "configs/spikformer_kaggle_lifv2.py"):
        sources[file] = hashlib.sha256((bench.ROOT / file).read_text(encoding="utf8").encode()).hexdigest()
    config = dict(windows=args.windows, seeds=args.seeds, arms=list(ARMS), epochs=args.epochs,
                  warmup=WARMUP, batch=bench.BATCH, train_size=args.train_size, val_size=args.val_size,
                  backend=args.backend, sources=sources, precision="FP32", optimizer="AdamW",
                  spike_weight=100, target_ratio=.8, centered=True, T=16, width=CONFIG["model_embed_dims"],
                  depth=CONFIG["model_depths"], heads=CONFIG["model_num_heads"])
    protocol = digest(config)
    path = args.output / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_bytes())
        if previous["id"] != protocol or previous["config"] != config:
            raise ValueError("Inputs or sources changed. Use a separate output folder.")
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__),
                   gpu=torch.cuda.get_device_name(), spikingjelly=version("spikingjelly"))
    print(f"{runtime}, {len(list(args.output.rglob('latest.pth')))} checkpoints found", flush=True)
    if not path.exists():
        bench.write_json(path, dict(id=protocol, config=config, runtime=runtime))
    print(f"Reading centered LIF2 windows {args.windows}", flush=True)
    trains, vals = load_data(args.data, args.windows, args.train_size, args.val_size)
    results = []
    for window in args.windows:
        folder = args.output / f"w{window}"
        folder.mkdir(exist_ok=True)
        train, val = trains.pop(window), vals.pop(window)
        fit_density(train)
        cohort = dict(train=train.stats, val=val.stats)
        print(cohort, flush=True)
        inputs = folder / "inputs.json"
        if inputs.exists() and json.loads(inputs.read_bytes()) != cohort:
            raise ValueError("Window fingerprint changed")
        bench.write_json(inputs, cohort)
        lock_id = digest([protocol, cohort])
        for seed in args.seeds:
            parent = folder / str(seed)
            common = run_stage(train, val, parent / "warmup", window, seed, "warmup", lock_id, config)
            histories = {}
            for arm in ARMS:
                gc.collect()
                torch.cuda.empty_cache()
                histories[arm] = run_stage(train, val, parent / arm, window, seed, arm, lock_id, config,
                                           parent / "warmup" / "latest.pth")
            check_pairing(histories, common)
            results.extend(dict(window=window, seed=seed, **rows[-1]) for rows in histories.values())
            bench.write_json(parent / "final.json", results[-len(ARMS):])
        del train, val
    bench.write_json(args.output / "results.json", dict(protocol=protocol, rows=results))
    print(f"Completed {len(results)} paired arms. Peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=bench.ROOT / "data")
    parser.add_argument("--output", type=Path, default=bench.ROOT / "pilot_runs" / "lif2-loss-pilot")
    parser.add_argument("--windows", type=int, nargs="+", choices=(78, 85, 120), default=[78, 85, 120])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11027])
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--backend", choices=("cupy", "torch"), default="cupy")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args)
