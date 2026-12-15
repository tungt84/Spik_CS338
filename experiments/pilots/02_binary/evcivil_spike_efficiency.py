"""Paired W60/T16 experiment crossing event binning and a training-only spike budget."""
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

import evcivil_loss_convergence as bench
from adaptive_windows import adaptive_view, input_stats
from convergence_data import BinaryWindows, digest, find_domains, load_splits


ARMS = {
    "baseline": ("fixed", False),
    "spike": ("fixed", True),
    "adaptive": ("adaptive", False),
    "combined": ("adaptive", True),
}
DEFAULT_OUTPUT = bench.ROOT / "pilot_runs" / "spike-efficiency-w60"


@contextmanager
def spike_sums(model):
    # Count every LIF output element once, with surrogate gradients through the spikes.
    totals = []

    def collect(module, inputs, output):
        if module.training:
            totals.append((output.sum(), output.numel()))

    hooks = [node.register_forward_hook(collect) for node in model.backbone.modules()
             if isinstance(node, MultiStepLIFNode)]
    try:
        yield totals
    finally:
        for hook in hooks:
            hook.remove()


def spike_rate(totals):
    if not totals:
        raise RuntimeError("Missing LIF outputs in training forward")
    counts, sizes = zip(*totals)
    return torch.stack(counts).sum() / sum(sizes)


def train_epoch(model, optimizer, train, seed, epoch, weight, target):
    generator = torch.Generator().manual_seed(seed + epoch - 1)
    order = torch.randperm(len(train), generator=generator).tolist()
    stats = torch.zeros(3, device="cuda", dtype=torch.float64)
    model.train()
    with spike_sums(model) as totals:
        for offset in range(0, len(order), bench.BATCH):
            images, _, labels = bench.batch_at(train, order[offset:offset + bench.BATCH])
            optimizer.zero_grad(set_to_none=True)
            totals.clear()
            _, losses = model(images.cuda(), labels=labels.cuda())
            rate = spike_rate(totals)
            penalty = weight * torch.relu(rate - target)
            detection = losses["loss"]
            loss = detection + penalty if weight else detection
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid loss at epoch {epoch}, offset {offset}")
            loss.backward()
            optimizer.step()
            functional.reset_net(model)
            stats += torch.stack((detection, rate, penalty)).detach()
    model.head.objectness_loss.stats = None
    detection, rate, penalty = (stats / (len(train) // bench.BATCH)).tolist()
    return dict(order_hash=digest([train.ids[i] for i in order]), detection_loss=detection,
                train_firing_rate=rate, penalty=penalty)


def save_state(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def run_arm(train, val, folder, arm, seed, protocol, runtime, stop):
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pth"
    model = bench.model_for(seed, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    config = protocol["config"]
    signature = (protocol["id"], seed, arm, bench.weight_hash(model))
    weight = config["weight"] if ARMS[arm][1] else 0.
    history, best = [], None
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["signature"] != signature:
            raise ValueError(f"Checkpoint does not match cohort, model or experiment: {latest}")
        history, best = state["history"], state["best"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        bench.restore_rng(state["rng"])
        print(f"Restored {latest}, {len(history)} epochs, best epoch {best['epoch']}")
        save_state(folder / "best.pth", best)
        bench.write_json(folder / "history.json", history)
        del state

    for epoch in range(len(history) + 1, stop + 1):
        started = time.perf_counter()
        stats = train_epoch(model, optimizer, train, seed, epoch, weight, config["target"])
        elapsed = time.perf_counter() - started
        metrics, rate = bench.evaluate(model, val, "cuda")
        ap = metrics["ap50_95"]
        if not math.isfinite(ap) or not math.isfinite(rate):
            raise FloatingPointError("Invalid validation metrics")
        row = dict(epoch=epoch, step=epoch * (len(train) // bench.BATCH),
                   initial_hash=signature[-1], val_count=len(val), coco=metrics,
                   firing_rate=rate, train_s=elapsed, runtime=runtime, **stats)
        history.append(row)
        if best is None or ap > best["ap"]:
            best = dict(signature=signature, epoch=epoch, ap=ap,
                        model={k: v.detach().cpu() for k, v in model.state_dict().items()})
        state = dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     history=history, rng=bench.rng_state(), best=best)
        save_state(latest, state)
        if best["epoch"] == epoch:
            save_state(folder / "best.pth", best)
        bench.write_json(folder / "history.json", history)
        print(f"{seed} {arm:8} epoch {epoch}/{config['epochs']} step {row['step']} "
              f"AP {ap:.3%} firing {rate:.3%} penalty {row['penalty']:.4f} "
              f"train {elapsed:.1f}s", flush=True)
    return history


def load_views(root, smoke):
    if smoke:
        source = json.loads(bench.MANIFEST.read_bytes())
        fixed = []
        for split, count in (("train", 8), ("val", 4)):
            rows = source["splits"][split][:count]
            keys = [(f"{source['records'][r]['label']}:{ts}", h) for r, ts, h in rows]
            fixed.append(BinaryWindows(rows, source["records"], find_domains(root), digest(keys)))
    else:
        fixed = load_splits(bench.MANIFEST, root)
    print("Verified recording hashes, labels and window IDs. Preparing equal-event bins.", flush=True)
    return {"fixed": fixed, "adaptive": [adaptive_view(dataset, root) for dataset in fixed]}


def source_hashes():
    paths = [Path(__file__).resolve(), bench.MANIFEST, bench.ROOT / "evcivil_dataset.py",
             bench.ROOT / "evcivil_dataset_loader.py", bench.ROOT / "val_det.py",
             bench.ROOT / "spikformer/model.py", *sorted((bench.ROOT / "yolox").glob("*.py"))]
    for name in ("adaptive_windows", "evcivil_loss_convergence", "convergence_data", "convergence_metrics",
                 "experiment_detector"):
        paths.append(bench.ROOT / "experiments" / f"{name}.py")
    return {p.relative_to(bench.ROOT).as_posix():
            hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in paths}


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU before training")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    smoke = args.action == "smoke"
    seeds = [1234] if smoke else list(bench.SEEDS)
    epochs = 2 if smoke else 8
    config = dict(smoke=smoke, seeds=seeds, epochs=epochs, arms=ARMS, weight=args.weight,
                  target=args.target, train=8 if smoke else 1024, val=4 if smoke else 192,
                  batch=bench.BATCH, optimizer="AdamW", lr=1e-4, weight_decay=1e-4,
                  width=64, depth=1, heads=4, precision="FP32", window_ms=60, steps=16,
                  objective="BCE + GIoU detector, plus weight * relu(global LIF rate - target)",
                  min_ap_ratio=.95, max_firing_ratio=.80, sources=source_hashes())
    identity = digest(config)
    lock = args.output / "protocol.json"
    if lock.exists():
        recorded = json.loads(lock.read_bytes())
        if recorded["id"] != identity or digest(recorded["config"]) != identity:
            raise ValueError("Different source, cohort or settings. Choose a separate output folder.")
    runtime = dict(gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                   torch=str(torch.__version__), spikingjelly=version("spikingjelly"),
                   numpy=version("numpy"), pycocotools=version("pycocotools"))
    restored = sorted(args.output.glob("*/*/latest.pth"))
    print(f"{runtime}, {len(restored)} checkpoints found", flush=True)
    for path in restored:
        print(path)
    views = load_views(args.data, smoke)
    stats = {name: dict(train=input_stats(train), val=input_stats(val))
             for name, (train, val) in views.items()}
    if lock.exists():
        protocol = recorded
        for name in stats:
            for split in ("train", "val"):
                if protocol["input"][name][split]["sha256"] != stats[name][split]["sha256"]:
                    raise ValueError("Encoded dataset changed since the last checkpoint")
    else:
        protocol = dict(id=identity, config=config, input=stats, command=sys.argv,
                        interpreter=sys.executable, runtime=runtime)
        bench.write_json(lock, protocol)
    print(f"Protocol {identity}, input statistics {stats}", flush=True)
    stop = args.stop_after_epoch or epochs
    for i, seed in enumerate(seeds):
        names = list(ARMS)
        for arm in names[i:] + names[:i]:
            train, val = views[ARMS[arm][0]]
            run_arm(train, val, args.output / str(seed) / arm, arm, seed, protocol, runtime, stop)
    if stop == epochs:
        if not smoke:
            from spike_latency import measure
            measure(args.output, views, protocol, runtime)
        from report_spike_efficiency import report
        report(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "train"])
    parser.add_argument("--data", type=Path, default=bench.ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weight", type=float, default=100.)
    parser.add_argument("--target", type=float, default=.03034)
    parser.add_argument("--stop-after-epoch", type=int, help="Stop each arm early and resume later")
    args = parser.parse_args()
    if not math.isfinite(args.weight) or args.weight <= 0 or not 0 < args.target < 1:
        parser.error("Use a positive finite weight and a target in (0,1)")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= (2 if args.action == "smoke" else 8):
        parser.error("Stop epoch outside the experiment budget")
    if args.output is None:
        args.output = DEFAULT_OUTPUT if args.action == "train" else DEFAULT_OUTPUT.with_name("spike-smoke")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
