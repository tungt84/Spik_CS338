"""Paired Learnable Leaky W60/T16 replacement for the binary spike-efficiency experiment."""
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock

import evcivil_loss_convergence as bench
import evcivil_spike_efficiency as spike
from convergence_data import digest
from leaky_windows import load_views
from spikformer.model import LearnableLeakyEventEncoder
from spike_latency import measure


ENCODER = dict(window_ms=60, T=16, tau_ms=3.112, event_weight=.8, v_th=1.)
OUTPUT = bench.ROOT / "pilot_runs" / "spike-efficiency-leaky-w60"


def make_model(seed, device):
    # Create the same seeded detector first so even its non-encoder weights match W60.
    model = bench.model_for(seed, device)
    model.event_encoder = LearnableLeakyEventEncoder(**ENCODER).to(device)
    return model


def encoder_values(model):
    return {key: float(getattr(model.event_encoder, key).detach())
            for key in ("tau_ms", "event_weight", "v_th")}


def source_hashes():
    sources = spike.source_hashes()
    for name in ("leaky_windows.py", "evcivil_leaky_w60.py", "spike_latency.py"):
        path = Path(__file__).with_name(name)
        sources[f"experiments/{name}"] = hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
    return sources


def run_arm(train, val, folder, arm, seed, protocol, runtime, stop):
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pth"
    cfg = protocol["config"]
    model = make_model(seed, "cuda")
    signature = (protocol["id"], seed, arm, bench.weight_hash(model))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    weight = cfg["weight"] if spike.ARMS[arm][1] else 0.
    history, best = [], None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(f"Checkpoint belongs to a different experiment: {latest}")
        history, best = state["history"], state["best"]
        if not 1 <= len(history) <= cfg["epochs"]:
            raise ValueError(f"Invalid history in {latest}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        bench.restore_rng(state["rng"])
        print(f"Restored {latest} at epoch {len(history)}", flush=True)
        spike.save_state(folder / "best.pth", best)
        bench.write_json(folder / "history.json", history)
        del state
    for epoch in range(len(history) + 1, stop + 1):
        started = time.perf_counter()
        stats = spike.train_epoch(model, optimizer, train, seed, epoch, weight, cfg["target"])
        train_time = time.perf_counter() - started
        params = encoder_values(model)
        gradients = {k: float(p.grad.detach().abs()) for k, p in model.event_encoder.named_parameters()}
        if not all(math.isfinite(x) and x > 0 for x in params.values()) or not all(
                math.isfinite(x) for x in gradients.values()):
            raise FloatingPointError(f"Invalid encoder state at {seed} {arm} {epoch}")
        metrics, rate = bench.evaluate(model, val, "cuda")
        ap = metrics["ap50_95"]
        if not math.isfinite(ap) or not 0 <= rate <= 1:
            raise FloatingPointError("Invalid validation metrics")
        row = dict(epoch=epoch, step=epoch * len(train) // bench.BATCH, initial_hash=signature[-1],
                   val_count=len(val), coco=metrics, firing_rate=rate, encoder=params,
                   last_batch_abs_grad=gradients, train_s=train_time, runtime=runtime,
                   elapsed_s=time.perf_counter() - started, weight_hash=bench.weight_hash(model), **stats)
        history.append(row)
        if best is None or ap > best["ap"]:
            best = dict(signature=signature, epoch=epoch, ap=ap,
                        model={k: v.detach().cpu() for k, v in model.state_dict().items()})
        spike.save_state(latest, dict(signature=signature, model=model.state_dict(), history=history,
                                      optimizer=optimizer.state_dict(), rng=bench.rng_state(), best=best))
        if best["epoch"] == epoch:
            spike.save_state(folder / "best.pth", best)
        bench.write_json(folder / "history.json", history)
        print(f"{seed} {arm:8} epoch {epoch}/{cfg['epochs']} AP {ap:.4%} firing {rate:.4%} "
              f"penalty {stats['penalty']:.5f} tau {params['tau_ms']:.5f} "
              f"elapsed {row['elapsed_s']:.1f}s", flush=True)
    return history


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    smoke = args.action == "smoke"
    seeds = [1234] if smoke else list(bench.SEEDS)
    epochs = 2 if smoke else 8
    cfg = dict(smoke=smoke, seeds=seeds, epochs=epochs, arms=spike.ARMS, encoder=ENCODER,
               encoder_type="LearnableLeakyEventEncoder", bin_duration="60/16 ms per model step",
               window="causal [t-60ms,t], labels at t", weight=100., target=.03034,
               train=8 if smoke else 1024, val=4 if smoke else 192, batch=bench.BATCH,
               optimizer="AdamW", lr=1e-4, weight_decay=1e-4, width=64, depth=1, heads=4,
               backend="torch", precision="FP32", window_ms=60, steps=16,
               objective="YOLOX BCE + 5*GIoU, optional weight * relu(backbone LIF rate - target)",
               min_ap_ratio=.95, max_firing_ratio=.80, sources=source_hashes())
    path = args.output / "protocol.json"
    previous = json.loads(path.read_bytes()) if path.exists() else None
    if previous is not None and digest(previous["config"]) != digest(cfg):
        raise ValueError("Different settings or sources. Use a separate output folder.")
    runtime = dict(gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                   torch=str(torch.__version__), spikingjelly=version("spikingjelly"),
                   numpy=version("numpy"), pycocotools=version("pycocotools"))
    restored = sorted(args.output.glob("*/*/latest.pth"))
    print(f"{runtime}, {len(restored)} checkpoints found", flush=True)
    for file in restored:
        print(file, flush=True)
    if restored and previous is None:
        raise ValueError("Missing protocol for existing checkpoints")
    views = load_views(args.data, smoke)
    stats = {name: dict(train=train.stats, val=val.stats) for name, (train, val) in views.items()}
    identity = digest([cfg, stats])
    if previous is not None:
        if previous["id"] != identity or previous["input"] != stats:
            raise ValueError("Input or protocol mismatch")
        protocol = previous
    else:
        protocol = dict(id=identity, config=cfg, input=stats, runtime=runtime,
                        interpreter=sys.executable, command=sys.argv)
        bench.write_json(path, protocol)
    print(f"Protocol {identity}. Counts and labels verified.", flush=True)
    stop = args.stop_after_epoch or epochs
    for i, seed in enumerate(seeds):
        arms = list(spike.ARMS)
        for arm in arms[i:] + arms[:i]:
            train, val = views[spike.ARMS[arm][0]]
            run_arm(train, val, args.output / str(seed) / arm, arm, seed, protocol, runtime, stop)
    if stop == epochs:
        if not smoke:
            measure(args.output, views, protocol, runtime, model_factory=make_model)
        from report_spike_efficiency import report
        report(args.output)
        print(f"Done. Peak GPU allocation {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train"))
    parser.add_argument("--data", type=Path, default=bench.ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= (2 if args.action == "smoke" else 8):
        parser.error("Invalid stop epoch")
    if args.output is None:
        args.output = OUTPUT if args.action == "train" else OUTPUT.with_name(OUTPUT.name + "-smoke")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args)
