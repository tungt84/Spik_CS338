"""Run the paired ev-CIVIL objectness experiment locally or in a Kaggle notebook."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evcivil_dataset_loader import detection_collate_yolox_fn
from experiment_detector import ExperimentDetector, ObjectnessTransform
from convergence_data import digest, file_digest, load_splits
from convergence_metrics import coco_metrics, coco_payload, decode_benchmark

ARMS = ("bce", "focal", "scheduled")
SEEDS = (31415, 27182, 16180)
BUDGET = 2048
EVERY = 64
BATCH = 4
TARGET = 0.01
MANIFEST = Path(__file__).with_name("evcivil_w60_manifest.json")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def gamma_at(arm, step):
    if step < 1 or arm not in ARMS:
        raise ValueError(f"Invalid schedule: {arm} at {step}")
    if arm == "scheduled":
        return max(0.0, min(1.0, (768 - step) / 256.0))
    return float(arm == "focal")


class Objectness(ObjectnessTransform):
    def __init__(self):
        super().__init__()
        self.gamma = 0.0
        self.stats = None

    def reweight(self, logits, targets, loss):
        if self.gamma:
            signed = (2 * targets - 1) * logits
            loss = loss * torch.exp(self.gamma * F.logsigmoid(-signed))
        with torch.no_grad():
            totals = torch.stack((targets.sum(), (loss * targets).sum(),
                                  (loss * (1 - targets)).sum())).double()
            self.stats = totals if self.stats is None else self.stats + totals
        return loss


def model_for(seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = ExperimentDetector(num_classes=2, embed_dims=64, num_heads=4,
                               depths=1, neuron_cfg=dict(type="lif", backend="torch"))
    model.head.objectness_loss = Objectness()
    return model.to(device)


def weight_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_state():
    name, keys, pos, gauss, cached = np.random.get_state()
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                python=random.getstate(), numpy=(name, keys.tolist(), pos, gauss, cached))


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(tuple(state["numpy"]))


@contextmanager
def validation_mode(model):
    rng = rng_state()
    functional.reset_net(model)
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        functional.reset_net(model)
        model.train()
        restore_rng(rng)


def batch_at(dataset, indices):
    return detection_collate_yolox_fn([dataset[i] for i in indices])


def evaluate(model, dataset, device):
    # Accumulate firing counts across every neuron output without storing activations.
    counts = torch.zeros((), dtype=torch.float64, device=device)
    elements = 0

    def count(_module, _inputs, output):
        nonlocal elements
        counts.add_(torch.count_nonzero(output))
        elements += output.numel()

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, MultiStepLIFNode)]
    targets, predictions = [], []
    try:
        with validation_mode(model):
            for start in range(0, len(dataset), BATCH):
                images, truth, _ = batch_at(dataset, range(start, min(start+BATCH, len(dataset))))
                outputs, _ = model(images.to(device))
                predictions.extend(decode_benchmark(outputs))
                targets.extend(truth)
                functional.reset_net(model)
    finally:
        for hook in hooks:
            hook.remove()
    metrics = coco_metrics(*coco_payload(targets, predictions))
    return metrics, counts.item() / elements


def run_arm(train, val, output, arm, seed, lock_id, *, first=0, stop=BUDGET,
            every=EVERY, device="cuda"):
    output.mkdir(parents=True, exist_ok=True)
    ckpt = output / "latest.pth"
    model = model_for(seed, device)
    initial = weight_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    step, rows, active_time, train_time, val_time = first, [], 0., 0., 0.
    signature = (lock_id, arm, seed, first, every, initial)
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError(f"Incompatible checkpoint: {ckpt}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        step, rows = saved["step"], saved["rows"]
        active_time, train_time, val_time = saved["times"]
        print(f"Restored {ckpt} at {step} updates ({len(rows)} validations)", flush=True)
        del saved
    if step == stop:
        write_json(output/"history.json", rows)
        return rows
    if stop % every or step > stop or len(train) % BATCH:
        raise ValueError("Invalid run boundary or batch size")
    torch.cuda.synchronize()
    started = time.perf_counter()
    last_epoch = None
    order_log = []
    segment = time.perf_counter()
    while step < stop:
        epoch, offset = divmod(step * BATCH, len(train))
        if epoch != last_epoch:
            generator = torch.Generator().manual_seed(seed + epoch)
            order = torch.randperm(len(train), generator=generator).tolist()
            last_epoch = epoch
        indices = order[offset:offset+BATCH]
        images, truth, labels = batch_at(train, indices)
        order_log.extend(t["id"] for t in truth)
        obj = model.head.objectness_loss
        obj.gamma = gamma_at(arm, step+1)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(images.to(device), labels=labels.to(device))
        if not torch.isfinite(loss["loss"]):
            raise FloatingPointError(f"Nonfinite loss, step {step+1}")
        loss["loss"].backward()
        optimizer.step()
        functional.reset_net(model)
        step += 1
        if step % every:
            continue
        torch.cuda.synchronize()
        vstart = time.perf_counter()
        train_time += vstart - segment
        metrics, rate = evaluate(model, val, device)
        torch.cuda.synchronize()
        now = time.perf_counter()
        val_time += now - vstart
        fg, pos, neg = obj.stats.tolist()
        obj.stats = None
        elapsed = active_time + now - started
        rows.append(dict(step=step, gamma=obj.gamma, coco=metrics, firing_rate=rate,
                         foreground=int(fg), positive_loss=pos, negative_loss=neg,
                         order_hash=digest(order_log), initial_hash=initial, val_count=len(val),
                         elapsed_s=elapsed, train_s=train_time, val_s=val_time))
        order_log.clear()
        state = dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=rng_state(), step=step, rows=rows, times=(elapsed, train_time, val_time))
        tmp = ckpt.with_suffix(".partial")
        torch.save(state, tmp)
        tmp.replace(ckpt)
        write_json(output/"history.json", rows)
        print(f"{seed} {arm} step {step:4d}  AP {metrics['ap50_95']:.6f}  {elapsed:.1f}s", flush=True)
        segment = time.perf_counter()
    return rows


def confirmed(rows, expected):
    if [r["step"] for r in rows] != list(expected):
        raise ValueError("Incomplete or nonconsecutive validation history")
    previous = False
    for row in rows:
        ap = row["coco"]["ap50_95"]
        if not math.isfinite(ap):
            raise ValueError("Invalid validation AP")
        hit = ap >= TARGET
        if previous and hit:
            return row
        previous = hit
    return None


def censored_median(times):
    value = statistics.median(math.inf if t is None else t for t in times)
    return value if math.isfinite(value) else None


def report(output):
    expected = range(EVERY, BUDGET+1, EVERY)
    curves, summaries, grouped = [], [], {}
    for seed in SEEDS:
        reference = None
        for arm in ARMS:
            path = output/str(seed)/arm/"history.json"
            rows = json.loads(path.read_bytes())
            hit = confirmed(rows, expected)
            pairing = [(r["initial_hash"], r["order_hash"], r["val_count"]) for r in rows]
            if any(p[2] != 192 for p in pairing) or reference is not None and pairing != reference:
                raise ValueError(f"Unmatched run {seed} {arm}")
            reference = pairing
            final = rows[-1]
            summaries.append(dict(seed=seed, arm=arm, steps=hit["step"] if hit else None,
                                  seconds=hit["elapsed_s"] if hit else None, final_ap=final["coco"]["ap50_95"],
                                  ap50_by_class=final["coco"]["ap50_by_class"], firing_rate=final["firing_rate"]))
            curves.extend(dict(seed=seed, arm=arm, step=r["step"], ap=r["coco"]["ap50_95"],
                               seconds=r["elapsed_s"]) for r in rows)
    for arm in ARMS:
        runs = [r for r in summaries if r["arm"] == arm]
        grouped[arm] = dict(hits=sum(r["steps"] is not None for r in runs),
                            median_steps=censored_median(r["steps"] for r in runs),
                            median_seconds=censored_median(r["seconds"] for r in runs),
                            mean_final_ap=statistics.mean(r["final_ap"] for r in runs))
    baseline, schedule = grouped["bce"], grouped["scheduled"]
    enough = all(r["median_steps"] is not None for r in (baseline, schedule)) and baseline["mean_final_ap"] > 0
    gates = dict(speed=(schedule["median_steps"] <= .8*baseline["median_steps"]) if enough else None,
                 hits=schedule["hits"] >= baseline["hits"],
                 quality=schedule["mean_final_ap"] >= .95*baseline["mean_final_ap"] if baseline["mean_final_ap"] > 0 else None)
    verdict = ("supported" if all(gates.values()) else "not supported") if enough else "inconclusive"
    write_json(output/"results.json", dict(runs=summaries, groups=grouped, gates=gates, verdict=verdict))
    with (output/"curves.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    print(verdict, grouped, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "train", "report"])
    parser.add_argument("--data", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/loss-convergence"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output/"run.lock"), timeout=0):
        if args.action == "report":
            report(args.output)
            return
        if not torch.cuda.is_available():
            raise RuntimeError("Enable a GPU accelerator for the convergence experiment")
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        print(f"Verifying train/validation files under {args.data}", flush=True)
        train, val = load_splits(args.manifest, args.data)
        sources = [Path(__file__), Path(__file__).with_name("experiment_detector.py"),
                   *Path(__file__).parent.glob("convergence_*.py"),
                   ROOT/"spikformer/model.py", ROOT/"evcivil_dataset.py",
                   ROOT/"evcivil_dataset_loader.py", ROOT/"val_det.py", *sorted((ROOT/"yolox").glob("*.py"))]
        protocol = dict(manifest=file_digest(args.manifest), train=1024, val=192,
                        sources={p.name if p.parent == Path(__file__).parent else p.relative_to(ROOT).as_posix():file_digest(p) for p in sources},
                        seeds=SEEDS, arms=ARMS, budget=BUDGET, every=EVERY, target=TARGET,
                        gamma_ramp=[512,768], required_consecutive=2, median_ratio=.8,
                        final_ap_ratio=.95, require_at_least_baseline_hits=True, encoder="binary", window_ms=60,
                        T=16, width=64, heads=4, depth=1, precision="FP32", batch=BATCH, lr=.0001,
                        weight_decay=.0001, floor=.001, nms=.5, max_det=300, coco_max_dets=[1,10,100],
                        gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                        packages={k:version(k) for k in ["torch","torchvision","spikingjelly","pycocotools","numpy","h5py"]})
        lock_id = digest(protocol)
        lock = args.output/"protocol.json"
        if lock.exists():
            if json.loads(lock.read_bytes())["id"] != lock_id:
                raise ValueError("Output belongs to a different code, runtime, cohort or protocol")
        else:
            write_json(lock, dict(id=lock_id, protocol=protocol, command=sys.argv, interpreter=sys.executable))
        print(f"Verified 1024 train and 192 validation windows. Protocol {lock_id}", flush=True)
        if args.action == "train":
            for index, seed in enumerate(SEEDS):
                for arm in ARMS[index:] + ARMS[:index]:
                    run_arm(train, val, args.output/str(seed)/arm, arm, seed, lock_id)
            report(args.output)


if __name__ == "__main__":
    main()
