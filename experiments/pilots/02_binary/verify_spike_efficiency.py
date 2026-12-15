"""Check time binning, surrogate gradients and exact resume on small real CUDA batches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from spikingjelly.clock_driven import functional

import evcivil_loss_convergence as bench
from adaptive_windows import event_bins
from evcivil_spike_efficiency import ARMS, load_views, run_arm, spike_rate, spike_sums


def verify_bins():
    for count in (0, 1, 7, 16, 17, 8001):
        bins = event_bins(np.arange(count))
        assert len(bins) == count
        assert np.all((bins >= 0) & (bins < 16)) and np.all(np.diff(bins) >= 0)
        sizes = np.bincount(bins, minlength=16)
        assert sizes.max() - sizes.min() <= 1
    tied = event_bins(np.array([0, 0, 0, 40, 60, 60]))
    assert tied[0] == tied[1] == tied[2] and tied[-1] == tied[-2]


def verify_gradient(train):
    model = bench.model_for(1234, "cuda")
    images, _, labels = bench.batch_at(train, range(4))
    with spike_sums(model) as totals:
        model(images.cuda(), labels=labels.cuda())
        rate = spike_rate(totals)
        assert .03034 < rate.item() < 1
        grad, = torch.autograd.grad(100 * torch.relu(rate - .03034),
                                    model.backbone.sps1.conv.weight)
        assert torch.isfinite(grad).all() and grad.abs().sum().item() > 0
    functional.reset_net(model)


def verify(data, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh smoke test directory")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    verify_bins()
    views = load_views(data, smoke=True)
    fixed, adaptive = views["fixed"][0], views["adaptive"][0]
    assert fixed.ids == adaptive.ids
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(fixed.items, adaptive.items))
    verify_gradient(fixed)
    protocol = dict(id="fixture", config=dict(weight=100., target=.03034, epochs=2))
    histories = {}
    for arm, (encoding, penalized) in ARMS.items():
        rows = run_arm(*views[encoding], output / arm, arm, 1234, protocol, {}, 2)
        assert all((r["penalty"] > 0) == penalized for r in rows)
        histories[arm] = [(r["initial_hash"], r["order_hash"]) for r in rows]
    assert all(rows == histories["baseline"] for rows in histories.values())
    for stop in (1, 2):
        run_arm(*views["adaptive"], output / "resume", "combined", 1234, protocol, {}, stop)
    uninterrupted, resumed = [torch.load(output / name / "latest.pth", weights_only=True,
                                         map_location="cpu") for name in ("combined", "resume")]
    for name, tensor in uninterrupted["model"].items():
        torch.testing.assert_close(tensor, resumed["model"][name], rtol=0, atol=0)
    for x, y in zip(uninterrupted["history"], resumed["history"], strict=True):
        for key in ("order_hash", "firing_rate", "train_firing_rate", "coco", "penalty"):
            assert x[key] == y[key], key
    for arm in (*ARMS, "resume"):
        best = torch.load(output / arm / "best.pth", weights_only=True, map_location="cpu")
        rows = json.loads((output / arm / "history.json").read_bytes())
        assert best["epoch"] == max(rows, key=lambda r: r["coco"]["ap50_95"])["epoch"]
    bench.write_json(output / "checks.json", dict(bins=True, gradient=True, matched_order=True,
                                                 resume_exact=True, best_checkpoints=True))
    print("Binning, gradients, paired training, checkpoint selection and exact resume passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=bench.ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.output)
