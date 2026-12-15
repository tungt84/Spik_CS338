"""Audit binning, learnable encoder updates, paired histories and saved W60 weights on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from evcivil_leaky_w60 import ENCODER, OUTPUT, bench, make_model, source_hashes, spike
from convergence_data import digest
from leaky_windows import REFERENCE_SUPPORT, count_views
from report_spike_efficiency import summarize


def verify_counts():
    # Include duplicates, opposite polarities, exact boundaries and out-of-window events.
    t = np.array([0, 1, 1, 3751, 3751, 60001, 60002])
    fields = dict(x=np.zeros(7), y=np.zeros(7), polarity=np.array([0, 0, 0, 0, 1, 1, 0]))
    views = count_views(fields, t, 60001)
    for indices, values in views.values():
        assert values.sum() == 5 and values.max() == 2
        assert (values[indices.long() // 65536 % 2 == 1]).sum() == 2
    assert views["fixed"][0].tolist() == [0, 2 * 65536, 3 * 65536, 31 * 65536]
    assert not torch.equal(views["fixed"][0], views["adaptive"][0])
    assert all(not len(i) for i, _ in count_views(fields, t, 120003).values())
    model = make_model(31415, "cpu")
    raw = torch.zeros(1, 16, 2, 1, 1)
    raw[0, 0, 0] = 2.
    assert model.event_encoder(raw).sum().item() == 1
    assert model.event_encoder(raw.clamp_max(1)).sum().item() == 0
    assert math.isclose(model.event_encoder.delta_t_ms, 3.75)


def read(path):
    return json.loads(path.read_bytes())


def weights_hash(weights):
    h = hashlib.sha256()
    for key, tensor in weights.items():
        h.update(key.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def check_run(folder, reference=None):
    protocol = read(folder / "protocol.json")
    cfg = protocol["config"]
    assert digest([cfg, protocol["input"]]) == protocol["id"]
    assert cfg["sources"] == source_hashes() and cfg["encoder"] == ENCODER
    assert cfg["arms"] == {k: list(v) for k, v in spike.ARMS.items()}
    assert cfg["seeds"] == ([1234] if cfg["smoke"] else list(bench.SEEDS))
    assert cfg["epochs"] == (2 if cfg["smoke"] else 8)
    if reference:
        previous = read(reference / "protocol.json")
        for key in ("seeds", "epochs", "arms", "target", "weight", "batch", "optimizer", "lr",
                    "weight_decay", "width", "depth", "heads", "precision", "window_ms", "steps"):
            assert cfg[key] == previous["config"][key], key
    for split in ("train", "val"):
        inputs = protocol["input"]
        assert inputs["fixed"][split]["events"] == inputs["adaptive"][split]["events"]
        for name in inputs:
            stats = inputs[name][split]
            assert stats["events"] > stats["occupied"] and stats["windows"] == cfg[split]
            if not cfg["smoke"]:
                assert stats["support_sha256"] == REFERENCE_SUPPORT[name][split]
            if reference:
                assert stats["support_sha256"] == previous["input"][name][split]["sha256"]
    for seed in cfg["seeds"]:
        initial = make_model(seed, "cpu")
        initial_hash = bench.weight_hash(initial)
        detector_hash = weights_hash({k: v for k, v in initial.state_dict().items()
                                      if not k.startswith("event_encoder.")})
        assert detector_hash == bench.weight_hash(bench.model_for(seed, "cpu"))
        for arm, (_, regularized) in spike.ARMS.items():
            parent = folder / str(seed) / arm
            rows = read(parent / "history.json")
            if reference:
                old = read(reference / str(seed) / arm / "history.json")
                assert all(r["initial_hash"] == detector_hash for r in old)
                assert [r["order_hash"] for r in rows] == [r["order_hash"] for r in old]
            assert all(r["initial_hash"] == initial_hash for r in rows)
            assert all(all(math.isfinite(g) for g in r["last_batch_abs_grad"].values()) for r in rows)
            assert all(any(r["last_batch_abs_grad"][k] > 0 for r in rows)
                       for k in rows[-1]["last_batch_abs_grad"])
            assert all(any(r["encoder"][k] != ENCODER[k] for r in rows) for k in rows[-1]["encoder"])
            assert all(0 <= r["firing_rate"] <= 1 and 0 <= r["coco"]["ap50_95"] <= 1 for r in rows)
            assert all(0 <= r["penalty"] < math.inf for r in rows)
            assert any(r["penalty"] > 0 for r in rows) == regularized
            best = max(rows, key=lambda r: r["coco"]["ap50_95"])
            for filename, row in (("latest", rows[-1]), ("best", best)):
                state = torch.load(parent / f"{filename}.pth", map_location="cpu", weights_only=True)
                assert state["signature"] == (protocol["id"], seed, arm, initial_hash)
                assert weights_hash(state["model"]) == row["weight_hash"]
                if filename == "latest":
                    assert state["history"] == rows and state["optimizer"]["state"] and "rng" in state
                else:
                    assert state["epoch"] == row["epoch"] and state["ap"] == row["coco"]["ap50_95"]
                del state
    results = summarize(folder)
    assert results == read(folder / "results.json")
    print(f"Verified {len(results['runs'])} runs, matched histories, encoder updates and both checkpoints per arm.")
    if "vs_leaky_bce" in results:
        print(json.dumps(results["vs_leaky_bce"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--binary-reference", type=Path, help="Also verify order and initialization against W60")
    args = parser.parse_args()
    torch.set_num_threads(4)
    verify_counts()
    check_run(args.output, args.binary_reference)
