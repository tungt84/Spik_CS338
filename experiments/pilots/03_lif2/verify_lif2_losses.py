"""Check LIF2 window parity, foreground weighting and the paired run artifacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import evcivil_loss_convergence as bench
from convergence_data import digest, find_domains
from evcivil_dataset import EVCivilRawEventDetectionDataset
from evcivil_lif2_losses import ARMS, WARMUP, check_pairing
from lif2_signals import (CenteredWindows, balanced_weights, box_weighting, fit_density,
                         load_data, retention_priority)
from spikformer.model import LearnableLeakyEventEncoder
from experiment_detector import ExperimentHead


def verify_weights():
    u = torch.tensor([.2, .8, -1.])
    torch.testing.assert_close(balanced_weights(u), torch.tensor([.9, 1.1, 1.]))
    for values in ([-1., -1.], [.2], [.4, .4], [0.] * 20 + [1.]):
        w = balanced_weights(torch.tensor(values))
        assert w.min() >= .5 and w.max() <= 1.5 and abs(w.mean() - 1.) < 1e-6
    # Two foreground anchors on image 0 map to GT 1 then GT 0. Image 1 has no objects.
    model = SimpleNamespace(head=ExperimentHead(num_classes=2, in_channels=(8, 16, 32)),
                            event_encoder=LearnableLeakyEventEncoder(78, 2))
    with box_weighting(model, "density") as obj:
        obj.targets = [{"priority": [.2, .8]}, {"priority": []}]
        model.event_encoder(torch.zeros(2, 2, 2, 1, 1))
        obj.matches[0] = torch.tensor([True, False, True]), torch.tensor([1, 0])
        logits = torch.zeros(6, 1, requires_grad=True)
        labels = torch.tensor([1., 0., 1., 0., 0., 0.]).view_as(logits)
        obj(logits, labels).sum().backward()
        torch.testing.assert_close(logits.grad.flatten(), torch.tensor([-.55, .5, -.45, .5, .5, .5]))
    assert model.head.objectness_loss is None and "get_assignments" not in vars(model.head)
    assert not model.event_encoder._forward_hooks


def verify_signals():
    # Zero events and zero retained events should remain neutral. Recompute after an encoder change.
    raw = torch.zeros(1, 2, 2, 1, 3)
    raw[0, 0, 0, 0, :] = torch.tensor([0., 1., 2.])
    raw[0, 1, 1, 0, 2] = 1.
    targets = [dict(boxes=torch.tensor([[0, 0, 1, 1], [1, 0, 2, 1], [2, 0, 3, 1]]))]
    encoder = LearnableLeakyEventEncoder(78, 2)
    before = retention_priority(raw, encoder(raw), targets)[0]
    assert not before.requires_grad
    torch.testing.assert_close(before, torch.tensor([-1., -1., 1 / 3]))
    with torch.no_grad():
        encoder.raw_event_weight.fill_(2.)
    after = retention_priority(raw, encoder(raw), targets)[0]
    torch.testing.assert_close(after, torch.tensor([-1., 0., 0.]))
    data = CenteredWindows()
    target = dict(density=[0., .1, .1, .5, .6])
    data.items = [(None, None, target)]
    fit_density(data)
    np.testing.assert_allclose(target["priority"], [-1., .75, .75, .375, .125])


def verify_head():
    """Exercise the real SimOTA path with two separated GTs and an empty second image."""
    torch.manual_seed(2026)
    model = SimpleNamespace(head=ExperimentHead(num_classes=2, in_channels=(8, 16, 32)).eval(),
                            event_encoder=LearnableLeakyEventEncoder(78, 2))
    maps = [torch.randn(2, c, h, h) for c, h in ((8, 8), (16, 4), (32, 2))]
    labels = torch.zeros(2, 2, 5)
    labels[0] = torch.tensor([[1, 12, 12, 8, 8], [0, 52, 52, 8, 8]])
    raw = torch.zeros(2, 2, 2, 64, 64)
    raw[0, 0, 0, 12, 12] = raw[0, 0, 0, 52, 52] = 2
    raw[0, 0, 1, 52, 52] = 1
    boxes = torch.tensor([[8, 8, 16, 16], [48, 48, 56, 56]])
    targets = [dict(boxes=boxes, priority=[.2, .8]), dict(boxes=boxes[:0], priority=[])]
    output, baseline = model.head(maps, labels)
    for arm in ("density", "retention"):
        with box_weighting(model, arm) as obj:
            obj.targets = targets
            model.event_encoder(raw)
            predictions, losses = model.head(maps, labels)
            assert obj.positive == obj.changed == 2 and set(obj.matches) == {0}
            assert set(obj.matches[0][1].tolist()) == {0, 1}
            assert torch.equal(predictions, output)
            assert torch.equal(losses["cls_loss"], baseline["cls_loss"])
            assert torch.equal(losses["giou_loss"], baseline["giou_loss"])
            assert not torch.equal(losses["conf_loss"], baseline["conf_loss"])
        _, restored = model.head(maps, labels)
        assert torch.equal(restored["loss"], baseline["loss"])


def verify_data(root):
    windows = [78, 85, 120]
    train, val = load_data(root, windows, 4, 2)
    manifest = json.loads(bench.MANIFEST.read_bytes())
    domains = find_domains(root)
    loader = EVCivilRawEventDetectionDataset.__new__(EVCivilRawEventDetectionDataset)
    loader.input_h = loader.input_w = 256
    loader.T = 16
    for split, datasets in (("train", train), ("val", val)):
        record, ts, _ = manifest["splits"][split][0]
        rel = Path(manifest["records"][record]["label"])
        lab = domains[rel.parts[0]].joinpath(*rel.parts[1:])
        ev = lab.with_name(lab.name.removesuffix("_label.npy") + "_events.h5")
        for window in windows:
            loader.samples = [dict(timestamp=ts, t0=ts-window*500, t1=ts+window*500,
                                   label_path=str(lab), event_path=str(ev))]
            raw, target = loader[0]
            trial, truth = datasets[window][0]
            assert torch.equal(raw, trial) and raw.max() > 1
            assert all(torch.equal(target[key], truth[key]) for key in ("boxes", "labels"))


def read(path):
    return json.loads(path.read_bytes())


def verify_checkpoint(path, expected, rows):
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["signature"][:4] == expected and state["rows"] == rows
    fingerprint = hashlib.sha256()
    for name, tensor in state["model"].items():
        fingerprint.update(name.encode())
        fingerprint.update(tensor.contiguous().numpy().tobytes())
    assert fingerprint.hexdigest() == rows[-1]["weights"]
    assert state["optimizer"]["state"] and "rng" in state
    return state["signature"][-1]


def verify_output(folder):
    protocol = read(folder / "protocol.json")
    cfg = protocol["config"]
    assert digest(cfg) == protocol["id"]
    for path, expected in cfg["sources"].items():
        assert hashlib.sha256((bench.ROOT / path).read_text(encoding="utf8").encode()).hexdigest() == expected
    all_rows = []
    for window in cfg["windows"]:
        base = folder / f"w{window}"
        cohort = read(base / "inputs.json")
        lock_id = digest([protocol["id"], cohort])
        assert cohort["train"]["windows"] == cfg["train_size"]
        assert cohort["val"]["windows"] == cfg["val_size"]
        for seed in cfg["seeds"]:
            parent = base / str(seed)
            common = read(parent / "warmup" / "history.json")
            assert len(common) == WARMUP
            initial = verify_checkpoint(parent / "warmup" / "latest.pth", (lock_id, window, seed, "warmup"), common)
            target = .8 * sum(r["train_firing"] for r in common) / WARMUP
            histories = {arm: read(parent / arm / "history.json") for arm in ARMS}
            check_pairing(histories, common)
            for arm, rows in histories.items():
                assert len(rows) == cfg["epochs"]
                assert verify_checkpoint(parent / arm / "latest.pth", (lock_id, window, seed, arm), rows) == initial
                assert all(r["steps"] == i * cfg["train_size"] // cfg["batch"]
                           for i, r in enumerate(rows, 1))
                assert all(math.isclose(r["target"], target) for r in rows[WARMUP:])
                for r in rows:
                    assert 0 <= r["coco"]["ap50_95"] <= 1 and 0 <= r["firing_rate"] <= 1
                    assert all(math.isfinite(v) and v > 0 for v in r["encoder_mean_abs_grad"])
                    assert math.isclose(r["detection_loss"] + r["penalty"], r["total_loss"], rel_tol=1e-6)
                assert (sum(r["penalty"] for r in rows) > 0) == (arm == "spike")
                if arm in ("density", "retention"):
                    assert sum(r["changed"] for r in rows[WARMUP:]) > 0
                    assert all(0 <= r["changed"] <= r["positives"] for r in rows[WARMUP:])
                assert all(rows[-1]["encoder"][k] != common[-1]["encoder"][k] for k in common[-1]["encoder"])
                all_rows.append(dict(window=window, seed=seed, **rows[-1]))
            assert read(parent / "final.json") == all_rows[-len(ARMS):]
    assert read(folder / "results.json") == dict(protocol=protocol["id"], rows=all_rows)
    print(f"Verified {len(all_rows)} final rows, matched orders, gradients, interventions and source hashes.")
    return cfg, all_rows


def write_report(folder, cfg, rows):
    lines = [
        "# ev-CIVIL LIF2 validation",
        "",
        f"Final epoch {cfg['epochs']} with {cfg['warmup']} shared warm-up epochs, "
        f"{cfg['train_size']} train windows, {cfg['val_size']} validation windows, "
        f"batch size {cfg['batch']} and {len(cfg['seeds'])} seed(s).",
        "",
        "The same recording centers are used across windows. Window duration changes the set of "
        "in-window labels. Each difference uses BCE at the same window and seed. AP differences "
        "are percentage points. Firing differences are relative to baseline. Firing measures "
        "backbone LIF activity and does not measure energy consumption.",
        "",
        "| Window | Seed | Loss | mAP50–95 | Δ mAP (pp) | AP50 | Firing | Δ firing | History |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    baseline = {(r["window"], r["seed"]): r for r in rows if r["arm"] == "bce"}
    for row in rows:
        window, seed, arm = row["window"], row["seed"], row["arm"]
        ref = baseline[window, seed]
        ap, firing = row["coco"]["ap50_95"], row["firing_rate"]
        delta = 100 * (ap - ref["coco"]["ap50_95"])
        change = f"{firing / ref['firing_rate'] - 1:+.2%}" if ref["firing_rate"] else "undefined"
        lines.append(f"| {window} ms | {seed} | {arm} | {ap:.4%} | {delta:+.4f} | "
                     f"{row['coco']['ap50']:.4%} | {firing:.4%} | {change} | "
                     f"[epochs](w{window}/{seed}/{arm}/history.json) |")
    lines.extend(["", "## Training diagnostics", "",
                  "| Window | Seed | Loss | τ (ms) | Event weight | Threshold | Spike target | "
                  "Mean penalty | Reweighted positives |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        enc = row["encoder"]
        target = f"{row['target']:.4%}" if row["arm"] == "spike" else "—"
        count = f"{row['changed']}/{row['positives']}" if "changed" in row else "—"
        lines.append(f"| {row['window']} ms | {row['seed']} | {row['arm']} | {enc['tau_ms']:.6f} | "
                     f"{enc['event_weight']:.6f} | {enc['v_th']:.6f} | {target} | "
                     f"{row['penalty']:.4f} | {count} |")
    lines.extend(["", "Training diagnostics use the final epoch. No test data was scored.",
                  "", "[Protocol](protocol.json) · [Final metrics](results.json)", ""])
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")
    print(f"Wrote {folder / 'report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=bench.ROOT / "data")
    parser.add_argument("--output", type=Path, help="Verify the completed run and render report.md")
    args = parser.parse_args()
    torch.set_num_threads(4)
    verify_weights()
    verify_signals()
    verify_head()
    verify_data(args.data)
    print("LIF2 input parity, retention updates, density ranks and matched-positive gradients passed.")
    if args.output:
        write_report(args.output, *verify_output(args.output))
