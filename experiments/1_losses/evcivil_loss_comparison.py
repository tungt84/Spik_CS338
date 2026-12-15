"""E00 W60 paired loss comparison. Run preflight, smoke, train, evaluate and report.

Use a different --output for smoke. Full preflight locks the 1,024/192 cohort,
train-only statistics, Field census and sources. field_independent permits formal
testing, field_reused and validation_only support descriptive pilots only. Run
train again to resume the last complete epoch. Use pack for private Kaggle backup.
"""
import argparse
import gc
import hashlib
import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock

import evcivil_loss_convergence as bench
from convergence_data import digest, file_digest
from evcivil_spike_efficiency import save_state, source_hashes as base_sources
from loss_comparison_core import (comparable, make_model, spike_target, state_hash,
                                  summarize_weights, train_epoch)
from loss_comparison_data import build_cache, cached, read
from loss_comparison_field import census


ROOT = bench.ROOT
ORDERS = {11027: "BSRD", 24029: "SRDB", 37031: "RDBS"}
DEFAULT = ROOT / "pilot_runs" / "loss-comparison-w60"


def sources():
    files = base_sources()
    for name in ("evcivil_loss_comparison", "loss_comparison_core", "loss_comparison_data",
                 "loss_comparison_field", "leaky_windows", "lif2_signals"):
        rel = "experiments/" + name + ".py"
        files[rel] = hashlib.sha256((ROOT/rel).read_text(encoding="utf8").encode()).hexdigest()
    return files


def runtime():
    return dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                python=platform.python_version(), torch=str(torch.__version__),
                **{k:version(k) for k in ("numpy","spikingjelly","pycocotools","torchvision","h5py")})


def config(smoke):
    return dict(smoke=smoke, orders={"11027":"BSRD"} if smoke else {str(k):v for k,v in ORDERS.items()},
                window_ms=60, bins=16, size=256, causal=True, encoder="E00", decay=.3, event_weight=.8,
                threshold=1., encoder_reset=False, model="Spikformer-LIF YOLOX", width=64, depth=1,
                heads=4, backend="torch", precision="FP32", optimizer="AdamW", lr=.0001, weight_decay=.0001,
                train=8 if smoke else 1024, val=4 if smoke else 192, batch=4, epochs=3 if smoke else 8,
                warmup_epochs=2, warmup_updates=4 if smoke else 512, spike_weight=100., target_ratio=.8,
                box_target_delta=.1, box_weight_bounds=[.5,1.5], min_delta=.05, max_delta_gap=.01,
                schedule="BCE epochs 1-2. B unchanged, S excess train LIF penalty, R/D positive objectness",
                gates=["P_S - 0.95 P_B","0.80 F_B - F_S","P_R - P_B","P_D - P_B","P_R - P_D"],
                combination="S passes both point gates, valid delta, best positive R/D vs B on val final, tie R",
                selection="highest validation mAP50-95, earliest tie", bootstrap=5000,
                bootstrap_seed=84017, min_valid_bootstrap=4750, confidence=[.95,.99],
                score_thr=.001, nms_iou=.5, max_det=300, coco_max_dets=[1,10,100], sources=sources())


def field_status(folder, smoke):
    if smoke:
        return dict(level="validation_only", independent="smoke", rows=[], records={})
    audit = read(folder/"field_manifest.json")
    for name, key in (("candidates","candidates_hash"), ("exclusions","exclusion_hash")):
        if digest(read(folder/(name+".json"))) != audit[key]:
            raise ValueError(f"Changed Field {name}")
    return audit


def verify_protocol(folder, smoke, *, reference_hash=None):
    protocol = read(folder/"protocol.json")
    cfg = protocol["config"]
    # Importing a sealed parent requires the exact original configuration, including sources.
    if reference_hash is not None:
        if smoke or digest(cfg) != reference_hash:
            raise ValueError("Different sealed reference configuration")
    elif cfg != config(smoke):
        raise ValueError("Training settings, seed order or source mismatch. Use a new run directory.")
    cache = read(folder/"cache.json")
    if cache["smoke"] != smoke or cache != protocol["cache"] or cache["manifest"] != digest(read(bench.MANIFEST)):
        raise ValueError("Manifest or cache mismatch")
    if digest(field_status(folder, smoke)) != protocol["field_hash"]:
        raise ValueError("Field selection changed")
    if digest([cfg, cache, protocol["field_hash"]]) != protocol["id"]:
        raise ValueError("Protocol identity mismatch")
    return protocol


def prepare(args, smoke=False):
    folder = args.output
    if (folder/"protocol.json").exists():
        protocol = verify_protocol(folder, smoke)
    else:
        if any(folder.glob("*/*/latest.pth")):
            raise ValueError("Missing experiment protocol for existing checkpoints")
        if not smoke and not (folder/"field_manifest.json").exists():
            census(args.data, folder, args.history)
        field = field_status(folder, smoke)
        if not (folder/"cache.json").exists():
            build_cache(args.data, folder, smoke)
        cache = read(folder/"cache.json")
        if cache["smoke"] != smoke:
            raise ValueError("Smoke and experiment require different folders")
        cfg = config(smoke)
        identity = digest([cfg, cache, digest(field)])
        protocol = dict(id=identity, config=cfg, cache=cache, field_hash=digest(field),
                        evidence=field["level"], runtime=runtime(), command=sys.argv, interpreter=sys.executable)
    for name in ("train", "val"):
        ds = cached(folder, protocol["cache"], name)
        if len(ds) != protocol["config"][name]:
            raise ValueError(f"Wrong {name} split")
    if not (folder/"protocol.json").exists():
        bench.write_json(folder/"protocol.json", protocol)
    print(f"Locked {protocol['id']} evidence={protocol['evidence']} {protocol['runtime']}", flush=True)
    return protocol


def threshold(rows, cfg):
    if len(rows) < 2:
        return None
    if rows[1]["step"] != cfg["warmup_updates"]:
        raise ValueError("Wrong number of warm-up updates")
    return spike_target(sum(r["train_spikes"] for r in rows[:2]), sum(r["train_elements"] for r in rows[:2]))


def validate_rows(rows, protocol, seed, arm, complete=True):
    cfg = protocol["config"]
    if not rows or len(rows) > cfg["epochs"] or (complete and len(rows) != cfg["epochs"]):
        raise ValueError(f"Incomplete run {seed}/{arm}")
    for i, row in enumerate(rows, 1):
        expected = torch.randperm(cfg["train"], generator=torch.Generator().manual_seed(seed+i-1)).tolist()
        if (row["epoch"] != i or row["step"] != i*cfg["train"]//cfg["batch"]
                or row["batches"] != [expected[k:k+cfg["batch"]] for k in range(0,len(expected),cfg["batch"])]
                or row["val_count"] != cfg["val"] or row["input_hash"] != digest(protocol["cache"])
                or row["protocol"] != protocol["id"] or row["seed"] != seed or row["arm"] != arm):
            raise ValueError(f"Mismatched cohort, step or identity at {seed}/{arm}/{i}")
        if (row["target"] != threshold(rows[:i],cfg) or row["train_elements"] <= 0
                or row["train_firing"] != row["train_spikes"]/row["train_elements"]
                or not 0 <= row["coco"]["ap50_95"] <= 1 or not 0 <= row["firing_rate"] <= 1):
            raise ValueError(f"Invalid metrics or threshold at {seed}/{arm}/{i}")
        if (i <= 2 or "S" not in arm) and row["penalty"] != 0:
            raise ValueError("Unexpected penalty")
        if summarize_weights(row["anchor_batches"]) != row["weight_stats"]:
            raise ValueError("Weight distribution mismatch")
        if bool(row["anchor_batches"]) != (i > 2 and any(a in arm for a in "RD")):
            raise ValueError("Unexpected objectness schedule")


def run_arm(train, val, folder, seed, arm, protocol, stop, environment):
    cfg = protocol["config"]
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder/"latest.pth"
    model = make_model(seed)
    initial = bench.weight_hash(model)
    sig = (protocol["id"], seed, arm, initial)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rows, best = [], None
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        if state["signature"] != sig:
            raise ValueError(f"Protocol, seed, arm or initialization mismatch: {latest}")
        rows, best = state["history"], state["best"]
        validate_rows(rows, protocol, seed, arm, complete=False)
        model.load_state_dict(state["model"])
        if (bench.weight_hash(model) != rows[-1]["weights"] or state_hash(state["optimizer"]) != rows[-1]["optimizer"]
                or state_hash(state["rng"]) != rows[-1]["rng"] or state["target"] != threshold(rows,cfg)):
            raise ValueError("Corrupt checkpoint")
        opt.load_state_dict(state["optimizer"])
        bench.restore_rng(state["rng"])
        print(f"Restored {latest} at epoch {len(rows)}", flush=True)
        save_state(folder/"best.pth",best)
        bench.write_json(folder/"history.json",rows)
        del state
    for epoch in range(len(rows)+1,stop+1):
        start = time.perf_counter()
        stats = train_epoch(model,opt,train,seed,epoch,arm,threshold(rows,cfg))
        train_s = time.perf_counter()-start
        metrics, rate = bench.evaluate(model,val,"cuda")
        rng = bench.rng_state()
        row = dict(epoch=epoch, step=epoch*len(train)//bench.BATCH, seed=seed, arm=arm, protocol=protocol["id"],
                   initial=initial, input_hash=digest(protocol["cache"]), weights=bench.weight_hash(model),
                   optimizer=state_hash(opt.state_dict()), rng=state_hash(rng), val_count=len(val), coco=metrics,
                   firing_rate=rate, train_s=train_s, elapsed_s=time.perf_counter()-start,
                   runtime=environment, **stats)
        rows.append(row)
        row["target"] = threshold(rows,cfg)
        validate_rows(rows, protocol, seed, arm, complete=False)
        if epoch == 2:
            for path in folder.parent.glob("*/history.json"):
                other = read(path)
                if len(other)>=2 and prefix(other) != prefix(rows):
                    raise ValueError(f"Warm-up differs from {path}")
        ap = metrics["ap50_95"]
        if best is None or ap > best["ap"]:
            best = dict(signature=sig, epoch=epoch, ap=ap, model={k:v.detach().cpu() for k,v in model.state_dict().items()})
        state = dict(signature=sig, history=rows, best=best, model=model.state_dict(), optimizer=opt.state_dict(),
                     rng=rng, target=row["target"], step=row["step"],
                     warm_counts=[sum(r[k] for r in rows[:2]) for k in ("train_spikes","train_elements")])
        save_state(latest,state)
        if best["epoch"]==epoch:
            save_state(folder/"best.pth", best)
        bench.write_json(folder/"history.json",rows)
        print(f"{seed} {arm} epoch {epoch}/{cfg['epochs']} step {row['step']} AP {ap:.4%} "
              f"firing {rate:.4%} penalty {stats['penalty']:.5f} delta {stats['weight_stats']['delta']:.4f} "
              f"elapsed {row['elapsed_s']:.1f}s",flush=True)
        del state
    return rows


def prefix(rows):
    return [[r[k] for k in ("initial","input_hash","weights","rng","optimizer","batches",
                             "train_spikes","train_elements","target")] for r in rows[:2]]


def histories(folder, protocol, extra=None):
    all_runs = {}
    for key, order in protocol["config"]["orders"].items():
        seed = int(key)
        group = {}
        for arm in list(order)+([extra] if extra else []):
            rows = read(folder/key/arm/"history.json")
            validate_rows(rows,protocol,seed,arm)
            if group and prefix(rows) != prefix(next(iter(group.values()))):
                raise ValueError(f"Unmatched warm-up {seed}/{arm}")
            group[arm] = rows
        all_runs[seed] = group
    return all_runs


def decide(runs):
    intensity, scores = {}, {}
    for seed, group in runs.items():
        values = {k:summarize_weights([b for r in group[k][2:] for b in r["anchor_batches"]]) for k in "RD"}
        values["valid"] = comparable(values["R"]["delta"],values["D"]["delta"])
        intensity[str(seed)] = values
    for k in "BSRD":
        scores[k] = dict(ap=sum(group[k][-1]["coco"]["ap50_95"] for group in runs.values())/len(runs),
                         firing=sum(group[k][-1]["firing_rate"] for group in runs.values())/len(runs))
    b,s = scores["B"], scores["S"]
    conditions = dict(quality=b["ap"]>0 and s["ap"]>=.95*b["ap"],
                      activity=b["firing"]>0 and s["firing"]<=.8*b["firing"],
                      intensity=all(v["valid"] for v in intensity.values()),
                      box_improved=max(scores[k]["ap"] for k in "RD")>b["ap"])
    extra = ("SR" if scores["R"]["ap"] >= scores["D"]["ap"] else "SD") if all(conditions.values()) else None
    return dict(validation=scores, intensity=intensity, conditions=conditions, extra=extra,
                failed=[k for k,v in conditions.items() if not v])


def train(args, protocol):
    folder, cfg = args.output, protocol["config"]
    stop = args.stop_after_epoch or cfg["epochs"]
    if not 1 <= stop <= cfg["epochs"]:
        raise ValueError("Stop outside experiment budget")
    existing = sorted(folder.glob("*/*/latest.pth"))
    print(f"{len(existing)} checkpoints under {folder}", flush=True)
    for path in existing:
        print(path, flush=True)
    train_data, val = (cached(folder,protocol["cache"],name) for name in ("train","val"))
    environment = runtime()
    print(environment,flush=True)
    def execute(key,arm):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            run_arm(train_data,val,folder/key/arm,int(key),arm,protocol,stop,environment)
        except Exception as exc:
            path = folder/key/arm/"history.json"
            bench.write_json(folder/"failure.json", dict(seed=key, arm=arm, error=str(exc),
                             last_saved_step=read(path)[-1]["step"] if path.exists() else 0))
            raise
    for key,order in cfg["orders"].items():
        for arm in order:
            execute(key,arm)
    if stop < cfg["epochs"]:
        return
    runs = histories(folder,protocol)
    if cfg["smoke"]:
        print("All four smoke arms matched.",flush=True)
        return
    decision = decide(runs)
    path = folder/"combination.json"
    if path.exists() and read(path) != decision:
        raise ValueError("Locked combination decision changed")
    bench.write_json(path,decision)
    print("Combination:",decision["extra"],decision["failed"],flush=True)
    if decision["extra"]:
        for key in cfg["orders"]:
            execute(key,decision["extra"])
        histories(folder,protocol,decision["extra"])
    print("Training complete. Selection must be sealed before Field evaluation.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight","smoke","train","evaluate","report","pack"])
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--history",type=Path,default=ROOT/"pilot_runs")
    parser.add_argument("--output",type=Path,required=True,help="One run directory, unique per protocol")
    parser.add_argument("--stop-after-epoch",type=int)
    parser.add_argument("--archive",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.output/"run.lock"),timeout=0):
        if args.action in ("smoke","preflight"):
            protocol = prepare(args, args.action=="smoke")
        else:
            protocol = verify_protocol(args.output,False)
        if args.action in ("train","smoke"):
            train(args,protocol)
        elif args.action in ("evaluate","report"):
            from loss_comparison_evaluation import evaluate, report
            if args.action=="evaluate":
                evaluate(args.data,args.output,protocol)
            else:
                report(args.output,protocol)
        elif args.action=="pack":
            from pack_loss_comparison import pack
            pack(args.output,protocol,args.archive)


if __name__=="__main__":
    main()
