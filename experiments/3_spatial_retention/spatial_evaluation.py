"""Freeze validation decisions before opening any historical Field events."""
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

import evcivil_loss_comparison as base
import loss_comparison_evaluation as ev
import loss_comparison_report as reference
from convergence_data import file_digest, digest
from convergence_metrics import CLASS_NAMES, coco_metrics
from encoder_loss_data import bench, cached, field_counts, read, require
from encoder_loss_model import make_model
from encoder_loss_report import targets
from loss_comparison_core import summarize_weights
from loss_comparison_statistics import make_draws, multiplicities, payload
from spatial_io import group, verify
from spatial_loss import Regions
from spatial_protocol import (ALPHA, ARMS, LOCK_SHA, REGIONAL, SEEDS, low_coverage, membership, screen)
from spatial_train import train_all

COMBO = ARMS+("SPH",)
MAIN = {"S-BCE":("S","BCE"),"EQ-S":("EQ","S"),"SP-EQ":("SP","EQ"),
        "SP-S":("SP","S"),"SP-BCE":("SP","BCE"),"PAD-SP":("PAD","SP"),
        "R-BCE":("R","BCE"),"DEN-BCE":("DEN","BCE"),"H-BCE":("H","BCE"),
        "H-R":("H","R"),"H-DEN":("H","DEN"),"EQ-BCE":("EQ","BCE"),"PAD-BCE":("PAD","BCE")}
EXTRA = {"SPH-SP":("SPH","SP"),"SPH-H":("SPH","H"),"SPH-BCE":("SPH","BCE"),
         "SPH-SP-H+BCE":("SPH","SP","H","BCE")}


def evaluator():
    return {name:file_digest(Path(__file__).with_name(name+".py")) for name in (
        "spatial_evaluation","convergence_metrics","loss_comparison_evaluation","loss_comparison_statistics",
        "loss_comparison_report","encoder_loss_report","spatial_protocol")}


def snapshot(folder,p,arms):
    require(not p["config"]["smoke"],"Smoke cannot release candidates")
    runs,entries = {},[]
    for seed in SEEDS:
        runs[str(seed)],selected = group(folder,p,seed,arms)
        for e in selected:
            rows = runs[str(seed)][e["arm"]]
            require(len(rows)==8 and rows[-1]["step"]==2048 and all(r["runtime"]==p["runtime"] for r in rows),
                    f"Unpaired history {seed}/{e['arm']}")
            entries.append(dict(e,last_ap=rows[-1]["coco"]["ap50_95"],last_weights=rows[-1]["weights"]))
    require(len(entries)==3*len(arms),"Incomplete matrix")
    return dict(protocol=p["id"],selection=LOCK_SHA,encoder=p["config"]["encoder"],seeds=list(SEEDS),
                config_hash=digest(p["config"]),evaluator=evaluator(),runs=entries),runs


def validation_entry(e):
    return dict(e,sha256=e["latest_sha256"],weights=e["last_weights"],
                path=Path(e["path"]).with_name("latest.pth").as_posix())


def collect(model,ds):
    """Run the event-only forward. Label-derived regional counts are detached observers."""
    regions = Regions()
    count = 0
    def before(_module,args):
        nonlocal count
        n = len(args[0])
        regions.start([t for _,_,t in ds.items[count:count+n]])
        count += n
    def after(_module,_args,_out):
        regions.finish()
    h1 = model.backbone.register_forward_pre_hook(before)
    h2 = model.backbone.register_forward_hook(after)
    try:
        with regions.attach(model):
            observations = ev.infer(model,ds)
    finally:
        h1.remove()
        h2.remove()
    require(len(ds)==count==model.calls*bench.BATCH,"Missed or duplicate forward")
    regions = regions.summary()
    for key in ("spikes","elements"):
        require(sum(x[key] for x in observations)==sum(regions[key]),"Activity mismatch "+key)
    return observations,regions


def infer(folder,p,sub,seal,entries,ds,truth):
    require(base.runtime()==p["runtime"],"Restore the matching runtime for inference")
    for e in entries:
        path = ev.evidence_path(folder/sub,e)
        region_path = path.with_name("regions.json")
        if not path.exists():
            require(not (folder/"evidence.json").exists(),"Missing sealed predictions")
            path.parent.mkdir(parents=True,exist_ok=True)
            weights = folder/e["path"]
            require(file_digest(weights)==e["sha256"],"Selected checkpoint changed")
            state = torch.load(weights,map_location="cpu",weights_only=True)
            model = make_model(e["seed"],"learnable")
            model.load_state_dict(state["model"])
            require(bench.weight_hash(model)==e["weights"],"Model integrity mismatch")
            obs,regions = collect(model,ds)
            ev.locked(region_path,regions)
            ev.save_predictions(path,seal,e,digest(truth),obs)
            del model,state
        obs,runtime = ev.load_predictions(path,seal,e,truth)
        require(runtime==p["runtime"] and region_path.is_file(),"Missing diagnostics or mismatched runtime")
        print(sub,e["seed"],e["arm"],len(obs),"verified",flush=True)


def weights_and_activity(arm,history):
    batches = [b for r in history[2:] for b in r["anchor_batches"]]
    stats = summarize_weights(batches)
    if batches:
        edges = np.linspace(.5,1.5,11)
        values = np.array([w for batch in batches for w in batch["weights"]])
        require(np.all((values>=.49999)&(values<=1.50001)),"Weights outside allowed range")
        counts,_ = np.histogram(np.clip(values,.5,1.5),edges)
        stats["histogram"] = dict(edges=edges.tolist(),counts=counts.tolist())
    stats["neutral_fraction"] = 1-stats["changed"]/max(1,stats["positive"]) if batches else None
    if batches and all("gt" in b for b in batches):
        for k in ("gt","matched"):
            stats[k] = dict(sum((Counter(b[k]) for b in batches),Counter()))
        stats["uniform_batches"] = sum(x["uniform"] for x in batches)
    active = True
    if arm in ALPHA:
        active = stats["changed"]>0
    if arm in REGIONAL or arm=="S":
        active = active and any(r["penalty"]>0 and r["penalized_fraction"]>0 for r in history[2:])
    return stats,active


def points(folder,p,seal,runs,arms):
    truth = read(folder/"val/targets.json")
    fit = read(folder/"train_fit.json")
    cut = fit["retention_median"]
    require(digest(membership(truth["targets"],cut))==p["membership"] and truth["split"]=="val"
            and truth["protocol"]==p["id"],"Changed validation targets")
    table = {}
    for item in seal["runs"]:
        if item["arm"] not in arms:
            continue
        e = validation_entry(item)
        s,arm = str(e["seed"]),e["arm"]
        rows = runs[s][arm]
        last = rows[-1]
        path = ev.evidence_path(folder/"val",e)
        obs,env = ev.load_predictions(path,truth["binding"],e,truth)
        rate = sum(x["spikes"] for x in obs)/sum(x["elements"] for x in obs)
        metrics = coco_metrics(*payload(truth["targets"],obs))
        require(metrics==last["coco"] and rate==last["firing_rate"] and env==p["runtime"],
                f"Epoch 8 replay changed {s}/{arm}")
        stats,active = weights_and_activity(arm,rows)
        weak = low_coverage(truth["targets"],obs,cut)
        table.setdefault(s,{})[arm] = dict(epoch=8,split="val",paired=True,active=active,
                ap=metrics["ap50_95"],firing=rate,delta=stats["delta"],weak=weak,
                predictions=file_digest(path),weights=stats)
    return table


def contrasts(scores,distributions=None):
    tests = dict(MAIN)
    if "SPH" in next(iter(scores.values())):
        tests.update(EXTRA)
    out = {}
    for name,arms in tests.items():
        row = {}
        for i,metric in enumerate(("ap","firing")):
            def difference(group):
                gap = group[arms[0]]-group[arms[1]]
                return gap if len(arms)==2 else gap-(group[arms[2]]-group[arms[3]])
            by_seed,draws,bases = {},[],[]
            for s,g in scores.items():
                values = {a:g[a][metric] for a in arms}
                diff = difference(values)
                denom = values[arms[1]] if len(arms)==2 else None
                by_seed[s] = dict(pp=100*diff,relative_pct=100*diff/denom if denom and denom>0 else None)
                if denom is not None:
                    bases.append(denom)
                if distributions is not None:
                    draws.append(difference({a:distributions[s][a][:,i] for a in arms}))
            pp = mean(v["pp"] for v in by_seed.values())
            result = dict(pp=pp,relative_pct=pp/mean(bases) if bases and mean(bases)>0 else None,
                          seeds=by_seed)
            if draws:
                d = np.mean(draws,axis=0)
                d = d[np.isfinite(d)]
                result.update(valid=len(d),ci95_pp=(np.percentile(d,[2.5,97.5])*100).tolist()
                              if len(d)>=4750 else None)
            row[metric] = result
        out[name] = row
    return out


def screen_record(folder,p,seal,runs):
    pts = points(folder,p,seal,runs,ARMS)
    return dict(matrix=seal,points=pts,decision=screen(pts),effects=contrasts(pts),
                validation_targets=file_digest(folder/"val/targets.json"))


def candidate_record(folder,p,record,seal):
    decision = record["decision"]
    require(decision==screen(record["points"]),"Invalid candidate decision")
    combo = decision["run_sph"]
    require(combo or not list((folder/"runs").glob("*/SPH")),"Unexpected exploratory run")
    require(len(seal["runs"])==(27 if combo else 24),"Wrong final budget")
    return dict(**seal,level="pilot",candidates=decision["candidates"],decision=decision,
                exploration="SPH" if combo else None,screening=digest(record),runtime=p["runtime"],
                cohort=p["field_hash"],source=p["config"]["sources"],parent=p["parent"],
                validation_membership=p["membership"],train_fit=p["cache"]["reference"]["train_fit"])


def verify_lock(folder,p,replay=False):
    require(verify(folder,False)==p,"Protocol changed")
    record = read(folder/"screening.json")
    arms = COMBO if record["decision"]["run_sph"] else ARMS
    seal,runs = snapshot(folder,p,arms)
    matrix = dict(seal,runs=[e for e in seal["runs"] if e["arm"] in ARMS])
    require(record["matrix"]==matrix and record["decision"]==screen(record["points"])
            and record["effects"]==contrasts(record["points"]),"Screening or checkpoint mismatch")
    require(file_digest(folder/"val/targets.json")==record["validation_targets"],"Wrong validation cohort")
    if replay:
        require(screen_record(folder,p,matrix,runs)==record,"Validation replay disagrees")
    locked = read(folder/"candidates_locked.json")
    require(candidate_record(folder,p,record,seal)==locked,"Changed candidates, code or evaluator")
    return locked,runs


def read_candidates(folder):
    """Return the eligible Phase 4 names after replaying the saved validation evidence."""
    p = verify(folder,False)
    lock,_ = verify_lock(folder,p,replay=True)
    return list(lock["candidates"])


def schedule(folder,p,val):
    initial,runs = snapshot(folder,p,ARMS)
    sub = folder/"val"
    sub.mkdir(exist_ok=True)
    truth = dict(protocol=p["id"],split="val",targets=targets(val),binding=initial)
    require(digest(membership(truth["targets"],read(folder/"train_fit.json")["retention_median"]))==
            p["membership"],"Validation GT changed")
    ev.locked(sub/"targets.json",truth)
    infer(folder,p,"val",initial,[validation_entry(e) for e in initial["runs"]],val,truth)
    record = screen_record(folder,p,initial,runs)
    ev.locked(folder/"screening.json",record)
    decision = record["decision"]
    print("Validation decision",decision["candidates"],decision["failed"],flush=True)
    seal = initial
    if decision["run_sph"]:
        if not (folder/"candidates_locked.json").exists():
            train_all(folder,p,combination=True)
        seal,runs = snapshot(folder,p,COMBO)
        infer(folder,p,"val",initial,[validation_entry(e) for e in seal["runs"] if e["arm"]=="SPH"],val,truth)
        points(folder,p,seal,runs,("SPH",))
    result = candidate_record(folder,p,record,seal)
    ev.locked(folder/"candidates_locked.json",result)
    print("Sealed",digest(result),len(seal["runs"]),"before Field",flush=True)
    return result


def field_dataset(folder,p,data,val,lock):
    require(read(folder/"candidates_locked.json")==lock,"Missing candidate lock")
    audit = read(folder/"field_manifest.json")
    require(digest(audit)==p["field_hash"],"Field cohort changed")
    sub = folder/"evaluation"
    sub.mkdir(exist_ok=True)
    saved = read(sub/"targets.json") if (sub/"targets.json").exists() else {}
    level = saved.get("split",audit["level"])
    reason = saved.get("reason",audit.get("reason"))
    if level=="field_reused":
        try:
            require(len(audit["records"])==32 and len(audit["rows"])==256,"Incomplete historical set")
            ds = field_counts(data,audit)
        except (OSError,KeyError,ValueError) as exc:
            if saved:
                raise
            level,reason = "validation_only",str(exc)
    if level=="validation_only":
        ds = val
    rows = targets(ds)
    truth = dict(protocol=p["id"],split=level,reason=reason,counts=ds.stats["sha256"],targets=rows,
                 binding=digest(lock),groups=membership(rows,read(folder/"train_fit.json")["retention_median"]))
    ev.locked(sub/"targets.json",truth)
    return ds,truth


def index(folder,lock):
    paths = [folder/k for k in ("screening.json","candidates_locked.json","encoder_selection.json",
             "validation_groups.json","protocol.json","field_manifest.json","reuse_audit.json","train_fit.json")]
    for sub in ("val","evaluation"):
        paths.append(folder/sub/"targets.json")
        for e in lock["runs"]:
            path = ev.evidence_path(folder/sub,e)
            paths.extend([path,path.with_name("regions.json")])
    return {f.relative_to(folder).as_posix():file_digest(f) for f in paths}


def evaluate(folder,p,data):
    require(not p["config"]["smoke"],"No official evaluation on smoke")
    if (folder/"evidence.json").is_file():
        lock,_ = verify_lock(folder,p,True)
        require(index(folder,lock)==read(folder/"evidence.json"),"Changed evidence")
        return
    require(not (folder/"evaluation").exists() or (folder/"candidates_locked.json").exists(),
            "Historical evaluation without prior candidate lock")
    _,val = cached(folder,False)
    lock = schedule(folder,p,val)
    ds,truth = field_dataset(folder,p,data,val,lock)
    print("Pilot",truth["split"],len(ds),truth["reason"],flush=True)
    infer(folder,p,"evaluation",lock,lock["runs"],ds,truth)
    ev.locked(folder/"evidence.json",index(folder,lock))


def check_truth(folder,p,truth,sub):
    t = truth["targets"]
    require(truth["protocol"]==p["id"] and len({v["id"] for v in t})==len(t),"Wrong or duplicate samples")
    if sub=="val" or truth["split"]=="validation_only":
        require(len(t)==192 and digest(membership(t,read(folder/"train_fit.json")["retention_median"]))==
                p["membership"],"Validation members changed")
        require(digest([r["id"] for r in t])==p["cache"]["reference"]["splits"]["val"]["ids_hash"],
                "Validation ID mismatch")
        return {}
    field = read(folder/"field_manifest.json")
    require(len(t)==256 and len(field["records"])==32 and truth["split"]=="field_reused","Wrong Field sample")
    for row,(rec,ts,gt) in zip(t,field["rows"],strict=True):
        require(row["record"]==rec and row["id"]==f'{field["records"][rec]["label"]}:{ts}'
                and digest([row["boxes"],row["labels"]])==gt,"Changed Field GT")
    return field["records"]


def summarize_region(region):
    n,m = region["spikes"],region["elements"]
    for key in ("spikes","elements"):
        require([sum(v[key][i] for v in region["layers"].values()) for i in range(2)]==region[key],
                "Layer totals changed")
    return dict(fg=n[0]/m[0] if m[0] else None,bg=n[1]/m[1] if m[1] else None,
                fraction=m[0]/sum(m),spikes=n,elements=m,absent=region["absent"])


def analyze(folder,p,lock,runs,sub):
    truth = read(folder/sub/"targets.json")
    records = check_truth(folder,p,truth,sub)
    cut = read(folder/"train_fit.json")["retention_median"]
    val = sub=="val"
    seal = read(folder/"screening.json")["matrix"] if val else lock
    require(truth["binding"]==(seal if val else digest(lock)),"Prediction identity changed")
    draws = make_draws(truth["targets"],records,5000,84017)
    ev.locked(folder/sub/"bootstrap_draws.json",draws)
    weights = multiplicities(draws)
    scores,samples = {},{}
    denominators = None
    for item in lock["runs"]:
        e = validation_entry(item) if val else item
        s,a = str(e["seed"]),e["arm"]
        result,distribution = reference.score_run(folder/sub,seal,e,truth,draws,weights,cut)
        require(result["runtime"]==p["runtime"] and result["verified_repeated_draw"],"Unverified COCO draw")
        if val:
            row = runs[s][a][-1]
            require(row["coco"]["ap50_95"]==result["ap50_95"] and row["firing_rate"]==result["firing"],
                    "Validation differs")
        counts = {k:v[1] for k,v in result["activity"].items()}
        require(denominators is None or denominators==counts,"Unequal per-recording exposure")
        denominators = counts
        region = read(ev.evidence_path(folder/sub,e).with_name("regions.json"))
        result["region"] = summarize_region(region)
        require(sum(region["spikes"])/sum(region["elements"])==result["firing"],"Regional firing mismatch")
        scores.setdefault(s,{})[a] = dict(result,ap=result["ap50_95"])
        samples.setdefault(s,{})[a] = distribution
        print("Scored",sub,s,a,result["ap50_95"],result["firing"],flush=True)
    summary = {}
    arms = tuple(next(iter(scores.values())))
    for a in arms:
        group_scores = [g[a] for g in scores.values()]
        row = reference.average(group_scores)
        row["diagnostics"] = reference.aggregate_diagnostics(scores,a)
        row["region"] = {k:reference.mean([r["region"][k] for r in group_scores]) for k in ("fg","bg","fraction")}
        summary[a] = row
    effects = contrasts(scores,samples)
    if val:
        record = read(folder/"screening.json")
        for name,test in record["effects"].items():
            for k in ("ap","firing"):
                require(all(effects[name][k][key]==v for key,v in test[k].items()),"Changed ablation")
    return dict(split=truth["split"],reason=truth.get("reason"),means=summary,seeds=scores,effects=effects,
                bootstrap=dict(draws=5000,seed=84017,sha256=digest(draws),records=len(draws["records"])),
                windows=len(truth["targets"]),membership=digest(membership(truth["targets"],cut)))


def report(folder,p):
    from spatial_output import publish
    lock,runs = verify_lock(folder,p,True)
    require(index(folder,lock)==read(folder/"evidence.json"),"Evidence differs from lock")
    metrics = {sub:analyze(folder,p,lock,runs,sub) for sub in ("val","evaluation")}
    publish(folder,p,lock,runs,metrics)
