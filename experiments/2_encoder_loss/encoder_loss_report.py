"""Phase 2 validation lock, post-selection inference and reproducible reporting."""
from pathlib import Path

import numpy as np
import torch

import evcivil_encoder_loss_comparison as runner
import evcivil_loss_comparison as original
import loss_comparison_evaluation as ev
import loss_comparison_report as reference
from convergence_data import digest, file_digest
from encoder_loss_analysis import choose, intensity
from encoder_loss_audit import inventory
from encoder_loss_data import bench, cached, field_counts, read, require
from encoder_loss_model import ARMS, make_model
from loss_comparison_statistics import make_draws, multiplicities


def selection(folder,p):
    require(not p["config"]["smoke"] and runner.verify_protocol(folder,False)==p,
            "Phase 3 needs a complete Phase 2 protocol")
    runs,entries = {},[]
    for seed in original.ORDERS:
        runs[seed],selected = runner.check_seed(folder,p,seed)
        entries.extend(selected)
    require(len(entries)==18 and len({e["key"] for e in entries})==18,"Incomplete matrix")
    require(all(row["runtime"]==p["runtime"] for g in runs.values()
                for rows in g.values() for row in rows),"Mixed training environments")
    decision = choose(runs)
    files = ("encoder_loss_report","encoder_loss_analysis","loss_comparison_evaluation",
             "loss_comparison_statistics","loss_comparison_report","convergence_metrics")
    evaluator = {name:file_digest(Path(__file__).with_name(name+".py")) for name in files}
    hashes = {name:file_digest(folder/name) for name in ("protocol.json","reuse_audit.json",
              "cache.json","train_fit.json","field_manifest.json")}
    seal = dict(protocol=p["id"],files=hashes,sources=p["config"]["sources"],
                field_hash=p["field_hash"],cache_hash=digest(p["cache"]),runtime=p["runtime"],
                evaluator=evaluator,decision=decision,encoder=decision["encoder"],
                runs=entries,level="pilot",intensity=intensity(runs))
    return seal,runs


def verify_seal(folder,p):
    actual = read(folder/"encoder_selection.json")
    expected,runs = selection(folder,p)
    require(actual==expected,"Encoder decision, checkpoint or selection hash changed")
    return actual,runs


def read_choice(folder,expected_encoder=None,expected_seeds=None):
    """Read-only entry point for the next phase. Reconstruct the decision from locked runs."""
    p = runner.verify_protocol(folder,False)
    seal,_ = verify_seal(folder,p)
    decision = seal["decision"]
    if expected_encoder is not None:
        require(seal["encoder"]==expected_encoder,"Wrong encoder for Phase 3")
    if expected_seeds is not None:
        require(decision["seeds"]==list(expected_seeds),"Wrong seeds for Phase 3")
    return decision


def targets(dataset):
    return [dict(id=t["id"],record=t["record"],lighting=t["lighting"],signals=t["signals"],
                 boxes=t["boxes"].tolist(),labels=t["labels"].tolist()) for _,_,t in dataset.items]


def validate_truth(folder,p,seal,truth):
    rows = truth["targets"]
    field = read(folder/"field_manifest.json")
    require(truth["selection"]==digest(seal) and truth["ids"]==digest([t["id"] for t in rows])
            and len(set(t["id"] for t in rows))==len(rows),"Changed or duplicate evaluation windows")
    if truth["level"]=="validation_only":
        require(bool(truth["reason"]),"Missing fallback reason")
        _,val = cached(folder,False)
        require(rows==targets(val) and truth["counts"]==val.stats["sha256"],"Wrong validation subset")
    else:
        require(truth["level"]==field["level"]=="field_reused" and len(rows)==256
                and len(set(t["record"] for t in rows))==32,"Incorrect Field cohort")
        for (rec,ts,gt),t in zip(field["rows"],rows,strict=True):
            require(t["record"]==rec and t["id"]==f'{field["records"][rec]["label"]}:{ts}'
                    and digest([t["boxes"],t["labels"]])==gt, f"Field GT mismatch {rec}")
    require(p["field_hash"]==digest(field),"Cohort definition changed")


def dataset_after_lock(data,folder,p,seal):
    require(read(folder/"encoder_selection.json")==seal,"Seal before opening Field")
    field = read(folder/"field_manifest.json")
    recorded = read(folder/"targets.json") if (folder/"targets.json").exists() else {}
    level = recorded.get("level",field["level"])
    reason = recorded.get("reason",field.get("reason"))
    if level=="field_reused":
        try:
            dataset = field_counts(data,field)
        except (FileNotFoundError,ValueError,KeyError,OSError) as error:
            if recorded:
                raise
            level,reason = "validation_only",str(error)
    if level=="validation_only":
        _,dataset = cached(folder,False)
    rows = targets(dataset)
    truth = dict(selection=digest(seal),level=level,reason=reason,counts=dataset.stats["sha256"],
                 ids=digest([r["id"] for r in rows]),targets=rows)
    validate_truth(folder,p,seal,truth)
    ev.locked(folder/"targets.json",truth)
    return dataset,truth


def prior_predictions(old,folder,truth,seal):
    if not any(e["imported"] for e in seal["runs"]) or truth["level"]!="field_reused":
        return None
    try:
        audit = read(folder/"reuse_audit.json")
        require(digest(inventory(old))==audit["original_tree"],"Original experiment changed")
        old_truth = read(old/"targets.json")
        old_selection = read(folder/"fixed/selection.json")
        index = read(old/"evidence.json")
        require(old_truth["targets"]==truth["targets"] and old_truth["selection"]==digest(old_selection)
                and file_digest(old/"targets.json")==index["targets.json"],"Different Phase 1 targets")
        return old_truth,old_selection,index
    except (KeyError,ValueError,OSError) as error:
        print("Will infer fixed models again",error,flush=True)
        return None


def infer_or_reuse(folder,old,entry,prior,dataset,p):
    if entry["imported"] and prior is not None:
        old_truth,old_selection,index = prior
        try:
            path = ev.evidence_path(old,entry)
            require(file_digest(path)==index[path.relative_to(old).as_posix()],"Original predictions changed")
            observations,env = ev.load_predictions(path,old_selection,entry,old_truth)
            require(env==p["runtime"],"Different inference environment")
            return observations,"phase1"
        except (ValueError,KeyError,OSError) as error:
            print("Recomputing",entry["key"],error,flush=True)
    path = folder/entry["path"]
    require(file_digest(path)==entry["sha256"],f"Best checkpoint changed {path}")
    model = make_model(entry["seed"],entry["kind"])
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
    require(bench.weight_hash(model)==entry["weights"],"Loaded weights changed")
    observations = ev.infer(model.eval(),dataset)
    require(model.calls*bench.BATCH==len(dataset),"Skipped or duplicated encoder at inference")
    return observations,"phase2"


def evidence(folder,seal):
    paths = [folder/"targets.json",folder/"encoder_selection.json"]
    paths += [ev.evidence_path(folder/e["kind"],e) for e in seal["runs"]]
    return {path.relative_to(folder).as_posix():file_digest(path) for path in paths}


def evaluate(data,folder,p,old):
    seal,_ = selection(folder,p)
    lock = folder/"encoder_selection.json"
    if not lock.is_file():
        require(not (folder/"targets.json").exists() and not any(folder.glob("*/*/*/predictions.json.gz")),
                "Inference files without validation lock")
    ev.locked(lock,seal)
    print("Sealed BCE decision",seal["decision"],digest(seal),flush=True)
    if (folder/"evidence.json").exists():
        require(evidence(folder,seal)==read(folder/"evidence.json")["files"],"Damaged inference files")
        return
    require(p["runtime"]==original.runtime(),"Inference needs the paired runtime")
    dataset,truth = dataset_after_lock(data,folder,p,seal)
    prior = prior_predictions(old,folder,truth,seal)
    print(truth["level"],len(dataset),truth["reason"],flush=True)
    provenance = {}
    for entry in seal["runs"]:
        path = ev.evidence_path(folder/entry["kind"],entry)
        origin = path.with_name("origin.json")
        if not path.is_file():
            observations,source = infer_or_reuse(folder,old,entry,prior,dataset,p)
            ev.locked(origin,dict(source=source,selection=digest(seal),predictions=digest(observations)))
            ev.save_predictions(path,seal,entry,digest(truth),observations)
        obs,env = ev.load_predictions(path,seal,entry,truth)
        info = read(origin)
        require(info["selection"]==digest(seal) and info["predictions"]==digest(obs) and env==p["runtime"],
                "Mismatched inference provenance")
        provenance[entry["key"]] = info["source"]
        print("Verified",entry["key"],info["source"],len(obs),flush=True)
    ev.locked(folder/"evidence.json",dict(files=evidence(folder,seal),provenance=provenance))


def report(folder,p):
    from encoder_loss_output import build_results, publish
    seal,runs = verify_seal(folder,p)
    index = read(folder/"evidence.json")
    require(evidence(folder,seal)==index["files"],"Changed predictions, targets or encoder lock")
    cfg = p["config"]
    truth = read(folder/"targets.json")
    validate_truth(folder,p,seal,truth)
    records = read(folder/"field_manifest.json").get("records") if truth["level"]=="field_reused" else {}
    medians = read(folder/"train_fit.json")["retention_median"]
    draws = make_draws(truth["targets"],records,cfg["bootstrap"],cfg["bootstrap_seed"])
    ev.locked(folder/"bootstrap_draws.json",draws)
    weights = multiplicities(draws)
    scores,samples = {},{}
    denominators = None
    for entry in seal["runs"]:
        seed,code = entry["seed"],entry["code"]
        score,dist = reference.score_run(folder/entry["kind"],seal,entry,truth,draws,weights,medians)
        counts = {r:t[1] for r,t in score["activity"].items()}
        require(denominators is None or denominators==counts,"Unequal firing denominators")
        denominators = counts
        require(score["runtime"]==p["runtime"] and score["verified_repeated_draw"],
                "Runtime or repeated recording cross-check failed")
        scores.setdefault(seed,{})[code] = score
        samples.setdefault(seed,{})[code] = dist
        print(seed,code,"AP",score["ap50_95"],"firing",score["firing"],flush=True)
    require(all(set(g)==set(ARMS) for g in scores.values()),"Unpaired predictions")
    result = build_results(p,seal,runs,read(folder/"reuse_audit.json"),truth,medians,
                           index,scores,samples,draws)
    publish(folder,result)
    print("Verified report",folder/"report.md",digest(result),flush=True)
