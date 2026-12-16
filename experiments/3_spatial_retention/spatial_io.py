"""Immutable input contracts, all-or-none import by loss and checkpoint verification."""
import hashlib
from pathlib import Path
import shutil
import sys

import torch

import evcivil_encoder_loss_comparison as previous
import evcivil_loss_comparison as base
import loss_comparison_evaluation as ev
from convergence_data import digest, file_digest
from encoder_loss_data import bench, build_cache, cached, read, require
from encoder_loss_report import targets
from loss_comparison_data import fit_train
from spatial_protocol import ALPHA, ARMS, IMPORTS, LOCK_SHA, REGIONAL, SEEDS, choice, membership, plan
from spatial_loss import regional_targets

ROOT = bench.ROOT
INPUTS = ("train.pt","val.pt","cache.json","train_fit.json")
TRAIN_SOURCES = ("spatial_protocol","spatial_loss","spatial_io","spatial_train","evcivil_spatial_retention")


def sources():
    files = previous.config(False,False)["sources"]
    for name in (*TRAIN_SOURCES,"encoder_loss_report","encoder_loss_output","loss_comparison_report"):
        key = "experiments/"+name+".py"
        files[key] = hashlib.sha256((ROOT/key).read_text(encoding="utf8").encode()).hexdigest()
    return files


def copy_file(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        tmp = target.with_suffix(target.suffix+".partial")
        shutil.copyfile(source,tmp)
        tmp.replace(target)
    require(file_digest(source)==file_digest(target),f"Different existing file {target}")


def old_entry(seal,seed,arm):
    return next(e for e in seal["runs"] if e["kind"]=="learnable" and e["seed"]==seed
                and e["arm"]==IMPORTS[arm])


# Identity of the original six-arm Phase 2 source and training configuration.
PARENT_CONFIG_SHA = "d5eb90c8979fc7145f4cb8f63cc6451ba671137ea97b4f005e5dbcf533714222"


def check_inputs(ref):
    seal = choice(ref)
    p = read(ref/"protocol.json")
    for name,h in seal["files"].items():
        require(file_digest(ref/name)==h,f"Phase 2 {name} differs from selection")
    require(p["id"]==seal["protocol"] and digest(p["cache"])==seal["cache_hash"]
            and digest(p["config"]) == PARENT_CONFIG_SHA
            and digest(read(ref/"field_manifest.json"))==p["field_hash"]==seal["field_hash"],
            "Phase 2 protocol, cohort or sources changed")
    for name,h in seal["evaluator"].items():
        require(file_digest(Path(__file__).with_name(name+".py"))==h,f"Changed Phase 2 evaluator {name}")
    for code in "AD":
        for s in SEEDS:
            e = next(v for v in seal["runs"] if v["seed"]==s and v["code"]==code)
            path = (ref/e["path"]).with_name("history.json")
            require(file_digest(path)==e["history_sha256"],f"Changed BCE history {path}")
            rows = read(path)
            base.validate_rows(rows,previous.subprotocol(ref,p,e["kind"]),s,e["arm"])
            last = rows[-1]
            require(dict(ap=last["coco"]["ap50_95"],firing=last["firing_rate"])==
                    seal["decision"]["validation"][code]["seeds"][str(s)],"BCE decision not reproducible")
    return seal,p


def previous_control(ref,seal,p,seed,arm):
    e = old_entry(seal,seed,arm)
    folder = (ref/e["path"]).parent
    for name,key in (("history.json","history_sha256"),("best.pth","sha256"),("latest.pth","latest_sha256")):
        require(file_digest(folder/name)==e[key],f"Damaged {seed}/{arm}/{name}")
    rows = read(folder/"history.json")
    sub = previous.subprotocol(ref,p,"learnable")
    base.validate_rows(rows,sub,seed,e["arm"])
    checked = ev.check_checkpoint(ref/"learnable",sub,seed,e["arm"],rows)
    require(all(e[k]==v for k,v in checked.items() if k!="path"),"Old selection mismatch")
    require(all(r["runtime"]==p["runtime"] and r["key"]==e["key"] for r in rows),
            "Phase 2 environment or loss changed")
    ref_rows = read((ref/old_entry(seal,seed,"BCE")["path"]).with_name("history.json"))
    require(base.prefix(rows)==base.prefix(ref_rows),"Original prefix mismatch")
    return dict(seed=seed,arm=arm,entry=e,prefix=digest(base.prefix(rows)),steps=rows[-1]["step"])


def import_controls(ref,folder,seal,p,smoke):
    audit,accepted = {},[]
    if not smoke:
        for arm in IMPORTS:
            checks = []
            for seed in SEEDS:
                try:
                    require(p["runtime"]==base.runtime(),"Different training environment")
                    checks.append(dict(ok=True,**previous_control(ref,seal,p,seed,arm)))
                except (ValueError,KeyError,IndexError,OSError,TypeError,StopIteration) as exc:
                    checks.append(dict(ok=False,seed=seed,arm=arm,error=repr(exc)))
            audit[arm] = checks
            if all(x["ok"] for x in checks):
                accepted.append(arm)
                for row in checks:
                    src = (ref/row["entry"]["path"]).parent
                    for name in ("history.json","best.pth","latest.pth"):
                        copy_file(src/name,folder/"controls"/str(row["seed"])/IMPORTS[arm]/name)
            print("Import audit",arm,len([v for v in checks if v["ok"]]),"of 3",flush=True)
    return dict(groups=audit,plan=plan(accepted,smoke))


def settings(smoke):
    cfg = base.config(smoke)
    for key in ("combination","orders","schedule","gates"):
        del cfg[key]
    cfg.update(sources=sources(),encoder="learnable",arms=list(ARMS),alpha=ALPHA,confidence=[.95],
               ratio_fg=.25,pad_cells=1,screen_epoch=8,selection_sha256=LOCK_SHA,
               selection_rule="SP quality >=95%, firing <=80%, beats S. H beats R/DEN/BCE. Both require weak coverage.")
    return cfg


def prepare(folder,ref,data,smoke):
    require(not any(folder.glob("runs/*/*/*.pth")),"Missing Phase 3 protocol for prior checkpoints")
    seal,old = check_inputs(ref)
    copy_file(ref/"encoder_selection.json",folder/"encoder_selection.json")
    copy_file(ref/"field_manifest.json",folder/"field_manifest.json")
    if smoke:
        if not (folder/"cache.json").exists():
            build_cache(data,folder,True)
    else:
        for name in INPUTS:
            copy_file(ref/name,folder/name)
    train,val = cached(folder,smoke)
    fit = read(folder/"train_fit.json")
    require(fit==fit_train([t for _,_,t in train.items]),"Train fit changed")
    cache = read(folder/"cache.json")
    require(smoke or cache==old["cache"],"Different W60 inputs")
    weak = membership(targets(val),fit["retention_median"])
    ev.locked(folder/"validation_groups.json",weak)
    audit = import_controls(ref,folder,seal,old,smoke)
    ev.locked(folder/"reuse_audit.json",audit)
    body = dict(cache=cache,config=settings(smoke),runtime=base.runtime(),plan=audit["plan"],
                parent=old["id"],parent_learnable=digest([old["id"],"learnable"]),
                membership=digest(weak),audit=digest(audit),field_hash=old["field_hash"])
    ev.locked(folder/"protocol.json",dict(id=digest(body),**body))
    print("Locked schedule",audit["plan"],"validation boxes",len(weak),flush=True)
    return verify(folder,smoke)


def verify(folder,smoke=None):
    seal = choice(folder)
    p = read(folder/"protocol.json")
    cfg = p["config"]
    if smoke is not None:
        require(cfg["smoke"]==smoke,"Smoke and full runs must be separate")
    require(p["id"]==digest({k:v for k,v in p.items() if k!="id"})
            and cfg==settings(cfg["smoke"]) and p["parent"]==seal["protocol"],"Protocol or source mismatch")
    audit = read(folder/"reuse_audit.json")
    approved = [k for k in IMPORTS if k in audit["groups"] and len(audit["groups"][k])==3
                and all(r["ok"] for r in audit["groups"][k])]
    require(digest(audit)==p["audit"] and p["plan"]==plan(approved,cfg["smoke"])==audit["plan"],
            "Import plan changed")
    require(read(folder/"cache.json")==p["cache"] and digest(read(folder/"train_fit.json"))==
            p["cache"]["reference"]["train_fit"] and digest(read(folder/"validation_groups.json"))==p["membership"]
            and digest(read(folder/"field_manifest.json"))==p["field_hash"]==seal["field_hash"],
            "Cache, training fit or evaluation cohort changed")
    for arm in approved:
        for seed in SEEDS:
            e = old_entry(seal,seed,arm)
            path = folder/"controls"/str(seed)/IMPORTS[arm]
            for name,k in (("best.pth","sha256"),("latest.pth","latest_sha256"),("history.json","history_sha256")):
                require(file_digest(path/name)==e[k],f"Changed import {arm}/{seed}/{name}")
    return p


def locate(folder,p,seed,arm):
    imported = arm in p["plan"]["imported"]
    if imported:
        return folder/"controls",dict(p,id=p["parent_learnable"]),IMPORTS[arm]
    return folder/"runs",p,arm


def validate(rows,p,seed,arm,complete=True):
    require(all(r["arm"]==arm and r["runtime"]==p["runtime"] for r in rows),"Arm or environment mismatch")
    alias = ("SR" if arm=="SPH" else "S" if arm in REGIONAL or arm=="S" else "R" if arm in ALPHA else "B")
    base.validate_rows([dict(r,arm=alias) for r in rows],p,seed,alias,complete)
    for i,r in enumerate(rows,1):
        if arm in REGIONAL:
            split = r["regions"]
            require(sum(split["spikes"])==r["train_spikes"] and sum(split["elements"])==r["train_elements"]
                    and split["pad"]==(arm=="PAD") and split["layers"],"Regional partition mismatch")
            require(r["theta"]==(regional_targets(rows) if i>=2 else None),"Changed regional targets")
        else:
            require(r["theta"] is None and r["regions"] is None,"Unexpected masks")
        require(math_valid(r),"Nonfinite epoch statistics")


def math_valid(row):
    import math
    return all(math.isfinite(x) for x in [row["detection"],row["penalty"],row["first_layer_grad_norm"],
                                          *row["encoder_grad"].values()])


def checked(folder,p,seed,arm,complete=True):
    root,protocol,key = locate(folder,p,seed,arm)
    rows = read(root/str(seed)/key/"history.json")
    imported = key!=arm or arm in p["plan"]["imported"]
    if imported:
        base.validate_rows(rows,protocol,seed,key)
    else:
        validate(rows,protocol,seed,key,complete)
    e = ev.check_checkpoint(root,protocol,seed,key,rows)
    return rows,dict(e,arm=arm,imported=imported,original=key,
                     path=(root/e["path"]).relative_to(folder).as_posix())


def group(folder,p,seed,arms=ARMS):
    rows,entries = {},[]
    prefixes = set()
    for arm in arms:
        history,e = checked(folder,p,seed,arm)
        rows[arm] = history
        prefixes.add(digest(base.prefix(history)))
        entries.append(e)
    require(len(prefixes)==1,f"Warm-up mismatch for seed {seed}")
    for pair in (("EQ","SP"),("SP","SPH")):
        if all(a in rows for a in pair):
            require(rows[pair[0]][1]["theta"]==rows[pair[1]][1]["theta"],"Incompatible regional warm-up")
    return rows,entries
