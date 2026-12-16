"""W60 Phase 2. A Fixed BCE, B Fixed Spike, C Fixed Retention,
D Learnable BCE, E Learnable Spike, F Learnable Retention.
Smoke uses a separate six-arm output. Run preflight before train.
"""
import argparse
import gc
import hashlib
from pathlib import Path
import sys
import time

import torch
from filelock import FileLock

import evcivil_loss_comparison as original
import encoder_loss_audit as checks
import loss_comparison_evaluation as ev
from convergence_data import digest, file_digest
from encoder_loss_data import REFERENCE, bench, build_cache, cached, historical_field, read, require
from encoder_loss_model import ARMS, INIT, LOSSES, make_model, train_epoch, validation
from loss_comparison_core import state_hash

ROOT = bench.ROOT
DEFAULT = ROOT/"pilot_runs"/"encoder-loss-w60"
ORDERS = ("DEF","EFD","FDE")
ALL = ("ADBECF","EBFCDA","CFADBE")


def config(smoke,reuse):
    cfg = original.config(smoke)
    for name in ("encoder_loss_data","encoder_loss_model","encoder_loss_audit",
                 "evcivil_encoder_loss_comparison","loss_comparison_evaluation",
                 "loss_comparison_statistics","encoder_loss_analysis"):
        rel = "experiments/"+name+".py"
        cfg["sources"][rel] = hashlib.sha256((ROOT/rel).read_text(encoding="utf8").encode()).hexdigest()
    orders = dict(zip(map(str,original.ORDERS),ORDERS if reuse else ALL,strict=True))
    cfg.update(encoder=INIT,arms={k:list(v) for k,v in ARMS.items()},reuse=reuse,
               orders={"11027":ALL[0]} if smoke else orders,
               schedule="BCE epochs 1-2, then baseline / spike / positive retention",
               gates=["P_spike >= 0.95 P_bce","F_spike <= 0.8 F_bce","P_retention > P_bce"],
               phase3="BCE final mean validation AP then lower firing then fixed",confidence=[.95])
    del cfg["combination"]
    return cfg


def discover(folder):
    paths = sorted(folder.glob("*/*/*/latest.pth"))
    print(len(paths),"checkpoints in",folder,flush=True)
    for path in paths:
        history = path.with_name("history.json")
        print(path,"epoch",len(read(history)) if history.is_file() else "pending recovery",flush=True)


def fingerprint(cfg,meta,field,audit):
    return digest([cfg,meta,digest(field),digest(audit)])


def verify_protocol(folder,smoke):
    p = read(folder/"protocol.json")
    audit = read(folder/"reuse_audit.json")
    meta = read(folder/"cache.json")
    field = read(folder/"field_manifest.json")
    require(audit["budget"]==checks.budget(audit["checks"],smoke),"Invalid reuse budget")
    cfg = config(smoke,audit["budget"]["reuse"])
    require(p["config"]==cfg,"Seed order, source, settings or mode changed")
    require(meta==p["cache"] and meta["reference"]["manifest"]==digest(read(bench.MANIFEST))
            and meta["reference"]["train_fit"]==digest(read(folder/"train_fit.json")),
            "Manifest, calibration or cache changed")
    require(p["field_hash"]==digest(field) and p["audit_hash"]==digest(audit)
            and p["id"]==fingerprint(cfg,meta,field,audit),"Protocol, audit or cohort changed")
    if cfg["reuse"]:
        fixed = folder/"fixed"
        require(file_digest(fixed/"selection.json")==audit["selection_sha256"]
                and read(fixed/"protocol.json")==audit["import_protocol"],"Original seal changed")
        for check in audit["checks"]:
            entry = check["entry"]
            path = fixed/entry["path"]
            for file,key in ((path,"sha256"),(path.with_name("latest.pth"),"latest_sha256"),
                             (path.with_name("history.json"),"history_sha256")):
                require(file_digest(file)==entry[key],f"Changed import {file}")
    return p


def prepare(folder,data,old,smoke):
    require(not any(folder.glob("*/*/*/latest.pth")) and not any(folder.glob("*/*/latest.pth")),
            "Missing protocol for existing checkpoints")
    if not (folder/"cache.json").exists():
        build_cache(data,folder,smoke)
    train,val = cached(folder,smoke)
    meta = read(folder/"cache.json")
    info = meta["reference"]
    if not smoke and (old/"cache.json").is_file():
        require(info==read(old/"cache.json"),"W60 data differs from Phase 1")
    field = historical_field(old,smoke)
    parity = checks.parity(train,val,info)
    gradients = checks.gradient_equivalence(train)
    audit = checks.audit(old,info,val,smoke)
    audit.update(parity=parity,gradient_equivalence=gradients,
                 imports={"A":"B","B":"S","C":"R"},runtime=original.runtime())
    reuse = audit["budget"]["reuse"]
    if reuse:
        audit["import_protocol"] = read(old/"protocol.json")
    cfg = config(smoke,reuse)
    ev.locked(folder/"reuse_audit.json",audit)
    ev.locked(folder/"field_manifest.json",field)
    checks.import_original(old,folder,audit)
    p = dict(id=fingerprint(cfg,meta,field,audit),config=cfg,cache=meta,field_hash=digest(field),
             audit_hash=digest(audit),runtime=original.runtime(),command=sys.argv,interpreter=sys.executable)
    ev.locked(folder/"protocol.json",p)
    print("Budget",audit["budget"],audit.get("reason",""),flush=True)
    return verify_protocol(folder,smoke)


def subprotocol(folder,p,kind):
    if kind=="fixed" and p["config"]["reuse"]:
        return read(folder/"fixed"/"protocol.json")
    return dict(p,id=digest([p["id"],kind]))


def key(code,seed):
    kind,arm = ARMS[code]
    return f"{kind}/{LOSSES[arm]}/{seed}"


def check_seed(folder,p,seed):
    rows,entries,first,prefixes = {},[],set(),{}
    for code,(kind,arm) in ARMS.items():
        protocol = subprotocol(folder,p,kind)
        history = read(folder/kind/str(seed)/arm/"history.json")
        original.validate_rows(history,protocol,seed,arm)
        require(original.prefix(history)==prefixes.setdefault(kind,original.prefix(history)),
                f"Warm-up differs {key(code,seed)}")
        first.update(r.get("detector_initial",r["initial"]) for r in history)
        entry = ev.check_checkpoint(folder/kind,protocol,seed,arm,history)
        imported = kind=="fixed" and p["config"]["reuse"]
        if not imported:
            require(all(r["key"]==key(code,seed) for r in history),"Wrong encoder or loss key")
        entries.append(dict(entry,code=code,kind=kind,key=key(code,seed),imported=imported,
                            path=kind+"/"+entry["path"]))
        rows[code] = history
    require(len(first)==1, f"Detector initialization differs for seed {seed}")
    return rows,entries


def restore(path,protocol,sig,model,opt):
    latest = path/"latest.pth"
    state = torch.load(latest,map_location="cpu",weights_only=True)
    require(state["signature"]==sig,f"Wrong protocol, encoder, seed, loss or initialization: {latest}")
    rows,best = state["history"],state["best"]
    original.validate_rows(rows,protocol,sig[1],sig[2],complete=False)
    model.load_state_dict(state["model"])
    require(bench.weight_hash(model)==rows[-1]["weights"]
            and state_hash(state["optimizer"])==rows[-1]["optimizer"]
            and state_hash(state["rng"])==rows[-1]["rng"]
            and state["target"]==original.threshold(rows,protocol["config"])
            and state["warm_counts"]==[sum(r[k] for r in rows[:2]) for k in ("train_spikes","train_elements")]
            and state["step"]==rows[-1]["step"],"Corrupt training state")
    chosen = max(rows,key=lambda r:r["coco"]["ap50_95"])
    require(best["signature"]==sig and best["epoch"]==chosen["epoch"]
            and best["ap"]==chosen["coco"]["ap50_95"] and ev.model_hash(best["model"])==chosen["weights"],
            "Invalid nested best")
    opt.load_state_dict(state["optimizer"])
    bench.restore_rng(state["rng"])
    # latest is committed first. Recover a lagging history or best after an interrupted write.
    bestfile = path/"best.pth"
    if not bestfile.exists() or state_hash(torch.load(bestfile,map_location="cpu",weights_only=True))!=state_hash(best):
        original.save_state(bestfile,best)
    bench.write_json(path/"history.json",rows)
    print("Restored",latest,"epoch",len(rows),flush=True)
    return rows,best


def run_arm(train,val,path,seed,code,protocol,stop):
    kind,arm = ARMS[code]
    cfg = protocol["config"]
    path.mkdir(parents=True,exist_ok=True)
    latest = path/"latest.pth"
    model = make_model(seed,kind)
    initial = bench.weight_hash(model)
    sig = (protocol["id"],seed,arm,initial)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    rows,best = restore(path,protocol,sig,model,opt) if latest.exists() else ([],None)
    env = original.runtime()
    for epoch in range(len(rows)+1,stop+1):
        start = time.perf_counter()
        stats = train_epoch(model,opt,train,seed,epoch,arm,original.threshold(rows,cfg))
        train_s = time.perf_counter()-start
        metrics,rate,observation = validation(model,val)
        rng = bench.rng_state()
        row = dict(epoch=epoch,step=epoch*len(train)//bench.BATCH,seed=seed,arm=arm,key=key(code,seed),
                   protocol=protocol["id"],initial=initial,input_hash=digest(protocol["cache"]),
                   weights=bench.weight_hash(model),optimizer=state_hash(opt.state_dict()),
                   rng=state_hash(rng),val_count=len(val),coco=metrics,firing_rate=rate,
                   val_encoding=observation,train_s=train_s,elapsed_s=time.perf_counter()-start,
                   runtime=env,**stats)
        rows.append(row)
        row["target"] = original.threshold(rows,cfg)
        original.validate_rows(rows,protocol,seed,arm,complete=False)
        if epoch==2:
            for sibling in path.parent.glob("*/history.json"):
                other = read(sibling)
                require(len(other)<2 or original.prefix(other)==original.prefix(rows),
                        f"Different warm-up from {sibling}")
        ap = metrics["ap50_95"]
        if best is None or ap>best["ap"]:
            best = dict(signature=sig,epoch=epoch,ap=ap,
                        model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        state = dict(signature=sig,history=rows,best=best,model=model.state_dict(),
                     optimizer=opt.state_dict(),rng=rng,target=row["target"],step=row["step"],
                     warm_counts=[sum(r[k] for r in rows[:2]) for k in ("train_spikes","train_elements")])
        original.save_state(latest,state)
        if best["epoch"]==epoch:
            original.save_state(path/"best.pth",best)
        bench.write_json(path/"history.json",rows)
        print(f"{seed} {code} epoch {epoch}/{cfg['epochs']} step {row['step']} AP {ap:.4%} "
              f"firing {rate:.4%} penalty {stats['penalty']:.5f} delta {stats['weight_stats']['delta']:.5f} "
              f"changed {observation['bit_delta']:.6%} elapsed {row['elapsed_s']:.1f}s",flush=True)
        del state
    return rows


def train_all(folder,p,stop):
    require(not (folder/"encoder_selection.json").exists(),"Validation selection already locked")
    cfg = p["config"]
    if stop is None:
        stop = cfg["epochs"]
    require(1<=stop<=cfg["epochs"],"Stop outside protocol")
    train,val = cached(folder,cfg["smoke"])
    require(original.runtime()==p["runtime"] or cfg["smoke"],
            "Different training environment. Start a new preflight for matched groups.")
    periods = []
    remaining = sum(map(len,cfg["orders"].values()))*stop
    for s,order in cfg["orders"].items():
        for code in order:
            kind,arm = ARMS[code]
            path = folder/kind/s/arm
            gc.collect()
            torch.cuda.empty_cache()
            try:
                rows = run_arm(train,val,path,int(s),code,subprotocol(folder,p,kind),stop)
            except Exception as error:
                hist = path/"history.json"
                bench.write_json(folder/"failure.json",dict(key=key(code,int(s)),error=str(error),
                                 last_saved_step=read(hist)[-1]["step"] if hist.exists() else 0))
                raise
            periods.extend(r["elapsed_s"] for r in rows)
            remaining -= stop
        if stop==cfg["epochs"]:
            all_rows,entries = check_seed(folder,p,int(s))
            summary = dict(runs=len(entries),steps=sum(h[-1]["step"] for h in all_rows.values()),
                           validations=sum(map(len,all_rows.values())),seconds_per_epoch=sum(periods)/len(periods),
                           estimate_seconds=remaining*sum(periods)/len(periods),
                           targets={k:h[-1]["target"] for k,h in all_rows.items()})
            bench.write_json(folder/f"verified-{s}.json",summary)
            print("Verified",s,summary,flush=True)
    print("Saved all requested epochs",stop,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preflight","smoke","train","evaluate","report","pack"])
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--output",type=Path,help=f"Unique run under {DEFAULT} (default paired-01 or smoke-01)")
    parser.add_argument("--stop-after-epoch",type=int)
    parser.add_argument("--archive",type=Path)
    args = parser.parse_args()
    smoke = args.action=="smoke"
    folder = (args.output or DEFAULT/("smoke-01" if smoke else "paired-01")).resolve()
    for old in (REFERENCE.resolve(),args.reference.resolve()):
        require(not folder.is_relative_to(old) and not old.is_relative_to(folder),"Phase 1 is read-only")
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with FileLock(str(folder/"run.lock"),timeout=0):
        discover(folder)
        if args.action in ("smoke","preflight") and not (folder/"protocol.json").exists():
            p = prepare(folder,args.data,args.reference,smoke)
        else:
            if args.action=="pack":
                smoke = read(folder/"protocol.json")["config"]["smoke"]
            p = verify_protocol(folder,smoke)
        print("Locked",p["id"],p["runtime"],flush=True)
        if args.action in ("smoke","train"):
            train_all(folder,p,args.stop_after_epoch)
        elif args.action=="pack":
            from pack_encoder_loss import pack
            pack(folder,p,args.archive)
        elif args.action in ("evaluate","report"):
            from encoder_loss_report import evaluate,report
            if args.action=="evaluate":
                evaluate(args.data,folder,p,args.reference)
            else:
                report(folder,p)


if __name__=="__main__":
    main()
