"""Matched, resumable Phase 3 training. No changes to the YOLOX inference path."""
from contextlib import nullcontext
import gc
import time

import torch
from spikingjelly.clock_driven import functional

import evcivil_loss_comparison as base
import loss_comparison_evaluation as ev
from convergence_data import digest
from encoder_loss_data import bench, cached, read, require
from encoder_loss_model import make_model, parameters, validation
from loss_comparison_core import accumulate, activity, spike_penalty, state_hash, summarize_weights
from spatial_io import group, validate
from spatial_loss import Regions, penalty, regional_targets, weighted_forward
from spatial_protocol import ALPHA, ARMS, REGIONAL, SEEDS


def train_epoch(model,opt,ds,arm,seed,epoch,prior,cfg):
    active = epoch>2
    regional = arm in REGIONAL
    region = Regions(arm=="PAD") if regional else None
    target = base.threshold(prior,cfg)
    theta = regional_targets(prior) if active and regional else None
    perm = torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed+epoch-1)).tolist()
    batches = [perm[j:j+4] for j in range(0,len(perm),4)]
    stats = torch.zeros(7,device="cuda",dtype=torch.float64)
    grads = {k:stats.new_zeros(()) for k,_ in model.event_encoder.named_parameters()}
    weights = []
    probe = None
    calls = model.calls
    size = quiet_size = 0
    model.train()
    with activity(model) as (totals,silent), (region.attach(model) if regional else nullcontext()):
        for step,indices in enumerate(batches):
            raw,truth,labels = bench.batch_at(ds,indices)
            raw,y = raw.cuda(),labels.cuda()
            opt.zero_grad(set_to_none=True)
            totals.clear()
            silent.clear()
            if regional:
                region.start(truth)
            try:
                if active and arm in ALPHA:
                    _,parts,batch = weighted_forward(model,raw,y,truth,ALPHA[arm])
                    weights.append(batch)
                else:
                    _,parts = model(raw,y)
                n,m = accumulate(totals)
                rate = (n/m).float()
                term = rate.new_zeros(())
                if regional:
                    split,elements = region.finish()
                    if active:
                        term = penalty(split,elements,theta,arm)
                elif active and arm=="S":
                    term = spike_penalty(rate,target)
                loss = parts["loss"]+term
                require(bool(torch.isfinite(loss)),f"Nonfinite loss batch {step}")
                first = model.backbone.sps1.conv.weight
                if probe is None and term.requires_grad and bool(term>0):
                    probe = dict(batch=step,penalty_grad_norm=float(torch.autograd.grad(
                                 term,first,retain_graph=True)[0].norm()))
                    require(torch.isfinite(torch.tensor(probe["penalty_grad_norm"])), "Invalid spike gradient")
                loss.backward()
                norm = first.grad.norm()
                for key,param in model.event_encoder.named_parameters():
                    require(param.grad is not None,"Missing encoder gradient "+key)
                    grads[key].add_(param.grad.detach().abs())
                require(bool(torch.isfinite(torch.stack([norm,*grads.values()])).all()),"Invalid gradient")
                opt.step()
                quiet,k = accumulate(silent)
                size += m
                quiet_size += k
                stats += torch.stack((parts["loss"],term,n,(term>0).float(),norm,quiet,
                                      parts["conf_loss"])).detach()
            finally:
                functional.reset_net(model)
    length = len(batches)
    require(model.calls-calls==length,"Encoder skipped or repeated")
    det,pen,n,over,grad,quiet,obj = stats.tolist()
    return dict(batches=batches,train_spikes=int(n),train_elements=size,train_firing=n/size,
                silent_unit_fraction=quiet/quiet_size,detection=det/length,objectness=obj/length,
                penalty=pen/length,penalized_fraction=over/length,first_layer_grad_norm=grad/length,
                encoder=parameters(model),encoder_grad={k:float(v)/length for k,v in grads.items()},
                detector_initial=model.detector_initial,weight_stats=summarize_weights(weights),
                anchor_batches=weights,regions=region.summary() if regional else None,probe=probe)


def restore(path,p,sig,model,opt):
    state = torch.load(path/"latest.pth",map_location="cpu",weights_only=True)
    require(state["signature"]==sig,"Checkpoint identity changed")
    rows,best = state["history"],state["best"]
    validate(rows,p,sig[1],sig[2],False)
    model.load_state_dict(state["model"])
    require(bench.weight_hash(model)==rows[-1]["weights"]
            and state_hash(state["optimizer"])==rows[-1]["optimizer"]
            and state_hash(state["rng"])==rows[-1]["rng"]
            and state["theta"]==rows[-1]["theta"] and state["target"]==rows[-1]["target"]
            and state["warm_counts"]==[sum(r[k] for r in rows[:2]) for k in ("train_spikes","train_elements")]
            and state["step"]==rows[-1]["step"],"Corrupt saved state")
    chosen = max(rows,key=lambda r:r["coco"]["ap50_95"])
    require(best["signature"]==sig and best["epoch"]==chosen["epoch"]
            and best["ap"]==chosen["coco"]["ap50_95"] and ev.model_hash(best["model"])==chosen["weights"],
            "Corrupt nested best")
    opt.load_state_dict(state["optimizer"])
    bench.restore_rng(state["rng"])
    bestpath = path/"best.pth"
    if not bestpath.exists() or state_hash(torch.load(bestpath,map_location="cpu",weights_only=True))!=state_hash(best):
        base.save_state(bestpath,best)
    if not (path/"history.json").exists() or read(path/"history.json")!=rows:
        bench.write_json(path/"history.json",rows)
    print("Restored",path,"epoch",len(rows),flush=True)
    return rows,best


def run_one(folder,p,seed,arm,train,val,stop):
    path = folder/"runs"/str(seed)/arm
    path.mkdir(parents=True,exist_ok=True)
    cfg = p["config"]
    latest = path/"latest.pth"
    model = make_model(seed,"learnable")
    initial = bench.weight_hash(model)
    sig = (p["id"],seed,arm,initial)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    rows,best = restore(path,p,sig,model,opt) if latest.exists() else ([],None)
    require(rows or not (path/"history.json").exists(),"History without recoverable state")
    for epoch in range(len(rows)+1,stop+1):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = train_epoch(model,opt,train,arm,seed,epoch,rows,cfg)
        train_s = time.perf_counter()-start
        metrics,rate,obs = validation(model,val)
        rng = bench.rng_state()
        row = dict(epoch=epoch,step=epoch*len(train)//4,seed=seed,arm=arm,protocol=p["id"],initial=initial,
                   input_hash=digest(p["cache"]),weights=bench.weight_hash(model),optimizer=state_hash(opt.state_dict()),
                   rng=state_hash(rng),val_count=len(val),coco=metrics,firing_rate=rate,val_encoding=obs,
                   peak_bytes=torch.cuda.max_memory_allocated(),train_s=train_s,elapsed_s=time.perf_counter()-start,
                   runtime=p["runtime"],**stats)
        rows.append(row)
        row["target"] = base.threshold(rows,cfg)
        row["theta"] = regional_targets(rows) if arm in REGIONAL and epoch>=2 else None
        validate(rows,p,seed,arm,False)
        if epoch==2:
            for source in ("controls","runs"):
                for other in (folder/source/str(seed)).glob("*/history.json"):
                    history = read(other)
                    require(len(history)<2 or base.prefix(rows)==base.prefix(history),f"Warm-up mismatch {other}")
        ap = metrics["ap50_95"]
        if best is None or ap>best["ap"]:
            best = dict(signature=sig,epoch=epoch,ap=ap,
                        model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        state = dict(signature=sig,history=rows,best=best,model=model.state_dict(),optimizer=opt.state_dict(),
                     rng=rng,target=row["target"],theta=row["theta"],step=row["step"],
                     warm_counts=[sum(r[k] for r in rows[:2]) for k in ("train_spikes","train_elements")])
        base.save_state(latest,state)
        if best["epoch"]==epoch:
            base.save_state(path/"best.pth",best)
        bench.write_json(path/"history.json",rows)
        print(f"{seed} {arm} epoch {epoch}/{cfg['epochs']} AP {ap:.4%} firing {rate:.4%} "
              f"penalty {row['penalty']:.5f} delta {row['weight_stats']['delta']:.5f} "
              f"peak {row['peak_bytes']/2**30:.2f}GiB elapsed {row['elapsed_s']:.1f}s",flush=True)
        del state
    return rows


def train_all(folder,p,stop=None,combination=False):
    cfg = p["config"]
    require(not (folder/"candidates_locked.json").exists(),"Candidates already sealed")
    require(base.runtime()==p["runtime"],"Use original training runtime or start a new paired run")
    if combination:
        require(not cfg["smoke"] and read(folder/"screening.json")["decision"]["run_sph"],
                "SPH blocked by independent validation")
    else:
        require(not (folder/"screening.json").exists(),"Independent runs already sealed")
    train,val = cached(folder,cfg["smoke"])
    if stop is None:
        stop = cfg["epochs"]
    require(1<=stop<=cfg["epochs"],"Stop outside budget")
    times = []
    remaining = (len(SEEDS) if combination else p["plan"]["new"])*stop
    for key,order in p["plan"]["orders"].items():
        seed = int(key)
        for arm in (["SPH"] if combination else order):
            gc.collect()
            torch.cuda.empty_cache()
            try:
                rows = run_one(folder,p,seed,arm,train,val,stop)
            except Exception as error:
                history = folder/"runs"/key/arm/"history.json"
                bench.write_json(folder/"failure.json",dict(seed=seed,arm=arm,error=repr(error),
                                 last_saved_step=read(history)[-1]["step"] if history.exists() else 0))
                raise
            times.extend(r["elapsed_s"] for r in rows)
            remaining -= stop
        if stop==cfg["epochs"]:
            arms = ARMS+("SPH",) if cfg["smoke"] or combination else ARMS
            histories,entries = group(folder,p,seed,arms)
            info = dict(runs=len(entries),validations=sum(map(len,histories.values())),
                        steps=sum(h[-1]["step"] for h in histories.values()),
                        seconds_per_epoch=sum(times)/len(times),remaining_seconds=remaining*sum(times)/len(times))
            bench.write_json(folder/(("combo-" if combination else "verified-")+f"{seed}.json"),info)
            print("Verified",seed,info,flush=True)
    print("Training boundary",stop,flush=True)
