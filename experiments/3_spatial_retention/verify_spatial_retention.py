"""Fast invariants and integration checks for both Phase 3 hypotheses."""
import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from spikingjelly.clock_driven import functional

import evcivil_loss_comparison as old
from encoder_loss_data import bench, cached, read
from encoder_loss_model import make_model, retention_priority
from loss_comparison_core import activity, accumulate, matched_weights, spike_penalty, state_hash
from loss_comparison_data import attach, signals
from spatial_loss import (Regions, grid_for, mask_for, penalty, priorities, regional_targets,
                          split_counts, weighted_forward)
from spatial_protocol import (ARMS, IMPORTS, SEEDS, choice, low_coverage, membership, plan,
                              screen, validate_choice)
from verify_loss_comparison import check_head, check_fixtures, reject


def decisions(reference):
    seal = choice(reference)
    reject(choice,reference/"missing")
    for key,bad in (("encoder","fixed"),("seeds",[42]),("code","A")):
        wrong = deepcopy(seal)
        wrong["decision"][key] = bad
        reject(validate_choice,wrong)
    for k in range(4):
        for group in combinations(IMPORTS,k):
            cfg = plan(group)
            assert cfg["new"]==24-3*k and cfg["total"]==24
            assert all(set(order)==set(ARMS)-set(group) for order in cfg["orders"].values())
    target = dict(id="one",labels=[0,1,0,1],signals=[dict(N=n,K=k,retention=k/n if n else None)
                  for n,k in [(4,1),(4,2),(0,0),(2,0)]])
    cut = {"Crack":.25,"Spalling":.5}
    members = membership([target],cut)
    assert [v[-1] for v in members]==["low","low","empty","lost"]
    weak = low_coverage([target],[dict(id="one",after=[False,True,True,True])],cut)
    assert weak["counts"]["Crack"]["hits"]==0 and weak["counts"]["Spalling"]["hits"]==1
    for yes_sp,yes_h in ((False,False),(False,True),(True,False),(True,True)):
        g = {a:dict(epoch=8,split="val",paired=True,active=True,ap=.1,firing=.05,
                    delta=.1,weak=deepcopy(weak)) for a in ARMS}
        g["SP"].update(ap=.11,firing=.04 if yes_sp else .05)
        g["H"]["ap"] = .12 if yes_h else .09
        for a in ("SP","H"):
            g[a]["weak"]["counts"]["Crack"].update(hits=1,rate=1.)
        data = {str(s):deepcopy(g) for s in SEEDS}
        decision = screen(data)
        assert decision["candidates"]==(["SP"] if yes_sp else [])+(["H"] if yes_h else [])
        assert decision["run_sph"]==(yes_sp and yes_h)
    for key in ("SP","H"):
        negative = deepcopy(data)
        group = negative["11027"]
        group["S" if key=="SP" else "R"]["weak"]["counts"]["Crack"].update(hits=1,rate=1.)
        for v in negative.values():
            v[key]["weak"]["counts"]["Crack"].update(hits=0,rate=0.)
        assert key not in screen(negative)["candidates"]
    for v in (.049,.111):
        bad = deepcopy(data)
        bad["11027"]["H"]["delta"] = v
        assert "H" not in screen(bad)["candidates"]
    for g in data.values():
        g["BCE"]["ap"] = 0
    assert not screen(data)["evaluable"]
    for g in data.values():
        g["BCE"]["ap"] = .1
        for v in g.values():
            v["weak"]["counts"]["Crack"].update(gt=0,hits=0,rate=None)
    assert not screen(data)["evaluable"]
    print("Phase 2 seal, partial imports, weak GT identity and four screening outcomes passed")


def spatial():
    boxes = torch.tensor([[-1.,-1.,2.,2.],[1.,1.,3.,2.],[3.,0.,3.,1.],[0.,0.,0.,0.]])
    truth = [dict(boxes=boxes),dict(boxes=boxes[:0])]
    mask = mask_for(truth,(2,4),image=(2,4))
    expected = torch.tensor([[[1,1,0,0],[1,1,1,0]],[[0,0,0,0],[0,0,0,0]]]).bool()
    assert torch.equal(mask,expected)
    assert mask_for(truth,(2,4),True,image=(2,4)).sum()==8
    assert mask_for([dict(boxes=torch.tensor([[1.,.5,1.5,2.]]))],(2,4),image=(4,8)).sum()==1
    x = torch.arange(32.).reshape(2,2,1,2,4)
    for out in (x,x.flatten(3)):
        assert grid_for("stage.lif",out.shape,{"stage":(2,4)})==(2,4)
        n,m = split_counts(out,mask)
        assert n[0]==x[:,0,0][:,mask[0]].sum() and m[0]==10 and n.sum()==x.sum() and m.sum()==32
    reject(grid_for,"unknown",x.flatten(3).shape,{})
    for a,value in (("EQ",1.2),("SP",1.058823529),("PAD",1.058823529)):
        n = torch.tensor([.6,1.6],dtype=torch.float64,requires_grad=True)
        m = torch.tensor([20,80])
        term = penalty(n,m,[.01,.01],a)
        assert abs(float(term.detach())-value)<1e-6
        term.backward()
        assert abs(float(n.grad[1]/n.grad[0])-(1 if a=="EQ" else 4))<1e-6
        n = torch.tensor([.2,0.],dtype=torch.float64,requires_grad=True)
        penalty(n,m,[.01,.01],a).backward()
        assert not n.grad.any()
        for sizes in ([0,100],[100,0]):
            assert penalty(torch.tensor(sizes).double()*.02,torch.tensor(sizes),[.01,.01],a)==1
    for v in (0.,float("nan")):
        reject(regional_targets,[dict(regions=dict(spikes=[v,3],elements=[10,10]))]*2)
    reject(regional_targets,[dict(regions=dict(spikes=[0,3],elements=[0,10]))]*2)
    assert regional_targets([dict(regions=dict(spikes=[2,3],elements=[10,10]))]*2)==[.8*.2,.8*.3]
    print("Rectangular, clipped, empty and full masks, regional counts, thresholds and 4:1 gradients passed")


def density():
    boxes = torch.tensor([[0.,0.,1.,1.],[1.,0.,2.,1.],[2.,0.,3.,1.],[3.,0.,4.,1.]])
    x = torch.zeros(1,16,2,1,4)
    x[0,0,0,0,:] = torch.tensor([1.,2.,0.,1.])
    x[0,1,0,0,:] = torch.tensor([4.,8.,0.,0.])
    spikes = torch.zeros_like(x)
    spikes[0,0,0,0,:2] = 1.
    t = dict(boxes=boxes,signals=signals(x[0],spikes[0],boxes))
    attach(t,dict(sorted_density=[1/32,5/32,5/32,10/32,12/32]))
    assert t["signals"][0]["D"]==.6
    t["signals"][0]["D"] = .4
    u,why = priorities(x,spikes,[t],.5)
    assert abs(u[0][0]-.6)<1e-8 and u[0][0]>u[0][1] and u[0][2:]==[-1.,-1.]
    assert why[0]==["ok","ok","empty","lost"]
    assert priorities(x,spikes,[t],0.)[0]==[[s["D"] for s in t["signals"]]]
    assert priorities(x,spikes,[t],1.)[0]==[retention_priority(x,spikes,[t])[0].tolist()]
    assert priorities(x,spikes*0,[t],.5)[0]==[[-1.]*4]
    check_fixtures()
    check_head()
    print("Density mid-ranks, current retention, neutral rules, class/GIoU and CPU matching passed")


def integration(folder,restored):
    import spatial_io as io
    p = io.verify(folder,True)
    all_arms = ARMS+("SPH",)
    rows,_ = io.group(folder,p,11027,all_arms)
    if restored:
        assert io.verify(restored,True)==p
        io.group(restored,p,11027,all_arms)
        for a in all_arms:
            pair = []
            for root in (folder,restored):
                checkpoint = root/"runs"/"11027"/a/"latest.pth"
                state = torch.load(checkpoint,weights_only=True,map_location="cpu")
                for r in state["history"]:
                    for key in ("train_s","elapsed_s","peak_bytes"):
                        del r[key]
                pair.append(state_hash(state))
            assert pair[0]==pair[1],a
        print("All nine restored checkpoints identical, excluding timing and peak memory")
        return
    from encoder_loss_report import targets
    from encoder_loss_model import validation
    from loss_comparison_data import fit_train
    train,val = cached(folder,True)
    raw,truth,labels = bench.batch_at(train,range(4))
    raw,y = raw.cuda(),labels.cuda()
    fit = fit_train([t for _,_,t in train.items])
    ref = membership(targets(val),fit["retention_median"])
    assert ref==read(folder/"validation_groups.json")
    for a in all_arms:
        model = make_model(11027,"learnable")
        model.load_state_dict(torch.load(folder/"runs"/"11027"/a/"latest.pth",
                              weights_only=True,map_location="cpu")["model"])
        r = rows[a][-1]
        assert r["peak_bytes"]>0 and r["elapsed_s"]>0
        assert all(v>0 for v in r["encoder_grad"].values())
        if a in ("SP","PAD","EQ","SPH"):
            assert r["probe"]["penalty_grad_norm"]>0
            assert len(r["regions"]["layers"])==sum(isinstance(m,io.ev.MultiStepLIFNode)
                                                     for m in model.backbone.modules())
        before = state_hash(model.state_dict())
        from unittest.mock import patch
        # Alter GT alone in the evaluator. Tensor contents and batch order stay fixed.
        def observe(targets_in):
            calls = model.calls
            with patch.object(bench,"batch_at",return_value=(raw.cpu(),targets_in,None)):
                result = io.ev.infer(model,val)
            assert model.calls==calls+1
            return state_hash([{k:r[k] for k in ("boxes","labels","scores","spikes","elements")} for r in result])
        empty = [dict(t,boxes=t["boxes"][:0],labels=t["labels"][:0]) for t in truth]
        assert observe(truth)==observe(empty)==observe([dict(t,labels=1-t["labels"]) for t in truth])
        assert state_hash(model.state_dict())==before
        if a in ("R","H","DEN","SPH"):
            w = [w for b in r["anchor_batches"] for w in b["weights"]]
            assert abs(np.mean(w)-1)<1e-5 and .49999<=min(w)<=max(w)<=1.50001
            assert sum(sum(b["matched"].values()) for b in r["anchor_batches"])==len(w)
        print(a,"GT invariance and checkpoint OK")
    # Compare the adapted path with the original retention calculation at identical initialization.
    def observe_step(new):
        model = make_model(11027,"learnable").train()
        if new:
            pred,parts,w = weighted_forward(model,raw,y,truth,1.)
        else:
            pred,parts = model(raw,y,truth)
        parts["loss"].backward()
        value = state_hash([pred,parts,[param.grad for param in model.parameters()]])
        functional.reset_net(model)
        return value
    assert observe_step(True)==observe_step(False)
    model = make_model(11027,"learnable").train()
    region = Regions()
    with region.attach(model),activity(model) as (totals,_):
        region.start(truth)
        _,part,w = weighted_forward(model,raw,y,truth,.5)
        n,m = region.finish()
        count,size = accumulate(totals)
        assert n.sum()==count and m.sum()==size
        theta = rows["SPH"][-1]["theta"]
        term = penalty(n,m,theta,"SPH")
        z = m.cpu().numpy()*np.array([.25,1.])
        exact = 100*np.average(np.maximum(0.,(n/m).detach().cpu().numpy()-theta),weights=z)
        assert abs(float(term.detach())-exact)<1e-5
        loss = part["loss"]+term
        assert abs(float(loss.detach())-float(part["loss"].detach())-exact)<1e-4
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad) and p.grad.abs()>0
                   for p in model.event_encoder.parameters())
        functional.reset_net(model)
    before = region.summary()
    validation(model,val)
    assert region.summary()==before
    assert ref==membership(targets(val),fit["retention_median"])
    for i,(_,_,t) in enumerate(val.items):
        t["signals"] = []
    assert fit_train([t for _,_,t in train.items])==fit
    print("Real region sums, GT invariance, E00 membership, R parity and SPH gradients passed")


def completed(folder):
    from unittest.mock import patch
    from convergence_data import file_digest
    import spatial_evaluation as evaluation
    from spatial_io import verify
    from spatial_output import class_table, render

    folder = folder.resolve()
    p = verify(folder,False)
    lock,runs = evaluation.verify_lock(folder,p,replay=True)
    assert evaluation.index(folder,lock)==read(folder/"evidence.json")
    record = read(folder/"screening.json")
    choice = screen(record["points"])
    assert choice==lock["decision"]==record["decision"]
    assert lock["candidates"]==[a for a in ("SP","H") if not choice["failed"][a]]
    assert all(len(r[a])==8 and r[a][-1]["step"]==2048 for r in runs.values() for a in r)
    assert len(lock["runs"])==3*(8+int(choice["run_sph"]))
    assert sum(len(v) for g in runs.values() for v in g.values())==192+24*int(choice["run_sph"])
    assert sum(v[-1]["step"] for g in runs.values() for v in g.values())==49152+6144*int(choice["run_sph"])
    assert len(list((folder/"runs").glob("*/SPH")))==3*int(choice["run_sph"])
    assert all(len({str([r["batches"] for r in rows]) for rows in g.values()})==1 for g in runs.values())

    # Reject replacements even if an individual checkpoint scored higher.
    for bad in ("PAD","SPH"):
        wrong = deepcopy(record)
        wrong["decision"]["candidates"] = [bad]
        reject(evaluation.candidate_record,folder,p,wrong,record["matrix"])
    def validation_only(path):
        if (folder/"evaluation") in path.parents:
            raise AssertionError("Field observation read while selecting candidates")
        return read(path)
    with patch.object(evaluation,"read",validation_only):
        assert evaluation.read_candidates(folder)==lock["candidates"]
    # Vary the Field observations while holding the validation evidence fixed.
    for value in (0.,1.):
        def modified(path):
            if (folder/"evaluation") in path.parents:
                return {"ap50_95":value,"firing":1-value}
            return read(path)
        with patch.object(evaluation,"read",modified):
            assert evaluation.screen_record(folder,p,record["matrix"],runs)==record

    d = read(folder/"results.json")
    assert d["decision"]==choice and d["candidates"]==lock["candidates"]
    assert d["candidate_sha256"]==file_digest(folder/"candidates_locked.json")
    assert d["files"]==read(folder/"evidence.json")
    for name,content in (("classes.csv",class_table(d)),("report.md",render(d))):
        assert (folder/name).read_bytes()==content.encode("utf8")
    for key in ("val","evaluation"):
        data = d[key]
        assert set(data["seeds"])==set(runs)
        assert set(data["effects"])==set(evaluation.MAIN)|(set(evaluation.EXTRA) if choice["run_sph"] else set())
        assert data["bootstrap"]["draws"]==5000
        for s,g in data["seeds"].items():
            assert set(g)==set(runs[s])
            for a,r in g.items():
                assert set(r["recall50_by_class"])=={"Crack","Spalling"}
                if key=="val" and a in ARMS:
                    t = record["points"][s][a]
                    assert t["ap"]==r["ap50_95"] and t["firing"]==r["firing"]
                    for c,k in t["weak"]["counts"].items():
                        group = r["diagnostics"].get(c+"/retention/low",{})
                        assert group.get("gt",0)==k["gt"] and group.get("after",0)==k["hits"]
    print("Verified complete paired histories, replay, decision, Field isolation and reports",lock["candidates"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--restored",type=Path)
    parser.add_argument("--completed",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    if not args.restored and not args.completed:
        decisions(args.reference)
        spatial()
        density()
    if args.smoke:
        integration(args.smoke,args.restored)
    if args.completed:
        completed(args.completed)


if __name__=="__main__":
    main()
