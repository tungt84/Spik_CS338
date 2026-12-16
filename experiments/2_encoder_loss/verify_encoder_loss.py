"""Executable contract checks for the W60 paired encoder study."""
import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from spikingjelly.clock_driven import functional

import evcivil_encoder_loss_comparison as run
import encoder_loss_audit as audit
import evcivil_loss_comparison as original
from convergence_data import digest, file_digest
from encoder_loss_analysis import CONTRASTS, choose, effect
from encoder_loss_data import REFERENCE, CountWindows, bench, cached, read, verify_raw
from encoder_loss_model import (ARMS, FixedLeaky, make_model, parameters, retention_priority,
                                train_epoch, validation)
from loss_comparison_core import activity, accumulate, comparable, matched_weights, state_hash
from verify_loss_comparison import check_fixtures, check_head, reject
from verify_loss_scoring import check_fixture


def data_cases(folder):
    train,val = cached(folder,True)
    manifest = read(bench.MANIFEST)
    rows = manifest["splits"]["train"][:len(train)]
    bad = deepcopy(train.items)
    idx,values,t = bad[0]
    bad[0] = idx,values,dict(t,labels=1-t["labels"])
    reject(verify_raw,bad,rows,manifest["records"])
    reject(verify_raw,list(reversed(train.items)),rows,manifest["records"])
    bad[0] = idx,values,t
    values[0] += 1
    repeat = CountWindows(bad,"fixed","train",True)
    assert repeat.stats["support_sha256"]==train.stats["support_sha256"]
    assert repeat.stats["sha256"]!=train.stats["sha256"]
    assert audit.gradient_equivalence(train)
    return train,val


def cuda_cases(train,val):
    images,truth,labels = bench.batch_at(train,range(4))
    raw,y = images.cuda(),labels.cuda()
    first = set()
    for code,(kind,arm) in ARMS.items():
        model = make_model(11027,kind)
        first.add(model.detector_initial)
        before = parameters(model)
        enc,backbone = [],[]
        def capture(m,args,out):
            enc.append(state_hash(out))
        h1 = model.event_encoder.register_forward_hook(capture)
        def receive(m,args):
            backbone.append(state_hash(args[0]))
        h2 = model.backbone.register_forward_pre_hook(receive)
        opt = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
        with activity(model) as (totals,_):
            _,losses = model(raw,y,truth if arm=="R" else None)
            assert len(enc)==1 and enc==backbone and enc[0]==state_hash(FixedLeaky()(raw))
            n,m = accumulate(totals)
            losses["loss"].backward()
            if kind=="learnable":
                grads = [p.grad for p in model.event_encoder.parameters()]
                assert len(grads)==3 and all(torch.isfinite(g) and g.abs()>0 for g in grads)
            opt.step()
            functional.reset_net(model)
            after = parameters(model)
            if kind=="fixed":
                assert before==after and not list(model.event_encoder.parameters())
            else:
                assert all(after[k]!=before[k] for k in ("tau_ms","event_weight","v_th"))
            validation(model,val)
            assert len(enc)==2 and enc==backbone
            n2,m2 = accumulate(totals)
            assert n2==n and m2==m
        h1.remove()
        h2.remove()
        for invalid in (0.,float("nan"),None):
            reject(train_epoch,model,opt,train,11027,3,arm,invalid)
    assert len(first)==1
    a = dict(step=256,train_spikes=1,train_elements=2)
    b = dict(step=512,train_spikes=3,train_elements=98)
    config = dict(warmup_updates=512)
    assert original.threshold([a],config) is None
    assert original.threshold([a,b],config)==original.threshold([a,b,dict(step=513)],config)==.032
    reject(original.threshold,[a,dict(b,step=511)],config)
    print("A-F encoder calls, tensors, detector identity, gradients, validation isolation and threshold passed")


def priorities():
    raw = torch.tensor([[[[[2.,1.,3.,1.,0.]]]],[[[[2.,1.,3.,1.,0.]]]]],device="cuda")
    boxes = torch.tensor([[-1,0,2,1],[2,0,4,1],[4,0,7,1]])
    truth = [dict(boxes=boxes),dict(boxes=boxes)]
    spikes = (raw>1).float().requires_grad_()
    a = retention_priority(raw,spikes,truth)
    assert not any(x.requires_grad for x in a)
    torch.testing.assert_close(a[0],a[0].new_tensor([1/3,1/4,-1.]))
    changed = spikes.detach().clone()
    changed[0,...,0] = 0
    changed[1,...,1] = 1
    b = retention_priority(raw,changed,truth)
    assert b[0].tolist()==[-1.,.25,-1.] and b[1].tolist()==[0.,.25,-1.]
    assert not retention_priority(raw[:1],spikes[:1],[dict(boxes=boxes[:0])])[0].numel()
    labels = torch.tensor([[1.,1.,0.],[0.,1.,1.]],device="cuda").view(-1,1)
    matches = {i:(mask.cpu().bool(),torch.tensor([1,0])) for i,mask in enumerate(labels.view(2,3))}
    w1,_,n1 = matched_weights([p.tolist() for p in a],matches,labels)
    w2,_,n2 = matched_weights([p.tolist() for p in b],matches,labels)
    assert (n1,n2)==(4,3) and not torch.equal(w1,w2)
    assert w2[1]==1 and w2[4]>w2[5] and torch.all(w2[labels==0]==1)
    assert not comparable(.10,.111)
    print("Clipped GT, duplicate counts, current K/N, detached priorities and CPU matches passed")


def damaged_import(old):
    before = audit.inventory(old)
    if not before:
        raise FileNotFoundError(old)
    # The original archived verifier compared its own sources directly.
    options = {"reference_hash": audit.REFERENCE_CONFIG_SHA} if hasattr(audit, "REFERENCE_CONFIG_SHA") else {}
    protocol = original.verify_protocol(old, False, **options)
    seed,arm = 11027,"B"
    selection = read(old/"selection.json")
    history = read(old/str(seed)/arm/"history.json")
    args = (old,protocol,selection,seed,arm,history[0]["initial"])
    assert audit.check_legacy(*args)[0]["arm"]=="B"
    reject(audit.check_legacy,*args[:4],"D",args[-1])
    with patch.object(audit,"read",return_value=history[:-1]):
        reject(audit.check_legacy,*args)
        assert audit.budget([dict(ok=True)]*8+[dict(ok=False)])["new"]==18
    runtime = dict(protocol["runtime"],gpu="other")
    with patch.object(original,"runtime",return_value=runtime):
        result = audit.audit(old,protocol["cache"],None,False)
        assert result["budget"]["new"]==18 and "GPU" in result["reason"]
    state = torch.load(old/str(seed)/arm/"latest.pth",weights_only=True,map_location="cpu")
    state["signature"] = ("wrong",seed,arm,history[0]["initial"])
    with patch.object(torch,"load",return_value=state):
        reject(audit.check_legacy,*args)
    # Exercise the full import decision, preserving eight successful simulated neighbors.
    for error in (ValueError("Missing epoch"),ValueError("Damaged checkpoint")):
        def single_failure(folder,p,selection,s,a,initial):
            if (s,a)==(seed,arm):
                raise error
            return dict(path="test",epoch=1,ap=.1),[dict(coco={},firing_rate=.1)]
        with patch.object(audit,"check_legacy",side_effect=single_failure), \
             patch.object(audit,"make_model"), patch.object(audit,"validation",return_value=({},.1,{})), \
             patch.object(original,"prefix",return_value=[]), patch.object(audit,"archival_source"), \
             patch.object(torch,"load",return_value=dict(model={})):
            result = audit.audit(old,protocol["cache"],None,False)
        assert sum(c["ok"] for c in result["checks"])==8
        assert result["budget"]==dict(new=18,reuse=False,imported=0)
    assert audit.budget([dict(ok=True)]*8)["new"]==18
    assert before==audit.inventory(old)
    print("Missing epoch, wrong GPU, damaged checkpoint, old D rejected. Original files preserved")


def decisions():
    runs = {seed:{c:[dict(epoch=i,coco=dict(ap50_95=.1),firing_rate=.05) for i in range(1,9)]
                  for c in ARMS} for seed in original.ORDERS}
    assert choose(runs)["code"]=="A"
    g = runs[11027]
    g["D"][-1]["firing_rate"] = .04
    assert choose(runs)["code"]=="D"
    g["A"][-1]["coco"]["ap50_95"] = .10001
    g["D"][1]["coco"]["ap50_95"] = .8
    before = choose(runs)
    assert before["code"]=="A"
    g["D"][-1]["field"] = 1.
    assert choose(runs)==before
    for bad in (0,float("nan")):
        invalid = deepcopy(runs)
        invalid[11027]["A"][-1]["coco"]["ap50_95"] = bad
        reject(choose,invalid)
    reject(choose,{11027:g})
    del g["E"]
    reject(choose,runs)
    values = dict(zip("ABCDEF",[10,12,9,17,19,16],strict=True))
    assert [effect(values,k) for k in CONTRASTS.values()]==[7,7,7,2,-1,2,-1,0,0]
    values.update(E=23,F=13)
    assert [effect(values,k) for k in CONTRASTS.values()]==[7,11,4,2,-1,6,-4,4,-3]
    print("Paired simple effects, interactions, ties, missing pairs, warm-up and Field isolation passed")


def recovery(smoke,other):
    p = run.verify_protocol(smoke,True)
    assert run.verify_protocol(other,True)["id"]==p["id"]
    for code,(kind,arm) in ARMS.items():
        path = Path(kind)/"11027"/arm/"latest.pth"
        a,b = [torch.load(f/path,weights_only=True,map_location="cpu") for f in (smoke,other)]
        for state in (a,b):
            for r in state["history"]:
                del r["train_s"],r["elapsed_s"]
        assert len(b["history"])==3 and state_hash(a)==state_hash(b),code
    run.check_seed(other,p,11027)
    print("Identical A-F checkpoints including histories except elapsed time, optimizer, RNG and spikes")


def reporting_cases():
    from encoder_loss_output import contrast_table, interval_pp, thresholds
    scores = {s:{c:dict(ap50_95=v/100,firing=v/200) for c,v in zip("ABCDEF",[10,12,9,17,23,13])}
              for s in original.ORDERS}
    draws = {s:{c:np.tile([v["ap50_95"],v["firing"]],(5000,1)) for c,v in g.items()}
             for s,g in scores.items()}
    contrasts = contrast_table(scores,draws)
    for metric,factor in (("ap50_95",1),("firing",.5)):
        np.testing.assert_allclose([v[metric]["mean"]["pp"] for v in contrasts.values()],
                                   np.array([7,11,4,2,-1,6,-4,4,-3])*factor)
        np.testing.assert_allclose(contrasts["(E-D)-(B-A)"][metric]["mean"]["ci95_pp"],
                                   [4*factor,4*factor])
    assert interval_pp(np.ones(4749),4750)["ci95_pp"] is None
    assert interval_pp(np.ones(4750),4750)["ci95_pp"]==[100.,100.]
    scores[11027]["B"].update(ap50_95=.095,firing=.04)
    assert thresholds(scores[11027])["fixed"]["spike_pass"]
    check_fixture()
    print("Nine paired estimands, bootstrap limits and point goals passed")


def completed(folder):
    import encoder_loss_report as report
    protocol = run.verify_protocol(folder,False)
    seal,runs = report.verify_seal(folder,protocol)
    assert seal["decision"]==choose(runs) and len(seal["runs"])==18
    assert all(e["warmup"]==(e["epoch"]<=2) and file_digest(folder/e["path"])==e["sha256"]
               for e in seal["runs"])
    with patch.object(report,"selection",return_value=(seal,runs)):
        for key,value in (("sha256","invalid"),("warmup",not seal["runs"][0]["warmup"])):
            fake = deepcopy(seal)
            fake["runs"][0][key] = value
            with patch.object(report,"read",return_value=fake):
                reject(report.verify_seal,folder,protocol)
        with patch.object(report,"read",side_effect=FileNotFoundError("Missing lock")):
            reject(report.verify_seal,folder,protocol)
        with patch.object(run,"verify_protocol",return_value=protocol):
            other = "fixed" if seal["encoder"]=="learnable" else "learnable"
            reject(report.read_choice,folder,other)
            reject(report.read_choice,folder,None,[11027])
    decision = report.read_choice(folder,seal["encoder"],original.ORDERS)
    assert decision==seal["decision"]
    if (folder/"results.json").exists():
        data = read(folder/"results.json")
        assert data["selection"]==digest(seal) and data["decision"]==decision
        assert data["level"]=="pilot" and data["budget"]["steps"]==36864
        assert data["bootstrap"]["sha256"]==digest(read(folder/"bootstrap_draws.json"))
        assert data["bootstrap"]["n"]==5000
    print("Phase 3 readback, wrong encoder/seed/hash, warm-up and missing lock checks passed",decision)


def wrong_identity(smoke):
    p = run.verify_protocol(smoke,True)
    with patch.object(run.bench,"MANIFEST",smoke/"cache.json"):
        reject(run.verify_protocol,smoke,True)
    path = smoke/"fixed"/"11027"/"B"
    correct = torch.load(path/"latest.pth",weights_only=True,map_location="cpu")["signature"]
    for i,value in enumerate(["other",24029,"R","wrong"]):
        wrong = list(correct)
        wrong[i] = value
        reject(run.restore,path,p,tuple(wrong),None,None)
    rows = read(smoke/"learnable"/"11027"/"B"/"history.json")
    assert rows[0]["val_encoding"]["bit_changes"]==0 and rows[0]["encoder"]!=rows[1]["encoder"]
    print("Wrong identity, manifest and unchanged spike fixture passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke",type=Path)
    modes.add_argument("--completed",type=Path)
    modes.add_argument("--report-fixtures",action="store_true")
    parser.add_argument("--restored",type=Path)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    if args.report_fixtures:
        decisions()
        reporting_cases()
        return
    if args.completed:
        completed(args.completed)
        return
    if args.restored:
        recovery(args.smoke,args.restored)
        return
    decisions()
    check_fixtures()
    check_head()
    priorities()
    wrong_identity(args.smoke)
    cuda_cases(*data_cases(args.smoke))
    damaged_import(args.reference)


if __name__=="__main__":
    main()
