"""Checks for E00, train-only calibration, matched gradients and exact CUDA recovery."""
import argparse
import ast
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from spikingjelly.clock_driven import functional

import evcivil_loss_comparison as run
from convergence_data import digest
from leaky_windows import count_views
from loss_comparison_core import (ComparisonHead, accumulate, activity, balanced_weights, comparable,
                                  make_model, matched_weights, spike_penalty, spike_target, state_hash)
from loss_comparison_data import Windows, attach, bench, cached, describe, e00, fit_train, read, signals
from loss_comparison_field import classify, choose, field_level
from verify_loss_convergence import loss_fixture
from yolox.head import YOLOXHead


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, RuntimeError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection: {fn}")


def check_data(folder, data, history):
    info = read(folder/"cache.json")
    train = cached(folder,info,"train")
    val = cached(folder,info,"val")
    assert (len(train),len(val)) == (1024,192)
    assert [x.stats["recordings"] for x in (train,val)] == [128,24]
    keys = read(bench.MANIFEST)
    reference = history/"notebook-train"/"evcivil-event-weighted-bce-20261212-044511-638020"/"runner.py"
    definitions = [node for node in ast.parse(reference.read_text(encoding="utf8")).body
                   if isinstance(node,ast.FunctionDef) and node.name in
                   {"count_events","recording_timestamps","anchored_spikes"}]
    ns = dict(np=np,torch=torch,h5py=h5py,lru_cache=lru_cache)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(reference),"exec"),ns)
    for name, dataset in (("train",train),("val",val)):
        record, ts, _ = keys["splits"][name][0]
        label = data/keys["records"][record]["label"]
        event = label.with_name(label.name.replace("_label.npy","_events.h5"))
        counts, _ = ns["count_events"](event,ts-60000,ts,16,(256,256))
        expected = ns["anchored_spikes"](counts.unsqueeze(0))[0]
        assert torch.equal(expected,dataset[0][0]) and expected.sum()>0
    reject(Windows, list(reversed(train.items)),train.stats)
    bad = list(train.items)
    idx,t = bad[0]
    bad[0]=(idx,dict(t,labels=1-t["labels"]))
    reject(Windows,bad,train.stats)
    fit = fit_train([t for _,t in train.items])
    assert digest(fit)==info["train_fit"]
    val.items[0][1]["signals"] = []
    assert fit_train([t for _,t in train.items]) == fit
    assert all(row["distinct"] > 1 for row in fit["histogram"].values())
    print("Reference E00, train-only fit, label/order rejection and cohort verified.")


def check_fixtures():
    times=np.array([0,1,1,3751,3751,60001,60002])
    fields=dict(x=np.zeros(7),y=np.zeros(7),polarity=np.array([0,0,0,0,1,1,0]))
    idx,v=count_views(fields,times,60001)["fixed"]
    assert idx.tolist()==[0,2*65536,3*65536,31*65536] and v.tolist()==[2,1,1,1]
    assert not len(count_views(fields,times,120003)["fixed"][0])
    assert not e00(torch.zeros(16,2,1,1)).any()
    raw=torch.tensor([[[[2.,1.,1.,1.,1.,0.]]]])
    boxes=torch.tensor([[-1,0,2,1],[2,0,5,1],[5,0,7,2],[0,0,1,1]])
    a,b,c,d=signals(raw,e00(raw),boxes)
    assert (a["A"],a["N"],a["K"],a["density"],a["retention"])==(2,3,2,1.5,2/3)
    assert a["N"]==b["N"] and b["K"]==0 and c["N"]==0 and d["K"]==2
    target=dict(signals=[a,b,c,d,a.copy()],record="x",labels=torch.tensor([0,1,1,1,0]))
    fit=fit_train([target])
    attach(target,fit)
    assert a["D"]==target["signals"][-1]["D"] and b["R"]==c["R"]==c["D"]==-1 and b["D"]>=0
    row=dict(id="field/new",label="new",event_sha256="same",label_sha256="L",session=None)
    assert classify(row,set(),{"same"},set())==["prior_event_sha256"]
    assert not choose([dict(row,dominant_class=0,excluded=[])])
    assert field_level(False,True)=="field_reused" and field_level(False,False)=="validation_only"
    assert field_level(True,True)=="field_independent"
    rows=[dict(row,id=str(i),label=str(i),dominant_class=i%2,session=str(i),event_sha256="e"+str(i),
               label_sha256="l"+str(i),excluded=[],lighting=str(i%3)) for i in range(34)]
    assert len(choose(rows))==32 and len(choose(rows[:30]))==30
    assert [x["id"] for x in choose(rows)]==[x["id"] for x in choose(rows[::-1])]
    n,d=accumulate([(torch.tensor(1.),2),(torch.tensor(3.),98)])
    assert n.item()==4 and d==100 and spike_target(n.item(),d)==.032
    for bad in [0.,float("nan"),101.]:
        reject(spike_target,bad,100)
    reject(spike_target,1,0)
    rates=torch.tensor([.042,.032,.029],requires_grad=True)
    penalty=spike_penalty(rates,.032)
    torch.testing.assert_close(penalty,torch.tensor([1.,0.,0.]))
    penalty.sum().backward()
    torch.testing.assert_close(rates.grad,torch.tensor([100.,0.,0.]))
    assert comparable(.05,.06) and not comparable(.049,.05) and not comparable(.05,.061)
    for u in ([.2],[.1,.1],[-1.,-1.],[]):
        assert torch.all(balanced_weights(torch.tensor(u))==1)
    torch.testing.assert_close(balanced_weights(torch.tensor([.2,.8])),torch.tensor([.9,1.1]))
    w=balanced_weights(torch.tensor([0.]*22+[1.]))
    assert w.max()==1.5 and w.min()>=.5 and torch.isclose(w.mean(),torch.tensor(1.))
    y=torch.tensor([1.,0.,1.,1.,0.,1.,0.,0.,0.]).view(-1,1)
    matches={0:(torch.tensor([True,False,True]),torch.tensor([1,1])),
             1:(torch.tensor([True,False,True]),torch.tensor([0,1]))}
    weights,_,eligible=matched_weights([[.1,.2],[.8,.8],[]],matches,y)
    expected=torch.tensor([.9,1.,.9,1.1,1.,1.1,1.,1.,1.]).view_as(y)
    torch.testing.assert_close(weights,expected)
    assert eligible==4
    logits=torch.zeros_like(y,requires_grad=True)
    (torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")*weights).sum().backward()
    torch.testing.assert_close(logits.grad,(.5-y)*expected)
    print("Field eligibility, binning, box signals, boundaries and matched weights passed.")


def check_head():
    loss_fixture()
    for classes in (1,2):
        torch.manual_seed(338)
        base=YOLOXHead(num_classes=classes,in_channels=(8,16,32)).eval()
        head=ComparisonHead(num_classes=classes,in_channels=(8,16,32)).eval()
        head.load_state_dict(base.state_dict())
        maps=[torch.randn(2,c,n,n,requires_grad=True) for c,n in ((8,8),(16,4),(32,2))]
        y=torch.zeros(2,3,5)
        y[0,:2]=torch.tensor([[classes-1,12,12,8,8],[0,52,52,8,8]])
        for labels,priority in ((y,[[.2,.8],[]]),(torch.zeros_like(y),[[],[]])):
            pred,l=base(maps,labels)
            out,b=head(maps,labels)
            for k in l:
                torch.testing.assert_close(l[k],b[k])
            def grads(loss):
                return torch.autograd.grad(loss["loss"],maps,retain_graph=True)
            ref=grads(l)
            torch.testing.assert_close(ref,grads(b),rtol=0,atol=0)
            for priority_ in (priority,[[.5]*len(x) for x in priority]):
                out,weighted=head(maps,labels,priority_)
                torch.testing.assert_close(pred,out)
                for key in ("cls_loss","giou_loss","num_fg"):
                    torch.testing.assert_close(l[key],weighted[key])
                if priority_==priority and len(priority[0]):
                    assert weighted["conf_loss"]!=l["conf_loss"]
                else:
                    torch.testing.assert_close(l["loss"],weighted["loss"])
                    torch.testing.assert_close(ref,grads(weighted),rtol=0,atol=0)
        assert torch.equal(base(maps)[0], head(maps)[0])
        y[1,:2]=y[0,:2].flip(0)
        priorities=[[.1,.2],[.8,.9]]
        original=head.get_assignments
        out,weighted=head(maps,y,priorities)
        ref=grads(weighted)
        def on_cpu(*args,**kw):
            return original(*args,**kw,mode="cpu")
        with patch.object(head,"get_assignments",side_effect=on_cpu) as assign:
            fallback,weighted_cpu=head(maps,y,priorities)
            assert assign.call_count==2 and head.weight_stats[1]>=4
            torch.testing.assert_close(out,fallback)
            torch.testing.assert_close(ref,grads(weighted_cpu),rtol=0,atol=0)
            for key in weighted:
                torch.testing.assert_close(weighted[key],weighted_cpu[key])
    print("Original BCE, objectness, 1/2-class and empty-batch gradients passed.")


def check_cuda(smoke):
    protocol=run.verify_protocol(smoke,True)
    train=cached(smoke,protocol["cache"],"train")
    val=cached(smoke,protocol["cache"],"val")
    model=make_model(11027)
    assert bench.weight_hash(model)==bench.weight_hash(bench.model_for(11027,"cuda"))
    images,_,labels=bench.batch_at(train,range(4))
    with activity(model) as (totals, silent):
        _,losses=model(images.cuda(),labels.cuda())
        count,size=accumulate(totals)
        rate=(count/size).float()
        weight=model.backbone.sps1.conv.weight
        def grad(loss):
            return torch.autograd.grad(loss,weight,retain_graph=True)[0]
        base=grad(losses["loss"])
        torch.testing.assert_close(base,grad(losses["loss"]+spike_penalty(rate,0.,0.)),rtol=0,atol=0)
        term=spike_penalty(rate,rate.item()/2)
        assert torch.isfinite(grad(term)).all() and grad(term).abs().sum()>0
        assert not torch.equal(base,grad(losses["loss"]+term))
        functional.reset_net(model)
        bench.evaluate(model,val,"cuda")
        assert accumulate(totals)[1]==size
        assert all(not torch.is_tensor(m.v) or not m.v.any() for m in model.backbone.modules() if hasattr(m,"v") and (torch.is_tensor(m.v) or isinstance(m.v,float)))
    run.histories(smoke,protocol)
    print("CUDA gradients and validation isolation passed.")


def check_resume(smoke, restored):
    protocol=run.verify_protocol(smoke,True)
    assert run.verify_protocol(restored,True)==protocol
    for arm in "BSRD":
        pair=[]
        for folder in (smoke,restored):
            path=folder/"11027"/arm
            state=torch.load(path/"latest.pth",weights_only=True,map_location="cpu")
            rows=state.pop("history")
            assert rows==read(path/"history.json")
            run.validate_rows(rows,protocol,11027,arm)
            reject(run.validate_rows,rows[:-1],protocol,11027,arm)
            reject(run.validate_rows,rows,protocol,24029,arm)
            assert state["step"]==6 and state["target"]==run.threshold(rows,protocol["config"])
            assert state_hash(state["best"])==state_hash(torch.load(path/"best.pth",weights_only=True,map_location="cpu"))
            for row in rows:
                del row["train_s"],row["elapsed_s"]
            pair.append((state_hash(state),rows))
        assert pair[0]==pair[1],arm
    for key in ("sources","manifest"):
        broken=deepcopy(protocol)
        if key=="manifest":
            broken["cache"][key]="broken"
        else:
            broken["config"][key]={}
        with patch.object(run,"read",side_effect=lambda p: broken if p.name=="protocol.json" else read(p)):
            reject(run.verify_protocol,restored,True)
    print("All states, counts, RNG and histories match. Incomplete or mismatched inputs rejected.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--data",type=Path,default=bench.ROOT/"data")
    parser.add_argument("--history",type=Path,default=bench.ROOT/"pilot_runs")
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--restored",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    check_fixtures()
    check_head()
    if args.smoke:
        check_cuda(args.smoke)
        if args.restored:
            check_resume(args.smoke,args.restored)
    if args.output:
        check_data(args.output,args.data,args.history)
