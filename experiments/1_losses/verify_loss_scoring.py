"""COCO, recording resampling, locking, and on-device scoring checks."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import evcivil_loss_comparison as run
import loss_comparison_evaluation as ev
from convergence_metrics import coco_metrics, decode_benchmark
from loss_comparison_data import read
from loss_comparison_statistics import decisions, interval, make_draws, multiplicities, payload, score
from verify_loss_comparison import reject


def check_fixture():
    output=torch.tensor([[15.,15.,10.,10.,.8,.9,.0001],[15.,15.,10.,10.,.7,.9,.0001],
                         [45.,45.,10.,10.,.001,.0001,.5]])
    pred=decode_benchmark(output[None])[0]
    torch.testing.assert_close(pred["scores"],torch.tensor([.72]))
    t=dict(id="x",record="r",boxes=[[10,10,20,20],[40,40,50,50]],labels=[0,1],
           signals=[dict(N=1,K=1,retention=1.),dict(N=1,K=0,retention=0.)],lighting="daylight")
    p=ev.prediction(output,pred,t,4,100)
    d=ev.diagnostics([t],[p],{"Crack":.4,"Spalling":.3})
    assert d["Crack"]["after"]==1 and d["Spalling"]["after"]==0 and d["Spalling"]["before"]==1
    assert d["Spalling/retention/lost"]["gt"]==1 and d["Crack/size/small"]["before_top_class"]==1
    targets=[dict(t,id=str(i),record=str(i//2),labels=[i//4],boxes=[t["boxes"][i//4]]) for i in range(8)]
    exact=[dict(id=str(i),labels=x["labels"],boxes=x["boxes"],scores=[.85],spikes=i+1,elements=100+i)
           for i,x in enumerate(targets)]
    draws=make_draws(targets,{},n=32)
    assert draws==make_draws(targets,{},n=32)
    weights=multiplicities(draws)
    metrics,ap=score(targets,exact,draws,weights)
    np.testing.assert_allclose(ap[:,0],1.)
    assert metrics["ap50_95"]>.999 and metrics["recall50_by_class"]["Crack"]==1
    wrong=[dict(p,labels=[1-p["labels"][0]]) for p in exact]
    empty=[dict(p,boxes=[],scores=[],labels=[]) for p in exact]
    for pred in (wrong,empty):
        metrics,ap=score(targets,pred,draws,weights)
        assert metrics["ap50_95"]==0. and np.all(ap[:,0]==0.)
    short=make_draws(targets[:4],{},n=8)
    _,ap=score(targets[:4],exact[:4],short,multiplicities(short))
    assert np.isnan(ap[:,0]).all()
    tests=list(exact)
    tests[2]=empty[2]
    tests[4]=wrong[4]
    tests[5]=dict(exact[5],scores=[.43])
    for i in (0,1,3,6):
        tests[i]=dict(exact[i],boxes=[[60,61,75,70]]+exact[i]["boxes"],
                      labels=exact[i]["labels"]*2,scores=[.85,.85])
    metrics,ap=score(targets,tests,draws,weights)
    np.testing.assert_array_equal(ap,score(targets,tests,draws,weights)[1])
    np.testing.assert_allclose(metrics["ap50_95"],coco_metrics(*payload(targets,tests))["ap50_95"])
    assert weights.max()>=2
    for indices,row in zip(draws["indices"],ap,strict=True):
        gt,dt=payload(targets,tests,indices,draws["records"])
        assert len(set(x["id"] for x in gt["images"]))==8
        np.testing.assert_allclose(coco_metrics(gt,dt)["ap50_95"],row[0],atol=1e-14)
        obs=[tests[j] for i in indices for j in (i*2,i*2+1)]
        np.testing.assert_allclose(row[1],sum(v["spikes"] for v in obs)/sum(v["elements"] for v in obs))
    print("COCO exact, wrong class, missing class, empty predictions, NMS and repeated recording draws passed.")


def check_rules():
    assert interval([0.]*5000)["direction"]=="uncertain"
    assert interval([-1.]*5000)["direction"]=="negative"
    assert interval([1.]*4749)["direction"]=="uncertain"
    points=dict(B=[.1,.1],S=[.1,.09],R=[.2,.08],D=[.15,.1])
    def decision(ok=True,independent=True):
        samples={k:np.tile(v,(5000,1)) for k,v in points.items()}
        return decisions(points,samples,ok,independent)
    m=decision()
    assert m["objectives"]["S"]["confirmation"]=="failed"
    assert m["objectives"]["R_D"]["confirmation"]=="passed"
    assert decision(False)["objectives"]["R_D"]["confirmation"]=="uncertain"
    assert decision(True,False)["objectives"]["R"]["confirmation"]=="BLOCKED"
    points["B"]=[0.,0.]
    assert decision()["objectives"]["S"]["confirmation"]=="uncertain"
    print("Five margins and evidence restrictions passed.")


def check_lock(folder,protocol):
    seal,runs=ev.selection(folder,protocol)
    with patch.object(ev,"read",side_effect=FileNotFoundError()):
        reject(ev.check_seal,folder,seal)
    with patch.object(ev,"read",return_value=seal),patch.object(ev,"file_digest",return_value="bad"):
        reject(ev.check_seal,folder,seal)
    for seed,group in runs.items():
        for arm,rows in group.items():
            reject(run.validate_rows,rows[:1]+rows[2:],protocol,seed,arm)
    print("Corrupt/missing lock and incomplete validation rejected.")


def check_seed(folder,seed):
    protocol=run.verify_protocol(folder,False)
    group={}
    for arm in run.ORDERS[seed]:
        rows=read(folder/str(seed)/arm/"history.json")
        run.validate_rows(rows,protocol,seed,arm)
        ev.check_checkpoint(folder,protocol,seed,arm,rows)
        group[arm]=rows
        assert run.prefix(rows)==run.prefix(next(iter(group.values())))
        assert len(rows)==8 and rows[-1]["step"]==2048
    decision=run.decide({seed:group})
    print(seed,"paired, warmup target",group["B"][1]["target"],"runtime",
          sum(r["elapsed_s"] for rows in group.values() for r in rows),decision["intensity"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if args.seed:
        check_seed(args.output,args.seed)
    else:
        check_fixture()
        check_rules()
        if args.smoke:
            protocol=run.verify_protocol(args.smoke,True)
            check_lock(args.smoke,protocol)
            ev.evaluate(None,args.smoke,protocol)
            if Path(__file__).with_name("loss_comparison_report.py").exists():
                ev.report(args.smoke,protocol)
        if args.output:
            check_lock(args.output,run.verify_protocol(args.output,False))
