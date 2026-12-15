"""Ground-truth masks are confined to training and detached post-inference diagnostics."""
from collections import Counter
from contextlib import contextmanager
import math

import numpy as np
import torch
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from torch.nn import functional as F

from encoder_loss_data import require
from encoder_loss_model import retention_priority
from loss_comparison_core import spike_target
from spikformer.model import SpikformerFeatureStage


def mask_for(truth,grid,pad=False,image=(256,256)):
    h,w = grid
    ih,iw = image
    masks = np.zeros((len(truth),h,w),dtype=bool)
    margin = int(pad)
    for i,t in enumerate(truth):
        for x,y,r,b in t["boxes"].tolist():
            x,y,r,b = max(0,x),max(0,y),min(iw,r),min(ih,b)
            if r<=x or b<=y:
                continue
            x0,y0 = max(0,math.floor(x*w/iw)-margin),max(0,math.floor(y*h/ih)-margin)
            x1,y1 = min(w,math.ceil(r*w/iw)+margin),min(h,math.ceil(b*h/ih)+margin)
            masks[i,y0:y1,x0:x1] = True
    return torch.from_numpy(masks)


def grid_for(name,shape,parents):
    if len(shape)==5:
        return tuple(shape[-2:])
    if len(shape)==4:
        for stage,(h,w) in parents.items():
            if name.startswith(stage+".") and h*w==shape[-1]:
                return h,w
    raise ValueError(f"Cannot map LIF {name} with shape {tuple(shape)}")


def split_counts(out,mask):
    t,b,c = out.shape[:3]
    require(b==len(mask) and out.numel()==t*c*mask.numel(),"Incorrect mask shape")
    image = out.reshape(t,b,c,-1).sum((0,2))
    fg = mask.flatten(1)
    spikes = torch.stack(((image*fg).sum(),(image*~fg).sum())).double()
    inside = fg.sum()*(t*c)
    sizes = torch.stack((inside,out.numel()-inside))
    return spikes,sizes


class Regions:
    def __init__(self,pad=False):
        self.pad = pad
        self.parents = {}
        self.history = {}
        self.empty = Counter()
        self.expected = []

    def start(self,truth):
        self.truth = truth
        self.parents.clear()
        self.masks = {}
        self.current = {}

    def capture(self,name,out):
        require(name not in self.current,"Repeated LIF layer "+name)
        grid = grid_for(name,out.shape,self.parents)
        if grid not in self.masks:
            self.masks[grid] = mask_for(self.truth,grid,self.pad).to(out.device)
        n,m = split_counts(out,self.masks[grid])
        self.current[name] = n,m,out.detach().sum(),out.numel(),grid

    def finish(self):
        require(set(self.current)==set(self.expected) and self.current,"Incomplete LIF capture")
        ns,ms,checks = [],[],[]
        for name,(n,m,s,size,grid) in self.current.items():
            checks.append((n.detach().sum()==s)&(m.sum()==size))
            ns.append(n)
            ms.append(m)
            values = torch.cat([n.detach(),m.double(),(m==0).double()])
            if name not in self.history:
                self.history[name] = (grid,torch.zeros_like(values))
            self.history[name][1].add_(values)
        ok = torch.stack(checks)
        if not bool(ok.all()):
            bad = [k for k,v in zip(self.current,ok.tolist()) if not v]
            raise ValueError(f"Partition lost spikes or elements in {bad}")
        n,m = torch.stack(ns).sum(0),torch.stack(ms).sum(0)
        self.empty.update(k for k,v in zip(("fg","bg"),m.tolist()) if v==0)
        self.current.clear()
        return n,m

    def summary(self):
        layers = {}
        for name,(grid,values) in self.history.items():
            a,b,m,n,x,y = map(int,values.tolist())
            layers[name] = dict(grid=list(grid),spikes=[a,b],elements=[m,n],empty=[x,y],coverage=m/(m+n))
        counts = {k:[sum(d[k][i] for d in layers.values()) for i in range(2)] for k in ("spikes","elements")}
        return dict(**counts,layers=layers,absent=[self.empty["fg"],self.empty["bg"]],pad=self.pad)

    @contextmanager
    def attach(self,model):
        handles = []
        try:
            for name,module in model.backbone.named_modules():
                if isinstance(module,SpikformerFeatureStage):
                    def stage(_module,args,key=name):
                        self.parents[key] = tuple(args[0].shape[-2:])
                    handles.append(module.register_forward_pre_hook(stage))
                if isinstance(module,MultiStepLIFNode):
                    self.expected.append(name)
                    def observe(_module,_args,out,key=name):
                        self.capture(key,out)
                    handles.append(module.register_forward_hook(observe))
            require(self.expected,"Missing backbone LIF layers")
            yield self
        finally:
            for handle in handles:
                handle.remove()


def regional_targets(rows):
    require(len(rows)>=2,"Incomplete regional warm-up")
    return [spike_target(sum(r["regions"]["spikes"][i] for r in rows[:2]),
                         sum(r["regions"]["elements"][i] for r in rows[:2])) for i in range(2)]


def penalty(n,m,theta,arm):
    require(arm in ("EQ","SP","PAD","SPH") and len(theta)==2 and all(0<x<=.8 for x in theta),
            "Invalid regional thresholds")
    rates = n/m.clamp_min(1)
    excess = F.relu(rates-n.new_tensor(theta))
    mass = m*n.new_tensor([1. if arm=="EQ" else .25,1.])
    return (100*(mass*excess).sum()/mass.sum()).float()


def priorities(raw,spikes,truth,alpha):
    """Use current K/N, detached, and mid-ranks fitted exclusively on train."""
    require(alpha in (0.,.5,1.),"Unknown retention share")
    values = retention_priority(raw,spikes,truth)
    result,reasons = [],[]
    for u,t in zip(values,truth,strict=True):
        group,labels = [],[]
        for r,v in zip(u.tolist(),t["signals"],strict=True):
            den = v["D"]
            reason = "empty" if not v["N"] else "lost" if r<0 else "ok"
            group.append(-1. if den<0 or (r<0 and alpha>0) else alpha*r+(1-alpha)*den)
            labels.append(reason)
        result.append(group)
        reasons.append(labels)
    return result,reasons


def weighted_forward(model,raw,labels,truth,alpha):
    require(model.training and labels is not None,"Training-only positive weighting")
    reasons = []

    def build_priorities(counts, spikes):
        weights, groups = priorities(counts, spikes, truth, alpha)
        reasons.extend(groups)
        return weights

    with model.weight_boxes(build_priorities) as objective:
        pred, parts = model(raw, labels)
    gt = Counter(k for g in reasons for k in g)
    matched = Counter(reasons[i][j] for i,(_,ids) in objective.matches.items() for j in ids.tolist())
    pos = objective.positive.detach()
    weights = pos.tolist()
    require(sum(matched.values())==len(weights) and all(.499999<=w<=1.500001 for w in weights)
            and (not weights or abs(np.mean(weights)-1)<1e-5),"Invalid matched weights")
    stats = dict(weights=weights,eligible=objective.eligible,gt=dict(gt),matched=dict(matched),
                 neutral=sum(abs(w-1)<=1e-6 for w in weights),
                 uniform=bool(objective.eligible and all(abs(w-1)<=1e-6 for w in weights)))
    return pred,parts,stats
