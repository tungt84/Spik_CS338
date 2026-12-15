"""Paired encoder × loss detector. Raw counts enter every arm exactly once."""
from contextlib import contextmanager
import math
import random

import numpy as np
import torch
from spikingjelly.clock_driven import functional

from encoder_loss_data import bench, require
from lif2_signals import box_regions
from loss_comparison_core import (ComparisonDetector, PositiveBCE, accumulate, activity, spike_penalty,
                                  summarize_weights)
from loss_comparison_data import e00
from spikformer.model import LearnableLeakyEventEncoder


INIT = dict(window_ms=60, T=16, tau_ms=-(60/16)/math.log(.3), event_weight=.8, v_th=1.)
ARMS = {letter:(kind,loss) for kind,letters in (("fixed","ABC"),("learnable","DEF"))
        for letter,loss in zip(letters,"BSR",strict=True)}
LOSSES = {"B":"bce","S":"spike","R":"retention"}


class FixedLeaky(torch.nn.Module):
    def forward(self, counts):
        # Phase 1 E00 is time-first. Preserve the detector's [B,T,C,H,W] layout.
        spikes = e00(counts.transpose(0, 1))
        return spikes.transpose(0, 1).to(counts.dtype).contiguous()


def encoder(kind):
    require(kind in ("fixed","learnable"), "Unknown encoder")
    return FixedLeaky() if kind=="fixed" else LearnableLeakyEventEncoder(**INIT)


@torch.no_grad()
def retention_priority(raw, spikes, targets):
    """Match E00's double-precision K/N before casting the priorities to logits dtype."""
    result = []
    for counts, active, t in zip(raw,spikes,targets,strict=True):
        values = []
        for y,x in box_regions(t):
            height,width = counts.shape[-2:]
            y = slice(max(0,y.start),max(0,min(y.stop,height)))
            x = slice(max(0,x.start),max(0,min(x.stop,width)))
            region = counts[...,y,x]
            kept = (region*active[...,y,x]).sum().double()
            values.append(torch.where(kept>0,1-kept/region.sum().double().clamp_min(1),-1.))
        result.append(torch.stack(values) if values else counts.new_empty(0))
    return result


class PairedDetector(ComparisonDetector):
    def __init__(self, kind):
        super().__init__()
        self.detector_initial = bench.weight_hash(self)
        self.event_encoder = encoder(kind)
        self.kind = kind
        self.calls = 0

    @contextmanager
    def weight_boxes(self, build_priorities):
        """Observe the encoder output from the detector's existing forward pass."""
        objective = PositiveBCE(None)

        def observe(_encoder, inputs, spikes):
            objective.priorities = build_priorities(inputs[0], spikes.detach())

        with self.head.use_objectness(objective), self.event_encoder.register_forward_hook(observe):
            yield objective

    def forward(self, counts, labels=None, retention_targets=None):
        self.calls += 1
        if retention_targets is None:
            return super().forward(counts, labels)
        require(labels is not None and self.training, "Retention is training-only")

        def build_priorities(raw, spikes):
            return [v.tolist() for v in retention_priority(raw, spikes, retention_targets)]

        with self.weight_boxes(build_priorities):
            return super().forward(counts, labels)


def make_model(seed,kind,device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return PairedDetector(kind).to(device)


def parameters(model):
    enc = model.event_encoder
    if model.kind=="fixed":
        return dict(tau_ms=None, event_weight=.8, v_th=1., decay=.3)
    params = {k:float(getattr(enc,k).detach()) for k in ("tau_ms","event_weight","v_th")}
    require(all(math.isfinite(v) and v>0 for v in params.values()), "Nonfinite encoder")
    params["decay"] = float(torch.exp(-enc.delta_t_ms/enc.tau_ms.detach()))
    return params


def measures(active, changed, total, values):
    groups = {}
    for label,name in enumerate(("Crack","Spalling")):
        r = [v for c,v in values if c==label and v is not None]
        groups[name] = dict(histogram=np.histogram(r,10,(0,1))[0].tolist(),
                            empty=sum(c==label and v is None for c,v in values),
                            lost=r.count(0.), mean=float(np.mean(r)) if r else None)
    return dict(active=active, elements=total, bit_changes=changed, bit_delta=changed/total,
                input_firing=active/total, retention=groups)


def validation(model,val):
    """Monitor the actual validation forward, using a separate E00 reference for bit diagnostics."""
    counts = torch.zeros(2,dtype=torch.long,device="cuda")
    fixed = FixedLeaky()
    start = total = 0
    values = []
    def capture(_module,inputs,spikes):
        nonlocal start,total
        raw = inputs[0]
        truth = [t for _,_,t in val.items[start:start+len(raw)]]
        start += len(raw)
        total += spikes.numel()
        counts[0].add_(torch.count_nonzero(spikes))
        if model.kind!="fixed":
            counts[1].add_(torch.count_nonzero(spikes!=fixed(raw)))
        for p,t in zip(retention_priority(raw,spikes,truth),truth,strict=True):
            for u,s,c in zip(p.tolist(),t["signals"],t["labels"].tolist(),strict=True):
                values.append((c,None if not s["N"] else 0. if u<0 else 1.-u))
    hook = model.event_encoder.register_forward_hook(capture)
    calls = model.calls
    try:
        metrics,rate = bench.evaluate(model,val,"cuda")
    finally:
        hook.remove()
    require(start==len(val) and model.calls-calls==math.ceil(len(val)/bench.BATCH),
            "Encoder skipped or repeated in validation")
    return metrics,rate,measures(*counts.tolist(),total,values)


def train_epoch(model,opt,data,seed,epoch,arm,target):
    active = epoch>2
    require(not active or (target is not None and 0<target<=.8), "Invalid frozen spike threshold")
    perm = torch.randperm(len(data),generator=torch.Generator().manual_seed(seed+epoch-1)).tolist()
    batches = [perm[j:j+bench.BATCH] for j in range(0,len(perm),bench.BATCH)]
    use_box = active and arm=="R"
    weights = []
    stats = torch.zeros(7,device="cuda",dtype=torch.float64)
    grads = {k:torch.zeros((),device="cuda",dtype=torch.float64)
             for k,_ in model.event_encoder.named_parameters()}
    size = quiet_size = 0
    calls = model.calls
    model.train()
    with activity(model) as (totals,silent):
        for indices in batches:
            require(len(indices)==bench.BATCH,"Incomplete training batch")
            raw,truth,labels = bench.batch_at(data,indices)
            opt.zero_grad(set_to_none=True)
            totals.clear()
            silent.clear()
            try:
                _,parts = model(raw.cuda(),labels.cuda(),truth if use_box else None)
                n,m = accumulate(totals)
                rate = (n/m).float()
                term = spike_penalty(rate,target) if active and arm=="S" else rate.new_zeros(())
                loss = parts["loss"]+term
                require(bool(torch.isfinite(loss)), "Nonfinite loss")
                loss.backward()
                norm = model.backbone.sps1.conv.weight.grad.norm()
                for key,param in model.event_encoder.named_parameters():
                    require(param.grad is not None,f"Missing encoder gradient {key}")
                    grads[key].add_(param.grad.detach().abs())
                require(bool(torch.isfinite(torch.stack([norm,*grads.values()])).all()),
                        "Nonfinite encoder or detector gradient")
                opt.step()
                quiet,k = accumulate(silent)
                size += m
                quiet_size += k
                stats += torch.stack((parts["loss"],term,n,(term>0).float(),norm,quiet,
                                      parts["conf_loss"])).detach()
                if use_box:
                    positive,eligible = model.head.weight_stats
                    weights.append(dict(weights=positive.tolist(),eligible=eligible))
            finally:
                functional.reset_net(model)
    length = len(batches)
    require(model.calls-calls==length,"Encoder skipped or repeated during training")
    det,pen,n,over,grad,quiet,obj = stats.tolist()
    return dict(batches=batches,train_spikes=int(n),train_elements=size,train_firing=n/size,
                silent_unit_fraction=quiet/quiet_size,detection=det/length,objectness=obj/length,
                penalty=pen/length,penalized_fraction=over/length,first_layer_grad_norm=grad/length,
                encoder=parameters(model),encoder_grad={k:float(v)/length for k,v in grads.items()},
                detector_initial=model.detector_initial,weight_stats=summarize_weights(weights),
                anchor_batches=weights)
