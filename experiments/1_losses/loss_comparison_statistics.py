"""Recording-paired COCO bootstrap for the W60 loss study.

COCO matches detections independently per image. A duplicate recording therefore
copies each image's GT, detections and matching to a new image ID. We expand only
the ranks of its true positives in the pooled, stable score ordering. The counts
of false positives preceding each TP include every copy of each recording.
"""
import contextlib
import io
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from convergence_metrics import CLASS_NAMES, coco_payload


def make_draws(targets, records, n=5000, seed=84017):
    keys = sorted({t["record"] for t in targets})
    if records and set(keys) != set(records):
        raise ValueError("Missing recording in evaluation")
    classes = []
    for name in keys:
        if records:
            classes.append(records[name]["dominant_class"])
        else:
            labels = [c for t in targets if t["record"] == name for c in t["labels"]]
            classes.append(int(np.bincount(labels,minlength=2).argmax()))
    rng = np.random.default_rng(seed)
    columns = []
    for c in range(2):
        ids = np.flatnonzero(np.array(classes) == c)
        if len(ids):
            columns.append(rng.choice(ids, (n,len(ids)), replace=True))
    # Canonical new image order: recording, copy, original image, detection.
    indices = np.sort(np.column_stack(columns),axis=1)
    return dict(seed=seed, records=keys, strata=classes, indices=indices.tolist())


def multiplicities(draws):
    ix = np.array(draws["indices"],dtype=np.int32)
    n = len(draws["records"])
    if ix.ndim != 2 or ix.shape[1] != n or ix.min()<0 or ix.max()>=n:
        raise ValueError("Invalid bootstrap indices")
    weights = np.zeros((len(ix),n), dtype=np.int32)
    np.add.at(weights,(np.arange(len(ix))[:,None],ix),1)
    if (weights @ np.array(draws["strata"]) != sum(draws["strata"])).any():
        raise ValueError("Unstratified draw")
    return weights


def payload(targets, predictions, draw=None, records=None):
    if draw is None:
        order = range(len(targets))
    else:
        order = [i for r in draw for i,t in enumerate(targets) if t["record"] == records[r]]
    def arrays(row, keys):
        return {key:np.asarray(row[key]) for key in keys}
    return coco_payload([arrays(targets[i],("boxes","labels")) for i in order],
                        [arrays(predictions[i],("boxes","labels","scores")) for i in order])


def match_coco(gt_data, detections):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_data
        gt.createIndex()
        if detections:
            dt = gt.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {**gt_data,"annotations":[]}
            dt.createIndex()
        ev = COCOeval(gt,dt,"bbox")
        ev.evaluate()
        ev.accumulate()
    return ev


def rank_ap(scores, rec, true_positive, weights, gt_counts):
    """Reproduce COCO's interpolated 101-point AP for each draw and one IoU."""
    which = np.flatnonzero(true_positive)
    n = len(weights)
    if not len(which):
        return np.zeros(n)
    # Stable sort within a recording so the offset within a score tie is known.
    group = rec[which]
    thresholds = -scores[which]
    before = np.empty((weights.shape[1],len(which)),np.int32)
    offset = np.zeros(len(which),np.int32)
    tie_size = offset.copy()
    for r in range(weights.shape[1]):
        ids = np.flatnonzero(rec==r)
        ids = ids[np.argsort(-scores[ids],kind="stable")]
        keys = -scores[ids]
        left = np.searchsorted(keys,thresholds,"left")
        right = np.searchsorted(keys,thresholds,"right")
        before[r] = np.where(r < group,right,left)
        take = group==r
        if take.any():
            ranks = np.empty(len(scores),np.int32)
            ranks[ids] = np.arange(1,len(ids)+1)
            offset[take] = ranks[which[take]] - left[take]
            tie_size[take] = right[take] - left[take]
    base = weights @ before + offset
    counts = weights[:,group]
    max_gt = int(gt_counts.max())
    if max_gt == 0:
        return np.zeros(n)
    missing = np.iinfo(np.int32).max
    ranks = np.full((n,max_gt),missing,np.int32)
    for start in range(0,n,256):
        sl = slice(start,start+256)
        copies = np.arange(counts[sl].max(),dtype=np.int32)
        if not len(copies):
            continue
        pos = base[sl,:,None] + tie_size[None,:,None]*copies
        pos[copies >= counts[sl,:,None]] = missing
        pos = pos.reshape(len(pos),-1)
        pos.sort(axis=1)
        cols = min(pos.shape[1],max_gt)
        ranks[sl,:cols] = pos[:,:cols]
    tp = np.arange(1,max_gt+1,dtype=float)
    precision = np.divide(tp,ranks+np.spacing(1),where=ranks!=missing,
                          out=np.zeros_like(ranks,dtype=float))
    precision = np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
    recall = np.linspace(0.,1.,101)
    lookup = np.zeros((max_gt+1,101),np.int32)
    for count in np.unique(gt_counts[gt_counts>0]):
        lookup[count] = np.searchsorted(tp[:count]/count,recall,side="left")
    return np.take_along_axis(precision,lookup[gt_counts],axis=1).mean(axis=1)


def score(targets, predictions, draws, weights):
    ev = match_coco(*payload(targets,predictions))
    precision = ev.eval["precision"][:,:,:,0,-1]
    def mean(x):
        valid = x[x>=0]
        return float(valid.mean()) if len(valid) else None
    metrics = dict(ap50_95=mean(precision),ap50=mean(precision[0]),ap75=mean(precision[5]),
                   ap50_by_class={},recall50_by_class={},coco_max_dets=list(ev.params.maxDets))
    record_indices = {name:i for i,name in enumerate(draws["records"])}
    rid = np.array([record_indices[t["record"]] for t in targets])
    spike = np.zeros((len(record_indices),2),dtype=np.int64)
    for r,p in zip(rid,predictions,strict=True):
        spike[r] += [p["spikes"],p["elements"]]
    if (spike[:,1]<=0).any() or (spike[:,0]<0).any() or (spike[:,0]>spike[:,1]).any():
        raise ValueError("Invalid activity counts")
    metrics["activity"] = dict(zip(draws["records"],spike.tolist()))
    metrics["firing"] = float(spike[:,0].sum()/spike[:,1].sum())
    rates = weights @ spike
    aps = np.zeros(len(weights))
    valid = np.ones(len(weights),dtype=bool)
    for c,name in enumerate(CLASS_NAMES):
        metrics["ap50_by_class"][name] = mean(precision[0,:,c])
        metrics["recall50_by_class"][name] = mean(ev.eval["recall"][0,c:c+1,0,-1])
        images = [row for row in ev.evalImgs if row is not None and row["category_id"]==c+1
                  and row["aRng"] == ev.params.areaRng[0]]
        n_gt = np.zeros(len(record_indices),dtype=np.int32)
        for row in images:
            n_gt[rid[row["image_id"]]] += int((~row["gtIgnore"].astype(bool)).sum())
        gt_counts = weights @ n_gt
        valid &= gt_counts>0
        if not images or not n_gt.sum():
            continue
        rec = np.repeat([rid[row["image_id"]] for row in images],[len(row["dtScores"]) for row in images])
        scores = np.concatenate([row["dtScores"] for row in images])
        tp = np.hstack([row["dtMatches"]>0 for row in images])
        keep = np.hstack([~row["dtIgnore"].astype(bool) for row in images])
        for t,mask in enumerate(keep):
            aps += rank_ap(scores[mask],rec[mask],tp[t,mask],weights,gt_counts)
    return metrics, np.column_stack((np.where(valid,aps/20,np.nan),rates[:,0]/rates[:,1]))


def margins(arms):
    b,s,r,d = [np.asarray(arms[a],float) for a in "BSRD"]
    return {"S_quality":s[...,0]-.95*b[...,0], "S_activity":.80*b[...,1]-s[...,1],
            "R_B":r[...,0]-b[...,0], "D_B":d[...,0]-b[...,0], "R_D":r[...,0]-d[...,0]}


def interval(values, min_valid=4750):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    ci = dict(valid=len(values),ci95=None,ci99=None,direction="uncertain")
    if len(values):
        ci["ci95"] = np.percentile(values,[2.5,97.5]).tolist()
        lo,hi = ci["ci99"] = np.percentile(values,[.5,99.5]).tolist()
        if len(values)>=min_valid:
            ci["direction"] = "positive" if lo>0 else "negative" if hi<0 else "uncertain"
    return ci


def decisions(points, samples, comparable, independent, min_valid=4750):
    point = margins(points)
    valid = np.logical_and.reduce([np.isfinite(np.asarray(samples[k])).all(axis=1) for k in "BSRD"])
    result = {}
    for key,values in margins(samples).items():
        ref = "D" if key=="R_D" else "B"
        col = int(key=="S_activity")
        usable = valid & (samples[ref][:,col]>0)
        ci = interval(values[usable],min_valid)
        ci.update(value=float(point[key]), reason=None)
        if not np.isfinite(point[key]) or points[ref][col]<=0:
            ci.update(direction="uncertain",reason="invalid baseline or missing class",point_met=None)
        elif key=="R_D" and not comparable:
            ci.update(direction="uncertain",reason="unequal intervention strength",point_met=None)
        else:
            ci["point_met"] = bool(point[key]>=0 if key.startswith("S_") else point[key]>0)
            if ci["valid"]<min_valid:
                ci["reason"]="insufficient valid draws"
        result[key] = ci
    statuses = {}
    for arm,keys in {"S":["S_quality","S_activity"],"R":["R_B"],"D":["D_B"],"R_D":["R_D"]}.items():
        directions = [result[k]["direction"] for k in keys]
        met = [result[k]["point_met"] for k in keys]
        status = ("failed" if "negative" in directions else
                  "passed" if all(d=="positive" for d in directions) else "uncertain")
        statuses[arm] = dict(point_met=None if None in met else all(met),
                             confirmation=status if independent else "BLOCKED", direction=status)
    return dict(margins=result,objectives=statuses)
