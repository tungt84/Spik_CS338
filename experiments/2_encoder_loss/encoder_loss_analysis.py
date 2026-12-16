"""Predeclared validation-only decision and paired estimands on the 0–1 scale."""
import math
from statistics import mean

import evcivil_loss_comparison as original
from encoder_loss_data import require
from encoder_loss_model import ARMS
from loss_comparison_core import comparable, summarize_weights

CONTRASTS = {"D-A":"DA","E-B":"EB","F-C":"FC","B-A":"BA","C-A":"CA","E-D":"ED","F-D":"FD",
             "(E-D)-(B-A)":"EDBA","(F-D)-(C-A)":"FDCA"}


def effect(group,letters):
    a,b,*extra = letters
    delta = group[a]-group[b]
    if extra:
        x,y = extra
        delta = delta-(group[x]-group[y])
    return delta


def baseline(group,letters):
    return group[letters[1]] if len(letters)==2 else group[letters[2]]-group[letters[3]]


def validate_pairs(runs):
    require(set(runs)==set(original.ORDERS),"Incomplete seeds")
    for seed,group in runs.items():
        require(set(group)==set(ARMS),f"Incomplete arms for {seed}")
        for code,history in group.items():
            require([row["epoch"] for row in history]==list(range(1,9)),f"Incomplete {seed}/{code}")


def choose(runs):
    validate_pairs(runs)
    scores = {}
    for code in "AD":
        per_seed = {str(s):dict(ap=g[code][-1]["coco"]["ap50_95"],firing=g[code][-1]["firing_rate"])
                    for s,g in runs.items()}
        require(all(math.isfinite(v) and 0<v<=1 for pair in per_seed.values() for v in pair.values()),
                "Invalid BCE validation reference")
        scores[code] = dict(ap=mean(p["ap"] for p in per_seed.values()),
                            firing=mean(p["firing"] for p in per_seed.values()),seeds=per_seed)
    a,d = scores["A"],scores["D"]
    if a["ap"]!=d["ap"]:
        best,why = ("A" if a["ap"]>d["ap"] else "D"),"higher validation mAP50-95"
    elif a["firing"]!=d["firing"]:
        best,why = ("A" if a["firing"]<d["firing"] else "D"),"lower validation firing"
    else:
        best,why = "A","exact tie, prefer Fixed"
    return dict(encoder=ARMS[best][0],code=best,reason=why,validation=scores,epoch=8,
                seeds=list(original.ORDERS),loss="bce",level="operational pilot")


def intensity(runs):
    result = {}
    for seed,g in runs.items():
        values = {c:summarize_weights([b for r in g[c][2:] for b in r["anchor_batches"]]) for c in "CF"}
        values["comparable"] = comparable(values["C"]["delta"],values["F"]["delta"])
        result[str(seed)] = values
    return result
