"""Phase 3 common input contract and pre-registered validation decisions."""
from pathlib import Path
import math
from statistics import mean

from convergence_data import digest, file_digest
from convergence_metrics import CLASS_NAMES
from encoder_loss_data import read, require
from loss_comparison_core import comparable

SEEDS = (11027, 24029, 37031)
ARMS = ("BCE", "S", "EQ", "SP", "PAD", "R", "DEN", "H")
IMPORTS = {"BCE":"B", "S":"S", "R":"R"}
REGIONAL = ("EQ","SP","PAD","SPH")
ALPHA = {"DEN":0., "R":1., "H":.5, "SPH":.5}
LOCK_SHA = "06b5479f4661c3b576d53c0b99479d198b623895f04d7ca509c0641d7bacdd7c"


def validate_choice(seal):
    d = seal["decision"]
    require(d["encoder"]==seal["encoder"]=="learnable" and d["code"]=="D"
            and d["epoch"]==8 and d["loss"]=="bce","Wrong Phase 2 encoder or criterion")
    require(d["seeds"]==list(SEEDS),"Unexpected Phase 2 seeds")
    scores = d["validation"]
    for arm in "AD":
        group = scores[arm]
        require(set(group["seeds"])==set(map(str,SEEDS)),"Missing BCE seed")
        for key in ("ap","firing"):
            values = [v[key] for v in group["seeds"].values()]
            require(all(0<x<=1 for x in values) and mean(values)==group[key],"Invalid validation mean")
    require((scores["D"]["ap"],-scores["D"]["firing"])>
            (scores["A"]["ap"],-scores["A"]["firing"]),"BCE choice mismatch")
    return d


def choice(folder):
    path = folder/"encoder_selection.json"
    require(path.is_file() and file_digest(path)==LOCK_SHA, f"Restore the locked Phase 2 file {path}")
    seal = read(path)
    validate_choice(seal)
    return seal


def plan(imported,smoke=False):
    require(set(imported)<=set(IMPORTS) and len(set(imported))==len(imported),"Invalid imports")
    require(not smoke or not imported,"Smoke must exercise every arm")
    fresh = [a for a in ARMS if a not in imported]
    if smoke:
        fresh.append("SPH")
    seeds = SEEDS[:1] if smoke else SEEDS
    return dict(imported=list(imported),orders={str(s):fresh[i:]+fresh[:i] for i,s in enumerate(seeds)},
                new=len(fresh)*len(seeds),total=(len(ARMS)+int(smoke))*len(seeds))


def membership(targets,medians):
    """Fixed GT identity and E00 group, independent of the current encoder output."""
    rows = []
    for t in targets:
        for i,(label,v) in enumerate(zip(t["labels"],t["signals"],strict=True)):
            name = CLASS_NAMES[int(label)]
            cut = medians[name]
            require(cut is not None and 0<=cut<=1,"Missing train median "+name)
            group = ("empty" if v["N"]==0 else "lost" if v["K"]==0 else
                     "low" if v["retention"]<=cut else "high")
            rows.append([t["id"],i,name,group])
    return rows


def low_coverage(targets,predictions,medians):
    rows = membership(targets,medians)
    require(all(t["id"]==p["id"] and len(p["after"])==len(t["labels"])
                for t,p in zip(targets,predictions,strict=True)),"Prediction/GT mismatch")
    hits = [bool(v) for p in predictions for v in p["after"]]
    counts = {}
    for label in CLASS_NAMES:
        group = [hit for hit,(_,_,name,key) in zip(hits,rows,strict=True) if name==label and key=="low"]
        counts[label] = dict(gt=len(group),hits=sum(group),rate=mean(group) if group else None)
    return dict(membership=digest(rows),counts=counts)


def screen(points):
    """Only the final-validation summaries of the eight independent arms are accepted."""
    require(set(points)==set(map(str,SEEDS)), "Incomplete validation seeds")
    for seed,g in points.items():
        require(set(g)==set(ARMS),f"Incomplete validation arms {seed}")
        for row in g.values():
            require(row["epoch"]==8 and row["split"]=="val" and row["paired"]
                    and row["active"],"Missing paired final validation or inactive intervention")
            require(all(0<=row[k]<=1 for k in ("ap","firing","delta")), "Invalid metric")
    rows = [r for group in points.values() for r in group.values()]
    require(len({r["weak"]["membership"] for r in rows})==1,"Weak cohort differs")
    for c in CLASS_NAMES:
        require(len({r["weak"]["counts"][c]["gt"] for r in rows})==1,"GT denominator changed")
        for r in rows:
            t = r["weak"]["counts"][c]
            require(0<=t["hits"]<=t["gt"] and t["rate"]==(t["hits"]/t["gt"] if t["gt"] else None),
                    "Inconsistent coverage")
    valid = all(r["weak"]["counts"][c]["gt"] for r in rows for c in CLASS_NAMES)
    means = {a:{k:mean(g[a][k] for g in points.values()) for k in ("ap","firing")} for a in ARMS}
    for a,v in means.items():
        v["coverage"] = {c:mean(g[a]["weak"]["counts"][c]["rate"] for g in points.values())
                         if valid else None for c in CLASS_NAMES}
    ref = means["BCE"]
    usable = valid and min(ref["ap"],ref["firing"])>0
    intensity = {s:all(comparable(g["H"]["delta"],g[k]["delta"]) for k in ("R","DEN"))
                 for s,g in points.items()}
    sp = means["SP"]
    tests = {"SP":dict(valid_reference=usable,quality=sp["ap"]>=.95*ref["ap"],
                       firing=sp["firing"]<=.8*ref["firing"],beats_global=sp["ap"]>means["S"]["ap"]),
             "H":dict(valid_reference=usable,intensity=all(intensity.values()),
                      beats_controls=means["H"]["ap"]>max(means[k]["ap"] for k in ("BCE","R","DEN")))}
    for a,control in (("SP","S"),("H","R")):
        for c in CLASS_NAMES:
            tests[a][c] = valid and means[a]["coverage"][c]>=means[control]["coverage"][c]
        tests[a]["improves_one"] = valid and any(means[a]["coverage"][c]>means[control]["coverage"][c]
                                                for c in CLASS_NAMES)
    failed = {a:[k for k,v in checks.items() if not v] for a,checks in tests.items()}
    passed = [a for a in ("SP","H") if not failed[a]]
    return dict(validation=means,criteria=tests,failed=failed,valid_intensity=intensity,
                candidates=passed,run_sph=len(passed)==2,sp_beats_eq=sp["ap"]>means["EQ"]["ap"],
                evaluable=usable,source=digest(points))
