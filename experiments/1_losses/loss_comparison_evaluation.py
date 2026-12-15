"""Lock validation selections, measure paired latency and preserve one inference per checkpoint."""
import gzip
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from torchvision.ops import box_iou

import evcivil_loss_comparison as run
from convergence_data import digest, file_digest
from convergence_metrics import CLASS_NAMES, IMAGE_SIZE, clip_boxes, xywh_to_xyxy, decode_benchmark
from loss_comparison_core import bench, make_model, state_hash
from loss_comparison_data import cached, load_field, read


def locked(path, value):
    if path.exists():
        if read(path)!=value:
            raise ValueError(f"Locked file differs: {path}")
    else:
        bench.write_json(path,value)


def model_hash(weights):
    h = hashlib.sha256()
    for name, tensor in weights.items():
        h.update(name.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def check_checkpoint(folder, protocol, seed, arm, rows):
    path = folder/str(seed)/arm
    bestfile = path/"best.pth"
    latest = torch.load(path/"latest.pth",weights_only=True,map_location="cpu")
    best = torch.load(bestfile,weights_only=True,map_location="cpu")
    first = rows[0]["initial"]
    signature = (protocol["id"],seed,arm,first)
    chosen = max(rows,key=lambda r:r["coco"]["ap50_95"])
    if (latest["signature"]!=signature or best["signature"]!=signature
            or any(r["initial"]!=first for r in rows) or latest["history"]!=rows
            or latest["step"]!=rows[-1]["step"] or latest["target"]!=rows[-1]["target"]
            or latest["warm_counts"]!=[sum(r[k] for r in rows[:2]) for k in ("train_spikes","train_elements")]
            or model_hash(latest["model"])!=rows[-1]["weights"]
            or any(state_hash(latest[k])!=rows[-1][k] for k in ("optimizer","rng"))
            or best["epoch"]!=chosen["epoch"] or best["ap"]!=chosen["coco"]["ap50_95"]
            or model_hash(best["model"])!=chosen["weights"] or state_hash(best)!=state_hash(latest["best"])):
        raise ValueError(f"Checkpoint or validation selection mismatch {path}")
    return dict(seed=seed,arm=arm,path=bestfile.relative_to(folder).as_posix(),epoch=best["epoch"],
                warmup=best["epoch"]<=2,ap=best["ap"],sha256=file_digest(bestfile),
                weights=chosen["weights"],history_sha256=file_digest(path/"history.json"),
                latest_sha256=file_digest(path/"latest.pth"))


def selection(folder,protocol):
    runs = run.histories(folder,protocol)
    decision = run.decide(runs)
    if not protocol["config"]["smoke"] and read(folder/"combination.json")!=decision:
        raise ValueError("Combination decision disagrees with final validation")
    if decision["extra"]:
        runs = run.histories(folder,protocol,decision["extra"])
    chosen = [check_checkpoint(folder,protocol,s,a,rows)
              for s,group in runs.items() for a,rows in group.items()]
    environments = {digest(r["runtime"]):r["runtime"] for group in runs.values() for rows in group.values() for r in rows}
    evaluator = {name:file_digest(Path(__file__).with_name(name+".py")) for name in
                 ("loss_comparison_evaluation","loss_comparison_statistics","convergence_metrics")}
    field = run.field_status(folder,protocol["config"]["smoke"])
    if digest(field)!=protocol["field_hash"] or field["level"]!=protocol["evidence"]:
        raise ValueError("Evaluation cohort changed")
    return dict(protocol=protocol["id"],field_hash=protocol["field_hash"],evidence=field["level"],
                decision=decision,runs=chosen,evaluator=evaluator,environments=environments),runs


def check_seal(folder,seal):
    if read(folder/"selection.json")!=seal:
        raise ValueError("Missing or invalid selection lock")
    for entry in seal["runs"]:
        if file_digest(folder/entry["path"])!=entry["sha256"]:
            raise ValueError(f'Checkpoint changed: {entry["path"]}')


def load_selected(folder,entry):
    file = folder/entry["path"]
    if file_digest(file)!=entry["sha256"]:
        raise ValueError(f"Changed checkpoint {file}")
    model = make_model(entry["seed"])
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["model"])
    if bench.weight_hash(model)!=entry["weights"]:
        raise ValueError("Model changed at load")
    return model.eval()


def truth_rows(dataset):
    return [dict(id=t["id"],record=t["record"],lighting=t["lighting"],signals=t["signals"],
                 boxes=t["boxes"].tolist(),labels=t["labels"].tolist()) for _,t in dataset.items]


def hits(boxes, pairs, truth):
    if not len(boxes):
        return [False]*len(truth["labels"])
    gt = torch.as_tensor(truth["boxes"],dtype=boxes.dtype,device=boxes.device).reshape(-1,4)
    ids = torch.as_tensor(truth["labels"],dtype=torch.long,device=boxes.device)
    return ((box_iou(gt,boxes)>=.5) & pairs[:,ids].T).any(1).tolist()


def prediction(output, pred, truth, count, elements):
    if not torch.isfinite(output).all() or not ((output[:,4:]>=0)&(output[:,4:]<=1)).all():
        raise ValueError("Expected finite decoded coordinates and probabilities")
    boxes = clip_boxes(xywh_to_xyxy(output[:,:4]), IMAGE_SIZE)
    scores = output[:,4:5]*output[:,5:]
    valid = (boxes[:,2:]>boxes[:,:2]).all(1)[:,None]
    before = hits(boxes, (scores>0)&valid, truth)
    top = hits(boxes, (scores==scores.max(1,keepdim=True).values)&(scores>0)&valid,truth)
    after = hits(pred["boxes"],torch.nn.functional.one_hot(pred["labels"],len(CLASS_NAMES)).bool(),truth)
    return dict(id=truth["id"],boxes=pred["boxes"].tolist(),labels=pred["labels"].tolist(),
                scores=pred["scores"].tolist(),spikes=int(count),elements=elements,
                before=before,before_top_class=top,after=after)


def infer(model,dataset):
    observations, totals = [], []
    def capture(_module,_inputs,out):
        if out.shape[:2]!=(16,len(images)):
            raise ValueError("Unexpected backbone time/batch dimensions")
        totals.append((torch.count_nonzero(out.flatten(2),dim=(0,2)), out.numel()//len(images)))
    hooks = [m.register_forward_hook(capture) for m in model.backbone.modules() if isinstance(m,MultiStepLIFNode)]
    try:
        with bench.validation_mode(model):
            for start in range(0,len(dataset),bench.BATCH):
                totals.clear()
                images,truth,_ = bench.batch_at(dataset,range(start,min(start+bench.BATCH,len(dataset))))
                outputs,_ = model(images.cuda())
                counts = torch.stack([x for x,_ in totals]).sum(0).tolist()
                size = sum(n for _,n in totals)
                predictions = decode_benchmark(outputs)
                for out,p,t,count in zip(outputs,predictions,truth,counts,strict=True):
                    observations.append(prediction(out,p,t,count,size))
                functional.reset_net(model)
    finally:
        for hook in hooks:
            hook.remove()
    return observations


def diagnostics(targets,predictions,medians):
    groups = defaultdict(lambda:dict(gt=0,before=0,before_top_class=0,after=0))
    for t,p in zip(targets,predictions,strict=True):
        if t["id"]!=p["id"]:
            raise ValueError("Window order changed")
        for label,box,s,b,top,a in zip(t["labels"],t["boxes"],t["signals"],p["before"],
                                       p["before_top_class"],p["after"],strict=True):
            name = CLASS_NAMES[label]
            area = (box[2]-box[0])*(box[3]-box[1])
            size = "small" if area<32**2 else "medium" if area<96**2 else "large"
            level = ("empty" if not s["N"] else "lost" if not s["K"] else
                     "unavailable" if medians[name] is None else
                     "low" if s["retention"]<=medians[name] else "high")
            for key in (name,name+"/size/"+size,name+"/light/"+t["lighting"],name+"/retention/"+level):
                row = groups[key]
                row["gt"] += 1
                row["before"] += int(b)
                row["before_top_class"] += int(top)
                row["after"] += int(a)
    return dict(groups)


def save_predictions(path,seal,entry,truth_id,predictions):
    body = dict(selection=digest(seal),checkpoint=entry["sha256"],truth=truth_id,
                predictions=predictions,sha256=digest(predictions),runtime=run.runtime())
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=3) as f:
        json.dump(body,f,separators=(",",":"),allow_nan=False)
    tmp.replace(path)


def load_predictions(path,seal,entry,truth):
    with gzip.open(path,"rt",encoding="utf8") as f:
        data = json.load(f)
    p = data["predictions"]
    if (data["selection"]!=digest(seal) or data["checkpoint"]!=entry["sha256"]
            or data["truth"]!=digest(truth) or data["sha256"]!=digest(p)
            or [x["id"] for x in p]!=[t["id"] for t in truth["targets"]]):
        raise ValueError(f"Incompatible predictions at {path}")
    return p,data["runtime"]


def evidence_path(folder,entry):
    return folder/str(entry["seed"])/entry["arm"]/"predictions.json.gz"


def latency_plan(val,seed,arms):
    rng = np.random.default_rng(seed)
    choices = rng.choice(len(val),52,replace=len(val)<52)
    for i,index in enumerate(choices):
        k = i%len(arms)
        yield i,index,arms[k:]+arms[:k]


@torch.inference_mode()
def measure_latency(folder,seal,val):
    samples = []
    for seed in sorted({r["seed"] for r in seal["runs"]}):
        entries = [r for r in seal["runs"] if r["seed"]==seed]
        for group in ([e for e in entries if len(e["arm"])==1],[e for e in entries if len(e["arm"])>1]):
            if not group:
                continue
            models = {e["arm"]:load_selected(folder,e) for e in group}
            for i,index,order in latency_plan(val,seed,list(models)):
                x = val[index][0][None].cuda()
                for arm in order:
                    model = models[arm]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    model(x)
                    torch.cuda.synchronize()
                    ms = 1000*(time.perf_counter()-t0)
                    functional.reset_net(model)
                    if i>=4:
                        samples.append(dict(seed=seed,arm=arm,id=val.ids[index],ms=ms))
            del models,model
        print("Timed selected checkpoints",seed,flush=True)
    return dict(selection=digest(seal),runtime=run.runtime(),samples=samples)


def latency_summary(data,seal,val):
    expected = []
    for seed in sorted({r["seed"] for r in seal["runs"]}):
        arms = [e["arm"] for e in seal["runs"] if e["seed"]==seed]
        for group in ([a for a in arms if len(a)==1],[a for a in arms if len(a)>1]):
            if group:
                expected.extend((seed,a,val.ids[j]) for i,j,order in latency_plan(val,seed,group)
                                if i>=4 for a in order)
    actual = [(x["seed"],x["arm"],x["id"]) for x in data["samples"]]
    if data["selection"]!=digest(seal) or actual!=expected or any(
            x["ms"]<=0 or not np.isfinite(x["ms"]) for x in data["samples"]):
        raise ValueError("Unpaired timing observations")
    result = {}
    for arm in sorted({x[1] for x in actual}):
        times = [x["ms"] for x in data["samples"] if x["arm"]==arm]
        result[arm] = dict(n=len(times),p50=float(np.median(times)),p95=float(np.percentile(times,95)))
    return result


def evidence_index(folder,seal):
    paths = [folder/name for name in ("targets.json","latency.json","selection.json")]
    paths += [evidence_path(folder,e) for e in seal["runs"]]
    return {p.relative_to(folder).as_posix():file_digest(p) for p in paths}


def evaluate(data,folder,protocol):
    if run.verify_protocol(folder,protocol["config"]["smoke"])!=protocol:
        raise ValueError("Protocol mismatch")
    seal,_ = selection(folder,protocol)
    if not (folder/"selection.json").exists() and ((folder/"targets.json").exists()
                                                 or list(folder.glob("*/*/predictions.json.gz"))):
        raise ValueError("Missing selection lock for previous inference")
    locked(folder/"selection.json",seal)
    check_seal(folder,seal)
    print("Validation choices sealed",digest(seal),seal["evidence"],flush=True)
    val = cached(folder,protocol["cache"],"val")
    if not (folder/"latency.json").exists():
        locked(folder/"latency.json",measure_latency(folder,seal,val))
    latency_summary(read(folder/"latency.json"),seal,val)
    check_seal(folder,seal)
    if seal["evidence"]=="validation_only":
        dataset = val
    else:
        dataset = load_field(data,read(folder/"field_manifest.json"))
    truth = dict(selection=digest(seal),stats=dataset.stats,targets=truth_rows(dataset))
    locked(folder/"targets.json",truth)
    for entry in seal["runs"]:
        path = evidence_path(folder,entry)
        if not path.exists():
            if (folder/"evidence.json").exists():
                raise ValueError(f"Missing sealed prediction {path}")
            observations = infer(load_selected(folder,entry),dataset)
            save_predictions(path,seal,entry,digest(truth),observations)
        load_predictions(path,seal,entry,truth)
        print("Verified",path,flush=True)
    locked(folder/"evidence.json",evidence_index(folder,seal))


def report(folder,protocol):
    from loss_comparison_report import generate
    seal,runs = selection(folder,protocol)
    check_seal(folder,seal)
    if evidence_index(folder,seal)!=read(folder/"evidence.json"):
        raise ValueError("Evaluation evidence changed")
    generate(folder,protocol,seal,runs)
