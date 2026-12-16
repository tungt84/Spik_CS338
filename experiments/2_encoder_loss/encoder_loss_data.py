"""Lossless W60 count cache and frozen E00 references shared by all six arms."""
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

import evcivil_loss_comparison as phase1
import loss_comparison_data as fixed
from convergence_data import digest, file_digest, find_domains
from evcivil_dataset import EVCivilDetectionDataset
from leaky_windows import CountWindows, count_views, load_views
from loss_comparison_data import bench, read

REFERENCE = bench.ROOT / "pilot_runs/loss-comparison-w60/e00-paired-01"
REFERENCE_ID = "94780dfd35e1ac4f68ccd594cfcf7c5767731405d5da00079f9d6758ad0d66bf"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_raw(items, rows, records):
    require(len(items)==len(rows), "Missing count windows")
    for (indices,values,t),(rec,ts,gt) in zip(items,rows,strict=True):
        require(t["id"]==f'{records[rec]["label"]}:{ts}', "Window order or timestamp changed")
        require(digest([t["boxes"].tolist(),t["labels"].tolist()])==gt, "GT changed")
        require(len(indices)==len(values) and bool((indices[1:]>indices[:-1]).all())
                and bool((values>0).all()) and torch.equal(values,values.round()),
                "Invalid event multiplicities")


def build_cache(data, folder, smoke):
    """Hash original event/label files, then reconstruct the original E00 cache."""
    manifest = read(bench.MANIFEST)
    splits,files = {},{}
    for name,ds in zip(("train","val"),load_views(data,smoke)["fixed"],strict=True):
        rows = manifest["splits"][name][:len(ds)]
        verify_raw(ds.items,rows,manifest["records"])
        e00_items = []
        for i,(rec,_,_) in enumerate(rows):
            raw,t = ds[i]
            indices,target = fixed.encoded(raw,t,rec,fixed.lighting(t["id"].rsplit(":",1)[0]))
            e00_items.append((indices,target))
            idx,values,_ = ds.items[i]
            ds.items[i] = idx,values,target
        if name=="train":
            fit = fixed.fit_train([t for _,t in e00_items])
            for _,target in e00_items:
                fixed.attach(target,fit)
            bench.write_json(folder/"train_fit.json",fit)
        splits[name] = dict(**fixed.describe(e00_items),counts=ds.stats["sha256"])
        path = folder/(name+".pt")
        phase1.save_state(path,ds.items)
        files[path.name] = file_digest(path)
        print("Count cache", name, splits[name], flush=True)
    info = dict(splits=splits,train_fit=digest(fit),manifest=digest(manifest),
                smoke=smoke,data_source=fixed.source_id())
    bench.write_json(folder/"cache.json",dict(reference=info,files=files))
    return info


def cached(folder,smoke):
    meta = read(folder/"cache.json")
    info = meta["reference"]
    manifest = read(bench.MANIFEST)
    require(info["smoke"]==smoke and info["manifest"]==digest(manifest)
            and info["data_source"]==fixed.source_id(), "Manifest, mode or data source mismatch")
    require(info["train_fit"]==digest(read(folder/"train_fit.json")), "Train statistics changed")
    result = []
    for name,size in (("train",8 if smoke else 1024),("val",4 if smoke else 192)):
        path = folder/(name+".pt")
        require(meta["files"][path.name]==file_digest(path), f"Damaged {name} cache")
        items = torch.load(path,weights_only=True,map_location="cpu")
        verify_raw(items,manifest["splits"][name][:size],manifest["records"])
        ds = CountWindows(items,"fixed",name,smoke)
        require(len(ds)==size and ds.stats["sha256"]==info["splits"][name]["counts"],
                f"Count hash mismatch for {name}")
        result.append(ds)
    return result


def historical_field(old, smoke):
    if smoke:
        return dict(level="validation_only",reason="smoke")
    try:
        audit = phase1.field_status(old,False)
        require(audit["level"]=="field_reused" and len(audit["records"])==32
                and len(audit["rows"])==256, "Historical Field unavailable")
        require(digest(audit)=="6e79060ae2aebc89ca58b4da4ecefcaedd55ec0b6da32d52bd06ebaf4eaed6c4",
                "Historical Field selection changed")
        manifest = read(bench.MANIFEST)
        ids = {r[0] for split in ("train","val") for r in manifest["splits"][split]}
        for key in ("label_sha256","event_sha256"):
            used = {manifest["records"][name][key] for name in ids}
            require(not ids.intersection(audit["records"])
                    and not any(row[key] in used for row in audit["records"].values()),
                    "Historical Field overlaps W60 training cohort")
        return audit
    except (ValueError,KeyError,OSError) as exc:
        return dict(level="validation_only",reason=str(exc))


def field_counts(data,audit):
    """Read the preselected historical recordings only after validation choices are sealed."""
    require(audit["level"]=="field_reused", "Only the historical cohort can be opened")
    root = find_domains(data)["Field_dataset"]
    loader = EVCivilDetectionDataset.__new__(EVCivilDetectionDataset)
    loader.input_h = loader.input_w = 256
    groups = defaultdict(list)
    items = [None]*len(audit["rows"])
    for i,(rec,ts,_) in enumerate(audit["rows"]):
        groups[rec].append((i,ts))
    for rec,samples in groups.items():
        info = audit["records"][rec]
        rel = Path(info["label"])
        require(rel.parts[0]=="Field_dataset" and ".." not in rel.parts, "Invalid Field path")
        labels = root.joinpath(*rel.parts[1:])
        event = labels.with_name(labels.name.removesuffix("_label.npy")+"_events.h5")
        require(file_digest(event)==info["event_sha256"] and file_digest(labels)==info["label_sha256"],
                f"Historical file changed {rec}")
        annotations = np.load(labels,allow_pickle=False)
        with h5py.File(event) as h:
            times,fields = h["event_timestamp"][:],h
            if np.any(times[1:]<times[:-1]):
                order = times.argsort(kind="stable")
                times = times[order]
                fields = {k:h[k][:][order] for k in ("polarity","x","y")}
            for i,ts in samples:
                boxes,classes = loader._labels_to_target(annotations[annotations[:,0]==ts])
                idx,values = count_views(fields,times,ts)["fixed"]
                counts = torch.zeros(16,2,256,256)
                counts.view(-1)[idx.long()] = values
                truth = dict(boxes=boxes,labels=classes,id=f"{rel.as_posix()}:{ts}")
                _,target = fixed.encoded(counts,truth,rec,info["lighting"])
                items[i] = idx,values,target
    verify_raw(items,audit["rows"],audit["records"])
    return CountWindows(items,"fixed","field",True)
