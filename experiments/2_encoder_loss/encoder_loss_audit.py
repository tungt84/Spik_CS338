"""Read-only checks on the original E00 study and on the two initialization paths."""
from pathlib import Path
import shutil
from zipfile import ZipFile, BadZipFile
from pickle import UnpicklingError
import hashlib

import torch
from spikingjelly.clock_driven import functional

import evcivil_loss_comparison as original
import loss_comparison_evaluation as evaluation
from convergence_data import file_digest,digest
from encoder_loss_data import REFERENCE_ID, bench, read, require
from encoder_loss_model import FixedLeaky, encoder, make_model, validation
from loss_comparison_core import activity, accumulate, spike_penalty, state_hash
from loss_comparison_data import describe


def inventory(folder):
    return {p.relative_to(folder).as_posix():file_digest(p)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def budget(checks, smoke=False):
    use = not smoke and len(checks)==9 and all(row["ok"] for row in checks)
    return dict(reuse=use,imported=9 if use else 0,new=6 if smoke else 9 if use else 18)


# Full Phase 1 configuration, including the historical YOLOX source hashes.
REFERENCE_CONFIG_SHA = "31ead4981232ca0646addff49b5554d8726feea79956575b8a7b718ff9270285"


def identity(protocol,cache,environment,selection):
    require(protocol["id"]==REFERENCE_ID and selection["protocol"]==REFERENCE_ID,
            "Unexpected Phase 1 identity")
    require(digest(protocol["config"]) == REFERENCE_CONFIG_SHA, "Phase 1 settings or sources differ")
    require(protocol["cache"]==cache, "Phase 1 counts, labels, train fit or E00 differ")
    require(protocol["runtime"]==environment, "GPU or environment differs")
    for name,sha in selection["evaluator"].items():
        require(file_digest(Path(__file__).with_name(name+".py"))==sha, "Evaluator differs: "+name)


def archival_source(old,protocol):
    """Check archived text as well as the local sources when the Phase 1 archive is present."""
    archive = old.parent/(old.name+"-backup.zip")
    if not archive.is_file():
        return None
    with ZipFile(archive) as z:
        for name,sha in protocol["config"]["sources"].items():
            text = z.read("source/"+name).decode("utf8").replace("\r\n","\n")
            require(hashlib.sha256(text.encode()).hexdigest()==sha,"Archive source mismatch: "+name)
    return file_digest(archive)


def check_legacy(folder,protocol,selection,seed,arm,initial):
    require(arm in "BSR" and len(arm)==1,"Only original B/S/R can be imported")
    rows = read(folder/str(seed)/arm/"history.json")
    original.validate_rows(rows,protocol,seed,arm)
    require(all(row["runtime"]==protocol["runtime"] and row["initial"]==initial for row in rows),
            f"Runtime or initial detector mismatch {seed}/{arm}")
    entry = evaluation.check_checkpoint(folder,protocol,seed,arm,rows)
    require(entry==next(x for x in selection["runs"] if x["seed"]==seed and x["arm"]==arm),
            f"Sealed checkpoint mismatch {seed}/{arm}")
    return entry,rows


@torch.no_grad()
def parity(train,val,cache):
    """Compare both encoders on every input and verify against the CPU E00 fingerprint."""
    fixed = FixedLeaky().cuda()
    learned = encoder("learnable").cuda()
    examples = torch.zeros((1,16,2,1,4),device="cuda")
    examples[0,0,0,0,:] = torch.tensor([0.,1.,1.25,2.],device="cuda")
    examples[0,1,0,0,1] = 1.
    expected = fixed(examples)
    require(not expected[0,0,0,0,2] and expected[0,1,0,0,1] and
            torch.equal(expected,learned(examples)), "Boundary/empty window discrepancy")
    results = {}
    for name,ds in (("train",train),("val",val)):
        items = []
        for j in range(0,len(ds),4):
            raw,truth,_ = bench.batch_at(ds,range(j,j+4))
            raw = raw.cuda()
            f,l = fixed(raw),learned(raw)
            require(torch.equal(f,l),f"Initialization bit mismatch {name}/{j}: {int((f!=l).sum())}")
            for x,t in zip(f.cpu(),truth,strict=True):
                items.append((x.flatten().nonzero().flatten().int(),t))
        stats = describe(items)
        require(dict(**stats,counts=ds.stats["sha256"])==cache["splits"][name],
                f"E00 reconstruction mismatch {name}")
        results[name] = dict(**stats,differing_bits=0)
        print("Verified E00/learnable initial bits",name,stats["windows"],flush=True)
    return results


def gradient_equivalence(train,seed=11027):
    """Replay a real raw-count batch against the original E00 detector for B, S and R."""
    raw,truth,y = bench.batch_at(train,range(4))
    raw,y = raw.cuda(),y.cuda()
    spikes = FixedLeaky()(raw)
    for arm in "BSR":
        def observe(legacy):
            model = original.make_model(seed) if legacy else make_model(seed,"fixed")
            model.train()
            priorities = [[s["R"] for s in t["signals"]] for t in truth] if arm=="R" else None
            with activity(model) as (totals,_):
                if legacy:
                    out,parts = model(spikes,y,priorities=priorities)
                else:
                    out,parts = model(raw,y,truth if arm=="R" else None)
                n,size = accumulate(totals)
                penalty = spike_penalty((n/size).float(),.01) if arm=="S" else 0.
                (parts["loss"]+penalty).backward()
                gradients = {k:p.grad for k,p in model.named_parameters()}
                result = state_hash([out,parts,penalty,gradients,model.head.weight_stats])
                functional.reset_net(model)
            return result
        require(observe(True)==observe(False), f"Fixed loss or gradient mismatch {arm}")
    return True


def audit(old,cache,val,smoke):
    if smoke:
        return dict(checks=[],budget=budget([],True),reason="Independent six-arm smoke")
    before = inventory(old)
    result = dict(original=old.name,original_tree=digest(before),checks=[])
    try:
        protocol = original.verify_protocol(old, False, reference_hash=REFERENCE_CONFIG_SHA)
        selection = read(old/"selection.json")
        identity(protocol,cache,original.runtime(),selection)
        result["archive_sha256"] = archival_source(old,protocol)
        result["protocol"] = protocol["id"]
        result["selection_sha256"] = file_digest(old/"selection.json")
        for seed in original.ORDERS:
            model = make_model(seed,"fixed")
            baseline = None
            for arm in "BSR":
                try:
                    entry,rows = check_legacy(old,protocol,selection,seed,arm,model.detector_initial)
                    if baseline is None:
                        baseline = original.prefix(rows)
                    require(original.prefix(rows)==baseline, f"Warm-up differs {seed}/{arm}")
                    best = torch.load(old/entry["path"],map_location="cpu",weights_only=True)
                    model.load_state_dict(best["model"])
                    metrics,rate,observation = validation(model,val)
                    row = rows[entry["epoch"]-1]
                    require(metrics==row["coco"] and rate==row["firing_rate"],
                            f"Replayed COCO or firing differs {seed}/{arm}")
                    result["checks"].append(dict(ok=True,entry=entry,replayed=metrics,
                                                 firing=rate,observation=observation,
                                                 initial=model.detector_initial))
                    print("Verified original",seed,arm,"epoch",entry["epoch"],"AP",entry["ap"],flush=True)
                except (OSError,ValueError,KeyError,StopIteration,IndexError,TypeError,EOFError,
                        UnpicklingError,RuntimeError) as error:
                    if isinstance(error,RuntimeError) and "cuda" in str(error).lower():
                        raise
                    result["checks"].append(dict(ok=False,seed=seed,arm=arm,error=repr(error)))
    except (OSError,ValueError,KeyError,TypeError,BadZipFile) as error:
        result["reason"] = repr(error)
    require(before==inventory(old),"Original experiment changed during verification")
    result["unchanged"] = True
    result["budget"] = budget(result["checks"])
    return result


def import_original(old,folder,audit_result):
    """Portable, byte-identical copies. Never train inside the original folder."""
    if not audit_result["budget"]["reuse"]:
        return
    dest = folder/"fixed"
    for name in ("selection.json","protocol.json","evidence.json"):
        dest.mkdir(parents=True,exist_ok=True)
        source = old/name
        if source.is_file():
            if not (dest/name).exists():
                shutil.copyfile(source,dest/name)
            require(file_digest(dest/name)==file_digest(source),f"Changed import {name}")
    for check in audit_result["checks"]:
        entry = check["entry"]
        key = Path(entry["path"]).parent
        (dest/key).mkdir(parents=True,exist_ok=True)
        for name,sha in (("best.pth","sha256"),("latest.pth","latest_sha256"),
                         ("history.json","history_sha256")):
            target = dest/key/name
            if not target.exists():
                shutil.copyfile(old/key/name,target)
            require(file_digest(target)==entry[sha],f"Damaged import {target}")
    require(audit_result["original_tree"]==digest(inventory(old)), "Original source was modified")
