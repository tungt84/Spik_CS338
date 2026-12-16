"""Private E00 backup with manifest, cached inputs, source and recoverable epochs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch

import evcivil_loss_comparison as run
from convergence_data import file_digest
from loss_comparison_core import state_hash
from loss_comparison_data import cached, read


NOTEBOOK = "kaggle_src/evcivil-loss-comparison-kaggle.ipynb"
ADDONS = ["experiments/"+name+".py" for name in (
    "loss_comparison_evaluation","loss_comparison_statistics","loss_comparison_report",
    "pack_loss_comparison","verify_loss_comparison","verify_loss_scoring","verify_loss_convergence")]


def checkpoint(path,folder,protocol):
    key = path.relative_to(folder)
    seed,arm = int(key.parts[0]),key.parts[1]
    contents = path.read_bytes()  # latest.pth is replaced atomically, including nested best and history
    state = torch.load(io.BytesIO(contents),weights_only=True,map_location="cpu")
    rows = state["history"]
    if state["signature"][:3]!=(protocol["id"],seed,arm):
        raise ValueError(f"Wrong identity at {path}")
    run.validate_rows(rows,protocol,seed,arm,complete=False)
    if state["target"]!=run.threshold(rows,protocol["config"]):
        raise ValueError(f"Damaged warm-up state at {path}")
    if (folder/"selection.json").exists():
        best = path.with_name("best.pth").read_bytes()
        history = path.with_name("history.json").read_bytes()
        if (state_hash(torch.load(io.BytesIO(best),weights_only=True,map_location="cpu"))!=state_hash(state["best"])
                or json.loads(history)!=rows):
            raise ValueError("Inconsistent sealed checkpoint")
    else:
        buffer = io.BytesIO()
        torch.save(state["best"],buffer)
        best = buffer.getvalue()
        history = json.dumps(rows,allow_nan=False).encode()
    return contents,best,history,len(rows)


def pack(folder,protocol,destination):
    smoke = protocol["config"]["smoke"]
    if run.verify_protocol(folder,smoke)!=protocol:
        raise ValueError("Protocol changed")
    for name in ("train","val"):
        cached(folder,protocol["cache"],name)
    dest = destination or folder.parent/(folder.name+"-backup.zip")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".partial")
    if dest.exists() or tmp.exists():
        raise FileExistsError(f"Choose a new archive path for {dest}")
    paths = sorted(folder.glob("*/*/latest.pth"))
    print(len(paths),"checkpoints under",folder,flush=True)
    if (folder/"selection.json").exists():
        from loss_comparison_evaluation import selection,check_seal
        check_seal(folder,selection(folder,protocol)[0])
    inventory = dict(protocol=protocol["id"],smoke=smoke,files={},epochs={})
    with ZipFile(tmp,"x",compression=ZIP_DEFLATED,compresslevel=2) as archive:
        def add(name,content):
            archive.writestr(name,content)
            inventory["files"][name]=hashlib.sha256(content).hexdigest()
        for source in list(protocol["config"]["sources"])+ADDONS+["experiments/README.md",NOTEBOOK]:
            add("source/"+source,(run.ROOT/source).read_bytes())
        required = ["protocol.json","cache.json","train_fit.json","train.pt","val.pt"]
        if not smoke:
            required += ["field_manifest.json","candidates.json","exclusions.json"]
        for name in required:
            add("resume/"+name,(folder/name).read_bytes())
        for path in paths:
            contents,best,history,epoch = checkpoint(path,folder,protocol)
            key = "resume/"+path.parent.relative_to(folder).as_posix()+"/"
            add(key+"latest.pth",contents)
            add(key+"best.pth",best)
            add(key+"history.json",history)
            inventory["epochs"][key+"latest.pth"]=epoch
            print(key+"latest.pth","epoch",epoch,flush=True)
        for name in ("combination.json","selection.json","latency.json","targets.json","evidence.json",
                     "bootstrap_draws.json","results.json","report.md"):
            if (folder/name).exists():
                add("resume/"+name,(folder/name).read_bytes())
        for path in sorted(folder.glob("*/*/predictions.json.gz")):
            add("resume/"+path.relative_to(folder).as_posix(),path.read_bytes())
        archive.writestr("inventory.json",json.dumps(inventory,indent=2))
    with ZipFile(tmp) as archive:
        for key,sha in inventory["files"].items():
            if hashlib.sha256(archive.read(key)).hexdigest()!=sha:
                raise ValueError(f"Archive checksum mismatch: {key}")
    tmp.rename(dest)
    print(dest,file_digest(dest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    args=parser.parse_args()
    with run.FileLock(str(args.output/"run.lock"),timeout=0):
        pack(args.output,read(args.output/"protocol.json"),args.archive)
