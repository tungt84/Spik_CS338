"""Create a private, checksummed Phase 2 archive under the runner's single-writer lock."""
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

import evcivil_encoder_loss_comparison as run
from convergence_data import file_digest
from encoder_loss_data import cached, read, require
from pack_loss_comparison import ADDONS, checkpoint

NOTEBOOK = "kaggle_src/evcivil-encoder-loss-kaggle.ipynb"


def pack(folder,p,destination):
    smoke = p["config"]["smoke"]
    require(run.verify_protocol(folder,smoke)==p,"Protocol changed")
    cached(folder,smoke)
    dest = destination or folder.parent/(folder.name+"-backup.zip")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".partial")
    if dest.exists() or tmp.exists():
        raise FileExistsError(f"Choose a new ZIP path for {dest}")
    if (folder/"encoder_selection.json").exists():
        from encoder_loss_report import verify_seal
        verify_seal(folder,p)
    files = set(p["config"]["sources"]) | set(ADDONS)
    files.update([NOTEBOOK,"experiments/README.md","experiments/verify_encoder_loss.py",
                  "experiments/pack_encoder_loss.py"])
    if not smoke or (run.ROOT/"experiments/encoder_loss_report.py").exists():
        files.update(["experiments/encoder_loss_report.py","experiments/encoder_loss_output.py"])
    inventory = dict(study="encoder-loss-w60",protocol=p["id"],smoke=smoke,files={},epochs={})
    with ZipFile(tmp,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        def add(name,data):
            z.writestr(name,data)
            inventory["files"][name] = hashlib.sha256(data).hexdigest()
        for rel in sorted(files):
            add("source/"+rel,(run.ROOT/rel).read_bytes())
        for path in sorted(folder.glob("*/*/*/latest.pth")):
            kind = path.relative_to(folder).parts[0]
            protocol = run.subprotocol(folder,p,kind)
            _,_,_,epoch = checkpoint(path,folder/kind,protocol)
            seed,arm = int(path.parent.parent.name),path.parent.name
            run.ev.check_checkpoint(folder/kind,protocol,seed,arm,read(path.with_name("history.json")))
            key = "resume/"+path.relative_to(folder).as_posix()
            inventory["epochs"][key] = epoch
            print(key,"epoch",epoch,flush=True)
        allowed = {"protocol.json","cache.json","train_fit.json","train.pt","val.pt",
                   "field_manifest.json","reuse_audit.json","encoder_selection.json","targets.json",
                   "evidence.json","bootstrap_draws.json","results.json","report.md","classes.csv",
                   "fixed/selection.json","fixed/protocol.json","fixed/evidence.json"}
        for path in sorted(folder.rglob("*")):
            rel = path.relative_to(folder)
            if (rel.as_posix() in allowed or path.match("verified-*.json")
                    or (len(rel.parts)==4 and rel.parts[0] in ("fixed","learnable") and
                        rel.name in ("latest.pth","best.pth","history.json","predictions.json.gz","origin.json"))):
                add("resume/"+rel.as_posix(),path.read_bytes())
        z.writestr("inventory.json",json.dumps(inventory,indent=2))
    with ZipFile(tmp) as z:
        for name,sha in inventory["files"].items():
            require(hashlib.sha256(z.read(name)).hexdigest()==sha,f"Invalid archive {name}")
    tmp.rename(dest)
    print("Backup",dest,file_digest(dest),flush=True)
