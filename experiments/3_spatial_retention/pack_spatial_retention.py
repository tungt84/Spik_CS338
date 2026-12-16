"""Single-writer backup, including sealed controls and complete epoch boundaries."""
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

from convergence_data import file_digest
from encoder_loss_data import cached, read, require
from spatial_io import ROOT, checked, verify
from spatial_protocol import IMPORTS

NOTEBOOK = "kaggle_src/evcivil-spatial-retention-kaggle.ipynb"


def pack(folder,p,dest):
    dest = dest or folder.parent/(folder.name+"-backup.zip")
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".partial")
    require(not dest.exists() and not tmp.exists(),"Choose a fresh archive path")
    require(verify(folder)==p,"Changed protocol")
    cached(folder,p["config"]["smoke"])
    if (folder/"candidates_locked.json").exists():
        from spatial_evaluation import verify_lock
        verify_lock(folder,p)
    inv = dict(study="spatial-retention-w60",protocol=p["id"],smoke=p["config"]["smoke"],files={},epochs={})
    files = set(p["config"]["sources"])
    files.update([NOTEBOOK,"experiments/README.md"])
    for pattern in ("*spatial*.py","verify_loss_*.py"):
        files.update(x.relative_to(ROOT).as_posix() for x in (ROOT/"experiments").glob(pattern))
    for path in sorted(folder.glob("*/*/*/latest.pth")):
        role,seed,code,_ = path.relative_to(folder).parts
        arm = next(a for a,k in IMPORTS.items() if k==code) if role=="controls" else code
        rows,e = checked(folder,p,int(seed),arm,False)
        require((folder/e["path"]).parent==path.parent,"Unexpected checkpoint")
        key = "resume/"+path.relative_to(folder).as_posix()
        inv["epochs"][key] = len(rows)
        print(key,"epoch",len(rows),flush=True)
    with ZipFile(tmp,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        def add(name,source):
            value = source.read_bytes()
            z.writestr(name,value)
            inv["files"][name] = hashlib.sha256(value).hexdigest()
        for key in sorted(files):
            add("source/"+key,ROOT/key)
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in (".json",".pt",".pth",".gz",".csv",".md"):
                add("resume/"+path.relative_to(folder).as_posix(),path)
        z.writestr("inventory.json",json.dumps(inv,indent=2))
    with ZipFile(tmp) as z:
        for key,h in inv["files"].items():
            require(hashlib.sha256(z.read(key)).hexdigest()==h,"Archive mismatch "+key)
    tmp.rename(dest)
    print("Verified archive",dest,file_digest(dest),flush=True)
