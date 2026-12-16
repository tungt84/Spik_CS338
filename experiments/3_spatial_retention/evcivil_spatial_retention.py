"""Phase 3 W60. BCE, S, EQ, SP, PAD, R, DEN and H. SPH requires both validation gates."""
import argparse
from pathlib import Path

import torch
from filelock import FileLock

from encoder_loss_data import read, require
from spatial_io import prepare, verify
from spatial_train import train_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preflight","smoke","train","evaluate","report","pack"])
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--reference",type=Path,default=Path("pilot_runs/encoder-loss-w60/paired-01"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--stop-after-epoch",type=int)
    args = parser.parse_args()
    folder,ref = args.output.resolve(),args.reference.resolve()
    require(not folder.is_relative_to(ref) and not ref.is_relative_to(folder),"Phase 2 is read-only")
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    smoke = args.action=="smoke"
    with FileLock(str(folder/"run.lock"),timeout=0):
        paths = sorted(folder.glob("*/*/*/latest.pth"))
        print(len(paths),"checkpoints under",folder,flush=True)
        for path in paths:
            hist = path.with_name("history.json")
            print(path,"epoch",len(read(hist)) if hist.is_file() else "recover",flush=True)
        if args.action in ("preflight","smoke") and not (folder/"protocol.json").exists():
            p = prepare(folder,ref,args.data,smoke)
        else:
            p = verify(folder,None if args.action=="pack" else smoke)
        print("Protocol",p["id"],p["plan"]["new"],"new runs",p["runtime"],flush=True)
        if args.action in ("train","smoke"):
            train_all(folder,p,args.stop_after_epoch)
        elif args.action=="pack":
            from pack_spatial_retention import pack
            pack(folder,p,args.archive)
        elif args.action in ("evaluate","report"):
            from spatial_evaluation import evaluate, report
            if args.action=="evaluate":
                evaluate(folder,p,args.data)
            else:
                report(folder,p)


if __name__=="__main__":
    main()
