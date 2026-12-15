"""Bundle only the experiment sources and, optionally, its resumable checkpoints."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import torch

from evcivil_spike_efficiency import bench, source_hashes


def pack(destination, run):
    paths = source_hashes()
    files = [*paths, "experiments/report_spike_efficiency.py", "experiments/spike_latency.py",
             "experiments/verify_spike_efficiency.py"]
    if run:
        protocol = json.loads((run / "protocol.json").read_bytes())
        if protocol["config"]["sources"] != paths or protocol["config"]["smoke"]:
            raise ValueError("Use a training run produced by these sources")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        for name in files:
            archive.write(bench.ROOT / name, f"source/{name}")
        if run:
            archive.write(run / "protocol.json", "resume/protocol.json")
            for checkpoint in sorted(run.glob("*/*/latest.pth")):
                key = checkpoint.relative_to(run)
                contents = checkpoint.read_bytes()
                state = torch.load(io.BytesIO(contents), weights_only=True, map_location="cpu")
                if state["signature"][:3] != (protocol["id"], int(key.parts[0]), key.parts[1]):
                    raise ValueError(f"Mismatched checkpoint {key}")
                print(f"{key} at epoch {len(state['history'])}")
                archive.writestr(f"resume/{key.as_posix()}", contents)
    temp.replace(destination)
    print(f"Created {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", type=Path, help="Folder with protocol.json and checkpoints")
    args = parser.parse_args()
    pack(args.output, args.run)
