"""Run a phase or a verification script with the original ev-CIVIL source layout.

The training protocols hash both file names and contents. Build a private, temporary
source tree for each process so the same scripts also work in flat Kaggle archives.
The dataset, run directories and checkpoints always stay outside that tree.
"""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "pilot_runs"
REFERENCE = RUNS / "loss-comparison-w60/e00-paired-01"
PHASE2 = RUNS / "encoder-loss-w60/paired-01"
PHASE3 = RUNS / "spatial-retention-w60/paired-01"


@dataclass(frozen=True)
class Step:
    started: str
    script: str
    title: str
    output: Path
    smoke: Path | None = None
    report: str = "report.md"


# One chronological index for the CLI, source locations and local output paths.
STEPS = {
    "convergence": Step("2026-12-12", "pilots/01_convergence/evcivil_loss_convergence.py",
                        "BCE, Focal and Focal to BCE", RUNS / "convergence-w60-matrix"),
    "binary": Step("2026-12-13", "pilots/02_binary/evcivil_spike_efficiency.py",
                   "Binary W60, spike penalty and adaptive bins", RUNS / "spike-efficiency-w60",
                   RUNS / "spike-smoke"),
    "lif2": Step("2026-12-13", "pilots/03_lif2/evcivil_lif2_losses.py",
                 "LIF2 with 78, 85 and 120 ms windows", RUNS / "lif2-loss-pilot"),
    "leaky": Step("2026-12-13", "pilots/04_leaky/evcivil_leaky_w60.py",
                  "Learnable Leaky W60 with four pilot arms", RUNS / "spike-efficiency-leaky-w60",
                  RUNS / "spike-efficiency-leaky-w60-smoke"),
    "phase1": Step("2026-12-14", "1_losses/evcivil_loss_comparison.py",
                   "Phase 1 - Fixed E00 and three losses", REFERENCE),
    "phase2": Step("2026-12-14", "2_encoder_loss/evcivil_encoder_loss_comparison.py",
                   "Phase 2 - Fixed vs Learnable Leaky", PHASE2, PHASE2.parent / "smoke-01"),
    "phase3": Step("2026-12-15", "3_spatial_retention/evcivil_spatial_retention.py",
                   "Phase 3A - regions / 3B - retention and density", PHASE3, PHASE3.parent / "smoke-01"),
    "sop": Step("2026-12-15", "3_spatial_retention/sop/spatial_sop.py",
                "Backbone SOPs from Phase 3 checkpoints", PHASE3.with_name(PHASE3.name + "-sop"),
                report="summary.csv"),
}
PHASES = {command: Path(step.script).stem for command, step in STEPS.items()}
TOOLS = (
    "verify_loss_convergence", "render_loss_convergence",
    "verify_spike_efficiency", "report_spike_efficiency", "pack_spike_backup",
    "verify_lif2_losses", "verify_leaky_w60",
    "verify_loss_comparison", "verify_loss_scoring", "pack_loss_comparison",
    "verify_encoder_loss", "verify_spatial_retention",
)


def show_timeline():
    """Show local files without importing training code or creating directories."""
    for position, (command, step) in enumerate(STEPS.items(), start=1):
        report = step.output / step.report
        status = "found" if report.is_file() else "missing"
        print(f"{position:02}  {command:<12} {step.started}  {step.title}")
        print(f"    experiments/{step.script}")
        print(f"    [{status}] {report.relative_to(ROOT).as_posix()}")
    lock = PHASE3 / "candidates_locked.json"
    print(f"Phase 4 selection: {lock.relative_to(ROOT).as_posix()}")
    print("Read-only listing. A found report does not verify the underlying run.")


def sources():
    """Map each historical archive path to exactly one current source file."""
    files = {}
    groups = {"shared", *(Path(step.script).parts[0] for step in STEPS.values())}
    for group in sorted(groups):
        for path in sorted((HERE / group).rglob("*.py")):
            key = "experiments/" + path.name
            if key in files:
                raise ValueError(f"Duplicate experiment module: {files[key]} and {path}")
            files[key] = path
    files["experiments/evcivil_w60_manifest.json"] = HERE / "shared/evcivil_w60_manifest.json"
    for rel in ("experiments/README.md", "evcivil_dataset.py", "evcivil_dataset_loader.py",
                "val_det.py", "configs/spikformer_kaggle_lifv2.py", "spikformer/model.py"):
        files[rel] = ROOT / rel
    for pattern in ("yolox/*.py", "kaggle_src/evcivil-*-kaggle.ipynb"):
        for path in ROOT.glob(pattern):
            files[path.relative_to(ROOT).as_posix()] = path
    return files


# Historical protocols hashed the pre-refactor YOLOX source (raw or LF-normalized).
ARCHIVE = RUNS / "legacy-evcivil-source-0f627ca.zip"
ARCHIVE_SHA = "2eabc584e8463b3224b814870b2d6584ef255970c2084614df89e6fa6367ac7c"
LEGACY_HEADS = {
    "5935e22e140e85bf6c48e7f606c061a03604b35fcbb960eaed4cd219d0622386",
    "e2bf0309db1e82dc64d6f527e5890d77b6208ab8e67cb7a0512f686f7a9cef39",
}


def historical_run(command, args):
    """Only the target run selects a snapshot. A parent --reference never does."""
    if "--help" in args or "-h" in args or (command == "sop" and _action(args) == "summary"):
        return False
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("study", "completed", "smoke", "run", "output"):
        options.add_argument(f"--{name}", type=Path)
    parsed, _ = options.parse_known_args(args)
    folder = parsed.study or parsed.completed or parsed.smoke or parsed.run or parsed.output
    if folder is None or not (folder / "protocol.json").is_file():
        return False
    saved = json.loads((folder / "protocol.json").read_bytes())
    config = saved.get("config", saved.get("protocol", {}))
    return config.get("sources", {}).get("yolox/head.py") in LEGACY_HEADS


def restore_snapshot(base):
    """Reproduce an old run inside the temporary source tree, never in the checkout."""
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Restore the original private source snapshot: {ARCHIVE}")
    payload = ARCHIVE.read_bytes()
    if sha256(payload).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Historical source snapshot checksum mismatch")
    print(f"Historical protocol: using verified snapshot {ARCHIVE.name}", flush=True)
    with ZipFile(BytesIO(payload)) as archive:
        for name in archive.namelist():
            (base / name).write_bytes(archive.read(name))


@contextmanager
def source_tree(*, historical=False):
    """Expose the same paths used by the sealed protocols without changing the checkout."""
    cache = ROOT / ".cache" / "evcivil"
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="source-", dir=cache) as tmp:
        base = Path(tmp)
        for name, src in sources().items():
            dst = base / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        if historical:
            restore_snapshot(base)
        yield base


def _action(args):
    """Find the positional action even when named options precede it."""
    tokens = iter(args)
    for token in tokens:
        if not token.startswith("-"):
            return token
        if token.startswith("--") and "=" not in token:
            next(tokens, None)
    return None


def arguments(command, args):
    """Resolve paths outside the temporary source tree, respecting explicit overrides."""
    defaults = {}
    if command in STEPS or command in (
        "verify_loss_convergence", "verify_loss_comparison", "verify_spike_efficiency", "verify_lif2_losses",
    ):
        defaults["--data"] = ROOT / "data"
    if command in ("phase1", "verify_loss_comparison"):
        defaults["--history"] = RUNS
    if command in ("phase2", "verify_encoder_loss"):
        defaults["--reference"] = REFERENCE
    if command in ("phase3", "verify_spatial_retention"):
        defaults["--reference"] = PHASE2
    if command == "sop":
        defaults["--study"] = PHASE3
    elif command == "verify_leaky_w60":
        defaults["--output"] = STEPS["leaky"].output
    elif command in STEPS and command != "phase1":
        # Phase 1 has always required an explicit, per-protocol output directory.
        step = STEPS[command]
        defaults["--output"] = step.smoke if step.smoke and _action(args) == "smoke" else step.output

    supplied = {arg.partition("=")[0] for arg in args}
    return [*args, *(f"{flag}={path}" for flag, path in defaults.items() if flag not in supplied)]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, usage="%(prog)s <command> [arguments]",
        epilog="Start with 'python experiments/run.py timeline' or use '<command> --help'.",
    )
    parser.add_argument("command", help="timeline, " + ", ".join(STEPS) + ". Tools: " + ", ".join(TOOLS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    if ns.command == "timeline":
        if ns.args:
            parser.error("timeline takes no arguments")
        show_timeline()
        return 0

    alias = ns.command.removesuffix(".py")
    names = {name: key for key, name in PHASES.items()}
    command = names.get(alias, alias)
    if command not in STEPS and command not in TOOLS:
        parser.error(f"unknown phase or tool {ns.command!r}")
    args = arguments(command, ns.args)
    historical = historical_run(command, args)
    if historical and not ARCHIVE.is_file():
        parser.error(f"Old protocol. Restore {ARCHIVE} or use a fresh --output for a new experiment.")
    with source_tree(historical=historical) as base:
        script = base / "experiments" / (PHASES.get(command, command) + ".py")
        return subprocess.call([
            sys.executable, "-B", "-u", "-X", "utf8", str(script), *args,
        ])


if __name__ == "__main__":
    raise SystemExit(main())
