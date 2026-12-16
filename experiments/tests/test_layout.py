"""Fast checks for the phase layout. No dataset, CUDA or training dependencies."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest

from experiments import run


class LayoutTests(unittest.TestCase):
    def test_timeline_matches_staged_scripts(self):
        expected = ("convergence", "binary", "lif2", "leaky", "phase1", "phase2", "phase3", "sop")
        self.assertEqual(tuple(run.STEPS), expected)
        files = run.sources()
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(run.HERE / "run.py"), "timeline"],
            cwd=run.HERE, capture_output=True, text=True, check=True,
        )
        for position, (command, step) in enumerate(run.STEPS.items(), start=1):
            source = run.HERE / step.script
            self.assertEqual(files["experiments/" + source.name], source)
            self.assertIn(f"{position:02}  {command} ", result.stdout)
            self.assertIn(step.script, result.stdout)
            self.assertIn((step.output / step.report).relative_to(run.ROOT).as_posix(), result.stdout)

    def test_archive_sources(self):
        files = run.sources()
        # The runtime has the original single module namespace and no tests or launcher.
        with run.source_tree() as base:
            flat = base / "experiments"
            self.assertFalse((base / "data").exists())
            self.assertFalse((base / "pilot_runs").exists())
            self.assertFalse((flat / "run.py").exists())
            for rel, source in files.items():
                self.assertEqual((base / rel).read_bytes(), source.read_bytes(), rel)
            manifest = json.loads((flat / "evcivil_w60_manifest.json").read_bytes())
            self.assertEqual([len(manifest["splits"][s]) for s in ("train", "val")], [1024, 192])
            for name in (*run.PHASES.values(), *run.TOOLS):
                module = flat / (name + ".py")
                self.assertIn("__main__", module.read_text(encoding="utf8"))
            for path in flat.glob("*.py"):
                compile(path.read_bytes(), str(path), "exec")

    def test_local_defaults_and_overrides(self):
        for name in ("convergence", "phase2", "phase3", "lif2", "binary", "leaky"):
            args = run.arguments(name, ["train"])
            self.assertIn(f"--data={run.ROOT / 'data'}", args)
            self.assertTrue(any(v.startswith(f"--output={run.RUNS}") for v in args))
        self.assertIn(f"--reference={run.REFERENCE}", run.arguments("phase2", ["preflight"]))
        self.assertIn(f"--reference={run.PHASE2}", run.arguments("phase3", ["preflight"]))
        self.assertFalse(any(a.startswith("--output") for a in run.arguments("phase1", ["train"])))
        self.assertIn(f"--study={run.PHASE3}", run.arguments("sop", ["summary"]))
        explicit = ["verify", "--study", "my study", "--data=data"]
        self.assertEqual(run.arguments("sop", explicit), explicit)
        self.assertIn(f"--history={run.RUNS}", run.arguments("phase1", ["preflight"]))
        custom = ["train", "--data", "custom data", "--output=a", "--reference", "original"]
        self.assertEqual(run.arguments("phase2", custom), custom)
        self.assertNotEqual(run.arguments("phase2", ["smoke"])[-1],
                            run.arguments("phase2", ["train"])[-1])
        self.assertEqual(run.arguments("phase2", ["--data", "x", "smoke"])[-1],
                         run.arguments("phase2", ["smoke"])[-1])
        self.assertEqual(run.arguments("phase2", ["--data", "smoke", "train"])[-1],
                         run.arguments("phase2", ["train"])[-1])

    def test_kaggle_entrypoints(self):
        scripts = set(run.PHASES.values()) | set(run.TOOLS)
        for path in (run.ROOT / "kaggle_src").glob("evcivil-*-kaggle.ipynb"):
            for cell in json.loads(path.read_bytes())["cells"]:
                if cell["cell_type"] != "code":
                    continue
                tree = ast.parse("".join(cell["source"]), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        if node.value.startswith("experiments/") and node.value.endswith(".py"):
                            self.assertIn(Path(node.value).stem, scripts | {"run"})


if __name__ == "__main__":
    unittest.main()
