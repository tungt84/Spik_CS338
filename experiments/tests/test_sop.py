"""Checks for paired SOP arithmetic and evidence handling without CUDA or ev-CIVIL."""
from importlib import import_module
import tempfile
from pathlib import Path
import unittest

sop = import_module("experiments.3_spatial_retention.sop.spatial_sop_tables")


def row(seed, value):
    return dict(split="val", arm="EQ", seed=seed, windows=4, firing_pct=1,
                map50_95_pct=1, SOP_per_window=value)


class SopTests(unittest.TestCase):
    def test_ratio_of_means(self):
        # Averaging the two individual reductions would incorrectly yield 25%.
        base = [row(1, 100), row(2, 300)]
        result = sop.summarize([row(1, 50), row(2, 300)], base)
        self.assertAlmostEqual(result["SOP_reduction_pct"], 12.5)
        self.assertEqual(result["SOP_per_window"], 175)

    def test_rejects_unpaired_or_duplicate_seeds(self):
        base = [row(1, 100), row(2, 300)]
        for other in (base[:1], list(reversed(base)), [base[0], base[0]]):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "Unpaired"):
                sop.summarize(other, base)

    def test_layers_with_no_activity(self):
        silent = dict(input_nonzero=0, sops_estimate=0)
        active = dict(input_nonzero=4, sops_estimate=12)
        result = sop.layer_rows(row(1, 3), [{"a": active, "b": silent}], [{"a": silent, "b": active}])
        self.assertIsNone(result[0]["reduction_vs_BCE_pct"])
        self.assertEqual(result[0]["fanout"], 3)
        self.assertIsNone(result[1]["fanout"])
        self.assertEqual(result[1]["reduction_vs_BCE_pct"], 100)

    def test_evidence_and_checkpoint_selection(self):
        run = dict(arm="EQ", seed=1, epochs=8, epoch=5, latest_sha256="last", sha256="best")
        metrics = dict(prediction_hash="pred", firing=0.03, ap50_95=0.01)
        split = dict(windows=4, seeds={"1": {"EQ": metrics}})
        results = dict(protocol="study", val=dict(split, split="val"),
                       evaluation=dict(split, split="field_reused"))
        layer = dict(num_forwards=1, input_nonzero=3, input_numel=4, sops_estimate=12)
        counts = dict(layers={"a": layer}, num_counted_layers=1, sops_estimate_total=12,
                      sops_estimate_per_image=3, dense_macs_backbone_estimate_per_image=4)
        record = dict(protocol="study", checkpoint="last", images=4, estimator="v1",
                      prediction_digest="pred", counts=counts)
        val, _ = sop.observation(record, run, results, "val", "v1")
        self.assertEqual(val["epoch"], 8)
        with self.assertRaisesRegex(ValueError, "Different evidence"):
            sop.observation(record, run, results, "evaluation", "v1")
        record["checkpoint"] = "best"
        field, _ = sop.observation(record, run, results, "evaluation", "v1")
        self.assertEqual((field["epoch"], field["split"]), (5, "field_reused"))
        layer["sops_estimate"] += 1
        with self.assertRaisesRegex(ValueError, "SOP mismatch"):
            sop.observation(record, run, results, "evaluation", "v1")

    def test_read_only_and_conflicting_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.csv"
            sop.check_csv(path, [row(1, 3)], save=False)
            self.assertFalse(path.exists())
            sop.check_csv(path, [row(1, 3)], save=True)
            expected = path.read_bytes()
            sop.check_csv(path, [row(1, 3)], save=True)
            with self.assertRaisesRegex(ValueError, "Conflicting export"):
                sop.check_csv(path, [row(1, 4)], save=True)
            self.assertEqual(path.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
