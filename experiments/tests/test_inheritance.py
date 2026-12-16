"""Check the upstream model boundary and the historical source selection."""
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments import run


class SnapshotTests(unittest.TestCase):
    def test_only_an_existing_target_selects_old_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = {"config": {"sources": {"yolox/head.py": next(iter(run.LEGACY_HEADS))}}}
            (root / "protocol.json").write_text(json.dumps(legacy), encoding="utf8")
            self.assertTrue(run.historical_run("sop", ["verify", "--study", tmp]))
            self.assertFalse(run.historical_run("sop", ["summary", "--study", tmp]))
            self.assertFalse(run.historical_run("phase3", ["train", "--reference", tmp,
                                                            "--output", str(root / "new")]))
            self.assertTrue(run.historical_run("verify_spatial_retention", ["--completed=" + tmp]))

    def test_unverified_archive_is_rejected_before_loading(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.zip"
            path.write_bytes(b"invalid")
            with patch.object(run, "ARCHIVE", path), self.assertRaisesRegex(ValueError, "checksum"):
                run.restore_snapshot(Path(tmp))


@unittest.skipUnless(find_spec("torch") and find_spec("spikingjelly"), "Requires the SNN environment")
class InheritanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_same_initial_parameters_and_rng(self):
        from experiments.shared.experiment_detector import ExperimentDetector, ExperimentHead
        from spikformer.model import SpikformerYOLOXDetector
        from yolox.head import YOLOXHead

        torch = self.torch
        cfg = dict(num_classes=2, embed_dims=64, num_heads=4, depths=1,
                   neuron_cfg=dict(type="lif", backend="torch"))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11027)
            reference = SpikformerYOLOXDetector(**cfg)
            state = torch.get_rng_state()
            torch.manual_seed(11027)
            detector = ExperimentDetector(**cfg)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIs(ExperimentDetector.forward, SpikformerYOLOXDetector.forward)
        self.assertIsInstance(detector.head, ExperimentHead)
        self.assertIsInstance(detector.head, YOLOXHead)
        self.assertFalse(hasattr(reference.head, "objectness_loss"))
        torch.testing.assert_close(reference.state_dict(), detector.state_dict(), rtol=0, atol=0)

    def test_only_objectness_changes_and_hooks_are_removed(self):
        from experiments.shared.experiment_detector import ExperimentHead, ObjectnessTransform

        torch = self.torch

        class Scale(ObjectnessTransform):
            def reweight(self, logits, targets, loss):
                return 2 * loss

        # One-class classification and objectness both have a last dimension of one.
        head = ExperimentHead(num_classes=1, in_channels=(8, 16, 32)).eval()
        features = [torch.randn(1, c, n, n) for c, n in ((8, 8), (16, 4), (32, 2))]
        labels = torch.tensor([[[0., 20., 20., 12., 12.]]])
        _, base = head(features, labels)
        with head.use_objectness(Scale()):
            _, scaled = head(features, labels)
        torch.testing.assert_close(scaled["conf_loss"], 2 * base["conf_loss"])
        for key in ("cls_loss", "giou_loss", "num_fg"):
            torch.testing.assert_close(scaled[key], base[key], rtol=0, atol=0)

        with self.assertRaises(NotImplementedError), head.use_objectness(ObjectnessTransform()):
            head(features, labels)
        self.assertIsNone(head.objectness_loss)
        self.assertFalse(head.bcewithlog_loss._forward_hooks)
        torch.testing.assert_close(head(features, labels)[1], base, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
