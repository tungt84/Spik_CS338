"""Small in-memory detector tests and a two-record V3 fixture. No external data."""

import hashlib
import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if any(find_spec(name) is None for name in ("torch", "h5py", "spikingjelly", "tensorboard")):
    raise unittest.SkipTest("Requires the ev-CIVIL training dependencies")

import h5py
import numpy as np
import torch

from evcivil_dataset import EVENT_BLOCK_SIZE, EVCivilRawEventDetectionDataset
from evcivil_dataset_loader import detection_collate_yolox_fn, segmentation_batch
from spikformer import lseg, train


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_data(root):
    v2 = root / "evcivil_masks_v2"
    v3 = root / "evcivil_masks_v3"
    manifest = root / "evcivil_traces_v1/sources.json"
    for folder in (v2, v3, manifest.parent):
        folder.mkdir()
    original, sources = [], []
    for split in ("train", "val"):
        record = f"Field_dataset/{split}/example"
        label = record + "_label.npy"
        (root / label).parent.mkdir(parents=True)
        rows = np.array([[60000, 0, 10, 12, 8, 8],
                         [60000, 0, 10, 12, 8, 8],
                         [60000, 1, 14, 12, 8, 8],
                         [70000, 1, 80, 80, 8, 8]], dtype=np.int64)
        np.save(root / label, rows)
        with h5py.File(root / (record + "_events.h5"), "w") as f:
            f["event_timestamp"] = [60001, 60000, 0]
            for name in ("x", "y", "polarity"):
                f[name] = [1, 1, 1]
        spec = dict(kind="event", label=label, record=record, domain="field",
                    n=len(rows), sha256=digest(root / label), file=split + ".npz")
        old = dict(spec, split=split)
        new = dict(spec)
        if split == "train":
            metadata = dict(ts=rows[:, 0], cls=rows[:, 1],
                            xyxy=np.column_stack((rows[:, 2:4], rows[:, 2:4] + 8)))
            np.savez(v2 / spec["file"], **metadata, flags=[1, 0, 0, 2])
            np.savez(v3 / spec["file"], **metadata, flags=[0, 1, 1, 0],
                     ptr=np.arange(5) * 64, soft=np.repeat([0, 64, 255, 128], 64).astype(np.uint8))
            old["masks_sha256"] = digest(v2 / spec["file"])
            new["masks_sha256"] = digest(v3 / spec["file"])
        original.append(old)
        sources.append(new)
    manifest.write_text(json.dumps(dict(sources=original, split_sha="split")))
    schema = v3 / "schema.json"
    schema.write_text(json.dumps(dict(shape=[260, 346], schema=1, trace_index=digest(manifest))))
    (v3 / "index.json").write_text(json.dumps(dict(
        schema=digest(schema), sources=sources, split="split", teacher=dict(sha256="teacher")
    )))


class MaskTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_data(self.root)

    def dataset(self, split="train", **kw):
        return EVCivilRawEventDetectionDataset(
            self.root, split=split, use_lseg=True, window_ms=60, verbose=False, **kw
        )

    def test_causal_dedup_and_v2_eligibility_with_v3_values(self):
        ds = self.dataset()
        self.assertEqual(ds.samples[0]["rows"], (1, 2))
        self.assertEqual(ds.samples[0]["mask_rows"], (1, 2))
        image, target = ds[0]
        self.assertEqual(int(image.sum()), 2)
        self.assertEqual(target["labels"].tolist(), [0, 1])
        self.assertEqual(target["seg_planes"][:, 0, 12, 15].tolist(), [64, 255])
        empty = ds[1]
        self.assertIsNone(segmentation_batch([empty[1]], (256, 256), "cpu"))
        _, targets, y = detection_collate_yolox_fn([empty, (image, target)])
        ids, masks, valid = segmentation_batch(targets, (256, 256), "cpu")
        self.assertEqual(ids.tolist(), [1, 1])
        self.assertEqual(y.shape, (2, 2, 5))
        self.assertEqual(masks.shape, (2, 1, 256, 256))
        self.assertTrue((valid[0] * valid[1]).any())

    def test_validation_and_matched_baseline_never_load_v3_shards(self):
        (self.root / "evcivil_masks_v3/train.npz").unlink()
        for ds in (self.dataset("val"), self.dataset(load_masks=False)):
            self.assertNotIn("seg_planes", ds[0][1])
        with self.assertRaises(FileNotFoundError):
            self.dataset()[0]

    def test_wrong_annotation_hash_rejected(self):
        (self.root / "Field_dataset/train/example_label.npy").write_bytes(b"wrong record")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.dataset()

    def test_duplicate_or_mismatched_mask_source_rejected(self):
        path = self.root / "evcivil_masks_v3/index.json"
        index = json.loads(path.read_bytes())
        train_row, val_row = index["sources"]
        val_row["record"] = train_row["record"]
        path.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "Duplicate event source"):
            self.dataset()
        val_row["record"] = "other"
        path.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "Inconsistent source"):
            self.dataset("val")

    def test_cached_windows_preserve_inclusive_edges_and_out_of_order_events(self):
        dataset = self.dataset()
        times = np.arange(2 * EVENT_BLOCK_SIZE + 3, dtype=np.uint64)
        times[0] = EVENT_BLOCK_SIZE
        times[-1] = EVENT_BLOCK_SIZE
        windows = [
            (0, 0),
            (-1, 1),
            (EVENT_BLOCK_SIZE - 1, EVENT_BLOCK_SIZE),
            (EVENT_BLOCK_SIZE, EVENT_BLOCK_SIZE),
            (len(times), len(times) + 1),
        ]
        for start, end in windows:
            with self.subTest(start=start, end=end):
                selection = dataset._event_selection("example", times, start, end)
                expected = np.flatnonzero((times >= start) & (times <= end))
                np.testing.assert_array_equal(np.arange(len(times))[selection], expected)
        empty = times[:0]
        selection = dataset._event_selection("empty", empty, 0, 1)
        self.assertEqual(len(empty[selection]), 0)

    def test_detector_only_loader_filters_unsorted_timestamps_without_masks(self):
        dataset = EVCivilRawEventDetectionDataset(self.root, split="train", verbose=False)
        path = dataset.samples[0]["event_path"]
        events = dataset._load_events_window(path, 0, 60000)
        self.assertEqual(events["t"].tolist(), [60000, 0])
        self.assertIsNone(dataset.mask_index)


class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_weight_each_roi_equally_and_ignore_outside(self):
        x = torch.zeros(2, 1, 1, 3, requires_grad=True)
        y = torch.tensor([[[[1., 0., 0.]]], [[[.2, .5, .2]]]])
        v = torch.tensor([[[[1., 0., 0.]]], [[[1., 1., 1.]]]])
        loss, bce, dice = lseg.components(x, y, v)
        self.assertAlmostEqual(bce.item(), math.log(2), places=6)
        self.assertAlmostEqual(dice.item(), 1 - (1/1.5 + 0.9/2.4) / 2, places=6)
        loss.backward()
        self.assertEqual(float(x.grad[0, 0, 0, 1:].abs().sum()), 0)
        z = torch.ones(1, 1, 256, 256, dtype=torch.float16)
        self.assertTrue(torch.isfinite(lseg.components(z, z, z)[0]))

    def test_both_widths_and_shared_gradients(self):
        for width in (64, 256):
            with self.subTest(width=width), torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                model = train.SpikformerYOLOXDetector(
                    num_classes=2, embed_dims=width, depths=1, num_heads=4,
                    neuron_cfg=dict(type="lif", backend="torch")
                )
                head = lseg.MaskHead(model.backbone)
                self.assertEqual(head.conv[0].in_channels, 3 * width // 4)
                x = torch.randint(0, 2, (1, 2, 2, 64, 64)).float()
                y = torch.tensor([[[0., 32., 32., 24., 24.]]])
                mask = torch.rand(1, 1, 64, 64)
                target = torch.tensor([0]), mask, torch.ones_like(mask)
                out = lseg.training_losses(model, x, y, head, target, 0.2)
                torch.testing.assert_close(out["loss"], out["loss_yolo"] + .2 * out["loss_seg"])
                params = [model.backbone.sps2.conv.weight, model.backbone.sps3.conv.weight,
                          head.conv[0].weight]
                for grad in torch.autograd.grad(out["loss_seg"], params):
                    self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
                self.assertFalse(model.backbone.sps2.lif._forward_hooks)

    def test_cli_and_resume(self):
        self.assertFalse(train.parse_args(["--data-path", "data"]).use_lseg)
        args = train.parse_args(["--data-path", "data", "--use-lseg"])
        args.lseg_signature = ("one",)
        model = train.SpikformerYOLOXDetector(
            num_classes=2, embed_dims=64, depths=1, num_heads=4,
            neuron_cfg=dict(type="lif", backend="torch")
        )
        rng = torch.get_rng_state()
        opt, head = train.build_optimizer(model, args, "cpu")
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(opt.param_groups), 2)
        self.assertTrue(train.restore_lseg({}, args, head))
        ckpt = train.build_checkpoint(model, opt, 0, 1, args, 1., mask_head=head)
        self.assertFalse(any("mask_head" in k for k in ckpt["model"]))
        restored = lseg.MaskHead(model.backbone)
        self.assertFalse(train.restore_lseg(ckpt, args, restored))
        torch.testing.assert_close(head.state_dict(), restored.state_dict())
        args.lambda_seg = 0.
        with self.assertRaises(ValueError):
            train.restore_lseg(ckpt, args, None)
        self.assertIsNone(train.build_optimizer(model, args, "cpu")[1])

    def test_empty_batch_skips_head_and_preserves_detector_loss(self):
        class Detector(torch.nn.Module):
            def forward(self, images, labels):
                return None, {"loss": images.sum()}

        x = torch.ones(1, requires_grad=True)
        head = torch.nn.Linear(1, 1)
        out = lseg.training_losses(Detector(), x, None, head, None, 0.2)
        self.assertEqual(out["seg_rois"], 0)
        self.assertEqual(out["loss_seg"].item(), 0)
        torch.testing.assert_close(out["loss"], out["loss_yolo"])
        out["loss"].backward()
        self.assertIsNone(head.weight.grad)
        self.assertEqual(x.grad.item(), 1)

    def test_configured_caps_and_checkpoint_are_opt_in_for_full_run(self):
        config = Path(__file__).resolve().parents[2] / "configs/spikformer_kaggle_lifv2.py"
        cmd = ["--config", str(config)]
        self.assertFalse(train.parse_args(cmd).resume)
        cmd.extend(["--use-lseg", "--full-data"])
        args = train.parse_args(cmd)
        self.assertTrue(args.use_lseg)
        self.assertIsNone(args.max_train_samples)
        self.assertIsNone(args.max_val_samples)
        self.assertFalse(args.resume)
        args = train.parse_args(cmd + ["--resume", "my_checkpoint.pth"])
        self.assertEqual(args.resume, "my_checkpoint.pth")


if __name__ == "__main__":
    unittest.main()
