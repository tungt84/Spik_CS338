"""Regression tests for the Spikformer trainer, without external datasets."""

import io
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if any(find_spec(name) is None for name in ("torch", "h5py", "spikingjelly", "tensorboard")):
    raise unittest.SkipTest("Requires the ev-CIVIL training dependencies")

import torch
from torch import nn

from spikformer import train


class TrainerTests(unittest.TestCase):
    def args(self, *flags):
        return train.parse_args(["--data-path", "data", "--workers", "0", *flags])

    def test_config_defaults_and_explicit_overrides(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "config.py"
            config.write_text(
                "CONFIG = dict(batch_size=8, data_path='other', resume='old.pth', "
                "metric_score_thrs=[0.4])",
                encoding="utf-8",
            )
            args = self.args("--config", str(config), "--batch-size", "3", "--no-resume")
        self.assertEqual(args.batch_size, 3)
        self.assertEqual(args.data_path, "data")
        self.assertFalse(args.resume)
        self.assertEqual(args.metric_score_thrs, [0.4])
        self.assertFalse(args.use_lseg)
        self.assertEqual(args.class_names, "class0,class1")
        self.assertEqual(self.args("--class-names", "A,B").class_names, "A,B")

    def test_invalid_options_fail_before_training(self):
        invalid = {
            "--batch-size": "0",
            "--print-freq": "0",
            "--log-every-iters": "0",
            "--dataset": "detrac",
        }
        for flag, value in invalid.items():
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.args(flag, value)

    def test_paired_sampler_resumes_at_the_first_unseen_window(self):
        args = self.args("--use-lseg", "--batch-size", "2")
        device = torch.device("cpu")
        dataset = range(7)
        loader = train.build_data_loader(dataset, args, device, train=True, epoch=3)
        order = list(loader.sampler)
        self.assertCountEqual(order, dataset)
        self.assertEqual(len(loader), 4)

        args.lambda_seg = 0.0
        paired = train.build_data_loader(dataset, args, device, train=True, epoch=3)
        self.assertEqual(list(paired.sampler), order)
        resumed = train.build_data_loader(
            dataset, args, device, train=True, epoch=3, partial={"next_iter": 2}
        )
        self.assertEqual(list(resumed.sampler), order[4:])
        self.assertEqual(len(resumed), 2)
        self.assertEqual(list(loader.sampler), order)

    def test_default_loader_drops_only_incomplete_training_batches(self):
        args = self.args("--batch-size", "2")
        device = torch.device("cpu")
        self.assertEqual(len(train.build_data_loader(range(3), args, device, train=True)), 1)
        self.assertEqual(len(train.build_data_loader(range(3), args, device, train=False)), 2)
        with self.assertRaisesRegex(ValueError, "batch-size"):
            train.build_data_loader(range(1), args, device, train=True)

    def test_tensorboard_and_console_share_the_same_loss_values(self):
        logger = train.utils.MetricLogger()
        losses = {key: torch.tensor(1.0) for key in train.YOLOX_METRICS}
        baseline = train.log_loss_dict(logger, losses)
        self.assertNotIn("loss_seg", baseline)

        losses.update(
            loss=torch.tensor(1.5),
            loss_yolo=torch.tensor(1.0),
            loss_seg=torch.tensor(2.5),
            seg_bce=torch.tensor(2.0),
            seg_dice=torch.tensor(0.5),
            seg_rois=3,
        )
        values = train.log_loss_dict(logger, losses, lr=0.001)
        self.assertEqual(values["loss"], 1.5)
        self.assertEqual(values["seg_rois"], 3)
        self.assertEqual(values["lr"], 0.001)
        self.assertEqual(values, {name: meter.value for name, meter in logger.meters.items()})
        self.assertAlmostEqual(logger.loss.global_avg, 1.25)

    def test_encoder_warm_start_requires_all_or_no_encoder_weights(self):
        model = nn.Module()
        model.backbone = nn.Linear(1, 1)
        model.event_encoder = nn.Linear(1, 1)
        weights = model.state_dict()
        self.assertFalse(train.load_detector_weights(model, weights))
        del weights["event_encoder.weight"]
        with self.assertRaisesRegex(RuntimeError, "partial event_encoder"):
            train.load_detector_weights(model, weights)
        del weights["event_encoder.bias"]
        self.assertTrue(train.load_detector_weights(model, weights))
        del weights["backbone.bias"]
        with self.assertRaisesRegex(RuntimeError, "backbone.bias"):
            train.load_detector_weights(model, weights)

    def test_detector_iteration_checkpoint_keeps_best_map_and_new_lr(self):
        args = self.args()
        model = nn.Linear(1, 1)
        optimizer, head = train.build_optimizer(model, args, "cpu")
        checkpoint = train.build_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=2,
            global_step=9,
            args=args,
            best_val_loss=1.2,
            iter_in_epoch=1,
            best_map50=0.45,
        )
        self.assertNotIn("lseg", checkpoint)
        with TemporaryDirectory() as folder:
            args.resume = str(Path(folder) / "checkpoint_iter_9.pth")
            train.atomic_save(checkpoint, args.resume)
            args.lr *= 2
            state = train.resume_training(args, model, optimizer, None, head)
        self.assertEqual((state.start_epoch, state.global_step), (2, 9))
        self.assertEqual(state.best_map50, 0.45)
        self.assertEqual(optimizer.param_groups[0]["lr"], args.lr)

    def test_evaluation_failure_removes_monitor_hooks(self):
        args = self.args(
            "--model-embed-dims", "64",
            "--model-num-heads", "4",
            "--model-depths", "1",
            "--neuron-backend", "torch",
        )
        device = torch.device("cpu")
        model = train.build_model(args, device)

        def fail(*_args):
            self.assertTrue(any(module._forward_hooks for module in model.modules()))
            raise RuntimeError("interrupted evaluation")

        with patch.object(train, "collect_predictions", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "interrupted evaluation"):
                train.evaluate_detection_metrics(model, [], device, (64, 64), args, 0, ".")
        self.assertFalse(any(module._forward_hooks for module in model.modules()))


if __name__ == "__main__":
    unittest.main()
