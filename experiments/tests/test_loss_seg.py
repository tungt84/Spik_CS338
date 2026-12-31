"""The reusable loss and head need only PyTorch. No detector or dataset imports."""

import math
import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires PyTorch")

import torch
from torch.nn import functional as F

from loss_seg import SegmentationHead, SegmentationLoss


class SegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_per_roi_and_reductions(self):
        z = torch.zeros(2, 1, 1, 3)
        target = torch.tensor([[[[1., 0., 0.]]], [[[.2, .5, .2]]]])
        valid = torch.tensor([[[[True, False, False]]], [[[True, True, True]]]])
        terms = SegmentationLoss(dice_weight=0.5, reduction="none")
        total, bce, dice = terms(z, target, valid, return_components=True)
        expected = 1 - torch.tensor([(1 + 1e-6)/(1.5 + 1e-6), (.9 + 1e-6)/(2.4 + 1e-6)])
        torch.testing.assert_close(bce, torch.full((2,), math.log(2)))
        torch.testing.assert_close(dice, expected)
        torch.testing.assert_close(total, bce + 0.5 * expected)
        for mode in ("mean", "sum"):
            reduced = SegmentationLoss(0.5, reduction=mode)(z, target, valid)
            torch.testing.assert_close(reduced, getattr(total, mode)())

    def test_overlapping_rois_accumulate_on_their_own_image(self):
        z = torch.randn(2, 1, 4, 6, requires_grad=True)
        image_ids = torch.tensor([1, 1])
        target = torch.rand_like(z)
        valid = torch.ones_like(z)
        valid[0, :, :, :2] = 0
        valid[1, :, :, 4:] = 0
        criterion = SegmentationLoss()
        loss = criterion(z, target, valid, image_ids=image_ids)
        reference = torch.stack([
            criterion(z[1:], t[None], v[None]) for t, v in zip(target, valid)
        ]).mean()
        torch.testing.assert_close(loss, reference)
        grad = torch.autograd.grad(loss, z)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(reference, z)[0])
        self.assertTrue((grad[0] == 0).all())
        self.assertGreater(grad[1].abs().sum().item(), 0)

    def test_empty_and_fully_ignored_targets(self):
        z = torch.randn(2, 1, 3, 3, requires_grad=True)
        empty = torch.empty(0, dtype=torch.long)
        loss = SegmentationLoss()(z, z[:0], image_ids=empty)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue((z.grad == 0).all())
        ignored = SegmentationLoss()(z, torch.ones_like(z), torch.zeros_like(z))
        self.assertEqual(ignored.item(), 0)
        self.assertEqual(SegmentationLoss(reduction="none")(z[:0], z[:0]).shape, (0,))

    def test_tensor_only_api_and_invalid_inputs(self):
        z = torch.randn(2, 1, 3, 4, dtype=torch.double, requires_grad=True)
        target = torch.rand_like(z)
        torch.testing.assert_close(SegmentationLoss()(z, target),
                                   SegmentationLoss()(z, target, torch.ones_like(z)))
        self.assertTrue(torch.autograd.gradcheck(SegmentationLoss(), (z, target)))
        with self.assertRaises(ValueError):
            SegmentationLoss()(z, target[:1])
        with self.assertRaises(ValueError):
            SegmentationLoss()(z, target, image_ids=torch.tensor([0., 1.]))
        with self.assertRaises((IndexError, RuntimeError)):
            SegmentationLoss()(z, target, image_ids=torch.tensor([-1, 0]))
        with self.assertRaises(ValueError):
            SegmentationLoss(reduction="average")
        with self.assertRaises(ValueError):
            SegmentationLoss(dice_weight=-1)

    def test_ignored_pixels_and_empty_rois_do_not_change_the_mean_or_gradient(self):
        logits = torch.tensor([0.5, math.nan, 0.2, 0.3]).reshape(2, 1, 1, 2).requires_grad_()
        mask = torch.tensor([1.0, math.nan, math.nan, 0.0]).reshape_as(logits)
        valid = torch.tensor([1, 0, 0, 0]).reshape_as(logits)
        expected = SegmentationLoss()(
            logits[:1, :, :, :1], mask[:1, :, :, :1], return_components=True
        )
        for mode in ("mean", "sum", "none"):
            with self.subTest(reduction=mode):
                terms = SegmentationLoss(reduction=mode)(
                    logits, mask, valid, return_components=True
                )
                for actual, reference in zip(terms, expected):
                    if mode == "none":
                        self.assertEqual(actual[1].item(), 0)
                        actual = actual[0]
                    torch.testing.assert_close(actual, reference)
                grad = torch.autograd.grad(terms[0].sum(), logits)[0]
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue((grad[valid == 0] == 0).all())
                self.assertNotEqual(grad[valid == 1].item(), 0)

    def test_head_accepts_generic_channels_and_non_square_features(self):
        head = SegmentationHead(in_channels=(5, 7))
        fine = torch.randn(2, 5, 10, 14, requires_grad=True)
        coarse = torch.randn(2, 7, 5, 7, requires_grad=True)
        ids = torch.tensor([1, 0, 1])
        mask = torch.rand(3, 1, 20, 28)
        logits, losses = head((fine, coarse), (ids, mask, None))
        self.assertEqual(logits.shape, (2, 1, 20, 28))
        self.assertEqual(losses["num_rois"], 3)
        torch.testing.assert_close(losses["loss"], SegmentationLoss()(logits[ids], mask))
        losses["loss"].backward()
        for p in (fine, coarse, *head.parameters()):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        predicted, unused = head((fine, coarse))
        torch.testing.assert_close(predicted, logits)
        self.assertIsNone(unused)
        with self.assertRaises(ValueError):
            head((fine, coarse[..., :-1]))

    def test_fixed_resize_matches_bilinear_gradient(self):
        from loss_seg.head import FixedResize

        x = torch.randn(2, 3, 5, 7, dtype=torch.double, requires_grad=True)
        actual = FixedResize.apply(x)
        expected = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0],
                                   torch.autograd.grad(expected, x, grad)[0])


if __name__ == "__main__":
    unittest.main()
