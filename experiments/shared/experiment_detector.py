"""Loss extensions for ev-CIVIL, keeping all model and YOLOX code upstream."""
from contextlib import contextmanager

import torch
from torch import nn

from spikformer.model import SpikformerYOLOXDetector
from yolox.head import YOLOXHead


class ObjectnessTransform(nn.Module):
    """Reweight YOLOX's existing unreduced BCE, or compute it for standalone checks."""

    def forward(self, logits, targets, loss=None):
        if loss is None:
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return self.reweight(logits, targets, loss)

    def reweight(self, logits, targets, loss):
        raise NotImplementedError


class MatchedObjectness(ObjectnessTransform):
    """An objective that consumes the foreground mask and GT indices from SimOTA."""

    def __init__(self):
        super().__init__()
        self.matches = {}


class ExperimentHead(YOLOXHead):
    """Delegate detection, assignment and loss reduction to the repository head."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.objectness_loss = None

    @contextmanager
    def use_objectness(self, objective):
        previous = self.objectness_loss
        self.objectness_loss = objective
        try:
            yield objective
        finally:
            self.objectness_loss = previous

    def get_assignments(self, batch_idx, *args, **kwargs):
        assigned = super().get_assignments(batch_idx, *args, **kwargs)
        if isinstance(self.objectness_loss, MatchedObjectness):
            self.objectness_loss.matches[batch_idx] = assigned[1], assigned[3]
        return assigned

    def get_losses(self, x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, dtype):
        args = (x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, dtype)
        objective = self.objectness_loss
        if objective is None:
            return super().get_losses(*args)

        # YOLOX shares a single BCE module across objectness and classification.
        # Match the actual column-4 view, even for one class or no foreground.
        expected = outputs[:, :, 4:5].view(-1, 1)
        calls = 0

        def replace_objectness(_module, inputs, loss):
            nonlocal calls
            logits, targets = inputs
            if not logits.is_set_to(expected):
                return loss
            calls += 1
            return objective(logits, targets, loss)

        with self.bcewithlog_loss.register_forward_hook(replace_objectness):
            result = super().get_losses(*args)
        if calls != 1:
            raise RuntimeError(f"Expected one YOLOX objectness view, observed {calls}")
        return result


class ExperimentDetector(SpikformerYOLOXDetector):
    """Retain the upstream forward, state dict, initial weights and seeded RNG stream."""

    head_type = ExperimentHead

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The repository constructor builds its own head without a head factory.
        with torch.random.fork_rng(devices=[]):
            replacement = self.head_type(num_classes=self.head.num_classes,
                                         in_channels=self.backbone.out_channels,
                                         strides=self.head.strides)
        replacement.load_state_dict(self.head.state_dict())
        self.head = replacement
