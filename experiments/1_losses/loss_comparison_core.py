"""Optional SimOTA-weighted objectness and train-only spike budget for the E00 study."""
from contextlib import contextmanager, nullcontext
import hashlib
import math
import random

import numpy as np
import torch
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

import evcivil_loss_convergence as bench
from lif2_signals import balanced_weights
from experiment_detector import ExperimentDetector, ExperimentHead, MatchedObjectness


def state_hash(state):
    """Hash contents without device, data pointer or serialization-container metadata."""
    h = hashlib.sha256()
    def visit(value):
        if isinstance(value, dict):
            for k in sorted(value, key=str):
                visit(k)
                visit(value[k])
        elif isinstance(value, (tuple, list)):
            for x in value:
                visit(x)
        elif torch.is_tensor(value):
            h.update(str((value.dtype, tuple(value.shape))).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(value).encode())
        h.update(b"\0")
    visit(state)
    return h.hexdigest()


def spike_target(count, size):
    if size <= 0 or not math.isfinite(size) or not math.isfinite(count) or not 0 < count <= size:
        raise ValueError(f"Invalid train spike count {count}/{size}")
    return .8 * (count / size)


def spike_penalty(rate, target, weight=100.):
    return weight * torch.relu(rate - target)


def accumulate(totals):
    if not totals:
        raise ValueError("No backbone LIF outputs")
    counts, sizes = zip(*totals)
    return torch.stack(counts).double().sum(), sum(sizes)


@contextmanager
def activity(model):
    """Hook only LIF outputs in the backbone. Reset counters before each forward."""
    totals, silent = [], []
    def measure(module, inputs, output):
        if module.training:
            totals.append((output.sum(), output.numel()))
            with torch.no_grad():
                units = output.detach().bool().any(dim=(0, 1))
                silent.append((units.numel() - units.sum(), units.numel()))
    hooks = [m.register_forward_hook(measure) for m in model.backbone.modules()
             if isinstance(m, MultiStepLIFNode)]
    try:
        yield totals, silent
    finally:
        for hook in hooks:
            hook.remove()


def matched_weights(priorities, matches, labels):
    """Use each image's GT indices, including after YOLOX's CPU assignment fallback."""
    foreground = torch.zeros_like(labels, dtype=torch.bool).view(len(priorities), -1)
    u = labels.new_full(foreground.shape, -1.)
    for image, (mask, gt) in matches.items():
        mask, gt = mask.to(labels.device), gt.to(labels.device)
        if len(gt) != int(mask.sum()):
            raise ValueError("Invalid SimOTA matching")
        foreground[image] = mask
        u[image, mask] = labels.new_tensor(priorities[image])[gt]
    if not torch.equal(foreground.view_as(labels), labels.bool()):
        raise ValueError("Unmatched foreground positions")
    weights = balanced_weights(u)
    return weights.view_as(labels), weights[foreground], int((u >= 0).sum())


class PositiveBCE(MatchedObjectness):
    def __init__(self, priorities):
        super().__init__()
        self.priorities = priorities

    def reweight(self, logits, targets, loss):
        weights, self.positive, self.eligible = matched_weights(self.priorities, self.matches, targets)
        return loss * weights


class ComparisonHead(ExperimentHead):
    def prioritize(self, labels, priorities):
        if priorities is None:
            return nullcontext()
        if labels is None or len(priorities) != len(labels):
            raise ValueError("Expected priorities in the same batch and GT order as labels")
        return self.use_objectness(PositiveBCE(priorities))

    def forward(self, xin, labels=None, priorities=None):
        self.weight_stats = None
        with self.prioritize(labels, priorities):
            result = super().forward(xin, labels)
            objective = self.objectness_loss
            if isinstance(objective, PositiveBCE):
                self.weight_stats = objective.positive, objective.eligible
            return result


class ComparisonDetector(ExperimentDetector):
    head_type = ComparisonHead

    def __init__(self):
        super().__init__(num_classes=2, embed_dims=64, num_heads=4, depths=1,
                         neuron_cfg=dict(type="lif", backend="torch"))

    def forward(self, x, labels=None, priorities=None):
        with self.head.prioritize(labels, priorities):
            return super().forward(x, labels)


def make_model(seed, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return ComparisonDetector().to(device)


def summarize_weights(batches):
    weights = np.asarray([w for batch in batches for w in batch["weights"]], dtype=float)
    count = len(weights)
    return dict(positive=count, eligible=sum(b["eligible"] for b in batches),
                no_effect_batches=sum(not any(abs(w-1) > 1e-6 for w in b["weights"]) for b in batches),
                changed=int((abs(weights-1) > 1e-6).sum()), delta=float(abs(weights-1).sum()/max(count, 1)),
                at_limit=float((abs(weights-1) >= .5-1e-6).sum()/max(count, 1)),
                q0_10_50_90_100=np.percentile(weights, [0,10,50,90,100]).tolist() if count else [])


def comparable(r, d):
    return min(r, d) >= .05 and abs(r-d) <= .01 + 1e-12


def train_epoch(model, optimizer, train, seed, epoch, arm, target):
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed+epoch-1)).tolist()
    batches = [order[k:k+bench.BATCH] for k in range(0, len(order), bench.BATCH)]
    if any(len(b) != bench.BATCH for b in batches):
        raise ValueError("Incomplete training batch")
    active = epoch > 2
    if active and target is None:
        raise ValueError("Missing frozen train threshold")
    box = next((k for k in ("R","D") if active and k in arm), None)
    stats = torch.zeros(7, dtype=torch.float64, device="cuda")
    total_size = silent_size = 0
    weights = []
    model.train()
    with activity(model) as (totals, silent):
        for step, indices in enumerate(batches):
            images, truth, labels = bench.batch_at(train, indices)
            priorities = [[s[box] for s in t["signals"]] for t in truth] if box else None
            optimizer.zero_grad(set_to_none=True)
            totals.clear()
            silent.clear()
            try:
                _, losses = model(images.cuda(), labels.cuda(), priorities=priorities)
                count, size = accumulate(totals)
                rate = (count / size).float()
                penalty = spike_penalty(rate, target) if active and "S" in arm else rate.new_zeros(())
                loss = losses["loss"] + penalty
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite loss at {seed}/{arm}/{epoch}/{step+1}")
                loss.backward()
                grad = model.backbone.sps1.conv.weight.grad.norm()
                if not bool(torch.isfinite(grad)):
                    raise FloatingPointError(f"Nonfinite backbone gradient at {seed}/{arm}/{epoch}/{step+1}")
                optimizer.step()
                silent_count, n_units = accumulate(silent)
                total_size += size
                silent_size += n_units
                stats += torch.stack((losses["loss"], penalty, count, (penalty>0).float(),
                                      grad, silent_count, losses["conf_loss"])).detach()
                if box:
                    positive, eligible = model.head.weight_stats
                    weights.append(dict(weights=positive.tolist(), eligible=eligible))
            finally:
                functional.reset_net(model)
    detection, pen, n, exceeded, grad, quiet, obj = stats.tolist()
    m = len(batches)
    return dict(batches=batches, train_spikes=int(n), train_elements=total_size, train_firing=n/total_size,
                silent_unit_fraction=quiet/silent_size, detection=detection/m, objectness=obj/m,
                penalty=pen/m, penalized_fraction=exceeded/m, first_layer_grad_norm=grad/m,
                weight_stats=summarize_weights(weights), anchor_batches=weights)
