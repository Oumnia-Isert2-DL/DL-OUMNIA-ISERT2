"""Loss, parameter groups and epoch schedule for the single V2.1 experiment."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.labels import IGNORE_INDEX
from segmentation.model import VGGUNet


class OptimizedVGGUNet(VGGUNet):
    """Use V1 network tensors with only the encoder BN statistics locked."""

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.encoder.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self


def loss_sums(logits, targets):
    """Return valid-pixel sums. Dice averages present target classes per image.

    Weighting each image's Dice by its valid area gives the same objective
    across microbatch boundaries, including uneven amounts of ignored padding.
    """
    logits = logits.float()
    valid = targets != IGNORE_INDEX
    ce = F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX, reduction="sum")
    labels = F.one_hot(targets.masked_fill(~valid, 0), 3).movedim(-1, 1)
    labels = labels * valid[:, None]
    probs = logits.softmax(1) * valid[:, None]
    area = labels.sum((2, 3))
    present = area > 0
    intersection = (probs * labels).sum((2, 3))
    dice = 1 - (2 * intersection + 1e-6) / (probs.sum((2, 3)) + area + 1e-6)
    per_image = (dice * present).sum(1) / present.sum(1).clamp_min(1)
    return ce, (per_image * area.sum(1)).sum()


def parameter_groups(model, config):
    regions = [
        (f"encoder_{i}", (block,), rate)
        for i, (block, rate) in enumerate(
            zip(model.encoder, config["encoder_peak_rates"], strict=True), 1
        )
    ]
    regions.append(
        ("decoder_head", (model.decoder, model.head), config["learning_rate"])
    )
    groups = []
    for name, roots, peak in regions:
        decay, exempt = [], []
        for root in roots:
            for module in root.modules():
                for key, parameter in module.named_parameters(recurse=False):
                    target = (
                        exempt
                        if key == "bias" or isinstance(module, nn.BatchNorm2d)
                        else decay
                    )
                    target.append(parameter)
        for suffix, params, wd in (
            ("decay", decay, config["weight_decay"]),
            ("no_decay", exempt, 0.0),
        ):
            if params:
                groups.append(
                    dict(
                        name=f"{name}_{suffix}", params=params, lr=peak, weight_decay=wd
                    )
                )
    assigned = [id(p) for group in groups for p in group["params"]]
    if len(set(assigned)) != len(assigned) or set(assigned) != {
        id(p) for p in model.parameters() if p.requires_grad
    }:
        raise ValueError(
            "Every parameter must be trainable and belong to exactly one AdamW group"
        )
    return groups


def lr_fraction(index, config):
    """Zero-based epoch index. Epochs 1, 3 and 40 use 10%, 100% and 1%."""
    warm = config["warmup_epochs"]
    if index < warm:
        start = config["initial_lr_fraction"]
        return start + (1 - start) * index / (warm - 1)
    progress = min(1, (index + 1 - warm) / (config["epochs"] - warm))
    floor = config["final_lr_fraction"]
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2


class Optimization:
    def __init__(self, model, config):
        self.optimizer = torch.optim.AdamW(
            parameter_groups(model, config), foreach=False
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda i: lr_fraction(i, config)
        )
        self.amp = config["amp"] and config["device"] == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.microbatch = config["microbatch_size"]
        self.clip = config["clip_grad_norm"]
        self.records = []

    def state_dict(self):
        return dict(
            adamw=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            records=self.records,
        )

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["adamw"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.records = state["records"]
        if self.scheduler.last_epoch != len(self.records):
            raise ValueError("Saved schedule and epoch history disagree")

    def step(self, model, images, targets):
        """One optimizer update per logical batch, including gradient clipping."""
        pixels = int((targets != IGNORE_INDEX).sum())
        if not pixels:
            return 0.0, 0.0, 0
        device = next(model.parameters()).device
        self.optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(2, device=device)
        for rgb, mask in zip(
            images.split(self.microbatch), targets.split(self.microbatch), strict=True
        ):
            with torch.autocast(device.type, enabled=self.amp):
                logits = model(rgb.to(device))
            ce, dice = loss_sums(logits, mask.to(device))
            loss = (ce + dice) / (2 * pixels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite V2.1 training loss")
            self.scaler.scale(loss).backward()
            totals += torch.stack((ce.detach(), dice.detach()))
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(
            model.parameters(), self.clip, error_if_nonfinite=not self.amp
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return *totals.tolist(), pixels
