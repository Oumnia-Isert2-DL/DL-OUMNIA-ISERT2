"""Streaming valid-pixel loss and validation IoU on the model's device."""

from time import perf_counter

import torch
from torch import nn

from data_pipeline.labels import IGNORE_INDEX

CRITERION = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)


def train_step(model, optimizer, images, masks, timings=None, before_backward=None):
    device = next(model.parameters()).device
    images, masks = images.to(device), masks.to(device)
    valid = int((masks != IGNORE_INDEX).sum())
    if not valid:
        return 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    start = perf_counter()
    logits = model(images)
    forward = perf_counter()
    loss = CRITERION(logits, masks)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    if before_backward is not None:
        before_backward()
    backward = perf_counter()
    loss.backward()
    end = perf_counter()
    optimizer.step()
    if timings is not None:
        timings.update(
            forward_seconds=forward - start,
            backward_seconds=end - backward,
            step_seconds=perf_counter() - start,
        )
    return loss.item() * valid, valid


def train_epoch(model, optimizer, loader):
    model.train()
    total, pixels = 0.0, 0
    for images, masks in loader:
        batch_loss, count = train_step(model, optimizer, images, masks)
        total += batch_loss
        pixels += count
    if not pixels:
        raise ValueError("Training epoch contained no supervised pixels")
    return total / pixels


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    confusion = torch.zeros(3, 3, dtype=torch.int64)
    total = 0.0
    device = next(model.parameters(), confusion).device
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        keep = masks != IGNORE_INDEX
        count = int(keep.sum())
        if count:
            logits = model(images)
            loss = CRITERION(logits, masks)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite validation loss")
            total += loss.item() * count
            codes = 3 * masks[keep] + logits.argmax(1)[keep]
            confusion += torch.bincount(codes.cpu(), minlength=9).reshape(3, 3)
    pixels = int(confusion.sum())
    if not pixels:
        raise ValueError("Validation contained no supervised pixels")
    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    scores = [float(i) / int(u) if u else None for i, u in zip(intersection, union)]
    present = [score for score in scores if score is not None]
    return dict(
        val_loss=total / pixels,
        buildings_iou=scores[0],
        vegetation_iou=scores[1],
        paved_iou=scores[2],
        val_miou=sum(present) / len(present),
    )
