"""Offline architecture, streaming metric and checkpoint contracts."""

import copy
import json

import pytest
import torch
from torch import nn

from scripts import train
from scripts.train import make_optimizer, restore, save_epoch
from segmentation.engine import train_step, validate
from segmentation.model import VGGUNet


def test_architecture_forward_and_backward():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = VGGUNet(weights=None).train()
    assert model.parameter_counts() == dict(
        total=18555395, encoder=14723136, decoder_head=3832259, trainable=3832259
    )
    assert sum(isinstance(m, nn.Conv2d) for m in model.encoder.modules()) == 13
    assert sum(isinstance(m, nn.MaxPool2d) for m in model.encoder.modules()) == 4
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(
        p.requires_grad
        for module in (model.decoder, model.head)
        for p in module.parameters()
    )
    encoder_stats = {k: v.clone() for k, v in model.encoder.named_buffers()}
    stages, decoded, joins = [], [], []

    def record(shapes):
        def hook(module, inputs, output):
            shapes.append(tuple(output.shape[1:]))

        return hook

    for block in model.encoder:
        block.register_forward_hook(record(stages))
    for block in model.decoder:
        block.register_forward_hook(record(decoded))
        block.convs.register_forward_pre_hook(
            lambda m, args: joins.append(tuple(args[0].shape[1:]))
        )
    logits = model(torch.randn(1, 3, 128, 128))
    assert logits.shape == (1, 3, 128, 128) and logits.device.type == "cpu"
    assert stages == [
        (64, 128, 128),
        (128, 64, 64),
        (256, 32, 32),
        (512, 16, 16),
        (512, 8, 8),
    ]
    assert decoded == [(256, 16, 16), (128, 32, 32), (64, 64, 64), (32, 128, 128)]
    assert joins == [(768, 16, 16), (384, 32, 32), (192, 64, 64), (96, 128, 128)]
    masks = torch.randint(0, 3, (1, 128, 128))
    masks[:, :20] = 255
    loss = nn.CrossEntropyLoss(ignore_index=255)(logits, masks)
    loss.backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    assert all(
        torch.equal(encoder_stats[k], v) for k, v in model.encoder.named_buffers()
    )
    assert all(not m.training for m in model.encoder.modules())
    assert model.decoder.training


def test_stage_selection_and_missing_weights(tmp_path, monkeypatch):
    with torch.device("meta"):
        model = VGGUNet(weights=None, trainable_stages=[5])
    for i, block in enumerate(model.encoder):
        assert all(p.requires_grad == (i == 4) for p in block.parameters())
    monkeypatch.setattr(
        "segmentation.model.weight_path", lambda: tmp_path / "missing.pth"
    )
    with (
        torch.device("meta"),
        pytest.raises(FileNotFoundError, match="Pretrained weights"),
    ):
        VGGUNet()


def test_validation_streaming_and_ignore():
    # Two correct building pixels, one vegetation pixel predicted as building.
    logits = torch.tensor(
        [[[[3.0, 3.0, 3.0, 1.0]], [[0.0, 1.0, 0.0, 2.0]], [[0.0, 0.0, 0.0, 0.0]]]]
    )
    masks = torch.tensor([[[0, 0, 1, 255]]])
    loader = [
        (logits[..., :1], masks[..., :1]),
        (logits[..., 1:], masks[..., 1:]),
        (logits, torch.full_like(masks, 255)),
    ]
    result = validate(nn.Identity(), loader)
    assert result["val_loss"] == pytest.approx(
        nn.CrossEntropyLoss(ignore_index=255)(logits, masks).item()
    )
    assert result["buildings_iou"] == pytest.approx(2 / 3)
    assert result["vegetation_iou"] == 0 and result["paved_iou"] is None
    assert result["val_miou"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="no supervised"):
        validate(nn.Identity(), loader[-1:])


def test_checkpoint_resume_and_ignored_update(tmp_path):
    config = {"learning_rate": 0.001, "weight_decay": 0.01}
    info = {"manifest_sha256_lf": "fixture"}
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3))
    opt = make_optimizer(model, config)
    x = torch.randn(1, 3, 4, 4)
    y = torch.zeros(1, 4, 4, dtype=torch.long)
    train_step(model, opt, x, y)
    before = copy.deepcopy(model.state_dict())
    assert train_step(model, opt, x, torch.full_like(y, 255)) == (0, 0)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(state["step"] == 1 for state in opt.state.values())
    history = [dict(epoch=1, val_miou=0.6)]
    save_epoch(tmp_path, model, opt, config, info, history, 1)
    train_step(model, opt, x, y)
    continued = copy.deepcopy(model.state_dict())
    assert restore(tmp_path, model, opt, config, info) == (history, 1)
    train_step(model, opt, x, y)
    assert all(torch.equal(continued[k], v) for k, v in model.state_dict().items())
    save_epoch(
        tmp_path, model, opt, config, info, history + [dict(epoch=2, val_miou=0.4)], 1
    )
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["epoch"] == 2
    with pytest.raises(ValueError, match="differs"):
        restore(tmp_path, model, opt, config, {})


def test_training_schedule_with_stubbed_epochs(tmp_path, monkeypatch):
    config = json.loads(train.DEFAULT.read_bytes())
    config.update(epochs=3, validate_every=2)
    run = tmp_path / "run"
    splits = {"train": object(), "val": object()}
    epochs, initializations, validations = [], [], []

    def tiny_model(weights, trainable_stages):
        initializations.append(weights)
        return nn.Conv2d(3, 3, 1)

    def stub_validation(model, loader):
        assert loader is splits["val"]
        validations.append(len(epochs))
        return {"val_miou": 1 / len(epochs)}

    monkeypatch.setattr(train, "VGGUNet", tiny_model)
    monkeypatch.setattr(train, "build_dataloaders", lambda *args, **kwargs: splits)
    monkeypatch.setattr(
        train, "set_train_epoch", lambda loaders, epoch: epochs.append(epoch)
    )
    monkeypatch.setattr(train, "train_epoch", lambda model, optimizer, loader: 0.3)
    monkeypatch.setattr(train, "validate", stub_validation)
    with pytest.raises(FileNotFoundError):
        train.fit(config, run, resume=True)
    train.fit(config, run, resume=False)
    train.fit(config, run, resume=True)
    assert initializations == [train.WEIGHTS, None]
    assert epochs == [0, 1, 2] and validations == [2, 3]
    assert torch.load(run / "best.pt", weights_only=True)["epoch"] == 2
    assert len((run / "history.csv").read_text().splitlines()) == 4
