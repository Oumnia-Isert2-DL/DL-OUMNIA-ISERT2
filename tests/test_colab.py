"""Offline regression checks for the Google Colab workflow."""

import ast
import hashlib
import io
import json
import zipfile

import pytest
import torch

from scripts import train
from scripts.colab_benchmark import recommendation
from scripts.colab_data import PNG, verify_png, zip_members
from segmentation.engine import train_step, validate


def test_cuda_request_fails_on_cpu(monkeypatch):
    config = json.loads(train.DEFAULT.read_bytes())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        train.configure(dict(config, device="cuda"))


def test_verified_checkpoint_transfer(tmp_path, monkeypatch):
    src, dst = tmp_path / "source", tmp_path / "destination"
    src.write_bytes(b"complete-state")
    train.verified_copy(src, dst)
    assert dst.read_bytes() == src.read_bytes()
    src.write_bytes(b"new-state")
    monkeypatch.setattr(train.shutil, "copyfileobj", lambda *a, **kw: None)
    with pytest.raises(OSError, match="verification"):
        train.verified_copy(src, dst)
    assert dst.read_bytes() == b"complete-state"


def test_staged_checkpoint_round_trip(tmp_path):
    config = dict(json.loads(train.DEFAULT.read_bytes()), verify_checkpoint_copy=True)
    model = torch.nn.Conv2d(3, 3, 1)
    optimizer = train.make_optimizer(model, config)
    images = torch.randn(1, 3, 4, 4)
    targets = torch.zeros((1, 4, 4), dtype=torch.long)
    train_step(model, optimizer, images, targets)
    saved = model.weight.detach().clone()
    history = [dict(epoch=1, val_miou=0.3)]
    train.save_epoch(tmp_path, model, optimizer, config, {}, history, 1)
    assert (tmp_path / "latest.pt").read_bytes() == (tmp_path / "best.pt").read_bytes()
    train_step(model, optimizer, images, targets)
    assert train.restore(tmp_path, model, optimizer, config, {}) == (history, 1)
    assert torch.equal(model.weight, saved)
    assert optimizer.state[model.weight]["step"] == 1


@pytest.mark.parametrize(
    "problem", ["../outside", "/outside", "a/b/c.png", "other/img_dir/train/x.png"]
)
def test_archive_rejects_unsafe_extra_or_duplicate(problem):
    data = io.BytesIO()
    name = "img_dir/train/x.png"
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("nested/Potsdam_Dataset/potsdamRGB/" + name, PNG)
        z.writestr(problem, b"bad")
    with zipfile.ZipFile(data) as z, pytest.raises(ValueError):
        zip_members(z, {name})


def test_png_pointer_and_digest_checks():
    digest = hashlib.sha256(PNG).hexdigest()
    verify_png(io.BytesIO(PNG), "fixture", digest)
    for value in (b"version https://git-lfs.github.com/spec/v1", PNG + b"x"):
        with pytest.raises(ValueError):
            verify_png(io.BytesIO(value), "fixture", digest)


def test_recommend_measured_batch_and_validation_interval():
    rows = [
        dict(batch_size=b, train_epoch_s=t, full_val_s=80)
        for b, t in [(1, 110), (2, 89), (4, 85)]
    ]
    assert recommendation(rows) == (rows[1], 3)


def test_notebook_compiles_with_manual_launches(training_cells, cell_defining):
    # Inspect calls evaluated by Run All, excluding deferred function bodies.
    class SetupCalls(ast.NodeVisitor):
        def __init__(self):
            self.calls = []

        def visit_FunctionDef(self, node):
            pass

        def visit_Call(self, node):
            self.calls.append(node)
            self.generic_visit(node)

    setup = SetupCalls()
    for tree in training_cells:
        setup.visit(tree)
    registrations = []
    for call in setup.calls:
        name = ast.unparse(call.func)
        assert name not in {"start_new", "resume_saved", "launch_training", "fit", "train.fit"}
        if name == "launch_button":
            label, callback = call.args
            registrations.append((ast.literal_eval(label), callback.id))
    assert sorted(registrations) == sorted([
        ("Start new GPU training", "start_new"), ("Resume saved GPU training", "resume_saved")
    ])
    buttons = cell_defining("launch_button")
    # Exercise the registration with a stand-in for the frontend click event.
    from unittest.mock import MagicMock

    button, action = MagicMock(), MagicMock()
    widgets = MagicMock()
    widgets.Button.return_value = button
    namespace = {"widgets": widgets, "display": MagicMock()}
    helper = next(n for n in buttons.body if isinstance(n, ast.FunctionDef) and n.name == "launch_button")
    exec(compile(ast.Module([helper], []), "button", "exec"), namespace)
    namespace["launch_button"]("Start", action)
    action.assert_not_called()
    button.on_click.assert_called_once()
    button.on_click.call_args.args[0](button)
    action.assert_called_once_with()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_step_validation_and_resume(tmp_path):
    config = dict(
        json.loads(train.DEFAULT.read_bytes()),
        device="cuda",
        verify_checkpoint_copy=True,
    )
    train.configure(config)
    model = torch.nn.Conv2d(3, 3, 1).cuda()
    optimizer = train.make_optimizer(model, config)
    cpu_inputs = torch.randn(1, 3, 4, 4)
    targets = torch.zeros(1, 4, 4, dtype=torch.long)
    targets[:, 0] = 255
    assert train_step(model, optimizer, cpu_inputs, targets)[1] == 12
    row = dict(epoch=1, **validate(model, [(cpu_inputs, targets)]))
    train.save_epoch(tmp_path, model, optimizer, config, {}, [row], 1)
    expected_rng = torch.rand(3, device="cuda")
    train.restore(tmp_path, model, optimizer, config, {})
    assert torch.equal(torch.rand(3, device="cuda"), expected_rng)
    assert optimizer.state[model.weight]["exp_avg"].is_cuda
