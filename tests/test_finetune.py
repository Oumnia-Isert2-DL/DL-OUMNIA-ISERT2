import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
import torch

from scripts import finetune as ft
from segmentation.evaluation import V1_SHA256, load_best
from segmentation.model import VGGUNet


def configuration():
    return dict(
        json.loads(ft.DEFAULT.read_bytes()),
        device="cpu",
        epochs=6,
        early_stopping_patience=2,
        scheduler_patience=0,
    )


def test_full_unfreeze_step_and_validation_modes():
    cfg = configuration()
    model = ft.prepare(cfg, resume=True)
    report = ft.parameter_report(model)
    assert (
        report["trainable_encoder"],
        report["trainable_decoder_head"],
        report["frozen"],
    ) == (14723136, 3832259, 0)
    assert all(p.requires_grad for p in model.parameters())
    state = ft.Optimization(model, cfg)
    groups = state.optimizer.param_groups
    assert [g["lr"] for g in groups] == [1e-5, 1e-4]
    params = [id(p) for g in groups for p in g["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert not state.scaler.is_enabled()
    bn = next(m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    tracked = bn.num_batches_tracked.item()
    first = next(model.encoder.parameters())
    before = first.detach().clone()
    inputs = torch.randn(1, 3, 128, 128)
    labels = torch.randint(0, 3, (1, 128, 128))
    labels[:, :10] = 255
    assert state.step(model, inputs, labels)[1] == 118 * 128
    assert first.grad.abs().sum() > 0 and not torch.equal(first, before)
    assert bn.num_batches_tracked == tracked + 1
    with torch.inference_mode():
        assert model.eval()(inputs).shape == (1, 3, 128, 128)
    assert not bn.training and bn.num_batches_tracked == tracked + 1
    assert model.train().encoder.training


def test_initialization_copies_whole_source_without_optimizer(monkeypatch):
    cfg = configuration()
    donor = VGGUNet(weights=None)
    with torch.no_grad():
        next(donor.encoder.parameters()).fill_(0.007)
        donor.head.bias.fill_(1.234)
    monkeypatch.setattr(ft, "load_best", lambda *args: (donor, {}))
    model = ft.prepare(cfg)
    assert all(
        torch.equal(v, model.state_dict()[k]) for k, v in donor.state_dict().items()
    )
    assert not ft.Optimization(model, cfg).optimizer.state


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 4, 1)
        self.decoder = torch.nn.Conv2d(4, 4, 1)
        self.head = torch.nn.Conv2d(4, 3, 1)

    def forward(self, x):
        return self.head(self.decoder(self.encoder(x)))


@pytest.mark.parametrize("improvement", [True, False])
def test_v2_resume_fallback_and_early_stop(tmp_path, monkeypatch, improvement):
    cfg = configuration()
    run = tmp_path / ft.EXPERIMENT
    batch = (torch.randn(1, 3, 8, 8), torch.zeros(1, 8, 8, dtype=torch.long))
    monkeypatch.setattr(ft, "prepare", lambda *a, **kw: Tiny())
    monkeypatch.setattr(ft, "loaders", lambda *a: {"train": [batch], "val": []})
    scores = iter([0.7, 0.8 if improvement else 0.6, 0.5, 0.4])
    monkeypatch.setattr(ft, "validate", lambda *a: {"val_miou": next(scores)})

    def interrupt(_, epoch):
        if epoch == 1:
            raise InterruptedError

    monkeypatch.setattr(ft, "set_train_epoch", interrupt)
    with pytest.raises(InterruptedError):
        ft.fit(cfg, run)
    monkeypatch.setattr(ft, "set_train_epoch", lambda *a: None)
    ft.fit(cfg, run, resume=True)
    expected = 1 if improvement else 0
    best = torch.load(run / "best.pt", weights_only=True)
    latest = torch.load(run / "latest.pt", weights_only=True)
    assert best["epoch"] == expected and latest["epoch"] == expected + 2
    restored = latest["optimizer"]
    assert restored["stale"] == 2 and len(restored["lr_history"]) == latest["epoch"]
    assert restored["scheduler"]["last_epoch"] == latest["epoch"]
    assert next(iter(restored["adamw"]["state"].values()))["step"] == latest["epoch"]
    assert (
        "scaler" in restored
        and best["provenance"]["parent_checkpoint_sha256"] == V1_SHA256
    )
    assert (
        json.loads((run / "validation_summary.json").read_bytes())["best_epoch"]
        == expected
    )


@pytest.mark.parametrize(("release", "experiment"), [("v2", ft.EXPERIMENT), ("v2.1", "vgg16bn-finetune-v21")])
def test_v2_selected_checkpoint_for_inference(tmp_path, monkeypatch, release, experiment):
    import segmentation.evaluation as ev

    class Diagnostic(Tiny):
        def parameter_counts(self):
            return {"total": 18555395}

    monkeypatch.setattr(ev, "VGGUNet", lambda **kw: Diagnostic())
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    state = dict(
        epoch=0,
        best_epoch=0,
        model=Diagnostic().state_dict(),
        history=[dict(val_miou=0.7)],
        provenance=dict(
            experiment=experiment,
            model="VGG16BN-UNet-v1",
            parent_checkpoint_sha256=V1_SHA256,
            manifest_sha256_lf=hashlib.sha256(b"{}").hexdigest(),
        ),
    )
    checkpoint = tmp_path / "best.pt"
    torch.save(state, checkpoint)
    model, info = load_best(checkpoint, manifest, release=release)
    assert info["epoch"] == 0 and not model.training
    with pytest.raises(ValueError, match="epoch-15"):
        load_best(checkpoint, manifest)
    checkpoint.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="LFS pointer"):
        load_best(checkpoint, manifest)


def test_colab_v2_overlay_matches_local_files():
    import ast

    nb = json.loads(Path("notebooks/train_finetune_colab.ipynb").read_bytes())
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in sources:
        compile(src, "v2 notebook", "exec")
    checkout = ast.parse(next(src for src in sources if "def retrieve()" in src))
    assignment = next(
        n
        for n in checkout.body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "payload"
    )
    payload = base64.b64decode(ast.literal_eval(assignment.value.args[0]))
    assert hashlib.sha256(payload).hexdigest() in ast.unparse(checkout)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert "scripts/finetune.py" in z.namelist()
        # V2 is immutable so an existing run can resume with its original bundle.
        assert hashlib.sha256(payload).hexdigest() == "59f217909c4f34c0ea098e58dac04f4be3ec58f23b43aeba75c10b9332ec74c1"
        for name in set(z.namelist()) - {"segmentation/evaluation.py"}:
            assert z.read(name) == Path(name).read_text(encoding="utf-8").encode()

def test_benchmark_selection_and_oom_leave_config_intact(monkeypatch):
    import copy

    cfg = dict(configuration(), device="cuda", benchmark_batches=[8, 16, 32, 64])
    original = copy.deepcopy(cfg)
    measured = []

    def trial(candidate):
        size = candidate["batch_size"]
        measured.append(size)
        if size == 32:
            raise torch.cuda.OutOfMemoryError("synthetic benchmark limit")
        return dict(batch_size=size, safe=True, images_per_second=20.0 if size == 16 else 10.0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "offline harness")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(ft, "trial", trial)
    result = ft.benchmark(cfg)
    assert cfg == original and measured == [8, 16, 32]
    assert result["selected"] == 16 and result["trials"][-1]["oom"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fp16 gradient scaling")
def test_v2_cuda_amp_step_and_scaler_restore():
    cfg = dict(configuration(), device="cuda")
    model = ft.prepare(cfg, resume=True)
    state = ft.Optimization(model, cfg)
    first = next(model.encoder.parameters())
    before = first.detach().clone()
    images = torch.randn(1, 3, 128, 128)
    masks = torch.randint(0, 3, (1, 128, 128))
    assert state.scaler.is_enabled()
    # Dynamic scaling may skip an overflowing initial step while finding its range.
    for _ in range(12):
        state.step(model, images, masks)
        if not torch.equal(first, before):
            break
    assert not torch.equal(first, before)
    resumed = ft.Optimization(model, cfg)
    resumed.load_state_dict(state.state_dict())
    assert resumed.scaler.state_dict() == state.scaler.state_dict()
