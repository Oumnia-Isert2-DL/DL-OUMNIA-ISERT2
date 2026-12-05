"""V2.1 policy and restart tests use only synthetic samples and temporary runs."""

import ast
import asyncio
import base64
import copy
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from filelock import FileLock
from torch import nn

from scripts import optimized_finetune as ft
from segmentation.optimized import Optimization, loss_sums, lr_fraction


def config(**changes):
    return dict(json.loads(ft.DEFAULT.read_bytes()), device="cpu") | changes


def test_network_modes_and_adamw_membership():
    cfg = config()
    model = ft.prepare(cfg, resume=True)
    assert ft.parameter_report(model)["trainable"] == 18555395
    assert all(p.requires_grad for p in model.parameters())
    model.eval().train()
    norms = [m for m in model.encoder.modules() if isinstance(m, nn.BatchNorm2d)]
    running = [m.running_mean.clone() for m in norms]
    assert all(
        not m.training and m.weight.requires_grad and m.bias.requires_grad
        for m in norms
    )
    assert all(m.training for m in model.encoder.modules() if isinstance(m, nn.Conv2d))
    decoder_bn = next(
        m for m in model.decoder.modules() if isinstance(m, nn.BatchNorm2d)
    )
    assert decoder_bn.training
    state = Optimization(model, cfg)
    assert not state.optimizer.state
    groups = state.optimizer.param_groups
    peaks = [1e-6, 2e-6, 4e-6, 8e-6, 1e-5, 3e-5]
    assigned = {}
    for group in groups:
        for p in group["params"]:
            assert id(p) not in assigned
            assigned[id(p)] = group
    assert len(assigned) == len(list(model.parameters())) and len(groups) == 12
    for name, module in model.named_modules():
        for key, p in module.named_parameters(recurse=False):
            group = assigned[id(p)]
            stage = int(name.split(".")[1]) if name.startswith("encoder.") else 5
            assert group["initial_lr"] == peaks[stage]
            assert group["weight_decay"] == (
                0 if key == "bias" or isinstance(module, nn.BatchNorm2d) else 0.001
            )
    state.step(model, torch.randn(2, 3, 32, 32), torch.randint(3, (2, 32, 32)))
    assert decoder_bn.num_batches_tracked == 1
    assert all(
        torch.equal(m.running_mean, old) and m.num_batches_tracked == 0
        for m, old in zip(norms, running)
    )
    assert all(m.weight.grad is not None for m in norms)


def test_loss_mask_missing_classes_and_microbatch_additivity():
    logits = torch.zeros(2, 3, 2, 2, requires_grad=True)
    y = torch.tensor([[[0, 0], [255, 255]], [[2, 2], [2, 255]]])
    ce, dice = loss_sums(logits, y)
    assert ce.item() / 5 == pytest.approx(torch.log(torch.tensor(3.0)).item())
    assert dice.item() / 5 == pytest.approx(0.5, abs=1e-6)
    halves = [loss_sums(x, t) for x, t in zip(logits.split(1), y.split(1))]
    assert torch.allclose(dice, halves[0][1] + halves[1][1])
    (ce + dice).backward()
    assert logits.grad.movedim(1, -1)[y == 255].count_nonzero() == 0
    ignored = torch.full_like(y, 255)
    ce, dice = loss_sums(logits.half(), ignored)
    assert ce.dtype == dice.dtype == torch.float32 and ce.item() == dice.item() == 0.0
    assert torch.autograd.grad(ce + dice, logits)[0].count_nonzero() == 0


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([nn.Conv2d(3, 3, 1) for _ in range(5)])
        self.decoder = nn.Conv2d(3, 3, 1)
        self.head = nn.Conv2d(3, 3, 1)
        self.released_validation_miou = 0.79

    def forward(self, x):
        for block in self.encoder:
            x = block(x)
        return self.head(self.decoder(x))


def test_accumulation_and_epoch_schedule():
    cfg = config()
    torch.manual_seed(42)
    full = Tiny()
    micro = copy.deepcopy(full)
    a = Optimization(full, cfg)
    b = Optimization(micro, dict(cfg, microbatch_size=2))
    x, y = torch.randn(8, 3, 4, 4), torch.randint(3, (8, 4, 4))
    y[:2] = 255
    assert a.step(full, x, y) == pytest.approx(b.step(micro, x, y), rel=1e-6)
    for p, q in zip(full.parameters(), micro.parameters()):
        torch.testing.assert_close(p, q)
    curve = [lr_fraction(i, cfg) for i in range(40)]
    assert curve[:3] == pytest.approx([0.1, 0.55, 1.0])
    assert curve[39] == pytest.approx(0.01) and curve[20] == pytest.approx(
        0.526, abs=0.003
    )
    assert all(a > b for a, b in zip(curve[2:-1], curve[3:]))


@pytest.mark.parametrize("winner", [0, 8])
def test_all_epochs_and_interrupted_resume(tmp_path, monkeypatch, winner):
    cfg = config()
    ctx = {"epoch": 0, "interrupt": False}
    request = tmp_path / "launch.stop"
    pause_epoch = 8 if winner else 9
    batch = torch.ones(2, 3, 2, 2), torch.zeros(2, 2, 2, dtype=torch.long)

    def prepare(*args):
        torch.manual_seed(42)
        model = Tiny()
        model.decoder = nn.Sequential(model.decoder, nn.Dropout2d(.25))
        return model

    def set_epoch(data, index):
        ctx["epoch"] = index + 1
        if ctx["interrupt"] and index == 2:
            raise InterruptedError

    def measure(model, loader, **kwargs):
        epoch = ctx["epoch"]
        if ctx.get("pause") and epoch == pause_epoch and kwargs.get("scenes"):
            request.touch()
        score = (
            0.78 if epoch == 0 else (0.81 if winner else 0.785) if epoch == 8 else 0.6
        )
        return dict(
            iou=dict(buildings=0.1, vegetation=0.2, paved=0.3),
            miou=score,
            per_scene={"scene": {"miou": score}},
            loss=0.4,
            ce=0.5,
            dice=0.3,
        )

    monkeypatch.setattr(ft, "prepare", prepare)
    monkeypatch.setattr(ft, "set_train_epoch", set_epoch)
    monkeypatch.setattr(
        ft, "loaders", lambda cfg: {"train": [batch], "val": [], "monitor": []}
    )
    monkeypatch.setattr(ft, "measure", measure)
    monkeypatch.setattr(ft, "plot", lambda *args: None)
    monkeypatch.setattr(ft, "provenance", lambda cfg: {})
    uninterrupted = tmp_path / "reference" / ft.EXPERIMENT
    interrupted = tmp_path / "resume" / ft.EXPERIMENT
    ft.fit(cfg, uninterrupted)
    ctx.update(epoch=0, interrupt=True)
    with pytest.raises(InterruptedError):
        ft.fit(cfg, interrupted)
    ctx.update(interrupt=False, pause=True)
    ft.fit(cfg, interrupted, resume=True, stop_file=request)
    with FileLock(interrupted / ".training.lock", timeout=0):
        assert request.is_file()
        partial = torch.load(interrupted / "latest.pt", weights_only=True)
        assert partial["epoch"] == partial["optimizer"]["scheduler"]["last_epoch"] == pause_epoch
        assert [r["epoch"] for r in partial["history"]] == list(range(1, pause_epoch + 1))
        assert len((interrupted / "history.csv").read_text().splitlines()) == pause_epoch + 1
        assert len(json.loads((interrupted / "epoch_metrics.json").read_bytes())) == pause_epoch
        assert json.loads((interrupted / "validation_summary.json").read_bytes())["completed_epochs"] == pause_epoch
        assert torch.load(interrupted / "best.pt", weights_only=True)["epoch"] == winner
        assert torch.load(interrupted / "best_finetuned.pt", weights_only=True)["epoch"] == 8
    ctx["pause"] = False
    ft.fit(cfg, interrupted, resume=True, stop_file=tmp_path / "next-launch.stop")

    def load(folder, name):
        return torch.load(folder / name, weights_only=True)

    state = load(interrupted, "latest.pt")
    ref = load(uninterrupted, "latest.pt")
    assert state["epoch"] == 40 and state["best_epoch"] == winner
    assert load(interrupted, "best.pt")["epoch"] == winner
    assert load(interrupted, "initial.pt")["epoch"] == 0
    assert load(interrupted, "best_finetuned.pt")["epoch"] == 8
    assert state["optimizer"]["scheduler"] == ref["optimizer"]["scheduler"]
    assert state["optimizer"]["scheduler"]["last_epoch"] == 40
    assert state["optimizer"]["scaler"] == ref["optimizer"]["scaler"]
    assert torch.equal(state["torch_rng"], ref["torch_rng"])
    for k, v in state["model"].items():
        assert torch.equal(v, ref["model"][k])
    for k, v in state["optimizer"]["adamw"]["state"].items():
        assert all(
            torch.equal(t, ref["optimizer"]["adamw"]["state"][k][name])
            for name, t in v.items()
        )
    records = state["optimizer"]["records"]
    assert len(records) == 40 and records[-1]["learning_rates"][
        "encoder_1_decay"
    ] == pytest.approx(1e-8)
    assert [r["learning_rates"] for r in records] == [
        r["learning_rates"] for r in ref["optimizer"]["records"]
    ]
    summary = json.loads((interrupted / "validation_summary.json").read_bytes())
    assert summary["completed_epochs"] == 40 and summary["exceeded_initial"] == bool(
        winner
    )
    assert summary["selected_per_scene"]["scene"]["miou"] == (0.81 if winner else 0.78)
    with pytest.raises(FileExistsError):
        ft.fit(cfg, interrupted)


def test_memory_guard_only_reduces(monkeypatch):
    sizes = []

    def probe(cfg):
        sizes.append(cfg["microbatch_size"])
        if sizes[-1] == 32:
            raise torch.cuda.OutOfMemoryError
        return {"safe": sizes[-1] <= 8}

    monkeypatch.setattr(ft, "probe", probe)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "synthetic")
    result = ft.benchmark(config(device="cuda"))
    assert (
        sizes == [32, 16, 8]
        and result["accumulation_steps"] == 4
        and result["selected"] == 8
    )


def test_colab_integration():
    def cells(name):
        nb = json.loads(Path(f"notebooks/{name}.ipynb").read_bytes())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(cell, name, "exec")
        return "\n".join(code)

    code = cells("train_optimized_colab")
    assert (
        'button("start")' in code
        and 'button("resume")' in code
        and "scripts.optimized_finetune" in code
    )
    node = next(
        n
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "payload"
    )
    payload = base64.b64decode(ast.literal_eval(node.value.args[0]))
    assert hashlib.sha256(payload).hexdigest() in code
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert {"scripts/optimized_finetune.py", "configs/finetune_v21.json"} <= set(
            z.namelist()
        )
        for name in z.namelist():
            assert z.read(name) == Path(name).read_text(encoding="utf-8").encode()
    assert "v2.1" in cells("test_visualization")
    assert 'summary["completed_epochs"] != 40' in cells("test_colab")


def test_staging_never_opens_test_members(tmp_path, monkeypatch):
    from scripts import optimized_data as stage
    from scripts.colab_data import PNG

    records, expected = [], {}
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for i, part in enumerate(("train", "val", "test", "excluded")):
            record = {"partition": part}
            for role, folder in (("image", "img_dir"), ("mask", "ann_dir")):
                name = f"{folder}/train/{i}.png"
                record[role] = name
                content = PNG + name.encode()
                expected[name] = hashlib.sha256(content).hexdigest()
                z.writestr("potsdamRGB/" + name, content)
            records.append(record)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": records}))
    monkeypatch.setattr(stage, "source_contract", lambda *a: (expected, "fingerprint"))
    opened = []
    orig = zipfile.ZipFile.open

    def capture(z, member, *args, **kw):
        opened.append(member.filename.removeprefix("potsdamRGB/"))
        return orig(z, member, *args, **kw)

    monkeypatch.setattr(zipfile.ZipFile, "open", capture)
    root = tmp_path / "dataset"
    assert stage.stage_training(archive, root, manifest, None) == "fingerprint"
    wanted = {r[k] for r in records[:2] for k in ("image", "mask")}
    assert (
        set(opened)
        == wanted
        == {p.relative_to(root).as_posix() for p in root.rglob("*.png")}
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for V2.1 AMP accumulation"
)
def test_cuda_amp_accumulation_and_bn():
    cfg = config(device="cuda", microbatch_size=1)
    model = ft.prepare(cfg, resume=True)
    state = Optimization(model, cfg)
    before = model.head.weight.detach().clone()
    rgb, mask = torch.randn(2, 3, 128, 128), torch.randint(3, (2, 128, 128))
    mask[:, :9] = 255
    for _ in range(12):
        _, _, n = state.step(model, rgb, mask)
        if state.optimizer.state:
            break
    assert n == 2 * 119 * 128 and not torch.equal(before, model.head.weight)
    assert state.scaler.is_enabled()


def test_manual_controls_stay_responsive_and_scope_stop_to_launch(tmp_path, monkeypatch):
    import IPython.display

    nb = json.loads(Path("notebooks/train_optimized_colab.ipynb").read_bytes())
    cell = "".join(next(c for c in nb["cells"] if c["id"] == "manual")["source"])
    modules = tmp_path / "scripts"
    modules.mkdir()
    (modules / "__init__.py").touch()
    (modules / "optimized_finetune.py").write_text("""import sys, time
from pathlib import Path
request = Path(sys.argv[sys.argv.index('--stop-file') + 1])
Path(sys.argv[1] + '.started').write_text(str(request))
if sys.argv[1] == 'start':
    for _ in range(500):
        if request.exists():
            break
        time.sleep(.01)
    else:
        sys.exit(1)
elif request.exists():
    sys.exit(2)
print('finished ' + sys.argv[1])
""")
    def button(**kwargs):
        return Mock(disabled=kwargs.get("disabled", False), description=kwargs["description"])

    output = Mock()
    widgets = SimpleNamespace(Button=button, Layout=dict, HBox=list, VBox=list, Output=lambda: output)
    monkeypatch.setitem(sys.modules, "ipywidgets", widgets)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    config_file = tmp_path / "config.json"
    saved = dict(benchmark=True, dataset_fingerprint="data", source_revision="pinned",
                 integration_sha256="8e661005ad556aa80268e03c1166c68eeed44c9641deffda017e9d0f24079683")
    config_file.write_text(json.dumps(saved))
    ns = dict(repo=tmp_path, run=tmp_path, sys=sys, json=json, config_file=config_file,
              cfg=saved, revision="pinned", bundle_digest="updated")
    exec(cell, ns)
    controls = ns["v21_controls"]
    (start, resume, stop), _ = controls

    def click(widget):
        widget.on_click.call_args.args[0](widget)

    async def until(condition):
        async with asyncio.timeout(15):
            while not condition():
                await asyncio.sleep(.01)

    async def exercise():
        click(start)
        await until((tmp_path / "start.started").exists)
        assert start.disabled and resume.disabled and not stop.disabled
        exec(cell, ns)
        assert ns["v21_controls"] is controls
        click(stop)
        assert stop.disabled and start.disabled
        await until(lambda: not start.disabled)
        first = (tmp_path / "start.started").read_text()
        assert not Path(first).exists()
        click(resume)
        await until(lambda: not resume.disabled)
        assert (tmp_path / "resume.started").read_text() != first
        assert stop.disabled

    asyncio.run(exercise())
    output.append_stderr.assert_not_called()
    messages = [call.args[0].strip() for call in output.append_stdout.call_args_list]
    assert "finished start" in messages and "finished resume" in messages
