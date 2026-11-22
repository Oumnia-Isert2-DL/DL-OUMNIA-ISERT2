"""Algorithm policy, process boundaries and checkpoint reproducibility regressions."""

import ast
import base64
import copy
import hashlib
import json
import random
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from scripts import colab_benchmark, train
from segmentation.engine import CRITERION, train_step, validate
from segmentation.model import VGGUNet
from segmentation.reproducibility import determinism_mode


@pytest.fixture(autouse=True)
def preserve_process_state():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    threads = torch.get_num_threads()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = cudnn
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])
    torch.set_num_threads(threads)


def config_for(mode="warn", device="cpu"):
    return dict(json.loads(train.DEFAULT.read_bytes()), determinism=mode, device=device)


def assert_mode(mode):
    assert torch.are_deterministic_algorithms_enabled() == (mode != "off")
    assert torch.is_deterministic_algorithms_warn_only_enabled() == (mode == "warn")
    assert torch.backends.cudnn.deterministic == (mode != "off")
    assert not torch.backends.cudnn.benchmark


@pytest.mark.parametrize("mode", ["strict", "warn", "off"])
def test_configure_reapplies_selected_policy_and_fixed_seeds(mode):
    config = config_for(mode)
    for _ in range(2):
        # Simulate a conflicting notebook/user flag before each entry point call.
        torch.set_deterministic_debug_mode("error" if mode != "strict" else "default")
        torch.backends.cudnn.benchmark = True
        train.configure(config)
        assert_mode(mode)
        draws = (random.random(), np.random.rand(), torch.rand(3))
        train.configure(config)
        assert draws[0] == random.random() and draws[1] == np.random.rand()
        assert torch.equal(draws[2], torch.rand(3))
        model = nn.Conv2d(3, 3, 1)
        optimizer = train.make_optimizer(model, config)
        x, y = torch.randn(1, 3, 4, 4), torch.zeros(1, 4, 4, dtype=torch.long)
        y[:, 0] = 255
        assert train_step(model, optimizer, x, y)[1] == 12
        assert np.isfinite(validate(model, [(x, y)])["val_loss"])
        assert_mode(mode)


def test_defaults_and_invalid_mode():
    assert determinism_mode({"device": "cuda"}) == "warn"
    assert determinism_mode({"device": "cpu"}) == "strict"
    assert json.loads(train.DEFAULT.read_bytes())["determinism"] == "warn"
    with pytest.raises(ValueError, match="strict, warn or off"):
        train.configure(config_for("typo"))


@pytest.mark.parametrize("mode", ["strict", "warn", "off"])
def test_calibrate_keeps_policy_across_trials_using_cpu_harness(monkeypatch, mode):
    # CUDA APIs are stubbed ONLY to exercise benchmark control flow on CPU.
    # Actual CUDA kernels are covered separately by hardware-gated tests below.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8 * 2**30, 8 * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "CPU test harness")
    for name in ("empty_cache", "reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 1)

    class TinyModel(nn.Conv2d):
        def cuda(self):
            assert_mode(mode)
            return self

    monkeypatch.setattr(colab_benchmark, "VGGUNet", lambda: TinyModel(3, 3, 1))
    batch = (torch.randn(1, 3, 4, 4), torch.zeros(1, 4, 4, dtype=torch.long))

    def loaders(*args, **kwargs):
        assert kwargs["partitions"] == ("train", "val")
        assert_mode(mode)
        return {part: [batch] * 5 for part in ("train", "val")}

    monkeypatch.setattr(colab_benchmark, "build_dataloaders", loaders)
    monkeypatch.setattr(colab_benchmark, "set_train_epoch", lambda *args: None)
    rows = colab_benchmark.calibrate(config_for(mode, "cuda"))
    assert [r["batch_size"] for r in rows] == [1, 2, 4]
    assert all(r["determinism"] == mode for r in rows)
    assert_mode(mode)


@pytest.mark.parametrize("mode", ["strict", "warn", "off"])
def test_training_subprocess_applies_serialized_policy(tmp_path, mode):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config_for(mode)))
    code = """
import json, sys, torch
from scripts.train import configure
configure(json.load(open(sys.argv[1])))
print(json.dumps([torch.are_deterministic_algorithms_enabled(),
                  torch.is_deterministic_algorithms_warn_only_enabled()]))
"""
    result = subprocess.run([sys.executable, "-c", code, str(path)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout.splitlines()[-1]) == [mode != "off", mode == "warn"]


@pytest.mark.parametrize("mode", ["strict", "warn", "off"])
def test_checkpoint_restores_rng_and_continuation_without_overwriting_policy(tmp_path, mode):
    config = config_for(mode)
    train.configure(config)
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.Dropout2d(0.2))
    opt = train.make_optimizer(model, config)
    x, y = torch.randn(1, 3, 4, 4), torch.zeros(1, 4, 4, dtype=torch.long)
    train_step(model, opt, x, y)
    history = [dict(epoch=1, val_miou=0.5)]
    train.save_epoch(tmp_path, model, opt, config, {}, history, 1)
    draws = (random.random(), np.random.rand(), torch.rand(4))
    train_step(model, opt, x, y)
    expected = copy.deepcopy(model.state_dict())
    train.configure(config)  # Same order as a new process: configure, then restore.
    assert train.restore(tmp_path, model, opt, config, {}) == (history, 1)
    assert_mode(mode)
    assert random.random() == draws[0] and np.random.rand() == draws[1]
    assert torch.equal(torch.rand(4), draws[2])
    train_step(model, opt, x, y)
    assert all(torch.equal(expected[k], value) for k, value in model.state_dict().items())
    with pytest.raises(ValueError, match="configuration"):
        train.restore(tmp_path, model, opt, dict(config, determinism="off" if mode != "off" else "strict"), {})


def bundle_values(tree):
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("REVISION", "PATCH_SHA", "expected_sources"):
                values[key] = ast.literal_eval(node.value)
            elif key == "patch":
                values[key] = zlib.decompress(base64.b64decode(ast.literal_eval(node.value.args[0].args[0])))
    return values


def test_notebook_bundle_round_trip_and_current_sources(tmp_path, cell_defining):
    from scripts.update_colab_notebook import REVISION, SOURCES

    values = bundle_values(cell_defining("checkout"))
    assert values["REVISION"] == REVISION
    assert set(values["expected_sources"]) == set(SOURCES)
    patch = values["patch"]
    assert hashlib.sha256(patch).hexdigest() == values["PATCH_SHA"]
    assert "segmentation/reproducibility.py" in values["expected_sources"]
    assert "configs/training.json" in values["expected_sources"]
    for name, digest in values["expected_sources"].items():
        data = Path(name).read_text(encoding="utf-8").encode()
        assert hashlib.sha256(data).hexdigest() == digest, f"Regenerate notebook: {name}"
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    # Reconstruct the pinned sources without requiring old commits in shallow CI.
    for arguments in (["--reverse", "--check"], ["--reverse"], ["--check"], []):
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", *arguments, "-"], cwd=tmp_path, input=patch, check=True, capture_output=True)
    for name, digest in values["expected_sources"].items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest


def test_notebook_subprocess_passes_benchmark_policy_and_resume(tmp_path, cell_defining, monkeypatch):
    import math
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import Mock

    from scripts import colab_data

    run = tmp_path / "experiment"
    namespace = dict(Path=Path, json=json, sys=sys, tempfile=tempfile, math=math,
                     archive=tmp_path / "unused.zip", run=run, repo=Path.cwd(), torch=torch,
                     REVISION="fixture-revision", PATCH_SHA="fixture-patch", packages={"torch": "fixture"})

    def execute_cell(symbol):
        exec(compile(cell_defining(symbol), symbol, "exec"), namespace)

    monkeypatch.setattr(colab_data, "prepare_dataset", lambda *args: "fixture-fingerprint")
    execute_cell("base")
    base = namespace["base"]
    assert base["device"] == "cuda" and base["determinism"] == "warn"
    # Change the selection so a hardcoded default downstream cannot pass.
    base["determinism"] = "off"
    measurements = [dict(batch_size=b, train_epoch_s=20, full_val_s=5) for b in (1, 2, 4)]
    benchmark = Mock(return_value=measurements)
    monkeypatch.setattr(colab_benchmark, "calibrate", benchmark)
    execute_cell("measurements")
    benchmark.assert_called_once_with(base)
    execute_cell("config")
    config = namespace["config"]
    assert config["determinism"] == "off" and config["device"] == "cuda"
    assert config["batch_size"] in {r["batch_size"] for r in measurements}
    assert config["benchmark"] == measurements
    assert (config["git_revision"], config["integration_sha256"]) == ("fixture-revision", "fixture-patch")
    calls = []

    class Process:
        def __init__(self, command, **kwargs):
            calls.append((command, json.loads(Path(command[command.index("--config") + 1]).read_text())))
            assert kwargs["stderr"] == subprocess.STDOUT  # Warnings stay visible.
            self.stdout = iter(["operation warning\n"])
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            return self.returncode

    namespace["subprocess"] = SimpleNamespace(Popen=Process, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT,
                                            CalledProcessError=subprocess.CalledProcessError)
    for name in ("launch_training", "start_new", "resume_saved"):
        func = next(n for n in cell_defining(name).body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module([func], []), name, "exec"), namespace)

    namespace["start_new"]()
    run.mkdir()
    with pytest.raises(FileExistsError):
        namespace["start_new"]()
    with pytest.raises(FileNotFoundError):
        namespace["resume_saved"]()
    (run / "latest.pt").touch()
    # Resume must use the persisted run configuration even after notebook edits.
    saved = dict(config, determinism="strict")
    config_path = run / "config.json"
    config_path.write_text(json.dumps(dict(saved, integration_sha256="wrong")))
    with pytest.raises(ValueError, match="revision"):
        namespace["resume_saved"]()
    config_path.write_text(json.dumps(saved))
    namespace["resume_saved"]()
    assert len(calls) == 2
    for (command, passed), expected, resume in zip(calls, (config, saved), (False, True)):
        assert passed == expected
        assert ("--resume" in command) == resume
        assert command[:4] == [sys.executable, "-u", "-m", "scripts.train"]
        assert command[command.index("--run") + 1] == str(run)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_cross_entropy_with_valid_and_ignored_pixels():
    train.configure(config_for(device="cuda"))
    logits = torch.randn(1, 3, 128, 128, device="cuda", requires_grad=True)
    masks = torch.randint(0, 3, (1, 128, 128), device="cuda")
    masks[:, :32] = 255
    loss = CRITERION(logits, masks)
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[:, :, :32]) == 0
    assert_mode("warn")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_real_vgg_unet_optimizer_step():
    config = config_for(device="cuda")
    train.configure(config)
    model = VGGUNet(weights=None).cuda().train()  # Real architecture, no download.
    optimizer = train.make_optimizer(model, config)
    before = model.head.weight.detach().clone()
    x = torch.randn(1, 3, 128, 128)
    masks = torch.randint(0, 3, (1, 128, 128))
    masks[:, :16] = 255
    loss, pixels = train_step(model, optimizer, x, masks)
    torch.cuda.synchronize()
    assert np.isfinite(loss) and pixels == 112 * 128
    assert not torch.equal(before, model.head.weight)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    assert train_step(model, optimizer, x, torch.full_like(masks, 255)) == (0, 0)
    assert_mode("warn")
