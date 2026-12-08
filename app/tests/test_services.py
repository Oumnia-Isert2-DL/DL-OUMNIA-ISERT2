import torch

from app.backend import inference


def test_missing_release_and_lfs_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "RELEASE", tmp_path)
    (tmp_path / "release.json").write_text('{"size_bytes":74313813}')
    for pointer in (False, True):
        if pointer:
            (tmp_path / "best.pt").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
            )
        studio = inference.Studio()
        studio.initialize()
        assert not studio.health().available
        assert "git lfs pull" in studio.health().error
        assert studio.model_loads == 0


def test_release_reuse_and_architecture_dimensions():
    studio = inference.Studio()
    studio.initialize()
    assert studio.model is not None, studio.error
    model = studio.model
    studio.initialize()
    assert studio.model is model and studio.model_loads == 1
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    shapes = []
    hooks = [
        module.register_forward_hook(
            lambda _, inputs, out: shapes.append(tuple(out.shape[1:]))
        )
        for module in [*model.encoder, *model.decoder, model.head]
    ]
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 3, 128, 128))
    finally:
        for hook in hooks:
            hook.remove()
    assert shapes == [
        (64, 128, 128),
        (128, 64, 64),
        (256, 32, 32),
        (512, 16, 16),
        (512, 8, 8),
        (256, 16, 16),
        (128, 32, 32),
        (64, 64, 64),
        (32, 128, 128),
        (3, 128, 128),
    ]
