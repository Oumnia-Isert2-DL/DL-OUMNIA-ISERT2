"""Validate the archived release without fetching LFS objects or running inference."""
import hashlib
import json
from pathlib import Path

import torch

from segmentation.evaluation import metrics


def test_published_test_population_and_scores():
    manifest = json.loads(Path("configs/data/splits.json").read_bytes())
    owned = manifest["summary"]["test"]["owned_target_counts"][:3]
    for release in ("v1", "v2.1"):
        report = json.loads(Path("experiments", release, "test/metrics.json").read_bytes())
        scene_matrices = [torch.tensor(s["confusion_gt_rows_pred_cols"]) for s in report["per_scene"].values()]
        matrix = torch.stack(scene_matrices).sum(0)
        assert matrix.tolist() == report["confusion_gt_rows_pred_cols"]
        assert matrix.sum(1).tolist() == owned
        assert report["complete"] and (report["crops"], report["pairs"]) == (8836, 576)
        assert all(report[k] == value for k, value in metrics(matrix).items())


def test_release_links_to_evaluated_checkpoint():
    directory = Path("models/releases/v2.1")
    card = json.loads((directory / "release.json").read_bytes())
    raw = Path(card["test_metrics"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == card["test_metrics_sha256"]
    evaluated = json.loads(raw)
    assert evaluated["checkpoint_sha256"] == card["evaluated_checkpoint_sha256"]
    assert evaluated["validation_miou"] == card["validation_miou"]
    assert evaluated["epoch"] == card["epoch"] == 23
    with (directory / "best.pt").open("rb") as stream:
        if stream.readline(100).startswith(b"version https://git-lfs.github.com/spec/"):
            assert stream.read().decode().splitlines() == [
                "oid sha256:" + card["sha256"], "size " + str(card["size_bytes"])]
        else:
            stream.seek(0)
            assert hashlib.file_digest(stream, "sha256").hexdigest() == card["sha256"]
