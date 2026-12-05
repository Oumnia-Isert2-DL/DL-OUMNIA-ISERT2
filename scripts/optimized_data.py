"""Stage Train and Validation PNGs for V2.1 without opening held-out members."""

import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from scripts.colab_data import source_contract, verify_png, zip_members


def stage_training(archive, root, manifest, audit):
    expected, fingerprint = source_contract(manifest, audit)
    records = json.loads(manifest.read_bytes())["records"]
    names = {
        r[key]
        for r in records
        if r["partition"] in ("train", "val")
        for key in ("image", "mask")
    }
    if root.exists():
        for name in sorted(names):
            with (root / name).open("rb") as stream:
                verify_png(stream, name, expected[name])
        return fingerprint
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp, ZipFile(archive) as z:
        stage = Path(temp) / "verified"
        for name, member in zip_members(z, expected).items():
            if name in names:
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, dest.open("xb") as dst:
                    verify_png(src, name, expected[name], dst)
        stage.rename(root)
    return fingerprint
