"""Materialize only manifest PNGs from a local copy of the Drive archive."""

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from data_pipeline.dataset import read_manifest

MANIFEST_SHA = "ab4eda270391929cc592d75bda0f0bf05224ffdabf170557fcbbfbacda033383"
PNG = b"\x89PNG\r\n\x1a\n"


def source_contract(manifest_path, audit_path):
    digest = hashlib.sha256(
        manifest_path.read_text(encoding="utf-8").encode()
    ).hexdigest()
    if digest != MANIFEST_SHA:
        raise ValueError("Split manifest differs from the verified baseline")
    manifest = read_manifest(manifest_path)
    scenes = Counter(manifest["scene_assignments"].values())
    pairs = Counter(r["original_split"] for r in manifest["records"])
    if scenes != dict(train=22, val=4, test=4, excluded=8) or pairs != dict(
        train=3456, val=2016
    ):
        raise ValueError("Unexpected source or scene counts")
    expected = {
        r[role]: r[role + "_sha256"]
        for r in manifest["records"]
        for role in ("image", "mask")
    }
    ordered = sorted(
        expected, key=lambda p: (p.split("/")[1], not p.startswith("img_dir/"), p)
    )
    fingerprint = hashlib.sha256(
        "".join(f"{p}:{expected[p]}\n" for p in ordered).encode()
    ).hexdigest()
    audit = json.loads(audit_path.read_bytes())["coverage"][
        "content_fingerprint_sha256"
    ]
    if (
        len(expected) != 10944
        or fingerprint != audit
        or fingerprint
        != manifest["source_validation"]["audit_content_fingerprint_sha256"]
    ):
        raise ValueError("Original audit fingerprint mismatch")
    return expected, fingerprint


def zip_members(archive, expected):
    selected = {}
    roots = set()
    for member in archive.infolist():
        name = member.filename
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or stat.S_ISLNK(member.external_attr >> 16)
        ):
            raise ValueError(f"Unsafe ZIP member: {name}")
        if member.is_dir() or ".cache" in path.parts or path.suffix.lower() != ".png":
            continue
        relative = "/".join(path.parts[-3:])
        if relative not in expected or relative in selected:
            raise ValueError(f"Unexpected or duplicate PNG: {name}")
        selected[relative] = member
        roots.add(path.parts[:-3])
    if selected.keys() != expected.keys() or len(roots) != 1:
        raise ValueError("Incomplete or ambiguous dataset ZIP")
    return selected


def verify_png(stream, name, expected, destination=None):
    header = stream.read(8)
    if header != PNG:
        raise ValueError(f"Expected a real PNG: {name}")
    digest = hashlib.sha256(header)
    if destination is not None:
        destination.write(header)
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")


def prepare_dataset(source_zip, root, manifest, audit):
    expected, fingerprint = source_contract(manifest, audit)
    if root.exists():
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*.png")}
        if actual != expected.keys():
            raise ValueError(
                "Existing local dataset is incomplete. Use a fresh Colab runtime."
            )
        for name, digest in expected.items():
            with (root / name).open("rb") as stream:
                verify_png(stream, name, digest)
        return fingerprint
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as folder:
        scratch = Path(folder)
        with zipfile.ZipFile(source_zip) as archive:
            required = sum(m.file_size for m in zip_members(archive, expected).values())
        if (
            shutil.disk_usage(scratch).free
            < source_zip.stat().st_size + required + 1024**3
        ):
            raise OSError(
                "Insufficient local disk for ZIP, extracted files and 1 GiB headroom"
            )
        local = scratch / "source.zip"
        shutil.copyfile(source_zip, local)
        stage = scratch / "verified"
        with zipfile.ZipFile(local) as archive:
            for name, member in zip_members(archive, expected).items():
                out = stage / name
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, out.open("xb") as dst:
                    verify_png(src, name, expected[name], dst)
        stage.rename(root)
    return fingerprint
