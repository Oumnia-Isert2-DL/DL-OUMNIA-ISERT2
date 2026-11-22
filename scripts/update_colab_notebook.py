"""Rebuild the offline Colab integration patch from its pinned Git base.

Run from the repository root after changing an integration source. This command
reads Git objects and updates only the notebook; it never commits or pushes.
"""

import argparse
import base64
import difflib
import hashlib
import json
import subprocess
import zlib
from pathlib import Path

REVISION = "7523e32477f1d42ec08cdd98cc218afc4bb955ef"
SOURCES = (
    "data_pipeline/loaders.py",
    "scripts/train.py",
    "segmentation/engine.py",
    "scripts/colab_data.py",
    "scripts/colab_benchmark.py",
    "segmentation/reproducibility.py",
    "configs/training.json",
)
NOTEBOOK = Path("notebooks/train_colab.ipynb")


def build_patch():
    subprocess.run(["git", "cat-file", "-e", REVISION + "^{commit}"], check=True)
    chunks, expected = [], {}
    for name in SOURCES:
        result = subprocess.run(
            ["git", "show", f"{REVISION}:{name}"], capture_output=True, check=False
        )
        old = result.stdout.decode("utf-8").replace("\r\n", "\n") if result.returncode == 0 else ""
        new = Path(name).read_text(encoding="utf-8")
        expected[name] = hashlib.sha256(new.encode()).hexdigest()
        if old == new:
            continue
        chunks.append(f"diff --git a/{name} b/{name}\n")
        if result.returncode:
            # A missing source must actually be new, not a failed Git read.
            tracked = subprocess.check_output(["git", "ls-tree", REVISION, "--", name])
            if tracked:
                raise RuntimeError(f"Could not read pinned source: {name}")
            chunks.append("new file mode 100644\n")
        chunks.extend(difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True),
            fromfile=f"a/{name}" if old else "/dev/null", tofile=f"b/{name}",
        ))
    return "".join(chunks).encode(), expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the notebook bundle is stale")
    args = parser.parse_args()
    patch, expected = build_patch()
    digest = hashlib.sha256(patch).hexdigest()
    encoded = base64.b64encode(zlib.compress(patch, level=9)).decode()
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["cell_type"] == "code" and
                "#@title Clone and verify the pinned project" in "".join(c["source"]))
    replacements = {
        "REVISION = ": f"REVISION = {json.dumps(REVISION)}\n",
        "PATCH_SHA = ": f"PATCH_SHA = {json.dumps(digest)}\n",
        "patch = ": f"patch = zlib.decompress(base64.b64decode({json.dumps(encoded)}))\n",
        "expected_sources = ": f"expected_sources = {json.dumps(expected, separators=(',', ':'))}\n",
    }
    updated = [next((value for prefix, value in replacements.items() if line.startswith(prefix)), line)
               for line in cell["source"]]
    if args.check:
        if updated != cell["source"]:
            raise SystemExit("Notebook integration bundle is stale; run python -m scripts.update_colab_notebook")
    else:
        cell["source"] = updated
        NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified {len(expected)} integration files; patch SHA-256: {digest}")


if __name__ == "__main__":
    main()
