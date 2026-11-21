"""Build metadata manifests and summary only; never write inside original data."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from data_pipeline.manifest import prepare_manifest, render_preparation_report
from scripts.audit_dataset import validate_output_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/Potsdam_Dataset/potsdamRGB"))
    parser.add_argument("--audit", type=Path, default=Path("docs/dataset_audit.json"))
    parser.add_argument("--contract", type=Path, default=Path("configs/data/label_contract.json"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/data/splits.json"))
    parser.add_argument("--summary", type=Path, default=Path("docs/data_preparation.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/data_preparation.md"))
    args = parser.parse_args(argv)
    try:
        paths = validate_output_paths(args.dataset_root, [args.manifest, args.summary, args.report])
        if any(path in (args.audit.resolve(), args.contract.resolve()) for path in paths):
            raise ValueError("Outputs must not overwrite evidence inputs")
        manifest = prepare_manifest(args.dataset_root, args.audit, args.contract,
                                    progress=lambda message: print(message, flush=True))
        content = json.dumps(manifest, indent=2) + "\n"
        summary = {key: value for key, value in manifest.items() if key != "records"}
        summary["manifest_sha256"] = hashlib.sha256(content.encode()).hexdigest()
        for path, text in zip(paths, (content, json.dumps(summary, indent=2) + "\n", render_preparation_report(manifest))):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError) as error:
        print(f"Preparation stopped: {error}", file=sys.stderr)
        return 1
    print(json.dumps({part: {"scenes": group["scene_count"], "pairs": group["original_pairs"]}
                      for part, group in manifest["summary"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
