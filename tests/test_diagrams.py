"""Validate the final diagrams without loading data or training dependencies."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "relative_path",
    [
        "docs/diagrams/VGGNET Architecture.xml",
        "docs/diagrams/workflow_pipeline_5g.drawio.xml",
    ],
    ids=["vggnet-architecture", "5g-workflow"],
)
def test_final_diagram_is_valid_xml(relative_path: str) -> None:
    diagram_path = PROJECT_ROOT / relative_path
    assert diagram_path.is_file(), f"Missing final diagram: {relative_path}"

    root = ET.parse(diagram_path).getroot()
    assert root.tag == "mxfile", f"Expected a draw.io document: {relative_path}"
    assert root.find("diagram") is not None, f"No diagram page: {relative_path}"
