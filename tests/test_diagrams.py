"""Validate the final diagrams without loading data or training dependencies."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "relative_path",
    [
        "docs/diagrams/VGGNET Architecture.xml",
        "docs/diagrams/Segmentation_Workflow.drawio.xml",
    ],
    ids=["vggnet-architecture", "5g-workflow"],
)
def test_final_diagram_is_valid_xml(relative_path: str) -> None:
    diagram_path = PROJECT_ROOT / relative_path
    assert diagram_path.is_file(), f"Missing final diagram: {relative_path}"

    root = ET.parse(diagram_path).getroot()
    assert root.tag == "mxfile", f"Expected a draw.io document: {relative_path}"
    assert root.find("diagram") is not None, f"No diagram page: {relative_path}"

    preview = "workflow" if "Workflow" in relative_path else "architecture"
    svg = ET.parse(PROJECT_ROOT / "app/assets" / f"{preview}.svg").getroot()
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    labels = [cell.get("value", "") for cell in root.iter("mxCell")]
    if preview == "workflow":
        phases = [
            "Data Sources",
            "Data Preparation",
            "Model Development",
            "Inference",
            "Results and Evaluation",
        ]
        assert all(phase in labels for phase in phases)
        workflow_text = " ".join(re.sub(r"<[^>]*>", " ", s) for s in labels)
        assert "Recommend one rooftop antenna site" in workflow_text
        assert svg.get("viewBox") == "0 0 1456 796"
        assert "shadow" not in workflow_text.lower()
        assert "shadow" not in "".join(svg.itertext()).lower()
    rendered = "".join("".join(svg.itertext()).split())
    for label in labels:
        text = "".join(re.sub(r"<[^>]*>", "", label).split())
        assert text in rendered, f"Missing preview label: {label}"
