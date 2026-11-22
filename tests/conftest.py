"""Offline access to the training notebook as Colab's IPython kernel reads it."""
import ast
import json
from pathlib import Path

import pytest
from IPython.core.inputtransformer2 import TransformerManager


@pytest.fixture(scope="session")
def training_cells():
    notebook = json.loads(Path("notebooks/train_colab.ipynb").read_bytes())
    transformer = TransformerManager()
    cells = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = transformer.transform_cell("".join(cell["source"]))
            tree = ast.parse(source, filename=cell["id"])
            compile(tree, cell["id"], "exec")
            assert all(out["output_type"] != "error" for out in cell["outputs"]), cell["id"]
            cells.append(tree)
    return cells


@pytest.fixture
def cell_defining(training_cells):
    def find(name):
        matches = []
        for tree in training_cells:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    matches.append(tree)
                elif isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == name for target in node.targets
                ):
                    matches.append(tree)
        assert len(matches) == 1, f"Expected one training notebook cell defining {name}"
        return matches[0]
    return find
