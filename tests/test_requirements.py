"""Runtime image requirements: no torch stack; every module-level import of src declared."""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TORCH_STACK = {"torch", "transformers", "sentence-transformers"}
DIST = {"sklearn": "scikit-learn", "yaml": "pyyaml"}  # import name -> distribution


def _dists(path):
    out = set()
    for line in (ROOT / path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            out.add(re.split(r"[<>=!~\[ ]", line, 1)[0].lower())
    return out


def test_runtime_requirements_have_no_torch_stack():
    assert not _dists("requirements.txt") & TORCH_STACK
    assert "sentence_transformers" not in (ROOT / "Dockerfile").read_text()
    assert {"torch", "transformers", "onnx"} <= _dists("requirements-export.txt")


def test_src_module_level_imports_are_declared():
    declared = _dists("requirements.txt")
    missing = set()
    for py in (ROOT / "src").rglob("*.py"):
        for node in ast.parse(py.read_text()).body:
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for n in names:
                top = n.split(".")[0]
                if top != "src" and top not in sys.stdlib_module_names:
                    if DIST.get(top, top) not in declared:
                        missing.add(f"{py.relative_to(ROOT)}: {top}")
    assert not missing, sorted(missing)
