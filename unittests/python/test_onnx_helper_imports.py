# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_ALIASES = {"helper": "oh", "numpy_helper": "onh"}


def test_onnx_helper_module_aliases():
    violations = []
    for directory in ("docs/examples", "onnx_light_cpu", "tools_ol_cpu", "unittests/python"):
        for path in sorted((_ROOT / directory).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for name in node.names:
                        if not name.name.startswith("onnx_light.onnx."):
                            continue
                        module = name.name.removeprefix("onnx_light.onnx.")
                        if module in _ALIASES and name.asname != _ALIASES[module]:
                            violations.append(f"{path}:{node.lineno}: {ast.unparse(node)}")
                elif isinstance(node, ast.ImportFrom) and node.module == "onnx_light.onnx":
                    if any(name.name in _ALIASES for name in node.names):
                        violations.append(f"{path}:{node.lineno}: {ast.unparse(node)}")
    assert not violations, "\n".join(violations)
