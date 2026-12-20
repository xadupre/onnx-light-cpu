# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Check the processor profile's gallery and section guide."""

import ast
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE = _ROOT / "docs/examples/processor/plot_processor_performance.py"


def test_processor_performance_has_dedicated_gallery():
    conf = (_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    examples = (_ROOT / "docs" / "examples.rst").read_text(encoding="utf-8")

    assert '"examples/processor"' in conf
    assert '"auto_examples/processor"' in conf
    assert "auto_examples/processor/index" in examples
    assert _EXAMPLE.is_file()
    assert not (_ROOT / "docs/examples/benchmarks/plot_processor_performance.py").exists()


def test_processor_performance_guide_covers_sections_in_order():
    source = _EXAMPLE.read_text(encoding="utf-8")
    intro = ast.get_docstring(ast.parse(source))
    assert intro is not None
    guide = re.findall(r"^\d+\. \*\*(.+?)\*\*", intro, flags=re.MULTILINE)
    sections = re.findall(r"^# %%\n# (.+)\n# -+$", source, flags=re.MULTILINE)
    assert sections
    assert guide == sections
