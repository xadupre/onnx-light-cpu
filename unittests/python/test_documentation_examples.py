# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Run the documentation examples as unit tests.

Every ``docs/examples/**/plot_*.py`` gallery script is executed in a subprocess so
a failure (e.g. a broken import or a mismatched result) surfaces as a failing
test. All of their optional third-party dependencies (matplotlib, onnxruntime,
onnx-light, ...) are part of the ``dev`` extra, so they are assumed to be
installed rather than probed for and skipped.

``docs/examples/benchmarks`` compares onnx-light-cpu kernels against onnx-light's
``ReferenceEvaluator``/onnxruntime, so those examples additionally need
onnx-light-cpu's onnx-light integration extension (``_cpuregister``), which is
only built with ``ONNX_LIGHT_CPU_WITH_ONNX_LIGHT``/``--onnx-light-source``
(e.g. the plain ``core`` CI matrix builds onnx-light-cpu's standalone kernels
without that integration). Skip that whole directory rather than each
individual example when the extension is unavailable.
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from onnx_light.ext_test_case import ExtTestCase

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLES_DIR = _ROOT / "docs" / "examples"
_BACKEND_CASES_EXAMPLE = _EXAMPLES_DIR / "benchmarks" / "plot_backend_cases_benchmark.py"


def _example_files():
    return sorted(_EXAMPLES_DIR.rglob("plot_*.py"))


def _requires_onnx_light_integration(example):
    return example.parent.name == "benchmarks" or example.name == "plot_custom_operators.py"


def _onnx_light_integration_available():
    return importlib.util.find_spec("onnx_light_cpu.onnx_py._cpuregister") is not None


def _argument_default_expression(path, option):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument":
            continue
        if option not in [arg.value for arg in node.args if isinstance(arg, ast.Constant)]:
            continue
        default = next(keyword.value for keyword in node.keywords if keyword.arg == "default")
        return ast.unparse(default)
    raise AssertionError(f"Unable to find {option!r} in {path}")


class TestDocumentationExamples(ExtTestCase):
    def test_abs_simd_without_cpu_kernels(self):
        example = _EXAMPLES_DIR / "kernels" / "plot_abs_simd.py"
        # Exercise the source-only import path even when the extension is built.
        code = (
            "import runpy, sys\n"
            "sys.modules['onnx_light_cpu.onnx_py._cpukernels'] = None\n"
            "example = runpy.run_path(sys.argv[1])\n"
            "linux_features = example['_linux_features']\n"
            "x86 = example['_X86_FEATURES']\n"
            "arm = example['_ARM_FEATURES']\n"
            "flags = linux_features('flags: avx2 avx_vnni avx512_bf16', 'flags', x86)\n"
            "assert flags['VNNI'] is True and flags['BF16'] is True, flags\n"
            "flags = linux_features('flags: avx_vnni\\nflags: avx2', 'flags', x86)\n"
            "assert flags['VNNI'] is False and flags['BF16'] is False, flags\n"
            "flags = linux_features('Features: asimd sve sve2 bf16', 'Features', arm)\n"
            "assert flags['NEON'] and flags['SVE2'] and flags['BF16'], flags\n"
            "assert 'VNNI' not in flags and flags['SME'] is False, flags\n"
            "assert linux_features('', 'flags', x86)['VNNI'] is None\n"
            "mac_features = example['_mac_features']\n"
            "flags = mac_features('machdep.cpu.leaf7_features: AVX512_VNNI', True)\n"
            "assert flags['VNNI'] is True and flags['BF16'] is False, flags\n"
            "flags = mac_features('hw.optional.arm.FEAT_BF16: 1\\n"
            "hw.optional.arm.FEAT_SME: 0', False)\n"
            "assert flags['BF16'] is True and flags['SME'] is False, flags\n"
            "assert flags['SVE'] is None, flags\n"
        )
        with TemporaryDirectory() as workdir:
            proc = subprocess.run(
                [sys.executable, "-c", code, str(example)],
                cwd=workdir,
                env={
                    **os.environ,
                    "MPLBACKEND": "Agg",
                    "PYTHONPATH": os.pathsep.join(
                        filter(None, [str(_ROOT), os.environ.get("PYTHONPATH")])
                    ),
                },
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, proc.stderr
            assert "CPU kernels unavailable, SIMD level not detected" in proc.stdout
            assert (Path(workdir) / "plot_abs_simd.png").is_file()

    def test_backend_case_benchmark_defaults_bound_aggregate_runtime(self):
        assert (
            _argument_default_expression(_BACKEND_CASES_EXAMPLE, "--repeat")
            == "10 * (os.cpu_count() or 1)"
        )
        assert (
            _argument_default_expression(_BACKEND_CASES_EXAMPLE, "--warmup")
            == "2 * (os.cpu_count() or 1)"
        )
        assert (
            _argument_default_expression(_BACKEND_CASES_EXAMPLE, "--threads")
            == "_AVAILABLE_CPU_COUNT"
        )
        assert _argument_default_expression(_BACKEND_CASES_EXAMPLE, "--run-first") == "'ol'"

    def test_documentation_examples(self):
        for example in _example_files():
            with self.subTest(example=example.name):
                if (
                    _requires_onnx_light_integration(example)
                    and not _onnx_light_integration_available()
                ):
                    self.skipTest(
                        "onnx-light-cpu was built without onnx-light integration "
                        "(ONNX_LIGHT_CPU_WITH_ONNX_LIGHT/--onnx-light-source)"
                    )

                env = dict(os.environ)
                python_path = env.get("PYTHONPATH")
                env["PYTHONPATH"] = (
                    str(_ROOT) if not python_path else str(_ROOT) + os.pathsep + python_path
                )
                # Use a non-interactive backend so ``plt.show()`` does not block or need a
                # display.
                env["MPLBACKEND"] = "Agg"
                # Shrink the benchmark examples (fewer/smaller sizes) so they run quickly as
                # unit tests while still exercising every code path.
                env["UNITTEST_GOING"] = "1"

                command = [sys.executable, "-u", str(example)]
                if _requires_onnx_light_integration(example):
                    command.extend(["-r", "2", "-w", "1", "-t", "0.1"])

                with TemporaryDirectory() as output:
                    proc = subprocess.run(
                        command,
                        cwd=output,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    assert proc.returncode == 0, (
                        f"Example {example.name!r} failed with return code {proc.returncode}\n"
                        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
                    )
                    if example.parent.name == "benchmarks":
                        assert (Path(output) / example.with_suffix(".png").name).is_file()
