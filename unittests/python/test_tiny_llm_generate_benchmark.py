import contextlib
import importlib.util
import io
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx_light.ext_test_case import ExtTestCase

from tools_ol_cpu.benchmark_model_generate import (
    _OnnxLightRunner,
    _measure_backend,
    _model_info,
    main,
)
from unittests.python.test_tiny_llm_benchmark import _make_model


class TestTinyLlmGenerateBenchmark(ExtTestCase):
    def _measure(self, backend, dtype="float32"):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, external_data=True, layers=2, dtype=dtype)
            prompt = np.array([[1, 5, 2]], dtype=np.int64)
            np.save(directory / "prompt.npy", prompt)
            return _measure_backend(backend, model, directory, 1, 3, 4, 2, 1, 0)

    def test_dtype_option_is_rejected(self):
        with (
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as raised,
        ):
            main(["unused.onnx", "--dtype", "float16"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("unrecognized arguments: --dtype float16", stderr.getvalue())

    def test_cli_uses_local_model(self):
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            _make_model(model, external_data=True, layers=2)
            original_files = {path.name: path.read_bytes() for path in model.parent.iterdir()}
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools_ol_cpu.benchmark_model_generate",
                    str(model),
                    "--prompt-length",
                    "3",
                    "--new-tokens",
                    "3",
                    "--threads",
                    "1",
                    "--warmup",
                    "0",
                    "--repeat",
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[2],
                timeout=60,
            )
            self.assertIn("Prefill (ms)", result.stdout)
            self.assertIn("onnx-light-pipeline", result.stdout)
            self.assertNotIn("DType", result.stdout)
            self.assertEqual(
                {path.name: path.read_bytes() for path in model.parent.iterdir()}, original_files
            )

    def test_native_fp16(self):
        for backend in ("onnx-light-cpu", "onnx-light-pipeline"):
            with self.subTest(backend=backend):
                result = self._measure(backend, dtype="float16")
                self.assertEqual(len(result["tokens"]), 4)
                self.assertGreater(result["prefill"], 0)
                self.assertGreater(result["decode"], 0)

    def test_onnx_light_generates_prefill_and_decode(self):
        result = self._measure("onnx-light-cpu")
        self.assertEqual(set(result), {"prefill", "decode", "tokens"})
        self.assertEqual(len(result["tokens"]), 4)
        self.assertGreater(result["prefill"], 0)
        self.assertGreater(result["decode"], 0)

    def test_warmup_preserves_prepacked_weights_and_restarts_the_prompt(self):
        from onnx_light_cpu import (
            clear_used_kernel_names,
            set_kernel_usage_recording,
            used_kernel_names,
        )

        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            _make_model(model, external_data=True, layers=2)
            for pipeline_path in (None, Path(workdir) / "model.pipeline"):
                runner = _OnnxLightRunner(model, _model_info(model), 1, np.float32, pipeline_path)
                set_kernel_usage_recording(runner._evaluator, True)
                prompt = np.array([[1, 5, 2]], dtype=np.int64)
                expected = None
                for _ in range(3):
                    clear_used_kernel_names(runner._evaluator)
                    _, tokens = runner.run(prompt, 4)
                    if expected is None:
                        expected = tokens.copy()
                    self.assertEqualArray(tokens, expected)
                    self.assertEqualArray(tokens[: prompt.shape[1]], prompt[0])
                    self.assertIn("MatMul.prepared_b", used_kernel_names(runner._evaluator))

                changed_prompt = np.array([[2, 1]], dtype=np.int64)
                for _ in range(2):
                    _, tokens = runner.run(changed_prompt, 3)
                    self.assertEqual(tokens.shape, (5,))
                    self.assertEqualArray(tokens[:2], changed_prompt[0])

    def test_pipeline_generates_same_tokens(self):
        expected = self._measure("onnx-light-cpu")["tokens"]
        self.assertEqual(self._measure("onnx-light-pipeline")["tokens"], expected)

    @unittest.skipIf(
        importlib.util.find_spec("onnxruntime_genai") is None, "onnxruntime-genai is missing"
    )
    def test_genai_generates_same_tokens(self):
        expected = self._measure("onnx-light-cpu")["tokens"]
        self.assertEqual(self._measure("onnxruntime-genai")["tokens"], expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
