import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx_light.ext_test_case import ExtTestCase

from tools.tiny_llm_generate import _measure_backend
from unittests.python.test_tiny_llm_benchmark import _make_model


class TestTinyLlmGenerateBenchmark(ExtTestCase):
    def _measure(self, backend):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, external_data=True, layers=2)
            prompt = np.array([[1, 5, 2]], dtype=np.int64)
            np.save(directory / "prompt.npy", prompt)
            return _measure_backend(backend, model, directory, 1, 3, 4, 2, 1, "float32", 0)

    def test_onnx_light_generates_prefill_and_decode(self):
        result = self._measure("onnx-light-cpu")
        self.assertEqual(set(result), {"prefill", "decode", "tokens"})
        self.assertEqual(len(result["tokens"]), 4)
        self.assertGreater(result["prefill"], 0)
        self.assertGreater(result["decode"], 0)

    @unittest.skipIf(
        importlib.util.find_spec("onnxruntime_genai") is None, "onnxruntime-genai is missing"
    )
    def test_genai_generates_same_tokens(self):
        expected = self._measure("onnx-light-cpu")["tokens"]
        self.assertEqual(self._measure("onnxruntime-genai")["tokens"], expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
