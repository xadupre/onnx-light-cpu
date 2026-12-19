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
    _genai_directory,
    _measure_backend,
    _model_info,
    main,
)
from test_benchmark_model import _make_model


class TestBenchmarkModelGenerate(ExtTestCase):
    def test_genai_relative_links_survive_moving_parent(self):
        with TemporaryDirectory() as workdir:
            root = Path(workdir) / "original"
            model = root / "export" / "model.onnx"
            model.parent.mkdir(parents=True)
            model.touch()
            (model.parent / "weights.bin").touch()
            info = {
                "external_data": ["weights.bin"],
                "heads": 2,
                "head_size": 4,
                "kv_heads": 1,
                "layers": 1,
                "vocab_size": 16,
            }
            folder = _genai_directory(model, root, info, 4, 16)
            for name in ("model.onnx", "weights.bin"):
                self.assertFalse((folder / name).readlink().is_absolute())
                self.assertEqual((folder / name).resolve(), (model.parent / name).resolve())
            moved = root.rename(Path(workdir) / "moved")
            model = moved / "export" / "model.onnx"
            folder = _genai_directory(model, moved, info, 4, 16)
            for name in ("model.onnx", "weights.bin"):
                self.assertEqual((folder / name).resolve(), (model.parent / name).resolve())

    def test_genai_links_external_data_in_subfolder(self):
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "export" / "model.onnx"
            (model.parent / "checkpoint").mkdir(parents=True)
            model.touch()
            (model.parent / "checkpoint" / "model.safetensors").touch()
            info = {
                "external_data": ["checkpoint/model.safetensors"],
                "heads": 2,
                "head_size": 4,
                "kv_heads": 1,
                "layers": 1,
                "vocab_size": 16,
            }
            folder = _genai_directory(model, root, info, 4, 16)
            link = folder / "checkpoint" / "model.safetensors"
            self.assertEqual(link.resolve(), (model.parent / link.relative_to(folder)).resolve())

    def test_genai_rejects_existing_non_symlink(self):
        for name in ("model.onnx", "weights.bin"):
            for is_directory in (False, True):
                with (
                    self.subTest(name=name, is_directory=is_directory),
                    TemporaryDirectory() as workdir,
                ):
                    root = Path(workdir)
                    model = root / "export" / "model.onnx"
                    model.parent.mkdir()
                    model.touch()
                    (model.parent / "weights.bin").touch()
                    folder = root / "genai-model-4"
                    folder.mkdir()
                    conflict = folder / name
                    if is_directory:
                        conflict.mkdir()
                    else:
                        conflict.touch()
                    info = {
                        "external_data": ["weights.bin"],
                        "heads": 2,
                        "head_size": 4,
                        "kv_heads": 1,
                        "layers": 1,
                        "vocab_size": 16,
                    }
                    with self.assertRaisesRegex(ValueError, "exists and is not a symlink"):
                        _genai_directory(model, root, info, 4, 16)

    def test_genai_rejects_links_to_another_model(self):
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            models = [root / precision / "model.onnx" for precision in ("int4", "fp16")]
            for model in models:
                model.parent.mkdir()
                model.touch()
            info = {
                "external_data": [],
                "heads": 2,
                "head_size": 4,
                "kv_heads": 1,
                "layers": 1,
                "vocab_size": 16,
            }
            directory = _genai_directory(models[0], root, info, 4, 16)
            self.assertEqual(_genai_directory(models[0], root, info, 4, 16), directory)
            with self.assertRaisesRegex(ValueError, "does not point to"):
                _genai_directory(models[1], root, info, 4, 16)
            self.assertEqual((directory / "model.onnx").resolve(), models[0].resolve())

    def _measure(self, backend, dtype="float32", bindings=False):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, external_data=True, layers=2, dtype=dtype, bindings=bindings)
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
            command = [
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
                "1",
                "--repeat",
                "2",
            ]
            for flags in ([], ["-v"], ["--quiet"]):
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        command + flags,
                        check=True,
                        capture_output=True,
                        text=True,
                        cwd=Path(__file__).resolve().parents[2],
                        timeout=60,
                    )
                    self.assertIn("Prefill (ms)", result.stdout)
                    self.assertIn("onnx-light-pipeline", result.stdout)
                    self.assertNotIn("DType", result.stdout)
                    self.assertNotIn("[benchmark_model_generate]", result.stdout)
                    if flags == ["--quiet"]:
                        self.assertNotIn("[benchmark_model_generate]", result.stderr)
                        continue
                    self.assertIn("[3/3] Benchmarking onnx-light-pipeline", result.stderr)
                    self.assertIn("onnx-light-cpu (1 threads): done in", result.stderr)
                    if flags == ["-v"]:
                        self.assertIn("Saving optimized pipeline", result.stderr)
                        self.assertIn("Loading and preparing optimized pipeline", result.stderr)
                        self.assertIn("onnx-light-cpu, 1 threads: warmup 1/1", result.stderr)
                        self.assertIn("Running prefill (3 prompt tokens)", result.stderr)
                        self.assertIn("decoding 2 tokens", result.stderr)
                        self.assertIn(
                            "onnx-light-cpu, 1 threads: timed generation 2/2", result.stderr
                        )
                    else:
                        self.assertNotIn("timed generation 2/2", result.stderr)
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

    def test_declared_persistent_bindings_are_reused(self):
        self.assertEqual(
            self._measure("onnx-light-cpu", bindings=True)["tokens"],
            self._measure("onnx-light-cpu")["tokens"],
        )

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
                        state = runner._state
                    else:
                        self.assertIs(runner._state, state)
                    self.assertEqualArray(tokens, expected)
                    self.assertEqualArray(tokens[: prompt.shape[1]], prompt[0])
                    self.assertIn("MatMul.prepared_b", used_kernel_names(runner._evaluator))

                changed_prompt = np.array([[2, 1]], dtype=np.int64)
                for _ in range(2):
                    _, tokens = runner.run(changed_prompt, 3)
                    self.assertEqual(tokens.shape, (5,))
                    self.assertEqualArray(tokens[:2], changed_prompt[0])

                _, tokens = runner.run(changed_prompt, 4)
                self.assertEqual(tokens.shape, (6,))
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
