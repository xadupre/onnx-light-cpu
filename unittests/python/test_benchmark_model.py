import argparse
import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx_light.ext_test_case import ExtTestCase
from onnx_light.onnx import TensorProto, helper, load, numpy_helper, save

from tools_ol_cpu._model_generation import (
    YOBX_DIRECTORY,
    add_model_arguments,
    generated_model_path,
    resolve_model,
    resolve_model_precisions,
)
from tools_ol_cpu.benchmark_model import _measure_backend, _prepare_inputs, main

PAST_KEY = "past_key_values.0.key"
PAST_VALUE = "past_key_values.0.value"


def _make_model(
    path,
    external_data=False,
    dtype="float32",
    layers=1,
    *,
    position_ids=True,
    bindings=False,
    rotary=False,
):
    rng = np.random.default_rng(0)
    fp_type = {
        "float32": TensorProto.FLOAT,
        "float16": TensorProto.FLOAT16,
        "bfloat16": TensorProto.BFLOAT16,
    }[dtype]
    if dtype == "bfloat16":
        import ml_dtypes

        dtype = ml_dtypes.bfloat16
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "sequence"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "total"]),
    ]
    if position_ids:
        inputs.append(
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, "sequence"])
        )
    outputs = [helper.make_tensor_value_info("logits", fp_type, [1, "sequence", 7])]
    activation = "rotary_hidden" if rotary else "hidden"
    nodes = [
        helper.make_node("Gather", ["embedding", "input_ids"], ["hidden"]),
        helper.make_node("MatMul", [activation, "weight"], ["logits"]),
        helper.make_node("Unsqueeze", [activation, "axes"], ["cache"]),
    ]
    if rotary:
        nodes[1:1] = [
            helper.make_node("Cast", ["position_ids"], ["positions_float"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["positions_float", "rotary.inv_freq"], ["freqs"]),
            helper.make_node("Cos", ["freqs"], ["cos_float"]),
            helper.make_node("Cast", ["cos_float"], ["cos"], to=fp_type),
            helper.make_node("Unsqueeze", ["cos", "last_axis"], ["cos_expanded"]),
            helper.make_node("Add", ["hidden", "cos_expanded"], ["rotary_hidden"]),
        ]
    for layer in range(layers):
        cache = "cache" if layer == 0 else "negative_cache"
        if layer == 1:
            nodes.append(helper.make_node("Neg", ["cache"], [cache]))
        for kind in ("key", "value"):
            past, present = f"past_key_values.{layer}.{kind}", f"present.{layer}.{kind}"
            inputs.append(helper.make_tensor_value_info(past, fp_type, [1, 1, "past", 4]))
            outputs.append(helper.make_tensor_value_info(present, fp_type, [1, 1, "total", 4]))
            nodes.append(helper.make_node("Concat", [past, cache], [present], axis=2))
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "tiny-llm-benchmark-test",
            inputs,
            outputs,
            initializer=[
                numpy_helper.from_array(
                    rng.standard_normal((7, 4)).astype(dtype), name="embedding"
                ),
                numpy_helper.from_array(rng.standard_normal((4, 7)).astype(dtype), name="weight"),
                numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    if rotary:
        model.graph.initializer.extend(
            [
                numpy_helper.from_array(np.array(0.01, dtype=np.float32), name="rotary.inv_freq"),
                numpy_helper.from_array(np.array([-1], dtype=np.int64), name="last_axis"),
            ]
        )
    if bindings:
        for layer in range(layers):
            for kind in ("key", "value"):
                binding = model.graph.persistent_bindings.add()
                binding.input_name = f"past_key_values.{layer}.{kind}"
                binding.output_name = f"present.{layer}.{kind}"
    save(model, str(path), save_as_external_data=external_data, size_threshold=64)


class TestBenchmarkModel(ExtTestCase):
    def test_prefill_and_decode_share_reference_cache(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model)
            _prepare_inputs(model, directory, prompt_length=3, threads=1)
            with (
                np.load(directory / "prefill-inputs.npz") as prefill,
                np.load(directory / "prefill-expected.npz") as expected,
                np.load(directory / "decode-inputs.npz") as decode,
            ):
                self.assertEqual(prefill[PAST_KEY].shape, (1, 1, 0, 4))
                self.assertEqual(prefill["input_ids"].shape, (1, 3))
                self.assertEqual(decode["input_ids"].shape, (1, 1))
                self.assertEqual(decode["attention_mask"].shape, (1, 4))
                self.assertEqual(decode["position_ids"].tolist(), [[3]])
                for name, output in (
                    (PAST_KEY, "present.0.key"),
                    (PAST_VALUE, "present.0.value"),
                ):
                    np.testing.assert_array_equal(decode[name], expected[output])
            for backend in ("onnxruntime", "onnx-light-cpu"):
                result = _measure_backend(backend, model, directory, 1, 2, 1)
                self.assertEqual(
                    set(result), {"prefill", "decode", "prefill_error", "decode_error"}
                )
                self.assertGreater(result["prefill"], 0)
                self.assertGreater(result["decode"], 0)

    def test_model_without_position_ids(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, position_ids=False)
            _prepare_inputs(model, directory, prompt_length=3, threads=1)
            for phase in ("prefill", "decode"):
                with np.load(directory / f"{phase}-inputs.npz") as inputs:
                    self.assertNotIn("position_ids", inputs)
            result = _measure_backend("onnx-light-cpu", model, directory, 1, 1, 0)
            self.assertGreater(result["prefill"], 0)
            self.assertGreater(result["decode"], 0)

    def test_external_weights_are_loaded(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, external_data=True)
            self.assertTrue(any(directory.glob("*.data")))
            _prepare_inputs(model, directory, prompt_length=3, threads=1)
            result = _measure_backend("onnx-light-cpu", model, directory, 1, 1, 0)
            self.assertEqual(set(result), {"prefill", "decode", "prefill_error", "decode_error"})

    def test_numerical_mismatch_is_not_benchmarked(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model)
            _prepare_inputs(model, directory, prompt_length=3, threads=1)
            archive_path = directory / "decode-expected.npz"
            with np.load(archive_path) as archive:
                expected = dict(archive)
            expected["logits"] = expected["logits"] + 1
            np.savez(archive_path, **expected)
            with self.assertRaisesRegex(AssertionError, "onnx-light-cpu float32 decode: logits"):
                _measure_backend("onnx-light-cpu", model, directory, 1, 1, 0)
            result = _measure_backend(
                "onnx-light-cpu", model, directory, 1, 1, 0, allow_mismatch=True
            )
            self.assertGreater(result["decode"], 0)
            self.assertEqual(list(result["mismatches"]), ["decode"])
            mismatch = result["mismatches"]["decode"]
            self.assertEqual(mismatch["counts"], {"logits": 7, "KV cache": 0})
            self.assertEqual(mismatch["totals"]["logits"], 7)

    def test_cli_compares_multiple_thread_counts(self):
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            _make_model(model)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools_ol_cpu.benchmark_model",
                    str(model),
                    "--prompt-length",
                    "3",
                    "--threads",
                    "1",
                    "2",
                    "--warmup",
                    "0",
                    "--repeat",
                    "2",
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[2],
                timeout=60,
            )
            self.assertIn("3 prompt tokens, 1, 2 threads, 0 warmups, 2 runs", result.stdout)
            self.assertIn("past_key_values.0.key    (1, 1, 0, 4)", result.stdout)
            self.assertIn("past_key_values.0.key    (1, 1, 3, 4)", result.stdout)
            self.assertIn("attention_mask           (1, 4)", result.stdout)
            self.assertIn("Prefill (ms)", result.stdout)
            self.assertIn("Decode (ms)", result.stdout)
            self.assertEqual(result.stderr.count("Preparing ONNX Runtime reference"), 1)
            self.assertIn("Reference: running prefill (3 prompt tokens", result.stderr)
            self.assertIn("Reference: running decode", result.stderr)
            self.assertIn("[4/4] Benchmarking onnxruntime float32 (2 threads)", result.stderr)
            self.assertNotIn("run 1/2 took", result.stderr)
            self.assertNotIn("[benchmark_model]", result.stdout)
            benchmark_order = [
                line.split("Benchmarking ", 1)[1]
                for line in result.stderr.splitlines()
                if "Benchmarking " in line
            ]
            self.assertEqual(
                benchmark_order,
                [
                    "onnxruntime float32 (1 threads)",
                    "onnx-light-cpu float32 (1 threads)",
                    "onnx-light-cpu float32 (2 threads)",
                    "onnxruntime float32 (2 threads)",
                ],
            )
            for threads in (1, 2):
                for backend in ("onnxruntime", "onnx-light-cpu"):
                    self.assertRegex(
                        result.stdout, rf"(?m)^ +{threads} float32 +{backend} +\d+\.\d+"
                    )
                    self.assertIn(
                        f"{backend} float32, {threads} threads, decode: 2 timed runs",
                        result.stderr,
                    )
                self.assertIn(f"Speedup float32 (ORT / CPU), {threads} threads", result.stdout)

    def test_cli_progress_levels(self):
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            _make_model(model)
            for flag in ("--quiet", "-vv"):
                with self.subTest(flag=flag):
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "tools_ol_cpu.benchmark_model",
                            str(model),
                            "--prompt-length",
                            "3",
                            "--threads",
                            "1",
                            "--warmup",
                            "1",
                            "--repeat",
                            "1",
                            flag,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                        cwd=Path(__file__).resolve().parents[2],
                        timeout=60,
                    )
                    self.assertIn("Speedup float32 (ORT / CPU)", result.stdout)
                    self.assertNotIn("[benchmark_model]", result.stdout)
                    if flag == "--quiet":
                        self.assertNotIn("[benchmark_model]", result.stderr)
                    else:
                        self.assertIn("onnx-light: registering CPU kernels", result.stderr)
                        self.assertIn("decode: warmup 1/1 complete", result.stderr)
                        self.assertIn("decode: run 1/1 took", result.stderr)

    def test_low_precision_conversion_runs_and_checks_against_fp32(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model)
            _prepare_inputs(
                model, directory, prompt_length=3, threads=1, dtypes=("float16", "bfloat16")
            )
            for dtype in ("float16", "bfloat16"):
                result = _measure_backend(
                    "onnx-light-cpu", model, directory, 1, repeat=1, warmup=0, dtype=dtype
                )
                self.assertGreater(result["prefill"], 0)
                self.assertGreater(result["decode"], 0)
                self.assertGreaterEqual(result["prefill_error"], 0)
                self.assertGreaterEqual(result["decode_error"], 0)

    def test_generated_rotary_precisions_use_direct_exports(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, rotary=True)
            for dtype in ("float16", "bfloat16"):
                destination = directory / f"precision-{dtype}" / "model.onnx"
                destination.parent.mkdir()
                _make_model(destination, dtype=dtype, rotary=True)
                graph = load(str(destination)).graph
                self.assertEqual(
                    next(t for t in graph.initializer if t.name == "rotary.inv_freq").data_type,
                    TensorProto.FLOAT,
                )
            precision_models = resolve_model_precisions(
                model, ("float16", "bfloat16"), lambda message: None
            )
            _prepare_inputs(
                model,
                directory,
                prompt_length=3,
                threads=1,
                dtypes=tuple(precision_models),
                precision_models=precision_models,
            )
            for dtype in precision_models:
                self.assertFalse((directory / f"model-{dtype}.onnx").exists())
                result = _measure_backend(
                    "onnx-light-cpu",
                    model,
                    directory,
                    1,
                    repeat=1,
                    warmup=0,
                    dtype=dtype,
                    precision_models=precision_models,
                )
                self.assertGreater(result["prefill"], 0)
                self.assertGreater(result["decode"], 0)

    def test_native_fp16_multi_layer_uses_all_reference_caches(self):
        with TemporaryDirectory() as workdir:
            directory = Path(workdir)
            model = directory / "model.onnx"
            _make_model(model, dtype="float16", layers=2)
            _prepare_inputs(model, directory, 3, 1, ("float16",), "float16")
            self.assertFalse((directory / "model-float16.onnx").exists())
            with (
                np.load(directory / "prefill-expected.npz") as expected,
                np.load(directory / "decode-inputs.npz") as decode,
            ):
                for layer in range(2):
                    for kind in ("key", "value"):
                        actual = decode[f"past_key_values.{layer}.{kind}"]
                        self.assertEqual(actual.dtype, np.dtype("float16"))
                        np.testing.assert_array_equal(actual, expected[f"present.{layer}.{kind}"])
            for backend in ("onnxruntime", "onnx-light-cpu"):
                result = _measure_backend(
                    backend, model, directory, 1, 1, 0, "float16", "float16"
                )
                self.assertGreater(result["prefill"], 0)
                self.assertGreater(result["decode"], 0)

    def test_invalid_timing_options(self):
        for options in (
            ["--prompt-length", "-1"],
            ["--threads", "1", "0"],
            ["--repeat", "-1"],
            ["--warmup", "-1"],
        ):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main(["unused.onnx", *options])
                self.assertEqual(raised.exception.code, 2)

    def test_model_source_options(self):
        for options, message in (
            ([], "either a local model or --model-id"),
            (["unused.onnx", "--model-id", "org/model"], "either a local model or --model-id"),
            (["unused.onnx", "--num-hidden-layers", "4"], "--num-hidden-layers requires"),
            (["unused.onnx", "--no-pretrained"], "--pretrained requires --model-id"),
            (["--model-id", "org/model", "--num-hidden-layers", "0"], "positive or -1"),
        ):
            with (
                self.subTest(options=options),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit) as raised,
            ):
                main(options)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, stderr.getvalue())

    def test_help_shows_four_layer_qwen2_example(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit):
            main(["--help"])
        self.assertIn("--model-id Qwen/Qwen2.5-0.5B-Instruct", stdout.getvalue())
        self.assertIn("--num-hidden-layers 4", stdout.getvalue())

    def test_existing_generated_model_is_not_regenerated(self):
        with TemporaryDirectory() as workdir:
            # The model ID does not exist, generating it would fail.
            model = generated_model_path("missing/model", False, 2, "float32", workdir)
            model.parent.mkdir(parents=True)
            _make_model(model)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(
                    [
                        "--model-id",
                        "missing/model",
                        "--num-hidden-layers",
                        "2",
                        "--model-cache",
                        workdir,
                        "--prompt-length",
                        "3",
                        "--threads",
                        "1",
                        "--warmup",
                        "0",
                        "--repeat",
                        "1",
                        "--quiet",
                    ]
                )
            self.assertIn("Speedup float32", stdout.getvalue())

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(name) is not None
            for name in ("torch", "transformers", "safetensors")
        )
        and (YOBX_DIRECTORY.is_dir() or importlib.util.find_spec("yobx") is not None),
        "torch, transformers and yobx are required",
    )
    def test_fresh_checkpoint_export_and_precision_cache(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM

        old_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        if old_offline is None:
            self.addCleanup(os.environ.pop, "HF_HUB_OFFLINE", None)
        else:
            self.addCleanup(os.environ.__setitem__, "HF_HUB_OFFLINE", old_offline)
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            source = root / "source"
            config = LlamaConfig(
                vocab_size=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
            original = LlamaForCausalLM(config).eval()
            with torch.no_grad():
                original.model.embed_tokens.weight.fill_(0.125)
            original.save_pretrained(source)

            parser = argparse.ArgumentParser()
            add_model_arguments(parser)
            args = parser.parse_args(
                [
                    "--model-id",
                    Path(os.path.relpath(source)).as_posix(),
                    "--pretrained",
                    "--model-dtype",
                    "float32",
                    "--num-hidden-layers",
                    "2",
                    "--model-cache",
                    str(root / "cache"),
                ]
            )
            messages = []
            model = resolve_model(args, parser, messages.append)
            precision = resolve_model_precisions(model, ("float16",), messages.append)["float16"]
            self.assertEqual(len([m for m in messages if m.startswith("Generating ")]), 2)

            for path, torch_dtype, onnx_dtype in (
                (model, torch.float32, TensorProto.FLOAT),
                (precision, torch.float16, TensorProto.FLOAT16),
            ):
                with self.subTest(path=path):
                    checkpoint = path.parent / "checkpoint"
                    self.assertEqual(AutoConfig.from_pretrained(checkpoint).num_hidden_layers, 2)
                    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
                        embedding = weights.get_tensor("model.embed_tokens.weight")
                        self.assertEqual(embedding.dtype, torch_dtype)
                        self.assertTrue(torch.all(embedding == 0.125).item())
                    graph = load(str(path), load_external_data=False).graph
                    cache_inputs = {
                        i.name for i in graph.input if i.name.startswith("past_key_values.")
                    }
                    self.assertEqual(
                        cache_inputs,
                        {
                            f"past_key_values.{i}.{kind}"
                            for i in range(2)
                            for kind in ("key", "value")
                        },
                    )
                    self.assertEqual(
                        next(
                            i for i in graph.input if i.name == PAST_KEY
                        ).type.tensor_type.elem_type,
                        onnx_dtype,
                    )
                    external = [
                        t for t in graph.initializer if t.data_location == TensorProto.EXTERNAL
                    ]
                    self.assertTrue(external)
                    for tensor in external:
                        self.assertEqual(tensor.data_type, onnx_dtype)
                        location = next(
                            e.value for e in tensor.external_data if e.key == "location"
                        )
                        self.assertTrue((path.parent / location).is_file())
                        self.assertTrue(
                            (path.parent / location).resolve().is_relative_to(checkpoint)
                        )

            source.rename(root / "unavailable-source")
            for path in (model, precision):
                (path.parent / "checkpoint").rename(path.parent / "unavailable-checkpoint")
            messages.clear()
            self.assertEqual(resolve_model(args, parser, messages.append), model)
            self.assertEqual(
                resolve_model_precisions(model, ("float16",), messages.append)["float16"],
                precision,
            )
            self.assertEqual(len([m for m in messages if m.startswith("Reusing ")]), 2)


if __name__ == "__main__":
    unittest.main()
