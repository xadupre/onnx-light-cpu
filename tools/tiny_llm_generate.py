#!/usr/bin/env python3
"""Compare LLM generation with onnxruntime-genai and onnx-light + onnx-light-cpu.

Both runtimes generate a few greedy tokens from the same random prompt with
their native generation loop: ``og.Generator`` for onnxruntime-genai and the
``Generate`` path of onnx-light (``GenerationState``) with onnx-light-cpu
kernels. Prefill covers the prompt and the first generated token; decode is
the latency of each following token. onnx-light optimizes the graph with its
standard patterns and keeps the KV caches in persistent bindings.
``onnx-light-cpu`` reuses one generation state and resets it between runs;
``onnx-light-pipeline`` saves the optimized model in a ``PipelineProto``, loads
it once with ``LoadedRuntimePipeline`` and starts a fresh state for every run. FP32 exports
can be converted to FLOAT16 or BFLOAT16 when requested.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

try:
    from .tiny_llm import (
        CACHE_INPUT,
        DTYPES,
        _convert_model,
        _model_path,
        _numpy_dtype,
        _source_dtype,
    )
except ImportError:
    from tiny_llm import (
        CACHE_INPUT,
        DTYPES,
        _convert_model,
        _model_path,
        _numpy_dtype,
        _source_dtype,
    )

BACKENDS = ("onnxruntime-genai", "onnx-light-cpu", "onnx-light-pipeline")


def _progress(verbose, message, *, level=1):
    if verbose >= level:
        print(f"[tiny_llm_generate] {message}", file=sys.stderr, flush=True)


def _cache_bindings(model):
    """Returns the ``past_key_values.*`` inputs mapped to their ``present.*`` outputs."""
    outputs = {value.name for value in model.graph.output}
    bindings = {}
    for value in model.graph.input:
        match = CACHE_INPUT.fullmatch(value.name)
        if match is None:
            continue
        present = "present.{}.{}".format(*match.groups())
        if present not in outputs:
            raise ValueError(f"Missing output {present} for {value.name}.")
        bindings[value.name] = present
    if not bindings:
        raise ValueError("Expected past_key_values.<layer>.<key|value> cache inputs.")
    return bindings


def _model_info(model_path):
    from onnx_light.onnx import load

    model = load(str(model_path), load_external_data=False)
    graph = model.graph
    bindings = _cache_bindings(model)
    dims = {}
    for value in graph.input:
        if value.name in bindings:
            shape = value.type.tensor_type.shape.dim
            if len(shape) != 4 or shape[1].dim_value <= 0 or shape[3].dim_value <= 0:
                raise ValueError(f"{value.name} must be [batch, heads, past_length, head_size]")
            dims[value.name] = (shape[1].dim_value, shape[3].dim_value)
    if len(set(dims.values())) != 1:
        raise ValueError(f"Cache inputs have different head counts or sizes: {dims}")
    kv_heads, head_size = next(iter(dims.values()))
    logits = next((value for value in graph.output if value.name == "logits"), None)
    vocab_size = logits.type.tensor_type.shape.dim[-1].dim_value if logits else 0
    if vocab_size <= 0:
        raise ValueError("logits must have a static positive vocabulary size.")
    heads = kv_heads
    for node in graph.node:
        if node.op_type in ("Attention", "GroupQueryAttention", "MultiHeadAttention"):
            for attribute in node.attribute:
                if attribute.name in ("q_num_heads", "num_heads"):
                    heads = attribute.i
            break
    locations = {
        entry.value
        for tensor in graph.initializer
        for entry in tensor.external_data
        if entry.key == "location"
    }
    return {
        "layers": len(bindings) // 2,
        "kv_heads": kv_heads,
        "heads": heads,
        "head_size": head_size,
        "vocab_size": vocab_size,
        "external_data": sorted(locations),
    }


def _genai_directory(model_path, directory, info, threads, total_length):
    """Creates a folder with ``genai_config.json`` and links to the model files."""
    folder = directory / f"genai-{model_path.stem}-{threads}"
    folder.mkdir(exist_ok=True)
    for name in [model_path.name, *info["external_data"]]:
        link = folder / name
        if not link.exists():
            link.symlink_to(model_path.parent / name)
    config = {
        "model": {
            "bos_token_id": 0,
            "context_length": total_length,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "intra_op_num_threads": threads,
                    "provider_options": [],
                },
                "filename": model_path.name,
                "head_size": info["head_size"],
                "hidden_size": info["heads"] * info["head_size"],
                "inputs": {
                    "input_ids": "input_ids",
                    "attention_mask": "attention_mask",
                    "position_ids": "position_ids",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "num_attention_heads": info["heads"],
                "num_hidden_layers": info["layers"],
                "num_key_value_heads": info["kv_heads"],
            },
            "eos_token_id": 0,
            "pad_token_id": 0,
            "type": "llama",
            "vocab_size": info["vocab_size"],
        },
        "search": {
            "do_sample": False,
            "max_length": total_length,
            "min_length": total_length,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": False,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
        },
    }
    (folder / "genai_config.json").write_text(json.dumps(config, indent=2))
    return folder


class _GenaiRunner:
    def __init__(self, model_path, directory, info, threads, total_length):
        import onnxruntime_genai as og

        folder = _genai_directory(model_path, directory, info, threads, total_length)
        self._og = og
        self._model = og.Model(og.Config(str(folder)))
        self._params = og.GeneratorParams(self._model)
        self._params.set_search_options(
            do_sample=False, max_length=total_length, min_length=total_length
        )

    def run(self, prompt, new_tokens):
        generator = self._og.Generator(self._model, self._params)
        started = perf_counter()
        # append_tokens runs the prompt; the first generate_next_token only selects a token.
        generator.append_tokens(prompt)
        generator.generate_next_token()
        timings = [perf_counter() - started]
        for _ in range(new_tokens - 1):
            started = perf_counter()
            generator.generate_next_token()
            timings.append(perf_counter() - started)
        return timings, np.asarray(generator.get_sequence(0), dtype=np.int64)


class _OnnxLightRunner:
    def __init__(self, model_path, info, threads, cache_dtype, pipeline_path=None):
        from onnx_light.onnx import load
        from onnx_light.onnx.reference import ReferenceEvaluator
        from onnx_light.onnx_core import optimization
        from onnx_light.onnx_py._onnxpykernels import runtime
        from onnx_light_cpu import register_kernels_for_session

        if not hasattr(runtime.GenerationState, "prepare"):
            raise RuntimeError(
                "Generation benchmarking requires onnx-light with GenerationState.prepare(); "
                "update and rebuild onnx-light."
            )
        if pipeline_path is not None and not hasattr(runtime, "LoadedRuntimePipeline"):
            raise RuntimeError(
                "Pipeline benchmarking requires onnx-light with runtime.LoadedRuntimePipeline; "
                "update and rebuild onnx-light."
            )
        model = load(str(model_path), load_external_data=True)
        bindings = _cache_bindings(model)
        declared = {value.name: value.type for value in model.graph.output}
        patterns = [
            pattern.name
            for pattern in optimization.registered_patterns()
            if pattern.device == optimization.Device.kUndefined
        ]
        with contextlib.suppress(TypeError):
            patterns.append(optimization.TransposeMatMulPattern(allow_reshape=True))
        options = optimization.ModelOptimizationOptions()
        options.patterns = patterns
        model = optimization.optimize_model(model, options)
        # The optimizer may rewrite present.* to [..., sequence_len, ...], tying the cache
        # length to input_ids; the persistent state then rejects decode steps.
        for value in model.graph.output:
            if value.name in declared:
                value.type.CopyFrom(declared[value.name])
        for past, present in bindings.items():
            binding = model.graph.persistent_bindings.add()
            binding.input_name = past
            binding.output_name = present
        self._evaluator = ReferenceEvaluator(
            model, cpu_execution={"num_threads": threads, "affinity_policy": "none"}
        )
        self._evaluator._ctx.release_intermediates = True
        register_kernels_for_session(self._evaluator)
        self._runtime = runtime
        self._pipeline = None
        if pipeline_path is not None:
            from onnx_light.onnx import PipelineProto, save

            save(PipelineProto(prefill=model), str(pipeline_path))
            del model
            # Stages are prepared once here; requests share this preparation store.
            self._pipeline = runtime.LoadedRuntimePipeline(
                str(pipeline_path), self._evaluator._ctx, self._evaluator._session_options
            )
        self._state = None
        self._prompt = None
        self._caches = {
            name: np.empty((1, info["kv_heads"], 0, info["head_size"]), dtype=cache_dtype)
            for name in bindings
        }

    def run(self, prompt, new_tokens):
        evaluator = self._evaluator
        feeds = {"input_ids": prompt, **self._caches}
        options = self._runtime.GenerationOptions()
        options.max_new_tokens = new_tokens
        if self._pipeline is not None:
            self._state = None
            self._state = self._runtime.GenerationState(
                self._pipeline, evaluator._ctx, feeds, options
            )
        elif self._state is None or not np.array_equal(prompt, self._prompt):
            self._state = self._runtime.GenerationState(
                evaluator._model, evaluator._ctx, feeds, options, evaluator._session_options
            )
            self._prompt = prompt.copy()
        else:
            self._state.reset()
        # Native preparation is untimed, like constructing the GenAI model/generator.
        self._state.prepare()
        timings = []
        for _ in range(new_tokens):
            started = perf_counter()
            tokens = self._state.generate(1)
            timings.append(perf_counter() - started)
        return timings, np.from_dlpack(tokens).reshape(-1).astype(np.int64)


def _measure_backend(
    backend, model, directory, threads, prompt_length, new_tokens, repeat, warmup, dtype, verbose
):
    model_path = _model_path(model, directory, dtype, _source_dtype(model))
    info = _model_info(model_path)
    total_length = prompt_length + new_tokens
    label = f"{backend} {dtype}, {threads} threads"
    _progress(verbose, f"{label}: initializing session", level=2)
    try:
        if backend == "onnxruntime-genai":
            runner = _GenaiRunner(model_path, directory, info, threads, total_length)
        else:
            pipeline_path = None
            if backend == "onnx-light-pipeline":
                pipeline_path = directory / f"{model_path.stem}-{threads}.pipeline"
            runner = _OnnxLightRunner(
                model_path, info, threads, _numpy_dtype(dtype), pipeline_path
            )
    except Exception as error:
        if backend != "onnxruntime-genai":
            raise
        return {"unsupported": str(error).splitlines()[0]}
    prompt = np.load(directory / "prompt.npy")
    if warmup:
        _progress(verbose, f"{label}: {warmup} warmup generations", level=2)
    for _ in range(warmup):
        runner.run(prompt, new_tokens)
    _progress(verbose, f"{label}: {repeat} timed generations", level=2)
    prefill, decode = [], []
    for _ in range(repeat):
        timings, tokens = runner.run(prompt, new_tokens)
        prefill.append(timings[0])
        decode.extend(timings[1:])
    return {
        "prefill": float(np.median(prefill)) * 1000,
        "decode": float(np.median(decode)) * 1000 if decode else float("nan"),
        "tokens": tokens[prompt_length:].tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="FP32 or FP16 ONNX LLM with past/present KV caches"
    )
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument(
        "--new-tokens",
        type=int,
        default=10,
        help="Consecutive greedy tokens generated per run, the first one ends prefill",
    )
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[4],
        metavar="N",
        help="Intra-op thread counts to compare for both runtimes (default: 4)",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Show benchmark progress on stderr; repeat (-vv) for phase details",
    )
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=DTYPES,
        help="Precisions to benchmark (default: model precision); FP32 models can be converted",
    )
    args = parser.parse_args(argv)
    if min(args.prompt_length, args.repeat) <= 0:
        parser.error("prompt length and repeat must be positive")
    if args.new_tokens < 2:
        parser.error("--new-tokens must be at least 2 to measure decode")
    if min(args.threads) <= 0:
        parser.error("--threads values must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")

    thread_counts = list(dict.fromkeys(args.threads))
    model = args.model.resolve(strict=True)
    _progress(args.verbose, f"Reading model {model}")
    source_dtype = _source_dtype(model)
    dtypes = args.dtype or [source_dtype]
    if source_dtype == "float16" and any(dtype != source_dtype for dtype in dtypes):
        parser.error("A native FP16 model can only be benchmarked with --dtype float16.")
    vocab_size = _model_info(model)["vocab_size"]
    with TemporaryDirectory(prefix="onnx-light-cpu-tiny-llm-generate-") as workdir:
        directory = Path(workdir)
        for dtype in dtypes:
            if dtype != source_dtype:
                _progress(args.verbose, f"Converting model to {dtype}")
                _convert_model(model, _model_path(model, directory, dtype, source_dtype), dtype)
        prompt = np.random.default_rng(42).integers(
            0, vocab_size, size=(1, args.prompt_length), dtype=np.int64
        )
        np.save(directory / "prompt.npy", prompt)
        timings = {}
        for thread_index, threads in enumerate(thread_counts):
            backends = BACKENDS if thread_index % 2 == 0 else tuple(reversed(BACKENDS))
            for dtype in dtypes:
                for backend in backends:
                    _progress(args.verbose, f"Benchmarking {backend} {dtype} ({threads} threads)")
                    # Each backend has its own process and thread pool.
                    with ProcessPoolExecutor(
                        max_workers=1, mp_context=get_context("spawn")
                    ) as pool:
                        timings[threads, dtype, backend] = pool.submit(
                            _measure_backend,
                            backend,
                            model,
                            directory,
                            threads,
                            args.prompt_length,
                            args.new_tokens,
                            args.repeat,
                            args.warmup,
                            dtype,
                            args.verbose,
                        ).result()
    thread_summary = ", ".join(map(str, thread_counts))
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, {args.new_tokens} greedy tokens, "
        f"{thread_summary} threads, {args.warmup} warmups, {args.repeat} runs; median latency "
        "(prefill includes the first token, decode is per following token)."
    )
    print(f"{'Threads':>7} {'DType':<9} {'Backend':<19} {'Prefill (ms)':>12} {'Decode (ms)':>12}")
    for (threads, dtype, backend), result in timings.items():
        label = f"{threads:7} {dtype:<9} {backend:<19}"
        if "unsupported" in result:
            print(f"{label} {'n/a':>12} {'n/a':>12}  ({result['unsupported']})")
            continue
        print(f"{label} {result['prefill']:12.3f} {result['decode']:12.3f}")
    for threads, dtype in product(thread_counts, dtypes):
        genai = timings[threads, dtype, BACKENDS[0]]
        if "unsupported" in genai:
            continue
        for backend in BACKENDS[1:]:
            light = timings[threads, dtype, backend]
            if genai["tokens"] != light["tokens"]:
                print(
                    f"Validation warning: {dtype} ({threads} threads) generated tokens differ: "
                    f"onnxruntime-genai {genai['tokens']}, {backend} {light['tokens']}"
                )
            print(
                f"Speedup {dtype} (GenAI / {backend}), {threads} threads: "
                f"prefill {genai['prefill'] / light['prefill']:.3f}x, "
                f"decode {genai['decode'] / light['decode']:.3f}x"
            )


if __name__ == "__main__":
    main()
