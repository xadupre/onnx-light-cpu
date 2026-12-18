#!/usr/bin/env python3
"""Compare generation with onnxruntime-genai and onnx-light-cpu.

The model is a local ONNX file or is generated from a Hugging Face model ID
with the yobx block builder.

Both runtimes generate a few greedy tokens from the same random prompt with
their native generation loop: ``og.Generator`` for onnxruntime-genai and the
``Generate`` path of onnx-light (``GenerationState``) with onnx-light-cpu
kernels. Prefill covers the prompt and the first generated token; decode is
the latency of each following token. onnx-light optimizes the graph with its
standard patterns and keeps the KV caches in persistent bindings.
Both onnx-light modes reset and reuse the generation state between runs.
``onnx-light-pipeline`` saves the optimized model in a ``PipelineProto`` and
loads it once with ``LoadedRuntimePipeline``.
The supplied model is used unchanged, at its native precision.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

try:
    from ._model_generation import add_model_arguments, help_example, resolve_model
    from .benchmark_model import CACHE_INPUT, _numpy_dtype, _source_dtype
except ImportError:
    from _model_generation import add_model_arguments, help_example, resolve_model
    from benchmark_model import CACHE_INPUT, _numpy_dtype, _source_dtype

BACKENDS = ("onnxruntime-genai", "onnx-light-cpu", "onnx-light-pipeline")


def _progress(verbose, message, *, level=1):
    if verbose >= level:
        print(f"[benchmark_model_generate] {message}", file=sys.stderr, flush=True)


def _decode_progress(verbose, new_tokens, prefill):
    if new_tokens > 1:
        _progress(
            verbose,
            f"Prefill took {prefill * 1000:.1f} ms; decoding {new_tokens - 1} tokens",
            level=2,
        )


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
        link.parent.mkdir(parents=True, exist_ok=True)
        target = (model_path.parent / name).resolve(strict=True)
        if link.is_symlink():
            if link.resolve() != target:
                raise ValueError(f"GenAI benchmark link {link} does not point to {target}")
        elif link.exists():
            raise ValueError(f"GenAI benchmark path {link} exists and is not a symlink")
        else:
            try:
                link_target = os.path.relpath(target, start=link.parent.resolve())
            except ValueError:
                link_target = target
            link.symlink_to(link_target)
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

    def run(self, prompt, new_tokens, *, verbose=0):
        _progress(verbose, "Creating GenAI generator", level=2)
        generator = self._og.Generator(self._model, self._params)
        _progress(verbose, f"Running prefill ({prompt.shape[1]} prompt tokens)", level=2)
        started = perf_counter()
        # append_tokens runs the prompt; the first generate_next_token only selects a token.
        generator.append_tokens(prompt)
        generator.generate_next_token()
        timings = [perf_counter() - started]
        _decode_progress(verbose, new_tokens, timings[0])
        for _ in range(new_tokens - 1):
            started = perf_counter()
            generator.generate_next_token()
            timings.append(perf_counter() - started)
        return timings, np.asarray(generator.get_sequence(0), dtype=np.int64)


class _OnnxLightRunner:
    def __init__(self, model_path, info, threads, cache_dtype, pipeline_path=None, *, verbose=0):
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
        _progress(verbose, "Loading model and external weights", level=2)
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
        _progress(verbose, "Optimizing graph", level=2)
        model = optimization.optimize_model(model, options)
        # The optimizer may rewrite present.* to [..., sequence_len, ...], tying the cache
        # length to input_ids; the persistent state then rejects decode steps.
        for value in model.graph.output:
            if value.name in declared:
                value.type.CopyFrom(declared[value.name])
        # Block exports already declare their cache bindings.
        existing = {b.input_name: b.output_name for b in model.graph.persistent_bindings}
        for past, present in bindings.items():
            if past in existing:
                if existing[past] != present:
                    raise ValueError(f"{past} is bound to {existing[past]}, expected {present}.")
                continue
            binding = model.graph.persistent_bindings.add()
            binding.input_name = past
            binding.output_name = present
        _progress(verbose, "Creating onnx-light session", level=2)
        self._evaluator = ReferenceEvaluator(
            model, cpu_execution={"num_threads": threads, "affinity_policy": "none"}
        )
        self._evaluator._ctx.release_intermediates = True
        register_kernels_for_session(self._evaluator)
        self._runtime = runtime
        self._pipeline = None
        if pipeline_path is not None:
            from onnx_light.onnx import PipelineProto, save

            _progress(verbose, "Saving optimized pipeline", level=2)
            save(PipelineProto(prefill=model), str(pipeline_path))
            del model
            # Stages are prepared once here; requests share this preparation store.
            _progress(verbose, "Loading and preparing optimized pipeline", level=2)
            self._pipeline = runtime.LoadedRuntimePipeline(
                str(pipeline_path), self._evaluator._ctx, self._evaluator._session_options
            )
        self._state = None
        self._prompt = None
        self._new_tokens = None
        self._caches = {
            name: np.empty((1, info["kv_heads"], 0, info["head_size"]), dtype=cache_dtype)
            for name in bindings
        }

    def run(self, prompt, new_tokens, *, verbose=0):
        if (
            self._state is not None
            and new_tokens == self._new_tokens
            and np.array_equal(prompt, self._prompt)
        ):
            self._state.reset()
        else:
            evaluator = self._evaluator
            feeds = {"input_ids": prompt, **self._caches}
            options = self._runtime.GenerationOptions()
            options.max_new_tokens = new_tokens
            if self._pipeline is None:
                self._state = self._runtime.GenerationState(
                    evaluator._model, evaluator._ctx, feeds, options, evaluator._session_options
                )
            else:
                self._state = self._runtime.GenerationState(
                    self._pipeline, evaluator._ctx, feeds, options
                )
            self._prompt = prompt.copy()
            self._new_tokens = new_tokens
        # Native preparation is untimed, like constructing the GenAI model/generator.
        _progress(verbose, "Preparing generation state", level=2)
        self._state.prepare()
        _progress(verbose, f"Running prefill ({prompt.shape[1]} prompt tokens)", level=2)
        timings = []
        for index in range(new_tokens):
            started = perf_counter()
            tokens = self._state.generate(1)
            timings.append(perf_counter() - started)
            if index == 0:
                _decode_progress(verbose, new_tokens, timings[0])
        return timings, np.from_dlpack(tokens).reshape(-1).astype(np.int64)


def _measure_backend(
    backend, model, directory, threads, prompt_length, new_tokens, repeat, warmup, verbose
):
    model_path = model
    info = _model_info(model_path)
    total_length = prompt_length + new_tokens
    label = f"{backend}, {threads} threads"
    _progress(verbose, f"{label}: initializing session")
    try:
        if backend == "onnxruntime-genai":
            runner = _GenaiRunner(model_path, directory, info, threads, total_length)
        else:
            pipeline_path = None
            if backend == "onnx-light-pipeline":
                pipeline_path = directory / f"{model_path.stem}-{threads}.pipeline"
            runner = _OnnxLightRunner(
                model_path,
                info,
                threads,
                _numpy_dtype(_source_dtype(model_path)),
                pipeline_path,
                verbose=verbose,
            )
    except Exception as error:
        if backend != "onnxruntime-genai":
            raise
        return {"unsupported": str(error).splitlines()[0]}
    prompt = np.load(directory / "prompt.npy")
    if warmup:
        _progress(verbose, f"{label}: {warmup} warmup generations")
    for index in range(warmup):
        _progress(verbose, f"{label}: warmup {index + 1}/{warmup}", level=2)
        runner.run(prompt, new_tokens, verbose=verbose)
    _progress(verbose, f"{label}: {repeat} timed generations")
    prefill, decode = [], []
    for index in range(repeat):
        _progress(verbose, f"{label}: timed generation {index + 1}/{repeat}", level=2)
        timings, tokens = runner.run(prompt, new_tokens, verbose=verbose)
        prefill.append(timings[0])
        decode.extend(timings[1:])
    return {
        "prefill": float(np.median(prefill)) * 1000,
        "decode": float(np.median(decode)) * 1000 if decode else float("nan"),
        "tokens": tokens[prompt_length:].tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=help_example("benchmark_model_generate")
    )
    add_model_arguments(parser)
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
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=1,
        help="Add model setup and per-generation details to stderr",
    )
    progress.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        const=0,
        dest="verbose",
        help="Hide benchmark progress on stderr (the final report is still printed)",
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
    model = resolve_model(args, parser, lambda message: _progress(args.verbose, message))
    _progress(args.verbose, f"Reading model {model}")
    vocab_size = _model_info(model)["vocab_size"]
    with TemporaryDirectory(prefix="onnx-light-cpu-benchmark-model-generate-") as workdir:
        directory = Path(workdir)
        prompt = np.random.default_rng(42).integers(
            0, vocab_size, size=(1, args.prompt_length), dtype=np.int64
        )
        np.save(directory / "prompt.npy", prompt)
        timings = {}
        total = len(thread_counts) * len(BACKENDS)
        for thread_index, threads in enumerate(thread_counts):
            backends = BACKENDS if thread_index % 2 == 0 else tuple(reversed(BACKENDS))
            for backend in backends:
                label = f"{backend} ({threads} threads)"
                _progress(args.verbose, f"[{len(timings) + 1}/{total}] Benchmarking {label}")
                started = perf_counter()
                # Each backend has its own process and thread pool.
                with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                    result = pool.submit(
                        _measure_backend,
                        backend,
                        model,
                        directory,
                        threads,
                        args.prompt_length,
                        args.new_tokens,
                        args.repeat,
                        args.warmup,
                        args.verbose,
                    ).result()
                timings[threads, backend] = result
                if "unsupported" in result:
                    _progress(args.verbose, f"{label}: unsupported ({result['unsupported']})")
                else:
                    _progress(
                        args.verbose,
                        f"{label}: done in {perf_counter() - started:.2f} s; "
                        f"prefill {result['prefill']:.1f} ms, decode {result['decode']:.1f} ms",
                    )
    thread_summary = ", ".join(map(str, thread_counts))
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, {args.new_tokens} greedy tokens, "
        f"{thread_summary} threads, {args.warmup} warmups, {args.repeat} runs; median latency "
        "(prefill includes the first token, decode is per following token)."
    )
    print(f"{'Threads':>7} {'Backend':<19} {'Prefill (ms)':>12} {'Decode (ms)':>12}")
    for (threads, backend), result in timings.items():
        label = f"{threads:7} {backend:<19}"
        if "unsupported" in result:
            print(f"{label} {'n/a':>12} {'n/a':>12}  ({result['unsupported']})")
            continue
        print(f"{label} {result['prefill']:12.3f} {result['decode']:12.3f}")
    for threads in thread_counts:
        genai = timings[threads, BACKENDS[0]]
        if "unsupported" in genai:
            continue
        for backend in BACKENDS[1:]:
            light = timings[threads, backend]
            if genai["tokens"] != light["tokens"]:
                print(
                    f"Validation warning: ({threads} threads) generated tokens differ: "
                    f"onnxruntime-genai {genai['tokens']}, {backend} {light['tokens']}"
                )
            print(
                f"Speedup (GenAI / {backend}), {threads} threads: "
                f"prefill {genai['prefill'] / light['prefill']:.3f}x, "
                f"decode {genai['decode'] / light['decode']:.3f}x"
            )


if __name__ == "__main__":
    main()
