#!/usr/bin/env python3
"""Compare LLM prefill and one-token decode on two CPU runtimes.

The model is a local ONNX file or is generated from a Hugging Face model ID
with the yobx block builder.

FP32 local models can be converted to FLOAT16 or BFLOAT16 when requested.
Generated models are exported directly at each requested precision. Native
FP16 exports are used unchanged. Every run uses the prompt and all KV caches
from the ONNX Runtime reference at the source precision. Both runtimes optimize
their graph first: ONNX Runtime by default, onnx-light with its standard patterns.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

try:
    from ._model_generation import (
        add_model_arguments,
        help_example,
        resolve_model,
        resolve_model_precisions,
    )
except ImportError:
    from _model_generation import (
        add_model_arguments,
        help_example,
        resolve_model,
        resolve_model_precisions,
    )

DTYPES = ("float32", "float16", "bfloat16")
# Tolerances cover the accumulated rounding of each precision.
TOLERANCES = {"float32": (3e-5, 3e-5), "float16": (1e-2, 5e-2), "bfloat16": (5e-2, 5e-1)}
BACKENDS = ("onnxruntime", "onnx-light-cpu")
CACHE_INPUT = re.compile(r"past_key_values\.(\d+)\.(key|value)")
REQUIRED_TOKEN_INPUTS = ("input_ids", "attention_mask")
TOKEN_INPUTS = (*REQUIRED_TOKEN_INPUTS, "position_ids")


def _progress(verbose, message, *, level=1):
    if verbose >= level:
        print(f"[benchmark_model] {message}", file=sys.stderr, flush=True)


def _numpy_dtype(dtype):
    if dtype == "bfloat16":
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(dtype)


def _source_dtype(model):
    from onnx_light.onnx import TensorProto, load

    graph = load(str(model), load_external_data=False).graph
    logits = next((value for value in graph.output if value.name == "logits"), None)
    if logits is not None and logits.type.HasField("tensor_type"):
        elem_type = logits.type.tensor_type.elem_type
        if elem_type == TensorProto.FLOAT:
            return "float32"
        if elem_type == TensorProto.FLOAT16:
            return "float16"
    raise ValueError("The source model must have a FLOAT or FLOAT16 logits output.")


def _model_path(model, directory, dtype, source_dtype="float32", precision_models=None):
    if precision_models and dtype in precision_models:
        return precision_models[dtype]
    return model if dtype == source_dtype else directory / f"model-{dtype}.onnx"


def _convert_model(model, destination, dtype, verbose=0):
    """Stores a copy of the FP32 model whose FLOAT tensors use ``dtype``."""
    import onnx_light.onnx.numpy_helper as onh
    from onnx_light.onnx import TensorProto, load, save

    target = {"float16": TensorProto.FLOAT16, "bfloat16": TensorProto.BFLOAT16}[dtype]
    _progress(verbose, "Conversion: loading model and external weights", level=2)
    converted = load(str(model), load_external_data=True)
    graph = converted.graph
    _progress(verbose, f"Conversion: casting FLOAT tensors to {dtype}", level=2)
    for value in [*graph.input, *graph.output, *graph.value_info]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type == 1:
            value.type.tensor_type.elem_type = target

    def cast(tensor):
        array = onh.to_array(tensor).astype(_numpy_dtype(dtype))
        return onh.from_array(array, name=str(tensor.name))

    initializers = [cast(t) if t.data_type == 1 else t for t in graph.initializer]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t") and attribute.t.data_type == 1:
                attribute.t.CopyFrom(cast(attribute.t))
    _progress(verbose, f"Conversion: writing {destination.name} and external weights", level=2)
    save(
        converted,
        str(destination),
        save_as_external_data=True,
        location=f"{destination.name}.data",
        size_threshold=1024,
    )


def _session(backend, model, threads, verbose=0):
    if backend == "onnxruntime":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        _progress(verbose, "ONNX Runtime: loading model and optimizing graph", level=2)
        return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    if backend != "onnx-light-cpu":
        raise ValueError(f"Unknown backend: {backend!r}")

    from onnx_light.onnx import load
    from onnx_light.onnx.reference import ReferenceEvaluator
    from onnx_light.onnx_core import optimization
    from onnx_light_cpu import register_kernels_for_session

    # ONNX Runtime optimizes its graph by default; apply onnx-light's standard patterns
    # too. Tied-embedding heads compute MatMul(x, Transpose(embedding)); the opt-in
    # reshape lets Gemm(transB=1) read the embedding instead of transposing it per run.
    session_options = {"cpu_execution": {"num_threads": threads, "affinity_policy": "none"}}
    if hasattr(optimization, "ModelOptimizationOptions"):
        patterns = [
            pattern.name
            for pattern in optimization.registered_patterns()
            if pattern.device == optimization.Device.kUndefined
        ]
        # Older onnx-light builds lack the opt-in reshape constructor argument.
        with contextlib.suppress(TypeError):
            patterns.append(optimization.TransposeMatMulPattern(allow_reshape=True))
        options = optimization.ModelOptimizationOptions()
        options.patterns = patterns
        session_options["optimize"] = options
    _progress(verbose, "onnx-light: loading model and external weights", level=2)
    loaded = load(str(model), load_external_data=True)
    _progress(verbose, "onnx-light: creating session and applying configured patterns", level=2)
    session = ReferenceEvaluator(loaded, **session_options)
    _progress(verbose, "onnx-light: registering CPU kernels", level=2)
    register_kernels_for_session(session)
    return session


def _token_feeds(input_ids, past_length, *, include_position_ids):
    total_length = past_length + input_ids.shape[1]
    feeds = {"input_ids": input_ids}
    if include_position_ids:
        feeds["position_ids"] = np.arange(past_length, total_length, dtype=np.int64)[None, :]
    feeds["attention_mask"] = np.ones((1, total_length), dtype=np.int64)
    return feeds


def _prepare_inputs(
    model,
    directory,
    prompt_length,
    threads,
    dtypes=("float32",),
    source_dtype="float32",
    verbose=0,
    precision_models=None,
):
    for dtype in dtypes:
        if dtype != source_dtype and dtype not in (precision_models or {}):
            _progress(verbose, f"Converting model from {source_dtype} to {dtype}")
            started = perf_counter()
            destination = _model_path(model, directory, dtype, source_dtype)
            _convert_model(model, destination, dtype, verbose)
            elapsed = perf_counter() - started
            _progress(verbose, f"Conversion to {dtype} complete in {elapsed:.2f} s")
    _progress(verbose, "Reference: initializing ONNX Runtime session")
    session = _session("onnxruntime", model, threads, verbose)
    inputs = {value.name: value for value in session.get_inputs()}
    output_metadata = {value.name: value for value in session.get_outputs()}
    if not set(REQUIRED_TOKEN_INPUTS).issubset(inputs) or "logits" not in output_metadata:
        raise ValueError("Expected input_ids, attention_mask and logits.")
    if any(inputs[name].type != "tensor(int64)" for name in TOKEN_INPUTS if name in inputs):
        raise ValueError("Token, position and attention mask inputs must be INT64.")
    include_position_ids = "position_ids" in inputs
    source_type = "tensor(float)" if source_dtype == "float32" else "tensor(float16)"
    cache_dtype = _numpy_dtype(source_dtype)
    cache_shapes = {}
    cache_outputs = {}
    layers = {}
    for name, metadata in inputs.items():
        if name in TOKEN_INPUTS:
            continue
        match = CACHE_INPUT.fullmatch(name)
        if match is None:
            raise ValueError(f"Unsupported model input: {name}")
        layer, kind = match.groups()
        present = f"present.{layer}.{kind}"
        if present not in output_metadata or output_metadata[present].type != source_type:
            raise ValueError(f"Missing {source_type} output {present} for {name}.")
        shape = metadata.shape
        if (
            metadata.type != source_type
            or len(shape) != 4
            or any(not isinstance(shape[i], int) or shape[i] <= 0 for i in (1, 3))
        ):
            raise ValueError(
                f"{name} must be {source_type} [batch, heads, past_length, head_size]"
            )
        cache_shapes[name] = (1, shape[1], 0, shape[3])
        cache_outputs[name] = present
        layers.setdefault(layer, set()).add(kind)
    if not layers or any(kinds != {"key", "value"} for kinds in layers.values()):
        raise ValueError("Expected past key and value inputs for every cache layer.")
    logits_info = output_metadata["logits"]
    vocab_size = logits_info.shape[-1]
    if logits_info.type != source_type or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"logits must be {source_type} with a static positive vocabulary size")
    names = ["logits", *cache_outputs.values()]
    prompt = np.random.default_rng(42).integers(
        0, vocab_size, size=(1, prompt_length), dtype=np.int64
    )
    prefill = _token_feeds(prompt, 0, include_position_ids=include_position_ids)
    prefill.update(
        {name: np.empty(shape, dtype=cache_dtype) for name, shape in cache_shapes.items()}
    )
    _progress(
        verbose,
        f"Reference: running prefill ({prompt_length} prompt tokens, {len(layers)} KV layers)",
    )
    logits, *cache = expected = session.run(names, prefill)
    next_token = np.argmax(logits[:, -1:, :], axis=-1).astype(np.int64)
    decode = _token_feeds(next_token, prompt_length, include_position_ids=include_position_ids)
    decode.update(zip(cache_outputs, cache, strict=True))
    _progress(verbose, "Reference: running decode (1 token, using prefill KV caches)")
    decode_expected = session.run(names, decode)
    _progress(verbose, "Reference: saving inputs and expected outputs")
    for phase, feeds, outputs in (
        ("prefill", prefill, expected),
        ("decode", decode, decode_expected),
    ):
        np.savez(directory / f"{phase}-inputs.npz", **feeds)
        np.savez(directory / f"{phase}-expected.npz", **dict(zip(names, outputs, strict=True)))


def _measure_backend(
    backend,
    model,
    directory,
    threads,
    repeat,
    warmup,
    dtype="float32",
    source_dtype="float32",
    allow_mismatch=False,
    verbose=0,
    precision_models=None,
):
    run_label = f"{backend} {dtype}, {threads} threads"
    started = perf_counter()
    _progress(verbose, f"{run_label}: initializing session")
    try:
        session = _session(
            backend,
            _model_path(model, directory, dtype, source_dtype, precision_models),
            threads,
            verbose,
        )
    except Exception as error:
        if backend != "onnxruntime" or dtype == source_dtype:
            raise
        # ONNX Runtime's CPU provider lacks some low-precision kernels, e.g. BFLOAT16 MatMul.
        return {"unsupported": str(error).splitlines()[0]}
    _progress(verbose, f"{run_label}: session ready in {perf_counter() - started:.2f} s")
    rtol, atol = TOLERANCES[dtype]
    medians = {}
    mismatches = {}
    for phase in ("prefill", "decode"):
        phase_label = f"{run_label}, {phase}"
        _progress(verbose, f"{phase_label}: loading inputs")
        with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
            feeds = {
                name: value.astype(_numpy_dtype(dtype)) if value.dtype == np.float32 else value
                for name, value in archive.items()
            }
        if backend == "onnx-light-cpu":
            from onnx_light.onnx.helper import np_dtype_to_tensor_dtype
            from onnx_light.onnx_py._onnxpykernels.runtime import tensor_from_numpy

            feeds = {
                name: tensor_from_numpy(
                    name,
                    np_dtype_to_tensor_dtype(value.dtype),
                    value.shape,
                    value.view(np.uint8).reshape(-1),
                )
                for name, value in feeds.items()
            }
        _progress(verbose, f"{phase_label}: checking logits and KV caches against the reference")
        with np.load(directory / f"{phase}-expected.npz", allow_pickle=False) as expected:
            names = expected.files
            actual = session.run(names, feeds)
            mismatch_counts = {"logits": 0, "KV cache": 0}
            totals = {"logits": 0, "KV cache": 0}
            for name, result in zip(names, actual, strict=True):
                reference = expected[name]
                label = f"{backend} {dtype} {phase}: {name} ({threads} threads)"
                if result.shape != reference.shape or result.dtype != _numpy_dtype(dtype):
                    raise AssertionError(
                        f"{label}: {result.shape}/{result.dtype} != {reference.shape}/{dtype}"
                    )
                result = result.astype(np.float32)
                if allow_mismatch:
                    group = "logits" if name == "logits" else "KV cache"
                    close = np.isclose(result, reference, rtol=rtol, atol=atol, equal_nan=True)
                    mismatch_counts[group] += close.size - int(np.count_nonzero(close))
                    totals[group] += close.size
                else:
                    np.testing.assert_allclose(
                        result, reference, rtol=rtol, atol=atol, err_msg=label
                    )
                if name == "logits":
                    medians[f"{phase}_error"] = float(np.abs(result - reference).max())
                    if allow_mismatch:
                        last_token_matches = np.array_equal(
                            result[:, -1].argmax(axis=-1), reference[:, -1].argmax(axis=-1)
                        )
            if any(mismatch_counts.values()):
                mismatches[phase] = {
                    "counts": mismatch_counts,
                    "totals": totals,
                    "last_token_matches": last_token_matches,
                }
        del actual
        if warmup:
            _progress(verbose, f"{phase_label}: {warmup} warmup runs")
        for index in range(warmup):
            session.run(names, feeds)
            if verbose >= 3:
                _progress(
                    verbose, f"{phase_label}: warmup {index + 1}/{warmup} complete", level=3
                )
        _progress(verbose, f"{phase_label}: {repeat} timed runs")
        samples = []
        for index in range(repeat):
            started = perf_counter()
            session.run(names, feeds)
            elapsed = perf_counter() - started
            samples.append(elapsed)
            if verbose >= 3:
                _progress(
                    verbose,
                    f"{phase_label}: run {index + 1}/{repeat} took {elapsed * 1000:.3f} ms",
                    level=3,
                )
        medians[phase] = float(np.median(samples)) * 1000
        _progress(verbose, f"{phase_label}: median {medians[phase]:.3f} ms")
    if mismatches:
        medians["mismatches"] = mismatches
    return medians


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=help_example("benchmark_model"))
    add_model_arguments(parser)
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[4],
        metavar="N",
        help="Intra-op thread counts to compare for both runtimes (default: 4)",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=1,
        help="Add session and conversion details to stderr; -vv also shows each run",
    )
    progress.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        const=0,
        dest="verbose",
        help="Hide benchmark progress on stderr (the final report is still printed)",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Report numerical tolerance violations without skipping timing",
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
    if min(args.threads) <= 0:
        parser.error("--threads values must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")

    thread_counts = list(dict.fromkeys(args.threads))
    thread_summary = ", ".join(map(str, thread_counts))
    model = resolve_model(args, parser, lambda message: _progress(args.verbose, message))
    _progress(args.verbose, f"Reading model {model}")
    source_dtype = _source_dtype(model)
    dtypes = args.dtype or [source_dtype]
    if source_dtype == "float16" and any(dtype != source_dtype for dtype in dtypes):
        parser.error("A native FP16 model can only be benchmarked with --dtype float16.")
    precision_models = {}
    if args.model_id and source_dtype == "float32":
        precision_models = resolve_model_precisions(
            model,
            (dtype for dtype in dict.fromkeys(dtypes) if dtype != source_dtype),
            lambda message: _progress(args.verbose, message),
        )
    _progress(
        args.verbose,
        f"Source: {source_dtype}; testing {', '.join(dtypes)} with {thread_summary} threads, "
        f"{args.prompt_length} prompt tokens, {args.warmup} warmups and {args.repeat} timed runs",
    )
    with TemporaryDirectory(prefix="onnx-light-cpu-benchmark-model-") as workdir:
        directory = Path(workdir)
        # Preparation and each timed backend have separate processes and thread pools.
        reference_threads = thread_counts[0]
        _progress(args.verbose, f"Preparing ONNX Runtime reference ({reference_threads} threads)")
        started = perf_counter()
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            pool.submit(
                _prepare_inputs,
                model,
                directory,
                args.prompt_length,
                reference_threads,
                dtypes,
                source_dtype,
                args.verbose,
                precision_models,
            ).result()
        _progress(args.verbose, f"Reference ready in {perf_counter() - started:.2f} s")
        input_shapes = {}
        for phase in ("prefill", "decode"):
            with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
                input_shapes[phase] = {name: archive[name].shape for name in archive.files}
        timings = {}
        total = len(thread_counts) * len(dtypes) * len(BACKENDS)
        for thread_index, threads in enumerate(thread_counts):
            backends = BACKENDS if thread_index % 2 == 0 else tuple(reversed(BACKENDS))
            for dtype in dtypes:
                for backend in backends:
                    label = f"{backend} {dtype} ({threads} threads)"
                    _progress(args.verbose, f"[{len(timings) + 1}/{total}] Benchmarking {label}")
                    started = perf_counter()
                    with ProcessPoolExecutor(
                        max_workers=1, mp_context=get_context("spawn")
                    ) as pool:
                        result = pool.submit(
                            _measure_backend,
                            backend,
                            model,
                            directory,
                            threads,
                            args.repeat,
                            args.warmup,
                            dtype,
                            source_dtype,
                            args.allow_mismatch,
                            args.verbose,
                            precision_models,
                        ).result()
                    timings[threads, dtype, backend] = result
                    if "unsupported" in result:
                        _progress(args.verbose, f"{label}: unsupported ({result['unsupported']})")
                    else:
                        elapsed = perf_counter() - started
                        _progress(args.verbose, f"{label}: done in {elapsed:.2f} s")
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, {thread_summary} threads, "
        f"{args.warmup} warmups, {args.repeat} runs; median latency."
    )
    for phase, shapes in input_shapes.items():
        print(f"{phase} inputs:")
        for name, shape in shapes.items():
            print(f"  {name:<24} {shape}")
    reference = (
        "Max |dlogits| vs FP32" if source_dtype == "float32" else "Max |dlogits| vs ORT FP16"
    )
    print(
        f"{'Threads':>7} {'DType':<9} {'Backend':<16} "
        f"{'Prefill (ms)':>12} {'Decode (ms)':>12} {reference:>22}"
    )
    for (threads, dtype, backend), result in timings.items():
        label = f"{threads:7} {dtype:<9} {backend:<16}"
        if "unsupported" in result:
            print(f"{label} {'n/a':>12} {'n/a':>12}  ({result['unsupported']})")
            continue
        error = max(result["prefill_error"], result["decode_error"])
        print(f"{label} {result['prefill']:12.3f} {result['decode']:12.3f} {error:22.3g}")
    for (threads, dtype, backend), result in timings.items():
        for phase, mismatch in result.get("mismatches", {}).items():
            groups = ", ".join(
                f"{group}: {count}/{mismatch['totals'][group]}"
                for group, count in mismatch["counts"].items()
            )
            token = "matches" if mismatch["last_token_matches"] else "differs"
            print(
                f"Validation warning: {backend} {dtype} {phase} ({threads} threads) "
                f"exceeds tolerance ({groups}); greedy next token {token}."
            )
    for threads, dtype in product(thread_counts, dtypes):
        ort, cpu = (timings[threads, dtype, backend] for backend in BACKENDS)
        if "unsupported" not in ort:
            print(
                f"Speedup {dtype} (ORT / CPU), {threads} threads: "
                f"prefill {ort['prefill'] / cpu['prefill']:.3f}x, "
                f"decode {ort['decode'] / cpu['decode']:.3f}x"
            )


if __name__ == "__main__":
    main()
