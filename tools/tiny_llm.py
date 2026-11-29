#!/usr/bin/env python3
"""Compare tiny-llm prefill and one-token decode on two CPU runtimes.

The FP32 export is converted on the fly to FLOAT16 or BFLOAT16 when requested.
Every precision uses the same FP32-derived prompt and KV cache, and is checked
against the FP32 ONNX Runtime outputs before timing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

DTYPES = ("float32", "float16", "bfloat16")
# Tolerances against the FP32 reference cover the accumulated rounding of each precision.
TOLERANCES = {"float32": (3e-5, 3e-5), "float16": (1e-2, 5e-2), "bfloat16": (5e-2, 5e-1)}
BACKENDS = ("onnxruntime", "onnx-light-cpu")
OUTPUTS = ("logits", "present.0.key", "present.0.value")
PAST_KEY = "past_key_values.0.key"
PAST_VALUE = "past_key_values.0.value"


def _numpy_dtype(dtype):
    if dtype == "bfloat16":
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(dtype)


def _model_path(model, directory, dtype):
    return model if dtype == "float32" else directory / f"model-{dtype}.onnx"


def _convert_model(model, destination, dtype):
    """Stores a copy of the FP32 model whose FLOAT tensors use ``dtype``."""
    from onnx_light.onnx import TensorProto, load, numpy_helper, save

    target = {"float16": TensorProto.FLOAT16, "bfloat16": TensorProto.BFLOAT16}[dtype]
    converted = load(str(model), load_external_data=True)
    graph = converted.graph
    for value in [*graph.input, *graph.output, *graph.value_info]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type == 1:
            value.type.tensor_type.elem_type = target

    def cast(tensor):
        array = numpy_helper.to_array(tensor).astype(_numpy_dtype(dtype))
        return numpy_helper.from_array(array, name=str(tensor.name))

    initializers = [cast(t) if t.data_type == 1 else t for t in graph.initializer]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t") and attribute.t.data_type == 1:
                attribute.t.CopyFrom(cast(attribute.t))
    save(
        converted,
        str(destination),
        save_as_external_data=True,
        location=f"{destination.name}.data",
        size_threshold=1024,
    )


def _session(backend, model, threads):
    if backend == "onnxruntime":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    if backend != "onnx-light-cpu":
        raise ValueError(f"Unknown backend: {backend!r}")

    from onnx_light.onnx import load
    from onnx_light.onnx.reference import ReferenceEvaluator
    from onnx_light_cpu import register_kernels_for_session

    session = ReferenceEvaluator(
        load(str(model), load_external_data=True),
        cpu_execution={"num_threads": threads, "affinity_policy": "none"},
    )
    register_kernels_for_session(session)
    return session


def _prepare_inputs(model, directory, prompt_length, threads, dtypes=("float32",)):
    for dtype in dtypes:
        if dtype != "float32":
            _convert_model(model, _model_path(model, directory, dtype), dtype)
    session = _session("onnxruntime", model, threads)
    inputs = {value.name: value for value in session.get_inputs()}
    outputs = {value.name: value for value in session.get_outputs()}
    required = {"input_ids", "position_ids", "attention_mask", PAST_KEY, PAST_VALUE}
    if set(inputs) != required or not set(OUTPUTS).issubset(outputs):
        raise ValueError(
            "Expected a single-layer tiny-llm model with input_ids, position_ids, "
            "attention_mask, past_key_values.0.key/value and logits, present.0.key/value."
        )
    cache_shapes = {}
    for name in (PAST_KEY, PAST_VALUE):
        metadata = inputs[name]
        shape = metadata.shape
        if (
            metadata.type != "tensor(float)"
            or len(shape) != 4
            or any(not isinstance(shape[i], int) or shape[i] <= 0 for i in (1, 3))
        ):
            raise ValueError(f"{name} must be FP32 [batch, heads, past_length, head_size]")
        cache_shapes[name] = (1, shape[1], 0, shape[3])
    logits_info = outputs["logits"]
    vocab_size = logits_info.shape[-1]
    if logits_info.type != "tensor(float)" or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("logits must be FP32 with a static positive vocabulary size")
    prefill = {
        "input_ids": np.random.default_rng(42).integers(
            0, vocab_size, size=(1, prompt_length), dtype=np.int64
        ),
        "position_ids": np.arange(prompt_length, dtype=np.int64)[None, :],
        "attention_mask": np.ones((1, prompt_length), dtype=np.int64),
        **{name: np.empty(shape, dtype=np.float32) for name, shape in cache_shapes.items()},
    }
    logits, key, value = expected = session.run(list(OUTPUTS), prefill)
    decode = {
        "input_ids": np.argmax(logits[:, -1:, :], axis=-1).astype(np.int64),
        "position_ids": np.array([[prompt_length]], dtype=np.int64),
        "attention_mask": np.ones((1, prompt_length + 1), dtype=np.int64),
        PAST_KEY: key,
        PAST_VALUE: value,
    }
    for phase, feeds, outputs in (
        ("prefill", prefill, expected),
        ("decode", decode, session.run(list(OUTPUTS), decode)),
    ):
        np.savez(directory / f"{phase}-inputs.npz", **feeds)
        np.savez(directory / f"{phase}-expected.npz", **dict(zip(OUTPUTS, outputs, strict=True)))


def _measure_backend(backend, model, directory, threads, repeat, warmup, dtype="float32"):
    try:
        session = _session(backend, _model_path(model, directory, dtype), threads)
    except Exception as error:
        if backend != "onnxruntime" or dtype == "float32":
            raise
        # ONNX Runtime's CPU provider lacks some low-precision kernels, e.g. BFLOAT16 MatMul.
        return {"unsupported": str(error).splitlines()[0]}
    rtol, atol = TOLERANCES[dtype]
    medians = {}
    for phase in ("prefill", "decode"):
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
        names = list(OUTPUTS)
        actual = session.run(names, feeds)
        with np.load(directory / f"{phase}-expected.npz", allow_pickle=False) as expected:
            for name, result in zip(names, actual, strict=True):
                reference = expected[name]
                label = f"{backend} {dtype} {phase}: {name}"
                if result.shape != reference.shape or result.dtype != _numpy_dtype(dtype):
                    raise AssertionError(
                        f"{label}: {result.shape}/{result.dtype} != {reference.shape}/{dtype}"
                    )
                result = result.astype(np.float32)
                np.testing.assert_allclose(result, reference, rtol=rtol, atol=atol, err_msg=label)
                if name == "logits":
                    medians[f"{phase}_error"] = float(np.abs(result - reference).max())
        del actual
        for _ in range(warmup):
            session.run(names, feeds)
        samples = []
        for _ in range(repeat):
            started = perf_counter()
            session.run(names, feeds)
            samples.append(perf_counter() - started)
        medians[phase] = float(np.median(samples)) * 1000
    return medians


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Original single-layer tiny-llm FP32 ONNX model")
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4, help="Intra-op threads")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=DTYPES,
        default=["float32"],
        help="Precisions to benchmark; FLOAT16 and BFLOAT16 are converted from the FP32 model",
    )
    args = parser.parse_args(argv)
    if min(args.prompt_length, args.threads, args.repeat) <= 0:
        parser.error("prompt length, thread count and repeat must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")

    model = args.model.resolve(strict=True)
    with TemporaryDirectory(prefix="onnx-light-cpu-tiny-llm-") as workdir:
        directory = Path(workdir)
        # Preparation and each timed backend have separate processes and thread pools.
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            pool.submit(
                _prepare_inputs, model, directory, args.prompt_length, args.threads, args.dtype
            ).result()
        input_shapes = {}
        for phase in ("prefill", "decode"):
            with np.load(directory / f"{phase}-inputs.npz", allow_pickle=False) as archive:
                input_shapes[phase] = {name: archive[name].shape for name in archive.files}
        timings = {}
        for dtype in args.dtype:
            for backend in BACKENDS:
                with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                    timings[dtype, backend] = pool.submit(
                        _measure_backend,
                        backend,
                        model,
                        directory,
                        args.threads,
                        args.repeat,
                        args.warmup,
                        dtype,
                    ).result()
    print(
        f"Batch 1, {args.prompt_length} prompt tokens, {args.threads} threads, "
        f"{args.warmup} warmups, {args.repeat} runs; median latency."
    )
    for phase, shapes in input_shapes.items():
        print(f"{phase} inputs:")
        for name, shape in shapes.items():
            print(f"  {name:<24} {shape}")
    print(
        f"{'DType':<9} {'Backend':<16} {'Prefill (ms)':>12} {'Decode (ms)':>12} "
        f"{'Max |dlogits| vs FP32':>22}"
    )
    for (dtype, backend), result in timings.items():
        if "unsupported" in result:
            print(f"{dtype:<9} {backend:<16} {'n/a':>12} {'n/a':>12}  ({result['unsupported']})")
            continue
        error = max(result["prefill_error"], result["decode_error"])
        print(
            f"{dtype:<9} {backend:<16} {result['prefill']:12.3f} {result['decode']:12.3f} "
            f"{error:22.3g}"
        )
    for dtype in args.dtype:
        ort, cpu = timings[dtype, BACKENDS[0]], timings[dtype, BACKENDS[1]]
        if "unsupported" not in ort:
            print(
                f"Speedup {dtype} (ORT / CPU): prefill {ort['prefill'] / cpu['prefill']:.3f}x, "
                f"decode {ort['decode'] / cpu['decode']:.3f}x"
            )


if __name__ == "__main__":
    main()
