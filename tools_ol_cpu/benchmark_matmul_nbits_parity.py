#!/usr/bin/env python3
"""Configuration-derived Muse-Glimmer INT4 projections with synthetic packed weights.

Run ``python -m tools_ol_cpu.benchmark_matmul_nbits_parity --projection k --m 8``.
Use ``--full`` for all projections, M=1/8/128 and FP32/FP16/BF16. Large
projections are deliberately opt-in. No floating-point weight matrix is built.
``--qwen-int8`` measures prefill; ``--qwen-int8-decode`` measures M=1/2/4
with one and four threads. Each of the six Qwen2 projection shapes is an
isolated synthetic node with the same graph and inputs in both runtimes.
Neither mode measures the exported end-to-end Qwen2 graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from tools_ol_cpu.benchmark_gemm_parity import measure_alternating

HIDDEN = 6656
INTERMEDIATE = 19968
QUERY = 4096
KEY_VALUE = 256
VOCABULARY = 202048
BLOCK_SIZE = 32
DTYPES = ("float32", "float16", "bfloat16")
ROWS = (1, 8, 128)
QWEN_INT8_PROJECTIONS = {
    "lm_head": (512, 32000),
    "mlp/gate_proj": (512, 1376),
    "mlp/up_proj": (512, 1376),
    "mlp/down_proj": (1376, 512),
    "attn/qkv_proj": (512, 1024),
    "attn/o_proj": (512, 512),
}


def projections():
    """Return separate projections, not fictitious fused QKV/gate-up shapes."""
    return {
        "q": (HIDDEN, QUERY),
        "attention_gate": (HIDDEN, QUERY),
        "k": (HIDDEN, KEY_VALUE),
        "v": (HIDDEN, KEY_VALUE),
        "attention_output": (QUERY, HIDDEN),
        "gate": (HIDDEN, INTERMEDIATE),
        "up": (HIDDEN, INTERMEDIATE),
        "down": (INTERMEDIATE, HIDDEN),
        "lm_head": (HIDDEN, VOCABULARY),
    }


def memory_accounting(
    m, k, n, dtype, block_size=BLOCK_SIZE, *, threads=1, accuracy_level=0, depth_pairs=False
):
    """Analytical payloads only: not allocator peaks, process RSS or measurements."""
    itemsize = 4 if dtype == "float32" else 2
    blocks = (k + block_size - 1) // block_size
    tiles = ((m + 7) // 8) * ((n + 31) // 32)
    participants = min(threads, 32, tiles)
    accuracy4_participants = min(threads, 32, (m + 7) // 8)
    panel_workspace = (32 * 32 + 8 * 32 + 8 * 32) * 4
    accuracy4_workspace = 8 * k + 8 * blocks * 4
    prepared = dtype == "float32" and accuracy_level == 4
    if depth_pairs:
        prepared = True
        # Column-parallel decode shares scratch; prefill uses one tile per worker.
        accuracy4_participants = 1 if m <= 2 else min(threads, 32, (m + 1) // 2)
        accuracy4_workspace = min(m, 4) * (k + blocks * 8)
    return {
        "kind": "analytical; excludes runtime/ORT arenas, model copies and thread stacks",
        "packed_initializer_bytes": n * blocks * (block_size // 2),
        "scale_initializer_bytes": n * blocks * itemsize,
        "input_bytes": m * k * itemsize,
        "output_bytes": m * n * itemsize,
        "avoided_full_float_weight_bytes": k * n * 4,
        "kernel_panel_workspace_bytes_per_worker": panel_workspace,
        "kernel_panel_workspace_bytes_total_upper_bound": panel_workspace * participants,
        "kernel_workspace_bound_participants": participants,
        "kernel_workspace_bound_scope": (
            "analytical min(requested threads, 32, tiles); actual scheduling may use fewer"
        ),
        "kernel_full_weight_copy_bytes_per_run": 0,
        "kernel_full_input_conversion_copy_bytes_per_run": 0,
        "kernel_prepared_packed_weight_bytes": k * n // 2 if prepared else 0,
        "kernel_prepared_weight_sum_bytes": n * blocks * 4 if prepared and not depth_pairs else 0,
        "kernel_prepared_scale_bytes": n * blocks * 4 if prepared else 0,
        "kernel_accuracy4_workspace_bytes_per_worker": accuracy4_workspace if prepared else 0,
        "kernel_accuracy4_workspace_bytes_total_upper_bound": (
            (
                accuracy4_workspace * accuracy4_participants
                if depth_pairs
                else max(
                    accuracy4_workspace * accuracy4_participants,
                    min(m, 4)
                    * (k + blocks * (8 if m == 1 else 4))
                    * (1 if m <= 2 else min(threads, 32, (m + 1) // 2)),
                )
            )
            if prepared
            else 0
        ),
        "kernel_activation_panel_write_bytes_per_run": m * k * ((n + 31) // 32) * 4,
        "kernel_dequantized_panel_write_bytes_upper_bound": (
            ((m + 7) // 8) * ((n + 31) // 32) * ((k + 31) // 32) * 32 * 32 * 4
        ),
        "copy_scope": "optimized INT4 kernel only; session and Python boundary copies excluded",
    }


def make_inputs(m, k, n, dtype, block_size=BLOCK_SIZE, seed=548, bits=4):
    import ml_dtypes
    import numpy as np

    storage = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": ml_dtypes.bfloat16,
    }[dtype]
    random = np.random.default_rng(seed)
    blocks = (k + block_size - 1) // block_size
    a = random.uniform(-0.5, 0.5, size=(m, k)).astype(storage)
    # Generate packed bytes directly: no temporary [K,N] or [N,K] float weights.
    packed = random.integers(0, 256, size=(n, blocks, block_size * bits // 8), dtype=np.uint8)
    scales = random.uniform(0.001, 0.02, size=(n, blocks)).astype(storage)
    return a, packed, scales


def make_model(m, k, n, dtype, packed, scales, block_size=BLOCK_SIZE, accuracy_level=0, bits=4):
    import onnx_light.onnx.helper as oh
    import onnx_light.onnx.numpy_helper as onh
    from onnx_light.onnx import TensorProto

    element = {
        "float32": TensorProto.FLOAT,
        "float16": TensorProto.FLOAT16,
        "bfloat16": TensorProto.BFLOAT16,
    }[dtype]
    return oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "MatMulNBits",
                    ["A", "B", "scales"],
                    ["Y"],
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    bits=bits,
                    block_size=block_size,
                    accuracy_level=accuracy_level,
                )
            ],
            "muse_glimmer_int4_projection",
            [oh.make_tensor_value_info("A", element, [m, k])],
            [oh.make_tensor_value_info("Y", element, [m, n])],
            initializer=[
                onh.from_array(packed, name="B"),
                onh.from_array(scales, name="scales"),
            ],
        ),
        opset_imports=[oh.make_opsetid("", 21), oh.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


def fingerprint(*arrays):
    """Hash buffers without retaining full-sized comparison copies."""
    return tuple(
        hashlib.sha256(memoryview(array.view("uint8")).cast("B")).hexdigest() for array in arrays
    )


def run_case(name, m, k, n, dtype, *, threads=1, repeat=3, warmup=1, accuracy_level=0, bits=4):
    """Prepare once, check independent ORT parity, then reuse both sessions."""
    import numpy as np
    import onnxruntime as ort
    from onnx_light.onnx.reference import ReferenceEvaluator
    from onnx_light.onnx_py._onnxpykernels.runtime import tensor_from_numpy
    from onnx_light_cpu import (
        clear_used_kernel_names,
        detect_simd_level,
        register_kernel_for_session,
        set_kernel_usage_recording,
        used_kernel_names,
        used_kernel_paths,
    )

    started = time.perf_counter()
    a, packed, scales = make_inputs(m, k, n, dtype, bits=bits)
    original = fingerprint(a, packed, scales)
    model = make_model(m, k, n, dtype, packed, scales, accuracy_level=accuracy_level, bits=bits)
    serialized = model.SerializeToString()
    original_model = hashlib.sha256(serialized).hexdigest()
    input_preparation = time.perf_counter() - started
    started = time.perf_counter()
    cpu = ReferenceEvaluator(serialized, cpu_execution={"num_threads": threads})
    register_kernel_for_session(cpu, "com.microsoft", "MatMulNBits")
    cpu_feeds = {
        "A": tensor_from_numpy(
            "A",
            model.graph.input[0].type.tensor_type.elem_type,
            a.shape,
            a.view(np.uint8).reshape(-1),
            False,
        )
    }
    cpu_preparation = time.perf_counter() - started

    def cpu_run():
        return cpu.run(None, cpu_feeds)[0]

    set_kernel_usage_recording(cpu, True)
    clear_used_kernel_names(cpu)
    started = time.perf_counter()
    actual = cpu_run()
    cpu_first_run = time.perf_counter() - started
    if not any("MatMulNBits" in kernel for kernel in used_kernel_names(cpu)):
        raise AssertionError("MatMulNBits did not dispatch the registered CPU kernel")
    kernel_paths = used_kernel_paths(cpu)
    if (
        bits == 8
        and dtype == "float32"
        and accuracy_level == 4
        and not any(path.startswith("int8_") for path in kernel_paths)
    ):
        raise AssertionError(f"Prepared INT8 path was not selected for {name}: {kernel_paths}")
    if bits == 8 and dtype == "float32" and accuracy_level == 4 and m <= 4:
        if "int8_gemv" not in kernel_paths:
            raise AssertionError(f"INT8 GEMV path was not selected for {name}: {kernel_paths}")
    set_kernel_usage_recording(cpu, False)

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    started = time.perf_counter()
    oracle_feeds = {"A": a}
    oracle_kind = "native"
    bf16_rejection = None
    if dtype == "bfloat16":
        # Probe the real schema/kernel rather than masking unrelated session errors.
        try:
            oracle = ort.InferenceSession(
                serialized, sess_options=options, providers=["CPUExecutionProvider"]
            )
        except (
            ort.capi.onnxruntime_pybind11_state.InvalidGraph,
            ort.capi.onnxruntime_pybind11_state.NotImplemented,
        ) as error:
            bf16_rejection = str(error)
            unsupported_kernel = (
                isinstance(error, ort.capi.onnxruntime_pybind11_state.NotImplemented)
                and "MatMulNBits" in bf16_rejection
            )
            if not unsupported_kernel and "bfloat16" not in bf16_rejection.lower():
                raise
            oracle_kind = "float32 with BF16-rounded inputs/scales and final BF16 cast"
            oracle_feeds = {"A": a.astype(np.float32)}
            oracle_model = make_model(
                m,
                k,
                n,
                "float32",
                packed,
                scales.astype(np.float32),
                accuracy_level=accuracy_level,
                bits=bits,
            )
            serialized = oracle_model.SerializeToString()
            oracle = ort.InferenceSession(
                serialized, sess_options=options, providers=["CPUExecutionProvider"]
            )
    else:
        oracle = ort.InferenceSession(
            serialized, sess_options=options, providers=["CPUExecutionProvider"]
        )
    ort_preparation = time.perf_counter() - started

    def ort_run():
        return oracle.run(None, oracle_feeds)[0]

    started = time.perf_counter()
    expected = ort_run()
    ort_first_run = time.perf_counter() - started
    expected = expected.astype(a.dtype).astype(np.float32)
    rtol, atol = {
        "float32": (3e-4, 2e-4),
        "float16": (1e-2, 1e-2),
        "bfloat16": (2e-2, 3e-2),
    }[dtype]
    if bits == 8 and (dtype != "float32" or accuracy_level != 4):
        rtol, atol = 0.05, 0.1
    np.testing.assert_allclose(actual.astype(np.float32), expected, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(cpu_run(), actual)
    samples = measure_alternating((cpu_run, ort_run), repeat, warmup)
    np.testing.assert_array_equal(cpu_run(), actual)
    assert fingerprint(a, packed, scales) == original, "Input/packed constants were modified"
    assert hashlib.sha256(model.SerializeToString()).hexdigest() == original_model
    return {
        "projection": name,
        "shape_source": "projection dimensions; synthetic constants, not exported graph weights",
        "m": m,
        "k": k,
        "n": n,
        "dtype": dtype,
        "block_size": BLOCK_SIZE,
        "accuracy_level": accuracy_level,
        "bits": bits,
        "threads": threads,
        "simd_level": str(detect_simd_level()),
        "kernel_paths": kernel_paths,
        "warmup": warmup,
        "repeat": repeat,
        "ort_version": ort.__version__,
        "ort_allow_spinning": False,
        "oracle": oracle_kind,
        "ort_timing_scope": (
            "FP32 session.run; final BF16 reference cast excluded"
            if bf16_rejection
            else "native session.run"
        ),
        "ort_bfloat16_rejection": bf16_rejection,
        "input_and_model_preparation_seconds": input_preparation,
        "cpu_session_preparation_seconds": cpu_preparation,
        "ort_session_preparation_seconds": ort_preparation,
        "cpu_first_run_seconds": cpu_first_run,
        "ort_first_run_seconds": ort_first_run,
        "first_run_scope": "session.run; CPU precedes ORT construction and records kernel paths",
        "ort_preparation_includes_bf16_probe_and_conversion": bool(bf16_rejection),
        "cpu_samples_seconds": samples[0],
        "ort_samples_seconds": samples[1],
        "cpu_median_seconds": statistics.median(samples[0]),
        "ort_median_seconds": statistics.median(samples[1]),
        "speedup": statistics.median(samples[1]) / statistics.median(samples[0]),
        "timing_scope": "steady-state session.run with output allocation; preparation excluded",
        "max_absolute_error": float(np.max(np.abs(actual.astype(np.float32) - expected))),
        "constants_unchanged": True,
        "memory": (
            {
                "packed_initializer_bytes": packed.nbytes,
                "prepared_bytes": (
                    ((n + 7) // 8) * (k // 32) * (256 + 64)
                    if any(path.startswith("int8_") for path in kernel_paths)
                    else 0
                ),
            }
            if bits == 8
            else memory_accounting(
                m,
                k,
                n,
                dtype,
                threads=threads,
                accuracy_level=accuracy_level,
                depth_pairs=any(
                    path.startswith("int4_avx2_depth_pairs") for path in kernel_paths
                ),
            )
        ),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", action="append", choices=tuple(projections()))
    parser.add_argument("--m", action="append", type=int, choices=ROWS)
    parser.add_argument("--dtype", action="append", choices=DTYPES)
    parser.add_argument("--full", action="store_true")
    qwen = parser.add_mutually_exclusive_group()
    qwen.add_argument(
        "--qwen-int8",
        action="store_true",
        help="Synthetic six-projection Qwen2 prefill, M=128, FLOAT, INT8, four threads",
    )
    qwen.add_argument(
        "--qwen-int8-decode",
        action="store_true",
        help="Synthetic six-projection Qwen2 decode, M=1/2/4, FLOAT, INT8, 1/4 threads",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--accuracy-level", type=int, choices=(0, 4), default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if (args.qwen_int8 or args.qwen_int8_decode) and (
        args.projection
        or args.m
        or args.dtype
        or args.full
        or args.threads != 1
        or args.accuracy_level != 0
    ):
        parser.error(
            "Qwen INT8 modes select their own projections, M, dtype, threads and accuracy"
        )
    if args.threads < 1 or args.repeat < 1 or args.warmup < 0:
        parser.error("threads/repeat must be positive and warmup nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    qwen_int8 = args.qwen_int8 or args.qwen_int8_decode
    shape_map = QWEN_INT8_PROJECTIONS if qwen_int8 else projections()
    names = (
        tuple(shape_map)
        if qwen_int8
        else args.projection or (tuple(shape_map) if args.full else ("k",))
    )
    if args.qwen_int8_decode:
        rows = (1, 2, 4)
    elif args.qwen_int8:
        rows = (128,)
    else:
        rows = args.m or (ROWS if args.full else (1,))
    dtypes = ("float32",) if qwen_int8 else args.dtype or (DTYPES if args.full else ("float32",))
    results = []
    report = {
        "expected_cases": len(names)
        * len(rows)
        * len(dtypes)
        * (2 if args.qwen_int8_decode else 1),
        "complete": False,
        "results": results,
    }
    for name in names:
        for m in rows:
            for dtype in dtypes:
                for threads in (
                    (1, 4) if args.qwen_int8_decode else (4 if args.qwen_int8 else args.threads,)
                ):
                    results.append(
                        run_case(
                            name,
                            m,
                            *shape_map[name],
                            dtype,
                            threads=threads,
                            repeat=args.repeat,
                            warmup=args.warmup,
                            accuracy_level=4 if qwen_int8 else args.accuracy_level,
                            bits=8 if qwen_int8 else 4,
                        )
                    )
                    report["complete"] = len(results) == report["expected_cases"]
                    print(
                        f"Parity passed: {name}, M={m}, {dtype}, threads={threads}",
                        file=sys.stderr,
                    )
                    if args.output:
                        args.output.write_text(
                            json.dumps(report, indent=2) + "\n", encoding="utf-8"
                        )
    text = json.dumps(report, indent=2)
    print(text)


if __name__ == "__main__":
    main()
