#!/usr/bin/env python3
"""Compare ScatterND with ONNX Runtime, including duplicate-index correctness."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnx_light.onnx.helper as oh
from onnx_light.onnx import TensorProto
from onnx_light.onnx.reference import ReferenceEvaluator
from onnx_light.onnx_py._onnxpykernels import runtime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from onnx_light_cpu import (  # noqa: E402
    register_kernels_for_session,
    set_kernel_usage_recording,
    used_kernel_names,
)

from tools_ol_cpu.benchmark_cdist_parity import measure_alternating  # noqa: E402


def build_case(name, shape, indices, rng):
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 1)
    indices[1::2] -= shape[0]
    data = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)
    updates = np.full((len(indices), *shape[1:]), 0.9999, dtype=np.float32)
    return name, shape, {"data": data, "indices": indices, "updates": updates}


def model_for(shape, feeds, reduction):
    node = oh.make_node(
        "ScatterND", ["data", "indices", "updates"], ["output"], reduction=reduction
    )
    inputs = [
        oh.make_tensor_value_info(name, dtype, array.shape)
        for name, dtype, array in (
            ("data", TensorProto.FLOAT, feeds["data"]),
            ("indices", TensorProto.INT64, feeds["indices"]),
            ("updates", TensorProto.FLOAT, feeds["updates"]),
        )
    ]
    return oh.make_model(
        oh.make_graph(
            [node],
            "scatternd_bench",
            inputs,
            [oh.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
        ir_version=10,
    )


def cpu_feeds_from_numpy(feeds):
    result = {}
    for name, array in feeds.items():
        dtype = TensorProto.INT64 if name == "indices" else TensorProto.FLOAT
        result[name] = runtime.tensor_from_numpy(
            name, dtype, array.shape, array.view(np.uint8).reshape(-1), True
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="case names; default: all")
    parser.add_argument("--output", type=Path, default=Path("build/scatternd_ort_extended.csv"))
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-repeat-time", type=float, default=0.3)
    args = parser.parse_args()
    if (
        args.repeat < 1
        or args.warmup < 0
        or not math.isfinite(args.max_repeat_time)
        or args.max_repeat_time <= 0
    ):
        parser.error("repeat and max-repeat-time must be positive, and warmup nonnegative")

    rng = np.random.default_rng(20261208)
    cases = [
        build_case("small", (32, 64), [0, 7, 15, 31], rng),
        build_case("embedding8", (128, 6656), [0, 3, 17, 31, 48, 63, 99, 127], rng),
        build_case("scalar_unique", (65536,), rng.permutation(65536), rng),
        build_case("scalar_unique_1m", (1 << 20,), rng.permutation(1 << 20), rng),
        build_case("slices_1m", (65536, 16), rng.integers(0, 65536, 65536), rng),
        build_case("scalar_64_destinations", (65536,), rng.integers(0, 64, 65536), rng),
        build_case("slices_8192", (2048, 64), rng.integers(0, 2048, 8192), rng),
        build_case("wide_duplicate", (2, 262144), np.ones(8, dtype=np.int64), rng),
        build_case("slices_8192_tail", (2048, 65), rng.integers(0, 2048, 8192), rng),
    ]
    unknown = set(args.cases) - {case[0] for case in cases}
    if unknown:
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")

    rows = []
    for threads in (1, 4):
        for name, shape, feeds in cases:
            if args.cases and name not in args.cases:
                continue
            cpu_feeds = cpu_feeds_from_numpy(feeds)
            for reduction in ("none", "add", "mul", "min", "max"):
                model = model_for(shape, feeds, reduction)
                builtin = ReferenceEvaluator(model, cpu_execution={"num_threads": 1})
                expected = builtin.run(None, cpu_feeds)[0]
                cpu = ReferenceEvaluator(
                    model,
                    cpu_execution={
                        "num_threads": threads,
                        "spin_policy": "park_immediately",
                        "affinity_policy": "none",
                    },
                )
                register_kernels_for_session(cpu)
                options = ort.SessionOptions()
                options.intra_op_num_threads = threads
                options.inter_op_num_threads = 1
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                reference = ort.InferenceSession(
                    model.SerializeToString(),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                set_kernel_usage_recording(cpu, True)
                actual = cpu.run(None, cpu_feeds)[0]
                if "onnx_light_cpu::ScatterND" not in used_kernel_names(cpu):
                    raise RuntimeError(f"{name}: optimized ScatterND kernel did not run")
                set_kernel_usage_recording(cpu, False)
                np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-6)
                mismatches = []
                for _ in range(10):
                    ort_value = reference.run(None, feeds)[0]
                    mismatches.append(
                        int(
                            np.count_nonzero(
                                ~np.isclose(ort_value, expected, rtol=5e-5, atol=1e-6)
                            )
                        )
                    )
                (cpu_times, ort_times), _ = measure_alternating(
                    (partial(cpu.run, None, cpu_feeds), partial(reference.run, None, feeds)),
                    repeat=args.repeat,
                    warmup=args.warmup,
                    max_repeat_time=args.max_repeat_time,
                )
                cpu_median = statistics.median(cpu_times)
                ort_median = statistics.median(ort_times)
                bad_runs = sum(count != 0 for count in mismatches)
                speedup = ort_median / cpu_median if not bad_runs else None
                row = {
                    "threads": threads,
                    "case": name,
                    "shape": str(shape),
                    "tuples": len(feeds["indices"]),
                    "reduction": reduction,
                    "cpu_us": cpu_median * 1e6,
                    "ort_us": ort_median * 1e6,
                    "speedup": speedup,
                    "samples": len(cpu_times),
                    "ort_bad_runs": bad_runs,
                    "ort_max_mismatched_elements": max(mismatches),
                }
                rows.append(row)
                comparison = f"speedup={speedup:.2f}x" if speedup is not None else "ORT INVALID"
                print(
                    f"{threads}t {name:23} {reduction:4} cpu={row['cpu_us']:9.1f}us "
                    f"ort={row['ort_us']:9.1f}us {comparison} "
                    f"samples={row['samples']} bad_ort={bad_runs}/10",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
