"""
Packed embedding gather against ONNX Runtime
============================================

Compare ``com.microsoft::GatherBlockQuantized`` on packed 2-, 4-, and 8-bit
embedding tables with 32,768 rows and 1,024 features, gathering 256 token IDs
per call. The single-threaded comparison uses C++ backend fixtures that retain
packed weights: neither runtime receives an expanded floating-point checkpoint.
Check numerical parity before timing, and feed backend tensors directly to
onnx-light-cpu.
"""

import os
import statistics
import time

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime

from onnx_light.onnx.backend import TestMode, collect_test_cases_by_name
from onnx_light.onnx.helper import tensor_dtype_to_np_dtype
from onnx_light.onnx.reference import ReferenceEvaluator
from onnx_light_cpu import register_backend_test_cases, register_kernels

register_kernels()
register_backend_test_cases()


def to_numpy(tensor):
    """Views a backend fixture as an ORT input."""
    return np.frombuffer(
        tensor.raw_data(), dtype=tensor_dtype_to_np_dtype(int(tensor.data_type))
    ).reshape(tuple(tensor.shape))


def measure(session, feeds, repeat):
    """Returns the median of a fixed, bounded number of warmed calls."""
    session.run(None, feeds)
    samples = []
    for _ in range(repeat):
        begin = time.perf_counter()
        session.run(None, feeds)
        samples.append(time.perf_counter() - begin)
    return statistics.median(samples)


repeat = 2 if os.environ.get("UNITTEST_GOING") else 30
cases = collect_test_cases_by_name(
    "^test_cpu_gather_block_quantized_.*_benchmark$",
    mode=TestMode.BENCHMARK,
    generate_benchmark_expected_outputs=False,
)
assert cases, "GatherBlockQuantized backend benchmark fixtures must be built."
labels = []
cpu_times = []
ort_times = []
for case in cases:
    names = [value.name for value in case.model.graph.input]
    cpu_feeds = dict(zip(names, case.data_sets[0].inputs, strict=True))
    ort_feeds = {name: to_numpy(value) for name, value in cpu_feeds.items()}
    cpu = ReferenceEvaluator(
        case.model, cpu_execution={"num_threads": 1, "affinity_policy": "none"}
    )
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    ort = onnxruntime.InferenceSession(
        case.model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    np.testing.assert_array_equal(cpu.run(None, cpu_feeds)[0], ort.run(None, ort_feeds)[0])
    bits = next(attr.i for attr in case.model.graph.node[0].attribute if attr.name == "bits")
    labels.append(f"{bits}-bit weights\n{ort_feeds['scales'].dtype} scales")
    cpu_times.append(measure(cpu, cpu_feeds, repeat) * 1e6)
    ort_times.append(measure(ort, ort_feeds, repeat) * 1e6)
    print(
        f"{case.name}: onnx-light-cpu={cpu_times[-1]:.1f} us, ONNX Runtime={ort_times[-1]:.1f} us"
    )

# %%
# Compare median latency
# ----------------------

x = np.arange(len(labels))
fig, ax = plt.subplots(layout="constrained")
ax.bar(x - 0.2, cpu_times, width=0.4, label="onnx-light-cpu")
ax.bar(x + 0.2, ort_times, width=0.4, label="ONNX Runtime")
ax.set_xticks(x, labels)
ax.set_ylabel("Median latency (µs)")
ax.set_title("GatherBlockQuantized: 256 IDs from a 32,768 by 1,024 table\nOne thread per runtime")
ax.legend()
fig.savefig("plot_gather_block_quantized_benchmark.png")
plt.show()
