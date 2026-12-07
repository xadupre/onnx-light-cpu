<p align="center">
  <img src="docs/_static/logo.svg" alt="onnx-light-cpu logo" width="116" height="80">
</p>

# onnx-light-cpu

[![ci-core](https://github.com/xadupre/onnx-light-cpu/actions/workflows/ci_core.yml/badge.svg)](https://github.com/xadupre/onnx-light-cpu/actions/workflows/ci_core.yml)
[![Style](https://github.com/xadupre/onnx-light-cpu/actions/workflows/style.yml/badge.svg)](https://github.com/xadupre/onnx-light-cpu/actions/workflows/style.yml)
[![Typing](https://github.com/xadupre/onnx-light-cpu/actions/workflows/typing.yml/badge.svg)](https://github.com/xadupre/onnx-light-cpu/actions/workflows/typing.yml)
[![clang-format](https://github.com/xadupre/onnx-light-cpu/actions/workflows/clang_format.yml/badge.svg)](https://github.com/xadupre/onnx-light-cpu/actions/workflows/clang_format.yml)
[![OpenSSF Scorecard](https://github.com/xadupre/onnx-light-cpu/actions/workflows/cq_scorecard.yml/badge.svg)](https://github.com/xadupre/onnx-light-cpu/actions/workflows/cq_scorecard.yml)
[![Coverage](https://codecov.io/gh/xadupre/onnx-light-cpu/branch/main/graph/badge.svg)](https://codecov.io/gh/xadupre/onnx-light-cpu)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Highly optimized CPU kernels for
[onnx-light](https://github.com/xadupre/onnx-light).

Implements ONNX operators with SIMD-accelerated kernels that dispatch at runtime
to the best available instruction set (AVX-512, AVX2, AVX, SSE2, or scalar
fallback).

Current development version: **0.2.13**. See the [changelog](CHANGELOGS.md)
for changes. CI validates the runtime integration against **onnx-light main**.

## Installation

Install the published package from PyPI:

```bash
pip install onnx-light-cpu
```

To build the current development version, use the source instructions below.

The Python package pins `onnx-light==0.2.12` in `pyproject.toml`. GitHub release
wheel downloads use the same pin. Development source builds can still use
onnx-light **main**.

### Repair the GitHub 0.2.12 release

Dispatch **Build Release Wheels** and **Build C++ Release** from the branch
containing the 0.2.12 dependency pin and the macOS `lipo` fix. Leave `tag` blank
in both workflows and `macos_only` unchecked in the wheel workflow. This builds
the corrected source instead of the original tag and stages the results as run
artifacts without changing the release.

After both runs succeed, set `WHEEL_RUN_ID` and `CPP_RUN_ID` to their IDs and run
the following in an empty directory. Replace the wheels on all platforms, but
add only the missing macOS C++ archive. The SDK workflow verifies both
architecture slices and builds and runs a standalone consumer against the
extracted SDKs before uploading the artifact.

```bash
set -e
repo=xadupre/onnx-light-cpu
archive=onnx-light-cpu-cpp-macos-universal2.tar.gz
gh run download "$WHEEL_RUN_ID" -R "$repo" --pattern 'wheels-*'
gh run download "$CPP_RUN_ID" -R "$repo" --name cpp-macos-universal2 --dir sdk
wheels=(wheels-*/onnx_light_cpu-0.2.12-*.whl)
test "${#wheels[@]}" -eq 15  # Three Python versions across five platform builds.
test -f "sdk/$archive"
gh release upload 0.2.12 -R "$repo" "${wheels[@]}" --clobber
gh release upload 0.2.12 -R "$repo" "sdk/$archive"
digest=$(gh release view 0.2.12 -R "$repo" --json assets \
  --jq ".assets[] | select(.name == \"$archive\") | .digest")
test "$digest" = "sha256:$(shasum -a 256 "sdk/$archive" | cut -d ' ' -f 1)"
```

After publishing, verify a normal install of both 0.2.12 wheels with `pip check`
and `unittests/python/wheel_registration_smoke.py` in a clean environment on
Linux, Windows, and macOS.

### Recover missing macOS release wheels

Maintainers can run **Build Release Wheels** from the Actions tab with
`tag=0.2.4` and `macos_only=true` to attach the missing wheels to the existing
release without rebuilding Linux or Windows. Select the workflow branch containing
this recovery option; the `tag` input selects the source to build.

The macOS job builds universal2 wheels for CPython 3.12, 3.13, and 3.14.
Before uploading, cibuildwheel installs each repaired wheel alongside
**onnx-light 0.2.4.1**, runs the native session-registration inference smoke test,
and calls `register_kernels()` on the macOS ARM64 runner. Recovery is complete
only after this job succeeds and the three macOS wheels appear in the release assets.

## Build from source

### Prerequisites

- C++20 compiler with AVX2 support (GCC ≥ 11, Clang ≥ 14, MSVC ≥ 2022)
- Runtime CPU: x86-64 with SSE2 (AVX/AVX2 are not required), or AArch64.
- CMake ≥ 3.15
- Python ≥ 3.12
- [nanobind](https://github.com/wjakob/nanobind) ≥ 3.0

### Python wheel (recommended)

```bash
pip install .
```

### Pixi environment

```bash
pixi install
pixi run install
pixi run test-python
```

### setup.py with C++ tests

Build the extension and run the C++ unit tests with `ctest`:

```bash
python setup.py build_ext --inplace --cpp-tests
```

### setup.py with the onnx-light integration

Build the onnx-light kernel-registration integration against a locally built,
importable onnx-light (see [onnx-light](https://github.com/xadupre/onnx-light)).
onnx-light must be built and importable (`import onnx_light`); the build locates
its `onnx_lightConfig.cmake` automatically:

```bash
python setup.py build_ext --inplace --onnx-light
```

When using a locally built onnx-light checkout, make it importable through
`PYTHONPATH` and use `--onnx-light-source`. This option discovers the headers
and links the existing runtime libraries loaded by Python; it does not rebuild
onnx-light or use `add_subdirectory`:

```bash
PYTHONPATH=../onnx-light \
    python setup.py build_ext --inplace --onnx-light-source
```

When selecting an onnx-light-cpu checkout through `PYTHONPATH`, build its native
extensions in place as well. An existing editable-install finder can override
`PYTHONPATH` for native submodules even when Python files come from the checkout.
The native import-order tests diagnose this conflict with an `ImportError` naming
the selected directory and the foreign extension, before loading either native
module. Normal package imports do not perform these origin checks.
Use an environment without the conflicting installation; setting `PYTHONPATH`
alone does not disable editable-install finders.

### Pure CMake (C++ only)

```bash
cmake -S . -B build -DONNX_LIGHT_CPU_BUILD_TESTS=ON \
      -DONNX_LIGHT_CPU_BUILD_PYTHON=OFF
cmake --build build
ctest --test-dir build
```

`onnx-light-cpu` does not own a thread pool. Direct standalone kernel calls run
on the calling thread. Kernels registered with `onnx-light` use the session
`CpuExecutor` already installed by `onnx-light` itself, so thread count,
affinity, spin policy, nesting, and inspection all come from the session
execution policy.

### SIMD targeting

Dispatch, validation, and scalar/SSE2 code use the compiler's baseline ISA.
AVX, AVX2/FMA, and AVX-512 implementations are compiled in separate translation
units and entered only after runtime CPU/OS feature checks. On x86-64, default
builds support the SSE2 baseline; operators without an eligible SIMD kernel use
their scalar fallback. Do not pass target-wide ISA options such as `-march=native`,
`-mavx2`, or `/arch:AVX2` through compiler flags when building portable binaries.
The former `ONNX_LIGHT_CPU_SIMD_FLAGS` cache entry must be removed when upgrading
an existing build directory.

AVX-512 kernels are compiled when the toolchain supports them and selected
automatically when the host CPU and operating system expose AVX-512. To build
a binary capped at AVX2 for deployment or comparable benchmarking on a newer CPU:

```bash
cmake -S . -B build -DONNX_LIGHT_CPU_MAX_SIMD_LEVEL=AVX2 \
      -DONNX_LIGHT_CPU_BUILD_TESTS=ON -DONNX_LIGHT_CPU_BUILD_PYTHON=OFF
cmake --build build
```

The ceiling preserves the SSE2 baseline, excludes AVX-512 and AMX
kernels, and makes runtime SIMD detection report at most AVX2, so kernel
dispatch and shape-dependent planning use the same AVX2 profile. It never
enables instructions unsupported by the host.
For an in-place Python build, pass the same definition through `CMAKE_ARGS`:

```bash
CMAKE_ARGS="-DONNX_LIGHT_CPU_MAX_SIMD_LEVEL=AVX2" \
    python setup.py build_ext --inplace --onnx-light-source
```

The C++ standalone CI tests both default and AVX2-ceiling builds under
`qemu-x86_64 -cpu Opteron_G1` (SSE2, no AVX) and `-cpu SandyBridge` (AVX, no
AVX2/FMA). It checks the detected level and runs kernel tests on each
feature-masked CPU, rather than merely limiting dispatch on a modern host.

## Tiny-LLM CPU benchmark

Compare ONNX Runtime and onnx-light-cpu on the original single-layer FP32
`arnir0/tiny-llm` ONNX export (for example, exported with `mobius-onnx`).
Keep any external weight files next to the model and install `onnxruntime`
in addition to onnx-light-cpu:

```bash
python -m tools.tiny_llm tiny-llm/model.onnx \
    --prompt-length 256 --threads 1 2 4 8 --warmup 10 --repeat 50 -v
```

Use `--dtype float32 float16 bfloat16` to compare all three precisions. The
half-precision models are converted from the FP32 model; ONNX Runtime CPU may
report a precision as unsupported when it has no matching kernel.
For a native FP16 model with the same input naming convention, use
`--dtype float16`. The original model is used unchanged, and the benchmark
uses the key and value caches of every layer.

Run this command from the source checkout. It reports median prefill and
one-token decode latencies in milliseconds and the ORT/CPU speedup for
each thread count. Omit `--threads` to benchmark only 4 threads. `-v`
shows progress on stderr; `-vv` also shows phase details.
Both runtimes use identical inputs, including the reference prefill KV cache
for decode, prepared once with the first thread count. Logits and all cache
outputs are checked against ONNX Runtime before timing. Use
`--allow-mismatch` to report numerical tolerance violations and still
collect timings. Preparation and each backend configuration run in separate
spawned processes; model loading, input conversion, and correctness checks
are not timed. Backend order alternates across thread counts to reduce
order bias.

### Generation benchmark

`tools/tiny_llm_generate.py` compares onnxruntime-genai with onnx-light's
native `Generate` loop and onnx-light-cpu kernels on the same models and
options. Install `onnxruntime-genai`; the script writes the `genai_config.json`
next to links to the model files, and onnx-light keeps the KV caches in
persistent bindings after its standard graph optimization:

```bash
python -m tools.tiny_llm_generate tiny-llm/model.onnx \
    --prompt-length 256 --new-tokens 10 --threads 1 4 8 --warmup 2 --repeat 10 -v
```

Each run greedily generates `--new-tokens` consecutive tokens from one random
prompt. Prefill is the median latency of the prompt plus the first token;
decode is the median latency of each following token. Session and generator
creation and native weight preparation are not timed. The onnx-light state
reuses prepared sessions between runs while resetting the prompt and KV caches;
this requires an onnx-light build with `GenerationState.prepare()`.
The `onnx-light-pipeline` row saves the optimized model as a `PipelineProto`,
loads it once with `runtime.LoadedRuntimePipeline` and creates a fresh
generation state for each run, reusing the pipeline's prepared weights.
These APIs are available in onnx-light main
([xadupre/onnx-light#6035](https://github.com/xadupre/onnx-light/pull/6035)),
but not in onnx-light 0.2.8.
A warning is printed if both runtimes generate different tokens.

## C++ usage

The numerical code lives in `ml_cpu_compute/`, next to the ONNX/Python
adapters in `onnx_light_cpu/`. It is a standalone C++20 library: the directory
can be copied and built without ONNX, onnx-light, Python, or a private thread
pool. ISA-specific compilation and runtime dispatch are unchanged.

```bash
cmake -S ml_cpu_compute -B build-compute \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build build-compute --parallel 6
cmake --install build-compute
```

The [standalone compute example](examples/cpp/standalone_compute) multiplies
two matrices directly with `ml_cpu_compute`. It links only to the installed
compute package; it does not load an ONNX model or use the onnx-light runtime.

```bash
cmake -S examples/cpp/standalone_compute -B build-compute-example \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build-compute-example --config Release --parallel 6
ctest --test-dir build-compute-example -C Release --output-on-failure -V
```

The example prints `58 64` and `139 154` on separate lines and fails if the
product is incorrect. To link your own project against the same package:

```cmake
find_package(ml_cpu_compute CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE ml_cpu_compute::ml_cpu_compute)
```

Alternatively, use `add_subdirectory(path/to/ml_cpu_compute)` and the
same target. `BUILD_SHARED_LIBS=ON` selects a shared standalone library; the
default is static. Headers are under `include/ml_cpu_compute/`, sources
under `src/`, and the C++ namespace is `ml_cpu_compute`. The CMake configuration
is in `cmake/ComputeLibrary.cmake`; standalone build options use the
`ML_CPU_COMPUTE_` prefix, including `ML_CPU_COMPUTE_MAX_SIMD_LEVEL`,
`ML_CPU_COMPUTE_HARDENING`, and `ML_CPU_COMPUTE_BUILD_TESTS`.

Compute-only C++ tests live in `ml_cpu_compute/tests/`. They cover kernel
correctness, SIMD dispatch, and the borrowed-executor contract. Run them
without building the ONNX runtime or Python extensions:

```bash
cmake -S ml_cpu_compute -B build-compute -DML_CPU_COMPUTE_BUILD_TESTS=ON
cmake --build build-compute --parallel 6
ctest --test-dir build-compute --output-on-failure
```

Only the tests require GoogleTest (downloaded by CMake). The root project's
`ONNX_LIGHT_CPU_BUILD_TESTS=ON` also enables these tests. The C++ integration
tests in `unittests/cc/` additionally require `ONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON`
and an available onnx-light C++ runtime.

Direct numerical calls run serially unless the caller borrows its own synchronous
executor through `ExecutionExecutorView` and `ExecutionExecutorScope` from
`<ml_cpu_compute/execution.h>`. ONNX kernel entry points adapt the
session's executor in `onnx_light_cpu/kernels/execution.cc`; the computation
library has no runtime dependency.

An explicit `ExecutionExecutorScope(nullptr)` forces serial execution even when
an ONNX session executor is active. Adapters distinguish this override from an
absent binding with `HasExecutionExecutorScope()` and restore the previous
binding when the scope exits.

The full runtime project also exports the computation target:

```cmake
find_package(onnx_light_cpu REQUIRED)
target_link_libraries(my_app PRIVATE onnx_light_cpu::ml_cpu_compute)
```

The previous `onnx_light_cpu::lib_onnx_light_cpu` target remains available as a
compatibility alias in that package. Runtime adapter classes and registration
functions keep their `onnx_light_cpu` namespace.

## Python usage

The Python extension exposes only the SIMD-detection helpers; the kernels
themselves are reached through onnx-light's runtime after registration (see
below), not as standalone numpy-like functions.

```python
from onnx_light_cpu.onnx_py._cpukernels import detect_simd_level, has_cpu_kernels

# Check that the CPU kernel extension is available and which SIMD level it uses
assert has_cpu_kernels()
level = detect_simd_level()  # 0=None, 1=SSE2, 2=AVX, 3=AVX2, 4=AVX512
print(f"SIMD level: {level}")
```

### Running an ONNX model with onnx-light

`register_kernels` installs the optimized kernels into
[onnx-light](https://github.com/xadupre/onnx-light)'s shared C++ kernel
dispatch table. This includes the portable `com.microsoft::CDist`,
`com.microsoft::BiasGelu`, FP32 fused `com.microsoft::Attention` with packed present state,
`com.microsoft::MultiHeadAttention`, `com.microsoft::GroupQueryAttention`, and
`com.microsoft::LinearAttention` kernels, packed 2-/4-/8-bit embedding lookup
with `com.microsoft::GatherBlockQuantized`, the standard numeric normalization
family (`BatchNormalization` through `RMSNormalization`), and their related
runtime metadata:

`BatchNormalization` implements the opset-15 inference and training contracts;
training produces `Y`, `running_mean`, and `running_var`.

```python
import numpy as np
from onnx_light.onnx.reference import ReferenceEvaluator

from onnx_light_cpu import (
    MicrosoftKernelImplementation,
    register_kernel_for_session,
    register_kernel_global,
    register_kernels_global,
)

register_kernels_global()  # installs every kernel process-wide
register_kernel_global("", "Abs")  # installs one selected kernel process-wide
# Explicit scalar correctness-oracle family for com.microsoft:
register_kernels_global(microsoft_implementation=MicrosoftKernelImplementation.NAIVE)
sess = ReferenceEvaluator(model)  # any model containing an Abs node
register_kernel_for_session(sess, "", "Abs")  # affects only sess
(y,) = sess.run(None, {"x": np.array([-1.0, 2.0, -3.0], dtype=np.float32)})
```

`register_kernels` is only available in builds compiled with the onnx-light
integration (`-DONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON`); it wraps the compiled
`onnx_light_cpu.onnx_py._cpuregister.register_all_kernels()` binding.

### Benchmarking backend test cases

The command line can benchmark selected `TestMode.BENCHMARK` cases and write
both individual measurements and per-case statistics to the `raw` and
`aggregated` sheets of an Excel workbook:

```bash
onnx-light-cpu benchmark \
    --tests "^test_cpu_(abs|gemm)_" \
    --dtypes float32 float64 \
    --output benchmark.xlsx
```

Use `--dtypes all` to include every available dtype. The same command is
available as `python -m onnx_light_cpu benchmark`. Add `--include-big` to opt
into cases whose names contain `_big_`, which are excluded by default.
By default, `--threads 0` lets the runtime and each kernel select their thread
limits. Pass a positive value, such as `--threads 4`, to set an explicit session
limit. Add `--onnxruntime` to compare against ONNX Runtime and `--markdown results.md`
to save a Markdown report.

To infer operator and dtype filters from a pull request without posting results:

```bash
onnx-light-cpu benchmark --from-pr 623 --markdown benchmark.md
```

This requires a pull request with identifiable operator changes; a version-only
change has no benchmark selection. CI triggers these benchmarks for changes under
`onnx_light_cpu/backend_test/cases/`, `onnx_light_cpu/kernels/`,
`ml_cpu_compute/src/`, or `ml_cpu_compute/include/`, not for release metadata alone.

Global registrations are owned by the process-wide dispatch table and are
observed by sessions that resolve their nodes afterwards. Session registrations
are owned by one evaluator and do not modify another evaluator or the global
table. Repeating either operation replaces the same kernel by default; pass
`replace=False` to retain an existing registration.

Custom-domain graph construction and differentiation use the matching schema
and gradient helpers:

```python
from onnx_light.onnx_core.graph_builder import GraphBuilder
from onnx_light_cpu import operator_schema_lookup, register_custom_gradients

builder = GraphBuilder("custom", schema_lookup=operator_schema_lookup)
gradient_registry = register_custom_gradients()
```

> **Registration seems ignored?** The kernels only take effect when
> `onnx-light-cpu` links the *same* `lib_onnx_core` that the running
> `onnx_light` package uses. Linking a different runtime creates two independent
> dispatch tables, so registration populates one the evaluator never reads.
> Use `--onnx-light-source` with the intended checkout on `PYTHONPATH`, or
> `--onnx-light` (`find_package`) with its matching installed CMake package.
> See the "Registering kernels" documentation page for details.

For a native C++ integration, build with `-DONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON`
(requires the [onnx-light](https://github.com/xadupre/onnx-light) C++ package).
This builds `lib_onnx_light_cpu_kernels`, whose adapters derive from
onnx-light's `KernelBase`. Calling `onnx_light_cpu::RegisterAllKernels()`
installs the complete inventory into onnx-light's shared kernel dispatch table;
families can also be registered directly, for example with
`RegisterNormalizationKernels()`:

```cpp
#include <onnx_light_cpu/kernels/register_kernels.h>

onnx_light_cpu::RegisterKernelGlobal("", "Abs");
onnx_light_cpu::RegisterAllKernelsGlobal();
onnx_light_cpu::RegisterKernelForSession(runtime_context, "", "Abs");
onnx_light_cpu::RegisterAllKernelsForSession(runtime_context);
```

See the
[standalone C++ inference example](examples/cpp/standalone_inference/README.md)
for a separate CMake project that loads or creates an ONNX model, executes it
through `onnx-light`, and confirms that an `onnx-light-cpu` kernel was used.

The same registration is exposed to Python (in builds compiled with the
onnx-light integration) as `onnx_light_cpu.onnx_py._cpuregister.register_all_kernels()`.

Performance-oriented kernels use the available SIMD paths and, where
applicable, onnx-light's shared CPU executor. Portable kernels retain scalar
fallbacks for every supported platform and data type.

## Testing

### C++ tests

```bash
cmake -S . -B build -DONNX_LIGHT_CPU_BUILD_TESTS=ON \
      -DONNX_LIGHT_CPU_BUILD_PYTHON=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

### Python tests

```bash
pip install -e .[dev]
pytest unittests/python/
```

## Documentation

The full documentation is published at
[xadupre.github.io/docs/onnx-light-cpu](https://xadupre.github.io/docs/onnx-light-cpu/).

It is built with [Sphinx](https://www.sphinx-doc.org/) and
includes an auto-generated table of the available kernels plus a runnable
example gallery:

```bash
pip install -e .[docs]
sphinx-build -b html docs dist/html
```

## Architecture

The kernel uses runtime CPU feature detection (CPUID on x86) to select the
optimal SIMD implementation:

1. **AVX-512F** (512-bit): Processes 16 float32s / 8 float64s per iteration
2. **AVX2** (256-bit): Processes 8 float32s / 4 float64s per iteration, native `pabsd` for int32
3. **AVX** (256-bit): Processes 8 float32s / 4 float64s per iteration
4. **SSE2** (128-bit): Processes 4 float32s / 2 float64s per iteration
5. **Scalar**: Standard C++ fallback for non-x86 platforms

The detection result is cached in a static variable (thread-safe due to C++11
static initialization guarantees), so the dispatch overhead is paid only once.

## License

Apache-2.0. See [LICENSE](LICENSE).
