# onnx-light-cpu fuzz harnesses

Structured [libFuzzer](https://llvm.org/docs/LibFuzzer.html) harnesses for the
optimized kernels. They follow the onnx-light harnesses
([xadupre/onnx-light#6232](https://github.com/xadupre/onnx-light/issues/6232)),
adapted from [onnx/onnx#8944](https://github.com/onnx/onnx/pull/8944).

| File | Target | Oracle |
|------|--------|--------|
| `fuzz_kernels.cc` | Registered onnx-light-cpu kernels run through `RunNode` with a session-local registration | The onnx-light built-in kernel on the same node and inputs |
| `fuzz_compute_isa.cc` | Scalar, SSE2, SSSE3, AVX, AVX2, AVX2/FMA and AVX-512 `ml_cpu_compute` paths available on the host, and `CastConvert` at each `SimdLevel` ceiling | The onnx-light built-in kernel |
| `make_fuzz_seeds.cc` | *(seed generator, not a fuzzer)* | |

The first input byte selects the operator or routine. The following bytes pick
the element type, a bounded shape (at most 4096 elements per operand, empty
dimensions included), attributes and values. Values beyond the input come from
a deterministic stream seeded by the input, so short inputs still fill large
tensors.

Results must have the same element type and shape as the reference, and
values must agree within the tolerance of each operator: bitwise for data
movement, `Abs`, integer and boolean results, and relative/absolute bounds for
floating-point arithmetic, widened for FLOAT16 and BFLOAT16. Inputs rejected by
onnx-light are expected validation errors. The optimized kernel may also reject
inputs that the generator made invalid on purpose (out-of-range axes or
indices, incompatible shapes) or whose element type its registration does not
declare (`CollectRegisteredKernels`). Any other rejection, mismatch, sanitizer
report or write outside an output buffer aborts.

## Covered kernels

`fuzz_kernels` covers the `ai.onnx` operators: `Abs`, `Exp`, `Log`, `Tanh`,
`Sigmoid`, `Not`, `Add`, `Sub`, `Mul`, `Div`, `Mod`, `Pow`, `Equal`,
`Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `And`, `Or`, `Xor`,
`BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitShift`, `PRelu`, `Sum`, `Mean`,
`Min`, `Max`, `LayerNormalization`, `RMSNormalization`, `BatchNormalization`,
`InstanceNormalization`, `GroupNormalization`, `LpNormalization`,
`MeanVarianceNormalization`, `Softmax`, `MatMul`, `Gemm`, `ReduceSum`,
`Gather`, `Concat`, `Split`, `Slice`, `Tile`, `Cast`, `NonZero` and
`ScatterND`. `ReduceSum` inputs are INT64 because its other types delegate to
the built-in kernel.

`fuzz_compute_isa` covers float32 `Exp`, `Log`, `Tanh`, `Sigmoid` and `Abs`,
int8 and int16 `Abs`, and `CastConvert` between all fixed-width numeric types.
Element counts concentrate around multiples of the 4, 8, 16 and 32 lane widths
plus or minus one, and the input and output buffers start at arbitrary element
offsets.

Registered kernels only reach the best instruction set of the host. The
attention, quantized and `com.microsoft` kernels are not covered yet.

## Building

Clang is required. Build onnx-light first, then configure with
`ONNX_LIGHT_CPU_BUILD_FUZZERS=ON`. The harnesses are linked with
`-fsanitize=fuzzer,address,undefined` (override the sanitizers with
`ONNX_LIGHT_CPU_FUZZER_SANITIZERS`); pass the sanitizer and coverage flags in
`CXXFLAGS` to instrument the kernels as well:

```bash
CC=clang CXX=clang++ \
CXXFLAGS="-fno-omit-frame-pointer -fsanitize=fuzzer-no-link,address,undefined" \
LDFLAGS="-fsanitize=address,undefined" \
cmake -S . -B build-fuzz -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_PREFIX_PATH=<onnx-light install prefix> \
    -DONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON -DONNX_LIGHT_CPU_BUILD_PYTHON=OFF \
    -DONNX_LIGHT_CPU_INSTALL=OFF -DONNX_LIGHT_CPU_BUILD_FUZZERS=ON
cmake --build build-fuzz --target fuzz_kernels fuzz_compute_isa make_fuzz_seeds test_fuzz_harness
./build-fuzz/test_fuzz_harness
```

## Running locally

```bash
export ASAN_OPTIONS=detect_leaks=1:detect_container_overflow=0:abort_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
./build-fuzz/make_fuzz_seeds corpus/kernels corpus/compute_isa
./build-fuzz/fuzz_kernels corpus/kernels -runs=20000 -max_len=512 -timeout=25
./build-fuzz/fuzz_compute_isa corpus/compute_isa -runs=20000 -max_len=512 -timeout=25
```

Container-overflow detection is disabled because onnx-light and libstdc++ are
not instrumented. Use `-fork=N -ignore_crashes=1 -max_total_time=600` to
collect several findings in one session, and replay one with
`./build-fuzz/fuzz_kernels <crash-file>`; the abort message names the operator
(or routine), the input shapes and the first mismatching element.

The `acq - fuzz` workflow builds both harnesses with ASan and UBSan and runs a
bounded smoke check from the seed corpora.
