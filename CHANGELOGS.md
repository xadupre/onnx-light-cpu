# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.3.1] – Unreleased

- Migrated kernels and tests to the slot-based `RuntimeContext` API of onnx-light main ([xadupre/onnx-light#6306](https://github.com/xadupre/onnx-light/pull/6306)): inputs are read with `GetInput(node, i, rt)` instead of `rt.tensors()`, and encoded `MatMulNBits` weights are looked up with `HasStructuredValue`/`GetValue` instead of `rt.values()`.
- Adapted kernels and tests to the onnx-light runtime `Tensor`, which no longer has a name field ([#1275](https://github.com/xadupre/onnx-light-cpu/pull/1275)).
- Adapted the backend correctness runner and C++ tests to `SubgraphSession::Run` binding inputs by formal position instead of name ([xadupre/onnx-light#6360](https://github.com/xadupre/onnx-light/pull/6360)).
- Fixed the hardening workflow, which failed resolving onnx-light from PyPI; it now builds against the pinned onnx-light GitHub release.
- Removed the standalone `benchmark_model.py` script. Use `python -m onnx_light benchmark` for model benchmarks.
- Fixed the scheduled pixi workflow, which failed collecting the kernel end-to-end tests because the onnx-light integration extension was not built; it now builds it against the pinned onnx-light release ([#1266](https://github.com/xadupre/onnx-light-cpu/issues/1266)).

### Improvements

- Added `Transpose`, `ReduceMean` and `Where` CPU kernels, split few-batch FP16 `MatMul` products by rows, added a single-row FP16 GEMM fast path for decode attention, used AVX512-FP16 tiles for column tails, and avoided subnormal arithmetic in masked `Softmax`; a 4-layer Qwen2 FP16 prefill of 1024 tokens drops from 62 ms to 14 ms ([#1265](https://github.com/xadupre/onnx-light-cpu/pull/1265)).
- Reduced the per-call overhead of binary elementwise, `ReduceMean`, `Transpose`, `Cast`, `Concat`, `Split` and `MatMul` kernels: inputs are validated once, error strings are only built on failure, binary broadcast plans are looked up without allocating, attributes are parsed once per node, and small per-call metadata stays on the stack; a chain of FP16 `[1,1,32]` `Add` nodes drops from 1.30 to 0.39 µs per node.
- Let the runtime reuse a released input buffer as the output of `Add`, `Sub`, `Mul`, `Div`, `Sum`, `Mean`, `Min`, `Max`, `Abs`, `Exp`, `Log`, `Tanh`, `Sigmoid`, `Softmax`, `Not`, `com.microsoft::Gelu` and `com.microsoft::BiasGelu` (input `A` only) by overriding `KernelBase::MayRunInPlace`, and stopped `Sum`, `Mean`, `Min` and `Max` from deep-copying their inputs on every call; requires onnx-light with [xadupre/onnx-light#6326](https://github.com/xadupre/onnx-light/pull/6326) ([#1273](https://github.com/xadupre/onnx-light-cpu/pull/1273)).
- Added a `com.microsoft::FusedMatMul` CPU kernel (`alpha`, `transA`, `transB`; `transBatchA` and `transBatchB` are rejected) for float, double, float16 and bfloat16, and a `MicrosoftFusedMatMul` pattern that folds a `Transpose` swapping the last two axes of a `MatMul` operand into it, so decode attention no longer copies the transposed K cache; a single-row FP16/BF16 product with a transposed `B` reduces contiguous rows of `B` without packing. A 4-layer Qwen2 FP16 decode step after a 1024-token prefill drops from 0.88 to 0.69 ms (0.67 to 0.59 ms with the generation state) ([#1274](https://github.com/xadupre/onnx-light-cpu/pull/1274)).

## [0.2.16] – 2026-12-21

### Improvements

- `benchmark_model.py` and `benchmark_model_generate.py` generate their model from a Hugging Face model ID with the block builder of `../yet-another-onnx-builder`, with pretrained or random weights, a selected dtype and number of layers, and reuse a model already generated ([#1229](https://github.com/xadupre/onnx-light-cpu/pull/1229)).
- Added an `ai.onnx::Tile` kernel that copies contiguous blocks, doubles repeated ones and uses the runtime executor, replacing the per-element built-in kernel; the grouped-query KV-cache expansion of a Qwen2 decode step drops from 6.1 ms to 18 µs ([#1230](https://github.com/xadupre/onnx-light-cpu/pull/1230)).
- Added structured libFuzzer harnesses comparing the registered kernels and every per-ISA compute routine available on the host with the onnx-light built-in kernels under ASan and UBSan, with a CI smoke run ([#1236](https://github.com/xadupre/onnx-light-cpu/pull/1236)).
- Added CPU support for signed `BitShift` inputs in ONNX opset 28 and later, and for `INT32`, `INT64`, `UINT32`, and `UINT64` inputs to `MatMul` ([#1252](https://github.com/xadupre/onnx-light-cpu/pull/1252), [#1253](https://github.com/xadupre/onnx-light-cpu/pull/1253)).
- Added `DOUBLE` support to the `Tanh` CPU kernel and `FLOAT` and `DOUBLE` support to the `ReduceSum` CPU kernel ([#1254](https://github.com/xadupre/onnx-light-cpu/pull/1254), [#1255](https://github.com/xadupre/onnx-light-cpu/pull/1255)).

### Fixes

- `LayerNormalization` and `RMSNormalization` return an empty output for an empty normalized region instead of raising, as onnx-light does ([#1236](https://github.com/xadupre/onnx-light-cpu/pull/1236)).

### Packaging

- Embedded a versioned CycloneDX software bill of materials in Python wheels and validated it against wheel metadata before release upload ([#1235](https://github.com/xadupre/onnx-light-cpu/pull/1235)).

### Documentation & CI

- Simplified the changelog by removing version-only entries and unnecessary line wraps.
- Simplified the benchmark gallery and clarified how to read the runtime comparisons and processor performance plots. Added a `GatherBlockQuantized` latency chart for a larger embedding workload ([#1243](https://github.com/xadupre/onnx-light-cpu/pull/1243), [#1244](https://github.com/xadupre/onnx-light-cpu/pull/1244)).
- Committed a Pixi lockfile for reproducible environments and automated weekly dependency update pull requests ([#1234](https://github.com/xadupre/onnx-light-cpu/pull/1234)).
- Consolidated the C++ tests into `ml_cpu_compute_tests` and `onnx_light_cpu_tests` while keeping individual CTest case discovery ([#1256](https://github.com/xadupre/onnx-light-cpu/pull/1256)).
- Standardized ONNX helper imports in Python benchmarks, examples, and tests, and added a regression check for the aliases ([#1257](https://github.com/xadupre/onnx-light-cpu/pull/1257)).

## [0.2.15] – 2026-12-17

### Improvements

- Moved `ScatterND` to `ml_cpu_compute` and parallelized `add`, `mul`, `min`, and `max` reductions without changing the order of updates to duplicate indices ([#1204](https://github.com/xadupre/onnx-light-cpu/pull/1204)).
- Sped up AVX2 INT4 `MatMulNBits` prefill and decode with shared weight packing and specialized single-row and multi-row kernels; also widened long causal attention tiles and parallelized large KV cache copies ([#1211](https://github.com/xadupre/onnx-light-cpu/pull/1211)).
- Used runtime value slots to read inputs on the INT4 generation path, avoiding repeated synchronization of the tensor lookup table ([#1214](https://github.com/xadupre/onnx-light-cpu/pull/1214)).
- Routed eligible unmasked rank-3 `com.microsoft::MultiHeadAttention` through the shared tiled attention engine and optimized eligible FP32 AVX-512 cases ([#1218](https://github.com/xadupre/onnx-light-cpu/pull/1218)).
- Added AVX-512 FP32 `com.microsoft::Gelu`, FP64 skinny-N `Gemm`/`MatMul`, and specialized FP32 channels-first `CausalConvWithState`; reused exact integer divisors in INT32 broadcast division ([#1216](https://github.com/xadupre/onnx-light-cpu/pull/1216)).
- Added AVX-512BW acceleration for contiguous INT16 `Greater` comparisons ([#1217](https://github.com/xadupre/onnx-light-cpu/pull/1217)).

### Benchmarking

- Renamed the development tools package to `tools_ol_cpu`, renamed the model benchmark scripts and tests, and made the generation benchmark use the model's native dtype. Both scripts use a local ONNX model without downloading one; `benchmark_model.py` now reports progress by default ([#1208](https://github.com/xadupre/onnx-light-cpu/pull/1208)).
- Improved generation benchmark progress and state reuse, supported models without `position_ids`, and rejected stale staged model links ([#1209](https://github.com/xadupre/onnx-light-cpu/pull/1209), [#1210](https://github.com/xadupre/onnx-light-cpu/pull/1210), [#1215](https://github.com/xadupre/onnx-light-cpu/pull/1215)).

## [0.2.12] – 2026-12-07

### Packaging

- Enabled onnx-light integration in prebuilt C++ release archives and added a standalone inference smoke test against the extracted SDKs ([#1195](https://github.com/xadupre/onnx-light-cpu/pull/1195)).
- Fixed a stale wheel dependency pin, added a wheel dependency check, and documented how to rebuild the affected release artifacts ([#1201](https://github.com/xadupre/onnx-light-cpu/pull/1201)).

## [0.2.11] – 2026-12-05

### Improvements

- Added a standalone C++ example that uses the installed `ml_cpu_compute` package without the onnx-light runtime ([#1187](https://github.com/xadupre/onnx-light-cpu/pull/1187)).
- `MatMulNBits` implements FLOAT16 accumulation for `accuracy_level=2` and BFLOAT16 operands with FLOAT32 accumulation for `accuracy_level=3` ([#1164](https://github.com/xadupre/onnx-light-cpu/pull/1164)).
- `MatMul` and `Gemm` prepack constant `B` initializers for FLOAT, DOUBLE, FLOAT16 and BFLOAT16 into shared session panels; small-M and transposed-weight products avoid per-call packing. AVX2/FMA constant-weight `MatMul` reuses paired panels for attention, feed-forward and logits projections, writing FLOAT16/BFLOAT16 results directly from FP32 accumulators ([#1172](https://github.com/xadupre/onnx-light-cpu/pull/1172)).
- Improved LLM prefill and decode with compact FLOAT16 weight panels at all reduction depths, dynamic GEMM work scheduling, and less AVX2 register spilling ([#1173](https://github.com/xadupre/onnx-light-cpu/pull/1173), [#1176](https://github.com/xadupre/onnx-light-cpu/pull/1176)).
- Added CPU support for ONNX opset-29 `LinearAttention`, including compact query/key heads and an optional per-token state output. Earlier opsets and the `com.microsoft` operator are unchanged ([#1174](https://github.com/xadupre/onnx-light-cpu/pull/1174)).
- Added `tools/tiny_llm.py` to compare ONNX Runtime and onnx-light-cpu on prefill and decode, including native FLOAT16 models and graph optimization when supported by onnx-light ([#1172](https://github.com/xadupre/onnx-light-cpu/pull/1172), [#1173](https://github.com/xadupre/onnx-light-cpu/pull/1173), [#1175](https://github.com/xadupre/onnx-light-cpu/pull/1175)).
- Added `tools/tiny_llm_generate.py` to compare prefill and per-token decode latency between onnxruntime-genai and native onnx-light `Generate` with onnx-light-cpu kernels, using either a reused prepared session or a loaded `PipelineProto` ([#1182](https://github.com/xadupre/onnx-light-cpu/pull/1182)).

### Fixes

- Accepted tensor weights with `weight_prepacked=1` and separate scales in `MatMulNBits` shape inference. CPU execution still rejects this format ([#1166](https://github.com/xadupre/onnx-light-cpu/pull/1166)).
- Fixed `LpNormalization` overflow when normalizing subnormal inputs ([#1168](https://github.com/xadupre/onnx-light-cpu/pull/1168)).
- Accepted INT32 `seqlens_k` with shape `[batch, 1]` in addition to `[batch]` in `com.microsoft::GroupQueryAttention`, supporting Qwen3 exports ([#1179](https://github.com/xadupre/onnx-light-cpu/pull/1179)).

### Documentation & CI

- Fixed section headings that broke strict documentation builds ([#1161](https://github.com/xadupre/onnx-light-cpu/pull/1161)).
- Grouped Dependabot updates and moved checks to a monthly schedule ([#1162](https://github.com/xadupre/onnx-light-cpu/pull/1162)).
- Bounded Arm SVE emulator runs and exposed per-test timing diagnostics ([#1168](https://github.com/xadupre/onnx-light-cpu/pull/1168)).
- Added Linux x86 disassembly checks for SIMD instructions and register spills in selected AVX2 and AVX-512 GEMM tiles ([#1169](https://github.com/xadupre/onnx-light-cpu/pull/1169), [#1171](https://github.com/xadupre/onnx-light-cpu/pull/1171), [#1173](https://github.com/xadupre/onnx-light-cpu/pull/1173)).
- Updated release integration CI to select the newest published onnx-light release at or above the declared minimum that provides a compatible wheel ([#1183](https://github.com/xadupre/onnx-light-cpu/pull/1183)).
- Avoided false-positive code scanning alerts for byte offsets in the binary broadcast tests ([#1183](https://github.com/xadupre/onnx-light-cpu/pull/1183)).

## [0.2.8] – 2026-11-16

### Improvements

- Added opt-in C++ weight and bias quantization preparation for CPU graphs before QDQ fusion ([#1147](https://github.com/xadupre/onnx-light-cpu/pull/1147)).

### Fixes

- Honor the `MeanVarianceNormalization` epsilon attribute from opset 29 ([#1157](https://github.com/xadupre/onnx-light-cpu/pull/1157)).

### Documentation & CI

- Benchmarked prepared wide-projection scheduling across prefill and decode ([#1146](https://github.com/xadupre/onnx-light-cpu/pull/1146)).
- Displayed the documentation generation date alongside the package version ([#1151](https://github.com/xadupre/onnx-light-cpu/pull/1151)).
- Moved Python coverage reporting from pull-request CI to a weekly workflow ([#1153](https://github.com/xadupre/onnx-light-cpu/pull/1153)).

## [0.2.7] – Unreleased

### Improvements

- Implemented `com.microsoft::Attention` with schema, shape inference and scratch-memory support, enabling native Whisper encoder and decoder generation ([#1125](https://github.com/xadupre/onnx-light-cpu/pull/1125)).
- Registered `com.microsoft::Gelu` (exact erf form) for FLOAT, DOUBLE, FLOAT16 and BFLOAT16, unblocking Qwen3.5 vision graphs ([#1115](https://github.com/xadupre/onnx-light-cpu/pull/1115)).
- Aligned CPU `Gemm` with the opset-29 contract: vector and batched A inputs, transposition of the final two axes, broadcast bias validated even when `beta=0`, zero-depth products, and empty batches handled without matrix-size overflow; earlier opsets keep the rank-2 restriction ([#1136](https://github.com/xadupre/onnx-light-cpu/pull/1136), [#1131](https://github.com/xadupre/onnx-light-cpu/pull/1131)).
- Paired adjacent packed panels in the prepared AVX-512 FP32 LM-head path, reusing A broadcasts and improving throughput ([#1112](https://github.com/xadupre/onnx-light-cpu/pull/1112)).
- Reserved runtime-owned generic GEMM scratch before executor dispatch, removing worker-side allocation ([#1113](https://github.com/xadupre/onnx-light-cpu/pull/1113)).
- Set all seven `com.microsoft` fusion patterns to priority 3 ([#1118](https://github.com/xadupre/onnx-light-cpu/pull/1118)).

### Fixes

- Included the head-sink buffer in `Attention` peak-memory estimates ([#1108](https://github.com/xadupre/onnx-light-cpu/pull/1108)).
- Corrected native `MatMul` peak-memory estimates using the execution plans' packing formulas ([#1110](https://github.com/xadupre/onnx-light-cpu/pull/1110)).
- Preserved CUDA `QMoE` shape inference for sparse-mixer graphs after global CPU registration; CPU execution still rejects sparse routing ([#1124](https://github.com/xadupre/onnx-light-cpu/pull/1124)).
- Diagnosed native extensions selected from another installation when packages come from `PYTHONPATH` ([#1123](https://github.com/xadupre/onnx-light-cpu/pull/1123)).
- Fixed the invalid-regex benchmark test on Python 3.12 ([#1122](https://github.com/xadupre/onnx-light-cpu/pull/1122)).

### Documentation & CI

- Fixed `python setup.py build_ext --inplace` against onnx-light main, requiring onnx-light>=0.2.7 ([#1119](https://github.com/xadupre/onnx-light-cpu/pull/1119)).
- Added a pull-request CI job validating the latest published onnx-light release ([#1137](https://github.com/xadupre/onnx-light-cpu/pull/1137)).
- Replaced machine-specific paths in documentation with portable relative paths ([#1135](https://github.com/xadupre/onnx-light-cpu/pull/1135)).
- Fixed title underlines breaking strict documentation builds ([#1129](https://github.com/xadupre/onnx-light-cpu/pull/1129)).

## [0.2.6] – Unreleased

### Improvements

- Fused AVX2/FMA online `Attention` max subtraction, masked exponential, and reduction into one pass, preserving mask and nonfinite-input behavior without additional scratch memory; scalar and AVX-512 dispatch remain unchanged ([#1096](https://github.com/xadupre/onnx-light-cpu/pull/1096)).
- Kept wide AVX-512 FP32 GEMM accumulators in registers by splitting MR12 products into tiles of at most 32 columns, reducing register spills and improving measured Intel AVX-512 `Attention` latency ([#1097](https://github.com/xadupre/onnx-light-cpu/pull/1097)).

### Fixes

- Preserved the A row stride in AVX-512 FP32 GEMM scalar column tails ([#1097](https://github.com/xadupre/onnx-light-cpu/pull/1097)).
- Added metadata-only `com.microsoft::QMoE` shape inference for GPT-OSS FP4 models with 17 positional input slots, FLOAT8E8M0 block scales, and per-expert FLOAT global scales. Validated both packed layouts and block alignment, including symbolic hidden dimensions, improved arity diagnostics, and accepted empty extended slots for integer CPU execution; FP4 execution remains unsupported ([#1099](https://github.com/xadupre/onnx-light-cpu/pull/1099)).

### Documentation & CI

- Replaced platform-specific onnx-light wheel requirements with a single `onnx-light>=0.2.5` dependency, deriving CI, release-wheel URLs, and CMake minimum-version constraints from project metadata ([#1092](https://github.com/xadupre/onnx-light-cpu/pull/1092)).

## [0.2.5] – Unreleased

### Improvements

- Migrated all 14 peak-memory callbacks to onnx-light 0.2.5's node-aware `PeakMemoryEstimate` interface, preserving concrete scratch bounds and distinguishing exact zero workspace from unresolved symbolic estimates ([#1087](https://github.com/xadupre/onnx-light-cpu/pull/1087)).
- Added mandatory onnx-light 0.2.5 GitHub wheel dependencies selected by Python 3.12–3.14, operating system, and architecture. These direct URLs prevent PyPI publication and require the matching upstream wheel to be available, with no older-version fallback ([#1087](https://github.com/xadupre/onnx-light-cpu/pull/1087)).
- Connected immutable FLOAT `MatMul` LM-head weights to runtime-owned, shared panel preparation on AVX2 and AVX-512, avoiding repeated packing for eligible prefill projections. Preparation adds persistent memory and startup cost; decode and unsupported inputs retain generic execution, and FLOAT16/BFLOAT16 paths are unchanged ([#1078](https://github.com/xadupre/onnx-light-cpu/pull/1078)).

### Documentation & CI

- Aligned CI and release tooling with onnx-light 0.2.5, enforced its minimum version in source and exported CMake configurations, isolated AVX2 benchmark source checkouts on persistent runners, and corrected native registration-extension detection ([#1087](https://github.com/xadupre/onnx-light-cpu/pull/1087)).
- Added a macOS-only release-wheel recovery workflow for existing tags, with universal2 builds for Python 3.12–3.14 and native session-registration smoke checks before uploading ([#1086](https://github.com/xadupre/onnx-light-cpu/pull/1086)).

## [0.2.3] – Unreleased

### New Features

- Added `RotaryEmbedding` CPU kernels for ONNX and `com.microsoft` with FLOAT, FLOAT16, and BFLOAT16 inputs and split-half or interleaved layouts ([#883](https://github.com/xadupre/onnx-light-cpu/pull/883)).
- Added `com.microsoft::MoE` decoder inference for FLOAT, FLOAT16, and BFLOAT16 with softmax top-k routing and interleaved SwiGLU ([#913](https://github.com/xadupre/onnx-light-cpu/pull/913)).
- Added `com.microsoft::QMoE` inference with INT4/INT8 CPU expert weights, block-wise scales, fused SwiGLU or separate FC3 projections, and FLOAT, FLOAT16, and BFLOAT16 activations ([#941](https://github.com/xadupre/onnx-light-cpu/pull/941)).
- Added `com.microsoft::MultiHeadAttention` v1 CPU support for self- and cross-attention, projection bias, masks, and KV caches with FLOAT, FLOAT16, and BFLOAT16 inputs ([#935](https://github.com/xadupre/onnx-light-cpu/pull/935)).
- Added `com.microsoft::CausalConvWithState` CPU support ([#934](https://github.com/xadupre/onnx-light-cpu/pull/934)).
- Added `com.microsoft::GatherBlockQuantized` CPU support for packed 2-/4-/8-bit embeddings with FLOAT/FLOAT16 scales, optional packed zero points, and INT32/INT64 indices, dequantizing only selected rows ([#973](https://github.com/xadupre/onnx-light-cpu/pull/973)).

### Improvements

- Extracted numerical implementations into the independently buildable `ml_cpu_compute` C++20 library, without ONNX or Python dependencies; ONNX adapters retain session-owned scheduling ([#953](https://github.com/xadupre/onnx-light-cpu/pull/953)).
- Aligned the package and remaining integration jobs with onnx-light 0.2.0 and its standalone proto headers ([#952](https://github.com/xadupre/onnx-light-cpu/pull/952), [#967](https://github.com/xadupre/onnx-light-cpu/pull/967)).
- Updated release builds, CI jobs, and setup guidance to target onnx-light 0.2.1 ([#1053](https://github.com/xadupre/onnx-light-cpu/pull/1053)).
- Adopted onnx-light's required declarative preparation API for immutable `MatMulNBits` inputs, with deferred execution and source, temporary, and prepared memory estimates ([#956](https://github.com/xadupre/onnx-light-cpu/pull/956)).
- Supported encoded INT2/INT4/INT8 `MatMulNBits` weights with embedded scales, without repacking them for VNNI execution ([#895](https://github.com/xadupre/onnx-light-cpu/pull/895)).
- Added encoded INT3 `MatMulNBits` weights with block size 32 ([#915](https://github.com/xadupre/onnx-light-cpu/pull/915)).
- Extended INT2/INT4/INT8 `MatMulNBits` to power-of-two block sizes of at least 16, explicit zero points, and partial groups, including block-128 ternary weights ([#947](https://github.com/xadupre/onnx-light-cpu/pull/947)).
- Added prepared INT8 `MatMulNBits` paths for Qwen prefill and decode ([#893](https://github.com/xadupre/onnx-light-cpu/pull/893), [#923](https://github.com/xadupre/onnx-light-cpu/pull/923)).
- Added low-level constant-B AVX2 FP32 LM-head panel preparation and bounded BFLOAT16 `MatMul` conversion; LM-head preparation is not yet connected to the runtime `MatMul` kernel ([#922](https://github.com/xadupre/onnx-light-cpu/pull/922)).
- Added interleaved rotary pairing for `GroupQueryAttention` query and key inputs ([#906](https://github.com/xadupre/onnx-light-cpu/pull/906)).
- Added per-head attention sinks and partial rotary embeddings to `GroupQueryAttention` ([#933](https://github.com/xadupre/onnx-light-cpu/pull/933), [#942](https://github.com/xadupre/onnx-light-cpu/pull/942)).
- Optimized `BatchNormalization` for contiguous channels and improved normalization moment stability with Chan aggregation ([#870](https://github.com/xadupre/onnx-light-cpu/pull/870), [#888](https://github.com/xadupre/onnx-light-cpu/pull/888)).
- Added allocation-free COMPLEX64 and COMPLEX128 input and output support to the CPU Cast kernel.
- Added `com.microsoft::SkipLayerNormalization` for FLOAT, FLOAT16, and BFLOAT16 decoder graphs, including optional beta, bias, saved statistics, and residual outputs ([#896](https://github.com/xadupre/onnx-light-cpu/issues/896)).
- Added an explicitly opt-in, naive-kernel-gated rewrite removing redundant casts around `com.microsoft::SkipSimplifiedLayerNormalization`, preserving FP32 accumulation and residual semantics and converting exactly representable weights directly to FLOAT16 initializers ([#1044](https://github.com/xadupre/onnx-light-cpu/pull/1044)).
- Added a CPU-targeted graph rewrite fusing TopK routing and two `GroupedMatMul` expert layers into `com.microsoft::MoE` for FLOAT inputs, constant weights, and identity, Relu, or tanh-Gelu activations, preserving routing probabilities and low-index tie breaking ([#1059](https://github.com/xadupre/onnx-light-cpu/pull/1059)).
- Reduced AVX2 `Attention` latency with direct tile products, short-query tiling, and eligible fused softmax and strided output writes; the follow-up does not improve the default AVX-512 path ([#1024](https://github.com/xadupre/onnx-light-cpu/pull/1024), [#1042](https://github.com/xadupre/onnx-light-cpu/pull/1042)).
- Further reduced dense rank-four FP32 `Attention` latency for Intel Core AVX2/FMA profiles with at least 128 queries through QK blocking and register-tiled value products; AMD, generic, and default AVX-512 paths remain unchanged ([#1060](https://github.com/xadupre/onnx-light-cpu/pull/1060)).
- Added guarded 32-row AVX2 tiles for `GroupQueryAttention` ([#1033](https://github.com/xadupre/onnx-light-cpu/pull/1033)).
- Reduced AVX2 `MatMul` square and skinny-M latency through register-resident accumulation and panel scheduling, and reduced `Gemm` register spills; skinny-N retains its original implementation ([#1037](https://github.com/xadupre/onnx-light-cpu/pull/1037), [#1039](https://github.com/xadupre/onnx-light-cpu/pull/1039)).
- Added packed AVX2 FLOAT comparisons for `Greater`, `GreaterOrEqual`, `Less`, and `LessOrEqual` ([#1004](https://github.com/xadupre/onnx-light-cpu/pull/1004), [#1008](https://github.com/xadupre/onnx-light-cpu/pull/1008), [#1012](https://github.com/xadupre/onnx-light-cpu/pull/1012), [#1031](https://github.com/xadupre/onnx-light-cpu/pull/1031)).
- Accelerated boolean `And`, `Or`, and `Xor` with AVX2 bulk and broadcast kernels ([#1019](https://github.com/xadupre/onnx-light-cpu/pull/1019), [#1020](https://github.com/xadupre/onnx-light-cpu/pull/1020), [#1026](https://github.com/xadupre/onnx-light-cpu/pull/1026)).
- Reduced AVX2 `Sigmoid` and `Softmax` register pressure and accelerated FLOAT `Tanh` with a rational approximation ([#1005](https://github.com/xadupre/onnx-light-cpu/pull/1005), [#1007](https://github.com/xadupre/onnx-light-cpu/pull/1007), [#1023](https://github.com/xadupre/onnx-light-cpu/pull/1023)).
- Accelerated FLOAT/FLOAT16 split-half `RotaryEmbedding` with AVX and AVX2/F16C vector paths ([#1014](https://github.com/xadupre/onnx-light-cpu/pull/1014)).
- Reduced FLOAT16 `CausalConvWithState` conversion overhead with bounded tiles and FLOAT16 `SimplifiedLayerNormalization` row overhead with batched dispatch ([#1021](https://github.com/xadupre/onnx-light-cpu/pull/1021), [#1022](https://github.com/xadupre/onnx-light-cpu/pull/1022)).
- Reduced AVX2 FLOAT `CDist` latency with 4-by-16 output tiles and `TreeEnsemble` batch interleaving overhead ([#1006](https://github.com/xadupre/onnx-light-cpu/pull/1006), [#1013](https://github.com/xadupre/onnx-light-cpu/pull/1013)).
- Improved cache locality for large, wide, parallel depth-4 FLOAT `TreeEnsemble` workloads with 64-tree by 4-row tiles, preserving the serial path and partition-local accumulation order without additional scratch allocations ([#1071](https://github.com/xadupre/onnx-light-cpu/pull/1071)).
- Enabled streaming stores for eligible serial, out-of-place AVX2 FLOAT `Add` and `Div` tensors exceeding both 32 MiB and detected L3 capacity, preserving cached stores for other paths ([#1032](https://github.com/xadupre/onnx-light-cpu/pull/1032), [#1036](https://github.com/xadupre/onnx-light-cpu/pull/1036)).
- Enabled AVX FLOAT `Abs` streaming stores at the L3-capacity boundary rather than only above it ([#1009](https://github.com/xadupre/onnx-light-cpu/pull/1009)).

### Fixes

- Accepted dynamic structured `MatMulNBits` weight inputs during shape inference without requiring a concrete encoded value ([#905](https://github.com/xadupre/onnx-light-cpu/pull/905)).
- Avoided double-counting shared `MatMulNBits` preparation buffers against the runtime preparation budget ([#961](https://github.com/xadupre/onnx-light-cpu/pull/961)).
- Normalized `MultiHeadAttention` softmax weights before FP32 value accumulation to avoid overflow for representable results, while preserving zero output for fully masked rows ([#943](https://github.com/xadupre/onnx-light-cpu/pull/943)).
- Fixed source builds with symlinked onnx-light extensions and compilation against its standalone threading library ([#932](https://github.com/xadupre/onnx-light-cpu/pull/932), [#955](https://github.com/xadupre/onnx-light-cpu/pull/955)).
- Fixed Windows release-wheel repair with external onnx-light DLLs ([#924](https://github.com/xadupre/onnx-light-cpu/pull/924)).
- Preserved FLOAT16/BFLOAT16 `com.microsoft::LinearAttention` graph construction after CPU registration, with graph-only backend cases kept separate from executable CPU cases; native Microsoft CPU execution remains FLOAT-only ([#1046](https://github.com/xadupre/onnx-light-cpu/pull/1046)).

### Documentation & CI

- Displayed the package version on the documentation homepage ([#1067](https://github.com/xadupre/onnx-light-cpu/pull/1067)).
- Hardened `MatMulNBits` bias-fusion test assertions and expanded coverage of floating-point types, packed widths, ONNX domains, and Add input order without changing production fusion logic ([#1063](https://github.com/xadupre/onnx-light-cpu/pull/1063)).
- Corrected the published-wheel compatibility guide to reference onnx-light 0.1.32 and added a regression check that keeps it aligned with the release version ([#901](https://github.com/xadupre/onnx-light-cpu/pull/901)).
- Generated C++ kernel and custom-operator API pages from Doxygen declarations ([#887](https://github.com/xadupre/onnx-light-cpu/pull/887)).
- Enabled weekly Dependabot updates for GitHub Actions and Python dependencies ([#872](https://github.com/xadupre/onnx-light-cpu/pull/872)).
- Verified Linux compatibility with recent onnx-light `main` revisions using the existing C++ and Python suites ([#963](https://github.com/xadupre/onnx-light-cpu/pull/963), [#965](https://github.com/xadupre/onnx-light-cpu/pull/965)).
- Fixed Pixi CI setup when no lockfile is committed ([#925](https://github.com/xadupre/onnx-light-cpu/pull/925)).
- Corrected benchmarks to feed CPU backend tensors directly and report loaded runtime versions, native module paths, and SIMD/build provenance ([#1042](https://github.com/xadupre/onnx-light-cpu/pull/1042)).
- Documented the unreproduced AVX2 `Split` performance gap and added middle-axis scheduling regressions without changing production kernels ([#1025](https://github.com/xadupre/onnx-light-cpu/pull/1025)).
- Extended coverage runs across processor dispatch levels and included standalone computation-library sources ([#1035](https://github.com/xadupre/onnx-light-cpu/pull/1035)).
- Scheduled weekly documentation builds with failure issues, archived completed 2026 plans, and fixed heading underlines that broke documentation builds ([#1016](https://github.com/xadupre/onnx-light-cpu/pull/1016), [#1011](https://github.com/xadupre/onnx-light-cpu/pull/1011), [#1040](https://github.com/xadupre/onnx-light-cpu/pull/1040)).

## [0.1.20] – 2026-10-05

### Improvements

- Added an SSSE3 fallback for INT8 and INT16 `Abs` on x86 processors without AVX2 ([#853](https://github.com/xadupre/onnx-light-cpu/pull/853)).
- Added packed `[Q | K | V]` inputs to optimized and scalar-reference `com.microsoft::GroupQueryAttention` kernels for FLOAT, FLOAT16, and BFLOAT16, including rotary embeddings and KV caches ([#862](https://github.com/xadupre/onnx-light-cpu/pull/862)).
- Prepared and compacted immutable `TreeEnsemble` plans during kernel construction, and replaced the private tuning registry with shared runtime tuning for FLOAT, DOUBLE, and FLOAT16 ([#866](https://github.com/xadupre/onnx-light-cpu/pull/866)).
- Moved immutable `MatMulNBits` INT4 preparation into runtime-owned storage so packed buffers participate in session residency accounting and eviction; dynamic inputs retain invocation-local plans without kernel synchronization ([#865](https://github.com/xadupre/onnx-light-cpu/pull/865)).

### Fixes

- Matched the effective native nanobind ABI used by onnx-light 0.1.30 in release wheels on Linux, Windows, and macOS ([#859](https://github.com/xadupre/onnx-light-cpu/pull/859)).
- Fixed Windows wheel builds by locating MSVC tools through `vswhere`, and macOS wheel repair by excluding separately installed onnx-light libraries ([#860](https://github.com/xadupre/onnx-light-cpu/pull/860)).
- Fixed the Windows imported core library configuration and macOS runtime library lookup during wheel repair ([#865](https://github.com/xadupre/onnx-light-cpu/pull/865)).
- Validated packed `GroupQueryAttention` widths and included unpacking, rotary, KV concatenation, and scalar score buffers in scratch-memory estimates ([#862](https://github.com/xadupre/onnx-light-cpu/pull/862)).
- Restored shared tuning and preparation hooks for session-local native kernel registration through the runtime lifecycle ([#866](https://github.com/xadupre/onnx-light-cpu/pull/866)).

## [0.1.19] – 2026-10-05

### Fixes

- Fixed release-wheel compatibility with onnx-light by building against its published wheel and matching its effective native nanobind ABI ([#854](https://github.com/xadupre/onnx-light-cpu/pull/854)).

## [0.1.18] – 2026-10-05

### New Features

- Added a native INT64 `ReduceSum` kernel with support for input and attribute axes, empty reductions, and exact integer arithmetic ([#846](https://github.com/xadupre/onnx-light-cpu/pull/846)).

### Improvements

- Added 256-bit AVX-VNNI dispatch for packed INT8 and INT4 GEMM on supported processors without requiring AVX-512 ([#839](https://github.com/xadupre/onnx-light-cpu/pull/839)).

### Documentation & CI

- Pinned release-wheel builds and smoke tests to the declared onnx-light release instead of building against its `main` branch ([#834](https://github.com/xadupre/onnx-light-cpu/pull/834)).
- Added CI coverage for stable and native Python ABI builds and session-local kernel registration ([#843](https://github.com/xadupre/onnx-light-cpu/pull/843)).
- Evaluated AVX-512CD conflict detection for ScatterND and retained the existing scalar path after the prototype regressed on measured workloads ([#840](https://github.com/xadupre/onnx-light-cpu/pull/840)).
- Evaluated AVX-512VL narrow-vector and masked-tail candidates and retained the existing dispatch after finding no consistent kernel-level benefit ([#842](https://github.com/xadupre/onnx-light-cpu/pull/842)).

## [0.1.17] – 2026-10-02

### Fixes

- Included the compiled `_cpuregister` extension in release wheels so native kernel registration is available after installation.
- Added a pre-upload wheel smoke test that registers CPU kernels and verifies native `Abs` dispatch on Linux, Windows, and macOS.

## [0.1.16] – 2026-10-01

### New Features

- Added SIMD-accelerated ONNX CPU kernels with runtime dispatch for x86 and ARM.
- Added optimized `com.microsoft` kernels for `BiasGelu`, `CDist`, and `GroupQueryAttention`.
- Added an AVX2 accuracy-level-4 `com.microsoft::MatMulNBits` kernel using prepacked INT4 weights and quantized activations.
- Added `com.microsoft::SkipSimplifiedLayerNormalization` inference support for matching FLOAT/FLOAT16/BFLOAT16 inputs, optional bias, saved statistics, and residual-sum output, symbolic shape inference, native schema lookup, and zero CPU scratch memory.
- Added global and session-local kernel registration APIs with public kernel and SIMD inspection.
- Added reusable C++ and Python backend correctness and benchmark runners.
- Added processor-performance profiling and machine-readable reports.

### Improvements

- Improved unary and binary elementwise execution with vectorized tails, specialized broadcasting, and calibrated parallel thresholds.
- Improved GEMM and MatMul blocking, packing, scheduling, fused bias, and half-precision and integer execution, including fused FLOAT16 bias conversion.
- Improved Attention for decode, prefill, realistic FP16, BF16, and FP32 model shapes, AVX2 boolean-mask softmax, and non-aligned short queries.
- Added AVX2/F16C FLOAT16 Cast and Tanh paths.
- Shared SIMD normalization primitives and used the fused FLOAT16 affine path for BatchNormalization inference.
- Reduced `BiasGelu` and `CDist` latency and added focused ONNX Runtime parity benchmarks.
- Optimized TreeEnsemble execution.

### Fixes

- Fixed build and runtime consistency when linking against an onnx-light source checkout.
- Fixed release installation and cross-package runtime library lookup.
- Stabilized backend benchmark reporting and integer division validation.

### Documentation & CI

- Added generated operator and API catalogues, design documentation, development roadmaps, and benchmark galleries.
- Expanded cross-platform, sanitizer, coverage, formatting, and typing checks.
- Added tag-triggered wheel and standalone C++ release workflows that publish artifacts to the matching GitHub release.
