Gemm Kernel Design
==================

This page documents the internal design of the ``Gemm`` (general matrix
multiplication) CPU kernel implemented in
``ml_cpu_compute/src/math/gemm.cc`` and
``ml_cpu_compute/src/math/gemm/avx512/gemm_avx512.cc``: how it picks a
micro-kernel at runtime, and which further optimizations were considered but
not (yet) implemented, with their expected gain and risk. Delivery order,
performance gates, and remaining work are tracked in the
:doc:`Gemm, MatMul, and Attention roadmap
<../../next_steps/2026/2026_08_gemm_matmul>`.

Runtime operand contract
------------------------

Before opset 29, ``Gemm`` requires two-dimensional ``A`` and ``B``.
For onnx-light's opset-29 rank-N contract, ``A`` may have rank one or
higher, while ``B`` remains a matrix. ``transA`` swaps only the final two
axes of ``A`` and is a no-op for a vector. The output retains the effective
leading dimensions of ``A`` and replaces its final contraction dimension
with the output width of ``op(B)``.

The adapter applies the existing GEMM plan to each final-axis matrix,
sharing ``B`` without materializing transposed inputs or expanded bias.
``C`` broadcasts right-aligned against the full output shape; its shape,
dtype, and buffer are validated even when ``beta`` is zero. Empty output
dimensions produce empty tensors, whereas an empty contraction evaluates
``alpha * 0`` plus the optional scaled bias.

Kernel selection decision tree
-------------------------------

The kernel is selected **once per (element type, process)** by
``SelectGemmImplementation<T>()`` and reused for every ``Gemm`` call; the decision
combines a compile-time capability (was the code built with a given
instruction set enabled?) with a runtime capability (does the executing CPU
actually support it, via ``DetectSimdLevel()``, which is a one-time CPUID
probe)::

    SelectGemmImplementation<T>()
    │
    ├─ Is this a non-x86 build (ML_CPU_COMPUTE_X86 == 0)?
    │  └─ yes → ARM (or portable) path:
    │           ├─ NEON compiled in (ML_CPU_COMPUTE_HAVE_NEON) and, once probed
    │           │  by DetectArmGemmProfile():
    │           │  ├─ profile == kSve  (ML_CPU_COMPUTE_HAVE_SVE, scalable
    │           │  │                    vectors) → GemmImplementation::kSve
    │           │  └─ profile == kNeon (128-bit Advanced SIMD)
    │           │                       → GemmImplementation::kNeon
    │           └─ otherwise → GemmImplementation::kScalar
    │                          (portable C++ fallback; also the tail handler on x86)
    │
    └─ x86 build: read the *runtime* SIMD level once (DetectSimdLevel(), cached)
       │
       ├─ Was gemm_kernel_avx512.cc compiled in?
       │  (ML_CPU_COMPUTE_HAVE_AVX512 defined, i.e. the compiler accepted
       │  -mavx512f -- see the CheckCXXCompilerFlag probe in CMakeLists.txt)
       │  │
       │  ├─ yes AND runtime level >= SimdLevel::kAVX512
       │  │  └─ GemmImplementation::kAVX512
       │  │     (512-bit vectors, NR=2: 32 float / 16 double lanes per step,
       │  │      gemm_kernel_avx512.cc, its own translation unit so only this
       │  │      file needs -mavx512f)
       │  │
       │  └─ no, or runtime level < kAVX512 → fall through
       │
       ├─ Was gemm_kernel_avx2_fma.cc compiled in
       │  (ML_CPU_COMPUTE_HAVE_AVX2_FMA) AND runtime level >= SimdLevel::kAVX2
       │  AND CpuSupportsFma()?
       │  └─ yes → GemmImplementation::kAVX2FMA
       │           (fused multiply-add AVX2 kernel: 256-bit vectors with a
       │            single rounding per multiply-add, faster and more accurate
       │            than the plain-AVX path below)
       │
       ├─ runtime level >= SimdLevel::kAVX
       │  └─ GemmImplementation::kAVX
       │     (256-bit vectors without FMA, NR=2: 16 float / 8 double lanes per
       │      step; compiled in a dedicated -mavx / /arch:AVX translation unit
       │      when the compiler supports AVX)
       │
       ├─ runtime level >= SimdLevel::kSSE2
       │  └─ GemmImplementation::kSSE2
       │     (128-bit vectors, NR=2: 8 float / 4 double lanes per step;
       │      the safe baseline for any x86-64 CPU, which guarantees SSE2)
       │
       └─ otherwise → GemmImplementation::kScalar

The same decision tree as an interactive SVG (hover a box for the rationale
behind each branch):

.. raw:: html
   :file: ../_static/gemm/kernel_tree.svg

The green leaves are the ``GemmImplementation`` values, annotated with their SIMD
width and rough relative gain; ``Scalar`` is the portable C++ kernel that
multiplies one element at a time (no SIMD), used both as the correctness
fallback and as the sub-vector tail of every vector kernel. This tree only
picks the *micro-kernel*: every kind then runs through the same
cache-blocking and A/B packing (below), and the *algorithm* (Direct,
skinny-M, skinny-N, Split-K, or the general five-loop path) is selected
separately from the shape -- see :ref:`the strategy-zones figure
<gemm-strategy-zones>` further down.

Two independent axes are worth calling out:

* **Compile-time gate** (``ML_CPU_COMPUTE_HAVE_AVX512``): decided once, at
  build time, by whether the toolchain accepts ``-mavx512f`` /
  ``/arch:AVX512``. If it does not (e.g. an older compiler, or a
  cross-compilation target), ``gemm_kernel_avx512.cc`` is excluded from the
  source list entirely (see ``CMakeLists.txt``) and the macro is never
  defined, so the whole ``kAVX512`` branch above compiles out.
* **Runtime gate** (``DetectSimdLevel()``): decided once per process, by
  CPUID, regardless of what the compiler supports. This is what makes a
  single binary built on an AVX-512-capable machine still run correctly (via
  automatic fallback to AVX2/SSE2/scalar) on a CPU that lacks it.

For deployment and cross-machine benchmark comparisons,
``ONNX_LIGHT_CPU_MAX_SIMD_LEVEL=AVX2`` applies a build-time ceiling to both
axes. It preserves the x86-64 SSE2 compiler baseline, excludes AVX-512 and
AMX translation units, and caps ``DetectSimdLevel()`` at AVX2, even when CPUID
reports a newer ISA. This keeps the selected micro-kernel, register dimensions,
blocking, and participant limits consistent with a native AVX2 host; it never
raises the detected level above the hardware capability.

For general BFLOAT16 GEMM with non-transposed ``B``, native x86 dispatch
prioritizes AMX-BF16, then AVX-512BF16, then AVX2/FMA. AMX tile-state permission
is requested before its availability is cached. The direct algorithm retains
its AVX2/FMA path; transposed ``B``, skinny algorithms, and Split-K retain their
existing fallbacks. All candidates remain gated by compilation and CPU/OS support.

Independently of the branch selected above, every micro-kernel call also goes
through two cache-blocking / packing steps in ``GemmImpl`` before the
micro-kernel is invoked (see the file-level comment in ``gemm_kernel.cc`` for
the full rationale):

1. ``K`` is split into ``kGemmTileK``-sized chunks, and ``A`` and ``B`` are
   each packed into small contiguous buffers per (task, k-chunk) --
   ``PackAPanel`` and ``PackBPanel`` -- so the hot inner loop only ever
   touches L1/L2-resident, unit-stride memory regardless of ``trans_a`` /
   ``trans_b`` or the caller's strides.
2. The general path schedules the Cartesian product of row and column panels.
   Column panels are grouped into bounded waves, so every active B panel is
   packed once and shared without allocating an unbounded ``K x N`` workspace.

Task scheduler decomposition
----------------------------

The five-loop scheduler maps panels of ``A`` and ``B`` to disjoint rectangular
zones of ``Y``:

.. code-block:: text

                 B (K x N)
            +--------+--------+--------+
            | B0     | B1     | B2     |  NC-wide column panels
            +--------+--------+--------+

    A (M x K)                 Y (M x N)
    +--------+            +------+------+------+
    | A0     |----------->| T00  | T01  | T02  |
    +--------+            +------+------+------+
    | A1     |----------->| T10  | T11  | T12  |
    +--------+            +------+------+------+
    | A2     |----------->| T20  | T21  | T22  |
    +--------+            +------+------+------+
      MC-high                 independent output zones
      row panels

Each ``NC``-wide B panel is divided into cache-sized column micro-panels.
``T(i,j)`` computes ``Ai`` against one such micro-panel and writes only its
output zone. Consequently, tasks in the grid need no output locks. With six
threads and three row panels, two column micro-panels form a full wave:

.. code-block:: text

   wave 1: B0, B1 -> T00 T10 T20 T01 T11 T21
   wave 2: B2     -> T02 T12 T22

For every K chunk, ``B0`` and ``B1`` are each packed once before the first
wave. Their packed buffers remain read-only while the six tasks reuse them.
Each task packs the required A row panel and accumulates into its own zone of
``Y``. Shape-aware constraints reduce cache-derived ``MC`` only
when the original values would expose fewer useful tasks than the work can
amortize. The prepared plan budgets one participant per 8 million FMAs,
bounded by the configured and available threads, so a large machine does not
fragment small and medium matrices into cache-inefficient panels merely to
occupy every worker.

For wide projections with at most two row panels and at least sixteen column
micro-panels, each compute task packs its own B micro-panel immediately before
consuming it. This fuses packing and computation into one executor region,
trading at most one duplicate B pack for the second row panel against an
otherwise global packing barrier. Wide projections with ``M <= 256``,
``N >= 2048``, and ``512 <= K <= 1024`` also use one complete K block; the
packed A and B micro-panels remain L2-sized while the second K barrier
disappears. These shapes budget one participant per 6 million FMAs instead of
the general 8-million-FMA target, exposing enough row-panel work to use up to
48 participants without fragmenting the panels as aggressively as a smaller
global budget.

The scheduler chooses the outermost useful dimension in this order:

1. independent small batch items;
2. the M x N panel grid of one GEMM;
3. split-K when neither batch nor M/N provides enough tasks.

Split-K divides the reduction dimension into independent packed SIMD products
and combines their partial outputs:

.. code-block:: text

   K = [K0 | K1 | K2]
         |    |    |
         v    v    v
        P0   P1   P2  ->  Y = alpha * (P0 + P1 + P2) + beta * C

When a product is already running inside a parallel batch region, nested
split-K is disabled: the product executes its M x N grid directly, avoiding
serial split-K partitions, temporary partial buffers, and a redundant
reduction. Very deep reductions (``K >= 8192``) may use split-K for outputs up
to 1,024 elements when the M x N grid exposes too little parallelism. The plan
budgets one partition per 2 million FMAs and bounds the count by both the
available participants and the number of ``KC`` slices. This replaces repeated
barriers between ``KC`` slices with one parallel region and one final
reduction.

Thread runtime and affinity
---------------------------

``onnx-light-cpu`` does not own worker threads. Registered GEMM kernels receive
the session ``CpuExecutor`` from ``onnx-light``; that executor owns processor
discovery, affinity, spin/park behavior, nesting, and diagnostics. Standalone
GEMM calls execute on the calling thread, allowing embedding applications to
partition work with their existing scheduler without hidden workers.

Prepared execution interfaces
-----------------------------

``ml_cpu_compute/include/ml_cpu_compute/math/gemm/gemm_plan.h`` defines reusable typed plans for
``float32`` and ``float64``. ``GemmPlan`` records dimensions, transpose and
scaling attributes, current cache/register blocking, useful parallelism, and
the typed kernel entry point. It can also own a constant B matrix so its
lifetime is independent of the caller. ``MatMulPlan`` implements ONNX rank-1
promotion, batched matrix multiplication, multidirectional batch broadcasting,
transpose-aware matrix dimensions, empty dimensions, and plan-owned constant B
tensors. ``StridedBatchedGemm`` and ``GroupedGemm`` expose uniform and
heterogeneous batches respectively. Small independent products can be
scheduled across the current session ``CpuExecutor``; products with useful
internal M/N parallelism keep the batch loop serial. Plans derive ``MC``,
``NC``, and ``KC`` from deterministic CPUID cache descriptors on x86, align
them to
register tiles, then reduce ``MC``/``NC`` when necessary to expose enough work
for the available threads. The selected values and ``useful_threads`` estimate
drive execution rather than being descriptive metadata.

For ONNX MatMul on ``INT32``, ``INT64``, ``UINT32``, and ``UINT64``,
``IntegerMatMulExecutionPlan`` reuses the same shape and broadcasting rules. It
schedules independent output rows and computes directly at the input bit
width (modulo 2\ :sup:`32` or 2\ :sup:`64`), without floating-point conversion
or prepared weights.

A shape is *skinny* when one output dimension is smaller than the SIMD tile,
so the ordinary 2D micro-kernel would leave most of its vector lanes idle:
**skinny-M** means few rows (``m <= register_rows``, e.g. an ``M == 1`` matvec)
and **skinny-N** means few columns (``n <= vector_lanes``, e.g. a single output
column). In those cases the kernel vectorizes the large dimension (or the
``K`` reduction) instead of the tiny one.

The plan selects the general five-loop engine or a direct, skinny-M, skinny-N,
or split-K path once from the prepared shape. It may own constant B in its
original representation or, for eligible FP32 LM-head projections, as K-by-16
panels instead. The skinny-N path reduces each output element through several
partial accumulators over a unit-stride ``K`` body with an exact scalar tail,
so single-column and small-N shapes vectorize the reduction instead of walking
it with a serial dependency chain. A single output column (``N == 1``) is kept
on this path rather than split-K, whose partition and partial-reduction
overhead would dominate the tiny output. The skinny-M path is the dual GEMV
kernel for the few-row shapes (``M == 1`` matvec or a short batch): it streams
each ``B`` row once per ``k``, reuses it across the output rows with a
broadcast axpy over the output columns, and keeps one column panel's
accumulators in a small ``M x nb`` buffer. The axpy is unit-stride for
non-transposed ``B``, so it vectorizes over ``N`` -- the useful dimension when
``M`` is tiny -- while work is parallelized over cache-sized groups of column
micro-panels. Its lower per-participant work budget reflects the memory-streaming
kernel. An oversized runtime pool falls back to serial execution when at most
four useful panel groups would otherwise wake dozens of idle workers.

Prepared FP32 LM-head panel pairs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For AVX-512 with a 12-row register tile, ``GemmWidePreparedB`` consumes two
existing K-by-16 panels together. Each A broadcast feeds two FMAs in the
named-accumulator MR12 kernel, without converting the weights to K-by-32 panels.
The 24 accumulators stay in registers; the core is deliberately out of line
because GCC otherwise spills accumulators when inlining it into the row loop.
Each worker pairs panels only within its existing executor range. An unpaired
panel and row remainders retain the existing microtiles. AVX2 and other fallbacks,
preparation eligibility, scheduling policy, and weight ownership are unchanged.
There is no new weight copy or execution scratch.

The following isolated measurements were collected on an Intel Xeon Platinum
8370C (two physical cores, four logical CPUs), GCC 13.3 Release, AVX-512/FMA,
with CPU affinity 0-3. Baseline is the original one-panel prepared loop;
both binaries use identical benchmark instrumentation, seed, inputs, and
persistent ``ThreadExecutor`` through ``ExecutionExecutorScope``. Three ABBA
rounds alternate baseline/candidate process order. Values are medians of six
process medians per variant: three warmups followed by five timed executions
(12 for decode). K is 512 throughout. Times are seconds:

.. code-block:: text

    M     N      threads  baseline    paired
    128   32000  1        0.0588650   0.0389212
    128   32016  1        0.0588820   0.0391348
    128   32000  4        0.0259412   0.0165250
    128   32016  4        0.0259633   0.0165860
    1     32000  1        0.0045830   0.0045716
    1     32016  1        0.0102866   0.0104675
    1     32000  4        0.0025266   0.0025284
    1     32016  4        0.0045501   0.0044507
    12    32000  1        0.0412423   0.0403506
    12    32016  1        0.0410270   0.0399215
    12    32000  4        0.0195098   0.0202746
    12    32016  4        0.0195002   0.0202623

Prepared latency falls by 33.5-36.3%. Decode differs by at most 2.2%;
four-thread small-M is 3.9% slower and remains a regression to monitor.
The dynamic-B M=128 control is within 0.2%. Decode and small-M do not use
prepared panels. Cold plan construction, timed separately by the driver's
``preparation_seconds`` field, is 0.0436-0.0458 seconds for the baseline and
0.0441-0.0467 seconds for the candidate at these vocabulary widths.
This includes allocating and packing the plan's weights, not full session setup.

Reproduce each configuration with ``gemm_throughput 1 lm_head fp32`` and
``gemm_throughput 4 lm_head fp32``, applying the same affinity and alternating
binary order. The driver reports effective ISA, executor block count,
``prepared_b``, and persistent weight bytes. Assembly inspection confirms two
B loads and twelve broadcasts feeding 24 register FMAs per K step, without
accumulator spills in the paired reduction. Hardware counters were unavailable
(``perf_event_paranoid=4``). An AVX2-ceiling build also passed the focused GEMM
tests; no AVX2 speedup is claimed.

These are isolated kernel results, not an ORT comparison or a completed TinyLLM
end-to-end acceptance run. The exported full TinyLLM model and its runtime
dependencies were unavailable in this checkout, so unchanged full-model logits
and full-prefill latency still require validation with that external artifact.

``detail::SelectGemmAlgorithm()`` (``gemm_plan.cc``) picks one of these five
strategies from ``m``, ``n``, ``k``, ``trans_a``/``trans_b``, and the
target's ``vector_lanes``/``register_rows``. Split-K is checked first (it only
applies to a narrow, tiny-output/long-``K`` corner); the direct path follows
for small ``k`` with natural (non-transposed) layouts; everything else is
decided by comparing ``m`` to ``register_rows`` and ``n`` to ``vector_lanes``.
The interactive SVG below maps these thresholds onto the ``M`` x ``N`` output
plane, with the ``K``/transpose-gated Direct and Split-K overlays called out
separately (hover a zone for the exact condition):

.. _gemm-strategy-zones:

.. raw:: html
   :file: ../_static/gemm/strategy_zones.svg

Platform support
----------------

x86_64
~~~~~~

Every vectorized micro-kernel (AVX-512/AVX/SSE2) is x86-specific: it is
written directly against ``<immintrin.h>`` intrinsics and gated behind
``#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||
defined(_M_IX86)`` (``ML_CPU_COMPUTE_X86``). ``DetectSimdLevel()``
(``ml_cpu_compute/src/simd_level.cc``) is likewise x86-only: it uses CPUID
and XGETBV. On any x86_64 platform (Intel or AMD, Linux, Windows, or macOS)
this gate evaluates true and the kernel gets full SIMD acceleration.

.. list-table::
   :header-rows: 1
   :widths: 22 15 63

   * - Platform
     - Status
     - Notes
   * - Linux x86_64 (Intel)
     - Full support
     - SSE2 is the minimum runtime ISA. AVX2 is compiled in dedicated
       translation units, and AVX-512 is compiled in
       when the toolchain accepts ``-mavx512f`` and used automatically when
       ``DetectSimdLevel()`` reports it on the running CPU.
   * - Linux / Windows x86_64 (AMD)
     - Full support, no changes needed
     - AMD is x86_64 like Intel: the same CPUID-based ``DetectSimdLevel()``
       and the same AVX/AVX2/AVX-512 micro-kernels apply unchanged. AVX2+FMA3
       has been available since Zen 1 (2017), so the ``kAVX`` path is active
       on any reasonably recent AMD CPU. AVX-512 is only available starting
       with Zen 4 (2022, Ryzen 7000 / EPYC Genoa); on Zen 1-3
       ``DetectSimdLevel()`` reports at most ``kAVX2``/``kAVX``, so the kernel
       automatically falls back to the AVX2 micro-kernel there -- no crash,
       just no AVX-512 codegen.
   * - Windows x86_64 (Intel/AMD)
     - Full support
     - Same code paths as Linux x86_64; the MSVC-specific flag spellings
       (``/arch:AVX2``, ``/arch:AVX512``) and intrinsics (``__cpuidex``,
       ``_xgetbv``) are already handled in ``CMakeLists.txt`` /
       ``simd_level.cc``.
   * - macOS, Intel (x86_64)
     - Full support
     - Same code paths as Linux/Windows x86_64. AVX-512 hardware support is
       rare on Intel Macs (Apple never shipped an AVX-512-capable Mac), so in
       practice most Intel Macs run the ``kAVX``/``kAVX2`` path.

ARM64 / Apple Silicon
~~~~~~~~~~~~~~~~~~~~~

ARM64 has dedicated FP32 and FP64 micro-kernels. The fixed-width NEON kernel
uses six output rows by two 128-bit vectors (``float32x4_t`` or
``float64x2_t``), reuses each loaded B vector across the six rows, and uses the
portable scalar kernel only for its final sub-vector tail. The SVE kernel uses
four rows by two scalable vectors and predicated loads/stores for every tail,
so its lane count follows ``svcntw()``/``svcntd()`` rather than a build-time
width.

``DetectArmSimdLevel()`` reads Linux ``AT_HWCAP``/``AT_HWCAP2`` for Advanced
SIMD, SVE, and SVE2. On other AArch64 systems, including Apple Silicon, NEON is
part of the architecture baseline. SVE and SVE2 share the same floating-point
kernel because SVE2 does not replace the SVE FP FMA instructions used here.
The SVE translation unit is compiled separately with ``-march=armv8-a+sve``;
the baseline library never executes it unless runtime detection succeeds.

SVE vector length is part of the runtime profile. Widths of 256 bits and above
select the predicated SVE kernel. A 128-bit SVE implementation retains the
six-row NEON kernel, which has the same lane width and more B reuse. If a
toolchain cannot compile SVE, the same binary keeps its NEON fallback.

.. list-table::
   :header-rows: 1
   :widths: 22 15 63

   * - Platform
     - Status
     - Notes
   * - macOS, Apple Silicon (M1/M2/M3/M4, ARM64/AArch64)
     - NEON FP32/FP64
     - Uses the architecture-baseline NEON kernel; current Apple processors do
       not expose SVE.
   * - Linux ARM64/AArch64 (including Grace and Neoverse)
     - NEON plus runtime SVE/SVE2 dispatch
     - Linux HWCAP gates SVE instructions. Runtime vector lengths below 256
       bits and builds without SVE support fall back to NEON.
   * - Other architectures
     - Portable scalar fallback
     - ``GemmMicroTile_ScalarImpl`` remains available when neither an x86 nor
       ARM64 vector profile is usable.

Implemented optimizations (for reference)
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Optimization
     - Status
   * - K-blocking (``kGemmTileK``)
     - Implemented -- bounds the packed ``B`` panel to an L2-resident size.
   * - Hierarchical L1/L2/L3 cache blocking
     - Implemented -- deterministic x86 CPUID cache descriptors select aligned
       ``MC``, ``NC``, and ``KC`` values stored in each plan; conservative
       defaults cover unavailable cache discovery.
   * - M/N task parallelism
     - Implemented -- the general five-loop path schedules the row-panel x
       cache-sized column-micro-panel grid in bounded waves. Each B panel is
       packed once per K chunk, while task-aware MC constraints expose enough
       row and column work without an unbounded packed workspace.
   * - Batch scheduling
     - Implemented -- ``MatMulPlan``, ``StridedBatchedGemm``, and
       ``GroupedGemm`` parallelize collections of small products after
       validating every input. A product with useful internal parallelism runs
       its batches serially.
   * - Split-K
     - Implemented -- used for long-K products whose M/N grid is insufficient.
       Partitions use the same packed SIMD micro-kernels as the general path,
       then a parallel tolerance-preserving reduction. Active batch regions
       take priority over nested split-K.
   * - A-panel packing (``PackARowBlock``)
     - Implemented -- resolves ``trans_a`` once per (row block, k-chunk).
   * - B-panel packing (``PackBPanel``)
     - Implemented -- each bounded-wave panel is packed once per K chunk and
       reused across every A row panel.
   * - NR=2 wide micro-kernel tiles
     - Implemented -- AVX2/SSE2/AVX-512, NEON, and SVE, all FP32/FP64
       element types.
   * - ARM64 NEON micro-kernels
     - Implemented -- FP32/FP64 MR=1 through 6 variants use two 128-bit
       vectors, FMA, scalar sub-vector tails, and the shared packed panels.
   * - ARM64 SVE/SVE2 micro-kernels
     - Implemented -- FP32/FP64 MR=1 through 4 variants use two scalable
       vectors and predicated tails. Linux HWCAP and runtime vector length
       select SVE at 256 bits or wider, with a NEON fallback otherwise.
   * - AVX-512 micro-kernel
     - Implemented -- separate TU, compile+runtime gated (see tree above).
   * - Software prefetch (``B`` rows, T0 hint)
     - Implemented -- AVX2/AVX-512 NR=2 loops, ``kGemmPrefetchDistanceK = 4``.
   * - Dedicated AVX2+FMA micro-kernels
     - Implemented -- FP32/FP64 kernels are compiled with ``-mavx2 -mfma`` in
       a separate translation unit and selected only when CPUID reports FMA.
   * - AVX-512 K-loop unrolling
     - Implemented -- FP32/FP64 NR=1 and NR=2 loops reduce four K rows per
       iteration, with a remainder loop and no additional accumulators.
   * - AVX2+FMA K-loop unrolling
     - Implemented -- FP32/FP64 NR=1 and NR=2 loops reduce four K rows per
       iteration, with a remainder loop and no additional accumulators.
   * - AVX2+FMA MR variants
     - Implemented -- compile-time FP32/FP64 MR=1 through 6 variants cover
       both NR=1 and NR=2, selected from the actual row-block size.
   * - AVX-512 MR variants
     - Implemented -- compile-time FP32/FP64 MR=1 through 8 variants cover
       both NR=1 and NR=2.
   * - ISA-specific register blocking
     - Implemented -- candidate AVX2 MR=4/5/6 and AVX-512 MR=6/7/8 kernels
       are compiled. CPUID family/model dispatch uses the measured MR=5
       profile on modern Intel Core AVX2 processors, the measured MR=6 profile
       on AMD Zen AVX2 processors (whose two FMA pipelines need the wider
       six-row tile), and the conservative MR=4 AVX2 / MR=6 AVX-512 profiles
       elsewhere. The selected value drives algorithm selection, MC alignment,
       row packing, and execution.
   * - Aligned packed panels
     - Implemented -- A and B workspaces are uninitialized 64-byte-aligned
       buffers because packing overwrites every consumed element. B row strides
       are padded to the active vector width, keeping AVX2 and AVX-512 loads on
       aligned addresses. The kernels use branch-free unaligned-load
       instructions, which have the same throughput on these aligned
       addresses and also keep direct kernels safe.
   * - Measured software prefetch
     - Implemented -- disabling the four-row lookahead increased local
       single-thread square-matrix medians by 1.5x to 2.1x, so the measured
       four-row T0 lookahead is retained.
   * - Generated instruction ordering
     - Implemented -- generated AVX2 assembly was inspected for every candidate.
       Removing the explicit four-row K unroll to reduce compiler-generated
       stack traffic made the measured kernels 2x to 3x slower, so the unrolled
       intrinsic ordering is retained rather than replaced by unproven
       handwritten assembly.
   * - Unit-scale and no-bias epilogues
     - Implemented -- scalar, SSE2, AVX, AVX2+FMA, and AVX-512 kernels skip
       redundant ``alpha``/``beta`` multiplies when the scale is one; zero
       ``beta`` and absent bias avoid reading ``C``.
   * - Typed broadcast and fused epilogues
     - Implemented -- scalar, row, column, and matrix bias layouts are consumed
       without an expanded M x N temporary. The typed epilogue can combine
       bias, broadcast residual, ReLU, and FP16/BF16 narrowing in one output
       pass; the matrix-bias-only case remains fused directly in the SIMD
       micro-kernel.

Remaining optimizations (not implemented)
--------------------------------------------

Assuming a machine **dedicated** to this workload (no contention from other
tenants), so the estimates below reflect achievable, not just theoretical,
gains.

.. list-table::
   :header-rows: 1
   :widths: 22 30 24 24

   * - Optimization
     - Description
     - Likely gain
     - Risk
   * - Explicit SSE2 k-loop unrolling
     - Manually unroll the inner ``k`` reduction in the NR=2 SSE2 kernels.
       AVX2+FMA and AVX-512 are already unrolled by four.
     - Small on CPUs without AVX/FMA; zero on the priority AVX2/AVX-512 fleet.
     - Additional complexity in a fallback path, with limited performance
       relevance and a remainder loop required for non-multiple K values.
   * - Compile-time ``GemmAccumMode`` specialization
     - Dispatch once per micro-kernel call to ``kInitZero``, ``kInitBias``, or
       ``kAccumulate`` template variants so ``if constexpr`` removes the
       mode tests from each output-vector finalization. The current tests are
       outside the K/FMA loop and the mode is stable for the whole call, so
       branch prediction makes this optional rather than a correctness or
       parity prerequisite.
     - Small for large K; potentially measurable for tiny and small-K direct
       kernels where output finalization is a larger fraction of total work.
     - Multiplies x86, NEON, and SVE kernel variants and code size. Keep only
       if a pinned small-K benchmark demonstrates a repeatable gain.
   * - Hand-written assembly micro-kernels
     - Replace selected intrinsic kernels only if a pinned parity benchmark
       demonstrates a persistent arithmetic-kernel gap after thread-runtime
       work. The current x86 tuning pass found no priority regression versus
       its ``main`` baseline that justified an assembly variant.
     - Potentially large, but only after isolating a compiler-code-generation
       bottleneck from packing and scheduling costs.
     - High engineering and maintenance cost, with a separate implementation
       required for each microarchitecture.
   * - Native SIMD float16 / bfloat16 Gemm
     - **Large effort**, the remaining half of the work started in this pass.
       ``Gemm`` now has a **scalar/correctness layer** for
       ``float16``/``bfloat16``: ``GemmKernel`` widens ``A``/``B``/the bias
       ``C`` to ``float32`` (via ``onnx-light``'s ``Float16BitsToFloat`` /
       ``Bfloat16BitsToFloat``), calls the existing SIMD-accelerated
       ``GemmFloat32`` for the reduction, and rounds ``Y`` back down (see
       ``onnx_light_cpu/kernels/math/gemm_kernel.cc``) -- mirroring the
       approach ``Abs``/``Exp``/``Log`` already use for these types (see
       ``ml_cpu_compute/src/math/exp_log.cc``). This is correct and
       reuses the full float32 SIMD path for the matmul itself, but the
       widen/round-trip is pure per-element overhead with no vectorization of
       its own. What remains is the **SIMD acceleration layer**: real half-precision vector
       micro-kernels (AVX2 ``F16C``/``VCVTPH2PS`` for convert-then-FMA-in-
       float32, or native ``AVX-512FP16``/``BF16`` instructions where present)
       integrated into the existing packing/blocking/dispatch machinery
       (``PackARowBlock``/``PackBPanel``, ``GemmImplementation`` dispatch,
       per-file compile flags analogous to the AVX-512 ``.cc`` split), which
       would also fold the widen/round-trip into the vectorized loop instead
       of a separate full-buffer pass.
     - Potentially large throughput gain (up to 2x the lanes per vector versus
       float32, more with native BF16/FP16 dot-product instructions, plus
       removing the separate widen/round-trip pass) for models that use half
       precision on hardware that supports it, but ``0`` for the existing
       float32/float64 workloads this repository's callers use today.
     - Mixed-precision accumulation correctness (accumulate in float32 to
       avoid catastrophic cancellation, only round to half precision on
       output -- gets the summation-order subtleties already seen with
       float32 K-chunking, amplified by lower mantissa precision); detecting
       ``F16C``/``AVX-512FP16``/``AVX-512BF16`` support at both compile time
       and runtime (more branches in ``SelectGemmImplementation``); a
       significantly larger test matrix (2 more element types x every
       existing Gemm test: transpose variants, bias/alpha/beta, K-chunking,
       multi-panel, etc.); out of scope unless a caller actually needs
       SIMD-accelerated half precision beyond the widen/round-trip path
       already shipped.

The next x86 tuning step is to extend measured profiles beyond the currently
available modern Intel Core AVX2 measurements as benchmark hosts become
available, before adding additional family/model
dispatch.

.. _gemm-prepared-constant-b:

Prepared constant-B panels for MatMul and Gemm
----------------------------------------------

When ``B`` is an immutable initializer, ``MatMulKernel`` and ``GemmKernel``
declare one session preparation that stores its packed panels in the runtime
value store. Both operators share the ``GemmPreparedB:panels-v2``
representation: the slot key contains the initializer name, data type, shape,
``transB`` orientation, and a content digest, so a MatMul and a Gemm reading the
same weight with the same orientation reuse one copy.

The layout stores ``ceil(N / W)`` panels of ``K`` rows by ``W`` contiguous
columns (16 FP32, 8 FP64, or 64 compact FP16). Columns past ``N`` are zero;
``transB`` weights are transposed while packing. FP16 weights with
``N >= 64`` and ``K >= 64`` keep compact binary16 panels on AVX2/FMA+F16C
hosts, at any depth, so single-token decode streams half the bytes of widened
panels. Other FP16 and BF16 weights use widened FP32 panels. Unsupported ranks,
empty matrices, and other data types keep the original path.

``GemmPreparedB`` reads row-major ``A`` directly when ``K <= 256``. Longer
reductions are split into 256-deep chunks: ``A`` is first repacked into
per-tile chunk panels in a workspace the adapter allocates from the runtime
execution allocator before dispatch, and later chunks accumulate into ``Y``.
FP16/BF16 ``A`` is widened into the same workspace and the FP32 product is
narrowed with the existing epilogue. Work items are balanced row blocks by panel
groups of up to 256 output columns, so each row tile stores contiguous output
rows; the scheduler cost includes the streamed weight bytes so memory-bound
small-M products still use every worker. Workers claim items, and single-row
panel ranges, from a shared counter instead of receiving equal static ranges,
so a participant on a slower core does not delay the whole product. With
compact FP16 panels and more than one row tile, each 16-column stripe of a
256-deep chunk is widened once into a stack buffer and reused from L1 by every
row tile of the item. Row and matrix biases are fused into the
first chunk; scalar and column biases, which not every ISA tile fuses, are applied
by ``ApplyGemmEpilogue``. Gemm folds contiguous ``A`` batches into one product when
there is no bias or every batch shares the same scalar or row bias; MatMul folds
batches whenever ``B`` is rank two. Transposed ``A`` uses the unprepared path.

Interleaved A/B measurements on a 4-thread AVX2 run (WSL host, noisy; prepared
initializer vs. the same weight fed as an input) motivated the dispatch rule.
Prepared panels were 1.1-6.4x faster for ``2 <= M <= 64`` (for example
``M=4, K=768, N=3072``: 0.36 ms vs. 2.30 ms), 2.8-3.7x faster for transposed
Gemm weights, and 1.3-1.9x faster for FP64. Outside the wide AVX2 MatMul path
below, non-transposed FP32 products with ``M >= 128`` and ``N >= 1024`` retain
the cache-blocked path.

On AVX2/FMA with F16C, non-transposed FP32 weights with ``N >= 64`` and
``64 <= K <= 256`` are stored in packed FP16 panels only if every value is
finite and round-trips bit for bit through FP16. The decoder loads one
64-column panel at a time and widens in registers; A, dot products, bias, and
outputs remain FP32. Small projections stay on the calling thread. This
halves the packed storage for aligned projections such as the ``192 x 32000``
logits projection of ``arnir0/tiny-llm``. Wider single-row products with
inexact FP16 weights still use the four-panel FP32 AVX2 path.

On AVX2/FMA, eligible constant-B MatMul projections use a 3-by-32 register
tile over pairs of prepared 16-column FP32 panels. Reductions with
``K >= 64`` cover wide outputs (``M >= 64``, ``N >= 512``) and attention
projections (``M >= 128``, ``N >= 96``, ``K >= 128``); ``256 < K <= 1024``
also covers down-projections with ``M >= 64`` and ``128 <= N <= 512``.
Reductions deeper than 2048 are split into equal chunks so one panel pair
stays in L2; chunk products accumulate in FP32 and narrow outputs are rounded
once at the end. A is packed depth-major within each three-row tile, chunk
after chunk. FP16/BF16 Gemm without bias and with ``alpha == 1`` uses the same
product, which avoids its full FP32 product buffer. Executor ranges own disjoint output tiles; when there are
too few column groups to fill the executor, they also partition the rows.
Workers claim output tiles dynamically. Compact FP16 weights, and FP32
panel chunks, are staged into one reusable panel pair per participant.
FP16 and BF16 outputs are rounded directly from the FP32 accumulators,
without a full FP32 result buffer. FP16 output additionally requires F16C.
The kernel writes every row; single-token decode and ineligible shapes
retain their existing dispatch.

Prepared wide-projection scheduling investigation
-------------------------------------------------

The ``prepared_wide`` mode of ``tools_ol_cpu/gemm_throughput.cc`` measures the
runtime's ``GemmWidePreparedB`` entry point directly. This distinction matters:
``GemmPlan`` prepares wide weights only for M=128. The MatMul and Gemm adapters
now use the general ``GemmPreparedB`` panels described in
:ref:`gemm-prepared-constant-b`, so the adapter policy below is historical.
Consequently, a constant-B decode ``GemmPlan`` benchmark does **not** establish
prepared decode performance.

For each N, the driver packs one FP32 [512, N] weight and reuses that exact
buffer for M=1, 4, 12, 128, 384, and 768. M=384 also measures the generic
MatMul baseline as three batches of 128 rows. The packed policies flatten
these contiguous rows because B is rank two. N=32000 has an even number of
16-column panels; N=32016 leaves an odd final panel for AVX-512 panel pairing.
This is a panel-pair tail, not support for N indivisible by 16: such weights
remain ineligible for this representation.

The paired policies are:

* ``columns``: the unchanged production baseline, static contiguous column
  ranges with the existing M-dependent work estimate.
* ``rows``: static contiguous ranges of MR-aligned rows, with an equivalent
  FMA work estimate. Each participant reads the full packed weight.
* ``dynamic_rows``: one MR-row tile per task, initial useful tasks followed by
  atomic work distribution, bounded by the existing executor's participant
  budget. Inner products are serial through normal nesting suppression.
* ``generic``: the unprepared MatMul dispatch, for context only. This uses the
  original layout and is **not** a candidate for consumed-source execution.
  Only this diagnostic baseline needs the original weight in the driver.

The three packed policies use the same microkernel arithmetic. The driver
reports effective ISA, FMA, microarchitecture, MR, actual dispatched blocks,
and packed bytes.
Packing, input generation, and plan construction are outside measurement for
every policy; per-call dispatch and scratch remain inside. Three warmup rounds
check candidate outputs against generic dispatch, followed by 21 samples per
policy in rotating order. Medians below are seconds, not GFLOP/s.

Reproduce the measurement with a Release build (use the same build tree for
each ISA ceiling):

.. code-block:: bash

   root="$(git rev-parse --show-toplevel)"
   cmake -S "$root" -B "$root/build/temp" \
     -DONNX_LIGHT_CPU_BUILD_PYTHON=OFF \
     -DONNX_LIGHT_CPU_WITH_ONNX_LIGHT=OFF \
     -DONNX_LIGHT_CPU_BUILD_TESTS=ON \
     -DONNX_LIGHT_CPU_BUILD_BENCHMARKS=ON \
     -DONNX_LIGHT_CPU_MAX_SIMD_LEVEL=AVX2
   cmake --build "$root/build/temp" --parallel 48 \
     --target gemm_throughput test_gemm_kernel test_gemm_plan test_execution
   taskset -c 0-3 "$root/build/temp/gemm_throughput" 1 prepared_wide fp32
   taskset -c 0-3 "$root/build/temp/gemm_throughput" 4 prepared_wide fp32
   taskset -c 0-3 "$root/build/temp/gemm_throughput" 2 prepared_wide fp32

The measurement host was an AMD EPYC 7763 virtual machine with four logical
CPUs (two physical cores, SMT2), GCC 13.3, AVX2/FMA, MR=6, and affinity 0-3.
Four participants are the largest available native pool; two participants
are included as a lower participant budget. Workers share the affinity mask
and are not individually pinned, so this is not an isolated physical-core
versus SMT comparison.
AVX-512 execution and a larger native pool are unavailable on this host:
neither performance claim is made. On an AVX-512 host, repeat with
``ONNX_LIGHT_CPU_MAX_SIMD_LEVEL=AVX512`` and verify the reported dispatch.

Paired before/experimental-after medians
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The before baseline is commit ``e6c7576``. ``Columns`` is the unchanged
prepared schedule; ``Rows`` and ``Dynamic`` are the experimental after
policies, not retained production changes. ``Generic`` is a separate
original-layout comparison, not the before baseline for prepared decode.
``Blocks`` lists actual C/R/D/G dispatch counts in that order. The final
production scheduler is identical to before; no speedup is claimed for it.

.. csv-table:: FP32, K=512, median seconds (M=384 is three batches of 128)
   :header: "Threads", "M", "N", "Columns", "Rows", "Dynamic", "Generic", "Blocks"
   :widths: 5, 6, 8, 13, 13, 13, 13, 9

   1, 1, 32000, 0.003021731, 0.003021541, 0.003003798, 0.002436924, 1/1/1/1
   1, 4, 32000, 0.003740810, 0.003738545, 0.003734928, 0.010881533, 1/1/1/1
   1, 12, 32000, 0.006425684, 0.006353470, 0.008236534, 0.017491080, 1/1/1/1
   1, 128, 32000, 0.051552258, 0.051790992, 0.103798497, 0.059934465, 1/1/1/1
   1, 384, 32000, 0.142362848, 0.142062179, 0.256421826, 0.169030661, 1/1/1/1
   1, 768, 32000, 0.284770591, 0.284477038, 0.513405420, 0.291473453, 1/1/1/1
   1, 1, 32016, 0.003067053, 0.003002313, 0.002983558, 0.002452334, 1/1/1/1
   1, 4, 32016, 0.003715478, 0.003715809, 0.003729946, 0.009588986, 1/1/1/1
   1, 12, 32016, 0.006359412, 0.006223940, 0.007918725, 0.017401903, 1/1/1/1
   1, 128, 32016, 0.049324701, 0.049302109, 0.085651675, 0.057012371, 1/1/1/1
   1, 384, 32016, 0.141771651, 0.141505224, 0.250904609, 0.170127475, 1/1/1/1
   1, 768, 32016, 0.285109708, 0.285057205, 0.495066902, 0.291138927, 1/1/1/1
   4, 1, 32000, 0.001796883, 0.002913396, 0.002904811, 0.002073659, 4/1/1/4
   4, 4, 32000, 0.001944960, 0.003473021, 0.003483711, 0.006256435, 4/1/1/4
   4, 12, 32000, 0.002671616, 0.004448442, 0.004350458, 0.006112997, 4/2/2/4
   4, 128, 32000, 0.022446676, 0.025950507, 0.032049208, 0.024096858, 4/4/4/4
   4, 384, 32000, 0.066444441, 0.066435961, 0.089960620, 0.072399666, 4/4/4/4
   4, 768, 32000, 0.135308802, 0.132714633, 0.179720080, 0.145148586, 4/4/4/4
   4, 1, 32016, 0.001848696, 0.003046435, 0.002993456, 0.002053890, 4/1/1/4
   4, 4, 32016, 0.001870087, 0.003494123, 0.003513318, 0.006131453, 4/1/1/4
   4, 12, 32016, 0.002903528, 0.004497177, 0.004445691, 0.008330344, 4/2/2/4
   4, 128, 32016, 0.022918117, 0.026348115, 0.033383035, 0.025110368, 4/4/4/4
   4, 384, 32016, 0.066731089, 0.066783343, 0.091958982, 0.074381046, 4/4/4/4
   4, 768, 32016, 0.135336467, 0.132692144, 0.178604935, 0.145913971, 4/4/4/4
   2, 1, 32000, 0.001948384, 0.002977042, 0.002959450, 0.002238575, 2/1/1/2
   2, 4, 32000, 0.002159578, 0.003534392, 0.003527328, 0.006745090, 2/1/1/2
   2, 12, 32000, 0.003391695, 0.004241641, 0.004216353, 0.008483533, 2/2/2/2
   2, 128, 32000, 0.025152718, 0.026464421, 0.047074586, 0.028261008, 2/2/2/2
   2, 384, 32000, 0.073663069, 0.072878127, 0.141206406, 0.109089279, 2/2/2/2
   2, 768, 32000, 0.144862876, 0.144004846, 0.302062556, 0.161698989, 2/2/2/2
   2, 1, 32016, 0.002703340, 0.003915981, 0.003807699, 0.003262242, 2/1/1/2
   2, 4, 32016, 0.002841588, 0.004295549, 0.004219497, 0.007490365, 2/1/1/2
   2, 12, 32016, 0.004193137, 0.005140905, 0.005190517, 0.010020332, 2/2/2/2
   2, 128, 32016, 0.025290678, 0.026649153, 0.048838134, 0.028990892, 2/2/2/2
   2, 384, 32016, 0.074825643, 0.074392224, 0.147549118, 0.111406852, 2/2/2/2
   2, 768, 32016, 0.145238639, 0.144081429, 0.281993297, 0.162990027, 2/2/2/2

No scheduling or dispatch change is retained. Static columns already
distribute decode's approximately 65.5 MB weight stream without duplicating
it, and reuse each panel across rows during compute-heavy prefill. Row
partitioning and dynamic fine-grained rows did not improve both regimes.
Single-thread packed decode was also slower than generic GEMV in the initial
paired run, so simply removing the adapter's shape gate is not a
performance-neutral change. That observation compares different weight
layouts; it is not evidence that the prepared scheduler itself regressed.

The bounded explicit-executor tests exercise serial small work, useful
reverse-order block distribution, disjoint outputs (aliased beta exposes
repeated writes), and suppressed nested submission. They destroy the source
before reusing one packed buffer across decode, prefill, larger flattened
rows, and aligned/odd-panel N. No alternate persistent representation, pool,
microkernel, or scratch ownership change is introduced.

Validation passed 110 kernel, 56 plan, and 14 executor tests in both the
AVX2-ceiling and AVX-512-ceiling builds, reusing one build tree. The latter
still executes AVX2 on this host and skips unsupported ISA tests; it verifies
compilation and safe fallback, not AVX-512 execution. Strict Sphinx validation
could not start because ``sphinx-build`` is unavailable in this environment.

Source retirement remains a separate integration prerequisite: the current
adapter still has shape-dependent unprepared fallbacks. Those fallbacks must
not be used once a source has been consumed. The standalone packed-only tests
prove that the prepared computation itself does not need the source; they
do not assert that the existing adapter already retires it.
