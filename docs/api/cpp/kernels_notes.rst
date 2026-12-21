Kernel implementation notes
~~~~~~~~~~~~~~~~~~~~~~~~~~~

GroupQueryAttention
^^^^^^^^^^^^^^^^^^^

Both optimized and naive ``com.microsoft::GroupQueryAttention`` kernels support
full and partial rotary embeddings in split-half and interleaved layouts for
FP32, FP16, and BF16. Matching rank-2 cosine/sine caches determine
``rotary_dim = 2 * cache.shape[1]``, which must be positive and no larger than
the head size. Only this even-sized prefix of Q/K is rotated; the suffix and
previously cached keys remain bitwise unchanged, including during decode.

MatMulNBits
^^^^^^^^^^^

The ``com.microsoft::MatMulNBits-1`` CPU implementation targets the
Qwen2/Qwen3 weight layout with matching ``FLOAT``, ``FLOAT16``, or ``BFLOAT16``
activations, scales, optional bias, and output. Packed ``UINT8`` storage holds
2-bit, 4-bit, or 8-bit weights with power-of-two ``block_size`` in
``[16, UINT32_MAX]``, including 128-element ternary groups. The implicit midpoint
zero point is 2, 8, or 128 respectively; explicit packed UINT8 or matching
floating-point zero points are also supported. Scales and zero points are
indexed by quantization group, independently of the 32-element compute panels.
It consumes the packed weights directly without allocating or expanding a
floating-point weight matrix for levels 0–2 and 4. Level 3 currently expands
the dequantized weights to BFLOAT16 before GEMM. ``accuracy_level`` 0 and 1 use
FLOAT32 accumulation, level 2 requires FLOAT16 input and accumulation, level 3
rounds operands to BFLOAT16 and uses FLOAT32 accumulation, and level 4 selects
integer accumulation when available, falling back to FLOAT32 otherwise. Level 3
uses runtime-allocator scratch when available and has an unknown peak-memory
estimate.
``g_idx``, prepacked provider-specific layouts, invalid block sizes, mixed
floating-point types, and ``DOUBLE`` are rejected. The separate encoded INT3
layout requires block size 32 and does not support accuracy levels 2 or 3.
Gradient and bias fusion are not enabled for levels 2 or 3. INT4/INT8 optimized preparation is used only
for block size 32 with implicit zero points; all other supported groups use
the bounded-panel path, including K tails and optional bias.

With onnx-light's declarative preparation API, ``MatMulNBits`` declares its
immutable sources without reading their payloads. The session schedules packing
after those sources become available and accounts for source, temporary and
prepared bytes before execution. ``RuntimeSession::Prepare`` can perform this
work before inference. This declarative preparation API is required.
Tuning uses the activation input A's type, not the packed UINT8 weights.
If A has no declared type and is not yet supplied, tuning and preparation wait
until A becomes available.
Preparation metadata identifies the immutable sources and packing geometry,
independently of node output names. Nodes sharing the same weights and scales
reuse the prepared storage.

Gather
^^^^^^

Gather copies fixed-width elements without numerical conversion, accepts
``INT32`` or ``INT64`` indices, and handles scalar/multidimensional indices,
negative axes and indices, and empty outputs. Outputs below 192 KiB remain
serial. Between 192 KiB and 1 MiB, gathers use the runtime executor with
at least 64 KiB per work block and at most eight participants, bounded by the
available threads. Larger outputs retain 256 KiB work blocks, and nested
calls remain serial. In particular, tail-sized outputs just below 1 MiB no
longer fall back to a single worker.
As in onnx-light's built-in Gather, strings, complex values, and packed
sub-byte types are not supported.

NonZero
^^^^^^^

NonZero supports ``BOOL`` inputs from opset 9 onwards, including the
``Equal -> NonZero -> Transpose`` token-position pattern. It produces
``INT64`` coordinates in deterministic row-major order with shape
``[rank, count]``. The count stays symbolic during shape inference and is
recomputed for each invocation before checked output allocation, without
worst-case index scratch storage. Empty dimensions and all-zero inputs
produce zero columns.
Other input types retain onnx-light's built-in NonZero implementation.

Scalar inputs follow the ONNX specification: ``[0, 0]`` for false and
``[0, 1]`` for true. ONNX Runtime 1.30 instead returns ``[1, count]`` for
scalars; ranked BOOL outputs match ONNX Runtime.

ScatterND
^^^^^^^^^

ScatterND implements replacement semantics from opset 11 onwards, ``add`` and
``mul`` reductions from opset 16, and ``min`` and ``max`` from opset 18.
Unknown reductions are explicitly rejected, including for empty updates.
Replacement supports the same fixed-width payloads as Gather, including FP32,
FP16, BF16, bool and float8, without numerical conversion. Numeric reductions
support FP32, FP64, FP16, BF16 and signed/unsigned 8-, 16-, 32- and 64-bit
integers; bool and float8 reductions are rejected. Half-precision results round
after each update; integer addition and multiplication wrap at the dtype width.
``INT64`` indices follow ONNX; ``INT32`` indices are an onnx-light-cpu
extension and must be cast to ``INT64`` for portable ONNX graphs.

Index tuples address scalars or contiguous trailing slices. Negative
coordinates are normalized per dimension, and all shapes, buffer sizes, and
bounds are validated before writing. The input is copied exactly once into
independent output storage, then only selected blocks are replaced. Empty
updates still produce an independent copy. Preallocated outputs must not
overlap any input, even partially; inputs may share storage with each other.

ONNX's replacement contract says indices should not contain duplicate
destinations, because update order is unspecified. This implementation
processes tuples in row-major order, with the last tuple winning (including
equivalent positive and negative indices). Do not depend on this ordering
when moving graphs between runtimes; duplicate parity tests use identical
updates. Reduction updates also retain tuple order, including for NaNs and
signed zeros in min/max (comparisons select the update on ties or unordered
values).

The ONNX adapter only handles tensor metadata, buffers and output allocation.
Index normalization, bounds checks, output-overlap checks, copying and reductions
live in the independent ``ml_cpu_compute/tensor/scatter_nd.h`` implementation.
Scratch storage uses ``ExecutionBuffer`` and the runtime execution allocator,
and is allocated before dispatch. Workers never throw: an invalid index found by
a worker is reported after the dispatch, before the output is written.

Waking parked workers costs about 100 microseconds per dispatch, more than a
serial scatter of tens of thousands of tuples, and scattering is bound by
memory. The executor is therefore used only for large workloads; smaller ones,
and nested calls, keep serial tuple order. Every parallel path splits work by
destination, so duplicate indices never race and every reduction, including
floating-point ones, matches the serial result exactly:

* Destinations narrower than 64 bytes, from 524288 tuples: one dispatch
  validates contiguous chunks of tuples and counts them per contiguous,
  cache-line-aligned destination region (one per worker). A second dispatch
  copies each region of the input and orders tuple ids by region, preserving
  tuple order; a third applies each region's tuples. When most tuples fall in
  one region, the third step runs serially instead.
* Slices narrower than 4096 elements, from 1048576 updated elements:
  after serial validation, a single dispatch gives each worker a destination
  region, whose input it copies before scanning all tuple offsets to apply those
  landing in it.
* Wider slices, from 2097152 updated elements: destinations are stably
  partitioned without sorting and split into column chunks of 4096 elements;
  distinct partitions and chunks are independent work units.

Writes from several workers into the same cache line were measured to cost
more than they gain, which ruled out letting workers write scattered
destinations directly. The input copy alone is dispatched from 16 MiB.

The embedding fixture combines ``Gather -> Equal -> NonZero -> Transpose
-> ScatterND`` with dynamic ``[visual_tokens, 1]`` positions and
``[visual_tokens, 6656]`` vision features, including zero-image inputs.

AVX-512CD conflict-detection evaluation (2026-10-03)
""""""""""""""""""""""""""""""""""""""""""""""""""""

ScatterND is the only registered indexed-destination writer; Gather reads
indices but writes contiguous output, and there is no histogram or
ScatterElements kernel. For ``reduction="none"``, ONNX says duplicate
destinations should not occur and does not define their update order. The
local last-tuple-wins guarantee above nevertheless permits a narrow
experiment: for each group of eight *normalized*, four-byte scalar
destinations, reverse the offsets, use ``VPCONFLICTQ`` to retain only each
destination's final lane, and mask-scatter the retained values. Groups remain
ordered, and the scalar tail runs afterwards. Distinct destination bytes do
not overlap; trailing slices wider than four bytes still use the ordered
``memcpy`` loop. This does not implement reduction modes.

The standalone, non-dispatched prototype is
``tools_ol_cpu/scatter_nd_conflict_probe.cc``. On an Intel Xeon Platinum 8573C
with AVX-512CD, GCC 13.3, one pinned CPU and the flags shown below, it
checked bitwise parity before measuring. Each trial
copies 65,536 INT32 elements and writes either 8,192 or 65,536 INT32 updates
using already prepared byte offsets. Nine alternating-path runs of 100
trials each give these median *seconds per copy plus update* (one thread):

.. list-table::
   :header-rows: 1

   * - Updates
     - Destinations
     - Ordered scalar (s)
     - AVX-512CD (s)
     - AVX-512CD / scalar
   * - 8,192
     - unique
     - 0.000008138
     - 0.000011916
     - 1.46
   * - 8,192
     - clustered (16)
     - 0.000008570
     - 0.000012376
     - 1.44
   * - 8,192
     - all one destination
     - 0.000008667
     - 0.000012556
     - 1.45
   * - 65,536
     - unique
     - 0.000030537
     - 0.000063837
     - 2.09
   * - 65,536
     - clustered (16)
     - 0.000029877
     - 0.000063727
     - 2.13
   * - 65,536
     - all one destination
     - 0.000030799
     - 0.000065988
     - 2.14

Reproduce on an AVX-512CD host (choose an allowed CPU for affinity)::

   mkdir -p build
   g++ -O3 -std=c++20 -mavx512f -mavx512cd -mavx2 \
       tools_ol_cpu/scatter_nd_conflict_probe.cc -o build/scatter_cd
   taskset -c <allowed-core> build/scatter_cd

C++ parity coverage in
``test_onnx_light_scatter_nd_kernel.cc`` also exercises unique, clustered and
repeated destinations, negative aliases, both index widths, and counts around
eight-lane boundaries against the built-in kernel and the local last-wins
contract. Because every measured case regressed, no AVX-512CD compiler or
runtime dispatch is added; the existing scalar replacement path remains.

Cast
^^^^

Cast preserves the input shape while converting its element type. Common
numeric conversions use typed loops and the runtime executor for large
tensors; integer-to-integer casts do not pass through floating point.
This includes the ``INT64`` to ``INT32`` sequence-length conversions used
by Qwen3. Outputs own their storage, including identity casts.
String, float8 and packed low-precision conversions retain the built-in
onnx-light compatibility path, including the ``saturate`` attribute.
The built-in restrictions on extended conversion pairs still apply.
For floating-to-integer values outside the defined ONNX conversion range,
the numeric path provides deterministic behavior: NaN becomes zero and
values outside the integer intermediate range clamp to the destination
bounds. Representable ``INT64`` intermediates retain modular narrowing;
``UINT64`` destinations clamp to their own range.

Slice
^^^^^

Slice supports tensor parameters from opset 10 onwards and the legacy
attribute form. It handles optional axes and steps, clipped bounds, negative
steps, empty outputs, and the same fixed-width data types as Gather.
Contiguous trailing dimensions are copied together; strided copies use
bounded-rank coordinates and the runtime executor for large outputs.

Concat
^^^^^^

Concat accepts one or more equal-rank tensors, including empty inputs and
negative axes. It preserves fixed-width element bytes and validates matching
non-axis dimensions, output sizes and non-overlap. Large concatenations use
runtime-owned byte tiles, including concatenations along axis zero.

Split
^^^^^

Split supports explicit sizes (legacy attributes or an ``INT64`` tensor),
implicit equal partitions, and the opset-18 ``num_outputs`` form with a
smaller final partition. Negative axes and zero-length partitions are
supported for the same fixed-width data types as Gather. Outputs own their
storage, including last-axis QKV partitions across multiple tokens.
Large copies use the runtime executor; small splits remain serial.

Tile
^^^^

Tile accepts an ``INT64`` repeats tensor with one non-negative value per input
dimension, including empty inputs and zero repeats, for the same fixed-width
data types as Gather. Trailing dimensions that are not repeated are copied as
one contiguous block. Consecutive copies of a block double the bytes already
written instead of mapping each output element back to the input. Large
outputs use the runtime executor; small ones remain serial.

Transpose
^^^^^^^^^

Transpose supports the same fixed-width data types as Gather and an empty
``perm`` reverses the axes. Unit dimensions are dropped and input axes that
stay adjacent in the output are merged first, so an order-preserving
permutation is one copy and a permutation that keeps the innermost axis
copies contiguous rows. Other permutations copy strided rows. Large outputs
use the runtime executor; small ones remain serial.

Where
^^^^^

Where supports the same fixed-width data types as Gather with a ``BOOL``
condition and multidirectional broadcasting. Adjacent axes with the same
broadcast layout are merged, so selecting between two scalars with a full
condition, as attention masks do, is one contiguous loop. Large outputs use
the runtime executor; ``STRING`` values are selected sequentially.

ReduceMean
^^^^^^^^^^

ReduceMean handles FLOAT, DOUBLE, FLOAT16 and BFLOAT16 for any axes. When the
reduced axes are the trailing non-unit axes, as in RMS normalization, each
output is the mean of one contiguous row; other axes walk the reduced indices.
Half inputs accumulate in FLOAT and large inputs use the runtime executor. As
in onnx-light's built-in kernel, a mean whose sum of finite inputs overflows is
recomputed with power-of-two scaling, empty reductions produce NaN, and
``noop_with_empty_axes`` without axes copies the input.

RotaryEmbedding
^^^^^^^^^^^^^^^

``ai.onnx::RotaryEmbedding`` (opset 23+) accepts rank-3 or rank-4 input and
either per-token rank-3 cosine/sine caches or rank-2 caches with INT64 position
indices. ``com.microsoft::RotaryEmbedding`` (opset 1+) uses the order
``input, position_ids, cos_cache, sin_cache`` and accepts a scalar start
position. Both support split-half/interleaved and partial rotation for FLOAT,
FLOAT16, and BFLOAT16. Packed batching and dynamic cache extension are not
supported. The Microsoft form also accepts full-head-width caches for partial
rotation.

SimplifiedLayerNormalization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The experimental default-domain operator normalizes the suffix beginning at
``axis`` and broadcasts Scale to the entire input. Input and Scale may have
independent floating-point types; Y uses Scale's type. Optional inverse
statistics use ``stash_type`` (FLOAT or DOUBLE). Unlike RMSNormalization,
low-precision values are rounded only after scaling, and DOUBLE inputs retain
double arithmetic. The FP32 suffix path reuses the SIMD RMS engine and can
save statistics without a second reduction.
