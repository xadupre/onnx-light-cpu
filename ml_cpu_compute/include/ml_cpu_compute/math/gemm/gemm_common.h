// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0
//
// Types and declarations shared between gemm.cc and the ISA-specific
// GEMM micro-tiles.

#pragma once

#include "ml_cpu_compute/math/math.h"
#include "ml_cpu_compute/simd_level.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ml_cpu_compute {

/// Cache and register blocking selected for a matrix multiplication plan.
struct GemmBlocking {
  std::size_t mc = 0;
  std::size_t nc = 0;
  std::size_t kc = 0;
  std::size_t mr = 0;
  std::size_t nr = 0;
};

/// Computational path selected for a matrix multiplication plan.
enum class GemmAlgorithm {
  kGeneral,
  kDirect,
  kSkinnyM,
  kSkinnyN,
  kSplitK,
};

enum class GemmMicroarchitecture {
  kGeneric,
  kIntelCore,
  kAmdZen,
};

/// Returns the highest GEMM ISA supported both at runtime and by compiled GEMM routines.
SimdLevel EffectiveGemmSimdLevel();

namespace detail {

/// Explicit, invocation-local storage for a serial GEMM inside a batch callback.
/// Buffers borrow aligned subranges in stack order; no allocator binding is changed.
struct GemmScratch {
  std::byte *data = nullptr;
  std::size_t capacity = 0;
  std::size_t used = 0;

  void *Allocate(std::size_t bytes);
};

/// Includes compact-panel alignment and rounds each concurrent batch slice to 64 bytes.
std::size_t GemmBatchScratchBytes(std::size_t product_bytes);

/// Shared checked size formulas for the packed A and B allocations.
std::size_t GemmPackedAElements(std::size_t rows, std::size_t k);
std::size_t GemmPackedBElements(std::size_t panels, std::size_t k, std::size_t columns,
                                std::size_t alignment = 1);
std::size_t GemmPackedColumnBlock(const GemmBlocking &blocking, std::size_t element_size,
                                  std::size_t m, std::size_t n, std::size_t k, bool avx512);

/// Bounds all product dispatch branches, including compact/native and converting panels.
std::size_t GemmProductScratchBytes(GemmAlgorithm algorithm, bool trans_a, bool trans_b,
                                    std::size_t m, std::size_t n, std::size_t k,
                                    const GemmBlocking &blocking, std::size_t element_size,
                                    std::size_t participants, bool half = false,
                                    const GemmBlocking *compact_blocking = nullptr,
                                    bool is_bfloat16 = false);

GemmAlgorithm SelectGemmAlgorithm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                                  std::size_t k, std::size_t vector_lanes,
                                  std::size_t register_rows);

GemmAlgorithm SelectHalfGemmAlgorithm(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t m,
                                      std::size_t n, std::size_t k, std::size_t vector_lanes,
                                      std::size_t register_rows);

inline constexpr std::size_t kSplitKTargetFmasPerParticipant = 1024 * 1024;

GemmBlocking SelectGemmBlocking(std::size_t element_size, std::size_t vector_lanes,
                                std::size_t register_rows);

GemmBlocking ConstrainGemmBlockingForTasks(GemmBlocking blocking, std::size_t m, std::size_t n,
                                           std::size_t k, std::size_t thread_count,
                                           std::size_t element_size = sizeof(float),
                                           std::size_t target_fmas_per_participant = 0);

std::size_t SelectGemmParticipantCount(std::size_t m, std::size_t n, std::size_t k,
                                       std::size_t available_threads,
                                       std::size_t target_fmas_per_participant = 0);

/// Width of the column micro-panel the tile loops walk inside one packed B
/// panel. The returned value is a multiple of ``blocking.nr`` that keeps the
/// contiguous ``kc x column_block`` slice of B small enough to be reused from
/// cache by every row tile of the packed A panel.
std::size_t SelectGemmColumnBlock(const GemmBlocking &blocking, std::size_t element_size);

GemmMicroarchitecture DetectGemmMicroarchitecture();

std::size_t SelectGemmRegisterRowsForMicroarchitecture(SimdLevel level, bool has_fma,
                                                       GemmMicroarchitecture microarchitecture);

std::size_t SelectGemmRegisterRows(SimdLevel level, bool has_fma);

/// Constant-B FP32 projection: N must be a multiple of 16. Panels have K rows
/// of 16 contiguous columns and use the runtime-selected SIMD micro-tile.
/// Packing rejects misaligned N, overflowing sizes, and null nonempty buffers
/// with std::invalid_argument. Empty matrices do not access either buffer.
std::vector<float> PackGemmWideB(std::size_t n, std::size_t k, const float *b);
void PackGemmWideB(std::size_t n, std::size_t k, const float *b, float *packed);
/// Execution also rejects zero mr and invalid sizes/buffers. Empty outputs access no buffers;
/// zero K requires only Y (and optional C) and computes alpha * 0 + beta * C.
void GemmWidePreparedB(std::size_t m, std::size_t n, std::size_t k, float alpha, const float *a,
                       const float *packed_b, float beta, const float *c, float *y, std::size_t mr);

/// General constant-B layout shared by MatMul and Gemm. B is stored as ceil(N / W)
/// panels of K rows by W contiguous columns (16 FP32, 8 FP64, or 64 compact
/// FP16); columns beyond N are zero. Native BF16 inputs use widened FP32 panels; native
/// FP16 inputs keep binary16 panels when CanPackGemmPreparedBHalfCompact allows it.
/// Packing accepts B as K x N, or N x K when ``trans_b`` is true.
template <typename T> constexpr std::size_t GemmPreparedBPanelWidth() {
  return sizeof(T) == sizeof(std::uint16_t) ? 64 : 64 / sizeof(T);
}
template <typename T> std::size_t GemmPreparedBElements(std::size_t n, std::size_t k);
void PackGemmPreparedB(bool trans_b, std::size_t n, std::size_t k, const float *b, float *packed);
void PackGemmPreparedB(bool trans_b, std::size_t n, std::size_t k, const double *b, double *packed);
void PackGemmPreparedBHalf(bool is_bfloat16, bool trans_b, std::size_t n, std::size_t k,
                           const std::uint16_t *b, float *packed);

/// Whether to use the packed FP32 single-row kernel instead of streaming unpacked B.
bool HasGemmPreparedBRowFloat32(std::size_t n, std::size_t k);

/// Losslessly compact eligible FP32 weights to binary16 on AVX2/FMA+F16C hosts.
bool CanPackGemmPreparedBFloat16(std::size_t n, std::size_t k, const float *b);
/// Requires the unchanged non-transposed B to have passed CanPackGemmPreparedBFloat16.
void PackGemmPreparedBFloat16(std::size_t n, std::size_t k, const float *b, std::uint16_t *packed);
/// Whether native FP16 weights can keep binary16 panels (AVX2/FMA+F16C, N >= 64, K >= 64).
bool CanPackGemmPreparedBHalfCompact(bool is_bfloat16, std::size_t n, std::size_t k);
/// Copies FP16 B into 64-column binary16 panels; requires CanPackGemmPreparedBHalfCompact.
void PackGemmPreparedBHalfCompact(bool trans_b, std::size_t n, std::size_t k,
                                  const std::uint16_t *b, std::uint16_t *packed);

/// Optional bias combined as ``beta * C`` while storing the first K chunk.
template <typename T> struct GemmPreparedBBias {
  const T *data = nullptr;
  GemmBroadcast layout = GemmBroadcast::kNone;
  T beta = T(0);
};

/// FP32 workspace elements GemmPreparedB needs for row-major A (M x K). A is
/// repacked only when K spans several cache chunks or must be widened from FP16/BF16.
/// The caller allocates the workspace before execution so workers never allocate.
std::size_t GemmPreparedBWorkspaceElements(std::size_t m, std::size_t k, bool convert_a);

/// Computes ``Y = alpha * A @ B + beta * C`` from a GemmPreparedB layout. A and Y are
/// row-major with strides K and N. ``a_workspace`` may be null when
/// GemmPreparedBWorkspaceElements(m, k, false) is zero.
void GemmPreparedB(std::size_t m, std::size_t n, std::size_t k, float alpha, const float *a,
                   const float *packed_b, const GemmPreparedBBias<float> &bias, float *y,
                   float *a_workspace);
void GemmPreparedB(std::size_t m, std::size_t n, std::size_t k, double alpha, const double *a,
                   const double *packed_b, const GemmPreparedBBias<double> &bias, double *y,
                   double *a_workspace);
/// Keeps FP32 A, arithmetic and output; widens the losslessly compacted B on load.
void GemmPreparedBFloat16Storage(std::size_t m, std::size_t n, std::size_t k, float alpha,
                                 const float *a, const std::uint16_t *packed_b,
                                 const GemmPreparedBBias<float> &bias, float *y);
/// FP16/BF16 A widened into ``a_workspace``; writes the FP32 product to ``y``.
void GemmPreparedBHalf(bool is_bfloat16, std::size_t m, std::size_t n, std::size_t k, float alpha,
                       const std::uint16_t *a, const float *packed_b, float *y, float *a_workspace);
/// FP16 A widened into ``a_workspace`` multiplied by binary16 panels; FP32 product in ``y``.
void GemmPreparedBHalfCompact(std::size_t m, std::size_t n, std::size_t k, float alpha,
                              const std::uint16_t *a, const std::uint16_t *packed_b, float *y,
                              float *a_workspace);

/// Prepared projection with a single FP32 accumulation pass. B uses the
/// prepared layout above (binary16 panels when compact_b is true). A and Y are
/// both typed by conversion: FP32 for kNone, FP16 or BF16 otherwise.
bool CanUseGemmPreparedBWideProduct(std::size_t m, std::size_t n, std::size_t k,
                                    GemmOutputConversion conversion);
void GemmPreparedBWideProduct(std::size_t m, std::size_t n, std::size_t k,
                              GemmOutputConversion conversion, const void *a, const void *packed_b,
                              bool compact_b, void *y);

template <GemmAlgorithm Algorithm>
void GemmFloat32Planned(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                        float alpha, const float *A, const float *B, float beta, const float *C,
                        float *Y, const GemmBlocking *blocking = nullptr,
                        GemmScratch *scratch = nullptr);

void GemmFloat32PlannedRowBias(std::size_t M, std::size_t N, std::size_t K, float alpha,
                               const float *A, const float *B, float beta, const float *C, float *Y,
                               const GemmBlocking *blocking);

void GemmFloat32PlannedColumnBias(std::size_t M, std::size_t N, std::size_t K, float alpha,
                                  const float *A, const float *B, float beta, const float *C,
                                  float *Y, const GemmBlocking *blocking);

template <GemmAlgorithm Algorithm>
void GemmFloat64Planned(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                        double alpha, const double *A, const double *B, double beta,
                        const double *C, double *Y, const GemmBlocking *blocking = nullptr,
                        GemmScratch *scratch = nullptr);

/// FP16/BF16 GEMM executed through the typed source path for one prepared
/// algorithm. ``A`` and ``B`` are raw 16-bit ``FLOAT16`` (``is_bfloat16 ==
/// false``) or ``BFLOAT16`` (``is_bfloat16 == true``) patterns. Native
/// non-transposed-B paths keep compact panels in the source format; fallback
/// paths convert while packing or reducing. No full-tensor widening buffer is
/// allocated. The float32 ``M x N`` product is written to ``Y`` for the
/// caller's narrowing epilogue.
template <GemmAlgorithm Algorithm>
void GemmHalfPlanned(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                     std::size_t K, float alpha, const std::uint16_t *A, const std::uint16_t *B,
                     float *Y, const GemmBlocking *blocking = nullptr,
                     const GemmBlocking *compact_blocking = nullptr,
                     GemmScratch *scratch = nullptr);

} // namespace detail

// How a micro-tiles call should combine its ``alpha * acc`` result with the
// existing contents of ``Y``. K is processed in fixed-size chunks (see the
// comment above ``kGemmTileK`` in gemm.cc) so a single (row block,
// column panel) output tile is written by several micro-tiles calls, one per
// k-chunk, each contributing its partial dot product. Since
// ``alpha * sum_k(...) == sum_chunks(alpha * partial_sum_chunk)``, every chunk
// after the first simply adds its scaled partial result to ``Y`` instead of
// overwriting it.
enum class GemmAccumMode {
  kInitZero,       ///< First chunk, no bias: ``Y = alpha * acc``.
  kInitBias,       ///< First chunk, with bias: ``Y = alpha * acc + beta * C``.
  kInitColumnBias, ///< First chunk, broadcasting one bias value per output row.
  kAccumulate,     ///< Later chunk: ``Y += alpha * acc``.
};

// Maximum register-blocking factors on M. Runtime profiles select a value no
// larger than the matching ISA-specific maximum.
constexpr std::size_t kGemmMR = 4;
constexpr std::size_t kGemmAVX2MR = 6;
constexpr std::size_t kGemmAVX512MR = 12;
constexpr std::size_t kGemmIntelAVX2MR = 5;
constexpr std::size_t kGemmZenAVX2MR = 6;
constexpr std::size_t kGemmNeonMR = 6;
constexpr std::size_t kGemmSveMR = 4;
// AMX tiles are at most 16 rows tall, so the AMX-BF16 routine register-blocks a
// full 16-row output tile (Roadmap PR07.6).
constexpr std::size_t kGemmAmxBf16MR = 16;

// Current cache-blocking dimensions shared by the driver and prepared plans.
constexpr std::size_t kGemmTileM = 64;
constexpr std::size_t kGemmTileN = 256;
constexpr std::size_t kGemmTileK = 256;
// Width, in bytes, of one contiguous column micro-panel of the packed B panel.
// The tile loops walk the packed panel one micro-panel at a time; four cache
// lines per k row measured best on AVX2 and keep the slice small enough to be
// reused from L2 by every row tile while the packed A panel also stays there.
constexpr std::size_t kGemmColumnPanelBytes = 256;
// A scalar FMA is a fraction of one element-wise work unit once the inner loop
// is vectorized and register-blocked.
constexpr double kGemmFmasPerParallelWorkUnit = 64.0;
constexpr double kGemmSkinnyNFmasPerParallelWorkUnit = 2.0;

// Scalar micro-tiles: also the tail handler for every vectorized flavor
// (AVX-512, AVX, SSE2) and the fallback for non-x86 builds. Defined (with
// external linkage) in gemm.cc so gemm_avx512.cc can reuse them
// for its own column tail instead of duplicating the mode-driven combine
// logic. ``Apack`` is a packed, contiguous ``mr x K`` row-major panel (see
// ``PackAPanel``): ``Apack[r * K + k]`` is ``A(m + r, k0 + k)``.
void GemmMicroTile_Scalar_F32(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                              float beta, const float *Bmat, std::size_t N, const float *Crow_base,
                              std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                              std::size_t n0, GemmAccumMode mode, const float *Apack);

void GemmMicroTile_Scalar_F64(std::size_t mr, std::size_t nb, std::size_t K, double alpha,
                              double beta, const double *Bmat, std::size_t N,
                              const double *Crow_base, std::size_t Cstride, double *Yrow_base,
                              std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const double *Apack);

// Signature shared by every member of the native FLOAT16 GEMM micro-tiles
// family (Roadmap PR07.3). Unlike the FP32 micro-tiles, both operands stay in
// FLOAT16: ``Apack`` is a packed contiguous ``mr x K`` row-major panel of raw
// FLOAT16 patterns (``Apack[r * K + k]`` is ``A(m + r, k0 + k)``) and ``Bmat``
// is a row-major FLOAT16 matrix or compact panel read with row stride ``N``.
// Each element is converted to float on the fly and the dot products accumulate
// in float32, so the float32 result matches the widen-then-float32 reference;
// the epilogue combines ``alpha * acc`` with ``Y`` according to ``mode`` and
// writes float32.
using GemmFp16MicroTile = void (*)(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                                   float beta, const std::uint16_t *Bmat, std::size_t N,
                                   const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                                   std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                                   const std::uint16_t *Apack);

// Portable scalar member of the FLOAT16 micro-tiles family. It is the tail
// handler for the vectorized AVX-512FP16 routine and the reference the
// differential tests run everywhere (no AVX-512FP16 hardware required).
void GemmMicroTile_ScalarFp16(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                              float beta, const std::uint16_t *Bmat, std::size_t N,
                              const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                              std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const std::uint16_t *Apack);

// Signature shared by every member of the native BFLOAT16 GEMM micro-tiles
// family (Roadmap PR07.4). It mirrors ``GemmFp16MicroTile`` but consumes
// BFLOAT16 (raw ``std::uint16_t``) operands: ``Apack`` is a packed contiguous
// ``mr x K`` row-major panel (``Apack[r * K + k]`` is ``A(m + r, k0 + k)``) and
// ``Bmat`` is a row-major BFLOAT16 matrix or compact panel read with row stride
// ``N``. Products accumulate in float32 so the result matches the
// widen-then-float32 reference; the epilogue combines ``alpha * acc`` with
// ``Y`` according to ``mode`` and writes float32.
using GemmBf16MicroTile = void (*)(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                                   float beta, const std::uint16_t *Bmat, std::size_t N,
                                   const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                                   std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                                   const std::uint16_t *Apack);

// Portable scalar member of the BFLOAT16 micro-tiles family. It is the tail
// handler for the vectorized AVX-512BF16 routine and the reference the
// differential tests run everywhere (no AVX-512BF16 hardware required).
void GemmMicroTile_ScalarBf16(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                              float beta, const std::uint16_t *Bmat, std::size_t N,
                              const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                              std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const std::uint16_t *Apack);

namespace detail {

// Native FLOAT16 general GEMM driver. It packs matching K chunks of ``A`` and
// compact ``kc x nb`` panels of non-transposed ``B``. Each B panel is copied
// once, shared read-only across parallel row panels, and passed to ``routine``
// with row stride ``nb`` and ``n0 == 0``. Later K chunks accumulate into the
// float32 ``Y``. ``blocking`` may provide the prepared plan dimensions;
// otherwise dimensions suitable for 16-bit panels are selected locally.
void GemmFp16NativeGeneral(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                           const std::uint16_t *A, const std::uint16_t *B, float *Y,
                           GemmFp16MicroTile routine, std::size_t mr,
                           const GemmBlocking *blocking = nullptr, GemmScratch *scratch = nullptr);

// Native BFLOAT16 general GEMM driver. It uses the same compact B-panel and
// K-chunk accumulation driver as :cpp:func:`GemmFp16NativeGeneral`.
void GemmBf16NativeGeneral(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                           const std::uint16_t *A, const std::uint16_t *B, float *Y,
                           GemmBf16MicroTile routine, std::size_t mr,
                           const GemmBlocking *blocking = nullptr, GemmScratch *scratch = nullptr);

} // namespace detail

} // namespace ml_cpu_compute
