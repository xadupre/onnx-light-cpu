// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0
//
// Fast general matrix multiplication (ONNX ``Gemm``) routines for float32 and
// float64.
//
// The routine computes ``Y = alpha * op(A) @ op(B) + beta * C`` with a
// register-blocked micro-tiles. Instead of the memory-bound rank-1 update
// (AXPY) formulation -- which reloads and rewrites every ``Y`` element once per
// ``k`` and is therefore limited by memory bandwidth -- the micro-tiles keeps a
// tile of ``blocking.mr`` output rows by one or two SIMD vectors of columns
// resident in CPU registers while it accumulates a chunk of the ``k``
// reduction. For each ``k`` a ``B`` row vector is loaded once and reused
// across all register-blocked rows: each row broadcasts its scalar ``A(m, k)`` and
// fuses it into its accumulator. This turns the hot loop into
// register-resident multiply-adds with an arithmetic intensity high enough to
// be compute bound, closing most of the gap with optimized BLAS-style GEMM.
//
// To keep a single fast inner routine, a transposed ``B`` (``trans_b``) is packed
// into a contiguous ``K x N`` buffer first; this pre-pass is ``O(K*N)`` and
// negligible next to the ``O(M*N*K)`` multiplication. ``A`` is packed into a
// small contiguous ``mr x kc`` row-panel per (row block, k-chunk) by
// ``PackARowBlock``: this resolves ``trans_a`` once via a copy (or a strided
// gather, only when ``trans_a`` is set) instead of paying a strided load and a
// ``trans_a`` branch for every element on every one of the (up to
// ``kGemmTileN / vector_width``) column-vector iterations that reuse it.
//
// For cache efficiency the output ``Y`` is walked as a grid of ``kGemmTileM x
// kGemmTileN`` tiles instead of one full row at a time, and ``K`` is further
// split into ``kGemmTileK``-sized chunks (see the comment above
// ``kGemmTileK``). The (row block, column panel) grid is flattened into a
// single task list so :cpp:func:`ExecuteRanges` can spread work across threads
// on both the ``M`` and ``N`` axes: a pure M-only split leaves no parallelism
// for the "skinny" shapes common in inference (e.g. ``M == 1`` for a single
// example / matvec), no matter how wide ``N`` is or how many cores are
// available.
//
// On top of the AVX/SSE2/scalar micro-tiles below, an AVX-512 micro-tiles
// (gemm_avx512.cc, compiled with an extra -mavx512f) is picked instead
// when both the compiler supports it (``ML_CPU_COMPUTE_HAVE_AVX512``) and
// ``DetectSimdLevel()`` reports it at runtime.

#include "ml_cpu_compute/math/math.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/gemm/arm/gemm_arm.h"
#include "ml_cpu_compute/math/gemm/avx/gemm_avx.h"
#include "ml_cpu_compute/math/gemm/float8/float8_conversion.h"
#include "ml_cpu_compute/math/gemm/gemm_bf16_dispatch.h"
#include "ml_cpu_compute/math/gemm/gemm_common.h"
#include "ml_cpu_compute/math/half_conversion.h"

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
#include "ml_cpu_compute/math/gemm/avx2/gemm_avx2_fma.h"
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
#include "ml_cpu_compute/math/gemm/avx512/gemm_avx512.h"
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AVX512FP16
#include "ml_cpu_compute/math/gemm/avx512fp16/gemm_avx512fp16.h"
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AVX512BF16
#include "ml_cpu_compute/math/gemm/avx512bf16/gemm_avx512bf16.h"
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AMX_BF16
#include "ml_cpu_compute/math/gemm/amx/gemm_amx_bf16.h"
#include "ml_cpu_compute/math/gemm/amx/gemm_amx_tile.h"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define ML_CPU_COMPUTE_X86 1
#include <immintrin.h>
#else
#define ML_CPU_COMPUTE_X86 0
#endif

namespace ml_cpu_compute {

namespace {

bool UsesUnpackedGeneral(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                         std::size_t element_size, bool avx512) {
  return !trans_a && !trans_b &&
         ((k <= 128 && n <= 4096) || (element_size == sizeof(float) && avx512 && m >= 128 &&
                                      m <= 512 && n >= 128 && n <= 512 && k <= 512));
}

template <typename T> class AlignedBuffer {
public:
  explicit AlignedBuffer(std::size_t count, T *borrowed = nullptr,
                         detail::GemmScratch *scratch = nullptr)
      : storage_(borrowed == nullptr && scratch == nullptr
                     ? CheckedByteSize(count, sizeof(T), "Gemm", "scratch bytes")
                     : 0),
        scratch_(borrowed == nullptr ? scratch : nullptr),
        mark_(scratch_ == nullptr ? 0 : scratch_->used),
        data_(borrowed != nullptr   ? borrowed
              : scratch_ != nullptr ? static_cast<T *>(scratch_->Allocate(CheckedByteSize(
                                          count, sizeof(T), "Gemm", "scratch bytes")))
                                    : static_cast<T *>(storage_.data())) {}

  AlignedBuffer(const AlignedBuffer &) = delete;
  AlignedBuffer &operator=(const AlignedBuffer &) = delete;

  ~AlignedBuffer() {
    if (scratch_ != nullptr) {
      scratch_->used = mark_;
    }
  }

  T *data() noexcept { return data_; }

private:
  ExecutionBuffer storage_;
  detail::GemmScratch *scratch_;
  std::size_t mark_;
  T *data_;
};

std::int64_t GemmRangeTotal(std::size_t total) {
  if (total == 0 || total > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument("Gemm: range size must be positive and representable by int64_t.");
  }
  return static_cast<std::int64_t>(total);
}

struct GemmRangeSchedule {
  std::int64_t requested_blocks;
  std::int64_t block_size;
  std::int64_t block_count;

  GemmRangeSchedule(std::int64_t total, double cost)
      : requested_blocks(ExecutionBlockCount(total, cost)),
        block_size(total / requested_blocks + (total % requested_blocks != 0)),
        block_count(total / block_size + (total % block_size != 0)) {}

  ExecutionSchedule schedule() const { return {1, 1, block_count, block_count}; }

  std::size_t slot(std::int64_t begin) const noexcept {
    return static_cast<std::size_t>(begin / block_size);
  }
};

std::size_t GemmWaveParticipants(std::size_t tasks, double cost) {
  const std::size_t requested =
      static_cast<std::size_t>(ExecutionBlockCount(GemmRangeTotal(tasks), cost));
  const std::size_t block = tasks / requested + static_cast<std::size_t>(tasks % requested != 0);
  const std::size_t blocks = tasks / block + static_cast<std::size_t>(tasks % block != 0);
  return blocks < requested ? requested : tasks;
}

template <typename T> struct GemmScratchPointer {
  T *pointer;
  T *data() const noexcept { return pointer; }
};

template <typename T> struct GemmPackingScratch {
  T *a = nullptr;
  T *b = nullptr;
  T *panel_b = nullptr;
};

// Each actual range callback owns one cache-line-aligned slice, independent of
// which thread executes it. Split-K borrows preplanned slices for its serial
// inner GEMMs instead of allocating from a worker.
template <typename T> class GemmCallbackScratch {
public:
  GemmCallbackScratch(std::size_t slots, std::size_t a_count, std::size_t b_count,
                      std::size_t panel_b_count = 0,
                      const GemmPackingScratch<T> *borrowed = nullptr,
                      detail::GemmScratch *scratch = nullptr)
      : a_stride_(borrowed == nullptr ? AlignedCount(a_count) : 0),
        b_stride_(borrowed == nullptr ? AlignedCount(b_count) : 0),
        stride_(borrowed == nullptr
                    ? CheckedAdd(CheckedAdd(a_stride_, b_stride_, "Gemm", "packing slice"),
                                 AlignedCount(panel_b_count), "Gemm", "packing slice")
                    : 0),
        storage_(CheckedMultiply(slots, stride_, "Gemm", "packing scratch"), nullptr, scratch),
        borrowed_(borrowed) {}

  GemmPackingScratch<T> slice(std::size_t slot) noexcept {
    if (borrowed_ != nullptr) {
      return *borrowed_;
    }
    if (stride_ == 0) {
      return {};
    }
    T *base = storage_.data() + slot * stride_;
    return {base, base + a_stride_, base + a_stride_ + b_stride_};
  }

private:
  static std::size_t AlignedCount(std::size_t count) {
    constexpr std::size_t lanes = 64 / sizeof(T);
    return CheckedAdd(count, (lanes - count % lanes) % lanes, "Gemm", "aligned packing slice");
  }

  std::size_t a_stride_;
  std::size_t b_stride_;
  std::size_t stride_;
  AlignedBuffer<T> storage_;
  const GemmPackingScratch<T> *borrowed_;
};

std::size_t AlignUp(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// ---------------------------------------------------------------------------
// Register-blocked GEMM micro-tiles.
//
// Each micro-tiles computes a tile of ``mr`` (<= kGemmMR) output rows by
// ``nb`` columns:
//
//     acc[r][:] = sum_k Apack[r, k] * Bmat[k, n0 : n0 + nb]
//
// accumulating the k-chunk reduction in registers before it is scaled by
// ``alpha``, combined with the optional ``beta * C`` bias or existing ``Y``
// contents (see ``GemmAccumMode``) and written to ``Y``. ``Apack`` is a packed
// contiguous ``mr x K`` row-major panel (``PackARowBlock`` below): row ``r``,
// column ``k`` is ``A(m + r, k0 + k)``, already resolved for ``trans_a``. The
// ``B`` row ``Bmat + k * N + n0`` is loaded once per ``k`` and reused across
// all ``mr`` rows.
//
// The vectorized routines process ``NR == 2`` vectors of columns per step so
// each broadcast ``A`` element is reused across twice the column width,
// amortizing the broadcast and loop overhead over more FMAs than a
// single-vector step would; a single-vector (``NR == 1``) loop handles the
// remainder before falling back to the scalar routine for the final tail.

// Scalar micro-tiles: also the tail handler for every vectorized flavor and
// the fallback for non-x86 builds.
template <typename T>
void GemmMicroTile_ScalarImpl(std::size_t mr, std::size_t nb, std::size_t K, T alpha, T beta,
                              const T *Bmat, std::size_t N, const T *Crow_base, std::size_t Cstride,
                              T *Yrow_base, std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const T *Apack) {
  const bool alpha_is_one = alpha == T(1);
  const bool beta_is_one = beta == T(1);
  for (std::size_t r = 0; r < mr; ++r) {
    T *Yrow = Yrow_base + r * Ystride + n0;
    // Initialize with the scaled bias (or zero) for the first chunk; a later
    // chunk (kAccumulate) leaves ``Y`` as-is and only adds to it below. This
    // path only runs for the scalar fallback and the (small) SIMD column tail,
    // so it avoids any temporary allocation.
    if (mode == GemmAccumMode::kInitColumnBias) {
      const T bias = Crow_base[r * Cstride];
      const T scaled_bias = beta_is_one ? bias : beta * bias;
      std::fill(Yrow, Yrow + nb, scaled_bias);
    } else if (mode == GemmAccumMode::kInitBias) {
      const T *Crow = Crow_base + r * Cstride + n0;
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] = beta_is_one ? Crow[n] : beta * Crow[n];
      }
    } else if (mode == GemmAccumMode::kInitZero) {
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] = T(0);
      }
    }
    const T *Apack_r = Apack + r * K;
    for (std::size_t k = 0; k < K; ++k) {
      const T a = alpha_is_one ? Apack_r[k] : alpha * Apack_r[k];
      const T *Brow = Bmat + k * N + n0;
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] += a * Brow[n];
      }
    }
  }
}

} // namespace

SimdLevel EffectiveGemmSimdLevel() {
  static const SimdLevel effective_level = [] {
#if ML_CPU_COMPUTE_X86
    const SimdLevel level = DetectSimdLevel();
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
    if (level >= SimdLevel::kAVX512) {
      return SimdLevel::kAVX512;
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
    if (level >= SimdLevel::kAVX2 && CpuSupportsFma()) {
      return SimdLevel::kAVX2;
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX
    if (level >= SimdLevel::kAVX) {
      return SimdLevel::kAVX;
    }
#endif
    if (level >= SimdLevel::kSSE2) {
      return SimdLevel::kSSE2;
    }
#endif
    return SimdLevel::kNone;
  }();
  return effective_level;
}

// Explicit non-template, external-linkage wrappers so gemm_avx512.cc (a
// separate translation unit compiled with -mavx512f) can reuse the scalar
// tail instead of duplicating the mode-driven combine logic.
void GemmMicroTile_Scalar_F32(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                              float beta, const float *Bmat, std::size_t N, const float *Crow_base,
                              std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                              std::size_t n0, GemmAccumMode mode, const float *Apack) {
  GemmMicroTile_ScalarImpl<float>(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                                  Ystride, n0, mode, Apack);
}

void GemmMicroTile_Scalar_F64(std::size_t mr, std::size_t nb, std::size_t K, double alpha,
                              double beta, const double *Bmat, std::size_t N,
                              const double *Crow_base, std::size_t Cstride, double *Yrow_base,
                              std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const double *Apack) {
  GemmMicroTile_ScalarImpl<double>(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                                   Ystride, n0, mode, Apack);
}

// Portable scalar member of the native FLOAT16 micro-tiles family (Roadmap
// PR07.3): also the column-tail handler for the AVX-512FP16 routine. Both
// operands are raw FLOAT16 patterns converted to float32 on access, so the
// float32 accumulation matches the widen-then-float32 reference. Unlike the
// float32 scalar routine, ``Bmat`` and ``Apack`` are ``std::uint16_t`` FLOAT16
// panels while the ``C``/``Y`` epilogue stays in float32.
void GemmMicroTile_ScalarFp16(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                              float beta, const std::uint16_t *Bmat, std::size_t N,
                              const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                              std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const std::uint16_t *Apack) {
  const bool alpha_is_one = alpha == 1.0f;
  const bool beta_is_one = beta == 1.0f;
  for (std::size_t r = 0; r < mr; ++r) {
    float *Yrow = Yrow_base + r * Ystride + n0;
    if (mode == GemmAccumMode::kInitBias) {
      const float *Crow = Crow_base + r * Cstride + n0;
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] = beta_is_one ? Crow[n] : beta * Crow[n];
      }
    } else if (mode == GemmAccumMode::kInitZero) {
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] = 0.0f;
      }
    }
    const std::uint16_t *Apack_r = Apack + r * K;
    for (std::size_t k = 0; k < K; ++k) {
      const float a_raw = detail::Float16BitsToFloat(Apack_r[k]);
      const float a = alpha_is_one ? a_raw : alpha * a_raw;
      const std::uint16_t *Brow = Bmat + k * N + n0;
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] += a * detail::Float16BitsToFloat(Brow[n]);
      }
    }
  }
}

// Portable scalar member of the native BFLOAT16 micro-tiles family (Roadmap
// PR07.4): also the column-tail handler for the AVX-512BF16 routine. Both
// operands are raw BFLOAT16 patterns converted to float32 on access, so the
// float32 accumulation matches the widen-then-float32 reference. Unlike the
// float32 scalar routine, ``Bmat`` and ``Apack`` are ``std::uint16_t`` BFLOAT16
// panels while the ``C``/``Y`` epilogue stays in float32.
void GemmMicroTile_ScalarBf16(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                              float beta, const std::uint16_t *Bmat, std::size_t N,
                              const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                              std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                              const std::uint16_t *Apack) {
  const bool alpha_is_one = alpha == 1.0f;
  const bool beta_is_one = beta == 1.0f;
  for (std::size_t r = 0; r < mr; ++r) {
    float *Yrow = Yrow_base + r * Ystride + n0;
    if (mode == GemmAccumMode::kInitBias) {
      const float *Crow = Crow_base + r * Cstride + n0;
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] = beta_is_one ? Crow[n] : beta * Crow[n];
      }
    } else if (mode == GemmAccumMode::kInitZero) {
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] = 0.0f;
      }
    }
    const std::uint16_t *Apack_r = Apack + r * K;
    for (std::size_t k = 0; k < K; ++k) {
      const float a_raw = detail::Bfloat16BitsToFloat(Apack_r[k]);
      const float a = alpha_is_one ? a_raw : alpha * a_raw;
      const std::uint16_t *Brow = Bmat + k * N + n0;
      for (std::size_t n = 0; n < nb; ++n) {
        Yrow[n] += a * detail::Bfloat16BitsToFloat(Brow[n]);
      }
    }
  }
}

namespace {

#if ML_CPU_COMPUTE_X86

inline __m128 MulAdd(__m128 a, __m128 b, __m128 acc) { return _mm_add_ps(acc, _mm_mul_ps(a, b)); }
inline __m128d MulAdd(__m128d a, __m128d b, __m128d acc) {
  return _mm_add_pd(acc, _mm_mul_pd(a, b));
}

// Number of ``k`` iterations ahead of the current one to prefetch B rows for.
// The tile loops walk one contiguous ``kc x column_block`` micro-panel of the
// packed B panel at a time (see ``PackBPanel``), which is still tens of KiB --
// larger than L1 -- so streaming through it row by row benefits from hinting
// the prefetcher a handful of iterations ahead to hide L2 latency behind the
// FMA chain below. A is not prefetched: ``Apack`` is only a few KiB
// (``kGemmMR * kGemmTileK``) and stays L1-resident for the whole k loop.
constexpr int kGemmPrefetchDistanceK = 4;

// Issues a T0 (all cache levels) software prefetch hint for ``ptr``. A no-op
// wrapper so call sites don't need to spell out the intrinsic/hint constant.
template <typename T> inline void PrefetchT0(const T *ptr) {
  _mm_prefetch(reinterpret_cast<const char *>(ptr), _MM_HINT_T0);
}

// SSE2 (128-bit) micro-tiles, NR == 2: processes kGemmMR rows by 8 float
// lanes (two 4-lane vectors) at a time.
void GemmMicroTile_SSE2_F32(std::size_t mr, std::size_t nb, std::size_t K, float alpha, float beta,
                            const float *Bmat, std::size_t N, const float *Crow_base,
                            std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                            std::size_t n0, GemmAccumMode mode, const float *Apack) {
  const __m128 valpha = _mm_set1_ps(alpha);
  const __m128 vbeta = _mm_set1_ps(beta);
  const bool alpha_is_one = alpha == 1.0f;
  const bool beta_is_one = beta == 1.0f;
  std::size_t n = 0;
  for (; n + 8 <= nb; n += 8) {
    __m128 acc0[kGemmMR];
    __m128 acc1[kGemmMR];
    for (std::size_t r = 0; r < mr; ++r) {
      acc0[r] = _mm_setzero_ps();
      acc1[r] = _mm_setzero_ps();
    }
    for (std::size_t k = 0; k < K; ++k) {
      const float *Brow = Bmat + k * N + n0 + n;
      const __m128 vb0 = _mm_loadu_ps(Brow);
      const __m128 vb1 = _mm_loadu_ps(Brow + 4);
      for (std::size_t r = 0; r < mr; ++r) {
        const __m128 va = _mm_set1_ps(Apack[r * K + k]);
        acc0[r] = MulAdd(va, vb0, acc0[r]);
        acc1[r] = MulAdd(va, vb1, acc1[r]);
      }
    }
    for (std::size_t r = 0; r < mr; ++r) {
      float *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m128 res0 = alpha_is_one ? acc0[r] : _mm_mul_ps(valpha, acc0[r]);
      __m128 res1 = alpha_is_one ? acc1[r] : _mm_mul_ps(valpha, acc1[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const float *Crow = Crow_base + r * Cstride + n0 + n;
        const __m128 vc0 = _mm_loadu_ps(Crow);
        const __m128 vc1 = _mm_loadu_ps(Crow + 4);
        res0 = _mm_add_ps(res0, beta_is_one ? vc0 : _mm_mul_ps(vbeta, vc0));
        res1 = _mm_add_ps(res1, beta_is_one ? vc1 : _mm_mul_ps(vbeta, vc1));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res0 = _mm_add_ps(res0, _mm_loadu_ps(Yrow));
        res1 = _mm_add_ps(res1, _mm_loadu_ps(Yrow + 4));
      }
      _mm_storeu_ps(Yrow, res0);
      _mm_storeu_ps(Yrow + 4, res1);
    }
  }
  for (; n + 4 <= nb; n += 4) {
    __m128 acc[kGemmMR];
    for (std::size_t r = 0; r < mr; ++r) {
      acc[r] = _mm_setzero_ps();
    }
    for (std::size_t k = 0; k < K; ++k) {
      const __m128 vb = _mm_loadu_ps(Bmat + k * N + n0 + n);
      for (std::size_t r = 0; r < mr; ++r) {
        const __m128 va = _mm_set1_ps(Apack[r * K + k]);
        acc[r] = MulAdd(va, vb, acc[r]);
      }
    }
    for (std::size_t r = 0; r < mr; ++r) {
      float *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m128 res = alpha_is_one ? acc[r] : _mm_mul_ps(valpha, acc[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const __m128 vc = _mm_loadu_ps(Crow_base + r * Cstride + n0 + n);
        res = _mm_add_ps(res, beta_is_one ? vc : _mm_mul_ps(vbeta, vc));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res = _mm_add_ps(res, _mm_loadu_ps(Yrow));
      }
      _mm_storeu_ps(Yrow, res);
    }
  }
  if (n < nb) {
    GemmMicroTile_ScalarImpl<float>(mr, nb - n, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                    Yrow_base, Ystride, n0 + n, mode, Apack);
  }
}

// SSE2 (128-bit) micro-tiles, NR == 2: processes kGemmMR rows by 4 double
// lanes (two 2-lane vectors) at a time.
void GemmMicroTile_SSE2_F64(std::size_t mr, std::size_t nb, std::size_t K, double alpha,
                            double beta, const double *Bmat, std::size_t N, const double *Crow_base,
                            std::size_t Cstride, double *Yrow_base, std::size_t Ystride,
                            std::size_t n0, GemmAccumMode mode, const double *Apack) {
  const __m128d valpha = _mm_set1_pd(alpha);
  const __m128d vbeta = _mm_set1_pd(beta);
  const bool alpha_is_one = alpha == 1.0;
  const bool beta_is_one = beta == 1.0;
  std::size_t n = 0;
  for (; n + 4 <= nb; n += 4) {
    __m128d acc0[kGemmMR];
    __m128d acc1[kGemmMR];
    for (std::size_t r = 0; r < mr; ++r) {
      acc0[r] = _mm_setzero_pd();
      acc1[r] = _mm_setzero_pd();
    }
    for (std::size_t k = 0; k < K; ++k) {
      const double *Brow = Bmat + k * N + n0 + n;
      const __m128d vb0 = _mm_loadu_pd(Brow);
      const __m128d vb1 = _mm_loadu_pd(Brow + 2);
      for (std::size_t r = 0; r < mr; ++r) {
        const __m128d va = _mm_set1_pd(Apack[r * K + k]);
        acc0[r] = MulAdd(va, vb0, acc0[r]);
        acc1[r] = MulAdd(va, vb1, acc1[r]);
      }
    }
    for (std::size_t r = 0; r < mr; ++r) {
      double *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m128d res0 = alpha_is_one ? acc0[r] : _mm_mul_pd(valpha, acc0[r]);
      __m128d res1 = alpha_is_one ? acc1[r] : _mm_mul_pd(valpha, acc1[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const double *Crow = Crow_base + r * Cstride + n0 + n;
        const __m128d vc0 = _mm_loadu_pd(Crow);
        const __m128d vc1 = _mm_loadu_pd(Crow + 2);
        res0 = _mm_add_pd(res0, beta_is_one ? vc0 : _mm_mul_pd(vbeta, vc0));
        res1 = _mm_add_pd(res1, beta_is_one ? vc1 : _mm_mul_pd(vbeta, vc1));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res0 = _mm_add_pd(res0, _mm_loadu_pd(Yrow));
        res1 = _mm_add_pd(res1, _mm_loadu_pd(Yrow + 2));
      }
      _mm_storeu_pd(Yrow, res0);
      _mm_storeu_pd(Yrow + 2, res1);
    }
  }
  for (; n + 2 <= nb; n += 2) {
    __m128d acc[kGemmMR];
    for (std::size_t r = 0; r < mr; ++r) {
      acc[r] = _mm_setzero_pd();
    }
    for (std::size_t k = 0; k < K; ++k) {
      const __m128d vb = _mm_loadu_pd(Bmat + k * N + n0 + n);
      for (std::size_t r = 0; r < mr; ++r) {
        const __m128d va = _mm_set1_pd(Apack[r * K + k]);
        acc[r] = MulAdd(va, vb, acc[r]);
      }
    }
    for (std::size_t r = 0; r < mr; ++r) {
      double *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m128d res = alpha_is_one ? acc[r] : _mm_mul_pd(valpha, acc[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const __m128d vc = _mm_loadu_pd(Crow_base + r * Cstride + n0 + n);
        res = _mm_add_pd(res, beta_is_one ? vc : _mm_mul_pd(vbeta, vc));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res = _mm_add_pd(res, _mm_loadu_pd(Yrow));
      }
      _mm_storeu_pd(Yrow, res);
    }
  }
  if (n < nb) {
    GemmMicroTile_ScalarImpl<double>(mr, nb - n, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                     Yrow_base, Ystride, n0 + n, mode, Apack);
  }
}

#endif // ML_CPU_COMPUTE_X86

// Cache-blocking tile sizes, in elements. The output ``Y`` is processed as a
// grid of ``kGemmTileM x kGemmTileN`` tiles so that, within a column panel, the
// packed ``B`` panel is reused across the rows of a tile while it is still hot
// in cache. The values are a pragmatic default: a column panel of a few hundred
// elements keeps the reused ``B`` rows small, and a modest row block bounds the
// live ``Y`` tile.
//
// ``K`` is additionally blocked into ``kGemmTileK``-sized chunks
// (``GemmAccumMode`` stitches the partial per-chunk results back together).
// Without this, a full ``K x kGemmTileN`` ``B`` panel for a moderately large
// ``K`` (e.g. 4096 for a typical transformer hidden size) would be several
// MiB -- larger than most L2 caches -- so the "keep the B panel hot across the
// row block" reuse the tiling above is meant to provide would be defeated by
// cache eviction. Chunking ``K`` bounds every panel to
// ``kGemmTileK x kGemmTileN`` elements, which comfortably fits in L2 for both
// float32 and float64.
// Runtime-selected micro-tiles flavor for a given element type.
enum class GemmImplementation { kScalar, kSSE2, kAVX, kAVX2FMA, kAVX512, kNeon, kSve };

template <typename T> GemmImplementation SelectGemmImplementation() {
#if ML_CPU_COMPUTE_X86
  static const SimdLevel level = EffectiveGemmSimdLevel();
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (level >= SimdLevel::kAVX512) {
    return GemmImplementation::kAVX512;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (level >= SimdLevel::kAVX2 && CpuSupportsFma()) {
    return GemmImplementation::kAVX2FMA;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX
  if (level >= SimdLevel::kAVX) {
    return GemmImplementation::kAVX;
  }
#endif
  if (level >= SimdLevel::kSSE2) {
    return GemmImplementation::kSSE2;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON
  static const ArmGemmProfile arm_profile = DetectArmGemmProfile();
#ifdef ML_CPU_COMPUTE_HAVE_SVE
  if (arm_profile.kind == ArmGemmImplementation::kSve) {
    return GemmImplementation::kSve;
  }
#endif
  if (arm_profile.kind == ArmGemmImplementation::kNeon) {
    return GemmImplementation::kNeon;
  }
#endif
  return GemmImplementation::kScalar;
}

template <typename T> std::size_t GemmVectorLanes(GemmImplementation kind) {
  switch (kind) {
  case GemmImplementation::kAVX512:
    return 64 / sizeof(T);
  case GemmImplementation::kAVX2FMA:
  case GemmImplementation::kAVX:
    return 32 / sizeof(T);
  case GemmImplementation::kSSE2:
  case GemmImplementation::kNeon:
    return 16 / sizeof(T);
  case GemmImplementation::kSve:
    return DetectArmGemmProfile().vector_bytes / sizeof(T);
  case GemmImplementation::kScalar:
    return 1;
  }
  return 1;
}

template <typename T> std::size_t GemmRegisterRows(GemmImplementation kind) {
  if (kind == GemmImplementation::kAVX512) {
    if constexpr (std::is_same_v<T, double>) {
      return 6;
    }
    return detail::SelectGemmRegisterRows(SimdLevel::kAVX512, true);
  }
  if (kind == GemmImplementation::kAVX2FMA) {
    return detail::SelectGemmRegisterRows(SimdLevel::kAVX2, true);
  }
  if (kind == GemmImplementation::kNeon || kind == GemmImplementation::kSve) {
    return DetectArmGemmProfile().register_rows;
  }
  return kGemmMR;
}

// Dispatches the register-blocked micro-tiles matching ``kind`` for float32.
void GemmTileF32(GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t K,
                 float alpha, float beta, const float *Bmat, std::size_t N, const float *Crow_base,
                 std::size_t Cstride, float *Yrow_base, std::size_t Ystride, std::size_t n0,
                 GemmAccumMode mode, const float *Apack) {
#if ML_CPU_COMPUTE_X86
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (kind == GemmImplementation::kAVX512) {
    GemmMicroTile_AVX512_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                             Ystride, n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (kind == GemmImplementation::kAVX2FMA) {
    GemmMicroTile_AVX2FMA_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                              Ystride, n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX
  if (kind == GemmImplementation::kAVX && mr <= kGemmMR) {
    GemmMicroTile_AVX_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                          n0, mode, Apack);
    return;
  }
#endif
  if (kind == GemmImplementation::kSSE2 && mr <= kGemmMR) {
    GemmMicroTile_SSE2_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                           n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_SVE
  if (kind == GemmImplementation::kSve) {
    GemmMicroTile_SVE_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                          n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON
  if (kind == GemmImplementation::kNeon) {
    GemmMicroTile_NEON_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                           n0, mode, Apack);
    return;
  }
#endif
  GemmMicroTile_Scalar_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                           n0, mode, Apack);
}

// Dispatches the register-blocked micro-tiles matching ``kind`` for float64.
void GemmTileF64(GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t K,
                 double alpha, double beta, const double *Bmat, std::size_t N,
                 const double *Crow_base, std::size_t Cstride, double *Yrow_base,
                 std::size_t Ystride, std::size_t n0, GemmAccumMode mode, const double *Apack) {
#if ML_CPU_COMPUTE_X86
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (kind == GemmImplementation::kAVX512) {
    GemmMicroTile_AVX512_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                             Ystride, n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (kind == GemmImplementation::kAVX2FMA) {
    GemmMicroTile_AVX2FMA_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                              Ystride, n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX
  if (kind == GemmImplementation::kAVX && mr <= kGemmMR) {
    GemmMicroTile_AVX_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                          n0, mode, Apack);
    return;
  }
#endif
  if (kind == GemmImplementation::kSSE2 && mr <= kGemmMR) {
    GemmMicroTile_SSE2_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                           n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_SVE
  if (kind == GemmImplementation::kSve) {
    GemmMicroTile_SVE_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                          n0, mode, Apack);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON
  if (kind == GemmImplementation::kNeon) {
    GemmMicroTile_NEON_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                           n0, mode, Apack);
    return;
  }
#endif
  GemmMicroTile_Scalar_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride,
                           n0, mode, Apack);
}

// Packs one ``kc x nb`` block of ``B`` as a sequence of contiguous
// ``kc x column_block`` column micro-panels. Micro-panels are laid out at the
// nominal ``column_block`` pitch, so micro-panel starting at column ``j`` is at
// ``Bpack + j * kc`` even when the (last) micro-panel is narrower; the tile
// loops must locate it the same way. Each micro-panel stores ``k`` rows of
// ``jb`` contiguous elements, so the micro-tiles walks it sequentially and the whole slice stays
// cache-resident while the row tiles reuse it. Keeping one wide ``nb``-strided
// panel instead would make every ``k`` step jump by the panel width, which both
// defeats the hardware prefetcher and maps the rows of a micro-panel onto very
// few L1 sets once that width is a large power of two.
// Reads a FLOAT16 (``Bfloat == false``) or BFLOAT16 (``Bfloat == true``)
// element stored as a raw 16-bit pattern and converts it to ``float`` on
// access, so the packing loops materialize FP32 micro-panels directly from
// half-precision inputs without a separate full-tensor widening pass. Its size
// and alignment match ``std::uint16_t`` so a ``const std::uint16_t *`` input
// buffer can be viewed as ``const HalfSource *``.
template <bool Bfloat> struct HalfSource {
  std::uint16_t bits;
  operator float() const {
    return Bfloat ? detail::Bfloat16BitsToFloat(bits) : detail::Float16BitsToFloat(bits);
  }
};
using Float16Source = HalfSource<false>;
using BFloat16Source = HalfSource<true>;

// Reads a Float8 element stored as a raw one-byte pattern and decodes it to
// ``float`` on access (Roadmap PR09.5), so the packing loops materialize FP32
// micro-panels directly from Float8 inputs without a separate full-tensor
// conversion pass. ``Format`` selects the ONNX Float8 storage format. Its size
// and alignment match ``std::uint8_t`` so a ``const std::uint8_t *`` input
// buffer can be viewed as ``const Float8Source<Format> *``. The strided
// (transposed) gathers use this per-element decode while the contiguous packing
// copies use the exact 256-entry table gather in ``PackConvertContiguous``.
template <detail::Float8Format Format> struct Float8Source {
  std::uint8_t bits;
  operator float() const { return detail::Float8BitsToFloat(Format, bits); }
};

// The exact 256-entry decode table for ``Format``, built once on first use from
// the scalar decoder so the vectorized packing gather is bit-for-bit identical
// to the per-element decode.
template <detail::Float8Format Format> inline const float *Float8DecodeTable() {
  static const std::array<float, 256> table = detail::BuildFloat8DecodeTable(Format);
  return table.data();
}

// Widens a contiguous run of ``n`` source elements into the packed float panel.
// The generic template is a scalar per-element convert (a plain copy for the
// native FP32/FP64 paths). The FP16/BF16 overloads use the vectorized AVX2 F16C
// / shift conversion (or the NEON ``FCVTL`` / shift conversion on ARM) when the
// running CPU supports it -- which produces exactly the same float bits as the
// scalar decode -- and otherwise fall back to the scalar bit decode. Only the
// contiguous packing copies use this; the strided (transposed) gathers keep the
// per-element decode.
template <typename T, typename SrcT>
inline void PackConvertContiguous(const SrcT *src, T *dst, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<T>(src[i]);
  }
}

inline void PackConvertContiguous(const Float16Source *src, float *dst, std::size_t n) {
#ifdef ML_CPU_COMPUTE_HAVE_F16C
  // ``_mm256_cvtph_ps`` needs F16C and OS-enabled AVX state (both checked by
  // ``CpuSupportsF16C``); it does not require AVX2, which is an independent ISA
  // extension.
  static const bool use_f16c = CpuSupportsF16C();
  if (use_f16c) {
    GemmConvertFloat16ToFloat32_F16C(reinterpret_cast<const std::uint16_t *>(src), dst, n);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON_FP16
  // The NEON ``vcvt_f32_f16`` (``FCVTL``) conversion is baseline on the AArch64
  // targets that compile this translation unit, so no runtime gate is needed.
  GemmConvertFloat16ToFloat32_NEON(reinterpret_cast<const std::uint16_t *>(src), dst, n);
  return;
#endif
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<float>(src[i]);
  }
}

inline void PackConvertContiguous(const BFloat16Source *src, float *dst, std::size_t n) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
  if (use_avx2) {
    GemmConvertBFloat16ToFloat32_AVX2(reinterpret_cast<const std::uint16_t *>(src), dst, n);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON
  // BF16 -> FP32 widening is baseline NEON (zero-extend then 16-bit shift).
  GemmConvertBFloat16ToFloat32_NEON(reinterpret_cast<const std::uint16_t *>(src), dst, n);
  return;
#endif
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<float>(src[i]);
  }
}

// Decodes a contiguous run of ``n`` Float8 source elements into the packed
// float panel (Roadmap PR09.5). It gathers from the exact per-format decode
// table -- through the AVX2 ``vgatherdps`` helper when the running CPU supports
// AVX2, otherwise a scalar table lookup -- so the contiguous packing copies
// decode while packing with the same float bits as the per-element
// ``operator float`` used by the strided gathers.
template <detail::Float8Format Format>
inline void PackConvertContiguous(const Float8Source<Format> *src, float *dst, std::size_t n) {
  const float *table = Float8DecodeTable<Format>();
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
  if (use_avx2) {
    GemmDecodeFloat8ToFloat32_AVX2(table, reinterpret_cast<const std::uint8_t *>(src), dst, n);
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = table[reinterpret_cast<const std::uint8_t *>(src)[i]];
  }
}

// ``SrcT`` is the element type of the input matrices; it equals the packed type
// ``T`` for the native FP32/FP64 paths (a plain copy) and is a ``HalfSource``
// for the FP16/BF16 path, which converts to ``T`` element by element while
// packing. The packed panels themselves are always ``T`` (float or double).
template <typename T, typename SrcT = T>
void PackBMicroPanel(bool trans_b, const SrcT *B, std::size_t K, std::size_t N, std::size_t k0,
                     std::size_t kc, std::size_t n0, std::size_t nb, std::size_t j,
                     std::size_t column_block, T *Bpack) {
  const std::size_t jb = std::min(column_block, nb - j);
  T *dst = Bpack + j * kc;
  if (!trans_b) {
    for (std::size_t k = 0; k < kc; ++k) {
      const SrcT *src = B + (k0 + k) * N + n0 + j;
      T *out = dst + k * jb;
      PackConvertContiguous(src, out, jb);
    }
    return;
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if constexpr (std::is_same_v<T, double> && std::is_same_v<SrcT, double>) {
    static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
    if (use_avx2) {
      GemmPackTransposeFloat64_AVX2(B + (n0 + j) * K + k0, K, dst, kc, jb);
      return;
    }
  }
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
    static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
    if (use_avx2) {
      GemmPackTransposeFloat32_AVX2(B + (n0 + j) * K + k0, K, dst, kc, jb);
      return;
    }
  }
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, BFloat16Source>) {
    static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
    if (use_avx2) {
      GemmPackTransposeBFloat16ToFloat32_AVX2(
          reinterpret_cast<const std::uint16_t *>(B) + (n0 + j) * K + k0, K, dst, kc, jb);
      return;
    }
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_F16C
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, Float16Source>) {
    static const bool use_f16c = CpuSupportsF16C();
    if (use_f16c) {
      GemmPackTransposeFloat16ToFloat32_F16C(
          reinterpret_cast<const std::uint16_t *>(B) + (n0 + j) * K + k0, K, dst, kc, jb);
      return;
    }
  }
#endif
  for (std::size_t k = 0; k < kc; ++k) {
    for (std::size_t n = 0; n < jb; ++n) {
      dst[k * jb + n] = static_cast<T>(B[(n0 + j + n) * K + k0 + k]);
    }
  }
}

template <typename T, typename SrcT = T>
void PackBPanelWave(bool trans_b, const SrcT *B, std::size_t K, std::size_t N, std::size_t k0,
                    std::size_t kc, std::size_t first_panel, std::size_t wave_panels,
                    std::size_t panel_width, std::size_t column_block, std::size_t panel_capacity,
                    T *Bpack) {
  const std::size_t micro_panels_per_panel = (panel_width + column_block - 1) / column_block;
  const std::size_t task_count = wave_panels * micro_panels_per_panel;
  const auto pack = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t task = begin; task < end; ++task) {
      const std::size_t panel = static_cast<std::size_t>(task) / micro_panels_per_panel;
      const std::size_t micro_panel = static_cast<std::size_t>(task) % micro_panels_per_panel;
      const std::size_t n0 = (first_panel + panel) * panel_width;
      const std::size_t nb = std::min(panel_width, N - n0);
      const std::size_t j = micro_panel * column_block;
      if (j >= nb) {
        continue;
      }
      PackBMicroPanel(trans_b, B, K, N, k0, kc, n0, nb, j, column_block,
                      Bpack + panel * panel_capacity);
    }
  };
  // TODO: Retune this threshold on dedicated x86 and ARM hosts during the next
  // GEMM tuning pass. The smallest promising value preserves today's choice.
  constexpr std::size_t kMinParallelPackElements = 1U << 19;
  constexpr bool kSupportsParallelPacking = std::is_same_v<T, float> && std::is_same_v<SrcT, float>;
  const std::size_t first_column = first_panel * panel_width;
  const std::size_t remaining_columns = N - first_column;
  const std::size_t remaining_panels =
      remaining_columns / panel_width +
      static_cast<std::size_t>(remaining_columns % panel_width != 0);
  const std::size_t packed_columns =
      wave_panels == remaining_panels ? remaining_columns : wave_panels * panel_width;
  if (!kSupportsParallelPacking || kc * packed_columns < kMinParallelPackElements ||
      ExecutionInParallelRegion()) {
    pack(0, static_cast<std::int64_t>(task_count));
    return;
  }
  const double cost =
      static_cast<double>(kc) * static_cast<double>(std::min(column_block, panel_width));
  ExecuteRanges(static_cast<std::int64_t>(task_count), cost, pack);
}

template <typename T, typename SrcT = T>
void PackAPanel(bool trans_a, const SrcT *A, std::size_t M, std::size_t K, std::size_t m0,
                std::size_t mc, std::size_t k0, std::size_t kc, T *Apack) {
  if (trans_a) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
    if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
      static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
      if (use_avx2) {
        GemmPackTransposeFloat32_AVX2(A + k0 * M + m0, M, Apack, mc, kc);
        return;
      }
    }
    if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, BFloat16Source>) {
      static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
      if (use_avx2) {
        GemmPackTransposeBFloat16ToFloat32_AVX2(
            reinterpret_cast<const std::uint16_t *>(A) + k0 * M + m0, M, Apack, mc, kc);
        return;
      }
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_F16C
    if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, Float16Source>) {
      static const bool use_f16c = CpuSupportsF16C();
      if (use_f16c) {
        GemmPackTransposeFloat16ToFloat32_F16C(
            reinterpret_cast<const std::uint16_t *>(A) + k0 * M + m0, M, Apack, mc, kc);
        return;
      }
    }
#endif
  }
  for (std::size_t m = 0; m < mc; ++m) {
    T *dst = Apack + m * kc;
    if (trans_a) {
      for (std::size_t k = 0; k < kc; ++k) {
        dst[k] = static_cast<T>(A[(k0 + k) * M + m0 + m]);
      }
    } else {
      const SrcT *src = A + (m0 + m) * K + k0;
      PackConvertContiguous(src, dst, kc);
    }
  }
}

template <typename T>
void InitializeOutput(std::size_t M, std::size_t N, T beta, const T *C, T *Y) {
  const bool has_bias = C != nullptr && beta != T(0);
  ExecuteRanges(static_cast<std::int64_t>(M), static_cast<double>(N),
                [=](std::int64_t begin, std::int64_t end) {
                  for (std::int64_t m = begin; m < end; ++m) {
                    T *y = Y + static_cast<std::size_t>(m) * N;
                    if (has_bias) {
                      const T *c = C + static_cast<std::size_t>(m) * N;
                      for (std::size_t n = 0; n < N; ++n) {
                        y[n] = beta * c[n];
                      }
                    } else {
                      std::fill(y, y + N, T(0));
                    }
                  }
                });
}

template <typename T, typename TileFn>
void GemmDirect(std::size_t M, std::size_t N, std::size_t K, T alpha, const T *A, const T *B,
                T beta, const T *C, T *Y, GemmImplementation kind, TileFn tile,
                const GemmBlocking &blocking,
                std::size_t bias_stride = std::numeric_limits<std::size_t>::max(),
                GemmAccumMode bias_mode = GemmAccumMode::kInitBias) {
  const bool has_bias = C != nullptr && beta != T(0);
  const std::size_t c_stride =
      bias_stride == std::numeric_limits<std::size_t>::max() ? N : bias_stride;
  const std::size_t row_blocks = (M + blocking.mr - 1) / blocking.mr;
  const std::size_t column_panels = (N + blocking.nc - 1) / blocking.nc;
  const std::size_t task_count = row_blocks * column_panels;
  const double cost =
      static_cast<double>(K) * blocking.mr * blocking.nc / kGemmFmasPerParallelWorkUnit;
  const std::int64_t participants =
      ExecutionBlockCount(static_cast<std::int64_t>(task_count), cost);
  const ExecutionSchedule schedule{1, 1, participants};
  ExecuteRanges(participants, schedule, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t participant = begin; participant < end; ++participant) {
      const std::size_t first = task_count * static_cast<std::size_t>(participant) /
                                static_cast<std::size_t>(participants);
      const std::size_t last = task_count * static_cast<std::size_t>(participant + 1) /
                               static_cast<std::size_t>(participants);
      for (std::size_t index = first; index < last; ++index) {
        const std::size_t panel = index / row_blocks;
        const std::size_t block = index % row_blocks;
        const std::size_t m = block * blocking.mr;
        const std::size_t n0 = panel * blocking.nc;
        const std::size_t mr = std::min(blocking.mr, M - m);
        const std::size_t nb = std::min(blocking.nc, N - n0);
        tile(kind, mr, nb, K, alpha, beta, B, N, has_bias ? C + m * c_stride : nullptr, c_stride,
             Y + m * N, N, n0, has_bias ? bias_mode : GemmAccumMode::kInitZero, A + m * K);
      }
    }
  });
}

// Dot product of two ``K``-length sequences read with independent strides,
// accumulated through several partial sums so the compiler can vectorize the
// unit-stride case and extract instruction-level parallelism otherwise. The
// tail (``K`` not a multiple of the unroll factor) is summed exactly.
//
// ``SrcT`` is the element type of the input sequences; it equals the
// accumulator type ``T`` for the native FP32/FP64 paths and is a ``HalfSource``
// for the FP16/BF16 path, which converts each element to ``T`` on access so no
// full-tensor widening buffer is allocated. Accumulation always happens in the
// wider ``T`` (float or double).
template <typename T, typename SrcT = T>
T SkinnyDotProduct(const SrcT *a, std::size_t a_stride, const SrcT *b, std::size_t b_stride,
                   std::size_t K) {
  std::size_t k = 0;
  if (a_stride == 1 && b_stride == 1) {
    // Carry enough independent partial sums for the SLP vectorizer to fill
    // several full-width AVX accumulators (two 8-wide float or four 4-wide
    // double vectors) instead of a single 128-bit pack. On AVX2 this lifts the
    // unit-stride reduction -- the ``N == 1`` skinny-N and common inference
    // layouts -- from a four-lane SSE dot product to full-width vectors, which
    // is the dominant cost of the memory-streaming GEMV shapes.
    constexpr std::size_t kLanes = 16;
    T acc[kLanes] = {};
    for (; k + kLanes <= K; k += kLanes) {
      for (std::size_t lane = 0; lane < kLanes; ++lane) {
        acc[lane] += a[k + lane] * b[k + lane];
      }
    }
    T sum = T(0);
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
      sum += acc[lane];
    }
    for (; k < K; ++k) {
      sum += a[k] * b[k];
    }
    return sum;
  }
  // Strided reads cannot vectorize; keep four accumulators for instruction-level
  // parallelism without spilling.
  constexpr std::size_t kUnroll = 4;
  T acc0 = T(0);
  T acc1 = T(0);
  T acc2 = T(0);
  T acc3 = T(0);
  for (; k + kUnroll <= K; k += kUnroll) {
    acc0 += a[(k + 0) * a_stride] * b[(k + 0) * b_stride];
    acc1 += a[(k + 1) * a_stride] * b[(k + 1) * b_stride];
    acc2 += a[(k + 2) * a_stride] * b[(k + 2) * b_stride];
    acc3 += a[(k + 3) * a_stride] * b[(k + 3) * b_stride];
  }
  T acc = (acc0 + acc1) + (acc2 + acc3);
  for (; k < K; ++k) {
    acc += a[k * a_stride] * b[k * b_stride];
  }
  return acc;
}

template <typename T, typename SrcT = T>
void GemmSkinnyN(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K, T alpha,
                 const SrcT *A, const SrcT *B, T beta, const T *C, T *Y, GemmImplementation kind) {
  const bool has_bias = C != nullptr && beta != T(0);
  // ``A(m, k)`` and ``B(k, n)`` reduce to unit-stride reads for the common
  // inference layouts (non-transposed A and transposed weights, or ``N == 1``),
  // which lets ``SkinnyDotProduct`` vectorize over K instead of walking each
  // reduction with a serial dependency chain.
  const std::size_t a_stride = trans_a ? M : 1;
  const std::size_t b_stride = trans_b ? 1 : N;
  const auto execute = [&](std::int64_t begin, std::int64_t end) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
    if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
      if (!trans_a && N == 1 && K >= 64 && kind == GemmImplementation::kAVX512) {
        GemmSkinnyN1Range_AVX512_F32(K, alpha, A, B, beta, C, Y, static_cast<std::size_t>(begin),
                                     static_cast<std::size_t>(end));
        return;
      }
    } else if constexpr (std::is_same_v<T, double> && std::is_same_v<SrcT, double>) {
      if (!trans_a && N == 1 && K >= 256 && kind == GemmImplementation::kAVX512) {
        GemmSkinnyN1Range_AVX512_F64(K, alpha, A, B, beta, C, Y, static_cast<std::size_t>(begin),
                                     static_cast<std::size_t>(end));
        return;
      }
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
    if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
      if (!trans_a && !trans_b && N == 1 && K >= 32 && kind == GemmImplementation::kAVX2FMA) {
        GemmSkinnyN1Range_AVX2_F32(K, alpha, A, B, beta, C, Y, static_cast<std::size_t>(begin),
                                   static_cast<std::size_t>(end));
        return;
      }
      if (!trans_a && !trans_b && N > 1 && N <= 8 && K >= 32 &&
          kind == GemmImplementation::kAVX2FMA) {
        GemmSkinnyNRange_AVX2(N, K, alpha, A, B, beta, C, Y, static_cast<std::size_t>(begin),
                              static_cast<std::size_t>(end));
        return;
      }
    }
#else
    (void)kind;
#endif
    for (std::int64_t row = begin; row < end; ++row) {
      const std::size_t m = static_cast<std::size_t>(row);
      const SrcT *a_row = trans_a ? A + m : A + m * K;
      T *y_row = Y + m * N;
      const T *c_row = has_bias ? C + m * N : nullptr;
      for (std::size_t n = 0; n < N; ++n) {
        const SrcT *b_col = trans_b ? B + n * K : B + n;
        const T acc = SkinnyDotProduct<T>(a_row, a_stride, b_col, b_stride, K);
        y_row[n] = alpha * acc + (has_bias ? beta * c_row[n] : T(0));
      }
    }
  };
  constexpr std::size_t kLargeMatrixElements = 8 * 1024 * 1024;
  if (K != 0 && M >= kLargeMatrixElements / K) {
    constexpr std::int64_t kMaximumParticipants = 32;
    ExecuteRanges(static_cast<std::int64_t>(M), ExecutionSchedule{1, 1, kMaximumParticipants},
                  execute);
  } else {
    const double cost = static_cast<double>(N) * K / kGemmSkinnyNFmasPerParallelWorkUnit;
    ExecuteRanges(static_cast<std::int64_t>(M), cost, execute);
  }
}

// Dedicated GEMV / skinny-M routine. When ``M`` is small (a single example or a
// short batch), the multiplication is bound by streaming ``B`` rather than by
// register-blocked FMAs, so the register-tiled five-loop engine wastes work
// packing a nearly empty ``A`` panel. This routine instead streams each ``B``
// row ``B(k, n0:n0+nb)`` once per ``k`` and reuses it across the few output
// rows: for every ``k`` it broadcasts the scalar ``A(m, k)`` into an axpy over
// the output columns. That axpy is unit-stride for the common
// non-transposed-``B`` layout, so the compiler vectorizes over ``N`` -- the
// useful dimension when ``M`` is tiny. Accumulators for one column panel stay
// in a small ``M x nb`` buffer, and the ``alpha``/``beta`` epilogue is applied
// once per output element. Work is parallelized over ``N`` column panels.
template <typename T, typename SrcT = T>
void GemmSkinnyM(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K, T alpha,
                 const SrcT *A, const SrcT *B, T beta, const T *C, T *Y, GemmImplementation kind,
                 const GemmBlocking &blocking, detail::GemmScratch *arena = nullptr) {
  const bool has_bias = C != nullptr && beta != T(0);
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
    if (!trans_b && M == 1 && K != 0 && N >= 64 && kind == GemmImplementation::kAVX2FMA &&
        (!has_bias || C != Y)) {
      const std::size_t available_threads =
          static_cast<std::size_t>(std::max(ExecutionThreadCount(), std::int64_t{1}));

      // Stream up to 4 KiB of each B row without reducing available parallelism.
      // We choose a per-panel column count that is:
      //  - rounded down to a multiple of kColumnAlignment, and then
      //  - clamped to [kMinColumns, kMaxColumns].
      constexpr std::size_t kColumnAlignment = 64;
      constexpr std::size_t kMinColumns = 256;
      // 1024 float columns == 4 KiB of contiguous data.
      constexpr std::size_t kMaxColumns = 1024;

      const std::size_t base_columns = N / available_threads;
      const std::size_t rounded_columns = (base_columns / kColumnAlignment) * kColumnAlignment;
      const std::size_t columns = std::clamp(rounded_columns, kMinColumns, kMaxColumns);

      const std::size_t panels = (N + columns - 1) / columns;
      const std::size_t participants = std::min(panels, available_threads);
      std::atomic<std::size_t> next_panel{participants};
      const bool dynamic = ExecutionThreadCount() > 1 && !ExecutionInParallelRegion();
      if (!dynamic) {
        GemmSkinnyM1Range_AVX2_F32(N, K, alpha, A, B, beta, C, Y, 0, N);
        return;
      }
      const auto execute_panel = [&](std::size_t panel) {
        GemmSkinnyM1Range_AVX2_F32(N, K, alpha, A, B, beta, C, Y, panel * columns,
                                   std::min(N, (panel + 1) * columns));
      };
      ExecuteRanges(
          static_cast<std::int64_t>(participants), ExecutionSchedule{2, 1, ExecutionThreadCount()},
          [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t participant = begin; participant < end; ++participant) {
              execute_panel(static_cast<std::size_t>(participant));
            }
            for (std::size_t panel = next_panel.fetch_add(1, std::memory_order_relaxed);
                 panel < panels; panel = next_panel.fetch_add(1, std::memory_order_relaxed)) {
              execute_panel(panel);
            }
          });
      return;
    }
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
    const std::size_t register_panel = N <= 1024 ? 64 : 128;
    if (!trans_a && !trans_b && M == 1 && N % register_panel == 0 &&
        kind == GemmImplementation::kAVX512) {
      const std::size_t panel_count = N / register_panel;
      const ExecutionSchedule schedule{2, 1, ExecutionThreadCount()};
      ExecuteRanges(static_cast<std::int64_t>(panel_count), schedule,
                    [&](std::int64_t begin, std::int64_t end) {
                      for (std::int64_t panel = begin; panel < end; ++panel) {
                        const std::size_t n0 = static_cast<std::size_t>(panel) * register_panel;
                        if (register_panel == 64) {
                          GemmSkinnyM1Routine64_AVX512_F32(K, alpha, A, B, N, beta, C, Y, n0);
                        } else {
                          GemmSkinnyM1Routine128_AVX512_F32(K, alpha, A, B, N, beta, C, Y, n0);
                        }
                      }
                    });
      return;
    }
  }
#else
  (void)kind;
#endif
  // ``B(k, n)`` reduces to unit-stride column reads for the common inference
  // layout (non-transposed weights), which lets the axpy vectorize over N.
  const std::size_t b_col_stride = trans_b ? K : 1;
  const std::size_t b_row_stride = trans_b ? 1 : N;
  const std::size_t column_block = detail::SelectGemmColumnBlock(blocking, sizeof(T));
  const std::size_t nc = std::min(blocking.nc, 4 * column_block);
  const std::size_t panel_count = (N + nc - 1) / nc;
  const ExecutionSchedule schedule{2, 1, ExecutionThreadCount()};
  const auto total = GemmRangeTotal(panel_count);
  const auto slots = ExecutionBlockCount(total, schedule);
  const auto block = total / slots + (total % slots != 0);
  GemmCallbackScratch<T> scratch(static_cast<std::size_t>(slots),
                                 detail::GemmPackedAElements(M, nc), 0, 0, nullptr, arena);
  ExecuteRanges(
      static_cast<std::int64_t>(panel_count), schedule, [&](std::int64_t begin, std::int64_t end) {
        const GemmScratchPointer<T> acc{scratch.slice(static_cast<std::size_t>(begin / block)).a};
        for (std::int64_t panel = begin; panel < end; ++panel) {
          const std::size_t n0 = static_cast<std::size_t>(panel) * nc;
          const std::size_t nb = std::min(nc, N - n0);
          std::fill(acc.data(), acc.data() + M * nb, T(0));
          for (std::size_t k = 0; k < K; ++k) {
            const SrcT *b_row = B + k * b_row_stride + n0 * b_col_stride;
            for (std::size_t m = 0; m < M; ++m) {
              const T a_val = trans_a ? A[k * M + m] : A[m * K + k];
              T *acc_row = acc.data() + m * nb;
              for (std::size_t j = 0; j < nb; ++j) {
                acc_row[j] += a_val * b_row[j * b_col_stride];
              }
            }
          }
          for (std::size_t m = 0; m < M; ++m) {
            const T *acc_row = acc.data() + m * nb;
            T *y_row = Y + m * N + n0;
            const T *c_row = has_bias ? C + m * N + n0 : nullptr;
            for (std::size_t j = 0; j < nb; ++j) {
              y_row[j] = alpha * acc_row[j] + (has_bias ? beta * c_row[j] : T(0));
            }
          }
        }
      });
}

template <typename T, typename TileFn, typename SrcT = T>
void GemmFiveLoopRange(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                       std::size_t k_begin, std::size_t k_end, T alpha, const SrcT *A,
                       const SrcT *B, T beta, const T *C, T *Y, GemmImplementation kind,
                       TileFn tile, const GemmBlocking &blocking,
                       const GemmPackingScratch<T> *borrowed_scratch = nullptr,
                       detail::GemmScratch *arena = nullptr) {
  const bool has_bias = C != nullptr && beta != T(0);
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
    if (!trans_a && !trans_b && M == 32 && N == 32 && K >= 1024 &&
        kind == GemmImplementation::kAVX512) {
      const std::size_t kc = k_end - k_begin;
      const GemmAccumMode mode = has_bias ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero;
      for (std::size_t m0 = 0; m0 < M; m0 += blocking.mr) {
        const std::size_t mr = std::min(blocking.mr, M - m0);
        GemmMicroTile_AVX512_F32_StridedA(mr, N, kc, alpha, beta, B + k_begin * N, N,
                                          has_bias ? C + m0 * N : nullptr, N, Y + m0 * N, N, 0,
                                          mode, A + m0 * K + k_begin, K);
      }
      return;
    }
  }
  if constexpr (std::is_same_v<T, double> && std::is_same_v<SrcT, double>) {
    if (!trans_a && !trans_b && M == 32 && N == 32 && K >= 1024 &&
        kind == GemmImplementation::kAVX512) {
      const std::size_t kc = k_end - k_begin;
      const GemmAccumMode mode = has_bias ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero;
      for (std::size_t m0 = 0; m0 < M; m0 += blocking.mr) {
        const std::size_t mr = std::min(blocking.mr, M - m0);
        GemmMicroTile_AVX512_F64_StridedA(mr, N, kc, alpha, beta, B + k_begin * N, N,
                                          has_bias ? C + m0 * N : nullptr, N, Y + m0 * N, N, 0,
                                          mode, A + m0 * K + k_begin, K);
      }
      return;
    }
  }
#endif
  const std::size_t column_panels =
      N / blocking.nc + static_cast<std::size_t>(N % blocking.nc != 0);
  const std::size_t row_panels = M / blocking.mc + static_cast<std::size_t>(M % blocking.mc != 0);
  const std::size_t thread_count = static_cast<std::size_t>(ExecutionThreadCount());
  // Column micro-panels are the outer tile loop and row tiles the inner one, so
  // the contiguous ``kc x column_block`` micro-panel of B is reused from cache
  // by every row tile of the L2-resident packed A panel. The opposite order
  // streams the whole ``kc x nc`` B panel -- which is sized for L3 -- once per
  // row tile, and that traffic caps large-matrix throughput well below the
  // micro-tiles rate.
  const std::size_t column_block = detail::GemmPackedColumnBlock(
      blocking, sizeof(T), M, N, K, kind == GemmImplementation::kAVX512);
  const std::size_t panel_width = std::min(blocking.nc, N);
  const std::size_t micro_panels_per_panel =
      panel_width / column_block + static_cast<std::size_t>(panel_width % column_block != 0);
  const std::size_t tasks_per_panel =
      CheckedMultiply(row_panels, micro_panels_per_panel, "Gemm", "panel tasks");
  constexpr bool kCanFusePacking = std::is_same_v<T, SrcT>;
  constexpr bool kIsFloat32 = std::is_same_v<T, float> && std::is_same_v<SrcT, float>;
  const bool use_direct_b = kCanFusePacking && !trans_b && column_panels == 1 && N <= column_block;
  const bool avx2_half_packing =
      std::is_same_v<SrcT, Float16Source> && kind == GemmImplementation::kAVX2FMA;
  const bool fuse_task_packing =
      avx2_half_packing ||
      (kCanFusePacking && (row_panels <= 2 || (kIsFloat32 && thread_count > 1)));
  const std::size_t fused_micro_panels =
      N / column_block + static_cast<std::size_t>(N % column_block != 0);
  const std::size_t all_tasks =
      CheckedMultiply(row_panels, fused_micro_panels, "Gemm", "packing tasks");
  const bool fuse_task_grid =
      fuse_task_packing && (avx2_half_packing || fused_micro_panels >= 16 ||
                            (kIsFloat32 && thread_count > 1 && all_tasks >= 16));
  const std::size_t panels_per_wave =
      ExecutionInParallelRegion() ? 1
      : fuse_task_grid
          ? column_panels
          : std::min(column_panels,
                     std::max<std::size_t>(1, thread_count / tasks_per_panel +
                                                  (thread_count % tasks_per_panel != 0)));
  const std::size_t panel_capacity = detail::GemmPackedBElements(
      1, std::min(blocking.kc, k_end - k_begin), std::min(blocking.nc, N), column_block);
  const std::size_t row_capacity = std::min(blocking.mc, M);
  if (fuse_task_grid) {
    const std::size_t wave_micro_panels = fused_micro_panels;
    const std::size_t task_count = all_tasks;
    const std::size_t task_columns = std::min(column_block, N);
    const double cost = static_cast<double>(std::min(blocking.mc, M)) * task_columns *
                        (k_end - k_begin) / kGemmFmasPerParallelWorkUnit;
    // Large SMT pools oversubscribe compute-bound packed GEMM. Keep all
    // configured workers on smaller pools. Cache-bound rectangular projections
    // need fewer workers than large balanced GEMMs on high-thread-count servers.
    const bool high_thread_avx512 = kind == GemmImplementation::kAVX512 && thread_count >= 64;
    const std::size_t participant_limit =
        high_thread_avx512 && M <= 256 && N <= 128 && K >= 2048 ? thread_count / 8
        : high_thread_avx512 && M <= 256 && ((N >= 2048 && K <= 256) || (N <= 256 && K >= 1024))
            ? thread_count / 4
        : high_thread_avx512 ? thread_count / 2
                             : thread_count;
    const std::size_t requested_blocks = std::min<std::size_t>(
        static_cast<std::size_t>(ExecutionBlockCount(GemmRangeTotal(task_count), cost)),
        std::max<std::size_t>(1, participant_limit));
    const std::size_t equal_block_size =
        task_count / requested_blocks +
        static_cast<std::size_t>(task_count % requested_blocks != 0);
    const std::size_t equal_block_count =
        task_count / equal_block_size +
        static_cast<std::size_t>(task_count % equal_block_size != 0);
    const std::size_t participant_count =
        equal_block_count < requested_blocks ? requested_blocks : task_count;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
    const std::size_t max_kc = std::min(blocking.kc, k_end - k_begin);
    const bool use_strided_a =
        !trans_a && std::is_same_v<T, SrcT> && kind == GemmImplementation::kAVX512 &&
        (std::is_same_v<T, float> || (std::is_same_v<T, double> && max_kc == K));
#else
    constexpr bool use_strided_a = false;
    const std::size_t max_kc = std::min(blocking.kc, k_end - k_begin);
#endif
    const bool use_unpacked_a = use_strided_a || (kCanFusePacking && !trans_a && max_kc == K);
    const bool dynamic_tasks = kIsFloat32 && max_kc == k_end - k_begin && participant_count > 1 &&
                               !ExecutionInParallelRegion();
    std::atomic<std::size_t> next_task{participant_count};
    const std::int64_t range_total = GemmRangeTotal(participant_count);
    const GemmRangeSchedule ranges(range_total, cost * static_cast<double>(task_count) /
                                                    static_cast<double>(participant_count));
    GemmCallbackScratch<T> scratch(
        static_cast<std::size_t>(ranges.block_count),
        use_unpacked_a ? 0 : detail::GemmPackedAElements(row_capacity, max_kc),
        detail::GemmPackedBElements(1, max_kc, column_block), 0, borrowed_scratch, arena);

    ExecuteRanges(
        static_cast<std::int64_t>(participant_count), ranges.schedule(),
        [&](std::int64_t begin, std::int64_t end) {
          const auto buffers = scratch.slice(ranges.slot(begin));
          const GemmScratchPointer<T> apack{buffers.a};
          const GemmScratchPointer<T> micro_b{buffers.b};
          for (std::size_t k0 = k_begin; k0 < k_end; k0 += max_kc) {
            const std::size_t kc = std::min(max_kc, k_end - k0);
            const GemmAccumMode mode =
                k0 == k_begin ? (has_bias ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero)
                              : GemmAccumMode::kAccumulate;
            std::size_t packed_row_panel = row_panels;
            const auto run_task = [&](std::size_t task) {
              const std::size_t row_panel = task / wave_micro_panels;
              const std::size_t wave_micro_panel = task % wave_micro_panels;
              const std::size_t m0 = row_panel * blocking.mc;
              const std::size_t micro_n0 = wave_micro_panel * column_block;
              const std::size_t jb = std::min(column_block, N - micro_n0);
              const std::size_t mc = std::min(blocking.mc, M - m0);
              PackBMicroPanel(trans_b, B, K, N, k0, kc, micro_n0, jb, 0, column_block,
                              micro_b.data());
              if (!use_unpacked_a && packed_row_panel != row_panel) {
                PackAPanel(trans_a, A, M, K, m0, mc, k0, kc, apack.data());
                packed_row_panel = row_panel;
              }
              const T *packed_a =
                  use_unpacked_a ? reinterpret_cast<const T *>(A) + m0 * K + k0 : apack.data();
              for (std::size_t ir = 0; ir < mc; ir += blocking.mr) {
                const std::size_t mr = std::min(blocking.mr, mc - ir);
                if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                  if (use_strided_a) {
                    GemmMicroTile_AVX512_F32_StridedA(
                        mr, jb, kc, alpha, beta, micro_b.data(), jb,
                        has_bias ? C + (m0 + ir) * N + micro_n0 : nullptr, N,
                        Y + (m0 + ir) * N + micro_n0, N, 0, mode, packed_a + ir * K, K);
                    continue;
                  }
#endif
                }
                tile(kind, mr, jb, kc, alpha, beta, micro_b.data(), jb,
                     has_bias ? C + (m0 + ir) * N + micro_n0 : nullptr, N,
                     Y + (m0 + ir) * N + micro_n0, N, 0, mode, packed_a + ir * kc);
              }
            };
            if (dynamic_tasks) {
              for (std::int64_t participant = begin; participant < end; ++participant) {
                run_task(static_cast<std::size_t>(participant));
                for (std::size_t task = next_task.fetch_add(1, std::memory_order_relaxed);
                     task < task_count; task = next_task.fetch_add(1, std::memory_order_relaxed)) {
                  run_task(task);
                }
              }
              continue;
            }
            for (std::int64_t participant = begin; participant < end; ++participant) {
              const std::size_t participant_index = static_cast<std::size_t>(participant);
              const std::size_t tasks_per_participant = task_count / participant_count;
              const std::size_t extra_tasks = task_count % participant_count;
              const std::size_t first_task = participant_index * tasks_per_participant +
                                             std::min(participant_index, extra_tasks);
              const std::size_t last_task =
                  first_task + tasks_per_participant +
                  static_cast<std::size_t>(participant_index < extra_tasks);
              for (std::size_t task = first_task; task < last_task; ++task) {
                run_task(task);
              }
            }
          }
        });
    return;
  }

  const std::size_t max_kc = std::min(blocking.kc, k_end - k_begin);
  std::size_t scratch_slots = 1;
  bool needs_apack = false;
  bool needs_micro_b = false;
  bool needs_bpack = false;
  // Reserve every wave's maximum live storage before even the B packing pass
  // can dispatch. Later waves reuse the same slices, including shorter K tails.
  for (std::size_t k0 = k_begin; k0 < k_end; k0 += blocking.kc) {
    const std::size_t kc = std::min(blocking.kc, k_end - k0);
    needs_apack |= !(kCanFusePacking && !trans_a && kc == K);
    for (std::size_t first_panel = 0; first_panel < column_panels; first_panel += panels_per_wave) {
      const std::size_t wave_panels = std::min(panels_per_wave, column_panels - first_panel);
      const std::size_t wave_micro_panels =
          CheckedMultiply(wave_panels, micro_panels_per_panel, "Gemm", "wave micro panels");
      const std::size_t task_count =
          CheckedMultiply(row_panels, wave_micro_panels, "Gemm", "wave tasks");
      const std::size_t first_n = first_panel * blocking.nc;
      const double cost = static_cast<double>(row_capacity) * std::min(column_block, N - first_n) *
                          kc / kGemmFmasPerParallelWorkUnit;
      const std::size_t participants = GemmWaveParticipants(task_count, cost);
      const GemmRangeSchedule ranges(GemmRangeTotal(participants),
                                     cost * static_cast<double>(task_count) /
                                         static_cast<double>(participants));
      scratch_slots = std::max(scratch_slots, static_cast<std::size_t>(ranges.block_count));
      if (fuse_task_packing && wave_micro_panels >= 16) {
        needs_micro_b = true;
      } else {
        needs_bpack |= !use_direct_b;
      }
    }
  }
  GemmCallbackScratch<T> scratch(
      scratch_slots, needs_apack ? detail::GemmPackedAElements(row_capacity, max_kc) : 0,
      needs_micro_b ? detail::GemmPackedBElements(1, max_kc, column_block) : 0, 0, borrowed_scratch,
      arena);
  std::optional<AlignedBuffer<T>> bpack;
  if (needs_bpack) {
    bpack.emplace(detail::GemmPackedAElements(panels_per_wave, panel_capacity),
                  borrowed_scratch == nullptr ? nullptr : borrowed_scratch->panel_b, arena);
  }

  for (std::size_t k0 = k_begin; k0 < k_end; k0 += blocking.kc) {
    const std::size_t kc = std::min(blocking.kc, k_end - k0);
    const GemmAccumMode mode =
        k0 == k_begin ? (has_bias ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero)
                      : GemmAccumMode::kAccumulate;
    for (std::size_t first_panel = 0; first_panel < column_panels; first_panel += panels_per_wave) {
      const std::size_t wave_panels = std::min(panels_per_wave, column_panels - first_panel);
      const std::size_t wave_micro_panels = wave_panels * micro_panels_per_panel;
      const std::size_t task_count = row_panels * wave_micro_panels;
      const std::size_t first_n = first_panel * blocking.nc;
      const std::size_t task_columns = std::min(column_block, N - first_n);
      const double cost = static_cast<double>(std::min(blocking.mc, M)) * task_columns * kc /
                          kGemmFmasPerParallelWorkUnit;
      const std::size_t participant_count = GemmWaveParticipants(task_count, cost);

      const bool use_direct_a = kCanFusePacking && !trans_a && kc == K;
      const std::int64_t range_total = GemmRangeTotal(participant_count);
      const GemmRangeSchedule ranges(range_total, cost * static_cast<double>(task_count) /
                                                      static_cast<double>(participant_count));
      if (fuse_task_packing && wave_micro_panels >= 16) {
        ExecuteRanges(
            static_cast<std::int64_t>(participant_count), ranges.schedule(),
            [&](std::int64_t begin, std::int64_t end) {
              const auto buffers = scratch.slice(ranges.slot(begin));
              const GemmScratchPointer<T> apack{buffers.a};
              const GemmScratchPointer<T> micro_b{buffers.b};
              std::size_t packed_row_panel = row_panels;
              for (std::int64_t participant = begin; participant < end; ++participant) {
                const std::size_t participant_index = static_cast<std::size_t>(participant);
                const std::size_t tasks_per_participant = task_count / participant_count;
                const std::size_t extra_tasks = task_count % participant_count;
                const std::size_t first_task = participant_index * tasks_per_participant +
                                               std::min(participant_index, extra_tasks);
                const std::size_t last_task =
                    first_task + tasks_per_participant +
                    static_cast<std::size_t>(participant_index < extra_tasks);
                for (std::size_t task = first_task; task < last_task; ++task) {
                  const std::size_t row_panel = task / wave_micro_panels;
                  const std::size_t wave_micro_panel = task % wave_micro_panels;
                  const std::size_t wave_panel = wave_micro_panel / micro_panels_per_panel;
                  const std::size_t micro_panel = wave_micro_panel % micro_panels_per_panel;
                  const std::size_t m0 = row_panel * blocking.mc;
                  const std::size_t panel_n0 = (first_panel + wave_panel) * blocking.nc;
                  const std::size_t nb = std::min(blocking.nc, N - panel_n0);
                  const std::size_t jr = micro_panel * column_block;
                  if (jr >= nb) {
                    continue;
                  }
                  const std::size_t micro_n0 = panel_n0 + jr;
                  const std::size_t jb = std::min(column_block, nb - jr);
                  const std::size_t mc = std::min(blocking.mc, M - m0);
                  PackBMicroPanel(trans_b, B, K, N, k0, kc, micro_n0, jb, 0, column_block,
                                  micro_b.data());
                  if (!use_direct_a && packed_row_panel != row_panel) {
                    PackAPanel(trans_a, A, M, K, m0, mc, k0, kc, apack.data());
                    packed_row_panel = row_panel;
                  }
                  const T *packed_a =
                      use_direct_a ? reinterpret_cast<const T *>(A) + m0 * K + k0 : apack.data();
                  for (std::size_t ir = 0; ir < mc; ir += blocking.mr) {
                    const std::size_t mr = std::min(blocking.mr, mc - ir);
                    tile(kind, mr, jb, kc, alpha, beta, micro_b.data(), jb,
                         has_bias ? C + (m0 + ir) * N + micro_n0 : nullptr, N,
                         Y + (m0 + ir) * N + micro_n0, N, 0, mode, packed_a + ir * kc);
                  }
                }
              }
            });
        continue;
      }

      // A single non-transposed micro-panel already has the packed row stride.
      if (!use_direct_b) {
        PackBPanelWave(trans_b, B, K, N, k0, kc, first_panel, wave_panels, blocking.nc,
                       column_block, panel_capacity, bpack->data());
      }

      // Equal-size blocks can admit fewer workers when task_count is just above
      // the requested block count. Balanced intervals are used only in that case.
      ExecuteRanges(static_cast<std::int64_t>(participant_count), ranges.schedule(),
                    [&](std::int64_t begin, std::int64_t end) {
                      const GemmScratchPointer<T> apack{scratch.slice(ranges.slot(begin)).a};
                      std::size_t packed_row_panel = row_panels;
                      for (std::int64_t participant = begin; participant < end; ++participant) {
                        const std::size_t participant_index = static_cast<std::size_t>(participant);
                        const std::size_t tasks_per_participant = task_count / participant_count;
                        const std::size_t extra_tasks = task_count % participant_count;
                        const std::size_t first_task = participant_index * tasks_per_participant +
                                                       std::min(participant_index, extra_tasks);
                        const std::size_t last_task =
                            first_task + tasks_per_participant +
                            static_cast<std::size_t>(participant_index < extra_tasks);
                        for (std::size_t task = first_task; task < last_task; ++task) {
                          const std::size_t row_panel = task / wave_micro_panels;
                          const std::size_t wave_micro_panel = task % wave_micro_panels;
                          const std::size_t wave_panel = wave_micro_panel / micro_panels_per_panel;
                          const std::size_t micro_panel = wave_micro_panel % micro_panels_per_panel;
                          const std::size_t m0 = row_panel * blocking.mc;
                          const std::size_t n0 = (first_panel + wave_panel) * blocking.nc;
                          const std::size_t mc = std::min(blocking.mc, M - m0);
                          const std::size_t nb = std::min(blocking.nc, N - n0);
                          const std::size_t jr = micro_panel * column_block;
                          if (jr >= nb) {
                            continue;
                          }
                          if (!use_direct_a && packed_row_panel != row_panel) {
                            PackAPanel(trans_a, A, M, K, m0, mc, k0, kc, apack.data());
                            packed_row_panel = row_panel;
                          }
                          const T *packed_a = use_direct_a
                                                  ? reinterpret_cast<const T *>(A) + m0 * K + k0
                                                  : apack.data();
                          const T *panel_b = use_direct_b
                                                 ? reinterpret_cast<const T *>(B) + k0 * N
                                                 : bpack->data() + wave_panel * panel_capacity;
                          const std::size_t jb = std::min(column_block, nb - jr);
                          const T *micro_b = panel_b + jr * kc;
                          for (std::size_t ir = 0; ir < mc; ir += blocking.mr) {
                            const std::size_t mr = std::min(blocking.mr, mc - ir);
                            tile(kind, mr, jb, kc, alpha, beta, micro_b, jb,
                                 has_bias ? C + (m0 + ir) * N + n0 + jr : nullptr, N,
                                 Y + (m0 + ir) * N + n0 + jr, N, 0, mode, packed_a + ir * kc);
                          }
                        }
                      }
                    });
    }
  }
}

template <typename T, typename TileFn, typename SrcT = T>
void GemmFiveLoop(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K, T alpha,
                  const SrcT *A, const SrcT *B, T beta, const T *C, T *Y, GemmImplementation kind,
                  TileFn tile, const GemmBlocking &blocking, detail::GemmScratch *arena = nullptr) {
  GemmFiveLoopRange(trans_a, trans_b, M, N, K, 0, K, alpha, A, B, beta, C, Y, kind, tile, blocking,
                    static_cast<const GemmPackingScratch<T> *>(nullptr), arena);
}

template <typename T, typename TileFn, typename SrcT = T>
void GemmSplitK(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K, T alpha,
                const SrcT *A, const SrcT *B, T beta, const T *C, T *Y, GemmImplementation kind,
                TileFn tile, const GemmBlocking &blocking, detail::GemmScratch *arena = nullptr) {
  if constexpr (std::is_same_v<T, SrcT>) {
    if (!trans_a && !trans_b && M <= blocking.mr && N <= blocking.nr) {
      if (N == 2) {
        const bool has_bias = C != nullptr && beta != T(0);
        for (std::size_t m = 0; m < M; ++m) {
          T acc0 = T(0);
          T acc1 = T(0);
          for (std::size_t k = 0; k < K; ++k) {
            const T a = A[m * K + k];
            acc0 += a * B[k * 2];
            acc1 += a * B[k * 2 + 1];
          }
          Y[m * 2] = alpha * acc0 + (has_bias ? beta * C[m * 2] : T(0));
          Y[m * 2 + 1] = alpha * acc1 + (has_bias ? beta * C[m * 2 + 1] : T(0));
        }
        return;
      }
      GemmDirect(M, N, K, alpha, A, B, beta, C, Y, kind, tile, blocking);
      return;
    }
  }
  if (ExecutionInParallelRegion()) {
    GemmFiveLoop(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile, blocking, arena);
    return;
  }

  constexpr std::size_t target_fmas_per_participant =
      std::is_same_v<T, double> ? detail::kSplitKTargetFmasPerParticipant / 4
                                : detail::kSplitKTargetFmasPerParticipant;
  const std::size_t part_count = std::min<std::size_t>(
      detail::SelectGemmParticipantCount(M, N, K, static_cast<std::size_t>(ExecutionThreadCount()),
                                         target_fmas_per_participant),
      K / blocking.kc + static_cast<std::size_t>(K % blocking.kc != 0));
  if (part_count <= 1) {
    GemmFiveLoop(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile, blocking, arena);
    return;
  }

  // Every partition initializes its complete output on its first K chunk.
  const std::size_t output_count = CheckedMultiply(M, N, "Gemm", "split-K output elements");
  const std::int64_t output_total = GemmRangeTotal(output_count);
  AlignedBuffer<T> partials(
      CheckedMultiply(part_count, output_count, "Gemm", "split-K partial elements"));
  const double cost = static_cast<double>(M) * N * K /
                      (static_cast<double>(part_count) * kGemmFmasPerParallelWorkUnit);
  const std::int64_t range_total = GemmRangeTotal(part_count);
  const GemmRangeSchedule ranges(range_total, cost);
  const std::size_t max_kc =
      std::min(blocking.kc, K / part_count + static_cast<std::size_t>(K % part_count != 0));
  const std::size_t column_block = detail::GemmPackedColumnBlock(
      blocking, sizeof(T), M, N, K, kind == GemmImplementation::kAVX512);
  bool needs_packing = true;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if constexpr (std::is_same_v<T, SrcT>) {
    needs_packing =
        trans_a || trans_b || M != 32 || N != 32 || K < 1024 || kind != GemmImplementation::kAVX512;
  }
#endif
  GemmCallbackScratch<T> scratch(
      static_cast<std::size_t>(ranges.block_count),
      needs_packing ? detail::GemmPackedAElements(std::min(blocking.mc, M), max_kc) : 0,
      needs_packing ? detail::GemmPackedBElements(1, max_kc, column_block) : 0,
      needs_packing ? detail::GemmPackedBElements(1, max_kc, std::min(blocking.nc, N), column_block)
                    : 0);
  ExecuteRanges(range_total, ranges.schedule(), [&](std::int64_t begin, std::int64_t end) {
    const auto buffers = scratch.slice(ranges.slot(begin));
    for (std::int64_t part = begin; part < end; ++part) {
      const std::size_t p = static_cast<std::size_t>(part);
      const std::size_t k_begin = (K / part_count) * p + std::min(p, K % part_count);
      const std::size_t k_end =
          k_begin + K / part_count + static_cast<std::size_t>(p < K % part_count);
      GemmFiveLoopRange(trans_a, trans_b, M, N, K, k_begin, k_end, T(1), A, B, T(0),
                        static_cast<const T *>(nullptr), partials.data() + p * output_count, kind,
                        tile, blocking, &buffers);
    }
  });

  const bool has_bias = C != nullptr && beta != T(0);
  ExecuteRanges(output_total, static_cast<double>(part_count),
                [&](std::int64_t begin, std::int64_t end) {
                  for (std::int64_t offset = begin; offset < end; ++offset) {
                    const std::size_t index = static_cast<std::size_t>(offset);
                    T sum = T(0);
                    for (std::size_t part = 0; part < part_count; ++part) {
                      sum += partials.data()[part * M * N + index];
                    }
                    Y[index] = alpha * sum + (has_bias ? beta * C[index] : T(0));
                  }
                });
}

template <GemmAlgorithm Algorithm, typename T, typename TileFn, typename SrcT = T>
void GemmImpl(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K, T alpha,
              const SrcT *A, const SrcT *B, T beta, const T *C, T *Y, GemmImplementation kind,
              TileFn tile, const GemmBlocking &blocking,
              std::size_t bias_stride = std::numeric_limits<std::size_t>::max(),
              GemmAccumMode bias_mode = GemmAccumMode::kInitBias,
              detail::GemmScratch *arena = nullptr) {
  if (M == 0 || N == 0) {
    return;
  }
  if (K == 0) {
    InitializeOutput(M, N, beta, C, Y);
    return;
  }

  GemmBlocking runtime_blocking = blocking;
  if constexpr (std::is_same_v<T, float> && std::is_same_v<SrcT, float>) {
    if (kind == GemmImplementation::kAVX512 && runtime_blocking.mr == 24 && trans_b) {
      runtime_blocking.mr = 12;
    }
  }

  if constexpr (Algorithm == GemmAlgorithm::kDirect) {
    // The direct small-K path hands raw A/B pointers to the SIMD micro-tiles,
    // which only consumes packed ``T`` panels. For FP16/BF16 inputs (``SrcT !=
    // T``) that conversion happens while packing, so route them through the
    // five-loop engine, which materializes ``T`` panels from the typed source
    // without a full-tensor widening buffer.
    if constexpr (!std::is_same_v<SrcT, T>) {
      GemmFiveLoop(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile, runtime_blocking,
                   arena);
    } else if (trans_a || trans_b || K > 32) {
      GemmFiveLoop(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile, runtime_blocking,
                   arena);
    } else {
      GemmDirect(M, N, K, alpha, A, B, beta, C, Y, kind, tile, runtime_blocking, bias_stride,
                 bias_mode);
    }
  } else if constexpr (Algorithm == GemmAlgorithm::kSkinnyM) {
    if (M > runtime_blocking.mr) {
      GemmFiveLoop(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile, runtime_blocking,
                   arena);
    } else {
      GemmSkinnyM<T, SrcT>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind,
                           runtime_blocking, arena);
    }
  } else if constexpr (Algorithm == GemmAlgorithm::kSkinnyN) {
    GemmSkinnyN<T, SrcT>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind);
  } else if constexpr (Algorithm == GemmAlgorithm::kSplitK) {
    GemmSplitK<T, TileFn, SrcT>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile,
                                blocking, arena);
  } else {
    static_assert(Algorithm == GemmAlgorithm::kGeneral);
    if constexpr (std::is_same_v<T, SrcT>) {
      // Keeping a medium AVX-512 square unpacked avoids setup that is not
      // amortized until larger matrices while retaining the cache-blocked path
      // for wide projections and other ISAs.
      if (UsesUnpackedGeneral(trans_a, trans_b, M, N, K, sizeof(T),
                              kind == GemmImplementation::kAVX512)) {
        GemmDirect(M, N, K, alpha, A, B, beta, C, Y, kind, tile, runtime_blocking, bias_stride,
                   bias_mode);
        return;
      }
      if (trans_a && !trans_b && K <= 128) {
        AlignedBuffer<T> packed_a(detail::GemmPackedAElements(M, K), nullptr, arena);
        PackAPanel(true, A, M, K, 0, M, 0, K, packed_a.data());
        GemmDirect(M, N, K, alpha, packed_a.data(), B, beta, C, Y, kind, tile, runtime_blocking,
                   bias_stride, bias_mode);
        return;
      }
    }
    GemmFiveLoop(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, kind, tile, runtime_blocking,
                 arena);
  }
}

template <typename MicroTile>
void GemmHalfNativeGeneral(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                           const std::uint16_t *A, const std::uint16_t *B, float *Y,
                           MicroTile routine, std::size_t mr, const GemmBlocking *blocking,
                           detail::GemmScratch *arena) {
  if (M == 0 || N == 0) {
    return;
  }
  if (K == 0) {
    InitializeOutput(M, N, 0.0f, static_cast<const float *>(nullptr), Y);
    return;
  }

  const std::size_t mr_block = std::max<std::size_t>(1, mr);
  static const GemmImplementation default_kind = SelectGemmImplementation<float>();
  GemmBlocking selected =
      blocking == nullptr
          ? detail::SelectGemmBlocking(sizeof(std::uint16_t), GemmVectorLanes<float>(default_kind),
                                       mr_block)
          : *blocking;
  selected.mc = std::max(selected.mc, mr_block);
  selected.nc = std::max<std::size_t>(selected.nc, 1);
  selected.kc = std::max<std::size_t>(selected.kc, 1);

  const std::size_t column_panels = (N + selected.nc - 1) / selected.nc;
  const std::size_t row_panels = (M + selected.mc - 1) / selected.mc;
  const std::size_t thread_count = static_cast<std::size_t>(ExecutionThreadCount());
  const std::size_t panels_per_wave = std::min(
      column_panels, std::max<std::size_t>(1, (thread_count + row_panels - 1) / row_panels));
  const std::size_t panel_capacity =
      detail::GemmPackedBElements(1, std::min(selected.kc, K), std::min(selected.nc, N));
  const std::size_t row_capacity = std::min(selected.mc, M);
  const std::size_t scratch_slots =
      ExecutionInParallelRegion()
          ? 1
          : std::min(thread_count,
                     CheckedMultiply(row_panels, panels_per_wave, "Gemm", "native tasks"));
  GemmCallbackScratch<std::uint16_t> scratch(
      scratch_slots, detail::GemmPackedAElements(row_capacity, std::min(selected.kc, K)), 0, 0,
      nullptr, arena);
  AlignedBuffer<std::uint16_t> bpack(detail::GemmPackedAElements(panels_per_wave, panel_capacity),
                                     nullptr, arena);

  for (std::size_t k0 = 0; k0 < K; k0 += selected.kc) {
    const std::size_t kc = std::min(selected.kc, K - k0);
    const GemmAccumMode mode = k0 == 0 ? GemmAccumMode::kInitZero : GemmAccumMode::kAccumulate;
    for (std::size_t first_panel = 0; first_panel < column_panels; first_panel += panels_per_wave) {
      const std::size_t wave_panels = std::min(panels_per_wave, column_panels - first_panel);
      for (std::size_t panel = 0; panel < wave_panels; ++panel) {
        const std::size_t n0 = (first_panel + panel) * selected.nc;
        const std::size_t nb = std::min(selected.nc, N - n0);
        std::uint16_t *panel_b = bpack.data() + panel * panel_capacity;
        for (std::size_t k = 0; k < kc; ++k) {
          std::memcpy(panel_b + k * nb, B + (k0 + k) * N + n0, nb * sizeof(std::uint16_t));
        }
      }

      const std::size_t task_count = row_panels * wave_panels;
      const std::size_t first_n = first_panel * selected.nc;
      const std::size_t task_columns = std::min(selected.nc, N - first_n);
      const double cost = static_cast<double>(std::min(selected.mc, M)) * task_columns * kc /
                          kGemmFmasPerParallelWorkUnit;
      const GemmRangeSchedule ranges(GemmRangeTotal(task_count), cost);
      ExecuteRanges(static_cast<std::int64_t>(task_count), ranges.schedule(),
                    [&](std::int64_t begin, std::int64_t end) {
                      const GemmScratchPointer<std::uint16_t> apack{
                          scratch.slice(ranges.slot(begin)).a};
                      std::size_t packed_row_panel = row_panels;
                      for (std::int64_t task = begin; task < end; ++task) {
                        const std::size_t row_panel = static_cast<std::size_t>(task) / wave_panels;
                        const std::size_t wave_panel = static_cast<std::size_t>(task) % wave_panels;
                        const std::size_t m0 = row_panel * selected.mc;
                        const std::size_t n0 = (first_panel + wave_panel) * selected.nc;
                        const std::size_t mc = std::min(selected.mc, M - m0);
                        const std::size_t nb = std::min(selected.nc, N - n0);
                        if (packed_row_panel != row_panel) {
                          PackAPanel(trans_a, A, M, K, m0, mc, k0, kc, apack.data());
                          packed_row_panel = row_panel;
                        }
                        const std::uint16_t *panel_b = bpack.data() + wave_panel * panel_capacity;
                        for (std::size_t ir = 0; ir < mc; ir += mr_block) {
                          const std::size_t rows = std::min(mr_block, mc - ir);
                          routine(rows, nb, kc, alpha, 0.0f, panel_b, nb, nullptr, 0,
                                  Y + (m0 + ir) * N + n0, N, 0, mode, apack.data() + ir * kc);
                        }
                      }
                    });
    }
  }
}

bool HasBfloat16UnderflowRisk(const std::uint16_t *values, std::size_t count) {
  // Native BF16 dots force DAZ/FTZ. With both magnitudes >= 2^-56, the
  // products' 14 fractional bits keep even differences >= 2^-126.
  constexpr std::uint16_t minimum_safe_magnitude = 0x2380; // 2^-56.
  std::uint16_t found = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint16_t magnitude = values[i] & 0x7fff;
    found |= static_cast<std::uint16_t>((magnitude != 0) & (magnitude < minimum_safe_magnitude));
  }
  return found != 0;
}

} // namespace

namespace detail {

void *GemmScratch::Allocate(std::size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  const std::size_t padding = (64 - used % 64) % 64;
  if (data == nullptr || reinterpret_cast<std::uintptr_t>(data) % 64 != 0 || used > capacity ||
      padding > capacity - used || bytes > capacity - used - padding) {
    throw std::invalid_argument("Gemm: preallocated batch scratch is invalid or too small.");
  }
  void *result = data + used + padding;
  used += padding + bytes;
  return result;
}

std::size_t GemmBatchScratchBytes(std::size_t product_bytes) {
  if (product_bytes == 0) {
    return 0;
  }
  // Two live buffers can require one extra alignment gap for compact panels.
  const std::size_t padded = CheckedAdd(product_bytes, 63, "Gemm", "batch scratch alignment");
  return CheckedAdd(padded, (64 - padded % 64) % 64, "Gemm", "batch scratch stride");
}

std::size_t GemmPackedAElements(std::size_t rows, std::size_t k) {
  return CheckedMultiply(rows, k, "Gemm", "packed A elements");
}

std::size_t GemmPackedBElements(std::size_t panels, std::size_t k, std::size_t columns,
                                std::size_t alignment) {
  if (alignment == 0) {
    throw std::invalid_argument("Gemm: packed B alignment must be positive.");
  }
  if (panels == 0 || k == 0 || columns == 0) {
    return 0;
  }
  const std::size_t remainder = columns % alignment;
  const std::size_t padded =
      remainder == 0 ? columns : CheckedAdd(columns, alignment - remainder, "Gemm", "B padding");
  return CheckedMultiply(CheckedMultiply(panels, k, "Gemm", "B panels"), padded, "Gemm",
                         "packed B elements");
}

std::size_t GemmPackedColumnBlock(const GemmBlocking &blocking, std::size_t element_size,
                                  std::size_t m, std::size_t n, std::size_t k, bool avx512) {
  if (element_size == sizeof(double) && avx512 && m >= 512) {
    return std::min<std::size_t>(blocking.nc, 32);
  }
  if (element_size == sizeof(float) && blocking.nr == 32 && m <= 256 && n >= 512 && k >= 256) {
    return 16;
  }
  return SelectGemmColumnBlock(blocking, element_size);
}

std::size_t GemmProductScratchBytes(GemmAlgorithm algorithm, bool trans_a, bool trans_b,
                                    std::size_t m, std::size_t n, std::size_t k,
                                    const GemmBlocking &blocking, std::size_t element_size,
                                    std::size_t participants, bool half,
                                    const GemmBlocking *compact_blocking, bool is_bfloat16) {
  if (m == 0 || n == 0 || k == 0) {
    return 0;
  }
  const auto add = [](std::size_t a, std::size_t b) {
    return CheckedAdd(a, b, "Gemm", "scratch bytes");
  };
  const auto mul = [](std::size_t a, std::size_t b) {
    return CheckedMultiply(a, b, "Gemm", "scratch bytes");
  };
  const auto ceil_div = [](std::size_t a, std::size_t b) {
    return a / b + static_cast<std::size_t>(a % b != 0);
  };
  const auto aligned_elements = [&](std::size_t count, std::size_t bytes) {
    const std::size_t lanes = 64 / bytes;
    return add(count, (lanes - count % lanes) % lanes);
  };
  participants = std::max<std::size_t>(1, participants);
  if (algorithm == GemmAlgorithm::kSkinnyN) {
    // The AVX-512FP16 N=1 routine widens just the single B column.
    return half && !trans_a && n == 1 ? mul(k, sizeof(float)) : 0;
  }
  if (algorithm == GemmAlgorithm::kSkinnyM && m <= blocking.mr) {
    const std::size_t columns =
        std::min(blocking.nc, 4 * SelectGemmColumnBlock(blocking, element_size));
    return mul(mul(aligned_elements(GemmPackedAElements(m, columns), element_size),
                   std::min(participants, ceil_div(n, columns))),
               element_size);
  }
  if (!half &&
      ((!trans_a && !trans_b && algorithm == GemmAlgorithm::kDirect && k <= 32) ||
       (algorithm == GemmAlgorithm::kGeneral &&
        UsesUnpackedGeneral(trans_a, trans_b, m, n, k, element_size,
                            SelectGemmImplementation<float>() == GemmImplementation::kAVX512)))) {
    return 0;
  }
  if (!half && algorithm == GemmAlgorithm::kGeneral && trans_a && !trans_b && k <= 128) {
    return mul(GemmPackedAElements(m, k), element_size);
  }

  const auto packing = [&](const GemmBlocking &profile, std::size_t bytes, bool compact,
                           std::size_t workers, std::size_t thread_budget) {
    // Runtime task constraining may coalesce one row panel by at most MR.
    const std::size_t base_mc = std::min(m, std::max(profile.mc, compact ? std::size_t{16} : 0));
    const std::size_t mc = profile.mr >= m - base_mc ? m : base_mc + profile.mr;
    const std::size_t kc = std::min(k, profile.kc);
    const auto kind = bytes == sizeof(double) ? SelectGemmImplementation<double>()
                                              : SelectGemmImplementation<float>();
    std::size_t column_block = SelectGemmColumnBlock(profile, bytes);
    if (!compact) {
      column_block =
          GemmPackedColumnBlock(profile, bytes, m, n, k, kind == GemmImplementation::kAVX512);
    }
    const std::size_t row_panels = ceil_div(m, mc);
    const std::size_t waves =
        std::min(ceil_div(n, profile.nc), ceil_div(thread_budget, row_panels));
    const std::size_t shared =
        GemmPackedBElements(waves, kc, std::min(n, profile.nc), compact ? 1 : column_block);
    const std::size_t a = aligned_elements(GemmPackedAElements(mc, kc), bytes);
    if (compact) {
      const std::size_t tasks = mul(ceil_div(m, std::max<std::size_t>(1, profile.mr)), waves);
      return mul(add(shared, mul(std::min(workers, tasks), a)), bytes);
    }
    const std::size_t micro = aligned_elements(GemmPackedBElements(1, kc, column_block), bytes);
    const bool native_float = !half && bytes == sizeof(float);
    const bool avx2_half_packing = half && !is_bfloat16 && kind == GemmImplementation::kAVX2FMA;
    const std::size_t fused = mul(workers, add(a, micro));
    if (avx2_half_packing) {
      // This converting path always uses the task grid, never a shared B wave.
      return mul(fused, bytes);
    }
    if (!half && ceil_div(n, column_block) >= 16) {
      if (profile.mc >= profile.mr && m <= 2 * profile.mr) {
        return mul(fused, bytes);
      }
      if (native_float) {
        // Every multithreaded wide FP32 grid fuses packing. Only serial
        // execution can own a shared wave instead.
        const std::size_t serial_shared =
            GemmPackedBElements(1, kc, std::min(n, profile.nc), column_block);
        return mul(std::max(fused, add(serial_shared, a)), bytes);
      }
    }
    // A shared wave can remain alive across later fused micro-panel waves.
    // Compact converting sources cannot fuse task packing (except FP16/AVX2 above).
    return mul(add(shared, mul(workers, half ? a : add(a, micro))), bytes);
  };
  std::size_t result = packing(blocking, element_size, false, participants, participants);
  if (half && compact_blocking != nullptr &&
      (algorithm == GemmAlgorithm::kGeneral || algorithm == GemmAlgorithm::kDirect) && !trans_b) {
    result = std::max(result, packing(*compact_blocking, sizeof(std::uint16_t), true, participants,
                                      participants));
  }
  if (algorithm == GemmAlgorithm::kSplitK) {
    const std::size_t parts = std::min(participants, ceil_div(k, blocking.kc));
    if (parts > 1) {
      // Split-K reserves all serial inner packing buffers before dispatch. One
      // callback can process several partitions, reusing its single slice.
      const auto kind = element_size == sizeof(double) ? SelectGemmImplementation<double>()
                                                       : SelectGemmImplementation<float>();
      const std::size_t column_block = GemmPackedColumnBlock(blocking, element_size, m, n, k,
                                                             kind == GemmImplementation::kAVX512);
      const std::size_t kc = std::min(blocking.kc, ceil_div(k, parts));
      const std::size_t base_mc = std::min(m, blocking.mc);
      const std::size_t mc = blocking.mr >= m - base_mc ? m : base_mc + blocking.mr;
      const std::size_t a = aligned_elements(GemmPackedAElements(mc, kc), element_size);
      const std::size_t micro =
          aligned_elements(GemmPackedBElements(1, kc, column_block), element_size);
      const std::size_t panel = aligned_elements(
          GemmPackedBElements(1, kc, std::min(blocking.nc, n), column_block), element_size);
      result = std::max(result, add(mul(mul(mul(parts, m), n), element_size),
                                    mul(mul(parts, add(add(a, micro), panel)), element_size)));
    }
  }
  return result;
}

namespace {

std::size_t WideWeightElementCount(std::size_t n, std::size_t k, const float *b) {
  if (n % 16 != 0) {
    throw std::invalid_argument("PackGemmWideB: N must be a multiple of 16.");
  }
  const std::size_t elements = CheckedMultiply(n, k, "PackGemmWideB", "weight elements");
  CheckedByteSize(elements, sizeof(float), "PackGemmWideB", "weight storage");
  if (elements != 0 && b == nullptr) {
    throw std::invalid_argument("PackGemmWideB: nonempty source must not be null.");
  }
  return elements;
}

} // namespace

std::vector<float> PackGemmWideB(std::size_t n, std::size_t k, const float *b) {
  std::vector<float> packed(WideWeightElementCount(n, k, b));
  PackGemmWideB(n, k, b, packed.data());
  return packed;
}

void PackGemmWideB(std::size_t n, std::size_t k, const float *b, float *packed) {
  if (WideWeightElementCount(n, k, b) == 0) {
    return;
  }
  if (packed == nullptr) {
    throw std::invalid_argument("PackGemmWideB: nonempty destination must not be null.");
  }
  constexpr std::size_t width = 16;
  for (std::size_t col = 0; col < n; col += width) {
    float *panel = packed + col * k;
    for (std::size_t depth = 0; depth < k; ++depth) {
      std::copy_n(b + depth * n + col, width, panel + depth * width);
    }
  }
}

void GemmWidePreparedB(std::size_t m, std::size_t n, std::size_t k, float alpha, const float *a,
                       const float *packed_b, float beta, const float *c, float *y,
                       std::size_t mr) {
  constexpr std::size_t width = 16;
  if (n % width != 0 || mr == 0) {
    throw std::invalid_argument("GemmWidePreparedB: N must be a multiple of 16 and MR positive.");
  }
  if (m == 0 || n == 0) {
    return;
  }
  const std::size_t elements = CheckedMultiply(m, n, "GemmWidePreparedB", "output elements");
  CheckedByteSize(elements, sizeof(float), "GemmWidePreparedB", "output storage");
  CheckedByteSize(CheckedMultiply(m, k, "GemmWidePreparedB", "A elements"), sizeof(float),
                  "GemmWidePreparedB", "A storage");
  CheckedByteSize(CheckedMultiply(n, k, "GemmWidePreparedB", "B elements"), sizeof(float),
                  "GemmWidePreparedB", "B storage");
  if (y == nullptr || (k != 0 && (a == nullptr || packed_b == nullptr))) {
    throw std::invalid_argument("GemmWidePreparedB: nonempty buffers must not be null.");
  }
  if (k == 0) {
    for (std::size_t index = 0; index < elements; ++index) {
      float value = alpha * 0.0f;
      if (c != nullptr && beta != 0.0f) {
        value += beta * c[index];
      }
      y[index] = value;
    }
    return;
  }
  static const GemmImplementation kind = SelectGemmImplementation<float>();
  const GemmAccumMode mode =
      c != nullptr && beta != 0.0f ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero;
  ExecuteRanges(static_cast<std::int64_t>(n / width),
                static_cast<double>(m) * width * k / kGemmFmasPerParallelWorkUnit,
                [&](std::int64_t begin, std::int64_t end) {
                  for (std::size_t panel = static_cast<std::size_t>(begin);
                       panel < static_cast<std::size_t>(end); ++panel) {
                    const std::size_t col = panel * width;
                    const float *b = packed_b + col * k;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                    if (kind == GemmImplementation::kAVX512 && mr == 12 && m >= 12 &&
                        panel + 1 < static_cast<std::size_t>(end)) {
                      GemmMicroTile_AVX512_F32_Paired16(m, k, alpha, beta, b,
                                                        c == nullptr ? nullptr : c + col, n,
                                                        y + col, n, mode, a);
                      ++panel;
                      continue;
                    }
#endif
                    for (std::size_t row = 0; row < m; row += mr) {
                      const std::size_t rows = std::min(mr, m - row);
                      GemmTileF32(kind, rows, width, k, alpha, beta, b, width,
                                  c == nullptr ? nullptr : c + row * n + col, n, y + row * n + col,
                                  n, 0, mode, a + row * k);
                    }
                  }
                });
}

namespace {

constexpr std::size_t kPreparedBDepthBlock = kGemmTileK;

std::size_t CeilDivide(std::size_t value, std::size_t divisor) {
  return value / divisor + static_cast<std::size_t>(value % divisor != 0);
}

void PreparedTile(GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t K,
                  float alpha, float beta, const float *Bmat, std::size_t N, const float *Crow,
                  std::size_t Cstride, float *Yrow, std::size_t Ystride, GemmAccumMode mode,
                  const float *Apack) {
  GemmTileF32(kind, mr, nb, K, alpha, beta, Bmat, N, Crow, Cstride, Yrow, Ystride, 0, mode, Apack);
}

void PreparedTile(GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t K,
                  double alpha, double beta, const double *Bmat, std::size_t N, const double *Crow,
                  std::size_t Cstride, double *Yrow, std::size_t Ystride, GemmAccumMode mode,
                  const double *Apack) {
  GemmTileF64(kind, mr, nb, K, alpha, beta, Bmat, N, Crow, Cstride, Yrow, Ystride, 0, mode, Apack);
}

#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
void PreparedTile(GemmImplementation, std::size_t mr, std::size_t nb, std::size_t k, float alpha,
                  float beta, const std::uint16_t *b, std::size_t b_stride, const float *c,
                  std::size_t c_stride, float *y, std::size_t y_stride, GemmAccumMode mode,
                  const float *a) {
  GemmMicroTile_AVX2F16CPreparedF32(mr, nb, k, alpha, beta, b, b_stride, c, c_stride, y, y_stride,
                                    mode, a);
}

#endif

template <typename T> std::size_t PreparedRowBlock(std::size_t mr) {
  // Keeps one row block of a K chunk near 240 KiB so it stays in L2 across panels.
  const std::size_t rows = 240 * 1024 / (kPreparedBDepthBlock * sizeof(T));
  return std::max(mr, rows / mr * mr);
}

template <typename T, typename Source>
void PackPreparedBImpl(bool trans_b, std::size_t n, std::size_t k, const Source *b, T *packed) {
  const std::size_t elements = GemmPreparedBElements<T>(n, k);
  if (elements == 0) {
    return;
  }
  if (b == nullptr || packed == nullptr) {
    throw std::invalid_argument("PackGemmPreparedB: nonempty buffers must not be null.");
  }
  constexpr std::size_t width = GemmPreparedBPanelWidth<T>();
  const std::size_t panels = CeilDivide(n, width);
  ExecuteRanges(
      static_cast<std::int64_t>(panels), static_cast<double>(width * k),
      [&](std::int64_t begin, std::int64_t end) {
        for (std::size_t panel = static_cast<std::size_t>(begin);
             panel < static_cast<std::size_t>(end); ++panel) {
          const std::size_t col = panel * width;
          const std::size_t cols = std::min(width, n - col);
          T *destination = packed + col * k;
          if (cols < width) {
            std::fill(destination, destination + width * k, T(0));
          }
          if (trans_b) {
            for (std::size_t j = 0; j < cols; ++j) {
              const Source *source = b + (col + j) * k;
              for (std::size_t depth = 0; depth < k; ++depth) {
                if constexpr (std::is_same_v<T, std::uint16_t> &&
                              std::is_same_v<Source, Float16Source>) {
                  destination[depth * width + j] = source[depth].bits;
                } else if constexpr (std::is_same_v<T, std::uint16_t>) {
                  destination[depth * width + j] = FloatToFloat16Bits(source[depth]);
                } else {
                  destination[depth * width + j] = static_cast<T>(source[depth]);
                }
              }
            }
          } else {
            for (std::size_t depth = 0; depth < k; ++depth) {
              if constexpr (std::is_same_v<T, std::uint16_t> &&
                            std::is_same_v<Source, Float16Source>) {
                std::memcpy(destination + depth * width, b + depth * n + col, cols * sizeof(T));
              } else
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
                  if constexpr (std::is_same_v<T, std::uint16_t>) {
                GemmConvertFloat32ToFloat16_F16C(b + depth * n + col, destination + depth * width,
                                                 cols);
              } else
#endif
                PackConvertContiguous(b + depth * n + col, destination + depth * width, cols);
            }
          }
        }
      });
}

// Rewrites each row tile of A as consecutive mr x kc chunks so every micro-tile reads
// a contiguous panel whose row stride equals its K chunk.
template <typename T, typename Source>
void PackPreparedA(std::size_t m, std::size_t k, std::size_t mr, const Source *a, T *packed) {
  const std::size_t tiles = CeilDivide(m, mr);
  ExecuteRanges(static_cast<std::int64_t>(tiles), static_cast<double>(mr * k),
                [&](std::int64_t begin, std::int64_t end) {
                  for (std::size_t tile = static_cast<std::size_t>(begin);
                       tile < static_cast<std::size_t>(end); ++tile) {
                    const std::size_t row = tile * mr;
                    const std::size_t rows = std::min(mr, m - row);
                    for (std::size_t depth = 0; depth < k; depth += kPreparedBDepthBlock) {
                      const std::size_t length = std::min(kPreparedBDepthBlock, k - depth);
                      T *destination = packed + row * k + rows * depth;
                      for (std::size_t r = 0; r < rows; ++r) {
                        PackConvertContiguous(a + (row + r) * k + depth, destination + r * length,
                                              length);
                      }
                    }
                  }
                });
}

template <typename T, typename Weight, typename Output>
void ValidatePreparedB(std::size_t m, std::size_t n, std::size_t k, const void *a,
                       const Weight *packed_b, const GemmPreparedBBias<T> &bias, const Output *y,
                       std::size_t source_size) {
  CheckedByteSize(CheckedMultiply(m, n, "GemmPreparedB", "output elements"), sizeof(Output),
                  "GemmPreparedB", "output storage");
  CheckedByteSize(CheckedMultiply(m, k, "GemmPreparedB", "A elements"), source_size,
                  "GemmPreparedB", "A storage");
  GemmPreparedBElements<Weight>(n, k);
  if (m == 0 || n == 0) {
    return;
  }
  if (y == nullptr || (k != 0 && (a == nullptr || packed_b == nullptr))) {
    throw std::invalid_argument("GemmPreparedB: nonempty buffers must not be null.");
  }
  if (bias.layout != GemmBroadcast::kNone && bias.beta != T(0) && bias.data == nullptr) {
    throw std::invalid_argument("GemmPreparedB: bias must not be null.");
  }
}

template <typename T, typename Source, typename Weight>
void GemmPreparedBImpl(std::size_t m, std::size_t n, std::size_t k, T alpha, const Source *a,
                       const Weight *packed_b, const GemmPreparedBBias<T> &bias, T *y,
                       T *a_workspace) {
  ValidatePreparedB<T>(m, n, k, a, packed_b, bias, y, sizeof(Source));
  if (m == 0 || n == 0) {
    return;
  }
  const bool has_bias =
      bias.layout != GemmBroadcast::kNone && bias.data != nullptr && bias.beta != T(0);
  GemmEpilogue<T> epilogue;
  if (has_bias) {
    epilogue.bias = bias.data;
    epilogue.bias_layout = bias.layout;
    epilogue.beta = bias.beta;
  }
  if (k == 0) {
    std::fill(y, y + m * n, alpha * T(0));
    ApplyGemmEpilogue(m, n, epilogue, y);
    return;
  }
  constexpr bool convert_a = !std::is_same_v<T, Source>;
  if (GemmPreparedBWorkspaceElements(m, k, convert_a) != 0 && a_workspace == nullptr) {
    throw std::invalid_argument("GemmPreparedB: A workspace must not be null.");
  }

  static const GemmImplementation kind = SelectGemmImplementation<T>();
  const std::size_t mr = GemmRegisterRows<T>(kind);
  constexpr std::size_t width = GemmPreparedBPanelWidth<Weight>();
  const std::size_t panels = CeilDivide(n, width);
  const std::size_t chunks = CeilDivide(k, kPreparedBDepthBlock);
  const T *a_panels = nullptr;
  if (convert_a || chunks > 1) {
    PackPreparedA(m, k, mr, a, a_workspace);
    a_panels = a_workspace;
  } else {
    if constexpr (!convert_a) {
      a_panels = a;
    }
  }

  // Every micro-tile fuses row and matrix biases; column-broadcast modes are not
  // implemented by all ISA tiles, so scalar and column biases use a final epilogue.
  const bool fused_bias =
      has_bias && (bias.layout == GemmBroadcast::kRow || bias.layout == GemmBroadcast::kMatrix);
  const GemmAccumMode first_mode = fused_bias ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero;
  const auto bias_view = [&](std::size_t row,
                             std::size_t col) -> std::pair<const T *, std::size_t> {
    if (!fused_bias) {
      return {nullptr, 0};
    }
    if (bias.layout == GemmBroadcast::kRow) {
      return {bias.data + col, 0};
    }
    return {bias.data + row * n + col, n};
  };

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if constexpr (std::is_same_v<T, float>) {
    constexpr bool compact = std::is_same_v<Weight, std::uint16_t>;
    if (m == 1 &&
        (compact || (std::is_same_v<Source, float> && HasGemmPreparedBRowFloat32(n, k)))) {
      // A single row needs no tile packing: a_panels is A or its FP32 widening.
      const float *row = a_panels;
      const double panel_elements = static_cast<double>(width) * k;
      const ExecutionWorkCost cost{panel_elements * sizeof(Weight) + k * sizeof(float),
                                   width * sizeof(float), panel_elements / 4.0};
      const ExecutionSchedule fallback{1, 1, ExecutionThreadCount()};
      const auto run_range = [&](std::int64_t begin, std::int64_t end) {
        GemmPreparedBRowRange_AVX2_F32(n, k, alpha, row, packed_b, bias.beta,
                                       fused_bias ? bias.data : nullptr, y, begin, end);
      };
      const std::int64_t total = GemmRangeTotal(panels);
      if (compact && n <= 1024) {
        ExecuteRanges(total, panel_elements / 8.0, 1, run_range);
      } else {
        const std::int64_t multiple = compact ? 1 : kGemmPreparedBRowPanelsAVX2;
        const std::int64_t participants =
            ExecutionCostedBlockCount(total, cost, fallback, multiple);
        // About four claims per participant balance heterogeneous cores without
        // splitting B rows into cache-unfriendly fragments.
        const std::int64_t claims = 4 * std::max<std::int64_t>(participants, 1);
        const std::int64_t chunk =
            ((total + claims - 1) / claims + multiple - 1) / multiple * multiple;
        ExecuteDynamicRanges(total, participants, chunk, run_range);
      }
      if (has_bias && !fused_bias) {
        ApplyGemmEpilogue(m, n, epilogue, y);
      }
      return;
    }
  }
#endif

  // Work items are row blocks by panel groups. A group spans up to 256 output columns so
  // each row tile stores contiguous rows instead of 64-byte strips spread across pages.
  const std::size_t threads =
      static_cast<std::size_t>(std::max<std::int64_t>(ExecutionThreadCount(), 1));
  const std::size_t target_items = threads > 1 ? 8 * threads : 1;
  // Equal row blocks keep the static per-worker ranges balanced.
  const auto balanced_rows = [&](std::size_t limit) {
    const std::size_t blocks = CeilDivide(m, std::max(limit, mr));
    return std::min(m, CeilDivide(CeilDivide(m, blocks), mr) * mr);
  };
  std::size_t row_limit = PreparedRowBlock<T>(mr);
  std::size_t row_block = balanced_rows(row_limit);
  std::size_t group = std::min(panels, 256 / width);
  const auto item_count = [&] { return CeilDivide(m, row_block) * CeilDivide(panels, group); };
  while (item_count() < target_items && group > 1) {
    group = CeilDivide(group, 2);
  }
  while (item_count() < target_items && row_block > mr) {
    row_limit = std::max(mr, row_block / 2);
    row_block = balanced_rows(row_limit);
  }
  const std::size_t groups = CeilDivide(panels, group);
  const std::size_t columns_per_item = group * width;
  // Small-M products stream B from memory, so count weight traffic as well as FMAs.
  const double item_cost =
      static_cast<double>(row_block) * columns_per_item * k / kGemmFmasPerParallelWorkUnit +
      static_cast<double>(columns_per_item) * k / 4.0;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  const bool paired =
      std::is_same_v<T, float> && kind == GemmImplementation::kAVX512 && mr == 12 && chunks == 1;
#endif
  const auto items = static_cast<std::int64_t>(CeilDivide(m, row_block) * groups);
  ExecuteDynamicRanges(
      items, ExecutionBlockCount(items, item_cost), 1, [&](std::int64_t begin, std::int64_t end) {
        for (std::size_t item = static_cast<std::size_t>(begin);
             item < static_cast<std::size_t>(end); ++item) {
          const std::size_t row_begin = item / groups * row_block;
          const std::size_t row_end = std::min(m, row_begin + row_block);
          const std::size_t panel_begin = item % groups * group;
          const std::size_t panel_end = std::min(panels, panel_begin + group);
          for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
            const std::size_t depth = chunk * kPreparedBDepthBlock;
            const std::size_t length = std::min(kPreparedBDepthBlock, k - depth);
            const GemmAccumMode mode = chunk == 0 ? first_mode : GemmAccumMode::kAccumulate;
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
            if constexpr (std::is_same_v<Weight, std::uint16_t>) {
              if (row_end - row_begin > mr) {
                // Widening binary16 weights inside every row tile costs FMA-port uops. Widen
                // each 16-column stripe once and reuse it from L1 across the row block.
                constexpr std::size_t stripe = GemmPreparedBPanelWidth<float>();
                alignas(64) float widened[kPreparedBDepthBlock * stripe];
                for (std::size_t panel = panel_begin; panel < panel_end; ++panel) {
                  const std::size_t col = panel * width;
                  for (std::size_t offset = 0; offset < width && col + offset < n;
                       offset += stripe) {
                    const std::size_t column = col + offset;
                    GemmWidenPreparedBStripe_F16C(
                        length, packed_b + col * k + depth * width + offset, widened);
                    for (std::size_t row = row_begin; row < row_end; row += mr) {
                      const std::size_t rows = std::min(mr, row_end - row);
                      const auto [c, c_stride] = bias_view(row, column);
                      PreparedTile(kind, rows, std::min(stripe, n - column), length, alpha,
                                   bias.beta, static_cast<const float *>(widened), stripe, c,
                                   c_stride, y + row * n + column, n, mode,
                                   a_panels + row * k + rows * depth);
                    }
                  }
                }
                continue;
              }
            }
#endif
            for (std::size_t row = row_begin; row < row_end; row += mr) {
              const std::size_t rows = std::min(mr, row_end - row);
              const T *a_tile = a_panels + row * k + rows * depth;
              for (std::size_t panel = panel_begin; panel < panel_end; ++panel) {
                const std::size_t col = panel * width;
                const Weight *b = packed_b + col * k + depth * width;
                const auto [c, c_stride] = bias_view(row, col);
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                if constexpr (std::is_same_v<Weight, float>) {
                  if (paired && panel + 1 < panel_end && col + 2 * width <= n) {
                    GemmMicroTile_AVX512_F32_Paired16(rows, length, alpha, bias.beta, b, c,
                                                      c_stride, y + row * n + col, n, mode, a_tile);
                    ++panel;
                    continue;
                  }
                }
#endif
                PreparedTile(kind, rows, std::min(width, n - col), length, alpha, bias.beta, b,
                             width, c, c_stride, y + row * n + col, n, mode, a_tile);
              }
            }
          }
        }
      });
  if (has_bias && !fused_bias) {
    ApplyGemmEpilogue(m, n, epilogue, y);
  }
}

} // namespace

bool HasGemmPreparedBRowFloat32(std::size_t n, std::size_t k) {
  // Narrow weights are already cache-friendly in the unpacked single-row kernel.
  return n >= 4096 && k >= 64 && k <= kPreparedBDepthBlock &&
         EffectiveGemmSimdLevel() == SimdLevel::kAVX2;
}

#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
namespace {

bool HasCompactGemmPreparedB() {
  static const bool available = EffectiveGemmSimdLevel() == SimdLevel::kAVX2 && CpuSupportsF16C();
  return available;
}

} // namespace
#endif

bool CanPackGemmPreparedBFloat16(std::size_t n, std::size_t k, const float *b) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  if (HasCompactGemmPreparedB() && n >= 64 && k >= 64 && k <= kPreparedBDepthBlock &&
      b != nullptr) {
    const auto count = CheckedMultiply(n, k, "GemmPreparedB", "compact weight elements");
    CheckedByteSize(count, sizeof(float), "GemmPreparedB", "compact weight source");
    return GemmIsExactlyFloat16_F16C(b, count);
  }
#else
  (void)n;
  (void)k;
  (void)b;
#endif
  return false;
}

template <typename T> std::size_t GemmPreparedBElements(std::size_t n, std::size_t k) {
  constexpr std::size_t width = GemmPreparedBPanelWidth<T>();
  const std::size_t padded =
      CheckedMultiply(CeilDivide(n, width), width, "GemmPreparedB", "padded columns");
  const std::size_t elements = CheckedMultiply(padded, k, "GemmPreparedB", "weight elements");
  CheckedByteSize(elements, sizeof(T), "GemmPreparedB", "weight storage");
  return elements;
}

template std::size_t GemmPreparedBElements<float>(std::size_t, std::size_t);
template std::size_t GemmPreparedBElements<double>(std::size_t, std::size_t);
template std::size_t GemmPreparedBElements<std::uint16_t>(std::size_t, std::size_t);

void PackGemmPreparedBFloat16(std::size_t n, std::size_t k, const float *b, std::uint16_t *packed) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  if (HasCompactGemmPreparedB() && k <= kPreparedBDepthBlock) {
    PackPreparedBImpl(false, n, k, b, packed);
    return;
  }
#else
  (void)n;
  (void)k;
  (void)b;
  (void)packed;
#endif
  throw std::invalid_argument("PackGemmPreparedBFloat16: compact weight storage is unavailable.");
}

bool CanPackGemmPreparedBHalfCompact(bool is_bfloat16, std::size_t n, std::size_t k) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  return !is_bfloat16 && HasCompactGemmPreparedB() && n >= 64 && k >= 64;
#else
  (void)is_bfloat16;
  (void)n;
  (void)k;
  return false;
#endif
}

void PackGemmPreparedBHalfCompact(bool trans_b, std::size_t n, std::size_t k,
                                  const std::uint16_t *b, std::uint16_t *packed) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  if (CanPackGemmPreparedBHalfCompact(false, n, k)) {
    PackPreparedBImpl(trans_b, n, k, reinterpret_cast<const Float16Source *>(b), packed);
    return;
  }
#else
  (void)trans_b;
  (void)n;
  (void)k;
  (void)b;
  (void)packed;
#endif
  throw std::invalid_argument(
      "PackGemmPreparedBHalfCompact: compact weight storage is unavailable.");
}

void GemmPreparedBHalfCompact(std::size_t m, std::size_t n, std::size_t k, float alpha,
                              const std::uint16_t *a, const std::uint16_t *packed_b, float *y,
                              float *a_workspace) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  if (CanPackGemmPreparedBHalfCompact(false, n, k)) {
    GemmPreparedBImpl(m, n, k, alpha, reinterpret_cast<const Float16Source *>(a), packed_b,
                      GemmPreparedBBias<float>{}, y, a_workspace);
    return;
  }
#else
  (void)m;
  (void)n;
  (void)k;
  (void)alpha;
  (void)a;
  (void)packed_b;
  (void)y;
  (void)a_workspace;
#endif
  throw std::invalid_argument("GemmPreparedBHalfCompact: unsupported shape or CPU features.");
}

void PackGemmPreparedB(bool trans_b, std::size_t n, std::size_t k, const float *b, float *packed) {
  PackPreparedBImpl(trans_b, n, k, b, packed);
}

void PackGemmPreparedB(bool trans_b, std::size_t n, std::size_t k, const double *b,
                       double *packed) {
  PackPreparedBImpl(trans_b, n, k, b, packed);
}

void PackGemmPreparedBHalf(bool is_bfloat16, bool trans_b, std::size_t n, std::size_t k,
                           const std::uint16_t *b, float *packed) {
  if (is_bfloat16) {
    PackPreparedBImpl(trans_b, n, k, reinterpret_cast<const BFloat16Source *>(b), packed);
  } else {
    PackPreparedBImpl(trans_b, n, k, reinterpret_cast<const Float16Source *>(b), packed);
  }
}

std::size_t GemmPreparedBWorkspaceElements(std::size_t m, std::size_t k, bool convert_a) {
  if (!convert_a && k <= kPreparedBDepthBlock) {
    return 0;
  }
  return CheckedMultiply(m, k, "GemmPreparedB", "A workspace elements");
}

void GemmPreparedB(std::size_t m, std::size_t n, std::size_t k, float alpha, const float *a,
                   const float *packed_b, const GemmPreparedBBias<float> &bias, float *y,
                   float *a_workspace) {
  GemmPreparedBImpl(m, n, k, alpha, a, packed_b, bias, y, a_workspace);
}

void GemmPreparedB(std::size_t m, std::size_t n, std::size_t k, double alpha, const double *a,
                   const double *packed_b, const GemmPreparedBBias<double> &bias, double *y,
                   double *a_workspace) {
  GemmPreparedBImpl(m, n, k, alpha, a, packed_b, bias, y, a_workspace);
}

void GemmPreparedBFloat16Storage(std::size_t m, std::size_t n, std::size_t k, float alpha,
                                 const float *a, const std::uint16_t *packed_b,
                                 const GemmPreparedBBias<float> &bias, float *y) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  if (HasCompactGemmPreparedB() && k <= kPreparedBDepthBlock) {
    GemmPreparedBImpl<float>(m, n, k, alpha, a, packed_b, bias, y, nullptr);
    return;
  }
#else
  (void)m;
  (void)n;
  (void)k;
  (void)alpha;
  (void)a;
  (void)packed_b;
  (void)bias;
  (void)y;
#endif
  throw std::invalid_argument("GemmPreparedBFloat16Storage: unsupported depth or CPU features.");
}

void GemmPreparedBHalf(bool is_bfloat16, std::size_t m, std::size_t n, std::size_t k, float alpha,
                       const std::uint16_t *a, const float *packed_b, float *y,
                       float *a_workspace) {
  const GemmPreparedBBias<float> no_bias;
  if (is_bfloat16) {
    GemmPreparedBImpl(m, n, k, alpha, reinterpret_cast<const BFloat16Source *>(a), packed_b,
                      no_bias, y, a_workspace);
  } else {
    GemmPreparedBImpl(m, n, k, alpha, reinterpret_cast<const Float16Source *>(a), packed_b, no_bias,
                      y, a_workspace);
  }
}

bool CanUseGemmPreparedBWideProduct(std::size_t m, std::size_t n, std::size_t k,
                                    GemmOutputConversion conversion) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  const bool enough_columns = n >= 512 || (n >= 96 && m >= 128 && k >= 128);
  // Reductions deeper than kGemmPreparedBWideDepth are accumulated chunk by chunk.
  const bool wide = enough_columns && k >= 64;
  const bool deep = n >= 128 && n <= 512 && k > kPreparedBDepthBlock && k <= 1024;
  if (m >= 64 && (wide || deep) && EffectiveGemmSimdLevel() == SimdLevel::kAVX2) {
    switch (conversion) {
    case GemmOutputConversion::kNone:
    case GemmOutputConversion::kBFloat16:
      return true;
    case GemmOutputConversion::kFloat16:
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      return CpuSupportsF16C();
#else
      return false;
#endif
    }
  }
#else
  (void)m;
  (void)n;
  (void)k;
  (void)conversion;
#endif
  return false;
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
namespace {

// Deeper reductions are split so one widened panel pair (32 columns) stays in L2.
constexpr std::size_t kGemmPreparedBWideDepth = 2048;

template <typename Source, typename Weight, typename Output, typename PanelRoutine>
void RunGemmPreparedBWideProduct(std::size_t m, std::size_t n, std::size_t k, const Source *a,
                                 const Weight *packed_b, Output *y, PanelRoutine product,
                                 GemmOutputConversion conversion) {
  ValidatePreparedB<float>(m, n, k, a, packed_b, {}, y, sizeof(Source));
  const std::size_t chunks = CeilDivide(k, kGemmPreparedBWideDepth);
  const std::size_t chunk_depth = CeilDivide(k, chunks);
  // A is packed depth-major within three-row tiles, chunk after chunk: the tiles of
  // chunk [d0, d0 + kc) start at d0 * m and each spans kc * 3 values.
  AlignedBuffer<float> a_workspace(m * k);
  float *rows = a_workspace.data();
  for (std::size_t depth = 0; depth < k; depth += chunk_depth) {
    const std::size_t length = std::min(chunk_depth, k - depth);
    for (std::size_t row = 0; row < m; row += kGemmPreparedBWideRowsAVX2) {
      const auto count = std::min(kGemmPreparedBWideRowsAVX2, m - row);
      PackAPanel(true, a + row * k, k, count, depth, length, 0, count,
                 rows + depth * m + row * length);
    }
  }

  constexpr std::size_t group_width = GemmPreparedBPanelWidth<std::uint16_t>();
  constexpr std::size_t width = GemmPreparedBPanelWidth<float>();
  const auto groups = CeilDivide(n, group_width);
  const auto threads = ExecutionInParallelRegion()
                           ? std::size_t{1}
                           : static_cast<std::size_t>(ExecutionThreadCount());
  const auto row_tiles = CeilDivide(m, kGemmPreparedBWideRowsAVX2);
  // Narrow, deep projections need row parallelism as well. Choose whole
  // register tiles so workers can share the depth-major A packing.
  const auto row_partitions = CeilDivide(groups, 2) < threads ? std::min(threads, row_tiles) : 1;
  const auto row_block =
      std::min(m, CeilDivide(row_tiles, row_partitions) * kGemmPreparedBWideRowsAVX2);
  const auto tasks = GemmRangeTotal(CeilDivide(m, row_block) * groups);
  const GemmRangeSchedule ranges(tasks, static_cast<double>(row_block) * group_width * k /
                                            kGemmFmasPerParallelWorkUnit);
  constexpr bool compact_b = std::is_same_v<Weight, std::uint16_t>;
  // Compact panels are widened, and chunks of FP32 panels copied, into one panel
  // pair per participant: the tile reads the second panel ``depth * 16`` values on.
  const bool staged = compact_b || chunks > 1;
  const std::size_t panel_elements = staged ? chunk_depth * 2 * width : 0;
  const std::size_t slots = staged ? static_cast<std::size_t>(ranges.block_count) : 0;
  AlignedBuffer<float> b_workspace(
      CheckedMultiply(slots, panel_elements, "GemmPreparedB", "widened panels"));
  // Chunk products accumulate in FP32; narrow outputs are rounded once at the end.
  constexpr bool float_output = std::is_same_v<Output, float>;
  AlignedBuffer<float> sums(chunks > 1 && !float_output ? m * n : 0);
  float *accumulator = nullptr;
  if constexpr (float_output) {
    accumulator = y;
  } else {
    accumulator = sums.data();
  }
  ExecuteDynamicRangesWithIndex(
      tasks, ranges.block_count, 1, [&](std::int64_t begin, std::int64_t end, std::int64_t block) {
        float *panel = staged ? b_workspace.data() + block * panel_elements : nullptr;
        for (auto item = static_cast<std::size_t>(begin); item < static_cast<std::size_t>(end);
             ++item) {
          const auto row = item / groups * row_block;
          const auto row_count = std::min(row_block, m - row);
          const auto first = item % groups * group_width;
          const auto limit = first + std::min(group_width, n - first);
          for (std::size_t depth = 0; depth < k; depth += chunk_depth) {
            const std::size_t length = std::min(chunk_depth, k - depth);
            const float *a_chunk = rows + depth * m + row * length;
            for (std::size_t col = first; col < limit; col += 2 * width) {
              const auto columns = std::min(2 * width, n - col);
              const float *b = nullptr;
              if constexpr (compact_b) {
#ifdef ML_CPU_COMPUTE_HAVE_F16C
                // Widen each pair once, not once per register tile of A.
                const std::uint16_t *source =
                    packed_b + first * k + depth * group_width + (col - first);
                GemmWidenPreparedBStripe_F16C(length, source, panel);
                if (columns > width) {
                  GemmWidenPreparedBStripe_F16C(length, source + width, panel + width * length);
                }
                b = panel;
#endif
              } else if (chunks > 1) {
                std::memcpy(panel, packed_b + col * k + depth * width,
                            length * width * sizeof(float));
                if (columns > width) {
                  std::memcpy(panel + width * length, packed_b + (col + width) * k + depth * width,
                              length * width * sizeof(float));
                }
                b = panel;
              } else {
                b = packed_b + col * k;
              }
              if (chunks == 1) {
                product(row_count, columns, k, a_chunk, b, n, y + row * n + col);
              } else if (depth == 0) {
                GemmPreparedBProductPanel_AVX2(row_count, columns, length, a_chunk, b, n,
                                               accumulator + row * n + col);
              } else {
                GemmPreparedBProductPanelAccumulate_AVX2(row_count, columns, length, a_chunk, b, n,
                                                         accumulator + row * n + col);
              }
            }
          }
        }
      });
  if constexpr (!float_output) {
    if (chunks > 1) {
      GemmEpilogue<float> epilogue;
      epilogue.output_conversion = conversion;
      epilogue.converted_output = y;
      ApplyGemmEpilogue(m, n, epilogue, accumulator);
    }
  } else {
    (void)conversion;
  }
}

} // namespace
#endif

void GemmPreparedBWideProduct(std::size_t m, std::size_t n, std::size_t k,
                              GemmOutputConversion conversion, const void *a, const void *packed_b,
                              bool compact_b, void *y) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  bool compatible = !compact_b;
#ifdef ML_CPU_COMPUTE_HAVE_F16C
  compatible |= HasCompactGemmPreparedB() && conversion != GemmOutputConversion::kBFloat16;
#endif
  if (compatible && CanUseGemmPreparedBWideProduct(m, n, k, conversion)) {
    const auto run = [&](const auto *lhs, auto *output, auto product) {
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      if (compact_b) {
        RunGemmPreparedBWideProduct(m, n, k, lhs, static_cast<const std::uint16_t *>(packed_b),
                                    output, product, conversion);
        return;
      }
#endif
      RunGemmPreparedBWideProduct(m, n, k, lhs, static_cast<const float *>(packed_b), output,
                                  product, conversion);
    };
    switch (conversion) {
    case GemmOutputConversion::kNone:
      return run(static_cast<const float *>(a), static_cast<float *>(y),
                 GemmPreparedBProductPanel_AVX2);
    case GemmOutputConversion::kBFloat16:
      return run(static_cast<const BFloat16Source *>(a), static_cast<std::uint16_t *>(y),
                 GemmPreparedBProductPanelBF16_AVX2);
    case GemmOutputConversion::kFloat16:
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      return run(static_cast<const Float16Source *>(a), static_cast<std::uint16_t *>(y),
                 GemmPreparedBProductPanelF16_F16C);
#else
      break;
#endif
    }
  }
#else
  (void)m;
  (void)n;
  (void)k;
  (void)conversion;
  (void)a;
  (void)packed_b;
  (void)compact_b;
  (void)y;
#endif
  throw std::invalid_argument("GemmPreparedBWideProduct: unsupported shape, storage or CPU.");
}

template <GemmAlgorithm Algorithm>
void GemmFloat32PlannedImpl(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                            float alpha, const float *A, const float *B, float beta, const float *C,
                            float *Y, const GemmBlocking *blocking, std::size_t bias_stride,
                            GemmAccumMode bias_mode, GemmScratch *scratch = nullptr) {
  const auto tile = [](GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t K,
                       float alpha, float beta, const float *Bmat, std::size_t N,
                       const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                       std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                       const float *Apack) {
    GemmTileF32(kind, mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride, n0,
                mode, Apack);
  };
  static const GemmImplementation default_kind = SelectGemmImplementation<float>();
  static const GemmBlocking default_blocking = SelectGemmBlocking(
      sizeof(float), GemmVectorLanes<float>(default_kind), GemmRegisterRows<float>(default_kind));
  const std::size_t effective_threads =
      ExecutionInParallelRegion() ? 1 : static_cast<std::size_t>(ExecutionThreadCount());
  const GemmBlocking selected =
      ConstrainGemmBlockingForTasks(blocking == nullptr ? default_blocking : *blocking, M, N, K,
                                    effective_threads, sizeof(float));
  GemmImpl<Algorithm, float>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, default_kind, tile,
                             selected, bias_stride, bias_mode, scratch);
}

template <GemmAlgorithm Algorithm>
void GemmFloat32Planned(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                        float alpha, const float *A, const float *B, float beta, const float *C,
                        float *Y, const GemmBlocking *blocking, GemmScratch *scratch) {
  GemmFloat32PlannedImpl<Algorithm>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, blocking,
                                    std::numeric_limits<std::size_t>::max(),
                                    GemmAccumMode::kInitBias, scratch);
}

void GemmFloat32PlannedRowBias(std::size_t M, std::size_t N, std::size_t K, float alpha,
                               const float *A, const float *B, float beta, const float *C, float *Y,
                               const GemmBlocking *blocking) {
  GemmFloat32PlannedImpl<GemmAlgorithm::kGeneral>(false, false, M, N, K, alpha, A, B, beta, C, Y,
                                                  blocking, 0, GemmAccumMode::kInitBias);
}

void GemmFloat32PlannedColumnBias(std::size_t M, std::size_t N, std::size_t K, float alpha,
                                  const float *A, const float *B, float beta, const float *C,
                                  float *Y, const GemmBlocking *blocking) {
  GemmFloat32PlannedImpl<GemmAlgorithm::kGeneral>(false, false, M, N, K, alpha, A, B, beta, C, Y,
                                                  blocking, 1, GemmAccumMode::kInitColumnBias);
}

template <GemmAlgorithm Algorithm>
void GemmFloat64Planned(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                        double alpha, const double *A, const double *B, double beta,
                        const double *C, double *Y, const GemmBlocking *blocking,
                        GemmScratch *scratch) {
  const auto tile = [](GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t K,
                       double alpha, double beta, const double *Bmat, std::size_t N,
                       const double *Crow_base, std::size_t Cstride, double *Yrow_base,
                       std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                       const double *Apack) {
    GemmTileF64(kind, mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride, n0,
                mode, Apack);
  };
  static const GemmImplementation default_kind = SelectGemmImplementation<double>();
  static const GemmBlocking default_blocking =
      SelectGemmBlocking(sizeof(double), GemmVectorLanes<double>(default_kind),
                         GemmRegisterRows<double>(default_kind));
  const std::size_t effective_threads =
      ExecutionInParallelRegion() ? 1 : static_cast<std::size_t>(ExecutionThreadCount());
  const GemmBlocking selected =
      ConstrainGemmBlockingForTasks(blocking == nullptr ? default_blocking : *blocking, M, N, K,
                                    effective_threads, sizeof(double));
  GemmImpl<Algorithm, double>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, default_kind,
                              tile, selected, std::numeric_limits<std::size_t>::max(),
                              GemmAccumMode::kInitBias, scratch);
}

void GemmFp16NativeGeneral(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                           const std::uint16_t *A, const std::uint16_t *B, float *Y,
                           GemmFp16MicroTile routine, std::size_t mr, const GemmBlocking *blocking,
                           GemmScratch *scratch) {
  GemmHalfNativeGeneral(trans_a, M, N, K, alpha, A, B, Y, routine, mr, blocking, scratch);
}

void GemmBf16NativeGeneral(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                           const std::uint16_t *A, const std::uint16_t *B, float *Y,
                           GemmBf16MicroTile routine, std::size_t mr, const GemmBlocking *blocking,
                           GemmScratch *scratch) {
  GemmHalfNativeGeneral(trans_a, M, N, K, alpha, A, B, Y, routine, mr, blocking, scratch);
}

// FP16/BF16 GEMM accumulated in float32, executed through the typed source path
// for one prepared algorithm. Native non-transposed-B paths keep compact A/B
// panels in the 16-bit source format; fallback paths view the operands as
// ``HalfSource`` and convert while packing or reducing. No full-tensor widening
// buffer is allocated. Split-K reuses the converting five-loop range per
// partition. The raw ``M x N`` product is written to ``Y`` for the caller's
// narrowing epilogue. ``blocking`` overrides the cached plan blocking when
// non-null; otherwise the default blocking is derived here.
template <GemmAlgorithm Algorithm>
void GemmHalfPlanned(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                     std::size_t K, float alpha, const std::uint16_t *A, const std::uint16_t *B,
                     float *Y, const GemmBlocking *blocking, const GemmBlocking *compact_blocking,
                     GemmScratch *scratch) {
  const auto tile = [](GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t k,
                       float alpha, float beta, const float *Bmat, std::size_t N,
                       const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                       std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                       const float *Apack) {
    GemmTileF32(kind, mr, nb, k, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride, n0,
                mode, Apack);
  };
  static const GemmImplementation default_kind = SelectGemmImplementation<float>();
  static const GemmBlocking default_blocking = SelectGemmBlocking(
      sizeof(float), GemmVectorLanes<float>(default_kind), GemmRegisterRows<float>(default_kind));
  static const GemmBlocking default_compact_blocking =
      SelectGemmBlocking(sizeof(std::uint16_t), GemmVectorLanes<float>(default_kind),
                         GemmRegisterRows<float>(default_kind));
  const GemmBlocking selected = ConstrainGemmBlockingForTasks(
      blocking == nullptr ? default_blocking : *blocking, M, N, K,
      static_cast<std::size_t>(ExecutionThreadCount()), sizeof(float));
  const GemmBlocking compact_selected = ConstrainGemmBlockingForTasks(
      compact_blocking == nullptr ? default_compact_blocking : *compact_blocking, M, N, K,
      static_cast<std::size_t>(ExecutionThreadCount()), sizeof(std::uint16_t));
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma();
  if (use_avx2) {
    if constexpr (Algorithm == GemmAlgorithm::kSkinnyM || Algorithm == GemmAlgorithm::kSplitK) {
      if (!trans_b && M <= kGemmAVX2MR) {
        if (is_bfloat16) {
          GemmBfloat16SkinnyM_AVX2_FMA(trans_a, M, N, K, alpha, A, B, Y);
          return;
        }
#ifdef ML_CPU_COMPUTE_HAVE_F16C
        // For tiny split-K outputs, thread-pool and partial-reduction overhead
        // dominates the arithmetic. Use the same register-resident routine as
        // skinny-M instead of creating packed float32 partials.
        if (CpuSupportsF16C()) {
          if (M == 1 && N >= 64 && K != 0) {
            constexpr std::size_t kColumns = 256;
            const std::size_t panels = (N + kColumns - 1) / kColumns;
            ExecuteRanges(static_cast<std::int64_t>(panels),
                          ExecutionSchedule{2, 1, ExecutionThreadCount()},
                          [&](std::int64_t begin, std::int64_t end) {
                            GemmSkinnyM1Range_AVX2_F16C(
                                N, K, alpha, A, B, Y, static_cast<std::size_t>(begin) * kColumns,
                                std::min(N, static_cast<std::size_t>(end) * kColumns));
                          });
            return;
          }
          GemmFloat16SkinnyM_F16C(trans_a, M, N, K, alpha, A, B, Y);
          return;
        }
#endif
      }
    }
    if constexpr (Algorithm == GemmAlgorithm::kSkinnyN) {
      if (!trans_a && N == 1) {
        if (is_bfloat16) {
          GemmBfloat16SkinnyN_AVX2_FMA(M, K, alpha, A, B, Y);
          return;
        }
#ifdef ML_CPU_COMPUTE_HAVE_AVX512FP16
        static const bool use_avx512fp16 = CpuSupportsAvx512Fp16();
        if (use_avx512fp16) {
          AlignedBuffer<float> widened_b(K, nullptr, scratch);
          GemmFloat16SkinnyN_AVX512FP16(M, K, alpha, A, B, Y, widened_b.data());
          return;
        }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_F16C
        if (CpuSupportsF16C()) {
          GemmFloat16SkinnyN_F16C(M, K, alpha, A, B, Y);
          return;
        }
#endif
      }
    }
  }
#endif
  if (is_bfloat16) {
    const auto *a = reinterpret_cast<const BFloat16Source *>(A);
    const auto *b = reinterpret_cast<const BFloat16Source *>(B);
    if constexpr (Algorithm == GemmAlgorithm::kGeneral || Algorithm == GemmAlgorithm::kDirect) {
      static const GemmBf16Capabilities capabilities = [] {
        GemmBf16Capabilities result;
        if constexpr (Algorithm == GemmAlgorithm::kGeneral) {
#ifdef ML_CPU_COMPUTE_HAVE_AMX_BF16
          // Request tile-state permission before caching the AMX feature check.
          result.amx_bf16 = AmxTileStateAvailable() && CpuSupportsAmxBf16();
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512BF16
          result.avx512_bf16 = CpuSupportsAvx512Bf16();
#endif
        }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
        result.avx2_fma = DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma();
#endif
        return result;
      }();
      [[maybe_unused]] auto native_kind =
          SelectGemmBf16Implementation(Algorithm, trans_b, capabilities);
      if (M != 0 && N != 0 && K != 0 &&
          (native_kind == GemmBf16Implementation::kAMXBF16 ||
           native_kind == GemmBf16Implementation::kAVX512BF16)) {
        const std::size_t a_elements = CheckedMultiply(M, K, "GemmHalf", "A elements");
        const std::size_t b_elements = CheckedMultiply(K, N, "GemmHalf", "B elements");
        if (HasBfloat16UnderflowRisk(A, a_elements) || HasBfloat16UnderflowRisk(B, b_elements)) {
          native_kind = SelectGemmBf16Implementation(Algorithm, trans_b, capabilities, true);
        }
      }
#ifdef ML_CPU_COMPUTE_HAVE_AMX_BF16
      if (native_kind == GemmBf16Implementation::kAMXBF16) {
        GemmBf16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_AMXBF16,
                              kGemmAmxBf16MR, &compact_selected, scratch);
        return;
      }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512BF16
      if (native_kind == GemmBf16Implementation::kAVX512BF16) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmAVX512MR);
        GemmBf16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_AVX512BF16, mr,
                              &compact_selected, scratch);
        return;
      }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
      if (native_kind == GemmBf16Implementation::kAVX2) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmAVX2MR);
        GemmBf16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_AVX2BF16, mr,
                              &compact_selected, scratch);
        return;
      }
#endif
    }
#ifdef ML_CPU_COMPUTE_HAVE_SVE
    // Roadmap PR08.3: on a machine whose runtime ARM profile selects SVE (a
    // vector length of at least 256 bits; shorter vectors keep the better
    // unrolled NEON routine below), run the native SVE BFLOAT16 routine. Like the
    // NEON path both operands stay BFLOAT16 and ``B`` is widened on the fly with
    // float32 accumulation; it only requires a non-transposed ``B``.
    if constexpr (Algorithm == GemmAlgorithm::kGeneral) {
      static const ArmGemmProfile arm_profile = DetectArmGemmProfile();
      if (!trans_b && arm_profile.kind == ArmGemmImplementation::kSve) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmSveMR);
        GemmBf16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_SVE_BF16, mr,
                              &compact_selected, scratch);
        return;
      }
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON
    // Roadmap PR08.2: native NEON BFLOAT16 arithmetic keeps both operands in
    // BFLOAT16 to the register file and widens ``B`` on the fly (baseline NEON
    // zero-extend / 16-bit shift) with float32 accumulation, instead of widening
    // while packing. NEON is baseline on this build, so it only requires a
    // non-transposed ``B`` for the plain row stride; every other shape keeps the
    // converting path.
    if constexpr (Algorithm == GemmAlgorithm::kGeneral) {
      if (!trans_b) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmNeonMR);
        GemmBf16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_NEON_BF16, mr,
                              &compact_selected, scratch);
        return;
      }
    }
#endif
    GemmImpl<Algorithm, float, decltype(tile), BFloat16Source>(
        trans_a, trans_b, M, N, K, alpha, a, b, 0.0f, static_cast<const float *>(nullptr), Y,
        default_kind, tile, selected, std::numeric_limits<std::size_t>::max(),
        GemmAccumMode::kInitBias, scratch);
  } else {
    const auto *a = reinterpret_cast<const Float16Source *>(A);
    const auto *b = reinterpret_cast<const Float16Source *>(B);
#ifdef ML_CPU_COMPUTE_HAVE_AVX512FP16
    // Roadmap PR07.3: when the CPU natively supports AVX-512FP16, run the
    // general FLOAT16 algorithm through the native micro-tiles, which keeps
    // both operands in FLOAT16 (halving the ``B`` traffic) instead of widening
    // while packing. It requires a non-transposed ``B`` so the routine can read
    // it with a plain row stride; every other shape keeps the converting path.
    if constexpr (Algorithm == GemmAlgorithm::kGeneral) {
      static const bool use_avx512fp16 = CpuSupportsAvx512Fp16() && CpuSupportsAvx512BW();
      if (use_avx512fp16 && !trans_b) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmAVX512MR);
        GemmFp16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_AVX512FP16, mr,
                              &compact_selected, scratch);
        return;
      }
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_SVE
    // Roadmap PR08.3: on a machine whose runtime ARM profile selects SVE (a
    // vector length of at least 256 bits; shorter vectors keep the NEON routine
    // below), run the native SVE FLOAT16 routine. Half precision is baseline SVE,
    // so unlike NEON it needs no separate FP16 feature gate; both operands stay
    // FLOAT16 and ``B`` is widened on the fly with float32 accumulation, and it
    // only requires a non-transposed ``B``.
    if constexpr (Algorithm == GemmAlgorithm::kGeneral) {
      static const ArmGemmProfile arm_profile = DetectArmGemmProfile();
      if (!trans_b && arm_profile.kind == ArmGemmImplementation::kSve) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmSveMR);
        GemmFp16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_SVE_FP16, mr,
                              &compact_selected, scratch);
        return;
      }
    }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_NEON_FP16
    // Roadmap PR08.2: native NEON FLOAT16 arithmetic keeps both operands in
    // FLOAT16 to the register file and widens ``B`` on the fly with the NEON
    // ``vcvt_f32_f16`` (``FCVTL``) instruction with float32 accumulation,
    // instead of widening while packing. It requires the FP16 vector intrinsics
    // and a non-transposed ``B``; every other shape or toolchain keeps the
    // converting path.
    if constexpr (Algorithm == GemmAlgorithm::kGeneral) {
      if (!trans_b) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmNeonMR);
        GemmFp16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_NEON_FP16, mr,
                              &compact_selected, scratch);
        return;
      }
    }
#endif
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
    // On AVX2, widen while packing once instead of repeating F16C conversions
    // in every row micro-tile. Retain the native fallback on wider hosts.
    if constexpr (Algorithm == GemmAlgorithm::kGeneral || Algorithm == GemmAlgorithm::kDirect) {
      static const bool use_avx2_f16c =
          DetectSimdLevel() > SimdLevel::kAVX2 && CpuSupportsFma() && CpuSupportsF16C();
      if (use_avx2_f16c && !trans_b) {
        const std::size_t mr = std::min<std::size_t>(selected.mr, kGemmAVX2MR);
        GemmFp16NativeGeneral(trans_a, M, N, K, alpha, A, B, Y, &GemmMicroTile_AVX2F16C, mr,
                              &compact_selected, scratch);
        return;
      }
    }
#endif
    GemmImpl<Algorithm, float, decltype(tile), Float16Source>(
        trans_a, trans_b, M, N, K, alpha, a, b, 0.0f, static_cast<const float *>(nullptr), Y,
        default_kind, tile, selected, std::numeric_limits<std::size_t>::max(),
        GemmAccumMode::kInitBias, scratch);
  }
}

// Runtime-dispatched FP16/BF16 GEMM used by the non-plan entry point. It
// selects the algorithm the same way as GemmHalfPlan and forwards to the
// typed :cpp:func:`GemmHalfPlanned` so every algorithm reads the half operands
// directly, without a full-tensor widening buffer.
void GemmHalfToFloat(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                     std::size_t K, float alpha, const std::uint16_t *A, const std::uint16_t *B,
                     float *Y, detail::GemmScratch *scratch) {
  const GemmImplementation kind = SelectGemmImplementation<float>();
  const GemmAlgorithm algorithm =
      SelectHalfGemmAlgorithm(is_bfloat16, trans_a, trans_b, M, N, K, GemmVectorLanes<float>(kind),
                              GemmRegisterRows<float>(kind));
  switch (algorithm) {
  case GemmAlgorithm::kDirect:
    return GemmHalfPlanned<GemmAlgorithm::kDirect>(is_bfloat16, trans_a, trans_b, M, N, K, alpha, A,
                                                   B, Y, nullptr, nullptr, scratch);
  case GemmAlgorithm::kSkinnyM:
    return GemmHalfPlanned<GemmAlgorithm::kSkinnyM>(is_bfloat16, trans_a, trans_b, M, N, K, alpha,
                                                    A, B, Y, nullptr, nullptr, scratch);
  case GemmAlgorithm::kSkinnyN:
    return GemmHalfPlanned<GemmAlgorithm::kSkinnyN>(is_bfloat16, trans_a, trans_b, M, N, K, alpha,
                                                    A, B, Y, nullptr, nullptr, scratch);
  case GemmAlgorithm::kSplitK:
    return GemmHalfPlanned<GemmAlgorithm::kSplitK>(is_bfloat16, trans_a, trans_b, M, N, K, alpha, A,
                                                   B, Y, nullptr, nullptr, scratch);
  case GemmAlgorithm::kGeneral:
    return GemmHalfPlanned<GemmAlgorithm::kGeneral>(is_bfloat16, trans_a, trans_b, M, N, K, alpha,
                                                    A, B, Y, nullptr, nullptr, scratch);
  }
}

// Float8 GEMM accumulated in float32 for one prepared algorithm (Roadmap
// PR09.5). ``A`` and ``B`` are raw one-byte Float8 patterns of ``format``
// (both operands share the format) viewed as ``Float8Source<Format>`` and
// decoded to float32 while the operands are packed (general/direct/skinny-M) or
// reduced (skinny-N), so no full-tensor conversion buffer is allocated for any
// shape. The float32 ``M x N`` product is written to ``Y`` for the caller's
// narrowing epilogue. Each format is handled as a separate packing format, not
// a branch in the FP32 inner loop.
template <GemmAlgorithm Algorithm, detail::Float8Format Format>
void GemmFloat8PlannedTyped(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                            float alpha, const std::uint8_t *A, const std::uint8_t *B, float *Y,
                            const GemmBlocking *blocking) {
  const auto tile = [](GemmImplementation kind, std::size_t mr, std::size_t nb, std::size_t k,
                       float alpha, float beta, const float *Bmat, std::size_t N,
                       const float *Crow_base, std::size_t Cstride, float *Yrow_base,
                       std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                       const float *Apack) {
    GemmTileF32(kind, mr, nb, k, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride, n0,
                mode, Apack);
  };
  static const GemmImplementation default_kind = SelectGemmImplementation<float>();
  static const GemmBlocking default_blocking = SelectGemmBlocking(
      sizeof(float), GemmVectorLanes<float>(default_kind), GemmRegisterRows<float>(default_kind));
  const GemmBlocking selected =
      ConstrainGemmBlockingForTasks(blocking == nullptr ? default_blocking : *blocking, M, N, K,
                                    static_cast<std::size_t>(ExecutionThreadCount()));
  const auto *a = reinterpret_cast<const Float8Source<Format> *>(A);
  const auto *b = reinterpret_cast<const Float8Source<Format> *>(B);
  GemmImpl<Algorithm, float, decltype(tile), Float8Source<Format>>(
      trans_a, trans_b, M, N, K, alpha, a, b, 0.0f, static_cast<const float *>(nullptr), Y,
      default_kind, tile, selected);
}

template <GemmAlgorithm Algorithm>
void GemmFloat8Planned(Float8Format format, bool trans_a, bool trans_b, std::size_t M,
                       std::size_t N, std::size_t K, float alpha, const std::uint8_t *A,
                       const std::uint8_t *B, float *Y, const GemmBlocking *blocking) {
  switch (format) {
  case Float8Format::kE4M3FN:
    return GemmFloat8PlannedTyped<Algorithm, Float8Format::kE4M3FN>(trans_a, trans_b, M, N, K,
                                                                    alpha, A, B, Y, blocking);
  case Float8Format::kE4M3FNUZ:
    return GemmFloat8PlannedTyped<Algorithm, Float8Format::kE4M3FNUZ>(trans_a, trans_b, M, N, K,
                                                                      alpha, A, B, Y, blocking);
  case Float8Format::kE5M2:
    return GemmFloat8PlannedTyped<Algorithm, Float8Format::kE5M2>(trans_a, trans_b, M, N, K, alpha,
                                                                  A, B, Y, blocking);
  case Float8Format::kE5M2FNUZ:
    return GemmFloat8PlannedTyped<Algorithm, Float8Format::kE5M2FNUZ>(trans_a, trans_b, M, N, K,
                                                                      alpha, A, B, Y, blocking);
  }
}

// Runtime-dispatched Float8 GEMM used by the non-plan entry point (Roadmap
// PR09.5). It selects the algorithm the same way the FP32 path does and
// forwards to the typed :cpp:func:`GemmFloat8Planned` so every algorithm
// decodes the Float8 operands directly while packing.
void GemmFloat8ToFloat(Float8Format format, bool trans_a, bool trans_b, std::size_t M,
                       std::size_t N, std::size_t K, float alpha, const std::uint8_t *A,
                       const std::uint8_t *B, float *Y) {
  const GemmImplementation kind = SelectGemmImplementation<float>();
  const GemmAlgorithm algorithm = SelectGemmAlgorithm(
      trans_a, trans_b, M, N, K, GemmVectorLanes<float>(kind), GemmRegisterRows<float>(kind));
  switch (algorithm) {
  case GemmAlgorithm::kDirect:
    return GemmFloat8Planned<GemmAlgorithm::kDirect>(format, trans_a, trans_b, M, N, K, alpha, A, B,
                                                     Y, nullptr);
  case GemmAlgorithm::kSkinnyM:
    return GemmFloat8Planned<GemmAlgorithm::kSkinnyM>(format, trans_a, trans_b, M, N, K, alpha, A,
                                                      B, Y, nullptr);
  case GemmAlgorithm::kSkinnyN:
    return GemmFloat8Planned<GemmAlgorithm::kSkinnyN>(format, trans_a, trans_b, M, N, K, alpha, A,
                                                      B, Y, nullptr);
  case GemmAlgorithm::kSplitK:
    return GemmFloat8Planned<GemmAlgorithm::kSplitK>(format, trans_a, trans_b, M, N, K, alpha, A, B,
                                                     Y, nullptr);
  case GemmAlgorithm::kGeneral:
    return GemmFloat8Planned<GemmAlgorithm::kGeneral>(format, trans_a, trans_b, M, N, K, alpha, A,
                                                      B, Y, nullptr);
  }
}

#define INSTANTIATE_PLANNED_GEMM(Algorithm)                                                        \
  template void GemmFloat32Planned<Algorithm>(                                                     \
      bool, bool, std::size_t, std::size_t, std::size_t, float, const float *, const float *,      \
      float, const float *, float *, const GemmBlocking *, GemmScratch *);                         \
  template void GemmFloat64Planned<Algorithm>(                                                     \
      bool, bool, std::size_t, std::size_t, std::size_t, double, const double *, const double *,   \
      double, const double *, double *, const GemmBlocking *, GemmScratch *);                      \
  template void GemmHalfPlanned<Algorithm>(                                                        \
      bool, bool, bool, std::size_t, std::size_t, std::size_t, float, const std::uint16_t *,       \
      const std::uint16_t *, float *, const GemmBlocking *, const GemmBlocking *, GemmScratch *)

INSTANTIATE_PLANNED_GEMM(GemmAlgorithm::kGeneral);
INSTANTIATE_PLANNED_GEMM(GemmAlgorithm::kDirect);
INSTANTIATE_PLANNED_GEMM(GemmAlgorithm::kSkinnyM);
INSTANTIATE_PLANNED_GEMM(GemmAlgorithm::kSkinnyN);
INSTANTIATE_PLANNED_GEMM(GemmAlgorithm::kSplitK);

#undef INSTANTIATE_PLANNED_GEMM

} // namespace detail

void GemmFloat32(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                 float alpha, const float *A, const float *B, float beta, const float *C,
                 float *Y) {
  GemmFloat32(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y, nullptr);
}

void GemmFloat32(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                 float alpha, const float *A, const float *B, float beta, const float *C, float *Y,
                 detail::GemmScratch *scratch) {
  const GemmImplementation kind = SelectGemmImplementation<float>();
  const GemmAlgorithm algorithm = detail::SelectGemmAlgorithm(
      trans_a, trans_b, M, N, K, GemmVectorLanes<float>(kind), GemmRegisterRows<float>(kind));
  switch (algorithm) {
  case GemmAlgorithm::kDirect:
    return detail::GemmFloat32Planned<GemmAlgorithm::kDirect>(trans_a, trans_b, M, N, K, alpha, A,
                                                              B, beta, C, Y, nullptr, scratch);
  case GemmAlgorithm::kSkinnyM:
    return detail::GemmFloat32Planned<GemmAlgorithm::kSkinnyM>(trans_a, trans_b, M, N, K, alpha, A,
                                                               B, beta, C, Y, nullptr, scratch);
  case GemmAlgorithm::kSkinnyN:
    return detail::GemmFloat32Planned<GemmAlgorithm::kSkinnyN>(trans_a, trans_b, M, N, K, alpha, A,
                                                               B, beta, C, Y, nullptr, scratch);
  case GemmAlgorithm::kSplitK:
    return detail::GemmFloat32Planned<GemmAlgorithm::kSplitK>(trans_a, trans_b, M, N, K, alpha, A,
                                                              B, beta, C, Y, nullptr, scratch);
  case GemmAlgorithm::kGeneral:
    return detail::GemmFloat32Planned<GemmAlgorithm::kGeneral>(trans_a, trans_b, M, N, K, alpha, A,
                                                               B, beta, C, Y, nullptr, scratch);
  }
}

void GemmFloat64(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                 double alpha, const double *A, const double *B, double beta, const double *C,
                 double *Y) {
  const GemmImplementation kind = SelectGemmImplementation<double>();
  const GemmAlgorithm algorithm = detail::SelectGemmAlgorithm(
      trans_a, trans_b, M, N, K, GemmVectorLanes<double>(kind), GemmRegisterRows<double>(kind));
  switch (algorithm) {
  case GemmAlgorithm::kDirect:
    return detail::GemmFloat64Planned<GemmAlgorithm::kDirect>(trans_a, trans_b, M, N, K, alpha, A,
                                                              B, beta, C, Y);
  case GemmAlgorithm::kSkinnyM:
    return detail::GemmFloat64Planned<GemmAlgorithm::kSkinnyM>(trans_a, trans_b, M, N, K, alpha, A,
                                                               B, beta, C, Y);
  case GemmAlgorithm::kSkinnyN:
    return detail::GemmFloat64Planned<GemmAlgorithm::kSkinnyN>(trans_a, trans_b, M, N, K, alpha, A,
                                                               B, beta, C, Y);
  case GemmAlgorithm::kSplitK:
    return detail::GemmFloat64Planned<GemmAlgorithm::kSplitK>(trans_a, trans_b, M, N, K, alpha, A,
                                                              B, beta, C, Y);
  case GemmAlgorithm::kGeneral:
    return detail::GemmFloat64Planned<GemmAlgorithm::kGeneral>(trans_a, trans_b, M, N, K, alpha, A,
                                                               B, beta, C, Y);
  }
}

namespace {

template <typename T>
T BroadcastValue(const T *values, GemmBroadcast layout, std::size_t m, std::size_t n,
                 std::size_t N) {
  switch (layout) {
  case GemmBroadcast::kScalar:
    return values[0];
  case GemmBroadcast::kRow:
    return values[n];
  case GemmBroadcast::kColumn:
    return values[m];
  case GemmBroadcast::kMatrix:
    return values[m * N + n];
  case GemmBroadcast::kNone:
    return T(0);
  }
  return T(0);
}

template <typename T> std::uint16_t ConvertOutput(T value, GemmOutputConversion conversion) {
  const float narrowed = static_cast<float>(value);
  return conversion == GemmOutputConversion::kFloat16 ? detail::FloatToFloat16Bits(narrowed)
                                                      : detail::FloatToBFloat16Bits(narrowed);
}

template <typename T, typename GemmFn>
void GemmWithEpilogue(bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                      T alpha, const T *A, const T *B, const GemmEpilogue<T> &epilogue, T *Y,
                      GemmFn gemm) {
  ValidateGemmEpilogue(M, N, epilogue);
  const bool no_epilogue = (epilogue.bias == nullptr || epilogue.beta == T(0) ||
                            epilogue.bias_layout == GemmBroadcast::kNone) &&
                           (epilogue.residual == nullptr || epilogue.residual_scale == T(0) ||
                            epilogue.residual_layout == GemmBroadcast::kNone) &&
                           epilogue.activation == GemmActivation::kNone &&
                           epilogue.output_conversion == GemmOutputConversion::kNone;
  if (no_epilogue) {
    gemm(trans_a, trans_b, M, N, K, alpha, A, B, T(0), nullptr, Y);
    return;
  }
  const bool matrix_bias_only = epilogue.bias != nullptr && epilogue.beta != T(0) &&
                                epilogue.bias_layout == GemmBroadcast::kMatrix &&
                                epilogue.residual == nullptr &&
                                epilogue.activation == GemmActivation::kNone &&
                                epilogue.output_conversion == GemmOutputConversion::kNone;
  if (matrix_bias_only) {
    gemm(trans_a, trans_b, M, N, K, alpha, A, B, epilogue.beta, epilogue.bias, Y);
    return;
  }

  gemm(trans_a, trans_b, M, N, K, alpha, A, B, T(0), nullptr, Y);
  ApplyGemmEpilogue(M, N, epilogue, Y);
}

} // namespace

void GemmAddHalfBiasConvertFloat32(const float *input, const std::uint16_t *bias,
                                   std::uint16_t *output, std::size_t rows, std::size_t columns,
                                   float beta, GemmBroadcast bias_layout, bool is_bfloat16) {
  std::size_t bias_row_stride = 0;
  std::size_t bias_column_stride = 0;
  if (bias_layout == GemmBroadcast::kRow) {
    bias_column_stride = 1;
  } else if (bias_layout == GemmBroadcast::kColumn) {
    bias_row_stride = 1;
  } else if (bias_layout == GemmBroadcast::kMatrix) {
    bias_row_stride = columns;
    bias_column_stride = 1;
  }
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  static const bool use_f16c =
      DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma() && CpuSupportsF16C();
  if (!is_bfloat16 && use_f16c) {
    ExecuteRanges(static_cast<std::int64_t>(rows), static_cast<double>(3 * columns),
                  [=](std::int64_t begin, std::int64_t end) {
                    const std::size_t first_row = static_cast<std::size_t>(begin);
                    GemmAddFloat16BiasConvertFloat32ToFloat16_F16C(
                        input + first_row * columns, bias + first_row * bias_row_stride,
                        output + first_row * columns, static_cast<std::size_t>(end - begin),
                        columns, beta, bias_row_stride, bias_column_stride);
                  });
    return;
  }
#endif
  ExecuteRanges(static_cast<std::int64_t>(rows), static_cast<double>(3 * columns),
                [=](std::int64_t begin, std::int64_t end) {
                  for (std::int64_t row = begin; row < end; ++row) {
                    const std::size_t row_index = static_cast<std::size_t>(row);
                    for (std::size_t column = 0; column < columns; ++column) {
                      const std::size_t output_index = row_index * columns + column;
                      const std::size_t bias_index =
                          row_index * bias_row_stride + column * bias_column_stride;
                      const float bias_value = is_bfloat16
                                                   ? detail::Bfloat16BitsToFloat(bias[bias_index])
                                                   : detail::Float16BitsToFloat(bias[bias_index]);
                      const float value = input[output_index] + beta * bias_value;
                      output[output_index] = is_bfloat16 ? detail::FloatToBFloat16Bits(value)
                                                         : detail::FloatToFloat16Bits(value);
                    }
                  }
                });
}

template <typename T>
void ValidateGemmEpilogue(std::size_t M, std::size_t N, const GemmEpilogue<T> &epilogue) {
  const auto validate_layout = [](GemmBroadcast layout) {
    switch (layout) {
    case GemmBroadcast::kNone:
    case GemmBroadcast::kScalar:
    case GemmBroadcast::kRow:
    case GemmBroadcast::kColumn:
    case GemmBroadcast::kMatrix:
      return;
    }
    throw std::invalid_argument("Unsupported GEMM broadcast layout.");
  };
  validate_layout(epilogue.bias_layout);
  validate_layout(epilogue.residual_layout);
  switch (epilogue.activation) {
  case GemmActivation::kNone:
  case GemmActivation::kRelu:
    break;
  default:
    throw std::invalid_argument("Unsupported GEMM activation.");
  }
  switch (epilogue.output_conversion) {
  case GemmOutputConversion::kNone:
  case GemmOutputConversion::kFloat16:
  case GemmOutputConversion::kBFloat16:
    break;
  default:
    throw std::invalid_argument("Unsupported GEMM output conversion.");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (epilogue.beta != T(0) && epilogue.bias_layout != GemmBroadcast::kNone &&
      epilogue.bias == nullptr) {
    throw std::invalid_argument("GEMM epilogue bias must not be null.");
  }
  if (epilogue.residual_scale != T(0) && epilogue.residual_layout != GemmBroadcast::kNone &&
      epilogue.residual == nullptr) {
    throw std::invalid_argument("GEMM epilogue residual must not be null.");
  }
  if (epilogue.output_conversion != GemmOutputConversion::kNone &&
      epilogue.converted_output == nullptr) {
    throw std::invalid_argument("GEMM epilogue converted output must not be null.");
  }
}

template <typename T>
void ApplyGemmEpilogue(std::size_t M, std::size_t N, const GemmEpilogue<T> &epilogue, T *Y) {
  const bool has_bias = epilogue.bias != nullptr && epilogue.beta != T(0) &&
                        epilogue.bias_layout != GemmBroadcast::kNone;
  const bool has_residual = epilogue.residual != nullptr && epilogue.residual_scale != T(0) &&
                            epilogue.residual_layout != GemmBroadcast::kNone;
  const bool has_activation = epilogue.activation != GemmActivation::kNone;
  const bool converts_output = epilogue.output_conversion != GemmOutputConversion::kNone;
  if (!has_bias && !has_residual && !has_activation && !converts_output) {
    return;
  }

  if (has_bias && !has_residual && !has_activation && !converts_output &&
      epilogue.bias_layout != GemmBroadcast::kMatrix) {
    const auto apply = [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t row = begin; row < end; ++row) {
        const std::size_t m = static_cast<std::size_t>(row);
        T *y_row = Y + m * N;
        if (epilogue.bias_layout == GemmBroadcast::kScalar) {
          const T bias = epilogue.beta * epilogue.bias[0];
          for (std::size_t n = 0; n < N; ++n) {
            y_row[n] += bias;
          }
        } else if (epilogue.bias_layout == GemmBroadcast::kRow) {
          for (std::size_t n = 0; n < N; ++n) {
            y_row[n] += epilogue.beta * epilogue.bias[n];
          }
        } else {
          const T bias = epilogue.beta * epilogue.bias[m];
          for (std::size_t n = 0; n < N; ++n) {
            y_row[n] += bias;
          }
        }
      }
    };
    constexpr std::size_t kInlineBiasElements = 256 * 1024;
    if (M <= kInlineBiasElements / std::max<std::size_t>(1, N)) {
      apply(0, static_cast<std::int64_t>(M));
    } else {
      ExecuteRanges(static_cast<std::int64_t>(M), static_cast<double>(2 * N), apply);
    }
    return;
  }

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if constexpr (std::is_same_v<T, float>) {
    if (has_bias && !has_residual && !has_activation && converts_output &&
        epilogue.output_conversion == GemmOutputConversion::kFloat16) {
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      static const bool use_f16c =
          DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma() && CpuSupportsF16C();
      if (use_f16c) {
        std::size_t bias_row_stride = 0;
        std::size_t bias_column_stride = 0;
        if (epilogue.bias_layout == GemmBroadcast::kRow) {
          bias_column_stride = 1;
        } else if (epilogue.bias_layout == GemmBroadcast::kColumn) {
          bias_row_stride = 1;
        } else if (epilogue.bias_layout == GemmBroadcast::kMatrix) {
          bias_row_stride = N;
          bias_column_stride = 1;
        }
        ExecuteRanges(static_cast<std::int64_t>(M), static_cast<double>(3 * N),
                      [Y, &epilogue, N, bias_row_stride, bias_column_stride](std::int64_t begin,
                                                                             std::int64_t end) {
                        const std::size_t first_row = static_cast<std::size_t>(begin);
                        GemmAddBiasConvertFloat32ToFloat16_F16C(
                            Y + first_row * N, epilogue.bias + first_row * bias_row_stride,
                            epilogue.converted_output + first_row * N,
                            static_cast<std::size_t>(end - begin), N, epilogue.beta,
                            bias_row_stride, bias_column_stride);
                      });
        return;
      }
#endif
    }
    if (!has_bias && !has_residual && !has_activation && converts_output) {
      static const bool use_avx2 = DetectSimdLevel() >= SimdLevel::kAVX2;
      if (use_avx2 && epilogue.output_conversion == GemmOutputConversion::kBFloat16) {
        ExecuteRanges(static_cast<std::int64_t>(M), static_cast<double>(N),
                      [Y, &epilogue, N](std::int64_t begin, std::int64_t end) {
                        const std::size_t offset = static_cast<std::size_t>(begin) * N;
                        GemmConvertFloat32ToBFloat16_AVX2(
                            Y + offset, epilogue.converted_output + offset,
                            static_cast<std::size_t>(end - begin) * N);
                      });
        return;
      }
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      static const bool use_f16c = use_avx2 && CpuSupportsF16C();
      if (use_f16c && epilogue.output_conversion == GemmOutputConversion::kFloat16) {
        ExecuteRanges(static_cast<std::int64_t>(M), static_cast<double>(N),
                      [Y, &epilogue, N](std::int64_t begin, std::int64_t end) {
                        const std::size_t offset = static_cast<std::size_t>(begin) * N;
                        GemmConvertFloat32ToFloat16_F16C(Y + offset,
                                                         epilogue.converted_output + offset,
                                                         static_cast<std::size_t>(end - begin) * N);
                      });
        return;
      }
#endif
    }
  }
#endif

  const double cost = static_cast<double>(N) *
                      (1.0 + static_cast<double>(has_bias) + static_cast<double>(has_residual) +
                       static_cast<double>(has_activation) + static_cast<double>(converts_output));
  ExecuteRanges(static_cast<std::int64_t>(M), cost, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
      const std::size_t m = static_cast<std::size_t>(row);
      for (std::size_t n = 0; n < N; ++n) {
        const std::size_t index = m * N + n;
        T value = Y[index];
        if (has_bias) {
          value += epilogue.beta * BroadcastValue(epilogue.bias, epilogue.bias_layout, m, n, N);
        }
        if (has_residual) {
          value += epilogue.residual_scale *
                   BroadcastValue(epilogue.residual, epilogue.residual_layout, m, n, N);
        }
        if (epilogue.activation == GemmActivation::kRelu && value < T(0)) {
          value = T(0);
        }
        if (converts_output) {
          epilogue.converted_output[index] = ConvertOutput(value, epilogue.output_conversion);
        } else {
          Y[index] = value;
        }
      }
    }
  });
}

template void ValidateGemmEpilogue<float>(std::size_t, std::size_t, const GemmEpilogue<float> &);
template void ValidateGemmEpilogue<double>(std::size_t, std::size_t, const GemmEpilogue<double> &);
template void ApplyGemmEpilogue<float>(std::size_t, std::size_t, const GemmEpilogue<float> &,
                                       float *);
template void ApplyGemmEpilogue<double>(std::size_t, std::size_t, const GemmEpilogue<double> &,
                                        double *);

void GemmFloat32WithEpilogue(bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                             std::size_t K, float alpha, const float *A, const float *B,
                             const GemmEpilogue<float> &epilogue, float *Y) {
  GemmWithEpilogue(
      trans_a, trans_b, M, N, K, alpha, A, B, epilogue, Y,
      [](bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K, float alpha,
         const float *A, const float *B, float beta, const float *C,
         float *Y) { GemmFloat32(trans_a, trans_b, M, N, K, alpha, A, B, beta, C, Y); });
}

void GemmFloat64WithEpilogue(bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                             std::size_t K, double alpha, const double *A, const double *B,
                             const GemmEpilogue<double> &epilogue, double *Y) {
  GemmWithEpilogue(trans_a, trans_b, M, N, K, alpha, A, B, epilogue, Y, GemmFloat64);
}

void GemmHalfWithEpilogue(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t M,
                          std::size_t N, std::size_t K, float alpha, const std::uint16_t *A,
                          const std::uint16_t *B, const GemmEpilogue<float> &epilogue, float *Y) {
  GemmHalfWithEpilogue(is_bfloat16, trans_a, trans_b, M, N, K, alpha, A, B, epilogue, Y, nullptr);
}

void GemmHalfWithEpilogue(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t M,
                          std::size_t N, std::size_t K, float alpha, const std::uint16_t *A,
                          const std::uint16_t *B, const GemmEpilogue<float> &epilogue, float *Y,
                          detail::GemmScratch *scratch) {
  ValidateGemmEpilogue(M, N, epilogue);
  detail::GemmHalfToFloat(is_bfloat16, trans_a, trans_b, M, N, K, alpha, A, B, Y, scratch);
  ApplyGemmEpilogue(M, N, epilogue, Y);
}

void GemmFloat8WithEpilogue(GemmFloat8Format format, bool trans_a, bool trans_b, std::size_t M,
                            std::size_t N, std::size_t K, float alpha, const std::uint8_t *A,
                            const std::uint8_t *B, const GemmEpilogue<float> &epilogue, float *Y) {
  ValidateGemmEpilogue(M, N, epilogue);
  detail::Float8Format internal_format;
  switch (format) {
  case GemmFloat8Format::kE4M3FN:
    internal_format = detail::Float8Format::kE4M3FN;
    break;
  case GemmFloat8Format::kE4M3FNUZ:
    internal_format = detail::Float8Format::kE4M3FNUZ;
    break;
  case GemmFloat8Format::kE5M2:
    internal_format = detail::Float8Format::kE5M2;
    break;
  case GemmFloat8Format::kE5M2FNUZ:
    internal_format = detail::Float8Format::kE5M2FNUZ;
    break;
  default:
    throw std::invalid_argument("Unsupported Float8 GEMM format.");
  }
  detail::GemmFloat8ToFloat(internal_format, trans_a, trans_b, M, N, K, alpha, A, B, Y);
  ApplyGemmEpilogue(M, N, epilogue, Y);
}

} // namespace ml_cpu_compute
