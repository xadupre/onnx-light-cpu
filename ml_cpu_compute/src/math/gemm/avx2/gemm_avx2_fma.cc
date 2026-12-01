// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/gemm/avx2/gemm_avx2_fma.h"

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/half_conversion.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <type_traits>

namespace ml_cpu_compute {

namespace {

constexpr int kGemmPrefetchDistanceK = 4;

template <typename T> inline void PrefetchT0(const T *ptr) {
  _mm_prefetch(reinterpret_cast<const char *>(ptr), _MM_HINT_T0);
}

template <bool Bfloat16> inline float ReadHalf(const std::uint16_t *value) {
  if constexpr (Bfloat16) {
    return detail::Bfloat16BitsToFloat(*value);
  } else {
#ifdef ML_CPU_COMPUTE_HAVE_F16C
    const __m128i half = _mm_cvtsi32_si128(static_cast<int>(*value));
    return _mm_cvtss_f32(_mm_cvtph_ps(half));
#else
    return detail::Float16BitsToFloat(*value);
#endif
  }
}

template <bool Bfloat16> inline __m256 WidenHalf8(const std::uint16_t *values) {
  const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i *>(values));
  if constexpr (Bfloat16) {
    const __m256i widened = _mm256_slli_epi32(_mm256_cvtepu16_epi32(halves), 16);
    return _mm256_castsi256_ps(widened);
  } else {
    return _mm256_cvtph_ps(halves);
  }
}

inline __m256 LoadPrepared8(const float *values) { return _mm256_loadu_ps(values); }

#ifdef ML_CPU_COMPUTE_HAVE_F16C
inline __m256 LoadPrepared8(const std::uint16_t *values) { return WidenHalf8<false>(values); }
#endif

inline void Transpose8x8U16(const std::uint16_t *src, std::size_t src_stride, std::uint16_t *dst) {
  const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
  const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + src_stride));
  const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 2 * src_stride));
  const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 3 * src_stride));
  const __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 4 * src_stride));
  const __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 5 * src_stride));
  const __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 6 * src_stride));
  const __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 7 * src_stride));
  const __m128i a0 = _mm_unpacklo_epi16(r0, r1);
  const __m128i a1 = _mm_unpackhi_epi16(r0, r1);
  const __m128i a2 = _mm_unpacklo_epi16(r2, r3);
  const __m128i a3 = _mm_unpackhi_epi16(r2, r3);
  const __m128i a4 = _mm_unpacklo_epi16(r4, r5);
  const __m128i a5 = _mm_unpackhi_epi16(r4, r5);
  const __m128i a6 = _mm_unpacklo_epi16(r6, r7);
  const __m128i a7 = _mm_unpackhi_epi16(r6, r7);
  const __m128i b0 = _mm_unpacklo_epi32(a0, a2);
  const __m128i b1 = _mm_unpackhi_epi32(a0, a2);
  const __m128i b2 = _mm_unpacklo_epi32(a1, a3);
  const __m128i b3 = _mm_unpackhi_epi32(a1, a3);
  const __m128i b4 = _mm_unpacklo_epi32(a4, a6);
  const __m128i b5 = _mm_unpackhi_epi32(a4, a6);
  const __m128i b6 = _mm_unpacklo_epi32(a5, a7);
  const __m128i b7 = _mm_unpackhi_epi32(a5, a7);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), _mm_unpacklo_epi64(b0, b4));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 8), _mm_unpackhi_epi64(b0, b4));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16), _mm_unpacklo_epi64(b1, b5));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 24), _mm_unpackhi_epi64(b1, b5));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 32), _mm_unpacklo_epi64(b2, b6));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 40), _mm_unpackhi_epi64(b2, b6));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 48), _mm_unpacklo_epi64(b3, b7));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 56), _mm_unpackhi_epi64(b3, b7));
}

inline void Transpose4x4Float(const float *src, std::size_t src_stride, float *dst,
                              std::size_t dst_stride) {
  __m128 row0 = _mm_loadu_ps(src);
  __m128 row1 = _mm_loadu_ps(src + src_stride);
  __m128 row2 = _mm_loadu_ps(src + 2 * src_stride);
  __m128 row3 = _mm_loadu_ps(src + 3 * src_stride);
  _MM_TRANSPOSE4_PS(row0, row1, row2, row3);
  _mm_storeu_ps(dst, row0);
  _mm_storeu_ps(dst + dst_stride, row1);
  _mm_storeu_ps(dst + 2 * dst_stride, row2);
  _mm_storeu_ps(dst + 3 * dst_stride, row3);
}

inline void Transpose4x4Double(const double *src, std::size_t src_stride, double *dst,
                               std::size_t dst_stride) {
  const __m256d row0 = _mm256_loadu_pd(src);
  const __m256d row1 = _mm256_loadu_pd(src + src_stride);
  const __m256d row2 = _mm256_loadu_pd(src + 2 * src_stride);
  const __m256d row3 = _mm256_loadu_pd(src + 3 * src_stride);
  const __m256d low01 = _mm256_unpacklo_pd(row0, row1);
  const __m256d high01 = _mm256_unpackhi_pd(row0, row1);
  const __m256d low23 = _mm256_unpacklo_pd(row2, row3);
  const __m256d high23 = _mm256_unpackhi_pd(row2, row3);
  _mm256_storeu_pd(dst, _mm256_permute2f128_pd(low01, low23, 0x20));
  _mm256_storeu_pd(dst + dst_stride, _mm256_permute2f128_pd(high01, high23, 0x20));
  _mm256_storeu_pd(dst + 2 * dst_stride, _mm256_permute2f128_pd(low01, low23, 0x31));
  _mm256_storeu_pd(dst + 3 * dst_stride, _mm256_permute2f128_pd(high01, high23, 0x31));
}

template <bool Bfloat16>
void PackTransposeHalfToFloat32(const std::uint16_t *src, std::size_t src_stride, float *dst,
                                std::size_t dst_rows, std::size_t dst_cols) {
  alignas(16) std::uint16_t tile[64];
  std::size_t row = 0;
  for (; row + 8 <= dst_rows; row += 8) {
    std::size_t column = 0;
    for (; column + 8 <= dst_cols; column += 8) {
      Transpose8x8U16(src + column * src_stride + row, src_stride, tile);
      for (std::size_t tile_row = 0; tile_row < 8; ++tile_row) {
        _mm256_storeu_ps(dst + (row + tile_row) * dst_cols + column,
                         WidenHalf8<Bfloat16>(tile + tile_row * 8));
      }
    }
    for (; column < dst_cols; ++column) {
      for (std::size_t tile_row = 0; tile_row < 8; ++tile_row) {
        dst[(row + tile_row) * dst_cols + column] =
            ReadHalf<Bfloat16>(src + column * src_stride + row + tile_row);
      }
    }
  }
  for (; row < dst_rows; ++row) {
    for (std::size_t column = 0; column < dst_cols; ++column) {
      dst[row * dst_cols + column] = ReadHalf<Bfloat16>(src + column * src_stride + row);
    }
  }
}

inline float HorizontalSum(__m256 value) {
  const __m128 low = _mm256_castps256_ps128(value);
  const __m128 high = _mm256_extractf128_ps(value, 1);
  __m128 sum = _mm_add_ps(low, high);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

template <typename Source> inline __m256 LoadSkinny8(const Source *values) {
  if constexpr (std::is_same_v<Source, float>) {
    return _mm256_loadu_ps(values);
  } else {
    return WidenHalf8<false>(values);
  }
}

template <typename Source> inline float LoadSkinny1(const Source *value) {
  if constexpr (std::is_same_v<Source, float>) {
    return *value;
  } else {
    return ReadHalf<false>(value);
  }
}

template <typename Source>
void GemmSkinnyM1Range(std::size_t N, std::size_t K, float alpha, const Source *A, const Source *B,
                       float beta, const float *C, float *Y, std::size_t begin, std::size_t end) {
  // Walking all K rows for each narrow column tile repeatedly evicts B's
  // translations. Reuse a bounded row slab across the worker's column range.
  // Four FP32 rows limit concurrent strided streams; retain the FP16 slab.
  constexpr std::size_t kDepthBlock = std::is_same_v<Source, float> ? 4 : 32;
  for (std::size_t k0 = 0; k0 < K; k0 += kDepthBlock) {
    const std::size_t kend = k0 + std::min(kDepthBlock, K - k0);
    std::size_t n = begin;
    for (; n + 64 <= end; n += 64) {
      __m256 acc[8];
      for (std::size_t lane = 0; lane < 8; ++lane) {
        acc[lane] = k0 == 0 ? _mm256_setzero_ps() : _mm256_loadu_ps(Y + n + lane * 8);
      }
      for (std::size_t k = k0; k < kend; ++k) {
        const __m256 a = _mm256_set1_ps(LoadSkinny1(A + k));
        if (k + 4 < kend) {
          for (std::size_t offset = 0; offset < 64; offset += 64 / sizeof(Source)) {
            PrefetchT0(B + (k + 4) * N + n + offset);
          }
        }
        for (std::size_t lane = 0; lane < 8; ++lane) {
          acc[lane] = _mm256_fmadd_ps(a, LoadSkinny8(B + k * N + n + lane * 8), acc[lane]);
        }
      }
      for (std::size_t lane = 0; lane < 8; ++lane) {
        _mm256_storeu_ps(Y + n + lane * 8, acc[lane]);
      }
    }
    for (; n + 8 <= end; n += 8) {
      __m256 acc = k0 == 0 ? _mm256_setzero_ps() : _mm256_loadu_ps(Y + n);
      for (std::size_t k = k0; k < kend; ++k) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(LoadSkinny1(A + k)), LoadSkinny8(B + k * N + n), acc);
      }
      _mm256_storeu_ps(Y + n, acc);
    }
    for (; n < end; ++n) {
      float acc = k0 == 0 ? 0.0f : Y[n];
      for (std::size_t k = k0; k < kend; ++k) {
        acc += LoadSkinny1(A + k) * LoadSkinny1(B + k * N + n);
      }
      Y[n] = acc;
    }
  }
  const bool has_bias = C != nullptr && beta != 0.0f;
  const __m256 valpha = _mm256_set1_ps(alpha);
  const __m256 vbeta = _mm256_set1_ps(beta);
  std::size_t n = begin;
  for (; n + 8 <= end; n += 8) {
    __m256 value = _mm256_mul_ps(valpha, _mm256_loadu_ps(Y + n));
    if (has_bias) {
      value = _mm256_add_ps(value, _mm256_mul_ps(vbeta, _mm256_loadu_ps(C + n)));
    }
    _mm256_storeu_ps(Y + n, value);
  }
  for (; n < end; ++n) {
    Y[n] = alpha * Y[n] + (has_bias ? beta * C[n] : 0.0f);
  }
}

template <bool Bfloat16>
void GemmHalfSkinnyM(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                     const std::uint16_t *A, const std::uint16_t *B, float *Y) {
  constexpr std::size_t kColumns = 16;
  const std::size_t panels = (N + kColumns - 1) / kColumns;
  const double cost = static_cast<double>(M) * kColumns * K / 32768.0;
  ExecuteRanges(static_cast<std::int64_t>(panels), cost, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t panel = begin; panel < end; ++panel) {
      const std::size_t n0 = static_cast<std::size_t>(panel) * kColumns;
      const std::size_t columns = std::min(kColumns, N - n0);
      if (columns == kColumns) {
        __m256 accumulators0[kGemmAVX2MR];
        __m256 accumulators1[kGemmAVX2MR];
        for (std::size_t row = 0; row < M; ++row) {
          accumulators0[row] = _mm256_setzero_ps();
          accumulators1[row] = _mm256_setzero_ps();
        }
        for (std::size_t depth = 0; depth < K; ++depth) {
          const __m256 vb0 = WidenHalf8<Bfloat16>(B + depth * N + n0);
          const __m256 vb1 = WidenHalf8<Bfloat16>(B + depth * N + n0 + 8);
          for (std::size_t row = 0; row < M; ++row) {
            const float a = ReadHalf<Bfloat16>(trans_a ? A + depth * M + row : A + row * K + depth);
            const __m256 va = _mm256_set1_ps(a);
            accumulators0[row] = _mm256_fmadd_ps(va, vb0, accumulators0[row]);
            accumulators1[row] = _mm256_fmadd_ps(va, vb1, accumulators1[row]);
          }
        }
        const __m256 valpha = _mm256_set1_ps(alpha);
        for (std::size_t row = 0; row < M; ++row) {
          _mm256_storeu_ps(Y + row * N + n0, _mm256_mul_ps(valpha, accumulators0[row]));
          _mm256_storeu_ps(Y + row * N + n0 + 8, _mm256_mul_ps(valpha, accumulators1[row]));
        }
      } else {
        if (N == 2 && !trans_a) {
          const __m256i duplicate_pairs = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
          for (std::size_t row = 0; row < M; ++row) {
            __m256 accumulator = _mm256_setzero_ps();
            const std::uint16_t *arow = A + row * K;
            std::size_t depth = 0;
            for (; depth + 4 <= K; depth += 4) {
              const __m128i ah = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(arow + depth));
              const __m128 a4 = [&] {
                if constexpr (Bfloat16) {
                  return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(ah), 16));
                } else {
                  return _mm_cvtph_ps(ah);
                }
              }();
              const __m256 a =
                  _mm256_permutevar8x32_ps(_mm256_castps128_ps256(a4), duplicate_pairs);
              const __m256 b = WidenHalf8<Bfloat16>(B + depth * N + n0);
              accumulator = _mm256_fmadd_ps(a, b, accumulator);
            }
            alignas(32) float lanes[8];
            _mm256_store_ps(lanes, accumulator);
            float sum0 = lanes[0] + lanes[2] + lanes[4] + lanes[6];
            float sum1 = lanes[1] + lanes[3] + lanes[5] + lanes[7];
            for (; depth < K; ++depth) {
              const float a = ReadHalf<Bfloat16>(arow + depth);
              sum0 += a * ReadHalf<Bfloat16>(B + depth * N + n0);
              sum1 += a * ReadHalf<Bfloat16>(B + depth * N + n0 + 1);
            }
            Y[row * N + n0] = alpha * sum0;
            Y[row * N + n0 + 1] = alpha * sum1;
          }
          continue;
        }
        float accumulators[kGemmAVX2MR][kColumns] = {};
        for (std::size_t depth = 0; depth < K; ++depth) {
          float bvalues[kColumns];
          for (std::size_t column = 0; column < columns; ++column) {
            bvalues[column] = ReadHalf<Bfloat16>(B + depth * N + n0 + column);
          }
          for (std::size_t row = 0; row < M; ++row) {
            const float a = ReadHalf<Bfloat16>(trans_a ? A + depth * M + row : A + row * K + depth);
            for (std::size_t column = 0; column < columns; ++column) {
              accumulators[row][column] += a * bvalues[column];
            }
          }
        }
        for (std::size_t row = 0; row < M; ++row) {
          for (std::size_t column = 0; column < columns; ++column) {
            Y[row * N + n0 + column] = alpha * accumulators[row][column];
          }
        }
      }
    }
  });
}

template <bool Bfloat16>
void GemmHalfSkinnyN(std::size_t M, std::size_t K, float alpha, const std::uint16_t *A,
                     const std::uint16_t *B, float *Y) {
  const double cost = static_cast<double>(K) / 32768.0;
  ExecuteRanges(static_cast<std::int64_t>(M), cost, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
      const std::uint16_t *a = A + static_cast<std::size_t>(row) * K;
      __m256 accumulator = _mm256_setzero_ps();
      std::size_t depth = 0;
      for (; depth + 8 <= K; depth += 8) {
        accumulator = _mm256_fmadd_ps(WidenHalf8<Bfloat16>(a + depth),
                                      WidenHalf8<Bfloat16>(B + depth), accumulator);
      }
      float sum = HorizontalSum(accumulator);
      for (; depth < K; ++depth) {
        sum += ReadHalf<Bfloat16>(a + depth) * ReadHalf<Bfloat16>(B + depth);
      }
      Y[row] = alpha * sum;
    }
  });
}

template <bool Bfloat16, std::size_t MR>
void GemmMicroTile_AVX2HalfImpl(std::size_t nb, std::size_t K, float alpha, float beta,
                                const std::uint16_t *Bmat, std::size_t N, const float *Crow_base,
                                std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                                std::size_t n0, GemmAccumMode mode, const std::uint16_t *Apack) {
  static_assert(MR >= 1 && MR <= kGemmAVX2MR);
  const __m256 valpha = _mm256_set1_ps(alpha);
  const __m256 vbeta = _mm256_set1_ps(beta);
  const bool alpha_is_one = alpha == 1.0f;
  const bool beta_is_one = beta == 1.0f;
  std::size_t n = 0;
  for (; n + 16 <= nb; n += 16) {
    __m256 acc0[MR];
    __m256 acc1[MR];
    for (std::size_t row = 0; row < MR; ++row) {
      acc0[row] = _mm256_setzero_ps();
      acc1[row] = _mm256_setzero_ps();
    }
    for (std::size_t depth = 0; depth < K; ++depth) {
      const std::uint16_t *b = Bmat + depth * N + n0 + n;
      const __m256 vb0 = WidenHalf8<Bfloat16>(b);
      const __m256 vb1 = WidenHalf8<Bfloat16>(b + 8);
      if (depth + kGemmPrefetchDistanceK < K) {
        PrefetchT0(b + kGemmPrefetchDistanceK * N);
      }
      for (std::size_t row = 0; row < MR; ++row) {
        const __m256 va = _mm256_set1_ps(ReadHalf<Bfloat16>(Apack + row * K + depth));
        acc0[row] = _mm256_fmadd_ps(va, vb0, acc0[row]);
        acc1[row] = _mm256_fmadd_ps(va, vb1, acc1[row]);
      }
    }
    for (std::size_t row = 0; row < MR; ++row) {
      float *y = Yrow_base + row * Ystride + n0 + n;
      __m256 result0 = alpha_is_one ? acc0[row] : _mm256_mul_ps(valpha, acc0[row]);
      __m256 result1 = alpha_is_one ? acc1[row] : _mm256_mul_ps(valpha, acc1[row]);
      if (mode == GemmAccumMode::kInitBias) {
        const float *c = Crow_base + row * Cstride + n0 + n;
        const __m256 c0 = _mm256_loadu_ps(c);
        const __m256 c1 = _mm256_loadu_ps(c + 8);
        result0 = _mm256_add_ps(result0, beta_is_one ? c0 : _mm256_mul_ps(vbeta, c0));
        result1 = _mm256_add_ps(result1, beta_is_one ? c1 : _mm256_mul_ps(vbeta, c1));
      } else if (mode == GemmAccumMode::kAccumulate) {
        result0 = _mm256_add_ps(result0, _mm256_loadu_ps(y));
        result1 = _mm256_add_ps(result1, _mm256_loadu_ps(y + 8));
      }
      _mm256_storeu_ps(y, result0);
      _mm256_storeu_ps(y + 8, result1);
    }
  }
  if (n < nb) {
    if constexpr (Bfloat16) {
      GemmMicroTile_ScalarBf16(MR, nb - n, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                               Ystride, n0 + n, mode, Apack);
    } else {
      GemmMicroTile_ScalarFp16(MR, nb - n, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                               Ystride, n0 + n, mode, Apack);
    }
  }
}

} // namespace

void GemmSkinnyM1Range_AVX2_F32(std::size_t N, std::size_t K, float alpha, const float *A,
                                const float *B, float beta, const float *C, float *Y,
                                std::size_t begin, std::size_t end) {
  GemmSkinnyM1Range(N, K, alpha, A, B, beta, C, Y, begin, end);
}

template <typename Weight>
void GemmPreparedBRowRangeImpl(std::size_t n, std::size_t k, float alpha, const float *a,
                               const Weight *packed_b, float beta, const float *c, float *y,
                               std::size_t begin, std::size_t end) {
  constexpr std::size_t width = detail::GemmPreparedBPanelWidth<Weight>();
  constexpr std::size_t group = 64 / width;
  constexpr std::size_t vectors = width / 8;
  const __m256 valpha = _mm256_set1_ps(alpha);
  const __m256 vbeta = _mm256_set1_ps(beta);
  std::size_t panel = begin;
  for (; panel + group <= end && panel + group <= n / width; panel += group) {
    __m256 sums[8];
    for (auto &sum : sums) {
      sum = _mm256_setzero_ps();
    }
    const Weight *b = packed_b + panel * width * k;
    for (std::size_t depth = 0; depth < k; ++depth) {
      const __m256 x = _mm256_broadcast_ss(a + depth);
      for (std::size_t i = 0; i < 8; ++i) {
        const Weight *w = b + (i / vectors * k + depth) * width + i % vectors * 8;
        sums[i] = _mm256_fmadd_ps(x, LoadPrepared8(w), sums[i]);
      }
    }
    for (std::size_t i = 0; i < 8; ++i) {
      const std::size_t col = panel * width + i * 8;
      __m256 result = _mm256_mul_ps(valpha, sums[i]);
      if (c != nullptr) {
        result = _mm256_add_ps(result, _mm256_mul_ps(vbeta, _mm256_loadu_ps(c + col)));
      }
      _mm256_storeu_ps(y + col, result);
    }
  }
  for (; panel < end; ++panel) {
    const std::size_t col = panel * width;
    const auto columns = std::min(width, n - col);
    const float *bias = c == nullptr ? nullptr : c + col;
    const auto mode = c == nullptr ? GemmAccumMode::kInitZero : GemmAccumMode::kInitBias;
    if constexpr (std::is_same_v<Weight, float>) {
      GemmMicroTile_AVX2FMA_F32(1, columns, k, alpha, beta, packed_b + col * k, width, bias, 0,
                                y + col, n, 0, mode, a);
    }
#ifdef ML_CPU_COMPUTE_HAVE_F16C
    else {
      GemmMicroTile_AVX2F16CPreparedF32(1, columns, k, alpha, beta, packed_b + col * k, width, bias,
                                        0, y + col, n, mode, a);
    }
#endif
  }
}

void GemmPreparedBRowRange_AVX2_F32(std::size_t n, std::size_t k, float alpha, const float *a,
                                    const float *packed_b, float beta, const float *c, float *y,
                                    std::size_t begin, std::size_t end) {
  GemmPreparedBRowRangeImpl(n, k, alpha, a, packed_b, beta, c, y, begin, end);
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
void GemmPreparedBRowRange_AVX2_F32(std::size_t n, std::size_t k, float alpha, const float *a,
                                    const std::uint16_t *packed_b, float beta, const float *c,
                                    float *y, std::size_t begin, std::size_t end) {
  GemmPreparedBRowRangeImpl(n, k, alpha, a, packed_b, beta, c, y, begin, end);
}
#endif

void GemmSkinnyN1Range_AVX2_F32(std::size_t K, float alpha, const float *A, const float *B,
                                float beta, const float *C, float *Y, std::size_t begin,
                                std::size_t end) {
  const bool has_bias = C != nullptr && beta != 0.0f;
  for (std::size_t m = begin; m < end; ++m) {
    const float *a = A + m * K;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    std::size_t k = 0;
    for (; k + 32 <= K; k += 32) {
      acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(B + k), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(B + k + 8), acc1);
      acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 16), _mm256_loadu_ps(B + k + 16), acc2);
      acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 24), _mm256_loadu_ps(B + k + 24), acc3);
    }
    const __m256 sum01 = _mm256_add_ps(acc0, acc1);
    const __m256 sum23 = _mm256_add_ps(acc2, acc3);
    float sum = HorizontalSum(_mm256_add_ps(sum01, sum23));
    for (; k < K; ++k) {
      sum += a[k] * B[k];
    }
    Y[m] = alpha * sum + (has_bias ? beta * C[m] : 0.0f);
  }
}

void GemmSkinnyNRange_AVX2(std::size_t N, std::size_t K, float alpha, const float *A,
                           const float *B, float beta, const float *C, float *Y, std::size_t begin,
                           std::size_t end) {
  const __m256i offsets = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                             _mm256_set1_epi32(static_cast<int>(N)));
  for (std::size_t m = begin; m < end; ++m) {
    const float *a = A + m * K;
    for (std::size_t n = 0; n < N; ++n) {
      const float *b = B + n;
      __m256 acc0 = _mm256_setzero_ps();
      __m256 acc1 = _mm256_setzero_ps();
      std::size_t k = 0;
      for (; k + 16 <= K; k += 16) {
        const __m256 b0 = _mm256_i32gather_ps(b + k * N, offsets, 4);
        const __m256 b1 = _mm256_i32gather_ps(b + (k + 8) * N, offsets, 4);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), b0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), b1, acc1);
      }
      float sum = HorizontalSum(_mm256_add_ps(acc0, acc1));
      for (; k < K; ++k) {
        sum += a[k] * b[k * N];
      }
      const std::size_t index = m * N + n;
      Y[index] = alpha * sum + (C != nullptr && beta != 0.0f ? beta * C[index] : 0.0f);
    }
  }
}

inline __m128i RoundBFloat16(__m256 values) {
  const __m256i bits = _mm256_castps_si256(values);
  const __m256i upper = _mm256_srli_epi32(bits, 16);
  const __m256i rounding =
      _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(upper, _mm256_set1_epi32(1)));
  const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, rounding), 16);
  const __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff)),
                                            _mm256_set1_epi32(0x7f800000));
  const __m256i converted =
      _mm256_blendv_epi8(rounded, _mm256_or_si256(upper, _mm256_set1_epi32(0x40)), is_nan);
  return _mm_packus_epi32(_mm256_castsi256_si128(converted),
                          _mm256_extracti128_si256(converted, 1));
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
inline __m128i RoundFloat16(__m256 values) {
  const __m128i converted = _mm256_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  if (_mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_UNORD_Q)) == 0) {
    return converted;
  }
  const __m128i exponent = _mm_and_si128(converted, _mm_set1_epi16(0x7c00));
  const __m128i mantissa = _mm_and_si128(converted, _mm_set1_epi16(0x03ff));
  const __m128i is_nan = _mm_and_si128(_mm_cmpeq_epi16(exponent, _mm_set1_epi16(0x7c00)),
                                       _mm_cmpgt_epi16(mantissa, _mm_setzero_si128()));
  return _mm_or_si128(_mm_andnot_si128(_mm_and_si128(is_nan, _mm_set1_epi16(0x01ff)), converted),
                      _mm_and_si128(is_nan, _mm_set1_epi16(0x0200)));
}
#endif

template <GemmOutputConversion Conversion>
using ProductOutput =
    std::conditional_t<Conversion == GemmOutputConversion::kNone, float, std::uint16_t>;

template <GemmOutputConversion Conversion>
inline void StoreNarrowProduct(std::uint16_t *y, __m256 values, std::size_t count) {
  const __m128i rounded = [&] {
    if constexpr (Conversion == GemmOutputConversion::kBFloat16) {
      return RoundBFloat16(values);
    } else {
      static_assert(Conversion == GemmOutputConversion::kFloat16);
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      return RoundFloat16(values);
#endif
    }
  }();
  if (count == 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(y), rounded);
  } else {
    alignas(16) std::uint16_t tail[8];
    _mm_store_si128(reinterpret_cast<__m128i *>(tail), rounded);
    std::copy_n(tail, count, y);
  }
}

template <std::size_t MR, typename Weight>
void GemmMicroTile_AVX2FMA_F32Impl(std::size_t nb, std::size_t K, float alpha, float beta,
                                   const Weight *Bmat, std::size_t N, const float *Crow_base,
                                   std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                                   std::size_t n0, GemmAccumMode mode, const float *Apack) {
  static_assert(MR >= 1 && MR <= kGemmAVX2MR);
  const __m256 valpha = _mm256_set1_ps(alpha);
  const __m256 vbeta = _mm256_set1_ps(beta);
  const bool alpha_is_one = alpha == 1.0f;
  const bool beta_is_one = beta == 1.0f;
  std::size_t n = 0;
  for (; n + 16 <= nb; n += 16) {
    // Named accumulators keep GCC from storing the arrays to the stack on
    // every unrolled K iteration.
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
    const auto accumulate_k = [&](std::size_t k) {
      const Weight *Brow = Bmat + k * N + n0 + n;
      const __m256 vb0 = LoadPrepared8(Brow);
      const __m256 vb1 = LoadPrepared8(Brow + 8);
      if (k + kGemmPrefetchDistanceK < K) {
        PrefetchT0(Brow + kGemmPrefetchDistanceK * N);
      }
      const auto row = [&](std::size_t r, __m256 &lo, __m256 &hi) {
        const __m256 va = _mm256_set1_ps(Apack[r * K + k]);
        lo = _mm256_fmadd_ps(va, vb0, lo);
        hi = _mm256_fmadd_ps(va, vb1, hi);
      };
      row(0, c00, c01);
      if constexpr (MR >= 2) {
        row(1, c10, c11);
      }
      if constexpr (MR >= 3) {
        row(2, c20, c21);
      }
      if constexpr (MR >= 4) {
        row(3, c30, c31);
      }
      if constexpr (MR >= 5) {
        row(4, c40, c41);
      }
      if constexpr (MR >= 6) {
        row(5, c50, c51);
      }
    };
    std::size_t k = 0;
    // Unrolling the five- and six-row tiles can make GCC spill the accumulators.
    if constexpr (MR < kGemmIntelAVX2MR) {
      for (; k + 4 <= K; k += 4) {
        accumulate_k(k);
        accumulate_k(k + 1);
        accumulate_k(k + 2);
        accumulate_k(k + 3);
      }
    }
    for (; k < K; ++k) {
      accumulate_k(k);
    }
    const auto store_row = [&](std::size_t r, __m256 lo, __m256 hi) {
      float *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m256 res0 = alpha_is_one ? lo : _mm256_mul_ps(valpha, lo);
      __m256 res1 = alpha_is_one ? hi : _mm256_mul_ps(valpha, hi);
      if (mode == GemmAccumMode::kInitBias || mode == GemmAccumMode::kInitColumnBias) {
        const __m256 vc0 = mode == GemmAccumMode::kInitColumnBias
                               ? _mm256_set1_ps(Crow_base[r * Cstride])
                               : _mm256_loadu_ps(Crow_base + r * Cstride + n0 + n);
        const __m256 vc1 = mode == GemmAccumMode::kInitColumnBias
                               ? vc0
                               : _mm256_loadu_ps(Crow_base + r * Cstride + n0 + n + 8);
        res0 = _mm256_add_ps(res0, beta_is_one ? vc0 : _mm256_mul_ps(vbeta, vc0));
        res1 = _mm256_add_ps(res1, beta_is_one ? vc1 : _mm256_mul_ps(vbeta, vc1));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res0 = _mm256_add_ps(res0, _mm256_loadu_ps(Yrow));
        res1 = _mm256_add_ps(res1, _mm256_loadu_ps(Yrow + 8));
      }
      _mm256_storeu_ps(Yrow, res0);
      _mm256_storeu_ps(Yrow + 8, res1);
    };
    store_row(0, c00, c01);
    if constexpr (MR >= 2) {
      store_row(1, c10, c11);
    }
    if constexpr (MR >= 3) {
      store_row(2, c20, c21);
    }
    if constexpr (MR >= 4) {
      store_row(3, c30, c31);
    }
    if constexpr (MR >= 5) {
      store_row(4, c40, c41);
    }
    if constexpr (MR >= 6) {
      store_row(5, c50, c51);
    }
  }
  for (; n + 8 <= nb; n += 8) {
    __m256 acc[MR];
    for (std::size_t r = 0; r < MR; ++r) {
      acc[r] = _mm256_setzero_ps();
    }
    const auto accumulate_k = [&](std::size_t k) {
      const Weight *Brow = Bmat + k * N + n0 + n;
      const __m256 vb = LoadPrepared8(Brow);
      if (k + kGemmPrefetchDistanceK < K) {
        PrefetchT0(Brow + kGemmPrefetchDistanceK * N);
      }
      for (std::size_t r = 0; r < MR; ++r) {
        const __m256 va = _mm256_set1_ps(Apack[r * K + k]);
        acc[r] = _mm256_fmadd_ps(va, vb, acc[r]);
      }
    };
    std::size_t k = 0;
    for (; k + 4 <= K; k += 4) {
      accumulate_k(k);
      accumulate_k(k + 1);
      accumulate_k(k + 2);
      accumulate_k(k + 3);
    }
    for (; k < K; ++k) {
      accumulate_k(k);
    }
    for (std::size_t r = 0; r < MR; ++r) {
      float *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m256 res = alpha_is_one ? acc[r] : _mm256_mul_ps(valpha, acc[r]);
      if (mode == GemmAccumMode::kInitBias || mode == GemmAccumMode::kInitColumnBias) {
        const __m256 vc = mode == GemmAccumMode::kInitColumnBias
                              ? _mm256_set1_ps(Crow_base[r * Cstride])
                              : _mm256_loadu_ps(Crow_base + r * Cstride + n0 + n);
        res = _mm256_add_ps(res, beta_is_one ? vc : _mm256_mul_ps(vbeta, vc));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res = _mm256_add_ps(res, _mm256_loadu_ps(Yrow));
      }
      _mm256_storeu_ps(Yrow, res);
    }
  }
  if (n < nb) {
    const __m256i tail = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(nb - n)),
                                            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256 acc[MR];
    for (std::size_t r = 0; r < MR; ++r) {
      acc[r] = _mm256_setzero_ps();
    }
    for (std::size_t k = 0; k < K; ++k) {
      const auto *b = Bmat + k * N + n0 + n;
      const __m256 vb = [&] {
        if constexpr (std::is_same_v<Weight, float>) {
          return _mm256_maskload_ps(b, tail);
        } else {
          // Compact panels are padded to the full SIMD width.
          return LoadPrepared8(b);
        }
      }();
      for (std::size_t r = 0; r < MR; ++r) {
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(Apack[r * K + k]), vb, acc[r]);
      }
    }
    for (std::size_t r = 0; r < MR; ++r) {
      float *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m256 res = alpha_is_one ? acc[r] : _mm256_mul_ps(valpha, acc[r]);
      if (mode == GemmAccumMode::kInitBias || mode == GemmAccumMode::kInitColumnBias) {
        const __m256 vc = mode == GemmAccumMode::kInitColumnBias
                              ? _mm256_set1_ps(Crow_base[r * Cstride])
                              : _mm256_maskload_ps(Crow_base + r * Cstride + n0 + n, tail);
        res = _mm256_add_ps(res, beta_is_one ? vc : _mm256_mul_ps(vbeta, vc));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res = _mm256_add_ps(res, _mm256_maskload_ps(Yrow, tail));
      }
      _mm256_maskstore_ps(Yrow, tail, res);
    }
  }
}

template <std::size_t MR>
void GemmMicroTile_AVX2FMA_F64Impl(std::size_t nb, std::size_t K, double alpha, double beta,
                                   const double *Bmat, std::size_t N, const double *Crow_base,
                                   std::size_t Cstride, double *Yrow_base, std::size_t Ystride,
                                   std::size_t n0, GemmAccumMode mode, const double *Apack) {
  static_assert(MR >= 1 && MR <= kGemmAVX2MR);
  const __m256d valpha = _mm256_set1_pd(alpha);
  const __m256d vbeta = _mm256_set1_pd(beta);
  const bool alpha_is_one = alpha == 1.0;
  const bool beta_is_one = beta == 1.0;
  std::size_t n = 0;
  for (; n + 8 <= nb; n += 8) {
    __m256d acc0[MR];
    __m256d acc1[MR];
    for (std::size_t r = 0; r < MR; ++r) {
      acc0[r] = _mm256_setzero_pd();
      acc1[r] = _mm256_setzero_pd();
    }
    const auto accumulate_k = [&](std::size_t k) {
      const double *Brow = Bmat + k * N + n0 + n;
      const __m256d vb0 = _mm256_loadu_pd(Brow);
      const __m256d vb1 = _mm256_loadu_pd(Brow + 4);
      if (k + kGemmPrefetchDistanceK < K) {
        PrefetchT0(Brow + kGemmPrefetchDistanceK * N);
      }
      for (std::size_t r = 0; r < MR; ++r) {
        const __m256d va = _mm256_set1_pd(Apack[r * K + k]);
        acc0[r] = _mm256_fmadd_pd(va, vb0, acc0[r]);
        acc1[r] = _mm256_fmadd_pd(va, vb1, acc1[r]);
      }
    };
    std::size_t k = 0;
    for (; k + 4 <= K; k += 4) {
      accumulate_k(k);
      accumulate_k(k + 1);
      accumulate_k(k + 2);
      accumulate_k(k + 3);
    }
    for (; k < K; ++k) {
      accumulate_k(k);
    }
    for (std::size_t r = 0; r < MR; ++r) {
      double *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m256d res0 = alpha_is_one ? acc0[r] : _mm256_mul_pd(valpha, acc0[r]);
      __m256d res1 = alpha_is_one ? acc1[r] : _mm256_mul_pd(valpha, acc1[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const double *Crow = Crow_base + r * Cstride + n0 + n;
        const __m256d vc0 = _mm256_loadu_pd(Crow);
        const __m256d vc1 = _mm256_loadu_pd(Crow + 4);
        res0 = _mm256_add_pd(res0, beta_is_one ? vc0 : _mm256_mul_pd(vbeta, vc0));
        res1 = _mm256_add_pd(res1, beta_is_one ? vc1 : _mm256_mul_pd(vbeta, vc1));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res0 = _mm256_add_pd(res0, _mm256_loadu_pd(Yrow));
        res1 = _mm256_add_pd(res1, _mm256_loadu_pd(Yrow + 4));
      }
      _mm256_storeu_pd(Yrow, res0);
      _mm256_storeu_pd(Yrow + 4, res1);
    }
  }
  for (; n + 4 <= nb; n += 4) {
    __m256d acc[MR];
    for (std::size_t r = 0; r < MR; ++r) {
      acc[r] = _mm256_setzero_pd();
    }
    const auto accumulate_k = [&](std::size_t k) {
      const __m256d vb = _mm256_loadu_pd(Bmat + k * N + n0 + n);
      for (std::size_t r = 0; r < MR; ++r) {
        const __m256d va = _mm256_set1_pd(Apack[r * K + k]);
        acc[r] = _mm256_fmadd_pd(va, vb, acc[r]);
      }
    };
    std::size_t k = 0;
    for (; k + 4 <= K; k += 4) {
      accumulate_k(k);
      accumulate_k(k + 1);
      accumulate_k(k + 2);
      accumulate_k(k + 3);
    }
    for (; k < K; ++k) {
      accumulate_k(k);
    }
    for (std::size_t r = 0; r < MR; ++r) {
      double *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m256d res = alpha_is_one ? acc[r] : _mm256_mul_pd(valpha, acc[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const __m256d vc = _mm256_loadu_pd(Crow_base + r * Cstride + n0 + n);
        res = _mm256_add_pd(res, beta_is_one ? vc : _mm256_mul_pd(vbeta, vc));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res = _mm256_add_pd(res, _mm256_loadu_pd(Yrow));
      }
      _mm256_storeu_pd(Yrow, res);
    }
  }
  if (n < nb) {
    const __m256i tail = _mm256_cmpgt_epi64(_mm256_set1_epi64x(static_cast<long long>(nb - n)),
                                            _mm256_setr_epi64x(0, 1, 2, 3));
    __m256d acc[MR];
    for (std::size_t r = 0; r < MR; ++r) {
      acc[r] = _mm256_setzero_pd();
    }
    for (std::size_t k = 0; k < K; ++k) {
      const __m256d vb = _mm256_maskload_pd(Bmat + k * N + n0 + n, tail);
      for (std::size_t r = 0; r < MR; ++r) {
        acc[r] = _mm256_fmadd_pd(_mm256_set1_pd(Apack[r * K + k]), vb, acc[r]);
      }
    }
    for (std::size_t r = 0; r < MR; ++r) {
      double *Yrow = Yrow_base + r * Ystride + n0 + n;
      __m256d res = alpha_is_one ? acc[r] : _mm256_mul_pd(valpha, acc[r]);
      if (mode == GemmAccumMode::kInitBias) {
        const __m256d vc = _mm256_maskload_pd(Crow_base + r * Cstride + n0 + n, tail);
        res = _mm256_add_pd(res, beta_is_one ? vc : _mm256_mul_pd(vbeta, vc));
      } else if (mode == GemmAccumMode::kAccumulate) {
        res = _mm256_add_pd(res, _mm256_maskload_pd(Yrow, tail));
      }
      _mm256_maskstore_pd(Yrow, tail, res);
    }
  }
}

template <typename Weight>
void GemmMicroTileF32(std::size_t mr, std::size_t nb, std::size_t K, float alpha, float beta,
                      const Weight *Bmat, std::size_t N, const float *Crow_base,
                      std::size_t Cstride, float *Yrow_base, std::size_t Ystride, std::size_t n0,
                      GemmAccumMode mode, const float *Apack) {
  switch (mr) {
  case 1:
    return GemmMicroTile_AVX2FMA_F32Impl<1>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 2:
    return GemmMicroTile_AVX2FMA_F32Impl<2>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 3:
    return GemmMicroTile_AVX2FMA_F32Impl<3>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 4:
    return GemmMicroTile_AVX2FMA_F32Impl<4>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 5:
    return GemmMicroTile_AVX2FMA_F32Impl<5>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 6:
    return GemmMicroTile_AVX2FMA_F32Impl<6>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  default:
    if constexpr (std::is_same_v<Weight, float>) {
      return GemmMicroTile_Scalar_F32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                      Yrow_base, Ystride, n0, mode, Apack);
    } else {
      for (std::size_t row = 0; row < mr; ++row) {
        GemmMicroTile_AVX2FMA_F32Impl<1>(
            nb, K, alpha, beta, Bmat, N, Crow_base == nullptr ? nullptr : Crow_base + row * Cstride,
            Cstride, Yrow_base + row * Ystride, Ystride, n0, mode, Apack + row * K);
      }
    }
  }
}

void GemmMicroTile_AVX2FMA_F32(std::size_t mr, std::size_t nb, std::size_t K, float alpha,
                               float beta, const float *Bmat, std::size_t N, const float *Crow_base,
                               std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                               std::size_t n0, GemmAccumMode mode, const float *Apack) {
  GemmMicroTileF32(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base, Ystride, n0,
                   mode, Apack);
}

template <GemmOutputConversion Conversion, std::size_t Rows, bool Full, bool Accumulate = false>
void GemmPreparedBProductTile(std::size_t columns, std::size_t k, const float *a, const float *b,
                              std::size_t y_stride, ProductOutput<Conversion> *y) {
  static_assert(!Accumulate || Conversion == GemmOutputConversion::kNone);
  __m256 c00 = _mm256_setzero_ps(), c01 = c00, c02 = c00, c03 = c00;
  __m256 c10 = c00, c11 = c00, c12 = c00, c13 = c00;
  __m256 c20 = c00, c21 = c00, c22 = c00, c23 = c00;
  constexpr std::size_t width = detail::GemmPreparedBPanelWidth<float>();
  const bool paired = Full || columns > width;
  const float *second = b + k * width;
  for (std::size_t p = 0; p < k; ++p, b += width, a += Rows) {
    const __m256 x0 = _mm256_broadcast_ss(a);
    const __m256 x1 = Rows >= 2 ? _mm256_broadcast_ss(a + 1) : _mm256_setzero_ps();
    const __m256 x2 = Rows >= 3 ? _mm256_broadcast_ss(a + 2) : _mm256_setzero_ps();
    const auto step = [&](const float *w, __m256 &s0, __m256 &s1, __m256 &s2) {
      const __m256 v = _mm256_loadu_ps(w);
      s0 = _mm256_fmadd_ps(x0, v, s0);
      if constexpr (Rows >= 2) {
        s1 = _mm256_fmadd_ps(x1, v, s1);
      }
      if constexpr (Rows >= 3) {
        s2 = _mm256_fmadd_ps(x2, v, s2);
      }
    };
    step(b, c00, c10, c20);
    step(b + 8, c01, c11, c21);
    if (paired) {
      step(second, c02, c12, c22);
      step(second + 8, c03, c13, c23);
      second += width;
    }
  }
  const auto store = [columns](auto *row, __m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    const auto write = [&](std::size_t col, __m256 values) {
      if (!Full && col >= columns) {
        return;
      }
      const auto count = Full ? 8 : std::min<std::size_t>(8, columns - col);
      if constexpr (Conversion == GemmOutputConversion::kNone) {
        if (count == 8) {
          if constexpr (Accumulate) {
            values = _mm256_add_ps(values, _mm256_loadu_ps(row + col));
          }
          _mm256_storeu_ps(row + col, values);
        } else {
          const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(count)),
                                               _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
          if constexpr (Accumulate) {
            values = _mm256_add_ps(values, _mm256_maskload_ps(row + col, mask));
          }
          _mm256_maskstore_ps(row + col, mask, values);
        }
      } else {
        StoreNarrowProduct<Conversion>(row + col, values, count);
      }
    };
    write(0, v0);
    write(8, v1);
    write(16, v2);
    write(24, v3);
  };
  store(y, c00, c01, c02, c03);
  if constexpr (Rows >= 2) {
    store(y + y_stride, c10, c11, c12, c13);
  }
  if constexpr (Rows >= 3) {
    store(y + 2 * y_stride, c20, c21, c22, c23);
  }
}

template <GemmOutputConversion Conversion, bool Accumulate = false>
void GemmPreparedBProductPanel(std::size_t m, std::size_t columns, std::size_t k, const float *a,
                               const float *b, std::size_t y_stride, ProductOutput<Conversion> *y) {
  const bool full = columns == 2 * detail::GemmPreparedBPanelWidth<float>();
  std::size_t row = 0;
  for (; row + kGemmPreparedBWideRowsAVX2 <= m; row += kGemmPreparedBWideRowsAVX2) {
    if (full) {
      GemmPreparedBProductTile<Conversion, 3, true, Accumulate>(columns, k, a + row * k, b,
                                                                y_stride, y + row * y_stride);
    } else {
      GemmPreparedBProductTile<Conversion, 3, false, Accumulate>(columns, k, a + row * k, b,
                                                                 y_stride, y + row * y_stride);
    }
  }
  if (m - row == 1) {
    GemmPreparedBProductTile<Conversion, 1, false, Accumulate>(columns, k, a + row * k, b, y_stride,
                                                               y + row * y_stride);
  } else if (m - row == 2) {
    GemmPreparedBProductTile<Conversion, 2, false, Accumulate>(columns, k, a + row * k, b, y_stride,
                                                               y + row * y_stride);
  }
}

void GemmPreparedBProductPanel_AVX2(std::size_t m, std::size_t columns, std::size_t k,
                                    const float *a, const float *b, std::size_t y_stride,
                                    float *y) {
  GemmPreparedBProductPanel<GemmOutputConversion::kNone>(m, columns, k, a, b, y_stride, y);
}

void GemmPreparedBProductPanelAccumulate_AVX2(std::size_t m, std::size_t columns, std::size_t k,
                                              const float *a, const float *b, std::size_t y_stride,
                                              float *y) {
  GemmPreparedBProductPanel<GemmOutputConversion::kNone, true>(m, columns, k, a, b, y_stride, y);
}

void GemmPreparedBProductPanelBF16_AVX2(std::size_t m, std::size_t columns, std::size_t k,
                                        const float *a, const float *b, std::size_t y_stride,
                                        std::uint16_t *y) {
  GemmPreparedBProductPanel<GemmOutputConversion::kBFloat16>(m, columns, k, a, b, y_stride, y);
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
void GemmPreparedBProductPanelF16_F16C(std::size_t m, std::size_t columns, std::size_t k,
                                       const float *a, const float *b, std::size_t y_stride,
                                       std::uint16_t *y) {
  GemmPreparedBProductPanel<GemmOutputConversion::kFloat16>(m, columns, k, a, b, y_stride, y);
}

void GemmWidenPreparedBStripe_F16C(std::size_t k, const std::uint16_t *b, float *panel) {
  constexpr std::size_t width = detail::GemmPreparedBPanelWidth<float>();
  constexpr std::size_t stride = detail::GemmPreparedBPanelWidth<std::uint16_t>();
  for (std::size_t depth = 0; depth < k; ++depth) {
    _mm256_storeu_ps(panel + depth * width, WidenHalf8<false>(b + depth * stride));
    _mm256_storeu_ps(panel + depth * width + 8, WidenHalf8<false>(b + depth * stride + 8));
  }
}

void GemmMicroTile_AVX2F16CPreparedF32(std::size_t mr, std::size_t nb, std::size_t k, float alpha,
                                       float beta, const std::uint16_t *b, std::size_t b_stride,
                                       const float *c, std::size_t c_stride, float *y,
                                       std::size_t y_stride, GemmAccumMode mode, const float *a) {
  GemmMicroTileF32(mr, nb, k, alpha, beta, b, b_stride, c, c_stride, y, y_stride, 0, mode, a);
}

bool GemmIsExactlyFloat16_F16C(const float *values, std::size_t count) {
  const __m256i absolute_mask = _mm256_set1_epi32(0x7fffffff);
  const __m256i maximum = _mm256_set1_epi32(std::bit_cast<int>(65504.0f));
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 value = _mm256_loadu_ps(values + i);
    const __m256i bits = _mm256_castps_si256(value);
    const __m256i abs_bits = _mm256_and_si256(bits, absolute_mask);
    if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(abs_bits, maximum))) {
      return false;
    }
    const auto encoded = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto decoded = _mm256_castps_si256(_mm256_cvtph_ps(encoded));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(bits, decoded)) != -1) {
      return false;
    }
  }
  for (; i < count; ++i) {
    const float value = values[i];
    if (!std::isfinite(value) || std::bit_cast<std::uint32_t>(value) !=
                                     std::bit_cast<std::uint32_t>(detail::Float16BitsToFloat(
                                         detail::FloatToFloat16Bits(value)))) {
      return false;
    }
  }
  return true;
}
#endif

void GemmMicroTile_AVX2FMA_F64(std::size_t mr, std::size_t nb, std::size_t K, double alpha,
                               double beta, const double *Bmat, std::size_t N,
                               const double *Crow_base, std::size_t Cstride, double *Yrow_base,
                               std::size_t Ystride, std::size_t n0, GemmAccumMode mode,
                               const double *Apack) {
  switch (mr) {
  case 1:
    return GemmMicroTile_AVX2FMA_F64Impl<1>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 2:
    return GemmMicroTile_AVX2FMA_F64Impl<2>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 3:
    return GemmMicroTile_AVX2FMA_F64Impl<3>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 4:
    return GemmMicroTile_AVX2FMA_F64Impl<4>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 5:
    return GemmMicroTile_AVX2FMA_F64Impl<5>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  case 6:
    return GemmMicroTile_AVX2FMA_F64Impl<6>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                            Yrow_base, Ystride, n0, mode, Apack);
  default:
    return GemmMicroTile_Scalar_F64(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                                    Ystride, n0, mode, Apack);
  }
}

void GemmConvertBFloat16ToFloat32_AVX2(const std::uint16_t *src, float *dst, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
    // BF16 -> FP32 is a zero-extend to 32 bits followed by a 16-bit left shift.
    const __m256i widened = _mm256_slli_epi32(_mm256_cvtepu16_epi32(halves), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(widened));
  }
  for (; i < n; ++i) {
    dst[i] = detail::Bfloat16BitsToFloat(src[i]);
  }
}

void GemmPackTransposeFloat32_AVX2(const float *src, std::size_t src_stride, float *dst,
                                   std::size_t dst_rows, std::size_t dst_cols) {
  std::size_t row = 0;
  for (; row + 4 <= dst_rows; row += 4) {
    std::size_t column = 0;
    for (; column + 4 <= dst_cols; column += 4) {
      Transpose4x4Float(src + column * src_stride + row, src_stride, dst + row * dst_cols + column,
                        dst_cols);
    }
    for (; column < dst_cols; ++column) {
      for (std::size_t tile_row = 0; tile_row < 4; ++tile_row) {
        dst[(row + tile_row) * dst_cols + column] = src[column * src_stride + row + tile_row];
      }
    }
  }
  for (; row < dst_rows; ++row) {
    for (std::size_t column = 0; column < dst_cols; ++column) {
      dst[row * dst_cols + column] = src[column * src_stride + row];
    }
  }
}

void GemmPackTransposeFloat64_AVX2(const double *src, std::size_t src_stride, double *dst,
                                   std::size_t dst_rows, std::size_t dst_cols) {
  std::size_t row = 0;
  for (; row + 4 <= dst_rows; row += 4) {
    std::size_t column = 0;
    for (; column + 4 <= dst_cols; column += 4) {
      Transpose4x4Double(src + column * src_stride + row, src_stride, dst + row * dst_cols + column,
                         dst_cols);
    }
    for (; column < dst_cols; ++column) {
      for (std::size_t tile_row = 0; tile_row < 4; ++tile_row) {
        dst[(row + tile_row) * dst_cols + column] = src[column * src_stride + row + tile_row];
      }
    }
  }
  for (; row < dst_rows; ++row) {
    for (std::size_t column = 0; column < dst_cols; ++column) {
      dst[row * dst_cols + column] = src[column * src_stride + row];
    }
  }
}

void GemmPackTransposeBFloat16ToFloat32_AVX2(const std::uint16_t *src, std::size_t src_stride,
                                             float *dst, std::size_t dst_rows,
                                             std::size_t dst_cols) {
  PackTransposeHalfToFloat32<true>(src, src_stride, dst, dst_rows, dst_cols);
}

void GemmConvertFloat32ToBFloat16_AVX2(const float *src, std::uint16_t *dst, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), RoundBFloat16(_mm256_loadu_ps(src + i)));
  }
  for (; i < n; ++i) {
    dst[i] = detail::FloatToBFloat16Bits(src[i]);
  }
}

void GemmDecodeFloat8ToFloat32_AVX2(const float *table, const std::uint8_t *src, float *dst,
                                    std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    // Load eight Float8 bytes, zero-extend the indices to 32 bits, and gather
    // the exact decoded float32 values from the per-format table.
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i));
    const __m256i indices = _mm256_cvtepu8_epi32(bytes);
    _mm256_storeu_ps(dst + i, _mm256_i32gather_ps(table, indices, 4));
  }
  for (; i < n; ++i) {
    dst[i] = table[src[i]];
  }
}

void GemmMicroTile_AVX2BF16(std::size_t mr, std::size_t nb, std::size_t K, float alpha, float beta,
                            const std::uint16_t *Bmat, std::size_t N, const float *Crow_base,
                            std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                            std::size_t n0, GemmAccumMode mode, const std::uint16_t *Apack) {
  switch (mr) {
  case 1:
    return GemmMicroTile_AVX2HalfImpl<true, 1>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                               Yrow_base, Ystride, n0, mode, Apack);
  case 2:
    return GemmMicroTile_AVX2HalfImpl<true, 2>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                               Yrow_base, Ystride, n0, mode, Apack);
  case 3:
    return GemmMicroTile_AVX2HalfImpl<true, 3>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                               Yrow_base, Ystride, n0, mode, Apack);
  case 4:
    return GemmMicroTile_AVX2HalfImpl<true, 4>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                               Yrow_base, Ystride, n0, mode, Apack);
  case 5:
    return GemmMicroTile_AVX2HalfImpl<true, 5>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                               Yrow_base, Ystride, n0, mode, Apack);
  case 6:
    return GemmMicroTile_AVX2HalfImpl<true, 6>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                               Yrow_base, Ystride, n0, mode, Apack);
  default:
    return GemmMicroTile_ScalarBf16(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                                    Ystride, n0, mode, Apack);
  }
}

void GemmBfloat16SkinnyM_AVX2_FMA(bool trans_a, std::size_t M, std::size_t N, std::size_t K,
                                  float alpha, const std::uint16_t *A, const std::uint16_t *B,
                                  float *Y) {
  GemmHalfSkinnyM<true>(trans_a, M, N, K, alpha, A, B, Y);
}

void GemmBfloat16SkinnyN_AVX2_FMA(std::size_t M, std::size_t K, float alpha, const std::uint16_t *A,
                                  const std::uint16_t *B, float *Y) {
  GemmHalfSkinnyN<true>(M, K, alpha, A, B, Y);
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
void GemmConvertFloat16ToFloat32_F16C(const std::uint16_t *src, float *dst, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(halves));
  }
  for (; i < n; ++i) {
    dst[i] = detail::Float16BitsToFloat(src[i]);
  }
}

void GemmPackTransposeFloat16ToFloat32_F16C(const std::uint16_t *src, std::size_t src_stride,
                                            float *dst, std::size_t dst_rows,
                                            std::size_t dst_cols) {
  PackTransposeHalfToFloat32<false>(src, src_stride, dst, dst_rows, dst_cols);
}

void GemmConvertFloat32ToFloat16_F16C(const float *src, std::uint16_t *dst, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), RoundFloat16(_mm256_loadu_ps(src + i)));
  }
  for (; i < n; ++i) {
    dst[i] = detail::FloatToFloat16Bits(src[i]);
  }
}

void GemmAddBiasConvertFloat32ToFloat16_F16C(const float *src, const float *bias,
                                             std::uint16_t *dst, std::size_t rows,
                                             std::size_t columns, float beta,
                                             std::size_t bias_row_stride,
                                             std::size_t bias_column_stride) {
  const __m256 beta_vector = _mm256_set1_ps(beta);
  for (std::size_t row = 0; row < rows; ++row) {
    const float *src_row = src + row * columns;
    const float *bias_row = bias + row * bias_row_stride;
    std::uint16_t *dst_row = dst + row * columns;
    std::size_t column = 0;
    for (; column + 8 <= columns; column += 8) {
      const __m256 bias_values = bias_column_stride == 0 ? _mm256_set1_ps(bias_row[0])
                                                         : _mm256_loadu_ps(bias_row + column);
      const __m256 values =
          _mm256_add_ps(_mm256_loadu_ps(src_row + column), _mm256_mul_ps(beta_vector, bias_values));
      const __m128i halves = _mm256_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + column), halves);
      const int nan_mask = _mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_UNORD_Q));
      if (nan_mask != 0) {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, values);
        for (int lane = 0; lane < 8; ++lane) {
          if ((nan_mask & (1 << lane)) != 0) {
            dst_row[column + static_cast<std::size_t>(lane)] =
                detail::FloatToFloat16Bits(lanes[lane]);
          }
        }
      }
    }
    for (; column < columns; ++column) {
      const float bias_value =
          bias_column_stride == 0 ? bias_row[0] : bias_row[column * bias_column_stride];
      dst_row[column] = detail::FloatToFloat16Bits(src_row[column] + beta * bias_value);
    }
  }
}

void GemmAddFloat16BiasConvertFloat32ToFloat16_F16C(const float *src, const std::uint16_t *bias,
                                                    std::uint16_t *dst, std::size_t rows,
                                                    std::size_t columns, float beta,
                                                    std::size_t bias_row_stride,
                                                    std::size_t bias_column_stride) {
  const __m256 beta_vector = _mm256_set1_ps(beta);
  for (std::size_t row = 0; row < rows; ++row) {
    const float *src_row = src + row * columns;
    const std::uint16_t *bias_row = bias + row * bias_row_stride;
    std::uint16_t *dst_row = dst + row * columns;
    std::size_t column = 0;
    for (; column + 8 <= columns; column += 8) {
      const __m256 bias_values = bias_column_stride == 0
                                     ? _mm256_set1_ps(detail::Float16BitsToFloat(bias_row[0]))
                                     : _mm256_cvtph_ps(_mm_loadu_si128(
                                           reinterpret_cast<const __m128i *>(bias_row + column)));
      const __m256 values =
          _mm256_add_ps(_mm256_loadu_ps(src_row + column), _mm256_mul_ps(beta_vector, bias_values));
      const __m128i halves = _mm256_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + column), halves);
      const int nan_mask = _mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_UNORD_Q));
      if (nan_mask != 0) {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, values);
        for (int lane = 0; lane < 8; ++lane) {
          if ((nan_mask & (1 << lane)) != 0) {
            dst_row[column + static_cast<std::size_t>(lane)] =
                detail::FloatToFloat16Bits(lanes[lane]);
          }
        }
      }
    }
    for (; column < columns; ++column) {
      const float bias_value = detail::Float16BitsToFloat(bias_row[column * bias_column_stride]);
      dst_row[column] = detail::FloatToFloat16Bits(src_row[column] + beta * bias_value);
    }
  }
}

void GemmMicroTile_AVX2F16C(std::size_t mr, std::size_t nb, std::size_t K, float alpha, float beta,
                            const std::uint16_t *Bmat, std::size_t N, const float *Crow_base,
                            std::size_t Cstride, float *Yrow_base, std::size_t Ystride,
                            std::size_t n0, GemmAccumMode mode, const std::uint16_t *Apack) {
  switch (mr) {
  case 1:
    return GemmMicroTile_AVX2HalfImpl<false, 1>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                                Yrow_base, Ystride, n0, mode, Apack);
  case 2:
    return GemmMicroTile_AVX2HalfImpl<false, 2>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                                Yrow_base, Ystride, n0, mode, Apack);
  case 3:
    return GemmMicroTile_AVX2HalfImpl<false, 3>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                                Yrow_base, Ystride, n0, mode, Apack);
  case 4:
    return GemmMicroTile_AVX2HalfImpl<false, 4>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                                Yrow_base, Ystride, n0, mode, Apack);
  case 5:
    return GemmMicroTile_AVX2HalfImpl<false, 5>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                                Yrow_base, Ystride, n0, mode, Apack);
  case 6:
    return GemmMicroTile_AVX2HalfImpl<false, 6>(nb, K, alpha, beta, Bmat, N, Crow_base, Cstride,
                                                Yrow_base, Ystride, n0, mode, Apack);
  default:
    return GemmMicroTile_ScalarFp16(mr, nb, K, alpha, beta, Bmat, N, Crow_base, Cstride, Yrow_base,
                                    Ystride, n0, mode, Apack);
  }
}

void GemmFloat16SkinnyM_F16C(bool trans_a, std::size_t M, std::size_t N, std::size_t K, float alpha,
                             const std::uint16_t *A, const std::uint16_t *B, float *Y) {
  GemmHalfSkinnyM<false>(trans_a, M, N, K, alpha, A, B, Y);
}

void GemmSkinnyM1Range_AVX2_F16C(std::size_t N, std::size_t K, float alpha, const std::uint16_t *A,
                                 const std::uint16_t *B, float *Y, std::size_t begin,
                                 std::size_t end) {
  GemmSkinnyM1Range(N, K, alpha, A, B, 0.0f, nullptr, Y, begin, end);
}

void GemmFloat16SkinnyN_F16C(std::size_t M, std::size_t K, float alpha, const std::uint16_t *A,
                             const std::uint16_t *B, float *Y) {
  GemmHalfSkinnyN<false>(M, K, alpha, A, B, Y);
}
#endif

} // namespace ml_cpu_compute
