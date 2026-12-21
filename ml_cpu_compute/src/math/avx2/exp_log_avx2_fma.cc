// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/math.h"

#include "ml_cpu_compute/math/half_conversion.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace ml_cpu_compute {
namespace {

constexpr float kExpHi = 88.7762626647950f;
constexpr float kExpLo = -103.9720840454f;
constexpr float kLog2ef = 1.44269504088896341f;
constexpr float kExpLog2High = -6.93145752e-1f;
constexpr float kExpLog2Low = -1.42860677e-6f;
constexpr float kExpP0 = 0x1.694000p-10f;
constexpr float kExpP1 = 0x1.125edcp-7f;
constexpr float kExpP2 = 0x1.555b5ap-5f;
constexpr float kExpP3 = 0x1.555450p-3f;
constexpr float kExpP4 = 0x1.fffff6p-2f;

constexpr float kSmallestNormal = 1.17549435e-38f;
constexpr float kSubnormalScale = 8388608.0f;
constexpr float kSqrtHalf = 0.707106781186547524f;
constexpr float kLogP0 = 7.0376836292e-2f;
constexpr float kLogP1 = -1.1514610310e-1f;
constexpr float kLogP2 = 1.1676998740e-1f;
constexpr float kLogP3 = -1.2420140846e-1f;
constexpr float kLogP4 = 1.4249322787e-1f;
constexpr float kLogP5 = -1.6668057665e-1f;
constexpr float kLogP6 = 2.0000714765e-1f;
constexpr float kLogP7 = -2.4999993993e-1f;
constexpr float kLogP8 = 3.3333331174e-1f;
constexpr float kLogQ1 = -2.12194440e-4f;
constexpr float kLogQ2 = 0.693359375f;

inline __m256 Select(__m256 mask, __m256 selected, __m256 fallback) {
  return _mm256_blendv_ps(fallback, selected, mask);
}

__m256 ExpPs256Fma(__m256 x) {
  // Keeping the rounded exponent in its biased floating-point representation
  // avoids a float-to-integer conversion on the polynomial dependency chain.
  __m256 reduced = _mm256_min_ps(_mm256_set1_ps(kExpHi), _mm256_max_ps(_mm256_set1_ps(kExpLo), x));
  const __m256 magic = _mm256_set1_ps(12582912.0f);
  const __m256 biased = _mm256_fmadd_ps(reduced, _mm256_set1_ps(kLog2ef), magic);
  const __m256 exponent = _mm256_sub_ps(biased, magic);
  reduced = _mm256_fmadd_ps(exponent, _mm256_set1_ps(kExpLog2High), reduced);
  reduced = _mm256_fmadd_ps(exponent, _mm256_set1_ps(kExpLog2Low), reduced);

  __m256i exponent_bits = _mm256_slli_epi32(_mm256_castps_si256(biased), 23);
  __m256i normal_bits =
      _mm256_min_epi32(exponent_bits, _mm256_set1_epi32(static_cast<int>(0x3f800000u)));
  normal_bits = _mm256_max_epi32(normal_bits, _mm256_set1_epi32(static_cast<int>(0xc1000000u)));
  __m256i overflow_bits = _mm256_sub_epi32(exponent_bits, normal_bits);
  normal_bits = _mm256_add_epi32(normal_bits, _mm256_set1_epi32(0x3f800000));
  overflow_bits = _mm256_add_epi32(overflow_bits, _mm256_set1_epi32(0x3f800000));
  const __m256 normal = _mm256_castsi256_ps(normal_bits);
  const __m256 overflow = _mm256_castsi256_ps(overflow_bits);

  __m256 polynomial = _mm256_set1_ps(kExpP0);
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP1));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP2));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP3));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP4));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));
  const __m256 scaled_reduced = _mm256_mul_ps(reduced, overflow);
  polynomial = _mm256_fmadd_ps(polynomial, scaled_reduced, overflow);
  return _mm256_mul_ps(polynomial, normal);
}

#if defined(_MSC_VER)
#define ML_CPU_COMPUTE_FORCE_INLINE __forceinline
#else
#define ML_CPU_COMPUTE_FORCE_INLINE inline __attribute__((always_inline))
#endif

ML_CPU_COMPUTE_FORCE_INLINE __m256 ExpNormalNegativePs256Fma(__m256 x) {
  const __m256 magic = _mm256_set1_ps(12582912.0f);
  const __m256 biased = _mm256_fmadd_ps(x, _mm256_set1_ps(kLog2ef), magic);
  const __m256 exponent = _mm256_sub_ps(biased, magic);
  __m256 reduced = _mm256_fmadd_ps(exponent, _mm256_set1_ps(kExpLog2High), x);
  reduced = _mm256_fmadd_ps(exponent, _mm256_set1_ps(kExpLog2Low), reduced);

  const __m256 scale = _mm256_castsi256_ps(_mm256_add_epi32(
      _mm256_slli_epi32(_mm256_castps_si256(biased), 23), _mm256_set1_epi32(0x3f800000)));
  __m256 polynomial = _mm256_set1_ps(kExpP0);
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP1));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP2));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP3));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kExpP4));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));
  return _mm256_mul_ps(polynomial, scale);
}

ML_CPU_COMPUTE_FORCE_INLINE __m256 ExpNegativePs256Fma(__m256 x) {
  constexpr float kLogSmallestNormal = -87.3365447505531f;
  // Sigmoid and max-subtracted Softmax only pass non-positive values.
  const __m256 smallest_normal = _mm256_set1_ps(kLogSmallestNormal);
  const __m256 in_fast_range = _mm256_cmp_ps(x, smallest_normal, _CMP_GE_OQ);
  const int fast_lanes = _mm256_movemask_ps(in_fast_range);
  if (fast_lanes == 0xff) {
    return ExpNormalNegativePs256Fma(x);
  }
  // Below kExpLo the exact result rounds to zero. Masked attention scores and
  // -inf land there; returning zero avoids subnormal arithmetic, which is an
  // order of magnitude slower. Only lanes with a subnormal result, or NaN,
  // need the general routine.
  const __m256 underflow = _mm256_cmp_ps(x, _mm256_set1_ps(kExpLo), _CMP_LT_OQ);
  if ((fast_lanes | _mm256_movemask_ps(underflow)) != 0xff) {
    return ExpPs256Fma(x);
  }
  // Clamp underflowing lanes well inside the normal range so the discarded
  // value cannot be subnormal either, then mask it to zero.
  const __m256 clamped = Select(in_fast_range, x, _mm256_set1_ps(-80.0f));
  return _mm256_and_ps(in_fast_range, ExpNormalNegativePs256Fma(clamped));
}

ML_CPU_COMPUTE_FORCE_INLINE __m256 LogPs256Fma(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 positive_infinity = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
  const __m256 is_negative = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
  const __m256 is_zero = _mm256_cmp_ps(x, zero, _CMP_EQ_OQ);
  const __m256 is_infinite = _mm256_cmp_ps(x, positive_infinity, _CMP_EQ_OQ);

  const __m256 is_subnormal =
      _mm256_and_ps(_mm256_cmp_ps(x, zero, _CMP_GT_OQ),
                    _mm256_cmp_ps(x, _mm256_set1_ps(kSmallestNormal), _CMP_LT_OQ));
  const __m256 scaled = _mm256_mul_ps(x, _mm256_set1_ps(kSubnormalScale));
  __m256 reduced = Select(is_subnormal, scaled, x);
  __m256i exponent_int = _mm256_srli_epi32(_mm256_castps_si256(reduced), 23);
  reduced = _mm256_and_ps(reduced,
                          _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(~0x7f800000u))));
  reduced = _mm256_or_ps(reduced, _mm256_set1_ps(0.5f));
  exponent_int = _mm256_sub_epi32(exponent_int, _mm256_set1_epi32(0x7f));
  __m256 exponent = _mm256_add_ps(_mm256_cvtepi32_ps(exponent_int), one);
  exponent = _mm256_sub_ps(exponent, _mm256_and_ps(is_subnormal, _mm256_set1_ps(23.0f)));

  const __m256 normalize = _mm256_cmp_ps(reduced, _mm256_set1_ps(kSqrtHalf), _CMP_LT_OQ);
  const __m256 normalized_part = _mm256_and_ps(reduced, normalize);
  reduced = _mm256_sub_ps(reduced, one);
  exponent = _mm256_sub_ps(exponent, _mm256_and_ps(one, normalize));
  reduced = _mm256_add_ps(reduced, normalized_part);
  const __m256 squared = _mm256_mul_ps(reduced, reduced);

  __m256 polynomial = _mm256_set1_ps(kLogP0);
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP1));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP2));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP3));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP4));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP5));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP6));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP7));
  polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(kLogP8));
  polynomial = _mm256_mul_ps(polynomial, reduced);
  polynomial = _mm256_mul_ps(polynomial, squared);
  polynomial = _mm256_fmadd_ps(exponent, _mm256_set1_ps(kLogQ1), polynomial);
  polynomial = _mm256_fnmadd_ps(squared, _mm256_set1_ps(0.5f), polynomial);
  __m256 result = _mm256_add_ps(reduced, polynomial);
  result = _mm256_fmadd_ps(exponent, _mm256_set1_ps(kLogQ2), result);

  result = Select(is_negative, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()), result);
  result = Select(is_zero, _mm256_set1_ps(-std::numeric_limits<float>::infinity()), result);
  result = Select(is_infinite, positive_infinity, result);
  return Select(is_nan, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()), result);
}

ML_CPU_COMPUTE_FORCE_INLINE float HorizontalMax(__m256 value) {
  __m128 reduced = _mm_max_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
  reduced = _mm_max_ps(reduced, _mm_movehl_ps(reduced, reduced));
  reduced = _mm_max_ss(reduced, _mm_shuffle_ps(reduced, reduced, 0x55));
  return _mm_cvtss_f32(reduced);
}

ML_CPU_COMPUTE_FORCE_INLINE float HorizontalSum(__m256 value) {
  __m128 reduced = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
  reduced = _mm_hadd_ps(reduced, reduced);
  reduced = _mm_hadd_ps(reduced, reduced);
  return _mm_cvtss_f32(reduced);
}

ML_CPU_COMPUTE_FORCE_INLINE __m256i TailMask(std::size_t count) {
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(count)), lanes);
}

ML_CPU_COMPUTE_FORCE_INLINE __m256 SigmoidPs256Fma(__m256 value) {
  const __m256 negative_magnitude = _mm256_or_ps(_mm256_set1_ps(-0.0f), value);
  const __m256 exponent = ExpNegativePs256Fma(negative_magnitude);
  const __m256 numerator = _mm256_blendv_ps(_mm256_set1_ps(1.0f), exponent, value);
  return _mm256_div_ps(numerator, _mm256_add_ps(_mm256_set1_ps(1.0f), exponent));
}

ML_CPU_COMPUTE_FORCE_INLINE __m256 TanhPs256Fma(__m256 value) {
  const __m256 sign = _mm256_and_ps(value, _mm256_set1_ps(-0.0f));
  const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), value);
  // Evaluate the 13-level continued fraction x/(1+x*x/(3+...+x*x/25)) as
  // a rational polynomial, avoiding exponential reduction and cancellation near zero.
  const __m256 bounded = _mm256_min_ps(magnitude, _mm256_set1_ps(10.0f));
  const __m256 squared = _mm256_mul_ps(bounded, bounded);
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 numerator = _mm256_add_ps(squared, _mm256_set1_ps(4095.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(2552550.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(523783260.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(41247931725.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(1159525191825.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(7905853580625.0f));
  numerator = _mm256_mul_ps(numerator, bounded);
  __m256 denominator = _mm256_fmadd_ps(squared, _mm256_set1_ps(91.0f), _mm256_set1_ps(120120.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(41351310.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(5237832600.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(252070693875.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(3794809718700.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(7905853580625.0f));
  __m256 reciprocal = _mm256_rcp_ps(denominator);
  reciprocal =
      _mm256_fmadd_ps(reciprocal, _mm256_fnmadd_ps(denominator, reciprocal, one), reciprocal);
  __m256 result = _mm256_min_ps(_mm256_mul_ps(numerator, reciprocal), one);
  result = Select(_mm256_cmp_ps(magnitude, _mm256_set1_ps(10.0f), _CMP_GE_OQ), one, result);
  result = _mm256_or_ps(result, sign);
  // Copy tiny inputs rather than performing arithmetic on subnormal lanes.
  result = Select(_mm256_cmp_ps(magnitude, _mm256_set1_ps(0x1p-13f), _CMP_LT_OQ), value, result);
  const __m256 quiet_nan = _mm256_or_ps(value, _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000)));
  return Select(_mm256_cmp_ps(value, value, _CMP_UNORD_Q), quiet_nan, result);
}

ML_CPU_COMPUTE_FORCE_INLINE __m256 TanhFloat16Ps256Fma(__m256 value) {
  const __m256 sign = _mm256_and_ps(value, _mm256_set1_ps(-0.0f));
  const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), value);
  const __m256 bounded = _mm256_min_ps(magnitude, _mm256_set1_ps(4.5f));
  const __m256 squared = _mm256_mul_ps(bounded, bounded);

  // This rational approximation stays within one FP16 ULP over every finite FP16 input.
  __m256 numerator = _mm256_fmadd_ps(squared, _mm256_set1_ps(1.0f), _mm256_set1_ps(378.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(17325.0f));
  numerator = _mm256_fmadd_ps(numerator, squared, _mm256_set1_ps(135135.0f));
  numerator = _mm256_mul_ps(numerator, bounded);

  __m256 denominator = _mm256_fmadd_ps(squared, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(62370.0f));
  denominator = _mm256_fmadd_ps(denominator, squared, _mm256_set1_ps(135135.0f));
  __m256 result = _mm256_div_ps(numerator, denominator);
  result = Select(_mm256_cmp_ps(magnitude, _mm256_set1_ps(4.5f), _CMP_GE_OQ), _mm256_set1_ps(1.0f),
                  result);
  result = _mm256_or_ps(result, sign);
  result = Select(_mm256_cmp_ps(magnitude, _mm256_set1_ps(0x1p-12f), _CMP_LT_OQ), value, result);
  const __m256 quiet_nan = _mm256_or_ps(value, _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000)));
  return Select(_mm256_cmp_ps(value, value, _CMP_UNORD_Q), quiet_nan, result);
}

template <bool normal_range, bool normalize>
float SoftmaxNormalizeRow(const float *input, float *output, std::size_t columns, __m256 maximum) {
  const std::size_t vector_columns = columns - columns % 8;
  const __m256i tail_mask = TailMask(columns - vector_columns);
  const auto exponential = [](const __m256 value) {
    if constexpr (normal_range) {
      return ExpNormalNegativePs256Fma(value);
    } else {
      return ExpNegativePs256Fma(value);
    }
  };
  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();
  std::size_t column = 0;
  // Compact blocks reduce register pressure without one long summation chain.
  // Wider and extreme-range rows retain the original four-accumulator loop.
  if (!normal_range || columns > 2048) {
    for (; column + 32 <= vector_columns; column += 32) {
      const __m256 exponent0 = exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column), maximum));
      const __m256 exponent1 =
          exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column + 8), maximum));
      const __m256 exponent2 =
          exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column + 16), maximum));
      const __m256 exponent3 =
          exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column + 24), maximum));
      _mm256_storeu_ps(output + column, exponent0);
      _mm256_storeu_ps(output + column + 8, exponent1);
      _mm256_storeu_ps(output + column + 16, exponent2);
      _mm256_storeu_ps(output + column + 24, exponent3);
      sum0 = _mm256_add_ps(sum0, exponent0);
      sum1 = _mm256_add_ps(sum1, exponent1);
      sum2 = _mm256_add_ps(sum2, exponent2);
      sum3 = _mm256_add_ps(sum3, exponent3);
    }
    for (; column + 16 <= vector_columns; column += 16) {
      const __m256 exponent0 = exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column), maximum));
      const __m256 exponent1 =
          exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column + 8), maximum));
      _mm256_storeu_ps(output + column, exponent0);
      _mm256_storeu_ps(output + column + 8, exponent1);
      sum0 = _mm256_add_ps(sum0, exponent0);
      sum1 = _mm256_add_ps(sum1, exponent1);
    }
  } else {
    constexpr std::size_t block_columns = 128;
    while (column < vector_columns) {
      const std::size_t end = std::min(column + block_columns, vector_columns);
      __m256 partial = _mm256_setzero_ps();
      for (; column < end; column += 8) {
        const __m256 exponent =
            exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column), maximum));
        _mm256_storeu_ps(output + column, exponent);
        partial = _mm256_add_ps(partial, exponent);
      }
      sum0 = _mm256_add_ps(sum0, partial);
    }
  }
  for (; column < vector_columns; column += 8) {
    const __m256 exponent = exponential(_mm256_sub_ps(_mm256_loadu_ps(input + column), maximum));
    _mm256_storeu_ps(output + column, exponent);
    sum0 = _mm256_add_ps(sum0, exponent);
  }
  if (column < columns) {
    const __m256 tail = _mm256_blendv_ps(maximum, _mm256_maskload_ps(input + column, tail_mask),
                                         _mm256_castsi256_ps(tail_mask));
    const __m256 exponent = exponential(_mm256_sub_ps(tail, maximum));
    _mm256_maskstore_ps(output + column, tail_mask, exponent);
    sum0 = _mm256_add_ps(sum0, _mm256_and_ps(exponent, _mm256_castsi256_ps(tail_mask)));
  }
  const float total =
      HorizontalSum(_mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3)));
  if constexpr (!normalize) {
    return total;
  }
  const __m256 inverse_sum = _mm256_set1_ps(1.0f / total);
  for (column = 0; column + 32 <= vector_columns; column += 32) {
    _mm256_storeu_ps(output + column, _mm256_mul_ps(_mm256_loadu_ps(output + column), inverse_sum));
    _mm256_storeu_ps(output + column + 8,
                     _mm256_mul_ps(_mm256_loadu_ps(output + column + 8), inverse_sum));
    _mm256_storeu_ps(output + column + 16,
                     _mm256_mul_ps(_mm256_loadu_ps(output + column + 16), inverse_sum));
    _mm256_storeu_ps(output + column + 24,
                     _mm256_mul_ps(_mm256_loadu_ps(output + column + 24), inverse_sum));
  }
  for (; column < vector_columns; column += 8) {
    _mm256_storeu_ps(output + column, _mm256_mul_ps(_mm256_loadu_ps(output + column), inverse_sum));
  }
  if (column < columns) {
    _mm256_maskstore_ps(output + column, tail_mask,
                        _mm256_mul_ps(_mm256_maskload_ps(output + column, tail_mask), inverse_sum));
  }
  return total;
}

#undef ML_CPU_COMPUTE_FORCE_INLINE

} // namespace

void ExpFloat32_AVX2_FMA(const float *input, float *output, std::size_t count) {
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    _mm256_storeu_ps(output + i, ExpPs256Fma(_mm256_loadu_ps(input + i)));
  }
  if (i < count) {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i tail = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(count - i)), lanes);
    const __m256 result = ExpPs256Fma(_mm256_maskload_ps(input + i, tail));
    _mm256_maskstore_ps(output + i, tail, result);
  }
}

float SoftmaxExpSumFloat32_AVX2_FMA(float *scores, std::size_t count, float maximum) {
  const __m256 offset = _mm256_set1_ps(maximum);
  const __m256 negative_infinity = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  const __m256 zero = _mm256_setzero_ps();
  const auto exponential = [&](const __m256 score) {
    const __m256 masked = _mm256_cmp_ps(score, negative_infinity, _CMP_EQ_OQ);
    const __m256 shifted = Select(masked, zero, _mm256_sub_ps(score, offset));
    const __m256 value = ExpNegativePs256Fma(shifted);
    return Select(masked, zero, value);
  };
  __m256 sum0 = zero;
  __m256 sum1 = zero;
  std::size_t index = 0;
  for (; index + 16 <= count; index += 16) {
    const __m256 value0 = exponential(_mm256_loadu_ps(scores + index));
    _mm256_storeu_ps(scores + index, value0);
    sum0 = _mm256_add_ps(sum0, value0);
    const __m256 value1 = exponential(_mm256_loadu_ps(scores + index + 8));
    _mm256_storeu_ps(scores + index + 8, value1);
    sum1 = _mm256_add_ps(sum1, value1);
  }
  __m256 sum = _mm256_add_ps(sum0, sum1);
  for (; index + 8 <= count; index += 8) {
    const __m256 value = exponential(_mm256_loadu_ps(scores + index));
    _mm256_storeu_ps(scores + index, value);
    sum = _mm256_add_ps(sum, value);
  }
  float total = HorizontalSum(sum);
  if (index < count) {
    const __m256i mask = TailMask(count - index);
    const __m256 tail = Select(_mm256_castsi256_ps(mask), _mm256_maskload_ps(scores + index, mask),
                               negative_infinity);
    _mm256_maskstore_ps(scores + index, mask, exponential(tail));
    for (; index < count; ++index) {
      total += scores[index];
    }
  }
  return total;
}

void TanhFloat32_AVX2_FMA(const float *input, float *output, std::size_t count) {
  std::size_t index = 0;
  for (; count - index >= 8; index += 8) {
    _mm256_storeu_ps(output + index, TanhPs256Fma(_mm256_loadu_ps(input + index)));
  }
  if (index < count) {
    const __m256i mask = TailMask(count - index);
    _mm256_maskstore_ps(output + index, mask,
                        TanhPs256Fma(_mm256_maskload_ps(input + index, mask)));
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
void TanhFloat16_AVX2_FMA(const std::uint16_t *input, std::uint16_t *output, std::size_t count) {
  std::size_t index = 0;
  for (; count - index >= 16; index += 16) {
    const __m256 value0 =
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(input + index)));
    const __m256 value1 =
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(input + index + 8)));
    const __m128i result0 = _mm256_cvtps_ph(TanhFloat16Ps256Fma(value0), _MM_FROUND_TO_NEAREST_INT);
    const __m128i result1 = _mm256_cvtps_ph(TanhFloat16Ps256Fma(value1), _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(output + index), result0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(output + index + 8), result1);
  }
  if (count - index >= 8) {
    const __m256 value =
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(input + index)));
    const __m128i result = _mm256_cvtps_ph(TanhFloat16Ps256Fma(value), _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(output + index), result);
    index += 8;
  }
  if (index < count) {
    alignas(16) std::array<std::uint16_t, 8> tail{};
    std::copy_n(input + index, count - index, tail.data());
    const __m256 value =
        _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(tail.data())));
    const __m128i result = _mm256_cvtps_ph(TanhFloat16Ps256Fma(value), _MM_FROUND_TO_NEAREST_INT);
    _mm_store_si128(reinterpret_cast<__m128i *>(tail.data()), result);
    std::copy_n(tail.data(), count - index, output + index);
  }
}
#endif

void SigmoidFloat32_AVX2_FMA(const float *input, float *output, std::size_t count) {
  std::size_t index = 0;
  // Keeping one vector live avoids spilling polynomial constants on AVX2.
  for (; index + 8 <= count; index += 8) {
    _mm256_storeu_ps(output + index, SigmoidPs256Fma(_mm256_loadu_ps(input + index)));
  }
  if (index < count) {
    const __m256i mask = TailMask(count - index);
    _mm256_maskstore_ps(output + index, mask,
                        SigmoidPs256Fma(_mm256_maskload_ps(input + index, mask)));
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
void SigmoidFloat16_AVX2_FMA(const std::uint16_t *input, std::uint16_t *output, std::size_t count) {
  std::size_t index = 0;
  for (; index + 8 <= count; index += 8) {
    const __m256 value =
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(input + index)));
    const __m128i result = _mm256_cvtps_ph(SigmoidPs256Fma(value), _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(output + index), result);
  }
  if (index < count) {
    alignas(16) std::array<std::uint16_t, 8> tail{};
    std::copy_n(input + index, count - index, tail.data());
    const __m256 value =
        _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(tail.data())));
    const __m128i result = _mm256_cvtps_ph(SigmoidPs256Fma(value), _MM_FROUND_TO_NEAREST_INT);
    _mm_store_si128(reinterpret_cast<__m128i *>(tail.data()), result);
    std::copy_n(tail.data(), count - index, output + index);
  }
}
#endif

namespace {

template <bool normalize>
void SoftmaxRows(const float *input, float *output, std::size_t rows, std::size_t columns,
                 float *denominators) {
  const __m256 negative_infinity = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  const __m256 positive_infinity = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const std::size_t vector_columns = columns - columns % 8;
  const __m256i tail_mask = TailMask(columns - vector_columns);

  for (std::size_t row = 0; row < rows; ++row) {
    const float *row_input = input + row * columns;
    float *row_output = output + row * columns;

    __m256 maximum_vector0 = negative_infinity;
    __m256 maximum_vector1 = negative_infinity;
    __m256 maximum_vector2 = negative_infinity;
    __m256 maximum_vector3 = negative_infinity;
    __m256 minimum_vector0 = positive_infinity;
    __m256 minimum_vector1 = positive_infinity;
    std::size_t column = 0;
    for (; column + 32 <= vector_columns; column += 32) {
      const __m256 value0 = _mm256_loadu_ps(row_input + column);
      const __m256 value1 = _mm256_loadu_ps(row_input + column + 8);
      const __m256 value2 = _mm256_loadu_ps(row_input + column + 16);
      const __m256 value3 = _mm256_loadu_ps(row_input + column + 24);
      maximum_vector0 = _mm256_max_ps(value0, maximum_vector0);
      maximum_vector1 = _mm256_max_ps(value1, maximum_vector1);
      maximum_vector2 = _mm256_max_ps(value2, maximum_vector2);
      maximum_vector3 = _mm256_max_ps(value3, maximum_vector3);
      minimum_vector0 = _mm256_min_ps(_mm256_min_ps(value0, value1), minimum_vector0);
      minimum_vector1 = _mm256_min_ps(_mm256_min_ps(value2, value3), minimum_vector1);
    }
    for (; column + 16 <= vector_columns; column += 16) {
      const __m256 value0 = _mm256_loadu_ps(row_input + column);
      const __m256 value1 = _mm256_loadu_ps(row_input + column + 8);
      maximum_vector0 = _mm256_max_ps(value0, maximum_vector0);
      maximum_vector1 = _mm256_max_ps(value1, maximum_vector1);
      minimum_vector0 = _mm256_min_ps(_mm256_min_ps(value0, value1), minimum_vector0);
    }
    for (; column < vector_columns; column += 8) {
      const __m256 value = _mm256_loadu_ps(row_input + column);
      maximum_vector0 = _mm256_max_ps(value, maximum_vector0);
      minimum_vector0 = _mm256_min_ps(value, minimum_vector0);
    }
    if (column < columns) {
      const __m256 tail =
          _mm256_blendv_ps(negative_infinity, _mm256_maskload_ps(row_input + column, tail_mask),
                           _mm256_castsi256_ps(tail_mask));
      maximum_vector0 = _mm256_max_ps(tail, maximum_vector0);
      const __m256 minimum_tail =
          _mm256_blendv_ps(positive_infinity, tail, _mm256_castsi256_ps(tail_mask));
      minimum_vector0 = _mm256_min_ps(minimum_tail, minimum_vector0);
    }
    const __m256 maximum = _mm256_set1_ps(
        HorizontalMax(_mm256_max_ps(_mm256_max_ps(maximum_vector0, maximum_vector1),
                                    _mm256_max_ps(maximum_vector2, maximum_vector3))));

    const float minimum = -HorizontalMax(
        _mm256_sub_ps(_mm256_setzero_ps(), _mm256_min_ps(minimum_vector0, minimum_vector1)));
    const float total =
        _mm256_cvtss_f32(maximum) - minimum <= 87.0f
            ? SoftmaxNormalizeRow<true, normalize>(row_input, row_output, columns, maximum)
            : SoftmaxNormalizeRow<false, normalize>(row_input, row_output, columns, maximum);
    if constexpr (!normalize) {
      denominators[row] = total;
    }
  }
}

} // namespace

void SoftmaxFloat32_AVX2_FMA(const float *input, float *output, std::size_t rows,
                             std::size_t columns) {
  SoftmaxRows<true>(input, output, rows, columns, nullptr);
}

void SoftmaxUnnormalizedFloat32_AVX2_FMA(float *input_output, float *denominators, std::size_t rows,
                                         std::size_t columns) {
  SoftmaxRows<false>(input_output, input_output, rows, columns, denominators);
}

void LogFloat32_AVX2_FMA(const float *input, float *output, std::size_t count) {
  std::size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    _mm256_storeu_ps(output + i, LogPs256Fma(_mm256_loadu_ps(input + i)));
    _mm256_storeu_ps(output + i + 8, LogPs256Fma(_mm256_loadu_ps(input + i + 8)));
  }
  for (; i + 8 <= count; i += 8) {
    _mm256_storeu_ps(output + i, LogPs256Fma(_mm256_loadu_ps(input + i)));
  }
  if (i < count) {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i tail = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(count - i)), lanes);
    const __m256 result = LogPs256Fma(_mm256_maskload_ps(input + i, tail));
    _mm256_maskstore_ps(output + i, tail, result);
  }
}

namespace {

// Shared eight-lane ``x**y`` core: small non-negative integer exponents use
// exact repeated multiplication (matching ``FastFloatPower``'s scalar
// contract), while every other positive, finite base/exponent pair uses
// ``exp(y * log(x))``. Lanes outside that fast domain (negative or
// non-finite base, non-finite exponent) are left in ``fallback_lanes`` for
// the caller's scalar ``std::pow`` cleanup, matching the AVX-512 routine's
// mixed vector/scalar contract. ``log_x``, when non-null, supplies a
// precomputed ``log(x)`` (used by the left-scalar entry point, where the
// base is invariant across the whole call and ``log`` must not be
// recomputed every eight-lane block).
__m256 PowPs256Fma(__m256 x, __m256 y, __m256i &fallback_lanes, const __m256 *log_x = nullptr) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 maximum = _mm256_set1_ps(std::numeric_limits<float>::max());
  const __m256 x2 = _mm256_mul_ps(x, x);
  const __m256 x3 = _mm256_mul_ps(x2, x);
  const __m256 x4 = _mm256_mul_ps(x2, x2);
  const __m256 x5 = _mm256_mul_ps(x4, x);
  const __m256 exponent0 = _mm256_cmp_ps(y, zero, _CMP_EQ_OQ);
  const __m256 exponent1 = _mm256_cmp_ps(y, one, _CMP_EQ_OQ);
  const __m256 exponent2 = _mm256_cmp_ps(y, _mm256_set1_ps(2.0f), _CMP_EQ_OQ);
  const __m256 exponent3 = _mm256_cmp_ps(y, _mm256_set1_ps(3.0f), _CMP_EQ_OQ);
  const __m256 exponent4 = _mm256_cmp_ps(y, _mm256_set1_ps(4.0f), _CMP_EQ_OQ);
  const __m256 exponent5 = _mm256_cmp_ps(y, _mm256_set1_ps(5.0f), _CMP_EQ_OQ);
  const __m256 small_integer = _mm256_or_ps(
      _mm256_or_ps(_mm256_or_ps(exponent0, exponent1), _mm256_or_ps(exponent2, exponent3)),
      _mm256_or_ps(exponent4, exponent5));

  __m256 result = Select(exponent0, one, zero);
  result = Select(exponent1, x, result);
  result = Select(exponent2, x2, result);
  result = Select(exponent3, x3, result);
  result = Select(exponent4, x4, result);
  result = Select(exponent5, x5, result);

  const __m256 abs_x = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
  const __m256 abs_y = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), y);
  const __m256 positive_finite = _mm256_and_ps(
      _mm256_cmp_ps(x, zero, _CMP_GT_OQ), _mm256_and_ps(_mm256_cmp_ps(abs_x, maximum, _CMP_LE_OQ),
                                                        _mm256_cmp_ps(abs_y, maximum, _CMP_LE_OQ)));
  const __m256 approximate = _mm256_andnot_ps(small_integer, positive_finite);
  if (_mm256_movemask_ps(approximate) != 0) {
    const __m256 log_value = log_x != nullptr ? *log_x : LogPs256Fma(x);
    result = Select(approximate, ExpPs256Fma(_mm256_mul_ps(log_value, y)), result);
  }

  fallback_lanes = _mm256_castps_si256(
      _mm256_andnot_ps(_mm256_or_ps(small_integer, approximate), _mm256_set1_ps(-1.0f)));
  return result;
}

void ApplyPowFallback(const float *base, const float *exponent, float *output, std::size_t offset,
                      __m256i fallback_lanes) {
  const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(fallback_lanes));
  if (mask == 0) {
    return;
  }
  for (std::size_t lane = 0; lane < 8; ++lane) {
    if ((mask & (1 << lane)) != 0) {
      output[offset + lane] = std::pow(base[offset + lane], exponent[offset + lane]);
    }
  }
}

void ApplyPowLeftScalarFallback(float base, const float *exponent, float *output,
                                std::size_t offset, __m256i fallback_lanes) {
  const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(fallback_lanes));
  if (mask == 0) {
    return;
  }
  for (std::size_t lane = 0; lane < 8; ++lane) {
    if ((mask & (1 << lane)) != 0) {
      output[offset + lane] = std::pow(base, exponent[offset + lane]);
    }
  }
}

void ApplyPowRightScalarFallback(const float *base, float exponent, float *output,
                                 std::size_t offset, __m256i fallback_lanes) {
  const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(fallback_lanes));
  if (mask == 0) {
    return;
  }
  for (std::size_t lane = 0; lane < 8; ++lane) {
    if ((mask & (1 << lane)) != 0) {
      output[offset + lane] = std::pow(base[offset + lane], exponent);
    }
  }
}

template <int Exponent> void PowFixedInteger(const float *base, float *output, std::size_t count) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 maximum = _mm256_set1_ps(std::numeric_limits<float>::max());
  const __m256 sign = _mm256_set1_ps(-0.0f);
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 x = _mm256_loadu_ps(base + i);
    __m256 result = _mm256_mul_ps(x, x);
    if constexpr (Exponent >= 4) {
      result = _mm256_mul_ps(result, result);
    }
    if constexpr (Exponent == 3 || Exponent == 5) {
      result = _mm256_mul_ps(result, x);
    }
    const __m256 finite =
        _mm256_and_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign, x), maximum, _CMP_LE_OQ),
                      _mm256_cmp_ps(_mm256_andnot_ps(sign, result), maximum, _CMP_LE_OQ));
    const __m256 non_underflow =
        _mm256_or_ps(_mm256_cmp_ps(result, zero, _CMP_NEQ_OQ), _mm256_cmp_ps(x, zero, _CMP_EQ_OQ));
    const int valid = _mm256_movemask_ps(_mm256_and_ps(finite, non_underflow));
    _mm256_storeu_ps(output + i, result);
    if (valid != 0xff) {
      // Retain original lanes so exceptional-value repair also works in place.
      alignas(32) float original[8];
      _mm256_store_ps(original, x);
      for (std::size_t lane = 0; lane < 8; ++lane) {
        if ((valid & (1 << lane)) == 0) {
          output[i + lane] = std::pow(original[lane], static_cast<float>(Exponent));
        }
      }
    }
  }
  for (; i < count; ++i) {
    const float value = base[i];
    float result = value * value;
    if constexpr (Exponent >= 4) {
      result *= result;
    }
    if constexpr (Exponent == 3 || Exponent == 5) {
      result *= value;
    }
    output[i] = std::isfinite(value) && std::isfinite(result) && (result != 0.0f || value == 0.0f)
                    ? result
                    : std::pow(value, static_cast<float>(Exponent));
  }
}

} // namespace

void PowFloat32_AVX2_FMA(const float *base, const float *exponent, float *output,
                         std::size_t count) {
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 x = _mm256_loadu_ps(base + i);
    const __m256 y = _mm256_loadu_ps(exponent + i);
    __m256i fallback_lanes;
    const __m256 result = PowPs256Fma(x, y, fallback_lanes);
    _mm256_storeu_ps(output + i, result);
    ApplyPowFallback(base, exponent, output, i, fallback_lanes);
  }
  for (; i < count; ++i) {
    output[i] = std::pow(base[i], exponent[i]);
  }
}

void PowFloat32LeftScalar_AVX2_FMA(float base, const float *exponent, float *output,
                                   std::size_t count) {
  const __m256 x = _mm256_set1_ps(base);
  const bool positive_finite = base > 0.0f && std::isfinite(base);
  // When the base is not positive-finite, PowPs256Fma() never treats any lane as
  // "approximate" for this scalar base, so log_x is never read: the zero placeholder
  // below is only ever a dummy value and is not a meaningful log(base).
  const __m256 log_x = positive_finite ? LogPs256Fma(x) : _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 y = _mm256_loadu_ps(exponent + i);
    __m256i fallback_lanes;
    const __m256 result = PowPs256Fma(x, y, fallback_lanes, &log_x);
    _mm256_storeu_ps(output + i, result);
    ApplyPowLeftScalarFallback(base, exponent, output, i, fallback_lanes);
  }
  for (; i < count; ++i) {
    output[i] = std::pow(base, exponent[i]);
  }
}

void PowFloat32RightScalar_AVX2_FMA(const float *base, float exponent, float *output,
                                    std::size_t count) {
  if (exponent == 2.0f) {
    PowFixedInteger<2>(base, output, count);
    return;
  }
  if (exponent == 3.0f) {
    PowFixedInteger<3>(base, output, count);
    return;
  }
  if (exponent == 4.0f) {
    PowFixedInteger<4>(base, output, count);
    return;
  }
  if (exponent == 5.0f) {
    PowFixedInteger<5>(base, output, count);
    return;
  }
  const __m256 y = _mm256_set1_ps(exponent);
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 x = _mm256_loadu_ps(base + i);
    __m256i fallback_lanes;
    const __m256 result = PowPs256Fma(x, y, fallback_lanes);
    _mm256_storeu_ps(output + i, result);
    ApplyPowRightScalarFallback(base, exponent, output, i, fallback_lanes);
  }
  for (; i < count; ++i) {
    output[i] = std::pow(base[i], exponent);
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
namespace {

void StoreFloat16(__m256 values, std::uint16_t *output) {
  const __m128i halves = _mm256_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(output), halves);
  const int nan_mask = _mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_UNORD_Q));
  if (nan_mask == 0) {
    return;
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, values);
  for (std::size_t lane = 0; lane < 8; ++lane) {
    if ((nan_mask & (1 << lane)) != 0) {
      output[lane] = detail::FloatToFloat16Bits(lanes[lane]);
    }
  }
}

float SmallIntegerPow(float base, std::int32_t exponent) {
  if (exponent == 0) {
    return 1.0f;
  }
  if (exponent == 1) {
    return base;
  }
  const float squared = base * base;
  float result = exponent == 2   ? squared
                 : exponent == 3 ? squared * base
                 : exponent == 4 ? squared * squared
                                 : squared * squared * base;
  if (std::isfinite(base) && std::isfinite(result) && (result != 0.0f || base == 0.0f)) {
    return result;
  }
  return std::pow(base, static_cast<float>(exponent));
}

} // namespace

void PowFloat16RightScalar_AVX2_FMA(const std::uint16_t *base, float exponent,
                                    std::uint16_t *output, std::size_t count) {
  if (exponent >= 0.0f && exponent <= 5.0f && exponent == std::floor(exponent)) {
    const std::int32_t integer_exponent = static_cast<std::int32_t>(exponent);
    if (integer_exponent == 0) {
      std::fill_n(output, count, detail::FloatToFloat16Bits(1.0f));
      return;
    }
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
      const __m256 x =
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(base + i)));
      __m256 result = x;
      if (integer_exponent >= 2) {
        const __m256 squared = _mm256_mul_ps(x, x);
        result = integer_exponent == 2   ? squared
                 : integer_exponent == 3 ? _mm256_mul_ps(squared, x)
                 : integer_exponent == 4 ? _mm256_mul_ps(squared, squared)
                                         : _mm256_mul_ps(_mm256_mul_ps(squared, squared), x);
      }
      StoreFloat16(result, output + i);
    }
    for (; i < count; ++i) {
      output[i] = detail::FloatToFloat16Bits(
          SmallIntegerPow(detail::Float16BitsToFloat(base[i]), integer_exponent));
    }
    return;
  }

  const __m256 y = _mm256_set1_ps(exponent);
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(base + i)));
    __m256i fallback_lanes;
    __m256 result = PowPs256Fma(x, y, fallback_lanes);
    const int fallback_mask = _mm256_movemask_ps(_mm256_castsi256_ps(fallback_lanes));
    if (fallback_mask != 0) {
      alignas(32) float lanes[8];
      _mm256_store_ps(lanes, result);
      for (std::size_t lane = 0; lane < 8; ++lane) {
        if ((fallback_mask & (1 << lane)) != 0) {
          lanes[lane] = std::pow(detail::Float16BitsToFloat(base[i + lane]), exponent);
        }
      }
      result = _mm256_load_ps(lanes);
    }
    StoreFloat16(result, output + i);
  }
  for (; i < count; ++i) {
    output[i] = detail::FloatToFloat16Bits(std::pow(detail::Float16BitsToFloat(base[i]), exponent));
  }
}

bool PowFloat16LeftScalarInt32_AVX2_FMA(std::uint16_t base_bits, const std::int32_t *exponent,
                                        std::uint16_t *output, std::size_t count) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i five = _mm256_set1_epi32(5);
  std::size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(exponent + i));
    const __m256i invalid =
        _mm256_or_si256(_mm256_cmpgt_epi32(zero, y), _mm256_cmpgt_epi32(y, five));
    if (!_mm256_testz_si256(invalid, invalid)) {
      return false;
    }
  }
  for (; i < count; ++i) {
    if (exponent[i] < 0 || exponent[i] > 5) {
      return false;
    }
  }

  const float base = detail::Float16BitsToFloat(base_bits);
  const __m256 powers[] = {
      _mm256_set1_ps(SmallIntegerPow(base, 0)), _mm256_set1_ps(SmallIntegerPow(base, 1)),
      _mm256_set1_ps(SmallIntegerPow(base, 2)), _mm256_set1_ps(SmallIntegerPow(base, 3)),
      _mm256_set1_ps(SmallIntegerPow(base, 4)), _mm256_set1_ps(SmallIntegerPow(base, 5)),
  };
  i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(exponent + i));
    __m256 result = powers[0];
    for (int value = 1; value <= 5; ++value) {
      result =
          _mm256_blendv_ps(result, powers[value],
                           _mm256_castsi256_ps(_mm256_cmpeq_epi32(y, _mm256_set1_epi32(value))));
    }
    StoreFloat16(result, output + i);
  }
  for (; i < count; ++i) {
    output[i] = detail::FloatToFloat16Bits(SmallIntegerPow(base, exponent[i]));
  }
  return true;
}
#endif

} // namespace ml_cpu_compute
