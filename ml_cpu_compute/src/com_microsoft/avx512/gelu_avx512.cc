// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "../gelu_impl.h"
#include "ml_cpu_compute/math/avx512/exp_avx512.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace ml_cpu_compute {
namespace {

inline void GeluBlock(const float *input, float *output, __mmask16 active) {
  const __m512 x = _mm512_maskz_loadu_ps(active, input);
  const __m512i magnitude = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(0x7fffffff));
  // Use the scalar formula near zero, for large magnitudes and for non-finite inputs.
  const __mmask16 approx =
      _mm512_mask_cmpge_epi32_mask(active, magnitude,
                                   _mm512_set1_epi32(std::bit_cast<std::int32_t>(0x1p-8f))) &
      _mm512_cmple_epi32_mask(magnitude, _mm512_set1_epi32(std::bit_cast<std::int32_t>(4.0f)));
  if (approx != 0) {
    const __m512 regular = _mm512_maskz_mov_ps(approx, x);
    const __m512 z = _mm512_mul_ps(_mm512_castsi512_ps(_mm512_maskz_mov_epi32(approx, magnitude)),
                                   _mm512_set1_ps(0.707106781186547524f));
    const __m512 one = _mm512_set1_ps(1.0f);
    // Abramowitz & Stegun 7.1.26: erfc(z) ≈ exp(-z²) * t * P(t), z >= 0.
    const __m512 t = _mm512_div_ps(one, _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), z, one));
    __m512 p = _mm512_set1_ps(1.061405429f);
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.453152027f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.421413741f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-0.284496736f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.254829592f));
    const __m512 erfc = _mm512_mul_ps(_mm512_mul_ps(p, t),
                                      detail::ExpFloat32Vector_AVX512(_mm512_mul_ps(
                                          _mm512_set1_ps(-0.5f), _mm512_mul_ps(regular, regular))));
    const __mmask16 negative =
        _mm512_cmplt_epi32_mask(_mm512_castps_si512(regular), _mm512_setzero_si512());
    const __m512 factor = _mm512_mask_sub_ps(erfc, ~negative, _mm512_set1_ps(2.0f), erfc);
    const __m512 result = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), regular), factor);
    _mm512_mask_storeu_ps(output, approx, result);
  }

  for (unsigned int scalar = active & ~approx; scalar != 0; scalar &= scalar - 1) {
    const auto lane = std::countr_zero(scalar);
    output[lane] = detail::GeluErfScalar(input[lane]);
  }
}

} // namespace

void GeluFloat32_AVX512(const float *input, float *output, std::size_t count) {
  std::size_t index = 0;
  for (; count - index >= 16; index += 16) {
    GeluBlock(input + index, output + index, 0xffffu);
  }
  if (index < count) {
    const auto tail = static_cast<__mmask16>((1u << (count - index)) - 1u);
    GeluBlock(input + index, output + index, tail);
  }
}

} // namespace ml_cpu_compute
