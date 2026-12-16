// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/binary/binary_comparison.h"

#include <cstring>
#include <immintrin.h>

namespace ml_cpu_compute {

void BinaryCompareInt16Greater_AVX512BW(const std::int16_t *left, const std::int16_t *right,
                                        std::uint8_t *out, std::size_t count) {
  if (count < kBinaryCompareInt16GreaterAvx512MinElements) {
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = left[i] > right[i];
    }
    return;
  }

  std::size_t i = 0;
  for (; count - i >= 32; i += 32) {
    const auto a = _mm512_loadu_si512(left + i);
    const auto b = _mm512_loadu_si512(right + i);
    const __mmask32 greater = _mm512_cmp_epi16_mask(a, b, _MM_CMPINT_GT);
    const auto packed = _mm512_cvtepi16_epi8(_mm512_maskz_set1_epi16(greater, 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), packed);
  }
  if (i < count) {
    const std::size_t remaining = count - i;
    const auto active = static_cast<__mmask32>((std::uint32_t{1} << remaining) - std::uint32_t{1});
    const auto a = _mm512_maskz_loadu_epi16(active, left + i);
    const auto b = _mm512_maskz_loadu_epi16(active, right + i);
    const __mmask32 greater = _mm512_cmp_epi16_mask(a, b, _MM_CMPINT_GT) & active;
    const auto packed = _mm512_cvtepi16_epi8(_mm512_maskz_set1_epi16(greater, 1));
    std::memcpy(out + i, &packed, remaining);
  }
}

} // namespace ml_cpu_compute
