// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/com_microsoft/gelu.h"
#include "gelu_impl.h"
#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/unary_execution_tuning.h"
#include "ml_cpu_compute/simd_level.h"

#include <cmath>
#include <type_traits>

namespace ml_cpu_compute {

namespace detail {

float GeluErfScalar(float x) { return (0.5f * x) * (1.0f + std::erf(x * std::sqrt(0.5f))); }

double GeluErfScalar(double x) { return (0.5 * x) * (1.0 + std::erf(x * std::sqrt(0.5))); }

} // namespace detail

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
void GeluFloat32_AVX512(const float *input, float *output, std::size_t count);
#endif

namespace {

constexpr UnaryExecutionTuning kGeluExecutionTuning{128 * 1024, 32 * 1024, 32, false};

template <typename T> void ComputeScalarRange(const T *input, T *output, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    output[i] = detail::GeluErfScalar(input[i]);
  }
}

template <typename T> void Compute(const T *input, T *output, std::size_t count) {
  CheckedByteSize(count, sizeof(T), "Gelu", "tensor byte size");
  auto range = &ComputeScalarRange<T>;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kMinAvx512Elements =
        kGeluExecutionTuning.parallel_threshold_bytes / sizeof(float);
    if (count >= kMinAvx512Elements) {
      static const bool avx512 = DetectSimdLevel() >= SimdLevel::kAVX512;
      if (avx512) {
        range = &GeluFloat32_AVX512;
      }
    }
  }
#endif
  ExecuteUnaryRanges<T>(count, kGeluExecutionTuning, [=](std::int64_t begin, std::int64_t end) {
    range(input + begin, output + begin, static_cast<std::size_t>(end - begin));
  });
}

template <bool BFloat16>
void ComputeHalf(const std::uint16_t *input, std::uint16_t *output, std::size_t count) {
  CheckedByteSize(count, sizeof(std::uint16_t), "Gelu", "tensor byte size");
  ExecuteUnaryRanges<std::uint16_t>(
      count, kGeluExecutionTuning, [=](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
          const float x = BFloat16 ? detail::Bfloat16BitsToFloat(input[i])
                                   : detail::Float16BitsToFloat(input[i]);
          const float y = detail::GeluErfScalar(x);
          output[i] = BFloat16 ? detail::FloatToBFloat16Bits(y) : detail::FloatToFloat16Bits(y);
        }
      });
}

} // namespace

void GeluFloat32(const float *input, float *output, std::size_t count) {
  Compute(input, output, count);
}
void GeluFloat64(const double *input, double *output, std::size_t count) {
  Compute(input, output, count);
}
void GeluFloat16(const std::uint16_t *input, std::uint16_t *output, std::size_t count) {
  ComputeHalf<false>(input, output, count);
}
void GeluBFloat16(const std::uint16_t *input, std::uint16_t *output, std::size_t count) {
  ComputeHalf<true>(input, output, count);
}

} // namespace ml_cpu_compute
