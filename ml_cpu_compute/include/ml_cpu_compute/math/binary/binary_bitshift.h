// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace ml_cpu_compute::detail {

enum class ShiftInputMode : std::uint8_t {
  kContiguous,
  kLeftScalar,
  kRightScalar,
};

template <typename T, bool Left> T BitShiftValue(T value, T amount) {
  if constexpr (std::is_signed_v<T>) {
    if (amount < 0 || amount > std::numeric_limits<T>::digits) {
      return !Left && value < 0 ? T(-1) : T(0);
    }
  }
  // C++20 defines arithmetic right shift. Left shift uses unsigned arithmetic
  // so signed values, including negative values, have modulo-width semantics.
  if constexpr (Left) {
    if constexpr (std::is_signed_v<T>) {
      using U = std::make_unsigned_t<T>;
      return static_cast<T>(static_cast<U>(value) << static_cast<U>(amount));
    } else {
      return static_cast<T>(value << amount);
    }
  } else {
    return static_cast<T>(value >> amount);
  }
}

template <typename T, bool Left, ShiftInputMode Mode>
void BinaryBitShift_Scalar(const T *left, const T *right, T *out, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    const T lhs = left[Mode == ShiftInputMode::kLeftScalar ? 0 : i];
    const T rhs = right[Mode == ShiftInputMode::kRightScalar ? 0 : i];
    out[i] = BitShiftValue<T, Left>(lhs, rhs);
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2
template <typename T, bool Left, ShiftInputMode Mode>
void BinaryBitShift_AVX2(const T *left, const T *right, T *out, std::size_t count);

template <typename T> bool BinaryBitShiftHasInvalidAmount_AVX2(const T *shifts, std::size_t count);
#endif

} // namespace ml_cpu_compute::detail
