// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

namespace ml_cpu_compute::detail {

template <typename T> T GeluErfScalar(T x) {
  return (T(0.5) * x) * (T(1) + std::erf(x * std::sqrt(T(0.5))));
}

} // namespace ml_cpu_compute::detail
