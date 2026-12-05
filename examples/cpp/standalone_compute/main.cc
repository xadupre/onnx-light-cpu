// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <ml_cpu_compute/math/math.h>

#include <array>
#include <iostream>

int main() {
  // Multiply a row-major 2x3 matrix by a 3x2 matrix, without a bias.
  const std::array<float, 6> a{1, 2, 3, 4, 5, 6};
  const std::array<float, 6> b{7, 8, 9, 10, 11, 12};
  std::array<float, 4> output{};
  ml_cpu_compute::GemmFloat32(false, false, 2, 2, 3, 1.0f, a.data(), b.data(), 0.0f, nullptr,
                              output.data());

  std::cout << output[0] << ' ' << output[1] << '\n' << output[2] << ' ' << output[3] << '\n';
  // These small integer results are represented exactly in float32.
  if (output != std::array<float, 4>{58, 64, 139, 154}) {
    std::cerr << "Unexpected matrix product.\n";
    return 1;
  }
  return 0;
}
