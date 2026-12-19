// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ml_cpu_compute {

/// Validated byte layout. The output is ``blocks * repeats`` units of ``unit_bytes``; each unit
/// copies one contiguous input block selected by the outer output coordinates of its block.
struct TileCopyPlan {
  static constexpr std::size_t kMaxRank = 16;
  /// Number of outer dimensions preceding the innermost repeated dimension.
  std::size_t rank = 0;
  std::array<int64_t, kMaxRank> output_dimensions{};
  std::array<int64_t, kMaxRank> input_dimensions{};
  /// Input byte stride of each outer dimension.
  std::array<int64_t, kMaxRank> input_strides{};
  /// Product of ``output_dimensions``.
  int64_t blocks = 0;
  /// Consecutive copies of the same input block in each output block.
  int64_t repeats = 0;
  std::size_t unit_bytes = 0;
};

/// Copies a checked layout with disjoint input/output buffers; never throws in workers.
void TileCopy(const void *data, void *output, const TileCopyPlan &plan);

} // namespace ml_cpu_compute
