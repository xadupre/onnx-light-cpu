// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/tensor/split.h"

#include <gtest/gtest.h>

#include <array>

namespace {

TEST(SplitCopyOutputs, SingleRowWithEmptyOutputs) {
  const std::array<uint8_t, 5> source{1, 2, 3, 4, 5};
  std::array<uint8_t, 2> first{};
  std::array<uint8_t, 3> second{};
  const std::array<void *, 6> outputs{nullptr, first.data(),  nullptr,
                                      nullptr, second.data(), nullptr};
  const std::array<std::size_t, 6> widths{0, first.size(), 0, 0, second.size(), 0};

  ml_cpu_compute::SplitCopyOutputs(source.data(), outputs, 1, source.size(), widths);

  EXPECT_EQ(first, (std::array<uint8_t, 2>{1, 2}));
  EXPECT_EQ(second, (std::array<uint8_t, 3>{3, 4, 5}));
}

} // namespace
