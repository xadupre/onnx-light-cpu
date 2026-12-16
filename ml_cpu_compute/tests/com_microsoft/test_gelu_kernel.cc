// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/com_microsoft/gelu.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/half_conversion.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

double ReferenceGelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }

TEST(GeluKernel, PortableTypesAndInPlace) {
  const std::vector<float> input = {-20, -3, -1, -0.0f, 0, 0.5f, 1, 3, 20};
  auto floats = input;
  ml_cpu_compute::GeluFloat32(floats.data(), floats.data(), floats.size());
  std::vector<double> doubles(input.begin(), input.end());
  ml_cpu_compute::GeluFloat64(doubles.data(), doubles.data(), doubles.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    EXPECT_NEAR(floats[i], ReferenceGelu(input[i]), 1e-6);
    EXPECT_NEAR(doubles[i], ReferenceGelu(input[i]), 1e-12);
  }
  EXPECT_TRUE(std::signbit(floats[3]));
  for (bool bfloat16 : {false, true}) {
    const auto encode = bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits
                                 : ml_cpu_compute::detail::FloatToFloat16Bits;
    const auto decode = bfloat16 ? ml_cpu_compute::detail::Bfloat16BitsToFloat
                                 : ml_cpu_compute::detail::Float16BitsToFloat;
    std::vector<std::uint16_t> half;
    for (float x : input) {
      half.push_back(encode(x));
    }
    if (bfloat16) {
      ml_cpu_compute::GeluBFloat16(half.data(), half.data(), half.size());
    } else {
      ml_cpu_compute::GeluFloat16(half.data(), half.data(), half.size());
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
      EXPECT_NEAR(decode(half[i]), ReferenceGelu(input[i]), bfloat16 ? 0.01 : 0.001);
    }
  }
}

struct InlineExecutor {
  std::int64_t dispatches = 0;
  std::int64_t blocks = 0;

  static void Run(void *context, std::int64_t count, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &executor = *static_cast<InlineExecutor *>(context);
    ++executor.dispatches;
    executor.blocks = count;
    for (std::int64_t i = 0; i < count; ++i) {
      task(task_context, i);
    }
  }
};

TEST(GeluKernel, Float32ErfAccuracyAcrossExecutorRanges) {
  constexpr std::size_t count = 4096 * 128;
  std::vector<float> input(count), output(count);
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = -4.25f + 8.5f * static_cast<float>(i) / static_cast<float>(count - 1);
  }

  InlineExecutor executor;
  const ml_cpu_compute::ExecutionExecutorView view{&executor, 4, InlineExecutor::Run};
  const ml_cpu_compute::ExecutionExecutorScope scope(&view);
  ml_cpu_compute::GeluFloat32(input.data(), output.data(), 17);
  EXPECT_EQ(executor.dispatches, 0);
  ml_cpu_compute::GeluFloat32(input.data(), output.data(), count);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_GT(executor.blocks, 1);
  for (std::size_t i = 0; i < count; ++i) {
    ASSERT_NEAR(output[i], ReferenceGelu(input[i]), 1e-6) << "input: " << input[i];
  }

  ml_cpu_compute::ExecuteRanges(
      2, ml_cpu_compute::ExecutionSchedule{1, 1, 2}, 1, [&](std::int64_t begin, std::int64_t end) {
        constexpr std::size_t half = count / 2;
        const auto first = static_cast<std::size_t>(begin) * half;
        ml_cpu_compute::GeluFloat32(input.data() + first, output.data() + first,
                                    static_cast<std::size_t>(end - begin) * half);
      });
  EXPECT_EQ(executor.dispatches, 2);
}

TEST(GeluKernel, Float32InPlaceSpecialValuesAndTails) {
  constexpr auto infinity = std::numeric_limits<float>::infinity();
  constexpr auto denorm = std::numeric_limits<float>::denorm_min();
  constexpr auto max = std::numeric_limits<float>::max();
  const float corpus[] = {-0.0f,     0.0f,     -denorm,
                          denorm,    -20.0f,   20.0f,
                          -infinity, infinity, std::numeric_limits<float>::quiet_NaN(),
                          -max,      max,      -0.02813f,
                          1.25f};
  constexpr float sentinel = 42.0f;
  for (std::size_t tail = 0; tail < 16; ++tail) {
    const std::size_t count = 32768 + tail;
    std::vector<float> values(count + 2, 1.25f);
    values.front() = values.back() = sentinel;
    float *data = values.data() + 1;
    for (std::size_t i = 0; i < std::size(corpus); ++i) {
      data[i] = data[count - 1 - i] = corpus[i];
    }
    ml_cpu_compute::GeluFloat32(data, data, count);
    for (std::size_t i = 0; i < std::size(corpus); ++i) {
      const float x = corpus[i];
      const float expected = (0.5f * x) * (1.0f + std::erf(x * std::sqrt(0.5f)));
      for (float result : {data[i], data[count - 1 - i]}) {
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(result));
        } else if (expected == 0.0f) {
          EXPECT_EQ(result, 0.0f);
          EXPECT_EQ(std::signbit(result), std::signbit(expected));
        } else if (!std::isfinite(expected) || std::abs(x) > 4.0f) {
          EXPECT_EQ(result, expected);
        } else {
          EXPECT_NEAR(result, expected, 1e-6);
        }
      }
    }
    EXPECT_EQ(values.front(), sentinel);
    EXPECT_EQ(values.back(), sentinel);
  }
}

TEST(GeluKernel, EmptyAndOverflow) {
  ml_cpu_compute::GeluFloat32(nullptr, nullptr, 0);
  ml_cpu_compute::GeluFloat64(nullptr, nullptr, 0);
  ml_cpu_compute::GeluFloat16(nullptr, nullptr, 0);
  ml_cpu_compute::GeluBFloat16(nullptr, nullptr, 0);
  const auto count = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW(ml_cpu_compute::GeluFloat32(nullptr, nullptr, count), std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::GeluFloat64(nullptr, nullptr, count), std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::GeluFloat16(nullptr, nullptr, count), std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::GeluBFloat16(nullptr, nullptr, count), std::invalid_argument);
}

} // namespace
