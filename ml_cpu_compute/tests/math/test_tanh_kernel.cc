// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <thread>
#include <vector>

namespace {

using FloatKernel = void (*)(const float *, float *, std::size_t);
using HalfKernel = void (*)(const std::uint16_t *, std::uint16_t *, std::size_t);

std::vector<FloatKernel> FloatKernels() {
  std::vector<FloatKernel> kernels{ml_cpu_compute::TanhFloat32, ml_cpu_compute::TanhFloat32_Scalar};
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2 &&
      ml_cpu_compute::CpuSupportsFma()) {
    kernels.push_back(ml_cpu_compute::TanhFloat32_AVX2_FMA);
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX512) {
    kernels.push_back(ml_cpu_compute::TanhFloat32_AVX512);
  }
#endif
  return kernels;
}

void ExpectTanh(float input, float actual) {
  SCOPED_TRACE(::testing::Message() << "input bits=" << std::bit_cast<std::uint32_t>(input));
  const float expected = static_cast<float>(std::tanh(static_cast<double>(input)));
  if (std::isnan(input)) {
    EXPECT_TRUE(std::isnan(actual));
    EXPECT_EQ(std::signbit(actual), std::signbit(input));
    EXPECT_NE(std::bit_cast<std::uint32_t>(actual) & 0x00400000u, 0u);
  } else if (std::fabs(input) <= std::numeric_limits<float>::min() || std::isinf(input)) {
    EXPECT_EQ(std::bit_cast<std::uint32_t>(actual), std::bit_cast<std::uint32_t>(expected));
  } else {
    EXPECT_NEAR(actual, expected, std::fabs(expected) * 5e-7f);
    EXPECT_LE(std::fabs(actual), 1.0f);
    EXPECT_EQ(std::signbit(actual), std::signbit(input));
  }
}

std::vector<float> Corpus() {
  const float inf = std::numeric_limits<float>::infinity();
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float normal = std::numeric_limits<float>::min();
  return {-inf,
          -std::numeric_limits<float>::max(),
          -100.0f,
          -10.0f,
          -9.0f,
          -1.0f,
          -0.25f,
          -0x1p-12f,
          -normal,
          -tiny,
          -0.0f,
          0.0f,
          tiny,
          std::nextafter(normal, 0.0f),
          normal,
          0x1p-12f,
          std::nextafter(0.25f, 0.0f),
          0.25f,
          std::nextafter(0.25f, 1.0f),
          1.0f,
          9.0f,
          10.0f,
          100.0f,
          std::numeric_limits<float>::max(),
          inf,
          std::bit_cast<float>(0x7fc12345u),
          std::bit_cast<float>(0xffc12345u),
          std::bit_cast<float>(0x7f812345u),
          std::bit_cast<float>(0xff812345u)};
}

TEST(TanhKernel, EmptyNullBuffers) {
  for (const auto kernel : FloatKernels()) {
    kernel(nullptr, nullptr, 0);
  }
  ml_cpu_compute::TanhFloat64(nullptr, nullptr, 0);
  ml_cpu_compute::TanhFloat16(nullptr, nullptr, 0);
  ml_cpu_compute::TanhBFloat16(nullptr, nullptr, 0);
}

TEST(TanhKernel, Float32SizesTailsUnalignedInPlaceAndSpecialValues) {
  const auto corpus = Corpus();
  std::vector<std::size_t> sizes{127, 128, 129, 1023, 1024, 1025, 65535};
  for (std::size_t count = 0; count <= 65; ++count) {
    sizes.push_back(count);
  }
  for (const auto kernel : FloatKernels()) {
    for (const auto count : sizes) {
      for (const std::size_t offset : {1, 3, 8}) {
        for (const bool in_place : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << "count=" << count << " offset=" << offset << " inplace=" << in_place);
          std::vector<float> input(count + offset + 1, 42.0f);
          std::vector<float> output(input.size(), 42.0f);
          for (std::size_t i = 0; i < count; ++i) {
            input[offset + i] = corpus[i % corpus.size()];
          }
          float *result = (in_place ? input.data() : output.data()) + offset;
          kernel(input.data() + offset, result, count);
          for (std::size_t i = 0; i < count; ++i) {
            ExpectTanh(corpus[i % corpus.size()], result[i]);
          }
          for (const auto *buffer : {&input, &output}) {
            for (std::size_t i = 0; i < offset; ++i) {
              EXPECT_EQ((*buffer)[i], 42.0f);
            }
            EXPECT_EQ(buffer->back(), 42.0f);
          }
        }
      }
    }
  }
}

TEST(TanhKernel, Float32DenseAndRandomBitPatterns) {
  std::vector<float> input(131072), output(input.size());
  std::uint32_t state = 123;
  for (std::size_t i = 0; i < input.size() / 2; ++i) {
    input[2 * i] = -10.0f + 20.0f * static_cast<float>(i) / 65535.0f;
    state = state * 1664525u + 1013904223u;
    input[2 * i + 1] = std::bit_cast<float>(state);
  }
  for (const auto kernel : FloatKernels()) {
    kernel(input.data(), output.data(), input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      ExpectTanh(input[i], output[i]);
    }
  }
}

TEST(TanhKernel, Float32SpecialValuesInEveryTail) {
  for (const auto kernel : FloatKernels()) {
    for (const float value : Corpus()) {
      for (std::size_t count = 1; count <= 33; ++count) {
        SCOPED_TRACE(count);
        std::vector<float> input(count, value), output(count);
        kernel(input.data(), output.data(), count);
        for (const float actual : output) {
          ExpectTanh(value, actual);
        }
      }
    }
  }
}

TEST(TanhKernel, Float32CancellationAndExponentBoundaries) {
  std::vector<float> input;
  // Dense coverage where exp rounds close to one, including the tiny-input cutoff.
  for (std::uint32_t i = 0; i <= 65536; ++i) {
    const float value = static_cast<float>(i) * 0x1p-18f;
    input.push_back(value);
    input.push_back(-value);
  }
  // exp(-2*abs(x)) changes its power-of-two scale at these half-integer boundaries.
  for (int exponent = 0; exponent < 29; ++exponent) {
    const float boundary = static_cast<float>((exponent + 0.5) * std::log(2.0) / 2.0);
    for (const float value : {std::nextafter(boundary, 0.0f), boundary,
                              std::nextafter(boundary, std::numeric_limits<float>::infinity())}) {
      input.push_back(value);
      input.push_back(-value);
    }
  }
  std::vector<float> output(input.size());
  for (const auto kernel : FloatKernels()) {
    kernel(input.data(), output.data(), input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      ExpectTanh(input[i], output[i]);
    }
  }
}

TEST(TanhKernel, Float32LogarithmicMagnitudesAndReductionNeighbors) {
  std::vector<float> input;
  for (int exponent = -126; exponent <= 4; ++exponent) {
    for (int mantissa = 0; mantissa < 256; ++mantissa) {
      const float value = std::ldexp(1.0f + static_cast<float>(mantissa) / 256.0f, exponent);
      input.push_back(value);
      input.push_back(-value);
    }
  }
  // Cover both scale changes and zero reduced arguments in exp(-2*abs(x)).
  for (int step = 1; step <= 58; ++step) {
    const float boundary = static_cast<float>(step * std::log(2.0) / 4.0);
    const auto bits = std::bit_cast<std::uint32_t>(boundary);
    for (int offset = -32; offset <= 32; ++offset) {
      const float value = std::bit_cast<float>(bits + offset);
      input.push_back(value);
      input.push_back(-value);
    }
  }
  std::vector<float> output(input.size());
  for (const auto kernel : FloatKernels()) {
    kernel(input.data(), output.data(), input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      ExpectTanh(input[i], output[i]);
    }
  }
}

TEST(TanhKernel, Float32ExactSaturationInEveryTail) {
  for (const auto kernel : FloatKernels()) {
    for (const float magnitude :
         {10.0f, std::nextafter(10.0f, 11.0f), std::numeric_limits<float>::max(),
          std::numeric_limits<float>::infinity()}) {
      for (std::size_t count = 1; count <= 33; ++count) {
        std::vector<float> input(count), output(count);
        for (std::size_t i = 0; i < count; ++i) {
          input[i] = i % 2 ? -magnitude : magnitude;
        }
        kernel(input.data(), output.data(), count);
        for (std::size_t i = 0; i < count; ++i) {
          EXPECT_EQ(output[i], i % 2 ? -1.0f : 1.0f);
        }
      }
    }
  }
}

float HalfToFloat(std::uint16_t bits, bool bfloat16) {
  return bfloat16 ? ml_cpu_compute::detail::Bfloat16BitsToFloat(bits)
                  : ml_cpu_compute::detail::Float16BitsToFloat(bits);
}

std::uint16_t FloatToHalf(float value, bool bfloat16) {
  return bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(value)
                  : ml_cpu_compute::detail::FloatToFloat16Bits(value);
}

void ExpectHalf(std::uint16_t input, std::uint16_t actual, bool bfloat16) {
  const float value = HalfToFloat(input, bfloat16);
  const float expected = static_cast<float>(std::tanh(static_cast<double>(value)));
  if (std::isnan(value)) {
    EXPECT_TRUE(std::isnan(HalfToFloat(actual, bfloat16)));
    EXPECT_EQ(actual & 0x8000u, input & 0x8000u);
  } else {
    const auto bits = FloatToHalf(expected, bfloat16);
    // Float32 approximation may cross a half-precision rounding midpoint.
    EXPECT_LE(std::abs(static_cast<int>(actual) - static_cast<int>(bits)), 1);
    if (expected == 0.0f || std::fabs(value) < 0x1p-12f || std::isinf(value)) {
      EXPECT_EQ(actual, bits);
    }
  }
}

TEST(TanhKernel, ExhaustiveFloat16AndBFloat16) {
  for (const bool bfloat16 : {false, true}) {
    const HalfKernel kernel = bfloat16 ? ml_cpu_compute::TanhBFloat16 : ml_cpu_compute::TanhFloat16;
    for (const bool in_place : {false, true}) {
      std::vector<std::uint16_t> input(65538, 42), output(input.size(), 42);
      for (std::uint32_t bits = 0; bits < 65536; ++bits) {
        input[bits + 1] = static_cast<std::uint16_t>(bits);
      }
      auto *result = (in_place ? input.data() : output.data()) + 1;
      kernel(input.data() + 1, result, 65536);
      for (std::uint32_t bits = 0; bits < 65536; ++bits) {
        SCOPED_TRACE(::testing::Message() << "bits=" << bits << " bfloat16=" << bfloat16);
        ExpectHalf(static_cast<std::uint16_t>(bits), result[bits], bfloat16);
      }
      EXPECT_EQ(input.front(), 42);
      EXPECT_EQ(input.back(), 42);
      EXPECT_EQ(output.front(), 42);
      EXPECT_EQ(output.back(), 42);
    }
  }
}

TEST(TanhKernel, HalfSizesTailsAndConversionBlockBoundaries) {
  std::vector<std::size_t> sizes{1023, 1024, 1025, 2047, 2048, 2049};
  for (std::size_t count = 0; count <= 65; ++count) {
    sizes.push_back(count);
  }
  const auto corpus = Corpus();
  for (const bool bfloat16 : {false, true}) {
    const HalfKernel kernel = bfloat16 ? ml_cpu_compute::TanhBFloat16 : ml_cpu_compute::TanhFloat16;
    for (const auto count : sizes) {
      for (const bool in_place : {false, true}) {
        std::vector<std::uint16_t> input(count + 2, 42), output(input.size(), 42);
        for (std::size_t i = 0; i < count; ++i) {
          input[i + 1] = FloatToHalf(corpus[i % corpus.size()], bfloat16);
        }
        auto *result = (in_place ? input.data() : output.data()) + 1;
        kernel(input.data() + 1, result, count);
        for (std::size_t i = 0; i < count; ++i) {
          ExpectHalf(FloatToHalf(corpus[i % corpus.size()], bfloat16), result[i], bfloat16);
        }
        EXPECT_EQ(input.front(), 42);
        EXPECT_EQ(input.back(), 42);
        EXPECT_EQ(output.front(), 42);
        EXPECT_EQ(output.back(), 42);
      }
    }
  }
}

struct InlineExecutor {
  std::int64_t dispatches = 0;
  std::int64_t blocks = 0;
  bool concurrent = false;

  static void Run(void *context, std::int64_t count, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<InlineExecutor *>(context);
    ++self.dispatches;
    self.blocks = count;
    std::vector<std::thread> workers;
    for (std::int64_t i = 1; i < count; ++i) {
      if (self.concurrent) {
        workers.emplace_back(task, task_context, i);
      } else {
        task(task_context, i);
      }
    }
    task(task_context, 0);
    for (auto &worker : workers) {
      worker.join();
    }
  }
};

TEST(TanhKernel, Float64PrecisionAndExecutorRanges) {
  InlineExecutor executor;
  const ml_cpu_compute::ExecutionExecutorView view{&executor, 4, InlineExecutor::Run};
  const ml_cpu_compute::ExecutionExecutorScope scope(&view);
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double inf = std::numeric_limits<double>::infinity();
  const double values[]{
      std::nextafter(0.25, 1.0), -0.0, tiny, -inf, inf, std::numeric_limits<double>::quiet_NaN()};
  std::vector<double> input(65537);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = values[i % std::size(values)];
  }
  double single;
  ml_cpu_compute::TanhFloat64(input.data(), &single, 1);
  EXPECT_EQ(executor.dispatches, 0);
  EXPECT_DOUBLE_EQ(single, std::tanh(values[0]));
  ml_cpu_compute::TanhFloat64(input.data(), input.data(), input.size());
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_GT(executor.blocks, 1);
  for (std::size_t i = 0; i < input.size(); ++i) {
    const double expected = std::tanh(values[i % std::size(values)]);
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(input[i]));
    } else if (std::isnormal(expected)) {
      EXPECT_DOUBLE_EQ(input[i], expected);
    } else {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(input[i]), std::bit_cast<std::uint64_t>(expected));
    }
  }
}

TEST(TanhKernel, ExecutorSmallLargeAndNestedRanges) {
  for (const std::size_t count : {202048, 1048579}) {
    SCOPED_TRACE(count);
    InlineExecutor executor;
    const ml_cpu_compute::ExecutionExecutorView view{&executor, 4, InlineExecutor::Run};
    const ml_cpu_compute::ExecutionExecutorScope scope(&view);
    std::vector<float> input(count), output(count, 42.0f);
    for (std::size_t i = 0; i < count; ++i) {
      input[i] = static_cast<float>(i % 101) / 13.0f - 4.0f;
    }
    ml_cpu_compute::TanhFloat32(input.data(), output.data(), 1024);
    EXPECT_EQ(executor.dispatches, 0);
    executor.concurrent = count >= 512 * 1024;
    ml_cpu_compute::TanhFloat32(input.data(), output.data(), count);
    EXPECT_EQ(executor.dispatches, 1);
    EXPECT_GT(executor.blocks, 1);
    for (std::size_t i = 0; i < count; ++i) {
      ExpectTanh(input[i], output[i]);
    }
    for (const bool bfloat16 : {false, true}) {
      const HalfKernel kernel =
          bfloat16 ? ml_cpu_compute::TanhBFloat16 : ml_cpu_compute::TanhFloat16;
      std::vector<std::uint16_t> half_input(count), half_output(count, 42);
      for (std::size_t i = 0; i < count; ++i) {
        half_input[i] = FloatToHalf(input[i], bfloat16);
      }
      const auto before = executor.dispatches;
      kernel(half_input.data(), half_output.data(), 1024);
      EXPECT_EQ(executor.dispatches, before);
      kernel(half_input.data(), half_output.data(), count);
      EXPECT_EQ(executor.dispatches, before + 1);
      EXPECT_GT(executor.blocks, 1);
      for (std::size_t i = 0; i < count; ++i) {
        ExpectHalf(half_input[i], half_output[i], bfloat16);
      }
      const auto nested_before = executor.dispatches;
      std::fill(output.begin(), output.end(), 42.0f);
      std::fill(half_output.begin(), half_output.end(), 42);
      ml_cpu_compute::ExecuteRanges(
          2, ml_cpu_compute::ExecutionSchedule{1, 1, 2}, 1,
          [&](std::int64_t begin, std::int64_t end) {
            EXPECT_TRUE(ml_cpu_compute::ExecutionInParallelRegion());
            const auto first = count * static_cast<std::size_t>(begin) / 2;
            const auto last = count * static_cast<std::size_t>(end) / 2;
            ml_cpu_compute::TanhFloat32(input.data() + first, output.data() + first, last - first);
            kernel(half_input.data() + first, half_output.data() + first, last - first);
          });
      EXPECT_EQ(executor.dispatches, nested_before + 1);
      for (std::size_t i = 0; i < count; ++i) {
        ExpectTanh(input[i], output[i]);
        ExpectHalf(half_input[i], half_output[i], bfloat16);
      }
    }
  }
}

TEST(TanhKernel, Float32DispatchesAtCacheSizedBoundary) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is unavailable";
  }
  InlineExecutor executor;
  const ml_cpu_compute::ExecutionExecutorView view{&executor, 8, InlineExecutor::Run};
  const ml_cpu_compute::ExecutionExecutorScope scope(&view);
  std::vector<float> input(65535, 0.5f), output(input.size());
  ml_cpu_compute::TanhFloat32(input.data(), output.data(), 32767);
  EXPECT_EQ(executor.dispatches, 0);
  ml_cpu_compute::TanhFloat32(input.data(), output.data(), 32768);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.blocks, 2);
  ml_cpu_compute::TanhFloat32(input.data(), output.data(), input.size());
  EXPECT_EQ(executor.dispatches, 2);
  EXPECT_GT(executor.blocks, 1);
  EXPECT_LE(executor.blocks, 4);
}

} // namespace
