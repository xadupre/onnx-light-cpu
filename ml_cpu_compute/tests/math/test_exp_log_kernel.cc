// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

struct InlineExecutor {
  std::int64_t dispatches = 0;
  std::int64_t blocks = 0;

  static void Run(void *context, std::int64_t num_blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<InlineExecutor *>(context);
    ++self.dispatches;
    self.blocks = num_blocks;
    for (std::int64_t block = 0; block < num_blocks; ++block) {
      task(task_context, block);
    }
  }
};

struct ThreadedExecutor {
  std::int64_t dispatches = 0;
  std::int64_t blocks = 0;
  std::atomic<std::int64_t> callbacks{0};

  static void Run(void *context, std::int64_t num_blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<ThreadedExecutor *>(context);
    ++self.dispatches;
    self.blocks = num_blocks;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(num_blocks));
    for (std::int64_t block = 0; block < num_blocks; ++block) {
      threads.emplace_back([&, block] {
        task(task_context, block);
        self.callbacks.fetch_add(1, std::memory_order_relaxed);
      });
    }
    for (auto &thread : threads) {
      thread.join();
    }
  }
};

struct PlanningExecutor {
  ml_cpu_compute::ExecutionWorkCost observed_cost{};
  std::int64_t plans = 0;

  static ml_cpu_compute::ExecutionParallelPlan Plan(void *context, std::int64_t,
                                                    const ml_cpu_compute::ExecutionWorkCost &cost,
                                                    std::int64_t, std::int64_t) {
    auto &self = *static_cast<PlanningExecutor *>(context);
    self.observed_cost = cost;
    ++self.plans;
    return {1, 1};
  }

  static void Run(void *, std::int64_t, void *, ml_cpu_compute::ExecutionBlockFn) {}
};

std::size_t SelectedExpLogFloat32Lanes() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  const auto level = ml_cpu_compute::DetectSimdLevel();
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (level >= ml_cpu_compute::SimdLevel::kAVX512) {
    return 16;
  }
#endif
  if (level >= ml_cpu_compute::SimdLevel::kAVX2) {
    return 8;
  }
  if (level >= ml_cpu_compute::SimdLevel::kSSE2) {
    return 4;
  }
#endif
  return 1;
}

// float16 <-> float32 helpers mirroring the reference implementation, used so
// the tests can express expectations in float and compare the rounded result.
float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1fu;
  std::uint32_t mant = h & 0x3ffu;
  std::uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 127u - 15u + 1u;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      f = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1f) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

std::uint16_t FloatToHalf(float value) {
  std::uint32_t x;
  std::memcpy(&x, &value, sizeof(x));
  const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
  const std::uint32_t biased = (x >> 23) & 0xffu;
  const std::uint32_t mant = x & 0x7fffffu;
  if (biased == 0xff) {
    return static_cast<std::uint16_t>(sign | (mant ? 0x7e00u : 0x7c00u));
  }
  const std::int32_t exp = static_cast<std::int32_t>(biased) - 127 + 15;
  if (exp >= 0x1f) {
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  if (exp <= 0) {
    if (exp < -10) {
      return sign;
    }
    std::uint32_t m = mant | 0x800000u;
    const int shift = 14 - exp;
    std::uint32_t half_mant = m >> shift;
    const std::uint32_t rem = m & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
      ++half_mant;
    }
    return static_cast<std::uint16_t>(sign | half_mant);
  }
  std::uint16_t half_mant = static_cast<std::uint16_t>(mant >> 13);
  const std::uint32_t rem = mant & 0x1fffu;
  std::uint16_t h =
      static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
    ++h;
  }
  return h;
}

float BFloat16ToFloat(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

std::uint16_t FloatToBFloat16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
  }
  return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// ---------------------------------------------------------------------------
// ExpFloat32
// ---------------------------------------------------------------------------

TEST(ExpFloat32, EmptyInput) {
  float dummy = 1.0f;
  ml_cpu_compute::ExpFloat32(&dummy, &dummy, 0);
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
TEST(SigmoidFloat32AVX512, TailsUnalignedInPlaceAndSpecialValues) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is unavailable";
  }
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> corpus = {
      -inf,   -104.0f, -100.0f, -90.0f, -87.0f,
      -10.0f, -1.0f,   -0.0f,   0.0f,   0.25f,
      1.0f,   10.0f,   90.0f,   inf,    std::numeric_limits<float>::quiet_NaN()};
  std::vector<std::size_t> counts;
  for (std::size_t count = 0; count <= 65; ++count) {
    counts.push_back(count);
  }
  counts.push_back(65535);
  for (const std::size_t count : counts) {
    for (const bool in_place : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "count=" << count << " in_place=" << in_place);
      std::vector<float> input(count + 2, 42.0f);
      std::vector<float> output(count + 2, 42.0f);
      for (std::size_t i = 0; i < count; ++i) {
        input[i + 1] = corpus[i % corpus.size()];
      }
      float *result = in_place ? input.data() + 1 : output.data() + 1;
      ml_cpu_compute::SigmoidFloat32_AVX512(input.data() + 1, result, count);
      for (std::size_t i = 0; i < count; ++i) {
        const double x = corpus[i % corpus.size()];
        const float expected = static_cast<float>(1.0 / (1.0 + std::exp(-x)));
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(result[i])) << i;
        } else {
          EXPECT_NEAR(result[i], expected,
                      std::fabs(expected) * 2e-6f + std::numeric_limits<float>::denorm_min())
              << i;
        }
      }
      EXPECT_EQ(input.front(), 42.0f);
      EXPECT_EQ(input.back(), 42.0f);
      EXPECT_EQ(output.front(), 42.0f);
      EXPECT_EQ(output.back(), 42.0f);
    }
  }
}

void ExpectPowResult(float actual, float expected) {
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else if (std::isinf(expected) || expected == 0.0f) {
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else {
    EXPECT_NEAR(actual, expected, std::fabs(expected) * 2e-5f);
  }
}

TEST(PowFloat32AVX512, IntegerMixedAndExceptionalLanesWithAliasing) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is unavailable";
  }
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> bases = {2.0f, -2.0f, 0.0f, -0.0f, inf, -inf, nan, 0.5f};
  const std::vector<float> exponents = {0.0f,  1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
                                        -1.0f, 0.5f, 1.5f, inf,  -inf, nan};
  for (std::size_t count = 0; count <= 49; ++count) {
    for (const bool integers_only : {false, true}) {
      for (int alias = 0; alias < 3; ++alias) {
        SCOPED_TRACE(::testing::Message()
                     << "count=" << count << " integers=" << integers_only << " alias=" << alias);
        std::vector<float> base(count + 2, 42.0f), exponent(count + 2, 42.0f);
        std::vector<float> output(count + 2, 42.0f), expected(count);
        for (std::size_t i = 0; i < count; ++i) {
          base[i + 1] = bases[i % bases.size()];
          exponent[i + 1] = exponents[i % (integers_only ? 6 : exponents.size())];
          expected[i] = std::pow(base[i + 1], exponent[i + 1]);
        }
        float *result = (alias == 1   ? base.data()
                         : alias == 2 ? exponent.data()
                                      : output.data()) +
                        1;
        ml_cpu_compute::PowFloat32_AVX512(base.data() + 1, exponent.data() + 1, result, count);
        for (std::size_t i = 0; i < count; ++i) {
          SCOPED_TRACE(i);
          ExpectPowResult(result[i], expected[i]);
        }
        for (const auto *values : {&base, &exponent, &output}) {
          EXPECT_EQ(values->front(), 42.0f);
          EXPECT_EQ(values->back(), 42.0f);
        }
      }
      for (const float base : bases) {
        std::vector<float> exponent(count + 2, 42.0f), expected(count);
        for (std::size_t i = 0; i < count; ++i) {
          exponent[i + 1] = exponents[i % (integers_only ? 6 : exponents.size())];
          expected[i] = std::pow(base, exponent[i + 1]);
        }
        ml_cpu_compute::PowFloat32LeftScalar_AVX512(base, exponent.data() + 1, exponent.data() + 1,
                                                    count);
        for (std::size_t i = 0; i < count; ++i) {
          SCOPED_TRACE(::testing::Message() << "base=" << base << " count=" << count << " i=" << i);
          ExpectPowResult(exponent[i + 1], expected[i]);
        }
        EXPECT_EQ(exponent.front(), 42.0f);
        EXPECT_EQ(exponent.back(), 42.0f);
      }
    }
  }
}
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(SigmoidFloat32AVX2FMA, HandlesVectorTailAndSpecialValues) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  std::vector<float> values = {-10.0f,
                               -3.0f,
                               -1.0f,
                               -0.0f,
                               0.0f,
                               0.25f,
                               1.0f,
                               3.0f,
                               10.0f,
                               -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN(),
                               -2.5f};
  const std::vector<float> input = values;
  ml_cpu_compute::SigmoidFloat32_AVX2_FMA(values.data(), values.data(), values.size());
  for (std::size_t index = 0; index < values.size(); ++index) {
    const float expected = 1.0f / (1.0f + std::exp(-input[index]));
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(values[index])) << index;
    } else {
      EXPECT_NEAR(values[index], expected, 2e-6f) << index;
    }
  }
}

TEST(SigmoidFloat32AVX2FMA, EveryTailUnalignedInPlaceAndSpecialValues) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  const float inf = std::numeric_limits<float>::infinity();
  const float tiny = std::numeric_limits<float>::denorm_min();
  const std::vector<float> corpus = {-inf,
                                     -104.0f,
                                     -100.0f,
                                     -90.0f,
                                     -87.33655f,
                                     -87.33654f,
                                     -8.0f,
                                     -1.0f,
                                     -tiny,
                                     -0.0f,
                                     0.0f,
                                     tiny,
                                     0.25f,
                                     1.0f,
                                     8.0f,
                                     87.33654f,
                                     90.0f,
                                     inf,
                                     std::numeric_limits<float>::quiet_NaN()};
  for (std::size_t count = 0; count <= 65; ++count) {
    for (const bool special_values : {false, true}) {
      for (const bool in_place : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "count=" << count << " special=" << special_values
                                          << " in_place=" << in_place);
        std::vector<float> input(count + 2, 42.0f), output(count + 2, 42.0f);
        for (std::size_t i = 0; i < count; ++i) {
          input[i + 1] = special_values ? corpus[i % corpus.size()]
                                        : static_cast<float>(static_cast<int>(i) - 32) * 0.25f;
        }
        const auto original = input;
        float *result = (in_place ? input.data() : output.data()) + 1;
        ml_cpu_compute::SigmoidFloat32_AVX2_FMA(input.data() + 1, result, count);
        for (std::size_t i = 0; i < count; ++i) {
          SCOPED_TRACE(i);
          const double x = original[i + 1];
          if (std::isnan(x)) {
            EXPECT_TRUE(std::isnan(result[i]));
          } else {
            const double exponent = std::exp(-std::abs(x));
            const double expected = (std::signbit(x) ? exponent : 1.0) / (1.0 + exponent);
            EXPECT_NEAR(result[i], expected, std::max(expected * 3e-7, 2.0 * tiny));
            if (std::isinf(x) || x == 0.0) {
              EXPECT_EQ(result[i], expected);
            }
          }
        }
        EXPECT_EQ(input.front(), 42.0f);
        EXPECT_EQ(input.back(), 42.0f);
        EXPECT_EQ(output.front(), 42.0f);
        EXPECT_EQ(output.back(), 42.0f);
        if (!in_place) {
          for (std::size_t i = 0; i < count; ++i) {
            if (std::isnan(original[i + 1])) {
              EXPECT_TRUE(std::isnan(input[i + 1]));
            } else {
              EXPECT_EQ(input[i + 1], original[i + 1]);
            }
          }
        }
      }
    }
  }
}

TEST(SoftmaxFloat32AVX2FMA, MatchesStableReferenceAcrossVectorTail) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  constexpr std::size_t rows = 3;
  constexpr std::size_t columns = 13;
  std::vector<float> input(rows * columns);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.375f;
  }
  std::vector<float> output(input.size());
  ml_cpu_compute::SoftmaxFloat32_AVX2_FMA(input.data(), output.data(), rows, columns);

  for (std::size_t row = 0; row < rows; ++row) {
    const float *row_input = input.data() + row * columns;
    const float maximum = *std::max_element(row_input, row_input + columns);
    double sum = 0.0;
    for (std::size_t column = 0; column < columns; ++column) {
      sum += std::exp(static_cast<double>(row_input[column] - maximum));
    }
    double output_sum = 0.0;
    for (std::size_t column = 0; column < columns; ++column) {
      const double expected = std::exp(static_cast<double>(row_input[column] - maximum)) / sum;
      EXPECT_NEAR(output[row * columns + column], expected, 2e-6) << row << "," << column;
      output_sum += output[row * columns + column];
    }
    EXPECT_NEAR(output_sum, 1.0, 2e-6) << row;
  }
}

TEST(SoftmaxFloat32AVX2FMA, WideRowsUnalignedInPlaceAndRangeBoundary) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  constexpr std::size_t rows = 3;
  for (const std::size_t columns : {31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 1026, 1027, 1028,
                                    1029, 1030, 1031, 2047, 2048, 2049}) {
    for (const float span : {8.0f, 87.0f, 87.01f, 104.0f}) {
      SCOPED_TRACE(::testing::Message() << "columns=" << columns << ", span=" << span);
      std::vector<float> input(rows * columns + 2, -123.0f);
      for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
          input[1 + row * columns + column] =
              16.0f -
              span * static_cast<float>((column + row) % columns) / static_cast<float>(columns - 1);
        }
      }
      for (const bool in_place : {false, true}) {
        std::vector<float> output = input;
        ml_cpu_compute::SoftmaxFloat32_AVX2_FMA(in_place ? output.data() + 1 : input.data() + 1,
                                                output.data() + 1, rows, columns);
        EXPECT_EQ(output.front(), -123.0f);
        EXPECT_EQ(output.back(), -123.0f);
        for (std::size_t row = 0; row < rows; ++row) {
          const float *x = input.data() + 1 + row * columns;
          const double maximum = *std::max_element(x, x + columns);
          double sum = 0.0;
          for (std::size_t column = 0; column < columns; ++column) {
            sum += std::exp(static_cast<double>(x[column]) - maximum);
          }
          double actual_sum = 0.0;
          for (std::size_t column = 0; column < columns; ++column) {
            const double expected = std::exp(static_cast<double>(x[column]) - maximum) / sum;
            const float actual = output[1 + row * columns + column];
            EXPECT_NEAR(actual, expected, expected * 2e-6 + 1e-44) << row << "," << column;
            actual_sum += actual;
          }
          EXPECT_NEAR(actual_sum, 1.0, 2e-6) << row;
        }
      }
    }
  }
}

TEST(SoftmaxFloat32AVX2FMA, NoncanonicalNaNsPropagateAcrossWideRows) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  for (const std::uint32_t bits : {0x7fc00001u, 0x7fc001ffu, 0xffc00001u, 0xffc001ffu}) {
    float nan;
    std::memcpy(&nan, &bits, sizeof(nan));
    for (const std::size_t position : {0, 7, 8, 15, 16, 31, 1023, 1024}) {
      std::vector<float> input(1025, 1.0f), output(input.size());
      input[position] = nan;
      ml_cpu_compute::SoftmaxFloat32_AVX2_FMA(input.data(), output.data(), 1, input.size());
      for (const float value : output) {
        EXPECT_TRUE(std::isnan(value)) << bits << "," << position;
      }
    }
  }
}

TEST(SoftmaxFloat32AVX2FMA, DominantLogitsPreserveSmallContributions) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  for (const std::size_t columns : {1024, 2047, 2048}) {
    for (const float small_logit : {-16.0f, -17.0f, -18.0f, -19.0f}) {
      std::vector<float> input(columns, small_logit), output(columns);
      std::fill_n(input.begin(), 8, 0.0f);
      const double sum =
          8.0 + static_cast<double>(columns - 8) * std::exp(static_cast<double>(small_logit));
      ml_cpu_compute::SoftmaxFloat32_AVX2_FMA(input.data(), output.data(), 1, columns);
      double actual_sum = 0.0;
      for (std::size_t column = 0; column < columns; ++column) {
        const double expected = std::exp(static_cast<double>(input[column])) / sum;
        EXPECT_NEAR(output[column], expected, expected * 2e-6) << columns << "," << small_logit;
        actual_sum += output[column];
      }
      EXPECT_NEAR(actual_sum, 1.0, 2e-6) << columns << "," << small_logit;
    }
  }
}

TEST(SoftmaxFloat32AVX2FMA, CausalMaskUnderflowsToExactZero) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  const float inf = std::numeric_limits<float>::infinity();
  // Masked lanes mixed with kept lanes in every vector, plus one lane with a
  // subnormal exponential, which must keep its small nonzero contribution.
  for (const float masked : {-65504.0f, -inf, -104.0f}) {
    constexpr std::size_t columns = 37;
    std::vector<float> input(columns), output(columns);
    for (std::size_t column = 0; column < columns; ++column) {
      input[column] = column % 3 == 0 ? static_cast<float>(column % 5) * 0.25f : masked;
    }
    input[columns - 1] = -95.0f;
    ml_cpu_compute::SoftmaxFloat32_AVX2_FMA(input.data(), output.data(), 1, columns);
    double sum = 0.0;
    for (const float value : input) {
      sum += std::exp(static_cast<double>(value) - 1.0);
    }
    for (std::size_t column = 0; column < columns; ++column) {
      const double expected = std::exp(static_cast<double>(input[column]) - 1.0) / sum;
      if (input[column] == masked) {
        EXPECT_EQ(output[column], 0.0f) << masked << "," << column;
      } else {
        EXPECT_NEAR(output[column], expected, 2e-6 * expected + 1e-44) << masked << "," << column;
      }
    }
    EXPECT_GT(output[columns - 1], 0.0f) << masked;
  }
}
#endif

TEST(ExpLogFloat32, CostModelUsesDispatchCosts) {
  constexpr std::size_t count = 16;
  std::vector<float> input(count, 1.0f);
  std::vector<float> output(count);
  PlanningExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &PlanningExecutor::Run,
                                             &PlanningExecutor::Plan};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);

  auto tuning = ml_cpu_compute::kDefaultExpLogExecutionTuning;
  tuning.parallel_threshold_bytes = 1;
  ml_cpu_compute::ExpFloat32WithTuning(input.data(), output.data(), count, tuning);
  const double exp_cycles = executor.observed_cost.compute_cycles;
  ml_cpu_compute::LogFloat32WithTuning(input.data(), output.data(), count, tuning);
  const double log_cycles = executor.observed_cost.compute_cycles;
  const double scale = 8.0 / static_cast<double>(SelectedExpLogFloat32Lanes());
  EXPECT_DOUBLE_EQ(exp_cycles, 1.5 * scale);
  EXPECT_DOUBLE_EQ(log_cycles, 100.0 * scale);

  EXPECT_EQ(executor.plans, 2);
}

TEST(ExpFloat32, MatchesStdOverRange) {
  for (std::size_t size : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1000, 1023, 1024, 1025}) {
    std::vector<float> in(size);
    std::vector<float> out(size, -1.0f);
    for (std::size_t i = 0; i < size; ++i) {
      in[i] = -20.0f + 40.0f * (static_cast<float>(i) / static_cast<float>(size));
    }
    ml_cpu_compute::ExpFloat32(in.data(), out.data(), size);
    for (std::size_t i = 0; i < size; ++i) {
      const float ref = std::exp(in[i]);
      EXPECT_NEAR(out[i], ref, std::fabs(ref) * 1e-5f + 1e-7f)
          << "at index " << i << " size=" << size << " x=" << in[i];
    }
  }
}

TEST(ExpFloat32, SpecialValues) {
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> in = {0.0f, -0.0f, 1.0f, -1.0f, inf, -inf, std::nanf(""), 200.0f, -200.0f};
  std::vector<float> out(in.size(), -1.0f);
  ml_cpu_compute::ExpFloat32(in.data(), out.data(), in.size());
  EXPECT_FLOAT_EQ(out[0], 1.0f);
  EXPECT_FLOAT_EQ(out[1], 1.0f);
  EXPECT_NEAR(out[2], std::exp(1.0f), 1e-4f);
  EXPECT_NEAR(out[3], std::exp(-1.0f), 1e-6f);
  EXPECT_EQ(out[4], inf);
  EXPECT_FLOAT_EQ(out[5], 0.0f);
  EXPECT_TRUE(std::isnan(out[6]));
  EXPECT_EQ(out[7], inf);
  EXPECT_FLOAT_EQ(out[8], 0.0f);
}

enum class FloatClass { kZero, kSubnormal, kNormal, kInfinity, kNan };

FloatClass Classify(float value) {
  if (std::isnan(value)) {
    return FloatClass::kNan;
  }
  if (std::isinf(value)) {
    return FloatClass::kInfinity;
  }
  if (value == 0.0f) {
    return FloatClass::kZero;
  }
  return std::fpclassify(value) == FP_SUBNORMAL ? FloatClass::kSubnormal : FloatClass::kNormal;
}

std::uint32_t OrderedFloatBits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

using Float32Kernel = void (*)(const float *, float *, std::size_t);

void CheckLogFloat32Differential(Float32Kernel kernel) {
  const float infinity = std::numeric_limits<float>::infinity();
  std::vector<float> input = {
      0.0f,
      -0.0f,
      -1.0f,
      infinity,
      -infinity,
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::denorm_min(),
      2.0f * std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::min(),
      std::nextafter(std::numeric_limits<float>::min(), 0.0f),
      std::nextafter(1.0f, 0.0f),
      1.0f,
      std::nextafter(1.0f, 2.0f),
      std::numeric_limits<float>::max(),
  };
  std::uint32_t state = 0x12345678u;
  for (std::size_t i = 0; i < 4093; ++i) {
    state = state * 1664525u + 1013904223u;
    std::uint32_t bits = state % 0x7f800000u;
    if (bits == 0) {
      bits = 1;
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    input.push_back(value);
  }

  std::vector<float> storage(input.size() + 1);
  std::copy(input.begin(), input.end(), storage.begin() + 1);
  std::vector<float> output(input.size() + 1);
  kernel(storage.data() + 1, output.data() + 1, input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    const float reference = std::log(input[i]);
    const float actual = output[i + 1];
    EXPECT_EQ(Classify(actual), Classify(reference)) << "at index " << i << " x=" << input[i];
    if (std::isfinite(reference)) {
      const std::uint32_t actual_bits = OrderedFloatBits(actual);
      const std::uint32_t reference_bits = OrderedFloatBits(reference);
      const std::uint32_t ulps = actual_bits > reference_bits ? actual_bits - reference_bits
                                                              : reference_bits - actual_bits;
      EXPECT_LE(ulps, 2u) << "at index " << i << " x=" << input[i] << " actual=" << actual
                          << " reference=" << reference;
    }
  }
}

TEST(ExpFloat32, TailsUnalignedAndClassification) {
  const std::vector<float> values = {-80.0f, -20.0f, -0.0f, 0.0f, 20.0f, 88.0f, 90.0f, 100.0f};
  std::vector<float> storage(values.size() + 2, 0.0f);
  std::copy(values.begin(), values.end(), storage.begin() + 1);
  std::vector<float> output(values.size() + 2, -1.0f);
  ml_cpu_compute::ExpFloat32(storage.data() + 1, output.data() + 1, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float reference = std::exp(values[i]);
    EXPECT_EQ(Classify(output[i + 1]), Classify(reference)) << "at index " << i;
    if (std::isfinite(reference)) {
      EXPECT_NEAR(output[i + 1], reference, std::fabs(reference) * 2e-5f + 1e-7f)
          << "at index " << i;
    }
  }
}

// PR02 numerical gate: full float32 vectors of subnormal-producing inputs
// must classify the same as std::exp across every SIMD width and lane.
TEST(ExpFloat32, VectorSubnormalRange) {
  const std::vector<float> values = {-90.0f, -95.0f, -100.0f, -103.0f};
  std::vector<float> output(values.size());
  ml_cpu_compute::ExpFloat32(values.data(), output.data(), values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(Classify(output[i]), Classify(std::exp(values[i])));
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(ExpFloat32, Avx2FmaMatchesStd) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  std::vector<float> values = {-std::numeric_limits<float>::infinity(),
                               -103.0f,
                               -100.0f,
                               -90.0f,
                               -1.0f,
                               -0.0f,
                               0.0f,
                               1.0f,
                               20.0f,
                               88.0f,
                               90.0f,
                               100.0f,
                               std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()};
  constexpr std::size_t samples = 4093;
  for (std::size_t i = 0; i < samples; ++i) {
    values.push_back(-104.0f + 193.0f * static_cast<float>(i) / static_cast<float>(samples - 1));
  }
  std::vector<float> input(2 * values.size() + 1);
  std::copy(values.begin(), values.end(), input.begin() + 1);
  std::copy(values.begin(), values.end(), input.begin() + values.size() + 1);
  std::vector<float> output(input.size(), -1.0f);
  ml_cpu_compute::ExpFloat32_AVX2_FMA(input.data() + 1, output.data() + 1, values.size());
  ml_cpu_compute::ExpFloat32_AVX2_FMA(input.data() + values.size() + 1,
                                      output.data() + values.size() + 1, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float reference = std::exp(values[i]);
    EXPECT_EQ(Classify(output[i + 1]), Classify(reference)) << "at index " << i;
    if (std::isfinite(reference)) {
      EXPECT_NEAR(output[i + 1], reference, std::fabs(reference) * 2e-5f + 1e-7f)
          << "at index " << i;
    }
    if (std::isnan(output[i + 1])) {
      EXPECT_TRUE(std::isnan(output[i + values.size() + 1]));
    } else {
      EXPECT_FLOAT_EQ(output[i + values.size() + 1], output[i + 1]);
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// LogFloat32
// ---------------------------------------------------------------------------

TEST(LogFloat32, EmptyInput) {
  float dummy = 1.0f;
  ml_cpu_compute::LogFloat32(&dummy, &dummy, 0);
  SUCCEED();
}

TEST(LogFloat32, MatchesStdOverRange) {
  for (std::size_t size : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1000, 1023, 1024, 1025}) {
    std::vector<float> in(size);
    std::vector<float> out(size, -1.0f);
    for (std::size_t i = 0; i < size; ++i) {
      in[i] = 1e-3f + 1000.0f * (static_cast<float>(i + 1) / static_cast<float>(size));
    }
    ml_cpu_compute::LogFloat32(in.data(), out.data(), size);
    for (std::size_t i = 0; i < size; ++i) {
      const float ref = std::log(in[i]);
      EXPECT_NEAR(out[i], ref, std::fabs(ref) * 1e-5f + 1e-6f)
          << "at index " << i << " size=" << size << " x=" << in[i];
    }
  }
}

TEST(LogFloat32, SpecialValues) {
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> in = {1.0f, 0.0f, -0.0f, -1.0f, inf, std::nanf("")};
  std::vector<float> out(in.size(), -1.0f);
  ml_cpu_compute::LogFloat32(in.data(), out.data(), in.size());
  EXPECT_FLOAT_EQ(out[0], 0.0f);
  EXPECT_EQ(out[1], -inf);
  EXPECT_EQ(out[2], -inf);
  EXPECT_TRUE(std::isnan(out[3]));
  EXPECT_EQ(out[4], inf);
  EXPECT_TRUE(std::isnan(out[5]));
}

TEST(LogFloat32, TailsUnalignedAndClassification) {
  const std::vector<float> values = {1.0e-30f, 1.0e-10f, 0.5f,
                                     1.0f,     2.0f,     std::numeric_limits<float>::infinity()};
  std::vector<float> storage(values.size() + 2, 1.0f);
  std::copy(values.begin(), values.end(), storage.begin() + 1);
  std::vector<float> output(values.size() + 2, 0.0f);
  ml_cpu_compute::LogFloat32(storage.data() + 1, output.data() + 1, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float reference = std::log(values[i]);
    EXPECT_EQ(Classify(output[i + 1]), Classify(reference)) << "at index " << i;
    if (std::isfinite(reference)) {
      EXPECT_NEAR(output[i + 1], reference, std::fabs(reference) * 2e-5f + 1e-6f)
          << "at index " << i;
    }
  }
}

// PR02 numerical gate: distinct positive subnormals must normalize to
// distinct, correctly rounded logarithms instead of collapsing to the value
// at the smallest normal float.
TEST(LogFloat32, PositiveSubnormalCorpus) {
  const std::vector<float> values = {std::numeric_limits<float>::denorm_min(),
                                     2.0f * std::numeric_limits<float>::denorm_min(),
                                     0x1.fffffep-127f};
  std::vector<float> output(values.size());
  ml_cpu_compute::LogFloat32(values.data(), output.data(), values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_NEAR(output[i], std::log(values[i]), 2e-5f * std::fabs(std::log(values[i])) + 1e-6f);
  }
}

TEST(LogFloat32, DifferentialCorpus) { CheckLogFloat32Differential(&ml_cpu_compute::LogFloat32); }

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(LogFloat32, Avx2FmaDifferentialCorpus) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2+FMA is unavailable";
  }
  CheckLogFloat32Differential(&ml_cpu_compute::LogFloat32_AVX2_FMA);
}
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
TEST(LogFloat32, Avx512DifferentialCorpus) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is unavailable";
  }
  CheckLogFloat32Differential(&ml_cpu_compute::LogFloat32_AVX512);
}
#endif

// ---------------------------------------------------------------------------
// ExpFloat64 / LogFloat64
// ---------------------------------------------------------------------------

TEST(ExpFloat64, EmptyInput) {
  double dummy = 1.0;
  ml_cpu_compute::ExpFloat64(&dummy, &dummy, 0);
  ml_cpu_compute::LogFloat64(&dummy, &dummy, 0);
  SUCCEED();
}

TEST(ExpFloat64, MatchesStdOverRange) {
  for (std::size_t size : {1, 2, 3, 4, 5, 7, 8, 9, 100, 255, 256, 257}) {
    std::vector<double> in(size);
    std::vector<double> out(size, -1.0);
    for (std::size_t i = 0; i < size; ++i) {
      in[i] = -30.0 + 60.0 * (static_cast<double>(i) / static_cast<double>(size));
    }
    ml_cpu_compute::ExpFloat64(in.data(), out.data(), size);
    for (std::size_t i = 0; i < size; ++i) {
      const double ref = std::exp(in[i]);
      EXPECT_NEAR(out[i], ref, std::fabs(ref) * 1e-12 + 1e-300)
          << "at index " << i << " size=" << size << " x=" << in[i];
    }
  }
}

TEST(ExpFloat64, SpecialValues) {
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> in = {0.0, -0.0, 1.0, -1.0, inf, -inf, std::nan(""), 1000.0, -1000.0};
  std::vector<double> out(in.size(), -1.0);
  ml_cpu_compute::ExpFloat64(in.data(), out.data(), in.size());
  EXPECT_DOUBLE_EQ(out[0], 1.0);
  EXPECT_DOUBLE_EQ(out[1], 1.0);
  EXPECT_NEAR(out[2], std::exp(1.0), 1e-12);
  EXPECT_NEAR(out[3], std::exp(-1.0), 1e-15);
  EXPECT_EQ(out[4], inf);
  EXPECT_DOUBLE_EQ(out[5], 0.0);
  EXPECT_TRUE(std::isnan(out[6]));
  EXPECT_EQ(out[7], inf);
  EXPECT_DOUBLE_EQ(out[8], 0.0);
}

TEST(LogFloat64, MatchesStdOverRange) {
  for (std::size_t size : {1, 2, 3, 4, 5, 7, 8, 9, 100, 255, 256, 257}) {
    std::vector<double> in(size);
    std::vector<double> out(size, -1.0);
    for (std::size_t i = 0; i < size; ++i) {
      in[i] = 1e-6 + 1e6 * (static_cast<double>(i + 1) / static_cast<double>(size));
    }
    ml_cpu_compute::LogFloat64(in.data(), out.data(), size);
    for (std::size_t i = 0; i < size; ++i) {
      const double ref = std::log(in[i]);
      EXPECT_NEAR(out[i], ref, std::fabs(ref) * 1e-12 + 1e-12)
          << "at index " << i << " size=" << size << " x=" << in[i];
    }
  }
}

TEST(LogFloat64, SpecialValues) {
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> in = {1.0, 0.0, -0.0, -1.0, inf, std::nan("")};
  std::vector<double> out(in.size(), -1.0);
  ml_cpu_compute::LogFloat64(in.data(), out.data(), in.size());
  EXPECT_DOUBLE_EQ(out[0], 0.0);
  EXPECT_EQ(out[1], -inf);
  EXPECT_EQ(out[2], -inf);
  EXPECT_TRUE(std::isnan(out[3]));
  EXPECT_EQ(out[4], inf);
  EXPECT_TRUE(std::isnan(out[5]));
}

// ---------------------------------------------------------------------------
// ExpFloat16 / LogFloat16
// ---------------------------------------------------------------------------

TEST(ExpFloat16, EmptyInput) {
  std::uint16_t dummy = 0;
  ml_cpu_compute::ExpFloat16(&dummy, &dummy, 0);
  ml_cpu_compute::LogFloat16(&dummy, &dummy, 0);
  SUCCEED();
}

TEST(ExpFloat16, MatchesReference) {
  std::vector<float> values = {-4.0f, -1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f};
  std::vector<std::uint16_t> in(values.size());
  std::vector<std::uint16_t> out(values.size(), 0);
  for (std::size_t i = 0; i < values.size(); ++i) {
    in[i] = FloatToHalf(values[i]);
  }
  ml_cpu_compute::ExpFloat16(in.data(), out.data(), in.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t ref = FloatToHalf(std::exp(HalfToFloat(in[i])));
    EXPECT_EQ(out[i], ref) << "at index " << i;
  }
}

TEST(ExpBFloat16, VectorTailsAndSpecialValuesMatchReference) {
  const float infinity = std::numeric_limits<float>::infinity();
  const std::vector<float> values = {-infinity,
                                     -4.0f,
                                     -1.5f,
                                     -0.5f,
                                     -0.0f,
                                     0.0f,
                                     0.5f,
                                     1.0f,
                                     2.0f,
                                     4.0f,
                                     6.0f,
                                     infinity,
                                     std::numeric_limits<float>::quiet_NaN()};
  auto tuning = ml_cpu_compute::kDefaultExpLogHalfExecutionTuning;
  tuning.parallel_threshold_bytes = 0;
  for (std::size_t count = 0; count <= 33; ++count) {
    for (const bool in_place : {false, true}) {
      std::vector<std::uint16_t> input(count + 2, 0xdead);
      std::vector<std::uint16_t> output(count + 2, 0xdead);
      std::vector<std::uint16_t> expected(count);
      for (std::size_t i = 0; i < count; ++i) {
        input[i + 1] = FloatToBFloat16(values[i % values.size()]);
        expected[i] = FloatToBFloat16(std::exp(BFloat16ToFloat(input[i + 1])));
      }
      std::uint16_t *result = in_place ? input.data() + 1 : output.data() + 1;
      ml_cpu_compute::ExpBFloat16WithTuning(input.data() + 1, result, count, tuning);
      for (std::size_t i = 0; i < count; ++i) {
        EXPECT_EQ(result[i], expected[i]) << count << "," << i << "," << in_place;
      }
      EXPECT_EQ(input.front(), 0xdead);
      EXPECT_EQ(input.back(), 0xdead);
      EXPECT_EQ(output.front(), 0xdead);
      EXPECT_EQ(output.back(), 0xdead);
    }
  }
}

TEST(LogFloat16, MatchesReference) {
  std::vector<float> values = {0.25f, 0.5f, 1.0f, 2.0f, 3.0f, 5.0f, 10.0f, 100.0f, 1000.0f};
  std::vector<std::uint16_t> in(values.size());
  std::vector<std::uint16_t> out(values.size(), 0);
  for (std::size_t i = 0; i < values.size(); ++i) {
    in[i] = FloatToHalf(values[i]);
  }

  ml_cpu_compute::LogFloat16(in.data(), out.data(), in.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t ref = FloatToHalf(std::log(HalfToFloat(in[i])));
    EXPECT_EQ(out[i], ref) << "at index " << i;
  }
}

TEST(LogFloat16, SpecialValues) {
  const std::vector<std::uint16_t> input = {FloatToHalf(-1.0f), FloatToHalf(-0.0f),
                                            FloatToHalf(0.0f), 0x7E01u};
  std::vector<std::uint16_t> output(input.size());
  ml_cpu_compute::LogFloat16(input.data(), output.data(), input.size());
  EXPECT_TRUE(std::isnan(HalfToFloat(output[0])));
  EXPECT_EQ(output[1], FloatToHalf(-std::numeric_limits<float>::infinity()));
  EXPECT_EQ(output[2], FloatToHalf(-std::numeric_limits<float>::infinity()));
  EXPECT_TRUE(std::isnan(HalfToFloat(output[3])));
}

TEST(LogFloat16, AllBitPatternsMatchReference) {
  std::vector<std::uint16_t> input(65536);
  std::vector<std::uint16_t> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<std::uint16_t>(i);
  }

  ml_cpu_compute::LogFloat16(input.data(), output.data(), input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    EXPECT_EQ(output[i], FloatToHalf(std::log(HalfToFloat(input[i])))) << "at bits " << i;
  }
}

TEST(LogBFloat16, AllBitPatternsMatchReference) {
  std::vector<std::uint16_t> input(65536);
  std::vector<std::uint16_t> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<std::uint16_t>(i);
  }
  auto tuning = ml_cpu_compute::kDefaultLogBFloat16ExecutionTuning;
  tuning.parallel_threshold_bytes = 0;
  ml_cpu_compute::LogBFloat16WithTuning(input.data(), output.data(), input.size(), tuning);
  for (std::size_t i = 0; i < input.size(); ++i) {
    const std::uint16_t bits = input[i];
    const std::uint16_t magnitude = bits & 0x7fffu;
    const std::uint16_t expected =
        (((bits & 0x8000u) != 0 && magnitude != 0) || magnitude > 0x7f80u)
            ? 0x7fc0u
            : FloatToBFloat16(std::log(BFloat16ToFloat(bits)));
    EXPECT_EQ(output[i], expected) << "at bits " << i;
  }
}

TEST(ExpLogParallel, LargeArrayMatchesStd) {
  // Large enough to cross the session dispatch threshold for the compute-bound
  // Exp/Log kernels; results must match std within the same tolerance used by
  // the smaller tests.
  const std::size_t size = 200000;
  std::vector<float> in(size);
  std::vector<float> out(size, -1.0f);
  for (std::size_t i = 0; i < size; ++i) {
    in[i] = -8.0f + 16.0f * (static_cast<float>(i) / static_cast<float>(size));
  }

  ml_cpu_compute::ExpFloat32(in.data(), out.data(), size);
  for (std::size_t i = 0; i < size; ++i) {
    const float ref = std::exp(in[i]);
    EXPECT_NEAR(out[i], ref, std::fabs(ref) * 1e-5f + 1e-7f) << "exp at index " << i;
  }

  std::vector<float> pos(size);
  for (std::size_t i = 0; i < size; ++i) {
    pos[i] = 1e-3f + 10.0f * (static_cast<float>(i) / static_cast<float>(size));
  }
  ml_cpu_compute::LogFloat32(pos.data(), out.data(), size);
  for (std::size_t i = 0; i < size; ++i) {
    const float ref = std::log(pos[i]);
    EXPECT_NEAR(out[i], ref, std::fabs(ref) * 1e-5f + 1e-6f) << "log at index " << i;
  }
}

TEST(ExpLogParallel, ByteBasedParticipantPolicy) {
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 8, &InlineExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  std::vector<float> input(1048576, 1.0f);
  std::vector<float> output(input.size());

  ml_cpu_compute::ExpFloat32(input.data(), output.data(), 262144);
  EXPECT_EQ(executor.dispatches, 0);
  ml_cpu_compute::ExpFloat32(input.data(), output.data(), 524287);
  EXPECT_EQ(executor.dispatches, 0);
  ml_cpu_compute::ExpFloat32(input.data(), output.data(), 524288);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.blocks, 8);

  executor = {};
  ml_cpu_compute::LogFloat32(input.data(), output.data(), 131071);
  EXPECT_EQ(executor.dispatches, 0);
  ml_cpu_compute::LogFloat32(input.data(), output.data(), 131072);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.blocks, 4);

  executor = {};
  const ml_cpu_compute::UnaryExecutionTuning tuned{1, 64 * 1024, 3};
  ml_cpu_compute::ExpFloat32WithTuning(input.data(), output.data(), input.size(), tuned);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.blocks, 3);
}

TEST(LogFloat32, ConcurrentDynamicTilesRespectParticipantLimitAndNesting) {
  constexpr std::size_t count = 4 * 16 * 1024 + 13;
  std::vector<float> input(count), output(count, -1.0f);
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = 0.001f + 10.0f * static_cast<float>(i) / static_cast<float>(count);
  }
  const ml_cpu_compute::UnaryExecutionTuning tuning{1, 16 * 1024 * sizeof(float), 4, false};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 8, &ThreadedExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);

  ml_cpu_compute::LogFloat32WithTuning(input.data(), output.data(), count, tuning);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.blocks, 4);
  EXPECT_EQ(executor.callbacks.load(std::memory_order_relaxed), 4);
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = std::log(input[i]);
    EXPECT_NEAR(output[i], expected, std::fabs(expected) * 1e-5f + 1e-6f) << i;
  }

  executor.dispatches = 0;
  executor.blocks = 0;
  executor.callbacks.store(0, std::memory_order_relaxed);
  std::fill(output.begin(), output.end(), -1.0f);
  {
    ml_cpu_compute::detail::ExecutionRegionScope nested;
    ml_cpu_compute::LogFloat32WithTuning(input.data(), output.data(), count, tuning);
  }
  EXPECT_EQ(executor.dispatches, 0);
  EXPECT_EQ(executor.callbacks.load(std::memory_order_relaxed), 0);
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = std::log(input[i]);
    EXPECT_NEAR(output[i], expected, std::fabs(expected) * 1e-5f + 1e-6f) << i;
  }
}

TEST(ExpFloat32, ConcurrentDynamicTilesRespectParticipantLimitAndNesting) {
  constexpr std::size_t count = 4 * 16 * 1024 + 13;
  std::vector<float> input(count), output(count, -1.0f);
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = -8.0f + 16.0f * static_cast<float>(i) / static_cast<float>(count);
  }
  const ml_cpu_compute::UnaryExecutionTuning tuning{1, 16 * 1024 * sizeof(float), 4, false};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 8, &ThreadedExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);

  ml_cpu_compute::ExpFloat32WithTuning(input.data(), output.data(), count, tuning);
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.blocks, 4);
  EXPECT_EQ(executor.callbacks.load(std::memory_order_relaxed), 4);
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = std::exp(input[i]);
    EXPECT_NEAR(output[i], expected, std::fabs(expected) * 1e-5f + 1e-7f) << i;
  }

  executor.dispatches = 0;
  executor.blocks = 0;
  executor.callbacks.store(0, std::memory_order_relaxed);
  std::fill(output.begin(), output.end(), -1.0f);
  {
    ml_cpu_compute::detail::ExecutionRegionScope nested;
    ml_cpu_compute::ExpFloat32WithTuning(input.data(), output.data(), count, tuning);
  }
  EXPECT_EQ(executor.dispatches, 0);
  EXPECT_EQ(executor.callbacks.load(std::memory_order_relaxed), 0);
  for (std::size_t i = 0; i < count; ++i) {
    const float expected = std::exp(input[i]);
    EXPECT_NEAR(output[i], expected, std::fabs(expected) * 1e-5f + 1e-7f) << i;
  }
}

} // namespace
