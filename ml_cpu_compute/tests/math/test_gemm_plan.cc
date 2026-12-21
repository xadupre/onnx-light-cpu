// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "heap_allocation_tracker.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/gemm/arm/gemm_arm.h"
#include "ml_cpu_compute/math/gemm/gemm_plan.h"
#include "ml_cpu_compute/math/half_conversion.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using ml_cpu_compute::GemmAlgorithm;
using ml_cpu_compute::GemmHalfPlan;
using ml_cpu_compute::GemmHalfPlanOptions;
using ml_cpu_compute::GemmPlan;
using ml_cpu_compute::GemmPlanOptions;
using ml_cpu_compute::GroupedGemm;
using ml_cpu_compute::GroupedGemmProblem;
using ml_cpu_compute::MatMulPlan;
using ml_cpu_compute::StridedBatchedGemm;
using test_heap::PeakAllocationBytes;

struct InlineExecutor {
  std::int64_t maximum_blocks = 0;
  std::int64_t multi_block_dispatches = 0;

  static void Run(void *context, std::int64_t num_blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<InlineExecutor *>(context);
    self.maximum_blocks = std::max(self.maximum_blocks, num_blocks);
    self.multi_block_dispatches += static_cast<std::int64_t>(num_blocks > 1);
    for (std::int64_t block = 0; block < num_blocks; ++block) {
      task(task_context, block);
    }
  }
};

// Encodes an integer-valued float as bfloat16, which is exact because the low 16
// mantissa bits are zero for these small operands.
std::uint16_t EncodeBFloat16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

float DecodeBFloat16(std::uint16_t bits) {
  const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

void ExpectValues(const std::vector<float> &actual, std::span<const float> expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t index = 0; index < actual.size(); ++index) {
    EXPECT_NEAR(actual[index], expected[index], 1e-5f) << "index=" << index;
  }
}

template <std::size_t Size>
void ExpectShape(std::span<const std::size_t> actual,
                 const std::array<std::size_t, Size> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t index = 0; index < Size; ++index) {
    EXPECT_EQ(actual[index], expected[index]) << "axis=" << index;
  }
}

TEST(GemmPlan, ExecutesExistingKernelAndExposesSelection) {
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 3, 0.5f, 2.0f, {}});
  const std::vector<float> a = {1, 2, 3, 4, 5, 6};
  const std::vector<float> b = {1, 2, 3, 4, 5, 6};
  const std::vector<float> c = {1, 1, 1, 1};
  std::vector<float> y(4);

  plan.Execute(a.data(), b.data(), c.data(), y.data());

  ExpectValues(y, std::array<float, 4>{13, 16, 26.5f, 34});
  EXPECT_EQ(plan.algorithm(), ml_cpu_compute::GemmAlgorithm::kDirect);
  EXPECT_GE(plan.blocking().mc, plan.blocking().mr);
  EXPECT_GE(plan.blocking().nc, plan.blocking().nr);
  EXPECT_GE(plan.blocking().kc, 64u);
  EXPECT_EQ(plan.blocking().mc % plan.blocking().mr, 0u);
  EXPECT_EQ(plan.blocking().nc % plan.blocking().nr, 0u);
  EXPECT_EQ(plan.blocking().kc % 16, 0u);
  EXPECT_GE(plan.useful_threads(), 1u);
}

TEST(GemmScratch, CheckedPackingSizesMatchAllocatorRequests) {
  EXPECT_EQ(ml_cpu_compute::detail::GemmPackedAElements(17, 129), 17U * 129);
  EXPECT_EQ(ml_cpu_compute::detail::GemmPackedBElements(3, 129, 65, 16), 3U * 129 * 80);
  EXPECT_EQ(ml_cpu_compute::detail::GemmPackedBElements(3, 129, 65), 3U * 129 * 65);
  EXPECT_EQ(
      ml_cpu_compute::detail::GemmPackedBElements(2, std::numeric_limits<std::size_t>::max(), 0),
      0U);
  EXPECT_THROW(ml_cpu_compute::detail::GemmPackedBElements(1, 1, 1, 0), std::invalid_argument);
  EXPECT_THROW(
      ml_cpu_compute::detail::GemmPackedAElements(std::numeric_limits<std::size_t>::max(), 2),
      std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::detail::GemmPackedBElements(
                   1, 1, std::numeric_limits<std::size_t>::max(), 16),
               std::invalid_argument);
}

TEST(GemmScratch, PackingColumnOverridesAreSharedWithExecution) {
  const ml_cpu_compute::GemmBlocking f64{64, 128, 4096, 6, 16};
  EXPECT_EQ(
      ml_cpu_compute::detail::GemmPackedColumnBlock(f64, sizeof(double), 512, 513, 4096, true),
      32U);
  const ml_cpu_compute::GemmBlocking f32{64, 128, 256, 12, 32};
  EXPECT_EQ(ml_cpu_compute::detail::GemmPackedColumnBlock(f32, sizeof(float), 128, 513, 256, true),
            16U);
  EXPECT_EQ(ml_cpu_compute::detail::GemmPackedBElements(1, 257, 33, 32), 257U * 64);
  EXPECT_EQ(ml_cpu_compute::detail::GemmPackedColumnBlock(f32, sizeof(float), 128, 256, 256, true),
            ml_cpu_compute::detail::SelectGemmColumnBlock(f32, sizeof(float)));
  const ml_cpu_compute::GemmBlocking narrow_nc{128, 1, 256, 12, 32};
  EXPECT_EQ(
      ml_cpu_compute::detail::GemmPackedColumnBlock(narrow_nc, sizeof(float), 128, 4096, 256, true),
      16U);
  EXPECT_EQ(ml_cpu_compute::detail::GemmProductScratchBytes(
                GemmAlgorithm::kGeneral, true, false, 128, 4096, 256, narrow_nc, sizeof(float), 1),
            147456U);
}

TEST(GemmScratch, BoundsProductAllocationsAcrossAlgorithmsAndExecutorSizes) {
  for (const auto shape : {std::array<std::size_t, 3>{8, 4097, 32},
                           {1, 1024, 1024},
                           {128, 1, 1024},
                           {32, 32, 16384},
                           {128, 513, 257},
                           {512, 512, 512}}) {
    const auto [m, n, k] = shape;
    SCOPED_TRACE(m);
    SCOPED_TRACE(n);
    SCOPED_TRACE(k);
    // Construct with no executor; the estimate must not silently become serial.
    const GemmPlan<float> f32({false, false, m, n, k});
    const GemmPlan<double> f64({false, false, m, n, k});
    const GemmHalfPlan half({false, false, false, m, n, k});
    const GemmHalfPlan bf16({true, false, false, m, n, k});
    const std::vector<float> a(m * k, 0.25f), b(k * n, 0.5f);
    const std::vector<double> ad(m * k, 0.25), bd(k * n, 0.5);
    const std::vector<std::uint16_t> ah(m * k, 0x3400), bh(k * n, 0x3800);
    const std::vector<std::uint16_t> ab(m * k, 0x3e80), bb(k * n, 0x3f00);
    std::vector<float> y(m * n);
    std::vector<double> yd(m * n);
    std::vector<std::uint16_t> yh(m * n);
    ml_cpu_compute::GemmEpilogue<float> epilogue;
    epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
    epilogue.converted_output = yh.data();
    for (const std::size_t threads : {1U, 4U, 48U}) {
      SCOPED_TRACE(threads);
      InlineExecutor executor;
      ml_cpu_compute::ExecutionExecutorView view{&executor, static_cast<std::int64_t>(threads),
                                                 &InlineExecutor::Run};
      ml_cpu_compute::ExecutionExecutorScope scope(&view);
      EXPECT_LE(PeakAllocationBytes([&] { f32.Execute(a.data(), b.data(), nullptr, y.data()); }),
                f32.ScratchBytes(threads));
      EXPECT_LE(PeakAllocationBytes([&] { f64.Execute(ad.data(), bd.data(), nullptr, yd.data()); }),
                f64.ScratchBytes(threads));
      EXPECT_LE(
          PeakAllocationBytes([&] { half.Execute(ah.data(), bh.data(), epilogue, y.data()); }),
          half.ScratchBytes(threads));
      epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kBFloat16;
      EXPECT_LE(
          PeakAllocationBytes([&] { bf16.Execute(ab.data(), bb.data(), epilogue, y.data()); }),
          bf16.ScratchBytes(threads));
      EXPECT_GE(half.ScratchBytes(), half.ScratchBytes(threads));
      EXPECT_GE(f32.ScratchBytes(), f32.ScratchBytes(threads));
    }
  }
}

TEST(GemmScratch, SplitKAndConcurrentBroadcastBatchesHaveDistinctOwnership) {
  const GemmHalfPlan split({false, false, false, 32, 32, 16384});
  ASSERT_EQ(split.algorithm(), GemmAlgorithm::kSplitK);
  const std::size_t parts =
      std::min<std::size_t>(4, (split.k() + split.blocking().kc - 1) / split.blocking().kc);
  ASSERT_GT(parts, 1U);
  EXPECT_GE(split.ScratchBytes(4), parts * 32 * 32 * sizeof(float));
  EXPECT_GE(split.ScratchBytes(4), split.ScratchBytes(1));
  const std::array<std::size_t, 4> a{2, 1, 128, 257}, b{1, 3, 257, 513};
  const MatMulPlan<float> batched(a, b);
  const GemmHalfPlan product({false, false, false, 128, 513, 257});
  const std::size_t workspace = 6 * 128 * 513 * sizeof(float);
  EXPECT_EQ(batched.HalfScratchBytes(false, 4),
            workspace +
                std::max(product.ScratchBytes(4), 4 * ml_cpu_compute::detail::GemmBatchScratchBytes(
                                                          product.ScratchBytes(1))));
  EXPECT_EQ(batched.HalfScratchBytes(false, 1), workspace + product.ScratchBytes(1));
  const MatMulPlan<float> custom_blocking(128, 4096, 512, false, true);
  GemmHalfPlanOptions custom_options{true, false, true, 128, 4096, 512};
  custom_options.blocking = {128, 4096, 512};
  custom_options.maximum_participants = 1;
  const GemmHalfPlan custom_half(custom_options);
  EXPECT_EQ(custom_blocking.HalfScratchBytes(custom_half, 1),
            128U * 4096 * sizeof(float) + custom_half.ScratchBytes(1));
  EXPECT_GT(custom_blocking.HalfScratchBytes(custom_half, 1),
            custom_blocking.HalfScratchBytes(true, 1));
  const MatMulPlan<float> zero(std::array<std::size_t, 2>{8, 0}, std::array<std::size_t, 2>{0, 9});
  EXPECT_EQ(zero.ScratchBytes(), 0U);
  EXPECT_EQ(zero.HalfScratchBytes(false), 8 * 9 * sizeof(float));
}

TEST(GemmPlan, SelectsShapeSpecificAlgorithms) {
  const ml_cpu_compute::GemmPlan<float> general(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 128, 128, 128});
  const ml_cpu_compute::GemmPlan<float> skinny_m(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1, 1024, 1024});
  const ml_cpu_compute::GemmPlan<float> skinny_n(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 128, 1, 1024});
  const ml_cpu_compute::GemmPlan<float> split_k(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 4096});
  const ml_cpu_compute::GemmPlan<float> large_k(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 32, 32, 16384});
  const ml_cpu_compute::GemmPlan<float> shorter_k(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 32, 32, 4096});

  EXPECT_EQ(general.algorithm(), ml_cpu_compute::GemmAlgorithm::kGeneral);
  EXPECT_EQ(skinny_m.algorithm(), ml_cpu_compute::GemmAlgorithm::kSkinnyM);
  EXPECT_EQ(skinny_n.algorithm(), ml_cpu_compute::GemmAlgorithm::kSkinnyN);
  EXPECT_EQ(split_k.algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
  EXPECT_EQ(large_k.algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
  EXPECT_EQ(shorter_k.algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
}

TEST(GemmPlan, LargeKSplitUsesReductionParallelism) {
  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 8;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 32, 32, 16384});

  EXPECT_EQ(plan.algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
  EXPECT_EQ(plan.useful_threads(), 16u);

  const ml_cpu_compute::GemmPlan<double> double_plan(
      ml_cpu_compute::GemmPlanOptions<double>{false, false, 32, 32, 4096});
  EXPECT_EQ(double_plan.algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
  const std::size_t expected_double_reduction_tasks =
      (4096u + double_plan.blocking().kc - 1) / double_plan.blocking().kc;
  EXPECT_EQ(double_plan.useful_threads(), expected_double_reduction_tasks);
}

TEST(GemmPlan, WideProjectionUsesSingleKBlock) {
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 128, 3072, 768});

  EXPECT_EQ(plan.algorithm(), ml_cpu_compute::GemmAlgorithm::kGeneral);
  EXPECT_EQ(plan.blocking().kc, 768u);
  EXPECT_GT(plan.useful_threads(), 32u);
  EXPECT_LE(plan.useful_threads(), 51u);
}

class PreparedWideProjectionTest
    : public ::testing::TestWithParam<std::pair<std::size_t, std::int64_t>> {};

TEST_P(PreparedWideProjectionTest, MatchesDynamicWithBiasAndEpilogue) {
  constexpr std::size_t m = 128, k = 512;
  const auto [n, threads] = GetParam();
  std::vector<float> a(m * k), b(k * n), bias(m * n);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 16.0f;
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 32.0f;
  }
  for (std::size_t i = 0; i < bias.size(); ++i) {
    bias[i] = static_cast<float>(i % 7) / 8.0f;
  }
  ml_cpu_compute::GemmPlanOptions<float> options;
  options.m = m;
  options.n = n;
  options.k = k;
  options.alpha = 0.75f;
  options.beta = 0.5f;
  const ml_cpu_compute::GemmPlan<float> dynamic(options);
  options.constant_b = b;
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, threads, &InlineExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  const ml_cpu_compute::GemmPlan<float> prepared(options);
  EXPECT_EQ(prepared.algorithm(), ml_cpu_compute::GemmAlgorithm::kGeneral);
  EXPECT_EQ(prepared.has_prepared_b(),
            ml_cpu_compute::EffectiveGemmSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2);
  EXPECT_FALSE(dynamic.has_prepared_b());
  std::vector<float> expected(m * n), actual(m * n);
  dynamic.Execute(a.data(), b.data(), bias.data(), expected.data());
  prepared.Execute(a.data(), nullptr, bias.data(), actual.data());
  if (threads > 1) {
    EXPECT_GT(executor.maximum_blocks, 1);
  } else {
    EXPECT_LE(executor.maximum_blocks, 1);
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ASSERT_NEAR(actual[i], expected[i], 1e-4f) << i;
  }

  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kMatrix;
  epilogue.beta = 0.5f;
  dynamic.Execute(a.data(), b.data(), epilogue, expected.data());
  prepared.Execute(a.data(), epilogue, actual.data());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ASSERT_NEAR(actual[i], expected[i], 1e-4f) << i;
  }
}

INSTANTIATE_TEST_SUITE_P(GemmPlan, PreparedWideProjectionTest,
                         ::testing::Values(std::make_pair(std::size_t{32000}, std::int64_t{1}),
                                           std::make_pair(std::size_t{32000}, std::int64_t{4}),
                                           std::make_pair(std::size_t{32016}, std::int64_t{1}),
                                           std::make_pair(std::size_t{32016}, std::int64_t{4})));

TEST(GemmHalfPlan, Bfloat16ProjectionUsesBoundedConversion) {
  constexpr std::size_t m = 128, n = 512, k = 512;
  std::vector<float> a_float(m * k), b_float(k * n), expected(m * n), workspace(m * n);
  std::vector<std::uint16_t> a(m * k), b(k * n), converted(m * n);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a_float[i] = static_cast<float>(static_cast<int>(i % 9) - 4) / 8.0f;
    a[i] = EncodeBFloat16(a_float[i]);
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b_float[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 8.0f;
    b[i] = EncodeBFloat16(b_float[i]);
  }
  const ml_cpu_compute::GemmPlan<float> reference(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, m, n, k});
  reference.Execute(a_float.data(), b_float.data(), nullptr, expected.data());
  ml_cpu_compute::GemmHalfPlanOptions options;
  options.is_bfloat16 = true;
  options.m = m;
  options.n = n;
  options.k = k;
  const ml_cpu_compute::GemmHalfPlan plan(options);
  EXPECT_EQ(plan.algorithm(), ml_cpu_compute::GemmAlgorithm::kGeneral);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kBFloat16;
  epilogue.converted_output = converted.data();
  plan.Execute(a.data(), b.data(), epilogue, workspace.data());
  for (std::size_t i = 0; i < converted.size(); ++i) {
    ASSERT_NEAR(DecodeBFloat16(converted[i]), expected[i], 0.05f) << i;
  }
}

TEST(GemmHalfPlan, Float16NarrowAttentionProductUsesPackedTiles) {
  constexpr std::size_t m = 65, n = 8, k = 1025;
  EXPECT_EQ(ml_cpu_compute::detail::SelectGemmAlgorithm(false, false, m, n, k, 16, 12),
            GemmAlgorithm::kSkinnyN);
  EXPECT_EQ(ml_cpu_compute::detail::SelectHalfGemmAlgorithm(false, false, false, m, n, k, 16, 12),
            GemmAlgorithm::kGeneral);
  EXPECT_EQ(ml_cpu_compute::detail::SelectHalfGemmAlgorithm(false, false, false, m, 1, k, 16, 12),
            GemmAlgorithm::kSkinnyN);

  std::vector<std::uint16_t> a(m * k), b(k * n), converted(m * n);
  std::vector<float> workspace(m * n);
  const auto left = [](std::size_t i) { return static_cast<int>(i % 7) - 3; };
  const auto right = [](std::size_t i) { return static_cast<int>(i % 11) - 5; };
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(left(i)));
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(right(i)));
  }
  const GemmHalfPlan plan(GemmHalfPlanOptions{false, false, false, m, n, k, 1.0f});
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = converted.data();
  plan.Execute(a.data(), b.data(), epilogue, workspace.data());
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      int expected = 0;
      for (std::size_t depth = 0; depth < k; ++depth) {
        expected += left(row * k + depth) * right(depth * n + col);
      }
      ASSERT_EQ(converted[row * n + col],
                ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(expected)));
    }
  }
}

TEST(GemmPlan, BenchmarkShapesPreserveScalesTransposesAndRepeatedExecution) {
  struct Shape {
    std::size_t m, n, k;
    bool trans_a = false, trans_b = false;
  };
  const Shape shapes[] = {{32, 32, 1024},
                          {32, 32, 16384},
                          {32, 32, 8192},
                          {128, 128, 128, true},
                          {128, 128, 128, false, true},
                          {128, 3072, 768}};
  for (const auto &shape : shapes) {
    const auto [m, n, k, trans_a, trans_b] = shape;
    SCOPED_TRACE(::testing::Message()
                 << m << "x" << n << "x" << k << " trans_a=" << trans_a << " trans_b=" << trans_b);
    std::vector<float> a(m * k), b(k * n), c(m * n), y(m * n);
    float dot = 0.0f;
    for (std::size_t depth = 0; depth < k; ++depth) {
      const float av = static_cast<float>(static_cast<int>(depth % 5) - 2) * 0.125f;
      const float bv = static_cast<float>(static_cast<int>(depth % 3) - 1) * 0.25f;
      dot += av * bv;
      for (std::size_t row = 0; row < m; ++row) {
        a[trans_a ? depth * m + row : row * k + depth] =
            static_cast<float>(static_cast<int>(row % 7) - 3) * av;
      }
      for (std::size_t col = 0; col < n; ++col) {
        b[trans_b ? col * k + depth : depth * n + col] =
            static_cast<float>(static_cast<int>(col % 11) - 5) * bv;
      }
    }
    for (std::size_t i = 0; i < c.size(); ++i) {
      c[i] = static_cast<float>(i % 13) * 0.125f;
    }
    for (std::int64_t threads : {1, 4}) {
      InlineExecutor executor;
      ml_cpu_compute::ExecutionExecutorView view{&executor, threads, &InlineExecutor::Run};
      ml_cpu_compute::ExecutionExecutorScope scope(&view);
      const ml_cpu_compute::GemmPlan<float> plan(
          ml_cpu_compute::GemmPlanOptions<float>{trans_a, trans_b, m, n, k, 0.75f, -0.5f});
      for (int repetition = 0; repetition < 2; ++repetition) {
        std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());
        plan.Execute(a.data(), b.data(), c.data(), y.data());
        for (std::size_t row = 0; row < m; ++row) {
          for (std::size_t col = 0; col < n; ++col) {
            const float product = static_cast<float>(static_cast<int>(row % 7) - 3) *
                                  static_cast<float>(static_cast<int>(col % 11) - 5) * dot;
            EXPECT_FLOAT_EQ(y[row * n + col], 0.75f * product - 0.5f * c[row * n + col]);
          }
        }
      }
    }
  }
}

TEST(MatMulPlan, LargeDepthOverwritesOutputAcrossRepeatedExecution) {
  constexpr std::size_t M = 32, N = 32, K = 8192;
  const std::array<std::size_t, 2> a_shape{M, K}, b_shape{K, N};
  const ml_cpu_compute::MatMulPlan<float> plan(a_shape, b_shape);
  std::vector<float> a(M * K, 0.5f), b(K * N, 0.25f);
  std::vector<float> y(M * N, std::numeric_limits<float>::quiet_NaN());
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &InlineExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  plan.Execute(a.data(), b.data(), y.data());
  EXPECT_GT(executor.maximum_blocks, 1);
  for (float value : y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K) * 0.125f);
  }
  std::fill(a.begin(), a.end(), -0.5f);
  plan.Execute(a.data(), b.data(), y.data());
  for (float value : y) {
    EXPECT_FLOAT_EQ(value, -static_cast<float>(K) * 0.125f);
  }
}

TEST(GemmHalfPlan, Float16SplitReportsSkinnyMParallelism) {
  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 8;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  const ml_cpu_compute::GemmHalfPlan plan(
      ml_cpu_compute::GemmHalfPlanOptions{false, false, false, 2, 2, 16384});

  EXPECT_EQ(plan.algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
  if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2 &&
      ml_cpu_compute::CpuSupportsFma() && ml_cpu_compute::CpuSupportsF16C()) {
    EXPECT_EQ(plan.useful_threads(), 1u);
  }
}

TEST(GemmPlan, AppliesConfiguredBlockingAndParticipantLimit) {
  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 8;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);
  ml_cpu_compute::GemmPlanOptions<float> options{false, false, 2048, 2048, 512};
  options.blocking = {64, 64, 512, 0, 0};
  options.maximum_participants = 2;

  const ml_cpu_compute::GemmPlan<float> plan(options);

  EXPECT_EQ(plan.blocking().mc, 64u);
  EXPECT_EQ(plan.blocking().nc, 64u);
  EXPECT_EQ(plan.blocking().kc, 512u);
  EXPECT_EQ(plan.useful_threads(), 2u);
}

TEST(GemmPlan, FloatSquaresUseBoundedParallelWork) {
  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 32;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  const ml_cpu_compute::GemmPlan<float> float_plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 256, 256, 256});
  const ml_cpu_compute::GemmPlan<double> double_plan(
      ml_cpu_compute::GemmPlanOptions<double>{false, false, 256, 256, 256});

  EXPECT_GT(float_plan.useful_threads(), 1u);
  EXPECT_LE(float_plan.useful_threads(), 32u);
  EXPECT_GT(double_plan.useful_threads(), 1u);
  EXPECT_LE(double_plan.useful_threads(), 32u);
}

TEST(GemmPlan, MediumFloatSquareSplitsRowsAcrossParticipants) {
  const std::size_t avx2_rows =
      ml_cpu_compute::detail::SelectGemmRegisterRows(ml_cpu_compute::SimdLevel::kAVX2, true);
  const bool supported_profile =
      ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX512 ||
      (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2 &&
       ml_cpu_compute::CpuSupportsFma() &&
       (avx2_rows == 6 ||
        (avx2_rows == 5 && ml_cpu_compute::detail::DetectGemmMicroarchitecture() ==
                               ml_cpu_compute::GemmMicroarchitecture::kIntelCore)));
  if (!supported_profile) {
    GTEST_SKIP() << "medium-square row splitting requires a tuned AVX2 or AVX-512 profile";
  }
  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 4;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 256, 256, 256});
  const std::size_t row_tasks = (plan.m() + plan.blocking().mc - 1) / plan.blocking().mc;

  EXPECT_EQ(row_tasks, 4u);
  EXPECT_GE(plan.useful_threads(), row_tasks);
  if (ml_cpu_compute::EffectiveGemmSimdLevel() == ml_cpu_compute::SimdLevel::kAVX2 &&
      avx2_rows == 5) {
    EXPECT_EQ(plan.blocking().mr, 6u);
    const ml_cpu_compute::GemmPlan<float> large(
        ml_cpu_compute::GemmPlanOptions<float>{false, false, 1024, 1024, 1024});
    EXPECT_EQ(large.blocking().mr, 5u);
  }
}

TEST(GemmPlan, SingleThreadMediumFloatUsesWideRegisterTile) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "wide register tiling is specific to AVX-512";
  }
  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 1;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 512, 512, 512});

  EXPECT_EQ(plan.blocking().mr, 24u);
}

TEST(GemmPlan, BlockingUsesIsaSpecificRegisterRows) {
  const auto avx2 = ml_cpu_compute::detail::SelectGemmBlocking(sizeof(float), 8, 4);
  const auto avx512 = ml_cpu_compute::detail::SelectGemmBlocking(sizeof(float), 16, 12);
  const auto sve384 = ml_cpu_compute::detail::SelectGemmBlocking(sizeof(float), 12, 4);

  EXPECT_EQ(avx2.mr, 4u);
  EXPECT_EQ(avx512.mr, 12u);
  EXPECT_EQ(avx2.mc % avx2.mr, 0u);
  EXPECT_EQ(avx512.mc % avx512.mr, 0u);
  EXPECT_EQ(sve384.nc % sve384.nr, 0u);
  EXPECT_EQ(ml_cpu_compute::detail::SelectGemmAlgorithm(false, false, 5, 257, 64, 16, 4),
            ml_cpu_compute::GemmAlgorithm::kGeneral);
  EXPECT_EQ(ml_cpu_compute::detail::SelectGemmAlgorithm(false, false, 5, 257, 64, 16, 6),
            ml_cpu_compute::GemmAlgorithm::kSkinnyM);
}

TEST(GemmPlan, EffectiveIsaMatchesCompiledKernels) {
#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__i386__) && !defined(_M_IX86)
  GTEST_SKIP() << "GEMM effective ISA selection is x86-specific.";
#else
  using ml_cpu_compute::EffectiveGemmSimdLevel;
  using ml_cpu_compute::SimdLevel;

  const ml_cpu_compute::SimdLevel effective_level = ml_cpu_compute::EffectiveGemmSimdLevel();
  EXPECT_LE(static_cast<int>(effective_level), static_cast<int>(ml_cpu_compute::DetectSimdLevel()));

  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 5, 9, 64});
  const std::size_t expected_lanes = effective_level == ml_cpu_compute::SimdLevel::kAVX512 ? 16
                                     : effective_level >= ml_cpu_compute::SimdLevel::kAVX  ? 8
                                     : effective_level == ml_cpu_compute::SimdLevel::kSSE2 ? 4
                                                                                           : 1;
  EXPECT_EQ(plan.blocking().nr, 2 * expected_lanes);

  if constexpr (ML_CPU_COMPUTE_MAX_SIMD_LEVEL <=
                static_cast<int>(ml_cpu_compute::SimdLevel::kAVX2)) {
    EXPECT_LE(static_cast<int>(effective_level),
              static_cast<int>(ml_cpu_compute::SimdLevel::kAVX2));
    EXPECT_NE(plan.blocking().nr, 32u);
  }
#endif
}

TEST(GemmPlan, SelectsRuntimeVectorLengthAwareArmProfile) {
  using ml_cpu_compute::ArmGemmImplementation;
  using ml_cpu_compute::ArmSimdLevel;
  using ml_cpu_compute::SelectArmGemmProfile;

  const auto scalar =
      ml_cpu_compute::SelectArmGemmProfile(ml_cpu_compute::ArmSimdLevel::kNone, 0, true);
  const auto neon =
      ml_cpu_compute::SelectArmGemmProfile(ml_cpu_compute::ArmSimdLevel::kNeon, 0, true);
  const auto sve128 =
      ml_cpu_compute::SelectArmGemmProfile(ml_cpu_compute::ArmSimdLevel::kSve, 16, true);
  const auto sve256 =
      ml_cpu_compute::SelectArmGemmProfile(ml_cpu_compute::ArmSimdLevel::kSve, 32, true);
  const auto sve2 =
      ml_cpu_compute::SelectArmGemmProfile(ml_cpu_compute::ArmSimdLevel::kSve2, 64, true);
  const auto no_sve_kernel =
      ml_cpu_compute::SelectArmGemmProfile(ml_cpu_compute::ArmSimdLevel::kSve2, 64, false);

  EXPECT_EQ(scalar.kind, ml_cpu_compute::ArmGemmImplementation::kScalar);
  EXPECT_EQ(neon.kind, ml_cpu_compute::ArmGemmImplementation::kNeon);
  EXPECT_EQ(neon.vector_bytes, 16u);
  EXPECT_EQ(neon.register_rows, ml_cpu_compute::kGemmNeonMR);
  EXPECT_EQ(sve128.kind, ml_cpu_compute::ArmGemmImplementation::kNeon);
  EXPECT_EQ(sve256.kind, ml_cpu_compute::ArmGemmImplementation::kSve);
  EXPECT_EQ(sve256.vector_bytes, 32u);
  EXPECT_EQ(sve256.register_rows, ml_cpu_compute::kGemmSveMR);
  EXPECT_EQ(sve2.kind, ml_cpu_compute::ArmGemmImplementation::kSve);
  EXPECT_EQ(no_sve_kernel.kind, ml_cpu_compute::ArmGemmImplementation::kNeon);
}

TEST(GemmPlan, SelectsMicroarchitectureRegisterRows) {
  using ml_cpu_compute::GemmMicroarchitecture;
  using ml_cpu_compute::SimdLevel;
  using ml_cpu_compute::detail::SelectGemmRegisterRowsForMicroarchitecture;

  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX2, true,
                                                 ml_cpu_compute::GemmMicroarchitecture::kGeneric),
      4u);
  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX2, true,
                                                 ml_cpu_compute::GemmMicroarchitecture::kIntelCore),
      5u);
  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX2, true,
                                                 ml_cpu_compute::GemmMicroarchitecture::kAmdZen),
      6u);
  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX512, true,
                                                 ml_cpu_compute::GemmMicroarchitecture::kIntelCore),
      12u);
  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX512, true,
                                                 ml_cpu_compute::GemmMicroarchitecture::kAmdZen),
      12u);
  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX2, false,
                                                 ml_cpu_compute::GemmMicroarchitecture::kIntelCore),
      4u);
  EXPECT_EQ(
      SelectGemmRegisterRowsForMicroarchitecture(ml_cpu_compute::SimdLevel::kAVX2, false,
                                                 ml_cpu_compute::GemmMicroarchitecture::kAmdZen),
      4u);
}

TEST(GemmPlan, ColumnBlockSlicesPackedPanels) {
  using ml_cpu_compute::detail::SelectGemmColumnBlock;
  const ml_cpu_compute::GemmBlocking avx2_f32{240, 1024, 272, 6, 16};
  const ml_cpu_compute::GemmBlocking avx2_f64{240, 1024, 208, 6, 8};
  const ml_cpu_compute::GemmBlocking narrow{240, 8, 272, 6, 16};

  const std::size_t f32_block = SelectGemmColumnBlock(avx2_f32, sizeof(float));
  const std::size_t f64_block = SelectGemmColumnBlock(avx2_f64, sizeof(double));

  EXPECT_EQ(f32_block % avx2_f32.nr, 0u);
  EXPECT_EQ(f64_block % avx2_f64.nr, 0u);
  EXPECT_GE(f32_block, avx2_f32.nr);
  EXPECT_GE(f64_block, avx2_f64.nr);
  EXPECT_LE(f32_block, avx2_f32.nc);
  EXPECT_LE(f64_block, avx2_f64.nc);
  // A float64 element is twice as wide, so the same byte budget covers half as
  // many columns.
  EXPECT_LE(f64_block, f32_block);
  // A column panel narrower than the micro-panel is never split further.
  EXPECT_EQ(SelectGemmColumnBlock(narrow, sizeof(float)), narrow.nc);
}

TEST(GemmPlan, BlockingExposesTaskGridForPrioritySizes) {
  const ml_cpu_compute::GemmBlocking initial{256, 1024, 448, 4, 16};
  for (const std::size_t size : {256u, 512u, 1024u}) {
    const auto blocking =
        ml_cpu_compute::detail::ConstrainGemmBlockingForTasks(initial, size, size, 2048, 6);
    const std::size_t row_tasks = (size + blocking.mc - 1) / blocking.mc;
    const std::size_t column_block =
        ml_cpu_compute::detail::SelectGemmColumnBlock(blocking, sizeof(float));
    const std::size_t column_tasks = (size + column_block - 1) / column_block;

    EXPECT_GE(row_tasks * column_tasks, 6u) << "size=" << size;
    EXPECT_EQ(blocking.mc % blocking.mr, 0u);
    EXPECT_EQ(blocking.nc % blocking.nr, 0u);
    EXPECT_LE(blocking.mc, initial.mc);
    EXPECT_LE(blocking.nc, initial.nc);
  }
}

TEST(GemmPlan, BlockingDoesNotFragmentPanelsForIdleParticipants) {
  const ml_cpu_compute::GemmBlocking initial{256, 1024, 448, 4, 16};
  const auto blocking =
      ml_cpu_compute::detail::ConstrainGemmBlockingForTasks(initial, 128, 3072, 768, 96);
  const std::size_t row_tasks = (128 + blocking.mc - 1) / blocking.mc;
  const std::size_t column_block =
      ml_cpu_compute::detail::SelectGemmColumnBlock(blocking, sizeof(float));
  const std::size_t column_tasks = (3072 + column_block - 1) / column_block;

  EXPECT_GE(row_tasks * column_tasks, 36u);
  EXPECT_EQ(blocking.mc, initial.mc);
  EXPECT_EQ(blocking.nc, initial.nc);
}

TEST(GemmPlan, SelectsWorkLimitedParticipantCounts) {
  using ml_cpu_compute::detail::SelectGemmParticipantCount;

  EXPECT_EQ(SelectGemmParticipantCount(1, 1024, 1024, 96), 1u);
  EXPECT_EQ(SelectGemmParticipantCount(512, 512, 512, 96), 16u);
  EXPECT_EQ(SelectGemmParticipantCount(128, 3072, 768, 96), 36u);
  EXPECT_EQ(SelectGemmParticipantCount(2, 2, 8'388'608, 96), 4u);
  EXPECT_EQ(SelectGemmParticipantCount(1024, 1024, 0, 96), 32u);

  ml_cpu_compute::ExecutionExecutorView executor;
  executor.effective_threads = 96;
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  const ml_cpu_compute::GemmPlan<float> skinny_m(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1, 1024, 1024});
  const ml_cpu_compute::GemmPlan<float> skinny_n(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1024, 1, 1024});
  const ml_cpu_compute::GemmPlan<float> square_512(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 512, 512, 512});
  const ml_cpu_compute::GemmPlan<float> square_1024(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1024, 1024, 1024});
  const ml_cpu_compute::GemmPlan<float> transformer(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 128, 3072, 768});

  // The skinny-M task count follows the packed column block, whose width tracks
  // the vector length, so scalable SVE widths schedule a different number of
  // tasks. What matters is that participation stays inside the 16 participants
  // the 1 x 1024 x 1024 work budget allows.
  EXPECT_GT(skinny_m.useful_threads(), 1u);
  EXPECT_LE(skinny_m.useful_threads(), 16u);
  EXPECT_EQ(skinny_n.useful_threads(), 16u);
  // General task grids also depend on ISA-specific blocking, so constrain them
  // by their work budgets rather than pinning one architecture's task count.
  EXPECT_GT(square_512.useful_threads(), 1u);
  EXPECT_LE(square_512.useful_threads(), 128u);
  EXPECT_GE(square_1024.useful_threads(), square_512.useful_threads());
  EXPECT_LE(square_1024.useful_threads(), 512u);
  EXPECT_GT(transformer.useful_threads(), 32u);
  EXPECT_LE(transformer.useful_threads(), 51u);
}

TEST(GemmPlan, UsesExecutionTimeThreadsWhenConstructedWithoutExecutor) {
  constexpr std::size_t size = 512;
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, size, size, size});
  EXPECT_GT(plan.useful_threads(), 1u);
  EXPECT_LE(plan.useful_threads(), 128u);
  std::vector<float> a(size * size, 1.0f);
  std::vector<float> b(size * size, 1.0f);
  std::vector<float> y(size * size);
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 8, &InlineExecutor::Run};

  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    plan.Execute(a.data(), b.data(), nullptr, y.data());
  }

  EXPECT_GT(executor.maximum_blocks, 1);
  EXPECT_LE(executor.maximum_blocks, 8);
}

TEST(GemmPlan, SmallTransposedAUsesBoundedParallelism) {
  constexpr std::size_t size = 128;
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{true, false, size, size, size});
  std::vector<float> a(size * size, 1.0f);
  std::vector<float> b(size * size, 1.0f);
  std::vector<float> y(size * size);
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &InlineExecutor::Run};

  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    plan.Execute(a.data(), b.data(), nullptr, y.data());
  }

  EXPECT_GT(executor.maximum_blocks, 1);
  EXPECT_LE(executor.maximum_blocks, 4);
  EXPECT_EQ(y.front(), static_cast<float>(size));
}

TEST(GemmPlan, ExecutesEveryPreparedAlgorithm) {
  const auto check = [](std::size_t m, std::size_t n, std::size_t k,
                        ml_cpu_compute::GemmAlgorithm expected_algorithm) {
    const ml_cpu_compute::GemmPlan<float> plan(
        ml_cpu_compute::GemmPlanOptions<float>{false, false, m, n, k});
    const std::vector<float> a(m * k, 1.0f);
    const std::vector<float> b(k * n, 1.0f);
    std::vector<float> y(m * n);

    plan.Execute(a.data(), b.data(), nullptr, y.data());

    EXPECT_EQ(plan.algorithm(), expected_algorithm);
    for (float value : y) {
      EXPECT_FLOAT_EQ(value, static_cast<float>(k));
    }
  };

  check(2, 3, 16, ml_cpu_compute::GemmAlgorithm::kDirect);
  check(2, 257, 64, ml_cpu_compute::GemmAlgorithm::kSkinnyM);
  check(16, 1, 64, ml_cpu_compute::GemmAlgorithm::kSkinnyN);
  check(32, 32, 64, ml_cpu_compute::GemmAlgorithm::kGeneral);
  check(2, 2, 4096, ml_cpu_compute::GemmAlgorithm::kSplitK);
}

TEST(GemmPlan, AvoidsSplitKForSingleColumnOutputs) {
  using ml_cpu_compute::detail::SelectGemmAlgorithm;

  // A single output column streams best as a vectorized K reduction that is
  // parallelized over its M rows, so split-K's partition and reduction
  // overhead is never worth paying for it.
  EXPECT_EQ(SelectGemmAlgorithm(false, false, 8, 1, 8192, 8, 4),
            ml_cpu_compute::GemmAlgorithm::kSkinnyN);
  EXPECT_EQ(SelectGemmAlgorithm(false, false, 64, 1, 8192, 8, 4),
            ml_cpu_compute::GemmAlgorithm::kSkinnyN);

  // Two or more columns without enough M/N parallelism still use split-K.
  EXPECT_EQ(SelectGemmAlgorithm(false, false, 8, 2, 8192, 8, 4),
            ml_cpu_compute::GemmAlgorithm::kSplitK);

  // When both dimensions are skinny, the narrower output vectorizes over K,
  // while the wider output keeps vectorizing over its columns.
  EXPECT_EQ(SelectGemmAlgorithm(false, false, 4, 1, 256, 8, 4),
            ml_cpu_compute::GemmAlgorithm::kSkinnyN);
  EXPECT_EQ(SelectGemmAlgorithm(false, false, 1, 1, 256, 8, 4),
            ml_cpu_compute::GemmAlgorithm::kSkinnyN);
  EXPECT_EQ(SelectGemmAlgorithm(false, false, 1, 8, 256, 8, 4),
            ml_cpu_compute::GemmAlgorithm::kSkinnyM);
}

TEST(GemmPlan, VectorizedSkinnyNMatchesReference) {
  const auto reference = [](bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                            float alpha, float beta, const std::vector<float> &a,
                            const std::vector<float> &b, const std::vector<float> &c) {
    std::vector<float> y(M * N, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
          const float av = trans_a ? a[k * M + m] : a[m * K + k];
          const float bv = trans_b ? b[n * K + k] : b[k * N + n];
          acc += av * bv;
        }
        y[m * N + n] = alpha * acc + (c.empty() ? 0.0f : beta * c[m * N + n]);
      }
    }
    return y;
  };

  const auto check = [&](bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                         float alpha, float beta) {
    std::vector<float> a(M * K);
    std::vector<float> b(K * N);
    std::vector<float> c(M * N);
    for (std::size_t i = 0; i < a.size(); ++i) {
      a[i] = 0.5f + 0.25f * static_cast<float>(i % 7);
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
      b[i] = -1.0f + 0.5f * static_cast<float>(i % 5);
    }
    for (std::size_t i = 0; i < c.size(); ++i) {
      c[i] = 2.0f - 0.5f * static_cast<float>(i % 3);
    }
    const bool has_bias = beta != 0.0f;
    std::vector<float> y(M * N, 0.0f);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kSkinnyN>(
        trans_a, trans_b, M, N, K, alpha, a.data(), b.data(), beta, has_bias ? c.data() : nullptr,
        y.data());
    const std::vector<float> expected = reference(trans_a, trans_b, M, N, K, alpha, beta, a, b,
                                                  has_bias ? c : std::vector<float>{});
    ASSERT_EQ(y.size(), expected.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
      EXPECT_NEAR(y[i], expected[i], 1e-3f) << "index=" << i;
    }
  };

  // K = 7 exercises the exact scalar tail after the 4-wide unrolled body; the
  // larger K = 64 keeps every stride combination on the vectorized body. Each
  // shape is run without bias (alpha == 1, beta == 0) and with a scaled bias
  // matrix (alpha != 1, beta != 0) to cover the epilogue.
  for (const std::size_t k : {std::size_t{7}, std::size_t{64}}) {
    check(false, false, 5, 1, k, 1.0f, 0.0f);
    check(false, true, 5, 3, k, 1.0f, 0.0f);
    check(true, false, 5, 3, k, 1.0f, 0.0f);
    check(true, true, 5, 3, k, 1.0f, 0.0f);
    check(false, false, 5, 1, k, 0.5f, 2.0f);
    check(false, true, 5, 3, k, 0.5f, 2.0f);
    check(true, false, 5, 3, k, 0.5f, 2.0f);
    check(true, true, 5, 3, k, 0.5f, 2.0f);
  }
}

TEST(GemmPlan, VectorizedSkinnyMMatchesReference) {
  const auto reference = [](bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                            float alpha, float beta, const std::vector<float> &a,
                            const std::vector<float> &b, const std::vector<float> &c) {
    std::vector<float> y(M * N, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
          const float av = trans_a ? a[k * M + m] : a[m * K + k];
          const float bv = trans_b ? b[n * K + k] : b[k * N + n];
          acc += av * bv;
        }
        y[m * N + n] = alpha * acc + (c.empty() ? 0.0f : beta * c[m * N + n]);
      }
    }
    return y;
  };

  const auto check = [&](bool trans_a, bool trans_b, std::size_t M, std::size_t N, std::size_t K,
                         float alpha, float beta) {
    std::vector<float> a(M * K);
    std::vector<float> b(K * N);
    std::vector<float> c(M * N);
    for (std::size_t i = 0; i < a.size(); ++i) {
      a[i] = 0.5f + 0.25f * static_cast<float>(i % 7);
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
      b[i] = -1.0f + 0.5f * static_cast<float>(i % 5);
    }
    for (std::size_t i = 0; i < c.size(); ++i) {
      c[i] = 2.0f - 0.5f * static_cast<float>(i % 3);
    }
    const bool has_bias = beta != 0.0f;
    std::vector<float> y(M * N, 0.0f);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kSkinnyM>(
        trans_a, trans_b, M, N, K, alpha, a.data(), b.data(), beta, has_bias ? c.data() : nullptr,
        y.data());
    const std::vector<float> expected = reference(trans_a, trans_b, M, N, K, alpha, beta, a, b,
                                                  has_bias ? c : std::vector<float>{});
    ASSERT_EQ(y.size(), expected.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
      EXPECT_NEAR(y[i], expected[i], 1e-3f) << "index=" << i;
    }
  };

  // N = 300 spans several column panels so the panel loop and its short final
  // panel are exercised. K = 7 forces the strided/tail combinations while
  // K = 64 keeps the unit-stride axpy body busy. Each shape runs without bias
  // (alpha == 1, beta == 0) and with a scaled bias (alpha != 1, beta != 0) to
  // cover the epilogue, across every transpose combination and a single row
  // (GEMV) and a short batch of rows.
  for (const std::size_t k : {std::size_t{7}, std::size_t{64}}) {
    for (const std::size_t m : {std::size_t{1}, std::size_t{3}}) {
      check(false, false, m, 300, k, 1.0f, 0.0f);
      check(false, true, m, 300, k, 1.0f, 0.0f);
      check(true, false, m, 300, k, 1.0f, 0.0f);
      check(true, true, m, 300, k, 1.0f, 0.0f);
      check(false, false, m, 300, k, 0.5f, 2.0f);
      check(false, true, m, 300, k, 0.5f, 2.0f);
      check(true, false, m, 300, k, 0.5f, 2.0f);
      check(true, true, m, 300, k, 0.5f, 2.0f);
    }
  }
}

TEST(GemmPlan, SingleRowColumnRangesRespectExecutorLimits) {
  for (const std::size_t n : {64, 1023, 1024, 1025, 4097}) {
    for (const std::int64_t threads : {1, 2, 4, 16}) {
      InlineExecutor executor;
      ml_cpu_compute::ExecutionExecutorView view{&executor, threads, &InlineExecutor::Run};
      ml_cpu_compute::ExecutionExecutorScope scope(&view);
      constexpr std::size_t k = 129;
      const std::vector<float> a(k, 1.0f), b(k * n, 2.0f);
      const std::vector<std::uint16_t> ah(k, 0x3c00), bh(k * n, 0x4000);
      std::vector<float> y(n, -1.0f);
      ml_cpu_compute::GemmPlan<float> plan(
          ml_cpu_compute::GemmPlanOptions<float>{false, false, 1, n, k});
      plan.Execute(a.data(), b.data(), nullptr, y.data());
      for (const float value : y) {
        EXPECT_EQ(value, 2.0f * k);
      }
      ml_cpu_compute::GemmHalfPlan half(
          ml_cpu_compute::GemmHalfPlanOptions{false, false, false, 1, n, k});
      half.Execute(ah.data(), bh.data(), {}, y.data());
      for (const float value : y) {
        EXPECT_EQ(value, 2.0f * k);
      }
      EXPECT_LE(executor.maximum_blocks, threads);
      if (n == 4097 && threads > 1) {
        EXPECT_GT(executor.maximum_blocks, 1);
      }
      if (n == 64) {
        EXPECT_LE(executor.maximum_blocks, 1);
      }
    }
  }
}

TEST(GemmPlan, PlannedAlgorithmsFallbackOutsideSelectionContract) {
  const std::array<float, 6> transposed_a = {1, 4, 2, 5, 3, 6};
  const std::array<float, 6> b = {1, 2, 3, 4, 5, 6};
  std::array<float, 4> direct_y = {};
  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kDirect>(
      true, false, 2, 2, 3, 1.0f, transposed_a.data(), b.data(), 0.0f, nullptr, direct_y.data());
  ExpectValues({direct_y.begin(), direct_y.end()}, std::array<float, 4>{22, 28, 49, 64});

  const std::vector<float> a(5 * 3, 1.0f);
  const std::vector<float> skinny_b(3 * 2, 1.0f);
  std::vector<float> skinny_y(5 * 2);
  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kSkinnyM>(
      false, false, 5, 2, 3, 1.0f, a.data(), skinny_b.data(), 0.0f, nullptr, skinny_y.data());
  ExpectValues(skinny_y, std::array<float, 10>{3, 3, 3, 3, 3, 3, 3, 3, 3, 3});
}

TEST(GemmPlan, OwnsConstantB) {
  std::vector<float> b = {1, 2, 3, 4, 5, 6};
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 3, 1.0f, 0.0f, b});
  b.assign(b.size(), 0.0f);
  const std::vector<float> a = {1, 2, 3, 4, 5, 6};
  std::vector<float> y(4);

  plan.Execute(a.data(), nullptr, y.data());

  ExpectValues(y, std::array<float, 4>{22, 28, 49, 64});
  EXPECT_TRUE(plan.has_constant_b());
}

TEST(GemmPlan, ExecutesRowBroadcastBiasEpilogue) {
  // alpha applies to the product, the epilogue adds beta * bias broadcast over
  // rows and clamps negatives to zero with a fused ReLU.
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 2, 0.5f, 0.0f, {}});
  const std::vector<float> a = {1, 2, 3, 4};
  const std::vector<float> b = {1, 0, 0, 1};
  const std::vector<float> bias = {-10, 1}; // length N, broadcast over the 2 rows
  std::vector<float> y(4);

  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kRow;
  epilogue.beta = 2.0f;
  epilogue.activation = ml_cpu_compute::GemmActivation::kRelu;

  plan.Execute(a.data(), b.data(), epilogue, y.data());

  // 0.5*[[1,2],[3,4]] + 2*[[-10,1],[-10,1]] = [[-19.5,3],[-18.5,4]] -> ReLU
  ExpectValues(y, std::array<float, 4>{0, 3, 0, 4});
}

TEST(GemmPlan, ExecutesMatrixBiasEpilogueMatchesFullMatrixExecute) {
  // The full-matrix bias epilogue must match the fused (a, b, c, y) overload.
  const std::vector<float> a = {1, 2, 3, 4, 5, 6};
  const std::vector<float> b = {1, 2, 3, 4, 5, 6};
  const std::vector<float> c = {1, 1, 1, 1};

  const ml_cpu_compute::GemmPlan<float> fused(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 3, 0.5f, 2.0f, {}});
  std::vector<float> expected(4);
  fused.Execute(a.data(), b.data(), c.data(), expected.data());

  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 3, 0.5f, 0.0f, {}});
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = c.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kMatrix;
  epilogue.beta = 2.0f;
  std::vector<float> y(4);
  plan.Execute(a.data(), b.data(), epilogue, y.data());

  ExpectValues(y, std::span<const float>(expected));
}

TEST(GemmPlan, ExecutesConstantBEpilogue) {
  std::vector<float> b = {1, 2, 3, 4, 5, 6};
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 3, 1.0f, 0.0f, b});
  b.assign(b.size(), 0.0f);
  const std::vector<float> a = {1, 2, 3, 4, 5, 6};
  const std::vector<float> bias = {5};
  std::vector<float> y(4);

  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kScalar;
  epilogue.beta = 1.0f;

  plan.Execute(a.data(), epilogue, y.data());

  ExpectValues(y, std::array<float, 4>{27, 33, 54, 69});
}

TEST(GemmPlan, ExecutesColumnBroadcastBiasEpilogue) {
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 2});
  const std::array<float, 4> a = {1, 2, 3, 4};
  const std::array<float, 4> b = {1, 0, 0, 1};
  const std::array<float, 2> bias = {10, 20};
  std::array<float, 4> y = {};

  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kColumn;
  epilogue.beta = 0.5f;

  plan.Execute(a.data(), b.data(), epilogue, y.data());

  ExpectValues({y.begin(), y.end()}, std::array<float, 4>{6, 7, 13, 14});
}

TEST(GemmPlan, ExecutesFusedRowBroadcastBiasEpilogue) {
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 2});
  const std::array<float, 4> a = {1, 2, 3, 4};
  const std::array<float, 4> b = {1, 0, 0, 1};
  const std::array<float, 2> bias = {10, 20};
  std::array<float, 4> y = {};

  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kRow;
  epilogue.beta = 0.5f;

  plan.Execute(a.data(), b.data(), epilogue, y.data());

  ExpectValues({y.begin(), y.end()}, std::array<float, 4>{6, 12, 8, 14});
}

TEST(GemmPlan, MediumAvx512SquareReadsBroadcastBiasDirectly) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "direct broadcast bias is specific to medium AVX-512 GEMMs";
  }
  constexpr std::size_t size = 130;
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, size, size, size});
  std::vector<float> a(size * size, 1.0f);
  std::vector<float> b(size * size, 0.0f);
  for (std::size_t index = 0; index < size; ++index) {
    b[index * size + index] = 1.0f;
  }
  std::vector<float> row_bias(size);
  std::vector<float> column_bias(size);
  for (std::size_t index = 0; index < size; ++index) {
    row_bias[index] = static_cast<float>(index);
    column_bias[index] = static_cast<float>(2 * index);
  }
  const float scalar_bias = 2.0f;
  std::vector<float> y(size * size);

  for (const auto &[bias, layout] :
       std::array<std::pair<const float *, ml_cpu_compute::GemmBroadcast>, 3>{
           std::pair{&scalar_bias, ml_cpu_compute::GemmBroadcast::kScalar},
           std::pair{row_bias.data(), ml_cpu_compute::GemmBroadcast::kRow},
           std::pair{column_bias.data(), ml_cpu_compute::GemmBroadcast::kColumn}}) {
    ml_cpu_compute::GemmEpilogue<float> epilogue;
    epilogue.bias = bias;
    epilogue.bias_layout = layout;
    epilogue.beta = 0.5f;

    plan.Execute(a.data(), b.data(), epilogue, y.data());

    for (std::size_t row = 0; row < size; ++row) {
      for (std::size_t column = 0; column < size; ++column) {
        const float bias_value =
            layout == ml_cpu_compute::GemmBroadcast::kScalar
                ? scalar_bias
                : (layout == ml_cpu_compute::GemmBroadcast::kRow ? row_bias[column]
                                                                 : column_bias[row]);
        EXPECT_FLOAT_EQ(y[row * size + column], 1.0f + 0.5f * bias_value);
      }
    }
  }
}

TEST(MatMulPlan, ExecutesRankTwoFoundation) {
  const ml_cpu_compute::MatMulPlan<double> plan(2, 2, 2);
  const std::array<double, 4> a = {1, 2, 3, 4};
  const std::array<double, 4> b = {5, 6, 7, 8};
  std::array<double, 4> y = {};

  plan.Execute(a.data(), b.data(), y.data());

  EXPECT_DOUBLE_EQ(y[0], 19);
  EXPECT_DOUBLE_EQ(y[1], 22);
  EXPECT_DOUBLE_EQ(y[2], 43);
  EXPECT_DOUBLE_EQ(y[3], 50);
}

TEST(MatMulPlan, PromotesRankOneInputs) {
  const std::array<std::size_t, 1> vector_shape = {3};
  const ml_cpu_compute::MatMulPlan<float> dot_plan(vector_shape, vector_shape);
  const std::array<float, 3> a = {1, 2, 3};
  const std::array<float, 3> b = {4, 5, 6};
  float dot = 0;

  dot_plan.Execute(a.data(), b.data(), &dot);

  EXPECT_TRUE(dot_plan.output_shape().empty());
  EXPECT_FLOAT_EQ(dot, 32);

  const std::array<std::size_t, 2> matrix_shape = {3, 2};
  const ml_cpu_compute::MatMulPlan<float> vector_matrix_plan(vector_shape, matrix_shape);
  const std::array<float, 6> matrix = {1, 2, 3, 4, 5, 6};
  std::array<float, 2> vector_matrix = {};
  vector_matrix_plan.Execute(a.data(), matrix.data(), vector_matrix.data());
  ExpectShape(vector_matrix_plan.output_shape(), std::array<std::size_t, 1>{2});
  EXPECT_FLOAT_EQ(vector_matrix[0], 22);
  EXPECT_FLOAT_EQ(vector_matrix[1], 28);

  const std::array<std::size_t, 2> left_shape = {2, 3};
  const ml_cpu_compute::MatMulPlan<float> matrix_vector_plan(left_shape, vector_shape);
  std::array<float, 2> matrix_vector = {};
  matrix_vector_plan.Execute(matrix.data(), b.data(), matrix_vector.data());
  ExpectShape(matrix_vector_plan.output_shape(), std::array<std::size_t, 1>{2});
  EXPECT_FLOAT_EQ(matrix_vector[0], 32);
  EXPECT_FLOAT_EQ(matrix_vector[1], 77);
}

TEST(MatMulPlan, BroadcastsBatchesFromEitherInput) {
  const std::array<std::size_t, 4> a_shape = {2, 1, 2, 2};
  const std::array<std::size_t, 4> b_shape = {1, 3, 2, 1};
  const ml_cpu_compute::MatMulPlan<float> plan(a_shape, b_shape);
  const std::array<float, 8> a = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<float, 6> b = {1, 1, 2, 1, 1, 3};
  std::array<float, 12> y = {};

  plan.Execute(a.data(), b.data(), y.data());

  EXPECT_EQ(plan.batch_count(), 6u);
  ExpectShape(plan.output_shape(), std::array<std::size_t, 4>{2, 3, 2, 1});
  ExpectValues({y.begin(), y.end()},
               std::array<float, 12>{3, 7, 4, 10, 7, 15, 11, 15, 16, 22, 23, 31});
}

TEST(IntegerMatMulExecutionPlan, BroadcastsBatchesAndSchedulesDisjointRows) {
  const std::array<std::size_t, 4> a_shape{2, 1, 2, 2};
  const std::array<std::size_t, 4> b_shape{1, 3, 2, 1};
  const ml_cpu_compute::IntegerMatMulExecutionPlan plan(a_shape, b_shape);
  const std::array<std::uint32_t, 8> a{1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<std::uint32_t, 6> b{1, 1, 2, 1, 1, 3};
  std::array<std::uint32_t, 12> y{};
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &InlineExecutor::Run};
  const ml_cpu_compute::ExecutionExecutorScope scope(&view);

  plan.Execute(a.data(), b.data(), y.data());

  ExpectShape(plan.output_shape(), std::array<std::size_t, 4>{2, 3, 2, 1});
  EXPECT_EQ(y, (std::array<std::uint32_t, 12>{3, 7, 4, 10, 7, 15, 11, 15, 16, 22, 23, 31}));
  EXPECT_EQ(executor.multi_block_dispatches, 1);
}

TEST(IntegerMatMulExecutionPlan, WrapsVectorDotAtBothIntegerWidths) {
  const std::array<std::size_t, 1> shape{2};
  const ml_cpu_compute::IntegerMatMulExecutionPlan plan(shape, shape);
  const auto check = [&]<typename T>(T max) {
    const std::array<T, 2> a{max, max};
    const std::array<T, 2> b{2, max};
    T y = 0;
    plan.Execute(a.data(), b.data(), &y);
    EXPECT_EQ(y, max);
  };
  EXPECT_TRUE(plan.output_shape().empty());
  check(std::numeric_limits<std::uint32_t>::max());
  check(std::numeric_limits<std::uint64_t>::max());
}

TEST(IntegerMatMulExecutionPlan, HandlesEmptyOutputAndReduction) {
  const std::array<std::size_t, 3> empty_a{0, 2, 3};
  const std::array<std::size_t, 2> b_shape{3, 4};
  const ml_cpu_compute::IntegerMatMulExecutionPlan empty_output(empty_a, b_shape);
  ExpectShape(empty_output.output_shape(), std::array<std::size_t, 3>{0, 2, 4});
  EXPECT_NO_THROW(
      empty_output.Execute(static_cast<const std::uint32_t *>(nullptr), nullptr, nullptr));

  const std::array<std::size_t, 2> empty_k_a{2, 0}, empty_k_b{0, 3};
  const ml_cpu_compute::IntegerMatMulExecutionPlan empty_k(empty_k_a, empty_k_b);
  std::array<std::uint64_t, 6> y{1, 1, 1, 1, 1, 1};
  empty_k.Execute(nullptr, nullptr, y.data());
  EXPECT_EQ(y, (std::array<std::uint64_t, 6>{}));
}

TEST(MatMulPlan, ExecutesBroadcastHalfPlan) {
  const std::array<std::size_t, 4> a_shape = {2, 1, 2, 2};
  const std::array<std::size_t, 4> b_shape = {1, 3, 2, 1};
  const ml_cpu_compute::MatMulPlan<float> plan(a_shape, b_shape);
  const std::array<float, 8> a_values = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<float, 6> b_values = {1, 1, 2, 1, 1, 3};
  std::array<std::uint16_t, 8> a;
  std::array<std::uint16_t, 6> b;
  std::transform(a_values.begin(), a_values.end(), a.begin(), EncodeBFloat16);
  std::transform(b_values.begin(), b_values.end(), b.begin(), EncodeBFloat16);

  const ml_cpu_compute::GemmHalfPlan half_plan(
      ml_cpu_compute::GemmHalfPlanOptions{true, false, false, 2, 1, 2});
  std::array<float, 12> workspace = {};
  std::array<std::uint16_t, 12> converted = {};
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kBFloat16;
  epilogue.converted_output = converted.data();
  plan.ExecuteHalf(half_plan, a.data(), b.data(), epilogue, workspace.data());

  std::vector<float> actual(converted.size());
  std::transform(converted.begin(), converted.end(), actual.begin(), DecodeBFloat16);
  ExpectValues(actual, std::array<float, 12>{3, 7, 4, 10, 7, 15, 11, 15, 16, 22, 23, 31});
}

TEST(GemmHalfPlan, SingleRowNarrowProductMatchesExactSums) {
  for (const bool bfloat16 : {false, true}) {
    for (const bool trans_a : {false, true}) {
      for (const std::size_t n : {std::size_t{1}, std::size_t{8}, std::size_t{32}}) {
        SCOPED_TRACE(testing::Message() << bfloat16 << "," << trans_a << "," << n);
        constexpr std::size_t k = 1025;
        const auto encode = [bfloat16](float value) {
          return bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(value)
                          : ml_cpu_compute::detail::FloatToFloat16Bits(value);
        };
        std::vector<std::uint16_t> a(k), b(k * n), converted(n);
        std::vector<float> expected(n, 0.0f), workspace(n);
        for (std::size_t depth = 0; depth < k; ++depth) {
          const float left = static_cast<float>(depth % 3) - 1.0f;
          a[depth] = encode(left);
          for (std::size_t col = 0; col < n; ++col) {
            const float right = static_cast<float>((depth + col) % 4);
            b[depth * n + col] = encode(right);
            expected[col] += 0.5f * left * right;
          }
        }
        const ml_cpu_compute::GemmHalfPlan plan(
            ml_cpu_compute::GemmHalfPlanOptions{bfloat16, trans_a, false, 1, n, k, 0.5f});
        ml_cpu_compute::GemmEpilogue<float> epilogue;
        epilogue.output_conversion = bfloat16 ? ml_cpu_compute::GemmOutputConversion::kBFloat16
                                              : ml_cpu_compute::GemmOutputConversion::kFloat16;
        epilogue.converted_output = converted.data();
        plan.Execute(a.data(), b.data(), epilogue, workspace.data());
        for (std::size_t col = 0; col < n; ++col) {
          EXPECT_EQ(workspace[col], expected[col]) << col;
          EXPECT_EQ(converted[col], encode(expected[col])) << col;
        }
      }
    }
  }
}

TEST(MatMulPlan, SplitsFewHalfBatchesByRows) {
  // Two attention heads on 48 threads: each product is also split by rows,
  // including an uneven tail, with exact small-integer results.
  for (const std::size_t k : {std::size_t{8}, std::size_t{40}}) {
    SCOPED_TRACE(k);
    constexpr std::size_t batch = 2, m = 2051, n = 512;
    const std::array<std::size_t, 3> a_shape = {batch, m, k};
    const std::array<std::size_t, 3> b_shape = {batch, k, n};
    const ml_cpu_compute::MatMulPlan<float> plan(a_shape, b_shape);
    std::vector<std::uint16_t> a(batch * m * k), b(batch * k * n);
    for (std::size_t i = 0; i < a.size(); ++i) {
      a[i] = ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(i % 3));
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
      b[i] = ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(i % 2));
    }
    const ml_cpu_compute::GemmHalfPlan half_plan(
        ml_cpu_compute::GemmHalfPlanOptions{false, false, false, m, n, k});
    std::vector<float> workspace(batch * m * n);
    std::vector<std::uint16_t> converted(batch * m * n);
    ml_cpu_compute::GemmEpilogue<float> epilogue;
    epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
    epilogue.converted_output = converted.data();
    InlineExecutor executor;
    ml_cpu_compute::ExecutionExecutorView view{&executor, 48, &InlineExecutor::Run};
    {
      ml_cpu_compute::ExecutionExecutorScope scope(&view);
      plan.ExecuteHalf(half_plan, a.data(), b.data(), epilogue, workspace.data());
    }
    EXPECT_GT(executor.maximum_blocks, static_cast<std::int64_t>(batch));
    for (std::size_t h = 0; h < batch; ++h) {
      for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
          float expected = 0.0f;
          for (std::size_t depth = 0; depth < k; ++depth) {
            expected += static_cast<float>(((h * m + row) * k + depth) % 3) *
                        static_cast<float>(((h * k + depth) * n + col) % 2);
          }
          const std::size_t index = (h * m + row) * n + col;
          ASSERT_EQ(converted[index], ml_cpu_compute::detail::FloatToFloat16Bits(expected))
              << h << "," << row << "," << col;
        }
      }
    }
  }
}

TEST(MatMulPlan, SplitsHalfRowsWhenRoundingLeavesFewerChunks) {
  // 96 threads request 96 chunks of 65 rows for 6145 rows: only 95 fit, so
  // the chunk count must follow the rounded chunk size.
  constexpr std::size_t m = 6145, n = 8, k = 8;
  const ml_cpu_compute::MatMulPlan<float> plan(m, n, k, false, false);
  std::vector<std::uint16_t> a(m * k), b(k * n), converted(m * n);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(i % 5));
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(i % 3));
  }
  const ml_cpu_compute::GemmHalfPlan half_plan(
      ml_cpu_compute::GemmHalfPlanOptions{false, false, false, m, n, k});
  std::vector<float> workspace(m * n);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = converted.data();
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 96, &InlineExecutor::Run};
  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    plan.ExecuteHalf(half_plan, a.data(), b.data(), epilogue, workspace.data());
  }
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      float expected = 0.0f;
      for (std::size_t depth = 0; depth < k; ++depth) {
        expected +=
            static_cast<float>((row * k + depth) % 5) * static_cast<float>((depth * n + col) % 3);
      }
      ASSERT_EQ(converted[row * n + col], ml_cpu_compute::detail::FloatToFloat16Bits(expected))
          << row << "," << col;
    }
  }
}

TEST(MatMulPlan, HalfScratchBytesCoversRowChunksWithCustomBlocking) {
  constexpr std::size_t m = 1024, n = 256, k = 512;
  const ml_cpu_compute::MatMulPlan<float> plan(m, n, k, false, false);
  ml_cpu_compute::GemmHalfPlanOptions options{false, false, false, m, n, k};
  options.blocking = {64, 64, 16};
  options.maximum_participants = 1;
  const ml_cpu_compute::GemmHalfPlan half_plan(options);
  std::vector<std::uint16_t> a(m * k, 0x3c00), b(k * n, 0x3c00), converted(m * n);
  std::vector<float> workspace(m * n);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = converted.data();
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 16, &InlineExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  const std::size_t scratch = plan.HalfScratchBytes(half_plan) - m * n * sizeof(float);
  const auto stats = test_heap::MeasureAllocations(
      [&] { plan.ExecuteHalf(half_plan, a.data(), b.data(), epilogue, workspace.data()); },
      test_heap::AllocationMode::kLiveAlignedBytes);
  EXPECT_GT(executor.maximum_blocks, 1);
  EXPECT_LE(stats.peak, scratch);
  EXPECT_EQ(converted.front(), ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(k)));
}

TEST(MatMulPlan, BatchSchedulingTakesPriorityOverSplitK) {
  constexpr std::size_t batch_count = 128;
  constexpr std::size_t m = 4;
  constexpr std::size_t n = 4;
  constexpr std::size_t k = 4096;
  const std::array<std::size_t, 3> a_shape = {batch_count, m, k};
  const std::array<std::size_t, 2> b_shape = {k, n};
  const ml_cpu_compute::MatMulPlan<float> plan(a_shape, b_shape);
  std::vector<float> a(batch_count * m * k, 1.0f);
  std::vector<float> b(k * n, 1.0f);
  std::vector<float> y(batch_count * m * n);
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &InlineExecutor::Run};

  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    plan.Execute(a.data(), b.data(), y.data());
  }

  EXPECT_EQ(plan.gemm_plan().algorithm(), ml_cpu_compute::GemmAlgorithm::kSplitK);
  EXPECT_EQ(executor.maximum_blocks, 4);
  EXPECT_EQ(executor.multi_block_dispatches, 1);
  for (float value : y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(k));
  }
}

TEST(MatMulPlan, AppliesMatrixTransposeBeforeBatchMultiplication) {
  const std::array<std::size_t, 3> a_shape = {2, 3, 2};
  const std::array<std::size_t, 2> b_shape = {4, 3};
  const ml_cpu_compute::MatMulPlan<double> plan(a_shape, b_shape, true, true);
  const std::array<double, 12> a = {1, 4, 2, 5, 3, 6, 1, 0, 0, 1, 1, 1};
  const std::array<double, 12> b = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::array<double, 16> y = {};

  plan.Execute(a.data(), b.data(), y.data());

  ExpectShape(plan.output_shape(), std::array<std::size_t, 3>{2, 2, 4});
  const std::array<double, 16> expected = {14, 32, 50, 68, 32, 77, 122, 167,
                                           4,  10, 16, 22, 5,  11, 17,  23};
  for (std::size_t index = 0; index < y.size(); ++index) {
    EXPECT_DOUBLE_EQ(y[index], expected[index]);
  }
}

TEST(MatMulPlan, OwnsBroadcastConstantB) {
  const std::array<std::size_t, 3> a_shape = {2, 1, 2};
  const std::array<std::size_t, 3> b_shape = {2, 2, 1};
  std::vector<float> b = {2, 3, 4, 5};
  const ml_cpu_compute::MatMulPlan<float> plan(a_shape, b_shape, false, false, b);
  b.assign(b.size(), 0);
  const std::array<float, 4> a = {1, 2, 3, 4};
  std::array<float, 2> y = {};

  plan.Execute(a.data(), y.data());

  EXPECT_TRUE(plan.has_constant_b());
  ExpectValues({y.begin(), y.end()}, std::array<float, 2>{8, 32});
}

TEST(MatMulPlan, HandlesEmptyBatchMatrixAndReductionDimensions) {
  const std::array<std::size_t, 3> empty_batch_a = {0, 2, 3};
  const std::array<std::size_t, 3> empty_batch_b = {1, 3, 4};
  const ml_cpu_compute::MatMulPlan<float> empty_batch(empty_batch_a, empty_batch_b);
  ExpectShape(empty_batch.output_shape(), std::array<std::size_t, 3>{0, 2, 4});
  EXPECT_NO_THROW(empty_batch.Execute(nullptr, nullptr, nullptr));

  const std::array<std::size_t, 2> empty_rows_a = {0, 3};
  const std::array<std::size_t, 2> regular_b = {3, 2};
  const ml_cpu_compute::MatMulPlan<float> empty_rows(empty_rows_a, regular_b);
  EXPECT_NO_THROW(empty_rows.Execute(nullptr, nullptr, nullptr));

  const std::array<std::size_t, 2> regular_a = {2, 3};
  const std::array<std::size_t, 2> empty_columns_b = {3, 0};
  const ml_cpu_compute::MatMulPlan<float> empty_columns(regular_a, empty_columns_b);
  EXPECT_NO_THROW(empty_columns.Execute(nullptr, nullptr));

  const std::array<std::size_t, 2> empty_k_a = {2, 0};
  const std::array<std::size_t, 2> empty_k_b = {0, 3};
  const ml_cpu_compute::MatMulPlan<float> empty_k(empty_k_a, empty_k_b);
  std::array<float, 6> y = {1, 1, 1, 1, 1, 1};
  empty_k.Execute(nullptr, nullptr, y.data());
  ExpectValues({y.begin(), y.end()}, std::array<float, 6>{0, 0, 0, 0, 0, 0});
}

TEST(MatMulPlan, RejectsInvalidShapes) {
  const std::array<std::size_t, 1> scalar_shape = {0};
  const std::array<std::size_t, 2> matrix_shape = {2, 3};
  EXPECT_THROW((ml_cpu_compute::MatMulPlan<float>({}, matrix_shape)), std::invalid_argument);
  EXPECT_THROW((ml_cpu_compute::MatMulPlan<float>(matrix_shape, std::array<std::size_t, 2>{4, 2})),
               std::invalid_argument);
  EXPECT_THROW((ml_cpu_compute::MatMulPlan<float>(std::array<std::size_t, 3>{2, 2, 3},
                                                  std::array<std::size_t, 3>{3, 3, 2})),
               std::invalid_argument);
  EXPECT_THROW((ml_cpu_compute::MatMulPlan<float>(scalar_shape, scalar_shape, true)),
               std::invalid_argument);

  const std::array<float, 1> wrong_constant = {1};
  EXPECT_THROW((ml_cpu_compute::MatMulPlan<float>(matrix_shape, std::array<std::size_t, 2>{3, 2},
                                                  false, false, wrong_constant)),
               std::invalid_argument);
}

TEST(StridedBatchedGemm, ExecutesEveryBatchWithElementStrides) {
  const std::array<float, 4> b = {1, 0, 0, 1};
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 2, 2, 1.0f, 0.0f, b});
  const std::vector<float> a = {1, 2, 3, 4, -1, -1, 5, 6, 7, 8};
  std::vector<float> y(10, -1.0f);

  ml_cpu_compute::StridedBatchedGemm<float>(plan, 2, a.data(), 6, nullptr, 0, nullptr, 0, y.data(),
                                            6);

  ExpectValues({y.begin(), y.begin() + 4}, std::array<float, 4>{1, 2, 3, 4});
  ExpectValues({y.begin() + 6, y.end()}, std::array<float, 4>{5, 6, 7, 8});
}

TEST(GroupedGemm, ExecutesHeterogeneousPlans) {
  const ml_cpu_compute::GemmPlan<float> first(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1, 2, 2});
  const ml_cpu_compute::GemmPlan<float> second(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 2, 1, 2});
  const std::array<float, 2> a1 = {2, 3};
  const std::array<float, 4> b1 = {1, 2, 3, 4};
  const std::array<float, 4> a2 = {1, 2, 3, 4};
  const std::array<float, 2> b2 = {5, 6};
  std::array<float, 2> y1 = {};
  std::array<float, 2> y2 = {};
  const std::array<ml_cpu_compute::GroupedGemmProblem<float>, 2> problems = {
      ml_cpu_compute::GroupedGemmProblem<float>{&first, a1.data(), b1.data(), nullptr, y1.data()},
      ml_cpu_compute::GroupedGemmProblem<float>{&second, a2.data(), b2.data(), nullptr, y2.data()},
  };

  ml_cpu_compute::GroupedGemm<float>(problems);

  EXPECT_FLOAT_EQ(y1[0], 11);
  EXPECT_FLOAT_EQ(y1[1], 16);
  EXPECT_FLOAT_EQ(y2[0], 17);
  EXPECT_FLOAT_EQ(y2[1], 39);
}

TEST(GroupedGemm, ValidatesAllProblemsBeforeExecution) {
  const ml_cpu_compute::GemmPlan<float> plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1, 1, 1});
  const float a = 2.0f;
  const float b = 3.0f;
  float y = -1.0f;
  const std::array<ml_cpu_compute::GroupedGemmProblem<float>, 2> problems = {
      ml_cpu_compute::GroupedGemmProblem<float>{&plan, &a, &b, nullptr, &y},
      ml_cpu_compute::GroupedGemmProblem<float>{nullptr, &a, &b, nullptr, &y},
  };

  EXPECT_THROW(ml_cpu_compute::GroupedGemm<float>(problems), std::invalid_argument);
  EXPECT_FLOAT_EQ(y, -1.0f);
}

TEST(GemmPlan, RejectsInvalidConstantAndMissingDynamicB) {
  const std::array<float, 1> wrong_size_b = {1.0f};
  EXPECT_THROW((ml_cpu_compute::GemmPlan<float>(ml_cpu_compute::GemmPlanOptions<float>{
                   false, false, 2, 2, 3, 1.0f, 0.0f, wrong_size_b})),
               std::invalid_argument);

  const ml_cpu_compute::GemmPlan<float> dynamic_plan(
      ml_cpu_compute::GemmPlanOptions<float>{false, false, 1, 1, 1});
  const float a = 1.0f;
  float y = 0.0f;
  EXPECT_THROW(dynamic_plan.Execute(&a, nullptr, nullptr, &y), std::invalid_argument);
  EXPECT_THROW(dynamic_plan.Execute(&a, nullptr, &y), std::logic_error);
}

TEST(GemmHalfPlan, ExecutesBFloat16AndExposesSelection) {
  const ml_cpu_compute::GemmHalfPlanOptions options{true, false, false, 2, 2, 3, 0.5f};
  const ml_cpu_compute::GemmHalfPlan plan(options);

  const std::vector<float> a_f = {1, 2, 3, 4, 5, 6};
  const std::vector<float> b_f = {1, 2, 3, 4, 5, 6};
  std::vector<std::uint16_t> a(a_f.size());
  std::vector<std::uint16_t> b(b_f.size());
  for (std::size_t i = 0; i < a_f.size(); ++i) {
    a[i] = EncodeBFloat16(a_f[i]);
  }
  for (std::size_t i = 0; i < b_f.size(); ++i) {
    b[i] = EncodeBFloat16(b_f[i]);
  }

  std::vector<std::uint16_t> converted(4, 0);
  std::vector<float> y(4, 0.0f);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kBFloat16;
  epilogue.converted_output = converted.data();

  plan.Execute(a.data(), b.data(), epilogue, y.data());

  // 0.5 * ([1 2 3;4 5 6] @ [1 2;3 4;5 6]) = 0.5 * [22 28;49 64].
  const std::array<float, 4> expected = {11, 14, 24.5f, 32};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(DecodeBFloat16(converted[i]), expected[i], 0.25f) << "index=" << i;
  }

  EXPECT_TRUE(plan.is_bfloat16());
  EXPECT_EQ(plan.m(), 2u);
  EXPECT_EQ(plan.n(), 2u);
  EXPECT_EQ(plan.k(), 3u);
  EXPECT_FLOAT_EQ(plan.alpha(), 0.5f);
  EXPECT_GE(plan.blocking().kc, 64u);
  EXPECT_GE(plan.compact_blocking().kc, plan.blocking().kc);
  EXPECT_GE(plan.useful_threads(), 1u);
}

TEST(GemmHalfPlan, AppliesNormalAndCompactBlocking) {
  ml_cpu_compute::GemmHalfPlanOptions options{true, false, false, 16, 16, 16, 1.0f};
  options.blocking = {11, 13, 17, 0, 0};
  options.compact_blocking = {19, 23, 29, 0, 0};

  const ml_cpu_compute::GemmHalfPlan plan(options);

  EXPECT_EQ(plan.blocking().mc, 11u);
  EXPECT_EQ(plan.blocking().nc, 13u);
  EXPECT_EQ(plan.blocking().kc, 17u);
  EXPECT_EQ(plan.compact_blocking().mc, 19u);
  EXPECT_EQ(plan.compact_blocking().nc, 23u);
  EXPECT_EQ(plan.compact_blocking().kc, 29u);
}

} // namespace
