// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "heap_allocation_tracker.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/gemm/amx/gemm_amx_tile.h"
#include "ml_cpu_compute/math/gemm/float8/float8_conversion.h"
#include "ml_cpu_compute/math/gemm/gemm_bf16_dispatch.h"
#include "ml_cpu_compute/math/gemm/gemm_common.h"
#include "ml_cpu_compute/math/gemm/gemm_plan.h"
#include "ml_cpu_compute/math/gemm/vnni/integer_gemm_vnni.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/math.h"
#include "ml_cpu_compute/simd_level.h"
#include "scoped_x86_gradual_underflow.h"

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
#include "ml_cpu_compute/math/gemm/avx2/gemm_avx2_fma.h"
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
#include "ml_cpu_compute/math/gemm/avx512/gemm_avx512.h"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using test_heap::PeakAllocationBytes;

// Straightforward reference Gemm: Y = alpha * op(A) @ op(B) + beta * C.
template <typename T>
std::vector<T> ReferenceGemm(bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                             std::size_t K, T alpha, const std::vector<T> &A,
                             const std::vector<T> &B, T beta, const std::vector<T> *C) {
  std::vector<T> Y(M * N, T(0));
  for (std::size_t m = 0; m < M; ++m) {
    for (std::size_t n = 0; n < N; ++n) {
      T acc = T(0);
      for (std::size_t k = 0; k < K; ++k) {
        const T a = trans_a ? A[k * M + m] : A[m * K + k];
        const T b = trans_b ? B[n * K + k] : B[k * N + n];
        acc += a * b;
      }
      T value = alpha * acc;
      if (C != nullptr && beta != T(0)) {
        value += beta * (*C)[m * N + n];
      }
      Y[m * N + n] = value;
    }
  }
  return Y;
}

std::vector<float> RandomVector(std::size_t size, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> v(size);
  for (auto &x : v) {
    x = dist(gen);
  }
  return v;
}

std::vector<double> RandomVectorD(std::size_t size, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> dist(-2.0, 2.0);
  std::vector<double> v(size);
  for (auto &x : v) {
    x = dist(gen);
  }
  return v;
}

} // namespace

TEST(GemmFloat32, MatmulMatchesReference) {
  const std::size_t M = 5, N = 7, K = 3;
  const auto A = RandomVector(M * K, 1);
  const auto B = RandomVector(K * N, 2);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);

  std::vector<float> Y(M * N, -123.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-4f) << "i=" << i;
  }
}

TEST(GemmFloat32, AlphaBetaAndBias) {
  const std::size_t M = 4, N = 6, K = 8;
  const auto A = RandomVector(M * K, 3);
  const auto B = RandomVector(K * N, 4);
  const auto C = RandomVector(M * N, 5);
  const float alpha = 0.5f, beta = 2.0f;
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, alpha, A, B, beta, &C);

  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, alpha, A.data(), B.data(), beta, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-3f) << "i=" << i;
  }
}

TEST(GemmFloat32, WidePackingRejectsInvalidInputsBeforeAccessingBuffers) {
  const float source = 1;
  float destination = -1;
  for (std::size_t n : {1U, 15U, 17U, 31U}) {
    EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(n, 1, &source), std::invalid_argument);
    EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(n, 1, &source, &destination),
                 std::invalid_argument);
  }
  for (std::size_t k :
       {std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max() / 16}) {
    EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(16, k, &source), std::invalid_argument);
    EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(16, k, &source, &destination),
                 std::invalid_argument);
  }
  EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(16, 1, nullptr), std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(16, 1, nullptr, &destination),
               std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::detail::PackGemmWideB(16, 1, &source, nullptr),
               std::invalid_argument);
  EXPECT_FLOAT_EQ(destination, -1);
}

TEST(GemmFloat32, WidePackingAllowsEmptyMatricesWithoutBuffers) {
  EXPECT_TRUE(ml_cpu_compute::detail::PackGemmWideB(0, 512, nullptr).empty());
  EXPECT_TRUE(ml_cpu_compute::detail::PackGemmWideB(16, 0, nullptr).empty());
  EXPECT_NO_THROW(ml_cpu_compute::detail::PackGemmWideB(0, 512, nullptr, nullptr));
  EXPECT_NO_THROW(ml_cpu_compute::detail::PackGemmWideB(16, 0, nullptr, nullptr));
}

TEST(GemmFloat32, PreparedWidePanelsRejectInvalidInputsBeforeAccessingBuffers) {
  const float source = 1;
  float destination = -1;
  const auto run = [&](std::size_t m, std::size_t n, std::size_t k, const float *a, const float *b,
                       float *y, std::size_t mr) {
    ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 1, a, b, 0, nullptr, y, mr);
  };
  for (std::size_t n : {1U, 15U, 17U, 31U}) {
    EXPECT_THROW(run(1, n, 1, &source, &source, &destination, 1), std::invalid_argument);
  }
  EXPECT_THROW(run(1, 16, 1, &source, &source, &destination, 0), std::invalid_argument);
  EXPECT_THROW(run(1, 16, 1, nullptr, &source, &destination, 1), std::invalid_argument);
  EXPECT_THROW(run(1, 16, 1, &source, nullptr, &destination, 1), std::invalid_argument);
  EXPECT_THROW(run(1, 16, 1, &source, &source, nullptr, 1), std::invalid_argument);
  for (const std::size_t dimension :
       {std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max() / 16}) {
    EXPECT_THROW(run(dimension, 16, 1, &source, &source, &destination, 1), std::invalid_argument);
    EXPECT_THROW(run(1, 16, dimension, &source, &source, &destination, 1), std::invalid_argument);
  }
  EXPECT_THROW(
      run(16, 16, std::numeric_limits<std::size_t>::max() / 32, &source, &source, &destination, 1),
      std::invalid_argument);
  EXPECT_FLOAT_EQ(destination, -1);
}

TEST(GemmFloat32, PreparedWidePanelsHandleEmptyOutputsAndZeroDepth) {
  for (const auto shape : {std::array<std::size_t, 3>{0, 16, 1}, {1, 0, 1}}) {
    EXPECT_NO_THROW(ml_cpu_compute::detail::GemmWidePreparedB(
        shape[0], shape[1], shape[2], 1, nullptr, nullptr, 0, nullptr, nullptr, 1));
  }
  for (const float alpha : {1.0f, std::numeric_limits<float>::infinity()}) {
    std::vector<float> output(32, 3);
    const std::vector<float> empty;
    const auto expected = ReferenceGemm(false, false, 2, 16, 0, alpha, empty, empty, 2.0f, &output);
    ml_cpu_compute::detail::GemmWidePreparedB(2, 16, 0, alpha, nullptr, nullptr, 2, output.data(),
                                              output.data(), 3);
    for (std::size_t index = 0; index < output.size(); ++index) {
      if (std::isnan(expected[index])) {
        EXPECT_TRUE(std::isnan(output[index]));
      } else {
        EXPECT_FLOAT_EQ(output[index], expected[index]);
      }
    }
  }
  std::vector<float> output(16, -1);
  ml_cpu_compute::detail::GemmWidePreparedB(1, 16, 0, 1, nullptr, nullptr, 0, nullptr,
                                            output.data(), 1);
  EXPECT_EQ(output, std::vector<float>(16, 0));
}

TEST(GemmFloat32, PreparedWidePanelsMatchReferenceWithRowTailsAndBiasAliasing) {
  constexpr std::size_t m = 19, n = 48, k = 23;
  const auto a = RandomVector(m * k, 21);
  const auto b = RandomVector(k * n, 22);
  const auto bias = RandomVector(m * n, 23);
  const auto expected = ReferenceGemm(false, false, m, n, k, 0.75f, a, b, 0.5f, &bias);
  std::vector<float> packed(b.size());
  ml_cpu_compute::detail::PackGemmWideB(n, k, b.data(), packed.data());
  EXPECT_EQ(packed, ml_cpu_compute::detail::PackGemmWideB(n, k, b.data()));
  std::vector<float> output = bias;
  ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 0.75f, a.data(), packed.data(), 0.5f,
                                            output.data(), output.data(), 6);
  for (std::size_t index = 0; index < output.size(); ++index) {
    EXPECT_NEAR(output[index], expected[index], 1e-4f) << index;
  }

  auto special_b = b;
  special_b[0] = std::numeric_limits<float>::infinity();
  special_b[1] = std::numeric_limits<float>::quiet_NaN();
  const auto special_expected =
      ReferenceGemm(false, false, m, n, k, 0.75f, a, special_b, 0.5f, &bias);
  ml_cpu_compute::detail::PackGemmWideB(n, k, special_b.data(), packed.data());
  ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 0.75f, a.data(), packed.data(), 0.5f,
                                            bias.data(), output.data(), 6);
  for (std::size_t index = 0; index < output.size(); ++index) {
    if (std::isnan(special_expected[index])) {
      EXPECT_TRUE(std::isnan(output[index])) << index;
    } else if (std::isinf(special_expected[index])) {
      EXPECT_EQ(output[index], special_expected[index]) << index;
    } else {
      EXPECT_NEAR(output[index], special_expected[index], 1e-4f) << index;
    }
  }
}

TEST(GemmFloat32, PreparedWidePanelPairsMatchReference) {
  for (const std::size_t m : {1u, 11u, 12u, 13u, 23u, 24u, 25u}) {
    for (const std::size_t n : {16u, 32u, 48u, 80u}) {
      for (const std::size_t k : {1u, 3u, 4u, 5u, 23u}) {
        SCOPED_TRACE(::testing::Message() << "M=" << m << " N=" << n << " K=" << k);
        const auto a = RandomVector(m * k, 21);
        const auto b = RandomVector(k * n, 22);
        const auto bias = RandomVector(m * n, 23);
        const auto packed = ml_cpu_compute::detail::PackGemmWideB(n, k, b.data());
        for (const float beta : {0.0f, 0.5f, 1.0f}) {
          const auto expected = ReferenceGemm(false, false, m, n, k, 0.75f, a, b, beta, &bias);
          auto output = bias;
          ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 0.75f, a.data(), packed.data(), beta,
                                                    output.data(), output.data(), 12);
          for (std::size_t index = 0; index < output.size(); ++index) {
            EXPECT_NEAR(output[index], expected[index], 1e-4f) << "beta=" << beta << " i=" << index;
          }
        }
      }
    }
  }
}

TEST(GemmFloat32, PreparedWidePanelPairsRespectExecutorBoundaries) {
  constexpr std::size_t m = 25, n = 176, k = 2049;
  const auto a = RandomVector(m * k, 21);
  auto b = RandomVector(k * n, 22);
  b[0] = std::numeric_limits<float>::infinity();
  b[16] = std::numeric_limits<float>::quiet_NaN();
  const auto packed = ml_cpu_compute::detail::PackGemmWideB(n, k, b.data());
  const auto expected = ReferenceGemm<float>(false, false, m, n, k, 1, a, b, 0, nullptr);
  std::int64_t blocks = 0;
  ml_cpu_compute::ExecutionExecutorView executor{
      &blocks, 4,
      [](void *context, int64_t num_blocks, void *task_context,
         ml_cpu_compute::ExecutionBlockFn task) {
        *static_cast<std::int64_t *>(context) = num_blocks;
        for (int64_t block = num_blocks; block-- > 0;) {
          task(task_context, block);
        }
      }};
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);
  std::vector<float> output(m * n, std::numeric_limits<float>::quiet_NaN());
  ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 1, a.data(), packed.data(), 0, nullptr,
                                            output.data(), 12);
  EXPECT_GT(blocks, 1);
  for (std::size_t index = 0; index < output.size(); ++index) {
    if (std::isnan(expected[index])) {
      EXPECT_TRUE(std::isnan(output[index])) << index;
    } else if (std::isinf(expected[index])) {
      EXPECT_EQ(output[index], expected[index]) << index;
    } else {
      EXPECT_NEAR(output[index], expected[index], 2e-3f) << index;
    }
  }
}

namespace {

struct PreparedOutputExecutor {
  std::vector<float> &output;
  std::vector<float> previous;
  std::vector<unsigned char> writes;
  std::int64_t dispatches = 0;
  std::int64_t maximum_blocks = 0;
  // Dynamically scheduled ranges let one participant claim every range.
  bool allow_idle_blocks = false;

  explicit PreparedOutputExecutor(std::vector<float> &values)
      : output(values), previous(values), writes(values.size(), 0) {}

  static void Run(void *context, std::int64_t blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<PreparedOutputExecutor *>(context);
    ++self.dispatches;
    self.maximum_blocks = std::max(self.maximum_blocks, blocks);
    EXPECT_LE(blocks, 4);
    // Reverse order exposes assumptions about participant or panel ordering.
    for (std::int64_t block = blocks; block-- > 0;) {
      task(task_context, block);
      std::size_t changed = 0;
      for (std::size_t i = 0; i < self.output.size(); ++i) {
        if (self.output[i] != self.previous[i]) {
          EXPECT_EQ(self.writes[i], 0) << "overlapping output at " << i;
          ++self.writes[i];
          ++changed;
        }
      }
      EXPECT_TRUE(self.allow_idle_blocks || changed > 0) << "unproductive block " << block;
      self.previous = self.output;
    }
  }
};

struct CostedPreparedExecutor : PreparedOutputExecutor {
  std::int64_t planned_participants = 1;
  std::int64_t plans = 0;

  using PreparedOutputExecutor::PreparedOutputExecutor;

  static ml_cpu_compute::ExecutionParallelPlan Plan(void *context, int64_t total,
                                                    const ml_cpu_compute::ExecutionWorkCost &cost,
                                                    int64_t maximum, int64_t preferred) {
    auto &self = *static_cast<CostedPreparedExecutor *>(context);
    ++self.plans;
    EXPECT_GT(total, 1);
    EXPECT_GT(cost.bytes_read, 0);
    EXPECT_GE(maximum, self.planned_participants);
    EXPECT_EQ(preferred, 0);
    return {1, self.planned_participants};
  }
};

} // namespace

TEST(GemmFloat32, PreparedDecodeUsesExecutorCostPlan) {
  namespace gemm = ml_cpu_compute::detail;
  constexpr std::size_t n = 4099, k = 192;
  if (!gemm::HasGemmPreparedBRowFloat32(n, k)) {
    GTEST_SKIP() << "Requires AVX2/FMA prepared decode";
  }
  const std::vector<float> a(k, 0.5f), b(k * n, 0.25f);
  std::vector<float> packed(gemm::GemmPreparedBElements<float>(n, k));
  gemm::PackGemmPreparedB(false, n, k, b.data(), packed.data());
  for (const std::int64_t participants : {1, 2}) {
    SCOPED_TRACE(participants);
    std::vector<float> output(n, std::numeric_limits<float>::infinity());
    CostedPreparedExecutor executor(output);
    executor.planned_participants = participants;
    executor.allow_idle_blocks = true;
    const ml_cpu_compute::ExecutionExecutorView view{
        &executor, 4,
        [](void *context, int64_t blocks, void *task, ml_cpu_compute::ExecutionBlockFn fn) {
          PreparedOutputExecutor::Run(
              static_cast<PreparedOutputExecutor *>(static_cast<CostedPreparedExecutor *>(context)),
              blocks, task, fn);
        },
        &CostedPreparedExecutor::Plan};
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    gemm::GemmPreparedB(1, n, k, 1, a.data(), packed.data(), {}, output.data(), nullptr);
    EXPECT_EQ(executor.plans, 1);
    EXPECT_EQ(executor.maximum_blocks, participants > 1 ? participants : 0);
    EXPECT_EQ(output, std::vector<float>(n, k * 0.125f));
  }
}

TEST(GemmFloat32, PreparedWideSchedulingReusesOnlyPackedWeightsAcrossRows) {
  constexpr std::size_t k = 512;
  for (const std::size_t n : {8192u, 8208u}) {
    // Destroy the original before testing decode, prefill, and flattened batches.
    const auto packed = [&] {
      const std::vector<float> source(k * n, 1);
      return ml_cpu_compute::detail::PackGemmWideB(n, k, source.data());
    }();
    for (const std::size_t m : {1u, 4u, 12u, 128u, 513u}) {
      SCOPED_TRACE(::testing::Message() << "M=" << m << " N=" << n);
      const std::vector<float> a(m * k, 1);
      std::vector<float> output(m * n, 1);
      PreparedOutputExecutor executor(output);
      ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &PreparedOutputExecutor::Run};
      ml_cpu_compute::ExecutionExecutorScope scope(&view);
      // Aliased beta makes repeated writes observable, even with identical tiles.
      ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 1, a.data(), packed.data(), 1,
                                                output.data(), output.data(), 12);
      EXPECT_EQ(executor.dispatches, 1);
      EXPECT_GT(executor.maximum_blocks, 1);
      for (std::size_t i = 0; i < output.size(); ++i) {
        ASSERT_EQ(executor.writes[i], 1) << i;
        ASSERT_FLOAT_EQ(output[i], k + 1) << i;
      }
    }
  }
}

TEST(GemmFloat32, PreparedWideSmallWorkStaysSerial) {
  constexpr std::size_t m = 1, n = 48, k = 8;
  const std::vector<float> a(m * k, 1), b(k * n, 1);
  const auto packed = ml_cpu_compute::detail::PackGemmWideB(n, k, b.data());
  std::vector<float> output(m * n, 1);
  PreparedOutputExecutor executor(output);
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &PreparedOutputExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 1, a.data(), packed.data(), 1, output.data(),
                                            output.data(), 12);
  EXPECT_EQ(executor.dispatches, 0);
  for (float value : output) {
    EXPECT_FLOAT_EQ(value, k + 1);
  }
}

TEST(GemmFloat32, PreparedWideSchedulingSuppressesNestedSubmission) {
  constexpr std::size_t m = 25, n = 176, k = 2049;
  const std::vector<float> a(m * k, 1), b(k * n, 1);
  const auto packed = ml_cpu_compute::detail::PackGemmWideB(n, k, b.data());
  std::vector<float> output(2 * m * n, 1);
  PreparedOutputExecutor executor(output);
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &PreparedOutputExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  ml_cpu_compute::ExecuteRanges(2, ml_cpu_compute::ExecutionSchedule{2, 1, 2},
                                [&](std::int64_t begin, std::int64_t end) {
                                  for (auto batch = begin; batch < end; ++batch) {
                                    float *y = output.data() + batch * m * n;
                                    ml_cpu_compute::detail::GemmWidePreparedB(
                                        m, n, k, 1, a.data(), packed.data(), 1, y, y, 12);
                                  }
                                });
  EXPECT_EQ(executor.dispatches, 1);
  EXPECT_EQ(executor.maximum_blocks, 2);
  for (float value : output) {
    EXPECT_FLOAT_EQ(value, k + 1);
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
TEST(GemmFloat32, Avx512PreparedPanelPairPreservesColumnBiasInRowTail) {
  if (ml_cpu_compute::EffectiveGemmSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is unavailable.";
  }
  constexpr std::size_t m = 13, n = 32, k = 7;
  const auto a = RandomVector(m * k, 21);
  const auto b = RandomVector(k * n, 22);
  const auto bias = RandomVector(m, 23);
  const auto packed = ml_cpu_compute::detail::PackGemmWideB(n, k, b.data());
  std::vector<float> broadcast_bias(m * n), output(m * n);
  for (std::size_t row = 0; row < m; ++row) {
    std::fill_n(broadcast_bias.data() + row * n, n, bias[row]);
  }
  const auto expected = ReferenceGemm(false, false, m, n, k, 0.75f, a, b, 0.5f, &broadcast_bias);
  ml_cpu_compute::GemmMicroTile_AVX512_F32_Paired16(
      m, k, 0.75f, 0.5f, packed.data(), bias.data(), 1, output.data(), n,
      ml_cpu_compute::GemmAccumMode::kInitColumnBias, a.data());
  for (std::size_t index = 0; index < output.size(); ++index) {
    EXPECT_NEAR(output[index], expected[index], 1e-4f) << index;
  }
}
#endif

TEST(GemmFloat32, TypedEpilogueCombinesBroadcastResidualAndRelu) {
  const std::size_t M = 2, N = 3, K = 2;
  const std::vector<float> A = {1, -2, -3, 4};
  const std::vector<float> B = {1, 2, 3, 4, 5, 6};
  const std::vector<float> bias = {1, 2, 3};
  const std::vector<float> residual = {-1, 2};
  std::vector<float> Y(M * N);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kRow;
  epilogue.beta = 2.0f;
  epilogue.residual = residual.data();
  epilogue.residual_layout = ml_cpu_compute::GemmBroadcast::kColumn;
  epilogue.residual_scale = 3.0f;
  epilogue.activation = ml_cpu_compute::GemmActivation::kRelu;

  ml_cpu_compute::GemmFloat32WithEpilogue(false, false, M, N, K, 1.0f, A.data(), B.data(), epilogue,
                                          Y.data());

  const std::vector<float> expected = {0, 0, 0, 21, 24, 27};
  EXPECT_EQ(Y, expected);
}

TEST(GemmFloat32, TypedEpilogueCombinesPostOpsAndFloat16Conversion) {
  const std::size_t M = 2, N = 3, K = 2;
  const std::vector<float> A = {1, -2, -3, 4};
  const std::vector<float> B = {1, 2, 3, 4, 5, 6};
  const std::vector<float> bias = {1, 2, 3};
  const std::vector<float> residual = {-1, 2};
  std::vector<float> workspace(M * N);
  std::vector<std::uint16_t> output(M * N);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kRow;
  epilogue.beta = 2.0f;
  epilogue.residual = residual.data();
  epilogue.residual_layout = ml_cpu_compute::GemmBroadcast::kColumn;
  epilogue.residual_scale = 3.0f;
  epilogue.activation = ml_cpu_compute::GemmActivation::kRelu;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = output.data();

  ml_cpu_compute::GemmFloat32WithEpilogue(false, false, M, N, K, 1.0f, A.data(), B.data(), epilogue,
                                          workspace.data());

  const std::vector<std::uint16_t> expected = {0x0000, 0x0000, 0x0000, 0x4d40, 0x4e00, 0x4ec0};
  EXPECT_EQ(output, expected);
}

TEST(GemmFloat64, TypedEpilogueSupportsScalarBias) {
  const std::vector<double> A = {1, 2, 3, 4};
  const std::vector<double> B = {1, 0, 0, 1};
  const double bias = 2.5;
  std::vector<double> Y(4);
  ml_cpu_compute::GemmEpilogue<double> epilogue;
  epilogue.bias = &bias;
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kScalar;
  epilogue.beta = 2.0;

  ml_cpu_compute::GemmFloat64WithEpilogue(false, false, 2, 2, 2, 1.0, A.data(), B.data(), epilogue,
                                          Y.data());

  const std::vector<double> expected = {6, 7, 8, 9};
  EXPECT_EQ(Y, expected);
}

TEST(GemmFloat32, UnitScalesWithBiasAcrossChunks) {
  const std::size_t M = 7, N = 19, K = 300;
  const auto A = RandomVector(M * K, 91);
  const auto B = RandomVector(K * N, 92);
  const auto C = RandomVector(M * N, 93);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 1.0f, &C);
  std::vector<float> Y(M * N, 0.0f);

  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 1.0f, C.data(),
                              Y.data());

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, TransposeVariants) {
  // These dimensions force the general path even with 16-lane AVX-512.
  const std::size_t M = 8, N = 17, K = 40;
  for (int ta = 0; ta < 2; ++ta) {
    for (int tb = 0; tb < 2; ++tb) {
      const bool trans_a = ta != 0;
      const bool trans_b = tb != 0;
      const auto A = RandomVector((trans_a ? K * M : M * K), 10 + ta * 2 + tb);
      const auto B = RandomVector((trans_b ? N * K : K * N), 20 + ta * 2 + tb);
      const auto expected =
          ReferenceGemm<float>(trans_a, trans_b, M, N, K, 1.0f, A, B, 0.0f, nullptr);
      std::vector<float> Y(M * N, 0.0f);
      ml_cpu_compute::GemmFloat32(trans_a, trans_b, M, N, K, 1.0f, A.data(), B.data(), 0.0f,
                                  nullptr, Y.data());
      for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_NEAR(Y[i], expected[i], 2e-3f)
            << "trans_a=" << trans_a << " trans_b=" << trans_b << " i=" << i;
      }
    }
  }
}

TEST(GemmFloat32, SpecializedRowVariantsMatchReference) {
  const std::size_t N = 19, K = 40;
  for (std::size_t M = 1; M <= 4; ++M) {
    const auto A = RandomVector(M * K, static_cast<unsigned>(80 + M));
    const auto B = RandomVector(K * N, static_cast<unsigned>(90 + M));
    const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);
    std::vector<float> Y(M * N, 0.0f);

    ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                                Y.data());

    for (std::size_t i = 0; i < M * N; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 2e-3f) << "M=" << M << " i=" << i;
    }
  }
}

TEST(GemmFloat32, BetaZeroIgnoresBias) {
  const std::size_t M = 3, N = 3, K = 3;
  const auto A = RandomVector(M * K, 6);
  const auto B = RandomVector(K * N, 7);
  // C is deliberately garbage; beta == 0 must ignore it entirely.
  std::vector<float> C(M * N, std::numeric_limits<float>::quiet_NaN());
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-4f) << "i=" << i;
  }
}

TEST(GemmFloat32, LargeMatrixParallel) {
  const std::size_t M = 128, N = 96, K = 64;
  const auto A = RandomVector(M * K, 11);
  const auto B = RandomVector(K * N, 12);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-2f) << "i=" << i;
  }
}

// Dimensions larger than the internal cache tiles (kGemmTileN=256, kGemmTileM=64)
// so the output is split across several column panels and row blocks. This is a
// regression test for a bug where the micro-kernels ignored the column-panel
// offset ``n0`` when writing ``Y``, corrupting every panel past the first.
TEST(GemmFloat32, MultiPanelExceedsTiles) {
  const std::size_t M = 130, N = 300, K = 40;
  const auto A = RandomVector(M * K, 21);
  const auto B = RandomVector(K * N, 22);
  const auto C = RandomVector(M * N, 23);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.75f, A, B, 1.5f, &C);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 0.75f, A.data(), B.data(), 1.5f, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, PlannedGridCoversRowAndColumnPanels) {
  const std::size_t M = 70, N = 100, K = 130;
  const auto A = RandomVector(M * K, 31);
  const auto B = RandomVector(K * N, 32);
  const auto C = RandomVector(M * N, 33);
  const auto expected = ReferenceGemm<float>(false, true, M, N, K, 0.75f, A, B, 1.25f, &C);
  std::vector<float> Y(M * N);
  const ml_cpu_compute::GemmBlocking blocking{32, 48, 64, 4, 16};

  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      false, true, M, N, K, 0.75f, A.data(), B.data(), 1.25f, C.data(), Y.data(), &blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, FusedPackingMatchesTransposedBAndBias) {
  constexpr std::size_t M = 12;
  constexpr std::size_t N = 2048;
  constexpr std::size_t K = 64;
  const auto A = RandomVector(M * K, 34);
  const auto B = RandomVector(N * K, 35);
  const auto C = RandomVector(M * N, 36);
  const auto expected = ReferenceGemm<float>(false, true, M, N, K, 0.75f, A, B, 1.25f, &C);
  std::vector<float> Y(M * N);
  const ml_cpu_compute::GemmBlocking blocking{6, 1024, 64, 6, 16};
  ml_cpu_compute::ExecutionExecutorView executor{
      nullptr, 32,
      [](void *, int64_t num_blocks, void *task_context, ml_cpu_compute::ExecutionBlockFn task) {
        for (int64_t block = 0; block < num_blocks; ++block) {
          task(task_context, block);
        }
      }};
  ml_cpu_compute::ExecutionExecutorScope scope(&executor);

  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      false, true, M, N, K, 0.75f, A.data(), B.data(), 1.25f, C.data(), Y.data(), &blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
}

// Forces the six-row register tile that the AMD Zen AVX2+FMA profile selects
// (Roadmap PR06.5) so the mr == 6 micro-kernel path is exercised for
// correctness, including a row tail (M not a multiple of six) and a column tail.
TEST(GemmFloat32, PlannedSixRowRegisterTileMatchesReference) {
  const std::size_t M = 41, N = 53, K = 130;
  const auto A = RandomVector(M * K, 61);
  const auto B = RandomVector(K * N, 62);
  const auto C = RandomVector(M * N, 63);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.75f, A, B, 1.25f, &C);
  std::vector<float> Y(M * N);
  const ml_cpu_compute::GemmBlocking blocking{24, 48, 64, 6, 16};

  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      false, false, M, N, K, 0.75f, A.data(), B.data(), 1.25f, C.data(), Y.data(), &blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, PlannedTwentyFourRowRegisterTileMatchesReference) {
  const std::size_t M = 40, N = 37, K = 45;
  const auto A = RandomVector(M * K, 64);
  const auto B = RandomVector(K * N, 65);
  const auto C = RandomVector(M * N, 66);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.75f, A, B, 1.25f, &C);
  std::vector<float> Y(M * N);
  const ml_cpu_compute::GemmBlocking blocking{48, 48, 64, 24, 16};

  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      false, false, M, N, K, 0.75f, A.data(), B.data(), 1.25f, C.data(), Y.data(), &blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
}

// The tile loops walk one packed column micro-panel at a time, so a column
// panel wider than that micro-panel is split into several contiguous slices
// with a narrower trailing one. This covers those slices together with a
// trailing column panel, a row tail, several k chunks, and a transposed B.
TEST(GemmFloat32, PlannedColumnMicroPanelsCoverPartialSlices) {
  const std::size_t M = 41, N = 100, K = 70;
  const auto A = RandomVector(M * K, 71);
  const auto B = RandomVector(K * N, 72);
  const auto C = RandomVector(M * N, 73);
  const auto expected = ReferenceGemm<float>(false, true, M, N, K, 0.75f, A, B, 1.25f, &C);
  std::vector<float> Y(M * N);
  const ml_cpu_compute::GemmBlocking blocking{24, 96, 32, 6, 16};

  ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      false, true, M, N, K, 0.75f, A.data(), B.data(), 1.25f, C.data(), Y.data(), &blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
}

// K larger than the internal K-blocking chunk (kGemmTileK=256) so the k
// reduction is split across several chunks that must be accumulated together
// (GemmAccumMode::kAccumulate) instead of each overwriting Y. Also exercises
// transpose_a/transpose_b together with a k-chunk boundary that does not align
// with kMR-sized row groups.
TEST(GemmFloat32, LargeKSpansMultipleChunks) {
  const std::size_t M = 5, N = 7, K = 600;
  const auto A = RandomVector(M * K, 41);
  const auto B = RandomVector(K * N, 42);
  const auto C = RandomVector(M * N, 43);
  const float alpha = 1.25f, beta = 0.5f;
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, alpha, A, B, beta, &C);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, alpha, A.data(), B.data(), beta, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, SplitKMatchesReference) {
  const std::size_t M = 2, N = 2, K = 4096;
  const auto A = RandomVector(M * K, 51);
  const auto B = RandomVector(K * N, 52);
  const auto C = RandomVector(M * N, 53);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.75f, A, B, 0.5f, &C);
  std::vector<float> Y(M * N, 0.0f);

  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 0.75f, A.data(), B.data(), 0.5f, C.data(),
                              Y.data());

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 5e-3f) << "i=" << i;
  }
}

TEST(GemmFloat32, SplitKSupportsTransposedInputs) {
  const std::size_t M = 2, N = 2, K = 4096;
  const auto A = RandomVector(K * M, 54);
  const auto B = RandomVector(N * K, 55);
  const auto expected = ReferenceGemm<float>(true, true, M, N, K, 1.0f, A, B, 0.0f, nullptr);
  std::vector<float> Y(M * N);

  ml_cpu_compute::GemmFloat32(true, true, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                              Y.data());

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-2f) << "i=" << i;
  }
}

// M much smaller than N: with the flattened (row block, column panel) task
// list this shape still spans multiple column panels, exercising the case
// that motivated splitting the parallel work across N and not only M.
TEST(GemmFloat32, SkinnyMWideNMultipleColumnPanels) {
  const std::size_t M = 2, N = 1000, K = 33;
  const auto A = RandomVector(M * K, 44);
  const auto B = RandomVector(K * N, 45);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, SkinnyMSingleRowRegisterPanelsMatchReference) {
  constexpr std::size_t M = 1;
  constexpr std::size_t N = 512;
  constexpr std::size_t K = 73;
  const auto A = RandomVector(M * K, 46);
  const auto B = RandomVector(K * N, 47);
  const auto C = RandomVector(M * N, 48);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.75f, A, B, 1.25f, &C);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 0.75f, A.data(), B.data(), 1.25f, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-2f) << "i=" << i;
  }
}

TEST(GemmFloat32, SkinnyMSingleRowDepthAndColumnTails) {
  for (const std::size_t N : {63, 64, 65, 127, 128, 129, 255, 256, 257, 514}) {
    for (const std::size_t K : {63, 64, 65, 129}) {
      const auto a = RandomVector(K, 941);
      const auto b = RandomVector(K * N, 942);
      const auto c = RandomVector(N, 943);
      for (const bool trans_a : {false, true}) {
        for (const bool alias_bias : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << N << "," << K << "," << trans_a << "," << alias_bias);
          const auto expected =
              ReferenceGemm<float>(trans_a, false, 1, N, K, -0.75f, a, b, 1.25f, &c);
          auto y = c;
          ml_cpu_compute::GemmFloat32(trans_a, false, 1, N, K, -0.75f, a.data(), b.data(), 1.25f,
                                      alias_bias ? y.data() : c.data(), y.data());
          for (std::size_t n = 0; n < N; ++n) {
            EXPECT_NEAR(y[n], expected[n], 2e-4f) << n;
          }
        }
      }
    }
  }
}

TEST(GemmFloat32, SkinnyMSingleRowSpecialValuesAndEmptyDepth) {
  constexpr std::size_t N = 73, K = 129;
  std::vector<float> a(K, 1.0f), b(K * N, 1.0f), y(N);
  b[0] = std::numeric_limits<float>::infinity();
  b[64 * N + 1] = -std::numeric_limits<float>::infinity();
  b[128 * N + 2] = std::numeric_limits<float>::quiet_NaN();
  for (const float alpha : {1.0f, 0.0f}) {
    ml_cpu_compute::GemmFloat32(false, false, 1, N, K, alpha, a.data(), b.data(), 0.0f, nullptr,
                                y.data());
    if (alpha == 0.0f) {
      EXPECT_TRUE(std::isnan(y[0]));
      EXPECT_TRUE(std::isnan(y[1]));
    } else {
      EXPECT_EQ(y[0], std::numeric_limits<float>::infinity());
      EXPECT_EQ(y[1], -std::numeric_limits<float>::infinity());
    }
    EXPECT_TRUE(std::isnan(y[2]));
    EXPECT_EQ(y.back(), alpha * K);
  }
  ml_cpu_compute::GemmFloat32(false, false, 1, N, 0, 1.0f, nullptr, nullptr, 0.0f, nullptr,
                              y.data());
  for (const float value : y) {
    EXPECT_EQ(value, 0.0f);
  }
}

// A single output column (N == 1) with many rows and a long reduction hits the
// skinny-N path, whose unit-stride dot product carries sixteen partial sums for
// full-width AVX. K == 1000 is not a multiple of that unroll, so the scalar tail
// must finish the reduction exactly for every transpose layout and with bias.
TEST(GemmFloat32, SkinnyNColumnVectorLongKTail) {
  const std::size_t M = 200, N = 1, K = 1000;
  for (const bool trans_a : {false, true}) {
    for (const bool trans_b : {false, true}) {
      const auto A = RandomVector(M * K, 61);
      const auto B = RandomVector(K * N, 62);
      const auto C = RandomVector(M * N, 63);
      const auto expected = ReferenceGemm<float>(trans_a, trans_b, M, N, K, 0.75f, A, B, 1.5f, &C);
      std::vector<float> Y(M * N, 0.0f);
      ml_cpu_compute::GemmFloat32(trans_a, trans_b, M, N, K, 0.75f, A.data(), B.data(), 1.5f,
                                  C.data(), Y.data());
      for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_NEAR(Y[i], expected[i], 1e-2f)
            << "trans_a=" << trans_a << " trans_b=" << trans_b << " i=" << i;
      }
    }
  }
}

TEST(GemmFloat32, EmptyKGivesBiasOnly) {
  const std::size_t M = 3, N = 4, K = 0;
  const auto C = RandomVector(M * N, 8);
  std::vector<float> Y(M * N, 7.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, nullptr, nullptr, 3.0f, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], 3.0f * C[i], 1e-5f) << "i=" << i;
  }
}

TEST(GemmFloat32, SkinnyNStridedReductionTailsAndFallbacks) {
  constexpr std::size_t M = 7;
  for (std::size_t N = 1; N <= 9; ++N) {
    for (std::size_t K : {31, 32, 33, 47, 48, 49}) {
      const auto A = RandomVector(M * K, 71);
      const auto B = RandomVector(K * N, 72);
      const auto C = RandomVector(M * N, 73);
      for (bool trans_a : {false, true}) {
        for (bool trans_b : {false, true}) {
          const auto expected =
              ReferenceGemm<float>(trans_a, trans_b, M, N, K, 0.75f, A, B, -0.5f, &C);
          auto Y = C;
          ml_cpu_compute::GemmFloat32(trans_a, trans_b, M, N, K, 0.75f, A.data(), B.data(), -0.5f,
                                      Y.data(), Y.data());
          for (std::size_t i = 0; i < Y.size(); ++i) {
            EXPECT_NEAR(Y[i], expected[i], 1e-4f)
                << "N=" << N << " K=" << K << " trans_a=" << trans_a << " trans_b=" << trans_b;
          }
        }
      }
    }
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
TEST(GemmFloat32, Avx512SkinnyMRegisterPanelsMatchReference) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  constexpr std::size_t K = 67;
  for (const std::size_t N : {64u, 128u}) {
    const auto A = RandomVector(K, 76 + static_cast<std::uint32_t>(N));
    const auto B = RandomVector(K * N, 77 + static_cast<std::uint32_t>(N));
    const auto C = RandomVector(N, 78 + static_cast<std::uint32_t>(N));
    const auto expected = ReferenceGemm<float>(false, false, 1, N, K, 0.75f, A, B, -0.5f, &C);
    std::vector<float> Y(N);
    if (N == 64) {
      ml_cpu_compute::GemmSkinnyM1Routine64_AVX512_F32(K, 0.75f, A.data(), B.data(), N, -0.5f,
                                                       C.data(), Y.data(), 0);
    } else {
      ml_cpu_compute::GemmSkinnyM1Routine128_AVX512_F32(K, 0.75f, A.data(), B.data(), N, -0.5f,
                                                        C.data(), Y.data(), 0);
    }
    for (std::size_t i = 0; i < N; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-4f) << "N=" << N << " i=" << i;
    }
  }
}

TEST(GemmFloat32, Avx512SkinnyNColumnRangeMatchesReference) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  constexpr std::size_t M = 5;
  constexpr std::size_t K = 70;
  const auto A = RandomVector(M * K, 79);
  const auto B = RandomVector(K, 80);
  const auto C = RandomVector(M, 81);
  const auto expected = ReferenceGemm<float>(false, false, M, 1, K, 0.75f, A, B, -0.5f, &C);
  std::vector<float> Y(M, 123.0f);
  ml_cpu_compute::GemmSkinnyN1Range_AVX512_F32(K, 0.75f, A.data(), B.data(), -0.5f, C.data(),
                                               Y.data(), 1, 4);
  EXPECT_EQ(Y.front(), 123.0f);
  EXPECT_EQ(Y.back(), 123.0f);
  for (std::size_t i = 1; i < 4; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-4f) << "i=" << i;
  }
}

TEST(GemmFloat64, Avx512SkinnyNColumnRangeMatchesReference) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  constexpr std::size_t M = 7;
  for (std::size_t K = 256; K < 272; ++K) {
    SCOPED_TRACE(K);
    const auto A = RandomVectorD(M * K, 79);
    const auto B = RandomVectorD(K, 80);
    auto Y = RandomVectorD(M, 81);
    const auto expected = ReferenceGemm(false, false, M, 1, K, 0.75, A, B, -0.5, &Y);
    const double first = Y.front(), last = Y.back();
    ml_cpu_compute::GemmSkinnyN1Range_AVX512_F64(K, 0.75, A.data(), B.data(), -0.5, Y.data(),
                                                 Y.data(), 1, M - 1);
    EXPECT_EQ(Y.front(), first);
    EXPECT_EQ(Y.back(), last);
    for (std::size_t i = 1; i < M - 1; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-12) << "row=" << i;
    }
  }
}

TEST(GemmFloat64, Avx512SkinnyNPreservesRoundingAndIgnoresZeroScaledBias) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  constexpr std::size_t M = 5, K = 257;
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::vector<double> A(M * K), B(K, 1.0);
  std::vector<double> Y(M, std::numeric_limits<double>::quiet_NaN());
  A[0] = -1.0;
  A[16] = 1.0 + 0x1p-27;
  B[16] = 1.0 - 0x1p-27;
  A[K] = 0x1p54;
  A[K + 1] = 1.0;
  A[K + 2] = -0x1p54;
  A[2 * K] = inf;
  A[3 * K] = inf;
  A[3 * K + 1] = -inf;
  A.back() = 3.0;

  ml_cpu_compute::GemmSkinnyN1Range_AVX512_F64(K, 1.0, A.data(), B.data(), -0.0, Y.data(), Y.data(),
                                               0, M);
  EXPECT_EQ(Y[0], 0.0);
  EXPECT_EQ(Y[1], 0.0);
  EXPECT_EQ(Y[2], inf);
  EXPECT_TRUE(std::isnan(Y[3]));
  EXPECT_EQ(Y[4], 3.0);
}

namespace {

void CheckAvx512RegisterTiles(std::size_t M, std::size_t N, std::size_t K, bool strided_a,
                              bool alias_bias) {
  using ml_cpu_compute::GemmAccumMode;
  SCOPED_TRACE(::testing::Message() << "M=" << M << " N=" << N << " K=" << K
                                    << " strided_a=" << strided_a << " alias_bias=" << alias_bias);
  const std::size_t a_stride = K + (strided_a ? 5 : 0);
  const std::size_t b_stride = N + 5;
  const std::size_t y_stride = N + 7;
  const std::size_t c_stride = alias_bias ? y_stride : N + 9;
  const auto a_storage = RandomVector(M * a_stride + 1, 401);
  const auto b_storage = RandomVector(K * b_stride + 1, 402);
  const auto c_storage = RandomVector(M * c_stride + 1, 403);
  std::vector<float> a(M * K), b(K * N);
  for (std::size_t row = 0; row < M; ++row) {
    std::copy_n(a_storage.data() + 1 + row * a_stride, K, a.data() + row * K);
  }
  for (std::size_t row = 0; row < K; ++row) {
    std::copy_n(b_storage.data() + 2 + row * b_stride, N, b.data() + row * N);
  }
  for (const auto mode : {GemmAccumMode::kInitZero, GemmAccumMode::kInitBias,
                          GemmAccumMode::kInitColumnBias, GemmAccumMode::kAccumulate}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto output = RandomVector(M * y_stride + 2, 404);
    const auto initial = output;
    const float *c = alias_bias ? output.data() + 1 : c_storage.data() + 1;
    std::vector<float> bias(M * N);
    for (std::size_t row = 0; row < M; ++row) {
      for (std::size_t column = 0; column < N; ++column) {
        bias[row * N + column] =
            mode == GemmAccumMode::kAccumulate
                ? initial[1 + row * y_stride + 1 + column]
                : c[row * c_stride + (mode == GemmAccumMode::kInitColumnBias ? 0 : 1 + column)];
      }
    }
    const auto expected = ReferenceGemm(false, false, M, N, K, 0.75f, a, b,
                                        mode == GemmAccumMode::kInitZero     ? 0.0f
                                        : mode == GemmAccumMode::kAccumulate ? 1.0f
                                                                             : -0.5f,
                                        &bias);
    if (strided_a) {
      ml_cpu_compute::GemmMicroTile_AVX512_F32_StridedA(
          M, N, K, 0.75f, -0.5f, b_storage.data() + 1, b_stride, c, c_stride, output.data() + 1,
          y_stride, 1, mode, a_storage.data() + 1, a_stride);
    } else {
      ml_cpu_compute::GemmMicroTile_AVX512_F32(M, N, K, 0.75f, -0.5f, b_storage.data() + 1,
                                               b_stride, c, c_stride, output.data() + 1, y_stride,
                                               1, mode, a_storage.data() + 1);
    }
    EXPECT_EQ(output.front(), initial.front());
    EXPECT_EQ(output.back(), initial.back());
    for (std::size_t row = 0; row < M; ++row) {
      for (std::size_t column = 0; column < y_stride; ++column) {
        const auto index = 1 + row * y_stride + column;
        if (column >= 1 && column < N + 1) {
          EXPECT_NEAR(output[index], expected[row * N + column - 1], 5e-4f)
              << "row=" << row << " column=" << column;
        } else {
          EXPECT_EQ(output[index], initial[index]) << "row=" << row << " column=" << column;
        }
      }
    }
  }
}

} // namespace

TEST(GemmFloat32, Avx512RegisterTilesPreserveModesAndColumnTails) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  for (const std::size_t N : {31, 32, 33, 47, 63, 64, 65, 95, 96, 97, 127, 128, 129}) {
    for (const std::size_t K : {0, 1, 7, 128, 129}) {
      for (const bool strided_a : {false, true}) {
        CheckAvx512RegisterTiles(12, N, K, strided_a, false);
      }
    }
  }
}

TEST(GemmFloat32, Avx512RegisterTilesPreserveAliasingAndRowTails) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  for (const std::size_t M : {13, 23}) {
    for (const std::size_t N : {33, 65, 129}) {
      for (const bool strided_a : {false, true}) {
        CheckAvx512RegisterTiles(M, N, 17, strided_a, true);
      }
    }
  }
}

TEST(GemmFloat32, Avx512RegisterTilesPreserveNonfiniteValues) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "AVX-512 is required";
  }
  using ml_cpu_compute::GemmAccumMode;
  constexpr std::size_t M = 12, N = 65;
  const std::array<float, 7> values{std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::denorm_min(),
                                    0.0f,
                                    -0.0f,
                                    1.25f};
  const std::vector<float> a(M, 1.0f), bias(M * N, 1.0f);
  std::vector<float> b(N);
  for (std::size_t column = 0; column < N; ++column) {
    b[column] = values[column % values.size()];
  }
  for (const auto mode : {GemmAccumMode::kInitZero, GemmAccumMode::kInitBias,
                          GemmAccumMode::kInitColumnBias, GemmAccumMode::kAccumulate}) {
    const auto expected = ReferenceGemm(false, false, M, N, 1, 0.75f, a, b,
                                        mode == GemmAccumMode::kInitZero     ? 0.0f
                                        : mode == GemmAccumMode::kAccumulate ? 1.0f
                                                                             : -0.5f,
                                        &bias);
    std::vector<float> output(M * N, 1.0f);
    ml_cpu_compute::GemmMicroTile_AVX512_F32(M, N, 1, 0.75f, -0.5f, b.data(), N, bias.data(), N,
                                             output.data(), N, 0, mode, a.data());
    for (std::size_t index = 0; index < output.size(); ++index) {
      if (std::isnan(expected[index])) {
        EXPECT_TRUE(std::isnan(output[index])) << "index=" << index;
      } else {
        EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
      }
    }
  }
}
#endif

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(GemmFloat32, Avx2SkinnyMShortDepthAndRangeTails) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  for (const std::size_t N : {63, 64, 65, 129, 1031}) {
    for (const std::size_t K : {1, 3, 4, 5, 31, 32, 33}) {
      const auto A = RandomVector(K, 171);
      const auto B = RandomVector(K * N, 172);
      const auto C = RandomVector(N, 173);
      const auto expected = ReferenceGemm<float>(false, false, 1, N, K, 0.75f, A, B, -0.5f, &C);
      std::vector<float> Y(N, 123.0f);
      ml_cpu_compute::GemmSkinnyM1Range_AVX2_F32(N, K, 0.75f, A.data(), B.data(), -0.5f, C.data(),
                                                 Y.data(), 3, N - 1);
      for (std::size_t n = 0; n < N; ++n) {
        EXPECT_NEAR(Y[n], n < 3 || n == N - 1 ? 123.0f : expected[n], 1e-4f)
            << "N=" << N << " K=" << K << " n=" << n;
      }
    }
  }
}

TEST(GemmFloat32, Avx2FullTilesAllRowsAndAccumulationModes) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  using ml_cpu_compute::GemmAccumMode;
  for (std::size_t M = 1; M <= 6; ++M) {
    for (std::size_t N : {15, 16, 17, 31, 32, 47}) {
      for (std::size_t K : {0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 127, 128, 129, 511, 512, 513}) {
        SCOPED_TRACE(::testing::Message() << "M=" << M << " N=" << N << " K=" << K);
        const std::size_t stride = N + 2;
        const auto A = RandomVector(M * K, 176);
        const auto B = RandomVector(K * stride, 177);
        const auto C = RandomVector(M * stride, 178);
        for (auto mode : {GemmAccumMode::kInitZero, GemmAccumMode::kInitBias,
                          GemmAccumMode::kInitColumnBias, GemmAccumMode::kAccumulate}) {
          std::vector<float> Y(M * stride, 123.0f);
          ml_cpu_compute::GemmMicroTile_AVX2FMA_F32(M, N, K, 0.75f, -0.5f, B.data(), stride,
                                                    C.data(), stride, Y.data(), stride, 1, mode,
                                                    A.data());
          for (std::size_t m = 0; m < M; ++m) {
            EXPECT_EQ(Y[m * stride], 123.0f);
            EXPECT_EQ(Y[m * stride + N + 1], 123.0f);
            for (std::size_t n = 0; n < N; ++n) {
              float expected = 0;
              for (std::size_t k = 0; k < K; ++k) {
                expected += A[m * K + k] * B[k * stride + n + 1];
              }
              expected *= 0.75f;
              if (mode == GemmAccumMode::kInitBias) {
                expected -= 0.5f * C[m * stride + n + 1];
              } else if (mode == GemmAccumMode::kInitColumnBias) {
                expected -= 0.5f * C[m * stride];
              } else if (mode == GemmAccumMode::kAccumulate) {
                expected += 123.0f;
              }
              EXPECT_NEAR(Y[m * stride + n + 1], expected, 5e-4f);
            }
          }
        }
      }
    }
  }
}

TEST(GemmFloat32, Avx2SkinnyNColumnRangeTailsAndBias) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  for (const std::size_t M : {5, 6, 9, 10}) {
    for (const std::size_t K : {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
      const auto A = RandomVector(M * K, static_cast<std::uint32_t>(K));
      const auto B = RandomVector(K, static_cast<std::uint32_t>(K + 100));
      const auto C = RandomVector(M, static_cast<std::uint32_t>(K + 200));
      const auto expected = ReferenceGemm<float>(false, false, M, 1, K, 0.75f, A, B, -0.5f, &C);
      std::vector<float> Y(M, 123.0f);
      ml_cpu_compute::GemmSkinnyN1Range_AVX2_F32(K, 0.75f, A.data(), B.data(), -0.5f, C.data(),
                                                 Y.data(), 1, M - 1);
      EXPECT_EQ(Y.front(), 123.0f);
      EXPECT_EQ(Y.back(), 123.0f);
      for (std::size_t i = 1; i < M - 1; ++i) {
        EXPECT_NEAR(Y[i], expected[i], 1e-4f) << "K=" << K << " i=" << i;
      }
    }
  }
}

TEST(GemmFloat32, Avx2SkinnyNRangeAndSpecialValues) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  constexpr std::size_t M = 4, K = 49;
  for (std::size_t N = 2; N <= 8; ++N) {
    const auto A = RandomVector(M * K, 74);
    auto B = RandomVector(K * N, 75);
    B[0] = std::numeric_limits<float>::quiet_NaN();
    B[1] = std::numeric_limits<float>::infinity();
    const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.5f, A, B, 0.0f, nullptr);
    std::vector<float> Y(M * N, 123.0f);
    const std::vector<float> C(M * N, std::numeric_limits<float>::quiet_NaN());
    ml_cpu_compute::GemmSkinnyNRange_AVX2(N, K, 0.5f, A.data(), B.data(), 0.0f, C.data(), Y.data(),
                                          1, 3);
    for (std::size_t i = 0; i < Y.size(); ++i) {
      if (i < N || i >= 3 * N) {
        EXPECT_EQ(Y[i], 123.0f);
      } else if (std::isnan(expected[i])) {
        EXPECT_TRUE(std::isnan(Y[i]));
      } else if (std::isinf(expected[i])) {
        EXPECT_EQ(Y[i], expected[i]);
      } else {
        EXPECT_NEAR(Y[i], expected[i], 1e-4f);
      }
    }
  }
}

TEST(GemmFloat32, Avx2SkinnyNColumnSpecialValuesAndIgnoredBias) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  constexpr std::size_t M = 5, K = 33;
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> A(M * K, 1.0f), B(K, 1.0f), C(M, nan), Y(M);
  A[0] = inf;
  A[K] = -inf;
  A[2 * K] = nan;
  A[3 * K] = inf;
  A[3 * K + 1] = -inf;
  for (const float alpha : {1.0f, 0.0f}) {
    ml_cpu_compute::GemmSkinnyN1Range_AVX2_F32(K, alpha, A.data(), B.data(), 0.0f, C.data(),
                                               Y.data(), 0, M);
    if (alpha == 0.0f) {
      EXPECT_TRUE(std::isnan(Y[0]));
      EXPECT_TRUE(std::isnan(Y[1]));
    } else {
      EXPECT_EQ(Y[0], inf);
      EXPECT_EQ(Y[1], -inf);
    }
    EXPECT_TRUE(std::isnan(Y[2]));
    EXPECT_TRUE(std::isnan(Y[3]));
    EXPECT_EQ(Y[4], alpha * K);
  }
}

TEST(GemmFloat32, Avx2SkinnyNCancellationPreservesFourChainReduction) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  constexpr std::size_t M = 5, K = 33;
  const float large = std::ldexp(1.0f, 127);
  std::vector<float> A(M * K, 0.0f), B(K, 1.0f), Y(M);
  for (std::size_t m = 0; m < M; ++m) {
    A[m * K] = large;
    A[m * K + 8] = -large;
    A[m * K + 16] = large;
    A[m * K + 24] = -large;
  }

  ml_cpu_compute::GemmSkinnyN1Range_AVX2_F32(K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(),
                                             0, M);

  for (float y : Y) {
    EXPECT_EQ(y, 0.0f);
  }
}

TEST(GemmFloat64, Avx2MaskedTailsAllRowsAndAccumulationModes) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is required";
  }
  using ml_cpu_compute::GemmAccumMode;
  for (std::size_t M = 1; M <= 6; ++M) {
    for (std::size_t N = 1; N <= 15; ++N) {
      for (std::size_t K : {0, 1, 7, 17}) {
        const std::size_t stride = N + 2;
        const auto A = RandomVectorD(M * K, 76);
        const auto B = RandomVectorD(K * stride, 77);
        const auto C = RandomVectorD(M * stride, 78);
        for (auto mode :
             {ml_cpu_compute::GemmAccumMode::kInitZero, ml_cpu_compute::GemmAccumMode::kInitBias,
              ml_cpu_compute::GemmAccumMode::kAccumulate}) {
          std::vector<double> Y(M * stride, 123.0);
          ml_cpu_compute::GemmMicroTile_AVX2FMA_F64(M, N, K, 0.75, -0.5, B.data(), stride, C.data(),
                                                    stride, Y.data(), stride, 1, mode, A.data());
          for (std::size_t m = 0; m < M; ++m) {
            EXPECT_EQ(Y[m * stride], 123.0);
            EXPECT_EQ(Y[m * stride + N + 1], 123.0);
            for (std::size_t n = 0; n < N; ++n) {
              double expected = 0;
              for (std::size_t k = 0; k < K; ++k) {
                expected += A[m * K + k] * B[k * stride + n + 1];
              }
              expected *= 0.75;
              if (mode == ml_cpu_compute::GemmAccumMode::kInitBias) {
                expected -= 0.5 * C[m * stride + n + 1];
              } else if (mode == ml_cpu_compute::GemmAccumMode::kAccumulate) {
                expected += 123.0;
              }
              EXPECT_NEAR(Y[m * stride + n + 1], expected, 1e-11)
                  << "M=" << M << " N=" << N << " K=" << K;
            }
          }
        }
      }
    }
  }
}
#endif

TEST(GemmFloat32, EmptyMOrNReturnsWithoutWriting) {
  // M == 0 and N == 0 both hit the early return in GemmImpl: the output buffer
  // must be left untouched (here it is empty, so the call must simply not crash).
  std::vector<float> Y;
  ml_cpu_compute::GemmFloat32(false, false, /*M=*/0, /*N=*/4, /*K=*/3, 1.0f, nullptr, nullptr, 0.0f,
                              nullptr, Y.data());
  ml_cpu_compute::GemmFloat32(false, false, /*M=*/4, /*N=*/0, /*K=*/3, 1.0f, nullptr, nullptr, 0.0f,
                              nullptr, Y.data());
  SUCCEED();
}

TEST(GemmFloat32, SingleRowColumnTail) {
  // M == 1 exercises the mr == 1 register block and N == 5 leaves a column tail
  // (5 % 8 != 0 for float32) that the scalar micro-kernel finishes, with no bias.
  const std::size_t M = 1, N = 5, K = 4;
  const auto A = RandomVector(M * K, 31);
  const auto B = RandomVector(K * N, 32);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);
  std::vector<float> Y(M * N, 0.0f);
  ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-4f) << "i=" << i;
  }
}

TEST(GemmFloat32, Avx2ColumnTailsMatchReference) {
  if (ml_cpu_compute::DetectSimdLevel() != ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "masked column tails are specific to AVX2/FMA";
  }

  constexpr std::size_t M = 7;
  constexpr std::size_t K = 600;
  const float alpha = 0.75f;
  const float beta = 1.25f;
  const ml_cpu_compute::GemmBlocking blocking{6, 16, 256, 6, 16};

  for (std::size_t tail = 1; tail <= 7; ++tail) {
    const std::size_t N = 8 + tail;
    const auto A = RandomVector(M * K, static_cast<unsigned>(80 + tail));
    const auto B = RandomVector(K * N, static_cast<unsigned>(90 + tail));
    const auto C = RandomVector(M * N, static_cast<unsigned>(100 + tail));
    const auto expected = ReferenceGemm<float>(false, false, M, N, K, alpha, A, B, beta, &C);
    std::vector<float> Y(M * N);

    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        false, false, M, N, K, alpha, A.data(), B.data(), beta, C.data(), Y.data(), &blocking);

    for (std::size_t i = 0; i < M * N; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "tail=" << tail << " i=" << i;
    }

    constexpr std::size_t column_bias_k = 41;
    const auto column_bias_a = RandomVector(M * column_bias_k, static_cast<unsigned>(110 + tail));
    const auto column_bias_b = RandomVector(column_bias_k * N, static_cast<unsigned>(120 + tail));
    const auto column_bias = RandomVector(M, static_cast<unsigned>(130 + tail));
    std::vector<float> expanded_bias(M * N);
    for (std::size_t row = 0; row < M; ++row) {
      std::fill_n(expanded_bias.data() + row * N, N, column_bias[row]);
    }
    const auto column_bias_expected =
        ReferenceGemm<float>(false, false, M, N, column_bias_k, alpha, column_bias_a, column_bias_b,
                             beta, &expanded_bias);
    ml_cpu_compute::detail::GemmFloat32PlannedColumnBias(
        M, N, column_bias_k, alpha, column_bias_a.data(), column_bias_b.data(), beta,
        column_bias.data(), Y.data(), &blocking);

    for (std::size_t i = 0; i < M * N; ++i) {
      EXPECT_NEAR(Y[i], column_bias_expected[i], 2e-2f)
          << "column bias tail=" << tail << " i=" << i;
    }
  }
}

TEST(GemmFloat64, SkinnyNDispatchMatchesReferenceWithRuntimeRanges) {
  constexpr std::size_t M = 257, K = 1031;
  const auto A = RandomVectorD(M * K, 45);
  const auto B = RandomVectorD(K, 46);
  const auto expected = ReferenceGemm<double>(false, false, M, 1, K, 1.0, A, B, 0.0, nullptr);
  std::vector<double> Y(M);
  const ml_cpu_compute::MatMulPlan<double> plan(M, 1, K);
  std::int64_t blocks = 0;
  const ml_cpu_compute::ExecutionExecutorView executor{
      &blocks, 4,
      [](void *context, int64_t count, void *task_context, ml_cpu_compute::ExecutionBlockFn task) {
        *static_cast<std::int64_t *>(context) += count;
        for (int64_t block = count; block > 0; --block) {
          task(task_context, block - 1);
        }
      }};
  const ml_cpu_compute::ExecutionExecutorScope scope(&executor);
  const auto check = [&]() {
    for (std::size_t i = 0; i < M; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-11) << "row=" << i;
    }
    std::fill(Y.begin(), Y.end(), std::numeric_limits<double>::quiet_NaN());
  };
  ml_cpu_compute::GemmFloat64(false, false, M, 1, K, 1.0, A.data(), B.data(), 0.0, nullptr,
                              Y.data());
  EXPECT_GT(blocks, 1);
  EXPECT_LE(blocks, 4);
  check();

  blocks = 0;
  plan.Execute(A.data(), B.data(), Y.data());
  EXPECT_GT(blocks, 1);
  EXPECT_LE(blocks, 4);
  check();

  blocks = 0;
  {
    const ml_cpu_compute::detail::ExecutionRegionScope outer;
    plan.Execute(A.data(), B.data(), Y.data());
  }
  EXPECT_EQ(blocks, 0);
  check();
}

TEST(GemmFloat64, SkinnyNDispatchPreservesFallbackLayouts) {
  constexpr std::size_t M = 17;
  for (const bool trans_a : {false, true}) {
    for (const auto [N, K] : {std::pair<std::size_t, std::size_t>{1, 255}, {1, 256}, {2, 256}}) {
      SCOPED_TRACE(::testing::Message() << "trans_a=" << trans_a << " N=" << N << " K=" << K);
      const auto A = RandomVectorD(M * K, 43);
      const auto B = RandomVectorD(K * N, 44);
      const auto C = RandomVectorD(M * N, 47);
      const auto expected = ReferenceGemm(trans_a, true, M, N, K, 0.75, A, B, -0.5, &C);
      std::vector<double> Y(M * N);
      ml_cpu_compute::GemmFloat64(trans_a, true, M, N, K, 0.75, A.data(), B.data(), -0.5, C.data(),
                                  Y.data());
      for (std::size_t i = 0; i < Y.size(); ++i) {
        EXPECT_NEAR(Y[i], expected[i], 1e-12) << "index=" << i;
      }
    }
  }
}

TEST(GemmFloat64, MatmulMatchesReference) {
  const std::size_t M = 5, N = 7, K = 9;
  const auto A = RandomVectorD(M * K, 21);
  const auto B = RandomVectorD(K * N, 22);
  const auto C = RandomVectorD(M * N, 23);
  const double alpha = 1.5, beta = -0.5;
  const auto expected = ReferenceGemm<double>(true, false, M, N, K, alpha, A, B, beta, &C);
  std::vector<double> Y(M * N, 0.0);
  // trans_a: A stored as K x M.
  ml_cpu_compute::GemmFloat64(true, false, M, N, K, alpha, A.data(), B.data(), beta, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-9) << "i=" << i;
  }
}

TEST(GemmFloat64, TransposeVariants) {
  // The float32 path already covers every trans_a/trans_b combination; do the
  // same for float64 so the double transpose-b packing and both-transpose
  // address arithmetic are exercised too.
  // These dimensions force the general path even with 8-lane AVX-512.
  const std::size_t M = 8, N = 9, K = 40;
  for (int ta = 0; ta < 2; ++ta) {
    for (int tb = 0; tb < 2; ++tb) {
      const bool trans_a = ta != 0;
      const bool trans_b = tb != 0;
      const auto A = RandomVectorD((trans_a ? K * M : M * K), 40 + ta * 2 + tb);
      const auto B = RandomVectorD((trans_b ? N * K : K * N), 50 + ta * 2 + tb);
      const auto expected =
          ReferenceGemm<double>(trans_a, trans_b, M, N, K, 1.0, A, B, 0.0, nullptr);
      std::vector<double> Y(M * N, 0.0);
      ml_cpu_compute::GemmFloat64(trans_a, trans_b, M, N, K, 1.0, A.data(), B.data(), 0.0, nullptr,
                                  Y.data());
      for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_NEAR(Y[i], expected[i], 1e-9)
            << "trans_a=" << trans_a << " trans_b=" << trans_b << " i=" << i;
      }
    }
  }
}

TEST(GemmFloat64, SpecializedRowVariantsMatchReference) {
  const std::size_t N = 11, K = 40;
  for (std::size_t M = 1; M <= 4; ++M) {
    const auto A = RandomVectorD(M * K, static_cast<unsigned>(100 + M));
    const auto B = RandomVectorD(K * N, static_cast<unsigned>(110 + M));
    const auto expected = ReferenceGemm<double>(false, false, M, N, K, 1.0, A, B, 0.0, nullptr);
    std::vector<double> Y(M * N, 0.0);

    ml_cpu_compute::GemmFloat64(false, false, M, N, K, 1.0, A.data(), B.data(), 0.0, nullptr,
                                Y.data());

    for (std::size_t i = 0; i < M * N; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-9) << "M=" << M << " i=" << i;
    }
  }
}

// Same K-blocking regression as GemmFloat32.LargeKSpansMultipleChunks, for the
// float64 micro-kernels (AVX/SSE2 4/2-wide accumulate paths).
TEST(GemmFloat64, LargeKSpansMultipleChunks) {
  const std::size_t M = 5, N = 7, K = 600;
  const auto A = RandomVectorD(M * K, 70);
  const auto B = RandomVectorD(K * N, 71);
  const auto C = RandomVectorD(M * N, 72);
  const double alpha = 1.25, beta = 0.5;
  const auto expected = ReferenceGemm<double>(false, false, M, N, K, alpha, A, B, beta, &C);
  std::vector<double> Y(M * N, 0.0);
  ml_cpu_compute::GemmFloat64(false, false, M, N, K, alpha, A.data(), B.data(), beta, C.data(),
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-9) << "i=" << i;
  }
}

TEST(GemmFloat64, LargeKSquareOutputMatchesReference) {
  constexpr std::size_t M = 32;
  constexpr std::size_t N = 32;
  for (const std::size_t K : {1024, 4096}) {
    const auto A = RandomVectorD(M * K, 79 + K);
    const auto B = RandomVectorD(K * N, 80 + K);
    const auto C = RandomVectorD(M * N, 81 + K);
    const auto expected = ReferenceGemm<double>(false, false, M, N, K, 0.75, A, B, 1.25, &C);
    std::vector<double> Y(M * N);

    ml_cpu_compute::GemmFloat64(false, false, M, N, K, 0.75, A.data(), B.data(), 1.25, C.data(),
                                Y.data());

    for (std::size_t i = 0; i < M * N; ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-9) << "K=" << K << " i=" << i;
    }
  }
}

TEST(GemmFloat64, PlannedSixRowRegisterTileMatchesReference) {
  const std::size_t M = 41, N = 53, K = 130;
  const auto A = RandomVectorD(M * K, 76);
  const auto B = RandomVectorD(K * N, 77);
  const auto C = RandomVectorD(M * N, 78);
  const auto expected = ReferenceGemm<double>(false, false, M, N, K, 0.75, A, B, 1.25, &C);
  std::vector<double> Y(M * N);
  const ml_cpu_compute::GemmBlocking blocking{24, 48, 64, 6, 8};

  ml_cpu_compute::detail::GemmFloat64Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      false, false, M, N, K, 0.75, A.data(), B.data(), 1.25, C.data(), Y.data(), &blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-9) << "i=" << i;
  }
}

TEST(GemmFloat64, SplitKSupportsTransposedBAndBias) {
  const std::size_t M = 2, N = 2, K = 4096;
  const auto A = RandomVectorD(M * K, 73);
  const auto B = RandomVectorD(N * K, 74);
  const auto C = RandomVectorD(M * N, 75);
  const auto expected = ReferenceGemm<double>(false, true, M, N, K, 0.5, A, B, 2.0, &C);
  std::vector<double> Y(M * N);

  ml_cpu_compute::GemmFloat64(false, true, M, N, K, 0.5, A.data(), B.data(), 2.0, C.data(),
                              Y.data());

  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-9) << "i=" << i;
  }
}

TEST(GemmFloat64, NoBiasColumnTail) {
  // N == 7 leaves a column tail (7 % 4 != 0 for float64) that is finished by the
  // scalar micro-kernel; with beta == 0 / C == nullptr this exercises the
  // bias-free branch of the scalar tail handler.
  const std::size_t M = 3, N = 7, K = 5;
  const auto A = RandomVectorD(M * K, 60);
  const auto B = RandomVectorD(K * N, 61);
  const auto expected = ReferenceGemm<double>(false, false, M, N, K, 1.0, A, B, 0.0, nullptr);
  std::vector<double> Y(M * N, 0.0);
  ml_cpu_compute::GemmFloat64(false, false, M, N, K, 1.0, A.data(), B.data(), 0.0, nullptr,
                              Y.data());
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(Y[i], expected[i], 1e-9) << "i=" << i;
  }
}

namespace {

// Round-trips a float32 vector through the half format under test so the
// reference computation observes the same rounded inputs the kernel does.
std::vector<std::uint16_t> NarrowHalf(const std::vector<float> &values, bool is_bfloat16) {
  std::vector<std::uint16_t> bits(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    bits[i] = is_bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(values[i])
                          : ml_cpu_compute::detail::FloatToFloat16Bits(values[i]);
  }
  return bits;
}

std::vector<float> WidenHalf(const std::vector<std::uint16_t> &bits, bool is_bfloat16) {
  std::vector<float> values(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    values[i] = is_bfloat16 ? ml_cpu_compute::detail::Bfloat16BitsToFloat(bits[i])
                            : ml_cpu_compute::detail::Float16BitsToFloat(bits[i]);
  }
  return values;
}

// Compares the native convert-while-packing half GEMM against the equivalent
// widen-then-float32 reference for one shape/transpose/bias configuration.
void CheckGemmHalf(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t M, std::size_t N,
                   std::size_t K, bool with_bias, unsigned seed) {
  const auto a_f = RandomVector(M * K, seed);
  const auto b_f = RandomVector(K * N, seed + 1);
  const auto a_bits = NarrowHalf(a_f, is_bfloat16);
  const auto b_bits = NarrowHalf(b_f, is_bfloat16);
  // The reference multiplies the exact values the kernel sees after rounding.
  const auto a_round = WidenHalf(a_bits, is_bfloat16);
  const auto b_round = WidenHalf(b_bits, is_bfloat16);

  const float alpha = 0.75f;
  const float beta = with_bias ? 1.5f : 0.0f;
  std::vector<float> bias_round;
  std::vector<std::uint16_t> bias_bits;
  const std::vector<float> *bias_ptr = nullptr;
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  if (with_bias) {
    const auto bias_f = RandomVector(M * N, seed + 2);
    bias_bits = NarrowHalf(bias_f, is_bfloat16);
    bias_round = WidenHalf(bias_bits, is_bfloat16);
    bias_ptr = &bias_round;
    epilogue.bias = bias_round.data();
    epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kMatrix;
    epilogue.beta = beta;
  }

  const auto expected =
      ReferenceGemm<float>(trans_a, trans_b, M, N, K, alpha, a_round, b_round, beta, bias_ptr);

  std::vector<std::uint16_t> out_bits(M * N, 0);
  std::vector<float> workspace(M * N, -1.0f);
  epilogue.output_conversion = is_bfloat16 ? ml_cpu_compute::GemmOutputConversion::kBFloat16
                                           : ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = out_bits.data();
  ml_cpu_compute::GemmHalfWithEpilogue(is_bfloat16, trans_a, trans_b, M, N, K, alpha, a_bits.data(),
                                       b_bits.data(), epilogue, workspace.data());

  const auto out = WidenHalf(out_bits, is_bfloat16);
  // BF16 keeps only 8 mantissa bits, so allow a looser tolerance than FP16.
  const float rtol = is_bfloat16 ? 6e-2f : 8e-3f;
  for (std::size_t i = 0; i < M * N; ++i) {
    const float tol = rtol * std::max(1.0f, std::abs(expected[i]));
    EXPECT_NEAR(out[i], expected[i], tol) << "i=" << i;
  }
}

} // namespace

TEST(GemmHalf, Float16MatchesWidenReference) {
  CheckGemmHalf(false, false, false, 5, 7, 3, false, 101);
  CheckGemmHalf(false, false, false, 4, 6, 8, true, 111);
  // K spanning several blocking chunks and a wide N with column tails.
  CheckGemmHalf(false, false, false, 17, 33, 40, true, 121);
}

TEST(GemmHalf, Float16VectorizedPackingTails) {
  // Contiguous N and K runs that are not multiples of the eight-lane F16C
  // conversion width, so the packing path exercises both the vectorized bulk
  // and the scalar tail on the general blocked algorithm.
  CheckGemmHalf(false, false, false, 19, 37, 45, false, 141);
  CheckGemmHalf(false, false, false, 33, 70, 66, true, 151);
}

TEST(GemmHalf, Float16SingleRowDepthAndColumnTails) {
  for (const std::size_t N : {2, 18, 34, 63, 64, 65, 66, 127, 128, 129, 255, 256, 257, 258}) {
    for (const std::size_t K : {63, 64, 65, 129}) {
      for (const bool trans_a : {false, true}) {
        SCOPED_TRACE(::testing::Message() << N << "," << K << "," << trans_a);
        CheckGemmHalf(false, trans_a, false, 1, N, K, true, 951);
      }
    }
  }
}

TEST(GemmHalf, SingleRowTransposedBAcrossRowBlocks) {
  // Decode attention scores: one row of A against contiguous rows of B. N
  // spans several widened row blocks with a tail; K = 257 takes the general path.
  const float alpha = 0.375f;
  for (const bool is_bfloat16 : {false, true}) {
    for (const std::size_t n : {1, 7, 512, 513, 1034, 4097}) {
      for (const std::size_t k : {1, 8, 63, 256, 257}) {
        if (n * k > 64 * 1024 && k != 257) {
          continue;
        }
        SCOPED_TRACE(::testing::Message() << is_bfloat16 << "," << n << "," << k);
        const auto a = NarrowHalf(RandomVector(k, 977), is_bfloat16);
        const auto b = NarrowHalf(RandomVector(n * k, 978), is_bfloat16);
        const auto a_float = WidenHalf(a, is_bfloat16);
        const auto b_float = WidenHalf(b, is_bfloat16);
        const auto expected =
            ReferenceGemm<float>(false, true, 1, n, k, alpha, a_float, b_float, 0.0f, nullptr);
        const ml_cpu_compute::GemmHalfPlan half_plan({is_bfloat16, false, true, 1, n, k, alpha});
        std::vector<float> actual(n, -1.0f);
        half_plan.Execute(a.data(), b.data(), {}, actual.data());
        for (std::size_t i = 0; i < n; ++i) {
          EXPECT_NEAR(actual[i], expected[i], 1e-4f * std::max(1.0f, std::abs(expected[i]))) << i;
        }
      }
    }
  }
}

TEST(GemmHalf, Float16SkinnyMTwoColumnTailUsesPhysicalStride) {
  for (const std::size_t N : {18, 34, 66}) {
    for (const std::size_t M : {2, 3}) {
      CheckGemmHalf(false, false, false, M, N, 129, false, 961);
    }
  }
}

#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
TEST(GemmHalf, Float16SingleRowAvx2RangePreservesBoundsAndSpecialValues) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma() || !ml_cpu_compute::CpuSupportsF16C()) {
    GTEST_SKIP() << "CPU does not support AVX2/FMA/F16C";
  }
  constexpr std::size_t N = 73, K = 129;
  std::vector<std::uint16_t> a(K, 0x3c00), b(K * N, 0x3c00);
  b[3] = 0x7c00;
  b[64 * N + 4] = 0xfc00;
  b[128 * N + 69] = 0x7e00;
  std::vector<float> y(N, -7.0f);
  ml_cpu_compute::GemmSkinnyM1Range_AVX2_F16C(N, K, 0.5f, a.data(), b.data(), y.data(), 3, 70);
  EXPECT_EQ(y[3], std::numeric_limits<float>::infinity());
  EXPECT_EQ(y[4], -std::numeric_limits<float>::infinity());
  EXPECT_TRUE(std::isnan(y[69]));
  for (std::size_t n = 0; n < N; ++n) {
    if (n < 3 || n >= 70) {
      EXPECT_EQ(y[n], -7.0f);
    } else if (n != 3 && n != 4 && n != 69) {
      EXPECT_EQ(y[n], 0.5f * K);
    }
  }
}
#endif

TEST(GemmHalf, Float16TransposeVariants) {
  for (bool trans_a : {false, true}) {
    for (bool trans_b : {false, true}) {
      CheckGemmHalf(false, trans_a, trans_b, 6, 5, 7, true, 131);
    }
  }
}

TEST(GemmHalf, BFloat16MatchesWidenReference) {
  CheckGemmHalf(true, false, false, 5, 7, 3, false, 201);
  CheckGemmHalf(true, false, false, 4, 6, 8, true, 211);
  CheckGemmHalf(true, true, true, 6, 5, 7, true, 221);
}

TEST(GemmHalf, BFloat16VectorizedPackingTails) {
  // Same tail coverage as the FP16 case for the AVX2 BF16 packing conversion.
  CheckGemmHalf(true, false, false, 19, 37, 45, false, 241);
  CheckGemmHalf(true, false, false, 33, 70, 66, true, 251);
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(GemmHalf, Avx2BlockedTransposePackingHandlesTailsAndNaNs) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2) {
    GTEST_SKIP() << "AVX2 transpose packing requires AVX2.";
  }
  constexpr std::size_t rows = 17;
  constexpr std::size_t columns = 19;
  constexpr std::size_t stride = rows + 3;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> values(columns * stride, 0.0f);
  for (std::size_t column = 0; column < columns; ++column) {
    for (std::size_t row = 0; row < rows; ++row) {
      values[column * stride + row] =
          (row == 8 && column == 8)
              ? nan
              : static_cast<float>(static_cast<std::ptrdiff_t>(row * 7 + column) - 50);
    }
  }

  for (const bool is_bfloat16 : {false, true}) {
    if (!is_bfloat16 && !ml_cpu_compute::CpuSupportsF16C()) {
      continue;
    }
    const auto bits = NarrowHalf(values, is_bfloat16);
    std::vector<float> packed(rows * columns);
    if (is_bfloat16) {
      ml_cpu_compute::GemmPackTransposeBFloat16ToFloat32_AVX2(bits.data(), stride, packed.data(),
                                                              rows, columns);
    } else {
#ifdef ML_CPU_COMPUTE_HAVE_F16C
      ml_cpu_compute::GemmPackTransposeFloat16ToFloat32_F16C(bits.data(), stride, packed.data(),
                                                             rows, columns);
#endif
    }
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t column = 0; column < columns; ++column) {
        const std::uint16_t expected_bits = bits[column * stride + row];
        const float expected = is_bfloat16
                                   ? ml_cpu_compute::detail::Bfloat16BitsToFloat(expected_bits)
                                   : ml_cpu_compute::detail::Float16BitsToFloat(expected_bits);
        const float actual = packed[row * columns + column];
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(actual));
        } else {
          EXPECT_EQ(actual, expected) << "row=" << row << " column=" << column;
        }
      }
    }
  }
}
#endif

// Roadmap PR10.1 correctness gate: run the same mixed corpus for FLOAT16 and
// BFLOAT16 so native kernels and fallback paths (transpose combinations,
// non-trivial tails, and empty-K bias handling) are validated together.
TEST(GemmHalf, HalfCorrectnessGateCorpus) {
  struct Case {
    bool trans_a;
    bool trans_b;
    std::size_t M;
    std::size_t N;
    std::size_t K;
    bool with_bias;
    unsigned seed;
  };
  const Case cases[] = {
      {false, false, 20, 37, 41, true, 271}, // general blocked path with tails
      {true, false, 17, 19, 33, true, 281},  // transposed A with native/fallback B
      {false, true, 11, 13, 29, false, 291}, // transposed B fallback path
      {true, true, 9, 15, 23, true, 301},    // both operands transposed
      {false, false, 3, 9, 5, false, 311},   // short rows with vector/scalar tails
      {false, false, 6, 8, 0, true, 321},    // empty-K keeps scaled bias only
  };

  for (const Case &test_case : cases) {
    CheckGemmHalf(false, test_case.trans_a, test_case.trans_b, test_case.M, test_case.N,
                  test_case.K, test_case.with_bias, test_case.seed);
    CheckGemmHalf(true, test_case.trans_a, test_case.trans_b, test_case.M, test_case.N, test_case.K,
                  test_case.with_bias, test_case.seed + 1000);
  }
}

// Roadmap PR08.1: contiguous FP16/BF16 packing runs whose length crosses the
// eight-lane vectorized conversion width and leaves every possible 1..7 element
// scalar tail. Non-transposed ``A``/``B`` keep the packing contiguous so the
// vectorized ``PackConvertContiguous`` path (AVX2/F16C on x86, NEON ``FCVTL`` /
// shift on ARM) and its scalar tail both run. Every configuration must match the
// widen-then-float32 reference bit-for-bit within the half tolerance.
TEST(GemmHalf, HalfVectorizedPackingTailRemainders) {
  for (std::size_t tail = 1; tail <= 7; ++tail) {
    const std::size_t N = 8 + tail;  // contiguous B run of 8 + tail per row
    const std::size_t K = 16 + tail; // contiguous A run of 8 + tail per row
    const unsigned seed = static_cast<unsigned>(300 + tail);
    CheckGemmHalf(false, false, false, 3, N, K, tail % 2 == 0, seed);
    CheckGemmHalf(true, false, false, 3, N, K, tail % 2 == 0, seed + 50);
  }
}

// Roadmap PR07.3: general FLOAT16 shapes whose N spans several 16-lane native
// AVX-512FP16 column vectors and leaves a scalar tail, with M covering several
// register-row blocks. On an AVX-512FP16 CPU these exercise the native kernel
// (both the vector body and the scalar column tail); elsewhere they keep the
// converting float32 fallback. Both must match the widen-then-float32 reference.
TEST(GemmHalf, Float16NativeGeneralColumnTails) {
  CheckGemmHalf(false, false, false, 20, 48, 40, false, 161); // N == 3 * 16, no tail
  CheckGemmHalf(false, false, false, 20, 35, 40, true, 171);  // N == 2 * 16 + 3 tail
  CheckGemmHalf(false, true, false, 17, 19, 33, true, 181);   // trans_a, N == 16 + 3 tail
}

namespace {

struct ThreadedExecutor {
  std::atomic<std::size_t> dispatches{0};
  std::atomic<std::size_t> maximum_active{0};
  std::atomic<std::size_t> maximum_blocks{0};

  static void Run(void *context, int64_t num_blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<ThreadedExecutor *>(context);
    self.dispatches.fetch_add(1, std::memory_order_relaxed);
    const std::size_t blocks = static_cast<std::size_t>(num_blocks);
    std::size_t maximum_blocks = self.maximum_blocks.load(std::memory_order_relaxed);
    while (blocks > maximum_blocks && !self.maximum_blocks.compare_exchange_weak(
                                          maximum_blocks, blocks, std::memory_order_relaxed)) {
    }
    std::atomic<std::size_t> active{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(num_blocks));
    for (int64_t block = 0; block < num_blocks; ++block) {
      workers.emplace_back([&, block] {
        const std::size_t now = active.fetch_add(1, std::memory_order_relaxed) + 1;
        std::size_t maximum = self.maximum_active.load(std::memory_order_relaxed);
        while (now > maximum && !self.maximum_active.compare_exchange_weak(
                                    maximum, now, std::memory_order_relaxed)) {
        }
        task(task_context, block);
        active.fetch_sub(1, std::memory_order_relaxed);
      });
    }
    for (std::thread &worker : workers) {
      worker.join();
    }
  }
};

struct ProductiveExecutor {
  const float *output = nullptr;
  std::size_t output_size = 0;
  std::size_t productive_blocks = 0;
  std::vector<std::size_t> writes_per_block;

  static void Run(void *context, int64_t num_blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<ProductiveExecutor *>(context);
    for (int64_t block = 0; block < num_blocks; ++block) {
      const std::size_t before = static_cast<std::size_t>(std::count_if(
          self.output, self.output + self.output_size, [](float value) { return value != 0.0f; }));
      task(task_context, block);
      const std::size_t after = static_cast<std::size_t>(std::count_if(
          self.output, self.output + self.output_size, [](float value) { return value != 0.0f; }));
      self.productive_blocks += static_cast<std::size_t>(after > before);
      self.writes_per_block.push_back(after - before);
    }
  }
};

TEST(GemmFloat32, MediumSquareBalancesRowsAcrossParticipants) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX512) {
    GTEST_SKIP() << "medium-square direct scheduling is specific to AVX-512";
  }
  constexpr std::size_t M = 256;
  constexpr std::size_t N = 256;
  constexpr std::size_t K = 256;
  const std::vector<float> A(M * K, 1.0f);
  const std::vector<float> B(K * N, 1.0f);
  std::vector<float> Y(M * N);
  ProductiveExecutor executor{Y.data(), Y.size()};
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ProductiveExecutor::Run};

  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    const ml_cpu_compute::GemmPlan<float> plan(
        ml_cpu_compute::GemmPlanOptions<float>{false, false, M, N, K});
    plan.Execute(A.data(), B.data(), nullptr, Y.data());
  }

  ASSERT_EQ(executor.writes_per_block.size(), 4u);
  const auto [minimum, maximum] =
      std::minmax_element(executor.writes_per_block.begin(), executor.writes_per_block.end());
  EXPECT_LE(*maximum - *minimum, 2 * ml_cpu_compute::kGemmAVX512MR * N);
  for (float value : Y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K));
  }
}

TEST(GemmFloat32, RawLargeKSplitBoundsParticipants) {
  constexpr std::size_t M = 32;
  constexpr std::size_t N = 32;
  constexpr std::size_t K = 16384;
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 64, &ThreadedExecutor::Run};
  const std::vector<float> A(M * K, 1.0f);
  const std::vector<float> B(K * N, 1.0f);
  std::vector<float> Y(M * N);

  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::GemmFloat32(false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr,
                                Y.data());
  }

  EXPECT_GT(executor.maximum_blocks.load(std::memory_order_relaxed), 1u);
  EXPECT_LE(executor.maximum_blocks.load(std::memory_order_relaxed), 16u);
  for (float value : Y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K));
  }
}

template <typename T> void CheckSplitKInitializesPartialTails() {
  constexpr std::size_t M = 33, N = 35, K = 8195;
  const auto a_float = RandomVector(M * K, 621);
  const auto b_float = RandomVector(K * N, 622);
  const auto c_float = RandomVector(M * N, 623);
  const std::vector<T> A(a_float.begin(), a_float.end()), B(b_float.begin(), b_float.end());
  const std::vector<T> C(c_float.begin(), c_float.end());
  const ml_cpu_compute::GemmBlocking blocking{16, 64, 129, 4, 16};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ThreadedExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  for (bool trans_b : {false, true}) {
    SCOPED_TRACE(trans_b);
    const auto expected = ReferenceGemm<T>(true, trans_b, M, N, K, T(0.75), A, B, T(-0.5), &C);
    std::vector<T> Y(M * N, std::numeric_limits<T>::quiet_NaN());
    if constexpr (std::is_same_v<T, float>) {
      ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kSplitK>(
          true, trans_b, M, N, K, T(0.75), A.data(), B.data(), T(-0.5), C.data(), Y.data(),
          &blocking);
    } else {
      ml_cpu_compute::detail::GemmFloat64Planned<ml_cpu_compute::GemmAlgorithm::kSplitK>(
          true, trans_b, M, N, K, T(0.75), A.data(), B.data(), T(-0.5), C.data(), Y.data(),
          &blocking);
    }
    for (std::size_t i = 0; i < Y.size(); ++i) {
      EXPECT_NEAR(Y[i], expected[i], sizeof(T) == sizeof(float) ? 5e-3 : 1e-10) << "i=" << i;
    }
  }
  EXPECT_GT(executor.maximum_blocks.load(std::memory_order_relaxed), 1u);
}

TEST(GemmFloat32, SplitKInitializesEveryPartialWithTails) {
  CheckSplitKInitializesPartialTails<float>();
}

TEST(GemmFloat64, SplitKInitializesEveryPartialWithTails) {
  CheckSplitKInitializesPartialTails<double>();
}

// Runs the native FLOAT16 general driver (Roadmap PR07.3) with an injected
// micro-kernel and compares ``alpha * op(A) @ B`` against the equivalent
// widen-then-float32 reference. The driver, FLOAT16 A packing (including
// ``trans_a``), and the kernel's 16-lane body plus scalar column tail are all
// exercised here; the portable scalar member runs everywhere while the
// AVX-512FP16 member only runs on capable hardware.
void CheckGemmFp16NativeDriver(bool trans_a, std::size_t M, std::size_t N, std::size_t K,
                               float alpha, unsigned seed, ml_cpu_compute::GemmFp16MicroTile kernel,
                               const ml_cpu_compute::GemmBlocking *blocking = nullptr) {
  const auto a_f = RandomVector(trans_a ? K * M : M * K, seed);
  const auto b_f = RandomVector(K * N, seed + 1);
  const auto a_bits = NarrowHalf(a_f, false);
  const auto b_bits = NarrowHalf(b_f, false);
  const auto a_round = WidenHalf(a_bits, false);
  const auto b_round = WidenHalf(b_bits, false);
  const auto expected =
      ReferenceGemm<float>(trans_a, false, M, N, K, alpha, a_round, b_round, 0.0f, nullptr);

  std::vector<float> Y(M * N, -1.0f);
  ml_cpu_compute::detail::GemmFp16NativeGeneral(trans_a, M, N, K, alpha, a_bits.data(),
                                                b_bits.data(), Y.data(), kernel, 6, blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    const float tol = 1e-3f * std::max(1.0f, std::abs(expected[i]));
    EXPECT_NEAR(Y[i], expected[i], tol) << "i=" << i;
  }
}

} // namespace

TEST(GemmFloat32, LargeBPanelPackingFusesWithCompute) {
  constexpr std::size_t M = 16;
  constexpr std::size_t N = 1024;
  constexpr std::size_t K = 512;
  const ml_cpu_compute::GemmBlocking blocking{8, 1024, 512, 4, 16};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ThreadedExecutor::Run};

  for (bool trans_b : {false, true}) {
    const auto A = RandomVector(M * K, trans_b ? 401 : 400);
    const auto B = RandomVector(K * N, trans_b ? 403 : 402);
    const auto expected = ReferenceGemm<float>(false, trans_b, M, N, K, 1.0f, A, B, 0.0f, nullptr);
    std::vector<float> Y(M * N);
    {
      ml_cpu_compute::ExecutionExecutorScope scope(&view);
      ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
          false, trans_b, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(), &blocking);
    }
    for (std::size_t i = 0; i < Y.size(); ++i) {
      EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "trans_b=" << trans_b << " i=" << i;
    }
  }
  EXPECT_EQ(executor.dispatches.load(std::memory_order_relaxed), 2u);
  EXPECT_GT(executor.maximum_blocks.load(std::memory_order_relaxed), 1u);
}

TEST(GemmFloat32, SmallBPanelPackingStaysInline) {
  constexpr std::size_t M = 8;
  constexpr std::size_t N = 256;
  constexpr std::size_t K = 256;
  const ml_cpu_compute::GemmBlocking blocking{8, 256, 256, 4, 16};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ThreadedExecutor::Run};
  const auto A = RandomVector(M * K, 404);
  const auto B = RandomVector(K * N, 405);
  const auto expected = ReferenceGemm<float>(false, false, M, N, K, 1.0f, A, B, 0.0f, nullptr);
  std::vector<float> Y(M * N);
  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(), &blocking);
  }

  for (std::size_t i = 0; i < Y.size(); ++i) {
    EXPECT_NEAR(Y[i], expected[i], 2e-2f) << "i=" << i;
  }
  EXPECT_EQ(executor.dispatches.load(std::memory_order_relaxed), 0u);
}

TEST(GemmFloat32, ImbalancedTileCountUsesAllRequestedBlocks) {
  constexpr std::size_t M = 768;
  constexpr std::size_t N = 512;
  constexpr std::size_t K = 255;
  const ml_cpu_compute::GemmBlocking blocking{256, 128, 255, 4, 16};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 10, &ThreadedExecutor::Run};
  const std::vector<float> A(M * K, 1.0f);
  const std::vector<float> B(K * N, 1.0f);
  std::vector<float> Y(M * N);
  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(), &blocking);
  }

  EXPECT_EQ(executor.maximum_blocks.load(std::memory_order_relaxed), 10u);
  for (float value : Y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K));
  }
}

TEST(GemmFp16Native, ScalarKernelMatchesReference) {
  // Portable scalar member: several row blocks (M > 6), exact-16 and tail N, an
  // empty K, ``trans_a``, and a non-unit alpha.
  CheckGemmFp16NativeDriver(false, 13, 16, 20, 1.0f, 301,
                            &ml_cpu_compute::GemmMicroTile_ScalarFp16);
  CheckGemmFp16NativeDriver(false, 20, 35, 40, 0.75f, 311,
                            &ml_cpu_compute::GemmMicroTile_ScalarFp16);
  CheckGemmFp16NativeDriver(true, 9, 19, 33, 0.5f, 321, &ml_cpu_compute::GemmMicroTile_ScalarFp16);
  CheckGemmFp16NativeDriver(false, 7, 5, 0, 1.0f, 331, &ml_cpu_compute::GemmMicroTile_ScalarFp16);
}

TEST(GemmFp16Native, CompactBPanelsCrossBlockingBoundaries) {
  // Each dimension spans three blocking chunks and leaves M/N/K tails.
  const ml_cpu_compute::GemmBlocking blocking{12, 16, 7, 6, 8};
  CheckGemmFp16NativeDriver(false, 25, 37, 19, 0.75f, 341,
                            &ml_cpu_compute::GemmMicroTile_ScalarFp16, &blocking);
  CheckGemmFp16NativeDriver(true, 25, 37, 20, 0.5f, 351, &ml_cpu_compute::GemmMicroTile_ScalarFp16,
                            &blocking);
}

TEST(GemmFp16Native, CompactBPanelWaveIsSharedAcrossParallelRows) {
  const ml_cpu_compute::GemmBlocking blocking{96, 128, 128, 6, 8};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ThreadedExecutor::Run};
  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    CheckGemmFp16NativeDriver(false, 193, 257, 257, 0.75f, 356,
                              &ml_cpu_compute::GemmMicroTile_ScalarFp16, &blocking);
  }
  EXPECT_GT(executor.dispatches.load(std::memory_order_relaxed), 0u);
  EXPECT_GT(executor.maximum_active.load(std::memory_order_relaxed), 1u);
}

#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
TEST(GemmFp16Native, Avx2KernelSupportsSixRows) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma() || !ml_cpu_compute::CpuSupportsF16C()) {
    GTEST_SKIP() << "CPU does not support AVX2/FMA/F16C";
  }
  CheckGemmFp16NativeDriver(false, 13, 19, 33, 0.75f, 361, &ml_cpu_compute::GemmMicroTile_AVX2F16C);
}
#endif

TEST(GemmFp16Native, Avx512Fp16KernelMatchesReferenceWhenSupported) {
  if (!ml_cpu_compute::CpuSupportsAvx512Fp16()) {
    GTEST_SKIP() << "CPU does not support AVX-512FP16";
  }
  // On capable hardware the public FLOAT16 GEMM path dispatches these general
  // shapes to the native AVX-512FP16 kernel; assert it matches the reference for
  // the 16-lane body, the scalar column tail, and a transposed A.
  CheckGemmHalf(false, false, false, 20, 48, 40, false, 401);
  CheckGemmHalf(false, false, false, 20, 35, 40, true, 411);
  CheckGemmHalf(false, true, false, 17, 19, 33, true, 421);
}

// Roadmap PR08.2: general FLOAT16 shapes whose N spans several eight-lane native
// NEON column vectors and leaves the four-lane and scalar column tails, with M
// covering several register-row blocks. On an ARM build these exercise the
// native NEON FLOAT16 kernel (the eight-, four-, and scalar column paths);
// elsewhere they keep the converting float32 fallback. Both must match the
// widen-then-float32 reference.
TEST(GemmHalf, Float16NeonNativeGeneralColumnTails) {
  CheckGemmHalf(false, false, false, 20, 48, 40, false, 471); // N == 6 * 8, no tail
  CheckGemmHalf(false, false, false, 20, 37, 40, true, 481);  // N == 4 * 8 + 5 tail
  CheckGemmHalf(false, true, false, 17, 19, 33, true, 491);   // trans_a, N == 2 * 8 + 3 tail
}

namespace {

// Runs the native BFLOAT16 general driver (Roadmap PR07.4) with an injected
// micro-kernel and compares ``alpha * op(A) @ B`` against the equivalent
// widen-then-float32 reference. The driver, BFLOAT16 A packing (including
// ``trans_a``), and the kernel's paired 16-lane ``vdpbf16ps`` body -- including
// the odd-K leftover and the scalar column tail -- are all exercised here; the
// portable scalar member runs everywhere while the AVX-512BF16 member only runs
// on capable hardware.
void CheckGemmBf16NativeDriver(bool trans_a, std::size_t M, std::size_t N, std::size_t K,
                               float alpha, unsigned seed, ml_cpu_compute::GemmBf16MicroTile kernel,
                               const ml_cpu_compute::GemmBlocking *blocking = nullptr) {
  const auto a_f = RandomVector(trans_a ? K * M : M * K, seed);
  const auto b_f = RandomVector(K * N, seed + 1);
  const auto a_bits = NarrowHalf(a_f, true);
  const auto b_bits = NarrowHalf(b_f, true);
  const auto a_round = WidenHalf(a_bits, true);
  const auto b_round = WidenHalf(b_bits, true);
  const auto expected =
      ReferenceGemm<float>(trans_a, false, M, N, K, alpha, a_round, b_round, 0.0f, nullptr);

  std::vector<float> Y(M * N, -1.0f);
  ml_cpu_compute::detail::GemmBf16NativeGeneral(trans_a, M, N, K, alpha, a_bits.data(),
                                                b_bits.data(), Y.data(), kernel, 6, blocking);

  for (std::size_t i = 0; i < M * N; ++i) {
    const float tol = 8e-3f * std::max(1.0f, std::abs(expected[i]));
    EXPECT_NEAR(Y[i], expected[i], tol) << "i=" << i;
  }
}

} // namespace

TEST(GemmBf16Dispatch, GeneralPrioritizesAmxThenAvx512ThenAvx2) {
  using ml_cpu_compute::detail::GemmBf16Capabilities;
  using Kind = ml_cpu_compute::detail::GemmBf16Implementation;
  const Kind expected[] = {Kind::kNone,    Kind::kAVX2,    Kind::kAVX512BF16, Kind::kAVX512BF16,
                           Kind::kAMXBF16, Kind::kAMXBF16, Kind::kAMXBF16,    Kind::kAMXBF16};
  for (unsigned mask = 0; mask < 8; ++mask) {
    SCOPED_TRACE(mask);
    const GemmBf16Capabilities capabilities{(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0};
    EXPECT_EQ(ml_cpu_compute::detail::SelectGemmBf16Implementation(
                  ml_cpu_compute::GemmAlgorithm::kGeneral, false, capabilities),
              expected[mask]);
    EXPECT_EQ(ml_cpu_compute::detail::SelectGemmBf16Implementation(
                  ml_cpu_compute::GemmAlgorithm::kDirect, false, capabilities),
              capabilities.avx2_fma ? Kind::kAVX2 : Kind::kNone);
  }
}

TEST(GemmBf16Dispatch, PreservesLayoutAndAlgorithmRestrictions) {
  using ml_cpu_compute::GemmAlgorithm;
  using ml_cpu_compute::detail::GemmBf16Implementation;
  for (const auto algorithm :
       {ml_cpu_compute::GemmAlgorithm::kGeneral, ml_cpu_compute::GemmAlgorithm::kDirect,
        ml_cpu_compute::GemmAlgorithm::kSkinnyM, ml_cpu_compute::GemmAlgorithm::kSkinnyN,
        ml_cpu_compute::GemmAlgorithm::kSplitK}) {
    EXPECT_EQ(
        ml_cpu_compute::detail::SelectGemmBf16Implementation(algorithm, true, {true, true, true}),
        GemmBf16Implementation::kNone);
  }
  for (const auto algorithm :
       {ml_cpu_compute::GemmAlgorithm::kSkinnyM, ml_cpu_compute::GemmAlgorithm::kSkinnyN,
        ml_cpu_compute::GemmAlgorithm::kSplitK}) {
    EXPECT_EQ(
        ml_cpu_compute::detail::SelectGemmBf16Implementation(algorithm, false, {true, true, true}),
        GemmBf16Implementation::kNone);
  }
}

TEST(GemmBf16Dispatch, GradualUnderflowUsesFloat32Arithmetic) {
  using ml_cpu_compute::detail::GemmBf16Capabilities;
  using Kind = ml_cpu_compute::detail::GemmBf16Implementation;
  for (unsigned mask = 0; mask < 8; ++mask) {
    SCOPED_TRACE(mask);
    const GemmBf16Capabilities capabilities{(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0};
    for (const auto algorithm :
         {ml_cpu_compute::GemmAlgorithm::kGeneral, ml_cpu_compute::GemmAlgorithm::kDirect}) {
      EXPECT_EQ(ml_cpu_compute::detail::SelectGemmBf16Implementation(algorithm, false, capabilities,
                                                                     true),
                capabilities.avx2_fma ? Kind::kAVX2 : Kind::kNone);
      EXPECT_EQ(
          ml_cpu_compute::detail::SelectGemmBf16Implementation(algorithm, true, capabilities, true),
          Kind::kNone);
    }
  }
}

TEST(GemmBf16Native, ScalarKernelMatchesReference) {
  // Portable scalar member: several row blocks (M > 6), exact-16 and tail N,
  // even and odd K, an empty K, ``trans_a``, and a non-unit alpha.
  CheckGemmBf16NativeDriver(false, 13, 16, 20, 1.0f, 501,
                            &ml_cpu_compute::GemmMicroTile_ScalarBf16);
  CheckGemmBf16NativeDriver(false, 20, 35, 41, 0.75f, 511,
                            &ml_cpu_compute::GemmMicroTile_ScalarBf16);
  CheckGemmBf16NativeDriver(true, 9, 19, 33, 0.5f, 521, &ml_cpu_compute::GemmMicroTile_ScalarBf16);
  CheckGemmBf16NativeDriver(false, 7, 5, 0, 1.0f, 531, &ml_cpu_compute::GemmMicroTile_ScalarBf16);
}

TEST(GemmBf16Native, CompactBPanelsCrossBlockingBoundaries) {
  // Each dimension spans three blocking chunks and leaves M/N/K tails.
  const ml_cpu_compute::GemmBlocking blocking{12, 16, 7, 6, 8};
  CheckGemmBf16NativeDriver(false, 25, 37, 19, 0.75f, 541,
                            &ml_cpu_compute::GemmMicroTile_ScalarBf16, &blocking);
  CheckGemmBf16NativeDriver(true, 25, 37, 20, 0.5f, 551, &ml_cpu_compute::GemmMicroTile_ScalarBf16,
                            &blocking);
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(GemmBf16Native, Avx2KernelSupportsSixRows) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma()) {
    GTEST_SKIP() << "CPU does not support AVX2/FMA";
  }
  CheckGemmBf16NativeDriver(false, 13, 19, 33, 0.75f, 561, &ml_cpu_compute::GemmMicroTile_AVX2BF16);
}
#endif

TEST(GemmBf16Native, Avx512Bf16KernelMatchesReferenceWhenSupported) {
  if (!ml_cpu_compute::CpuSupportsAvx512Bf16()) {
    GTEST_SKIP() << "CPU does not support AVX-512BF16";
  }
  // On capable hardware the public BFLOAT16 GEMM path dispatches these general
  // shapes to the native AVX-512BF16 kernel; assert it matches the reference for
  // the 16-lane paired body, the odd-K leftover, the scalar column tail, and a
  // transposed A.
  CheckGemmHalf(true, false, false, 20, 48, 40, false, 601); // N == 3 * 16, even K
  CheckGemmHalf(true, false, false, 20, 35, 41, true, 611);  // N tail, odd K
  CheckGemmHalf(true, true, false, 17, 19, 33, true, 621);   // trans_a, N tail, odd K
}

// Roadmap PR08.2: general BFLOAT16 shapes whose N spans several eight-lane
// native NEON column vectors and leaves the four-lane and scalar column tails,
// with M covering several register-row blocks and even/odd K. On an ARM build
// these exercise the native NEON BFLOAT16 kernel (the eight-, four-, and scalar
// column paths); elsewhere they keep the converting float32 fallback. Both must
// match the widen-then-float32 reference.
TEST(GemmHalf, BFloat16NeonNativeGeneralColumnTails) {
  CheckGemmHalf(true, false, false, 20, 48, 40, false, 671); // N == 6 * 8, even K
  CheckGemmHalf(true, false, false, 20, 37, 41, true, 681);  // N == 4 * 8 + 5 tail, odd K
  CheckGemmHalf(true, true, false, 17, 19, 33, true, 691);   // trans_a, N tail, odd K
}

// Roadmap PR08.3: general FLOAT16/BFLOAT16 shapes whose N spans several native
// SVE column vectors and leaves a predicated column tail, with M covering
// several register-row blocks and even/odd K. On an SVE build whose runtime
// vector length selects the SVE profile (at least 256 bits) these exercise the
// native SVE half kernels (the two-vector body and the ``svwhilelt`` predicated
// tail); shorter vectors keep the NEON kernel and every other target keeps the
// converting float32 fallback. All must match the widen-then-float32 reference.
TEST(GemmHalf, Float16SveNativeGeneralColumnTails) {
  CheckGemmHalf(false, false, false, 20, 48, 40, false, 741); // N spans several vectors, no tail
  CheckGemmHalf(false, false, false, 20, 37, 41, true, 751);  // predicated N tail, odd K
  CheckGemmHalf(false, true, false, 17, 19, 33, true, 761);   // trans_a, predicated N tail, odd K
}

TEST(GemmHalf, BFloat16SveNativeGeneralColumnTails) {
  CheckGemmHalf(true, false, false, 20, 48, 40, false, 771); // N spans several vectors, even K
  CheckGemmHalf(true, false, false, 20, 37, 41, true, 781);  // predicated N tail, odd K
  CheckGemmHalf(true, true, false, 17, 19, 33, true, 791);   // trans_a, predicated N tail, odd K
}

TEST(GemmBf16Native, AmxBf16KernelMatchesReferenceWhenSupported) {
  if (!ml_cpu_compute::AmxTileStateAvailable() || !ml_cpu_compute::CpuSupportsAmxBf16()) {
    GTEST_SKIP() << "CPU does not support AMX-BF16 tile state";
  }
  // On capable hardware the public BFLOAT16 GEMM path dispatches these general
  // shapes to the native AMX-BF16 tile kernel; assert it matches the reference
  // for a full 16x16 tile, the row/column/K tails that must be zero-padded into
  // the fixed tiles, and a transposed A.
  CheckGemmHalf(true, false, false, 32, 32, 32, false, 701); // exact tiles, even K
  CheckGemmHalf(true, false, false, 20, 35, 41, true, 711);  // row/col/K tails
  CheckGemmHalf(true, true, false, 17, 19, 33, true, 721);   // trans_a, tails, odd K
}

TEST(GemmHalf, EmptyKGivesBiasOnly) {
  const std::size_t M = 3, N = 4, K = 0;
  const auto bias_f = RandomVector(M * N, 301);
  const auto bias_bits = NarrowHalf(bias_f, false);
  const auto bias_round = WidenHalf(bias_bits, false);

  std::vector<std::uint16_t> out_bits(M * N, 0);
  std::vector<float> workspace(M * N, -1.0f);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.bias = bias_round.data();
  epilogue.bias_layout = ml_cpu_compute::GemmBroadcast::kMatrix;
  epilogue.beta = 2.0f;
  epilogue.output_conversion = ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = out_bits.data();
  ml_cpu_compute::GemmHalfWithEpilogue(false, false, false, M, N, K, 1.0f, nullptr, nullptr,
                                       epilogue, workspace.data());

  const auto out = WidenHalf(out_bits, false);
  for (std::size_t i = 0; i < M * N; ++i) {
    EXPECT_NEAR(out[i], 2.0f * bias_round[i], 8e-3f * std::max(1.0f, std::abs(bias_round[i])))
        << "i=" << i;
  }
}

TEST(GemmHalf, Float16GemvSkinnyNMatchesReference) {
  // N == 1 selects the skinny-N (K-vectorized GEMV) algorithm, which now reads
  // the half operands directly instead of widening the full A and B tensors.
  CheckGemmHalf(false, false, false, 200, 1, 300, false, 301);
  CheckGemmHalf(false, false, true, 200, 1, 300, false, 311);
  CheckGemmHalf(false, true, false, 64, 1, 128, true, 321);
}

TEST(GemmHalf, Float16GemvSkinnyMMatchesReference) {
  // M == 1 selects the skinny-M (N-vectorized GEMV) algorithm.
  CheckGemmHalf(false, false, false, 1, 200, 300, false, 331);
  CheckGemmHalf(false, false, true, 1, 200, 300, false, 341);
  CheckGemmHalf(false, true, false, 1, 64, 128, true, 351);
}

TEST(GemmHalf, Float16SplitKMatchesReference) {
  // A tiny output with a very deep K selects the split-K algorithm.
  CheckGemmHalf(false, false, false, 2, 2, 4096, false, 356);
  CheckGemmHalf(false, false, false, 8, 4, 4096, false, 361);
  CheckGemmHalf(false, false, false, 4, 4, 5000, true, 371);
}

TEST(GemmHalf, Float16DirectSmallKMatchesReference) {
  // K <= 32 with no transpose selects the direct small-K path.
  CheckGemmHalf(false, false, false, 32, 128, 16, false, 380);
  CheckGemmHalf(false, false, false, 40, 48, 16, false, 381);
  CheckGemmHalf(false, false, false, 40, 48, 31, true, 391);
}

TEST(GemmHalf, BFloat16AlgorithmVariantsMatchReference) {
  CheckGemmHalf(true, false, false, 200, 1, 300, false, 401); // skinny-N
  CheckGemmHalf(true, false, false, 1, 200, 300, false, 411); // skinny-M
  CheckGemmHalf(true, false, false, 2, 2, 4097, false, 416);  // narrow split-K
  CheckGemmHalf(true, false, false, 8, 4, 4096, false, 421);  // split-K
  CheckGemmHalf(true, false, false, 32, 128, 16, false, 430); // AVX2 direct
  CheckGemmHalf(true, false, false, 40, 48, 16, true, 431);   // direct small-K
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(GemmHalf, Avx2OutputNarrowingMatchesScalarConversion) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2) {
    GTEST_SKIP() << "AVX2 is not available.";
  }
  const std::vector<float> values = {
      0.0f,
      -0.0f,
      1.0f,
      -1.0f,
      std::numeric_limits<float>::min(),
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::bit_cast<float>(std::uint32_t{0x7f800001u}),
      std::bit_cast<float>(std::uint32_t{0xffc12345u}),
      1.00048828125f,
      1.00146484375f,
      3.14159265f,
      -2.71828183f,
      65504.0f,
      65520.0f,
  };
  std::vector<std::uint16_t> actual(values.size());
  ml_cpu_compute::GemmConvertFloat32ToBFloat16_AVX2(values.data(), actual.data(), values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(actual[i], ml_cpu_compute::detail::FloatToBFloat16Bits(values[i])) << "i=" << i;
  }

#ifdef ML_CPU_COMPUTE_HAVE_F16C
  if (!ml_cpu_compute::CpuSupportsF16C()) {
    return;
  }
  ml_cpu_compute::GemmConvertFloat32ToFloat16_F16C(values.data(), actual.data(), values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(actual[i], ml_cpu_compute::detail::FloatToFloat16Bits(values[i])) << "i=" << i;
  }
#endif
}

#ifdef ML_CPU_COMPUTE_HAVE_F16C
TEST(GemmHalf, Avx2Float16BiasNarrowingCoversBroadcastsAndTails) {
  if (ml_cpu_compute::DetectSimdLevel() < ml_cpu_compute::SimdLevel::kAVX2 ||
      !ml_cpu_compute::CpuSupportsFma() || !ml_cpu_compute::CpuSupportsF16C()) {
    GTEST_SKIP() << "AVX2/FMA/F16C is not available.";
  }
  constexpr std::size_t rows = 3;
  constexpr std::size_t columns = 13;
  constexpr float beta = -0.75f;
  std::vector<float> values(rows * columns);
  std::vector<float> matrix_bias(rows * columns);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 3.0f;
    matrix_bias[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 5.0f;
  }
  values[8] = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> scalar_bias = {1.25f};
  const std::vector<float> row_bias(matrix_bias.begin(), matrix_bias.begin() + columns);
  const std::vector<float> column_bias = {-0.5f, 0.25f, 1.5f};
  struct Case {
    const float *bias;
    std::size_t row_stride;
    std::size_t column_stride;
  };
  for (const Case test_case : {
           Case{scalar_bias.data(), 0, 0},
           Case{row_bias.data(), 0, 1},
           Case{column_bias.data(), 1, 0},
           Case{matrix_bias.data(), columns, 1},
       }) {
    std::vector<std::uint16_t> actual(rows * columns);
    ml_cpu_compute::GemmAddBiasConvertFloat32ToFloat16_F16C(
        values.data(), test_case.bias, actual.data(), rows, columns, beta, test_case.row_stride,
        test_case.column_stride);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t column = 0; column < columns; ++column) {
        const std::size_t index = row * columns + column;
        const float bias =
            test_case.bias[row * test_case.row_stride + column * test_case.column_stride];
        EXPECT_EQ(actual[index],
                  ml_cpu_compute::detail::FloatToFloat16Bits(values[index] + beta * bias))
            << "row=" << row << " column=" << column;
      }
    }

    const std::size_t bias_size =
        test_case.row_stride == columns
            ? rows * columns
            : (test_case.column_stride == 1 ? columns
                                            : (test_case.row_stride == 1 ? rows : std::size_t{1}));
    std::vector<std::uint16_t> half_bias(bias_size);
    for (std::size_t i = 0; i < bias_size; ++i) {
      half_bias[i] = ml_cpu_compute::detail::FloatToFloat16Bits(test_case.bias[i]);
    }
    ml_cpu_compute::GemmAddFloat16BiasConvertFloat32ToFloat16_F16C(
        values.data(), half_bias.data(), actual.data(), rows, columns, beta, test_case.row_stride,
        test_case.column_stride);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t column = 0; column < columns; ++column) {
        const std::size_t index = row * columns + column;
        const std::size_t bias_index =
            row * test_case.row_stride + column * test_case.column_stride;
        const float bias = ml_cpu_compute::detail::Float16BitsToFloat(half_bias[bias_index]);
        EXPECT_EQ(actual[index],
                  ml_cpu_compute::detail::FloatToFloat16Bits(values[index] + beta * bias))
            << "half bias row=" << row << " column=" << column;
      }
    }
  }
}
#endif
#endif

namespace {

// Confirms the FP16/BF16 path never allocates enough space to widen its larger
// operand in full. Native kernels use a separate compact blocking profile, so
// their bounded panel allocation need not match the float32 path's panel size.
void CheckHalfNoExpandedOperand(bool is_bfloat16, std::size_t M, std::size_t N, std::size_t K,
                                unsigned seed) {
  const auto a_f = RandomVector(M * K, seed);
  const auto b_f = RandomVector(K * N, seed + 1);
  const auto a_bits = NarrowHalf(a_f, is_bfloat16);
  const auto b_bits = NarrowHalf(b_f, is_bfloat16);

  std::vector<float> y_half(M * N, 0.0f);
  std::vector<std::uint16_t> out_bits(M * N, 0);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = is_bfloat16 ? ml_cpu_compute::GemmOutputConversion::kBFloat16
                                           : ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = out_bits.data();
  const std::size_t half_peak = PeakAllocationBytes([&] {
    ml_cpu_compute::GemmHalfWithEpilogue(is_bfloat16, false, false, M, N, K, 1.0f, a_bits.data(),
                                         b_bits.data(), epilogue, y_half.data());
  });

  const std::size_t expanded_operand_bytes = std::max(M * K, K * N) * sizeof(float);
  EXPECT_LT(half_peak, expanded_operand_bytes)
      << "half path allocated a full expanded operand for M=" << M << " N=" << N << " K=" << K;
}

} // namespace

TEST(GemmHalf, Float16AlgorithmsDoNotWidenOperands) {
  CheckHalfNoExpandedOperand(false, 512, 1, 256, 501); // skinny-N GEMV
  CheckHalfNoExpandedOperand(false, 1, 512, 256, 511); // skinny-M GEMV
  CheckHalfNoExpandedOperand(false, 8, 2, 49152, 521); // split-K
  // Exceed the maximum 512-element K panel even with SSE2 blocking.
  CheckHalfNoExpandedOperand(false, 8, 768, 1024, 531); // general blocked
}

TEST(GemmHalf, BFloat16AlgorithmsDoNotWidenOperands) {
  CheckHalfNoExpandedOperand(true, 512, 1, 256, 541);  // skinny-N GEMV
  CheckHalfNoExpandedOperand(true, 1, 512, 256, 551);  // skinny-M GEMV
  CheckHalfNoExpandedOperand(true, 8, 2, 49152, 561);  // split-K
  CheckHalfNoExpandedOperand(true, 8, 768, 1024, 571); // general blocked
}

TEST(GemmHalf, Bfloat16SubnormalOperandsMatchFloat32) {
  onnx_light_cpu::test::ScopedX86GradualUnderflow gradual_underflow;
  constexpr std::size_t m = 17, n = 19, k = 129;
  constexpr std::uint16_t input_pairs[][2] = {
      {0x0010, 0x7e80}, {0x0001, 0x7e80}, {0x007f, 0x7e80}, {0x8010, 0x7e80}, {0x8001, 0x7e80},
      {0x807f, 0x7e80}, {0x0000, 0x7e80}, {0x8000, 0x7e80}, {0x0080, 0x7e80}, {0x0080, 0x3e80},
      {0x0010, 0x3e80}, {0x2380, 0x2380}, {0x237f, 0x2380}};
  for (bool trans_a : {false, true}) {
    for (bool trans_b : {false, true}) {
      const ml_cpu_compute::GemmHalfPlan half_plan({true, trans_a, trans_b, m, n, k});
      const ml_cpu_compute::GemmPlan<float> reference({trans_a, trans_b, m, n, k});
      for (const auto &[bits, large_bits] : input_pairs) {
        for (bool small_b : {false, true}) {
          SCOPED_TRACE(trans_a);
          SCOPED_TRACE(trans_b);
          SCOPED_TRACE(bits);
          SCOPED_TRACE(small_b);
          const std::vector<std::uint16_t> a(m * k, small_b ? large_bits : bits);
          const std::vector<std::uint16_t> b(k * n, small_b ? bits : large_bits);
          const auto a_float = WidenHalf(a, true);
          const auto b_float = WidenHalf(b, true);
          std::vector<float> actual(m * n), expected(m * n);
          reference.Execute(a_float.data(), b_float.data(), nullptr, expected.data());
          half_plan.Execute(a.data(), b.data(), {}, actual.data());
          for (std::size_t i = 0; i < actual.size(); ++i) {
            ASSERT_FLOAT_EQ(actual[i], expected[i]) << i;
          }
        }
      }
    }
  }
}

TEST(GemmHalf, Bfloat16SubnormalAtOperandTailMatchesFloat32) {
  onnx_light_cpu::test::ScopedX86GradualUnderflow gradual_underflow;
  constexpr std::size_t m = 17, n = 19, k = 129;
  const ml_cpu_compute::GemmHalfPlan half_plan({true, false, false, m, n, k});
  const ml_cpu_compute::GemmPlan<float> reference({false, false, m, n, k});
  for (bool small_b : {false, true}) {
    SCOPED_TRACE(small_b);
    std::vector<std::uint16_t> a(m * k, small_b ? 0x7e80 : 0);
    std::vector<std::uint16_t> b(k * n, small_b ? 0 : 0x7e80);
    (small_b ? b : a).back() = 0x0010;
    const auto a_float = WidenHalf(a, true);
    const auto b_float = WidenHalf(b, true);
    std::vector<float> actual(m * n), expected(m * n);
    reference.Execute(a_float.data(), b_float.data(), nullptr, expected.data());
    half_plan.Execute(a.data(), b.data(), {}, actual.data());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      ASSERT_FLOAT_EQ(actual[i], expected[i]) << i;
    }
  }
}

TEST(GemmHalf, Bfloat16UnderflowCheckPreservesEmptyInputs) {
  for (const auto &[m, n] : {std::pair{0u, 19u}, std::pair{17u, 0u}}) {
    ml_cpu_compute::detail::GemmHalfPlanned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        true, false, false, m, n, 129, 1.0f, nullptr, nullptr, nullptr);
  }
  std::vector<float> output(17 * 19, 1.0f);
  ml_cpu_compute::detail::GemmHalfPlanned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
      true, false, false, 17, 19, 0, 1.0f, nullptr, nullptr, output.data());
  for (const float value : output) {
    EXPECT_EQ(value, 0.0f);
  }
}

TEST(GemmFloat32, DynamicBUsesBoundedWorkerLocalPacking) {
  constexpr std::size_t M = 128;
  constexpr std::size_t N = 512;
  constexpr std::size_t K = 256;
  const ml_cpu_compute::GemmBlocking blocking{32, 1024, 256, 4, 16};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ThreadedExecutor::Run};
  const std::vector<float> A(M * K, 1.0f);
  const std::vector<float> B(K * N, 1.0f);
  std::vector<float> Y(M * N);

  const std::size_t peak_allocation = PeakAllocationBytes([&] {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(), &blocking);
  });

  // The caller reserves all callback-local packing slices in one allocation.
  EXPECT_LE(peak_allocation,
            static_cast<std::size_t>(view.effective_threads) * K * 64 * sizeof(float));
  EXPECT_LT(peak_allocation, K * N * sizeof(float));
  EXPECT_GT(executor.maximum_blocks.load(std::memory_order_relaxed), 1u);
  for (float value : Y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K));
  }
}

TEST(GemmFloat32, SingleMicroPanelDoesNotCopyContiguousOperands) {
  constexpr std::size_t M = 17;
  constexpr std::size_t K = 129;
  const ml_cpu_compute::GemmBlocking blocking{32, 64, K, 4, 16};
  const auto A = RandomVector(M * K, 601);
  for (std::size_t N : {15u, 16u, 17u, 31u, 32u}) {
    SCOPED_TRACE(N);
    const auto B = RandomVector(K * N, 602);
    const auto C = RandomVector(M * N, 603);
    const auto expected = ReferenceGemm<float>(false, false, M, N, K, 0.75f, A, B, -0.5f, &C);
    std::vector<float> Y(M * N, std::numeric_limits<float>::quiet_NaN());
    const std::size_t peak = PeakAllocationBytes([&] {
      ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
          false, false, M, N, K, 0.75f, A.data(), B.data(), -0.5f, C.data(), Y.data(), &blocking);
    });
    EXPECT_EQ(peak, 0u);
    for (std::size_t i = 0; i < Y.size(); ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-3f) << "i=" << i;
    }
  }
}

TEST(GemmFloat32, FusedFullDepthPackingDoesNotCopyA) {
  constexpr std::size_t M = 127;
  constexpr std::size_t N = 513;
  constexpr std::size_t K = 256;
  const ml_cpu_compute::GemmBlocking blocking{128, 1024, K, 4, 16};
  const auto A = RandomVector(M * K, 611);
  const auto C = RandomVector(M * N, 613);
  for (bool trans_b : {false, true}) {
    SCOPED_TRACE(trans_b);
    const auto B = RandomVector(K * N, 612);
    const auto expected = ReferenceGemm<float>(false, trans_b, M, N, K, 0.75f, A, B, -0.5f, &C);
    std::vector<float> Y(M * N, std::numeric_limits<float>::quiet_NaN());
    const std::size_t peak = PeakAllocationBytes([&] {
      ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
          false, trans_b, M, N, K, 0.75f, A.data(), B.data(), -0.5f, C.data(), Y.data(), &blocking);
    });
    const std::size_t column_block =
        ml_cpu_compute::detail::SelectGemmColumnBlock(blocking, sizeof(float));
    EXPECT_LE(peak, K * column_block * sizeof(float));
    for (std::size_t i = 0; i < Y.size(); ++i) {
      EXPECT_NEAR(Y[i], expected[i], 1e-3f) << "i=" << i;
    }
  }
}

TEST(GemmFloat32, SmallMicroPanelGridKeepsPackingBounded) {
  constexpr std::size_t M = 300;
  constexpr std::size_t N = 600;
  constexpr std::size_t K = 256;
  const ml_cpu_compute::GemmBlocking blocking{64, 200, 128, 4, 16};
  ThreadedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ThreadedExecutor::Run};
  const std::vector<float> A(M * K, 1.0f);
  const std::vector<float> B(K * N, 1.0f);
  std::vector<float> Y(M * N);

  const std::size_t peak_allocation = PeakAllocationBytes([&] {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(), &blocking);
  });

  EXPECT_LT(peak_allocation, K * N * sizeof(float));
  EXPECT_GT(executor.maximum_blocks.load(std::memory_order_relaxed), 1u);
  for (float value : Y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K));
  }
}

TEST(GemmFloat32, DynamicBUsesAllParticipantsWithTrailingNcPanel) {
  constexpr std::size_t M = 64;
  constexpr std::size_t N = 600;
  constexpr std::size_t K = 256;
  const ml_cpu_compute::GemmBlocking blocking{64, 512, 256, 4, 16};
  const std::vector<float> A(M * K, 1.0f);
  const std::vector<float> B(K * N, 1.0f);
  std::vector<float> Y(M * N);
  ProductiveExecutor executor{Y.data(), Y.size()};
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ProductiveExecutor::Run};

  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmFloat32Planned<ml_cpu_compute::GemmAlgorithm::kGeneral>(
        false, false, M, N, K, 1.0f, A.data(), B.data(), 0.0f, nullptr, Y.data(), &blocking);
  }

  EXPECT_EQ(executor.productive_blocks, 4u);
  for (float value : Y) {
    EXPECT_FLOAT_EQ(value, static_cast<float>(K));
  }
}

namespace {

// Independent scalar reference for the contiguous 2D ``MatMulInteger`` used by
// the INT8 dot-product differential tests. It reproduces the ONNX INT32
// accumulation (wrapping modulo 2^32) directly from raw bytes so the shared
// ``IntegerMatMul2D`` dispatch -- the native ARM NEON ``UDOT`` kernel on capable
// AArch64, the native x86 AVX-512 VNNI kernel on capable x86, the portable
// scalar reduction elsewhere -- is checked against it.
std::vector<std::int32_t> ReferenceMatMulInteger(const std::vector<std::uint8_t> &a, bool a_signed,
                                                 const std::vector<std::uint8_t> &b, bool b_signed,
                                                 std::size_t m, std::size_t n, std::size_t k,
                                                 const std::vector<std::int32_t> &a_zero_points,
                                                 const std::vector<std::int32_t> &b_zero_points) {
  const auto read = [](const std::vector<std::uint8_t> &data, std::size_t index,
                       bool is_signed) -> std::int32_t {
    return is_signed ? static_cast<std::int32_t>(static_cast<std::int8_t>(data[index]))
                     : static_cast<std::int32_t>(data[index]);
  };
  std::vector<std::int32_t> out(m * n, 0);
  for (std::size_t row = 0; row < m; ++row) {
    const std::int32_t az = a_zero_points.size() == 1 ? a_zero_points[0] : a_zero_points[row];
    for (std::size_t col = 0; col < n; ++col) {
      const std::int32_t bz = b_zero_points.size() == 1 ? b_zero_points[0] : b_zero_points[col];
      std::uint32_t accumulator = 0;
      for (std::size_t depth = 0; depth < k; ++depth) {
        const std::int32_t av = read(a, row * k + depth, a_signed) - az;
        const std::int32_t bv = read(b, depth * n + col, b_signed) - bz;
        accumulator += static_cast<std::uint32_t>(av * bv);
      }
      out[row * n + col] = static_cast<std::int32_t>(accumulator);
    }
  }
  return out;
}

std::vector<std::uint8_t> RandomBytes(std::size_t count, unsigned seed) {
  std::mt19937 engine(seed);
  std::uniform_int_distribution<int> dist(0, 255);
  std::vector<std::uint8_t> data(count);
  for (auto &value : data) {
    value = static_cast<std::uint8_t>(dist(engine));
  }
  return data;
}

std::vector<std::int32_t> RandomZeroPoints(std::size_t count, bool is_signed, unsigned seed) {
  std::mt19937 engine(seed);
  std::uniform_int_distribution<int> dist(is_signed ? -128 : 0, is_signed ? 127 : 255);
  std::vector<std::int32_t> data(count);
  for (auto &value : data) {
    value = dist(engine);
  }
  return data;
}

// Runs the shared dispatch over random operands and compares against the
// independent scalar reference. ``per_axis`` selects per-row (A) / per-column
// (B) zero points instead of a single shared value; a K that is not a multiple
// of 16 exercises the ``UDOT`` scalar tail.
void CheckIntegerMatMul2D(bool a_signed, bool b_signed, std::size_t m, std::size_t n, std::size_t k,
                          bool per_axis, unsigned seed) {
  const auto a = RandomBytes(m * k, seed);
  const auto b = RandomBytes(k * n, seed + 1);
  const auto a_zp = RandomZeroPoints(per_axis ? m : 1, a_signed, seed + 2);
  const auto b_zp = RandomZeroPoints(per_axis ? n : 1, b_signed, seed + 3);

  const auto expected = ReferenceMatMulInteger(a, a_signed, b, b_signed, m, n, k, a_zp, b_zp);

  std::vector<std::int32_t> actual(m * n, -1);
  ml_cpu_compute::IntegerMatMul2D(
      a.data(), a_signed, b.data(), b_signed, actual.data(), static_cast<std::int64_t>(m),
      static_cast<std::int64_t>(n), static_cast<std::int64_t>(k), a_zp.data(),
      static_cast<std::int64_t>(a_zp.size()), b_zp.data(), static_cast<std::int64_t>(b_zp.size()));
  ASSERT_EQ(actual, expected);
}

} // namespace

// Roadmap PR09.2 / PR09.3: the contiguous 2D MatMulInteger dispatch must match
// the scalar reference for every signedness combination, scalar and per-axis
// zero points, and a K that leaves a UDOT scalar tail. On capable AArch64 these
// exercise the native NEON dot-product kernel, on capable x86 the AVX-512 VNNI
// kernel; capable AMX-INT8 x86 runs the 16x16 AMX tiles first; every other
// target exercises the portable scalar reduction the kernel shares.
TEST(IntegerMatMul2D, MatchesScalarReferenceAcrossSignednessAndZeroPoints) {
  CheckIntegerMatMul2D(false, false, 5, 7, 64, false, 4001); // uint8 x uint8, aligned K
  CheckIntegerMatMul2D(true, true, 5, 7, 64, false, 4011);   // int8 x int8, aligned K
  CheckIntegerMatMul2D(false, true, 6, 9, 50, false, 4021);  // uint8 x int8, K tail
  CheckIntegerMatMul2D(true, false, 9, 6, 50, false, 4031);  // int8 x uint8, K tail
  CheckIntegerMatMul2D(false, false, 8, 8, 37, true, 4041);  // per-axis zero points, K tail
  CheckIntegerMatMul2D(true, true, 8, 8, 37, true, 4051);    // per-axis zero points, K tail
  CheckIntegerMatMul2D(false, true, 7, 5, 3, true, 4061);    // K below one UDOT vector
  CheckIntegerMatMul2D(true, false, 1, 1, 128, false, 4071); // single output, wide K
  CheckIntegerMatMul2D(false, true, 17, 19, 67, true, 4081); // AMX row/column/K tails
}

namespace {

using ml_cpu_compute::GemmFloat8Format;
using ml_cpu_compute::detail::Float8BitsToFloat;
using ml_cpu_compute::detail::Float8Format;

Float8Format ToDetailFormat(ml_cpu_compute::GemmFloat8Format format) {
  return static_cast<Float8Format>(format);
}

float ReferenceFloat8Bits(Float8Format format, std::uint8_t value) {
  const unsigned sign = value >> 7;
  unsigned exponent_bits;
  unsigned mantissa_bits;
  int bias;
  bool fnuz;
  bool ieee;
  switch (format) {
  case Float8Format::kE4M3FN:
    exponent_bits = 4;
    mantissa_bits = 3;
    bias = 7;
    fnuz = false;
    ieee = false;
    break;
  case Float8Format::kE4M3FNUZ:
    exponent_bits = 4;
    mantissa_bits = 3;
    bias = 8;
    fnuz = true;
    ieee = false;
    break;
  case Float8Format::kE5M2:
    exponent_bits = 5;
    mantissa_bits = 2;
    bias = 15;
    fnuz = false;
    ieee = true;
    break;
  case Float8Format::kE5M2FNUZ:
    exponent_bits = 5;
    mantissa_bits = 2;
    bias = 16;
    fnuz = true;
    ieee = false;
    break;
  }

  const unsigned exponent = (value >> mantissa_bits) & ((1u << exponent_bits) - 1u);
  const unsigned mantissa = value & ((1u << mantissa_bits) - 1u);
  const std::uint32_t float_sign = sign << 31;
  if (fnuz && exponent == 0u && mantissa == 0u && sign != 0u) {
    return std::bit_cast<float>(0xffc00000u);
  }
  if (!fnuz && !ieee && exponent == (1u << exponent_bits) - 1u &&
      mantissa == (1u << mantissa_bits) - 1u) {
    return std::bit_cast<float>(float_sign | 0x7fc00000u);
  }
  if (ieee && exponent == (1u << exponent_bits) - 1u) {
    return mantissa == 0u ? std::bit_cast<float>(float_sign | 0x7f800000u)
                          : std::bit_cast<float>(float_sign | 0x7fc00000u);
  }

  const float magnitude =
      exponent == 0u
          ? std::ldexp(static_cast<float>(mantissa), 1 - bias - static_cast<int>(mantissa_bits))
          : std::ldexp(static_cast<float>((1u << mantissa_bits) + mantissa),
                       static_cast<int>(exponent) - bias - static_cast<int>(mantissa_bits));
  return sign == 0u ? magnitude : -magnitude;
}

// Generates finite Float8 inputs for GEMM by cycling through every byte
// encoding. Non-finite encodings are replaced with zero; their exact decoding
// and propagation are covered separately.
std::vector<std::uint8_t> SequentialFiniteFloat8Bytes(std::size_t size, unsigned seed,
                                                      ml_cpu_compute::GemmFloat8Format format) {
  const Float8Format fmt = ToDetailFormat(format);
  std::vector<std::uint8_t> bytes(size);
  for (std::size_t i = 0; i < size; ++i) {
    auto candidate = static_cast<std::uint8_t>((i + seed) & 0xFF);
    if (!std::isfinite(Float8BitsToFloat(fmt, candidate))) {
      candidate = 0;
    }
    bytes[i] = candidate;
  }
  return bytes;
}

std::vector<float> DecodeFloat8Vector(const std::vector<std::uint8_t> &bytes,
                                      ml_cpu_compute::GemmFloat8Format format) {
  const Float8Format fmt = ToDetailFormat(format);
  std::vector<float> out(bytes.size());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    out[i] = Float8BitsToFloat(fmt, bytes[i]);
  }
  return out;
}

// Runs the Float8 GEMM path (Roadmap PR09.5) for ``format`` and compares
// ``alpha * op(A) @ op(B)`` against the reference computed on the exact decoded
// float32 values. Exercises the per-format decode-while-packing path (including
// the vectorized table gather on the contiguous copies and the per-element
// decode on the transposed gathers), the column and K tails, and the algorithm
// the driver selects for the shape.
void CheckGemmFloat8(ml_cpu_compute::GemmFloat8Format format, bool trans_a, bool trans_b,
                     std::size_t M, std::size_t N, std::size_t K, float alpha, unsigned seed) {
  const auto a_bytes = SequentialFiniteFloat8Bytes(trans_a ? K * M : M * K, seed, format);
  const auto b_bytes = SequentialFiniteFloat8Bytes(trans_b ? N * K : K * N, seed + 1, format);
  const auto a_f = DecodeFloat8Vector(a_bytes, format);
  const auto b_f = DecodeFloat8Vector(b_bytes, format);
  // Reference in double so the comparison is against the exact math, and an
  // accumulation-magnitude scale (sum of absolute products) so the tolerance
  // absorbs the float rounding a reordered reduction (e.g. split-K) incurs when
  // the sequential byte sweep decodes large-magnitude Float8 values that cancel.
  std::vector<double> a_d(a_f.begin(), a_f.end());
  std::vector<double> b_d(b_f.begin(), b_f.end());
  const auto expected =
      ReferenceGemm<double>(trans_a, trans_b, M, N, K, alpha, a_d, b_d, 0.0, nullptr);

  std::vector<double> scale(M * N, 0.0);
  for (std::size_t m = 0; m < M; ++m) {
    for (std::size_t n = 0; n < N; ++n) {
      double s = 0.0;
      for (std::size_t k = 0; k < K; ++k) {
        const double a = trans_a ? a_d[k * M + m] : a_d[m * K + k];
        const double b = trans_b ? b_d[n * K + k] : b_d[k * N + n];
        s += std::abs(a * b);
      }
      scale[m * N + n] = std::abs(static_cast<double>(alpha)) * s;
    }
  }

  std::vector<float> workspace(M * N, -1.0f);
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  ml_cpu_compute::GemmFloat8WithEpilogue(format, trans_a, trans_b, M, N, K, alpha, a_bytes.data(),
                                         b_bytes.data(), epilogue, workspace.data());

  for (std::size_t i = 0; i < M * N; ++i) {
    const double operations = static_cast<double>(K + 2);
    const double epsilon = static_cast<double>(std::numeric_limits<float>::epsilon());
    const double gamma = operations * epsilon / (1.0 - operations * epsilon);
    const double tol = std::max(1e-6, 4.0 * gamma * scale[i]);
    EXPECT_NEAR(static_cast<double>(workspace[i]), expected[i], tol) << "i=" << i;
  }
}

} // namespace

// Roadmap PR09.5: each Float8 format decodes bit for bit like the reference
// ml_dtypes / ONNX conversion, including zero, the smallest subnormal, a normal
// value, the format maximum, a negative value, and the format-specific NaN.
TEST(GemmFloat8, DecodeMatchesReference) {
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FN, 0x00), 0.0f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FN, 0x01), 0.001953125f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FN, 0x38), 1.0f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FN, 0x7e), 448.0f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FN, 0xc0), -2.0f);
  EXPECT_TRUE(std::isnan(Float8BitsToFloat(Float8Format::kE4M3FN, 0x7f)));
  EXPECT_TRUE(std::isnan(Float8BitsToFloat(Float8Format::kE4M3FN, 0xff)));

  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FNUZ, 0x01), 0.0009765625f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FNUZ, 0x40), 1.0f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE4M3FNUZ, 0x7e), 224.0f);
  EXPECT_TRUE(std::isnan(Float8BitsToFloat(Float8Format::kE4M3FNUZ, 0x80)));

  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE5M2, 0x01), 1.52587890625e-05f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE5M2, 0x40), 2.0f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE5M2, 0x78), 32768.0f);
  EXPECT_TRUE(std::isinf(Float8BitsToFloat(Float8Format::kE5M2, 0x7c)));
  EXPECT_TRUE(std::isnan(Float8BitsToFloat(Float8Format::kE5M2, 0x7e)));

  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE5M2FNUZ, 0x40), 1.0f);
  EXPECT_EQ(Float8BitsToFloat(Float8Format::kE5M2FNUZ, 0x78), 16384.0f);
  EXPECT_TRUE(std::isnan(Float8BitsToFloat(Float8Format::kE5M2FNUZ, 0x80)));
}

TEST(GemmFloat8, DecodeAllBytePatternsMatchesReference) {
  for (Float8Format format : {Float8Format::kE4M3FN, Float8Format::kE4M3FNUZ, Float8Format::kE5M2,
                              Float8Format::kE5M2FNUZ}) {
    for (unsigned value = 0; value < 256; ++value) {
      const float actual = Float8BitsToFloat(format, static_cast<std::uint8_t>(value));
      const float expected = ReferenceFloat8Bits(format, static_cast<std::uint8_t>(value));
      EXPECT_EQ(std::bit_cast<std::uint32_t>(actual), std::bit_cast<std::uint32_t>(expected))
          << "format=" << static_cast<int>(format) << ", value=" << value;
    }
  }
}

TEST(GemmFloat8, NonFiniteInputsPropagate) {
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  float output = 0.0f;
  const std::uint8_t one_e4m3fn = 0x38;
  const std::uint8_t nan_e4m3fn = 0x7f;
  ml_cpu_compute::GemmFloat8WithEpilogue(ml_cpu_compute::GemmFloat8Format::kE4M3FN, false, false, 1,
                                         1, 1, 1.0f, &nan_e4m3fn, &one_e4m3fn, epilogue, &output);
  EXPECT_TRUE(std::isnan(output));

  const std::uint8_t one_e5m2 = 0x3c;
  const std::uint8_t infinity_e5m2 = 0x7c;
  ml_cpu_compute::GemmFloat8WithEpilogue(ml_cpu_compute::GemmFloat8Format::kE5M2, false, false, 1,
                                         1, 1, 1.0f, &infinity_e5m2, &one_e5m2, epilogue, &output);
  EXPECT_TRUE(std::isinf(output));
  EXPECT_GT(output, 0.0f);
}

TEST(GemmFloat8, RejectsUnknownFormat) {
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  const std::uint8_t value = 0;
  float output = 0.0f;
  EXPECT_THROW(ml_cpu_compute::GemmFloat8WithEpilogue(
                   static_cast<ml_cpu_compute::GemmFloat8Format>(99), false, false, 1, 1, 1, 1.0f,
                   &value, &value, epilogue, &output),
               std::invalid_argument);
}

// Roadmap PR10.2 correctness gate: every Float8 format runs the same transpose,
// tail, and algorithm corpus on each CI architecture. This exercises scalar and
// native packing/GEMM paths without allowing one format to cover gaps for the
// other three.
TEST(GemmFloat8, Float8CorrectnessGateCorpus) {
  const std::array<ml_cpu_compute::GemmFloat8Format, 4> formats = {
      ml_cpu_compute::GemmFloat8Format::kE4M3FN, ml_cpu_compute::GemmFloat8Format::kE4M3FNUZ,
      ml_cpu_compute::GemmFloat8Format::kE5M2, ml_cpu_compute::GemmFloat8Format::kE5M2FNUZ};
  CheckGemmFloat8(ml_cpu_compute::GemmFloat8Format::kE4M3FN, false, false, 17, 37, 45, 1.0f, 5001);
  CheckGemmFloat8(ml_cpu_compute::GemmFloat8Format::kE4M3FNUZ, false, false, 19, 33, 40, 0.75f,
                  5011);
  CheckGemmFloat8(ml_cpu_compute::GemmFloat8Format::kE5M2, false, false, 20, 48, 40, 1.0f, 5021);
  CheckGemmFloat8(ml_cpu_compute::GemmFloat8Format::kE5M2FNUZ, false, false, 33, 70, 66, 0.5f,
                  5031);

  unsigned seed = 5001;
  for (ml_cpu_compute::GemmFloat8Format format : formats) {
    CheckGemmFloat8(format, false, false, 17, 37, 45, 0.75f, seed++); // general, N/K tails
    for (bool trans_a : {false, true}) {
      for (bool trans_b : {false, true}) {
        CheckGemmFloat8(format, trans_a, trans_b, 6, 5, 7, 1.0f, seed++);
      }
    }
    CheckGemmFloat8(format, false, false, 12, 1, 40, 1.0f, seed++);  // skinny-N
    CheckGemmFloat8(format, false, false, 1, 12, 40, 0.75f, seed++); // skinny-M
    CheckGemmFloat8(format, false, false, 2, 2, 512, 1.0f, seed++);  // split-K
    CheckGemmFloat8(format, false, false, 3, 3, 4, 1.0f, seed++);    // direct
    CheckGemmFloat8(format, false, false, 5, 7, 0, 1.0f, seed++);    // empty K
  }
}

namespace {

template <typename T>
std::vector<T> ExpandPreparedBias(ml_cpu_compute::GemmBroadcast layout, std::size_t m,
                                  std::size_t n, const std::vector<T> &bias) {
  if (layout == ml_cpu_compute::GemmBroadcast::kNone) {
    return {};
  }
  std::vector<T> expanded(m * n);
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      switch (layout) {
      case ml_cpu_compute::GemmBroadcast::kScalar:
        expanded[row * n + col] = bias[0];
        break;
      case ml_cpu_compute::GemmBroadcast::kRow:
        expanded[row * n + col] = bias[col];
        break;
      case ml_cpu_compute::GemmBroadcast::kColumn:
        expanded[row * n + col] = bias[row];
        break;
      default:
        expanded[row * n + col] = bias[row * n + col];
      }
    }
  }
  return expanded;
}

std::size_t PreparedBiasSize(ml_cpu_compute::GemmBroadcast layout, std::size_t m, std::size_t n) {
  switch (layout) {
  case ml_cpu_compute::GemmBroadcast::kNone:
    return 0;
  case ml_cpu_compute::GemmBroadcast::kScalar:
    return 1;
  case ml_cpu_compute::GemmBroadcast::kRow:
    return n;
  case ml_cpu_compute::GemmBroadcast::kColumn:
    return m;
  default:
    return m * n;
  }
}

// Runs every block in reverse order to expose ordering assumptions between work items.
struct ReversePreparedExecutor {
  std::int64_t maximum_blocks = 0;

  static void Run(void *context, std::int64_t blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<ReversePreparedExecutor *>(context);
    self.maximum_blocks = std::max(self.maximum_blocks, blocks);
    for (std::int64_t block = blocks; block-- > 0;) {
      task(task_context, block);
    }
  }
};

template <typename T>
void CheckPreparedB(std::size_t m, std::size_t n, std::size_t k, bool trans_b,
                    ml_cpu_compute::GemmBroadcast layout, unsigned seed) {
  SCOPED_TRACE(::testing::Message() << "M=" << m << " N=" << n << " K=" << k << " trans_b="
                                    << trans_b << " layout=" << static_cast<int>(layout));
  const auto random = [](std::size_t size, unsigned value_seed) {
    if constexpr (std::is_same_v<T, float>) {
      return RandomVector(size, value_seed);
    } else {
      return RandomVectorD(size, value_seed);
    }
  };
  const auto a = random(m * k, seed);
  const auto b = random(k * n, seed + 1);
  const auto bias = random(PreparedBiasSize(layout, m, n), seed + 2);
  std::vector<T> packed(ml_cpu_compute::detail::GemmPreparedBElements<T>(n, k),
                        std::numeric_limits<T>::quiet_NaN());
  ml_cpu_compute::detail::PackGemmPreparedB(trans_b, n, k, b.data(), packed.data());
  constexpr std::size_t width = ml_cpu_compute::detail::GemmPreparedBPanelWidth<T>();
  const std::size_t last = (n - 1) / width * width;
  for (std::size_t depth = 0; depth < k; ++depth) {
    for (std::size_t col = n - last; col < width; ++col) {
      ASSERT_EQ(packed[last * k + depth * width + col], T(0)) << depth << ',' << col;
    }
  }
  std::vector<T> workspace(ml_cpu_compute::detail::GemmPreparedBWorkspaceElements(m, k, false));
  std::vector<T> output(m * n, std::numeric_limits<T>::quiet_NaN());
  ReversePreparedExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ReversePreparedExecutor::Run};
  {
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmPreparedB(
        m, n, k, T(0.75), a.data(), packed.data(),
        ml_cpu_compute::detail::GemmPreparedBBias<T>{bias.data(), layout, T(0.5)}, output.data(),
        workspace.empty() ? nullptr : workspace.data());
  }
  const auto expanded = ExpandPreparedBias(layout, m, n, bias);
  const auto expected =
      ReferenceGemm<T>(false, trans_b, m, n, k, T(0.75), a, b, T(0.5),
                       layout == ml_cpu_compute::GemmBroadcast::kNone ? nullptr : &expanded);
  const T tolerance = std::is_same_v<T, float> ? T(1e-5) * static_cast<T>(k) : T(1e-12);
  for (std::size_t index = 0; index < output.size(); ++index) {
    ASSERT_NEAR(output[index], expected[index], tolerance) << index;
  }
}

constexpr std::array<ml_cpu_compute::GemmBroadcast, 5> kPreparedBiasLayouts = {
    ml_cpu_compute::GemmBroadcast::kNone, ml_cpu_compute::GemmBroadcast::kScalar,
    ml_cpu_compute::GemmBroadcast::kRow, ml_cpu_compute::GemmBroadcast::kColumn,
    ml_cpu_compute::GemmBroadcast::kMatrix};

} // namespace

TEST(GemmPreparedB, Float32MatchesReferenceForTailsChunksTransposesAndBiases) {
  unsigned seed = 100;
  for (const std::size_t m : {1u, 5u, 13u, 130u}) {
    for (const std::size_t n : {1u, 17u, 40u}) {
      for (const std::size_t k : {3u, 300u}) {
        for (const bool trans_b : {false, true}) {
          for (const auto layout : kPreparedBiasLayouts) {
            CheckPreparedB<float>(m, n, k, trans_b, layout, seed++);
          }
        }
      }
    }
  }
}

TEST(GemmPreparedB, WideSingleRowHandlesPanelTailAndAliasedBias) {
  constexpr std::size_t n = 4111, k = 193;
  const auto a = RandomVector(k, 21);
  auto b = RandomVector(k * n, 22);
  b[0] = std::numeric_limits<float>::infinity();
  b[n - 1] = std::numeric_limits<float>::quiet_NaN();
  const auto bias = RandomVector(n, 23);
  std::vector<float> packed(ml_cpu_compute::detail::GemmPreparedBElements<float>(n, k));
  ml_cpu_compute::detail::PackGemmPreparedB(false, n, k, b.data(), packed.data());
  for (const float beta : {0.0f, 0.5f}) {
    auto output = beta == 0 ? std::vector<float>(n, std::numeric_limits<float>::quiet_NaN()) : bias;
    const auto expected = ReferenceGemm(false, false, 1, n, k, 0.75f, a, b, beta, &bias);
    ReversePreparedExecutor executor;
    ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ReversePreparedExecutor::Run};
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    ml_cpu_compute::detail::GemmPreparedB(
        1, n, k, 0.75f, a.data(), packed.data(),
        {output.data(), ml_cpu_compute::GemmBroadcast::kRow, beta}, output.data(), nullptr);
    EXPECT_GT(executor.maximum_blocks, 1);
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isnan(expected[i])) {
        EXPECT_TRUE(std::isnan(output[i])) << i;
      } else if (std::isinf(expected[i])) {
        EXPECT_EQ(output[i], expected[i]) << i;
      } else {
        EXPECT_NEAR(output[i], expected[i], 1e-4f) << i;
      }
    }
  }
}

TEST(GemmPreparedB, CompactStorageRejectsAnyLossOfPrecision) {
  namespace gemm = ml_cpu_compute::detail;
  constexpr std::size_t n = 65, k = 65;
  std::vector<float> b(n * k, 0.125f);
  b[0] = -0.0f;
  b[1] = std::ldexp(1.0f, -24);
  b.back() = 65504.0f;
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  const bool supported =
      ml_cpu_compute::EffectiveGemmSimdLevel() == ml_cpu_compute::SimdLevel::kAVX2 &&
      ml_cpu_compute::CpuSupportsF16C();
#else
  constexpr bool supported = false;
#endif
  ASSERT_EQ(gemm::CanPackGemmPreparedBFloat16(n, k, b.data()), supported);
  if (!supported) {
    return;
  }
  EXPECT_THROW(
      gemm::CanPackGemmPreparedBFloat16(std::numeric_limits<std::size_t>::max() / k, k, b.data()),
      std::invalid_argument);
  std::vector<std::uint16_t> packed(gemm::GemmPreparedBElements<std::uint16_t>(n, k));
  gemm::PackGemmPreparedBFloat16(n, k, b.data(), packed.data());
  EXPECT_EQ(packed[0], 0x8000);
  EXPECT_EQ(packed[1], 0x0001);
  for (const std::size_t index : {std::size_t{2}, b.size() - 1}) {
    const float saved = b[index];
    for (const float invalid :
         {std::nextafter(0.125f, 1.0f), 65536.0f, std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN()}) {
      b[index] = invalid;
      EXPECT_FALSE(gemm::CanPackGemmPreparedBFloat16(n, k, b.data()));
    }
    b[index] = saved;
  }
}

TEST(GemmPreparedB, CompactStorageKeepsFp32ArithmeticAndBoundsWorkerWakeups) {
  namespace gemm = ml_cpu_compute::detail;
  constexpr std::size_t k = 193;
  for (const auto &[m, n] : {std::pair{1U, 65U}, {1U, 4099U}, {7U, 79U}}) {
    auto b = RandomVector(k * n, 22);
    for (float &value : b) {
      value = gemm::Float16BitsToFloat(gemm::FloatToFloat16Bits(value));
    }
    if (!gemm::CanPackGemmPreparedBFloat16(n, k, b.data())) {
      GTEST_SKIP() << "Compact FP32 storage requires AVX2/FMA and F16C";
    }
    const auto a = RandomVector(m * k, 21);
    auto y = RandomVector(m * n, 23);
    const auto expected = ReferenceGemm(false, false, m, n, k, 0.75f, a, b, 0.5f, &y);
    std::vector<std::uint16_t> packed(gemm::GemmPreparedBElements<std::uint16_t>(n, k));
    gemm::PackGemmPreparedBFloat16(n, k, b.data(), packed.data());
    ReversePreparedExecutor executor;
    ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &ReversePreparedExecutor::Run};
    ml_cpu_compute::ExecutionExecutorScope scope(&view);
    gemm::GemmPreparedBFloat16Storage(m, n, k, 0.75f, a.data(), packed.data(),
                                      {y.data(), ml_cpu_compute::GemmBroadcast::kMatrix, 0.5f},
                                      y.data());
    if (m == 1) {
      EXPECT_EQ(executor.maximum_blocks > 1, n > 1024);
    }
    for (std::size_t index = 0; index < y.size(); ++index) {
      EXPECT_NEAR(y[index], expected[index], 1e-4f) << index;
    }
  }
}

TEST(GemmPreparedB, Float64MatchesReferenceForTailsChunksTransposesAndBiases) {
  unsigned seed = 400;
  for (const std::size_t m : {1u, 7u, 70u}) {
    for (const std::size_t n : {3u, 9u, 33u}) {
      for (const std::size_t k : {5u, 270u}) {
        for (const bool trans_b : {false, true}) {
          for (const auto layout : kPreparedBiasLayouts) {
            CheckPreparedB<double>(m, n, k, trans_b, layout, seed++);
          }
        }
      }
    }
  }
}

TEST(GemmPreparedB, HalfWeightsWidenToFloat32Panels) {
  for (const bool bfloat16 : {false, true}) {
    for (const bool trans_b : {false, true}) {
      for (const std::size_t k : {7u, 260u}) {
        SCOPED_TRACE(::testing::Message()
                     << "bfloat16=" << bfloat16 << " trans_b=" << trans_b << " K=" << k);
        constexpr std::size_t m = 11, n = 21;
        const auto encode = [&](const std::vector<float> &values, std::vector<float> &rounded) {
          std::vector<std::uint16_t> bits(values.size());
          rounded.resize(values.size());
          for (std::size_t index = 0; index < values.size(); ++index) {
            bits[index] = bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(values[index])
                                   : ml_cpu_compute::detail::FloatToFloat16Bits(values[index]);
            rounded[index] = bfloat16 ? ml_cpu_compute::detail::Bfloat16BitsToFloat(bits[index])
                                      : ml_cpu_compute::detail::Float16BitsToFloat(bits[index]);
          }
          return bits;
        };
        std::vector<float> a, b;
        const auto a_bits = encode(RandomVector(m * k, 31), a);
        const auto b_bits = encode(RandomVector(k * n, 32), b);
        std::vector<float> packed(ml_cpu_compute::detail::GemmPreparedBElements<float>(n, k));
        ml_cpu_compute::detail::PackGemmPreparedBHalf(bfloat16, trans_b, n, k, b_bits.data(),
                                                      packed.data());
        std::vector<float> workspace(
            ml_cpu_compute::detail::GemmPreparedBWorkspaceElements(m, k, true));
        ASSERT_EQ(workspace.size(), m * k);
        std::vector<float> output(m * n, std::numeric_limits<float>::quiet_NaN());
        ml_cpu_compute::detail::GemmPreparedBHalf(bfloat16, m, n, k, 1.5f, a_bits.data(),
                                                  packed.data(), output.data(), workspace.data());
        const auto expected = ReferenceGemm<float>(false, trans_b, m, n, k, 1.5f, a, b, 0, nullptr);
        for (std::size_t index = 0; index < output.size(); ++index) {
          ASSERT_NEAR(output[index], expected[index], 1e-5f * k) << index;
        }
      }
    }
  }
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
TEST(GemmPreparedB, Avx2WideProductStoresOnlyValidLanesAndRoundsHalfOutputs) {
  using namespace ml_cpu_compute;
  if (DetectSimdLevel() < SimdLevel::kAVX2 || !CpuSupportsFma()) {
    GTEST_SKIP() << "AVX2/FMA is unavailable";
  }
  constexpr std::size_t m = 5, k = 7;
  const std::vector<float> a(m * k, 1.0f);
  const auto quiet_nan = std::numeric_limits<float>::quiet_NaN();
  for (std::size_t n = 1; n <= 32; ++n) {
    SCOPED_TRACE(n);
    std::vector<float> b(k * n);
    for (std::size_t col = 0; col < n; ++col) {
      b[col] = col == n - 1 ? quiet_nan : 1.0f;
      b[n + col] = col % 2 == 0 ? 0x1p-11f : 0x1p-8f;
    }
    if (n >= 4) {
      b[0] = -std::numeric_limits<float>::infinity();
      b[1] = 0x1p-24f;
      b[n + 1] = 0.0f;
    }
    const auto expected = ReferenceGemm<float>(false, false, m, n, k, 1.0f, a, b, 0.0f, nullptr);
    std::vector<float> packed(detail::GemmPreparedBElements<float>(n, k));
    detail::PackGemmPreparedB(false, n, k, b.data(), packed.data());
    // All-ones A has the same contents in row-major and depth-major order.
    const std::size_t stride = n + 1;
    std::vector<float> f32(m * stride, -123.0f);
    GemmPreparedBProductPanel_AVX2(m, n, k, a.data(), packed.data(), stride, f32.data());
    for (std::size_t row = 0; row < m; ++row) {
      for (std::size_t col = 0; col < n; ++col) {
        const auto ref = expected[row * n + col];
        const auto value = f32[row * stride + col];
        if (std::isnan(ref)) {
          EXPECT_TRUE(std::isnan(value));
        } else {
          EXPECT_EQ(value, ref);
        }
      }
      EXPECT_EQ(f32[row * stride + n], -123.0f);
    }
    const auto check_narrow = [&](auto product, auto encode) {
      constexpr std::uint16_t sentinel = 0xffff;
      std::vector<std::uint16_t> y(m * stride, sentinel);
      product(m, n, k, a.data(), packed.data(), stride, y.data());
      for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
          EXPECT_EQ(y[row * stride + col], encode(expected[row * n + col]));
        }
        EXPECT_EQ(y[row * stride + n], sentinel);
      }
    };
    check_narrow(GemmPreparedBProductPanelBF16_AVX2, detail::FloatToBFloat16Bits);
#ifdef ML_CPU_COMPUTE_HAVE_F16C
    if (CpuSupportsF16C()) {
      check_narrow(GemmPreparedBProductPanelF16_F16C, detail::FloatToFloat16Bits);
    }
#endif
  }
}
#endif

TEST(GemmPreparedB, RejectsMissingBuffersAndAcceptsEmptyOutputs) {
  const float value = 1;
  float output = -1;
  const ml_cpu_compute::detail::GemmPreparedBBias<float> no_bias;
  EXPECT_EQ(ml_cpu_compute::detail::GemmPreparedBWorkspaceElements(4, 256, false), 0U);
  EXPECT_EQ(ml_cpu_compute::detail::GemmPreparedBWorkspaceElements(4, 257, false), 4U * 257U);
  std::vector<float> packed(ml_cpu_compute::detail::GemmPreparedBElements<float>(1, 257), 0);
  const std::vector<float> a(257, 1);
  EXPECT_THROW(ml_cpu_compute::detail::GemmPreparedB(1, 1, 257, 1.0f, a.data(), packed.data(),
                                                     no_bias, &output, nullptr),
               std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::detail::GemmPreparedB(1, 1, 1, 1.0f, nullptr, &value, no_bias,
                                                     &output, nullptr),
               std::invalid_argument);
  EXPECT_THROW(
      ml_cpu_compute::detail::GemmPreparedB(1, 1, 1, 1.0f, &value, &value,
                                            ml_cpu_compute::detail::GemmPreparedBBias<float>{
                                                nullptr, ml_cpu_compute::GemmBroadcast::kRow, 1.0f},
                                            &output, nullptr),
      std::invalid_argument);
  EXPECT_THROW(ml_cpu_compute::detail::PackGemmPreparedB(
                   false, 1, 1, static_cast<const float *>(nullptr), packed.data()),
               std::invalid_argument);
  EXPECT_FLOAT_EQ(output, -1);
  EXPECT_NO_THROW(ml_cpu_compute::detail::GemmPreparedB(0, 3, 2, 1.0f, nullptr, nullptr, no_bias,
                                                        nullptr, nullptr));
  EXPECT_NO_THROW(ml_cpu_compute::detail::PackGemmPreparedB(
      false, 0, 3, static_cast<const float *>(nullptr), static_cast<float *>(nullptr)));
}
