// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/gemm/gemm_plan.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/gemm/arm/gemm_arm.h"
#include "ml_cpu_compute/math/gemm/gemm_common.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/math.h"
#include "ml_cpu_compute/simd_level.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ml_cpu_compute {

namespace {

std::size_t CheckedProduct(std::size_t left, std::size_t right, const char *name) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::overflow_error(std::string("ml_cpu_compute::GemmPlan: ") + name +
                              " element count overflows size_t.");
  }
  return left * right;
}

std::size_t ElementCount(std::span<const std::size_t> shape, const char *name) {
  std::size_t count = 1;
  for (std::size_t dimension : shape) {
    count = CheckedProduct(count, dimension, name);
  }
  return count;
}

std::size_t ConfiguredParticipantLimit(std::size_t configured) {
  return configured == 0 ? std::numeric_limits<std::size_t>::max() : configured;
}

template <typename T>
const T *ExpandBroadcast(std::size_t m, std::size_t n, const T *values, GemmBroadcast layout) {
  thread_local std::vector<T> expanded;
  expanded.resize(m * n);
  for (std::size_t row = 0; row < m; ++row) {
    T *output = expanded.data() + row * n;
    if (layout == GemmBroadcast::kScalar) {
      std::fill(output, output + n, values[0]);
    } else if (layout == GemmBroadcast::kRow) {
      std::copy(values, values + n, output);
    } else {
      std::fill(output, output + n, values[row]);
    }
  }
  return expanded.data();
}

constexpr std::size_t kSkinnyMTargetFmasPerParticipant = 64 * 1024;
constexpr std::size_t kSkinnyNTargetFmasPerParticipant = 64 * 1024;
constexpr std::size_t kWideProjectionTargetFmasPerParticipant = 6 * 1024 * 1024;
constexpr std::size_t kGeneralOutputElementsPerParticipant = 2 * 1024;
constexpr std::size_t kFloat64GeneralOutputElementsPerParticipant = 2 * 1024;
constexpr std::size_t kAvx512GeneralParticipantLimit = 32;

bool IsTransformerProjection(std::size_t m, std::size_t n, std::size_t k) {
  return m <= 256 && n >= 512 && k >= 512;
}

std::size_t TargetFmasPerParticipant(GemmAlgorithm algorithm, std::size_t m, std::size_t n,
                                     std::size_t k, std::size_t element_size) {
  if (algorithm == GemmAlgorithm::kSkinnyM) {
    return kSkinnyMTargetFmasPerParticipant;
  }
  if (algorithm == GemmAlgorithm::kSkinnyN) {
    return kSkinnyNTargetFmasPerParticipant;
  }
  if (algorithm == GemmAlgorithm::kSplitK) {
    return element_size == sizeof(double) ? detail::kSplitKTargetFmasPerParticipant / 4
                                          : detail::kSplitKTargetFmasPerParticipant;
  }
  if (algorithm == GemmAlgorithm::kGeneral && IsTransformerProjection(m, n, k)) {
    return kWideProjectionTargetFmasPerParticipant;
  }
  if (algorithm == GemmAlgorithm::kGeneral) {
    const std::size_t output_elements_per_participant =
        element_size == sizeof(double) && m >= 256 && n >= 256
            ? kFloat64GeneralOutputElementsPerParticipant
            : kGeneralOutputElementsPerParticipant;
    return k > std::numeric_limits<std::size_t>::max() / output_elements_per_participant
               ? std::numeric_limits<std::size_t>::max()
               : k * output_elements_per_participant;
  }
  return 0;
}

std::size_t RuntimeParticipantLimit(GemmAlgorithm algorithm, std::size_t selected_limit,
                                    std::size_t useful_threads) {
  return algorithm == GemmAlgorithm::kSkinnyM ? useful_threads : selected_limit;
}

std::size_t AlgorithmParticipantLimit(GemmAlgorithm algorithm, std::size_t m, std::size_t n,
                                      std::size_t k, std::size_t configured) {
  if (algorithm == GemmAlgorithm::kGeneral && !IsTransformerProjection(m, n, k) &&
      EffectiveGemmSimdLevel() >= SimdLevel::kAVX512) {
    return std::min(configured, kAvx512GeneralParticipantLimit);
  }
  return configured;
}

GemmBlocking ResolveBlocking(GemmBlocking configured, std::size_t element_size,
                             std::size_t vector_lanes, std::size_t register_rows, std::size_t m,
                             std::size_t n, std::size_t k, std::size_t participants,
                             bool tune_wide_projection) {
  const bool wide_projection = tune_wide_projection && IsTransformerProjection(m, n, k);
  GemmBlocking resolved = detail::ConstrainGemmBlockingForTasks(
      detail::SelectGemmBlocking(element_size, vector_lanes, register_rows), m, n, k, participants,
      element_size, wide_projection ? kWideProjectionTargetFmasPerParticipant : 0);
  if (element_size >= sizeof(float) && wide_projection) {
    if (m > resolved.mc * 2) {
      const std::size_t half_rows = m / 2 + static_cast<std::size_t>(m % 2 != 0);
      resolved.mc = ((half_rows + register_rows - 1) / register_rows) * register_rows;
    }
    resolved.kc = k > 1024 ? 1024 : k;
  }
  // Medium AVX-512 and AVX2 AMD Zen GEMMs otherwise expose only one row panel and leave the
  // executor with fine-grained column tasks. Four row panels amortize
  // scheduling while allowing workers to reuse the shared packed B panel.
  const bool optimized_x86_float =
      (vector_lanes == 16 && register_rows == 12) ||
      (vector_lanes == 8 && register_rows == 6 && EffectiveGemmSimdLevel() == SimdLevel::kAVX2);
  if (element_size == sizeof(float) && optimized_x86_float && participants > 1 && m >= 128 &&
      m <= 512 && n >= 128 && n <= 512) {
    const std::size_t row_tasks = std::min({participants, m / register_rows, std::size_t{4}});
    const std::size_t rows_per_task = m / row_tasks + static_cast<std::size_t>(m % row_tasks != 0);
    resolved.mc = ((rows_per_task + register_rows - 1) / register_rows) * register_rows;
  }
  if (tune_wide_projection && element_size == sizeof(float) && vector_lanes == 16 &&
      register_rows == 12 && m >= 128 && m <= 512 && n >= 128 && n <= 512 && k <= 512) {
    resolved.mr = 24;
  }
  if (configured.mc != 0) {
    resolved.mc = configured.mc;
  }
  if (configured.nc != 0) {
    resolved.nc = configured.nc;
  }
  if (configured.kc != 0) {
    resolved.kc = configured.kc;
  }
  return resolved;
}

class ParticipantLimitScope {
public:
  explicit ParticipantLimitScope(std::size_t maximum_participants)
      : original_(CurrentExecutionExecutor()),
        executor_(original_ == nullptr ? ExecutionExecutorView{} : *original_),
        scope_(Limit(maximum_participants)) {}

private:
  const ExecutionExecutorView *Limit(std::size_t maximum_participants) {
    if (original_ == nullptr || maximum_participants == 0) {
      return original_;
    }
    const std::size_t bounded = std::min(
        maximum_participants, static_cast<std::size_t>(std::numeric_limits<int64_t>::max()));
    executor_.effective_threads =
        std::min(executor_.effective_threads, static_cast<int64_t>(bounded));
    return &executor_;
  }

  const ExecutionExecutorView *original_;
  ExecutionExecutorView executor_;
  ExecutionExecutorScope scope_;
};

template <typename T> std::size_t VectorLanes() {
#ifdef ML_CPU_COMPUTE_HAVE_NEON
  const ArmGemmProfile arm_profile = DetectArmGemmProfile();
  if (arm_profile.kind != ArmGemmImplementation::kScalar) {
    return arm_profile.vector_bytes / sizeof(T);
  }
#endif
  switch (EffectiveGemmSimdLevel()) {
  case SimdLevel::kAVX512:
    return 64 / sizeof(T);
  case SimdLevel::kAVX2:
  case SimdLevel::kAVX:
    return 32 / sizeof(T);
  case SimdLevel::kSSE2:
    return 16 / sizeof(T);
  case SimdLevel::kNone:
  default:
    return 1;
  }
}

template <typename T> std::size_t RegisterRows() {
#ifdef ML_CPU_COMPUTE_HAVE_NEON
  const ArmGemmProfile arm_profile = DetectArmGemmProfile();
  if (arm_profile.kind != ArmGemmImplementation::kScalar) {
    return arm_profile.register_rows;
  }
#endif
  const SimdLevel level = EffectiveGemmSimdLevel();
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (level >= SimdLevel::kAVX512) {
    if constexpr (std::is_same_v<T, double>) {
      return 6;
    }
    return detail::SelectGemmRegisterRows(SimdLevel::kAVX512, true);
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  // EffectiveGemmSimdLevel includes the FMA/OS check.
  if (level >= SimdLevel::kAVX2) {
    return detail::SelectGemmRegisterRows(SimdLevel::kAVX2, true);
  }
#endif
  return kGemmMR;
}

template <typename T>
std::size_t RegisterRowsForShape(std::size_t m, std::size_t n, std::size_t k) {
  const std::size_t rows = RegisterRows<T>();
  if constexpr (std::is_same_v<T, float>) {
    if (rows == kGemmIntelAVX2MR && EffectiveGemmSimdLevel() == SimdLevel::kAVX2 && m >= 128 &&
        m <= 512 && n >= 128 && k >= 128) {
      return kGemmAVX2MR;
    }
  }
  return rows;
}

template <typename T, GemmAlgorithm Algorithm>
void ExecuteFloatRoutine(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                         T alpha, const T *a, const T *b, T beta, const T *c, T *y,
                         const GemmBlocking *blocking, detail::GemmScratch *scratch) {
  if constexpr (std::is_same_v<T, float>) {
    detail::GemmFloat32Planned<Algorithm>(trans_a, trans_b, m, n, k, alpha, a, b, beta, c, y,
                                          blocking, scratch);
  } else {
    static_assert(std::is_same_v<T, double>);
    detail::GemmFloat64Planned<Algorithm>(trans_a, trans_b, m, n, k, alpha, a, b, beta, c, y,
                                          blocking, scratch);
  }
}

template <typename T>
auto SelectRoutine(GemmAlgorithm algorithm)
    -> void (*)(bool, bool, std::size_t, std::size_t, std::size_t, T, const T *, const T *, T,
                const T *, T *, const GemmBlocking *, detail::GemmScratch *) {
  switch (algorithm) {
  case GemmAlgorithm::kDirect:
    return &ExecuteFloatRoutine<T, GemmAlgorithm::kDirect>;
  case GemmAlgorithm::kSkinnyM:
    return &ExecuteFloatRoutine<T, GemmAlgorithm::kSkinnyM>;
  case GemmAlgorithm::kSkinnyN:
    return &ExecuteFloatRoutine<T, GemmAlgorithm::kSkinnyN>;
  case GemmAlgorithm::kSplitK:
    return &ExecuteFloatRoutine<T, GemmAlgorithm::kSplitK>;
  case GemmAlgorithm::kGeneral:
    return &ExecuteFloatRoutine<T, GemmAlgorithm::kGeneral>;
  }
  throw std::logic_error("ml_cpu_compute::GemmPlan: unsupported Gemm algorithm.");
}

auto SelectHalfRoutine(GemmAlgorithm algorithm)
    -> void (*)(bool, bool, bool, std::size_t, std::size_t, std::size_t, float,
                const std::uint16_t *, const std::uint16_t *, float *, const GemmBlocking *,
                const GemmBlocking *, detail::GemmScratch *) {
  switch (algorithm) {
  case GemmAlgorithm::kDirect:
    return &detail::GemmHalfPlanned<GemmAlgorithm::kDirect>;
  case GemmAlgorithm::kSkinnyM:
    return &detail::GemmHalfPlanned<GemmAlgorithm::kSkinnyM>;
  case GemmAlgorithm::kSkinnyN:
    return &detail::GemmHalfPlanned<GemmAlgorithm::kSkinnyN>;
  case GemmAlgorithm::kSplitK:
    return &detail::GemmHalfPlanned<GemmAlgorithm::kSplitK>;
  case GemmAlgorithm::kGeneral:
    return &detail::GemmHalfPlanned<GemmAlgorithm::kGeneral>;
  }
  throw std::logic_error("ml_cpu_compute::GemmHalfPlan: unsupported Gemm algorithm.");
}

constexpr std::size_t kNarrowRowColumns = 32;
// Above this many multiply-adds a parallel routine pays off.
constexpr std::size_t kNarrowRowSerialFmas = 64 * 1024;

// One output row times a narrow B, such as a decode step reading an attention
// cache. Widens A and B in blocks of K rows and accumulates every column in
// float32, which is far cheaper than packing panels for a single row.
void HalfRowTimesNarrowB(bool is_bfloat16, std::size_t n, std::size_t k, float alpha,
                         const std::uint16_t *a, const std::uint16_t *b, float *y) {
  constexpr std::size_t kBlockRows = 64;
  std::array<float, kBlockRows> a_block;
  std::array<float, kBlockRows * kNarrowRowColumns> b_block;
  std::array<float, kNarrowRowColumns> sums{};
  const auto widen =
      is_bfloat16 ? &detail::ConvertBFloat16ToFloat32 : &detail::ConvertFloat16ToFloat32;
  for (std::size_t first = 0; first < k; first += kBlockRows) {
    const std::size_t rows = std::min(kBlockRows, k - first);
    widen(a + first, a_block.data(), rows);
    widen(b + first * n, b_block.data(), rows * n);
    for (std::size_t row = 0; row < rows; ++row) {
      const float value = a_block[row];
      const float *b_row = b_block.data() + row * n;
      for (std::size_t column = 0; column < n; ++column) {
        sums[column] += value * b_row[column];
      }
    }
  }
  for (std::size_t column = 0; column < n; ++column) {
    y[column] = alpha * sums[column];
  }
}

// Longest reduction the transposed-B row path keeps widened on the stack.
constexpr std::size_t kTransposedRowMaxK = 256;

// One output row times a transposed B, such as decode attention scores against
// an untransposed key cache. Every column of the product is the dot product of
// A with one contiguous row of B, so rows are widened in blocks and reduced in
// float32 without packing panels.
void HalfRowTimesTransposedB(bool is_bfloat16, std::size_t n, std::size_t k, float alpha,
                             const std::uint16_t *a, const std::uint16_t *b, float *y) {
  constexpr std::size_t kBlockElements = 4096;
  std::array<float, kTransposedRowMaxK> a_row;
  std::array<float, kBlockElements> b_block;
  const auto widen =
      is_bfloat16 ? &detail::ConvertBFloat16ToFloat32 : &detail::ConvertFloat16ToFloat32;
  widen(a, a_row.data(), k);
  const std::size_t block_rows = kBlockElements / k;
  for (std::size_t first = 0; first < n; first += block_rows) {
    const std::size_t rows = std::min(block_rows, n - first);
    widen(b + first * k, b_block.data(), rows * k);
    for (std::size_t row = 0; row < rows; ++row) {
      const float *b_row = b_block.data() + row * k;
      float sum = 0.0f;
      for (std::size_t index = 0; index < k; ++index) {
        sum += a_row[index] * b_row[index];
      }
      y[first + row] = alpha * sum;
    }
  }
}

std::size_t CeilDiv(std::size_t value, std::size_t divisor) {
  return value / divisor + static_cast<std::size_t>(value % divisor != 0);
}

std::size_t UsefulThreads(GemmAlgorithm algorithm, std::size_t m, std::size_t n, std::size_t k,
                          const GemmBlocking &blocking, std::size_t available_threads,
                          std::size_t element_size) {
  const std::size_t row_tasks = CeilDiv(m, blocking.mc);
  const std::size_t column_block = detail::SelectGemmColumnBlock(blocking, element_size);
  const std::size_t task_column_block =
      algorithm == GemmAlgorithm::kSkinnyM ? std::min(blocking.nc, 4 * column_block) : column_block;
  const std::size_t column_tasks = CeilDiv(n, task_column_block);
  if (row_tasks == 0 || column_tasks == 0) {
    return 1;
  }
  if (algorithm == GemmAlgorithm::kSplitK) {
    return std::min(available_threads, CeilDiv(k, blocking.kc));
  }
  if (algorithm == GemmAlgorithm::kSkinnyN) {
    const long double total_work = static_cast<long double>(m) * static_cast<long double>(n) *
                                   static_cast<long double>(k) /
                                   kGemmSkinnyNFmasPerParallelWorkUnit;
    const std::size_t work_blocks =
        total_work >= static_cast<long double>(std::numeric_limits<std::size_t>::max()) *
                          static_cast<long double>(kExecutionGrainSize)
            ? std::numeric_limits<std::size_t>::max()
            : static_cast<std::size_t>(total_work / static_cast<long double>(kExecutionGrainSize));
    return std::min({m, available_threads, std::max<std::size_t>(1, work_blocks)});
  }
  const std::size_t task_count = CheckedProduct(row_tasks, column_tasks, "scheduler task");
  if (algorithm == GemmAlgorithm::kSkinnyM) {
    return std::min(task_count, available_threads);
  }
  const double cost = static_cast<double>(std::min(m, blocking.mc)) * std::min(n, blocking.nc) *
                      std::min(k, blocking.kc) / kGemmFmasPerParallelWorkUnit;
  const double total_work = static_cast<double>(task_count) * cost;
  const std::size_t work_blocks =
      total_work >= static_cast<double>(std::numeric_limits<std::size_t>::max()) *
                        static_cast<double>(kExecutionGrainSize)
          ? std::numeric_limits<std::size_t>::max()
          : static_cast<std::size_t>(total_work / static_cast<double>(kExecutionGrainSize));
  return std::min({task_count, available_threads, std::max<std::size_t>(1, work_blocks)});
}

std::size_t HalfUsefulThreads(bool is_bfloat16, bool trans_b, GemmAlgorithm algorithm,
                              std::size_t m, std::size_t n, std::size_t k,
                              const GemmBlocking &blocking, std::size_t available_threads,
                              std::size_t element_size) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) && defined(ML_CPU_COMPUTE_HAVE_F16C)
  if (algorithm == GemmAlgorithm::kSplitK && !is_bfloat16 && !trans_b && m <= kGemmAVX2MR &&
      EffectiveGemmSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsF16C()) {
    constexpr std::size_t kFloat16SkinnyMColumns = 16;
    return std::min(available_threads, CeilDiv(n, kFloat16SkinnyMColumns));
  }
#endif
  return UsefulThreads(algorithm, m, n, k, blocking, available_threads, element_size);
}

template <typename T> double GemmWork(const GemmPlan<T> &plan) {
  return static_cast<double>(plan.m()) * plan.n() * plan.k() / kGemmFmasPerParallelWorkUnit;
}

template <typename T> bool PreferBatchParallelism(std::span<const GroupedGemmProblem<T>> problems) {
  return std::all_of(problems.begin(), problems.end(), [](const GroupedGemmProblem<T> &problem) {
    return problem.plan->useful_threads() == 1;
  });
}

template <typename ScratchBytesFn, typename ExecuteFn>
void ExecuteBatchRanges(std::size_t count, double cost, ScratchBytesFn scratch_bytes,
                        ExecuteFn execute) {
  if (count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::overflow_error("Gemm: batch count exceeds int64_t.");
  }
  const auto total = static_cast<std::int64_t>(count);
  const std::int64_t requested = ExecutionBlockCount(total, cost);
  if (requested <= 1) {
    execute(0, total, nullptr);
    return;
  }
  const std::int64_t block = total / requested + (total % requested != 0);
  const std::size_t slots = static_cast<std::size_t>(total / block + (total % block != 0));
  std::vector<std::size_t> offsets(CheckedAdd(slots, 1, "Gemm", "batch range offsets"), 0);
  for (std::size_t slot = 0; slot < slots; ++slot) {
    const auto begin = static_cast<std::int64_t>(slot) * block;
    offsets[slot + 1] = CheckedAdd(
        offsets[slot],
        detail::GemmBatchScratchBytes(scratch_bytes(begin, begin + std::min(block, total - begin))),
        "Gemm", "batch scratch");
  }
  ExecutionBuffer storage(offsets.back());
  const auto ranges = static_cast<std::int64_t>(slots);
  ExecuteRanges(ranges, ExecutionSchedule{1, 1, ranges, ranges},
                [&](std::int64_t first, std::int64_t last) {
                  for (auto index = first; index < last; ++index) {
                    const auto slot = static_cast<std::size_t>(index);
                    auto *base = static_cast<std::byte *>(storage.data());
                    detail::GemmScratch scratch{base == nullptr ? nullptr : base + offsets[slot],
                                                offsets[slot + 1] - offsets[slot]};
                    const auto begin = index * block;
                    execute(begin, begin + std::min(block, total - begin), &scratch);
                  }
                });
}

bool PreferMatMulBatchParallelism(std::size_t batch_count, std::size_t gemm_threads) {
  if (gemm_threads == 1) {
    return true;
  }
  const ExecutionExecutorView *executor = CurrentExecutionExecutor();
  const std::size_t available_threads = executor == nullptr || executor->effective_threads <= 1
                                            ? 1
                                            : static_cast<std::size_t>(executor->effective_threads);
  return available_threads > 1 && batch_count >= std::min(available_threads, gemm_threads);
}

detail::MatMulDimensions PrepareMatMulDimensions(std::span<const std::size_t> a_shape,
                                                 std::span<const std::size_t> b_shape, bool trans_a,
                                                 bool trans_b) {
  if (a_shape.empty() || b_shape.empty()) {
    throw std::invalid_argument("ml_cpu_compute::MatMulPlan: inputs must have rank at least one.");
  }
  if ((a_shape.size() == 1 && trans_a) || (b_shape.size() == 1 && trans_b)) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: transpose is not supported for rank-1 inputs.");
  }

  const std::size_t a_rows = a_shape.size() == 1 ? 1 : a_shape[a_shape.size() - 2];
  const std::size_t a_cols = a_shape.back();
  const std::size_t b_rows = b_shape.size() == 1 ? b_shape.front() : b_shape[b_shape.size() - 2];
  const std::size_t b_cols = b_shape.size() == 1 ? 1 : b_shape.back();

  detail::MatMulDimensions dimensions;
  dimensions.m = trans_a ? a_cols : a_rows;
  dimensions.k = trans_a ? a_rows : a_cols;
  const std::size_t b_k = trans_b ? b_cols : b_rows;
  dimensions.n = trans_b ? b_rows : b_cols;
  if (dimensions.k != b_k) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: inner dimensions of A and B do not match.");
  }

  const std::size_t a_batch_rank = a_shape.size() > 2 ? a_shape.size() - 2 : 0;
  const std::size_t b_batch_rank = b_shape.size() > 2 ? b_shape.size() - 2 : 0;
  const std::size_t batch_rank = std::max(a_batch_rank, b_batch_rank);
  dimensions.batch_shape.resize(batch_rank);
  dimensions.a_batch_strides.assign(batch_rank, 0);
  dimensions.b_batch_strides.assign(batch_rank, 0);

  for (std::size_t axis = 0; axis < batch_rank; ++axis) {
    const std::size_t a_leading = batch_rank - a_batch_rank;
    const std::size_t b_leading = batch_rank - b_batch_rank;
    const std::size_t a_dimension = axis < a_leading ? 1 : a_shape[axis - a_leading];
    const std::size_t b_dimension = axis < b_leading ? 1 : b_shape[axis - b_leading];
    if (a_dimension != b_dimension && a_dimension != 1 && b_dimension != 1) {
      throw std::invalid_argument(
          "ml_cpu_compute::MatMulPlan: batch dimensions of A and B are not broadcastable.");
    }
    dimensions.batch_shape[axis] = a_dimension == 1 ? b_dimension : a_dimension;
  }

  const auto prepare_strides = [&](std::span<const std::size_t> shape, std::size_t input_batch_rank,
                                   std::size_t matrix_elements, std::vector<std::size_t> &strides) {
    std::size_t stride = matrix_elements;
    const std::size_t leading = batch_rank - input_batch_rank;
    for (std::size_t index = input_batch_rank; index-- > 0;) {
      const std::size_t axis = leading + index;
      const std::size_t dimension = shape[index];
      strides[axis] = dimension == 1 && dimensions.batch_shape[axis] != 1 ? 0 : stride;
      stride = CheckedProduct(stride, dimension, "MatMul input");
    }
  };

  const std::size_t a_matrix_elements = CheckedProduct(a_rows, a_cols, "MatMul A");
  const std::size_t b_matrix_elements = CheckedProduct(b_rows, b_cols, "MatMul B");
  prepare_strides(a_shape, a_batch_rank, a_matrix_elements, dimensions.a_batch_strides);
  prepare_strides(b_shape, b_batch_rank, b_matrix_elements, dimensions.b_batch_strides);

  dimensions.batch_count = ElementCount(dimensions.batch_shape, "MatMul batch");
  dimensions.b_element_count = ElementCount(b_shape, "MatMul B");
  dimensions.output_shape = dimensions.batch_shape;
  if (a_shape.size() != 1) {
    dimensions.output_shape.push_back(dimensions.m);
  }
  if (b_shape.size() != 1) {
    dimensions.output_shape.push_back(dimensions.n);
  }
  ElementCount(dimensions.output_shape, "MatMul output");
  return dimensions;
}

detail::MatMulDimensions PrepareRankTwoMatMulDimensions(std::size_t m, std::size_t n, std::size_t k,
                                                        bool trans_a, bool trans_b) {
  const std::array<std::size_t, 2> a_shape =
      trans_a ? std::array<std::size_t, 2>{k, m} : std::array<std::size_t, 2>{m, k};
  const std::array<std::size_t, 2> b_shape =
      trans_b ? std::array<std::size_t, 2>{n, k} : std::array<std::size_t, 2>{k, n};
  return PrepareMatMulDimensions(a_shape, b_shape, trans_a, trans_b);
}

std::size_t MatMulBatchOffset(std::size_t batch, std::span<const std::size_t> shape,
                              std::span<const std::size_t> strides) {
  std::size_t offset = 0;
  for (std::size_t axis = shape.size(); axis-- > 0;) {
    const std::size_t coordinate = batch % shape[axis];
    batch /= shape[axis];
    offset += coordinate * strides[axis];
  }
  return offset;
}

// Row-chunk split of a few-batch FP16/BF16 product; ``chunks == 0`` disables it.
struct HalfRowChunks {
  std::size_t chunks = 0;
  std::size_t chunk_rows = 0;
  std::size_t tail_rows = 0;
};

HalfRowChunks PlanHalfRowChunks(const GemmHalfPlan &half_plan, std::size_t batch_count,
                                std::size_t threads) {
  constexpr std::size_t kMinimumChunkRows = 64;
  const std::size_t m = half_plan.m();
  if (half_plan.trans_a() || half_plan.k() == 0 || batch_count == 0 || batch_count >= threads ||
      m < 2 * kMinimumChunkRows) {
    return {};
  }
  const std::size_t wanted = CeilDiv(threads, batch_count);
  const std::size_t chunk_rows = CeilDiv(m, std::min(wanted, m / kMinimumChunkRows));
  // Rounding chunk_rows up can leave fewer chunks than requested.
  const std::size_t chunks = CeilDiv(m, chunk_rows);
  if (chunks <= 1) {
    return {};
  }
  return {chunks, chunk_rows, m - (chunks - 1) * chunk_rows};
}

GemmHalfPlan MakeHalfRowChunkPlan(const GemmHalfPlan &half_plan, std::size_t rows) {
  return GemmHalfPlan({half_plan.is_bfloat16(), false, half_plan.trans_b(), rows, half_plan.n(),
                       half_plan.k(), half_plan.alpha(), half_plan.blocking(),
                       half_plan.compact_blocking(), 1});
}

} // namespace

namespace detail {

GemmAlgorithm SelectGemmAlgorithm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                                  std::size_t k, std::size_t vector_lanes,
                                  std::size_t register_rows) {
  // Split-K trades a partial-buffer allocation and a partial reduction for
  // parallelism over the reduction dimension. It only pays off for a tiny
  // output that lacks M and N parallelism. A single output column (``n == 1``)
  // instead streams fastest as a vectorized K reduction parallelized over its
  // M rows, so its partitioning and reduction overhead never dominates the
  // useful work: keep it on the skinny-N path.
  const bool tiny_output = m != 0 && m <= 64 && n >= 2;
  if (k >= 4096 && tiny_output && n <= 1024 / m) {
    return GemmAlgorithm::kSplitK;
  }
  if (!trans_a && !trans_b && k <= 32) {
    return GemmAlgorithm::kDirect;
  }
  const bool skinny_m = m <= register_rows;
  const bool skinny_n = n != 0 && n <= vector_lanes;
  if (skinny_m && skinny_n) {
    // Few output columns reduce fastest by vectorizing over K (skinny-N); few
    // output rows reduce fastest by vectorizing over N (skinny-M). On a tie,
    // prefer the K-vectorized reduction, which also covers ``m == n == 1``.
    return n <= m ? GemmAlgorithm::kSkinnyN : GemmAlgorithm::kSkinnyM;
  }
  if (skinny_m) {
    return GemmAlgorithm::kSkinnyM;
  }
  if (skinny_n) {
    return GemmAlgorithm::kSkinnyN;
  }
  return GemmAlgorithm::kGeneral;
}

GemmAlgorithm SelectHalfGemmAlgorithm(bool is_bfloat16, bool trans_a, bool trans_b, std::size_t m,
                                      std::size_t n, std::size_t k, std::size_t vector_lanes,
                                      std::size_t register_rows) {
  const auto algorithm =
      SelectGemmAlgorithm(trans_a, trans_b, m, n, k, vector_lanes, register_rows);
  // The FP16 skinny-N SIMD kernels only handle one output column. For a
  // multi-column product with enough rows and depth to amortize packing, use
  // SIMD tiles rather than converting both operands in each scalar dot product.
  if (!is_bfloat16 && algorithm == GemmAlgorithm::kSkinnyN && !trans_b && n > 1 &&
      m > register_rows && k >= 128) {
    return GemmAlgorithm::kGeneral;
  }
  return algorithm;
}

} // namespace detail

template <typename T>
GemmPlan<T>::GemmPlan(const GemmPlanOptions<T> &options)
    : trans_a_(options.trans_a), trans_b_(options.trans_b), m_(options.m), n_(options.n),
      k_(options.k), alpha_(options.alpha), beta_(options.beta),
      algorithm_(detail::SelectGemmAlgorithm(
          options.trans_a, options.trans_b, options.m, options.n, options.k, VectorLanes<T>(),
          RegisterRowsForShape<T>(options.m, options.n, options.k))),
      participant_limit_(detail::SelectGemmParticipantCount(
          options.m, options.n, options.k,
          AlgorithmParticipantLimit(algorithm_, options.m, options.n, options.k,
                                    ConfiguredParticipantLimit(options.maximum_participants)),
          TargetFmasPerParticipant(algorithm_, options.m, options.n, options.k, sizeof(T)))),
      blocking_(ResolveBlocking(options.blocking, sizeof(T), VectorLanes<T>(),
                                RegisterRowsForShape<T>(options.m, options.n, options.k), options.m,
                                options.n, options.k, participant_limit_, true)),
      useful_threads_(UsefulThreads(algorithm_, options.m, options.n, options.k, blocking_,
                                    participant_limit_, sizeof(T))),
      has_constant_b_(!options.constant_b.empty()), routine_(SelectRoutine<T>(algorithm_)) {
  CheckedProduct(m_, k_, "A");
  const std::size_t b_count = CheckedProduct(k_, n_, "B");
  CheckedProduct(m_, n_, "Y");
  if (has_constant_b_ && options.constant_b.size() != b_count) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: constant B size does not match K * N.");
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if constexpr (std::is_same_v<T, float>) {
    prepared_wide_b_ = has_constant_b_ && algorithm_ == GemmAlgorithm::kGeneral && !trans_a_ &&
                       !trans_b_ && m_ == 128 && n_ >= 32000 && n_ % 16 == 0 && k_ == 512 &&
                       EffectiveGemmSimdLevel() >= SimdLevel::kAVX2;
    if (prepared_wide_b_) {
      constant_b_ = detail::PackGemmWideB(n_, k_, options.constant_b.data());
    }
  }
#endif
  if (has_constant_b_ && !prepared_wide_b_) {
    constant_b_.assign(options.constant_b.begin(), options.constant_b.end());
  }
  if (!prepared_wide_b_) {
    serial_scratch_bytes_ = detail::GemmProductScratchBytes(algorithm_, trans_a_, trans_b_, m_, n_,
                                                            k_, blocking_, sizeof(T), 1);
  }
}

template <typename T>
void GemmPlan<T>::ExecuteProduct(const T *a, const T *b, T beta, const T *c, T *y,
                                 detail::GemmScratch *scratch) const {
  if constexpr (std::is_same_v<T, float>) {
    if (prepared_wide_b_) {
      detail::GemmWidePreparedB(m_, n_, k_, alpha_, a, constant_b_.data(), beta, c, y,
                                blocking_.mr);
      return;
    }
  }
  routine_(trans_a_, trans_b_, m_, n_, k_, alpha_, a, b, beta, c, y, &blocking_, scratch);
}

template <typename T> void GemmPlan<T>::Execute(const T *a, const T *b, const T *c, T *y) const {
  Execute(a, b, c, y, nullptr);
}

template <typename T>
void GemmPlan<T>::Execute(const T *a, const T *b, const T *c, T *y,
                          detail::GemmScratch *scratch) const {
  ParticipantLimitScope participant_limit(
      scratch == nullptr ? RuntimeParticipantLimit(algorithm_, participant_limit_, useful_threads_)
                         : 1);
  std::optional<detail::ExecutionRegionScope> serial_region;
  if (scratch != nullptr) {
    serial_region.emplace();
  }
  if (m_ == 0 || n_ == 0) {
    return;
  }
  if (y == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: Y must not be null.");
  }
  if (k_ != 0 && a == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: A must not be null when K is nonzero.");
  }
  const T *resolved_b = has_constant_b_ ? constant_b_.data() : b;
  if (k_ != 0 && resolved_b == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: B must not be null when K is nonzero.");
  }
  ExecuteProduct(a, resolved_b, beta_, c, y, scratch);
}

template <typename T>
std::size_t GemmPlan<T>::ScratchBytes(std::size_t maximum_participants) const {
  if (maximum_participants == 1) {
    return serial_scratch_bytes_;
  }
  if (prepared_wide_b_) {
    return 0;
  }
  const std::size_t participants =
      std::min(ConfiguredParticipantLimit(maximum_participants),
               RuntimeParticipantLimit(algorithm_, participant_limit_, useful_threads_));
  return detail::GemmProductScratchBytes(algorithm_, trans_a_, trans_b_, m_, n_, k_, blocking_,
                                         sizeof(T), participants);
}

template <typename T> void GemmPlan<T>::Execute(const T *a, const T *c, T *y) const {
  if (!has_constant_b_) {
    throw std::logic_error(
        "ml_cpu_compute::GemmPlan: Execute without B requires a constant-B plan.");
  }
  Execute(a, nullptr, c, y);
}

template <typename T>
void GemmPlan<T>::Execute(const T *a, const T *b, const GemmEpilogue<T> &epilogue, T *y) const {
  ParticipantLimitScope participant_limit(
      RuntimeParticipantLimit(algorithm_, participant_limit_, useful_threads_));
  if (m_ == 0 || n_ == 0) {
    return;
  }
  ValidateGemmEpilogue(m_, n_, epilogue);
  if (y == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: Y must not be null.");
  }
  if (k_ != 0 && a == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: A must not be null when K is nonzero.");
  }
  const T *resolved_b = has_constant_b_ ? constant_b_.data() : b;
  if (k_ != 0 && resolved_b == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmPlan: B must not be null when K is nonzero.");
  }

  // Mirror GemmWithEpilogue's dispatch, but drive it through the plan's cached
  // algorithm/blocking routine instead of re-deriving the selection every run.
  const bool has_bias = epilogue.bias != nullptr && epilogue.beta != T(0) &&
                        epilogue.bias_layout != GemmBroadcast::kNone;
  const bool has_residual = epilogue.residual != nullptr && epilogue.residual_scale != T(0) &&
                            epilogue.residual_layout != GemmBroadcast::kNone;
  const bool has_activation = epilogue.activation != GemmActivation::kNone;
  const bool converts_output = epilogue.output_conversion != GemmOutputConversion::kNone;

  if (!has_bias && !has_residual && !has_activation && !converts_output) {
    ExecuteProduct(a, resolved_b, T(0), nullptr, y);
    return;
  }
  const bool matrix_bias_only = has_bias && epilogue.bias_layout == GemmBroadcast::kMatrix &&
                                !has_residual && !has_activation && !converts_output;
  if (matrix_bias_only) {
    ExecuteProduct(a, resolved_b, epilogue.beta, epilogue.bias, y);
    return;
  }
  if constexpr (std::is_same_v<T, float>) {
    bool medium_avx512_square = false;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
    medium_avx512_square =
        algorithm_ == GemmAlgorithm::kGeneral && EffectiveGemmSimdLevel() >= SimdLevel::kAVX512 &&
        !trans_a_ && !trans_b_ && m_ >= 128 && m_ <= 512 && n_ >= 128 && n_ <= 512 && k_ <= 512;
#endif
    const bool direct_broadcast_bias =
        has_bias && !has_residual && !has_activation && !converts_output;
    if (medium_avx512_square && direct_broadcast_bias &&
        epilogue.bias_layout != GemmBroadcast::kMatrix) {
      const float *row_bias = epilogue.bias;
      if (epilogue.bias_layout == GemmBroadcast::kScalar) {
        thread_local std::vector<float> scalar_row;
        scalar_row.assign(n_, epilogue.bias[0]);
        row_bias = scalar_row.data();
      }
      if (epilogue.bias_layout == GemmBroadcast::kColumn) {
        detail::GemmFloat32PlannedColumnBias(m_, n_, k_, alpha_, a, resolved_b, epilogue.beta,
                                             row_bias, y, &blocking_);
      } else {
        detail::GemmFloat32PlannedRowBias(m_, n_, k_, alpha_, a, resolved_b, epilogue.beta,
                                          row_bias, y, &blocking_);
      }
      return;
    }
  }
  // Fusing changes the reduction rounding order relative to a separate
  // epilogue, just like the existing full-matrix bias path. Keep the temporary
  // small enough to stay cache-friendly and use the separate epilogue above it.
  constexpr std::size_t kMaximumFusedBroadcastElements = 64 * 1024;
  const bool broadcast_bias_only = has_bias && epilogue.bias_layout != GemmBroadcast::kMatrix &&
                                   !has_residual && !has_activation && !converts_output &&
                                   m_ <= kMaximumFusedBroadcastElements / n_;
  if (broadcast_bias_only) {
    const T *expanded_bias = ExpandBroadcast(m_, n_, epilogue.bias, epilogue.bias_layout);
    ExecuteProduct(a, resolved_b, epilogue.beta, expanded_bias, y);
    return;
  }

  ExecuteProduct(a, resolved_b, T(0), nullptr, y);
  ApplyGemmEpilogue(m_, n_, epilogue, y);
}

template <typename T>
void GemmPlan<T>::Execute(const T *a, const GemmEpilogue<T> &epilogue, T *y) const {
  if (!has_constant_b_) {
    throw std::logic_error(
        "ml_cpu_compute::GemmPlan: Execute without B requires a constant-B plan.");
  }
  Execute(a, nullptr, epilogue, y);
}

GemmHalfPlan::GemmHalfPlan(const GemmHalfPlanOptions &options)
    : is_bfloat16_(options.is_bfloat16), trans_a_(options.trans_a), trans_b_(options.trans_b),
      m_(options.m), n_(options.n), k_(options.k), alpha_(options.alpha),
      algorithm_(detail::SelectHalfGemmAlgorithm(options.is_bfloat16, options.trans_a,
                                                 options.trans_b, options.m, options.n, options.k,
                                                 VectorLanes<float>(), RegisterRows<float>())),
      participant_limit_(detail::SelectGemmParticipantCount(
          options.m, options.n, options.k, ConfiguredParticipantLimit(options.maximum_participants),
          algorithm_ == GemmAlgorithm::kGeneral
              ? 0
              : TargetFmasPerParticipant(algorithm_, options.m, options.n, options.k,
                                         sizeof(float)))),
      blocking_(ResolveBlocking(options.blocking, sizeof(float), VectorLanes<float>(),
                                RegisterRows<float>(), options.m, options.n, options.k,
                                participant_limit_, false)),
      compact_blocking_(ResolveBlocking(options.compact_blocking, sizeof(std::uint16_t),
                                        VectorLanes<float>(), RegisterRows<float>(), options.m,
                                        options.n, options.k, participant_limit_, false)),
      useful_threads_(std::max(HalfUsefulThreads(options.is_bfloat16, options.trans_b, algorithm_,
                                                 options.m, options.n, options.k, blocking_,
                                                 participant_limit_, sizeof(float)),
                               HalfUsefulThreads(options.is_bfloat16, options.trans_b, algorithm_,
                                                 options.m, options.n, options.k, compact_blocking_,
                                                 participant_limit_, sizeof(std::uint16_t)))),
      routine_(SelectHalfRoutine(algorithm_)) {
  CheckedProduct(m_, k_, "A");
  CheckedProduct(k_, n_, "B");
  CheckedProduct(m_, n_, "Y");
  serial_scratch_bytes_ =
      detail::GemmProductScratchBytes(algorithm_, trans_a_, trans_b_, m_, n_, k_, blocking_,
                                      sizeof(float), 1, true, &compact_blocking_, is_bfloat16_);
}

std::size_t GemmHalfPlan::ScratchBytes(std::size_t maximum_participants) const {
  if (maximum_participants == 1) {
    return serial_scratch_bytes_;
  }
  const std::size_t participants =
      std::min(ConfiguredParticipantLimit(maximum_participants),
               RuntimeParticipantLimit(algorithm_, participant_limit_, useful_threads_));
  return detail::GemmProductScratchBytes(algorithm_, trans_a_, trans_b_, m_, n_, k_, blocking_,
                                         sizeof(float), participants, true, &compact_blocking_,
                                         is_bfloat16_);
}

void GemmHalfPlan::Execute(const std::uint16_t *a, const std::uint16_t *b,
                           const GemmEpilogue<float> &epilogue, float *y) const {
  Execute(a, b, epilogue, y, nullptr);
}

void GemmHalfPlan::Execute(const std::uint16_t *a, const std::uint16_t *b,
                           const GemmEpilogue<float> &epilogue, float *y,
                           detail::GemmScratch *scratch) const {
  ParticipantLimitScope participant_limit(
      scratch == nullptr ? RuntimeParticipantLimit(algorithm_, participant_limit_, useful_threads_)
                         : 1);
  std::optional<detail::ExecutionRegionScope> serial_region;
  if (scratch != nullptr) {
    serial_region.emplace();
  }
  if (m_ == 0 || n_ == 0) {
    return;
  }
  ValidateGemmEpilogue(m_, n_, epilogue);
  if (y == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::GemmHalfPlan: Y must not be null.");
  }
  if (k_ != 0 && a == nullptr) {
    throw std::invalid_argument(
        "ml_cpu_compute::GemmHalfPlan: A must not be null when K is nonzero.");
  }
  if (k_ != 0 && b == nullptr) {
    throw std::invalid_argument(
        "ml_cpu_compute::GemmHalfPlan: B must not be null when K is nonzero.");
  }
  // A single row of A is contiguous whether or not it is transposed.
  if (m_ == 1 && !trans_b_ && n_ <= kNarrowRowColumns && k_ != 0 &&
      k_ <= kNarrowRowSerialFmas / n_) {
    HalfRowTimesNarrowB(is_bfloat16_, n_, k_, alpha_, a, b, y);
    ApplyGemmEpilogue(m_, n_, epilogue, y);
    return;
  }
  if (m_ == 1 && trans_b_ && k_ != 0 && k_ <= kTransposedRowMaxK &&
      n_ <= kNarrowRowSerialFmas / k_) {
    HalfRowTimesTransposedB(is_bfloat16_, n_, k_, alpha_, a, b, y);
    ApplyGemmEpilogue(m_, n_, epilogue, y);
    return;
  }
  // FP16/BF16 has no fused bias micro-tiles: the plan's routine writes the raw
  // ``alpha * op(A) @ op(B)`` float32 product, then the epilogue adds the
  // broadcast bias/residual, applies the activation, and narrows the output.
  routine_(is_bfloat16_, trans_a_, trans_b_, m_, n_, k_, alpha_, a, b, y, &blocking_,
           &compact_blocking_, scratch);
  ApplyGemmEpilogue(m_, n_, epilogue, y);
}

template <typename T>
MatMulPlan<T>::MatMulPlan(std::span<const std::size_t> a_shape,
                          std::span<const std::size_t> b_shape, bool trans_a, bool trans_b,
                          std::span<const T> constant_b, T alpha)
    : MatMulPlan(PrepareMatMulDimensions(a_shape, b_shape, trans_a, trans_b), trans_a, trans_b,
                 constant_b, alpha) {}

template <typename T>
MatMulPlan<T>::MatMulPlan(std::size_t m, std::size_t n, std::size_t k, bool trans_a, bool trans_b,
                          std::span<const T> constant_b)
    : MatMulPlan(PrepareRankTwoMatMulDimensions(m, n, k, trans_a, trans_b), trans_a, trans_b,
                 constant_b, T(1)) {}

template <typename T>
MatMulPlan<T>::MatMulPlan(detail::MatMulDimensions dimensions, bool trans_a, bool trans_b,
                          std::span<const T> constant_b, T alpha)
    : output_shape_(std::move(dimensions.output_shape)),
      batch_shape_(std::move(dimensions.batch_shape)),
      a_batch_strides_(std::move(dimensions.a_batch_strides)),
      b_batch_strides_(std::move(dimensions.b_batch_strides)), batch_count_(dimensions.batch_count),
      output_matrix_elements_(CheckedProduct(dimensions.m, dimensions.n, "MatMul output matrix")),
      has_constant_b_(!constant_b.empty()), constant_b_(constant_b.begin(), constant_b.end()),
      gemm_plan_(
          GemmPlanOptions<T>{trans_a, trans_b, dimensions.m, dimensions.n, dimensions.k, alpha}) {
  if (has_constant_b_ && constant_b_.size() != dimensions.b_element_count) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: constant B size does not match its shape.");
  }
}

template <typename T>
std::size_t MatMulPlan<T>::BatchOffset(std::size_t batch,
                                       std::span<const std::size_t> strides) const {
  return MatMulBatchOffset(batch, batch_shape_, strides);
}

IntegerMatMulExecutionPlan::IntegerMatMulExecutionPlan(std::span<const std::size_t> a_shape,
                                                       std::span<const std::size_t> b_shape)
    : dimensions_(PrepareMatMulDimensions(a_shape, b_shape, false, false)) {}

template <typename T>
void IntegerMatMulExecutionPlan::ExecuteTyped(const T *a, const T *b, T *y) const {
  const auto &dim = dimensions_;
  const auto m = dim.m, n = dim.n, k = dim.k;
  if (dim.batch_count == 0 || m == 0 || n == 0) {
    return;
  }
  if (y == nullptr || (k != 0 && (a == nullptr || b == nullptr))) {
    throw std::invalid_argument("ml_cpu_compute::IntegerMatMulExecutionPlan: null matrix buffer.");
  }
  const auto rows = CheckedProduct(dim.batch_count, m, "MatMul rows");
  if (rows > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::overflow_error("ml_cpu_compute::IntegerMatMulExecutionPlan: too many output rows.");
  }
  const double work = static_cast<double>(k) * static_cast<double>(n);
  const ExecutionWorkCost cost{(work + static_cast<double>(k)) * sizeof(T),
                               static_cast<double>(n) * sizeof(T), work};
  ExecuteCostedRanges(
      static_cast<std::int64_t>(rows), cost, ExecutionSchedule{2, 1, ExecutionThreadCount()}, 1,
      [&](std::int64_t begin, std::int64_t end) {
        for (auto index = begin; index < end; ++index) {
          const auto row = static_cast<std::size_t>(index);
          T *out = y + row * n;
          std::fill_n(out, n, T{0});
          if (k == 0) {
            continue;
          }
          const auto batch = row / m;
          const T *left =
              a + MatMulBatchOffset(batch, dim.batch_shape, dim.a_batch_strides) + (row % m) * k;
          const T *right = b + MatMulBatchOffset(batch, dim.batch_shape, dim.b_batch_strides);
          for (std::size_t depth = 0; depth < k; ++depth) {
            for (std::size_t col = 0; col < n; ++col) {
              out[col] += left[depth] * right[depth * n + col];
            }
          }
        }
      });
}

void IntegerMatMulExecutionPlan::Execute(const std::uint32_t *a, const std::uint32_t *b,
                                         std::uint32_t *y) const {
  ExecuteTyped(a, b, y);
}

void IntegerMatMulExecutionPlan::Execute(const std::uint64_t *a, const std::uint64_t *b,
                                         std::uint64_t *y) const {
  ExecuteTyped(a, b, y);
}

template <typename T> void MatMulPlan<T>::Execute(const T *a, const T *b, T *y) const {
  if (batch_count_ == 0 || output_matrix_elements_ == 0) {
    return;
  }
  if (y == nullptr) {
    throw std::invalid_argument("ml_cpu_compute::MatMulPlan: Y must not be null.");
  }
  if (gemm_plan_.k() != 0 && a == nullptr) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: A must not be null when K is nonzero.");
  }
  const T *resolved_b = has_constant_b_ ? constant_b_.data() : b;
  if (gemm_plan_.k() != 0 && resolved_b == nullptr) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: B must not be null when K is nonzero.");
  }

  const auto execute = [&](std::int64_t begin, std::int64_t end, detail::GemmScratch *scratch) {
    for (std::int64_t offset = begin; offset < end; ++offset) {
      const std::size_t batch = static_cast<std::size_t>(offset);
      const T *batch_a = a == nullptr ? nullptr : a + BatchOffset(batch, a_batch_strides_);
      const T *batch_b =
          resolved_b == nullptr ? nullptr : resolved_b + BatchOffset(batch, b_batch_strides_);
      gemm_plan_.Execute(batch_a, batch_b, nullptr, y + batch * output_matrix_elements_, scratch);
    }
  };
  if (PreferMatMulBatchParallelism(batch_count_, gemm_plan_.useful_threads())) {
    ExecuteBatchRanges(
        batch_count_, GemmWork(gemm_plan_),
        [&](std::int64_t, std::int64_t) { return gemm_plan_.ScratchBytes(1); }, execute);
  } else {
    execute(0, static_cast<std::int64_t>(batch_count_), nullptr);
  }
}

template <typename T> void MatMulPlan<T>::Execute(const T *a, T *y) const {
  if (!has_constant_b_ && gemm_plan_.k() != 0 && batch_count_ != 0 &&
      output_matrix_elements_ != 0) {
    throw std::logic_error(
        "ml_cpu_compute::MatMulPlan: Execute without B requires a constant-B plan.");
  }
  Execute(a, nullptr, y);
}

template <typename T>
std::size_t MatMulPlan<T>::ScratchBytes(std::size_t maximum_participants) const {
  if (batch_count_ == 0 || output_matrix_elements_ == 0) {
    return 0;
  }
  const std::size_t concurrent_batches =
      std::min(batch_count_, ConfiguredParticipantLimit(maximum_participants));
  return std::max(gemm_plan_.ScratchBytes(maximum_participants),
                  concurrent_batches <= 1
                      ? gemm_plan_.ScratchBytes(1)
                      : CheckedMultiply(concurrent_batches,
                                        detail::GemmBatchScratchBytes(gemm_plan_.ScratchBytes(1)),
                                        "MatMul", "scratch bytes"));
}

template <typename T>
std::size_t MatMulPlan<T>::HalfScratchBytes(bool is_bfloat16,
                                            std::size_t maximum_participants) const {
  const GemmHalfPlan half_plan({is_bfloat16, gemm_plan_.trans_a(), gemm_plan_.trans_b(),
                                gemm_plan_.m(), gemm_plan_.n(), gemm_plan_.k()});
  return HalfScratchBytes(half_plan, maximum_participants);
}

template <typename T>
std::size_t MatMulPlan<T>::HalfScratchBytes(const GemmHalfPlan &half_plan,
                                            std::size_t maximum_participants) const {
  if (half_plan.m() != gemm_plan_.m() || half_plan.n() != gemm_plan_.n() ||
      half_plan.k() != gemm_plan_.k() || half_plan.trans_a() != gemm_plan_.trans_a() ||
      half_plan.trans_b() != gemm_plan_.trans_b()) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: half GEMM plan dimensions do not match.");
  }
  if (batch_count_ == 0 || output_matrix_elements_ == 0) {
    return 0;
  }
  const std::size_t concurrent_batches =
      std::min(batch_count_, ConfiguredParticipantLimit(maximum_participants));
  const std::size_t packing =
      std::max(half_plan.ScratchBytes(maximum_participants),
               concurrent_batches <= 1
                   ? half_plan.ScratchBytes(1)
                   : CheckedMultiply(concurrent_batches,
                                     detail::GemmBatchScratchBytes(half_plan.ScratchBytes(1)),
                                     "MatMul", "half scratch"));
  std::size_t row_chunk_packing = 0;
  const HalfRowChunks row_chunks =
      PlanHalfRowChunks(half_plan, batch_count_, static_cast<std::size_t>(ExecutionThreadCount()));
  if (row_chunks.chunks != 0) {
    const std::size_t task_scratch =
        std::max(MakeHalfRowChunkPlan(half_plan, row_chunks.chunk_rows).ScratchBytes(1),
                 MakeHalfRowChunkPlan(half_plan, row_chunks.tail_rows).ScratchBytes(1));
    const std::size_t concurrent_tasks =
        std::min(CheckedProduct(batch_count_, row_chunks.chunks, "MatMul row chunks"),
                 ConfiguredParticipantLimit(maximum_participants));
    row_chunk_packing =
        CheckedMultiply(concurrent_tasks, detail::GemmBatchScratchBytes(task_scratch), "MatMul",
                        "row chunk scratch");
  }
  const std::size_t workspace =
      CheckedMultiply(CheckedMultiply(batch_count_, output_matrix_elements_, "MatMul", "workspace"),
                      sizeof(float), "MatMul", "workspace bytes");
  return CheckedAdd(workspace, std::max(packing, row_chunk_packing), "MatMul",
                    "half scratch bytes");
}

template <typename T>
bool MatMulPlan<T>::ExecuteHalfRowChunks(const GemmHalfPlan &half_plan, const std::uint16_t *a,
                                         const std::uint16_t *b,
                                         const GemmEpilogue<float> &epilogue, float *y) const {
  // Too few batches to occupy the executor: also split each product by rows.
  // Row slices of a non-transposed A and of Y stay contiguous, so every task
  // runs a serial GEMM on its own slice. Broadcast bias and residual layouts
  // are indexed by row and keep the per-batch path.
  if (epilogue.bias != nullptr || epilogue.residual != nullptr || ExecutionInParallelRegion()) {
    return false;
  }
  const HalfRowChunks layout =
      PlanHalfRowChunks(half_plan, batch_count_, static_cast<std::size_t>(ExecutionThreadCount()));
  if (layout.chunks == 0) {
    return false;
  }
  const std::size_t n = half_plan.n();
  const std::size_t k = half_plan.k();
  const std::size_t chunks = layout.chunks;
  const std::size_t chunk_rows = layout.chunk_rows;
  const GemmHalfPlan chunk_plan = MakeHalfRowChunkPlan(half_plan, chunk_rows);
  const GemmHalfPlan tail_plan = MakeHalfRowChunkPlan(half_plan, layout.tail_rows);
  const std::size_t tasks = CheckedProduct(batch_count_, chunks, "MatMul row chunks");
  const double cost = static_cast<double>(chunk_rows) * n * k / kGemmFmasPerParallelWorkUnit;
  const std::size_t scratch_bytes = std::max(chunk_plan.ScratchBytes(1), tail_plan.ScratchBytes(1));
  ExecuteBatchRanges(
      tasks, cost, [&](std::int64_t, std::int64_t) { return scratch_bytes; },
      [&](std::int64_t begin, std::int64_t end, detail::GemmScratch *scratch) {
        for (std::int64_t task = begin; task < end; ++task) {
          const std::size_t batch = static_cast<std::size_t>(task) / chunks;
          const std::size_t chunk = static_cast<std::size_t>(task) % chunks;
          const std::size_t row = chunk * chunk_rows;
          const GemmHalfPlan &plan = chunk + 1 == chunks ? tail_plan : chunk_plan;
          const std::size_t output = batch * output_matrix_elements_ + row * n;
          GemmEpilogue<float> chunk_epilogue = epilogue;
          chunk_epilogue.converted_output += output;
          plan.Execute(a + BatchOffset(batch, a_batch_strides_) + row * k,
                       b + BatchOffset(batch, b_batch_strides_), chunk_epilogue, y + output,
                       scratch);
        }
      });
  return true;
}

template <typename T>
void MatMulPlan<T>::ExecuteHalf(const GemmHalfPlan &half_plan, const std::uint16_t *a,
                                const std::uint16_t *b, const GemmEpilogue<float> &epilogue,
                                float *y) const {
  if (half_plan.m() != gemm_plan_.m() || half_plan.n() != gemm_plan_.n() ||
      half_plan.k() != gemm_plan_.k() || half_plan.trans_a() != gemm_plan_.trans_a() ||
      half_plan.trans_b() != gemm_plan_.trans_b()) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: half GEMM plan dimensions do not match.");
  }
  if (batch_count_ == 0 || output_matrix_elements_ == 0) {
    return;
  }
  if (y == nullptr || epilogue.converted_output == nullptr) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: half Y workspace and converted output must not be null.");
  }
  if (half_plan.k() != 0 && (a == nullptr || b == nullptr)) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulPlan: half A and B must not be null when K is nonzero.");
  }

  ValidateGemmEpilogue(half_plan.m(), half_plan.n(), epilogue);
  if (PreferMatMulBatchParallelism(batch_count_, half_plan.useful_threads()) &&
      ExecuteHalfRowChunks(half_plan, a, b, epilogue, y)) {
    return;
  }
  const auto execute = [&](std::int64_t begin, std::int64_t end, detail::GemmScratch *scratch) {
    for (std::int64_t offset = begin; offset < end; ++offset) {
      const std::size_t batch = static_cast<std::size_t>(offset);
      const std::uint16_t *batch_a =
          a == nullptr ? nullptr : a + BatchOffset(batch, a_batch_strides_);
      const std::uint16_t *batch_b =
          b == nullptr ? nullptr : b + BatchOffset(batch, b_batch_strides_);
      GemmEpilogue<float> batch_epilogue = epilogue;
      batch_epilogue.converted_output += batch * output_matrix_elements_;
      half_plan.Execute(batch_a, batch_b, batch_epilogue, y + batch * output_matrix_elements_,
                        scratch);
    }
  };
  if (PreferMatMulBatchParallelism(batch_count_, half_plan.useful_threads())) {
    ExecuteBatchRanges(
        batch_count_, GemmWork(gemm_plan_),
        [&](std::int64_t, std::int64_t) { return half_plan.ScratchBytes(1); }, execute);
  } else {
    execute(0, static_cast<std::int64_t>(batch_count_), nullptr);
  }
}

template <typename T>
void StridedBatchedGemm(const GemmPlan<T> &plan, std::size_t batch_count, const T *a,
                        std::ptrdiff_t stride_a, const T *b, std::ptrdiff_t stride_b, const T *c,
                        std::ptrdiff_t stride_c, T *y, std::ptrdiff_t stride_y) {
  if (batch_count != 0 && (a == nullptr || y == nullptr)) {
    throw std::invalid_argument("ml_cpu_compute::StridedBatchedGemm: A and Y must not be null.");
  }
  if (batch_count != 0 && !plan.has_constant_b() && b == nullptr) {
    throw std::invalid_argument(
        "ml_cpu_compute::StridedBatchedGemm: B must not be null for a dynamic-B plan.");
  }
  const auto execute = [&](std::int64_t begin, std::int64_t end, detail::GemmScratch *scratch) {
    for (std::int64_t batch = begin; batch < end; ++batch) {
      const auto offset = static_cast<std::ptrdiff_t>(batch);
      plan.Execute(a + offset * stride_a, plan.has_constant_b() ? nullptr : b + offset * stride_b,
                   c == nullptr ? nullptr : c + offset * stride_c, y + offset * stride_y, scratch);
    }
  };
  if (plan.useful_threads() == 1) {
    ExecuteBatchRanges(
        batch_count, GemmWork(plan),
        [&](std::int64_t, std::int64_t) { return plan.ScratchBytes(1); }, execute);
  } else {
    execute(0, static_cast<std::int64_t>(batch_count), nullptr);
  }
}

template <typename T> void GroupedGemm(std::span<const GroupedGemmProblem<T>> problems) {
  for (const GroupedGemmProblem<T> &problem : problems) {
    if (problem.plan == nullptr) {
      throw std::invalid_argument(
          "ml_cpu_compute::GroupedGemm: every problem must reference a plan.");
    }
    if (problem.plan->m() != 0 && problem.plan->n() != 0) {
      if (problem.y == nullptr) {
        throw std::invalid_argument(
            "ml_cpu_compute::GroupedGemm: Y must not be null for a nonempty problem.");
      }
      if (problem.plan->k() != 0 && problem.a == nullptr) {
        throw std::invalid_argument(
            "ml_cpu_compute::GroupedGemm: A must not be null when K is nonzero.");
      }
      if (problem.plan->k() != 0 && !problem.plan->has_constant_b() && problem.b == nullptr) {
        throw std::invalid_argument(
            "ml_cpu_compute::GroupedGemm: B must not be null for a dynamic-B plan.");
      }
    }
  }

  const auto execute = [&](std::int64_t begin, std::int64_t end, detail::GemmScratch *scratch) {
    for (std::int64_t index = begin; index < end; ++index) {
      const GroupedGemmProblem<T> &problem = problems[static_cast<std::size_t>(index)];
      problem.plan->Execute(problem.a, problem.b, problem.c, problem.y, scratch);
    }
  };
  if (PreferBatchParallelism(problems)) {
    double average_cost = 0;
    for (const GroupedGemmProblem<T> &problem : problems) {
      average_cost += GemmWork(*problem.plan);
    }
    average_cost = problems.empty() ? 1.0 : average_cost / static_cast<double>(problems.size());
    ExecuteBatchRanges(
        problems.size(), average_cost,
        [&](std::int64_t begin, std::int64_t end) {
          std::size_t bytes = 0;
          for (std::int64_t index = begin; index < end; ++index) {
            bytes =
                std::max(bytes, problems[static_cast<std::size_t>(index)].plan->ScratchBytes(1));
          }
          return bytes;
        },
        execute);
  } else {
    execute(0, static_cast<std::int64_t>(problems.size()), nullptr);
  }
}

template class GemmPlan<float>;
template class GemmPlan<double>;
template class MatMulPlan<float>;
template class MatMulPlan<double>;

template void StridedBatchedGemm<float>(const GemmPlan<float> &, std::size_t, const float *,
                                        std::ptrdiff_t, const float *, std::ptrdiff_t,
                                        const float *, std::ptrdiff_t, float *, std::ptrdiff_t);
template void StridedBatchedGemm<double>(const GemmPlan<double> &, std::size_t, const double *,
                                         std::ptrdiff_t, const double *, std::ptrdiff_t,
                                         const double *, std::ptrdiff_t, double *, std::ptrdiff_t);
template void GroupedGemm<float>(std::span<const GroupedGemmProblem<float>>);
template void GroupedGemm<double>(std::span<const GroupedGemmProblem<double>>);

} // namespace ml_cpu_compute
