// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cpu_compute/math/gemm/gemm_common.h"
#include "ml_cpu_compute/math/math.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace ml_cpu_compute {

namespace detail {

struct MatMulDimensions {
  std::vector<std::size_t> output_shape;
  std::vector<std::size_t> batch_shape;
  std::vector<std::size_t> a_batch_strides;
  std::vector<std::size_t> b_batch_strides;
  std::size_t m = 0;
  std::size_t n = 0;
  std::size_t k = 0;
  std::size_t batch_count = 0;
  std::size_t b_element_count = 0;
};

} // namespace detail

/// Immutable inputs used to prepare a typed :cpp:class:`GemmPlan`.
template <typename T> struct GemmPlanOptions {
  bool trans_a = false;
  bool trans_b = false;
  std::size_t m = 0;
  std::size_t n = 0;
  std::size_t k = 0;
  T alpha = T(1);
  T beta = T(0);

  /// Optional physical B matrix copied into plan-owned storage.
  ///
  /// Its size must be ``k * n`` elements, regardless of ``trans_b``. An empty
  /// span selects a dynamic B supplied to :cpp:func:`GemmPlan::Execute`.
  std::span<const T> constant_b;
  GemmBlocking blocking;
  std::size_t maximum_participants = 0;
};

/// Reusable prepared rank-2 general matrix multiplication.
///
/// The plan owns constant B when supplied, records the selected blocking and
/// typed algorithm entry point, and can be reused for multiple A/C tensors.
template <typename T> class GemmPlan {
public:
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "GemmPlan supports float and double.");

  explicit GemmPlan(const GemmPlanOptions<T> &options);

  void Execute(const T *a, const T *b, const T *c, T *y) const;
  /// Executes a serial product using an exclusive preallocated batch slice.
  void Execute(const T *a, const T *b, const T *c, T *y, detail::GemmScratch *scratch) const;
  void Execute(const T *a, const T *c, T *y) const;

  /// Executes the prepared product and applies ``epilogue`` (broadcast bias,
  /// residual, activation, and optional FP16/BF16 narrowing) in place, reusing
  /// the plan's cached algorithm, blocking, and thread count. ``b`` supplies the
  /// dynamic right-hand matrix; a constant-B plan ignores it.
  void Execute(const T *a, const T *b, const GemmEpilogue<T> &epilogue, T *y) const;

  /// Constant-B overload of the epilogue-aware :cpp:func:`Execute`.
  void Execute(const T *a, const GemmEpilogue<T> &epilogue, T *y) const;

  bool trans_a() const noexcept { return trans_a_; }
  bool trans_b() const noexcept { return trans_b_; }
  std::size_t m() const noexcept { return m_; }
  std::size_t n() const noexcept { return n_; }
  std::size_t k() const noexcept { return k_; }
  T alpha() const noexcept { return alpha_; }
  T beta() const noexcept { return beta_; }
  GemmAlgorithm algorithm() const noexcept { return algorithm_; }
  const GemmBlocking &blocking() const noexcept { return blocking_; }
  std::size_t useful_threads() const noexcept { return useful_threads_; }
  /// Plan-admitted executor budget, independent of the current executor.
  std::size_t maximum_participants() const noexcept {
    return algorithm_ == GemmAlgorithm::kSkinnyM ? useful_threads_ : participant_limit_;
  }
  bool has_constant_b() const noexcept { return has_constant_b_; }
  bool has_prepared_b() const noexcept { return prepared_wide_b_; }

  /// Conservative product scratch bound, excluding inputs, output and plan-owned weights.
  /// Zero participants covers every executor, not just the calling thread's executor.
  /// Bias/activation epilogue storage is not included.
  std::size_t ScratchBytes(std::size_t maximum_participants = 0) const;

private:
  using RoutineFn = void (*)(bool, bool, std::size_t, std::size_t, std::size_t, T, const T *,
                             const T *, T, const T *, T *, const GemmBlocking *,
                             detail::GemmScratch *);

  bool trans_a_;
  bool trans_b_;
  std::size_t m_;
  std::size_t n_;
  std::size_t k_;
  T alpha_;
  T beta_;
  GemmAlgorithm algorithm_;
  std::size_t participant_limit_;
  GemmBlocking blocking_;
  std::size_t useful_threads_;
  bool has_constant_b_;
  bool prepared_wide_b_ = false;
  std::vector<T> constant_b_;
  std::size_t serial_scratch_bytes_ = 0;
  RoutineFn routine_;

  void ExecuteProduct(const T *a, const T *b, T beta, const T *c, T *y,
                      detail::GemmScratch *scratch = nullptr) const;
};

/// Immutable inputs used to prepare a :cpp:class:`GemmHalfPlan`.
struct GemmHalfPlanOptions {
  bool is_bfloat16 = false;
  bool trans_a = false;
  bool trans_b = false;
  std::size_t m = 0;
  std::size_t n = 0;
  std::size_t k = 0;
  float alpha = 1.0f;
  GemmBlocking blocking;
  GemmBlocking compact_blocking;
  std::size_t maximum_participants = 0;
};

/// Reusable prepared rank-2 FP16/BF16 general matrix multiplication.
///
/// Native FP16/BF16 routines keep compact panels in the source format; fallback
/// paths convert to float32 while packing or reducing. The plan records both
/// blocking profiles and the selected algorithm once. B is always dynamic.
class GemmHalfPlan {
public:
  explicit GemmHalfPlan(const GemmHalfPlanOptions &options);

  /// Executes ``alpha * op(A) @ op(B)`` into the float32 workspace ``y`` and
  /// applies ``epilogue`` (broadcast bias, residual, activation, and the
  /// FP16/BF16 output narrowing) in place, reusing the plan's cached algorithm,
  /// blocking, and thread count. ``a`` and ``b`` are raw 16-bit patterns.
  void Execute(const std::uint16_t *a, const std::uint16_t *b, const GemmEpilogue<float> &epilogue,
               float *y) const;
  /// Borrows an exclusive preallocated slice for serial batch execution.
  void Execute(const std::uint16_t *a, const std::uint16_t *b, const GemmEpilogue<float> &epilogue,
               float *y, detail::GemmScratch *scratch) const;

  bool is_bfloat16() const noexcept { return is_bfloat16_; }
  bool trans_a() const noexcept { return trans_a_; }
  bool trans_b() const noexcept { return trans_b_; }
  std::size_t m() const noexcept { return m_; }
  std::size_t n() const noexcept { return n_; }
  std::size_t k() const noexcept { return k_; }
  float alpha() const noexcept { return alpha_; }
  GemmAlgorithm algorithm() const noexcept { return algorithm_; }
  const GemmBlocking &blocking() const noexcept { return blocking_; }
  const GemmBlocking &compact_blocking() const noexcept { return compact_blocking_; }
  std::size_t useful_threads() const noexcept { return useful_threads_; }
  std::size_t maximum_participants() const noexcept {
    return algorithm_ == GemmAlgorithm::kSkinnyM ? useful_threads_ : participant_limit_;
  }

  /// Product packing/partial-reduction storage; excludes the caller-owned FP32 output.
  std::size_t ScratchBytes(std::size_t maximum_participants = 0) const;

private:
  using RoutineFn = void (*)(bool, bool, bool, std::size_t, std::size_t, std::size_t, float,
                             const std::uint16_t *, const std::uint16_t *, float *,
                             const GemmBlocking *, const GemmBlocking *, detail::GemmScratch *);

  bool is_bfloat16_;
  bool trans_a_;
  bool trans_b_;
  std::size_t m_;
  std::size_t n_;
  std::size_t k_;
  float alpha_;
  GemmAlgorithm algorithm_;
  std::size_t participant_limit_;
  GemmBlocking blocking_;
  GemmBlocking compact_blocking_;
  std::size_t useful_threads_;
  std::size_t serial_scratch_bytes_ = 0;
  RoutineFn routine_;
};

/// Prepared ONNX MatMul shape and broadcast adapter.
template <typename T> class MatMulPlan {
public:
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "MatMulPlan supports float and double.");

  /// ``alpha`` scales every product, as in ``com.microsoft::FusedMatMul``.
  MatMulPlan(std::span<const std::size_t> a_shape, std::span<const std::size_t> b_shape,
             bool trans_a = false, bool trans_b = false, std::span<const T> constant_b = {},
             T alpha = T(1));
  MatMulPlan(std::size_t m, std::size_t n, std::size_t k, bool trans_a = false,
             bool trans_b = false, std::span<const T> constant_b = {});

  void Execute(const T *a, const T *b, T *y) const;
  void Execute(const T *a, T *y) const;
  void ExecuteHalf(const GemmHalfPlan &half_plan, const std::uint16_t *a, const std::uint16_t *b,
                   const GemmEpilogue<float> &epilogue, float *y) const;

  std::span<const std::size_t> output_shape() const noexcept { return output_shape_; }
  std::span<const std::size_t> batch_shape() const noexcept { return batch_shape_; }
  std::size_t batch_count() const noexcept { return batch_count_; }
  bool has_constant_b() const noexcept { return has_constant_b_; }
  const GemmPlan<T> &gemm_plan() const noexcept { return gemm_plan_; }

  /// Product scratch including concurrent broadcast batches, excluding output tensors.
  std::size_t ScratchBytes(std::size_t maximum_participants = 0) const;
  /// As above for compact inputs, including the full caller-owned FP32 output workspace.
  std::size_t HalfScratchBytes(bool is_bfloat16, std::size_t maximum_participants = 0) const;
  /// As above, using the exact half-precision plan passed to ExecuteHalf. Includes the
  /// concurrent row-chunk scratch selected for the current executor's thread count.
  std::size_t HalfScratchBytes(const GemmHalfPlan &half_plan,
                               std::size_t maximum_participants = 0) const;

private:
  MatMulPlan(detail::MatMulDimensions dimensions, bool trans_a, bool trans_b,
             std::span<const T> constant_b, T alpha);

  std::size_t BatchOffset(std::size_t batch, std::span<const std::size_t> strides) const;
  bool ExecuteHalfRowChunks(const GemmHalfPlan &half_plan, const std::uint16_t *a,
                            const std::uint16_t *b, const GemmEpilogue<float> &epilogue,
                            float *y) const;

  std::vector<std::size_t> output_shape_;
  std::vector<std::size_t> batch_shape_;
  std::vector<std::size_t> a_batch_strides_;
  std::vector<std::size_t> b_batch_strides_;
  std::size_t batch_count_;
  std::size_t output_matrix_elements_;
  bool has_constant_b_;
  std::vector<T> constant_b_;
  GemmPlan<T> gemm_plan_;
};

/// ONNX MatMul on 32- or 64-bit integer bit patterns, with modular arithmetic.
class IntegerMatMulExecutionPlan {
public:
  IntegerMatMulExecutionPlan(std::span<const std::size_t> a_shape,
                             std::span<const std::size_t> b_shape);

  std::span<const std::size_t> output_shape() const noexcept { return dimensions_.output_shape; }
  void Execute(const std::uint32_t *a, const std::uint32_t *b, std::uint32_t *y) const;
  void Execute(const std::uint64_t *a, const std::uint64_t *b, std::uint64_t *y) const;

private:
  template <typename T> void ExecuteTyped(const T *a, const T *b, T *y) const;
  detail::MatMulDimensions dimensions_;
};

/// Executes equally-shaped products whose matrix starts are separated by
/// element strides. C may be null when the plan has no bias.
template <typename T>
void StridedBatchedGemm(const GemmPlan<T> &plan, std::size_t batch_count, const T *a,
                        std::ptrdiff_t stride_a, const T *b, std::ptrdiff_t stride_b, const T *c,
                        std::ptrdiff_t stride_c, T *y, std::ptrdiff_t stride_y);

/// One independently planned product in a grouped Gemm invocation.
template <typename T> struct GroupedGemmProblem {
  const GemmPlan<T> *plan = nullptr;
  const T *a = nullptr;
  const T *b = nullptr;
  const T *c = nullptr;
  T *y = nullptr;
};

/// Executes a heterogeneous collection of independently planned products.
template <typename T> void GroupedGemm(std::span<const GroupedGemmProblem<T>> problems);

extern template class GemmPlan<float>;
extern template class GemmPlan<double>;
extern template class MatMulPlan<float>;
extern template class MatMulPlan<double>;

extern template void StridedBatchedGemm<float>(const GemmPlan<float> &, std::size_t, const float *,
                                               std::ptrdiff_t, const float *, std::ptrdiff_t,
                                               const float *, std::ptrdiff_t, float *,
                                               std::ptrdiff_t);
extern template void StridedBatchedGemm<double>(const GemmPlan<double> &, std::size_t,
                                                const double *, std::ptrdiff_t, const double *,
                                                std::ptrdiff_t, const double *, std::ptrdiff_t,
                                                double *, std::ptrdiff_t);
extern template void GroupedGemm<float>(std::span<const GroupedGemmProblem<float>>);
extern template void GroupedGemm<double>(std::span<const GroupedGemmProblem<double>>);

} // namespace ml_cpu_compute
