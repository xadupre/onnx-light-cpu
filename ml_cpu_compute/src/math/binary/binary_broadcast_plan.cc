// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/binary/binary_broadcast_plan.h"

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/binary/binary_arithmetic.h"
#include "ml_cpu_compute/math/binary/binary_comparison.h"
#include "ml_cpu_compute/math/binary/binary_execution_schedule.h"
#include "ml_cpu_compute/math/binary/binary_integer_arithmetic.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ml_cpu_compute {
namespace {

std::vector<std::int64_t> AlignShape(std::span<const std::int64_t> shape, std::size_t rank) {
  std::vector<std::int64_t> aligned(rank, 1);
  for (std::size_t i = 0; i < shape.size(); ++i) {
    aligned[rank - shape.size() + i] = shape[i];
  }
  return aligned;
}

std::vector<std::int64_t> BroadcastShape(std::string_view op_name,
                                         std::span<const std::int64_t> left,
                                         std::span<const std::int64_t> right) {
  const std::size_t rank = std::max(left.size(), right.size());
  const std::vector<std::int64_t> aligned_left = AlignShape(left, rank);
  const std::vector<std::int64_t> aligned_right = AlignShape(right, rank);
  std::vector<std::int64_t> output(rank, 1);
  for (std::size_t i = 0; i < rank; ++i) {
    if (aligned_left[i] == aligned_right[i]) {
      output[i] = aligned_left[i];
    } else if (aligned_left[i] == 1) {
      output[i] = aligned_right[i];
    } else if (aligned_right[i] == 1) {
      output[i] = aligned_left[i];
    } else {
      throw std::invalid_argument("ml_cpu_compute::" + std::string(op_name) +
                                  ": input shapes are not multidirectional-broadcastable.");
    }
  }
  return output;
}

std::vector<std::ptrdiff_t> ComputeStrides(const std::vector<std::int64_t> &aligned_shape,
                                           const std::vector<std::int64_t> &output_shape) {
  std::vector<std::ptrdiff_t> strides(aligned_shape.size(), 0);
  std::ptrdiff_t stride = 1;
  for (std::size_t i = aligned_shape.size(); i-- > 0;) {
    strides[i] = aligned_shape[i] == 1 && output_shape[i] != 1 ? 0 : stride;
    stride *= static_cast<std::ptrdiff_t>(aligned_shape[i]);
  }
  return strides;
}

bool CanMerge(const BinaryBroadcastPlan::Dimension &outer,
              const BinaryBroadcastPlan::Dimension &inner) {
  const auto mergeable = [&](std::ptrdiff_t outer_stride, std::ptrdiff_t inner_stride) {
    if (outer_stride == 0 && inner_stride == 0) {
      return true;
    }
    return outer_stride == static_cast<std::ptrdiff_t>(inner.extent) * inner_stride;
  };
  return mergeable(outer.left_stride, inner.left_stride) &&
         mergeable(outer.right_stride, inner.right_stride) &&
         outer.output_stride == static_cast<std::ptrdiff_t>(inner.extent) * inner.output_stride;
}

struct PreparedInt32Divisor {
  explicit PreparedInt32Divisor(std::int32_t divisor)
      : divider(detail::IntegerMagnitude(divisor)), negative(divisor < 0) {}

  std::int32_t Divide(std::uint32_t magnitude, bool numerator_negative) const noexcept {
    const auto quotient = divider.Divide(magnitude);
    return std::bit_cast<std::int32_t>(negative != numerator_negative ? std::uint32_t{0} - quotient
                                                                      : quotient);
  }

  detail::IntegerDivider<std::uint32_t> divider;
  bool negative;
};

static_assert(std::is_trivially_destructible_v<PreparedInt32Divisor>);

void ExecutePreparedInt32DivRows(const std::int32_t *left, const PreparedInt32Divisor *right,
                                 std::int32_t *output, std::size_t width, std::size_t begin,
                                 std::size_t end) noexcept {
  for (std::size_t row = begin; row < end; ++row) {
    auto *out = output + row * width;
    const auto numerator = left[row];
    const auto magnitude = detail::IntegerMagnitude(numerator);
    for (std::size_t col = 0; col < width; ++col) {
      out[col] = right[col].Divide(magnitude, numerator < 0);
    }
  }
}

} // namespace

BinaryBroadcastPlan::BinaryBroadcastPlan(const BinaryOperationDescriptor &descriptor,
                                         DataType left_type, DataType right_type,
                                         DataType output_type,
                                         std::span<const std::int64_t> left_shape,
                                         std::span<const std::int64_t> right_shape)
    : descriptor_(descriptor),
      adapter_(descriptor.ResolveAdapter(left_type, right_type, output_type)) {
  output_shape_ = BroadcastShape(descriptor.op_type(), left_shape, right_shape);
  const std::size_t rank = output_shape_.size();
  const std::vector<std::int64_t> aligned_left = AlignShape(left_shape, rank);
  const std::vector<std::int64_t> aligned_right = AlignShape(right_shape, rank);
  const std::vector<std::ptrdiff_t> left_strides = ComputeStrides(aligned_left, output_shape_);
  const std::vector<std::ptrdiff_t> right_strides = ComputeStrides(aligned_right, output_shape_);

  std::ptrdiff_t output_stride = 1;
  for (std::size_t i = rank; i-- > 0;) {
    if (output_shape_[i] != 1) {
      dimensions_.push_back(Dimension{static_cast<std::size_t>(output_shape_[i]), left_strides[i],
                                      right_strides[i], output_stride});
    }
    output_stride *= output_shape_[i];
  }
  std::reverse(dimensions_.begin(), dimensions_.end());
  std::vector<Dimension> coalesced;
  for (const Dimension &dimension : dimensions_) {
    if (!coalesced.empty() && CanMerge(coalesced.back(), dimension)) {
      coalesced.back().extent *= dimension.extent;
      coalesced.back().left_stride = dimension.left_stride;
      coalesced.back().right_stride = dimension.right_stride;
      coalesced.back().output_stride = dimension.output_stride;
    } else {
      coalesced.push_back(dimension);
    }
  }
  dimensions_ = std::move(coalesced);

  element_count_ = 1;
  for (std::int64_t dim : output_shape_) {
    element_count_ *= static_cast<std::size_t>(std::max<std::int64_t>(dim, 0));
  }
  right_element_count_ = 1;
  for (std::int64_t dim : right_shape) {
    right_element_count_ *= static_cast<std::size_t>(std::max<std::int64_t>(dim, 0));
  }
  if (element_count_ == 0) {
    inner_loop_elements_ = 0;
    outer_block_count_ = 0;
    return;
  }
  if (dimensions_.empty()) {
    dimensions_.push_back(Dimension{1, 0, 0, 1});
  }
  inner_loop_elements_ = dimensions_.back().extent;
  outer_block_count_ = 1;
  for (std::size_t i = 0; i + 1 < dimensions_.size(); ++i) {
    outer_block_count_ *= dimensions_[i].extent;
  }
  if (dimensions_.size() >= 2 && dimensions_.size() <= 4) {
    prepared_outer_rank_ = dimensions_.size() - 1;
  }
  left_output_alias_safe_ =
      std::vector<std::int64_t>(left_shape.begin(), left_shape.end()) == output_shape_ &&
      left_type == output_type;
  right_output_alias_safe_ =
      std::vector<std::int64_t>(right_shape.begin(), right_shape.end()) == output_shape_ &&
      right_type == output_type;
  for (const Dimension &dimension : dimensions_) {
    if (dimension.left_stride == 0) {
      left_output_alias_safe_ = false;
    }
    if (dimension.right_stride == 0) {
      right_output_alias_safe_ = false;
    }
  }
  ClassifyLoopFamily();
}

std::string BinaryBroadcastPlan::implementation_path() const {
  if (element_count_ == 0) {
    return "empty";
  }
  const Dimension &inner = dimensions_.back();
  const bool bulk =
      (inner.left_stride == 1 && inner.right_stride == 1 && adapter_.bulk_contiguous) ||
      (inner.left_stride == 0 && inner.right_stride == 1 && adapter_.bulk_left_scalar) ||
      (inner.left_stride == 1 && inner.right_stride == 0 && adapter_.bulk_right_scalar);
  if (!bulk) {
    return "scalar";
  }
  using Implementation = BinaryOperationDescriptor::Adapter::BulkImplementation;
  switch (adapter_.bulk_implementation) {
  case Implementation::kCompare64:
    return std::string("compare64.") + BinaryCompareInt64Implementation(inner_loop_elements_);
  case Implementation::kIntegerPow:
    return inner.right_stride == 0 ? "integer_pow.scalar_exponent" : "integer_pow.checked";
  case Implementation::kIntegerDivMod:
    if (UsesPreparedInt32Div()) {
      return "integer_divmod.typed.reused_divisors";
    }
    return inner.right_stride == 0 && inner_loop_elements_ >= 4 ? "integer_divmod.invariant_divisor"
                                                                : "integer_divmod.typed";
  case Implementation::kCompare16Greater:
    return inner.left_stride == 1 && inner.right_stride == 1 &&
                   inner_loop_elements_ >= kBinaryCompareInt16GreaterAvx512MinElements
               ? "compare16.greater.avx512bw"
               : "bulk";
  default:
    return "bulk";
  }
}

bool BinaryBroadcastPlan::UsesPreparedInt32Div() const noexcept {
  // Amortize preparation and cap scratch at 1024 divisor records. Nested
  // execution stays on the allocation-free compute fallback.
  if (descriptor_.op() != BinaryOperator::kDiv || adapter_.signature.left != DataType::INT32 ||
      dimensions_.size() != 2 || outer_block_count_ < 8 || inner_loop_elements_ < 16 ||
      inner_loop_elements_ > 1024 || ExecutionInParallelRegion()) {
    return false;
  }
  const auto &outer = dimensions_.front();
  const auto &inner = dimensions_.back();
  return outer.right_stride == 0 && inner.right_stride == 1 && inner.left_stride == 0 &&
         outer.left_stride == 1;
}

void BinaryBroadcastPlan::ClassifyLoopFamily() {
  if (element_count_ == 0) {
    loop_family_ = LoopFamily::kContiguous;
    return;
  }
  if (dimensions_.size() == 1) {
    if (dimensions_[0].left_stride == 0 && dimensions_[0].right_stride == 1) {
      loop_family_ = LoopFamily::kLeftScalar;
      return;
    }
    if (dimensions_[0].right_stride == 0 && dimensions_[0].left_stride == 1) {
      loop_family_ = LoopFamily::kRightScalar;
      return;
    }
    loop_family_ = LoopFamily::kContiguous;
    return;
  }
  const Dimension &inner = dimensions_.back();
  bool has_outer_broadcast = false;
  int left_outer_nonzero = 0;
  int right_outer_nonzero = 0;
  for (std::size_t i = 0; i + 1 < dimensions_.size(); ++i) {
    has_outer_broadcast =
        has_outer_broadcast || dimensions_[i].left_stride == 0 || dimensions_[i].right_stride == 0;
    left_outer_nonzero += dimensions_[i].left_stride != 0 ? 1 : 0;
    right_outer_nonzero += dimensions_[i].right_stride != 0 ? 1 : 0;
  }
  if (inner.extent > 1 &&
      ((inner.left_stride == 1 && inner.right_stride == 0 && right_outer_nonzero == 1) ||
       (inner.left_stride == 0 && inner.right_stride == 1 && left_outer_nonzero == 1))) {
    loop_family_ = LoopFamily::kRepeatedContiguousBlock;
  } else if (inner.extent > 1 && inner.left_stride == 1 && inner.right_stride == 1 &&
             has_outer_broadcast) {
    loop_family_ = LoopFamily::kOuterBroadcast;
  } else if (inner.extent > 1 && ((inner.left_stride == 1 && has_outer_broadcast) ||
                                  (inner.right_stride == 1 && has_outer_broadcast))) {
    loop_family_ = LoopFamily::kInnerVectorBroadcast;
  } else {
    loop_family_ = LoopFamily::kGeneralStrided;
  }
}

void BinaryBroadcastPlan::ValidateInputs(const std::byte *left, const std::byte *right) const {
  if (adapter_.validate_right_bulk != nullptr &&
      !adapter_.validate_right_bulk(right, right_element_count_)) {
    return;
  }
  if (adapter_.validate == nullptr) {
    return;
  }
  const std::size_t outer_dims = dimensions_.size() - 1;
  std::array<std::size_t, 3> fixed_indices{};
  std::vector<std::size_t> large_indices(outer_dims > fixed_indices.size() ? outer_dims : 0, 0);
  const auto indices =
      large_indices.empty() ? std::span(fixed_indices).first(outer_dims) : std::span(large_indices);
  std::ptrdiff_t left_offset = 0;
  std::ptrdiff_t right_offset = 0;
  std::ptrdiff_t output_offset = 0;
  ComputeOuterOffsets(0, indices, left_offset, right_offset, output_offset);
  const Dimension &inner = dimensions_.back();
  for (std::size_t block = 0; block < outer_block_count_; ++block) {
    for (std::size_t i = 0; i < inner_loop_elements_; ++i) {
      adapter_.validate(left + (left_offset + static_cast<std::ptrdiff_t>(i) * inner.left_stride) *
                                   adapter_.left_size,
                        right +
                            (right_offset + static_cast<std::ptrdiff_t>(i) * inner.right_stride) *
                                adapter_.right_size);
    }
    if (block + 1 != outer_block_count_) {
      AdvanceOuterIndices(indices, left_offset, right_offset, output_offset);
    }
  }
}

void BinaryBroadcastPlan::ExecuteInner(const std::byte *left, const std::byte *right,
                                       std::byte *output, std::ptrdiff_t left_offset,
                                       std::ptrdiff_t right_offset,
                                       std::ptrdiff_t output_offset) const {
  const std::ptrdiff_t left_stride = dimensions_.back().left_stride;
  const std::ptrdiff_t right_stride = dimensions_.back().right_stride;
  for (std::size_t i = 0; i < inner_loop_elements_; ++i) {
    adapter_.scalar(
        left + (left_offset + static_cast<std::ptrdiff_t>(i) * left_stride) * adapter_.left_size,
        right +
            (right_offset + static_cast<std::ptrdiff_t>(i) * right_stride) * adapter_.right_size,
        output + (output_offset + static_cast<std::ptrdiff_t>(i)) * adapter_.output_size);
  }
}

namespace {

// The general N-D fallback loop advances offsets by addition/subtraction only
// (see ``ClassifyLoopFamily``/generic traversal below); no offset division or
// modulo ever appears inside a per-element hot loop. Division/modulo is only
// used once per parallel block, to seed a block's starting offsets, which is
// outside the hot loop by construction.
std::size_t ByteThresholdToUnits(std::size_t threshold_bytes, std::size_t bytes_per_unit) {
  return bytes_per_unit == 0 ? 0 : (threshold_bytes + bytes_per_unit - 1) / bytes_per_unit;
}

// Cache-sized tiles keep heterogeneous workers balanced without fragmenting SIMD loops.
constexpr std::size_t kBinaryDynamicTileBytes = 64 * 1024;

bool UsesDynamicFloatArithmetic(BinaryOperator op, DataType output_type) {
  if (output_type != DataType::FLOAT) {
    return false;
  }
  switch (op) {
  case BinaryOperator::kAdd:
  case BinaryOperator::kSub:
  case BinaryOperator::kMul:
  case BinaryOperator::kDiv:
  case BinaryOperator::kPow:
  case BinaryOperator::kPRelu:
    return true;
  default:
    return false;
  }
}

} // namespace

void BinaryBroadcastPlan::ExecuteFlat(const std::byte *left, const std::byte *right,
                                      std::byte *output,
                                      const BinaryExecutionTuning &tuning) const {
  const std::size_t count = dimensions_[0].extent;
  const std::ptrdiff_t left_stride = dimensions_[0].left_stride;
  const std::ptrdiff_t right_stride = dimensions_[0].right_stride;
  BinaryOperationDescriptor::Adapter::BulkContiguousFn bulk = nullptr;
  if (loop_family_ == LoopFamily::kContiguous) {
    bulk = adapter_.bulk_contiguous;
  } else if (loop_family_ == LoopFamily::kLeftScalar) {
    bulk = adapter_.bulk_left_scalar;
  } else if (loop_family_ == LoopFamily::kRightScalar) {
    bulk = adapter_.bulk_right_scalar;
  }
  // Parallel calls retain the dynamically balanced cached-store path.
  if (loop_family_ == LoopFamily::kContiguous &&
      (descriptor_.op() == BinaryOperator::kAdd || descriptor_.op() == BinaryOperator::kDiv) &&
      adapter_.signature.left == DataType::FLOAT && adapter_.signature.right == DataType::FLOAT &&
      adapter_.signature.output == DataType::FLOAT && output != left && output != right &&
      ExecutionThreadCount() == 1) {
    const auto streaming = descriptor_.op() == BinaryOperator::kAdd
                               ? BinaryAddFloat32StreamingFunction(count)
                               : BinaryDivFloat32StreamingFunction(count);
    if (streaming != nullptr) {
      bulk = streaming;
    }
  }

  const std::size_t bytes_per_unit = (left_stride != 0 ? adapter_.left_size : 0) +
                                     (right_stride != 0 ? adapter_.right_size : 0) +
                                     adapter_.output_size;
  const bool use_adapter_schedule = tuning == kDefaultBinaryExecutionTuning;
  const std::size_t threshold_bytes = use_adapter_schedule && bulk != nullptr &&
                                              adapter_.preferred_bulk_parallel_threshold_bytes != 0
                                          ? adapter_.preferred_bulk_parallel_threshold_bytes
                                      : bulk != nullptr ? tuning.bulk_parallel_threshold_bytes
                                                        : tuning.scalar_parallel_threshold_bytes;
  const std::size_t min_units = ByteThresholdToUnits(threshold_bytes, bytes_per_unit);
  const std::size_t element_size = std::max<std::size_t>(adapter_.output_size, 1);
  const std::int64_t block_multiple =
      std::max<std::int64_t>(static_cast<std::int64_t>(kExecutionSimdWidthBytes / element_size), 1);

  // Keep each submitted range large enough to amortize executor dispatch.
  // ``ExecuteRanges`` stays serial until it can form at least two such ranges.
  const std::size_t min_units_bound = std::max<std::size_t>(min_units, 1);
  const std::size_t target_block_bytes =
      use_adapter_schedule && adapter_.preferred_target_block_bytes != 0
          ? adapter_.preferred_target_block_bytes
          : tuning.target_block_bytes;
  const std::int64_t min_block_size = static_cast<std::int64_t>(
      std::max<std::size_t>(ByteThresholdToUnits(target_block_bytes, bytes_per_unit), 1));
  const std::int64_t max_participants =
      use_adapter_schedule && adapter_.maximum_participants != 0
          ? std::min(tuning.max_participants, adapter_.maximum_participants)
          : tuning.max_participants;
  const ExecutionSchedule schedule{static_cast<std::int64_t>(min_units_bound), min_block_size,
                                   max_participants};
  if (use_adapter_schedule && loop_family_ == LoopFamily::kContiguous &&
      adapter_.bulk_implementation ==
          BinaryOperationDescriptor::Adapter::BulkImplementation::kCompare16Greater) {
    const std::int64_t blocks = ExecutionBlockCount(static_cast<std::int64_t>(count), schedule);
    if (blocks > 1) {
      // Distribute aligned units evenly so rounding cannot leave a short final range.
      const std::size_t units = count / static_cast<std::size_t>(block_multiple);
      const auto offset = [&](std::int64_t index) {
        const auto i = static_cast<std::size_t>(index);
        const auto n = static_cast<std::size_t>(blocks);
        return (i * (units / n) + std::min(i, units % n)) *
               static_cast<std::size_t>(block_multiple);
      };
      ExecuteRanges(blocks, ExecutionSchedule{1, 1, blocks},
                    [&](std::int64_t begin, std::int64_t end) {
                      const std::size_t first = offset(begin);
                      const std::size_t last = end == blocks ? count : offset(end);
                      bulk(left + first * adapter_.left_size, right + first * adapter_.right_size,
                           output + first * adapter_.output_size, last - first);
                    });
      return;
    }
  }
  const bool dynamic = UsesDynamicFloatArithmetic(descriptor_.op(), adapter_.signature.output) &&
                       bulk != nullptr && count >= min_units_bound && max_participants != 1 &&
                       ExecutionThreadCount() > 1 && !ExecutionInParallelRegion();
  const std::size_t dynamic_tile_units =
      ByteThresholdToUnits(kBinaryDynamicTileBytes, bytes_per_unit);
  const std::size_t dynamic_tile =
      ((dynamic_tile_units + static_cast<std::size_t>(block_multiple) - 1) /
       static_cast<std::size_t>(block_multiple)) *
      static_cast<std::size_t>(block_multiple);
  std::atomic<std::size_t> next{0};
  ExecuteRanges(
      static_cast<std::int64_t>(count), schedule, block_multiple,
      [&](std::int64_t begin, std::int64_t end) {
        const auto execute = [&](std::size_t first, std::size_t last) {
          const std::size_t sub_count = last - first;
          const std::byte *sub_left = left + (left_stride != 0 ? first : 0) * adapter_.left_size;
          const std::byte *sub_right =
              right + (right_stride != 0 ? first : 0) * adapter_.right_size;
          std::byte *sub_output = output + first * adapter_.output_size;
          if (bulk != nullptr) {
            bulk(sub_left, sub_right, sub_output, sub_count);
            return;
          }
          for (std::size_t i = 0; i < sub_count; ++i) {
            adapter_.scalar(sub_left + (left_stride != 0 ? i : 0) * adapter_.left_size,
                            sub_right + (right_stride != 0 ? i : 0) * adapter_.right_size,
                            sub_output + i * adapter_.output_size);
          }
        };
        if (!dynamic) {
          execute(static_cast<std::size_t>(begin), static_cast<std::size_t>(end));
          return;
        }
        for (std::size_t first = next.fetch_add(dynamic_tile, std::memory_order_relaxed);
             first < count; first = next.fetch_add(dynamic_tile, std::memory_order_relaxed)) {
          execute(first, std::min(first + dynamic_tile, count));
        }
      });
}

void BinaryBroadcastPlan::ComputeOuterOffsets(std::size_t outer_index,
                                              std::span<std::size_t> indices,
                                              std::ptrdiff_t &left_offset,
                                              std::ptrdiff_t &right_offset,
                                              std::ptrdiff_t &output_offset) const {
  left_offset = 0;
  right_offset = 0;
  output_offset = 0;
  std::size_t remaining = outer_index;
  for (std::size_t d = indices.size(); d-- > 0;) {
    const Dimension &dimension = dimensions_[d];
    const std::size_t idx = remaining % dimension.extent;
    remaining /= dimension.extent;
    indices[d] = idx;
    left_offset += static_cast<std::ptrdiff_t>(idx) * dimension.left_stride;
    right_offset += static_cast<std::ptrdiff_t>(idx) * dimension.right_stride;
    output_offset += static_cast<std::ptrdiff_t>(idx) * dimension.output_stride;
  }
}

void BinaryBroadcastPlan::AdvanceOuterIndices(std::span<std::size_t> indices,
                                              std::ptrdiff_t &left_offset,
                                              std::ptrdiff_t &right_offset,
                                              std::ptrdiff_t &output_offset) const {
  for (std::size_t d = indices.size(); d-- > 0;) {
    const Dimension &dimension = dimensions_[d];
    ++indices[d];
    left_offset += dimension.left_stride;
    right_offset += dimension.right_stride;
    output_offset += dimension.output_stride;
    if (indices[d] < dimension.extent) {
      return;
    }
    left_offset -= static_cast<std::ptrdiff_t>(indices[d]) * dimension.left_stride;
    right_offset -= static_cast<std::ptrdiff_t>(indices[d]) * dimension.right_stride;
    output_offset -= static_cast<std::ptrdiff_t>(indices[d]) * dimension.output_stride;
    indices[d] = 0;
  }
}

void BinaryBroadcastPlan::ExecuteOuterRange(const std::byte *left, const std::byte *right,
                                            std::byte *output, std::size_t outer_begin,
                                            std::size_t outer_end) const {
  if (outer_begin >= outer_end) {
    return;
  }
  switch (prepared_outer_rank_) {
  case 1:
    ExecuteOuterRangeFixed<1>(left, right, output, outer_begin, outer_end);
    return;
  case 2:
    ExecuteOuterRangeFixed<2>(left, right, output, outer_begin, outer_end);
    return;
  case 3:
    ExecuteOuterRangeFixed<3>(left, right, output, outer_begin, outer_end);
    return;
  default:
    break;
  }
  const std::size_t outer_dims = dimensions_.size() - 1;
  std::vector<std::size_t> indices(outer_dims, 0);
  std::ptrdiff_t left_offset = 0;
  std::ptrdiff_t right_offset = 0;
  std::ptrdiff_t output_offset = 0;
  ComputeOuterOffsets(outer_begin, indices, left_offset, right_offset, output_offset);
  const Dimension &inner = dimensions_.back();
  for (std::size_t block = outer_begin; block < outer_end; ++block) {
    ExecuteInnerBlock(left, right, output, left_offset, right_offset, output_offset);
    if (block + 1 == outer_end) {
      break;
    }
    AdvanceOuterIndices(indices, left_offset, right_offset, output_offset);
  }
}

void BinaryBroadcastPlan::ExecuteInnerBlock(const std::byte *left, const std::byte *right,
                                            std::byte *output, std::ptrdiff_t left_offset,
                                            std::ptrdiff_t right_offset,
                                            std::ptrdiff_t output_offset) const {
  const Dimension &inner = dimensions_.back();
  if (inner.left_stride == 0 && inner.right_stride == 1 && adapter_.bulk_left_scalar != nullptr) {
    adapter_.bulk_left_scalar(left + left_offset * adapter_.left_size,
                              right + right_offset * adapter_.right_size,
                              output + output_offset * adapter_.output_size, inner_loop_elements_);
  } else if (inner.right_stride == 0 && inner.left_stride == 1 &&
             adapter_.bulk_right_scalar != nullptr) {
    adapter_.bulk_right_scalar(left + left_offset * adapter_.left_size,
                               right + right_offset * adapter_.right_size,
                               output + output_offset * adapter_.output_size, inner_loop_elements_);
  } else if (inner.left_stride == 1 && inner.right_stride == 1 &&
             adapter_.bulk_contiguous != nullptr) {
    adapter_.bulk_contiguous(left + left_offset * adapter_.left_size,
                             right + right_offset * adapter_.right_size,
                             output + output_offset * adapter_.output_size, inner_loop_elements_);
  } else {
    ExecuteInner(left, right, output, left_offset, right_offset, output_offset);
  }
}

template <std::size_t OuterRank>
void BinaryBroadcastPlan::ExecuteOuterRangeFixed(const std::byte *left, const std::byte *right,
                                                 std::byte *output, std::size_t outer_begin,
                                                 std::size_t outer_end) const {
  std::array<std::size_t, OuterRank> indices{};
  std::ptrdiff_t left_offset = 0;
  std::ptrdiff_t right_offset = 0;
  std::ptrdiff_t output_offset = 0;
  std::size_t remaining = outer_begin;
  for (std::size_t d = OuterRank; d-- > 0;) {
    const Dimension &dimension = dimensions_[d];
    const std::size_t index = remaining % dimension.extent;
    remaining /= dimension.extent;
    indices[d] = index;
    left_offset += static_cast<std::ptrdiff_t>(index) * dimension.left_stride;
    right_offset += static_cast<std::ptrdiff_t>(index) * dimension.right_stride;
    output_offset += static_cast<std::ptrdiff_t>(index) * dimension.output_stride;
  }

  for (std::size_t block = outer_begin; block < outer_end; ++block) {
    ExecuteInnerBlock(left, right, output, left_offset, right_offset, output_offset);
    if (block + 1 == outer_end) {
      break;
    }
    for (std::size_t d = OuterRank; d-- > 0;) {
      const Dimension &dimension = dimensions_[d];
      ++indices[d];
      left_offset += dimension.left_stride;
      right_offset += dimension.right_stride;
      output_offset += dimension.output_stride;
      if (indices[d] < dimension.extent) {
        break;
      }
      left_offset -= static_cast<std::ptrdiff_t>(indices[d]) * dimension.left_stride;
      right_offset -= static_cast<std::ptrdiff_t>(indices[d]) * dimension.right_stride;
      output_offset -= static_cast<std::ptrdiff_t>(indices[d]) * dimension.output_stride;
      indices[d] = 0;
    }
  }
}

void BinaryBroadcastPlan::ExecuteMultiDimensional(const std::byte *left, const std::byte *right,
                                                  std::byte *output,
                                                  const BinaryExecutionTuning &tuning) const {
  const Dimension &inner = dimensions_.back();
  const bool has_bulk_inner =
      (inner.left_stride == 0 && inner.right_stride == 1 && adapter_.bulk_left_scalar != nullptr) ||
      (inner.right_stride == 0 && inner.left_stride == 1 &&
       adapter_.bulk_right_scalar != nullptr) ||
      (inner.left_stride == 1 && inner.right_stride == 1 && adapter_.bulk_contiguous != nullptr);

  const std::size_t bytes_per_block =
      inner_loop_elements_ *
      ((inner.left_stride != 0 ? adapter_.left_size : 0) +
       (inner.right_stride != 0 ? adapter_.right_size : 0) + adapter_.output_size);
  const std::size_t threshold_bytes = has_bulk_inner ? tuning.block_parallel_threshold_bytes
                                                     : tuning.scalar_parallel_threshold_bytes;
  const std::size_t min_units = ByteThresholdToUnits(threshold_bytes, bytes_per_block);
  const std::size_t min_block_units =
      ByteThresholdToUnits(tuning.target_block_bytes, bytes_per_block);
  const ExecutionSchedule schedule{
      static_cast<std::int64_t>(std::max<std::size_t>(min_units, 1)),
      static_cast<std::int64_t>(std::max<std::size_t>(min_block_units, 1)),
      tuning.max_participants};
  if (UsesPreparedInt32Div()) {
    // Execute() has validated the inputs. Workers only borrow this invocation's table.
    ExecutionBuffer storage(inner_loop_elements_ * sizeof(PreparedInt32Divisor));
    auto *divisors = static_cast<PreparedInt32Divisor *>(storage.data());
    const auto *rhs = reinterpret_cast<const std::int32_t *>(right);
    for (std::size_t col = 0; col < inner_loop_elements_; ++col) {
      std::construct_at(divisors + col, rhs[col]);
    }
    const auto *lhs = reinterpret_cast<const std::int32_t *>(left);
    auto *out = reinterpret_cast<std::int32_t *>(output);
    ExecuteRanges(static_cast<std::int64_t>(outer_block_count_), schedule,
                  [=, width = inner_loop_elements_](std::int64_t begin, std::int64_t end) noexcept {
                    ExecutePreparedInt32DivRows(lhs, divisors, out, width,
                                                static_cast<std::size_t>(begin),
                                                static_cast<std::size_t>(end));
                  });
    return;
  }
  const bool dynamic = UsesDynamicFloatArithmetic(descriptor_.op(), adapter_.signature.output) &&
                       outer_block_count_ >= std::max<std::size_t>(min_units, 1) &&
                       tuning.max_participants != 1 && ExecutionThreadCount() > 1 &&
                       !ExecutionInParallelRegion();
  const std::size_t dynamic_tile =
      std::max<std::size_t>(ByteThresholdToUnits(kBinaryDynamicTileBytes, bytes_per_block), 1);
  std::atomic<std::size_t> next{0};
  ExecuteRanges(static_cast<std::int64_t>(outer_block_count_), schedule,
                [&](std::int64_t begin, std::int64_t end) {
                  if (!dynamic) {
                    ExecuteOuterRange(left, right, output, static_cast<std::size_t>(begin),
                                      static_cast<std::size_t>(end));
                    return;
                  }
                  for (std::size_t first = next.fetch_add(dynamic_tile, std::memory_order_relaxed);
                       first < outer_block_count_;
                       first = next.fetch_add(dynamic_tile, std::memory_order_relaxed)) {
                    ExecuteOuterRange(left, right, output, first,
                                      std::min(first + dynamic_tile, outer_block_count_));
                  }
                });
}

void BinaryBroadcastPlan::Execute(const void *left, const void *right, void *output) const {
  Execute(left, right, output, kDefaultBinaryExecutionTuning);
}

void BinaryBroadcastPlan::Execute(const void *left, const void *right, void *output,
                                  const BinaryExecutionTuning &tuning) const {
  if (element_count_ == 0) {
    return;
  }
  const auto *left_bytes = reinterpret_cast<const std::byte *>(left);
  const auto *right_bytes = reinterpret_cast<const std::byte *>(right);
  auto *output_bytes = reinterpret_cast<std::byte *>(output);
  ValidateInputs(left_bytes, right_bytes);

  // Binary PR02/PR03: contiguous and left/right-scalar loops collapse to a
  // single dimension (see ClassifyLoopFamily). Every remaining family
  // (repeated block, inner-vector broadcast, outer broadcast, general
  // strided) vectorizes its inner extent whenever the plan's strides allow a
  // bulk SIMD routine, and submits independent per-invocation work to the
  // existing session executor instead of looping element-by-element serially.
  if (dimensions_.size() == 1) {
    ExecuteFlat(left_bytes, right_bytes, output_bytes, tuning);
    return;
  }
  ExecuteMultiDimensional(left_bytes, right_bytes, output_bytes, tuning);
}

bool BinaryBroadcastPlanCache::Key::Matches(
    std::uint64_t other_identity, DataType other_left_type, DataType other_right_type,
    DataType other_output_type, std::span<const std::int64_t> other_left_shape,
    std::span<const std::int64_t> other_right_shape) const noexcept {
  return descriptor_identity == other_identity && left_type == other_left_type &&
         right_type == other_right_type && output_type == other_output_type &&
         std::equal(left_shape.begin(), left_shape.end(), other_left_shape.begin(),
                    other_left_shape.end()) &&
         std::equal(right_shape.begin(), right_shape.end(), other_right_shape.begin(),
                    other_right_shape.end());
}

BinaryBroadcastPlanCache::PlanPtr
BinaryBroadcastPlanCache::GetOrCreate(const BinaryOperationDescriptor &descriptor,
                                      DataType left_type, DataType right_type, DataType output_type,
                                      std::span<const std::int64_t> left_shape,
                                      std::span<const std::int64_t> right_shape) {
  const std::uint64_t identity = descriptor.cache_identity();
  auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry &entry) {
    return entry.key.Matches(identity, left_type, right_type, output_type, left_shape, right_shape);
  });
  if (it != entries_.end()) {
    if (it != entries_.begin()) {
      entries_.splice(entries_.begin(), entries_, it);
    }
    return entries_.front().plan;
  }
  PlanPtr plan = std::make_shared<BinaryBroadcastPlan>(descriptor, left_type, right_type,
                                                       output_type, left_shape, right_shape);
  entries_.push_front(Entry{Key{identity, left_type, right_type, output_type,
                                std::vector<std::int64_t>(left_shape.begin(), left_shape.end()),
                                std::vector<std::int64_t>(right_shape.begin(), right_shape.end())},
                            plan});
  if (entries_.size() > kCapacity) {
    entries_.pop_back();
  }
  return plan;
}

const char *ToString(BinaryBroadcastPlan::LoopFamily family) noexcept {
  switch (family) {
  case BinaryBroadcastPlan::LoopFamily::kContiguous:
    return "contiguous";
  case BinaryBroadcastPlan::LoopFamily::kLeftScalar:
    return "left_scalar";
  case BinaryBroadcastPlan::LoopFamily::kRightScalar:
    return "right_scalar";
  case BinaryBroadcastPlan::LoopFamily::kRepeatedContiguousBlock:
    return "repeated_block";
  case BinaryBroadcastPlan::LoopFamily::kInnerVectorBroadcast:
    return "inner_vector_broadcast";
  case BinaryBroadcastPlan::LoopFamily::kOuterBroadcast:
    return "outer_broadcast";
  case BinaryBroadcastPlan::LoopFamily::kGeneralStrided:
    return "general_strided";
  }
  return "unknown";
}

} // namespace ml_cpu_compute
