// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cpu_compute/math/binary/binary_descriptor.h"
#include "ml_cpu_compute/math/binary/binary_execution_schedule.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <span>
#include <vector>

namespace ml_cpu_compute {

class BinaryBroadcastPlan {
public:
  enum class LoopFamily : std::uint8_t {
    kContiguous,
    kLeftScalar,
    kRightScalar,
    kRepeatedContiguousBlock,
    kInnerVectorBroadcast,
    kOuterBroadcast,
    kGeneralStrided,
  };

  struct Dimension {
    std::size_t extent = 1;
    std::ptrdiff_t left_stride = 0;
    std::ptrdiff_t right_stride = 0;
    std::ptrdiff_t output_stride = 0;
  };

  BinaryBroadcastPlan(const BinaryOperationDescriptor &descriptor, DataType left_type,
                      DataType right_type, DataType output_type,
                      std::span<const std::int64_t> left_shape,
                      std::span<const std::int64_t> right_shape);

  const BinaryOperationDescriptor &descriptor() const noexcept { return descriptor_; }
  const BinaryOperationDescriptor::Adapter &adapter() const noexcept { return adapter_; }
  std::span<const std::int64_t> output_shape() const noexcept { return output_shape_; }
  std::span<const Dimension> dimensions() const noexcept { return dimensions_; }
  LoopFamily loop_family() const noexcept { return loop_family_; }
  std::size_t inner_loop_elements() const noexcept { return inner_loop_elements_; }
  std::size_t outer_block_count() const noexcept { return outer_block_count_; }
  std::size_t prepared_outer_rank() const noexcept { return prepared_outer_rank_; }
  bool left_output_alias_safe() const noexcept { return left_output_alias_safe_; }
  bool right_output_alias_safe() const noexcept { return right_output_alias_safe_; }
  std::string implementation_path() const;

  void Execute(const void *left, const void *right, void *output) const;
  void Execute(const void *left, const void *right, void *output,
               const BinaryExecutionTuning &tuning) const;

private:
  void ClassifyLoopFamily();
  bool UsesPreparedInt32Div() const noexcept;
  void ValidateInputs(const std::byte *left, const std::byte *right) const;
  void ExecuteInner(const std::byte *left, const std::byte *right, std::byte *output,
                    std::ptrdiff_t left_offset, std::ptrdiff_t right_offset,
                    std::ptrdiff_t output_offset) const;
  // Binary PR03: single-dimension (kContiguous/kLeftScalar/kRightScalar) and
  // multi-dimensional (repeated block/inner-vector/outer/general-strided)
  // dispatch, each submitting independent, per-invocation work to the
  // session executor via ``ExecuteRanges`` instead of a private scheduler.
  void ExecuteFlat(const std::byte *left, const std::byte *right, std::byte *output,
                   const BinaryExecutionTuning &tuning) const;
  void ExecuteMultiDimensional(const std::byte *left, const std::byte *right, std::byte *output,
                               const BinaryExecutionTuning &tuning) const;
  void ExecuteOuterRange(const std::byte *left, const std::byte *right, std::byte *output,
                         std::size_t outer_begin, std::size_t outer_end) const;
  void ExecuteInnerBlock(const std::byte *left, const std::byte *right, std::byte *output,
                         std::ptrdiff_t left_offset, std::ptrdiff_t right_offset,
                         std::ptrdiff_t output_offset) const;
  template <std::size_t OuterRank>
  void ExecuteOuterRangeFixed(const std::byte *left, const std::byte *right, std::byte *output,
                              std::size_t outer_begin, std::size_t outer_end) const;
  void ComputeOuterOffsets(std::size_t outer_index, std::span<std::size_t> indices,
                           std::ptrdiff_t &left_offset, std::ptrdiff_t &right_offset,
                           std::ptrdiff_t &output_offset) const;
  void AdvanceOuterIndices(std::span<std::size_t> indices, std::ptrdiff_t &left_offset,
                           std::ptrdiff_t &right_offset, std::ptrdiff_t &output_offset) const;

  const BinaryOperationDescriptor &descriptor_;
  const BinaryOperationDescriptor::Adapter &adapter_;
  std::vector<std::int64_t> output_shape_;
  std::vector<Dimension> dimensions_;
  std::size_t element_count_ = 0;
  std::size_t right_element_count_ = 0;
  std::size_t inner_loop_elements_ = 0;
  std::size_t outer_block_count_ = 0;
  std::size_t prepared_outer_rank_ = 0;
  LoopFamily loop_family_ = LoopFamily::kContiguous;
  bool left_output_alias_safe_ = false;
  bool right_output_alias_safe_ = false;
};

class BinaryBroadcastPlanCache {
public:
  using PlanPtr = std::shared_ptr<const BinaryBroadcastPlan>;

  PlanPtr GetOrCreate(const BinaryOperationDescriptor &descriptor, DataType left_type,
                      DataType right_type, DataType output_type,
                      std::span<const std::int64_t> left_shape,
                      std::span<const std::int64_t> right_shape);

  std::size_t size() const noexcept { return entries_.size(); }

private:
  struct Key {
    std::uint64_t descriptor_identity = 0;
    DataType left_type = DataType::UNDEFINED;
    DataType right_type = DataType::UNDEFINED;
    DataType output_type = DataType::UNDEFINED;
    std::vector<std::int64_t> left_shape;
    std::vector<std::int64_t> right_shape;

    bool Matches(std::uint64_t other_identity, DataType other_left_type, DataType other_right_type,
                 DataType other_output_type, std::span<const std::int64_t> other_left_shape,
                 std::span<const std::int64_t> other_right_shape) const noexcept;
  };

  struct Entry {
    Key key;
    PlanPtr plan;
  };

  static constexpr std::size_t kCapacity = 8;
  std::list<Entry> entries_;
};

const char *ToString(BinaryBroadcastPlan::LoopFamily family) noexcept;

} // namespace ml_cpu_compute
