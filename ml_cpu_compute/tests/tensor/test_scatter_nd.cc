// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/tensor/scatter_nd.h"

#include "ml_cpu_compute/execution.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using ml_cpu_compute::DataType;
using ml_cpu_compute::ScatterND;
using R = ml_cpu_compute::ScatterNDReduction;

TEST(ScatterND, ValidatesBeforeWriting) {
  const std::array<int64_t, 2> shape{3, 2};
  const std::array<float, 6> data{1, 2, 3, 4, 5, 6};
  const std::array<float, 4> updates{10, 11, 12, 13};
  std::array<float, 6> output{};
  for (auto reduction : {R::None, R::Add, R::Mul, R::Min, R::Max}) {
    for (int64_t bad : {int64_t{-4}, int64_t{3}, std::numeric_limits<int64_t>::min()}) {
      const std::array<int64_t, 2> indices{0, bad};
      output.fill(99);
      EXPECT_THROW(ScatterND(data.data(), indices.data(), updates.data(), output.data(),
                             DataType::FLOAT, shape, 1, 2, reduction),
                   std::invalid_argument);
      for (float value : output) {
        EXPECT_EQ(value, 99);
      }
    }
  }
  const int32_t index = 0;
  EXPECT_THROW(ScatterND(data.data(), &index, updates.data(), output.data(), DataType::FLOAT,
                         std::array<int64_t, 2>{-1, 2}, 1, 1),
               std::invalid_argument);
  EXPECT_THROW(ScatterND(data.data(), &index, updates.data(), output.data(), DataType::FLOAT,
                         std::array<int64_t, 2>{INT64_MAX, 2}, 1, 1),
               std::invalid_argument);
  EXPECT_THROW(ScatterND(data.data(), &index, updates.data(), output.data(), DataType::BOOL, shape,
                         1, 1, R::Add),
               std::invalid_argument);
  EXPECT_THROW(
      ScatterND(data.data(), &index, updates.data(), output.data(), DataType::FLOAT, shape, 0, 1),
      std::invalid_argument);
  EXPECT_THROW(
      ScatterND(data.data(), &index, updates.data(), output.data(), DataType::FLOAT, shape, 1, -1),
      std::invalid_argument);
  EXPECT_THROW(
      ScatterND(nullptr, &index, updates.data(), output.data(), DataType::FLOAT, shape, 1, 1),
      std::invalid_argument);
  EXPECT_THROW(ScatterND(data.data(), &index, updates.data(), output.data(), DataType::FLOAT, shape,
                         1, 1, static_cast<R>(-1)),
               std::invalid_argument);
}

template <typename T> void CheckWrap(DataType type) {
  const std::array<int64_t, 1> shape{1};
  const int64_t index = 0;
  const T maximum = std::numeric_limits<T>::max(), one = 1, two = 2;
  T output = 0;
  ScatterND(&maximum, &index, &one, &output, type, shape, 1, 1, R::Add);
  EXPECT_EQ(output, std::is_signed_v<T> ? std::numeric_limits<T>::min() : T{0});
  ScatterND(&maximum, &index, &two, &output, type, shape, 1, 1, R::Mul);
  if constexpr (std::is_signed_v<T>) {
    EXPECT_EQ(output, T{-2});
  } else {
    EXPECT_EQ(output, static_cast<T>(maximum - 1));
  }
}

TEST(ScatterND, IntegerWraparoundIsDefined) {
  CheckWrap<int8_t>(DataType::INT8);
  CheckWrap<uint8_t>(DataType::UINT8);
  CheckWrap<int16_t>(DataType::INT16);
  CheckWrap<uint16_t>(DataType::UINT16);
  CheckWrap<int32_t>(DataType::INT32);
  CheckWrap<uint32_t>(DataType::UINT32);
  CheckWrap<int64_t>(DataType::INT64);
  CheckWrap<uint64_t>(DataType::UINT64);
}

template <typename T> void CheckIntegerExtrema(DataType type) {
  const std::array<int64_t, 1> shape{2};
  const std::array<int64_t, 4> indices{0, 1, 0, 1};
  const std::array<T, 2> data{3, 5};
  const std::array<T, 4> updates{1, std::numeric_limits<T>::max(), 4,
                                 std::numeric_limits<T>::lowest()};
  std::array<T, 2> output{};
  ScatterND(data.data(), indices.data(), updates.data(), output.data(), type, shape, 1, 4, R::Min);
  EXPECT_EQ(output[0], T{1});
  EXPECT_EQ(output[1], std::numeric_limits<T>::lowest());
  ScatterND(data.data(), indices.data(), updates.data(), output.data(), type, shape, 1, 4, R::Max);
  EXPECT_EQ(output[0], T{4});
  EXPECT_EQ(output[1], std::numeric_limits<T>::max());
}

TEST(ScatterND, IntegerMinMaxRespectSignednessAndWidth) {
  CheckIntegerExtrema<int8_t>(DataType::INT8);
  CheckIntegerExtrema<uint8_t>(DataType::UINT8);
  CheckIntegerExtrema<int16_t>(DataType::INT16);
  CheckIntegerExtrema<uint16_t>(DataType::UINT16);
  CheckIntegerExtrema<int32_t>(DataType::INT32);
  CheckIntegerExtrema<uint32_t>(DataType::UINT32);
  CheckIntegerExtrema<int64_t>(DataType::INT64);
  CheckIntegerExtrema<uint64_t>(DataType::UINT64);
}

template <typename T> void CheckUnalignedReduction(DataType type, T one, T two) {
  const std::array<int64_t, 2> shape{3, 2};
  const std::array<int64_t, 4> indices{1, -2, 0, 1};
  const std::array<T, 6> data{one, two, one, two, one, two};
  const std::array<T, 8> updates{two, one, one, two, two, one, one, two};
  std::array<uint64_t, 16> data_storage{}, updates_storage{}, output_storage{};
  auto *data_bytes = reinterpret_cast<uint8_t *>(data_storage.data());
  auto *updates_bytes = reinterpret_cast<uint8_t *>(updates_storage.data());
  auto *output_bytes = reinterpret_cast<uint8_t *>(output_storage.data());
  std::memcpy(data_bytes + 1, data.data(), sizeof(data));
  for (const auto op : {R::Add, R::Mul, R::Min, R::Max}) {
    std::array<T, 6> expected{};
    ScatterND(data.data(), indices.data(), updates.data(), expected.data(), type, shape, 1, 4, op);
    for (const int update_offset : {0, 1}) {
      for (const int output_offset : {0, 1}) {
        std::memcpy(updates_bytes + update_offset, updates.data(), sizeof(updates));
        ScatterND(data_bytes + 1, indices.data(), updates_bytes + update_offset,
                  output_bytes + output_offset, type, shape, 1, 4, op);
        EXPECT_EQ(std::memcmp(output_bytes + output_offset, expected.data(), sizeof(expected)), 0);
      }
    }
  }
}

TEST(ScatterND, ReductionsSupportUnalignedBuffers) {
  CheckUnalignedReduction<float>(DataType::FLOAT, 1.0f, 2.0f);
  CheckUnalignedReduction<double>(DataType::DOUBLE, 1.0, 2.0);
  CheckUnalignedReduction<int32_t>(DataType::INT32, 1, 2);
  CheckUnalignedReduction<int64_t>(DataType::INT64, 1, 2);
  CheckUnalignedReduction<uint16_t>(DataType::FLOAT16, 0x3c00, 0x4000);
  CheckUnalignedReduction<uint16_t>(DataType::BFLOAT16, 0x3f80, 0x4000);
}

struct Allocator {
  int64_t allocations = 0;
  int64_t releases = 0;
  static ml_cpu_compute::ExecutionAllocation Allocate(void *context, std::size_t bytes,
                                                      std::size_t alignment) {
    ++static_cast<Allocator *>(context)->allocations;
    if (ml_cpu_compute::ExecutionInParallelRegion()) {
      throw std::logic_error("scratch allocated inside a worker callback");
    }
    return {::operator new(bytes, std::align_val_t{alignment}), nullptr};
  }
  static void Release(void *context, ml_cpu_compute::ExecutionAllocation allocation) noexcept {
    ++static_cast<Allocator *>(context)->releases;
    ::operator delete(allocation.data, std::align_val_t{64});
  }
};

struct Executor {
  int64_t dispatches = 0;
  int64_t blocks = 0;
  static void Run(void *context, int64_t count, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<Executor *>(context);
    ++self.dispatches;
    self.blocks = count;
    std::vector<std::thread> threads;
    for (int64_t i = count; i-- > 0;) {
      threads.emplace_back([=] { task(task_context, i); });
    }
    for (auto &thread : threads) {
      thread.join();
    }
  }
};

TEST(ScatterND, ParallelRegionsPreserveFloatingPointTupleOrder) {
  // Enough scalar tuples for the narrow-destination regions.
  constexpr int64_t rows = 174763;
  const std::array<int64_t, 1> shape{rows};
  std::vector<float> data(rows, 1e20f), updates(3 * rows), output(rows);
  std::vector<int64_t> indices(3 * rows);
  for (int64_t t = 0; t < 3 * rows; ++t) {
    indices[t] = t % rows - (t % 2 ? rows : 0);
    updates[t] = t < rows ? -1e20f : t < 2 * rows ? 1.0f : 3.0f;
  }
  Executor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &Executor::Run};
  const ml_cpu_compute::ExecutionExecutorScope scope(&view);
  ScatterND(data.data(), indices.data(), updates.data(), output.data(), DataType::FLOAT, shape, 1,
            3 * rows, R::Add);
  // Locate and count, copy and order, apply.
  EXPECT_EQ(executor.dispatches, 3);
  EXPECT_GT(executor.blocks, 1);
  for (float value : output) {
    ASSERT_EQ(value, 4.0f);
  }
}

template <typename T>
std::vector<T> RunScatter(const std::vector<T> &data, const std::vector<int64_t> &indices,
                          const std::vector<T> &updates, DataType type, R reduction,
                          const ml_cpu_compute::ExecutionExecutorView *view) {
  const ml_cpu_compute::ExecutionExecutorScope scope(view);
  std::vector<T> output(data.size());
  ScatterND(data.data(), indices.data(), updates.data(), output.data(), type,
            std::array<int64_t, 1>{static_cast<int64_t>(data.size())}, 1,
            static_cast<int64_t>(indices.size()), reduction);
  return output;
}

TEST(ScatterND, NarrowRegionsMatchSerialResult) {
  constexpr int64_t rows = 174763, tuples = 3 * rows;
  Executor executor;
  const ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &Executor::Run};
  // Consecutive duplicates fall in the same chunk of tuples.
  std::vector<int64_t> indices(tuples);
  for (int64_t t = 0; t < tuples; ++t) {
    indices[t] = t / 3 - (t % 2 ? rows : 0);
  }
  // Reassociating -1e20 + 1 + 3 would give 0 instead of 4.
  std::vector<float> data(rows, 1e20f), updates(tuples);
  for (int64_t t = 0; t < tuples; ++t) {
    updates[t] = t % 3 == 0 ? -1e20f : t % 3 == 1 ? 1.0f : 3.0f;
  }
  for (const auto reduction : {R::None, R::Add, R::Mul, R::Min, R::Max}) {
    executor.dispatches = 0;
    EXPECT_EQ(RunScatter(data, indices, updates, DataType::FLOAT, reduction, &view),
              RunScatter(data, indices, updates, DataType::FLOAT, reduction, nullptr));
    EXPECT_EQ(executor.dispatches, 3);
  }
  EXPECT_EQ(RunScatter(data, indices, updates, DataType::FLOAT, R::Add, &view),
            std::vector<float>(rows, 4.0f));
  std::vector<int32_t> ints(rows, std::numeric_limits<int32_t>::max()), int_updates(tuples);
  for (int64_t t = 0; t < tuples; ++t) {
    int_updates[t] = static_cast<int32_t>(t * 2654435761u);
  }
  // Misaligned output.
  {
    const auto expected = RunScatter(ints, indices, int_updates, DataType::INT32, R::Add, nullptr);
    std::vector<uint8_t> storage(rows * sizeof(int32_t) + 1);
    const ml_cpu_compute::ExecutionExecutorScope scope(&view);
    executor.dispatches = 0;
    ScatterND(ints.data(), indices.data(), int_updates.data(), storage.data() + 1, DataType::INT32,
              std::array<int64_t, 1>{rows}, 1, tuples, R::Add);
    EXPECT_EQ(executor.dispatches, 3);
    EXPECT_EQ(std::memcmp(storage.data() + 1, expected.data(), rows * sizeof(int32_t)), 0);
  }
  // Tuples concentrated in one region are applied serially after locating.
  {
    std::vector<int64_t> first_rows(tuples);
    for (int64_t t = 0; t < tuples; ++t) {
      first_rows[t] = t % 64;
    }
    executor.dispatches = 0;
    EXPECT_EQ(RunScatter(ints, first_rows, int_updates, DataType::INT32, R::Add, &view),
              RunScatter(ints, first_rows, int_updates, DataType::INT32, R::Add, nullptr));
    EXPECT_EQ(executor.dispatches, 1);
  }
  // An invalid index found by a worker is reported before the output is written.
  indices.back() = rows;
  std::vector<float> output(rows, 7.0f);
  {
    const ml_cpu_compute::ExecutionExecutorScope scope(&view);
    EXPECT_THROW(ScatterND(data.data(), indices.data(), updates.data(), output.data(),
                           DataType::FLOAT, std::array<int64_t, 1>{rows}, 1, tuples, R::Add),
                 std::invalid_argument);
  }
  EXPECT_EQ(output, std::vector<float>(rows, 7.0f));
}

TEST(ScatterND, ParallelUpdatesAndSlicesPreserveDuplicateOrderWithoutRaces) {
  Executor executor;
  Allocator allocator;
  ml_cpu_compute::ExecutionAllocatorView allocator_view{&allocator, &Allocator::Allocate,
                                                        &Allocator::Release};
  const ml_cpu_compute::ExecutionAllocatorScope allocator_scope(&allocator_view);
  ml_cpu_compute::ExecutionExecutorView view{&executor, 4, &Executor::Run};
  const ml_cpu_compute::ExecutionExecutorScope scope(&view);
  // The output copy is too small to dispatch: submissions must be for updates.
  // Narrow regions, medium slices scanned by region owners, wide slices split
  // by columns.
  for (const auto shape : {std::array<int64_t, 2>{174763, 1}, std::array<int64_t, 2>{21846, 16},
                           std::array<int64_t, 2>{1, 1048577}}) {
    const int64_t rows = shape[0], width = shape[1], tuples = rows * 3;
    std::vector<float> data(rows * width, 2), updates(tuples * width), output(data.size());
    std::vector<int64_t> indices(tuples);
    for (int64_t t = 0; t < tuples; ++t) {
      indices[t] = t % rows - (t % 2 ? rows : 0);
      std::fill_n(updates.data() + t * width, width, static_cast<float>(t / rows + 1));
    }
    for (const auto reduction : {R::None, R::Add, R::Mul, R::Min, R::Max}) {
      const float expected = reduction == R::None  ? 3
                             : reduction == R::Add ? 8
                             : reduction == R::Mul ? 12
                             : reduction == R::Min ? 1
                                                   : 3;
      executor.dispatches = 0;
      ScatterND(data.data(), indices.data(), updates.data(), output.data(), DataType::FLOAT, shape,
                1, tuples, reduction);
      // Wide 'none' scatters keep only the last duplicate: too little work left.
      const int64_t expected_dispatches = width == 1                           ? 3
                                          : width > 16 && reduction == R::None ? 0
                                                                               : 1;
      EXPECT_EQ(executor.dispatches, expected_dispatches);
      if (expected_dispatches) {
        EXPECT_GT(executor.blocks, 1);
        EXPECT_LE(executor.blocks, view.effective_threads);
      }
      EXPECT_GT(allocator.allocations, 0);
      EXPECT_EQ(allocator.allocations, allocator.releases);
      for (auto value : output) {
        ASSERT_EQ(value, expected);
      }
      if (width > 1 && (reduction == R::Add || reduction == R::Mul)) {
        std::vector<float> sensitive_data(data.size(), 1e20f);
        std::vector<float> sensitive_updates(updates.size()), serial(data.size());
        for (int64_t t = 0; t < tuples; ++t) {
          const int64_t pass = t / rows;
          const float value = reduction == R::Add ? (pass == 0   ? -1e20f
                                                     : pass == 1 ? 1.0f
                                                                 : 3.0f)
                                                  : (pass == 0 ? 1e20f : 1e-20f);
          std::fill_n(sensitive_updates.data() + t * width, width, value);
        }
        {
          const ml_cpu_compute::ExecutionExecutorScope serial_scope(nullptr);
          ScatterND(sensitive_data.data(), indices.data(), sensitive_updates.data(), serial.data(),
                    DataType::FLOAT, shape, 1, tuples, reduction);
        }
        executor.dispatches = 0;
        ScatterND(sensitive_data.data(), indices.data(), sensitive_updates.data(), output.data(),
                  DataType::FLOAT, shape, 1, tuples, reduction);
        EXPECT_EQ(executor.dispatches, expected_dispatches);
        EXPECT_GT(executor.blocks, 1);
        EXPECT_EQ(std::memcmp(output.data(), serial.data(), output.size() * sizeof(float)), 0);
        EXPECT_EQ(allocator.allocations, allocator.releases);
      }
      {
        // Nested computation can allocate on its calling thread, but must not
        // submit work or borrow a worker allocator binding.
        const ml_cpu_compute::ExecutionAllocatorScope nested_allocator(nullptr);
        ml_cpu_compute::detail::ExecutionRegionScope region;
        ScatterND(data.data(), indices.data(), updates.data(), output.data(), DataType::FLOAT,
                  shape, 1, tuples, reduction);
      }
      EXPECT_EQ(executor.dispatches, expected_dispatches);
    }
  }
  const int64_t index = 0;
  const float data = 1, update = 2;
  float output;
  const int64_t calls = executor.dispatches;
  ScatterND(&data, &index, &update, &output, DataType::FLOAT, std::array<int64_t, 1>{1}, 1, 1,
            R::Add);
  EXPECT_EQ(executor.dispatches, calls);
  EXPECT_EQ(output, 3);
}

} // namespace
