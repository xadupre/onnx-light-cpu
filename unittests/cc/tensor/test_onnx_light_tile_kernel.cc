// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/tensor/tile_kernel.h"

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/tensor/tile.h"

#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
using rt_ns::DataType;
using rt_ns::Shape;
using rt_ns::Tensor;
using BuiltinTile = ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::Tile;
using Values = std::vector<int64_t>;

rt_ns::KernelContext MakeCtx() { return rt_ns::KernelContext(rt_ns::DefaultOpset(13)); }

constexpr std::array<DataType, 20> kTypes = {
    DataType::FLOAT,      DataType::DOUBLE,         DataType::FLOAT16,
    DataType::BFLOAT16,   DataType::INT8,           DataType::UINT8,
    DataType::INT16,      DataType::UINT16,         DataType::INT32,
    DataType::UINT32,     DataType::INT64,          DataType::UINT64,
    DataType::BOOL,       DataType::FLOAT8E4M3FN,   DataType::FLOAT8E4M3FNUZ,
    DataType::FLOAT8E5M2, DataType::FLOAT8E5M2FNUZ, DataType::FLOAT8E8M0,
    DataType::COMPLEX64,  DataType::COMPLEX128};

Tensor Payload(DataType type, const Shape &shape) {
  std::vector<uint8_t> bytes(static_cast<std::size_t>(shape.product()) * rt_ns::ElementSize(type));
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>(i * 37 + 131);
  }
  return Tensor("input", type, shape, std::move(bytes));
}

Tensor Repeats(const Values &values) {
  return Tensor::From<int64_t>("repeats", {static_cast<int64_t>(values.size())}, values);
}

void EqualBytes(const Tensor &actual, const Tensor &expected) {
  ASSERT_EQ(actual.data_type, expected.data_type);
  ASSERT_EQ(actual.shape, expected.shape);
  ASSERT_EQ(actual.size_bytes(), expected.size_bytes());
  if (actual.size_bytes() != 0) {
    EXPECT_EQ(std::memcmp(actual.bytes(), expected.bytes(), actual.size_bytes()), 0);
  }
}

void Compare(const Tensor &input, const Values &values) {
  const Tensor repeats = Repeats(values);
  const Tensor expected = BuiltinTile(MakeCtx())(input, repeats);
  onnx_light_cpu::TileKernel kernel(MakeCtx());
  EqualBytes(kernel(input, repeats), expected);
  Tensor output =
      rt_ns::MakeOutputTensor(expected.data_type, expected.shape, expected.size_bytes(), nullptr);
  kernel(input, repeats, output);
  EqualBytes(output, expected);
}

TEST(OnnxLightTileKernel, FixedByteTypesAndRepeatedAxes) {
  for (DataType type : kTypes) {
    SCOPED_TRACE(static_cast<int>(type));
    const Tensor input = Payload(type, {2, 3, 4});
    Compare(input, {1, 1, 1});
    Compare(input, {2, 1, 1});
    Compare(input, {1, 3, 1});
    Compare(input, {1, 1, 5});
    Compare(input, {2, 3, 2});
    Compare(input, {3, 1, 2});
    Compare(Payload(type, {1, 2, 1, 5, 3}), {1, 1, 7, 1, 1});
    for (int64_t count : {1, 2, 3, 7, 8, 9, 31, 33}) {
      Compare(Payload(type, {3}), {count});
      Compare(Payload(type, {2, 1}), {1, count});
    }
  }
}

TEST(OnnxLightTileKernel, DeterministicDifferentialCorpus) {
  std::mt19937 random(2026);
  for (int trial = 0; trial < 150; ++trial) {
    SCOPED_TRACE(trial);
    const int64_t rank = 1 + static_cast<int64_t>(random() % 5);
    Shape shape;
    Values repeats;
    for (int64_t i = 0; i < rank; ++i) {
      shape.push_back(1 + static_cast<int64_t>(random() % 4));
      repeats.push_back(static_cast<int64_t>(random() % 4));
    }
    Compare(Payload(kTypes[static_cast<std::size_t>(trial) % kTypes.size()], shape), repeats);
  }
}

TEST(OnnxLightTileKernel, EmptyZeroRepeatsAndScalar) {
  for (DataType type : kTypes) {
    Compare(Payload(type, {0, 3}), {2, 2});
    Compare(Payload(type, {3, 2}), {0, 2});
    Compare(Payload(type, {3, 2}), {2, 0});
    Compare(Payload(type, {}), {});
  }
  Shape shape;
  shape.assign(Shape::kMaxRank, 1);
  Values repeats(Shape::kMaxRank, 1);
  repeats[3] = 2;
  Compare(Payload(DataType::FLOAT, shape), repeats);
}

TEST(OnnxLightTileKernel, InvalidRepeatsAndBuffers) {
  onnx_light_cpu::TileKernel kernel(MakeCtx());
  const Tensor input = Payload(DataType::FLOAT, {2, 3});
  EXPECT_THROW(kernel(input, Repeats({2})), std::invalid_argument);
  EXPECT_THROW(kernel(input, Repeats({2, 1, 1})), std::invalid_argument);
  EXPECT_THROW(kernel(input, Repeats({-1, 1})), std::invalid_argument);
  EXPECT_THROW(kernel(input, Tensor::From<int32_t>("repeats", {2}, {1, 1})), std::invalid_argument);
  EXPECT_THROW(kernel(input, Tensor::From<int64_t>("repeats", {1, 2}, {1, 1})),
               std::invalid_argument);
  EXPECT_THROW(kernel(input, Repeats({std::numeric_limits<int64_t>::max(), 1})),
               std::invalid_argument);
  for (DataType type : {DataType::STRING, DataType::INT4, DataType::UNDEFINED}) {
    Tensor data;
    data.data_type = type;
    data.shape = {1};
    EXPECT_THROW(kernel(data, Repeats({1})), std::invalid_argument);
  }
  Tensor truncated = Payload(DataType::FLOAT, {1});
  truncated.shape = {2, 3};
  EXPECT_THROW(kernel(truncated, Repeats({1, 1})), std::invalid_argument);
}

TEST(OnnxLightTileKernel, PreallocatedValidationAndNoPartialWrites) {
  onnx_light_cpu::TileKernel kernel(MakeCtx());
  const Tensor input = Payload(DataType::FLOAT, {2, 3});
  const Tensor repeats = Repeats({2, 1});
  const Tensor original = Payload(DataType::FLOAT, {4, 3});
  Tensor output = Payload(DataType::FLOAT, {4, 3});
  EXPECT_THROW(kernel(input, Repeats({2}), output), std::invalid_argument);
  EqualBytes(output, original);
  output.data_type = DataType::INT32;
  EXPECT_THROW(kernel(input, repeats, output), std::invalid_argument);
  output = Payload(DataType::FLOAT, {12});
  EXPECT_THROW(kernel(input, repeats, output), std::invalid_argument);
  output = Payload(DataType::FLOAT, {1});
  output.shape = {4, 3};
  EXPECT_THROW(kernel(input, repeats, output), std::invalid_argument);
  const Tensor large = Payload(DataType::FLOAT, {8, 3});
  output = Tensor::Borrow("output", DataType::FLOAT, {4, 3}, large.bytes() + 4, 48);
  EXPECT_THROW(
      kernel(Tensor::Borrow("input", DataType::FLOAT, {2, 3}, large.bytes(), 24), repeats, output),
      std::invalid_argument);
}

TEST(OnnxLightTileKernel, RunThroughRuntime) {
  ONNX_LIGHT_NAMESPACE::NodeProto node;
  node.set_op_type("Tile");
  node.add_input("input");
  node.add_input("repeats");
  node.add_output("output");
  const Tensor input = Payload(DataType::FLOAT16, {2, 1, 3});
  const Tensor repeats = Repeats({1, 4, 2});
  rt_ns::RuntimeContext runtime(MakeCtx());
  runtime.Set("input", input);
  runtime.Set("repeats", repeats);
  onnx_light_cpu::TileKernel kernel(node, MakeCtx());
  kernel.Run(runtime);
  EqualBytes(runtime.Get("output"), BuiltinTile(MakeCtx())(input, repeats));
  node.add_input("extra");
  EXPECT_THROW(kernel.Run(runtime), std::invalid_argument);
}

struct InlineExecutor {
  int64_t dispatches = 0;
  int64_t blocks = 0;
  int64_t maximum_depth = 0;
  bool nested = false;

  static void Run(void *context, int64_t count, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<InlineExecutor *>(context);
    ++self.dispatches;
    self.blocks = count;
    // Reverse order: each worker range must not depend on another one.
    for (int64_t block = count; block-- > 0;) {
      task(task_context, block);
      if (self.nested) {
        ml_cpu_compute::detail::ExecutionRegionScope region;
        self.maximum_depth =
            std::max(self.maximum_depth,
                     static_cast<int64_t>(ml_cpu_compute::detail::ExecutionRegionDepth()));
        Compare(Payload(DataType::FLOAT, {1, 2, 1, 257, 64}), {1, 1, 7, 1, 1});
      }
    }
  }
};

TEST(OnnxLightTileKernel, SmallLargeAndNestedScheduling) {
  InlineExecutor executor;
  ml_cpu_compute::ExecutionExecutorView view{&executor, 8, &InlineExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope scope(&view);
  Compare(Payload(DataType::FLOAT, {17, 9}), {2, 3});
  EXPECT_EQ(executor.dispatches, 0);
  // Grouped-query attention cache expansion: one block repeated per KV head.
  Compare(Payload(DataType::FLOAT, {1, 2, 1, 513, 64}), {1, 1, 7, 1, 1});
  EXPECT_GT(executor.dispatches, 0);
  EXPECT_GT(executor.blocks, 1);
  EXPECT_LE(executor.blocks, view.effective_threads);
  // Small units repeated many times split one block's doubling across workers.
  const int64_t previous = executor.dispatches;
  Compare(Payload(DataType::FLOAT, {3, 5}), {1, 40000});
  EXPECT_GT(executor.dispatches, previous);
  executor.nested = true;
  Compare(Payload(DataType::FLOAT, {512, 1024}), {2, 1});
  EXPECT_EQ(executor.maximum_depth, 1);
  const int64_t calls = executor.dispatches;
  {
    ml_cpu_compute::detail::ExecutionRegionScope region;
    Compare(Payload(DataType::FLOAT, {512, 1024}), {1, 2});
  }
  EXPECT_EQ(executor.dispatches, calls);
}

} // namespace
