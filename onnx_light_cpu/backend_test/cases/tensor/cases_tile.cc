// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/backend_test/cases/tensor/include_tensor_cases.h"

#include "onnx_light_cpu/backend_test/cases/math/benchmark_helpers.h"

#include "onnx_core/backend_test/expect.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace onnx_light_cpu::backend_test {
namespace {

namespace bt_ns = ONNX_LIGHT_NAMESPACE::core::backend_test;
using rt_ns::DataType;
using rt_ns::Shape;
using rt_ns::Tensor;
using Ints = std::vector<std::int64_t>;

struct TileShape {
  const char *name;
  Shape input;
  Ints repeats;
  Shape output;
};

void RegisterTileCase(std::vector<TestCase> &registry, const TileShape &shape, DataType data_type,
                      bool benchmark) {
  const auto opset = rt_ns::DefaultOpset(13);
  auto node = MakeNode("Tile", {"input", "repeats"}, {"output"});
  const std::string name = "test_cpu_tile_" + std::string(shape.name) + "_" +
                           DataTypeSuffix(data_type) + (benchmark ? "_benchmark" : "");
  const auto build = [shape, data_type, opset](bool expected) -> bt_ns::IoData {
    Tensor input = MakeBenchmarkTensor(data_type, shape.input, 829);
    Tensor repeats = Tensor::FromInt64("repeats", {static_cast<std::int64_t>(shape.repeats.size())},
                                       shape.repeats);
    std::vector<Tensor> inputs{input, repeats};
    if (!expected) {
      return bt_ns::IoData{std::move(inputs), {}, {}, false};
    }
    const ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::Tile reference(rt_ns::KernelContext{opset});
    Tensor output = reference(input, repeats);
    if (output.shape != shape.output) {
      throw std::logic_error("Tile backend case has incorrect output shape metadata.");
    }
    return bt_ns::IoData{std::move(inputs), {std::move(output)}};
  };
  const std::vector<std::int64_t> input_sizes{shape.input.product(),
                                              static_cast<std::int64_t>(shape.repeats.size())};
  const std::vector<std::int64_t> output_sizes{shape.output.product()};
  if (benchmark) {
    bt_ns::Expect(registry, std::move(node), name, {opset}, input_sizes, output_sizes, build,
                  "backend-test", bt_ns::TestCaseTag::NONE,
                  {bt_ns::TensorTypeSpec(static_cast<std::int32_t>(data_type), shape.output)});
  } else {
    bt_ns::Expect(registry, std::move(node), name, {opset}, input_sizes, output_sizes,
                  [build]() { return build(true); });
  }
}

} // namespace

void RegisterCpuTileCases(std::vector<TestCase> &registry, TestMode mode) {
  if (mode == TestMode::BENCHMARK) {
    for (const TileShape &shape : {
             TileShape{"gqa_decode", {1, 2, 1, 257, 64}, {1, 1, 7, 1, 1}, {1, 2, 7, 257, 64}},
             TileShape{"gqa_prefill", {1, 4, 1, 1024, 128}, {1, 1, 4, 1, 1}, {1, 4, 4, 1024, 128}},
             TileShape{"outer", {256, 1024}, {4, 1}, {1024, 1024}},
             TileShape{"inner", {1024, 256}, {1, 4}, {1024, 1024}},
             TileShape{"all_axes", {64, 32, 16}, {2, 3, 4}, {128, 96, 64}},
             TileShape{"small_unit", {3, 5}, {1, 40000}, {3, 200000}},
             TileShape{"tail", {257, 65}, {3, 1}, {771, 65}},
             TileShape{"small", {8, 17}, {2, 3}, {16, 51}},
         }) {
      for (const DataType data_type : {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16,
                                       DataType::BFLOAT16, DataType::INT8, DataType::INT64}) {
        RegisterTileCase(registry, shape, data_type, true);
      }
    }
    return;
  }
  for (const TileShape &shape : {
           TileShape{"identity", {3, 4}, {1, 1}, {3, 4}},
           TileShape{"outer", {2, 3}, {3, 1}, {6, 3}},
           TileShape{"inner", {2, 3}, {1, 4}, {2, 12}},
           TileShape{"all_axes", {2, 3, 4}, {2, 3, 2}, {4, 9, 8}},
           TileShape{"middle_axis", {1, 2, 1, 5, 3}, {1, 1, 7, 1, 1}, {1, 2, 7, 5, 3}},
           TileShape{"zero_repeat", {2, 3}, {0, 2}, {0, 6}},
           TileShape{"empty_input", {2, 0, 3}, {2, 2, 2}, {4, 0, 6}},
           TileShape{"vector", {5}, {9}, {45}},
       }) {
    for (const DataType data_type :
         {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16, DataType::INT8,
          DataType::UINT8, DataType::INT16, DataType::INT32, DataType::INT64}) {
      RegisterTileCase(registry, shape, data_type, false);
    }
  }
}

} // namespace onnx_light_cpu::backend_test
