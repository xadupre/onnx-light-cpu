// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/backend_test/cases/com_microsoft/include_com_microsoft_cases.h"

#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"

#include "onnx_core/backend_test/expect.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace onnx_light_cpu::backend_test {

namespace {

namespace bt_ns = ONNX_LIGHT_NAMESPACE::core::backend_test;
namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;

using bt_ns::Expect;
using bt_ns::IoData;
using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::DataType;
using rt_ns::DefaultOpset;
using rt_ns::OpsetId;
using rt_ns::Tensor;

using Dims = std::vector<std::int64_t>;

struct FusedMatMulCase {
  const char *name;
  DataType data_type;
  Dims a_shape;
  Dims b_shape;
  bool trans_a;
  bool trans_b;
  float alpha;
};

NodeProto MakeFusedMatMulNode(const FusedMatMulCase &test) {
  NodeProto node;
  node.set_op_type("FusedMatMul");
  node.set_domain(kMicrosoftDomain);
  node.add_input("A");
  node.add_input("B");
  node.add_output("Y");
  if (test.alpha != 1.0f) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "alpha", test.alpha);
  }
  if (test.trans_a) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "transA", std::int64_t{1});
  }
  if (test.trans_b) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "transB", std::int64_t{1});
  }
  return node;
}

std::int64_t Count(const Dims &shape) {
  std::int64_t count = 1;
  for (std::int64_t dimension : shape) {
    count *= dimension;
  }
  return count;
}

// Small multiples of 0.5 keep every product and sum exact in float16 and bfloat16.
std::vector<float> MakeValues(std::int64_t count, std::int64_t seed) {
  std::vector<float> values(static_cast<std::size_t>(count));
  for (std::int64_t index = 0; index < count; ++index) {
    values[static_cast<std::size_t>(index)] =
        0.5f * static_cast<float>((index * 7 + seed * 3) % 6 - 2);
  }
  return values;
}

Dims BatchDims(const Dims &shape) {
  return shape.size() > 2 ? Dims(shape.begin(), shape.end() - 2) : Dims{};
}

// Independent reference: broadcasts batch axes like numpy and reads op(A), op(B) by index.
std::vector<float> Reference(const FusedMatMulCase &test, const std::vector<float> &a,
                             const std::vector<float> &b, Dims &output_shape) {
  const Dims &as = test.a_shape;
  const Dims &bs = test.b_shape;
  const bool a_vector = as.size() == 1;
  const bool b_vector = bs.size() == 1;
  const std::int64_t a_rows = a_vector ? 1 : as[as.size() - 2];
  const std::int64_t a_cols = as.back();
  const std::int64_t b_rows = b_vector ? bs[0] : bs[bs.size() - 2];
  const std::int64_t b_cols = b_vector ? 1 : bs.back();
  const std::int64_t m = test.trans_a ? a_cols : a_rows;
  const std::int64_t k = test.trans_a ? a_rows : a_cols;
  const std::int64_t n = test.trans_b ? b_rows : b_cols;
  const Dims a_batch = BatchDims(as);
  const Dims b_batch = BatchDims(bs);
  const std::size_t batch_rank = std::max(a_batch.size(), b_batch.size());
  Dims batch(batch_rank, 1);
  for (std::size_t axis = 0; axis < batch_rank; ++axis) {
    const std::size_t a_axis = axis + a_batch.size();
    const std::size_t b_axis = axis + b_batch.size();
    const std::int64_t a_dim = a_axis >= batch_rank ? a_batch[a_axis - batch_rank] : 1;
    const std::int64_t b_dim = b_axis >= batch_rank ? b_batch[b_axis - batch_rank] : 1;
    batch[axis] = std::max(a_dim, b_dim);
  }
  output_shape = batch;
  if (!a_vector) {
    output_shape.push_back(m);
  }
  if (!b_vector) {
    output_shape.push_back(n);
  }
  const std::int64_t batch_count = Count(batch);
  std::vector<float> y(static_cast<std::size_t>(batch_count * m * n));
  for (std::int64_t flat = 0; flat < batch_count; ++flat) {
    std::int64_t a_offset = 0;
    std::int64_t b_offset = 0;
    std::int64_t a_stride = a_rows * a_cols;
    std::int64_t b_stride = b_rows * b_cols;
    std::int64_t rest = flat;
    for (std::size_t axis = batch_rank; axis-- > 0;) {
      const std::int64_t index = rest % batch[axis];
      rest /= batch[axis];
      const std::size_t a_axis = axis + a_batch.size();
      if (a_axis >= batch_rank) {
        const std::int64_t dim = a_batch[a_axis - batch_rank];
        a_offset += (dim == 1 ? 0 : index) * a_stride;
        a_stride *= dim;
      }
      const std::size_t b_axis = axis + b_batch.size();
      if (b_axis >= batch_rank) {
        const std::int64_t dim = b_batch[b_axis - batch_rank];
        b_offset += (dim == 1 ? 0 : index) * b_stride;
        b_stride *= dim;
      }
    }
    for (std::int64_t row = 0; row < m; ++row) {
      for (std::int64_t col = 0; col < n; ++col) {
        double sum = 0.0;
        for (std::int64_t depth = 0; depth < k; ++depth) {
          const std::int64_t a_index = test.trans_a ? depth * a_cols + row : row * a_cols + depth;
          const std::int64_t b_index = test.trans_b ? col * b_cols + depth : depth * b_cols + col;
          sum += static_cast<double>(a[static_cast<std::size_t>(a_offset + a_index)]) *
                 static_cast<double>(b[static_cast<std::size_t>(b_offset + b_index)]);
        }
        y[static_cast<std::size_t>((flat * m + row) * n + col)] =
            static_cast<float>(static_cast<double>(test.alpha) * sum);
      }
    }
  }
  return y;
}

Tensor MakeTensor(DataType data_type, const Dims &shape, const std::vector<float> &values) {
  switch (data_type) {
  case DataType::FLOAT16:
    return rt_ns::MakeFloat16Tensor("", shape, values);
  case DataType::BFLOAT16:
    return rt_ns::MakeBfloat16Tensor("", shape, values);
  case DataType::DOUBLE:
    return Tensor::FromDouble("", shape, std::vector<double>(values.begin(), values.end()));
  default:
    return Tensor::FromFloat("", shape, values);
  }
}

} // namespace

// FusedMatMul — transA, transB, alpha, broadcast batches, rank-1 and rank-2
// operands over float32, float64, float16 and bfloat16.
void RegisterCpuFusedMatMulCases(std::vector<TestCase> &registry, TestMode mode) {
  if (mode == TestMode::BENCHMARK) {
    return;
  }
  const OpsetId microsoft_opset(kMicrosoftDomain, 1);
  const std::vector<FusedMatMulCase> cases = {
      {"float32_transb", DataType::FLOAT, {2, 3, 4}, {2, 5, 4}, false, true, 1.0f},
      {"float32_transa", DataType::FLOAT, {2, 4, 3}, {2, 4, 5}, true, false, 1.0f},
      {"float32_rank2_transab_alpha", DataType::FLOAT, {4, 3}, {5, 4}, true, true, 0.5f},
      {"float32_vector_a_alpha", DataType::FLOAT, {4}, {2, 4, 5}, false, false, 2.0f},
      {"float64_transb_rank2_b", DataType::DOUBLE, {2, 3, 4}, {5, 4}, false, true, 1.0f},
      {"float16_transb_broadcast_alpha",
       DataType::FLOAT16,
       {2, 1, 3, 4},
       {3, 5, 4},
       false,
       true,
       0.25f},
      {"float16_transa", DataType::FLOAT16, {1, 2, 4, 3}, {2, 4, 5}, true, false, 1.0f},
      {"bfloat16_transa_rank2_b", DataType::BFLOAT16, {2, 4, 3}, {4, 5}, true, false, 1.0f},
      {"bfloat16_transab_alpha", DataType::BFLOAT16, {2, 4, 3}, {2, 5, 4}, true, true, 0.5f},
  };
  for (const FusedMatMulCase &test : cases) {
    Expect(
        registry, MakeFusedMatMulNode(test), std::string("test_cpu_fusedmatmul_") + test.name,
        {DefaultOpset(13), microsoft_opset},
        [test]() -> IoData {
          const std::vector<float> a = MakeValues(Count(test.a_shape), 1);
          const std::vector<float> b = MakeValues(Count(test.b_shape), 2);
          Dims output_shape;
          const std::vector<float> y = Reference(test, a, b, output_shape);
          return IoData{{MakeTensor(test.data_type, test.a_shape, a),
                         MakeTensor(test.data_type, test.b_shape, b)},
                        {MakeTensor(test.data_type, output_shape, y)}};
        },
        "backend-test", bt_ns::TestCaseTag::AI_RT);
  }
}

} // namespace onnx_light_cpu::backend_test
