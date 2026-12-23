// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Checks that element-wise onnx-light-cpu kernels accept the runtime's planned
// in-place reuse (``KernelBase::MayRunInPlace``) and that the reused buffer
// produces the same bytes as a run with distinct buffers.

#include "onnx_light_cpu/kernels/register_kernels.h"

#include "onnx_core/compute/inplace_reuse_types.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace onnx_ns = ONNX_LIGHT_NAMESPACE;
namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace compute_ns = ONNX_LIGHT_NAMESPACE::core::compute;

// Counts the buffers requested from a plain allocator.
class CountingAllocator : public rt_ns::SimpleRawBufferAllocator {
public:
  using SimpleRawBufferAllocator::SimpleRawBufferAllocator;
  rt_ns::RawBuffer *Allocate(size_t n_bytes) override {
    ++allocations;
    return SimpleRawBufferAllocator::Allocate(n_bytes);
  }
  size_t allocations = 0;
};

struct InPlaceCase {
  std::string domain;
  std::string op_type;
  rt_ns::DataType type;
  // Number of operands of the tested node; operand ``donor`` is the
  // intermediate ``a`` and the others are graph inputs.
  int operands;
  int donor;
  // Shape of the non-donor operands; empty means the shape of ``x``.
  std::vector<std::int64_t> other_shape;
};

std::string CaseName(const InPlaceCase &c, const std::vector<std::int64_t> &shape) {
  std::string name =
      c.domain + "::" + c.op_type + " type=" + std::to_string(static_cast<int>(c.type)) +
      " donor=" + std::to_string(c.donor) + " operands=" + std::to_string(c.operands) + " shape=";
  for (std::int64_t d : shape) {
    name += std::to_string(d) + ",";
  }
  return name;
}

// Builds deterministic values covering negative, zero and positive inputs.
rt_ns::Tensor MakeTensor(const std::string &name, rt_ns::DataType type,
                         const std::vector<std::int64_t> &shape, int seed, bool zeros = false) {
  std::size_t count = 1;
  for (std::int64_t d : shape) {
    count *= static_cast<std::size_t>(d);
  }
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] =
        zeros ? 0.0f : static_cast<float>((static_cast<int>(i) * 37 + seed * 11) % 23 - 11) / 4.0f;
  }
  std::vector<std::uint8_t> bytes;
  switch (type) {
  case rt_ns::DataType::FLOAT:
    bytes.resize(count * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    break;
  case rt_ns::DataType::DOUBLE: {
    std::vector<double> doubles(values.begin(), values.end());
    bytes.resize(count * sizeof(double));
    std::memcpy(bytes.data(), doubles.data(), bytes.size());
    break;
  }
  case rt_ns::DataType::FLOAT16: {
    std::vector<std::uint16_t> halves(count);
    std::transform(values.begin(), values.end(), halves.begin(), rt_ns::FloatToFloat16Bits);
    bytes.resize(count * sizeof(std::uint16_t));
    std::memcpy(bytes.data(), halves.data(), bytes.size());
    break;
  }
  case rt_ns::DataType::BOOL:
    bytes.resize(count);
    std::transform(values.begin(), values.end(), bytes.begin(),
                   [](float value) { return static_cast<std::uint8_t>(value > 0.0f); });
    break;
  default:
    throw std::invalid_argument("unsupported test type");
  }
  return rt_ns::Tensor(name, type, rt_ns::Shape(shape), std::move(bytes));
}

// Builds ``a = Copy(x, z)``, ``b = Op(...)`` and ``y = Copy(b, z)`` where
// ``Copy`` is an identity binary operator (``Sub`` with zeros, ``Xor`` with
// false) so ``a`` and ``b`` are runtime-allocated intermediates. ``Op`` is
// annotated to reuse ``a`` (its operand ``donor``), released right after it.
onnx_ns::ModelProto MakeModel(const InPlaceCase &c) {
  onnx_ns::ModelProto model;
  model.set_ir_version(9);
  model.add_opset_import()->set_version(18);
  auto *microsoft = model.add_opset_import();
  microsoft->set_domain("com.microsoft");
  microsoft->set_version(1);
  auto *graph = model.mutable_graph();
  graph->add_input()->set_name("x");
  graph->add_input()->set_name("z");
  for (int i = 0; i < c.operands; ++i) {
    if (i != c.donor) {
      graph->add_input()->set_name("o" + std::to_string(i));
    }
  }
  graph->add_output()->set_name("y");
  const std::string copy = c.type == rt_ns::DataType::BOOL ? "Xor" : "Sub";
  auto *first = graph->add_node();
  first->set_op_type(copy);
  first->add_input("x");
  first->add_input("z");
  first->add_output("a");
  auto *node = graph->add_node();
  node->set_domain(c.domain);
  node->set_op_type(c.op_type);
  for (int i = 0; i < c.operands; ++i) {
    node->add_input(i == c.donor ? "a" : "o" + std::to_string(i));
  }
  node->add_output("b");
  node->add_metadata(compute_ns::kInPlaceReuseMetadataKey,
                     "0:" + std::to_string(c.donor) + ":equal");
  node->add_metadata(compute_ns::kReleaseAfterMetadataKey, "a");
  auto *last = graph->add_node();
  last->set_op_type(copy);
  last->add_input("b");
  last->add_input("z");
  last->add_output("y");
  last->add_metadata(compute_ns::kReleaseAfterMetadataKey, "b");
  return model;
}

struct RunResult {
  std::vector<std::uint8_t> bytes;
  size_t allocations = 0;
  std::vector<std::string> kernels;
};

RunResult Run(const InPlaceCase &c, const std::vector<std::int64_t> &shape,
              bool release_intermediates) {
  const onnx_ns::ModelProto model = MakeModel(c);
  CountingAllocator alloc(64);
  rt_ns::RuntimeContext rt(
      rt_ns::KernelContext(rt_ns::DefaultOpset(18)),
      rt_ns::RuntimeContextOptions{.allocator = &alloc,
                                   .release_intermediates = release_intermediates});
  EXPECT_GT(onnx_light_cpu::RegisterAllKernelsForSession(rt), 0u);
  rt.set_kernel_usage_enabled(true);
  rt_ns::RuntimeSession session(model);
  rt.Set("x", MakeTensor("x", c.type, shape, 1));
  rt.Set("z", MakeTensor("z", c.type, shape, 0, true));
  for (int i = 0; i < c.operands; ++i) {
    if (i != c.donor) {
      const std::string name = "o" + std::to_string(i);
      rt.Set(name, MakeTensor(name, c.type, c.other_shape.empty() ? shape : c.other_shape, i + 2));
    }
  }
  alloc.allocations = 0;
  session.Run(rt);
  RunResult result;
  result.allocations = alloc.allocations;
  const rt_ns::Tensor &y = rt.Get("y");
  result.bytes.assign(y.bytes(), y.bytes() + y.size_bytes());
  result.kernels = rt.GetKernelUsage();
  return result;
}

bool UsesCpuKernel(const std::vector<std::string> &kernels, const std::string &op_type) {
  return std::any_of(kernels.begin(), kernels.end(), [&](const std::string &name) {
    return name.rfind("onnx_light_cpu::", 0) == 0 && name.find(op_type) != std::string::npos;
  });
}

void CheckCase(const InPlaceCase &c, bool expect_reuse) {
  for (const std::vector<std::int64_t> &shape :
       {std::vector<std::int64_t>{3, 37}, std::vector<std::int64_t>{1, 1029}}) {
    InPlaceCase sized = c;
    if (!sized.other_shape.empty()) {
      sized.other_shape = {shape.back()};
    }
    SCOPED_TRACE(CaseName(sized, shape));
    const RunResult reused = Run(sized, shape, true);
    const RunResult separate = Run(sized, shape, false);
    EXPECT_TRUE(UsesCpuKernel(reused.kernels, sized.op_type));
    // ``b`` takes the buffer of ``a`` instead of a new allocation.
    EXPECT_EQ(reused.allocations + (expect_reuse ? 1u : 0u), separate.allocations);
    EXPECT_EQ(reused.bytes, separate.bytes);
  }
}

const rt_ns::DataType kFloat = rt_ns::DataType::FLOAT;
const rt_ns::DataType kHalf = rt_ns::DataType::FLOAT16;
const rt_ns::DataType kDouble = rt_ns::DataType::DOUBLE;

TEST(InPlaceReuse, BinaryArithmeticReusesEitherOperand) {
  for (const char *op : {"Add", "Sub", "Mul", "Div"}) {
    for (rt_ns::DataType type : {kFloat, kHalf, kDouble}) {
      for (int donor : {0, 1}) {
        CheckCase({"", op, type, 2, donor, {}}, true);
      }
    }
  }
}

TEST(InPlaceReuse, BinaryArithmeticReusesLeftWithBroadcastRight) {
  for (const char *op : {"Add", "Mul", "Div"}) {
    for (rt_ns::DataType type : {kFloat, kHalf}) {
      CheckCase({"", op, type, 2, 0, {1}}, true);
    }
  }
}

TEST(InPlaceReuse, PowDeclinesReuse) {
  // The vectorized Pow repairs exceptional lanes from the inputs after storing.
  CheckCase({"", "Pow", kFloat, 2, 0, {}}, false);
}

TEST(InPlaceReuse, VariadicReusesAnyOperand) {
  for (const char *op : {"Sum", "Mean", "Max", "Min"}) {
    for (rt_ns::DataType type : {kFloat, kHalf}) {
      if (type == kHalf && std::string(op) == "Mean") {
        continue;
      }
      CheckCase({"", op, type, 1, 0, {}}, true);
      for (int donor : {0, 2}) {
        CheckCase({"", op, type, 3, donor, {}}, true);
      }
    }
  }
}

TEST(InPlaceReuse, UnaryReusesInput) {
  for (const char *op : {"Abs", "Exp", "Log", "Tanh", "Sigmoid", "Softmax"}) {
    for (rt_ns::DataType type : {kFloat, kHalf}) {
      CheckCase({"", op, type, 1, 0, {}}, true);
    }
  }
  CheckCase({"", "Not", rt_ns::DataType::BOOL, 1, 0, {}}, true);
}

TEST(InPlaceReuse, MicrosoftGeluReusesInput) {
  for (rt_ns::DataType type : {kFloat, kHalf}) {
    CheckCase({"com.microsoft", "Gelu", type, 1, 0, {}}, true);
    CheckCase({"com.microsoft", "BiasGelu", type, 2, 0, {1}}, true);
  }
}

} // namespace
