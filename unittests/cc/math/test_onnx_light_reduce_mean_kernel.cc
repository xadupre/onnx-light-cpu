// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/register_kernels.h"

#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
using ONNX_LIGHT_NAMESPACE::NodeProto;

TEST(OnnxLightReduceMeanKernel, RejectsAnOutputByteSizeThatOverflows) {
  rt_ns::RuntimeContext runtime(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  // An empty input whose output still holds 2^62 FLOAT elements (2^64 bytes).
  runtime.Set("x", rt_ns::Tensor::FromFloat("x", {0, int64_t{1} << 62}, {}));
  runtime.Set("axes", rt_ns::Tensor::FromInt64("axes", {1}, {0}));
  NodeProto node;
  node.set_op_type("ReduceMean");
  node.add_input("x");
  node.add_input("axes");
  node.add_output("y");
  auto *keepdims = node.add_attribute();
  keepdims->set_name("keepdims");
  keepdims->set_type(ONNX_LIGHT_NAMESPACE::AttributeProto::INT);
  keepdims->set_i(0);
  ASSERT_TRUE(onnx_light_cpu::RegisterKernelForSession(runtime, "", "ReduceMean"));
  EXPECT_THROW(rt_ns::RunNode(node, runtime), std::invalid_argument);
}

TEST(OnnxLightReduceMeanKernel, ReducesAnEmptyInputWithHugeDimensionsWithoutOverflow) {
  rt_ns::RuntimeContext runtime(rt_ns::KernelContext(rt_ns::DefaultOpset(18)));
  // The product 4 * 2^62 of the non-empty dimensions overflows int64_t.
  runtime.Set("x", rt_ns::Tensor::FromFloat("x", {0, int64_t{1} << 62, 4}, {}));
  NodeProto node;
  node.set_op_type("ReduceMean");
  node.add_input("x");
  node.add_output("y");
  auto *keepdims = node.add_attribute();
  keepdims->set_name("keepdims");
  keepdims->set_type(ONNX_LIGHT_NAMESPACE::AttributeProto::INT);
  keepdims->set_i(0);
  ASSERT_TRUE(onnx_light_cpu::RegisterKernelForSession(runtime, "", "ReduceMean"));
  rt_ns::RunNode(node, runtime);
  const auto &y = runtime.Get("y");
  EXPECT_TRUE(y.shape.empty());
  ASSERT_EQ(y.element_count(), 1);
  EXPECT_TRUE(std::isnan(y.AsFloat()[0]));
}

} // namespace
