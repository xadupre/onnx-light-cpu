// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/com_microsoft/fused_matmul_kernel.h"
#include "onnx_light_cpu/patterns/com_microsoft/patterns.h"
#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"
#include "onnx_light_cpu/shapes/ai_onnx/shape_inference.h"
#include "onnx_light_cpu/shapes/com_microsoft/shape_inference.h"

#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace builder_ns = ONNX_LIGHT_NAMESPACE::core::builder;
namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace shapes_ns = ONNX_LIGHT_NAMESPACE::core::shapes;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::Tensor;
using sym_ns::SymDim;
using sym_ns::SymShape;
using sym_ns::SymTensor;
using sym_ns::TensorType;

builder_ns::GraphBuilder::SchemaLookupFn SchemaLookup() {
  return [](const std::string &op_type) {
    return onnx_light_cpu::GetMicrosoftOpSchemasWithHistory(op_type, false);
  };
}

NodeProto MakeFusedMatMulNode(int64_t trans_a, int64_t trans_b, float alpha = 1.0f) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("FusedMatMul");
  node.add_input("A");
  node.add_input("B");
  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "transA", trans_a);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "transB", trans_b);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "alpha", alpha);
  return node;
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<ONNX_LIGHT_NAMESPACE::AttributeProto>
Perm(const std::vector<int64_t> &perm) {
  NodeProto spec;
  ONNX_LIGHT_NAMESPACE::AddAttribute(spec, "perm", perm);
  return spec.attribute();
}

int64_t IntAttribute(const NodeProto &node, const char *name) {
  const auto *attribute = ONNX_LIGHT_NAMESPACE::FindAttribute(node, name);
  return attribute == nullptr ? 0 : attribute->i();
}

TEST(FusedMatMulKernel, MatchesMatMulOnExplicitlyTransposedOperands) {
  const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
  // A is [2, 3, 2] read as [2, 2, 3]; B is [4, 3] read as [3, 4].
  const Tensor a = Tensor::FromFloat("", {2, 3, 2}, {1, 2, 3, 4, 5, 6, -1, 0, 2, 1, 0, -2});
  const Tensor b = Tensor::FromFloat("", {4, 3}, {1, 0, 2, -1, 1, 0, 0, 3, 1, 2, 2, -2});
  const Tensor a_t = Tensor::FromFloat("", {2, 2, 3}, {1, 3, 5, 2, 4, 6, -1, 2, 0, 0, 1, -2});
  const Tensor b_t = Tensor::FromFloat("", {3, 4}, {1, -1, 0, 2, 0, 1, 3, 2, 2, 0, 1, -2});
  const onnx_light_cpu::FusedMatMulKernel fused(context, {true, true, 0.5f});
  const onnx_light_cpu::MatMulKernel matmul{context};
  const Tensor actual = fused(a, b);
  const Tensor expected = matmul(a_t, b_t);
  ASSERT_EQ(actual.shape, expected.shape);
  const float *actual_values = actual.AsFloat();
  const float *expected_values = expected.AsFloat();
  ASSERT_EQ(actual.size_bytes(), expected.size_bytes());
  for (std::size_t index = 0; index < actual.size_bytes() / sizeof(float); ++index) {
    EXPECT_FLOAT_EQ(actual_values[index], 0.5f * expected_values[index]) << index;
  }
}

TEST(FusedMatMulKernel, RejectsUnsupportedAttributes) {
  const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
  NodeProto batch = MakeFusedMatMulNode(0, 1);
  ONNX_LIGHT_NAMESPACE::AddAttribute(batch, "transBatchB", int64_t{1});
  EXPECT_THROW(onnx_light_cpu::FusedMatMulKernel(batch, context), std::invalid_argument);
  EXPECT_THROW(onnx_light_cpu::FusedMatMulKernel(MakeFusedMatMulNode(2, 0), context),
               std::invalid_argument);
  const onnx_light_cpu::FusedMatMulKernel vector_trans(context, {true, false, 1.0f});
  EXPECT_ANY_THROW((void)vector_trans(Tensor::FromFloat("", {3}, {1, 2, 3}),
                                      Tensor::FromFloat("", {3, 2}, {1, 2, 3, 4, 5, 6})));
}

TEST(FusedMatMulShape, InfersTransposedBroadcastShape) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("A", SymTensor(nullptr, TensorType::kFloat16,
                         {SymDim(2), SymDim(1), SymDim("K"), SymDim("M")}));
  ctx.Set("B", SymTensor(nullptr, TensorType::kFloat16, {SymDim(3), SymDim("N"), SymDim("K")}));
  onnx_light_cpu::ComputeShapeFusedMatMul(ctx, MakeFusedMatMulNode(1, 1));
  const SymShape &shape = ctx.Get("Y").Shape();
  ASSERT_EQ(shape.Rank(), 4U);
  EXPECT_EQ(shape[0], SymDim(2));
  EXPECT_EQ(shape[1], SymDim(3));
  EXPECT_EQ(shape[2], SymDim("M"));
  EXPECT_EQ(shape[3], SymDim("N"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat16);

  shapes_ns::ShapesContext vector;
  vector.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(4)}));
  vector.Set("B", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(5), SymDim(4)}));
  onnx_light_cpu::ComputeShapeFusedMatMul(vector, MakeFusedMatMulNode(0, 1));
  EXPECT_EQ(vector.Get("Y").Shape(), SymShape({2, 5}));

  shapes_ns::ShapesContext mismatch;
  mismatch.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(4)}));
  mismatch.Set("B", SymTensor(nullptr, TensorType::kFloat, {SymDim(5), SymDim(3)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeFusedMatMul(mismatch, MakeFusedMatMulNode(0, 1)),
               std::invalid_argument);
  EXPECT_THROW(onnx_light_cpu::ComputeShapeFusedMatMul(vector, MakeFusedMatMulNode(1, 0)),
               std::invalid_argument);
}

TEST(FusedMatMulShape, PeakMemoryUsesTransposeFlags) {
  const auto unknown =
      shapes_ns::UnknownPeakMemory(onnx_light_cpu::kMicrosoftDomain, "FusedMatMul");
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryFusedMatMul(sym_ns::Device::kCPU,
                                                         MakeFusedMatMulNode(0, 1), {}),
            unknown);
  const NodeProto matmul_node;
  const std::vector<SymShape> shapes{SymShape({1, 64, 96}), SymShape({80, 96})};
  const auto fused = onnx_light_cpu::ComputePeakMemoryFusedMatMul(
      sym_ns::Device::kCPU, MakeFusedMatMulNode(0, 1), shapes);
  EXPECT_NE(fused, unknown);
  EXPECT_EQ(fused, onnx_light_cpu::ComputePeakMemoryMatMulProduct(sym_ns::Device::kCPU, matmul_node,
                                                                  shapes, "com.microsoft",
                                                                  "FusedMatMul", false, true));
  EXPECT_THROW((void)onnx_light_cpu::ComputePeakMemoryFusedMatMul(
                   sym_ns::Device::kCPU, MakeFusedMatMulNode(1, 0), shapes),
               std::invalid_argument);
}

class FusedMatMulPatternTest : public ::testing::Test {
protected:
  void SetUp() override { onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions(); }
};

TEST_F(FusedMatMulPatternTest, FoldsTransposedKeyIntoTransB) {
  builder_ns::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 23);
  builder.MakeInput("Q", TensorType::kFloat16, SymShape({1, 2, 1, 8}));
  builder.MakeInput("K", TensorType::kFloat16, SymShape({1, 2, 5, 8}));
  builder.MakeNode("Transpose", {"K"}, {"Kt"}, "", "t", Perm({0, 1, 3, 2}));
  builder.MakeNode("MatMul", {"Q", "Kt"}, {"Y"}, "", "scores");
  builder.MakeOutput("Y");
  builder_ns::GraphGraph graph(builder);
  onnx_light_cpu::FusedMatMulFusionPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[1]);
  ASSERT_EQ(match.pattern, &pattern) << match.ToString();
  ASSERT_EQ(match.nodes.size(), 3U);
  EXPECT_EQ(match.nodes[0], nullptr);
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1U);
  const NodeProto &fused = replacements[0];
  EXPECT_EQ(fused.op_type(), "FusedMatMul");
  EXPECT_EQ(fused.domain(), onnx_light_cpu::kMicrosoftDomain);
  ASSERT_EQ(fused.input_size(), 2U);
  EXPECT_EQ(fused.input(0), "Q");
  EXPECT_EQ(fused.input(1), "K");
  EXPECT_EQ(fused.output(0), "Y");
  EXPECT_EQ(IntAttribute(fused, "transA"), 0);
  EXPECT_EQ(IntAttribute(fused, "transB"), 1);
  EXPECT_EQ(builder.OpsetVersion(onnx_light_cpu::kMicrosoftDomain), 1);
}

TEST_F(FusedMatMulPatternTest, FoldsBothSidesAndRankTwoDefaultPerm) {
  builder_ns::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 23);
  builder.MakeInput("A", TensorType::kFloat, SymShape({4, 3}));
  builder.MakeInput("B", TensorType::kFloat, SymShape({5, 4}));
  builder.MakeNode("Transpose", {"A"}, {"At"});
  builder.MakeNode("Transpose", {"B"}, {"Bt"}, "", "", Perm({1, 0}));
  builder.MakeNode("MatMul", {"At", "Bt"}, {"Y"});
  builder.MakeOutput("Y");
  builder_ns::GraphGraph graph(builder);
  onnx_light_cpu::FusedMatMulFusionPattern pattern;
  const auto match = pattern.Match(graph, builder.Nodes()[2]);
  ASSERT_EQ(match.pattern, &pattern) << match.ToString();
  const auto replacements = pattern.Apply(graph, match.nodes);
  ASSERT_EQ(replacements.size(), 1U);
  EXPECT_EQ(replacements[0].input(0), "A");
  EXPECT_EQ(replacements[0].input(1), "B");
  EXPECT_EQ(IntAttribute(replacements[0], "transA"), 1);
  EXPECT_EQ(IntAttribute(replacements[0], "transB"), 1);
}

TEST_F(FusedMatMulPatternTest, RejectsUnsafeTransposes) {
  struct Case {
    const char *name;
    std::vector<int64_t> perm;
    bool shared;
    bool output;
    TensorType type;
  };
  for (const Case &test : {Case{"batch_perm", {1, 0, 3, 2}, false, false, TensorType::kFloat},
                           Case{"head_perm", {0, 2, 1, 3}, false, false, TensorType::kFloat},
                           Case{"shared", {0, 1, 3, 2}, true, false, TensorType::kFloat},
                           Case{"graph_output", {0, 1, 3, 2}, false, true, TensorType::kFloat},
                           Case{"integer", {0, 1, 3, 2}, false, false, TensorType::kInt64}}) {
    SCOPED_TRACE(test.name);
    builder_ns::GraphBuilder builder(test.name, SchemaLookup());
    builder.SetOpsetVersion("", 23);
    builder.MakeInput("Q", test.type, SymShape({2, 2, 1, 8}));
    builder.MakeInput("K", test.type, SymShape({2, 2, 8, 8}));
    builder.MakeNode("Transpose", {"K"}, {"Kt"}, "", "", Perm(test.perm));
    builder.MakeNode("MatMul", {"Q", "Kt"}, {"Y"});
    builder.MakeOutput("Y");
    if (test.shared) {
      builder.MakeNode("Identity", {"Kt"}, {"other"});
      builder.MakeOutput("other");
    }
    if (test.output) {
      builder.MakeOutput("Kt");
    }
    builder_ns::GraphGraph graph(builder);
    onnx_light_cpu::FusedMatMulFusionPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
  }
}

TEST_F(FusedMatMulPatternTest, RejectsInconsistentApply) {
  builder_ns::GraphBuilder builder("g", SchemaLookup());
  builder.SetOpsetVersion("", 23);
  builder.MakeInput("A", TensorType::kFloat, SymShape({2, 3}));
  builder.MakeInput("B", TensorType::kFloat, SymShape({3, 4}));
  builder.MakeNode("MatMul", {"A", "B"}, {"Y"});
  builder.MakeOutput("Y");
  builder_ns::GraphGraph graph(builder);
  onnx_light_cpu::FusedMatMulFusionPattern pattern;
  EXPECT_EQ(pattern.Match(graph, builder.Nodes()[0]).pattern, nullptr);
  EXPECT_THROW((void)pattern.Apply(graph, {nullptr, nullptr, &builder.Nodes()[0]}),
               builder_ns::BuilderError);
}

} // namespace
