// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/com_microsoft/moe.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "onnx_light_cpu/gradient/com_microsoft/gradients.h"
#include "onnx_light_cpu/kernels/com_microsoft/matmul_nbits_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/moe_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/qmoe_kernel.h"
#include "onnx_light_cpu/kernels/register_kernels.h"
#include "onnx_light_cpu/patterns/com_microsoft/patterns.h"
#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"
#include "onnx_light_cpu/shapes/com_microsoft/shape_inference.h"

#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_core/gradient/gradient.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/quantization.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace builder_ns = ONNX_LIGHT_NAMESPACE::core::builder;
namespace grad_ns = ONNX_LIGHT_NAMESPACE::core::gradient;
namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace schema_ns = ONNX_LIGHT_NAMESPACE::core::schema;
namespace shapes_ns = ONNX_LIGHT_NAMESPACE::core::shapes;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using ONNX_LIGHT_NAMESPACE::FunctionProto;
using ONNX_LIGHT_NAMESPACE::GraphProto;
using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::Tensor;
using rt_ns::Tensors;
using sym_ns::SymDim;
using sym_ns::SymTensor;
using sym_ns::TensorType;

builder_ns::GraphBuilder::SchemaLookupFn SchemaLookup() {
  return [](const std::string &op_type) {
    return onnx_light_cpu::GetMicrosoftOpSchemasWithHistory(op_type, false);
  };
}

NodeProto MakeNode(const char *op_type, const char *left, const char *right, const char *output) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type(op_type);
  node.add_input(left);
  node.add_input(right);
  node.add_output(output);
  return node;
}

NodeProto MakeGroupQueryAttentionNode(int64_t num_heads = 4, int64_t kv_num_heads = 2,
                                      int64_t causal = 1, std::optional<float> scale = 0.5f) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("GroupQueryAttention");
  node.add_input("Q");
  node.add_input("K");
  node.add_input("V");
  node.add_input("");
  node.add_input("");
  node.add_input("seqlens_k");
  node.add_input("total_sequence_length");
  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "num_heads", num_heads);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "kv_num_heads", kv_num_heads);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "causal", causal);
  if (scale.has_value()) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "scale", *scale);
  }
  return node;
}

NodeProto MakeMatMulNBitsNode(bool bias = false, int64_t bits = 4) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("MatMulNBits");
  node.add_input("A");
  node.add_input("B");
  node.add_input("scales");
  if (bias) {
    node.add_input("");
    node.add_input("");
    node.add_input("bias");
  }

  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "K", int64_t{35});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "N", int64_t{3});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "bits", bits);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "block_size", int64_t{32});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "accuracy_level", int64_t{4});
  return node;
}

shapes_ns::PeakMemoryEstimate
EstimateShapeOnlyPeakMemory(const char *op_type,
                            const shapes_ns::ComputePeakMemoryNodeFn &estimator,
                            const std::vector<sym_ns::SymShape> &input_shapes) {
  // Global kernel registration can replace the shape-only memory estimator.
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type(op_type);
  return shapes_ns::ComputePeakMemory(estimator, sym_ns::Device::kCPU, node, input_shapes);
}

TEST(CustomOperatorSupport, GeluSchemaSymbolicShapeAndZeroScratch) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("Gelu");
  node.add_input("X");
  node.add_output("Y");
  const auto schemas = onnx_light_cpu::GetMicrosoftOpSchemasWithHistory("Gelu");
  ASSERT_EQ(schemas.size(), 1U);
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  for (const auto dtype :
       {TensorType::kFloat, TensorType::kDouble, TensorType::kFloat16, TensorType::kBfloat16}) {
    shapes_ns::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, dtype, {SymDim("tokens"), SymDim(128)}));
    onnx_light_cpu::ComputeShapeGelu(ctx, node);
    EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
    EXPECT_EQ(ctx.Get("Y").Dtype(), dtype);
    EXPECT_EQ(
        onnx_light_cpu::ComputePeakMemoryGelu(sym_ns::Device::kCPU, node, {ctx.Get("X").Shape()}),
        shapes_ns::PeakMemoryEstimate::Exact(int64_t{0}));
  }
  shapes_ns::ShapesContext invalid;
  invalid.Set("X", SymTensor(nullptr, TensorType::kInt32, {SymDim(2)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeGelu(invalid, node), std::invalid_argument);
  invalid.Set("X", SymTensor(nullptr, TensorType::kFloat, {SymDim(2)}));
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "approximate", std::string("tanh"));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeGelu(invalid, node), std::invalid_argument);
}

TEST(CustomOperatorSupport, QMoESymbolicShapeAndInvalidContracts) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("QMoE");
  for (const char *name : {"X", "router", "W1", "S1", "", "W2", "S2"}) {
    node.add_input(name);
  }
  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "expert_weight_bits", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "block_size", int64_t{32});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_type", std::string("swiglu"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "swiglu_fusion", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "k", int64_t{2});
  shapes_ns::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, {SymDim(1), SymDim("S"), SymDim(8)}));
  ctx.Set("router", SymTensor(nullptr, TensorType::kFloat, {SymDim("S"), SymDim(3)}));
  ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(10), SymDim(4)}));
  ctx.Set("S1", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(10), SymDim(1)}));
  ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(8), SymDim(3)}));
  ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(8), SymDim(1)}));
  onnx_light_cpu::ComputeShapeQMoE(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape().ToString(), ctx.Get("X").Shape().ToString());
  EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat);
  const auto schemas = onnx_light_cpu::GetMicrosoftOpSchemasWithHistory("QMoE");
  ASSERT_EQ(schemas.size(), 1U);
  const std::vector<sym_ns::SymShape> memory_shapes = {{SymDim(2), SymDim(8)},
                                                       {SymDim(2), SymDim(3)},
                                                       {SymDim(3), SymDim(10), SymDim(4)},
                                                       {SymDim(3), SymDim(10), SymDim(1)},
                                                       {},
                                                       {SymDim(3), SymDim(8), SymDim(3)},
                                                       {SymDim(3), SymDim(8), SymDim(1)}};
  EXPECT_GT(onnx_light_cpu::ComputePeakMemoryQMoE(sym_ns::Device::kCPU, node, memory_shapes)
                .worst_case.AsInt(),
            (3 * 10 * 8 + 3 * 8 * 5) * static_cast<int64_t>(sizeof(float)));
  auto empty_shapes = memory_shapes;
  empty_shapes[0] = sym_ns::SymShape{SymDim(int64_t{0}), SymDim(8)};
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryQMoE(sym_ns::Device::kCPU, node, empty_shapes),
            shapes_ns::PeakMemoryEstimate::Exact(int64_t{0}));
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryQMoE(
                sym_ns::Device::kCPU, node, {ctx.Get("X").Shape(), ctx.Get("router").Shape()}),
            shapes_ns::UnknownPeakMemory(onnx_light_cpu::kMicrosoftDomain, "QMoE"));
  ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(8), SymDim(2)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
  ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(8), SymDim(1)}));
  node.add_input("");
  node.add_input("");
  node.add_input("");
  node.add_input("");
  node.add_input("ZP");
  EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
}

TEST(CustomOperatorSupport, QMoESymbolicHiddenDimensionDefersAmbiguousLayout) {
  const auto make_node = [](bool with_bias) {
    NodeProto node;
    node.set_domain(onnx_light_cpu::kMicrosoftDomain);
    node.set_op_type("QMoE");
    for (const char *name : {"X", "router", "W1", "S1", with_bias ? "B1" : "", "W2", "S2"}) {
      node.add_input(name);
    }
    node.add_output("Y");
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "expert_weight_bits", int64_t{4});
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "block_size", int64_t{32});
    return node;
  };
  const auto populate = [](shapes_ns::ShapesContext &ctx, bool with_bias) {
    ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, {SymDim("T"), SymDim("H")}));
    ctx.Set("router", SymTensor(nullptr, TensorType::kFloat, {SymDim("T"), SymDim(3)}));
    ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(7), SymDim(3)}));
    ctx.Set("S1", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(7), SymDim(1)}));
    ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(5), SymDim(4)}));
    ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(5), SymDim(1)}));
    if (with_bias) {
      ctx.Set("B1", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(7)}));
    }
  };
  const auto has_constraint = [](const shapes_ns::ShapesContext &ctx, const std::string &left,
                                 const std::string &right) {
    return ctx.Constraints().count({left, right}) != 0 ||
           ctx.Constraints().count({right, left}) != 0;
  };

  shapes_ns::ShapesContext ambiguous;
  populate(ambiguous, false);
  onnx_light_cpu::ComputeShapeQMoE(ambiguous, make_node(false));
  EXPECT_EQ(ambiguous.Get("Y").Shape(), ambiguous.Get("X").Shape());
  EXPECT_FALSE(has_constraint(ambiguous, "H", "5"));
  EXPECT_FALSE(has_constraint(ambiguous, "H", "7"));

  shapes_ns::ShapesContext disambiguated;
  populate(disambiguated, true);
  onnx_light_cpu::ComputeShapeQMoE(disambiguated, make_node(true));
  EXPECT_EQ(disambiguated.Get("Y").Shape(), disambiguated.Get("X").Shape());
  EXPECT_TRUE(has_constraint(disambiguated, "H", "5"));
  EXPECT_FALSE(has_constraint(disambiguated, "H", "7"));
}

TEST(CustomOperatorSupport, QMoESplitExpertShapes) {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("QMoE");
  for (const char *name : {"X", "router", "W1", "S1", "", "W2", "S2", "", "W3", "S3"}) {
    node.add_input(name);
  }
  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "expert_weight_bits", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "block_size", int64_t{32});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_type", std::string("silu"));
  shapes_ns::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kFloat16, {SymDim("T"), SymDim(5)}));
  ctx.Set("router", SymTensor(nullptr, TensorType::kFloat16, {SymDim("T"), SymDim(3)}));
  ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(5), SymDim(4)}));
  ctx.Set("S1", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(5), SymDim(1)}));
  ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(7), SymDim(3)}));
  ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(7), SymDim(1)}));
  ctx.Set("W3", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(5), SymDim(4)}));
  ctx.Set("S3", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(5), SymDim(1)}));
  onnx_light_cpu::ComputeShapeQMoE(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape().ToString(), ctx.Get("X").Shape().ToString());
  EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat16);
  node.ref_input()[9] = "";
  EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
  node.ref_input()[8] = "";
  for (auto &attribute : node.ref_attribute()) {
    if (attribute.name() == "block_size") {
      attribute.set_i(0);
    }
  }
  ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(7), SymDim(3)}));
  ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(5), SymDim(4)}));
  ctx.Set("S1", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(7)}));
  ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(5)}));
  onnx_light_cpu::ComputeShapeQMoE(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat16);
}

TEST(CustomOperatorSupport, QMoESparseMixerGraphConstructionAfterGlobalCPURegistration) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  onnx_light_cpu::RegisterAllKernelsGlobal();
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("QMoE");
  for (const char *name : {"X", "router", "W1", "S1", "", "W2", "S2", "", "W3", "S3"}) {
    node.add_input(name);
  }
  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_type", std::string("silu"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "expert_weight_bits", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "k", int64_t{2});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "normalize_routing_weights", int64_t{0});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "swiglu_fusion", int64_t{0});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "use_sparse_mixer", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "block_size", int64_t{32});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "weights_prepacked", int64_t{0});
  for (const bool symbolic : {false, true}) {
    SCOPED_TRACE(symbolic);
    const auto tokens = symbolic ? SymDim("S") : SymDim(2);
    shapes_ns::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kFloat16, {SymDim(1), tokens, SymDim(64)}));
    ctx.Set("router", SymTensor(nullptr, TensorType::kFloat16, {tokens, SymDim(4)}));
    ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(4), SymDim(64), SymDim(48)}));
    ctx.Set("S1", SymTensor(nullptr, TensorType::kFloat16, {SymDim(4), SymDim(64), SymDim(3)}));
    ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(4), SymDim(96), SymDim(32)}));
    ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat16, {SymDim(4), SymDim(96), SymDim(2)}));
    ctx.Set("W3", SymTensor(nullptr, ctx.Get("W1").Dtype(), ctx.Get("W1").Shape()));
    ctx.Set("S3", SymTensor(nullptr, ctx.Get("S1").Dtype(), ctx.Get("S1").Shape()));
    onnx_light_cpu::ComputeShapeQMoE(ctx, node);
    EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
    EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat16);

    builder_ns::GraphBuilder builder("legacy_cuda_qmoe", SchemaLookup());
    builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
    for (const auto &name : node.input()) {
      if (!name.empty()) {
        const auto &input = ctx.Get(name);
        builder.MakeInput(name, input.Dtype(), input.Shape());
      }
    }
    builder.MakeNode("QMoE", {"X", "router", "W1", "S1", "", "W2", "S2", "", "W3", "S3"}, {"Y"},
                     onnx_light_cpu::kMicrosoftDomain, "legacy_cuda_qmoe", node.attribute());
    EXPECT_EQ(builder.GetShape("Y").Shape(), ctx.Get("X").Shape());
    EXPECT_EQ(builder.GetShape("Y").Dtype(), TensorType::kFloat16);

    const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
    EXPECT_THROW(onnx_light_cpu::QMoEKernel(node, context), std::invalid_argument);
    for (const auto &attribute : {"use_sparse_mixer", "k"}) {
      auto invalid = node;
      for (auto &value : invalid.ref_attribute()) {
        if (value.name() == attribute) {
          value.set_i(std::string(attribute) == "k" ? 1 : 2);
        }
      }
      EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, invalid), std::invalid_argument);
    }
  }
}

NodeProto MakeFP4QMoENode() {
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("QMoE");
  for (const char *name : {"X", "router", "W1", "S1", "B1", "W2", "S2", "B2", "", "", "", "", "",
                           "", "", "G1", "G2"}) {
    node.add_input(name);
  }
  node.add_output("Y");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "quant_type", std::string("fp4"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "expert_weight_bits", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "block_size", int64_t{32});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_type", std::string("swiglu"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "swiglu_fusion", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_alpha", 1.702f);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_beta", 1.0f);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "swiglu_limit", 7.0f);
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "k", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "normalize_routing_weights", int64_t{1});
  return node;
}

void PopulateFP4QMoE(shapes_ns::ShapesContext &ctx) {
  ctx.Set("X", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(1), SymDim("T"), SymDim(2880)}));
  ctx.Set("router", SymTensor(nullptr, TensorType::kBfloat16, {SymDim("T"), SymDim(32)}));
  ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(32), SymDim(2880), SymDim(2880)}));
  ctx.Set("S1",
          SymTensor(nullptr, TensorType::kFloat8e8m0, {SymDim(32), SymDim(5760), SymDim(90)}));
  ctx.Set("B1", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(32), SymDim(5760)}));
  ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(32), SymDim(2880), SymDim(1440)}));
  ctx.Set("S2",
          SymTensor(nullptr, TensorType::kFloat8e8m0, {SymDim(32), SymDim(2880), SymDim(90)}));
  ctx.Set("B2", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(32), SymDim(2880)}));
  ctx.Set("G1", SymTensor(nullptr, TensorType::kFloat, {SymDim(32)}));
  ctx.Set("G2", SymTensor(nullptr, TensorType::kFloat, {SymDim(32)}));
}

TEST(CustomOperatorSupport, QMoEFP4MetadataWithOptionalHolesAndGlobalScales) {
  auto node = MakeFP4QMoENode();
  ASSERT_EQ(node.input_size(), 17);
  for (int i = 8; i < 15; ++i) {
    ASSERT_TRUE(node.input(i).empty());
  }
  shapes_ns::ShapesContext ctx;
  PopulateFP4QMoE(ctx);
  onnx_light_cpu::ComputeShapeQMoE(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
  EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kBfloat16);

  // The canonical K-packed layout has the same logical block-scale shapes.
  ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(32), SymDim(5760), SymDim(1440)}));
  ctx.Set("X", SymTensor(nullptr, TensorType::kBfloat16, {SymDim("T"), SymDim(2880)}));
  node.ref_input()[4] = "";
  node.ref_input()[7] = "";
  auto &attributes = node.ref_attribute();
  attributes.erase(std::remove_if(attributes.begin(), attributes.end(),
                                  [](const auto &a) { return a.name() == "block_size"; }),
                   attributes.end());
  onnx_light_cpu::ComputeShapeQMoE(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
}

TEST(CustomOperatorSupport, QMoEFP4ValidatesAlignmentWithSymbolicHidden) {
  for (const bool output_major : {false, true}) {
    for (const int64_t hidden : {2880, 2878, 2879}) {
      SCOPED_TRACE(output_major);
      SCOPED_TRACE(hidden);
      shapes_ns::ShapesContext ctx;
      PopulateFP4QMoE(ctx);
      ctx.Set("X", SymTensor(nullptr, TensorType::kBfloat16, {SymDim("T"), SymDim("H")}));
      ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8,
                              {SymDim(32), SymDim(output_major ? 5760 : hidden),
                               SymDim(output_major ? (hidden + 1) / 2 : 2880)}));
      ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8,
                              {SymDim(32), SymDim(output_major ? hidden : 2880),
                               SymDim(output_major ? 1440 : (hidden + 1) / 2)}));
      ctx.Set("S2", SymTensor(nullptr, TensorType::kFloat8e8m0,
                              {SymDim(32), SymDim(hidden), SymDim(90)}));
      ctx.Set("B2", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(32), SymDim(hidden)}));
      if (hidden == 2880) {
        EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, MakeFP4QMoENode()));
        EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
      } else {
        EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, MakeFP4QMoENode()),
                     std::invalid_argument);
      }
    }
  }
}

TEST(CustomOperatorSupport, QMoEFP4RejectsMalformedContracts) {
  const auto reject_tensor = [](const char *name, TensorType type, sym_ns::SymShape shape) {
    SCOPED_TRACE(name);
    shapes_ns::ShapesContext ctx;
    PopulateFP4QMoE(ctx);
    ctx.Set(name, SymTensor(nullptr, type, shape));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, MakeFP4QMoENode()), std::invalid_argument);
  };
  for (const char *name : {"G1", "G2"}) {
    reject_tensor(name, TensorType::kBfloat16, {SymDim(32)});
    reject_tensor(name, TensorType::kFloat, {});
    reject_tensor(name, TensorType::kFloat, {SymDim(32), SymDim(1)});
    reject_tensor(name, TensorType::kFloat, {SymDim(31)});
  }
  reject_tensor("S1", TensorType::kFloat, {SymDim(32), SymDim(5760), SymDim(90)});
  reject_tensor("S2", TensorType::kFloat16, {SymDim(32), SymDim(2880), SymDim(90)});
  reject_tensor("S1", TensorType::kFloat8e8m0, {SymDim(32), SymDim(2880), SymDim(180)});
  reject_tensor("S2", TensorType::kFloat8e8m0, {SymDim(32), SymDim(2880), SymDim(89)});
  reject_tensor("S1", TensorType::kFloat8e8m0, {SymDim(31), SymDim(5760), SymDim(90)});
  reject_tensor("W1", TensorType::kUint8, {SymDim(32), SymDim(2880), SymDim(2879)});
  reject_tensor("W2", TensorType::kUint8, {SymDim(32), SymDim(2880), SymDim(1439)});
  reject_tensor("W1", TensorType::kFloat, {SymDim(32), SymDim(2880), SymDim(2880)});
  reject_tensor("B1", TensorType::kBfloat16, {SymDim(32), SymDim(2880)});
  reject_tensor("X", TensorType::kBfloat16, {SymDim("T"), SymDim(2879)});
  // All packing dimensions fit, but the intermediate size is not block-aligned.
  {
    shapes_ns::ShapesContext ctx;
    PopulateFP4QMoE(ctx);
    ctx.Set("W1", SymTensor(nullptr, TensorType::kUint8, {SymDim(32), SymDim(2880), SymDim(2878)}));
    ctx.Set("W2", SymTensor(nullptr, TensorType::kUint8, {SymDim(32), SymDim(2878), SymDim(1440)}));
    ctx.Set("S1",
            SymTensor(nullptr, TensorType::kFloat8e8m0, {SymDim(32), SymDim(5756), SymDim(90)}));
    ctx.Set("B1", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(32), SymDim(5756)}));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, MakeFP4QMoENode()), std::invalid_argument);
  }
  for (int slot : {3, 6, 15, 16}) {
    auto node = MakeFP4QMoENode();
    shapes_ns::ShapesContext ctx;
    PopulateFP4QMoE(ctx);
    node.ref_input()[slot] = "";
    EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
    node.ref_input()[slot] = "unknown";
    EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
  }
  for (const std::string quant_type : {"int", "nvfp4", "unknown"}) {
    auto node = MakeFP4QMoENode();
    shapes_ns::ShapesContext ctx;
    PopulateFP4QMoE(ctx);
    for (auto &attribute : node.ref_attribute()) {
      if (attribute.name() == "quant_type") {
        attribute.set_s(quant_type);
      }
    }
    EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
  }
  for (const auto &[name, value] :
       std::vector<std::pair<std::string, int64_t>>{{"expert_weight_bits", 8},
                                                    {"block_size", 16},
                                                    {"block_size", 0},
                                                    {"swiglu_fusion", 0}}) {
    auto node = MakeFP4QMoENode();
    shapes_ns::ShapesContext ctx;
    PopulateFP4QMoE(ctx);
    for (auto &attribute : node.ref_attribute()) {
      if (attribute.name() == name) {
        attribute.set_i(value);
      }
    }
    EXPECT_THROW(onnx_light_cpu::ComputeShapeQMoE(ctx, node), std::invalid_argument);
  }
}

TEST(CustomOperatorSupport, QMoEArityDiagnosticsReportActualCounts) {
  for (int scenario = 0; scenario < 5; ++scenario) {
    auto node = MakeFP4QMoENode();
    shapes_ns::ShapesContext ctx;
    PopulateFP4QMoE(ctx);
    std::string expected;
    if (scenario == 0) {
      node.ref_input().resize(6);
      expected = "input slots, got 6";
    } else if (scenario == 1) {
      node.add_input("");
      expected = "input slots, got 18";
    } else if (scenario == 2) {
      node.ref_output().clear();
      expected = "output slot, got 0";
    } else if (scenario == 3) {
      node.add_output("Z");
      expected = "output slot, got 2";
    } else {
      node.ref_output()[0] = "";
      expected = "non-empty output";
    }
    try {
      onnx_light_cpu::ComputeShapeQMoE(ctx, node);
      FAIL() << "Expected invalid QMoE arity";
    } catch (const std::invalid_argument &error) {
      EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
    }
  }
}

FunctionProto MakeMatMulNBitsGradient(const NodeProto &node) {
  grad_ns::GradRegistry gradients = grad_ns::DefaultGradRegistry();
  onnx_light_cpu::RegisterCustomOperatorGradients(gradients);
  std::vector<std::string> inputs = {"A", "B", "scales"};
  std::vector<std::string> xs = {"A"};
  if (node.input_size() > 5 && !node.input(5).empty()) {
    inputs.push_back("bias");
    xs.push_back("bias");
  }
  const std::vector<NodeProto> nodes = {node};
  const std::vector<std::string> zs;
  const std::vector<ONNX_LIGHT_NAMESPACE::TensorProto> initializers;
  return grad_ns::GradientOfNodes(nodes, inputs, initializers, xs, "Y", zs, gradients);
}

FunctionProto MakeGroupQueryAttentionGradient(const NodeProto &node) {
  grad_ns::GradRegistry gradients = grad_ns::DefaultGradRegistry();
  onnx_light_cpu::RegisterCustomOperatorGradients(gradients);
  const std::vector<NodeProto> nodes = {node};
  const std::vector<std::string> inputs = {"Q", "K", "V", "seqlens_k", "total_sequence_length"};
  const std::vector<std::string> xs = {"Q", "K", "V"};
  const std::vector<std::string> zs;
  const std::vector<ONNX_LIGHT_NAMESPACE::TensorProto> initializers;
  return grad_ns::GradientOfNodes(nodes, inputs, initializers, xs, "Y", zs, gradients);
}

// Gradient functions only declare the differentiated inputs and ``dy``; non-differentiated
// inputs such as MatMulNBits ``B`` must be declared explicitly to be bound by position.
GraphProto MakeGraph(const FunctionProto &function,
                     const std::vector<std::string> &extra_inputs = {}) {
  GraphProto graph;
  graph.set_name("group_query_attention_gradient");
  for (const std::string &input : function.input()) {
    graph.add_input()->set_name(input);
  }
  for (const std::string &input : extra_inputs) {
    graph.add_input()->set_name(input);
  }
  for (const NodeProto &node : function.node()) {
    graph.ref_node().push_back(node);
  }
  for (const std::string &output : function.output()) {
    graph.add_output()->set_name(output);
  }
  return graph;
}

// SubgraphSession binds inputs by formal position; reorder named feeds accordingly.
Tensors RunByName(rt_ns::SubgraphSession &session, const GraphProto &graph,
                  std::vector<std::pair<std::string, Tensor>> named, rt_ns::RuntimeContext &rt) {
  Tensors inputs;
  for (const auto &formal : graph.input()) {
    const auto found = std::find_if(named.begin(), named.end(), [&](const auto &input) {
      return input.first == formal.name();
    });
    if (found == named.end()) {
      break;
    }
    inputs.push_back(std::move(found->second));
  }
  EXPECT_EQ(inputs.size(), named.size());
  return session.Run(std::move(inputs), rt);
}

void RegisterExecutionKernels() {
  static const bool registered = [] {
    ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
    onnx_light_cpu::RegisterAllKernels();
    return true;
  }();
  (void)registered;
}

Tensors RunGradient(const NodeProto &node, Tensor query, Tensor key, Tensor value,
                    Tensor output_grad) {
  RegisterExecutionKernels();
  const FunctionProto gradient = MakeGroupQueryAttentionGradient(node);
  const GraphProto graph = MakeGraph(gradient);
  rt_ns::RuntimeContext rt(rt_ns::KernelContext(rt_ns::DefaultOpset(23)));
  rt_ns::SubgraphSession session(graph);
  Tensors outputs = RunByName(session, graph,
                              {{"Q", std::move(query)},
                               {"K", std::move(key)},
                               {"V", std::move(value)},
                               {"dy", std::move(output_grad)}},
                              rt);
  for (Tensor &output : outputs) {
    output = output.ToOwned();
  }
  return outputs;
}

float RunForwardObjective(const NodeProto &node, const std::vector<float> &query,
                          const std::vector<float> &key, const std::vector<float> &value,
                          const std::vector<float> &output_grad) {
  RegisterExecutionKernels();
  GraphProto graph;
  graph.set_name("group_query_attention_forward");
  for (const char *input : {"Q", "K", "V", "seqlens_k", "total_sequence_length"}) {
    graph.add_input()->set_name(input);
  }
  graph.ref_node().push_back(node);
  graph.add_output()->set_name("Y");

  rt_ns::RuntimeContext rt(rt_ns::KernelContext(rt_ns::DefaultOpset(23)));
  rt_ns::SubgraphSession session(graph);
  Tensors outputs = RunByName(session, graph,
                              {{"Q", Tensor::FromFloat({1, 2, 4}, query)},
                               {"K", Tensor::FromFloat({1, 2, 2}, key)},
                               {"V", Tensor::FromFloat({1, 2, 2}, value)},
                               {"seqlens_k", rt_ns::Tensor::FromInt32({1}, {1})},
                               {"total_sequence_length", rt_ns::Tensor::FromInt32({}, {2})}},
                              rt);
  const float *output = outputs[0].AsFloat();
  float objective = 0.0f;
  for (size_t i = 0; i < output_grad.size(); ++i) {
    objective += output[i] * output_grad[i];
  }
  return objective;
}

TEST(CustomOperatorSupport, ProvidesLightSchemas) {
  const auto all_schemas = onnx_light_cpu::GetMicrosoftOpSchemasWithHistory();
  ASSERT_EQ(all_schemas.size(), 16U);
  EXPECT_EQ(all_schemas[0].name(), "Attention");
  const std::vector schemas(all_schemas.begin() + 1, all_schemas.end());
  EXPECT_EQ(schemas[0].name(), "BiasGelu");
  EXPECT_EQ(schemas[1].name(), "CDist");
  EXPECT_EQ(schemas[2].name(), "CausalConvWithState");
  EXPECT_EQ(schemas[3].name(), "FusedMatMul");
  ASSERT_EQ(schemas[3].attributes().size(), 5U);
  EXPECT_EQ(schemas[4].name(), "GatherBlockQuantized");
  EXPECT_EQ(schemas[5].name(), "Gelu");
  EXPECT_EQ(schemas[6].name(), "GroupQueryAttention");
  ASSERT_EQ(schemas[6].inputs().size(), 12U);
  EXPECT_EQ(schemas[6].inputs()[11].name, "head_sink");
  EXPECT_EQ(schemas[6].inputs()[11].type, "T");
  EXPECT_EQ(schemas[7].name(), "LinearAttention");
  EXPECT_EQ(schemas[8].name(), "MatMulNBits");
  EXPECT_EQ(schemas[9].name(), "MoE");
  EXPECT_EQ(schemas[10].name(), "MultiHeadAttention");
  EXPECT_EQ(schemas[11].name(), "QMoE");
  EXPECT_EQ(schemas[12].name(), "RotaryEmbedding");
  EXPECT_EQ(schemas[13].name(), "SkipLayerNormalization");
  EXPECT_EQ(schemas[14].name(), "SkipSimplifiedLayerNormalization");
  ASSERT_EQ(schemas[11].inputs().size(), 17U);
  EXPECT_EQ(schemas[11].inputs()[14].name, "router_weights");
  EXPECT_EQ(schemas[11].inputs()[15].name, "fc1_global_scale");
  EXPECT_EQ(schemas[11].inputs()[16].name, "fc2_global_scale");
  EXPECT_EQ(schemas[2].inputs().size(), 4U);
  EXPECT_EQ(schemas[2].outputs().size(), 2U);
  EXPECT_EQ(schemas[9].inputs().size(), 8U);
  ASSERT_EQ(schemas[8].inputs().size(), 6U);
  EXPECT_EQ(schemas[8].inputs()[3].name, "zero_points");
  EXPECT_EQ(schemas[8].inputs()[4].name, "g_idx");
  EXPECT_EQ(schemas[8].inputs()[5].name, "bias");
  ASSERT_EQ(schemas[8].attributes().size(), 6U);
  const auto find_attribute = [&](const char *name) {
    return std::find_if(schemas[8].attributes().begin(), schemas[8].attributes().end(),
                        [&](const auto &attribute) { return attribute.name == name; });
  };
  EXPECT_TRUE(find_attribute("K")->required);
  EXPECT_TRUE(find_attribute("N")->required);
  EXPECT_TRUE(find_attribute("block_size")->required);
  EXPECT_EQ(std::get<int64_t>(find_attribute("bits")->default_value), 4);
  EXPECT_EQ(std::get<int64_t>(find_attribute("accuracy_level")->default_value), 0);
  EXPECT_EQ(std::get<int64_t>(find_attribute("weight_prepacked")->default_value), 0);
  for (const auto &schema : schemas) {
    EXPECT_EQ(schema.domain(), onnx_light_cpu::kMicrosoftDomain);
    EXPECT_EQ(schema.since_version(), 1);
    EXPECT_EQ(schema.node_determinism(),
              ONNX_LIGHT_NAMESPACE::core::schema::LightOpSchema::NodeDeterminism::Unknown);
  }
  const auto without_docs = onnx_light_cpu::GetMicrosoftOpSchemasWithHistory("CDist", false);
  ASSERT_EQ(without_docs.size(), 1U);
  EXPECT_TRUE(without_docs[0].doc().empty());
}

TEST(CustomOperatorSupport, ProvidesReadOnlyInventory) {
  const auto support = onnx_light_cpu::CollectOperatorSupport();
  struct Expected {
    const char *domain;
    const char *op_type;
    const char *fusion;
    bool has_gradient;
  };
  const std::vector<Expected> expected = {
      {"com.microsoft", "Attention", "", false},
      {"com.microsoft", "BiasGelu", "onnx_light_cpu::BiasGeluFusionPattern", true},
      {"com.microsoft", "CDist", "onnx_light_cpu::CDistFusionPattern", true},
      {"com.microsoft", "CausalConvWithState", "", false},
      {"com.microsoft", "FusedMatMul", "onnx_light_cpu::FusedMatMulFusionPattern", false},
      {"com.microsoft", "GatherBlockQuantized", "", false},
      {"com.microsoft", "Gelu", "", false},
      {"com.microsoft", "GroupQueryAttention", "onnx_light_cpu::GroupQueryAttentionFusionPattern",
       true},
      {"com.microsoft", "MultiHeadAttention", "", false},
      {"com.microsoft", "LinearAttention", "onnx_light_cpu::LinearAttentionFusionPattern", false},
      {"com.microsoft", "MatMulNBits", "onnx_light_cpu::MatMulNBitsBiasFusionPattern", true},
      {"com.microsoft", "MoE", "MicrosoftMoE", false},
      {"com.microsoft", "QMoE", "", false},
      {"com.microsoft", "RotaryEmbedding", "", false},
      {"ai.onnx", "RotaryEmbedding", "", false},
      {"ai.onnx", "SimplifiedLayerNormalization", "", false},
      {"com.microsoft", "SkipLayerNormalization", "", false},
      {"com.microsoft", "SkipSimplifiedLayerNormalization", "MicrosoftNormalizationCast", false}};
  ASSERT_EQ(support.size(), expected.size());
  for (const auto &entry : expected) {
    const auto actual = std::find_if(support.begin(), support.end(), [&](const auto &record) {
      return record.domain == entry.domain && record.op_type == entry.op_type;
    });
    ASSERT_NE(actual, support.end()) << entry.domain << ":" << entry.op_type;
    const auto name = actual->op_type == "Attention" ? "MicrosoftAttention" : entry.op_type;
    EXPECT_EQ(actual->shape_inference_function, std::string("onnx_light_cpu::ComputeShape") + name);
    EXPECT_EQ(actual->peak_memory_function,
              std::string("onnx_light_cpu::ComputePeakMemory") + name);
    const std::vector<std::string> fusions =
        entry.fusion[0] ? std::vector<std::string>{entry.fusion} : std::vector<std::string>{};
    EXPECT_EQ(actual->fusion_patterns, fusions);
    EXPECT_EQ(actual->has_gradient, entry.has_gradient);
    if (actual->op_type == "SkipSimplifiedLayerNormalization" || actual->op_type == "MoE") {
      onnx_light_cpu::RegisterCustomOperatorPatterns();
      const auto names = builder_ns::RegisteredPatternNames();
      ASSERT_EQ(actual->fusion_patterns.size(), 1U);
      EXPECT_NE(std::find(names.begin(), names.end(), actual->fusion_patterns[0]), names.end());
    }
  }
}

TEST(CustomOperatorSupport, InfersCausalConvSymbolicStateAndConstraints) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kFloat16, {SymDim("B"), SymDim("C"), SymDim("S")}));
  ctx.Set("W", SymTensor(nullptr, TensorType::kFloat16, {SymDim("WC"), SymDim(1), SymDim("K")}));
  ctx.Set("bias", SymTensor(nullptr, TensorType::kFloat16, {SymDim("BC")}));
  ctx.Set("past",
          SymTensor(nullptr, TensorType::kFloat16, {SymDim("PB"), SymDim("PC"), SymDim("P")}));
  NodeProto node = MakeNode("CausalConvWithState", "X", "W", "Y");
  node.add_input("bias");
  node.add_input("past");
  node.add_output("state");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "dilation", int64_t{2});
  onnx_light_cpu::ComputeShapeCausalConvWithState(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
  EXPECT_EQ(ctx.Get("state").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim("C"), SymDim("(K-1)*2")}));
  EXPECT_EQ(ctx.Get("state").Dtype(), TensorType::kFloat16);
  EXPECT_EQ(ctx.Constraints().size(), 5U);
  EXPECT_EQ(ctx.Constraints().count({"(K-1)*2", "P"}), 1U);
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryCausalConvWithState(
                sym_ns::Device::kCPU, node, {ctx.Get("X").Shape(), ctx.Get("W").Shape()}),
            shapes_ns::PeakMemoryEstimate::Exact(int64_t{0}));
}

TEST(CustomOperatorSupport, InfersHigherRankChannelsLastCausalConvWithSchema) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  shapes_ns::ShapesContext ctx;
  ctx.Set("X", SymTensor(nullptr, TensorType::kBfloat16,
                         {SymDim("B"), SymDim("S"), SymDim("H"), SymDim(4)}));
  ctx.Set("W", SymTensor(nullptr, TensorType::kBfloat16, {SymDim("C"), SymDim(1), SymDim(3)}));
  NodeProto node = MakeNode("CausalConvWithState", "X", "W", "Y");
  node.add_output("state");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "channels_last", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "dilation", int64_t{3});
  const auto schemas = onnx_light_cpu::GetMicrosoftOpSchemasWithHistory("CausalConvWithState");
  ASSERT_EQ(schemas.size(), 1U);
  const std::vector<std::optional<schema_ns::SchemaInputValue>> inputs = {
      schema_ns::SchemaInputValue(ctx.Get("X")), schema_ns::SchemaInputValue(ctx.Get("W"))};
  schemas[0].Verify(node, &inputs);
  ctx.ComputeShapeNode(node);
  EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("X").Shape());
  EXPECT_EQ(ctx.Get("state").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim(6), SymDim("H"), SymDim(4)}));
  EXPECT_EQ(ctx.Constraints().size(), 1U);
  EXPECT_EQ(ctx.Constraints().count({"(H)*(4)", "C"}), 1U);
  ctx.Set("X", SymTensor(nullptr, TensorType::kBfloat16,
                         {SymDim("B"), SymDim("S"), SymDim(2), SymDim(4)}));
  ctx.Set("W", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(7), SymDim(1), SymDim(3)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeCausalConvWithState(ctx, node), std::invalid_argument);
  ctx.Set("W", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(8), SymDim(1), SymDim(3)}));
  EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeCausalConvWithState(ctx, node));
}

TEST(CustomOperatorSupport, RejectsIncompatibleCausalConvPastState) {
  for (const auto &shape : {sym_ns::SymShape({3, 4, 4}), sym_ns::SymShape({2, 5, 4}),
                            sym_ns::SymShape({2, 4, 2}), sym_ns::SymShape({2, 4})}) {
    shapes_ns::ShapesContext ctx;
    ctx.Set("X", SymTensor(nullptr, TensorType::kFloat, {2, 4, 7}));
    ctx.Set("W", SymTensor(nullptr, TensorType::kFloat, {4, 1, 3}));
    ctx.Set("past", SymTensor(nullptr, TensorType::kFloat, shape));
    NodeProto node = MakeNode("CausalConvWithState", "X", "W", "Y");
    node.add_input("");
    node.add_input("past");
    node.add_output("state");
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "dilation", int64_t{2});
    EXPECT_THROW(onnx_light_cpu::ComputeShapeCausalConvWithState(ctx, node), std::invalid_argument);
  }
}

struct MoEMetadata {
  shapes_ns::ShapesContext shapes;
  NodeProto node;

  MoEMetadata(const std::string &activation = "swiglu", int64_t fusion = 0, bool bias = false,
              TensorType dtype = TensorType::kFloat, sym_ns::SymShape input_shape = {6, 8},
              bool symbolic = false) {
    const SymDim experts = symbolic ? SymDim("E") : SymDim(2);
    const SymDim hidden = input_shape[input_shape.Rank() - 1];
    const SymDim intermediate = symbolic ? SymDim("I") : SymDim(4);
    const bool fused = (activation == "swiglu" || activation == "geglu") && fusion != 0;
    const SymDim width = fused ? (symbolic ? SymDim("2*(I)") : SymDim(8)) : intermediate;
    shapes.Set("X", SymTensor(nullptr, dtype, input_shape));
    shapes.Set("router", SymTensor(nullptr, dtype, {symbolic ? SymDim("T") : SymDim(6), experts}));
    shapes.Set("fc1", SymTensor(nullptr, dtype, {experts, width, hidden}));
    shapes.Set("fc2", SymTensor(nullptr, dtype, {experts, hidden, intermediate}));
    shapes.Set("bias1", SymTensor(nullptr, dtype, {experts, width}));
    shapes.Set("bias2", SymTensor(nullptr, dtype, {experts, hidden}));
    shapes.Set("fc3", SymTensor(nullptr, dtype, {experts, intermediate, hidden}));
    shapes.Set("bias3", SymTensor(nullptr, dtype, {experts, intermediate}));
    node.set_domain(onnx_light_cpu::kMicrosoftDomain);
    node.set_op_type("MoE");
    for (const char *name : {"X", "router", "fc1", bias ? "bias1" : "", "fc2"}) {
      node.add_input(name);
    }
    if (activation == "swiglu" && fusion == 0) {
      node.add_input(bias ? "bias2" : "");
      node.add_input("fc3");
      if (bias) {
        node.add_input("bias3");
      }
    } else if (bias) {
      node.add_input("bias2");
    }
    node.add_output("Y");
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_type", activation);
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "swiglu_fusion", fusion);
  }
};

TEST(CustomOperatorSupport, RegisteredMoEInfersGatedLayoutsWithoutOutputAnnotations) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  const auto &infer = shapes_ns::DispatchTable().at("com.microsoft:MoE");
  for (const auto dtype : {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16}) {
    for (const auto &activation :
         {"relu", "gelu", "silu", "identity", "relu2", "swiglu", "geglu"}) {
      for (const int64_t fusion : {0, 1, 2}) {
        if ((std::string(activation) == "geglu" && fusion == 0) ||
            (std::string(activation) != "swiglu" && std::string(activation) != "geglu" &&
             fusion != 0)) {
          continue;
        }
        for (const bool bias : {false, true}) {
          for (const auto &input_shape :
               {sym_ns::SymShape({6, 8}), sym_ns::SymShape({2, 3, 8}),
                sym_ns::SymShape({SymDim("T"), SymDim("H")}),
                sym_ns::SymShape({SymDim("B"), SymDim("S"), SymDim("H")})}) {
            SCOPED_TRACE(::testing::Message()
                         << activation << " fusion=" << fusion << " bias=" << bias
                         << " dtype=" << static_cast<int>(dtype) << " rank=" << input_shape.Rank());
            MoEMetadata test(activation, fusion, bias, dtype, input_shape, !input_shape[0].IsInt());
            ASSERT_FALSE(test.shapes.Has("Y"));
            infer(test.shapes, test.node);
            EXPECT_EQ(test.shapes.Get("Y").Dtype(), dtype);
            EXPECT_EQ(test.shapes.Get("Y").Shape(), input_shape);
          }
        }
      }
    }
  }
  for (const int slots : {7, 8}) {
    MoEMetadata test;
    test.node.ref_input().resize(slots);
    infer(test.shapes, test.node);
    EXPECT_EQ(test.shapes.Get("Y").Shape(), sym_ns::SymShape({6, 8}));
  }
  for (int biases = 0; biases < 8; ++biases) {
    MoEMetadata test;
    test.node.ref_input().resize(8);
    test.node.ref_input()[3] = biases & 1 ? "bias1" : "";
    test.node.ref_input()[5] = biases & 2 ? "bias2" : "";
    test.node.ref_input()[7] = biases & 4 ? "bias3" : "";
    infer(test.shapes, test.node);
    EXPECT_EQ(test.shapes.Get("Y").Shape(), sym_ns::SymShape({6, 8}));
  }
  for (const int slots : {5, 6, 7, 8}) {
    MoEMetadata test("relu");
    test.node.ref_input().resize(slots);
    infer(test.shapes, test.node);
    EXPECT_EQ(test.shapes.Get("Y").Shape(), sym_ns::SymShape({6, 8}));
  }
  MoEMetadata mixtral("silu");
  mixtral.node.add_input("");
  mixtral.node.add_input("fc3");
  infer(mixtral.shapes, mixtral.node);
  EXPECT_EQ(mixtral.shapes.Get("Y").Shape(), sym_ns::SymShape({6, 8}));

  MoEMetadata split;
  builder_ns::GraphBuilder builder("split_moe", SchemaLookup());
  builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
  for (const auto &name : split.node.input()) {
    if (!name.empty()) {
      builder.MakeInput(name, TensorType::kFloat, split.shapes.Get(name).Shape());
    }
  }
  builder.MakeNode("MoE", {"X", "router", "fc1", "", "fc2", "", "fc3"}, {"Y"},
                   onnx_light_cpu::kMicrosoftDomain, "split_moe", split.node.attribute());
  EXPECT_EQ(builder.GetShape("Y").Dtype(), TensorType::kFloat);
  EXPECT_EQ(builder.GetShape("Y").Shape(), sym_ns::SymShape({6, 8}));
}

TEST(CustomOperatorSupport, MoERejectsIncompatibleFC3AndBiasMetadata) {
  for (const auto &shape : {sym_ns::SymShape({2, 4}), sym_ns::SymShape({3, 4, 8}),
                            sym_ns::SymShape({2, 5, 8}), sym_ns::SymShape({2, 4, 9})}) {
    MoEMetadata test;
    test.shapes.Set("fc3", SymTensor(nullptr, TensorType::kFloat, shape));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
  for (const auto &shape :
       {sym_ns::SymShape({4}), sym_ns::SymShape({3, 4}), sym_ns::SymShape({2, 5})}) {
    MoEMetadata test("swiglu", 0, true);
    test.shapes.Set("bias3", SymTensor(nullptr, TensorType::kFloat, shape));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
  for (const char *name : {"X", "router", "fc1", "fc2", "fc3", "bias1", "bias2", "bias3"}) {
    MoEMetadata test("swiglu", 0, true);
    const auto shape = test.shapes.Get(name).Shape();
    test.shapes.Set(name, SymTensor(nullptr, TensorType::kFloat16, shape));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
  for (const int slot : {3, 5, 6, 7}) {
    MoEMetadata test("swiglu", 0, true);
    test.node.ref_input()[slot] = "missing";
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
  for (const int64_t fusion : {1, 2}) {
    for (const char *name : {"fc1", "bias1"}) {
      MoEMetadata test("swiglu", fusion, true);
      test.shapes.Set(name, SymTensor(nullptr, TensorType::kFloat,
                                      name == std::string("fc1") ? sym_ns::SymShape({2, 4, 8})
                                                                 : sym_ns::SymShape({2, 4})));
      EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
    }
  }
}

TEST(CustomOperatorSupport, MoEValidatesActivationFusionAndRoutingContracts) {
  for (const auto &activation :
       {"relu", "gelu", "silu", "identity", "relu2", "swiglu", "geglu", "unknown"}) {
    for (const int64_t fusion : {-1, 0, 1, 2, 3}) {
      for (const bool fc3 : {false, true}) {
        for (const bool bias3 : {false, true}) {
          MoEMetadata test(activation, fusion);
          test.node.ref_input().resize(8);
          test.node.ref_input()[6] = fc3 ? "fc3" : "";
          test.node.ref_input()[7] = bias3 ? "bias3" : "";
          const std::string name = activation;
          const bool valid = fusion >= 0 && fusion <= 2 && name != "unknown" && (!bias3 || fc3) &&
                             (name == "swiglu"  ? (fusion == 0 ? fc3 : !fc3)
                              : name == "geglu" ? fusion != 0 && !fc3
                                                : fusion == 0);
          SCOPED_TRACE(::testing::Message() << activation << " fusion=" << fusion << " fc3=" << fc3
                                            << " bias3=" << bias3);
          if (valid) {
            EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node));
          } else {
            EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node),
                         std::invalid_argument);
          }
        }
      }
    }
  }
  for (const char *attribute : {"k", "normalize_routing_weights", "use_sparse_mixer",
                                "topk_tie_break_low", "router_probs_are_logits"}) {
    for (const int64_t value : {-1, 0, 1, 2, 3}) {
      MoEMetadata test("relu");
      ONNX_LIGHT_NAMESPACE::AddAttribute(test.node, attribute, value);
      if ((std::string(attribute) == "k"                  ? value >= 1 && value <= 2
           : std::string(attribute) == "use_sparse_mixer" ? value == 0
                                                          : value == 0 || value == 1)) {
        EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node));
      } else {
        EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node),
                     std::invalid_argument);
      }
    }
    MoEMetadata wrong_type("relu");
    ONNX_LIGHT_NAMESPACE::AddAttribute(wrong_type.node, attribute, 1.0f);
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(wrong_type.shapes, wrong_type.node),
                 std::invalid_argument);
  }
  MoEMetadata sparse("relu");
  ONNX_LIGHT_NAMESPACE::AddAttribute(sparse.node, "use_sparse_mixer", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(sparse.node, "k", int64_t{2});
  EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMoE(sparse.shapes, sparse.node));
  for (const char *attribute : {"activation_type", "swiglu_fusion", "activation_alpha",
                                "activation_beta", "swiglu_limit"}) {
    MoEMetadata test;
    test.node.ref_attribute().clear();
    ONNX_LIGHT_NAMESPACE::AddAttribute(test.node, attribute, int64_t{1});
    if (std::string(attribute) == "swiglu_fusion") {
      test.node.ref_attribute().clear();
      ONNX_LIGHT_NAMESPACE::AddAttribute(test.node, attribute, 1.0f);
    }
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
  for (const auto &shape :
       {sym_ns::SymShape({5, 2}), sym_ns::SymShape({6, int64_t{0}}), sym_ns::SymShape({6, 2, 1})}) {
    MoEMetadata test;
    test.shapes.Set("router", SymTensor(nullptr, TensorType::kFloat, shape));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
}

TEST(CustomOperatorSupport, MoEReportsInputAndOutputAritySeparately) {
  const auto expect_error = [](MoEMetadata &test, const std::string &message) {
    try {
      onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node);
      FAIL() << "Expected invalid arity";
    } catch (const std::invalid_argument &error) {
      EXPECT_EQ(error.what(), message);
    }
  };
  for (const int count : {0, 4, 9}) {
    MoEMetadata test;
    test.node.ref_input().resize(count);
    expect_error(test, "ComputeShapeMoE: expected five to eight input slots, got " +
                           std::to_string(count) + ".");
  }
  for (const int count : {0, 2}) {
    MoEMetadata test;
    test.node.ref_output().resize(count);
    expect_error(test, "ComputeShapeMoE: expected one output, got " + std::to_string(count) + ".");
  }
  MoEMetadata empty_output;
  empty_output.node.ref_output()[0].clear();
  expect_error(empty_output, "ComputeShapeMoE: output name must not be empty.");
  for (const int slot : {0, 1, 2, 4}) {
    MoEMetadata test;
    test.node.ref_input()[slot].clear();
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node), std::invalid_argument);
  }
}

TEST(CustomOperatorSupport, MoEShapeSupportDoesNotEnableUnsupportedCPUExecution) {
  const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
  for (const auto &activation : {"swiglu", "geglu", "relu2"}) {
    for (const int64_t fusion : {0, 1, 2}) {
      if ((std::string(activation) == "geglu" && fusion == 0) ||
          (std::string(activation) == "relu2" && fusion != 0)) {
        continue;
      }
      MoEMetadata test(activation, fusion);
      EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMoE(test.shapes, test.node));
      if (std::string(activation) == "swiglu" && fusion == 1) {
        EXPECT_NO_THROW(onnx_light_cpu::MoEKernel(test.node, context));
      } else {
        EXPECT_THROW(onnx_light_cpu::MoEKernel(test.node, context), std::invalid_argument);
      }
    }
  }
  MoEMetadata sparse("relu");
  ONNX_LIGHT_NAMESPACE::AddAttribute(sparse.node, "use_sparse_mixer", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(sparse.node, "k", int64_t{2});
  EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMoE(sparse.shapes, sparse.node));
  EXPECT_THROW(onnx_light_cpu::MoEKernel(sparse.node, context), std::invalid_argument);

  MoEMetadata split("silu");
  split.node.add_input("");
  split.node.add_input("fc3");
  EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMoE(split.shapes, split.node));
  onnx_light_cpu::MoEKernel kernel(split.node, context);
  rt_ns::RuntimeContext runtime(context);
  EXPECT_THROW(kernel.Run(runtime), std::invalid_argument);
}

TEST(CustomOperatorSupport, InfersMoESymbolicShapeAndRejectsMismatch) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("input", SymTensor(nullptr, TensorType::kFloat16,
                             {SymDim("batch"), SymDim("sequence"), SymDim(8)}));
  ctx.Set("router", SymTensor(nullptr, TensorType::kFloat16, {SymDim("tokens"), SymDim(3)}));
  ctx.Set("fc1", SymTensor(nullptr, TensorType::kFloat16, {SymDim(3), SymDim(10), SymDim(8)}));
  ctx.Set("fc2", SymTensor(nullptr, TensorType::kFloat16, {SymDim(3), SymDim(8), SymDim(5)}));
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("MoE");
  for (const char *name : {"input", "router", "fc1", "", "fc2", "", "", ""}) {
    node.add_input(name);
  }
  node.add_output("output");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "activation_type", std::string("swiglu"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "swiglu_fusion", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "k", int64_t{2});
  onnx_light_cpu::ComputeShapeMoE(ctx, node);
  EXPECT_EQ(ctx.Get("output").Shape(), ctx.Get("input").Shape());
  EXPECT_EQ(ctx.Get("output").Dtype(), TensorType::kFloat16);
  EXPECT_EQ(ctx.Constraints().size(), 1U);
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryMoE(sym_ns::Device::kCPU, node,
                                                 {ctx.Get("input").Shape(),
                                                  ctx.Get("router").Shape(),
                                                  ctx.Get("fc1").Shape(),
                                                  {},
                                                  ctx.Get("fc2").Shape()}),
            shapes_ns::UnknownPeakMemory(onnx_light_cpu::kMicrosoftDomain, "MoE"));
  EXPECT_EQ(
      onnx_light_cpu::ComputePeakMemoryMoE(sym_ns::Device::kCPU, node,
                                           {ctx.Get("input").Shape(), ctx.Get("router").Shape(),
                                            ctx.Get("fc1").Shape(), ctx.Get("fc2").Shape()}),
      shapes_ns::UnknownPeakMemory(onnx_light_cpu::kMicrosoftDomain, "MoE"));
  const sym_ns::SymShape router_shape{SymDim(8), SymDim(3)};
  const sym_ns::SymShape fc1_shape{SymDim(3), SymDim(10), SymDim(8)};
  const sym_ns::SymShape fc2_shape{SymDim(3), SymDim(8), SymDim(5)};
  const std::int64_t expected_scratch =
      8 * 3 * static_cast<std::int64_t>(sizeof(ml_cpu_compute::MoERoute)) +
      8 * (3 + 10 + 5 + 2 * 8) * static_cast<std::int64_t>(sizeof(float));
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryMoE(
                sym_ns::Device::kCPU, node,
                {sym_ns::SymShape{SymDim(8), SymDim(8)}, router_shape, fc1_shape, {}, fc2_shape}),
            shapes_ns::PeakMemoryEstimate(expected_scratch));
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryMoE(sym_ns::Device::kCPU, node,
                                                 {sym_ns::SymShape{SymDim(2), SymDim(4), SymDim(8)},
                                                  router_shape,
                                                  fc1_shape,
                                                  {},
                                                  fc2_shape}),
            shapes_ns::PeakMemoryEstimate(expected_scratch));
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryMoE(sym_ns::Device::kCPU, node,
                                                 {sym_ns::SymShape{SymDim(int64_t{0}), SymDim(8)},
                                                  sym_ns::SymShape{SymDim(int64_t{0}), SymDim(3)},
                                                  fc1_shape,
                                                  {},
                                                  fc2_shape}),
            shapes_ns::PeakMemoryEstimate(int64_t{0}));

  shapes_ns::ShapesContext qwen35;
  qwen35.Set("input", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(1), SymDim(2048)}));
  qwen35.Set("router", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(1), SymDim(256)}));
  qwen35.Set("fc1",
             SymTensor(nullptr, TensorType::kBfloat16, {SymDim(256), SymDim(1024), SymDim(2048)}));
  qwen35.Set("fc2",
             SymTensor(nullptr, TensorType::kBfloat16, {SymDim(256), SymDim(2048), SymDim(512)}));
  NodeProto qwen35_node;
  qwen35_node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  qwen35_node.set_op_type("MoE");
  for (const char *name : {"input", "router", "fc1", "", "fc2", "", "", ""}) {
    qwen35_node.add_input(name);
  }
  qwen35_node.add_output("output");
  ONNX_LIGHT_NAMESPACE::AddAttribute(qwen35_node, "activation_type", std::string("swiglu"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(qwen35_node, "swiglu_fusion", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(qwen35_node, "normalize_routing_weights", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(qwen35_node, "k", int64_t{8});
  onnx_light_cpu::ComputeShapeMoE(qwen35, qwen35_node);
  EXPECT_EQ(qwen35.Get("output").Shape(), qwen35.Get("input").Shape());
  EXPECT_EQ(qwen35.Get("output").Dtype(), TensorType::kBfloat16);

  shapes_ns::ShapesContext invalid;
  invalid.Set("input", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(8)}));
  invalid.Set("router", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(3)}));
  invalid.Set("fc1", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(9), SymDim(8)}));
  invalid.Set("fc2", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(8), SymDim(5)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(invalid, node), std::invalid_argument);
}

TEST(CustomOperatorSupport, MoEUsesRuntimeAllocatorForAllStorage) {
  rt_ns::SimpleRawBufferAllocator allocator(3);
  const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1),
                                     &allocator};
  NodeProto node;
  const onnx_light_cpu::MoEKernel kernel(node, context);
  const Tensor input = Tensor::FromFloat({1, 1}, {2.0f});
  const Tensor router = Tensor::FromFloat({1, 1}, {0.0f});
  const Tensor fc1 = Tensor::FromFloat({1, 1, 1}, {3.0f});
  const Tensor fc2 = Tensor::FromFloat({1, 1, 1}, {4.0f});
  const ml_cpu_compute::MoEAttributes attributes;
  const ml_cpu_compute::MoEScratchSize scratch_size = ml_cpu_compute::ComputeMoEScratchSize(
      1, 1, 1, 1, ml_cpu_compute::MoEDataType::kFloat32, attributes);
  const std::size_t expected_peak = sizeof(float) +
                                    scratch_size.route_count * sizeof(ml_cpu_compute::MoERoute) +
                                    scratch_size.value_count * sizeof(float);

  {
    const Tensor output = kernel(input, router, fc1, nullptr, fc2, nullptr);
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float *>(output.bytes()), 24.0f);
    EXPECT_EQ(allocator.allocated_count(), 1U);
    EXPECT_EQ(allocator.PeakAllocatedSize(), expected_peak);
  }
  EXPECT_EQ(allocator.allocated_count(), 0U);
}

TEST(CustomOperatorSupport, MoEExplicitTieBreakModePreservesNearTieSoftmaxOrder) {
  NodeProto base;
  base.set_domain(onnx_light_cpu::kMicrosoftDomain);
  base.set_op_type("MoE");
  for (const char *name : {"input", "router", "fc1", "", "fc2"}) {
    base.add_input(name);
  }
  base.add_output("output");
  ONNX_LIGHT_NAMESPACE::AddAttribute(base, "activation_type", std::string("identity"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(base, "normalize_routing_weights", int64_t{1});
  const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
  const Tensor input = Tensor::FromFloat({1, 1}, {1});
  const Tensor router =
      Tensor::FromFloat({1, 3}, {-5.960464477539063e-08F, 0, -0.017000000923871994F});
  const Tensor fc1 = Tensor::FromFloat({3, 1, 1}, {1, 2, 3});
  const Tensor fc2 = Tensor::FromFloat({3, 1, 1}, {1, 1, 1});
  for (const int64_t mode : {-1, 0, 1, 2}) {
    auto node = base;
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "topk_tie_break_low", mode);
    shapes_ns::ShapesContext shapes;
    shapes.Set("input", SymTensor(nullptr, TensorType::kFloat, {1, 1}));
    shapes.Set("router", SymTensor(nullptr, TensorType::kFloat, {1, 3}));
    shapes.Set("fc1", SymTensor(nullptr, TensorType::kFloat, {3, 1, 1}));
    shapes.Set("fc2", SymTensor(nullptr, TensorType::kFloat, {3, 1, 1}));
    if (mode != 0 && mode != 1) {
      EXPECT_THROW(onnx_light_cpu::MoEKernel(node, context), std::invalid_argument);
      EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(shapes, node), std::invalid_argument);
    } else {
      onnx_light_cpu::ComputeShapeMoE(shapes, node);
      const onnx_light_cpu::MoEKernel kernel(node, context);
      const Tensor output = kernel(input, router, fc1, nullptr, fc2, nullptr);
      EXPECT_FLOAT_EQ(output.AsFloat()[0], mode == 1 ? 1.0F : 2.0F);
    }
  }
  const onnx_light_cpu::MoEKernel original(base, context);
  EXPECT_FLOAT_EQ(original(input, router, fc1, nullptr, fc2, nullptr).AsFloat()[0], 2.0F);
}

TEST(CustomOperatorSupport, MoEValidatesProbabilityInputModeAndPreservesLogitsDefault) {
  NodeProto base;
  base.set_domain(onnx_light_cpu::kMicrosoftDomain);
  base.set_op_type("MoE");
  for (const char *name : {"input", "router", "fc1", "", "fc2"}) {
    base.add_input(name);
  }
  base.add_output("output");
  ONNX_LIGHT_NAMESPACE::AddAttribute(base, "activation_type", std::string("identity"));
  ONNX_LIGHT_NAMESPACE::AddAttribute(base, "k", int64_t{2});
  const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
  const Tensor input = Tensor::FromFloat({1, 1}, {1});
  const Tensor router = Tensor::FromFloat({1, 2}, {0.125F, 0.375F});
  const Tensor fc1 = Tensor::FromFloat({2, 1, 1}, {1, 3});
  const Tensor fc2 = Tensor::FromFloat({2, 1, 1}, {1, 1});
  const float logits_output = 1.0F + 2.0F / (1.0F + std::exp(-0.25F));
  for (const int64_t mode : {-1, 0, 1, 2}) {
    auto node = base;
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "router_probs_are_logits", mode);
    shapes_ns::ShapesContext shapes;
    shapes.Set("input", SymTensor(nullptr, TensorType::kFloat, {1, 1}));
    shapes.Set("router", SymTensor(nullptr, TensorType::kFloat, {1, 2}));
    shapes.Set("fc1", SymTensor(nullptr, TensorType::kFloat, {2, 1, 1}));
    shapes.Set("fc2", SymTensor(nullptr, TensorType::kFloat, {2, 1, 1}));
    if (mode != 0 && mode != 1) {
      EXPECT_THROW(onnx_light_cpu::MoEKernel(node, context), std::invalid_argument);
      EXPECT_THROW(onnx_light_cpu::ComputeShapeMoE(shapes, node), std::invalid_argument);
    } else {
      onnx_light_cpu::ComputeShapeMoE(shapes, node);
      const onnx_light_cpu::MoEKernel kernel(node, context);
      const Tensor output = kernel(input, router, fc1, nullptr, fc2, nullptr);
      EXPECT_FLOAT_EQ(output.AsFloat()[0], mode == 0 ? 1.25F : logits_output);
    }
  }
  const onnx_light_cpu::MoEKernel original(base, context);
  EXPECT_FLOAT_EQ(original(input, router, fc1, nullptr, fc2, nullptr).AsFloat()[0], logits_output);
}

TEST(CustomOperatorSupport, InfersCDistShapeAndConstraint) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim("M"), SymDim("N")}));
  ctx.Set("B", SymTensor(nullptr, TensorType::kFloat, {SymDim("K"), SymDim("FEATURES")}));
  const NodeProto node = MakeNode("CDist", "A", "B", "C");
  onnx_light_cpu::ComputeShapeCDist(ctx, node);
  ASSERT_TRUE(ctx.Has("C"));
  EXPECT_EQ(ctx.Get("C").Shape().Rank(), 2U);
  EXPECT_EQ(ctx.Get("C").Shape()[0], SymDim("M"));
  EXPECT_EQ(ctx.Get("C").Shape()[1], SymDim("K"));
  EXPECT_EQ(ctx.Constraints().size(), 1U);
}

TEST(CustomOperatorSupport, InfersBiasGeluShapeAndRejectsWrongBias) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(3)}));
  ctx.Set("B", SymTensor(nullptr, TensorType::kFloat, {SymDim(3)}));
  const NodeProto node = MakeNode("BiasGelu", "A", "B", "C");
  onnx_light_cpu::ComputeShapeBiasGelu(ctx, node);
  EXPECT_EQ(ctx.Get("C").Shape(), ctx.Get("A").Shape());

  shapes_ns::ShapesContext invalid;
  invalid.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(3)}));
  invalid.Set("B", SymTensor(nullptr, TensorType::kFloat, {SymDim(4)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeBiasGelu(invalid, node), std::invalid_argument);
}

TEST(CustomOperatorSupport, InfersSkipLayerNormalizationOutputsAndConstraints) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("input", SymTensor(nullptr, TensorType::kFloat16,
                             {SymDim("batch"), SymDim("sequence"), SymDim("hidden")}));
  ctx.Set("skip", SymTensor(nullptr, TensorType::kFloat16, {SymDim("sequence"), SymDim("hidden")}));
  for (const char *name : {"gamma", "beta", "bias"}) {
    ctx.Set(name, SymTensor(nullptr, TensorType::kFloat16, {SymDim("hidden")}));
  }
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("SkipLayerNormalization");
  for (const char *name : {"input", "skip", "gamma", "beta", "bias"}) {
    node.add_input(name);
  }
  for (const char *name : {"output", "mean", "inverse", "sum"}) {
    node.add_output(name);
  }
  onnx_light_cpu::ComputeShapeSkipLayerNormalization(ctx, node);
  EXPECT_EQ(ctx.Get("output").Shape(), ctx.Get("input").Shape());
  EXPECT_EQ(ctx.Get("output").Dtype(), TensorType::kFloat16);
  EXPECT_EQ(ctx.Get("sum").Shape(), ctx.Get("input").Shape());
  EXPECT_EQ(ctx.Get("sum").Dtype(), TensorType::kFloat16);
  EXPECT_EQ(ctx.Get("mean").Dtype(), TensorType::kFloat);
  EXPECT_EQ(ctx.Get("inverse").Dtype(), TensorType::kFloat);
  EXPECT_EQ(ctx.Get("mean").Shape()[2], SymDim(1));
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemorySkipLayerNormalization(sym_ns::Device::kCPU, node,
                                                                    {ctx.Get("input").Shape()}),
            shapes_ns::PeakMemoryEstimate::Exact(int64_t{0}));

  shapes_ns::ShapesContext invalid;
  invalid.Set("input", SymTensor(nullptr, TensorType::kFloat16,
                                 {SymDim("batch"), SymDim("sequence"), SymDim("hidden")}));
  invalid.Set("skip",
              SymTensor(nullptr, TensorType::kFloat16, {SymDim("sequence"), SymDim("hidden")}));
  invalid.Set("gamma", SymTensor(nullptr, TensorType::kFloat16, {SymDim("hidden")}));
  invalid.Set("beta", SymTensor(nullptr, TensorType::kFloat, {SymDim("hidden")}));
  invalid.Set("bias", SymTensor(nullptr, TensorType::kFloat16, {SymDim("hidden")}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeSkipLayerNormalization(invalid, node),
               std::invalid_argument);
}

TEST(CustomOperatorSupport, InfersMatMulNBitsShapeAndValidatesPackedInputs) {
  for (TensorType data_type : {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16}) {
    for (int64_t bits : {2, 4, 8}) {
      shapes_ns::ShapesContext ctx;
      ctx.Set("A", SymTensor(nullptr, data_type,
                             {SymDim("batch"), SymDim("sequence"), SymDim("hidden")}));
      ctx.Set("B",
              SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(2), SymDim(4 * bits)}));
      ctx.Set("scales", SymTensor(nullptr, data_type, {SymDim(6)}));
      ctx.Set("bias", SymTensor(nullptr, data_type, {SymDim(3)}));
      onnx_light_cpu::ComputeShapeMatMulNBits(ctx, MakeMatMulNBitsNode(true, bits));
      EXPECT_EQ(ctx.Get("Y").Dtype(), data_type);
      EXPECT_EQ(ctx.Get("Y").Shape(),
                sym_ns::SymShape({SymDim("batch"), SymDim("sequence"), SymDim(3)}));
      ASSERT_EQ(ctx.Constraints().size(), 1U);
    }
  }

  shapes_ns::ShapesContext invalid;
  invalid.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(35)}));
  invalid.Set("B", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(2), SymDim(15)}));
  invalid.Set("scales", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(2)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(invalid, MakeMatMulNBitsNode()),
               std::invalid_argument);

  shapes_ns::ShapesContext double_inputs;
  double_inputs.Set("A", SymTensor(nullptr, TensorType::kDouble, {SymDim(2), SymDim(35)}));
  double_inputs.Set("B",
                    SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(2), SymDim(16)}));
  double_inputs.Set("scales", SymTensor(nullptr, TensorType::kDouble, {SymDim(3), SymDim(2)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(double_inputs, MakeMatMulNBitsNode()),
               std::invalid_argument);

  shapes_ns::ShapesContext mixed_inputs;
  mixed_inputs.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(35)}));
  mixed_inputs.Set("B", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(2), SymDim(16)}));
  mixed_inputs.Set("scales", SymTensor(nullptr, TensorType::kFloat16, {SymDim(3), SymDim(2)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(mixed_inputs, MakeMatMulNBitsNode()),
               std::invalid_argument);
}

TEST(CustomOperatorSupport, InfersMatMulNBitsShapeForEveryAccuracyLevel) {
  for (int64_t level : {-1, 0, 1, 2, 3, 4, 5}) {
    shapes_ns::ShapesContext ctx;
    const TensorType data_type =
        level == 2 || level == 3 ? TensorType::kFloat16 : TensorType::kBfloat16;
    ctx.Set("A", SymTensor(nullptr, data_type, {SymDim(2), SymDim(35)}));
    ctx.Set("B", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(2), SymDim(16)}));
    ctx.Set("scales", SymTensor(nullptr, data_type, {SymDim(6)}));
    NodeProto node = MakeMatMulNBitsNode();
    for (auto &attribute : *node.mutable_attribute()) {
      if (attribute.name() == "accuracy_level") {
        attribute.set_i(level);
      }
    }
    if (level < 0 || level > 4) {
      EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node), std::invalid_argument);
      continue;
    }
    onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node);
    EXPECT_EQ(ctx.Get("Y").Dtype(), data_type);
    EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim(2), SymDim(3)}));
  }
}

TEST(CustomOperatorSupport, MatMulNBitsPrepackedGraphConstructionAfterGlobalCPURegistration) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  onnx_light_cpu::RegisterAllKernelsGlobal();
  for (const int64_t k : {32, 5120}) {
    const int64_t n = k == 32 ? 16 : 10240;
    for (const bool symbolic : {false, true}) {
      SCOPED_TRACE(k);
      SCOPED_TRACE(symbolic);
      auto node = MakeMatMulNBitsNode();
      for (auto &attribute : node.ref_attribute()) {
        if (attribute.name() == "K") {
          attribute.set_i(k);
        } else if (attribute.name() == "N") {
          attribute.set_i(n);
        }
      }
      ONNX_LIGHT_NAMESPACE::AddAttribute(node, "weight_prepacked", int64_t{1});
      const auto sequence = symbolic ? SymDim("sequence") : SymDim(1);
      const sym_ns::SymShape a_shape{sequence, SymDim(k)};
      const sym_ns::SymShape b_shape{SymDim(n), SymDim(k / 32), SymDim(16)};
      const sym_ns::SymShape scales_shape{SymDim(n), SymDim(k / 32)};
      builder_ns::GraphBuilder builder("prepacked_matmul_nbits", SchemaLookup());
      builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
      builder.MakeInput("A", TensorType::kFloat16, a_shape);
      builder.MakeInput("B", TensorType::kUint8, b_shape);
      builder.MakeInput("scales", TensorType::kFloat16, scales_shape);
      builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"Y"}, onnx_light_cpu::kMicrosoftDomain,
                       "prepacked_matmul_nbits", node.attribute());
      EXPECT_EQ(builder.GetShape("Y").Shape(), (sym_ns::SymShape{sequence, SymDim(n)}));
      EXPECT_EQ(builder.GetShape("Y").Dtype(), TensorType::kFloat16);
      const rt_ns::KernelContext context{rt_ns::OpsetId(onnx_light_cpu::kMicrosoftDomain, 1)};
      EXPECT_THROW(onnx_light_cpu::MatMulNBitsKernel(node, context), std::invalid_argument);
    }
  }
}

TEST(CustomOperatorSupport, MatMulNBitsPrepackedShapeValidation) {
  for (const std::string invalid :
       {"", "flag_negative", "flag_unknown", "bits", "block_size", "accuracy_level", "a_k",
        "b_type", "b_rank", "b_n", "b_blocks", "b_bytes", "scales_type", "scales_shape"}) {
    SCOPED_TRACE(invalid);
    auto node = MakeMatMulNBitsNode();
    ONNX_LIGHT_NAMESPACE::AddAttribute(node, "weight_prepacked",
                                       int64_t{invalid == "flag_negative"  ? -1
                                               : invalid == "flag_unknown" ? 2
                                                                           : 1});
    for (auto &attribute : node.ref_attribute()) {
      if (attribute.name() == invalid) {
        attribute.set_i(invalid == "bits" ? 5 : invalid == "block_size" ? 24 : 5);
      }
    }
    shapes_ns::ShapesContext ctx;
    ctx.Set("A",
            SymTensor(nullptr, TensorType::kFloat16,
                      {SymDim("batch"), SymDim("sequence"), SymDim(invalid == "a_k" ? 36 : 35)}));
    ctx.Set("B", SymTensor(nullptr, invalid == "b_type" ? TensorType::kInt8 : TensorType::kUint8,
                           invalid == "b_rank"
                               ? sym_ns::SymShape{SymDim(96)}
                               : sym_ns::SymShape{SymDim(invalid == "b_n" ? 4 : 3),
                                                  SymDim(invalid == "b_blocks" ? 1 : 2),
                                                  SymDim(invalid == "b_bytes" ? 15 : 16)}));
    ctx.Set("scales",
            SymTensor(nullptr, invalid == "scales_type" ? TensorType::kFloat : TensorType::kFloat16,
                      {SymDim(invalid == "scales_shape" ? 5 : 6)}));
    if (invalid.empty()) {
      EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node));
      EXPECT_EQ(ctx.Get("Y").Shape(),
                (sym_ns::SymShape{SymDim("batch"), SymDim("sequence"), SymDim(3)}));
      EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat16);
    } else {
      EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node), std::invalid_argument);
    }
  }
}

TEST(CustomOperatorSupport, MatMulNBitsAccuracyLevelTwoRequiresFloat16Input) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("A", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(2), SymDim(35)}));
  ctx.Set("B", SymTensor(nullptr, TensorType::kUint8, {SymDim(3), SymDim(2), SymDim(16)}));
  ctx.Set("scales", SymTensor(nullptr, TensorType::kBfloat16, {SymDim(6)}));
  NodeProto node = MakeMatMulNBitsNode();
  for (auto &attribute : *node.mutable_attribute()) {
    if (attribute.name() == "accuracy_level") {
      attribute.set_i(2);
    }
  }
  EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node), std::invalid_argument);
}

TEST(CustomOperatorSupport, MatMulNBitsLevelThreeScratchIsUnknown) {
  auto node = MakeMatMulNBitsNode();
  for (auto &attribute : *node.mutable_attribute()) {
    if (attribute.name() == "accuracy_level") {
      attribute.set_i(3);
    }
  }
  EXPECT_EQ(onnx_light_cpu::ComputePeakMemoryMatMulNBits(sym_ns::Device::kCPU, node, {}),
            shapes_ns::UnknownPeakMemory(onnx_light_cpu::kMicrosoftDomain, "MatMulNBits"));
}

TEST(CustomOperatorSupport, InfersMatMulNBitsShapeFromEncodedWeights) {
  for (const auto [format, bits] :
       {std::pair{rt_ns::QuantizationFormat::kOrtMatmulnbitsInt2, std::int64_t{2}},
        std::pair{rt_ns::QuantizationFormat::kOrtMatmulnbitsInt4, std::int64_t{4}},
        std::pair{rt_ns::QuantizationFormat::kOrtMatmulnbitsInt8, std::int64_t{8}}}) {
    shapes_ns::ShapesContext ctx;
    ctx.Set("A", SymTensor(nullptr, TensorType::kFloat,
                           {SymDim("batch"), SymDim("sequence"), SymDim(35)}));
    const auto plan = rt_ns::MakeMatMulNBitsPlan(format, 35, 3, 32);
    auto encoded =
        rt_ns::QuantizeTensor(Tensor::FromFloat({35, 3}, std::vector<float>(105, 1.0f)), plan)
            .Encoded();
    const std::size_t payload_bytes = encoded.raw_data().size();
    encoded.clear_raw_data();
    encoded.set_data_location(ONNX_LIGHT_NAMESPACE::TensorProto::EXTERNAL);
    auto *location = encoded.add_external_data();
    location->set_key("location");
    location->set_value("weights.bin");
    auto *length = encoded.add_external_data();
    length->set_key("length");
    length->set_value(std::to_string(payload_bytes));
    ctx.SetEncodedValue("B", encoded);
    NodeProto node = MakeMatMulNBitsNode(false, bits);
    node.ref_input().resize(2);

    onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node);

    EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat);
    EXPECT_EQ(ctx.Get("Y").Shape(),
              sym_ns::SymShape({SymDim("batch"), SymDim("sequence"), SymDim(3)}));

    NodeProto wrong_bits = node;
    for (auto &attribute : wrong_bits.ref_attribute()) {
      if (attribute.name() == "bits") {
        attribute.set_i(bits == 2 ? 4 : 2);
      }
    }
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, wrong_bits), std::invalid_argument);

    const auto schemas = onnx_light_cpu::GetMicrosoftOpSchemasWithHistory("MatMulNBits", false);
    ASSERT_EQ(schemas.size(), 1U);
    ONNX_LIGHT_NAMESPACE::ValueInfoProto encoded_info;
    encoded_info.set_name("B");
    encoded_info.ref_type() = ctx.GetType("B");
    std::vector<std::optional<schema_ns::SchemaInputValue>> schema_inputs = {
        schema_ns::SchemaInputValue(ctx.Get("A")), schema_ns::SchemaInputValue(encoded_info)};
    EXPECT_NO_THROW(schemas[0].Verify(node, &schema_inputs));

    NodeProto duplicate_scales = MakeMatMulNBitsNode(false, bits);
    ctx.Set("scales", SymTensor(nullptr, TensorType::kFloat, {SymDim(3), SymDim(2)}));
    EXPECT_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, duplicate_scales),
                 std::invalid_argument);
  }
}

TEST(CustomOperatorSupport, InfersMatMulNBitsShapeFromReferencedEncodedType) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("A", SymTensor(nullptr, TensorType::kFloat, {SymDim(2), SymDim(35)}));
  const auto plan =
      rt_ns::MakeMatMulNBitsPlan(rt_ns::QuantizationFormat::kOrtMatmulnbitsInt4, 35, 3, 32);
  auto encoded =
      rt_ns::QuantizeTensor(Tensor::FromFloat({35, 3}, std::vector<float>(105, 1.0f)), plan)
          .Encoded();
  ONNX_LIGHT_NAMESPACE::ModelProto model;
  *model.add_struct_types() = encoded.struct_type();
  model.mutable_struct_types(0)->set_type_id(17);
  ctx.SetStructTypes(model.ref_struct_types());
  encoded.mutable_struct_type()->Clear();
  encoded.mutable_struct_type()->set_type_ref(17);
  ctx.SetEncodedValue("B", encoded);
  NodeProto node = MakeMatMulNBitsNode(false, 4);
  node.ref_input().resize(2);

  EXPECT_NO_THROW(onnx_light_cpu::ComputeShapeMatMulNBits(ctx, node));
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim(2), SymDim(3)}));
}

TEST(CustomOperatorSupport, InfersModelWithDynamicStructuredMatMulNBitsWeights) {
  const auto plan =
      rt_ns::MakeMatMulNBitsPlan(rt_ns::QuantizationFormat::kOrtMatmulnbitsInt4, 35, 3, 32);
  auto encoded =
      rt_ns::QuantizeTensor(Tensor::FromFloat({35, 3}, std::vector<float>(105, 1.0f)), plan)
          .Encoded();
  ONNX_LIGHT_NAMESPACE::ModelProto model;
  *model.add_struct_types() = encoded.struct_type();
  model.mutable_struct_types(0)->set_type_id(17);
  auto *opset = model.add_opset_import();
  opset->set_domain(onnx_light_cpu::kMicrosoftDomain);
  opset->set_version(1);
  auto *input = model.mutable_graph()->add_input();
  input->set_name("A");
  auto *input_type = input->mutable_type()->mutable_tensor_type();
  input_type->set_elem_type(ONNX_LIGHT_NAMESPACE::TensorProto::FLOAT);
  input_type->mutable_shape()->add_dim()->set_dim_value(2);
  input_type->mutable_shape()->add_dim()->set_dim_value(35);
  auto *weights = model.mutable_graph()->add_input();
  weights->set_name("B");
  weights->mutable_type()->mutable_struct_type()->set_type_ref(17);
  NodeProto node = MakeMatMulNBitsNode(false, 4);
  node.ref_input().resize(2);
  *model.mutable_graph()->add_node() = std::move(node);
  model.mutable_graph()->add_output()->set_name("Y");

  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  shapes_ns::ShapesContext ctx;
  ctx.ComputeShapeModel(model);

  EXPECT_TRUE(ctx.HasType("B"));
  EXPECT_FALSE(ctx.HasEncodedValue("B"));
  EXPECT_EQ(ctx.Get("Y").Dtype(), TensorType::kFloat);
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim(2), SymDim(3)}));
}

TEST(CustomOperatorSupport, ValidatesDynamicStructuredMatMulNBitsInt3Weights) {
  const auto make_int3_type = [](std::int64_t n, std::int64_t blocks, std::int32_t scale_type) {
    ONNX_LIGHT_NAMESPACE::StructTypeProto type;
    type.set_name("onnx_light.quantization.v1/matmulnbits_int3");
    auto *parameters = type.mutable_structure()->add_field();
    parameters->set_name("parameters");
    auto *constant = parameters->mutable_constant();
    constant->set_data_type(ONNX_LIGHT_NAMESPACE::TensorProto::INT64);
    constant->add_dims(2);
    constant->add_int64_data(3);
    constant->add_int64_data(32);
    const auto add_field = [&](const char *name, std::int32_t elem_type, std::int64_t third = -1) {
      auto *field = type.mutable_structure()->add_field();
      field->set_name(name);
      auto *tensor = field->mutable_type()->mutable_tensor_type();
      tensor->set_elem_type(elem_type);
      tensor->mutable_shape()->add_dim()->set_dim_value(n);
      tensor->mutable_shape()->add_dim()->set_dim_value(blocks);
      if (third > 0) {
        tensor->mutable_shape()->add_dim()->set_dim_value(third);
      }
    };
    add_field("B", ONNX_LIGHT_NAMESPACE::TensorProto::UINT8, 12);
    add_field("scales", scale_type);
    return type;
  };
  const auto make_model = [](ONNX_LIGHT_NAMESPACE::StructTypeProto type, std::int64_t bits) {
    ONNX_LIGHT_NAMESPACE::ModelProto model;
    *model.add_struct_types() = std::move(type);
    model.mutable_struct_types(0)->set_type_id(17);
    auto *opset = model.add_opset_import();
    opset->set_domain(onnx_light_cpu::kMicrosoftDomain);
    opset->set_version(1);
    auto *input = model.mutable_graph()->add_input();
    input->set_name("A");
    auto *input_type = input->mutable_type()->mutable_tensor_type();
    input_type->set_elem_type(ONNX_LIGHT_NAMESPACE::TensorProto::FLOAT);
    input_type->mutable_shape()->add_dim()->set_dim_value(2);
    input_type->mutable_shape()->add_dim()->set_dim_value(35);
    auto *weights = model.mutable_graph()->add_input();
    weights->set_name("B");
    weights->mutable_type()->mutable_struct_type()->set_type_ref(17);
    NodeProto node = MakeMatMulNBitsNode(false, bits);
    node.ref_input().resize(2);
    *model.mutable_graph()->add_node() = std::move(node);
    model.mutable_graph()->add_output()->set_name("Y");
    return model;
  };

  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  shapes_ns::ShapesContext ctx;
  ctx.ComputeShapeModel(
      make_model(make_int3_type(3, 2, ONNX_LIGHT_NAMESPACE::TensorProto::FLOAT), 3));
  EXPECT_TRUE(ctx.HasType("B"));
  EXPECT_FALSE(ctx.HasEncodedValue("B"));
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim(2), SymDim(3)}));

  const auto expect_invalid = [&](ONNX_LIGHT_NAMESPACE::StructTypeProto type, std::int64_t bits) {
    shapes_ns::ShapesContext invalid;
    EXPECT_THROW(invalid.ComputeShapeModel(make_model(std::move(type), bits)),
                 std::invalid_argument);
  };
  expect_invalid(make_int3_type(4, 2, ONNX_LIGHT_NAMESPACE::TensorProto::FLOAT), 3);
  expect_invalid(make_int3_type(3, 2, ONNX_LIGHT_NAMESPACE::TensorProto::FLOAT16), 3);

  const auto int4_plan =
      rt_ns::MakeMatMulNBitsPlan(rt_ns::QuantizationFormat::kOrtMatmulnbitsInt4, 35, 3, 32);
  const auto int4_encoded =
      rt_ns::QuantizeTensor(Tensor::FromFloat({35, 3}, std::vector<float>(105, 1.0f)), int4_plan)
          .Encoded();
  expect_invalid(int4_encoded.struct_type(), 3);
}

TEST(CustomOperatorSupport, InfersGroupQueryAttentionShape) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(32)}));
  ctx.Set("K", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(16)}));
  ctx.Set("V", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(16)}));
  onnx_light_cpu::ComputeShapeGroupQueryAttention(ctx, MakeGroupQueryAttentionNode());
  EXPECT_EQ(ctx.Get("Y").Shape(), ctx.Get("Q").Shape());
}

TEST(CustomOperatorSupport, InfersPackedGroupQueryAttentionShape) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(64)}));
  NodeProto node = MakeGroupQueryAttentionNode();
  node.ref_input()[1] = "";
  node.ref_input()[2] = "";
  node.add_output("present_key");
  node.add_output("present_value");
  onnx_light_cpu::ComputeShapeGroupQueryAttention(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim("B"), SymDim("S"), SymDim(32)}));
  EXPECT_EQ(ctx.Get("present_key").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim(2), SymDim("S"), SymDim(8)}));
  EXPECT_EQ(ctx.Get("present_value").Shape(), ctx.Get("present_key").Shape());

  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(63)}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeGroupQueryAttention(ctx, node), std::invalid_argument);
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat,
                         {SymDim("B"), SymDim("S"), SymDim(std::int64_t{0})}));
  EXPECT_THROW(onnx_light_cpu::ComputeShapeGroupQueryAttention(ctx, node), std::invalid_argument);
  node.ref_input()[1] = "K";
  EXPECT_THROW(onnx_light_cpu::ComputeShapeGroupQueryAttention(ctx, node), std::invalid_argument);
}

TEST(CustomOperatorSupport, InfersGroupQueryAttentionSymbolicPresentCacheShape) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(32)}));
  ctx.Set("K", SymTensor(nullptr, TensorType::kFloat, {SymDim("BK"), SymDim("SK"), SymDim(16)}));
  ctx.Set("V", SymTensor(nullptr, TensorType::kFloat, {SymDim("BV"), SymDim("SV"), SymDim(16)}));
  ctx.Set("past_key", SymTensor(nullptr, TensorType::kFloat,
                                {SymDim("BP"), SymDim(2), SymDim("P"), SymDim(8)}));
  ctx.Set("past_value", SymTensor(nullptr, TensorType::kFloat,
                                  {SymDim("BPV"), SymDim(2), SymDim("PV"), SymDim(8)}));

  NodeProto node = MakeGroupQueryAttentionNode();
  node.ref_input()[3] = "past_key";
  node.ref_input()[4] = "past_value";
  node.add_output("present_key");
  node.add_output("present_value");
  onnx_light_cpu::ComputeShapeGroupQueryAttention(ctx, node);

  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim("B"), SymDim("S"), SymDim(32)}));
  EXPECT_EQ(ctx.Get("present_key").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim(2), SymDim("(SK)+(P)"), SymDim(8)}));
  EXPECT_EQ(ctx.Get("present_value").Shape(), ctx.Get("present_key").Shape());
  EXPECT_GE(ctx.Constraints().size(), 7U);
}

TEST(CustomOperatorSupport, InfersLinearAttentionInverseGroupingAndStateShape) {
  shapes_ns::ShapesContext ctx;
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(8)}));
  ctx.Set("K", SymTensor(nullptr, TensorType::kFloat, {SymDim("BK"), SymDim("SK"), SymDim(8)}));
  ctx.Set("V", SymTensor(nullptr, TensorType::kFloat, {SymDim("BV"), SymDim("SV"), SymDim(12)}));
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("LinearAttention");
  node.add_input("Q");
  node.add_input("K");
  node.add_input("V");
  node.add_output("Y");
  node.add_output("present_state");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "q_num_heads", int64_t{1});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "kv_num_heads", int64_t{2});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "update_rule", std::string("linear"));
  onnx_light_cpu::ComputeShapeLinearAttention(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim("B"), SymDim("S"), SymDim(12)}));
  EXPECT_EQ(ctx.Get("present_state").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim(2), SymDim(8), SymDim(6)}));
  EXPECT_GE(ctx.Constraints().size(), 4U);
}

TEST(CustomOperatorSupport, InfersLinearAttentionOrdinaryGroupingAndStateShape) {
  // q_num_heads (4) is a multiple of kv_num_heads (2): this ordinary-grouping,
  // no-shared-key-heads case is delegated to onnx-light's own shape function
  // when ONNX_LIGHT_CPU_HAS_ONNX_SHAPE is available; the result must match
  // the bespoke computation regardless of which path is compiled in.
  shapes_ns::ShapesContext ctx;
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(16)}));
  ctx.Set("K", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(8)}));
  ctx.Set("V", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(12)}));
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("LinearAttention");
  node.add_input("Q");
  node.add_input("K");
  node.add_input("V");
  node.add_output("Y");
  node.add_output("present_state");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "q_num_heads", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "kv_num_heads", int64_t{2});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "update_rule", std::string("linear"));
  onnx_light_cpu::ComputeShapeLinearAttention(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim("B"), SymDim("S"), SymDim(24)}));
  EXPECT_EQ(ctx.Get("present_state").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim(2), SymDim(4), SymDim(6)}));
}

TEST(CustomOperatorSupport, InfersLinearAttentionSharedKeyHeadsStateShape) {
  // Only 1 physical key head (kv_num_heads=2), exercised by onnx_light_cpu's
  // bespoke path since onnx-light's function has no concept of shared key
  // heads.
  shapes_ns::ShapesContext ctx;
  ctx.Set("Q", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(16)}));
  ctx.Set("K", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(4)}));
  ctx.Set("V", SymTensor(nullptr, TensorType::kFloat, {SymDim("B"), SymDim("S"), SymDim(12)}));
  NodeProto node;
  node.set_domain(onnx_light_cpu::kMicrosoftDomain);
  node.set_op_type("LinearAttention");
  node.add_input("Q");
  node.add_input("K");
  node.add_input("V");
  node.add_output("Y");
  node.add_output("present_state");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "q_num_heads", int64_t{4});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "kv_num_heads", int64_t{2});
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "update_rule", std::string("linear"));
  onnx_light_cpu::ComputeShapeLinearAttention(ctx, node);
  EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim("B"), SymDim("S"), SymDim(24)}));
  EXPECT_EQ(ctx.Get("present_state").Shape(),
            sym_ns::SymShape({SymDim("B"), SymDim(2), SymDim(4), SymDim(6)}));
}

TEST(CustomOperatorSupport, RegisteredLinearAttentionPreservesFloatingTypes) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  const auto &infer = shapes_ns::DispatchTable().at("com.microsoft:LinearAttention");
  for (const auto dtype : {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16,
                           TensorType::kDouble, TensorType::kInt64}) {
    for (const auto query_heads : {1, 4}) {
      for (const auto key_heads : {1, 2}) {
        SCOPED_TRACE(::testing::Message() << "dtype=" << static_cast<int>(dtype) << " query_heads="
                                          << query_heads << " key_heads=" << key_heads);
        shapes_ns::ShapesContext ctx;
        ctx.Set("Q",
                SymTensor(nullptr, dtype, {SymDim("B"), SymDim("S"), SymDim(query_heads * 4)}));
        ctx.Set("K", SymTensor(nullptr, dtype, {SymDim("B"), SymDim("S"), SymDim(key_heads * 4)}));
        ctx.Set("V", SymTensor(nullptr, dtype, {SymDim("B"), SymDim("S"), SymDim(12)}));
        ctx.Set("past", SymTensor(nullptr, dtype, {SymDim("B"), SymDim(2), SymDim(4), SymDim(6)}));
        ctx.Set("decay", SymTensor(nullptr, dtype, {SymDim("B"), SymDim("S"), SymDim(2)}));
        ctx.Set("beta", SymTensor(nullptr, dtype, {SymDim("B"), SymDim("S"), SymDim(1)}));
        NodeProto node;
        node.set_domain(onnx_light_cpu::kMicrosoftDomain);
        node.set_op_type("LinearAttention");
        for (const auto *name : {"Q", "K", "V", "past", "decay", "beta"}) {
          node.add_input(name);
        }
        node.add_output("Y");
        node.add_output("present_state");
        ONNX_LIGHT_NAMESPACE::AddAttribute(node, "q_num_heads", int64_t{query_heads});
        ONNX_LIGHT_NAMESPACE::AddAttribute(node, "kv_num_heads", int64_t{2});
        if (dtype == TensorType::kDouble || dtype == TensorType::kInt64) {
          EXPECT_THROW(infer(ctx, node), std::invalid_argument);
          continue;
        }
        infer(ctx, node);
        EXPECT_EQ(ctx.Get("Y").Dtype(), dtype);
        EXPECT_EQ(ctx.Get("present_state").Dtype(), dtype);
        EXPECT_EQ(ctx.Get("Y").Shape(), sym_ns::SymShape({SymDim("B"), SymDim("S"),
                                                          SymDim(std::max(query_heads, 2) * 6)}));
        EXPECT_EQ(ctx.Get("present_state").Shape(), ctx.Get("past").Shape());

        builder_ns::GraphBuilder builder("linear_attention", SchemaLookup());
        builder.SetOpsetVersion("", 21);
        builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
        for (const auto &name : node.input()) {
          builder.MakeInput(name, dtype, ctx.Get(name).Shape());
        }
        builder.MakeNode("LinearAttention", {"Q", "K", "V", "past", "decay", "beta"},
                         {"Y", "present_state"}, onnx_light_cpu::kMicrosoftDomain,
                         "linear_attention", node.attribute());
        EXPECT_EQ(builder.GetShape("Y").Dtype(), dtype);
        EXPECT_EQ(builder.GetShape("Y").Shape(), ctx.Get("Y").Shape());
        EXPECT_EQ(builder.GetShape("present_state").Dtype(), dtype);
        EXPECT_EQ(builder.GetShape("present_state").Shape(), ctx.Get("past").Shape());

        for (const auto *name : {"Q", "K", "V", "past", "decay", "beta"}) {
          SCOPED_TRACE(name);
          const SymTensor original = ctx.Get(name);
          const auto wrong_dtype =
              dtype == TensorType::kFloat ? TensorType::kFloat16 : TensorType::kFloat;
          ctx.Set(name, SymTensor(nullptr, wrong_dtype, original.Shape()));
          EXPECT_THROW(infer(ctx, node), std::invalid_argument);
          ctx.Set(name, SymTensor(nullptr, dtype, original.Shape()));
        }
        ctx.Set("past", SymTensor(nullptr, dtype, {SymDim("B"), SymDim(2), SymDim(5), SymDim(6)}));
        EXPECT_THROW(infer(ctx, node), std::invalid_argument);
      }
    }
  }
}

TEST(CustomOperatorSupport, MissingAndSymbolicScratchBoundsRemainUnresolved) {
  using sym_ns::SymShape;
  struct Case {
    const char *op_type;
    shapes_ns::ComputePeakMemoryNodeFn estimator;
    std::vector<SymShape> input_shapes;
  };
  const std::vector<Case> cases = {
      {"MoE",
       onnx_light_cpu::ComputePeakMemoryMoE,
       {{SymDim("B"), SymDim(8)},
        {SymDim("B"), SymDim(3)},
        {SymDim(3), SymDim(10), SymDim(8)},
        {SymDim(3), SymDim(8), SymDim(5)}}},
      {"QMoE",
       onnx_light_cpu::ComputePeakMemoryQMoE,
       {{SymDim("B"), SymDim(8)},
        {SymDim("B"), SymDim(3)},
        {SymDim(3), SymDim(10), SymDim(4)},
        {SymDim(3), SymDim(10), SymDim(1)}}},
      {"GroupQueryAttention",
       onnx_light_cpu::ComputePeakMemoryGroupQueryAttention,
       {{SymDim("B"), SymDim(3), SymDim(16)}, {}, {}}},
      {"MultiHeadAttention",
       onnx_light_cpu::ComputePeakMemoryMultiHeadAttention,
       {{SymDim("B"), SymDim(3), SymDim(8)}, {SymDim(2), SymDim(5), SymDim(8)}}},
      {"LinearAttention",
       onnx_light_cpu::ComputePeakMemoryLinearAttention,
       {{SymDim(2), SymDim(3), SymDim(8)},
        {SymDim(2), SymDim(3), SymDim(8)},
        {SymDim("B"), SymDim(3), SymDim(12)}}},
  };
  for (const auto &[op_type, estimator, input_shapes] : cases) {
    SCOPED_TRACE(op_type);
    for (const auto &shapes : {std::vector<SymShape>{}, input_shapes}) {
      const auto estimate = EstimateShapeOnlyPeakMemory(op_type, estimator, shapes);
      ASSERT_TRUE(estimate.worst_case.IsExpr());
      EXPECT_FALSE(estimate.worst_case.AsExpr().empty());
      EXPECT_FALSE(estimate.average_case.has_value());
    }
  }
}

TEST(CustomOperatorSupport, RegistersShapeMemoryGradientAndPatternHooks) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  EXPECT_NE(shapes_ns::DispatchTable().find("com.microsoft:CDist"),
            shapes_ns::DispatchTable().end());
  const auto &memory_hooks = shapes_ns::PeakMemoryDispatchTable();
  for (const char *op_type : {"BiasGelu", "FusedMatMul", "GroupQueryAttention", "LinearAttention",
                              "MatMulNBits", "MoE", "MultiHeadAttention", "QMoE"}) {
    EXPECT_TRUE(
        memory_hooks.contains(std::string(onnx_light_cpu::kMicrosoftDomain) + ":" + op_type))
        << op_type;
  }
  using sym_ns::SymShape;
  const auto group_query_attention = [](const std::vector<SymShape> &shapes) {
    return EstimateShapeOnlyPeakMemory(
        "GroupQueryAttention", onnx_light_cpu::ComputePeakMemoryGroupQueryAttention, shapes);
  };
  EXPECT_EQ(EstimateShapeOnlyPeakMemory("BiasGelu", onnx_light_cpu::ComputePeakMemoryBiasGelu, {}),
            shapes_ns::PeakMemoryEstimate::Exact(int64_t{0}));
  EXPECT_EQ(group_query_attention({}),
            shapes_ns::UnknownPeakMemory(onnx_light_cpu::kMicrosoftDomain, "GroupQueryAttention"));
  EXPECT_EQ(group_query_attention({SymShape({2, 3, 16}), {}, {}}),
            shapes_ns::PeakMemoryEstimate(1164));
  EXPECT_EQ(group_query_attention({SymShape({2, 3, 8}), SymShape({2, 3, 4}), SymShape({2, 3, 4})}),
            shapes_ns::PeakMemoryEstimate(492));
  EXPECT_EQ(group_query_attention(
                {SymShape({2, 3, 16}), {}, {}, SymShape({2, 1, 5, 4}), SymShape({2, 1, 5, 4})}),
            shapes_ns::PeakMemoryEstimate(1504));
  EXPECT_EQ(EstimateShapeOnlyPeakMemory(
                "LinearAttention", onnx_light_cpu::ComputePeakMemoryLinearAttention,
                {SymShape({2, 3, 8}), SymShape({2, 3, 8}), SymShape({2, 3, 12})}),
            shapes_ns::PeakMemoryEstimate(96));
  EXPECT_EQ(
      EstimateShapeOnlyPeakMemory("MatMulNBits", onnx_light_cpu::ComputePeakMemoryMatMulNBits, {}),
      shapes_ns::PeakMemoryEstimate::Exact(int64_t{0}));

  grad_ns::GradRegistry gradients;
  onnx_light_cpu::RegisterCustomOperatorGradients(gradients);
  EXPECT_NE(gradients.find({onnx_light_cpu::kMicrosoftDomain, "CDist"}), gradients.end());
  EXPECT_NE(gradients.find({onnx_light_cpu::kMicrosoftDomain, "BiasGelu"}), gradients.end());
  EXPECT_NE(gradients.find({onnx_light_cpu::kMicrosoftDomain, "GroupQueryAttention"}),
            gradients.end());
  EXPECT_NE(gradients.find({onnx_light_cpu::kMicrosoftDomain, "MatMulNBits"}), gradients.end());
  EXPECT_EQ(gradients.find({onnx_light_cpu::kMicrosoftDomain, "LinearAttention"}), gradients.end());

  onnx_light_cpu::RegisterCustomOperatorPatterns();
  const std::vector<std::string> patterns = builder_ns::RegisteredPatternNames();
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftCDist"), patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftBiasGelu"), patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftFusedMatMul"), patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftGroupQueryAttention"),
            patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftLinearAttention"),
            patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftMatMulNBitsBias"),
            patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftMoE"), patterns.end());
  EXPECT_NE(std::find(patterns.begin(), patterns.end(), "MicrosoftNormalizationCast"),
            patterns.end());
}

TEST(CustomOperatorSupport, MicrosoftPatternsHavePriorityThree) {
  onnx_light_cpu::RegisterCustomOperatorPatterns();
  for (const char *name :
       {"MicrosoftBiasGelu", "MicrosoftCDist", "MicrosoftFusedMatMul",
        "MicrosoftGroupQueryAttention", "MicrosoftLinearAttention", "MicrosoftMatMulNBitsBias",
        "MicrosoftNormalizationCast", "MicrosoftMoE"}) {
    SCOPED_TRACE(name);
    const auto pattern = builder_ns::CreateRegisteredPattern(name);
    ASSERT_NE(pattern, nullptr);
    EXPECT_EQ(pattern->priority, 3);
  }
}

TEST(CustomOperatorSupport, BiasGeluGradientUsesOnlyStandardOnnxOperators) {
  grad_ns::GradRegistry gradients = grad_ns::DefaultGradRegistry();
  onnx_light_cpu::RegisterCustomOperatorGradients(gradients);
  const std::vector<NodeProto> nodes = {MakeNode("BiasGelu", "A", "B", "C")};
  const std::vector<std::string> inputs = {"A", "B"};
  const std::vector<std::string> xs = {"A", "B"};
  const std::vector<std::string> zs;
  const std::vector<ONNX_LIGHT_NAMESPACE::TensorProto> initializers;
  const auto gradient =
      grad_ns::GradientOfNodes(nodes, inputs, initializers, xs, "C", zs, gradients);

  bool has_range = false;
  bool has_safe_reduce = false;
  for (const auto &node : gradient.node()) {
    EXPECT_TRUE(node.domain().empty() || node.domain() == "ai.onnx");
    EXPECT_NE(node.op_type(), "BroadcastGradientArgs");
    has_range = has_range || node.op_type() == "Range";
    if (node.op_type() == "ReduceSum") {
      const auto *noop = ONNX_LIGHT_NAMESPACE::FindAttribute(node, "noop_with_empty_axes");
      has_safe_reduce = has_safe_reduce || (noop != nullptr && noop->i() == 1);
    }
  }
  EXPECT_TRUE(has_range);
  EXPECT_TRUE(has_safe_reduce);
}

TEST(CustomOperatorSupport, GroupQueryAttentionGradientUsesStandardAttention) {
  const std::vector<std::optional<float>> scales = {0.5f, std::nullopt};
  for (const std::optional<float> scale : scales) {
    const FunctionProto gradient =
        MakeGroupQueryAttentionGradient(MakeGroupQueryAttentionNode(4, 2, 1, scale));
    bool has_attention = false;
    bool has_dynamic_scale = false;
    for (const NodeProto &node : gradient.node()) {
      EXPECT_TRUE(node.domain().empty() || node.domain() == "ai.onnx");
      has_attention = has_attention || node.op_type() == "Attention";
      has_dynamic_scale = has_dynamic_scale || node.op_type() == "Reciprocal";
    }
    EXPECT_TRUE(has_attention);
    EXPECT_EQ(has_dynamic_scale, !scale.has_value());
  }
}

TEST(CustomOperatorSupport, MatMulNBitsGradientUnpacksWeightsAndOnlyDifferentiatesAAndBias) {
  for (int64_t bits : {2, 4, 8}) {
    const FunctionProto gradient = MakeMatMulNBitsGradient(MakeMatMulNBitsNode(true, bits));
    bool has_bit_shift = false;
    bool has_bitwise_and = false;
    bool has_tile = false;
    bool has_slice = false;
    bool has_matmul = false;
    bool has_bias_reduce = false;
    for (const NodeProto &node : gradient.node()) {
      EXPECT_TRUE(node.domain().empty() || node.domain() == "ai.onnx");
      has_bit_shift = has_bit_shift || node.op_type() == "BitShift";
      has_bitwise_and = has_bitwise_and || node.op_type() == "BitwiseAnd";
      has_tile = has_tile || node.op_type() == "Tile";
      has_slice = has_slice || node.op_type() == "Slice";
      has_matmul = has_matmul || node.op_type() == "MatMul";
      has_bias_reduce = has_bias_reduce || node.op_type() == "ReduceSum";
    }
    EXPECT_EQ(has_bit_shift, bits != 8);
    EXPECT_TRUE(has_bitwise_and);
    EXPECT_TRUE(has_tile);
    EXPECT_TRUE(has_slice);
    EXPECT_TRUE(has_matmul);
    EXPECT_TRUE(has_bias_reduce);
    ASSERT_EQ(gradient.output_size(), 2U);
  }
}

TEST(CustomOperatorSupport, MatMulNBitsGradientExecutesForEveryTypeAndPackedWidth) {
  RegisterExecutionKernels();
  for (const rt_ns::DataType type :
       {rt_ns::DataType::FLOAT, rt_ns::DataType::FLOAT16, rt_ns::DataType::BFLOAT16}) {
    const auto make_tensor = [&](std::vector<int64_t> shape, const std::vector<float> &values) {
      if (type == rt_ns::DataType::FLOAT16) {
        return rt_ns::MakeFloat16Tensor(std::move(shape), values);
      }
      if (type == rt_ns::DataType::BFLOAT16) {
        return rt_ns::MakeBfloat16Tensor(std::move(shape), values);
      }
      return Tensor::FromFloat(std::move(shape), values);
    };
    const auto read = [&](const Tensor &tensor, std::size_t index) {
      if (type == rt_ns::DataType::FLOAT) {
        return tensor.AsFloat()[index];
      }
      const std::uint16_t value = reinterpret_cast<const std::uint16_t *>(tensor.bytes())[index];
      return type == rt_ns::DataType::FLOAT16 ? ml_cpu_compute::detail::Float16BitsToFloat(value)
                                              : ml_cpu_compute::detail::Bfloat16BitsToFloat(value);
    };
    for (int64_t bits : {2, 4, 8}) {
      const FunctionProto gradient = MakeMatMulNBitsGradient(MakeMatMulNBitsNode(true, bits));
      const GraphProto graph = MakeGraph(gradient, {"B", "scales"});
      rt_ns::RuntimeContext rt(rt_ns::KernelContext(rt_ns::DefaultOpset(23)));
      rt_ns::SubgraphSession session(graph);
      const std::uint8_t packed_value = bits == 2 ? 0xff : bits == 4 ? 0x99 : 0x81;
      const Tensors outputs =
          RunByName(session, graph,
                    {{"A", make_tensor({1, 35}, std::vector<float>(35, 1.0f))},
                     {"B", Tensor::FromUint8({3, 2, 4 * bits},
                                             std::vector<std::uint8_t>(24 * bits, packed_value))},
                     {"scales", make_tensor({3, 2}, std::vector<float>(6, 0.5f))},
                     {"bias", make_tensor({3}, std::vector<float>(3, 0.0f))},
                     {"dy", make_tensor({1, 3}, {1.0f, 2.0f, 3.0f})}},
                    rt);
      ASSERT_EQ(outputs.size(), 2U);
      ASSERT_EQ(outputs[0].shape, (rt_ns::Shape{1, 35}));
      EXPECT_EQ(outputs[0].data_type, static_cast<int32_t>(type));
      for (std::size_t index = 0; index < outputs[0].element_count(); ++index) {
        EXPECT_FLOAT_EQ(read(outputs[0], index), 3.0f)
            << "type=" << static_cast<int>(type) << ", bits=" << bits;
      }
      EXPECT_EQ(outputs[1].shape, (rt_ns::Shape{3}));
      EXPECT_EQ(outputs[1].data_type, static_cast<int32_t>(type));
      EXPECT_FLOAT_EQ(read(outputs[1], 0), 1.0f);
      EXPECT_FLOAT_EQ(read(outputs[1], 1), 2.0f);
      EXPECT_FLOAT_EQ(read(outputs[1], 2), 3.0f);
    }
  }
}

TEST(CustomOperatorSupport, MatMulNBitsGradientRejectsUnsupportedForms) {
  NodeProto zero_points = MakeMatMulNBitsNode();
  zero_points.add_input("zero_points");
  NodeProto wrong_bits = MakeMatMulNBitsNode(false, 3);
  NodeProto encoded = MakeMatMulNBitsNode();
  encoded.ref_input().resize(2);
  for (const NodeProto &node : {zero_points, wrong_bits, encoded}) {
    EXPECT_ANY_THROW((void)MakeMatMulNBitsGradient(node));
  }
  for (int64_t level : {2, 3}) {
    NodeProto node = MakeMatMulNBitsNode();
    for (auto &attribute : *node.mutable_attribute()) {
      if (attribute.name() == "accuracy_level") {
        attribute.set_i(level);
      }
    }
    EXPECT_ANY_THROW((void)MakeMatMulNBitsGradient(node));
  }
}

TEST(CustomOperatorSupport, MatMulNBitsBiasFusionRejectsLowPrecisionLevels) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  for (int64_t level : {2, 3}) {
    builder_ns::GraphBuilder builder("low_precision", SchemaLookup());
    builder.SetOpsetVersion("", 23);
    builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
    builder.MakeInput("A", TensorType::kFloat16, sym_ns::SymShape({2, 35}));
    builder.MakeInput("B", TensorType::kUint8, sym_ns::SymShape({3, 2, 16}));
    builder.MakeInput("scales", TensorType::kFloat16, sym_ns::SymShape({3, 2}));
    builder.MakeInput("bias", TensorType::kFloat16, sym_ns::SymShape({3}));
    NodeProto spec = MakeMatMulNBitsNode();
    for (auto &attribute : *spec.mutable_attribute()) {
      if (attribute.name() == "accuracy_level") {
        attribute.set_i(level);
      }
    }
    builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"mm"}, onnx_light_cpu::kMicrosoftDomain,
                     "", spec.attribute());
    builder.MakeNode("Add", {"mm", "bias"}, {"Y"});
    builder.MakeOutput("Y");
    builder_ns::GraphGraph graph(builder);
    onnx_light_cpu::MatMulNBitsBiasFusionPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
  }
}

TEST(CustomOperatorSupport, MatMulNBitsBiasFusionAcceptsOnlySafeBiasAdd) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  {
    builder_ns::GraphBuilder builder("g", SchemaLookup());
    builder.SetOpsetVersion("", 23);
    builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
    builder.MakeInput("A", TensorType::kFloat, sym_ns::SymShape({2, 35}));
    builder.MakeInput("B", TensorType::kUint8, sym_ns::SymShape({3, 2, 16}));
    builder.MakeInput("scales", TensorType::kFloat, sym_ns::SymShape({3, 2}));
    builder.MakeInput("bias", TensorType::kFloat, sym_ns::SymShape({3}));
    const NodeProto spec = MakeMatMulNBitsNode();
    builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"mm"}, onnx_light_cpu::kMicrosoftDomain,
                     "quantized_matmul", spec.attribute());
    builder.MakeNode("Add", {"mm", "bias"}, {"Y"});
    builder.MakeOutput("Y");
    builder_ns::GraphGraph graph(builder);
    onnx_light_cpu::MatMulNBitsBiasFusionPattern pattern;
    const auto match = pattern.Match(graph, builder.Nodes()[1]);
    ASSERT_EQ(match.pattern, &pattern) << match.ToString();
    const auto replacements = pattern.Apply(graph, match.nodes);
    ASSERT_EQ(replacements.size(), 1U);
    EXPECT_EQ(replacements[0].op_type(), "MatMulNBits");
    EXPECT_EQ(replacements[0].domain(), onnx_light_cpu::kMicrosoftDomain);
    ASSERT_EQ(replacements[0].input_size(), 6U);
    EXPECT_EQ(replacements[0].input(5), "bias");
    EXPECT_EQ(replacements[0].output(0), "Y");
    EXPECT_EQ(builder.OpsetVersion(onnx_light_cpu::kMicrosoftDomain), 1);
  }
  {
    builder_ns::GraphBuilder builder("wrong_bias", SchemaLookup());
    builder.SetOpsetVersion("", 23);
    builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
    builder.MakeInput("A", TensorType::kFloat, sym_ns::SymShape({2, 35}));
    builder.MakeInput("B", TensorType::kUint8, sym_ns::SymShape({3, 2, 16}));
    builder.MakeInput("scales", TensorType::kFloat, sym_ns::SymShape({3, 2}));
    builder.MakeInput("bias", TensorType::kFloat, sym_ns::SymShape({4}));
    const NodeProto spec = MakeMatMulNBitsNode();
    builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"mm"}, onnx_light_cpu::kMicrosoftDomain,
                     "", spec.attribute());
    builder.MakeNode("Add", {"mm", "bias"}, {"Y"});
    builder.MakeOutput("Y");
    builder_ns::GraphGraph graph(builder);
    onnx_light_cpu::MatMulNBitsBiasFusionPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
  }
  {
    builder_ns::GraphBuilder builder("shared_output", SchemaLookup());
    builder.SetOpsetVersion("", 23);
    builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
    builder.MakeInput("A", TensorType::kFloat, sym_ns::SymShape({2, 35}));
    builder.MakeInput("B", TensorType::kUint8, sym_ns::SymShape({3, 2, 16}));
    builder.MakeInput("scales", TensorType::kFloat, sym_ns::SymShape({3, 2}));
    builder.MakeInput("bias", TensorType::kFloat, sym_ns::SymShape({3}));
    const NodeProto spec = MakeMatMulNBitsNode();
    builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"mm"}, onnx_light_cpu::kMicrosoftDomain,
                     "", spec.attribute());
    builder.MakeNode("Add", {"mm", "bias"}, {"Y"});
    builder.MakeNode("Identity", {"mm"}, {"other"});
    builder.MakeOutput("Y");
    builder.MakeOutput("other");
    builder_ns::GraphGraph graph(builder);
    onnx_light_cpu::MatMulNBitsBiasFusionPattern pattern;
    EXPECT_EQ(pattern.Match(graph, builder.Nodes()[1]).pattern, nullptr);
  }
}

TEST(CustomOperatorSupport, MatMulNBitsBiasFusionAcceptsEverySupportedTypeAndPackedWidth) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  for (TensorType type : {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16}) {
    for (int64_t bits : {2, 4, 8}) {
      builder_ns::GraphBuilder builder("supported_type_and_width", SchemaLookup());
      builder.SetOpsetVersion("", 23);
      builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
      builder.MakeInput("A", type, sym_ns::SymShape({2, 35}));
      builder.MakeInput("B", TensorType::kUint8, sym_ns::SymShape({3, 2, 4 * bits}));
      builder.MakeInput("scales", type, sym_ns::SymShape({3, 2}));
      builder.MakeInput("bias", type, sym_ns::SymShape({3}));
      const NodeProto spec = MakeMatMulNBitsNode(false, bits);
      builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"mm"},
                       onnx_light_cpu::kMicrosoftDomain, "", spec.attribute());
      builder.MakeNode("Add", {"mm", "bias"}, {"Y"});
      builder.MakeOutput("Y");
      builder_ns::GraphGraph graph(builder);
      onnx_light_cpu::MatMulNBitsBiasFusionPattern pattern;
      SCOPED_TRACE(::testing::Message() << "type=" << static_cast<int>(type) << ", bits=" << bits);
      const auto match = pattern.Match(graph, builder.Nodes()[1]);
      ASSERT_EQ(match.pattern, &pattern) << match.ToString();
      const auto replacements = pattern.Apply(graph, match.nodes);
      ASSERT_EQ(replacements.size(), 1U);
      ASSERT_EQ(replacements[0].input_size(), 6U);
      EXPECT_EQ(replacements[0].input(5), "bias");
      EXPECT_EQ(replacements[0].output(0), "Y");
    }
  }
}

TEST(CustomOperatorSupport, MatMulNBitsBiasFusionAcceptsDefaultDomainsAndEitherInputOrder) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  for (const char *domain : std::vector<const char *>{nullptr, "", "ai.onnx"}) {
    for (bool bias_first : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "domain=" << (domain == nullptr ? "<unset>" : domain)
                                        << ", bias_first=" << bias_first);
      builder_ns::GraphBuilder builder("default_domain", SchemaLookup());
      builder.SetOpsetVersion("", 23);
      builder.SetOpsetVersion(onnx_light_cpu::kMicrosoftDomain, 1);
      builder.MakeInput("A", TensorType::kFloat, sym_ns::SymShape({2, 35}));
      builder.MakeInput("B", TensorType::kUint8, sym_ns::SymShape({3, 2, 16}));
      builder.MakeInput("scales", TensorType::kFloat, sym_ns::SymShape({3, 2}));
      builder.MakeInput("bias", TensorType::kFloat, sym_ns::SymShape({3}));
      const NodeProto spec = MakeMatMulNBitsNode();
      builder.MakeNode("MatMulNBits", {"A", "B", "scales"}, {"mm"},
                       onnx_light_cpu::kMicrosoftDomain, "", spec.attribute());
      NodeProto add;
      add.set_op_type("Add");
      if (domain != nullptr) {
        add.set_domain(domain);
      }
      add.add_input(bias_first ? "bias" : "mm");
      add.add_input(bias_first ? "mm" : "bias");
      add.add_output("Y");
      builder.ImportNode(add);
      builder.MakeOutput("Y");
      builder_ns::GraphGraph graph(builder);
      onnx_light_cpu::MatMulNBitsBiasFusionPattern pattern;
      const auto match = pattern.Match(graph, builder.Nodes()[1]);
      ASSERT_EQ(match.pattern, &pattern) << match.ToString();
      const auto replacements = pattern.Apply(graph, match.nodes);
      ASSERT_EQ(replacements.size(), 1U);
      ASSERT_EQ(replacements[0].input_size(), 6U);
      EXPECT_EQ(replacements[0].input(0), "A");
      EXPECT_TRUE(replacements[0].input(3).empty());
      EXPECT_TRUE(replacements[0].input(4).empty());
      EXPECT_EQ(replacements[0].input(5), "bias");
      EXPECT_EQ(replacements[0].output(0), "Y");
    }
  }
}

TEST(CustomOperatorSupport, GroupQueryAttentionGradientMatchesFiniteDifferences) {
  const std::vector<float> base_query = {0.2f, -0.1f, 0.4f, 0.3f, -0.2f, 0.5f, 0.1f, -0.4f};
  const std::vector<float> base_key = {0.3f, -0.2f, -0.1f, 0.4f};
  const std::vector<float> base_value = {0.5f, -0.3f, 0.2f, 0.7f};
  const std::vector<float> output_grad = {0.2f, -0.4f, 0.3f, 0.1f, -0.2f, 0.5f, -0.1f, 0.4f};
  constexpr float epsilon = 1e-3f;
  const std::vector<std::optional<float>> scales = {0.6f, std::nullopt};

  for (const int64_t causal : {int64_t{0}, int64_t{1}}) {
    for (const std::optional<float> scale : scales) {
      SCOPED_TRACE(::testing::Message() << "causal=" << causal << ", scale="
                                        << (scale.has_value() ? "explicit" : "implicit"));
      const NodeProto node = MakeGroupQueryAttentionNode(2, 1, causal, scale);
      const Tensors gradients = RunGradient(
          node, Tensor::FromFloat({1, 2, 4}, base_query), Tensor::FromFloat({1, 2, 2}, base_key),
          Tensor::FromFloat({1, 2, 2}, base_value), Tensor::FromFloat({1, 2, 4}, output_grad));
      ASSERT_EQ(gradients.size(), 3U);

      const std::vector<std::vector<float>> bases = {base_query, base_key, base_value};
      for (size_t input_index = 0; input_index < bases.size(); ++input_index) {
        ASSERT_EQ(gradients[input_index].element_count(), bases[input_index].size());
        const float *actual = gradients[input_index].AsFloat();
        for (size_t element = 0; element < bases[input_index].size(); ++element) {
          std::vector<float> query = base_query;
          std::vector<float> key = base_key;
          std::vector<float> value = base_value;
          std::vector<float> *perturbed[] = {&query, &key, &value};
          (*perturbed[input_index])[element] += epsilon;
          const float plus = RunForwardObjective(node, query, key, value, output_grad);
          (*perturbed[input_index])[element] -= 2.0f * epsilon;
          const float minus = RunForwardObjective(node, query, key, value, output_grad);
          const float expected = (plus - minus) / (2.0f * epsilon);
          EXPECT_NEAR(actual[element], expected, 3e-3f)
              << "input=" << input_index << ", element=" << element;
        }
      }
    }
  }
}

TEST(CustomOperatorSupport, GroupQueryAttentionGradientRunsForFloat16AndBFloat16) {
  const std::vector<float> query = {0.2f, -0.1f, 0.4f, 0.3f, -0.2f, 0.5f, 0.1f, -0.4f};
  const std::vector<float> key = {0.3f, -0.2f, -0.1f, 0.4f};
  const std::vector<float> value = {0.5f, -0.3f, 0.2f, 0.7f};
  const std::vector<float> output_grad = {0.2f, -0.4f, 0.3f, 0.1f, -0.2f, 0.5f, -0.1f, 0.4f};

  for (const rt_ns::DataType type : {rt_ns::DataType::FLOAT16, rt_ns::DataType::BFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(type));
    const auto make_tensor = [&](std::vector<int64_t> shape, const std::vector<float> &values) {
      return type == rt_ns::DataType::FLOAT16 ? rt_ns::MakeFloat16Tensor(std::move(shape), values)
                                              : rt_ns::MakeBfloat16Tensor(std::move(shape), values);
    };
    const Tensors gradients =
        RunGradient(MakeGroupQueryAttentionNode(2, 1, 1, std::nullopt),
                    make_tensor({1, 2, 4}, query), make_tensor({1, 2, 2}, key),
                    make_tensor({1, 2, 2}, value), make_tensor({1, 2, 4}, output_grad));
    ASSERT_EQ(gradients.size(), 3U);
    for (size_t index = 0; index < gradients.size(); ++index) {
      EXPECT_EQ(gradients[index].data_type, static_cast<int32_t>(type));
      EXPECT_EQ(gradients[index].element_count(), index == 0 ? 8U : 4U);
      const auto *bits = reinterpret_cast<const uint16_t *>(gradients[index].bytes());
      for (size_t element = 0; element < gradients[index].element_count(); ++element) {
        const float value = type == rt_ns::DataType::FLOAT16
                                ? ml_cpu_compute::detail::Float16BitsToFloat(bits[element])
                                : ml_cpu_compute::detail::Bfloat16BitsToFloat(bits[element]);
        EXPECT_TRUE(std::isfinite(value));
      }
    }
  }
}

TEST(CustomOperatorSupport, GroupQueryAttentionGradientRejectsUnsupportedVariants) {
  NodeProto attention_bias = MakeGroupQueryAttentionNode();
  while (attention_bias.input_size() <= 10) {
    attention_bias.add_input("");
  }
  attention_bias.ref_input()[10] = "attention_bias";

  NodeProto softcap = MakeGroupQueryAttentionNode();
  ONNX_LIGHT_NAMESPACE::AddAttribute(softcap, "softcap", 1.0f);

  NodeProto cached = MakeGroupQueryAttentionNode();
  cached.ref_input()[3] = "past_key";

  for (const NodeProto &node :
       {attention_bias, softcap, cached, MakeGroupQueryAttentionNode(3, 2)}) {
    EXPECT_ANY_THROW((void)MakeGroupQueryAttentionGradient(node));
  }
}

} // namespace
