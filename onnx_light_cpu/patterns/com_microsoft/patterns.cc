// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/patterns/com_microsoft/patterns.h"

#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace onnx_light_cpu {
namespace {

namespace builder_ns = ONNX_LIGHT_NAMESPACE::core::builder;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using builder_ns::BuilderError;
using builder_ns::GraphGraph;
using builder_ns::MatchResult;
using ONNX_LIGHT_NAMESPACE::AttributeProto;
using ONNX_LIGHT_NAMESPACE::FindAttribute;
using ONNX_LIGHT_NAMESPACE::MakeNode;
using ONNX_LIGHT_NAMESPACE::NodeProto;
using ONNX_LIGHT_NAMESPACE::TensorProto;

bool IsDefaultNode(const NodeProto *node, const char *op_type, std::size_t inputs) {
  if (node == nullptr || node->op_type() != op_type || node->input_size() != inputs ||
      node->output_size() != 1) {
    return false;
  }
  return node->domain().empty() || node->domain() == "ai.onnx";
}

bool HasOnlyConsumer(GraphGraph &graph, const NodeProto &node, const NodeProto *consumer) {
  if (node.output_size() != 1 || graph.IsOutput(node.output(0)) ||
      graph.IsUsedBySubgraph(node.output(0))) {
    return false;
  }
  const auto &consumers = graph.NextNodes(node.output(0));
  return consumers.size() == 1 && consumers[0] == consumer;
}

bool ExactGelu(const NodeProto &node) {
  const AttributeProto *approximate = FindAttribute(node, "approximate");
  return approximate == nullptr || (approximate->type() == AttributeProto::AttributeType::STRING &&
                                    approximate->s() == "none");
}

bool IsFloating(sym_ns::TensorType type) {
  return type == sym_ns::TensorType::kFloat16 || type == sym_ns::TensorType::kFloat ||
         type == sym_ns::TensorType::kDouble || type == sym_ns::TensorType::kBfloat16;
}

bool IsNonDoubleFloating(sym_ns::TensorType type) {
  return IsFloating(type) && type != sym_ns::TensorType::kDouble;
}

int64_t GetIntAttributeOrDefault(const NodeProto &node, const char *name, int64_t default_value) {
  const AttributeProto *attribute = FindAttribute(node, name);
  return attribute == nullptr ? default_value : attribute->i();
}

bool ReadSingleInt64(const TensorProto &tensor, int64_t &value) {
  bool single_element = true;
  for (int64_t dimension : tensor.dims()) {
    single_element = single_element && dimension == 1;
  }
  if (tensor.data_type() != TensorProto::DataType::INT64 || !single_element) {
    return false;
  }
  if (!tensor.int64_data().empty()) {
    value = tensor.int64_data()[0];
    return true;
  }
  if (tensor.is_raw_data() && tensor.ref_raw_data().size() == sizeof(int64_t)) {
    const auto &raw = tensor.ref_raw_data();
    uint64_t bits = 0;
    for (std::size_t i = 0; i < sizeof(int64_t); ++i) {
      bits |= static_cast<uint64_t>(raw[i]) << (8 * i);
    }
    value = static_cast<int64_t>(bits);
    return true;
  }
  return false;
}

bool ReadsAxis(GraphGraph &graph, const NodeProto &node, int64_t expected) {
  if (node.input_size() == 2) {
    const TensorProto *axes = graph.GetComputedConstant(node.input(1));
    int64_t axis = 0;
    return axes != nullptr && ReadSingleInt64(*axes, axis) && axis == expected;
  }
  const AttributeProto *axes = FindAttribute(node, "axes");
  return axes != nullptr && axes->type() == AttributeProto::AttributeType::INTS &&
         axes->ints().size() == 1 && axes->ints()[0] == expected;
}

bool KeepDims(const NodeProto &node, int64_t expected) {
  const AttributeProto *keepdims = FindAttribute(node, "keepdims");
  return keepdims == nullptr
             ? expected == 1
             : keepdims->type() == AttributeProto::AttributeType::INT && keepdims->i() == expected;
}

bool IsRank3GroupedAttention(GraphGraph &graph, const NodeProto &node) {
  if (!IsDefaultNode(&node, "Attention", 3) || !graph.HasShape(node.input(0)) ||
      !graph.HasShape(node.input(1)) || !graph.HasShape(node.input(2)) ||
      graph.GetShape(node.input(0)).Shape().Rank() != 3 ||
      graph.GetShape(node.input(1)).Shape().Rank() != 3 ||
      graph.GetShape(node.input(2)).Shape().Rank() != 3) {
    return false;
  }
  const auto &query_shape = graph.GetShape(node.input(0)).Shape();
  const auto &key_shape = graph.GetShape(node.input(1)).Shape();
  const auto &value_shape = graph.GetShape(node.input(2)).Shape();
  const AttributeProto *q_heads = FindAttribute(node, "q_num_heads");
  const AttributeProto *kv_heads = FindAttribute(node, "kv_num_heads");
  return query_shape[0] == key_shape[0] && key_shape[0] == value_shape[0] &&
         query_shape[1] == key_shape[1] && key_shape[1] == value_shape[1] && q_heads != nullptr &&
         kv_heads != nullptr && q_heads->i() > 0 && kv_heads->i() > 0 &&
         q_heads->i() != kv_heads->i() && q_heads->i() % kv_heads->i() == 0;
}

NodeProto MakeInt64Constant(const std::string &name, int64_t value) {
  NodeProto node = MakeNode("Constant", {}, {name});
  AttributeProto *attribute = node.add_attribute();
  attribute->set_name("value");
  attribute->set_type(AttributeProto::AttributeType::TENSOR);
  TensorProto &tensor = attribute->ref_t();
  tensor.set_data_type(TensorProto::DataType::INT64);
  tensor.ref_int64_data().push_back(value);
  return node;
}

NodeProto MakeCast(const std::string &input, const std::string &output, const std::string &name) {
  NodeProto node = MakeNode("Cast", {input}, {output}, "", name.c_str());
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "to",
                                     static_cast<int64_t>(TensorProto::DataType::INT32));
  return node;
}

bool HasInput(const NodeProto &node, std::size_t index) {
  return node.input_size() > index && !node.input(index).empty();
}

bool IsSupportedMatMulNBitsNode(GraphGraph &graph, const NodeProto &node) {
  if (node.domain() != kMicrosoftDomain || node.op_type() != "MatMulNBits" ||
      graph.Builder().OpsetVersion(kMicrosoftDomain) != 1 || node.input_size() < 3 ||
      node.input_size() > 6 || node.output_size() != 1 || node.output(0).empty() ||
      !HasInput(node, 0) || !HasInput(node, 1) || !HasInput(node, 2) || HasInput(node, 3) ||
      HasInput(node, 4) || HasInput(node, 5)) {
    return false;
  }
  static const std::unordered_set<std::string> supported_attributes = {
      "K", "N", "bits", "block_size", "accuracy_level", "weight_prepacked"};
  for (const AttributeProto &attribute : node.attribute()) {
    if (!supported_attributes.contains(attribute.name()) ||
        attribute.type() != AttributeProto::AttributeType::INT) {
      return false;
    }
  }
  const AttributeProto *k = FindAttribute(node, "K");
  const AttributeProto *n = FindAttribute(node, "N");
  const AttributeProto *block_size = FindAttribute(node, "block_size");
  const int64_t accuracy_level = GetIntAttributeOrDefault(node, "accuracy_level", 0);
  if (k == nullptr || n == nullptr || block_size == nullptr || k->i() <= 0 || n->i() <= 0 ||
      (GetIntAttributeOrDefault(node, "bits", 4) != 2 &&
       GetIntAttributeOrDefault(node, "bits", 4) != 4 &&
       GetIntAttributeOrDefault(node, "bits", 4) != 8) ||
      block_size->i() != 32 ||
      (accuracy_level != 0 && accuracy_level != 1 && accuracy_level != 4) ||
      GetIntAttributeOrDefault(node, "weight_prepacked", 0) != 0) {
    return false;
  }
  if (!graph.HasType(node.input(0)) || !IsNonDoubleFloating(graph.GetType(node.input(0))) ||
      !graph.HasType(node.input(2)) ||
      graph.GetType(node.input(2)) != graph.GetType(node.input(0)) ||
      !graph.HasType(node.output(0)) ||
      graph.GetType(node.output(0)) != graph.GetType(node.input(0))) {
    return false;
  }
  return graph.HasType(node.input(1)) && graph.GetType(node.input(1)) == sym_ns::TensorType::kUint8;
}

// Returns the Transpose producing ``value`` when it only swaps the last two axes of a
// floating-point tensor and feeds ``consumer`` alone; otherwise returns null.
const NodeProto *LastAxesTranspose(GraphGraph &graph, const std::string &value,
                                   const NodeProto &consumer) {
  const NodeProto *transpose = graph.NodeBefore(value);
  if (!IsDefaultNode(transpose, "Transpose", 1) || !HasOnlyConsumer(graph, *transpose, &consumer) ||
      !graph.HasType(transpose->input(0)) || !IsFloating(graph.GetType(transpose->input(0)))) {
    return nullptr;
  }
  for (const AttributeProto &attribute : transpose->attribute()) {
    if (attribute.name() != "perm") {
      return nullptr;
    }
  }
  const AttributeProto *perm = FindAttribute(*transpose, "perm");
  if (perm == nullptr) {
    // The default permutation reverses all axes, which only swaps the last two at rank two.
    return graph.HasShape(transpose->input(0)) &&
                   graph.GetShape(transpose->input(0)).Shape().Rank() == 2
               ? transpose
               : nullptr;
  }
  if (perm->type() != AttributeProto::AttributeType::INTS) {
    return nullptr;
  }
  const auto &axes = perm->ints();
  const std::size_t rank = axes.size();
  if (rank < 2 || axes[rank - 2] != static_cast<int64_t>(rank - 1) ||
      axes[rank - 1] != static_cast<int64_t>(rank - 2)) {
    return nullptr;
  }
  for (std::size_t axis = 0; axis + 2 < rank; ++axis) {
    if (axes[axis] != static_cast<int64_t>(axis)) {
      return nullptr;
    }
  }
  return transpose;
}

} // namespace

std::set<std::string> FusedMatMulFusionPattern::FastOpType() const { return {"MatMul"}; }

MatchResult FusedMatMulFusionPattern::Match(GraphGraph &graph, const NodeProto &candidate) const {
  if (!IsDefaultNode(&candidate, "MatMul", 2) || candidate.input(0).empty() ||
      candidate.input(1).empty()) {
    return NoMatch(candidate, "candidate is not a default-domain two-input MatMul");
  }
  if (candidate.input(0) == candidate.input(1)) {
    return NoMatch(candidate, "MatMul reads the same value twice");
  }
  const NodeProto *transpose_a = LastAxesTranspose(graph, candidate.input(0), candidate);
  const NodeProto *transpose_b = LastAxesTranspose(graph, candidate.input(1), candidate);
  if (transpose_a == nullptr && transpose_b == nullptr) {
    return NoMatch(candidate,
                   "no MatMul input is an exclusive floating Transpose of the last two axes");
  }
  return MatchResult{this, {transpose_a, transpose_b, &candidate}, nullptr};
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto>
FusedMatMulFusionPattern::Apply(GraphGraph &graph,
                                const std::vector<const NodeProto *> &nodes) const {
  if (nodes.size() != 3 || nodes[2] == nullptr || Match(graph, *nodes[2]).nodes != nodes) {
    throw BuilderError("FusedMatMulFusionPattern::Apply received an invalid match.");
  }
  const NodeProto &matmul = *nodes[2];
  const NodeProto *transpose_a = nodes[0];
  const NodeProto *transpose_b = nodes[1];
  const bool trans_a = transpose_a != nullptr;
  const bool trans_b = transpose_b != nullptr;
  NodeProto fused = MakeNode("FusedMatMul",
                             {trans_a ? transpose_a->input(0) : matmul.input(0),
                              trans_b ? transpose_b->input(0) : matmul.input(1)},
                             {matmul.output(0)}, kMicrosoftDomain,
                             ("FusedMatMulFusion--" + matmul.name()).c_str());
  if (trans_a) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(fused, "transA", int64_t{1});
  }
  if (trans_b) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(fused, "transB", int64_t{1});
  }
  graph.Builder().SetOpsetVersion(kMicrosoftDomain, 1);
  ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto> replacements;
  replacements.push_back(std::move(fused));
  return replacements;
}

std::set<std::string> BiasGeluFusionPattern::FastOpType() const { return {"Gelu"}; }

MatchResult BiasGeluFusionPattern::Match(GraphGraph &graph, const NodeProto &candidate) const {
  if (!IsDefaultNode(&candidate, "Gelu", 1) || !ExactGelu(candidate)) {
    return NoMatch(candidate, "candidate is not an exact default-domain Gelu");
  }
  const NodeProto *add = graph.NodeBefore(candidate.input(0));
  if (!IsDefaultNode(add, "Add", 2) || !HasOnlyConsumer(graph, *add, &candidate)) {
    return NoMatch(candidate, "Gelu input is not an exclusively consumed two-input Add");
  }
  if (!graph.HasShape(add->input(0)) || !graph.HasShape(add->input(1)) ||
      !graph.HasType(add->input(0)) ||
      graph.GetType(add->input(0)) != graph.GetType(add->input(1)) ||
      !IsFloating(graph.GetType(add->input(0)))) {
    return NoMatch(candidate, "Add input shapes or floating-point types are unavailable");
  }
  const auto &left = graph.GetShape(add->input(0)).Shape();
  const auto &right = graph.GetShape(add->input(1)).Shape();
  const bool left_bias = left.Rank() == 1 && right.Rank() > 1 && left[0] == right[right.Rank() - 1];
  const bool right_bias =
      right.Rank() == 1 && left.Rank() >= 1 && right[0] == left[left.Rank() - 1];
  if (!left_bias && !right_bias) {
    return NoMatch(candidate, "Add does not broadcast a rank-1 last-dimension bias");
  }
  return MatchResult{this, {add, &candidate}, nullptr};
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto>
BiasGeluFusionPattern::Apply(GraphGraph &graph, const std::vector<const NodeProto *> &nodes) const {
  if (nodes.size() != 2 || nodes[0] == nullptr || nodes[1] == nullptr ||
      Match(graph, *nodes[1]).pattern == nullptr) {
    throw BuilderError("BiasGeluFusionPattern::Apply received an invalid match.");
  }
  const NodeProto &add = *nodes[0];
  const NodeProto &gelu = *nodes[1];
  const auto &left = graph.GetShape(add.input(0)).Shape();
  const bool left_bias = left.Rank() == 1 && graph.GetShape(add.input(1)).Shape().Rank() > 1;
  const std::string &input = add.input(left_bias ? 1 : 0);
  const std::string &bias = add.input(left_bias ? 0 : 1);
  graph.Builder().SetOpsetVersion(kMicrosoftDomain, 1);
  ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto> replacements;
  replacements.push_back(MakeNode("BiasGelu", {input, bias}, {gelu.output(0)}, kMicrosoftDomain,
                                  ("BiasGeluFusion--" + gelu.name()).c_str()));
  return replacements;
}

std::set<std::string> CDistFusionPattern::FastOpType() const { return {"ReduceSum"}; }

MatchResult CDistFusionPattern::Match(GraphGraph &graph, const NodeProto &candidate) const {
  if (!IsDefaultNode(&candidate, "ReduceSum", candidate.input_size()) ||
      (candidate.input_size() != 1 && candidate.input_size() != 2) ||
      !ReadsAxis(graph, candidate, -1) || !KeepDims(candidate, 0)) {
    return NoMatch(candidate, "candidate is not ReduceSum over the last axis");
  }
  const NodeProto *square = graph.NodeBefore(candidate.input(0));
  if (!IsDefaultNode(square, "Mul", 2) || square->input(0) != square->input(1) ||
      !HasOnlyConsumer(graph, *square, &candidate)) {
    return NoMatch(candidate, "ReduceSum input is not an exclusively consumed self-Mul");
  }
  const NodeProto *sub = graph.NodeBefore(square->input(0));
  if (!IsDefaultNode(sub, "Sub", 2) || !HasOnlyConsumer(graph, *sub, square)) {
    return NoMatch(candidate, "squared value is not produced by an exclusively consumed Sub");
  }
  const NodeProto *a_unsqueeze = graph.NodeBefore(sub->input(0));
  const NodeProto *b_unsqueeze = graph.NodeBefore(sub->input(1));
  if (!IsDefaultNode(a_unsqueeze, "Unsqueeze",
                     a_unsqueeze == nullptr ? 0 : a_unsqueeze->input_size()) ||
      !IsDefaultNode(b_unsqueeze, "Unsqueeze",
                     b_unsqueeze == nullptr ? 0 : b_unsqueeze->input_size()) ||
      (a_unsqueeze->input_size() != 1 && a_unsqueeze->input_size() != 2) ||
      (b_unsqueeze->input_size() != 1 && b_unsqueeze->input_size() != 2) ||
      !ReadsAxis(graph, *a_unsqueeze, 1) || !ReadsAxis(graph, *b_unsqueeze, 0) ||
      !HasOnlyConsumer(graph, *a_unsqueeze, sub) || !HasOnlyConsumer(graph, *b_unsqueeze, sub)) {
    return NoMatch(candidate, "Sub inputs are not exclusive Unsqueeze(A, 1) and Unsqueeze(B, 0)");
  }
  if (!graph.HasShape(a_unsqueeze->input(0)) || !graph.HasShape(b_unsqueeze->input(0)) ||
      graph.GetShape(a_unsqueeze->input(0)).Shape().Rank() != 2 ||
      graph.GetShape(b_unsqueeze->input(0)).Shape().Rank() != 2) {
    return NoMatch(candidate, "CDist source inputs are not known rank-2 tensors");
  }
  return MatchResult{this, {a_unsqueeze, b_unsqueeze, sub, square, &candidate}, nullptr};
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto>
CDistFusionPattern::Apply(GraphGraph &graph, const std::vector<const NodeProto *> &nodes) const {
  if (nodes.size() != 5 || nodes[0] == nullptr || nodes[1] == nullptr || nodes[4] == nullptr ||
      Match(graph, *nodes[4]).pattern == nullptr) {
    throw BuilderError("CDistFusionPattern::Apply received an invalid match.");
  }
  graph.Builder().SetOpsetVersion(kMicrosoftDomain, 1);
  NodeProto replacement =
      MakeNode("CDist", {nodes[0]->input(0), nodes[1]->input(0)}, {nodes[4]->output(0)},
               kMicrosoftDomain, ("CDistFusion--" + nodes[4]->name()).c_str());
  ONNX_LIGHT_NAMESPACE::AddAttribute(replacement, "metric", std::string("sqeuclidean"));
  ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto> replacements;
  replacements.push_back(std::move(replacement));
  return replacements;
}

std::set<std::string> GroupQueryAttentionFusionPattern::FastOpType() const { return {"Attention"}; }

MatchResult GroupQueryAttentionFusionPattern::Match(GraphGraph &graph,
                                                    const NodeProto &candidate) const {
  if (!IsRank3GroupedAttention(graph, candidate)) {
    return NoMatch(candidate, "candidate is not a rank-3 grouped ai.onnx::Attention");
  }
  return MatchResult{this, {&candidate}, nullptr};
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto>
GroupQueryAttentionFusionPattern::Apply(GraphGraph &graph,
                                        const std::vector<const NodeProto *> &nodes) const {
  if (nodes.size() != 1 || nodes[0] == nullptr || Match(graph, *nodes[0]).pattern == nullptr) {
    throw BuilderError("GroupQueryAttentionFusionPattern::Apply received an invalid match.");
  }
  const NodeProto &attention = *nodes[0];
  const std::string prefix = "GroupQueryAttentionFusion--" + attention.output(0);
  const std::string key_shape = prefix + "-key-shape";
  const std::string sequence_length = prefix + "-sequence-length";
  const std::string batch_shape = prefix + "-batch-shape";
  const std::string batch_size = prefix + "-batch-size";
  const std::string one = prefix + "-one";
  const std::string zero = prefix + "-zero";
  const std::string axes = prefix + "-axes";
  const std::string batch_dims = prefix + "-batch-dims";
  const std::string seqlen_value = prefix + "-seqlen-value";
  const std::string seqlen_value_int32 = prefix + "-seqlen-value-int32";
  const std::string sequence_length_int32 = prefix + "-sequence-length-int32";
  const std::string seqlens_k = prefix + "-seqlens-k";
  ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto> replacements;
  replacements.push_back(MakeInt64Constant(zero, 0));
  replacements.push_back(MakeInt64Constant(one, 1));
  replacements.push_back(MakeInt64Constant(axes, 0));
  replacements.push_back(
      MakeNode("Shape", {attention.input(1)}, {key_shape}, "", (prefix + "-ShapeKey").c_str()));
  replacements.push_back(MakeNode("Gather", {key_shape, one}, {sequence_length}, "",
                                  (prefix + "-GatherSequence").c_str()));
  replacements.push_back(
      MakeNode("Shape", {attention.input(0)}, {batch_shape}, "", (prefix + "-ShapeQuery").c_str()));
  replacements.push_back(
      MakeNode("Gather", {batch_shape, zero}, {batch_size}, "", (prefix + "-GatherBatch").c_str()));
  replacements.push_back(MakeNode("Unsqueeze", {batch_size, axes}, {batch_dims}, "",
                                  (prefix + "-UnsqueezeBatch").c_str()));
  replacements.push_back(MakeNode("Sub", {sequence_length, one}, {seqlen_value}, "",
                                  (prefix + "-SubtractOne").c_str()));
  replacements.push_back(
      MakeCast(seqlen_value, seqlen_value_int32, prefix + "-CastSequenceMinusOne"));
  replacements.push_back(
      MakeCast(sequence_length, sequence_length_int32, prefix + "-CastSequenceLength"));
  replacements.push_back(MakeNode("Expand", {seqlen_value_int32, batch_dims}, {seqlens_k}, "",
                                  (prefix + "-ExpandSequence").c_str()));
  NodeProto gqa = MakeNode("GroupQueryAttention",
                           {attention.input(0), attention.input(1), attention.input(2), "", "",
                            seqlens_k, sequence_length_int32},
                           {attention.output(0)}, kMicrosoftDomain, prefix.c_str());
  ONNX_LIGHT_NAMESPACE::AddAttribute(gqa, "num_heads",
                                     FindAttribute(attention, "q_num_heads")->i());
  ONNX_LIGHT_NAMESPACE::AddAttribute(gqa, "kv_num_heads",
                                     FindAttribute(attention, "kv_num_heads")->i());
  ONNX_LIGHT_NAMESPACE::AddAttribute(gqa, "causal",
                                     GetIntAttributeOrDefault(attention, "is_causal", 0));
  if (const AttributeProto *scale = FindAttribute(attention, "scale"); scale != nullptr) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(gqa, "scale", scale->f());
  }
  if (const AttributeProto *softcap = FindAttribute(attention, "softcap"); softcap != nullptr) {
    ONNX_LIGHT_NAMESPACE::AddAttribute(gqa, "softcap", softcap->f());
  }
  replacements.push_back(std::move(gqa));
  graph.Builder().SetOpsetVersion(kMicrosoftDomain, 1);
  return replacements;
}

std::set<std::string> LinearAttentionFusionPattern::FastOpType() const {
  return {"LinearAttention"};
}

MatchResult LinearAttentionFusionPattern::Match(GraphGraph &graph,
                                                const NodeProto &candidate) const {
  if ((candidate.domain() != "" && candidate.domain() != "ai.onnx") ||
      candidate.op_type() != "LinearAttention" || candidate.input_size() < 3 ||
      candidate.input_size() > 6 || candidate.output_size() != 2 || candidate.output(0).empty() ||
      candidate.output(1).empty()) {
    return NoMatch(candidate, "candidate is not an ai.onnx::LinearAttention");
  }
  for (const std::string &input : candidate.input()) {
    if (!input.empty() &&
        (!graph.HasType(input) || graph.GetType(input) != sym_ns::TensorType::kFloat)) {
      return NoMatch(candidate, "Microsoft CPU LinearAttention requires FLOAT inputs");
    }
  }
  const AttributeProto *q_heads = FindAttribute(candidate, "q_num_heads");
  const AttributeProto *kv_heads = FindAttribute(candidate, "kv_num_heads");
  if (q_heads == nullptr || kv_heads == nullptr || q_heads->i() <= 0 || kv_heads->i() <= 0 ||
      q_heads->i() % kv_heads->i() != 0) {
    return NoMatch(candidate, "head-count attributes are not in the compatible ONNX subset");
  }
  return MatchResult{this, {&candidate}, nullptr};
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto>
LinearAttentionFusionPattern::Apply(GraphGraph &graph,
                                    const std::vector<const NodeProto *> &nodes) const {
  if (nodes.size() != 1 || nodes[0] == nullptr || Match(graph, *nodes[0]).pattern == nullptr) {
    throw BuilderError("LinearAttentionFusionPattern::Apply received an invalid match.");
  }
  NodeProto replacement = *nodes[0];
  replacement.set_domain(kMicrosoftDomain);
  replacement.set_name("LinearAttentionFusion--" + nodes[0]->name());
  graph.Builder().SetOpsetVersion(kMicrosoftDomain, 1);
  ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto> replacements;
  replacements.push_back(std::move(replacement));
  return replacements;
}

std::set<std::string> MatMulNBitsBiasFusionPattern::FastOpType() const { return {"Add"}; }

MatchResult MatMulNBitsBiasFusionPattern::Match(GraphGraph &graph,
                                                const NodeProto &candidate) const {
  if (!IsDefaultNode(&candidate, "Add", 2)) {
    return NoMatch(candidate, "candidate is not a two-input default-domain Add");
  }
  const NodeProto *left = graph.NodeBefore(candidate.input(0));
  const NodeProto *right = graph.NodeBefore(candidate.input(1));
  const NodeProto *matmul = left != nullptr && left->op_type() == "MatMulNBits" ? left : right;
  if (matmul == nullptr || !IsSupportedMatMulNBitsNode(graph, *matmul) ||
      !HasOnlyConsumer(graph, *matmul, &candidate)) {
    return NoMatch(candidate, "Add does not exclusively consume a supported MatMulNBits");
  }
  const std::string &bias = candidate.input(candidate.input(0) == matmul->output(0) ? 1 : 0);
  if (!graph.HasType(bias) || graph.GetType(bias) != graph.GetType(matmul->input(0)) ||
      !graph.HasShape(bias) || graph.GetShape(bias).Shape().Rank() != 1) {
    return NoMatch(candidate, "bias must be rank 1 and match the MatMulNBits activation type");
  }
  const int64_t n = FindAttribute(*matmul, "N")->i();
  const sym_ns::SymDim &bias_size = graph.GetShape(bias).Shape()[0];
  if (bias_size.IsInt() && bias_size.AsInt() != n) {
    return NoMatch(candidate, "bias length does not match N");
  }
  return MatchResult{this, {matmul, &candidate}, nullptr};
}

ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto>
MatMulNBitsBiasFusionPattern::Apply(GraphGraph &graph,
                                    const std::vector<const NodeProto *> &nodes) const {
  if (nodes.size() != 2 || nodes[0] == nullptr || nodes[1] == nullptr ||
      Match(graph, *nodes[1]).pattern == nullptr) {
    throw BuilderError("MatMulNBitsBiasFusionPattern::Apply received an invalid match.");
  }
  NodeProto replacement = *nodes[0];
  while (replacement.input_size() < 6) {
    replacement.add_input("");
  }
  replacement.ref_input()[5] = nodes[1]->input(nodes[1]->input(0) == nodes[0]->output(0) ? 1 : 0);
  replacement.ref_output()[0] = nodes[1]->output(0);
  replacement.set_name("MatMulNBitsBiasFusion--" + nodes[1]->name());
  graph.Builder().SetOpsetVersion(kMicrosoftDomain, 1);
  ONNX_LIGHT_NAMESPACE::utils::RepeatedProtoField<NodeProto> replacements;
  replacements.push_back(std::move(replacement));
  return replacements;
}

void RegisterCustomOperatorPatterns() {
  static std::once_flag once;
  std::call_once(once, [] {
    builder_ns::RegisterPattern("MicrosoftBiasGelu",
                                [] { return std::make_unique<BiasGeluFusionPattern>(); });
    builder_ns::RegisterPattern("MicrosoftCDist",
                                [] { return std::make_unique<CDistFusionPattern>(); });
    builder_ns::RegisterPattern("MicrosoftFusedMatMul",
                                [] { return std::make_unique<FusedMatMulFusionPattern>(); });
    builder_ns::RegisterPattern("MicrosoftGroupQueryAttention", [] {
      return std::make_unique<GroupQueryAttentionFusionPattern>();
    });
    builder_ns::RegisterPattern("MicrosoftLinearAttention",
                                [] { return std::make_unique<LinearAttentionFusionPattern>(); });
    builder_ns::RegisterPattern("MicrosoftMatMulNBitsBias",
                                [] { return std::make_unique<MatMulNBitsBiasFusionPattern>(); });
    builder_ns::RegisterPattern("MicrosoftNormalizationCast", [] {
      return std::make_unique<NormalizationCastEliminationPattern>();
    });
    builder_ns::RegisterPattern("MicrosoftMoE",
                                [] { return std::make_unique<MoEFusionPattern>(); });
  });
}

} // namespace onnx_light_cpu
