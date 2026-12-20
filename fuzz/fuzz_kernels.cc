// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Structured libFuzzer harness for the registered onnx-light-cpu kernels.
//
// The first byte selects an operator. The following bytes choose the element
// type, a bounded shape, attributes, and tensor values. Each generated node is
// executed twice: once with the onnx-light built-in kernel and once with the
// onnx-light-cpu kernel registered on the session. Results must have the same
// dtype and shape, and values must agree within the kernel tolerance. Inputs
// rejected by onnx-light are expected validation errors.

#include "fuzz_common.h"

#include <array>
#include <functional>
#include <numeric>

namespace {

using namespace onnx_light_cpu_fuzz;

constexpr int64_t kMaxElements = 4096;

constexpr std::array<DataType, 4> kFloatTypes = {DataType::FLOAT, DataType::DOUBLE,
                                                 DataType::FLOAT16, DataType::BFLOAT16};
constexpr std::array<DataType, 13> kNumericTypes = {
    DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16, DataType::INT8,
    DataType::UINT8, DataType::INT16,  DataType::UINT16,  DataType::INT32,    DataType::UINT32,
    DataType::INT64, DataType::UINT64, DataType::BOOL};

NodeProto MakeNode(const std::string &op_type, std::size_t inputs, std::size_t outputs = 1) {
  NodeProto node;
  node.set_op_type(op_type);
  for (std::size_t i = 0; i < inputs; ++i) {
    node.add_input("x" + std::to_string(i));
  }
  for (std::size_t i = 0; i < outputs; ++i) {
    node.add_output("y" + std::to_string(i));
  }
  return node;
}

void AddInput(Case &c, Tensor tensor) {
  const std::string name = c.node.input(static_cast<int>(c.inputs.size()));
  tensor.name = name;
  c.inputs.emplace_back(name, std::move(tensor));
}

Dims AnyDims(Reader &reader, std::size_t max_rank = 4, bool allow_empty = true) {
  return RandomDims(reader, static_cast<std::size_t>(reader.Range(0, max_rank)), kMaxElements,
                    allow_empty);
}

int64_t RandomAxis(Reader &reader, int64_t rank, Case &c) {
  if (reader.OneIn(32)) {
    c.invalid = true;
    return reader.Bool() ? rank : -rank - 1;
  }
  return reader.Range(-rank, rank - 1);
}

// ---------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------

Case Unary(Reader &reader, const std::string &op) {
  Case c;
  c.node = MakeNode(op, 1);
  c.opset = 13;
  DataType type = PickType(reader, op, kFloatTypes);
  ValueSpec spec;
  spec.specials = true;
  c.tolerance = {1.0e-5, 1.0e-6};
  if (op == "Abs") {
    type = PickType(reader, op,
                    std::array<DataType, 8>{DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16,
                                            DataType::BFLOAT16, DataType::INT8, DataType::INT16,
                                            DataType::INT32, DataType::INT64});
    spec.lo = -1.0e4;
    spec.hi = 1.0e4;
    c.tolerance = {0, 0, true};
  } else if (op == "Exp") {
    spec.lo = -90.0;
    spec.hi = 90.0;
  } else if (op == "Log") {
    spec.lo = -1.0;
    spec.hi = 1.0e4;
  } else if (op == "Tanh") {
    spec.lo = -12.0;
    spec.hi = 12.0;
  } else if (op == "Sigmoid") {
    spec.lo = -90.0;
    spec.hi = 90.0;
  } else if (op == "Not") {
    type = DataType::BOOL;
  }
  AddInput(c, MakeTensor(reader, "", type, AnyDims(reader), spec));
  return c;
}

Case Binary(Reader &reader, const std::string &op) {
  Case c;
  c.node = MakeNode(op, 2);
  c.opset = 18;
  const bool comparison = op == "Equal" || op == "Greater" || op == "GreaterOrEqual" ||
                          op == "Less" || op == "LessOrEqual";
  const bool logical = op == "And" || op == "Or" || op == "Xor";
  const bool bitwise = op == "BitwiseAnd" || op == "BitwiseOr" || op == "BitwiseXor";
  DataType type;
  if (logical) {
    type = DataType::BOOL;
  } else if (op == "BitShift") {
    type = PickType(reader, op,
                    std::array<DataType, 4>{DataType::UINT8, DataType::UINT16, DataType::UINT32,
                                            DataType::UINT64});
  } else if (bitwise) {
    type = PickType(reader, op,
                    std::array<DataType, 8>{DataType::INT8, DataType::UINT8, DataType::INT16,
                                            DataType::UINT16, DataType::INT32, DataType::UINT32,
                                            DataType::INT64, DataType::UINT64});
  } else if (op == "Pow" || op == "PRelu") {
    type = PickType(reader, op, kFloatTypes);
  } else {
    type = PickType(reader, op,
                    std::array<DataType, 10>{DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16,
                                             DataType::BFLOAT16, DataType::INT8, DataType::UINT8,
                                             DataType::INT16, DataType::INT32, DataType::INT64,
                                             DataType::UINT64});
  }

  Dims a = AnyDims(reader);
  Dims b = BroadcastPartner(reader, a);
  if (op == "PRelu") {
    // Slope broadcasts unidirectionally to X.
    for (int64_t &dim : b) {
      if (dim > 1 && reader.OneIn(2)) {
        dim = 1;
      }
    }
  } else if (reader.Bool()) {
    std::swap(a, b);
  }
  Dims out;
  if (!BroadcastShape(a, b, out) || Product(out) > 4 * kMaxElements ||
      (op == "PRelu" && out != a)) {
    c.invalid = true;
  }

  ValueSpec spec;
  spec.lo = -1.0e3;
  spec.hi = 1.0e3;
  spec.specials = true;
  int64_t integer_limit = 0;
  c.tolerance = {1.0e-6, 0.0};
  if (op == "Div" || op == "Mod") {
    integer_limit = 100;
  }
  if (op == "Mod") {
    spec.specials = false;
    if (IsFloating(type)) {
      AddInt(c.node, "fmod", 1);
    } else {
      AddInt(c.node, "fmod", reader.Bool() ? 1 : 0);
    }
  } else if (op == "Pow") {
    spec = {0.0, 8.0, false, true};
    c.tolerance = {1.0e-4, 1.0e-6};
  } else if (op == "BitShift") {
    AddString(c.node, "direction", reader.Bool() ? "LEFT" : "RIGHT");
  }
  Tensor ta = MakeTensor(reader, "", type, a, spec, integer_limit);
  ValueSpec spec_b = spec;
  if (op == "Pow") {
    spec_b = {-3.0, 3.0, true, false};
  }
  Tensor tb = MakeTensor(reader, "", type, b, spec_b, integer_limit);
  if (op == "BitShift") {
    const std::size_t bits = 8 * ElementBytes(type);
    for (int64_t i = 0; i < tb.element_count(); ++i) {
      uint64_t amount = reader.Byte() % bits;
      if (reader.OneIn(64)) {
        amount = bits + reader.Byte() % 3; // Out-of-range shift amount.
        c.invalid = true;
      }
      std::memcpy(tb.mutable_bytes() + i * ElementBytes(type), &amount, ElementBytes(type));
    }
  }
  if ((op == "Div" || op == "Mod") && !IsFloating(type)) {
    // Integer division by zero is undefined; replace zero divisors.
    const std::size_t width = ElementBytes(type);
    for (int64_t i = 0; i < tb.element_count(); ++i) {
      uint8_t *element = tb.mutable_bytes() + i * width;
      if (std::all_of(element, element + width, [](uint8_t v) { return v == 0; })) {
        element[0] = 1;
      }
    }
  }
  if (comparison || logical || bitwise || op == "BitShift") {
    c.tolerance = {};
  }
  AddInput(c, std::move(ta));
  AddInput(c, std::move(tb));
  return c;
}

Case Variadic(Reader &reader, const std::string &op) {
  const std::size_t count = static_cast<std::size_t>(reader.Range(1, 4));
  Case c;
  c.node = MakeNode(op, count);
  c.opset = 13;
  DataType type =
      op == "Mean"
          ? PickType(reader, op, kFloatTypes)
          : PickType(reader, op,
                     std::array<DataType, 6>{DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16,
                                             DataType::BFLOAT16, DataType::INT32, DataType::INT64});
  const Dims base = AnyDims(reader);
  ValueSpec spec{-64.0, 64.0, true, op == "Min" || op == "Max"};
  c.tolerance = {1.0e-6, 0.0};
  Dims out = base;
  for (std::size_t i = 0; i < count; ++i) {
    const Dims dims = i == 0 ? base : BroadcastPartner(reader, base);
    Dims merged;
    if (!BroadcastShape(out, dims, merged)) {
      c.invalid = true;
    } else {
      out = merged;
    }
    AddInput(c, MakeTensor(reader, "", type, dims, spec, 1000));
  }
  return c;
}

Case Softmax(Reader &reader) {
  Case c;
  c.node = MakeNode("Softmax", 1);
  c.opset = 13;
  const DataType type = PickType(reader, "Softmax", kFloatTypes);
  const Dims dims =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements, true);
  AddInt(c.node, "axis", RandomAxis(reader, static_cast<int64_t>(dims.size()), c));
  c.tolerance = {1.0e-5, 1.0e-6};
  AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-30.0, 30.0, false, false}));
  return c;
}

// ---------------------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------------------

int64_t MatrixDim(Reader &reader) {
  const uint8_t selector = reader.Byte();
  if (selector < 16) {
    return 0;
  }
  if (selector >= 224) {
    return reader.Range(17, 70);
  }
  return 1 + selector % 17;
}

Case MatMul(Reader &reader) {
  Case c;
  c.node = MakeNode("MatMul", 2);
  c.opset = 13;
  const DataType type = PickType(reader, "MatMul", kFloatTypes);
  int64_t m = MatrixDim(reader), k = MatrixDim(reader), n = MatrixDim(reader);
  while (m * k > kMaxElements || k * n > kMaxElements || m * n > kMaxElements) {
    m = std::max<int64_t>(1, m / 2);
    k = std::max<int64_t>(1, k / 2);
    n = std::max<int64_t>(1, n / 2);
  }
  Dims a, b;
  switch (reader.Byte() % 5) {
  case 0:
    a = {k};
    b = {k};
    break;
  case 1:
    a = {k};
    b = {k, n};
    break;
  case 2:
    a = {m, k};
    b = {k};
    break;
  case 3:
    a = {m, k};
    b = {k, n};
    break;
  default: {
    // Batched product with broadcasting batch dimensions.
    const int64_t batch = reader.Range(1, 3);
    a = {batch, m, k};
    b = {reader.Bool() ? int64_t{1} : batch, k, n};
    if (reader.Bool()) {
      b.erase(b.begin());
    }
    if (reader.Bool()) {
      a.insert(a.begin(), 2);
    }
    break;
  }
  }
  if (reader.OneIn(48) && b.size() >= 2) {
    b[b.size() - 2] += 1; // Mismatched inner dimension.
    c.invalid = true;
  }
  // Batch dimensions lead; collapsing them bounds every operand.
  for (std::size_t i = 0; i + 2 < a.size() && Product(a) > kMaxElements; ++i) {
    a[i] = 1;
  }
  for (std::size_t i = 0; i + 2 < b.size() && Product(b) > kMaxElements; ++i) {
    b[i] = 1;
  }
  // Quarter values keep float32 accumulations exact for any order.
  c.tolerance = {1.0e-6, 1.0e-4 * static_cast<double>(k + 1)};
  if (type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
    c.tolerance.atol = (type == DataType::FLOAT16 ? 2.0e-2 : 2.0e-1) * static_cast<double>(k + 1);
  }
  ValueSpec spec{-4.0, 4.0, true, false};
  AddInput(c, MakeTensor(reader, "", type, a, spec));
  AddInput(c, MakeTensor(reader, "", type, b, spec));
  return c;
}

Case Gemm(Reader &reader) {
  Case c;
  const bool with_c = reader.Byte() % 4 != 0;
  c.node = MakeNode("Gemm", with_c ? 3 : 2);
  c.opset = 13;
  const DataType type = PickType(reader, "Gemm", kFloatTypes);
  int64_t m = MatrixDim(reader), k = MatrixDim(reader), n = MatrixDim(reader);
  while (m * k > kMaxElements || k * n > kMaxElements || m * n > kMaxElements) {
    m = std::max<int64_t>(1, m / 2);
    k = std::max<int64_t>(1, k / 2);
    n = std::max<int64_t>(1, n / 2);
  }
  const bool trans_a = reader.Bool();
  const bool trans_b = reader.Bool();
  constexpr float kScales[] = {1.0f, 0.5f, -2.0f, 0.0f, 0.25f};
  const float alpha = kScales[reader.Byte() % 5];
  const float beta = kScales[reader.Byte() % 5];
  if (trans_a) {
    AddInt(c.node, "transA", 1);
  }
  if (trans_b) {
    AddInt(c.node, "transB", 1);
  }
  AddFloat(c.node, "alpha", alpha);
  AddFloat(c.node, "beta", beta);
  ValueSpec spec{-4.0, 4.0, true, false};
  Dims a = trans_a ? Dims{k, m} : Dims{m, k};
  Dims b = trans_b ? Dims{n, k} : Dims{k, n};
  if (reader.OneIn(48)) {
    a[trans_a ? 0 : 1] += 1;
    c.invalid = true;
  }
  AddInput(c, MakeTensor(reader, "", type, a, spec));
  AddInput(c, MakeTensor(reader, "", type, b, spec));
  if (with_c) {
    Dims cd;
    switch (reader.Byte() % 6) {
    case 0:
      cd = {};
      break;
    case 1:
      cd = {n};
      break;
    case 2:
      cd = {1, n};
      break;
    case 3:
      cd = {m, 1};
      break;
    case 4:
      cd = {m, n};
      break;
    default:
      cd = {1};
      break;
    }
    AddInput(c, MakeTensor(reader, "", type, cd, spec));
  }
  c.tolerance = {1.0e-6, 1.0e-4 * static_cast<double>(k + 1)};
  if (type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
    c.tolerance.atol = (type == DataType::FLOAT16 ? 2.0e-2 : 2.0e-1) * static_cast<double>(k + 1);
  }
  return c;
}

// ---------------------------------------------------------------------------
// Reductions and normalizations
// ---------------------------------------------------------------------------

std::vector<int64_t> RandomAxes(Reader &reader, int64_t rank, Case &c, bool allow_empty) {
  std::vector<int64_t> axes;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (reader.Bool()) {
      axes.push_back(reader.Bool() ? axis : axis - rank);
    }
  }
  if (axes.empty() && !allow_empty && rank > 0) {
    axes.push_back(reader.Range(0, rank - 1));
  }
  if (reader.OneIn(32)) {
    axes.push_back(axes.empty() ? rank : axes.front()); // Out of range or duplicate.
    c.invalid = true;
  }
  for (std::size_t i = 1; i < axes.size(); ++i) {
    if (reader.Bool()) {
      std::swap(axes[i - 1], axes[i]);
    }
  }
  return axes;
}

Case ReduceSum(Reader &reader) {
  Case c;
  const bool with_axes = reader.Byte() % 4 != 0;
  c.node = MakeNode("ReduceSum", with_axes ? 2 : 1);
  c.opset = 13;
  const DataType type = PickType(reader, "ReduceSum", std::array<DataType, 1>{DataType::INT64});
  const Dims dims = AnyDims(reader, 5);
  AddInt(c.node, "keepdims", reader.Bool() ? 1 : 0);
  if (reader.Bool()) {
    AddInt(c.node, "noop_with_empty_axes", 1);
  }
  std::vector<int64_t> axes;
  if (with_axes) {
    axes = RandomAxes(reader, static_cast<int64_t>(dims.size()), c, true);
  }
  c.tolerance = {1.0e-6, 1.0e-5 * static_cast<double>(Product(dims) + 1)};
  AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-8.0, 8.0, true, false}, 1000));
  if (with_axes) {
    AddInput(c, MakeInt64("", {static_cast<int64_t>(axes.size())}, axes));
  }
  return c;
}

Case Normalization(Reader &reader, const std::string &op) {
  Case c;
  const DataType type = PickType(reader, op, kFloatTypes);
  // Quarter values make constant groups exact; otherwise rounding of the
  // mean is amplified by 1/sqrt(epsilon) and dominates the comparison.
  const ValueSpec spec{-4.0, 4.0, true, false};
  c.tolerance = {1.0e-3, 1.0e-3};
  if (op == "MeanVarianceNormalization") {
    // The ONNX definition computes E[x^2] - E[x]^2, whose cancellation the
    // float32 reference does not compensate.
    c.tolerance = {2.0e-2, 2.0e-2};
  }
  if (type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
    // Intermediate products up to |scale| * |x_hat| ~ 16 may be rounded to the
    // element type before the bias cancels them.
    c.tolerance.atol = std::max(c.tolerance.atol, type == DataType::FLOAT16 ? 1.6e-2 : 1.3e-1);
  }
  if (op == "LayerNormalization" || op == "RMSNormalization") {
    const bool with_bias = op == "LayerNormalization" && reader.Bool();
    c.node = MakeNode(op, with_bias ? 3 : 2);
    c.opset = op == "LayerNormalization" ? 17 : 23;
    const Dims dims =
        RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements, true);
    const auto rank = static_cast<int64_t>(dims.size());
    const int64_t axis = RandomAxis(reader, rank, c);
    AddInt(c.node, "axis", axis);
    AddFloat(c.node, "epsilon", reader.Bool() ? 1.0e-5f : 1.0e-2f);
    const int64_t start = axis < 0 ? std::max<int64_t>(0, axis + rank) : std::min(axis, rank);
    const Dims scale(dims.begin() + start, dims.end());
    AddInput(c, MakeTensor(reader, "", type, dims, spec));
    AddInput(c, MakeTensor(reader, "", type, scale, spec));
    if (with_bias) {
      AddInput(c, MakeTensor(reader, "", type, scale, spec));
    }
    return c;
  }
  // Channel-wise normalizations: X is [N, C, D...].
  Dims dims = RandomDims(
      reader, static_cast<std::size_t>(reader.Range(op == "BatchNormalization" ? 2 : 3, 4)),
      kMaxElements, false);
  const int64_t channels = dims[1];
  if (op == "BatchNormalization") {
    c.node = MakeNode(op, 5);
    c.opset = 15;
    AddFloat(c.node, "epsilon", 1.0e-5f);
    AddInput(c, MakeTensor(reader, "", type, dims, spec));
    for (int i = 0; i < 3; ++i) {
      AddInput(c, MakeTensor(reader, "", type, {channels}, spec));
    }
    AddInput(c, MakeTensor(reader, "", type, {channels}, ValueSpec{0.25, 4.0, false, false}));
  } else if (op == "InstanceNormalization") {
    c.node = MakeNode(op, 3);
    c.opset = 6;
    AddInput(c, MakeTensor(reader, "", type, dims, spec));
    AddInput(c, MakeTensor(reader, "", type, {channels}, spec));
    AddInput(c, MakeTensor(reader, "", type, {channels}, spec));
  } else if (op == "GroupNormalization") {
    c.node = MakeNode(op, 3);
    c.opset = 21;
    std::vector<int64_t> divisors;
    for (int64_t g = 1; g <= channels; ++g) {
      if (channels % g == 0) {
        divisors.push_back(g);
      }
    }
    AddInt(c.node, "num_groups", divisors[reader.Byte() % divisors.size()]);
    AddInput(c, MakeTensor(reader, "", type, dims, spec));
    AddInput(c, MakeTensor(reader, "", type, {channels}, spec));
    AddInput(c, MakeTensor(reader, "", type, {channels}, spec));
  } else if (op == "LpNormalization") {
    c.node = MakeNode(op, 1);
    c.opset = 1;
    AddInt(c.node, "axis", RandomAxis(reader, static_cast<int64_t>(dims.size()), c));
    AddInt(c.node, "p", reader.Bool() ? 1 : 2);
    AddInput(c, MakeTensor(reader, "", type, dims, spec));
  } else {
    c.node = MakeNode(op, 1);
    c.opset = 13;
    AddInts(c.node, "axes", RandomAxes(reader, static_cast<int64_t>(dims.size()), c, false));
    AddInput(c, MakeTensor(reader, "", type, dims, spec));
  }
  return c;
}

// ---------------------------------------------------------------------------
// Data movement
// ---------------------------------------------------------------------------

Case Gather(Reader &reader) {
  Case c;
  c.node = MakeNode("Gather", 2);
  c.opset = 13;
  c.tolerance.bitwise = true;
  const DataType type = PickType(reader, "Gather", kNumericTypes);
  const Dims dims =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements, true);
  const auto rank = static_cast<int64_t>(dims.size());
  const int64_t axis = RandomAxis(reader, rank, c);
  AddInt(c.node, "axis", axis);
  const int64_t dim = axis >= -rank && axis < rank ? dims[axis < 0 ? axis + rank : axis] : 1;
  const Dims index_dims =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(0, 2)), 64, true);
  std::vector<int64_t> indices(static_cast<std::size_t>(Product(index_dims)));
  for (int64_t &index : indices) {
    index = dim > 0 ? reader.Range(-dim, dim - 1) : 0;
    if (dim == 0 || reader.OneIn(64)) {
      index = dim + reader.Range(0, 2);
      c.invalid = true;
    }
  }
  AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-100.0, 100.0, false, true}));
  if (reader.Bool()) {
    std::vector<int32_t> narrow(indices.begin(), indices.end());
    AddInput(c, Tensor::From<int32_t>("", rt::Shape(index_dims), narrow));
  } else {
    AddInput(c, MakeInt64("", index_dims, indices));
  }
  return c;
}

Case Concat(Reader &reader) {
  const std::size_t count = static_cast<std::size_t>(reader.Range(1, 4));
  Case c;
  c.node = MakeNode("Concat", count);
  c.opset = 13;
  c.tolerance.bitwise = true;
  const DataType type = PickType(reader, "Concat", kNumericTypes);
  const Dims base =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements / 4, true);
  const auto rank = static_cast<int64_t>(base.size());
  int64_t axis = RandomAxis(reader, rank, c);
  AddInt(c.node, "axis", axis);
  const int64_t normalized = axis < 0 ? axis + rank : axis;
  Dims first_dims;
  for (std::size_t i = 0; i < count; ++i) {
    Dims dims = base;
    if (normalized >= 0 && normalized < rank) {
      dims[normalized] = reader.Range(0, 9);
    }
    if (reader.OneIn(64) && !dims.empty()) {
      dims[0] += 1;
    }
    if (i == 0) {
      first_dims = dims;
    } else if (normalized >= 0 && normalized < rank) {
      for (int64_t dim = 0; dim < rank; ++dim) {
        if (dim != normalized && dims[dim] != first_dims[dim]) {
          c.invalid = true;
        }
      }
    }
    AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-100.0, 100.0, false, true}));
  }
  return c;
}

Case Split(Reader &reader) {
  const DataType type = PickType(reader, "Split", kNumericTypes);
  const Dims dims =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements, true);
  const auto rank = static_cast<int64_t>(dims.size());
  Case c;
  const bool with_split = reader.Bool();
  const int64_t axis_choice = reader.Range(-rank, rank - 1);
  const int64_t dim = dims[axis_choice < 0 ? axis_choice + rank : axis_choice];
  std::size_t outputs = static_cast<std::size_t>(reader.Range(1, 5));
  std::vector<int64_t> split;
  if (with_split) {
    int64_t remaining = dim;
    for (std::size_t i = 0; i + 1 < outputs; ++i) {
      split.push_back(reader.Range(0, remaining));
      remaining -= split.back();
    }
    split.push_back(remaining);
    if (reader.OneIn(32)) {
      split.back() += 1;
      c.invalid = true;
    }
  } else {
    // Uneven splits make only the last chunk smaller; a chunk count that
    // leaves it negative is invalid (and overflows the onnx-light reference).
    auto chunk = [&](std::size_t n) { return (dim + static_cast<int64_t>(n) - 1) / n; };
    while (outputs > 1 && static_cast<int64_t>(outputs - 1) * chunk(outputs) > dim) {
      --outputs;
    }
  }
  c.node = MakeNode("Split", with_split ? 2 : 1, outputs);
  c.opset = 18;
  AddInt(c.node, "axis", axis_choice);
  if (!with_split) {
    AddInt(c.node, "num_outputs", static_cast<int64_t>(outputs));
  }
  c.tolerance.bitwise = true;
  AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-100.0, 100.0, false, true}));
  if (with_split) {
    AddInput(c, MakeInt64("", {static_cast<int64_t>(split.size())}, split));
  }
  return c;
}

Case Slice(Reader &reader) {
  Case c;
  const DataType type = PickType(reader, "Slice", kNumericTypes);
  const Dims dims =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements, true);
  const auto rank = static_cast<int64_t>(dims.size());
  std::vector<int64_t> starts, ends, axes, steps;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (!reader.Bool() && !(axis + 1 == rank && axes.empty())) {
      continue;
    }
    const int64_t dim = dims[axis];
    auto bound = [&]() -> int64_t {
      const uint8_t selector = reader.Byte();
      if (selector < 8) {
        return selector % 2 ? std::numeric_limits<int64_t>::max()
                            : std::numeric_limits<int64_t>::min();
      }
      return reader.Range(-dim - 3, dim + 3);
    };
    axes.push_back(reader.Bool() ? axis : axis - rank);
    starts.push_back(bound());
    ends.push_back(bound());
    int64_t step = reader.Range(-3, 3);
    if (step == 0) {
      step = reader.OneIn(16) ? 0 : 1;
    }
    steps.push_back(step);
  }
  const bool with_axes = reader.Byte() % 4 != 0;
  const bool with_steps = with_axes && reader.Byte() % 4 != 0;
  if (!with_axes) {
    // Without axes, starts/ends apply to the leading dimensions.
    std::iota(axes.begin(), axes.end(), 0);
  }
  if (!with_steps) {
    std::fill(steps.begin(), steps.end(), 1);
  } else {
    c.invalid = std::find(steps.begin(), steps.end(), 0) != steps.end();
  }
  c.node = MakeNode("Slice", with_steps ? 5 : (with_axes ? 4 : 3));
  c.opset = 13;
  c.tolerance.bitwise = true;
  const Dims n{static_cast<int64_t>(starts.size())};
  AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-100.0, 100.0, false, true}));
  AddInput(c, MakeInt64("", n, starts));
  AddInput(c, MakeInt64("", n, ends));
  if (with_axes) {
    AddInput(c, MakeInt64("", n, axes));
  }
  if (with_steps) {
    AddInput(c, MakeInt64("", n, steps));
  }
  return c;
}

Case Tile(Reader &reader) {
  Case c;
  c.node = MakeNode("Tile", 2);
  c.opset = 13;
  c.tolerance.bitwise = true;
  const DataType type = PickType(reader, "Tile", kNumericTypes);
  const Dims dims = RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), 512, true);
  std::vector<int64_t> repeats(dims.size());
  int64_t total = Product(dims);
  for (int64_t &repeat : repeats) {
    repeat = reader.Range(0, 3);
    if (total * std::max<int64_t>(repeat, 1) > 4 * kMaxElements) {
      repeat = 1;
    }
    total *= std::max<int64_t>(repeat, 1);
  }
  if (reader.OneIn(48)) {
    repeats.push_back(1); // Rank mismatch.
    c.invalid = true;
  }
  AddInput(c, MakeTensor(reader, "", type, dims, ValueSpec{-100.0, 100.0, false, true}));
  AddInput(c, MakeInt64("", {static_cast<int64_t>(repeats.size())}, repeats));
  return c;
}

Case Cast(Reader &reader) {
  Case c;
  c.node = MakeNode("Cast", 1);
  c.opset = 19;
  const DataType from = PickType(reader, "Cast", kNumericTypes);
  const DataType to = PickType(reader, "Cast", kNumericTypes);
  AddInt(c.node, "to", static_cast<int64_t>(to));
  const Dims dims = AnyDims(reader);
  ValueSpec spec{-1.0e5, 1.0e5, false, true};
  if (!IsFloating(to) && to != DataType::BOOL) {
    // Out-of-range float-to-integer conversions are implementation defined.
    spec.specials = false;
    if (IsUnsignedInteger(to)) {
      spec.lo = 0.0;
    }
    // FLOAT16 sources overflow above 65504, and BFLOAT16 rounding must not
    // reach the destination bound, so stay slightly below these limits.
    const double bound = 0.98 * (to == DataType::INT8    ? 127.0
                                 : to == DataType::UINT8 ? 255.0
                                 : to == DataType::INT16 ? 32767.0
                                                         : 6.0e4);
    spec.lo = std::max(spec.lo, -bound);
    spec.hi = std::min(spec.hi, bound);
  }
  Tensor input = MakeTensor(reader, "", from, dims, spec);
  c.tolerance = CastTolerance(from, to);
  AddInput(c, std::move(input));
  return c;
}

Case NonZero(Reader &reader) {
  Case c;
  c.node = MakeNode("NonZero", 1);
  c.opset = 13;
  const DataType type = PickType(reader, "NonZero", kNumericTypes);
  const Dims dims = AnyDims(reader);
  Tensor input = MakeTensor(reader, "", type, dims, ValueSpec{-1.0, 1.0, true, true}, 1);
  AddInput(c, std::move(input));
  return c;
}

Case ScatterND(Reader &reader) {
  Case c;
  c.node = MakeNode("ScatterND", 3);
  c.opset = 18;
  const DataType type =
      PickType(reader, "ScatterND",
               std::array<DataType, 6>{DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16,
                                       DataType::BFLOAT16, DataType::INT32, DataType::INT64});
  constexpr const char *kReductions[] = {"none", "add", "mul", "max", "min"};
  const std::string reduction = kReductions[reader.Byte() % 5];
  if (reduction != "none") {
    AddString(c.node, "reduction", reduction);
  }
  const Dims data =
      RandomDims(reader, static_cast<std::size_t>(reader.Range(1, 4)), kMaxElements, false);
  const auto rank = static_cast<int64_t>(data.size());
  const int64_t k = reader.Range(1, rank);
  const int64_t slice = Product(Dims(data.begin() + k, data.end()));
  int64_t positions = Product(Dims(data.begin(), data.begin() + k));
  int64_t updates = reader.Range(0, std::min<int64_t>(positions, 6));
  // Unique positions keep the "none" reduction well defined.
  std::vector<int64_t> flat(static_cast<std::size_t>(positions));
  std::iota(flat.begin(), flat.end(), 0);
  for (std::size_t i = flat.size(); i > 1; --i) {
    std::swap(flat[i - 1], flat[reader.Byte() % i]);
  }
  std::vector<int64_t> indices;
  for (int64_t u = 0; u < updates; ++u) {
    int64_t position = flat[static_cast<std::size_t>(u)];
    if (reduction != "none" && reader.OneIn(4) && u > 0) {
      position = flat[0]; // Duplicates are defined for reductions.
    }
    std::vector<int64_t> coordinate(static_cast<std::size_t>(k));
    for (int64_t axis = k - 1; axis >= 0; --axis) {
      coordinate[axis] = position % data[axis];
      position /= data[axis];
      if (reader.OneIn(4)) {
        coordinate[axis] -= data[axis];
      }
    }
    if (reader.OneIn(64)) {
      coordinate[0] = data[0];
      c.invalid = true;
    }
    indices.insert(indices.end(), coordinate.begin(), coordinate.end());
  }
  Dims update_dims{updates};
  update_dims.insert(update_dims.end(), data.begin() + k, data.end());
  (void)slice;
  c.tolerance = {1.0e-6, 0.0};
  const ValueSpec spec{-4.0, 4.0, true, false};
  AddInput(c, MakeTensor(reader, "", type, data, spec, 100));
  AddInput(c, MakeInt64("", {updates, k}, indices));
  AddInput(c, MakeTensor(reader, "", type, update_dims, spec, 100));
  return c;
}

// ---------------------------------------------------------------------------

struct OpEntry {
  const char *name;
  std::function<Case(Reader &)> generate;
};

const std::vector<OpEntry> &Ops() {
  static const std::vector<OpEntry> ops = [] {
    std::vector<OpEntry> table;
    for (const char *op : {"Abs", "Exp", "Log", "Tanh", "Sigmoid", "Not"}) {
      table.push_back({op, [op](Reader &r) { return Unary(r, op); }});
    }
    for (const char *op : {"Add", "Sub", "Mul", "Div", "Mod", "Pow", "Equal", "Greater",
                           "GreaterOrEqual", "Less", "LessOrEqual", "And", "Or", "Xor",
                           "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitShift", "PRelu"}) {
      table.push_back({op, [op](Reader &r) { return Binary(r, op); }});
    }
    for (const char *op : {"Sum", "Mean", "Min", "Max"}) {
      table.push_back({op, [op](Reader &r) { return Variadic(r, op); }});
    }
    for (const char *op :
         {"LayerNormalization", "RMSNormalization", "BatchNormalization", "InstanceNormalization",
          "GroupNormalization", "LpNormalization", "MeanVarianceNormalization"}) {
      table.push_back({op, [op](Reader &r) { return Normalization(r, op); }});
    }
    table.push_back({"Softmax", Softmax});
    table.push_back({"MatMul", MatMul});
    table.push_back({"Gemm", Gemm});
    table.push_back({"ReduceSum", ReduceSum});
    table.push_back({"Gather", Gather});
    table.push_back({"Concat", Concat});
    table.push_back({"Split", Split});
    table.push_back({"Slice", Slice});
    table.push_back({"Tile", Tile});
    table.push_back({"Cast", Cast});
    table.push_back({"NonZero", NonZero});
    table.push_back({"ScatterND", ScatterND});
    return table;
  }();
  return ops;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, std::size_t size) {
  if (size == 0) {
    return 0;
  }
  const auto &ops = Ops();
  Reader reader(data + 1, size - 1);
  const Case c = ops[data[0] % ops.size()].generate(reader);
  CheckCase(c);
  return 0;
}
