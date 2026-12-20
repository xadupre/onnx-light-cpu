// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Shared helpers for the structured onnx-light-cpu fuzz harnesses: a bounded
// byte reader, tensor generation, onnx-light reference execution, and
// tolerance-aware comparison.

#pragma once

#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/kernels/register_kernels.h"

#include "ml_cpu_compute/math/half_conversion.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace onnx_light_cpu_fuzz {

namespace rt = ONNX_LIGHT_NAMESPACE::core::runtime;
using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt::DataType;
using rt::Tensor;
using Dims = std::vector<int64_t>;

/// Reads structure bytes from the fuzz input. Missing bytes are zero, then a
/// deterministic stream seeded by the whole input keeps large tensors varied
/// without requiring one input byte per element.
class Reader {
public:
  Reader(const uint8_t *data, std::size_t size) : data_(data), size_(size) {
    uint64_t seed = 0x9e3779b97f4a7c15ull ^ size;
    for (std::size_t i = 0; i < size; ++i) {
      seed = (seed ^ data[i]) * 0x100000001b3ull;
    }
    state_ = seed;
  }

  uint8_t Byte() {
    if (pos_ < size_) {
      return data_[pos_++];
    }
    return static_cast<uint8_t>(Next() >> 56);
  }

  uint16_t U16() { return static_cast<uint16_t>(Byte() | (Byte() << 8)); }

  uint64_t U64() {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
      value |= static_cast<uint64_t>(Byte()) << (8 * i);
    }
    return value;
  }

  bool Bool() { return (Byte() & 1) != 0; }

  /// Returns true roughly once every ``period`` calls.
  bool OneIn(int period) { return Byte() % period == 0; }

  /// Uniform-ish integer in [lo, hi].
  int64_t Range(int64_t lo, int64_t hi) {
    if (hi <= lo) {
      return lo;
    }
    const uint64_t span = static_cast<uint64_t>(hi - lo) + 1;
    return lo + static_cast<int64_t>(U16() % span);
  }

private:
  uint64_t Next() {
    // splitmix64
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  const uint8_t *data_;
  std::size_t size_;
  std::size_t pos_ = 0;
  uint64_t state_;
};

/// Value distribution used to fill floating-point tensors.
struct ValueSpec {
  double lo = -8.0;
  double hi = 8.0;
  /// Multiples of 1/4, so short sums and products stay exact in float32.
  bool quarter = false;
  /// Mix in zeros, infinities, NaNs, denormals and extreme finite values.
  bool specials = false;
};

inline bool IsFloating(DataType type) {
  return type == DataType::FLOAT || type == DataType::DOUBLE || type == DataType::FLOAT16 ||
         type == DataType::BFLOAT16;
}

inline bool IsSignedInteger(DataType type) {
  return type == DataType::INT8 || type == DataType::INT16 || type == DataType::INT32 ||
         type == DataType::INT64;
}

inline bool IsUnsignedInteger(DataType type) {
  return type == DataType::UINT8 || type == DataType::UINT16 || type == DataType::UINT32 ||
         type == DataType::UINT64;
}

inline std::size_t ElementBytes(DataType type) {
  return rt::ElementSize(static_cast<int32_t>(type));
}

inline int64_t Product(const Dims &dims) {
  int64_t product = 1;
  for (int64_t dim : dims) {
    product *= dim;
  }
  return product;
}

inline double SpecialValue(uint8_t selector) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const double values[] = {0.0,
                           -0.0,
                           kInf,
                           -kInf,
                           std::numeric_limits<double>::quiet_NaN(),
                           1.0e-40,
                           -1.0e-45,
                           std::numeric_limits<float>::min(),
                           std::numeric_limits<float>::max(),
                           -std::numeric_limits<float>::max(),
                           65504.0,
                           1.0,
                           -1.0,
                           0.5,
                           1.0e30,
                           -1.0e-30};
  return values[selector % (sizeof(values) / sizeof(values[0]))];
}

inline double FloatValue(Reader &reader, const ValueSpec &spec) {
  const uint8_t mode = reader.Byte();
  if (spec.specials && mode < 12) {
    return SpecialValue(reader.Byte());
  }
  if (spec.quarter) {
    const auto lo = static_cast<int64_t>(std::ceil(spec.lo * 4));
    const auto hi = static_cast<int64_t>(std::floor(spec.hi * 4));
    return static_cast<double>(reader.Range(lo, hi)) * 0.25;
  }
  return spec.lo + (spec.hi - spec.lo) * (reader.U16() / 65535.0);
}

template <typename T> void StoreValue(uint8_t *bytes, std::size_t index, T value) {
  std::memcpy(bytes + index * sizeof(T), &value, sizeof(T));
}

/// Stores a double into an element of a floating tensor.
inline void StoreFloating(DataType type, uint8_t *bytes, std::size_t index, double value) {
  switch (type) {
  case DataType::FLOAT:
    StoreValue(bytes, index, static_cast<float>(value));
    break;
  case DataType::DOUBLE:
    StoreValue(bytes, index, value);
    break;
  case DataType::FLOAT16:
    StoreValue(bytes, index, ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(value)));
    break;
  case DataType::BFLOAT16:
    StoreValue(bytes, index,
               ml_cpu_compute::detail::FloatToBFloat16Bits(static_cast<float>(value)));
    break;
  default:
    std::abort();
  }
}

inline double LoadAsDouble(const Tensor &tensor, std::size_t index) {
  const uint8_t *bytes = tensor.bytes();
  switch (static_cast<DataType>(tensor.data_type)) {
  case DataType::FLOAT: {
    float value;
    std::memcpy(&value, bytes + index * sizeof(float), sizeof(float));
    return value;
  }
  case DataType::DOUBLE: {
    double value;
    std::memcpy(&value, bytes + index * sizeof(double), sizeof(double));
    return value;
  }
  case DataType::FLOAT16: {
    uint16_t value;
    std::memcpy(&value, bytes + index * 2, 2);
    return ml_cpu_compute::detail::Float16BitsToFloat(value);
  }
  case DataType::BFLOAT16: {
    uint16_t value;
    std::memcpy(&value, bytes + index * 2, 2);
    return ml_cpu_compute::detail::Bfloat16BitsToFloat(value);
  }
  default:
    std::abort();
  }
}

/// Integer payload: mostly small values, sometimes raw bit patterns that
/// reach the type bounds. ``limit`` > 0 restricts values to [-limit, limit]
/// (or [0, limit] for unsigned types).
inline void StoreInteger(DataType type, uint8_t *bytes, std::size_t index, Reader &reader,
                         int64_t limit) {
  const std::size_t width = ElementBytes(type);
  if (type == DataType::BOOL) {
    bytes[index] = reader.Bool() ? 1 : 0;
    return;
  }
  int64_t value;
  if (limit > 0) {
    value = IsUnsignedInteger(type) ? reader.Range(0, limit) : reader.Range(-limit, limit);
  } else if (reader.Byte() < 160) {
    value = IsUnsignedInteger(type) ? reader.Range(0, 16) : reader.Range(-16, 16);
  } else {
    const uint64_t raw = reader.U64();
    std::memcpy(bytes + index * width, &raw, width);
    return;
  }
  // Little-endian truncation keeps the value for every in-range integer.
  std::memcpy(bytes + index * width, &value, width);
}

inline Tensor MakeTensor(Reader &reader, const std::string &name, DataType type, const Dims &dims,
                         const ValueSpec &spec = {}, int64_t integer_limit = 0) {
  const auto count = static_cast<std::size_t>(Product(dims));
  std::vector<uint8_t> bytes(count * ElementBytes(type));
  for (std::size_t i = 0; i < count; ++i) {
    if (IsFloating(type)) {
      StoreFloating(type, bytes.data(), i, FloatValue(reader, spec));
    } else {
      StoreInteger(type, bytes.data(), i, reader, integer_limit);
    }
  }
  return Tensor(name, static_cast<int32_t>(type), rt::Shape(dims), std::move(bytes));
}

inline Tensor MakeInt64(const std::string &name, const Dims &dims,
                        const std::vector<int64_t> &values) {
  return Tensor::FromInt64(name, rt::Shape(dims), values);
}

/// Random shape with ``rank`` dimensions whose element count stays below
/// ``max_elements``. The innermost dimension may be wide enough to cover
/// several AVX-512 vectors plus a tail.
inline Dims RandomDims(Reader &reader, std::size_t rank, int64_t max_elements, bool allow_empty) {
  Dims dims(rank);
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const uint8_t selector = reader.Byte();
    if (allow_empty && selector % 29 == 0) {
      dims[axis] = 0;
    } else if (axis + 1 == rank && selector >= 192) {
      dims[axis] = reader.Range(1, 70);
    } else {
      dims[axis] = 1 + selector % 7;
    }
  }
  while (Product(dims) > max_elements) {
    auto largest = std::max_element(dims.begin(), dims.end());
    *largest = std::max<int64_t>(1, *largest / 2);
  }
  return dims;
}

/// Shape compatible with ``dims`` under multidirectional broadcasting:
/// leading axes may be dropped and dimensions replaced by one.
inline Dims BroadcastPartner(Reader &reader, const Dims &dims) {
  const std::size_t drop = dims.empty() ? 0 : static_cast<std::size_t>(reader.Range(0, 2));
  Dims partner(dims.begin() + std::min(drop, dims.size()), dims.end());
  for (int64_t &dim : partner) {
    const uint8_t selector = reader.Byte();
    if (selector < 64) {
      dim = 1;
    } else if (selector == 255) {
      dim += 1; // Usually incompatible; reaches validation.
    }
  }
  return partner;
}

inline bool BroadcastShape(const Dims &a, const Dims &b, Dims &out) {
  const std::size_t rank = std::max(a.size(), b.size());
  out.assign(rank, 1);
  for (std::size_t i = 0; i < rank; ++i) {
    const int64_t da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
    const int64_t db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
    if (da != db && da != 1 && db != 1) {
      return false;
    }
    out[i] = da == 1 ? db : da;
  }
  return true;
}

inline void AddInt(NodeProto &node, const char *name, int64_t value) {
  ONNX_LIGHT_NAMESPACE::AddAttribute<int64_t>(node, name, value);
}

inline void AddFloat(NodeProto &node, const char *name, float value) {
  ONNX_LIGHT_NAMESPACE::AddAttribute<float>(node, name, value);
}

inline void AddInts(NodeProto &node, const char *name, const std::vector<int64_t> &values) {
  ONNX_LIGHT_NAMESPACE::AddAttribute<std::vector<int64_t>>(node, name, values);
}

inline void AddString(NodeProto &node, const char *name, const std::string &value) {
  ONNX_LIGHT_NAMESPACE::AddAttribute<std::string>(node, name, value);
}

/// Registration metadata of the shipped onnx-light-cpu kernel, or null.
inline const onnx_light_cpu::KernelRegistration *FindRegistration(const std::string &domain,
                                                                  const std::string &op_type) {
  static const std::vector<onnx_light_cpu::KernelRegistration> inventory =
      onnx_light_cpu::CollectRegisteredKernels();
  const std::string normalized = domain.empty() ? "ai.onnx" : domain;
  for (const auto &entry : inventory) {
    if (entry.domain == normalized && entry.op_type == op_type) {
      return &entry;
    }
  }
  return nullptr;
}

/// Whether the registration declares ``type`` for its primary operand.
inline bool DeclaresType(const std::string &domain, const std::string &op_type, DataType type) {
  const auto *registration = FindRegistration(domain, op_type);
  return registration != nullptr &&
         std::find(registration->types.begin(), registration->types.end(), type) !=
             registration->types.end();
}

/// Picks an element type from ``types``, preferring those the optimized
/// kernel declares; undeclared types still reach its validation branches.
template <std::size_t N>
DataType PickType(Reader &reader, const std::string &op_type,
                  const std::array<DataType, N> &types) {
  std::vector<DataType> declared;
  for (DataType type : types) {
    if (DeclaresType("", op_type, type)) {
      declared.push_back(type);
    }
  }
  const uint8_t selector = reader.Byte();
  if (declared.empty() || selector % 8 == 0) {
    return types[(selector / 8) % N];
  }
  return declared[(selector / 8) % declared.size()];
}

/// Comparison tolerance: |a - b| <= atol + rtol * max(|a|, |b|).
struct Tolerance {
  double rtol = 0.0;
  double atol = 0.0;
  /// Compare raw bytes, including NaN payloads and signed zeros.
  bool bitwise = false;
};

/// Tolerance of ``Cast`` from ``from`` to ``to``.
inline Tolerance CastTolerance(DataType from, DataType to) {
  if (from == to) {
    return {0, 0, true};
  }
  if (to == DataType::FLOAT16 || to == DataType::BFLOAT16) {
    return {1.0e-6, 0.0};
  }
  if (to == DataType::FLOAT && (from == DataType::INT64 || from == DataType::UINT64)) {
    // onnx-light rounds through double and may be one ulp off the correctly
    // rounded result (xadupre/onnx-light#6261).
    return {1.2e-7, 0.0};
  }
  return {};
}

/// One generated node invocation.
struct Case {
  NodeProto node;
  std::vector<std::pair<std::string, Tensor>> inputs;
  int64_t opset = 21;
  Tolerance tolerance;
  /// Set when the generator built an intentionally invalid combination; the
  /// optimized kernel may then reject inputs the reference accepts.
  bool invalid = false;
};

struct Outcome {
  bool ok = false;
  std::string error;
  std::vector<Tensor> outputs;
  std::vector<std::string> usage;
};

inline Outcome Execute(const Case &c, bool optimized) {
  // The onnx-light built-in kernels are the reference; registering them is
  // idempotent and does not touch the session-local optimized registration.
  ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
  Outcome outcome;
  rt::KernelContext kernel_context(rt::OpsetId(c.node.domain(), c.opset));
  rt::RuntimeContext runtime(kernel_context);
  for (const auto &[name, tensor] : c.inputs) {
    runtime.Set(name, tensor);
  }
  if (optimized) {
    onnx_light_cpu::RegisterKernelForSession(runtime, c.node.domain(), c.node.op_type());
  }
  runtime.set_kernel_usage_enabled(true);
  try {
    rt::RunNode(c.node, runtime);
  } catch (const std::exception &error) {
    outcome.error = error.what();
    return outcome;
  }
  for (const auto &name : c.node.output()) {
    if (!name.empty()) {
      outcome.outputs.push_back(runtime.Get(name));
    }
  }
  outcome.usage = runtime.GetKernelUsage();
  outcome.ok = true;
  return outcome;
}

[[noreturn]] inline void Fail(const Case &c, const std::string &message) {
  // Per-ISA harnesses name the routine under test in the node name.
  std::fprintf(stderr, "onnx-light-cpu fuzz mismatch: %s:%s %s (opset %lld): %s\n",
               c.node.domain().c_str(), c.node.op_type().c_str(), c.node.name().c_str(),
               static_cast<long long>(c.opset), message.c_str());
  for (const auto &[name, tensor] : c.inputs) {
    std::string dims;
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
      dims += (i ? "," : "") + std::to_string(tensor.shape[i]);
    }
    std::fprintf(stderr, "  input %s: dtype=%d shape=[%s]\n", name.c_str(), tensor.data_type,
                 dims.c_str());
  }
  std::abort();
}

inline double MaxFinite(DataType type) {
  switch (type) {
  case DataType::FLOAT16:
    return 65504.0;
  case DataType::BFLOAT16:
    return std::ldexp(255.0, 120);
  case DataType::FLOAT:
    return std::numeric_limits<float>::max();
  default:
    return std::numeric_limits<double>::max();
  }
}

inline bool CloseValues(double actual, double expected, DataType type, const Tolerance &tol) {
  if (std::isnan(actual) || std::isnan(expected)) {
    return std::isnan(actual) && std::isnan(expected);
  }
  if (std::isinf(actual) || std::isinf(expected)) {
    if (actual == expected) {
      return true;
    }
    // Results that round to the largest finite value on one side may overflow
    // on the other.
    const double finite = std::isinf(actual) ? expected : actual;
    const double infinite = std::isinf(actual) ? actual : expected;
    const double maximum = MaxFinite(type);
    return (tol.rtol > 0 || tol.atol > 0) && std::isfinite(finite) &&
           std::signbit(finite) == std::signbit(infinite) &&
           std::fabs(maximum - std::fabs(finite)) <= tol.atol + tol.rtol * maximum;
  }
  return std::fabs(actual - expected) <=
         tol.atol + tol.rtol * std::max(std::fabs(actual), std::fabs(expected));
}

/// Floor for the relative tolerance of low-precision results: optimized
/// kernels may round intermediate values differently by one unit.
inline Tolerance AdjustForType(Tolerance tol, DataType type) {
  if (tol.bitwise) {
    return tol;
  }
  if (type == DataType::FLOAT16) {
    tol.rtol = std::max(tol.rtol, 2.0e-3);
    tol.atol = std::max(tol.atol, 1.0e-4);
  } else if (type == DataType::BFLOAT16) {
    tol.rtol = std::max(tol.rtol, 1.6e-2);
    tol.atol = std::max(tol.atol, 1.0e-3);
  }
  return tol;
}

inline void CompareOutputs(const Case &c, const Outcome &actual, const Outcome &expected) {
  if (actual.outputs.size() != expected.outputs.size()) {
    Fail(c, "output count differs");
  }
  for (std::size_t k = 0; k < actual.outputs.size(); ++k) {
    const Tensor &a = actual.outputs[k];
    const Tensor &e = expected.outputs[k];
    if (a.data_type != e.data_type) {
      Fail(c, "output " + std::to_string(k) + " dtype " + std::to_string(a.data_type) +
                  " != " + std::to_string(e.data_type));
    }
    if (a.shape != e.shape) {
      Fail(c, "output " + std::to_string(k) + " shape differs");
    }
    if (a.size_bytes() != e.size_bytes()) {
      Fail(c, "output " + std::to_string(k) + " byte size differs");
    }
    const auto type = static_cast<DataType>(a.data_type);
    const auto count = static_cast<std::size_t>(a.element_count());
    if (!IsFloating(type) || c.tolerance.bitwise) {
      if (a.size_bytes() != 0 && std::memcmp(a.bytes(), e.bytes(), a.size_bytes()) != 0) {
        std::size_t width = ElementBytes(type);
        std::size_t index = 0;
        while (index < count &&
               std::memcmp(a.bytes() + index * width, e.bytes() + index * width, width) == 0) {
          ++index;
        }
        Fail(c, "output " + std::to_string(k) + " differs bitwise at element " +
                    std::to_string(index));
      }
      continue;
    }
    const Tolerance tol = AdjustForType(c.tolerance, type);
    for (std::size_t i = 0; i < count; ++i) {
      const double av = LoadAsDouble(a, i);
      const double ev = LoadAsDouble(e, i);
      if (!CloseValues(av, ev, type, tol)) {
        char buffer[160];
        std::snprintf(buffer, sizeof(buffer), "output %zu element %zu: got %.9g expected %.9g", k,
                      i, av, ev);
        Fail(c, buffer);
      }
    }
  }
}

/// Runs ``c`` with the onnx-light built-in kernel and the registered
/// onnx-light-cpu kernel and checks that both agree.
inline void CheckCase(const Case &c) {
  const Outcome expected = Execute(c, false);
  const Outcome actual = Execute(c, true);
  if (actual.ok) {
    const std::string kernel = "onnx_light_cpu::" + c.node.op_type();
    if (std::find(actual.usage.begin(), actual.usage.end(), kernel) == actual.usage.end()) {
      Fail(c, "optimized run did not dispatch to " + kernel);
    }
  }
  if (!expected.ok) {
    // Expected validation error. The optimized kernel may accept a superset,
    // but must not crash, which the sanitizers check.
    return;
  }
  if (!actual.ok) {
    // Registrations declare the element types of their primary operand. Other
    // types may be rejected instead of matching the reference.
    const bool declared =
        !c.inputs.empty() && DeclaresType(c.node.domain(), c.node.op_type(),
                                          static_cast<DataType>(c.inputs.front().second.data_type));
    if (c.invalid || !declared) {
      return;
    }
    Fail(c, "optimized kernel rejected input accepted by onnx-light: " + actual.error);
  }
  for (const auto &name : expected.usage) {
    if (name.rfind("onnx_light_cpu::", 0) == 0) {
      Fail(c, "reference run dispatched to " + name);
    }
  }
  CompareOutputs(c, actual, expected);
}

} // namespace onnx_light_cpu_fuzz
