// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/math/prepared_gemm_weights.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/math/gemm/gemm_common.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace onnx_light_cpu {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;

using rt_ns::DataType;
using rt_ns::RuntimeContext;
using rt_ns::Tensor;

namespace {

constexpr const char *kRepresentation = "GemmPreparedB:panels-v2";

struct WeightGeometry {
  std::size_t n = 0;
  std::size_t k = 0;
  std::size_t source_element_size = 0;
  int packed_type = 0;
  std::size_t packed_elements = 0;
  std::size_t packed_bytes = 0;
};

// Returns false for tensors this layout does not cover; throws on inconsistent storage.
bool ResolveGeometry(const Tensor &b, bool trans_b, WeightGeometry &geometry) {
  const auto type = static_cast<DataType>(b.data_type);
  const bool is_double = type == DataType::DOUBLE;
  if ((type != DataType::FLOAT && !is_double && type != DataType::FLOAT16 &&
       type != DataType::BFLOAT16) ||
      b.shape.size() != 2 || b.shape[0] <= 0 || b.shape[1] <= 0) {
    return false;
  }
  const auto rows = ml_cpu_compute::CheckedDimension(b.shape[0], "GemmPreparedB", "B rows");
  const auto cols = ml_cpu_compute::CheckedDimension(b.shape[1], "GemmPreparedB", "B columns");
  geometry.k = trans_b ? cols : rows;
  geometry.n = trans_b ? rows : cols;
  geometry.source_element_size = is_double                 ? sizeof(double)
                                 : type == DataType::FLOAT ? sizeof(float)
                                                           : sizeof(std::uint16_t);
  const std::size_t bytes = ml_cpu_compute::CheckedByteSize(
      ml_cpu_compute::CheckedMultiply(rows, cols, "GemmPreparedB", "B elements"),
      geometry.source_element_size, "GemmPreparedB", "B storage");
  if (b.size_bytes() != bytes || b.bytes() == nullptr) {
    throw std::invalid_argument("onnx_light_cpu::GemmPreparedB: weight storage size mismatch.");
  }
  const bool compact =
      (type == DataType::FLOAT && !trans_b &&
       ml_cpu_compute::detail::CanPackGemmPreparedBFloat16(geometry.n, geometry.k,
                                                           b.As<float>())) ||
      (type == DataType::FLOAT16 &&
       ml_cpu_compute::detail::CanPackGemmPreparedBHalfCompact(false, geometry.n, geometry.k));
  geometry.packed_type =
      is_double ? DataType::DOUBLE : (compact ? DataType::FLOAT16 : DataType::FLOAT);
  geometry.packed_elements =
      is_double
          ? ml_cpu_compute::detail::GemmPreparedBElements<double>(geometry.n, geometry.k)
          : (compact
                 ? ml_cpu_compute::detail::GemmPreparedBElements<std::uint16_t>(geometry.n,
                                                                                geometry.k)
                 : ml_cpu_compute::detail::GemmPreparedBElements<float>(geometry.n, geometry.k));
  if (geometry.packed_elements >
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument("onnx_light_cpu::GemmPreparedB: packed weight shape overflows.");
  }
  geometry.packed_bytes = ml_cpu_compute::CheckedByteSize(
      geometry.packed_elements,
      is_double ? sizeof(double) : (compact ? sizeof(std::uint16_t) : sizeof(float)),
      "GemmPreparedB", "packed weight storage");
  return true;
}

std::string PreparedKey(const std::string &name, const Tensor &b, bool trans_b) {
  // Pointer/shape identity cannot detect replacement of borrowed storage during preparation.
  std::uint64_t digest = 14695981039346656037ULL;
  for (std::size_t index = 0; index < b.size_bytes(); ++index) {
    digest = (digest ^ b.bytes()[index]) * 1099511628211ULL;
  }
  return std::string(kRepresentation) + ":type=" + std::to_string(b.data_type) +
         ":trans_b=" + std::to_string(static_cast<int>(trans_b)) + ":" +
         std::to_string(name.size()) + ":" + name + ":shape=" + std::to_string(b.shape[0]) + "x" +
         std::to_string(b.shape[1]) + ":digest=" + std::to_string(digest);
}

void Pack(const Tensor &b, bool trans_b, const WeightGeometry &geometry, Tensor &packed) {
  switch (static_cast<DataType>(b.data_type)) {
  case DataType::FLOAT:
    if (geometry.packed_type == DataType::FLOAT16) {
      ml_cpu_compute::detail::PackGemmPreparedBFloat16(
          geometry.n, geometry.k, b.As<float>(),
          reinterpret_cast<std::uint16_t *>(packed.mutable_bytes()));
      return;
    }
    ml_cpu_compute::detail::PackGemmPreparedB(trans_b, geometry.n, geometry.k, b.As<float>(),
                                              reinterpret_cast<float *>(packed.mutable_bytes()));
    return;
  case DataType::DOUBLE:
    ml_cpu_compute::detail::PackGemmPreparedB(trans_b, geometry.n, geometry.k, b.As<double>(),
                                              reinterpret_cast<double *>(packed.mutable_bytes()));
    return;
  default:
    if (geometry.packed_type == DataType::FLOAT16) {
      ml_cpu_compute::detail::PackGemmPreparedBHalfCompact(
          trans_b, geometry.n, geometry.k, reinterpret_cast<const std::uint16_t *>(b.bytes()),
          reinterpret_cast<std::uint16_t *>(packed.mutable_bytes()));
      return;
    }
    ml_cpu_compute::detail::PackGemmPreparedBHalf(
        static_cast<DataType>(b.data_type) == DataType::BFLOAT16, trans_b, geometry.n, geometry.k,
        reinterpret_cast<const std::uint16_t *>(b.bytes()),
        reinterpret_cast<float *>(packed.mutable_bytes()));
  }
}

} // namespace

bool PreparedGemmWeights::Matches(const Tensor &b, const RuntimeContext &rt,
                                  bool transposed) const {
  return store.lock().get() == &rt.value_store() && source == b.bytes() && shape == b.shape &&
         data_type == b.data_type && trans_b == transposed;
}

const Tensor &PreparedGemmWeights::Packed(const RuntimeContext &rt) const {
  return rt.value_store().Get(slot).tensor;
}

bool PrefersPreparedGemm(int data_type, std::size_t m, std::size_t n, std::size_t k, bool trans_b,
                         bool compact_float32) {
  if (trans_b || static_cast<DataType>(data_type) != DataType::FLOAT) {
    return true;
  }
  return m == 1 ? compact_float32 || ml_cpu_compute::detail::HasGemmPreparedBRowFloat32(n, k)
                : m < 128 || n < 1024;
}

rt_ns::KernelPreparation MakeGemmWeightPreparation(const std::string &name, bool trans_b,
                                                   std::unique_ptr<PreparedGemmWeights> &target) {
  rt_ns::KernelPreparation preparation;
  preparation.info.source_inputs = {name};
  preparation.info.representation = kRepresentation;
  // Logical output declared without payloads; concrete ValueStore keys add type, shape and content.
  preparation.info.output_slots = {std::string(kRepresentation) +
                                   ":trans_b=" + std::to_string(static_cast<int>(trans_b)) + ":" +
                                   std::to_string(name.size()) + ":" + name};
  preparation.estimate_memory = [name, trans_b](const RuntimeContext &rt) {
    const Tensor &b = rt.Get(name);
    std::size_t prepared_bytes = 0;
    WeightGeometry geometry;
    if (ResolveGeometry(b, trans_b, geometry)) {
      const auto slot = rt.value_store().Find(PreparedKey(name, b, trans_b));
      if (!slot || !rt.value_store().IsReady(*slot)) {
        prepared_bytes = geometry.packed_bytes;
      }
    }
    return rt_ns::KernelPreparationMemory{b.size_bytes(), 0, prepared_bytes};
  };
  preparation.execute = [name, trans_b, &target](RuntimeContext &rt) {
    const Tensor &b = rt.Get(name);
    WeightGeometry geometry;
    if (!ResolveGeometry(b, trans_b, geometry)) {
      target.reset();
      return;
    }
    auto &store = rt.value_store();
    const auto slot = store.Bind(PreparedKey(name, b, trans_b));
    if (!store.IsReady(slot)) {
      Tensor packed = store.AllocateTensor(geometry.packed_type,
                                           {static_cast<std::int64_t>(geometry.packed_elements)},
                                           geometry.packed_bytes);
      Pack(b, trans_b, geometry, packed);
      store.Publish(slot, rt_ns::RuntimeValue(std::move(packed)));
    }
    target = std::make_unique<PreparedGemmWeights>(PreparedGemmWeights{
        slot, rt.value_store_owner(), b.bytes(), b.shape, b.data_type, trans_b,
        geometry.packed_type == DataType::FLOAT16 && b.data_type == DataType::FLOAT});
  };
  return preparation;
}

} // namespace onnx_light_cpu
