// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cpu_compute/math/gemm/gemm_common.h"

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cpu {

/// Constant B packed once into ml_cpu_compute's GemmPreparedB panel layout.
///
/// MatMul and Gemm share a value-store slot when they read the same initializer
/// with the same orientation. FLOAT and BFLOAT16 weights use FP32 panels unless a
/// FLOAT source can be losslessly stored as FP16 on the target; FLOAT16 weights keep
/// binary16 panels when the target's compact kernels support the shape.
struct PreparedGemmWeights {
  ONNX_LIGHT_NAMESPACE::core::runtime::ValueStore::Slot slot;
  std::weak_ptr<const ONNX_LIGHT_NAMESPACE::core::runtime::ValueStore> store;
  const std::uint8_t *source = nullptr;
  ONNX_LIGHT_NAMESPACE::core::runtime::Shape shape;
  int data_type = 0;
  bool trans_b = false;
  bool compact_float32 = false;

  /// True when this preparation was built from ``b`` in ``rt``'s value store.
  bool Matches(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &b,
               const ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt,
               bool transposed) const;
  const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &
  Packed(const ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) const;
};

/// Selects the prepared panels for an M-row product. FP32 keeps unpacked streaming
/// for narrow single-row products and cache blocking for large multi-row products.
bool PrefersPreparedGemm(int data_type, std::size_t m, std::size_t n, std::size_t k, bool trans_b,
                         bool compact_float32);

template <typename T>
void ExecutePreparedGemmProduct(std::size_t m, std::size_t n, std::size_t k, T alpha, const T *a,
                                const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &packed_b,
                                const ml_cpu_compute::detail::GemmPreparedBBias<T> &bias, T *y,
                                T *a_workspace) {
  if constexpr (std::is_same_v<T, float>) {
    if (packed_b.data_type == ONNX_LIGHT_NAMESPACE::core::runtime::DataType::FLOAT16) {
      ml_cpu_compute::detail::GemmPreparedBFloat16Storage(
          m, n, k, alpha, a, reinterpret_cast<const std::uint16_t *>(packed_b.bytes()), bias, y);
      return;
    }
  }
  ml_cpu_compute::detail::GemmPreparedB(
      m, n, k, alpha, a, reinterpret_cast<const T *>(packed_b.bytes()), bias, y, a_workspace);
}

/// FP16/BF16 A times prepared B (FP32 or binary16 panels); writes the FP32 product to ``y``.
inline void
ExecutePreparedHalfGemmProduct(bool is_bfloat16, std::size_t m, std::size_t n, std::size_t k,
                               float alpha, const std::uint16_t *a,
                               const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &packed_b,
                               float *y, float *a_workspace) {
  if (packed_b.data_type == ONNX_LIGHT_NAMESPACE::core::runtime::DataType::FLOAT16) {
    ml_cpu_compute::detail::GemmPreparedBHalfCompact(
        m, n, k, alpha, a, reinterpret_cast<const std::uint16_t *>(packed_b.bytes()), y,
        a_workspace);
    return;
  }
  ml_cpu_compute::detail::GemmPreparedBHalf(is_bfloat16, m, n, k, alpha, a,
                                            reinterpret_cast<const float *>(packed_b.bytes()), y,
                                            a_workspace);
}

/// Builds the preparation that packs constant input ``name`` into ``target``.
/// ``trans_b`` interprets a rank-2 B as N x K instead of K x N. Unsupported
/// tensors (other dtypes, ranks, or empty matrices) reset ``target``.
ONNX_LIGHT_NAMESPACE::core::runtime::KernelPreparation
MakeGemmWeightPreparation(const std::string &name, bool trans_b,
                          std::unique_ptr<PreparedGemmWeights> &target);

} // namespace onnx_light_cpu
