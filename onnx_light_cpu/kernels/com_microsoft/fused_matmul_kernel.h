// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_light_cpu/kernels/math/matmul_kernel.h"

namespace onnx_light_cpu {

/// Kernel for the ``com.microsoft`` ``FusedMatMul`` contrib operator.
///
/// Computes ``alpha * op(A) @ op(B)`` with ONNX ``MatMul`` broadcasting, where
/// ``op`` swaps the last two axes when ``transA`` or ``transB`` is set. It
/// reuses :cpp:class:`MatMulKernel` plans and, when ``A`` is not transposed,
/// its prepared constant-weight panels. ``transBatchA`` and ``transBatchB``
/// are rejected at construction.
class FusedMatMulKernel : public MatMulKernel {
public:
  static constexpr const char *kName = "onnx_light_cpu::FusedMatMul";

  /// Reads the node attributes and throws ``std::invalid_argument`` for unsupported ones.
  FusedMatMulKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                    const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);
  /// Builds the kernel from explicit attributes.
  FusedMatMulKernel(const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx,
                    MatMulAttributes attributes);
};

/// Registers ``com.microsoft::FusedMatMul`` for float, double, float16 and bfloat16.
void RegisterFusedMatMulKernel();

} // namespace onnx_light_cpu
