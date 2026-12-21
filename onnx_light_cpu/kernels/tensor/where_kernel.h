// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"

namespace onnx_light_cpu {

/// ONNX Where (opset 9 onwards) for fixed-width and string element types.
///
/// The three inputs broadcast to the output shape. Adjacent axes with the same
/// broadcast pattern are merged first, so a scalar ``X``/``Y`` pair selected by
/// a full condition is a single contiguous loop. Large outputs use the runtime
/// executor; small ones remain serial.
class WhereKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  using ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase::KernelBase;
  WhereKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
              const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);

  static constexpr const char *kName = "onnx_light_cpu::Where";
  static constexpr bool CanRunInPlace() noexcept { return false; }
  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;

  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &condition,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &x,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &y,
             ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt = nullptr) const;
};

void RegisterWhereKernel();

} // namespace onnx_light_cpu
