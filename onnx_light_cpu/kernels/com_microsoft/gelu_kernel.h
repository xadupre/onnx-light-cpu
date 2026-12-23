// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/runtime_context.h"

namespace onnx_light_cpu {

/// ONNX Runtime contrib Gelu, opset 1 (no approximation attribute).
class MicrosoftGeluKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  static constexpr const char *kName = "onnx_light_cpu::MicrosoftGelu";
  MicrosoftGeluKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                      const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);
  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;
  /// Allows the runtime to hand a released input buffer to the output: each
  /// element is read before the aliased output element is written.
  bool MayRunInPlace(int /*input_index*/, int output_index) const noexcept override {
    return output_index == 0;
  }
};

void RegisterMicrosoftGeluKernel();

} // namespace onnx_light_cpu
