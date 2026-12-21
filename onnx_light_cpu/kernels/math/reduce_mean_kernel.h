// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"

namespace onnx_light_cpu {

/// CPU ReduceMean for FLOAT, DOUBLE, FLOAT16 and BFLOAT16.
///
/// When the reduced axes are the trailing non-unit axes, each output is the
/// mean of one contiguous row, computed with independent partial sums and
/// split across the runtime executor. Half inputs accumulate in FLOAT. Any
/// other reduction is delegated to the onnx-light built-in kernel.
class ReduceMeanKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  using KernelBase::KernelBase;

  ReduceMeanKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                   const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);

  static constexpr const char *kName = "onnx_light_cpu::ReduceMean";

  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;
};

void RegisterReduceMeanKernel();

} // namespace onnx_light_cpu
