// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cpu_compute/math/binary/binary_broadcast_plan.h"

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"

#include <cstdint>
#include <string>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cpu {

class BinaryElementwiseKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  static constexpr std::uint32_t kTuningAbi = 2;

  BinaryElementwiseKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                          const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);

  static void RegisterTuningSchemas();
  ONNX_LIGHT_NAMESPACE::core::runtime::KernelTuningKey
  TuningKey(int32_t element_type) const override;
  void
  Configure(const ONNX_LIGHT_NAMESPACE::core::runtime::KernelTuningParameters &parameters) override;

  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;
  /// Allows in-place execution for Add, Sub, Mul and Div only: other operators
  /// (Pow's scalar fallback, comparisons changing the element type, ...) may
  /// re-read an input after writing the aliased output.
  bool MayRunInPlace(int input_index, int output_index) const noexcept override;

  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &left,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &right,
             ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt = nullptr) const;

  void operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &left,
                  const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &right,
                  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &output) const;

  const ml_cpu_compute::BinaryOperationDescriptor &descriptor() const noexcept {
    return descriptor_;
  }

private:
  ml_cpu_compute::BinaryBroadcastPlanCache::PlanPtr
  Prepare(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &left,
          const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &right,
          ONNX_LIGHT_NAMESPACE::core::runtime::DataType &output_type) const;
  void Execute(const ml_cpu_compute::BinaryBroadcastPlan &plan,
               const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &left,
               const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &right,
               ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &output) const;
  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  Compute(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &left,
          const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &right,
          ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt) const;

  ml_cpu_compute::BinaryOperationDescriptor descriptor_;
  std::string kernel_name_;
  ml_cpu_compute::BinaryExecutionTuning tuning_;
  mutable ml_cpu_compute::BinaryBroadcastPlanCache plan_cache_;
};

void RegisterBinaryKernels();

} // namespace onnx_light_cpu
