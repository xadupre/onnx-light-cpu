// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"

#include <cstdint>
#include <vector>

namespace onnx_light_cpu {

/// ONNX Transpose for whole-byte element types.
///
/// Unit dimensions are dropped and input axes that stay adjacent are merged
/// before copying, so a permutation that keeps the innermost axis copies
/// contiguous blocks and any other permutation copies strided rows. Work is
/// split with the runtime executor.
class TransposeKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  using ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase::KernelBase;
  TransposeKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                  const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);

  static constexpr const char *kName = "onnx_light_cpu::Transpose";
  static constexpr bool CanRunInPlace() noexcept { return false; }
  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;

  /// An empty ``perm`` reverses the axes.
  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &data,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Shape &perm,
             ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt = nullptr) const;

  /// Output must have the expected dtype, shape, byte size and not overlap the input.
  void operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &data,
                  const ONNX_LIGHT_NAMESPACE::core::runtime::Shape &perm,
                  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &output) const;

private:
  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  Compute(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &data,
          const ONNX_LIGHT_NAMESPACE::core::runtime::Shape &perm,
          ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt) const;

  // ``perm`` attribute of ``perm_node_``, reparsed when another node is attached.
  const ONNX_LIGHT_NAMESPACE::NodeProto *perm_node_ = nullptr;
  std::vector<int64_t> perm_;
};

void RegisterTransposeKernel();

} // namespace onnx_light_cpu
