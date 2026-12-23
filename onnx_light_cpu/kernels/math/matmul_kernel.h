// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_light_cpu/kernels/math/prepared_gemm_weights.h"

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace onnx_light_cpu {

/// Transposes and scale applied by a matrix product, as in ``com.microsoft::FusedMatMul``.
struct MatMulAttributes {
  /// Swaps the last two axes of A.
  bool trans_a = false;
  /// Swaps the last two axes of B.
  bool trans_b = false;
  /// Scales the product.
  float alpha = 1.0f;
};

/// SIMD-accelerated kernel for the ONNX ``MatMul`` operator.
class MatMulKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  explicit MatMulKernel(const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);
  MatMulKernel(const MatMulKernel &) = delete;
  MatMulKernel &operator=(const MatMulKernel &) = delete;
  ~MatMulKernel() override;

  static constexpr const char *kName = "onnx_light_cpu::MatMul";

  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;
  bool HasPreparations(const std::unordered_set<std::string> &immutable_inputs) const override;
  void DeclarePreparations(
      const std::unordered_set<std::string> &immutable_inputs,
      std::vector<ONNX_LIGHT_NAMESPACE::core::runtime::KernelPreparation> &preparations) override;

  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &a,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &b,
             ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt = nullptr) const;

protected:
  /// Builds a product with transposed or scaled operands, reported as ``kernel_name``.
  MatMulKernel(const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx,
               MatMulAttributes attributes, const char *kernel_name);

private:
  struct MatMulPlanCache;
  std::unique_ptr<MatMulPlanCache> plan_cache_;
  std::unique_ptr<PreparedGemmWeights> prepared_weights_;
  MatMulAttributes attributes_;
  const char *kernel_name_;

  static ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  Compute(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &a,
          const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &b,
          ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt, MatMulPlanCache *cache,
          const PreparedGemmWeights *prepared, const MatMulAttributes &attributes);
};

void RegisterMatMulKernel();

} // namespace onnx_light_cpu
