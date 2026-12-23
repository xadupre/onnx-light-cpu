// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/com_microsoft/fused_matmul_kernel.h"

#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace onnx_light_cpu {

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::DataType;
using rt_ns::RuntimeContext;

bool ReadFlag(const NodeProto &node, const char *name) {
  const auto value = rt_ns::GetAttributeIntOrDefault(node, name, 0);
  if (value != 0 && value != 1) {
    throw std::invalid_argument(std::string("onnx_light_cpu::FusedMatMul: attribute ") + name +
                                " must be 0 or 1.");
  }
  return value != 0;
}

MatMulAttributes ReadAttributes(const NodeProto &node) {
  if (ReadFlag(node, "transBatchA") || ReadFlag(node, "transBatchB")) {
    throw std::invalid_argument(
        "onnx_light_cpu::FusedMatMul: transBatchA and transBatchB are not supported.");
  }
  return MatMulAttributes{ReadFlag(node, "transA"), ReadFlag(node, "transB"),
                          rt_ns::GetAttributeFloatOrDefault(node, "alpha", 1.0f)};
}

} // namespace

FusedMatMulKernel::FusedMatMulKernel(const NodeProto &node, const rt_ns::KernelContext &ctx)
    : FusedMatMulKernel(ctx, ReadAttributes(node)) {}

FusedMatMulKernel::FusedMatMulKernel(const rt_ns::KernelContext &ctx, MatMulAttributes attributes)
    : MatMulKernel(ctx, attributes, kName) {}

void RegisterFusedMatMulKernel() {
  rt_ns::NodeKernelFn factory =
      [](const NodeProto &node, RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    auto kernel = std::make_unique<FusedMatMulKernel>(node, kernel_context);
    kernel->set_node(node);
    return kernel;
  };
  KernelRegistration info;
  info.domain = kMicrosoftDomain;
  info.op_type = "FusedMatMul";
  info.device = sym_ns::Device::kCPU;
  info.kernel_name = FusedMatMulKernel::kName;
  info.types = {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16};
  info.since_version = 1;
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cpu
