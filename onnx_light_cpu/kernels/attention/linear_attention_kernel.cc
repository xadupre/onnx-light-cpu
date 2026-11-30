// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/attention/linear_attention_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "onnx_light_cpu/kernels/kernel_registration.h"

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <memory>
#include <stdexcept>
#include <utility>

namespace onnx_light_cpu {
namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::DataType;
using rt_ns::RuntimeContext;
using rt_ns::Tensor;

const LinearAttentionKernelConfig &Config() {
  static const LinearAttentionKernelConfig config{
      LinearAttentionKernel::kName,
      {},
      {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16},
  };
  return config;
}

} // namespace

LinearAttentionKernel::Result
LinearAttentionKernel::operator()(const Tensor &query, const Tensor &key, const Tensor &value,
                                  const Attributes &attributes, const Tensor *past_state,
                                  const Tensor *decay, const Tensor *beta, RuntimeContext *rt,
                                  bool has_state_output) const {
  const RuntimeExecutionScope execution_scope(rt);
  if (ctx_.opset.version < 29 && attributes.value_heads != 0) {
    throw std::invalid_argument(std::string(kName) + ": v_num_heads requires opset 29.");
  }
  return InvokeLinearAttentionKernel(Config(), query, key, value, attributes, past_state, decay,
                                     beta, rt, has_state_output);
}

void LinearAttentionKernel::Run(RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope(&rt);
  const bool version29 = ctx_.opset.version >= 29;
  if (!version29 && rt_ns::FindAttribute(*node_, "v_num_heads") != nullptr) {
    throw std::invalid_argument(std::string(kName) + ": v_num_heads requires opset 29.");
  }
  RunLinearAttentionKernelNode(Config(), *node_, rt, version29);
}

void RegisterLinearAttentionKernel() {
  rt_ns::NodeKernelFn factory =
      [](const NodeProto &node, RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    auto kernel = std::make_unique<LinearAttentionKernel>(kernel_context);
    kernel->set_node(node);
    return kernel;
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "LinearAttention";
  info.device = sym_ns::Device::kCPU;
  info.kernel_name = LinearAttentionKernel::kName;
  info.types = Config().supported_types;
  info.since_version = 27;
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cpu
