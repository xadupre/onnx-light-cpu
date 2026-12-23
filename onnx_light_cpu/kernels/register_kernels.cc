// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/register_kernels.h"

#include "onnx_light_cpu/kernels/attention/attention_kernel.h"
#include "onnx_light_cpu/kernels/attention/linear_attention_kernel.h"
#include "onnx_light_cpu/kernels/attention/rotary_embedding_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/bias_gelu_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/causal_conv_with_state_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/cdist_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/fused_matmul_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/gather_block_quantized_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/gelu_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/group_query_attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/linear_attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/matmul_nbits_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/moe_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/multi_head_attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_bias_gelu_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_causal_conv_with_state_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_cdist_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_group_query_attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_linear_attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_skip_simplified_layer_normalization_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/qmoe_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/skip_layer_normalization_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/skip_simplified_layer_normalization_kernel.h"
#include "onnx_light_cpu/kernels/elementwise/binary_kernel.h"
#include "onnx_light_cpu/kernels/elementwise/variadic_kernel.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/kernels/logical/not_kernel.h"
#include "onnx_light_cpu/kernels/math/abs_kernel.h"
#include "onnx_light_cpu/kernels/math/exp_log_kernel.h"
#include "onnx_light_cpu/kernels/math/gemm_kernel.h"
#include "onnx_light_cpu/kernels/math/integer_matmul_kernel.h"
#include "onnx_light_cpu/kernels/math/matmul_kernel.h"
#include "onnx_light_cpu/kernels/math/normalization_kernel.h"
#include "onnx_light_cpu/kernels/math/reduce_mean_kernel.h"
#include "onnx_light_cpu/kernels/math/reduce_sum_kernel.h"
#include "onnx_light_cpu/kernels/math/rms_normalization_kernel.h"
#include "onnx_light_cpu/kernels/math/sigmoid_softmax_kernel.h"
#include "onnx_light_cpu/kernels/math/simplified_layer_normalization_kernel.h"
#include "onnx_light_cpu/kernels/math/swiglu_kernel.h"
#include "onnx_light_cpu/kernels/math/tanh_kernel.h"
#include "onnx_light_cpu/kernels/tensor/cast_kernel.h"
#include "onnx_light_cpu/kernels/tensor/concat_kernel.h"
#include "onnx_light_cpu/kernels/tensor/gather_kernel.h"
#include "onnx_light_cpu/kernels/tensor/nonzero_kernel.h"
#include "onnx_light_cpu/kernels/tensor/scatter_nd_kernel.h"
#include "onnx_light_cpu/kernels/tensor/slice_kernel.h"
#include "onnx_light_cpu/kernels/tensor/split_kernel.h"
#include "onnx_light_cpu/kernels/tensor/tile_kernel.h"
#include "onnx_light_cpu/kernels/tensor/transpose_kernel.h"
#include "onnx_light_cpu/kernels/tensor/where_kernel.h"
#include "onnx_light_cpu/kernels/traditionalml/tree_ensemble_kernel.h"

#include "onnx_proto/onnx_helper.h"

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace onnx_light_cpu {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;

namespace {

using FactoryKey = std::pair<std::string, std::string>;

std::string NormalizedDomain(const std::string &domain) {
  return ONNX_LIGHT_NAMESPACE::NormaliseDomain(domain);
}

std::vector<KernelFactoryRegistration>
UniqueFactories(MicrosoftKernelImplementation implementation) {
  std::vector<KernelFactoryRegistration> unique;
  std::set<FactoryKey> seen;
  for (KernelFactoryRegistration &entry : CollectKernelFactories(implementation)) {
    const FactoryKey key{entry.info.domain, entry.info.op_type};
    if (seen.insert(key).second) {
      unique.push_back(std::move(entry));
    }
  }
  return unique;
}

KernelFactoryRegistration FindFactory(const std::string &domain, const std::string &op_type,
                                      MicrosoftKernelImplementation implementation) {
  const std::string normalized_domain = NormalizedDomain(domain);
  for (KernelFactoryRegistration &entry : UniqueFactories(implementation)) {
    if (entry.info.domain == normalized_domain && entry.info.op_type == op_type) {
      return std::move(entry);
    }
  }
  throw std::invalid_argument("onnx_light_cpu: unknown kernel '" + normalized_domain + ":" +
                              op_type + "'.");
}

struct PreparedSessionKernel {
  std::mutex mutex;
  // KernelBase retains a node pointer. Own its storage independently of the
  // caller's graph, which may be shorter-lived than a copied callback.
  ONNX_LIGHT_NAMESPACE::NodeProto node;
  std::unique_ptr<rt_ns::KernelBase> kernel;
};

struct SessionKernelCache {
  using Key = std::tuple<std::string, std::string, int64_t, std::uintptr_t,
                         ONNX_LIGHT_NAMESPACE::core::symbolic::Device, std::vector<int64_t>>;
  std::mutex mutex;
  std::map<Key, std::shared_ptr<PreparedSessionKernel>> kernels;
};

} // namespace

rt_ns::ContextualCustomKernelFn detail::AsSessionKernel(rt_ns::NodeKernelFn factory) {
  return [factory = std::move(factory), cache = std::make_shared<SessionKernelCache>()](
             const ONNX_LIGHT_NAMESPACE::NodeProto &node, rt_ns::RuntimeContext &runtime,
             const rt_ns::KernelContext &kernel_context) {
    std::vector<int64_t> inputs;
    for (const auto &name : node.input()) {
      if (name.empty() || !runtime.Has(name)) {
        inputs.push_back(-1);
        continue;
      }
      const auto &input = runtime.Get(name);
      inputs.push_back(input.data_type);
      inputs.push_back(static_cast<int64_t>(input.shape.size()));
      inputs.insert(inputs.end(), input.shape.begin(), input.shape.end());
    }
    // Include node contents, not just its address: RunNode callers can reuse
    // temporary node storage. Tensor values and buffer addresses are not plans'
    // metadata and must not prevent reuse across feeds.
    SessionKernelCache::Key key{node.SerializeAsString(),
                                kernel_context.opset.domain,
                                kernel_context.opset.version,
                                reinterpret_cast<std::uintptr_t>(kernel_context.allocator),
                                runtime.device(),
                                std::move(inputs)};
    std::shared_ptr<PreparedSessionKernel> prepared;
    {
      std::lock_guard<std::mutex> lock(cache->mutex);
      auto &slot = cache->kernels[key];
      if (!slot) {
        slot = std::make_shared<PreparedSessionKernel>();
      }
      prepared = slot;
    }
    // Some kernels mutate lazy plan caches during Run. Serialize only this
    // node/signature, leaving other nodes and signatures free to run in parallel.
    std::lock_guard<std::mutex> lock(prepared->mutex);
    if (!prepared->kernel) {
      prepared->node.CopyFrom(node);
      prepared->kernel = factory(prepared->node, runtime, kernel_context);
    }
    if (!prepared->kernel) {
      throw std::runtime_error("onnx_light_cpu: kernel factory returned null.");
    }
    prepared->kernel->Run(runtime);
  };
}

void RegisterMicrosoftKernels(MicrosoftKernelImplementation implementation) {
  KernelRegistrationScope scope;
  RegisterMicrosoftGeluKernel();
  RegisterFusedMatMulKernel();
  switch (implementation) {
  case MicrosoftKernelImplementation::NAIVE:
    RegisterNaiveBiasGeluKernel();
    RegisterNaiveCausalConvWithStateKernel();
    RegisterNaiveCDistKernel();
    RegisterNaiveGroupQueryAttentionKernel();
    RegisterMicrosoftAttentionKernel();
    RegisterMultiHeadAttentionKernel();
    RegisterNaiveMicrosoftLinearAttentionKernel();
    RegisterSkipLayerNormalizationKernel();
    RegisterNaiveSkipSimplifiedLayerNormalizationKernel();
    return;
  case MicrosoftKernelImplementation::OPTIMIZED:
    RegisterBiasGeluKernel();
    RegisterCausalConvWithStateKernel();
    RegisterCDistKernel();
    RegisterGroupQueryAttentionKernel();
    RegisterMicrosoftAttentionKernel();
    RegisterMultiHeadAttentionKernel();
    RegisterMicrosoftLinearAttentionKernel();
    RegisterSkipLayerNormalizationKernel();
    RegisterSkipSimplifiedLayerNormalizationKernel();
    return;
  }
  throw std::invalid_argument("unknown MicrosoftKernelImplementation");
}

void RegisterAllKernels() { RegisterAllKernels(MicrosoftKernelImplementation::OPTIMIZED); }

void RegisterAllKernels(MicrosoftKernelImplementation implementation) {
  // Opens a fresh duplicate-registration check for this call, unless one is
  // already active (``CollectRegisteredKernels`` opens one first so this
  // pass collects metadata instead of installing kernels; see
  // ``KernelRegistrationScope``).
  KernelRegistrationScope scope;
  RegisterAbsKernel();
  RegisterAttentionKernel();
  RegisterLinearAttentionKernel();
  RegisterBinaryKernels();
  RegisterExpKernel();
  RegisterLogKernel();
  RegisterGemmKernel();
  RegisterCastKernel();
  RegisterConcatKernel();
  RegisterGatherKernel();
  RegisterNonZeroKernel();
  RegisterReduceMeanKernel();
  RegisterReduceSumKernel();
  RegisterScatterNDKernel();
  RegisterSliceKernel();
  RegisterSplitKernel();
  RegisterTileKernel();
  RegisterTransposeKernel();
  RegisterWhereKernel();
  RegisterMatMulKernel();
  RegisterIntegerMatMulKernels();
  RegisterNotKernel();
  RegisterNormalizationKernels();
  RegisterRmsNormalizationKernel();
  RegisterRotaryEmbeddingKernels();
  RegisterSigmoidKernel();
  RegisterTanhKernel();
  RegisterSimplifiedLayerNormalizationKernel();
  RegisterSoftmaxKernel();
  RegisterSwiGLUKernel();
  RegisterTreeEnsembleKernel();
  RegisterVariadicElementwiseKernels();
  RegisterMicrosoftKernels(implementation);
  RegisterMatMulNBitsKernel();
  RegisterGatherBlockQuantizedKernel();
  RegisterMoEKernel();
  RegisterQMoEKernel();
}

bool RegisterKernelGlobal(const std::string &domain, const std::string &op_type, bool replace,
                          MicrosoftKernelImplementation implementation) {
  KernelFactoryRegistration entry = FindFactory(domain, op_type, implementation);
  return detail::InstallKernel(std::move(entry), replace);
}

std::size_t RegisterAllKernelsGlobal(bool replace, MicrosoftKernelImplementation implementation) {
  std::size_t count = 0;
  for (KernelFactoryRegistration &entry : UniqueFactories(implementation)) {
    count += detail::InstallKernel(std::move(entry), replace) ? 1 : 0;
  }
  return count;
}

bool RegisterKernelForSession(rt_ns::RuntimeContext &session, const std::string &domain,
                              const std::string &op_type, bool replace,
                              MicrosoftKernelImplementation implementation) {
  KernelFactoryRegistration entry = FindFactory(domain, op_type, implementation);
  const std::string key = entry.info.domain + ":" + entry.info.op_type;
  if (!replace && session.custom_kernels().find(key) != session.custom_kernels().end()) {
    return false;
  }
  return session.RegisterKernelFn(entry.info.domain, entry.info.op_type, entry.info.device,
                                  std::move(entry.factory), replace);
}

std::size_t RegisterAllKernelsForSession(rt_ns::RuntimeContext &session, bool replace,
                                         MicrosoftKernelImplementation implementation) {
  std::size_t count = 0;
  for (KernelFactoryRegistration &entry : UniqueFactories(implementation)) {
    const std::string key = entry.info.domain + ":" + entry.info.op_type;
    if (!replace && session.custom_kernels().find(key) != session.custom_kernels().end()) {
      continue;
    }
    session.RegisterKernelFn(entry.info.domain, entry.info.op_type, entry.info.device,
                             std::move(entry.factory), replace);
    ++count;
  }
  return count;
}

} // namespace onnx_light_cpu
