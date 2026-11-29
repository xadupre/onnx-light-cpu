// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_light_cpu/kernels/math/prepared_gemm_weights.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#ifndef ONNX_LIGHT_NAMESPACE
#define ONNX_LIGHT_NAMESPACE onnx_light
#endif

namespace onnx_light_cpu {

/// SIMD-accelerated onnx-light kernel for the ONNX ``Gemm`` operator.
///
/// ``GemmKernel`` derives from onnx-light's
/// :cpp:class:`onnx_light::core::runtime::KernelBase` so it plugs into the
/// runtime exactly like a built-in kernel: the dispatch table constructs it
/// once per node and calls :cpp:func:`Run` on every execution. The computation
///
///     Y = alpha * op(A) @ op(B) + beta * C
///
/// (where ``op(X)`` transposes ``X`` when the corresponding ``transA`` /
/// ``transB`` attribute is set) uses private register-blocked SIMD dispatch
/// for ``float32`` and ``float64``. ``float16`` and ``bfloat16`` inputs are
/// accumulated in ``float32`` and rounded back down for the output, matching
/// common fp16/bf16 GEMM backend conventions. The optional bias ``C`` is
/// consumed directly as a scalar, row, column, or matrix view without
/// materializing an expanded ``M x N`` tensor. FP16/BF16 narrowing is combined
/// with the bias epilogue. Since opset 29, vector and higher-rank ``A`` inputs
/// are supported; ``transA`` swaps only the final two axes and is ignored for
/// vectors. ``B`` remains rank 2 and ``C`` broadcasts against the full output shape.
class GemmKernel : public ONNX_LIGHT_NAMESPACE::core::runtime::KernelBase {
public:
  /// Constructs the kernel and eagerly allocates the immutable-plan cache so no
  /// per-run lazy initialization (and its data race) is needed.
  explicit GemmKernel(const ONNX_LIGHT_NAMESPACE::core::runtime::KernelContext &ctx);

  GemmKernel(const GemmKernel &) = delete;
  GemmKernel &operator=(const GemmKernel &) = delete;

  /// Declared so the ``std::unique_ptr`` to the incomplete plan cache can be
  /// destroyed where the cache type is complete (in the translation unit).
  ~GemmKernel() override;

  /// Library-qualified name identifying this kernel, recorded through
  /// :cpp:func:`RuntimeContext::RecordKernelUsage` on every :cpp:func:`Run` when
  /// enabled so callers can tell this kernel apart from onnx-light's built-in ``Gemm``.
  static constexpr const char *kName = "onnx_light_cpu::Gemm";
  static constexpr std::uint32_t kTuningAbi = 1;

  /// Returns the number of live instances in this library. Intended for
  /// lifecycle regression tests that verify lazy backend-test registration.
  static std::int64_t ActiveInstanceCountForTesting() noexcept;

  static void RegisterTuningSchemas();
  ONNX_LIGHT_NAMESPACE::core::runtime::KernelTuningKey
  TuningKey(int32_t element_type) const override;
  void
  Configure(const ONNX_LIGHT_NAMESPACE::core::runtime::KernelTuningParameters &parameters) override;

  /// Reads the node's ``A``, ``B`` and optional ``C`` inputs together with the
  /// ``alpha``, ``beta``, ``transA`` and ``transB`` attributes, computes the
  /// general matrix multiplication and stores the single output back into
  /// ``rt``.
  void Run(ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext &rt) override;

  /// A constant ``B`` is packed once into shared panels for every supported dtype.
  bool HasPreparations(const std::unordered_set<std::string> &immutable_inputs) const override;
  void DeclarePreparations(
      const std::unordered_set<std::string> &immutable_inputs,
      std::vector<ONNX_LIGHT_NAMESPACE::core::runtime::KernelPreparation> &preparations) override;

  /// Allocates a fresh output tensor and writes
  /// ``alpha * op(A) @ op(B) + beta * C`` into it, broadcasting the bias ``c``
  /// to the ``M x N`` output shape. When ``rt`` is non-null its allocator backs
  /// the output buffer.
  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &a,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &b,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &c, float alpha, float beta,
             bool trans_a, bool trans_b,
             ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt = nullptr) const;

  /// Same as above but for a ``Gemm`` node without a bias input: allocates a
  /// fresh output tensor and writes ``alpha * op(A) @ op(B)`` into it.
  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  operator()(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &a,
             const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &b, float alpha, bool trans_a,
             bool trans_b, ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt = nullptr) const;

private:
  /// Immutable FP32/FP64 :cpp:class:`GemmPlan` prepared once per node and reused
  /// across runs (Roadmap PR06.4). The cached algorithm, blocking, and thread
  /// count are only re-derived when the dtype/shape/attributes change; the plan
  /// is defined in the implementation file to keep this header decoupled from
  /// the ``impl`` layer.
  struct GemmPlanCache;
  std::unique_ptr<GemmPlanCache> plan_cache_;
  std::unique_ptr<PreparedGemmWeights> prepared_weights_;

  struct Tuning {
    std::size_t mc = 0;
    std::size_t nc = 0;
    std::size_t kc = 0;
    std::size_t compact_mc = 0;
    std::size_t compact_nc = 0;
    std::size_t compact_kc = 0;
    std::size_t maximum_participants = 0;
  };
  Tuning tuning_;

  /// Shared computation for the operator ``Run`` and ``operator()`` paths. When
  /// ``cache`` is non-null, the FP32/FP64 paths retrieve or rebuild a keyed
  /// immutable plan through it; otherwise a transient plan is prepared.
  ONNX_LIGHT_NAMESPACE::core::runtime::Tensor
  Compute(const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &a,
          const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor &b,
          const ONNX_LIGHT_NAMESPACE::core::runtime::Tensor *c, float alpha, float beta,
          bool trans_a, bool trans_b, ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext *rt,
          GemmPlanCache *cache, const Tuning &tuning, const PreparedGemmWeights *prepared) const;
};

/// Registers the onnx-light-cpu ``Gemm`` kernel into onnx-light's shared
/// ``KernelDispatchTable`` for the CPU device.
///
/// After this call, every ``Gemm`` node dispatched by onnx-light's runtime
/// (``RunNode`` / ``RuntimeSession``, and therefore any model executed through
/// ``ReferenceEvaluator``) resolves to :cpp:class:`GemmKernel`, so any ONNX
/// model using ``Gemm`` runs the SIMD-accelerated kernel. Registering under the
/// default ONNX domain replaces the built-in ``Gemm`` entry.
void RegisterGemmKernel();

} // namespace onnx_light_cpu
