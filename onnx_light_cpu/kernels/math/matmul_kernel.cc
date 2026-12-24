// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/math/matmul_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/math/gemm/gemm_plan.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/kernels/math/prepared_gemm_weights.h"

#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/memory/temporary_buffer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace onnx_light_cpu {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using NodeProto = ONNX_LIGHT_NAMESPACE::NodeProto;
using DataType = rt_ns::DataType;
using ml_cpu_compute::GemmOutputConversion;
using RuntimeContext = rt_ns::RuntimeContext;
using Shape = rt_ns::Shape;
using Tensor = rt_ns::Tensor;

namespace {

template <typename T>
std::unique_ptr<ml_cpu_compute::MatMulPlan<T>> MakePlan(std::span<const std::size_t> a_shape,
                                                        std::span<const std::size_t> b_shape,
                                                        const MatMulAttributes &attributes) {
  return std::make_unique<ml_cpu_compute::MatMulPlan<T>>(a_shape, b_shape, attributes.trans_a,
                                                         attributes.trans_b, std::span<const T>{},
                                                         static_cast<T>(attributes.alpha));
}

// Unsigned copy of a tensor shape kept on the stack; ``Shape`` never exceeds ``kMaxRank``.
struct SizeShape {
  std::array<std::size_t, Shape::kMaxRank> dims{};
  std::size_t rank = 0;

  operator std::span<const std::size_t>() const noexcept { return {dims.data(), rank}; }
};

SizeShape ShapeAsSize(const Shape &shape) {
  SizeShape result;
  for (const std::int64_t dimension : shape) {
    if (dimension < 0) {
      throw std::invalid_argument(
          "onnx_light_cpu::MatMulKernel: dynamic dimensions are unsupported.");
    }
    result.dims[result.rank++] = static_cast<std::size_t>(dimension);
  }
  return result;
}

Shape OutputShape(std::span<const std::size_t> shape) {
  Shape result;
  result.reserve(shape.size());
  for (const std::size_t dimension : shape) {
    result.push_back(static_cast<std::int64_t>(dimension));
  }
  return result;
}

std::size_t ElementCount(std::span<const std::size_t> shape) {
  std::size_t count = 1;
  for (const std::size_t dimension : shape) {
    count *= dimension;
  }
  return count;
}

template <typename T>
Tensor ComputeFloating(const Tensor &a, const Tensor &b, RuntimeContext *rt,
                       const ml_cpu_compute::MatMulPlan<T> &plan) {
  const Shape output_shape = OutputShape(plan.output_shape());
  const std::size_t output_elements = ElementCount(plan.output_shape());
  const std::size_t bytes = output_elements * sizeof(T);
  Tensor y = rt != nullptr ? rt->MakeOutputTensor(0, a.data_type, output_shape, bytes)
                           : rt_ns::MakeOutputTensor(a.data_type, output_shape, bytes, nullptr);
  const auto *a_data = reinterpret_cast<const T *>(a.bytes());
  const auto *b_data = reinterpret_cast<const T *>(b.bytes());
  auto *y_data = reinterpret_cast<T *>(y.mutable_bytes());
  plan.Execute(a_data, b_data, y_data);
  return y;
}

template <typename T>
Tensor ComputeInteger(const Tensor &a, const Tensor &b, RuntimeContext *rt,
                      std::span<const std::size_t> a_shape, std::span<const std::size_t> b_shape) {
  const ml_cpu_compute::IntegerMatMulExecutionPlan plan(a_shape, b_shape);
  const Shape output_shape = OutputShape(plan.output_shape());
  const auto byte_count = [](const Shape &shape, const char *name) {
    constexpr const char *routine = "MatMulKernel";
    const auto count = ml_cpu_compute::CheckedShapeIndexProduct(shape, routine, name);
    return ml_cpu_compute::CheckedByteSize(ml_cpu_compute::CheckedDimension(count, routine, name),
                                           sizeof(T), routine, name);
  };
  if (a.size_bytes() != byte_count(a.shape, "input A") ||
      b.size_bytes() != byte_count(b.shape, "input B")) {
    throw std::invalid_argument("onnx_light_cpu::MatMulKernel: invalid integer input size.");
  }
  const auto bytes = byte_count(output_shape, "output");
  Tensor y = rt != nullptr ? rt->MakeOutputTensor(0, a.data_type, output_shape, bytes)
                           : rt_ns::MakeOutputTensor(a.data_type, output_shape, bytes, nullptr);
  // Signed and unsigned inputs use the same bit patterns modulo 2^32 or 2^64.
  plan.Execute(reinterpret_cast<const T *>(a.bytes()), reinterpret_cast<const T *>(b.bytes()),
               reinterpret_cast<T *>(y.mutable_bytes()));
  return y;
}

Tensor ComputeHalf(const Tensor &a, const Tensor &b, RuntimeContext *rt, bool bfloat16,
                   const ml_cpu_compute::MatMulPlan<float> &plan) {
  const auto *a_bits = reinterpret_cast<const std::uint16_t *>(a.bytes());
  const auto *b_bits = reinterpret_cast<const std::uint16_t *>(b.bytes());
  const Shape output_shape = OutputShape(plan.output_shape());
  const std::size_t output_elements = ElementCount(plan.output_shape());
  Tensor y = rt != nullptr
                 ? rt->MakeOutputTensor(0, a.data_type, output_shape,
                                        output_elements * sizeof(std::uint16_t))
                 : rt_ns::MakeOutputTensor(a.data_type, output_shape,
                                           output_elements * sizeof(std::uint16_t), nullptr);
  const ml_cpu_compute::GemmPlan<float> &float_plan = plan.gemm_plan();
  const ml_cpu_compute::GemmHalfPlan half_plan(ml_cpu_compute::GemmHalfPlanOptions{
      bfloat16, float_plan.trans_a(), float_plan.trans_b(), float_plan.m(), float_plan.n(),
      float_plan.k(), float_plan.alpha()});
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = bfloat16 ? ml_cpu_compute::GemmOutputConversion::kBFloat16
                                        : ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = reinterpret_cast<std::uint16_t *>(y.mutable_bytes());
  rt_ns::detail::TemporaryTypedBuffer<float> output(
      output_elements, rt != nullptr ? rt->execution_allocator() : nullptr,
      "MatMul FP32 workspace");
  plan.ExecuteHalf(half_plan, a_bits, b_bits, epilogue, output.data());
  return y;
}

// The wide product has no scale, so it only serves unscaled products.
template <typename T> bool IsUnscaled(const ml_cpu_compute::MatMulPlan<T> &plan) {
  return plan.gemm_plan().alpha() == T(1);
}

template <typename T>
bool UsesPrepared(const PreparedGemmWeights *prepared, const Tensor &b, RuntimeContext *rt,
                  const ml_cpu_compute::MatMulPlan<T> &plan) {
  const auto &gemm = plan.gemm_plan();
  // Prepared panels fold contiguous A batches into rows, which a transposed A breaks.
  if (prepared == nullptr || rt == nullptr || b.shape.size() != 2 || gemm.trans_a() ||
      ElementCount(plan.output_shape()) == 0 || !prepared->Matches(b, *rt, gemm.trans_b())) {
    return false;
  }
  const auto rows = plan.batch_count() * gemm.m();
  if (!PrefersPreparedGemm(b.data_type, rows, gemm.n(), gemm.k(), gemm.trans_b(),
                           prepared->compact_float32) &&
      !(b.data_type == DataType::FLOAT && IsUnscaled(plan) &&
        ml_cpu_compute::detail::CanUseGemmPreparedBWideProduct(rows, gemm.n(), gemm.k(),
                                                               GemmOutputConversion::kNone))) {
    return false;
  }
  rt->RecordKernelUsage("MatMul.prepared_b");
  if (prepared->compact_float32) {
    rt->RecordKernelUsage("MatMul.prepared_b.f16_storage");
  }
  return true;
}

bool TryExecutePreparedWide(const Tensor &a, const Tensor &b, Tensor &y, RuntimeContext &rt,
                            std::size_t m, std::size_t n, std::size_t k,
                            GemmOutputConversion conversion) {
  if (!ml_cpu_compute::detail::CanUseGemmPreparedBWideProduct(m, n, k, conversion)) {
    return false;
  }
  rt.RecordKernelUsage("MatMul.prepared_b.wide");
  ml_cpu_compute::detail::GemmPreparedBWideProduct(m, n, k, conversion, a.bytes(), b.bytes(),
                                                   b.data_type == DataType::FLOAT16,
                                                   y.mutable_bytes());
  return true;
}

template <typename T>
Tensor ComputePreparedFloating(const Tensor &a, RuntimeContext &rt,
                               const ml_cpu_compute::MatMulPlan<T> &plan, const Tensor &packed) {
  const auto &gemm = plan.gemm_plan();
  // B is shared by every batch, so contiguous A batches fold into one row-major product.
  const std::size_t rows = plan.batch_count() * gemm.m();
  Tensor y = rt.MakeOutputTensor(0, a.data_type, OutputShape(plan.output_shape()),
                                 rows * gemm.n() * sizeof(T));
  if constexpr (std::is_same_v<T, float>) {
    if (IsUnscaled(plan) && TryExecutePreparedWide(a, packed, y, rt, rows, gemm.n(), gemm.k(),
                                                   GemmOutputConversion::kNone)) {
      return y;
    }
  }
  rt_ns::detail::TemporaryTypedBuffer<T> workspace(
      ml_cpu_compute::detail::GemmPreparedBWorkspaceElements(rows, gemm.k(), false),
      rt.execution_allocator(), "MatMul prepared A workspace");
  ExecutePreparedGemmProduct(rows, gemm.n(), gemm.k(), gemm.alpha(), a.As<T>(), packed,
                             ml_cpu_compute::detail::GemmPreparedBBias<T>{},
                             reinterpret_cast<T *>(y.mutable_bytes()), workspace.data());
  return y;
}

Tensor ComputePreparedHalf(const Tensor &a, RuntimeContext &rt, bool bfloat16,
                           const ml_cpu_compute::MatMulPlan<float> &plan, const Tensor &packed) {
  const auto &gemm = plan.gemm_plan();
  const std::size_t rows = plan.batch_count() * gemm.m();
  const std::size_t output_elements = rows * gemm.n();
  Tensor y = rt.MakeOutputTensor(0, a.data_type, OutputShape(plan.output_shape()),
                                 output_elements * sizeof(std::uint16_t));
  const auto conversion =
      bfloat16 ? GemmOutputConversion::kBFloat16 : GemmOutputConversion::kFloat16;
  if (IsUnscaled(plan) &&
      TryExecutePreparedWide(a, packed, y, rt, rows, gemm.n(), gemm.k(), conversion)) {
    return y;
  }
  rt_ns::detail::TemporaryTypedBuffer<float> a_workspace(
      ml_cpu_compute::detail::GemmPreparedBWorkspaceElements(rows, gemm.k(), true),
      rt.execution_allocator(), "MatMul prepared A workspace");
  rt_ns::detail::TemporaryTypedBuffer<float> output(output_elements, rt.execution_allocator(),
                                                    "MatMul FP32 workspace");
  ExecutePreparedHalfGemmProduct(bfloat16, rows, gemm.n(), gemm.k(), gemm.alpha(),
                                 reinterpret_cast<const std::uint16_t *>(a.bytes()), packed,
                                 output.data(), a_workspace.data());
  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = conversion;
  epilogue.converted_output = reinterpret_cast<std::uint16_t *>(y.mutable_bytes());
  ml_cpu_compute::ApplyGemmEpilogue(rows, gemm.n(), epilogue, output.data());
  return y;
}

} // namespace

struct MatMulKernel::MatMulPlanCache {
  int data_type = 0;
  std::vector<std::size_t> a_shape;
  std::vector<std::size_t> b_shape;
  std::unique_ptr<ml_cpu_compute::MatMulPlan<float>> plan_f32;
  std::unique_ptr<ml_cpu_compute::MatMulPlan<double>> plan_f64;

  // The owning kernel's attributes never change, so shapes and type identify a plan.
  template <typename T>
  const ml_cpu_compute::MatMulPlan<T> &
  GetOrBuild(int type, std::span<const std::size_t> current_a_shape,
             std::span<const std::size_t> current_b_shape, const MatMulAttributes &attributes) {
    std::unique_ptr<ml_cpu_compute::MatMulPlan<T>> &slot = Slot<T>();
    const bool shapes_match = a_shape.size() == current_a_shape.size() &&
                              b_shape.size() == current_b_shape.size() &&
                              std::equal(a_shape.begin(), a_shape.end(), current_a_shape.begin()) &&
                              std::equal(b_shape.begin(), b_shape.end(), current_b_shape.begin());
    if (slot == nullptr || data_type != type || !shapes_match) {
      slot = MakePlan<T>(current_a_shape, current_b_shape, attributes);
      data_type = type;
      a_shape.assign(current_a_shape.begin(), current_a_shape.end());
      b_shape.assign(current_b_shape.begin(), current_b_shape.end());
    }
    return *slot;
  }

private:
  template <typename T> std::unique_ptr<ml_cpu_compute::MatMulPlan<T>> &Slot() {
    if constexpr (std::is_same_v<T, float>) {
      return plan_f32;
    } else {
      static_assert(std::is_same_v<T, double>);
      return plan_f64;
    }
  }
};

MatMulKernel::MatMulKernel(const rt_ns::KernelContext &ctx)
    : MatMulKernel(ctx, MatMulAttributes{}, kName) {}

MatMulKernel::MatMulKernel(const rt_ns::KernelContext &ctx, MatMulAttributes attributes,
                           const char *kernel_name)
    : KernelBase(ctx), plan_cache_(std::make_unique<MatMulPlanCache>()), attributes_(attributes),
      kernel_name_(kernel_name) {}

MatMulKernel::~MatMulKernel() = default;

bool MatMulKernel::HasPreparations(const std::unordered_set<std::string> &immutable_inputs) const {
  return node_ != nullptr && node_->input_size() == 2 && !attributes_.trans_a &&
         immutable_inputs.contains(node_->input(1));
}

void MatMulKernel::DeclarePreparations(const std::unordered_set<std::string> &immutable_inputs,
                                       std::vector<rt_ns::KernelPreparation> &preparations) {
  if (HasPreparations(immutable_inputs)) {
    preparations.push_back(
        MakeGemmWeightPreparation(node_->input(1), attributes_.trans_b, prepared_weights_));
  }
}

Tensor MatMulKernel::Compute(const Tensor &a, const Tensor &b, RuntimeContext *rt,
                             MatMulPlanCache *cache, const PreparedGemmWeights *prepared,
                             const MatMulAttributes &attributes) {
  if (a.data_type != b.data_type) {
    throw std::invalid_argument("onnx_light_cpu::MatMulKernel: inputs must share the same dtype.");
  }
  const auto a_shape = ShapeAsSize(a.shape);
  const auto b_shape = ShapeAsSize(b.shape);
  const bool plain = !attributes.trans_a && !attributes.trans_b && attributes.alpha == 1.0f;
  switch (static_cast<DataType>(a.data_type)) {
  case DataType::INT32:
  case DataType::UINT32:
  case DataType::INT64:
  case DataType::UINT64:
    if (!plain) {
      throw std::invalid_argument("onnx_light_cpu::MatMulKernel: transposed or scaled integer "
                                  "products are unsupported.");
    }
    if (a.data_type == DataType::INT32 || a.data_type == DataType::UINT32) {
      return ComputeInteger<std::uint32_t>(a, b, rt, a_shape, b_shape);
    }
    return ComputeInteger<std::uint64_t>(a, b, rt, a_shape, b_shape);
  case DataType::FLOAT: {
    std::unique_ptr<ml_cpu_compute::MatMulPlan<float>> transient;
    const ml_cpu_compute::MatMulPlan<float> *plan;
    if (cache == nullptr) {
      transient = MakePlan<float>(a_shape, b_shape, attributes);
      plan = transient.get();
    } else {
      plan = &cache->GetOrBuild<float>(a.data_type, a_shape, b_shape, attributes);
    }
    if (UsesPrepared(prepared, b, rt, *plan)) {
      return ComputePreparedFloating<float>(a, *rt, *plan, prepared->Packed(*rt));
    }
    return ComputeFloating<float>(a, b, rt, *plan);
  }
  case DataType::DOUBLE: {
    std::unique_ptr<ml_cpu_compute::MatMulPlan<double>> transient;
    const ml_cpu_compute::MatMulPlan<double> *plan;
    if (cache == nullptr) {
      transient = MakePlan<double>(a_shape, b_shape, attributes);
      plan = transient.get();
    } else {
      plan = &cache->GetOrBuild<double>(a.data_type, a_shape, b_shape, attributes);
    }
    if (UsesPrepared(prepared, b, rt, *plan)) {
      return ComputePreparedFloating<double>(a, *rt, *plan, prepared->Packed(*rt));
    }
    return ComputeFloating<double>(a, b, rt, *plan);
  }
  case DataType::FLOAT16:
  case DataType::BFLOAT16: {
    std::unique_ptr<ml_cpu_compute::MatMulPlan<float>> transient;
    const ml_cpu_compute::MatMulPlan<float> *plan;
    if (cache == nullptr) {
      transient = MakePlan<float>(a_shape, b_shape, attributes);
      plan = transient.get();
    } else {
      plan = &cache->GetOrBuild<float>(a.data_type, a_shape, b_shape, attributes);
    }
    const bool bfloat16 = static_cast<DataType>(a.data_type) == DataType::BFLOAT16;
    if (UsesPrepared(prepared, b, rt, *plan)) {
      return ComputePreparedHalf(a, *rt, bfloat16, *plan, prepared->Packed(*rt));
    }
    return ComputeHalf(a, b, rt, bfloat16, *plan);
  }
  default:
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulKernel: unsupported data type; expected FLOAT, DOUBLE, FLOAT16, "
        "BFLOAT16, INT32, INT64, UINT32 or UINT64.");
  }
}

Tensor MatMulKernel::operator()(const Tensor &a, const Tensor &b, RuntimeContext *rt) const {
  const RuntimeExecutionScope execution_scope(rt);
  return Compute(a, b, rt, nullptr, nullptr, attributes_);
}

void MatMulKernel::Run(RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope(&rt);
  rt.RecordKernelUsage(kernel_name_);
  const NodeProto &node = *node_;
  rt_ns::RequireOutputCount(node, 1);
  const Tensor &a = rt_ns::GetInput(node, 0, rt);
  const Tensor &b = rt_ns::GetInput(node, 1, rt);
  rt_ns::SetOutput(node, 0,
                   Compute(a, b, &rt, plan_cache_.get(), prepared_weights_.get(), attributes_), rt);
}

void RegisterMatMulKernel() {
  rt_ns::NodeKernelFn matmul =
      [](const NodeProto &node, RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    auto kernel = std::make_unique<MatMulKernel>(kernel_context);
    kernel->set_node(node);
    return kernel;
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "MatMul";
  info.device = sym_ns::Device::kCPU;
  info.kernel_name = MatMulKernel::kName;
  info.types = {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16,
                DataType::INT32, DataType::INT64,  DataType::UINT32,  DataType::UINT64};
  RegisterKernel(std::move(info), std::move(matmul));
}

} // namespace onnx_light_cpu
