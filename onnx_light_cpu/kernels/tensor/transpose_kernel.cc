// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/tensor/transpose_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "ml_cpu_compute/execution.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/kernels/tensor_buffer_validation.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_lib/common/safe_math.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace onnx_light_cpu {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
using rt_ns::DataType;
using rt_ns::Shape;
using rt_ns::Tensor;

namespace {

[[noreturn]] void Invalid(const char *message) {
  throw std::invalid_argument(std::string("onnx_light_cpu::Transpose: ") + message);
}

int64_t Multiply(int64_t left, int64_t right) {
  int64_t result;
  if (ONNX_LIGHT_NAMESPACE::checked_mul_overflow(left, right, &result)) {
    Invalid("shape or byte arithmetic overflow.");
  }
  return result;
}

std::size_t Size(int64_t value) { return ONNX_LIGHT_NAMESPACE::safe_cast_to_size(value, Invalid); }

void ValidateBuffer(const Tensor &tensor, std::size_t bytes) {
  if (tensor.is_device_resident() || tensor.size_bytes() != bytes ||
      (bytes != 0 && tensor.bytes() == nullptr)) {
    Invalid("tensor buffer size does not match shape.");
  }
}

// Copy described with the output axes in order, after unit dimensions are
// dropped and adjacent input axes are merged. ``strides`` are input element
// strides; the last axis is the copied row.
struct TransposePlan {
  Shape shape;
  std::size_t bytes = 0;
  std::size_t width = 0;
  std::size_t rank = 0;
  std::array<int64_t, Shape::kMaxRank> dims{};
  std::array<int64_t, Shape::kMaxRank> strides{};
};

TransposePlan PrepareTranspose(const Tensor &data, const Shape &perm) {
  const std::size_t rank = data.shape.size();
  Shape resolved;
  if (perm.empty()) {
    for (std::size_t i = rank; i-- > 0;) {
      resolved.push_back(static_cast<int64_t>(i));
    }
  } else {
    if (perm.size() != rank) {
      Invalid("perm length must match input rank.");
    }
    std::array<bool, Shape::kMaxRank> seen{};
    for (int64_t axis : perm) {
      if (axis < 0 || static_cast<std::size_t>(axis) >= rank) {
        Invalid("perm has an out-of-range axis.");
      }
      if (seen[static_cast<std::size_t>(axis)]) {
        Invalid("perm has duplicate axes.");
      }
      seen[static_cast<std::size_t>(axis)] = true;
    }
    resolved = perm;
  }

  TransposePlan plan;
  plan.width = data.element_size();
  const int64_t count = tensor_validation::CheckedProduct(data.shape, 0, rank, "Transpose");
  plan.bytes = Size(Multiply(count, static_cast<int64_t>(plan.width)));
  ValidateBuffer(data, plan.bytes);
  for (std::size_t i = 0; i < rank; ++i) {
    plan.shape.push_back(data.shape[static_cast<std::size_t>(resolved[i])]);
  }
  if (count == 0) {
    return plan;
  }

  // Unit dimensions do not move any element. The remaining input axes are
  // numbered in input order so adjacency survives their removal.
  std::array<int64_t, Shape::kMaxRank> kept_position{};
  int64_t kept = 0;
  for (std::size_t axis = 0; axis < rank; ++axis) {
    kept_position[axis] = data.shape[axis] > 1 ? kept++ : -1;
  }
  // Output-ordered groups of consecutive input axes, keyed by their first kept position.
  std::array<int64_t, Shape::kMaxRank> group_first{};
  std::array<int64_t, Shape::kMaxRank> group_last{};
  std::array<int64_t, Shape::kMaxRank> group_size{};
  std::size_t groups = 0;
  for (std::size_t i = 0; i < rank; ++i) {
    const auto axis = static_cast<std::size_t>(resolved[i]);
    const int64_t position = kept_position[axis];
    if (position < 0) {
      continue;
    }
    if (groups > 0 && group_last[groups - 1] + 1 == position) {
      group_last[groups - 1] = position;
      group_size[groups - 1] *= data.shape[axis];
      continue;
    }
    group_first[groups] = position;
    group_last[groups] = position;
    group_size[groups] = data.shape[axis];
    ++groups;
  }
  // Input strides of each group: the product of the groups after it in input order.
  for (std::size_t g = 0; g < groups; ++g) {
    int64_t stride = 1;
    for (std::size_t other = 0; other < groups; ++other) {
      if (group_first[other] > group_first[g]) {
        stride *= group_size[other];
      }
    }
    plan.dims[g] = group_size[g];
    plan.strides[g] = stride;
  }
  plan.rank = groups;
  return plan;
}

template <std::size_t Width>
void CopyStridedRow(std::uint8_t *dst, const std::uint8_t *src, int64_t count, int64_t stride) {
  const std::size_t step = static_cast<std::size_t>(stride) * Width;
  for (int64_t i = 0; i < count; ++i) {
    std::memcpy(dst + i * Width, src + i * step, Width);
  }
}

void CopyStridedRow(std::uint8_t *dst, const std::uint8_t *src, int64_t count, int64_t stride,
                    std::size_t width) {
  switch (width) {
  case 1:
    return CopyStridedRow<1>(dst, src, count, stride);
  case 2:
    return CopyStridedRow<2>(dst, src, count, stride);
  case 4:
    return CopyStridedRow<4>(dst, src, count, stride);
  case 8:
    return CopyStridedRow<8>(dst, src, count, stride);
  case 16:
    return CopyStridedRow<16>(dst, src, count, stride);
  default:
    break;
  }
  const std::size_t step = static_cast<std::size_t>(stride) * width;
  for (int64_t i = 0; i < count; ++i) {
    std::memcpy(dst + i * width, src + i * step, width);
  }
}

void RejectOverlap(const Tensor &input, const Tensor &output) {
  if (input.size_bytes() == 0 || output.size_bytes() == 0) {
    return;
  }
  const auto source = reinterpret_cast<std::uintptr_t>(input.bytes());
  const auto destination = reinterpret_cast<std::uintptr_t>(output.bytes());
  if (source <= destination ? destination - source < input.size_bytes()
                            : source - destination < output.size_bytes()) {
    Invalid("output must not overlap the input.");
  }
}

void Copy(const Tensor &data, Tensor &output, const TransposePlan &plan) {
  if (output.data_type != data.data_type || output.shape != plan.shape) {
    Invalid("output dtype or shape mismatch.");
  }
  ValidateBuffer(output, plan.bytes);
  RejectOverlap(data, output);
  if (plan.bytes == 0) {
    return;
  }
  const std::uint8_t *src = data.bytes();
  std::uint8_t *dst = output.mutable_bytes();
  const std::size_t rank = plan.rank;
  // Merging leaves a single axis exactly when the permutation keeps element order.
  if (rank <= 1) {
    std::memcpy(dst, src, plan.bytes);
    return;
  }
  const std::size_t width = plan.width;
  const std::size_t outer = rank - 1;
  const int64_t row = plan.dims[outer];
  const int64_t row_stride = plan.strides[outer];
  const std::size_t row_bytes = static_cast<std::size_t>(row) * width;
  int64_t rows = 1;
  for (std::size_t i = 0; i < outer; ++i) {
    rows *= plan.dims[i];
  }
  ml_cpu_compute::ExecuteRanges(rows, static_cast<double>(row), [&](int64_t begin, int64_t end) {
    std::array<int64_t, Shape::kMaxRank> coords{};
    int64_t remaining = begin;
    int64_t offset = 0;
    for (std::size_t i = outer; i-- > 0;) {
      coords[i] = remaining % plan.dims[i];
      remaining /= plan.dims[i];
      offset += coords[i] * plan.strides[i];
    }
    std::uint8_t *out = dst + static_cast<std::size_t>(begin) * row_bytes;
    for (int64_t r = begin; r < end; ++r) {
      const std::uint8_t *in = src + static_cast<std::size_t>(offset) * width;
      if (row_stride == 1) {
        std::memcpy(out, in, row_bytes);
      } else {
        CopyStridedRow(out, in, row, row_stride, width);
      }
      out += row_bytes;
      for (std::size_t i = outer; i-- > 0;) {
        if (++coords[i] < plan.dims[i]) {
          offset += plan.strides[i];
          break;
        }
        offset -= (coords[i] - 1) * plan.strides[i];
        coords[i] = 0;
      }
    }
  });
}

} // namespace

TransposeKernel::TransposeKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                                 const rt_ns::KernelContext &ctx)
    : KernelBase(ctx) {
  set_node(node);
}

Tensor TransposeKernel::operator()(const Tensor &data, const Shape &perm,
                                   rt_ns::RuntimeContext *rt) const {
  const RuntimeExecutionScope execution_scope;
  return Compute(data, perm, rt);
}

Tensor TransposeKernel::Compute(const Tensor &data, const Shape &perm,
                                rt_ns::RuntimeContext *rt) const {
  const TransposePlan plan = PrepareTranspose(data, perm);
  Tensor output =
      rt ? rt->MakeOutputTensor(0, data.data_type, plan.shape, plan.bytes)
         : rt_ns::MakeOutputTensor(data.data_type, plan.shape, plan.bytes, ctx_.allocator);
  Copy(data, output, plan);
  return output;
}

void TransposeKernel::operator()(const Tensor &data, const Shape &perm, Tensor &output) const {
  const RuntimeExecutionScope execution_scope;
  Copy(data, output, PrepareTranspose(data, perm));
}

void TransposeKernel::Run(rt_ns::RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope;
  rt.RecordKernelUsage(kName);
  const auto &node = *node_;
  rt_ns::RequireInputCount(node, 1);
  rt_ns::RequireOutputCount(node, 1);
  const Tensor &data = rt_ns::GetInput(node, 0, rt);
  if (perm_node_ != &node) {
    perm_ = rt_ns::GetAttributeIntsOrDefault(node, "perm", {});
    perm_node_ = &node;
  }
  const Shape perm(perm_);
  rt_ns::SetOutput(node, 0, Compute(data, perm, &rt), rt);
}

void RegisterTransposeKernel() {
  rt_ns::NodeKernelFn factory =
      [](const ONNX_LIGHT_NAMESPACE::NodeProto &node, rt_ns::RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    return std::make_unique<TransposeKernel>(node, kernel_context);
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "Transpose";
  info.since_version = 1;
  info.device = ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kCPU;
  info.kernel_name = TransposeKernel::kName;
  info.types = {DataType::FLOAT,      DataType::DOUBLE,         DataType::FLOAT16,
                DataType::BFLOAT16,   DataType::INT8,           DataType::UINT8,
                DataType::INT16,      DataType::UINT16,         DataType::INT32,
                DataType::UINT32,     DataType::INT64,          DataType::UINT64,
                DataType::BOOL,       DataType::FLOAT8E4M3FN,   DataType::FLOAT8E4M3FNUZ,
                DataType::FLOAT8E5M2, DataType::FLOAT8E5M2FNUZ, DataType::FLOAT8E8M0,
                DataType::COMPLEX64,  DataType::COMPLEX128};
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cpu
