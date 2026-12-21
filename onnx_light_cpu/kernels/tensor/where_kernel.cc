// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/tensor/where_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "ml_cpu_compute/execution.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_extensions/kernels/kernels/logical/include_logical_kernels.h"
#include "onnx_lib/common/safe_math.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace onnx_light_cpu {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
using rt_ns::DataType;
using rt_ns::Shape;
using rt_ns::Tensor;
using BuiltinWhere = ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::Where;

namespace {

constexpr std::size_t kInputs = 3;
constexpr int64_t kChunk = 16384;

[[noreturn]] void Invalid(const char *message) {
  throw std::invalid_argument(std::string("onnx_light_cpu::Where: ") + message);
}

void ValidateHostBuffer(const Tensor &tensor) {
  const int64_t count = tensor.shape.product(0, tensor.shape.size(), "Where");
  int64_t bytes = 0;
  if (tensor.is_device_resident() ||
      ONNX_LIGHT_NAMESPACE::checked_mul_overflow(count, static_cast<int64_t>(tensor.element_size()),
                                                 &bytes) ||
      tensor.size_bytes() != ONNX_LIGHT_NAMESPACE::safe_cast_to_size(bytes, Invalid) ||
      (bytes != 0 && tensor.bytes() == nullptr)) {
    Invalid("expected a host buffer matching the tensor shape.");
  }
}

// Output dimensions and per-input element strides (zero on broadcast axes),
// after dropping unit output axes and merging axes with a compatible layout.
struct WherePlan {
  Shape shape;
  int64_t count = 0;
  std::size_t rank = 0;
  std::array<int64_t, Shape::kMaxRank> dims{};
  std::array<std::array<int64_t, Shape::kMaxRank>, kInputs> strides{};
};

WherePlan PrepareWhere(const std::array<const Tensor *, kInputs> &inputs) {
  WherePlan plan;
  std::size_t rank = 0;
  for (const Tensor *input : inputs) {
    rank = std::max(rank, input->shape.size());
  }
  for (std::size_t axis = 0; axis < rank; ++axis) {
    int64_t dim = 1;
    for (const Tensor *input : inputs) {
      const std::size_t offset = rank - input->shape.size();
      const int64_t value = axis < offset ? 1 : input->shape[axis - offset];
      if (value != 1) {
        if (dim != 1 && dim != value) {
          Invalid("inputs are not broadcast compatible.");
        }
        dim = value;
      }
    }
    plan.shape.push_back(dim);
  }
  plan.count = plan.shape.product(0, rank, "Where output");
  if (plan.count == 0) {
    return plan;
  }

  // Row-major strides of each input aligned to the output axes.
  std::array<std::array<int64_t, Shape::kMaxRank>, kInputs> full{};
  for (std::size_t i = 0; i < kInputs; ++i) {
    const Shape &shape = inputs[i]->shape;
    const std::size_t offset = rank - shape.size();
    int64_t stride = 1;
    for (std::size_t axis = rank; axis-- > 0;) {
      const int64_t value = axis < offset ? 1 : shape[axis - offset];
      full[i][axis] = value == 1 ? 0 : stride;
      stride *= value;
    }
  }
  for (std::size_t axis = 0; axis < rank; ++axis) {
    const int64_t dim = plan.shape[axis];
    if (dim == 1) {
      continue;
    }
    bool merge = plan.rank > 0;
    for (std::size_t i = 0; merge && i < kInputs; ++i) {
      // The previous axis continues this one when its stride spans this axis exactly.
      merge = plan.strides[i][plan.rank - 1] == full[i][axis] * dim;
    }
    if (merge) {
      plan.dims[plan.rank - 1] *= dim;
      for (std::size_t i = 0; i < kInputs; ++i) {
        plan.strides[i][plan.rank - 1] = full[i][axis];
      }
      continue;
    }
    plan.dims[plan.rank] = dim;
    for (std::size_t i = 0; i < kInputs; ++i) {
      plan.strides[i][plan.rank] = full[i][axis];
    }
    ++plan.rank;
  }
  if (plan.rank == 0) {
    plan.rank = 1;
    plan.dims[0] = 1;
  }
  return plan;
}

template <std::size_t Width>
void SelectRow(std::uint8_t *out, const std::uint8_t *condition, const std::uint8_t *x,
               const std::uint8_t *y, int64_t count, int64_t sc, int64_t sx, int64_t sy) {
  for (int64_t i = 0; i < count; ++i) {
    std::memcpy(out + i * Width, condition[i * sc] != 0 ? x + i * sx * Width : y + i * sy * Width,
                Width);
  }
}

using SelectRowFn = void (*)(std::uint8_t *, const std::uint8_t *, const std::uint8_t *,
                             const std::uint8_t *, int64_t, int64_t, int64_t, int64_t);

SelectRowFn SelectRowFor(std::size_t width) {
  switch (width) {
  case 1:
    return &SelectRow<1>;
  case 2:
    return &SelectRow<2>;
  case 4:
    return &SelectRow<4>;
  case 8:
    return &SelectRow<8>;
  case 16:
    return &SelectRow<16>;
  default:
    Invalid("unsupported element width.");
  }
}

void Select(const Tensor &condition, const Tensor &x, const Tensor &y, Tensor &output,
            const WherePlan &plan) {
  if (plan.count == 0) {
    return;
  }
  const std::size_t width = x.element_size();
  const SelectRowFn select = SelectRowFor(width);
  const std::size_t outer = plan.rank - 1;
  const int64_t inner = plan.dims[outer];
  const int64_t chunks_per_row = (inner + kChunk - 1) / kChunk;
  const int64_t rows = plan.count / inner;
  const std::uint8_t *c = condition.bytes();
  const std::uint8_t *xb = x.bytes();
  const std::uint8_t *yb = y.bytes();
  std::uint8_t *ob = output.mutable_bytes();
  const std::array<int64_t, kInputs> inner_strides = {
      plan.strides[0][outer], plan.strides[1][outer], plan.strides[2][outer]};
  ml_cpu_compute::ExecuteRanges(
      rows * chunks_per_row, static_cast<double>(std::min(inner, kChunk)),
      [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
          const int64_t row = task / chunks_per_row;
          const int64_t first = (task % chunks_per_row) * kChunk;
          const int64_t count = std::min(kChunk, inner - first);
          std::array<int64_t, kInputs> offsets{};
          int64_t remaining = row;
          for (std::size_t axis = outer; axis-- > 0;) {
            const int64_t coordinate = remaining % plan.dims[axis];
            remaining /= plan.dims[axis];
            for (std::size_t i = 0; i < kInputs; ++i) {
              offsets[i] += coordinate * plan.strides[i][axis];
            }
          }
          for (std::size_t i = 0; i < kInputs; ++i) {
            offsets[i] += first * inner_strides[i];
          }
          select(ob + static_cast<std::size_t>(row * inner + first) * width, c + offsets[0],
                 xb + static_cast<std::size_t>(offsets[1]) * width,
                 yb + static_cast<std::size_t>(offsets[2]) * width, count, inner_strides[0],
                 inner_strides[1], inner_strides[2]);
        }
      });
}

Tensor SelectStrings(const Tensor &condition, const Tensor &x, const Tensor &y) {
  const std::vector<std::string> &xs = x.AsStrings();
  const std::vector<std::string> &ys = y.AsStrings();
  if (static_cast<int64_t>(xs.size()) != x.shape.product(0, x.shape.size(), "Where") ||
      static_cast<int64_t>(ys.size()) != y.shape.product(0, y.shape.size(), "Where")) {
    Invalid("string data does not match the tensor shape.");
  }
  const WherePlan plan = PrepareWhere({&condition, &x, &y});
  std::vector<std::string> values(static_cast<std::size_t>(plan.count));
  const std::uint8_t *c = condition.bytes();
  for (int64_t index = 0; index < plan.count; ++index) {
    std::array<int64_t, kInputs> offsets{};
    int64_t remaining = index;
    for (std::size_t axis = plan.rank; axis-- > 0;) {
      const int64_t coordinate = remaining % plan.dims[axis];
      remaining /= plan.dims[axis];
      for (std::size_t i = 0; i < kInputs; ++i) {
        offsets[i] += coordinate * plan.strides[i][axis];
      }
    }
    values[static_cast<std::size_t>(index)] = c[offsets[0]] != 0
                                                  ? xs[static_cast<std::size_t>(offsets[1])]
                                                  : ys[static_cast<std::size_t>(offsets[2])];
  }
  return Tensor::MakeString("", plan.shape, std::move(values));
}

} // namespace

WhereKernel::WhereKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                         const rt_ns::KernelContext &ctx)
    : KernelBase(ctx) {
  set_node(node);
}

Tensor WhereKernel::operator()(const Tensor &condition, const Tensor &x, const Tensor &y,
                               rt_ns::RuntimeContext *rt) const {
  const RuntimeExecutionScope execution_scope;
  if (condition.data_type != DataType::BOOL) {
    Invalid("condition must be BOOL.");
  }
  if (x.data_type != y.data_type) {
    Invalid("X and Y must share the same dtype.");
  }
  ValidateHostBuffer(condition);
  if (x.data_type == DataType::STRING) {
    return SelectStrings(condition, x, y);
  }
  ValidateHostBuffer(x);
  ValidateHostBuffer(y);
  const WherePlan plan = PrepareWhere({&condition, &x, &y});
  int64_t bytes = 0;
  if (ONNX_LIGHT_NAMESPACE::checked_mul_overflow(plan.count, static_cast<int64_t>(x.element_size()),
                                                 &bytes)) {
    Invalid("output byte size overflows.");
  }
  const std::size_t n_bytes = ONNX_LIGHT_NAMESPACE::safe_cast_to_size(bytes, Invalid);
  Tensor output = rt ? rt->MakeOutputTensor(0, x.data_type, plan.shape, n_bytes)
                     : rt_ns::MakeOutputTensor(x.data_type, plan.shape, n_bytes, ctx_.allocator);
  Select(condition, x, y, output, plan);
  return output;
}

void WhereKernel::Run(rt_ns::RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope;
  const auto &node = *node_;
  rt_ns::RequireInputCount(node, 3);
  rt_ns::RequireOutputCount(node, 1);
  const Tensor &condition = rt_ns::GetInput(node, 0, rt.tensors());
  const Tensor &x = rt_ns::GetInput(node, 1, rt.tensors());
  const Tensor &y = rt_ns::GetInput(node, 2, rt.tensors());
  if (x.is_device_resident()) {
    BuiltinWhere reference(ctx_);
    reference.set_node(node);
    reference.Run(rt);
    return;
  }
  rt.RecordKernelUsage(kName);
  rt_ns::SetOutput(node, 0, (*this)(condition, x, y, &rt), rt);
}

void RegisterWhereKernel() {
  rt_ns::NodeKernelFn factory =
      [](const ONNX_LIGHT_NAMESPACE::NodeProto &node, rt_ns::RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    return std::make_unique<WhereKernel>(node, kernel_context);
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "Where";
  info.since_version = 9;
  info.device = ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kCPU;
  info.kernel_name = WhereKernel::kName;
  info.types = {DataType::FLOAT,      DataType::DOUBLE,         DataType::FLOAT16,
                DataType::BFLOAT16,   DataType::INT8,           DataType::UINT8,
                DataType::INT16,      DataType::UINT16,         DataType::INT32,
                DataType::UINT32,     DataType::INT64,          DataType::UINT64,
                DataType::BOOL,       DataType::FLOAT8E4M3FN,   DataType::FLOAT8E4M3FNUZ,
                DataType::FLOAT8E5M2, DataType::FLOAT8E5M2FNUZ, DataType::FLOAT8E8M0,
                DataType::COMPLEX64,  DataType::COMPLEX128,     DataType::STRING};
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cpu
