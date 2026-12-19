// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/tensor/tile_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "ml_cpu_compute/tensor/tile.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_lib/common/safe_math.h"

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

static_assert(Shape::kMaxRank <= ml_cpu_compute::TileCopyPlan::kMaxRank);

[[noreturn]] void Invalid(const char *message) {
  throw std::invalid_argument(std::string("onnx_light_cpu::Tile: ") + message);
}

int64_t Multiply(int64_t left, int64_t right) {
  int64_t result;
  if (ONNX_LIGHT_NAMESPACE::checked_mul_overflow(left, right, &result)) {
    Invalid("shape or byte arithmetic overflow.");
  }
  return result;
}

std::size_t Size(int64_t value) { return ONNX_LIGHT_NAMESPACE::safe_cast_to_size(value, Invalid); }

int64_t Count(const Shape &shape) {
  bool empty = false;
  for (int64_t dim : shape) {
    if (dim < 0) {
      Invalid("negative tensor dimension.");
    }
    empty |= dim == 0;
  }
  return empty ? 0 : shape.product(0, shape.size(), "Tile");
}

void ValidateBuffer(const Tensor &tensor, std::size_t bytes) {
  if (tensor.size_bytes() != bytes || (bytes != 0 && tensor.bytes() == nullptr)) {
    Invalid("tensor buffer size does not match shape.");
  }
}

Shape ReadRepeats(const Tensor &repeats, std::size_t rank) {
  if (repeats.data_type != DataType::INT64 || repeats.shape.size() != 1) {
    Invalid("repeats must be a 1-D INT64 tensor.");
  }
  if (repeats.shape[0] != static_cast<int64_t>(rank)) {
    Invalid("repeats length must equal the input rank.");
  }
  ValidateBuffer(repeats, rank * sizeof(int64_t));
  Shape values;
  for (std::size_t i = 0; i < rank; ++i) {
    int64_t value;
    std::memcpy(&value, repeats.bytes() + i * sizeof(value), sizeof(value));
    if (value < 0) {
      Invalid("repeats must be non-negative.");
    }
    values.push_back(value);
  }
  return values;
}

struct TilePlan {
  Shape shape;
  ml_cpu_compute::TileCopyPlan copy;
  std::size_t bytes = 0;
};

TilePlan PrepareTile(const Tensor &input, const Tensor &repeats) {
  const std::size_t rank = input.shape.size();
  const auto width = static_cast<int64_t>(input.element_size());
  ValidateBuffer(input, Size(Multiply(Count(input.shape), width)));
  const Shape counts = ReadRepeats(repeats, rank);
  TilePlan plan;
  plan.shape = input.shape;
  for (std::size_t i = 0; i < rank; ++i) {
    plan.shape[i] = Multiply(input.shape[i], counts[i]);
  }
  const int64_t output_count = Count(plan.shape);
  plan.bytes = Size(Multiply(output_count, width));
  if (output_count == 0) {
    return plan;
  }
  // Trailing dimensions that are not repeated form one contiguous block in both tensors.
  std::size_t outer = rank;
  int64_t block_bytes = width;
  while (outer > 0 && counts[outer - 1] == 1) {
    block_bytes = Multiply(block_bytes, input.shape[outer - 1]);
    --outer;
  }
  auto &copy = plan.copy;
  copy.repeats = 1;
  if (outer > 0) {
    --outer;
    block_bytes = Multiply(block_bytes, input.shape[outer]);
    copy.repeats = counts[outer];
  }
  copy.unit_bytes = Size(block_bytes);
  copy.rank = outer;
  copy.blocks = 1;
  int64_t stride = block_bytes;
  for (std::size_t i = outer; i-- > 0;) {
    copy.output_dimensions[i] = plan.shape[i];
    copy.input_dimensions[i] = input.shape[i];
    copy.input_strides[i] = stride;
    stride = Multiply(stride, input.shape[i]);
    copy.blocks = Multiply(copy.blocks, plan.shape[i]);
  }
  return plan;
}

void RejectOverlap(const Tensor &input, const Tensor &output) {
  if (input.size_bytes() == 0 || output.size_bytes() == 0) {
    return;
  }
  const auto source = reinterpret_cast<std::uintptr_t>(input.bytes());
  const auto destination = reinterpret_cast<std::uintptr_t>(output.bytes());
  if (source <= destination ? destination - source < input.size_bytes()
                            : source - destination < output.size_bytes()) {
    Invalid("output must not overlap any input.");
  }
}

void Copy(const Tensor &input, Tensor &output, const TilePlan &plan) {
  if (output.data_type != input.data_type || output.shape != plan.shape) {
    Invalid("output dtype or shape mismatch.");
  }
  ValidateBuffer(output, plan.bytes);
  RejectOverlap(input, output);
  ml_cpu_compute::TileCopy(input.bytes(), output.mutable_bytes(), plan.copy);
}

} // namespace

TileKernel::TileKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node, const rt_ns::KernelContext &ctx)
    : KernelBase(ctx) {
  set_node(node);
}

Tensor TileKernel::operator()(const Tensor &input, const Tensor &repeats,
                              rt_ns::RuntimeContext *rt) const {
  const RuntimeExecutionScope execution_scope;
  const TilePlan plan = PrepareTile(input, repeats);
  Tensor output =
      rt ? rt->MakeOutputTensor(0, input.data_type, plan.shape, plan.bytes)
         : rt_ns::MakeOutputTensor(input.data_type, plan.shape, plan.bytes, ctx_.allocator);
  Copy(input, output, plan);
  return output;
}

void TileKernel::operator()(const Tensor &input, const Tensor &repeats, Tensor &output) const {
  const RuntimeExecutionScope execution_scope;
  const TilePlan plan = PrepareTile(input, repeats);
  RejectOverlap(repeats, output);
  Copy(input, output, plan);
}

void TileKernel::Run(rt_ns::RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope;
  rt.RecordKernelUsage(kName);
  const auto &node = *node_;
  rt_ns::RequireInputCount(node, 2);
  rt_ns::RequireOutputCount(node, 1);
  const Tensor &input = rt_ns::GetInput(node, 0, rt.tensors());
  const Tensor &repeats = rt_ns::GetInput(node, 1, rt.tensors());
  rt_ns::SetOutput(node, 0, (*this)(input, repeats, &rt), rt);
}

void RegisterTileKernel() {
  rt_ns::NodeKernelFn factory =
      [](const ONNX_LIGHT_NAMESPACE::NodeProto &node, rt_ns::RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    return std::make_unique<TileKernel>(node, kernel_context);
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "Tile";
  info.since_version = 6;
  info.device = ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kCPU;
  info.kernel_name = TileKernel::kName;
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
