// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/execution.h"
#include "onnx_light_cpu/kernels/com_microsoft/multi_head_attention_kernel.h"
#include "onnx_light_cpu/shapes/com_microsoft/shape_inference.h"

#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace rt = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym = ONNX_LIGHT_NAMESPACE::core::symbolic;
using ONNX_LIGHT_NAMESPACE::NodeProto;

class RecordingAllocator : public rt::SimpleRawBufferAllocator {
public:
  using rt::SimpleRawBufferAllocator::SimpleRawBufferAllocator;

  rt::RawBuffer *Allocate(std::size_t bytes) override {
    requests.push_back(bytes);
    return rt::SimpleRawBufferAllocator::Allocate(bytes);
  }

  std::vector<std::size_t> requests;
};

NodeProto MakeNode(bool fallback) {
  NodeProto node;
  node.set_domain("com.microsoft");
  node.set_op_type("MultiHeadAttention");
  for (const char *name : {"q", "k", "v", "", "", fallback ? "attention_bias" : "", "", ""})
    node.add_input(name);
  node.add_output("out");
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, "num_heads", std::int64_t{1});
  return node;
}

ml_cpu_compute::ExecutionAllocatorView ExecutionAllocator(RecordingAllocator &allocator) {
  return {&allocator,
          [](void *context, std::size_t bytes, std::size_t alignment) {
            auto *raw_allocator = static_cast<RecordingAllocator *>(context);
            const auto capacity = bytes + alignment - 1;
            auto *buffer = raw_allocator->Allocate(capacity);
            if (buffer == nullptr)
              throw std::bad_alloc();
            void *data = buffer->data();
            std::size_t space = buffer->size();
            if (data == nullptr || space < capacity ||
                std::align(alignment, bytes, data, space) == nullptr) {
              raw_allocator->Free(buffer);
              throw std::bad_alloc();
            }
            return ml_cpu_compute::ExecutionAllocation{data, buffer};
          },
          [](void *context, ml_cpu_compute::ExecutionAllocation allocation) noexcept {
            static_cast<RecordingAllocator *>(context)->Free(
                static_cast<rt::RawBuffer *>(allocation.handle));
          }};
}

std::vector<sym::SymShape> Shapes(std::int64_t value_width = 1, std::int64_t kv_length = 257) {
  return {{sym::SymDim(1), sym::SymDim(1), sym::SymDim(1)},
          {sym::SymDim(1), sym::SymDim(kv_length), sym::SymDim(1)},
          {sym::SymDim(1), sym::SymDim(kv_length), sym::SymDim(value_width)}};
}

rt::Tensor MakeFloatingTensor(rt::DataType dtype, const std::string &name, rt::Shape shape,
                              std::vector<float> values) {
  if (dtype == rt::DataType::FLOAT16)
    return rt::MakeFloat16Tensor(name, std::move(shape), values);
  if (dtype == rt::DataType::BFLOAT16)
    return rt::MakeBfloat16Tensor(name, std::move(shape), values);
  return rt::Tensor::FromFloat(name, std::move(shape), values);
}

std::int64_t Estimate(const NodeProto &node, const std::vector<sym::SymShape> &shapes = Shapes()) {
  const auto estimate =
      onnx_light_cpu::ComputePeakMemoryMultiHeadAttention(sym::Device::kCPU, node, shapes);
  return estimate.worst_case.AsInt();
}

TEST(MultiHeadAttentionMemory, SharedAttentionUnknownValueWidthIsNotUnderestimated) {
  const auto node = MakeNode(false);
  auto shapes = Shapes();
  shapes[2][2] = sym::SymDim("Dv");
  EXPECT_TRUE(onnx_light_cpu::ComputePeakMemoryMultiHeadAttention(sym::Device::kCPU, node, shapes)
                  .worst_case.IsExpr());

  shapes.pop_back();
  EXPECT_TRUE(onnx_light_cpu::ComputePeakMemoryMultiHeadAttention(sym::Device::kCPU, node, shapes)
                  .worst_case.IsExpr());
}

TEST(MultiHeadAttentionMemory, SharedAttentionScratchCoversHalfConversions) {
  constexpr std::int64_t kv_length = 257;
  for (const auto dtype : {rt::DataType::FLOAT16, rt::DataType::BFLOAT16}) {
    SCOPED_TRACE(dtype);
    auto node = MakeNode(false);
    RecordingAllocator scratch(8), outputs(8);
    const rt::KernelContext context{rt::OpsetId("com.microsoft", 1)};
    rt::RuntimeContext runtime(
        context, rt::RuntimeContextOptions{.allocator = &scratch, .io_allocator = &outputs});
    runtime.SetActiveAllocator(&outputs);
    runtime.Set("q", MakeFloatingTensor(dtype, "q", {1, 1, 1}, {0}));
    runtime.Set(
        "k", MakeFloatingTensor(dtype, "k", {1, kv_length, 1}, std::vector<float>(kv_length, 0)));
    runtime.Set(
        "v", MakeFloatingTensor(dtype, "v", {1, kv_length, 1}, std::vector<float>(kv_length, 1)));
    onnx_light_cpu::MultiHeadAttentionKernel kernel(node, context);

    const auto estimate = Estimate(node);
    const auto old_score_only_bound = kv_length * static_cast<std::int64_t>(sizeof(float));
    EXPECT_GT(estimate, old_score_only_bound);

    scratch.requests.clear();
    const auto execution_allocator = ExecutionAllocator(scratch);
    const ml_cpu_compute::ExecutionAllocatorScope allocator_scope(&execution_allocator);
    kernel.Run(runtime);

    ASSERT_EQ(scratch.requests.size(), 1U);
    ASSERT_GE(scratch.requests.front(), 63U);
    const auto actual_scratch_bytes = scratch.requests.front() - 63;
    EXPECT_GT(actual_scratch_bytes, static_cast<std::size_t>(old_score_only_bound));
    EXPECT_LE(actual_scratch_bytes, static_cast<std::size_t>(estimate));
  }
}

TEST(MultiHeadAttentionMemory, RuntimeAllocatorCapturesWideSharedFloatScratch) {
  constexpr std::int64_t kv_length = 2;
  constexpr std::int64_t value_width = 1024;
  auto node = MakeNode(false);
  RecordingAllocator scratch(8), outputs(8);
  const rt::KernelContext context{rt::OpsetId("com.microsoft", 1)};
  rt::RuntimeContext runtime(
      context, rt::RuntimeContextOptions{.allocator = &scratch, .io_allocator = &outputs});
  runtime.SetActiveAllocator(&outputs);
  runtime.Set("q", rt::Tensor::FromFloat("q", {1, 1, 1}, {0}));
  runtime.Set("k", rt::Tensor::FromFloat("k", {1, kv_length, 1}, {0, 0}));
  runtime.Set("v", rt::Tensor::FromFloat("v", {1, kv_length, value_width},
                                         std::vector<float>(kv_length * value_width, 1)));
  onnx_light_cpu::MultiHeadAttentionKernel kernel(node, context);

  const auto estimate = Estimate(node, Shapes(value_width, kv_length));
  EXPECT_GT(estimate, static_cast<std::int64_t>(kv_length * sizeof(float)));

  scratch.requests.clear();
  kernel.Run(runtime);

  ASSERT_EQ(scratch.requests.size(), 1U);
  ASSERT_GE(scratch.requests.front(), 63U);
  const auto actual_scratch_bytes = scratch.requests.front() - 63;
  EXPECT_GT(actual_scratch_bytes, static_cast<std::size_t>(kv_length * sizeof(float)));
  EXPECT_LE(actual_scratch_bytes, static_cast<std::size_t>(estimate));
}

TEST(MultiHeadAttentionMemory, ScoreRowFallbackAllocationRemainsBounded) {
  constexpr std::int64_t kv_length = 257;
  auto node = MakeNode(true);
  RecordingAllocator scratch(8), outputs(8);
  const rt::KernelContext context{rt::OpsetId("com.microsoft", 1)};
  rt::RuntimeContext runtime(
      context, rt::RuntimeContextOptions{.allocator = &scratch, .io_allocator = &outputs});
  runtime.SetActiveAllocator(&outputs);
  runtime.Set("q", rt::Tensor::FromFloat("q", {1, 1, 1}, {0}));
  runtime.Set("k", rt::Tensor::FromFloat("k", {1, kv_length, 1}, std::vector<float>(kv_length, 0)));
  runtime.Set("v", rt::Tensor::FromFloat("v", {1, kv_length, 1}, std::vector<float>(kv_length, 1)));
  runtime.Set("attention_bias", rt::Tensor::FromFloat("attention_bias", {1, 1, 1, kv_length},
                                                      std::vector<float>(kv_length, 0)));
  onnx_light_cpu::MultiHeadAttentionKernel kernel(node, context);

  const auto estimate = Estimate(node);
  scratch.requests.clear();
  const auto execution_allocator = ExecutionAllocator(scratch);
  const ml_cpu_compute::ExecutionAllocatorScope allocator_scope(&execution_allocator);
  kernel.Run(runtime);

  ASSERT_EQ(scratch.requests.size(), 1U);
  ASSERT_GE(scratch.requests.front(), 63U);
  EXPECT_LE(scratch.requests.front() - 63, static_cast<std::size_t>(estimate));
}

} // namespace
