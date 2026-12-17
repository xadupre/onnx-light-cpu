// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/attention/attention_plan.h"
#include "ml_cpu_compute/checked_arithmetic.h"

#ifdef ML_CPU_COMPUTE_HAVE_AVX512
#include "ml_cpu_compute/attention/avx512/attention_avx512.h"
#include "ml_cpu_compute/math/gemm/avx512/gemm_avx512.h"
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
#include "ml_cpu_compute/attention/avx2/attention_avx2_fma.h"
#include "ml_cpu_compute/math/gemm/avx2/gemm_avx2_fma.h"
#endif
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/gemm/gemm_common.h"
#include "ml_cpu_compute/math/gemm/gemm_plan.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ml_cpu_compute {

namespace {

constexpr std::size_t kMaximumAttentionParticipants = 24;
constexpr std::size_t kMaximumSharedKvElements = 256 * 1024;

[[noreturn]] void Fail(const char *message) { throw std::invalid_argument(message); }

struct WorkerRanges {
  std::size_t count;
};

WorkerRanges MakeWorkerRanges(std::int64_t total, const ExecutionSchedule &schedule) {
  if (total <= 0) {
    return {0};
  }
  const std::int64_t requested_blocks = ExecutionBlockCount(total, schedule);
  const std::int64_t block_size = total / requested_blocks + (total % requested_blocks != 0);
  const std::int64_t block_count = total / block_size + (total % block_size != 0);
  return {static_cast<std::size_t>(block_count)};
}

class AttentionScratchLayout {
public:
  template <typename T> std::size_t Add(std::size_t count) {
    const std::size_t alignment = alignof(T);
    const std::size_t remainder = bytes_ % alignment;
    if (remainder != 0) {
      bytes_ = CheckedAdd(bytes_, alignment - remainder, "Attention", "scratch layout");
    }
    const std::size_t offset = bytes_;
    bytes_ = CheckedAdd(bytes_, CheckedByteSize(count, sizeof(T), "Attention", "worker scratch"),
                        "Attention", "worker scratch");
    return offset;
  }

  std::size_t AddBytes(std::size_t count, std::size_t alignment) {
    const std::size_t remainder = bytes_ % alignment;
    if (remainder != 0) {
      bytes_ = CheckedAdd(bytes_, alignment - remainder, "Attention", "scratch layout");
    }
    const std::size_t offset = bytes_;
    bytes_ = CheckedAdd(bytes_, count, "Attention", "worker scratch");
    return offset;
  }

  std::size_t Size(std::size_t alignment = alignof(std::max_align_t)) const {
    const std::size_t remainder = bytes_ % alignment;
    return remainder == 0
               ? bytes_
               : CheckedAdd(bytes_, alignment - remainder, "Attention", "scratch layout");
  }

private:
  std::size_t bytes_ = 0;
};

template <typename T>
T *WorkerScratch(void *data, std::size_t worker, std::size_t worker_bytes, std::size_t offset) {
  auto *base = static_cast<std::byte *>(data) + worker * worker_bytes;
  return reinterpret_cast<T *>(base + offset);
}

std::size_t ToSize(std::int64_t dimension, const char *what) {
  return CheckedDimension(dimension, "AttentionPlan", what);
}

std::ptrdiff_t Stride(std::initializer_list<std::size_t> factors, const char *what) {
  return CheckedStride(CheckedProduct(factors, "AttentionPlan", what), "AttentionPlan", what);
}

std::int64_t SaturatingAdd(std::int64_t left, std::int64_t right) noexcept {
  if (right > 0 && left > std::numeric_limits<std::int64_t>::max() - right) {
    return std::numeric_limits<std::int64_t>::max();
  }
  if (right < 0 && left < std::numeric_limits<std::int64_t>::min() - right) {
    return std::numeric_limits<std::int64_t>::min();
  }
  return left + right;
}

std::int64_t WindowCenter(std::size_t query, std::int64_t causal_offset) noexcept {
  return SaturatingAdd(static_cast<std::int64_t>(query), causal_offset);
}

} // namespace

void AttentionDescriptor::Validate() const {
  if (opset != 23 && opset != 24 && opset != 25) {
    Fail("AttentionDescriptor: only opset 23, 24, and 25 are recognized.");
  }
  if (opset < 24 && has_nonpad_kv_seqlen) {
    Fail("AttentionDescriptor: nonpad_kv_seqlen requires opset >= 24.");
  }
  if (opset < 25 && (left_window_size >= 0 || right_window_size >= 0)) {
    Fail("AttentionDescriptor: left_window_size / right_window_size require opset >= 25.");
  }
  if (qk_matmul_output_mode < 0 || qk_matmul_output_mode > 3) {
    Fail("AttentionDescriptor: qk_matmul_output_mode must be in [0, 3].");
  }
  if (has_past_key != has_past_value) {
    Fail("AttentionDescriptor: past_key and past_value must be used together.");
  }
  if (has_present_key != has_present_value) {
    Fail("AttentionDescriptor: present_key and present_value must be used together.");
  }
  if (has_nonpad_kv_seqlen && (has_past_key || has_present_key)) {
    Fail("AttentionDescriptor: nonpad_kv_seqlen cannot be combined with a tensor "
         "past/present cache.");
  }
}

void AttentionDescriptor::ValidateSupportedByMaterializedPath() const {
  Validate();
  if (softmax_precision.has_value()) {
    // FLOAT == 1 and DOUBLE == 11 in onnx::TensorProto::DataType;
    // UNDEFINED == 0 means "use input precision" (the default).
    constexpr std::int64_t kUndefined = 0;
    constexpr std::int64_t kFloat = 1;
    constexpr std::int64_t kDouble = 11;
    if (*softmax_precision != kFloat && *softmax_precision != kDouble &&
        *softmax_precision != kUndefined) {
      Fail("AttentionDescriptor: only the default, FP32, or FP64 softmax_precision is supported "
           "by the CPU materialized path.");
    }
  }
}

AttentionPlan::AttentionPlan(const AttentionDescriptor &descriptor, AttentionLayout layout,
                             std::span<const std::int64_t> q_shape,
                             std::span<const std::int64_t> k_shape,
                             std::span<const std::int64_t> v_shape,
                             std::span<const std::int64_t> mask_shape, AttentionMaskKind mask_kind,
                             std::span<const std::int64_t> past_k_shape,
                             std::span<const std::int64_t> past_v_shape)
    : layout(layout), mask_kind(mask_kind) {
  descriptor.Validate();
  if (past_k_shape.empty() != past_v_shape.empty()) {
    Fail("AttentionPlan: past_key and past_value must be used together.");
  }

  if (layout == AttentionLayout::kRank4) {
    if (q_shape.size() != 4 || k_shape.size() != 4 || v_shape.size() != 4) {
      Fail("AttentionPlan: rank-4 Q/K/V must each have 4 dimensions.");
    }
    batch = ToSize(q_shape[0], "AttentionPlan: batch_size must be non-negative.");
    q_num_heads = ToSize(q_shape[1], "AttentionPlan: q_num_heads must be non-negative.");
    q_length = ToSize(q_shape[2], "AttentionPlan: q_sequence_length must be non-negative.");
    head_dim = ToSize(q_shape[3], "AttentionPlan: head_size must be non-negative.");
    kv_num_heads = ToSize(k_shape[1], "AttentionPlan: kv_num_heads must be non-negative.");
    kv_length = ToSize(k_shape[2], "AttentionPlan: kv_sequence_length must be non-negative.");
    const std::size_t k_head_dim =
        ToSize(k_shape[3], "AttentionPlan: head_size must be non-negative.");
    v_head_dim = ToSize(v_shape[3], "AttentionPlan: v_head_size must be non-negative.");
    if (ToSize(k_shape[0], "AttentionPlan: batch_size must be non-negative.") != batch ||
        ToSize(v_shape[0], "AttentionPlan: batch_size must be non-negative.") != batch) {
      Fail("AttentionPlan: Q, K and V must share the same batch_size.");
    }
    if (ToSize(v_shape[1], "AttentionPlan: kv_num_heads must be non-negative.") != kv_num_heads) {
      Fail("AttentionPlan: K and V must share the same kv_num_heads.");
    }
    if (ToSize(v_shape[2], "AttentionPlan: kv_sequence_length must be non-negative.") !=
        kv_length) {
      Fail("AttentionPlan: K and V must share the same kv_sequence_length.");
    }
    if (k_head_dim != head_dim) {
      Fail("AttentionPlan: Q and K must share the same head_size.");
    }
    q_strides = {Stride({q_num_heads, q_length, head_dim}, "Q batch stride"),
                 Stride({q_length, head_dim}, "Q head stride"), Stride({head_dim}, "Q stride")};
    k_strides = {Stride({kv_num_heads, kv_length, head_dim}, "K batch stride"),
                 Stride({kv_length, head_dim}, "K head stride"), Stride({head_dim}, "K stride")};
    v_strides = {Stride({kv_num_heads, kv_length, v_head_dim}, "V batch stride"),
                 Stride({kv_length, v_head_dim}, "V head stride"),
                 Stride({v_head_dim}, "V stride")};
    y_strides = {Stride({q_num_heads, q_length, v_head_dim}, "Y batch stride"),
                 Stride({q_length, v_head_dim}, "Y head stride"), Stride({v_head_dim}, "Y stride")};
  } else {
    if (q_shape.size() != 3 || k_shape.size() != 3 || v_shape.size() != 3) {
      Fail("AttentionPlan: rank-3 Q/K/V must each have 3 dimensions.");
    }
    if (!descriptor.q_num_heads.has_value() || !descriptor.kv_num_heads.has_value()) {
      Fail("AttentionPlan: q_num_heads and kv_num_heads are required for rank-3 Q/K/V.");
    }
    q_num_heads =
        ToSize(*descriptor.q_num_heads, "AttentionPlan: q_num_heads must be non-negative.");
    kv_num_heads =
        ToSize(*descriptor.kv_num_heads, "AttentionPlan: kv_num_heads must be non-negative.");
    if (q_num_heads == 0 || kv_num_heads == 0) {
      Fail("AttentionPlan: q_num_heads and kv_num_heads must be positive.");
    }
    batch = ToSize(q_shape[0], "AttentionPlan: batch_size must be non-negative.");
    q_length = ToSize(q_shape[1], "AttentionPlan: q_sequence_length must be non-negative.");
    kv_length = ToSize(k_shape[1], "AttentionPlan: kv_sequence_length must be non-negative.");
    const std::size_t q_hidden =
        ToSize(q_shape[2], "AttentionPlan: q_hidden_size must be non-negative.");
    const std::size_t k_hidden =
        ToSize(k_shape[2], "AttentionPlan: k_hidden_size must be non-negative.");
    const std::size_t v_hidden =
        ToSize(v_shape[2], "AttentionPlan: v_hidden_size must be non-negative.");
    if (ToSize(k_shape[0], "AttentionPlan: batch_size must be non-negative.") != batch ||
        ToSize(v_shape[0], "AttentionPlan: batch_size must be non-negative.") != batch) {
      Fail("AttentionPlan: Q, K and V must share the same batch_size.");
    }
    if (ToSize(v_shape[1], "AttentionPlan: kv_sequence_length must be non-negative.") !=
        kv_length) {
      Fail("AttentionPlan: K and V must share the same kv_sequence_length.");
    }
    if (q_hidden % q_num_heads != 0) {
      Fail("AttentionPlan: q_hidden_size must be a multiple of q_num_heads.");
    }
    if (k_hidden % kv_num_heads != 0) {
      Fail("AttentionPlan: k_hidden_size must be a multiple of kv_num_heads.");
    }
    if (v_hidden % kv_num_heads != 0) {
      Fail("AttentionPlan: v_hidden_size must be a multiple of kv_num_heads.");
    }
    head_dim = q_hidden / q_num_heads;
    if (k_hidden / kv_num_heads != head_dim) {
      Fail("AttentionPlan: Q and K must share the same head_size.");
    }
    v_head_dim = v_hidden / kv_num_heads;
    q_strides = {Stride({q_length, q_hidden}, "Q batch stride"),
                 Stride({head_dim}, "Q head stride"), Stride({q_hidden}, "Q sequence stride")};
    k_strides = {Stride({kv_length, k_hidden}, "K batch stride"),
                 Stride({head_dim}, "K head stride"), Stride({k_hidden}, "K sequence stride")};
    v_strides = {Stride({kv_length, v_hidden}, "V batch stride"),
                 Stride({v_head_dim}, "V head stride"), Stride({v_hidden}, "V sequence stride")};
    const std::size_t y_hidden =
        CheckedMultiply(q_num_heads, v_head_dim, "AttentionPlan", "Y hidden size");
    y_strides = {Stride({q_length, y_hidden}, "Y batch stride"),
                 Stride({v_head_dim}, "Y head stride"), Stride({y_hidden}, "Y sequence stride")};
  }

  if (kv_num_heads == 0 || q_num_heads % kv_num_heads != 0) {
    Fail("AttentionPlan: q_num_heads must be a positive multiple of kv_num_heads (MHA/GQA/MQA).");
  }
  group_size = q_num_heads / kv_num_heads;

  if (!past_k_shape.empty()) {
    if (past_k_shape.size() != 4 || past_v_shape.size() != 4) {
      Fail("AttentionPlan: past_key/past_value must each have 4 dimensions.");
    }
    if (ToSize(past_k_shape[0], "AttentionPlan: batch_size must be non-negative.") != batch ||
        ToSize(past_v_shape[0], "AttentionPlan: batch_size must be non-negative.") != batch) {
      Fail("AttentionPlan: past_key/past_value must share Q/K/V's batch_size.");
    }
    if (ToSize(past_k_shape[1], "AttentionPlan: kv_num_heads must be non-negative.") !=
            kv_num_heads ||
        ToSize(past_v_shape[1], "AttentionPlan: kv_num_heads must be non-negative.") !=
            kv_num_heads) {
      Fail("AttentionPlan: past_key/past_value must share K/V's kv_num_heads.");
    }
    past_length =
        ToSize(past_k_shape[2], "AttentionPlan: past_sequence_length must be non-negative.");
    if (ToSize(past_v_shape[2], "AttentionPlan: past_sequence_length must be non-negative.") !=
        past_length) {
      Fail("AttentionPlan: past_key and past_value must share the same past_sequence_length.");
    }
    if (ToSize(past_k_shape[3], "AttentionPlan: head_size must be non-negative.") != head_dim) {
      Fail("AttentionPlan: past_key must share Q/K's head_size.");
    }
    if (ToSize(past_v_shape[3], "AttentionPlan: v_head_size must be non-negative.") != v_head_dim) {
      Fail("AttentionPlan: past_value must share V's v_head_size.");
    }
    past_k_strides = {Stride({kv_num_heads, past_length, head_dim}, "past K batch stride"),
                      Stride({past_length, head_dim}, "past K head stride"),
                      Stride({head_dim}, "past K stride")};
    past_v_strides = {Stride({kv_num_heads, past_length, v_head_dim}, "past V batch stride"),
                      Stride({past_length, v_head_dim}, "past V head stride"),
                      Stride({v_head_dim}, "past V stride")};
  }
  total_kv_length = static_cast<std::size_t>(CheckedIndexAdd(static_cast<std::int64_t>(past_length),
                                                             static_cast<std::int64_t>(kv_length),
                                                             "AttentionPlan", "total KV length"));
  CheckedStride(
      CheckedProduct({batch, q_num_heads, q_length, head_dim}, "AttentionPlan", "Q element count"),
      "AttentionPlan", "Q element count");
  CheckedStride(CheckedProduct({batch, kv_num_heads, kv_length, head_dim}, "AttentionPlan",
                               "K element count"),
                "AttentionPlan", "K element count");
  CheckedStride(CheckedProduct({batch, kv_num_heads, kv_length, v_head_dim}, "AttentionPlan",
                               "V element count"),
                "AttentionPlan", "V element count");
  CheckedStride(CheckedProduct({batch, q_num_heads, q_length, v_head_dim}, "AttentionPlan",
                               "Y element count"),
                "AttentionPlan", "Y element count");
  CheckedStride(CheckedProduct({batch, q_num_heads, q_length, total_kv_length}, "AttentionPlan",
                               "attention score element count"),
                "AttentionPlan", "attention score element count");
  CheckedStride(CheckedProduct({batch, kv_num_heads, past_length, head_dim}, "AttentionPlan",
                               "past K element count"),
                "AttentionPlan", "past K element count");
  CheckedStride(CheckedProduct({batch, kv_num_heads, past_length, v_head_dim}, "AttentionPlan",
                               "past V element count"),
                "AttentionPlan", "past V element count");

  scale = descriptor.scale.has_value()
              ? *descriptor.scale
              : (head_dim > 0 ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)))
                              : 1.0f);
  // Bottom-right, offset-aware causal masking: query in-block index `i`
  // attends key `j` iff `j <= i + causal_offset`. `causal_offset` is the
  // number of valid keys preceding this query block: `past_length` when a
  // tensor `past_key` cache is present, `0` otherwise (a per-batch offset
  // derived from `nonpad_kv_seqlen` at compute time overrides this scalar).
  causal = descriptor.is_causal;
  causal_offset = static_cast<std::int64_t>(past_length);
  softcap = descriptor.softcap;
  softmax_fp64 = descriptor.softmax_precision == 11;
  qk_matmul_output_mode = descriptor.qk_matmul_output_mode;
  has_qk_matmul_output = descriptor.has_qk_matmul_output;
  has_present_output = descriptor.has_present_key || descriptor.has_present_value;
  left_window_size = descriptor.left_window_size;
  right_window_size = descriptor.right_window_size;

  if (mask_kind != AttentionMaskKind::kNone) {
    // Right-justify mask_shape to (batch, q_num_heads, q_length,
    // total_kv_length) following ONNX broadcasting: missing leading
    // dimensions and dimensions of size 1 broadcast (stride 0).
    if (mask_shape.empty() || mask_shape.size() > 4) {
      Fail("AttentionPlan: attn_mask must have between 1 and 4 dimensions.");
    }
    const std::array<std::size_t, 4> target = {batch, q_num_heads, q_length, total_kv_length};
    std::array<std::size_t, 4> aligned = {1, 1, 1, 1};
    const std::size_t offset = 4 - mask_shape.size();
    for (std::size_t i = 0; i < mask_shape.size(); ++i) {
      aligned[offset + i] =
          ToSize(mask_shape[i], "AttentionPlan: attn_mask dimensions must be non-negative.");
    }
    for (std::size_t i = 0; i < 4; ++i) {
      if (aligned[i] != 1 && aligned[i] != target[i]) {
        Fail("AttentionPlan: attn_mask is not broadcastable to (batch_size, q_num_heads, "
             "q_sequence_length, total_sequence_length).");
      }
    }
    std::array<std::ptrdiff_t, 4> contiguous_stride = {0, 0, 0, 0};
    std::size_t running = 1;
    for (std::size_t i = 4; i-- > 0;) {
      contiguous_stride[i] = CheckedStride(running, "AttentionPlan", "mask stride");
      running = CheckedMultiply(running, aligned[i], "AttentionPlan", "mask element count");
    }
    mask_strides.batch = aligned[0] == 1 ? 0 : contiguous_stride[0];
    mask_strides.head = aligned[1] == 1 ? 0 : contiguous_stride[1];
    mask_strides.q = aligned[2] == 1 ? 0 : contiguous_stride[2];
    mask_strides.kv = aligned[3] == 1 ? 0 : contiguous_stride[3];
  }
}

std::vector<std::int64_t> AttentionPlan::output_shape() const {
  if (layout == AttentionLayout::kRank4) {
    return {static_cast<std::int64_t>(batch), static_cast<std::int64_t>(q_num_heads),
            static_cast<std::int64_t>(q_length), static_cast<std::int64_t>(v_head_dim)};
  }
  return {static_cast<std::int64_t>(batch), static_cast<std::int64_t>(q_length),
          static_cast<std::int64_t>(q_num_heads * v_head_dim)};
}

std::vector<std::int64_t> AttentionPlan::present_key_shape() const {
  return {static_cast<std::int64_t>(batch), static_cast<std::int64_t>(kv_num_heads),
          static_cast<std::int64_t>(total_kv_length), static_cast<std::int64_t>(head_dim)};
}

std::vector<std::int64_t> AttentionPlan::present_value_shape() const {
  return {static_cast<std::int64_t>(batch), static_cast<std::int64_t>(kv_num_heads),
          static_cast<std::int64_t>(total_kv_length), static_cast<std::int64_t>(v_head_dim)};
}

std::vector<std::int64_t> AttentionPlan::qk_matmul_output_shape() const {
  return {static_cast<std::int64_t>(batch), static_cast<std::int64_t>(q_num_heads),
          static_cast<std::int64_t>(q_length), static_cast<std::int64_t>(total_kv_length)};
}

namespace {

constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();

bool IsMaskFilterValue(float value) noexcept { return value == kNegativeInfinity; }

} // namespace

void ComputeAttentionFloat32Materialized(const AttentionPlan &plan, const float *q, const float *k,
                                         const float *v, const void *mask, float *y,
                                         const float *past_k, const float *past_v,
                                         const std::int64_t *nonpad_kv_seqlen,
                                         float *qk_matmul_output,
                                         AttentionExecutionInfo *execution_info) {
  if (execution_info != nullptr) {
    *execution_info = {};
    execution_info->path = AttentionExecutionPath::kMaterialized;
  }
  const auto *mask_bool = static_cast<const std::uint8_t *>(mask);
  const auto *mask_float = static_cast<const float *>(mask);
  const std::size_t total_kv_length = plan.total_kv_length;
  const bool has_softcap = plan.softcap != 0.0f;

  std::vector<float> scores(total_kv_length);
  std::vector<float> qk_row(plan.has_qk_matmul_output ? total_kv_length : 0);
  std::vector<double> softmax_fp64(plan.softmax_fp64 ? total_kv_length : 0);
  for (std::size_t b = 0; b < plan.batch; ++b) {
    // Bottom-right, offset-aware causal frontier: `nonpad_kv_seqlen`, when
    // supplied, overrides the plan's scalar `causal_offset` with a per-batch
    // value (`nonpad_kv_seqlen[b] - q_length`) and additionally masks KV
    // positions beyond `nonpad_kv_seqlen[b]` regardless of `is_causal`.
    const std::int64_t causal_offset =
        nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] - static_cast<std::int64_t>(plan.q_length)
                                    : plan.causal_offset;
    const std::int64_t nonpad_length = nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] : -1;

    for (std::size_t h = 0; h < plan.q_num_heads; ++h) {
      const std::size_t kv_h = h / plan.group_size;
      const float *q_head = q + b * plan.q_strides.batch + h * plan.q_strides.head;
      const float *k_head = k + b * plan.k_strides.batch + kv_h * plan.k_strides.head;
      const float *v_head = v + b * plan.v_strides.batch + kv_h * plan.v_strides.head;
      const float *past_k_head = past_k != nullptr ? past_k + b * plan.past_k_strides.batch +
                                                         kv_h * plan.past_k_strides.head
                                                   : nullptr;
      const float *past_v_head = past_v != nullptr ? past_v + b * plan.past_v_strides.batch +
                                                         kv_h * plan.past_v_strides.head
                                                   : nullptr;
      float *y_head = y + b * plan.y_strides.batch + h * plan.y_strides.head;
      float *qk_head =
          plan.has_qk_matmul_output
              ? qk_matmul_output + (b * plan.q_num_heads + h) * plan.q_length * total_kv_length
              : nullptr;
      const std::ptrdiff_t mask_base =
          b * plan.mask_strides.batch + static_cast<std::ptrdiff_t>(h) * plan.mask_strides.head;

      for (std::size_t i = 0; i < plan.q_length; ++i) {
        const float *q_row = q_head + i * plan.q_strides.sequence;
        const std::ptrdiff_t mask_row =
            mask_base + static_cast<std::ptrdiff_t>(i) * plan.mask_strides.q;
        const float sink = plan.head_sink != nullptr ? plan.head_sink[h] : kNegativeInfinity;
        float row_max = sink;
        // Tracks whether every KV position of this row is disallowed by the
        // combined causal/padding/attn_mask bias (independent of the raw QK
        // score), matching the spec's fully-masked-row guard.
        bool row_has_unmasked_key = false;
        for (std::size_t j = 0; j < total_kv_length; ++j) {
          const std::int64_t window_center = WindowCenter(i, causal_offset);
          bool allowed = true;
          if (plan.causal) {
            allowed = static_cast<std::int64_t>(j) <= window_center;
          }
          if (nonpad_length >= 0) {
            allowed = allowed && static_cast<std::int64_t>(j) < nonpad_length;
          }
          if (allowed) {
            if (plan.left_window_size >= 0 &&
                static_cast<std::int64_t>(j) <
                    SaturatingAdd(window_center, -plan.left_window_size)) {
              allowed = false;
            }
            if (plan.right_window_size >= 0 &&
                static_cast<std::int64_t>(j) >
                    SaturatingAdd(window_center, plan.right_window_size)) {
              allowed = false;
            }
          }
          float additive_bias = 0.0f;
          if (plan.mask_kind == AttentionMaskKind::kBoolean) {
            const std::ptrdiff_t index =
                mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
            allowed = allowed && mask_bool[index] != 0;
          } else if (plan.mask_kind == AttentionMaskKind::kAdditive) {
            const std::ptrdiff_t index =
                mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
            additive_bias = mask_float[index];
          }
          if (plan.finite_causal_mask && static_cast<std::int64_t>(j) > window_center) {
            additive_bias += std::numeric_limits<float>::lowest();
          }
          const float bias = (allowed ? 0.0f : kNegativeInfinity) + additive_bias;
          row_has_unmasked_key |= !IsMaskFilterValue(bias);

          const float *k_row;
          if (j < plan.past_length) {
            k_row = past_k_head + j * plan.past_k_strides.sequence;
          } else {
            k_row = k_head + (j - plan.past_length) * plan.k_strides.sequence;
          }
          float dot = 0.0f;
          for (std::size_t d = 0; d < plan.head_dim; ++d) {
            dot += q_row[d] * k_row[d];
          }
          const float raw = plan.scale * dot;
          const float capped = has_softcap ? plan.softcap * std::tanh(raw / plan.softcap) : raw;
          const float with_bias = capped + bias;
          scores[j] = with_bias;
          row_max = std::max(row_max, with_bias);
          if (plan.has_qk_matmul_output) {
            switch (plan.qk_matmul_output_mode) {
            case 0:
              qk_row[j] = raw;
              break;
            case 1:
              qk_row[j] = capped;
              break;
            default:
              qk_row[j] = with_bias;
              break;
            }
          }
        }

        float *y_row = y_head + i * plan.y_strides.sequence;
        float *qk_out_row = plan.has_qk_matmul_output ? qk_head + i * total_kv_length : nullptr;
        const bool row_all_masked = !row_has_unmasked_key;
        if (row_all_masked) {
          // Fully-masked query row: zero output, not NaN, for both Y and the
          // mode-3 qk_matmul_output. Decided on the additive bias (not the
          // possibly -inf-but-finite-looking QK score) so it matches every
          // combination of causal/padding/attn_mask.
          std::fill(y_row, y_row + plan.v_head_dim, 0.0f);
          if (plan.has_qk_matmul_output) {
            if (plan.qk_matmul_output_mode == 3) {
              std::fill(qk_out_row, qk_out_row + total_kv_length, 0.0f);
            } else {
              std::copy(qk_row.begin(), qk_row.end(), qk_out_row);
            }
          }
          continue;
        }
        double sum_fp64 = 0.0;
        float sum_fp32 = 0.0f;
        if (sink != kNegativeInfinity) {
          const double shifted = static_cast<double>(sink) - static_cast<double>(row_max);
          if (plan.softmax_fp64) {
            sum_fp64 = std::exp(shifted);
          } else {
            sum_fp32 = std::exp(static_cast<float>(shifted));
          }
        }
        for (std::size_t j = 0; j < total_kv_length; ++j) {
          const double shifted = static_cast<double>(scores[j]) - static_cast<double>(row_max);
          const double probability =
              scores[j] == kNegativeInfinity
                  ? 0.0
                  : (plan.softmax_fp64
                         ? std::exp(shifted)
                         : static_cast<double>(std::exp(static_cast<float>(shifted))));
          if (plan.softmax_fp64) {
            softmax_fp64[j] = probability;
            sum_fp64 += probability;
          } else {
            scores[j] = static_cast<float>(probability);
            sum_fp32 += scores[j];
          }
        }
        const double inv_sum =
            plan.softmax_fp64 ? 1.0 / sum_fp64 : static_cast<double>(1.0f / sum_fp32);
        std::fill(y_row, y_row + plan.v_head_dim, 0.0f);
        for (std::size_t j = 0; j < total_kv_length; ++j) {
          const double probability =
              plan.softmax_fp64 ? softmax_fp64[j] : static_cast<double>(scores[j]);
          const float p = static_cast<float>(probability * inv_sum);
          if (plan.has_qk_matmul_output) {
            qk_out_row[j] = plan.qk_matmul_output_mode == 3 ? p : qk_row[j];
          }
          if (p == 0.0f) {
            continue;
          }
          const float *v_row;
          if (j < plan.past_length) {
            v_row = past_v_head + j * plan.past_v_strides.sequence;
          } else {
            v_row = v_head + (j - plan.past_length) * plan.v_strides.sequence;
          }
          for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
            y_row[d] += p * v_row[d];
          }
        }
      }
    }
  }
}

detail::AttentionExpRoutine detail::SelectAttentionExpRoutine(SimdLevel simd, bool has_fma) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (simd == SimdLevel::kAVX512) {
    return ExpFloat32_AVX512;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (simd >= SimdLevel::kAVX2 && has_fma) {
    return ExpFloat32_AVX2_FMA;
  }
#endif
  return [](const float *input, float *output, std::size_t count) {
    for (std::size_t index = 0; index < count; ++index) {
      output[index] = std::exp(input[index]);
    }
  };
}

namespace {

bool UseAvx2GroupedQueryTiles(const AttentionPlan &plan) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2 = DetectSimdLevel() == SimdLevel::kAVX2 && CpuSupportsFma();
  return use_avx2 && plan.layout == AttentionLayout::kRank3 && plan.group_size > 1 && plan.causal &&
         plan.q_length <= 64 && plan.total_kv_length <= 64 && plan.head_dim == 64 &&
         plan.v_head_dim == 64;
#else
  (void)plan;
  return false;
#endif
}

std::size_t AttentionQueryBlock(const AttentionPlan &plan) {
  constexpr std::size_t kBoundedQueryBlock = 16;
  constexpr std::size_t kFullQueryBlock = 128;
  if (UseAvx2GroupedQueryTiles(plan)) {
    // Amortize packing and GEMM setup without the masked work of a full 64-row tile.
    return std::min<std::size_t>(plan.q_length, 32);
  }
  const bool has_query_dependent_bounds =
      plan.causal || plan.left_window_size >= 0 || plan.right_window_size >= 0;
  const std::size_t balanced_tail_block =
      plan.q_length > kFullQueryBlock && plan.q_length < 2 * kFullQueryBlock ? 96 : kFullQueryBlock;
  const std::size_t target = has_query_dependent_bounds ? kBoundedQueryBlock : balanced_tail_block;
  return std::min(plan.q_length, target);
}

bool UseAvx2AttentionTiles(const AttentionPlan &plan) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool available = DetectSimdLevel() == SimdLevel::kAVX2 && CpuSupportsFma();
  return available && plan.head_dim >= 16 && plan.head_dim <= 256 && plan.v_head_dim >= 16 &&
         plan.v_head_dim <= 256;
#else
  (void)plan;
  return false;
#endif
}

constexpr std::size_t kLongCausalGqaQueryBlock = 64;

bool UseAvx2LongCausalGqaTiles(const AttentionPlan &plan) {
  const std::size_t value_row = plan.kv_num_heads * plan.v_head_dim;
  return UseAvx2AttentionTiles(plan) && plan.layout == AttentionLayout::kRank3 &&
         plan.group_size > 1 && plan.causal && !plan.finite_causal_mask && plan.past_length == 0 &&
         plan.q_length >= 512 && plan.q_length == plan.kv_length && plan.head_dim == 128 &&
         plan.v_head_dim == 128 && plan.mask_kind == AttentionMaskKind::kNone &&
         plan.left_window_size < 0 && plan.right_window_size < 0 && plan.softcap == 0.0f &&
         static_cast<std::size_t>(plan.v_strides.head) == plan.v_head_dim &&
         static_cast<std::size_t>(plan.v_strides.sequence) == value_row &&
         static_cast<std::size_t>(plan.v_strides.batch) == plan.kv_length * value_row;
}

std::size_t AttentionKvBlock(const AttentionPlan &plan) {
  constexpr std::size_t kDefaultKvBlock = 512;
  constexpr std::size_t kLargeHeadKvBlock = 512;
  const std::size_t target =
      plan.head_dim + plan.v_head_dim > 256 ? kLargeHeadKvBlock : kDefaultKvBlock;
  return std::min(plan.total_kv_length, target);
}

std::size_t AttentionConversionKvBlock(const AttentionPlan &plan) {
  const std::size_t block = AttentionKvBlock(plan);
  // Amortize SIMD conversion across short queries without retaining an unbounded cache.
  return plan.q_length > 1 && plan.total_kv_length <= 4 * block ? plan.total_kv_length : block;
}

void RecordExecution(const AttentionPlan &plan, AttentionExecutionPath path, bool conversion,
                     AttentionExecutionInfo *info) {
  if (info == nullptr) {
    return;
  }
  *info = {};
  info->path = path;
  if (plan.batch == 0 || plan.q_num_heads == 0 || plan.q_length == 0 || plan.v_head_dim == 0 ||
      plan.total_kv_length == 0 || path == AttentionExecutionPath::kSingleKey) {
    return;
  }
  info->tile_conversion = conversion;
  info->tile_packing = path == AttentionExecutionPath::kTiled &&
                       (plan.q_strides.sequence != static_cast<std::ptrdiff_t>(plan.head_dim) ||
                        plan.k_strides.sequence != static_cast<std::ptrdiff_t>(plan.head_dim) ||
                        plan.v_strides.sequence != static_cast<std::ptrdiff_t>(plan.v_head_dim) ||
                        plan.y_strides.sequence != static_cast<std::ptrdiff_t>(plan.v_head_dim));
  info->query_tile = path == AttentionExecutionPath::kTiled ? AttentionQueryBlock(plan) : 1;
  info->kv_tile = AttentionKvBlock(plan);
  if (conversion) {
    info->conversion_kv_tile =
        path == AttentionExecutionPath::kTiled ? info->kv_tile : AttentionConversionKvBlock(plan);
  }
  info->output_tile_elements = info->query_tile * plan.v_head_dim;
}

// Estimated FMA cost of one query row visiting every KV position it may
// attend to (`head_dim` for the QK dot product plus `v_head_dim` for the
// P @ V accumulation): only used to size the runtime-owned outer schedule
// (`ExecuteRanges`) below; it never changes the numeric result.
std::size_t StreamingParticipantCount(const AttentionPlan &plan, std::size_t total_rows) {
  constexpr std::size_t kDefaultTargetFmasPerParticipant = 2'000'000;
  constexpr std::size_t kShortQueryTargetFmasPerParticipant = 250'000;
  constexpr std::size_t kShortKvTargetFmasPerParticipant = 64'000;
  constexpr std::size_t kMaximumParticipants = 16;
  const bool is_short_stateless_query = plan.past_length == 0 && plan.q_length > 1 &&
                                        plan.q_length <= 16 && plan.total_kv_length <= 1024;
  const bool is_decode_query = plan.q_length == 1 && plan.total_kv_length >= 128;
  const std::size_t target_fmas_per_participant =
      plan.total_kv_length <= 16
          ? kShortKvTargetFmasPerParticipant
          : (is_short_stateless_query || is_decode_query ? kShortQueryTargetFmasPerParticipant
                                                         : kDefaultTargetFmasPerParticipant);
  const std::size_t fmas_per_row =
      (plan.head_dim + plan.v_head_dim) * std::max<std::size_t>(plan.total_kv_length, 1);
  const std::size_t total_fmas = total_rows * fmas_per_row;
  const std::size_t participants =
      (total_fmas + target_fmas_per_participant - 1) / target_fmas_per_participant;
  return std::clamp<std::size_t>(participants, 1, kMaximumParticipants);
}

void AttentionExp(float *values, std::size_t count) {
  static const auto exp = detail::SelectAttentionExpRoutine(DetectSimdLevel(), CpuSupportsFma());
  exp(values, values, count);
}

// FP32-storage codec: streaming Q/K/V/Y elements are already FP32, so
// loading/storing is a no-op copy.
struct Float32Codec {
  using Storage = float;
  static float Load(Storage value) noexcept { return value; }
  static Storage Store(float value) noexcept { return value; }
};

// FP16-storage codec: elements are IEEE-754 binary16 stored as raw
// `uint16_t` bit patterns; every arithmetic operation still happens in FP32.
struct Float16Codec {
  using Storage = std::uint16_t;
  static float Load(Storage value) noexcept { return detail::Float16BitsToFloat(value); }
  static Storage Store(float value) noexcept { return detail::FloatToFloat16Bits(value); }
};

// BF16-storage codec: elements are `bfloat16` stored as raw `uint16_t` bit
// patterns; every arithmetic operation still happens in FP32.
struct BFloat16Codec {
  using Storage = std::uint16_t;
  static float Load(Storage value) noexcept { return detail::Bfloat16BitsToFloat(value); }
  static Storage Store(float value) noexcept { return detail::FloatToBFloat16Bits(value); }
};

std::pair<std::size_t, std::size_t> AttentionTileKvRange(const AttentionPlan &plan, std::size_t q0,
                                                         std::size_t rows,
                                                         std::int64_t causal_offset,
                                                         std::int64_t nonpad_length) {
  std::int64_t bound = static_cast<std::int64_t>(plan.total_kv_length) - 1;
  if (plan.causal) {
    bound = std::min(bound, WindowCenter(q0 + rows - 1, causal_offset));
  }
  if (nonpad_length >= 0) {
    bound = std::min(bound, nonpad_length - 1);
  }
  if (plan.right_window_size >= 0) {
    bound = std::min(
        bound, SaturatingAdd(WindowCenter(q0 + rows - 1, causal_offset), plan.right_window_size));
  }
  const std::size_t limit =
      bound < 0 ? 0 : std::min(plan.total_kv_length, static_cast<std::size_t>(bound) + 1);
  std::size_t start = 0;
  if (plan.left_window_size >= 0) {
    const std::int64_t lo = SaturatingAdd(WindowCenter(q0, causal_offset), -plan.left_window_size);
    if (lo > 0) {
      start = static_cast<std::size_t>(lo);
    }
  }
  return {start, limit};
}

template <typename Codec>
bool UseAvx2ShortAttentionTiles(const AttentionPlan &plan, const typename Codec::Storage *v,
                                const void *mask, const std::int64_t *nonpad_kv_seqlen) {
  if (!UseAvx2AttentionTiles(plan) || plan.q_length < 8 || plan.q_length > 16 ||
      plan.past_length != 0 || plan.head_sink != nullptr || plan.q_num_heads == 0 ||
      plan.total_kv_length == 0) {
    return false;
  }
  if constexpr (std::is_same_v<Codec, Float32Codec>) {
    if (plan.q_length == 16) {
      return false;
    }
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (plan.mask_kind == AttentionMaskKind::kAdditive) {
    const auto *mask_float = static_cast<const float *>(mask);
    for (std::size_t b = 0; b < plan.batch; ++b) {
      const std::int64_t causal_offset =
          nonpad_kv_seqlen != nullptr
              ? nonpad_kv_seqlen[b] - static_cast<std::int64_t>(plan.q_length)
              : plan.causal_offset;
      const std::int64_t nonpad_length = nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] : -1;
      for (std::size_t q = 0; q < plan.q_length; ++q) {
        const auto [start, limit] = AttentionTileKvRange(plan, q, 1, causal_offset, nonpad_length);
        for (std::size_t h = 0; h < plan.q_num_heads; ++h) {
          for (std::size_t j = start; j < limit; ++j) {
            const std::ptrdiff_t index = b * plan.mask_strides.batch + h * plan.mask_strides.head +
                                         q * plan.mask_strides.q + j * plan.mask_strides.kv;
            if (std::isnan(mask_float[index])) {
              return false;
            }
          }
        }
      }
    }
  }
  const std::size_t count = CheckedProduct(
      {plan.batch, plan.kv_num_heads, plan.kv_length, plan.v_head_dim}, "Attention", "value count");
  const float absolute_bound =
      std::nextafter(static_cast<float>(static_cast<double>(std::numeric_limits<float>::max()) /
                                        static_cast<double>(plan.total_kv_length)),
                     0.0f);
  // Streaming skips zero probabilities, including masked NaN/Inf values. Dense products also
  // need a bound on the unnormalized partial sums to avoid overflowing before tile accumulation.
  const auto safe_values = [&](const typename Codec::Storage *values, std::size_t size) {
    if constexpr (std::is_same_v<Codec, Float16Codec>) {
      return AttentionAllFiniteFloat16_AVX2_FMA(values, size);
    } else {
      return AttentionAllFiniteAndBoundedFloat32_AVX2_FMA(values, size, absolute_bound);
    }
  };
  if (!plan.causal && plan.left_window_size < 0 && plan.right_window_size < 0 &&
      nonpad_kv_seqlen == nullptr) {
    return safe_values(v, count);
  }
  for (std::size_t b = 0; b < plan.batch; ++b) {
    const std::int64_t causal_offset =
        nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] - static_cast<std::int64_t>(plan.q_length)
                                    : plan.causal_offset;
    const std::int64_t nonpad_length = nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] : -1;
    const auto [start, limit] =
        AttentionTileKvRange(plan, 0, plan.q_length, causal_offset, nonpad_length);
    if (start >= limit) {
      continue;
    }
    const auto *values = v + b * plan.v_strides.batch + start * plan.v_strides.sequence;
    const std::size_t elements = (limit - start) * plan.v_head_dim;
    if (plan.layout == AttentionLayout::kRank3) {
      if (!safe_values(values, elements * plan.kv_num_heads)) {
        return false;
      }
    } else {
      for (std::size_t h = 0; h < plan.kv_num_heads; ++h) {
        if (!safe_values(values + h * plan.v_strides.head, elements)) {
          return false;
        }
      }
    }
  }
  return true;
#else
  (void)v;
  (void)mask;
  (void)nonpad_kv_seqlen;
  return false;
#endif
}

template <typename T>
const T *PackRows(const T *source, std::size_t rows, std::size_t dimension, std::ptrdiff_t stride,
                  T *scratch) {
  if (stride == static_cast<std::ptrdiff_t>(dimension)) {
    return source;
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if constexpr (std::is_same_v<T, float>) {
    static const bool has_avx512 = DetectSimdLevel() == SimdLevel::kAVX512;
    if (has_avx512) {
      AttentionPackRowsFloat32_AVX512(source, scratch, rows, dimension, stride);
      return scratch;
    }
  }
#endif
  for (std::size_t row = 0; row < rows; ++row) {
    std::copy_n(source + row * stride, dimension, scratch + row * dimension);
  }
  return scratch;
}

template <typename Codec>
void LoadRows(const typename Codec::Storage *source, float *destination, std::size_t rows,
              std::size_t dimension, std::ptrdiff_t stride) {
  if (dimension == 0 || rows == 0) {
    return;
  }
  if (stride == static_cast<std::ptrdiff_t>(dimension)) {
    dimension *= rows;
    rows = 1;
  }
  for (std::size_t row = 0; row < rows; ++row) {
    if constexpr (std::is_same_v<Codec, Float16Codec>) {
      detail::ConvertFloat16ToFloat32(source + row * stride, destination + row * dimension,
                                      dimension);
    } else if constexpr (std::is_same_v<Codec, BFloat16Codec>) {
      detail::ConvertBFloat16ToFloat32(source + row * stride, destination + row * dimension,
                                       dimension);
    } else {
      for (std::size_t d = 0; d < dimension; ++d) {
        destination[row * dimension + d] = Codec::Load(source[row * stride + d]);
      }
    }
  }
}

template <typename Codec>
void LoadKvRows(const AttentionPlan &plan, const typename Codec::Storage *current,
                const typename Codec::Storage *past, float *destination, std::size_t start,
                std::size_t count, std::size_t dimension, std::ptrdiff_t current_stride,
                std::ptrdiff_t past_stride) {
  const std::size_t past_count =
      start < plan.past_length ? std::min(count, plan.past_length - start) : 0;
  if (past_count != 0) {
    LoadRows<Codec>(past + start * past_stride, destination, past_count, dimension, past_stride);
  }
  if (past_count < count) {
    LoadRows<Codec>(current + (start + past_count - plan.past_length) * current_stride,
                    destination + past_count * dimension, count - past_count, dimension,
                    current_stride);
  }
}

template <typename Codec>
void AttentionQkGemm(std::size_t rows, std::size_t columns, std::size_t head_dim, float scale,
                     const typename Codec::Storage *q, const typename Codec::Storage *k,
                     float *scores, [[maybe_unused]] bool dense_rank4,
                     detail::GemmScratch *scratch) {
  if (scratch != nullptr) {
    scratch->used = 0;
  }
  if constexpr (std::is_same_v<Codec, Float32Codec>) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
    if (dense_rank4 && rows >= 64 && columns >= 64 && head_dim >= 64 && head_dim <= 256) {
      // Size packed column panels from the actual tile depth, not the general GEMM KC.
      const GemmBlocking blocking{rows, columns, head_dim, kGemmAVX2MR, 16};
      detail::GemmFloat32Planned<GemmAlgorithm::kGeneral>(false, true, rows, columns, head_dim,
                                                          scale, q, k, 0.0f, nullptr, scores,
                                                          &blocking, scratch);
      return;
    }
#endif
    GemmFloat32(false, true, rows, columns, head_dim, scale, q, k, 0.0f, nullptr, scores, scratch);
  } else {
    const GemmEpilogue<float> epilogue;
    GemmHalfWithEpilogue(std::is_same_v<Codec, BFloat16Codec>, false, true, rows, columns, head_dim,
                         scale, q, k, epilogue, scores, scratch);
  }
}

template <typename Codec>
void ComputeAttentionSingleKey(const AttentionPlan &plan, const typename Codec::Storage *v,
                               const void *mask, typename Codec::Storage *y,
                               const typename Codec::Storage *past_v,
                               const std::int64_t *nonpad_kv_seqlen) {
  if (plan.v_head_dim == 0) {
    return;
  }
  const auto *mask_bool = static_cast<const std::uint8_t *>(mask);
  const auto *mask_float = static_cast<const float *>(mask);
  const std::size_t rows_per_batch = plan.q_num_heads * plan.q_length;
  const std::size_t total_rows = plan.batch * rows_per_batch;
  const bool always_allowed = !plan.causal && nonpad_kv_seqlen == nullptr &&
                              plan.mask_kind == AttentionMaskKind::kNone &&
                              plan.left_window_size < 0 && plan.right_window_size < 0;
  const ExecutionSchedule schedule{1, 16, 16, 0};
  ExecuteRanges(
      static_cast<std::int64_t>(total_rows), schedule, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t row = begin; row < end; ++row) {
          const std::size_t b = static_cast<std::size_t>(row) / rows_per_batch;
          const std::size_t remainder = static_cast<std::size_t>(row) % rows_per_batch;
          const std::size_t h = remainder / plan.q_length;
          const std::size_t query = remainder % plan.q_length;
          const std::size_t kv_h = h / plan.group_size;
          const typename Codec::Storage *v_row =
              plan.past_length == 0
                  ? v + b * plan.v_strides.batch + kv_h * plan.v_strides.head
                  : past_v + b * plan.past_v_strides.batch + kv_h * plan.past_v_strides.head;
          typename Codec::Storage *y_row = y + b * plan.y_strides.batch + h * plan.y_strides.head +
                                           query * plan.y_strides.sequence;

          bool allowed = always_allowed;
          bool propagate_nan = false;
          if (!always_allowed) {
            const std::int64_t causal_offset =
                nonpad_kv_seqlen != nullptr
                    ? nonpad_kv_seqlen[b] - static_cast<std::int64_t>(plan.q_length)
                    : plan.causal_offset;
            const std::int64_t center = WindowCenter(query, causal_offset);
            allowed = (!plan.causal || center >= 0) &&
                      (nonpad_kv_seqlen == nullptr || nonpad_kv_seqlen[b] > 0);
            if (allowed && plan.left_window_size >= 0) {
              allowed = center <= plan.left_window_size;
            }
            if (allowed && plan.right_window_size >= 0) {
              allowed = center >= -plan.right_window_size;
            }
            const std::ptrdiff_t mask_index =
                b * plan.mask_strides.batch +
                static_cast<std::ptrdiff_t>(h) * plan.mask_strides.head +
                static_cast<std::ptrdiff_t>(query) * plan.mask_strides.q;
            if (allowed && plan.mask_kind == AttentionMaskKind::kBoolean) {
              allowed = mask_bool[mask_index] != 0;
            } else if (allowed && plan.mask_kind == AttentionMaskKind::kAdditive) {
              const float bias = mask_float[mask_index];
              propagate_nan = std::isnan(bias);
              allowed = !IsMaskFilterValue(bias);
            }
          }
          if (propagate_nan) {
            std::fill_n(y_row, plan.v_head_dim,
                        Codec::Store(std::numeric_limits<float>::quiet_NaN()));
          } else if (allowed) {
            std::copy_n(v_row, plan.v_head_dim, y_row);
          } else {
            std::fill_n(y_row, plan.v_head_dim, Codec::Store(0.0f));
          }
        }
      });
}

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
// AVX2+FMA decode fast path for one query row of `ComputeAttentionStreamingGeneric`
// (FP32/FP16 short-query streaming). Computes exactly the same online-softmax
// recurrence as that function's scalar `[kv_start, kv_limit)` kv loop -- same
// per-column past/current pointer choice, same mask semantics, same block
// stepping -- but with the dot product, block max/exp/sum reduction, the
// accumulator rescale, and the weighted `P @ V` accumulation all expressed as
// AVX2 8-wide FMA intrinsics (see `attention/avx2/attention_avx2_fma.h`).
// Only called when eligible (see `use_avx2_decode_row` below); the caller
// still runs its own scalar loop whenever this function is not invoked, so no
// existing semantics are altered.
template <typename Codec>
void ComputeAttentionDecodeRowAVX2FMA(
    const AttentionPlan &plan, const float *q_fp32, const typename Codec::Storage *k_head,
    const typename Codec::Storage *v_head, const typename Codec::Storage *past_k_head,
    const typename Codec::Storage *past_v_head, const std::uint8_t *mask_bool,
    const float *mask_float, std::ptrdiff_t mask_row, bool has_softcap, std::size_t kv_start,
    std::size_t kv_limit, std::size_t block, float *scores, float *accumulator, float &m, float &l,
    bool &any_valid, float *k_tile, float *v_tile, bool converted_head) {
  for (std::size_t j0 = kv_start; j0 < kv_limit; j0 += block) {
    const std::size_t j1 = std::min(j0 + block, kv_limit);
    const std::size_t count = j1 - j0;

    const std::size_t past_count =
        j0 < plan.past_length ? std::min(count, plan.past_length - j0) : 0;
    if constexpr (!std::is_same_v<Codec, Float32Codec>) {
      if (!converted_head) {
        LoadKvRows<Codec>(plan, k_head, past_k_head, k_tile, j0, count, plan.head_dim,
                          plan.k_strides.sequence, plan.past_k_strides.sequence);
      }
      const float *k_values = k_tile + (converted_head ? j0 * plan.head_dim : 0);
      AttentionScoreBlockFloat32_AVX2_FMA(q_fp32, k_values, count, plan.head_dim, plan.head_dim,
                                          plan.scale, scores);
    } else {
      if (past_count != 0) {
        AttentionScoreBlockFloat32_AVX2_FMA(q_fp32, past_k_head + j0 * plan.past_k_strides.sequence,
                                            past_count, plan.past_k_strides.sequence, plan.head_dim,
                                            plan.scale, scores);
      }
      if (past_count < count) {
        AttentionScoreBlockFloat32_AVX2_FMA(
            q_fp32, k_head + (j0 + past_count - plan.past_length) * plan.k_strides.sequence,
            count - past_count, plan.k_strides.sequence, plan.head_dim, plan.scale,
            scores + past_count);
      }
    }
    if (has_softcap) {
      for (std::size_t jj = 0; jj < count; ++jj) {
        scores[jj] = plan.softcap * std::tanh(scores[jj] / plan.softcap);
      }
    }

    // Only a contiguous (`mask_strides.kv == 1`) attn_mask is handled here
    // (guaranteed by `use_avx2_decode_row`'s eligibility check); a fully
    // masked block contributes nothing and is skipped outright, exactly like
    // the scalar path's boolean-mask tile skip.
    bool block_valid = true;
    if (plan.mask_kind == AttentionMaskKind::kBoolean) {
      const std::ptrdiff_t index =
          mask_row + static_cast<std::ptrdiff_t>(j0) * plan.mask_strides.kv;
      block_valid = AttentionApplyBooleanMaskFloat32_AVX2_FMA(scores, mask_bool + index, count);
    } else if (plan.mask_kind == AttentionMaskKind::kAdditive) {
      const std::ptrdiff_t index =
          mask_row + static_cast<std::ptrdiff_t>(j0) * plan.mask_strides.kv;
      block_valid = AttentionApplyAdditiveMaskFloat32_AVX2_FMA(scores, mask_float + index, count);
    }
    if (!block_valid) {
      continue;
    }
    any_valid = true;

    const AttentionSoftmaxBlockResultAVX2 result =
        AttentionSoftmaxBlockFloat32_AVX2_FMA(scores, count, m, l);
    m = result.maximum;
    if (result.correction != 1.0f) {
      AttentionScaleFloat32_AVX2_FMA(accumulator, result.correction, plan.v_head_dim);
    }

    if constexpr (!std::is_same_v<Codec, Float32Codec>) {
      if (!converted_head) {
        LoadKvRows<Codec>(plan, v_head, past_v_head, v_tile, j0, count, plan.v_head_dim,
                          plan.v_strides.sequence, plan.past_v_strides.sequence);
      }
      const float *v_values = v_tile + (converted_head ? j0 * plan.v_head_dim : 0);
      AttentionAccumulateBlockFloat32_AVX2_FMA(accumulator, scores, v_values, count,
                                               plan.v_head_dim, plan.v_head_dim);
    } else {
      if (past_count != 0) {
        AttentionAccumulateBlockFloat32_AVX2_FMA(
            accumulator, scores, past_v_head + j0 * plan.past_v_strides.sequence, past_count,
            plan.past_v_strides.sequence, plan.v_head_dim);
      }
      if (past_count < count) {
        AttentionAccumulateBlockFloat32_AVX2_FMA(
            accumulator, scores + past_count,
            v_head + (j0 + past_count - plan.past_length) * plan.v_strides.sequence,
            count - past_count, plan.v_strides.sequence, plan.v_head_dim);
      }
    }
  }
}
#endif

// Shared streaming online-softmax recurrence, templated on `Codec` so FP32,
// FP16, and BF16 Q/K/V/Y share one implementation while every intermediate
// (score, softmax denominator, and P @ V accumulator) stays FP32. Consumes an
// internal tensor `past_key`/`past_value` cache and/or `nonpad_kv_seqlen`
// block by block: neither is materialized. Callers must use the materialized
// path for a requested QK output or FP64 softmax. Present K/V tensors are
// built independently by the adapter.
// `past_k`/`past_v` must be non-null whenever `plan.past_length != 0` (and
// may be null otherwise); this mirrors the same precondition already
// documented on `ComputeAttentionFloat32Materialized`.
template <typename Codec>
void ComputeAttentionStreamingGeneric(const AttentionPlan &plan, const typename Codec::Storage *q,
                                      const typename Codec::Storage *k,
                                      const typename Codec::Storage *v, const void *mask,
                                      typename Codec::Storage *y,
                                      const typename Codec::Storage *past_k,
                                      const typename Codec::Storage *past_v,
                                      const std::int64_t *nonpad_kv_seqlen) {
  const std::size_t output_count = plan.batch * plan.q_num_heads * plan.q_length * plan.v_head_dim;
  if (output_count == 0) {
    return;
  }
  if (plan.total_kv_length == 0) {
    std::fill_n(y, output_count, Codec::Store(0.0f));
    return;
  }
  const auto *mask_bool = static_cast<const std::uint8_t *>(mask);
  const auto *mask_float = static_cast<const float *>(mask);
  const std::size_t total_kv_length = plan.total_kv_length;
  const bool has_softcap = plan.softcap != 0.0f;
  const std::size_t block = total_kv_length == 0 ? std::size_t{0} : AttentionKvBlock(plan);
  const std::size_t conversion_block = AttentionConversionKvBlock(plan);
  const bool reuse_converted_head =
      !std::is_same_v<Codec, Float32Codec> && conversion_block == total_kv_length;
  const std::size_t rows_per_batch = plan.q_num_heads * plan.q_length;
  const std::size_t total_rows = plan.batch * rows_per_batch;
  const std::size_t participants = StreamingParticipantCount(plan, total_rows);
  const ExecutionSchedule schedule{
      1, static_cast<std::int64_t>((total_rows + participants - 1) / participants),
      static_cast<std::int64_t>(participants), static_cast<std::int64_t>(participants)};
  const auto ranges = MakeWorkerRanges(static_cast<std::int64_t>(total_rows), schedule);
  AttentionScratchLayout scratch_layout;
  const auto scores_offset = scratch_layout.Add<float>(block);
  const auto q_fp32_offset =
      scratch_layout.Add<float>(std::is_same_v<Codec, Float32Codec> ? 0 : plan.head_dim);
  const auto accumulator_offset = scratch_layout.Add<float>(plan.v_head_dim);
  const auto k_fp32_offset = scratch_layout.Add<float>(
      std::is_same_v<Codec, Float32Codec>
          ? 0
          : CheckedProduct({conversion_block, plan.head_dim}, "Attention", "converted key tile"));
  const auto v_fp32_offset = scratch_layout.Add<float>(
      std::is_same_v<Codec, Float32Codec> ? 0
                                          : CheckedProduct({conversion_block, plan.v_head_dim},
                                                           "Attention", "converted value tile"));
  const std::size_t worker_bytes = scratch_layout.Size();
  ExecutionBuffer scratch(
      CheckedMultiply(ranges.count, worker_bytes, "Attention", "streaming worker scratch"));
  auto *scratch_data = scratch.data();

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  // Reuse the decode row routine for short query bursts as well as Q == 1.
  // Each row already resolves its own causal, nonpad and cache bounds.
  // The row routine is also useful on AVX-512 hosts, where short queries do
  // not enter the tiled implementation. A boolean/additive mask is handled by the
  // fast path when its KV stride is `1` (contiguous), matching
  // `ComputeAttentionTiled`'s own AVX-512 masked dispatch gate; any other
  // mask layout (e.g. broadcast) falls back to the scalar path unchanged.
  static const bool has_avx2_fma = DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma();
  const bool use_avx2_decode_row =
      !plan.finite_causal_mask && plan.head_sink == nullptr && plan.q_length <= 16 &&
      has_avx2_fma && (plan.mask_kind == AttentionMaskKind::kNone || plan.mask_strides.kv == 1);
#endif

  // Runtime-owned outer schedule: one task per (batch, head, query-row)
  // triple. `ExecuteRanges` decides how many workers to admit from the total
  // estimated cost; it never fixes a thread count, and collapses to a single
  // worker (no parallel overhead) when there is little work -- always the
  // case for short-query/decode invocations -- while a prefill invocation
  // (many rows) exposes enough independent outer work to scale.
  ExecuteRangesWithIndex(
      static_cast<std::int64_t>(total_rows), schedule,
      [&](std::int64_t begin, std::int64_t end, std::int64_t range_index) {
        const std::size_t scratch_index = static_cast<std::size_t>(range_index);
        float *scores =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, scores_offset);
        float *q_fp32 =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, q_fp32_offset);
        float *accumulator =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, accumulator_offset);
        float *k_fp32 =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, k_fp32_offset);
        float *v_fp32 =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, v_fp32_offset);
        // Peak temporary storage: one `Bc`-sized score tile, one
        // `head_dim`-sized FP32 query cache, and one `v_head_dim`
        // accumulator per worker (`Br == 1`). FP16 additionally retains up to
        // four converted KV blocks for short-context reuse; longer contexts
        // convert one block at a time. Never materialize the full score matrix.
        std::size_t converted_head = std::numeric_limits<std::size_t>::max();

        for (std::int64_t row = begin; row < end; ++row) {
          const std::size_t b = static_cast<std::size_t>(row) / rows_per_batch;
          const std::size_t rem = static_cast<std::size_t>(row) % rows_per_batch;
          const std::size_t h = rem / plan.q_length;
          const std::size_t i = rem % plan.q_length;
          const std::size_t kv_h = h / plan.group_size;

          const typename Codec::Storage *q_head =
              q + b * plan.q_strides.batch + h * plan.q_strides.head;
          const typename Codec::Storage *k_head =
              k + b * plan.k_strides.batch + kv_h * plan.k_strides.head;
          const typename Codec::Storage *v_head =
              v + b * plan.v_strides.batch + kv_h * plan.v_strides.head;
          const typename Codec::Storage *past_k_head =
              past_k != nullptr
                  ? past_k + b * plan.past_k_strides.batch + kv_h * plan.past_k_strides.head
                  : nullptr;
          const typename Codec::Storage *past_v_head =
              past_v != nullptr
                  ? past_v + b * plan.past_v_strides.batch + kv_h * plan.past_v_strides.head
                  : nullptr;
          typename Codec::Storage *y_head = y + b * plan.y_strides.batch + h * plan.y_strides.head;
          if constexpr (!std::is_same_v<Codec, Float32Codec>) {
            const std::size_t head = b * plan.kv_num_heads + kv_h;
            if (reuse_converted_head && converted_head != head) {
              LoadKvRows<Codec>(plan, k_head, past_k_head, k_fp32, 0, total_kv_length,
                                plan.head_dim, plan.k_strides.sequence,
                                plan.past_k_strides.sequence);
              LoadKvRows<Codec>(plan, v_head, past_v_head, v_fp32, 0, total_kv_length,
                                plan.v_head_dim, plan.v_strides.sequence,
                                plan.past_v_strides.sequence);
              converted_head = head;
            }
          }
          const std::ptrdiff_t mask_base =
              b * plan.mask_strides.batch + static_cast<std::ptrdiff_t>(h) * plan.mask_strides.head;

          // Bottom-right, offset-aware causal frontier: `nonpad_kv_seqlen`,
          // when supplied, overrides the plan's scalar `causal_offset` with a
          // per-batch value and additionally bounds the KV axis to a
          // contiguous prefix, exactly like the materialized path.
          const std::int64_t causal_offset =
              nonpad_kv_seqlen != nullptr
                  ? nonpad_kv_seqlen[b] - static_cast<std::int64_t>(plan.q_length)
                  : plan.causal_offset;
          const std::int64_t nonpad_length = nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] : -1;
          const typename Codec::Storage *q_row = q_head + i * plan.q_strides.sequence;
          const std::ptrdiff_t mask_row =
              mask_base + static_cast<std::ptrdiff_t>(i) * plan.mask_strides.q;
          typename Codec::Storage *y_row = y_head + i * plan.y_strides.sequence;

          const float *q_values;
          if constexpr (std::is_same_v<Codec, Float32Codec>) {
            q_values = q_row;
          } else {
            // Convert once per row, not once per KV element.
            LoadRows<Codec>(q_row, q_fp32, 1, plan.head_dim, plan.head_dim);
            q_values = q_fp32;
          }

          // Combined causal/`nonpad_kv_seqlen` bound: the last KV index
          // (inclusive) this row may ever attend to. Positions beyond it are
          // never visited -- a safe, always-correct tile skip, since both
          // are contiguous suffixes of the KV axis.
          std::int64_t bound = static_cast<std::int64_t>(total_kv_length) - 1;
          if (plan.causal) {
            bound = std::min(bound, WindowCenter(i, causal_offset));
          }
          if (nonpad_length >= 0) {
            bound = std::min(bound, nonpad_length - 1);
          }
          // Window upper bound: right_window_size limits how far *ahead*
          // each query can look (diff = i + offset - j, disallow -diff > right_window_size,
          // i.e. j > i + offset + right_window_size).
          if (plan.right_window_size >= 0) {
            bound = std::min(bound,
                             SaturatingAdd(WindowCenter(i, causal_offset), plan.right_window_size));
          }
          const std::size_t kv_limit =
              bound < 0 ? std::size_t{0}
                        : std::min(total_kv_length, static_cast<std::size_t>(bound) + 1);

          // Window lower bound: left_window_size limits how far *back* each
          // query can look (diff > left_window_size ↔ j < i + offset - left_window_size).
          std::size_t kv_start = 0;
          if (plan.left_window_size >= 0) {
            const std::int64_t lo =
                SaturatingAdd(WindowCenter(i, causal_offset), -plan.left_window_size);
            if (lo > 0) {
              kv_start = static_cast<std::size_t>(lo);
            }
          }

          float m = plan.head_sink != nullptr ? plan.head_sink[h] : kNegativeInfinity;
          float l = plan.head_sink != nullptr ? 1.0f : 0.0f;
          std::fill_n(accumulator, plan.v_head_dim, 0.0f);
          bool any_valid = false;

#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
          // Fully handles the row's kv loop itself when eligible, so the
          // scalar loop below is skipped via its own condition (its body is
          // otherwise untouched).
          bool handled_by_avx2_decode = false;
          if constexpr (std::is_same_v<Codec, Float32Codec> ||
                        std::is_same_v<Codec, Float16Codec> ||
                        std::is_same_v<Codec, BFloat16Codec>) {
            bool use_avx2_decode = use_avx2_decode_row;
            if (use_avx2_decode && plan.mask_kind == AttentionMaskKind::kAdditive) {
              for (std::size_t j = kv_start; j < kv_limit; ++j) {
                const std::ptrdiff_t index =
                    mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
                if (std::isnan(mask_float[index])) {
                  use_avx2_decode = false;
                  break;
                }
              }
            }
            if (use_avx2_decode) {
              ComputeAttentionDecodeRowAVX2FMA<Codec>(
                  plan, q_values, k_head, v_head, past_k_head, past_v_head, mask_bool, mask_float,
                  mask_row, has_softcap, kv_start, kv_limit, block, scores, accumulator, m, l,
                  any_valid, k_fp32, v_fp32, reuse_converted_head);
              handled_by_avx2_decode = true;
            }
          }
          for (std::size_t j0 = kv_start; !handled_by_avx2_decode && j0 < kv_limit; j0 += block) {
#else
          for (std::size_t j0 = kv_start; j0 < kv_limit; j0 += block) {
#endif
            const std::size_t j1 = std::min(j0 + block, kv_limit);
            const std::size_t count = j1 - j0;

            // Safe inferable tile skip: a boolean `attn_mask` that
            // disallows every position in this block contributes nothing,
            // so the QK dot products for the whole block can be skipped
            // outright. Additive masks are not inspected here: an arbitrary
            // real bias cannot be assumed to ever equal -infinity, so no
            // skip is inferred for them and they remain exactly correct.
            if (plan.mask_kind == AttentionMaskKind::kBoolean) {
              bool any_allowed = false;
              for (std::size_t jj = 0; jj < count && !any_allowed; ++jj) {
                const std::size_t j = j0 + jj;
                const std::ptrdiff_t index =
                    mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
                any_allowed = mask_bool[index] != 0;
              }
              if (!any_allowed) {
                continue;
              }
            }

            if constexpr (!std::is_same_v<Codec, Float32Codec>) {
              if (!reuse_converted_head) {
                LoadKvRows<Codec>(plan, k_head, past_k_head, k_fp32, j0, count, plan.head_dim,
                                  plan.k_strides.sequence, plan.past_k_strides.sequence);
                LoadKvRows<Codec>(plan, v_head, past_v_head, v_fp32, j0, count, plan.v_head_dim,
                                  plan.v_strides.sequence, plan.past_v_strides.sequence);
              }
            }
            float block_max = kNegativeInfinity;
            for (std::size_t jj = 0; jj < count; ++jj) {
              const std::size_t j = j0 + jj;
              bool allowed = true;
              float additive_bias = 0.0f;
              if (plan.mask_kind == AttentionMaskKind::kBoolean) {
                const std::ptrdiff_t index =
                    mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
                allowed = mask_bool[index] != 0;
              } else if (plan.mask_kind == AttentionMaskKind::kAdditive) {
                const std::ptrdiff_t index =
                    mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
                additive_bias = mask_float[index];
              }
              if (plan.finite_causal_mask &&
                  static_cast<std::int64_t>(j) > WindowCenter(i, causal_offset)) {
                additive_bias += std::numeric_limits<float>::lowest();
              }
              const float bias = (allowed ? 0.0f : kNegativeInfinity) + additive_bias;

              const typename Codec::Storage *k_row;
              if (j < plan.past_length) {
                k_row = past_k_head + j * plan.past_k_strides.sequence;
              } else {
                k_row = k_head + (j - plan.past_length) * plan.k_strides.sequence;
              }
              float dot = 0.0f;
              if constexpr (std::is_same_v<Codec, Float32Codec> ||
                            std::is_same_v<Codec, Float16Codec> ||
                            std::is_same_v<Codec, BFloat16Codec>) {
                const float *k_values;
                if constexpr (std::is_same_v<Codec, Float32Codec>) {
                  k_values = k_row;
                } else {
                  k_values = k_fp32 + (reuse_converted_head ? j : jj) * plan.head_dim;
                }
                constexpr std::size_t kDotLanes = 8;
                float partial[kDotLanes] = {};
                std::size_t d = 0;
                for (; d + kDotLanes <= plan.head_dim; d += kDotLanes) {
                  for (std::size_t lane = 0; lane < kDotLanes; ++lane) {
                    partial[lane] += q_values[d + lane] * k_values[d + lane];
                  }
                }
                dot = ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
                      ((partial[4] + partial[5]) + (partial[6] + partial[7]));
                for (; d < plan.head_dim; ++d) {
                  dot += q_values[d] * k_values[d];
                }
              } else {
                for (std::size_t d = 0; d < plan.head_dim; ++d) {
                  dot += q_values[d] * Codec::Load(k_row[d]);
                }
              }
              const float raw = plan.scale * dot;
              const float capped = has_softcap ? plan.softcap * std::tanh(raw / plan.softcap) : raw;
              const float with_bias = capped + bias;
              scores[jj] = with_bias;
              if (!IsMaskFilterValue(bias)) {
                any_valid = true;
              }
              block_max = std::max(block_max, with_bias);
            }

            // Online softmax recurrence: rescale the running denominator and
            // accumulator to the new running maximum before folding in this
            // block's contribution.
            const float m_new = std::max(m, block_max);
            float correction = 1.0f;
            if (m_new != kNegativeInfinity) {
              correction = m == kNegativeInfinity ? 0.0f : std::exp(m - m_new);
            }
            l *= correction;
            for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
              accumulator[d] *= correction;
            }

            if (m_new == kNegativeInfinity) {
              std::fill_n(scores, count, 0.0f);
            } else {
              for (std::size_t jj = 0; jj < count; ++jj) {
                const float score = scores[jj];
                scores[jj] = score == kNegativeInfinity ? 0.0f : std::exp(score - m_new);
              }
            }
            for (std::size_t jj = 0; jj < count; ++jj) {
              const float p = scores[jj];
              if (p == 0.0f) {
                continue;
              }
              l += p;
              const std::size_t j = j0 + jj;
              const typename Codec::Storage *v_row;
              if (j < plan.past_length) {
                v_row = past_v_head + j * plan.past_v_strides.sequence;
              } else {
                v_row = v_head + (j - plan.past_length) * plan.v_strides.sequence;
              }
              for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                if constexpr (!std::is_same_v<Codec, Float32Codec>) {
                  accumulator[d] +=
                      p * v_fp32[(reuse_converted_head ? j : jj) * plan.v_head_dim + d];
                } else {
                  accumulator[d] += p * Codec::Load(v_row[d]);
                }
              }
            }
            m = m_new;
          }

          if (!any_valid || l == 0.0f) {
            // Fully-masked query row (or an empty KV length): zero output
            // rather than NaN, matching the materialized path.
            for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
              y_row[d] = Codec::Store(0.0f);
            }
            continue;
          }
          const float inv_l = 1.0f / l;
          if constexpr (std::is_same_v<Codec, Float16Codec>) {
            for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
              accumulator[d] *= inv_l;
            }
            detail::ConvertFloat32ToFloat16(accumulator, y_row, plan.v_head_dim);
          } else if constexpr (std::is_same_v<Codec, BFloat16Codec>) {
            for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
              accumulator[d] *= inv_l;
            }
            detail::ConvertFloat32ToBFloat16(accumulator, y_row, plan.v_head_dim);
          } else {
            for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
              y_row[d] = Codec::Store(accumulator[d] * inv_l);
            }
          }
        }
      });
}

bool UseAvx2AttentionValueGemm(std::size_t rows, std::size_t dimension, std::size_t columns) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2 = DetectSimdLevel() == SimdLevel::kAVX2 && CpuSupportsFma();
  return use_avx2 && dimension >= 16 && dimension <= 256 && columns <= 512 &&
         (rows < 128 || dimension <= 64);
#else
  (void)rows;
  (void)dimension;
  (void)columns;
  return false;
#endif
}

bool UseAvx2DenseRank4Gemm() {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool available =
      DetectSimdLevel() == SimdLevel::kAVX2 && CpuSupportsFma() &&
      detail::DetectGemmMicroarchitecture() == GemmMicroarchitecture::kIntelCore;
  return available;
#else
  return false;
#endif
}

void AttentionValueGemm(std::size_t rows, std::size_t dimension, std::size_t columns,
                        const float *scores, const float *values, const float *previous,
                        float *output, [[maybe_unused]] std::size_t output_stride,
                        [[maybe_unused]] bool dense_rank4, detail::GemmScratch *scratch) {
  if (scratch != nullptr) {
    scratch->used = 0;
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  if (dense_rank4 && dimension == 128 && rows >= 64 && columns >= 64 && columns <= 512) {
    AttentionValue128Float32_AVX2_FMA(rows, columns, scores, values, previous, output,
                                      output_stride);
    return;
  }
  // Attention already owns scheduling and contiguous tiles. Reuse those tiles directly rather
  // than repacking both operands through the general GEMM driver.
  if (UseAvx2AttentionValueGemm(rows, dimension, columns)) {
    for (std::size_t row = 0; row < rows; row += kGemmAVX2MR) {
      GemmMicroTile_AVX2FMA_F32(
          std::min(kGemmAVX2MR, rows - row), dimension, columns, 1.0f, 1.0f, values, dimension,
          previous != nullptr ? previous + row * dimension : nullptr, dimension,
          output + row * output_stride, output_stride, 0,
          previous != nullptr ? GemmAccumMode::kInitBias : GemmAccumMode::kInitZero,
          scores + row * columns);
    }
    return;
  }
#endif
  GemmFloat32(false, false, rows, dimension, columns, 1.0f, scores, values,
              previous != nullptr ? 1.0f : 0.0f, previous, output, scratch);
}

template <typename Codec>
void ComputeAttentionTiled(const AttentionPlan &plan, const typename Codec::Storage *q,
                           const typename Codec::Storage *k, const typename Codec::Storage *v,
                           const void *mask, typename Codec::Storage *y,
                           const std::int64_t *nonpad_kv_seqlen,
                           AttentionExecutionInfo *execution_info) {
  if (plan.batch == 0 || plan.q_num_heads == 0 || plan.v_head_dim == 0) {
    return;
  }
  const std::size_t output_sequence_stride =
      ToSize(plan.y_strides.sequence, "Y sequence stride must be non-negative.");
  const std::size_t kv_block = AttentionKvBlock(plan);
  std::size_t query_block = AttentionQueryBlock(plan);
  const auto *mask_bool = static_cast<const std::uint8_t *>(mask);
  const auto *mask_float = static_cast<const float *>(mask);
  const bool dense_rank4 =
      std::is_same_v<Codec, Float32Codec> && plan.q_length >= 128 &&
      plan.layout == AttentionLayout::kRank4 && plan.mask_kind == AttentionMaskKind::kNone &&
      !plan.causal && plan.softcap == 0.0f && plan.left_window_size < 0 &&
      plan.right_window_size < 0 && nonpad_kv_seqlen == nullptr && UseAvx2DenseRank4Gemm();
  const std::size_t kv_heads = plan.batch * plan.kv_num_heads;
  const std::size_t shared_k_elements = CheckedProduct(
      {kv_heads, plan.kv_length, plan.head_dim}, "Attention", "shared packed key element count");
  const std::size_t shared_v_elements =
      CheckedProduct({kv_heads, plan.kv_length, plan.v_head_dim}, "Attention",
                     "shared converted value element count");
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  const bool long_causal_gqa = std::is_same_v<Codec, Float32Codec> && nonpad_kv_seqlen == nullptr &&
                               UseAvx2LongCausalGqaTiles(plan);
  if (long_causal_gqa) {
    // Amortize K/V packing and GEMM setup over more queries during prefill.
    query_block = kLongCausalGqaQueryBlock;
  }
  if (query_block > 16 && (long_causal_gqa || UseAvx2GroupedQueryTiles(plan))) {
    // Wider dense tiles must not introduce zero-times-NaN/Inf into earlier causal rows.
    bool safe_values = false;
    if constexpr (std::is_same_v<Codec, Float32Codec>) {
      const float bound =
          std::nextafter(static_cast<float>(static_cast<double>(std::numeric_limits<float>::max()) /
                                            static_cast<double>(plan.total_kv_length)),
                         0.0f);
      safe_values = AttentionAllFiniteAndBoundedFloat32_AVX2_FMA(v, shared_v_elements, bound);
    } else if constexpr (std::is_same_v<Codec, Float16Codec>) {
      safe_values = AttentionAllFiniteFloat16_AVX2_FMA(v, shared_v_elements);
    }
    if (!safe_values) {
      query_block = 16;
    }
  }
#endif
  if (execution_info != nullptr) {
    execution_info->query_tile = query_block;
    execution_info->output_tile_elements = query_block * plan.v_head_dim;
  }
  const std::size_t query_blocks = (plan.q_length + query_block - 1) / query_block;
  const std::size_t tasks_per_batch = plan.q_num_heads * query_blocks;
  const std::size_t total_tasks = plan.batch * tasks_per_batch;
  // GQA/MQA tasks sharing a KV head would otherwise repack and reconvert the same rows once per
  // query head. Keep one invocation-local copy under a fixed memory cap.
  const bool reuse_half_kv = !std::is_same_v<Codec, Float32Codec> && plan.group_size > 1 &&
                             shared_k_elements <= kMaximumSharedKvElements &&
                             shared_v_elements <= kMaximumSharedKvElements;
  ExecutionBuffer shared_k_buffer(reuse_half_kv ? CheckedByteSize(shared_k_elements,
                                                                  sizeof(typename Codec::Storage),
                                                                  "Attention", "shared key scratch")
                                                : 0);
  ExecutionBuffer shared_v_buffer(
      reuse_half_kv
          ? CheckedByteSize(shared_v_elements, sizeof(float), "Attention", "shared value scratch")
          : 0);
  auto *shared_k = static_cast<typename Codec::Storage *>(shared_k_buffer.data());
  auto *shared_v = static_cast<float *>(shared_v_buffer.data());
  if (reuse_half_kv) {
    for (std::size_t b = 0; b < plan.batch; ++b) {
      for (std::size_t h = 0; h < plan.kv_num_heads; ++h) {
        const std::size_t head = b * plan.kv_num_heads + h;
        const auto *k_head = k + b * plan.k_strides.batch + h * plan.k_strides.head;
        const auto *v_head = v + b * plan.v_strides.batch + h * plan.v_strides.head;
        auto *packed_k = shared_k + head * plan.kv_length * plan.head_dim;
        auto *converted_v = shared_v + head * plan.kv_length * plan.v_head_dim;
        for (std::size_t row = 0; row < plan.kv_length; ++row) {
          std::copy_n(k_head + row * plan.k_strides.sequence, plan.head_dim,
                      packed_k + row * plan.head_dim);
        }
        LoadRows<Codec>(v_head, converted_v, plan.kv_length, plan.v_head_dim,
                        plan.v_strides.sequence);
      }
    }
  }
#if defined(ML_CPU_COMPUTE_HAVE_AVX2_FMA) || defined(ML_CPU_COMPUTE_HAVE_AVX512)
  static const SimdLevel simd = DetectSimdLevel();
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  const bool use_avx2_softmax =
      !plan.finite_causal_mask && simd == SimdLevel::kAVX2 && CpuSupportsFma() &&
      plan.softcap == 0.0f && plan.left_window_size < 0 && plan.right_window_size < 0 &&
      (plan.mask_kind == AttentionMaskKind::kNone || plan.mask_strides.kv == 1);
  const bool use_dense_softmax_avx2 = use_avx2_softmax &&
                                      plan.mask_kind == AttentionMaskKind::kNone && !plan.causal &&
                                      nonpad_kv_seqlen == nullptr;
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  const bool use_bounded_avx512 = !plan.finite_causal_mask && simd == SimdLevel::kAVX512 &&
                                  plan.mask_kind == AttentionMaskKind::kNone &&
                                  plan.softcap == 0.0f && plan.left_window_size < 0 &&
                                  plan.right_window_size < 0;
  const bool use_masked_avx512 =
      !plan.finite_causal_mask && simd == SimdLevel::kAVX512 &&
      plan.mask_kind != AttentionMaskKind::kNone && plan.mask_strides.kv == 1 && !plan.causal &&
      plan.softcap == 0.0f && plan.left_window_size < 0 && plan.right_window_size < 0;
  const bool use_q8_avx512 = std::is_same_v<Codec, Float32Codec> && use_bounded_avx512 &&
                             !plan.causal && nonpad_kv_seqlen == nullptr && plan.past_length == 0 &&
                             plan.q_length == 8 && plan.total_kv_length == 128 &&
                             plan.head_dim == 64 && plan.v_head_dim == 64;
  const bool use_mha_dense_softmax_avx512 =
      std::is_same_v<Codec, Float32Codec> && use_bounded_avx512 &&
      plan.layout == AttentionLayout::kRank3 && plan.q_num_heads == plan.kv_num_heads &&
      (plan.q_length == 32 || plan.q_length == 128) && plan.kv_length == 257 &&
      plan.total_kv_length == 257 && plan.past_length == 0 && plan.head_dim == 128 &&
      plan.v_head_dim == 128 && !plan.causal && plan.head_sink == nullptr &&
      nonpad_kv_seqlen == nullptr && !plan.softmax_fp64 && !plan.has_present_output &&
      !plan.has_qk_matmul_output;
  const bool use_mha_direct_value_avx512 = use_mha_dense_softmax_avx512 && plan.q_length == 32;
  const bool use_default_dense_softmax_avx512 =
      std::is_same_v<Codec, Float32Codec> && use_bounded_avx512 && !plan.causal &&
      nonpad_kv_seqlen == nullptr && plan.past_length == 0 && plan.total_kv_length == 128 &&
      (plan.q_length == 8 || plan.q_length == 128);
  const bool use_dense_softmax_avx512 =
      use_mha_dense_softmax_avx512 || use_default_dense_softmax_avx512;
#endif
  std::size_t participants =
      StreamingParticipantCount(plan, plan.batch * plan.q_num_heads * plan.q_length);
  if constexpr (!std::is_same_v<Codec, Float32Codec>) {
    const std::size_t total_rows = plan.batch * plan.q_num_heads * plan.q_length;
    const std::size_t fmas_per_row =
        (plan.head_dim + plan.v_head_dim) * std::max<std::size_t>(plan.total_kv_length, 1);
    const std::size_t total_fmas = total_rows * fmas_per_row;
    if (plan.layout == AttentionLayout::kRank3) {
      constexpr std::size_t kTargetFmasPerParticipant = 250'000;
      constexpr std::size_t kMaximumParticipants = 16;
      const std::size_t half_participants =
          (total_fmas + kTargetFmasPerParticipant - 1) / kTargetFmasPerParticipant;
      participants =
          std::max(participants, std::min({total_tasks, half_participants, kMaximumParticipants}));
    } else if (total_fmas >= 100'000'000) {
      participants = std::max(participants, std::min(total_tasks, kMaximumAttentionParticipants));
    }
  }
  if constexpr (std::is_same_v<Codec, Float32Codec>) {
    if (plan.layout == AttentionLayout::kRank3 && plan.q_length <= 128 && plan.kv_length <= 256 &&
        plan.head_dim <= 256 && plan.v_head_dim <= 256) {
      const std::size_t heads = plan.batch * plan.q_num_heads;
      const double work = static_cast<double>(heads) * plan.q_length * plan.kv_length *
                          (plan.head_dim + plan.v_head_dim);
      // Short grouped attention becomes synchronization-bound with wider worker teams.
      const std::size_t maximum_participants = plan.causal && plan.group_size > 1 &&
                                                       plan.q_length <= 64 && plan.head_dim == 64 &&
                                                       plan.v_head_dim == 64
                                                   ? 6
                                                   : 16;
      const std::size_t work_participants =
          static_cast<std::size_t>(std::max(std::ceil(work / 16384.0), 1.0));
      participants = std::min({heads, work_participants, maximum_participants});
    }
  }
  const ExecutionSchedule schedule{
      1, static_cast<std::int64_t>((total_tasks + participants - 1) / participants),
      static_cast<std::int64_t>(participants), static_cast<std::int64_t>(participants)};
  const auto ranges = MakeWorkerRanges(static_cast<std::int64_t>(total_tasks), schedule);

  GemmPlanOptions<float> qk_options;
  qk_options.trans_b = true;
  qk_options.m = query_block;
  qk_options.n = kv_block;
  qk_options.k = plan.head_dim;
  qk_options.alpha = plan.scale;
  qk_options.maximum_participants = 1;
  GemmPlanOptions<float> value_options;
  value_options.n = plan.v_head_dim;
  value_options.maximum_participants = 1;
  value_options.k = kv_block;
  std::size_t gemm_worker_bytes = 0;
  const auto include_gemm_scratch = [&](std::size_t rows) {
    qk_options.m = rows;
    value_options.m = rows;
    const GemmPlan<float> qk_scratch_plan(qk_options);
    const GemmPlan<float> value_scratch_plan(value_options);
    gemm_worker_bytes = std::max(
        {gemm_worker_bytes, qk_scratch_plan.ScratchBytes(1), value_scratch_plan.ScratchBytes(1)});
    if constexpr (!std::is_same_v<Codec, Float32Codec>) {
      GemmHalfPlanOptions half_qk_options;
      half_qk_options.is_bfloat16 = std::is_same_v<Codec, BFloat16Codec>;
      half_qk_options.trans_b = true;
      half_qk_options.m = rows;
      half_qk_options.n = kv_block;
      half_qk_options.k = plan.head_dim;
      half_qk_options.alpha = plan.scale;
      half_qk_options.maximum_participants = 1;
      const GemmHalfPlan half_qk_scratch_plan(half_qk_options);
      gemm_worker_bytes = std::max(gemm_worker_bytes, half_qk_scratch_plan.ScratchBytes(1));
    }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
    if (dense_rank4 && rows >= 64 && kv_block >= 64 && plan.head_dim >= 64 &&
        plan.head_dim <= 256) {
      const GemmBlocking blocking{rows, kv_block, plan.head_dim, kGemmAVX2MR, 16};
      gemm_worker_bytes = std::max(
          gemm_worker_bytes,
          detail::GemmProductScratchBytes(GemmAlgorithm::kGeneral, false, true, rows, kv_block,
                                          plan.head_dim, blocking, sizeof(float), 1));
    }
#endif
  };
  include_gemm_scratch(query_block);
  const std::size_t tail_rows = plan.q_length % query_block;
  if (tail_rows != 0) {
    include_gemm_scratch(tail_rows);
  }

  AttentionScratchLayout scratch_layout;
  const auto scores_offset =
      scratch_layout.Add<float>(CheckedProduct({query_block, kv_block}, "Attention", "score tile"));
  const auto accumulator_offset = scratch_layout.Add<float>(
      CheckedProduct({query_block, plan.v_head_dim}, "Attention", "output tile"));
  const auto product_offset = scratch_layout.Add<float>(
      CheckedProduct({query_block, plan.v_head_dim}, "Attention", "output tile"));
  const auto maxima_offset = scratch_layout.Add<float>(query_block);
  const auto denominators_offset = scratch_layout.Add<float>(query_block);
  const auto valid_offset = scratch_layout.Add<std::uint8_t>(query_block);
  const auto packed_q_offset = scratch_layout.Add<typename Codec::Storage>(
      CheckedProduct({query_block, plan.head_dim}, "Attention", "packed query tile"));
  const auto packed_k_offset = scratch_layout.Add<typename Codec::Storage>(
      CheckedProduct({kv_block, plan.head_dim}, "Attention", "packed key tile"));
  const auto packed_v_offset = scratch_layout.Add<float>(
      CheckedProduct({kv_block, plan.v_head_dim}, "Attention", "packed value tile"));
  const auto output_offset = scratch_layout.Add<float>(
      CheckedProduct({query_block, plan.v_head_dim}, "Attention", "output tile"));
  const auto gemm_scratch_offset = scratch_layout.AddBytes(gemm_worker_bytes, 64);
  const std::size_t worker_bytes = scratch_layout.Size(64);
  ExecutionBuffer scratch(
      CheckedMultiply(ranges.count, worker_bytes, "Attention", "tiled worker scratch"));
  auto *scratch_data = scratch.data();
  ExecuteRangesWithIndex(
      static_cast<std::int64_t>(total_tasks), schedule,
      [&](std::int64_t begin, std::int64_t end, std::int64_t range_index) {
        const std::size_t scratch_index = static_cast<std::size_t>(range_index);
        float *scores =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, scores_offset);
        float *accumulator =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, accumulator_offset);
        float *product =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, product_offset);
        float *maxima =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, maxima_offset);
        float *denominators =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, denominators_offset);
        auto *valid =
            WorkerScratch<std::uint8_t>(scratch_data, scratch_index, worker_bytes, valid_offset);
        auto *packed_q = WorkerScratch<typename Codec::Storage>(scratch_data, scratch_index,
                                                                worker_bytes, packed_q_offset);
        auto *packed_k = WorkerScratch<typename Codec::Storage>(scratch_data, scratch_index,
                                                                worker_bytes, packed_k_offset);
        float *packed_v =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, packed_v_offset);
        float *output =
            WorkerScratch<float>(scratch_data, scratch_index, worker_bytes, output_offset);
        auto *gemm_scratch_data = WorkerScratch<std::byte>(scratch_data, scratch_index,
                                                           worker_bytes, gemm_scratch_offset);
        detail::GemmScratch gemm_scratch{gemm_scratch_data, gemm_worker_bytes, 0};

        for (std::int64_t task = begin; task < end; ++task) {
          const std::size_t b = static_cast<std::size_t>(task) / tasks_per_batch;
          const std::size_t rem = static_cast<std::size_t>(task) % tasks_per_batch;
          const std::size_t h = rem / query_blocks;
          const std::size_t qb = rem % query_blocks;
          const std::size_t q0 = qb * query_block;
          const std::size_t rows = std::min(query_block, plan.q_length - q0);
          const std::size_t kv_h = h / plan.group_size;
          const typename Codec::Storage *q_block =
              q + b * plan.q_strides.batch + h * plan.q_strides.head + q0 * plan.q_strides.sequence;
          const std::size_t kv_head = b * plan.kv_num_heads + kv_h;
          const typename Codec::Storage *k_head =
              reuse_half_kv ? shared_k + kv_head * plan.kv_length * plan.head_dim
                            : k + b * plan.k_strides.batch + kv_h * plan.k_strides.head;
          const std::ptrdiff_t k_stride =
              reuse_half_kv ? static_cast<std::ptrdiff_t>(plan.head_dim) : plan.k_strides.sequence;
          q_block = PackRows(q_block, rows, plan.head_dim, plan.q_strides.sequence, packed_q);
          const typename Codec::Storage *v_head =
              v + b * plan.v_strides.batch + kv_h * plan.v_strides.head;
          const float *converted_v_head =
              reuse_half_kv ? shared_v + kv_head * plan.kv_length * plan.v_head_dim : nullptr;
          typename Codec::Storage *y_block =
              y + b * plan.y_strides.batch + h * plan.y_strides.head + q0 * plan.y_strides.sequence;
          const std::ptrdiff_t mask_base =
              b * plan.mask_strides.batch + static_cast<std::ptrdiff_t>(h) * plan.mask_strides.head;
          const std::int64_t causal_offset =
              nonpad_kv_seqlen != nullptr
                  ? nonpad_kv_seqlen[b] - static_cast<std::int64_t>(plan.q_length)
                  : plan.causal_offset;
          const std::int64_t nonpad_length = nonpad_kv_seqlen != nullptr ? nonpad_kv_seqlen[b] : -1;
          const auto [task_kv_start, task_kv_limit] =
              AttentionTileKvRange(plan, q0, rows, causal_offset, nonpad_length);

          const bool single_kv_block =
              task_kv_start < task_kv_limit && task_kv_limit - task_kv_start <= kv_block;
          if (!single_kv_block) {
            std::fill_n(accumulator, rows * plan.v_head_dim, 0.0f);
          }
          std::fill_n(maxima, rows, kNegativeInfinity);
          std::fill_n(denominators, rows, 0.0f);
          std::fill_n(valid, rows, std::uint8_t{0});

          for (std::size_t j0 = task_kv_start; j0 < task_kv_limit; j0 += kv_block) {
            const std::size_t columns = std::min(kv_block, task_kv_limit - j0);
            const auto *k_block =
                PackRows(k_head + j0 * k_stride, columns, plan.head_dim, k_stride, packed_k);
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
            if (use_q8_avx512) {
              AttentionScoreQ8K128D64Float32_AVX512(reinterpret_cast<const float *>(q_block),
                                                    reinterpret_cast<const float *>(k_block),
                                                    plan.scale, scores);
            } else
#endif
              AttentionQkGemm<Codec>(rows, columns, plan.head_dim, plan.scale, q_block, k_block,
                                     scores, dense_rank4, &gemm_scratch);
            const float *v_block;
            if constexpr (std::is_same_v<Codec, Float32Codec>) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
              if (use_mha_direct_value_avx512) {
                v_block = v_head + j0 * plan.v_strides.sequence;
              } else
#endif
                v_block = PackRows(v_head + j0 * plan.v_strides.sequence, columns, plan.v_head_dim,
                                   plan.v_strides.sequence, packed_v);
            } else {
              if (reuse_half_kv) {
                v_block = converted_v_head + j0 * plan.v_head_dim;
              } else {
                LoadRows<Codec>(v_head + j0 * plan.v_strides.sequence, packed_v, columns,
                                plan.v_head_dim, plan.v_strides.sequence);
                v_block = packed_v;
              }
            }

            bool dense_softmax = false;
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
            if (use_dense_softmax_avx2 && single_kv_block &&
                AttentionAllFiniteFloat32_AVX2_FMA(scores, rows * columns)) {
              SoftmaxUnnormalizedFloat32_AVX2_FMA(scores, denominators, rows, columns);
              std::fill_n(valid, rows, std::uint8_t{1});
              dense_softmax = true;
            }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
            if (use_dense_softmax_avx512) {
              AttentionSoftmaxRowsFloat32_AVX512(scores, denominators, rows, columns);
              std::fill_n(valid, rows, std::uint8_t{1});
              dense_softmax = true;
            }
#endif
            for (std::size_t i = 0; i < rows; ++i) {
              if (dense_softmax) {
                continue;
              }
              float *score_row = scores + i * columns;
              const std::size_t query = q0 + i;
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
              if (use_avx2_softmax) {
                std::int64_t bound = static_cast<std::int64_t>(plan.total_kv_length) - 1;
                if (plan.causal) {
                  bound = std::min(bound, WindowCenter(query, causal_offset));
                }
                if (nonpad_length >= 0) {
                  bound = std::min(bound, nonpad_length - 1);
                }
                const std::size_t valid_columns =
                    bound < static_cast<std::int64_t>(j0)
                        ? 0
                        : std::min(columns, static_cast<std::size_t>(bound) - j0 + 1);
                bool any_valid = valid_columns != 0;
                const std::ptrdiff_t mask_offset =
                    mask_base + static_cast<std::ptrdiff_t>(query) * plan.mask_strides.q +
                    static_cast<std::ptrdiff_t>(j0);
                if (any_valid && plan.mask_kind == AttentionMaskKind::kBoolean) {
                  any_valid = AttentionApplyBooleanMaskFloat32_AVX2_FMA(
                      score_row, mask_bool + mask_offset, valid_columns);
                } else if (any_valid && plan.mask_kind == AttentionMaskKind::kAdditive) {
                  any_valid = AttentionApplyAdditiveMaskFloat32_AVX2_FMA(
                      score_row, mask_float + mask_offset, valid_columns);
                }
                if (!any_valid) {
                  std::fill_n(score_row, columns, 0.0f);
                  continue;
                }
                std::fill(score_row + valid_columns, score_row + columns, kNegativeInfinity);
                const AttentionSoftmaxBlockResultAVX2 result =
                    AttentionSoftmaxBlockFloat32_AVX2_FMA(score_row, columns, maxima[i],
                                                          denominators[i]);
                maxima[i] = result.maximum;
                valid[i] = 1;
                if (!single_kv_block && result.correction != 1.0f) {
                  AttentionScaleFloat32_AVX2_FMA(accumulator + i * plan.v_head_dim,
                                                 result.correction, plan.v_head_dim);
                }
                continue;
              }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
              if (use_bounded_avx512) {
                std::int64_t bound = static_cast<std::int64_t>(plan.total_kv_length) - 1;
                if (plan.causal) {
                  bound = std::min(bound, WindowCenter(query, causal_offset));
                }
                if (nonpad_length >= 0) {
                  bound = std::min(bound, nonpad_length - 1);
                }
                const std::size_t valid_columns =
                    bound < static_cast<std::int64_t>(j0)
                        ? 0
                        : std::min(columns, static_cast<std::size_t>(bound) - j0 + 1);
                if (valid_columns == 0) {
                  std::fill_n(score_row, columns, 0.0f);
                  continue;
                }
                std::fill(score_row + valid_columns, score_row + columns, kNegativeInfinity);
                const AttentionSoftmaxBlockResult result = AttentionSoftmaxBlockFloat32_AVX512(
                    score_row, columns, maxima[i], denominators[i]);
                maxima[i] = result.maximum;
                valid[i] = 1;
                if (!single_kv_block) {
                  float *accumulator_row = accumulator + i * plan.v_head_dim;
                  for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                    accumulator_row[d] *= result.correction;
                  }
                }
                continue;
              }
#endif
              const std::ptrdiff_t mask_row =
                  mask_base + static_cast<std::ptrdiff_t>(query) * plan.mask_strides.q;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
              if (use_masked_avx512 && nonpad_kv_seqlen == nullptr) {
                bool any_valid = false;
                if (plan.mask_kind == AttentionMaskKind::kBoolean) {
                  any_valid = AttentionApplyBooleanMaskFloat32_AVX512(
                      score_row, mask_bool + mask_row + static_cast<std::ptrdiff_t>(j0), columns);
                } else {
                  any_valid = AttentionApplyAdditiveMaskFloat32_AVX512(
                      score_row, mask_float + mask_row + static_cast<std::ptrdiff_t>(j0), columns);
                }
                if (!any_valid) {
                  std::fill_n(score_row, columns, 0.0f);
                  continue;
                }
                const AttentionSoftmaxBlockResult result = AttentionSoftmaxBlockFloat32_AVX512(
                    score_row, columns, maxima[i], denominators[i]);
                maxima[i] = result.maximum;
                valid[i] = 1;
                if (!single_kv_block) {
                  float *accumulator_row = accumulator + i * plan.v_head_dim;
                  for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                    accumulator_row[d] *= result.correction;
                  }
                }
                continue;
              }
#endif
              float block_max = kNegativeInfinity;
              for (std::size_t jj = 0; jj < columns; ++jj) {
                const std::size_t j = j0 + jj;
                const std::int64_t window_center = WindowCenter(query, causal_offset);
                bool allowed = (!plan.causal || static_cast<std::int64_t>(j) <= window_center) &&
                               (nonpad_length < 0 || static_cast<std::int64_t>(j) < nonpad_length);
                if (allowed) {
                  if (plan.left_window_size >= 0 &&
                      static_cast<std::int64_t>(j) <
                          SaturatingAdd(window_center, -plan.left_window_size)) {
                    allowed = false;
                  }
                  if (plan.right_window_size >= 0 &&
                      static_cast<std::int64_t>(j) >
                          SaturatingAdd(window_center, plan.right_window_size)) {
                    allowed = false;
                  }
                }
                float additive_bias = 0.0f;
                if (plan.mask_kind == AttentionMaskKind::kBoolean) {
                  const std::ptrdiff_t index =
                      mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
                  allowed = allowed && mask_bool[index] != 0;
                } else if (plan.mask_kind == AttentionMaskKind::kAdditive) {
                  const std::ptrdiff_t index =
                      mask_row + static_cast<std::ptrdiff_t>(j) * plan.mask_strides.kv;
                  additive_bias = mask_float[index];
                }
                if (plan.finite_causal_mask && static_cast<std::int64_t>(j) > window_center) {
                  additive_bias += std::numeric_limits<float>::lowest();
                }
                valid[i] |= static_cast<std::uint8_t>(allowed && !IsMaskFilterValue(additive_bias));
                float score = score_row[jj];
                if (plan.softcap != 0.0f) {
                  score = plan.softcap * std::tanh(score / plan.softcap);
                }
                score = allowed ? score + additive_bias : kNegativeInfinity;
                score_row[jj] = score;
                block_max = std::max(block_max, score);
              }

              const float new_max = std::max(maxima[i], block_max);
              const float correction =
                  new_max == kNegativeInfinity
                      ? 0.0f
                      : (maxima[i] == kNegativeInfinity ? 0.0f : std::exp(maxima[i] - new_max));
              denominators[i] *= correction;
              if (!single_kv_block) {
                float *accumulator_row = accumulator + i * plan.v_head_dim;
                for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                  accumulator_row[d] *= correction;
                }
              }
              if (new_max == kNegativeInfinity) {
                std::fill_n(score_row, columns, 0.0f);
              } else {
                for (std::size_t jj = 0; jj < columns; ++jj) {
                  score_row[jj] -= new_max;
                }
                AttentionExp(score_row, columns);
                for (std::size_t jj = 0; jj < columns; ++jj) {
                  denominators[i] += score_row[jj];
                }
              }
              maxima[i] = new_max;
            }

            if (single_kv_block) {
              float *destination;
              std::size_t destination_stride = plan.v_head_dim;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
              const bool use_avx512_strided_value =
                  use_dense_softmax_avx512 && rows == 128 && plan.v_head_dim == 64;
#endif
              if constexpr (std::is_same_v<Codec, Float32Codec>) {
                destination = y_block;
                bool direct_output = UseAvx2AttentionValueGemm(rows, plan.v_head_dim, columns);
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                direct_output =
                    direct_output || use_avx512_strided_value || use_mha_direct_value_avx512;
#endif
                if (direct_output) {
                  destination_stride = output_sequence_stride;
                } else if (plan.y_strides.sequence !=
                           static_cast<std::ptrdiff_t>(plan.v_head_dim)) {
                  destination = output;
                }
              } else {
                destination = output;
              }
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
              if (use_mha_direct_value_avx512) {
                for (std::size_t row = 0; row < rows; row += kGemmAVX512MR) {
                  GemmMicroTile_AVX512_F32(
                      std::min(kGemmAVX512MR, rows - row), plan.v_head_dim, columns, 1.0f, 0.0f,
                      v_block,
                      ToSize(plan.v_strides.sequence, "V sequence stride must be non-negative."),
                      nullptr, 0, destination + row * destination_stride, destination_stride, 0,
                      GemmAccumMode::kInitZero, scores + row * columns);
                }
              } else if (use_q8_avx512) {
                AttentionProbabilityValueQ8K128D64Float32_AVX512(scores, v_block, destination,
                                                                 destination_stride);
              } else if (use_avx512_strided_value) {
                for (std::size_t row = 0; row < rows; row += 8) {
                  AttentionProbabilityValueQ8K128D64Float32_AVX512(
                      scores + row * columns, v_block, destination + row * destination_stride,
                      destination_stride);
                }
              } else
#endif
                AttentionValueGemm(rows, plan.v_head_dim, columns, scores, v_block, nullptr,
                                   destination, destination_stride, dense_rank4, &gemm_scratch);
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
              if (use_dense_softmax_avx512) {
                AttentionNormalizeRowsFloat32_AVX512(destination, denominators, rows,
                                                     plan.v_head_dim, destination_stride);
              } else
#endif
                for (std::size_t i = 0; i < rows; ++i) {
                  const float scale =
                      valid[i] && denominators[i] != 0.0f ? 1.0f / denominators[i] : 0.0f;
                  float *output_row = destination + i * destination_stride;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                  if (use_bounded_avx512) {
                    AttentionScaleFloat32_AVX512(output_row, scale, plan.v_head_dim);
                    continue;
                  }
#endif
                  for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                    output_row[d] *= scale;
                  }
                }
              if constexpr (std::is_same_v<Codec, Float32Codec>) {
                if (destination == y_block) {
                  break;
                }
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                if (simd == SimdLevel::kAVX512) {
                  AttentionScatterRowsFloat32_AVX512(destination, y_block, rows, plan.v_head_dim,
                                                     plan.y_strides.sequence);
                  break;
                }
#endif
              }
              for (std::size_t i = 0; i < rows; ++i) {
                auto *y_row = y_block + i * plan.y_strides.sequence;
                const float *output_row = destination + i * plan.v_head_dim;
                if constexpr (std::is_same_v<Codec, Float32Codec>) {
                  std::copy_n(output_row, plan.v_head_dim, y_row);
                } else if constexpr (std::is_same_v<Codec, Float16Codec>) {
                  detail::ConvertFloat32ToFloat16(output_row, y_row, plan.v_head_dim);
                } else {
                  detail::ConvertFloat32ToBFloat16(output_row, y_row, plan.v_head_dim);
                }
              }
              break;
            }

            // Fuse the running sum into GEMM while keeping its bias and output disjoint.
            AttentionValueGemm(rows, plan.v_head_dim, columns, scores, v_block, accumulator,
                               product, plan.v_head_dim, dense_rank4, &gemm_scratch);
            std::swap(accumulator, product);
          }

          if (single_kv_block) {
            continue;
          }
          for (std::size_t i = 0; i < rows; ++i) {
            auto *y_row = y_block + i * plan.y_strides.sequence;
            const float scale = valid[i] && denominators[i] != 0.0f ? 1.0f / denominators[i] : 0.0f;
            float *accumulator_row = accumulator + i * plan.v_head_dim;
            if constexpr (std::is_same_v<Codec, Float32Codec>) {
              for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                y_row[d] = accumulator_row[d] * scale;
              }
            } else if constexpr (std::is_same_v<Codec, Float16Codec>) {
              for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                accumulator_row[d] *= scale;
              }
              detail::ConvertFloat32ToFloat16(accumulator_row, y_row, plan.v_head_dim);
            } else {
              for (std::size_t d = 0; d < plan.v_head_dim; ++d) {
                accumulator_row[d] *= scale;
              }
              detail::ConvertFloat32ToBFloat16(accumulator_row, y_row, plan.v_head_dim);
            }
          }
        }
      });
}

} // namespace

std::size_t AttentionPeakMemoryBytes(const AttentionPlan &plan) {
  const auto add = [](std::size_t a, std::size_t b) {
    return CheckedAdd(a, b, "AttentionPeakMemoryBytes", "peak memory size");
  };
  const auto mul = [](std::size_t a, std::size_t b) {
    return CheckedMultiply(a, b, "AttentionPeakMemoryBytes", "peak memory size");
  };
  const auto tensor = [&](std::size_t heads, std::size_t length, std::size_t width) {
    return mul(mul(mul(plan.batch, heads), length), width);
  };
  const std::size_t row_bytes =
      mul(plan.total_kv_length, sizeof(float) * (plan.has_qk_matmul_output ? 2 : 1) +
                                    (plan.softmax_fp64 ? sizeof(double) : 0));
  if (plan.has_qk_matmul_output || plan.softmax_fp64) {
    const std::size_t scores = tensor(plan.q_num_heads, plan.q_length, plan.total_kv_length);
    std::size_t elements = add(tensor(plan.q_num_heads, plan.q_length, plan.head_dim),
                               tensor(plan.q_num_heads, plan.q_length, plan.v_head_dim));
    elements = add(elements, tensor(plan.kv_num_heads, plan.total_kv_length,
                                    add(plan.head_dim, plan.v_head_dim)));
    // The half adapter materializes FP32 Q/K/V/Y/cache and QK conversion buffers.
    elements = add(elements, scores);
    if (!plan.has_qk_matmul_output) {
      // FP64 softmax creates an internal QK tensor even without a declared output.
      elements = add(elements, scores);
    }
    return add(mul(elements, sizeof(float)), row_bytes);
  }
  if (plan.batch == 0 || plan.q_length == 0 || plan.v_head_dim == 0 || plan.total_kv_length == 0) {
    return plan.has_present_output ? row_bytes : 0;
  }

  // Metadata-only plans do not establish head-sink absence for one-key inputs.
  const std::size_t br =
      UseAvx2LongCausalGqaTiles(plan) ? kLongCausalGqaQueryBlock : AttentionQueryBlock(plan);
  const std::size_t bc = AttentionKvBlock(plan);
  const std::size_t conversion = AttentionConversionKvBlock(plan);
  const std::size_t widths = add(plan.head_dim, plan.v_head_dim);
  // Cover row-streaming conversions and tiled packing/output buffers together:
  // dispatch can depend on ISA and tensor values, neither available to profiling.
  std::size_t elements = add(mul(br, bc), mul(conversion, widths));
  elements = add(elements, mul(br, add(plan.head_dim, mul(3, plan.v_head_dim))));
  elements = add(elements, add(mul(bc, widths), add(plan.head_dim, plan.v_head_dim)));
  elements = add(elements, mul(2, br));

  // Nested GEMMs are serial but retain packed A/B and a padded column micro-panel.
  // Use the GEMM blocking selector rather than assuming a particular CPU's padding.
  std::size_t padding = 0;
  for (std::size_t lanes : {std::size_t{1}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
    const auto blocking = detail::SelectGemmBlocking(sizeof(float), lanes, 16);
    padding = std::max(padding, blocking.nc);
  }
  elements = add(elements, mul(add(add(br, bc), padding), plan.head_dim));
  elements = add(elements, mul(add(add(br, plan.v_head_dim), padding), bc));
  const std::size_t per_worker = add(mul(elements, sizeof(float)), br);
  const std::size_t rows = tensor(plan.q_num_heads, plan.q_length, 1);
  std::size_t bytes = mul(std::min(rows, kMaximumAttentionParticipants), per_worker);
  const std::size_t shared_k = tensor(plan.kv_num_heads, plan.kv_length, plan.head_dim);
  const std::size_t shared_v = tensor(plan.kv_num_heads, plan.kv_length, plan.v_head_dim);
  if (plan.group_size > 1 && shared_k <= kMaximumSharedKvElements &&
      shared_v <= kMaximumSharedKvElements) {
    bytes = add(bytes, add(mul(shared_k, sizeof(std::uint16_t)), mul(shared_v, sizeof(float))));
  }
  // Present outputs can still take the materialized fallback.
  return std::max(bytes, plan.has_present_output ? row_bytes : 0);
}

void ComputeAttentionFloat32Streaming(const AttentionPlan &plan, const float *q, const float *k,
                                      const float *v, const void *mask, float *y,
                                      const float *past_k, const float *past_v,
                                      const std::int64_t *nonpad_kv_seqlen,
                                      AttentionExecutionInfo *execution_info) {
  if (plan.total_kv_length == 1 && plan.head_sink == nullptr) {
    RecordExecution(plan, AttentionExecutionPath::kSingleKey, false, execution_info);
    ComputeAttentionSingleKey<Float32Codec>(plan, v, mask, y, past_v, nonpad_kv_seqlen);
    return;
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  static const SimdLevel simd = DetectSimdLevel();
  const bool use_specialized_avx512 =
      simd == SimdLevel::kAVX512 && plan.layout == AttentionLayout::kRank3 && plan.batch > 0 &&
      plan.q_num_heads > 0 && plan.q_num_heads == plan.kv_num_heads && plan.q_length == 8 &&
      plan.kv_length == 257 && plan.total_kv_length == 257 && plan.past_length == 0 &&
      plan.head_dim == 128 && plan.v_head_dim == 128 && !plan.causal && plan.head_sink == nullptr &&
      plan.mask_kind == AttentionMaskKind::kNone && plan.softcap == 0.0f &&
      plan.left_window_size < 0 && plan.right_window_size < 0 && !plan.finite_causal_mask &&
      !plan.softmax_fp64 && !plan.has_present_output && !plan.has_qk_matmul_output &&
      nonpad_kv_seqlen == nullptr && std::isfinite(plan.scale);
  if (use_specialized_avx512) {
    RecordExecution(plan, AttentionExecutionPath::kTiled, false, execution_info);
    if (execution_info != nullptr) {
      execution_info->tile_packing = false;
    }
    const std::size_t query_blocks = plan.q_length / 8;
    const std::size_t total_tasks = plan.batch * plan.q_num_heads * query_blocks;
    const auto compute_tasks = [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t task = begin; task < end; ++task) {
        const std::size_t index = static_cast<std::size_t>(task);
        const std::size_t batch = index / (plan.q_num_heads * query_blocks);
        const std::size_t head = index / query_blocks % plan.q_num_heads;
        const std::size_t query_block = index % query_blocks;
        const float *q_block = q + batch * plan.q_strides.batch + head * plan.q_strides.head +
                               query_block * 8 * plan.q_strides.sequence;
        const float *k_head = k + batch * plan.k_strides.batch + head * plan.k_strides.head;
        const float *v_head = v + batch * plan.v_strides.batch + head * plan.v_strides.head;
        float *y_block = y + batch * plan.y_strides.batch + head * plan.y_strides.head +
                         query_block * 8 * plan.y_strides.sequence;
        AttentionQ8BlockK257D128Float32_AVX512(
            q_block, plan.q_strides.sequence, k_head, plan.k_strides.sequence, v_head,
            plan.v_strides.sequence, plan.scale, y_block, plan.y_strides.sequence);
      }
    };
    if (ExecutionThreadCount() > 1 && !ExecutionInParallelRegion()) {
      ExecuteRanges(static_cast<std::int64_t>(total_tasks),
                    ExecutionSchedule{1, 1, static_cast<std::int64_t>(total_tasks),
                                      static_cast<std::int64_t>(total_tasks)},
                    compute_tasks);
    } else {
      compute_tasks(0, static_cast<std::int64_t>(total_tasks));
    }
    return;
  }
#endif
  const bool short_tiles =
      UseAvx2ShortAttentionTiles<Float32Codec>(plan, v, mask, nonpad_kv_seqlen);
  bool use_tiled = plan.head_sink == nullptr && plan.past_length == 0 &&
                   plan.q_length >= (short_tiles ? 8 : 16) && plan.total_kv_length != 0;
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  use_tiled =
      use_tiled ||
      (plan.head_sink == nullptr && plan.past_length == 0 && plan.q_length == 8 &&
       plan.total_kv_length == 128 && plan.head_dim == 64 && plan.v_head_dim == 64 &&
       !plan.causal && plan.mask_kind == AttentionMaskKind::kNone && plan.left_window_size < 0 &&
       plan.right_window_size < 0 && plan.softcap == 0.0f && simd == SimdLevel::kAVX512);
#endif
  if (use_tiled) {
    RecordExecution(plan, AttentionExecutionPath::kTiled, false, execution_info);
    ComputeAttentionTiled<Float32Codec>(plan, q, k, v, mask, y, nonpad_kv_seqlen, execution_info);
    return;
  }
  RecordExecution(plan, AttentionExecutionPath::kStreaming, false, execution_info);
  ComputeAttentionStreamingGeneric<Float32Codec>(plan, q, k, v, mask, y, past_k, past_v,
                                                 nonpad_kv_seqlen);
}

void ComputeAttentionFloat16Streaming(const AttentionPlan &plan, const std::uint16_t *q,
                                      const std::uint16_t *k, const std::uint16_t *v,
                                      const void *mask, std::uint16_t *y,
                                      const std::uint16_t *past_k, const std::uint16_t *past_v,
                                      const std::int64_t *nonpad_kv_seqlen,
                                      AttentionExecutionInfo *execution_info) {
  if (plan.total_kv_length == 1 && plan.head_sink == nullptr) {
    RecordExecution(plan, AttentionExecutionPath::kSingleKey, false, execution_info);
    ComputeAttentionSingleKey<Float16Codec>(plan, v, mask, y, past_v, nonpad_kv_seqlen);
    return;
  }
  const bool short_tiles =
      UseAvx2ShortAttentionTiles<Float16Codec>(plan, v, mask, nonpad_kv_seqlen);
  bool use_tiled = plan.head_sink == nullptr && plan.past_length == 0 &&
                   plan.q_length >= (short_tiles ? 8 : 16) && plan.total_kv_length != 0;
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2_short = DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma();
  const bool aligned_short =
      plan.q_length == 16 && plan.head_dim % 8 == 0 && plan.v_head_dim % 8 == 0;
  use_tiled = use_tiled && !(aligned_short && use_avx2_short && !short_tiles);
#endif
  if (use_tiled) {
    RecordExecution(plan, AttentionExecutionPath::kTiled, true, execution_info);
    ComputeAttentionTiled<Float16Codec>(plan, q, k, v, mask, y, nonpad_kv_seqlen, execution_info);
    return;
  }
  RecordExecution(plan, AttentionExecutionPath::kStreaming, true, execution_info);
  ComputeAttentionStreamingGeneric<Float16Codec>(plan, q, k, v, mask, y, past_k, past_v,
                                                 nonpad_kv_seqlen);
}

void ComputeAttentionBFloat16Streaming(const AttentionPlan &plan, const std::uint16_t *q,
                                       const std::uint16_t *k, const std::uint16_t *v,
                                       const void *mask, std::uint16_t *y,
                                       const std::uint16_t *past_k, const std::uint16_t *past_v,
                                       const std::int64_t *nonpad_kv_seqlen,
                                       AttentionExecutionInfo *execution_info) {
  if (plan.total_kv_length == 1 && plan.head_sink == nullptr) {
    RecordExecution(plan, AttentionExecutionPath::kSingleKey, false, execution_info);
    ComputeAttentionSingleKey<BFloat16Codec>(plan, v, mask, y, past_v, nonpad_kv_seqlen);
    return;
  }
  bool use_tiled = plan.head_sink == nullptr && plan.past_length == 0 && plan.q_length >= 16 &&
                   plan.total_kv_length != 0;
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool use_avx2_short = DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma();
  const bool aligned_short =
      plan.q_length == 16 && plan.head_dim % 8 == 0 && plan.v_head_dim % 8 == 0;
  use_tiled = use_tiled && !(aligned_short && use_avx2_short);
#endif
  if (use_tiled) {
    RecordExecution(plan, AttentionExecutionPath::kTiled, true, execution_info);
    ComputeAttentionTiled<BFloat16Codec>(plan, q, k, v, mask, y, nonpad_kv_seqlen, execution_info);
    return;
  }
  RecordExecution(plan, AttentionExecutionPath::kStreaming, true, execution_info);
  ComputeAttentionStreamingGeneric<BFloat16Codec>(plan, q, k, v, mask, y, past_k, past_v,
                                                  nonpad_kv_seqlen);
}

namespace {

bool AttentionValuesWithin(const float *values, std::size_t count, float bound) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
  static const bool avx2 = DetectSimdLevel() >= SimdLevel::kAVX2 && CpuSupportsFma();
  if (avx2) {
    return AttentionAllFiniteAndBoundedFloat32_AVX2_FMA(values, count, bound);
  }
#endif
  for (std::size_t index = 0; index < count; ++index) {
    if (!(std::abs(values[index]) <= bound)) {
      return false;
    }
  }
  return true;
}

bool CanStreamWithPresent(const AttentionPlan &plan, const float *q, const float *k, const float *v,
                          const float *past_k, const float *past_v) {
  // Keep the materialized semantics for exceptional scores and values. The tiled
  // product can multiply a masked value by zero and accumulates before normalization.
  if (plan.mask_kind == AttentionMaskKind::kAdditive || plan.finite_causal_mask ||
      plan.head_sink != nullptr || plan.softcap != 0.0f || !std::isfinite(plan.scale) ||
      plan.head_dim == 0 || plan.batch == 0 || plan.q_length == 0 || plan.v_head_dim == 0 ||
      plan.total_kv_length == 0) {
    return false;
  }
  constexpr double limit = std::numeric_limits<float>::max() / 2.0;
  const float qk_bound = static_cast<float>(std::sqrt(
      limit / (plan.head_dim * std::max(1.0, std::abs(static_cast<double>(plan.scale))))));
  const float value_bound = static_cast<float>(limit / plan.total_kv_length);
  const std::size_t kv_heads = plan.batch * plan.kv_num_heads;
  const std::size_t current_rows = kv_heads * plan.kv_length;
  const std::size_t past_rows = kv_heads * plan.past_length;
  return AttentionValuesWithin(q, plan.batch * plan.q_num_heads * plan.q_length * plan.head_dim,
                               qk_bound) &&
         AttentionValuesWithin(k, current_rows * plan.head_dim, qk_bound) &&
         AttentionValuesWithin(v, current_rows * plan.v_head_dim, value_bound) &&
         AttentionValuesWithin(past_k, past_rows * plan.head_dim, qk_bound) &&
         AttentionValuesWithin(past_v, past_rows * plan.v_head_dim, value_bound);
}

} // namespace

bool AttentionValuesWithinFloat32(const float *values, std::size_t count, float bound) {
  return AttentionValuesWithin(values, count, std::min(bound, std::numeric_limits<float>::max()));
}

void ComputeAttentionFloat32(const AttentionPlan &plan, const float *q, const float *k,
                             const float *v, const void *mask, float *y, const float *past_k,
                             const float *past_v, const std::int64_t *nonpad_kv_seqlen,
                             float *qk_matmul_output, AttentionExecutionInfo *execution_info) {
  // Present K/V only concatenate input tensors; they do not depend on the scores.
  const bool can_stream =
      qk_matmul_output == nullptr && !plan.has_qk_matmul_output && !plan.softmax_fp64 &&
      (!plan.has_present_output || CanStreamWithPresent(plan, q, k, v, past_k, past_v));
  if (can_stream) {
    ComputeAttentionFloat32Streaming(plan, q, k, v, mask, y, past_k, past_v, nonpad_kv_seqlen,
                                     execution_info);
    return;
  }
  ComputeAttentionFloat32Materialized(plan, q, k, v, mask, y, past_k, past_v, nonpad_kv_seqlen,
                                      qk_matmul_output, execution_info);
}

} // namespace ml_cpu_compute
