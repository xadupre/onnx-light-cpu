// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"

#include <map>

namespace onnx_light_cpu {
namespace {

namespace schema_ns = ONNX_LIGHT_NAMESPACE::core::schema;
using schema_ns::AttributeParam;
using schema_ns::AttributeType;
using schema_ns::LightOpSchema;
using schema_ns::SchemaBuilder;
using schema_ns::TensorType;

LightOpSchema MakeGeluSchema() {
  return LightOpSchema(
      "Gelu", kMicrosoftDomain, 1,
      "ONNX Runtime contrib Gelu: Y = 0.5 * X * (1 + erf(X / sqrt(2))). No attributes.",
      {{"X", "Input tensor of any rank.", "T"}},
      {{"Y", "Output with the same shape and type as X.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kDouble, TensorType::kFloat16, TensorType::kBfloat16},
        "Floating-point tensors."}},
      {}, false, true);
}

LightOpSchema MakeRotaryEmbeddingSchema() {
  return LightOpSchema(
      "RotaryEmbedding", kMicrosoftDomain, 1,
      "Rotates the first rotary_embedding_dim values of each head using the indexed cosine and "
      "sine caches. Supports scalar start offsets or per-token position ids; packed batching and "
      "dynamic cache extension are not supported.",
      {{"input", "Rank-3 (batch, sequence, hidden) or rank-4 (batch, heads, sequence, head).", "T"},
       {"position_ids", "INT64 scalar offset or (batch, sequence) positions.", "M"},
       {"cos_cache", "Rank-2 cosine table with rotary dimension / 2 or head size / 2 columns.",
        "T"},
       {"sin_cache", "Matching sine table.", "T"}},
      {{"output", "Rotated tensor with input shape and type.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching input and cache types."},
       {"M", {TensorType::kInt64}, "Position indices."}},
      {AttributeParam{"num_heads", "Head count for rank-3 input.", AttributeType::INT, false,
                      int64_t{0}},
       AttributeParam{"rotary_embedding_dim", "Zero rotates the full head.", AttributeType::INT,
                      false, int64_t{0}},
       AttributeParam{"interleaved", "Interleaved layout if 1.", AttributeType::INT, false,
                      int64_t{0}},
       AttributeParam{"scale", "Used only by upstream dynamic cache extension.",
                      AttributeType::FLOAT, false, 1.0f},
       AttributeParam{"is_packed_batching", "Only 0 is supported.", AttributeType::INT, false,
                      int64_t{0}}},
      false, true);
}

LightOpSchema MakeCDistSchema() {
  return LightOpSchema(
      "CDist", kMicrosoftDomain, 1,
      "Computes the pairwise Euclidean or squared Euclidean distances between the rows of two "
      "rank-2 tensors.",
      {{"A", "A rank-2 tensor with shape (M, N).", "T"},
       {"B", "A rank-2 tensor with shape (K, N).", "T"}},
      {{"C", "The pairwise distances with shape (M, K).", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kDouble},
        "Constrain inputs and output to float or double tensors."}},
      {AttributeParam{"metric", "Distance metric: sqeuclidean or euclidean.", AttributeType::STRING,
                      false, std::string("sqeuclidean")}},
      false, true);
}

LightOpSchema MakeFusedMatMulSchema() {
  return LightOpSchema(
      "FusedMatMul", kMicrosoftDomain, 1,
      "Computes alpha * op(A) @ op(B) with MatMul broadcasting, where op swaps the last two axes "
      "when transA or transB is set.",
      {{"A", "N-dimensional matrix A.", "T"}, {"B", "N-dimensional matrix B.", "T"}},
      {{"Y", "Matrix multiply results.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kDouble, TensorType::kFloat16, TensorType::kBfloat16},
        "Constrain inputs and output to floating-point tensors."}},
      {AttributeParam{"alpha", "Scalar multiplier for the product.", AttributeType::FLOAT, false,
                      1.0f},
       AttributeParam{"transA", "Whether A is transposed on its last two axes.", AttributeType::INT,
                      false, int64_t{0}},
       AttributeParam{"transB", "Whether B is transposed on its last two axes.", AttributeType::INT,
                      false, int64_t{0}},
       AttributeParam{"transBatchA", "Whether A batch axes are transposed (unsupported on CPU).",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"transBatchB", "Whether B batch axes are transposed (unsupported on CPU).",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
}

LightOpSchema MakeCausalConvWithStateSchema() {
  LightOpSchema schema(
      "CausalConvWithState", kMicrosoftDomain, 1,
      "Stateful causal 1D depthwise convolution. Supports dilation, optional SiLU/Swish, "
      "channels-first or sequence-major channels-last layout, and unwindowed recurrent state.",
      {{"input", "(B, C, L), or (B, L, d_1, ...) when channels_last=1.", "T"},
       {"weight", "(C, 1, K) depthwise weights.", "T"},
       {"bias", "Optional (C) bias.", "T"},
       {"past_state", "Optional previous state, same shape as present_state.", "T"}},
      {{"output", "Same shape and type as input.", "T"},
       {"present_state",
        "(B, C, (K-1)*dilation), or (B, (K-1)*dilation, d_1, ...) when channels_last=1.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching floating-point inputs and outputs."}},
      {AttributeParam{"activation", "none, silu or swish.", AttributeType::STRING, false,
                      std::string("none")},
       AttributeParam{"ndim", "Only 1 is supported on CPU.", AttributeType::INT, false, int64_t{1}},
       AttributeParam{"dilation", "Positive spacing between kernel taps.", AttributeType::INT,
                      false, int64_t{1}},
       AttributeParam{"channels_last", "Sequence-major layout when 1.", AttributeType::INT, false,
                      int64_t{0}},
       AttributeParam{"state_window", "Only unwindowed state (0) is supported on CPU.",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
  schema.set_min_output(2);
  schema.set_max_output(2);
  return schema;
}

LightOpSchema MakeBiasGeluSchema() {
  return LightOpSchema(
      "BiasGelu", kMicrosoftDomain, 1,
      "Adds a rank-1 bias to the last input dimension and applies the exact Gaussian Error "
      "Linear Unit.",
      {{"A", "The input tensor.", "T"},
       {"B", "The rank-1 bias whose length matches the last dimension of A.", "T"}},
      {{"C", "The output tensor, with the same shape and type as A.", "T"}},
      {{"T",
        {TensorType::kFloat16, TensorType::kFloat, TensorType::kDouble, TensorType::kBfloat16},
        "Constrain inputs and output to floating-point tensors."}},
      false, true);
}

LightOpSchema MakeSkipSimplifiedLayerNormalizationSchema() {
  LightOpSchema schema(
      "SkipSimplifiedLayerNormalization", kMicrosoftDomain, 1,
      "Adds input, skip, and optional bias, then applies last-axis RMS normalization and gamma "
      "scaling. Supports rank-2 and rank-3 inputs with matching FLOAT, FLOAT16, or BFLOAT16 types. "
      "For rank-3 input, skip may also omit the batch dimension or have batch size one. "
      "Arithmetic uses FLOAT without narrowing the residual before normalization. "
      "Optional FLOAT statistics contain zero mean and the inverse RMS in slots 1 and 2. "
      "Optional output slot 3 contains the residual sum in the input type.",
      {{"input", "Input tensor with shape (S, H) or (B, S, H), with 0 < H <= INT_MAX.", "T"},
       {"skip", "Residual tensor matching input, or (S, H)/(1, S, H) for rank-3 input.", "T"},
       {"gamma", "Rank-1 scale tensor with length H.", "T"},
       {"bias", "Optional rank-1 bias tensor with length H.", "T"}},
      {{"output", "Normalized result with the input shape and type.", "T"},
       {"mean", "Optional FLOAT zeros with input shape and final dimension one.", "U"},
       {"inv_std_var", "Optional FLOAT inverse RMS with input shape and final dimension one.", "U"},
       {"input_skip_bias_sum", "Optional residual sum with the input shape and type.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching FLOAT, FLOAT16, or BFLOAT16 tensors."},
       {"U", {TensorType::kFloat}, "FLOAT saved-statistics tensors."}},
      {AttributeParam{"epsilon", "Finite nonnegative value added to the last-axis mean square.",
                      AttributeType::FLOAT, false, 1.0e-12F}},
      false, true);
  schema.set_min_output(1);
  schema.set_max_output(4);
  return schema;
}

LightOpSchema MakeSkipLayerNormalizationSchema() {
  LightOpSchema schema(
      "SkipLayerNormalization", kMicrosoftDomain, 1,
      "Adds input, skip, and optional bias, then applies last-axis layer normalization, gamma "
      "scaling, and optional beta. Supports rank-2 and rank-3 inputs with matching FLOAT, "
      "FLOAT16, or BFLOAT16 types. For rank-3 input, skip may omit the batch dimension or have "
      "batch size one. Optional FLOAT statistics contain the mean and inverse standard "
      "deviation. Optional output slot 3 contains the residual sum in the input type.",
      {{"input", "Input tensor with shape (S, H) or (B, S, H), with 0 < H <= INT_MAX.", "T"},
       {"skip", "Residual tensor matching input, or (S, H)/(1, S, H) for rank-3 input.", "T"},
       {"gamma", "Rank-1 scale tensor with length H.", "T"},
       {"beta", "Optional rank-1 shift tensor with length H.", "T"},
       {"bias", "Optional rank-1 bias added to the residual, with length H.", "T"}},
      {{"output", "Normalized result with the input shape and type.", "T"},
       {"mean", "Optional FLOAT mean with input shape and final dimension one.", "U"},
       {"inv_std_var",
        "Optional FLOAT inverse standard deviation with input shape and final dimension one.", "U"},
       {"input_skip_bias_sum", "Optional residual sum with the input shape and type.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching FLOAT, FLOAT16, or BFLOAT16 tensors."},
       {"U", {TensorType::kFloat}, "FLOAT saved-statistics tensors."}},
      {AttributeParam{"epsilon", "Finite nonnegative value added to the last-axis variance.",
                      AttributeType::FLOAT, false, 1.0e-12F}},
      false, true);
  schema.set_min_output(1);
  schema.set_max_output(4);
  return schema;
}

LightOpSchema MakeAttentionSchema() {
  LightOpSchema schema(
      "Attention", kMicrosoftDomain, 1,
      "ONNX Runtime fused self-attention (bert_defs.cc Attention v1). This CPU subset supports "
      "FLOAT only: QKV = input @ weights + optional bias, softmax(scale*QK^T + masks + "
      "attention_bias) @ V. Q and K widths match; unequal V width is supported without cache. "
      "Shared buffers, active rotary modes, and packed 3*B+2 masks are unsupported; zero-valued "
      "rotary attributes are accepted.",
      {{"input", "(B,S,I), I>0; empty B/S are supported.", "T"},
       {"weights", "(I,Q+K+V), positive Q/K/V widths divisible by num_heads.", "T"},
       {"bias", "Optional (Q+K+V) projection bias.", "T"},
       {"mask_index",
        "Optional int32 exclusive ends (B), ends then starts (2B), binary (B,T)/(B,S,T), "
        "or (B,1,M,M), M>=T, selecting rows P:P+S, unidirectional=0. T=P+S. "
        "Lengths satisfy 0<=start<=end<=T; positive raw values are unmasked.",
        "M"},
       {"past", "Optional (2,B,N,P,H); requires present and equal Q/K/V widths.", "T"},
       {"attention_bias", "Optional additive (1 or B,1 or N,S,T).", "T"},
       {"past_sequence_length", "Unsupported shared-buffer input; must be omitted.", "M"}},
      {{"output", "(B,S,V).", "T"},
       {"present", "Optional (2,B,N,P+S,H), equal Q/K/V widths; past may be omitted.", "T"}},
      {{"T", {TensorType::kFloat}, "Matching FLOAT tensors."},
       {"M", {TensorType::kInt32}, "Mask indices."}},
      {AttributeParam{"num_heads", "Positive head count.", AttributeType::INT, true},
       AttributeParam{"unidirectional", "0 or 1; causal mask uses lowest FLOAT and P+query offset.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"qkv_hidden_sizes", "Optional [Q,K,V], Q=K, sum equals weights width.",
                      AttributeType::INTS, false},
       AttributeParam{"scale", "Finite scale; default 1/sqrt(H).", AttributeType::FLOAT, false},
       AttributeParam{"mask_filter_value", "Finite additive mask penalty.", AttributeType::FLOAT,
                      false, -10000.f},
       AttributeParam{"past_present_share_buffer", "Only 0 is supported.", AttributeType::INT,
                      false, int64_t{0}},
       AttributeParam{"do_rotary", "Only 0 is supported.", AttributeType::INT, false, int64_t{0}},
       AttributeParam{"rotary_embedding_dim", "Only 0 is supported.", AttributeType::INT, false,
                      int64_t{0}}},
      false, true);
  schema.set_min_output(1);
  schema.set_max_output(2);
  return schema;
}

LightOpSchema MakeMultiHeadAttentionSchema() {
  LightOpSchema schema(
      "MultiHeadAttention", kMicrosoftDomain, 1,
      "ONNX Runtime multi-head self/cross attention. Rank-5 packed QKV, shared cache buffers and "
      "qk output are not implemented by this CPU provider.",
      {{"query", "(B,S,N*H).", "T"},
       {"key", "(B,L,N*H) or cross-attention (B,N,L,H).", "T"},
       {"value", "(B,L,N*Hv) or cross-attention (B,N,L,Hv).", "T"},
       {"bias", "Optional projection bias (2*N*H+N*Hv); cross-attention uses query bias.", "T"},
       {"key_padding_mask", "Optional int32 lengths (B), or binary mask (B,T)/(B,S,T).", "M"},
       {"attention_bias", "Optional additive (1 or B,1 or N,S,T).", "T"},
       {"past_key", "Optional paired cache (B,N,P,H).", "T"},
       {"past_value", "Optional paired cache (B,N,P,Hv).", "T"},
       {"past_sequence_length", "Unsupported shared-buffer input.", "M"},
       {"cache_indirection", "Unsupported shared-buffer input.", "M"}},
      {{"output", "(B,S,N*Hv).", "T"},
       {"present_key", "Optional (B,N,P+L,H).", "T"},
       {"present_value", "Optional (B,N,P+L,Hv).", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching floating-point tensors."},
       {"M", {TensorType::kInt32}, "Int32 padding mask."}},
      {AttributeParam{"num_heads", "Number of heads.", AttributeType::INT, true},
       AttributeParam{"scale", "Defaults to 1/sqrt(H).", AttributeType::FLOAT, false},
       AttributeParam{"mask_filter_value", "Mask additive penalty.", AttributeType::FLOAT, false,
                      -10000.0f},
       AttributeParam{"unidirectional", "Causal mask flag.", AttributeType::INT, false,
                      int64_t{0}}},
      false, true);
  schema.set_min_output(1);
  schema.set_max_output(3);
  return schema;
}

LightOpSchema MakeGroupQueryAttentionSchema() {
  LightOpSchema schema(
      "GroupQueryAttention", kMicrosoftDomain, 1,
      "Grouped-query attention over rank-3 Q/K/V tensors (or packed QKV in query with empty "
      "key/value inputs), with an optional tensor KV cache and "
      "split-half or interleaved rotary position embedding applied to Q/K at the "
      "position derived from seqlens_k (or an explicit position_ids).",
      {{"query",
        "Query tensor with shape (batch, sequence, num_heads * head_size), or packed QKV "
        "(batch, sequence, (num_heads + 2 * kv_num_heads) * head_size) when key/value are empty. "
        "Each packed row contains three contiguous segments in [Q | K | V] order, with widths "
        "num_heads * head_size, kv_num_heads * head_size, and kv_num_heads * head_size.",
        "T"},
       {"key",
        "Key tensor with shape (batch, sequence, kv_num_heads * head_size), or empty for "
        "packed QKV.",
        "T"},
       {"value",
        "Value tensor with shape (batch, sequence, kv_num_heads * value_head_size), or "
        "empty for packed QKV (where value_head_size equals head_size).",
        "T"},
       {"past_key",
        "Optional KV cache key tensor with shape "
        "(batch, kv_num_heads, past_sequence_length, head_size).",
        "T_CACHE"},
       {"past_value",
        "Optional KV cache value tensor with shape "
        "(batch, kv_num_heads, past_sequence_length, value_head_size).",
        "T_CACHE"},
       {"seqlens_k",
        "INT32 tensor of shape (batch_size,) or (batch_size, 1), containing the total sequence "
        "length minus one for each batch item.",
        "M"},
       {"total_sequence_length", "INT32 scalar total sequence length.", "M"},
       {"cos_cache",
        "Optional rotary cosine cache with shape (max_sequence_length, rotary_dim / 2), where "
        "rotary_dim is positive, even, and <= head_size; required when do_rotary is set.",
        "T"},
       {"sin_cache",
        "Optional rotary sine cache matching cos_cache; only the first rotary_dim coordinates "
        "are rotated, leaving the head suffix unchanged; required when do_rotary is set.",
        "T"},
       {"position_ids",
        "Optional INT64 tensor with shape (batch, sequence) giving the rotary position of the "
        "first token of each batch; only valid when do_rotary is set.",
        "I"},
       {"attention_bias",
        "Optional additive/boolean mask broadcastable to "
        "(batch, num_heads, sequence, total_sequence_length).",
        "T"},
       {"head_sink",
        "Optional tensor with shape (num_heads,) and the query type. Each value is a virtual "
        "softmax logit contributing to normalization without contributing to the value reduction.",
        "T"}},
      {{"output",
        "Output tensor with shape (batch, sequence, num_heads * value_head_size) and query type.",
        "T"},
       {"present_key",
        "Optional present KV cache key tensor with shape "
        "(batch, kv_num_heads, past_sequence_length + sequence, head_size); the concatenation "
        "of past_key with the (rotated) current key.",
        "T_CACHE"},
       {"present_value",
        "Optional present KV cache value tensor with shape "
        "(batch, kv_num_heads, past_sequence_length + sequence, value_head_size); the "
        "concatenation of past_value with the current value.",
        "T_CACHE"}},
      {{"T",
        {TensorType::kFloat16, TensorType::kFloat, TensorType::kBfloat16},
        "Constrain query, key, value, output, rotary cache, and head_sink tensors to "
        "floating-point "
        "tensors."},
       {"T_CACHE",
        {TensorType::kFloat16, TensorType::kFloat, TensorType::kBfloat16},
        "Constrain the supported non-quantized KV cache tensors."},
       {"M", {TensorType::kInt32}, "Constrain sequence-length inputs to INT32."},
       {"I", {TensorType::kInt64}, "Constrain position_ids to INT64."}},
      {AttributeParam{"num_heads", "Number of query heads.", AttributeType::INT, true},
       AttributeParam{"kv_num_heads", "Number of key/value heads.", AttributeType::INT, true},
       AttributeParam{"causal", "Whether to apply causal masking.", AttributeType::INT, false,
                      int64_t{1}},
       AttributeParam{"local_window_size",
                      "Causal window token count including the current token, in [1, INT32_MAX], "
                      "or -1 for full attention. Requires causal=1 when set; does not truncate "
                      "past/present caches.",
                      AttributeType::INT, false, int64_t{-1}},
       AttributeParam{"scale", "Optional attention-score scale.", AttributeType::FLOAT, false},
       AttributeParam{"softcap", "Optional attention-score softcap.", AttributeType::FLOAT, false,
                      0.0f},
       AttributeParam{"do_rotary", "Whether to apply rotary position embedding.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"rotary_interleaved", "Rotary layout: 0 split-half, 1 interleaved.",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
  schema.set_min_output(1);
  schema.set_max_output(3);
  return schema;
}

LightOpSchema MakeLinearAttentionSchema() {
  LightOpSchema schema(
      "LinearAttention", kMicrosoftDomain, 1,
      "Recurrent linear attention with optional decay, delta updates, and persistent state. "
      "Graph construction supports FLOAT, FLOAT16, and BFLOAT16; native CPU kernels currently "
      "support FLOAT only.",
      {{"query", "Query tensor with shape (batch, sequence, q_num_heads * key_head_size).", "T"},
       {"key", "Key tensor with shape (batch, sequence, key_heads * key_head_size).", "T"},
       {"value", "Value tensor with shape (batch, sequence, kv_num_heads * value_head_size).", "T"},
       {"past_state",
        "Optional state tensor with shape "
        "(batch, kv_num_heads, key_head_size, value_head_size).",
        "T"},
       {"decay", "Optional log-space decay tensor used by gated update rules.", "T"},
       {"beta", "Optional update-rate tensor used by delta update rules.", "T"}},
      {{"output",
        "Output tensor with shape "
        "(batch, sequence, max(q_num_heads, kv_num_heads) * value_head_size).",
        "T"},
       {"present_state",
        "Updated state with shape "
        "(batch, kv_num_heads, key_head_size, value_head_size).",
        "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching FLOAT, FLOAT16, or BFLOAT16 tensors."}},
      {AttributeParam{"q_num_heads", "Number of query heads.", AttributeType::INT, true},
       AttributeParam{"kv_num_heads", "Number of value/state heads.", AttributeType::INT, true},
       AttributeParam{"update_rule", "linear, gated, delta, or gated_delta.", AttributeType::STRING,
                      false, std::string("gated_delta")},
       AttributeParam{"scale", "Query readout scale; zero selects 1/sqrt(key_head_size).",
                      AttributeType::FLOAT, false, 0.0f},
       AttributeParam{"chunk_size", "CPU scheduling hint with no semantic effect.",
                      AttributeType::INT, false, int64_t{64}},
       AttributeParam{"state_window", "State window; the CPU implementation supports only zero.",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
  schema.set_min_output(2);
  schema.set_max_output(2);
  return schema;
}

LightOpSchema MakeGatherBlockQuantizedSchema() {
  LightOpSchema schema(
      "GatherBlockQuantized", kMicrosoftDomain, 1,
      "Gathers rows from a block-quantized UINT8 tensor of rank at least two and dequantizes "
      "them. Only gather_axis=0 and last-axis quantization are supported, including equivalent "
      "negative axes. The logical last dimension is the packed last dimension times 8/bits.",
      {{"data", "UINT8 packed data of rank at least two.", "T1"},
       {"indices", "INT32 or INT64 indices of any rank, including scalar.", "Tind"},
       {"scales",
        "FLOAT or FLOAT16 scales, matching data except the last dimension is "
        "ceil(logical_last / block_size).",
        "T2"},
       {"zero_points",
        "Optional UINT8 zero points, matching scales except the last dimension is "
        "ceil(scales_last / (8/bits)).",
        "T1"}},
      {{"output", "indices.shape + logical_data.shape[1:], with scales' element type.", "T2"}},
      {{"T1", {TensorType::kUint8}, "Packed unsigned data and zero points."},
       {"Tind", {TensorType::kInt32, TensorType::kInt64}, "Gather indices."},
       {"T2", {TensorType::kFloat, TensorType::kFloat16}, "Scale and output types."}},
      {AttributeParam{"gather_axis", "Only normalized axis zero is supported.", AttributeType::INT,
                      false, int64_t{0}},
       AttributeParam{"quantize_axis", "Must normalize to the last data axis.", AttributeType::INT,
                      false, int64_t{1}},
       AttributeParam{"block_size", "Power of two, at least 16.", AttributeType::INT, false,
                      int64_t{128}},
       AttributeParam{"bits", "Packed bit width: 2, 4, or 8.", AttributeType::INT, false,
                      int64_t{4}}},
      false, true);
  schema.set_min_output(1);
  schema.set_max_output(1);
  return schema;
}

LightOpSchema MakeMatMulNBitsSchema() {
  return LightOpSchema(
      "MatMulNBits", kMicrosoftDomain, 1,
      "Restricted compatibility subset of ONNX Runtime MatMulNBits. The CPU implementation "
      "accepts matching FLOAT, FLOAT16, or BFLOAT16 activations, scales, optional bias, and "
      "output; UINT8 packed INT2, INT4, or INT8 weights; power-of-two block_size in "
      "[16, UINT32_MAX], weight_prepacked=0, and "
      "accuracy_level in [0, 4] (level 2 requires FLOAT16; level 3 rounds operands to BFLOAT16 "
      "and accumulates in FLOAT32). B may instead be an ORT MatMulNBits EncodedValueProto "
      "(INT2/4/8) or an onnx-light MATMULNBITS_INT3 EncodedValueProto, in which "
      "case scales and zero_points must be omitted and the encoded packing is consumed without "
      "provider repacking. INT3 requires block_size=32 and excludes accuracy levels 2 and 3. "
      "This encoded form is inference-only. "
      "zero_points may be packed UINT8 or match A's floating type; g_idx must not be supplied. "
      "Packed B has shape (N, ceil(K / block_size), block_size * bits / 8), scales has shape "
      "(N, ceil(K / block_size)) or its flattened "
      "equivalent, and bias has shape (N). Shape inference also accepts weight_prepacked=1 "
      "with this tensor geometry and separate scales, but CPU execution rejects it.",
      {{"A", "FLOAT, FLOAT16, or BFLOAT16 tensor of rank at least one ending in K.", "T1"},
       {"B",
        "UINT8 packed weights with shape (N, ceil(K / block_size), block_size * bits / 8), or an "
        "ORT MatMulNBits "
        "EncodedValueProto (required for INT3).",
        "T2"},
       {"scales",
        "Block scales with shape (N, ceil(K / block_size)) or its flattened equivalent; omitted "
        "when B "
        "is encoded.",
        "T1"},
       {"zero_points",
        "Optional packed UINT8 zero points, byte-aligned per column, or floating zero points "
        "with scales' shape and dtype. Omit when B is encoded.",
        "T3"},
       {"g_idx", "Unsupported deprecated upstream group-index slot; must be omitted.", "T4"},
       {"bias", "Optional bias with shape (N) and A's type.", "T1"}},
      {{"Y", "Output with A's type, leading dimensions, and final dimension N.", "T1"}},
      {{"T1",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Constrain A, scales, bias, and Y to matching non-double floating-point tensors."},
       {"T2",
        {TensorType::kUint8, TensorType::kStruct},
        "Constrain packed B to UINT8 or a structured encoded value."},
       {"T3",
        {TensorType::kUint8, TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Constrain zero_points to packed UINT8 or A's floating-point type."},
       {"T4",
        {TensorType::kInt32},
        "Retain the upstream g_idx type slot; this subset rejects a supplied value."}},
      {AttributeParam{"K", "Positive input feature count.", AttributeType::INT, true},
       AttributeParam{"N", "Positive output feature count.", AttributeType::INT, true},
       AttributeParam{"bits", "Quantized weight bit width; 2, 4, 8 or encoded-only 3.",
                      AttributeType::INT, false, int64_t{4}},
       AttributeParam{"block_size", "Power of two in [16, UINT32_MAX]; INT3 requires 32.",
                      AttributeType::INT, true},
       AttributeParam{"accuracy_level",
                      "0/1 use float32, 2 uses float16 accumulation, 3 rounds operands to "
                      "bfloat16 with float32 accumulation, and 4 uses integer accumulation "
                      "when available.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"weight_prepacked",
                      "0 for CPU execution; 1 is supported for tensor shape inference only.",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
}

LightOpSchema MakeQMoESchema() {
  return LightOpSchema(
      "QMoE", kMicrosoftDomain, 1,
      "Quantized mixture of experts. CPU execution supports integer quantization; "
      "FP4 is supported for shape inference only.",
      {{"input", "Rank-2 tokens or rank-3 batch, sequence, hidden.", "T"},
       {"router_probs", "Rank-2 token, expert router logits.", "T"},
       {"fc1_experts_weights", "Packed expert projection.", "Q"},
       {"fc1_scales", "Per-channel or block-wise scales.", "S"},
       {"fc1_experts_bias", "Optional first projection bias.", "T"},
       {"fc2_experts_weights", "Packed output projection.", "Q"},
       {"fc2_scales", "Per-channel or block-wise scales.", "S"},
       {"fc2_experts_bias", "Optional output projection bias.", "T"},
       {"fc3_experts_weights", "Optional gate projection.", "Q"},
       {"fc3_scales", "Optional gate scales.", "S"},
       {"fc3_experts_bias", "Optional gate bias.", "T"},
       {"fc1_zero_points", "Unsupported optional zero points.", "Q"},
       {"fc2_zero_points", "Unsupported optional zero points.", "Q"},
       {"fc3_zero_points", "Unsupported optional zero points.", "Q"},
       {"router_weights", "Unsupported optional aggregation weights.", "T"},
       {"fc1_global_scale", "FP4 per-expert global scales [E].", "G"},
       {"fc2_global_scale", "FP4 per-expert global scales [E].", "G"}},
      {{"output", "Same shape and type as input.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "FLOAT, FLOAT16 or BFLOAT16 activations."},
       {"S",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16, TensorType::kFloat8e8m0},
        "Floating scales for integer quantization; FLOAT8E8M0 block scales for FP4."},
       {"G", {TensorType::kFloat}, "FLOAT global scales."},
       {"Q", {TensorType::kUint8}, "Packed unsigned bytes."}},
      {AttributeParam{"quant_type", "int for CPU execution; fp4 for shape inference only.",
                      AttributeType::STRING, false, std::string("int")},
       AttributeParam{"k", "Number of selected experts.", AttributeType::INT, false, int64_t{1}},
       AttributeParam{"expert_weight_bits", "4 or 8 bits per weight.", AttributeType::INT, false,
                      int64_t{4}},
       AttributeParam{"block_size",
                      "Integer: zero (default) or a power of two >= 16. FP4: 32 (default).",
                      AttributeType::INT, false},
       AttributeParam{"activation_type", "relu, gelu, silu, identity or swiglu.",
                      AttributeType::STRING, false, std::string("relu")},
       AttributeParam{"activation_alpha", "SwiGLU sigmoid scale.", AttributeType::FLOAT, false,
                      1.0f},
       AttributeParam{"activation_beta", "SwiGLU linear offset.", AttributeType::FLOAT, false,
                      0.0f},
       AttributeParam{"swiglu_fusion", "Interleaved SwiGLU mode.", AttributeType::INT, false,
                      int64_t{0}},
       AttributeParam{"swiglu_limit", "Optional SwiGLU clamp limit.", AttributeType::FLOAT, false},
       AttributeParam{"normalize_routing_weights", "Renormalize selected softmax weights.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"use_sparse_mixer",
                      "0 or 1; sparse mixer requires k=2 and is shape-inference only.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"weights_prepacked", "Integer: only zero (CPU layout). Ignored for FP4.",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
}

LightOpSchema MakeMoESchema() {
  return LightOpSchema(
      "MoE", kMicrosoftDomain, 1,
      "ONNX Runtime CPU MoE: softmax router logits, select top-k experts and combine "
      "their outputs. FC1 and FC2 weights are expert-major, output-major.",
      {{"input", "Rank-2 (tokens, hidden) or rank-3 (batch, sequence, hidden).", "T"},
       {"router_probs",
        "Rank-2 (tokens, experts) logits, or probabilities when router_probs_are_logits=0.", "T"},
       {"fc1_experts_weights", "(experts, intermediate * fusion, hidden).", "T"},
       {"fc1_experts_bias", "Optional (experts, intermediate * fusion).", "T"},
       {"fc2_experts_weights", "(experts, hidden, intermediate).", "T"},
       {"fc2_experts_bias", "Optional (experts, hidden).", "T"},
       {"fc3_experts_weights",
        "Optional (experts, intermediate, hidden). Not supported by CPU execution.", "T"},
       {"fc3_experts_bias", "Optional (experts, intermediate). Not supported by CPU execution.",
        "T"}},
      {{"output", "Same shape and type as input.", "T"}},
      {{"T",
        {TensorType::kFloat, TensorType::kFloat16, TensorType::kBfloat16},
        "Matching FLOAT, FLOAT16 or BFLOAT16 tensors."}},
      {AttributeParam{"k", "Number of selected experts.", AttributeType::INT, false, int64_t{1}},
       AttributeParam{"topk_tie_break_low",
                      "CPU extension: select lower expert indices on equal routing weights "
                      "when 1. Default 0 preserves higher-index tie selection.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"router_probs_are_logits",
                      "CPU extension: apply Softmax to router input when 1 (default); "
                      "consume supplied routing probabilities unchanged when 0.",
                      AttributeType::INT, false, int64_t{1}},
       AttributeParam{"activation_type",
                      "relu, gelu, silu, identity, swiglu, relu2 or geglu. "
                      "CPU execution does not support relu2 or geglu.",
                      AttributeType::STRING, false, std::string("relu")},
       AttributeParam{"swiglu_fusion",
                      "Gated layout: 0 separate (SwiGLU only), 1 interleaved, 2 concatenated. "
                      "CPU execution supports only interleaved SwiGLU.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"swiglu_limit", "Optional SwiGLU clamp limit.", AttributeType::FLOAT, false},
       AttributeParam{"activation_alpha", "SwiGLU sigmoid scale.", AttributeType::FLOAT, false,
                      1.0f},
       AttributeParam{"activation_beta", "SwiGLU linear offset.", AttributeType::FLOAT, false,
                      0.0f},
       AttributeParam{"normalize_routing_weights", "Renormalize selected softmax weights.",
                      AttributeType::INT, false, int64_t{0}},
       AttributeParam{"use_sparse_mixer",
                      "Sparse mixer requires k=2. CPU execution supports only zero.",
                      AttributeType::INT, false, int64_t{0}}},
      false, true);
}

} // namespace

std::vector<LightOpSchema> GetMicrosoftOpSchemasWithHistory(const std::string &op_type,
                                                            bool init_doc) {
  static const std::map<std::string, SchemaBuilder> builders = {
      {"Attention", [] { return std::vector<LightOpSchema>{MakeAttentionSchema()}; }},
      {"BiasGelu", [] { return std::vector<LightOpSchema>{MakeBiasGeluSchema()}; }},
      {"Gelu", [] { return std::vector<LightOpSchema>{MakeGeluSchema()}; }},
      {"CausalConvWithState",
       [] { return std::vector<LightOpSchema>{MakeCausalConvWithStateSchema()}; }},
      {"CDist", [] { return std::vector<LightOpSchema>{MakeCDistSchema()}; }},
      {"FusedMatMul", [] { return std::vector<LightOpSchema>{MakeFusedMatMulSchema()}; }},
      {"GatherBlockQuantized",
       [] { return std::vector<LightOpSchema>{MakeGatherBlockQuantizedSchema()}; }},
      {"GroupQueryAttention",
       [] { return std::vector<LightOpSchema>{MakeGroupQueryAttentionSchema()}; }},
      {"LinearAttention", [] { return std::vector<LightOpSchema>{MakeLinearAttentionSchema()}; }},
      {"MatMulNBits", [] { return std::vector<LightOpSchema>{MakeMatMulNBitsSchema()}; }},
      {"MultiHeadAttention",
       [] { return std::vector<LightOpSchema>{MakeMultiHeadAttentionSchema()}; }},
      {"MoE", [] { return std::vector<LightOpSchema>{MakeMoESchema()}; }},
      {"QMoE", [] { return std::vector<LightOpSchema>{MakeQMoESchema()}; }},
      {"RotaryEmbedding", [] { return std::vector<LightOpSchema>{MakeRotaryEmbeddingSchema()}; }},
      {"SkipLayerNormalization",
       [] { return std::vector<LightOpSchema>{MakeSkipLayerNormalizationSchema()}; }},
      {"SkipSimplifiedLayerNormalization",
       [] { return std::vector<LightOpSchema>{MakeSkipSimplifiedLayerNormalizationSchema()}; }},
  };
  return schema_ns::CollectSchemasFromBuilders(builders, op_type, init_doc);
}

} // namespace onnx_light_cpu
