// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "onnx_light_cpu/kernels/attention/attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/group_query_attention_kernel.h"
#include "onnx_light_cpu/kernels/com_microsoft/naive_group_query_attention_kernel.h"
#include "onnx_light_cpu/kernels/register_kernels.h"

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;

using ONNX_LIGHT_NAMESPACE::NodeProto;
using rt_ns::DataType;
using rt_ns::Shape;
using rt_ns::Tensor;

rt_ns::KernelContext MakeCtx() { return rt_ns::KernelContext(rt_ns::OpsetId("com.microsoft", 1)); }

void AddIntAttribute(NodeProto &node, const char *name, std::int64_t value) {
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, name, value);
}

void AddFloatAttribute(NodeProto &node, const char *name, float value) {
  ONNX_LIGHT_NAMESPACE::AddAttribute(node, name, value);
}

Tensor MakeFloatingTensor(DataType dtype, const Shape &shape, const std::vector<float> &values,
                          const char *name = "") {
  if (dtype == DataType::FLOAT) {
    return Tensor::FromFloat(name, shape, values);
  }
  std::vector<std::uint8_t> bytes(values.size() * sizeof(std::uint16_t));
  auto *words = reinterpret_cast<std::uint16_t *>(bytes.data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    words[index] = dtype == DataType::FLOAT16
                       ? ml_cpu_compute::detail::FloatToFloat16Bits(values[index])
                       : ml_cpu_compute::detail::FloatToBFloat16Bits(values[index]);
  }
  return Tensor(name, static_cast<std::int32_t>(dtype), shape, std::move(bytes));
}

float ReadFloatingElement(const Tensor &tensor, std::size_t index) {
  const auto dtype = static_cast<DataType>(tensor.data_type);
  if (dtype == DataType::FLOAT) {
    return tensor.AsFloat()[index];
  }
  const auto *words = reinterpret_cast<const std::uint16_t *>(tensor.bytes());
  return dtype == DataType::FLOAT16 ? ml_cpu_compute::detail::Float16BitsToFloat(words[index])
                                    : ml_cpu_compute::detail::Bfloat16BitsToFloat(words[index]);
}

void ExpectFloatingTensorsNear(const Tensor &actual, const Tensor &expected, float tolerance) {
  ASSERT_EQ(actual.shape, expected.shape);
  ASSERT_EQ(actual.data_type, expected.data_type);
  for (std::size_t index = 0; index < actual.element_count(); ++index) {
    EXPECT_NEAR(ReadFloatingElement(actual, index), ReadFloatingElement(expected, index), tolerance)
        << index;
  }
}

// Builds a GroupQueryAttention node using the exact 12-input/3-output wiring
// of the Qwen3-8B-int4 export (query/key/value, past_key/past_value,
// seqlens_k/total_sequence_length, cos_cache/sin_cache, empty
// position_ids/attention_bias/head_sink, output/present_key/present_value),
// optionally omitting the cache/rotary/present slots for the stateless tests.
NodeProto MakeGqaNode(std::int64_t num_heads, std::int64_t kv_num_heads, bool with_cache,
                      bool with_rotary, bool with_present, std::int64_t rotary_interleaved = 0) {
  NodeProto node;
  node.set_op_type("GroupQueryAttention");
  node.set_domain("com.microsoft");
  node.add_input("query");
  node.add_input("key");
  node.add_input("value");
  node.add_input(with_cache ? "past_key" : "");
  node.add_input(with_cache ? "past_value" : "");
  node.add_input("seqlens_k");
  node.add_input("total_sequence_length");
  node.add_input(with_rotary ? "cos_cache" : "");
  node.add_input(with_rotary ? "sin_cache" : "");
  node.add_input(""); // position_ids
  node.add_input(""); // attention_bias
  node.add_input(""); // head_sink
  node.add_output("output");
  if (with_present) {
    node.add_output("present_key");
    node.add_output("present_value");
  }
  AddIntAttribute(node, "num_heads", num_heads);
  AddIntAttribute(node, "kv_num_heads", kv_num_heads);
  AddIntAttribute(node, "do_rotary", with_rotary ? 1 : 0);
  AddIntAttribute(node, "rotary_interleaved", rotary_interleaved);
  return node;
}

TEST(OnnxLightGroupQueryAttentionKernel, ExactModelWiringMatchesNaiveReference) {
  // batch=1, current sequence=2, past_sequence=3, num_heads=4, kv_num_heads=2,
  // head_size=8. The scalar implementation independently generates all
  // expected outputs for this full cached/rotary contract.
  const Tensor query = Tensor::FromFloat(
      "", {1, 2, 32},
      {-0.42714751f, 0.37911853f,  -0.26119852f, -0.07775197f, -0.02260299f, -0.22226539f,
       -0.41033781f, 0.19466785f,  0.10831743f,  -0.58585894f, 0.70422292f,  0.29054907f,
       -0.22781615f, 0.27065948f,  -0.14008595f, -0.01820686f, 0.23665330f,  -0.37700045f,
       0.17275725f,  0.41969371f,  0.39668941f,  -0.08990955f, 0.27087581f,  -0.48647481f,
       -0.04745678f, 0.13484518f,  -0.40308031f, -0.02450628f, 0.51742196f,  0.78544784f,
       0.23320840f,  0.24858996f,  -0.28769648f, -0.36281648f, -0.42368761f, 0.16246405f,
       0.22558182f,  -0.19762810f, -0.36860248f, 0.07726733f,  0.09387088f,  -0.03924351f,
       0.38099495f,  -0.02788874f, -0.01984527f, -0.33246434f, 0.04078706f,  0.40412334f,
       0.01834321f,  0.02127438f,  0.13009636f,  0.08324510f,  0.15907572f,  0.16101629f,
       0.18550500f,  -0.23850524f, 0.09000929f,  -0.48081046f, 0.08003965f,  -0.37848714f,
       -0.02138124f, 0.14221492f,  -0.12445613f, 0.02931495f});
  const Tensor key = Tensor::FromFloat(
      "", {1, 2, 16},
      {-0.49212536f, -0.25717765f, 0.20648454f,  -0.34635887f, 0.19513571f,  -0.41650799f,
       -0.27221474f, -0.32862759f, 0.00214371f,  0.16030797f,  -0.31974235f, -0.05444182f,
       0.48658553f,  -0.09521759f, -0.24474449f, 0.11597370f,  -0.06709168f, -0.21050724f,
       -0.53871393f, 0.24549769f,  -0.17130987f, 0.00023566f,  -0.31909281f, 0.39051434f,
       0.22436188f,  0.29426277f,  -0.03312561f, 0.14037555f,  0.26718214f,  0.30690280f,
       0.09371502f,  -0.01857141f});
  const Tensor value = Tensor::FromFloat(
      "", {1, 2, 16},
      {-0.10784389f, -0.22459319f, -0.28964368f, 0.10801040f,  -0.07336576f, -0.59875697f,
       -0.04657428f, 0.31914926f,  -0.08255147f, -0.55600077f, -0.03730258f, 0.23549236f,
       0.06059958f,  -0.12842233f, 0.55448669f,  0.56998587f,  -0.02952751f, 0.24403363f,
       0.11774832f,  0.23443288f,  0.43598145f,  0.24605581f,  0.02631160f,  -0.19605170f,
       -0.24356607f, -0.00766145f, 0.34745535f,  0.09015626f,  0.01591699f,  0.07718146f,
       0.01072286f,  0.16417101f});
  const Tensor past_key = Tensor::FromFloat(
      "", {1, 2, 3, 8},
      {-0.33688846f, -0.59257430f, -0.12754501f, -0.34472215f, 0.48454142f,  -0.04754306f,
       -0.07586201f, -0.46144620f, 0.08462581f,  -0.18708365f, 0.33654669f,  0.25236630f,
       -0.23276883f, 0.12321493f,  -0.81672484f, -0.20199144f, 0.37386647f,  0.23706241f,
       0.05260227f,  -0.00878838f, -0.42585427f, -0.40798989f, 0.06702347f,  0.52853382f,
       -0.65126693f, 0.18854645f,  0.18035896f,  0.28522736f,  -0.26077399f, -0.15870212f,
       0.01370523f,  -0.30826554f, -0.36878678f, -0.26500756f, -0.02126804f, 0.11221600f,
       -0.00737812f, 0.02317820f,  -0.20517397f, -0.21625130f, 0.33618686f,  -0.01644425f,
       -0.02472412f, 0.28079596f,  0.37156114f,  0.38183865f,  0.12176766f,  -0.01509757f});
  const Tensor past_value = Tensor::FromFloat(
      "", {1, 2, 3, 8},
      {0.08679526f,  0.05379170f,  0.41924417f,  0.08761404f,  0.19152170f,  -0.00836631f,
       0.41131556f,  -0.61584228f, 0.11415272f,  0.22661720f,  -0.34773776f, 0.64509302f,
       -0.04508106f, -0.04834928f, -0.32383275f, 0.26338986f,  0.06734022f,  -0.17747803f,
       0.06787884f,  0.20585476f,  0.36450139f,  0.06481783f,  -0.28944707f, -0.16698234f,
       -0.68951631f, -0.21962464f, 0.22094072f,  0.13971502f,  -0.03236281f, -0.10243089f,
       0.47536013f,  0.08467236f,  0.27286392f,  0.11852147f,  -0.20081295f, 0.46661070f,
       -0.37144172f, -0.35885203f, -0.12874486f, -0.21889797f, -0.16724066f, -0.17998593f,
       0.29604816f,  0.01625840f,  0.10557223f,  -0.47639084f, -0.25408539f, 0.32537109f});
  const Tensor cos_cache = Tensor::FromFloat(
      "", {8, 4},
      {-0.36114800f, 0.35355926f,  -0.30919975f, 0.08976550f,  -0.25387198f, 0.05898609f,
       -0.26989135f, -0.07698163f, 0.50176436f,  -0.11258090f, 0.61103845f,  -0.13763802f,
       -0.35273090f, 0.02251575f,  -0.12269706f, 0.52695960f,  0.25827691f,  0.35438219f,
       0.18950105f,  0.74129915f,  0.23829076f,  0.15940586f,  -0.24881957f, -0.27279115f,
       0.05527078f,  0.29932144f,  0.33508772f,  -0.28320017f, 0.15942201f,  0.05800380f,
       -0.33547908f, 0.15355368f});
  const Tensor sin_cache = Tensor::FromFloat(
      "", {8, 4},
      {-0.68116987f, 0.07894906f,  0.74139404f,  -0.30596557f, 0.00562578f,  -0.56827927f,
       -0.22650050f, 0.22685932f,  -0.31273860f, -0.01027744f, -0.10655049f, -0.11352851f,
       0.05719461f,  0.14531890f,  0.36908033f,  0.24989119f,  -0.16948253f, 0.42440879f,
       0.37448436f,  -0.46768442f, 0.19956978f,  0.24767855f,  0.28989565f,  0.16415259f,
       -0.38915497f, -0.08029030f, -0.62106198f, -0.04736777f, 0.60868281f,  0.20447126f,
       0.25086108f,  -0.15404642f});
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {4});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {5});

  const NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/true, /*with_rotary=*/true,
                                     /*with_present=*/true);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  onnx_light_cpu::NaiveGroupQueryAttentionKernel reference_kernel(node, MakeCtx());
  Tensor present_key;
  Tensor present_value;
  Tensor expected_present_key;
  Tensor expected_present_value;
  const Tensor output = kernel(node, query, key, value, seqlens_k, total_sequence_length, &past_key,
                               &past_value, &cos_cache, &sin_cache,
                               /*position_ids=*/nullptr, /*attention_bias=*/nullptr,
                               /*rt=*/nullptr, &present_key, &present_value);
  const Tensor expected_output = reference_kernel(
      node, query, key, value, seqlens_k, total_sequence_length, &past_key, &past_value, &cos_cache,
      &sin_cache, nullptr, nullptr, nullptr, &expected_present_key, &expected_present_value);

  ASSERT_EQ(output.shape.size(), 3u);
  EXPECT_EQ(output.shape[0], 1);
  EXPECT_EQ(output.shape[1], 2);
  EXPECT_EQ(output.shape[2], 32);
  ASSERT_EQ(output.element_count(), expected_output.element_count());
  const float *actual_output = output.AsFloat();
  for (std::int64_t i = 0; i < expected_output.element_count(); ++i) {
    EXPECT_NEAR(actual_output[i], expected_output.AsFloat()[i], 1e-4f) << i;
  }

  ASSERT_EQ(present_key.shape.size(), 4u);
  EXPECT_EQ(present_key.shape[0], 1);
  EXPECT_EQ(present_key.shape[1], 2);
  EXPECT_EQ(present_key.shape[2], 5);
  EXPECT_EQ(present_key.shape[3], 8);
  ASSERT_EQ(present_key.element_count(), expected_present_key.element_count());
  const float *actual_present_key = present_key.AsFloat();
  for (std::int64_t i = 0; i < expected_present_key.element_count(); ++i) {
    EXPECT_NEAR(actual_present_key[i], expected_present_key.AsFloat()[i], 1e-4f) << i;
  }

  ASSERT_EQ(present_value.shape, present_key.shape);
  ASSERT_EQ(present_value.element_count(), expected_present_value.element_count());
  const float *actual_present_value = present_value.AsFloat();
  for (std::int64_t i = 0; i < expected_present_value.element_count(); ++i) {
    EXPECT_NEAR(actual_present_value[i], expected_present_value.AsFloat()[i], 1e-4f) << i;
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, StatelessPathMatchesDelegatedAttentionKernel) {
  const Tensor query = Tensor::FromFloat("", {2, 3, 32}, std::vector<float>(2 * 3 * 32, 0.0f));
  std::vector<float> query_values(2 * 3 * 32);
  std::vector<float> key_values(2 * 3 * 16);
  std::vector<float> value_values(2 * 3 * 16);
  for (std::size_t i = 0; i < query_values.size(); ++i) {
    query_values[i] = 0.01f * static_cast<float>(i % 23) - 0.1f;
  }
  for (std::size_t i = 0; i < key_values.size(); ++i) {
    key_values[i] = 0.02f * static_cast<float>(i % 17) - 0.15f;
    value_values[i] = 0.03f * static_cast<float>(i % 11) - 0.05f;
  }
  const Tensor q = Tensor::FromFloat("", {2, 3, 32}, query_values);
  const Tensor k = Tensor::FromFloat("", {2, 3, 16}, key_values);
  const Tensor v = Tensor::FromFloat("", {2, 3, 16}, value_values);
  const Tensor seqlens_k = Tensor::FromInt32("", {2}, {2, 2});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {3});

  const NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/false, /*with_rotary=*/false,
                                     /*with_present=*/false);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor output = kernel(node, q, k, v, seqlens_k, total_sequence_length);

  NodeProto attention_node;
  attention_node.set_op_type("Attention");
  attention_node.add_input("query");
  attention_node.add_input("key");
  attention_node.add_input("value");
  attention_node.add_output("output");
  AddIntAttribute(attention_node, "q_num_heads", 4);
  AddIntAttribute(attention_node, "kv_num_heads", 2);
  AddIntAttribute(attention_node, "is_causal", 1);
  onnx_light_cpu::AttentionKernel attention(rt_ns::KernelContext(rt_ns::DefaultOpset(23)));
  const Tensor expected = attention(attention_node, q, k, v, nullptr);

  ASSERT_EQ(output.element_count(), expected.element_count());
  const float *actual_data = output.AsFloat();
  const float *expected_data = expected.AsFloat();
  for (std::int64_t i = 0; i < output.element_count(); ++i) {
    EXPECT_NEAR(actual_data[i], expected_data[i], 1e-5f) << i;
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, ParallelPresentCachePreservesEachBatchAndHead) {
  constexpr std::int64_t batch = 2, heads = 3, past = 2051, dim = 32, vdim = 48;
  const NodeProto node = MakeGqaNode(2 * heads, heads, true, false, true);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const auto make = [](const Shape &shape, std::size_t size, std::size_t seed) {
    std::vector<float> values(size);
    for (std::size_t i = 0; i < size; ++i) {
      values[i] = static_cast<float>((i * 19 + seed) % 131'071) / 131'072.0f;
    }
    return Tensor::FromFloat("", shape, values);
  };
  const Tensor q = make({batch, 1, 2 * heads * dim}, batch * 2 * heads * dim, 81);
  const Tensor k = make({batch, 1, heads * dim}, batch * heads * dim, 91);
  const Tensor v = make({batch, 1, heads * vdim}, batch * heads * vdim, 92);
  const Tensor pk = make({batch, heads, past, dim}, batch * heads * past * dim, 41);
  const Tensor pv = make({batch, heads, past, vdim}, batch * heads * past * vdim, 42);
  const Tensor lengths = Tensor::FromInt32("", {batch}, {past, past});
  const Tensor total = Tensor::FromInt32("", {}, {past + 1});
  std::int64_t dispatches = 0;
  const ml_cpu_compute::ExecutionExecutorView executor{
      &dispatches, 4,
      [](void *context, std::int64_t count, void *task, ml_cpu_compute::ExecutionBlockFn run) {
        ++*static_cast<std::int64_t *>(context);
        for (std::int64_t block = count; block-- > 0;) {
          run(task, block);
        }
      }};
  const ml_cpu_compute::ExecutionExecutorScope scope(&executor);
  Tensor present_key, present_value;
  kernel(node, q, k, v, lengths, total, &pk, &pv, nullptr, nullptr, nullptr, nullptr, nullptr,
         &present_key, &present_value);
  EXPECT_GE(dispatches, 2);

  const auto check = [&](const Tensor &present, const Tensor &cache, const Tensor &current,
                         std::int64_t width) {
    const Shape shape{batch, heads, past + 1, width};
    ASSERT_EQ(present.shape, shape);
    for (std::int64_t row = 0; row < batch * heads; ++row) {
      const auto *output = present.AsFloat() + row * (past + 1) * width;
      EXPECT_EQ(
          std::memcmp(output, cache.AsFloat() + row * past * width, past * width * sizeof(float)),
          0);
      EXPECT_EQ(std::memcmp(output + past * width, current.AsFloat() + row * width,
                            width * sizeof(float)),
                0);
    }
  };
  check(present_key, pk, k, dim);
  check(present_value, pv, v, vdim);
}

TEST(OnnxLightGroupQueryAttentionKernel, PackedQkvMatchesSeparateInputsWithRotaryAndCache) {
  std::vector<float> q(2 * 2 * 8), k(2 * 2 * 4), v(2 * 2 * 4), packed;
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = static_cast<float>(i % 13) * 0.1f - 0.5f;
  }
  for (std::size_t i = 0; i < k.size(); ++i) {
    k[i] = static_cast<float>(i % 7) * 0.2f - 0.4f;
    v[i] = static_cast<float>(i % 11) * 0.15f - 0.3f;
  }
  for (std::size_t row = 0; row < 4; ++row) {
    packed.insert(packed.end(), q.begin() + row * 8, q.begin() + (row + 1) * 8);
    packed.insert(packed.end(), k.begin() + row * 4, k.begin() + (row + 1) * 4);
    packed.insert(packed.end(), v.begin() + row * 4, v.begin() + (row + 1) * 4);
  }
  const Tensor query = Tensor::FromFloat("", {2, 2, 8}, q);
  const Tensor key = Tensor::FromFloat("", {2, 2, 4}, k);
  const Tensor value = Tensor::FromFloat("", {2, 2, 4}, v);
  const Tensor qkv = Tensor::FromFloat("", {2, 2, 16}, packed);
  const Tensor past_key = Tensor::FromFloat("", {2, 1, 1, 4}, std::vector<float>(8, 0.2f));
  const Tensor past_value = Tensor::FromFloat("", {2, 1, 1, 4}, std::vector<float>(8, -0.3f));
  const Tensor cos_cache = Tensor::FromFloat("", {3, 2}, {1, 1, 0.8f, 0.6f, 0.6f, 0.8f});
  const Tensor sin_cache = Tensor::FromFloat("", {3, 2}, {0, 0, 0.6f, 0.8f, 0.8f, 0.6f});
  const Tensor seqlens_k = Tensor::FromInt32("", {2}, {2, 2});
  const Tensor total_length = Tensor::FromInt32("", {}, {3});
  NodeProto node = MakeGqaNode(2, 1, true, true, true);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive_kernel(node, MakeCtx());
  Tensor expected_key, expected_value;
  const Tensor expected =
      kernel(node, query, key, value, seqlens_k, total_length, &past_key, &past_value, &cos_cache,
             &sin_cache, nullptr, nullptr, nullptr, &expected_key, &expected_value);
  node.ref_input()[1] = "";
  node.ref_input()[2] = "";
  Tensor reference_key, reference_value;
  const Tensor reference = naive_kernel(node, qkv, key, value, seqlens_k, total_length, &past_key,
                                        &past_value, &cos_cache, &sin_cache, nullptr, nullptr,
                                        nullptr, &reference_key, &reference_value);
  Tensor actual_key, actual_value;
  const Tensor actual =
      kernel(node, qkv, key, value, seqlens_k, total_length, &past_key, &past_value, &cos_cache,
             &sin_cache, nullptr, nullptr, nullptr, &actual_key, &actual_value);
  for (const auto &pair : {std::pair<const Tensor *, const Tensor *>{&actual, &expected},
                           {&actual_key, &expected_key},
                           {&actual_value, &expected_value}}) {
    ASSERT_EQ(pair.first->shape, pair.second->shape);
    for (std::int64_t i = 0; i < pair.first->element_count(); ++i) {
      EXPECT_NEAR(pair.first->AsFloat()[i], pair.second->AsFloat()[i], 1e-5f) << i;
    }
  }
  ASSERT_EQ(actual.shape, reference.shape);
  for (const auto &pair : {std::pair<const Tensor *, const Tensor *>{&actual, &reference},
                           {&actual_key, &reference_key},
                           {&actual_value, &reference_value}}) {
    ASSERT_EQ(pair.first->shape, pair.second->shape);
    for (std::int64_t i = 0; i < pair.first->element_count(); ++i) {
      EXPECT_NEAR(pair.first->AsFloat()[i], pair.second->AsFloat()[i], 1e-5f) << i;
    }
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, PackedQkvSupportsFloat16AndBFloat16AcrossKernels) {
  const std::vector<float> q = {0.2f,  -0.1f, 0.4f, 0.3f,  -0.2f, 0.5f, 0.1f,  -0.4f,
                                -0.3f, 0.6f,  0.2f, -0.5f, 0.7f,  0.1f, -0.2f, 0.4f};
  const std::vector<float> k = {0.1f, -0.2f, 0.3f, 0.4f, -0.4f, 0.2f, 0.5f, -0.1f};
  const std::vector<float> v = {0.5f, 0.2f, -0.3f, 0.1f, -0.2f, 0.4f, 0.6f, -0.5f};
  std::vector<float> packed;
  for (std::size_t row = 0; row < 2; ++row) {
    packed.insert(packed.end(), q.begin() + row * 8, q.begin() + (row + 1) * 8);
    packed.insert(packed.end(), k.begin() + row * 4, k.begin() + (row + 1) * 4);
    packed.insert(packed.end(), v.begin() + row * 4, v.begin() + (row + 1) * 4);
  }
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {1});
  const Tensor total_length = Tensor::FromInt32("", {}, {2});

  for (DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(static_cast<std::int32_t>(dtype));
    const Tensor query = MakeFloatingTensor(dtype, {1, 2, 8}, q);
    const Tensor key = MakeFloatingTensor(dtype, {1, 2, 4}, k);
    const Tensor value = MakeFloatingTensor(dtype, {1, 2, 4}, v);
    const Tensor qkv = MakeFloatingTensor(dtype, {1, 2, 16}, packed, "query");
    NodeProto node = MakeGqaNode(2, 1, false, false, true);
    onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
    Tensor expected_key, expected_value;
    const Tensor expected =
        optimized(node, query, key, value, seqlens_k, total_length, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr, nullptr, &expected_key, &expected_value);

    node.ref_input()[1] = "";
    node.ref_input()[2] = "";
    onnx_light_cpu::GroupQueryAttentionKernel optimized_packed_kernel(node, MakeCtx());
    onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
    Tensor optimized_key, optimized_value, naive_key, naive_value;
    const Tensor optimized_packed = optimized_packed_kernel(
        node, qkv, key, value, seqlens_k, total_length, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, &optimized_key, &optimized_value);
    const Tensor naive_packed =
        naive(node, qkv, key, value, seqlens_k, total_length, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, nullptr, &naive_key, &naive_value);
    const float tolerance = dtype == DataType::FLOAT16 ? 2e-3f : 2e-2f;
    for (const auto &pair :
         {std::pair<const Tensor *, const Tensor *>{&optimized_packed, &expected},
          {&optimized_key, &expected_key},
          {&optimized_value, &expected_value},
          {&naive_packed, &expected},
          {&naive_key, &expected_key},
          {&naive_value, &expected_value}}) {
      ExpectFloatingTensorsNear(*pair.first, *pair.second, tolerance);
    }

    const auto check_runtime = [&](auto &kernel) {
      rt_ns::RuntimeContext rt(MakeCtx());
      rt.tensors()["query"] = qkv;
      rt.tensors()["seqlens_k"] = Tensor::FromInt32("seqlens_k", {1}, {1});
      rt.tensors()["total_sequence_length"] = Tensor::FromInt32("total_sequence_length", {}, {2});
      kernel.Run(rt);
      ExpectFloatingTensorsNear(rt.tensors().at("output"), expected, tolerance);
      ExpectFloatingTensorsNear(rt.tensors().at("present_key"), expected_key, tolerance);
      ExpectFloatingTensorsNear(rt.tensors().at("present_value"), expected_value, tolerance);
    };
    check_runtime(optimized_packed_kernel);
    check_runtime(naive);
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, PackedQkvRejectsInvalidWidthAndPartialWiring) {
  NodeProto node = MakeGqaNode(2, 1, false, false, false);
  node.ref_input()[1] = "";
  node.ref_input()[2] = "";
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive_kernel(node, MakeCtx());
  const Tensor invalid = Tensor::FromFloat("", {1, 1, 15}, std::vector<float>(15, 0.1f));
  const Tensor lengths = Tensor::FromInt32("", {1}, {0});
  const Tensor total = Tensor::FromInt32("", {}, {1});
  EXPECT_THROW((void)kernel(node, invalid, invalid, invalid, lengths, total),
               std::invalid_argument);
  EXPECT_THROW((void)naive_kernel(node, invalid, invalid, invalid, lengths, total),
               std::invalid_argument);
  node.ref_input()[1] = "key";
  EXPECT_THROW((void)kernel(node, invalid, invalid, invalid, lengths, total),
               std::invalid_argument);
  EXPECT_THROW((void)naive_kernel(node, invalid, invalid, invalid, lengths, total),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsPastKeyWithoutPastValue) {
  NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/true, /*with_rotary=*/false,
                               /*with_present=*/false);
  node.ref_input()[4] = ""; // Drop past_value while keeping past_key wired.
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 32}, std::vector<float>(32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor past_key = Tensor::FromFloat("", {1, 2, 3, 8}, std::vector<float>(48, 0.1f));
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {3});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {4});
  EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length, &past_key),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsPastKeyRankMismatch) {
  const NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/true, /*with_rotary=*/false,
                                     /*with_present=*/false);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 32}, std::vector<float>(32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  // past_key must be rank 4; this is rank 3.
  const Tensor past_key = Tensor::FromFloat("", {2, 3, 8}, std::vector<float>(48, 0.1f));
  const Tensor past_value = Tensor::FromFloat("", {1, 2, 3, 8}, std::vector<float>(48, 0.1f));
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {3});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {4});
  EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length, &past_key,
                            &past_value),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsPresentKeyWithoutPresentValue) {
  NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/false, /*with_rotary=*/false,
                               /*with_present=*/false);
  node.add_output("present_key");
  node.add_output(""); // present_value intentionally left unwired.
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 32}, std::vector<float>(32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {0});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {1});
  EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsRotaryWithoutCosSinCache) {
  NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/false, /*with_rotary=*/false,
                               /*with_present=*/false);
  // do_rotary=1 is set without wiring cos_cache/sin_cache: overwrite the
  // attribute MakeGqaNode already added rather than duplicating it (the first
  // matching attribute wins and duplicates would silently mask this test).
  ASSERT_EQ(node.attribute(2).name(), "do_rotary");
  node.mutable_attribute(2)->ref_i() = 1;
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 32}, std::vector<float>(32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {0});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {1});
  EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RotaryLayoutsUseDistinctCoordinatesAcrossDtypes) {
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {1});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {2});
  const Tensor position_ids = Tensor::FromInt64("", {1, 2}, {1, 2});
  for (DataType dtype : {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(static_cast<std::int32_t>(dtype));
    const Tensor query = MakeFloatingTensor(dtype, {1, 2, 4}, {1, 2, 3, 4, 2, 3, 4, 5});
    const Tensor key = MakeFloatingTensor(dtype, {1, 2, 4}, {1, 2, 3, 4, 1, 2, 3, 4});
    const Tensor value = MakeFloatingTensor(dtype, {1, 2, 4}, {1, 2, 3, 4, 4, 3, 2, 1});
    const Tensor cos_cache = MakeFloatingTensor(dtype, {3, 2}, {1, 1, 0, 1, 1, 0});
    const Tensor sin_cache = MakeFloatingTensor(dtype, {3, 2}, {0, 0, 1, 0, 0, -1});
    for (std::int64_t layout : {std::int64_t{0}, std::int64_t{1}}) {
      SCOPED_TRACE(layout);
      NodeProto node = MakeGqaNode(1, 1, false, true, true, layout);
      node.ref_input()[9] = "position_ids";
      onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
      onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
      Tensor present_key, present_value, naive_key, naive_value;
      const Tensor output = optimized(node, query, key, value, seqlens_k, total_sequence_length,
                                      nullptr, nullptr, &cos_cache, &sin_cache, &position_ids,
                                      nullptr, nullptr, &present_key, &present_value);
      const Tensor reference =
          naive(node, query, key, value, seqlens_k, total_sequence_length, nullptr, nullptr,
                &cos_cache, &sin_cache, &position_ids, nullptr, nullptr, &naive_key, &naive_value);
      const Tensor expected_key =
          MakeFloatingTensor(dtype, {1, 1, 2, 4},
                             layout == 1 ? std::vector<float>{-2, 1, 3, 4, 1, 2, 4, -3}
                                         : std::vector<float>{-3, 2, 1, 4, 1, 4, 3, -2});
      ExpectFloatingTensorsNear(present_key, expected_key, 0.0f);
      ExpectFloatingTensorsNear(naive_key, expected_key, 0.0f);
      ExpectFloatingTensorsNear(output, reference, dtype == DataType::BFLOAT16 ? 2e-2f : 2e-3f);
      ExpectFloatingTensorsNear(present_value, naive_value, 0.0f);
    }
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsUnsupportedRotaryLayout) {
  const NodeProto node = MakeGqaNode(1, 1, false, true, false, 2);
  onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 4}, {1, 2, 3, 4});
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {0});
  const Tensor total_length = Tensor::FromInt32("", {}, {1});
  EXPECT_THROW((void)optimized(node, query, query, query, seqlens_k, total_length),
               std::invalid_argument);
  EXPECT_THROW((void)naive(node, query, query, query, seqlens_k, total_length),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, PartialRotaryPreservesSuffixAcrossDtypesAndDecode) {
  for (DataType dtype : {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16}) {
    for (std::int64_t head_dim : {8, 9}) {
      for (std::int64_t layout : {0, 1}) {
        SCOPED_TRACE(static_cast<std::int32_t>(dtype));
        SCOPED_TRACE(head_dim);
        SCOPED_TRACE(layout);
        std::vector<float> coordinates{1, 2, 3, 4, -0.0f, -6, 7, 8};
        if (head_dim == 9) {
          coordinates.push_back(9);
        }
        const Tensor query = MakeFloatingTensor(dtype, {1, 1, head_dim}, coordinates);
        const Tensor cos_cache = MakeFloatingTensor(dtype, {2, 2}, {0, 1, 1, 0});
        const Tensor sin_cache = MakeFloatingTensor(dtype, {2, 2}, {1, 0, 0, -1});
        NodeProto node = MakeGqaNode(1, 1, true, true, true, layout);
        Tensor past_key = MakeFloatingTensor(dtype, {1, 1, 0, head_dim}, {});
        Tensor past_value = MakeFloatingTensor(dtype, {1, 1, 0, head_dim}, {});
        onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
        onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
        for (std::int64_t past_length : {0, 1}) {
          SCOPED_TRACE(past_length);
          const Tensor seqlens =
              Tensor::FromInt32("", {1}, {static_cast<std::int32_t>(past_length)});
          const Tensor total =
              Tensor::FromInt32("", {}, {static_cast<std::int32_t>(past_length + 1)});
          Tensor present_key, present_value, naive_key, naive_value;
          const Tensor output = optimized(node, query, query, query, seqlens, total, &past_key,
                                          &past_value, &cos_cache, &sin_cache, nullptr, nullptr,
                                          nullptr, &present_key, &present_value);
          const Tensor reference =
              naive(node, query, query, query, seqlens, total, &past_key, &past_value, &cos_cache,
                    &sin_cache, nullptr, nullptr, nullptr, &naive_key, &naive_value);
          const std::vector<float> expected_prefix =
              past_length == 0 ? (layout == 0 ? std::vector<float>{-3, 2, 1, 4}
                                              : std::vector<float>{-2, 1, 3, 4})
                               : (layout == 0 ? std::vector<float>{1, 4, 3, -2}
                                              : std::vector<float>{1, 2, 4, -3});
          for (std::size_t d = 0; d < 4; ++d) {
            EXPECT_EQ(ReadFloatingElement(present_key, past_length * head_dim + d),
                      expected_prefix[d]);
          }
          const std::size_t width = dtype == DataType::FLOAT ? 4 : 2;
          EXPECT_EQ(std::memcmp(present_key.bytes() + (past_length * head_dim + 4) * width,
                                query.bytes() + 4 * width, (head_dim - 4) * width),
                    0);
          if (past_length > 0) {
            EXPECT_EQ(std::memcmp(present_key.bytes(), past_key.bytes(), head_dim * width), 0);
          }
          ExpectFloatingTensorsNear(present_key, naive_key, 0.0f);
          EXPECT_EQ(std::memcmp(present_key.bytes(), naive_key.bytes(),
                                present_key.element_count() * width),
                    0);
          ExpectFloatingTensorsNear(output, reference, dtype == DataType::BFLOAT16 ? 2e-2f : 2e-3f);
          ExpectFloatingTensorsNear(present_value, naive_value, 0.0f);
          past_key = std::move(present_key);
          past_value = std::move(present_value);
        }
      }
    }
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, BothKernelsRejectInvalidRotaryCacheGeometry) {
  const NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/false, /*with_rotary=*/true,
                                     /*with_present=*/false);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 32}, std::vector<float>(32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {0});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {1});
  for (const auto &shapes : {std::pair<Shape, Shape>{{8, 5}, {8, 5}},
                             {{8, 0}, {8, 0}},
                             {{8, 2}, {8, 3}},
                             {{8, 2}, {7, 2}},
                             {{0, 2}, {0, 2}},
                             {{8, 2}, {16}},
                             {{16}, {8, 2}}}) {
    const auto make_cache = [](const Shape &shape) {
      return Tensor::FromFloat(
          "", shape,
          std::vector<float>(shape.product(0, shape.size(), "invalid rotary cache"), 0.1f));
    };
    const Tensor cos_cache = make_cache(shapes.first);
    const Tensor sin_cache = make_cache(shapes.second);
    EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length, nullptr,
                              nullptr, &cos_cache, &sin_cache),
                 std::invalid_argument);
    EXPECT_THROW((void)naive(node, query, key, value, seqlens_k, total_sequence_length, nullptr,
                             nullptr, &cos_cache, &sin_cache),
                 std::invalid_argument);
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsRotaryPositionOutOfCacheBounds) {
  const NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/true, /*with_rotary=*/true,
                                     /*with_present=*/false);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {1, 1, 32}, std::vector<float>(32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {1, 1, 16}, std::vector<float>(16, 0.1f));
  // Past length 10 puts the current token's rotary position (10) at or past
  // a cos_cache/sin_cache with only 8 rows (max_sequence_length=8).
  const Tensor past_key = Tensor::FromFloat("", {1, 2, 10, 8}, std::vector<float>(160, 0.1f));
  const Tensor past_value = Tensor::FromFloat("", {1, 2, 10, 8}, std::vector<float>(160, 0.1f));
  const Tensor cos_cache = Tensor::FromFloat("", {8, 4}, std::vector<float>(32, 0.1f));
  const Tensor sin_cache = Tensor::FromFloat("", {8, 4}, std::vector<float>(32, 0.1f));
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {10});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {11});
  EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length, &past_key,
                            &past_value, &cos_cache, &sin_cache),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, AcceptsSeqlensKColumnButNotRow) {
  const NodeProto node = MakeGqaNode(2, 1, false, false, false);
  onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
  const Tensor query =
      Tensor::FromFloat("", {2, 2, 4}, {1, 0, 0, 1, 0, 1, 1, 0, 2, 0, 0, 2, 0, 2, 2, 0});
  const Tensor key = Tensor::FromFloat("", {2, 2, 2}, {1, 0, 0, 1, 0, 1, 1, 0});
  const Tensor value = Tensor::FromFloat("", {2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  const Tensor total_length = Tensor::FromInt32("", {}, {2});
  const Tensor vector_lengths = Tensor::FromInt32("", {2}, {1, 1});
  const Tensor column_lengths = Tensor::FromInt32("", {2, 1}, {1, 1});
  const Tensor row_lengths = Tensor::FromInt32("", {1, 2}, {1, 1});
  const Tensor expected = naive(node, query, key, value, vector_lengths, total_length);
  ExpectFloatingTensorsNear(optimized(node, query, key, value, column_lengths, total_length),
                            expected, 1e-5f);
  ExpectFloatingTensorsNear(naive(node, query, key, value, column_lengths, total_length), expected,
                            1e-5f);
  EXPECT_THROW((void)optimized(node, query, key, value, row_lengths, total_length),
               std::invalid_argument);
  EXPECT_THROW((void)naive(node, query, key, value, row_lengths, total_length),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RejectsNonUniformSeqlensK) {
  const NodeProto node = MakeGqaNode(4, 2, /*with_cache=*/false, /*with_rotary=*/false,
                                     /*with_present=*/false);
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  const Tensor query = Tensor::FromFloat("", {2, 3, 32}, std::vector<float>(2 * 3 * 32, 0.1f));
  const Tensor key = Tensor::FromFloat("", {2, 3, 16}, std::vector<float>(2 * 3 * 16, 0.1f));
  const Tensor value = Tensor::FromFloat("", {2, 3, 16}, std::vector<float>(2 * 3 * 16, 0.1f));
  // Every batch entry must equal total_sequence_length - 1 == 2; the second
  // batch is inconsistent.
  const Tensor seqlens_k = Tensor::FromInt32("", {2}, {2, 1});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {3});
  EXPECT_THROW((void)kernel(node, query, key, value, seqlens_k, total_sequence_length),
               std::invalid_argument);
}

TEST(OnnxLightGroupQueryAttentionKernel, RegisteredKernelRunsThroughRuntimeContext) {
  onnx_light_cpu::RegisterAllKernels();
  const NodeProto node = MakeGqaNode(2, 1, /*with_cache=*/false, /*with_rotary=*/false,
                                     /*with_present=*/false);
  rt_ns::RuntimeContext rt(MakeCtx());
  rt.tensors()["query"] = Tensor::FromFloat("query", {1, 2, 8}, std::vector<float>(16, 0.1f));
  rt.tensors()["key"] = Tensor::FromFloat("key", {1, 2, 4}, std::vector<float>(8, 0.1f));
  rt.tensors()["value"] = Tensor::FromFloat("value", {1, 2, 4}, std::vector<float>(8, 0.1f));
  rt.tensors()["seqlens_k"] = Tensor::FromInt32("seqlens_k", {1}, {1});
  rt.tensors()["total_sequence_length"] = Tensor::FromInt32("total_sequence_length", {}, {2});
  onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
  kernel.Run(rt);
  ASSERT_TRUE(rt.tensors().count("output"));
  const Tensor &output = rt.tensors().at("output");
  ASSERT_EQ(output.shape.size(), 3u);
  EXPECT_EQ(output.shape[0], 1);
  EXPECT_EQ(output.shape[1], 2);
  EXPECT_EQ(output.shape[2], 8);
}

TEST(OnnxLightGroupQueryAttentionKernel, PackedQkvRunsThroughRuntimeContext) {
  NodeProto node = MakeGqaNode(2, 1, false, false, true);
  node.ref_input()[1] = "";
  node.ref_input()[2] = "";
  const auto check = [&](auto &kernel) {
    rt_ns::RuntimeContext rt(MakeCtx());
    rt.tensors()["query"] =
        Tensor::FromFloat("query", {1, 2, 16}, {1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 2, 3, 4, 5,
                                                0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 6, 7, 8, 9});
    rt.tensors()["seqlens_k"] = Tensor::FromInt32("seqlens_k", {1}, {1});
    rt.tensors()["total_sequence_length"] = Tensor::FromInt32("total_sequence_length", {}, {2});
    kernel.Run(rt);
    EXPECT_EQ(rt.tensors().at("output").shape, rt_ns::Shape({1, 2, 8}));
    EXPECT_EQ(rt.tensors().at("present_key").shape, rt_ns::Shape({1, 1, 2, 4}));
    EXPECT_EQ(rt.tensors().at("present_value").shape, rt_ns::Shape({1, 1, 2, 4}));
    EXPECT_EQ(rt.tensors().at("present_value").AsFloat()[0], 2);
    EXPECT_EQ(rt.tensors().at("present_value").AsFloat()[4], 6);
  };
  onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
  check(optimized);
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
  check(naive);
}

TEST(OnnxLightGroupQueryAttentionKernel, BothKernelsRejectInvalidLocalWindows) {
  const Tensor query = Tensor::FromFloat("", {1, 1, 2}, {0.0f, 0.0f});
  const Tensor key = Tensor::FromFloat("", {1, 1, 2}, {0.0f, 0.0f});
  const Tensor value = Tensor::FromFloat("", {1, 1, 2}, {1.0f, 2.0f});
  const Tensor seqlens_k = Tensor::FromInt32("", {1}, {0});
  const Tensor total_sequence_length = Tensor::FromInt32("", {}, {1});
  auto check = [&](const NodeProto &node) {
    EXPECT_THROW(
        {
          onnx_light_cpu::GroupQueryAttentionKernel kernel(node, MakeCtx());
          (void)kernel(node, query, key, value, seqlens_k, total_sequence_length);
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
          onnx_light_cpu::NaiveGroupQueryAttentionKernel kernel(node, MakeCtx());
          (void)kernel(node, query, key, value, seqlens_k, total_sequence_length);
        },
        std::invalid_argument);
  };
  const NodeProto base = MakeGqaNode(1, 1, false, false, false);
  for (std::int64_t window :
       {std::int64_t{0}, std::int64_t{-2}, std::numeric_limits<std::int64_t>::min(),
        static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1,
        std::numeric_limits<std::int64_t>::max()}) {
    SCOPED_TRACE(window);
    NodeProto node = base;
    AddIntAttribute(node, "local_window_size", window);
    check(node);
  }
  NodeProto wrong_type = base;
  AddFloatAttribute(wrong_type, "local_window_size", 2.0f);
  check(wrong_type);
  NodeProto missing_value = base;
  auto *attribute = missing_value.add_attribute();
  attribute->set_name("local_window_size");
  attribute->set_type(ONNX_LIGHT_NAMESPACE::AttributeProto::INT);
  check(missing_value);
  for (std::int64_t causal : {0, 2, -1}) {
    SCOPED_TRACE(causal);
    NodeProto noncausal = base;
    AddIntAttribute(noncausal, "local_window_size", 1);
    AddIntAttribute(noncausal, "causal", causal);
    check(noncausal);
  }
}

TEST(OnnxLightGroupQueryAttentionKernel, BothKernelsRunLocalWindowThroughRuntimeContext) {
  onnx_light_cpu::RegisterAllKernels();
  NodeProto node = MakeGqaNode(2, 1, false, false, true);
  AddIntAttribute(node, "local_window_size", 2);
  auto check = [&](auto &kernel) {
    rt_ns::RuntimeContext rt(MakeCtx());
    rt.tensors()["query"] = Tensor::FromFloat("query", {1, 3, 4}, std::vector<float>(12));
    rt.tensors()["key"] = Tensor::FromFloat("key", {1, 3, 2}, std::vector<float>(6));
    rt.tensors()["value"] =
        Tensor::FromFloat("value", {1, 3, 2}, {2.0f, -2.0f, 4.0f, -4.0f, 8.0f, -8.0f});
    rt.tensors()["seqlens_k"] = Tensor::FromInt32("seqlens_k", {1}, {2});
    rt.tensors()["total_sequence_length"] = Tensor::FromInt32("total_sequence_length", {}, {3});
    kernel.Run(rt);
    ASSERT_TRUE(rt.tensors().count("output"));
    const Tensor &output = rt.tensors().at("output");
    const std::vector<float> expected = {2, -2, 2, -2, 3, -3, 3, -3, 6, -6, 6, -6};
    ASSERT_EQ(output.element_count(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(output.AsFloat()[i], expected[i], 1e-5f);
    }
    ASSERT_TRUE(rt.tensors().count("present_key"));
    ASSERT_TRUE(rt.tensors().count("present_value"));
    EXPECT_EQ(rt.tensors().at("present_key").shape, (rt_ns::Shape{1, 1, 3, 2}));
    EXPECT_EQ(rt.tensors().at("present_value").shape, (rt_ns::Shape{1, 1, 3, 2}));
  };
  onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
  check(optimized);
  onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
  check(naive);
}

TEST(OnnxLightGroupQueryAttentionKernel, SinkNormalizesWithoutContributingValue) {
  for (const DataType dtype : {DataType::FLOAT, DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    NodeProto node = MakeGqaNode(2, 1, false, false, false);
    node.ref_input()[11] = "head_sink";
    const Tensor query = MakeFloatingTensor(dtype, {1, 1, 2}, {0.0f, 0.0f});
    const Tensor key = MakeFloatingTensor(dtype, {1, 1, 1}, {0.0f});
    const Tensor value = MakeFloatingTensor(dtype, {1, 1, 1}, {4.0f});
    const Tensor sink = MakeFloatingTensor(dtype, {2}, {0.0f, 1.0f});
    const Tensor seqlens = Tensor::FromInt32("", {1}, {0});
    const Tensor total = Tensor::FromInt32("", {}, {1});
    const auto check = [&](auto &kernel) {
      const Tensor result =
          kernel(node, query, key, value, seqlens, total, nullptr, nullptr, nullptr, nullptr,
                 nullptr, nullptr, nullptr, nullptr, nullptr, &sink);
      EXPECT_NEAR(ReadFloatingElement(result, 0), 2.0f, 0.02f);
      EXPECT_NEAR(ReadFloatingElement(result, 1), 4.0f / (1.0f + std::exp(1.0f)), 0.02f);
      const auto invalid_sink = [&](const Tensor &invalid) {
        EXPECT_THROW((void)kernel(node, query, key, value, seqlens, total, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  &invalid),
                     std::invalid_argument);
      };
      invalid_sink(MakeFloatingTensor(dtype, {}, {0.0f}));
      invalid_sink(MakeFloatingTensor(dtype, {1}, {0.0f}));
      invalid_sink(Tensor::FromInt32("", {2}, {0, 1}));
    };
    onnx_light_cpu::GroupQueryAttentionKernel optimized(node, MakeCtx());
    onnx_light_cpu::NaiveGroupQueryAttentionKernel naive(node, MakeCtx());
    check(optimized);
    check(naive);
  }
}

} // namespace
