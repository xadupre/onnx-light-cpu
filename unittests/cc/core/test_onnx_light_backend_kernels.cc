// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// C++ unit test for the onnx-light-cpu kernels driven through onnx-light's
// regular backend-test API.
//
// The onnx-light-cpu backend test *cases* live in a dedicated library
// (``lib_onnx_light_cpu_backend_test``) which merely *registers* them into
// onnx-light's shared backend test case registry. This unit test:
//
//   1. registers those new backend test cases
//      (``RegisterCpuKernelBackendTestCases``),
//   2. registers the accelerated kernels
//      (``onnx_light_cpu::RegisterAllKernels``), and
//   3. drives each registered case through onnx-light's regular runtime API
//      (``CollectTestCases`` + ``RuntimeContext`` / ``SubgraphSession``),
//      checking the model output — produced by the onnx-light-cpu kernel the
//      runtime dispatched to — matches the reference output shipped with the
//      case, via onnx-light's public ``CompareTensors`` helper (see
//      ``CompareTensor``).
//
// The runtime resolves each node by ``(domain, op_type)`` to whatever kernel is
// registered, so registering the onnx-light-cpu kernels means these cases
// exercise the accelerated kernels end to end, exactly like a model run through
// onnx-light itself.

#include "ml_cpu_compute/math/binary/binary_manifest.h"
#include "onnx_light_cpu/backend_test/backend_correctness_runner.h"
#include "onnx_light_cpu/backend_test/cases/math/benchmark_helpers.h"
#include "onnx_light_cpu/backend_test/collect_test_cases.h"
#include "onnx_light_cpu/kernels/attention/linear_attention_kernel.h"
#include "onnx_light_cpu/kernels/math/abs_kernel.h"
#include "onnx_light_cpu/kernels/math/gemm_kernel.h"
#include "onnx_light_cpu/kernels/math/reduce_sum_kernel.h"
#include "onnx_light_cpu/kernels/register_kernels.h"
#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"
#include "onnx_light_cpu/shapes/com_microsoft/shape_inference.h"

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/kernels/tensor_compare.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/kernels/kernels/reduction/include_reduction_kernels.h"
#include "onnx_proto/onnx_helper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::CollectTestCases;
using core::backend_test::DataSet;
using core::backend_test::TestCase;
using core::runtime::CompareTensors;
using core::runtime::DefaultOpset;
using core::runtime::KernelContext;
using core::runtime::RegisterModelFunctions;
using core::runtime::RuntimeContext;
using core::runtime::SubgraphSession;
using core::runtime::Tensor;
using core::runtime::TensorComparison;
using core::runtime::Tensors;

class TestCaseUnloadGuard {
public:
  explicit TestCaseUnloadGuard(TestCase &test_case) : test_case_(test_case) {}

  ~TestCaseUnloadGuard() {
    if (test_case_.materialized()) {
      test_case_.unload();
    }
  }

  TestCaseUnloadGuard(const TestCaseUnloadGuard &) = delete;
  TestCaseUnloadGuard &operator=(const TestCaseUnloadGuard &) = delete;

private:
  TestCase &test_case_;
};

const std::array<std::string_view, 7> kBinaryShapeTags = {
    "contiguous",   "left_scalar",     "right_scalar", "repeated_block",
    "inner_vector", "outer_broadcast", "general",
};

// TreeEnsemble's pre-existing v5 corpus names use the legacy "float" and
// "double" type tags.
const std::array<std::string_view, 21> kDataTypeNameTags = {
    "bool",   "float",  "float16", "bfloat16", "float32", "float64", "double",
    "int8",   "uint8",  "int16",   "uint16",   "int32",   "uint32",  "int64",
    "uint64", "string", "strings", "complex",  "float8",  "int4",    "uint4",
};

// Case names use 'x' to delimit paired input types, such as "int8xuint8".
bool IsDataTypeNameTag(std::string_view name, std::string_view tag) {
  if (tag.empty() || tag.size() > name.size()) {
    return false;
  }
  size_t position = name.find(tag);
  while (position != std::string_view::npos) {
    const size_t end = position + tag.size();
    const bool starts_tag = position == 0 || name[position - 1] == '_' || name[position - 1] == 'x';
    const bool ends_tag = end == name.size() || name[end] == '_' || name[end] == 'x';
    if (starts_tag && ends_tag) {
      return true;
    }
    position = name.find(tag, position + 1);
  }
  return false;
}

bool ContainsDataTypeName(std::string_view name) {
  return std::any_of(kDataTypeNameTags.begin(), kDataTypeNameTags.end(),
                     [name](std::string_view tag) { return IsDataTypeNameTag(name, tag); });
}

std::string Lowercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

std::string BinaryTypeSuffix(ml_cpu_compute::DataType type) {
  switch (type) {
  case ml_cpu_compute::DataType::BOOL:
    return "bool";
  case ml_cpu_compute::DataType::FLOAT:
    return "float32";
  case ml_cpu_compute::DataType::DOUBLE:
    return "float64";
  case ml_cpu_compute::DataType::FLOAT16:
    return "float16";
  case ml_cpu_compute::DataType::BFLOAT16:
    return "bfloat16";
  case ml_cpu_compute::DataType::INT8:
    return "int8";
  case ml_cpu_compute::DataType::INT16:
    return "int16";
  case ml_cpu_compute::DataType::INT32:
    return "int32";
  case ml_cpu_compute::DataType::INT64:
    return "int64";
  case ml_cpu_compute::DataType::UINT8:
    return "uint8";
  case ml_cpu_compute::DataType::UINT16:
    return "uint16";
  case ml_cpu_compute::DataType::UINT32:
    return "uint32";
  case ml_cpu_compute::DataType::UINT64:
    return "uint64";
  case ml_cpu_compute::DataType::STRING:
    return "string";
  default:
    throw std::invalid_argument("unsupported binary type");
  }
}

bool IsBinaryNonCommutative(ml_cpu_compute::BinaryOperator op) {
  using ml_cpu_compute::BinaryOperator;
  switch (op) {
  case ml_cpu_compute::BinaryOperator::kSub:
  case ml_cpu_compute::BinaryOperator::kDiv:
  case ml_cpu_compute::BinaryOperator::kPow:
  case ml_cpu_compute::BinaryOperator::kGreater:
  case ml_cpu_compute::BinaryOperator::kGreaterOrEqual:
  case ml_cpu_compute::BinaryOperator::kLess:
  case ml_cpu_compute::BinaryOperator::kLessOrEqual:
  case ml_cpu_compute::BinaryOperator::kBitShift:
    return true;
  default:
    return false;
  }
}

std::vector<TestCase> CollectCpuCases(const std::string &op_type,
                                      core::backend_test::TestMode mode) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  std::vector<TestCase> filtered;
  std::vector<TestCase> cases = CollectTestCases(op_type, /*include_big=*/false, mode);
  for (TestCase &tc : cases) {
    if (tc.name.rfind("test_cpu_", 0) == 0) {
      filtered.emplace_back(std::move(tc));
    }
  }
  return filtered;
}

std::int64_t DefaultModelOpsetVersion(const ModelProto &model) {
  for (const OperatorSetIdProto &opset : model.opset_import()) {
    if (opset.domain().empty() || opset.domain() == "ai.onnx") {
      return opset.version();
    }
  }
  throw std::invalid_argument("backend test model has no default-domain opset import");
}

// Compares a runtime output tensor against the reference output of a backend
// test case using onnx-light's public ``CompareTensors`` helper
// (``onnx_core/runtime/kernels/tensor_compare.h``) with the case's ``rtol``/``atol``.
void CompareTensor(const std::string &case_name, const Tensor &actual, const Tensor &expected,
                   double rtol, double atol, std::vector<std::string> &failures) {
  const TensorComparison result = CompareTensors(actual, expected, rtol, atol, /*equal_nan=*/true);
  if (!result.close) {
    failures.push_back(case_name + ": " + result.message);
  }
}

// Runs a single-node backend test case model through onnx-light's runtime and
// compares the produced output with the reference output. The runtime resolves
// the node to the registered onnx-light-cpu kernel. When ``compare`` is false
// (benchmark cases) only the output count is checked -- benchmark inputs are
// randomly drawn (e.g. negative values for ``Log`` produce NaN), so they are
// executed for timing coverage rather than numeric comparison.
void RunCaseThroughRuntime(const TestCase &tc, bool compare, std::vector<std::string> &failures,
                           std::vector<std::string> *used = nullptr) {
  const ModelProto &model = tc.model();
  const GraphProto &graph = model.ref_graph();
  for (const DataSet &ds : tc.data_sets()) {
    RuntimeContext rt(KernelContext(DefaultOpset(DefaultModelOpsetVersion(model))));
    rt.set_kernel_usage_enabled(used != nullptr);
    RegisterModelFunctions(model, rt);

    // SubgraphSession binds inputs by formal position, not by name.
    Tensors bindings;
    bindings.reserve(ds.inputs.size());
    for (const auto &input : graph.input()) {
      const auto found = std::find(ds.input_names.begin(), ds.input_names.end(), input.name());
      if (found == ds.input_names.end()) {
        break;
      }
      bindings.push_back(ds.inputs.at(found - ds.input_names.begin()));
    }
    if (bindings.size() != ds.inputs.size()) {
      throw std::runtime_error("data set inputs are not a prefix of the graph inputs");
    }

    SubgraphSession session(graph);
    const Tensors outputs = session.Run(std::move(bindings), rt);
    if (used != nullptr) {
      const auto names = rt.GetKernelUsage();
      used->insert(used->end(), names.begin(), names.end());
    }

    if (!ds.expected_outputs_generated) {
      if (compare) {
        failures.push_back(tc.name + ": TEST case omitted expected outputs");
      }
      continue;
    }
    if (outputs.size() != ds.outputs.size()) {
      failures.push_back(tc.name + ": output count mismatch");
      continue;
    }
    if (!compare) {
      continue;
    }
    for (size_t i = 0; i < ds.outputs.size(); ++i) {
      CompareTensor(tc.name, outputs[i], ds.outputs[i], tc.rtol, tc.atol, failures);
    }
  }
}

// Registers the onnx-light-cpu backend test cases and kernels, then runs every
// ``test_cpu_*`` case for ``op_type`` (in the given ``mode``) through the
// runtime, collecting failures. Correctness (``TEST``) cases have their outputs
// compared; benchmark (``BENCHMARK``) cases are only executed.
std::vector<std::string>
RunCpuBackendCases(const std::string &op_type, core::backend_test::TestMode mode,
                   const std::string &case_name = {},
                   onnx_light_cpu::MicrosoftKernelImplementation microsoft_implementation =
                       onnx_light_cpu::MicrosoftKernelImplementation::OPTIMIZED,
                   std::vector<std::string> *used = nullptr) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  onnx_kernels::RegisterKernelFunctions();
  onnx_light_cpu::RegisterAllKernels(microsoft_implementation);

  const bool compare = mode == core::backend_test::TestMode::TEST;
  std::vector<std::string> failures;
  std::vector<TestCase> cases = CollectTestCases(op_type, /*include_big=*/false, mode);
  size_t cpu_cases = 0;
  for (TestCase &tc : cases) {
    if (tc.name.rfind("test_cpu_", 0) != 0 || (!case_name.empty() && tc.name != case_name)) {
      continue;
    }
    TestCaseUnloadGuard unload_guard(tc);
    ++cpu_cases;
    try {
      RunCaseThroughRuntime(tc, compare, failures, used);
    } catch (const std::exception &e) {
      failures.push_back(tc.name + ": " + e.what());
    }
  }
  if (cpu_cases == 0) {
    failures.push_back("no onnx-light-cpu backend test cases registered for " + op_type);
  }
  return failures;
}

std::string Describe(const std::vector<std::string> &failures) {
  std::string message;
  for (const std::string &failure : failures) {
    message += failure;
    message += '\n';
  }
  return message;
}

size_t CountCpuCasesAtMlOpset5(const std::string &op_type) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  std::vector<TestCase> cases =
      CollectTestCases(op_type, /*include_big=*/false, core::backend_test::TestMode::TEST);
  size_t count = 0;
  for (TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_", 0) != 0) {
      continue;
    }
    TestCaseUnloadGuard unload_guard(test_case);
    ++count;
    bool found_ml = false;
    for (const OperatorSetIdProto &opset : test_case.model().opset_import()) {
      if (opset.domain() == "ai.onnx.ml") {
        EXPECT_EQ(opset.version(), 5) << test_case.name;
        found_ml = true;
      }
    }
    EXPECT_TRUE(found_ml) << test_case.name;
  }
  return count;
}

TEST(OnnxLightBackendKernels, AbsRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Abs", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MeanVarianceNormalizationOpset29EpsilonRunsThroughRuntime) {
  onnx_kernels::RegisterKernelFunctions();
  onnx_light_cpu::RegisterAllKernels();
  auto cases =
      CollectTestCases("MeanVarianceNormalization", false, core::backend_test::TestMode::TEST);
  const auto found = std::find_if(cases.begin(), cases.end(), [](const TestCase &tc) {
    return tc.name == "test_cc_mvn_epsilon";
  });
  ASSERT_NE(found, cases.end());
  TestCaseUnloadGuard unload_guard(*found);
  std::vector<std::string> failures;
  std::vector<std::string> used;
  RunCaseThroughRuntime(*found, true, failures, &used);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
  EXPECT_NE(std::find(used.begin(), used.end(), "onnx_light_cpu::MeanVarianceNormalization"),
            used.end());
}

TEST(OnnxLightBackendKernels, LinearAttentionPoliciesRunIndependentMicrosoftKernels) {
  using onnx_light_cpu::MicrosoftKernelImplementation;
  for (const auto policy :
       {MicrosoftKernelImplementation::NAIVE, MicrosoftKernelImplementation::OPTIMIZED}) {
    std::vector<std::string> used;
    const auto failures = RunCpuBackendCases("LinearAttention", core::backend_test::TestMode::TEST,
                                             {}, policy, &used);
    EXPECT_TRUE(failures.empty()) << Describe(failures);
    const std::string naive = "onnx_light_cpu::NaiveMicrosoftLinearAttention";
    const std::string optimized = "onnx_light_cpu::MicrosoftLinearAttention";
    const bool is_naive = policy == MicrosoftKernelImplementation::NAIVE;
    EXPECT_NE(std::find(used.begin(), used.end(), is_naive ? naive : optimized), used.end());
    EXPECT_EQ(std::find(used.begin(), used.end(), is_naive ? optimized : naive), used.end());
  }
}

TEST(OnnxLightBackendKernels, MicrosoftLinearAttentionLowPrecisionCasesPreserveGraphTypes) {
  onnx_light_cpu::RegisterMicrosoftShapeAndMemoryFunctions();
  onnx_light_cpu::RegisterAllKernels();
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  auto cases = CollectTestCases("LinearAttention", false, core::backend_test::TestMode::TEST);
  for (const auto data_type :
       {core::runtime::DataType::FLOAT16, core::runtime::DataType::BFLOAT16}) {
    for (const std::string rule : {"linear", "gated", "delta", "gated_delta_past"}) {
      const auto name = "test_graph_microsoft_linear_attention_" + rule + "_" +
                        onnx_light_cpu::backend_test::DataTypeSuffix(data_type);
      SCOPED_TRACE(name);
      const auto found = std::find_if(cases.begin(), cases.end(),
                                      [&name](const TestCase &tc) { return tc.name == name; });
      ASSERT_NE(found, cases.end());
      EXPECT_FALSE(found->materialized());
      TestCaseUnloadGuard unload_guard(*found);
      const auto &model = found->model();
      const auto &node = model.ref_graph().node(0);
      ASSERT_EQ(node.domain(), "com.microsoft");
      ASSERT_EQ(found->data_sets().size(), 1U);
      const auto &data = found->data_sets()[0];
      ASSERT_TRUE(data.expected_outputs_generated);
      ASSERT_EQ(data.outputs.size(), 2U);
      core::builder::GraphBuilder builder(name, [](const std::string &op) {
        return onnx_light_cpu::GetMicrosoftOpSchemasWithHistory(op, false);
      });
      for (const auto &opset : model.opset_import()) {
        builder.SetOpsetVersion(opset.domain(), opset.version());
      }
      for (const auto &input : data.inputs) {
        EXPECT_EQ(input.data_type, data_type);
      }
      for (const auto &input : model.ref_graph().input()) {
        builder.MakeInput(input);
      }
      builder.MakeNode(node.op_type(),
                       std::vector<std::string>(node.input().begin(), node.input().end()),
                       std::vector<std::string>(node.output().begin(), node.output().end()),
                       node.domain(), node.name(), node.attribute());
      for (std::size_t index = 0; index < data.outputs.size(); ++index) {
        const auto &output = data.outputs[index];
        const std::string &output_name = data.output_names.at(index);
        EXPECT_EQ(output.data_type, data_type);
        const auto &inferred = builder.GetShape(output_name);
        EXPECT_EQ(inferred.Dtype(), core::symbolic::DataTypeToTensorType(data_type));
        ASSERT_EQ(inferred.Shape().Rank(), output.shape.size());
        for (std::size_t i = 0; i < output.shape.size(); ++i) {
          EXPECT_EQ(inferred.Shape()[i], core::symbolic::SymDim(output.shape[i]));
        }
        builder.MakeOutput(output_name);
      }
      const auto exported = builder.ToModel();
      for (const auto &output : exported.ref_graph().output()) {
        EXPECT_EQ(output.type().tensor_type().elem_type(), static_cast<std::int32_t>(data_type));
      }
      std::vector<std::string> failures;
      EXPECT_THROW(RunCaseThroughRuntime(*found, true, failures), std::invalid_argument);
      EXPECT_TRUE(failures.empty()) << Describe(failures);
    }
  }
}

TEST(OnnxLightBackendKernels, LinearAttention29TrajectoryDoesNotRoundLiveState) {
  NodeProto node;
  node.set_op_type("LinearAttention");
  for (const char *name : {"query", "key", "value"}) {
    node.add_input(name);
  }
  for (const char *name : {"output", "present_state", "states"}) {
    node.add_output(name);
  }
  AddAttribute(node, "update_rule", std::string("linear"));
  AddAttribute(node, "q_num_heads", std::int64_t{1});
  AddAttribute(node, "kv_num_heads", std::int64_t{1});

  using core::runtime::DataType;
  using onnx_light_cpu::backend_test::MakeTensor;
  for (const auto type : {DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(onnx_light_cpu::backend_test::DataTypeSuffix(type));
    const float step = type == DataType::FLOAT16 ? 0x1p-12f : 0x1p-9f;
    RuntimeContext runtime{KernelContext{DefaultOpset(29)}};
    runtime.Set("query", MakeTensor(type, {1, 4, 1}, {1, 1, 1, 1}));
    runtime.Set("key", runtime.Get("query"));
    runtime.Set("value", MakeTensor(type, {1, 4, 1}, {1, step, step, step}));
    onnx_light_cpu::LinearAttentionKernel kernel{runtime.kernel_ctx()};
    kernel.set_node(node);
    kernel.Run(runtime);

    const auto final_state = MakeTensor(type, {1, 1, 1, 1}, {1 + 4 * step});
    const auto snapshots = MakeTensor(type, {1, 4, 1, 1, 1}, {1, 1, 1, 1 + 4 * step});
    std::vector<std::string> failures;
    CompareTensor("present_state", runtime.Get("present_state"), final_state, 0, 0, failures);
    CompareTensor("states", runtime.Get("states"), snapshots, 0, 0, failures);
    EXPECT_TRUE(failures.empty()) << Describe(failures);
  }
}

TEST(OnnxLightBackendKernels, LinearAttentionCompactValueHeadsRequireOpset29) {
  NodeProto node;
  node.set_op_type("LinearAttention");
  for (const char *name : {"query", "key", "value"}) {
    node.add_input(name);
  }
  node.add_output("output");
  AddAttribute(node, "update_rule", std::string("linear"));
  AddAttribute(node, "q_num_heads", std::int64_t{1});
  AddAttribute(node, "kv_num_heads", std::int64_t{1});
  AddAttribute(node, "v_num_heads", std::int64_t{2});
  for (const std::int64_t version : {27, 29}) {
    SCOPED_TRACE(version);
    RuntimeContext runtime{KernelContext{DefaultOpset(version)}};
    runtime.Set("query", Tensor::FromFloat({1, 1, 1}, {1}));
    runtime.Set("key", Tensor::FromFloat({1, 1, 1}, {1}));
    runtime.Set("value", Tensor::FromFloat({1, 1, 2}, {2, 3}));
    onnx_light_cpu::LinearAttentionKernel kernel{runtime.kernel_ctx()};
    kernel.set_node(node);
    if (version == 27) {
      EXPECT_THROW(kernel.Run(runtime), std::invalid_argument);
    } else {
      ASSERT_NO_THROW(kernel.Run(runtime));
      const auto expected = Tensor::FromFloat({1, 1, 2}, {2, 3});
      const auto result =
          CompareTensors(runtime.Get("output"), expected, 0, 0, /*equal_nan=*/false);
      EXPECT_TRUE(result.close) << result.message;
    }
  }
}

TEST(OnnxLightBackendKernels, AllRegisteredKernelsPassRegularBackendCorrectnessCorpus) {
  const onnx_light_cpu::backend_test::BackendCorrectnessReport report =
      onnx_light_cpu::backend_test::RunBackendCorrectnessTests();
  EXPECT_EQ(report.executed, report.passed) << report.Describe();
  EXPECT_TRUE(report.failed.empty()) << report.Describe();
  for (const std::string &name :
       {"test_cc_scatternd_add", "test_cc_scatternd_multiply", "test_cc_scatternd_max",
        "test_cc_scatternd_min", "test_cc_scatternd_max_with_element_indices",
        "test_cc_scatternd_min_with_element_indices"}) {
    const auto skipped =
        std::find_if(report.skipped.begin(), report.skipped.end(), [&name](const auto &result) {
          return result.op_type == "ScatterND" && result.case_name == name;
        });
    EXPECT_EQ(skipped, report.skipped.end()) << name;
  }
  for (const auto &skipped : report.skipped) {
    EXPECT_FALSE(skipped.op_type == "ScatterND" &&
                 skipped.case_name.rfind("test_cpu_scatternd_", 0) == 0)
        << skipped.case_name << ": " << skipped.reason;
  }
}

TEST(OnnxLightBackendKernels, ScatterNDCompositeFixturesRunThroughRuntime) {
  std::vector<std::string> used;
  const auto failures =
      RunCpuBackendCases("ScatterND", core::backend_test::TestMode::TEST, {},
                         onnx_light_cpu::MicrosoftKernelImplementation::OPTIMIZED, &used);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
  for (const std::string &name :
       {"onnx_light_cpu::Gather", "onnx_light_cpu::NonZero", "onnx_light_cpu::ScatterND"}) {
    EXPECT_NE(std::find(used.begin(), used.end(), name), used.end()) << name;
  }
}

TEST(OnnxLightBackendKernels, ComparisonAcceptsMatchingNaNsButRejectsUnexpectedNaNs) {
  const auto nan = Tensor::FromFloat({1}, {std::numeric_limits<float>::quiet_NaN()});
  const auto finite = Tensor::FromFloat({1}, {1.0f});
  std::vector<std::string> failures;
  CompareTensor("matching_nan", nan, nan, 0, 0, failures);
  EXPECT_TRUE(failures.empty());
  CompareTensor("unexpected_nan", nan, finite, 0, 0, failures);
  EXPECT_EQ(failures.size(), 1u);
  CompareTensor("missing_nan", finite, nan, 0, 0, failures);
  EXPECT_EQ(failures.size(), 2u);
}

TEST(OnnxLightBackendKernels, ExpRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Exp", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, LogRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Log", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SigmoidRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Sigmoid", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SoftmaxRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Softmax", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SwiGLURunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("SwiGLU", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, BiasGeluRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("BiasGelu", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, CDistRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("CDist", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MatMulNBitsRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("MatMulNBits", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, QMoERunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("QMoE", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, GroupQueryAttentionRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("GroupQueryAttention", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MultiHeadAttentionRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("MultiHeadAttention", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MicrosoftCorrectnessCasesRunWithNaiveRegistration) {
  for (const std::string &op_type :
       {"BiasGelu", "CDist", "CausalConvWithState", "GroupQueryAttention", "LinearAttention",
        "QMoE", "SkipSimplifiedLayerNormalization"}) {
    const auto failures = RunCpuBackendCases(op_type, core::backend_test::TestMode::TEST, {},
                                             onnx_light_cpu::MicrosoftKernelImplementation::NAIVE);
    EXPECT_TRUE(failures.empty()) << Describe(failures);
  }
  onnx_light_cpu::RegisterAllKernels();
}

TEST(OnnxLightBackendKernels, CausalConvPoliciesRunIndependentKernels) {
  using onnx_light_cpu::MicrosoftKernelImplementation;
  for (const auto policy :
       {MicrosoftKernelImplementation::NAIVE, MicrosoftKernelImplementation::OPTIMIZED}) {
    std::vector<std::string> used;
    const auto failures = RunCpuBackendCases("CausalConvWithState",
                                             core::backend_test::TestMode::TEST, {}, policy, &used);
    EXPECT_TRUE(failures.empty()) << Describe(failures);
    const bool naive = policy == MicrosoftKernelImplementation::NAIVE;
    const std::string reference = "onnx_light_cpu::NaiveCausalConvWithState";
    const std::string production = "onnx_light_cpu::CausalConvWithState";
    EXPECT_NE(std::find(used.begin(), used.end(), naive ? reference : production), used.end());
    EXPECT_EQ(std::find(used.begin(), used.end(), naive ? production : reference), used.end());
  }
  onnx_light_cpu::RegisterAllKernels();
}

TEST(OnnxLightBackendKernels, CausalConvBenchmarksDeclareLazyCountsAndRunThroughRuntime) {
  auto cases = CollectCpuCases("CausalConvWithState", core::backend_test::TestMode::BENCHMARK);
  ASSERT_EQ(cases.size(), 18U);
  onnx_light_cpu::RegisterAllKernels();
  std::vector<std::string> failures;
  for (auto &test_case : cases) {
    EXPECT_FALSE(test_case.materialized());
    const std::int64_t length = test_case.name.find("_l128_") != std::string::npos   ? 128
                                : test_case.name.find("_l513_") != std::string::npos ? 513
                                                                                     : 1;
    EXPECT_EQ(test_case.declared_input_element_counts,
              (std::vector<std::int64_t>{64 * length, 64 * 3}));
    EXPECT_EQ(test_case.declared_output_element_counts,
              (std::vector<std::int64_t>{64 * length, 64 * 2}));
    TestCaseUnloadGuard unload_guard(test_case);
    test_case.set_expected_outputs_generated(true);
    RunCaseThroughRuntime(test_case, true, failures);
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SkipSimplifiedLayerNormalizationRunsThroughRuntime) {
  EXPECT_EQ(CollectCpuCases("SkipSimplifiedLayerNormalization", core::backend_test::TestMode::TEST)
                .size(),
            15u);
  const auto failures =
      RunCpuBackendCases("SkipSimplifiedLayerNormalization", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SkipSimplifiedLayerNormalizationBenchmarksDeclareLazyCounts) {
  auto cases =
      CollectCpuCases("SkipSimplifiedLayerNormalization", core::backend_test::TestMode::BENCHMARK);
  ASSERT_EQ(cases.size(), 6u);
  onnx_light_cpu::RegisterAllKernels();
  std::vector<std::string> failures;
  for (auto &test_case : cases) {
    EXPECT_FALSE(test_case.materialized());
    const bool prefill = test_case.name.find("prefill") != std::string::npos;
    const std::int64_t count = (prefill ? 128 : 1) * 4096;
    std::vector<std::int64_t> input_counts{count, count, 4096};
    if (prefill) {
      input_counts.push_back(4096);
    }
    EXPECT_EQ(test_case.declared_input_element_counts, input_counts);
    EXPECT_EQ(test_case.declared_output_element_counts, (std::vector<std::int64_t>{count, count}));
    TestCaseUnloadGuard unload_guard(test_case);
    test_case.set_expected_outputs_generated(true);
    RunCaseThroughRuntime(test_case, true, failures);
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, NotRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Not", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

bool HasDefaultDomainNode(const ModelProto &model, const std::string &op_type) {
  const GraphProto &graph = model.ref_graph();
  return std::any_of(graph.node().begin(), graph.node().end(), [&op_type](const NodeProto &node) {
    return node.op_type() == op_type && (node.domain().empty() || node.domain() == "ai.onnx");
  });
}

TEST(OnnxLightBackendKernels, TensorCaseSelectionMatchesDomainAndOperator) {
  ModelProto model;
  GraphProto *graph = model.add_graph();
  NodeProto *node = graph->add_node();
  node->set_op_type("Cast");
  node->set_domain("ai.time");
  EXPECT_FALSE(HasDefaultDomainNode(model, "Cast"));
  node->set_domain("ai.onnx");
  EXPECT_TRUE(HasDefaultDomainNode(model, "Cast"));
  EXPECT_FALSE(HasDefaultDomainNode(model, "Gather"));
  EXPECT_THROW(DefaultModelOpsetVersion(model), std::invalid_argument);
  node->set_domain("");
  EXPECT_TRUE(HasDefaultDomainNode(model, "Cast"));
}

void CheckTensorRegularCases(const std::string &op_type) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  onnx_light_cpu::RegisterAllKernels();
  std::vector<TestCase> cases =
      CollectTestCases(op_type, /*include_big=*/false, core::backend_test::TestMode::TEST);
  ASSERT_FALSE(cases.empty());
  std::vector<std::string> failures;
  size_t selected = 0;
  for (TestCase &test_case : cases) {
    TestCaseUnloadGuard unload_guard(test_case);
    try {
      if (!HasDefaultDomainNode(test_case.model(), op_type)) {
        continue;
      }
      ++selected;
      RunCaseThroughRuntime(test_case, /*compare=*/true, failures);
    } catch (const std::exception &e) {
      failures.push_back(test_case.name + ": " + e.what());
    }
  }
  EXPECT_GT(selected, 0u) << op_type;
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, GatherRunsThroughRuntime) { CheckTensorRegularCases("Gather"); }

TEST(OnnxLightBackendKernels, NonZeroRunsThroughRuntime) {
  onnx_kernels::RegisterKernelFunctions();
  EXPECT_EQ(CollectCpuCases("NonZero", core::backend_test::TestMode::TEST).size(), 22u);
  const auto failures = RunCpuBackendCases("NonZero", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SliceRunsThroughRuntime) { CheckTensorRegularCases("Slice"); }

TEST(OnnxLightBackendKernels, ConcatRunsThroughRuntime) { CheckTensorRegularCases("Concat"); }

TEST(OnnxLightBackendKernels, TileRunsThroughRuntime) {
  EXPECT_EQ(CollectCpuCases("Tile", core::backend_test::TestMode::TEST).size(), 72u);
  CheckTensorRegularCases("Tile");
}

TEST(OnnxLightBackendKernels, SplitRunsThroughRuntime) {
  EXPECT_EQ(CollectCpuCases("Split", core::backend_test::TestMode::TEST).size(), 177u);
  CheckTensorRegularCases("Split");
}

TEST(OnnxLightBackendKernels, CastRunsThroughRuntime) { CheckTensorRegularCases("Cast"); }

TEST(OnnxLightBackendKernels, ReduceSumMatchesBuiltInAndRecordsCpuDispatch) {
  auto cases = CollectTestCases("ReduceSum", false, core::backend_test::TestMode::TEST);
  for (const std::string name :
       {"test_cc_reducesum_default_axes_keepdims", "test_cc_reducesum_keepdims",
        "test_cc_reducesum_do_not_keepdims", "test_cc_reducesum_negative_axes_keepdims",
        "test_reduce_sum_default_axes_keepdims_random", "test_cc_reducesum_empty_axes_input_noop",
        "test_cc_reducesum_empty_set", "test_cc_reducesum_empty_set_non_reduced_axis_zero",
        "test_cc_supported_dtype_ReduceSum_DOUBLE", "test_cc_reducesum_int64"}) {
    SCOPED_TRACE(name);
    const auto found = std::find_if(cases.begin(), cases.end(),
                                    [&name](const TestCase &tc) { return tc.name == name; });
    ASSERT_NE(found, cases.end());
    TestCaseUnloadGuard unload_guard(*found);
    const auto &model = found->model();
    const auto &graph = model.ref_graph();
    ASSERT_EQ(graph.node_size(), 1);
    const auto &node = graph.node(0);
    const KernelContext context(DefaultOpset(DefaultModelOpsetVersion(model)));
    ASSERT_FALSE(found->data_sets().empty());
    for (const DataSet &ds : found->data_sets()) {
      RuntimeContext builtin(context);
      RuntimeContext cpu(context);
      for (std::size_t i = 0; i < ds.inputs.size(); ++i) {
        builtin.Set(ds.input_names.at(i), ds.inputs[i]);
        cpu.Set(ds.input_names.at(i), ds.inputs[i]);
      }
      onnx_kernels::kernel::ReduceSum reference(context);
      reference.set_node(node);
      reference.Run(builtin);
      ASSERT_TRUE(onnx_light_cpu::RegisterKernelForSession(cpu, "", "ReduceSum"));
      cpu.set_kernel_usage_enabled(true);
      core::runtime::RunNode(node, cpu);
      EXPECT_EQ(cpu.GetKernelUsage(),
                (std::vector<std::string>{onnx_light_cpu::ReduceSumKernel::kName}));

      const auto &actual = cpu.Get(node.output(0));
      const auto result = CompareTensors(actual, builtin.Get(node.output(0)), found->rtol,
                                         found->atol, /*equal_nan=*/true);
      EXPECT_TRUE(result.close) << result.message;
    }
  }
}

TEST(OnnxLightBackendKernels, GemmRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Gemm", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, Gemm29UpstreamCasesRunThroughCpuKernel) {
  onnx_kernels::RegisterKernelFunctions();
  onnx_light_cpu::RegisterAllKernels();
  auto cases = CollectTestCases("Gemm", false, core::backend_test::TestMode::TEST);
  std::vector<std::string> failures;
  for (const std::string name :
       {"test_cc_gemm_linear_vector_no_bias", "test_cc_gemm_linear_vector_bias",
        "test_cc_gemm_linear_rank3_no_bias", "test_cc_gemm_linear_rank3_bias",
        "test_cc_gemm_linear_rank4_no_bias", "test_cc_gemm_linear_rank4_bias",
        "test_cc_gemm_linear_empty_batch_no_bias", "test_cc_gemm_linear_empty_batch_bias",
        "test_cc_gemm_linear_empty_features_no_bias", "test_cc_gemm_linear_empty_features_bias",
        "test_cc_gemm_high_rank_transpose"}) {
    SCOPED_TRACE(name);
    const auto found = std::find_if(cases.begin(), cases.end(),
                                    [&name](const TestCase &tc) { return tc.name == name; });
    ASSERT_NE(found, cases.end());
    TestCaseUnloadGuard unload_guard(*found);
    EXPECT_EQ(DefaultModelOpsetVersion(found->model()), 29);
    std::vector<std::string> used;
    ASSERT_NO_THROW(RunCaseThroughRuntime(*found, true, failures, &used));
    EXPECT_NE(std::find(used.begin(), used.end(), onnx_light_cpu::GemmKernel::kName), used.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, GemmCaseCollectionRetainsNoKernels) {
  const std::int64_t baseline = onnx_light_cpu::GemmKernel::ActiveInstanceCountForTesting();

  for (const core::backend_test::TestMode mode :
       {core::backend_test::TestMode::TEST, core::backend_test::TestMode::BENCHMARK}) {
    std::vector<TestCase> cases = CollectCpuCases("Gemm", mode);
    ASSERT_FALSE(cases.empty());
    EXPECT_EQ(onnx_light_cpu::GemmKernel::ActiveInstanceCountForTesting(), baseline);
    for (const TestCase &test_case : cases) {
      EXPECT_FALSE(test_case.materialized()) << test_case.name;
    }
  }

  std::vector<TestCase> cases = CollectCpuCases("Gemm", core::backend_test::TestMode::TEST);
  const auto found = std::find_if(cases.begin(), cases.end(), [](const TestCase &test_case) {
    return test_case.name == "test_cpu_gemm_float32";
  });
  ASSERT_NE(found, cases.end());
  found->Materialize();
  EXPECT_EQ(onnx_light_cpu::GemmKernel::ActiveInstanceCountForTesting(), baseline);
  found->unload();
  EXPECT_EQ(onnx_light_cpu::GemmKernel::ActiveInstanceCountForTesting(), baseline);
}

TEST(OnnxLightBackendKernels, MatMulRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("MatMul", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MatMulIntegerRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("MatMulInteger", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, QLinearMatMulRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("QLinearMatMul", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, VariadicElementwiseRunsThroughRuntime) {
  std::vector<std::string> failures;
  for (const char *op_type : {"Sum", "Mean", "Min", "Max"}) {
    const std::vector<std::string> op_failures =
        RunCpuBackendCases(op_type, core::backend_test::TestMode::TEST);
    failures.insert(failures.end(), op_failures.begin(), op_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, VariadicElementwiseBenchmarksRunThroughRuntime) {
  std::vector<std::string> failures;
  for (const auto &[op_type, case_name] :
       {std::pair{"Sum", "test_cpu_sum_n4096_3inputs_float32_benchmark"},
        {"Mean", "test_cpu_mean_n4096_3inputs_float32_benchmark"},
        {"Min", "test_cpu_min_n4096_3inputs_float32_benchmark"},
        {"Max", "test_cpu_max_n4096_3inputs_float32_benchmark"}}) {
    const std::vector<std::string> op_failures =
        RunCpuBackendCases(op_type, core::backend_test::TestMode::BENCHMARK, case_name);
    failures.insert(failures.end(), op_failures.begin(), op_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, RmsNormalizationRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("RMSNormalization", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SimplifiedLayerNormalizationRunsThroughRuntime) {
  EXPECT_EQ(
      CollectCpuCases("SimplifiedLayerNormalization", core::backend_test::TestMode::TEST).size(),
      1088u);
  CheckTensorRegularCases("SimplifiedLayerNormalization");
}

TEST(OnnxLightBackendKernels, SimplifiedLayerNormalizationBenchmarksAreLazyAndCorrect) {
  auto cases =
      CollectCpuCases("SimplifiedLayerNormalization", core::backend_test::TestMode::BENCHMARK);
  ASSERT_EQ(cases.size(), 96u);
  onnx_light_cpu::RegisterAllKernels();
  std::vector<std::string> failures;
  for (auto &test_case : cases) {
    EXPECT_FALSE(test_case.materialized());
    TestCaseUnloadGuard unload_guard(test_case);
    test_case.set_expected_outputs_generated(true);
    RunCaseThroughRuntime(test_case, true, failures);
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, StandardNormalizationKernelsRunThroughRuntime) {
  std::vector<std::string> failures;
  for (const char *op_type :
       {"BatchNormalization", "GroupNormalization", "InstanceNormalization", "LayerNormalization",
        "LpNormalization", "MeanVarianceNormalization"}) {
    const std::vector<std::string> op_failures =
        RunCpuBackendCases(op_type, core::backend_test::TestMode::TEST);
    failures.insert(failures.end(), op_failures.begin(), op_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, AttentionRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("Attention", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MicrosoftAttentionWhisperBenchmarksRunThroughRuntime) {
  for (const std::string &name : {"test_cpu_ms_attention_whisper_s128_float32_benchmark",
                                  "test_cpu_ms_attention_whisper_s512_float32_benchmark"}) {
    const auto failures =
        RunCpuBackendCases("Attention", core::backend_test::TestMode::BENCHMARK, name);
    EXPECT_TRUE(failures.empty()) << Describe(failures);
  }
}

TEST(OnnxLightBackendKernels, AttentionPriorityBenchmarksRunThroughRuntime) {
  std::vector<std::string> failures;
  for (const std::string &name :
       {"test_cpu_attention_opset23_rank4_mha_q1_kv128_hd64_none_stateless_float16_benchmark",
        "test_cpu_attention_opset23_rank4_mha_q8_kv128_hd64_none_stateless_float32_benchmark",
        "test_cpu_attention_opset23_rank4_gqa_q128_kv128_hd64_causal_stateless_bfloat16_benchmark",
        "test_cpu_attention_opset23_rank3_mha_q128_kv128_hd64_none_stateless_float32_benchmark",
        "test_cpu_attention_opset23_rank4_mha_q1_kv1024_hd64_none_internal_cache_bfloat16_"
        "benchmark",
        "test_cpu_attention_opset24_rank4_mha_q8_kv1024_hd64_causal_nonpad_float32_benchmark",
        "test_cpu_attention_llm_qwen3_8b_opset23_rank3_gqa_q1_kv128_hd128_qh32_kvh8_causal_"
        "internal_cache_float16_benchmark",
        "test_cpu_attention_llm_qwen3_6_27b_opset23_rank3_gqa_q1_kv128_hd256_qh24_kvh4_causal_"
        "internal_cache_float16_benchmark",
        "test_cpu_attention_llm_qwen3_6_35b_a3b_opset23_rank3_gqa_q128_kv128_hd256_qh16_kvh2_"
        "causal_stateless_float16_benchmark"}) {
    const std::vector<std::string> case_failures =
        RunCpuBackendCases("Attention", core::backend_test::TestMode::BENCHMARK, name);
    failures.insert(failures.end(), case_failures.begin(), case_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, BinaryElementwiseRunsThroughRuntime) {
  std::vector<std::string> failures;
  for (const auto &entry : ml_cpu_compute::GetBinaryManifest()) {
    const std::vector<std::string> op_failures =
        RunCpuBackendCases(std::string(entry.op_type), core::backend_test::TestMode::TEST);
    failures.insert(failures.end(), op_failures.begin(), op_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SignedBitShift28RunsUpstreamCases) {
  onnx_kernels::RegisterKernelFunctions();
  onnx_light_cpu::RegisterAllKernels();
  auto cases = CollectTestCases("BitShift", false, core::backend_test::TestMode::TEST);
  for (const std::string_view name :
       {"test_bitshift_left_int16", "test_bitshift_left_int8_overflow",
        "test_bitshift_right_int32_negative_input", "test_bitshift_right_int8_negative_shift"}) {
    SCOPED_TRACE(name);
    const auto found = std::find_if(cases.begin(), cases.end(),
                                    [name](const TestCase &tc) { return tc.name == name; });
    ASSERT_NE(found, cases.end());
    TestCaseUnloadGuard unload_guard(*found);
    std::vector<std::string> failures;
    std::vector<std::string> used;
    RunCaseThroughRuntime(*found, true, failures, &used);
    EXPECT_TRUE(failures.empty()) << Describe(failures);
    EXPECT_NE(std::find(used.begin(), used.end(), "onnx_light_cpu::BitShift"), used.end());
  }
}

TEST(OnnxLightBackendKernels, BinaryElementwiseCorpusCoversTypesShapesAndSwapCases) {
  for (const auto &entry : ml_cpu_compute::GetBinaryManifest()) {
    const std::vector<TestCase> cases =
        CollectCpuCases(std::string(entry.op_type), core::backend_test::TestMode::TEST);
    ASSERT_FALSE(cases.empty()) << entry.op_type;
    const std::string op_prefix = "test_cpu_" + Lowercase(std::string(entry.op_type)) + "_";
    for (std::string_view tag : kBinaryShapeTags) {
      EXPECT_TRUE(std::any_of(cases.begin(), cases.end(),
                              [&](const TestCase &test_case) {
                                return test_case.name.rfind(op_prefix, 0) == 0 &&
                                       test_case.name.find("_" + std::string(tag) + "_") !=
                                           std::string::npos;
                              }))
          << entry.op_type << " missing tag " << tag;
    }
    for (const auto &signature : entry.signatures) {
      const std::string type_tag = BinaryTypeSuffix(signature.left) + "x" +
                                   BinaryTypeSuffix(signature.right) + "_to_" +
                                   BinaryTypeSuffix(signature.output);
      EXPECT_TRUE(std::any_of(cases.begin(), cases.end(),
                              [&](const TestCase &test_case) {
                                return test_case.name.rfind(op_prefix, 0) == 0 &&
                                       test_case.name.find(type_tag) != std::string::npos;
                              }))
          << entry.op_type << " missing signature " << type_tag;
      if (IsBinaryNonCommutative(entry.op)) {
        EXPECT_TRUE(std::any_of(cases.begin(), cases.end(),
                                [&](const TestCase &test_case) {
                                  return test_case.name.rfind(op_prefix, 0) == 0 &&
                                         test_case.name.find(type_tag) != std::string::npos &&
                                         test_case.name.ends_with("_swapped");
                                }))
            << entry.op_type << " missing swapped signature " << type_tag;
      }
    }
    if (entry.op == ml_cpu_compute::BinaryOperator::kBitShift) {
      EXPECT_TRUE(std::any_of(cases.begin(), cases.end(), [](const TestCase &test_case) {
        return test_case.name.find("_left") != std::string::npos;
      }));
      EXPECT_TRUE(std::any_of(cases.begin(), cases.end(), [](const TestCase &test_case) {
        return test_case.name.find("_right") != std::string::npos;
      }));
    }
  }
}

TEST(OnnxLightBackendKernels, TreeEnsembleCorpusRegistersOnlyMlOpset5) {
  EXPECT_GE(CountCpuCasesAtMlOpset5("TreeEnsemble"), 36U);
  EXPECT_EQ(CountCpuCasesAtMlOpset5("TreeEnsembleRegressor"), 4U);
  EXPECT_EQ(CountCpuCasesAtMlOpset5("TreeEnsembleClassifier"), 2U);
}

TEST(OnnxLightBackendKernels, TreeEnsembleCorpusCoversAllFloatTypes) {
  const std::vector<TestCase> cases =
      CollectCpuCases("TreeEnsemble", core::backend_test::TestMode::TEST);
  for (std::string_view suffix : {"_float16", "_float32", "_float64"}) {
    EXPECT_TRUE(std::any_of(cases.begin(), cases.end(), [suffix](const TestCase &test_case) {
      return test_case.name.ends_with(suffix);
    })) << suffix;
  }
}

TEST(OnnxLightBackendKernels, TreeEnsembleRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("TreeEnsemble", core::backend_test::TestMode::TEST);
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, TreeEnsembleBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("TreeEnsemble", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_treeensemble_t10_f4_b1_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, TreeEnsembleBenchmarkCoversPriorityDimensions) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  const std::vector<TestCase> cases = CollectTestCases("TreeEnsemble", /*include_big=*/false,
                                                       core::backend_test::TestMode::BENCHMARK);
  std::set<std::string> names;
  for (const TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_treeensemble_", 0) == 0) {
      EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
    }
  }
  EXPECT_EQ(names.size(), 5U);
  EXPECT_TRUE(names.contains("test_cpu_treeensemble_t10_f4_b1_float32_benchmark"));
  EXPECT_TRUE(names.contains("test_cpu_treeensemble_t100_f64_b8_float32_benchmark"));
  EXPECT_TRUE(names.contains("test_cpu_treeensemble_t1000_f1024_b32_float32_benchmark"));
  EXPECT_TRUE(names.contains("test_cpu_treeensemble_t10000_f4096_b1_float32_benchmark"));
  EXPECT_TRUE(names.contains("test_cpu_treeensemble_t10000_f4096_b128_float32_benchmark"));
}

TEST(OnnxLightBackendKernels, AttentionBenchmarkCoversPriorityCorpus) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  const std::vector<TestCase> cases =
      CollectTestCases("Attention", /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);
  std::set<std::string> names;
  for (const TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_attention_", 0) == 0) {
      EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
    }
  }
  EXPECT_EQ(names.size(), 83U);
  for (std::string_view name :
       {"test_cpu_attention_opset23_rank4_mha_q1_kv128_hd64_none_stateless_float16_benchmark",
        "test_cpu_attention_opset23_rank4_gqa_q128_kv128_hd64_causal_stateless_bfloat16_benchmark",
        "test_cpu_attention_opset23_rank3_mha_q128_kv128_hd64_none_stateless_float32_benchmark",
        "test_cpu_attention_llm_qwen3_8b_opset23_rank3_gqa_q128_kv128_hd128_qh32_kvh8_causal_"
        "stateless_float16_benchmark",
        "test_cpu_attention_llm_qwen3_8b_opset23_rank3_gqa_q1_kv128_hd128_qh32_kvh8_causal_"
        "internal_cache_float16_benchmark",
        "test_cpu_attention_llm_qwen3_8b_opset23_rank3_gqa_q1_kv1024_hd128_qh32_kvh8_causal_"
        "internal_cache_float16_benchmark",
        "test_cpu_attention_llm_qwen3_8b_opset23_rank3_gqa_q1_kv4096_hd128_qh32_kvh8_causal_"
        "internal_cache_float16_benchmark",
        "test_cpu_attention_llm_qwen3_6_27b_opset23_rank3_gqa_q128_kv128_hd256_qh24_kvh4_causal_"
        "stateless_float16_benchmark",
        "test_cpu_attention_llm_qwen3_6_27b_opset23_rank3_gqa_q1_kv4096_hd256_qh24_kvh4_causal_"
        "internal_cache_float16_benchmark",
        "test_cpu_attention_llm_qwen3_6_35b_a3b_opset23_rank3_gqa_q128_kv128_hd256_qh16_kvh2_"
        "causal_stateless_float16_benchmark",
        "test_cpu_attention_llm_qwen3_6_35b_a3b_opset23_rank3_gqa_q1_kv4096_hd256_qh16_kvh2_"
        "causal_internal_cache_float16_benchmark"}) {
    EXPECT_TRUE(names.contains(std::string(name))) << name;
  }
  for (std::string_view tag :
       {"_float32_benchmark", "_float16_benchmark", "_bfloat16_benchmark", "_rank3_", "_rank4_",
        "_mha_", "_gqa_", "_mqa_", "_hd64_", "_hd128_", "_none_", "_causal_", "_bool_",
        "_additive_", "_internal_cache_", "_nonpad_", "_hd256_", "_llm_qwen3_6_27b_",
        "_llm_qwen3_6_35b_a3b_"}) {
    EXPECT_TRUE(std::any_of(names.begin(), names.end(), [tag](const std::string &name) {
      return name.find(tag) != std::string::npos;
    })) << tag;
  }
  for (std::string_view tag : {"_q1_", "_q2_", "_q8_", "_q16_", "_q128_", "_q512_", "_kv1_",
                               "_kv128_", "_kv1024_", "_kv4096_", "_kv8192_"}) {
    EXPECT_TRUE(std::any_of(names.begin(), names.end(), [tag](const std::string &name) {
      return name.find(tag) != std::string::npos;
    })) << tag;
  }
}

// Guards the invariant fixed for GEMM benchmark cases (#369/#371): every
// TreeEnsemble/TreeEnsembleRegressor/TreeEnsembleClassifier backend test case
// name must be unique within its operator and must encode the attribute(s)
// that distinguish it from its siblings (value type / branch mode / aggregate
// / post-transform for the TreeEnsemble v5 corpus, the input element type for
// TreeEnsembleRegressor, and the label element type for
// TreeEnsembleClassifier).
TEST(OnnxLightBackendKernels, TreeEnsembleCaseNamesAreUniqueAndReflectAttributes) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();

  {
    const std::vector<TestCase> cases =
        CollectTestCases("TreeEnsemble", /*include_big=*/false, core::backend_test::TestMode::TEST);
    std::set<std::string> names;
    for (const TestCase &test_case : cases) {
      if (test_case.name.rfind("test_cpu_treeensemble_v5_", 0) != 0) {
        continue;
      }
      EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
    }
    EXPECT_EQ(names.size(), 36U);
  }

  {
    const std::vector<TestCase> cases = CollectTestCases(
        "TreeEnsembleRegressor", /*include_big=*/false, core::backend_test::TestMode::TEST);
    std::set<std::string> names;
    for (const TestCase &test_case : cases) {
      if (test_case.name.rfind("test_cpu_treeensembleregressor_v5_", 0) != 0) {
        continue;
      }
      EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
      const int dtype_tags = static_cast<int>(test_case.name.ends_with("_float")) +
                             static_cast<int>(test_case.name.ends_with("_double")) +
                             static_cast<int>(test_case.name.ends_with("_int32")) +
                             static_cast<int>(test_case.name.ends_with("_int64"));
      EXPECT_EQ(dtype_tags, 1) << test_case.name;
    }
    EXPECT_EQ(names.size(), 4U);
  }

  {
    const std::vector<TestCase> cases = CollectTestCases(
        "TreeEnsembleClassifier", /*include_big=*/false, core::backend_test::TestMode::TEST);
    std::set<std::string> names;
    for (const TestCase &test_case : cases) {
      if (test_case.name.rfind("test_cpu_treeensembleclassifier_v5_", 0) != 0) {
        continue;
      }
      EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
      const int label_tags = static_cast<int>(test_case.name.ends_with("_strings")) +
                             static_cast<int>(test_case.name.ends_with("_int64"));
      EXPECT_EQ(label_tags, 1) << test_case.name;
    }
    EXPECT_EQ(names.size(), 2U);
  }
}

// Every onnx-light-cpu backend test case name (across every registered
// operator, not just TreeEnsemble) must be unique within its ``TestMode``:
// onnx-light's registry keys cases by name alone, so a collision between two
// operators would silently shadow one of the cases.
TEST(OnnxLightBackendKernels, AllCpuBackendCaseNamesAreGloballyUnique) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  for (core::backend_test::TestMode mode :
       {core::backend_test::TestMode::TEST, core::backend_test::TestMode::BENCHMARK}) {
    const std::vector<TestCase> cases =
        CollectTestCases(/*op_type=*/"", /*include_big=*/false, mode);
    std::vector<std::string> cpu_case_names;
    for (const TestCase &test_case : cases) {
      if (test_case.name.rfind("test_cpu_", 0) != 0) {
        continue;
      }
      cpu_case_names.push_back(test_case.name);
    }
    EXPECT_GT(cpu_case_names.size(), 0U);

    const std::set<std::string> names(cpu_case_names.begin(), cpu_case_names.end());
    if (names.size() != cpu_case_names.size()) {
      // Only pay the per-name insert cost to pinpoint the offending
      // duplicate(s) when a collision was actually detected above.
      std::set<std::string> seen;
      for (const std::string &name : cpu_case_names) {
        EXPECT_TRUE(seen.insert(name).second) << name;
      }
    }
  }
}

TEST(OnnxLightBackendKernels, AllCpuBackendCaseNamesContainDataTypeName) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  for (core::backend_test::TestMode mode :
       {core::backend_test::TestMode::TEST, core::backend_test::TestMode::BENCHMARK}) {
    const std::vector<TestCase> cases =
        CollectTestCases(/*op_type=*/"", /*include_big=*/false, mode);
    for (const TestCase &test_case : cases) {
      if (test_case.name.starts_with("test_cpu_")) {
        EXPECT_TRUE(ContainsDataTypeName(test_case.name)) << test_case.name;
      }
    }
  }
}

// Benchmark-mode cases are registered per kernel alongside the correctness
// cases. The runtime tests execute one bounded representative per corpus; the
// metadata tests below cover every large timing workload without materializing
// all of them in the unit-test suite.
TEST(OnnxLightBackendKernels, UnaryBenchmarkRegistrationSkipsSingleElementTensors) {
  std::vector<TestCase> cases;
  const core::runtime::OpsetId opset = DefaultOpset(13);
  const auto kernel_factory = [opset] { return onnx_light_cpu::AbsKernel{KernelContext{opset}}; };

  onnx_light_cpu::backend_test::RegisterUnaryBenchmark(cases, "Abs", kernel_factory, opset,
                                                       core::runtime::DataType::FLOAT, 1);
  EXPECT_TRUE(cases.empty());

  onnx_light_cpu::backend_test::RegisterUnaryBenchmark(cases, "Abs", kernel_factory, opset,
                                                       core::runtime::DataType::FLOAT, 2);
  ASSERT_EQ(cases.size(), 1U);
  EXPECT_EQ(cases.front().name, "test_cpu_abs_n2_float32_benchmark");
}

TEST(OnnxLightBackendKernels, AbsBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures = RunCpuBackendCases(
      "Abs", core::backend_test::TestMode::BENCHMARK, "test_cpu_abs_n1024_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, ExpBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures = RunCpuBackendCases(
      "Exp", core::backend_test::TestMode::BENCHMARK, "test_cpu_exp_n1024_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, LogBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures = RunCpuBackendCases(
      "Log", core::backend_test::TestMode::BENCHMARK, "test_cpu_log_n1024_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SigmoidBenchmarkRunsThroughRuntime) {
  std::vector<std::string> failures;
  for (const char *data_type : {"float32", "float16", "bfloat16"}) {
    const std::vector<std::string> type_failures =
        RunCpuBackendCases("Sigmoid", core::backend_test::TestMode::BENCHMARK,
                           "test_cpu_sigmoid_n1024_" + std::string(data_type) + "_benchmark");
    failures.insert(failures.end(), type_failures.begin(), type_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SoftmaxBenchmarkRunsThroughRuntime) {
  std::vector<std::string> failures;
  for (const char *data_type : {"float32", "float16", "bfloat16"}) {
    const std::vector<std::string> type_failures =
        RunCpuBackendCases("Softmax", core::backend_test::TestMode::BENCHMARK,
                           "test_cpu_softmax_1x1024_" + std::string(data_type) + "_benchmark");
    failures.insert(failures.end(), type_failures.begin(), type_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, SwiGLUBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures = RunCpuBackendCases(
      "SwiGLU", core::backend_test::TestMode::BENCHMARK, "test_cpu_swiglu_n1024_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, BiasGeluBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("BiasGelu", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_biasgelu_o4096_i256_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, CDistBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures =
      RunCpuBackendCases("CDist", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_cdist_m64_k64_n64_sqeuclidean_float32_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, MatMulNBitsBenchmarksIncludeQwen2Shapes) {
  const auto cases = CollectCpuCases("MatMulNBits", core::backend_test::TestMode::BENCHMARK);
  ASSERT_EQ(cases.size(), 12U + 8U * 3U * 3U);
  const std::vector<std::string> expected = {
      "test_cpu_matmulnbits_qwen2_qkv_decode_m1_k4096_n6144_bits4_block32_accuracy4_float32_"
      "benchmark",
      "test_cpu_matmulnbits_qwen2_gate_up_decode_m1_k4096_n11008_bits4_block32_accuracy4_float32_"
      "benchmark",
      "test_cpu_matmulnbits_qwen3_qkv_short_prefill_m8_k1024_n4096_bits4_block32_accuracy4_"
      "float32_benchmark",
  };
  for (const std::string &name : expected) {
    EXPECT_TRUE(std::any_of(cases.begin(), cases.end(), [&](const TestCase &test_case) {
      return test_case.name == name;
    })) << name;
  }
  for (const std::string &data_type : {"float32", "float16", "bfloat16"}) {
    for (const std::string &projection :
         {"attention_gate", "q", "k", "v", "attention_output", "gate", "up", "down"}) {
      const int k = projection == "down" ? 19968 : projection == "attention_output" ? 4096 : 6656;
      const int n = projection == "k" || projection == "v"                ? 256
                    : projection == "q" || projection == "attention_gate" ? 4096
                    : projection == "gate" || projection == "up"          ? 19968
                                                                          : 6656;
      for (const int m : {1, 8, 128}) {
        const std::string name = "test_cpu_matmulnbits_muse_glimmer_" + projection + "_m" +
                                 std::to_string(m) + "_k" + std::to_string(k) + "_n" +
                                 std::to_string(n) + "_bits4_block32_accuracy4_" + data_type +
                                 "_benchmark";
        EXPECT_TRUE(std::any_of(cases.begin(), cases.end(), [&](const TestCase &test_case) {
          return test_case.name == name;
        })) << name;
      }
    }
    for (const std::string &bits : {"2", "4", "8"}) {
      const std::string name = "test_cpu_matmulnbits_type_coverage_m2_k256_n128_bits" + bits +
                               "_block32_accuracy4_" + data_type + "_benchmark";
      EXPECT_TRUE(std::any_of(cases.begin(), cases.end(), [&](const TestCase &test_case) {
        return test_case.name == name;
      })) << name;
    }
  }
  const std::vector<std::string> failures =
      RunCpuBackendCases("MatMulNBits", core::backend_test::TestMode::BENCHMARK, expected.back());
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, NotBenchmarkRunsThroughRuntime) {
  const std::vector<std::string> failures = RunCpuBackendCases(
      "Not", core::backend_test::TestMode::BENCHMARK, "test_cpu_not_n1024_bool_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

void CheckTensorBenchmarkOutputs(std::vector<TestCase> &cases, int first_output_count = 1) {
  onnx_light_cpu::RegisterAllKernels();
  std::vector<std::string> failures;
  {
    TestCase &input_only = cases.front();
    TestCaseUnloadGuard input_only_guard(input_only);
    ASSERT_EQ(input_only.data_sets().size(), 1u);
    EXPECT_FALSE(input_only.data_sets()[0].expected_outputs_generated);
    EXPECT_TRUE(input_only.data_sets()[0].outputs.empty());
    EXPECT_EQ(input_only.model().ref_graph().output_size(), first_output_count);
    RunCaseThroughRuntime(input_only, /*compare=*/false, failures);
  }
  for (TestCase &test_case : cases) {
    test_case.set_expected_outputs_generated(true);
    TestCaseUnloadGuard unload_guard(test_case);
    RunCaseThroughRuntime(test_case, /*compare=*/true, failures);
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

void CheckTensorBenchmarks(const std::string &op_type, const std::vector<std::string> &layouts,
                           const std::vector<std::string> &parameter_tags,
                           int first_output_count = 1) {
  std::vector<TestCase> cases = CollectCpuCases(op_type, core::backend_test::TestMode::BENCHMARK);
  const std::array<std::string, 6> types = {
      "float32", "float64", "float16", "bfloat16", "int8", "int64",
  };
  ASSERT_EQ(cases.size(), layouts.size() * types.size() * parameter_tags.size());
  std::set<std::string> names;
  for (const TestCase &test_case : cases) {
    EXPECT_FALSE(test_case.materialized()) << test_case.name;
    EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
  }
  for (const std::string &layout : layouts) {
    for (const std::string &type : types) {
      for (const std::string &parameters : parameter_tags) {
        const std::string name = "test_cpu_" + Lowercase(op_type) + "_" + layout + "_" +
                                 (parameters.empty() ? "" : parameters + "_") + type + "_benchmark";
        EXPECT_TRUE(names.contains(name)) << name;
      }
    }
  }
  CheckTensorBenchmarkOutputs(cases, first_output_count);
}

TEST(OnnxLightBackendKernels, CastBenchmarksCoverConversionsShapesAndLazyOutputs) {
  auto cases = CollectCpuCases("Cast", core::backend_test::TestMode::BENCHMARK);
  ASSERT_EQ(cases.size(), 132u);
  std::set<std::string> names;
  for (const TestCase &test_case : cases) {
    EXPECT_FALSE(test_case.materialized()) << test_case.name;
    EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
  }
  for (const std::string &shape : {"scalar", "small", "medium", "tail", "large", "matrix"}) {
    for (const std::string &pair : {
             "int64_to_int32",     "int32_to_int64",      "float32_to_float16",
             "float16_to_float32", "float32_to_bfloat16", "bfloat16_to_float32",
             "float32_to_float64", "float64_to_float32",  "float32_to_int32",
             "int32_to_float32",   "float32_to_int64",    "int64_to_float32",
             "float32_to_int8",    "int8_to_float32",     "float32_to_uint8",
             "uint8_to_float32",   "float32_to_bool",     "bool_to_float32",
             "int64_to_int8",      "int16_to_int32",      "float32_to_float32",
             "int64_to_int64",
         }) {
      EXPECT_TRUE(names.contains("test_cpu_cast_" + shape + "_" + pair + "_benchmark"));
    }
  }
  CheckTensorBenchmarkOutputs(cases);
}

TEST(OnnxLightBackendKernels, GatherBenchmarksCoverTypesLayoutsAndLazyOutputs) {
  CheckTensorBenchmarks("Gather",
                        {"embedding_single", "embedding_small", "embedding_tail", "embedding_large",
                         "embedding_multidim", "middle_axis", "last_axis", "vector_random",
                         "large_slice"},
                        {"indices32", "indices64"});
}

TEST(OnnxLightBackendKernels, SliceBenchmarksCoverTypesLayoutsAndLazyOutputs) {
  CheckTensorBenchmarks("Slice",
                        {"contiguous", "inner_crop", "inner_stride", "reverse_inner",
                         "outer_stride", "reverse_outer", "multi_axis", "tail", "small",
                         "reverse_vector"},
                        {"params32", "params64"});
}

TEST(OnnxLightBackendKernels, TileBenchmarksCoverTypesLayoutsAndLazyOutputs) {
  CheckTensorBenchmarks(
      "Tile",
      {"gqa_decode", "gqa_prefill", "outer", "inner", "all_axes", "small_unit", "tail", "small"},
      {""});
}

TEST(OnnxLightBackendKernels, ConcatBenchmarksCoverTypesLayoutsAndLazyOutputs) {
  CheckTensorBenchmarks("Concat",
                        {"axis0", "last_axis", "middle_axis", "tail", "narrow", "many_inputs",
                         "uneven", "single", "empty_input", "vector"},
                        {""});
}

TEST(OnnxLightBackendKernels, SplitBenchmarksCoverTypesLayoutsAndLazyOutputs) {
  CheckTensorBenchmarks("Split",
                        {"qkv_decode", "qkv_small", "qkv_prefill", "qkv_batched", "first_axis",
                         "middle_axis", "last_axis", "vector", "narrow", "many_outputs", "tail",
                         "uneven"},
                        {""}, 3);
}

TEST(OnnxLightBackendKernels, BinaryBenchmarkCorporaAreUnmaterializedAndRunThroughRuntime) {
  std::vector<std::string> failures;
  for (const auto &entry : ml_cpu_compute::GetBinaryManifest()) {
    const std::vector<TestCase> cases =
        CollectCpuCases(std::string(entry.op_type), core::backend_test::TestMode::BENCHMARK);
    ASSERT_FALSE(cases.empty()) << entry.op_type;
    for (const TestCase &test_case : cases) {
      EXPECT_FALSE(test_case.materialized()) << test_case.name;
      EXPECT_TRUE(test_case.name.ends_with("_benchmark")) << test_case.name;
    }
    const auto representative =
        std::find_if(cases.begin(), cases.end(), [](const TestCase &test_case) {
          return test_case.name.find("_row_") != std::string::npos;
        });
    ASSERT_NE(representative, cases.end()) << entry.op_type;
    const std::vector<std::string> op_failures = RunCpuBackendCases(
        std::string(entry.op_type), core::backend_test::TestMode::BENCHMARK, representative->name);
    failures.insert(failures.end(), op_failures.begin(), op_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, BinaryBenchmarkCorporaCoverEverySignatureAndPriorityShape) {
  const std::set<std::string> expected_shape_tags = {
      "contiguous", "left_scalar", "right_scalar", "row", "per_channel", "outer", "general",
  };
  for (const auto &entry : ml_cpu_compute::GetBinaryManifest()) {
    std::set<int64_t> expected_output_sizes = {4096, 65536, 1048576, 4194304};
    if (entry.op == ml_cpu_compute::BinaryOperator::kOr ||
        entry.op == ml_cpu_compute::BinaryOperator::kAnd ||
        entry.op == ml_cpu_compute::BinaryOperator::kXor) {
      expected_output_sizes.insert({32768, 65535, 131072});
    }
    const std::vector<TestCase> cases =
        CollectCpuCases(std::string(entry.op_type), core::backend_test::TestMode::BENCHMARK);
    std::set<std::string> shape_tags;
    std::set<int64_t> output_sizes;
    for (const TestCase &test_case : cases) {
      if (test_case.name.find("_llm_") != std::string::npos) {
        continue;
      }
      for (const std::string &shape_tag : expected_shape_tags) {
        if (test_case.name.find("_" + shape_tag + "_") != std::string::npos) {
          shape_tags.insert(shape_tag);
        }
      }
      ASSERT_EQ(test_case.declared_output_element_counts.size(), 1u) << test_case.name;
      output_sizes.insert(test_case.declared_output_element_counts[0]);
    }
    EXPECT_EQ(shape_tags, expected_shape_tags) << entry.op_type;
    EXPECT_EQ(output_sizes, expected_output_sizes) << entry.op_type;
    for (const auto &signature : entry.signatures) {
      if (signature.left == ml_cpu_compute::DataType::STRING) {
        continue;
      }
      const std::string signature_tag = "_" + BinaryTypeSuffix(signature.left) + "x" +
                                        BinaryTypeSuffix(signature.right) + "_to_" +
                                        BinaryTypeSuffix(signature.output);
      for (const std::string &shape_tag : expected_shape_tags) {
        EXPECT_TRUE(std::any_of(cases.begin(), cases.end(),
                                [&](const TestCase &test_case) {
                                  return test_case.name.find("_" + shape_tag + signature_tag) !=
                                         std::string::npos;
                                }))
            << entry.op_type << ": " << signature_tag << ", " << shape_tag;
      }
    }
  }
}

TEST(OnnxLightBackendKernels, BinaryArithmeticBenchmarksRunThroughRuntime) {
  for (const std::string op_type : {"Div", "Sub", "Mod"}) {
    const auto &entry = ml_cpu_compute::GetBinaryManifestEntry(op_type);
    const std::string case_name = "test_cpu_" + Lowercase(op_type) + "_v" +
                                  std::to_string(entry.since_version) +
                                  "_contiguous_float32xfloat32_to_float32" +
                                  (op_type == "Mod" ? "_fmod1" : "") + "_n4096_benchmark";
    const std::vector<std::string> failures =
        RunCpuBackendCases(op_type, core::backend_test::TestMode::BENCHMARK, case_name);
    EXPECT_TRUE(failures.empty()) << case_name << ": " << Describe(failures);
  }
}

TEST(OnnxLightBackendKernels, BinaryBenchmarkCorporaCoverQwen3LlmWorkloads) {
  const std::vector<std::string> mul_names = {
      "test_cpu_mul_llm_qwen3_8b_v14_contiguous_s1_h12288_float16xfloat16_to_float16_n12288_"
      "benchmark",
      "test_cpu_mul_llm_qwen3_8b_v14_contiguous_s128_h12288_float16xfloat16_to_float16_n1572864_"
      "benchmark",
      "test_cpu_mul_llm_qwen3_8b_v14_contiguous_s512_h12288_float16xfloat16_to_float16_n6291456_"
      "benchmark",
  };
  const std::vector<std::string> sub_names = {
      "test_cpu_sub_llm_qwen3_8b_v14_right_scalar_batch1_int64xint64_to_int64_n1_benchmark",
  };
  for (const auto &[op_type, expected_names] :
       {std::pair<std::string_view, const std::vector<std::string> &>{"Mul", mul_names},
        {"Sub", sub_names}}) {
    const std::vector<TestCase> cases =
        CollectCpuCases(std::string(op_type), core::backend_test::TestMode::BENCHMARK);
    for (const std::string &name : expected_names) {
      const auto found =
          std::find_if(cases.begin(), cases.end(),
                       [&name](const TestCase &test_case) { return test_case.name == name; });
      ASSERT_NE(found, cases.end()) << name;
      EXPECT_FALSE(found->materialized()) << name;
    }
    const std::vector<std::string> failures = RunCpuBackendCases(
        std::string(op_type), core::backend_test::TestMode::BENCHMARK, expected_names.front());
    EXPECT_TRUE(failures.empty()) << Describe(failures);
  }
}

TEST(OnnxLightBackendKernels, UnaryBenchmarkCorporaCoverParallelThresholds) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  std::set<int64_t> exp_sizes;
  for (const std::string &op : {"Abs", "Exp", "Log", "Sigmoid"}) {
    std::vector<TestCase> cases =
        CollectTestCases(op, /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);
    std::set<int64_t> sizes;
    for (const TestCase &test_case : cases) {
      if (test_case.name.rfind("test_cpu_", 0) == 0) {
        ASSERT_EQ(test_case.declared_input_element_counts.size(), 1u);
        sizes.insert(test_case.declared_input_element_counts[0]);
      }
    }
    EXPECT_GE(sizes.size(), 7u) << op;
    EXPECT_TRUE(sizes.contains(1048576)) << op;
    EXPECT_TRUE(sizes.contains(4194304)) << op;
    const int64_t threshold = op == "Log" ? 131072 : 65536;
    EXPECT_TRUE(sizes.contains(threshold - 1)) << op;
    EXPECT_TRUE(sizes.contains(threshold)) << op;
    if (op == "Exp") {
      exp_sizes = sizes;
    }
  }
}

TEST(OnnxLightBackendKernels, UnaryBenchmarkCorporaCoverEverySupportedType) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  const std::vector<std::pair<std::string, std::set<std::string>>> expected = {
      {"Abs", {"float32", "float64", "int8", "int16", "int32", "int64", "float16", "bfloat16"}},
      {"Exp", {"float32", "float64", "float16", "bfloat16"}},
      {"Log", {"float32", "float64", "float16", "bfloat16"}},
      {"Sigmoid", {"float32", "float64", "float16", "bfloat16"}},
      {"Not", {"bool"}},
  };
  for (const auto &[op, suffixes] : expected) {
    const std::vector<TestCase> cases =
        CollectTestCases(op, /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);
    const std::size_t cpu_case_count =
        static_cast<std::size_t>(std::count_if(cases.begin(), cases.end(), [](const TestCase &tc) {
          return tc.name.rfind("test_cpu_", 0) == 0;
        }));
    EXPECT_EQ(cpu_case_count, suffixes.size() * 7) << op;
    for (const std::string &suffix : suffixes) {
      EXPECT_TRUE(std::any_of(cases.begin(), cases.end(),
                              [&suffix](const TestCase &test_case) {
                                return test_case.name.rfind("test_cpu_", 0) == 0 &&
                                       test_case.name.find("_" + suffix + "_benchmark") !=
                                           std::string::npos;
                              }))
          << op << ": " << suffix;
    }
  }
}

TEST(OnnxLightBackendKernels, MatMulBenchmarkCorporaCoverTypesAndPriorityShapes) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  const std::vector<TestCase> matmul =
      CollectTestCases("MatMul", /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);
  EXPECT_EQ(
      std::count_if(matmul.begin(), matmul.end(),
                    [](const TestCase &tc) { return tc.name.rfind("test_cpu_matmul_", 0) == 0; }),
      33);
  for (const std::string &type : {"float32", "float64", "float16", "bfloat16"}) {
    for (const std::string &shape :
         {"square_64", "square_1024", "skinny_m", "skinny_n", "large_k"}) {
      const std::string expected = "test_cpu_matmul_" + shape + "_" + type + "_benchmark";
      EXPECT_TRUE(std::any_of(matmul.begin(), matmul.end(), [&expected](const TestCase &test_case) {
        return test_case.name == expected;
      })) << expected;
    }
  }
  for (const std::string &name :
       {"test_cpu_matmul_llm_qwen3_8b_qkv_m1_k4096_n6144_float16_benchmark",
        "test_cpu_matmul_llm_qwen3_8b_o_proj_m1_k4096_n4096_float16_benchmark",
        "test_cpu_matmul_llm_qwen3_8b_gate_up_m1_k4096_n12288_float16_benchmark",
        "test_cpu_matmul_llm_qwen3_8b_down_m1_k12288_n4096_float16_benchmark",
        "test_cpu_matmul_llm_qwen3_8b_lm_head_m1_k4096_n151936_float16_benchmark"}) {
    const auto found =
        std::find_if(matmul.begin(), matmul.end(),
                     [&name](const TestCase &test_case) { return test_case.name == name; });
    ASSERT_NE(found, matmul.end()) << name;
    EXPECT_FALSE(found->materialized()) << name;
  }

  const std::vector<TestCase> integer = CollectTestCases("MatMulInteger", /*include_big=*/false,
                                                         core::backend_test::TestMode::BENCHMARK);
  EXPECT_EQ(std::count_if(integer.begin(), integer.end(),
                          [](const TestCase &tc) {
                            return tc.name.rfind("test_cpu_matmulinteger_", 0) == 0;
                          }),
            20);
  for (const std::string &types : {"int8xint8", "int8xuint8", "uint8xint8", "uint8xuint8"}) {
    for (const std::string &shape : {"square_64", "square_512", "skinny_m", "large_k"}) {
      const std::string expected = "test_cpu_matmulinteger_" + shape + "_" + types + "_benchmark";
      EXPECT_TRUE(std::any_of(
          integer.begin(), integer.end(),
          [&expected](const TestCase &test_case) { return test_case.name == expected; }))
          << expected;
    }
  }

  const std::vector<TestCase> qlinear = CollectTestCases("QLinearMatMul", /*include_big=*/false,
                                                         core::backend_test::TestMode::BENCHMARK);
  EXPECT_TRUE(std::any_of(qlinear.begin(), qlinear.end(), [](const TestCase &test_case) {
    return test_case.name == "test_cpu_qlinearmatmul_square_64_int8_benchmark";
  }));
  EXPECT_TRUE(std::any_of(qlinear.begin(), qlinear.end(), [](const TestCase &test_case) {
    return test_case.name == "test_cpu_qlinearmatmul_square_64_uint8_benchmark";
  }));
}

TEST(OnnxLightBackendKernels, RmsNormalizationBenchmarksCoverQwen3LlmWorkloads) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  const std::vector<TestCase> cases = CollectTestCases("RMSNormalization", /*include_big=*/false,
                                                       core::backend_test::TestMode::BENCHMARK);
  const std::vector<std::string> expected_names = {
      "test_cpu_rms_normalization_llm_qwen3_8b_hidden4096_s1_float16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_8b_hidden4096_s128_float16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_8b_q_norm_hd128_s1_qh32_float16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_8b_q_norm_hd128_s128_qh32_float16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_8b_k_norm_hd128_s1_kvh8_float16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_8b_k_norm_hd128_s128_kvh8_float16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_27b_hidden5120_s128_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_27b_hidden5120_s512_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_27b_q_norm_hd256_s128_qh24_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_27b_k_norm_hd256_s128_kvh4_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_35b_a3b_hidden2048_s128_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_35b_a3b_hidden2048_s512_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_35b_a3b_q_norm_hd256_s128_qh16_bfloat16_benchmark",
      "test_cpu_rms_normalization_llm_qwen3_6_35b_a3b_k_norm_hd256_s128_kvh2_bfloat16_benchmark",
  };
  for (const std::string &name : expected_names) {
    const auto found = std::find_if(cases.begin(), cases.end(), [&name](const TestCase &test_case) {
      return test_case.name == name;
    });
    ASSERT_NE(found, cases.end()) << name;
    EXPECT_FALSE(found->materialized()) << name;
  }
  std::vector<std::string> failures = RunCpuBackendCases(
      "RMSNormalization", core::backend_test::TestMode::BENCHMARK, expected_names.front());
  const std::vector<std::string> qwen36_failures = RunCpuBackendCases(
      "RMSNormalization", core::backend_test::TestMode::BENCHMARK, expected_names[6]);
  failures.insert(failures.end(), qwen36_failures.begin(), qwen36_failures.end());
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, NormalizationBenchmarksAreUnmaterializedAndRunThroughRuntime) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  struct ExpectedCorpus {
    const char *op_type;
    std::vector<std::string> names;
  };
  const std::vector<ExpectedCorpus> expected = {
      {"BatchNormalization",
       {"test_cpu_batchnormalization_n32_c128_rank2_float32_benchmark",
        "test_cpu_batchnormalization_n8_c16_l64_rank3_float32_benchmark",
        "test_cpu_batchnormalization_n4_c32_h16_w16_rank4_float32_benchmark",
        "test_cpu_batchnormalization_n8_c64_h8_w8_rank4_float32_benchmark",
        "test_cpu_batchnormalization_n2_c16_d4_h8_w8_rank5_float32_benchmark",
        "test_cpu_batchnormalization_training_n4_c32_h8_w8_rank4_float32_benchmark"}},
      {"GroupNormalization",
       {"test_cpu_groupnormalization_n2_c16_g4_l64_rank3_float32_benchmark",
        "test_cpu_groupnormalization_n4_c32_g8_h16_w16_rank4_float32_benchmark",
        "test_cpu_groupnormalization_n1_c64_g32_h8_w8_rank4_float32_benchmark",
        "test_cpu_groupnormalization_n2_c24_g6_d4_h8_w8_rank5_float32_benchmark"}},
      {"InstanceNormalization",
       {"test_cpu_instancenormalization_n8_c16_l128_rank3_float32_benchmark",
        "test_cpu_instancenormalization_n4_c32_h16_w16_rank4_float32_benchmark",
        "test_cpu_instancenormalization_n2_c8_h64_w8_rank4_float32_benchmark",
        "test_cpu_instancenormalization_n2_c16_d4_h8_w8_rank5_float32_benchmark"}},
      {"LayerNormalization",
       {"test_cpu_layernormalization_small_r256_w128_axis1_float32_benchmark",
        "test_cpu_layernormalization_wide_r1_w4096_axis1_float32_benchmark",
        "test_cpu_layernormalization_llm_r128_w4096_axis1_float32_benchmark",
        "test_cpu_layernormalization_tall_r4096_w128_axis1_float32_benchmark",
        "test_cpu_layernormalization_rank3_n8_s16_w512_axis2_float32_benchmark",
        "test_cpu_layernormalization_rank3_n4_d8_w64_axis1_float32_benchmark"}},
      {"LpNormalization",
       {"test_cpu_lpnormalization_r256_w128_axis1_p2_float32_benchmark",
        "test_cpu_lpnormalization_b16_r32_w128_axis2_p2_float32_benchmark",
        "test_cpu_lpnormalization_b8_r64_w32_axis1_p2_float32_benchmark",
        "test_cpu_lpnormalization_n4_c8_h16_w16_axis1_p1_float32_benchmark",
        "test_cpu_lpnormalization_wide_r16_w4096_axis1_p1_float32_benchmark"}},
      {"MeanVarianceNormalization",
       {"test_cpu_meanvariancenormalization_r256_w128_axes1_rank2_float32_benchmark",
        "test_cpu_meanvariancenormalization_r64_w32_axes0_1_rank2_float32_benchmark",
        "test_cpu_meanvariancenormalization_n8_c32_l128_axes0_2_rank3_float32_benchmark",
        "test_cpu_meanvariancenormalization_n8_c32_h16_w16_default_rank4_float32_benchmark",
        "test_cpu_meanvariancenormalization_n4_c16_h32_w8_axes2_3_rank4_float32_benchmark",
        "test_cpu_meanvariancenormalization_n2_c8_d4_h8_w8_axes0_2_3_4_rank5_float32_benchmark"}},
      {"RMSNormalization",
       {"test_cpu_rms_normalization_small_r8_w32_axis1_float32_benchmark",
        "test_cpu_rms_normalization_r64_w512_float32_benchmark",
        "test_cpu_rms_normalization_wide_r1_w4096_axis1_float32_benchmark",
        "test_cpu_rms_normalization_llm_r128_w4096_axis1_float32_benchmark",
        "test_cpu_rms_normalization_tall_r4096_w128_axis1_float32_benchmark",
        "test_cpu_rms_normalization_rank3_n4_r16_w512_axis2_float32_benchmark",
        "test_cpu_rms_normalization_rank3_n2_h8_w16_axis1_float32_benchmark",
        "test_cpu_rms_normalization_rank4_n2_c4_h8_w16_axis2_float32_benchmark"}},
  };
  std::vector<std::string> failures;
  for (const ExpectedCorpus &corpus : expected) {
    std::vector<TestCase> cases = CollectTestCases(corpus.op_type, /*include_big=*/false,
                                                   core::backend_test::TestMode::BENCHMARK);
    std::set<std::string> actual_names;
    for (TestCase &test_case : cases) {
      if (test_case.name.rfind("test_cpu_", 0) != 0 ||
          !test_case.name.ends_with("_float32_benchmark")) {
        continue;
      }
      TestCaseUnloadGuard unload_guard(test_case);
      actual_names.insert(test_case.name);
      EXPECT_FALSE(test_case.materialized()) << test_case.name;
      const GraphProto &graph = test_case.model().ref_graph();
      EXPECT_EQ(graph.initializer_size(), 0) << test_case.name;
      ASSERT_EQ(test_case.data_sets().size(), 1u) << test_case.name;
      EXPECT_EQ(graph.input_size(), test_case.data_sets()[0].inputs.size()) << test_case.name;
    }
    EXPECT_EQ(actual_names, std::set<std::string>(corpus.names.begin(), corpus.names.end()))
        << corpus.op_type;
    const std::vector<std::string> op_failures = RunCpuBackendCases(
        corpus.op_type, core::backend_test::TestMode::BENCHMARK, corpus.names.front());
    failures.insert(failures.end(), op_failures.begin(), op_failures.end());
  }
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, NormalizationCasesCoverRequiredFloatingPointTypes) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  struct ExpectedTypes {
    const char *op_type;
    const char *test_prefix;
    const char *float16_benchmark;
    const char *bfloat16_benchmark;
  };
  const std::vector<ExpectedTypes> expected = {
      {"BatchNormalization", "test_cpu_batchnormalization_small_",
       "test_cpu_batchnormalization_n4_c16_h8_w8_rank4_float16_benchmark",
       "test_cpu_batchnormalization_n4_c16_h8_w8_rank4_bfloat16_benchmark"},
      {"GroupNormalization", "test_cpu_groupnormalization_small_",
       "test_cpu_groupnormalization_n2_c16_g4_h8_w8_rank4_float16_benchmark",
       "test_cpu_groupnormalization_n2_c16_g4_h8_w8_rank4_bfloat16_benchmark"},
      {"InstanceNormalization", "test_cpu_instancenormalization_small_",
       "test_cpu_instancenormalization_n2_c16_h8_w8_rank4_float16_benchmark",
       "test_cpu_instancenormalization_n2_c16_h8_w8_rank4_bfloat16_benchmark"},
      {"LayerNormalization", "test_cpu_layernormalization_axis1_",
       "test_cpu_layernormalization_r64_w512_axis1_float16_benchmark",
       "test_cpu_layernormalization_r64_w512_axis1_bfloat16_benchmark"},
      {"LpNormalization", "test_cpu_lpnormalization_axis0_p1_",
       "test_cpu_lpnormalization_b8_r16_w128_axis2_p2_float16_benchmark",
       "test_cpu_lpnormalization_b8_r16_w128_axis2_p2_bfloat16_benchmark"},
      {"MeanVarianceNormalization", "test_cpu_meanvariancenormalization_axis1_",
       "test_cpu_meanvariancenormalization_n4_c16_h8_w8_default_rank4_float16_benchmark",
       "test_cpu_meanvariancenormalization_n4_c16_h8_w8_default_rank4_bfloat16_benchmark"},
      {"RMSNormalization", "test_cpu_rms_normalization_small_",
       "test_cpu_rms_normalization_llm_qwen3_8b_hidden4096_s1_float16_benchmark",
       "test_cpu_rms_normalization_r64_w512_bfloat16_benchmark"},
  };
  for (const ExpectedTypes &entry : expected) {
    const std::vector<TestCase> tests =
        CollectTestCases(entry.op_type, /*include_big=*/false, core::backend_test::TestMode::TEST);
    const std::set<std::string> test_names = [&]() {
      std::set<std::string> names;
      for (const TestCase &test_case : tests) {
        names.insert(test_case.name);
      }
      return names;
    }();
    for (const char *suffix : {"float32", "float16", "bfloat16"}) {
      EXPECT_TRUE(test_names.contains(std::string(entry.test_prefix) + suffix))
          << entry.op_type << " " << suffix;
    }
    if (std::string_view(entry.op_type) == "RMSNormalization") {
      EXPECT_TRUE(test_names.contains("test_cpu_rms_normalization_mixed_x_float16_scale_float32"));
      EXPECT_TRUE(test_names.contains("test_cpu_rms_normalization_mixed_x_float32_scale_float16"));
    } else if (std::string_view(entry.op_type) == "GroupNormalization") {
      EXPECT_TRUE(test_names.contains("test_cpu_groupnormalization_opset18_group_affine_float32"));
    }

    const std::vector<TestCase> benchmarks = CollectTestCases(
        entry.op_type, /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);
    const auto has_benchmark = [&](const char *name) {
      return std::any_of(benchmarks.begin(), benchmarks.end(),
                         [&](const TestCase &test_case) { return test_case.name == name; });
    };
    EXPECT_TRUE(has_benchmark(entry.float16_benchmark)) << entry.float16_benchmark;
    EXPECT_TRUE(has_benchmark(entry.bfloat16_benchmark)) << entry.bfloat16_benchmark;
  }
}

TEST(OnnxLightBackendKernels, MatMulBenchmarksRunThroughRuntime) {
  std::vector<std::string> failures =
      RunCpuBackendCases("MatMul", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_matmul_square_64_float32_benchmark");
  const std::vector<std::string> llm_failures =
      RunCpuBackendCases("MatMul", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_matmul_llm_qwen3_8b_qkv_m1_k4096_n6144_float16_benchmark");
  failures.insert(failures.end(), llm_failures.begin(), llm_failures.end());
  const std::vector<std::string> integer_failures =
      RunCpuBackendCases("MatMulInteger", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_matmulinteger_square_64_int8xuint8_benchmark");
  failures.insert(failures.end(), integer_failures.begin(), integer_failures.end());
  const std::vector<std::string> qlinear_failures =
      RunCpuBackendCases("QLinearMatMul", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_qlinearmatmul_square_64_int8_benchmark");
  failures.insert(failures.end(), qlinear_failures.begin(), qlinear_failures.end());
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, GemmBenchmarkRunsThroughRuntime) {
  // Execute one bounded representative case through the real multithreaded
  // runtime. The metadata test below validates the complete 106-case benchmark
  // corpus without materializing and executing every large timing workload as
  // part of the unit-test suite.
  const std::vector<std::string> failures =
      RunCpuBackendCases("Gemm", core::backend_test::TestMode::BENCHMARK,
                         "test_cpu_gemm_direct_float32_transA_0_transB_0_bias_none_benchmark");
  EXPECT_TRUE(failures.empty()) << Describe(failures);
}

TEST(OnnxLightBackendKernels, GemmBenchmarkCorpusIsUnmaterializedAndCoversPriorityShapes) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  std::vector<TestCase> cases =
      CollectTestCases("Gemm", /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);

  size_t cpu_cases = 0;
  bool checked_runtime_inputs = false;
  bool has_direct = false;
  bool has_skinny_m = false;
  bool has_skinny_n = false;
  bool has_large_k = false;
  bool has_split_k = false;
  bool has_transpose = false;
  bool has_scalar_bias = false;
  bool has_row_bias = false;
  bool has_column_bias = false;
  bool has_matrix_bias = false;
  bool has_float32 = false;
  bool has_float64 = false;
  bool has_float16 = false;
  bool has_bfloat16 = false;
  bool has_direct_k32 = false;
  bool has_square_128 = false;
  bool has_square_1024 = false;
  bool has_square_2048 = false;
  bool has_square_4096 = false;
  bool has_skinny_m_small = false;
  bool has_skinny_n_small = false;
  bool has_large_k_1024 = false;
  bool has_large_k_16384 = false;
  bool has_split_k_16384 = false;
  bool has_transformer_decode = false;
  size_t chained_cases = 0;
  std::set<std::string> names;
  for (TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_gemm_", 0) != 0) {
      continue;
    }
    TestCaseUnloadGuard unload_guard(test_case);
    if (test_case.name.find("_gemm_chain_") != std::string::npos) {
      ++chained_cases;
      EXPECT_NE(test_case.name.find("_float32"), std::string::npos) << test_case.name;
      EXPECT_FALSE(test_case.materialized()) << test_case.name;
      EXPECT_EQ(test_case.declared_input_element_counts.size(), 4u);
      EXPECT_EQ(test_case.declared_output_element_counts.size(), 1u);
      continue;
    }
    ++cpu_cases;
    EXPECT_TRUE(names.insert(test_case.name).second) << test_case.name;
    EXPECT_NE(test_case.name,
              "test_cpu_gemm_square_2048_float16_transA_0_transB_0_bias_none_benchmark");
    EXPECT_NE(test_case.name,
              "test_cpu_gemm_square_4096_float16_transA_0_transB_0_bias_none_benchmark");
    EXPECT_FALSE(test_case.materialized());
    EXPECT_TRUE(test_case.name.ends_with("_benchmark"));
    if (test_case.name.find("tiny_dynamic_float32") != std::string::npos) {
      checked_runtime_inputs = true;
      const GraphProto &graph = test_case.model().ref_graph();
      EXPECT_EQ(graph.initializer_size(), 0);
      EXPECT_EQ(graph.input_size(), 2);
      ASSERT_EQ(test_case.data_sets().size(), 1u);
      EXPECT_EQ(test_case.data_sets()[0].inputs.size(), 2u);
    }
    if (test_case.name.find("_bias_none_") != std::string::npos) {
      EXPECT_EQ(test_case.declared_input_element_counts.size(), 2u);
    }
    has_direct |= test_case.name.find("_direct_") != std::string::npos;
    has_skinny_m |= test_case.name.find("skinny_m") != std::string::npos;
    has_skinny_n |= test_case.name.find("skinny_n") != std::string::npos;
    has_large_k |= test_case.name.find("large_k") != std::string::npos;
    has_split_k |= test_case.name.find("split_k") != std::string::npos;
    has_transpose |= test_case.name.find("_transA_1_") != std::string::npos ||
                     test_case.name.find("_transB_1_") != std::string::npos;
    has_scalar_bias |= test_case.name.find("_bias_scalar_") != std::string::npos;
    has_row_bias |= test_case.name.find("_bias_row_") != std::string::npos;
    has_column_bias |= test_case.name.find("_bias_column_") != std::string::npos;
    has_matrix_bias |= test_case.name.find("_bias_matrix_") != std::string::npos;
    const int bias_tags =
        static_cast<int>(test_case.name.find("_bias_none_") != std::string::npos) +
        static_cast<int>(test_case.name.find("_bias_scalar_") != std::string::npos) +
        static_cast<int>(test_case.name.find("_bias_row_") != std::string::npos) +
        static_cast<int>(test_case.name.find("_bias_column_") != std::string::npos) +
        static_cast<int>(test_case.name.find("_bias_matrix_") != std::string::npos);
    EXPECT_EQ(bias_tags, 1) << test_case.name;
    const int trans_a_tags =
        static_cast<int>(test_case.name.find("_transA_0_") != std::string::npos) +
        static_cast<int>(test_case.name.find("_transA_1_") != std::string::npos);
    const int trans_b_tags =
        static_cast<int>(test_case.name.find("_transB_0_") != std::string::npos) +
        static_cast<int>(test_case.name.find("_transB_1_") != std::string::npos);
    EXPECT_EQ(trans_a_tags, 1) << test_case.name;
    EXPECT_EQ(trans_b_tags, 1) << test_case.name;
    has_float32 |= test_case.name.find("_float32_") != std::string::npos;
    has_float64 |= test_case.name.find("_float64_") != std::string::npos;
    has_float16 |= test_case.name.find("_float16_") != std::string::npos;
    has_bfloat16 |= test_case.name.find("_bfloat16_") != std::string::npos;
    has_direct_k32 |= test_case.name.find("direct_k32") != std::string::npos;
    has_square_128 |= test_case.name.find("square_128") != std::string::npos;
    has_square_1024 |= test_case.name.find("square_1024") != std::string::npos;
    has_square_2048 |= test_case.name.find("square_2048") != std::string::npos;
    has_square_4096 |= test_case.name.find("square_4096") != std::string::npos;
    has_skinny_m_small |= test_case.name.find("skinny_m_small") != std::string::npos;
    has_skinny_n_small |= test_case.name.find("skinny_n_small") != std::string::npos;
    has_large_k_1024 |= test_case.name.find("large_k_1024") != std::string::npos;
    has_large_k_16384 |= test_case.name.find("large_k_16384") != std::string::npos;
    has_split_k_16384 |= test_case.name.find("split_k_16384") != std::string::npos;
    has_transformer_decode |=
        test_case.name.find("transformer_projection_decode") != std::string::npos;
  }
  // 26 prepared shapes registered for four dtypes, excluding the two largest
  // square float16 cases.
  EXPECT_EQ(cpu_cases, 102u);
  EXPECT_EQ(chained_cases, 3u);
  EXPECT_TRUE(checked_runtime_inputs);
  EXPECT_TRUE(has_direct);
  EXPECT_TRUE(has_skinny_m);
  EXPECT_TRUE(has_skinny_n);
  EXPECT_TRUE(has_large_k);
  EXPECT_TRUE(has_split_k);
  EXPECT_TRUE(has_transpose);
  EXPECT_TRUE(has_scalar_bias);
  EXPECT_TRUE(has_row_bias);
  EXPECT_TRUE(has_column_bias);
  EXPECT_TRUE(has_matrix_bias);
  EXPECT_TRUE(has_float32);
  EXPECT_TRUE(has_float64);
  EXPECT_TRUE(has_float16);
  EXPECT_TRUE(has_bfloat16);
  EXPECT_TRUE(has_direct_k32);
  EXPECT_TRUE(has_square_128);
  EXPECT_TRUE(has_square_1024);
  EXPECT_TRUE(has_square_2048);
  EXPECT_TRUE(has_square_4096);
  EXPECT_TRUE(has_skinny_m_small);
  EXPECT_TRUE(has_skinny_n_small);
  EXPECT_TRUE(has_large_k_1024);
  EXPECT_TRUE(has_large_k_16384);
  EXPECT_TRUE(has_split_k_16384);
  EXPECT_TRUE(has_transformer_decode);
}

TEST(OnnxLightBackendKernels, GemmBigBenchmarkCorpusCovers8192And16384OnEveryAxis) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  std::vector<TestCase> cases =
      CollectTestCases("Gemm", /*include_big=*/true, core::backend_test::TestMode::BENCHMARK);

  size_t big_cases = 0;
  bool has_large_m = false;
  bool has_large_n = false;
  bool has_large_k = false;
  bool has_larger_m = false;
  bool has_larger_n = false;
  bool has_larger_k = false;
  bool has_float32 = false;
  bool has_float64 = false;
  bool has_float16 = false;
  bool has_bfloat16 = false;
  for (const TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_gemm_big_", 0) != 0) {
      continue;
    }
    ++big_cases;
    EXPECT_FALSE(test_case.materialized());
    has_large_m |= test_case.name.find("_m8192_n128_k128_") != std::string::npos;
    has_large_n |= test_case.name.find("_m128_n8192_k128_") != std::string::npos;
    has_large_k |= test_case.name.find("_m128_n128_k8192_") != std::string::npos;
    has_larger_m |= test_case.name.find("_m16384_n128_k128_") != std::string::npos;
    has_larger_n |= test_case.name.find("_m128_n16384_k128_") != std::string::npos;
    has_larger_k |= test_case.name.find("_m128_n128_k16384_") != std::string::npos;
    has_float32 |= test_case.name.find("_float32_") != std::string::npos;
    has_float64 |= test_case.name.find("_float64_") != std::string::npos;
    has_float16 |= test_case.name.find("_float16_") != std::string::npos;
    has_bfloat16 |= test_case.name.find("_bfloat16_") != std::string::npos;
  }
  EXPECT_EQ(big_cases, 24U);
  EXPECT_TRUE(has_large_m);
  EXPECT_TRUE(has_large_n);
  EXPECT_TRUE(has_large_k);
  EXPECT_TRUE(has_larger_m);
  EXPECT_TRUE(has_larger_n);
  EXPECT_TRUE(has_larger_k);
  EXPECT_TRUE(has_float32);
  EXPECT_TRUE(has_float64);
  EXPECT_TRUE(has_float16);
  EXPECT_TRUE(has_bfloat16);
}

TEST(OnnxLightBackendKernels, BenchmarksOmitExpectedOutputsByDefault) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  const std::vector<TestCase> cases =
      CollectTestCases("", /*include_big=*/false, core::backend_test::TestMode::BENCHMARK);
  ASSERT_FALSE(cases.empty());
  for (const TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_", 0) != 0) {
      continue;
    }
    EXPECT_FALSE(test_case.has_expected_outputs()) << test_case.name;
  }
}

TEST(OnnxLightBackendKernels, BenchmarksGenerateExpectedOutputsWhenRequested) {
  onnx_light_cpu::backend_test::RegisterCpuKernelBackendTestCases();
  std::vector<TestCase> cases =
      CollectTestCases("Not", /*include_big=*/false, core::backend_test::TestMode::BENCHMARK,
                       /*generate_benchmark_expected_outputs=*/true);
  ASSERT_FALSE(cases.empty());
  for (TestCase &test_case : cases) {
    if (test_case.name.rfind("test_cpu_", 0) == 0) {
      TestCaseUnloadGuard unload_guard(test_case);
      ASSERT_EQ(test_case.data_sets().size(), 1u) << test_case.name;
      EXPECT_TRUE(test_case.data_sets()[0].expected_outputs_generated) << test_case.name;
      EXPECT_FALSE(test_case.data_sets()[0].outputs.empty()) << test_case.name;
    }
  }
}

TEST(OnnxLightBackendKernels, BenchmarkOutputCallbackRunsOnlyWhenRequested) {
  int input_only_output_calls = 0;
  TestCase input_only("input_only");
  input_only.build = [&input_only_output_calls](bool generate_expected_outputs) {
    core::backend_test::BuiltCase built;
    if (generate_expected_outputs) {
      ++input_only_output_calls;
    }
    built.data_sets.push_back(
        DataSet{{Tensor::FromBool({1}, {1})}, {}, {"input"}, {}, generate_expected_outputs});
    return built;
  };
  input_only.set_expected_outputs_generated(false);
  EXPECT_FALSE(input_only.data_sets()[0].expected_outputs_generated);
  EXPECT_TRUE(input_only.data_sets()[0].outputs.empty());
  EXPECT_EQ(input_only_output_calls, 0);
  EXPECT_EQ(input_only.data_sets().size(), 1u);
  EXPECT_EQ(input_only_output_calls, 0);

  int requested_output_calls = 0;
  TestCase requested("requested");
  requested.build = [&requested_output_calls](bool generate_expected_outputs) {
    core::backend_test::BuiltCase built;
    std::vector<Tensor> outputs;
    if (generate_expected_outputs) {
      ++requested_output_calls;
      outputs.emplace_back(Tensor::FromBool({1}, {1}));
    }
    built.data_sets.push_back(DataSet{{Tensor::FromBool({1}, {1})},
                                      std::move(outputs),
                                      {"input"},
                                      {"output"},
                                      generate_expected_outputs});
    return built;
  };
  EXPECT_TRUE(requested.data_sets()[0].expected_outputs_generated);
  EXPECT_EQ(requested.data_sets()[0].outputs.size(), 1u);
  EXPECT_EQ(requested_output_calls, 1);
  EXPECT_EQ(requested.data_sets().size(), 1u);
  EXPECT_EQ(requested_output_calls, 1);
}

} // namespace
