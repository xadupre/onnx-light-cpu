// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/backend_test/test_case_registry.h"

#include <string>
#include <vector>

namespace onnx_light_cpu::backend_test {

using ONNX_LIGHT_NAMESPACE::core::backend_test::TestCase;
using ONNX_LIGHT_NAMESPACE::core::backend_test::TestMode;

void RegisterCpuBiasGeluCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuFusedMatMulCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMicrosoftGeluCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuCDistCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuCausalConvWithStateCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuGatherBlockQuantizedCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuGroupQueryAttentionCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMicrosoftAttentionCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMultiHeadAttentionCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMatMulNBitsCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMoECases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuQMoECases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuQMoEReferenceCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMicrosoftLinearAttentionCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuMicrosoftRotaryEmbeddingCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuSkipLayerNormalizationCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuSkipSimplifiedLayerNormalizationCases(std::vector<TestCase> &registry,
                                                      TestMode mode);

void CollectCpuMicrosoftTestCases(std::vector<TestCase> &registry, const std::string &op_type = "",
                                  TestMode mode = TestMode::TEST);

} // namespace onnx_light_cpu::backend_test
