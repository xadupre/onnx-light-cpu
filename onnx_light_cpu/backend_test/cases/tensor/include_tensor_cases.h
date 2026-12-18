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

void RegisterCpuGatherCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuNonZeroCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuScatterNDCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuSliceCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuConcatCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuSplitCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuCastCases(std::vector<TestCase> &registry, TestMode mode);
void RegisterCpuTileCases(std::vector<TestCase> &registry, TestMode mode);

void CollectCpuTensorTestCases(std::vector<TestCase> &registry, const std::string &op_type = "",
                               TestMode mode = TestMode::TEST);

} // namespace onnx_light_cpu::backend_test
