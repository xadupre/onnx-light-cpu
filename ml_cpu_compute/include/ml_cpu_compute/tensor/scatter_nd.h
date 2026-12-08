// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cpu_compute/data_type.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ml_cpu_compute {

enum class ScatterNDReduction { None, Add, Mul, Min, Max };

/// Contiguous ScatterND with nonoverlapping output. Validates dimensions, index
/// bounds, pointers and arithmetic before writing. Buffers must have the sizes
/// implied by shape, tuples and indexed_rank. Duplicate updates retain tuple
/// order (last tuple wins for None). Numeric reductions round after each update.
/// None preserves every fixed-width payload, including float8 and bool; numeric
/// reductions support integer, float, double, float16 and bfloat16 types.
void ScatterND(const void *data, const int32_t *indices, const void *updates, void *output,
               DataType type, std::span<const int64_t> shape, int64_t indexed_rank, int64_t tuples,
               ScatterNDReduction reduction = ScatterNDReduction::None);
void ScatterND(const void *data, const int64_t *indices, const void *updates, void *output,
               DataType type, std::span<const int64_t> shape, int64_t indexed_rank, int64_t tuples,
               ScatterNDReduction reduction = ScatterNDReduction::None);

} // namespace ml_cpu_compute
