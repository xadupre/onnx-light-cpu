// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/tensor/tile.h"

#include "ml_cpu_compute/execution.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace ml_cpu_compute {
namespace {

int64_t InputOffset(const TileCopyPlan &plan, int64_t block) {
  int64_t offset = 0;
  for (std::size_t i = plan.rank; i-- > 0;) {
    const int64_t coordinate = block % plan.output_dimensions[i];
    block /= plan.output_dimensions[i];
    offset += (coordinate % plan.input_dimensions[i]) * plan.input_strides[i];
  }
  return offset;
}

void CopyUnits(const uint8_t *data, uint8_t *output, const TileCopyPlan &plan, int64_t begin,
               int64_t end) {
  const std::size_t unit = plan.unit_bytes;
  while (begin < end) {
    const int64_t block = begin / plan.repeats;
    const int64_t last = std::min(end, (block + 1) * plan.repeats);
    uint8_t *destination = output + static_cast<std::size_t>(begin) * unit;
    std::memcpy(destination, data + InputOffset(plan, block), unit);
    // Doubles the already written copies: small blocks need few memcpy calls.
    const std::size_t total = static_cast<std::size_t>(last - begin) * unit;
    for (std::size_t written = unit; written < total;) {
      const std::size_t count = std::min(written, total - written);
      std::memcpy(destination + written, destination, count);
      written += count;
    }
    begin = last;
  }
}

} // namespace

void TileCopy(const void *data, void *output, const TileCopyPlan &plan) {
  if (plan.blocks == 0 || plan.repeats == 0 || plan.unit_bytes == 0) {
    return;
  }
  const auto *source = static_cast<const uint8_t *>(data);
  auto *destination = static_cast<uint8_t *>(output);
  const int64_t units = plan.blocks * plan.repeats;
  auto copy = [&](int64_t begin, int64_t end) { CopyUnits(source, destination, plan, begin, end); };
  constexpr std::size_t kParallelBytes = 1024 * 1024;
  constexpr std::size_t kBlockBytes = 256 * 1024;
  const std::size_t bytes = plan.unit_bytes;
  const auto *executor = CurrentExecutionExecutor();
  if (static_cast<std::size_t>(units) * bytes < kParallelBytes || ExecutionInParallelRegion() ||
      executor == nullptr || executor->run_blocks == nullptr || ExecutionThreadCount() <= 1 ||
      units > std::numeric_limits<int64_t>::max() - ExecutionThreadCount()) {
    copy(0, units);
    return;
  }
  ExecutionSchedule schedule;
  schedule.min_parallel_size = static_cast<int64_t>(1 + (kParallelBytes - 1) / bytes);
  schedule.min_block_size = static_cast<int64_t>(1 + (kBlockBytes - 1) / bytes);
  schedule.max_participants = ExecutionThreadCount();
  ExecuteRanges(units, schedule, copy);
}

} // namespace ml_cpu_compute
