// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/tensor/scatter_nd.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/tensor/cast.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace ml_cpu_compute {
namespace {

[[noreturn]] void Invalid(const char *message) {
  throw std::invalid_argument(std::string("ml_cpu_compute::ScatterND: ") + message);
}

std::size_t ElementSize(DataType type, ScatterNDReduction reduction) {
  const bool float8 = type == DataType::FLOAT8E4M3FN || type == DataType::FLOAT8E4M3FNUZ ||
                      type == DataType::FLOAT8E5M2 || type == DataType::FLOAT8E5M2FNUZ ||
                      type == DataType::FLOAT8E8M0;
  if (!float8 && !IsCastNumericType(type)) {
    Invalid("unsupported dtype.");
  }
  if (reduction != ScatterNDReduction::None && (type == DataType::BOOL || float8)) {
    Invalid("unsupported dtype for reduction other than 'none'.");
  }
  return float8 ? sizeof(uint8_t) : CastElementSize(type);
}

bool Overlaps(const void *source, std::size_t source_bytes, const void *output,
              std::size_t output_bytes) {
  if (source_bytes == 0 || output_bytes == 0) {
    return false;
  }
  const auto a = reinterpret_cast<std::uintptr_t>(source);
  const auto b = reinterpret_cast<std::uintptr_t>(output);
  return a <= b ? b - a < source_bytes : a - b < output_bytes;
}

template <typename T> T Load(const uint8_t *source) {
  T value;
  std::memcpy(&value, source, sizeof(T));
  return value;
}

template <ScatterNDReduction Op, typename T> T ApplyReduction(T a, T b) {
  if constexpr (Op == ScatterNDReduction::None) {
    return b;
  } else if constexpr (Op == ScatterNDReduction::Add || Op == ScatterNDReduction::Mul) {
    if constexpr (std::is_integral_v<T>) {
      // Widen before arithmetic to avoid signed promotion of narrow unsigned types.
      using U = std::make_unsigned_t<T>;
      const uint64_t x = static_cast<U>(a), y = static_cast<U>(b);
      if constexpr (Op == ScatterNDReduction::Add) {
        return std::bit_cast<T>(static_cast<U>(x + y));
      } else {
        return std::bit_cast<T>(static_cast<U>(x * y));
      }
    } else if constexpr (Op == ScatterNDReduction::Add) {
      return a + b;
    } else {
      return a * b;
    }
  } else if constexpr (Op == ScatterNDReduction::Min) {
    return a < b ? a : b;
  } else {
    return a > b ? a : b;
  }
}

template <typename T, ScatterNDReduction Op, bool Aligned>
void Reduce(uint8_t *output, const uint8_t *updates, std::size_t count) {
  if constexpr (Aligned) {
    auto *dst = reinterpret_cast<T *>(output);
    const auto *src = reinterpret_cast<const T *>(updates);
    for (std::size_t i = 0; i < count; ++i) {
      dst[i] = ApplyReduction<Op>(dst[i], src[i]);
    }
  } else {
    for (std::size_t i = 0; i < count; ++i) {
      const auto byte_offset = i * sizeof(T);
      const T value =
          ApplyReduction<Op>(Load<T>(output + byte_offset), Load<T>(updates + byte_offset));
      std::memcpy(output + byte_offset, &value, sizeof(T));
    }
  }
}

template <bool Bfloat, ScatterNDReduction Op> uint16_t ApplyHalf(uint16_t a, uint16_t b);

template <bool Bfloat, ScatterNDReduction Op, bool Aligned>
void ReduceHalf(uint8_t *output, const uint8_t *updates, std::size_t count) {
  constexpr auto reduce = ApplyHalf<Bfloat, Op>;
  if constexpr (Aligned) {
    auto *dst = reinterpret_cast<uint16_t *>(output);
    const auto *src = reinterpret_cast<const uint16_t *>(updates);
    for (std::size_t i = 0; i < count; ++i) {
      dst[i] = reduce(dst[i], src[i]);
    }
  } else {
    for (std::size_t i = 0; i < count; ++i) {
      const auto byte_offset = i * sizeof(uint16_t);
      const uint16_t value =
          reduce(Load<uint16_t>(output + byte_offset), Load<uint16_t>(updates + byte_offset));
      std::memcpy(output + byte_offset, &value, sizeof(uint16_t));
    }
  }
}

using ReduceFn = void (*)(uint8_t *, const uint8_t *, std::size_t);

template <bool Bfloat, ScatterNDReduction Op> uint16_t ApplyHalf(uint16_t a, uint16_t b) {
  if constexpr (Op == ScatterNDReduction::None) {
    return b;
  } else if constexpr (Bfloat) {
    return detail::FloatToBFloat16Bits(
        ApplyReduction<Op>(detail::Bfloat16BitsToFloat(a), detail::Bfloat16BitsToFloat(b)));
  } else {
    return detail::FloatToFloat16Bits(
        ApplyReduction<Op>(detail::Float16BitsToFloat(a), detail::Float16BitsToFloat(b)));
  }
}

// Wide slices are split into chunks of this many elements.
constexpr int64_t kChunkElements = 4096;
// Waking parked workers costs about 100 microseconds per dispatch, more than a
// serial scatter of tens of thousands of tuples. Scatter is bound by memory,
// so it is parallelized only when the serial run takes milliseconds: large
// inputs to copy, many scattered narrow destinations (latency bound) or many
// elements of wide slices.
constexpr int64_t kParallelCopyBytes = int64_t{16} << 20;
constexpr int64_t kParallelNarrowTuples = int64_t{1} << 19;
constexpr int64_t kParallelScanElements = int64_t{1} << 20;
constexpr int64_t kParallelSliceElements = int64_t{1} << 21;

template <typename T, ScatterNDReduction Op> ReduceFn NumericReducer(bool aligned) {
  return aligned ? Reduce<T, Op, true> : Reduce<T, Op, false>;
}

template <ScatterNDReduction Op> ReduceFn ReducerForType(DataType type, bool aligned) {
  switch (type) {
  case DataType::FLOAT:
    return NumericReducer<float, Op>(aligned);
  case DataType::DOUBLE:
    return NumericReducer<double, Op>(aligned);
  case DataType::FLOAT16:
    return aligned ? ReduceHalf<false, Op, true> : ReduceHalf<false, Op, false>;
  case DataType::BFLOAT16:
    return aligned ? ReduceHalf<true, Op, true> : ReduceHalf<true, Op, false>;
  case DataType::INT8:
    return NumericReducer<int8_t, Op>(aligned);
  case DataType::UINT8:
    return NumericReducer<uint8_t, Op>(aligned);
  case DataType::INT16:
    return NumericReducer<int16_t, Op>(aligned);
  case DataType::UINT16:
    return NumericReducer<uint16_t, Op>(aligned);
  case DataType::INT32:
    return NumericReducer<int32_t, Op>(aligned);
  case DataType::UINT32:
    return NumericReducer<uint32_t, Op>(aligned);
  case DataType::INT64:
    return NumericReducer<int64_t, Op>(aligned);
  case DataType::UINT64:
    return NumericReducer<uint64_t, Op>(aligned);
  default:
    Invalid("unsupported reduction dtype.");
  }
}

ReduceFn Reducer(DataType type, ScatterNDReduction reduction, bool aligned) {
  switch (reduction) {
  case ScatterNDReduction::Add:
    return ReducerForType<ScatterNDReduction::Add>(type, aligned);
  case ScatterNDReduction::Mul:
    return ReducerForType<ScatterNDReduction::Mul>(type, aligned);
  case ScatterNDReduction::Min:
    return ReducerForType<ScatterNDReduction::Min>(type, aligned);
  case ScatterNDReduction::Max:
    return ReducerForType<ScatterNDReduction::Max>(type, aligned);
  default:
    Invalid("unsupported reduction.");
  }
}

int64_t DestinationBucket(std::size_t prefix, std::size_t slice_bytes, int64_t buckets) {
  uint64_t value = static_cast<uint64_t>(prefix * slice_bytes) / kExecutionSimdWidthBytes;
  value ^= value >> 30;
  value *= UINT64_C(0xbf58476d1ce4e5b9);
  value ^= value >> 27;
  value *= UINT64_C(0x94d049bb133111eb);
  value ^= value >> 31;
  return static_cast<int64_t>(value & static_cast<uint64_t>(buckets - 1));
}

template <typename Index>
void Scatter(const void *data, const Index *indices, const void *updates, void *output,
             DataType type, std::span<const int64_t> shape, int64_t k, int64_t tuples,
             ScatterNDReduction reduction) {
  constexpr const char *name = "ml_cpu_compute::ScatterND";
  if (shape.empty() || k < 1 || static_cast<uint64_t>(k) > shape.size() || tuples < 0) {
    Invalid("invalid rank or tuple count.");
  }
  switch (reduction) {
  case ScatterNDReduction::None:
  case ScatterNDReduction::Add:
  case ScatterNDReduction::Mul:
  case ScatterNDReduction::Min:
  case ScatterNDReduction::Max:
    break;
  default:
    Invalid("unsupported reduction.");
  }
  const auto width = ElementSize(type, reduction);
  const auto bytes = [&](int64_t count) {
    return CheckedDimension(CheckedIndexMultiply(count, width, name, "byte size"), name,
                            "byte size");
  };
  const int64_t elements = CheckedShapeIndexProduct(shape, name, "data shape");
  const int64_t slice = CheckedShapeIndexProduct(shape.subspan(k), name, "slice shape");
  const auto output_bytes = bytes(elements);
  const auto slice_bytes = bytes(slice);
  const auto update_bytes = bytes(CheckedIndexMultiply(tuples, slice, name, "updates"));
  const auto index_bytes = CheckedByteSize(
      CheckedDimension(CheckedIndexMultiply(tuples, k, name, "indices"), name, "indices"),
      sizeof(Index), name, "indices");
  if ((output_bytes && (!data || !output)) || (update_bytes && !updates) ||
      (index_bytes && !indices)) {
    Invalid("null buffer.");
  }
  if (Overlaps(data, output_bytes, output, output_bytes) ||
      Overlaps(indices, index_bytes, output, output_bytes) ||
      Overlaps(updates, update_bytes, output, output_bytes)) {
    Invalid("output must not overlap data, indices or updates.");
  }
  const auto entry_count = CheckedDimension(slice ? tuples : 0, name, "tuple count");
  ExecutionBuffer offsets_buffer(
      CheckedByteSize(entry_count, sizeof(std::size_t), name, "offsets"));
  auto *offsets = static_cast<std::size_t *>(offsets_buffer.data());
  // Returns false for an out-of-range coordinate; never throws.
  const auto locate = [&](int64_t t, std::size_t &offset) {
    offset = 0;
    for (int64_t j = 0; j < k; ++j) {
      int64_t index = Load<Index>(reinterpret_cast<const uint8_t *>(indices) +
                                  static_cast<std::size_t>(t * k + j) * sizeof(Index));
      const int64_t dim = shape[j];
      if (index < -dim || index >= dim) {
        return false;
      }
      if (index < 0) {
        index += dim;
      }
      if (slice != 0) {
        offset = offset * static_cast<std::size_t>(dim) + static_cast<std::size_t>(index);
      }
    }
    return true;
  };
  auto *destination = static_cast<uint8_t *>(output);
  const auto *source = static_cast<const uint8_t *>(data);
  const auto *changes = static_cast<const uint8_t *>(updates);
  const auto is_aligned = [width](const void *p) {
    return reinterpret_cast<std::uintptr_t>(p) % width == 0;
  };
  // Fixed sizes compile to a single move instead of a libc call per tuple.
  const auto copy_slice = [slice_bytes](uint8_t *dst, const uint8_t *src) {
    switch (slice_bytes) {
    case 1:
      std::memcpy(dst, src, 1);
      break;
    case 2:
      std::memcpy(dst, src, 2);
      break;
    case 4:
      std::memcpy(dst, src, 4);
      break;
    case 8:
      std::memcpy(dst, src, 8);
      break;
    default:
      std::memcpy(dst, src, slice_bytes);
    }
  };
  const auto copy_input = [&] {
    ExecuteRanges(
        static_cast<int64_t>(output_bytes),
        ExecutionSchedule{kParallelCopyBytes, kParallelCopyBytes / 4, ExecutionThreadCount()},
        int64_t{64}, [&](int64_t begin, int64_t end) {
          std::memcpy(destination + begin, source + begin, end - begin);
        });
  };

  const ReduceFn reduce =
      reduction == ScatterNDReduction::None
          ? nullptr
          : Reducer(type, reduction, is_aligned(destination) && is_aligned(changes));

  // Narrow destinations (below a cache line): tuples are partitioned by
  // contiguous destination regions, one per worker. Each region owner copies
  // its part of the input and applies its tuples in tuple order, so every
  // reduction stays exact (repeated destinations included) and no cache line is
  // written by two workers.
  bool offsets_ready = false;
  const int64_t slots = slice ? elements / slice : 0;
  // Slots per region; region boundaries fall on cache lines relative to the output.
  const auto region_span = [&](int64_t regions) {
    const int64_t step =
        kExecutionSimdWidthBytes /
        std::gcd<int64_t>(kExecutionSimdWidthBytes, static_cast<int64_t>(slice_bytes));
    return ((slots + regions - 1) / regions + step - 1) / step * step;
  };
  const int64_t regions =
      slice != 0 && slice_bytes < static_cast<std::size_t>(kExecutionSimdWidthBytes)
          ? std::min(ExecutionBlockCount(tuples, ExecutionSchedule{kParallelNarrowTuples,
                                                                   kParallelNarrowTuples / 4,
                                                                   ExecutionThreadCount()}),
                     slots)
          : 0;
  if (regions > 1) {
    const auto region_count = static_cast<std::size_t>(regions);
    const int64_t span = region_span(regions);
    const int64_t chunk = (tuples + regions - 1) / regions;
    // counts[c * stride + r]: tuples of chunk c in region r, then write cursors.
    // Rows are padded to whole cache lines: each chunk owns its counters.
    constexpr auto line = static_cast<std::size_t>(kExecutionSimdWidthBytes) / sizeof(int64_t);
    const std::size_t stride = (region_count + line - 1) / line * line;
    ExecutionBuffer counts_buffer(
        CheckedByteSize(CheckedAdd(CheckedMultiply(region_count + 1, stride, name, "region counts"),
                                   line, name, "region counts"),
                        sizeof(int64_t), name, "region counts"));
    ExecutionBuffer order_buffer(
        CheckedByteSize(entry_count, sizeof(int64_t), name, "partitioned tuples"));
    const auto counts_address =
        (reinterpret_cast<std::uintptr_t>(counts_buffer.data()) + kExecutionSimdWidthBytes - 1) &
        ~static_cast<std::uintptr_t>(kExecutionSimdWidthBytes - 1);
    auto *counts = reinterpret_cast<int64_t *>(counts_address);
    auto *starts = counts + region_count * stride;
    auto *order = static_cast<int64_t *>(order_buffer.data());
    std::fill_n(counts, region_count * stride, int64_t{0});
    const ExecutionSchedule one_per_worker{1, 1, regions};
    std::atomic<bool> invalid{false};
    ExecuteRanges(regions, one_per_worker, [&](int64_t first, int64_t last) {
      for (int64_t c = first; c < last; ++c) {
        int64_t *row = counts + c * static_cast<int64_t>(stride);
        for (int64_t t = c * chunk, end = std::min(tuples, t + chunk); t < end; ++t) {
          std::size_t offset;
          if (!locate(t, offset)) {
            invalid.store(true, std::memory_order_relaxed);
            return;
          }
          std::construct_at(offsets + t, offset);
          ++row[static_cast<int64_t>(offset) / span];
        }
      }
    });
    if (invalid.load(std::memory_order_relaxed)) {
      Invalid("index out of range.");
    }
    offsets_ready = true;
    // Region-major, then chunk order: each region keeps the tuple order.
    int64_t total = 0, busiest = 0;
    for (int64_t r = 0; r < regions; ++r) {
      starts[r] = total;
      for (int64_t c = 0; c < regions; ++c) {
        int64_t &count = counts[c * static_cast<int64_t>(stride) + r];
        const int64_t in_chunk = count;
        count = total;
        total += in_chunk;
      }
      busiest = std::max(busiest, total - starts[r]);
    }
    starts[regions] = total;
    // Skip the parallel passes when most tuples land in one region.
    if (busiest * 2 <= tuples) {
      ExecuteRanges(regions, one_per_worker, [&](int64_t first, int64_t last) {
        for (int64_t c = first; c < last; ++c) {
          const int64_t low = std::min(slots, c * span), high = std::min(slots, low + span);
          std::memcpy(destination + low * slice_bytes, source + low * slice_bytes,
                      static_cast<std::size_t>(high - low) * slice_bytes);
          int64_t *cursor = counts + c * static_cast<int64_t>(stride);
          for (int64_t t = c * chunk, end = std::min(tuples, t + chunk); t < end; ++t) {
            order[cursor[static_cast<int64_t>(offsets[t]) / span]++] = t;
          }
        }
      });
      ExecuteRanges(regions, one_per_worker, [&](int64_t first, int64_t last) {
        for (int64_t i = starts[first]; i < starts[last]; ++i) {
          const int64_t t = order[i];
          auto *dst = destination + offsets[t] * slice_bytes;
          const auto *src = changes + t * slice_bytes;
          if (reduce) {
            reduce(dst, src, static_cast<std::size_t>(slice));
          } else {
            copy_slice(dst, src);
          }
        }
      });
      return;
    }
  }

  for (int64_t t = 0; !offsets_ready && t < tuples; ++t) {
    std::size_t offset;
    if (!locate(t, offset)) {
      Invalid("index out of range.");
    }
    if (slice != 0) {
      std::construct_at(offsets + t, offset);
    }
  }
  if (!slice) {
    return;
  }
  // Avoid copying discarded large slices when a few tuples target the same destination.
  constexpr std::size_t skipped = std::numeric_limits<std::size_t>::max();
  int64_t active_tuples = tuples;
  if (reduction == ScatterNDReduction::None && slice_bytes >= 4096 && tuples <= 64) {
    for (int64_t t = 0; t < tuples; ++t) {
      for (int64_t later = t + 1; later < tuples; ++later) {
        if (offsets[t] == offsets[later]) {
          offsets[t] = skipped;
          --active_tuples;
          break;
        }
      }
    }
  }

  const int64_t work = CheckedIndexMultiply(active_tuples, slice, name, "update work");
  // Wider destinations below a chunk: each worker owns a contiguous region of
  // destinations, copies its part of the input and scans the offsets to apply,
  // in tuple order, the tuples landing in it. A single dispatch, exact for every
  // reduction.
  const int64_t owners =
      slice < kChunkElements
          ? std::min(ExecutionBlockCount(work, ExecutionSchedule{kParallelScanElements,
                                                                 kParallelScanElements / 4,
                                                                 ExecutionThreadCount()}),
                     slots)
          : 0;
  if (owners > 1) {
    const int64_t span = region_span(owners);
    ExecuteRanges(owners, ExecutionSchedule{1, 1, owners}, [&](int64_t first, int64_t last) {
      const auto low = static_cast<std::size_t>(std::min(slots, first * span));
      const auto high = static_cast<std::size_t>(std::min(slots, last * span));
      std::memcpy(destination + low * slice_bytes, source + low * slice_bytes,
                  (high - low) * slice_bytes);
      for (int64_t t = 0; t < tuples; ++t) {
        // Skipped tuples carry the largest offset and fall outside every region.
        if (offsets[t] - low < high - low) {
          auto *dst = destination + offsets[t] * slice_bytes;
          const auto *src = changes + t * slice_bytes;
          if (reduce) {
            reduce(dst, src, static_cast<std::size_t>(slice));
          } else {
            copy_slice(dst, src);
          }
        }
      }
    });
    return;
  }
  const int64_t workers = ExecutionBlockCount(work, ExecutionSchedule{kParallelSliceElements,
                                                                      kParallelSliceElements / 4,
                                                                      ExecutionThreadCount()});
  // Destination partitioning costs a few operations per tuple: it pays off once a
  // slice spans a cache line, not for scalar destinations, which stay in tuple order.
  const int64_t partitions =
      workers > 1 && slice_bytes >= static_cast<std::size_t>(kExecutionSimdWidthBytes)
          ? static_cast<int64_t>(
                std::bit_floor(static_cast<uint64_t>(std::min(workers, active_tuples))))
          : 0;
  const int64_t chunks = partitions ? 1 + (slice - 1) / kChunkElements : 0;
  const int64_t tasks = CheckedIndexMultiply(partitions, chunks, name, "work items");
  const auto partition_count = CheckedDimension(partitions, name, "partition count");
  const auto bucket_slots =
      partitions ? CheckedAdd(CheckedMultiply(partition_count, 2, name, "partition storage"), 1,
                              name, "partition storage")
                 : 0;
  ExecutionBuffer bucket_buffer(
      CheckedByteSize(bucket_slots, sizeof(int64_t), name, "partition storage"));
  ExecutionBuffer order_buffer(
      CheckedByteSize(partitions ? CheckedDimension(active_tuples, name, "active tuples") : 0,
                      sizeof(int64_t), name, "partitioned tuples"));
  auto *starts = static_cast<int64_t *>(bucket_buffer.data());
  auto *order = static_cast<int64_t *>(order_buffer.data());
  if (partitions) {
    auto *cursor = starts + partition_count + 1;
    std::fill_n(starts, partition_count + 1, int64_t{0});
    for (int64_t t = 0; t < tuples; ++t) {
      if (offsets[t] != skipped) {
        ++starts[DestinationBucket(offsets[t], slice_bytes, partitions) + 1];
      }
    }
    for (int64_t bucket = 0; bucket < partitions; ++bucket) {
      starts[bucket + 1] += starts[bucket];
      cursor[bucket] = starts[bucket];
    }
    // Stable partitioning keeps every destination's tuple order without sorting.
    for (int64_t t = 0; t < tuples; ++t) {
      if (offsets[t] != skipped) {
        order[cursor[DestinationBucket(offsets[t], slice_bytes, partitions)]++] = t;
      }
    }
  }
  copy_input();
  if (!partitions) {
    for (int64_t t = 0; t < tuples; ++t) {
      if (offsets[t] != skipped) {
        auto *dst = destination + offsets[t] * slice_bytes;
        const auto *src = changes + t * slice_bytes;
        if (reduce) {
          reduce(dst, src, static_cast<std::size_t>(slice));
        } else {
          copy_slice(dst, src);
        }
      }
    }
    return;
  }
  ExecuteRanges(tasks, ExecutionSchedule{1, 1, workers}, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t bucket = task % partitions;
      const int64_t start = (task / partitions) * kChunkElements;
      const auto count = static_cast<std::size_t>(std::min<int64_t>(kChunkElements, slice - start));
      const auto offset = static_cast<std::size_t>(start) * width;
      if (!reduce) {
        for (int64_t i = starts[bucket]; i < starts[bucket + 1]; ++i) {
          const int64_t t = order[i];
          std::memcpy(destination + offsets[t] * slice_bytes + offset,
                      changes + t * slice_bytes + offset, count * width);
        }
      } else {
        for (int64_t i = starts[bucket]; i < starts[bucket + 1]; ++i) {
          const int64_t t = order[i];
          reduce(destination + offsets[t] * slice_bytes + offset,
                 changes + t * slice_bytes + offset, count);
        }
      }
    }
  });
}

} // namespace

void ScatterND(const void *data, const int32_t *indices, const void *updates, void *output,
               DataType type, std::span<const int64_t> shape, int64_t k, int64_t tuples,
               ScatterNDReduction reduction) {
  Scatter(data, indices, updates, output, type, shape, k, tuples, reduction);
}

void ScatterND(const void *data, const int64_t *indices, const void *updates, void *output,
               DataType type, std::span<const int64_t> shape, int64_t k, int64_t tuples,
               ScatterNDReduction reduction) {
  Scatter(data, indices, updates, output, type, shape, k, tuples, reduction);
}

} // namespace ml_cpu_compute
