// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/com_microsoft/matmul_nbits.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/com_microsoft/matmul_nbits_panel.h"
#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/gemm/gemm_plan.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/math.h"
#include "ml_cpu_compute/simd_level.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ml_cpu_compute {

#ifdef ML_CPU_COMPUTE_HAVE_AVX2
void MatMulNBitsAccuracy4Float32Avx2(const float *a, const std::uint8_t *packed_weights,
                                     const std::int32_t *weight_sums, const float *block_scales,
                                     const float *bias, float *y, std::size_t rows, std::size_t k,
                                     std::size_t n, std::int64_t max_participants);
void MatMulNBitsAccuracy4DepthPairsAvx2(const float *a, const std::uint8_t *weights,
                                        const float *scales, const float *bias, float *y,
                                        std::size_t rows, std::size_t k, std::size_t n,
                                        std::int64_t max_participants);
#endif

#if defined(ML_CPU_COMPUTE_HAVE_AVX512VNNI) && defined(ML_CPU_COMPUTE_HAVE_AVX512BW)
void MatMulNBitsAccuracy4Float32Avx512Vnni(const float *a, const std::uint8_t *packed_weights,
                                           const std::int32_t *weight_sums,
                                           const float *block_scales, const float *bias, float *y,
                                           std::size_t rows, std::size_t k, std::size_t n,
                                           std::int64_t max_participants);
#endif

namespace {

struct FloatCodec {
  using Storage = float;
  static float Load(float value) noexcept { return value; }
  static float Store(float value) noexcept { return value; }
};

struct Float16Codec {
  using Storage = std::uint16_t;
  static float Load(std::uint16_t value) noexcept { return detail::Float16BitsToFloat(value); }
  static std::uint16_t Store(float value) noexcept { return detail::FloatToFloat16Bits(value); }
};

struct BFloat16Codec {
  using Storage = std::uint16_t;
  static float Load(std::uint16_t value) noexcept { return detail::Bfloat16BitsToFloat(value); }
  static std::uint16_t Store(float value) noexcept { return detail::FloatToBFloat16Bits(value); }
};

void NBitsPanelScalar(const float *a, const float *b, float *sums, std::size_t rows,
                      std::size_t depth) {
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t p = 0; p < depth; ++p) {
      for (std::size_t column = 0; column < detail::kNBitsColumns; ++column) {
        sums[row * detail::kNBitsColumns + column] +=
            a[row * detail::kNBitsBlock + p] * b[p * detail::kNBitsColumns + column];
      }
    }
  }
}

detail::NBitsPanelFn SelectPanel() {
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (DetectSimdLevel() >= SimdLevel::kAVX512) {
    return detail::NBitsPanelAvx512;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
  if (DetectSimdLevel() >= SimdLevel::kAVX2) {
    return detail::NBitsPanelAvx2;
  }
#endif
  return NBitsPanelScalar;
}

detail::NBitsPanelFn PanelImplementation() {
  static const auto panel = SelectPanel();
  return panel;
}

template <typename Codec, std::size_t Bits>
void MatMulNBitsPanels(const typename Codec::Storage *a, const std::uint8_t *b,
                       const typename Codec::Storage *scales, const typename Codec::Storage *bias,
                       typename Codec::Storage *y, std::size_t rows, std::size_t k, std::size_t n,
                       std::size_t k_blocks, std::size_t block_size, const void *zero_points,
                       bool packed_zero_points, const ExecutionSchedule &schedule) {
  using namespace detail;
  constexpr std::size_t kValuesPerByte = 8 / Bits;
  const std::size_t blob_size = block_size * Bits / 8;
  const std::size_t zero_stride = k_blocks / kValuesPerByte + (k_blocks % kValuesPerByte != 0);
  constexpr std::uint8_t kMask = static_cast<std::uint8_t>((1U << Bits) - 1U);
  constexpr int kZeroPoint = 1 << (Bits - 1);
  const NBitsPanelFn accumulate = PanelImplementation();
  static_assert(sizeof(float) * (kNBitsBlock * kNBitsColumns + kNBitsRows * kNBitsBlock +
                                 kNBitsRows * kNBitsColumns) ==
                kMatMulNBitsInt4WorkspaceBytes);
  const std::size_t column_tiles = n / kNBitsColumns + (n % kNBitsColumns != 0);
  const std::size_t row_tile =
      n <= 8 * kNBitsColumns ? std::min<std::size_t>(kNBitsRows, 64) : kNBitsRows;
  const std::size_t row_tiles = rows / row_tile + (rows % row_tile != 0);
  const std::size_t tiles = CheckedMultiply(row_tiles, column_tiles, "MatMulNBits", "panels");
  const auto tile_outputs =
      static_cast<std::int64_t>(std::min(rows, row_tile) * std::min(n, kNBitsColumns));
  const auto to_panels = [tile_outputs](std::int64_t outputs) {
    outputs = std::max<std::int64_t>(outputs, 1);
    return outputs / tile_outputs + (outputs % tile_outputs != 0);
  };
  const bool parallel =
      rows * n >= static_cast<std::size_t>(std::max<std::int64_t>(schedule.min_parallel_size, 1));
  const ExecutionSchedule panel_schedule{1, to_panels(schedule.min_block_size),
                                         parallel ? schedule.max_participants : 1};
  ExecuteRanges(
      static_cast<std::int64_t>(tiles), panel_schedule, [&](std::int64_t begin, std::int64_t end) {
        // Bounded per callback, including decode: never expand or repack all weights.
        float weights[kNBitsBlock * kNBitsColumns]{};
        float activations[kNBitsRows * kNBitsBlock];
        float sums[kNBitsRows * kNBitsColumns];
        for (auto tile = begin; tile < end; ++tile) {
          const std::size_t first_row = (tile / column_tiles) * row_tile;
          const std::size_t first_column = (tile % column_tiles) * kNBitsColumns;
          const auto mr = std::min(row_tile, rows - first_row);
          const auto nr = std::min(kNBitsColumns, n - first_column);
          std::fill_n(sums, kNBitsRows * kNBitsColumns, 0.0f);
          if (bias != nullptr) {
            for (std::size_t r = 0; r < mr; ++r) {
              for (std::size_t c = 0; c < nr; ++c) {
                sums[r * kNBitsColumns + c] = Codec::Load(bias[first_column + c]);
              }
            }
          }
          for (std::size_t first_k = 0; first_k < k;) {
            const auto block = first_k / block_size;
            const auto offset = first_k % block_size;
            const auto depth = std::min({kNBitsBlock, k - first_k, block_size - offset});
            for (std::size_t c = 0; c < nr; ++c) {
              const auto index = (first_column + c) * k_blocks + block;
              const auto *packed = b + index * blob_size + offset / kValuesPerByte;
              const float scale = Codec::Load(scales[index]);
              float zero = kZeroPoint;
              if (zero_points != nullptr) {
                if (packed_zero_points) {
                  const auto byte = static_cast<const std::uint8_t *>(
                      zero_points)[(first_column + c) * zero_stride + block / kValuesPerByte];
                  zero = (byte >> ((block % kValuesPerByte) * Bits)) & kMask;
                } else {
                  zero =
                      Codec::Load(static_cast<const typename Codec::Storage *>(zero_points)[index]);
                }
              }
              for (std::size_t p = 0; p < depth; ++p) {
                const int q = (packed[p / kValuesPerByte] >> ((p % kValuesPerByte) * Bits)) & kMask;
                weights[p * kNBitsColumns + c] = (static_cast<float>(q) - zero) * scale;
              }
            }
            for (std::size_t r = 0; r < mr; ++r) {
              for (std::size_t p = 0; p < depth; ++p) {
                activations[r * kNBitsBlock + p] =
                    Codec::Load(a[(first_row + r) * k + first_k + p]);
              }
            }
            accumulate(activations, weights, sums, mr, depth);
            first_k += depth;
          }
          for (std::size_t r = 0; r < mr; ++r) {
            for (std::size_t c = 0; c < nr; ++c) {
              y[(first_row + r) * n + first_column + c] = Codec::Store(sums[r * kNBitsColumns + c]);
            }
          }
        }
      });
}

template <typename Codec>
void MatMulNBitsTyped(const void *a_raw, const std::uint8_t *b, const void *scales_raw,
                      const void *bias_raw, void *y_raw, std::size_t rows, std::size_t k,
                      std::size_t n, std::size_t bits, std::size_t block_size,
                      const MatMulNBitsExecutionTuning &tuning, const void *zero_points,
                      bool packed_zero_points, std::int64_t accuracy_level) {
  if (accuracy_level < 0 || accuracy_level > 4) {
    throw std::invalid_argument("MatMulNBits accuracy_level must be in [0, 4].");
  }
  if (accuracy_level == 2 && !std::is_same_v<Codec, Float16Codec>) {
    throw std::invalid_argument("MatMulNBits accuracy_level 2 requires FLOAT16.");
  }
  if (!MatMulNBitsBlockSizeSupported(bits, block_size)) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulNBits: bits must be 2, 4, or 8 and block_size must be a power "
        "of two in [16, UINT32_MAX].");
  }
  if (bits != 2 && bits != 4 && bits != 8) {
    throw std::invalid_argument("ml_cpu_compute::MatMulNBits: bits must be 2, 4, or 8.");
  }
  if (rows == 0 || n == 0) {
    return;
  }
  using Storage = typename Codec::Storage;
  const auto *a = static_cast<const Storage *>(a_raw);
  const auto *scales = static_cast<const Storage *>(scales_raw);
  const auto *bias = static_cast<const Storage *>(bias_raw);
  auto *y = static_cast<Storage *>(y_raw);
  const std::size_t k_blocks =
      CheckedAdd(k, block_size - 1, "MatMulNBits", "K blocks") / block_size;
  const std::size_t values_per_byte = 8 / bits;
  const std::size_t blob_size =
      CheckedMultiply(block_size, bits, "MatMulNBits", "packed block bits") / 8;
  const std::uint8_t mask = static_cast<std::uint8_t>((1U << bits) - 1U);
  const float zero_point = static_cast<float>(1U << (bits - 1));
  const std::size_t packed_column_stride =
      CheckedMultiply(k_blocks, blob_size, "MatMulNBits", "packed column stride");
  CheckedMultiply(rows, k, "MatMulNBits", "activation element count");
  CheckedMultiply(n, packed_column_stride, "MatMulNBits", "packed weight element count");
  CheckedMultiply(n, k_blocks, "MatMulNBits", "scale element count");
  const std::size_t output_size = CheckedMultiply(rows, n, "MatMulNBits", "output element count");
  if (output_size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulNBits: output element count exceeds int64_t.");
  }
  const ExecutionSchedule schedule{
      static_cast<std::int64_t>(std::max<std::size_t>(tuning.parallel_threshold_outputs, 1)),
      static_cast<std::int64_t>(std::max<std::size_t>(tuning.target_block_outputs, 1)),
      tuning.max_participants,
  };
  if (k == 0 && (accuracy_level == 2 || accuracy_level == 3)) {
    ExecuteRanges(static_cast<std::int64_t>(output_size), schedule,
                  [&](std::int64_t begin, std::int64_t end) {
                    for (auto index = begin; index < end; ++index) {
                      const auto column = static_cast<std::size_t>(index) % n;
                      y[index] =
                          Codec::Store(0.0f + (bias == nullptr ? 0.0f : Codec::Load(bias[column])));
                    }
                  });
    return;
  }
  if (accuracy_level == 3) {
    const std::size_t dense_weight_count =
        CheckedMultiply(k, n, "MatMulNBits", "BFLOAT16 weight count");
    const std::size_t dense_activation_count =
        CheckedMultiply(rows, k, "MatMulNBits", "BFLOAT16 activation count");
    const std::size_t dense_weight_bytes = CheckedByteSize(
        dense_weight_count, sizeof(std::uint16_t), "MatMulNBits", "BFLOAT16 weight bytes");
    const std::size_t dense_activation_bytes = CheckedByteSize(
        dense_activation_count, sizeof(std::uint16_t), "MatMulNBits", "BFLOAT16 activation bytes");
    const std::size_t float_bias_bytes =
        bias == nullptr ? 0
                        : CheckedByteSize(n, sizeof(float), "MatMulNBits", "BFLOAT16 bias bytes");
    const std::size_t float_output_bytes =
        CheckedByteSize(output_size, sizeof(float), "MatMulNBits", "FLOAT32 output bytes");
    ExecutionBuffer weight_storage(dense_weight_bytes);
    ExecutionBuffer activation_storage(dense_activation_bytes);
    ExecutionBuffer bias_storage(float_bias_bytes);
    ExecutionBuffer output_storage(float_output_bytes);
    auto *dense_weights = static_cast<std::uint16_t *>(weight_storage.data());
    auto *dense_activations = static_cast<std::uint16_t *>(activation_storage.data());
    auto *float_bias = static_cast<float *>(bias_storage.data());
    auto *float_output = static_cast<float *>(output_storage.data());
    for (std::size_t i = 0; i < dense_activation_count; ++i) {
      dense_activations[i] = detail::FloatToBFloat16Bits(Codec::Load(a[i]));
    }
    const std::size_t zero_stride = k_blocks / values_per_byte + (k_blocks % values_per_byte != 0);
    for (std::size_t column = 0; column < n; ++column) {
      const std::uint8_t *b_column = b + column * packed_column_stride;
      const Storage *column_scales = scales + column * k_blocks;
      for (std::size_t block = 0; block < k_blocks; ++block) {
        const std::size_t block_begin = block * block_size;
        const std::size_t block_end = std::min(block_begin + block_size, k);
        const std::uint8_t *packed = b_column + block * blob_size;
        const float scale = Codec::Load(column_scales[block]);
        float zero = zero_point;
        if (zero_points != nullptr) {
          if (packed_zero_points) {
            const auto byte = static_cast<const std::uint8_t *>(
                zero_points)[column * zero_stride + block / values_per_byte];
            zero = (byte >> ((block % values_per_byte) * bits)) & mask;
          } else {
            zero =
                Codec::Load(static_cast<const Storage *>(zero_points)[column * k_blocks + block]);
          }
        }
        for (std::size_t offset = 0; block_begin + offset < block_end; ++offset) {
          const std::uint8_t byte = packed[offset / values_per_byte];
          const std::size_t shift = (offset % values_per_byte) * bits;
          const std::uint8_t quantized = static_cast<std::uint8_t>((byte >> shift) & mask);
          const float weight = (static_cast<float>(quantized) - zero) * scale;
          dense_weights[(block_begin + offset) * n + column] = detail::FloatToBFloat16Bits(weight);
        }
      }
    }

    GemmEpilogue<float> epilogue;
    if (bias != nullptr) {
      for (std::size_t column = 0; column < n; ++column) {
        float_bias[column] = Codec::Load(bias[column]);
      }
      epilogue.bias = float_bias;
      epilogue.bias_layout = GemmBroadcast::kRow;
      epilogue.beta = 1.0f;
    }
    GemmHalfPlanOptions gemm_options;
    gemm_options.is_bfloat16 = true;
    gemm_options.m = rows;
    gemm_options.n = n;
    gemm_options.k = k;
    gemm_options.maximum_participants = static_cast<std::size_t>(
        ExecutionBlockCount(static_cast<std::int64_t>(output_size), schedule));
    const GemmHalfPlan gemm(gemm_options);
    gemm.Execute(dense_activations, dense_weights, epilogue, float_output);
    for (std::size_t i = 0; i < output_size; ++i) {
      y[i] = Codec::Store(float_output[i]);
    }
    return;
  }
  if (accuracy_level == 2) {
    ExecuteRanges(
        static_cast<std::int64_t>(output_size), schedule,
        [&](std::int64_t begin, std::int64_t end) {
          for (std::int64_t output_index = begin; output_index < end; ++output_index) {
            const std::size_t index = static_cast<std::size_t>(output_index);
            const std::size_t row = index / n;
            const std::size_t column = index - row * n;
            const Storage *a_row = a + row * k;
            const std::uint8_t *b_column = b + column * packed_column_stride;
            const Storage *column_scales = scales + column * k_blocks;
            float sum = 0.0f;
            for (std::size_t block = 0; block < k_blocks; ++block) {
              const std::size_t block_begin = block * block_size;
              const std::size_t block_end = std::min(block_begin + block_size, k);
              const std::uint8_t *packed = b_column + block * blob_size;
              const float scale = Codec::Load(column_scales[block]);
              float zero = zero_point;
              if (zero_points != nullptr) {
                if (packed_zero_points) {
                  const std::size_t zero_stride =
                      k_blocks / values_per_byte + (k_blocks % values_per_byte != 0);
                  const auto byte = static_cast<const std::uint8_t *>(
                      zero_points)[column * zero_stride + block / values_per_byte];
                  zero = (byte >> ((block % values_per_byte) * bits)) & mask;
                } else {
                  zero = Codec::Load(
                      static_cast<const Storage *>(zero_points)[column * k_blocks + block]);
                }
              }
              for (std::size_t offset = 0; block_begin + offset < block_end; ++offset) {
                const std::uint8_t byte = packed[offset / values_per_byte];
                const std::size_t shift = (offset % values_per_byte) * bits;
                const std::uint8_t quantized = static_cast<std::uint8_t>((byte >> shift) & mask);
                float weight = (static_cast<float>(quantized) - zero) * scale;
                weight = detail::Float16BitsToFloat(detail::FloatToFloat16Bits(weight));
                const float activation = Codec::Load(a_row[block_begin + offset]);
                sum = std::fma(activation, weight, sum);
                sum = detail::Float16BitsToFloat(detail::FloatToFloat16Bits(sum));
              }
            }
            y[index] = Codec::Store(sum + (bias == nullptr ? 0.0f : Codec::Load(bias[column])));
          }
        });
    return;
  }
  switch (bits) {
  case 2:
    MatMulNBitsPanels<Codec, 2>(a, b, scales, bias, y, rows, k, n, k_blocks, block_size,
                                zero_points, packed_zero_points, schedule);
    return;
  case 4:
    MatMulNBitsPanels<Codec, 4>(a, b, scales, bias, y, rows, k, n, k_blocks, block_size,
                                zero_points, packed_zero_points, schedule);
    return;
  case 8:
    MatMulNBitsPanels<Codec, 8>(a, b, scales, bias, y, rows, k, n, k_blocks, block_size,
                                zero_points, packed_zero_points, schedule);
    return;
  }
  ExecuteRanges(
      static_cast<std::int64_t>(output_size), schedule, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t output_index = begin; output_index < end; ++output_index) {
          const std::size_t index = static_cast<std::size_t>(output_index);
          const std::size_t row = index / n;
          const std::size_t column = index - row * n;
          const Storage *a_row = a + row * k;
          const std::uint8_t *b_column = b + column * packed_column_stride;
          const Storage *column_scales = scales + column * k_blocks;
          float sum = bias == nullptr ? 0.0f : Codec::Load(bias[column]);
          for (std::size_t block = 0; block < k_blocks; ++block) {
            const std::size_t block_begin = block * block_size;
            const std::size_t block_end = std::min(block_begin + block_size, k);
            const std::uint8_t *packed = b_column + block * blob_size;
            const float scale = Codec::Load(column_scales[block]);
            for (std::size_t offset = 0; block_begin + offset < block_end; ++offset) {
              const std::uint8_t byte = packed[offset / values_per_byte];
              const std::size_t shift = (offset % values_per_byte) * bits;
              const std::uint8_t quantized = static_cast<std::uint8_t>((byte >> shift) & mask);
              sum += Codec::Load(a_row[block_begin + offset]) *
                     (static_cast<float>(quantized) - zero_point) * scale;
            }
          }
          y[index] = Codec::Store(sum);
        }
      });
}

template <typename Codec>
void MatMulNBitsEncodedInt3Typed(const void *a_raw, const std::uint8_t *b, const void *scales_raw,
                                 const std::uint8_t *zero_points, const void *bias_raw, void *y_raw,
                                 std::size_t rows, std::size_t k, std::size_t n,
                                 const MatMulNBitsExecutionTuning &tuning) {
  if (rows == 0 || n == 0) {
    return;
  }
  using Storage = typename Codec::Storage;
  const auto *a = static_cast<const Storage *>(a_raw);
  const auto *scales = static_cast<const std::uint8_t *>(scales_raw);
  const auto *bias = static_cast<const Storage *>(bias_raw);
  auto *y = static_cast<Storage *>(y_raw);
  const std::size_t blocks = k / 32 + (k % 32 != 0);
  const std::size_t activation_count =
      CheckedMultiply(rows, k, "MatMulNBits INT3", "activation element count");
  CheckedByteSize(activation_count, sizeof(Storage), "MatMulNBits INT3", "activation bytes");
  const std::size_t packed_column_stride =
      CheckedMultiply(blocks, 12, "MatMulNBits INT3", "packed column stride");
  CheckedMultiply(n, packed_column_stride, "MatMulNBits INT3", "packed weight bytes");
  const std::size_t scale_count =
      CheckedMultiply(n, blocks, "MatMulNBits INT3", "scale element count");
  CheckedByteSize(scale_count, sizeof(Storage), "MatMulNBits INT3", "scale bytes");
  const std::size_t count = CheckedMultiply(rows, n, "MatMulNBits INT3", "output count");
  if (count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument("MatMulNBits INT3: output count exceeds int64_t.");
  }
  CheckedByteSize(count, sizeof(Storage), "MatMulNBits INT3", "output bytes");
  const ExecutionSchedule schedule{
      static_cast<std::int64_t>(std::max<std::size_t>(tuning.parallel_threshold_outputs, 1)),
      static_cast<std::int64_t>(std::max<std::size_t>(tuning.target_block_outputs, 1)),
      tuning.max_participants};
  ExecuteRanges(
      static_cast<std::int64_t>(count), schedule, [&](std::int64_t begin, std::int64_t end) {
        for (auto index = begin; index < end; ++index) {
          const std::size_t row = static_cast<std::size_t>(index) / n;
          const std::size_t column = static_cast<std::size_t>(index) % n;
          float sum = bias == nullptr ? 0.0f : Codec::Load(bias[column]);
          for (std::size_t block = 0; block < blocks; ++block) {
            const std::size_t parameter = column * blocks + block;
            const auto *packed = b + parameter * 12;
            Storage scale_bits;
            std::memcpy(&scale_bits, scales + parameter * sizeof(Storage), sizeof(Storage));
            const float scale = Codec::Load(scale_bits);
            const int zero = zero_points == nullptr ? 4 : zero_points[parameter];
            const std::size_t depth = std::min<std::size_t>(32, k - block * 32);
            for (std::size_t p = 0; p < depth; ++p) {
              const std::size_t bit = p * 3;
              const auto word =
                  static_cast<unsigned>(packed[bit / 8]) |
                  (bit / 8 + 1 < 12 ? static_cast<unsigned>(packed[bit / 8 + 1]) << 8 : 0U);
              const int q = static_cast<int>((word >> (bit % 8)) & 7U);
              sum +=
                  Codec::Load(a[row * k + block * 32 + p]) * (static_cast<float>(q - zero) * scale);
            }
          }
          y[index] = Codec::Store(sum);
        }
      });
}

enum class Accuracy4Isa { kNone, kAvx2, kAvx512Vnni };

Accuracy4Isa SelectAccuracy4Isa() {
#if defined(ML_CPU_COMPUTE_HAVE_AVX512VNNI) && defined(ML_CPU_COMPUTE_HAVE_AVX512BW)
  if (CpuSupportsAvx512Vnni() && CpuSupportsAvx512BW()) {
    return Accuracy4Isa::kAvx512Vnni;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
  if (DetectSimdLevel() >= SimdLevel::kAVX2) {
    return Accuracy4Isa::kAvx2;
  }
#endif
  return Accuracy4Isa::kNone;
}

Accuracy4Isa SelectedAccuracy4Isa() {
  static const Accuracy4Isa isa = SelectAccuracy4Isa();
  return isa;
}

} // namespace

bool MatMulNBitsAccuracy4Float32Available() {
  return SelectedAccuracy4Isa() != Accuracy4Isa::kNone;
}

bool MatMulNBitsAccuracy4UsesDepthPairs(std::size_t k, std::size_t n) {
  return k != 0 && k % 64 == 0 && n % 16 == 0 && SelectedAccuracy4Isa() == Accuracy4Isa::kAvx2;
}

void PackMatMulNBitsDepthPairs(const std::uint8_t *b, std::uint8_t *weights, std::size_t k,
                               std::size_t n) {
  if (k % 64 != 0 || n % 16 != 0) {
    throw std::invalid_argument("MatMulNBits depth pairs require K divisible by 64 and N by 16.");
  }
  CheckedMultiply(k, n, "MatMulNBits", "depth-pair weight count");
  const std::size_t pairs = k / 64;
  constexpr std::size_t columns = kMatMulNBitsDepthPairColumns;
  for (std::size_t group = 0; group < n / columns; ++group) {
    for (std::size_t pair = 0; pair < pairs; ++pair) {
      std::uint8_t *target = weights + (group * pairs + pair) * columns * 32;
      for (std::size_t column = 0; column < columns; ++column) {
        const std::uint8_t *source = b + ((group * columns + column) * pairs + pair) * 32;
        // The two nibbles of each output byte share a column and an offset within their K block.
        for (std::size_t byte = 0; byte < 16; ++byte) {
          const std::uint8_t lo = source[byte];
          const std::uint8_t hi = source[16 + byte];
          const std::size_t index = byte / 2 * columns * 4 + column * 4 + byte % 2 * 2;
          target[index] = (lo & 15) | ((hi & 15) << 4);
          target[index + 1] = (lo >> 4) | (hi & 0xF0);
        }
      }
    }
  }
}

void MatMulNBitsAccuracy4DepthPairs(const float *a, const std::uint8_t *weights,
                                    const float *scales, const float *bias, float *y,
                                    std::size_t rows, std::size_t k, std::size_t n,
                                    std::int64_t max_participants) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
  if (MatMulNBitsAccuracy4UsesDepthPairs(k, n)) {
    MatMulNBitsAccuracy4DepthPairsAvx2(a, weights, scales, bias, y, rows, k, n, max_participants);
    return;
  }
#endif
  throw std::invalid_argument("MatMulNBits accuracy-level-4 depth pairs are unavailable.");
}

void MatMulNBitsAccuracy4Float32(const float *a, const std::uint8_t *packed_weights,
                                 const std::int32_t *weight_sums, const float *block_scales,
                                 const float *bias, float *y, std::size_t rows, std::size_t k,
                                 std::size_t n, std::int64_t max_participants) {
#if defined(ML_CPU_COMPUTE_HAVE_AVX512VNNI) && defined(ML_CPU_COMPUTE_HAVE_AVX512BW)
  if (SelectedAccuracy4Isa() == Accuracy4Isa::kAvx512Vnni) {
    MatMulNBitsAccuracy4Float32Avx512Vnni(a, packed_weights, weight_sums, block_scales, bias, y,
                                          rows, k, n, max_participants);
    return;
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
  if (SelectedAccuracy4Isa() == Accuracy4Isa::kAvx2) {
    MatMulNBitsAccuracy4Float32Avx2(a, packed_weights, weight_sums, block_scales, bias, y, rows, k,
                                    n, max_participants);
    return;
  }
#endif
  throw std::runtime_error("MatMulNBits accuracy-level-4 routine is unavailable.");
}

const char *MatMulNBitsInt4Implementation() {
  const auto panel = PanelImplementation();
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
  if (panel == detail::NBitsPanelAvx512) {
    return "int4_panel_avx512";
  }
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
  if (panel == detail::NBitsPanelAvx2) {
    return "int4_panel_avx2";
  }
#endif
  (void)panel;
  return "int4_panel_scalar";
}

void MatMulNBits(const void *a, const std::uint8_t *b, const void *scales, const void *bias,
                 void *y, DataType data_type, std::size_t rows, std::size_t k, std::size_t n,
                 std::size_t bits, std::size_t block_size, const MatMulNBitsExecutionTuning &tuning,
                 const void *zero_points, bool packed_zero_points) {
  MatMulNBits(a, b, scales, bias, y, data_type, rows, k, n, bits, block_size, tuning, zero_points,
              packed_zero_points, 0);
}

void MatMulNBits(const void *a, const std::uint8_t *b, const void *scales, const void *bias,
                 void *y, DataType data_type, std::size_t rows, std::size_t k, std::size_t n,
                 std::size_t bits, std::size_t block_size, const MatMulNBitsExecutionTuning &tuning,
                 const void *zero_points, bool packed_zero_points, std::int64_t accuracy_level) {
  switch (data_type) {
  case DataType::FLOAT:
    MatMulNBitsTyped<FloatCodec>(a, b, scales, bias, y, rows, k, n, bits, block_size, tuning,
                                 zero_points, packed_zero_points, accuracy_level);
    return;
  case DataType::FLOAT16:
    MatMulNBitsTyped<Float16Codec>(a, b, scales, bias, y, rows, k, n, bits, block_size, tuning,
                                   zero_points, packed_zero_points, accuracy_level);
    return;
  case DataType::BFLOAT16:
    MatMulNBitsTyped<BFloat16Codec>(a, b, scales, bias, y, rows, k, n, bits, block_size, tuning,
                                    zero_points, packed_zero_points, accuracy_level);
    return;
  default:
    throw std::invalid_argument(
        "ml_cpu_compute::MatMulNBits: data type must be FLOAT, FLOAT16, or BFLOAT16.");
  }
}

void MatMulNBitsEncodedInt3(const void *a, const std::uint8_t *b, const void *scales,
                            const std::uint8_t *zero_points, const void *bias, void *y,
                            DataType data_type, std::size_t rows, std::size_t k, std::size_t n,
                            const MatMulNBitsExecutionTuning &tuning) {
  switch (data_type) {
  case DataType::FLOAT:
    MatMulNBitsEncodedInt3Typed<FloatCodec>(a, b, scales, zero_points, bias, y, rows, k, n, tuning);
    return;
  case DataType::FLOAT16:
    MatMulNBitsEncodedInt3Typed<Float16Codec>(a, b, scales, zero_points, bias, y, rows, k, n,
                                              tuning);
    return;
  case DataType::BFLOAT16:
    MatMulNBitsEncodedInt3Typed<BFloat16Codec>(a, b, scales, zero_points, bias, y, rows, k, n,
                                               tuning);
    return;
  default:
    throw std::invalid_argument("MatMulNBits INT3: unsupported activation type.");
  }
}

void MatMulNBitsFloat32(const float *a, const std::uint8_t *b, const float *scales,
                        const float *bias, float *y, std::size_t rows, std::size_t k, std::size_t n,
                        std::size_t block_size, const MatMulNBitsExecutionTuning &tuning) {
  MatMulNBits(a, b, scales, bias, y, DataType::FLOAT, rows, k, n, 4, block_size, tuning);
}

} // namespace ml_cpu_compute
