// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/com_microsoft/matmul_nbits.h"
#include "ml_cpu_compute/execution.h"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ml_cpu_compute {
namespace {

constexpr std::size_t kRowGroup = 2;
constexpr std::size_t kPrefillRowTile = 4;
constexpr std::size_t kColumnTile = 16;

float HorizontalMax(__m256 value) {
  __m128 reduced = _mm_max_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
  reduced = _mm_max_ps(reduced, _mm_movehl_ps(reduced, reduced));
  reduced = _mm_max_ss(reduced, _mm_shuffle_ps(reduced, reduced, 0x55));
  return _mm_cvtss_f32(reduced);
}

void QuantizeActivationRow(const float *input, std::uint8_t *quantized, float *scales,
                           std::size_t k, std::int32_t *activation_correction) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 offset = _mm256_set1_ps(128.0f);
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (std::size_t block = 0; block < k / 32; ++block) {
    const float *source = input + block * 32;
    __m256 values[4];
    __m256 maximum = zero;
    for (std::size_t chunk = 0; chunk < 4; ++chunk) {
      values[chunk] = _mm256_loadu_ps(source + chunk * 8);
      maximum =
          _mm256_max_ps(maximum, _mm256_max_ps(values[chunk], _mm256_sub_ps(zero, values[chunk])));
    }
    const float max_abs = HorizontalMax(maximum);
    scales[block] = max_abs / 127.0f;
    const __m256 multiplier = _mm256_set1_ps(max_abs == 0.0f ? 0.0f : 127.0f / max_abs);
    __m256i integers[4];
    for (std::size_t chunk = 0; chunk < 4; ++chunk) {
      const __m256 rounded = _mm256_round_ps(_mm256_mul_ps(values[chunk], multiplier),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      integers[chunk] = _mm256_cvtps_epi32(_mm256_add_ps(rounded, offset));
    }
    const __m256i words0 = _mm256_packus_epi32(integers[0], integers[1]);
    const __m256i words1 = _mm256_packus_epi32(integers[2], integers[3]);
    __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(words0, words1), order);
    if (activation_correction != nullptr) {
      const __m256i sums = _mm256_sad_epu8(bytes, _mm256_setzero_si256());
      const __m128i sum =
          _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
      const int total = _mm_cvtsi128_si32(_mm_add_epi64(sum, _mm_srli_si128(sum, 8)));
      activation_correction[block] = (total - 128 * 32) * 8;
      bytes = _mm256_xor_si256(bytes, _mm256_set1_epi8(-128));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(quantized + block * 32), bytes);
  }
}

template <bool Unsigned> __m256i UnpackWeights(const std::uint8_t *packed) {
  const __m256i packed_words =
      _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(packed)));
  const __m256i nibbles = _mm256_and_si256(
      _mm256_or_si256(packed_words, _mm256_slli_epi16(packed_words, 4)), _mm256_set1_epi16(0x0f0f));
  if constexpr (Unsigned) {
    return nibbles;
  } else {
    return _mm256_sub_epi8(nibbles, _mm256_set1_epi8(8));
  }
}

struct QuantizedRows {
  std::uint8_t *values;
  float *scales;
  std::int32_t *correction = nullptr;
};

void QuantizeRows(const float *a, QuantizedRows scratch, std::size_t k, std::size_t rows) {
  const std::size_t blocks = k / 32;
  for (std::size_t row = 0; row < rows; ++row) {
    QuantizeActivationRow(a + row * k, scratch.values + row * k, scratch.scales + row * blocks, k,
                          scratch.correction == nullptr ? nullptr
                                                        : scratch.correction + row * blocks);
  }
}

template <std::size_t Rows, bool SignedActivations = false>
void ComputeRowTile(QuantizedRows activations, const std::uint8_t *packed_weights,
                    const std::int32_t *weight_sums, const float *block_scales, const float *bias,
                    float *y, std::size_t k, std::size_t n, std::size_t begin_group,
                    std::size_t end_group) {
  const std::size_t blocks = k / 32;
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i correction_factor = _mm256_set1_epi32(128);
  for (std::size_t group = begin_group; group < end_group; ++group) {
    __m256 sums[Rows][2];
    for (std::size_t row = 0; row < Rows; ++row) {
      sums[row][0] = bias == nullptr ? _mm256_setzero_ps() : _mm256_loadu_ps(bias + group * 16);
      sums[row][1] = bias == nullptr ? _mm256_setzero_ps() : _mm256_loadu_ps(bias + group * 16 + 8);
    }
    for (std::size_t block = 0; block < blocks; ++block) {
      __m256i dots[Rows][2];
      for (std::size_t row = 0; row < Rows; ++row) {
        dots[row][0] = _mm256_setzero_si256();
        dots[row][1] = _mm256_setzero_si256();
      }
      const std::uint8_t *weights = packed_weights + (group * blocks + block) * 8 * 32;
      for (std::size_t quad = 0; quad < 8; ++quad) {
        const __m256i weights0 = UnpackWeights<SignedActivations>(weights + quad * 32);
        const __m256i weights1 = UnpackWeights<SignedActivations>(weights + quad * 32 + 16);
        for (std::size_t row = 0; row < Rows; ++row) {
          std::uint32_t activation_quad;
          std::memcpy(&activation_quad, activations.values + row * k + block * 32 + quad * 4,
                      sizeof(activation_quad));
          const __m256i broadcast = _mm256_set1_epi32(static_cast<int>(activation_quad));
          if constexpr (SignedActivations) {
            // Each lane sums at most 16 products, bounded by 16 * 128 * 15 < 32768.
            dots[row][0] =
                _mm256_add_epi16(dots[row][0], _mm256_maddubs_epi16(weights0, broadcast));
            dots[row][1] =
                _mm256_add_epi16(dots[row][1], _mm256_maddubs_epi16(weights1, broadcast));
          } else {
            dots[row][0] = _mm256_add_epi32(
                dots[row][0], _mm256_madd_epi16(_mm256_maddubs_epi16(broadcast, weights0), ones));
            dots[row][1] = _mm256_add_epi32(
                dots[row][1], _mm256_madd_epi16(_mm256_maddubs_epi16(broadcast, weights1), ones));
          }
        }
      }
      __m256i correction0, correction1;
      if constexpr (!SignedActivations) {
        const std::int32_t *weight_sum = weight_sums + (group * blocks + block) * 16;
        correction0 = _mm256_mullo_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(weight_sum)), correction_factor);
        correction1 = _mm256_mullo_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(weight_sum + 8)),
            correction_factor);
      }
      const float *weight_scale = block_scales + (group * blocks + block) * 16;
      const __m256 weight_scale0 = _mm256_loadu_ps(weight_scale);
      const __m256 weight_scale1 = _mm256_loadu_ps(weight_scale + 8);
      for (std::size_t row = 0; row < Rows; ++row) {
        if constexpr (SignedActivations) {
          // A single activation-side correction replaces all per-column weight sums.
          correction0 = correction1 =
              _mm256_set1_epi32(activations.correction[row * blocks + block]);
          dots[row][0] = _mm256_madd_epi16(dots[row][0], ones);
          dots[row][1] = _mm256_madd_epi16(dots[row][1], ones);
        }
        const __m256 activation_scale = _mm256_set1_ps(activations.scales[row * blocks + block]);
        const __m256 scale0 = _mm256_mul_ps(activation_scale, weight_scale0);
        const __m256 scale1 = _mm256_mul_ps(activation_scale, weight_scale1);
        sums[row][0] = _mm256_add_ps(
            sums[row][0],
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(dots[row][0], correction0)), scale0));
        sums[row][1] = _mm256_add_ps(
            sums[row][1],
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(dots[row][1], correction1)), scale1));
      }
    }
    for (std::size_t row = 0; row < Rows; ++row) {
      _mm256_storeu_ps(y + row * n + group * 16, sums[row][0]);
      _mm256_storeu_ps(y + row * n + group * 16 + 8, sums[row][1]);
    }
  }
}

template <std::size_t Rows, bool High>
void ComputeDepthPairBlock(QuantizedRows a, const std::uint8_t *weights, const float *scales,
                           __m256 (&sums)[Rows], std::size_t k, std::size_t block) {
  const __m256i mask = _mm256_set1_epi8(15);
  __m256i dots[Rows]{};
  for (std::size_t quad = 0; quad < 8; ++quad) {
    __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(weights + quad * 32));
    if constexpr (High) {
      w = _mm256_srli_epi16(w, 4);
    }
    w = _mm256_and_si256(w, mask);
    for (std::size_t row = 0; row < Rows; ++row) {
      std::int32_t quad_values;
      std::memcpy(&quad_values, a.values + row * k + block * 32 + quad * 4, sizeof(quad_values));
      dots[row] =
          _mm256_add_epi16(dots[row], _mm256_maddubs_epi16(w, _mm256_set1_epi32(quad_values)));
    }
  }
  const __m256 ws = _mm256_loadu_ps(scales);
  for (std::size_t row = 0; row < Rows; ++row) {
    const std::size_t index = row * (k / 32) + block;
    const __m256i raw = _mm256_madd_epi16(dots[row], _mm256_set1_epi16(1));
    const __m256i dot = _mm256_sub_epi32(raw, _mm256_set1_epi32(a.correction[index]));
    const __m256 scale = _mm256_mul_ps(_mm256_set1_ps(a.scales[index]), ws);
    sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), scale));
  }
}

void ComputeDecodeDepthPairs(QuantizedRows a, const std::uint8_t *weights, const float *scales,
                             const float *bias, float *y, std::size_t k, std::size_t begin_group,
                             std::size_t end_group) {
  constexpr std::size_t columns = kMatMulNBitsDepthPairColumns;
  const std::size_t pairs = k / 64;
  const __m256i mask = _mm256_set1_epi8(15);
  for (std::size_t group = begin_group; group < end_group; ++group) {
    __m256 sums[2] = {bias == nullptr ? _mm256_setzero_ps()
                                      : _mm256_loadu_ps(bias + group * kColumnTile),
                      bias == nullptr ? _mm256_setzero_ps()
                                      : _mm256_loadu_ps(bias + group * kColumnTile + columns)};
    for (std::size_t pair = 0; pair < pairs; ++pair) {
      __m256i lo[2]{}, hi[2]{};
      const std::size_t offset = (group * 2 * pairs + pair) * columns;
      const std::uint8_t *values = a.values + pair * 64;
      for (std::size_t quad = 0; quad < 8; ++quad) {
        std::int32_t quad0, quad1;
        std::memcpy(&quad0, values + quad * 4, sizeof(quad0));
        std::memcpy(&quad1, values + 32 + quad * 4, sizeof(quad1));
        const __m256i a0 = _mm256_set1_epi32(quad0);
        const __m256i a1 = _mm256_set1_epi32(quad1);
        for (std::size_t tile = 0; tile < 2; ++tile) {
          const std::uint8_t *w = weights + (offset + tile * pairs * columns) * 32 + quad * 32;
          const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w));
          // Each 16-bit lane accumulates at most 16 products, bounded by 16 * 128 * 15.
          lo[tile] =
              _mm256_add_epi16(lo[tile], _mm256_maddubs_epi16(_mm256_and_si256(packed, mask), a0));
          hi[tile] = _mm256_add_epi16(
              hi[tile],
              _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(packed, 4), mask), a1));
        }
      }
      const auto accumulate = [&](const __m256i(&partials)[2], std::size_t index, const float *ws) {
        const __m256 as = _mm256_set1_ps(a.scales[index]);
        const __m256i correction = _mm256_set1_epi32(a.correction[index]);
        for (std::size_t tile = 0; tile < 2; ++tile) {
          const __m256i raw = _mm256_madd_epi16(partials[tile], _mm256_set1_epi16(1));
          const __m256i dot = _mm256_sub_epi32(raw, correction);
          const __m256 scale = _mm256_mul_ps(as, _mm256_loadu_ps(ws + tile * pairs * columns * 2));
          sums[tile] = _mm256_add_ps(sums[tile], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), scale));
        }
      };
      accumulate(lo, pair * 2, scales + offset * 2);
      accumulate(hi, pair * 2 + 1, scales + offset * 2 + columns);
    }
    _mm256_storeu_ps(y + group * kColumnTile, sums[0]);
    _mm256_storeu_ps(y + group * kColumnTile + columns, sums[1]);
  }
}

template <std::size_t Rows>
void ComputeDepthPairTile(QuantizedRows a, const std::uint8_t *weights, const float *scales,
                          const float *bias, float *y, std::size_t k, std::size_t n,
                          std::size_t begin_group, std::size_t end_group) {
  constexpr std::size_t columns = kMatMulNBitsDepthPairColumns;
  const std::size_t pairs = k / 64;
  for (std::size_t group = begin_group * (kColumnTile / columns);
       group < end_group * (kColumnTile / columns); ++group) {
    const std::size_t column = group * columns;
    const __m256 initial = bias == nullptr ? _mm256_setzero_ps() : _mm256_loadu_ps(bias + column);
    __m256 sums[Rows];
    std::fill_n(sums, Rows, initial);
    for (std::size_t pair = 0; pair < pairs; ++pair) {
      const std::size_t offset = (group * pairs + pair) * columns;
      const std::uint8_t *w = weights + offset * 32;
      const float *ws = scales + offset * 2;
      ComputeDepthPairBlock<Rows, false>(a, w, ws, sums, k, pair * 2);
      ComputeDepthPairBlock<Rows, true>(a, w, ws + columns, sums, k, pair * 2 + 1);
    }
    for (std::size_t row = 0; row < Rows; ++row) {
      _mm256_storeu_ps(y + row * n + column, sums[row]);
    }
  }
}

template <bool DepthPairs>
void ComputeAccuracy4(const float *a, const std::uint8_t *packed_weights,
                      const std::int32_t *weight_sums, const float *block_scales, const float *bias,
                      float *y, std::size_t rows, std::size_t k, std::size_t n,
                      std::int64_t max_participants) {
  if (rows == 0 || n == 0) {
    return;
  }
  if (k == 0) {
    for (std::size_t row = 0; row < rows; ++row) {
      if (bias != nullptr) {
        std::copy_n(bias, n, y + row * n);
      } else {
        std::fill_n(y + row * n, n, 0.0f);
      }
    }
    return;
  }

  const std::size_t column_groups = n / kColumnTile;
  const std::size_t blocks = k / 32;
  const std::size_t row_groups = 1 + (rows - 1) / kRowGroup;
  const ExecutionSchedule row_schedule{1, 1, max_participants};
  const bool split_columns = rows <= kRowGroup;
  const std::size_t rows_per_range = std::min(rows, kPrefillRowTile);
  const std::size_t scratch_ranges =
      split_columns ? 1 : static_cast<std::size_t>(ExecutionBlockCount(row_groups, row_schedule));
  const std::size_t scratch_rows =
      CheckedMultiply(rows_per_range, scratch_ranges, "MatMulNBits", "scratch rows");
  const std::size_t activation_bytes =
      CheckedMultiply(scratch_rows, k, "MatMulNBits", "activation bytes");
  const std::size_t scale_bytes = CheckedProduct({scratch_rows, blocks, sizeof(float)},
                                                 "MatMulNBits", "activation scale bytes");
  const std::size_t quantized_bytes =
      CheckedAdd(activation_bytes, scale_bytes, "MatMulNBits", "quantized row bytes");
  const bool needs_correction = DepthPairs || rows == 1;
  const std::size_t correction_bytes =
      needs_correction ? activation_bytes / 32 * sizeof(std::int32_t) : 0;
  ExecutionBuffer scratch(
      CheckedAdd(quantized_bytes, correction_bytes, "MatMulNBits", "scratch bytes"));
  auto *quantized = static_cast<std::uint8_t *>(scratch.data());
  auto *activation_scales = reinterpret_cast<float *>(quantized + activation_bytes);
  auto *corrections =
      needs_correction ? reinterpret_cast<std::int32_t *>(quantized + quantized_bytes) : nullptr;

  const auto compute_tile =
      [&]<std::size_t Tile, bool Decode = false>(QuantizedRows activations, float *output,
                                                 std::size_t begin, std::size_t end) {
        if constexpr (DepthPairs && Tile == 1) {
          ComputeDecodeDepthPairs(activations, packed_weights, block_scales, bias, output, k, begin,
                                  end);
        } else if constexpr (DepthPairs) {
          ComputeDepthPairTile<Tile>(activations, packed_weights, block_scales, bias, output, k, n,
                                     begin, end);
        } else {
          ComputeRowTile<Tile, Decode>(activations, packed_weights, weight_sums, block_scales, bias,
                                       output, k, n, begin, end);
        }
      };

  if (split_columns) {
    // Decode has too few rows to give each worker a tile. Quantize once and share the activations.
    const QuantizedRows activations{quantized, activation_scales, corrections};
    QuantizeRows(a, activations, k, rows);
    constexpr std::size_t kMinPackedBytesPerBlock = 64 * 1024;
    constexpr std::size_t kMinWeightsPerBlock = kMinPackedBytesPerBlock * 2 / kColumnTile;
    const auto min_groups = static_cast<std::int64_t>(1 + (kMinWeightsPerBlock - 1) / k);
    const ExecutionSchedule column_schedule{1, min_groups, max_participants};
    ExecuteRanges(column_groups, column_schedule, [&](std::int64_t begin, std::int64_t end) {
      if (rows == 1) {
        compute_tile.template operator()<1, true>(activations, y, begin, end);
      } else {
        compute_tile.template operator()<2>(activations, y, begin, end);
      }
    });
    return;
  }

  ExecuteRangesWithIndex(
      row_groups, row_schedule, [&](std::int64_t begin, std::int64_t end, std::int64_t index) {
        const std::size_t scratch_row = static_cast<std::size_t>(index) * rows_per_range;
        const QuantizedRows activations{quantized + scratch_row * k,
                                        activation_scales + scratch_row * blocks,
                                        DepthPairs ? corrections + scratch_row * blocks : nullptr};
        const std::size_t end_group = static_cast<std::size_t>(end);
        const std::size_t row_end = end_group == row_groups ? rows : end_group * kRowGroup;
        std::size_t row = static_cast<std::size_t>(begin) * kRowGroup;
        const auto compute = [&]<std::size_t Tile>() {
          QuantizeRows(a + row * k, activations, k, Tile);
          compute_tile.template operator()<Tile>(activations, y + row * n, 0, column_groups);
          row += Tile;
        };
        // Reuse each unpacked weight quad across four rows without coarsening the schedule.
        while (row_end - row >= kPrefillRowTile) {
          compute.template operator()<kPrefillRowTile>();
        }
        if (row_end - row >= kRowGroup) {
          compute.template operator()<kRowGroup>();
        }
        if (row < row_end) {
          compute.template operator()<1>();
        }
      });
}

} // namespace

void MatMulNBitsAccuracy4Float32Avx2(const float *a, const std::uint8_t *packed_weights,
                                     const std::int32_t *weight_sums, const float *block_scales,
                                     const float *bias, float *y, std::size_t rows, std::size_t k,
                                     std::size_t n, std::int64_t max_participants) {
  ComputeAccuracy4<false>(a, packed_weights, weight_sums, block_scales, bias, y, rows, k, n,
                          max_participants);
}

void MatMulNBitsAccuracy4DepthPairsAvx2(const float *a, const std::uint8_t *weights,
                                        const float *scales, const float *bias, float *y,
                                        std::size_t rows, std::size_t k, std::size_t n,
                                        std::int64_t max_participants) {
  ComputeAccuracy4<true>(a, weights, nullptr, scales, bias, y, rows, k, n, max_participants);
}

} // namespace ml_cpu_compute
