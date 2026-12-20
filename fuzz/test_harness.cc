// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "fuzz_kernels.cc"

#include "ml_cpu_compute/simd_level.h"

namespace ml_cpu_compute {
#ifdef ML_CPU_COMPUTE_X86
void ExpFloat32_SSE2(const float *, float *, std::size_t);
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
void ExpFloat32_AVX2(const float *, float *, std::size_t);
#endif
} // namespace ml_cpu_compute

int main() {
  const double inf = std::numeric_limits<double>::infinity();
  const Tolerance tol{0.002, 0.0};
  if (!CastTolerance(DataType::FLOAT16, DataType::FLOAT16).bitwise ||
      !CastTolerance(DataType::BFLOAT16, DataType::BFLOAT16).bitwise ||
      CastTolerance(DataType::FLOAT, DataType::FLOAT16).bitwise ||
      CloseValues(inf, 32752.0, DataType::FLOAT16, tol) ||
      !CloseValues(inf, 65400.0, DataType::FLOAT16, tol) ||
      !CloseValues(inf, 65504.0, DataType::FLOAT16, tol) ||
      !CloseValues(-inf, -65504.0, DataType::FLOAT16, tol) ||
      CloseValues(inf, -65504.0, DataType::FLOAT16, tol) ||
      CloseValues(inf, -inf, DataType::FLOAT16, tol) ||
      CloseValues(inf, 65504.0, DataType::FLOAT16, {}) ||
      !CloseValues(inf, MaxFinite(DataType::BFLOAT16), DataType::BFLOAT16, tol)) {
    std::fprintf(stderr, "comparison tolerance regression\n");
    return 1;
  }

#ifdef ML_CPU_COMPUTE_X86
  const std::array<float, 8> exp_input = {88.4f, 88.5f, 88.6f,    88.7f,
                                          88.4f, 88.5f, 88.7228f, 88.72284f};
  std::array<float, 8> exp_output{};
  const auto check_exp = [&](auto fn) {
    fn(exp_input.data(), exp_output.data(), exp_input.size());
    for (std::size_t i = 0; i < exp_input.size(); ++i) {
      const float expected = std::exp(exp_input[i]);
      if (std::isfinite(exp_output[i]) != std::isfinite(expected) ||
          !CloseValues(exp_output[i], expected, DataType::FLOAT, {1.0e-5, 0})) {
        return false;
      }
    }
    return true;
  };
  if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kSSE2 &&
      !check_exp(ml_cpu_compute::ExpFloat32_SSE2)) {
    std::fprintf(stderr, "SSE2 Exp overflows below the FLOAT maximum\n");
    return 1;
  }
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
  if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2 &&
      !check_exp(ml_cpu_compute::ExpFloat32_AVX2)) {
    std::fprintf(stderr, "AVX2 Exp overflows below the FLOAT maximum\n");
    return 1;
  }
#endif
#endif

  bool saw_no_axes = false, saw_no_steps = false, saw_single = false, saw_axis_zero = false;
  uint64_t state = 0x123456789abcdef0ull;
  for (int iteration = 0; iteration < 5000; ++iteration) {
    std::array<uint8_t, 64> data;
    for (auto &byte : data) {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      byte = static_cast<uint8_t>(state);
    }

    Reader abs_reader(data.data(), data.size());
    if (!Unary(abs_reader, "Abs").tolerance.bitwise) {
      std::fprintf(stderr, "Abs is not bitwise\n");
      return 1;
    }

    Reader reduce_reader(data.data(), data.size());
    const Case reduce = ReduceSum(reduce_reader);
    if (reduce.inputs.size() == 1) {
      saw_no_axes = true;
      if (reduce.invalid) {
        std::fprintf(stderr, "ReduceSum without axes marked invalid\n");
        return 1;
      }
    }

    Reader slice_reader(data.data(), data.size());
    const Case slice = Slice(slice_reader);
    bool invalid_step = false;
    if (slice.inputs.size() == 5) {
      const Tensor &steps = slice.inputs[4].second;
      for (int64_t i = 0; i < steps.element_count(); ++i) {
        int64_t step;
        std::memcpy(&step, steps.bytes() + i * sizeof(step), sizeof(step));
        invalid_step |= step == 0;
      }
    } else {
      saw_no_steps = true;
    }
    if (slice.invalid != invalid_step) {
      std::fprintf(stderr, "Slice invalidity does not match supplied steps\n");
      return 1;
    }

    Reader concat_reader(data.data(), data.size());
    const Case concat = Concat(concat_reader);
    const auto &shape = concat.inputs.front().second.shape;
    const int64_t rank = static_cast<int64_t>(shape.size());
    int64_t axis = concat.node.attribute(0).i();
    bool invalid = axis < -rank || axis >= rank;
    if (axis < 0) {
      axis += rank;
    }
    if (!invalid) {
      saw_single |= concat.inputs.size() == 1;
      saw_axis_zero |= axis == 0;
      for (const auto &input : concat.inputs) {
        for (int64_t dim = 0; dim < rank; ++dim) {
          invalid |= dim != axis && input.second.shape[dim] != shape[dim];
        }
      }
    }
    if (concat.invalid != invalid) {
      std::fprintf(stderr, "Concat invalidity does not match operand shapes\n");
      return 1;
    }
  }
  if (!saw_no_axes || !saw_no_steps || !saw_single || !saw_axis_zero) {
    std::fprintf(stderr, "regression cases were not generated\n");
    return 1;
  }
  return 0;
}
