// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/math/reduce_mean_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/kernels/tensor_buffer_validation.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_lib/common/safe_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace onnx_light_cpu {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
using rt_ns::DataType;
using rt_ns::Shape;
using rt_ns::Tensor;

namespace {

[[noreturn]] void Invalid(const char *message) {
  throw std::invalid_argument(std::string("onnx_light_cpu::ReduceMean: ") + message);
}

void ValidateHostBuffer(const Tensor &tensor, const char *message) {
  const int64_t count =
      tensor_validation::CheckedProduct(tensor.shape, 0, tensor.shape.size(), "ReduceMean");
  int64_t bytes = 0;
  if (tensor.is_device_resident() ||
      ONNX_LIGHT_NAMESPACE::checked_mul_overflow(count, static_cast<int64_t>(tensor.element_size()),
                                                 &bytes) ||
      tensor.size_bytes() != ONNX_LIGHT_NAMESPACE::safe_cast_to_size(bytes, Invalid) ||
      (bytes != 0 && tensor.bytes() == nullptr)) {
    Invalid(message);
  }
}

template <typename T, std::size_t Lanes> T SumRow(const T *values, int64_t count) {
  std::array<T, Lanes> partial{};
  int64_t i = 0;
  for (; i + static_cast<int64_t>(Lanes) <= count; i += static_cast<int64_t>(Lanes)) {
    for (std::size_t lane = 0; lane < Lanes; ++lane) {
      partial[lane] += values[i + static_cast<int64_t>(lane)];
    }
  }
  for (std::size_t lane = 0; i < count; ++i, ++lane) {
    partial[lane] += values[i];
  }
  for (std::size_t width = Lanes / 2; width > 0; width /= 2) {
    for (std::size_t lane = 0; lane < width; ++lane) {
      partial[lane] += partial[lane + width];
    }
  }
  return partial[0];
}

// Reduced axes of the input, each with its size and element stride.
struct Reduction {
  std::size_t rank = 0;
  std::array<int64_t, Shape::kMaxRank> dims{};
  std::array<int64_t, Shape::kMaxRank> strides{};
  int64_t count = 1;
  // True when the reduced elements of one output are a contiguous run.
  bool contiguous = true;
};

// Kept axes of the input in output order, with their element strides.
struct Kept {
  std::size_t rank = 0;
  std::array<int64_t, Shape::kMaxRank> dims{};
  std::array<int64_t, Shape::kMaxRank> strides{};
};

int64_t KeptOffset(const Kept &kept, int64_t index) {
  int64_t offset = 0;
  for (std::size_t axis = kept.rank; axis-- > 0;) {
    offset += (index % kept.dims[axis]) * kept.strides[axis];
    index /= kept.dims[axis];
  }
  return offset;
}

int64_t ReducedOffset(const Reduction &reduction, int64_t index) {
  int64_t offset = 0;
  for (std::size_t axis = reduction.rank; axis-- > 0;) {
    offset += (index % reduction.dims[axis]) * reduction.strides[axis];
    index /= reduction.dims[axis];
  }
  return offset;
}

// Mirrors the built-in kernel: an overflowed sum of finite inputs is
// recomputed with power-of-two scaling and compensated long double summation.
// A row containing an infinity or a NaN gets the built-in result, its
// input-order sum in ``Acc``, independent of how the lanes split the row.
template <typename Acc, typename Load>
double RepairMean(const Reduction &reduction, int64_t base, Load load, double mean) {
  long double magnitude = 0;
  for (int64_t j = 0; j < reduction.count; ++j) {
    const long double value = load(base + ReducedOffset(reduction, j));
    if (!std::isfinite(value)) {
      Acc sum = 0;
      for (int64_t k = 0; k < reduction.count; ++k)
        sum += static_cast<Acc>(load(base + ReducedOffset(reduction, k)));
      return static_cast<double>(sum / static_cast<Acc>(reduction.count));
    }
    magnitude = std::max(magnitude, std::abs(value));
  }
  if (magnitude == 0) {
    return mean;
  }
  int value_exponent = 0;
  int count_exponent = 0;
  static_cast<void>(std::frexp(magnitude, &value_exponent));
  static_cast<void>(std::frexp(static_cast<long double>(reduction.count), &count_exponent));
  const int shift = std::max(0, value_exponent + count_exponent -
                                    std::numeric_limits<long double>::max_exponent + 1);
  long double sum = 0;
  long double correction = 0;
  for (int64_t j = 0; j < reduction.count; ++j) {
    const long double value = std::scalbn(load(base + ReducedOffset(reduction, j)), -shift);
    const long double next = sum + value;
    correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value : (value - next) + sum;
    sum = next;
  }
  const long double repaired =
      std::scalbn((sum + correction) / static_cast<long double>(reduction.count), shift);
  return static_cast<double>(std::clamp(repaired, -magnitude, magnitude));
}

template <typename T>
void MeanTyped(const T *x, T *y, int64_t outputs, const Kept &kept, const Reduction &reduction) {
  const T divisor = static_cast<T>(reduction.count);
  const auto load = [x](int64_t offset) { return static_cast<long double>(x[offset]); };
  ml_cpu_compute::ExecuteRanges(
      outputs, static_cast<double>(reduction.count), [&](int64_t begin, int64_t end) {
        for (int64_t out = begin; out < end; ++out) {
          const int64_t base = KeptOffset(kept, out);
          T sum = 0;
          if (reduction.contiguous) {
            sum = SumRow<T, 16 / (sizeof(T) / 4)>(x + base, reduction.count);
          } else {
            for (int64_t j = 0; j < reduction.count; ++j) {
              sum += x[base + ReducedOffset(reduction, j)];
            }
          }
          T mean = sum / divisor;
          if (!std::isfinite(mean)) {
            mean = static_cast<T>(RepairMean<T>(reduction, base, load, static_cast<double>(mean)));
          }
          y[out] = mean;
        }
      });
}

void MeanHalf(const std::uint16_t *x, std::uint16_t *y, int64_t outputs, const Kept &kept,
              const Reduction &reduction, bool is_bfloat16) {
  constexpr std::size_t kChunk = 512;
  const float divisor = static_cast<float>(reduction.count);
  const auto decode = [is_bfloat16](std::uint16_t bits) {
    return is_bfloat16 ? ml_cpu_compute::detail::Bfloat16BitsToFloat(bits)
                       : ml_cpu_compute::detail::Float16BitsToFloat(bits);
  };
  const auto load = [&](int64_t offset) { return static_cast<long double>(decode(x[offset])); };
  ml_cpu_compute::ExecuteRanges(
      outputs, static_cast<double>(reduction.count), [&](int64_t begin, int64_t end) {
        std::array<float, kChunk> widened;
        for (int64_t out = begin; out < end; ++out) {
          const int64_t base = KeptOffset(kept, out);
          float sum = 0.0f;
          if (reduction.contiguous) {
            for (int64_t first = 0; first < reduction.count;
                 first += static_cast<int64_t>(kChunk)) {
              const auto chunk = static_cast<std::size_t>(
                  std::min<int64_t>(reduction.count - first, static_cast<int64_t>(kChunk)));
              if (is_bfloat16) {
                ml_cpu_compute::detail::ConvertBFloat16ToFloat32(x + base + first, widened.data(),
                                                                 chunk);
              } else {
                ml_cpu_compute::detail::ConvertFloat16ToFloat32(x + base + first, widened.data(),
                                                                chunk);
              }
              sum += SumRow<float, 16>(widened.data(), static_cast<int64_t>(chunk));
            }
          } else {
            for (int64_t j = 0; j < reduction.count; ++j) {
              sum += decode(x[base + ReducedOffset(reduction, j)]);
            }
          }
          float mean = sum / divisor;
          if (!std::isfinite(mean)) {
            mean = static_cast<float>(RepairMean<float>(reduction, base, load, mean));
          }
          y[out] = is_bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(mean)
                               : ml_cpu_compute::detail::FloatToFloat16Bits(mean);
        }
      });
}

} // namespace

ReduceMeanKernel::ReduceMeanKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                                   const rt_ns::KernelContext &ctx)
    : KernelBase(ctx) {
  set_node(node);
}

void ReduceMeanKernel::LoadAttributes(const ONNX_LIGHT_NAMESPACE::NodeProto &node) {
  if (attributes_node_ == &node) {
    return;
  }
  axes_ = rt_ns::GetAttributeIntsOrDefault(node, "axes", {});
  keepdims_ = rt_ns::GetAttributeIntOrDefault(node, "keepdims", 1) != 0;
  noop_with_empty_axes_ = rt_ns::GetAttributeIntOrDefault(node, "noop_with_empty_axes", 0) != 0;
  attributes_node_ = &node;
}

void ReduceMeanKernel::Run(rt_ns::RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope;
  const auto &node = *node_;
  rt_ns::RequireMinInputCount(node, 1);
  if (node.input_size() > 2) {
    Invalid("expected one or two inputs.");
  }
  rt_ns::RequireOutputCount(node, 1);
  const Tensor &data = rt_ns::GetInput(node, 0, rt);
  if (data.data_type != DataType::FLOAT && data.data_type != DataType::DOUBLE &&
      data.data_type != DataType::FLOAT16 && data.data_type != DataType::BFLOAT16) {
    Invalid("only FLOAT, DOUBLE, FLOAT16 and BFLOAT16 are supported.");
  }
  ValidateHostBuffer(data, "expected a host data buffer matching the input shape.");
  const std::size_t rank = data.shape.size();
  LoadAttributes(node);

  std::span<const int64_t> axes = axes_;
  if (const Tensor *axes_input = rt_ns::GetOptionalInput(node, 1, rt); axes_input != nullptr) {
    if (axes_input->data_type != DataType::INT64 || axes_input->shape.size() > 1) {
      Invalid("axes must be a scalar or 1-D INT64 tensor.");
    }
    ValidateHostBuffer(*axes_input, "expected a host axes buffer matching the axes shape.");
    const int64_t axes_count = axes_input->element_count();
    axes = axes_count == 0 ? std::span<const int64_t>()
                           : std::span<const int64_t>(axes_input->AsInt64(),
                                                      static_cast<std::size_t>(axes_count));
  }
  const bool keepdims = keepdims_;
  const bool noop_with_empty_axes = noop_with_empty_axes_;
  rt.RecordKernelUsage(kName);
  const std::size_t width = data.element_size();
  if (axes.empty() && noop_with_empty_axes) {
    Tensor output = rt.MakeOutputTensor(0, data.data_type, data.shape, data.size_bytes());
    if (data.size_bytes() != 0) {
      std::memcpy(output.mutable_bytes(), data.bytes(), data.size_bytes());
    }
    rt_ns::SetOutput(node, 0, std::move(output), rt);
    return;
  }
  std::array<bool, Shape::kMaxRank> reduced{};
  std::fill_n(reduced.begin(), rank, axes.empty());
  for (int64_t axis : axes) {
    const int64_t resolved = axis < 0 ? axis + static_cast<int64_t>(rank) : axis;
    if (resolved < 0 || resolved >= static_cast<int64_t>(rank)) {
      Invalid("axis is out of range.");
    }
    reduced[static_cast<std::size_t>(resolved)] = true;
  }

  Shape output_shape;
  Kept kept;
  Reduction reduction;
  // An empty input may have other dimensions whose product overflows: it reads
  // no element, so no stride or element count is computed. Its outputs, if any,
  // reduce an empty set (a zero dimension is reduced).
  const bool empty_input = data.element_count() == 0;
  std::array<int64_t, Shape::kMaxRank> strides{};
  if (empty_input) {
    reduction.count = 0;
  } else {
    int64_t stride = 1;
    for (std::size_t axis = rank; axis-- > 0;) {
      strides[axis] = stride;
      stride *= data.shape[axis];
    }
    int64_t expected_stride = 1;
    for (std::size_t axis = rank; axis-- > 0;) {
      if (reduced[axis] && data.shape[axis] != 1) {
        reduction.contiguous = reduction.contiguous && strides[axis] == expected_stride;
        expected_stride *= data.shape[axis];
      }
    }
  }
  for (std::size_t axis = 0; axis < rank; ++axis) {
    if (reduced[axis]) {
      if (keepdims) {
        output_shape.push_back(1);
      }
      reduction.dims[reduction.rank] = data.shape[axis];
      reduction.strides[reduction.rank] = strides[axis];
      ++reduction.rank;
      if (!empty_input)
        reduction.count *= data.shape[axis];
    } else {
      output_shape.push_back(data.shape[axis]);
      kept.dims[kept.rank] = data.shape[axis];
      kept.strides[kept.rank] = strides[axis];
      ++kept.rank;
    }
  }
  const int64_t outputs =
      tensor_validation::CheckedProduct(output_shape, 0, output_shape.size(), "ReduceMean output");
  int64_t output_bytes = 0;
  if (ONNX_LIGHT_NAMESPACE::checked_mul_overflow(outputs, static_cast<int64_t>(width),
                                                 &output_bytes)) {
    Invalid("output byte size overflows.");
  }
  Tensor output =
      rt.MakeOutputTensor(0, data.data_type, output_shape,
                          ONNX_LIGHT_NAMESPACE::safe_cast_to_size(output_bytes, Invalid));
  if (outputs != 0 && reduction.count == 0) {
    // The mean of an empty set is undefined.
    for (int64_t out = 0; out < outputs; ++out) {
      switch (data.data_type) {
      case DataType::FLOAT:
        output.As<float>()[out] = std::numeric_limits<float>::quiet_NaN();
        break;
      case DataType::DOUBLE:
        output.As<double>()[out] = std::numeric_limits<double>::quiet_NaN();
        break;
      default: {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        reinterpret_cast<std::uint16_t *>(output.mutable_bytes())[out] =
            data.data_type == DataType::BFLOAT16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(nan)
                                                 : ml_cpu_compute::detail::FloatToFloat16Bits(nan);
      }
      }
    }
  } else if (outputs != 0) {
    switch (data.data_type) {
    case DataType::FLOAT:
      MeanTyped(data.As<float>(), output.As<float>(), outputs, kept, reduction);
      break;
    case DataType::DOUBLE:
      MeanTyped(data.As<double>(), output.As<double>(), outputs, kept, reduction);
      break;
    default:
      MeanHalf(reinterpret_cast<const std::uint16_t *>(data.bytes()),
               reinterpret_cast<std::uint16_t *>(output.mutable_bytes()), outputs, kept, reduction,
               data.data_type == DataType::BFLOAT16);
    }
  }
  rt_ns::SetOutput(node, 0, std::move(output), rt);
}

void RegisterReduceMeanKernel() {
  rt_ns::NodeKernelFn factory =
      [](const ONNX_LIGHT_NAMESPACE::NodeProto &node, rt_ns::RuntimeContext &,
         const rt_ns::KernelContext &kernel_context) -> std::unique_ptr<rt_ns::KernelBase> {
    return std::make_unique<ReduceMeanKernel>(node, kernel_context);
  };
  KernelRegistration info;
  info.domain = "";
  info.op_type = "ReduceMean";
  info.kernel_name = ReduceMeanKernel::kName;
  info.types = {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16};
  info.since_version = 1;
  info.device = ONNX_LIGHT_NAMESPACE::core::symbolic::Device::kCPU;
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cpu
