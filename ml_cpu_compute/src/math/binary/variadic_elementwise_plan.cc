// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/binary/variadic_elementwise_plan.h"

#include "ml_cpu_compute/execution.h"
#include "ml_cpu_compute/math/half_conversion.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ml_cpu_compute {
namespace {

std::size_t ElementSize(DataType type) {
  switch (type) {
  case DataType::INT8:
  case DataType::UINT8:
    return 1;
  case DataType::INT16:
  case DataType::UINT16:
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
    return 2;
  case DataType::INT32:
  case DataType::UINT32:
  case DataType::FLOAT:
    return 4;
  case DataType::INT64:
  case DataType::UINT64:
  case DataType::DOUBLE:
    return 8;
  default:
    throw std::invalid_argument("ml_cpu_compute::VariadicElementwisePlan: unsupported data type.");
  }
}

bool Supports(VariadicOperator op, DataType type) {
  if (op == VariadicOperator::kMean) {
    return type == DataType::FLOAT || type == DataType::DOUBLE;
  }
  switch (type) {
  case DataType::FLOAT:
  case DataType::DOUBLE:
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
  case DataType::INT8:
  case DataType::INT16:
  case DataType::INT32:
  case DataType::INT64:
  case DataType::UINT8:
  case DataType::UINT16:
  case DataType::UINT32:
  case DataType::UINT64:
    return true;
  default:
    return false;
  }
}

template <typename T> T Load(const std::byte *data) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  return value;
}

template <typename T> void Store(std::byte *data, T value) { std::memcpy(data, &value, sizeof(T)); }

template <typename T> T Add(T left, T right) {
  if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
    using U = std::make_unsigned_t<T>;
    return std::bit_cast<T>(static_cast<U>(static_cast<U>(left) + static_cast<U>(right)));
  } else {
    return static_cast<T>(left + right);
  }
}

template <typename T> T Apply(VariadicOperator op, T left, T right) {
  switch (op) {
  case VariadicOperator::kSum:
  case VariadicOperator::kMean:
    return Add(left, right);
  case VariadicOperator::kMin:
    return left < right ? left : right;
  case VariadicOperator::kMax:
    return left > right ? left : right;
  }
  return left;
}

template <typename T>
void ExecuteTyped(VariadicOperator op, std::span<const void *const> inputs,
                  std::span<const std::size_t> offsets, std::byte *output) {
  T value = Load<T>(static_cast<const std::byte *>(inputs[0]) + offsets[0] * sizeof(T));
  for (std::size_t input = 1; input < inputs.size(); ++input) {
    const T next =
        Load<T>(static_cast<const std::byte *>(inputs[input]) + offsets[input] * sizeof(T));
    value = Apply(op, value, next);
  }
  if (op == VariadicOperator::kMean && inputs.size() > 1) {
    value *= static_cast<T>(1) / static_cast<T>(inputs.size());
  }
  Store(output, value);
}

template <bool BFloat16>
void ExecuteHalf(VariadicOperator op, std::span<const void *const> inputs,
                 std::span<const std::size_t> offsets, std::byte *output) {
  const auto decode = [](std::uint16_t bits) {
    if constexpr (BFloat16) {
      return detail::Bfloat16BitsToFloat(bits);
    } else {
      return detail::Float16BitsToFloat(bits);
    }
  };
  const auto encode = [](float value) {
    if constexpr (BFloat16) {
      return detail::FloatToBFloat16Bits(value);
    } else {
      return detail::FloatToFloat16Bits(value);
    }
  };
  std::uint16_t bits =
      Load<std::uint16_t>(static_cast<const std::byte *>(inputs[0]) + offsets[0] * sizeof(bits));
  for (std::size_t input = 1; input < inputs.size(); ++input) {
    const std::uint16_t next = Load<std::uint16_t>(static_cast<const std::byte *>(inputs[input]) +
                                                   offsets[input] * sizeof(next));
    bits = encode(Apply(op, decode(bits), decode(next)));
  }
  Store(output, bits);
}

template <typename T>
void ExecuteContiguousRange(VariadicOperator op, std::span<const void *const> inputs, T *output,
                            std::size_t begin, std::size_t end) {
  const auto *first = static_cast<const T *>(inputs[0]);
  if (inputs.size() == 1) {
    // The runtime may hand the single input's buffer to the output.
    if (output != first) {
      std::copy(first + begin, first + end, output + begin);
    }
    return;
  }
  if (inputs.size() == 3) {
    const auto *second = static_cast<const T *>(inputs[1]);
    const auto *third = static_cast<const T *>(inputs[2]);
    switch (op) {
    case VariadicOperator::kSum:
      for (std::size_t index = begin; index < end; ++index) {
        output[index] = Add(Add(first[index], second[index]), third[index]);
      }
      return;
    case VariadicOperator::kMean: {
      const T scale = static_cast<T>(1) / static_cast<T>(3);
      for (std::size_t index = begin; index < end; ++index) {
        output[index] = Add(Add(first[index], second[index]), third[index]) * scale;
      }
      return;
    }
    case VariadicOperator::kMin:
      for (std::size_t index = begin; index < end; ++index) {
        const T pair = first[index] < second[index] ? first[index] : second[index];
        output[index] = pair < third[index] ? pair : third[index];
      }
      return;
    case VariadicOperator::kMax:
      for (std::size_t index = begin; index < end; ++index) {
        const T pair = first[index] > second[index] ? first[index] : second[index];
        output[index] = pair > third[index] ? pair : third[index];
      }
      return;
    }
  }
  const auto apply_inputs = [&](auto apply) {
    for (std::size_t index = begin; index < end; ++index) {
      T value = first[index];
      for (std::size_t input = 1; input < inputs.size(); ++input) {
        value = apply(value, static_cast<const T *>(inputs[input])[index]);
      }
      output[index] = value;
    }
  };
  switch (op) {
  case VariadicOperator::kSum:
    apply_inputs([](T left, T right) { return Add(left, right); });
    return;
  case VariadicOperator::kMean: {
    const T scale = static_cast<T>(1) / static_cast<T>(inputs.size());
    apply_inputs([](T left, T right) { return Add(left, right); });
    for (std::size_t index = begin; index < end; ++index) {
      output[index] *= scale;
    }
    return;
  }
  case VariadicOperator::kMin:
    apply_inputs([](T left, T right) { return left < right ? left : right; });
    return;
  case VariadicOperator::kMax:
    apply_inputs([](T left, T right) { return left > right ? left : right; });
    return;
  }
}

} // namespace

VariadicElementwisePlan::VariadicElementwisePlan(
    VariadicOperator op, std::span<const DataType> input_types,
    std::span<const std::vector<std::int64_t>> input_shapes)
    : op_(op), data_type_(DataType::UNDEFINED), input_count_(input_types.size()), element_size_(0),
      element_count_(1), contiguous_(true) {
  if (input_types.empty() || input_types.size() != input_shapes.size()) {
    throw std::invalid_argument(
        "ml_cpu_compute::VariadicElementwisePlan: inputs must be non-empty and have shapes.");
  }
  data_type_ = input_types[0];
  if (!Supports(op, data_type_)) {
    throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                ": unsupported data type.");
  }
  for (DataType type : input_types) {
    if (type != data_type_) {
      throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                  ": all inputs must have the same data type.");
    }
  }
  element_size_ = ElementSize(data_type_);

  std::size_t rank = 0;
  for (const auto &shape : input_shapes) {
    rank = std::max(rank, shape.size());
    for (std::int64_t dimension : shape) {
      if (dimension < 0) {
        throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                    ": input dimensions must be non-negative.");
      }
    }
  }
  output_shape_.assign(rank, 1);
  for (const auto &shape : input_shapes) {
    const std::size_t offset = rank - shape.size();
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
      const std::int64_t dimension = shape[axis];
      std::int64_t &output_dimension = output_shape_[offset + axis];
      if (output_dimension == dimension || dimension == 1) {
        continue;
      }
      if (output_dimension == 1) {
        output_dimension = dimension;
        continue;
      }
      throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                  ": input shapes are not multidirectional-broadcastable.");
    }
  }

  input_strides_.assign(input_count_ * rank, 0);
  for (std::size_t input = 0; input < input_count_; ++input) {
    const auto &shape = input_shapes[input];
    const std::size_t offset = rank - shape.size();
    std::size_t stride = 1;
    for (std::size_t axis = rank; axis-- > offset;) {
      const std::int64_t dimension = shape[axis - offset];
      input_strides_[input * rank + axis] = dimension == 1 && output_shape_[axis] != 1 ? 0 : stride;
      if (dimension != 0 &&
          stride > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dimension)) {
        throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                    ": input shape is too large.");
      }
      stride *= static_cast<std::size_t>(dimension);
    }
  }
  for (std::int64_t dimension : output_shape_) {
    if (dimension != 0 && element_count_ > std::numeric_limits<std::size_t>::max() /
                                               static_cast<std::size_t>(dimension)) {
      throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                  ": output shape is too large.");
    }
    element_count_ *= static_cast<std::size_t>(dimension);
  }
  for (std::size_t input = 0; input < input_count_ && contiguous_; ++input) {
    std::size_t expected_stride = 1;
    for (std::size_t axis = rank; axis-- > 0;) {
      if (input_strides_[input * rank + axis] != expected_stride) {
        contiguous_ = false;
        break;
      }
      expected_stride *= static_cast<std::size_t>(output_shape_[axis]);
    }
  }
  if (element_count_ > std::numeric_limits<std::size_t>::max() / element_size_) {
    throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op)) +
                                ": output tensor is too large.");
  }
}

void VariadicElementwisePlan::Execute(std::span<const void *const> inputs, void *output) const {
  if (inputs.size() != input_count_) {
    throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op_)) +
                                ": input count does not match the plan.");
  }
  if (element_count_ == 0) {
    return;
  }
  if (output == nullptr || std::any_of(inputs.begin(), inputs.end(),
                                       [](const void *input) { return input == nullptr; })) {
    throw std::invalid_argument("ml_cpu_compute::" + std::string(ToString(op_)) +
                                ": non-empty tensors require data.");
  }

  if (contiguous_) {
    const ExecutionSchedule schedule{262144, 262144, ExecutionThreadCount()};
    ExecuteRanges(
        static_cast<std::int64_t>(element_count_), schedule,
        std::max<std::int64_t>(64 / static_cast<std::int64_t>(element_size_), 1),
        [&](std::int64_t begin, std::int64_t end) {
          switch (data_type_) {
          case DataType::FLOAT:
            ExecuteContiguousRange(op_, inputs, static_cast<float *>(output),
                                   static_cast<std::size_t>(begin), static_cast<std::size_t>(end));
            break;
          case DataType::DOUBLE:
            ExecuteContiguousRange(op_, inputs, static_cast<double *>(output),
                                   static_cast<std::size_t>(begin), static_cast<std::size_t>(end));
            break;
#define ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(TYPE, CPP_TYPE)                            \
  case DataType::TYPE:                                                                             \
    ExecuteContiguousRange(op_, inputs, static_cast<CPP_TYPE *>(output),                           \
                           static_cast<std::size_t>(begin), static_cast<std::size_t>(end));        \
    break
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(INT8, std::int8_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(INT16, std::int16_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(INT32, std::int32_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(INT64, std::int64_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(UINT8, std::uint8_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(UINT16, std::uint16_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(UINT32, std::uint32_t);
            ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE(UINT64, std::uint64_t);
#undef ML_CPU_COMPUTE_VARIADIC_CONTIGUOUS_INTEGER_CASE
          default:
            break;
          }
        });
    if (data_type_ != DataType::FLOAT16 && data_type_ != DataType::BFLOAT16) {
      return;
    }
  }

  const std::size_t rank = output_shape_.size();
  std::vector<std::size_t> coordinates(rank, 0);
  std::vector<std::size_t> offsets(input_count_, 0);
  auto *out = static_cast<std::byte *>(output);
  const auto execute = [&](auto execute_element) {
    for (std::size_t index = 0; index < element_count_; ++index) {
      execute_element(out + index * element_size_);
      for (std::size_t axis = rank; axis-- > 0;) {
        ++coordinates[axis];
        for (std::size_t input = 0; input < input_count_; ++input) {
          offsets[input] += input_strides_[input * rank + axis];
        }
        if (coordinates[axis] < static_cast<std::size_t>(output_shape_[axis])) {
          break;
        }
        coordinates[axis] = 0;
        for (std::size_t input = 0; input < input_count_; ++input) {
          offsets[input] -=
              input_strides_[input * rank + axis] * static_cast<std::size_t>(output_shape_[axis]);
        }
      }
    }
  };
  switch (data_type_) {
  case DataType::FLOAT:
    execute([&](std::byte *element) { ExecuteTyped<float>(op_, inputs, offsets, element); });
    break;
  case DataType::DOUBLE:
    execute([&](std::byte *element) { ExecuteTyped<double>(op_, inputs, offsets, element); });
    break;
  case DataType::FLOAT16:
    execute([&](std::byte *element) { ExecuteHalf<false>(op_, inputs, offsets, element); });
    break;
  case DataType::BFLOAT16:
    execute([&](std::byte *element) { ExecuteHalf<true>(op_, inputs, offsets, element); });
    break;
#define ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(TYPE, CPP_TYPE)                                       \
  case DataType::TYPE:                                                                             \
    execute([&](std::byte *element) { ExecuteTyped<CPP_TYPE>(op_, inputs, offsets, element); });   \
    break
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(INT8, std::int8_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(INT16, std::int16_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(INT32, std::int32_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(INT64, std::int64_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(UINT8, std::uint8_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(UINT16, std::uint16_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(UINT32, std::uint32_t);
    ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE(UINT64, std::uint64_t);
#undef ML_CPU_COMPUTE_VARIADIC_INTEGER_CASE
  default:
    break;
  }
}

const char *ToString(VariadicOperator op) noexcept {
  switch (op) {
  case VariadicOperator::kSum:
    return "Sum";
  case VariadicOperator::kMean:
    return "Mean";
  case VariadicOperator::kMin:
    return "Min";
  case VariadicOperator::kMax:
    return "Max";
  }
  return "Variadic";
}

} // namespace ml_cpu_compute
