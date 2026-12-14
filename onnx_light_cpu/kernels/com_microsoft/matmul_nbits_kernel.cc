// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_light_cpu/kernels/com_microsoft/matmul_nbits_kernel.h"
#include "onnx_light_cpu/kernels/execution.h"

#include "ml_cpu_compute/checked_arithmetic.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "onnx_light_cpu/kernels/com_microsoft/matmul_nbits_int3.h"
#include "onnx_light_cpu/kernels/kernel_registration.h"
#include "onnx_light_cpu/schemas/com_microsoft/op_schema.h"

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/memory/temporary_buffer.h"
#include "onnx_core/runtime/quantization.h"
#include "onnx_core/runtime/tuning/kernel_tuning.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace onnx_light_cpu {
namespace {

namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

using rt_ns::Tensor;
using RuntimeDataType = rt_ns::DataType;

template <typename Store, typename Slot> struct LegacyPreparedSlot {
  const Store *store;
  Slot slot;

  const rt_ns::RuntimeValue &Get() const { return store->Get(slot); }
};

template <typename Store, typename Slot>
auto BindPreparedSlot(const Store &store, const Slot &slot) {
  if constexpr (requires { store.BindForRead(slot); }) {
    return store.BindForRead(slot);
  } else {
    // onnx-light 0.2.0 predates validated replay bindings.
    return LegacyPreparedSlot<Store, Slot>{&store, slot};
  }
}

constexpr const char *kParallelThresholdOutputs = "parallel.threshold_outputs";
constexpr const char *kTargetBlockOutputs = "parallel.target_block_outputs";
constexpr const char *kMaxParticipants = "parallel.max_participants";

rt_ns::KernelTuningKey MakeTuningKey(RuntimeDataType data_type, std::int64_t bits) {
  return {"onnx_light_cpu",
          "MatMulNBits",
          "packed_int" + std::to_string(bits),
          static_cast<std::int32_t>(data_type),
          sym_ns::Device::kCPU,
          MatMulNBitsKernel::kTuningAbi};
}

void ValidateTuning(const rt_ns::KernelTuningParameters &parameters) {
  for (const char *name : {kParallelThresholdOutputs, kTargetBlockOutputs, kMaxParticipants}) {
    const std::int64_t value = parameters.Get<std::int64_t>(name);
    if (value <= 0 || static_cast<std::uint64_t>(value) >
                          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::invalid_argument(std::string("MatMulNBits ") + name +
                                  " must be positive and representable by size_t.");
    }
  }
}

MatMulNBitsAttributes ParseAttributes(const ONNX_LIGHT_NAMESPACE::NodeProto &node) {
  MatMulNBitsAttributes attributes;
  attributes.k = rt_ns::GetAttributeIntOrDefault(node, "K", 0);
  attributes.n = rt_ns::GetAttributeIntOrDefault(node, "N", 0);
  attributes.bits = rt_ns::GetAttributeIntOrDefault(node, "bits", 4);
  attributes.block_size = rt_ns::GetAttributeIntOrDefault(node, "block_size", 0);
  attributes.accuracy_level = rt_ns::GetAttributeIntOrDefault(node, "accuracy_level", 0);
  attributes.weight_prepacked = rt_ns::GetAttributeIntOrDefault(node, "weight_prepacked", 0);
  if (attributes.k <= 0 || attributes.n <= 0) {
    throw std::invalid_argument("onnx_light_cpu::MatMulNBits: K and N must be positive.");
  }
  if (!ml_cpu_compute::MatMulNBitsBlockSizeSupported(attributes.bits, attributes.block_size) ||
      attributes.accuracy_level < 0 || attributes.accuracy_level > 4 ||
      attributes.weight_prepacked != 0 ||
      (attributes.bits == 3 &&
       (attributes.accuracy_level == 2 || attributes.accuracy_level == 3))) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: bits=2, 4, or 8 require a power-of-two block_size in "
        "[16, UINT32_MAX]; bits=3 requires block_size=32; the kernel requires "
        "accuracy_level in [0, 4] (INT3 excludes levels 2 and 3), and weight_prepacked=0.");
  }
  return attributes;
}

std::size_t TensorElementCount(const Tensor &tensor, const char *label) {
  return static_cast<std::size_t>(
      tensor.shape.product(0, tensor.shape.size(), std::string("MatMulNBits ") + label));
}

void RequireShape(const Tensor &tensor, std::initializer_list<std::int64_t> expected,
                  const char *label) {
  if (tensor.shape.size() != expected.size() ||
      !std::equal(tensor.shape.begin(), tensor.shape.end(), expected.begin())) {
    throw std::invalid_argument(std::string("onnx_light_cpu::MatMulNBits: invalid ") + label +
                                " shape.");
  }
}

bool UseInt4DepthPairs(const MatMulNBitsAttributes &attributes) {
  return attributes.bits == 4 &&
         ml_cpu_compute::MatMulNBitsAccuracy4UsesDepthPairs(static_cast<std::size_t>(attributes.k),
                                                            static_cast<std::size_t>(attributes.n));
}

std::string PreparedRepresentation(const MatMulNBitsAttributes &attributes) {
  if (UseInt4DepthPairs(attributes)) {
    return "MatMulNBits:int4-depth-pairs-v1";
  }
  return "MatMulNBits:int" + std::to_string(attributes.bits) + "-v1";
}

std::string PreparedCacheKey(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                             const MatMulNBitsAttributes &attributes, const Tensor &b,
                             const Tensor &scales) {
  std::uint64_t digest = 14695981039346656037ULL;
  for (const Tensor *tensor : {&b, &scales}) {
    for (std::size_t index = 0; index < tensor->size_bytes(); ++index) {
      digest = (digest ^ tensor->bytes()[index]) * 1099511628211ULL;
    }
  }
  std::ostringstream key;
  key << PreparedRepresentation(attributes);
  for (const auto &source : {node.input(1), node.input(2)}) {
    key << ':' << source.size() << ':' << source;
  }
  key << ":K=" << attributes.k << ":N=" << attributes.n << ":Bdtype=" << b.data_type
      << ":dtype=" << scales.data_type << ":digest=" << digest;
  return key.str();
}

std::optional<rt_ns::ValueStore::Slot> FindReadyPreparedSlot(const rt_ns::ValueStore &store,
                                                             const std::string &key) {
  const auto slot = store.Find(key);
  return slot && store.IsReady(*slot) ? slot : std::nullopt;
}

} // namespace

struct MatMulNBitsKernel::PreparedInt4Plan {
  PreparedInt4Plan(const Tensor &b, const Tensor &scales, const MatMulNBitsAttributes &attributes,
                   const ml_cpu_compute::MatMulNBitsExecutionTuning &tuning)
      : k(static_cast<std::size_t>(attributes.k)), n(static_cast<std::size_t>(attributes.n)),
        blocks((k + 31) / 32), data_type(static_cast<RuntimeDataType>(scales.data_type)),
        vnni_weights(ml_cpu_compute::CheckedMultiply(k, n, "MatMulNBits", "prepared weight count") /
                     2),
        vnni_weight_sums(WeightSumBytes(attributes) / sizeof(std::int32_t)),
        vnni_scales(
            ml_cpu_compute::CheckedMultiply(blocks, n, "MatMulNBits", "prepared scale count")),
        max_participants(tuning.max_participants) {
    Pack(b, scales, attributes, vnni_weights.data(), vnni_weight_sums.data(), vnni_scales.data());
  }

  static std::size_t WeightBytes(const MatMulNBitsAttributes &attributes) {
    return ml_cpu_compute::CheckedMultiply(static_cast<std::size_t>(attributes.k),
                                           static_cast<std::size_t>(attributes.n), "MatMulNBits",
                                           "prepared weight count") /
           2;
  }

  static std::size_t WeightSumBytes(const MatMulNBitsAttributes &attributes) {
    if (UseInt4DepthPairs(attributes)) {
      return 0;
    }
    const std::size_t blocks = (static_cast<std::size_t>(attributes.k) + 31) / 32;
    return ml_cpu_compute::CheckedByteSize(
        ml_cpu_compute::CheckedMultiply(blocks, static_cast<std::size_t>(attributes.n),
                                        "MatMulNBits", "prepared weight sum count"),
        sizeof(std::int32_t), "MatMulNBits", "prepared weight sum byte size");
  }

  static std::size_t ScaleBytes(const MatMulNBitsAttributes &attributes) {
    const std::size_t blocks = (static_cast<std::size_t>(attributes.k) + 31) / 32;
    return ml_cpu_compute::CheckedByteSize(
        ml_cpu_compute::CheckedMultiply(blocks, static_cast<std::size_t>(attributes.n),
                                        "MatMulNBits", "prepared scale count"),
        sizeof(float), "MatMulNBits", "prepared scale byte size");
  }

  static std::size_t TotalBytes(const MatMulNBitsAttributes &attributes) {
    return ml_cpu_compute::CheckedAdd(
        WeightBytes(attributes),
        ml_cpu_compute::CheckedAdd(WeightSumBytes(attributes), ScaleBytes(attributes),
                                   "MatMulNBits", "prepared metadata byte size"),
        "MatMulNBits", "prepared plan byte size");
  }

  static void Pack(const Tensor &b, const Tensor &scales, const MatMulNBitsAttributes &attributes,
                   std::uint8_t *vnni_weights, std::int32_t *vnni_weight_sums, float *vnni_scales) {
    const std::size_t k = static_cast<std::size_t>(attributes.k);
    const std::size_t n = static_cast<std::size_t>(attributes.n);
    const std::size_t blocks = (k + 31) / 32;
    const auto data_type = static_cast<RuntimeDataType>(scales.data_type);
    const auto *packed_values = b.bytes();
    const auto *scale_float = reinterpret_cast<const float *>(scales.bytes());
    const auto *scale_half = reinterpret_cast<const std::uint16_t *>(scales.bytes());
    const auto read_scale = [&](std::size_t index) {
      if (data_type == RuntimeDataType::FLOAT) {
        return scale_float[index];
      }
      if (data_type == RuntimeDataType::FLOAT16) {
        return ml_cpu_compute::detail::Float16BitsToFloat(scale_half[index]);
      }
      return ml_cpu_compute::detail::Bfloat16BitsToFloat(scale_half[index]);
    };
    if (UseInt4DepthPairs(attributes)) {
      ml_cpu_compute::PackMatMulNBitsDepthPairs(packed_values, vnni_weights, k, n);
      constexpr std::size_t columns = ml_cpu_compute::kMatMulNBitsDepthPairColumns;
      for (std::size_t group = 0; group < n / columns; ++group) {
        for (std::size_t block = 0; block < blocks; ++block) {
          for (std::size_t lane = 0; lane < columns; ++lane) {
            const std::size_t column = group * columns + lane;
            vnni_scales[(group * blocks + block) * columns + lane] =
                read_scale(column * blocks + block);
          }
        }
      }
      return;
    }
    const std::size_t column_groups = n / 16;
    for (std::size_t group = 0; group < column_groups; ++group) {
      for (std::size_t block = 0; block < blocks; ++block) {
        for (std::size_t quad = 0; quad < 8; ++quad) {
          for (std::size_t lane = 0; lane < 16; ++lane) {
            const std::size_t column = group * 16 + lane;
            const std::size_t source = (column * blocks + block) * 16 + quad * 2;
            const std::size_t target = ((group * blocks + block) * 8 + quad) * 32 + lane * 2;
            vnni_weights[target] = packed_values[source];
            vnni_weights[target + 1] = packed_values[source + 1];
          }
        }
        for (std::size_t lane = 0; lane < 16; ++lane) {
          const std::size_t column = group * 16 + lane;
          const std::size_t target = (group * blocks + block) * 16 + lane;
          vnni_scales[target] = read_scale(column * blocks + block);
          std::int32_t sum = 0;
          for (std::size_t offset = 0; offset < 16; ++offset) {
            const std::uint8_t byte = packed_values[(column * blocks + block) * 16 + offset];
            sum += static_cast<std::int32_t>(byte & 15) - 8;
            sum += static_cast<std::int32_t>(byte >> 4) - 8;
          }
          vnni_weight_sums[target] = sum;
        }
      }
    }
  }

  std::size_t k;
  std::size_t n;
  std::size_t blocks;
  RuntimeDataType data_type;
  std::vector<std::uint8_t> vnni_weights;
  std::vector<std::int32_t> vnni_weight_sums;
  std::vector<float> vnni_scales;
  std::int64_t max_participants;
};

struct MatMulNBitsKernel::PreparedInt8Plan {
  static std::size_t Groups(const MatMulNBitsAttributes &attributes) {
    const std::size_t n = static_cast<std::size_t>(attributes.n);
    return n / 8 + (n % 8 != 0);
  }

  static std::size_t WeightBytes(const MatMulNBitsAttributes &attributes) {
    return ml_cpu_compute::CheckedMultiply(
        ml_cpu_compute::CheckedMultiply(Groups(attributes),
                                        static_cast<std::size_t>(attributes.k) / 32, "MatMulNBits",
                                        "INT8 prepared groups"),
        256, "MatMulNBits", "INT8 prepared weight bytes");
  }

  static std::size_t WeightSumBytes(const MatMulNBitsAttributes &attributes) {
    return WeightBytes(attributes) / 32 * sizeof(std::int32_t);
  }

  static std::size_t TotalBytes(const MatMulNBitsAttributes &attributes) {
    return ml_cpu_compute::CheckedAdd(
        WeightBytes(attributes),
        ml_cpu_compute::CheckedMultiply(WeightSumBytes(attributes), 2, "MatMulNBits",
                                        "INT8 prepared metadata bytes"),
        "MatMulNBits", "INT8 prepared bytes");
  }

  static void Pack(const Tensor &b, const Tensor &scales, const MatMulNBitsAttributes &attributes,
                   std::uint8_t *weights, std::int32_t *weight_sums, float *block_scales) {
    ml_cpu_compute::PackMatMulNBitsInt8(b.bytes(), reinterpret_cast<const float *>(scales.bytes()),
                                        weights, weight_sums, block_scales,
                                        static_cast<std::size_t>(attributes.k),
                                        static_cast<std::size_t>(attributes.n));
  }
};

struct MatMulNBitsKernel::PreparedInt4State {
  using Slot = decltype(std::declval<rt_ns::ValueStore &>().Bind(std::string{}));
  using BoundSlot = decltype(BindPreparedSlot(std::declval<const rt_ns::ValueStore &>(),
                                              std::declval<const Slot &>()));

  PreparedInt4State(BoundSlot slot_, std::size_t weight_bytes_, std::size_t weight_sum_bytes_,
                    std::size_t total_bytes_, std::int64_t max_participants_)
      : slot(std::move(slot_)), weight_bytes(weight_bytes_), weight_sum_bytes(weight_sum_bytes_),
        total_bytes(total_bytes_), max_participants(max_participants_) {}

  BoundSlot slot;
  std::size_t weight_bytes;
  std::size_t weight_sum_bytes;
  std::size_t total_bytes;
  std::int64_t max_participants;
};

struct MatMulNBitsKernel::PreparedEncodedState {
  PreparedEncodedState(std::shared_ptr<const ONNX_LIGHT_NAMESPACE::EncodedValueProto> owner_,
                       Tensor weights_, Tensor scales_, std::optional<Tensor> zero_points_)
      : owner(std::move(owner_)), weights(std::move(weights_)), scales(std::move(scales_)),
        zero_points(std::move(zero_points_)) {}

  std::shared_ptr<const ONNX_LIGHT_NAMESPACE::EncodedValueProto> owner;
  Tensor weights;
  Tensor scales;
  std::optional<Tensor> zero_points;
};

MatMulNBitsKernel::MatMulNBitsKernel(const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                                     const rt_ns::KernelContext &ctx)
    : KernelBase(ctx), attributes_(ParseAttributes(node)) {
  set_node(node);
}

MatMulNBitsKernel::~MatMulNBitsKernel() = default;

void MatMulNBitsKernel::RegisterTuningSchemas() {
  static std::once_flag once;
  std::call_once(once, [] {
    for (RuntimeDataType data_type :
         {RuntimeDataType::FLOAT, RuntimeDataType::FLOAT16, RuntimeDataType::BFLOAT16}) {
      for (std::int64_t bits : {2, 3, 4, 8}) {
        rt_ns::RegisterKernelTuningSchema(rt_ns::KernelTuningSchema(
            {MakeTuningKey(data_type, bits),
             {{kParallelThresholdOutputs,
               static_cast<std::int64_t>(
                   ml_cpu_compute::kDefaultMatMulNBitsExecutionTuning.parallel_threshold_outputs)},
              {kTargetBlockOutputs,
               static_cast<std::int64_t>(
                   ml_cpu_compute::kDefaultMatMulNBitsExecutionTuning.target_block_outputs)},
              {kMaxParticipants,
               ml_cpu_compute::kDefaultMatMulNBitsExecutionTuning.max_participants}}},
            ValidateTuning));
      }
    }
  });
}

rt_ns::KernelTuningKey MatMulNBitsKernel::TuningKey(std::int32_t element_type) const {
  const auto data_type = static_cast<RuntimeDataType>(element_type);
  return data_type == RuntimeDataType::FLOAT || data_type == RuntimeDataType::FLOAT16 ||
                 data_type == RuntimeDataType::BFLOAT16
             ? MakeTuningKey(data_type, attributes_.bits)
             : rt_ns::KernelTuningKey{};
}

void MatMulNBitsKernel::Configure(const rt_ns::KernelTuningParameters &parameters) {
  constexpr std::array kDataTypes{RuntimeDataType::FLOAT, RuntimeDataType::FLOAT16,
                                  RuntimeDataType::BFLOAT16};
  const bool key_matches =
      std::any_of(kDataTypes.begin(), kDataTypes.end(), [&](RuntimeDataType data_type) {
        return parameters.key == MakeTuningKey(data_type, attributes_.bits);
      });
  if (!key_matches) {
    throw std::invalid_argument("MatMulNBits tuning parameters have an incompatible key.");
  }
  ValidateTuning(parameters);
  tuning_ = {
      static_cast<std::size_t>(parameters.Get<std::int64_t>(kParallelThresholdOutputs)),
      static_cast<std::size_t>(parameters.Get<std::int64_t>(kTargetBlockOutputs)),
      parameters.Get<std::int64_t>(kMaxParticipants),
  };
}

bool MatMulNBitsKernel::HasPreparations(
    const std::unordered_set<std::string> &immutable_inputs) const {
  if (node_ != nullptr && node_->input_size() >= 2 && !node_->input(1).empty() &&
      (node_->input_size() < 3 || node_->input(2).empty())) {
    return immutable_inputs.contains(node_->input(1));
  }
  return node_ != nullptr && attributes_.block_size == 32 &&
         (node_->input_size() <= 3 || node_->input(3).empty()) &&
         ((attributes_.bits == 4 && attributes_.accuracy_level == 4 &&
           ml_cpu_compute::MatMulNBitsAccuracy4Float32Available() && attributes_.n % 16 == 0) ||
          (attributes_.bits == 8 && attributes_.accuracy_level == 4 &&
           ml_cpu_compute::MatMulNBitsInt8Float32Available())) &&
         attributes_.k % 32 == 0 && node_ != nullptr && node_->input_size() >= 3 &&
         immutable_inputs.contains(node_->input(1)) && immutable_inputs.contains(node_->input(2));
}

void MatMulNBitsKernel::DeclarePreparations(const std::unordered_set<std::string> &immutable_inputs,
                                            std::vector<rt_ns::KernelPreparation> &preparations) {
  if (!HasPreparations(immutable_inputs)) {
    return;
  }
  const bool encoded = node_->input_size() < 3 || node_->input(2).empty();
  rt_ns::KernelPreparation preparation;
  preparation.info.source_inputs = {node_->input(1)};
  if (!encoded) {
    preparation.info.source_inputs.push_back(node_->input(2));
  }
  preparation.info.representation =
      encoded ? "MatMulNBits:encoded-view-v1" : PreparedRepresentation(attributes_);
  std::ostringstream output_slot;
  output_slot << preparation.info.representation;
  for (const auto &source : preparation.info.source_inputs) {
    output_slot << ':' << source.size() << ':' << source;
  }
  output_slot << ":K=" << attributes_.k << ":N=" << attributes_.n;
  preparation.info.output_slots = {output_slot.str()};
  preparation.estimate_memory = [this, encoded](const rt_ns::RuntimeContext &rt) {
    if (encoded) {
      const auto &name = node_->input(1);
      const auto kind =
          rt.Has(name) ? rt_ns::RuntimeValue::Kind::kTensor : rt.values().at(name).kind;
      if (kind != rt_ns::RuntimeValue::Kind::kEncoded) {
        const char *description = kind == rt_ns::RuntimeValue::Kind::kTensor     ? "tensor"
                                  : kind == rt_ns::RuntimeValue::Kind::kStruct   ? "structure"
                                  : kind == rt_ns::RuntimeValue::Kind::kSequence ? "sequence"
                                                                                 : "unknown";
        throw std::invalid_argument("onnx_light_cpu::MatMulNBits: input '" + name +
                                    "' must contain encoded weights for MatMulNBits; received " +
                                    description + ".");
      }
      const auto &value = rt.values().at(name);
      const std::size_t bytes = value.Encoded().raw_data().size();
      return rt_ns::KernelPreparationMemory{bytes, attributes_.bits == 3 ? 0 : bytes, 0};
    }
    const Tensor &b = rt.Get(node_->input(1));
    const Tensor &scales = rt.Get(node_->input(2));
    const std::size_t source_bytes = ml_cpu_compute::CheckedAdd(
        b.size_bytes(), scales.size_bytes(), "MatMulNBits", "preparation source bytes");
    std::size_t prepared_bytes =
        attributes_.bits == 8
            ? (scales.data_type == static_cast<std::int32_t>(RuntimeDataType::FLOAT)
                   ? PreparedInt8Plan::TotalBytes(attributes_)
                   : 0)
            : PreparedInt4Plan::TotalBytes(attributes_);
    if (prepared_bytes != 0 &&
        FindReadyPreparedSlot(rt.value_store(), PreparedCacheKey(*node_, attributes_, b, scales))) {
      prepared_bytes = 0;
    }
    return rt_ns::KernelPreparationMemory{source_bytes, 0, prepared_bytes};
  };
  preparation.execute =
      [this, sources = std::unordered_set<std::string>(preparation.info.source_inputs.begin(),
                                                       preparation.info.source_inputs.end())](
          rt_ns::RuntimeContext &rt) { PrepareImmutableInputs(rt, sources); };
  preparations.push_back(std::move(preparation));
}

void MatMulNBitsKernel::PrepareImmutableInputs(
    rt_ns::RuntimeContext &rt, const std::unordered_set<std::string> &immutable_inputs) {
  const auto encoded = node_ != nullptr && node_->input_size() >= 2
                           ? rt.values().find(node_->input(1))
                           : rt.values().end();
  if (encoded != rt.values().end()) {
    if (encoded->second.kind != rt_ns::RuntimeValue::Kind::kEncoded) {
      throw std::invalid_argument(
          "onnx_light_cpu::MatMulNBits: B must be a Tensor or EncodedValueProto.");
    }
    if (encoded->second.Encoded().has_parameter_ref()) {
      throw std::invalid_argument(
          "onnx_light_cpu::MatMulNBits: shared EncodedValueProto parameters are not supported.");
    }
    if (attributes_.bits == 3) {
      const auto &value = encoded->second.Encoded();
      if (!value.has_struct_type()) {
        throw std::invalid_argument("MatMulNBits INT3: expected an inline structured layout.");
      }
      const auto layout = InspectMatMulNBitsInt3(value, value.struct_type());
      if (layout.k != attributes_.k || layout.n != attributes_.n) {
        throw std::invalid_argument("MatMulNBits INT3: geometry does not match node attributes.");
      }
      return;
    }
    const rt_ns::MatMulNBitsInputs inputs =
        ValidateEncodedWeights(encoded->second.Encoded(), rt.struct_type_catalogue());
    const auto &raw_data = encoded->second.Encoded().raw_data();
    const std::size_t weight_bytes = inputs.weights.raw_data().size();
    Tensor weights =
        Tensor::Borrow("B", inputs.weights.data_type(),
                       rt_ns::Shape(inputs.weights.dims().values()), raw_data.data(), weight_bytes);
    Tensor scales = Tensor::Borrow("scales", inputs.scales.data_type(),
                                   rt_ns::Shape(inputs.scales.dims().values()),
                                   raw_data.data() + weight_bytes, inputs.scales.raw_data().size());
    std::optional<Tensor> zero_points;
    if (inputs.zero_points) {
      const auto &zero = *inputs.zero_points;
      zero_points = Tensor::Borrow(
          "zero_points", zero.data_type(), rt_ns::Shape(zero.dims().values()),
          raw_data.data() + weight_bytes + inputs.scales.raw_data().size(), zero.raw_data().size());
    }
    prepared_encoded_ = std::make_unique<PreparedEncodedState>(
        encoded->second.encoded, std::move(weights), std::move(scales), std::move(zero_points));
    return;
  }
  if (attributes_.bits == 3) {
    throw std::invalid_argument("MatMulNBits INT3: B must be an EncodedValueProto.");
  }
  if (!HasPreparations(immutable_inputs)) {
    return;
  }
  if (node_->input_size() < 3 || node_->input(2).empty()) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: scales may be supplied either inside encoded B or as input "
        "2, but not omitted from both.");
  }
  const Tensor &b = rt.Get(node_->input(1));
  const Tensor &scales = rt.Get(node_->input(2));
  if (attributes_.bits == 8 &&
      scales.data_type != static_cast<std::int32_t>(RuntimeDataType::FLOAT)) {
    return;
  }
  const std::size_t k = ml_cpu_compute::CheckedDimension(attributes_.k, "MatMulNBits", "K");
  const std::size_t n = ml_cpu_compute::CheckedDimension(attributes_.n, "MatMulNBits", "N");
  const std::size_t blocks = k / 32;
  RequireShape(
      b, {attributes_.n, static_cast<std::int64_t>(blocks), attributes_.bits == 8 ? 32 : 16}, "B");
  const std::size_t expected_scales =
      ml_cpu_compute::CheckedMultiply(n, blocks, "MatMulNBits", "scale element count");
  if (!((scales.shape.size() == 1 && TensorElementCount(scales, "scales") == expected_scales) ||
        (scales.shape.size() == 2 && scales.shape[0] == attributes_.n &&
         scales.shape[1] == static_cast<std::int64_t>(blocks)))) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: scales must have shape [N, ceil(K/block_size)] or be flat.");
  }
  if (b.data_type != static_cast<std::int32_t>(RuntimeDataType::UINT8) ||
      (scales.data_type != static_cast<std::int32_t>(RuntimeDataType::FLOAT) &&
       scales.data_type != static_cast<std::int32_t>(RuntimeDataType::FLOAT16) &&
       scales.data_type != static_cast<std::int32_t>(RuntimeDataType::BFLOAT16))) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: prepared B must be UINT8 and scales must be FLOAT, FLOAT16, "
        "or BFLOAT16.");
  }
  const auto key = PreparedCacheKey(*node_, attributes_, b, scales);
  rt_ns::ValueStore &store = rt.value_store();
  auto slot = FindReadyPreparedSlot(store, key);
  const bool int8 = attributes_.bits == 8;
  const std::size_t weight_bytes = int8 ? PreparedInt8Plan::WeightBytes(attributes_)
                                        : PreparedInt4Plan::WeightBytes(attributes_);
  const std::size_t weight_sum_bytes = int8 ? PreparedInt8Plan::WeightSumBytes(attributes_)
                                            : PreparedInt4Plan::WeightSumBytes(attributes_);
  const std::size_t total_bytes =
      int8 ? PreparedInt8Plan::TotalBytes(attributes_) : PreparedInt4Plan::TotalBytes(attributes_);
  if (!slot) {
    slot = store.Bind(key);
    Tensor packed = store.AllocateTensor(static_cast<std::int32_t>(RuntimeDataType::UINT8),
                                         {static_cast<std::int64_t>(total_bytes)}, total_bytes);
    std::uint8_t *base = packed.mutable_bytes();
    if (int8) {
      PreparedInt8Plan::Pack(b, scales, attributes_, base,
                             reinterpret_cast<std::int32_t *>(base + weight_bytes),
                             reinterpret_cast<float *>(base + weight_bytes + weight_sum_bytes));
    } else {
      PreparedInt4Plan::Pack(b, scales, attributes_, base,
                             reinterpret_cast<std::int32_t *>(base + weight_bytes),
                             reinterpret_cast<float *>(base + weight_bytes + weight_sum_bytes));
    }
    store.Publish(*slot, rt_ns::RuntimeValue(std::move(packed)));
  }
  auto &prepared = int8 ? prepared_int8_ : prepared_int4_;
  prepared =
      std::make_unique<PreparedInt4State>(BindPreparedSlot(store, *slot), weight_bytes,
                                          weight_sum_bytes, total_bytes, tuning_.max_participants);
}

Tensor MatMulNBitsKernel::operator()(const Tensor &a, const Tensor &b, const Tensor &scales,
                                     const Tensor *bias, rt_ns::RuntimeContext *rt,
                                     const Tensor *zero_points) const {
  const RuntimeExecutionScope execution_scope(rt);
  if (attributes_.bits == 3) {
    throw std::invalid_argument("MatMulNBits INT3: B must be an EncodedValueProto.");
  }
  return Compute(a, b, scales, bias, rt, true, zero_points);
}

Tensor MatMulNBitsKernel::operator()(const Tensor &a,
                                     const ONNX_LIGHT_NAMESPACE::EncodedValueProto &packed_weights,
                                     const Tensor *bias,
                                     const ONNX_LIGHT_NAMESPACE::StructTypeCatalogue &catalogue,
                                     rt_ns::RuntimeContext *rt) const {
  const RuntimeExecutionScope execution_scope(rt);
  if (attributes_.bits == 3) {
    return ComputeInt3(a, packed_weights, bias, rt);
  }
  const rt_ns::MatMulNBitsInputs inputs = ValidateEncodedWeights(packed_weights, catalogue);
  const auto &raw_data = packed_weights.raw_data();
  const std::size_t weight_bytes = inputs.weights.raw_data().size();
  const Tensor b =
      Tensor::Borrow("B", inputs.weights.data_type(), rt_ns::Shape(inputs.weights.dims().values()),
                     raw_data.data(), weight_bytes);
  const Tensor scales = Tensor::Borrow(
      "scales", inputs.scales.data_type(), rt_ns::Shape(inputs.scales.dims().values()),
      raw_data.data() + weight_bytes, inputs.scales.raw_data().size());
  std::optional<Tensor> zero_points;
  if (inputs.zero_points) {
    const auto &zero = *inputs.zero_points;
    zero_points = Tensor::Borrow(
        "zero_points", zero.data_type(), rt_ns::Shape(zero.dims().values()),
        raw_data.data() + weight_bytes + inputs.scales.raw_data().size(), zero.raw_data().size());
  }
  return Compute(a, b, scales, bias, rt, false, zero_points ? &*zero_points : nullptr);
}

Tensor MatMulNBitsKernel::ComputeInt3(const Tensor &a,
                                      const ONNX_LIGHT_NAMESPACE::EncodedValueProto &packed_weights,
                                      const Tensor *bias, rt_ns::RuntimeContext *rt) const {
  if (!packed_weights.has_struct_type()) {
    throw std::invalid_argument("MatMulNBits INT3: expected an inline structured layout.");
  }
  const auto layout = InspectMatMulNBitsInt3(packed_weights, packed_weights.struct_type());
  if (layout.k != attributes_.k || layout.n != attributes_.n || a.data_type != layout.data_type ||
      a.shape.empty() || a.shape.back() != attributes_.k ||
      (bias != nullptr && bias->data_type != a.data_type)) {
    throw std::invalid_argument("MatMulNBits INT3: encoded geometry or data type does not match.");
  }
  if (bias != nullptr) {
    RequireShape(*bias, {attributes_.n}, "bias");
  }
  const auto k = static_cast<std::size_t>(layout.k);
  const auto n = static_cast<std::size_t>(layout.n);
  const auto rows = TensorElementCount(a, "A") / k;
  rt_ns::Shape output_shape = a.shape;
  output_shape.back() = attributes_.n;
  const auto output_bytes = ml_cpu_compute::CheckedByteSize(
      ml_cpu_compute::CheckedMultiply(rows, n, "MatMulNBits INT3", "output count"),
      rt_ns::ElementSize(a.data_type), "MatMulNBits INT3", "output bytes");
  Tensor y = rt != nullptr
                 ? rt->MakeOutputTensor(0, a.data_type, output_shape, output_bytes)
                 : rt_ns::MakeOutputTensor(a.data_type, output_shape, output_bytes, nullptr);
  const auto *weights = reinterpret_cast<const std::uint8_t *>(packed_weights.raw_data().data());
  const auto *zero_points =
      layout.has_zero_points ? weights + layout.weight_bytes + layout.scale_bytes : nullptr;
  ml_cpu_compute::MatMulNBitsEncodedInt3(
      a.bytes(), weights, weights + layout.weight_bytes, zero_points,
      bias == nullptr ? nullptr : bias->bytes(), y.mutable_bytes(),
      static_cast<ml_cpu_compute::DataType>(a.data_type), rows, k, n, tuning_);
  return y;
}

rt_ns::MatMulNBitsInputs MatMulNBitsKernel::ValidateEncodedWeights(
    const ONNX_LIGHT_NAMESPACE::EncodedValueProto &packed_weights,
    const ONNX_LIGHT_NAMESPACE::StructTypeCatalogue &catalogue) const {
  rt_ns::MatMulNBitsInputs inputs = rt_ns::ExportMatMulNBitsInputs(packed_weights, catalogue);
  if (inputs.k != static_cast<std::uint64_t>(attributes_.k) ||
      inputs.n != static_cast<std::uint64_t>(attributes_.n) ||
      inputs.bits != static_cast<std::uint32_t>(attributes_.bits) ||
      inputs.block_size != static_cast<std::uint64_t>(attributes_.block_size)) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: EncodedValueProto geometry does not match the node "
        "attributes.");
  }
  return inputs;
}

Tensor MatMulNBitsKernel::Compute(const Tensor &a, const Tensor &b, const Tensor &scales,
                                  const Tensor *bias, rt_ns::RuntimeContext *rt,
                                  bool allow_prepacking, const Tensor *zero_points) const {
  const auto data_type = static_cast<RuntimeDataType>(a.data_type);
  if ((data_type != RuntimeDataType::FLOAT && data_type != RuntimeDataType::FLOAT16 &&
       data_type != RuntimeDataType::BFLOAT16) ||
      scales.data_type != a.data_type || (bias != nullptr && bias->data_type != a.data_type) ||
      b.data_type != static_cast<std::int32_t>(RuntimeDataType::UINT8)) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: A, scales, bias, and Y must have matching FLOAT, FLOAT16, "
        "or BFLOAT16 types, and B must be UINT8.");
  }
  if (a.shape.empty() || a.shape.back() != attributes_.k) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: A must have positive rank and final dimension K.");
  }
  const std::size_t k = ml_cpu_compute::CheckedDimension(attributes_.k, "MatMulNBits", "K");
  const std::size_t n = ml_cpu_compute::CheckedDimension(attributes_.n, "MatMulNBits", "N");
  const std::size_t block_size =
      ml_cpu_compute::CheckedDimension(attributes_.block_size, "MatMulNBits", "block_size");
  const std::size_t k_blocks =
      ml_cpu_compute::CheckedAdd(k, block_size - 1, "MatMulNBits", "K blocks") / block_size;
  const std::size_t blob_size =
      ml_cpu_compute::CheckedMultiply(block_size, static_cast<std::size_t>(attributes_.bits),
                                      "MatMulNBits", "packed block bits") /
      8;
  const std::size_t rows = TensorElementCount(a, "A") / k;
  RequireShape(
      b, {attributes_.n, static_cast<std::int64_t>(k_blocks), static_cast<std::int64_t>(blob_size)},
      "B");
  const std::size_t expected_scales =
      ml_cpu_compute::CheckedMultiply(n, k_blocks, "MatMulNBits", "scale element count");
  if (zero_points != nullptr) {
    const bool packed = zero_points->data_type == static_cast<std::int32_t>(RuntimeDataType::UINT8);
    if (!packed && zero_points->data_type != a.data_type) {
      throw std::invalid_argument("MatMulNBits: zero_points must be UINT8 or match A's type.");
    }
    const auto per_byte = 8 / static_cast<std::size_t>(attributes_.bits);
    const auto stride = packed ? k_blocks / per_byte + (k_blocks % per_byte != 0) : k_blocks;
    if (!((zero_points->shape.size() == 1 &&
           TensorElementCount(*zero_points, "zero_points") ==
               ml_cpu_compute::CheckedMultiply(n, stride, "MatMulNBits", "zero point count")) ||
          (zero_points->shape.size() == 2 && zero_points->shape[0] == attributes_.n &&
           zero_points->shape[1] == static_cast<std::int64_t>(stride)))) {
      throw std::invalid_argument("MatMulNBits: invalid zero_points shape.");
    }
    allow_prepacking = false;
  }
  if (!((scales.shape.size() == 1 && TensorElementCount(scales, "scales") == expected_scales) ||
        (scales.shape.size() == 2 && scales.shape[0] == attributes_.n &&
         scales.shape[1] == static_cast<std::int64_t>(k_blocks)))) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: scales must have shape [N, ceil(K/block_size)] or be flat.");
  }
  if (bias != nullptr) {
    RequireShape(*bias, {attributes_.n}, "bias");
  }
  rt_ns::Shape output_shape = a.shape;
  output_shape.back() = attributes_.n;
  const std::size_t output_count =
      ml_cpu_compute::CheckedMultiply(rows, n, "MatMulNBits", "output element count");
  const std::size_t output_bytes = ml_cpu_compute::CheckedByteSize(
      output_count, rt_ns::ElementSize(a.data_type), "MatMulNBits", "output byte size");
  Tensor y = rt != nullptr
                 ? rt->MakeOutputTensor(0, a.data_type, output_shape, output_bytes)
                 : rt_ns::MakeOutputTensor(a.data_type, output_shape, output_bytes, nullptr);
  if (allow_prepacking && prepared_int8_ != nullptr && data_type == RuntimeDataType::FLOAT) {
    const rt_ns::RuntimeValue &prepared = prepared_int8_->slot.Get();
    if (prepared.kind != rt_ns::RuntimeValue::Kind::kTensor ||
        prepared.tensor.size_bytes() < prepared_int8_->total_bytes) {
      throw std::runtime_error("onnx_light_cpu::MatMulNBits: prepared INT8 plan is truncated.");
    }
    const std::uint8_t *base = prepared.tensor.bytes();
    const auto workspace_elements =
        ml_cpu_compute::MatMulNBitsInt8WorkspaceElements(rows, k, n, tuning_);
    rt_ns::detail::TemporaryTypedBuffer<double> workspace(
        workspace_elements, rt != nullptr ? rt->execution_allocator() : ctx_.allocator,
        "MatMulNBits INT8 scratch");
    ml_cpu_compute::MatMulNBitsInt8Float32(
        reinterpret_cast<const float *>(a.bytes()), base,
        reinterpret_cast<const std::int32_t *>(base + prepared_int8_->weight_bytes),
        reinterpret_cast<const float *>(base + prepared_int8_->weight_bytes +
                                        prepared_int8_->weight_sum_bytes),
        bias == nullptr ? nullptr : reinterpret_cast<const float *>(bias->bytes()),
        reinterpret_cast<float *>(y.mutable_bytes()), rows, k, n, tuning_,
        {workspace.data(), workspace_elements});
    if (rt != nullptr) {
      rt->RecordKernelUsage(ml_cpu_compute::MatMulNBitsInt8Implementation());
      if (rows <= 4 && rows != 0 && n != 0) {
        rt->RecordKernelUsage("int8_gemv");
      }
    }
    return y;
  }
  const std::uint8_t *prepared_weights = nullptr;
  const std::int32_t *prepared_weight_sums = nullptr;
  const float *prepared_scales = nullptr;
  std::int64_t prepared_max_participants = tuning_.max_participants;
  std::unique_ptr<const PreparedInt4Plan> invocation_plan;
  if (allow_prepacking && prepared_int4_ != nullptr) {
    const rt_ns::RuntimeValue &prepared = prepared_int4_->slot.Get();
    if (prepared.kind != rt_ns::RuntimeValue::Kind::kTensor ||
        prepared.tensor.size_bytes() < prepared_int4_->total_bytes) {
      throw std::runtime_error("onnx_light_cpu::MatMulNBits: prepared INT4 plan is truncated.");
    }
    const std::uint8_t *base = prepared.tensor.bytes();
    prepared_weights = base;
    prepared_weight_sums =
        reinterpret_cast<const std::int32_t *>(base + prepared_int4_->weight_bytes);
    prepared_scales = reinterpret_cast<const float *>(base + prepared_int4_->weight_bytes +
                                                      prepared_int4_->weight_sum_bytes);
    prepared_max_participants = prepared_int4_->max_participants;
  }
  if (allow_prepacking && attributes_.block_size == 32 && attributes_.bits == 4 &&
      attributes_.accuracy_level == 4 && ml_cpu_compute::MatMulNBitsAccuracy4Float32Available() &&
      (data_type == RuntimeDataType::FLOAT || data_type == RuntimeDataType::FLOAT16 ||
       data_type == RuntimeDataType::BFLOAT16) &&
      n % 16 == 0 && k % 32 == 0) {
    if (prepared_weights == nullptr) {
      invocation_plan = std::make_unique<PreparedInt4Plan>(b, scales, attributes_, tuning_);
      prepared_weights = invocation_plan->vnni_weights.data();
      prepared_weight_sums = invocation_plan->vnni_weight_sums.data();
      prepared_scales = invocation_plan->vnni_scales.data();
      prepared_max_participants = invocation_plan->max_participants;
    }
  }
  if (prepared_weights != nullptr) {
    const auto run_prepared = [&](const float *input, const float *float_bias, float *output) {
      if (UseInt4DepthPairs(attributes_)) {
        if (rt != nullptr) {
          rt->RecordKernelUsage(rows == 1 ? "int4_avx2_depth_pairs_gemv" : "int4_avx2_depth_pairs");
        }
        ml_cpu_compute::MatMulNBitsAccuracy4DepthPairs(input, prepared_weights, prepared_scales,
                                                       float_bias, output, rows, k, n,
                                                       prepared_max_participants);
      } else {
        ml_cpu_compute::MatMulNBitsAccuracy4Float32(input, prepared_weights, prepared_weight_sums,
                                                    prepared_scales, float_bias, output, rows, k, n,
                                                    prepared_max_participants);
      }
    };
    if (data_type == RuntimeDataType::FLOAT16 || data_type == RuntimeDataType::BFLOAT16) {
      struct HalfScratch {
        std::vector<float> a;
        std::vector<float> bias;
        std::vector<float> y;
      };
      thread_local HalfScratch scratch;
      scratch.a.resize(rows * k);
      scratch.y.resize(output_count);
      const auto *half_a = reinterpret_cast<const std::uint16_t *>(a.bytes());
      if (data_type == RuntimeDataType::FLOAT16) {
        ml_cpu_compute::detail::ConvertFloat16ToFloat32(half_a, scratch.a.data(), scratch.a.size());
      } else {
        ml_cpu_compute::detail::ConvertBFloat16ToFloat32(half_a, scratch.a.data(),
                                                         scratch.a.size());
      }
      const float *float_bias = nullptr;
      if (bias != nullptr) {
        scratch.bias.resize(n);
        const auto *half_bias = reinterpret_cast<const std::uint16_t *>(bias->bytes());
        if (data_type == RuntimeDataType::FLOAT16) {
          ml_cpu_compute::detail::ConvertFloat16ToFloat32(half_bias, scratch.bias.data(), n);
        } else {
          ml_cpu_compute::detail::ConvertBFloat16ToFloat32(half_bias, scratch.bias.data(), n);
        }
        float_bias = scratch.bias.data();
      }
      run_prepared(scratch.a.data(), float_bias, scratch.y.data());
      auto *half_y = reinterpret_cast<std::uint16_t *>(y.mutable_bytes());
      if (data_type == RuntimeDataType::FLOAT16) {
        ml_cpu_compute::detail::ConvertFloat32ToFloat16(scratch.y.data(), half_y, output_count);
      } else {
        ml_cpu_compute::detail::ConvertFloat32ToBFloat16(scratch.y.data(), half_y, output_count);
      }
      return y;
    }
    run_prepared(reinterpret_cast<const float *>(a.bytes()),
                 bias == nullptr ? nullptr : reinterpret_cast<const float *>(bias->bytes()),
                 reinterpret_cast<float *>(y.mutable_bytes()));
    return y;
  }
  ml_cpu_compute::MatMulNBits(
      a.bytes(), b.bytes(), scales.bytes(), bias == nullptr ? nullptr : bias->bytes(),
      y.mutable_bytes(), static_cast<ml_cpu_compute::DataType>(a.data_type), rows, k, n,
      static_cast<std::size_t>(attributes_.bits), block_size, tuning_,
      zero_points == nullptr ? nullptr : zero_points->bytes(),
      zero_points == nullptr ||
          zero_points->data_type == static_cast<std::int32_t>(RuntimeDataType::UINT8),
      attributes_.accuracy_level);
  return y;
}

void MatMulNBitsKernel::Run(rt_ns::RuntimeContext &rt) {
  const RuntimeExecutionScope execution_scope(&rt);
  rt.RecordKernelUsage(kName);
  const auto &node = *node_;
  if (node.input_size() < 2 || node.input_size() > 6) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: expected A, B, optional scales, and optional input slots.");
  }
  rt_ns::RequireOutputCount(node, 1);
  if (node.input_size() > 4 && !node.input(4).empty()) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: g_idx is not supported by the foundation "
        "kernel.");
  }
  const Tensor *bias = rt_ns::GetOptionalInput(node, 5, rt.tensors());
  const auto encoded = rt.values().find(node.input(1));
  if (encoded != rt.values().end()) {
    if (encoded->second.kind != rt_ns::RuntimeValue::Kind::kEncoded) {
      throw std::invalid_argument(
          "onnx_light_cpu::MatMulNBits: B must be a Tensor or EncodedValueProto.");
    }
    if ((node.input_size() > 2 && !node.input(2).empty()) ||
        (node.input_size() > 3 && !node.input(3).empty())) {
      throw std::invalid_argument(
          "onnx_light_cpu::MatMulNBits: scales and zero_points must be omitted when B is encoded.");
    }
    if (encoded->second.Encoded().has_parameter_ref()) {
      throw std::invalid_argument(
          "onnx_light_cpu::MatMulNBits: shared EncodedValueProto parameters are not supported.");
    }
    if (prepared_encoded_ != nullptr) {
      rt_ns::SetOutput(
          node, 0,
          Compute(rt_ns::GetInput(node, 0, rt), prepared_encoded_->weights,
                  prepared_encoded_->scales, bias, &rt, false,
                  prepared_encoded_->zero_points ? &*prepared_encoded_->zero_points : nullptr),
          rt);
      return;
    }
    rt_ns::SetOutput(node, 0,
                     (*this)(rt_ns::GetInput(node, 0, rt), encoded->second.Encoded(), bias,
                             rt.struct_type_catalogue(), &rt),
                     rt);
    return;
  }
  if (attributes_.bits == 3) {
    throw std::invalid_argument("MatMulNBits INT3: B must be an EncodedValueProto.");
  }
  if (node.input_size() < 3 || node.input(2).empty()) {
    throw std::invalid_argument(
        "onnx_light_cpu::MatMulNBits: scales are required when B is a Tensor.");
  }
  rt_ns::SetOutput(node, 0,
                   (*this)(rt_ns::GetInput(node, 0, rt), rt_ns::GetInput(node, 1, rt),
                           rt_ns::GetInput(node, 2, rt), bias, &rt,
                           rt_ns::GetOptionalInput(node, 3, rt.tensors())),
                   rt);
}

void RegisterMatMulNBitsKernel() {
  MatMulNBitsKernel::RegisterTuningSchemas();
  rt_ns::NodeKernelFn factory = [](const ONNX_LIGHT_NAMESPACE::NodeProto &node,
                                   rt_ns::RuntimeContext &,
                                   const rt_ns::KernelContext &kernel_context) {
    return std::make_unique<MatMulNBitsKernel>(node, kernel_context);
  };
  KernelRegistration info;
  info.domain = kMicrosoftDomain;
  info.op_type = "MatMulNBits";
  info.device = sym_ns::Device::kCPU;
  info.kernel_name = MatMulNBitsKernel::kName;
  info.types = {RuntimeDataType::FLOAT, RuntimeDataType::FLOAT16, RuntimeDataType::BFLOAT16};
  info.since_version = 1;
  info.until_version = 1;
  RegisterKernel(std::move(info), std::move(factory));
}

} // namespace onnx_light_cpu
