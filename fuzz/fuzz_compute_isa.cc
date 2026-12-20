// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Structured libFuzzer harness for the per-ISA ml_cpu_compute routines.
//
// Registered kernels dispatch to the best instruction set of the host only.
// This harness calls every scalar, SSE, AVX, AVX2 and AVX-512 entry point the
// host supports on the same input, with element counts that are not multiples
// of the vector width and with unaligned input and output buffers. Each result
// is compared with the onnx-light built-in kernel, and the bytes around the
// output are checked for stray writes.

#include "fuzz_common.h"

#include "ml_cpu_compute/math/math.h"
#include "ml_cpu_compute/simd_level.h"
#include "ml_cpu_compute/tensor/cast.h"

#if defined(ML_CPU_COMPUTE_HAVE_SSSE3)
#include "ml_cpu_compute/math/ssse3/abs_ssse3.h"
#endif

#include <array>

namespace ml_cpu_compute {
void FuzzExpFloat32Scalar(const float *, float *, std::size_t);
void FuzzLogFloat32Scalar(const float *, float *, std::size_t);
void FuzzAbsFloat32Scalar(const float *, float *, std::size_t);
void FuzzAbsInt8Scalar(const int8_t *, int8_t *, std::size_t);
void FuzzAbsInt16Scalar(const int16_t *, int16_t *, std::size_t);
#ifdef ML_CPU_COMPUTE_X86
void ExpFloat32_SSE2(const float *, float *, std::size_t);
void LogFloat32_SSE2(const float *, float *, std::size_t);
void FuzzAbsFloat32SSE2(const float *, float *, std::size_t);
void FuzzAbsInt8SSE2(const int8_t *, int8_t *, std::size_t);
void FuzzAbsInt16SSE2(const int16_t *, int16_t *, std::size_t);
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX
void AbsFloat32_AVX(const float *, float *, std::size_t);
void AbsFloat32_AVXStreaming(const float *, float *, std::size_t);
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
void ExpFloat32_AVX2(const float *, float *, std::size_t);
void LogFloat32_AVX2(const float *, float *, std::size_t);
void AbsInt8_AVX2(const int8_t *, int8_t *, std::size_t);
void AbsInt16_AVX2(const int16_t *, int16_t *, std::size_t);
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512BW
void AbsInt8_AVX512(const int8_t *, int8_t *, std::size_t);
void AbsInt16_AVX512(const int16_t *, int16_t *, std::size_t);
#endif
} // namespace ml_cpu_compute

namespace {

using namespace onnx_light_cpu_fuzz;
namespace mcc = ml_cpu_compute;

constexpr uint8_t kGuard = 0xa5;
constexpr std::size_t kGuardBytes = 64;

bool HasAvx2Fma() {
  return mcc::DetectSimdLevel() >= mcc::SimdLevel::kAVX2 && mcc::CpuSupportsFma();
}

bool HasAvx512() { return mcc::DetectSimdLevel() >= mcc::SimdLevel::kAVX512; }

template <typename T> struct Variant {
  const char *name;
  void (*fn)(const T *, T *, std::size_t);
  bool available;
};

/// Element count biased towards vector-width boundaries and their tails.
std::size_t RandomCount(Reader &reader) {
  const uint8_t selector = reader.Byte();
  if (selector < 64) {
    return selector % 20;
  }
  if (selector < 192) {
    const std::size_t width = std::size_t{4} << (selector % 4); // 4, 8, 16, 32
    const std::size_t blocks = 1 + reader.Byte() % 6;
    return blocks * width + reader.Byte() % 3 - 1;
  }
  return reader.Range(0, 600);
}

/// Runs ``fn`` on an exactly sized input copy placed at ``input_offset``
/// elements and an output placed at ``output_offset`` elements between guard
/// bytes. Returns the output elements.
template <typename In, typename Out, typename Fn>
std::vector<Out> RunGuarded(const Case &c, const char *variant, const std::vector<In> &values,
                            std::size_t input_offset, std::size_t output_offset, Fn &&fn) {
  const std::size_t count = values.size();
  std::vector<In> input(input_offset + count);
  std::copy(values.begin(), values.end(), input.begin() + input_offset);
  const std::size_t output_bytes = count * sizeof(Out);
  const std::size_t prefix = output_offset * sizeof(Out) + kGuardBytes;
  std::vector<uint8_t> storage(prefix + output_bytes + kGuardBytes, kGuard);
  fn(input.data() + input_offset, reinterpret_cast<Out *>(storage.data() + prefix), count);
  for (std::size_t i = 0; i < storage.size(); ++i) {
    if ((i < prefix || i >= prefix + output_bytes) && storage[i] != kGuard) {
      Fail(c, std::string(variant) + " wrote outside its output at byte offset " +
                  std::to_string(static_cast<long long>(i) - static_cast<long long>(prefix)));
    }
  }
  std::vector<Out> output(count);
  if (output_bytes != 0) {
    std::memcpy(output.data(), storage.data() + prefix, output_bytes);
  }
  return output;
}

template <typename T>
void CompareVariant(const Case &c, const char *variant, const std::vector<T> &actual,
                    const Tensor &expected, DataType type) {
  if (static_cast<int64_t>(actual.size()) != expected.element_count()) {
    Fail(c, std::string(variant) + ": element count differs");
  }
  std::vector<uint8_t> bytes(actual.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), actual.data(), bytes.size());
  }
  Tensor wrapped("actual", static_cast<int32_t>(type), expected.shape, std::move(bytes));
  Outcome a, e;
  a.outputs.push_back(std::move(wrapped));
  e.outputs.push_back(expected);
  Case labelled = c;
  labelled.node.set_name(variant);
  CompareOutputs(labelled, a, e);
}

Case UnaryCase(const std::string &op, DataType type, std::vector<uint8_t> bytes, std::size_t count,
               Tolerance tolerance) {
  Case c;
  c.node.set_op_type(op);
  c.node.add_input("x");
  c.node.add_output("y");
  c.opset = 13;
  c.tolerance = tolerance;
  c.inputs.emplace_back("x",
                        Tensor("x", static_cast<int32_t>(type),
                               rt::Shape(Dims{static_cast<int64_t>(count)}), std::move(bytes)));
  return c;
}

Tensor Reference(const Case &c) {
  Outcome expected = Execute(c, false);
  if (!expected.ok) {
    Fail(c, "onnx-light rejected a valid input: " + expected.error);
  }
  return expected.outputs.front();
}

bool TryReference(const Case &c, Tensor &output) {
  Outcome expected = Execute(c, false);
  if (expected.ok) {
    output = std::move(expected.outputs.front());
  }
  return expected.ok;
}

void FuzzFloatUnary(Reader &reader, const std::string &op, double lo, double hi,
                    const std::vector<Variant<float>> &variants) {
  const std::size_t count = RandomCount(reader);
  const std::size_t input_offset = reader.Byte() % 16;
  const std::size_t output_offset = reader.Byte() % 16;
  std::vector<float> values(count);
  const ValueSpec spec{lo, hi, false, true};
  for (float &value : values) {
    value = static_cast<float>(FloatValue(reader, spec));
  }
  std::vector<uint8_t> bytes(count * sizeof(float));
  if (count != 0) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  const Case c = UnaryCase(op, DataType::FLOAT, std::move(bytes), count,
                           op == "Abs" ? Tolerance{0, 0, true} : Tolerance{1.0e-5, 1.0e-6});
  const Tensor expected = Reference(c);
  for (const auto &variant : variants) {
    if (!variant.available) {
      continue;
    }
    const auto actual =
        RunGuarded<float, float>(c, variant.name, values, input_offset, output_offset, variant.fn);
    CompareVariant(c, variant.name, actual, expected, DataType::FLOAT);
  }
}

template <typename T>
void FuzzIntegerAbs(Reader &reader, DataType type, const std::vector<Variant<T>> &variants) {
  const std::size_t count = RandomCount(reader);
  const std::size_t input_offset = reader.Byte() % 64;
  const std::size_t output_offset = reader.Byte() % 64;
  Tensor tensor = MakeTensor(reader, "x", type, Dims{static_cast<int64_t>(count)});
  std::vector<T> values(count);
  if (count != 0) {
    std::memcpy(values.data(), tensor.bytes(), count * sizeof(T));
  }
  const Case c = UnaryCase("Abs", type,
                           std::vector<uint8_t>(tensor.bytes(), tensor.bytes() + count * sizeof(T)),
                           count, Tolerance{0, 0, true});
  const Tensor expected = Reference(c);
  for (const auto &variant : variants) {
    if (variant.available) {
      const auto actual =
          RunGuarded<T, T>(c, variant.name, values, input_offset, output_offset, variant.fn);
      CompareVariant(c, variant.name, actual, expected, type);
    }
  }
}

constexpr std::array<DataType, 13> kCastTypes = {
    DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16, DataType::INT8,
    DataType::UINT8, DataType::INT16,  DataType::UINT16,  DataType::INT32,    DataType::UINT32,
    DataType::INT64, DataType::UINT64, DataType::BOOL};

void FuzzCast(Reader &reader) {
  const DataType from = kCastTypes[reader.Byte() % kCastTypes.size()];
  const DataType to = kCastTypes[reader.Byte() % kCastTypes.size()];
  const std::size_t count = RandomCount(reader);
  const std::size_t input_offset = reader.Byte() % 16;
  const std::size_t output_offset = reader.Byte() % 16;
  ValueSpec spec{-1.0e5, 1.0e5, false, true};
  if (!IsFloating(to) && to != DataType::BOOL) {
    // Out-of-range float-to-integer conversions are implementation defined.
    spec.specials = false;
    const double bound = 0.98 * (to == DataType::INT8    ? 127.0
                                 : to == DataType::UINT8 ? 255.0
                                 : to == DataType::INT16 ? 32767.0
                                                         : 6.0e4);
    spec.lo = IsUnsignedInteger(to) ? 0.0 : -bound;
    spec.hi = bound;
  }
  const Tensor input = MakeTensor(reader, "x", from, Dims{static_cast<int64_t>(count)}, spec);
  Case c;
  c.node.set_op_type("Cast");
  c.node.add_input("x");
  c.node.add_output("y");
  AddInt(c.node, "to", static_cast<int64_t>(to));
  c.opset = 19;
  c.tolerance = CastTolerance(from, to);
  c.inputs.emplace_back("x", input);
  Tensor expected;
  if (!TryReference(c, expected)) {
    return; // Conversion not supported by onnx-light, e.g. to UINT64.
  }

  const std::size_t in_width = ElementBytes(from);
  const std::size_t out_width = ElementBytes(to);
  const std::vector<uint8_t> values(input.bytes(), input.bytes() + count * in_width);
  for (mcc::SimdLevel level : {mcc::SimdLevel::kNone, mcc::SimdLevel::kSSE2, mcc::SimdLevel::kAVX,
                               mcc::SimdLevel::kAVX2, mcc::SimdLevel::kAVX512}) {
    const std::string name = std::string("CastConvert@") + std::to_string(static_cast<int>(level)) +
                             ":" +
                             mcc::CastConversionPath(static_cast<mcc::DataType>(from),
                                                     static_cast<mcc::DataType>(to), count, level);
    // Byte buffers keep arbitrary offsets in units of the element width.
    std::vector<uint8_t> source(input_offset * in_width + values.size());
    std::copy(values.begin(), values.end(), source.begin() + input_offset * in_width);
    const std::size_t prefix = output_offset * out_width + kGuardBytes;
    std::vector<uint8_t> storage(prefix + count * out_width + kGuardBytes, kGuard);
    mcc::CastConvert(source.data() + input_offset * in_width, static_cast<mcc::DataType>(from),
                     storage.data() + prefix, static_cast<mcc::DataType>(to), count, level);
    for (std::size_t i = 0; i < storage.size(); ++i) {
      if ((i < prefix || i >= prefix + count * out_width) && storage[i] != kGuard) {
        Fail(c, name + " wrote outside its output");
      }
    }
    Tensor actual("y", static_cast<int32_t>(to), expected.shape,
                  std::vector<uint8_t>(
                      storage.begin() + static_cast<std::ptrdiff_t>(prefix),
                      storage.begin() + static_cast<std::ptrdiff_t>(prefix + count * out_width)));
    Outcome a, e;
    a.outputs.push_back(std::move(actual));
    e.outputs.push_back(expected);
    Case labelled = c;
    labelled.node.set_name(name);
    CompareOutputs(labelled, a, e);
  }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, std::size_t size) {
  if (size == 0) {
    return 0;
  }
  ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
  Reader reader(data + 1, size - 1);
  [[maybe_unused]] const auto level = mcc::DetectSimdLevel();
  [[maybe_unused]] const bool avx2 = HasAvx2Fma();
  [[maybe_unused]] const bool avx512 = HasAvx512();
  switch (data[0] % 8) {
  case 0:
    FuzzFloatUnary(reader, "Exp", -100.0, 100.0,
                   {
                       {"ExpFloat32", mcc::ExpFloat32, true},
                       {"ExpFloat32_Scalar", mcc::FuzzExpFloat32Scalar, true},
#ifdef ML_CPU_COMPUTE_X86
                       {"ExpFloat32_SSE2", mcc::ExpFloat32_SSE2, level >= mcc::SimdLevel::kSSE2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
                       {"ExpFloat32_AVX2", mcc::ExpFloat32_AVX2, level >= mcc::SimdLevel::kAVX2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
                       {"ExpFloat32_AVX2_FMA", mcc::ExpFloat32_AVX2_FMA, avx2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                       {"ExpFloat32_AVX512", mcc::ExpFloat32_AVX512, avx512},
#endif
                   });
    break;
  case 1:
    FuzzFloatUnary(reader, "Log", -1.0, 1.0e6,
                   {
                       {"LogFloat32", mcc::LogFloat32, true},
                       {"LogFloat32_Scalar", mcc::FuzzLogFloat32Scalar, true},
#ifdef ML_CPU_COMPUTE_X86
                       {"LogFloat32_SSE2", mcc::LogFloat32_SSE2, level >= mcc::SimdLevel::kSSE2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
                       {"LogFloat32_AVX2", mcc::LogFloat32_AVX2, level >= mcc::SimdLevel::kAVX2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
                       {"LogFloat32_AVX2_FMA", mcc::LogFloat32_AVX2_FMA, avx2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                       {"LogFloat32_AVX512", mcc::LogFloat32_AVX512, avx512},
#endif
                   });
    break;
  case 2:
    FuzzFloatUnary(reader, "Tanh", -12.0, 12.0,
                   {
                       {"TanhFloat32", mcc::TanhFloat32, true},
                       {"TanhFloat32_Scalar", mcc::TanhFloat32_Scalar, true},
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
                       {"TanhFloat32_AVX2_FMA", mcc::TanhFloat32_AVX2_FMA, avx2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                       {"TanhFloat32_AVX512", mcc::TanhFloat32_AVX512, avx512},
#endif
                   });
    break;
  case 3:
    FuzzFloatUnary(reader, "Sigmoid", -100.0, 100.0,
                   {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2_FMA
                       {"SigmoidFloat32_AVX2_FMA", mcc::SigmoidFloat32_AVX2_FMA, avx2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                       {"SigmoidFloat32_AVX512", mcc::SigmoidFloat32_AVX512, avx512},
#endif
                   });
    break;
  case 4:
    FuzzFloatUnary(reader, "Abs", -1.0e4, 1.0e4,
                   {
                       {"AbsFloat32", mcc::AbsFloat32, true},
                       {"AbsFloat32_Scalar", mcc::FuzzAbsFloat32Scalar, true},
#ifdef ML_CPU_COMPUTE_X86
                       {"AbsFloat32_SSE2", mcc::FuzzAbsFloat32SSE2, level >= mcc::SimdLevel::kSSE2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX
                       {"AbsFloat32_AVX", mcc::AbsFloat32_AVX, level >= mcc::SimdLevel::kAVX},
                       {"AbsFloat32_AVXStreaming", mcc::AbsFloat32_AVXStreaming,
                        level >= mcc::SimdLevel::kAVX},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512
                       {"AbsFloat32_AVX512", mcc::AbsFloat32_AVX512, avx512},
                       {"AbsFloat32_AVX512Streaming", mcc::AbsFloat32_AVX512Streaming, avx512},
#endif
                   });
    break;
  case 5:
    FuzzIntegerAbs<int8_t>(
        reader, DataType::INT8,
        {
            {"AbsInt8", mcc::AbsInt8, true},
            {"AbsInt8_Scalar", mcc::FuzzAbsInt8Scalar, true},
#ifdef ML_CPU_COMPUTE_X86
            {"AbsInt8_SSE2", mcc::FuzzAbsInt8SSE2, level >= mcc::SimdLevel::kSSE2},
#endif
#if defined(ML_CPU_COMPUTE_HAVE_SSSE3)
            {"AbsInt8_SSSE3", mcc::AbsInt8_SSSE3, mcc::CpuSupportsSsse3()},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
            {"AbsInt8_AVX2", mcc::AbsInt8_AVX2, level >= mcc::SimdLevel::kAVX2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512BW
            {"AbsInt8_AVX512", mcc::AbsInt8_AVX512, avx512 && mcc::CpuSupportsAvx512BW()},
#endif
        });
    break;
  case 6:
    FuzzIntegerAbs<int16_t>(
        reader, DataType::INT16,
        {
            {"AbsInt16", mcc::AbsInt16, true},
            {"AbsInt16_Scalar", mcc::FuzzAbsInt16Scalar, true},
#ifdef ML_CPU_COMPUTE_X86
            {"AbsInt16_SSE2", mcc::FuzzAbsInt16SSE2, level >= mcc::SimdLevel::kSSE2},
#endif
#if defined(ML_CPU_COMPUTE_HAVE_SSSE3)
            {"AbsInt16_SSSE3", mcc::AbsInt16_SSSE3, mcc::CpuSupportsSsse3()},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
            {"AbsInt16_AVX2", mcc::AbsInt16_AVX2, level >= mcc::SimdLevel::kAVX2},
#endif
#ifdef ML_CPU_COMPUTE_HAVE_AVX512BW
            {"AbsInt16_AVX512", mcc::AbsInt16_AVX512, avx512 && mcc::CpuSupportsAvx512BW()},
#endif
        });
    break;
  default:
    FuzzCast(reader);
    break;
  }
  return 0;
}
