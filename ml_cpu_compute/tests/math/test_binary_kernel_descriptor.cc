// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/binary/binary_arithmetic.h"
#include "ml_cpu_compute/math/binary/binary_comparison.h"
#include "ml_cpu_compute/math/binary/binary_descriptor.h"
#include "ml_cpu_compute/math/binary/binary_manifest.h"
#include "ml_cpu_compute/math/half_conversion.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using BinaryDataType = ml_cpu_compute::DataType;
using ml_cpu_compute::BinaryComparisonKind;
using ml_cpu_compute::BinaryOperationDescriptor;
using ml_cpu_compute::BinaryOperator;
using ml_cpu_compute::GetBinaryManifest;
using ml_cpu_compute::GetBinaryManifestEntry;

bool ExpectedComparison(float left, float right, ml_cpu_compute::BinaryComparisonKind kind) {
  switch (kind) {
  case ml_cpu_compute::BinaryComparisonKind::kEqual:
    return left == right;
  case ml_cpu_compute::BinaryComparisonKind::kGreater:
    return left > right;
  case ml_cpu_compute::BinaryComparisonKind::kGreaterOrEqual:
    return left >= right;
  case ml_cpu_compute::BinaryComparisonKind::kLess:
    return left < right;
  case ml_cpu_compute::BinaryComparisonKind::kLessOrEqual:
    return left <= right;
  }
  return false;
}

TEST(BinaryManifest, CoversRoadmapScopeExactlyOnce) {
  const auto manifest = ml_cpu_compute::GetBinaryManifest();
  ASSERT_EQ(manifest.size(), 19u);
  std::vector<std::string> names;
  for (const auto &entry : manifest) {
    EXPECT_FALSE(entry.op_type.empty());
    EXPECT_GT(entry.since_version, 0);
    EXPECT_GT(entry.minimum_version, 0);
    EXPECT_LE(entry.minimum_version, entry.since_version);
    EXPECT_FALSE(entry.signatures.empty());
    names.emplace_back(entry.op_type);
  }
  std::sort(names.begin(), names.end());
  EXPECT_EQ(std::unique(names.begin(), names.end()), names.end());
  EXPECT_EQ(ml_cpu_compute::GetBinaryManifestEntry("Add").op, ml_cpu_compute::BinaryOperator::kAdd);
  EXPECT_EQ(ml_cpu_compute::GetBinaryManifestEntry("PRelu").op,
            ml_cpu_compute::BinaryOperator::kPRelu);
}

TEST(BinaryOperationDescriptor, ValidatesOpsetAndAttributes) {
  EXPECT_THROW((ml_cpu_compute::BinaryOperationDescriptor{"Add", 6, {}}), std::invalid_argument);
  EXPECT_NO_THROW((ml_cpu_compute::BinaryOperationDescriptor{"Add", 7, {}}));
  EXPECT_NO_THROW((ml_cpu_compute::BinaryOperationDescriptor{"Pow", 14, {}}));
  EXPECT_NO_THROW((ml_cpu_compute::BinaryOperationDescriptor{"GreaterOrEqual", 13, {}}));
  EXPECT_THROW((ml_cpu_compute::BinaryOperationDescriptor{"Equal", 7, {}}.ResolveOutputType(
                   BinaryDataType::STRING, BinaryDataType::STRING)),
               std::invalid_argument);
  EXPECT_EQ(ml_cpu_compute::BinaryOperationDescriptor("Equal", 19, {})
                .ResolveOutputType(BinaryDataType::STRING, BinaryDataType::STRING),
            BinaryDataType::BOOL);

  ml_cpu_compute::BinaryOperationDescriptor::Attributes invalid_mod;
  invalid_mod.mod_fmod = 2;
  EXPECT_THROW((ml_cpu_compute::BinaryOperationDescriptor{"Mod", 13, invalid_mod}),
               std::invalid_argument);

  ml_cpu_compute::BinaryOperationDescriptor::Attributes right_shift;
  right_shift.bitshift_direction =
      ml_cpu_compute::BinaryOperationDescriptor::Attributes::BitShiftDirection::kRight;
  EXPECT_NO_THROW((ml_cpu_compute::BinaryOperationDescriptor{"BitShift", 11, right_shift}));
}

TEST(BinaryOperationDescriptor, FiltersAndResolvesSupportedTypeSignatures) {
  ml_cpu_compute::BinaryOperationDescriptor::Attributes mod_int;
  mod_int.mod_fmod = 0;
  const ml_cpu_compute::BinaryOperationDescriptor int_mod("Mod", 13, mod_int);
  EXPECT_EQ(int_mod.ResolveOutputType(BinaryDataType::INT32, BinaryDataType::INT32),
            BinaryDataType::INT32);
  EXPECT_THROW((int_mod.ResolveOutputType(BinaryDataType::FLOAT, BinaryDataType::FLOAT)),
               std::invalid_argument);

  ml_cpu_compute::BinaryOperationDescriptor::Attributes mod_float;
  mod_float.mod_fmod = 1;
  const ml_cpu_compute::BinaryOperationDescriptor float_mod("Mod", 13, mod_float);
  EXPECT_EQ(float_mod.ResolveOutputType(BinaryDataType::FLOAT, BinaryDataType::FLOAT),
            BinaryDataType::FLOAT);

  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  EXPECT_EQ(pow.ResolveOutputType(BinaryDataType::FLOAT, BinaryDataType::FLOAT),
            BinaryDataType::FLOAT);
  EXPECT_EQ(
      pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::FLOAT16, BinaryDataType::FLOAT16)
          .output_size,
      2u);
  EXPECT_EQ(pow.ResolveOutputType(BinaryDataType::FLOAT, BinaryDataType::INT64),
            BinaryDataType::FLOAT);
  EXPECT_EQ(pow.ResolveOutputType(BinaryDataType::BFLOAT16, BinaryDataType::UINT32),
            BinaryDataType::BFLOAT16);
  EXPECT_EQ(pow.ResolveOutputType(BinaryDataType::INT64, BinaryDataType::UINT32),
            BinaryDataType::INT64);
  EXPECT_THROW((pow.ResolveOutputType(BinaryDataType::INT64, BinaryDataType::FLOAT16)),
               std::invalid_argument);

  const ml_cpu_compute::BinaryOperationDescriptor prelu("PRelu", 16, {});
  EXPECT_THROW((prelu.ResolveOutputType(BinaryDataType::UINT16, BinaryDataType::UINT16)),
               std::invalid_argument);
}

TEST(BinaryOperationDescriptor, AssignsStableDistinctCacheIdentities) {
  const ml_cpu_compute::BinaryOperationDescriptor first("Add", 14, {});
  const ml_cpu_compute::BinaryOperationDescriptor second("Add", 14, {});
  EXPECT_NE(first.cache_identity(), 0u);
  EXPECT_NE(second.cache_identity(), 0u);
  EXPECT_NE(first.cache_identity(), second.cache_identity());
}

TEST(BinaryOperationDescriptor, ResolvesFloat32ArithmeticDispatchOncePerAdapter) {
  using BulkFunctions = const ml_cpu_compute::BinaryArithmeticBulkFunctions &(*)();
  const std::array<std::pair<std::string_view, BulkFunctions>, 5> operations{{
      {"Add", &ml_cpu_compute::BinaryAddFloat32BulkFunctions},
      {"Sub", &ml_cpu_compute::BinarySubFloat32BulkFunctions},
      {"Mul", &ml_cpu_compute::BinaryMulFloat32BulkFunctions},
      {"Div", &ml_cpu_compute::BinaryDivFloat32BulkFunctions},
      {"PRelu", &ml_cpu_compute::BinaryPReluFloat32BulkFunctions},
  }};
  for (const auto &[op_type, resolve] : operations) {
    const ml_cpu_compute::BinaryOperationDescriptor descriptor(std::string(op_type),
                                                               op_type == "PRelu" ? 16 : 14, {});
    const auto &adapter = descriptor.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT,
                                                    BinaryDataType::FLOAT);
    const auto &functions = resolve();
    EXPECT_EQ(adapter.bulk_contiguous, functions.contiguous) << op_type;
    EXPECT_EQ(adapter.bulk_left_scalar, functions.left_scalar) << op_type;
    EXPECT_EQ(adapter.bulk_right_scalar, functions.right_scalar) << op_type;
  }
}

TEST(BinaryOperationDescriptor, BFloat16ArithmeticCoversBroadcastsTailsAndAliasing) {
  const std::array<float, 11> values = {-std::numeric_limits<float>::infinity(),
                                        -7.0f,
                                        -1.0f,
                                        -0.0f,
                                        0.0f,
                                        0.25f,
                                        2.0f,
                                        std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(),
                                        -0.125f,
                                        4.0f};
  const auto encode = ml_cpu_compute::detail::FloatToBFloat16Bits;
  const auto decode = ml_cpu_compute::detail::Bfloat16BitsToFloat;
  const auto expect_equal = [&](std::uint16_t actual, std::uint16_t expected) {
    if (std::isnan(decode(expected))) {
      EXPECT_TRUE(std::isnan(decode(actual)));
    } else {
      EXPECT_EQ(actual, expected);
    }
  };

  for (const std::string op_type : {"Add", "Sub", "Mul"}) {
    const ml_cpu_compute::BinaryOperationDescriptor descriptor(op_type, 14, {});
    const auto &adapter = descriptor.ResolveAdapter(
        BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16);
    const auto compute = [&](std::uint16_t left, std::uint16_t right) {
      const float a = decode(left);
      const float b = decode(right);
      return encode(op_type == "Add" ? a + b : op_type == "Sub" ? a - b : a * b);
    };
    for (const std::size_t count : {0u, 1u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u}) {
      SCOPED_TRACE(::testing::Message() << op_type << " count=" << count);
      std::vector<std::uint16_t> left(count), right(count), output(count);
      for (std::size_t index = 0; index < count; ++index) {
        left[index] = encode(values[index % values.size()]);
        right[index] = encode(values[(index + 3) % values.size()]);
      }

      adapter.bulk_contiguous(left.data(), right.data(), output.data(), count);
      for (std::size_t index = 0; index < count; ++index) {
        expect_equal(output[index], compute(left[index], right[index]));
      }
      auto aliased = left;
      adapter.bulk_contiguous(aliased.data(), right.data(), aliased.data(), count);
      for (std::size_t index = 0; index < count; ++index) {
        expect_equal(aliased[index], compute(left[index], right[index]));
      }
      aliased = right;
      adapter.bulk_contiguous(left.data(), aliased.data(), aliased.data(), count);
      for (std::size_t index = 0; index < count; ++index) {
        expect_equal(aliased[index], compute(left[index], right[index]));
      }

      if (count != 0) {
        const std::uint16_t left_scalar = encode(-2.0f);
        adapter.bulk_left_scalar(&left_scalar, right.data(), output.data(), count);
        for (std::size_t index = 0; index < count; ++index) {
          expect_equal(output[index], compute(left_scalar, right[index]));
        }
        const std::uint16_t right_scalar = encode(0.25f);
        adapter.bulk_right_scalar(left.data(), &right_scalar, output.data(), count);
        for (std::size_t index = 0; index < count; ++index) {
          expect_equal(output[index], compute(left[index], right_scalar));
        }
      }
    }
  }
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
TEST(BinaryOperationDescriptor, ResolvesFloat16ArithmeticDispatchOncePerAdapter) {
  using BulkFunctions = const ml_cpu_compute::BinaryArithmeticBulkFunctions &(*)();
  const std::array<std::pair<std::string_view, BulkFunctions>, 4> operations{{
      {"Add", &ml_cpu_compute::BinaryAddFloat16BulkFunctions},
      {"Sub", &ml_cpu_compute::BinarySubFloat16BulkFunctions},
      {"Mul", &ml_cpu_compute::BinaryMulFloat16BulkFunctions},
      {"Div", &ml_cpu_compute::BinaryDivFloat16BulkFunctions},
  }};
  for (const auto &[op_type, resolve] : operations) {
    const ml_cpu_compute::BinaryOperationDescriptor descriptor(std::string(op_type), 14, {});
    const auto &adapter = descriptor.ResolveAdapter(
        BinaryDataType::FLOAT16, BinaryDataType::FLOAT16, BinaryDataType::FLOAT16);
    const auto &functions = resolve();
    EXPECT_EQ(adapter.bulk_contiguous, functions.contiguous) << op_type;
    EXPECT_EQ(adapter.bulk_left_scalar, functions.left_scalar) << op_type;
    EXPECT_EQ(adapter.bulk_right_scalar, functions.right_scalar) << op_type;
  }
}
#endif

TEST(BinaryOperationDescriptor, Float16PReluBulkCoversBroadcastsTailsAndAliasing) {
  const ml_cpu_compute::BinaryOperationDescriptor descriptor("PRelu", 16, {});
  const auto &adapter = descriptor.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::FLOAT16,
                                                  BinaryDataType::FLOAT16);
  const std::array<float, 13> values = {-std::numeric_limits<float>::infinity(),
                                        -7.0f,
                                        -1.0f,
                                        -0.0f,
                                        0.0f,
                                        0.25f,
                                        2.0f,
                                        std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(),
                                        -0.125f,
                                        4.0f,
                                        -3.0f,
                                        0.5f};
  const std::array<float, 7> slopes = {
      -2.0f, -0.0f, 0.0f, 0.125f, 0.5f, 2.0f, std::numeric_limits<float>::quiet_NaN()};
  const auto encode = [](float value) { return ml_cpu_compute::detail::FloatToFloat16Bits(value); };
  const auto expected = [&](std::uint16_t value_bits, std::uint16_t slope_bits) {
    const float value = ml_cpu_compute::detail::Float16BitsToFloat(value_bits);
    const float slope = ml_cpu_compute::detail::Float16BitsToFloat(slope_bits);
    return encode(value < 0.0f ? value * slope : value);
  };
  const auto expect_equal = [](std::uint16_t actual, std::uint16_t wanted) {
    EXPECT_EQ(actual, wanted);
  };

  for (std::size_t count : {7u, 8u, 9u, 31u, 32u, 33u}) {
    SCOPED_TRACE(count);
    std::vector<std::uint16_t> left(count);
    std::vector<std::uint16_t> right(count);
    for (std::size_t index = 0; index < count; ++index) {
      left[index] = encode(values[index % values.size()]);
      right[index] = encode(slopes[index % slopes.size()]);
    }
    std::vector<std::uint16_t> wanted(count);
    for (std::size_t index = 0; index < count; ++index) {
      wanted[index] = expected(left[index], right[index]);
    }

    std::vector<std::uint16_t> output(count);
    adapter.bulk_contiguous(left.data(), right.data(), output.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      expect_equal(output[index], wanted[index]);
    }
    auto aliased_left = left;
    adapter.bulk_contiguous(aliased_left.data(), right.data(), aliased_left.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      expect_equal(aliased_left[index], wanted[index]);
    }
    auto aliased_right = right;
    adapter.bulk_contiguous(left.data(), aliased_right.data(), aliased_right.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      expect_equal(aliased_right[index], wanted[index]);
    }

    const std::uint16_t scalar_slope = encode(0.25f);
    adapter.bulk_right_scalar(left.data(), &scalar_slope, output.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      expect_equal(output[index], expected(left[index], scalar_slope));
    }
    const std::uint16_t scalar_value = encode(-2.0f);
    adapter.bulk_left_scalar(&scalar_value, right.data(), output.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      expect_equal(output[index], expected(scalar_value, right[index]));
    }
  }
}

TEST(BinaryOperationDescriptor, BFloat16PReluBulkCoversBroadcastsTailsAndAliasing) {
  const ml_cpu_compute::BinaryOperationDescriptor descriptor("PRelu", 16, {});
  const auto &adapter = descriptor.ResolveAdapter(
      BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16);
  ASSERT_NE(adapter.bulk_contiguous, nullptr);
  ASSERT_NE(adapter.bulk_left_scalar, nullptr);
  ASSERT_NE(adapter.bulk_right_scalar, nullptr);
  const std::array<float, 13> values = {-std::numeric_limits<float>::infinity(),
                                        -7.0f,
                                        -1.0f,
                                        -0.0f,
                                        0.0f,
                                        0.25f,
                                        2.0f,
                                        std::numeric_limits<float>::infinity(),
                                        std::numeric_limits<float>::quiet_NaN(),
                                        -0.125f,
                                        4.0f,
                                        -3.0f,
                                        0.5f};
  const std::array<float, 7> slopes = {
      -2.0f, -0.0f, 0.0f, 0.125f, 0.5f, 2.0f, std::numeric_limits<float>::quiet_NaN()};
  const auto encode = [](float value) {
    return ml_cpu_compute::detail::FloatToBFloat16Bits(value);
  };
  const auto expected = [&](std::uint16_t value_bits, std::uint16_t slope_bits) {
    const float value = ml_cpu_compute::detail::Bfloat16BitsToFloat(value_bits);
    const float slope = ml_cpu_compute::detail::Bfloat16BitsToFloat(slope_bits);
    return encode(value < 0.0f ? value * slope : value);
  };

  for (std::size_t count : {0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u}) {
    SCOPED_TRACE(count);
    std::vector<std::uint16_t> left(count);
    std::vector<std::uint16_t> right(count);
    for (std::size_t index = 0; index < count; ++index) {
      left[index] = encode(values[index % values.size()]);
      right[index] = encode(slopes[index % slopes.size()]);
    }
    std::vector<std::uint16_t> wanted(count);
    for (std::size_t index = 0; index < count; ++index) {
      wanted[index] = expected(left[index], right[index]);
    }

    std::vector<std::uint16_t> output(count);
    adapter.bulk_contiguous(left.data(), right.data(), output.data(), count);
    EXPECT_EQ(output, wanted);
    auto aliased_left = left;
    adapter.bulk_contiguous(aliased_left.data(), right.data(), aliased_left.data(), count);
    EXPECT_EQ(aliased_left, wanted);
    auto aliased_right = right;
    adapter.bulk_contiguous(left.data(), aliased_right.data(), aliased_right.data(), count);
    EXPECT_EQ(aliased_right, wanted);

    const std::uint16_t scalar_slope = encode(0.25f);
    adapter.bulk_right_scalar(left.data(), &scalar_slope, output.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      EXPECT_EQ(output[index], expected(left[index], scalar_slope));
    }
    const std::uint16_t scalar_value = encode(-2.0f);
    adapter.bulk_left_scalar(&scalar_value, right.data(), output.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      EXPECT_EQ(output[index], expected(scalar_value, right[index]));
    }
  }
}

TEST(BinaryOperationDescriptor, Mod28EnablesFloatingRemainderWithoutChangingOlderOpsets) {
  const auto &entry = ml_cpu_compute::GetBinaryManifestEntry("Mod");
  EXPECT_EQ(entry.since_version, 28);
  EXPECT_EQ(entry.minimum_version, 10);
  for (const auto type : {BinaryDataType::FLOAT, BinaryDataType::DOUBLE, BinaryDataType::FLOAT16,
                          BinaryDataType::BFLOAT16}) {
    for (const int version : {10, 13, 27}) {
      EXPECT_THROW((ml_cpu_compute::BinaryOperationDescriptor("Mod", version, {})
                        .ResolveOutputType(type, type)),
                   std::invalid_argument);
      ml_cpu_compute::BinaryOperationDescriptor::Attributes attrs;
      attrs.mod_fmod = 1;
      EXPECT_EQ(ml_cpu_compute::BinaryOperationDescriptor("Mod", version, attrs)
                    .ResolveOutputType(type, type),
                type);
    }
    EXPECT_EQ(
        ml_cpu_compute::BinaryOperationDescriptor("Mod", 28, {}).ResolveOutputType(type, type),
        type);
  }
}

template <typename T, typename Encode, typename Decode>
void CheckFloatingModAdapters(BinaryDataType type, Encode encode, Decode decode) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  struct Case {
    double left, right, remainder, fmod;
  };
  const Case cases[] = {
      {5.5, 2, 1.5, 1.5},
      {-5.5, 2, 0.5, -1.5},
      {5.5, -2, -0.5, 1.5},
      {-5.5, -2, -1.5, -1.5},
      {4, -2, -0.0, 0.0},
      {-4, 2, 0.0, -0.0},
      {0.0, -2, -0.0, 0.0},
      {-0.0, 2, 0.0, -0.0},
      {0.0, 2, 0.0, 0.0},
      {-0.0, -2, -0.0, -0.0},
      {-3, inf, inf, -3},
      {3, inf, 3, 3},
      {-1, -inf, -1, -1},
      {1, -inf, -inf, 1},
      {inf, 2, nan, nan},
      {-inf, 2, nan, nan},
      {inf, -2, nan, nan},
      {-inf, -2, nan, nan},
      {1, 0.0, nan, nan},
      {1, -0.0, nan, nan},
      {nan, 2, nan, nan},
      {nan, -2, nan, nan},
      {1, nan, nan, nan},
      {inf, inf, nan, nan},
      {0.0, -inf, -0.0, 0.0},
      {-0.0, inf, 0.0, -0.0},
      // The quotient overflows FLOAT16; a quotient-based implementation loses this remainder.
      {65504, 0.25, 0.0, 0.0},
      {-65504, 0.25, 0.0, -0.0},
  };
  for (const int fmod : {0, 1}) {
    ml_cpu_compute::BinaryOperationDescriptor::Attributes attributes;
    attributes.mod_fmod = fmod;
    const ml_cpu_compute::BinaryOperationDescriptor descriptor("Mod", 28, attributes);
    const auto &adapter = descriptor.ResolveAdapter(type, type, type);
    ASSERT_NE(adapter.bulk_contiguous, nullptr);
    ASSERT_NE(adapter.bulk_left_scalar, nullptr);
    ASSERT_NE(adapter.bulk_right_scalar, nullptr);
    for (const auto &test : cases) {
      SCOPED_TRACE(::testing::Message() << "type=" << static_cast<int>(type) << " fmod=" << fmod
                                        << " left=" << test.left << " right=" << test.right);
      const double expected = decode(encode(fmod == 0 ? test.remainder : test.fmod));
      const auto check = [&](T value) {
        const double actual = decode(value);
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(actual));
        } else {
          EXPECT_EQ(actual, expected);
          EXPECT_EQ(std::signbit(actual), std::signbit(expected));
        }
      };
      T left = encode(test.left), right = encode(test.right), output{};
      adapter.scalar(&left, &right, &output);
      check(output);
      for (const std::size_t count : {0, 1, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025}) {
        SCOPED_TRACE(count);
        std::vector<T> a(count + 1, left), b(count + 1, right);
        const T sentinel = encode(42);
        std::vector<T> result(count + 1, sentinel);
        for (auto bulk :
             {adapter.bulk_contiguous, adapter.bulk_left_scalar, adapter.bulk_right_scalar}) {
          bulk(a.data(), b.data(), result.data(), count);
          for (std::size_t i = 0; i < count; ++i) {
            check(result[i]);
          }
          EXPECT_EQ(result[count], sentinel);
        }
        adapter.bulk_contiguous(a.data(), b.data(), a.data(), count);
        for (std::size_t i = 0; i < count; ++i) {
          check(a[i]);
        }
      }
    }
  }
}

TEST(BinaryOperationDescriptor, ModFloatingScalarBulkBroadcastAndTailsPreserveSpecialValues) {
  CheckFloatingModAdapters<float>(
      BinaryDataType::FLOAT, [](double value) { return static_cast<float>(value); },
      [](float value) { return value; });
  CheckFloatingModAdapters<double>(
      BinaryDataType::DOUBLE, [](double value) { return value; },
      [](double value) { return value; });
  CheckFloatingModAdapters<std::uint16_t>(
      BinaryDataType::FLOAT16,
      [](double value) {
        return ml_cpu_compute::detail::FloatToFloat16Bits(static_cast<float>(value));
      },
      ml_cpu_compute::detail::Float16BitsToFloat);
  CheckFloatingModAdapters<std::uint16_t>(
      BinaryDataType::BFLOAT16,
      [](double value) {
        return ml_cpu_compute::detail::FloatToBFloat16Bits(static_cast<float>(value));
      },
      ml_cpu_compute::detail::Bfloat16BitsToFloat);
}

TEST(BinaryOperationDescriptor, ModFloatingRemainderAvoidsOverflowingQuotients) {
  const auto check = []<typename T>(BinaryDataType type) {
    const ml_cpu_compute::BinaryOperationDescriptor descriptor("Mod", 28, {});
    const auto &adapter = descriptor.ResolveAdapter(type, type, type);
    const T large = std::ldexp(T{1}, std::numeric_limits<T>::max_exponent - 1);
    const T small = std::numeric_limits<T>::min();
    for (const T left : {large, -large}) {
      for (const T right : {small, -small}) {
        T output{};
        adapter.scalar(&left, &right, &output);
        EXPECT_EQ(output, T{0});
        EXPECT_EQ(std::signbit(output), std::signbit(right));
        adapter.bulk_contiguous(&left, &right, &output, 1);
        EXPECT_EQ(output, T{0});
        EXPECT_EQ(std::signbit(output), std::signbit(right));
      }
    }
  };
  check.operator()<float>(BinaryDataType::FLOAT);
  check.operator()<double>(BinaryDataType::DOUBLE);
}

TEST(BinaryOperationDescriptor, SameTypeSignaturesProvideAllBulkLoopFamilies) {
  for (const auto &entry : ml_cpu_compute::GetBinaryManifest()) {
    ml_cpu_compute::BinaryOperationDescriptor::Attributes attributes;
    if (entry.op == ml_cpu_compute::BinaryOperator::kMod) {
      attributes.mod_fmod = 1;
    }
    const ml_cpu_compute::BinaryOperationDescriptor descriptor(std::string(entry.op_type),
                                                               entry.since_version, attributes);
    for (const auto &adapter : descriptor.adapters()) {
      if (adapter.signature.left != adapter.signature.right ||
          adapter.signature.left == BinaryDataType::STRING) {
        continue;
      }
      EXPECT_NE(adapter.bulk_contiguous, nullptr) << entry.op_type;
      EXPECT_NE(adapter.bulk_left_scalar, nullptr) << entry.op_type;
      EXPECT_NE(adapter.bulk_right_scalar, nullptr) << entry.op_type;
    }
  }
}

TEST(BinaryOperationDescriptor, Float16ArithmeticBulkPreservesScalarSemanticsTailsAndAliasing) {
  const std::array<std::pair<const char *, int>, 4> operations = {
      std::pair{"Add", 14},
      std::pair{"Sub", 14},
      std::pair{"Mul", 14},
      std::pair{"Div", 14},
  };
  const std::array<float, 13> values = {
      0.0f,
      -0.0f,
      1.0f,
      -1.0f,
      2.0f,
      -2.0f,
      0.5f,
      -0.5f,
      65504.0f,
      -65504.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  for (const auto &[name, version] : operations) {
    const ml_cpu_compute::BinaryOperationDescriptor descriptor(name, version, {});
    const auto &adapter = descriptor.ResolveAdapter(
        BinaryDataType::FLOAT16, BinaryDataType::FLOAT16, BinaryDataType::FLOAT16);
    for (const std::size_t count : {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33}) {
      SCOPED_TRACE(::testing::Message() << name << " count=" << count);
      std::vector<std::uint16_t> left(count + 1), right(count + 1), expected(count);
      const std::uint16_t sentinel = ml_cpu_compute::detail::FloatToFloat16Bits(42.0f);
      for (std::size_t i = 0; i < count; ++i) {
        left[i] = ml_cpu_compute::detail::FloatToFloat16Bits(values[i % values.size()]);
        right[i] = ml_cpu_compute::detail::FloatToFloat16Bits(values[(i * 5 + 3) % values.size()]);
        adapter.scalar(left.data() + i, right.data() + i, expected.data() + i);
      }
      left[count] = sentinel;
      right[count] = sentinel;

      const auto check = [&](const std::vector<std::uint16_t> &actual) {
        EXPECT_EQ(actual[count], sentinel);
        for (std::size_t i = 0; i < count; ++i) {
          const float reference = ml_cpu_compute::detail::Float16BitsToFloat(expected[i]);
          const float value = ml_cpu_compute::detail::Float16BitsToFloat(actual[i]);
          if (std::isnan(reference)) {
            EXPECT_TRUE(std::isnan(value)) << i;
          } else {
            EXPECT_EQ(value, reference) << i;
            EXPECT_EQ(std::signbit(value), std::signbit(reference)) << i;
          }
        }
      };

      std::vector<std::uint16_t> output(count + 1, sentinel);
      adapter.bulk_contiguous(left.data(), right.data(), output.data(), count);
      check(output);
      output.assign(count + 1, sentinel);
      adapter.bulk_left_scalar(left.data(), right.data(), output.data(), count);
      for (std::size_t i = 0; i < count; ++i) {
        adapter.scalar(left.data(), right.data() + i, expected.data() + i);
      }
      check(output);
      output.assign(count + 1, sentinel);
      adapter.bulk_right_scalar(left.data(), right.data(), output.data(), count);
      for (std::size_t i = 0; i < count; ++i) {
        adapter.scalar(left.data() + i, right.data(), expected.data() + i);
      }
      check(output);

      for (std::size_t i = 0; i < count; ++i) {
        adapter.scalar(left.data() + i, right.data() + i, expected.data() + i);
      }
      auto left_alias = left;
      auto right_alias = right;
      adapter.bulk_contiguous(left_alias.data(), right.data(), left_alias.data(), count);
      adapter.bulk_contiguous(left.data(), right_alias.data(), right_alias.data(), count);
      check(left_alias);
      check(right_alias);
    }
  }
}

TEST(BinaryOperationDescriptor, BFloat16DivBulkPreservesScalarSemanticsTailsAndAliasing) {
  const ml_cpu_compute::BinaryOperationDescriptor descriptor("Div", 14, {});
  const auto &adapter = descriptor.ResolveAdapter(
      BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16);
  constexpr std::array<std::uint16_t, 17> values = {
      0x0000, 0x8000, 0x3f80, 0xbf80, 0x4000, 0xc000, 0x3f00, 0xbf00, 0x7f7f,
      0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x0001, 0x8001, 0x0080,
  };
  for (const std::size_t count : {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33}) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);
    std::vector<std::uint16_t> left(count + 1), right(count + 1), expected(count);
    constexpr std::uint16_t sentinel = 0x4228;
    for (std::size_t i = 0; i < count; ++i) {
      left[i] = values[i % values.size()];
      right[i] = values[(i * 5 + 3) % values.size()];
    }
    left[count] = sentinel;
    right[count] = sentinel;

    const auto fill_expected = [&](bool left_scalar, bool right_scalar) {
      for (std::size_t i = 0; i < count; ++i) {
        adapter.scalar(left.data() + (left_scalar ? 0 : i), right.data() + (right_scalar ? 0 : i),
                       expected.data() + i);
      }
    };
    const auto check = [&](const std::vector<std::uint16_t> &actual) {
      EXPECT_EQ(actual[count], sentinel);
      for (std::size_t i = 0; i < count; ++i) {
        const float reference = ml_cpu_compute::detail::Bfloat16BitsToFloat(expected[i]);
        const float value = ml_cpu_compute::detail::Bfloat16BitsToFloat(actual[i]);
        if (std::isnan(reference)) {
          EXPECT_TRUE(std::isnan(value)) << i;
        } else {
          EXPECT_EQ(actual[i], expected[i]) << i;
        }
      }
    };

    std::vector<std::uint16_t> output(count + 1, sentinel);
    fill_expected(false, false);
    adapter.bulk_contiguous(left.data(), right.data(), output.data(), count);
    check(output);

    output.assign(count + 1, sentinel);
    fill_expected(true, false);
    adapter.bulk_left_scalar(left.data(), right.data(), output.data(), count);
    check(output);

    output.assign(count + 1, sentinel);
    fill_expected(false, true);
    adapter.bulk_right_scalar(left.data(), right.data(), output.data(), count);
    check(output);

    fill_expected(false, false);
    auto left_alias = left;
    auto right_alias = right;
    adapter.bulk_contiguous(left_alias.data(), right.data(), left_alias.data(), count);
    adapter.bulk_contiguous(left.data(), right_alias.data(), right_alias.data(), count);
    check(left_alias);
    check(right_alias);
  }
}

TEST(BinaryOperationDescriptor, FloatComparisonBulkPreservesIeeeSemanticsAndTails) {
  constexpr std::array<float, 13> values = {
      0.0f,
      -0.0f,
      1.0f,
      -1.0f,
      2.0f,
      -3.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::min(),
      -std::numeric_limits<float>::min(),
      std::numeric_limits<float>::denorm_min(),
      -std::numeric_limits<float>::denorm_min(),
  };
  for (const auto *op : {"Greater", "GreaterOrEqual", "Less", "LessOrEqual"}) {
    const BinaryOperationDescriptor descriptor(op, 16, {});
    const auto &adapter = descriptor.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT,
                                                    BinaryDataType::BOOL);
    ASSERT_NE(adapter.bulk_contiguous, nullptr);
    ASSERT_NE(adapter.bulk_left_scalar, nullptr);
    ASSERT_NE(adapter.bulk_right_scalar, nullptr);
    if (descriptor.op() == BinaryOperator::kGreaterOrEqual) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
      if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2) {
        EXPECT_EQ(adapter.bulk_contiguous, &ml_cpu_compute::BulkFloatGreaterOrEqual_AVX2);
        EXPECT_EQ(adapter.bulk_left_scalar, &ml_cpu_compute::BulkFloatGreaterOrEqualLeft_AVX2);
        EXPECT_EQ(adapter.bulk_right_scalar, &ml_cpu_compute::BulkFloatGreaterOrEqualRight_AVX2);
      }
#endif
    }
    if (descriptor.op() == BinaryOperator::kLess) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
      if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2) {
        EXPECT_EQ(adapter.bulk_contiguous, &ml_cpu_compute::BulkFloatLess_AVX2);
        EXPECT_EQ(adapter.bulk_left_scalar, &ml_cpu_compute::BulkFloatLessLeft_AVX2);
        EXPECT_EQ(adapter.bulk_right_scalar, &ml_cpu_compute::BulkFloatLessRight_AVX2);
      }
#endif
    }
    if (descriptor.op() == BinaryOperator::kLessOrEqual) {
#ifdef ML_CPU_COMPUTE_HAVE_AVX2
      if (ml_cpu_compute::DetectSimdLevel() >= ml_cpu_compute::SimdLevel::kAVX2) {
        EXPECT_EQ(adapter.bulk_contiguous, &ml_cpu_compute::BulkFloatLessOrEqual_AVX2);
        EXPECT_EQ(adapter.bulk_left_scalar, &ml_cpu_compute::BulkFloatLessOrEqualLeft_AVX2);
        EXPECT_EQ(adapter.bulk_right_scalar, &ml_cpu_compute::BulkFloatLessOrEqualRight_AVX2);
      }
#endif
    }
    adapter.bulk_contiguous(nullptr, nullptr, nullptr, 0);
    adapter.bulk_left_scalar(nullptr, nullptr, nullptr, 0);
    adapter.bulk_right_scalar(nullptr, nullptr, nullptr, 0);
    for (std::size_t count = 0; count <= 97; ++count) {
      SCOPED_TRACE(::testing::Message() << op << " count=" << count);
      // Offset inputs and output to exercise unaligned loads and stores.
      std::vector<float> left(count + 1), right(count + 1);
      for (std::size_t i = 0; i < count; ++i) {
        left[i + 1] = values[i % values.size()];
        right[i + 1] = values[(i * 7 + 3) % values.size()];
      }
      constexpr std::uint8_t sentinel = 0xA5;
      std::vector<std::uint8_t> output(count + 2, sentinel);
      const auto check = [&](const float *a, const float *b, bool left_scalar, bool right_scalar) {
        EXPECT_EQ(output.front(), sentinel);
        EXPECT_EQ(output.back(), sentinel);
        for (std::size_t i = 0; i < count; ++i) {
          std::uint8_t expected;
          adapter.scalar(a + (left_scalar ? 0 : i), b + (right_scalar ? 0 : i), &expected);
          EXPECT_EQ(output[i + 1], expected) << i;
        }
        std::fill(output.begin(), output.end(), sentinel);
      };
      adapter.bulk_contiguous(left.data() + 1, right.data() + 1, output.data() + 1, count);
      check(left.data() + 1, right.data() + 1, false, false);
      adapter.bulk_contiguous(right.data() + 1, left.data() + 1, output.data() + 1, count);
      check(right.data() + 1, left.data() + 1, false, false);
      for (const float scalar : values) {
        adapter.bulk_left_scalar(&scalar, right.data() + 1, output.data() + 1, count);
        check(&scalar, right.data() + 1, true, false);
        adapter.bulk_right_scalar(left.data() + 1, &scalar, output.data() + 1, count);
        check(left.data() + 1, &scalar, false, true);
      }
    }
  }
}

TEST(BinaryOperationDescriptor, Float16ComparisonBulkPreservesIeeeSemanticsAndTails) {
  struct ComparisonCase {
    const char *name;
    int version;
    ml_cpu_compute::BinaryComparisonKind kind;
  };
  constexpr std::array<ComparisonCase, 5> cases = {
      ComparisonCase{"Equal", 19, ml_cpu_compute::BinaryComparisonKind::kEqual},
      ComparisonCase{"Greater", 13, ml_cpu_compute::BinaryComparisonKind::kGreater},
      ComparisonCase{"GreaterOrEqual", 16, ml_cpu_compute::BinaryComparisonKind::kGreaterOrEqual},
      ComparisonCase{"Less", 13, ml_cpu_compute::BinaryComparisonKind::kLess},
      ComparisonCase{"LessOrEqual", 16, ml_cpu_compute::BinaryComparisonKind::kLessOrEqual},
  };
  constexpr std::array<float, 19> left_values = {
      0.0f,
      -0.0f,
      1.0f,
      -2.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
      0.5f,
      -0.5f,
      3.0f,
      -4.0f,
      65504.0f,
      -65504.0f,
      0.00006103515625f,
      -0.00006103515625f,
      7.0f,
      7.0f,
      -8.0f,
      9.0f,
  };
  constexpr std::array<float, 19> right_values = {
      -0.0f,
      0.0f,
      2.0f,
      -2.0f,
      std::numeric_limits<float>::infinity(),
      0.0f,
      1.0f,
      std::numeric_limits<float>::quiet_NaN(),
      -1.0f,
      2.0f,
      -5.0f,
      65504.0f,
      65504.0f,
      0.00006103515625f,
      0.0f,
      8.0f,
      6.0f,
      -8.0f,
      10.0f,
  };
  std::array<std::uint16_t, left_values.size()> left{};
  std::array<std::uint16_t, right_values.size()> right{};
  for (std::size_t i = 0; i < left.size(); ++i) {
    left[i] = ml_cpu_compute::detail::FloatToFloat16Bits(left_values[i]);
    right[i] = ml_cpu_compute::detail::FloatToFloat16Bits(right_values[i]);
  }

  for (const auto &comparison : cases) {
    const ml_cpu_compute::BinaryOperationDescriptor descriptor(comparison.name, comparison.version,
                                                               {});
    const auto &adapter = descriptor.ResolveAdapter(BinaryDataType::FLOAT16,
                                                    BinaryDataType::FLOAT16, BinaryDataType::BOOL);
    std::array<std::uint8_t, left.size()> output{};

    adapter.bulk_contiguous(left.data(), right.data(), output.data(), output.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
      EXPECT_EQ(output[i],
                ExpectedComparison(left_values[i], right_values[i], comparison.kind) ? 1U : 0U)
          << comparison.name << " contiguous lane " << i;
    }

    adapter.bulk_left_scalar(left.data() + 3, right.data(), output.data(), output.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
      EXPECT_EQ(output[i],
                ExpectedComparison(left_values[3], right_values[i], comparison.kind) ? 1U : 0U)
          << comparison.name << " left-scalar lane " << i;
    }

    adapter.bulk_right_scalar(left.data(), right.data() + 5, output.data(), output.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
      EXPECT_EQ(output[i],
                ExpectedComparison(left_values[i], right_values[5], comparison.kind) ? 1U : 0U)
          << comparison.name << " right-scalar lane " << i;
    }
  }
}

TEST(BinaryOperationDescriptor, PowMixedTypesExecuteWithBaseOutputType) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});

  const float float_base = 2.0f;
  const std::int64_t integer_exponent = 3;
  float float_output = 0.0f;
  pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::INT64, BinaryDataType::FLOAT)
      .scalar(&float_base, &integer_exponent, &float_output);
  EXPECT_FLOAT_EQ(float_output, 8.0f);

  const std::int32_t integer_base = -3;
  const float integral_float_exponent = 2.0f;
  std::int32_t integer_output = 0;
  pow.ResolveAdapter(BinaryDataType::INT32, BinaryDataType::FLOAT, BinaryDataType::INT32)
      .scalar(&integer_base, &integral_float_exponent, &integer_output);
  EXPECT_EQ(integer_output, 9);

  const std::uint16_t half_base = ml_cpu_compute::detail::FloatToFloat16Bits(4.0f);
  const std::uint16_t bfloat_exponent = ml_cpu_compute::detail::FloatToBFloat16Bits(0.5f);
  std::uint16_t half_output = 0;
  pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::BFLOAT16, BinaryDataType::FLOAT16)
      .scalar(&half_base, &bfloat_exponent, &half_output);
  EXPECT_FLOAT_EQ(ml_cpu_compute::detail::Float16BitsToFloat(half_output), 2.0f);

  const auto &float_mixed =
      pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::INT64, BinaryDataType::FLOAT);
  EXPECT_NE(float_mixed.bulk_contiguous, nullptr);
  EXPECT_NE(float_mixed.bulk_left_scalar, nullptr);
  EXPECT_NE(float_mixed.bulk_right_scalar, nullptr);
  const std::array<float, 8> mixed_bases = {-2.0f,
                                            -1.0f,
                                            0.0f,
                                            0.5f,
                                            2.0f,
                                            3.0f,
                                            std::numeric_limits<float>::infinity(),
                                            std::numeric_limits<float>::quiet_NaN()};
  const std::array<std::int64_t, 8> mixed_exponents = {0, 1, 2, 3, 4, 5, -2, 7};
  std::array<float, 8> mixed_outputs = {};
  float_mixed.bulk_contiguous(mixed_bases.data(), mixed_exponents.data(), mixed_outputs.data(),
                              mixed_outputs.size());
  for (std::size_t i = 0; i < mixed_outputs.size(); ++i) {
    const float expected = std::pow(mixed_bases[i], static_cast<float>(mixed_exponents[i]));
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(mixed_outputs[i])) << i;
    } else {
      EXPECT_EQ(mixed_outputs[i], expected) << i;
    }
  }
  const auto check_scalar_paths = [&]<typename TExp>(BinaryDataType exponent_type) {
    const auto &adapter =
        pow.ResolveAdapter(BinaryDataType::FLOAT, exponent_type, BinaryDataType::FLOAT);
    const TExp identity = 1;
    adapter.bulk_right_scalar(mixed_bases.data(), &identity, mixed_outputs.data(),
                              mixed_outputs.size());
    for (std::size_t i = 0; i < mixed_outputs.size(); ++i) {
      if (std::isnan(mixed_bases[i])) {
        EXPECT_TRUE(std::isnan(mixed_outputs[i])) << i;
      } else {
        EXPECT_EQ(mixed_outputs[i], mixed_bases[i]) << i;
      }
    }
    for (TExp exponent : {TExp{2}, TExp{3}, TExp{4}, TExp{5}}) {
      adapter.bulk_right_scalar(mixed_bases.data(), &exponent, mixed_outputs.data(),
                                mixed_outputs.size());
      for (std::size_t i = 0; i < mixed_outputs.size(); ++i) {
        float expected = 0.0f;
        adapter.scalar(&mixed_bases[i], &exponent, &expected);
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(mixed_outputs[i])) << i << ", exponent=" << exponent;
        } else {
          EXPECT_EQ(mixed_outputs[i], expected) << i << ", exponent=" << exponent;
        }
      }
    }
    const std::array<TExp, 6> exponents = {0, 1, 2, 3, 4, 5};
    const float scalar_base = 2.0f;
    adapter.bulk_left_scalar(&scalar_base, exponents.data(), mixed_outputs.data(),
                             exponents.size());
    for (std::size_t i = 0; i < exponents.size(); ++i) {
      EXPECT_EQ(mixed_outputs[i], std::pow(scalar_base, static_cast<float>(exponents[i]))) << i;
    }
  };
  check_scalar_paths.template operator()<std::int32_t>(BinaryDataType::INT32);
  check_scalar_paths.template operator()<std::int64_t>(BinaryDataType::INT64);
  check_scalar_paths.template operator()<std::uint32_t>(BinaryDataType::UINT32);
  check_scalar_paths.template operator()<std::uint64_t>(BinaryDataType::UINT64);

  const auto &integer_mixed =
      pow.ResolveAdapter(BinaryDataType::INT64, BinaryDataType::FLOAT, BinaryDataType::INT64);
  ASSERT_NE(integer_mixed.bulk_right_scalar, nullptr);
  const std::array<std::int64_t, 5> integer_bases = {-4, -1, 0, 2, 3037000499};
  const float square_exponent = 2.0f;
  std::array<std::int64_t, 5> integer_outputs = {};
  integer_mixed.bulk_right_scalar(integer_bases.data(), &square_exponent, integer_outputs.data(),
                                  integer_outputs.size());
  EXPECT_EQ(integer_outputs, (std::array<std::int64_t, 5>{16, 1, 0, 4, 9223372030926249001LL}));
  const std::int64_t overflowing_base = 3037000500;
  EXPECT_THROW(integer_mixed.bulk_right_scalar(&overflowing_base, &square_exponent,
                                               integer_outputs.data(), 1),
               std::invalid_argument);
  const float fractional_exponent = 1.5f;
  EXPECT_THROW(integer_mixed.bulk_right_scalar(integer_bases.data(), &fractional_exponent,
                                               integer_outputs.data(), integer_outputs.size()),
               std::invalid_argument);
  const float out_of_range_exponent = 1.0e20f;
  EXPECT_THROW(integer_mixed.bulk_right_scalar(integer_bases.data(), &out_of_range_exponent,
                                               integer_outputs.data(), integer_outputs.size()),
               std::invalid_argument);
  const float identity_exponent = 1.0f;
  auto in_place_bases = integer_bases;
  integer_mixed.bulk_right_scalar(in_place_bases.data(), &identity_exponent, in_place_bases.data(),
                                  in_place_bases.size());
  EXPECT_EQ(in_place_bases, integer_bases);

  const float negative_one = -1.0f;
  const std::int32_t odd_exponent = 16777217;
  float parity_output = 0.0f;
  pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::INT32, BinaryDataType::FLOAT)
      .scalar(&negative_one, &odd_exponent, &parity_output);
  EXPECT_FLOAT_EQ(parity_output, -1.0f);

  const std::uint16_t half_negative_one = ml_cpu_compute::detail::FloatToFloat16Bits(-1.0f);
  std::uint16_t half_parity_output = 0;
  pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::INT32, BinaryDataType::FLOAT16)
      .scalar(&half_negative_one, &odd_exponent, &half_parity_output);
  EXPECT_FLOAT_EQ(ml_cpu_compute::detail::Float16BitsToFloat(half_parity_output), -1.0f);

  const std::int64_t large_odd_exponent = (std::int64_t{1} << 53) + 1;
  pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::INT64, BinaryDataType::FLOAT16)
      .scalar(&half_negative_one, &large_odd_exponent, &half_parity_output);
  EXPECT_FLOAT_EQ(ml_cpu_compute::detail::Float16BitsToFloat(half_parity_output), -1.0f);

  const auto &half_integer =
      pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::INT32, BinaryDataType::FLOAT16);
  ASSERT_NE(half_integer.bulk_contiguous, nullptr);
  ASSERT_NE(half_integer.bulk_left_scalar, nullptr);
  ASSERT_NE(half_integer.bulk_right_scalar, nullptr);
  const std::array<std::uint16_t, 5> half_bases = {
      ml_cpu_compute::detail::FloatToFloat16Bits(2.0f),
      ml_cpu_compute::detail::FloatToFloat16Bits(-2.0f),
      ml_cpu_compute::detail::FloatToFloat16Bits(3.0f),
      ml_cpu_compute::detail::FloatToFloat16Bits(0.5f), half_negative_one};
  const std::array<std::int32_t, 5> integer_exponents = {2, 3, 4, -2, odd_exponent};
  std::array<std::uint16_t, 5> half_outputs = {};
  half_integer.bulk_contiguous(half_bases.data(), integer_exponents.data(), half_outputs.data(),
                               half_outputs.size());
  const std::array<float, 5> expected_half_outputs = {4.0f, -8.0f, 81.0f, 4.0f, -1.0f};
  for (std::size_t i = 0; i < half_outputs.size(); ++i) {
    EXPECT_FLOAT_EQ(ml_cpu_compute::detail::Float16BitsToFloat(half_outputs[i]),
                    expected_half_outputs[i]);
  }

  for (const BinaryDataType exponent_type :
       {BinaryDataType::FLOAT, BinaryDataType::FLOAT16, BinaryDataType::INT32,
        BinaryDataType::INT64, BinaryDataType::UINT32, BinaryDataType::UINT64}) {
    const auto &bfloat_mixed =
        pow.ResolveAdapter(BinaryDataType::BFLOAT16, exponent_type, BinaryDataType::BFLOAT16);
    EXPECT_NE(bfloat_mixed.bulk_contiguous, nullptr);
    EXPECT_NE(bfloat_mixed.bulk_left_scalar, nullptr);
    EXPECT_NE(bfloat_mixed.bulk_right_scalar, nullptr);
  }
}

TEST(BinaryOperationDescriptor, PowFloat16ScalarBroadcastsMatchScalarTailsAndSpecialValues) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const std::array<float, 12> base_values = {
      0.0f,
      -0.0f,
      0.5f,
      -0.5f,
      1.0f,
      -1.0f,
      2.0f,
      -2.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
      65504.0f,
  };
  for (std::size_t count = 0; count <= 25; ++count) {
    std::vector<std::uint16_t> bases(count + 2);
    for (std::size_t i = 0; i < count; ++i) {
      bases[i + 1] =
          ml_cpu_compute::detail::FloatToFloat16Bits(base_values[i % base_values.size()]);
    }

    const auto check_right_scalar = [&](BinaryDataType exponent_type, const void *exponent) {
      const auto &adapter =
          pow.ResolveAdapter(BinaryDataType::FLOAT16, exponent_type, BinaryDataType::FLOAT16);
      std::vector<std::uint16_t> expected(count);
      std::vector<std::uint16_t> output(count + 2, 0x3555);
      for (std::size_t i = 0; i < count; ++i) {
        adapter.scalar(bases.data() + i + 1, exponent, expected.data() + i);
      }
      adapter.bulk_right_scalar(bases.data() + 1, exponent, output.data() + 1, count);
      EXPECT_EQ(output.front(), 0x3555);
      EXPECT_EQ(output.back(), 0x3555);
      for (std::size_t i = 0; i < count; ++i) {
        const float actual = ml_cpu_compute::detail::Float16BitsToFloat(output[i + 1]);
        const float reference = ml_cpu_compute::detail::Float16BitsToFloat(expected[i]);
        if (std::isnan(reference)) {
          EXPECT_TRUE(std::isnan(actual)) << i;
        } else {
          EXPECT_EQ(actual, reference) << i;
          EXPECT_EQ(std::signbit(actual), std::signbit(reference)) << i;
        }
      }
    };

    const std::uint16_t half_exponent = ml_cpu_compute::detail::FloatToFloat16Bits(3.0f);
    const float float_exponent = 3.0f;
    const float fractional_exponent = 1.375f;
    const std::int32_t integer_exponent = 3;
    check_right_scalar(BinaryDataType::FLOAT16, &half_exponent);
    check_right_scalar(BinaryDataType::FLOAT, &float_exponent);
    check_right_scalar(BinaryDataType::FLOAT, &fractional_exponent);
    check_right_scalar(BinaryDataType::INT32, &integer_exponent);

    const auto &left_scalar_adapter =
        pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::INT32, BinaryDataType::FLOAT16);
    const std::uint16_t scalar_base = ml_cpu_compute::detail::FloatToFloat16Bits(-1.5f);
    std::vector<std::int32_t> exponents(count);
    std::vector<std::uint16_t> expected(count);
    std::vector<std::uint16_t> output(count + 2, 0x3555);
    for (std::size_t i = 0; i < count; ++i) {
      exponents[i] = static_cast<std::int32_t>(i % 6);
      left_scalar_adapter.scalar(&scalar_base, exponents.data() + i, expected.data() + i);
    }
    left_scalar_adapter.bulk_left_scalar(&scalar_base, exponents.data(), output.data() + 1, count);
    EXPECT_EQ(output.front(), 0x3555);
    EXPECT_EQ(output.back(), 0x3555);
    for (std::size_t i = 0; i < count; ++i) {
      EXPECT_EQ(output[i + 1], expected[i]) << i;
    }
  }

  const auto &left_scalar_adapter =
      pow.ResolveAdapter(BinaryDataType::FLOAT16, BinaryDataType::INT32, BinaryDataType::FLOAT16);
  const std::uint16_t scalar_base = ml_cpu_compute::detail::FloatToFloat16Bits(-1.5f);
  const std::array<std::int32_t, 5> exponents = {-3, 0, 5, 6, 17};
  std::array<std::uint16_t, 5> expected = {};
  std::array<std::uint16_t, 5> output = {};
  for (std::size_t i = 0; i < exponents.size(); ++i) {
    left_scalar_adapter.scalar(&scalar_base, exponents.data() + i, expected.data() + i);
  }
  left_scalar_adapter.bulk_left_scalar(&scalar_base, exponents.data(), output.data(),
                                       output.size());
  EXPECT_EQ(output, expected);
}

TEST(BinaryOperationDescriptor, PowIntegerFastPathPreservesFiniteBoundaryResults) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const auto &adapter =
      pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT, BinaryDataType::FLOAT);
  const float input = 6981463572480.0f;
  const float exponent = 3.0f;
  float output = 0.0f;
  adapter.bulk_right_scalar(&input, &exponent, &output, 1);
  EXPECT_EQ(output, std::pow(input, exponent));
}

TEST(BinaryOperationDescriptor, PowFixedScalarBulkPreservesScalarRoundingAndInPlaceTails) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const auto &adapter =
      pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT, BinaryDataType::FLOAT);
  const std::vector<float> values = {0.0f,
                                     -0.0f,
                                     1.0f,
                                     -1.0f,
                                     2.0f,
                                     -2.0f,
                                     1.25f,
                                     -1.25f,
                                     std::numeric_limits<float>::max(),
                                     std::numeric_limits<float>::lowest(),
                                     std::numeric_limits<float>::min(),
                                     -std::numeric_limits<float>::min(),
                                     std::numeric_limits<float>::denorm_min(),
                                     -std::numeric_limits<float>::denorm_min(),
                                     std::numeric_limits<float>::infinity(),
                                     -std::numeric_limits<float>::infinity(),
                                     std::numeric_limits<float>::quiet_NaN(),
                                     6981463572480.0f,
                                     1.0e-10f,
                                     -1.0e-10f};
  std::vector<std::size_t> counts = {63, 64, 65, 1023, 1024, 1025};
  for (std::size_t count = 0; count <= 33; ++count) {
    counts.push_back(count);
  }
  for (const float exponent : {2.0f, 3.0f, 4.0f, 5.0f}) {
    for (const std::size_t count : counts) {
      SCOPED_TRACE(::testing::Message() << "exponent=" << exponent << " count=" << count);
      std::vector<float> input(count + 2, 73.125f);
      std::vector<float> expected(count);
      for (std::size_t i = 0; i < count; ++i) {
        input[i + 1] = values[i % values.size()];
        adapter.bulk_right_scalar(&input[i + 1], &exponent, &expected[i], 1);
      }
      std::vector<float> output(count + 2, 73.125f);
      auto in_place = input;
      adapter.bulk_right_scalar(input.data() + 1, &exponent, output.data() + 1, count);
      adapter.bulk_right_scalar(in_place.data() + 1, &exponent, in_place.data() + 1, count);
      EXPECT_EQ(output.front(), 73.125f);
      EXPECT_EQ(output.back(), 73.125f);
      EXPECT_EQ(in_place.front(), 73.125f);
      EXPECT_EQ(in_place.back(), 73.125f);
      for (std::size_t i = 0; i < count; ++i) {
        if (std::isnan(expected[i])) {
          EXPECT_TRUE(std::isnan(output[i + 1])) << i;
          EXPECT_TRUE(std::isnan(in_place[i + 1])) << i;
        } else {
          EXPECT_EQ(output[i + 1], expected[i]) << i;
          EXPECT_EQ(in_place[i + 1], expected[i]) << i;
          EXPECT_EQ(std::signbit(output[i + 1]), std::signbit(expected[i])) << i;
          EXPECT_EQ(std::signbit(in_place[i + 1]), std::signbit(expected[i])) << i;
        }
      }
    }
  }
}

TEST(BinaryOperationDescriptor, PowBulkMatchesPositiveFractionalAndSpecialValues) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const auto &adapter =
      pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT, BinaryDataType::FLOAT);
  std::vector<float> bases(35);
  std::vector<float> exponents(35);
  for (std::size_t i = 0; i < bases.size(); ++i) {
    bases[i] = 0.125f + static_cast<float>(i) * 0.25f;
    exponents[i] = -2.75f + static_cast<float>(i % 13) * 0.375f;
  }
  bases[0] = -2.0f;
  exponents[0] = 3.0f;
  bases[1] = 0.0f;
  exponents[1] = -1.0f;
  bases[2] = std::numeric_limits<float>::infinity();
  exponents[2] = 0.0f;
  std::vector<float> output(bases.size());

  adapter.bulk_contiguous(bases.data(), exponents.data(), output.data(), output.size());

  for (std::size_t i = 0; i < output.size(); ++i) {
    const float expected = std::pow(bases[i], exponents[i]);
    if (std::isfinite(expected)) {
      EXPECT_NEAR(output[i], expected, std::max(std::fabs(expected) * 3e-5f, 1e-6f)) << i;
    } else if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(output[i])) << i;
    } else {
      EXPECT_EQ(output[i], expected) << i;
    }
  }
}

TEST(BinaryOperationDescriptor, PowBfloat16BulkCoversVectorAndBlockTailsAndAliasing) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const auto &adapter = pow.ResolveAdapter(BinaryDataType::BFLOAT16, BinaryDataType::BFLOAT16,
                                           BinaryDataType::BFLOAT16);
  adapter.bulk_contiguous(nullptr, nullptr, nullptr, 0);

  constexpr std::uint16_t sentinel = 0x1234;
  for (const std::size_t count : {15u, 16u, 17u, 1023u, 1024u, 1025u}) {
    std::vector<std::uint16_t> bases(count + 2, sentinel);
    std::vector<std::uint16_t> exponents(count + 2, sentinel);
    for (std::size_t i = 0; i < count; ++i) {
      bases[i + 1] =
          ml_cpu_compute::detail::FloatToBFloat16Bits(0.25f + static_cast<float>(i % 29) * 0.125f);
      exponents[i + 1] =
          ml_cpu_compute::detail::FloatToBFloat16Bits(-2.0f + static_cast<float>(i % 17) * 0.25f);
    }
    bases[1] = ml_cpu_compute::detail::FloatToBFloat16Bits(-2.0f);
    exponents[1] = ml_cpu_compute::detail::FloatToBFloat16Bits(3.0f);
    bases[2] = ml_cpu_compute::detail::FloatToBFloat16Bits(0.0f);
    exponents[2] = ml_cpu_compute::detail::FloatToBFloat16Bits(-1.0f);
    bases[3] = ml_cpu_compute::detail::FloatToBFloat16Bits(std::numeric_limits<float>::infinity());
    exponents[3] = ml_cpu_compute::detail::FloatToBFloat16Bits(0.0f);

    std::vector<std::uint16_t> output(count + 2, sentinel);
    auto base_alias = bases;
    auto exponent_alias = exponents;
    adapter.bulk_contiguous(bases.data() + 1, exponents.data() + 1, output.data() + 1, count);
    adapter.bulk_contiguous(base_alias.data() + 1, exponents.data() + 1, base_alias.data() + 1,
                            count);
    adapter.bulk_contiguous(bases.data() + 1, exponent_alias.data() + 1, exponent_alias.data() + 1,
                            count);

    EXPECT_EQ(output.front(), sentinel);
    EXPECT_EQ(output.back(), sentinel);
    EXPECT_EQ(base_alias.front(), sentinel);
    EXPECT_EQ(base_alias.back(), sentinel);
    EXPECT_EQ(exponent_alias.front(), sentinel);
    EXPECT_EQ(exponent_alias.back(), sentinel);
    for (std::size_t i = 0; i < count; ++i) {
      EXPECT_EQ(base_alias[i + 1], output[i + 1]) << i;
      EXPECT_EQ(exponent_alias[i + 1], output[i + 1]) << i;
      const float base = ml_cpu_compute::detail::Bfloat16BitsToFloat(bases[i + 1]);
      const float exponent = ml_cpu_compute::detail::Bfloat16BitsToFloat(exponents[i + 1]);
      const float expected = std::pow(base, exponent);
      const float actual = ml_cpu_compute::detail::Bfloat16BitsToFloat(output[i + 1]);
      if (std::isnan(expected)) {
        EXPECT_TRUE(std::isnan(actual)) << i;
      } else if (std::isinf(expected)) {
        EXPECT_EQ(actual, expected) << i;
      } else {
        EXPECT_NEAR(actual, expected, std::max(std::fabs(expected) * 0.01f, 1e-4f)) << i;
      }
    }
  }
}

TEST(BinaryOperationDescriptor, PowLeftScalarBulkMatchesFractionalAndSpecialValues) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const auto &adapter =
      pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT, BinaryDataType::FLOAT);
  const float base = 1.75f;
  std::vector<float> exponents(35);
  for (std::size_t i = 0; i < exponents.size(); ++i) {
    exponents[i] = -2.75f + static_cast<float>(i % 13) * 0.375f;
  }
  exponents[0] = std::numeric_limits<float>::infinity();
  exponents[1] = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> output(exponents.size());

  adapter.bulk_left_scalar(&base, exponents.data(), output.data(), output.size());

  for (std::size_t i = 0; i < output.size(); ++i) {
    const float expected = std::pow(base, exponents[i]);
    if (std::isfinite(expected)) {
      EXPECT_NEAR(output[i], expected, std::max(std::fabs(expected) * 3e-5f, 1e-6f)) << i;
    } else if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(output[i])) << i;
    } else {
      EXPECT_EQ(output[i], expected) << i;
    }
  }
}

TEST(BinaryOperationDescriptor, PowRightScalarBulkMatchesFractionalAndSpecialValues) {
  const ml_cpu_compute::BinaryOperationDescriptor pow("Pow", 15, {});
  const auto &adapter =
      pow.ResolveAdapter(BinaryDataType::FLOAT, BinaryDataType::FLOAT, BinaryDataType::FLOAT);
  const float exponent = 1.375f;
  std::vector<float> bases(35);
  for (std::size_t i = 0; i < bases.size(); ++i) {
    bases[i] = 0.125f + static_cast<float>(i) * 0.25f;
  }
  bases[0] = -2.0f;
  bases[1] = 0.0f;
  bases[2] = std::numeric_limits<float>::infinity();
  bases[3] = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> output(bases.size());

  adapter.bulk_right_scalar(bases.data(), &exponent, output.data(), output.size());

  for (std::size_t i = 0; i < output.size(); ++i) {
    const float expected = std::pow(bases[i], exponent);
    if (std::isfinite(expected)) {
      EXPECT_NEAR(output[i], expected, std::max(std::fabs(expected) * 3e-5f, 1e-6f)) << i;
    } else if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(output[i])) << i;
    } else {
      EXPECT_EQ(output[i], expected) << i;
    }
  }
}

TEST(BinaryOperationDescriptor, IntegerPReluWrapsSignedMultiplication) {
  const ml_cpu_compute::BinaryOperationDescriptor prelu("PRelu", 16, {});
  const auto &adapter =
      prelu.ResolveAdapter(BinaryDataType::INT32, BinaryDataType::INT32, BinaryDataType::INT32);
  const std::int32_t input = std::numeric_limits<std::int32_t>::min();
  const std::int32_t slope = -1;
  std::int32_t output = 0;
  adapter.bulk_contiguous(&input, &slope, &output, 1);
  EXPECT_EQ(std::bit_cast<std::uint32_t>(output), std::bit_cast<std::uint32_t>(input));
}

TEST(BinaryOperationDescriptor, IntegerMulWrapsWithoutSignedOverflow) {
  const ml_cpu_compute::BinaryOperationDescriptor mul("Mul", 14, {});
  const auto check = [&]<typename T>(BinaryDataType type) {
    using U = std::make_unsigned_t<T>;
    const auto &adapter = mul.ResolveAdapter(type, type, type);
    const T left = std::bit_cast<T>(static_cast<U>(std::numeric_limits<U>::max() - 14));
    const T right = std::bit_cast<T>(static_cast<U>(std::numeric_limits<U>::max() - 5641));
    const U expected = static_cast<U>(84630);
    T output{};
    adapter.scalar(&left, &right, &output);
    EXPECT_EQ(std::bit_cast<U>(output), expected);
    adapter.bulk_contiguous(&left, &right, &output, 1);
    EXPECT_EQ(std::bit_cast<U>(output), expected);
    adapter.bulk_left_scalar(&left, &right, &output, 1);
    EXPECT_EQ(std::bit_cast<U>(output), expected);
    adapter.bulk_right_scalar(&left, &right, &output, 1);
    EXPECT_EQ(std::bit_cast<U>(output), expected);
  };
  check.template operator()<std::int8_t>(BinaryDataType::INT8);
  check.template operator()<std::uint8_t>(BinaryDataType::UINT8);
  check.template operator()<std::int16_t>(BinaryDataType::INT16);
  check.template operator()<std::uint16_t>(BinaryDataType::UINT16);
  check.template operator()<std::int32_t>(BinaryDataType::INT32);
  check.template operator()<std::uint32_t>(BinaryDataType::UINT32);
  check.template operator()<std::int64_t>(BinaryDataType::INT64);
  check.template operator()<std::uint64_t>(BinaryDataType::UINT64);
}

} // namespace
