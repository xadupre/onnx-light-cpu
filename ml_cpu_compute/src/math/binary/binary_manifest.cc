// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cpu_compute/math/binary/binary_manifest.h"

#include <array>
#include <stdexcept>
#include <string>

namespace ml_cpu_compute {
namespace {

using DT = DataType;
using Signature = BinaryTypeSignature;

constexpr std::array<Signature, 12> kArithmeticSignatures = {
    {{DT::FLOAT, DT::FLOAT, DT::FLOAT},
     {DT::DOUBLE, DT::DOUBLE, DT::DOUBLE},
     {DT::FLOAT16, DT::FLOAT16, DT::FLOAT16},
     {DT::BFLOAT16, DT::BFLOAT16, DT::BFLOAT16},
     {DT::INT8, DT::INT8, DT::INT8},
     {DT::INT16, DT::INT16, DT::INT16},
     {DT::INT32, DT::INT32, DT::INT32},
     {DT::INT64, DT::INT64, DT::INT64},
     {DT::UINT8, DT::UINT8, DT::UINT8},
     {DT::UINT16, DT::UINT16, DT::UINT16},
     {DT::UINT32, DT::UINT32, DT::UINT32},
     {DT::UINT64, DT::UINT64, DT::UINT64}}};

constexpr std::array<Signature, 11> kComparisonSignatures = {
    {{DT::FLOAT, DT::FLOAT, DT::BOOL},
     {DT::FLOAT16, DT::FLOAT16, DT::BOOL},
     {DT::BFLOAT16, DT::BFLOAT16, DT::BOOL},
     {DT::INT8, DT::INT8, DT::BOOL},
     {DT::INT16, DT::INT16, DT::BOOL},
     {DT::INT32, DT::INT32, DT::BOOL},
     {DT::INT64, DT::INT64, DT::BOOL},
     {DT::UINT8, DT::UINT8, DT::BOOL},
     {DT::UINT16, DT::UINT16, DT::BOOL},
     {DT::UINT32, DT::UINT32, DT::BOOL},
     {DT::UINT64, DT::UINT64, DT::BOOL}}};

constexpr std::array<Signature, 14> kEqualSignatures = {{{DT::BOOL, DT::BOOL, DT::BOOL, 7},
                                                         {DT::FLOAT, DT::FLOAT, DT::BOOL, 11},
                                                         {DT::DOUBLE, DT::DOUBLE, DT::BOOL, 11},
                                                         {DT::FLOAT16, DT::FLOAT16, DT::BOOL, 11},
                                                         {DT::BFLOAT16, DT::BFLOAT16, DT::BOOL, 13},
                                                         {DT::INT8, DT::INT8, DT::BOOL, 11},
                                                         {DT::INT16, DT::INT16, DT::BOOL, 11},
                                                         {DT::INT32, DT::INT32, DT::BOOL, 7},
                                                         {DT::INT64, DT::INT64, DT::BOOL, 7},
                                                         {DT::UINT8, DT::UINT8, DT::BOOL, 11},
                                                         {DT::UINT16, DT::UINT16, DT::BOOL, 11},
                                                         {DT::UINT32, DT::UINT32, DT::BOOL, 11},
                                                         {DT::UINT64, DT::UINT64, DT::BOOL, 11},
                                                         {DT::STRING, DT::STRING, DT::BOOL, 19}}};

constexpr std::array<Signature, 1> kLogicalSignatures = {{{DT::BOOL, DT::BOOL, DT::BOOL}}};

constexpr std::array<Signature, 8> kBitwiseSignatures = {{{DT::INT8, DT::INT8, DT::INT8},
                                                          {DT::INT16, DT::INT16, DT::INT16},
                                                          {DT::INT32, DT::INT32, DT::INT32},
                                                          {DT::INT64, DT::INT64, DT::INT64},
                                                          {DT::UINT8, DT::UINT8, DT::UINT8},
                                                          {DT::UINT16, DT::UINT16, DT::UINT16},
                                                          {DT::UINT32, DT::UINT32, DT::UINT32},
                                                          {DT::UINT64, DT::UINT64, DT::UINT64}}};

constexpr std::array<Signature, 8> kBitShiftSignatures = {{{DT::UINT8, DT::UINT8, DT::UINT8},
                                                           {DT::UINT16, DT::UINT16, DT::UINT16},
                                                           {DT::UINT32, DT::UINT32, DT::UINT32},
                                                           {DT::UINT64, DT::UINT64, DT::UINT64},
                                                           {DT::INT8, DT::INT8, DT::INT8, 28},
                                                           {DT::INT16, DT::INT16, DT::INT16, 28},
                                                           {DT::INT32, DT::INT32, DT::INT32, 28},
                                                           {DT::INT64, DT::INT64, DT::INT64, 28}}};

constexpr std::array<Signature, 8> kPReluSignatures = {{{DT::FLOAT, DT::FLOAT, DT::FLOAT},
                                                        {DT::DOUBLE, DT::DOUBLE, DT::DOUBLE},
                                                        {DT::FLOAT16, DT::FLOAT16, DT::FLOAT16},
                                                        {DT::BFLOAT16, DT::BFLOAT16, DT::BFLOAT16},
                                                        {DT::INT32, DT::INT32, DT::INT32},
                                                        {DT::INT64, DT::INT64, DT::INT64},
                                                        {DT::UINT32, DT::UINT32, DT::UINT32},
                                                        {DT::UINT64, DT::UINT64, DT::UINT64}}};

constexpr std::array<Signature, 29> kPowSignatures = {{
    {DT::FLOAT, DT::FLOAT, DT::FLOAT},          {DT::FLOAT, DT::INT32, DT::FLOAT},
    {DT::FLOAT, DT::INT64, DT::FLOAT},          {DT::FLOAT, DT::UINT32, DT::FLOAT},
    {DT::FLOAT, DT::UINT64, DT::FLOAT},         {DT::FLOAT16, DT::FLOAT, DT::FLOAT16},
    {DT::FLOAT16, DT::FLOAT16, DT::FLOAT16},    {DT::FLOAT16, DT::BFLOAT16, DT::FLOAT16},
    {DT::FLOAT16, DT::INT32, DT::FLOAT16},      {DT::FLOAT16, DT::INT64, DT::FLOAT16},
    {DT::FLOAT16, DT::UINT32, DT::FLOAT16},     {DT::FLOAT16, DT::UINT64, DT::FLOAT16},
    {DT::BFLOAT16, DT::FLOAT, DT::BFLOAT16},    {DT::BFLOAT16, DT::FLOAT16, DT::BFLOAT16},
    {DT::BFLOAT16, DT::BFLOAT16, DT::BFLOAT16}, {DT::BFLOAT16, DT::INT32, DT::BFLOAT16},
    {DT::BFLOAT16, DT::INT64, DT::BFLOAT16},    {DT::BFLOAT16, DT::UINT32, DT::BFLOAT16},
    {DT::BFLOAT16, DT::UINT64, DT::BFLOAT16},   {DT::INT32, DT::FLOAT, DT::INT32},
    {DT::INT32, DT::INT32, DT::INT32},          {DT::INT32, DT::INT64, DT::INT32},
    {DT::INT32, DT::UINT32, DT::INT32},         {DT::INT32, DT::UINT64, DT::INT32},
    {DT::INT64, DT::FLOAT, DT::INT64},          {DT::INT64, DT::INT32, DT::INT64},
    {DT::INT64, DT::INT64, DT::INT64},          {DT::INT64, DT::UINT32, DT::INT64},
    {DT::INT64, DT::UINT64, DT::INT64},
}};

constexpr std::array<BinaryManifestEntry, 19> kManifest = {{
    {BinaryOperator::kAdd, "Add", 14, 7, kArithmeticSignatures},
    {BinaryOperator::kSub, "Sub", 14, 7, kArithmeticSignatures},
    {BinaryOperator::kMul, "Mul", 14, 7, kArithmeticSignatures},
    {BinaryOperator::kDiv, "Div", 14, 7, kArithmeticSignatures},
    {BinaryOperator::kMod, "Mod", 28, 10, kArithmeticSignatures},
    {BinaryOperator::kPow, "Pow", 15, 7, kPowSignatures},
    {BinaryOperator::kEqual, "Equal", 19, 7, kEqualSignatures},
    {BinaryOperator::kGreater, "Greater", 13, 7, kComparisonSignatures},
    {BinaryOperator::kGreaterOrEqual, "GreaterOrEqual", 16, 12, kComparisonSignatures},
    {BinaryOperator::kLess, "Less", 13, 7, kComparisonSignatures},
    {BinaryOperator::kLessOrEqual, "LessOrEqual", 16, 12, kComparisonSignatures},
    {BinaryOperator::kAnd, "And", 7, 7, kLogicalSignatures},
    {BinaryOperator::kOr, "Or", 7, 7, kLogicalSignatures},
    {BinaryOperator::kXor, "Xor", 7, 7, kLogicalSignatures},
    {BinaryOperator::kBitwiseAnd, "BitwiseAnd", 18, 18, kBitwiseSignatures},
    {BinaryOperator::kBitwiseOr, "BitwiseOr", 18, 18, kBitwiseSignatures},
    {BinaryOperator::kBitwiseXor, "BitwiseXor", 18, 18, kBitwiseSignatures},
    {BinaryOperator::kBitShift, "BitShift", 28, 11, kBitShiftSignatures},
    {BinaryOperator::kPRelu, "PRelu", 16, 7, kPReluSignatures},
}};

} // namespace

std::span<const BinaryManifestEntry> GetBinaryManifest() noexcept { return kManifest; }

const BinaryManifestEntry &GetBinaryManifestEntry(BinaryOperator op) {
  for (const BinaryManifestEntry &entry : kManifest) {
    if (entry.op == op) {
      return entry;
    }
  }
  throw std::invalid_argument("ml_cpu_compute::GetBinaryManifestEntry: unknown operator id.");
}

const BinaryManifestEntry &GetBinaryManifestEntry(std::string_view op_type) {
  for (const BinaryManifestEntry &entry : kManifest) {
    if (entry.op_type == op_type) {
      return entry;
    }
  }
  throw std::invalid_argument("ml_cpu_compute::GetBinaryManifestEntry: unsupported operator '" +
                              std::string(op_type) + "'.");
}

std::string_view BinaryOperatorName(BinaryOperator op) noexcept {
  for (const BinaryManifestEntry &entry : kManifest) {
    if (entry.op == op) {
      return entry.op_type;
    }
  }
  return "<unknown>";
}

} // namespace ml_cpu_compute
