// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ml_cpu_compute/math/binary/binary_manifest.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ml_cpu_compute {

/// Immutable node-level description of one binary operator.
class BinaryOperationDescriptor {
public:
  struct Attributes {
    std::int64_t mod_fmod = 0;
    enum class BitShiftDirection : std::uint8_t {
      kLeft,
      kRight
    } bitshift_direction = BitShiftDirection::kLeft;
  };

  struct Adapter {
    BinaryTypeSignature signature;
    using ScalarFn = void (*)(const void *, const void *, void *);
    using ValidateFn = void (*)(const void *, const void *);
    // Returns whether validation must continue over broadcasted input pairs.
    using ValidateRightBulkFn = bool (*)(const void *, std::size_t);
    ScalarFn scalar = nullptr;
    ValidateFn validate = nullptr;
    ValidateRightBulkFn validate_right_bulk = nullptr;
    std::size_t left_size = 0;
    std::size_t right_size = 0;
    std::size_t output_size = 0;

    // Optional bulk entry points. Arithmetic, predicates, logical, bitwise and
    // shift operators provide typed contiguous and scalar-broadcast loops.
    // ``BinaryBroadcastPlan::Execute`` uses these instead of the per-element
    // ``scalar`` callback whenever possible.
    using BulkContiguousFn = void (*)(const void *left, const void *right, void *out,
                                      std::size_t count);
    using BulkLeftScalarFn = void (*)(const void *left, const void *right, void *out,
                                      std::size_t count);
    using BulkRightScalarFn = void (*)(const void *left, const void *right, void *out,
                                       std::size_t count);
    BulkContiguousFn bulk_contiguous = nullptr;
    BulkLeftScalarFn bulk_left_scalar = nullptr;
    BulkRightScalarFn bulk_right_scalar = nullptr;
    enum class BulkImplementation : std::uint8_t {
      kGeneric,
      kIntegerPow,
      kIntegerDivMod,
      kCompare64,
      kCompare16Greater,
    };
    BulkImplementation bulk_implementation = BulkImplementation::kGeneric;
    // Zero leaves the caller's general binary scheduling policy unchanged.
    std::size_t preferred_bulk_parallel_threshold_bytes = 0;
    std::size_t preferred_target_block_bytes = 0;
    std::int64_t maximum_participants = 0;
  };

  BinaryOperationDescriptor(std::string op_type, std::int64_t opset_version,
                            const Attributes &attributes);

  BinaryOperator op() const noexcept { return manifest_.op; }
  std::string_view op_type() const noexcept { return manifest_.op_type; }
  std::int64_t opset_version() const noexcept { return opset_version_; }
  const Attributes &attributes() const noexcept { return attributes_; }
  std::uint64_t cache_identity() const noexcept { return cache_identity_; }
  const BinaryManifestEntry &manifest_entry() const noexcept { return manifest_; }
  std::span<const Adapter> adapters() const noexcept { return adapters_; }

  DataType ResolveOutputType(DataType left, DataType right) const;
  const Adapter &ResolveAdapter(DataType left, DataType right, DataType output) const;

private:
  static std::uint64_t NextCacheIdentity();

  const BinaryManifestEntry &manifest_;
  std::int64_t opset_version_;
  Attributes attributes_;
  std::uint64_t cache_identity_;
  std::vector<Adapter> adapters_;
};
} // namespace ml_cpu_compute
