// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace test_heap {

enum class AllocationMode { kLargestRequest, kLiveAlignedBytes };

struct AllocationStats {
  std::size_t peak;
  std::size_t live;
};

class AllocationRecording {
public:
  explicit AllocationRecording(AllocationMode mode);
  ~AllocationRecording();
  AllocationStats Stats() const;

  AllocationRecording(const AllocationRecording &) = delete;
  AllocationRecording &operator=(const AllocationRecording &) = delete;
};

template <typename Fn> AllocationStats MeasureAllocations(Fn fn, AllocationMode mode) {
  fn();
  AllocationRecording recording(mode);
  fn();
  return recording.Stats();
}

template <typename Fn> std::size_t PeakAllocationBytes(Fn fn) {
  return MeasureAllocations(fn, AllocationMode::kLargestRequest).peak;
}

class CallbackScope {
public:
  CallbackScope();
  ~CallbackScope();

  CallbackScope(const CallbackScope &) = delete;
  CallbackScope &operator=(const CallbackScope &) = delete;

private:
  bool previous_;
};

bool IsInCallback();

class CallbackRecording {
public:
  explicit CallbackRecording(int parent_depth);
  ~CallbackRecording();
  std::size_t Count() const;

  CallbackRecording(const CallbackRecording &) = delete;
  CallbackRecording &operator=(const CallbackRecording &) = delete;

private:
  int previous_depth_;
};

template <typename Fn> std::size_t CountCallbackAllocations(int parent_depth, Fn fn) {
  CallbackRecording recording(parent_depth);
  fn();
  return recording.Count();
}

} // namespace test_heap
