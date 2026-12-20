// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "heap_allocation_tracker.h"

#include "ml_cpu_compute/execution.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <utility>

namespace {

struct AllocationHeader {
  void *allocation;
  std::size_t bytes;
  std::uint64_t generation;
};

enum class RecordingMode { kOff, kLargestRequest, kLiveAlignedBytes };

std::atomic<RecordingMode> mode{RecordingMode::kOff};
std::atomic<std::uint64_t> generation{0};
std::atomic<std::size_t> live_bytes{0}, peak_bytes{0};
thread_local bool in_callback = false;
thread_local int callback_parent_depth = -1;
std::atomic<std::size_t> callback_allocations{0};

void RecordPeak(std::size_t bytes) {
  std::size_t previous = peak_bytes.load(std::memory_order_relaxed);
  while (previous < bytes &&
         !peak_bytes.compare_exchange_weak(previous, bytes, std::memory_order_relaxed)) {
  }
}

RecordingMode RecordRequest(std::size_t bytes) {
  if (test_heap::IsInCallback()) {
    ++callback_allocations;
  }
  const auto current = mode.load(std::memory_order_acquire);
  if (current == RecordingMode::kLargestRequest) {
    RecordPeak(bytes);
  }
  return current;
}

} // namespace

namespace test_heap {

AllocationRecording::AllocationRecording(AllocationMode requested) {
  ++generation;
  live_bytes = 0;
  peak_bytes = 0;
  mode.store(requested == AllocationMode::kLargestRequest ? RecordingMode::kLargestRequest
                                                          : RecordingMode::kLiveAlignedBytes,
             std::memory_order_release);
}

AllocationRecording::~AllocationRecording() { mode = RecordingMode::kOff; }

AllocationStats AllocationRecording::Stats() const {
  return {peak_bytes.load(), live_bytes.load()};
}

CallbackScope::CallbackScope() : previous_(std::exchange(in_callback, true)) {}

CallbackScope::~CallbackScope() { in_callback = previous_; }

bool IsInCallback() {
  return in_callback || (callback_parent_depth >= 0 &&
                         ml_cpu_compute::detail::ExecutionRegionDepth() > callback_parent_depth);
}

CallbackRecording::CallbackRecording(int parent_depth)
    : previous_depth_(std::exchange(callback_parent_depth, parent_depth)) {
  callback_allocations = 0;
}

CallbackRecording::~CallbackRecording() { callback_parent_depth = previous_depth_; }

std::size_t CallbackRecording::Count() const { return callback_allocations.load(); }

} // namespace test_heap

void *operator new(std::size_t bytes) {
  RecordRequest(bytes);
  if (void *pointer = std::malloc(std::max<std::size_t>(bytes, 1))) {
    return pointer;
  }
  throw std::bad_alloc();
}

void *operator new[](std::size_t bytes) { return ::operator new(bytes); }

void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { ::operator delete(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { ::operator delete(pointer); }
void operator delete[](void *pointer, std::size_t) noexcept { ::operator delete(pointer); }

void *operator new(std::size_t bytes, std::align_val_t alignment) {
  const auto current = RecordRequest(bytes);
  const auto align = std::max(static_cast<std::size_t>(alignment), alignof(AllocationHeader));
  const std::size_t overhead = align - 1 + sizeof(AllocationHeader);
  if (bytes > std::numeric_limits<std::size_t>::max() - overhead) {
    throw std::bad_alloc();
  }
  void *allocation = std::malloc(bytes + overhead);
  if (allocation == nullptr) {
    throw std::bad_alloc();
  }
  const auto address = reinterpret_cast<std::uintptr_t>(allocation) + sizeof(AllocationHeader);
  const auto aligned = (address + align - 1) & ~(align - 1);
  auto *header = reinterpret_cast<AllocationHeader *>(aligned) - 1;
  const bool tracked = current == RecordingMode::kLiveAlignedBytes;
  *header = {allocation, bytes, tracked ? generation.load() : 0};
  if (tracked) {
    RecordPeak(live_bytes.fetch_add(bytes) + bytes);
  }
  return reinterpret_cast<void *>(aligned);
}

void *operator new[](std::size_t bytes, std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}

void operator delete(void *pointer, std::align_val_t) noexcept {
  if (pointer == nullptr) {
    return;
  }
  const auto *header = reinterpret_cast<AllocationHeader *>(pointer) - 1;
  if (header->generation != 0 && header->generation == generation.load()) {
    live_bytes.fetch_sub(header->bytes);
  }
  std::free(header->allocation);
}

void operator delete[](void *pointer, std::align_val_t alignment) noexcept {
  ::operator delete(pointer, alignment);
}
void operator delete(void *pointer, std::size_t, std::align_val_t alignment) noexcept {
  ::operator delete(pointer, alignment);
}
void operator delete[](void *pointer, std::size_t, std::align_val_t alignment) noexcept {
  ::operator delete(pointer, alignment);
}
