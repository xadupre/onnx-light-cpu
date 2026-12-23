// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace onnx_light_cpu {

/// Fixed-size scratch array that stores up to ``N`` default-initialized values inline and
/// only falls back to a heap ``std::vector`` for larger sizes. Kernels use it to keep
/// per-call metadata (split sizes, input descriptors, output pointers) off the heap for
/// the common small cases.
template <typename T, std::size_t N> class InlineBuffer {
public:
  InlineBuffer() = default;
  explicit InlineBuffer(std::size_t size) { resize(size); }

  /// Sets the number of elements. Previous contents are not preserved when the size crosses
  /// ``N``, so callers write every element after resizing.
  void resize(std::size_t size) {
    if (size > N) {
      heap_.resize(size);
    }
    size_ = size;
  }

  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  T *data() noexcept { return size_ > N ? heap_.data() : inline_.data(); }
  const T *data() const noexcept { return size_ > N ? heap_.data() : inline_.data(); }
  T &operator[](std::size_t i) noexcept { return data()[i]; }
  const T &operator[](std::size_t i) const noexcept { return data()[i]; }
  T &back() noexcept { return data()[size_ - 1]; }
  std::span<T> span() noexcept { return {data(), size_}; }
  std::span<const T> span() const noexcept { return {data(), size_}; }

private:
  std::array<T, N> inline_{};
  std::vector<T> heap_;
  std::size_t size_ = 0;
};

} // namespace onnx_light_cpu
