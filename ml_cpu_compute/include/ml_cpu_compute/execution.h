// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ml_cpu_compute {

// Borrowed executor contract for computation routines
//
// Ownership and lifetime:
// - The caller owns the executor and its workers and installs a borrowed view
//   for the duration of a call. The compute library never creates a pool or
//   extends the executor lifetime.
// - CurrentExecutionExecutor() returns a non-owning, thread-local view, or nullptr
//   for serial execution. Its address is not a stable executor identity.
// - An explicit ExecutionExecutorScope borrows its view and context on the calling
//   thread and restores the previous binding on destruction, including unwinding.
//   The installer must keep both alive through the scope and all submitted work.
//   A nullptr scope explicitly selects serial execution. Adapters must respect
//   HasExecutionExecutorScope() even when CurrentExecutionExecutor() is nullptr.
//
// Dispatch and failures:
// - run_blocks must be valid whenever parallel dispatch is possible. It invokes
//   task(task_context, i) exactly once for each i in [0, num_blocks) on success.
//   Dispatch is synchronous: no callback may remain active after run_blocks exits,
//   including on failure. It must not retain task_context or the callable.
// - Range callbacks may run concurrently, in any order, on the caller or workers.
//   Captures and buffers must stay alive until the helper finishes; writes must be
//   disjoint or synchronized. total <= 0 invokes no callback.
// - Range callbacks MUST NOT throw. Validate
//   before dispatch, or record errors safely and report them after completion.
//   There is no worker-exception capture/rethrow guarantee; throwing on a worker
//   can terminate the process. Inline callbacks currently propagate exceptions,
//   but routines must not depend on whether a particular call executes inline.
// - Exceptions from planning or dispatch itself propagate to the routine caller;
//   the bridge does not catch them, translate them to status codes, or roll back
//   output writes. plan_parallel is optional; its absence uses the fallback schedule.
//
// Parallelism and thread counts:
// - Submit work only through ExecuteRanges / ExecuteCostedRanges, not a private
//   pool, OpenMP region, or a retained executor. Every range callback, even an
//   inline one, enters a thread-local region; nested helpers execute serially
//   without another executor submission.
// - ExecutionThreadCount() is the current executor's effective participant budget
//   (including the caller), clamped to at least one; without an executor it is one.
//   It is not the number of active workers and does not itself become one in a
//   nested region. Work size, alignment, schedule limits, and cost planning may
//   select fewer participants. ExecutionSchedule::max_participants is clamped to
//   at least one (zero does not mean unlimited); preferred_participants == 0
//   leaves the choice to the cost model.
//
// Retention:
// - Routines must not cache executor/view/context pointers, callbacks, task contexts,
//   or executor-dependent scheduling state across invocations, nor transfer the
//   thread-local binding to another thread. Reacquire the executor and recompute
//   its scheduling decisions for each invocation. Executor-independent immutable
//   routine data and tuning constants may be retained.

using ExecutionBlockFn = void (*)(void *, int64_t);

struct ExecutionWorkCost {
  double bytes_read = 0.0;
  double bytes_written = 0.0;
  double compute_cycles = 0.0;
};

struct ExecutionParallelPlan {
  int64_t grain_size = 1;
  int64_t participants = 1;
};

struct ExecutionExecutorView {
  void *context = nullptr;
  int64_t effective_threads = 1;
  void (*run_blocks)(void *context, int64_t num_blocks, void *task_context,
                     ExecutionBlockFn task) = nullptr;
  ExecutionParallelPlan (*plan_parallel)(void *context, int64_t total,
                                         const ExecutionWorkCost &cost,
                                         int64_t maximum_participants,
                                         int64_t preferred_participants) = nullptr;
};

struct ExecutionSchedule {
  // Non-positive values are normalized to one by ExecutionBlockCount.
  int64_t min_parallel_size = 1;
  int64_t min_block_size = 1;
  int64_t max_participants = 1;
  // Zero leaves the participant count to the executor cost model.
  int64_t preferred_participants = 0;
};

const ExecutionExecutorView *CurrentExecutionExecutor() noexcept;
bool HasExecutionExecutorScope() noexcept;

class ExecutionExecutorScope {
public:
  explicit ExecutionExecutorScope(const ExecutionExecutorView *executor) noexcept;
  ExecutionExecutorScope(const ExecutionExecutorScope &) = delete;
  ExecutionExecutorScope &operator=(const ExecutionExecutorScope &) = delete;
  ~ExecutionExecutorScope();

private:
  const ExecutionExecutorView *previous_;
};

struct ExecutionAllocation {
  void *data = nullptr;
  void *handle = nullptr;
};

// Borrowed scratch allocator, independent of the executor binding. Allocation
// and release happen on the calling thread, before/after synchronous dispatch;
// callbacks only borrow disjoint slices of the resulting storage. The allocator
// need not be thread-safe. It must return aligned, uninitialized storage or throw,
// and release must not throw. Neither the view nor its context is retained beyond
// the scope and the buffers created within it. No binding is copied to workers.
struct ExecutionAllocatorView {
  void *context = nullptr;
  ExecutionAllocation (*allocate)(void *context, std::size_t bytes,
                                  std::size_t alignment) = nullptr;
  void (*release)(void *context, ExecutionAllocation allocation) noexcept = nullptr;
};

const ExecutionAllocatorView *CurrentExecutionAllocator() noexcept;
bool HasExecutionAllocatorScope() noexcept;

class ExecutionAllocatorScope {
public:
  // nullptr explicitly selects the aligned heap fallback.
  explicit ExecutionAllocatorScope(const ExecutionAllocatorView *allocator) noexcept;
  ExecutionAllocatorScope(const ExecutionAllocatorScope &) = delete;
  ExecutionAllocatorScope &operator=(const ExecutionAllocatorScope &) = delete;
  ~ExecutionAllocatorScope();

private:
  const ExecutionAllocatorView *previous_;
};

class ExecutionBuffer {
public:
  explicit ExecutionBuffer(std::size_t bytes, std::size_t alignment = 64);
  ExecutionBuffer(const ExecutionBuffer &) = delete;
  ExecutionBuffer &operator=(const ExecutionBuffer &) = delete;
  ~ExecutionBuffer();

  void *data() noexcept { return allocation_.data; }

private:
  ExecutionAllocatorView allocator_;
  ExecutionAllocation allocation_;
  std::size_t alignment_;
};

namespace detail {

class ExecutionRegionScope {
public:
  ExecutionRegionScope() noexcept;
  ExecutionRegionScope(const ExecutionRegionScope &) = delete;
  ExecutionRegionScope &operator=(const ExecutionRegionScope &) = delete;
  ~ExecutionRegionScope();
};

int ExecutionRegionDepth() noexcept;

} // namespace detail

inline constexpr int64_t kExecutionGrainSize = 1 << 15;
inline constexpr int64_t kExecutionSimdWidthBytes = 64;

inline int64_t ExecutionThreadCount() noexcept {
  const ExecutionExecutorView *executor = CurrentExecutionExecutor();
  return executor == nullptr ? 1 : std::max<int64_t>(executor->effective_threads, 1);
}

inline bool ExecutionInParallelRegion() noexcept { return detail::ExecutionRegionDepth() != 0; }

template <typename T> inline constexpr int64_t ExecutionSimdLanes() noexcept {
  static_assert(sizeof(T) > 0, "element type must be a complete type");
  constexpr int64_t lanes = kExecutionSimdWidthBytes / static_cast<int64_t>(sizeof(T));
  return lanes > 0 ? lanes : 1;
}

// Keep out-of-line copies local to callers compiled with the same ISA flags.
static inline int64_t ExecutionBlockCount(int64_t total, double cost_per_element = 1.0) {
  if (total <= 0) {
    return 0;
  }
  if (ExecutionInParallelRegion()) {
    return 1;
  }
  const int64_t max_threads = ExecutionThreadCount();
  if (max_threads <= 1) {
    return 1;
  }
  if (!(cost_per_element > 0.0)) {
    cost_per_element = 1.0;
  }
  const double total_work = static_cast<double>(total) * cost_per_element;
  if (total_work < static_cast<double>(kExecutionGrainSize)) {
    return 1;
  }
  const int64_t max_useful_blocks =
      static_cast<int64_t>(total_work / static_cast<double>(kExecutionGrainSize));
  return std::min<int64_t>(total,
                           std::min<int64_t>(max_threads, std::max<int64_t>(1, max_useful_blocks)));
}

inline int64_t ExecutionBlockCount(int64_t total, const ExecutionSchedule &schedule) {
  if (total <= 0) {
    return 0;
  }
  if (ExecutionInParallelRegion() || total < std::max<int64_t>(schedule.min_parallel_size, 1)) {
    return 1;
  }
  const int64_t max_threads =
      std::min(ExecutionThreadCount(), std::max<int64_t>(schedule.max_participants, 1));
  const int64_t useful_blocks = total / std::max<int64_t>(schedule.min_block_size, 1);
  return std::min(max_threads, std::max<int64_t>(useful_blocks, 1));
}

// As ExecuteRanges, with a unique, stable block index for each callback in this
// invocation. The index identifies a dispatched range, not a worker thread.
template <typename Fn>
void ExecuteRangesWithIndex(int64_t total, const ExecutionSchedule &schedule,
                            int64_t block_multiple, Fn fn) {
  if (total <= 0) {
    return;
  }
  const ExecutionExecutorView *executor = CurrentExecutionExecutor();
  int64_t num_blocks = ExecutionBlockCount(total, schedule);
  if (executor == nullptr || num_blocks <= 1) {
    detail::ExecutionRegionScope region;
    fn(0, total, int64_t{0});
    return;
  }

  block_multiple = std::max<int64_t>(block_multiple, 1);
  int64_t block = (total + num_blocks - 1) / num_blocks;
  block = ((block + block_multiple - 1) / block_multiple) * block_multiple;
  num_blocks = (total + block - 1) / block;

  auto run_block = [&fn, block, total](int64_t index) {
    const int64_t begin = index * block;
    if (begin >= total) {
      return;
    }
    detail::ExecutionRegionScope region;
    fn(begin, std::min(begin + block, total), index);
  };
  using Callable = decltype(run_block);
  executor->run_blocks(
      executor->context, num_blocks, static_cast<void *>(&run_block),
      [](void *context, int64_t block_index) { (*static_cast<Callable *>(context))(block_index); });
}

template <typename Fn>
void ExecuteRanges(int64_t total, const ExecutionSchedule &schedule, int64_t block_multiple,
                   Fn fn) {
  ExecuteRangesWithIndex(total, schedule, block_multiple,
                         [&fn](int64_t begin, int64_t end, int64_t) { fn(begin, end); });
}

template <typename Fn> void ExecuteRanges(int64_t total, const ExecutionSchedule &schedule, Fn fn) {
  ExecuteRanges(total, schedule, int64_t{1}, std::move(fn));
}

template <typename Fn>
void ExecuteRangesWithIndex(int64_t total, const ExecutionSchedule &schedule, Fn fn) {
  ExecuteRangesWithIndex(total, schedule, int64_t{1}, std::move(fn));
}

inline int64_t ExecutionCostedBlockCount(int64_t total, const ExecutionWorkCost &cost,
                                         const ExecutionSchedule &fallback,
                                         int64_t block_multiple) {
  if (total <= 0) {
    return 0;
  }
  const ExecutionExecutorView *executor = CurrentExecutionExecutor();
  if (executor == nullptr || executor->run_blocks == nullptr ||
      executor->plan_parallel == nullptr || ExecutionInParallelRegion()) {
    const int64_t blocks = ExecutionBlockCount(total, fallback);
    block_multiple = std::max<int64_t>(block_multiple, 1);
    int64_t block = total / blocks + (total % blocks != 0);
    block += (block_multiple - block % block_multiple) % block_multiple;
    return total / block + (total % block != 0);
  }
  const int64_t participant_limit = std::min(std::max<int64_t>(fallback.max_participants, 1),
                                             std::max<int64_t>(executor->effective_threads, 1));
  const ExecutionParallelPlan plan =
      executor->plan_parallel(executor->context, total, cost, participant_limit,
                              std::max<int64_t>(fallback.preferred_participants, 0));
  const int64_t grain = std::max<int64_t>(plan.grain_size, 1);
  const int64_t participants = std::min(participant_limit, std::max<int64_t>(plan.participants, 1));
  const int64_t num_blocks = std::min(participants, total / grain);
  if (num_blocks <= 1) {
    return 1;
  }

  block_multiple = std::max<int64_t>(block_multiple, 1);
  int64_t block = total / num_blocks + (total % num_blocks != 0);
  block += (block_multiple - block % block_multiple) % block_multiple;
  return total / block + (total % block != 0);
}

template <typename Fn>
void ExecuteCostedRanges(int64_t total, const ExecutionWorkCost &cost,
                         const ExecutionSchedule &fallback, int64_t block_multiple, Fn fn) {
  const int64_t blocks = ExecutionCostedBlockCount(total, cost, fallback, block_multiple);
  if (blocks <= 0) {
    return;
  }
  ExecuteRanges(total, ExecutionSchedule{1, 1, blocks, blocks}, block_multiple, std::move(fn));
}

// Runs ``fn(begin, end, participant)`` over [0, total) with ``participants``
// dispatched blocks that claim ``chunk``-sized ranges from a shared counter.
// Unlike the static split of ExecuteRanges, slower participants (efficiency
// cores, busy SMT siblings) claim fewer ranges, so one straggler does not delay
// the whole operation. ``participant`` is below the admitted participant count
// and identifies per-participant scratch.
template <typename Fn>
void ExecuteDynamicRangesWithIndex(int64_t total, int64_t participants, int64_t chunk, Fn fn) {
  if (total <= 0) {
    return;
  }
  chunk = std::max<int64_t>(chunk, 1);
  const ExecutionExecutorView *executor = CurrentExecutionExecutor();
  participants = std::min({participants, ExecutionThreadCount(), (total + chunk - 1) / chunk});
  if (executor == nullptr || participants <= 1 || ExecutionInParallelRegion()) {
    detail::ExecutionRegionScope region;
    fn(int64_t{0}, total, int64_t{0});
    return;
  }
  std::atomic<int64_t> next{0};
  auto run_block = [&fn, &next, chunk, total](int64_t participant) {
    detail::ExecutionRegionScope region;
    for (int64_t begin = next.fetch_add(chunk, std::memory_order_relaxed); begin < total;
         begin = next.fetch_add(chunk, std::memory_order_relaxed)) {
      fn(begin, std::min(begin + chunk, total), participant);
    }
  };
  using Callable = decltype(run_block);
  executor->run_blocks(
      executor->context, participants, static_cast<void *>(&run_block),
      [](void *context, int64_t block_index) { (*static_cast<Callable *>(context))(block_index); });
}

template <typename Fn>
void ExecuteDynamicRanges(int64_t total, int64_t participants, int64_t chunk, Fn fn) {
  ExecuteDynamicRangesWithIndex(total, participants, chunk,
                                [&fn](int64_t begin, int64_t end, int64_t) { fn(begin, end); });
}

template <typename Fn>
void ExecuteRanges(int64_t total, double cost_per_element, int64_t block_multiple, Fn fn) {
  if (total <= 0) {
    return;
  }
  const ExecutionExecutorView *executor = CurrentExecutionExecutor();
  int64_t num_blocks = ExecutionBlockCount(total, cost_per_element);
  if (executor == nullptr || num_blocks <= 1) {
    detail::ExecutionRegionScope region;
    fn(0, total);
    return;
  }

  block_multiple = std::max<int64_t>(block_multiple, 1);
  int64_t block = (total + num_blocks - 1) / num_blocks;
  block = ((block + block_multiple - 1) / block_multiple) * block_multiple;
  num_blocks = (total + block - 1) / block;

  auto run_block = [&fn, block, total](int64_t index) {
    const int64_t begin = index * block;
    if (begin >= total) {
      return;
    }
    detail::ExecutionRegionScope region;
    fn(begin, std::min(begin + block, total));
  };
  using Callable = decltype(run_block);
  executor->run_blocks(
      executor->context, num_blocks, static_cast<void *>(&run_block),
      [](void *context, int64_t block_index) { (*static_cast<Callable *>(context))(block_index); });
}

template <typename Fn> void ExecuteRanges(int64_t total, double cost_per_element, Fn fn) {
  ExecuteRanges(total, cost_per_element, int64_t{1}, std::move(fn));
}

template <typename Fn> void ExecuteRanges(int64_t total, Fn fn) {
  ExecuteRanges(total, 1.0, int64_t{1}, std::move(fn));
}

} // namespace ml_cpu_compute
