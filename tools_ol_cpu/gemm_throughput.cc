// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0
//
// Isolated FP32/FP64/FP16/BF16 GEMM throughput driver.
//
// This tool measures the throughput of the prepared :cpp:class:`GemmPlan`
// engine in isolation, without ONNX Runtime or onnx-light. It answers the
// "isolated C++ driver" question of the Gemm/MatMul roadmap benchmark contract:
// how many GFLOP/s each priority shape sustains on the current machine,
// separately from the operator dispatch and reference-evaluator overhead that
// the Python parity runner (tools_ol_cpu/benchmark_gemm_parity.py) also includes.
//
// It is intentionally not a correctness gate and is not run by ctest. Build it
// with ``-DONNX_LIGHT_CPU_BUILD_BENCHMARKS=ON`` and run the resulting
// ``gemm_throughput [threads] [case substring] [dtype]`` executable. The optional
// dtype selects fp32 or fp64 and reports median seconds as well as throughput.
// Its persistent executor reports the maximum block count used by each plan.
// ``gemm_throughput [threads] prepared_wide fp32`` compares scheduling policies
// on the runtime's packed-only entry point, reusing each packed weight across M.

#include "ml_cpu_compute/math/gemm/gemm_common.h"
#include "ml_cpu_compute/math/gemm/gemm_plan.h"
#include "ml_cpu_compute/math/half_conversion.h"
#include "ml_cpu_compute/math/math.h"
#include "ml_cpu_compute/simd_level.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using ml_cpu_compute::GemmPlan;
using ml_cpu_compute::GemmPlanOptions;

struct ThreadExecutor {
  explicit ThreadExecutor(std::size_t threads) {
    workers.reserve(threads - 1);
    for (std::size_t index = 1; index < threads; ++index) {
      workers.emplace_back([this] { Worker(); });
    }
  }

  ~ThreadExecutor() {
    {
      std::lock_guard lock(mutex);
      stopping = true;
      ++generation;
    }
    start.notify_all();
    for (std::thread &worker : workers) {
      worker.join();
    }
  }

  static void Run(void *context, std::int64_t num_blocks, void *task_context,
                  ml_cpu_compute::ExecutionBlockFn task) {
    auto &self = *static_cast<ThreadExecutor *>(context);
    self.maximum_blocks = std::max(self.maximum_blocks, num_blocks);
    {
      std::lock_guard lock(self.mutex);
      self.next.store(0, std::memory_order_relaxed);
      self.pending = num_blocks;
      self.active_workers = 0;
      self.arrived_workers = 0;
      self.num_blocks = num_blocks;
      self.task_context = task_context;
      self.task = task;
      ++self.generation;
    }
    self.start.notify_all();
    for (;;) {
      const std::int64_t block = self.next.fetch_add(1, std::memory_order_relaxed);
      if (block >= num_blocks) {
        break;
      }
      task(task_context, block);
      std::lock_guard lock(self.mutex);
      --self.pending;
    }
    std::unique_lock lock(self.mutex);
    self.done.wait(lock, [&] {
      return self.pending == 0 && self.active_workers == 0 &&
             self.arrived_workers == static_cast<std::int64_t>(self.workers.size());
    });
  }

  void ResetMetrics() { maximum_blocks = 1; }

  void Worker() {
    std::size_t observed_generation = 0;
    for (;;) {
      std::int64_t local_num_blocks;
      void *local_task_context;
      ml_cpu_compute::ExecutionBlockFn local_task;
      {
        std::unique_lock lock(mutex);
        start.wait(lock, [&] { return stopping || generation != observed_generation; });
        if (stopping) {
          return;
        }
        observed_generation = generation;
        local_num_blocks = num_blocks;
        local_task_context = task_context;
        local_task = task;
        ++active_workers;
        ++arrived_workers;
      }
      for (;;) {
        const std::int64_t block = next.fetch_add(1, std::memory_order_relaxed);
        if (block >= local_num_blocks) {
          break;
        }
        local_task(local_task_context, block);
        std::lock_guard lock(mutex);
        --pending;
      }
      {
        std::lock_guard lock(mutex);
        --active_workers;
        done.notify_one();
      }
    }
  }

  std::vector<std::thread> workers;
  std::mutex mutex;
  std::condition_variable start;
  std::condition_variable done;
  std::atomic<std::int64_t> next{0};
  std::size_t generation = 0;
  std::int64_t pending = 0;
  std::int64_t active_workers = 0;
  std::int64_t arrived_workers = 0;
  std::int64_t num_blocks = 0;
  void *task_context = nullptr;
  ml_cpu_compute::ExecutionBlockFn task = nullptr;
  bool stopping = false;
  std::int64_t maximum_blocks = 1;
};

struct GemmCase {
  const char *name;
  std::size_t m;
  std::size_t n;
  std::size_t k;
  bool trans_a = false;
  bool trans_b = false;
  bool constant_b = false;
};

// Mirrors the priority shapes covered by tools_ol_cpu/benchmark_gemm_parity.py, with a
// few extra square sizes so the large-matrix sustain from 512 to 2048 is
// visible at a glance.
constexpr GemmCase kCases[] = {
    {"direct", 32, 128, 16},
    {"tiny_dynamic", 1, 64, 64},
    {"square_128", 128, 128, 128},
    {"square_256", 256, 256, 256},
    {"square_512", 512, 512, 512},
    {"square_1024", 1024, 1024, 1024},
    {"square_2048", 2048, 2048, 2048},
    {"skinny_m_gemv", 1, 1024, 1024},
    {"dashboard_gemv_4096", 1, 4096, 4096},
    {"dashboard_wide_8192", 128, 8192, 128},
    {"dashboard_wide_16384", 128, 16384, 128},
    {"dashboard_wide_tail", 127, 8193, 129},
    {"dashboard_skinny_n", 1024, 1, 1024},
    {"dashboard_skinny_n3", 1024, 3, 1024},
    {"dashboard_skinny_n7", 1024, 7, 1024},
    {"dashboard_gemv_1024", 1, 1024, 1024},
    {"skinny_n", 1024, 1, 1024},
    {"large_k_1024", 32, 32, 1024},
    {"large_k", 32, 32, 4096},
    {"large_k_8192", 32, 32, 8192},
    {"trans_a_128", 128, 128, 128, true, false, false},
    {"trans_b_128", 128, 128, 128, false, true, false},
    {"transformer_proj", 128, 3072, 768, false, false, true},
    {"qwen_lm_head", 128, 32000, 512, false, false, true},
    {"qwen_lm_head_dynamic", 128, 32000, 512, false, false, false},
    {"qwen_lm_head_tail", 128, 32016, 512, false, false, true},
    {"qwen_qkv", 128, 1024, 512, false, false, true},
    {"qwen_attention_out", 128, 512, 512, false, false, true},
    {"qwen_gate", 128, 1376, 512, false, false, true},
    {"qwen_up", 128, 1376, 512, false, false, true},
    {"qwen_down", 128, 512, 1376, false, false, true},
    {"qwen_decode_lm_head", 1, 32000, 512, false, false, true},
    {"qwen_decode_lm_head_tail", 1, 32016, 512, false, false, true},
    {"qwen_small_m_lm_head", 12, 32000, 512, false, false, true},
    {"qwen_small_m_lm_head_tail", 12, 32016, 512, false, false, true},
};

std::size_t RepeatCount(const GemmCase &c) {
  const std::uint64_t operations = std::uint64_t{2} * c.m * c.n * c.k;
  const std::uint64_t target = 400'000'000ull;
  return static_cast<std::size_t>(std::max<std::uint64_t>(
      5, std::min<std::uint64_t>(51, target / std::max<std::uint64_t>(1, operations))));
}

void MeasurePreparedWide(ThreadExecutor &executor) {
  constexpr std::size_t k = 512;
  constexpr const char *policies[] = {"generic", "columns", "rows", "dynamic_rows"};
  for (const std::size_t n : {32000u, 32016u}) {
    // The source is retained only for the old generic-dispatch baseline.
    std::vector<float> b(k * n);
    std::mt19937 rng(0x5eed5eedu);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float &value : b) {
      value = dist(rng);
    }
    const auto packed = ml_cpu_compute::detail::PackGemmWideB(n, k, b.data());
    for (const std::size_t m : {1u, 4u, 12u, 128u, 384u, 768u}) {
      std::vector<float> a(m * k), y(m * n);
      for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 32.0f;
      }
      const std::vector<std::size_t> a_shape =
          m == 384 ? std::vector<std::size_t>{3, 128, k} : std::vector<std::size_t>{m, k};
      const std::vector<std::size_t> b_shape{k, n};
      const ml_cpu_compute::MatMulPlan<float> generic(a_shape, b_shape);
      const std::size_t mr = generic.gemm_plan().blocking().mr;
      const auto run = [&](std::size_t policy) {
        if (policy == 0) {
          generic.Execute(a.data(), b.data(), y.data());
        } else if (policy == 1) {
          ml_cpu_compute::detail::GemmWidePreparedB(m, n, k, 1, a.data(), packed.data(), 0, nullptr,
                                                    y.data(), mr);
        } else if (policy == 2) {
          const std::int64_t tiles = static_cast<std::int64_t>((m + mr - 1) / mr);
          ml_cpu_compute::ExecuteRanges(
              tiles, static_cast<double>(mr) * n * k / ml_cpu_compute::kGemmFmasPerParallelWorkUnit,
              [&](std::int64_t begin, std::int64_t end) {
                const std::size_t row = static_cast<std::size_t>(begin) * mr;
                const std::size_t rows = std::min(m, static_cast<std::size_t>(end) * mr) - row;
                ml_cpu_compute::detail::GemmWidePreparedB(rows, n, k, 1, a.data() + row * k,
                                                          packed.data(), 0, nullptr,
                                                          y.data() + row * n, mr);
              });
        } else {
          const std::int64_t tasks = static_cast<std::int64_t>((m + mr - 1) / mr);
          const std::int64_t participants = ml_cpu_compute::ExecutionBlockCount(
              tasks,
              static_cast<double>(mr) * n * k / ml_cpu_compute::kGemmFmasPerParallelWorkUnit);
          std::atomic<std::int64_t> next{participants};
          ml_cpu_compute::ExecuteRanges(
              participants, ml_cpu_compute::ExecutionSchedule{2, 1, participants},
              [&](std::int64_t begin, std::int64_t end) {
                const auto task = [&](std::int64_t index) {
                  const std::size_t row = static_cast<std::size_t>(index) * mr;
                  ml_cpu_compute::detail::GemmWidePreparedB(std::min(mr, m - row), n, k, 1,
                                                            a.data() + row * k, packed.data(), 0,
                                                            nullptr, y.data() + row * n, mr);
                };
                for (std::int64_t index = begin; index < end; ++index) {
                  task(index);
                }
                for (std::int64_t index = next.fetch_add(1); index < tasks;
                     index = next.fetch_add(1)) {
                  task(index);
                }
              });
        }
      };
      std::vector<float> expected;
      std::vector<double> samples[4];
      std::int64_t blocks[4] = {1, 1, 1, 1};
      for (std::size_t iteration = 0; iteration < 24; ++iteration) {
        for (std::size_t offset = 0; offset < 4; ++offset) {
          const std::size_t policy = (iteration + offset) % 4;
          if (iteration < 3) {
            std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());
          }
          executor.ResetMetrics();
          const auto start = std::chrono::steady_clock::now();
          run(policy);
          const double seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
          blocks[policy] = executor.maximum_blocks;
          if (iteration == 0 && policy == 0) {
            expected = y;
          }
          if (iteration < 3) {
            for (std::size_t i = 0; i < y.size(); ++i) {
              if (!(std::abs(y[i] - expected[i]) <= 1e-4f)) {
                throw std::runtime_error("prepared wide scheduling result mismatch");
              }
            }
          } else {
            samples[policy].push_back(seconds);
          }
        }
      }
      for (std::size_t policy = 0; policy < 4; ++policy) {
        auto &seconds = samples[policy];
        std::sort(seconds.begin(), seconds.end());
        std::printf(
            "prepared_wide policy=%s M=%zu N=%zu K=%zu batches=%d MR=%zu seconds=%.9g blocks=%lld "
            "prepared_bytes=%zu\n",
            policies[policy], m, n, k, m == 384 ? 3 : 1, mr, seconds[seconds.size() / 2],
            static_cast<long long>(blocks[policy]), packed.size() * sizeof(float));
      }
    }
  }
}

template <typename T>
double MeasureGflops(const GemmCase &c, std::size_t *useful_threads, ThreadExecutor *executor,
                     std::int64_t *actual_blocks, double *p90_seconds = nullptr,
                     bool *prepared_b = nullptr, double *preparation_seconds = nullptr) {
  std::mt19937 rng(0x5eed5eedu);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<T> a(c.m * c.k);
  std::vector<T> b(c.k * c.n);
  std::vector<T> y(c.m * c.n);
  for (T &value : a) {
    value = static_cast<T>(dist(rng));
  }
  for (T &value : b) {
    value = static_cast<T>(dist(rng));
  }

  ml_cpu_compute::GemmPlanOptions<T> options;
  options.trans_a = c.trans_a;
  options.trans_b = c.trans_b;
  options.m = c.m;
  options.n = c.n;
  options.k = c.k;
  options.alpha = T(1);
  options.beta = T(0);
  if (c.constant_b) {
    options.constant_b = std::span<const T>(b.data(), b.size());
  }
  const auto preparation_start = std::chrono::steady_clock::now();
  const ml_cpu_compute::GemmPlan<T> plan(options);
  if (preparation_seconds != nullptr) {
    *preparation_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - preparation_start).count();
  }
  *useful_threads = plan.useful_threads();
  if (prepared_b != nullptr) {
    *prepared_b = plan.has_prepared_b();
  }
  executor->ResetMetrics();

  const auto run = [&]() {
    if (c.constant_b) {
      plan.Execute(a.data(), nullptr, y.data());
    } else {
      plan.Execute(a.data(), b.data(), nullptr, y.data());
    }
  };

  for (int warmup = 0; warmup < 3; ++warmup) {
    run();
  }

  const std::size_t repeat = RepeatCount(c);
  std::vector<double> seconds;
  seconds.reserve(repeat);
  for (std::size_t iteration = 0; iteration < repeat; ++iteration) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const auto stop = std::chrono::steady_clock::now();
    seconds.push_back(std::chrono::duration<double>(stop - start).count());
  }
  std::sort(seconds.begin(), seconds.end());
  const double median = seconds[seconds.size() / 2];
  if (p90_seconds != nullptr) {
    *p90_seconds = seconds[(9 * seconds.size() + 9) / 10 - 1];
  }
  const double operations =
      2.0 * static_cast<double>(c.m) * static_cast<double>(c.n) * static_cast<double>(c.k);
  *actual_blocks = executor->maximum_blocks;
  return operations / median / 1e9;
}

// Isolated throughput of the FP16/BF16 convert-while-packing path
// (:cpp:func:`GemmHalfWithEpilogue`). Inputs are raw half-precision bit
// patterns derived from random float32 values; the reduction accumulates in
// float32 and the epilogue narrows the result back to the half format, so the
// figure includes the per-element input conversion done during packing.
template <bool Bfloat16>
double MeasureHalfGflops(const GemmCase &c, ThreadExecutor *executor, std::int64_t *actual_blocks,
                         double *p90_seconds = nullptr) {
  std::mt19937 rng(0x5eed5eedu);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const auto narrow = [](float value) {
    return Bfloat16 ? ml_cpu_compute::detail::FloatToBFloat16Bits(value)
                    : ml_cpu_compute::detail::FloatToFloat16Bits(value);
  };
  std::vector<std::uint16_t> a(c.m * c.k);
  std::vector<std::uint16_t> b(c.k * c.n);
  std::vector<std::uint16_t> out(c.m * c.n);
  std::vector<float> workspace(c.m * c.n);
  for (std::uint16_t &value : a) {
    value = narrow(dist(rng));
  }
  for (std::uint16_t &value : b) {
    value = narrow(dist(rng));
  }

  ml_cpu_compute::GemmEpilogue<float> epilogue;
  epilogue.output_conversion = Bfloat16 ? ml_cpu_compute::GemmOutputConversion::kBFloat16
                                        : ml_cpu_compute::GemmOutputConversion::kFloat16;
  epilogue.converted_output = out.data();
  ml_cpu_compute::GemmHalfPlanOptions options;
  options.is_bfloat16 = Bfloat16;
  options.trans_a = c.trans_a;
  options.trans_b = c.trans_b;
  options.m = c.m;
  options.n = c.n;
  options.k = c.k;
  const ml_cpu_compute::GemmHalfPlan plan(options);
  executor->ResetMetrics();

  const auto run = [&]() { plan.Execute(a.data(), b.data(), epilogue, workspace.data()); };

  for (int warmup = 0; warmup < 3; ++warmup) {
    run();
  }

  const std::size_t repeat = RepeatCount(c);
  std::vector<double> seconds;
  seconds.reserve(repeat);
  for (std::size_t iteration = 0; iteration < repeat; ++iteration) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const auto stop = std::chrono::steady_clock::now();
    seconds.push_back(std::chrono::duration<double>(stop - start).count());
  }
  std::sort(seconds.begin(), seconds.end());
  const double median = seconds[seconds.size() / 2];
  if (p90_seconds != nullptr) {
    *p90_seconds = seconds[(9 * seconds.size() + 9) / 10 - 1];
  }
  *actual_blocks = executor->maximum_blocks;
  const double operations =
      2.0 * static_cast<double>(c.m) * static_cast<double>(c.n) * static_cast<double>(c.k);
  return operations / median / 1e9;
}

const char *SimdName(ml_cpu_compute::SimdLevel level) {
  switch (level) {
  case ml_cpu_compute::SimdLevel::kNone:
    return "scalar";
  case ml_cpu_compute::SimdLevel::kSSE2:
    return "SSE2";
  case ml_cpu_compute::SimdLevel::kAVX:
    return "AVX";
  case ml_cpu_compute::SimdLevel::kAVX2:
    return "AVX2";
  case ml_cpu_compute::SimdLevel::kAVX512:
    return "AVX-512";
  }
  return "unknown";
}

const char *MicroarchitectureName(ml_cpu_compute::GemmMicroarchitecture microarchitecture) {
  switch (microarchitecture) {
  case ml_cpu_compute::GemmMicroarchitecture::kGeneric:
    return "generic";
  case ml_cpu_compute::GemmMicroarchitecture::kIntelCore:
    return "intel-core";
  case ml_cpu_compute::GemmMicroarchitecture::kAmdZen:
    return "amd-zen";
  }
  return "unknown";
}

} // namespace

int main(int argc, char **argv) {
  const std::size_t threads =
      argc > 1 ? static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10)) : 1;
  if (threads == 0) {
    std::fprintf(stderr, "thread count must be positive\n");
    return 2;
  }
  ThreadExecutor executor(threads);
  ml_cpu_compute::ExecutionExecutorView executor_view{&executor, static_cast<std::int64_t>(threads),
                                                      &ThreadExecutor::Run};
  ml_cpu_compute::ExecutionExecutorScope executor_scope(&executor_view);
  const ml_cpu_compute::SimdLevel level = ml_cpu_compute::EffectiveGemmSimdLevel();
  const bool has_fma = ml_cpu_compute::CpuSupportsFma();
  const ml_cpu_compute::GemmMicroarchitecture microarchitecture =
      ml_cpu_compute::detail::DetectGemmMicroarchitecture();
  const std::size_t register_rows =
      ml_cpu_compute::detail::SelectGemmRegisterRowsForMicroarchitecture(level, has_fma,
                                                                         microarchitecture);

  std::printf("SIMD level: %s  FMA: %s  microarchitecture: %s  register rows: %zu  threads: %zu\n",
              SimdName(level), has_fma ? "yes" : "no", MicroarchitectureName(microarchitecture),
              register_rows, threads);
  if (argc > 3 && std::string(argv[2]) == "prepared_wide" && std::string(argv[3]) == "fp32") {
    MeasurePreparedWide(executor);
    return 0;
  }
  if (argc <= 3) {
    std::printf("%-18s %6s %6s %6s %8s %10s %14s %8s %10s %14s %14s %14s\n", "case", "M", "N", "K",
                "fp32 thr", "fp32 blocks", "fp32 GFLOP/s", "fp64 thr", "fp64 blocks",
                "fp64 GFLOP/s", "fp16 GFLOP/s", "bf16 GFLOP/s");
  }

  for (const GemmCase &c : kCases) {
    if (argc > 2 && std::string(c.name).find(argv[2]) == std::string::npos) {
      continue;
    }
    if (argc > 3) {
      std::size_t useful_threads = 0;
      std::int64_t blocks = 1;
      double p90_seconds = 0;
      double preparation_seconds = 0;
      bool prepared_b = false;
      const std::string dtype(argv[3]);
      if (dtype != "fp32" && dtype != "fp64" && dtype != "fp16" && dtype != "bf16") {
        std::fprintf(stderr, "dtype must be fp32, fp64, fp16 or bf16\n");
        return 2;
      }
      const double gflops =
          dtype == "fp32"   ? MeasureGflops<float>(c, &useful_threads, &executor, &blocks,
                                                   &p90_seconds, &prepared_b, &preparation_seconds)
          : dtype == "fp64" ? MeasureGflops<double>(c, &useful_threads, &executor, &blocks,
                                                    &p90_seconds, &prepared_b, &preparation_seconds)
          : dtype == "fp16" ? MeasureHalfGflops<false>(c, &executor, &blocks, &p90_seconds)
                            : MeasureHalfGflops<true>(c, &executor, &blocks, &p90_seconds);
      const double seconds = 2.0 * c.m * c.n * c.k / (gflops * 1e9);
      std::printf("%s %s M=%zu N=%zu K=%zu seconds=%.9g p90=%.9g GFLOP/s=%.3f blocks=%lld "
                  "prepared_b=%s prepared_bytes=%zu preparation_seconds=%.9g\n",
                  c.name, dtype.c_str(), c.m, c.n, c.k, seconds, p90_seconds, gflops,
                  static_cast<long long>(blocks), prepared_b ? "yes" : "no",
                  c.constant_b && (dtype == "fp32" || dtype == "fp64")
                      ? c.k * c.n * (dtype == "fp32" ? sizeof(float) : sizeof(double))
                      : std::size_t{0},
                  preparation_seconds);
      continue;
    }
    std::size_t fp32_threads = 0;
    std::size_t fp64_threads = 0;
    std::int64_t fp32_blocks = 1;
    std::int64_t fp64_blocks = 1;
    const double fp32 = MeasureGflops<float>(c, &fp32_threads, &executor, &fp32_blocks);
    const double fp64 = MeasureGflops<double>(c, &fp64_threads, &executor, &fp64_blocks);
    std::int64_t half_blocks = 1;
    const double fp16 = MeasureHalfGflops<false>(c, &executor, &half_blocks);
    const double bf16 = MeasureHalfGflops<true>(c, &executor, &half_blocks);
    std::printf("%-18s %6zu %6zu %6zu %8zu %10lld %14.2f %8zu %10lld %14.2f %14.2f %14.2f\n",
                c.name, c.m, c.n, c.k, fp32_threads, static_cast<long long>(fp32_blocks), fp32,
                fp64_threads, static_cast<long long>(fp64_blocks), fp64, fp16, bf16);
  }
  return 0;
}
