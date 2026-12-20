// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Writes deterministic seed corpora for the fuzz harnesses:
//
//   make_fuzz_seeds <fuzz_kernels dir> <fuzz_compute_isa dir>
//
// The first byte of every input selects the operator or routine, so each
// seed set covers every selector with a few structure variants: zero bytes
// (smallest shapes), all-ones bytes (widest shapes and alternative flags), and
// a mixed pattern reaching vector tails and broadcasting.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Must cover the number of operators in fuzz_kernels.cc and routines in
// fuzz_compute_isa.cc; selectors wrap around, so larger values are harmless.
constexpr int kKernelSelectors = 64;
constexpr int kIsaSelectors = 8;

std::vector<std::vector<uint8_t>> Variants(int selector) {
  std::vector<std::vector<uint8_t>> variants;
  variants.push_back(std::vector<uint8_t>(32, 0));
  variants.push_back(std::vector<uint8_t>(48, 0xff));
  std::vector<uint8_t> mixed(96);
  for (std::size_t i = 0; i < mixed.size(); ++i) {
    mixed[i] =
        static_cast<uint8_t>((i * 37 + static_cast<std::size_t>(selector) * 11 + 193) & 0xff);
  }
  variants.push_back(mixed);
  for (auto &variant : variants) {
    variant.insert(variant.begin(), static_cast<uint8_t>(selector));
  }
  return variants;
}

bool WriteSeeds(const std::filesystem::path &directory, int selectors) {
  std::filesystem::create_directories(directory);
  for (int selector = 0; selector < selectors; ++selector) {
    const auto variants = Variants(selector);
    for (std::size_t v = 0; v < variants.size(); ++v) {
      const auto path = directory / ("seed_" + std::to_string(selector) + "_" + std::to_string(v));
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char *>(variants[v].data()),
                static_cast<std::streamsize>(variants[v].size()));
      if (!out) {
        std::fprintf(stderr, "cannot write %s\n", path.string().c_str());
        return false;
      }
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <fuzz_kernels dir> <fuzz_compute_isa dir>\n", argv[0]);
    return 2;
  }
  return WriteSeeds(argv[1], kKernelSelectors) && WriteSeeds(argv[2], kIsaSelectors) ? 0 : 1;
}
