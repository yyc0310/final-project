#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "cbo.h"
#include "cfu.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {
constexpr unsigned kRows = 2, kColumns = 7, kDepth = 9;
constexpr unsigned kStrideA = 12, kStrideC = 13;
constexpr unsigned kBoundary = 4096, kStart = kBoundary - 3;
constexpr int kAOffset = -2, kBOffset = 3, kOutputOffset = -5;
constexpr int kMin = -24, kMax = 30, kShift = -1;
constexpr int32_t kMultiplier = 1 << 30;
constexpr uint8_t kSentinel = 0x5a;

alignas(32) int8_t a[kRows][kStrideA];
alignas(32) int8_t b[kColumns][kDepth];
alignas(32) int32_t bias[kColumns];
alignas(kBoundary) volatile uint8_t output[2 * kBoundary];

void Clean(const void* data, unsigned bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (unsigned i = 0; i < bytes; i += 32) cbo_clean(p + i);
}

int8_t Reference(unsigned row, unsigned column) {
  int32_t acc = bias[column];
  for (unsigned k = 0; k < kDepth; ++k) {
    acc += (a[row][k] + kAOffset) * (b[column][k] + kBOffset);
  }
  const int q = tflite::MultiplyByQuantizedMultiplier(acc, kMultiplier, kShift) +
                kOutputOffset;
  return static_cast<int8_t>(std::max(kMin, std::min(kMax, q)));
}
}  // namespace

int main() {
  for (unsigned row = 0; row < kRows; ++row) {
    for (unsigned k = 0; k < kDepth; ++k)
      a[row][k] = (int(5 * row + 3 * k) % 17) - 8;
  }
  for (unsigned column = 0; column < kColumns; ++column) {
    bias[column] = 17 * int(column) - 39;
    for (unsigned k = 0; k < kDepth; ++k)
      b[column][k] = (int(4 * column + 7 * k) % 19) - 9;
  }

  // Initialize and later verify both cache lines touched by the DMA.
  for (unsigned i = kBoundary - 32; i < kBoundary + 32; ++i)
    output[i] = kSentinel;
  Clean(a, sizeof(a));
  Clean(b, sizeof(b));
  Clean(bias, sizeof(bias));
  cbo_clean(output + kStart);
  cbo_clean(output + kBoundary);

  constexpr uint32_t kFlags = (1u << 0) | (1u << 1) | (1u << 4) | (1u << 5);
  constexpr uint32_t kOffsets = (uint32_t(kAOffset) & 511) |
                                ((uint32_t(kBOffset) & 511) << 9);
  constexpr uint32_t kQuant = uint8_t(kShift) |
      (uint32_t(uint8_t(kOutputOffset)) << 8) |
      (uint32_t(uint8_t(kMin)) << 16) | (uint32_t(uint8_t(kMax)) << 24);
  uint32_t status = cfu_op0_hw(32, kRows | (kColumns << 16),
                               kDepth | (kFlags << 16));
  status |= cfu_op0_hw(33, kOffsets, 0);
  status |= cfu_op0_hw(27, a, b);
  status |= cfu_op0_hw(28, output + kStart, bias);
  status |= cfu_op0_hw(29, kStrideA, kStrideC);
  status |= cfu_op0_hw(21, kMultiplier, kQuant);

  const uint32_t start = perf_get_mcycle();
  if (status == 0) status = cfu_op0_hw(30, 0, 0);
  const uint32_t elapsed = perf_get_mcycle() - start;
  const uint32_t writeback_cycles = cfu_op0_hw(31, 2, 0);
  const uint32_t total_cycles = cfu_op0_hw(31, 4, 0);
  cbo_invalidate(output + kStart);
  cbo_invalidate(output + kBoundary);

  unsigned mismatches = 0;
  for (unsigned i = kBoundary - 32; i < kBoundary + 32; ++i) {
    uint8_t expected = kSentinel;
    if (i >= kStart) {
      const unsigned row = (i - kStart) / kStrideC;
      const unsigned column = (i - kStart) % kStrideC;
      if (row < kRows && column < kColumns)
        expected = static_cast<uint8_t>(Reference(row, column));
    }
    const uint8_t actual = output[i];
    if (actual != expected) {
      std::printf("DDR offset %u: expected %u, got %u\n", i,
                  unsigned(expected), unsigned(actual));
      ++mismatches;
    }
  }
  std::printf("2D GEMM %ux%ux%u, DDR start offset %u, C stride %u\n",
              kRows, kColumns, kDepth, kStart, kStrideC);
  std::printf("CFU status %u, mismatches %u, WB cycles %u, core cycles %u, CPU cycles %u\n",
              unsigned(status), mismatches, unsigned(writeback_cycles),
              unsigned(total_cycles), unsigned(elapsed));
  const bool pass = status == 0 && mismatches == 0 && writeback_cycles != 0;
  std::printf("NPU 2D DDR WRITEBACK %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
