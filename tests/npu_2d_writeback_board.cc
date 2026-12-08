#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "cbo.h"
#include "cfu.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {
constexpr unsigned kRows = 2, kColumns = 7, kStrideC = 13;
constexpr unsigned kSliceDepth = 1024;
constexpr unsigned kBoundary = 4096, kStart = kBoundary - 3;
constexpr int kOutputOffset = -5;
constexpr int kMin = -24, kMax = 30;
constexpr int32_t kMultiplier = 1 << 30;
constexpr uint8_t kSentinel = 0x5a;

alignas(32) int8_t a[2][kRows * kSliceDepth];
alignas(32) int8_t b[2][kColumns * kSliceDepth];
alignas(32) int32_t bias[kColumns];
alignas(kBoundary) volatile uint8_t output[2 * kBoundary];

void Clean(const void* data, unsigned bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (unsigned i = 0; i < bytes; i += 32) cbo_clean(p + i);
}

int32_t Accum(unsigned slice, unsigned row, unsigned column, unsigned depth,
              unsigned stride_a, int a_offset, int b_offset) {
  int32_t acc = 0;
  for (unsigned k = 0; k < depth; ++k) {
    acc += (a[slice][row * stride_a + k] + a_offset) *
           (b[slice][column * depth + k] + b_offset);
  }
  return acc;
}

int8_t Quantize(int32_t acc, int shift) {
  const int q = tflite::MultiplyByQuantizedMultiplier(acc, kMultiplier, shift) +
                kOutputOffset;
  return static_cast<int8_t>(std::max(kMin, std::min(kMax, q)));
}

bool CheckGemm(bool split) {
  const unsigned slices = split ? 2 : 1;
  const unsigned depth = split ? kSliceDepth : 9;
  const unsigned stride_a = split ? kSliceDepth : 12;
  const int a_offset = split ? 0 : -2;
  const int b_offset = split ? 0 : 3;
  const int shift = split ? -3 : -1;
  for (unsigned slice = 0; slice < slices; ++slice) {
    for (unsigned row = 0; row < kRows; ++row) {
      for (unsigned k = 0; k < depth; ++k)
        a[slice][row * stride_a + k] =
            (int(5 * row + 3 * k + 7 * slice) % 17) - 8;
    }
    for (unsigned column = 0; column < kColumns; ++column) {
      bias[column] = 17 * int(column) - 39;
      for (unsigned k = 0; k < depth; ++k)
        b[slice][column * depth + k] =
            (int(4 * column + 7 * k + 5 * slice) % 19) - 9;
    }
    Clean(a[slice], kRows * stride_a);
    Clean(b[slice], kColumns * depth);
  }
  Clean(bias, sizeof(bias));
  for (unsigned i = kBoundary - 32; i < kBoundary + 32; ++i)
    output[i] = kSentinel;
  cbo_clean(output + kStart);
  cbo_clean(output + kBoundary);

  const uint32_t offsets = (uint32_t(a_offset) & 511) |
                           ((uint32_t(b_offset) & 511) << 9);
  const uint32_t quant = uint8_t(shift) |
      (uint32_t(uint8_t(kOutputOffset)) << 8) |
      (uint32_t(uint8_t(kMin)) << 16) | (uint32_t(uint8_t(kMax)) << 24);
  uint32_t status = cfu_op0_hw(33, offsets, 0);
  status |= cfu_op0_hw(28, output + kStart, bias);
  status |= cfu_op0_hw(29, stride_a, kStrideC);
  status |= cfu_op0_hw(21, kMultiplier, quant);

  unsigned mismatches = 0;
  for (unsigned slice = 0; slice < slices; ++slice) {
    const bool last = slice + 1 == slices;
    const uint32_t flags = (1u << 0) | (1u << 1) |
                           (slice == 0 ? 1u << 4 : 0) |
                           (last ? 1u << 5 : 0);
    status |= cfu_op0_hw(32, kRows | (kColumns << 16), depth | (flags << 16));
    status |= cfu_op0_hw(27, a[slice], b[slice]);
    if (status != 0) break;
    const uint32_t start = perf_get_mcycle();
    status = cfu_op0_hw(30, 0, 0);
    const uint32_t elapsed = perf_get_mcycle() - start;
    const uint32_t writeback_cycles = cfu_op0_hw(31, 2, 0);
    const uint32_t total_cycles = cfu_op0_hw(31, 4, 0);
    if ((writeback_cycles != 0) != last) ++mismatches;

    for (unsigned row = 0; row < kRows; ++row) {
      for (unsigned column = 0; column < kColumns; ++column) {
        int32_t expected = Accum(0, row, column, depth, stride_a, a_offset, b_offset);
        if (slice == 1)
          expected += Accum(1, row, column, depth, stride_a, a_offset, b_offset);
        if (cfu_op0_hw(20, row, column) != uint32_t(expected)) ++mismatches;
      }
    }

    cbo_invalidate(output + kStart);
    cbo_invalidate(output + kBoundary);
    for (unsigned i = kBoundary - 32; i < kBoundary + 32; ++i) {
      uint8_t expected = kSentinel;
      if (last && i >= kStart) {
        const unsigned row = (i - kStart) / kStrideC;
        const unsigned column = (i - kStart) % kStrideC;
        if (row < kRows && column < kColumns) {
          int32_t acc = bias[column];
          for (unsigned j = 0; j < slices; ++j)
            acc += Accum(j, row, column, depth, stride_a, a_offset, b_offset);
          expected = static_cast<uint8_t>(Quantize(acc, shift));
        }
      }
      const uint8_t actual = output[i];
      if (actual != expected) {
        std::printf("DDR offset %u: expected %u, got %u\n", i,
                    unsigned(expected), unsigned(actual));
        ++mismatches;
      }
    }
    std::printf("K=%u slice %u/%u: status %u, WB cycles %u, core cycles %u, CPU cycles %u\n",
                depth * slices, slice + 1, slices, unsigned(status),
                unsigned(writeback_cycles), unsigned(total_cycles), unsigned(elapsed));
  }
  std::printf("2D GEMM %ux%ux%u, DDR start offset %u, C stride %u, mismatches %u\n",
              kRows, kColumns, depth * slices, kStart, kStrideC, mismatches);
  return status == 0 && mismatches == 0;
}
}  // namespace

int main() {
  const bool single = CheckGemm(false);
  const bool split = CheckGemm(true);
  const bool pass = single && split;
  std::printf("NPU 2D DDR WRITEBACK %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
