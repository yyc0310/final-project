#ifndef PLATFORM_SW_APP_BERT_MATMUL_H_
#define PLATFORM_SW_APP_BERT_MATMUL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "cbo.h"
#include "cfu.h"

namespace bert_accel {

constexpr int kMaxDepth = 4096;
constexpr int kLanes = 4;
constexpr uintptr_t kDdrStart = 0x60000000;
constexpr uintptr_t kDdrEnd = 0x70000000;
constexpr uintptr_t kCacheLine = 32;

inline void Clean(const void* data, size_t bytes) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(data);
  for (uintptr_t line = address & ~(kCacheLine - 1);
       line < address + bytes; line += kCacheLine) {
    cbo_clean(reinterpret_cast<const void*>(line));
  }
}

inline bool Direct(const int8_t* data, int rows, int depth) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(data);
  return (address & 3) == 0 && (depth & 3) == 0 &&
         address >= kDdrStart && address < kDdrEnd &&
         static_cast<uint64_t>(rows) * depth <= kDdrEnd - address;
}

inline const int8_t* DmaRow(const int8_t* row, int depth, bool direct,
                           int8_t* scratch) {
  if (direct) return row;
  std::memcpy(scratch, row, depth);
  std::memset(scratch + depth, 0, (4 - (depth & 3)) & 3);
  Clean(scratch, (depth + 3) & ~3);
  return scratch;
}

// A and B contain contiguous vectors. Each B quartet stays in the NPU for
// every row in A. The output callback is rerun by the caller on command error.
template <class Store>
bool TryMatrix(const int8_t* a, const int8_t* b, int a_rows, int b_rows,
               int depth, int a_offset, int b_offset, Store store) {
#if BERT_USE_NPU && !defined(CFU_SOFTWARE_DEFINED) && \
    (defined(__riscv) || defined(BERT_NPU_HOST_TEST))
  if (depth < 4 || depth > kMaxDepth || a_rows <= 0 || b_rows <= 0 ||
      a_offset < -128 || a_offset > 128 || b_offset < -128 || b_offset > 128) {
    return false;
  }
  const uint32_t offsets = (static_cast<uint32_t>(a_offset) & 511) |
                           ((static_cast<uint32_t>(b_offset) & 511) << 9);
  if (cfu_op0_hw(16, depth, offsets)) return false;

  // Bare-metal TFLM invocation is single threaded. This staging buffer is used
  // only for unaligned or short-tail vectors and owned exclusively by this call.
  alignas(kCacheLine) static int8_t scratch[kMaxDepth];
  const bool direct_a = Direct(a, a_rows, depth);
  const bool direct_b = Direct(b, b_rows, depth);
  if (direct_a) Clean(a, static_cast<size_t>(a_rows) * depth);
  if (direct_b) Clean(b, static_cast<size_t>(b_rows) * depth);

  for (int first = 0; first < b_rows; first += kLanes) {
    const int lanes = std::min(kLanes, b_rows - first);
    for (int lane = 0; lane < lanes; ++lane) {
      const auto* row = DmaRow(b + (first + lane) * depth, depth,
                               direct_b, scratch);
      if (cfu_op0_hw(18, row, lane)) return false;
    }
    for (int i = 0; i < a_rows; ++i) {
      const auto* row = DmaRow(a + i * depth, depth, direct_a, scratch);
      if (cfu_op0_hw(17, row, 0) || cfu_op0_hw(19, lanes - 1, 0)) {
        return false;
      }
      for (int lane = 0; lane < lanes; ++lane) {
        store(i, first + lane, static_cast<int32_t>(cfu_op0_hw(20, lane, 0)));
      }
    }
  }
  return true;
#else
  (void)a;
  (void)b;
  (void)a_rows;
  (void)b_rows;
  (void)depth;
  (void)a_offset;
  (void)b_offset;
  (void)store;
  return false;
#endif
}

}  // namespace bert_accel

#endif  // PLATFORM_SW_APP_BERT_MATMUL_H_
