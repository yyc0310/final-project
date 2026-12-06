#ifndef PLATFORM_SW_APP_BERT_MATMUL_H_
#define PLATFORM_SW_APP_BERT_MATMUL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "cbo.h"
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace bert_accel {

constexpr int kMaxDepth = 4096;
constexpr int kLanes = 4;
constexpr uintptr_t kDdrStart = 0x60000000;
constexpr uintptr_t kDdrEnd = 0x70000000;
constexpr uintptr_t kCacheLine = 32;

struct WritebackStats {
  unsigned completed;
  unsigned failed;
};

inline WritebackStats& WritebackCounters() {
  static WritebackStats counters{};
  return counters;
}

#if BERT_NPU_RUNTIME_WRITEBACK_MODE
inline bool& FusedWritebackMode() {
  static bool fused = false;
  return fused;
}
#endif

#if BERT_USE_NPU_ROW_WRITEBACK && (BERT_NPU_RUNTIME_ROW_WRITEBACK || defined(BERT_NPU_HOST_TEST))
inline bool& RowWritebackMode() {
  static bool enabled = false;
  return enabled;
}
#endif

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

inline void Invalidate(const void* data, size_t bytes) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(data);
  for (uintptr_t line = address & ~(kCacheLine - 1);
       line < address + bytes; line += kCacheLine) {
    cbo_invalidate(reinterpret_cast<const void*>(line));
  }
}

inline bool ConfigureWriteback(const tflite::FullyConnectedParams& params,
                               int8_t* output, size_t bytes) {
#if BERT_USE_NPU_WRITEBACK && !TFLITE_SINGLE_ROUNDING
#if !defined(BERT_NPU_HOST_TEST)
  const uintptr_t address = reinterpret_cast<uintptr_t>(output);
  if (address < kDdrStart || address >= kDdrEnd || bytes > kDdrEnd - address) {
    return false;
  }
#endif
  if (params.output_multiplier < 0 ||
      params.output_shift < -31 || params.output_shift > 30 ||
      params.output_offset < -128 || params.output_offset > 127 ||
      params.quantized_activation_min < -128 ||
      params.quantized_activation_max > 127 ||
      params.quantized_activation_min > params.quantized_activation_max) {
    return false;
  }
  const uint32_t packed = static_cast<uint8_t>(params.output_shift) |
      (uint32_t(static_cast<uint8_t>(params.output_offset)) << 8) |
      (uint32_t(static_cast<uint8_t>(params.quantized_activation_min)) << 16) |
      (uint32_t(static_cast<uint8_t>(params.quantized_activation_max)) << 24);
  if (cfu_op0_hw(21, params.output_multiplier, packed)) return false;
  // Clean first to preserve dirty bytes outside the tensor on its edge lines.
  Clean(output, bytes);
  return true;
#else
  (void)params;
  (void)output;
  (void)bytes;
  return false;
#endif
}

// A and B contain contiguous vectors. Each B quartet stays in the NPU for
// every row in A, and its output values are contiguous in one output row.
inline bool TryMatrix(const int8_t* a, const int8_t* b, int a_rows, int b_rows,
                      int depth, int a_offset, int b_offset,
                      const tflite::FullyConnectedParams& params,
                      const int32_t* bias, int8_t* output,
                      bool allow_row_writeback = false) {
#if BERT_USE_NPU && !defined(CFU_SOFTWARE_DEFINED) && \
    (defined(__riscv) || defined(BERT_NPU_HOST_TEST))
  if (depth < 4 || depth > kMaxDepth || a_rows <= 0 || b_rows <= 0 ||
      a_offset < -128 || a_offset > 128 || b_offset < -128 || b_offset > 128) {
    return false;
  }
  const uint32_t offsets = (static_cast<uint32_t>(a_offset) & 511) |
                           ((static_cast<uint32_t>(b_offset) & 511) << 9);
  if (cfu_op0_hw(16, depth, offsets)) return false;

  // Bare-metal TFLM invocation is single threaded. The staging buffer is used
  // for unaligned or short-tail vectors and is owned exclusively by this call.
  alignas(kCacheLine) static int8_t scratch[kMaxDepth];
  const bool direct_a = Direct(a, a_rows, depth);
  const bool direct_b = Direct(b, b_rows, depth);
  if (direct_a) Clean(a, static_cast<size_t>(a_rows) * depth);
  if (direct_b) Clean(b, static_cast<size_t>(b_rows) * depth);

  const size_t output_bytes = static_cast<size_t>(a_rows) * b_rows;
  const bool writeback = ConfigureWriteback(params, output, output_bytes);
#if BERT_NPU_RUNTIME_WRITEBACK_MODE
  const bool fused_writeback = writeback && FusedWritebackMode();
#elif BERT_USE_NPU_FUSED_WRITEBACK
  const bool fused_writeback = writeback;
#endif
  const bool complete = [&]() {
    if (writeback && !bias) {
      for (int lane = 0; lane < kLanes; ++lane) {
        if (cfu_op0_hw(22, lane, 0)) return false;
      }
    }
#if BERT_USE_NPU_ROW_WRITEBACK
#if BERT_NPU_RUNTIME_ROW_WRITEBACK || defined(BERT_NPU_HOST_TEST)
    allow_row_writeback = allow_row_writeback && RowWritebackMode();
#endif
    const bool row_writeback = allow_row_writeback && writeback &&
                               a_rows <= 128 && b_rows > kLanes;
    const int stripe_width = row_writeback ? 64 : b_rows;
#else
    const int stripe_width = b_rows;
#endif
    for (int stripe_first = 0; stripe_first < b_rows;) {
      const int stripe_bytes = std::min(stripe_width, b_rows - stripe_first);
      const int stripe_end = stripe_first + stripe_bytes;
      for (int first = stripe_first; first < stripe_end; first += kLanes) {
        const int lanes = std::min(kLanes, b_rows - first);
        for (int lane = 0; lane < lanes; ++lane) {
          const auto* row = DmaRow(b + (first + lane) * depth, depth,
                                   direct_b, scratch);
          if (cfu_op0_hw(18, row, lane)) return false;
          if (writeback && bias && cfu_op0_hw(22, lane, bias[first + lane])) {
            return false;
          }
        }
        auto* output_row = output;
        for (int i = 0; i < a_rows; ++i, output_row += b_rows) {
          const auto* row = DmaRow(a + i * depth, depth, direct_a, scratch);
          if (cfu_op0_hw(17, row, 0)) return false;
          auto* dst = output_row + first;
#if BERT_USE_NPU_ROW_WRITEBACK
          if (row_writeback) {
            const uint32_t group = (first - stripe_first) / kLanes;
            if (cfu_op0_hw(25, (uint32_t(i) << 4) | group, lanes)) return false;
            continue;
          }
#endif
#if BERT_NPU_RUNTIME_WRITEBACK_MODE || BERT_USE_NPU_FUSED_WRITEBACK
          if (fused_writeback) {
            if (cfu_op0_hw(24, dst, lanes)) return false;
            continue;
          }
#endif
          if (cfu_op0_hw(19, lanes - 1, 0)) return false;
          if (writeback) {
            if (cfu_op0_hw(23, dst, lanes)) return false;
          } else {
            for (int lane = 0; lane < lanes; ++lane) {
              int32_t value = static_cast<int32_t>(cfu_op0_hw(20, lane, 0));
              if (bias) value += bias[first + lane];
              value = tflite::MultiplyByQuantizedMultiplier(
                  value, params.output_multiplier, params.output_shift);
              value += params.output_offset;
              value = std::max(params.quantized_activation_min,
                               std::min(params.quantized_activation_max, value));
              dst[lane] = static_cast<int8_t>(value);
            }
          }
        }
      }
#if BERT_USE_NPU_ROW_WRITEBACK
      if (row_writeback) {
        auto* output_row = output;
        for (int i = 0; i < a_rows; ++i, output_row += b_rows) {
          if (cfu_op0_hw(26, output_row + stripe_first,
                        (uint32_t(i) << 7) | stripe_bytes)) return false;
        }
      }
#endif
      stripe_first = stripe_end;
    }
    return true;
  }();
  // The caller recomputes the entire output on failure, including any bytes
  // already written. Invalidate on both paths after possible DMA writes.
  if (writeback) {
    Invalidate(output, output_bytes);
    auto& counters = WritebackCounters();
    if (complete) ++counters.completed;
    else ++counters.failed;
  }
  return complete;
#else
  (void)a;
  (void)b;
  (void)a_rows;
  (void)b_rows;
  (void)depth;
  (void)a_offset;
  (void)b_offset;
  (void)params;
  (void)bias;
  (void)output;
  return false;
#endif
}

}  // namespace bert_accel

#endif  // PLATFORM_SW_APP_BERT_MATMUL_H_
