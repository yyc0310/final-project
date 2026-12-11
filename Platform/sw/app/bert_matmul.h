#ifndef PLATFORM_SW_APP_BERT_MATMUL_H_
#define PLATFORM_SW_APP_BERT_MATMUL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>

#include "cbo.h"
#include "cfu.h"
#include "bert_gemm_v2.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace bert_accel {

// Production selectors. Explicitly disabling v2 preserves all legacy modes.
// Host tests can select each operator independently in a single binary.
#ifndef BERT_USE_NPU_V2_FC
#define BERT_USE_NPU_V2_FC 1
#endif
#ifndef BERT_USE_NPU_V2_BMM
#define BERT_USE_NPU_V2_BMM 1
#endif
#if BERT_NPU_RUNTIME_V2_MODE
inline bool& V2FCMode() { static bool enabled = BERT_USE_NPU_V2_FC; return enabled; }
inline bool& V2BMMMode() { static bool enabled = BERT_USE_NPU_V2_BMM; return enabled; }
#endif

#if defined(BERT_NPU_HOST_TEST)
// Native allocations are not DDR. The harness registers REAL backing memory,
// including arena/model padding; never manufacture bounds from pointer starts.
inline gemm_v2::Memory* HostMemoryWindows() {
  static gemm_v2::Memory windows[8]; return windows;
}
inline void SetHostMemory(unsigned slot, const void* p, uint64_t bytes) {
  if (slot < 8) HostMemoryWindows()[slot] = gemm_v2::Memory(p, bytes);
}
#endif
inline gemm_v2::Memory DmaMemory(const void* p) {
#if defined(__riscv)
  (void)p;
  // Bare-metal linker.ld maps the whole DDR window. Invocation is synchronous
  // and single threaded; no interrupt/other DMA may access these owned lines.
  return gemm_v2::Memory(reinterpret_cast<const void*>(0x60000000u), 0x10000000u);
#elif defined(BERT_NPU_HOST_TEST)
  const uintptr_t address = reinterpret_cast<uintptr_t>(p);
  for (unsigned i = 0; i < 8; ++i) {
    const auto& memory = HostMemoryWindows()[i];
    if (address >= memory.begin && address - memory.begin < memory.bytes)
      return memory;
  }
  return gemm_v2::Memory();
#else
  (void)p; return gemm_v2::Memory();
#endif
}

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
  if (complete) gemm_v2::RecordLegacy();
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

// Return false directly to the existing operator's reference loops on ANY v2
// rejection/failure. In particular a failed RUN never retries legacy DMA over
// partially written output. FC recomputes the whole output; BMM one batch.
inline bool TrySelectedMatrix(
    const int8_t* a, const int8_t* b, int m, int n, int k,
    const tflite::FullyConnectedParams& params, const int32_t* bias,
    int8_t* output, gemm_v2::Operator op, bool allow_row_writeback = false) {
#if BERT_USE_NPU && !defined(CFU_SOFTWARE_DEFINED) && \
    (defined(__riscv) || defined(BERT_NPU_HOST_TEST))
#if BERT_NPU_RUNTIME_V2_MODE
  const bool enabled = op == gemm_v2::Operator::kFC ? V2FCMode() : V2BMMMode();
#else
  const bool enabled = op == gemm_v2::Operator::kFC ? BERT_USE_NPU_V2_FC : BERT_USE_NPU_V2_BMM;
#endif
  if (enabled) {
    gemm_v2::Job job;
    job.a = a; job.b = b; job.c = output; job.bias = bias;
    job.m = m; job.n = n; job.k = k;
    job.a_stride = job.b_stride = k > 0 ? uint64_t(k) : 0;
    job.c_stride = n > 0 ? uint64_t(n) : 0;
    job.a_offset = params.input_offset; job.b_offset = params.weights_offset;
    job.multiplier = params.output_multiplier; job.shift = params.output_shift;
    job.zero_point = params.output_offset;
    job.minimum = params.quantized_activation_min;
    job.maximum = params.quantized_activation_max;
    job.has_bias = bias != nullptr; job.op = op;
    job.a_memory = DmaMemory(a); job.b_memory = DmaMemory(b);
    job.c_memory = DmaMemory(output); job.bias_memory = DmaMemory(bias);
    job.exclusive_c_lines = true;
    if (gemm_v2::Execute(job).success()) return true;
#if BERT_GEMM_V2_DIAGNOSTICS
    std::printf("v2 fallback op=%u M=%d N=%d K=%d reason=%s command=%u status=%u\n",
                 unsigned(op), m, n, k, gemm_v2::ReasonName(job.result.reason),
                 job.result.failed_command, job.result.hardware_status);
#if defined(BERT_NPU_HOST_TEST)
    std::printf("v2 memory: A=%p [%llx,+%llu] B=%p [%llx,+%llu] C=%p [%llx,+%llu]\n",
                static_cast<const void*>(a), (unsigned long long)job.a_memory.begin,
                (unsigned long long)job.a_memory.bytes, static_cast<const void*>(b),
                (unsigned long long)job.b_memory.begin, (unsigned long long)job.b_memory.bytes,
                static_cast<void*>(output), (unsigned long long)job.c_memory.begin,
                (unsigned long long)job.c_memory.bytes);
#endif
#endif
    gemm_v2::RecordReference();
    return false;
  }
#endif
  const bool complete = TryMatrix(a, b, m, n, k, params.input_offset,
                                  params.weights_offset, params, bias, output,
                                  allow_row_writeback);
  if (!complete) {
    gemm_v2::RecordReference();
#if BERT_USE_NPU && !defined(CFU_SOFTWARE_DEFINED)
    gemm_v2::Count(gemm_v2::Counters().reasons[unsigned(gemm_v2::Reason::kLegacyFailure)]);
#else
    gemm_v2::Count(gemm_v2::Counters().reasons[unsigned(gemm_v2::Reason::kDisabled)]);
#endif
  }
  return complete;
}

}  // namespace bert_accel

#endif  // PLATFORM_SW_APP_BERT_MATMUL_H_
