#ifndef PLATFORM_SW_APP_BERT_GEMM_V2_H_
#define PLATFORM_SW_APP_BERT_GEMM_V2_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "bert_cfu_v2.h"
#include "cbo.h"

namespace bert_accel {
namespace gemm_v2 {

// Full independent matrices only. No retained state, software tiling, external
// K slices, A reuse, or timeout. RUN is blocking through the final AXI response.
// Caller supplies truthful accessible memory windows (not just tensor starts).
// The entire C cache envelope, including gaps/edge bytes, must be exclusively
// owned until completion. Sources stay immutable; no CPU/interrupt/other DMA
// accesses the owned lines during execution. Native CBO is only a no-op.
struct Memory {
  uintptr_t begin = 0;
  uint64_t bytes = 0;
  Memory() = default;
  Memory(const void* p, uint64_t size)
      : begin(reinterpret_cast<uintptr_t>(p)), bytes(size) {}
};

enum class Reason : unsigned {
  kNone, kDimensions, kShape, kOffsets, kQuantization, kStride,
  kAddressOverflow, kSpan, kBias, kAlias, kOwnership, kArithmetic,
  kConfiguration, kRun, kDisabled, kLegacyFailure, kCount
};
inline const char* ReasonName(Reason r) {
  static const char* const names[] = {
    "none", "dimensions", "shape", "offsets", "quantization", "stride",
    "address-overflow", "span", "bias", "alias", "ownership", "arithmetic",
    "configuration", "run-potential-partial-output", "disabled", "legacy-failure"
  };
  return unsigned(r) < unsigned(Reason::kCount) ? names[unsigned(r)] : "unknown";
}
enum class State { kUnsupported, kConfigurationFailed, kPotentialPartialOutput,
                   kSuccess };
enum class Operator : unsigned { kOther, kFC, kBMM };
struct Result {
  State state = State::kUnsupported;
  Reason reason = Reason::kNone;
  cfu_v2::Status hardware_status = 0;
  unsigned failed_command = 0;
  bool success() const { return state == State::kSuccess; }
};
struct Job {
  const int8_t* a = nullptr;
  const int8_t* b = nullptr;  // [N][K], implicit row stride K; A * B transpose.
  int8_t* c = nullptr;
  const int32_t* bias = nullptr;
  int64_t m = 0, n = 0, k = 0;
  uint64_t a_stride = 0, b_stride = 0, c_stride = 0;
  int32_t a_offset = 0, b_offset = 0;
  int32_t multiplier = 0, shift = 0, zero_point = 0;
  int32_t minimum = -128, maximum = 127;
  bool has_bias = false;
  bool exclusive_c_lines = false;
  Memory a_memory, b_memory, c_memory, bias_memory;
  Operator op = Operator::kOther;
  Result result;
};

struct Stats {
  uint32_t eligible = 0, attempted = 0, successful = 0;
  uint32_t configuration_failed = 0, run_failed = 0, commands30 = 0;
  uint32_t legacy = 0, reference = 0;
  uint32_t by_operator[3]{};
  uint32_t shapes[10]{};
  uint32_t skipped_b_lines = 0, skipped_bias_lines = 0;
  uint32_t reasons[unsigned(Reason::kCount)]{};
};
#ifndef BERT_GEMM_V2_DIAGNOSTICS
#define BERT_GEMM_V2_DIAGNOSTICS 1
#endif
inline Stats& Counters() { static Stats value; return value; }
inline void Count(uint32_t& counter) {
#if BERT_GEMM_V2_DIAGNOSTICS
  ++counter;
#else
  (void)counter;
#endif
}
inline void RecordReference() { Count(Counters().reference); }
inline void RecordLegacy() { Count(Counters().legacy); }

// Deliberately bounded to the supported GEMM categories. This is
// a shape policy, never a public-sample/address/weight-dependent decision.
inline int Shape(const Job& j) {
  if (j.m == 125 && j.n == 512 && j.k == 512) return 0;
  if (j.m == 125 && j.n == 2048 && j.k == 512) return 1;
  if (j.m == 125 && j.n == 512 && j.k == 2048) return 2;
  if (j.m == 1 && j.n == 512 && j.k == 512) return 3;
  if (j.m == 1 && j.n == 2 && j.k == 512) return 4;
  if (j.m == 125 && j.n == 125 && j.k == 64) return 5;
  if (j.m == 125 && j.n == 64 && j.k == 125) return 6;
  if (j.m == 1 && j.n == 2048 && j.k == 512) return 7;
  if (j.m == 1 && j.n == 512 && j.k == 2048) return 8;
  if (j.m == 1 && j.n == 64 && j.k == 125) return 9;
  return -1;
}
namespace detail {
struct Range { uintptr_t begin = 0, end = 0; };
inline bool Add(uint64_t a, uint64_t b, uint64_t& out) {
  if (b > UINT64_MAX - a) return false;
  out = a + b; return true;
}
inline bool Multiply(uint64_t a, uint64_t b, uint64_t& out) {
  if (a && b > UINT64_MAX / a) return false;
  out = a * b; return true;
}
inline bool Span(uint64_t rows, uint64_t stride, uint64_t width, uint64_t& out) {
  uint64_t prefix;
  return rows && Multiply(rows - 1, stride, prefix) && Add(prefix, width, out);
}
inline bool Envelope(const void* p, uint64_t size, uintptr_t alignment, Range& r) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(p);
  uint64_t end;
  if (!start || !size || !Add(start, size, end) ||
      end > UINTPTR_MAX || !Add(end, alignment - 1, end) ||
      end > UINTPTR_MAX) return false;
  r.begin = start & ~(alignment - 1);
  r.end = uintptr_t(end) & ~(alignment - 1);
  return true;
}
inline bool Contains(const Memory& memory, const Range& r) {
  uint64_t end;
  if (!memory.begin || !Add(memory.begin, memory.bytes, end) ||
      end > UINTPTR_MAX || r.begin < memory.begin || r.end > end) return false;
#if defined(__riscv)
  if (r.begin < 0x60000000u || r.end > 0x70000000u) return false;
#endif
  return true;
}
inline bool Overlap(const Range& a, const Range& b) {
  return a.begin < b.end && b.begin < a.end;
}
// Only the linked, preloaded model is eligible. The loader must initialize
// DDR before CPU execution and nobody may write the model during its lifetime.
// These optional ELF aliases keep model-free firmware independent of the
// generated model_data.h. Native builds default to the original clean policy.
#ifndef BERT_GEMM_V2_SKIP_MODEL_CLEAN
#if defined(__riscv)
#define BERT_GEMM_V2_SKIP_MODEL_CLEAN 1
#else
#define BERT_GEMM_V2_SKIP_MODEL_CLEAN 0
#endif
#endif
#if BERT_GEMM_V2_SKIP_MODEL_CLEAN
extern const uint8_t model_bytes[] asm("g_model") __attribute__((weak));
extern const int model_length asm("g_model_len") __attribute__((weak));
extern const uint8_t ro_start[] asm("_srodata") __attribute__((weak));
extern const uint8_t ro_end[] asm("_erodata") __attribute__((weak));
#endif
inline Range EmbeddedModel() {
  Range model;
#if BERT_GEMM_V2_SKIP_MODEL_CLEAN
  const uintptr_t lo = reinterpret_cast<uintptr_t>(ro_start);
  const uintptr_t hi = reinterpret_cast<uintptr_t>(ro_end);
  const uintptr_t data = reinterpret_cast<uintptr_t>(model_bytes);
  const uintptr_t len = reinterpret_cast<uintptr_t>(&model_length);
  if (!lo || hi <= lo || data < lo || data >= hi || len < lo ||
      len >= hi || hi - len < sizeof(int) || len % alignof(int)) return model;
  const int size = model_length;
  if (size <= 0 || uintptr_t(size) > hi - data) return model;
  model.begin = data;
  model.end = data + uintptr_t(size);
#endif
  return model;
}
inline void Maintain(const Range& r, bool invalidate) {
  for (uintptr_t line = r.begin; line < r.end; line += 32) {
    if (invalidate) cbo_invalidate(reinterpret_cast<const void*>(line));
    else cbo_clean(reinterpret_cast<const void*>(line));
  }
}
inline void CleanUnlessModel(const Range& model, const Range& lines,
                             uint32_t& skipped) {
  // Include both edge lines. Validate() already checked the full envelope.
  if (!model.begin || lines.begin < model.begin || lines.end > model.end) {
    Maintain(lines, false);
    return;
  }
#if BERT_GEMM_V2_DIAGNOSTICS
  skipped += uint32_t((lines.end - lines.begin) / 32);
#else
  (void)skipped;
#endif
}
struct Plan { Range a, b, bias, c, c_write, clean_a, clean_b, clean_bias; };
inline Reason Validate(const Job& j, Plan& p) {
  if (j.m <= 0 || j.n <= 0 || j.k <= 0 || j.m > 125 || j.n > 2048 ||
      j.k > 2048) return Reason::kDimensions;
  if (Shape(j) < 0) return Reason::kShape;
  if (j.a_offset < -128 || j.a_offset > 128 ||
      j.b_offset < -128 || j.b_offset > 128) return Reason::kOffsets;
#if TFLITE_SINGLE_ROUNDING
  return Reason::kQuantization;
#endif
  if (j.multiplier < 0 || j.shift < -31 || j.shift > 30 ||
      j.zero_point < -128 || j.zero_point > 127 || j.minimum < -128 ||
      j.minimum > 127 || j.maximum < -128 || j.maximum > 127 ||
      j.minimum > j.maximum) return Reason::kQuantization;
  if (j.a_stride < uint64_t(j.k) || j.c_stride < uint64_t(j.n) ||
      j.b_stride != uint64_t(j.k)) return Reason::kStride;
  uint64_t as, bs, cs, bias_size;
  if (!Span(j.m, j.a_stride, j.k, as) || !Multiply(j.n, j.k, bs) ||
      !Span(j.m, j.c_stride, j.n, cs) || !Multiply(j.n, 4, bias_size))
    return Reason::kAddressOverflow;
  if (j.a_stride > UINT32_MAX || j.c_stride > UINT32_MAX)
    return Reason::kStride;
  // Every row/K step is read as aligned words. Their union is contained in
  // these conservative envelopes; gaps are accessible and cleaned too.
  if (!Envelope(j.a, as, 4, p.a) || !Envelope(j.b, bs, 4, p.b) ||
      !Envelope(j.c, cs, 32, p.c) || !Envelope(j.c, cs, 1, p.c_write))
    return Reason::kAddressOverflow;
  if (!Contains(j.a_memory, p.a) || !Contains(j.b_memory, p.b) ||
      !Contains(j.c_memory, p.c)) return Reason::kSpan;
  if (j.has_bias != (j.bias != nullptr)) return Reason::kBias;
  if (j.has_bias) {
    if ((reinterpret_cast<uintptr_t>(j.bias) & 3) ||
        !Envelope(j.bias, bias_size, 4, p.bias) ||
        !Contains(j.bias_memory, p.bias)) return Reason::kBias;
  }
  if (!j.exclusive_c_lines) return Reason::kOwnership;
  // Read-only A/B aliasing is legal. Written bytes/gaps cannot overlap any
  // source word envelope. Distinct source/destination bytes MAY share an edge
  // cache line: all sources and C edges are cleaned before RUN, WSTRB preserves
  // neighbors, no CPU access occurs during RUN, and invalidation follows RUN.
  if (Overlap(p.c_write, p.a) || Overlap(p.c_write, p.b) ||
      (j.has_bias && Overlap(p.c_write, p.bias))) return Reason::kAlias;
  const auto clean_range = [](const Range& r, const Memory& memory, Range& out) {
    return Envelope(reinterpret_cast<const void*>(r.begin), r.end - r.begin,
                    32, out) && Contains(memory, out);
  };
  if (!clean_range(p.a, j.a_memory, p.clean_a) ||
      !clean_range(p.b, j.b_memory, p.clean_b) ||
      (j.has_bias && !clean_range(p.bias, j.bias_memory, p.clean_bias)))
    return Reason::kOwnership;
  // Establish a data-independent bound on EVERY accumulation prefix, then
  // scan the validated bias vector. Covers INT32 MAC, one bias, positive
  // shift, high multiply and output-offset addition in scalar TFLM. This
  // conservative symmetric domain intentionally excludes INT32_MIN corners.
  const int64_t aa = std::max<int64_t>(128 - j.a_offset, 127 + j.a_offset);
  const int64_t bb = std::max<int64_t>(128 - j.b_offset, 127 + j.b_offset);
  const int64_t dot_bound = j.k * aa * bb;
  int64_t bias_bound = 0;
  for (int64_t n = 0; j.has_bias && n < j.n; ++n) {
    const int64_t value = j.bias[n];
    bias_bound = std::max(bias_bound, value < 0 ? -value : value);
  }
  const int64_t bound = (dot_bound + bias_bound) *
                       (int64_t(1) << std::max<int32_t>(0, j.shift));
  if (bound > INT32_MAX - 128) return Reason::kArithmetic;
  return Reason::kNone;
}
}  // namespace detail

inline Reason Validate(const Job& j) { detail::Plan p; return detail::Validate(j, p); }

// Separate port permits configuration-failure testing without changing the
// existing software_cfu_raw arithmetic/command semantics.
struct Port {
  static cfu_v2::Status Dimensions(const Job& j) {
    cfu_v2::Flags flags;
    flags.has_bias = j.has_bias; flags.writeback = true;
    return cfu_v2::ConfigureDimensions(j.m, j.n, j.k, flags);
  }
  static cfu_v2::Status Offsets(const Job& j) {
    return cfu_v2::ConfigureOffsets(j.a_offset, j.b_offset);
  }
  static cfu_v2::Status Operands(const Job& j) {
    return cfu_v2::ConfigureOperandAddresses(j.a, j.b);
  }
  static cfu_v2::Status Output(const Job& j) {
    return cfu_v2::ConfigureOutputAddresses(j.c, j.bias);
  }
  static cfu_v2::Status Strides(const Job& j) {
    return cfu_v2::ConfigureStrides(j.a_stride, j.c_stride);
  }
  static cfu_v2::Status Quantization(const Job& j) {
    return cfu_v2::ConfigureQuantization(j.multiplier, j.shift, j.zero_point,
                                       j.minimum, j.maximum);
  }
  static cfu_v2::Status Run() { return cfu_v2::Run(cfu_v2::RunMode::kFull); }
};

template <typename Transport = Port>
inline Result Execute(Job& j) {
  j.result = Result();
  detail::Plan p;
  j.result.reason = detail::Validate(j, p);
  auto& stats = Counters();
  if (j.result.reason != Reason::kNone) {
    Count(stats.reasons[unsigned(j.result.reason)]);
    return j.result;
  }
  Count(stats.eligible); Count(stats.attempted);
  // Preserve dirty destination edges/gaps before DMA. No clean after RUN.
  detail::Maintain(p.clean_a, false);
  const detail::Range model = j.op == Operator::kFC
      ? detail::EmbeddedModel() : detail::Range();
  detail::CleanUnlessModel(model, p.clean_b, stats.skipped_b_lines);
  if (j.has_bias)
    detail::CleanUnlessModel(model, p.clean_bias, stats.skipped_bias_lines);
  detail::Maintain(p.c, false);
  const auto check = [&](cfu_v2::Status status, unsigned command) {
    if (status == cfu_v2::kOk) return true;
    j.result.state = State::kConfigurationFailed;
    j.result.reason = Reason::kConfiguration;
    j.result.hardware_status = status; j.result.failed_command = command;
    Count(stats.configuration_failed);
    Count(stats.reasons[unsigned(Reason::kConfiguration)]);
    return false;
  };
  if (!check(Transport::Dimensions(j), 32) ||
      !check(Transport::Offsets(j), 33) ||
      !check(Transport::Operands(j), 27) ||
      !check(Transport::Output(j), 28) ||
      !check(Transport::Strides(j), 29) ||
      !check(Transport::Quantization(j), 21)) return j.result;
  Count(stats.commands30);
  j.result.hardware_status = Transport::Run();
  // RUN returning is the only completion barrier. A permanently stalled AXI
  // slave never returns; this firmware cannot recover that condition.
  detail::Maintain(p.c, true);
  if (j.result.hardware_status != cfu_v2::kOk) {
    j.result.state = State::kPotentialPartialOutput;
    j.result.reason = Reason::kRun; j.result.failed_command = 30;
    Count(stats.run_failed); Count(stats.reasons[unsigned(Reason::kRun)]);
    // Caller MUST recompute the entire matrix using its existing reference
    // kernel; never retry a partial slice or silently continue stale output.
    return j.result;
  }
  j.result.state = State::kSuccess;
  Count(stats.successful); Count(stats.shapes[Shape(j)]);
  Count(stats.by_operator[unsigned(j.op)]);
  return j.result;
}

}  // namespace gemm_v2
}  // namespace bert_accel
#endif  // PLATFORM_SW_APP_BERT_GEMM_V2_H_
