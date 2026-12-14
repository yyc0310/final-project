#ifndef PLATFORM_SW_APP_BERT_CFU_V2_H_
#define PLATFORM_SW_APP_BERT_CFU_V2_H_

#include <cstdint>

#include "cfu.h"

namespace bert_accel {
namespace cfu_v2 {

// Integrated ABI at 9a1185a: funct3=0, commands 32/33, 27..31, shared 20/21.
// This is a command layer, not a GEMM scheduler or an FC/BMM dispatch path.
// Configure dimensions, offsets, A/B and C/bias addresses, strides, and (when
// writing the final result) quantization before Run(). Check EVERY status.
// Configuration registers persist; no setter clears A/C RAM or tags residency.
// No software state is tracked here: legacy calls or other users can change it.
//
// Caller owns DMA synchronization: clean CPU-written A/B/bias and destination
// edge lines before RUN; leave sources/output alone during RUN; invalidate C
// after possible writes on success AND error. Preserve dirty neighboring bytes.
// cfu.h's memory clobber is not cache maintenance. This layer performs no CBO,
// staging, span/alias checks, reference fallback, retry, or timeout. On firmware,
// validate complete strided DDR spans (including word-read edges) before use.
// Native execution must link the NPU model, not the generic software_cfu.cc.
//
// Source contract: NPU.v:499-549,623-633; npu_core_2d.v:80-109,814-1008.
using Status = uint32_t;
constexpr Status kOk = 0;
constexpr Status kRejected = 1;

// Local validation returns 1 WITHOUT issuing a command. Previous hardware
// configuration remains in force, unlike an invalid raw CFG_DIM/CFG_QUANT.
// Stop the sequence on rejection; do not RUN a previous configuration by mistake.
// Issued commands return the hardware status unchanged (0 OK, 1 rejected/DMA
// error). A failed write can leave partial DDR output and clobbered A/C buffers.
struct Flags {
  bool has_bias = false;
  bool writeback = false;
  bool reuse_a = false;
  bool accum_init = true;
  bool accum_last = true;
  // Hardware bit 2 (skip_cbo_b) is unused; this API always leaves it zero.
};

enum class RunMode : uint32_t { kFull = 0, kLoadAOnly = 1, kReuseA = 2 };
enum class Counter : uint32_t {
  kDma = 0, kMac = 1, kWriteback = 2, kOverlap = 3, kTotal = 4
};

// Each A bank has 2048 words; the scheduler uses power-of-two M blocks.
// This describes hardware capacity, not a software tile scheduling policy.
inline uint32_t ResidentRows(uint32_t depth) {
  return depth <= 512 ? 128 : depth <= 1024 ? 64 :
         depth <= 2048 ? 32 : depth <= 4096 ? 16 : 8;
}

inline Status ConfigureDimensions(uint32_t rows, uint32_t columns,
                                  uint32_t depth, const Flags& flags = Flags()) {
  // Raw M/N fields are 16 bits. Limit N to 65520: a 16-bit n_base+16
  // wraps for larger N (npu_core_2d.v:159-160). Bias RAM holds 2048 entries.
  if (rows == 0 || rows > 65535 || columns == 0 || columns > 65520 ||
      depth == 0 || depth > 8192 || (flags.has_bias && columns > 2048)) {
    return kRejected;
  }
  // Retained C is one M block x 16 columns, not the full matrix. Cross-RUN
  // accumulation must keep the same output tile, compatible dimensions, and
  // no intervening C clobber. Bias/requantization happen on the final write.
  if ((!flags.accum_init || !flags.accum_last) &&
      (columns > 16 || rows > ResidentRows(depth))) return kRejected;
  // A reuse is untagged. Restrict the flag to one resident M block; caller
  // must prove the saved bytes/packing match. Mode kReuseA has the same duty.
  if (flags.reuse_a && rows > ResidentRows(depth)) return kRejected;
  const uint32_t bits = uint32_t(flags.has_bias) |
      (uint32_t(flags.writeback) << 1) | (uint32_t(flags.reuse_a) << 3) |
      (uint32_t(flags.accum_init) << 4) | (uint32_t(flags.accum_last) << 5);
  return cfu_op0_hw(32, rows | (columns << 16), depth | (bits << 16));
}

inline Status ConfigureOffsets(int32_t a_offset, int32_t b_offset) {
  // Signed 9-bit fields; these INT8 zero-point corrections keep corrected
  // operands in the PE's signed 9-bit range for every possible INT8 byte.
  if (a_offset < -128 || a_offset > 128 ||
      b_offset < -128 || b_offset > 128) return kRejected;
  const uint32_t packed = (static_cast<uint32_t>(a_offset) & 511u) |
      ((static_cast<uint32_t>(b_offset) & 511u) << 9);
  return cfu_op0_hw(33, packed, 0);
}

namespace detail {
inline bool DmaAddress(const void* address, bool optional) {
  if (!address) return optional;
#if defined(__riscv)
  const CfuWord value = reinterpret_cast<CfuWord>(address);
  return value >= 0x60000000u && value < 0x70000000u;
#else
  // Host pointers are uintptr_t-sized and need not lie in the RV32 DDR window.
  return true;
#endif
}
}  // namespace detail

inline Status ConfigureOperandAddresses(const int8_t* a, const int8_t* b) {
  if (!detail::DmaAddress(a, false) || !detail::DmaAddress(b, false)) {
    return kRejected;
  }
  // V2 supports byte-unaligned addresses; B rows MUST be contiguous [N][K].
  return cfu_op0_hw(27, reinterpret_cast<CfuWord>(a),
                    reinterpret_cast<CfuWord>(b));
}

inline Status ConfigureOutputAddresses(int8_t* c, const int32_t* bias = nullptr) {
  // C=null is only for runs without writeback; bias=null suppresses bias.
  // Whether C is required depends on flags: this stateless setter cannot check.
  if (!detail::DmaAddress(c, true) || !detail::DmaAddress(bias, true)) {
    return kRejected;
  }
  return cfu_op0_hw(28, reinterpret_cast<CfuWord>(c),
                    reinterpret_cast<CfuWord>(bias));
}

inline Status ConfigureStrides(uint32_t a_bytes, uint32_t c_bytes) {
  // Zero selects K/N respectively. Nonzero values are byte strides. Caller
  // checks row lengths, allocation bounds, aliasing, and address arithmetic;
  // neither RTL nor this dimension-independent setter validates those spans.
  return cfu_op0_hw(29, a_bytes, c_bytes);
}

inline Status ConfigureQuantization(int32_t multiplier, int32_t shift,
                                    int32_t output_offset, int32_t minimum,
                                    int32_t maximum) {
  // Shared with legacy; scalar TFLM DOUBLE-rounding arithmetic only. Caller
  // must ensure bias addition and any positive left shift stay within INT32.
  if (multiplier < 0 || shift < -31 || shift > 30 ||
      output_offset < -128 || output_offset > 127 || minimum < -128 ||
      minimum > 127 || maximum < -128 || maximum > 127 || minimum > maximum) {
    return kRejected;
  }
  const uint32_t packed = uint32_t(static_cast<uint8_t>(shift)) |
      (uint32_t(static_cast<uint8_t>(output_offset)) << 8) |
      (uint32_t(static_cast<uint8_t>(minimum)) << 16) |
      (uint32_t(static_cast<uint8_t>(maximum)) << 24);
  return cfu_op0_hw(21, static_cast<uint32_t>(multiplier), packed);
}

inline Status Run(RunMode mode = RunMode::kFull) {
  const uint32_t value = static_cast<uint32_t>(mode);
  if (value > 2) return kRejected;
  // Blocking until core_done; final writeback includes the AXI B responses.
  // Load-only loads FIRST M block; reuse uses known resident A for that block.
  // A multi-M-block run leaves the LAST block resident. Do not blindly reuse it.
  // Required quant-valid / dim-valid checks are performed by the hardware.
  return cfu_op0_hw(30, value, 0);
}

inline Status QueryCounter(Counter counter, uint32_t& cycles) {
  const uint32_t index = static_cast<uint32_t>(counter);
  if (index > 4) return kRejected;
  cycles = cfu_op0_hw(31, index, 0);
  // Counter values (including 0/1) are data, NOT hardware status. Counters
  // reset each RUN, wrap at 32 bits; host model counters are only estimates.
  return kOk;
}

inline Status ReadAccumulator(uint32_t row, uint32_t column, int32_t& value) {
  if (row > 127 || column > 15) return kRejected;
  // PRECONDITION: a successful v2 compute is the last compute. Legacy 19/24/25
  // select legacy command-20 semantics; load-only/error does not prove valid C.
  // Indices refer only to the LAST resident M/N tile, not the entire GEMM.
  // Hardware masks indices and has no validity/status check; reject aliasing
  // high bits here. Caller also checks actual active tile rows/columns.
  const uint32_t bits = cfu_op0_hw(20, row, column);
  // Decode signed INT32 without implementation-defined uint32->int32 overflow.
  value = bits <= 0x7fffffffu ? static_cast<int32_t>(bits) :
      -1 - static_cast<int32_t>(0xffffffffu - bits);
  return kOk;
}

}  // namespace cfu_v2
}  // namespace bert_accel

#endif  // PLATFORM_SW_APP_BERT_CFU_V2_H_
