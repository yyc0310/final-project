#ifndef PLATFORM_SW_APP_BERT_ELEMWISE_H_
#define PLATFORM_SW_APP_BERT_ELEMWISE_H_

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

#ifndef BERT_USE_NPU_ELEMWISE
#ifdef BERT_USE_NPU
#define BERT_USE_NPU_ELEMWISE BERT_USE_NPU
#else
#define BERT_USE_NPU_ELEMWISE 0
#endif
#endif

#if BERT_USE_NPU_ELEMWISE
#include "cfu.h"
#endif

namespace bert_accel {
namespace elemwise {

struct Stats {
  uint32_t mul_ok = 0;
  uint32_t sub_ok = 0;
  uint32_t sqdiff_ok = 0;
  uint32_t add_ok = 0;
  uint32_t fallback = 0;
};

inline Stats& Counters() {
  static Stats value;
  return value;
}

#if BERT_USE_NPU_ELEMWISE

inline void ResetHardwareProbe();
inline bool HardwareAvailable();

namespace detail {

typedef uint32_t aliased_u32 __attribute__((may_alias));

enum OpMode : uint32_t {
  kOpMul = 0,
  kOpAdd = 1,
  kOpSub = 2,
  kOpSqDiff = 3,
};

#define BERT_ELEMWISE_CMD_CFG_OUT    1
#define BERT_ELEMWISE_CMD_CFG_MODE   2
#define BERT_ELEMWISE_CMD_BUILD_LUT1 3
#define BERT_ELEMWISE_CMD_BUILD_LUT2 4
#define BERT_ELEMWISE_CMD_EXEC_SYNC  5
#define BERT_ELEMWISE_CMD_PIPE_PRIME 6
#define BERT_ELEMWISE_CMD_PIPE_STEP  7
#define BERT_ELEMWISE_CMD_PIPE_DRAIN 8
#define BERT_ELEMWISE_CMD_QUERY_LUT  9

inline uint32_t PackBytes4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
  return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

inline uint32_t BroadcastByte4(int8_t v) {
  const uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(v));
  return b | (b << 8) | (b << 16) | (b << 24);
}

inline uint32_t LoadUnaligned4(const int8_t* p) {
  return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
}

inline void StoreUnaligned4(int8_t* p, uint32_t w) {
  p[0] = static_cast<int8_t>(static_cast<uint8_t>(w));
  p[1] = static_cast<int8_t>(static_cast<uint8_t>(w >> 8));
  p[2] = static_cast<int8_t>(static_cast<uint8_t>(w >> 16));
  p[3] = static_cast<int8_t>(static_cast<uint8_t>(w >> 24));
}

inline uint32_t CfgOut(int32_t multiplier, int shift, int32_t out_offset,
                       int32_t act_min, int32_t act_max) {
  const uint32_t packed =
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(shift))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(out_offset))) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(act_min))) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(act_max))) << 24);
  return cfu_op1_hw(BERT_ELEMWISE_CMD_CFG_OUT, static_cast<uint32_t>(multiplier), packed);
}

inline uint32_t CfgMode(OpMode mode, int left_shift, int32_t in1_offset,
                        int32_t in2_offset) {
  const uint32_t rs1 =
      (static_cast<uint32_t>(mode) & 3u) |
      ((static_cast<uint32_t>(left_shift) & 31u) << 2);
  const uint32_t rs2 =
      (static_cast<uint32_t>(in1_offset) & 511u) |
      ((static_cast<uint32_t>(in2_offset) & 511u) << 9);
  return cfu_op1_hw(BERT_ELEMWISE_CMD_CFG_MODE, rs1, rs2);
}

inline uint32_t BuildLut1(int32_t mult, int shift) {
  return cfu_op1_hw(
      BERT_ELEMWISE_CMD_BUILD_LUT1, static_cast<uint32_t>(mult),
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(shift))));
}

inline uint32_t BuildLut2(int32_t mult, int shift) {
  return cfu_op1_hw(
      BERT_ELEMWISE_CMD_BUILD_LUT2, static_cast<uint32_t>(mult),
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(shift))));
}

inline uint32_t ExecSync(uint32_t a, uint32_t b) {
  return cfu_op1_hw(BERT_ELEMWISE_CMD_EXEC_SYNC, a, b);
}

inline int8_t& HardwareProbeCache() {
  static int8_t state = -1;
  return state;
}

// Verify genuine funct3=1 elementwise SIMD hardware once per process.
// Rejects legacy/stub bitstreams returning 0 (fails funct7=0 error check
// and ExecSync product check) as well as bitstreams returning 1 (fails
// CfgOut/CfgMode == 0 check), falling back safely to CPU reference kernels.
inline bool ProbeHardwareElemwise() {
  if (cfu_op1_hw(0, 0u, 0u) != 1u) return false;
  if (CfgOut(1 << 30, 0, 0, -128, 127) != 0u) return false;
  if (CfgMode(kOpMul, 0, 0, 0) != 0u) return false;
  const uint32_t a = PackBytes4(2, 4, -6, 10);
  const uint32_t b = PackBytes4(3, 5, 7, -9);
  const uint32_t expected = PackBytes4(3, 10, -21, -45);
  return ExecSync(a, b) == expected;
}

inline void PipePrime(uint32_t a, uint32_t b) {
  (void)cfu_op1_hw(BERT_ELEMWISE_CMD_PIPE_PRIME, a, b);
}

inline uint32_t PipeStep(uint32_t a, uint32_t b) {
  return cfu_op1_hw(BERT_ELEMWISE_CMD_PIPE_STEP, a, b);
}

inline uint32_t PipeDrain() {
  return cfu_op1_hw(BERT_ELEMWISE_CMD_PIPE_DRAIN, 0u, 0u);
}

inline bool IsAligned4(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

inline bool ValidateCommonOutput(const tflite::ArithmeticParams& params) {
#if TFLITE_SINGLE_ROUNDING
  (void)params;
  return false;
#else
  if (params.output_multiplier < 0 ||
      params.output_shift < -31 || params.output_shift > 30 ||
      params.output_offset < -128 || params.output_offset > 127 ||
      params.quantized_activation_min < -128 ||
      params.quantized_activation_min > 127 ||
      params.quantized_activation_max < -128 ||
      params.quantized_activation_max > 127 ||
      params.quantized_activation_min > params.quantized_activation_max ||
      params.input1_offset < -128 || params.input1_offset > 128 ||
      params.input2_offset < -128 || params.input2_offset > 128) {
    return false;
  }
  return true;
#endif
}

inline bool ValidateLutInputs(const tflite::ArithmeticParams& params,
                              int max_left_shift) {
  if (!ValidateCommonOutput(params)) return false;
  if (params.left_shift < 0 || params.left_shift > max_left_shift ||
      params.input1_multiplier < 0 || params.input2_multiplier < 0 ||
      params.input1_shift < -31 || params.input1_shift > 0 ||
      params.input2_shift < -31 || params.input2_shift > 0) {
    return false;
  }
  return true;
}

inline void RunTail(int tail, const int8_t* in1, const int8_t* in2,
                    int8_t* out) {
  if (tail <= 0) return;
  const uint32_t a = PackBytes4(
      in1[0], tail > 1 ? in1[1] : 0, tail > 2 ? in1[2] : 0, 0);
  const uint32_t b = PackBytes4(
      in2[0], tail > 1 ? in2[1] : 0, tail > 2 ? in2[2] : 0, 0);
  const uint32_t res = ExecSync(a, b);
  out[0] = static_cast<int8_t>(static_cast<uint8_t>(res));
  if (tail > 1) out[1] = static_cast<int8_t>(static_cast<uint8_t>(res >> 8));
  if (tail > 2) out[2] = static_cast<int8_t>(static_cast<uint8_t>(res >> 16));
}

inline void RunTailRightScalar(int tail, const int8_t* in1, uint32_t b_word,
                               int8_t* out) {
  if (tail <= 0) return;
  const uint32_t a = PackBytes4(
      in1[0], tail > 1 ? in1[1] : 0, tail > 2 ? in1[2] : 0, 0);
  const uint32_t res = ExecSync(a, b_word);
  out[0] = static_cast<int8_t>(static_cast<uint8_t>(res));
  if (tail > 1) out[1] = static_cast<int8_t>(static_cast<uint8_t>(res >> 8));
  if (tail > 2) out[2] = static_cast<int8_t>(static_cast<uint8_t>(res >> 16));
}

inline void RunTailLeftScalar(int tail, uint32_t a_word, const int8_t* in2,
                              int8_t* out) {
  if (tail <= 0) return;
  const uint32_t b = PackBytes4(
      in2[0], tail > 1 ? in2[1] : 0, tail > 2 ? in2[2] : 0, 0);
  const uint32_t res = ExecSync(a_word, b);
  out[0] = static_cast<int8_t>(static_cast<uint8_t>(res));
  if (tail > 1) out[1] = static_cast<int8_t>(static_cast<uint8_t>(res >> 8));
  if (tail > 2) out[2] = static_cast<int8_t>(static_cast<uint8_t>(res >> 16));
}

inline void RunContiguous(int count, const int8_t* in1, const int8_t* in2,
                          int8_t* out) {
  const int words = count >> 2;
  const int tail = count & 3;
  if (words > 0) {
    if (IsAligned4(in1) && IsAligned4(in2) && IsAligned4(out)) {
      const aliased_u32* p1 = reinterpret_cast<const aliased_u32*>(in1);
      const aliased_u32* p2 = reinterpret_cast<const aliased_u32*>(in2);
      aliased_u32* po = reinterpret_cast<aliased_u32*>(out);
      if (words == 1) {
        po[0] = ExecSync(p1[0], p2[0]);
      } else {
        PipePrime(p1[0], p2[0]);
        uint32_t prev = PipeStep(p1[1], p2[1]);
        int k = 2;
        for (; k + 3 < words; k += 4) {
          uint32_t a0 = p1[k], b0 = p2[k];
          po[k - 2] = prev;
          prev = PipeStep(a0, b0);

          uint32_t a1 = p1[k + 1], b1 = p2[k + 1];
          po[k - 1] = prev;
          prev = PipeStep(a1, b1);

          uint32_t a2 = p1[k + 2], b2 = p2[k + 2];
          po[k] = prev;
          prev = PipeStep(a2, b2);

          uint32_t a3 = p1[k + 3], b3 = p2[k + 3];
          po[k + 1] = prev;
          prev = PipeStep(a3, b3);
        }
        for (; k < words; ++k) {
          uint32_t ak = p1[k], bk = p2[k];
          po[k - 2] = prev;
          prev = PipeStep(ak, bk);
        }
        po[words - 2] = prev;
        po[words - 1] = PipeDrain();
      }
    } else {
      if (words == 1) {
        StoreUnaligned4(out, ExecSync(LoadUnaligned4(in1), LoadUnaligned4(in2)));
      } else {
        PipePrime(LoadUnaligned4(in1), LoadUnaligned4(in2));
        uint32_t prev = PipeStep(LoadUnaligned4(in1 + 4), LoadUnaligned4(in2 + 4));
        for (int k = 2; k < words; ++k) {
          const int off = k << 2;
          uint32_t ak = LoadUnaligned4(in1 + off);
          uint32_t bk = LoadUnaligned4(in2 + off);
          StoreUnaligned4(out + off - 8, prev);
          prev = PipeStep(ak, bk);
        }
        const int last_off = (words - 1) << 2;
        StoreUnaligned4(out + last_off - 4, prev);
        StoreUnaligned4(out + last_off, PipeDrain());
      }
    }
  }
  const int done = words << 2;
  RunTail(tail, in1 + done, in2 + done, out + done);
}

inline void RunBroadcastRightScalar(int count, const int8_t* in1, int8_t scalar2,
                                    int8_t* out) {
  const uint32_t b_word = BroadcastByte4(scalar2);
  const int words = count >> 2;
  const int tail = count & 3;
  if (words > 0) {
    if (IsAligned4(in1) && IsAligned4(out)) {
      const aliased_u32* p1 = reinterpret_cast<const aliased_u32*>(in1);
      aliased_u32* po = reinterpret_cast<aliased_u32*>(out);
      if (words == 1) {
        po[0] = ExecSync(p1[0], b_word);
      } else {
        PipePrime(p1[0], b_word);
        uint32_t prev = PipeStep(p1[1], b_word);
        int k = 2;
        for (; k + 3 < words; k += 4) {
          uint32_t a0 = p1[k];
          po[k - 2] = prev;
          prev = PipeStep(a0, b_word);

          uint32_t a1 = p1[k + 1];
          po[k - 1] = prev;
          prev = PipeStep(a1, b_word);

          uint32_t a2 = p1[k + 2];
          po[k] = prev;
          prev = PipeStep(a2, b_word);

          uint32_t a3 = p1[k + 3];
          po[k + 1] = prev;
          prev = PipeStep(a3, b_word);
        }
        for (; k < words; ++k) {
          uint32_t ak = p1[k];
          po[k - 2] = prev;
          prev = PipeStep(ak, b_word);
        }
        po[words - 2] = prev;
        po[words - 1] = PipeDrain();
      }
    } else {
      if (words == 1) {
        StoreUnaligned4(out, ExecSync(LoadUnaligned4(in1), b_word));
      } else {
        PipePrime(LoadUnaligned4(in1), b_word);
        uint32_t prev = PipeStep(LoadUnaligned4(in1 + 4), b_word);
        for (int k = 2; k < words; ++k) {
          const int off = k << 2;
          uint32_t ak = LoadUnaligned4(in1 + off);
          StoreUnaligned4(out + off - 8, prev);
          prev = PipeStep(ak, b_word);
        }
        const int last_off = (words - 1) << 2;
        StoreUnaligned4(out + last_off - 4, prev);
        StoreUnaligned4(out + last_off, PipeDrain());
      }
    }
  }
  const int done = words << 2;
  RunTailRightScalar(tail, in1 + done, b_word, out + done);
}

inline void RunBroadcastLeftScalar(int count, int8_t scalar1, const int8_t* in2,
                                   int8_t* out) {
  const uint32_t a_word = BroadcastByte4(scalar1);
  const int words = count >> 2;
  const int tail = count & 3;
  if (words > 0) {
    if (IsAligned4(in2) && IsAligned4(out)) {
      const aliased_u32* p2 = reinterpret_cast<const aliased_u32*>(in2);
      aliased_u32* po = reinterpret_cast<aliased_u32*>(out);
      if (words == 1) {
        po[0] = ExecSync(a_word, p2[0]);
      } else {
        PipePrime(a_word, p2[0]);
        uint32_t prev = PipeStep(a_word, p2[1]);
        int k = 2;
        for (; k + 3 < words; k += 4) {
          uint32_t b0 = p2[k];
          po[k - 2] = prev;
          prev = PipeStep(a_word, b0);

          uint32_t b1 = p2[k + 1];
          po[k - 1] = prev;
          prev = PipeStep(a_word, b1);

          uint32_t b2 = p2[k + 2];
          po[k] = prev;
          prev = PipeStep(a_word, b2);

          uint32_t b3 = p2[k + 3];
          po[k + 1] = prev;
          prev = PipeStep(a_word, b3);
        }
        for (; k < words; ++k) {
          uint32_t bk = p2[k];
          po[k - 2] = prev;
          prev = PipeStep(a_word, bk);
        }
        po[words - 2] = prev;
        po[words - 1] = PipeDrain();
      }
    } else {
      if (words == 1) {
        StoreUnaligned4(out, ExecSync(a_word, LoadUnaligned4(in2)));
      } else {
        PipePrime(a_word, LoadUnaligned4(in2));
        uint32_t prev = PipeStep(a_word, LoadUnaligned4(in2 + 4));
        for (int k = 2; k < words; ++k) {
          const int off = k << 2;
          uint32_t bk = LoadUnaligned4(in2 + off);
          StoreUnaligned4(out + off - 8, prev);
          prev = PipeStep(a_word, bk);
        }
        const int last_off = (words - 1) << 2;
        StoreUnaligned4(out + last_off - 4, prev);
        StoreUnaligned4(out + last_off, PipeDrain());
      }
    }
  }
  const int done = words << 2;
  RunTailLeftScalar(tail, a_word, in2 + done, out + done);
}

enum class BroadcastKind : uint8_t {
  kUnsupported = 0,
  kContiguous,      // [N] op [N]
  kScalarLeft,      // [1] op [N]
  kScalarRight,     // [N] op [1]
  kOuterInner_R1,   // [outer, inner] op [outer, 1]   (Pattern A)
  kOuter1_Inner,    // [outer, 1] op [outer, inner]   (Pattern B)
  kOuter1_1Inner,   // [outer, 1] op [1, inner]       (Pattern C)
  k1Inner_Outer1,   // [1, inner] op [outer, 1]       (Pattern F)
  k1Inner_OuterIn,  // [1, inner] op [outer, inner]   (Pattern D)
  kOuterIn_1Inner,  // [outer, inner] op [1, inner]   (Pattern E)
};

struct BroadcastPlan {
  BroadcastKind kind = BroadcastKind::kUnsupported;
  int outer = 0;
  int inner = 0;
};

inline bool RangesOverlap(const void* a, int a_len, const void* b, int b_len) {
  const uintptr_t ab = reinterpret_cast<uintptr_t>(a);
  const uintptr_t bb = reinterpret_cast<uintptr_t>(b);
  const uintptr_t ae = ab + static_cast<uintptr_t>(a_len);
  const uintptr_t be = bb + static_cast<uintptr_t>(b_len);
  return (ab < be) && (bb < ae);
}

inline BroadcastPlan Classify2DBroadcast(const tflite::RuntimeShape& shape1,
                                         const tflite::RuntimeShape& shape2,
                                         const tflite::RuntimeShape& out_shape) {
  BroadcastPlan plan;
  const int d1 = shape1.DimensionsCount();
  const int d2 = shape2.DimensionsCount();
  const int do_cnt = out_shape.DimensionsCount();
  if (d1 > 5 || d2 > 5 || do_cnt > 5) return plan;

  const int n = std::max(1, std::max(do_cnt, std::max(d1, d2)));
  const auto s1 = tflite::RuntimeShape::ExtendedShape(n, shape1);
  const auto s2 = tflite::RuntimeShape::ExtendedShape(n, shape2);
  const auto so = tflite::RuntimeShape::ExtendedShape(n, out_shape);

  const int flat_out = so.FlatSize();
  if (flat_out <= 0) {
    plan.kind = BroadcastKind::kContiguous;
    plan.inner = 0;
    return plan;
  }

  for (int i = 0; i < n; ++i) {
    const int e1 = s1.Dims(i);
    const int e2 = s2.Dims(i);
    const int eo = so.Dims(i);
    if (eo <= 0 || (e1 != eo && e1 != 1) || (e2 != eo && e2 != 1) ||
        (e1 != eo && e2 != eo)) {
      return plan;
    }
  }

  const int flat1 = s1.FlatSize();
  const int flat2 = s2.FlatSize();
  if (flat1 == flat_out && flat2 == flat_out) {
    plan.kind = BroadcastKind::kContiguous;
    plan.outer = 1;
    plan.inner = flat_out;
    return plan;
  }
  if (flat1 == 1 && flat2 == flat_out) {
    plan.kind = BroadcastKind::kScalarLeft;
    plan.outer = 1;
    plan.inner = flat_out;
    return plan;
  }
  if (flat2 == 1 && flat1 == flat_out) {
    plan.kind = BroadcastKind::kScalarRight;
    plan.outer = 1;
    plan.inner = flat_out;
    return plan;
  }

  enum GroupType : uint8_t { kEq = 0, kB1 = 1, kB2 = 2 };
  GroupType g_type[5]{};
  int g_size[5]{};
  int g_cnt = 0;

  for (int i = 0; i < n; ++i) {
    const int e1 = s1.Dims(i);
    const int e2 = s2.Dims(i);
    if (e1 == 1 && e2 == 1) continue;
    const GroupType t = (e1 == e2) ? kEq : (e1 == 1 ? kB1 : kB2);
    const int sz = (e1 > e2) ? e1 : e2;
    if (g_cnt > 0 && g_type[g_cnt - 1] == t) {
      g_size[g_cnt - 1] *= sz;
    } else {
      g_type[g_cnt] = t;
      g_size[g_cnt] = sz;
      ++g_cnt;
    }
  }

  if (g_cnt == 0) {
    plan.kind = BroadcastKind::kContiguous;
    plan.outer = 1;
    plan.inner = 1;
  } else if (g_cnt == 1) {
    plan.outer = 1;
    plan.inner = g_size[0];
    plan.kind = (g_type[0] == kEq) ? BroadcastKind::kContiguous
              : (g_type[0] == kB1) ? BroadcastKind::kScalarLeft
                                   : BroadcastKind::kScalarRight;
  } else if (g_cnt == 2) {
    plan.outer = g_size[0];
    plan.inner = g_size[1];
    if (g_type[0] == kEq && g_type[1] == kB2) {
      plan.kind = BroadcastKind::kOuterInner_R1;
    } else if (g_type[0] == kEq && g_type[1] == kB1) {
      plan.kind = BroadcastKind::kOuter1_Inner;
    } else if (g_type[0] == kB2 && g_type[1] == kB1) {
      plan.kind = BroadcastKind::kOuter1_1Inner;
    } else if (g_type[0] == kB1 && g_type[1] == kB2) {
      plan.kind = BroadcastKind::k1Inner_Outer1;
    } else if (g_type[0] == kB1 && g_type[1] == kEq) {
      plan.kind = BroadcastKind::k1Inner_OuterIn;
    } else if (g_type[0] == kB2 && g_type[1] == kEq) {
      plan.kind = BroadcastKind::kOuterIn_1Inner;
    }
  }
  return plan;
}

inline bool ExecutePlan(const BroadcastPlan& plan, const int8_t* in1,
                        const int8_t* in2, int8_t* out) {
  if (plan.kind == BroadcastKind::kUnsupported) return false;
  if (plan.inner <= 0 || plan.outer <= 0) return true;
  const int out_len = plan.outer * plan.inner;
  switch (plan.kind) {
    case BroadcastKind::kContiguous:
      if ((out != in1 && RangesOverlap(out, out_len, in1, out_len)) ||
          (out != in2 && RangesOverlap(out, out_len, in2, out_len))) {
        return false;
      }
      RunContiguous(plan.inner, in1, in2, out);
      return true;
    case BroadcastKind::kScalarLeft:
      if (RangesOverlap(out, out_len, in1, 1) ||
          (out != in2 && RangesOverlap(out, out_len, in2, out_len))) {
        return false;
      }
      RunBroadcastLeftScalar(plan.inner, in1[0], in2, out);
      return true;
    case BroadcastKind::kScalarRight:
      if ((out != in1 && RangesOverlap(out, out_len, in1, out_len)) ||
          RangesOverlap(out, out_len, in2, 1)) {
        return false;
      }
      RunBroadcastRightScalar(plan.inner, in1, in2[0], out);
      return true;
    case BroadcastKind::kOuterInner_R1:
      if (RangesOverlap(out, out_len, in2, plan.outer) ||
          (out != in1 && RangesOverlap(out, out_len, in1, out_len))) {
        return false;
      }
      for (int r = 0; r < plan.outer; ++r) {
        RunBroadcastRightScalar(plan.inner, in1 + r * plan.inner, in2[r],
                                out + r * plan.inner);
      }
      return true;
    case BroadcastKind::kOuter1_Inner:
      if (RangesOverlap(out, out_len, in1, plan.outer) ||
          (out != in2 && RangesOverlap(out, out_len, in2, out_len))) {
        return false;
      }
      for (int r = 0; r < plan.outer; ++r) {
        RunBroadcastLeftScalar(plan.inner, in1[r], in2 + r * plan.inner,
                               out + r * plan.inner);
      }
      return true;
    case BroadcastKind::kOuter1_1Inner:
      if (RangesOverlap(out, out_len, in1, plan.outer) ||
          RangesOverlap(out, out_len, in2, plan.inner)) {
        return false;
      }
      for (int r = 0; r < plan.outer; ++r) {
        RunBroadcastLeftScalar(plan.inner, in1[r], in2, out + r * plan.inner);
      }
      return true;
    case BroadcastKind::k1Inner_Outer1:
      if (RangesOverlap(out, out_len, in1, plan.inner) ||
          RangesOverlap(out, out_len, in2, plan.outer)) {
        return false;
      }
      for (int r = 0; r < plan.outer; ++r) {
        RunBroadcastRightScalar(plan.inner, in1, in2[r], out + r * plan.inner);
      }
      return true;
    case BroadcastKind::k1Inner_OuterIn:
      if (RangesOverlap(out, out_len, in1, plan.inner) ||
          (out != in2 && RangesOverlap(out, out_len, in2, out_len))) {
        return false;
      }
      for (int r = 0; r < plan.outer; ++r) {
        RunContiguous(plan.inner, in1, in2 + r * plan.inner,
                      out + r * plan.inner);
      }
      return true;
    case BroadcastKind::kOuterIn_1Inner:
      if (RangesOverlap(out, out_len, in2, plan.inner) ||
          (out != in1 && RangesOverlap(out, out_len, in1, out_len))) {
        return false;
      }
      for (int r = 0; r < plan.outer; ++r) {
        RunContiguous(plan.inner, in1 + r * plan.inner, in2,
                      out + r * plan.inner);
      }
      return true;
    default:
      return false;
  }
}

inline bool ConfigureMul(const tflite::ArithmeticParams& params) {
  if (!HardwareAvailable()) return false;
  if (!ValidateCommonOutput(params)) return false;
  if (CfgOut(params.output_multiplier, params.output_shift,
             params.output_offset, params.quantized_activation_min,
             params.quantized_activation_max) != 0) {
    return false;
  }
  return CfgMode(kOpMul, 0, params.input1_offset, params.input2_offset) == 0;
}

inline bool ConfigureLutOp(OpMode mode, int max_left_shift,
                           const tflite::ArithmeticParams& params) {
  if (!HardwareAvailable()) return false;
  if (!ValidateLutInputs(params, max_left_shift)) return false;
  if (CfgOut(params.output_multiplier, params.output_shift,
             params.output_offset, params.quantized_activation_min,
             params.quantized_activation_max) != 0) {
    return false;
  }
  if (CfgMode(mode, params.left_shift, params.input1_offset,
              params.input2_offset) != 0) {
    return false;
  }
  if (BuildLut1(params.input1_multiplier, params.input1_shift) != 0) {
    return false;
  }
  if (BuildLut2(params.input2_multiplier, params.input2_shift) != 0) {
    return false;
  }
  return true;
}

}  // namespace detail

inline void ResetHardwareProbe() { detail::HardwareProbeCache() = -1; }

inline bool HardwareAvailable() {
  int8_t& state = detail::HardwareProbeCache();
  if (state < 0) {
    state = detail::ProbeHardwareElemwise() ? 1 : 0;
  }
  return state != 0;
}

inline bool TryMulInt8Contiguous(int size, const tflite::ArithmeticParams& params,
                                 const int8_t* input1_data,
                                 const int8_t* input2_data,
                                 int8_t* output_data) {
  if (size <= 0) {
    ++Counters().mul_ok;
    return true;
  }
  if (!detail::ConfigureMul(params)) {
    ++Counters().fallback;
    return false;
  }
  if (output_data != input1_data &&
      detail::RangesOverlap(output_data, size, input1_data, size)) {
    ++Counters().fallback;
    return false;
  }
  if (output_data != input2_data &&
      detail::RangesOverlap(output_data, size, input2_data, size)) {
    ++Counters().fallback;
    return false;
  }
  detail::RunContiguous(size, input1_data, input2_data, output_data);
  ++Counters().mul_ok;
  return true;
}

inline bool TryMulInt8Broadcast(const tflite::ArithmeticParams& params,
                                const tflite::RuntimeShape& input1_shape,
                                const int8_t* input1_data,
                                const tflite::RuntimeShape& input2_shape,
                                const int8_t* input2_data,
                                const tflite::RuntimeShape& output_shape,
                                int8_t* output_data) {
  const auto plan =
      detail::Classify2DBroadcast(input1_shape, input2_shape, output_shape);
  if (plan.kind == detail::BroadcastKind::kUnsupported ||
      !detail::ConfigureMul(params) ||
      !detail::ExecutePlan(plan, input1_data, input2_data, output_data)) {
    ++Counters().fallback;
    return false;
  }
  ++Counters().mul_ok;
  return true;
}

inline bool TrySubInt8Contiguous(int size, const tflite::ArithmeticParams& params,
                                 const int8_t* input1_data,
                                 const int8_t* input2_data,
                                 int8_t* output_data) {
  if (size <= 0) {
    ++Counters().sub_ok;
    return true;
  }
  if (!detail::ConfigureLutOp(detail::kOpSub, 20, params)) {
    ++Counters().fallback;
    return false;
  }
  if (output_data != input1_data &&
      detail::RangesOverlap(output_data, size, input1_data, size)) {
    ++Counters().fallback;
    return false;
  }
  if (output_data != input2_data &&
      detail::RangesOverlap(output_data, size, input2_data, size)) {
    ++Counters().fallback;
    return false;
  }
  detail::RunContiguous(size, input1_data, input2_data, output_data);
  ++Counters().sub_ok;
  return true;
}

inline bool TrySubInt8Broadcast(const tflite::ArithmeticParams& params,
                                const tflite::RuntimeShape& input1_shape,
                                const int8_t* input1_data,
                                const tflite::RuntimeShape& input2_shape,
                                const int8_t* input2_data,
                                const tflite::RuntimeShape& output_shape,
                                int8_t* output_data) {
  const auto plan =
      detail::Classify2DBroadcast(input1_shape, input2_shape, output_shape);
  if (plan.kind == detail::BroadcastKind::kUnsupported ||
      !detail::ConfigureLutOp(detail::kOpSub, 20, params) ||
      !detail::ExecutePlan(plan, input1_data, input2_data, output_data)) {
    ++Counters().fallback;
    return false;
  }
  ++Counters().sub_ok;
  return true;
}

inline bool TryAddInt8Contiguous(int size, const tflite::ArithmeticParams& params,
                                 const int8_t* input1_data,
                                 const int8_t* input2_data,
                                 int8_t* output_data) {
  if (size <= 0) {
    ++Counters().add_ok;
    return true;
  }
  if (!detail::ConfigureLutOp(detail::kOpAdd, 20, params)) {
    ++Counters().fallback;
    return false;
  }
  if (output_data != input1_data &&
      detail::RangesOverlap(output_data, size, input1_data, size)) {
    ++Counters().fallback;
    return false;
  }
  if (output_data != input2_data &&
      detail::RangesOverlap(output_data, size, input2_data, size)) {
    ++Counters().fallback;
    return false;
  }
  detail::RunContiguous(size, input1_data, input2_data, output_data);
  ++Counters().add_ok;
  return true;
}

inline bool TryAddInt8Broadcast(const tflite::ArithmeticParams& params,
                                const tflite::RuntimeShape& input1_shape,
                                const int8_t* input1_data,
                                const tflite::RuntimeShape& input2_shape,
                                const int8_t* input2_data,
                                const tflite::RuntimeShape& output_shape,
                                int8_t* output_data) {
  const auto plan =
      detail::Classify2DBroadcast(input1_shape, input2_shape, output_shape);
  if (plan.kind == detail::BroadcastKind::kUnsupported ||
      !detail::ConfigureLutOp(detail::kOpAdd, 20, params) ||
      !detail::ExecutePlan(plan, input1_data, input2_data, output_data)) {
    ++Counters().fallback;
    return false;
  }
  ++Counters().add_ok;
  return true;
}

inline bool TrySquaredDifferenceInt8(bool requires_broadcast,
                                     const tflite::ArithmeticParams& params,
                                     const tflite::RuntimeShape& input1_shape,
                                     const int8_t* input1_data,
                                     const tflite::RuntimeShape& input2_shape,
                                     const int8_t* input2_data,
                                     const tflite::RuntimeShape& output_shape,
                                     int8_t* output_data) {
  detail::BroadcastPlan plan;
  if (!requires_broadcast) {
    const int size = input1_shape.FlatSize();
    plan.kind = detail::BroadcastKind::kContiguous;
    plan.outer = 1;
    plan.inner = size;
  } else {
    plan = detail::Classify2DBroadcast(input1_shape, input2_shape, output_shape);
  }
  // left_shift <= 7 keeps |lut1 - lut2| within signed 18-bit hardware width.
  if (plan.kind == detail::BroadcastKind::kUnsupported ||
      !detail::ConfigureLutOp(detail::kOpSqDiff, 7, params) ||
      !detail::ExecutePlan(plan, input1_data, input2_data, output_data)) {
    ++Counters().fallback;
    return false;
  }
  ++Counters().sqdiff_ok;
  return true;
}

#else  // !BERT_USE_NPU_ELEMWISE

inline void ResetHardwareProbe() {}
inline bool HardwareAvailable() { return false; }

inline bool TryMulInt8Contiguous(int, const tflite::ArithmeticParams&,
                                 const int8_t*, const int8_t*, int8_t*) {
  return false;
}
inline bool TryMulInt8Broadcast(const tflite::ArithmeticParams&,
                                const tflite::RuntimeShape&, const int8_t*,
                                const tflite::RuntimeShape&, const int8_t*,
                                const tflite::RuntimeShape&, int8_t*) {
  return false;
}
inline bool TrySubInt8Contiguous(int, const tflite::ArithmeticParams&,
                                 const int8_t*, const int8_t*, int8_t*) {
  return false;
}
inline bool TrySubInt8Broadcast(const tflite::ArithmeticParams&,
                                const tflite::RuntimeShape&, const int8_t*,
                                const tflite::RuntimeShape&, const int8_t*,
                                const tflite::RuntimeShape&, int8_t*) {
  return false;
}
inline bool TryAddInt8Contiguous(int, const tflite::ArithmeticParams&,
                                 const int8_t*, const int8_t*, int8_t*) {
  return false;
}
inline bool TryAddInt8Broadcast(const tflite::ArithmeticParams&,
                                const tflite::RuntimeShape&, const int8_t*,
                                const tflite::RuntimeShape&, const int8_t*,
                                const tflite::RuntimeShape&, int8_t*) {
  return false;
}
inline bool TrySquaredDifferenceInt8(bool, const tflite::ArithmeticParams&,
                                     const tflite::RuntimeShape&, const int8_t*,
                                     const tflite::RuntimeShape&, const int8_t*,
                                     const tflite::RuntimeShape&, int8_t*) {
  return false;
}

#endif  // BERT_USE_NPU_ELEMWISE

}  // namespace elemwise
}  // namespace bert_accel

#endif  // PLATFORM_SW_APP_BERT_ELEMWISE_H_
