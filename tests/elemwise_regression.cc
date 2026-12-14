#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "bert_elemwise.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"

#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SUB_H_
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_ADD_H_
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_PROCESS_BROADCAST_SHAPES_H_
#define reference_integer_ops baseline_integer_ops
#define reference_ops baseline_ops
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/sub.h"
#undef reference_integer_ops
#undef reference_ops

#if BERT_USE_NPU_ELEMWISE
static int g_mock_legacy_ret = -1;

// Self-contained host model of CUSTOM-0 funct3=1 (commands 1..9) matching npu_elemwise.v.
uint32_t software_cfu_raw(uint32_t funct3, uint32_t command, CfuWord x,
                          CfuWord y) {
  assert(funct3 == 1);
  if (g_mock_legacy_ret >= 0) {
    return static_cast<uint32_t>(g_mock_legacy_ret);
  }
  static int32_t out_mult = 0;
  static int out_shift = 0, out_off = 0, act_min = -128, act_max = 127;
  static uint32_t mode = 0, lshift = 0;
  static int in1_off = 0, in2_off = 0;
  static int32_t lut1[256]{}, lut2[256]{};
  static bool pipe_busy = false;
  static uint32_t pipe_res = 0;

  const auto signed_off = [](uint32_t v) -> int {
    const int low = v & 511u;
    return low >= 256 ? low - 512 : low;
  };
  const auto eval_word = [&](uint32_t a, uint32_t b) -> uint32_t {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
      const uint8_t au = static_cast<uint8_t>(a >> (8 * lane));
      const uint8_t bu = static_cast<uint8_t>(b >> (8 * lane));
      int32_t val = 0;
      if (mode == 0) {
        val = (int32_t(static_cast<int8_t>(au)) + in1_off) *
              (int32_t(static_cast<int8_t>(bu)) + in2_off);
      } else if (mode == 1) {
        val = lut1[au] + lut2[bu];
      } else if (mode == 2) {
        val = lut1[au] - lut2[bu];
      } else {
        const int32_t d = lut1[au] - lut2[bu];
        val = d * d;
      }
      const int32_t req =
          tflite::MultiplyByQuantizedMultiplier(val, out_mult, out_shift) +
          out_off;
      const int8_t cl =
          static_cast<int8_t>(std::max(act_min, std::min(act_max, req)));
      out |= static_cast<uint32_t>(static_cast<uint8_t>(cl)) << (8 * lane);
    }
    return out;
  };

  switch (command) {
    case 1:
      pipe_busy = false;
      out_mult = static_cast<int32_t>(x);
      out_shift = static_cast<int8_t>(y);
      out_off = static_cast<int8_t>(y >> 8);
      act_min = static_cast<int8_t>(y >> 16);
      act_max = static_cast<int8_t>(y >> 24);
      return (out_mult < 0 || out_shift < -31 || out_shift > 30 ||
              act_min > act_max) ? 1u : 0u;
    case 2:
      pipe_busy = false;
      mode = x & 3u;
      lshift = (x >> 2) & 31u;
      in1_off = signed_off(y);
      in2_off = signed_off(y >> 9);
      return ((x >> 7) || (y >> 18) || lshift > 20 ||
              in1_off < -128 || in1_off > 128 ||
              in2_off < -128 || in2_off > 128) ? 1u : 0u;
    case 3:
    case 4: {
      pipe_busy = false;
      const int32_t mult = static_cast<int32_t>(x);
      const int shift = static_cast<int8_t>(y);
      if (mult < 0 || (y >> 8) != 0 || shift < -31 || shift > 0) return 1u;
      const int off = (command == 4) ? in2_off : in1_off;
      int32_t* tgt = (command == 4) ? lut2 : lut1;
      for (int v = 0; v < 256; ++v) {
        const int32_t s = (int32_t(static_cast<int8_t>(v)) + off) * (1 << lshift);
        tgt[v] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(s, mult,
                                                                        shift);
      }
      return 0u;
    }
    case 5:
      pipe_busy = false;
      return eval_word(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
    case 6:
      pipe_res = eval_word(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
      pipe_busy = true;
      return 0u;
    case 7: {
      if (!pipe_busy) return 0u;
      const uint32_t r = pipe_res;
      pipe_res = eval_word(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
      return r;
    }
    case 8:
      if (!pipe_busy) return 0u;
      pipe_busy = false;
      return pipe_res;
    default:
      return 1u;
  }
}
#endif

namespace {

int8_t RefSqDiff(int8_t x, int8_t y, const tflite::ArithmeticParams& params) {
  const int32_t v1 = (params.input1_offset + x) * (1 << params.left_shift);
  const int32_t v2 = (params.input2_offset + y) * (1 << params.left_shift);
  const int32_t s1 = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      v1, params.input1_multiplier, params.input1_shift);
  const int32_t s2 = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      v2, params.input2_multiplier, params.input2_shift);
  const int32_t d = s1 - s2;
  const int32_t sq = d * d;
  const int32_t raw = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                          sq, params.output_multiplier, params.output_shift) +
                      params.output_offset;
  return static_cast<int8_t>(std::min(
      params.quantized_activation_max,
      std::max(params.quantized_activation_min, raw)));
}

void CheckContiguous(int count, int align1, int align2, int align_out,
                     const tflite::ArithmeticParams& mul_p,
                     const tflite::ArithmeticParams& sub_p,
                     const tflite::ArithmeticParams& sq_p,
                     std::mt19937& rng) {
  const int32_t dims[] = {count};
  const tflite::RuntimeShape shape(1, dims);
  std::vector<int8_t> b1(count + 16), b2(count + 16), be(count + 16), ba(count + 16);
  int8_t* in1 = b1.data() + align1;
  int8_t* in2 = b2.data() + align2;
  int8_t* exp = be.data() + align_out;
  int8_t* act = ba.data() + align_out;
  for (int i = 0; i < count; ++i) {
    in1[i] = static_cast<int8_t>(rng());
    in2[i] = static_cast<int8_t>(rng());
  }

  // MUL + in-place checks
  tflite::baseline_integer_ops::Mul(mul_p, shape, in1, shape, in2, shape, exp);
  tflite::reference_integer_ops::Mul(mul_p, shape, in1, shape, in2, shape, act);
  assert(std::equal(exp, exp + count, act));
  std::copy_n(in1, count, act);
  tflite::reference_integer_ops::Mul(mul_p, shape, act, shape, in2, shape, act);
  assert(std::equal(exp, exp + count, act));
  std::copy_n(in2, count, act);
  tflite::reference_integer_ops::Mul(mul_p, shape, in1, shape, act, shape, act);
  assert(std::equal(exp, exp + count, act));

  // SUB + in-place checks
  tflite::baseline_ops::Sub(sub_p, shape, in1, shape, in2, shape, exp);
  tflite::reference_ops::Sub(sub_p, shape, in1, shape, in2, shape, act);
  assert(std::equal(exp, exp + count, act));
  std::copy_n(in1, count, act);
  tflite::reference_ops::Sub(sub_p, shape, act, shape, in2, shape, act);
  assert(std::equal(exp, exp + count, act));

#if BERT_USE_NPU_ELEMWISE
  // SQUARED_DIFFERENCE (contiguous)
  for (int i = 0; i < count; ++i) exp[i] = RefSqDiff(in1[i], in2[i], sq_p);
  assert(bert_accel::elemwise::TrySquaredDifferenceInt8(
      false, sq_p, shape, in1, shape, in2, shape, act));
  assert(std::equal(exp, exp + count, act));

  // ADD (hardware helper parity check)
  tflite::baseline_integer_ops::Add(sub_p, shape, in1, shape, in2, shape, exp);
  assert(bert_accel::elemwise::TryAddInt8Contiguous(count, sub_p, in1, in2, act));
  assert(std::equal(exp, exp + count, act));
#endif
}

void CheckBroadcast(const tflite::RuntimeShape& s1,
                    const tflite::RuntimeShape& s2,
                    const tflite::RuntimeShape& so,
                    const tflite::ArithmeticParams& mul_p,
                    const tflite::ArithmeticParams& sub_p,
                    const tflite::ArithmeticParams& sq_p,
                    std::mt19937& rng) {
  std::vector<int8_t> in1(s1.FlatSize()), in2(s2.FlatSize());
  std::vector<int8_t> exp(so.FlatSize()), act(so.FlatSize());
  for (auto& v : in1) v = static_cast<int8_t>(rng());
  for (auto& v : in2) v = static_cast<int8_t>(rng());

  tflite::baseline_integer_ops::BroadcastMul4DSlow(
      mul_p, s1, in1.data(), s2, in2.data(), so, exp.data());
  tflite::reference_integer_ops::BroadcastMul4DSlow(
      mul_p, s1, in1.data(), s2, in2.data(), so, act.data());
  assert(exp == act);

  tflite::baseline_ops::BroadcastQuantSubSlow(
      sub_p, s1, in1.data(), s2, in2.data(), so, exp.data());
  tflite::reference_ops::BroadcastQuantSubSlow(
      sub_p, s1, in1.data(), s2, in2.data(), so, act.data());
  assert(exp == act);

#if BERT_USE_NPU_ELEMWISE
  if (bert_accel::elemwise::detail::Classify2DBroadcast(s1, s2, so).kind !=
      bert_accel::elemwise::detail::BroadcastKind::kUnsupported) {
    tflite::baseline_integer_ops::BroadcastAdd4DSlow(
        sub_p, s1, in1.data(), s2, in2.data(), so, exp.data());
    assert(bert_accel::elemwise::TryAddInt8Broadcast(
        sub_p, s1, in1.data(), s2, in2.data(), so, act.data()));
    assert(exp == act);

    tflite::baseline_integer_ops::BroadcastBinaryFunction4DSlow(
        sq_p, s1, in1.data(), s2, in2.data(), so, exp.data(),
        tflite::baseline_integer_ops::CheckArithmeticParams, RefSqDiff);
    assert(bert_accel::elemwise::TrySquaredDifferenceInt8(
        true, sq_p, s1, in1.data(), s2, in2.data(), so, act.data()));
    assert(exp == act);
  }
#endif
}

}  // namespace

int main() {
  std::mt19937 rng(2026);

  tflite::ArithmeticParams mul_p{};
  mul_p.input1_offset = 35;
  mul_p.input2_offset = 128;
  mul_p.output_offset = -58;
  mul_p.output_multiplier = 1239495086;
  mul_p.output_shift = -6;
  mul_p.quantized_activation_min = -128;
  mul_p.quantized_activation_max = 127;

  tflite::ArithmeticParams mul_pos_p = mul_p;
  mul_pos_p.input1_offset = 127;
  mul_pos_p.input2_offset = 127;
  mul_pos_p.output_offset = 127;
  mul_pos_p.output_multiplier = 1315991680;
  mul_pos_p.output_shift = 6;

  tflite::ArithmeticParams sub_p{};
  sub_p.left_shift = 20;
  sub_p.input1_offset = -11;
  sub_p.input2_offset = -3;
  sub_p.output_offset = 3;
  tflite::QuantizeMultiplierSmallerThanOneExp(0.5, &sub_p.input1_multiplier,
                                              &sub_p.input1_shift);
  tflite::QuantizeMultiplierSmallerThanOneExp(0.35, &sub_p.input2_multiplier,
                                              &sub_p.input2_shift);
  tflite::QuantizeMultiplierSmallerThanOneExp(0.000006, &sub_p.output_multiplier,
                                              &sub_p.output_shift);
  sub_p.quantized_activation_min = -100;
  sub_p.quantized_activation_max = 115;

  tflite::ArithmeticParams sq_p{};
  sq_p.left_shift = 7;
  sq_p.input1_offset = 35;
  sq_p.input2_offset = -95;
  sq_p.output_offset = -128;
  tflite::QuantizeMultiplierSmallerThanOneExp(0.5, &sq_p.input1_multiplier,
                                              &sq_p.input1_shift);
  tflite::QuantizeMultiplierSmallerThanOneExp(0.007, &sq_p.input2_multiplier,
                                              &sq_p.input2_shift);
  tflite::QuantizeMultiplierSmallerThanOneExp(0.000004, &sq_p.output_multiplier,
                                              &sq_p.output_shift);
  sq_p.quantized_activation_min = -128;
  sq_p.quantized_activation_max = 127;

  // 1. Odd sizes, small sizes, large sizes, and unaligned pointer combinations
  for (int count : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 125, 512, 1025}) {
    for (int align = 0; align < 4; ++align) {
      CheckContiguous(count, align, (align + 1) & 3, (align + 2) & 3,
                      (align & 1) ? mul_pos_p : mul_p, sub_p, sq_p, rng);
    }
  }

  // 2. All BERT broadcast shapes + exotic 3-group fallback broadcast ([2,1,4] vs [1,3,4])
  const auto sh = [](std::initializer_list<int32_t> d) {
    return tflite::RuntimeShape(static_cast<int>(d.size()), d.begin());
  };
  const auto scalar = tflite::RuntimeShape();

  CheckBroadcast(sh({1, 8, 125, 125}), scalar, sh({1, 8, 125, 125}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(scalar, sh({1, 1, 1, 125}), sh({1, 1, 1, 125}),
                 mul_pos_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({1, 125, 1}), sh({512}), sh({1, 125, 512}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({1, 125, 1}), sh({1, 125, 512}), sh({1, 125, 512}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({1, 125, 512}), sh({1, 125, 1}), sh({1, 125, 512}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({512}), sh({1, 125, 512}), sh({1, 125, 512}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({1, 125, 512}), sh({512}), sh({1, 125, 512}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({1, 8, 125, 125}), sh({1, 1, 1, 125}), sh({1, 8, 125, 125}),
                 mul_p, sub_p, sq_p, rng);
  CheckBroadcast(sh({1, 125}), sh({16, 1}), sh({16, 125}),
                 mul_p, sub_p, sq_p, rng);
  // Multi-axis 3-group fallback
  CheckBroadcast(sh({2, 1, 4}), sh({1, 3, 4}), sh({2, 3, 4}),
                 mul_p, sub_p, sq_p, rng);

#if BERT_USE_NPU_ELEMWISE
  {
    const auto& ew = bert_accel::elemwise::Counters();
    assert(ew.mul_ok > 0 && ew.sub_ok > 0 && ew.sqdiff_ok > 0 && ew.add_ok > 0);
    // Only the [2,1,4] vs [1,3,4] mul+sub fallback (2 fallbacks) should occur
    assert(ew.fallback == 2);
  }

  // Verify runtime SIMD probe rejects legacy bitstreams returning 0 or 1 and
  // falls back safely to CPU reference kernels without corrupting outputs.
  for (int legacy_ret : {0, 1}) {
    g_mock_legacy_ret = legacy_ret;
    bert_accel::elemwise::ResetHardwareProbe();
    assert(!bert_accel::elemwise::HardwareAvailable());

    const int n = 17;
    std::vector<int8_t> a(n), b(n), got_mul(n), exp_mul(n), got_sub(n), exp_sub(n), dummy(n);
    std::uniform_int_distribution<int> dist(-128, 127);
    for (int i = 0; i < n; ++i) {
      a[i] = static_cast<int8_t>(dist(rng));
      b[i] = static_cast<int8_t>(dist(rng));
    }
    const auto shape = sh({1, 1, 1, n});
    const uint32_t fb_before = bert_accel::elemwise::Counters().fallback;

    tflite::reference_integer_ops::Mul(mul_p, shape, a.data(), shape, b.data(),
                                       shape, got_mul.data());
    tflite::baseline_integer_ops::Mul(mul_p, shape, a.data(), shape, b.data(),
                                      shape, exp_mul.data());
    assert(got_mul == exp_mul);

    tflite::reference_ops::Sub(sub_p, shape, a.data(), shape, b.data(),
                               shape, got_sub.data());
    tflite::baseline_ops::Sub(sub_p, shape, a.data(), shape, b.data(),
                              shape, exp_sub.data());
    assert(got_sub == exp_sub);

    assert(!bert_accel::elemwise::TrySquaredDifferenceInt8(
        false, sq_p, shape, a.data(), shape, b.data(), shape, dummy.data()));
    std::vector<int8_t> got_add(n), exp_add(n);
    tflite::reference_integer_ops::Add(sub_p, shape, a.data(), shape, b.data(),
                                      shape, got_add.data());
    tflite::baseline_integer_ops::Add(sub_p, shape, a.data(), shape, b.data(),
                                     shape, exp_add.data());
    assert(got_add == exp_add);
    assert(bert_accel::elemwise::Counters().fallback == fb_before + 3 + BERT_USE_NPU_ADD);
  }
  g_mock_legacy_ret = -1;
  bert_accel::elemwise::ResetHardwareProbe();
  assert(bert_accel::elemwise::HardwareAvailable());
#endif

  std::printf("PASS elemwise_regression (BERT_USE_NPU_ELEMWISE=%d)\n",
              BERT_USE_NPU_ELEMWISE);
  return 0;
}
