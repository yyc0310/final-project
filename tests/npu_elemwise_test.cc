#include "Vnpu_elemwise.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/common.h"

namespace {

class ElemBench {
 public:
  Vnpu_elemwise dut;
  uint64_t cycles = 0;

  ElemBench() {
    dut.clk = 0;
    dut.rst_n = 0;
    dut.cmd_start = 0;
    dut.cmd_funct7 = 0;
    dut.cmd_rs1 = 0;
    dut.cmd_rs2 = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  void Tick() {
    ++cycles;
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
  }

  uint32_t Cmd(uint32_t funct7, uint32_t rs1, uint32_t rs2,
               int* out_latency = nullptr) {
    dut.cmd_start = 1;
    dut.cmd_funct7 = funct7;
    dut.cmd_rs1 = rs1;
    dut.cmd_rs2 = rs2;
    Tick();
    dut.cmd_start = 0;
    int lat = 1;
    if (dut.cmd_done) {
      if (out_latency) *out_latency = lat;
      return dut.cmd_out;
    }
    for (int i = 0; i < 1000; ++i) {
      Tick();
      ++lat;
      if (dut.cmd_done) {
        if (out_latency) *out_latency = lat;
        return dut.cmd_out;
      }
    }
    assert(false && "npu_elemwise command timeout");
    return 0;
  }
};

uint32_t PackOutParams(int shift, int offset, int amin, int amax) {
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(shift))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(offset))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(amin))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(amax))) << 24);
}

uint32_t PackModeRs1(uint32_t mode, uint32_t left_shift) {
  return (mode & 3u) | ((left_shift & 31u) << 2);
}

uint32_t PackModeRs2(int in1_off, int in2_off) {
  return (static_cast<uint32_t>(in1_off) & 511u) |
         ((static_cast<uint32_t>(in2_off) & 511u) << 9);
}

uint32_t Pack4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
  return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

int8_t RefMul(int8_t a, int8_t b, int in1_off, int in2_off, int32_t mult,
              int shift, int out_off, int amin, int amax) {
  const int32_t prod = (int32_t(a) + in1_off) * (int32_t(b) + in2_off);
  const int32_t req =
      tflite::MultiplyByQuantizedMultiplier(prod, mult, shift) + out_off;
  return static_cast<int8_t>(std::max(amin, std::min(amax, req)));
}

int8_t RefLutOp(int mode, int8_t a, int8_t b, int in1_off, int in2_off,
                int left_shift, int32_t m1, int s1, int32_t m2, int s2,
                int32_t mo, int so, int out_off, int amin, int amax) {
  const int32_t sc1 = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (int32_t(a) + in1_off) * (1 << left_shift), m1, s1);
  const int32_t sc2 = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (int32_t(b) + in2_off) * (1 << left_shift), m2, s2);
  int32_t raw = 0;
  if (mode == 1) raw = sc1 + sc2;
  else if (mode == 2) raw = sc1 - sc2;
  else {
    const int32_t d = sc1 - sc2;
    raw = d * d;
  }
  const int32_t req =
      tflite::MultiplyByQuantizedMultiplier(raw, mo, so) + out_off;
  return static_cast<int8_t>(std::max(amin, std::min(amax, req)));
}

}  // namespace

int main() {
  ElemBench tb;
  std::mt19937 rng(42);

  // 1. Reject invalid funct7 & invalid parameters
  assert(tb.Cmd(0, 0, 0) == 1);
  assert(tb.Cmd(10, 0, 0) == 1);
  assert(tb.Cmd(1, 0x80000000u, 0) == 1);                     // neg mult
  assert(tb.Cmd(1, 1u << 30, PackOutParams(-32, 0, -128, 127)) == 1);
  assert(tb.Cmd(1, 1u << 30, PackOutParams(31, 0, -128, 127)) == 1);
  assert(tb.Cmd(1, 1u << 30, PackOutParams(0, 0, 10, -10)) == 1);
  assert(tb.Cmd(2, PackModeRs1(0, 21), 0) == 1);               // left_shift > 20
  assert(tb.Cmd(2, 1u << 7, 0) == 1);                          // reserved bits
  assert(tb.Cmd(2, 0, PackModeRs2(129, 0)) == 1);              // off1 > 128
  assert(tb.Cmd(2, 0, PackModeRs2(0, -129)) == 1);             // off2 < -128
  assert(tb.Cmd(3, 0x80000000u, 0) == 1);
  assert(tb.Cmd(3, 1u << 30, 1u) == 1);                        // shift > 0
  assert(tb.Cmd(3, 1u << 30, 0x100u) == 1);                    // upper bits set
  assert(tb.Cmd(9, 2, 0) == 1);
  assert(tb.Cmd(9, 0, 256) == 1);

  // 2. Verify LUT build & QUERY_LUT across all 256 entries for multiple params
  for (int lshift : {0, 7, 20}) {
    for (int off1 : {-128, -35, 0, 128}) {
      const int off2 = -off1;
      assert(tb.Cmd(2, PackModeRs1(2, lshift), PackModeRs2(off1, off2)) == 0);
      const int32_t m1 = 1073741824 + (rng() & 0x3fffffff);
      const int32_t m2 = 1073741824 + (rng() & 0x3fffffff);
      for (int s1 : {0, -1, -7, -12, -18, -31}) {
        const int s2 = (s1 == -31) ? 0 : s1 - 1;
        assert(tb.Cmd(3, uint32_t(m1), uint32_t(uint8_t(int8_t(s1)))) == 0);
        assert(tb.Cmd(4, uint32_t(m2), uint32_t(uint8_t(int8_t(s2)))) == 0);
        for (int idx = 0; idx < 256; ++idx) {
          const int8_t val = static_cast<int8_t>(static_cast<uint8_t>(idx));
          const int32_t exp1 =
              tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                  (int32_t(val) + off1) * (1 << lshift), m1, s1);
          const int32_t exp2 =
              tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
                  (int32_t(val) + off2) * (1 << lshift), m2, s2);
          const int32_t got1 = static_cast<int32_t>(tb.Cmd(9, 0, idx));
          const int32_t got2 = static_cast<int32_t>(tb.Cmd(9, 1, idx));
          assert(got1 == exp1);
          assert(got2 == exp2);
        }
      }
    }
  }
  std::puts("PASS LUT build & QUERY_LUT exhaustive 256-entry verification");

  // 3. Verify MUL across positive/negative shifts, extreme offsets, and clamps
  size_t total_elem_checks = 0;
  struct MulCfg {
    int in1_off, in2_off, out_off, amin, amax, shift;
    int32_t mult;
  };
  std::vector<MulCfg> mul_cfgs = {
      {127, 127, 127, -128, 127, 6, 1315991680},     // BERT op#4 (+6 shift)
      {-128, -128, -128, -128, 127, -7, 1077952646}, // BERT op#12
      {35, 128, -58, -128, 127, -6, 1239495086},     // BERT op#13
      {37, 128, 127, -128, 127, -16, 1161046045},    // BERT op#24
      {-128, 128, -12, -100, 110, 0, 1u << 30},      // Zero shift + clamp
      {128, -128, 5, 0, 127, 14, 1500000000},        // ReLU clamp + large +shift
  };
  for (const auto& c : mul_cfgs) {
    assert(tb.Cmd(1, uint32_t(c.mult),
                  PackOutParams(c.shift, c.out_off, c.amin, c.amax)) == 0);
    assert(tb.Cmd(2, PackModeRs1(0, 0), PackModeRs2(c.in1_off, c.in2_off)) == 0);

    // Corner word + randomized words using EXEC_SYNC and pipeline
    std::vector<std::pair<uint32_t, uint32_t>> pairs = {
        {Pack4(-128, 127, 0, -1), Pack4(-128, 127, 127, -128)},
        {Pack4(127, -128, -1, 0), Pack4(-128, 127, 0, 1)},
    };
    for (int i = 0; i < 400; ++i) {
      pairs.push_back({uint32_t(rng()), uint32_t(rng())});
    }
    int lat = 0;
    assert(tb.Cmd(6, pairs[0].first, pairs[0].second, &lat) == 0);
    assert(lat == 1);
    for (size_t i = 1; i < pairs.size(); ++i) {
      const uint32_t got = tb.Cmd(7, pairs[i].first, pairs[i].second);
      uint32_t exp = 0;
      for (int k = 0; k < 4; ++k) {
        const int8_t a = static_cast<int8_t>(pairs[i - 1].first >> (8 * k));
        const int8_t b = static_cast<int8_t>(pairs[i - 1].second >> (8 * k));
        const int8_t r = RefMul(a, b, c.in1_off, c.in2_off, c.mult, c.shift,
                                c.out_off, c.amin, c.amax);
        exp |= uint32_t(uint8_t(r)) << (8 * k);
      }
      assert(got == exp);
      total_elem_checks += 4;
    }
    const uint32_t last_got = tb.Cmd(8, 0, 0);
    uint32_t last_exp = 0;
    for (int k = 0; k < 4; ++k) {
      const int8_t a = static_cast<int8_t>(pairs.back().first >> (8 * k));
      const int8_t b = static_cast<int8_t>(pairs.back().second >> (8 * k));
      const int8_t r = RefMul(a, b, c.in1_off, c.in2_off, c.mult, c.shift,
                              c.out_off, c.amin, c.amax);
      last_exp |= uint32_t(uint8_t(r)) << (8 * k);
    }
    assert(last_got == last_exp);
    total_elem_checks += 4;
  }

  // 4. Verify ADD (1), SUB (2), and SQDIFF (3) across randomized & corner inputs
  for (int mode : {1, 2, 3}) {
    const int lshift = (mode == 3) ? 7 : 20;
    for (int trial = 0; trial < 6; ++trial) {
      const int in1_off = (trial % 3 == 0) ? -128 : (trial % 3 == 1 ? 128 : 35);
      const int in2_off = (trial % 2 == 0) ? 128 : -95;
      const int out_off = (trial % 2 == 0) ? -128 : 42;
      const int amin = (trial % 2 == 0) ? -128 : -64;
      const int amax = (trial % 2 == 0) ? 127 : 99;
      const int32_t m1 = 1073741824 + (rng() & 0x3fffffff);
      const int32_t m2 = 1073741824 + (rng() & 0x3fffffff);
      const int s1 = (mode == 3) ? -(trial % 5) : -(trial % 3);
      const int s2 = (mode == 3) ? -7 - (trial % 6) : -(trial * 3);
      const int32_t mo = 1073741824 + (rng() & 0x3fffffff);
      const int so = (mode == 3) ? -19 : -18;

      assert(tb.Cmd(1, uint32_t(mo), PackOutParams(so, out_off, amin, amax)) == 0);
      assert(tb.Cmd(2, PackModeRs1(mode, lshift), PackModeRs2(in1_off, in2_off)) == 0);
      assert(tb.Cmd(3, uint32_t(m1), uint32_t(uint8_t(int8_t(s1)))) == 0);
      assert(tb.Cmd(4, uint32_t(m2), uint32_t(uint8_t(int8_t(s2)))) == 0);

      std::vector<std::pair<uint32_t, uint32_t>> pairs = {
          {Pack4(-128, 127, 0, -1), Pack4(127, -128, -1, 0)},
          {Pack4(-128, -128, 127, 127), Pack4(-128, 127, 127, -128)},
      };
      for (int i = 0; i < 300; ++i) {
        pairs.push_back({uint32_t(rng()), uint32_t(rng())});
      }
      assert(tb.Cmd(6, pairs[0].first, pairs[0].second) == 0);
      for (size_t i = 1; i < pairs.size(); ++i) {
        const uint32_t got = tb.Cmd(7, pairs[i].first, pairs[i].second);
        uint32_t exp = 0;
        for (int k = 0; k < 4; ++k) {
          const int8_t a = static_cast<int8_t>(pairs[i - 1].first >> (8 * k));
          const int8_t b = static_cast<int8_t>(pairs[i - 1].second >> (8 * k));
          const int8_t r = RefLutOp(mode, a, b, in1_off, in2_off, lshift,
                                    m1, s1, m2, s2, mo, so, out_off, amin, amax);
          exp |= uint32_t(uint8_t(r)) << (8 * k);
        }
        assert(got == exp);
        total_elem_checks += 4;
      }
      const uint32_t last_got = tb.Cmd(8, 0, 0);
      uint32_t last_exp = 0;
      for (int k = 0; k < 4; ++k) {
        const int8_t a = static_cast<int8_t>(pairs.back().first >> (8 * k));
        const int8_t b = static_cast<int8_t>(pairs.back().second >> (8 * k));
        const int8_t r = RefLutOp(mode, a, b, in1_off, in2_off, lshift,
                                  m1, s1, m2, s2, mo, so, out_off, amin, amax);
        last_exp |= uint32_t(uint8_t(r)) << (8 * k);
      }
      assert(last_got == last_exp);
      total_elem_checks += 4;
    }
  }

  // 5. Sweep exact pipeline timing corners: delay 0..9 cycles between PRIME and STEP/DRAIN
  //    plus defensive interlock when CFG/EXEC_SYNC/QUERY arrives mid-flight.
  for (int mode : {0, 2, 3}) {  // 4-stage (MUL), 5-stage (SUB), 6-stage (SQDIFF)
    if (mode == 0) {
      assert(tb.Cmd(1, 1u << 30, PackOutParams(-6, 10, -128, 127)) == 0);
      assert(tb.Cmd(2, PackModeRs1(0, 0), PackModeRs2(5, -7)) == 0);
    } else if (mode == 2) {
      assert(tb.Cmd(1, 1u << 30, PackOutParams(-18, 0, -128, 127)) == 0);
      assert(tb.Cmd(2, PackModeRs1(2, 20), PackModeRs2(-35, 95)) == 0);
      assert(tb.Cmd(3, 1u << 30, uint32_t(uint8_t(int8_t(-2)))) == 0);
      assert(tb.Cmd(4, 1u << 30, uint32_t(uint8_t(int8_t(-5)))) == 0);
    } else {
      assert(tb.Cmd(1, 1u << 30, PackOutParams(-18, -128, -128, 127)) == 0);
      assert(tb.Cmd(2, PackModeRs1(3, 7), PackModeRs2(-35, 95)) == 0);
      assert(tb.Cmd(3, 1u << 30, uint32_t(uint8_t(int8_t(-1)))) == 0);
      assert(tb.Cmd(4, 1u << 30, uint32_t(uint8_t(int8_t(-7)))) == 0);
    }
    const uint32_t w0 = 0x11223344u, w1 = 0x55667788u, w2 = 0x99aabbccu;
    const uint32_t e0 = tb.Cmd(5, w0, w1);
    const uint32_t e1 = tb.Cmd(5, w1, w2);
    const uint32_t e2 = tb.Cmd(5, w2, w0);
    const int min_ready_delay = (mode == 0) ? 4 : (mode == 2 ? 5 : 6);

    for (int delay = 0; delay <= 9; ++delay) {
      assert(tb.Cmd(6, w0, w1) == 0);
      for (int d = 0; d < delay; ++d) tb.Tick();
      int step_lat = 0;
      assert(tb.Cmd(7, w1, w2, &step_lat) == e0);
      if (delay >= min_ready_delay) assert(step_lat == 1);
      for (int d = 0; d < delay; ++d) tb.Tick();
      int drain_lat = 0;
      assert(tb.Cmd(8, 0, 0, &drain_lat) == e1);
      if (delay >= min_ready_delay) assert(drain_lat == 1);
    }

    // Defensive flush interlock: PRIME then immediately issue EXEC_SYNC / QUERY / CFG
    assert(tb.Cmd(6, w0, w1) == 0);
    assert(tb.Cmd(5, w2, w0) == e2);
    assert(tb.Cmd(8, 0, 0) == 0); // already drained

    assert(tb.Cmd(6, w0, w1) == 0);
    assert(tb.Cmd(2, PackModeRs1(mode, mode == 0 ? 0 : (mode == 2 ? 20 : 7)),
                  PackModeRs2(mode == 0 ? 5 : -35, mode == 0 ? -7 : 95)) == 0);
    assert(tb.Cmd(5, w1, w2) == e1);
  }

  std::printf("PASS npu_elemwise RTL suite (%zu elementwise outputs, all pipeline delays & interlocks)\n",
              total_elem_checks);
  return 0;
}
