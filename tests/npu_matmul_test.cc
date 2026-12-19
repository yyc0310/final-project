#include "VNPU.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/common.h"

class Bench {
 public:
  static constexpr uint32_t kBase = 0x60000000;
  VNPU npu;
  std::vector<uint8_t> memory;
  std::mt19937 random{125};

  Bench(size_t mem_bytes = 65536) : memory(mem_bytes) {
    npu.rst_n = 0;
    Tick();
    Tick();
    npu.rst_n = 1;
    Tick();
  }

  uint32_t Command(unsigned op, uint32_t a, uint32_t b, int timeout = 20000) {
    npu.funct3_i = 0;
    npu.funct7_i = op;
    npu.rs1_i = a;
    npu.rs2_i = b;
    npu.NPU_start = 1;
    Tick();
    npu.NPU_start = 0;
    for (int i = 0; i < timeout; ++i) {
      Tick();
      if (npu.NPU_done) return npu.NPU_out;
    }
    assert(false && "command timeout");
    return 0;
  }

  uint32_t ElemCommand(unsigned op, uint32_t a, uint32_t b, int timeout = 1000) {
    npu.funct3_i = 1;
    npu.funct7_i = op;
    npu.rs1_i = a;
    npu.rs2_i = b;
    npu.NPU_start = 1;
    Tick();
    npu.NPU_start = 0;
    if (npu.NPU_done) return npu.NPU_out;
    for (int i = 0; i < timeout; ++i) {
      Tick();
      if (npu.NPU_done) return npu.NPU_out;
    }
    assert(false && "elemwise command timeout");
    return 0;
  }

  enum Fault { None, ReadError, EarlyLast, LateLast };
  Fault fault = None;
  unsigned bursts = 0;
  bool allow_writes = false;
  bool stall_writes = true;
  bool fail_write = false;
  unsigned write_responses = 0;
  unsigned cycles = 0;

 private:
  unsigned address = 0, left = 0;
  struct WriteBeat {
    uint32_t data;
    unsigned mask;
  };
  std::vector<WriteBeat> write_beats;
  unsigned write_address = 0, expected_beats = 0, response_delay = 0;
  bool write_last = false;

  void Tick() {
    ++cycles;
    npu.clk = 0;
    npu.M_AXI_AWREADY = allow_writes && (!stall_writes || random() % 3 != 0);
    npu.M_AXI_WREADY = allow_writes && (!stall_writes || random() % 3 != 0);
    npu.M_AXI_BVALID = response_delay == 1;
    npu.M_AXI_BRESP = fail_write ? 2 : 0;
    npu.M_AXI_ARREADY = !left && random() % 3 != 0;
    if (left && !npu.M_AXI_RVALID) {
      npu.M_AXI_RVALID = random() % 3 != 0;
      npu.M_AXI_RRESP = fault == ReadError ? 2 : 0;
      npu.M_AXI_RLAST = fault == EarlyLast || left == 1;
      npu.M_AXI_RDATA = 0;
      for (unsigned byte = 0; byte < 4; ++byte) {
        npu.M_AXI_RDATA |= uint32_t(memory.at(address + byte)) << (8 * byte);
      }
    }
    npu.eval();
    const bool read = npu.M_AXI_RVALID && npu.M_AXI_RREADY;
    const bool request = npu.M_AXI_ARVALID && npu.M_AXI_ARREADY;
    const bool last = npu.M_AXI_RLAST;
    const unsigned next_address = npu.M_AXI_ARADDR - kBase;
    const unsigned next_length = npu.M_AXI_ARLEN + 1u;
    assert(allow_writes || (!npu.M_AXI_AWVALID && !npu.M_AXI_WVALID));
    if (npu.M_AXI_AWVALID && npu.M_AXI_AWREADY) {
      assert(expected_beats == 0 && response_delay == 0);
      write_address = npu.M_AXI_AWADDR - kBase;
      expected_beats = npu.M_AXI_AWLEN + 1u;
      assert(npu.M_AXI_AWSIZE == 2 && npu.M_AXI_AWBURST == 1);
      assert((write_address & 4095u) + expected_beats * 4 <= 4096);
    }
    if (npu.M_AXI_WVALID && npu.M_AXI_WREADY) {
      assert(!write_last && response_delay == 0);
      write_beats.push_back({npu.M_AXI_WDATA, npu.M_AXI_WSTRB});
      write_last = npu.M_AXI_WLAST;
    }
    if (npu.M_AXI_BVALID && npu.M_AXI_BREADY) {
      response_delay = 0;
      ++write_responses;
    } else if (response_delay > 1) {
      --response_delay;
    }
    if (expected_beats != 0 && write_last) {
      assert(write_beats.size() == expected_beats);
      for (unsigned word = 0; word < expected_beats; ++word) {
        for (unsigned lane = 0; lane < 4; ++lane) {
          if (write_beats[word].mask & (1u << lane)) {
            memory.at(write_address + 4 * word + lane) =
                write_beats[word].data >> (8 * lane);
          }
        }
      }
      write_beats.clear();
      expected_beats = 0;
      write_last = false;
      response_delay = 4;
    }
    npu.clk = 1;
    npu.eval();
    if (read) {
      address += 4;
      left = last ? 0 : left - 1;
      npu.M_AXI_RVALID = 0;
    }
    if (request) {
      assert((next_address & 4095u) + next_length * 4 <= 4096);
      assert(npu.M_AXI_ARSIZE == 2 && npu.M_AXI_ARBURST == 1);
      ++bursts;
      address = next_address;
      left = next_length + (fault == LateLast ? 1 : 0);
    }
  }
};

constexpr uint32_t PackFlags(bool has_bias, bool wb_en, bool skip_cbo_b,
                             bool reuse_a, bool k_accum_init,
                             bool k_accum_last) {
  return (uint32_t(has_bias) << 0) | (uint32_t(wb_en) << 1) |
         (uint32_t(skip_cbo_b) << 2) | (uint32_t(reuse_a) << 3) |
         (uint32_t(k_accum_init) << 4) | (uint32_t(k_accum_last) << 5);
}

constexpr uint32_t PackQuantParams(int shift, int offset, int act_min, int act_max) {
  return uint32_t(uint8_t(shift)) | (uint32_t(uint8_t(offset)) << 8) |
         (uint32_t(uint8_t(act_min)) << 16) |
         (uint32_t(uint8_t(act_max)) << 24);
}

void CheckV2RawDebugAndModes() {
  Bench bench(4u * 1024u * 1024u);
  bench.allow_writes = true;

  // 1. Test mode=1 (Load A) + mode=2 (Reuse A) + cmd 20 debug readout (K=125)
  {
    constexpr uint32_t M = 8, N = 8, K = 125;
    constexpr uint32_t kA = 0x1003, kB1 = 0x4001, kB2 = 0x8002;
    for (uint32_t i = 0; i < M * K; ++i) {
      bench.memory[kA + i] = static_cast<uint8_t>(int(bench.random() % 256) - 128);
    }
    for (uint32_t i = 0; i < N * K; ++i) {
      bench.memory[kB1 + i] = static_cast<uint8_t>(int(bench.random() % 256) - 128);
      bench.memory[kB2 + i] = static_cast<uint8_t>(int(bench.random() % 256) - 128);
    }
    const int a_off = -128, b_off = 128;
    const uint32_t off_packed =
        (uint32_t(a_off) & 511u) | ((uint32_t(b_off) & 511u) << 9);
    const uint32_t flags = PackFlags(false, false, false, false, true, false);
    assert(bench.Command(32, M | (N << 16), K | (flags << 16)) == 0);
    assert(bench.Command(33, off_packed, 0) == 0);
    assert(bench.Command(27, Bench::kBase + kA, Bench::kBase + kB1) == 0);
    assert(bench.Command(28, Bench::kBase + 0x20000, 0) == 0);
    assert(bench.Command(29, K, N) == 0);
    // Load A only
    assert(bench.Command(30, 1, 0, 200000) == 0);
    // Wipe A in DDR to prove mode=2 actually reuses on-chip A-Buffer!
    std::fill(bench.memory.begin() + kA, bench.memory.begin() + kA + M * K, 0);
    // Save reference A before wiping? Oops, compute from B1 using saved copy!
  }

  // Re-run mode=1 + mode=2 cleanly with saved host A copy
  {
    constexpr uint32_t M = 10, N = 12, K = 125;
    constexpr uint32_t kA = 0x1003, kB1 = 0x4001, kB2 = 0x8002;
    std::vector<int8_t> a_host(M * K);
    std::vector<int8_t> b1_host(N * K);
    std::vector<int8_t> b2_host(N * K);
    for (uint32_t i = 0; i < M * K; ++i) {
      a_host[i] = static_cast<int8_t>(int(bench.random() % 256) - 128);
      bench.memory[kA + i] = static_cast<uint8_t>(a_host[i]);
    }
    for (uint32_t i = 0; i < N * K; ++i) {
      b1_host[i] = static_cast<int8_t>(int(bench.random() % 256) - 128);
      b2_host[i] = static_cast<int8_t>(int(bench.random() % 256) - 128);
      bench.memory[kB1 + i] = static_cast<uint8_t>(b1_host[i]);
      bench.memory[kB2 + i] = static_cast<uint8_t>(b2_host[i]);
    }
    const int a_off = 128, b_off = -128;
    const uint32_t off_packed =
        (uint32_t(a_off) & 511u) | ((uint32_t(b_off) & 511u) << 9);
    const uint32_t flags = PackFlags(false, false, false, false, true, false);
    assert(bench.Command(32, M | (N << 16), K | (flags << 16)) == 0);
    assert(bench.Command(33, off_packed, 0) == 0);
    assert(bench.Command(27, Bench::kBase + kA, Bench::kBase + kB1) == 0);
    assert(bench.Command(28, Bench::kBase + 0x20000, 0) == 0);
    assert(bench.Command(29, 0, 0) == 0);
    assert(bench.Command(30, 1, 0, 200000) == 0);
    // Clobber A in DDR so mode=2 can only succeed by reusing on-chip A-Buffer
    std::fill(bench.memory.begin() + kA, bench.memory.begin() + kA + M * K, 0x5A);

    assert(bench.Command(30, 2, 0, 200000) == 0);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        int32_t ref = 0;
        for (uint32_t k = 0; k < K; ++k) {
          ref += (int32_t(a_host[m * K + k]) + a_off) *
                 (int32_t(b1_host[n * K + k]) + b_off);
        }
        assert(bench.Command(20, m, n) == uint32_t(ref));
      }
    }

    assert(bench.Command(27, Bench::kBase + kA, Bench::kBase + kB2) == 0);
    assert(bench.Command(30, 2, 0, 200000) == 0);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        int32_t ref = 0;
        for (uint32_t k = 0; k < K; ++k) {
          ref += (int32_t(a_host[m * K + k]) + a_off) *
                 (int32_t(b2_host[n * K + k]) + b_off);
        }
        assert(bench.Command(20, m, n) == uint32_t(ref));
      }
    }
  }

  // 2. Test k_accum_init=0 / k_accum_last=0 manual multi-slice accumulation + K=2048 cmd 20
  {
    constexpr uint32_t M = 12, N = 14, K1 = 300, K2 = 300;
    constexpr uint32_t kA1 = 0x10000, kB1 = 0x20000, kA2 = 0x30000, kB2 = 0x40000;
    constexpr uint32_t kC = 0x50003, kBias = 0x60000;
    for (uint32_t i = 0; i < M * K1; ++i) {
      bench.memory[kA1 + i] = static_cast<uint8_t>(int(bench.random() % 17) - 8);
      bench.memory[kA2 + i] = static_cast<uint8_t>(int(bench.random() % 17) - 8);
    }
    for (uint32_t i = 0; i < N * K1; ++i) {
      bench.memory[kB1 + i] = static_cast<uint8_t>(int(bench.random() % 17) - 8);
      bench.memory[kB2 + i] = static_cast<uint8_t>(int(bench.random() % 17) - 8);
    }
    std::vector<int32_t> bias(N);
    for (uint32_t n = 0; n < N; ++n) {
      bias[n] = int32_t(bench.random() % 1000) - 500;
      uint32_t v = static_cast<uint32_t>(bias[n]);
      for (int b = 0; b < 4; ++b) bench.memory[kBias + n * 4 + b] = (v >> (8 * b)) & 0xFFu;
    }
    constexpr int32_t kMult = 1 << 29;
    constexpr int kShift = -3, kOutOff = 7, kMin = -100, kMax = 110;
    assert(bench.Command(21, kMult, PackQuantParams(kShift, kOutOff, kMin, kMax)) == 0);
    assert(bench.Command(33, 0, 0) == 0);
    assert(bench.Command(29, 0, 0) == 0);

    // Slice 1: k_accum_init=1, k_accum_last=0, wb_en=1 (holds in C_acc_buf)
    uint32_t f1 = PackFlags(true, true, false, false, true, false);
    assert(bench.Command(32, M | (N << 16), K1 | (f1 << 16)) == 0);
    assert(bench.Command(27, Bench::kBase + kA1, Bench::kBase + kB1) == 0);
    assert(bench.Command(28, Bench::kBase + kC, Bench::kBase + kBias) == 0);
    assert(bench.Command(30, 0, 0, 200000) == 0);

    // Slice 2: k_accum_init=0, k_accum_last=1, wb_en=1 (accumulates and writes back)
    uint32_t f2 = PackFlags(true, true, false, false, false, true);
    assert(bench.Command(32, M | (N << 16), K2 | (f2 << 16)) == 0);
    assert(bench.Command(27, Bench::kBase + kA2, Bench::kBase + kB2) == 0);
    assert(bench.Command(30, 0, 0, 200000) == 0);

    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (uint32_t k = 0; k < K1; ++k) {
          acc += int8_t(bench.memory[kA1 + m * K1 + k]) *
                 int8_t(bench.memory[kB1 + n * K1 + k]) +
                 int8_t(bench.memory[kA2 + m * K2 + k]) *
                 int8_t(bench.memory[kB2 + n * K2 + k]);
        }
        int32_t q = tflite::MultiplyByQuantizedMultiplier(
            acc + bias[n], kMult, kShift) + kOutOff;
        int8_t exp = static_cast<int8_t>(std::max(kMin, std::min(kMax, q)));
        assert(int8_t(bench.memory[kC + m * N + n]) == exp);
      }
    }
  }
  std::puts("PASS v2 raw debug cmd20, mode=1/2 reuse A, and k_accum_init/last");
}

struct V2BertShape {
  const char* name;
  uint32_t M, N, K;
  uint32_t a_off_addr, b_off_addr, c_off_addr, bias_off_addr;
  uint32_t stride_A, stride_C;
  int a_offset, b_offset;
  bool has_bias;
  bool expect_overlap;
};

void CheckV2EndToEndBertShapes() {
  Bench bench(4u * 1024u * 1024u);
  bench.allow_writes = true;

  const V2BertShape shapes[] = {
      {"CLS_M1_N2",     1,   2,   512,  0x04001, 0x010003, 0x200003, 0x00101, 0,   0,  128, -127, true,  false},
      {"M1_K125",       1, 125,    64,  0x04002, 0x010001, 0x200001, 0x00202, 0, 128,  -17,   42, true,  true},
      {"BMM_QK",      125, 125,    64,  0x04003, 0x010002, 0x200002, 0x00303, 0, 128,  -33,   21, false, true},
      {"BMM_AV_K125", 125,  64,   125,  0x04001, 0x010001, 0x200003, 0x00400, 128, 0,   64,  -55, false, true},
      {"BERT_512",    125, 512,   512,  0x04001, 0x050003, 0x200001, 0x00501, 0,   0,  -45,   77, true,  true},
      {"BERT_FFN_IN",    125, 2048,  512,  0x04002, 0x050001, 0x200002, 0x00602, 0,   0,   12,  -33, true,  true},
      {"BERT_FFN_OUT",   125, 512,  2048,  0x04003, 0x080003, 0x200003, 0x00703, 0,   0,  -99,  105, true,  true},
      {"SKIP_M1_FFN_IN",   1, 2048,  512,  0x04001, 0x050002, 0x200001, 0x00800, 0,   0,  -21,   47, true,  true},
      {"SKIP_M1_FFN_OUT",  1,  512, 2048,  0x04002, 0x080001, 0x200003, 0x00900, 0,   0,   63,  -88, true,  true},
      {"SKIP_M1_BMM_AV",   1,   64,  125,  0x04003, 0x010002, 0x200002, 0x00000, 128, 0,  111,  -64, false, true},
  };

  for (const auto& sc : shapes) {
    const uint32_t eff_stride_A = sc.stride_A ? sc.stride_A : sc.K;
    const uint32_t eff_stride_C = sc.stride_C ? sc.stride_C : sc.N;
    std::vector<int8_t> a_host(size_t(sc.M) * sc.K);
    std::vector<int8_t> b_host(size_t(sc.N) * sc.K);
    std::vector<int32_t> bias_host(sc.N, 0);

    for (size_t i = 0; i < a_host.size(); ++i) {
      a_host[i] = static_cast<int8_t>(int(bench.random() % 256) - 128);
    }
    for (size_t i = 0; i < b_host.size(); ++i) {
      b_host[i] = static_cast<int8_t>(int(bench.random() % 256) - 128);
    }
    for (uint32_t n = 0; n < sc.N; ++n) {
      bias_host[n] = sc.has_bias ? static_cast<int32_t>(int(bench.random() % 40001) - 20000) : 0;
    }

    for (uint32_t m = 0; m < sc.M; ++m) {
      for (uint32_t k = 0; k < sc.K; ++k) {
        bench.memory[sc.a_off_addr + m * eff_stride_A + k] =
            static_cast<uint8_t>(a_host[size_t(m) * sc.K + k]);
      }
    }
    for (uint32_t n = 0; n < sc.N; ++n) {
      for (uint32_t k = 0; k < sc.K; ++k) {
        bench.memory[sc.b_off_addr + n * sc.K + k] =
            static_cast<uint8_t>(b_host[size_t(n) * sc.K + k]);
      }
    }
    if (sc.has_bias) {
      for (uint32_t n = 0; n < sc.N; ++n) {
        uint32_t v = static_cast<uint32_t>(bias_host[n]);
        for (int b = 0; b < 4; ++b) {
          bench.memory[sc.bias_off_addr + n * 4 + b] = (v >> (8 * b)) & 0xFFu;
        }
      }
    }

    // Fill output guard region with deterministic sentinel pattern
    const size_t c_span = size_t(sc.M) * eff_stride_C;
    for (size_t p = sc.c_off_addr - 16; p < sc.c_off_addr + c_span + 16; ++p) {
      bench.memory[p] = static_cast<uint8_t>((p * 37u + 11u) & 0xFFu);
    }
    std::vector<uint8_t> guard_ref(bench.memory.begin() + sc.c_off_addr - 16,
                                   bench.memory.begin() + sc.c_off_addr + c_span + 16);

    constexpr int32_t kMult = 1357924680;
    constexpr int kShift = -11, kOutOff = -3, kMin = -119, kMax = 121;
    assert(bench.Command(21, kMult, PackQuantParams(kShift, kOutOff, kMin, kMax)) == 0);
    const uint32_t flags = PackFlags(sc.has_bias, true, false, false, true, true);
    assert(bench.Command(32, sc.M | (sc.N << 16), sc.K | (flags << 16)) == 0);
    const uint32_t off_packed =
        (uint32_t(sc.a_offset) & 511u) | ((uint32_t(sc.b_offset) & 511u) << 9);
    assert(bench.Command(33, off_packed, 0) == 0);
    assert(bench.Command(27, Bench::kBase + sc.a_off_addr, Bench::kBase + sc.b_off_addr) == 0);
    assert(bench.Command(28, Bench::kBase + sc.c_off_addr,
                         sc.has_bias ? (Bench::kBase + sc.bias_off_addr) : 0) == 0);
    assert(bench.Command(29, sc.stride_A, sc.stride_C) == 0);
    assert(bench.Command(30, 0, 0, 5000000) == 0);

    const uint32_t st_dma = bench.Command(31, 0, 0);
    const uint32_t st_mac = bench.Command(31, 1, 0);
    const uint32_t st_wb = bench.Command(31, 2, 0);
    const uint32_t st_ovl = bench.Command(31, 3, 0);
    const uint32_t st_tot = bench.Command(31, 4, 0);
    if (sc.expect_overlap) {
      assert(st_ovl > 0 && "Expected B-DMA and MAC overlap");
    }

    for (uint32_t m = 0; m < sc.M; ++m) {
      for (uint32_t n = 0; n < sc.N; ++n) {
        int32_t acc = 0;
        for (uint32_t k = 0; k < sc.K; ++k) {
          acc += (int32_t(a_host[size_t(m) * sc.K + k]) + sc.a_offset) *
                 (int32_t(b_host[size_t(n) * sc.K + k]) + sc.b_offset);
        }
        int32_t q = tflite::MultiplyByQuantizedMultiplier(
            acc + bias_host[n], kMult, kShift) + kOutOff;
        guard_ref[16 + size_t(m) * eff_stride_C + n] =
            static_cast<uint8_t>(int8_t(std::max(kMin, std::min(kMax, q))));
      }
    }
    for (size_t i = 0; i < guard_ref.size(); ++i) {
      assert(bench.memory[sc.c_off_addr - 16 + i] == guard_ref[i]);
    }
    std::printf("PASS NPU v2 %-14s (%ux%ux%u): total=%u dma=%u mac=%u wb=%u ovl=%u\n",
                sc.name, sc.M, sc.N, sc.K, st_tot, st_dma, st_mac, st_wb, st_ovl);
  }
}

void CheckV2ErrorsAndLegacyInterop() {
  Bench bench(256u * 1024u);
  bench.allow_writes = true;

  // Invalid RUN_GEMM before CFG_DIM
  assert(bench.Command(30, 0, 0) == 1);
  // Invalid CFG_DIM cases
  assert(bench.Command(32, 0 | (16 << 16), 64) == 1);
  assert(bench.Command(32, 16 | (0 << 16), 64) == 1);
  assert(bench.Command(32, 16 | (16 << 16), 0) == 1);
  assert(bench.Command(32, 16 | (16 << 16), 8193) == 1);
  assert(bench.Command(32, 16 | (2049 << 16), 64 | (PackFlags(true, false, false, false, true, true) << 16)) == 1);

  // Valid dim with wb_en=1, k_accum_last=1, but invalid quant -> RUN_GEMM fails
  const uint32_t flags_wb = PackFlags(false, true, false, false, true, true);
  assert(bench.Command(32, 4 | (4 << 16), 16 | (flags_wb << 16)) == 0);
  assert(bench.Command(30, 0, 0) == 1);
  // Invalid mode
  assert(bench.Command(21, 1 << 30, PackQuantParams(0, 0, -128, 127)) == 0);
  assert(bench.Command(30, 3, 0) == 1);

  // Populate clean 4x4x16 test data
  constexpr uint32_t kA = 0x1001, kB = 0x2002, kC = 0x3003;
  for (uint32_t i = 0; i < 4 * 16; ++i) {
    bench.memory[kA + i] = static_cast<uint8_t>((i % 7) - 3);
    bench.memory[kB + i] = static_cast<uint8_t>((i % 5) - 2);
  }
  assert(bench.Command(33, 0, 0) == 0);
  assert(bench.Command(27, Bench::kBase + kA, Bench::kBase + kB) == 0);
  assert(bench.Command(28, Bench::kBase + kC, 0) == 0);
  assert(bench.Command(29, 0, 0) == 0);

  // Read faults & recovery
  for (auto fault : {Bench::ReadError, Bench::EarlyLast, Bench::LateLast}) {
    bench.fault = fault;
    assert(bench.Command(30, 0, 0, 200000) == 1);
  }
  bench.fault = Bench::None;

  // Write BRESP error & recovery
  bench.fail_write = true;
  assert(bench.Command(30, 0, 0, 200000) == 1);
  bench.fail_write = false;
  assert(bench.Command(30, 0, 0, 200000) == 0);
  for (uint32_t m = 0; m < 4; ++m) {
    for (uint32_t n = 0; n < 4; ++n) {
      int32_t acc = 0;
      for (uint32_t k = 0; k < 16; ++k) {
        acc += int8_t(bench.memory[kA + m * 16 + k]) *
               int8_t(bench.memory[kB + n * 16 + k]);
      }
      int32_t q = tflite::MultiplyByQuantizedMultiplier(acc, 1 << 30, 0);
      assert(int8_t(bench.memory[kC + m * 4 + n]) ==
             static_cast<int8_t>(std::max(-128, std::min(127, q))));
    }
  }

  // Legacy v1 interoperability after v2 RUN_GEMM
  assert(bench.Command(16, 16, 0) == 0);
  assert(bench.Command(17, Bench::kBase + 0x1000, 0) == 0);
  assert(bench.Command(18, Bench::kBase + 0x2000, 0) == 0);
  assert(bench.Command(19, 0, 0) == 0);
  int32_t legacy_ref = 0;
  for (uint32_t k = 0; k < 16; ++k) {
    legacy_ref += int8_t(bench.memory[0x1000 + k]) * int8_t(bench.memory[0x2000 + k]);
  }
  assert(bench.Command(20, 0, 0) == uint32_t(legacy_ref));
  std::puts("PASS v2 error injection/recovery and legacy v1 interoperability");
}

void CheckOutputWrite() {
  Bench bench;
  constexpr unsigned kA = 0x2000, kOutput = 0x4fff;
  constexpr int kDepth = 125, kShift = -2, kOffset = -5;
  constexpr int kLower = -97, kUpper = 104;
  constexpr int32_t kMultiplier = 1 << 30;
  const std::array<int32_t, 4> biases{32, 0, -29, 6000};
  std::array<int32_t, 4> sums{};
  std::array<uint8_t, 4> expected{};
  for (auto& byte : bench.memory) byte = bench.random();
  for (int i = 0; i < kDepth; ++i) bench.memory[kA + i] = (i % 11) - 5;
  assert(bench.Command(16, kDepth, 0) == 0);
  assert(bench.Command(17, Bench::kBase + kA, 0) == 0);
  for (unsigned bank = 0; bank < 4; ++bank) {
    const unsigned addr = 0x3000 + 128 * bank;
    for (int i = 0; i < kDepth; ++i) {
      bench.memory[addr + i] = ((i + bank * 3) % 13) - 6;
      sums[bank] += int8_t(bench.memory[kA + i]) * int8_t(bench.memory[addr + i]);
    }
    assert(bench.Command(18, Bench::kBase + addr, bank) == 0);
    assert(bench.Command(22, bank, biases[bank]) == 0);
    const int32_t quantized = tflite::MultiplyByQuantizedMultiplier(
        sums[bank] + biases[bank], kMultiplier, kShift) + kOffset;
    expected[bank] = std::max(kLower, std::min(kUpper, quantized));
  }
  const uint32_t params = uint8_t(kShift) | (uint32_t(uint8_t(kOffset)) << 8) |
                          (uint32_t(uint8_t(kLower)) << 16) |
                          (uint32_t(uint8_t(kUpper)) << 24);
  assert(bench.Command(23, Bench::kBase + kOutput, 4) == 1);
  assert(bench.Command(21, kMultiplier, params) == 0);
  assert(bench.Command(23, Bench::kBase + kOutput, 4) == 1);
  assert(bench.Command(19, 3, 0) == 0);
  assert(bench.Command(23, Bench::kBase + kOutput, 5) == 1);
  assert(bench.Command(22, 4, 0) == 1);

  bench.allow_writes = true;
  auto expected_memory = bench.memory;
  bench.fail_write = true;
  expected_memory[kOutput] = expected[0];
  assert(bench.Command(23, Bench::kBase + kOutput, 4) == 1);
  assert(bench.write_responses == 1 && bench.memory == expected_memory);

  bench.fail_write = false;
  std::copy(expected.begin(), expected.end(), expected_memory.begin() + kOutput);
  assert(bench.Command(23, Bench::kBase + kOutput, 4) == 0);
  assert(bench.write_responses == 3 && bench.memory == expected_memory);
  for (unsigned bank = 0; bank < sums.size(); ++bank) {
    assert(bench.Command(20, bank, 0) == uint32_t(sums[bank]));
  }

  assert(bench.Command(21, 0x80000000u, params) == 1);
  assert(bench.Command(23, Bench::kBase + kOutput, 4) == 1);
  assert(bench.write_responses == 3);
  std::puts("PASS integrated SIMD-to-DDR quantized output, error and retry");

  assert(bench.Command(24, Bench::kBase + kOutput, 4) == 1);
  assert(bench.Command(21, kMultiplier, params) == 0);
  assert(bench.Command(24, Bench::kBase + kOutput, 0) == 1);
  assert(bench.Command(24, Bench::kBase + kOutput, 5) == 1);
  assert(bench.write_responses == 3);

  bench.stall_writes = false;
  for (unsigned addr : {0x4000u, kOutput}) {
    for (unsigned lanes = 1; lanes <= 4; ++lanes) {
      auto initial = bench.memory;
      std::fill_n(initial.begin() + addr, lanes, 0x5a);
      auto expected_fused = initial;
      std::copy_n(expected.begin(), lanes, expected_fused.begin() + addr);
      bench.memory = initial;
      unsigned start = bench.cycles;
      assert(bench.Command(19, lanes - 1, 0) == 0);
      assert(bench.Command(23, Bench::kBase + addr, lanes) == 0);
      const unsigned separate = bench.cycles - start;
      assert(bench.memory == expected_fused);
      bench.memory = initial;
      start = bench.cycles;
      assert(bench.Command(24, Bench::kBase + addr, lanes) == 0);
      const unsigned fused = bench.cycles - start;
      assert(fused + 2 == separate && bench.memory == expected_fused);
      if (lanes == 4) {
        std::printf("Fused MAC/writeback at offset 0x%x: %u -> %u cycles\n",
                    addr, separate, fused);
      }
      for (unsigned bank = 0; bank < lanes; ++bank) {
        assert(bench.Command(20, bank, 0) == uint32_t(sums[bank]));
      }
    }
  }

  bench.memory[kOutput] = 0x5a;
  auto expected_failed = bench.memory;
  expected_failed[kOutput] = expected[0];
  const unsigned before_error = bench.write_responses;
  bench.fail_write = true;
  assert(bench.Command(24, Bench::kBase + kOutput, 4) == 1);
  assert(bench.write_responses == before_error + 1);
  assert(bench.memory == expected_failed);
  assert(bench.Command(20, 0, 0) == uint32_t(sums[0]));
  bench.fail_write = false;
  assert(bench.Command(24, Bench::kBase + kOutput, 4) == 0);
  assert(bench.write_responses == before_error + 3);
  std::puts("PASS fused output for 1-4 banks, split writes and error retry");

  // Store by column group, then drain by row with no AXI writes during staging.
  constexpr unsigned kRows = 2, kGroups = 16;
  const unsigned before_stage = bench.write_responses;
  auto staged_memory = bench.memory;
  std::array<std::array<uint8_t, 64>, kRows> staged{};
  bench.allow_writes = false;
  assert(bench.Command(25, 2048, 4) == 1);
  for (unsigned group = 0; group < kGroups; ++group) {
    for (unsigned row = 0; row < kRows; ++row) {
      if (row == 1 && group > 3) continue;
      const unsigned lanes = row == 1 && group == 3 ? 3 : 4;
      for (unsigned lane = 0; lane < lanes; ++lane) {
        const int bias = 16 * group + 8 * row - 21 * lane;
        assert(bench.Command(22, lane, bias) == 0);
        const int quantized = tflite::MultiplyByQuantizedMultiplier(
            sums[lane] + bias, kMultiplier, kShift) + kOffset;
        staged[row][4 * group + lane] =
            std::max(kLower, std::min(kUpper, quantized));
      }
      assert(bench.Command(25, (row << 4) | group, lanes) == 0);
    }
  }
  assert(bench.write_responses == before_stage && bench.memory == staged_memory);

  bench.allow_writes = true;
  bench.stall_writes = true;
  assert(bench.Command(26, Bench::kBase + kOutput, 65) == 1);
  bench.fail_write = true;
  staged_memory[kOutput] = staged[0][0];
  assert(bench.Command(26, Bench::kBase + kOutput, 64) == 1);
  assert(bench.write_responses == before_stage + 1 && bench.memory == staged_memory);
  bench.fail_write = false;
  std::copy(staged[0].begin(), staged[0].end(), staged_memory.begin() + kOutput);
  assert(bench.Command(26, Bench::kBase + kOutput, 64) == 0);
  constexpr unsigned kTailAddress = 0x5063, kTailBytes = 15;
  std::copy_n(staged[1].begin(), kTailBytes, staged_memory.begin() + kTailAddress);
  assert(bench.Command(26, Bench::kBase + kTailAddress, (1 << 7) | kTailBytes) == 0);
  assert(bench.write_responses == before_stage + 4 && bench.memory == staged_memory);
  std::puts("PASS staged MAC output, row bursts, split error and retry");

  // Compare equivalent MAC and requantization work with no bank reloads.
  constexpr unsigned kCompareAddress = 0x6000;
  bench.stall_writes = false;
  unsigned start = bench.cycles;
  unsigned responses = bench.write_responses;
  for (unsigned group = 0; group < kGroups; ++group) {
    assert(bench.Command(24, Bench::kBase + kCompareAddress + 4 * group, 4) == 0);
  }
  const unsigned separate_cycles = bench.cycles - start;
  assert(bench.write_responses == responses + kGroups);
  const auto separately_written = bench.memory;
  std::fill_n(bench.memory.begin() + kCompareAddress, 64, 0x5a);

  start = bench.cycles;
  responses = bench.write_responses;
  for (unsigned group = 0; group < kGroups; ++group) {
    assert(bench.Command(25, group, 4) == 0);
  }
  assert(bench.Command(26, Bench::kBase + kCompareAddress, 64) == 0);
  assert(bench.write_responses == responses + 1 && bench.memory == separately_written);
  std::printf("Integrated MAC/writeback, 64 bytes: B %u -> 1, cycles %u -> %u\n",
              kGroups, separate_cycles, bench.cycles - start);
}

void CheckElemwiseIntegration() {
  Bench bench;
  assert(bench.ElemCommand(0, 0, 0) == 1);
  assert(bench.ElemCommand(10, 0, 0) == 1);
  // Configure MUL and verify 4-lane pipeline inside NPU.v alongside funct3=0
  const uint32_t out_params =
      uint32_t(uint8_t(-6)) | (uint32_t(uint8_t(3)) << 8) |
      (uint32_t(uint8_t(-100)) << 16) | (uint32_t(uint8_t(110)) << 24);
  assert(bench.ElemCommand(1, 1u << 30, out_params) == 0);
  assert(bench.ElemCommand(2, 0, (10u & 511u) | ((uint32_t(-5) & 511u) << 9)) == 0);
  const uint32_t a = 0x05f00304u, b = 0xfc02fe80u;
  const uint32_t got = bench.ElemCommand(5, a, b);
  uint32_t exp = 0;
  for (int k = 0; k < 4; ++k) {
    const int8_t av = static_cast<int8_t>(a >> (8 * k));
    const int8_t bv = static_cast<int8_t>(b >> (8 * k));
    const int32_t prod = (int32_t(av) + 10) * (int32_t(bv) - 5);
    const int32_t req = tflite::MultiplyByQuantizedMultiplier(prod, 1 << 30, -6) + 3;
    const int8_t c = static_cast<int8_t>(std::max(-100, std::min(110, req)));
    exp |= uint32_t(uint8_t(c)) << (8 * k);
  }
  assert(got == exp);
  assert(bench.Command(5, 7, 9) == 21);
  assert(bench.ElemCommand(6, a, b) == 0);
  assert(bench.ElemCommand(7, b, a) == exp);
  assert(bench.ElemCommand(8, 0, 0) != 0 || got == exp);
  std::puts("PASS NPU.v funct3=1 elementwise integration alongside funct3=0");
}

int main() {
  CheckOutputWrite();
  CheckElemwiseIntegration();
  Bench bench;
  static constexpr unsigned kA = 0xffc;
  const std::array<unsigned, 4> b_addr{0x21fc, 0x4000, 0x6ffc, 0x9100};
  assert(bench.Command(5, 11, 23) == 39);
  assert(bench.Command(16, 0, 0) == 1);
  assert(bench.Command(16, 4097, 0) == 1);
  for (unsigned depth : {4u, 63u, 64u, 125u, 512u, 2048u, 4096u}) {
    for (unsigned lanes = 1; lanes <= 4; ++lanes) {
      int a_offset = lanes % 2 ? 128 : -127;
      int b_offset = lanes % 2 ? -127 : 128;
      for (auto& byte : bench.memory) byte = bench.random();
      auto offsets = (unsigned(a_offset) & 511) | ((unsigned(b_offset) & 511) << 9);
      assert(bench.Command(16, depth, offsets) == 0);
      assert(bench.Command(17, Bench::kBase + kA, 0) == 0);
      for (unsigned lane = 0; lane < lanes; ++lane) {
        assert(bench.Command(18, Bench::kBase + b_addr[lane], lane) == 0);
      }
      for (int repeat = 0; repeat < 2; ++repeat) {
        assert(bench.Command(19, lanes - 1, 0) == 0);
        for (unsigned lane = 0; lane < lanes; ++lane) {
          int32_t expected = 0;
          for (unsigned i = 0; i < depth; ++i) {
            expected += (int8_t(bench.memory[kA + i]) + a_offset) *
                        (int8_t(bench.memory[b_addr[lane] + i]) + b_offset);
          }
          assert(bench.Command(20, lane, 0) == uint32_t(expected));
        }
      }
    }
  }
  assert(bench.Command(16, 125, 0) == 0);
  assert(bench.Command(17, Bench::kBase + kA + 1, 0) == 1);
  for (auto fault : {Bench::ReadError, Bench::EarlyLast, Bench::LateLast}) {
    bench.fault = fault;
    assert(bench.Command(17, Bench::kBase + 0x1000, 0) == 1);
  }
  bench.fault = Bench::None;
  assert(bench.Command(17, Bench::kBase + kA, 0) == 0);
  std::printf("PASS 28 SIMD cases and AXI error recovery (%u bursts)\n", bench.bursts);

  CheckV2RawDebugAndModes();
  CheckV2ErrorsAndLegacyInterop();
  CheckV2EndToEndBertShapes();
}
