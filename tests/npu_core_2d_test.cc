#include "Vnpu_core_2d.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

class Core2dBench {
 public:
  static constexpr uint32_t kMemBase = 0x60000000u;
  static constexpr size_t kMemSize = 4u * 1024u * 1024u;  // 4 MiB

  Vnpu_core_2d dut;
  std::vector<uint8_t> memory = std::vector<uint8_t>(kMemSize, 0);
  std::mt19937 rng{20261204};

  // Captured INT32 outputs from mock postprocess+writeback sink
  std::vector<int32_t> captured_acc;
  std::vector<int32_t> captured_bias;
  std::vector<uint32_t> captured_written_count;
  uint32_t c_base_addr = 0;
  uint32_t c_stride = 0;
  uint32_t c_rows = 0;
  uint32_t c_cols = 0;
  bool backpressure_heavy = true;

  Core2dBench() {
    dut.rst_n = 0;
    dut.start = 0;
    dut.mode = 0;
    dut.cfg_M = 0;
    dut.cfg_N = 0;
    dut.cfg_K = 0;
    dut.cfg_has_bias = 0;
    dut.cfg_wb_en = 0;
    dut.cfg_reuse_a = 0;
    dut.cfg_k_accum_init = 1;
    dut.cfg_k_accum_last = 1;
    dut.cfg_a_off = 0;
    dut.cfg_b_off = 0;
    dut.cfg_addr_A = 0;
    dut.cfg_addr_B = 0;
    dut.cfg_addr_C = 0;
    dut.cfg_addr_bias = 0;
    dut.cfg_stride_A = 0;
    dut.cfg_stride_C = 0;
    dut.dbg_rd_en = 0;
    dut.dbg_rd_row = 0;
    dut.dbg_rd_col = 0;
    dut.post_in_ready = 0;
    dut.wb_start_ready = 0;
    dut.wb_done = 0;
    dut.wb_error = 0;
    dut.M_AXI_ARREADY = 0;
    dut.M_AXI_RID = 0;
    dut.M_AXI_RDATA = 0;
    dut.M_AXI_RRESP = 0;
    dut.M_AXI_RLAST = 0;
    dut.M_AXI_RVALID = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  void SetupCapturedMatrix(uint32_t base_addr, uint32_t rows, uint32_t cols,
                           uint32_t stride) {
    c_base_addr = base_addr;
    c_rows = rows;
    c_cols = cols;
    c_stride = stride ? stride : cols;
    captured_acc.assign(size_t(rows) * cols, 0);
    captured_bias.assign(size_t(rows) * cols, 0);
    captured_written_count.assign(size_t(rows) * cols, 0);
  }

  bool RunGemm(uint8_t mode_val) {
    dut.mode = mode_val;
    dut.start = 1;
    Tick();
    dut.start = 0;
    for (int cyc = 0; cyc < 5000000; ++cyc) {
      Tick();
      if (dut.done) {
        return dut.error == 0;
      }
    }
    assert(false && "npu_core_2d timeout");
    return false;
  }

  int32_t DebugReadC(uint8_t row, uint8_t col) {
    dut.dbg_rd_row = row;
    dut.dbg_rd_col = col;
    dut.dbg_rd_en = 1;
    Tick();
    dut.dbg_rd_en = 0;
    return static_cast<int32_t>(dut.dbg_rd_data);
  }

 private:
  // AXI Read slave state
  uint32_t ar_addr = 0;
  uint32_t ar_left = 0;

  // Mock M3 writeback sink state
  enum WbSinkState { WB_IDLE, WB_STREAM, WB_RESP_DELAY };
  WbSinkState wb_sink_state = WB_IDLE;
  uint32_t wb_row_addr = 0;
  uint32_t wb_row_bytes = 0;
  uint32_t wb_recv = 0;
  int wb_delay = 0;
  int stall_burst = 0;

  void Tick() {
    dut.clk = 0;

    // Mock AXI Read Slave signals
    dut.M_AXI_ARREADY = (ar_left == 0) && (rng() % 4 != 0);
    if (ar_left > 0 && !dut.M_AXI_RVALID) {
      if (rng() % 5 != 0) {
        dut.M_AXI_RVALID = 1;
        dut.M_AXI_RRESP = 0;
        dut.M_AXI_RID = 0;
        dut.M_AXI_RLAST = (ar_left == 1) ? 1 : 0;
        uint32_t word = 0;
        const uint32_t off = ar_addr - kMemBase;
        for (int b = 0; b < 4; ++b) {
          word |= uint32_t(memory.at(off + b)) << (8 * b);
        }
        dut.M_AXI_RDATA = word;
      }
    }

    // Mock M3 postprocess/writeback sink with heavy backpressure
    dut.wb_done = 0;
    dut.wb_error = 0;
    dut.wb_start_ready = (wb_sink_state == WB_IDLE) && (rng() % 3 != 0);
    if (wb_sink_state == WB_STREAM && wb_recv < wb_row_bytes) {
      if (stall_burst > 0) {
        dut.post_in_ready = 0;
        --stall_burst;
      } else if (backpressure_heavy && (rng() % 3 == 0)) {
        dut.post_in_ready = 0;
        stall_burst = 1 + int(rng() % 5);
      } else {
        dut.post_in_ready = 1;
      }
    } else {
      dut.post_in_ready = 0;
    }

    if (wb_sink_state == WB_RESP_DELAY) {
      if (wb_delay <= 1) {
        dut.wb_done = 1;
        wb_sink_state = WB_IDLE;
      } else {
        --wb_delay;
      }
    }

    dut.eval();

    // Sample outputs before rising edge
    const bool ar_hs = dut.M_AXI_ARVALID && dut.M_AXI_ARREADY;
    const bool r_hs = dut.M_AXI_RVALID && dut.M_AXI_RREADY;
    const bool r_last = dut.M_AXI_RLAST;
    const uint32_t next_araddr = dut.M_AXI_ARADDR;
    const uint32_t next_arlen = dut.M_AXI_ARLEN + 1u;

    const bool wb_start_hs = dut.wb_start_valid && dut.wb_start_ready;
    if (wb_start_hs) {
      assert(dut.post_rst_n == 0 && "post_rst_n must be low during WB_ROW_START");
    }
    const bool post_hs = dut.post_in_valid && dut.post_in_ready;
    if (post_hs) {
      assert(wb_sink_state == WB_STREAM);
      assert(dut.post_rst_n == 1);
      assert(wb_recv < wb_row_bytes);
      const uint32_t abs_addr = wb_row_addr + wb_recv;
      assert(abs_addr >= c_base_addr);
      const uint32_t rel = abs_addr - c_base_addr;
      const uint32_t row = rel / c_stride;
      const uint32_t col = rel % c_stride;
      assert(row < c_rows && col < c_cols);
      const size_t idx = size_t(row) * c_cols + col;
      captured_acc[idx] = static_cast<int32_t>(dut.post_in_acc);
      captured_bias[idx] = static_cast<int32_t>(dut.post_in_bias);
      ++captured_written_count[idx];
    }

    dut.clk = 1;
    dut.eval();

    if (r_hs) {
      ar_addr += 4;
      ar_left = r_last ? 0 : (ar_left - 1);
      dut.M_AXI_RVALID = 0;
    }
    if (ar_hs) {
      assert((next_araddr & 3u) == 0);
      assert(((next_araddr - kMemBase) & 4095u) + next_arlen * 4 <= 4096u);
      ar_addr = next_araddr;
      ar_left = next_arlen;
    }

    if (wb_start_hs) {
      wb_row_addr = dut.wb_start_addr;
      wb_row_bytes = dut.wb_start_bytes;
      assert(wb_row_bytes >= 1 && wb_row_bytes <= 16);
      wb_recv = 0;
      stall_burst = 1;  // Force immediate stall on beat 0 to test edge case
      wb_sink_state = WB_STREAM;
    } else if (post_hs) {
      ++wb_recv;
      if (wb_recv == wb_row_bytes) {
        wb_sink_state = WB_RESP_DELAY;
        wb_delay = 2 + int(rng() % 4);
      }
    }
  }
};

struct ShapeCase {
  const char* name;
  uint32_t M, N, K;
  uint32_t a_off_addr, b_off_addr, c_off_addr, bias_off_addr;
  uint32_t stride_A, stride_C;
  int a_offset, b_offset;
  bool has_bias;
  bool check_overlap;
};

void RunShapeTest(Core2dBench& bench, const ShapeCase& sc) {
  std::vector<int8_t> a_host(size_t(sc.M) * sc.K);
  std::vector<int8_t> b_host(size_t(sc.N) * sc.K);
  std::vector<int32_t> bias_host(sc.N, 0);

  for (size_t i = 0; i < a_host.size(); ++i) {
    a_host[i] = static_cast<int8_t>(int(bench.rng() % 256) - 128);
  }
  for (size_t i = 0; i < b_host.size(); ++i) {
    b_host[i] = static_cast<int8_t>(int(bench.rng() % 256) - 128);
  }
  for (uint32_t n = 0; n < sc.N; ++n) {
    bias_host[n] = sc.has_bias ? static_cast<int32_t>(int(bench.rng() % 20001) - 10000) : 0;
  }

  const uint32_t eff_stride_A = sc.stride_A ? sc.stride_A : sc.K;
  const uint32_t eff_stride_C = sc.stride_C ? sc.stride_C : sc.N;

  // Populate A with stride_A
  for (uint32_t m = 0; m < sc.M; ++m) {
    for (uint32_t k = 0; k < sc.K; ++k) {
      bench.memory.at(sc.a_off_addr + m * eff_stride_A + k) =
          static_cast<uint8_t>(a_host[size_t(m) * sc.K + k]);
    }
  }
  // Populate B (row-major [N][K])
  for (uint32_t n = 0; n < sc.N; ++n) {
    for (uint32_t k = 0; k < sc.K; ++k) {
      bench.memory.at(sc.b_off_addr + n * sc.K + k) =
          static_cast<uint8_t>(b_host[size_t(n) * sc.K + k]);
    }
  }
  // Populate Bias
  if (sc.has_bias) {
    for (uint32_t n = 0; n < sc.N; ++n) {
      uint32_t v = static_cast<uint32_t>(bias_host[n]);
      for (int b = 0; b < 4; ++b) {
        bench.memory.at(sc.bias_off_addr + n * 4 + b) = (v >> (8 * b)) & 0xFFu;
      }
    }
  }

  bench.dut.cfg_M = sc.M;
  bench.dut.cfg_N = sc.N;
  bench.dut.cfg_K = sc.K;
  bench.dut.cfg_has_bias = sc.has_bias ? 1 : 0;
  bench.dut.cfg_wb_en = 1;
  bench.dut.cfg_reuse_a = 0;
  bench.dut.cfg_k_accum_init = 1;
  bench.dut.cfg_k_accum_last = 1;
  bench.dut.cfg_a_off = sc.a_offset & 0x1FF;
  bench.dut.cfg_b_off = sc.b_offset & 0x1FF;
  bench.dut.cfg_addr_A = Core2dBench::kMemBase + sc.a_off_addr;
  bench.dut.cfg_addr_B = Core2dBench::kMemBase + sc.b_off_addr;
  bench.dut.cfg_addr_C = Core2dBench::kMemBase + sc.c_off_addr;
  bench.dut.cfg_addr_bias = sc.has_bias ? (Core2dBench::kMemBase + sc.bias_off_addr) : 0;
  bench.dut.cfg_stride_A = sc.stride_A;
  bench.dut.cfg_stride_C = sc.stride_C;

  bench.SetupCapturedMatrix(Core2dBench::kMemBase + sc.c_off_addr,
                            sc.M, sc.N, sc.stride_C);

  const bool ok = bench.RunGemm(0);
  assert(ok && "RunGemm failed");

  if (sc.check_overlap) {
    assert(bench.dut.stat_overlap_cycles > 0 &&
           "Expected B-DMA prefetch to overlap with MAC compute");
  }

  for (uint32_t m = 0; m < sc.M; ++m) {
    for (uint32_t n = 0; n < sc.N; ++n) {
      int32_t ref = 0;
      for (uint32_t k = 0; k < sc.K; ++k) {
        ref += (int32_t(a_host[size_t(m) * sc.K + k]) + sc.a_offset) *
               (int32_t(b_host[size_t(n) * sc.K + k]) + sc.b_offset);
      }
      const size_t idx = size_t(m) * sc.N + n;
      assert(bench.captured_written_count[idx] == 1 && "Each output must be streamed once");
      if (bench.captured_acc[idx] != ref) {
        std::printf("MISMATCH %s at (m=%u, n=%u): got=%d expected=%d count=%u\n",
                    sc.name, m, n, bench.captured_acc[idx], ref,
                    bench.captured_written_count[idx]);
      }
      assert(bench.captured_acc[idx] == ref && "INT32 accumulator mismatch");
      assert(bench.captured_bias[idx] == bias_host[n] && "Bias mismatch");
    }
  }

  std::printf("PASS core_2d %-16s (%ux%ux%u): total=%u, dma=%u, mac=%u, wb=%u, overlap=%u\n",
              sc.name, sc.M, sc.N, sc.K,
              bench.dut.stat_total_cycles, bench.dut.stat_dma_cycles,
              bench.dut.stat_mac_cycles, bench.dut.stat_wb_cycles,
              bench.dut.stat_overlap_cycles);
}

void RunExtremePeRangeTest(Core2dBench& bench) {
  // Explicitly test (-128 + -128) * (-128 + -128) = +65536 (overflows 17-bit signed!)
  constexpr uint32_t M = 4, N = 4, K = 17;
  constexpr uint32_t kA = 0x1003, kB = 0x2001, kC = 0x3007;
  for (uint32_t i = 0; i < M * K; ++i) {
    bench.memory[kA + i] = static_cast<uint8_t>(int8_t(i % 2 ? -128 : 127));
  }
  for (uint32_t i = 0; i < N * K; ++i) {
    bench.memory[kB + i] = static_cast<uint8_t>(int8_t(i % 2 ? -128 : 127));
  }

  bench.dut.cfg_M = M;
  bench.dut.cfg_N = N;
  bench.dut.cfg_K = K;
  bench.dut.cfg_has_bias = 0;
  bench.dut.cfg_wb_en = 0;
  bench.dut.cfg_reuse_a = 0;
  bench.dut.cfg_k_accum_init = 1;
  bench.dut.cfg_k_accum_last = 0;
  bench.dut.cfg_a_off = (-128) & 0x1FF;
  bench.dut.cfg_b_off = (-128) & 0x1FF;
  bench.dut.cfg_addr_A = Core2dBench::kMemBase + kA;
  bench.dut.cfg_addr_B = Core2dBench::kMemBase + kB;
  bench.dut.cfg_addr_C = Core2dBench::kMemBase + kC;
  bench.dut.cfg_addr_bias = 0;
  bench.dut.cfg_stride_A = 0;
  bench.dut.cfg_stride_C = 0;
  assert(bench.RunGemm(0));

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      int32_t ref = 0;
      for (uint32_t k = 0; k < K; ++k) {
        int8_t av = static_cast<int8_t>(bench.memory[kA + m * K + k]);
        int8_t bv = static_cast<int8_t>(bench.memory[kB + n * K + k]);
        ref += (int32_t(av) - 128) * (int32_t(bv) - 128);
      }
      assert(bench.DebugReadC(m, n) == ref);
    }
  }
  std::puts("PASS core_2d 18-bit PE extreme range (-256 * -256 = +65536) via cmd20 debug read");
}

int main() {
  Core2dBench bench;
  RunExtremePeRangeTest(bench);

  const ShapeCase cases[] = {
      {"CLS_M1_N2",     1,   2,   512,  0x04001, 0x010003, 0x200000, 0x00101, 0,   0,  128, -127, true,  false},
      {"M1_K125",       1, 125,    64,  0x04002, 0x010001, 0x200000, 0x00202, 0, 128,  -17,   42, true,  true},
      {"BMM_QK",      125, 125,    64,  0x04003, 0x010002, 0x200000, 0x00303, 0, 128, -128,  128, false, true},
      {"BMM_AV_K125", 125,  64,   125,  0x04001, 0x010001, 0x200000, 0x00400, 128, 0,  128, -128, false, true},
      {"BERT_512",    125, 512,   512,  0x04001, 0x050003, 0x200000, 0x00501, 0,   0,  -45,   77, true,  true},
      {"BERT_FFN_IN",    125, 2048,  512,  0x04002, 0x050001, 0x200000, 0x00602, 0,   0,   12,  -33, true,  true},
      {"BERT_FFN_OUT",   125, 512,  2048,  0x04003, 0x080003, 0x200000, 0x00703, 0,   0,  -99,  105, true,  true},
      {"SKIP_M1_FFN_IN",   1, 2048,  512,  0x04001, 0x050002, 0x200001, 0x00800, 0,   0,  -21,   47, true,  true},
      {"SKIP_M1_FFN_OUT",  1,  512, 2048,  0x04002, 0x080001, 0x200003, 0x00900, 0,   0,   63,  -88, true,  true},
      {"SKIP_M1_BMM_AV",   1,   64,  125,  0x04003, 0x010002, 0x200002, 0x00000, 128, 0,  111,  -64, false, true},
  };

  for (const auto& sc : cases) {
    RunShapeTest(bench, sc);
  }
  std::puts("PASS all npu_core_2d BERT shapes with aggressive post_in_ready=0 backpressure");
  return 0;
}
