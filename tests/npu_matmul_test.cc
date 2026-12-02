#include "VNPU.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

class Bench {
 public:
  static constexpr uint32_t kBase = 0x60000000;
  VNPU npu;
  std::vector<uint8_t> memory = std::vector<uint8_t>(65536);
  std::mt19937 random{125};

  Bench() {
    npu.rst_n = 0;
    Tick();
    Tick();
    npu.rst_n = 1;
    Tick();
  }

  uint32_t Command(unsigned op, uint32_t a, uint32_t b) {
    npu.funct3_i = 0;
    npu.funct7_i = op;
    npu.rs1_i = a;
    npu.rs2_i = b;
    npu.NPU_start = 1;
    Tick();
    npu.NPU_start = 0;
    for (int i = 0; i < 20000; ++i) {
      Tick();
      if (npu.NPU_done) return npu.NPU_out;
    }
    assert(false && "command timeout");
    return 0;
  }

  enum Fault { None, ReadError, EarlyLast, LateLast };
  Fault fault = None;
  unsigned bursts = 0;

 private:
  unsigned address = 0, left = 0;

  void Tick() {
    npu.clk = 0;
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
    assert(!npu.M_AXI_AWVALID && !npu.M_AXI_WVALID);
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

int main() {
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
}
