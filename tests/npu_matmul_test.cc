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
  bool stall_axi = true;
  unsigned cycle = 0;
  std::vector<unsigned> request_cycles, last_cycles;
  std::vector<unsigned> request_addresses, request_lengths;

 private:
  unsigned address = 0, left = 0;
  bool ar_stalled = false;
  unsigned stalled_address = 0, stalled_length = 0;

  void Tick() {
    ++cycle;
    npu.clk = 0;
    npu.M_AXI_ARREADY = !left && (!stall_axi || random() % 3 != 0);
    if (left && !npu.M_AXI_RVALID) {
      npu.M_AXI_RVALID = !stall_axi || random() % 3 != 0;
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
    if (ar_stalled) {
      assert(npu.M_AXI_ARVALID);
      assert(next_address == stalled_address && next_length == stalled_length);
    }
    ar_stalled = npu.M_AXI_ARVALID && !npu.M_AXI_ARREADY;
    stalled_address = next_address;
    stalled_length = next_length;
    assert(!npu.M_AXI_AWVALID && !npu.M_AXI_WVALID);
    npu.clk = 1;
    npu.eval();
    if (read) {
      if (last) last_cycles.push_back(cycle);
      address += 4;
      left = last ? 0 : left - 1;
      npu.M_AXI_RVALID = 0;
    }
    if (request) {
      assert((next_address & 4095u) + next_length * 4 <= 4096);
      assert(npu.M_AXI_ARSIZE == 2 && npu.M_AXI_ARBURST == 1);
      ++bursts;
      request_cycles.push_back(cycle);
      request_addresses.push_back(next_address);
      request_lengths.push_back(next_length);
      address = next_address;
      left = next_length + (fault == LateLast ? 1 : 0);
    }
  }
};

void CheckBurstScheduling() {
  Bench bench;
  bench.stall_axi = false;
  assert(bench.Command(16, 4096, 0) == 0);
  const unsigned start = bench.cycle;
  assert(bench.Command(17, Bench::kBase + 0xffc, 0) == 0);
  assert((bench.request_addresses ==
          std::vector<unsigned>{0xffc, 0x1000, 0x1400, 0x1800, 0x1c00}));
  assert((bench.request_lengths ==
          std::vector<unsigned>{1, 256, 256, 256, 255}));
  assert(bench.last_cycles.size() == bench.request_cycles.size());
  const unsigned first_gap = bench.request_cycles.front() - start - 1;
  assert(first_gap == 1);
  for (size_t i = 1; i < bench.request_cycles.size(); ++i) {
    assert(bench.request_cycles[i] - bench.last_cycles[i - 1] == 1);
  }
  assert(bench.cycle - start == 1031);
  std::printf("DMA: %u load cycles, first AR after %u cycle(s), "
              "one cycle from each RLAST to the next AR\n",
              bench.cycle - start, first_gap);
}

int main() {
  CheckBurstScheduling();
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
  bench.fault = Bench::ReadError;
  const unsigned before_error = bench.bursts;
  assert(bench.Command(17, Bench::kBase + kA, 0) == 1);
  assert(bench.bursts == before_error + 1);
  bench.fault = Bench::None;
  assert(bench.Command(17, Bench::kBase + kA, 0) == 0);
  std::printf("PASS 28 SIMD cases and AXI error recovery (%u bursts)\n", bench.bursts);
}
