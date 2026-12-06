#include "VNPU.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/common.h"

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
  const unsigned flush_start = bench.cycles;
  assert(bench.Command(26, Bench::kBase + kCompareAddress, 64) == 0);
  assert(bench.write_responses == responses + 1 && bench.memory == separately_written);
  std::printf("Integrated MAC/writeback, 64 bytes: B %u -> 1, cycles %u -> %u\n",
              kGroups, separate_cycles, bench.cycles - start);
  std::printf("Aligned 64-byte row flush: %u cycles\n", bench.cycles - flush_start);

  // Sweep all lengths, including partial final words and splits at 4 KiB.
  // Leave the payload distinct across groups so a stale BRAM read is visible.
  bench.stall_writes = true;
  // The comparison above reused row 0. Restore the distinct test row.
  for (unsigned group = 0; group < kGroups; ++group) {
    for (unsigned lane = 0; lane < 4; ++lane) {
      const int bias = 16 * int(group) - 21 * int(lane);
      assert(bench.Command(22, lane, bias) == 0);
    }
    assert(bench.Command(25, group, 4) == 0);
  }
  for (unsigned bytes = 1; bytes <= 64; ++bytes) {
    const unsigned addr = bytes % 2 ? 0x6fff : 0x7100;
    auto expected_flush = bench.memory;
    std::fill_n(bench.memory.begin() + addr, bytes, 0x5a);
    std::copy_n(staged[0].begin(), bytes, expected_flush.begin() + addr);
    assert(bench.Command(26, Bench::kBase + addr, bytes) == 0);
    assert(bench.memory == expected_flush);
  }
  std::puts("PASS all staged row lengths (1-64 bytes) with AXI stalls");
}

int main() {
  CheckOutputWrite();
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
