#include "Vnpu_axi_writeback.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

struct Beat {
  uint32_t data;
  unsigned strb;
  bool last;
};

void Tick(Vnpu_axi_writeback& dut) {
  dut.eval();
  dut.clk = 1;
  dut.eval();
  dut.clk = 0;
  dut.eval();
}

enum Order { kRandom, kDataFirst, kAddressFirst, kDelayedData };

unsigned Check(Vnpu_axi_writeback& dut, std::mt19937& rng, uint32_t addr,
           uint32_t size, Order order, bool fail_first_burst = false) {
  constexpr uint32_t kBase = 0x60000000;
  std::vector<uint8_t> memory(8192, 0x5a), expected = memory;
  const bool invalid = uint64_t{addr} + size > (uint64_t{1} << 32);
  unsigned sent = 0, written = 0, responses = 0, cycle = 0;
  unsigned response_delay = 0, beat_count = 0;
  unsigned address_cycle = 0;
  uint32_t burst_addr = 0, next_awaddr = addr & ~3u;
  bool got_addr = false, got_data = false, responding = false;
  bool aw_stalled = false, w_stalled = false;
  uint32_t stalled_addr = 0;
  unsigned stalled_len = 0;
  Beat stalled_beat{};
  std::vector<Beat> beats;

  assert(dut.start_ready);
  dut.start_addr = addr;
  dut.start_bytes = size;
  dut.start_valid = 1;
  Tick(dut);
  dut.start_valid = 0;

  bool source_stalled = false;
  while (!dut.done) {
    assert(++cycle < 20000);
    dut.in_valid = source_stalled ||
                   (sent < size && (order == kDelayedData || rng() % 4 != 0));
    dut.in_data = (sent * 37 + 23) & 255;
    dut.M_AXI_AWREADY = order == kDataFirst ? got_data : rng() % 3 != 0;
    dut.M_AXI_WREADY = order == kAddressFirst ? got_addr : rng() % 3 != 0;
    if (order == kDelayedData) {
      dut.M_AXI_AWREADY = 1;
      dut.M_AXI_WREADY = got_addr && cycle - address_cycle >= 3;
    }
    if (responding && response_delay != 0) --response_delay;
    dut.M_AXI_BVALID = responding && response_delay == 0;
    dut.M_AXI_BRESP = fail_first_burst ? 2 : 0;
    dut.eval();

    const Beat beat{dut.M_AXI_WDATA, dut.M_AXI_WSTRB, bool(dut.M_AXI_WLAST)};
    if (aw_stalled) {
      assert(dut.M_AXI_AWVALID && dut.M_AXI_AWADDR == stalled_addr &&
             dut.M_AXI_AWLEN == stalled_len);
    }
    if (w_stalled) {
      assert(dut.M_AXI_WVALID && beat.data == stalled_beat.data &&
             beat.strb == stalled_beat.strb && beat.last == stalled_beat.last);
    }
    aw_stalled = dut.M_AXI_AWVALID && !dut.M_AXI_AWREADY;
    w_stalled = dut.M_AXI_WVALID && !dut.M_AXI_WREADY;
    stalled_addr = dut.M_AXI_AWADDR;
    stalled_len = dut.M_AXI_AWLEN;
    stalled_beat = beat;

    source_stalled = dut.in_valid && !dut.in_ready;
    if (dut.in_valid && dut.in_ready) ++sent;
    if (dut.M_AXI_AWVALID && dut.M_AXI_AWREADY) {
      assert(!got_addr && !responding);
      burst_addr = dut.M_AXI_AWADDR;
      address_cycle = cycle;
      beat_count = dut.M_AXI_AWLEN + 1u;
      assert(burst_addr == next_awaddr && beat_count <= 16);
      assert((burst_addr & 4095u) + beat_count * 4 <= 4096);
      assert(dut.M_AXI_AWSIZE == 2 && dut.M_AXI_AWBURST == 1);
      next_awaddr += beat_count * 4;
      got_addr = true;
    }
    if (dut.M_AXI_WVALID && dut.M_AXI_WREADY) {
      assert(!got_data && !responding);
      beats.push_back(beat);
      got_data = beat.last;
    }

    const bool response_accepted = dut.M_AXI_BVALID && dut.M_AXI_BREADY;
    if (response_accepted) {
      assert(responding);
      responding = false;
      ++responses;
    }
    if (got_addr && got_data) {
      assert(beats.size() == beat_count && !responding);
      for (unsigned word = 0; word < beat_count; ++word) {
        assert(beats[word].last == (word + 1 == beat_count));
        for (unsigned lane = 0; lane < 4; ++lane) {
          const uint32_t address = burst_addr + word * 4 + lane;
          const bool selected = address >= addr && address - addr < size;
          assert(bool(beats[word].strb & (1u << lane)) == selected);
          if (selected) {
            assert(address == addr + written);
            memory.at(address - kBase) = beats[word].data >> (lane * 8);
            ++written;
          }
        }
      }
      got_addr = got_data = false;
      responding = true;
      response_delay = order == kDelayedData ? 1 : 1 + rng() % 8;
      beats.clear();
    }
    Tick(dut);
    if (dut.done) assert(response_accepted);
  }
  assert(dut.error == (invalid || fail_first_burst));
  unsigned expected_bytes = invalid ? 0 : size;
  if (fail_first_burst) {
    const unsigned capacity = std::min(64u - (addr & 3u), 4096u - (addr & 4095u));
    expected_bytes = std::min(size, capacity);
    assert(responses == 1);
  }
  assert(sent == expected_bytes && written == expected_bytes);
  if (expected_bytes == 0) assert(responses == 0 && cycle == 0);
  for (unsigned i = 0; i < expected_bytes; ++i) {
    expected.at(addr - kBase + i) = (i * 37 + 23) & 255;
  }
  assert(memory == expected);
  dut.in_valid = 0;
  dut.M_AXI_BVALID = 0;
  Tick(dut);
  assert(!dut.done && dut.start_ready);
  return cycle;
}

int main() {
  std::mt19937 rng(125);
  Vnpu_axi_writeback dut;
  dut.clk = 0;
  dut.rst_n = 0;
  dut.start_valid = 0;
  dut.in_valid = 0;
  dut.M_AXI_AWREADY = 0;
  dut.M_AXI_WREADY = 0;
  dut.M_AXI_BVALID = 0;
  Tick(dut);
  dut.rst_n = 1;
  dut.eval();

  unsigned cases = 0;
  for (Order order : {kRandom, kDataFirst, kAddressFirst}) {
    for (uint32_t offset : {0u, 1u, 2u, 3u, 0xffdu, 0xffeu, 0xfffu}) {
      for (uint32_t size : {0u, 1u, 2u, 3u, 4u, 63u, 64u, 65u, 257u, 4097u}) {
        Check(dut, rng, 0x60000000 + offset, size, order);
        ++cases;
      }
    }
    Check(dut, rng, 0x60000fff, 65, order, true);
    Check(dut, rng, 0x60001000, 65, order);
    cases += 2;
  }
  Check(dut, rng, 0xfffffffe, 3, kRandom);
  const unsigned aligned_cycles =
      Check(dut, rng, 0x60000000, 4, kDelayedData);
  const unsigned split_cycles =
      Check(dut, rng, 0x60000fff, 4, kDelayedData);
  assert(aligned_cycles <= 7 && split_cycles <= 12);
  std::printf("AXI writeback scheduling: aligned %u cycles, split %u cycles\n",
              aligned_cycles, split_cycles);
  std::printf("PASS %u AXI writeback cases with byte, burst and response checks\n",
              cases + 3);
}
