#include "Vnpu_writeback_tile_compare.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {
constexpr uint32_t kBase = 0x60000000;
constexpr uint8_t kSentinel = 0xa5;

struct Bench {
  Vnpu_writeback_tile_compare dut;
  std::array<uint8_t, 8192> memory;
  unsigned cycles = 0;
  unsigned addresses = 0;
  unsigned responses = 0;
  unsigned fail_response = 0;
  unsigned beats = 0;
  unsigned data_at = 0;
  unsigned response_at = 0;
  uint32_t address = 0;

  explicit Bench(bool tiled) {
    memory.fill(kSentinel);
    dut.tiled = tiled;
    dut.rst_n = 0;
    dut.start_valid = 0;
    dut.group_valid = 0;
    Tick();
    dut.rst_n = 1;
    Tick();
    cycles = 0;
  }

  void Tick() {
    assert(cycles < 4096);
    dut.clk = 0;
    dut.M_AXI_AWREADY = !beats && !response_at && cycles % 5 != 4;
    dut.M_AXI_WREADY = beats && cycles >= data_at && cycles % 4 != 3;
    dut.M_AXI_BVALID = response_at && cycles >= response_at;
    dut.M_AXI_BRESP = responses + 1 == fail_response ? 2 : 0;
    dut.eval();

    if (dut.M_AXI_AWVALID && dut.M_AXI_AWREADY) {
      ++addresses;
      address = dut.M_AXI_AWADDR & ~uint32_t{3};
      beats = dut.M_AXI_AWLEN + 1;
      assert(dut.M_AXI_AWSIZE == 2 && dut.M_AXI_AWBURST == 1);
      assert((address & 4095) + beats * 4 <= 4096);
      data_at = cycles + 3;
    }
    if (dut.M_AXI_WVALID && dut.M_AXI_WREADY) {
      assert(beats && bool(dut.M_AXI_WLAST) == (beats == 1));
      for (unsigned lane = 0; lane < 4; ++lane) {
        if (dut.M_AXI_WSTRB & (1u << lane)) {
          const auto offset = address + lane - kBase;
          assert(offset < memory.size());
          memory[offset] = dut.M_AXI_WDATA >> (lane * 8);
        }
      }
      address += 4;
      if (--beats == 0) response_at = cycles + 3;
    }
    if (dut.M_AXI_BVALID && dut.M_AXI_BREADY) {
      ++responses;
      response_at = 0;
    }

    dut.clk = 1;
    dut.eval();
    ++cycles;
  }

  void Start(uint32_t addr, unsigned bytes) {
    while (!dut.start_ready) Tick();
    dut.start_addr = addr;
    dut.start_bytes = bytes;
    dut.start_valid = 1;
    Tick();
    dut.start_valid = 0;
  }

  void Group(uint32_t data, unsigned bytes) {
    while (!dut.group_ready) Tick();
    dut.group_data = data;
    dut.group_bytes = bytes;
    dut.group_valid = 1;
    Tick();
    dut.group_valid = 0;
  }

  void Complete(bool error = false) {
    while (!dut.done) Tick();
    assert(bool(dut.error) == error);
  }

  static uint8_t Value(unsigned index) { return 9 + 37 * index; }

  void Groups(unsigned bytes, unsigned group_limit) {
    for (unsigned i = 0; i < bytes;) {
      const unsigned count = std::min(group_limit, bytes - i);
      uint32_t data = 0;
      for (unsigned lane = 0; lane < count; ++lane)
        data |= uint32_t{Value(i + lane)} << (8 * lane);
      Group(data, count);
      i += count;
    }
  }

  void CheckMemory(unsigned offset, unsigned size) const {
    for (unsigned i = 0; i < memory.size(); ++i) {
      const auto expected = i >= offset && i - offset < size
                                ? Value(i - offset)
                                : kSentinel;
      assert(memory[i] == expected);
    }
  }
};

void Compare(unsigned offset, unsigned size, unsigned direct_bursts,
             unsigned tile_bursts) {
  Bench direct(false);
  Bench tile(true);
  for (unsigned i = 0; i < size; i += 4) {
    const unsigned count = std::min(4u, size - i);
    direct.Start(kBase + offset + i, count);
    for (unsigned j = 0; j < count; ++j)
      direct.Group(Bench::Value(i + j), 1);
    direct.Complete();
  }
  tile.Start(kBase + offset, size);
  tile.Groups(size, 4);
  tile.Complete();
  direct.CheckMemory(offset, size);
  tile.CheckMemory(offset, size);
  assert(direct.addresses == direct_bursts && direct.responses == direct_bursts);
  assert(tile.addresses == tile_bursts && tile.responses == tile_bursts);
  std::printf("offset 0x%x, %u bytes: AW/B %u/%u -> %u/%u, cycles %u -> %u\n",
              offset, size, direct.addresses, direct.responses,
              tile.addresses, tile.responses, direct.cycles, tile.cycles);
}

void CheckBankBoundaries() {
  constexpr std::array<unsigned, 8> kGroups = {1, 4, 2, 4, 3, 4, 4, 1};
  for (unsigned size = 1; size <= 64; ++size) {
    Bench tile(true);
    const unsigned offset = 256 + size % 4;
    tile.Start(kBase + offset, size);
    unsigned group = 0;
    for (unsigned i = 0; i < size;) {
      const unsigned count = std::min(kGroups[group % kGroups.size()], size - i);
      uint32_t data = 0;
      for (unsigned lane = 0; lane < count; ++lane)
        data |= uint32_t{Bench::Value(i + lane)} << (8 * lane);
      tile.Group(data, count);
      i += count;
      ++group;
    }
    tile.Complete();
    tile.CheckMemory(offset, size);
  }
}

void CheckErrorsAndRetry() {
  Bench tile(true);
  tile.Start(kBase, 0);
  tile.Complete(true);
  tile.Start(kBase, 65);
  tile.Complete(true);
  tile.Start(0xffffffff, 2);
  tile.Complete(true);
  tile.Start(kBase, 5);
  tile.Group(0, 3);
  tile.Group(0, 3);
  tile.Complete(true);
  tile.Start(kBase, 4);
  tile.Group(0, 0);
  tile.Complete(true);
  assert(tile.addresses == 0 && tile.responses == 0);
  tile.CheckMemory(0, 0);

  constexpr unsigned kOffset = 4093;
  tile.fail_response = 1;
  tile.Start(kBase + kOffset, 64);
  tile.Groups(64, 3);
  tile.Complete(true);
  assert(tile.addresses == 1 && tile.responses == 1);
  tile.CheckMemory(kOffset, 3);

  tile.fail_response = 0;
  tile.Start(kBase + kOffset, 64);
  tile.Groups(64, 3);
  tile.Complete();
  assert(tile.addresses == 3 && tile.responses == 3);
  tile.CheckMemory(kOffset, 64);
}
}  // namespace

int main() {
  Compare(0x100, 64, 16, 1);
  Compare(0xffd, 64, 17, 2);
  Compare(0x123, 13, 4, 1);
  CheckBankBoundaries();
  CheckErrorsAndRetry();
  std::puts("Writeback tile checks passed");
}
