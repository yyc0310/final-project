#include "Vdcache_pro.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

class DcacheBench {
 public:
  Vdcache_pro dut;
  std::unordered_map<uint32_t, uint32_t> ddr; // word-addressed 0x6000_0000+
  uint64_t cycles = 0;
  uint64_t rm_count = 0;
  uint64_t wm_count = 0;

  DcacheBench() {
    dut.clk = 0;
    dut.rst_n = 0;
    dut.cpu_daddr_i = 0x60000000u;
    dut.cpu_data_i = 0;
    dut.mask_i = 0;
    dut.cpu_req_wr = 0;
    dut.cpu_req_rd = 0;
    dut.invalidate_i = 0;
    dut.flush_i = 0;
    dut.writeback_i = 0;
    dut.clean_all_i = 0;
    dut.rm_rdy = 1;
    dut.rm_success = 0;
    dut.rm_complete = 0;
    dut.wm_rdy = 1;
    dut.wm_success = 0;
    dut.wm_complete = 0;
    for (int i = 0; i < 8; ++i) dut.rm_data[i] = 0;
    Tick();
    Tick();
    dut.rst_n = 1;
    Tick();
  }

  uint32_t ReadDdrWord(uint32_t addr) const {
    auto it = ddr.find(addr & ~3u);
    return it == ddr.end() ? 0u : it->second;
  }

  void WriteDdrWord(uint32_t addr, uint32_t val) {
    ddr[addr & ~3u] = val;
  }

  // Advance one full clock cycle (falling -> rising -> eval).
  // Models 1-cycle memory read/write response latency after rm_vld/wm_vld.
  void Tick() {
    dut.clk = 0;
    dut.eval();

    // Sample memory requests before rising edge
    const bool start_rm = dut.rm_vld && dut.rm_rdy && rm_delay_ == 0;
    const uint32_t rm_addr_snap = dut.mem_addr & ~31u;
    const bool start_wm = dut.wm_vld && dut.wm_rdy && wm_delay_ == 0;
    const uint32_t wm_addr_snap = dut.mem_addr & ~31u;
    uint32_t wm_words[8];
    for (int i = 0; i < 8; ++i) wm_words[i] = dut.wm_data[i];

    dut.clk = 1;
    dut.eval();
    ++cycles;

    // Update memory slave state after rising edge
    dut.rm_complete = 0;
    dut.rm_success = 0;
    dut.wm_complete = 0;
    dut.wm_success = 0;

    if (rm_delay_ > 0) {
      if (--rm_delay_ == 0) {
        for (int i = 0; i < 8; ++i) {
          dut.rm_data[i] = ReadDdrWord(rm_pending_addr_ + i * 4u);
        }
        dut.rm_complete = 1;
        dut.rm_success = 1;
        dut.rm_rdy = 1;
      }
    } else if (start_rm) {
      ++rm_count;
      rm_pending_addr_ = rm_addr_snap;
      rm_delay_ = 2;
      dut.rm_rdy = 0;
    } else {
      dut.rm_rdy = 1;
    }

    if (wm_delay_ > 0) {
      if (--wm_delay_ == 0) {
        for (int i = 0; i < 8; ++i) {
          WriteDdrWord(wm_pending_addr_ + i * 4u, wm_pending_data_[i]);
        }
        dut.wm_complete = 1;
        dut.wm_success = 1;
        dut.wm_rdy = 1;
      }
    } else if (start_wm) {
      ++wm_count;
      wm_pending_addr_ = wm_addr_snap;
      for (int i = 0; i < 8; ++i) wm_pending_data_[i] = wm_words[i];
      wm_delay_ = 2;
      dut.wm_rdy = 0;
    } else {
      dut.wm_rdy = 1;
    }

    dut.eval();
  }

  uint32_t CpuRead(uint32_t addr, bool* out_hit = nullptr) {
    while (!dut.dcache_rdy_o) Tick();
    dut.cpu_daddr_i = addr;
    dut.mask_i = 0xFu;
    dut.cpu_req_rd = 1;
    dut.cpu_req_wr = 0;
    Tick();
    dut.cpu_req_rd = 0;
    for (int t = 0; t < 100; ++t) {
      if (dut.dcache_data_vld_o) {
        if (out_hit) *out_hit = dut.hit_o;
        uint32_t res = dut.cpu_data_o;
        Tick();
        return res;
      }
      Tick();
    }
    assert(false && "CpuRead timeout");
    return 0;
  }

  void CpuWrite(uint32_t addr, uint32_t data, uint8_t mask, bool* out_hit = nullptr) {
    while (!dut.dcache_rdy_o) Tick();
    dut.cpu_daddr_i = addr;
    dut.cpu_data_i = data;
    dut.mask_i = mask & 0xFu;
    dut.cpu_req_rd = 0;
    dut.cpu_req_wr = 1;
    Tick();
    dut.cpu_req_wr = 0;
    for (int t = 0; t < 100; ++t) {
      if (dut.dcache_data_vld_o) {
        if (out_hit) *out_hit = dut.hit_o;
        Tick();
        return;
      }
      Tick();
    }
    assert(false && "CpuWrite timeout");
  }

  // Matches mmu.v behavior: holds flush/wb/inv level for 3 cycles after dcache_data_vld_o
  void RunCbo(uint32_t addr, bool wb, bool flush, bool inval) {
    while (!dut.dcache_rdy_o) Tick();
    dut.cpu_daddr_i = addr;
    dut.writeback_i = wb ? 1 : 0;
    dut.flush_i = flush ? 1 : 0;
    dut.invalidate_i = inval ? 1 : 0;
    bool done = false;
    for (int t = 0; t < 100; ++t) {
      Tick();
      if (dut.dcache_data_vld_o) {
        done = true;
        break;
      }
    }
    assert(done && "CBO timeout");
    // Hold level high for 2 extra cycles like mmu_cache_ctrl + lsu + mmu
    Tick();
    Tick();
    dut.writeback_i = 0;
    dut.flush_i = 0;
    dut.invalidate_i = 0;
    Tick();
  }

  void RunFenceI() {
    while (!dut.dcache_rdy_o) Tick();
    dut.clean_all_i = 1;
    bool done = false;
    for (int t = 0; t < 10000; ++t) {
      Tick();
      if (dut.clean_done_o) {
        done = true;
        break;
      }
    }
    assert(done && "fence.i clean_all timeout");
    dut.clean_all_i = 0;
    Tick();
  }

 private:
  int rm_delay_ = 0;
  uint32_t rm_pending_addr_ = 0;
  int wm_delay_ = 0;
  uint32_t wm_pending_addr_ = 0;
  uint32_t wm_pending_data_[8]{};
};

int main() {
  DcacheBench bench;
  std::mt19937 rng(42);

  // 1. Byte / halfword / word mask patterns on read & write (hit & miss)
  const uint32_t base = 0x60000000u;
  const uint8_t masks[] = {0x1, 0x2, 0x4, 0x8, 0x3, 0x6, 0xC, 0xF};
  for (int i = 0; i < 8; ++i) {
    uint32_t addr = base + i * 32u + 4u;
    bench.WriteDdrWord(addr, 0x11223344u);
    bool hit = true;
    uint32_t v = bench.CpuRead(addr, &hit);
    assert(!hit && v == 0x11223344u);

    uint32_t wdata = 0xAABBCCDDu;
    bench.CpuWrite(addr, wdata, masks[i], &hit);
    assert(hit);
    uint32_t expected = 0x11223344u;
    for (int b = 0; b < 4; ++b) {
      if (masks[i] & (1u << b)) {
        uint32_t m = 0xFFu << (8 * b);
        expected = (expected & ~m) | (wdata & m);
      }
    }
    // Back-to-back store-hit -> load-hit same address
    uint32_t got = bench.CpuRead(addr, &hit);
    assert(hit && got == expected);
  }

  // Store-miss followed by load-hit on same address
  {
    uint32_t addr = 0x60010008u;
    bench.WriteDdrWord(addr, 0xCAFEBABEu);
    bool hit = true;
    bench.CpuWrite(addr, 0x00550000u, 0x4, &hit);
    assert(!hit);
    uint32_t got = bench.CpuRead(addr, &hit);
    assert(hit && got == 0xCA55BABEu);
  }

  // 2. 4-way set-associativity: 4 tags to set 100 stay resident with 0 evictions
  {
    const uint32_t set_off = 100u * 32u;
    const uint32_t tags[5] = {
        0x60100000u | set_off,
        0x60108000u | set_off,
        0x60110000u | set_off,
        0x60118000u | set_off,
        0x60120000u | set_off,
    };
    uint64_t wm_before = bench.wm_count;
    for (int w = 0; w < 4; ++w) {
      bench.WriteDdrWord(tags[w], 0x1000u + w);
      bench.CpuWrite(tags[w], 0x2000u + w, 0xF);
    }
    assert(bench.wm_count == wm_before); // no evictions yet
    // Re-read all 4 ways -> must all hit with 0 DDR traffic
    uint64_t rm_before = bench.rm_count;
    for (int w = 0; w < 4; ++w) {
      bool hit = false;
      uint32_t val = bench.CpuRead(tags[w], &hit);
      assert(hit && val == uint32_t(0x2000u + w));
    }
    assert(bench.rm_count == rm_before && bench.wm_count == wm_before);

    // 5th tag to same set must evict PLRU victim (way 0) back to DDR
    bench.WriteDdrWord(tags[4], 0x9999u);
    bool hit = true;
    uint32_t val = bench.CpuRead(tags[4], &hit);
    assert(!hit && val == 0x9999u);
    assert(bench.wm_count == wm_before + 1);
    assert(bench.ReadDdrWord(tags[0]) == 0x2000u);
  }

  // 3. Full 128 KiB capacity test on a fresh cache: 4096 lines (1024 sets * 4 ways)
  {
    DcacheBench cap_bench;
    const uint32_t cap_base = 0x61000000u;
    for (uint32_t line = 0; line < 4096; ++line) {
      uint32_t addr = cap_base + line * 32u;
      cap_bench.WriteDdrWord(addr, 0xDEAD0000u ^ line);
      cap_bench.CpuWrite(addr, 0xA5000000u | line, 0xF);
    }
    uint64_t rm_before = cap_bench.rm_count;
    uint64_t wm_before = cap_bench.wm_count;
    for (uint32_t line = 0; line < 4096; ++line) {
      uint32_t addr = cap_base + line * 32u;
      bool hit = false;
      uint32_t v = cap_bench.CpuRead(addr, &hit);
      assert(hit && v == (0xA5000000u | line));
    }
    assert(cap_bench.rm_count == rm_before && cap_bench.wm_count == wm_before);
  }

  // 4. Zicbom CBO: writeback, flush, invalidate (3-cycle held signals)
  {
    uint32_t addr_wb = 0x62000000u;
    uint32_t addr_fl = 0x62000020u;
    uint32_t addr_inv = 0x62000040u;
    bench.WriteDdrWord(addr_wb, 0x11111111u);
    bench.WriteDdrWord(addr_fl, 0x22222222u);
    bench.WriteDdrWord(addr_inv, 0x33333333u);

    bench.CpuWrite(addr_wb, 0xAAAA0001u, 0xF);
    bench.CpuWrite(addr_fl, 0xBBBB0002u, 0xF);
    bench.CpuWrite(addr_inv, 0xCCCC0003u, 0xF);

    // cbo.clean (writeback): DDR gets new value, line stays hit & clean
    bench.RunCbo(addr_wb, /*wb=*/true, /*flush=*/false, /*inval=*/false);
    assert(bench.ReadDdrWord(addr_wb) == 0xAAAA0001u);
    uint64_t wm_before = bench.wm_count;
    bool hit = false;
    assert(bench.CpuRead(addr_wb, &hit) == 0xAAAA0001u && hit);
    // Clean line shouldn't write back on another wb
    bench.RunCbo(addr_wb, true, false, false);
    assert(bench.wm_count == wm_before);

    // cbo.flush: DDR gets new value, line becomes invalid (next read misses)
    bench.RunCbo(addr_fl, /*wb=*/false, /*flush=*/true, /*inval=*/false);
    assert(bench.ReadDdrWord(addr_fl) == 0xBBBB0002u);
    bench.WriteDdrWord(addr_fl, 0xDDDD4444u); // external DMA overwrite
    assert(bench.CpuRead(addr_fl, &hit) == 0xDDDD4444u && !hit);

    // cbo.inval: dirty value discarded, next read fetches DDR
    bench.RunCbo(addr_inv, /*wb=*/false, /*flush=*/false, /*inval=*/true);
    assert(bench.ReadDdrWord(addr_inv) == 0x33333333u);
    assert(bench.CpuRead(addr_inv, &hit) == 0x33333333u && !hit);

    // CBO on miss address must complete cleanly without corrupting DDR
    bench.RunCbo(0x62008000u, true, false, false);
    bench.RunCbo(0x62008020u, false, true, false);
    bench.RunCbo(0x62008040u, false, false, true);
  }

  // 5. fence.i (clean_all_i): dirty lines across all 4 ways of set 0 and set 1023
  {
    const uint32_t s0 = 0x63000000u;
    const uint32_t s1023 = 0x63000000u + 1023u * 32u;
    for (int w = 0; w < 4; ++w) {
      bench.CpuWrite(s0 + w * 0x8000u, 0xF0000000u + w, 0xF);
      bench.CpuWrite(s1023 + w * 0x8000u, 0xE0000000u + w, 0xF);
    }
    bench.RunFenceI();
    for (int w = 0; w < 4; ++w) {
      assert(bench.ReadDdrWord(s0 + w * 0x8000u) == uint32_t(0xF0000000u + w));
      assert(bench.ReadDdrWord(s1023 + w * 0x8000u) == uint32_t(0xE0000000u + w));
    }
  }

  std::printf("PASS dcache_pro 128KiB 4-way BRAM-tag suite (%llu cycles, rm=%llu, wm=%llu)\n",
              static_cast<unsigned long long>(bench.cycles),
              static_cast<unsigned long long>(bench.rm_count),
              static_cast<unsigned long long>(bench.wm_count));
  return 0;
}
