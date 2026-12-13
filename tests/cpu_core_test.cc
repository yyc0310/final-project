#include "VCPU.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <program.bin>\n", argv[0]);
    return 1;
  }
  std::ifstream ifs(argv[1], std::ios::binary);
  if (!ifs) {
    std::fprintf(stderr, "Failed to open %s\n", argv[1]);
    return 1;
  }
  std::vector<uint8_t> ddr(4u * 1024u * 1024u, 0);
  ifs.read(reinterpret_cast<char*>(ddr.data()), static_cast<std::streamsize>(ddr.size()));
  const size_t bin_bytes = static_cast<size_t>(ifs.gcount());
  assert(bin_bytes > 0 && bin_bytes < ddr.size());

  auto read_ddr32 = [&](uint32_t addr) -> uint32_t {
    uint32_t off = addr - 0x60000000u;
    assert(off + 4 <= ddr.size());
    return uint32_t(ddr[off]) | (uint32_t(ddr[off + 1]) << 8) |
           (uint32_t(ddr[off + 2]) << 16) | (uint32_t(ddr[off + 3]) << 24);
  };
  auto write_ddr32 = [&](uint32_t addr, uint32_t val) {
    uint32_t off = addr - 0x60000000u;
    assert(off + 4 <= ddr.size());
    ddr[off + 0] = uint8_t(val);
    ddr[off + 1] = uint8_t(val >> 8);
    ddr[off + 2] = uint8_t(val >> 16);
    ddr[off + 3] = uint8_t(val >> 24);
  };

  VCPU dut;
  dut.clk = 0;
  dut.rst_n = 0;
  dut.ibus_rm_rdy = 1;
  dut.ibus_rm_success = 0;
  dut.ibus_rm_complete = 0;
  dut.dbus_rm_rdy = 1;
  dut.dbus_rm_success = 0;
  dut.dbus_rm_complete = 0;
  dut.dbus_wm_rdy = 1;
  dut.dbus_wm_success = 0;
  dut.dbus_wm_complete = 0;
  dut.m_axi_lite_awready = 1;
  dut.m_axi_lite_wready = 1;
  dut.m_axi_lite_bvalid = 0;
  dut.m_axi_lite_bresp = 0;
  dut.m_axi_lite_arready = 1;
  dut.m_axi_lite_rvalid = 0;
  dut.m_axi_lite_rdata = 0;
  dut.m_axi_lite_rresp = 0;
  dut.npu_out = 0;
  dut.npu_done = 0;

  int ibus_delay = 0;
  uint32_t ibus_addr = 0;
  int dbus_rm_delay = 0;
  uint32_t dbus_rm_addr = 0;
  int dbus_wm_delay = 0;
  uint32_t dbus_wm_addr = 0;
  uint32_t dbus_wm_buf[8]{};

  uint32_t dbus_rm_count = 0;
  uint32_t dbus_wm_count = 0;
  uint32_t mmio_status = 0;
  uint32_t mmio_stage = 0;
  uint32_t mmio_ddr_addr = 0x60000000u;

  bool aw_pend = false, w_pend = false;
  uint32_t aw_addr = 0, w_data = 0;
  int npu_delay = 0;
  uint32_t npu_res = 0;

  auto tick = [&]() {
    dut.clk = 0;
    dut.eval();

    bool start_ibus = dut.ibus_req_rm && dut.ibus_rm_rdy && ibus_delay == 0;
    uint32_t ibus_req_addr = dut.ibus_rm_addr & ~31u;
    bool start_drm = dut.dbus_rm_vld && dut.dbus_rm_rdy && dbus_rm_delay == 0;
    uint32_t drm_req_addr = dut.dbus_rm_addr & ~31u;
    bool start_dwm = dut.dbus_wm_vld && dut.dbus_wm_rdy && dbus_wm_delay == 0;
    uint32_t dwm_req_addr = dut.dbus_rm_addr & ~31u;
    uint32_t dwm_snap[8];
    for (int i = 0; i < 8; ++i) dwm_snap[i] = dut.dbus_wm_data[i];

    if (dut.m_axi_lite_awvalid && dut.m_axi_lite_awready) {
      aw_pend = true;
      aw_addr = dut.m_axi_lite_awaddr;
    }
    if (dut.m_axi_lite_wvalid && dut.m_axi_lite_wready) {
      w_pend = true;
      w_data = dut.m_axi_lite_wdata;
    }
    bool start_ar = dut.m_axi_lite_arvalid && dut.m_axi_lite_arready;
    uint32_t ar_addr = dut.m_axi_lite_araddr;
    bool b_accept = dut.m_axi_lite_bvalid && dut.m_axi_lite_bready;
    bool r_accept = dut.m_axi_lite_rvalid && dut.m_axi_lite_rready;
    bool start_npu = dut.npu_start;
    uint32_t n_rs1 = dut.npu_rs1, n_rs2 = dut.npu_rs2, n_f7 = dut.npu_funct7;

    dut.clk = 1;
    dut.eval();

    // Update I-bus
    dut.ibus_rm_complete = 0;
    dut.ibus_rm_success = 0;
    if (ibus_delay > 0) {
      if (--ibus_delay == 0) {
        for (int i = 0; i < 8; ++i) dut.ibus_rm_data[i] = read_ddr32(ibus_addr + i * 4u);
        dut.ibus_rm_complete = 1;
        dut.ibus_rm_success = 1;
        dut.ibus_rm_rdy = 1;
      }
    } else if (start_ibus) {
      ibus_addr = ibus_req_addr;
      ibus_delay = 2;
      dut.ibus_rm_rdy = 0;
    } else {
      dut.ibus_rm_rdy = 1;
    }

    // Update D-bus read
    dut.dbus_rm_complete = 0;
    dut.dbus_rm_success = 0;
    if (dbus_rm_delay > 0) {
      if (--dbus_rm_delay == 0) {
        for (int i = 0; i < 8; ++i) dut.dbus_rm_data[i] = read_ddr32(dbus_rm_addr + i * 4u);
        dut.dbus_rm_complete = 1;
        dut.dbus_rm_success = 1;
        dut.dbus_rm_rdy = 1;
      }
    } else if (start_drm) {
      ++dbus_rm_count;
      dbus_rm_addr = drm_req_addr;
      dbus_rm_delay = 2;
      dut.dbus_rm_rdy = 0;
    } else {
      dut.dbus_rm_rdy = 1;
    }

    // Update D-bus write
    dut.dbus_wm_complete = 0;
    dut.dbus_wm_success = 0;
    if (dbus_wm_delay > 0) {
      if (--dbus_wm_delay == 0) {
        for (int i = 0; i < 8; ++i) write_ddr32(dbus_wm_addr + i * 4u, dbus_wm_buf[i]);
        dut.dbus_wm_complete = 1;
        dut.dbus_wm_success = 1;
        dut.dbus_wm_rdy = 1;
      }
    } else if (start_dwm) {
      ++dbus_wm_count;
      dbus_wm_addr = dwm_req_addr;
      for (int i = 0; i < 8; ++i) dbus_wm_buf[i] = dwm_snap[i];
      dbus_wm_delay = 2;
      dut.dbus_wm_rdy = 0;
    } else {
      dut.dbus_wm_rdy = 1;
    }

    // MMIO AXI-Lite write
    if (b_accept) dut.m_axi_lite_bvalid = 0;
    if (aw_pend && w_pend) {
      aw_pend = false;
      w_pend = false;
      if (aw_addr == 0x40000000u) mmio_status = w_data;
      else if (aw_addr == 0x40000004u) mmio_stage = w_data;
      else if (aw_addr == 0x40000018u) { dbus_rm_count = 0; dbus_wm_count = 0; }
      else if (aw_addr == 0x40000020u) mmio_ddr_addr = w_data;
      else if (aw_addr == 0x40000024u) write_ddr32(mmio_ddr_addr, w_data);
      dut.m_axi_lite_bvalid = 1;
      dut.m_axi_lite_bresp = 0;
    }

    // MMIO AXI-Lite read
    if (r_accept) dut.m_axi_lite_rvalid = 0;
    if (start_ar) {
      uint32_t rval = 0;
      if (ar_addr == 0x40000010u) rval = dbus_rm_count;
      else if (ar_addr == 0x40000014u) rval = dbus_wm_count;
      else if (ar_addr == 0x40000024u) rval = read_ddr32(mmio_ddr_addr);
      dut.m_axi_lite_rdata = rval;
      dut.m_axi_lite_rvalid = 1;
      dut.m_axi_lite_rresp = 0;
    }

    // Mock NPU
    dut.npu_done = 0;
    if (start_npu) {
      npu_delay = 3;
      npu_res = (n_f7 == 5u) ? (n_rs1 + n_rs2 + 5u) : 0u;
    } else if (npu_delay > 0) {
      if (--npu_delay == 0) {
        dut.npu_out = npu_res;
        dut.npu_done = 1;
      }
    }

    dut.eval();
  };

  for (int i = 0; i < 4; ++i) tick();
  dut.rst_n = 1;

  const uint64_t kMaxCycles = 20000000ULL;
  uint64_t cycle = 0;
  for (; cycle < kMaxCycles; ++cycle) {
    tick();
    if (mmio_status != 0) break;
  }

  if (mmio_status != 0xCAFE0001u) {
    std::fprintf(stderr, "FAIL cpu_core_test: status=0x%08x stage=%u cycles=%llu\n",
                 mmio_status, mmio_stage, static_cast<unsigned long long>(cycle));
    return 1;
  }

  std::printf("PASS cpu_core_test RV32IM+Zicbom+CUSTOM0+120KiB-BERT (%llu cycles, checksum=0x%08x)\n",
              static_cast<unsigned long long>(cycle), mmio_stage);
  return 0;
}
