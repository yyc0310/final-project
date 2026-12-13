# Member 1: 80 MHz timing closure and 128 KiB 4-way D-Cache integration

## Overview

Member 1 owns the 8×16 2D NPU compute architecture, CPU/NPU SoC-level timing
closure, D-Cache capacity/associativity expansion, and clock frequency scaling.
Building on the integrated CFU v2 baseline, this delivery eliminates all seven
measured 65 MHz CPU/NPU critical timing walls, expands the data cache from
32 KiB 2-way (Distributed RAM tags) to 128 KiB 4-way (synchronous BRAM tags,
3-bit Tree-PLRU), and raises `PLATFORM_CLOCK_HZ` from `65000000u` to
`80000000u` (80.000 MHz, 5 MHz step compliant).

- **Integration base**: `4384257be7bcf519dcd913d772935254962f0e38`
  (`origin/integration/npu-v06-team`, tag `hw-v2.0-8x16-board-pass`)
- **Production RTL/SW/test commit**: `e00fb19bb7898497d1faadfa7025aa9080c3ebe8`
  (tag `hw-v2.1-80mhz-128k-dcache`, branch `feat/cpu-timing-dcache`)
- **Documentation-only follow-up**: Adds `docs/MEMBER1_HANDOFF.md` and updates
  `README.md` with zero RTL, software, Makefile, or test source changes relative
  to `e00fb19`. Consequently, the Arty A7 bitstream and firmware images tested
  on hardware correspond byte-for-byte to `e00fb19`.
- **Excluded raw artifacts**: Unmodified raw Vivado post-route reports
  (`post_route_timing_summary.rpt` at 15.9 MB, `post_route_utilization_top.rpt`,
  `post_route_utilization_npu.rpt`) and raw UART captures (`board_g2g3_80mhz.log`,
  `board_bert_80mhz.log`) are excluded from Git delivery and provided in the PR
  evidence bundle (`e00fb19_reports_and_logs.zip`).

## Hardware architecture summary

### 1. CPU seven-path timing closure (`Platform/hw/srcs/sources_1/imports/`)

All external ports of `CPU.v` remain unchanged for clean block-design
compatibility:

- `Register.v`: Converted register-file writes from `negedge clk` to
  `posedge clk` with combinational WB→ID write-through bypass, eliminating all
  half-cycle setup/hold paths.
- `lB_queue.v`: Decoupled enqueue acceptance (`wire accept = ~full;`) from
  `pop_i`, severing the high-fanout combinational loop into 1,040
  `ram_q_reg/CE` endpoints.
- `Exec.v`, `EX_MEM_Reg.v`, `MEM.v`: Simplified `mem_cacheable_o =
  mem_addr_o[31] | (mem_addr_o[30] & mem_addr_o[29])`, precomputed 1-bit
  `mem_fast_eligible_o` in EX and registered it in `EX_MEM_Reg`, and tied
  `mem_confirmed_hit_o = 1'b0` in `MEM.v`.
- `BranchUnit.v`: Consolidated six branch comparators into a shared equality
  check (`eq`) and shared 33-bit signed/unsigned `<` comparator.
- `Backend_top.v`, `PipelineCtrl.v`: Registered frontend-facing
  `redirect_valid_o`/`redirect_pc_o`/`invalidate_o` by 1 cycle with
  `fe_inst_rdy = inst_rdy_i & ~fe_redirect_valid_r`; added `MEM_mem_rd_en` and
  `buffer_valid & pending_reg_wr_en` to `id_rs1_hazard`; gated `buffer_wr_en`
  and `buffer_drain` on `mem_hold`; simplified pipeline admission to
  `mem_admit_busy = mem_hold | mem_req_live` (dropping the `mem_confirmed_hit_i`
  cache-tag feedback path).
- `SRTDivider.v`, `DIV_Reg.v`: Registered `DIV_out` and `DIV_done` at the
  divider output (+1 cycle latency) and removed asynchronous reset from the 12
  datapath registers in `DIV_Reg.v` (retaining reset only on `reg_start`,
  eliminating ~6,405 `/CLR` fanout loads).
- `CPU.v`: Added a 2-stage async-assert, sync-deassert local reset tree
  (`rst_s1`, `rst_fe_n`, `rst_be_n` with `(* DONT_TOUCH = "TRUE" *)`).

### 2. NPU timing rebalancing (`Platform/hw/srcs/`)

All external ports of `NPU.v` and all AXI/CFU v2 contracts remain unchanged:

- `PE_mac.v`, `MAC_Array_8x16.v`: Moved operand input registers (`a_reg`,
  `b_reg`) inside `PE_mac` so Vivado packs `AREG + BREG + MREG + PREG` into a
  single `DSP48E1` (preserving exact 128 MAC DSPs); removed `valid_in` clock
  enable gating (`fo=500` CE net), replicated operand broadcast trees
  (`a_pipe_g[0:3][0:7]` and `b_pipe_g[0:1][0:15]` with
  `(* dont_touch = "true" *)`), pre-registered `row_en_mul_r`/`row_en_acc_r`/
  `clr_row_d3`, and shifted the array control pipeline by +1 stage
  (`busy = vld_d1 | vld_d2 | vld_d3`).
- `npu_quantized_postprocess.v`: Retimed `mask_s2`, arithmetic right-shift, and
  `round_up` across Stages 2–3 while preserving exact 5-cycle pipeline latency
  (`valid[4:0]`) and 4 DSP48E1s.

### 3. 128 KiB 4-way BRAM-tag D-Cache

Drop-in replacement preserving `dcache_pro.v`'s external CPU/AXI/CBO port
interface (`1024 sets × 4 ways × 32 B = 128 KiB`, able to hold two full
`[125×512]` BERT tensors simultaneously):

- `way_32Bx1024.v`: One `SDPBRAM(17,10)` synchronous Tag RAM and eight
  `SDPBRAMD(10)` Data RAM banks per way with phase-aligned registered `vld_o`,
  `dty_o`, and `word_ofs_q`, decoupling refill `data_i` muxing from `cpu_wr`.
- `plru_3b.v`: 1024-entry 3-bit Tree-PLRU replacement state with registered
  `plru_o`.
- `dcache_pro.v`: Rewritten state machine (`IDLE`, `TAG_CHK`, `WM`, `WMEND`,
  `CBO_DONE`, `RM`, `RMEND`, `RECOMP`, `CL_READ`, `CL_SCAN`, `CL_WM`,
  `CL_WMEND`, `CL_DONE`) supporting synchronous BRAM-tag lookup, `cbo_seen`
  level/edge detection compatible with `mmu.v`, and 4-way `fence.i`
  `clean_all` traversal.

### 4. System clock update

- `Platform/sw/app/platform_config.h`: Updated `#define PLATFORM_CLOCK_HZ` from
  `65000000u` to `80000000u` (in 5 MHz increments as required by `TA_QA.md`).

## Guardrail compliance

Verified zero diff (`git diff 4384257..e00fb19`) on all protected files:
- `Platform/hw/build_SoC.tcl`
- `Platform/hw/srcs/constrs_1/new/Arty-A7-100T-Master.xdc`
- `Platform/hw/srcs/sources_1/bd/MMIO/MMIO.bd` (and IP `.xci` files)
- `Platform/hw/srcs/sources_1/imports/CSR.v`

All 32-bit AXI Master/Slave widths, count, memory map, `mcycle` logic, and
external `CPU.v`/`NPU.v`/`dcache_pro.v` module ports remain intact.

## Included files

Twenty-five source/build/test files were committed in `e00fb19`, followed by two
documentation files (`docs/MEMBER1_HANDOFF.md` and `README.md`) in the doc-only
follow-up commit:

| File | Commit | Purpose |
| --- | --- | --- |
| `Makefile` | `e00fb19` | Add `test-dcache` and `test-cpu` Verilator targets |
| `Platform/hw/srcs/PE_mac.v` | `e00fb19` | Internal `a_reg`/`b_reg` for full `DSP48E1` register packing |
| `Platform/hw/srcs/MAC_Array_8x16.v` | `e00fb19` | Replicated operand pipes and +1 stage control retiming |
| `Platform/hw/srcs/npu_quantized_postprocess.v` | `e00fb19` | Stage 2–3 retiming keeping exact 5-cycle latency |
| `Platform/hw/srcs/sources_1/imports/Register.v` | `e00fb19` | Synchronous `posedge clk` regfile + WB→ID bypass |
| `Platform/hw/srcs/sources_1/imports/lB_queue.v` | `e00fb19` | `accept = ~full` decoupling `req_inst_o` CE fanout |
| `Platform/hw/srcs/sources_1/imports/Exec.v` | `e00fb19` | Simplified `mem_cacheable_o` & EX `mem_fast_eligible_o` |
| `Platform/hw/srcs/sources_1/imports/EX_MEM_Reg.v` | `e00fb19` | Pipeline register for `mem_fast_eligible_o` |
| `Platform/hw/srcs/sources_1/imports/MEM.v` | `e00fb19` | Tie off `mem_confirmed_hit_o = 1'b0` |
| `Platform/hw/srcs/sources_1/imports/BranchUnit.v` | `e00fb19` | Shared `eq` and 33-bit signed/unsigned `<` comparator |
| `Platform/hw/srcs/sources_1/imports/Backend_top.v` | `e00fb19` | Registered frontend redirect/invalidate & load-use updates |
| `Platform/hw/srcs/sources_1/imports/PipelineCtrl.v` | `e00fb19` | Simplified `mem_admit_busy` dropping tag feedback |
| `Platform/hw/srcs/sources_1/imports/SRTDivider.v` | `e00fb19` | 1-cycle registered divider output |
| `Platform/hw/srcs/sources_1/imports/DIV_Reg.v` | `e00fb19` | Remove async reset on 12 divider datapath registers |
| `Platform/hw/srcs/sources_1/imports/CPU.v` | `e00fb19` | 2-stage local reset synchronization tree |
| `Platform/hw/srcs/sources_1/imports/way_32Bx1024.v` | `e00fb19` | 1024-set BRAM-tag + BRAM-data cache way |
| `Platform/hw/srcs/sources_1/imports/plru_3b.v` | `e00fb19` | 1024-set 3-bit Tree-PLRU array |
| `Platform/hw/srcs/sources_1/imports/dcache_pro.v` | `e00fb19` | 128 KiB 4-way BRAM-tag D-Cache controller & `clean_all` FSM |
| `Platform/sw/app/platform_config.h` | `e00fb19` | Set `PLATFORM_CLOCK_HZ` to `80000000u` |
| `tests/dcache_pro_test.cc` | `e00fb19` | Standalone Verilator suite for 128 KiB 4-way D-Cache & CBO |
| `tests/cpu_bootrom_stub.v` | `e00fb19` | Minimal BootROM stub for Verilator CPU core regression |
| `tests/cpu_core.ld` | `e00fb19` | Linker script for RV32 CPU core Verilator test |
| `tests/cpu_core_crt0.S` | `e00fb19` | Minimal startup assembly for RV32 CPU core Verilator test |
| `tests/cpu_core_prog.c` | `e00fb19` | RV32IM + Zicbom + CUSTOM-0 + 120 KiB streaming test program |
| `tests/cpu_core_test.cc` | `e00fb19` | Full `CPU` Verilator harness measuring streaming cache misses |
| `docs/MEMBER1_HANDOFF.md` | doc commit | Member 1 handoff, provenance, and 80 MHz benchmark record |
| `README.md` | doc commit | Add 80 MHz timing closure & Arty A7 validation section |

## Verification results

### 1. Verilator and Host regressions (12/12 PASS)

- `make test test-cfu-v2-encoding`: 10/10 targets passed (`test-rtl`,
  `test-core2d`, `test-host` across all 5 modes × 5 public cases,
  `test-softmax`, `test-uart`, `test-postprocess` 17,177 cases,
  `test-writeback`, `test-writeback-tile`, `test-writeback-rows`,
  `test-cfu-v2-encoding`).
- `make test-dcache`: `PASS dcache_pro 128KiB 4-way BRAM-tag suite (2444 cycles, rm=27, wm=23)`.
- `make test-cpu`: `PASS cpu_core_test RV32IM+Zicbom+CUSTOM0+120KiB-BERT (2546990 cycles, checksum=0xffe4d630)`
  with Stage 8 120 KiB streaming `MEAN→SUB→SQUARED_DIFFERENCE→ADD` achieving
  `rm_pass2 == 0` and `wm_pass2 == 0`.

### 2. Vivado 2024.1 post-route timing & utilization (`80.000 MHz`)

- **Clock**: `clk_out2_MMIO_clk_wiz_0_1` = **80.000 MHz (`12.500 ns`)**, 0 errors,
  0 critical warnings.
- **Timing Summary (`post_route_timing_summary.rpt`)**:
  - **WNS = `+0.162 ns`** (`TNS = 0.000 ns`, 0 / 136,552 failing endpoints)
  - **WHS = `+0.013 ns`** (`THS = 0.000 ns`, 0 / 136,396 failing endpoints;
    `clk_out2` intra-clock hold `+0.097 ns`)
  - **WPWS = `+0.206 ns`** (`TPWS = 0.000 ns`, 0 / 43,540 failing endpoints)
  - Top two remaining paths at 80 MHz explain stopping cleanly at 80 MHz instead
    of attempting 85 MHz (`11.765 ns`):
    1. `+0.162 ns` (`12.259 ns`, 13 logic levels): `m_EX_MEM/r_reg_wr_en -> ForwardUnit -> ALU -> m_EX_MEM/r_result`
    2. `+0.207 ns` (`12.017 ns`, 15 logic levels): `m_dcache/gen_way[3].u_way/t_arr/ram_reg -> dcache_data_vld_o -> PipelineCtrl -> req_inst_o -> m_inst_queue/rd_ptr_reg/CE`
- **Utilization (`post_route_utilization_top.rpt` & `post_route_utilization_npu.rpt`)**:
  - **Top SoC**: `36,814` Slice LUTs (`58.07%`), `34,803` Slice Registers
    (`27.45%`), `82 / 135` Block RAM Tiles (`60.74%`: `59` RAMB36 + `46` RAMB18),
    `136 / 240` DSP48E1s (`56.67%`).
  - **NPU (`MMIO_i/NPU_0/inst`)**: `6,705` LUTs, `3,185` FFs, `25` RAMB36 +
    `24` RAMB18, exact **`132` DSP48E1s** (`128` in `MAC_Array_8x16` + `4` in
    `npu_quantized_postprocess`).

### 3. Build provenance and artifact manifest

All physical board tests ran directly on the artifacts built from `e00fb19` with
zero intervening source edits:

- **Latest source mtime in `e00fb19`**: `Platform/sw/app/platform_config.h` at
  `2026-12-13 18:02:58 +0800`
- **Build output mtimes**:
  - `Platform/build/boot/boot.hex`: `2026-12-04 16:39:39 +0800` (reused unchanged)
  - `Platform/build/out.bit`: `2026-12-13 18:37:00 +0800`
  - `Platform/build/reports/post_route_timing_summary.rpt`: `2026-12-13 18:38:17 +0800`
  - `Platform/build/board-80mhz/main.bin`: `2026-12-13 18:45:55 +0800`
  - `Platform/build/sw/main.bin`: `2026-12-13 18:58:23 +0800`
- **Commit timestamp (`e00fb19`)**: `2026-12-13 19:54:41 +0800`
- **Toolchains & build commands**:
  - FPGA bitstream: `Vivado v.2024.1 (lin64) Build 5076996` via
    `vivado -mode batch -source ../../hw/build_SoC.tcl -notrace -nolog -nojournal`
  - RV32 software: `SiFive GCC 10.1.0-2020.08.2 (10.1.0)` (verified from ELF
    `.comment` sections):
    - G2/G3 board regression: `make -C Platform/sw prepare-src BUILD_DIR="$PWD/Platform/build/board-80mhz"`
      followed by `make -C Platform/sw -j4 all MODEL_FILE= MODEL_PROFILE= BUILD_DIR="$PWD/Platform/build/board-80mhz" ALL_APP_CC_SRCS="$PWD/tests/bert_gemm_v2_board.cc" APP_DEFINES="-DBERT_GEMM_V2_DIAGNOSTICS=1"`
    - BERT-Medium production firmware: `make -j4 sw_build`

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `Platform/build/out.bit` | 3,825,888 | `4e279405683806fbb22db10706fbe17912b5649e4ac4f9843bda4a1d478ab4a7` |
| `Platform/build/boot/boot.hex` | 234 | `e2ba3b79230a1b76d3ee9414eb6e1e8c8f6132cc93360c697d15cad9832af098` |
| `Platform/build/board-80mhz/main.bin` | 116,316 | `ae4a2172e0de90586306fd55521163b820fe702b42b7f878628325a190fe6352` |
| `Platform/build/board-80mhz/main.elf` | 397,272 | `50da872144fceea5c29399c70ede5d06fc5110429e24be2a4553321342011d8c` |
| `Platform/build/sw/main.bin` | 42,650,212 | `bd110ff64c0534e953a75503e1e760261f9aaaac97ae117e1b86ee9aecae675b` |
| `Platform/build/sw/main.elf` | 50,157,832 | `faf7092f9601842e15f4c14558299a9e35f4b545739a89faa80c7d5296b6b861` |
| `post_route_timing_summary.rpt` (PR bundle) | 15,901,642 | `66412c265318698022c0461657163d96e7c842275ae0b7a3cd8db68d53cbd714` |
| `post_route_utilization_top.rpt` (PR bundle) | 14,144 | `6d02c166d42fcb60cf529df9b3fb800a594657788e6eabc2976ca190d874f84c` |
| `post_route_utilization_npu.rpt` (PR bundle) | 22,523 | `bee982f515e0d0e62c8db13d3094c7710099d4ddfc1f4c2fdaf093bc4adf77f5` |
| `board_g2g3_80mhz.log` (PR bundle) | 25,948 | `91ab0347d1b3338da8a9e00d5fdc9eba9204bd7824cd0d92396c2ad11843342b` |
| `board_bert_80mhz.log` (PR bundle) | 6,186 | `090b67a98d88083c7a22dd9d5b14a14651e0b6d6526fdc5664f94276c1040edd` |

### 4. Arty A7-100T physical board results

- **G2/G3 board regression (`board-80mhz/main.bin`)**:
  - `ORACLE self_check comparisons=275 mismatches=0`
  - `MEMBER2 G2 PASS jobs=15` (all `RUN30=1 legacy=0 fallback=0`, 0 mismatches)
  - `MEMBER2 G3 PASS total_jobs=28` (C1–C5 cache coherence all pass)
  - `MEMBER2 BOARD REGRESSION PASS`
- **BERT-Medium production (`sw/main.bin`)**:
  - Menu `i`: `Clock: 80000000 Hz`, `Active model: bert_medium_int8.tflite`
  - Menu `t`: **5/5 golden outputs PASS**, `178/178` V2 GEMM per case (`FC=50 BMM=128 RUN30=178 config_fail=0 run_fail=0 legacy=0 reference=0`, **890/890 zero fallback**)

| Public case | 65 MHz / 32 KiB (`4384257`) | 80 MHz / 128 KiB (`e00fb19`) | Time at 80 MHz |
| --- | ---: | ---: | ---: |
| 0 | 2,617,906,469 | 2,558,439,390 | 31,980 ms |
| 1 | 2,618,367,774 | 2,558,886,013 | 31,986 ms |
| 2 | 2,617,009,529 | 2,557,384,783 | 31,967 ms |
| 3 | 2,615,574,854 | 2,555,911,006 | 31,948 ms |
| 4 | 2,615,405,682 | 2,556,112,840 | 31,951 ms |
| **Total** | **13,084,264,308 (`201.296 s`)** | **12,786,734,032 (`159.834 s`)** | **-20.60% time (`1.259×` speedup)** |

- Menu `c` (Case 0 profiled, `Total PASS: 1, Total FAIL: 0`, `2,559,147,112 cycles` / `31,989 ms`):

| Operator (calls) | Cycles | Share |
| --- | ---: | ---: |
| `ADD` (67) | 834,262,717 | 32.60% |
| `MUL` (60) | 556,753,259 | 21.75% |
| `MEAN` (34) | 407,769,182 | 15.93% |
| `SUB` (18) | 293,917,888 | 11.49% |
| `SQUARED_DIFFERENCE` (17) | 289,715,975 | 11.32% |
| `SOFTMAX` (8) | 70,047,635 | 2.74% |
| `FULLY_CONNECTED` (50) | 50,652,066 | 1.98% |
| `TRANSPOSE` (32) | 25,310,369 | 0.99% |
| `BATCH_MATMUL` (16) | 17,435,439 | 0.68% |
| `RESHAPE` (33) | 10,223,769 | 0.40% |
| Remaining ops (`RSQRT`, `TANH`, `GATHER`, `QUANTIZE`, `STRIDED_SLICE`, `CAST`, `DEQUANTIZE`) | 2,449,365 | 0.10% |

## Known limitations and next handoff notes

- At 80.000 MHz, post-route setup slack is `+0.162 ns` (insufficient headroom for 85 MHz without further splitting the two remaining ~12.0–12.26 ns paths in `ForwardUnit->ALU->EX_MEM` and `t_arr->dcache_data_vld_o->PipelineCtrl`).
- `tests/bert_gemm_v2_board.cc` prints its historical `32KiB, 2 ways` banner string when executed on the upgraded 128 KiB 4-way BRAM-tag cache; exact 128 KiB capacity, 4-way Tree-PLRU behavior, and 4-way `fence.i`/CBO behavior are verified by `make test-dcache` and `make test-cpu`.
- Software cache maintenance (`cbo_clean`/`cbo_invalidate`) remains active in this milestone; hardware `HW_CBO` and non-matrix elementwise acceleration (`MUL`/`SUB`/`SQUARED_DIFFERENCE`, avoiding overlap with M3's `exp/cpu-add-transpose-mean`) are planned for subsequent branches.
