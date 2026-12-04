# Final Project — BERT-Medium Accelerator

This implementation uses the course's INT8 BERT-Medium model, sequence length
125, five public fixtures, and the template's 65 MHz platform configuration.

## Build and run

Use the RV32 toolchain and Vivado required by the course platform. The default
build embeds the provided model and enables the accelerator. The local
`Platform/sw/project.mk` can override the defaults.

The course requires clock frequencies in 5 MHz increments. After changing
`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, rerun `make prog`
and verify non-negative post-route setup and hold slack.

```sh
make -j4 sw_build
make prog
make run
```

At the UART menu, enter `t` to run all five public cases or `b` to verify and
time public case 0. Enter `c` to run case 0 with per-operator cycle and call
counts. Use `b` for latency comparisons without profiling overhead.
Set `PLATFORM_SERIAL_PORT` when selecting a specific UART.
If Vivado reports a ChipScope initialization error, start
`cs_server -s TCP:127.0.0.1:3042` in another terminal and export
`PLATFORM_CS_SERVER=TCP:127.0.0.1:3042` before programming.

Build the software reference in a separate directory to compare cycles using
the same bitstream:

```sh
make -C Platform/sw -j4 all \
  BUILD_DIR="$PWD/Platform/build/sw-reference" BERT_USE_NPU=0
python3 Platform/sw/upload.py Platform/build/sw-reference/main.bin
```

Use a fresh bootloader session before each upload. Compare the same fixtures
and clock using the cycle counts printed by the UART. Vivado writes timing and
utilization to `Platform/build/reports/`.

## Accelerator

- The model graph has 50 INT8 FullyConnected and 16 INT8 BatchMatMul operations.
  The TFLM overlays route their INT8 paths through a shared engine. Other
  operator types retain their template paths.
- An A vector is multiplied against up to four resident B vectors. Each word
  contains four signed bytes, so the pipelined MAC issues up to 16 products per
  clock. The B quartet is reused across all A rows.
- DMA uses 32-bit incrementing AXI reads with up to 256 beats, split at 4 KiB
  boundaries. Cache lines are cleaned before the NPU reads DDR. Unaligned rows
  use an aligned staging buffer. SIMD masks the final partial word.
- The NPU applies the input and weight zero-point offsets and returns signed
  accumulators. CPU code uses the template's bias, requantization and clamp.
  An unsupported shape or failed DMA returns control to the reference kernel.
- Software overlays are in `Platform/sw/tflm_patches`. The source
  `tflite-micro/` tree and the supplied model are used as provided.

## Local checks

```sh
make test
```

The Verilator test exercises the RTL and AXI responder. The host BERT test runs
the TFLM overlays against a software model of the NPU commands. Vivado checks
post-route timing. The UART menu measures inference cycles and checks outputs
on the board.

Run `make test-softmax` to compare the lookup-table implementation with the
original TFLM kernel. The regression covers BERT's 125-element rows, shapes on
both sides of the lookup-table thresholds, and three input/output type pairs.
It also covers attention rows with one unmasked position, tied maxima, and
differences immediately below, at, and above `diff_min`.

The RTL simulation passed 28 SIMD cases and AXI read-error recovery across
200 bursts. The host test passed all five public fixtures. The maximum
absolute output error was 0.00000102 against a tolerance of 0.00010000.

Vivado 2024.1 completed bitstream generation for the Arty A7-100T at
65 MHz. Post-route WNS was +0.089 ns and WHS was +0.008 ns. The NPU
used 2,204 LUTs, 711 registers, and five RAMB36 blocks.

Before the Softmax optimization, the Arty A7 passed all five public cases in 25,099,824,660 cycles
(386.151 s total, 77.23 s per case on average). The assignment's
software-only example used 10.48× as many cycles for the same fixtures.

## Softmax board benchmark

The reference firmware (`6e01ac7`) and lookup-table firmware (`56bc699`)
both used the NPU, the same Arty A7-100T bitstream at 65 MHz, and public test
case 0. Each firmware ran menu `b` for unprofiled inference and then menu
`c` for operator profiling. Both runs passed the golden check for each
firmware.

| Measurement | Reference cycles | Lookup-table cycles | Cycle reduction |
| --- | ---: | ---: | ---: |
| End-to-end inference (menu `b`) | 5,007,664,450 | 4,134,230,557 | 17.44% |
| Softmax, 8 calls (menu `c`) | 945,352,625 | 75,453,363 | 92.02% |

Unprofiled inference took 77.040 s with the reference kernel and 63.603 s
with the lookup table.

The lookup-table firmware also passed all five public golden cases in one
board run using menu `t` at 65 MHz.

| Public case | Cycles | Golden check |
| --- | ---: | --- |
| 0 | 4,135,670,612 | PASS |
| 1 | 4,136,108,904 | PASS |
| 2 | 4,134,465,005 | PASS |
| 3 | 4,134,404,452 | PASS |
| 4 | 4,135,865,084 | PASS |
| **Total** | **20,676,514,057** | **5/5 PASS** |

The total was 318.100 s, averaging 63.620 s per case.

## Pre-merge performance baseline

Use tag `softmax-v1.1-arty-a7-public5-pass` (commit `789e1e4`) as the team's
baseline before merging NPU RTL and TFLM kernel changes. The Softmax lookup
table, regression test, and board results are available at this tag.

After integration, run `make test`, check that Vivado post-route setup and hold
slack are non-negative, and run menu `t` on the Arty A7 to verify all five
public cases. Record the integrated commit, clock frequency, total cycles, and
elapsed time. Compare against the baseline of 20,676,514,057 cycles and
318.100 s at 65 MHz. To check Softmax specifically, run menu `c` on public
case 0 and compare the eight Softmax calls against 75,453,363 cycles.

Save the UART output from each menu command in a separate file, with one run
per file. Pass the actual paths of those captures. For example, to compare the
saved baseline captures against themselves on the board test machine, run:

```sh
python3 scripts/compare_board_uart.py \
  Platform/build/softmax-ab/optimized-all.txt \
  Platform/build/softmax-ab/optimized-c.txt > board-comparison.md
```

These captures are local build artifacts. After cloning, capture your own
`t` and `c` runs and substitute their paths to generate the PR table.

The script exits with an error on failed golden checks, missing output,
inconsistent cycle totals or clock frequencies, or a Softmax call count other
than eight. It computes elapsed time from cycles and the reported clock so
the table can compare builds at different frequencies.

Run `make test-uart` to exercise the comparison tool with generated captures.
This check also runs as part of `make test` and requires only Python.

The course SIMD + AXI burst benchmark is a separate grading comparison.

## Three-person Task Assignment

Each member presents their assigned work and provides corresponding implementation and evaluation evidence.

| Owner | Scope | Acceptance Evidence |
| --- | --- | --- |
| 314554053 (Member 1) | NPU computation microarchitecture, 2D MAC/Systolic engine, AXI burst read DMA, on-chip buffering, computation control FSM, hardware resource optimization, and system-level timing closure. | Verilator RTL tests (`make test-rtl`), MAC and DMA functional verification, Vivado post-route timing reports (WNS/WHS ≥ 0), and hardware resource utilization reports. |
| 314551151 (Member 2) | INT8 FullyConnected and BatchMatMul overlays in `Platform/sw/tflm_patches`, shared NPU driver in `Platform/sw/app/bert_matmul.h`, CFU interface integration, tensor tiling, memory transfer and cache optimization, and selected non-MatMul CPU kernel optimizations. | Host golden tests (`make test-host`), operator regression tests, hardware/software integration tests, and per-operator profiling (`c`) on the Arty A7. |
| 314264019 (Member 3) | **Primary focus: Quantized NPU Post-processing & AXI Writeback Architecture**, including bias addition where applicable, fixed-point requantization, rounding, output zero-point adjustment, activation clamping, INT8 saturation, output buffering, byte packing, AXI write-channel control, and writeback FSM. **Second technical contribution: INT8 Softmax optimization**, including operator regression testing and controlled end-to-end performance evaluation. | Standalone and integrated Verilator RTL tests, element-wise comparisons against TFLM reference arithmetic, AXI writeback verification, all five public golden cases, post-route timing verification, and before-and-after operator and end-to-end latency measurements on the Arty A7. |

### Existing Implementation

The existing NPU supports INT32 accumulation and CFU result retrieval through
command `20`, as included in commit `6e01ac7`. The CPU currently performs
output post-processing and INT8 tensor writeback.

The planned hardware post-processing and AXI writeback modules extend the
accelerator and preserve the original CFU result retrieval path for debugging
and regression testing.

The standalone `npu_quantized_postprocess` RTL accepts an INT32 accumulator
and bias and produces a clamped INT8 value. It implements TFLM's default
double-rounding arithmetic. The inputs use a nonnegative multiplier, shifts
from −31 to +30, ordered INT8 activation bounds, and bias-adjusted and
left-shifted values that fit signed INT32. Supply zero bias for BatchMatMul.
`make test-postprocess` passed 17,177 comparisons with TFLM and verified
backpressure and reset. The standalone Vivado out-of-context run at 65 MHz
reported WNS +2.260 ns and WHS +0.090 ns and used 399 LUTs, 158 flip-flops,
and 4 DSPs.

The standalone `npu_axi_writeback` RTL packs contiguous INT8 output bytes
into 32-bit AXI writes. It buffers up to 16 beats per burst, splits at 4 KiB
boundaries, and uses byte strobes for partial first and last words. It
finishes after the last successful write response or reports an error on the
first failed response. A failed command can leave bytes already written.
`make test-writeback` passed 217 cases with an AXI memory model. At 65 MHz,
the standalone Vivado out-of-context run reported WNS +6.431 ns and
WHS +0.084 ns. Both modules are wired into `NPU.v`, and `make test-rtl`
compares bytes written through the top-level AXI ports with the TFLM
reference, including a 4 KiB split and a failed response followed by a retry.
The INT8 FullyConnected and BatchMatMul paths use hardware writeback by
default. The driver prepares the output cache lines before DMA and invalidates
them after the command completes. If a write response fails, the calling
kernel recomputes the entire output slice with the CPU reference. The UART
reports completed and failed writeback matrices per inference.

For an A/B comparison on the same writeback-capable bitstream, build the
two firmware variants in separate directories. Setting
`BERT_USE_NPU_WRITEBACK=0` retains NPU MAC acceleration and uses the CPU
for output post-processing and stores.

```sh
make -C Platform/sw -j4 all BUILD_DIR="$PWD/Platform/build/writeback-off" BERT_USE_NPU_WRITEBACK=0
make -C Platform/sw -j4 all BUILD_DIR="$PWD/Platform/build/writeback-on" BERT_USE_NPU_WRITEBACK=1
```

An Arty A7-100T A/B test used the same 65 MHz writeback-capable bitstream,
model, and five public inputs with profiling disabled (menu `t`). Both
firmware variants passed all five golden cases. Each hardware-writeback
inference completed 178 matrices with zero writeback fallbacks.

| Public case | CPU output cycles | NPU writeback cycles |
| --- | ---: | ---: |
| 0 | 3,965,891,978 | 3,374,940,423 |
| 1 | 3,966,176,908 | 3,375,428,959 |
| 2 | 3,965,009,339 | 3,374,039,807 |
| 3 | 3,964,986,991 | 3,372,614,187 |
| 4 | 3,967,615,838 | 3,372,430,277 |
| **Total** | **19,829,681,054** | **16,869,453,653** |

The total fell from 305.072 s to 259.530 s, a 14.93% reduction.

#### Prior Contributions

314264019 (Member 3) first submitted the accelerator baseline to the team
repository. It included the SIMD MAC and INT32 accumulation, CFU command
`20` result retrieval, AXI burst read DMA, INT8 FullyConnected and BatchMatMul
overlays, and their shared NPU driver.

Member 3 also implemented and validated the AXI burst read scheduling
experiment, which passed all five public cases on the Arty A7, and the
CPU kernel experiments for Add, Transpose, and Mean, which passed
element-wise regression tests and the board's public case 0 golden check.

### Hardware/Software Interface Coordination

All members jointly define and freeze the CFU command interface, accumulator
layout, quantization parameters, output tensor layout, destination addresses,
completion semantics, and cache synchronization protocol.

The course requires the external AXI interface to stay unchanged. Implement
the writeback engine inside the NPU using the existing `M_AXI_AW*`,
`M_AXI_W*`, and `M_AXI_B*` ports. Preserve the top-level AXI port names,
directions, widths, and protocol. Verify address and data handshakes,
`WSTRB` and `WLAST`, and the write response through those ports.

Mirror new CFU commands in `tests/bert_public_host.cc` (`software_cfu_raw`)
for parallel RTL and software regression testing.

### Second Technical Contribution: INT8 Softmax

All 366 Softmax operator comparisons matched the reference element for
element, and all five public golden cases passed on the host.

The current baseline CFU commands use `funct3 = 0`:

| Command (`funct7`) | `rs1` | `rs2` | Result |
| --- | --- | --- | --- |
| 16, configure | Dot-product depth in INT8 elements, 1–4096 | Signed A offset in bits 8:0 and signed B offset in bits 17:9 | Status |
| 17, load A | Word-aligned DMA source address | 0 | Status |
| 18, load B | Word-aligned DMA source address | B bank index, 0–3 | Status |
| 19, compute | Active B bank count minus one | 0 | Status |
| 20, read sum | B bank index, 0–3 | 0 | Signed INT32 accumulator |
| 21, configure output (experimental) | Nonnegative quantized multiplier | Signed shift, output zero point, clamp minimum, clamp maximum in bytes 0–3 | Status |
| 22, set output bias (experimental) | B bank index, 0–3 | Signed INT32 bias | Status |
| 23, write output (experimental) | DDR destination byte address | Number of output bytes, 1–4 within the last dot's active bank count | Status after the final write response |

Status 0 indicates success and status 1 indicates a rejected command or DMA
failure. Load the active B banks first, then load each A row and compute its
sums against those banks. DMA reads whole words and the final SIMD word masks
elements beyond the configured depth.

For experimental writeback, issue command 23 after a successful dot and
output configuration. It writes banks starting at bank 0 in order.
Bias registers persist between commands and start at zero on reset. Use a
zero bias for BatchMatMul. Prepare input and destination cache lines before
DMA and invalidate the destination after completion when reading it on the
CPU. A failed write can leave a partially written destination. Command 20
continues to expose the original accumulator.

Build the standalone Arty A7 writeback smoke firmware with:

```sh
make -C Platform/sw all MODEL_FILE= MODEL_PROFILE= \
  BUILD_DIR="$PWD/Platform/build/writeback-board-test" \
  ALL_APP_CC_SRCS="$PWD/tests/npu_writeback_board.cc"
```

The firmware runs on boot and prints `NPU DDR WRITEBACK PASS` after checking
the four output bytes, neighboring bytes, and raw CFU results.
On the Arty A7-100T at 65 MHz, the CPU read back `1, 4, -10, 104` from DDR
across a 4 KiB boundary and the smoke test passed. The integrated Vivado
post-route build met timing with WNS +0.212 ns and WHS +0.009 ns. The NPU
used 3,011 LUTs, 1,231 flip-flops, five RAMB36 blocks, and four DSPs.

### Member 1 Update: 2D MAC Core & Burst Read DMA (`feat/npu-2d-mac`, Phase 1 RTL)

314554053 (Member 1) implemented and synthesized the Phase 1 2D matrix compute core on branch `feat/npu-2d-mac` (branched from `07d56ac`), integrating directly with Member 3's `npu_quantized_postprocess.v` and `npu_axi_writeback.v` while keeping all top-level `NPU.v` ports and legacy CFU commands (`5`, `16–23`) functional.

#### Added / Modified Hardware & Test Files

- `Platform/hw/srcs/PE_mac.v`: Pipelined `signed [8:0] x signed [8:0] -> signed [31:0]` MAC element with `(* use_dsp = "yes" *) reg signed [17:0] prod_reg` (covers `(-256) * (-256) = +65536` without overflow; maps 1 `DSP48E1` per PE).
- `Platform/hw/srcs/MAC_Array_8x16.v`: 8-row × 16-column (128-PE) output-stationary 2D MAC array with perimeter `a_pipe`/`b_pipe` input-offset registers, `row_mask_in` fast path for `M < 8` (including `M = 1`), and 4-column parallel readout.
- `Platform/hw/srcs/npu_axi_read_dma.v`: 0-bubble AR-lookahead 32-bit AXI4 read DMA with up to 256-beat bursts, 4 KiB boundary splitting, unaligned byte aligner (`FLUSH_TAIL` support for arbitrary `addr` and `stride_A`, including `K = 125`), and `RRESP`/`RID`/`RLAST` `DRAIN` error recovery.
- `Platform/hw/srcs/npu_core_2d.v`: 2D GEMM engine with 64 KiB 8-bank A-buffer, 16 KiB ping-pong 16-bank B-buffer, 8 KiB Bias BRAM (up to 2,048 INT32 entries), and 16 KiB ping-pong 4-bank `C_acc_buf` for on-chip `K = 2048` cross-slice accumulation and concurrent DMA prefetch + MAC compute + stall-safe M3 postprocess/writeback streaming.
- `Platform/hw/srcs/NPU.v`: Top-level CFU v2 command decode and `v2_active` mux sharing `M_AXI_AR/R`, `npu_quantized_postprocess`, and `npu_axi_writeback` across v1 and v2 paths.
- `Makefile`, `tests/npu_core_2d_test.cc`, `tests/npu_matmul_test.cc`: `test-rtl` compiles `Platform/hw/srcs/*.v` and `test-core2d` exercises `npu_core_2d` directly under aggressive `post_in_ready = 0` backpressure.

#### CFU v2 Command Interface (`funct3 = 0`) for Driver Integration

`npu_core_2d` computes row-major `C[M][N] = A[M][K] * B^T[N][K]` (each `A` row has `K` bytes separated by `stride_A`; each `B` row has `K` bytes; `C` is written row-major with byte stride `stride_C`).

| Command (`funct7`) | `rs1` | `rs2` | Result |
| --- | --- | --- | --- |
| 20, read acc (v2 mode) | Row index (`0..127`) when last run was v2 | Column index (`0..15`) | Signed INT32 accumulator in `C_acc_buf` |
| 21, configure output | Shared with v1 (`output_multiplier`) | Shared with v1 (`{act_max, act_min, out_zp, shift}`) | Status (`0` OK, `1` ERR) |
| 24, `CFG_DIM` | `M[15:0]` \| `N[31:16]` | `K[15:0]` \| `flags[31:16]` (`[0]` `has_bias`, `[1]` `wb_en`, `[2]` `skip_cbo_b`, `[3]` `reuse_a`, `[4]` `k_accum_init`, `[5]` `k_accum_last`) | Status (`K <= 8192`; `N <= 2048` when `has_bias`) |
| 25, `CFG_OFFSET` | `a_off[8:0]` \| `b_off[17:9]` (signed 9-bit) | `0` | Status |
| 27, `CFG_ADDR_AB` | `addr_A` (DDR byte address) | `addr_B` (DDR byte address) | Status |
| 28, `CFG_ADDR_CB` | `addr_C` (DDR byte address) | `addr_bias` (DDR byte address, `0` = none) | Status |
| 29, `CFG_STRIDE` | `stride_A` in bytes (`0` = `K`) | `stride_C` in bytes (`0` = `N`) | Status |
| 30, `RUN_GEMM` | `mode` (`0` = full, `1` = load A only, `2` = reuse A) | `0` | Status after `C` writeback `done` (`0` OK, `1` error) |
| 31, `QUERY_STAT` | `0` = DMA, `1` = MAC, `2` = WB, `3` = overlap, `4` = total | `0` | 32-bit cycle counter |

> **Status & Next Steps (Phase 2/3)**: Software driver (`Platform/sw/app/bert_matmul.h`), `tests/bert_public_host.cc` (`software_cfu_raw`), `HW_CBO`, and Arty A7 board inference runs are not yet updated for v2 commands. Until Phase 2 software integration, the TFLM firmware continues to use legacy v1 commands (`16–23`).

#### Phase 1 Verification & Vivado 2024.1 Synthesis (65 MHz)

- **Verilator & Host Suite (`make test`)**: All 7 targets (`test-rtl`, `test-core2d`, `test-host`, `test-softmax`, `test-uart`, `test-postprocess`, `test-writeback`) passed. `test-rtl` and `test-core2d` verified all 7 BERT shapes (`1×2×512`, `1×125×64`, `125×125×64`, `125×64×125`, `125×512×512`, `125×2048×512`, `125×512×2048`), unaligned addresses/`K = 125`, extreme offsets (`-128..+128`), `post_in_ready = 0` backpressure, error injection/recovery, and `stat_overlap_cycles > 0`.
- **Vivado 2024.1 Post-Route Timing (`65 MHz`, `xc7a100tcsg324-1`)**: Bitstream (`Platform/build/out.bit`) generated with 0 errors and 0 critical warnings. Post-route **WNS = `+0.173 ns`**, **WHS = `+0.013 ns`**, **WPWS = `+0.206 ns`** (all timing constraints met; worst setup path remains in `CPU_0` `u_Backend/m_EX_MEM/r_mem_addr -> u_Frontend/m_inst_buf/m_inst_queue`).
- **Post-Route Resource Utilization**:
  - **Top SoC**: `35,158` Slice LUTs (`55.45%`), `33,758` Slice Registers (`26.62%`), `54` Block RAM Tiles (`40.00%`: `25` RAMB36 + `58` RAMB18), `136` DSP48E1s (`56.67%`).
  - **NPU (`MMIO_i/NPU_0/inst`)**: `6,469` LUTs, `2,992` FFs, `23` RAMB36 + `24` RAMB18, `132` DSP48E1s (`128` in `MAC_Array_8x16` + `4` in `npu_quantized_postprocess`).

### Final Integration

All members jointly verify FullyConnected and BatchMatMul acceleration, golden
outputs, the clock frequency, non-negative post-route timing slack, and
inference latency on the final integrated accelerator.

The team runs `make test` before programming the integrated revision and
records the commit alongside the board and Vivado results. Use menu `b` for
quick latency checks, `c` for per-operator profiling, and `t` for final
validation of all five public inputs.
