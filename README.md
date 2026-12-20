# Final Project — BERT-Medium Accelerator

This implementation uses the course's INT8 BERT-Medium model, sequence length
125, five public fixtures, and a 90 MHz platform configuration (configurable in
5 MHz increments in `Platform/sw/app/platform_config.h`).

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

When upgrading from an earlier bitstream without the `funct3 = 1` elementwise
SIMD engine (or after pulling RTL changes), always re-run `make prog` before
`make run` so the FPGA carries the matching hardware. For safety, the
elementwise driver also probes `funct3 = 1` once at startup and automatically
falls back to the CPU reference kernels if an older bitstream is loaded.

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

To build with the `funct3 = 1` elementwise SIMD driver disabled while keeping
CFU v2 GEMM acceleration active:

```sh
make -C Platform/sw -j4 all \
  BUILD_DIR="$PWD/Platform/build/sw-no-elemwise" BERT_USE_NPU_ELEMWISE=0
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

The writeback scheduler can issue AW while packing input bytes. In the RTL
memory model with WREADY asserted three cycles after AW acceptance, a
four-byte write takes 7 cycles instead of 10 at an aligned address, and
12 instead of 16 at a 4 KiB split. These measurements exclude the CFU
and quantization pipeline.

`make test-writeback` passed 219 cases with an AXI memory model. At 65 MHz,
the updated standalone Vivado out-of-context run reported WNS +6.038 ns
and WHS +0.095 ns. Both modules are wired into `NPU.v`, and `make test-rtl`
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

The `npu-writeback-v0.2-tflm-arty-a7-public5-pass` A/B test used the same
65 MHz Arty A7-100T bitstream, model, and five public inputs with profiling
disabled (menu `t`). Both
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

### AXI write address overlap on Arty A7

The v0.2 bitstream and the address-overlap bitstream (`641ca68`) ran the
same hardware-writeback firmware at 65 MHz on the same board. Three
unprofiled runs of case 0 per bitstream all passed.

| Bitstream | Case 0 median cycles | Case 0 min–max cycles | Five-case cycles | Five-case time |
| --- | ---: | ---: | ---: | ---: |
| v0.2 | 3,374,943,527 | 3,374,940,297–3,374,943,927 | 16,869,453,653 | 259.530 s |
| Address overlap | 3,369,574,628 | 3,369,574,616–3,369,575,968 | 16,842,599,104 | 259.117 s |

The five-case comparison uses the saved v0.2 run. The new run passed all
five golden checks with 178 hardware-writeback matrices and zero fallbacks
per case, saving 26,854,549 cycles (0.1592%). The complete 65 MHz design
met post-route timing with WNS +0.240 ns and WHS +0.009 ns.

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
| 24, dot and write output (experimental) | DDR destination byte address | Number of banks and output bytes, 1–4 | Status after the final write response |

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

Command 24 replaces the `19` and `23` pair. Configure quantization and bias,
load the input vectors, then issue 24. The MAC pipeline drains before
post-processing consumes its sums. Command 20 can inspect the accumulators
after a fused command, including after an AXI write error. Enable the fused
driver with `BERT_USE_NPU_FUSED_WRITEBACK=1` in a separate firmware build
directory. The default remains the separate-command driver for use with
older bitstreams.

The Verilator integration test compares both paths for one to four banks.
With four banks and a fixed AXI responder, the fused path takes 54 instead
of 56 cycles for an aligned destination, and 60 instead of 62 cycles for
a 4 KiB split.

On the same Arty A7-100T bitstream at 65 MHz, both driver variants passed
all five public cases in menu `t`, each with 178 hardware-writeback
matrices and zero fallbacks per case. The fused firmware took
16,927,394,946 cycles (260.421 s) versus 16,848,898,155 cycles (259.214 s)
for the separate-command firmware, a 0.466% increase. Integrated
post-route timing passed with WNS +0.173 ns and WHS +0.014 ns.

The follow-up driver advances the output row pointer by its stride, removing
the per-row output-address multiply from the fused FullyConnected loop.
On the same 65 MHz bitstream, three unprofiled runs of public case 0 per
firmware gave the following results. All six runs passed, with 178 completed
hardware-writeback matrices and no fallbacks per run.

| Driver path | Median cycles | Min–max cycles |
| --- | ---: | ---: |
| Separate commands | 3,363,916,047 | 3,363,915,964–3,363,916,263 |
| Fused command | 3,378,525,518 | 3,378,524,992–3,378,525,990 |

Fusion still added 14,609,471 cycles (0.434%) in this comparison. The default
driver remains the separate-command path.

The same-firmware microbenchmark keeps the inputs, quantization parameters,
and output address fixed. It alternates the order of the two paths across
eight pairs of 1,024 groups for each placement and checks the DDR output
and neighboring bytes after every timed block. The 65 MHz Arty A7 run gave
the following median cycles per four-output group.

| Destination | Separate commands | Fused command | Cycles saved |
| --- | ---: | ---: | ---: |
| Word-aligned | 60.05 | 55.04 | 5.01 |
| Across 4 KiB | 93.15 | 88.10 | 5.04 |

Matrix staging, output cache maintenance, and golden checks are outside the
timed loop. Build this firmware separately and load it on a bitstream that
supports command 24.

```sh
make -C Platform/sw all MODEL_FILE= MODEL_PROFILE= \
  BUILD_DIR="$PWD/Platform/build/fused-writeback-bench" \
  ALL_APP_CC_SRCS="$PWD/tests/npu_fused_writeback_bench.cc"
```

To compare both paths in one model firmware, enable the UART switch in a
separate build directory:

```sh
make -C Platform/sw -j4 all \
  BUILD_DIR="$PWD/Platform/build/runtime-writeback-ab/firmware" \
  BERT_NPU_RUNTIME_WRITEBACK_MODE=1
```

On a bitstream with command 24, menu `w` toggles the writeback mode. The
firmware starts in separate-command mode. Menu `b` reports the selected
mode, golden status, writeback counts, and case 0 inference cycles.

The same-firmware Arty A7 test used one 65 MHz bitstream and a single
boot, alternating the order over three pairs. All six case 0 runs passed
with 178 hardware-writeback matrices and no fallbacks.

| Runtime mode | Median cycles | Min–max cycles |
| --- | ---: | ---: |
| Separate commands | 3,398,528,783 | 3,398,528,719–3,398,529,872 |
| Fused command | 3,378,302,283 | 3,378,302,283–3,378,303,025 |

Fusion saved 20,226,500 cycles (0.595%) within the diagnostic firmware.
The board comparison covers case 0. The fused diagnostic firmware's
median remained above the v0.3 release firmware's case 0 median.

The v0.3 release firmware was then remeasured on the same command-24
bitstream. Its unprofiled case 0 took 3,369,574,006 cycles, compared with
the fused diagnostic median of 3,378,302,283 cycles. The fused diagnostic
run remained 8,728,277 cycles slower on the matched bitstream.

All three case-0 profiling runs below passed golden validation with 178
completed hardware-writeback matrices and no fallbacks.

| Profile measurement | v0.3 release firmware | Diagnostic separate | Diagnostic fused |
| --- | ---: | ---: | ---: |
| FullyConnected (50 calls) | 585,195,874 | 617,543,037 | 600,690,635 |
| BatchMatMul (16 calls) | 234,736,817 | 237,619,130 | 235,160,502 |
| Total inference | 3,370,040,499 | 3,400,230,831 | 3,380,916,562 |

FullyConnected accounts for the largest increase against the release
firmware. These operator totals include the complete driver call.

A follow-up Arty A7 case-0 run used diagnostic copies of both drivers with
the same 65 MHz bitstream. Both passed golden validation, with 50
FullyConnected matrices, 9,345 B tiles, and 9,345 sampled first rows.

| FullyConnected phase | v0.3 diagnostic cycles | Fused diagnostic cycles |
| --- | ---: | ---: |
| Matrix cache clean and invalidate, total | 11,347,240 | 11,360,656 |
| B staging, bias, and DMA, all tiles | 11,293,826 | 11,310,901 |
| A staging and DMA, sampled rows only | 2,375,645 | 2,375,292 |
| MAC and writeback, sampled rows only | 2,337,460 | 2,181,051 |

The fused path saved 16.74 cycles per sampled row in MAC and writeback.
The other measured phases were within 0.16%. Instrumentation changed the
ordering of the full FullyConnected totals, so the samples identify phase
costs without explaining the uninstrumented regression. The uninstrumented
`b` measurements remain the release performance reference.

#### FullyConnected row writeback prototype

Run `make test-writeback-tile` to compare issuing one write per four
output bytes with collecting up to 64 consecutive INT8 outputs from a row
and passing them to the existing AXI writer. Both runs use the same
Verilator AXI responder with address and data stalls and a delayed write
response. The cycle counts include submission, collection, and completion.

| Destination and size | Four-byte writes (AW/B) | Tile write (AW/B) | Four-byte cycles | Tile cycles |
| --- | ---: | ---: | ---: | ---: |
| Aligned, 64 bytes | 16/16 | 1/1 | 160 | 109 |
| Crosses 4 KiB, 64 bytes | 17/17 | 2/2 | 197 | 115 |
| Unaligned tail, 13 bytes | 4/4 | 1/1 | 45 | 29 |

The test checks byte values, untouched neighboring bytes, the 4 KiB
boundary, and error propagation and retry. The prototype is standalone.
The current FullyConnected driver reuses each group of weight rows across
all input rows. Integration must account for that reuse while collecting
consecutive output columns for a row. The table measures the writeback
path in simulation.

The buffer uses four 16-byte banks. Each bank receives at most one
byte per cycle, including when a group crosses a four-byte boundary.
Mixed group sizes are tested for every tile length from 1 to 64 bytes.
The writeback cycle counts above are unchanged with the banked buffer.

Vivado out-of-context post-route results on the XC7A100T at 65 MHz
cover internal paths. Full-system timing and resource use require an
integrated build.

| Design | Slice LUTs | Slice registers | WNS (ns) | WHS (ns) |
| --- | ---: | ---: | ---: | ---: |
| AXI writer alone | 290 | 156 | +6.038 | +0.095 |
| AXI writer with original tile buffer | 2,121 | 734 | +5.135 | +0.099 |
| AXI writer with four-bank tile buffer | 423 | 215 | +5.376 | +0.081 |

#### FullyConnected row writeback integration

The default firmware enables row writeback for eligible FullyConnected
matrices. It uses the NPU bitstream with commands 25 and 26. The driver
uses the grouped path for matrices outside the row buffer limits of
128 input rows and for results with four or fewer columns. To build
firmware for an older bitstream, set `BERT_USE_NPU_ROW_WRITEBACK=0` and
use a separate build directory.

Command 25 runs MAC and requantization and stages one packed group at
`(row << 4) | group`. The driver fills all groups of the active stripe
before flushing it. Command 26 takes a DDR destination and
`(row << 7) | byte_count`, then streams 1–64 bytes from that row into
the existing AXI writer. The 8 KiB staging memory uses two RAMB36 tiles
in standalone synthesis. The existing cache synchronization and
reference fallback also cover failures during the stripe flush.

For the 50 FullyConnected nodes in the bundled model, the weight-load
schedule remains 37,378 weight vectors per inference. Reversing the
loops to process a complete output row at a time would load 4,608,514
weight vectors with the current four weight banks. The staged schedule
reduces logical write requests from 1,152,129 to 72,009. Physical AXI
burst counts can differ when a request crosses a 4 KiB boundary.

The integrated Verilator test runs the same sixteen four-lane MAC and
requantization operations with preloaded operands. On its AXI responder,
the aligned 64-byte result took 864 cycles with command 24 and 856
cycles with commands 25 and 26. Write responses dropped from 16 to 1.


Arty A7 verification at 65 MHz passed all five public cases with
178 hardware-writeback matrices and zero fallbacks per case. SoC
post-route WNS was +0.178 ns and WHS was +0.010 ns. The comparison uses
the recorded v0.3 release results at the same clock and with the same
fixtures. Each version uses its own firmware and bitstream.

| Public case | v0.3 cycles | Row writeback cycles | Change |
| --- | ---: | ---: | ---: |
| 0 | 3,369,574,526 | 3,349,155,705 | -0.606% |
| 1 | 3,370,056,541 | 3,349,636,647 | -0.606% |
| 2 | 3,368,669,309 | 3,348,232,398 | -0.607% |
| 3 | 3,367,246,963 | 3,346,806,857 | -0.607% |
| 4 | 3,367,051,765 | 3,346,522,329 | -0.610% |
| **Total** | 16,842,599,104 | 16,740,353,936 | -0.607% |

Total inference time at 65 MHz was 257.544 s, compared with 259.117 s for v0.3.

#### Default row writeback release validation

The default firmware passed all five public cases with UART `t` using
the previously validated v0.4 Arty A7 bitstream at 65 MHz. Each case
reported 178 completed hardware-writeback matrices and zero fallbacks.

| Public case | Cycles |
| --- | ---: |
| 0 | 3,349,351,398 |
| 1 | 3,349,832,728 |
| 2 | 3,348,419,442 |
| 3 | 3,346,999,336 |
| 4 | 3,346,708,565 |
| **Total** | 16,741,311,469 |

The total was 257.559 seconds. The bitstream post-route WNS was +0.178 ns and WHS was +0.010 ns.

#### Same-firmware row writeback A/B

Use the v0.4 Arty A7 bitstream with the diagnostic firmware below.

```sh
make -C Platform/sw -j4 all \
  BUILD_DIR="$PWD/Platform/build/row-writeback-ab/firmware" \
  BERT_USE_NPU_ROW_WRITEBACK=1 BERT_NPU_RUNTIME_ROW_WRITEBACK=1
```

The UART menu starts in `group` mode. Enter `r` to toggle between
individual four-output groups and row writes of up to 64 bytes for
eligible FullyConnected layers. Run `b` five times per mode, alternating
the order within consecutive pairs. Compare the median and range of
inference cycles. If the row range is below the group range, run `t` in
each mode and verify all five golden outputs and the summed cycle counts.

At 65 MHz all ten case-0 runs passed with 178 hardware-writeback
matrices and zero fallbacks per run.

| Mode | Median cycles | Min cycles | Max cycles |
| --- | ---: | ---: | ---: |
| group | 3,389,023,415 | 3,389,023,211 | 3,389,024,119 |
| row | 3,345,686,579 | 3,345,685,064 | 3,345,686,875 |

Row writeback reduced the case-0 median by 1.279%.

Both modes then passed all five public cases with 178 hardware-writeback
matrices and zero fallbacks per case. The per-case cycles sum to the UART
total in each mode.

| Public case | Group cycles | Row cycles |
| --- | ---: | ---: |
| 0 | 3,389,024,211 | 3,345,686,835 |
| 1 | 3,389,517,458 | 3,346,181,019 |
| 2 | 3,388,105,763 | 3,344,768,772 |
| 3 | 3,386,698,086 | 3,343,360,728 |
| 4 | 3,386,630,010 | 3,343,291,394 |
| **Total** | 16,939,975,528 | 16,723,288,748 |

At 65 MHz, the total fell from 260.615 s to 257.281 s (1.279%).

#### Arty A7 writeback smoke test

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
| 32, `CFG_DIM` | `M[15:0]` \| `N[31:16]` | `K[15:0]` \| `flags[31:16]` (`[0]` `has_bias`, `[1]` `wb_en`, `[2]` `skip_cbo_b`, `[3]` `reuse_a`, `[4]` `k_accum_init`, `[5]` `k_accum_last`) | Status (`K <= 8192`; `N <= 2048` when `has_bias`) |
| 33, `CFG_OFFSET` | `a_off[8:0]` \| `b_off[17:9]` (signed 9-bit) | `0` | Status |
| 27, `CFG_ADDR_AB` | `addr_A` (DDR byte address) | `addr_B` (DDR byte address) | Status |
| 28, `CFG_ADDR_CB` | `addr_C` (DDR byte address) | `addr_bias` (DDR byte address, `0` = none) | Status |
| 29, `CFG_STRIDE` | `stride_A` in bytes (`0` = `K`) | `stride_C` in bytes (`0` = `N`) | Status |
| 30, `RUN_GEMM` | `mode` (`0` = full, `1` = load A only, `2` = reuse A) | `0` | Status after `C` writeback `done` (`0` OK, `1` error) |
| 31, `QUERY_STAT` | `0` = DMA, `1` = MAC, `2` = WB, `3` = overlap, `4` = total | `0` | 32-bit cycle counter |

On the integration branch, the two v2 configuration commands use 32 and
33. Commands 24–26 retain the v0.6 fused and row writeback interface. The
current TFLM firmware uses the v0.6 driver and cache synchronization.
The 2D engine is exercised by the RTL regressions. End-to-end 2D inference
requires the v2 TFLM driver and its Host command model.

#### Phase 1 Verification & Vivado 2024.1 Synthesis (65 MHz)

- **Verilator & Host Suite (`make test`)**: All 7 targets (`test-rtl`, `test-core2d`, `test-host`, `test-softmax`, `test-uart`, `test-postprocess`, `test-writeback`) passed. `test-rtl` and `test-core2d` verified all 7 BERT shapes (`1×2×512`, `1×125×64`, `125×125×64`, `125×64×125`, `125×512×512`, `125×2048×512`, `125×512×2048`), unaligned addresses/`K = 125`, extreme offsets (`-128..+128`), `post_in_ready = 0` backpressure, error injection/recovery, and `stat_overlap_cycles > 0`.
- **Vivado 2024.1 Post-Route Timing (`65 MHz`, `xc7a100tcsg324-1`)**: Bitstream (`Platform/build/out.bit`) generated with 0 errors and 0 critical warnings. Post-route **WNS = `+0.173 ns`**, **WHS = `+0.013 ns`**, **WPWS = `+0.206 ns`** (all timing constraints met; worst setup path remains in `CPU_0` `u_Backend/m_EX_MEM/r_mem_addr -> u_Frontend/m_inst_buf/m_inst_queue`).
- **Post-Route Resource Utilization**:
  - **Top SoC**: `35,158` Slice LUTs (`55.45%`), `33,758` Slice Registers (`26.62%`), `54` Block RAM Tiles (`40.00%`: `25` RAMB36 + `58` RAMB18), `136` DSP48E1s (`56.67%`).
  - **NPU (`MMIO_i/NPU_0/inst`)**: `6,469` LUTs, `2,992` FFs, `23` RAMB36 + `24` RAMB18, `132` DSP48E1s (`128` in `MAC_Array_8x16` + `4` in `npu_quantized_postprocess`).

### v0.6 and 2D MAC integration baseline

This branch combines the board-validated v0.6 writeback baseline
(`e10dc0c`) with Member 1's 2D MAC and AXI read DMA (`572d69f`).
The resolved RTL is in merge commit `7a8f636`. All external NPU port
directions, widths, and names match v0.6. The software and cache
maintenance are the same as v0.6.

Verilator exercised both CFU paths, including all seven 2D BERT shapes
and error recovery. The Host model passed all five cases in each of the
three v0.6 writeback modes. Vivado post-route at 65 MHz reported WNS
+0.261 ns and WHS +0.009 ns. The SoC used 35,363 LUTs, 56 Block RAM tiles
and 136 DSPs.

The integrated bitstream ran the original v0.6 firmware on Arty A7.
UART menu `t` passed all five public cases. Each case reported 178
hardware-writeback matrices and zero fallbacks, and the per-case counts
sum to the reported total.

| Build | Five-case cycles | Time at 65 MHz |
| --- | ---: | ---: |
| v0.6 bitstream | 16,741,311,469 | 257.559 s |
| Integrated bitstream | 16,731,821,852 | 257.413 s |

The board runs used the same legacy driver and exercised the v0.6
writeback path. The 2D core's seven BERT-shape results come from RTL
simulation. `tests/bert_public_host.cc` (`software_cfu_raw`) now models
the v2 CFU commands (`32`, `33`, `27–31`, and shared `20`/`21`) and
passes standalone self-tests alongside all three v0.6 host modes;
end-to-end 2D board inference now depends only on the v2 TFLM driver
in `Platform/sw/app/bert_matmul.h`.

### 2D MAC quantized writeback board smoke test

Use the 65 MHz integration bitstream built with the v2 CFU command map
(`32`, `33`, `27–31`, and shared `21`). Build the one-shot RV32 firmware
with the firmware-compatible TFLM headers.

```sh
smoke_build="$PWD/Platform/build/team-2d-smoke"
make -C Platform/sw prepare-src BUILD_DIR="$smoke_build"
make -C Platform/sw -j2 all MODEL_FILE= MODEL_PROFILE= \
  BUILD_DIR="$smoke_build" ALL_APP_CC_SRCS="$PWD/tests/npu_2d_writeback_board.cc"
```

After uploading `main.bin`, UART prints `NPU 2D DDR WRITEBACK PASS` on
success. The test runs a biased, requantized INT8 GEMM with M=2, N=7,
K=9, A stride 12, and C stride 13. The first output row starts at
offset 4093 in a 4 KiB page. The test compares all 14 output bytes
against TFLM reference arithmetic and checks 50 guard or padding bytes.

On Arty A7 the integration bitstream from `7a8f636` produced zero byte
mismatches and CFU status 0. The WB and core counters reported 131 and
723 cycles. The CPU measured 731 cycles around the GEMM command. The
RTL is identical to `ca52b3e`, which added the Host command model.

The same firmware also checks M=2, N=7, K=2048 with two K=1024
slices and distinct operands. It compares all 14 raw accumulators via
CFU 20 after each slice. After slice 1 it checks that all 64 observed
DDR bytes retain their sentinel values. After slice 2 it checks the
14 quantized outputs against the full-depth TFLM reference, with one
bias addition, and checks the same 50 guard or padding bytes.

| K=2048 slice | CFU status | Writeback cycles | Core cycles | CPU cycles |
| --- | ---: | ---: | ---: | ---: |
| 1, initialize | 0 | 0 | 3,746 | 3,756 |
| 2, accumulate and write | 0 | 131 | 3,868 | 3,878 |

Both the K=9 case and the K=2048 case passed with zero mismatches on
the same 65 MHz bitstream. The K=2048 check uses a single output tile.

### CFU v2 integration board validation

The `bd5acfc` firmware passed on Arty A7-100T at 65 MHz. The A/B runs used the
same integrated bitstream, compiler settings, model, and five public fixtures.
The two firmware builds differed only in `BERT_USE_NPU_V2_FC` and
`BERT_USE_NPU_V2_BMM`. Legacy retained v0.6 row writeback. Production used v2
for both operators. See the [driver handoff](docs/MEMBER2_HANDOFF.md) for build
commands and the earlier A/B run.

| Public case | Legacy Invoke cycles | CFU v2 Invoke cycles | Cycle reduction |
| --- | ---: | ---: | ---: |
| 0 | 3,357,402,003 | 2,617,906,469 | 22.026% |
| 1 | 3,357,885,084 | 2,618,367,774 | 22.023% |
| 2 | 3,356,457,416 | 2,617,009,529 | 22.031% |
| 3 | 3,354,987,419 | 2,615,574,854 | 22.039% |
| 4 | 3,354,856,498 | 2,615,405,682 | 22.041% |
| **Total** | 16,781,588,420 | 13,084,264,308 | 22.032% |

Both firmware builds passed all five golden checks. Legacy completed 178
hardware writebacks per case. CFU v2 completed 50 FullyConnected and 128
BatchMatMul jobs per case, for 890 total. Neither run fell back to the CPU.
Total Invoke time decreased from 258.178 s to 201.296 s.
The standalone board regression also passed 15 GEMM and 13 cache-coherence
cases on this bitstream. The row-prefetch experiment was outside this A/B.

| Board-test artifact | SHA-256 |
| --- | --- |
| Integrated bitstream | `15d46facd2219b06d2aabdc96ca7a14c6a3b53f45179ff96ba13de9efdb7c7e9` |
| Legacy firmware | `80ca164063e0206cc15feebd43e4163f3c9b1768bd5a502b48429538201fb5c2` |
| CFU v2 firmware | `a4a8734e9c5dba71649d3dec4520becf6d24313563819f3768ffbf12b6e82590` |

### 80 MHz timing closure and 128 KiB 4-way D-Cache board validation

Commit `e00fb19` (`hw-v2.1-80mhz-128k-dcache`) closes CPU/NPU timing at
80.000 MHz (`PLATFORM_CLOCK_HZ = 80000000u`) and upgrades `dcache_pro.v` to a
128 KiB 4-way synchronous BRAM-tag PLRU cache without changing `build_SoC.tcl`,
`.xdc`, `MMIO.bd`, `CSR.v`, or external `CPU`/`NPU` ports. See the
[Member 1 handoff](docs/MEMBER1_HANDOFF.md) for architecture details,
Verilator `test-dcache`/`test-cpu` results, and full build provenance.

- **Vivado 2024.1 post-route @ 80.000 MHz**: `WNS = +0.162 ns`,
  `WHS = +0.013 ns` (`clk_out2` hold `+0.097 ns`), `WPWS = +0.206 ns` (0
  failing endpoints); Top SoC `36,814` LUTs (`58.07%`), `34,803` FFs (`27.45%`),
  `82` BRAM tiles (`60.74%`), `136` DSP48E1s (`132` in `NPU`).
- **G2/G3 board regression**: Passed 15 GEMM jobs (`MEMBER2 G2 PASS jobs=15`)
  and 13 coherence jobs (`MEMBER2 G3 PASS total_jobs=28`, `MEMBER2 BOARD REGRESSION PASS`)
  with zero mismatches or fallbacks.
- **BERT-Medium 5-case validation (`t`)**: Passed 5/5 golden checks with 890/890
  CFU v2 GEMM jobs (`FC=50`, `BMM=128` per case) and zero fallbacks.

| Public case | 65 MHz / 32 KiB (`4384257`) | 80 MHz / 128 KiB (`e00fb19`) | Time at 80 MHz |
| --- | ---: | ---: | ---: |
| 0 | 2,617,906,469 | 2,558,439,390 | 31,980 ms |
| 1 | 2,618,367,774 | 2,558,886,013 | 31,986 ms |
| 2 | 2,617,009,529 | 2,557,384,783 | 31,967 ms |
| 3 | 2,615,574,854 | 2,555,911,006 | 31,948 ms |
| 4 | 2,615,405,682 | 2,556,112,840 | 31,951 ms |
| **Total** | **13,084,264,308 (`201.296 s`)** | **12,786,734,032 (`159.834 s`)** | **-20.60% time (`1.259×`)** |

| Board-test artifact (`e00fb19`) | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| Bitstream (`Platform/build/out.bit`) | 3,825,888 | `4e279405683806fbb22db10706fbe17912b5649e4ac4f9843bda4a1d478ab4a7` |
| G2/G3 firmware (`board-80mhz/main.bin`) | 116,316 | `ae4a2172e0de90586306fd55521163b820fe702b42b7f878628325a190fe6352` |
| BERT firmware (`sw/main.bin`) | 42,650,212 | `bd110ff64c0534e953a75503e1e760261f9aaaac97ae117e1b86ee9aecae675b` |

### 4-lane INT8 elementwise SIMD accelerator board validation

Commit `975ec35` (branch `feat/npu-elemwise-simd`, based on `3a490d1`) attaches
a register-to-register 4-lane pipelined INT8 elementwise SIMD engine
(`npu_elemwise.v` on `CUSTOM-0 funct3 = 1, funct7 = 1..9`) covering 100% of
BERT-Medium's `MUL`, `SUB`, and `SQUARED_DIFFERENCE` operations (`0` fallback)
with additional CPU timing fixes (`ras_clear_fast` in `Backend_top.v`,
single-adder subtraction in `ALU.v`) and zero edits to M3's `add.h`/`reduce.h`/
`transpose.h`/`softmax.h` overlays or protected build/AXI files. See the
[Member 1 handoff](docs/MEMBER1_HANDOFF.md) for architecture details,
16/16 Verilator/host regressions, and build provenance.

- **Vivado 2024.1 post-route @ 80.000 MHz**: `WNS = +0.083 ns` (`u_elemwise`
  worst path `+0.527 ns`), `WHS = +0.017 ns`, `WPWS = +0.206 ns` (0 failing
  endpoints, 0 errors, 0 critical warnings); Top SoC `39,179` LUTs (`61.80%`),
  `35,632` FFs (`28.10%`), `86` BRAM tiles (`63.70%`), `156` DSP48E1s
  (`u_elemwise`: `2,610` LUTs, `800` FFs, `8` RAMB18, `20` DSP48E1s, `0` LUTRAM).
- **Case 0 elementwise reduction (`c`)**: Combined `MUL` (60: `556.75M` →
  `23.69M`, `23.50×`), `SUB` (18: `293.92M` → `3.85M`, `76.29×`), and
  `SQUARED_DIFFERENCE` (17: `289.72M` → `4.51M`, `64.24×`) dropped from
  `1,140.39M` to **`32.06M` cycles (`35.57×`, `-97.19%`)**.
- **BERT-Medium 5-case validation (`t`)**: Passed 5/5 golden checks with
  890/890 CFU v2 GEMM jobs (`FC=50`, `BMM=128` per case) and zero fallbacks.

| Public case | 80 MHz pre-elemwise (`3a490d1`) | 80 MHz + Elementwise SIMD (`975ec35`) | Time at 80 MHz |
| --- | ---: | ---: | ---: |
| 0 | 1,656,233,084 | 555,246,672 | 6,940 ms |
| 1 | 1,656,866,392 | 555,187,421 | 6,939 ms |
| 2 | 1,655,316,193 | 555,265,261 | 6,940 ms |
| 3 | 1,654,304,803 | 555,267,997 | 6,940 ms |
| 4 | 1,652,341,965 | 556,008,890 | 6,950 ms |
| **Total** | **8,275,062,437 (`103.438 s`)** | **2,776,976,241 (`34.712 s`)** | **-66.44% time (`2.98×` speedup)** |

| Board-test artifact (`975ec35`) | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| Bitstream (`Platform/build/out.bit`) | 3,825,888 | `9e6aca1c86461d02b7aebf05c0635036460b40d474e74d957d919ac0b566fce2` |
| BERT firmware (`sw/main.bin`) | 42,667,940 | `5a31677c58a080b4a8000e99413fb7a03593ae93fda7b13bc51a039de0eeef52` |

### 128 KiB A-Buffer (K=2048) and 90 MHz timing closure board validation

Commits `7366895` and `f86aab9` (branch `feat/k2048-abuf-90mhz`, based on
`be88625`) double the `npu_core_2d` A-Buffer from 64 KiB (`16` RAMB36) to
128 KiB (`32` RAMB36) and close CPU/NPU setup timing at **90.000 MHz**
(`PLATFORM_CLOCK_HZ = 90000000u`). Raising `K = 2048` `max_m_block` from `32` to
`64` cuts B-matrix reloads from `4×` to `2×` so MAC execution hides B-DMA
transfers, while the 90 MHz CPU/NPU timing fixes build on the pipelined RAS
(`0676fe6`) with zero CPU cycle regression (`cpu_core_test`: `2,546,999`
cycles, `checksum=0xffe4d630`) and zero edits to `build_SoC.tcl`, `.xdc`,
`MMIO.bd`, `CSR.v`, or external module ports. See the
[Member 1 handoff](docs/MEMBER1_HANDOFF.md) for architecture details,
16/16 Verilator/host regressions, and full build provenance.

- **Vivado 2024.1 post-route @ 90.000 MHz**: `WNS = +0.070 ns`,
  `WHS = +0.009 ns` (`clk_out2` hold `+0.088 ns`), `WPWS = +0.206 ns` (`0`
  failing endpoints, `0` errors, `0` critical warnings); Top SoC `38,469` LUTs
  (`60.68%`), `34,414` FFs (`27.14%`), `102/135` BRAM tiles (`75.56%`: `75`
  RAMB36 + `54` RAMB18), `156/240` DSP48E1s (`65.00%`; `152` in `NPU`).
- **G2/G3 board regression**: Passed 15 GEMM jobs (`MEMBER2 G2 PASS jobs=15`)
  and 13 coherence jobs (`MEMBER2 G3 PASS total_jobs=28`,
  `MEMBER2 BOARD REGRESSION PASS`) with zero mismatches or fallbacks. On
  `125×512×2048` (`dense_bias`), NPU DMA dropped from `1,697,813` to `892,465`
  cycles and core cycles from `1,715,420` to `1,224,426` (`overlap=803,046`).
- **BERT-Medium 5-case validation (`t`)**: Passed 5/5 golden checks with
  `890/890` CFU v2 GEMM jobs (`FC=50`, `BMM=128` per case) and `162/162`
  elementwise SIMD ops per case (`ADD=67`, `MUL=60`, `SUB=18`, `SQDIFF=17`),
  zero fallbacks. Case 0 `FULLY_CONNECTED` dropped from `50.68M` to `47.03M`
  cycles (`-3.65M`).

| Public case | 80 MHz main (`0676fe6`) | 90 MHz + 128 KiB A-Buffer (`f86aab9`) | Time at 90 MHz |
| --- | ---: | ---: | ---: |
| 0 | 256,839,281 | 256,419,138 | 2,849 ms |
| 1 | 256,756,676 | 256,364,543 | 2,848 ms |
| 2 | 256,843,813 | 256,434,453 | 2,849 ms |
| 3 | 256,903,584 | 256,498,802 | 2,849 ms |
| 4 | 257,065,696 | 256,677,574 | 2,851 ms |
| **Total** | **1,284,409,050 (`16.055 s`)** | **1,282,394,510 (`14.249 s`)** | **-11.25% time (`1.127×`)** |

*(Relative to the 65 MHz pre-merge baseline at `20,676,514,057 cycles / 318.100 s`, end-to-end cycles drop by **93.80%** and elapsed time drops by **95.52%** (`22.32×` speedup).)*

| Board-test artifact (`f86aab9`) | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| Bitstream (`Platform/build/out.bit`) | 3,825,888 | `5832c7d7880d582e14467b3e263b7c4280a55a7185018253a1485d8386024bfc` |
| G2/G3 firmware (`board-90mhz/main.bin`) | 116,308 | `8a782b5ac82b6f935eb3d23194a0aa4e1f8e5a6ca231c697cb6848c9a2cd21e1` |
| BERT firmware (`sw/main.bin`) | 42,669,960 | `52e0579fbc954d0a31ec01bf8b006890e7c669f17441fc6de542d76af0f2186a` |

### Final Integration

All members jointly verify FullyConnected and BatchMatMul acceleration, golden
outputs, the clock frequency, non-negative post-route timing slack, and
inference latency on the final integrated accelerator.

The team runs `make test` before programming the integrated revision and
records the commit alongside the board and Vivado results. Use menu `b` for
quick latency checks, `c` for per-operator profiling, and `t` for final
validation of all five public inputs.

### INT8 MEAN threshold preprocessing

During TFLM Prepare, the INT8 MEAN kernel builds 255 integer sum thresholds
for eligible rank-3 tensors with a constant last-axis reduction of length 512
and differing input/output quantization. Each threshold uses the existing
floating-point scaling, zero-point adjustment, and rounding. Invoke reduces
each row using the existing INT8 sum and maps the result through the threshold
table with integer comparisons. Other configurations use the existing kernel.

The table uses 1,020 bytes of persistent arena storage per eligible node.
This preparation runs during `AllocateTensors()`, before the runner starts
measuring `Invoke()`. The bundled model and evaluator are unchanged.
