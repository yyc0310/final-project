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

## Three-person task assignment

Each member presents their assigned work.

| Owner | Scope | Acceptance evidence |
| --- | --- | --- |
| 314554053 (Member 1) | NPU microarchitecture and AXI burst DMA in `Platform/hw/srcs/NPU.v` (2D MAC/Systolic engine, on-chip buffering, hardware post-processing/writeback, optional HW cache coherence and clock tuning). | Verilator RTL tests (`make test-rtl`), Vivado post-route timing (WNS/WHS >= 0), and resource utilization reports. |
| 314551151 (Member 2) | INT8 FullyConnected and BatchMatMul overlays in `Platform/sw/tflm_patches`, shared driver in `Platform/sw/app/bert_matmul.h`, and CPU-side optimization of remaining non-MatMul BERT operators. | Host golden outputs (`make test-host`), operator regression tests, and per-operator profiling (`c`) on the Arty A7. |
| 314264019 (Member 3) | INT8 Softmax optimization, operator regression testing, and before-and-after performance measurement on the Arty A7. Owns the [Softmax overlay](Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/softmax.h) and its tests. | Compare operator outputs against the reference and verify all five public golden cases. Measure Softmax and end-to-end inference cycles before and after the optimization using the same board, bitstream, clock, and inputs. |

For Softmax, 366 operator comparisons matched the reference element for
element, and all five public golden cases passed on the host.

### Optimization roadmap notes

- **314551151 (Member 2) — high-impact SW targets**: After the Softmax optimization,
  non-MatMul CPU operators still account for ~59% of case-0 cycles. Beyond updating
  `bert_matmul.h` / `fully_connected.h` / `batch_matmul.h` for the upgraded NPU
  (and removing redundant `cbo_clean` on read-only `.rodata` weights and repeated
  `K = 125` `memcpy`/`cbo_clean` in `Attn x V`), high-ROI overlays under
  `Platform/sw/tflm_patches` include:
  - `integer_ops/add.h` (~20.7% of baseline): pre-scale inputs with 256-entry LUTs
    (cutting 3 -> 1 64-bit muls), use a 256-byte LUT for scalar adds, and replace
    `BroadcastBinaryFunction4DSlow` for `[1x8x125x125] + [1x1x1x125]` and flat adds.
  - `integer_ops/mul.h`, `sub.cc`, `squared_difference.cc`: 256-byte LUT for scalar
    muls, pre-scaled LUTs, and specialized LayerNorm broadcast loops.
  - `reference/transpose.h`: 64-byte word-copy fast path for `perm = [0,2,1,3]`
    (all 32 BERT transposes), plus blocked transpose in `batch_matmul.cc`.
  - `reference/reduce.h` (`Mean`): direct contiguous 512-byte unrolled sum + shift
    instead of generic `ReducedOutputOffset`/`NextIndex`.
- **314554053 & 314551151 — CFU interface coordination**: Freeze any new `CUSTOM-0`
  commands together and mirror them in `tests/bert_public_host.cc` (`software_cfu_raw`)
  so RTL (`make test-rtl`) and TFLM overlays (`make test-host`) can iterate in parallel.

The current baseline CFU commands use `funct3 = 0`:

| Command (`funct7`) | `rs1` | `rs2` | Result |
| --- | --- | --- | --- |
| 16, configure | Dot-product depth in INT8 elements, 1–4096 | Signed A offset in bits 8:0 and signed B offset in bits 17:9 | Status |
| 17, load A | Word-aligned DMA source address | 0 | Status |
| 18, load B | Word-aligned DMA source address | B bank index, 0–3 | Status |
| 19, compute | Active B bank count minus one | 0 | Status |
| 20, read sum | B bank index, 0–3 | 0 | Signed INT32 accumulator |

Status 0 indicates success and status 1 indicates a rejected command or DMA
failure. Load the active B banks first, then load each A row and compute its
sums against those banks. DMA reads whole words and the final SIMD word masks
elements beyond the configured depth.

The team runs `make test` before programming the integrated revision and
records the commit alongside the board and Vivado results. Use menu `b` for
quick latency checks, `c` for per-operator profiling, and `t` for final
validation of all five public inputs.
