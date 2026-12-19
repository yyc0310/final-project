# Member 2 handoff

Wen (314551151) · BERT-Medium INT8 · Arty A7-100T · 19 December 2026

Member 2 integrated the CFU v2 software driver into FullyConnected (FC)
and BatchMatMul (BMM), then reduced cache maintenance and bypassed redundant
attention work. The 90 MHz integration passed **5/5 public cases in
1,147,606,260 Invoke cycles (12.751 s)**. All ten FP32 output words matched
the 80 MHz A5 build. All 590 requested GEMM jobs completed without fallback.

## Integration status

| Revision | Contents |
| --- | --- |
| `5a5f59c`, `c6023d0`, `bd5acfc` | CFU v2 driver, TFLM FC/BMM integration and board regression, already in the main baseline |
| `a7467c3` | Read-only model cache-clean optimization |
| `f80e0c8` | Quantization-aware attention Q/K skip (A5), on top of the cache optimization |
| `da879ff` | Local merge of PR #8 main (`ff016fe`) and Member 2 (`f80e0c8`) used for 90 MHz BERT validation |

For the 90 MHz configuration, combine `main` at `ff016fe` with
`feat/member2-final-sprint` at `f80e0c8`. The local merge ID is a test
reference. The two optimization commits are separate from PR #8.
Member 1 supplied the 128 KiB A-Buffer and 90 MHz hardware. Member 2's
changes use the existing CFU interface and the original model.

## CFU v2 driver and TFLM integration

[bert_cfu_v2.h](../Platform/sw/app/bert_cfu_v2.h) implements the command
interface. [bert_gemm_v2.h](../Platform/sw/app/bert_gemm_v2.h) handles GEMM
validation, cache maintenance, command execution and status reporting.
[bert_matmul.h](../Platform/sw/app/bert_matmul.h) connects the FC and BMM
overlays to the driver. Check `V2 routes` for v2 execution. The separate
`NPU writeback matrices` line can show zero even when v2 succeeds.

The 90 MHz [board regression](../tests/bert_gemm_v2_board.cc) passed
**15 G2 GEMM jobs and 13 G3 cache-coherence jobs**. All 28 output hashes
matched their references. Output, guard, padding, source and bias mismatch
counts were zero. This standalone test runs separately from BERT.

## Read-only model cache maintenance

The driver assumes the embedded model remains immutable in DDR after upload.
It validates `g_model` and `g_model_len` against `_srodata` and `_erodata`.
For FC weights and optional bias, it independently checks whether every
32-byte cache line touched by the operand lies fully inside the model.
Missing symbols, invalid bounds or a partial boundary line retain the normal
clean for that operand. Mutable inputs, BMM and output invalidation retain
their existing maintenance.

At 80 MHz with Q/K skipping absent, FC fell from 50,692,526 to 41,912,045
cycles across 50 calls on case 0 (menu `c`), **17.32% fewer cycles**.
The driver skipped 794,706 weight and 4,713 bias clean requests per inference.
These counters count requests, including repeated addresses.

## Quantization-aware attention Q/K skip

The [MicroGraph overlay](../Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc)
checks graph dependencies, exclusive consumers, tensor shapes and scalar
quantization. It evaluates the quantized score MUL for every possible INT8
input. Only a constant result permits the executor to fill the MUL output
at its original lifetime and bypass its Q/K computation. Other groups run
normally. The decision uses the graph and arithmetic, independent of the
public input values.

Six of eight groups qualified. Each bypassed two FC, two Reshape, two
Transpose, one QKᵀ BMM and one MUL invocation. Both ADDs, Softmax, the V
path, PV BMM and CLS processing still run. Each QKᵀ BMM submits eight
head-specific jobs, so **48 skipped operator calls remove 60 GEMM jobs**
per inference, comprising 12 FC and 48 BMM jobs.

## Board measurements

### Individual changes at 80 MHz

Each row compares a separate OFF/ON firmware pair on five public inputs
(menu `t`). Both variants in each pair passed all five golden checks.

| Change | OFF cycles | ON cycles | Reduction |
| --- | ---: | ---: | ---: |
| Read-only cache optimization on the `be88625` baseline | 1,307,625,445 | 1,254,879,616 | **4.03%** |
| Q/K skip with cache optimization enabled in both builds | 1,254,955,612 | 1,146,649,764 | **8.63%** |

The board was disconnected between cache runs. Both reported 80 MHz, but
the ON transcript does not independently establish the reloaded bitstream.
The experimental Q/K pair matched all 40 final output bytes. The separately
rebuilt default A5 firmware took 1,146,682,304 cycles at 80 MHz.

### Integrated build at 90 MHz

| Public case | Invoke cycles | FP32 words shared with default A5 at 80 MHz |
| --- | ---: | --- |
| 0 | 229,453,633 | `3d9cfc4a 3e515062` |
| 1 | 229,398,226 | `3dcf91d9 3e3effc0` |
| 2 | 229,472,601 | `3c8b8aec 3dc51aa1` |
| 3 | 229,542,079 | `3dc19d8e 3e5ca6df` |
| 4 | 229,739,721 | `3cfb2d43 3e23f66f` |
| **Total** | **1,147,606,260** | **40/40 bytes matched** |

The golden tolerance was 0.000100. Bitwise equality compares the firmware
outputs to each other. Times below are calculated from cycles and clock rate.

| Five-case comparison | Reference | Integrated result | Change |
| --- | ---: | ---: | --- |
| PR #8 reported 90 MHz result | 1,282,394,510 cycles | 1,147,606,260 cycles | **10.51% fewer cycles** |
| Default A5 at 80 MHz | 14.334 s | 12.751 s | **11.04% less time** |

The PR #8 comparison uses separate board runs. A matched 90 MHz OFF/ON
pair would be needed to isolate the software contribution. Relative to
80 MHz A5, cycles rose 0.08% while elapsed time fell.

| Case 0 profile, menu `c` | Calls | 80 MHz A5 cycles | 90 MHz integrated cycles |
| --- | ---: | ---: | ---: |
| Softmax | 8 | 70,012,159 | 70,329,298 |
| ADD | 67 | 43,655,136 | 45,228,234 |
| FC | 38 | 36,507,398 | 32,854,580 |
| MUL | 54 | 19,762,139 | 20,503,394 |
| Mean | 34 | 19,675,994 | 19,844,933 |
| BMM | 10 | 12,239,923 | 12,466,700 |
| **Profiled Invoke, all operators** | | **229,947,982** | **230,147,122** |

## Reproduction and acceptance

Run from the integrated repository root on Linux or WSL. Both optimization
flags default to 1 in [Platform/sw/Makefile](../Platform/sw/Makefile).
Set either to 0 to disable that feature. Use a fresh build directory per
configuration and a matching 90 MHz bitstream.

```bash
(
  set -e
  make test-public-v2
  bash tests/run_bert_gemm_v2_cbo_test.sh
  python3 tests/run_bert_attention_qk_test.py
  mkdir -p Platform/build
  build=$(mktemp -d "$PWD/Platform/build/member2-build.XXXXXX")
  args=(BUILD_DIR="$build" BERT_GEMM_V2_DIAGNOSTICS=1
        BERT_GEMM_V2_SKIP_MODEL_CLEAN=1 BERT_ATTENTION_QK_SKIP=1)
  make -C Platform/sw prepare-src "${args[@]}"
  make -C Platform/sw -j4 all "${args[@]}"
  sha256sum "$build/main.bin"
  python3 -u Platform/sw/upload.py "$build/main.bin"
)
```

The cache suite covers eight configurations. The paired host test compares
20,000,000 intermediate bytes and 40 output bytes across five cases.
The standard host baseline expects 178 jobs. In the paired test, check
`QK_PAIR` for the optimized count.

On the board, run `b`, `t`, then `c`. Use only `t` for the five-case total.
Check each sample against the output table and these per-inference counters.

| UART field | Q/K OFF, cache ON | Q/K ON, cache ON |
| --- | --- | --- |
| Matched / filled / skipped | 0 / 0 / 0 | 8 / 6 / 48 |
| FC / BMM / successful RUN30 | 50 / 128 / 178 | 38 / 80 / 118 |
| Shape counts | 32 8 8 1 1 64 64 | 20 8 8 1 1 16 64 |
| Skipped weight / bias cleans | 794,706 / 4,713 | 696,390 / 3,931 |
| ADD / MUL / SUB / SQDIFF | 67 / 60 / 18 / 17 | 67 / 54 / 18 / 17 |

Require zero configuration failures, run failures, legacy routes, reference
routes and elementwise fallbacks. The OFF column comes from the 80 MHz pair.

### Validation notes and artifact identity

The 90 MHz build met timing (WNS +0.070 ns, WHS +0.009 ns). Vivado 2024.1
reported BD 41-2383 on the MMIO reset logic. With Verilator 4.038, the
unmodified `test-elemwise-rtl` failed the invalid-offset assertion. A temporary
testbench with `dut.eval()` before `Tick()` passed 31,392 outputs. The
original regression remains unresolved.

| Recorded artifact | SHA-256 |
| --- | --- |
| Original INT8 model | `8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a` |
| 90 MHz bitstream | `2f929dc4ce790697f35943368b5f374b968d948b43d02aa9be612f0e307691b1` |
| 90 MHz G2/G3 firmware | `7a406e3bbce7a14aa4853e6520707d8d81db229a8dc5303a35cf419148bf0cde` |
| 90 MHz BERT firmware | `bb88fe63678cbf3bd5f446f9524839ae65198e516409ea108946a3a0d6df1cae` |
| 80 MHz default A5 firmware | `207eccfa591cf00dbeb91e1318ad2fe7b5125344f8c467ff1e89ba7e8b53c374` |

Build paths can appear in firmware strings and change the binary hash.
Record the actual hash for each rebuild alongside its UART results.
