# Member 2 handoff

Wen (314551151) · BERT-Medium INT8 · Arty A7-100T · 21 December 2026

**Five public cases passed in 675,981,207 Invoke cycles (7.5109023 s at
90 MHz).** All 40 output bytes matched A5. The NPU completed 590 of 590
GEMM jobs. No job took a legacy or reference route, and no elementwise
operation fell back.

The measured firmware combined `812bb33` (including Member 3's Softmax
and Mean changes) with the local Member 2 CLS, LTO and attention ADD
changes. The controlled ADD experiment on `013df1e` saved **12.75%**
of five-case cycles. A separate unmodified `812bb33` measurement would
be needed to isolate the combined Member 2 gain on that revision.

## Final board results

Menu `t` measures five calls to `interpreter.Invoke()`. All three runs
used the 90 MHz configuration. The first two columns of cycles are the
A10 pair on `013df1e`. The last column of cycles includes the later Mean,
CLS and LTO changes. Each case passed the golden tolerance of 0.000100.
The two FP32 words matched across all three builds and the A5 baseline.

| Case | A10 OFF | A10 ON | Integrated | Output 0 | Output 1 |
| --- | ---: | ---: | ---: | --- | --- |
| 0 | 179,492,053 | 156,594,057 | 135,126,041 | `3d9cfc4a` | `3e515062` |
| 1 | 179,448,997 | 156,526,272 | 135,092,951 | `3dcf91d9` | `3e3effc0` |
| 2 | 179,501,041 | 156,608,031 | 135,169,162 | `3c8b8aec` | `3dc51aa1` |
| 3 | 179,542,370 | 156,672,598 | 135,230,117 | `3dc19d8e` | `3e5ca6df` |
| 4 | 179,714,532 | 156,850,102 | 135,362,936 | `3cfb2d43` | `3e23f66f` |
| **Total** | **897,698,993** | **783,251,060** | **675,981,207** | | |

The integrated build averaged 1.50218 s per input. UART displayed
7,510 ms for the sum. The separate case 0 benchmark (`b`) measured
135,125,529 cycles and the profile (`c`) measured 135,764,787 cycles.
Neither is included in the five-case totals.

### Expected counters per inference

| Counter | A5 at 90 MHz | Final defaults at 90 MHz |
| --- | --- | --- |
| Q/K matched / filled / skipped | 8 / 6 / 48 | 8 / 6 / 48 |
| Nodes restricted to the CLS row | 0 | 25 |
| FC / BMM / successful RUN30 | 38 / 80 / 118 | 38 / 80 / 118 |
| GEMM shape counts in driver order | `20 8 8 1 1 16 64` | `19 7 7 2 1 16 64 1 1 0` |
| ADD / MUL / SUB / SQDIFF | 67 / 54 / 18 / 17 | 51 / 54 / 18 / 17 |
| ADD pairs skipped / same buffer / copies | 0 / 0 / 0 | 8 / 8 / 0 |

The final run reported 118 eligible, attempted and successful jobs per
sample. Across five samples this gives 190 FC and 400 BMM jobs. Each
of the 10 BMM operator calls submitted eight jobs. Configuration failures,
run failures, legacy routes, reference routes and elementwise fallbacks
were zero for every sample. CBO counters showed 696,390 skipped weight
lines and 3,931 skipped bias lines per sample. Other builds reported
3,933 bias lines, so compare counters within the same build.

### Case 0 operator profile

| Operator | Integrated calls | A10 OFF | A10 ON | Integrated cycles |
| --- | ---: | ---: | ---: | ---: |
| FC | 38 | 32,859,836 | 32,896,206 | 30,479,831 |
| Softmax | 8 | 20,002,122 | 20,259,318 | 20,306,219 |
| ADD | 51 | 45,252,960 | 20,612,123 | 18,259,421 |
| MUL | 54 | 20,512,001 | 20,520,635 | 18,013,586 |
| BMM | 10 | 12,468,092 | 12,471,092 | 12,250,851 |
| Mean | 34 | 20,135,558 | 19,850,027 | 6,839,019 |
| Reshape | 21 | 6,624,715 | 6,634,318 | 6,657,307 |
| Transpose | 20 | 6,466,590 | 6,475,519 | 6,499,691 |
| **Profiled Invoke, all operators** | | **180,260,540** | **157,391,825** | **135,764,787** |

In the A10 pair, ADD calls fell from 67 to 51. ADD cycles fell by
24,640,837 and profiled Invoke cycles fell by 22,868,715. Graph checks
run outside the per-kernel timers. Other kernels also varied between runs.

## Source and hardware

| Revision | Contribution |
| --- | --- |
| `5a5f59c`, `c6023d0`, `bd5acfc` | CFU v2 driver, TFLM FC/BMM integration and board regression |
| `a7467c3` | Read-only model cache maintenance |
| `f80e0c8` | Quantization-aware Q/K skip (A5) |
| `da879ff` | Local integration of PR #8 main (`ff016fe`) and `f80e0c8` |
| `exp/member2-cls-only` working tree based on `da879ff` | Guarded CLS execution (A7), extended GEMM shape support, firmware LTO (A9) and tests |
| `013df1e` + A10 experiment | Member 3 Softmax plus an isolated OFF/ON comparison of Member 2 attention ADD skip |
| `feat/member2-final-integration` working tree on `812bb33` | Member 3 Mean changes plus A7, A9 and A10 |

Member 1 provided the 128 KiB A-Buffer and 90 MHz hardware. Member 2
used the existing CFU interface and original model. The A5 integration
tree was `f9818773251a25a23d563c5b6f42a08452e6b6ee`. The final firmware
included additional uncommitted software changes. Keep its build log,
source diff, both new host tests and UART transcript together when reviewing it.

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
Transpose, one QKᵀ BMM and one MUL invocation. A10 independently checks the two ADDs.
Softmax, V processing and PV BMM still run. Each QKᵀ BMM submits eight
head-specific jobs, so **48 skipped operator calls remove 60 GEMM jobs**
per inference, comprising 12 FC and 48 BMM jobs.

## Attention ADD dynamic skip (A10)

At the first ADD of a MUL → ADD → ADD → Softmax chain, the graph
executor checks operator registrations, shapes, dependencies, exclusive
use and absence of fused activation. It checks the live 125-byte mask
and the model scalar against their respective INT8 zero points. For
each ADD, it reconstructs the quantized parameters and evaluates the
integer ADD for all 256 possible score values. Both mappings must be
identities. Any failed check leaves normal kernel execution in place.

The executor preserves the planned Softmax input. If its address differs
from the MUL output, it moves 125,000 bytes with `memmove`. All eight
pairs shared storage in each public case, so the measured run avoided
16 ADD calls and copied zero bytes per inference. This includes the
two groups where Q/K computation still ran.

## Layer 7 CLS-only execution

The final STRIDED_SLICE reads only token 0 from the last block. The
output projection, residual operations, two LayerNorm sequences and
feed-forward network up to that slice operate independently on each token.
All four Mean reductions are over the feature axis and keep dimensions.
Consequently the discarded 124 rows cannot affect the classifier on the
matched graph.

The overlay checks the supported graph at runtime, including operator and
tensor IDs, registrations, edges, shapes, constant axes, slice indices,
masks and absence of other consumers of intermediate rows. If the check
fails, the original full-row kernels run. For a match, temporary EvalTensor
dimensions restrict nodes 328–352 to row 0. The executor restores all 27
dimension pointers before node 353 and on early return. The PV BMM,
Transpose and Reshape at nodes 325–327 still process all rows.

Three FC calls change from M=125 to M=1. The output projection reuses shape
3. The two FFN calls use new shapes 7 and 8, respectively (1,2048,512)
and (1,512,2048) in M,N,K order. Shape 9 (1,64,125) is supported but
unused in this run. The job count remains 118, with less work per FC.

## Optimization decisions

Each row below compares two separate firmware builds on five public
inputs at 90 MHz. Use each row's own baseline. The percentages measure
the change in cycles for that experiment and cannot be added together.

| Experiment | Baseline cycles | Candidate cycles | Decision |
| --- | ---: | ---: | --- |
| A10 attention ADD on `013df1e` | 897,698,993 | 783,251,060 | Enable, −12.75% |
| CLS full rows → row 0 | 1,152,481,651 | 1,099,161,831 | Enable, −4.63% |
| Two Reshape views | 1,100,332,817 | 1,103,183,183 | Exclude, +0.26% |
| Remove `-fno-builtin` | 1,099,107,350 | 1,101,339,968 | Keep the flag, +0.20% |
| Enable `-flto=2` | 1,099,265,425 | 1,094,520,397 | Enable, −0.43% |
| Disable GEMM diagnostics | 1,094,562,766 | 1,093,207,110 | Keep diagnostics on, −0.12% with them off |

A second full-row CLS run took 1,152,678,228 cycles. Turning off diagnostics
saved 15.06 ms across five samples but removed GEMM route and failure
counters. The final default build retains those checks. The earlier PV
single-row experiments also increased total cycles and are excluded.

### Earlier measurements at 80 MHz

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

The original A5 integration at 90 MHz used 10.51% fewer cycles than the
1,282,394,510 cycles reported for PR #8. These were separate runs. The
default A5 time fell from 14.334 s at 80 MHz to 12.751 s at 90 MHz.
The earlier CLS + LTO build measured 1,094,520,065 cycles at 90 MHz,
before the later Softmax, Mean and attention ADD changes.

## Reproduction and acceptance

Run from the repository root on Linux or WSL. The commands below cover the
regressions used across development. The combined test was run after
applying A10 to the integration tree.

```bash
(
  set -eo pipefail
  export PYTHONDONTWRITEBYTECODE=1
  make test-transpose-mean test-softmax
  make test-cfu-v2-encoding test-gemm-v2 test-fc-v2 test-bmm-v2
  make test-elemwise test-add test-public-v2
  bash tests/run_bert_gemm_v2_cbo_test.sh
  python3 tests/run_bert_attention_qk_test.py
  python3 tests/run_bert_cls_test.py
  python3 tests/run_bert_attention_add_test.py
)
```

The FC and BMM negative tests intentionally exercise fallback. The
standard public host test uses the 178-job baseline. The Q/K comparison
verified 20,000,000 intermediate bytes and 40 output bytes across five
cases and reduced jobs from 178 to 118. The [CLS test](../tests/run_bert_cls_test.py)
also compared 25 first rows, the slice and eight final bytes per case,
checked that the remaining rows were untouched and verified dimension
restoration. Public cases alone cover only the five provided inputs.

The [combined test](../tests/run_bert_attention_add_test.py) compares
the full graph, Q/K skip alone and Q/K + CLS + ADD skip. It checks
the virtual first ADD against the original output and reads the actual
second ADD destination before Softmax. It also checks a modified mask
on a private copy. Expected results include 25 CLS nodes, eight skipped
pairs, zero copies, 51 ADD calls and 118 GEMM jobs per input.

### Build and run

In [Platform/sw/Makefile](../Platform/sw/Makefile), `BERT_CLS_ONLY` and
`BERT_LTO` default to 1 for the basename `bert_medium_int8.tflite` and 0
otherwise. `BERT_ATTENTION_ADD_SKIP` defaults on for that model when
`BERT_ATTENTION_QK_SKIP=1`. Set `BERT_ATTENTION_ADD_SKIP=0` to measure
the same build without A10. A10 uses the A5 graph helpers. The measured build used
`-O3 -fno-builtin -flto=2` at compilation and linking, with
`BERT_GEMM_V2_SKIP_MODEL_CLEAN`, `BERT_ATTENTION_QK_SKIP` and
`BERT_GEMM_V2_DIAGNOSTICS` all enabled. The tensor arena was 8,000,000 bytes.

The standard platform workflow remains `make prog` followed by `make run`.
For a separate measurement on an already programmed 90 MHz board, set
`PLATFORM_SERIAL_PORT` to the board UART and use a fresh output directory.
The following commands preserve the exact binary used for upload.

```bash
(
  set -eo pipefail
  mkdir -p Platform/build
  build=$(mktemp -d "$PWD/Platform/build/member2-final.XXXXXX")
  echo "$build"
  make -C Platform -j4 sw_build BUILD_DIR="$build" 2>&1 | tee "$build/build.log"
  export FW="$build/sw/main.bin"
  sha256sum "$FW" "$build/sw/main.elf" Platform/sw/models/bert_medium_int8.tflite \
    | tee "$build/artifacts.sha256"
  cat "$build/sw/row_writeback.flags"
  cd Platform
  script -qefc 'python3 -u sw/upload.py "$FW"' "$build/terminal.log"
)
```

Run `b`, `t`, then `c`. Wait for the menu after the profile before exiting.
Check for all five status lines, the five output pairs and the summary
inside `t`. Compare the sum of the five individual cycle counts with the
summary. Exclude the two separate case 0 runs from both job and cycle totals.

## Evidence and limitations

Vivado 2024.1 met the 90 MHz timing constraints (WNS +0.070 ns, WHS
+0.009 ns). The build log included BD 41-2383 on the MMIO reset logic.
The separate `test-elemwise-rtl` invalid-offset check failed locally under
Verilator 4.038. A temporary testbench with `dut.eval()` before `Tick()`
passed 31,392 outputs. Member 1 reported a pass under Verilator 5.x.
This RTL test is outside the host checks above.

| Recorded artifact | SHA-256 |
| --- | --- |
| Integrated 90 MHz firmware | `cf099ea0853edbd4f08f394dafc6a4badfb771a75488aa0e3f9db5d5216937b1` |
| Integrated MicroGraph overlay | `6051b2fe83aef561a5ca03b0e0518baf31232577539ce5bf69a7a64d0bffd407` |
| A10 OFF firmware | `ae32a85bee27c798654c3c3424005d2ab58c54860168ceab304e686addb2231b` |
| A10 ON firmware | `f7bd73233b40ed4cc93bd07a73fbe431b86ae6e7e8cc403bb894ede9de8397fc` |
| Original INT8 model | `8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a` |
| 90 MHz bitstream | `2f929dc4ce790697f35943368b5f374b968d948b43d02aa9be612f0e307691b1` |
| 90 MHz G2/G3 firmware | `7a406e3bbce7a14aa4853e6520707d8d81db229a8dc5303a35cf419148bf0cde` |
| Earlier 90 MHz A5 build | `bb88fe63678cbf3bd5f446f9524839ae65198e516409ea108946a3a0d6df1cae` |
| 80 MHz default A5 firmware | `207eccfa591cf00dbeb91e1318ad2fe7b5125344f8c467ff1e89ba7e8b53c374` |
| Earlier 90 MHz CLS + LTO firmware | `8175ba860a986589977cf18bf6930364d36062fa535c799f3643959e4c345bea` |
| A7 MicroGraph overlay | `679f73503730a7ed05374a6061a8ec9d3533b28574d50c8932c3aba0fac3f227` |

The 12.751 s A5 result is documented by a terminal extract. Its original
log ended before the five-case results. The listed firmware hashes come
from build records. UART does not independently attest the loaded binary,
bitstream or Git tree. Build paths can affect firmware strings and hashes.
Record each rebuild's own hashes with its console transcript.
