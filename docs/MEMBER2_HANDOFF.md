## Cache maintenance for read-only FullyConnected weights and bias

Member 2 (314551151) updated the CFU v2 GEMM driver to skip redundant cache
cleans for FullyConnected (FC) weights and bias stored in the embedded model.
On the Arty A7 at 80 MHz, the five public cases took **4.03% fewer inference
cycles** with the optimization enabled. Both builds passed all five golden
checks. The change requires no RTL, CFU command, or model changes.

### When the driver skips a clean

The uploader writes the model to DDR before inference. The optimization
assumes those bytes remain read-only while the NPU uses them. In
`Platform/sw/app/bert_gemm_v2.h`, the driver validates `g_model` and
`g_model_len` against the linker bounds `_srodata` and `_erodata`.
It checks the weight matrix B and the optional bias independently. For each
operand, every 32-byte cache line touched by the operand, including both
edge lines, must lie entirely inside the model.

If the symbols are missing, the length is invalid, or a line crosses a model
boundary, the driver keeps the original clean operation for the affected
operand. BatchMatMul (BMM), activation input A, and output C retain their
existing cache maintenance. The driver still invalidates C after a successful
run or a run that may have partially written the output.

### Verification

| Evidence | Result |
| --- | --- |
| `bash tests/run_bert_gemm_v2_cbo_test.sh` | All eight configurations passed. They cover OFF, ON, disabled diagnostics, missing model or length, negative or zero length, and a model outside the read-only section. |
| `tests/bert_gemm_v2_cbo_test.cc` | The mock checks cache operations, CFU command order, boundary lines, independent weight and bias decisions, and error handling. |
| Host NPU command model | All five public cases passed in each of four modes — fused, row writeback, FC v2 with legacy BMM, and full v2. The dedicated regression explicitly enables the skip path. |
| Arty A7, menu `t` | Both builds passed 5/5 at tolerance 0.000100. Each completed 890 CFU v2 jobs across five cases, with no configuration failures, run failures, legacy routes, or reference routes. |

### Arty A7 firmware comparison

Both firmware builds used the Member 2 working tree based on `be88625`
and the same 42,311,176-byte `bert_medium_int8.tflite` model. The build
setting `BERT_GEMM_V2_SKIP_MODEL_CLEAN` selected the original clean policy
(OFF, `0`) or the read-only optimization (ON, `1`). Diagnostics were enabled
in both builds. The hardware build used Vivado 2024.1 and met post-route
timing with WNS +0.042 ns, WHS +0.010 ns, and WPWS +0.206 ns.

| Public case, menu `t` | OFF cycles | ON cycles |
| --- | ---: | ---: |
| 0 | 261,480,951 | 250,932,155 |
| 1 | 261,411,672 | 250,875,189 |
| 2 | 261,457,950 | 250,881,638 |
| 3 | 261,513,275 | 250,917,271 |
| 4 | 261,761,597 | 251,273,363 |
| **Total** | **1,307,625,445** | **1,254,879,616** |

The five-case run saved **52,745,829 cycles**, or **131.86 ms per case**
on average at 80 MHz. The separate case 0 benchmark and operator profile
are excluded from this total.

| Public case 0 measurement | OFF cycles | ON cycles | Reduction |
| --- | ---: | ---: | ---: |
| Unprofiled inference, menu `b` | 261,482,949 | 250,928,028 | **4.04%** |
| FullyConnected, 50 calls, menu `c` | 50,692,526 | 41,912,045 | **17.32%** |
| BatchMatMul, 16 calls, menu `c` | 17,433,420 | 17,432,275 | 0.01% |

Each inference completed 50 FC and 128 BMM jobs. The BMM profile counts
operator calls, each of which can submit multiple jobs. With the switch ON,
the driver skipped **799,419 cache-line clean requests per inference** —
794,706 for weights and 4,713 for bias. Both counters were zero with the
switch OFF. The counters measure skipped requests. They do not measure
unique addresses or DDR traffic.

These results cover one OFF/ON pair. The board was disconnected between
runs. Both UART logs report 80 MHz, but the ON log does not independently
identify the reloaded bitstream. Mean also fell from 25,475,755 to 23,637,244
cycles in the case 0 profile. The patch leaves Mean unchanged, so the
cause of that difference remains unverified.

### Reproducing the comparison

From the repository root with the CBO changes applied, use separate build
directories for the two firmware variants.

```bash
(
  set -e
  bash tests/run_bert_gemm_v2_cbo_test.sh
  for mode in 0 1; do
    name=off
    if [ "$mode" = 1 ]; then name=on; fi
    build="$PWD/Platform/build/member2-cbo-$name"
    args=(BUILD_DIR="$build" BERT_GEMM_V2_DIAGNOSTICS=1
          BERT_GEMM_V2_SKIP_MODEL_CLEAN="$mode")
    make -C Platform/sw prepare-src "${args[@]}"
    make -C Platform/sw -j4 all "${args[@]}"
    sha256sum "$build/main.bin"
  done
)
```

Use the same verified 80 MHz bitstream for both runs. Upload each
`main.bin` with `Platform/sw/upload.py` and run `b`, `t`, then `c` in that
order. Save both UART logs and the programming record. Check the
`V2 CBO` line printed by `Platform/sw/app/tflm_runner.cc` for each sample.
Compare the five-case totals from `t` and the FC profile from `c` separately.

| Recorded artifact | SHA-256 |
| --- | --- |
| 80 MHz bitstream built from `be88625` | `2f717f605265a25df53de5260bade0ce358898be631a5235e5880a957a16c8a1` |
| OFF firmware, `member2-cbo-off/main.bin` | `a46c39005a5cc963c350fa0d3fd90e29300e39e002145f52ffe5618fd688ab09` |
| ON firmware, `member2-cbo-on/main.bin` | `30882e0ea31f0dcbd4957ab87e73d10c4e0a7b2035b3290e8c393fd6b9616b84` |

# Member 2 · A5 dynamic Q/K skip on Arty A7

19 December 2026 · 80 MHz · experimental firmware pair built from `a7467c3`

Both builds passed all five public cases. The ten FP32 output words matched bit for bit between OFF and ON. Total Invoke cycles fell by **8.63%** from 1,254,955,612 to 1,146,649,764, a **1.094× speedup**. This comparison covers one OFF/ON pair with model cache-clean skipping enabled in both builds.

## What runs

The firmware checks graph edges, exclusive consumers, tensor shapes and scalar quantization at runtime. It evaluates the quantized score MUL over all 256 INT8 input values. When every result is identical, the TFLM graph executor bypasses two FC, two Reshape, two Transpose, one QKᵀ BatchMatMul and one MUL invocation. It fills the MUL output at its original lifetime. The measured model had six qualifying groups out of eight. The other two executed normally. Both ADDs, Softmax, the V path, PV BatchMatMul and CLS processing were retained.

## Five public inputs · menu `t`

Both firmware variants used the unmodified model and a golden tolerance of 0.000100. The two hex words per row are common to both runs. Bitwise equality here compares the two firmware outputs. Golden checks use the specified tolerance.

| Case | OFF cycles | ON cycles | Reduction | Output words in both runs |
| --- | ---: | ---: | ---: | --- |
| 0 | 250,919,984 | 229,263,499 | 8.63% | `3d9cfc4a 3e515062` |
| 1 | 250,888,958 | 229,213,411 | 8.64% | `3dcf91d9 3e3effc0` |
| 2 | 250,876,524 | 229,284,658 | 8.61% | `3c8b8aec 3dc51aa1` |
| 3 | 250,919,052 | 229,347,239 | 8.60% | `3dc19d8e 3e5ca6df` |
| 4 | 251,351,094 | 229,540,957 | 8.68% | `3cfb2d43 3e23f66f` |
| **Total** | **1,254,955,612** | **1,146,649,764** | **8.63%** | **40 bytes matched** |

At 80 MHz this saves 1.3538 s across five samples, or 270.8 ms per sample on average. The separate unprofiled case 0 benchmark (menu `b`) fell from 250,919,823 to 229,264,105 cycles, also 8.63%.

## Per-inference diagnostics

| Counter | OFF | ON |
| --- | ---: | ---: |
| Q/K matched / filled / bypassed nodes | 0 / 0 / 0 | 8 / 6 / 48 |
| FC / BMM jobs | 50 / 128 | 38 / 80 |
| Successful jobs / RUN30 | 178 / 178 | 118 / 118 |
| Config errors / run errors / legacy / reference | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Shape counts in driver order | 32 8 8 1 1 64 64 | 20 8 8 1 1 16 64 |
| Elementwise ADD / MUL / SUB / SQDIFF / fallback | 67 / 60 / 18 / 17 / 0 | 67 / 54 / 18 / 17 / 0 |
| Skipped B / bias cache-line clean requests | 794,706 / 4,713 | 696,390 / 3,931 |

Each omitted QKᵀ BatchMatMul call accounts for eight head-specific jobs. Six groups therefore remove 48 BMM jobs plus 12 FC jobs per inference. The 33.71% job reduction and the 8.63% Invoke cycle reduction measure different quantities.

## Case 0 operator profile · menu `c`

Positive savings indicate fewer cycles with the optimization. The first five rows cover the operators with reduced call counts.

| Operator | Calls OFF → ON | OFF cycles | ON cycles | Cycles saved | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| FULLY_CONNECTED | 50 → 38 | 41,919,899 | 36,513,622 | +5,406,277 | +12.90% |
| BATCH_MATMUL | 16 → 10 | 17,429,405 | 12,236,368 | +5,193,037 | +29.79% |
| RESHAPE | 33 → 21 | 10,279,478 | 6,374,933 | +3,904,545 | +37.98% |
| TRANSPOSE | 32 → 20 | 9,968,028 | 6,229,586 | +3,738,442 | +37.50% |
| MUL | 60 → 54 | 23,746,408 | 19,754,623 | +3,991,785 | +16.81% |
| ADD | 67 → 67 | 43,262,753 | 43,659,300 | -396,547 | -0.92% |
| MEAN | 34 → 34 | 23,554,200 | 19,675,907 | +3,878,293 | +16.47% |
| SOFTMAX | 8 → 8 | 70,070,893 | 70,013,218 | +57,675 | +0.08% |
| SUB | 18 → 18 | 3,858,039 | 3,874,902 | -16,863 | -0.44% |
| SQUARED_DIFFERENCE | 17 → 17 | 4,490,629 | 4,499,763 | -9,134 | -0.20% |
| RSQRT | 17 → 17 | 1,729,753 | 1,739,914 | -10,161 | -0.59% |
| TANH | 1 → 1 | 433,824 | 434,074 | -250 | -0.06% |
| GATHER | 1 → 1 | 212,517 | 213,239 | -722 | -0.34% |
| QUANTIZE | 1 → 1 | 48,009 | 48,153 | -144 | -0.30% |
| STRIDED_SLICE | 1 → 1 | 9,902 | 9,493 | +409 | +4.13% |
| CAST | 1 → 1 | 9,256 | 9,356 | -100 | -1.08% |
| DEQUANTIZE | 1 → 1 | 5,695 | 5,907 | -212 | -3.72% |

| Profile accounting | OFF cycles | ON cycles |
| --- | ---: | ---: |
| Profiled Invoke | 251,708,919 | 229,935,072 |
| Sum of the 17 operator entries | 251,028,688 | 225,292,358 |
| Invoke minus operator sum | 680,231 | 4,642,714 |

The five operators with fewer calls saved 22,234,086 cycles combined. MEAN also fell by 3,878,293 cycles with 34 calls in each run. Its implementation was unchanged. The cause of this difference is unverified.

The difference outside the operator entries increased by 3,962,483 cycles. The dynamic checks and fills execute inside Invoke before the operator profiler starts. The residual also includes graph dispatch and profiler overhead. Direct measurement would be needed to isolate the checks and fills. Use the unprofiled five-case total as the primary performance result.

## Reproduction and scope

The isolated build directory was `/home/wen/AAML/member2-a5-i4extgr2`. It contains `manifest.json` and the two firmware images under `Platform/build/a5-{off,on}/main.bin`. Both builds used `BERT_GEMM_V2_SKIP_MODEL_CLEAN=1` and `BERT_GEMM_V2_DIAGNOSTICS=1`. The comparison switch was `BERT_ATTENTION_QK_SKIP=0/1`. The base commit alone does not include the A5 overlay.

| Artifact | SHA-256 from the build and programming records |
| --- | --- |
| Model | `8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a` |
| 80 MHz bitstream, hardware base `be88625` | `2f717f605265a25df53de5260bade0ce358898be631a5235e5880a957a16c8a1` |
| OFF firmware | `2ce0c2f6372edb041ec8c7970a1c2fc83966325a8c2478b6dd61f1e76718c123` |
| ON firmware | `1060b887daa60df089f9d59532607636da4f53bf07a77fd51325ec9b72ab341a` |

Evidence comes from the supplied A5 build output, Vivado programming transcript and UART transcripts for `b`, `t`, `c` in that order, OFF then ON. The UART output reports the clock and runtime counters. It does not independently attest the loaded bitstream hash. The board comparison covers the final outputs of the five public inputs. The separate A4 host comparison covered 20,000,000 intermediate bytes and 40 final output bytes.

**Recommendation.** Integrate behind a switch and keep both regression paths. Preserve the original 178-job expectation for OFF. Verify 118 jobs on this model for ON. Repeat the A/B on the team integration revision before quoting this result for that revision.
