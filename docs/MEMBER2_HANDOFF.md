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
