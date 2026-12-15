# Member 3 handoff

Member 3 (314264019) implemented quantized NPU post-processing and AXI
writeback, and optimized the INT8 Softmax kernel. Both contributions are
present in the integration baseline `4384257`.

## Quantized post-processing and AXI writeback

The post-processing pipeline accepts INT32 accumulators, adds bias where
applicable, and applies TFLM double-rounding requantization, output zero-point
adjustment and INT8 activation clamping. The writeback path buffers and packs
the resulting bytes into 32-bit AXI writes, uses byte strobes for partial words,
splits bursts at 4 KiB boundaries, and reports completion or a write response
error. The v0.6 integration retains grouped and staged row writeback. The
integrated CFU v2 path reuses the quantized post-processing and AXI writer.

| Evidence | Result |
| --- | --- |
| `make test-postprocess` | 17,177 reference comparisons against TFLM arithmetic, with backpressure and reset checks |
| `make test-writeback` and `make test-rtl` | 219 standalone AXI writeback cases. Integrated checks compare DDR output against the reference and cover a 4 KiB split and error recovery. |
| 65 MHz Arty A7 writeback smoke test | CPU read back the expected bytes `1, 4, -10, 104` across a 4 KiB boundary. The test checked neighboring bytes and raw CFU results. Post-route WNS was +0.212 ns and WHS was +0.009 ns for this build. |
| 65 MHz v0.6 grouped versus row writeback | Both modes passed five public golden cases with 178 hardware writebacks and zero fallbacks per case. Total inference cycles fell from 16,939,975,528 to 16,723,288,748, a 1.279% reduction. |

See the [accelerator verification](../README.md#accelerator) and the
[writeback smoke test](../README.md#arty-a7-writeback-smoke-test) for source
details and commands.

## INT8 Softmax

The lookup-table kernel matched the TFLM reference element for element in 366
operator comparisons. It also passed all five public golden cases on the host
and on the Arty A7. The [controlled Softmax A/B](../README.md#softmax-board-benchmark)
compared reference firmware `6e01ac7` and lookup-table firmware `56bc699`
on the same 65 MHz Arty A7 bitstream and public case 0. Both runs passed the
golden check.

| Case 0 measurement | Reference cycles | Lookup-table cycles | Reduction |
| --- | ---: | ---: | ---: |
| Softmax operator, 8 calls, menu `c` | 945,352,625 | 75,453,363 | **92.02%** |
| Unprofiled end-to-end inference, menu `b` | 5,007,664,450 | 4,134,230,557 | **17.44%** |

The five-case lookup-table run was a correctness check and took
20,676,514,057 cycles. The 17.44% end-to-end reduction is the matched case-0
measurement.

## Team integration benchmarks

| Comparison | Baseline | Candidate | Result |
| --- | --- | --- | --- |
| Legacy versus full CFU v2, same 65 MHz bitstream and five public inputs | 16,781,588,420 cycles (258.178 s) | 13,084,264,308 cycles (201.296 s) | **22.03% fewer cycles** |
| 65 MHz integration `4384257` versus 80 MHz timing and D-Cache build `e00fb19` | 13,084,264,308 cycles (201.296 s) | 12,786,734,032 cycles (159.834 s) | **20.60% lower elapsed time** |

The first comparison measures the team integration's v2 driver and hardware
route against Legacy. The second measures the combined timing, D-Cache and
clock changes. Both ran all five public golden cases. The full v2 route
completed 890 offloads with zero fallback at both frequencies. The 80 MHz
board report also records 15 GEMM and 13 cache-coherence tests passing.

See [the matched 65 MHz integration benchmark](https://github.com/yyc0310/final-project/blob/4384257be7bcf519dcd913d772935254962f0e38/README.md#cfu-v2-integration-board-validation)
and [the 80 MHz review and handoff](https://github.com/yyc0310/final-project/pull/2).

## Additional contribution on the 80 MHz integration baseline

The Arty A7 A/B used `9a4adf1` for the baseline and the Add, Transpose, and
Mean overlays from `2c3b7b2` and `ea0b9df` for the candidate. Both used the
same rebuilt 80 MHz bitstream, model, CFU v2 driver, and compiler flags. The
bitstream met post-route timing with WNS +0.162 ns and WHS +0.013 ns.
The candidate passed 384 INT8 Add reference comparisons, 24 Transpose and
Mean reference comparisons, and all five public cases on the host.

| Case 0 operator profile | Calls | Baseline cycles | Optimized cycles | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Add | 67 | 834,830,329 | 337,379,595 | 59.59% |
| Transpose | 32 | 25,316,745 | 9,978,970 | 60.58% |
| Mean | 34 | 407,478,845 | 19,738,600 | 95.16% |

| Public case | Baseline Invoke cycles | Optimized Invoke cycles |
| --- | ---: | ---: |
| 0 | 2,559,919,238 | 1,656,233,084 |
| 1 | 2,560,348,036 | 1,656,866,392 |
| 2 | 2,558,919,178 | 1,655,316,193 |
| 3 | 2,557,446,088 | 1,654,304,803 |
| 4 | 2,557,495,483 | 1,652,341,965 |
| **Total** | **12,794,128,023** | **8,275,062,437** |

Both firmware builds passed all five golden cases with 890 CFU v2 offloads
and zero fallback. The unprofiled five-case Invoke cycle total decreased by
**35.32%**, from 159.927 s to 103.438 s at 80 MHz.

| Tested artifact | SHA-256 |
| --- | --- |
| Shared 80 MHz bitstream | `2eb3123134060d4e871a60d7daacda3ec75a8090b7a726231bdddf24da8678e3` |
| Baseline firmware | `ace9a77d91af99ef56a53df02ca8c1bc1b63a4f58479d0c8102295b65982448e` |
| Optimized firmware | `dedfe73e20c7127a530bd8dcc79ae6b926044a51bbd5710aa9336c423b712c3d` |

## OP_ADD follow-up on the PR #4 bitstream

Commit `00c2ed8` connects the INT8 Add overlay to the existing four-lane
elementwise CFU. The two firmware builds used the same model, compiler
flags and original PR #4 80 MHz bitstream. The only build-flag difference
was `BERT_USE_NPU_ADD=0` for CPU Add or `BERT_USE_NPU_ADD=1` for SIMD Add.
Add defaults to the same setting as `BERT_USE_NPU_ELEMWISE`. To run the CPU
Add control while keeping the other SIMD kernels enabled, build with
`BERT_USE_NPU_ADD=0`. The runtime probe sends Add to the CPU kernel on older
bitstreams.

| Measurement | CPU Add cycles | SIMD Add cycles | Reduction |
| --- | ---: | ---: | ---: |
| Case 0 Add, 67 calls (menu `c`) | 339,491,615 | 43,267,144 | 87.26% |
| Public case 0 (menu `t`) | 552,113,540 | 256,827,068 | 53.48% |
| Public case 1 (menu `t`) | 552,063,136 | 256,750,372 | 53.49% |
| Public case 2 (menu `t`) | 552,137,312 | 256,837,094 | 53.48% |
| Public case 3 (menu `t`) | 552,163,609 | 256,897,733 | 53.47% |
| Public case 4 (menu `t`) | 552,802,367 | 257,064,773 | 53.50% |
| **Five-case Invoke total** | 2,761,279,964 | 1,284,377,040 | 53.49% |

Both builds passed five golden checks with 890 CFU v2 GEMM offloads and zero
fallback. SIMD Add handled 67 Add calls per inference. At 80 MHz the five-case
Invoke time decreased from 34.516 s to 16.055 s. The host tests also verified
Add fallback against the reference with the legacy CFU response mocked.

| Artifact | SHA-256 |
| --- | --- |
| PR #4 80 MHz bitstream | `9e6aca1c86461d02b7aebf05c0635036460b40d474e74d957d919ac0b566fce2` |
| CPU Add firmware | `dba7eea5a08d10186df04b4bc51a29d11d3c15de542bb8aef6cc340fe48ce712` |
| SIMD Add firmware | `7507ebcdcc44366b19a98ac1c38913baba051865a22f44b2483511b905bf2bfa` |
| CPU Add UART log | `9b062b799be3bd63185c688962b1c967b80b36249536a4ff277b9b1a733818ec` |
| SIMD Add UART log | `88701e6c2a01b67b48228460f3fb18dcd032c91c60691b5c0440c0ba7bb8b440` |
