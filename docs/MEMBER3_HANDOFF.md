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
