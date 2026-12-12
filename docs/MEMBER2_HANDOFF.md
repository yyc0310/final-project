# Member 2: production CFU v2 integration

## Overview

Member 2 owns the software CFU interface, checked GEMM execution, FC/BMM
integration, DMA/cache ownership and regression coverage. This contribution
routes the public BERT-Medium INT8 model's 178 matrices per inference through
the existing integrated 8×16 NPU, preserving scalar TFLM outputs and the legacy
selection. It changes no RTL, clocks, startup/linker, model, Softmax or other
CPU operators.

Integration base: `9a1185a8ea468fa34daf6884218b5a5ed98cdf18`; production commits:
`5a5f59c` and `c6023d01393f8a22a0b373b5c12399744abd48c5`. The final candidate
retains those production sources, adds the essential G2/G3 board test and this
handoff. M2 stage profiling, parsers, raw logs, accounting and intermediate
reports are local experiments and are excluded from Git delivery.

## Implementation architecture

```mermaid
flowchart TD
    FC[TFLM INT8 FullyConnected] --> FCH[Shared reference FC hook]
    BMM[TFLM INT8 BatchMatMul] --> X[Existing adj / transpose / batch transforms]
    X --> BMH[Per-batch reference BMM hook]
    FCH --> S[bert_matmul.h: TrySelectedMatrix]
    BMH --> S
    S -->|v2 enabled| G[bert_gemm_v2.h: validate full job]
    G --> C[Clean A / B / bias / C cache envelopes]
    C --> CFG[Checked CFU configuration]
    CFG --> R[One blocking mode0 RUN_GEMM]
    R --> INV[Invalidate C after possible writes]
    INV --> OK[Return result and route counters]
    S -->|v2 disabled| L[Retained legacy separate / fused / row paths]
    G -->|unsupported| REF[Existing whole-matrix reference recovery]
    CFG -->|rejected| REF
    OK -->|RUN failed| REF
```

The driver never software-tiles into PE-sized RUNs. Hardware handles M blocks,
N tiles and K≤512 internal steps; full K2048 is one command, with no external
K slicing or cross-command A reuse. Every configuration status is checked;
rejection stops the sequence. A returned RUN failure may have partial output:
C is invalidated and FC recomputes the complete matrix, or BMM the affected
batch/head matrix, through the existing reference loops. Legacy is not retried
against partially written output. Permanent AXI stalls have no firmware timeout.

## Included files

Paths are relative to the repository; the first 15 are already in the production
commits. Only the final two require new staging.

| File | Purpose |
|---|---|
| `Makefile` | Essential encoding and operator regression targets |
| `Platform/sw/Makefile` | v2 selectors and complete compiler-flag rebuild dependency |
| `Platform/sw/app/bert_cfu_v2.h` | Integrated command ABI and local guards |
| `Platform/sw/app/bert_gemm_v2.h` | Job validation, arithmetic domain, CBO, checked full GEMM |
| `Platform/sw/app/bert_matmul.h` | Shared dispatch, memory windows and retained legacy paths |
| `Platform/sw/app/tflm_runner.cc` | 32-byte arena alignment and per-inference route diagnostics |
| `Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/fully_connected.h` | FC dispatch hook |
| `Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h` | Per-batch BMM hook with correct operand roles |
| `tests/bert_cfu_v2_driver_test.h` | Low-level state, modes and interoperability tests |
| `tests/bert_cfu_v2_encoding_test.cc` | Exact encodings, rejection and native pointer width |
| `tests/bert_gemm_v2_test.h` | Independent numerical, span/alias/overflow and error tests |
| `tests/bert_fc_v2_test.h` | FC shapes, actual dispatch and complete recovery |
| `tests/bert_bmm_v2_test.h` | BMM transforms, heads, broadcasts and recovery |
| `tests/bert_public_host.cc` | Public goldens, legacy/v2 routes and observed RUN count |
| `tests/run_bert_public_host.py` | Isolated native build and suite selection |
| `tests/bert_gemm_v2_board.cc` | Production-driver G2/G3 physical regression and native oracle/stimulus check |
| `docs/MEMBER2_HANDOFF.md` | Consolidated integration and maintenance contract |

## CFU v2 interface

The authoritative implementation is `bert_cfu_v2.h`, backed by
`Platform/hw/srcs/NPU.v:499–549,623–633` and `npu_core_2d.v` at the integration
base. All commands use funct3=0; command ID occupies funct7. Do not substitute
the incompatible experimental 32–39 mapping.

| ID | Command | rs1 | rs2 / result |
|---:|---|---|---|
| 32 | CFG_DIM | M[15:0], N[31:16] | K[15:0], flags[31:16] |
| 33 | CFG_OFFSET | Signed A correction[8:0], B correction[17:9] | 0 |
| 27 | CFG_ADDR_AB | A address | B address |
| 28 | CFG_ADDR_CB | C address | Optional INT32 bias address, 0 for no bias |
| 29 | CFG_STRIDE | A row bytes | C row bytes; raw 0 selects K/N |
| 21 | CFG_QUANT | Nonnegative INT32 multiplier | Signed shift, output zero point, activation min/max in consecutive bytes |
| 30 | RUN_GEMM | Mode 0/1/2 | 0; blocking status reply |
| 31 | QUERY_STAT | 0 DMA, 1 MAC, 2 WB, 3 DMA∩MAC, 4 total | Counter data returned |
| 20 | READ_ACC | Resident row | Resident column; signed INT32 data returned |

Flags: bit0 has_bias, bit1 writeback, bit3 reuse_a, bit4 accum_init,
bit5 accum_last. Bit2 is unused and is not a cache guarantee. Production uses
writeback/init/last=true, reuse_a=false, bias according to the actual tensor.

Mode0 performs full GEMM; mode1 loads only the first resident A block; mode2
reuses already resident A. Only mode0 is used by production integration. Low
API reuse/accumulation requires a compatible single resident tile and exclusive
state ownership; no residency tags protect callers. READ_ACC addresses only
the last resident tile after a valid v2 compute; legacy compute switches its
shared command 20 semantics. These debug modes do not extend driver support.

Configuration/RUN return 0 for success, 1 for local rejection or hardware
rejection/DMA error; issued hardware statuses are propagated unchanged. Local
rejection sends no instruction and leaves previous configuration intact.
Counter values, including 0/1, and accumulator values are data, not statuses.
Counters reset each RUN, are 32-bit and can wrap; their activities overlap, so
DMA+MAC+WB is not elapsed time. Querying is optional, outside production Execute.

Raw API guards allow M≤65535, N≤65520, K≤8192, bias N≤2048 and correction
offsets −128..128. The high-N wrap guard is intentional. These are not a claim
that the production driver supports arbitrary shapes or overflow domains.

## FC and BMM integration

A is row-major [M][K], B is [N][K] with contiguous K-byte rows, and C is
[M][N]. The NPU computes A×B-transpose. A/C byte strides may exceed row widths
when their entire spans and envelopes are owned; B stride must equal K.
FC flattens leading input dimensions, uses the original [N][K] weights without
packing/transpose, and adds optional contiguous INT32[N] bias exactly once.
The N=2 classifier has no production bias.

BMM retains existing adj_x/adj_y, broadcast and batch/head indexing. The
reference kernel reverses internal operand names: rhs_ptr2 is public LHS/A;
lhs_ptr2 is transformed public RHS/B. QK uses [125,125,64]; AV uses
[125,64,125] and retains the required dynamic V transpose. Eligible K125 goes
directly to v2 DMA with K=125, without legacy row staging or reduction padding.
BMM sets no bias and reconfigures each job, preventing FC bias leakage.

| M,N,K | Matrices per public inference | Route |
|---|---:|---|
| 125,512,512 | 32 | FC |
| 125,2048,512 | 8 | FC expansion |
| 125,512,2048 | 8 | FC contraction |
| 1,512,512 | 1 | FC pooler |
| 1,2,512 | 1 | FC classifier |
| 125,125,64 | 64 | QK, eight heads per layer |
| 125,64,125 | 64 | AV, eight heads per layer |

These seven categories are the driver's explicit eligibility policy. Other
shapes fall back with a reason. BMM has 16 operator invocations but 128 matrix
jobs; FC has50. Golden outputs alone do not prove this routing.

Quantization preserves the active TFLM scalar double-rounding implementation,
input corrections, multiplier/shift, zero point and activation clamp. True
per-channel arithmetic is not implemented; inherited per-channel metadata does
not change the active scalar golden semantics. Single-rounding builds are
rejected. The driver proves a conservative data-independent accumulator bound:
`(K*maxabs(A+offsetA)*maxabs(B+offsetB)+maxabs(bias))*2^max(shift,0)
<= INT32_MAX−128`, scanning only validated bias memory. Shift is −31..30;
output zero point/clamp are valid INT8 bounds. Unsafe configurations and some
INT32_MIN corners are rejected rather than claiming general overflow safety.

## Memory and cache-coherence contract

RV32 DMA windows are DDR `[0x60000000,0x70000000)`. The bare-metal shared caller
uses this mapped window; integration must still ensure real buffer lifetimes,
exclusive access and no overlap with code/reservations. Native tests register
real backing allocations and preserve full-width host pointers.

The driver checks positive dimensions, checked 64-bit span/address arithmetic,
A/C strides, B contiguity, full source/destination windows, aligned 4-byte DMA
read envelopes and 32-byte CBO envelopes. A valid pointer start is insufficient.
Byte-unaligned INT8 A/B are supported when boundary bytes are accessible; bias
must be 4-byte aligned. The arena is 32-byte aligned. C's entire row-span cache
envelope, including dirty neighboring edge bytes and stride gaps, is owned.
C written bytes/gaps must not overlap source word envelopes; read-only A/B may
alias. Disjoint A/C bytes can share a cache edge line under the same exclusive
ownership and masked-writeback contract.

Before RUN, clean A, B, optional bias and C with existing `cbo.h` helpers.
Keep sources immutable and prohibit conflicting CPU/interrupt/other DMA access
to owned lines until blocking completion. After RUN returns, invalidate every
potentially modified C line on both success and failure. Never clean stale C
after DMA. C pre-clean preserves dirty neighbors and prevents dirty eviction
from overwriting DMA results. Removing repeated cleans, treating weights as
already coherent, or skipping output invalidation requires a new proved
ownership/coherence contract and physical regression; pointer identity or an
unused skip flag is insufficient. Requested clean lines do not measure dirty
DDR traffic. Native CBO is a no-op and cannot establish physical coherence.

## Build and usage

Dependencies: existing vendored `tflite-micro`, the complete `tflm_patches`
overlay tree (including the already-existing integer FC and micro BMM kernels),
`cfu.h`, `cbo.h`, model/fixtures, startup/linker, native C/C++/Python3/GNU make,
and the project's `riscv64-unknown-elf` toolchain. Do not copy only the two new
headers into an upstream TFLM checkout. `prepare-src` copies the vendor tree,
applies the existing overlays and compatibility transformations; original TFLM
sources remain untouched. No dependency download or toolchain change is needed
in the verified environment.

From the repository root, use fresh isolated output directories:

```bash
host_build="$PWD/Platform/build/member2-integration-host"
python3 tests/run_bert_public_host.py --build-dir "$host_build"
make test-cfu-v2-encoding
for suite in gemm fc bmm; do
  "$host_build/bert_public_host" \
    "$PWD/Platform/sw/models/bert_medium_int8.tflite" "--$suite-only"
done

prod_build="$PWD/Platform/build/member2-integration-production"
make -C Platform/sw prepare-src BUILD_DIR="$prod_build"
make -C Platform/sw -j2 all BUILD_DIR="$prod_build" \
  BERT_USE_NPU_V2_FC=1 BERT_USE_NPU_V2_BMM=1
```

Production defaults: v2 FC=1/BMM=1, NPU=1, diagnostics=1, legacy writeback=1,
row-writeback=1, fused=0, runtime writeback/row switches=0, software CFU=0,
model `bert_medium_int8.tflite`, profile `bert_stream_fe`, arena 8,000,000 bytes.
The supplied environment has no `Platform/sw/project.mk`; review that optional
configuration file in another checkout. RV32 flags are rv32im/ilp32/medany,
O3, C++11, no RTTI/exceptions, no-builtin; the Makefile tracks all CXXFLAGS for
recompilation. Avoid reusing a native build directory with changed manual flags.

For an explicit Legacy v0.6 control, use another fresh BUILD_DIR and set
`BERT_USE_NPU_V2_FC=0 BERT_USE_NPU_V2_BMM=0`, retaining writeback=1,
row-writeback=1, fused=0 and both runtime switches=0. This selects FC row
writeback for49 eligible matrices, grouped writeback for the N=2 classifier
and128 BMM heads. Disabling v2 alone is not a complete experimental mode
specification. Existing separate/fused/row modes remain available. The native
harness exercises all three, FC-only v2 and full v2 through its test selector;
no runtime v2 toggle is enabled in production.

Essential board regression build, without BERT:

```bash
board_build="$PWD/Platform/build/member2-integration-board"
make -C Platform/sw prepare-src BUILD_DIR="$board_build"
make -C Platform/sw -j2 all MODEL_FILE= MODEL_PROFILE= \
  BUILD_DIR="$board_build" \
  ALL_APP_CC_SRCS="$PWD/tests/bert_gemm_v2_board.cc"
```

Accepted integrated bitstream SHA256:
`0bb3f07bad6294503a26aa77ddd7b26ff5401c515198722908d3b3a146a50733`.
Model SHA256:
`8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a`.
These are compatibility/provenance references; generated bitstreams and firmware
are not part of this Git delivery.

The board test directly calls production Execute, never substitutes reference
output on failure, and checks every output/guard/padding/source/bias byte.
It covers seven shapes, dense bias and changed unaligned/strided no-bias jobs,
K2048 completeness and activation clamping. G3 covers CPU sources, stale C,
dirty neighbors, a shared source/C edge line and repeated ownership transitions.
A failed G2 prevents G3. Expected terminal markers: `MEMBER2 G2 PASS jobs=15`,
`MEMBER2 G3 PASS total_jobs=28`, `MEMBER2 BOARD REGRESSION PASS`.

Builds/tests never upload. For a separately authorized manual board check,
verify the prepared BIN identity, compatible bitstream and exclusive UART owner,
then use `PLATFORM_SERIAL_PORT=<verified-board-UART> python3
Platform/sw/upload.py <board_build>/main.bin`. Existing JTAG-to-AXI service is
required. Avoid `make prog`/`make run` when reusing accepted hardware. Exit the
uploader by its raw-keyboard stop path; external SIGINT can reach its inherited
handler that terminates Vivado/hw_server. No uploader/platform changes are
included here.

## Verification results

Historical physical acceptance on Arty A7-100T, 65 MHz:

- Standalone production GEMM: **15/15 PASS**.
- Physical cache-coherence cases: **13/13 PASS**.
- Public BERT: **5/5 PASS**, unchanged 1e-4 final-output tolerance.
- Full v2 route: **890/890** jobs across five public cases; zero unexpected
  legacy/reference fallback. Per inference FC=50/BMM=128/RUN30=178 and shape
  histogram 32,8,8,1,1,64,64.

G3 establishes functional coherence for its recorded access sequences, not
independent proof that every intended line was physically dirty. The native
preparation mode verifies the oracle/stimulus only; it is not a board emulator.
Historical UART evidence and firmware identities are retained locally.

**Newly executed final checks: PASS.** Encoding/API, GEMM span/arithmetic/error
regressions, FC/BMM regressions, all 25 public cases (three Legacy modes,
FC-only v2, full v2), and native board oracle/stimulus checks passed. Actual
RV32 production and standalone board firmware compiled with existing SiFive
GCC 10.1.0, rv32im/ilp32/O3. All 166 production object executable/relocation
fingerprints match both the accepted production and M1 v2 builds; the board
test object matches the accepted G2/G3 object. No stage-profile code is linked.

Final isolated production image: `Platform/build/member2-delivery-final/`;
BIN 42,650,388 bytes, SHA256
`4985a79617d01f817cf5d5cbbc94b3112eec5eace8f0f4222d1af47d752e9f9b`;
ELF 50,088,952 bytes, SHA256
`ce08ed180fe5b735eaed19f36bb0f3c43978a49920a70e066171a47b4eb25819`.
The separate essential board image is
`Platform/build/member2-delivery-board/main.bin`, 116,300 bytes,
SHA256 `526491871481926d52f6377f5bd9647ba3fde0c5cd14033e93591cee864b7af7`.

The final BIN is not byte-identical to earlier artifacts: build-path strings
and relocated addresses differ. Complete model bytes and production code
fingerprints match; the accepted images remain unchanged. No new physical
execution was performed during final preparation.

A newly linked image is not a new physical result. With production source and
relevant executable fingerprints matching the accepted implementation, no new
physical run is needed solely for this documentation/test delivery and removal
of local profiling. After teammate integration, hardware/cache/toolchain/model
changes, or altered memory ownership/layout, run the normal G2/G3 and five-case
board gates before release. Exact final linked BIN has not been executed here.

## Performance results

The primary comparison is the reported controlled M1 experiment: same accepted
integrated hardware/65 MHz, compiler/model/CPU operators, cache implementation,
diagnostics and timing boundaries, explicit Legacy v0.6 row configuration
versus full v2. It measures the software-selected use of the existing integrated
accelerator, including each driver's scheduling/cache work; it does not assign
independent architectural hardware credit to software.

| Scope | Legacy cycles | v2 cycles | Speedup | Latency reduction |
|---|---:|---:|---:|---:|
| Five public inferences | 16,764,419,400 | 13,013,923,064 | 1.28819× | 22.3718% |
| Profiled Case0 | 3,354,351,609 | 2,604,274,380 | 1.28802× | 22.3613% |
| Profiled FC | 565,409,694 | 50,590,701 | 11.17616× | 91.0524% |
| Profiled BMM | 245,155,101 | 17,732,188 | 13.82543× | 92.7670% |

Calculated as Legacy/v2 and 1−v2/Legacy. At 65 MHz, five-case Invoke time is
257.914145s→200.214201s, saving 57.699944s. Invoke excludes upload, input/setup,
golden comparison and UART printing; c-mode operator profiling overhead remains
in profiled values. Raw cycle counts, rather than truncated milliseconds, are
the calculation input. The older 16,731,821,852-cycle historical baseline is not
substituted into this controlled comparison.

Provenance limitation: these are user-accepted M1 paired measurements, with the
available Legacy transcript corroborating its content. The located M1 v2 raw
file is empty and Legacy lacks required identity metadata; a complete strict
raw-log A/B revalidation and repeatability analysis cannot be reproduced from
those local captures. Do not present these figures as a newly executed final
benchmark or claim repeated-pair statistical confidence.

Supporting M2 finding: validated standalone profiles attribute substantial
non-RUN cost to mandatory cache maintenance and bias validation. FC+BMM together
are only 68,322,889 cycles, 2.62349% of profiled Case0; eliminating even all their
work would bound speedup at1.02694×, not a realistic driver opportunity. No safe
material cache/config shortcut was established, so further driver optimization
was not pursued. Instrumented cycles were not corrected by subtracting a fixed
calibration constant. Full-model M2 capture finalization/startup-parser acceptance
was unfinished and is not used as final accepted performance evidence. M2
instrumentation and detailed tables remain local.

## Integration checklist

- [ ] Use integrated NPU RTL at the base contract or a verified compatible
  successor; check command mapping, scalar quantizer and blocking completion.
- [ ] Apply the complete 15-file production delta and retain required existing
  overlays/CBO/linker/model dependencies; review the board test and this handoff.
- [ ] Confirm v2FC=1/BMM=1, diagnostics=1, model/arena/toolchain configuration;
  use fresh output directories and check optional project.mk overrides.
- [ ] Preserve [M][K]/[N][K]/[M][N], BMM physical transforms, no-bias state,
  full-K one-RUN scheduling and scalar double-rounding semantics.
- [ ] Prove full buffer/envelope spans, DDR accessibility, lifetime and exclusive
  cache-line ownership; retain pre-clean and post-invalidate ordering.
- [ ] Run encoding, GEMM/FC/BMM and all-mode public Host tests; retain reference
  recovery tests and guard/padding checks.
- [ ] Verify each physical public case has50 FC + 128 BMM successes, 178 RUN30,
  zero failures/unexplained fallback and the seven-shape histogram above.
- [ ] Require G2/G3 physical gates and all five goldens for the integrated image;
  preserve raw UART and actual BIN/bitstream identities.
- [ ] Compare performance with explicitly matched Legacy/v2 modes and clocks;
  retain raw cycles, timing scope, provenance and repeated-run limitations.

## Known limitations

Only seven production shapes and scalar quantization are supported. The API's
larger fields, experimental modes and Host estimates do not extend that support.
The conservative high-N wrap guard remains; no RTL issue was patched. Arithmetic
bounds are intentionally conservative. The caller supplies truthful memory
windows and single-thread/interrupt/DMA exclusivity; there is no general allocator
or residency tracking. Immutable weights are still cleaned conservatively.

The inherited startup/.sbss initialization issue remains unresolved: linker.ld
collects .bss but not all orphan .sbss, while crt0 clears only its BSS range.
Successful startup retries do not prove a platform fix. Test-owned counters are
explicitly initialized. No startup/linker workaround is included. Permanent AXI
stalls remain unrecoverable through a firmware timeout. Hardware counters overlap
and wrap, and native CBO/counter behavior cannot prove physical cache timing.
