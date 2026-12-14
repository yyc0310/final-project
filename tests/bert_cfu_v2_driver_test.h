#ifndef TESTS_BERT_CFU_V2_DRIVER_TEST_H_
#define TESTS_BERT_CFU_V2_DRIVER_TEST_H_

// Additive tests linked to the UNCHANGED software_cfu_raw in bert_public_host.cc.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

#include "bert_cfu_v2.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace bert_cfu_v2_driver_test {
namespace v2 = bert_accel::cfu_v2;

inline std::vector<int32_t> Reference(const int8_t* a, const int8_t* b,
                                      uint32_t m, uint32_t n, uint32_t k,
                                      uint32_t stride_a, int32_t ao, int32_t bo) {
  std::vector<int32_t> result(m * n, 0);
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t c = 0; c < n; ++c) {
      for (uint32_t d = 0; d < k; ++d) {
        result[r * n + c] += (int32_t(a[r * stride_a + d]) + ao) *
                             (int32_t(b[c * k + d]) + bo);
      }
    }
  }
  return result;
}

inline void CheckAccumulators(uint32_t m, uint32_t n,
                              const std::vector<int32_t>& expected) {
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t c = 0; c < n; ++c) {
      int32_t actual = 0;
      assert(v2::ReadAccumulator(r, c, actual) == v2::kOk);
      assert(actual == expected[r * n + c]);
    }
  }
}

inline void CheckBoundaries() {
  assert(v2::ConfigureDimensions(65535, 65520, 8192) == v2::kOk);
  for (uint32_t bad : {0u, 65536u, 0xffffffffu}) {
    assert(v2::ConfigureDimensions(bad, 1, 4) == v2::kRejected);
  }
  for (uint32_t bad : {0u, 65521u, 65536u, 0xffffffffu}) {
    assert(v2::ConfigureDimensions(1, bad, 4) == v2::kRejected);
  }
  for (uint32_t bad : {0u, 8193u, 65536u, 0xffffffffu}) {
    assert(v2::ConfigureDimensions(1, 1, bad) == v2::kRejected);
  }
  assert(v2::ConfigureDimensions(1, 1, 1) == v2::kOk);
  v2::Flags flags;
  flags.has_bias = true;
  assert(v2::ConfigureDimensions(1, 2048, 4, flags) == v2::kOk);
  assert(v2::ConfigureDimensions(1, 2049, 4, flags) == v2::kRejected);
  flags.has_bias = false;
  flags.accum_last = false;
  assert(v2::ConfigureDimensions(128, 16, 512, flags) == v2::kOk);
  assert(v2::ConfigureDimensions(129, 16, 512, flags) == v2::kRejected);
  assert(v2::ConfigureDimensions(1, 17, 512, flags) == v2::kRejected);
  flags.accum_last = true;
  flags.accum_init = false;
  assert(v2::ConfigureDimensions(64, 16, 1024, flags) == v2::kOk);
  assert(v2::ConfigureDimensions(65, 16, 1024, flags) == v2::kRejected);
  assert(v2::ConfigureDimensions(32, 16, 2048, flags) == v2::kOk);
  assert(v2::ConfigureDimensions(33, 16, 2048, flags) == v2::kRejected);
  assert(v2::ConfigureDimensions(1, 17, 4, flags) == v2::kRejected);
  flags.accum_init = true;
  flags.reuse_a = true;
  assert(v2::ConfigureDimensions(129, 1, 512, flags) == v2::kRejected);

  assert(v2::ConfigureOffsets(-128, 128) == v2::kOk);
  assert(v2::ConfigureOffsets(128, -128) == v2::kOk);
  assert(v2::ConfigureOffsets(-129, 0) == v2::kRejected);
  assert(v2::ConfigureOffsets(129, 0) == v2::kRejected);
  assert(v2::ConfigureOffsets(0, -129) == v2::kRejected);
  assert(v2::ConfigureOffsets(0, 129) == v2::kRejected);
  assert(v2::ConfigureQuantization(0, -31, -128, -128, 127) == v2::kOk);
  assert(v2::ConfigureQuantization(0x7fffffff, 30, 127, -128, 127) == v2::kOk);
  assert(v2::ConfigureQuantization(-1, 0, 0, -128, 127) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, -32, 0, -128, 127) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, 31, 0, -128, 127) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, 0, -129, -128, 127) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, 0, 128, -128, 127) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, 0, 0, -129, 127) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, 0, 0, -128, 128) == v2::kRejected);
  assert(v2::ConfigureQuantization(1, 0, 0, 5, 4) == v2::kRejected);
  assert(v2::Run(static_cast<v2::RunMode>(3)) == v2::kRejected);
  int32_t value = 123;
  assert(v2::ReadAccumulator(128, 0, value) == v2::kRejected && value == 123);
  assert(v2::ReadAccumulator(0, 16, value) == v2::kRejected && value == 123);
  uint32_t cycles = 123;
  assert(v2::QueryCounter(static_cast<v2::Counter>(5), cycles) == v2::kRejected);
  assert(cycles == 123);
  const int8_t byte = 1;
  assert(v2::ConfigureOperandAddresses(nullptr, &byte) == v2::kRejected);
  assert(v2::ConfigureOperandAddresses(&byte, nullptr) == v2::kRejected);
  std::puts("PASS CFU v2 driver configuration boundaries and rejection");
}

inline void CheckAlignedRaw() {
  constexpr uint32_t m = 8, n = 16, k = 64;
  alignas(32) std::array<int8_t, m * k> a;
  alignas(32) std::array<int8_t, n * k> b;
  for (size_t i = 0; i < a.size(); ++i) a[i] = int(i % 13) - 6;
  for (size_t i = 0; i < b.size(); ++i) b[i] = int((i * 3) % 11) - 5;
  assert(v2::ConfigureDimensions(m, n, k) == v2::kOk);
  assert(v2::ConfigureOffsets(-3, 5) == v2::kOk);
  assert(v2::ConfigureOperandAddresses(a.data(), b.data()) == v2::kOk);
  assert(v2::ConfigureOutputAddresses(nullptr) == v2::kOk);
  assert(v2::ConfigureStrides(0, 0) == v2::kOk);
  assert(v2::Run() == v2::kOk);
  CheckAccumulators(m, n, Reference(a.data(), b.data(), m, n, k, k, -3, 5));
  for (v2::Counter counter : {v2::Counter::kDma, v2::Counter::kMac,
                            v2::Counter::kWriteback, v2::Counter::kOverlap,
                            v2::Counter::kTotal}) {
    uint32_t cycles = 0;
    assert(v2::QueryCounter(counter, cycles) == v2::kOk);
    if (counter == v2::Counter::kTotal) assert(cycles > 0);
    if (counter == v2::Counter::kWriteback) assert(cycles == 0);
  }
  std::puts("PASS CFU v2 driver aligned 8x16 INT8 arithmetic and counters");
}

inline void CheckOffsetExtremes() {
  alignas(32) const int8_t a[] = {-128, 127, -128, 127};
  alignas(32) const int8_t b[] = {-128, 127, 127, -128, 127, -128, -128, 127};
  for (int32_t ao : {-128, 128}) {
    const int32_t bo = -ao;
    assert(v2::ConfigureDimensions(1, 2, 4) == v2::kOk);
    assert(v2::ConfigureOffsets(ao, bo) == v2::kOk);
    assert(v2::ConfigureOperandAddresses(a, b) == v2::kOk);
    assert(v2::ConfigureOutputAddresses(nullptr) == v2::kOk);
    assert(v2::ConfigureStrides(0, 0) == v2::kOk);
    assert(v2::Run() == v2::kOk);
    CheckAccumulators(1, 2, Reference(a, b, 1, 2, 4, 4, ao, bo));
  }
  std::puts("PASS CFU v2 driver signed offset extremes and M1/N2 tails");
}

inline void CheckUnalignedWritebackAndReuse(int& fail_writeback_after) {
  constexpr uint32_t m = 3, n = 5, k = 125, stride_a = 129, stride_c = 11;
  alignas(32) std::array<int8_t, m * stride_a + 4> a_storage;
  alignas(32) std::array<int8_t, n * k + 4> b_storage;
  int8_t* a = a_storage.data() + 1;
  int8_t* b = b_storage.data() + 3;
  std::fill(a_storage.begin(), a_storage.end(), 79);
  std::fill(b_storage.begin(), b_storage.end(), 73);
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t d = 0; d < k; ++d) a[r * stride_a + d] = int((r + d) % 9) - 4;
  }
  for (uint32_t c = 0; c < n; ++c) {
    for (uint32_t d = 0; d < k; ++d) b[c * k + d] = int((c * 3 + d) % 11) - 5;
  }
  const auto a_original = a_storage;
  const auto b_original = b_storage;
  const auto expected = Reference(a, b, m, n, k, stride_a, -2, 3);
  const int32_t bias[] = {-2000, 300, 2000, -79, 53};
  std::array<int8_t, 64> output;
  output.fill(87);
  auto quantized = output;
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t c = 0; c < n; ++c) {
      const int32_t q = tflite::MultiplyByQuantizedMultiplier(
          expected[r * n + c] + bias[c], 1 << 30, -3) - 5;
      quantized[7 + r * stride_c + c] = std::max(-37, std::min(41, int(q)));
    }
  }
  v2::Flags flags;
  flags.has_bias = true;
  flags.writeback = true;
  assert(v2::ConfigureDimensions(m, n, k, flags) == v2::kOk);
  assert(v2::ConfigureOffsets(-2, 3) == v2::kOk);
  assert(v2::ConfigureOperandAddresses(a, b) == v2::kOk);
  assert(v2::ConfigureOutputAddresses(output.data() + 7, bias) == v2::kOk);
  assert(v2::ConfigureStrides(stride_a, stride_c) == v2::kOk);
  assert(v2::ConfigureQuantization(1 << 30, -3, -5, -37, 41) == v2::kOk);
  assert(v2::Run(v2::RunMode::kLoadAOnly) == v2::kOk);
  for (int8_t value : output) assert(value == 87);
  // Prove reuse reads the loaded A, not its subsequently clobbered host source.
  std::fill(a_storage.begin(), a_storage.end(), 0);
  assert(v2::Run(v2::RunMode::kReuseA) == v2::kOk);
  CheckAccumulators(m, n, expected);
  assert(output == quantized);  // Includes all output padding and edge guards.
  assert(b_storage == b_original);

  // Flag-based reuse is distinct from mode=2 and must encode bit 3 correctly.
  flags.reuse_a = true;
  assert(v2::ConfigureDimensions(m, n, k, flags) == v2::kOk);
  output.fill(87);
  assert(v2::Run() == v2::kOk);
  assert(output == quantized);

  // Existing model fault knob; model semantics stay unchanged. Do not retry an
  // accumulating final slice. This independent run uses init=1 on the retry.
  flags.reuse_a = false;
  a_storage = a_original;
  assert(v2::ConfigureDimensions(m, n, k, flags) == v2::kOk);
  output.fill(87);
  fail_writeback_after = 0;
  assert(v2::Run() == 1);
  assert(output[7] == 99);
  auto partial = std::array<int8_t, 64>();
  partial.fill(87);
  partial[7] = 99;
  assert(output == partial);
  fail_writeback_after = -1;
  assert(v2::Run() == v2::kOk);
  assert(output == quantized);
  std::puts("PASS CFU v2 driver unaligned K125, strides, bias, guards, reuse and error retry");
}

inline void CheckTwoSlices() {
  // Exactly the board-proven geometry: M2/N7, two packed K1024 slices. Each
  // command internally processes two K512 steps; this is not a GEMM scheduler.
  constexpr uint32_t m = 2, n = 7, k = 1024, stride_c = 13;
  std::array<int8_t, m * k> a[2];
  std::array<int8_t, n * k> b[2];
  const int32_t bias[] = {-39, -22, -5, 12, 29, 46, 63};
  std::array<int8_t, 48> output;
  output.fill(83);
  std::vector<int32_t> total(m * n, 0);
  assert(v2::ConfigureOffsets(0, 0) == v2::kOk);
  assert(v2::ConfigureOutputAddresses(output.data() + 5, bias) == v2::kOk);
  assert(v2::ConfigureStrides(0, stride_c) == v2::kOk);
  assert(v2::ConfigureQuantization(1 << 30, -3, -5, -24, 30) == v2::kOk);
  for (uint32_t slice = 0; slice < 2; ++slice) {
    for (size_t i = 0; i < a[slice].size(); ++i) a[slice][i] = int((i * 3 + slice * 7) % 17) - 8;
    for (size_t i = 0; i < b[slice].size(); ++i) b[slice][i] = int((i * 7 + slice * 5) % 19) - 9;
    const auto contribution = Reference(a[slice].data(), b[slice].data(), m, n, k, k, 0, 0);
    for (size_t i = 0; i < total.size(); ++i) total[i] += contribution[i];
    v2::Flags flags;
    flags.has_bias = true;
    flags.writeback = true;
    flags.accum_init = slice == 0;
    flags.accum_last = slice == 1;
    assert(v2::ConfigureDimensions(m, n, k, flags) == v2::kOk);
    assert(v2::ConfigureOperandAddresses(a[slice].data(), b[slice].data()) == v2::kOk);
    assert(v2::Run() == v2::kOk);
    CheckAccumulators(m, n, total);
    uint32_t wb = 0;
    assert(v2::QueryCounter(v2::Counter::kWriteback, wb) == v2::kOk);
    assert((wb != 0) == (slice == 1));
    if (slice == 0) for (int8_t value : output) assert(value == 83);
  }
  auto expected_output = std::array<int8_t, 48>();
  expected_output.fill(83);
  for (uint32_t r = 0; r < m; ++r) {
    for (uint32_t c = 0; c < n; ++c) {
      const int32_t q = tflite::MultiplyByQuantizedMultiplier(
          total[r * n + c] + bias[c], 1 << 30, -3) - 5;
      expected_output[5 + r * stride_c + c] = std::max(-24, std::min(30, int(q)));
    }
  }
  assert(output == expected_output);
  std::puts("PASS CFU v2 driver single-tile two-slice K2048 accumulation and final writeback");
}

inline void CheckLegacyInteroperability() {
  // V2 API intentionally has no wrappers for legacy operations.
  const int8_t a[] = {1, -2, 3, -4}, b[] = {2, 3, -4, -5};
  assert(cfu_op0_hw(16, 4, 0) == 0);
  assert(cfu_op0_hw(17, a, 0) == 0);
  assert(cfu_op0_hw(18, b, 0) == 0);
  assert(cfu_op0_hw(19, 0, 0) == 0);
  assert(cfu_op0_hw(20, 0, 0) == 4);  // Legacy DOT resets command-20 mode.
  // Quantization is shared, including use by legacy output command 23.
  int8_t output[] = {85, 85, 85};
  assert(v2::ConfigureQuantization(1 << 30, 0, -1, -128, 127) == v2::kOk);
  assert(cfu_op0_hw(22, 0, 0) == 0);
  assert(cfu_op0_hw(23, output + 1, 1) == 0);
  assert(output[0] == 85 && output[1] == 1 && output[2] == 85);
  CheckAlignedRaw();  // Switch back to v2 after legacy execution.
  std::puts("PASS CFU v2 driver legacy interoperability and shared quantization");
}

inline void Run(int& fail_writeback_after) {
  CheckBoundaries();
  CheckAlignedRaw();
  CheckOffsetExtremes();
  CheckUnalignedWritebackAndReuse(fail_writeback_after);
  CheckTwoSlices();
  CheckLegacyInteroperability();
  std::puts("PASS CFU v2 driver regression suite (existing Host model)");
}
}  // namespace bert_cfu_v2_driver_test

#endif  // TESTS_BERT_CFU_V2_DRIVER_TEST_H_
