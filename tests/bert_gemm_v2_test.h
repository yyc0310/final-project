#ifndef TESTS_BERT_GEMM_V2_TEST_H_
#define TESTS_BERT_GEMM_V2_TEST_H_

#include <cassert>
#include <cstdio>
#include <vector>
#include "bert_gemm_v2.h"

namespace bert_gemm_v2_test {
namespace g = bert_accel::gemm_v2;
struct Buffer {
  std::vector<int8_t> storage;
  int8_t* data;
  explicit Buffer(size_t size, unsigned offset = 0) : storage(size + 128, 83) {
    data = reinterpret_cast<int8_t*>((reinterpret_cast<uintptr_t>(storage.data())
                                   + 31) & ~uintptr_t(31)) + 32 + offset;
  }
  g::Memory memory() const { return g::Memory(storage.data(), storage.size()); }
};
struct BiasBuffer {
  std::vector<int32_t> storage;
  int32_t* data;
  explicit BiasBuffer(size_t size) : storage(size + 32) {
    data = reinterpret_cast<int32_t*>((reinterpret_cast<uintptr_t>(storage.data())
                                    + 31) & ~uintptr_t(31)) + 8;
  }
  g::Memory memory() const {
    return g::Memory(storage.data(), storage.size() * sizeof(int32_t));
  }
};
// Independent scalar double-rounding oracle: int64 products, explicit floor
// division, no production driver/Host-model/TFLM requantization helper.
inline int64_t FloorDivide(int64_t x, int64_t divisor) {
  return x >= 0 ? x / divisor : -((-x + divisor - 1) / divisor);
}
inline int8_t Quantize(int64_t sum, const g::Job& j) {
  sum *= int64_t(1) << std::max(0, j.shift);
  const int64_t high = FloorDivide(sum * j.multiplier + (int64_t(1) << 30),
                                   int64_t(1) << 31);
  const int right = std::max(0, -j.shift);
  const int64_t divisor = int64_t(1) << right;
  const int64_t floor = FloorDivide(high, divisor);
  const int64_t remainder = high - floor * divisor;
  const int64_t threshold = ((divisor - 1) >> 1) + (high < 0);
  const int64_t value = floor + (remainder > threshold) + j.zero_point;
  return int8_t(std::max<int64_t>(j.minimum, std::min<int64_t>(j.maximum, value)));
}
inline void Reference(const g::Job& j, int8_t* output) {
  for (int64_t r = 0; r < j.m; ++r) {
    for (int64_t c = 0; c < j.n; ++c) {
      int64_t sum = j.has_bias ? j.bias[c] : 0;
      for (int64_t k = 0; k < j.k; ++k)
        sum += (int(j.a[r * j.a_stride + k]) + j.a_offset) *
               (int(j.b[c * j.k + k]) + j.b_offset);
      output[r * j.c_stride + c] = Quantize(sum, j);
    }
  }
}
struct Fixture {
  Buffer a, b, c;
  BiasBuffer biases;
  g::Job job;
  Fixture(int m, int n, int k, bool biased = true)
      : a(size_t(m) * (k + 3), 1), b(size_t(n) * k, 3),
        c(size_t(m) * (n + 7), 7), biases(n) {
    job.a = a.data; job.b = b.data; job.c = c.data;
    job.m = m; job.n = n; job.k = k;
    job.a_stride = k + 3; job.b_stride = k; job.c_stride = n + 7;
    job.a_offset = -2; job.b_offset = 3;
    job.multiplier = 0x51234567; job.shift = -7; job.zero_point = -5;
    job.minimum = -93; job.maximum = 101;
    job.has_bias = biased;
    job.bias = biased ? biases.data : nullptr;
    job.a_memory = a.memory(); job.b_memory = b.memory();
    job.c_memory = c.memory(); job.bias_memory = biases.memory();
    job.exclusive_c_lines = true;
    for (int r = 0; r < m; ++r)
      for (int d = 0; d < k; ++d)
        a.data[r * job.a_stride + d] = ((r * 71 + d * 17) % 256) - 128;
    for (int col = 0; col < n; ++col) {
      for (int d = 0; d < k; ++d)
        b.data[col * k + d] = ((col * 29 + d * 13) % 256) - 128;
      biases.data[col] = (col % 7 - 3) * 7919;
    }
  }
  void CheckOutput(const std::vector<int8_t>& expected) const {
    assert(c.storage == expected);  // Every guard, gap, padding and output byte.
  }
  std::vector<int8_t> Expected() const {
    auto expected = c.storage;
    Reference(job, expected.data() + (c.data - c.storage.data()));
    return expected;
  }
};

// A transport decorator rejects any chosen configuration command without
// modifying software_cfu_raw or allowing a stale RUN to escape the sequence.
template <unsigned Command> struct Reject : g::Port {
  static uint32_t Dimensions(const g::Job& j) {
    return Command == 32 ? 17 : g::Port::Dimensions(j);
  }
  static uint32_t Offsets(const g::Job& j) {
    return Command == 33 ? 17 : g::Port::Offsets(j);
  }
  static uint32_t Operands(const g::Job& j) {
    return Command == 27 ? 17 : g::Port::Operands(j);
  }
  static uint32_t Output(const g::Job& j) {
    return Command == 28 ? 17 : g::Port::Output(j);
  }
  static uint32_t Strides(const g::Job& j) {
    return Command == 29 ? 17 : g::Port::Strides(j);
  }
  static uint32_t Quantization(const g::Job& j) {
    return Command == 21 ? 17 : g::Port::Quantization(j);
  }
};
template <unsigned Command> inline void CheckRejected(Fixture& f) {
  const auto before = g::Counters().commands30;
  const auto expected = f.c.storage;
  auto result = g::Execute<Reject<Command>>(f.job);
  assert(result.state == g::State::kConfigurationFailed);
  assert(result.failed_command == Command && result.hardware_status == 17);
  assert(g::Counters().commands30 == before);
  f.CheckOutput(expected);
}
inline void InvalidJobs() {
  Fixture f(1, 2, 512);
  const auto expect = [&](g::Job j, g::Reason reason) {
    const auto before = g::Counters().commands30;
    assert(g::Execute(j).reason == reason);
    assert(g::Counters().commands30 == before);
  };
  g::Job j = f.job; j.m = 0; expect(j, g::Reason::kDimensions);
  j = f.job; j.n = 65535; expect(j, g::Reason::kDimensions);
  j = f.job; j.k = -1; expect(j, g::Reason::kDimensions);
  j = f.job; j.m = 2; expect(j, g::Reason::kShape);
  j = f.job; j.a_offset = 129; expect(j, g::Reason::kOffsets);
  j = f.job; j.b_offset = -129; expect(j, g::Reason::kOffsets);
  for (int which = 0; which < 6; ++which) {
    j = f.job;
    if (which == 0) j.multiplier = -1;
    if (which == 1) j.shift = 31;
    if (which == 2) j.shift = -32;
    if (which == 3) j.zero_point = 128;
    if (which == 4) j.minimum = 102;
    if (which == 5) j.maximum = 128;
    expect(j, g::Reason::kQuantization);
  }
  j = f.job; j.a_stride = 511; expect(j, g::Reason::kStride);
  j = f.job; j.b_stride = 513; expect(j, g::Reason::kStride);
  j = f.job; j.c_stride = 1; expect(j, g::Reason::kStride);
  j = f.job; j.a = reinterpret_cast<const int8_t*>(UINTPTR_MAX - 3);
  expect(j, g::Reason::kAddressOverflow);
  j = f.job; j.a = nullptr; expect(j, g::Reason::kAddressOverflow);
  j = f.job; j.a_memory.bytes = UINT64_MAX; expect(j, g::Reason::kSpan);
  j = f.job; j.a_memory = g::Memory(j.a, 512); expect(j, g::Reason::kSpan);
  j = f.job;
  j.a_memory.bytes = ((reinterpret_cast<uintptr_t>(j.a) + 512) & ~uintptr_t(3))
                     - j.a_memory.begin;
  expect(j, g::Reason::kSpan);  // Final boundary bytes also need mapped words.
  j = f.job;
  j.a_memory.begin = reinterpret_cast<uintptr_t>(j.a) & ~uintptr_t(3);
  j.a_memory.bytes = 516;
  expect(j, g::Reason::kOwnership);  // Word-readable, but CBO edge not owned.
  j = f.job; j.b_memory = g::Memory(j.b, 1024); expect(j, g::Reason::kSpan);
  j = f.job; j.c_memory = g::Memory(j.c, 2); expect(j, g::Reason::kSpan);
  j = f.job; j.has_bias = false; expect(j, g::Reason::kBias);
  j = f.job; j.bias_memory.bytes = 4; expect(j, g::Reason::kBias);
  j = f.job; j.bias = reinterpret_cast<const int32_t*>(
      reinterpret_cast<const int8_t*>(f.biases.data) + 1);
  expect(j, g::Reason::kBias);
  j = f.job; j.exclusive_c_lines = false; expect(j, g::Reason::kOwnership);
  j = f.job; j.c = const_cast<int8_t*>(j.a); j.c_memory = j.a_memory;
  expect(j, g::Reason::kAlias);
  j = f.job; j.shift = 30; expect(j, g::Reason::kArithmetic);
  f.biases.data[0] = INT32_MIN;
  expect(f.job, g::Reason::kArithmetic);
  f.biases.data[0] = 0;
  Fixture big(125, 64, 125);
  j = big.job; j.a_stride = UINT64_MAX; expect(j, g::Reason::kAddressOverflow);
  j = big.job; j.c_stride = UINT64_MAX; expect(j, g::Reason::kAddressOverflow);
  j = big.job; j.a_stride = UINT64_C(1) << 32; expect(j, g::Reason::kStride);
  CheckRejected<32>(f); CheckRejected<33>(f); CheckRejected<27>(f);
  CheckRejected<28>(f); CheckRejected<29>(f); CheckRejected<21>(f);
  std::puts("PASS GEMM invalid jobs, spans, word envelopes, ownership, overflow, arithmetic and all configuration failures");
}
inline void Run(int& fault, uint64_t& observed_runs) {
  const int shapes[][3] = {{125,512,512},{125,2048,512},{125,512,2048},
                          {1,512,512},{1,2,512},{125,125,64},{125,64,125},
                          {1,2048,512},{1,512,2048},{1,64,125}};
  for (const auto& shape : shapes) for (bool biased : {false, true}) {
    Fixture f(shape[0], shape[1], shape[2], biased);
    if (biased) {
      // A second, low-amplitude distribution keeps many results inside the
      // clamp, so equality also detects missing internal K slices/bias terms.
      for (int64_t r = 0; r < f.job.m; ++r)
        for (int64_t k = 0; k < f.job.k; ++k)
          f.a.data[r * f.job.a_stride + k] = (r * 7 + k * 3) % 17 - 8;
      for (int64_t n = 0; n < f.job.n; ++n)
        for (int64_t k = 0; k < f.job.k; ++k)
          f.b.data[n * f.job.k + k] = (n * 3 + k * 7) % 19 - 9;
      f.job.shift = -9;
    }
    // Offset extremes, positive shifts, both signed polarities and clamps.
    if (shape[0] == 1) { f.job.a_offset = 128; f.job.b_offset = -128;
                        f.job.shift = 2; }
    const auto expected = f.Expected();
    const auto a_before = f.a.storage, b_before = f.b.storage;
    const auto bias_before = f.biases.storage;
    const auto before = observed_runs;
    assert(g::Execute(f.job).success());
    assert(observed_runs == before + 1);
    f.CheckOutput(expected);
    assert(f.a.storage == a_before && f.b.storage == b_before);
    assert(f.biases.storage == bias_before);
    std::printf("PASS GEMM M%lld N%lld K%lld bias=%d one RUN, exact INT8, strides/guards\n",
                (long long)f.job.m, (long long)f.job.n, (long long)f.job.k, biased);
  }
  InvalidJobs();
  {
    // The arena may place adjacent live tensors in the same cache line.
    // Own/preserve the whole line while allowing disjoint mathematical bytes.
    Fixture f(1, 2, 512, false);
    Buffer shared(1024);
    f.job.c = shared.data + 14; f.job.a = shared.data + 16;
    f.job.c_memory = f.job.a_memory = shared.memory();
    for (int k = 0; k < 512; ++k) shared.data[16 + k] = k % 17 - 8;
    auto expected = shared.storage;
    Reference(f.job, expected.data() + (f.job.c - shared.storage.data()));
    assert(g::Execute(f.job).success());
    assert(shared.storage == expected);
    std::puts("PASS GEMM shared source/destination edge cache line, disjoint bytes and preserved neighbors");
  }
  for (int fail_after : {0, 1, 7}) {
    Fixture f(125, 125, 64);
    const auto expected = f.Expected();
    fault = fail_after;
    const auto before = observed_runs;
    assert(g::Execute(f.job).state == g::State::kPotentialPartialOutput);
    assert(observed_runs == before + 1 && f.c.storage != expected);
    // The caller's whole-matrix reference recovery, after Execute invalidates.
    Reference(f.job, f.job.c); g::RecordReference();
    f.CheckOutput(expected);
    fault = -1;
    assert(g::Execute(f.job).success()); f.CheckOutput(expected);
  }
  // Requantization boundary/tie cases compared with the active TFLM helper.
  Fixture scalar(1, 2, 512, false);
  for (int shift : {-31, -7, -1, 0, 2}) {
    scalar.job.shift = shift; scalar.job.minimum = -128; scalar.job.maximum = 127;
    for (int value : {-131071, -257, -3, -1, 0, 1, 3, 257, 131071}) {
      const int actual = tflite::MultiplyByQuantizedMultiplier(
          value, scalar.job.multiplier, shift) + scalar.job.zero_point;
      assert(Quantize(value, scalar.job) == std::max(-128, std::min(127, actual)));
    }
  }
  std::puts("PASS Phase 2 GEMM gate: ten shapes, independent arithmetic, failure propagation and whole-matrix recovery");
}
}  // namespace bert_gemm_v2_test
#endif
