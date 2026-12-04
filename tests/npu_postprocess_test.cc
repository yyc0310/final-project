#include "Vnpu_quantized_postprocess.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/common.h"

struct Sample {
  int32_t accumulator;
  int32_t bias;
  int32_t multiplier;
  int shift;
  int offset;
  int lower;
  int upper;
};

int8_t Reference(const Sample& s) {
  const int32_t value = tflite::MultiplyByQuantizedMultiplier(
      s.accumulator + s.bias, s.multiplier, s.shift) + s.offset;
  return static_cast<int8_t>(std::max(s.lower, std::min(s.upper, value)));
}

void SetInput(Vnpu_quantized_postprocess& dut, const Sample& s) {
  dut.in_accumulator = s.accumulator;
  dut.in_bias = s.bias;
  dut.in_multiplier = s.multiplier;
  dut.in_shift = static_cast<unsigned>(s.shift) & 63u;
  dut.in_output_offset = s.offset;
  dut.in_activation_min = s.lower;
  dut.in_activation_max = s.upper;
}

void Tick(Vnpu_quantized_postprocess& dut) {
  dut.clk = 1;
  dut.eval();
  dut.clk = 0;
  dut.eval();
}

int main() {
  std::mt19937 rng(125);
  std::vector<Sample> samples;
  for (int value = -512; value <= 512; ++value) {
    for (int shift : {-31, -7, -2, -1, 0, 1, 4}) {
      samples.push_back({value, 0, 1 << 30, shift, 0, -128, 127});
    }
  }
  samples.push_back({std::numeric_limits<int32_t>::min(), 0,
                     std::numeric_limits<int32_t>::max(), 0, 0, -128, 127});
  samples.push_back({std::numeric_limits<int32_t>::max(), 0,
                     std::numeric_limits<int32_t>::max(), 0, 0, -128, 127});
  for (int i = 0; i < 10000; ++i) {
    const int shift = static_cast<int>(rng() % 62) - 31;
    const int32_t accumulator = static_cast<int32_t>(rng() % 2000001) - 1000000;
    const int32_t bias = static_cast<int32_t>(rng() % 20001) - 10000;
    const int64_t divisor = int64_t{1} << std::max(0, shift);
    const int bound_a = static_cast<int>(rng() % 256) - 128;
    const int bound_b = static_cast<int>(rng() % 256) - 128;
    samples.push_back({static_cast<int32_t>(accumulator / divisor),
                       static_cast<int32_t>(bias / divisor),
                       static_cast<int32_t>(rng() & 0x7fffffffu), shift,
                       static_cast<int>(rng() % 256) - 128,
                       std::min(bound_a, bound_b), std::max(bound_a, bound_b)});
  }

  Vnpu_quantized_postprocess dut;
  dut.clk = 0;
  dut.rst_n = 0;
  dut.in_valid = 0;
  dut.out_ready = 0;
  Tick(dut);
  dut.rst_n = 1;

  size_t sent = 0, received = 0;
  bool stalled = false;
  uint8_t stalled_data = 0;
  for (size_t cycle = 0; received < samples.size(); ++cycle) {
    assert(cycle < samples.size() * 8);
    dut.in_valid = sent < samples.size();
    if (dut.in_valid) SetInput(dut, samples[sent]);
    dut.out_ready = rng() % 4 != 0;
    dut.eval();

    if (stalled) {
      assert(dut.out_valid && dut.out_data == stalled_data);
    }
    stalled = dut.out_valid && !dut.out_ready;
    stalled_data = dut.out_data;
    if (dut.in_valid && dut.in_ready) ++sent;
    if (dut.out_valid && dut.out_ready) {
      assert(received < sent);
      const auto expected = static_cast<uint8_t>(Reference(samples[received]));
      if (dut.out_data != expected) {
        std::fprintf(stderr, "sample %zu: expected 0x%02x, got 0x%02x\n",
                     received, unsigned(expected), unsigned(dut.out_data));
        return 1;
      }
      ++received;
    }
    Tick(dut);
  }
  assert(sent == samples.size() && !dut.out_valid);

  // A reset discards pending outputs even when the consumer is stalled.
  dut.in_valid = 1;
  dut.out_ready = 0;
  for (int i = 0; i < 5; ++i) Tick(dut);
  assert(dut.out_valid && !dut.in_ready);
  dut.in_valid = 0;
  dut.rst_n = 0;
  Tick(dut);
  assert(!dut.out_valid);
  dut.rst_n = 1;
  dut.out_ready = 1;
  for (int i = 0; i < 5; ++i) {
    Tick(dut);
    assert(!dut.out_valid);
  }
  std::printf("PASS %zu TFLM post-processing comparisons, stalls and reset\n",
              received);
}
