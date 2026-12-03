#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"

#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
#define reference_integer_ops baseline_integer_ops
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#undef reference_integer_ops

namespace {

void Check(int count, const tflite::ArithmeticParams& params) {
  const int32_t dims[] = {count};
  const tflite::RuntimeShape shape(1, dims);
  std::vector<int8_t> lhs(count), rhs(count), expected(count), actual(count);
  for (int i = 0; i < count; ++i) {
    lhs[i] = i / 256 - 128;
    rhs[i] = i % 256 - 128;
  }
  tflite::baseline_integer_ops::Add(params, shape, lhs.data(), shape, rhs.data(),
                                  shape, expected.data());
  tflite::reference_integer_ops::Add(params, shape, lhs.data(), shape, rhs.data(),
                                   shape, actual.data());
  assert(expected == actual);

  actual = lhs;
  tflite::reference_integer_ops::Add(params, shape, actual.data(), shape,
                                   rhs.data(), shape, actual.data());
  assert(expected == actual);

  actual = rhs;
  tflite::reference_integer_ops::Add(params, shape, lhs.data(), shape,
                                   actual.data(), shape, actual.data());
  assert(expected == actual);
}

}  // namespace

int main() {
  tflite::ArithmeticParams params{};
  params.left_shift = 20;
  for (int zero_point : {-128, -17, 0, 127}) {
    params.input1_offset = -zero_point;
    params.input2_offset = zero_point + 1;
    params.output_offset = zero_point;
    for (double scale : {0.001, 0.125, 0.5}) {
      tflite::QuantizeMultiplierSmallerThanOneExp(
          scale, &params.input1_multiplier, &params.input1_shift);
      tflite::QuantizeMultiplierSmallerThanOneExp(
          0.5, &params.input2_multiplier, &params.input2_shift);
      tflite::QuantizeMultiplierSmallerThanOneExp(
          0.000007, &params.output_multiplier, &params.output_shift);
      for (int activation_min : {-128, -17}) {
        params.quantized_activation_min = activation_min;
        params.quantized_activation_max = activation_min == -128 ? 127 : 42;
        for (int count : {1023, 1024, 1025, 65536}) {
          Check(count, params);
        }
      }
    }
  }
  std::puts("All 288 INT8 ADD comparisons matched element for element.");
}
