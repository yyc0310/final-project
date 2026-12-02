#include <cassert>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/reference/softmax.h"

// Compile the unchanged upstream kernel under a separate namespace.
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_
#define reference_ops baseline_ops
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/softmax.h"
#undef reference_ops

namespace {

template <class Input, class Output>
void CheckShape(int rows, int depth, std::mt19937& rng) {
  const int32_t dims[] = {rows, depth};
  const tflite::RuntimeShape shape(2, dims);
  std::vector<Input> input(rows * depth);
  std::vector<Output> expected(input.size());
  std::vector<Output> actual(input.size());
  std::uniform_int_distribution<int> values(std::numeric_limits<Input>::min(),
                                             std::numeric_limits<Input>::max());
  for (double scale : {0.001, 0.02, 0.2, 0.9}) {
    tflite::SoftmaxParams params{};
    tflite::PreprocessSoftmaxScaling(
        1.0, scale, 5, &params.input_multiplier, &params.input_left_shift);
    params.diff_min = -tflite::CalculateInputRadius(5, params.input_left_shift);

    for (bool constant_row : {false, true}) {
      for (auto& value : input) {
        value = constant_row ? Input{0} : static_cast<Input>(values(rng));
      }
      tflite::baseline_ops::Softmax(params, shape, input.data(), shape,
                                  expected.data());
      tflite::reference_ops::Softmax(params, shape, input.data(), shape,
                                   actual.data());
      assert(expected == actual);
    }
  }
}

}  // namespace

int main() {
  std::mt19937 rng(123);
  // Exercise the BERT shape and both sides of the lookup-table thresholds.
  for (int rows : {7, 8, 1000}) {
    for (int depth : {31, 32, 125, 256, 257}) {
      CheckShape<int8_t, int8_t>(rows, depth, rng);
      CheckShape<int8_t, int16_t>(rows, depth, rng);
      CheckShape<uint8_t, uint8_t>(rows, depth, rng);
    }
  }
  std::puts("All 360 Softmax comparisons matched element for element.");
}
