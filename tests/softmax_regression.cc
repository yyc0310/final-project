#include <algorithm>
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
void CheckAgainstReference(const tflite::SoftmaxParams& params,
                           const tflite::RuntimeShape& shape,
                           const std::vector<Input>& input,
                           std::vector<Output>& expected,
                           std::vector<Output>& actual) {
  tflite::baseline_ops::Softmax(params, shape, input.data(), shape,
                              expected.data());
  tflite::reference_ops::Softmax(params, shape, input.data(), shape,
                               actual.data());
  assert(expected == actual);
}

tflite::SoftmaxParams MakeParams(double scale) {
  tflite::SoftmaxParams params{};
  tflite::PreprocessSoftmaxScaling(
      1.0, scale, 5, &params.input_multiplier, &params.input_left_shift);
  params.diff_min = -tflite::CalculateInputRadius(5, params.input_left_shift);
  return params;
}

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
    const auto params = MakeParams(scale);

    for (bool constant_row : {false, true}) {
      for (auto& value : input) {
        value = constant_row ? Input{0} : static_cast<Input>(values(rng));
      }
      CheckAgainstReference(params, shape, input, expected, actual);
    }
  }
}

void CheckAttentionRows() {
  constexpr int kRows = 8;
  constexpr int kDepth = 125;
  constexpr int kMasked = std::numeric_limits<int8_t>::min();
  constexpr int kMax = std::numeric_limits<int8_t>::max();
  const int32_t dims[] = {kRows, kDepth};
  const tflite::RuntimeShape shape(2, dims);
  std::vector<int8_t> expected(kRows * kDepth);
  std::vector<int8_t> actual(expected.size());

  for (double scale : {0.2, 0.9}) {
    const auto params = MakeParams(scale);
    assert(kMax + params.diff_min - 1 >= kMasked);
    assert(params.diff_min + 1 < 0);
    assert(kMasked - kMax < params.diff_min);

    std::vector<int8_t> single_valid(expected.size(), kMasked);
    std::vector<int8_t> tied_maxima(expected.size(), kMasked);
    std::vector<int8_t> cutoff(expected.size(), kMasked);
    for (int row = 0; row < kRows; ++row) {
      // Rotate the valid positions so the test covers both ends of a row.
      const int first = row * (kDepth - 1) / (kRows - 1);
      const int base = row * kDepth;
      single_valid[base + first] = kMax;
      cutoff[base + first] = kMax;
      for (int i = 0; i < 3; ++i) {
        tied_maxima[base + (first + i) % kDepth] = kMax;
        cutoff[base + (first + i + 1) % kDepth] =
            static_cast<int8_t>(kMax + params.diff_min + i - 1);
      }
    }
    CheckAgainstReference(params, shape, single_valid, expected, actual);
    CheckAgainstReference(params, shape, tied_maxima, expected, actual);
    CheckAgainstReference(params, shape, cutoff, expected, actual);
  }
}

template <class Input, class Output>
void CheckZeroCutoff(int rows, int depth) {
  const auto params = MakeParams(39.3);
  assert(params.diff_min == 0);
  const int32_t dims[] = {rows, depth};
  const tflite::RuntimeShape shape(2, dims);
  std::vector<Input> input(rows * depth, std::numeric_limits<Input>::min());
  std::vector<Output> expected(input.size());
  std::vector<Output> actual(input.size());
  for (int row = 0; row < rows; ++row) {
    const int count = row % depth + 1;
    for (int c = 0; c < count; ++c) {
      input[row * depth + (c + row) % depth] = std::numeric_limits<Input>::max();
    }
    // Exercise a late maximum and an all-minimum row.
    if (count == 1 && depth > 1) {
      input[row * depth + (row + 1) % depth] = std::numeric_limits<Input>::max();
      input[row * depth + row % depth] = std::numeric_limits<Input>::max() - 1;
    } else if (count == depth && row % 2 == 0) {
      std::fill_n(input.begin() + row * depth, depth,
                  std::numeric_limits<Input>::min());
    }
  }
  CheckAgainstReference(params, shape, input, expected, actual);
}

void CheckPackedZeroCutoff() {
  constexpr int kDepth = 125;
  constexpr int kRows = 128;
  const auto params = MakeParams(39.3);
  const int32_t dims[] = {kRows, kDepth};
  const tflite::RuntimeShape shape(2, dims);
  std::vector<int8_t> input(kRows * kDepth + 4);
  std::vector<int8_t> expected(input.size());
  std::vector<int8_t> actual(input.size());
  for (int in_offset = 0; in_offset < 4; ++in_offset) {
    for (int row = 0; row < kRows; ++row) {
      const int maximum = 127 - 2 * row;
      for (int c = 0; c < kDepth; ++c) {
        input[in_offset + row * kDepth + c] =
            c % 3 == 0 ? maximum : maximum - c % (maximum + 129);
      }
    }
    tflite::baseline_ops::Softmax(params, shape, input.data() + in_offset,
                                 shape, expected.data());
    for (int out_offset = 0; out_offset < 4; ++out_offset) {
      std::fill(actual.begin(), actual.end(), -42);
      tflite::reference_ops::Softmax(params, shape, input.data() + in_offset,
                                    shape, actual.data() + out_offset);
      assert(std::equal(expected.begin(), expected.begin() + kRows * kDepth,
                        actual.begin() + out_offset));
      assert(std::all_of(actual.begin(), actual.begin() + out_offset,
                         [](int8_t value) { return value == -42; }));
      assert(std::all_of(actual.begin() + out_offset + kRows * kDepth, actual.end(),
                         [](int8_t value) { return value == -42; }));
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
  CheckAttentionRows();
  for (int depth : {1, 31, 125, 256, 257}) {
    CheckZeroCutoff<int8_t, int8_t>(depth, depth);
    CheckZeroCutoff<uint8_t, uint8_t>(depth, depth);
  }
  CheckZeroCutoff<int8_t, int8_t>(124, 125);
  CheckZeroCutoff<int8_t, int16_t>(125, 125);
  CheckPackedZeroCutoff();
  std::puts("All 394 Softmax comparisons matched element for element.");
}
