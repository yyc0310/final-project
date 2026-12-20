#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/kernels/internal/reference/transpose.h"

#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_REDUCE_H_
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_TRANSPOSE_H_
#define IsFirstReduction BaselineIsFirstReduction
#define reference_ops baseline_ops
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/reduce.h"
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/transpose.h"
#undef reference_ops
#undef IsFirstReduction

namespace {

void CheckTranspose(int rows, int columns, int depth, int offset) {
  const int32_t in_dims[] = {2, rows, columns, depth};
  const int32_t out_dims[] = {2, columns, rows, depth};
  const tflite::RuntimeShape input_shape(4, in_dims);
  const tflite::RuntimeShape output_shape(4, out_dims);
  tflite::TransposeParams params{4, {0, 2, 1, 3}};
  const int size = input_shape.FlatSize();
  std::vector<int8_t> input(size + offset), expected(size + offset),
      actual(size + offset);
  for (int i = 0; i < size; ++i) {
    input[i + offset] = (i * 11 + i / depth) % 256 - 128;
  }
  tflite::baseline_ops::Transpose(params, input_shape, input.data() + offset,
                                  output_shape, expected.data() + offset);
  tflite::reference_ops::Transpose(params, input_shape, input.data() + offset,
                                   output_shape, actual.data() + offset);
  assert(expected == actual);
}

void CheckMean(int depth, int axis, bool keep_dims, int offset = 0) {
  const int in_dims[] = {1, 125, depth};
  const int out_dims[] = {1, 125, 1};
  const int output_rank = keep_dims ? 3 : 2;
  std::vector<int8_t> input(125 * depth + offset), expected(125), actual(125);
  for (int i = 0; i < 125 * depth; ++i) {
    const int row = i / depth;
    input[i + offset] = row == 0 ? -128 : row == 1 ? 127 :
                        (i * 13 + row) % 256 - 128;
  }
  int index[3], resolved[1];
  int32_t sums[125];
  assert((tflite::baseline_ops::Mean<int8_t, int32_t>(
      input.data() + offset, in_dims, 3, expected.data(), out_dims, output_rank, &axis, 1,
      keep_dims, index, resolved, sums)));
  assert((tflite::reference_ops::Mean<int8_t, int32_t>(
      input.data() + offset, in_dims, 3, actual.data(), out_dims, output_rank, &axis, 1,
      keep_dims, index, resolved, sums)));
  assert(expected == actual);

  assert((tflite::baseline_ops::QuantizedMeanOrSum<int8_t, int32_t>(
      input.data() + offset, -13, 0.02f, in_dims, 3, expected.data(), 17, 0.003f,
      out_dims, output_rank, &axis, 1, keep_dims, index, resolved, sums, false)));
  assert((tflite::reference_ops::QuantizedMeanOrSum<int8_t, int32_t>(
      input.data() + offset, -13, 0.02f, in_dims, 3, actual.data(), 17, 0.003f,
      out_dims, output_rank, &axis, 1, keep_dims, index, resolved, sums, false)));
  assert(expected == actual);
}

}  // namespace

int main() {
  for (int depth : {63, 64}) {
    for (int offset : {0, 1}) {
      CheckTranspose(125, 8, depth, offset);
      CheckTranspose(8, 125, depth, offset);
    }
  }
  for (int depth : {511, 512}) {
    for (bool keep_dims : {false, true}) {
      CheckMean(depth, 2, keep_dims);
      CheckMean(depth, -1, keep_dims);
    }
  }
  for (int offset : {1, 2, 3}) {
    CheckMean(512, 2, true, offset);
  }
  std::puts("All 30 Transpose and Mean comparisons matched element for element.");
}
