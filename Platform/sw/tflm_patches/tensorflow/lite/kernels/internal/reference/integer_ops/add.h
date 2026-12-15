/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_

#include <algorithm>
#include <limits>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

#ifndef BERT_USE_NPU_ADD
#define BERT_USE_NPU_ADD 0
#endif

#if BERT_USE_NPU_ADD
#include "bert_elemwise.h"
#endif

namespace tflite {
namespace reference_integer_ops {

inline void CheckArithmeticParams(const ArithmeticParams& params) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  // Input offset is negative input zero point. Activation tensors are
  // asymmetric quantized so they span the full int8 range.
  TFLITE_DCHECK_GE(-params.input1_offset, std::numeric_limits<int8_t>::min());
  TFLITE_DCHECK_GE(-params.input2_offset, std::numeric_limits<int8_t>::min());
  TFLITE_DCHECK_LE(-params.input1_offset, std::numeric_limits<int8_t>::max());
  TFLITE_DCHECK_LE(-params.input2_offset, std::numeric_limits<int8_t>::max());
}

inline void ElementWise(
    int size, const ArithmeticParams& params, const int8_t* input1_data,
    const int8_t* input2_data, int8_t* output_data,
    void (*check_arithmetic_params)(const ArithmeticParams&),
    int8_t (*binary_func)(int8_t, int8_t, const ArithmeticParams&)) {
  CheckArithmeticParams(params);
  for (int i = 0; i < size; ++i) {
    output_data[i] = binary_func(input1_data[i], input2_data[i], params);
  }
}

inline void BroadcastBinaryFunction4DSlow(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const int8_t* input1_data, const RuntimeShape& input2_shape,
    const int8_t* input2_data, const RuntimeShape& output_shape,
    int8_t* output_data,
    void (*check_arithmetic_params)(const ArithmeticParams&),
    int8_t (*binary_func)(int8_t, int8_t, const ArithmeticParams&)) {
  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, output_shape);

  // In Tensorflow, the dimensions are canonically named (batch_number, row,
  // col, channel), with extents (batches, height, width, depth), with the
  // trailing dimension changing most rapidly (channels has the smallest stride,
  // typically 1 element).
  //
  // In generated C code, we store arrays with the dimensions reversed. The
  // first dimension has smallest stride.
  //
  // We name our variables by their Tensorflow convention, but generate C code
  // nesting loops such that the innermost loop has the smallest stride for the
  // best cache behavior.
  for (int b = 0; b < extended_output_shape.Dims(0); ++b) {
    for (int y = 0; y < extended_output_shape.Dims(1); ++y) {
      for (int x = 0; x < extended_output_shape.Dims(2); ++x) {
        for (int c = 0; c < extended_output_shape.Dims(3); ++c) {
          output_data[Offset(extended_output_shape, b, y, x, c)] = binary_func(
              input1_data[SubscriptToIndex(desc1, b, y, x, c)],
              input2_data[SubscriptToIndex(desc2, b, y, x, c)], params);
        }
      }
    }
  }
}

inline int32_t ScaleAddInput(int8_t value, int32_t offset, int32_t multiplier,
                             int shift, int32_t left_shift) {
  const int32_t shifted = (offset + value) * (1 << left_shift);
  return MultiplyByQuantizedMultiplierSmallerThanOneExp(shifted, multiplier,
                                                        shift);
}

inline int8_t RequantizeAdd(int32_t sum, const ArithmeticParams& params) {
  const int32_t raw_output =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          sum, params.output_multiplier, params.output_shift) +
      params.output_offset;
  return static_cast<int8_t>(
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output)));
}

inline int8_t AddFunc(int8_t x, int8_t y, const ArithmeticParams& params) {
  const int32_t lhs = ScaleAddInput(x, params.input1_offset,
                                   params.input1_multiplier, params.input1_shift,
                                   params.left_shift);
  const int32_t rhs = ScaleAddInput(y, params.input2_offset,
                                   params.input2_multiplier, params.input2_shift,
                                   params.left_shift);
  return RequantizeAdd(lhs + rhs, params);
}

// Element-wise add that can often be used for inner loop of broadcast add as
// well as the non-broadcast add.
inline void AddElementwise(int size, const ArithmeticParams& params,
                           const int8_t* input1_data, const int8_t* input2_data,
                           int8_t* output_data) {
  ElementWise(size, params, input1_data, input2_data, output_data,
              CheckArithmeticParams, AddFunc);
}

inline void Add(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int8_t* input1_data,
                const RuntimeShape& input2_shape, const int8_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  CheckArithmeticParams(params);

  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

#if BERT_USE_NPU_ADD
  if (bert_accel::elemwise::TryAddInt8Contiguous(
          flat_size, params, input1_data, input2_data, output_data)) {
    return;
  }
#endif

  // Amortize two 256-entry tables over large, contiguous INT8 additions.
  if (flat_size < 1024) {
    AddElementwise(flat_size, params, input1_data, input2_data, output_data);
    return;
  }

  int32_t lhs_scale[256];
  int32_t rhs_scale[256];
  for (int value = -128; value <= 127; ++value) {
    const auto input = static_cast<int8_t>(value);
    const auto index = static_cast<uint8_t>(input);
    lhs_scale[index] = ScaleAddInput(input, params.input1_offset,
                                     params.input1_multiplier, params.input1_shift,
                                     params.left_shift);
    rhs_scale[index] = ScaleAddInput(input, params.input2_offset,
                                     params.input2_multiplier, params.input2_shift,
                                     params.left_shift);
  }
  for (int i = 0; i < flat_size; ++i) {
    const int32_t sum = lhs_scale[static_cast<uint8_t>(input1_data[i])] +
                        rhs_scale[static_cast<uint8_t>(input2_data[i])];
    output_data[i] = RequantizeAdd(sum, params);
  }
}

inline void BroadcastAdd4DSlow(const ArithmeticParams& params,
                               const RuntimeShape& input1_shape,
                               const int8_t* input1_data,
                               const RuntimeShape& input2_shape,
                               const int8_t* input2_data,
                               const RuntimeShape& output_shape,
                               int8_t* output_data) {
#if BERT_USE_NPU_ADD
  if (bert_accel::elemwise::TryAddInt8Broadcast(
          params, input1_shape, input1_data, input2_shape, input2_data,
          output_shape, output_data)) {
    return;
  }
#endif
  const int size = output_shape.FlatSize();
  if (size >= 1024) {
    const int lhs_size = input1_shape.FlatSize();
    const int rhs_size = input2_shape.FlatSize();
    if ((lhs_size == 1 && rhs_size == size) ||
        (rhs_size == 1 && lhs_size == size)) {
      CheckArithmeticParams(params);
      const bool lhs_scalar = lhs_size == 1;
      const int8_t scalar = lhs_scalar ? input1_data[0] : input2_data[0];
      const int8_t* dense = lhs_scalar ? input2_data : input1_data;
      int8_t table[256];
      for (int value = -128; value <= 127; ++value) {
        const auto input = static_cast<int8_t>(value);
        table[static_cast<uint8_t>(input)] = lhs_scalar
            ? AddFunc(scalar, input, params) : AddFunc(input, scalar, params);
      }
      for (int i = 0; i < size; ++i) {
        output_data[i] = table[static_cast<uint8_t>(dense[i])];
      }
      return;
    }

    if (input1_shape == output_shape && output_shape.DimensionsCount() == 4 &&
        input2_shape.DimensionsCount() == 4 && input2_shape.Dims(0) == 1 &&
        input2_shape.Dims(1) == 1 && input2_shape.Dims(2) == 1 &&
        input2_shape.Dims(3) == 125 && output_shape.Dims(3) == 125) {
      CheckArithmeticParams(params);
      int32_t lhs_scale[256];
      int32_t rhs_scale[125];
      for (int value = -128; value <= 127; ++value) {
        const auto input = static_cast<int8_t>(value);
        lhs_scale[static_cast<uint8_t>(input)] = ScaleAddInput(
            input, params.input1_offset, params.input1_multiplier,
            params.input1_shift, params.left_shift);
      }
      for (int col = 0; col < 125; ++col) {
        rhs_scale[col] = ScaleAddInput(
            input2_data[col], params.input2_offset, params.input2_multiplier,
            params.input2_shift, params.left_shift);
      }
      for (int row = 0; row < size; row += 125) {
        for (int col = 0; col < 125; ++col) {
          const int i = row + col;
          output_data[i] = RequantizeAdd(
              lhs_scale[static_cast<uint8_t>(input1_data[i])] + rhs_scale[col],
              params);
        }
      }
      return;
    }
  }
  BroadcastBinaryFunction4DSlow(params, input1_shape, input1_data, input2_shape,
                                input2_data, output_shape, output_data,
                                CheckArithmeticParams, AddFunc);
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
