/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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

#include <algorithm>
#include <cmath>

#include "tensorflow/lite/kernels/internal/reference/reduce.h"

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {

void* InitReduce(TfLiteContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataReduce));
}

TfLiteStatus PrepareMax(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMaxHelper(context, node,
                          static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus PrepareMeanOrSum(TfLiteContext* context, TfLiteNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus EvalMean(TfLiteContext* context, TfLiteNode* node) {
  return EvalMeanHelper(context, node,
                        static_cast<OpDataReduce*>(node->user_data));
}

TfLiteStatus EvalMax(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMaxHelper(context, node, op_data);
}

TfLiteStatus EvalSum(TfLiteContext* context, TfLiteNode* node) {
  return EvalSumHelper(context, node,
                       static_cast<OpDataReduce*>(node->user_data));
}

namespace {

constexpr int kMeanDepth = 512;
constexpr int kMinSum = -128 * kMeanDepth;
constexpr int kMaxSum = 127 * kMeanDepth;
constexpr int kThresholdCount = 255;

struct MeanData {
  OpDataReduce reduce;
  int32_t* thresholds;
};

void* InitMean(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(MeanData));
}

TfLiteStatus PrepareInt8MeanThresholds(TfLiteContext* context, TfLiteNode* node) {
  auto* data = static_cast<MeanData*>(node->user_data);
  TF_LITE_ENSURE(context, data != nullptr);
  data->thresholds = nullptr;
  TF_LITE_ENSURE_OK(context, PrepareMeanOrSumHelper(context, node, &data->reduce));

  auto* micro_context = GetMicroContext(context);
  auto* axis = micro_context->AllocateTempInputTensor(node, 1);
  const auto* input = micro::GetEvalInput(context, node, 0);
  const auto* output = micro::GetEvalOutput(context, node, 0);
  const bool enabled = axis && axis->allocation_type == kTfLiteMmapRo &&
      axis->data.i32 && data->reduce.num_axis == 1 &&
      (axis->data.i32[0] == 2 || axis->data.i32[0] == -1) &&
      input->type == kTfLiteInt8 && output->type == kTfLiteInt8 &&
      input->dims->size == 3 && input->dims->data[2] == kMeanDepth &&
      (output->dims->size == 2 ||
       (output->dims->size == 3 && output->dims->data[2] == 1)) &&
      input->dims->data[0] == output->dims->data[0] &&
      input->dims->data[1] == output->dims->data[1] &&
      data->reduce.input_scale > 0 && data->reduce.output_scale > 0 &&
      (data->reduce.input_scale != data->reduce.output_scale ||
       data->reduce.input_zp != data->reduce.output_zp);
  if (axis) micro_context->DeallocateTempTfLiteTensor(axis);
  if (!enabled) return kTfLiteOk;

  const float scale = data->reduce.input_scale / data->reduce.output_scale;
  const float bias = -data->reduce.input_zp * scale;
  if (scale <= 0 || !std::isfinite(scale * 128 + std::abs(bias))) return kTfLiteOk;

  data->thresholds = static_cast<int32_t*>(context->AllocatePersistentBuffer(
      context, kThresholdCount * sizeof(int32_t)));
  if (!data->thresholds) return kTfLiteOk;

  // Locate the first sum reaching each output code using the reference
  // floating-point expression. A threshold outside the sum range is a sentinel.
  for (int code = -127; code <= 127; ++code) {
    int lo = kMinSum;
    int hi = kMaxSum + 1;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      const float mean = static_cast<float>(mid) / kMeanDepth;
      const float value = TfLiteRound(mean * scale + bias) + data->reduce.output_zp;
      if (value < code) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    data->thresholds[code + 127] = lo;
  }
  return kTfLiteOk;
}

TfLiteStatus EvalInt8MeanThresholds(TfLiteContext* context, TfLiteNode* node) {
  auto* data = static_cast<MeanData*>(node->user_data);
  if (!data->thresholds) return EvalMeanHelper(context, node, &data->reduce);

  const auto* input = micro::GetEvalInput(context, node, 0);
  auto* output = micro::GetEvalOutput(context, node, 0);
  auto* sums = static_cast<int32_t*>(
      context->GetScratchBuffer(context, data->reduce.temp_buffer_idx));
  const int count = output->dims->data[0] * output->dims->data[1];
  std::fill_n(sums, count, 0);
  const int axis = 2;
  int input_iter[3];
  TF_LITE_ENSURE(context, reference_ops::ReduceSumImpl(
      micro::GetTensorData<int8_t>(input), input->dims->data, output->dims->data,
      input->dims->size, output->dims->size, &axis, 1, input_iter, sums));
  auto* result = micro::GetTensorData<int8_t>(output);
  for (int i = 0; i < count; ++i) {
    const auto* upper = std::upper_bound(
        data->thresholds, data->thresholds + kThresholdCount, sums[i]);
    result[i] = static_cast<int8_t>(-128 + (upper - data->thresholds));
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_MEAN() {
  return tflite::micro::RegisterOp(
      InitMean, PrepareInt8MeanThresholds, EvalInt8MeanThresholds);
}

TfLiteRegistration Register_REDUCE_MAX() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMax, EvalMax);
}
/*
TfLiteRegistration Register_SUM() {
  return tflite::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalSum);
}
*/
TfLiteRegistration Register_SUM() {
  return {/*init=*/InitReduce,
          /*free=*/nullptr,
          /*prepare=*/PrepareMeanOrSum,
          /*invoke=*/EvalSum,
          /*profiling_string=*/nullptr,
          /*builtin_code=*/0,
          /*custom_name=*/nullptr,
          /*version=*/0};
}


}  // namespace tflite
