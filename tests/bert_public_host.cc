#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "bert_matmul.h"
#include "model_io.h"
#include "public_testbench.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern "C" void DebugLog(const char* message) { std::fputs(message, stderr); }

namespace {
int depth, a_offset, b_offset;
int8_t a[bert_accel::kMaxDepth];
int8_t b[bert_accel::kLanes][bert_accel::kMaxDepth];
int32_t sums[bert_accel::kLanes];
int32_t bias[bert_accel::kLanes];
unsigned active_banks;
int32_t output_multiplier;
int output_shift, output_offset, output_min, output_max;
bool quant_valid;
int fail_writeback_after = -1;
uint64_t dots, fused_commands;
alignas(16) uint8_t arena[8000000];

uint64_t staged_groups = 0;

int SignedOffset(uint32_t value) {
  const int low = value & 511;
  return low >= 256 ? low - 512 : low;
}
}  // namespace

// Model the command interface. The separate Verilator test covers RTL and AXI.
uint32_t software_cfu_raw(uint32_t funct3, uint32_t command, CfuWord x,
                          CfuWord y) {
  assert(funct3 == 0);
  static int8_t staged[128][64];
  const auto quantize = [](unsigned bank) {
    const int32_t result = tflite::MultiplyByQuantizedMultiplier(
        sums[bank] + bias[bank], output_multiplier, output_shift) + output_offset;
    return static_cast<int8_t>(std::max(output_min, std::min(output_max, result)));
  };
  switch (command) {
    case 16:
      depth = x;
      active_banks = 0;
      a_offset = SignedOffset(y);
      b_offset = SignedOffset(y >> 9);
      return 0;
    case 17:
      active_banks = 0;
      std::memcpy(a, reinterpret_cast<const void*>(x), depth);
      return 0;
    case 18:
      assert(y < bert_accel::kLanes);
      active_banks = 0;
      std::memcpy(b[y], reinterpret_cast<const void*>(x), depth);
      return 0;
    case 19:
      assert(x < bert_accel::kLanes);
      for (unsigned lane = 0; lane <= x; ++lane) {
        int32_t sum = 0;
        for (int i = 0; i < depth; ++i) {
          sum += (a[i] + a_offset) * (b[lane][i] + b_offset);
        }
        sums[lane] = sum;
        ++dots;
      }
      active_banks = x + 1;
      return 0;
    case 20:
      assert(x < bert_accel::kLanes);
      return sums[x];
    case 21:
      output_multiplier = static_cast<int32_t>(x);
      output_shift = static_cast<int8_t>(y);
      output_offset = static_cast<int8_t>(y >> 8);
      output_min = static_cast<int8_t>(y >> 16);
      output_max = static_cast<int8_t>(y >> 24);
      quant_valid = output_multiplier >= 0 && output_shift >= -31 &&
                    output_shift <= 30 && output_min <= output_max;
      return !quant_valid;
    case 22:
      if (x >= bert_accel::kLanes) return 1;
      bias[x] = static_cast<int32_t>(y);
      return 0;
    case 23: {
      if (!quant_valid || y == 0 || y > active_banks) return 1;
      auto* output = reinterpret_cast<int8_t*>(x);
      if (fail_writeback_after == 0) {
        // Emulate a failed response after an observable partial write.
        output[0] = 99;
        return 1;
      }
      if (fail_writeback_after > 0) --fail_writeback_after;
      for (unsigned bank = 0; bank < y; ++bank) output[bank] = quantize(bank);
      return 0;
    }
    case 24:
      if (!quant_valid || depth <= 0 || y == 0 || y > bert_accel::kLanes) {
        return 1;
      }
      ++fused_commands;
      software_cfu_raw(0, 19, y - 1, 0);
      return software_cfu_raw(0, 23, x, y);
    case 25: {
      if (!quant_valid || depth <= 0 || x >= 2048 || y == 0 || y > 4) return 1;
      software_cfu_raw(0, 19, y - 1, 0);
      auto* group = staged[x >> 4] + (x & 15) * 4;
      for (unsigned bank = 0; bank < y; ++bank) group[bank] = quantize(bank);
      ++staged_groups;
      return 0;
    }
    case 26: {
      const unsigned length = y & 127;
      if (y >= 16384 || length == 0 || length > 64) return 1;
      auto* output = reinterpret_cast<int8_t*>(x);
      if (fail_writeback_after == 0) {
        output[0] = 99;
        return 1;
      }
      if (fail_writeback_after > 0) --fail_writeback_after;
      std::memcpy(output, staged[y >> 7], length);
      return 0;
    }
    default:
      assert(false && "unknown NPU command");
      return 1;
  }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int8_t lhs[] = {1, 2, 3, 4};
  const int8_t rhs[] = {2, 2, 2, 2};
  int8_t result[] = {91, 91, 91};
  assert(software_cfu_raw(0, 16, 4, 0) == 0);
  assert(software_cfu_raw(0, 17, reinterpret_cast<CfuWord>(lhs), 0) == 0);
  assert(software_cfu_raw(0, 18, reinterpret_cast<CfuWord>(rhs), 0) == 0);
  assert(software_cfu_raw(0, 19, 0, 0) == 0);
  assert(software_cfu_raw(0, 21, 1u << 30, 0x7f800000u) == 0);
  assert(software_cfu_raw(0, 22, 0, 2) == 0);
  assert(software_cfu_raw(0, 23, reinterpret_cast<CfuWord>(result + 1), 1) == 0);
  assert(result[0] == 91 && result[1] == 11 && result[2] == 91);
  assert(software_cfu_raw(0, 20, 0, 0) == 20);

  const int32_t input_dims[] = {2, 4}, filter_dims[] = {1, 4};
  const int32_t output_dims[] = {2, 1};
  const int8_t fc_input[] = {1, 2, 3, 4, -1, -2, -3, -4};
  const int32_t fc_bias[] = {2};
  int8_t fc_output[] = {91, 91};
  tflite::FullyConnectedParams fc_params{};
  fc_params.output_multiplier = 1 << 30;
  fc_params.quantized_activation_min = -128;
  fc_params.quantized_activation_max = 127;
  for (bool fused : {false, true}) {
    bert_accel::FusedWritebackMode() = fused;
    fc_output[0] = fc_output[1] = 91;
    const uint64_t before = fused_commands;
    fail_writeback_after = 1;
    bert_accel::WritebackCounters() = {};
    tflite::reference_integer_ops::FullyConnected(
        fc_params, tflite::RuntimeShape(2, input_dims), fc_input,
        tflite::RuntimeShape(2, filter_dims), rhs, tflite::RuntimeShape(1),
        fc_bias, tflite::RuntimeShape(2, output_dims), fc_output);
    assert(fail_writeback_after == 0);
    assert(fused_commands - before == (fused ? 2u : 0u));
    assert(bert_accel::WritebackCounters().failed == 1);
    assert(fc_output[0] == 11 && fc_output[1] == -9);
    fail_writeback_after = -1;
  }

  // Force an error after the first row was flushed, then verify that the
  // reference path replaces both rows, including the partial second write.
  const int32_t row_filter_dims[] = {5, 4}, row_output_dims[] = {2, 5};
  int8_t row_weights[20];
  int8_t row_output[10]{};
  std::fill_n(row_weights, 20, 2);
  bert_accel::RowWritebackMode() = true;
  bert_accel::WritebackCounters() = {};
  fail_writeback_after = 1;
  const uint64_t staged_before_error = staged_groups;
  tflite::reference_integer_ops::FullyConnected(
      fc_params, tflite::RuntimeShape(2, input_dims), fc_input,
      tflite::RuntimeShape(2, row_filter_dims), row_weights, tflite::RuntimeShape(1),
      nullptr, tflite::RuntimeShape(2, row_output_dims), row_output);
  assert(staged_groups - staged_before_error == 4);
  assert(fail_writeback_after == 0 && bert_accel::WritebackCounters().failed == 1);
  for (int i = 0; i < 10; ++i) assert(row_output[i] == (i < 5 ? 10 : -10));
  fail_writeback_after = -1;

  std::ifstream input(argv[1], std::ios::binary);
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
  if (bytes.empty()) return 2;
  const auto* model = tflite::GetModel(bytes.data());
  if (model->version() != TFLITE_SCHEMA_VERSION) return 2;
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) return 3;

  const size_t count = model_io_sample_count();
  assert(count == sizeof(public_golden_output) / sizeof(public_golden_output[0]));
  for (int mode = 0; mode < 3; ++mode) {
    const bool fused = mode == 1;
    const bool row_writeback = mode == 2;
    bert_accel::FusedWritebackMode() = fused;
    bert_accel::RowWritebackMode() = row_writeback;
    for (size_t sample = 0; sample < count; ++sample) {
      model_io_prepare_input(interpreter.input(0), sample);
      model_io_prepare_input(interpreter.input(1), sample);
      const uint64_t before = dots;
      const uint64_t fused_before = fused_commands;
      const uint64_t staged_before = staged_groups;
      bert_accel::WritebackCounters() = {};
      if (interpreter.Invoke() != kTfLiteOk) return 4;
      const auto* output = interpreter.output(0);
      if (output->type != kTfLiteFloat32 || output->bytes != 2 * sizeof(float)) return 5;
      for (int i = 0; i < 2; ++i) {
        const float delta = std::fabs(output->data.f[i] - public_golden_output[sample][i]);
        std::printf("Test %zu output %d: %.8f expected %.8f delta %.8f\n",
                    sample, i, output->data.f[i], public_golden_output[sample][i], delta);
        if (!(delta <= 1e-4f)) return 5;
      }
      std::printf("PASS public_test_%zu (%llu NPU dot products)\n", sample,
                  static_cast<unsigned long long>(dots - before));
      if (dots == before || (fused_commands > fused_before) != fused ||
          (staged_groups > staged_before) != row_writeback) return 6;
      const auto writeback = bert_accel::WritebackCounters();
      std::printf("NPU writeback matrices: %u complete, %u fallback\n",
                  writeback.completed, writeback.failed);
      if (writeback.completed == 0 || writeback.failed != 0) return 7;
    }
    std::printf("PASS %zu/%zu public cases through host NPU command model (%s)\n",
                count, count, row_writeback ? "row writeback" : (fused ? "fused" : "separate"));
  }
}
