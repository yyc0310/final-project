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
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern "C" void DebugLog(const char* message) { std::fputs(message, stderr); }

namespace {
int depth, a_offset, b_offset;
int8_t a[bert_accel::kMaxDepth];
int8_t b[bert_accel::kLanes][bert_accel::kMaxDepth];
int32_t sums[bert_accel::kLanes];
uint64_t dots;
alignas(16) uint8_t arena[8000000];

int SignedOffset(uint32_t value) {
  const int low = value & 511;
  return low >= 256 ? low - 512 : low;
}
}  // namespace

// Model the command interface. The separate Verilator test covers RTL and AXI.
uint32_t software_cfu_raw(uint32_t funct3, uint32_t command, CfuWord x,
                          CfuWord y) {
  assert(funct3 == 0);
  switch (command) {
    case 16:
      depth = x;
      a_offset = SignedOffset(y);
      b_offset = SignedOffset(y >> 9);
      return 0;
    case 17:
      std::memcpy(a, reinterpret_cast<const void*>(x), depth);
      return 0;
    case 18:
      assert(y < bert_accel::kLanes);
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
      return 0;
    case 20:
      assert(x < bert_accel::kLanes);
      return sums[x];
    default:
      assert(false && "unknown NPU command");
      return 1;
  }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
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
  for (size_t sample = 0; sample < count; ++sample) {
    model_io_prepare_input(interpreter.input(0), sample);
    model_io_prepare_input(interpreter.input(1), sample);
    const uint64_t before = dots;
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
    if (dots == before) return 6;
  }
  std::printf("PASS %zu/%zu public cases through host NPU command model\n", count, count);
}
