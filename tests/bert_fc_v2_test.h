#ifndef TESTS_BERT_FC_V2_TEST_H_
#define TESTS_BERT_FC_V2_TEST_H_

#include "bert_gemm_v2_test.h"
// Compile the repository's ORIGINAL, unmodified FC reference under a distinct
// namespace. The production include resolves to the overlay. Neither oracle
// nor accelerated implementation is replaced by a copied expected algorithm.
#undef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FULLY_CONNECTED_H_
#define reference_integer_ops member2_original_integer_ops
#include "../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#undef reference_integer_ops

namespace bert_fc_v2_test {
namespace g = bert_accel::gemm_v2;
inline void Register(const bert_gemm_v2_test::Fixture& f) {
  const bert_gemm_v2_test::Buffer* buffers[] = {&f.a, &f.b, &f.c};
  for (unsigned i = 0; i < 3; ++i)
    bert_accel::SetHostMemory(i, buffers[i]->storage.data(), buffers[i]->storage.size());
  bert_accel::SetHostMemory(3, f.biases.storage.data(), f.biases.storage.size() * sizeof(int32_t));
}
inline tflite::FullyConnectedParams Params(const g::Job& j) {
  tflite::FullyConnectedParams p{};
  p.input_offset = j.a_offset; p.weights_offset = j.b_offset;
  p.output_multiplier = j.multiplier; p.output_shift = j.shift;
  p.output_offset = j.zero_point;
  p.quantized_activation_min = j.minimum; p.quantized_activation_max = j.maximum;
  return p;
}
inline void Invoke(const bert_gemm_v2_test::Fixture& f, int8_t* out, bool original) {
  const auto p = Params(f.job);
  const int32_t input[] = {1, int32_t(f.job.m), int32_t(f.job.k)};
  const int32_t filter[] = {int32_t(f.job.n), int32_t(f.job.k)};
  const int32_t output[] = {1, int32_t(f.job.m), int32_t(f.job.n)};
  const int32_t bias[] = {int32_t(f.job.n)};
  if (original) {
    tflite::member2_original_integer_ops::FullyConnected(
        p, tflite::RuntimeShape(3, input), f.job.a,
        tflite::RuntimeShape(2, filter), f.job.b, tflite::RuntimeShape(1, bias),
        f.job.bias, tflite::RuntimeShape(3, output), out);
  } else {
    tflite::reference_integer_ops::FullyConnected(
        p, tflite::RuntimeShape(3, input), f.job.a,
        tflite::RuntimeShape(2, filter), f.job.b, tflite::RuntimeShape(1, bias),
        f.job.bias, tflite::RuntimeShape(3, output), out);
  }
}
inline void Run(int& fault, uint64_t& observed) {
  bert_accel::V2FCMode() = true; bert_accel::V2BMMMode() = false;
  const int shapes[][3] = {{125,512,512},{125,2048,512},{125,512,2048},
                          {1,512,512},{1,2,512},{1,2048,512},{1,512,2048}};
  for (const auto& shape : shapes) for (bool biased : {true, false}) {
    bert_gemm_v2_test::Fixture f(shape[0], shape[1], shape[2], biased);
    // FC uses dense tensors and flattens both leading dimensions.
    for (int r = 0; r < shape[0]; ++r)
      for (int k = 0; k < shape[2]; ++k)
        f.a.data[r * shape[2] + k] = (r * 7 + k * 3) % 17 - 8;
    f.job.a_stride = f.job.k; f.job.c_stride = f.job.n;
    Register(f);
    auto expected = f.c.storage;
    Invoke(f, expected.data() + (f.c.data - f.c.storage.data()), true);
    g::Counters() = {};
    const auto before = observed;
    Invoke(f, f.job.c, false);
    assert(f.c.storage == expected && observed == before + 1);
    assert(g::Counters().successful == 1 && g::Counters().by_operator[1] == 1);
    assert(g::Counters().reference == 0 && g::Counters().legacy == 0);
    // Recover all rows after an early AND a later partial tile write error.
    if (biased && shape[0] == 125) for (int after : {0, 1}) {
      std::fill(f.c.storage.begin(), f.c.storage.end(), 83);
      fault = after; g::Counters() = {};
      Invoke(f, f.job.c, false);
      assert(f.c.storage == expected && g::Counters().run_failed == 1);
      assert(g::Counters().reference == 1 && g::Counters().legacy == 0);
      fault = -1;
    }
    std::printf("PASS FC M%d N%d K%d bias=%d original-reference equality, actual one-RUN v2\n",
                 shape[0], shape[1], shape[2], biased);
  }
  // Unsupported geometry must enter the existing complete FC reference loops.
  bert_gemm_v2_test::Fixture unsupported(2, 2, 512, false);
  unsupported.job.a_stride = 512; unsupported.job.c_stride = 2;
  Register(unsupported);
  auto expected = unsupported.c.storage;
  Invoke(unsupported, expected.data() + (unsupported.c.data - unsupported.c.storage.data()), true);
  g::Counters() = {};
  const auto before = observed;
  Invoke(unsupported, unsupported.job.c, false);
  assert(unsupported.c.storage == expected && observed == before);
  assert(g::Counters().reference == 1 && g::Counters().reasons[unsigned(g::Reason::kShape)] == 1);
  std::puts("PASS Phase 3 FC operator gate: expansion/contraction/full K/pooler/classifier/no bias/fallback/recovery");
}
}  // namespace bert_fc_v2_test
#endif
