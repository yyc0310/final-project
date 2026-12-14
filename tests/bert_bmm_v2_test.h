#ifndef TESTS_BERT_BMM_V2_TEST_H_
#define TESTS_BERT_BMM_V2_TEST_H_

#include "bert_gemm_v2_test.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

namespace bert_bmm_v2_test {
namespace g = bert_accel::gemm_v2;
inline flatbuffers::Offset<tflite::Tensor> Tensor(
    flatbuffers::FlatBufferBuilder& f, const std::vector<int32_t>& dims,
    float scale, int64_t zero) {
  const auto q = tflite::CreateQuantizationParameters(f, 0, 0,
      f.CreateVector(std::vector<float>{scale}),
      f.CreateVector(std::vector<int64_t>{zero}));
  return tflite::CreateTensor(f, f.CreateVector(dims), tflite::TensorType_INT8, 0, 0, q);
}

// Build a real micro-kernel invocation so adj flags, dynamic transpose buffers,
// reversed reference naming and broadcasts are tested through active Eval.
inline void Check(int m, int n, int k, bool adj_x, bool adj_y,
                  int a_heads, int b_heads, bool eligible, int& fault,
                  uint64_t& observed) {
  const int heads = std::max(a_heads, b_heads);
  // This repository's embedded FlatBuffers helpers require an explicit
  // allocator; their null-default allocation path is intentionally unused.
  flatbuffers::DefaultAllocator allocator;
  flatbuffers::FlatBufferBuilder f(1024, &allocator);
  const std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
    Tensor(f, {1,a_heads,adj_x?k:m,adj_x?m:k}, 0.0625f, -5),
    Tensor(f, {1,b_heads,adj_y?n:k,adj_y?k:n}, 0.0625f, 7),
    Tensor(f, {1,heads,m,n}, 0.25f, -3)};
  const auto options = tflite::CreateBatchMatMulOptions(f, adj_x, adj_y);
  const auto op = tflite::CreateOperator(f, 0,
      f.CreateVector(std::vector<int32_t>{0,1}),
      f.CreateVector(std::vector<int32_t>{2}),
      tflite::BuiltinOptions_BatchMatMulOptions, options.Union());
  const auto graph = tflite::CreateSubGraph(f, f.CreateVector(tensors),
      f.CreateVector(std::vector<int32_t>{0,1}), f.CreateVector(std::vector<int32_t>{2}),
      f.CreateVector(std::vector<flatbuffers::Offset<tflite::Operator>>{op}));
  const auto code = tflite::CreateOperatorCode(f, 126, 0, 1, tflite::BuiltinOperator_BATCH_MATMUL);
  const auto empty = tflite::CreateBuffer(f);
  const auto model = tflite::CreateModel(f, TFLITE_SCHEMA_VERSION,
      f.CreateVector(std::vector<flatbuffers::Offset<tflite::OperatorCode>>{code}),
      f.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{graph}), 0,
      f.CreateVector(std::vector<flatbuffers::Offset<tflite::Buffer>>{empty}));
  tflite::FinishModelBuffer(f, model);
  bert_gemm_v2_test::Buffer arena(8000000);
  for (unsigned i = 0; i < 8; ++i) bert_accel::SetHostMemory(i, nullptr, 0);
  bert_accel::SetHostMemory(0, arena.data, 8000000);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(tflite::GetModel(f.GetBufferPointer()),
                                       resolver, reinterpret_cast<uint8_t*>(arena.data), 8000000);
  assert(interpreter.AllocateTensors() == kTfLiteOk);
  auto* a = interpreter.input(0)->data.int8;
  auto* b = interpreter.input(1)->data.int8;
  auto* c = interpreter.output(0)->data.int8;
  g::Job q;
  q.multiplier = 1 << 30; q.shift = -5; q.zero_point = -3;
  std::vector<int8_t> expected(size_t(heads) * m * n);
  for (int iteration = 0; iteration < 2; ++iteration) {
    for (int i = 0; i < a_heads * m * k; ++i) a[i] = -5 + (i * 3 + iteration * 7) % 17 - 8;
    for (int i = 0; i < b_heads * n * k; ++i) b[i] = 7 + (i * 7 + iteration * 3) % 19 - 9;
    const std::vector<int8_t> a_before(a, a + a_heads * m * k), b_before(b, b + b_heads * n * k);
    for (int h = 0; h < heads; ++h) for (int r = 0; r < m; ++r)
      for (int col = 0; col < n; ++col) {
        int64_t sum = 0;
        for (int d = 0; d < k; ++d) {
          const int ai = (a_heads == 1 ? 0 : h) * m * k + (adj_x ? d * m + r : r * k + d);
          const int bi = (b_heads == 1 ? 0 : h) * n * k + (adj_y ? col * k + d : d * n + col);
          sum += (int(a[ai]) + 5) * (int(b[bi]) - 7);
        }
        expected[(h * m + r) * n + col] = bert_gemm_v2_test::Quantize(sum, q);
      }
    const auto before = observed;
    g::Counters() = {};
    assert(interpreter.Invoke() == kTfLiteOk);
    assert(std::equal(expected.begin(), expected.end(), c));
    assert(std::equal(a_before.begin(), a_before.end(), a));
    assert(std::equal(b_before.begin(), b_before.end(), b));
    if (eligible) {
      assert(observed == before + unsigned(heads));
      assert(g::Counters().successful == unsigned(heads));
      assert(g::Counters().by_operator[2] == unsigned(heads));
      assert(g::Counters().reference == 0 && g::Counters().legacy == 0);
    } else {
      assert(observed == before && g::Counters().reference > 0);
      assert(g::Counters().successful == 0 && g::Counters().legacy == 0);
    }
  }
  if (eligible && a_heads == 8 && b_heads == 8) {
    // One whole head succeeds, then a persistent fault forces per-batch
    // reference recovery for the remaining seven heads (no legacy retry).
    fault = (n + 15) / 16;
    g::Counters() = {};
    const auto before = observed;
    assert(interpreter.Invoke() == kTfLiteOk);
    assert(std::equal(expected.begin(), expected.end(), c));
    assert(g::Counters().successful == 1 && g::Counters().run_failed == 7);
    assert(g::Counters().reference == 7 && g::Counters().legacy == 0);
    assert(observed == before + 8);
    fault = -1;
  }
  std::printf("PASS BMM M%d N%d K%d adj_x=%d adj_y=%d heads=%d/%d route=%s exact all-head outputs/dynamic transpose/recovery\n",
              m, n, k, adj_x, adj_y, a_heads, b_heads, eligible ? "v2" : "explicit-reference");
}
inline void Run(int& fault, uint64_t& observed) {
  bert_accel::V2FCMode() = true; bert_accel::V2BMMMode() = true;
  // Leave both bias mechanisms dirty before the biasless BMM invocations.
  bert_gemm_v2_test::Fixture seed(1, 2, 512, true);
  assert(g::Execute(seed.job).success());
  for (unsigned lane = 0; lane < 4; ++lane) assert(cfu_op0_hw(22, lane, 12345) == 0);
  bert_gemm_v2_test::Fixture strided(125, 64, 125, false);
  strided.job.op = g::Operator::kBMM;
  const auto guarded = strided.Expected();
  assert(g::Execute(strided.job).success()); strided.CheckOutput(guarded);
  Check(125,125,64,false,true,8,8,true,fault,observed);
  Check(125,64,125,false,false,8,8,true,fault,observed);
  Check(125,125,64,true,true,8,8,true,fault,observed);
  Check(125,125,64,false,false,8,8,true,fault,observed);
  Check(125,125,64,true,false,8,8,true,fault,observed);
  Check(125,125,64,false,true,1,8,true,fault,observed);
  // Existing RHS singleton compression folds heads into M=1000. Keep this
  // unverified geometry on reference, explicitly, while preserving broadcast.
  Check(125,125,64,false,true,8,1,false,fault,observed);
  Check(2,3,64,false,true,8,8,false,fault,observed);
  std::puts("PASS Phase 4 BMM operator gate: QK/AV, active micro Eval, adj/broadcast, heads, K125 direct, no bias leakage");
}
}  // namespace bert_bmm_v2_test
#endif
