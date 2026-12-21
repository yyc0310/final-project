#include "tflm_runner.h"
#include "bert_a5_qk_stats.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bert_elemwise.h"
#include "bert_matmul.h"
#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

// Own complete edge cache lines for blocking accelerator DMA.
alignas(32) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

// The registered BERT operators execute sequentially without nested invokes.
class OperatorProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override {
    unsigned index = 0;
    while (index < used_ && strcmp(tag, entries_[index].tag) != 0) ++index;
    if (index == used_ && used_ < kCapacity) {
      entries_[used_++].tag = tag;
    }
    start_ = perf_get_mcycle64();
    return index;
  }

  void EndEvent(uint32_t index) override {
    const uint64_t elapsed = perf_get_mcycle64() - start_;
    if (index == kCapacity) {
      overflow_ += elapsed;
      return;
    }
    entries_[index].cycles += elapsed;
    ++entries_[index].calls;
  }

  void Print() const {
    puts("\nOperator profile (cycles and calls)");
    for (unsigned index = 0; index < used_; ++index) {
      const auto& entry = entries_[index];
      printf("%s (%u): ", entry.tag, entry.calls);
      perf_print_cycles(entry.cycles);
      putchar('\n');
    }
    if (overflow_) {
      printf("Other: ");
      perf_print_cycles(overflow_);
      putchar('\n');
    }
  }

 private:
  static constexpr unsigned kCapacity = 32;
  struct Entry {
    const char* tag;
    uint64_t cycles;
    unsigned calls;
  };
  Entry entries_[kCapacity]{};
  unsigned used_ = 0;
  uint64_t start_ = 0;
  uint64_t overflow_ = 0;
};

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

void RunInference(bool one_sample, bool profile = false) {
  reset_profile_state();

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  OperatorProfiler profiler;
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr,
                                       profile ? &profiler : nullptr);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t available_samples = model_io_sample_count();
  const size_t sample_count = one_sample && available_samples > 0
                                  ? 1 : available_samples;
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    printf("Running inference...\n");
#if BERT_NPU_RUNTIME_WRITEBACK_MODE
    printf("NPU writeback mode: %s\n",
           bert_accel::FusedWritebackMode() ? "fused" : "separate");
#endif
#if BERT_USE_NPU_ROW_WRITEBACK && BERT_NPU_RUNTIME_ROW_WRITEBACK
    printf("FullyConnected writeback mode: %s\n",
           bert_accel::RowWritebackMode() ? "row" : "group");
#endif
    bert_accel::WritebackCounters() = {};
    bert_qk::Counters() = {};
    bert_accel::elemwise::Counters() = {};
#if BERT_GEMM_V2_DIAGNOSTICS
    bert_accel::gemm_v2::Counters() = {};
#endif
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    const auto& qk_stats = bert_qk::Counters();
    printf("CLS: enabled=%u nodes=%u\n", (unsigned)BERT_CLS_ONLY, qk_stats.cls_nodes);
    printf("A12 enabled=%u pv=%u expanded=%u\n",
           unsigned(BERT_ATTENTION_PV_ROWS),qk_stats.pv_rows,qk_stats.projected_rows);
    printf("A11 enabled=%u reused=%u rows_saved=%u\n",
           unsigned(BERT_ATTENTION_SOFTMAX_ROWS), qk_stats.softmax_reused,
           999u * qk_stats.softmax_reused);
    printf("A10 enabled=%u pairs=%u same=%u copies=%u copied_bytes=%u\n",
           unsigned(BERT_ATTENTION_ADD_SKIP), qk_stats.add_pairs,
           qk_stats.add_pairs-qk_stats.add_copies, qk_stats.add_copies,
           qk_stats.add_copies*125000u);
    printf("A5 QK: enabled=%u matched=%u filled=%u skipped=%u\n",
           (unsigned)BERT_ATTENTION_QK_SKIP, qk_stats.matched,
           qk_stats.filled, qk_stats.skipped);
    if (output->type == kTfLiteFloat32 && output->bytes == 8 && output->data.raw) {
      uint32_t bits[2];
      memcpy(bits, output->data.raw, sizeof(bits));
      printf("A5 output bits: %08x %08x\n", (unsigned)bits[0], (unsigned)bits[1]);
    } else {
      printf("A5 unexpected output format\n");
    }

    const auto writeback = bert_accel::WritebackCounters();
    printf("NPU writeback matrices: %u complete, %u fallback\n",
           writeback.completed, writeback.failed);
#if BERT_GEMM_V2_DIAGNOSTICS
    const auto& routes = bert_accel::gemm_v2::Counters();
    printf("V2 routes: eligible=%u attempted=%u success=%u FC=%u BMM=%u RUN30=%u config_fail=%u run_fail=%u legacy=%u reference=%u\n",
           routes.eligible, routes.attempted, routes.successful,
           routes.by_operator[1], routes.by_operator[2], routes.commands30,
           routes.configuration_failed, routes.run_failed, routes.legacy, routes.reference);
    printf("V2 CBO: enabled=%u skipped_B_lines=%u skipped_bias_lines=%u\n",
           (unsigned)BERT_GEMM_V2_SKIP_MODEL_CLEAN,
           (unsigned)routes.skipped_b_lines,
           (unsigned)routes.skipped_bias_lines);
    printf("V2 shape counts:");
    for (auto count : routes.shapes) printf(" %u", count);
    putchar('\n');
    for (unsigned i = 1; i < unsigned(bert_accel::gemm_v2::Reason::kCount); ++i) {
      if (routes.reasons[i]) printf("V2/legacy reason %s: %u\n",
          bert_accel::gemm_v2::ReasonName(static_cast<bert_accel::gemm_v2::Reason>(i)),
          routes.reasons[i]);
    }
#endif
    const auto& elementwise = bert_accel::elemwise::Counters();
    printf("Elementwise routes: ADD=%u MUL=%u SUB=%u SQDIFF=%u fallback=%u\n",
           elementwise.add_ok, elementwise.mul_ok, elementwise.sub_ok,
           elementwise.sqdiff_ok, elementwise.fallback);
    print_duration(cycles);
  }

  print_profile_summary();
  if (profile) profiler.Print();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}

}  // namespace

void tflm_run_inference(void) { RunInference(false); }

void tflm_run_first_sample(void) { RunInference(true); }

void tflm_profile_first_sample(void) { RunInference(true, true); }
