#include <stdio.h>

#include "menu.h"
#include "perf.h"
#include "platform_config.h"
#include "proj_menu.h"

#ifdef TFLM_MODEL_ENABLED
#include "tflm_runner.h"
#if BERT_NPU_RUNTIME_WRITEBACK_MODE || (BERT_USE_NPU_ROW_WRITEBACK && BERT_NPU_RUNTIME_ROW_WRITEBACK)
#include "bert_matmul.h"
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif
#endif

namespace {

#if defined(TFLM_MODEL_ENABLED) && BERT_NPU_RUNTIME_WRITEBACK_MODE
void toggle_writeback_mode() {
  bool& fused = bert_accel::FusedWritebackMode();
  fused = !fused;
  printf("NPU writeback mode: %s\n", fused ? "fused" : "separate");
}
#endif

#if defined(TFLM_MODEL_ENABLED) && BERT_USE_NPU_ROW_WRITEBACK && BERT_NPU_RUNTIME_ROW_WRITEBACK
void toggle_row_writeback_mode() {
  bool& enabled = bert_accel::RowWritebackMode();
  enabled = !enabled;
  printf("FullyConnected writeback mode: %s\n", enabled ? "row" : "group");
}
#endif

void do_system_info(void) {
  printf("[INFO] TinyRISC-V SoC Platform\n");
  printf("[INFO] DDR3 Range: 0x60000000 - 0x6FFFFFFF\n");
  printf("[INFO] Custom accelerator interface: CUSTOM-0\n");
  printf("[INFO] Clock: %u Hz\n", (unsigned)PLATFORM_CLOCK_HZ);
#ifdef TFLM_MODEL_ENABLED
  printf("[INFO] Active model: %s\n", MODEL_NAME);
#else
  printf("[INFO] TFLM model: disabled\n");
#endif
  perf_print_now();
}

const MenuItem kMainItems[] = {
    MENU_ITEM('l', "Lab menu", lab_menu_run),
#ifdef TFLM_MODEL_ENABLED
    MENU_ITEM('t', "TFLM inference, verification, and cycles",
              tflm_run_inference),
    MENU_ITEM('b', "Benchmark public test case 0", tflm_run_first_sample),
    MENU_ITEM('c', "Profile operators on public test case 0",
              tflm_profile_first_sample),
#if BERT_NPU_RUNTIME_WRITEBACK_MODE
    MENU_ITEM('w', "Toggle separate/fused NPU writeback", toggle_writeback_mode),
#endif
#endif
#if defined(TFLM_MODEL_ENABLED) && BERT_USE_NPU_ROW_WRITEBACK && BERT_NPU_RUNTIME_ROW_WRITEBACK
    MENU_ITEM('r', "Toggle FullyConnected group/row writeback",
              toggle_row_writeback_mode),
#endif
    MENU_ITEM('p', "Performance counter tests", perf_test_menu),
    MENU_ITEM('i', "System info", do_system_info),
    MENU_SENTINEL,
};

const Menu kMainMenu = {
    "TinyRISC-V SoC Platform",
    "main",
    kMainItems,
};

}  // namespace

int main(void) {
#if defined(TFLM_MODEL_ENABLED) && BERT_NPU_RUNTIME_WRITEBACK_MODE
  // The mode flag can land in .sbss outside crt0's cleared .bss range.
  bert_accel::FusedWritebackMode() = false;
#endif
#if defined(TFLM_MODEL_ENABLED) && BERT_USE_NPU_ROW_WRITEBACK && BERT_NPU_RUNTIME_ROW_WRITEBACK
  bert_accel::RowWritebackMode() = false;
#endif
  menu_run(&kMainMenu);
  return 0;
}
