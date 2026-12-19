// Native ELF test. Supply mock cache operations before including the driver.
// Compile this file separately, never link its model fixture into firmware.
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
#ifdef NDEBUG
#error "Build this regression with assertions enabled"
#endif
#ifdef __riscv
#error "This is a native-only regression"
#endif
using Event = std::pair<char, uintptr_t>;
static std::vector<Event> events;
#define PLATFORM_SW_APP_CBO_H_
static inline void cbo_clean(const volatile void* addr) {
  events.emplace_back('C', reinterpret_cast<uintptr_t>(addr));
}
static inline void cbo_invalidate(const volatile void* addr) {
  events.emplace_back('I', reinterpret_cast<uintptr_t>(addr));
}
#include "bert_gemm_v2.h"

namespace g = bert_accel::gemm_v2;
using Status = bert_accel::cfu_v2::Status;
static unsigned fail_at = 0, checks = 0;
struct Mock {
  static Status Cmd(unsigned id) {
    events.emplace_back('F', id);
    return id == fail_at ? 1 : 0;
  }
  static Status Dimensions(const g::Job&) { return Cmd(32); }
  static Status Offsets(const g::Job&) { return Cmd(33); }
  static Status Operands(const g::Job&) { return Cmd(27); }
  static Status Output(const g::Job&) { return Cmd(28); }
  static Status Strides(const g::Job&) { return Cmd(29); }
  static Status Quantization(const g::Job&) { return Cmd(21); }
  static Status Run() { return Cmd(30); }
};

// Model starts four bytes into a line and ends four bytes before another
// line boundary. The surrounding read-only section is deliberately larger.
#ifndef TEST_MODEL_LEN
#define TEST_MODEL_LEN 16376
#endif
#define CBO_STR1(x) #x
#define CBO_STR(x) CBO_STR1(x)
asm(".pushsection .rodata.cbotest,\"a\"\n"
    ".balign 32\n.globl _srodata, cbo_fixture\n_srodata:\ncbo_fixture:\n"
    ".zero 4\n"
#ifndef TEST_NO_MODEL
    ".globl g_model\ng_model:\n"
#endif
    ".zero 16380\n"
#if !defined(TEST_NO_MODEL) && !defined(TEST_NO_LEN)
    ".globl g_model_len\ng_model_len:\n.long " CBO_STR(TEST_MODEL_LEN) "\n"
#endif
    ".globl _erodata\n_erodata:\n.popsection\n");
extern "C" const int32_t cbo_fixture[4096];
alignas(32) static int8_t a[15648], b[8000], c[8000];
alignas(32) static int32_t bias[64];
static void Lines(std::vector<Event>& out, char op, const void* p, size_t n) {
  const auto start = reinterpret_cast<uintptr_t>(p);
  for (auto i = start - start % 32; i < start + n; i += 32)
    out.emplace_back(op, i);
}
static void Check(g::Job j, bool skip_b, bool skip_bias, unsigned fail = 0) {
  fail_at = fail;
  events.clear();
  g::Counters() = g::Stats();
  const auto result = g::Execute<Mock>(j);
  assert(result.success() == !fail);
  assert(result.failed_command == fail);
  if (fail == 30) assert(result.state == g::State::kPotentialPartialOutput);
  if (fail && fail != 30) assert(result.state == g::State::kConfigurationFailed);
  std::vector<Event> wanted;
  Lines(wanted, 'C', j.a, j.m * j.k);
  if (!skip_b) Lines(wanted, 'C', j.b, j.n * j.k);
  if (j.has_bias && !skip_bias) Lines(wanted, 'C', j.bias, j.n * 4);
  Lines(wanted, 'C', j.c, j.m * j.n);
  for (unsigned id : {32u, 33u, 27u, 28u, 29u, 21u, 30u}) {
    wanted.emplace_back('F', id);
    if (id == fail) break;
  }
  if (!fail || fail == 30) Lines(wanted, 'I', j.c, j.m * j.n);
  assert(events == wanted);
  assert(g::Counters().skipped_b_lines ==
         (BERT_GEMM_V2_DIAGNOSTICS && skip_b ? 32u : 0u));
  assert(g::Counters().skipped_bias_lines ==
         (BERT_GEMM_V2_DIAGNOSTICS && skip_bias ? 1u : 0u));
  ++checks;
}
int main() {
#if BERT_GEMM_V2_SKIP_MODEL_CLEAN && !defined(TEST_NO_MODEL) && \
    !defined(TEST_NO_LEN) && TEST_MODEL_LEN == 16376
  constexpr bool active = true;
#else
  constexpr bool active = false;
#endif
  const auto* bytes = reinterpret_cast<const int8_t*>(cbo_fixture);
  g::Job j;
  j.op = g::Operator::kFC;
  j.m = 1; j.n = j.c_stride = 2; j.k = j.a_stride = j.b_stride = 512;
  j.a = a; j.b = bytes + 32; j.c = c; j.bias = cbo_fixture + 512;
  j.has_bias = true; j.exclusive_c_lines = true;
  j.a_memory = g::Memory(a, sizeof(a));
  j.c_memory = g::Memory(c, sizeof(c));
  j.b_memory = j.bias_memory = g::Memory(cbo_fixture, sizeof(cbo_fixture));
  Check(j, active, active);
  for (unsigned id : {32u, 33u, 27u, 28u, 29u, 21u, 30u})
    Check(j, active, active, id);
  auto x = j;
  x.b = b; x.b_memory = g::Memory(b, sizeof(b));
  Check(x, false, active);
  x.bias = bias; x.bias_memory = g::Memory(bias, sizeof(bias));
  Check(x, false, false);
  x = j; x.bias = bias; x.bias_memory = g::Memory(bias, sizeof(bias));
  Check(x, active, false);
  x = j; x.b = bytes + 4;
  Check(x, false, active);
  x.b = bytes + 16380 - 1024;
  Check(x, false, active);
  x = j; x.bias = cbo_fixture + 1;
  Check(x, active, false);
  x = j; x.op = g::Operator::kOther;
  Check(x, false, false);
  x = j; x.has_bias = false; x.bias = nullptr;
  Check(x, active, false);
  x.op = g::Operator::kBMM;
  x.m = 125; x.n = x.c_stride = 64; x.k = x.a_stride = x.b_stride = 125;
  Check(x, false, false);
  x.b = b; x.b_memory = g::Memory(b, sizeof(b));
  Check(x, false, false);
  // A source within g_model must still pass existing allocation checks.
  events.clear();
  j.b_memory.bytes = 128;
  assert(g::Execute<Mock>(j).reason == g::Reason::kSpan && events.empty());
  assert(checks == 18);
}
