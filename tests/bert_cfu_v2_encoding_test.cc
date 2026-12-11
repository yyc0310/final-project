// Transport-only checks complement the functional tests against the existing
// Host model. This spy records commands; it does not emulate NPU arithmetic.
#include <cassert>
#include <cstdio>
#include <initializer_list>

#include "bert_cfu_v2.h"

namespace {
uint32_t calls = 0, command = 0, response = 0;
CfuWord x = 0, y = 0;

void Expect(uint32_t expected_command, CfuWord expected_x, CfuWord expected_y) {
  assert(command == expected_command && x == expected_x && y == expected_y);
}
}  // namespace

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1,
                          CfuWord rs2) {
  assert(funct3 == 0);
  ++calls;
  command = funct7;
  x = rs1;
  y = rs2;
  return response;
}

int main() {
  namespace v2 = bert_accel::cfu_v2;
  response = 0x12345678u;  // Issued status must be passed through unchanged.
  v2::Flags flags;
  flags.has_bias = flags.writeback = flags.reuse_a = true;
  assert(v2::ConfigureDimensions(3, 7, 125, flags) == response);
  Expect(32, 0x00070003u, 0x003b007du);  // Bit 2 stays zero.
  assert(v2::ConfigureDimensions(65535, 65520, 8192) == response);
  Expect(32, 0xfff0ffffu, 0x00302000u);
  assert(v2::ConfigureOffsets(-128, 128) == response);
  Expect(33, 0x00010180u, 0);

  int8_t a[8]{}, b[8]{}, output[8]{};
  const int32_t bias[] = {-1};
  assert(v2::ConfigureOperandAddresses(a + 1, b + 3) == response);
  Expect(27, reinterpret_cast<CfuWord>(a + 1), reinterpret_cast<CfuWord>(b + 3));
  assert(v2::ConfigureOutputAddresses(output + 1, bias) == response);
  Expect(28, reinterpret_cast<CfuWord>(output + 1), reinterpret_cast<CfuWord>(bias));
  assert(v2::ConfigureOutputAddresses(nullptr) == response);
  Expect(28, 0, 0);
  assert(v2::ConfigureStrides(129, 13) == response);
  Expect(29, 129, 13);
  assert(v2::ConfigureQuantization(1 << 30, -3, -5, -24, 30) == response);
  Expect(21, 0x40000000u, 0x1ee8fbfdu);
  for (v2::RunMode mode : {v2::RunMode::kFull, v2::RunMode::kLoadAOnly,
                           v2::RunMode::kReuseA}) {
    assert(v2::Run(mode) == response);
    Expect(30, static_cast<uint32_t>(mode), 0);
  }
  uint32_t cycles = 99;
  for (uint32_t index = 0; index < 5; ++index) {
    assert(v2::QueryCounter(static_cast<v2::Counter>(index), cycles) == v2::kOk);
    Expect(31, index, 0);
    assert(cycles == response);
  }
  int32_t value = 0;
  for (uint32_t bits : {0u, 1u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
    response = bits;
    assert(v2::ReadAccumulator(127, 15, value) == v2::kOk);
    Expect(20, 127, 15);
    assert(static_cast<uint32_t>(value) == bits);
  }
  response = 1;  // DMA/error status must not be treated as a successful bool.
  assert(v2::Run() == 1);

  const uint32_t before = calls;
  assert(v2::ConfigureDimensions(65536, 1, 4) == v2::kRejected);
  assert(v2::ConfigureDimensions(1, 65521, 4) == v2::kRejected);
  assert(v2::ConfigureDimensions(1, 1, 8193) == v2::kRejected);
  flags.accum_init = false;
  assert(v2::ConfigureDimensions(1, 17, 4, flags) == v2::kRejected);
  assert(v2::ConfigureOffsets(-129, 0) == v2::kRejected);
  assert(v2::ConfigureQuantization(-1, 0, 0, -128, 127) == v2::kRejected);
  assert(v2::ConfigureOperandAddresses(nullptr, b) == v2::kRejected);
  assert(v2::Run(static_cast<v2::RunMode>(3)) == v2::kRejected);
  cycles = 77;
  value = -77;
  assert(v2::QueryCounter(static_cast<v2::Counter>(5), cycles) == v2::kRejected);
  assert(v2::ReadAccumulator(128, 0, value) == v2::kRejected);
  assert(cycles == 77 && value == -77 && calls == before);
  std::puts("PASS CFU v2 encoding, full-width pointers, status/data and no-command rejection");
}
