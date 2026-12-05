#include "Vnpu_writeback_rows.h"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {
void Tick(Vnpu_writeback_rows& buffer) {
  buffer.clk = 0;
  buffer.eval();
  buffer.clk = 1;
  buffer.eval();
}

uint32_t OutputGroup(unsigned row, unsigned group, uint32_t pass) {
  return (0x9e3779b9u * (1 + 16 * row + group)) ^ pass;
}

void CheckStripe(Vnpu_writeback_rows& buffer, unsigned rows, unsigned groups,
                 uint32_t pass) {
  buffer.read_en = 0;
  buffer.write_en = 1;
  for (unsigned group = 0; group < groups; ++group) {
    for (unsigned row = 0; row < rows; ++row) {
      buffer.write_group = group;
      buffer.write_row = row;
      buffer.write_data = OutputGroup(row, group, pass);
      Tick(buffer);
    }
  }

  buffer.write_en = 0;
  buffer.read_en = 1;
  for (unsigned row = 0; row < rows; ++row) {
    for (unsigned group = 0; group < groups; ++group) {
      buffer.read_row = row;
      buffer.read_group = group;
      Tick(buffer);
      assert(buffer.read_data == OutputGroup(row, group, pass));
    }
  }
}
}  // namespace

int main() {
  Vnpu_writeback_rows buffer;
  CheckStripe(buffer, 128, 16, 0);
  CheckStripe(buffer, 125, 16, 0xabcdef01);
  CheckStripe(buffer, 125, 3, 0xdedebaba);
  CheckStripe(buffer, 1, 1, 0xffffffff);
  std::puts("PASS column-group collection and row-order writeback buffer");
}
