#include <stdint.h>
#include <stdio.h>

#include "cbo.h"
#include "cfu.h"

alignas(32) int8_t a[4] = {1, 2, 3, 4};
alignas(32) int8_t b[4][4] = {
    {1, 1, 1, 1}, {2, 2, 2, 2}, {-1, -1, -1, -1}, {0, 0, 0, 0}};
alignas(4096) volatile uint8_t result[8192];

int main() {
  constexpr unsigned start = 4095;
  for (unsigned i = start - 1; i <= start + 4; ++i) result[i] = 0x5a;
  cbo_clean(a);
  cbo_clean(b);
  cbo_clean(result + start);
  cbo_clean(result + start + 1);

  uint32_t status = cfu_op0_hw(16, 4, 0);
  status |= cfu_op0_hw(17, a, 0);
  for (unsigned bank = 0; bank < 4; ++bank) {
    status |= cfu_op0_hw(18, b[bank], bank);
  }
  status |= cfu_op0_hw(19, 3, 0);
  const int32_t sums[] = {10, 20, -10, 0};
  const int32_t bias[] = {2, -2, 0, 2000};
  for (unsigned bank = 0; bank < 4; ++bank) {
    if (cfu_op0_hw(20, bank, 0) != uint32_t(sums[bank])) status = 1;
    status |= cfu_op0_hw(22, bank, bias[bank]);
  }
  status |= cfu_op0_hw(21, 1u << 30, 0x689ffb00u);
  status |= cfu_op0_hw(23, result + start, 4);
  cbo_invalidate(result + start);
  cbo_invalidate(result + start + 1);

  const int8_t expected[] = {1, 4, -10, 104};
  printf("Writeback status %u, DDR bytes", unsigned(status));
  for (unsigned i = 0; i < 4; ++i) {
    const int8_t actual = static_cast<int8_t>(result[start + i]);
    printf(" %d", int(actual));
    if (actual != expected[i]) status = 1;
    if (cfu_op0_hw(20, i, 0) != uint32_t(sums[i])) status = 1;
  }
  if (result[start - 1] != 0x5a || result[start + 4] != 0x5a) status = 1;
  printf("\nNPU DDR WRITEBACK %s\n", status == 0 ? "PASS" : "FAIL");
  return status != 0;
}
