#include <stdint.h>
#include <stdio.h>

#include "cbo.h"
#include "cfu.h"

namespace {

constexpr unsigned kGroups = 1024;
constexpr unsigned kTrials = 8;
constexpr int8_t kExpected[] = {1, 4, -10, 104};

alignas(32) int8_t a[4] = {1, 2, 3, 4};
alignas(32) int8_t b[4][4] = {
    {1, 1, 1, 1}, {2, 2, 2, 2}, {-1, -1, -1, -1}, {0, 0, 0, 0}};
alignas(4096) volatile uint8_t output[8192];

uint32_t ReadCycles() {
  uint32_t count;
  __asm__ volatile("csrr %0, mcycle" : "=r"(count) :: "memory");
  return count;
}

template <bool Fused>
bool Run(unsigned offset, uint32_t* cycles) {
  auto* dst = output + offset;
  for (int i = -1; i <= 4; ++i) dst[i] = 0x5a;
  cbo_clean(dst);
  cbo_clean(dst + 3);

  uint32_t status = 0;
  const uint32_t start = ReadCycles();
  // Inputs and quantization parameters remain resident for both paths.
  for (unsigned i = 0; i < kGroups; ++i) {
    if (Fused) {
      status |= cfu_op0_hw(24, dst, 4);
    } else {
      status |= cfu_op0_hw(19, 3, 0);
      status |= cfu_op0_hw(23, dst, 4);
    }
  }
  *cycles = ReadCycles() - start;

  cbo_invalidate(dst);
  cbo_invalidate(dst + 3);
  if (status != 0 || dst[-1] != 0x5a || dst[4] != 0x5a) return false;
  for (unsigned i = 0; i < 4; ++i) {
    if (static_cast<int8_t>(dst[i]) != kExpected[i]) return false;
  }
  return true;
}

bool Benchmark(const char* name, unsigned offset) {
  uint32_t warmup;
  if (!Run<false>(offset, &warmup) || !Run<true>(offset, &warmup)) return false;

  for (unsigned trial = 0; trial < kTrials; ++trial) {
    uint32_t separate, fused;
    // Reverse the order on alternate pairs to balance any warm-up effect.
    const bool ok = trial % 2 == 0
        ? Run<false>(offset, &separate) && Run<true>(offset, &fused)
        : Run<true>(offset, &fused) && Run<false>(offset, &separate);
    if (!ok) return false;
    printf("%s trial %u, groups %u: separate %u cycles, fused %u cycles\n",
           name, trial + 1, kGroups, unsigned(separate), unsigned(fused));
  }
  return true;
}

}  // namespace

int main() {
  cbo_clean(a);
  cbo_clean(b);
  uint32_t status = cfu_op0_hw(16, 4, 0);
  status |= cfu_op0_hw(17, a, 0);
  status |= cfu_op0_hw(21, 1u << 30, 0x689ffb00u);
  const int32_t bias[] = {2, -2, 0, 2000};
  for (unsigned bank = 0; bank < 4; ++bank) {
    status |= cfu_op0_hw(18, b[bank], bank);
    status |= cfu_op0_hw(22, bank, bias[bank]);
  }
  const bool ok = status == 0 && Benchmark("aligned", 128) &&
                  Benchmark("4KiB split", 4095);
  printf("NPU FUSED WRITEBACK BENCH %s\n", ok ? "PASS" : "FAIL");
  return !ok;
}
