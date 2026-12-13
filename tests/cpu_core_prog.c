#include <stdint.h>

#define MMIO_STATUS    (*(volatile uint32_t*)0x40000000u)
#define MMIO_STAGE     (*(volatile uint32_t*)0x40000004u)
#define MMIO_RM_COUNT  (*(volatile uint32_t*)0x40000010u)
#define MMIO_WM_COUNT  (*(volatile uint32_t*)0x40000014u)
#define MMIO_CNT_RESET (*(volatile uint32_t*)0x40000018u)
#define MMIO_DDR_ADDR  (*(volatile uint32_t*)0x40000020u)
#define MMIO_DDR_DATA  (*(volatile uint32_t*)0x40000024u)

static void fail(uint32_t code) {
  MMIO_STATUS = code;
  while (1) {}
}

#define CHECK(cond, code) do { if (!(cond)) fail(code); } while (0)

static inline void cbo_clean_addr(const volatile void* p) {
  register uintptr_t a0 asm("a0") = (uintptr_t)p;
  __asm__ volatile(".balign 4\n\t.word 0x0015200F" : "+r"(a0) :: "memory");
}

static inline void cbo_flush_addr(const volatile void* p) {
  register uintptr_t a0 asm("a0") = (uintptr_t)p;
  __asm__ volatile(".balign 4\n\t.word 0x0025200F" : "+r"(a0) :: "memory");
}

static inline void cbo_inval_addr(const volatile void* p) {
  register uintptr_t a0 asm("a0") = (uintptr_t)p;
  __asm__ volatile(".balign 4\n\t.word 0x0005200F" : "+r"(a0) :: "memory");
}

static inline uint32_t custom_npu(uint32_t a, uint32_t b) {
  register uint32_t rs1 asm("a0") = a;
  register uint32_t rs2 asm("a1") = b;
  register uint32_t rd asm("a0");
  // CUSTOM-0 opcode=0x0b, funct3=0, funct7=5, rd=a0(10), rs1=a0(10), rs2=a1(11)
  __asm__ volatile(".word (5 << 25) | (11 << 20) | (10 << 15) | (0 << 12) | (10 << 7) | 0x0b"
                   : "=r"(rd) : "0"(rs1), "r"(rs2));
  return rd;
}

__attribute__((noinline))
static uint32_t ras_leaf(uint32_t x) {
  return x * 3u + 7u;
}

__attribute__((noinline))
static uint32_t ras_mid(uint32_t x) {
  return ras_leaf(x + 1u) + 5u;
}

__attribute__((noinline))
static uint32_t ras_deep(uint32_t n) {
  if (n == 0) return ras_mid(10u);
  return ras_deep(n - 1u) + n;
}

// Buffers aligned to 32B cache line boundary
static volatile uint32_t scratch_words[64] __attribute__((aligned(32)));
static volatile uint8_t unaligned_buf[64] __attribute__((aligned(32)));
static volatile uint32_t cbo_buf[32] __attribute__((aligned(32)));
static volatile uint32_t smc_code[16] __attribute__((aligned(32)));

// Two large BERT-sized buffers: 2 * 60,000 = 120,000 B < 128 KiB
static int8_t bert_a[60000] __attribute__((aligned(32)));
static int8_t bert_b[60000] __attribute__((aligned(32)));

static uint32_t test_regfile_and_forwarding(void) {
  uint32_t res = 0;
  __asm__ volatile(
      "li t0, 10\n\t"
      "li zero, 999\n\t"
      "add t1, t0, zero\n\t"     // MEM->EX forward + x0 immutability
      "addi t2, t1, 5\n\t"       // MEM->EX
      "addi t3, t0, 7\n\t"       // WB->EX
      "nop\n\t"
      "add %0, t2, t3\n\t"       // WB->ID bypass + regfile read
      : "=r"(res)
      :
      : "t0", "t1", "t2", "t3");
  return res; // 15 + 17 = 32
}

static uint32_t test_ras_rs1_hazard(volatile uint32_t* slot) {
  uint32_t ret_val = 0;
  // Write a function pointer to memory, then load into t0 right before jalr t0
  // so id_rs1_hazard is asserted for the return/indirect jump path.
  uint32_t (*fn)(uint32_t) = ras_leaf;
  *slot = (uint32_t)(uintptr_t)fn;
  __asm__ volatile(
      "lw t1, 0(%1)\n\t"
      "li a0, 9\n\t"
      "jalr ra, 0(t1)\n\t"
      "mv %0, a0\n\t"
      : "=r"(ret_val)
      : "r"(slot)
      : "t1", "a0", "ra", "memory");
  return ret_val; // 9*3 + 7 = 34
}

int main(void) {
  MMIO_STAGE = 1;
  CHECK(test_regfile_and_forwarding() == 32u, 0xBAD00001u);

  // 2. Back-to-back load/store, load-use, sw->lw forwarding, misaligned
  MMIO_STAGE = 2;
  scratch_words[0] = 0x11223344u;
  scratch_words[1] = 0x55667788u;
  uint32_t v0, v1, sum_lu;
  __asm__ volatile(
      "lw %0, 0(%3)\n\t"
      "lw %1, 4(%3)\n\t"
      "add %2, %0, %1\n\t"
      : "=&r"(v0), "=&r"(v1), "=r"(sum_lu)
      : "r"(scratch_words)
      : "memory");
  CHECK(sum_lu == (0x11223344u + 0x55667788u), 0xBAD00002u);

  // Store followed immediately by load to same address
  uint32_t sw_lw = 0;
  __asm__ volatile(
      "li t0, 0x12345678\n\t"
      "sw t0, 8(%1)\n\t"
      "lw %0, 8(%1)\n\t"
      : "=r"(sw_lw)
      : "r"(scratch_words)
      : "t0", "memory");
  CHECK(sw_lw == 0x12345678u, 0xBAD00003u);

  // Misaligned load/store + signed/unsigned byte/halfword
  for (int i = 0; i < 32; ++i) unaligned_buf[i] = (uint8_t)(i + 0x80u);
  volatile uint8_t* p = unaligned_buf;
  *(volatile uint32_t*)(p + 1) = 0xAABBCCDDu;
  *(volatile uint16_t*)(p + 7) = 0xEEFFu;
  CHECK(*(volatile uint32_t*)(p + 1) == 0xAABBCCDDu, 0xBAD00004u);
  CHECK(*(volatile uint16_t*)(p + 7) == 0xEEFFu, 0xBAD00005u);
  CHECK(*(volatile int8_t*)(p + 1) == (int8_t)0xDD, 0xBAD00006u);
  CHECK(*(volatile int16_t*)(p + 7) == (int16_t)0xEEFF, 0xBAD00007u);

  // 3. Pending buffer test: cold DDR miss load followed by independent alu ops + dependent op
  MMIO_STAGE = 3;
  uint32_t cold_res = 0;
  scratch_words[32] = 0x00001000u; // in another cache line
  cbo_flush_addr(&scratch_words[32]);
  __asm__ volatile(
      "lw t0, 128(%1)\n\t" // miss!
      "li t1, 100\n\t"     // independent -> runs ahead into pending buffer
      "addi t1, t1, 23\n\t"// independent
      "add %0, t0, t1\n\t" // dependent on t0
      : "=r"(cold_res)
      : "r"(scratch_words)
      : "t0", "t1", "memory");
  CHECK(cold_res == 0x00001000u + 123u, 0xBAD00008u);

  // 4. All 6 branch types + BTB loop + RAS nested calls + rs1 hazard
  MMIO_STAGE = 4;
  int32_t sa = -5, sb = 3;
  uint32_t ua = 0xFFFFFFFBu, ub = 3u;
  int br_cnt = 0;
  if (sa == -5) ++br_cnt;
  if (sa != sb) ++br_cnt;
  if (sa < sb) ++br_cnt;
  if (sb >= sa) ++br_cnt;
  if (ub < ua) ++br_cnt;
  if (ua >= ub) ++br_cnt;
  CHECK(br_cnt == 6, 0xBAD00009u);

  uint32_t loop_acc = 0;
  for (uint32_t i = 0; i < 64; ++i) loop_acc += i;
  CHECK(loop_acc == 2016u, 0xBAD0000Au);
  CHECK(ras_deep(5) == (10u + 1u) * 3u + 7u + 5u + 15u, 0xBAD0000Bu);
  CHECK(test_ras_rs1_hazard(&scratch_words[4]) == 34u, 0xBAD0000Cu);

  // 5. MUL / DIV / REM including negative, div-by-0, div-by-1, INT32_MIN/-1
  MMIO_STAGE = 5;
  volatile int32_t m1 = -123456, m2 = 654321;
  volatile int64_t prod64 = (int64_t)m1 * (int64_t)m2;
  CHECK(prod64 == -80779853376LL, 0xBAD0000Du);
  volatile int32_t d_num = -1000003, d_den = 97;
  CHECK((d_num / d_den) == -10309, 0xBAD0000Eu);
  CHECK((d_num % d_den) == -30, 0xBAD0000Fu);
  volatile uint32_t u_num = 0x80000005u, u_den = 3u;
  CHECK((u_num / u_den) == 715827884u, 0xBAD00010u);
  CHECK((u_num % u_den) == 1u, 0xBAD00011u);
  volatile int32_t z_den = 0, one_den = -1, min_num = (int32_t)0x80000000u;
  CHECK((d_num / z_den) == -1, 0xBAD00012u);
  CHECK((d_num % z_den) == d_num, 0xBAD00013u);
  CHECK((d_num / one_den) == 1000003, 0xBAD00014u);
  CHECK((min_num / one_den) == min_num, 0xBAD00015u);

  // 6. Zicbom CBO & fence.i
  MMIO_STAGE = 6;
  cbo_buf[0] = 0x11223344u;
  cbo_flush_addr(&cbo_buf[0]); // sync initial value to DDR
  MMIO_DDR_ADDR = (uint32_t)(uintptr_t)&cbo_buf[0];
  CHECK(MMIO_DDR_DATA == 0x11223344u, 0xBAD00016u);

  cbo_buf[0] = 0x55667788u; // dirty in D-Cache only
  CHECK(MMIO_DDR_DATA == 0x11223344u, 0xBAD00017u);
  cbo_clean_addr(&cbo_buf[0]);
  CHECK(MMIO_DDR_DATA == 0x55667788u, 0xBAD00018u);

  // Simulate external DMA overwrite -> cbo.inval must discard cached copy
  MMIO_DDR_DATA = 0x99AABBCCu;
  cbo_inval_addr(&cbo_buf[0]);
  CHECK(cbo_buf[0] == 0x99AABBCCu, 0xBAD00019u);

  // cbo.flush writes back dirty data and invalidates line
  cbo_buf[8] = 0x12345678u;
  cbo_flush_addr(&cbo_buf[8]);
  MMIO_DDR_ADDR = (uint32_t)(uintptr_t)&cbo_buf[8];
  CHECK(MMIO_DDR_DATA == 0x12345678u, 0xBAD0001Au);
  MMIO_DDR_DATA = 0xDEADBEEFu;
  CHECK(cbo_buf[8] == 0xDEADBEEFu, 0xBAD0001Bu);

  // fence.i self-modifying code:
  // addi a0, a0, 42  (0x02a50513)
  // ret              (0x00008067)
  smc_code[0] = 0x02a50513u;
  smc_code[1] = 0x00008067u;
  __asm__ volatile(".balign 4\n\t.word 0x0000100F" ::: "memory");
  uint32_t (*smc_fn)(uint32_t) = (uint32_t (*)(uint32_t))(uintptr_t)smc_code;
  CHECK(smc_fn(100u) == 142u, 0xBAD0001Cu);

  // 7. CUSTOM-0 NPU instruction handshake
  MMIO_STAGE = 7;
  CHECK(custom_npu(123u, 456u) == (123u + 456u + 5u), 0xBAD0001Du);

  // 8. 120 KiB BERT-style streaming test (two ~60 KiB arrays fit in 128 KiB D-Cache!)
  MMIO_STAGE = 8;
  for (int i = 0; i < 60000; ++i) {
    bert_a[i] = (int8_t)((i * 7 + 3) & 0x7F) - 64;
    bert_b[i] = (int8_t)((i * 11 + 5) & 0x7F) - 64;
  }
  // Reset counters right before pass 2 -> must achieve near-zero D-Cache misses
  MMIO_CNT_RESET = 1;
  int32_t mean_sum = 0;
  for (int i = 0; i < 60000; ++i) mean_sum += bert_a[i];
  int8_t mean_val = (int8_t)(mean_sum / 60000);
  uint32_t sq_sum = 0;
  for (int i = 0; i < 60000; ++i) {
    int32_t diff = (int32_t)bert_a[i] - (int32_t)mean_val;
    int32_t sq = diff * diff;
    int32_t addv = (int32_t)bert_a[i] + (int32_t)bert_b[i];
    sq_sum += (uint32_t)(sq ^ addv);
  }
  uint32_t rm_pass2 = MMIO_RM_COUNT;
  uint32_t wm_pass2 = MMIO_WM_COUNT;
  CHECK(rm_pass2 == 0u && wm_pass2 == 0u, 0xBAD0001Eu);
  CHECK(sq_sum != 0u, 0xBAD0001Fu);

  MMIO_STAGE = sq_sum;
  MMIO_STATUS = 0xCAFE0001u;
  return 0;
}
