// Standalone build instructions and cache contracts:
// docs/MEMBER2_HANDOFF.md. Never upload from a build/test target.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "bert_gemm_v2.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

#if TFLITE_SINGLE_ROUNDING
#error "This regression requires the accepted scalar double-rounding baseline"
#endif
#if !BERT_GEMM_V2_DIAGNOSTICS
#error "Production route counters are required for board acceptance"
#endif

namespace {
namespace g = bert_accel::gemm_v2;
namespace v2 = bert_accel::cfu_v2;
constexpr unsigned kABytes = 260 * 1024;
constexpr unsigned kBBytes = 1028 * 1024;
constexpr unsigned kCBytes = 272 * 1024;
constexpr unsigned kCacheBytes = 8192;
constexpr unsigned kShapes[][3] = {{125,512,512}, {125,2048,512},
    {125,512,2048}, {1,512,512}, {1,2,512}, {125,125,64}, {125,64,125}};

// All backing windows include word-read and CBO edges. No heap allocations or
// large automatic arrays; each sequential test reuses these BSS allocations.
alignas(4096) int8_t a_store[kABytes];
alignas(4096) int8_t b_store[kBBytes];
alignas(4096) int8_t c_store[kCBytes];
alignas(32) int32_t bias_store[2048 + 16];
alignas(32) int8_t expected[125 * 2048];
alignas(16384) int8_t cache_store[kCacheBytes];
alignas(32) int8_t cache_expected[kCacheBytes];
alignas(32) int32_t cache_bias[8], cache_bias_expected[8];
alignas(32) int8_t chain_a[512];
volatile int32_t read_sink;
unsigned executed_jobs;

void Barrier() { __asm__ volatile("" ::: "memory"); }
int8_t Read(const int8_t* p) { return *static_cast<const volatile int8_t*>(p); }
void Store(int8_t* p, int8_t value) { *static_cast<volatile int8_t*>(p) = value; }
uint32_t Mix(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
  x *= 0x846ca68bu; return x ^ (x >> 16);
}
int8_t Guard(unsigned index, unsigned seed) {
  return int8_t(int((index * 13u + (index >> 5) + seed * 7u) % 223u) - 111);
}
int8_t AValue(unsigned row, unsigned k, unsigned seed) {
  return int8_t(int(Mix(seed ^ (row * 0x9e3779b9u) ^ (k * 0x85ebca6bu)) % 17u) - 8);
}
int8_t BValue(unsigned col, unsigned k, unsigned seed) {
  return int8_t(int(Mix((seed + 97u) ^ (col * 0xc2b2ae35u) ^ (k * 0x27d4eb2du)) % 19u) - 9);
}
int32_t Bias(unsigned col, unsigned k, unsigned seed) {
  // Rotate by seed so old/new cache generations differ by much more than
  // one requantized unit, rather than differing only in low bias bits.
  return (int32_t((col + seed) % 9u) - 4) * int32_t(2u * k) + int32_t(Mix(seed + col) % 127u) - 63;
}
int32_t BiasGuard(unsigned index, unsigned seed) {
  return 0x12340000 + int32_t((index * 17u + seed) % 32768u);
}
uint32_t Hash(uint32_t h, int8_t byte) { return (h ^ uint8_t(byte)) * 16777619u; }

// Independent int64 arithmetic: floor((product+2^30)/2^31), followed by
// signed rounding divide by a power of two. No production/model quantizer is
// used to generate expected outputs. Accepted driver bounds keep sums safe.
int64_t Floor(int64_t value, int64_t divisor) {
  return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}
int64_t Scale(int64_t sum, int32_t multiplier, int shift) {
  sum *= int64_t(1) << std::max(0, shift);
  const int64_t high = Floor(sum * multiplier + (int64_t(1) << 30), int64_t(1) << 31);
  const int64_t divisor = int64_t(1) << std::max(0, -shift);
  const int64_t floor = Floor(high, divisor);
  const int64_t remainder = high - floor * divisor;
  const int64_t threshold = ((divisor - 1) >> 1) + (high < 0);
  return floor + (remainder > threshold);
}
int8_t Quantize(int64_t sum, const g::Job& j) {
  const int64_t q = Scale(sum, j.multiplier, int(j.shift)) + j.zero_point;
  return int8_t(std::max<int64_t>(j.minimum, std::min<int64_t>(j.maximum, q)));
}
bool CheckOracle() {
  unsigned errors = 0;
  const int values[] = {-131071, -257, -7, -3, -1, 0, 1, 3, 7, 257, 131071};
  const int shifts[] = {-31, -8, -1, 0, 2};
  const int32_t multipliers[] = {0, 1, 1 << 30, 0x60000000, INT32_MAX};
  for (int value : values) for (int shift : shifts) for (int32_t multiplier : multipliers) {
    if (Scale(value, multiplier, shift) !=
        tflite::MultiplyByQuantizedMultiplier(int32_t(value), multiplier, shift)) ++errors;
  }
  std::printf("ORACLE self_check comparisons=275 mismatches=%u\n", errors);
  return errors == 0;
}
struct Signal {
  unsigned interior = 0, low = 0, high = 0;
  unsigned short_k[3]{};
  int minimum = 127, maximum = -128;
  uint32_t hash = 2166136261u;
};
Signal Reference(const g::Job& j) {
  Signal signal;
  const unsigned m = unsigned(j.m), n = unsigned(j.n), depth = unsigned(j.k);
  for (unsigned r = 0; r < m; ++r) for (unsigned col = 0; col < n; ++col) {
    int64_t sum = 0, prefixes[3]{};
    for (unsigned k = 0; k < depth; ++k) {
      sum += (int32_t(j.a[r * unsigned(j.a_stride) + k]) + j.a_offset) *
             (int32_t(j.b[col * depth + k]) + j.b_offset);
      if (depth == 2048 && (k == 511 || k == 1023 || k == 1535)) prefixes[k / 512] = sum;
    }
    const int32_t bias = j.has_bias ? j.bias[col] : 0;
    const int8_t value = Quantize(sum + bias, j);
    expected[r * n + col] = value;
    signal.hash = Hash(signal.hash, value);
    signal.minimum = std::min(signal.minimum, int(value));
    signal.maximum = std::max(signal.maximum, int(value));
    if (value <= j.minimum) ++signal.low;
    else if (value >= j.maximum) ++signal.high;
    else ++signal.interior;
    if (depth == 2048) for (unsigned i = 0; i < 3; ++i)
      signal.short_k[i] += Quantize(prefixes[i] + bias, j) != value;
  }
  return signal;
}
g::Job FullJob(unsigned m, unsigned n, unsigned k, unsigned variant) {
  g::Job j;
  j.a = a_store + (variant == 1 ? 65 : 64);
  j.b = b_store + (variant == 1 ? 67 : 64);
  j.c = c_store + (variant == 1 ? 4093 : 64);
  j.m = m; j.n = n; j.k = k;
  j.a_stride = k + (variant == 1 ? 7 : 0);
  j.b_stride = k; j.c_stride = n + (variant == 1 ? 11 : 0);
  j.a_offset = variant == 0 ? -2 : 1;
  j.b_offset = variant == 0 ? 3 : -1;
  j.multiplier = 0x60000000;
  j.shift = k <= 64 ? -3 : k <= 125 ? -4 : k <= 512 ? -6 : -8;
  j.zero_point = variant == 0 ? -5 : 7;
  j.minimum = -96; j.maximum = 103;
  j.has_bias = variant != 1; j.bias = j.has_bias ? bias_store + 8 : nullptr;
  if (variant == 2) {
    j.multiplier = 1 << 30; j.shift = -2; j.zero_point = 3;
    j.minimum = -8; j.maximum = 9;
  }
  j.a_memory = g::Memory(a_store, sizeof(a_store));
  j.b_memory = g::Memory(b_store, sizeof(b_store));
  j.c_memory = g::Memory(c_store, sizeof(c_store));
  j.bias_memory = g::Memory(bias_store, sizeof(bias_store));
  j.exclusive_c_lines = true;
  return j;
}
void FillFull(const g::Job& j, unsigned seed) {
  for (unsigned i = 0; i < kABytes; ++i) Store(a_store + i, Guard(i, seed));
  for (unsigned i = 0; i < kBBytes; ++i) Store(b_store + i, Guard(i, seed));
  for (unsigned i = 0; i < kCBytes; ++i) Store(c_store + i, Guard(i, seed));
  for (unsigned i = 0; i < 2048 + 16; ++i) bias_store[i] = BiasGuard(i, seed);
  for (unsigned r = 0; r < unsigned(j.m); ++r) for (unsigned k = 0; k < unsigned(j.k); ++k)
    Store(const_cast<int8_t*>(j.a) + r * unsigned(j.a_stride) + k, AValue(r, k, seed));
  for (unsigned col = 0; col < unsigned(j.n); ++col) {
    for (unsigned k = 0; k < unsigned(j.k); ++k)
      Store(const_cast<int8_t*>(j.b) + col * unsigned(j.k) + k, BValue(col, k, seed));
    if (j.has_bias) bias_store[8 + col] = Bias(col, unsigned(j.k), seed);
  }
}
struct Mismatches {
  unsigned output = 0, guard = 0, padding = 0, source = 0, bias = 0;
  uint32_t hash = 2166136261u;
};
unsigned DifferentBytes(int32_t got, int32_t want) {
  unsigned count = 0;
  for (unsigned byte = 0; byte < 4; ++byte)
    count += uint8_t(uint32_t(got) >> (8*byte)) != uint8_t(uint32_t(want) >> (8*byte));
  return count;
}
Mismatches CheckFull(const g::Job& j, unsigned seed) {
  Mismatches bad;
  const unsigned ao = unsigned(j.a - a_store), bo = unsigned(j.b - b_store);
  const unsigned co = unsigned(j.c - c_store), n = unsigned(j.n), k = unsigned(j.k);
  const unsigned as = unsigned(j.a_stride), cs = unsigned(j.c_stride), m = unsigned(j.m);
  for (unsigned i = 0; i < kABytes; ++i) {
    int8_t want = Guard(i, seed);
    const bool active = i >= ao && (i-ao)/as < m && (i-ao)%as < k;
    if (active) want = AValue((i-ao)/as, (i-ao)%as, seed);
    if (active) bad.source += Read(a_store+i) != want;
    else bad.guard += Read(a_store+i) != want;
  }
  for (unsigned i = 0; i < kBBytes; ++i) {
    const bool active = i >= bo && i-bo < n*k;
    const int8_t want = active ? BValue((i-bo)/k, (i-bo)%k, seed) : Guard(i, seed);
    if (active) bad.source += Read(b_store+i) != want;
    else bad.guard += Read(b_store+i) != want;
  }
  for (unsigned i = 0; i < kCBytes; ++i) {
    const unsigned rel = i >= co ? i-co : UINT32_MAX;
    const bool output = i >= co && rel/cs < m && rel%cs < n;
    const int8_t want = output ? expected[(rel/cs)*n + rel%cs] : Guard(i, seed);
    const int8_t got = Read(c_store + i);
    if (output) { bad.output += got != want; bad.hash = Hash(bad.hash, got); }
    else if (i >= co && rel/cs < m) bad.padding += got != want;
    else bad.guard += got != want;
  }
  for (unsigned i = 0; i < 2048+16; ++i) {
    const bool active = j.has_bias && i >= 8 && i-8 < n;
    const int32_t want = active ? Bias(i-8,k,seed) : BiasGuard(i,seed);
    const int32_t got = static_cast<volatile int32_t*>(bias_store)[i];
    if (active) bad.bias += got != want;
    else bad.guard += DifferentBytes(got,want);
  }
  return bad;
}
bool Good(const Mismatches& bad) {
  return !(bad.output || bad.guard || bad.padding || bad.source || bad.bias);
}
void Layout(const char* stage, const char* name, const g::Job& j, unsigned seed) {
  std::printf("CASE stage=%s name=%s M=%u N=%u K=%u seed=%u bias=%u A=%p B=%p C=%p bias_ptr=%p strides=%u/%u/%u offsets=%d/%d quant=%ld/%ld/%ld clamp=%ld/%ld\n",
      stage,name,unsigned(j.m),unsigned(j.n),unsigned(j.k),seed,unsigned(j.has_bias),
      static_cast<const void*>(j.a),static_cast<const void*>(j.b),static_cast<void*>(j.c),
      static_cast<const void*>(j.bias),unsigned(j.a_stride),unsigned(j.b_stride),unsigned(j.c_stride),
      int(j.a_offset),int(j.b_offset),long(j.multiplier),long(j.shift),long(j.zero_point),long(j.minimum),long(j.maximum));
  std::printf("CACHE A_line=%08lx B_line=%08lx C_line=%08lx C_page_offset=%u A_set=%u B_set=%u C_set=%u\n",
      (unsigned long)(reinterpret_cast<uintptr_t>(j.a)&~uintptr_t(31)),
      (unsigned long)(reinterpret_cast<uintptr_t>(j.b)&~uintptr_t(31)),
      (unsigned long)(reinterpret_cast<uintptr_t>(j.c)&~uintptr_t(31)),
      unsigned(reinterpret_cast<uintptr_t>(j.c)&4095),unsigned((reinterpret_cast<uintptr_t>(j.a)>>5)&511),
      unsigned((reinterpret_cast<uintptr_t>(j.b)>>5)&511),unsigned((reinterpret_cast<uintptr_t>(j.c)>>5)&511));
}
using Check = Mismatches (*)(const g::Job&, unsigned);
bool ExecuteAndCheck(const g::Job& j_input, const char* stage, const char* name,
                     unsigned seed, const Signal& signal, Check check) {
  g::Job j = j_input;
  // G3 cache callers finish UART/oracle work before their final dirty stores.
  // Nothing here cleans/invalidate test memory outside the production driver.
  Barrier();
  const uint64_t begin = perf_get_mcycle64();
  const g::Result result = g::Execute(j);  // EXACT production default port.
  const uint64_t cycles = perf_get_mcycle64() - begin;
  Barrier();
  ++executed_jobs;
  const g::Stats stats = g::Counters();
  uint32_t hw[5]{};
  bool queried = stats.commands30 == 1;
  if (queried) for (unsigned i = 0; i < 5; ++i)
    queried = (v2::QueryCounter(static_cast<v2::Counter>(i), hw[i]) == v2::kOk) && queried;
  const Mismatches bad = check(j, seed);
  bool reasons_clear = true;
  for (unsigned reason : stats.reasons) reasons_clear &= reason == 0;
  const bool pass = result.success() && result.reason == g::Reason::kNone &&
      result.hardware_status == v2::kOk && stats.eligible == 1 && stats.attempted == 1 &&
      stats.successful == 1 && stats.commands30 == 1 && !stats.configuration_failed &&
      !stats.run_failed && !stats.legacy && !stats.reference && reasons_clear &&
      queried && hw[0] && hw[1] && hw[2] && hw[4] && Good(bad) && bad.hash == signal.hash;
  std::printf("RESULT stage=%s name=%s M=%u N=%u K=%u success=%u state=%u reason=%s hw_status=%u failed_command=%u RUN30=%u eligible=%u attempted=%u completed=%u legacy=%u fallback=%u hw_counters_valid=%u DMA=%u MAC=%u WB=%u overlap=%u core=%u CPU_execute_cycles=%llu output_mismatch=%u guard_mismatch=%u padding_mismatch=%u source_mismatch=%u bias_mismatch=%u expected_hash=%08x actual_hash=%08x %s\n",
      stage,name,unsigned(j.m),unsigned(j.n),unsigned(j.k),unsigned(result.success()),unsigned(result.state),
      g::ReasonName(result.reason),unsigned(result.hardware_status),result.failed_command,unsigned(stats.commands30),
      unsigned(stats.eligible),unsigned(stats.attempted),unsigned(stats.successful),unsigned(stats.legacy),
      unsigned(stats.reference),unsigned(queried),unsigned(hw[0]),unsigned(hw[1]),unsigned(hw[2]),
      unsigned(hw[3]),unsigned(hw[4]),(unsigned long long)cycles,bad.output,bad.guard,bad.padding,
      bad.source,bad.bias,unsigned(signal.hash),unsigned(bad.hash),pass ? "PASS" : "FAIL");
  return pass;
}
void PrintSignal(const Signal& s) {
  std::printf("REFERENCE interior=%u low=%u high=%u min=%d max=%d hash=%08x truncated_K512_different=%u K1024_different=%u K1536_different=%u\n",
      s.interior,s.low,s.high,s.minimum,s.maximum,unsigned(s.hash),s.short_k[0],s.short_k[1],s.short_k[2]);
}
bool SignalGood(const g::Job& j, const Signal& s, bool clamp) {
  const unsigned elements = unsigned(j.m*j.n);
  if (clamp) return s.interior && s.low && s.high;
  return s.interior >= (elements+1)/2 && s.minimum < s.maximum &&
      (j.k != 2048 || (s.short_k[0] && s.short_k[1] && s.short_k[2]));
}
bool FullCase(unsigned m, unsigned n, unsigned k, unsigned variant, unsigned seed,
              const char* stage, const char* name) {
  const g::Job j = FullJob(m,n,k,variant);
  Layout(stage,name,j,seed);
  FillFull(j,seed);
  if (g::Validate(j) != g::Reason::kNone) {
    std::printf("SETUP FAIL reason=%s\n", g::ReasonName(g::Validate(j))); return false;
  }
  std::puts("REFERENCE BEGIN (outside CPU_execute_cycles)");
  const Signal s = Reference(j);
  PrintSignal(s);
  if (!SignalGood(j,s,variant==2)) { std::puts("REFERENCE SIGNAL FAIL"); return false; }
  g::Counters() = {};
  return ExecuteAndCheck(j,stage,name,seed,s,CheckFull);
}

// C1-C3/C5: A at0x100, B at0x500, C at0xb07 in an8KiB window.
// C4: C=[526,528), A=[528,1040) share line512; A's word envelope starts528.
// Its hot set16 avoids the driver's counter metadata set0 in the linked ELF.
// A/B/bias/C data footprint is about1.6KiB. No post-store printf, bulk oracle
// reads, test-only clean/invalidate or deliberate eviction before Execute.
g::Job CacheJob(bool shared, bool biased) {
  g::Job j = FullJob(1,2,512,1);
  j.a = cache_store + (shared ? 0x210 : 0x100);
  j.b = cache_store + 0x500;
  j.c = cache_store + (shared ? 0x20e : 0xb07);
  j.a_stride = j.b_stride = 512; j.c_stride = 2;
  j.bias = biased ? cache_bias : nullptr; j.has_bias = biased;
  j.a_memory = j.b_memory = j.c_memory = g::Memory(cache_store,sizeof(cache_store));
  j.bias_memory = g::Memory(cache_bias,sizeof(cache_bias));
  return j;
}
Signal CacheExpected(const g::Job& j, unsigned seed, bool chain = false) {
  for (unsigned i = 0; i < kCacheBytes; ++i) cache_expected[i] = Guard(i,seed);
  const unsigned ao = unsigned((chain ? cache_store+0x100 : j.a) - cache_store);
  const unsigned bo = unsigned(j.b-cache_store), co = unsigned(j.c-cache_store);
  for (unsigned k = 0; k < 512; ++k) cache_expected[ao+k] = AValue(0,k,seed);
  for (unsigned col = 0; col < 2; ++col) for (unsigned k = 0; k < 512; ++k)
    cache_expected[bo+col*512+k] = BValue(col,k,seed);
  for (unsigned i = 0; i < 8; ++i)
    cache_bias_expected[i] = j.has_bias && i<2 ? Bias(i,512,seed) : BiasGuard(i,seed);
  g::Job oracle = j;
  oracle.a = chain ? chain_a : cache_expected + ao;
  oracle.b = cache_expected + bo;
  oracle.bias = j.has_bias ? cache_bias_expected : nullptr;
  const Signal s = Reference(oracle);
  cache_expected[co] = expected[0]; cache_expected[co+1] = expected[1];
  return s;
}
void DirtyCacheState(const g::Job& j, unsigned seed, bool chain = false) {
  for (unsigned i = 0; i < kCacheBytes; ++i) Store(cache_store+i,cache_expected[i]);
  for (unsigned i = 0; i < 8; ++i) static_cast<volatile int32_t*>(cache_bias)[i] = cache_bias_expected[i];
  // Retouch sources last; these small ranges fit well within cache capacity.
  const unsigned ao = unsigned((chain ? cache_store+0x100 : j.a)-cache_store);
  const unsigned bo = unsigned(j.b-cache_store), co = unsigned(j.c-cache_store);
  for (unsigned i = 0; i < 1024; ++i) Store(cache_store+bo+i,cache_expected[bo+i]);
  if (!chain) for (unsigned i = 0; i < 512; ++i) Store(cache_store+ao+i,cache_expected[ao+i]);
  for (unsigned i = 0; i < 2; ++i) static_cast<volatile int32_t*>(cache_bias)[i] = cache_bias_expected[i];
  // Dirty unrelated edge bytes too. Expected C bytes are replaced with a
  // guaranteed DIFFERENT cached value; ordinary CPU reads preload that value.
  const unsigned line = co & ~31u;
  for (unsigned i = line; i < line+32; ++i) Store(cache_store+i,cache_expected[i]);
  Store(j.c, expected[0] >= 0 ? -111 : 111);
  Store(j.c+1, expected[1] >= 0 ? -111 : 111);
  read_sink = int(Read(j.c)) + int(Read(j.c+1));
  (void)seed;
  Barrier();
}
Mismatches CheckCache(const g::Job& j, unsigned) {
  Mismatches bad;
  const unsigned co = unsigned(j.c-cache_store);
  for (unsigned i = 0; i < kCacheBytes; ++i) {
    const int8_t got = Read(cache_store+i);
    if (i == co || i == co+1) {
      bad.output += got != cache_expected[i]; bad.hash = Hash(bad.hash,got);
    } else {
      const uintptr_t address = reinterpret_cast<uintptr_t>(cache_store+i);
      const uintptr_t aa = reinterpret_cast<uintptr_t>(j.a), bb = reinterpret_cast<uintptr_t>(j.b);
      if ((address >= aa && address-aa < 512) || (address >= bb && address-bb < 1024))
        bad.source += got != cache_expected[i];
      else bad.guard += got != cache_expected[i];
    }
  }
  for (unsigned i = 0; i < 8; ++i) {
    const int32_t got = static_cast<volatile int32_t*>(cache_bias)[i];
    if (j.has_bias && i < 2) bad.bias += got != cache_bias_expected[i];
    else bad.guard += DifferentBytes(got,cache_bias_expected[i]);
  }
  if (j.a == c_store+64) for (unsigned i = 0; i < 512; ++i) bad.source += Read(j.a+i) != chain_a[i];
  return bad;
}
bool CacheCase(const char* name, unsigned seed, bool shared, bool biased, bool chain = false) {
  const g::Job j = CacheJob(shared,biased);
  g::Job actual = j;
  if (chain) {
    actual.a = c_store+64;
    actual.a_memory = g::Memory(c_store,sizeof(c_store));
    actual.shift = -9;  // Producer outputs have a wider range than +/-8 inputs.
  }
  Layout("G3",name,actual,seed);
  const Signal s = CacheExpected(actual,seed,chain);
  PrintSignal(s);
  if (!SignalGood(actual,s,false)) { std::puts("CACHE SIGNAL FAIL"); return false; }
  g::Counters() = {};
  DirtyCacheState(actual,seed,chain);  // Last memory-producing action before Execute.
  return ExecuteAndCheck(actual,"G3",name,seed,s,CheckCache);
}

#if defined(__riscv)
extern "C" {
extern uint8_t _stext[], _etext[], _srodata[], _erodata[], _sdata[], _edata[];
extern uint8_t __bss_start[], __bss_end[], _heap_start[], _heap_end[];
extern uint8_t _stack_bottom[], __stack_top[];
}
bool MemoryLayout() {
  struct Span { const char* name; const void* p; size_t size; };
  const Span spans[] = {{"A",a_store,sizeof(a_store)}, {"B",b_store,sizeof(b_store)},
      {"C",c_store,sizeof(c_store)}, {"bias",bias_store,sizeof(bias_store)},
      {"expected",expected,sizeof(expected)}, {"cache",cache_store,sizeof(cache_store)},
      {"cache_expected",cache_expected,sizeof(cache_expected)}, {"cache_bias",cache_bias,sizeof(cache_bias)},
      {"cache_bias_expected",cache_bias_expected,sizeof(cache_bias_expected)}, {"chain_a",chain_a,sizeof(chain_a)}};
  const auto address = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  bool pass = address(_stext) == 0x60000000u &&
      address(_etext) <= address(_srodata) && address(_erodata) <= address(_sdata) &&
      address(_edata) <= address(__bss_start) && address(__bss_end) <= address(_heap_start) &&
      address(_heap_end) <= address(_stack_bottom) &&
      reinterpret_cast<uintptr_t>(__stack_top) == 0x70000000u;
  std::printf("MEMORY code=%p..%p data=%p..%p bss=%p..%p heap=%p..%p stack=%p..%p\n",
      _stext,_etext,_sdata,_edata,__bss_start,__bss_end,_heap_start,_heap_end,_stack_bottom,__stack_top);
  for (unsigned i = 0; i < sizeof(spans)/sizeof(spans[0]); ++i) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(spans[i].p), end = begin+spans[i].size;
    const bool valid = !(begin&31) && begin >= reinterpret_cast<uintptr_t>(__bss_start) &&
        end <= reinterpret_cast<uintptr_t>(__bss_end) && end < 0x6c000000u;
    std::printf("BUFFER %s begin=%08lx end=%08lx bytes=%u valid=%u\n",
        spans[i].name,(unsigned long)begin,(unsigned long)end,unsigned(spans[i].size),unsigned(valid));
    pass &= valid;
    for (unsigned b = 0; b < i; ++b) {
      const uintptr_t other = reinterpret_cast<uintptr_t>(spans[b].p);
      pass &= !(begin < other+spans[b].size && other < end);
    }
  }
  return pass;
}
#endif

bool G2() {
  if (!CheckOracle()) return false;
  for (unsigned shape = 0; shape < 7; ++shape) for (unsigned variant = 0; variant < 2; ++variant) {
    if (!FullCase(kShapes[shape][0],kShapes[shape][1],kShapes[shape][2],variant,
        101+shape*31+variant*7,"G2",variant ? "unaligned_strided_no_bias" : "dense_bias")) return false;
  }
  return FullCase(125,125,64,2,509,"G2","explicit_clamp");
}
bool G3() {
  std::puts("CACHE CONTRACT: 32KiB, 2 ways, 512 sets, 32B lines; set=(address>>5)&511; replacement bit toggles on accesses.");
  std::puts("CACHE LIMITATION: final volatile stores/read preloads intend dirty/stale residency; no tag/dirty telemetry or guarantee against all conflicts. No test-only CBO.");
  // Baseline driver runs put OLD source/guard contents into DDR. New values
  // differ and final dirty stores follow oracle/UART work; no manual clean.
  const char* names[] = {"C1_CPU_sources", "C2_stale_destination", "C3_dirty_neighbors", "C4_shared_source_edge"};
  for (unsigned i = 0; i < 4; ++i) {
    if (!CacheCase("baseline_old_DDR",600+i*41,i==3,true)) return false;
    if (!CacheCase(names[i],617+i*41,i==3,i!=1)) return false;
  }
  for (unsigned iteration = 0; iteration < 3; ++iteration) {
    const unsigned seed = 811+iteration*19+unsigned(uint8_t(Read(cache_store+(iteration ? 0xb07 : 0x20e))));
    if (!CacheCase("C5_CPU_NPU_repeat",seed,false,(iteration&1)==0)) return false;
  }
  if (!FullCase(1,512,512,0,991,"G3","C5_NPU_producer512")) return false;
  for (unsigned i = 0; i < 512; ++i) chain_a[i] = Read(c_store+64+i);
  return CacheCase("C5_NPU_CPU_NPU_consumer",1013,false,false,true);
}
}  // namespace

#if defined(MEMBER2_BOARD_PREP_CHECK)
// Preparation-only native check: NO Execute, CFU, UART, uploader, or physical
// board access. Validate layouts, arithmetic oracle, signal and K sensitivity.
int main() {
  if (!CheckOracle()) return 1;
  for (unsigned shape = 0; shape < 7; ++shape) for (unsigned variant = 0; variant < 2; ++variant) {
    const g::Job j = FullJob(kShapes[shape][0],kShapes[shape][1],kShapes[shape][2],variant);
    FillFull(j,101+shape*31+variant*7);
    const Signal s = Reference(j);
    if (g::Validate(j) != g::Reason::kNone || !SignalGood(j,s,false)) return 2;
    std::printf("PREP M=%u N=%u K=%u variant=%u ",unsigned(j.m),unsigned(j.n),unsigned(j.k),variant);
    PrintSignal(s);
  }
  const g::Job clamp = FullJob(125,125,64,2);
  FillFull(clamp,509);
  const Signal clamp_signal = Reference(clamp);
  std::printf("PREP CLAMP "); PrintSignal(clamp_signal);
  if (g::Validate(clamp) != g::Reason::kNone || !SignalGood(clamp,clamp_signal,true)) return 3;
  const auto prep_cache = [](const g::Job& j, unsigned seed, bool chain) {
    const Signal s = CacheExpected(j,seed,chain);
    DirtyCacheState(j,seed,chain);
    std::printf("PREP CACHE seed=%u bias=%u ",seed,unsigned(j.has_bias)); PrintSignal(s);
    return g::Validate(j) == g::Reason::kNone && SignalGood(j,s,false) &&
        Read(j.c) != expected[0] && Read(j.c+1) != expected[1];
  };
  for (unsigned i = 0; i < 4; ++i) {
    if (!prep_cache(CacheJob(i==3,true),600+i*41,false) ||
        !prep_cache(CacheJob(i==3,i!=1),617+i*41,false)) return 4;
  }
  // C1 stimulus must detect stale DDR for each source independently, even
  // when the other sources are fresh. This is arithmetic sensitivity only.
  unsigned sensitivity[3]{};
  g::Job c1 = CacheJob(false,true);
  CacheExpected(c1,617);
  for (unsigned which = 0; which < 3; ++which) for (unsigned col = 0; col < 2; ++col) {
    int64_t sum = Bias(col,512,which==2 ? 600 : 617);
    for (unsigned k = 0; k < 512; ++k)
      sum += (int32_t(AValue(0,k,which==0 ? 600 : 617)) + c1.a_offset) *
             (int32_t(BValue(col,k,which==1 ? 600 : 617)) + c1.b_offset);
    sensitivity[which] += Quantize(sum,c1) != expected[col];
  }
  std::printf("PREP C1 stale_source_different_outputs A=%u B=%u bias=%u\n",
      sensitivity[0],sensitivity[1],sensitivity[2]);
  if (!sensitivity[0] || !sensitivity[1] || !sensitivity[2]) return 7;
  // Predict the same seed chain from oracle values, without simulating a
  // successful DMA or printing any physical gate PASS marker.
  // Restore the final C4 target oracle after the isolated C1 sensitivity check.
  CacheExpected(CacheJob(true,true),740);
  int8_t previous = cache_expected[0x20e];
  for (unsigned i = 0; i < 3; ++i) {
    if (!prep_cache(CacheJob(false,(i&1)==0),811+i*19+unsigned(uint8_t(previous)),false)) return 5;
    previous = cache_expected[0xb07];
  }
  const g::Job producer = FullJob(1,512,512,0);
  FillFull(producer,991); Reference(producer);
  for (unsigned i = 0; i < 512; ++i) chain_a[i] = expected[i];
  g::Job consumer = CacheJob(false,false);
  consumer.a = c_store+64; consumer.a_memory = g::Memory(c_store,sizeof(c_store));
  consumer.shift = -9;
  if (!prep_cache(consumer,1013,true)) return 6;
  std::puts("MEMBER2 PREPARATION SELF-CHECK PASS; physical G2 and G3 NOT RUN");
  return 0;
}
#else
int main() {
  // Explicit test-owned initialization: the inherited linker leaves small
  // .sbss objects outside __bss_end. Do not depend on prior DDR contents.
  executed_jobs = 0;
  read_sink = 0;
  std::puts("MEMBER2 G2 BEGIN");
#if defined(__riscv)
  if (!MemoryLayout() || !G2()) {
    std::puts("MEMBER2 G2 FAIL\nMEMBER2 G3 NOT RUN (G2 failed)\nMEMBER2 BOARD REGRESSION FAIL"); return 1;
  }
  std::printf("MEMBER2 G2 PASS jobs=%u\n",executed_jobs);
  std::puts("MEMBER2 G3 BEGIN");
  if (!G3()) { std::puts("MEMBER2 G3 FAIL\nMEMBER2 BOARD REGRESSION FAIL"); return 1; }
  std::printf("MEMBER2 G3 PASS total_jobs=%u\n",executed_jobs);
  std::puts("MEMBER2 BOARD REGRESSION PASS");
  return 0;
#else
  std::puts("MEMBER2 G2 FAIL (RV32 hardware build required)\nMEMBER2 G3 NOT RUN\nMEMBER2 BOARD REGRESSION FAIL");
  return 1;
#endif
}
#endif
