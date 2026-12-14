#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "bert_elemwise.h"
#include "bert_matmul.h"
#include "model_io.h"
#include "public_testbench.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "bert_cfu_v2_driver_test.h"
#include "bert_gemm_v2_test.h"
#include "bert_fc_v2_test.h"
#include "bert_bmm_v2_test.h"

extern "C" void DebugLog(const char* message) { std::fputs(message, stderr); }

namespace {
int depth, a_offset, b_offset;
int8_t a[bert_accel::kMaxDepth];
int8_t b[bert_accel::kLanes][bert_accel::kMaxDepth];
int32_t sums[bert_accel::kLanes];
int32_t bias[bert_accel::kLanes];
unsigned active_banks;
int32_t output_multiplier;
int output_shift, output_offset, output_min, output_max;
bool quant_valid;
int fail_writeback_after = -1;
uint64_t dots, fused_commands;
alignas(32) uint8_t arena[8000000];

uint64_t staged_groups = 0;

uint32_t v2_M, v2_N, v2_K, v2_flags;
bool v2_dim_valid = false;
bool last_mode_v2 = false;
int v2_a_off = 0, v2_b_off = 0;
CfuWord v2_addr_a = 0, v2_addr_b = 0, v2_addr_c = 0, v2_addr_bias = 0;
uint32_t v2_stride_a = 0, v2_stride_c = 0;
int8_t v2_a_buf[128][8192];
int32_t v2_c_acc[128][16];
int32_t v2_bias_buf[2048];
uint32_t v2_stat[5]{};
uint64_t observed_v2_runs = 0;  // Additive transport instrumentation only.

uint32_t PackV2Flags(bool has_bias, bool wb_en, bool skip_cbo_b, bool reuse_a,
                     bool k_accum_init, bool k_accum_last) {
  return (uint32_t(has_bias) << 0) | (uint32_t(wb_en) << 1) |
         (uint32_t(skip_cbo_b) << 2) | (uint32_t(reuse_a) << 3) |
         (uint32_t(k_accum_init) << 4) | (uint32_t(k_accum_last) << 5);
}

int SignedOffset(uint32_t value) {
  const int low = value & 511;
  return low >= 256 ? low - 512 : low;
}
}  // namespace

// Model the command interface. The separate Verilator test covers RTL and AXI.
uint32_t software_cfu_raw(uint32_t funct3, uint32_t command, CfuWord x,
                          CfuWord y) {
  if (funct3 == 1) {
    static int32_t ew_out_mult = 0;
    static int ew_out_shift = 0, ew_out_off = 0, ew_act_min = -128, ew_act_max = 127;
    static uint32_t ew_mode = 0, ew_lshift = 0;
    static int ew_in1_off = 0, ew_in2_off = 0;
    static int32_t ew_lut1[256]{};
    static int32_t ew_lut2[256]{};
    static bool ew_pipe_busy = false;
    static uint32_t ew_pipe_res = 0;

    const auto eval_word = [&](uint32_t a, uint32_t b) -> uint32_t {
      uint32_t out = 0;
      for (int lane = 0; lane < 4; ++lane) {
        const uint8_t au = static_cast<uint8_t>(a >> (8 * lane));
        const uint8_t bu = static_cast<uint8_t>(b >> (8 * lane));
        const int8_t as = static_cast<int8_t>(au);
        const int8_t bs = static_cast<int8_t>(bu);
        int32_t val = 0;
        if (ew_mode == 0) {
          val = (int32_t(as) + ew_in1_off) * (int32_t(bs) + ew_in2_off);
        } else if (ew_mode == 1) {
          val = ew_lut1[au] + ew_lut2[bu];
        } else if (ew_mode == 2) {
          val = ew_lut1[au] - ew_lut2[bu];
        } else {
          const int32_t d = ew_lut1[au] - ew_lut2[bu];
          val = d * d;
        }
        const int32_t req = tflite::MultiplyByQuantizedMultiplier(
                                val, ew_out_mult, ew_out_shift) +
                            ew_out_off;
        const int8_t clamped = static_cast<int8_t>(
            std::max(ew_act_min, std::min(ew_act_max, req)));
        out |= static_cast<uint32_t>(static_cast<uint8_t>(clamped))
               << (8 * lane);
      }
      return out;
    };

    switch (command) {
      case 1: {
        ew_pipe_busy = false;
        const int32_t mult = static_cast<int32_t>(x);
        const int shift = static_cast<int8_t>(y);
        const int off = static_cast<int8_t>(y >> 8);
        const int amin = static_cast<int8_t>(y >> 16);
        const int amax = static_cast<int8_t>(y >> 24);
        if (mult < 0 || shift < -31 || shift > 30 || amin > amax) return 1;
        ew_out_mult = mult;
        ew_out_shift = shift;
        ew_out_off = off;
        ew_act_min = amin;
        ew_act_max = amax;
        return 0;
      }
      case 2: {
        ew_pipe_busy = false;
        if ((x >> 7) != 0 || (y >> 18) != 0) return 1;
        const uint32_t lshift = (x >> 2) & 31u;
        const int off1 = SignedOffset(y);
        const int off2 = SignedOffset(y >> 9);
        if (lshift > 20 || off1 < -128 || off1 > 128 ||
            off2 < -128 || off2 > 128) {
          return 1;
        }
        ew_mode = x & 3u;
        ew_lshift = lshift;
        ew_in1_off = off1;
        ew_in2_off = off2;
        return 0;
      }
      case 3:
      case 4: {
        ew_pipe_busy = false;
        const int32_t mult = static_cast<int32_t>(x);
        const int shift = static_cast<int8_t>(y);
        if (mult < 0 || (y >> 8) != 0 || shift < -31 || shift > 0) return 1;
        const int off = (command == 4) ? ew_in2_off : ew_in1_off;
        int32_t* target = (command == 4) ? ew_lut2 : ew_lut1;
        for (int v = 0; v < 256; ++v) {
          const int32_t shifted =
              (int32_t(static_cast<int8_t>(v)) + off) * (1 << ew_lshift);
          target[v] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
              shifted, mult, shift);
        }
        return 0;
      }
      case 5:
        ew_pipe_busy = false;
        return eval_word(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
      case 6:
        ew_pipe_res =
            eval_word(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
        ew_pipe_busy = true;
        return 0;
      case 7: {
        if (!ew_pipe_busy) return 0;
        const uint32_t ret = ew_pipe_res;
        ew_pipe_res =
            eval_word(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
        return ret;
      }
      case 8: {
        if (!ew_pipe_busy) return 0;
        ew_pipe_busy = false;
        return ew_pipe_res;
      }
      case 9:
        ew_pipe_busy = false;
        if (x > 1 || y > 255) return 1;
        return static_cast<uint32_t>((x == 0 ? ew_lut1 : ew_lut2)[y]);
      default:
        return 1;
    }
  }
  assert(funct3 == 0);
  static int8_t staged[128][64];
  const auto quantize = [](unsigned bank) {
    const int32_t result = tflite::MultiplyByQuantizedMultiplier(
        sums[bank] + bias[bank], output_multiplier, output_shift) + output_offset;
    return static_cast<int8_t>(std::max(output_min, std::min(output_max, result)));
  };
  switch (command) {
    case 16:
      depth = x;
      active_banks = 0;
      a_offset = SignedOffset(y);
      b_offset = SignedOffset(y >> 9);
      return 0;
    case 17:
      active_banks = 0;
      std::memcpy(a, reinterpret_cast<const void*>(x), depth);
      return 0;
    case 18:
      assert(y < bert_accel::kLanes);
      active_banks = 0;
      std::memcpy(b[y], reinterpret_cast<const void*>(x), depth);
      return 0;
    case 19:
      assert(x < bert_accel::kLanes);
      last_mode_v2 = false;
      for (unsigned lane = 0; lane <= x; ++lane) {
        int32_t sum = 0;
        for (int i = 0; i < depth; ++i) {
          sum += (a[i] + a_offset) * (b[lane][i] + b_offset);
        }
        sums[lane] = sum;
        ++dots;
      }
      active_banks = x + 1;
      return 0;
    case 20:
      if (last_mode_v2) {
        return static_cast<uint32_t>(v2_c_acc[x & 127u][y & 15u]);
      }
      assert(x < bert_accel::kLanes);
      return sums[x];
    case 21:
      output_multiplier = static_cast<int32_t>(x);
      output_shift = static_cast<int8_t>(y);
      output_offset = static_cast<int8_t>(y >> 8);
      output_min = static_cast<int8_t>(y >> 16);
      output_max = static_cast<int8_t>(y >> 24);
      quant_valid = output_multiplier >= 0 && output_shift >= -31 &&
                    output_shift <= 30 && output_min <= output_max;
      return !quant_valid;
    case 22:
      if (x >= bert_accel::kLanes) return 1;
      bias[x] = static_cast<int32_t>(y);
      return 0;
    case 23: {
      if (!quant_valid || y == 0 || y > active_banks) return 1;
      auto* output = reinterpret_cast<int8_t*>(x);
      if (fail_writeback_after == 0) {
        // Emulate a failed response after an observable partial write.
        output[0] = 99;
        return 1;
      }
      if (fail_writeback_after > 0) --fail_writeback_after;
      for (unsigned bank = 0; bank < y; ++bank) output[bank] = quantize(bank);
      return 0;
    }
    case 24:
      if (!quant_valid || depth <= 0 || y == 0 || y > bert_accel::kLanes) {
        return 1;
      }
      ++fused_commands;
      software_cfu_raw(0, 19, y - 1, 0);
      return software_cfu_raw(0, 23, x, y);
    case 25: {
      if (!quant_valid || depth <= 0 || x >= 2048 || y == 0 || y > 4) return 1;
      software_cfu_raw(0, 19, y - 1, 0);
      auto* group = staged[x >> 4] + (x & 15) * 4;
      for (unsigned bank = 0; bank < y; ++bank) group[bank] = quantize(bank);
      ++staged_groups;
      return 0;
    }
    case 26: {
      const unsigned length = y & 127;
      if (y >= 16384 || length == 0 || length > 64) return 1;
      auto* output = reinterpret_cast<int8_t*>(x);
      if (fail_writeback_after == 0) {
        output[0] = 99;
        return 1;
      }
      if (fail_writeback_after > 0) --fail_writeback_after;
      std::memcpy(output, staged[y >> 7], length);
      return 0;
    }
    case 27:
      v2_addr_a = x;
      v2_addr_b = y;
      return 0;
    case 28:
      v2_addr_c = x;
      v2_addr_bias = y;
      return 0;
    case 29:
      v2_stride_a = static_cast<uint32_t>(x);
      v2_stride_c = static_cast<uint32_t>(y);
      return 0;
    case 30: {
      ++observed_v2_runs;
      const uint32_t mode = static_cast<uint32_t>(x);
      const bool has_bias = (v2_flags & (1u << 0)) != 0;
      const bool wb_en = (v2_flags & (1u << 1)) != 0;
      const bool reuse_a = (v2_flags & (1u << 3)) != 0;
      const bool k_accum_init = (v2_flags & (1u << 4)) != 0;
      const bool k_accum_last = (v2_flags & (1u << 5)) != 0;
      if (!v2_dim_valid || mode > 2u ||
          (mode != 1u && wb_en && k_accum_last && !quant_valid)) {
        return 1;
      }
      last_mode_v2 = true;
      const uint32_t eff_stride_a = v2_stride_a ? v2_stride_a : v2_K;
      const uint32_t eff_stride_c = v2_stride_c ? v2_stride_c : v2_N;
      const uint32_t row_words = (v2_K + 3u) >> 2;
      const uint32_t max_m_block = row_words <= 128  ? 128u :
                                   row_words <= 256  ? 64u :
                                   row_words <= 512  ? 32u :
                                   row_words <= 1024 ? 16u : 8u;
      const auto* a_ptr = reinterpret_cast<const int8_t*>(v2_addr_a);
      const auto* b_ptr = reinterpret_cast<const int8_t*>(v2_addr_b);
      auto* c_ptr = reinterpret_cast<int8_t*>(v2_addr_c);

      if (mode != 1u && has_bias && v2_addr_bias != 0) {
        std::memcpy(v2_bias_buf, reinterpret_cast<const void*>(v2_addr_bias),
                    v2_N * sizeof(int32_t));
      }
      if (mode == 1u) {
        const uint32_t rows = std::min(v2_M, max_m_block);
        for (uint32_t r = 0; r < rows; ++r) {
          std::memcpy(v2_a_buf[r], a_ptr + size_t(r) * eff_stride_a, v2_K);
        }
        v2_stat[0] = (rows * v2_K + 3u) >> 2;
        v2_stat[1] = 0;
        v2_stat[2] = 0;
        v2_stat[3] = 0;
        v2_stat[4] = v2_stat[0];
        return 0;
      }

      uint32_t total_mac = 0;
      for (uint32_t m_base = 0; m_base < v2_M; m_base += max_m_block) {
        const uint32_t m_rows = std::min(max_m_block, v2_M - m_base);
        if (!((mode == 2u || reuse_a) && m_base == 0)) {
          for (uint32_t r = 0; r < m_rows; ++r) {
            std::memcpy(v2_a_buf[r],
                        a_ptr + size_t(m_base + r) * eff_stride_a, v2_K);
          }
        }
        for (uint32_t n_base = 0; n_base < v2_N; n_base += 16u) {
          const uint32_t active_cols = std::min(16u, v2_N - n_base);
          for (uint32_t r = 0; r < m_rows; ++r) {
            for (uint32_t c = 0; c < active_cols; ++c) {
              int32_t acc = k_accum_init ? 0 : v2_c_acc[r][c];
              const int8_t* b_row = b_ptr + size_t(n_base + c) * v2_K;
              for (uint32_t k = 0; k < v2_K; ++k) {
                acc += (int32_t(v2_a_buf[r][k]) + v2_a_off) *
                       (int32_t(b_row[k]) + v2_b_off);
              }
              v2_c_acc[r][c] = acc;
              ++dots;
            }
          }
          total_mac += ((m_rows + 7u) >> 3) * v2_K;
          if (wb_en && k_accum_last) {
            auto* tile_out = c_ptr + size_t(m_base) * eff_stride_c + n_base;
            if (fail_writeback_after == 0) {
              tile_out[0] = 99;
              return 1;
            }
            if (fail_writeback_after > 0) --fail_writeback_after;
            for (uint32_t r = 0; r < m_rows; ++r) {
              for (uint32_t c = 0; c < active_cols; ++c) {
                const int32_t bval =
                    (has_bias && v2_addr_bias != 0) ? v2_bias_buf[n_base + c] : 0;
                int32_t q = tflite::MultiplyByQuantizedMultiplier(
                    v2_c_acc[r][c] + bval, output_multiplier, output_shift) +
                    output_offset;
                tile_out[size_t(r) * eff_stride_c + c] =
                    static_cast<int8_t>(std::max(output_min, std::min(output_max, q)));
              }
            }
          }
        }
      }
      v2_stat[0] = (v2_N * v2_K + 3u) >> 2;
      v2_stat[1] = total_mac;
      v2_stat[2] = (wb_en && k_accum_last) ? (v2_M * v2_N) : 0u;
      v2_stat[3] = (v2_N > 16u && total_mac > 0) ? std::min(v2_stat[0], total_mac) : 0u;
      v2_stat[4] = v2_stat[0] + v2_stat[1];
      return 0;
    }
    case 31:
      return x < 5u ? v2_stat[x] : 0u;
    case 32: {
      const uint32_t m = static_cast<uint32_t>(x) & 0xFFFFu;
      const uint32_t n = (static_cast<uint32_t>(x) >> 16) & 0xFFFFu;
      const uint32_t k = static_cast<uint32_t>(y) & 0xFFFFu;
      const uint32_t flags = (static_cast<uint32_t>(y) >> 16) & 0xFFFFu;
      if (m == 0 || n == 0 || k == 0 || k > 8192 || ((flags & 1u) && n > 2048)) {
        v2_dim_valid = false;
        return 1;
      }
      v2_M = m;
      v2_N = n;
      v2_K = k;
      v2_flags = flags;
      v2_dim_valid = true;
      return 0;
    }
    case 33:
      v2_a_off = SignedOffset(static_cast<uint32_t>(x));
      v2_b_off = SignedOffset(static_cast<uint32_t>(x) >> 9);
      return 0;
    default:
      assert(false && "unknown NPU command");
      return 1;
  }
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 3 && std::strcmp(argv[2], "--gemm-only") == 0) {
    bert_gemm_v2_test::Run(fail_writeback_after, observed_v2_runs);
    return 0;
  }
  if (argc == 3 && std::strcmp(argv[2], "--fc-only") == 0) {
    bert_fc_v2_test::Run(fail_writeback_after, observed_v2_runs);
    return 0;
  }
  if (argc == 3 && std::strcmp(argv[2], "--bmm-only") == 0) {
    bert_bmm_v2_test::Run(fail_writeback_after, observed_v2_runs);
    return 0;
  }
  const bool fc_public_only = argc == 3 && std::strcmp(argv[2], "--fc-public-only") == 0;
  const bool v2_public_only = argc == 3 && std::strcmp(argv[2], "--v2-public-only") == 0;
  if (argc != 2 && !fc_public_only && !v2_public_only) return 2;
  bert_accel::V2FCMode() = false;
  bert_accel::V2BMMMode() = false;
  const int8_t lhs[] = {1, 2, 3, 4};
  const int8_t rhs[] = {2, 2, 2, 2};
  int8_t result[] = {91, 91, 91};
  assert(software_cfu_raw(0, 16, 4, 0) == 0);
  assert(software_cfu_raw(0, 17, reinterpret_cast<CfuWord>(lhs), 0) == 0);
  assert(software_cfu_raw(0, 18, reinterpret_cast<CfuWord>(rhs), 0) == 0);
  assert(software_cfu_raw(0, 19, 0, 0) == 0);
  assert(software_cfu_raw(0, 21, 1u << 30, 0x7f800000u) == 0);
  assert(software_cfu_raw(0, 22, 0, 2) == 0);
  assert(software_cfu_raw(0, 23, reinterpret_cast<CfuWord>(result + 1), 1) == 0);
  assert(result[0] == 91 && result[1] == 11 && result[2] == 91);
  assert(software_cfu_raw(0, 20, 0, 0) == 20);

  const int32_t input_dims[] = {2, 4}, filter_dims[] = {1, 4};
  const int32_t output_dims[] = {2, 1};
  const int8_t fc_input[] = {1, 2, 3, 4, -1, -2, -3, -4};
  const int32_t fc_bias[] = {2};
  int8_t fc_output[] = {91, 91};
  tflite::FullyConnectedParams fc_params{};
  fc_params.output_multiplier = 1 << 30;
  fc_params.quantized_activation_min = -128;
  fc_params.quantized_activation_max = 127;
  for (bool fused : {false, true}) {
    bert_accel::FusedWritebackMode() = fused;
    fc_output[0] = fc_output[1] = 91;
    const uint64_t before = fused_commands;
    fail_writeback_after = 1;
    bert_accel::WritebackCounters() = {};
    tflite::reference_integer_ops::FullyConnected(
        fc_params, tflite::RuntimeShape(2, input_dims), fc_input,
        tflite::RuntimeShape(2, filter_dims), rhs, tflite::RuntimeShape(1),
        fc_bias, tflite::RuntimeShape(2, output_dims), fc_output);
    assert(fail_writeback_after == 0);
    assert(fused_commands - before == (fused ? 2u : 0u));
    assert(bert_accel::WritebackCounters().failed == 1);
    assert(fc_output[0] == 11 && fc_output[1] == -9);
    fail_writeback_after = -1;
  }

  // Force an error after the first row was flushed, then verify that the
  // reference path replaces both rows, including the partial second write.
  const int32_t row_filter_dims[] = {5, 4}, row_output_dims[] = {2, 5};
  int8_t row_weights[20];
  int8_t row_output[10]{};
  std::fill_n(row_weights, 20, 2);
  bert_accel::RowWritebackMode() = true;
  bert_accel::WritebackCounters() = {};
  fail_writeback_after = 1;
  const uint64_t staged_before_error = staged_groups;
  tflite::reference_integer_ops::FullyConnected(
      fc_params, tflite::RuntimeShape(2, input_dims), fc_input,
      tflite::RuntimeShape(2, row_filter_dims), row_weights, tflite::RuntimeShape(1),
      nullptr, tflite::RuntimeShape(2, row_output_dims), row_output);
  assert(staged_groups - staged_before_error == 4);
  assert(fail_writeback_after == 0 && bert_accel::WritebackCounters().failed == 1);
  for (int i = 0; i < 10; ++i) assert(row_output[i] == (i < 5 ? 10 : -10));
  fail_writeback_after = -1;

  // Verify CFU v2 (funct7 = 32, 33, 27..31, shared 20/21) host model.
  {
    assert(software_cfu_raw(0, 30, 0, 0) == 1);
    assert(software_cfu_raw(0, 32, 0 | (4u << 16), 16) == 1);
    assert(software_cfu_raw(0, 32, 4u | (2049u << 16),
                            16u | (PackV2Flags(true, false, false, false, true, true) << 16)) == 1);

    constexpr uint32_t M = 3, N = 5, K = 125, kStrideA = 128, kStrideC = 8;
    std::vector<int8_t> a_src(M * kStrideA, 0x55);
    std::vector<int8_t> b1_src(N * K), b2_src(N * K);
    std::vector<int32_t> v2_bias(N);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < K; ++k) {
        a_src[m * kStrideA + k] = static_cast<int8_t>((int(m * 31 + k) % 255) - 128);
      }
    }
    const auto a_orig = a_src;
    for (uint32_t n = 0; n < N; ++n) {
      v2_bias[n] = int32_t(n * 17) - 30;
      for (uint32_t k = 0; k < K; ++k) {
        b1_src[n * K + k] = static_cast<int8_t>((int(n * 19 + k) % 255) - 128);
        b2_src[n * K + k] = static_cast<int8_t>((int(n * 7 + k * 3) % 13) - 6);
      }
    }

    const int a_off = -128, b_off = 128;
    const uint32_t off_packed =
        (uint32_t(a_off) & 511u) | ((uint32_t(b_off) & 511u) << 9);
    std::vector<int8_t> c_out(M * kStrideC, 77);
    const uint32_t f_raw = PackV2Flags(false, false, false, false, true, false);
    assert(software_cfu_raw(0, 32, M | (N << 16), K | (f_raw << 16)) == 0);
    assert(software_cfu_raw(0, 33, off_packed, 0) == 0);
    assert(software_cfu_raw(0, 27, reinterpret_cast<CfuWord>(a_src.data()),
                            reinterpret_cast<CfuWord>(b1_src.data())) == 0);
    assert(software_cfu_raw(0, 28, reinterpret_cast<CfuWord>(c_out.data()), 0) == 0);
    assert(software_cfu_raw(0, 29, kStrideA, kStrideC) == 0);
    // Load A only, clobber source A, then reuse A via mode=2 + shared cmd 20
    assert(software_cfu_raw(0, 30, 1, 0) == 0);
    std::fill(a_src.begin(), a_src.end(), 0);
    assert(software_cfu_raw(0, 30, 2, 0) == 0);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (uint32_t k = 0; k < K; ++k) {
          acc += (int32_t(a_orig[m * kStrideA + k]) + a_off) *
                 (int32_t(b1_src[n * K + k]) + b_off);
        }
        assert(software_cfu_raw(0, 20, m, n) == static_cast<uint32_t>(acc));
      }
    }

    // Two-slice accumulation (k_accum_init=0) + bias + quantized writeback + retry
    assert(software_cfu_raw(0, 21, 1u << 29,
                            uint32_t(uint8_t(-3)) | (uint32_t(uint8_t(5)) << 8) |
                            (uint32_t(uint8_t(-100)) << 16) |
                            (uint32_t(uint8_t(110)) << 24)) == 0);
    const uint32_t f_acc = PackV2Flags(true, true, false, true, false, true);
    assert(software_cfu_raw(0, 32, M | (N << 16), K | (f_acc << 16)) == 0);
    assert(software_cfu_raw(0, 27, reinterpret_cast<CfuWord>(a_src.data()),
                            reinterpret_cast<CfuWord>(b2_src.data())) == 0);
    assert(software_cfu_raw(0, 28, reinterpret_cast<CfuWord>(c_out.data()),
                            reinterpret_cast<CfuWord>(v2_bias.data())) == 0);
    fail_writeback_after = 0;
    assert(software_cfu_raw(0, 30, 2, 0) == 1);
    assert(c_out[0] == 99);
    fail_writeback_after = -1;

    // Re-run slice 1 (init) + slice 2 (accum + wb) cleanly
    const uint32_t f_s1 = PackV2Flags(false, false, false, true, true, false);
    assert(software_cfu_raw(0, 32, M | (N << 16), K | (f_s1 << 16)) == 0);
    assert(software_cfu_raw(0, 27, reinterpret_cast<CfuWord>(a_src.data()),
                            reinterpret_cast<CfuWord>(b1_src.data())) == 0);
    assert(software_cfu_raw(0, 30, 2, 0) == 0);
    assert(software_cfu_raw(0, 32, M | (N << 16), K | (f_acc << 16)) == 0);
    assert(software_cfu_raw(0, 27, reinterpret_cast<CfuWord>(a_src.data()),
                            reinterpret_cast<CfuWord>(b2_src.data())) == 0);
    assert(software_cfu_raw(0, 30, 2, 0) == 0);
    assert(software_cfu_raw(0, 31, 1, 0) > 0 && software_cfu_raw(0, 31, 4, 0) > 0);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (uint32_t k = 0; k < K; ++k) {
          acc += (int32_t(a_orig[m * kStrideA + k]) + a_off) *
                 (int32_t(b1_src[n * K + k]) + b_off +
                  int32_t(b2_src[n * K + k]) + b_off);
        }
        int32_t q = tflite::MultiplyByQuantizedMultiplier(
            acc + v2_bias[n], 1 << 29, -3) + 5;
        int8_t exp = static_cast<int8_t>(std::max(-100, std::min(110, q)));
        assert(c_out[m * kStrideC + n] == exp);
      }
      for (uint32_t pad = N; pad < kStrideC; ++pad) {
        assert(c_out[m * kStrideC + pad] == 77);
      }
    }

    // Verify legacy cmd 19 resets last_mode_v2 for cmd 20.
    assert(software_cfu_raw(0, 16, 4, 0) == 0);
    assert(software_cfu_raw(0, 17, reinterpret_cast<CfuWord>(lhs), 0) == 0);
    assert(software_cfu_raw(0, 18, reinterpret_cast<CfuWord>(rhs), 0) == 0);
    assert(software_cfu_raw(0, 19, 0, 0) == 0);
    assert(software_cfu_raw(0, 20, 0, 0) == 20);
    std::puts("PASS CFU v2 (32, 33, 27..31, shared 20/21) software_cfu_raw model self-tests");
  }

  // Verify Phase 4C funct3=1 elementwise host model self-tests.
  {
    assert(software_cfu_raw(1, 0, 0, 0) == 1);
    assert(software_cfu_raw(1, 10, 0, 0) == 1);
    assert(software_cfu_raw(1, 1, 0x80000000u, 0) == 1);
    assert(software_cfu_raw(1, 1, 1u << 30,
                            (uint32_t(uint8_t(10)) << 16) |
                            (uint32_t(uint8_t(-10)) << 24)) == 1);  // min > max rejected
    assert(software_cfu_raw(1, 1, 1u << 30, 0xe0u) == 1);  // shift=-32 rejected
    assert(software_cfu_raw(1, 2, (21u << 2), 0) == 1);    // left_shift=21 rejected
    assert(software_cfu_raw(1, 3, 1u << 30, 1u) == 1);     // lut shift=+1 rejected
    assert(software_cfu_raw(1, 1, 1u << 30,
                            uint32_t(uint8_t(-6)) | (uint32_t(uint8_t(3)) << 8) |
                            (uint32_t(uint8_t(-100)) << 16) |
                            (uint32_t(uint8_t(110)) << 24)) == 0);
    assert(software_cfu_raw(1, 2, 0u, (10u & 511u) | ((uint32_t(-5) & 511u) << 9)) == 0);
    const uint32_t w0 = 0x0102fe80u;
    const uint32_t w1 = 0x05f00304u;
    const uint32_t sync0 = software_cfu_raw(1, 5, w0, w1);
    assert(software_cfu_raw(1, 6, w0, w1) == 0);
    assert(software_cfu_raw(1, 7, w1, w0) == sync0);
    assert(software_cfu_raw(1, 8, 0, 0) == software_cfu_raw(1, 5, w1, w0));
    std::puts("PASS Phase 4C (funct3=1, funct7=1..9) elementwise host model self-tests");
  }

  bert_cfu_v2_driver_test::Run(fail_writeback_after);

  std::ifstream input(argv[1], std::ios::binary);
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
  if (bytes.empty()) return 2;
  bert_accel::SetHostMemory(0, arena, sizeof(arena));
  bert_accel::SetHostMemory(1, bytes.data(), bytes.size());
  const auto* model = tflite::GetModel(bytes.data());
  if (model->version() != TFLITE_SCHEMA_VERSION) return 2;
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) return 3;

  const size_t count = model_io_sample_count();
  assert(count == sizeof(public_golden_output) / sizeof(public_golden_output[0]));
  for (int mode = v2_public_only ? 4 : fc_public_only ? 3 : 0;
       mode < (fc_public_only ? 4 : 5); ++mode) {
    bert_accel::V2FCMode() = mode >= 3;
    bert_accel::V2BMMMode() = mode == 4;
    const bool fused = mode == 1;
    const bool row_writeback = mode == 2;
    bert_accel::FusedWritebackMode() = fused;
    bert_accel::RowWritebackMode() = row_writeback;
    for (size_t sample = 0; sample < count; ++sample) {
      model_io_prepare_input(interpreter.input(0), sample);
      model_io_prepare_input(interpreter.input(1), sample);
      const uint64_t before = dots;
      const uint64_t fused_before = fused_commands;
      const uint64_t staged_before = staged_groups;
      bert_accel::WritebackCounters() = {};
      bert_accel::gemm_v2::Counters() = {};
      bert_accel::elemwise::Counters() = {};
      const auto runs_before = observed_v2_runs;
      if (interpreter.Invoke() != kTfLiteOk) return 4;
      const auto ew = bert_accel::elemwise::Counters();
      assert(ew.mul_ok == 60 && ew.sub_ok == 18 && ew.sqdiff_ok == 17);
#if BERT_USE_NPU_ADD
      assert(ew.add_ok == 67 && ew.fallback == 0);
#else
      assert(ew.add_ok == 0 && ew.fallback == 0);
#endif
      std::printf("Elementwise routes: ADD=%u MUL=%u SUB=%u SQDIFF=%u fallback=%u\n",
                  ew.add_ok, ew.mul_ok, ew.sub_ok, ew.sqdiff_ok, ew.fallback);
      const auto* output = interpreter.output(0);
      if (output->type != kTfLiteFloat32 || output->bytes != 2 * sizeof(float)) return 5;
      for (int i = 0; i < 2; ++i) {
        const float delta = std::fabs(output->data.f[i] - public_golden_output[sample][i]);
        std::printf("Test %zu output %d: %.8f expected %.8f delta %.8f\n",
                    sample, i, output->data.f[i], public_golden_output[sample][i], delta);
        if (!(delta <= 1e-4f)) return 5;
      }
      std::printf("PASS public_test_%zu (%llu NPU dot products)\n", sample,
                  static_cast<unsigned long long>(dots - before));
      if (dots == before || (fused_commands > fused_before) != fused ||
          (staged_groups > staged_before) != row_writeback) return 6;
      const auto writeback = bert_accel::WritebackCounters();
      std::printf("NPU writeback matrices: %u complete, %u fallback\n",
                  writeback.completed, writeback.failed);
      if ((mode != 4 && writeback.completed == 0) || writeback.failed != 0) return 7;
      const auto& routes = bert_accel::gemm_v2::Counters();
      if (mode >= 3) {
        const unsigned bmm = mode == 4 ? 128 : 0;
        assert(routes.successful == 50 + bmm && routes.by_operator[1] == 50);
        assert(routes.by_operator[2] == bmm);
        assert(routes.commands30 == 50 + bmm && observed_v2_runs - runs_before == 50 + bmm);
        assert(routes.legacy == 128 - bmm && routes.reference == 0);
        assert(routes.configuration_failed == 0 && routes.run_failed == 0);
        assert(routes.shapes[0] == 32 && routes.shapes[1] == 8 && routes.shapes[2] == 8);
        assert(routes.shapes[3] == 1 && routes.shapes[4] == 1);
        assert(routes.shapes[5] == bmm / 2 && routes.shapes[6] == bmm / 2);
        for (auto reason : routes.reasons) assert(reason == 0);
        std::printf("V2 routes: FC=50 BMM=%u success=%u RUN30=%u legacy=%u reference=0 shapes=32,8,8,1,1,%u,%u\n",
                     bmm, 50+bmm, 50+bmm, 128-bmm, bmm/2, bmm/2);
      } else {
        assert(routes.successful == 0 && observed_v2_runs == runs_before);
        assert(routes.legacy == 178 && routes.reference == 0);
      }
    }
    std::printf("PASS %zu/%zu public cases through host NPU command model (%s)\n",
                count, count, mode == 4 ? "FC v2 / BMM v2" : mode == 3 ? "FC v2 / BMM legacy" :
                (row_writeback ? "row writeback" : (fused ? "fused" : "separate")));
  }
}
