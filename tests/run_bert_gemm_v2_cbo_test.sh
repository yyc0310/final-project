#!/usr/bin/env bash
# Host-only ELF/cache-policy tests. Run with bash from any working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
run_variant() {
    local name=$1
    shift
    "${HOST_CXX:-g++}" -std=c++11 -O2 -Wall -Wextra -Werror \
        -DBERT_NPU_HOST_TEST=1 -IPlatform/sw/app "$@" \
        tests/bert_gemm_v2_cbo_test.cc -o "$tmp/test"
    "$tmp/test"
    printf 'PASS %s\n' "$name"
}
run_variant off -DBERT_GEMM_V2_SKIP_MODEL_CLEAN=0
on=-DBERT_GEMM_V2_SKIP_MODEL_CLEAN=1
run_variant on "$on"
run_variant no_diagnostics "$on" -DBERT_GEMM_V2_DIAGNOSTICS=0
run_variant no_model "$on" -DTEST_NO_MODEL
run_variant no_length "$on" -DTEST_NO_LEN
run_variant negative_length "$on" -DTEST_MODEL_LEN=-1
run_variant zero_length "$on" -DTEST_MODEL_LEN=0
run_variant outside_rodata "$on" -DTEST_MODEL_LEN=2147483647
