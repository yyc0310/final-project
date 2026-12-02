.DEFAULT_GOAL := sw_build

VERILATOR ?= verilator
.PHONY: prog run sw_build test test-rtl test-host
prog run sw_build:
	$(MAKE) -C Platform $@

test: test-rtl test-host

test-rtl:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/npu_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -Wno-UNSIGNED \
			--Mdir "$$build_dir" --top-module NPU \
			Platform/hw/srcs/NPU.v "$(CURDIR)/tests/npu_matmul_test.cc"; \
		"$$build_dir/VNPU"

test-host:
	python3 tests/run_bert_public_host.py
