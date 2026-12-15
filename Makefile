.DEFAULT_GOAL := sw_build

VERILATOR ?= verilator
.PHONY: prog run sw_build test test-rtl test-core2d test-elemwise-rtl test-elemwise test-host test-softmax test-uart test-postprocess test-writeback test-writeback-tile test-writeback-rows test-cfu-v2-encoding test-dcache test-cpu test-add test-transpose-mean
prog run sw_build:
	$(MAKE) -C Platform $@

test: test-rtl test-core2d test-elemwise-rtl test-elemwise test-host test-softmax test-uart test-postprocess test-writeback test-writeback-tile test-writeback-rows test-add test-transpose-mean

test-rtl:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/npu_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -Wno-UNSIGNED \
			-CFLAGS "-O2 -I$(CURDIR)/tflite-micro -I$(CURDIR)/tflite-micro/third_party/gemmlowp -UNDEBUG" \
			--Mdir "$$build_dir" --top-module NPU \
			$(sort $(wildcard Platform/hw/srcs/*.v)) \
			"$(CURDIR)/tests/npu_matmul_test.cc"; \
		"$$build_dir/VNPU"

test-core2d:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/core2d_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -Wno-UNSIGNED \
			-CFLAGS "-O2 -UNDEBUG" \
			--Mdir "$$build_dir" --top-module npu_core_2d \
			Platform/hw/srcs/PE_mac.v Platform/hw/srcs/MAC_Array_8x16.v \
			Platform/hw/srcs/npu_axi_read_dma.v Platform/hw/srcs/npu_core_2d.v \
			"$(CURDIR)/tests/npu_core_2d_test.cc"; \
		"$$build_dir/Vnpu_core_2d"

test-host:
	python3 tests/run_bert_public_host.py

.PHONY: test-gemm-v2
test-gemm-v2:
	python3 tests/run_bert_public_host.py --suite gemm --build-dir Platform/build/member2-host

.PHONY: test-fc-v2
test-fc-v2:
	python3 tests/run_bert_public_host.py --suite fc --build-dir Platform/build/member2-host

.PHONY: test-fc-public-v2
test-fc-public-v2:
	python3 tests/run_bert_public_host.py --suite fc-public --build-dir Platform/build/member2-host

.PHONY: test-bmm-v2 test-public-v2
test-bmm-v2:
	python3 tests/run_bert_public_host.py --suite bmm --build-dir Platform/build/member2-host
test-public-v2:
	python3 tests/run_bert_public_host.py --suite v2-public --build-dir Platform/build/member2-host

# Functional v2 driver regressions use the existing NPU model in test-host.
# This fast transport test checks exact encodings, validation and pointer width.
test-cfu-v2-encoding:
	@set -e; \
		build_dir=$$(mktemp -d); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(CXX) -std=c++11 -O2 -Wall -Wextra -Werror -UNDEBUG \
			-IPlatform/sw/app tests/bert_cfu_v2_encoding_test.cc \
			-o "$$build_dir/cfu_v2_encoding"; \
		"$$build_dir/cfu_v2_encoding"

test-softmax:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/softmax_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(CXX) -std=c++11 -O2 -UNDEBUG \
			-IPlatform/sw/tflm_patches -Itflite-micro \
			-Itflite-micro/third_party/gemmlowp \
			tests/softmax_regression.cc \
			tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc \
			-o "$$build_dir/softmax_regression"; \
		"$$build_dir/softmax_regression"

test-uart:
	python3 tests/test_compare_board_uart.py

test-postprocess:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/postprocess_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 \
			-CFLAGS "-I$(CURDIR)/tflite-micro -I$(CURDIR)/tflite-micro/third_party/gemmlowp -UNDEBUG" \
			--Mdir "$$build_dir" --top-module npu_quantized_postprocess \
			Platform/hw/srcs/npu_quantized_postprocess.v \
			"$(CURDIR)/tests/npu_postprocess_test.cc"; \
		"$$build_dir/Vnpu_quantized_postprocess"

test-writeback:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/writeback_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -CFLAGS "-UNDEBUG" \
			--Mdir "$$build_dir" --top-module npu_axi_writeback \
			Platform/hw/srcs/npu_axi_writeback.v \
			"$(CURDIR)/tests/npu_writeback_test.cc"; \
		"$$build_dir/Vnpu_axi_writeback"

test-writeback-tile:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/writeback_tile_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -CFLAGS "-UNDEBUG" \
			--Mdir "$$build_dir" --top-module npu_writeback_tile_compare \
			Platform/hw/srcs/npu_axi_writeback.v \
			Platform/hw/srcs/npu_writeback_tile.v \
			tests/npu_writeback_tile_compare.v \
			"$(CURDIR)/tests/npu_writeback_tile_test.cc"; \
		"$$build_dir/Vnpu_writeback_tile_compare"

test-writeback-rows:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/writeback_rows_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -CFLAGS "-UNDEBUG" \
			--Mdir "$$build_dir" --top-module npu_writeback_rows \
			Platform/hw/srcs/npu_writeback_rows.v \
			"$(CURDIR)/tests/npu_writeback_rows_test.cc"; \
		"$$build_dir/Vnpu_writeback_rows"

test-dcache:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/dcache_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -Wno-UNSIGNED \
			-CFLAGS "-O2 -UNDEBUG" \
			--Mdir "$$build_dir" --top-module dcache_pro \
			Platform/hw/srcs/sources_1/imports/dcache_pro.v \
			Platform/hw/srcs/sources_1/imports/way_32Bx1024.v \
			Platform/hw/srcs/sources_1/imports/plru_3b.v \
			Platform/hw/srcs/sources_1/imports/DistributedRAM.v \
			Platform/hw/srcs/sources_1/imports/SDPBRAM.v \
			Platform/hw/srcs/sources_1/imports/SDPBRAMD.v \
			"$(CURDIR)/tests/dcache_pro_test.cc"; \
		"$$build_dir/Vdcache_pro"

CPU_VERILATOR_SRCS = $(filter-out \
	Platform/hw/srcs/sources_1/imports/SoC.v \
	Platform/hw/srcs/sources_1/imports/BootROM.v \
	Platform/hw/srcs/sources_1/imports/SPBROM.v \
	Platform/hw/srcs/sources_1/imports/dcache_axiBus_bridge.v \
	Platform/hw/srcs/sources_1/imports/icache_axiBus_bridge.v,\
	$(sort $(wildcard Platform/hw/srcs/sources_1/imports/*.v) $(wildcard Platform/hw/srcs/sources_1/imports/*.sv)))

test-cpu:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/cpu_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		riscv64-unknown-elf-gcc -march=rv32im -mabi=ilp32 -O2 -nostdlib -ffreestanding \
			-T tests/cpu_core.ld tests/cpu_core_crt0.S tests/cpu_core_prog.c \
			-o "$$build_dir/prog.elf" -lgcc; \
		riscv64-unknown-elf-objcopy -O binary "$$build_dir/prog.elf" "$$build_dir/prog.bin"; \
		$(VERILATOR) --cc --exe --build -j 2 \
			-Wno-UNSIGNED -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-CASEINCOMPLETE -Wno-LATCH -Wno-UNOPTFLAT \
			-Wno-TIMESCALEMOD -Wno-CMPCONST \
			-IPlatform/hw/srcs/sources_1 -IPlatform/hw/srcs/sources_1/imports \
			-CFLAGS "-O2 -UNDEBUG" \
			--Mdir "$$build_dir" --top-module CPU \
			$(CPU_VERILATOR_SRCS) tests/cpu_bootrom_stub.v \
			"$(CURDIR)/tests/cpu_core_test.cc"; \
		"$$build_dir/VCPU" "$$build_dir/prog.bin"
test-add:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/add_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(CXX) -std=c++11 -O2 -UNDEBUG \
			-IPlatform/sw/tflm_patches -Itflite-micro \
			-Itflite-micro/third_party/gemmlowp \
			tests/add_regression.cc \
			tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc \
			-o "$$build_dir/add_regression"; \
		"$$build_dir/add_regression"

test-transpose-mean:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/transpose_mean_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(CXX) -std=c++11 -O2 -UNDEBUG \
			-IPlatform/sw/tflm_patches -Itflite-micro \
			-Itflite-micro/third_party/gemmlowp -Itflite-micro/third_party/ruy \
			tests/transpose_mean_regression.cc \
			-o "$$build_dir/transpose_mean_regression"; \
		"$$build_dir/transpose_mean_regression"

test-elemwise-rtl:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/elemwise_rtl_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(VERILATOR) --cc --exe --build -j 2 -Wno-UNSIGNED \
			-CFLAGS "-O2 -I$(CURDIR)/tflite-micro -I$(CURDIR)/tflite-micro/third_party/gemmlowp -UNDEBUG" \
			--Mdir "$$build_dir" --top-module npu_elemwise \
			Platform/hw/srcs/npu_elemwise.v \
			"$(CURDIR)/tests/npu_elemwise_test.cc"; \
		"$$build_dir/Vnpu_elemwise"

test-elemwise:
	@mkdir -p "$(CURDIR)/Platform/build"
	@set -e; \
		build_dir=$$(mktemp -d "$(CURDIR)/Platform/build/elemwise_test.XXXXXX"); \
		trap 'rm -rf "$$build_dir"' EXIT; \
		$(CXX) -std=c++11 -O2 -UNDEBUG -DBERT_USE_NPU=1 -DBERT_USE_NPU_ADD=1 \
			-IPlatform/sw/app -IPlatform/sw/tflm_patches -Itflite-micro \
			-Itflite-micro/third_party/gemmlowp -Itflite-micro/third_party/ruy \
			tests/elemwise_regression.cc \
			tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc \
			-o "$$build_dir/elemwise_npu"; \
		"$$build_dir/elemwise_npu"; \
		$(CXX) -std=c++11 -O2 -UNDEBUG -DBERT_USE_NPU=0 \
			-IPlatform/sw/app -IPlatform/sw/tflm_patches -Itflite-micro \
			-Itflite-micro/third_party/gemmlowp -Itflite-micro/third_party/ruy \
			tests/elemwise_regression.cc \
			tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc \
			-o "$$build_dir/elemwise_sw"; \
		"$$build_dir/elemwise_sw"
