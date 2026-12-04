.DEFAULT_GOAL := sw_build

VERILATOR ?= verilator
.PHONY: prog run sw_build test test-rtl test-host test-softmax test-uart test-add test-transpose-mean
prog run sw_build:
	$(MAKE) -C Platform $@

test: test-rtl test-host test-softmax test-uart test-add test-transpose-mean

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
