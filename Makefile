BUILD_DIR      := build
BUILD_MLX_DIR  := build_mlx
BUILD_ROCM_DIR := build_rocm
BUILD_CPU_DIR  := build_cpu
PYTHON         ?= python3
GPU_BACKEND    ?= auto
CMAKE_FLAGS    := -G Ninja -DCMAKE_BUILD_TYPE=Release

.PHONY: all config build build-mlx build-rocm build-cpu test test-mlx test-rocm bench mnist clean

all: build

config:
	@if [ ! -f $(BUILD_DIR)/build.ninja ]; then \
	    GPU_CMAKE_FLAGS=$$($(PYTHON) cmake/detect_gpu_flags.py --backend "$(GPU_BACKEND)") || exit 1; \
	    cmake -B $(BUILD_DIR) $(CMAKE_FLAGS) -DLLMOO_BACKEND=GGML $$GPU_CMAKE_FLAGS; \
	fi

build: config
	ninja -C $(BUILD_DIR)

build-mlx:
	@if [ ! -f $(BUILD_MLX_DIR)/build.ninja ]; then \
	    cmake -B $(BUILD_MLX_DIR) $(CMAKE_FLAGS) -DLLMOO_BACKEND=MLX -DLLMOO_MLX_USE_SUBMODULE=ON; \
	fi
	ninja -C $(BUILD_MLX_DIR)

build-rocm:
	@if [ ! -f $(BUILD_ROCM_DIR)/build.ninja ]; then \
	    cmake -B $(BUILD_ROCM_DIR) $(CMAKE_FLAGS) -DLLMOO_BACKEND=ROCM -DCMAKE_HIP_ARCHITECTURES=gfx1100; \
	fi
	ninja -C $(BUILD_ROCM_DIR)

build-cpu:
	@if [ ! -f $(BUILD_CPU_DIR)/build.ninja ]; then \
	    cmake -B $(BUILD_CPU_DIR) $(CMAKE_FLAGS) -DLLMOO_BACKEND=CPU; \
	fi
	ninja -C $(BUILD_CPU_DIR)

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

test-mlx: build-mlx
	ctest --test-dir $(BUILD_MLX_DIR) --output-on-failure

test-rocm: build-rocm
	ctest --test-dir $(BUILD_ROCM_DIR) --output-on-failure

bench: build build-mlx
	bash scripts/bench_compare.sh

mnist: build
	./$(BUILD_DIR)/train_mnist

clean:
	rm -rf $(BUILD_DIR) $(BUILD_MLX_DIR) $(BUILD_ROCM_DIR) $(BUILD_CPU_DIR)
