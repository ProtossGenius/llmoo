BUILD_DIR      := build
BUILD_MLX_DIR  := build_mlx
BUILD_ROCM_DIR := build_rocm
BUILD_CPU_DIR  := build_cpu
CMAKE_FLAGS    := -G Ninja -DCMAKE_BUILD_TYPE=Release

.PHONY: all config build build-mlx build-rocm build-cpu web test test-mlx test-rocm test-cpu test-web bench mnist clean

all: build

config:
	@if [ ! -f $(BUILD_DIR)/build.ninja ]; then \
	    cmake -B $(BUILD_DIR) $(CMAKE_FLAGS) -DLLMOO_BACKEND=WGPU; \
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

test-cpu: build-cpu
	ctest --test-dir $(BUILD_CPU_DIR) --output-on-failure

bench: build build-mlx
	bash scripts/bench_compare.sh

mnist: build
	./$(BUILD_DIR)/train_mnist

web:
	bash scripts/build_web.sh

test-web: web
	node scripts/test_web_studio_e2e.mjs

clean:
	rm -rf $(BUILD_DIR) $(BUILD_MLX_DIR) $(BUILD_ROCM_DIR) $(BUILD_CPU_DIR) web/.wasm_obj web/dist
