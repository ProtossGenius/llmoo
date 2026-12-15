# llmoo

`llmoo` 是一个轻量级、现代 C++20 多后端深度学习推理与训练框架，采用声明式流式图 DSL + IR 编译 Pass 架构，原生支持 **GGML (Metal/CUDA/CPU)**、**Apple Silicon MLX C++** 与 **纯 CPU** 三套后端。

## 核心特性

- **声明式 GraphBuilder DSL 与通用 `cached_var` 缓存 Pass**
  - 模型只需通过 `g.cached_var(name, max_len, dtype)` 声明持久缓存槽（`max_len = 0` 时自动绑定 `cfg.n_ctx`），并配合流式原语 `cache_append(c)` / `cache_ring(c)` / `cache_set(c)` 构建计算图。
  - `compile_ir(...)` 在编译阶段自动分析每个缓存的 `length`、`feature_dim`、`per_layer`、`n_layers`、`total_bytes`，同时执行反向活跃性（backward liveness）分析，自动对 Prefill 阶段末尾单 token 之后的算子插入切片优化。
- **高性能推理（GGML 与 MLX 原生双后端）**
  - **GGML 后端**：基于 `ggml_backend_sched` 自动触发 `ggml_backend_graph_optimize`、融合 `ggml_swiglu_split`、`ggml_flash_attn_ext` + 256 对齐动态 KV 视图、GPU `ggml_argmax`、零多余 blit 的直写统一内存输入。
  - **MLX C++ 后端**：原生 `mx::load_gguf`、加载期自动融合 QKV 与 Gate+Up `quantized_matmul`、`mx::compile` 融合 SwiGLU 与 Residual+RMSNorm、扁平整型槽位执行计划、混合静态/动态 KV 缓存、1-step `mx::async_eval` GPU 异步流水线。
- **从 0 初始化空模型与端到端训练**
  - `Model::init_empty(...)` 支持从架构定义随机初始化空模型（Kaiming/He 与 Xavier 初始化），通过 `Model::train(...)`（AdamW / SGD + Cross-Entropy）进行端到端训练，并支持 `Model::save_gguf(...)` 导出与跨后端（GGML ↔ MLX）无损加载推理。
  - 内置标准 **MNIST 手写数字识别**训练/评测程序（`train_mnist`）。

---

## 目录结构

```text
llmoo/
├── CMakeLists.txt              # C++20 现代 CMake 构建（llmoo::llmoo target + CTest）
├── CMakePresets.json           # ggml-release / mlx-release / cpu-release 预设
├── Makefile                    # 快捷构建与测试入口
├── cmake/detect_gpu_flags.py   # 自动探测 Metal / CUDA / CPU 编译参数
├── include/llmoo/
│   ├── llmoo.hpp               # 聚合头文件
│   ├── core/                   # ModelConfig / DType / String / TensorShape
│   ├── ir/                     # X-Macro OpList / GraphBuilder DSL / compile_ir Pass / ArchRegistry
│   ├── backend/                # 统一后端抽象（推理 + 训练 + GGUF 持久化）
│   ├── model/                  # Model API / 完整 GPT-2 字节级 BPE Tokenizer
│   └── data/                   # MNIST IDX 数据集加载器
├── src/
│   ├── ir/pass.cpp             # cached_var 尺寸推导 + Prefill 尾部单 token 切片 Pass
│   ├── model/                  # Model 与 Tokenizer 实现
│   ├── arch/                   # qwen2.cpp / mnist_mlp.cpp 声明式架构定义
│   ├── data/mnist_dataset.cpp  # MNIST IDX 解析器
│   └── backend/
│       ├── ggml/ggml_backend.cpp
│       ├── mlx/mlx_backend.cpp
│       └── cpu/cpu_backend.cpp
├── apps/
│   ├── verify_qwen.cpp         # Qwen2.5 数值对齐与端到端生成验证（中英文）
│   ├── bench_llmoo.cpp         # Prefill / Decode 吞吐基准工具
│   └── train_mnist.cpp         # MNIST 空模型从 0 训练 + GGUF 导出/交叉评测
├── tests/
│   ├── test_ir_pass.cpp        # KV / Ring / Set cached_var IR Pass 单测
│   └── test_training.cpp       # 空模型训练收敛 + GGUF 保存重载单测
├── scripts/
│   ├── download_model.sh       # 代理下载 Qwen2.5-0.5B-Instruct Q8_0 模型
│   ├── download_mnist.sh       # 下载/链接 MNIST 数据集
│   └── bench_compare.sh        # llmoo(GGML/MLX) vs llama.cpp 对比脚本
└── third_party/ggml/           # ggml 子模块
```

---

## 快速开始

### 1. 构建

```bash
# GGML 后端（macOS 自动开启 Metal，Linux 自动探测 CUDA）
make build

# Apple Silicon MLX C++ 后端（需先 brew install mlx）
make build-mlx

# 零外部依赖纯 CPU 后端（适用于轻量级训练与调试）
make build-cpu
```

或者使用 CMake Presets：

```bash
cmake --preset ggml-release && cmake --build --preset ggml-release
cmake --preset mlx-release  && cmake --build --preset mlx-release
cmake --preset cpu-release  && cmake --build --preset cpu-release
```

### 2. 运行单元测试

```bash
make test
make test-mlx
ctest --test-dir build_cpu --output-on-failure
```

### 3. Qwen2.5 推理验证与性能对比

```bash
# 下载验证模型（自动使用代理 http://localhost:8118）
./scripts/download_model.sh

# 数值一致性与中英文生成验证
./build/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf
./build_mlx/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf

# 对比 llmoo(GGML / MLX) 与 llama.cpp (llama-bench)
./scripts/bench_compare.sh
```

### 4. MNIST 手写数字从 0 训练与跨后端评测

```bash
./scripts/download_mnist.sh

# GGML Metal 后端训练 5 epoch 并导出 GGUF
./build/train_mnist data/mnist 5 128 0.001 mnist_ggml.gguf

# MLX 后端训练 5 epoch 并导出 GGUF
./build_mlx/train_mnist data/mnist 5 128 0.001 mnist_mlx.gguf

# 跨后端交叉评测（验证 GGUF 权重完全兼容）
./build_mlx/train_mnist --eval mnist_ggml.gguf data/mnist
./build/train_mnist --eval mnist_mlx.gguf data/mnist
```

---

## `cached_var` 声明式缓存设计

架构定义中不再显式绑定 KV Cache 长度或底层张量句柄，而是通过 `GraphBuilder::cached_var` 声明缓存语义，由 `compile_ir` Pass 在编译阶段自动推导维度、层数、长度与内存占用：

```cpp
// Qwen2：max_len 默认为 0，compile_ir 自动解析为 cfg.n_ctx
auto k_cache = g.cached_var("k_cache");
auto v_cache = g.cached_var("v_cache");

g.for_each_layer(cfg.n_layer, [&](int l) {
    ...
    k >> rope_neox() >> cache_append(k_cache) >> k_all;
    v                >> cache_append(v_cache) >> v_all;
    gqa_attention(q, k_all, v_all) >> attn_out;
});

// 非 KV 通用缓存：如卷积滑窗（固定长度 4）与全局递推状态（长度 1，F32）
auto conv_ring = g.cached_var("conv_ring", 4, DType::F16);
auto ssm_state = g.cached_var("ssm_state", 1, DType::F32);
x >> linear("proj.weight") >> cache_ring(conv_ring) >> h;
x >> linear("state.weight") >> cache_set(ssm_state) >> s;
```

---

## Apple M5 Max 实测基准（Qwen2.5-0.5B-Instruct Q8_0）

测试环境：Apple M5 Max（`MTLGPUFamilyApple10` / `Metal4`，128 GB 统一内存），5 次平均，均开启 Flash Attention。

| 引擎 / 后端 | Prefill `p=128` | Prefill `p=512` | Decode `n=64` | Decode `n=128` | 相对 `llama.cpp` 数值误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp`** (`llama-bench`, Metal FA=1) | 13,352 tok/s (9.59 ms) | 32,061 tok/s (15.97 ms) | 486.1 tok/s (2.06 ms/tok) | 486.9 tok/s (2.05 ms/tok) | 基准 |
| **`llmoo` (GGML, MTL0)** | 12,443 tok/s (10.29 ms, 93.2%) | **31,778 tok/s (16.11 ms, 99.1%)** | 477.0 tok/s (2.10 ms/tok, 98.1%) | 475.2 tok/s (2.10 ms/tok, 97.6%) | **`0.000000e+00`**（逐 token 完全一致） |
| **`llmoo` (MLX C++ 0.32.5)** | **14,193 tok/s (9.02 ms, +6.3%)** | 17,100 tok/s (29.94 ms) | **523.3 tok/s (1.91 ms/tok, +7.7%)** | **522.8 tok/s (1.91 ms/tok, +7.4%)** | 100% 逐字符一致（中英文） |

> **关于 MLX 在 `p=512` 低于 `llama.cpp` 的原因**：在 Apple M5 Max（`applegpu_g17s` / `Metal4`）上，`ggml-metal` v1.2.0 已为大 batch 矩阵乘分发 Metal 4 原生 Tensor API（`kernel_mul_mm_tensor_q8_0_f32`，~30+ TFLOP/s），而 Homebrew MLX C++ 0.32.5 在 `M=512, K=896, N=9728` 下的底层 `mx::quantized_matmul` 与 `mx::matmul` F16 算子微基准均受限于 ~17–19 TFLOP/s（仅 24 层裸 matmul 即耗 26.7 ms）。而在访存带宽受限的 Decode 阶段（`n=64/128`）与中小批量 Prefill（`p=128`），`llmoo` MLX 后端凭借自动 QKV / Gate+Up 融合、`mx::compile` 与 `mx::async_eval` 流水线全面超越 `llama.cpp` **+6% ~ +8%**。
