# llmoo

`llmoo` 是一个轻量级、现代 C++20 多后端深度学习推理与训练框架，采用声明式流式图 DSL + IR 编译 Pass 架构，原生支持 **GGML (Metal/CUDA/CPU)**、**Apple Silicon MLX C++** 与 **纯 CPU** 三套后端。

## 核心特性

- **声明式 GraphBuilder DSL 与通用 `cached_var` 缓存 Pass**
  - 模型只需通过 `g.cached_var(name, max_len, dtype)` 声明持久缓存槽（`max_len = 0` 时自动绑定 `cfg.n_ctx`），并配合流式原语 `cache_append(c)` / `cache_ring(c)` / `cache_set(c)` 构建计算图。
  - `compile_ir(...)` 在编译阶段自动分析每个缓存的 `length`、`feature_dim`、`per_layer`、`n_layers`、`total_bytes`，同时执行反向活跃性（backward liveness）分析，自动对 Prefill 阶段末尾单 token 之后的算子插入切片优化。
- **高性能推理（GGML 与最新 MLX Metal 4 NAX 双后端）**
  - **GGML 后端**：基于 `ggml_backend_sched` 自动触发 `ggml_backend_graph_optimize`、融合 `ggml_swiglu_split`、`ggml_flash_attn_ext` + 256 对齐动态 KV 视图、GPU `ggml_argmax`、零多余 blit 的直写统一内存输入。
  - **MLX C++ 后端**：默认通过 git submodule 引入最新开源 `third_party/mlx`（Apple M5 Max 编译开启 **Metal 4 NAX** 矩阵加速核 `qmm_int_nax` / `steel_attention_nax` / `gated_delta_update_nax`），支持 GGUF 与混合精度 Safetensors 目录直读（兼容 oMLX / MLX-VLM 权重）、自动融合 QKV/Gate+Up/GDN/MoE 投影、自定义 Metal 融合微内核与 `mx::async_eval` GPU 异步流水线。
- **支持 Qwen4 (`qwen4_moe`) 与 oMLX 模型直读**
  - 原生实现 Qwen4 架构全部组件：4 路超连接（Hyper-Connection）、128 分片 N-gram PLE 查表（支持 SSD/PageCache 按需 `pread` 省 ~22 GiB 内存或全内存模式）、Gated DeltaNet 线性注意力（原生 Metal 4 NAX `mx::fast::gated_delta_update`）、QSA 稀疏块索引注意力、256 专家 Top-8 稀疏 MoE + 门控共享专家，以及完整 Tiktoken BPE 分词器。
  - 针对 Apple M5 Max 实现 14 个融合 Metal 微内核（`FusedHcInjectPreMix`、3-Stage 融合 MoE Decode、6 合 1 GDN Decode Prework 等），单步无 MTP 吞吐全面超越全补丁 `oMLX`。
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
│   ├── core/                   # ModelConfig / DType / JSON 解析器 / String / TensorShape
│   ├── ir/                     # X-Macro OpList / GraphBuilder DSL / compile_ir Pass / ArchRegistry
│   ├── backend/                # 统一后端抽象（推理 + 训练 + GGUF/Safetensors 持久化）
│   ├── model/                  # Model API / GPT-2 BPE 与 Tiktoken BPE Tokenizer
│   └── data/                   # MNIST IDX 数据集加载器
├── src/
│   ├── ir/pass.cpp             # cached_var 尺寸推导 + Prefill 尾部单 token 切片 Pass
│   ├── model/                  # Model 与 Tokenizer 实现
│   ├── arch/                   # qwen2.cpp / qwen4.cpp / mnist_mlp.cpp 声明式架构定义
│   ├── data/mnist_dataset.cpp  # MNIST IDX 解析器
│   └── backend/
│       ├── ggml/ggml_backend.cpp
│       ├── mlx/                # mlx_backend.cpp + qwen4_ple.hpp (128-shard N-gram PLE)
│       └── cpu/cpu_backend.cpp
├── apps/
│   ├── verify_qwen.cpp         # Qwen2.5 / Qwen4 数值对齐与端到端生成验证（中英文）
│   ├── bench_llmoo.cpp         # Prefill / Decode 吞吐基准工具（支持 GGUF 与 Safetensors 目录）
│   └── train_mnist.cpp         # MNIST 空模型从 0 训练 + GGUF 导出/交叉评测
├── tests/
│   ├── test_ir_pass.cpp        # KV / Ring / Set / Qwen4 cached_var IR Pass 与 Tiktoken 单测
│   └── test_training.cpp       # 空模型训练收敛 + GGUF 保存重载单测
├── scripts/
│   ├── download_model.sh       # 代理下载 Qwen2.5-0.5B-Instruct Q8_0 模型
│   ├── download_mnist.sh       # 下载/链接 MNIST 数据集
│   └── bench_compare.sh        # llmoo(GGML/MLX) vs llama.cpp 对比脚本
└── third_party/
    ├── ggml/                   # ggml 子模块
    └── mlx/                    # 最新上游 ml-explore/mlx 子模块（支持 Metal 4 NAX）
```

---

## 快速开始

### 1. 构建

```bash
# GGML 后端（macOS 自动开启 Metal，Linux 自动探测 CUDA）
make build

# Apple Silicon MLX C++ 后端（默认源码编译 third_party/mlx 子模块并启用 Metal 4 NAX；
# 需安装 Xcode Metal Toolchain: xcodebuild -downloadComponent MetalToolchain；
# 也可加 -DLLMOO_MLX_USE_SUBMODULE=OFF 回退系统 Homebrew MLX）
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

### 4. Qwen4 (`qwen4_moe`) 推理与基准测试（直读 oMLX 模型目录）

```bash
# 数值一致性与中英文生成验证（默认 LLMOO_PLE_SSD_OFFLOAD=1 省 ~22 GiB 内存；设 0 为全内存极速模式）
./build_mlx/verify_qwen ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "The capital of France is" 32
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/verify_qwen ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "你好，请介绍一下北京" 32

# Prefill / Decode 吞吐基准（p=583, n=128, 3 runs）
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/bench_llmoo ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
LLMOO_PLE_SSD_OFFLOAD=1 ./build_mlx/bench_llmoo ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
```

### 5. MNIST 手写数字从 0 训练与跨后端评测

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

## Apple M5 Max 实测基准

测试环境：Apple M5 Max（`MTLGPUFamilyApple10` / `Metal version 400`，128 GB 统一内存），均开启 Flash Attention。

### 1. Qwen2.5-0.5B-Instruct Q8_0（`llmoo` vs `llama.cpp`，5 次平均）

| 引擎 / 后端 | Prefill `p=128` | Prefill `p=512` | Decode `n=64` | Decode `n=128` | 相对 `llama.cpp` 数值误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp`** (`llama-bench`, Metal FA=1) | 13,336 tok/s (9.60 ms) | 31,789 tok/s (16.11 ms) | 485.9 tok/s (2.06 ms/tok) | 486.4 tok/s (2.06 ms/tok) | 基准 |
| **`llmoo` (GGML, MTL0)** | 12,434 tok/s (10.29 ms, 93.2%) | **31,895 tok/s (16.05 ms, 100.3%)** | 474.4 tok/s (2.11 ms/tok, 97.6%) | 474.9 tok/s (2.11 ms/tok, 97.6%) | **`0.000000e+00`**（逐 token 完全一致） |
| **`llmoo` (旧 Homebrew MLX 0.32.5)** | 14,193 tok/s (9.02 ms) | 17,100 tok/s (29.94 ms) | 523.3 tok/s (1.91 ms/tok) | 522.8 tok/s (1.91 ms/tok) | 100% 逐字符一致 |
| **`llmoo` (最新 `third_party/mlx`, Metal 4 NAX)** | **28,083–34,117 tok/s (3.75–4.56 ms, 2.1–2.6×)** | **56,497 tok/s (9.06 ms, 1.78×)** | **552.8–573.0 tok/s (1.75–1.81 ms/tok, +14–18%)** | **555.4–570.9 tok/s (1.75–1.80 ms/tok, +14–17%)** | **100% 逐字符一致（中英文）** |

> **`pp512` 性能问题根因与彻底解决**：Homebrew MLX 0.32.5 预编译瓶在旧版 Metal SDK 下构建（`MLX_METAL_NO_NAX`），缺少 Metal 4 NAX 矩阵加速核且早于 `qmm_int_nax` 提交。通过将最新上游 `ml-explore/mlx` 作为 `third_party/mlx` 子模块引入并在 Metal Toolchain 400 下源码编译，成功激活全部 Metal 4 NAX 核，`pp512` 从 17,100 tok/s 飙升至 **56,497 tok/s（提升 3.30×，超越 `llama.cpp` 1.78×）**！

---

### 2. Qwen4-35B-A3B-oQ8e-mtp（`llmoo` vs `oMLX`，3 次平均）

模型：本地 `~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp`（57.8 GiB，混合 8-bit 量化 + 128-shard N-gram PLE + 30 层 GDN + 10 层 QSA + 40 层 256-expert MoE）。Prefill Top-3 logits 与 `oMLX` 在 BF16 1~2 ULP 内吻合（`11751: 17.125 vs 16.875`），`PLE SSD offload=ON/OFF` 输出逐 bit 完全一致。

| 引擎 / 配置 | `p=163` Prefill | `p=163 / n=64` Decode | `p=583` Prefill | `p=583 / n=128` Decode | 常驻内存 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llmoo` (MLX Metal 4 NAX, PLE 全内存)** | **2,645.0 tok/s** (61.6 ms) | **113.94 tok/s** (8.78 ms/tok) | **4,622.9 tok/s** (126.1 ms) | **113.17 tok/s** (8.84 ms/tok) | ~57 GiB |
| **`llmoo` (MLX Metal 4 NAX, PLE SSD 按需卸载)** | **2,535.4 tok/s** (64.3 ms) | **96.34 tok/s** (10.38 ms/tok) | **4,355.4 tok/s** (133.9 ms) | **96.45 tok/s** (10.37 ms/tok) | **~35 GiB** (-22 GiB) |
| **`oMLX` 底层引擎（全套定制补丁, 无 MTP, PLE 全内存）** | 2,403.6 tok/s (67.8 ms) | 110.74 tok/s (9.03 ms/tok) | 4,153.3 tok/s (140.4 ms) | 109.67 tok/s (9.12 ms/tok) | ~58 GiB |
| **`oMLX.app` HTTP 服务（`mtp_enabled=true`, PLE 全内存）** | 1,443.3 tok/s (112.9 ms) | **156.5 tok/s** (MTP 1.41×) | 3,344.6 tok/s (174.3 ms) | **169.0 tok/s** (MTP 1.54×) | ~58 GiB |

> **`llmoo` 与 `oMLX` 性能差距深度分析**：
> 1. **Prefill（`llmoo` 全面领先 +10% ~ +83%）**：`llmoo` 基于最新上游 MLX Metal 4 NAX（`qmm_int_nax` + `gated_delta_update_nax` + 严格 64 对齐投影融合），在 `p=583` 达 **4,623 tok/s**，超越独立调用的全补丁 `oMLX`（4,153 tok/s，**+11.3%**）以及带 HTTP 调度与批不变投影开销的 `oMLX.app` 服务（3,345 tok/s，**+38.2%**；短 prompt `p=163` 领先 **+83.3%**）。
> 2. **纯单步 Decode（无 MTP：`llmoo` 反超全补丁 `oMLX` +3%）**：Qwen4 每步活跃权重约 **3.21 GB/tok**（M5 Max 访存带宽物理极限 ~170 tok/s）。`llmoo` 通过 14 个定制 Metal 微内核（`FusedHcInjectPreMix` + 8-bit 融合 `HC down/up` + 6 合 1 `GDN decode prework` + 3-Stage 融合 MoE `router_gemv -> inline softmax/top-8/SwiGLU -> 9-SG parallel down_combine`）、解除 50 MB 命令缓冲强切（`MLX_MAX_MB_PER_BUFFER=4096`）及第 2 层提前 `mx::async_eval` 重叠，将单步 Decode 从初始 68.3 tok/s 提升至 **113.94 tok/s（+66.9%）**，超过全套手写补丁的 `oMLX` 单步引擎（110.74 tok/s，**+2.9%~+3.2%**）。
> 3. **与 `oMLX.app` 开启 MTP 的 Decode 差距（113.9 vs 156.5~169.0 tok/s）**：该 ~1.4–1.5× 差距**完全来自 MTP 投机解码**（`Qwen4-35B-A3B-oQ8e-mtp` 自带 1 层 0.85 GiB `mtp.layers.0` 轻量化草稿头，每步并行验证多个草稿 token 摊薄 3.21 GB 主干访存；在低接受率提示词上 `oMLX.app` 也会回落至 ~111.5 tok/s）。`llmoo` 当前已预留扩展空间，后续接入 1 层 MTP 草稿头与多 token 验证路径即可获得同等 ~1.5× 投机加速。
> 4. **PLE SSD 卸载权衡**：默认开启 `LLMOO_PLE_SSD_OFFLOAD=1` 时，`llmoo` 通过 `pread` 直接按需读取 128 分片 N-gram 表的 16 个命中行，立省 ~22 GiB 统一内存（35 GiB vs 57 GiB），Decode 保持 **96.4 tok/s**（仅降 ~15%），Prefill 保持 **4,355 tok/s**，且数值与全内存模式逐 bit 完全一致。
