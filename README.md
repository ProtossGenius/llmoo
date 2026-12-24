# llmoo

> **在线体验 WebGPU Studio（零安装、纯浏览器 WASM + WebGPU 训练/推理与 10 关零基础深度学习闯关）**：
> - **Cloudflare Pages**：[https://www.liedown.top/llmoo/](https://www.liedown.top/llmoo/)
> - **GitHub Pages**：[https://protossgenius.github.io/llmoo/](https://protossgenius.github.io/llmoo/)

`llmoo` 是一个轻量级、现代 C++20 多后端深度学习推理与训练框架，采用强类型 `.oom` 声明式图与训练 DSL + 策略驱动 6-Pass IR 优化器 + 零 `ggml` 依赖多格式模型 I/O 架构，原生支持 **WebGPU (`WGPU`，默认后端，Native `wgpu-native` + Browser WASM 共享 53 个 WGSL 计算着色器)**、**Apple Silicon MLX C++ (Metal 4 NAX)**、**AMD ROCm / HIP (`gfx1100`)**、**NVIDIA CUDA** 与 **纯 CPU** 五套后端。

## 核心特性

- **强类型 `.oom` 模型与训练描述 DSL（`fn arch` + `fn forward` + 可选 `fn train`）**
  - 彻底移除 C++ 硬编码模型构图（`src/arch/*.cpp`），全部 17 个顶层模型架构（`arch/*.oom`）与 8 个可复用自定义算子模块（`arch/blocks/*.oom`）均通过 `.oom` 脚本声明：每个 `.oom` 包含 `fn arch(cfg: Config) -> Arch`、`fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> dtype[dims...]`（支持中缀张量四则运算 `+`/`-`/`*`/`/`、27 个主流张量原语与自动符号形状推导），以及可选的 **`fn train(a: Arch, cfg: Config) -> TrainSpec`**。支持持久化 **`@use("path/to/model.gguf")`**（严格位于 `fn arch` 正上方，永不删除）：存在模型文件时自动校验/合成 `fn arch`（首行带 `// The following code is generated from @use; please do not modify.`），文件缺失时静默忽略并沿用现有 `fn arch`，冲突时报 `E056` 统一 diff 并可通过 CLI `--apply-use` 或编辑器一键覆盖更新。完整语言与训练规范见 [`OOM-AGENT.md`](OOM-AGENT.md)。
  - 构建期由 `cmake/embed_oom.py` 自动内嵌全部 25 个 `arch/**/*.oom` 脚本为默认注册表，同时支持 `--oom <file.oom>`、`--apply-use` 与 `<model_dir>/model.oom` 运行期热覆盖加载；提供 Rust/Clang 风格带源码上下文与拼写提示的诊断输出（`E001`–`E057` / `W001`–`W002`，全部 25 个 `arch/**/*.oom` 零报错零警告）以及可复用的内存态 **`OomLspSession`**（驱动独立 `oom-lsp`、Neovim 官方插件 [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim) 与纯前端 `web/` WebGPU Studio）。
  - `compile_ir(...)` 在编译阶段自动分析每个缓存的 `length`、`feature_dim`、`per_layer`、`n_layers`、`total_bytes`，同时执行反向活跃性（backward liveness）分析，自动对 Prefill 阶段末尾单 token 之后的算子插入切片优化。
- **跨平台默认 WebGPU 后端（`WGPU`）与 Apple Silicon MLX Metal 4 NAX 后端**
  - **WebGPU (`WGPU`) 默认后端**：彻底移除第三方 `ggml` 依赖，基于统一 `WgpuHal` 同时支持桌面原生 `wgpu-native`（Metal / Vulkan / DX12）与浏览器 `WebGPU + Emscripten WASM`，共享 **53 个纯 WGSL 1.0 计算着色器**，原生支持 `F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K` GPU 核内解量化、在线流式 Softmax GQA Attention、GPU `argmax`（仅回传 4 字节）以及**全 GPU 反向传播 + AdamW/SGD 训练**（2D 分类、Causal LM `train_step_tokens`、MSE 回归）。
  - **MLX C++ 后端**：默认通过 git submodule 引入最新开源 `third_party/mlx`（Apple M5 Max 编译开启 **Metal 4 NAX** 矩阵加速核 `qmm_int_nax` / `steel_attention_nax` / `gated_delta_update_nax`），支持 GGUF 与混合精度 Safetensors 目录直读（兼容 oMLX / MLX-VLM 权重）、自动融合 QKV/Gate+Up/GDN/MoE 投影、自定义 Metal 融合微内核与 `mx::async_eval` GPU 异步流水线。
- **零 `ggml` 统一多格式模型 I/O（`llmoo::io`）与 `llama2.c` 全栈支持**
  - 内置统一文件与纯内存零 POSIX I/O 读写引擎（`include/llmoo/io/model_io.hpp` / `src/io/model_io.cpp`，完美适配原生与浏览器 WASM）：原生支持 **GGUF v2/v3**（`F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q4_K/Q6_K/IQ4_XS`）、**Safetensors**（HF 权重名归一化、PyTorch↔llmoo 维度映射与 `__metadata__` 词表/配置内嵌）、**Karpathy `llama2.c`**（v0 legacy + `ak42` v1/v2 + `tokenizer.bin` SPM score-BPE + v0 导出），以及 64B 对齐的 **`LlmooNative` (`.llmoo`)**。
  - 内置 `arch/llama2c.oom`（含推理与可选 `fn train` Causal LM 训练规范）及内置演示资产 `web/assets/llama2c/{stories260K.bin,tokenizer.bin,tinystories_sample.txt}` 与 `web/assets/mnist_subset/`，支持跨格式无损导出与跨后端（`WGPU` / `MLX` / `CPU`）逐 token 等价重载。
- **支持 Qwen4 (`qwen4_moe`)、oMLX 模型直读与 MTP 投机解码**
  - 原生实现 Qwen4 架构全部组件：4 路超连接（Hyper-Connection）、128 分片 N-gram PLE 查表（支持 SSD/PageCache 并发 `pread` 省 ~22 GiB 内存或全内存模式）、Gated DeltaNet 线性注意力（原生 Metal 4 NAX `mx::fast::gated_delta_update`）、QSA 稀疏块索引注意力、256 专家 Top-8 稀疏 MoE + 门控共享专家，以及完整 Tiktoken BPE 分词器。
  - 针对 Apple M5 Max 实现 23 个定制 Metal 融合微内核（含 OTF-RMSNorm 跨层尾融合、Split-K 8-SG HC、向量化 `uchar4` QSA/GDN/MoE 融合核、跨步 Layer-0 与 Layer-4 `mx::async_eval` 异步流水线），单步无 MTP Decode 达 **121.6 tok/s（达到 M5 Max 8-bit `qmv_fast` 物理极限的 96.4%）**，PLE SSD 卸载模式亦达 **119.7 tok/s**（零 SSD 停顿且省 ~22 GiB 内存）。
  - 内置 **Qwen4 MTP（Multi-Token Prediction）投机解码引擎**（`--mtp` / `LLMOO_MTP=1`）：直读 `mtp.layers.0`（仅增 0.85 GiB）、支持跨 token 专家去重批量验证核（`L=2..4`）、O(1) 无损状态回滚（GDN `intermediate_states` / PLE N-gram 历史 / QSA 块缓存）与稀疏 MoE 自适应草案深度 `K_draft=auto[1..3]`，实测 Decode 达 **151.8–157.2 tok/s**。
- **OpenAI 兼容全模态 HTTP API 服务（`llmoo_server`）**
  - 复用成熟轻量的 `third_party/cpp-httplib` 子模块，原生提供 `GET /health`、`GET /v1/models`、`POST /v1/responses`（支持工具调用与 SSE）、`POST /v1/chat/completions`（支持动态多模型聊天模板、SSE 流式与多模态 `image_url`/`input_audio` 内容）、`POST /v1/completions`、`POST /v1/embeddings`、`POST /v1/audio/transcriptions`（Whisper / ASR，支持 multipart WAV 与 JSON base64）、`POST /v1/audio/speech`（TTS -> PCM16 WAV）、`POST /v1/audio/voice_conversion`（变声器音高/共振峰变换）与 `POST /v1/images/generations`（DiT 文生图 -> PNG base64）。
- **2025–2026 主流大模型与多模态 `.oom` 架构全覆盖**
  - 语言模型：`arch/qwen2.oom`、`arch/qwen3.oom`（通过 `import "blocks/swiglu_ffn.oom"` 复用公共 FFN 子图）、`arch/qwen3_5.oom`（64 层 3:1 GDN + Partial-RoPE Gated Full Attention）、`arch/qwen4.oom`、`arch/muse_glimmer.oom`（Meta `Muse-Glimmer-1.5-30B` 52 层 3:1 SWA+NoPE 混合注意力 + ATEM 工具调用）、`arch/gemma3.oom`（5:1 SWA + QK-Norm + GeGLU）、`arch/gemma4.oom`、`arch/hunyuan.oom`（`HY-MT1.5`）、`arch/llama.oom`（Llama 3/4 & Mistral，支持 `interleaved=true` 相邻对 RoPE）、`arch/llama2c.oom`（Karpathy `llama2.c` 推理与 Causal LM `fn train`）、`arch/deepseek_mla.oom`（DeepSeek-V2/V3/R1 MLA）。
  - 多模态与专用模型：`arch/qwen_vision.oom`（ViT）、`arch/whisper.oom`（2×Conv1D + 双向编码器 + Cross-Attention 解码器 ASR）、`arch/embedding.oom`（MeanPool + L2Norm 向量编码器）、`arch/codec_tts.oom`（语音合成与变声声学模型）、`arch/image_gen.oom`（DiT 文生图模型）、`arch/mnist_mlp.oom`（含 `fn train` IDX 训练规范）。
- **插件化数据集注册表（`DatasetLoaderRegistry`）与端到端训练**
  - `llmoo::data::DatasetLoaderRegistry` 统一抽象 `FileReadProvider`（原生磁盘与浏览器 WASM VFS 共用一套加载器），内置 `idx`、`token_bin`、`text_tokens`、`csv`、`jsonl` 五种格式加载器并支持用户自定义 `register_loader(...)` 插件及 `format_train_log_line(...)` 自定义日志模板。
  - `Model::init_empty(...)` 支持直接从 `.oom` `fn arch` 随机初始化空模型（Kaiming/He 与 Xavier 初始化），通过 `Model::train(...)` / `Model::train_step_tokens(...)`（AdamW / SGD + Cross-Entropy / MSE）完成端到端 GPU/CPU 训练，并支持 `Model::save(...)` / `Model::save_to_memory(...)` 多格式导出（GGUF / Safetensors / Llama2C / LlmooNative）与跨后端（`WGPU` ↔ `MLX` ↔ `CPU`）无损加载推理。
  - 内置标准 **MNIST 手写数字识别**训练/评测程序（`train_mnist`，支持 `--oom` 提取 `fn train` 规范与 `--format` 指定导出格式）。
- **纯前端 WebGPU Studio 与 10 关零基础深度学习闯关课程（`web/`）**
  - **在线访问**：[Cloudflare Pages (`https://www.liedown.top/llmoo/`)](https://www.liedown.top/llmoo/) ｜ [GitHub Pages (`https://protossgenius.github.io/llmoo/`)](https://protossgenius.github.io/llmoo/)
  - 基于 Emscripten WASM + WebGPU（`wgpu_hal_wasm.cpp`）+ 离线打包的 CodeMirror 6（`web/vendor/codemirror6.min.js`，完整 Vim 键位 `jj`/`u`/`Ctrl-r`/`gd`、跨文件 `Ctrl+]`/`Ctrl+Click` Go-to-Definition + `Ctrl-o` 返回与可热重载 `editor.json`）+ 离线 Temml MathML + JSZip（`web/vendor/jszip.min.js`）+ 实时内存态 `OomLspSession` 构建零后端、零安装的浏览器 `.oom` IDE + GPU 训练/推理工作台。
  - **GitHub Pages 自动部署**：仓库内置 [`.github/workflows/pages.yml`](.github/workflows/pages.yml)，推送至 `master` / `main` 或手动触发 `workflow_dispatch` 即可自动编译 Emscripten WASM 产物并发布 `web/dist`；首次启用请在 GitHub 仓库页面配置 **`Settings -> Pages -> Source: GitHub Actions`**。
  - 内置 **10 关循序渐进的零基础深度学习闯关游戏**（`web/levels/curriculum.min.js` + `web/assets/levels/*`，全部在真实 `WgpuBackend` 上验证通过，支持逐样例测试集评测与草稿自动保留）：
    1. **Lv 1 线性变换与单层感知机**（`linear`）
    2. **Lv 2 多层感知机与非线性激活**（`linear` + `relu` 突破线性分类上限）
    3. **Lv 3 深层归一化与真实 MNIST 手写数字**（`rmsnorm` + 真实 IDX 数据集）
    4. **Lv 4 残差连接、SwiGLU 与 `import` 子算子复用**（`import "arch/blocks/swiglu_ffn.oom" as ffn mapping {...}` + `swiglu` + `add`）
    5. **Lv 5 波形频谱识别**（`layernorm` + `gelu` + `add` 32D 时序信号分类）
    6. **Lv 6 亲手训练自回归 Transformer**（`embedding` + `rope_neox` + `gqa_attention` + 复用 `arch/blocks/swiglu_ffn.oom` 的 Causal LM）
    7. **Lv 7 Challenge：`llama2.c` 故事大模型**（`stories260K.bin` + KV-Cache 自回归文本生成）
    8. **Lv 8 Challenge：Whisper ASR 语音识别**（`conv1d` + `bidir_attention` + `cross_attention`，输入 WAV 实时转录文本）
    9. **Lv 9 Challenge：Codec-TTS 语音合成与变声**（`arch/codec_tts.oom`，输入文本或 WAV 生成可播放 PCM16 WAV）
    10. **Lv 10 Challenge：Diffusion Transformer (DiT) 文生图**（`tiny_dit_art.safetensors` + `arch/image_gen.oom` 生成 128×128 RGB PNG 艺术画）
- **开发者与 Agent 指南**
  - 完整算子清单（`LLMOO_OP_LIST`）、`cached_var` 编译 Pass、新模型接入步骤、新算子开发流程与后端优化规范详见 [`AGENT.md`](AGENT.md)；`.oom` 语法与 `fn train` 训练 DSL 完整指南详见 [`OOM-AGENT.md`](OOM-AGENT.md)。

---

## 目录结构

```text
llmoo/
├── AGENT.md                    # 开发者 / Agent 指南（算子手册、新模型/新算子接入、后端优化规范）
├── OOM-AGENT.md                # .oom 强类型图与 fn train 训练 DSL 完整指南
├── CMakeLists.txt              # C++20 现代 CMake 构建（默认 LLMOO_BACKEND=WGPU + CTest）
├── CMakePresets.json           # wgpu-release / mlx-release / cuda-release / rocm-release / cpu-release 预设
├── Makefile                    # 快捷构建与测试入口
├── arch/                       # 全部模型架构的强类型 .oom 脚本（qwen2/qwen3/qwen4/llama2c/gemma4/mnist_mlp.oom 等）
├── web/                        # 纯前端 WebGPU Studio（WASM 桥接、离线 CodeMirror6/Temml/JSZip、10 关闯关课程与内置演示资产）
├── tools/oom_lsp/              # 强类型 .oom LSP 语言服务器 stdio 包装（核心引擎在 src/oom/lsp_session.cpp）
├── cmake/                      # embed_oom.py（自动嵌入 .oom）
├── include/llmoo/
│   ├── llmoo.hpp               # 聚合头文件
│   ├── core/                   # ModelConfig / DType(精确量化字节) / Roofline 物理墙 / JSON / String / TensorShape
│   ├── io/                     # model_io.hpp（零 ggml GGUF / Safetensors / Llama2C / LlmooNative 文件+内存读写）
│   ├── oom/                    # 强类型 .oom DSL 词法、语法、符号形状类型推导、fn train 编译器与 OomLspSession
│   ├── ir/                     # X-Macro OpList / GraphBuilder / compile_ir / shared_prefix Pass / ArchRegistry
│   ├── backend/                # 统一后端抽象（推理 + GPU/CPU 训练 + 多格式导入导出 + MTP + 同头多请求）
│   ├── model/                  # Model API（含 init_from_oom / init_from_memory / save / save_to_memory）与 Tokenizer
│   ├── server/                 # OpenAI 兼容与同头多请求 HTTP API 路由（基于 third_party/cpp-httplib）
│   └── data/                   # DatasetLoaderRegistry（idx/token_bin/text_tokens/csv/jsonl + VFS）与 MNIST 加载器
├── src/
│   ├── io/model_io.cpp         # 零 ggml 多格式模型解析/导出实现
│   ├── oom/                    # .oom 前端、编译器与 OomLspSession（独立 llmoo_oom 静态库）
│   ├── core/roofline.cpp       # Roofline 物理墙理论性能建模
│   ├── ir/                     # pass.cpp + shared_prefix.cpp
│   ├── model/                  # Model 与 Tokenizer（含 Llama2C tokenizer.bin SPM score-BPE）
│   ├── server/openai_api.cpp   # HTTP API 路由
│   ├── data/                   # dataset_registry.cpp + mnist_dataset.cpp
│   └── backend/
│       ├── wgpu/               # 默认 WebGPU 后端（wgpu_hal_{native,wasm}.cpp + 53 WGSL 着色器 + wgpu_backend.cpp）
│       ├── cuda/               # cuda_backend.cu + cuda_kernels.cuh（原生 CUDA 8-lane/SB Q4_K/Q6_K/Q4_0/Q8_0 + CUDA Graph）
│       ├── rocm/               # rocm_backend.hip + rocm_kernels.cuh（原生 ROCm 7.1 RDNA3 Wave32 dp4a + WMMA + HIP Graph）
│       ├── mlx/                # mlx_backend.cpp + qwen4_ple.hpp (128-shard N-gram PLE)
│       └── cpu/cpu_backend.cpp
├── apps/
│   ├── llmoo_server.cpp               # OpenAI 兼容 HTTP API 服务（同时挂载 /v1/shared_prefix/*）
│   ├── llmoo_shared_prefix.cpp        # 同头多请求独立可执行文件（一致性校验 + KV 内存与吞吐基准）
│   ├── llmoo_shared_prefix_server.cpp # 同头多请求独立专用 HTTP 服务
│   ├── verify_qwen.cpp                # 多格式模型（GGUF/Safetensors/Llama2C/LlmooNative）端到端推理验证
│   ├── bench_llmoo.cpp                # Prefill / Decode 吞吐基准工具
│   └── train_mnist.cpp                # MNIST .oom fn train + DatasetLoaderRegistry 训练 + 多格式导出/交叉评测
├── tests/
│   ├── test_ir_pass.cpp               # KV / Ring / Set / Qwen4 cached_var IR Pass 与 Tiktoken 单测
│   ├── test_oom_dsl.cpp               # .oom DSL 语法、形状推导与 import 子图单测
│   ├── test_oom_train_and_diags.cpp   # .oom fn train、人性化诊断、OomLspSession 与 5 种内置数据集加载器单测
│   ├── test_model_io_formats.cpp      # GGUF/Safetensors/Llama2C/LlmooNative 文件+内存多格式单测
│   ├── test_wgpu_backend.cpp          # WebGPU 53 着色器校验、7 量化格式与 GPU 反向传播单测
│   ├── test_wgpu_mnist_and_formats.cpp# 端到端 MNIST (>90%) + llama2.c 推理/Causal LM GPU 训练 + 多格式一致单测
│   └── test_training.cpp              # 空模型训练收敛 + 保存重载单测
└── third_party/
    ├── mlx/                    # 最新上游 ml-explore/mlx 子模块（支持 Metal 4 NAX）
    └── cpp-httplib/            # 成熟单头 C++ HTTP/1.1 & SSE 服务库子模块
```

---

## 快速开始

### 1. 构建

```bash
# 默认 WebGPU 后端（macOS 依赖 brew install wgpu-native，自动使用 Metal；Linux 使用 Vulkan）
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
cmake --preset wgpu-release && cmake --build --preset wgpu-release
cmake --preset mlx-release  && cmake --build --preset mlx-release
cmake --preset cpu-release  && cmake --build --preset cpu-release
```

### 2. 运行单元测试

```bash
make test
make test-mlx
make test-cpu
```

### 3. `llama2.c` 与 Qwen2.5 推理验证

```bash
# 直接在内置 assets 上运行 Karpathy llama2.c stories260K 推理验证（WGPU 默认后端）
./build/verify_qwen web/assets/llama2c/stories260K.bin "Once upon a time" 48

# 下载 Qwen2.5-0.5B 模型并验证
./scripts/download_model.sh
./build/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf
./build_mlx/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf
```

### 4. Qwen4 (`qwen4_moe`) 推理、MTP 投机解码与基准测试（直读 oMLX 模型目录）

```bash
# 数值一致性与中英文生成验证（默认 LLMOO_PLE_SSD_OFFLOAD=1 省 ~22 GiB 内存；设 0 为全内存模式）
./build_mlx/verify_qwen ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "The capital of France is" 64
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/verify_qwen ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "你好，请介绍一下北京" 48

# 开启 MTP 投机解码（默认 K_draft=auto[1..3]，也可用 --drafts K 指定固定草案步数或设 LLMOO_MTP=1）
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/verify_qwen --mtp ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "Write a C++ function to compute factorial recursively: int factorial(int n) {" 48

# 无 MTP Prefill / Decode 吞吐基准（PLE 全内存 vs PLE SSD 按需卸载）
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/bench_llmoo ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
LLMOO_PLE_SSD_OFFLOAD=1 ./build_mlx/bench_llmoo ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3

# MTP 投机解码真实自然语言续写基准（--continue）
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/bench_llmoo --mtp --continue ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/bench_llmoo --mtp --drafts 2 --continue ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
LLMOO_PLE_SSD_OFFLOAD=1 ./build_mlx/bench_llmoo --mtp --continue ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
```

### 5. OpenAI 兼容 HTTP API 服务（`llmoo_server`）

`llmoo_server` 复用成熟稳定的 `cpp-httplib`（`third_party/cpp-httplib`），在 WGPU / MLX / CUDA / ROCm / CPU 全后端均提供标准 OpenAI 接口（支持任何 OpenAI SDK 客户端直接接入）：

```bash
# 启动 Qwen2.5-0.5B 服务（WGPU 或 MLX 后端均可）
./build_mlx/llmoo_server --model models/qwen2.5-0.5b-instruct-q8_0.gguf --host 127.0.0.1 --port 8080 --ctx 4096

# 启动 Qwen4 + MTP 投机解码服务（默认 PLE SSD 卸载省 ~22 GiB 内存；设 LLMOO_PLE_SSD_OFFLOAD=0 全内存模式）
./build_mlx/llmoo_server --model ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp --port 8080 --ctx 4096 --mtp
```

调用示例：

```bash
# 健康检查与模型列表
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models

# Chat Completions（非流式）
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"用一句话介绍北京。"}],"max_tokens":64,"temperature":0}'

# Chat Completions（SSE 实时流式输出）
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Count from 1 to 5."}],"max_tokens":32,"stream":true}'

# Text Completions
curl http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"The capital of France is","max_tokens":32,"temperature":0}'
```

### 6. 同头多请求（Shared-Prefix Multi-Request）独立工具与专用服务

```bash
# 1) 独立 CLI 验证模式（同时传入 1 个共同前缀 + B 个不同后缀，自动与 B 次独立请求逐字比对并输出 KV 节省量）
./build_mlx/llmoo_shared_prefix models/qwen2.5-0.5b-instruct-q8_0.gguf --max-tokens 32

# 2) 独立 CLI 吞吐与内存基准模式（B=1,2,4,8,16 对比传统独立逐条执行）
./build_mlx/llmoo_shared_prefix --bench models/qwen2.5-0.5b-instruct-q8_0.gguf 512 64 3
./build_mlx/llmoo_shared_prefix --bench models/qwen2.5-0.5b-instruct-q8_0.gguf 2048 64 2

# 3) 独立专用 HTTP 服务（基于 third_party/cpp-httplib；主服务 llmoo_server 也已同步挂载相同路由）
./build_mlx/llmoo_shared_prefix_server --model models/qwen2.5-0.5b-instruct-q8_0.gguf --port 8081 --ctx 4096

# 4) 调用同头多请求 Completions 路由
curl http://127.0.0.1:8081/v1/shared_prefix/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prefix": "Background: France->Paris, Japan->Tokyo, Germany->Berlin.\n",
    "suffixes": [
      "Question: Capital of France?\nAnswer:",
      "Question: Capital of Japan?\nAnswer:",
      "Question: Capital of Germany?\nAnswer:"
    ],
    "max_tokens": 24
  }'

# 5) 调用同头多请求 Chat 路由
curl http://127.0.0.1:8081/v1/shared_prefix/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "shared_messages": [{"role":"system","content":"You are a concise geography assistant."}],
    "requests": [
      {"messages": [{"role":"user","content":"What is the capital of France?"}]},
      {"messages": [{"role":"user","content":"What is the capital of Japan?"}]}
    ],
    "max_tokens": 32
  }'
```

### 7. MNIST 手写数字 `.oom` 驱动训练与多格式跨后端评测

```bash
# 直接使用内置演示数据集 + arch/mnist_mlp.oom fn train 在默认 WebGPU 后端训练并导出 Safetensors / GGUF / LlmooNative
./build/train_mnist --oom arch/mnist_mlp.oom --format safetensors web/assets/mnist_subset 12 64 0.002 mnist_wgpu.safetensors

# 或下载完整 60,000 张 MNIST 数据集训练
./scripts/download_mnist.sh
./build/train_mnist data/mnist 5 128 0.001 mnist_wgpu.gguf
./build_mlx/train_mnist data/mnist 5 128 0.001 mnist_mlx.gguf

# 跨后端交叉评测（验证 GGUF / Safetensors / LlmooNative 权重完全兼容）
./build_mlx/train_mnist --eval mnist_wgpu.safetensors web/assets/mnist_subset
./build/train_mnist --eval mnist_mlx.gguf data/mnist
```

---

## `.oom` 模型描述语言语法与使用指南

`llmoo` 使用自研的强类型声明式脚本语言 **`.oom`** 描述全部模型架构与计算图（`arch/*.oom`），不再在 C++ 中硬编码模型前向逻辑。后端 6-Pass IR 优化器（算子提升、跨边界融合、动态缓存推导、Liveness 显存复用）会自动对 `.oom` 编译出的统一 IR 进行全局优化。

### 1. 两段式文件结构

每个顶层模型 `.oom` 脚本由架构声明属性 `@arch(...)`、可选的 `import` 子图导入语句，以及两个固定顶层函数构成：

1. **`fn arch(cfg: Config) -> Arch`**：声明模型超参数、权重张量（含数据类型、符号维度、`optional` / `fallback` / `init` / `frozen` 修饰符）、层组 `layer`、复合算子前缀 `prefix` 与持久化状态缓存 `cache`。
2. **`fn forward(a: Arch, input: dtype[dims...]) -> dtype[dims...]`**：以管道算子 `>>` 描述前向计算流程。**输入与输出必须显式标注多维张量类型（数据类型 + 符号维度）**，函数体内所有中间 `let` 变量均由编译器和 `oom-lsp` **全自动推导类型与符号形状**。

```oom
@arch("qwen3")

import "blocks/swiglu_ffn.oom"

fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 2560);
    let n_ff      = cfg.int("n_ff", 9728);
    let n_layer   = cfg.int("n_layer", 36);
    let n_head    = cfg.int("n_head", 32);
    let n_head_kv = cfg.int("n_head_kv", 8);
    let head_dim  = cfg.int("head_dim", 128);
    let q_dim     = n_head * head_dim;
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 151936);

    // 顶层权重：fallback(token_embd) 支持权重绑定（tied embeddings）
    weight token_embd("token_embd.weight"):   f32[n_embd, n_vocab];
    weight output_norm("output_norm.weight"): f32[n_embd];
    weight output("output.weight"):           f32[n_embd, n_vocab] fallback(token_embd);

    // 声明式持久化缓存：length = 0 时由 compile_ir 自动绑定为 cfg.n_ctx
    cache k_cache: Append<f16>[0, kv_dim];
    cache v_cache: Append<f16>[0, kv_dim];

    // 重复层组声明（{l} 自动展开为 0..n_layer-1）
    layer blk[n_layer]("blk.{l}.") {
        weight attn_norm("attn_norm.weight"):     f32[n_embd];
        weight attn_q("attn_q.weight"):           f32[n_embd, q_dim];
        weight attn_k("attn_k.weight"):           f32[n_embd, kv_dim];
        weight attn_v("attn_v.weight"):           f32[n_embd, kv_dim];
        weight attn_q_norm("attn_q_norm.weight"): f32[head_dim] optional;
        weight attn_k_norm("attn_k_norm.weight"): f32[head_dim] optional;
        weight attn_out("attn_output.weight"):    f32[q_dim, n_embd];
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd); // 自动推导为 f32[B, L, n_embd]

    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm);

        let q_proj = h >> linear(b.attn_q);
        let k_proj = h >> linear(b.attn_k);
        let v_proj = h >> linear(b.attn_v);

        // 根据实际权重文件是否包含 QK-Norm 动态裁剪图
        let q_normed = exists(b.attn_q_norm) ? (q_proj >> rmsnorm(b.attn_q_norm, head_dim=a.head_dim)) : q_proj;
        let k_normed = exists(b.attn_k_norm) ? (k_proj >> rmsnorm(b.attn_k_norm, head_dim=a.head_dim)) : k_proj;

        let q = q_normed >> rope_neox(n_head=a.n_head, head_dim=a.head_dim);
        let k = k_normed >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim) >> cache_append(a.k_cache);
        let v = v_proj >> cache_append(a.v_cache);

        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_out)
              >> add(x);

        // 调用通过 import 导入的公共 SwiGLU FFN 子图算子（零抽象损耗，自动跨边界融合）
        x = x >> swiglu_ffn(b);
    }

    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}
```

### 2. 强类型符号张量、`@use("...")` 自动合成、8 种权重初始化与缓存模式

- **多维符号张量类型与前置任意秩通配符（`f32[.., a.n_embd]`）**：`dtype[dim0, dim1, ...]` 支持 `f32`、`f16`、`bf16`、`i32`、`i64`、`q8_0`、`q4_0`、`q4_1`、`q5_0`、`q4_k`、`q6_k`、`iq4_xs`。维度可为常量、`a.n_embd` / `n_head * head_dim` 符号表达式、自由批/序列维度（`B`, `L`）、单轴通配符 `_`，以及**首位前置任意秩通配符 `..`**（例如 `fn forward(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd]`，可同时匹配 1D `[D]`、2D `[B, D]`、3D `[B, L, D]`、4D `[B, H, L, D]` 并自动将调用方捕获的前导维度绑定至输出张量类型，同时严格校验尾部固定维度）。若 `linear` / `add` / `cache_append` / `return` 的维度、秩或数据类型不匹配，编译器与 `oom-lsp` 会在静态检查阶段直接报错，并在补全/悬停中展示 `[2D Tensor]`、`[3D Tensor]`、`[N-D Tensor]`、`[2D Weight]`、`[Quant 2D Weight]`、`[KV Cache]` 等具体领域类型。
- **持久化 `@use("...")` 模型头同步（永不删除 `@use`）**：
  - 严格位置约束（`E055`）：`@use("models/...")` 必须紧贴在 `fn arch(cfg: Config) -> Arch {` 正上方（或在尚未编写 `fn arch` 时置于 `fn forward` 之前；中间不得插入 `import` 或 `@arch`，亦禁止写入 `fn arch` 内部）。
  - 每次编译或 LSP 分析都会拉取 `@use` 目标模型头（毫秒级零权重拷贝，支持 GGUF / Safetensors / Llama2C / LlmooNative）：
    - 目标路径不存在：静默忽略并直接使用现有 `fn arch`（仅在 `fn arch` 也缺失时报 `E057`）。
    - 目标存在且 `fn arch` 缺失/为空：自动在 `@use` 下方合成 `fn arch`（首行附英文注释 `// The following code is generated from @use; please do not modify.`）并**保留 `@use`**。
    - 目标存在且 `fn arch` 与最新模型头不一致：报 **`E056`** 冲突错误并输出 unified diff；传入 CLI **`--apply-use`**（支持 `verify_qwen`、`bench_llmoo`、`llmoo_server`、`train_mnist`、`llmoo_shared_prefix`）或在 Neovim / Web Studio 中确认应用，即可覆写 `fn arch` 并始终保留 `@use(...)`。
- **中缀张量运算、27 个主流原语与 8 个可复用自定义算子模块（`arch/blocks/*.oom`）**：
  - `fn forward` 原生支持张量中缀运算 `+`、`-`、`*`、`/` 与一元 `-`（自动支持 `[.., D]` 与 `[.., 1]`/`[D]`/`[1]` 广播、标量与 1D 权重），以及 27 个主流原语（`tanh`、`exp`、`log`、`sqrt`、`rsqrt`、`sqr`/`square`、`abs`、`neg`、`cos`、`sin`、`clamp`、`softplus`、`add_scalar`、`sub`、`div`、`maximum`、`minimum`、`reduce_mean`、`reduce_sum`、`reduce_max`、`softmax`、`matmul`、`concat`、`reshape`、`repeat`、`where_cond`、`conv2d`、`groupnorm`、`avg_pool2d`、`max_pool2d`、`upsample2d`、`rope_2d`）。
  - 内置 8 个纯 `.oom` 自定义算子模块：`arch/blocks/{swiglu_ffn,rmsnorm_block,layernorm_block,swiglu_act,dyt_norm,adaln_zero,sdpa_attention,convnext_block}.oom`。IR 编译器在 Pass 1/5 自动识别等价子图（如 `rmsnorm_block`、`layernorm_block`、`swiglu_act`、`dyt_norm`），自动折叠为原生内核或单次 `FusedElemChain` 融合核，零抽象损耗。
- **配置读取（`cfg`）**：`cfg.int("key", default)`、`cfg.float(...)`、`cfg.bool(...)`、`cfg.str(...)`、`cfg.int_list(...)`、`cfg.str_list(...)`、`cfg.has(...)`。
- **权重修饰符与 8 种 `init(...)` 初始化器**：支持 `optional`、`fallback(other_weight)`、`frozen` 与 `init(...)`（在编辑器输入 `init(` 即弹出全部 8 种初始化器及公式说明，WGPU/MLX/CPU/CUDA/ROCm 五端完全一致）：

  | 初始化器 | 公式 / 分布 | 适用场景 |
  | :--- | :--- | :--- |
  | `he_normal` | `N(0, sqrt(2 / fan_in))` | Kaiming 正态，`relu`/`silu`/`swiglu` 隐藏层 |
  | `he_uniform` | `U(-sqrt(6 / fan_in), +lim)` | Kaiming 均匀，`relu`/`silu` 隐藏层 |
  | `xavier_uniform` | `U(-sqrt(6 / (fan_in + fan_out)), +lim)` | Glorot 均匀，输出层、注意力投影与 `tanh`/`sigmoid` |
  | `xavier_normal` | `N(0, sqrt(2 / (fan_in + fan_out)))` | Glorot 正态，平衡前向激活与反向梯度方差 |
  | `zeros` | `0.0` | bias 偏置项与零起点残差门控 |
  | `ones` | `1.0` | `rmsnorm` / `layernorm` 缩放权重 |
  | `normal` | `N(0, 0.02)` | Embedding 词嵌入与 Transformer 权重 |
  | `uniform` | `U(-0.05, 0.05)` | 对称小范围均匀随机权重 |
- **三种声明式持久化缓存（`cache`）**：
  - `Append<dtype>[len, dim]`：自回归 KV Cache（`cache_append(...)`），`len=0` 时由 `compile_ir` 自动绑定 `cfg.n_ctx`。
  - `Ring<dtype>[window, dim]`：固定滑窗循环缓存（`cache_ring(...)`），用于 SWA 滑动窗口注意力与 Conv1D 卷积历史。
  - `Set<dtype>[rows, dim]`：定长覆盖式递推状态（`cache_set(...)`），用于 Gated DeltaNet / SSM 递推状态矩阵。
- **管道、元组解构与控制流**：
  - 数据流统一用 `lhs >> op(args...)` 串联；不可变绑定用 `let y = ...;`，原地更新残差流用 `let mut x = ...; x = ... >> add(x);`。
  - 多输出算子支持元组解构：`let (q, k, v) = x >> linear(b.qkv) >> slice_qkv();` 或 `>> split(3)`。
  - 支持 `for l in 0..a.n_layer { ... }`、`if / else`、三元表达式 `cond ? a : b`，以及运行期权重探测 `exists(w)`、`dim(w, axis, fallback)`（未用到的缓存和分支会在编译期自动剪枝）。

### 3. `import` 模块化子图导入与算子展开

为减少不同模型架构间的重复代码并提高可读性，`.oom` 支持在文件顶层通过路径导入其他 `.oom` 脚本，并将被导入模块直接作为一个管道算子内联展开到当前计算图中：

```oom
import "xxx.oom" as xxx mapping {"xxx.weight": "new.weight", ...}
```

- **省略规则**：
  - `mapping { ... }` **可省略**：省略时保持被导入模块内的原始权重名称（也可在调用点传入层对象 `b = a.blk[l]` 或 `prefix="blk.0."` 自动拼接层前缀）。
  - `as xxx` **可省略**：省略时默认使用被导入文件的文件名（去掉目录路径和 `.oom` 后缀，例如 `import "blocks/swiglu_ffn.oom"` 默认注册为 `swiglu_ffn`）。
  - **标识符命名规范约束**：如果省略 `as`，文件名主干必须满足 `.oom` 合法标识符规范（以 `[A-Za-z_]` 开头、仅包含 `[A-Za-z0-9_]` 且不为关键字/数据类型名）；对于 `"my-block.oom"`、`"2layer.oom"` 等不符合规范的文件名，**不能省略 `as`**，必须显式写为 `import "my-block.oom" as my_block`，否则静态检查器与 `oom-lsp` 会报错。
- **父模块 `fn arch` 标量 `let` 继承与调用点覆写**：被导入子模块（如 `arch/blocks/swiglu_ffn.oom`）在编译与静态类型检查阶段按以下优先级解析 `cfg.int(...)` / `cfg.float(...)`：
  1. **调用点具名标量覆写**：如 `>> ffn(b, n_embd=64, n_ff=128)`；
  2. **父模块 `fn arch` 中的标量 `let` 绑定**：如父 `fn arch` 声明了 `let n_embd = 64; let n_ff = 128;`，子模块的 `cfg.int("n_embd", 2560)` 自动继承 `64`，无需额外配置；
  3. **运行期模型元数据 `ModelConfig` (`cfg`)**；
  4. **子模块回退默认值**（如 `2560` / `9728`）。
- **循环内 `import ... mapping` 作用域与静态防共享告警（`W002`）**：
  - **全量外层循环变量插值**：追踪所有嵌套 `for <var> in ...` 循环变量，同时在 `mapping` 目标串与调用前缀串中展开任意 `{<var>}`（如 `{b}`、`{s}`，且 `{l}` 向后兼容最内层循环变量）。
  - **前缀与 `mapping` 正确组合 + `{prefix}` 占位符**：调用传入层/索引/前缀参数（如 `>> ffn(b)`、`>> ffn(l)` 或 `>> ffn("res.{b}.")`）时，相对 `mapping` 目标（如 `"ffn_gate.weight": "mlp.gate.weight"`）会自动拼接 `call_prefix` 生成 `blk.0.mlp.gate.weight`、`blk.1.mlp.gate.weight`（除非目标已显式使用 `{prefix}`、已展开 `{<var>}`/`{l}`、已以 `call_prefix` 开头或为绝对路径）。
  - **循环内子模块 `cache` 独立作用域**：子模块内部声明的 `cache` 同样应用 `call_prefix` / `{<var>}` 插值，避免循环多层的 KV Cache 相互覆盖。
  - **静态警告 `W002`**：若含 `weight` 或 `cache` 的导入算子在 `for <var> in ...` 循环内调用时既未传入层/前缀参数，又未在 `mapping` 中使用 `{<var>}` / `{l}`，类型检查器与 `oom-lsp` 会立即发出 `W002` 警告提示所有迭代将共享同一组权重。
- **多实例复用与权重重映射示例**：
  ```oom
  // 1) 完整写法：显式指定算子名与权重重映射（可将同一份 .oom 复用为多个不同权重的阶段）
  import "blocks/swiglu_ffn.oom" as stage1 mapping {
      "ffn_norm.weight": "enc.norm.weight",
      "ffn_gate.weight": "enc.gate.weight",
      "ffn_up.weight":   "enc.up.weight",
      "ffn_down.weight": "enc.down.weight"
  }

  // 2) 在任意 for b in 0..a.n_blocks 循环中支持 {b}/{l}/{prefix} 占位符或前缀映射（如 "blk.": "vision.blk."）
  import "blocks/swiglu_ffn.oom" as layer_ffn mapping {
      "ffn_norm.weight": "layers.{b}.norm.weight",
      "ffn_gate.weight": "layers.{b}.gate.weight",
      "ffn_up.weight":   "layers.{b}.up.weight",
      "ffn_down.weight": "layers.{b}.down.weight"
  }

  // 3) 省略 as 与 mapping：arch/blocks/swiglu_ffn.oom 使用 f32[.., a.n_embd] 通用签名并内置 init(...)，
  //    同时适配 2D [B, 64] 与 3D [B, L, D]；调用时传层实例 b = a.blk[l] 或循环索引 l 自动拼接 blk.{l}. 前缀
  import "blocks/swiglu_ffn.oom"
  ```
- **零抽象损耗融合**：`import` 子图在 IR 降低阶段直接展开为父图的扁平 SSA 算子流（且自动收集 `ParamSpec` 供 `Model::init_empty` / 训练使用），后端 6-Pass IR 优化器会无缝执行跨子图边界的 `FusedResidualNorm`、`FusedGateUpSwiGLU` 与 Liveness 显存复用，与手写内联代码性能完全等价。

### 4. 运行期 `--oom` 热加载与 `oom-lsp` 编辑器支持

- **零重编译热覆盖与 `--apply-use`**：构建期 `cmake/embed_oom.py` 会将全部 25 个 `arch/**/*.oom` 自动内嵌至二进制中（零外部路径依赖）；调试或实验新架构时，可直接传入 `--oom path/to/custom.oom`（加 `--apply-use` 可在 `@use` 冲突时自动同步最新模型头至 `fn arch`）：
  ```bash
  ./build_mlx/verify_qwen --oom arch/qwen3.oom --apply-use /path/to/qwen3.gguf "Hello" 32
  ./build_mlx/llmoo_server --model /path/to/model.gguf --oom /path/to/custom.oom --apply-use --port 8080
  ```
- **强类型语言服务器 `oom-lsp` 与 Neovim 插件 [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim)**：独立于计算后端编译（`./build/oom-lsp`），配合官方 Neovim 插件 `ProtossGenius/llmoo-nvim`（`lazy.nvim` 一键安装）提供实时类型/形状错误诊断、Inlay Hints、Hover、`a.`/`b.`/`init(`/`@use("...")`/`import "..."` 七触发符补全、**持久化 `@use` 自动同步与 `E056` 浮动 Diff 预览确认窗（`a` 应用 / `k` 保留 / `q` 关闭，`:OomSyncUse`）**、新建 `.oom` 三函数骨架模板、跨文件 `import` 跳转定义（`gd`）与保存自动格式化。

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

### 2. Qwen4-35B-A3B-oQ8e-mtp（`llmoo` No-MTP & MTP vs `oMLX`，3 次平均）

模型：本地 `~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp`（57.8 GiB，混合 8-bit 量化 + 128-shard N-gram PLE + 30 层 GDN + 10 层 QSA + 40 层 256-expert MoE + 0.85 GiB MTP 草案头）。Prefill Top-3 logits 与 `oMLX` 在 BF16 1~2 ULP 内吻合（`11751: 17.125 vs 16.875`），`PLE SSD offload=ON/OFF` 与固定确定性提示词下 No-MTP/MTP 输出逐 token 完全一致。

| 引擎 / 配置 | `p=163` Prefill | `p=163` Decode | `p=583` Prefill | `p=583 / n=128` Decode | MTP 统计 (`accept` / `tok/round`) | 常驻内存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llmoo` (No-MTP, PLE 全内存)** | **2,623.4 tok/s** (62.1 ms) | **121.60 tok/s** (8.22 ms/tok) | **4,596.2 tok/s** (126.9 ms) | **120.17 tok/s** (8.32 ms/tok) | — | ~57 GiB |
| **`llmoo` (No-MTP, PLE SSD 卸载)** | 2,330.4 tok/s (70.0 ms) | **118.68 tok/s** (8.43 ms/tok) | 3,760.9 tok/s (155.0 ms) | **119.67 tok/s** (8.36 ms/tok) | — | **~35 GiB** (-22 GiB) |
| **`llmoo` (`--mtp` Auto, PLE 全内存, `--continue`)** | 2,073.8 tok/s (78.6 ms) | **134.04 tok/s** (n=128) | **3,799.1 tok/s** (153.5 ms) | **151.83 tok/s** (+26.3%) | `p=163: 64.1%/1.87` · `p=583: 75.8%/2.44` | ~58 GiB |
| **`llmoo` (`--mtp --drafts 2`, PLE 全内存, `--continue`)** | 2,073.8 tok/s (78.6 ms) | — | **3,797.0 tok/s** (153.5 ms) | **157.16 tok/s** (+30.8%) | `p=583: 78.0% / 2.56` | ~58 GiB |
| **`llmoo` (`--mtp` Auto, PLE SSD 卸载, `--continue`)** | — | — | 3,221.6 tok/s (181.0 ms) | **147.38 tok/s** (+23.2%) | `p=583: 75.8% / 2.44` | **~36 GiB** (-22 GiB) |
| **`oMLX` 底层引擎（全套定制补丁, 无 MTP, PLE 全内存）** | 2,403.6 tok/s (67.8 ms) | 110.74 tok/s (9.03 ms/tok) | 4,153.3 tok/s (140.4 ms) | 109.67 tok/s (9.12 ms/tok) | — | ~58 GiB |
| **`oMLX.app` HTTP 服务（`mtp_enabled=true`, PLE 全内存）** | 1,443.3 tok/s (112.9 ms) | 156.5 tok/s | 3,344.6 tok/s (174.3 ms) | 169.0 tok/s | 自适应 MTP | ~58 GiB |

> **为什么 Apple M5 Max 无 MTP 带宽极限并非 170 tok/s，以及 `llmoo` 如何逼近硬件物理上限**：
> 1. **真实硬件带宽与活跃流量拆解**：
>    - 实测 M5 Max（`applegpu_g17s`）Metal 连续只读 DRAM 带宽为 **`553.6 GB/s`**（3.20 GB 连续 float32 归约实测，并非标称峰值 614 GB/s）。
>    - Qwen4 每生成一个 token 的真实 DRAM 流量为 **`3.65 GB/tok`**（3.21 GB 8-bit 活跃权重 + ~200 MB affine scales/biases + 126 MB F32 GDN SSM 状态读写 + 42 MB BF16 MoE Router + ~12 MB QSA KV），而非仅算权重 3.21 GB。
>    - 纯内存拷贝上限 = `3.65 GB / 553.6 GB/s = 6.59 ms/tok`（**151.7 tok/s**）；8-bit `qmv_fast` 解包计算上限（实测 524 MB `lm_head` 单核 `454–460 GB/s`）= `3.65 GB / 460 GB/s = 7.93 ms/tok`（**126.1 tok/s**）。
> 2. **无 MTP Decode 突破 121.6 tok/s（96.4% 硬件 8-bit 上限，领先全补丁 `oMLX` +9.8%）**：
>    - 相比此前 113.94 tok/s，本轮新增 6 个深度尾融合微内核（`kernel_hc_down_act_inj_otf_` / `kernel_hc_up_mix_otf_` 彻底消除 80 次 `HC_INJECT_RMSNORM` 读写、向量化 `uchar4` `kernel_outproj_hc_inject_` / `kernel_qsa_oproj_hc_inject_`、4 合 1 `kernel_qsa_qk_norm_rope_`、`kernel_moe_qmv_down_combine_hc_`），并引入**跨步 Layer-0 `mx::async_eval` 流水线**与 Layer-4 中途提交，将延迟从 `8.78 ms/tok` 压低至 **`8.22 ms/tok`（121.60 tok/s，有效端到端带宽 ~444 GB/s）**。
>    - 通过修复 MoE Router 与 Stage-1 的 `threadgroup` WAR 写后读竞争，达成逐 bit 确定性（连续多步 `max_abs_diff = 0.000000`）。
> 3. **PLE SSD 卸载零停顿（96.4 -> 119.7 tok/s，+24.1%，立省 ~22 GiB 内存）**：
>    - 采用栈缓冲 + macOS GCD `dispatch_apply_f`（并发上限 16 路并发 `pread`）替代串行读盘，在省去 ~22 GiB 统一内存的同时，Decode 吞吐从 96.45 tok/s 飙升至 **119.67 tok/s**（仅比全内存慢 0.4%！）。
> 4. **MTP 投机解码与稀疏 MoE 自适应草案深度**：
>    - 与稠密模型不同，Qwen4 拥有 256 选 8 稀疏 MoE：验证块大小从 `L=1`（8 专家）增至 `L=2`（~13 唯一专家）再至 `L=4`（~19–22 唯一专家）时，MoE 权重访存同步扩张。`llmoo` 为此实现了 **6 个 `L=2..4` 专家去重批量验证核**（单次读权重跨 token 复用）与**基于边际命中率的自适应 `K_draft=auto[1..3]` 策略**，在 `p=163` 高熵文本下自动锁定低开销模式达 **134.0 tok/s**，在 `p=583` 真实技术文档续写下达 **151.8 tok/s**（固定 `K=2` 达 **157.2 tok/s**），且带 MTP Prefill 速度（`3,799 tok/s`）领先 `oMLX.app`（`3,345 tok/s`）**+13.6%**。

---

### 4. Apple M5 Max 2025–2026 全架构 `.oom` 物理墙实测（`p=512, n=128`, 持续带宽物理墙 `553.6 GB/s`）

| 模型（`.oom` 架构脚本） | 后端 | 每 Token 活跃访存 | 带宽物理墙上限 | 实测 Prefill | 实测 Decode | **Decode 物理墙达成率** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | GGML Metal | `500.8 MB` | `1,052.6 tok/s` | `32,065 tok/s` | `472.6 tok/s` | `44.9%`（0.5B 核启动延迟受限） |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | MLX NAX | `530.2 MB` | `994.3 tok/s` | `42,226 tok/s` | `556.6 tok/s` | `56.0%` |
| **`HY-MT1.5-7B-8bit`** (`hunyuan.oom`) | MLX NAX | `7.60 GB` | `69.35 tok/s` | `5,030 tok/s` | **`63.95 tok/s`** | **`92.2%`** |
| **`Qwen3.5-27B-6bit`** (`qwen3_5.oom`, 64L GDN+Attn) | MLX NAX | `19.86 GB` | `26.06 tok/s` | `1,184 tok/s` | **`25.21 tok/s`** | **`96.7%`**（与 `mlx_lm` Top-3 1 ULP 对齐） |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`qwen4.oom`, No-MTP, PLE SSD) | MLX NAX | `3.35 GB` | `150.28 tok/s` | `3,559 tok/s` | **`118.88 tok/s`** | **`79.1%`**（~95% 8-bit `qmv` 极限） |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`qwen4.oom`, `--mtp --continue`) | MLX NAX | `3.35 GB` | `148.38 tok/s` | `2,998 tok/s` | **`164.80 tok/s`** | **`111.1%`**（`86.6%` 接收率, `2.91 tok/轮`） |

---

### 5. AMD Radeon RX 7900 XTX（24GB `gfx1100`, ROCm 7.1）6 模型物理墙与 `llama.cpp` 对比实测

全部模型均完全装入 24 GB 显存并通过声明式 `.oom` 脚本与 ROCm 7.1 原生后端运行（39/39 CTest 全通过；持续显存带宽物理墙 `816.0 GB/s`，`r=3` 次平均；详细分析与迭代记录见 [`reports/amd_7900xtx_24gb_rocm_phys_wall.md`](reports/amd_7900xtx_24gb_rocm_phys_wall.md)）：

| 模型（`.oom` 脚本） | 显存 / 活跃访存 | 理论 Decode 物理墙 | `llmoo` Prefill | `llama.cpp` Prefill | `llmoo` Decode | **物理墙达成率** | `llama.cpp` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Q8_0`** (`qwen2.oom`) | `0.63 GiB` / `500.8 MB` | `1,551.6 tok/s` | **`26,821.7 tok/s` (+46.5%)** | `18,306.1 tok/s` | **`615.1 tok/s` (+36.6%)** | `39.6%` | `450.2 tok/s` |
| **`Llama-3.2-3B-Q8_0`** (`llama.oom`) | `3.19 GiB` / `3,255.9 MB` | `238.5 tok/s` | **`4,006.9 tok/s` (+5.0%)** | `3,814.7 tok/s` | `153.9 tok/s` | `64.5%` | `163.8 tok/s` |
| **`Qwen3-8B-Q4_K_M`** (`qwen3.oom`) | `4.68 GiB` / `4,455.4 MB` | `174.3 tok/s` | `2,029.1 tok/s` | `3,369.1 tok/s` | `104.8 tok/s` | `60.1%` | `124.6 tok/s` |
| **`Qwen3-8B-Q8_0`** (`qwen3.oom`) | `8.11 GiB` / `7,669.8 MB` | `101.3 tok/s` | `1,655.4 tok/s` | `2,030.8 tok/s` | `62.0 tok/s` | `61.2%` | `88.6 tok/s` |
| **`DeepSeek-R1-Distill-Qwen-14B-Q4_K_M`** (`qwen2.oom`) | `8.37 GiB` / `8,148.4 MB` | `95.4 tok/s` | `1,148.1 tok/s` | `1,783.9 tok/s` | `64.8 tok/s` | **`68.0%`** | `75.5 tok/s` |
| **`Gemma-3-27B-it-Q6_K_L`** (`gemma3.oom`, `p=64`) | `20.96 GiB` / `21,459.4 MB` | `36.2 tok/s` | `306.1 tok/s` | `484.8 tok/s` | **`29.2 tok/s`** | **`80.8%`** | `32.9 tok/s` |

> 通过 Roofline 指导迭代（8-lane/super-block 合并 `uint4` + SWAR `dp4a_i8` 2-row GEMV + 32-thread Wave32 FP16 解量化 + `HIP_R_16F` RDNA3 Tensile WMMA 融合核），`Qwen3-8B-Q4_K_M` 较 V1 初版实现 **Prefill `2.99×`（`679.7 -> 2,029.1 tok/s`）、Decode `2.08×`（`50.3 -> 104.8 tok/s`）** 加速，21 GB 级 `Gemma-3-27B-Q6_K_L` 在 24 GB 显存内达到 **80.8% 物理带宽墙**；同时同套合并 8-lane/SB 核已同步移植至原生 CUDA 后端。

---

### 6. Web Google Colab（NVIDIA L4 24GB `sm_89` / T4 16GB）CUDA 物理墙与 Codex GoC 自举编译器稳定性实测

原生 CUDA 后端在 Web Google Colab 上通过全部 **42/42 CTest**，实测 `NVIDIA L4 24GB`（持续显存带宽物理墙 `264.0 GB/s`，`p=512, n=128, r=3`，详细记录见 [`reports/colab_cuda_muse_glimmer_and_goc_bootstrap.md`](reports/colab_cuda_muse_glimmer_and_goc_bootstrap.md)）：

| 模型（`.oom` 脚本） | 体积 / 活跃访存 | 理论 Decode 物理墙 (`264 GB/s`) | 实测 Prefill (`p=512`) | 实测 Decode (`n=128`) | **Decode 物理墙达成率** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | `0.68 GB` / `500.8 MB` | `502.06 tok/s` | `34,052.54 tok/s` | **`371.90 tok/s`** | **`74.1%`** |
| **`Qwen3-8B-Q4_K_M`** (`qwen3.oom` + `import`) | `5.03 GB` / `4,455.4 MB` | `56.40 tok/s` | `1,869.79 tok/s` | **`46.41 tok/s`** | **`82.3%`** |
| **`Meta Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`muse_glimmer.oom`) | `15.69 GB` / `14,225.7 MB` | `17.69 tok/s` | `563.17 tok/s` | **`14.62 tok/s`** | **`82.6%`** |

- **混合架构显存优化与零拷贝超分（16 GB T4 跑 30B 48K 上下文）**：IR 编译期自动执行**稀疏缓存层压缩**（`Muse-Glimmer` 52 层全局 KV 压至 13 层省 **4.0×** 显存，`Gemma-3` 省 **6.0×**）与**每步融合临时缓冲池化**（Prefill 省 `1.15–4.60 GiB` 显存），结合 `LLMOOCUDAKV1` 磁盘前缀 KV 缓存与 `cudaHostAllocMapped` 零拷贝主机内存溢出，使 15.69 GB 的 `Muse-Glimmer-1.5-30B` 可在 16 GB `Tesla T4 High-RAM` 上以 `49,152`（48K）上下文稳定运行（余 `1,280 MiB` 空闲 GDDR6 显存）。
- **Codex + `Muse-Glimmer-1.5-30B` GoC 自举编译器稳定性压测（全部 3 项防作弊门控通过）**：在 Web Google Colab 上通过 `scripts/run_codex_goc_bootstrap.sh` 令 Codex CLI 仅调用 `llmoo_server`（ATEM `/v1/responses` 工具调用 + SSE 心跳），从零编写带 Go 函数语法与多返回值的 C-like 自举编译器 `compiler.goc`（`1,317` 行，`51` 个 Go `func`，`0` 个 C 风格函数，`2` 个实际调用的多返回值函数 `divmod10`/`scan_ident`），连续运行至 `31,747` 上下文 token 零崩溃零 OOM，最终达成 4 阶段自举不动点 **`seed.py -> stage1 -> stage2.s -> stage2 -> stage3.s`（`8,760` 行 Linux `x86_64` ELF64 汇编，`diff -u stage2.s stage3.s == 0`）** 并通过独立多返回值运行时测试（`7 5 / 72 10 / 55 89 / 55 10`）。

---

### 3. 同头多请求（Shared-Prefix Multi-Request）调研结论与 M5 Max 实测基准

#### 调研结论与技术评估
1. **业界成熟先例**：同头多请求优化在现代推理系统中已有成熟理论与工程先例，分为两层：
   - **KV 内存共享层**：vLLM Automatic Prefix Caching（基于哈希链的 PagedAttention 物理块引用计数）、SGLang RadixAttention（前缀树跨请求复用）、`llama.cpp` `seq_id` 前缀槽复用。
   - **计算与带宽加速层**：**Hydragen**（Stanford 2024）与 **FlashInfer / vLLM Cascade Attention**——将注意力拆分为「所有 $B$ 个请求共享单份 `K_prefix, V_prefix` 的前缀注意力」与「各自私有后缀注意力」，再通过精确 **Online-Softmax Log-Sum-Exp (LSE)** 合并，不仅消除 $(B-1)\times P$ 份 KV 内存冗余，还把 $B$ 次前缀 KV 重复读取合并为 **1 次读取**。
2. **技术边界与注意事项（无致命缺陷，但需架构感知）**：
   - **纯 Transformer / GQA 架构（Qwen2.5 / Llama 等）**：KV 占用随前缀长度 $O(P)$ 线性增长，**无技术缺陷，收益极大**（KV 内存节省可达 **80%–93%**，且批量 Decode 同时复用模型权重与前缀 KV 带宽）。
   - **混合 SSM / 线性注意力架构（如 Qwen4 Gated DeltaNet）**：GDN 将整段前缀压缩为定长 $O(1)$ 递推状态矩阵 $S_t$（每层 4.19 MB），后缀一旦分叉状态即演化不同，必须为 $B$ 条分支各自保存一份递推状态（仅 Attention/QSA 层的 KV 可共享 1 份，且前缀 Prefill 仍省去 $(B-1)\times$ 计算）。
   - **变长后缀处理**：不同后缀长度 $S_1 \neq \dots \neq S_B$ 导致 Decode 时每条请求拥有不同 RoPE 位置 `pos[b] = P + S_b + step`；`llmoo` 通过原生 per-batch `mx::fast::rope(..., pos_offsets)` 与 1D `suf_lens[B]` 有效掩码实现零填充污染的逐 token 精确等价。
3. **`llmoo` IR 级专属优化**：借助 `compile_shared_prefix_ir` 自动 IR-to-IR Pass，无需重写模型即可将任意 GQA 模型自动编译为 **Phase 1（单份共享前缀 KV）+ Phase 2（`CASCADE_GQA_ATTENTION` + Split-P Hydragen Metal 核）**，并精确推导 KV 内存节省量。

#### Apple M5 Max 实测基准（Qwen2.5-0.5B-Instruct Q8_0，MLX Hydragen Cascade vs 独立逐条请求，生成 `G=64 tok/req`）

| 前缀长度 `P` | 并发数 `B` | 共享 KV 内存 | 传统独立 KV | **KV 内存节省** | 同头批量总耗时 | 传统独立总耗时 | **端到端加速比** | **聚合 Decode 吞吐** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `2` | `7.76 MB` | `13.76 MB` | **43.6%** | `174.3 ms` | `259.2 ms` | **1.49×** | `794.2 tok/s` |
| `512` | `4` | `9.52 MB` | `27.52 MB` | **65.4%** | `187.1 ms` | `484.8 ms` | **2.59×** | `1,362.8 tok/s` |
| `512` | `8` | `13.41 MB` | `55.41 MB` | **75.8%** | `240.0 ms` | `1,003.0 ms` | **4.18×** | `2,325.7 tok/s` |
| `512` | `16` | **`20.81 MB`** | `110.81 MB` | **81.2%** | **`228.8 ms`** | `2,041.2 ms` | **8.92×** | **`4,832.7 tok/s`** |
| `1024` | `8` | `19.41 MB` | `103.41 MB` | **81.2%** | `241.7 ms` | `1,170.7 ms` | **4.84×** | `2,387.9 tok/s` |
| `1024` | `16` | **`26.81 MB`** | `206.81 MB` | **87.0%** | **`272.4 ms`** | `2,341.3 ms` | **8.60×** | **`4,305.2 tok/s`** |
| `2048` | `8` | `31.41 MB` | `199.41 MB` | **84.3%** | `289.7 ms` | `1,353.5 ms` | **4.67×** | `2,121.4 tok/s` |
| `2048` | `16` | **`38.81 MB`** | `398.81 MB` | **90.3%** | **`348.7 ms`** | `2,704.9 ms` | **7.76×** | **`3,559.1 tok/s`** |

> 注：GGML 后端（`./build/llmoo_shared_prefix`）在 `P=1024, B=16` 下同样实现 **87.0% KV 内存节省**（`26.81 MB` vs `206.81 MB`）与 100% 前缀 Prefill 复用（4/4 变长后缀逐 token 完全一致，1.17× 端到端提速）；MLX 后端叠加 Split-P Hydragen Cascade Attention 与批量权重复用后，在 `B=16` 实现 **7.76×–8.92× 端到端提速**！
