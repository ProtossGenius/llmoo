# llmoo

[English](README.md) | [简体中文](README_ZH.md)

> **在线体验 WebGPU Studio（零安装、纯浏览器 WASM + WebGPU 训练/推理、IR X-Ray 与 11 关深度学习闯关学院）**：
> - **Cloudflare Pages**：[https://www.liedown.top/llmoo/](https://www.liedown.top/llmoo/)（[English](https://www.liedown.top/llmoo/?lang=en)）
> - **GitHub Pages**：[https://protossgenius.github.io/llmoo/](https://protossgenius.github.io/llmoo/)（[English](https://protossgenius.github.io/llmoo/?lang=en)）

`llmoo` 是一个轻量级、现代 C++20 多后端深度学习推理与训练框架，采用强类型 **`.oom`** 声明式图与训练 DSL、策略驱动 6-Pass IR 优化器、零 `ggml` 依赖多格式模型 I/O 与跨进程零开销多模型复用服务架构。

---

## 架构总览

```text
  可执行 .oom 脚本（arch/*.oom + arch/blocks/*.oom）
    ├─ #!/usr/bin/env llmoo · # 注释 · $LLMOO_ARCH 导入 · @use("...") · @optimize(...)
    ├─ fn arch(cfg: Config) -> Arch         （超参数、权重、8 种初始化器、声明式缓存）
    ├─ fn forward(a: Arch, x: ...) -> ...   （符号形状张量管道 >> 与中缀四则运算）
    └─ fn train(a: Arch, cfg: Config)       （可选声明式数据集、优化器与多格式 checkpoint）
                      │
                      ▼
       llmoo::oom 前端 + OomLspSession（独立 oom-lsp · ProtossGenius/llmoo-nvim · Web Studio）
                      │
                      ▼
       策略驱动 6-Pass IR 优化器（compile_ir + 自定义块代数等价折叠 + IR X-Ray）
       ├─ Pass 1: 规范化与 arch/blocks/*.oom 等价子图代数折叠为原生/融合算子
       ├─ Pass 2: DAG Def-Use 同源 N 路 LINEAR 自动提升
       ├─ Pass 3: 编译期确定性静态形状传播与精确 dtype_nbytes 缓存显存核算
       ├─ Pass 4: 反向活跃性 Prefill 末 token 自动切片
       ├─ Pass 5: 能力/量化感知融合（FusedQKV, FusedGateUp*, FusedRopeCache, FusedElemChain, @optimize）
       └─ Pass 6: Liveness 显存池区间着色 + 混合 SWA 架构 4x–6x 稀疏缓存层压缩
                      │
                      ▼
       零 ggml 多格式模型 I/O（GGUF v2/v3 · Safetensors · Llama2C · LlmooNative · 流式 pread）
                      │
         ┌────────────┴─────────────────────────────────────────────┐
         ▼                                                          ▼
  6 大原生与浏览器计算后端                               llmoo_server 多模型零开销复用守护进程
   • WGPU（默认：Metal/Vulkan/DX12 + 浏览器 WASM）        • 跨进程零拷贝秒级复用（0 ms 加载 / 0 额外显存）
   • Apple Silicon MLX C++（Metal 4 NAX + Qwen4 MTP）     • llmoo::Model 透明自动代理（无感知切换）
   • Google Cloud TPU（OpenXLA PJRT + StableHLO MLIR）    • 15 分钟（900s）空闲缓存 TTL + 死进程 PID 自动回收
   • NVIDIA CUDA（DP4A / TensorCore / CUDA Graph）        • 零外链自包含 HTML 控制面板（GET / 与 GET /admin）
   • AMD ROCm / HIP（RDNA3 Wave32 + WMMA + HIP Graph）    • 全模态 OpenAI API + /v1/shared_prefix/* 路由
   • 纯 CPU（零外部依赖 C++20 参考后端）
```

**核心架构亮点**：
- **强类型 `.oom` 模型与训练 DSL**：彻底消除 C++ 硬编码模型构图，全部 19 个内置模型架构（`arch/*.oom`）与可复用自定义块（`arch/blocks/*.oom`）均支持 `#` 注释、`#!llmoo` / `#!/usr/bin/env llmoo` 直接执行、持久化 `@use("...")` / `@use(forward)` 架构同步、`$LLMOO_ARCH` 模块解析与 `@optimize(...)` 调度（单机计算调度 `ComputeSchedule`、自定义 MoE `MoeSchedule` 与连续变长/分页 `ServingSchedule`）。
- **6-Pass IR 优化与自定义块代数折叠**：编译期自动将 `arch/blocks/*.oom` 等价原语子图折叠为原生内核或单次 `FusedElemChain`，并支持 IR X-Ray 结构化剖析与 Roofline 物理墙建模。
- **零 `ggml` 统一多格式模型 I/O**：文件、纯内存与流式随机 `pread` 全栈支持 **GGUF v2/v3**、**Safetensors**、**Karpathy `llama2.c`** 与 64B 对齐 **`LlmooNative` (`.llmoo`)**。
- **6 套计算后端**：跨平台默认 **WebGPU (`WGPU`)**（桌面 `wgpu-native` + 浏览器 WASM 共享 53 个 WGSL 着色器）、**Apple Silicon MLX (Metal 4 NAX)**、**Google Cloud TPU (`PJRT/StableHLO`)**、**NVIDIA CUDA**、**AMD ROCm/HIP** 与 **纯 CPU**。
- **`llmoo_server` 跨进程零开销模型池 + HTML 控制台**：多个本地进程自动复用同一常驻显存模型（**0 ms 加载、0 额外显存**），内置 **15 分钟 (`900s`) 空闲缓存自动卸载**、死 PID 租约清理与中英双语暗色 HTML 控制台（`http://127.0.0.1:8080/`）。
- **WebGPU Studio 11 关学院与 Neovim 插件**：浏览器零安装 IDE + 11 关深度学习教程（含 Lv 11 综合使用样例：自定义块代数折叠与 IR X-Ray），以及官方 Neovim 插件 [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim)。

---

## 安装与使用说明

### 1. macOS & Linux 一键安装（`llmoo-installer`）

`llmoo-installer` 仅支持 macOS 与 Linux，自动检测最优硬件后端（**Apple Silicon → `mlx`**、**macOS Intel → `wgpu`**、**Linux Google TPU → `tpu`**、**Linux NVIDIA → `cuda`**、**Linux AMD ROCm → `rocm`**、**Linux Vulkan → `wgpu`**、兜底 **`cpu`**），支持交互式引导与全量 CLI 参数，自动将自身安装为 `$PATH` 上的 `llmoo-installer`，并注册 `LLMOO_HOME`、`LLMOO_ARCH`、`LLMOO_MODELS`、`PATH` 与 zsh `alias -s oom=llmoo`。

```bash
# 交互式分步安装向导（macOS & Linux）
curl -fsSL https://github.com/ProtossGenius/llmoo/releases/latest/download/llmoo-installer.sh | bash

# 或在本地源码仓库内直接运行（交互模式 / -y 非交互模式 + 自定义 LLMOO_ARCH 目录）
bash scripts/llmoo-installer.sh
bash scripts/llmoo-installer.sh -y --source-dir . --prefix ~/.llmoo --arch-dir ~/my_oom_arch --backend auto

# 查看安装器完整帮助与硬件自动检测结果
llmoo-installer -h
llmoo-installer --detect-hardware

# 查看安装状态、原地更新、清理旧目录迁移至新目录或卸载
# 【模型绝对安全保障】：更新、换目录重装与 --uninstall 绝不删除 models/ 及任何模型权重文件！
llmoo-installer --action status
llmoo-installer --action update -y
llmoo-installer --uninstall -y
```

### 2. 直接执行 `.oom` 脚本与标准输入重定向 / 管道

安装后（`$LLMOO_ARCH` 已加入 `$PATH`），顶层 `.oom` 脚本均带有 `#!/usr/bin/env llmoo` 且具备可执行权限，可直接像命令行工具一样运行，自动根据脚本内的 `@use("...")` 加载对应模型权重：

```bash
# 直接执行 .oom 脚本（自动解析并加载 @use("...") 指向的模型权重）
qwen4.oom "为什么天空是蓝色的"
llama2c.oom -n 48 "Once upon a time"

# 使用 -m / --model 覆盖脚本中的 @use("...") 模型路径
qwen4.oom -m /path/to/other-model "用三句话总结量子纠缠"

# 标准输入重定向与管道输入
qwen4.oom < prompt.txt
echo "为什么天空是蓝色的" | qwen4.oom

# 结合位置参数指令与管道内容（如代码解读/文本摘要）
cat src/ir/pass.cpp | qwen4.oom "解释这段代码的 6-Pass IR 优化流程"
```

### 3. 统一主命令行 `llmoo`（`llmoo --help`）

`llmoo` 是统一主 CLI，涵盖推理、`.oom` 执行、模型池守护进程管理、训练与元数据检查。*（注：`bench_llmoo` / `llmoo bench` 为专用 Roofline 物理墙 Prefill/Decode 基准工具，详见 `bench_llmoo --help`。）*

```bash
llmoo --help                                              # 查看完整命令与环境变量说明
llmoo run arch/llama2c.oom -n 48 "Once upon a time"       # 显式 run 子命令
llmoo --xray arch/llama2c.oom                             # 输出 6-Pass IR X-Ray 报告与 Roofline 物理墙
llmoo inspect web/assets/llama2c/stories260K.bin          # 毫秒级零权重拷贝模型头检查
llmoo train arch/mnist_mlp.oom                            # 执行 .oom 内声明的 fn train(...) 训练
llmoo bench web/assets/llama2c/stories260K.bin 64 32 3    # 调用 bench_llmoo 执行吞吐基准测试
```

### 4. `llmoo_server` 跨进程零开销复用、15 分钟空闲缓存与 HTML 控制面板

启动 `llmoo_server`（可带或不带 `--model`）后，同一机器上的所有 `llmoo` CLI 与 `llmoo::Model` 进程将自动共享显存中的同一模型实例：

```bash
# 启动守护进程（空池按需加载，或预加载模型；默认空闲缓存 TTL = 900 秒 = 15 分钟）
llmoo server --port 8080 --cache-ttl 900
llmoo server --model ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp --port 8080 --mtp --cache-ttl 900

# 浏览器打开零外链暗色 HTML 控制面板（支持中英切换、Pin/Unpin、Reset TTL、Unload、快速测试）：
#   http://127.0.0.1:8080/   （或 http://127.0.0.1:8080/admin）

# 命令行查看常驻模型列表、显存占用、客户端 PID 与空闲倒计时
llmoo status
llmoo ps

# 远程预加载、固定或卸载空闲模型
llmoo load web/assets/llama2c/stories260K.bin --pin
llmoo unload --all-idle
```

**透明自动代理机制**：
1. `llmoo_server` 启动后原子写入 `$LLMOO_HOME/server.json`（默认 `~/.llmoo/server.json`）。
2. 任意桌面 `llmoo` CLI 或 `llmoo::Model` 检测到运行中的服务（或 `$LLMOO_SERVER_URL`）时，自动通过 `POST /api/v1/sessions/acquire` 获取租约——**本地 0 显存分配；若模型已在运行或处于 15 分钟空闲缓存中，0 ms 瞬间复用**。
3. 所有客户端退出后（或进程崩溃被后台 PID 巡检线程自动回收），模型转入 **Idle Cached（空闲缓存）** 状态并在显存中保留 **15 分钟（`900s`）**，超时自动卸载释放显存（`Pin` 固定的模型除外）。
4. 随时可通过 `--local` 参数或 `LLMOO_NO_SERVER_PROXY=1` 绕过代理、完全在本地进程内执行。

### 5. 从源码构建（6 大后端 + WebAssembly）

```bash
# 1. 默认 WebGPU 后端（macOS 依赖 brew install wgpu-native [Metal]；Linux 使用 Vulkan）
cmake --preset wgpu-release && cmake --build --preset wgpu-release -j
ctest --test-dir build --output-on-failure

# 2. Apple Silicon MLX C++ 后端（默认编译 third_party/mlx 子模块启用 Metal 4 NAX）
cmake --preset mlx-release && cmake --build --preset mlx-release -j
ctest --test-dir build_mlx --output-on-failure

# 3. Google Cloud TPU 后端（OpenXLA PJRT dlopen("libtpu.so") + StableHLO MLIR）
cmake -S . -B build_tpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMOO_BACKEND=TPU
cmake --build build_tpu -j && ctest --test-dir build_tpu --output-on-failure

# 4. NVIDIA CUDA / AMD ROCm / 纯 CPU 后端
cmake --preset cuda-release && cmake --build --preset cuda-release -j
cmake --preset rocm-release && cmake --build --preset rocm-release -j
cmake --preset cpu-release  && cmake --build --preset cpu-release  -j

# 5. 编译浏览器 WebGPU Studio WASM 产物（web/dist/）
bash scripts/build_web.sh

# 6. 打包分后端独立发布包（dist/releases/）
bash scripts/package_releases.sh --targets native --backends cpu,wgpu
```

---

## 详细技术参考

### 1. 核心特性与 19 个内置 `.oom` 架构

- **大语言模型（`arch/*.oom`）**：`qwen2.oom`、`qwen3.oom`（通过 `import "blocks/swiglu_ffn.oom"` + `layer` 内 `block swiglu_ffn;` 复用）、`qwen3_moe.oom`（Qwen3-MoE，内置 `@optimize(moe_ffn)` `MoeSchedule` 与 `@optimize(forward)` `ComputeSchedule`）、`qwen3_5.oom`（64 层 3:1 GDN + Partial-RoPE Gated Full Attention）、`qwen4.oom`（4 路超连接、128 分片 N-gram PLE 支持 SSD 卸载省 ~22 GiB、GDN、QSA、256 专家 Top-8 MoE、MTP 投机解码）、`muse_glimmer.oom`（Meta `Muse-Glimmer-1.5-30B` 52 层 3:1 SWA+NoPE + ATEM 工具调用）、`gemma3.oom`（5:1 SWA + QK-Norm + GeGLU）、`gemma4.oom`、`hunyuan.oom`（`HY-MT1.5`）、`llama.oom`（Llama 3/4 & Mistral，支持 `interleaved=true` RoPE）、`llama2c.oom`（Karpathy `llama2.c` 推理与 Causal LM `fn train`）、`deepseek_mla.oom`（DeepSeek-V2/V3/R1 MLA）。
- **多模态与专用模型**：`qwen_vision.oom`（ViT）、`whisper.oom`（2×Conv1D + 双向编码器 + Cross-Attention ASR）、`embedding.oom`（MeanPool + L2Norm）、`codec_tts.oom`（语音合成与变声）、`outetts.oom`（支持 Qwen2 基座 `OuteTTS-0.2-500M` 与 Llama 基座 `Llama-OuteTTS-1.0-1B` 神经音频编解码 TTS）、`image_gen.oom`（DiT 文生图）、`mnist_mlp.oom`（IDX 训练与推理）。
- **可复用全可微自定义算子块（`arch/blocks/*.oom`）**：`swiglu_ffn.oom`、`rmsnorm_block.oom`、`layernorm_block.oom`、`swiglu_act.oom`、`dyt_norm.oom`、`adaln_zero.oom`、`sdpa_attention.oom`、`convnext_block.oom`。`arch/blocks/*.oom` 严格仅用于可自动反向传播的自定义算子（无法自动求导的离散路由算子如 `sparse_moe` 保持原生内置算子，并在含 `fn train` 的训练图中由静态类型检查 `E061` 拒绝）。IR 编译器在 Pass 1/5 自动将等价子图折叠为原生内核或单次 `FusedElemChain`，零抽象损耗。
- **零 `ggml` 多格式模型 I/O（`llmoo::io`）**：文件、纯内存与流式 `pread` 原生支持 **GGUF v2/v3**（`F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q4_K/Q6_K/IQ4_XS`）、**Safetensors**、**`llama2.c`** 与 **`LlmooNative` (`.llmoo`)**。
- **插件化数据集注册表（`DatasetLoaderRegistry`）**：原生磁盘与浏览器 WASM VFS 共用 `idx`、`token_bin`、`text_tokens`、`csv`、`jsonl` 加载器及自定义插件注册。

### 2. `.oom` 强类型 DSL 速查（`#`、`#!llmoo`、`$LLMOO_ARCH`、`@use`、`@optimize`）

完整语言规范见 [`OOM-AGENT.md`](OOM-AGENT.md)，IR 与后端开发规范见 [`AGENT.md`](AGENT.md)。

- **注释与可执行 Shebang**：支持 `// ...`、`/* ... */`、`# ...` 行注释，以及第 1 行 `#!llmoo` / `#!/usr/bin/env llmoo` 可执行脚本头。
- **三段式结构与符号张量类型**：`fn arch(cfg: Config) -> Arch`（权重、8 种 `init(...)`、声明式 `Append`/`Ring`/`Set` 缓存、层组）、`fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> ...`（符号批维/序列维 `B`/`L`、通配符 `_`、前置任意秩 `..`、显式可变张量槽位 `let mut state: f32[B, L, _] = uninit();`、管道 `>>`、中缀 `+`/`-`/`*`/`/`、27 个原语）、以及可选 `fn train(a: Arch, cfg: Config) -> TrainSpec`。
- **`$LLMOO_ARCH` 模块化 `import` 与 `fn arch` 内 `block ... mapping`**：顶层 `import "blocks/swiglu_ffn.oom" [as ffn]` 按优先级依次搜索：(1) VFS/LSP 虚拟覆盖层、(2) 当前脚本目录与工作目录、(3) `$LLMOO_ARCH` 冒号分隔目录列表、(4) 构建期内嵌 `arch/` 注册表。顶层 `import` 禁止携带 `mapping`（`E013`）；含权重/缓存的导入块必须在 `fn arch` 或 `layer` 中通过 `block <name>: <alias> [("<prefix>")] [mapping { ... }];` 或简写 `block <alias>;` 实例化（否则 `E062`），并在 `fn forward` 中以 `x >> b.<block>()` / `x >> a.<block>()` 调用；无状态导入块（如 `swiglu_act.oom`、`sdpa_attention.oom`）可直接调用。
- **持久化 `@use("...")` 与 `@use(forward)` 架构同步**：严格置于 `fn arch` 正上方（省略 `fn arch` 时置于 `fn forward` 正上方，`E055` 约束，永不删除）：
  - `@use("path/to/model.gguf")`：从模型头自动校验/合成 `fn arch`（保留 `fn forward` 引用的超参数、可选权重与缓存，并将匹配的层权重子集折叠为 `block <alias>;`），文件缺失时静默沿用现有定义，冲突时报 `E056` 统一 diff 并支持 `--apply-use` 或编辑器应用。
  - `@use(forward)`：基于双向符号形状约束求解器，直接从 `fn forward`（结合 `import`、`fn train` 与辅助函数）反向推导并生成 `fn arch`（自动推导 `cfg.int`/`float`/`bool`/`int_list`/`str_list`、`head_dim`/`q_dim`/`kv_dim`、中间未约束维度 `hidden1`/`hidden2`...、`layer` 层组、`block` 实例化、`exists(...)` 对应的 `optional` 权重、`Append`/`Ring`/`Set` 缓存与训练 `init(...)`）。若已存在 `fn arch`，保留其中的 `cfg.*` 默认值、自定义张量键名、`fallback(...)` 与 `init(...)`，仅在结构或符号形状不一致时报 `E056` 并支持 `--apply-use`。
- **`@optimize(...)` 调度分离**：将模型数学定义与执行控制解耦：
  - `@optimize(forward) fn tune_local(s: ComputeSchedule, a: Arch)`：面向单机推理的安全计算控制，支持 `s.kv_precision("f16" | "bf16" | "f32")`（覆盖 `Append`/`Ring` KV 缓存精度）、`s.prefill_last_token_only(bool)`（控制 `L > 1` Prefill 末 token 切片）、`s.fuse_projections(bool)`（开关 QKV/并行线性/SwiGLU/GeGLU 融合）、`s.fuse_epilogues(bool)`（开关残差归一化/RoPE+Cache/线性+残差/逐元素链融合）与 `s.flash_attention(bool, block_k=64)`（记录分块注意力开关与 `block_k`）。上述 5 个方法同样可在 `ServingSchedule` 上安全调用，不会强制启用 `ragged_batch`。
  - `@optimize(<moe_fn>) fn tune_moe(s: MoeSchedule, a: Arch)`：MoE 分桶 Grouped GEMM 分块与 Router/TopK 单核融合（`FusedMoeRouterTopK`）。
  - `@optimize(forward) fn opt_serving(s: ServingSchedule, a: Arch)`：连续变长 Ragged 批处理、PagedAttention 与混合 `Set` 槽位状态虚拟化，编译期静态校验 `E060` 缓存代数合法性。
- **Neovim 官方插件 [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim)**：基于零后端依赖 `oom-lsp`，提供实时诊断、Inlay Hints、仅在光标停留时触发的 `fn arch` 参数/权重/`block` 关联高亮（光标移开后 0 背景高亮，停留在符号上时高亮自身及关联维度）、7 触发符补全（含 `block` 别名与 `mapping` 源键名）、`@use` 浮动 Diff 确认窗（`:OomSyncUse`）、跨文件 `gd` 跳转定义与保存格式化。

### 3. OpenAI 全模态 HTTP API 与同头多请求

`llmoo_server` 在多模型池之上挂载全部 OpenAI 标准路由、管理 API 与 HTML 控制面板：

| 路由 | 功能 |
| :--- | :--- |
| `GET /`, `GET /admin` | 自包含暗色中英双语 HTML 控制面板（零外部 CDN） |
| `GET /health`, `GET /v1/models` | 健康检查与当前已加载模型列表 |
| `POST /v1/responses` | OpenAI Responses API（兼容 Codex CLI、Qwen XML 与 Muse-Glimmer ATEM 工具调用、SSE） |
| `POST /v1/chat/completions` | 对话补全（动态多模型模板、SSE 流式、多模态 `image_url`/`input_audio`） |
| `POST /v1/completions`, `POST /v1/embeddings` | 文本补全与 L2 归一化文本向量 |
| `POST /v1/audio/{transcriptions,speech,voice_conversion}` | Whisper ASR、TTS PCM16 WAV 合成与变声 |
| `POST /v1/images/generations` | DiT 文生图（`image_gen.oom` → PNG `b64_json`） |
| `POST /v1/shared_prefix/{completions,chat/completions}` | 同头多请求 Hydragen/Cascade 批量加速（省 80%–90% KV 显存） |
| `GET /api/v1/{health,models,arch_presets}` | 模型池指标、实时 TTL 倒计时、显存统计与 `$LLMOO_ARCH` 预设列表 |
| `POST /api/v1/models/{load,unload,pin,ttl}` | 动态加载、卸载（单个或 `all_idle`）、固定/取消固定与 TTL 重置 |
| `POST /api/v1/sessions/{acquire,release,generate,forward,encode}` | 跨进程零开销会话代理协议（由 `llmoo::Model` 自动透明调用） |

### 4. WebGPU Studio（11 关学院）与 GitHub Pages 自动部署

- **在线访问**：[Cloudflare Pages](https://www.liedown.top/llmoo/) ｜ [GitHub Pages](https://protossgenius.github.io/llmoo/)
- 基于 Emscripten WASM + WebGPU（`wgpu_hal_wasm.cpp`）、离线 CodeMirror 6（完整 Vim 键位与热重载 `editor.json`）、离线 Temml MathML、JSZip、零上传 `File.slice` 流式 `pread` 与实时 `OomLspSession`。
- **11 关循序渐进深度学习课程**：Lv 1 线性感知机 → Lv 2 MLP+ReLU → Lv 3 RMSNorm+MNIST → Lv 4 残差/SwiGLU/`import` + `fn arch` `block ... mapping` → Lv 5 波形 LayerNorm+GELU → Lv 6 训练自回归 Transformer（`block swiglu_ffn;`） → Lv 7 `llama2.c` 故事模型 → Lv 8 Whisper ASR → Lv 9 Codec-TTS 语音合成/变声 → Lv 10 DiT 文生图 → **Lv 11 综合使用样例：自定义块代数折叠与 6-Pass IR X-Ray**。
- **GitHub Pages**：[`.github/workflows/pages.yml`](.github/workflows/pages.yml) 在推送 `master`/`main` 时自动编译并发布 `web/dist`（需在仓库 `Settings -> Pages -> Source` 选择 `GitHub Actions`）。

### 5. 目录结构

```text
llmoo/
├── README.md / README_ZH.md     # 默认英文文档与简体中文文档
├── AGENT.md / OOM-AGENT.md      # 开发者/IR 架构手册与 .oom 语言完整规范
├── CMakeLists.txt / CMakePresets.json / Makefile
├── cmake/                       # embed_oom.py, server_and_cli.cmake, tpu_backend.cmake, detect_gpu_flags.py
├── arch/                        # 17 个可执行 .oom 模型架构脚本 + arch/blocks/*.oom 自定义算子块
├── include/llmoo/               # core/, io/, oom/, ir/, backend/, model/, server/, media/, data/, edit/
├── src/                         # 核心实现（backend/{wgpu,mlx,tpu,cuda,rocm,cpu}, server/model_pool+remote_client）
├── apps/                        # llmoo_cli.cpp (llmoo), llmoo_server.cpp, bench_llmoo.cpp, verify_qwen.cpp, train_mnist.cpp 等
├── tools/oom_lsp/               # 零后端依赖独立 .oom LSP 3.17 语言服务器
├── web/                         # 纯前端 WebGPU Studio（WASM 桥接、离线 CodeMirror6、11 关学院与内置资产）
├── scripts/                     # llmoo-installer.sh, package_releases.sh, build_web.sh, 基准脚本
├── .github/workflows/           # pages.yml（WebGPU Studio）与 release.yml（多系统分后端自动发布）
├── tests/                       # GoogleTest + CTest 全栈单元测试
└── third_party/                 # mlx（Metal 4 NAX 子模块）与 cpp-httplib（HTTP/1.1 + SSE 子模块）
```

---

## 硬件物理墙实测基准

### 1. Apple M5 Max（`MTLGPUFamilyApple10` / Metal 400，128 GB 统一内存，持续带宽物理墙 `553.6 GB/s`）

#### Qwen2.5-0.5B-Instruct Q8_0（`llmoo` vs `llama.cpp`，5 次平均）

| 引擎 / 后端 | Prefill `p=128` | Prefill `p=512` | Decode `n=64` | Decode `n=128` | 数值一致性 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp`** (`llama-bench`, Metal FA=1) | 13,336 tok/s (9.60 ms) | 31,789 tok/s (16.11 ms) | 485.9 tok/s (2.06 ms/tok) | 486.4 tok/s (2.06 ms/tok) | 基准 |
| **`llmoo` (GGML, MTL0)** | 12,434 tok/s (93.2%) | **31,895 tok/s (100.3%)** | 474.4 tok/s (97.6%) | 474.9 tok/s (97.6%) | `0.000000e+00` 逐 token 一致 |
| **`llmoo` (`third_party/mlx`, Metal 4 NAX)** | **28,083–34,117 tok/s (2.1–2.6×)** | **56,497 tok/s (1.78×)** | **552.8–573.0 tok/s (+14–18%)** | **555.4–570.9 tok/s (+14–17%)** | 100% 中英文逐字一致 |

#### Qwen4-35B-A3B-oQ8e-mtp（`llmoo` No-MTP & MTP vs `oMLX`，3 次平均）

| 引擎 / 配置 | `p=163` Prefill | `p=163` Decode | `p=583` Prefill | `p=583 / n=128` Decode | MTP 统计 (`accept` / `tok/round`) | 常驻内存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llmoo` (No-MTP, PLE 全内存)** | **2,623.4 tok/s** | **121.60 tok/s** | **4,596.2 tok/s** | **120.17 tok/s** | — | ~57 GiB |
| **`llmoo` (No-MTP, PLE SSD 卸载)** | 2,330.4 tok/s | **118.68 tok/s** | 3,760.9 tok/s | **119.67 tok/s** | — | **~35 GiB** (-22 GiB) |
| **`llmoo` (`--mtp` Auto, PLE 全内存, `--continue`)** | 2,073.8 tok/s | **134.04 tok/s** | **3,799.1 tok/s** | **151.83 tok/s** (+26.3%) | `p=583: 75.8% / 2.44` | ~58 GiB |
| **`llmoo` (`--mtp --drafts 2`, PLE 全内存)** | 2,073.8 tok/s | — | **3,797.0 tok/s** | **157.16 tok/s** (+30.8%) | `p=583: 78.0% / 2.56` | ~58 GiB |
| **`llmoo` (`--mtp` Auto, PLE SSD 卸载)** | — | — | 3,221.6 tok/s | **147.38 tok/s** (+23.2%) | `p=583: 75.8% / 2.44` | **~36 GiB** (-22 GiB) |
| **`oMLX` 底层引擎（无 MTP, PLE 全内存）** | 2,403.6 tok/s | 110.74 tok/s | 4,153.3 tok/s | 109.67 tok/s | — | ~58 GiB |

#### Apple M5 Max 全架构 `.oom` 物理墙实测（`p=512, n=128`，`553.6 GB/s`）

| 模型（`.oom` 脚本） | 后端 | 每 Token 活跃访存 | 带宽物理墙上限 | 实测 Prefill | 实测 Decode | **Decode 物理墙达成率** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | MLX NAX | `530.2 MB` | `994.3 tok/s` | `42,226 tok/s` | `556.6 tok/s` | `56.0%` |
| **`HY-MT1.5-7B-8bit`** (`hunyuan.oom`) | MLX NAX | `7.60 GB` | `69.35 tok/s` | `5,030 tok/s` | **`63.95 tok/s`** | **`92.2%`** |
| **`Qwen3.5-27B-6bit`** (`qwen3_5.oom`) | MLX NAX | `19.86 GB` | `26.06 tok/s` | `1,184 tok/s` | **`25.21 tok/s`** | **`96.7%`** |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`qwen4.oom`, No-MTP, PLE SSD) | MLX NAX | `3.35 GB` | `150.28 tok/s` | `3,559 tok/s` | **`118.88 tok/s`** | **`79.1%`**（~95% 8-bit qmv） |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`qwen4.oom`, `--mtp --continue`) | MLX NAX | `3.35 GB` | `148.38 tok/s` | `2,998 tok/s` | **`164.80 tok/s`** | **`111.1%`**（`2.91 tok/轮`） |

### 2. AMD Radeon RX 7900 XTX（24 GB `gfx1100`, ROCm 7.1，持续带宽物理墙 `816.0 GB/s`）

完整测试报告见 [`reports/amd_7900xtx_24gb_rocm_phys_wall.md`](reports/amd_7900xtx_24gb_rocm_phys_wall.md)。

| 模型（`.oom` 脚本） | 显存 / 活跃访存 | 理论 Decode 物理墙 | `llmoo` Prefill | `llama.cpp` Prefill | `llmoo` Decode | **物理墙达成率** | `llama.cpp` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Q8_0`** (`qwen2.oom`) | `0.63 GiB` / `500.8 MB` | `1,551.6 tok/s` | **`26,821.7` (+46.5%)** | `18,306.1` | **`615.1` (+36.6%)** | `39.6%` | `450.2` |
| **`Llama-3.2-3B-Q8_0`** (`llama.oom`) | `3.19 GiB` / `3,255.9 MB` | `238.5 tok/s` | **`4,006.9` (+5.0%)** | `3,814.7` | `153.9` | `64.5%` | `163.8` |
| **`Qwen3-8B-Q4_K_M`** (`qwen3.oom`) | `4.68 GiB` / `4,455.4 MB` | `174.3 tok/s` | `2,029.1` | `3,369.1` | `104.8` | `60.1%` | `124.6` |
| **`DeepSeek-R1-Distill-Qwen-14B-Q4_K_M`** (`qwen2.oom`) | `8.37 GiB` / `8,148.4 MB` | `95.4 tok/s` | `1,148.1` | `1,783.9` | `64.8` | **`68.0%`** | `75.5` |
| **`Gemma-3-27B-it-Q6_K_L`** (`gemma3.oom`, `p=64`) | `20.96 GiB` / `21,459.4 MB` | `36.2 tok/s` | `306.1` | `484.8` | **`29.2`** | **`80.8%`** | `32.9` |

### 3. NVIDIA L4 24 GB (`sm_89`) / T4 16 GB CUDA 物理墙与 Codex GoC 自举编译器压测

完整测试报告见 [`reports/colab_cuda_muse_glimmer_and_goc_bootstrap.md`](reports/colab_cuda_muse_glimmer_and_goc_bootstrap.md)。

| 模型（`.oom` 脚本） | 体积 / 活跃访存 | 理论 Decode 物理墙 (`264 GB/s`) | 实测 Prefill (`p=512`) | 实测 Decode (`n=128`) | **Decode 物理墙达成率** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | `0.68 GB` / `500.8 MB` | `502.06 tok/s` | `34,052.54 tok/s` | **`371.90 tok/s`** | **`74.1%`** |
| **`Qwen3-8B-Q4_K_M`** (`qwen3.oom`) | `5.03 GB` / `4,455.4 MB` | `56.40 tok/s` | `1,869.79 tok/s` | **`46.41 tok/s`** | **`82.3%`** |
| **`Meta Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`muse_glimmer.oom`) | `15.69 GB` / `14,225.7 MB` | `17.69 tok/s` | `563.17 tok/s` | **`14.62 tok/s`** | **`82.6%`** |

### 4. 同头多请求（Apple M5 Max，Qwen2.5-0.5B Q8_0，MLX Hydragen Cascade，`G=64 tok/req`）

| 前缀长度 `P` | 并发数 `B` | 共享 KV 内存 | 传统独立 KV | **KV 内存节省** | 同头批量总耗时 | 传统独立总耗时 | **端到端加速比** | **聚合 Decode 吞吐** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `8` | `13.41 MB` | `55.41 MB` | **75.8%** | `240.0 ms` | `1,003.0 ms` | **4.18×** | `2,325.7 tok/s` |
| `512` | `16` | **`20.81 MB`** | `110.81 MB` | **81.2%** | **`228.8 ms`** | `2,041.2 ms` | **8.92×** | **`4,832.7 tok/s`** |
| `1024` | `16` | **`26.81 MB`** | `206.81 MB` | **87.0%** | **`272.4 ms`** | `2,341.3 ms` | **8.60×** | **`4,305.2 tok/s`** |
| `2048` | `16` | **`38.81 MB`** | `398.81 MB` | **90.3%** | **`348.7 ms`** | `2,704.9 ms` | **7.76×** | **`3,559.1 tok/s`** |
