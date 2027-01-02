# 为什么本次启动 LTX-2.5 / MiniMax-H3 视频服务需要修改代码 — 根因分析与架构复盘

## 1. 核心原因概述

理想状态下，在模型已完成 `.oom` 重构后，启动一个在线视频生成服务应当只需要一行命令（如 `./build_mlx/llmoo server --model models/ltx-2.5`）加一个调用 `/v1/videos/generations` 的前端页面，而无需修改 C++ 引擎与 `.oom` 代码。

本次启动仍然需要改动代码，**本质原因是「离线对齐/评测管线」与「在线多模态服务管线」之间存在架构断层**：

- 此前 `Ltx25Pipeline` 和 `MiniMaxH3Pipeline` 的接入目标是**离线精度对齐（Golden Parity）与批量链路评测**——直接喂入外部 Python 提前导出的 `.f32` 文本特征文件（`video_context.f32`、`audio_context.f32`、`cond_raw.f32`），通过专用测试/CLI 路径运行，并未接入 `llmoo_server` 的在线服务生命周期；
- 而本次需求是**完整的在线交互式文生视频服务**：从自然语言 Prompt 实时分词、文本编码、DiT 去噪、Upsampler/VAE 解码、MP4 封装，到跨 HTTP 请求的默认尾帧续接，以及修改任意历史片段提示词后的精确回溯重生成。

把这条端到端链路真正跑通，一共暴露出 **5 个层面** 的缺失与隐藏 Bug。

---

## 2. 分层根因分析

### 第一层：`llmoo_server` 启动加载器与 `/v1/videos/generations` 路由未接入新视频管线

1. **启动入口假定 `--model` 一定是单文件 LLM（[llmoo_server.cpp](file:///Users/suremoon/workspace/llmoo/apps/llmoo_server.cpp)）**
   - 原 `llmoo_server` 对每个 `--model <path>` 参数都会直接调用 `ServerModelPool::load_model(...)`，将其按单文件自回归 `LlmModel` 加载。
   - 但 `LTX-2.5` 与 `MiniMax-H3` 属于**多组件模型包（Model Bundle）**：一个模型目录下分散着 DiT（42 GB / 66 GB）、Text Encoder（26 GB / 51 GB）、Video VAE、Audio VAE、Spatial Upsampler / Turbo LoRA 等 4~5 个独立 `.safetensors` 文件。
   - 直接把目录或 42~66 GB DiT 文件喂给 `ServerModelPool` 要么直接加载失败，要么重复占用巨额统一内存。
   - **改动**：新增 `detect_dedicated_video_bundle(...)`（[openai_api.hpp](file:///Users/suremoon/workspace/llmoo/include/llmoo/server/openai_api.hpp)、[openai_api.cpp](file:///Users/suremoon/workspace/llmoo/src/server/openai_api.cpp)），在 `llmoo_server` 启动时自动识别 `models/ltx-2.5` 或 `models/minimax-h3` 目录及所有伴随组件，跳过 LLM 池加载，直接初始化专用视频引擎并注册进 `/health`、`/v1/models` 和 `/api/v1/video/state`。

2. **视频 HTTP 路由此前仅对接了旧版 `VideoPipeline`（[openai_api.cpp](file:///Users/suremoon/workspace/llmoo/src/server/openai_api.cpp)）**
   - 修改前的 `POST /v1/videos/generations` 只连接了早期的 `VideoPipeline`（面向 Wan2.1 / LTX-Video-2B），完全没有分派到 `Ltx25Pipeline` 和 `MiniMaxH3Pipeline`。
   - **改动**：在 `/v1/videos/generations` 入口增加 `DedicatedVideoRuntime` 快速通道，统一调度 LTX-2.5 与 MiniMax-H3。

---

### 第二层：缺少原生 `.oom` 文本编码器与分词链路（此前强依赖离线 `.f32` 文件）

修改前两条视频管线都无法直接接受自然语言提示词：

- 修改前 [ltx25_pipeline.cpp](file:///Users/suremoon/workspace/llmoo/src/model/ltx25_pipeline.cpp) 中的 `generate_clip` 强检查 `cfg.video_context_f32` 与 `cfg.audio_context_f32`，不传离线文件直接报错 `"video_context_f32 and audio_context_f32 required"`；
- 修改前 [minimax_h3_pipeline.cpp](file:///Users/suremoon/workspace/llmoo/src/model/minimax_h3_pipeline.cpp) 同样强制读取磁盘预计算好的 `cfg.cond_raw_f32`（`[L_txt, 5120]`）。

按照项目「除纯 CPU 编解码外，所有 GPU 神经网络统一用 `.oom` 描述、不依赖 Python 推理子进程」的原则，本次补齐了两条完整的原生文本编码链路：

1. **LTX-2.5 原生文本编码链路**
   - 新增 [ltx2_5_text_encoder.oom](file:///Users/suremoon/workspace/llmoo/arch/ltx2_5_text_encoder.oom)：完整描述 48 层混合注意力 Gemma4-12B（40 层 SWA `head_dim=256` + 8 层 Global Proportional RoPE `head_dim=512, k_eq_v` + 无权重 `v_norm` + `layer_scalar`）+ 49 层逐 Token RMSNorm `FeatureExtractorV2` + `video_aggregate_embed` / `audio_aggregate_embed` 投影。
   - 在 `Ltx25Pipeline::load_text_encoder` 中从 `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` 提取内嵌 `tokenizer_json` 交给 `ByteBpeTokenizer`。
   - 修复了此前 `Ltx25Pipeline::run_connectors` 缺失的 **`learnable_registers` 填充步骤**：从 DiT 权重读取 `[128, 4096]` / `[128, 2048]` 寄存器，将有效 Token 后的 `[N_valid .. 1023]` 行替换为 `learnable_registers[i % 128]` 再送入 [ltx2_5_connector.oom](file:///Users/suremoon/workspace/llmoo/arch/ltx2_5_connector.oom)。实测与官方 Python 黄金参考对齐精度达到 **`LTX25_V_CTX cos = 0.999959`**、**`LTX25_A_CTX cos = 0.999989`**。

2. **MiniMax-H3 原生文本编码链路**
   - 新增 [minimax_h3_text_encoder.oom](file:///Users/suremoon/workspace/llmoo/arch/minimax_h3_text_encoder.oom)：完整描述截断至 50 层、无末尾 RMSNorm / LM Head、零 KV Cache 开销的 Qwen3-VL-32B（`n_embd=5120, n_head=64, n_head_kv=8, head_dim=128`）。
   - 为 [tokenizer.hpp](file:///Users/suremoon/workspace/llmoo/include/llmoo/model/tokenizer.hpp) / [tokenizer.cpp](file:///Users/suremoon/workspace/llmoo/src/model/tokenizer.cpp) 新增 `ByteBpeTokenizer::load_hf_vocab_merges`，支持直接加载 HuggingFace 分离式 `vocab.json + merges.txt + tokenizer_config.json`（含 MiniMax 扩展特殊 Token，且按原始无 BOS 方式分词）。
   - 实现 `MiniMaxH3Pipeline::encode_prompt` 与 `generate_interactive_clip`，按「51.5 GB TE 编码后卸载 -> 66.3 GB DiT+LoRA 采样后卸载 -> Video VAE 解码并编码尾帧 -> Audio VAE 解码 -> 封装 MP4」顺序执行，确保 128 GB 统一内存峰值不越界。

---

### 第三层：`.oom` 通用算子表达力与 Safetensors 加载器的底层缺口

接入真实 Text Encoder 权重时，暴露出 3 处通用底层能力不足：

1. **`.oom` 缺少尾维分块转置原语（`transpose(groups=G)`）**
   - LTX-2.5 的 `FeatureExtractorV2` 将 49 层隐藏状态按 `torch.stack(hidden_states, dim=-1).reshape(B, T, 3840 * 49)` 组织，输入列顺序是**层交错布局 `[d * 49 + l]`**；而 `.oom` 逐层 `concat` 产生的是**层连续布局 `[l * 3840 + d]`**。
   - 原 `transpose(dim0, dim1)` 仅支持交换已有轴，无法对尾维做 `[49, 3840] -> [3840, 49]` 重排。
   - **改动**：没有在 `model_io.cpp` 里写模型专属权重魔改 hack，而是按 `.oom` 优先原则，复用已有的 `OpType::TRANSPOSE` 与 `OpAttr::groups` 扩展出通用语法 `transpose(groups=G)`（[typechecker.cpp](file:///Users/suremoon/workspace/llmoo/src/oom/typechecker.cpp)、[compiler.cpp](file:///Users/suremoon/workspace/llmoo/src/oom/compiler.cpp)、[mlx_backend.cpp](file:///Users/suremoon/workspace/llmoo/src/backend/mlx/mlx_backend.cpp)、[cpu_backend.cpp](file:///Users/suremoon/workspace/llmoo/src/backend/cpu/cpu_backend.cpp)），在 GPU 侧零拷贝完成块转置。

2. **Safetensors 加载器遇到内嵌 `U8` 资产张量报错中止（[model_io.cpp](file:///Users/suremoon/workspace/llmoo/src/io/model_io.cpp)）**
   - LTX-2.5 的单文件 Gemma4 checkpoint 内嵌了 5 个 `dtype="U8"` 非权重资产张量（`tokenizer_json`、`hf_asset__*`）。
   - 原 `parse_dtype_str` 不识别 `U8`，直接返回 `Unsupported Safetensors dtype 'U8'` 导致模型无法加载。
   - **改动**：在 `load_safetensors_reader` 中安全跳过 `U8`/`I8`/`BOOL` 等非权重元数据张量，并在 `do_hf_norm` 前自动识别 `ltx2_5_text_encoder` 与 `minimax_h3_text_encoder` 以保留原始张量名。

3. **单文件 Safetensors 启发式维度推导与 `GQA_ATTENTION` 输出维度假设冲突**
   - 无 `config.json` 时，`model_io.cpp` 默认按 `head_dim=128` 推算 `n_head = 4096 / 128 = 32`，与 Gemma4-12B 的 `n_head=16, head_dim=256/512` 不一致。
   - `MlxBackend::op_GQA_ATTENTION` 原先硬编码 `scale = 1/sqrt(head_dim)` 且假定输出宽度恒为 `n_embd`（3840），而 Gemma4 SWA / Global 注意力输出宽度分别为 `4096`（`16×256`）和 `8192`（`16×512`），且 `scale = 1.0`。
   - **改动**：在 [mlx_backend.cpp](file:///Users/suremoon/workspace/llmoo/src/backend/mlx/mlx_backend.cpp) 修复 `op_GQA_ATTENTION` 与 `run_llm_plan_range` 的 `out_d = n_h * hd`、`scale` 透传和 3D->4D reshape，并在文本编码器加载时写入精确维度配置。

---

### 第四层：集成联调暴露的 `MlxBackend` 执行计划缓存碰撞 Bug

- 原 [mlx_backend.cpp](file:///Users/suremoon/workspace/llmoo/src/backend/mlx/mlx_backend.cpp) 中 `MlxBackend::ensure_exec_plan(compiled)` 仅通过 `(compiled.ir.ops.size(), kernel_choice_hash)` 判定是否复用已构建的 `plan_`。
- 当同一个 `dit_be_` 实例连续执行结构完全对称、算子总数完全相同但隐藏维度和权重不同的两个 `.oom` 子图（`video_embeddings_connector` 4096 维 vs `audio_embeddings_connector` 2048 维）时，`ensure_exec_plan` 误判缓存命中，导致音频 Connector 带着 `(1024, 2048)` 的输入去乘视频 Connector `(4096, 12288)` 的权重直接崩溃。
- **改动**：新增 `compiled_ir_signature(...)` 对 `ops.size()`、`output_feature_dim` 及所有算子类型与绑定权重名做 FNV-1a 签名并纳入缓存键，根治共享后端多子图切换碰撞问题。

---

### 第五层：有状态交互业务能力（默认复用尾帧 + 修改任意段提示词重生成）

1. **跨请求尾帧续接状态**：原 `Ltx25Pipeline::generate_chain` 和 `MiniMaxH3Pipeline::generate_chain` 是一次性跑完 N 个镜头的批处理函数，服务端没有跨 HTTP 请求保存隐空间尾帧（LTX-2.5 的 Stage 1/2 latent carry 或 MiniMax-H3 的 tail keyframe latent）的机制。
2. **修改任意历史片段重生成需要「按片段快照回溯」**：
   - 若服务端只保留「全局最新一条视频」的尾帧，那么当用户生成了 `#1 -> #2 -> #3` 后想修改 `#2` 的提示词并重新生成时，就会错误地衔接 `#3`（或旧 `#2`）的尾帧，而不是衔接 `#1` 的尾帧；修改 `#1` 时也会错误地带上尾帧。
   - **改动**：在 `DedicatedVideoRuntime` 中引入按片段独立编号的 `DedicatedTailSnapshot` 快照池（`tail_id` / `from_tail_id` / `set_as_latest_tail`、`POST /api/v1/video/set_active_tail`、`POST /api/v1/video/reset_tail`），并在 [index.html](file:///Users/suremoon/workspace/llmoo/web/video_studio/index.html) 中配套实现逐段提示词编辑、多版本（`v1/v2`）回看与「前段尾帧已变」提醒。

---

## 3. 本次修改文件一览

| 层次 | 文件 | 改动原因 |
|---|---|---|
| `.oom` 架构 | `arch/ltx2_5_text_encoder.oom`、`arch/minimax_h3_text_encoder.oom` | 补齐两大视频模型的原生 `.oom` 文本编码器 |
| `.oom` 编译器 & 后端 | `src/oom/typechecker.cpp`、`src/oom/compiler.cpp`、`src/backend/mlx/mlx_backend.cpp`、`src/backend/cpu/cpu_backend.cpp` | 补充通用 `transpose(groups=G)`；修复 `GQA_ATTENTION` `scale`/`out_d` 与 `ensure_exec_plan` 多子图哈希碰撞 |
| 模型 IO & 分词 | `src/io/model_io.cpp`、`include/llmoo/model/tokenizer.hpp`、`src/model/tokenizer.cpp` | 跳过 Safetensors `U8` 内嵌资产张量；新增 HF `vocab.json + merges.txt` 分词加载 |
| 视频管线 | `include/llmoo/model/{ltx25,minimax_h3}_pipeline.hpp`、`src/model/{ltx25,minimax_h3}_pipeline.cpp` | 接入原生 `encode_prompt`、`learnable_registers` 填充与单段交互生成接口 |
| HTTP 服务端 & 前端 | `apps/llmoo_server.cpp`、`include/llmoo/server/openai_api.hpp`、`src/server/openai_api.cpp`、`web/video_studio/index.html` | 多组件模型包识别、`/v1/videos/generations` 分派、按片段尾帧快照池与独立 HTML 工作室 |

---

## 4. 架构演进结果（已完成零 C++ 改动闭环）

针对上文复盘出的多组件编排、Safetensors 模型名硬编码与服务端胶水代码问题，现已通过 **可执行 `.oom` 管线 + 算子组合重构 + `.oom` Schema 驱动 IO** 全面收口：

1. **普通 `.oom` vs 可执行 `.oom` 严格分离 + `importcpp` 编解码器算子化**：
   - 普通 `.oom`（`fn arch` + `fn forward`）只负责单个神经网络计算图；可执行 `.oom`（`@pipeline` + `@service` + `@bundle` + `import` + `importcpp` + `weights` + `module` + `fn main`）只负责多文件权重与子图调度（`OomPipelineRunner`）。
   - 内置 4 个通用 C99 编解码器插件（`tokenizer`、`video_muxer`、`image_codec`、`audio_codec`），并支持动态 `.dylib/.so` 与 `.cpp` JIT 编译接入。
2. **基础算子组合替代专用模型算子**：
   - 补齐正交原语（`PAD`、`GATHER`、N-D `reshape`/`permute`/broadcast、带轴 `slice`、`grid_b/t/h/w()`、共享深度 1D 滤波），将 6 个专用算子（`SNAKE_BETA`、`ADALN_MODULATE`、`APPLY_ROPE`、`DEPTH_TO_SPACE_3D`、`LOGIT_SOFTCAP`、`SPATIAL_MERGE`）彻底替换为 `arch/blocks/*.oom` 纯 `.oom` 组合并通过 MLX 精度与速度校准（`kOpTypeCount` 从 72 降至 68）。
3. **`.oom` Schema 驱动 `io::WeightLoadHints`（消除 `model_io.cpp` 模型硬编码）**：
   - `extract_weight_load_hints` 直接从 `.oom` 声明与算子调用推导 `Conv3d`/`Conv1d`/`ConvTranspose1d`/共享深度滤波/`Rank1Flatten`/`Rank2FlattenND` 布局规则，彻底删除 `src/io/model_io.cpp` 中的 LTX-2.5 / MiniMax-H3 硬编码分支。
4. **`ServerModelPool` 原生承载可执行 `.oom` 管线（消除 `llmoo_server` / `openai_api` 模型硬编码）**：
   - 新增内建 [arch/pipelines/ltx2_5.oom](file:///Users/suremoon/workspace/llmoo/arch/pipelines/ltx2_5.oom) 与 [arch/pipelines/minimax_h3.oom](file:///Users/suremoon/workspace/llmoo/arch/pipelines/minimax_h3.oom)。
   - 删除 `DedicatedVideoServerConfig`、`DedicatedVideoRuntime`、`detect_dedicated_video_bundle` 及 `openai_api.cpp` 对 `Ltx25Pipeline`/`MiniMaxH3Pipeline` 的引用。
   - `ServerModelPool::load_model` 与 `/v1/videos/generations`、`/api/v1/video/{state,reset_tail,set_active_tail}` 现完全通过 `OomPipelineRunner` + `PipelineSnapshotStore` 通用驱动。新增任意视频/多模态模型只需在模型目录提供 `model.oom`（或向 `$LLMOO_ARCH` 放入可执行 `.oom`），**零 C++ 代码改动即可直接启动并上线服务**（已由 `tests/test_zero_cpp_video_service.cpp` 端到端 HTTP 验证）。
