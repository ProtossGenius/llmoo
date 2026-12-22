# `llmoo` 架构深度审查、`.oom` 强类型 DSL 与策略驱动 IR 优化设计文档

本文档是对 `llmoo` 当前代码库（以 `master` 分支 `015e2ce` 为基线，忽略 `llmoo_edit` / `editor` 目标）的系统性审查与重构设计方案。审查围绕两大核心维度展开：**（1）模型计算过程的描述方式是否存在冗余与歧义**；**（2）IR 图优化算法与后端实现是否存在针对测试样例的特例化硬编码与非最优实现**。同时给出 `.oom` DSL 语言、强类型符号形状推导、`oom-lsp` 语言服务器、物理墙（Roofline）优化方法论、多模态 HTTP 标准路由及 Colab >=24GB 批量评测方案的完整设计。

---

## 一、需求中的自相矛盾与非最优之处（及工程最优修正）

在进入代码重构之前，以下五处需求边界需要明确并采用更优的工程方案：

### 1. `.oom` 计算流函数类型若仅表达「数据类型 + 维数（Rank）」并非最优
- **问题**：如果 `.oom` 的类型系统只关心「是什么数据的几维数组」（例如 `f32[3]`），而不携带**符号化维度表达式**（如 `i32[B, L]`、`f32[B, L, a.n_vocab]`），会导致：
  1. 无法在编译期与 `oom-lsp` 编辑期静态拦截矩阵乘法 `linear` 输入/输出维度不匹配；
  2. 无法从计算流自动推导 `cache` 的 `feature_dim`（当前 `compile_ir` 不得不靠启发式猜维度）；
  3. 无法安全描述 Gemma 4 这类层间异构拓扑（SWA `head_dim=256` vs Global `head_dim=512`、前 15 层 `n_ff=6144` vs 后 20 层 `n_ff=12288`）。
- **最优修正**：采用**带符号化形状元组的强类型张量系统** `dtype[dim0, dim1, ...]`（支持整数常量、符号变量 `B`/`L`、架构配置引用 `a.n_embd` 及自动反推通配维 `_`）。在保持函数签名极简可读的前提下，中间变量全部由类型推导器自动推断精确形状与 dtype，同时为 `oom-lsp` 提供悬停形状提示、行内 inlay hints 和静态维度错误诊断。
- 同时，`fn arch(cfg: Config) -> Arch` 统一承载配置读取、权重声明（含 `optional`、`fallback` 共享词表、训练初始化 `init(...)`）与持久化 `cache` 声明，彻底消除当前 C++ 中 `ModelSpec` 与构图权重字符串重复声明的冗余。

### 2. 全量迁出 C++ 构图代码与单二进制部署便携性的张力
- **问题**：如果直接删除 `src/arch/*.cpp` 且要求运行时必须从磁盘读取 `.oom` 文件，任意工作目录下运行 `llmoo_server`、`bench_llmoo` 或 `ctest` 会因找不到脚本路径而失败。
- **最优修正**：彻底删除 `src/arch/*.cpp` 手写 C++ 构图代码，全部迁移至 `arch/*.oom`；同时通过 `cmake/embed_oom.py` 在构建期将标准库 `arch/*.oom` 自动嵌入生成注册表作为零外部依赖回退，并在运行期优先支持 `--oom <path>` 或模型目录 `<model_dir>/model.oom`、`arch/<arch>.oom` 热覆盖加载。

### 3. 文生图、变声器、语音转文字与「避免黑盒特例化算子」的平衡
- **技术澄清**：传统 ASR（Whisper）、变声器（RVC/VITS）和纯扩散文生图并不都内置自回归 LLM，不过 2025–2026 年的新架构已全面向 Transformer / Codec-LLM / DiT 融合。如果为每种模态引入黑盒宏算子，会重演当前 `qwen4.cpp` 把 90% 逻辑塞进 7 个专有宏算子导致其他 4 个后端全为空桩的架构退化。
- **最优修正**：仅在 IR 与 `.oom` 中扩展**正交、通用的基础张量原语**（`CONV1D`、`CROSS_ATTENTION`、`SPLIT`、`TRANSPOSE`、`MEAN_POOL`、`L2_NORM`），用 `.oom` 声明 `whisper.oom`（语音转文字）、`embedding.oom`（向量嵌入）、`codec_tts.oom`（TTS 与变声器声学建模）、`image_gen.oom`（DiT/AR 文生图）和 `qwen_vision.oom`（视觉编码器），搭配零重度依赖的 C++ WAV/Mel DSP 与 PNG 编解码模块，在 `llmoo_server` 挂载标准 OpenAI 兼容路由。

### 4. 免费网页版 Google Colab（`colab.research.google.com`）硬件边界与 25 天自动清理机制
- **硬件边界澄清（零付费原则）**：免费网页版 Google Colab（Free Tier，不花任何算力单元也不使用付费 GCP / Colab Enterprise）仅分配 **NVIDIA T4（15–16 GB VRAM，`sm_75`，320 GB/s GDDR6，原生支持 INT8 `dp4a` 与 FP16 TensorCore）**；网页版 Colab 上的 `>=24 GB` GPU（`L4 24GB`、`A100 40/80GB`）均属于付费 Colab Pro / Pay-As-You-Go 档位。
- **工程最优方案（严格零付费）**：
  1. **云端免费 GPU 评测**：严格仅使用免费网页版 Colab 的 **`T4 (16 GB VRAM)`**（通过官方 `google-colab-cli` 或可复现 `.ipynb`，单次批量运行所有 `<16 GB` 完整装入显存的主流模型并立即销毁会话，零空转）；同时对 Google Drive `/content/drive/MyDrive/llmoo_models_25d` 目录在启动时自动清理 `mtime > 25 天` 的缓存模型（Google Drive 原生不支持目录级 25 天 TTL，因此由脚本启动钩子自动维护）。
  2. **超大模型（>16 GB）零费用评测**：本机 Apple M5 Max 拥有 128 GiB 统一内存（约 107.5 GiB GPU 可用工作集、546 GB/s 物理墙），零费用直接在本地 GPU 显存中完整评测 `HY-MT1.5-7B-8bit`、`Qwen3.5-27B-6bit` 与 `Qwen4-35B-A3B-oQ8e-mtp`。

### 5. `oom-lsp-release` 二进制分支与 Neovim 本地配置保护
- `oom-lsp` 源码与测试保留在 `master`（直接复用 `llmoo` 的 C++20 `.oom` 词法/语法/类型推导内核，确保 LSP 与运行时零语义漂移）；编译产出的 macOS（`arm64` / `x86_64`）与 Linux（`x86_64` / `arm64`）可执行文件仅提交至独立分支 `oom-lsp-release`，不污染 `master` 仓库体积。
- 更新 `~/.config/nvim` 前先 `git stash -> git pull --rebase -> git stash pop`，无损保留本地既有修改。

---

## 二、现状代码深度审查（方向一：模型描述方式的冗余与歧义）

| 编号 | 位置 | 问题描述 | 导致的具体后果 | 重构方案 |
| :--- | :--- | :--- | :--- | :--- |
| D1 | `include/llmoo/ir/ops.hpp:23,31`；`src/arch/qwen2.cpp` vs `gemma4.cpp` | **`RESIDUAL_ADD` 与 `EW_ADD` 表达同一加法语义**：`qwen2.cpp` 用原地修改的 `residual_add(x)`，`gemma4.cpp` 与 `qwen_vision.cpp` 用纯 SSA 的 `ew_add(x)`。 | `src/ir/pass.cpp:145` 的 `FusedResidualNorm` 只匹配 `RESIDUAL_ADD`，**导致使用 `ew_add` 的 `gemma4` 完全错失 `FusedResidualNorm` 融合**！ | 在 `.oom` 中统一为单一 SSA 算子 `add(x)`；IR 层规范化为统一表示，在融合后 Liveness 阶段自动做原地物理缓冲合并（coalescing）。 |
| D2 | `include/llmoo/ir/graph.hpp`；`src/arch/*.cpp` | **4 种混杂的变量分配写法**：顶部预声明 `auto x = g.var("x")`、内联重复字符串 `g.var("k")`、自动 SSA `Slot q = ...`、手动 `g.temp_var()`。 | 字符串拼写错误无编译期检查；同一槽位在循环中维度变化依赖 `max_slot_dims` 兜底，掩盖真实维度错误。 | `.oom` 统一使用词法作用域 `let` / `let mut` 强类型变量绑定，彻底废除字符串槽位。 |
| D3 | `include/llmoo/ir/ops.hpp:118-124`；`graph.hpp:239` | **`OpNode` 多输出机制混乱且滥用权重字段**：同时存在 `out`、`out2`、`extra_outs`，`SLICE_QKV` 竟将 `v_slot` 塞进权重字段 `node.bias`、将 `k_slot` 塞进 `out2` 并再复制进 `extra_outs`。 | 语义污染（`bias` 本应是权重名），后端与校验逻辑分支复杂易错。 | `.oom` 使用元组解构 `let (q, k, v) = qkv >> split(3);`，`OpNode` 统一用 `out` + `extra_outs`，清除 `bias` 滥用。 |
| D4 | `include/llmoo/core/types.hpp:124-142` vs `src/arch/*.cpp` | **参数规格与计算图割裂**：训练需调用方另写 `ModelSpec`（`ParamDesc` 列表），推理构图又在 `src/arch/*.cpp` 硬编码一遍权重名字符串。 | 同一模型架构的权重清单维护两份，极易漂移。 | 在 `.oom` 的 `fn arch(cfg: Config) -> Arch` 中一次声明权重名、形状、类型与初始化方式，同时产出 `ModelIR` 与 `ModelSpec`。 |
| D5 | `include/llmoo/ir/ops.hpp:24-30`；`src/arch/qwen4.cpp` | **Qwen4 专有黑盒宏算子**：`HC_*`、`PLE_LAYER`、`GATED_DELTANET`、`QSA_ATTENTION`、`SPARSE_MOE` 以字符串前缀隐藏子权重名（如 `p + ".switch_mlp.gate_proj.weight"`）。 | 仅 MLX 后端实现，GGML/CUDA/ROCm/CPU 全部沦为空桩；其他 MoE 模型（Qwen3-MoE、DeepSeek、Llama-4）无法复用 `SPARSE_MOE`。 | 为通用新模型优先采用正交原语（`rmsnorm`、`rope_neox(rotary_factor=...)`、门控注意力、MLA、通用路由 MoE）；保留现有 Qwen4 高性能核的清晰 `.oom` 绑定接口。 |

---

## 三、现状代码深度审查（方向二：针对测试样例的定制化编码与非最优 IR/后端算法）

### 3.1 IR 编译器（`src/ir/pass.cpp`）中的特例化与策略缺陷
1. **死板的相邻下标 Peephole 而非 DAG 策略（`pass.cpp:67-160`）**：
   - `FusedQKV` 写死只认**恰好连续 3 个**共享输入 `LINEAR`；2 路共享输入（如 MLA 投影、无 SwiGLU 的双线性）或 4 路共享输入（GDN `qkv+z+b+a`、QSA `q+k+v+idx`）完全无法合并。MLX 后端被迫在 `mlx_backend.cpp:4451` 抛弃 `CompiledIR::exec_plan` 自己重写一遍融合循环！
   - `FusedGateUpSwiGLU` / `FusedGateUpGeGLU` 强制要求线性顺序 `[LINEAR(gate), LINEAR(up), SWIGLU(gate, up)]`（`s.in0 == g.out && s.in1 == u.out`）：只要模型先写 `up` 后写 `gate`，融合即静默失效。
   - `Hoisting`（`pass.cpp:200-252`）写死 `grouped < 3` 上限且用硬编码 Attention 算子作阻断，而非基于完整的 Def-Use 依赖分析。
   - `FusedRopeCache`（`pass.cpp:126`）只支持 `ROPE_NEOX + CACHE_APPEND`，漏掉 Gemma 4 SWA 28 层都在使用的 `ROPE_NEOX + CACHE_RING`。
   - `FusedResidualNorm`（`pass.cpp:145`）只认 `RESIDUAL_ADD`，漏掉 `EW_ADD`。
2. **Liveness 物理显存池在融合前图上运行（`pass.cpp:628-685`）**：
   - `build_fused_exec_plan` 已经融合消除了 `gate_tmp`、`up_tmp`、`rope_tmp` 等中间槽位，但第 6 步 Liveness 仍然遍历原始未融合的 `result.ir.ops`，导致**被融合消除的中间张量依然分配了真实显存缓冲**！
3. **硬编码权重回退与脆弱维度猜测**：
   - `pass.cpp:12-27` 硬编码 `"output.weight"` 回退到 `"token_embd.weight"`。
   - `pass.cpp:360` 用 `(d / sh.n_head) >= 32` 猜测 `ROPE_NEOX` 输入究竟是 Q 还是 K；在 `n_head=8, n_head_kv=4, head_dim=64` 等完全合法的 GQA 配置下会误判 `head_dim=32`。

### 3.2 架构与核心类型中的测试样例硬编码
1. **`src/arch/gemma4.cpp:24-29, 54, 79`**：
   - 写死默认 `n_layer=35, n_head=8, n_kv=1`、写死 `shared_kv_layers = (n_layer >= 35 && has_ple) ? 20 : 0`（仅对 Gemma 4 E2B 正确，对 E4B/12B/31B 全错！）、写死 SWA 窗口 `512` 和 `head_dim=256/512`。正确做法是完全数据驱动：检测 `!exists(blk[l].attn_k)` 判定跨层 KV 复用，读取 `sliding_window` 与 `attn_q_norm` 权重维。
2. **`include/llmoo/core/types.hpp:44-57, 353-355`**：
   - `normalize_gguf_config` 对所有缺失键强行写入 Qwen2.5 专属值：`rope_base = 1000000.0f`、`bos_id = 151643`、`eos_id = 151645`（Llama/Mistral 缺省 `rope_base` 应为 `10000.0f`，且 32K 词表模型写入 `151643` 完全非法）。
   - `dtype_size_bytes` 对 `Q8_0`、`Q4_0`、`Q4_K`、`Q6_K`、`IQ4_XS` 全部返回 `1` 字节/元素，导致 `Q4_0`（`0.5625 B/elem`）的显存与物理墙带宽估算误差高达近 2 倍！

### 3.3 后端、推理封装与 HTTP 服务中的硬编码与缺陷
1. **`src/backend/mlx/mlx_backend.cpp`**：
   - `run_llm_plan_range`（`5859-5995`）完全忽略 `CompiledIR::op_shapes` 与 `CompiledIR::exec_plan`：`ROPE_NEOX` 忽略每层 `rope_base`/`head_dim`，`GQA_ATTENTION` 强行 `reshape` 回 `cfg["n_embd"]`（在 `n_head * head_dim != n_embd` 的 Qwen3/Gemma4 上直接崩溃），且 `GEGLU`/`LAYER_NORM`/`SLICE_QKV`/`SPATIAL_MERGE`/`BIDIR_ATTENTION`/`LOGIT_SOFTCAP`/`EW_MUL`/`EW_ADD`/`SCALE`/`SLICE` 全部未在热路径 `switch` 中处理。
   - 多处 Qwen4 魔数：`hc_cfg == 4 && n_embd == 2048`（4700 行）、`inter == 512`（5384 行）、`!ple_tables_.empty() && st.layer_idx == 4`（5976 行）。
2. **`src/backend/ggml/ggml_backend.cpp`**：
   - 未覆写 `capabilities()`，向编译器谎报支持全部 31 个算子；
   - `op_SLICE_QKV`、`op_SPATIAL_MERGE`、`op_BIDIR_ATTENTION`（817-819 行）直接写成 `c.slots[node.out] = c.slots[node.in0]`，运行时静默输出错误数值！
   - `op_RMS_NORM` 忽略 `node.attr.add_one_weight`。
3. **`src/backend/cpu/cpu_backend.cpp`**：
   - 未覆写 `capabilities()`，`execute()` 调用空实现后直接 `return false`，无法充当全架构数值参考后端。
4. **`src/backend/cuda/cuda_backend.cu`**：
   - 2681 行 `RESIDUAL_ADD` 写死 `L * cfg_.get_int("n_embd", 0)` 而非 `sh.out_dim`；
   - 2701 行 `run_activation_op` 用 MNIST 隐层魔数 `dim = 128` 兜底；
   - 1084 行 `execute_shared_prefix_batch` 用 `node.weight.find('v') != npos` 区分 K/V 缓存（缓存命名为 `kv_key` 即写错缓冲区！）；
   - 仅支持 `Q8_0/F16/BF16/F32`，缺少 24GB 显存跑 7B–32B 主流模型必需的 `Q4_0/Q4_K/Q6_K` 核；
   - Decode GQA Attention 仅启动 `grid = n_head` 个 block（在 58-SM 的 L4 上 `Qwen2.5-0.5B` 仅占 14/58 = 24% SM！），且缺少 `LINEAR + Residual` 尾融合与 `GateUpSwiGLU/GeGLU -> Q8_1` 直出融合。
5. **`src/model/model.cpp` & `src/model/tokenizer.cpp` & `src/server/openai_api.cpp`**：
   - `Model::generate`（532 行）在 `temperature_ > 0` 分支仍调用 `sample_greedy`；
   - `ByteBpeTokenizer` 仅支持 GGUF 词表与 `tiktoken.model`，缺少 HuggingFace `tokenizer.json` 解析（导致本机已有模型 `HY-MT1.5-7B-8bit` 和 `Qwen3.5-27B-6bit` 无法加载）；
   - `openai_api.cpp` 对所有模型硬编码 Qwen ChatML `<|im_start|>` 模板，导致 Gemma/Llama/Mistral/DeepSeek 对话失效。

---

## 四、`.oom` 强类型 DSL 语言规范（双函数结构 + 自动类型与形状推导）

### 4.1 设计目标
- **单一事实来源**：`.oom` 同时描述架构元信息（权重、形状、初始化、缓存）与计算流（数据流 `>>` 管道），彻底替代 C++ `src/arch/*.cpp` 与手写 `ModelSpec`。
- **强静态类型 + 自动推导**：
  - 顶层 `fn forward` 显式声明输入与输出的多维张量类型（`dtype[dim0, dim1, ...]`）；
  - 函数体内所有 `let` 绑定均自动推导其精确 `dtype` 与符号形状，也可显式加类型标注做断言校验；
  - 相同词法/语法/类型推导引擎同时服务于 `llmoo` 运行时编译器与 `oom-lsp` 语言服务器。

### 4.2 语法骨架（EBNF 摘要）
```ebnf
module       := arch_attr? fn_arch fn_forward
arch_attr    := '@arch' '(' string (',' string)* ')'

fn_arch      := 'fn' 'arch' '(' ident ':' 'Config' ')' '->' 'Arch' '{' arch_stmt* '}'
arch_stmt    := let_stmt
              | 'weight' ident '(' expr ')' ':' tensor_type weight_mod* ';'
              | 'cache' ident ':' cache_mode '<' dtype '>' '[' expr ',' dim_expr ']' ';'
              | 'layer' ident '[' expr ']' '(' expr ')' '{' layer_member* '}'
layer_member := 'weight' ident '(' expr ')' ':' tensor_type weight_mod* ';'
              | 'prefix' ident '(' expr ')' ';'
weight_mod   := 'optional' | 'fallback' '(' ident ')' | 'init' '(' ident ')' | 'frozen'

fn_forward   := 'fn' 'forward' '(' param_list ')' '->' tensor_type '{' fwd_stmt* '}'
param_list   := ident ':' 'Arch' (',' ident ':' tensor_type)*
fwd_stmt     := 'let' 'mut'? ident (':' tensor_type)? '=' pipe_expr ';'
              | 'let' '(' ident (',' ident)+ ')' '=' pipe_expr ';'
              | ident '=' pipe_expr ';'
              | 'for' ident 'in' expr '..' expr '{' fwd_stmt* '}'
              | 'if' expr '{' fwd_stmt* '}' ('else' ('if' expr '{' fwd_stmt* '}' | '{' fwd_stmt* '}'))?
              | 'return' pipe_expr ';'

pipe_expr    := primary ('>>' op_call)*
tensor_type  := dtype '[' dim_expr (',' dim_expr)* ']'
dtype        := 'f32' | 'f16' | 'bf16' | 'i32' | 'i64' | 'q8_0' | 'q4_0' | 'q4_k' | 'q6_k'
cache_mode   := 'Append' | 'Ring' | 'Set'
```

### 4.3 强类型与符号形状推导规则
| 算子调用 | 输入类型约束 | 推导输出类型 |
| :--- | :--- | :--- |
| `embedding(w)` | `i32[B, L]`, `w: T[D, V]` | `f32[B, L, D]` |
| `linear(w, b?)` | `T[.., In]`, `w: W[In, Out]`, `b?: W[Out]` | `f32[.., Out]`（校验 `In` 一致） |
| `rmsnorm(w?, ...)` / `layernorm(w, b?, ...)` | `T[.., D]` | `T[.., D]` |
| `rope_neox(freqs?, n_head=..., head_dim=...)` | `T[B, L, D]` | `T[B, L, D]` |
| `cache_append(c)` / `cache_ring(c)` / `cache_set(c)` | `T[B, L, D]`, `c: Mode<C>[Len, CDim]` | `T[B, L_cache, D]`（将 `CDim` 与 `D` 统一） |
| `gqa_attention(k, v, ...)` / `bidir_attention` / `cross_attention` | `Q: T[B, L, QDim]`, `K,V: T[B, Lk, KVDim]` | `T[B, L, QDim]` |
| `swiglu(gate)` / `geglu(gate)` / `add(other)` / `mul(other)` | `T[..S]`, `other: T[..S]` | `T[..S]`（校验同秩同维） |
| `relu()` / `gelu()` / `silu()` / `scale(s)` / `logit_softcap(c)` / `l2_norm()` | `T[..S]` | `T[..S]` |
| `slice(off, len)` | `T[.., D]` | `T[.., len]`（静态校验 `off >= 0 && len > 0`） |
| `split(N)` | `T[.., D]` | `(T[.., D/N], ..., T[.., D/N])` |
| `spatial_merge()` | `T[B, L, D]` | `T[B, L/4, D*4]` |
| `conv1d(w, b?, stride=S, ...)` | `T[B, L, Cin]`, `w: W[Cin, K, Cout]` | `T[B, L_out, Cout]` |
| `mean_pool()` | `T[B, L, D]` | `T[B, D]` |

---

## 五、策略驱动的多阶段 IR 编译优化管线（`src/ir/pass.cpp`）

彻底取代当前线性下标 Peephole，改为 6 个正交编译 Pass：

1. **Pass 1 — 规范化与代数简化（Canonicalization & DCE）**：
   - 基于声明式 `OpTraits` 元数据表（`is_commutative`、`is_elementwise`、`is_cross_token`、`is_stateful_cache`、`supports_inplace_in0`）；
   - 统一 `RESIDUAL_ADD` 与 `EW_ADD` 语义；消除恒等 `SCALE(1.0)`；自动裁剪条件分支未写入的可选 `cached_var`（保留未声明缓存的强报错）。
2. **Pass 2 — 精确静态形状推导与字节核算**：
   - 消费 `.oom` 提供的精确形状与 `OpAttr`，摒弃脆弱的 `(d / n_head) >= 32` 启发式；
   - 使用精确块公式 `dtype_nbytes(dt, numel)` 核算缓存与活跃权重字节数。
3. **Pass 3 — DAG Def-Use 同源线性投影提升（General N-Way Hoisting）**：
   - 构建完整槽位 Def-Use 依赖，将共享同一输入槽位且彼此无数据依赖的任意 $N \ge 2$ 个独立 `LINEAR`（2 路/3 路/4 路均适用）安全聚拢，取消 `grouped < 3` 限制。
4. **Pass 4 — 反向活跃性与 Prefill 末 Token 切片分析**：
   - 直接查询 `OpTraits::is_cross_token` 确定切片边界并计算 `slice_live_slots`。
5. **Pass 5 — 能力与量化感知融合策略（`TargetCapabilities` + `FusionPolicy`）**：
   - **任意 $N \ge 2$ 路 `FusedParallelLinear`**（兼容 3 路 `FusedQKV` 高速核）；
   - **顺序无关的 `FusedGateUpSwiGLU` / `FusedGateUpGeGLU`**（`gate`/`up` 任意书写顺序均自动融合，显式记录 `gate_op_idx`/`up_op_idx`）；
   - **`FusedRopeCache`** 同时覆盖 `CACHE_APPEND` 与 `CACHE_RING`；
   - **`FusedResidualNorm`** 同时覆盖 `EW_ADD` 与 `RESIDUAL_ADD` 后接 `RMS_NORM`（含 `add_one_weight`）；
   - **`FusedLinearResidual`** 将 `LINEAR` 后接单消费者残差加法合并进 GEMV/GEMM 尾融合（epilogue）。
6. **Pass 6 — 融合后 Liveness 区间着色与原地残差缓冲合并**：
   - 在 `compiled.exec_plan` 粒度上计算活跃区间，彻底避免为已被融合消除的中间变量分配显存；
   - 当 `EW_ADD(x, branch) -> x_next` 中 `x` 的生命周期在当前步结束时，自动将 `x_next` 合并到 `x` 的物理缓冲池，实现纯 SSA 代码的零拷贝原地残差更新。

---

## 六、物理墙（Roofline）建模、多架构评测与多模态 HTTP 路由规划

### 6.1 物理墙理论公式（`include/llmoo/core/roofline.hpp`）
给定目标设备硬件指标（持续显存带宽 $B_{\text{sust}}$ GB/s、峰值矩阵算力 $P_{\text{compute}}$ TFLOP/s / TOP/s）与模型精确流量统计：
- **单 Token Decode 带宽墙**：
  $$T_{\text{decode\_wall}} = \frac{B_{\text{sust}}}{\text{ActiveWeightBytes}(t) + \text{StateRWBytes} + \text{KVReadBytes}(n_{\text{past}})}$$
  其中对 Sparse MoE 模型按实际路由比例 $\frac{K_{\text{top}}}{E} + \text{SharedExpert}$ 精确统计活跃字节。
- **Prefill 吞吐屋顶线（Roofline）**：
  $$T_{\text{prefill\_wall}}(L) = \min\!\left(\frac{P_{\text{compute}}}{\text{FLOPs/tok}},\; \frac{L \cdot B_{\text{sust}}}{\text{ActiveWeightBytes} + L \cdot \text{ActKVBytes}}\right)$$
- 每次 `bench_llmoo` 均同步输出理论极限与实际达成率（`DECODE_WALL_PCT`、`PREFILL_WALL_PCT`），以物理墙为唯一优化坐标。

### 6.2 目标支持架构（含近一年典型模型与多模态模型）
- **文本与混合 LLM（`.oom`）**：`qwen2.oom`、`qwen3.oom`、`qwen3_5.oom`（本地 27B-6bit 实测）、`hunyuan.oom`（本地 HY-MT1.5-7B-8bit 实测）、`qwen4.oom`（本地 35B-A3B-8bit+MTP 实测）、`gemma4.oom`、`llama.oom`（Llama 3.2/4 + Mistral）、`deepseek_mla.oom`（MLA + MoE）。
- **多模态与非纯文本模型（`.oom` + 标准 OpenAI HTTP 路由）**：
  - `whisper.oom` -> `POST /v1/audio/transcriptions`（语音转文字，支持 WAV multipart/base64）
  - `codec_tts.oom` -> `POST /v1/audio/speech`（TTS）与 `POST /v1/audio/voice_conversion`（变声器，输出标准 WAV）
  - `image_gen.oom` -> `POST /v1/images/generations`（文生图，输出标准 base64 PNG）
  - `embedding.oom` -> `POST /v1/embeddings`
  - `qwen_vision.oom` + 动态模型族 Chat Template -> `POST /v1/chat/completions` & `POST /v1/responses`（多模态 `image_url` / `input_audio`）

### 6.3 免费网页版 Colab（T4 16GB）单次批量验证与 Google Drive 25 天自动清理缓存
- 本地完成所有 CUDA `Q4_0`/`Q4_K`/`Q6_K` `dp4a`（`sm_75` T4 原生加速）核、Split-K FlashDecoding 核（打满 T4 全部 40 个 SM）及尾融合核开发与本地三后端单测后，**严格零付费**仅使用免费网页版 Colab **NVIDIA T4（16 GB VRAM，320 GB/s 物理墙）** 一次性批量跑完所有可完整装入 T4 显存的近一年主流模型（`Qwen2.5-0.5B-Q8_0`、`Llama-3.2-3B-Q8_0`、`Gemma-3-4B/Gemma-4-E2B`、`Qwen3-8B-Q4_K_M`、`DeepSeek-R1-Distill-Qwen-7B-Q4_K_M`）物理墙评测并立即释放会话；模型统一缓存在 Google Drive `/content/drive/MyDrive/llmoo_models_25d`（启动自动清理 `mtime > 25 天` 文件）。
