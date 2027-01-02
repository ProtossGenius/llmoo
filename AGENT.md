# AGENT.md — `llmoo` Developer & Agent Guide

This document is the engineering guide for developers and AI agents working on `llmoo`. It explains the compiler-inspired IR pipeline, all registered operators, the declarative `cached_var` system, how to onboard a new model architecture or operator, and backend-specific performance/correctness rules.

---

## 0. Mandatory Engineering Governance Rules (工程铁律)

These two governance rules are **permanent and non-negotiable** for every developer and AI agent working on `llmoo`:

1. **Zero Performance Regression Rule (任何优化都不能够造成其他的性能回退)**:
   - Every optimization, refactor, or feature change MUST be quantitatively benchmarked **before and after** across all affected models and metrics: **Prefill tok/s**, **Decode tok/s**, **Model Load / Startup time**, and **Peak Memory / VRAM / KV footprint**.
   - Any change that improves one phase or metric while regressing another (e.g., speeding up Decode while regressing Prefill, or adding abstraction overhead to hot loops) MUST be **rejected, redesigned with phase-specific dispatch, or rolled back immediately**.
   - Never ship or merge an unverified performance change.

2. **Feasibility & Optimality First Rule (一切需求先思考是否可行、是否最优解，非最优解必先与用户讨论)**:
   - Before writing code for any requirement or optimization, first analyze **physical/hardware feasibility** (Roofline memory-bandwidth & compute walls, memory/VRAM capacity, C/C++ ABI boundaries, cross-platform toolchain constraints) and **algorithmic / architectural optimality**.
   - If a requested approach is physically infeasible, violates the Roofline/hardware model, introduces avoidable complexity/regression, or is **not the optimal solution**, STOP and present the quantitative trade-offs and optimal alternative to the user for discussion **before implementing**.

### 0.1 Six Universal Non-Hardcoded Prefill & Decode Optimization Strategies

Distilled from first-principles hardware profiling across Apple Silicon (`M5 Max` Metal/NAX), discrete GPUs (`GTX 1060 sm_61`, `Tesla T4 sm_75`, `sm_80+`), and x86/ARM CPUs (`AVX2`/`NEON`), every backend optimization MUST derive from **runtime hardware parameters & IR graph topology** — never hardcoded model names, layer counts, or fixed dimensions:

1. **Phase-Bifurcated Arithmetic-Intensity Crossover Dispatch**:
   - Compute the hardware ridge point (`M* = peak_flops / peak_bw`) and active batch/sequence length `M` to separate memory-bound Decode (`M = 1`, specialized coalesced GEMV) from compute-bound Prefill (`M > 1`, tiled GEMM / zero-dequant `__dp4a` MMQ vs L2-bounded FP16/INT8 TensorCore or Metal NAX 8-SG GEMM), avoiding cross-phase regressions.
2. **Cache-Hierarchy-Parameterized Tiling**:
   - Size weight/activation tiles directly from queried cache geometry — CPU `L1d`/`L2` micro-tiles, GPU shared memory / threadgroup SRAM (bank-conflict-free padded tiles), and `~55% L2CacheSize` L2-resident dequant/TensorCore chunks — rather than static magic tile sizes.
3. **Compute-Unit Wave Occupancy Adaptation & Dynamic Split-K / Split-KV**:
   - Scale grid/threadgroup launch geometry and Split-K / Split-KV partitions from queried `compute_units` (`sm_count` / GPU cores / physical CPU cores) with OS headroom caps so small-`N` projections and long-context GQA decode saturate wave occupancy without thrashing or oversubscription.
4. **IR-Topology Multi-Projection & Terminal-Head Epilogue Fusion**:
   - Match structural IR patterns generically across any `.oom` architecture — `FusedQKV`, `FusedGateUpAct` (SwiGLU/GeGLU), `FusedResidualNorm` (with direct fused Q8/F16 emission), `FusedLinearResidual`, `FusedOutputHeadArgmax`, and `prefill_last_token_slice_op` — eliminating redundant global memory round-trips and unused prefill head compute.
5. **Zero-Inflation Native Quantization & Once-Per-Slot Integer `Q8` Activation Dot-Products**:
   - Keep model weights in their native GGUF quantization (`Q4_0`/`Q5_0`/`Q4_K`/`Q6_K`/`Q8_0`) with zero `Q5_0 -> F16` VRAM inflation; quantize shared input slots to `Q8_1` **once per slot** for reuse across sibling projections (Q/K/V, Gate/Up) using native integer SIMD/matrix dot-products (`__dp4a`, AVX2 `maddubs`, NEON `sdot`, Metal NAX).
6. **Whole-Step Graph / Single-Encoder Execution with Exponential Ramp + Closed-Loop `BottleneckDiagnostic` Reverse Iteration**:
   - Amortize host dispatch overhead via whole-step execution (`CUDA Graph`, single-encoder `LlmooFastPrefill`/`LlmooFastDecode` with exponential multi-step ramp, and micro-spin `CpuActiveComputeGuard`), and continuously close the gap to the physical Roofline wall using `-Opt=hot` + `BottleneckDiagnostic` (`[Roofline Gap & Unresolvable-by-Schedule Bottlenecks]`) to separate schedule-tunable gaps from kernel/ABI bottlenecks requiring targeted codegen work.

---

## 1. Architecture Overview

`llmoo` separates **model definition**, **IR analysis/compilation**, and **backend execution** into four clean layers:

```text
  arch/*.oom (Strongly-typed .oom DSL: fn arch + fn forward + optional fn train(a: Arch, cfg: Config) -> TrainSpec)
       ├─ Built-in scripts embedded at build time via cmake/embed_oom.py
       └─ Runtime override via --oom <script.oom> or <model_dir>/model.oom
                │
                ▼
         llmoo::oom (lexer -> parser -> symbolic shape typechecker -> IR / ParamSpec / TrainSpec compiler + OomLspSession)
                │
                ▼
         llmoo::ModelIR  (ops + OpAttr + extra_outs + cached_vars)
                │
                ▼
     src/ir/pass.cpp: compile_ir(...)   [Strategy-Driven 6-Pass IR Optimizer]
       ├─ Pass 1: Canonicalization (OpTraits, identity SCALE(1.0) DCE, EW_ADD/RESIDUAL_ADD & capability lowering)
       ├─ Pass 2: DAG Def-Use uncapped N-way same-input LINEAR hoisting (N >= 2)
       ├─ Pass 3: Deterministic per-op static shape propagation (op_shapes) & exact dtype_nbytes cache accounting
       ├─ Pass 4: OpTraits-driven prefill_last_token_slice_op backward liveness analysis
       ├─ Pass 5: Capability/quant-aware fusion (FusedQKV, FusedParallelLinear, order-independent FusedGateUp*,
       │          FusedRopeCache [Append+Ring], FusedResidualNorm [EW_ADD+RESIDUAL_ADD], FusedLinearResidual)
       └─ Pass 6: Post-fusion Liveness interval coloring over exec_plan + in-place EW_ADD coalescing
                  + Sparse per-cache layer compaction (4x-6x Global KV savings on 3:1/5:1 hybrid SWA models)
                │
                ▼
        llmoo::CompiledIR
                │
                ▼
     Backend (WGPU [default] | MLX | TPU [PJRT/StableHLO] | CUDA | ROCm | CPU)
       ├─ Unified Model I/O (llmoo::io): zero-ggml GGUF, Safetensors, Llama2C (.bin + tokenizer.bin), LlmooNative (.llmoo)
       ├─ WGPU: cross-platform WebGPU (Native wgpu-native Metal/Vulkan/DX12 + Browser WASM) with 53 shared WGSL compute shaders & full GPU training
       ├─ TPU: OpenXLA PJRT C API (dlopen("libtpu.so")) + whole-graph StableHLO MLIR emitter
       ├─ CUDA / ROCm: zero-guess op_shapes execution + Liveness phys_bufs_ + GPU Graph Decode + native Q4_0/Q4_K/Q6_K/Q8_0
       └─ llmoo_server Multi-Model Pool: zero-cost cross-process reuse, 900s (15-min) idle TTL cache, HTML dashboard & Model auto-proxy
```

> **Note for `.oom` DSL authoring & training**: See [`OOM-AGENT.md`](OOM-AGENT.md) for the complete `.oom` language reference (persistent `@use("...")` + `--apply-use`, `fn arch`, `fn forward`, infix tensor arithmetic, 27 mainstream ops, 8 `arch/blocks/*.oom` custom blocks, optional `fn train`, diagnostic codes `E001`–`E057`/`W001`–`W002`, `DatasetLoaderRegistry`, `OomLspSession`, and the [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim) Neovim plugin).

### Key Directories & Files

| Path | Responsibility |
| :--- | :--- |
| `include/llmoo/core/types.hpp` | `DType` (exact `dtype_nbytes`), `TensorShape`, `ModelConfig`, `VocabData`, `TrainConfig`, `TrainMetrics` |
| `include/llmoo/core/roofline.hpp` & `src/core/roofline.cpp` | `HardwareSpec`, `ModelTrafficStats`, `compute_physical_wall(...)` Roofline calculator |
| `include/llmoo/core/json.hpp` | Zero-dependency JSON parser (`JsonValue`) for HF/oMLX `config.json` & `tokenizer.json` |
| `include/llmoo/ir/ops.hpp` | **Single source of truth** X-Macro `LLMOO_OP_LIST(X)`, `OpAttr`, `OpNode`, `CacheMode`, `dispatch_op` |
| `include/llmoo/ir/graph.hpp` | `GraphBuilder`, `Slot`, `CachedVar`, unified `operator>>` pipeline DSL & auto-SSA `PendingOp::operator Slot()` |
| `include/llmoo/ir/pass.hpp` & `src/ir/pass.cpp` | `compile_ir(...)`: `op_shapes` static validation, cache resolution, Liveness buffer aliasing, fusion `exec_plan` |
| `include/llmoo/ir/shared_prefix.hpp` & `src/ir/shared_prefix.cpp` | `compile_shared_prefix_ir(...)`: automatic IR-to-IR 2-phase shared-prefix + `CASCADE_GQA_ATTENTION` graph pass |
| `include/llmoo/server/{openai_api,model_pool,remote_client}.hpp` & `src/server/*` | Multi-model zero-cost pool (`ServerModelPool`, 900s idle TTL sweeper, dead-PID lease reaping), transparent `RemoteModelClient` auto-proxy (`~/.llmoo/server.json` / `$LLMOO_SERVER_URL`), self-contained HTML Control Dashboard (`admin_dashboard_html.hpp`), OpenAI multimodal & `/api/v1/*` routes |
| `apps/llmoo_cli.cpp` (`llmoo`) & `apps/llmoo_server.cpp` | Unified `llmoo` CLI (direct `#!llmoo` / `#!/usr/bin/env llmoo` shebang execution, `@use` auto model loading, stdin piping/redirection, `server`/`status`/`load`/`unload`/`train`/`bench`/`inspect`) & multi-model daemon |
| `scripts/llmoo-installer.sh`, `scripts/package_releases.sh`, `.github/workflows/release.yml` | macOS & Linux installer/updater/uninstaller (auto hardware detection, custom `LLMOO_ARCH`, model-preserving cleanup) and per-backend release packager |
| `include/llmoo/io/model_io.hpp` & `src/io/model_io.cpp` | Zero-ggml multi-format file & in-memory model I/O: **GGUF** v2/v3 (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q4_K/Q6_K/IQ4_XS), **Safetensors** (HF name norm + PyTorch shape order + `__metadata__`), **Llama2C** (v0 legacy + `ak42` v1/v2 + `tokenizer.bin` SPM BPE), and **LlmooNative** (`LLMOO001`, 64B aligned) |
| `include/llmoo/data/dataset_registry.hpp` & `src/data/dataset_registry.cpp` | Plugin `DatasetLoaderRegistry` with VFS-friendly `FileReadProvider` (`idx`, `token_bin`, `text_tokens`, `csv`, `jsonl`, custom plugin loaders) and `format_train_log_line(...)` |
| `include/llmoo/oom/*` & `src/oom/*` | Strongly-typed `.oom` DSL frontend (`llmoo_oom`: lexer, parser, symbolic shape typechecker, IR / `ParamSpec` / `CompiledTrainSpec` compiler, human-readable diagnostics, and reusable in-memory `OomLspSession` with VFS `import` overlay) |
| `tools/oom_lsp/oom_lsp.cpp` | Standalone C++20 LSP 3.17 stdio wrapper over `OomLspSession` (`oom-lsp`, zero backend dependency); reusable directly inside upcoming `web/` Web Studio WASM Monaco integration |
| `OOM-AGENT.md` | Complete `.oom` language & training DSL guide (`fn arch`, `fn forward`, `fn train`, diagnostic codes, plugin dataset loaders, `OomLspSession`) |
| `arch/**/*.oom` & `cmake/embed_oom.py` | Built-in normal `.oom` architectures (`arch/*.oom`), **12 reusable custom blocks** (`arch/blocks/{swiglu_ffn,rmsnorm_block,layernorm_block,swiglu_act,dyt_norm,adaln_zero,sdpa_attention,convnext_block,snake_beta1d,adaln_modulate,apply_rope,depth_to_space_3d}.oom`), and **executable multi-file pipelines** (`arch/pipelines/{ltx2_5,minimax_h3}.oom`), embedded into `llmoo_oom` at build time and hot-overridable via `--oom` / `<bundle>/model.oom` / `$LLMOO_ARCH` |
| `web/assets/` | Compact demo assets for native tests and upcoming `web/` Web Studio (`llama2c/{stories260K.bin,tokenizer.bin,tinystories_sample.txt}` and balanced real IDX `mnist_subset/`) |
| `include/llmoo/media/*` & `src/media/*` | Zero-dependency WAV PCM16/float32 + 80-bin Log-Mel + TTS/Voice-Conversion DSP (`audio_dsp`) and RFC-compliant PNG + Base64 I/O (`image_io`) |
| `include/llmoo/server/openai_api.hpp` & `src/server/openai_api.cpp` | OpenAI-compatible HTTP/SSE (`/v1/responses`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/audio/{transcriptions,speech,voice_conversion}`, `/v1/images/generations`, `/v1/shared_prefix/*`) |
| `include/llmoo/ir/registry.hpp` | `ArchRegistry` backed by `.oom` scripts (`register_oom_arch`, `register_oom_file`, `extract_param_specs`) |
| `include/llmoo/backend/backend.hpp` | Abstract `Backend` interface (`load_parsed_model`, `load_gguf`, `init_empty`, `init_caches`, `execute`, `decode_greedy_steps`, `train_step`, `train_step_tokens`, `train_step_mse`, `export_weights_f32`, `save_gguf`, MTP hooks) |
| `include/llmoo/model/model.hpp` & `src/model/model.cpp` | High-level `Model` facade (file + zero-POSIX in-memory `init_from_memory` / `save` / `save_to_memory` across GGUF/Safetensors/Llama2C/LlmooNative, encode/decode, generation, training) |
| `include/llmoo/model/tokenizer.hpp` & `src/model/tokenizer.cpp` | GPT-2/SPM BPE (GGUF) + Llama2C `tokenizer.bin` SPM score-BPE + Tiktoken BPE (Qwen4) + HuggingFace `tokenizer.json` (HY-MT1.5 / Qwen3.5 / Llama 3+) |
| `include/llmoo/server/chat_template.hpp` & `src/server/chat_template.cpp` | Dynamic model-family chat prompt formatter (Qwen/ChatML, Muse-Glimmer ATEM, Gemma 3/4, Llama 3/4, Mistral, DeepSeek, HunYuan) |
| `src/backend/wgpu/*` | **Default** cross-platform WebGPU backend (`wgpu_hal.hpp`, `wgpu_hal_native.cpp` via `wgpu-native` Metal/Vulkan/DX12, `wgpu_hal_wasm.cpp` via Browser WebGPU `EM_ASYNC_JS`, `wgpu_shaders.hpp` 53 shared WGSL 1.0 shaders, `wgpu_backend.{hpp,cpp}` with dequant-in-shader & full GPU training including Causal LM backprop + AdamW/SGD) |
| `src/backend/cuda/cuda_backend.cu` & `cuda_kernels.cuh` | Native CUDA backend (`sm_61` DP4A / `sm_80+` INT8 TensorCore / coalesced 8-lane/SB `Q4_0`/`Q4_K`/`Q6_K` / Split-K FlashDecoding / CUDA Graph / Liveness `phys_bufs_` + per-step fused-temp scratch pooling / `LLMOOCUDAKV1` prefix KV cache / `cudaHostAllocMapped` zero-copy pinned-host oversubscription) |
| `src/backend/rocm/rocm_backend.hip` & `rocm_kernels.cuh` | Native ROCm/HIP backend (RDNA3 `gfx1100` Wave32 coalesced 8-lane/SB `dp4a_i8` `Q4_0`/`Q4_K`/`Q6_K`/`Q8_0` / `HIP_R_16F` WMMA Prefill / Split-K FlashDecoding / HIP Graph / per-step scratch pooling / 29 universal ops) |
| `src/backend/mlx/mlx_backend.cpp` | Apple Silicon MLX C++ backend (Metal 4 NAX, fused Metal microkernels, Qwen4 MTP, `async_eval` pipeline) |
| `src/backend/mlx/qwen4_ple.hpp` | Qwen4 128-shard N-gram PLE lookup engine (RAM mode & parallel `pread` SSD offload mode + O(1) MTP history rollback) |
| `src/backend/cpu/cpu_backend.cpp` | Zero-dependency pure C++20 CPU backend (debugging & lightweight training) |

---

## 2. Complete IR Operator Reference (`LLMOO_OP_LIST`)

All operators are registered via `LLMOO_OP_LIST(X)` in `include/llmoo/ir/ops.hpp`. Because `dispatch_op` expands `handler.op_##NAME(node, ctx)`, **every backend is compile-time forced to implement every operator**.

### 2.1 Core & Transformer Operators

| OpType | GraphBuilder DSL | Inputs -> Output | Weight / Cache Fields | Backends (`WGPU` / `MLX` / `CPU`) |
| :--- | :--- | :--- | :--- | :---: |
| `EMBEDDING` | `g.tokens >> embedding(w) >> x` | `in0`: token IDs -> `out`: `[1, L, D]` | `weight` | Full / Full / Full |
| `RMS_NORM` | `x >> rmsnorm(w) >> y` | `in0` -> `out` | `weight` (1D `[D]`) | Full / Full / Full |
| `LINEAR` | `x >> linear(w, b="") >> y` | `in0` -> `out` | `weight`, optional `bias` | Full / Full / Full |
| `ROPE_NEOX` | `q >> rope_neox(interleaved=false) >> q` | `in0` -> `out` (NeoX half-split or `interleaved=true` adjacent-pair RoPE) | uses `cfg.rope_base`, `head_dim`, `rope_dim`, `rope_interleaved` | Full / Full / Full |
| `CACHE_APPEND` | `k >> cache_append(c) >> k_all` | `in0` -> `out` (returns `[0..n_past+L)`) | `weight = c.name` (`CacheMode::Append`) | Full / Full / Full |
| `CACHE_RING` | `x >> cache_ring(c) >> buf` | `in0` -> `out` (fixed circular buffer) | `weight = c.name` (`CacheMode::Ring`) | Full / Full / Full |
| `CACHE_SET` | `x >> cache_set(c) >> st` | `in0` -> `out` (overwrite latest state) | `weight = c.name` (`CacheMode::Set`) | Full / Full / Full |
| `GQA_ATTENTION` | `q >> gqa_attention(k, v) >> o` | `in0=Q, in1=K, in2=V` -> `out` | causal FlashAttention / SDPA | Full / Full / Full |
| `SWIGLU` | `up >> swiglu(gate) >> h` | `in0=gate, in1=up` -> `SiLU(gate) * up` | — | Full / Full / Full |
| `RELU` | `x >> relu() >> y` | `in0` -> `max(0, x)` | — | Full / Full / Full |
| `GELU` | `x >> gelu() >> y` | `in0` -> `GELU(x)` | — | Full / Full / Full |
| `SILU` | `x >> silu() >> y` | `in0` -> `x * sigmoid(x)` | — | Full / Full / Full |
| `SIGMOID` | `x >> sigmoid() >> y` | `in0` -> `1 / (1 + exp(-x))` | — | Full / Full / Full |
| `RESIDUAL_ADD` | `branch >> residual_add(x)` | `in0=x, in1=branch` -> `out=x` (in-place update) | — | Full / Full / Full |
| `LAYER_NORM` | `x >> layernorm(w, b, attr) >> y` | `in0` -> `out` (mean+var norm + affine) | `weight`, optional `bias` | Full / Full / Full |
| `GEGLU` | `up >> geglu(gate) >> y` | `in0=gate, in1=up` -> `GELU(gate) * up` | fuses into `FusedGateUpGeGLU` | Full / Full / Full |
| `SLICE_QKV` | `qkv >> slice_qkv(k, v) >> q` | `in0` -> `{q, k, v}` (`extra_outs`) | splits `[3*D]` into 3 slots | Full / Full / Full |
| `BIDIR_ATTENTION` | `q >> bidir_attention(k, v, attr) >> o` | `in0=Q, in1=K, in2=V` -> `out` | non-causal ViT attention | Full / Full / Full |
| `SPATIAL_MERGE` | `x >> spatial_merge() >> y` | `in0` -> `out` (`[L/4, 4*D]`) | 2x2 vision token merger | Full / Full / Full |
| `LOGIT_SOFTCAP` | `x >> logit_softcap(cap) >> g.logits` | `in0` -> `cap * tanh(x / cap)` | `OpAttr::softcap` | Full / Full / Full |
| `EW_MUL` | `a >> ew_mul(b) >> y` | `in0 * in1` -> `out` | element-wise multiply | Full / Full / Full |
| `EW_ADD` | `a >> ew_add(b) >> y` | `in0 + in1` -> `out` | element-wise add (SSA residual) | Full / Full / Full |
| `SCALE` | `x >> scale(f)` / `x >> scale_weight(w)` | `in0 * factor` -> `out` | `OpAttr::scale` or scalar `weight` | Full / Full / Full |
| `SLICE` | `x >> slice_feat(off, len) >> y` | `in0[:, off:off+len]` -> `out` | `OpAttr::slice_offset`, `slice_len` | Full / Full / Full |
| `CONV1D` | `x >> conv1d(w, b, stride, pad) >> y` | `[B, L, Cin]` -> `[B, L_out, Cout]` | `weight` `[Cin, K, Cout]`, optional `bias` | Full / Full / Full |
| `CROSS_ATTENTION` | `q >> cross_attention(ek, ev) >> o` | `in0=Q, in1=K_enc, in2=V_enc` -> `out` | encoder-decoder non-causal attention | Full / Full / Full |
| `MEAN_POOL` | `x >> mean_pool() >> y` | `[B, L, D]` -> `[B, 1, D]` | sequence mean pooling (embeddings) | Full / Full / Full |
| `L2_NORM` | `x >> l2_norm(eps) >> y` | `[..., D]` -> unit-norm `[..., D]` | `OpAttr::eps` | Full / Full / Full |
| `TRANSPOSE` | `x >> transpose(a0, a1) >> y` | swaps `axis0` & `axis1` | `OpAttr::axis0`, `axis1` | Full / Full / Full |

### 2.2 Hybrid / MoE / Qwen4 Composite Operators

| OpType | GraphBuilder DSL | Inputs -> Output | Weight Prefix & `cache_refs` | Backends (`MLX` / `WGPU` / `CPU`) |
| :--- | :--- | :--- | :--- | :---: |
| `HC_EXPAND` | `emb >> hc_expand() >> hyper` | `[1, L, D]` -> `[1, L, hc*D]` | tiles `cfg.hc_count` streams | Full / Stub / Stub |
| `HC_PRE_MIX` | `hyper >> hc_pre_mix(pfx, inj_w) >> mixed` (or `hc_final_mix(pfx)`) | `in0=hyper` -> `out=mixed [1,L,D]`, optional `out2=inj_w [1,L,hc]` | `weight=pfx` (`hc_norm`, `input_mix_weight_down/up`, `block_inject_weight`) | Full / Stub / Stub |
| `HC_INJECT` | `branch >> hc_inject(hyper, inj_w)` | `in0=hyper, in1=branch, in2=inj_w` -> `out=hyper` | `hyper + branch * inj_w` per stream | Full / Stub / Stub |
| `PLE_LAYER` | `hyper >> ple_layer(pfx, tokens, tok_hist, conv) >> hyper` | `in0=hyper, in1=tokens` -> `out=hyper` | `weight=pfx`; `cache_refs={tok_hist, conv}` (128-shard N-gram table + dilated depthwise Conv1d) | Full / Stub / Stub |
| `GATED_DELTANET` | `mixed >> gated_deltanet(pfx, conv, ssm) >> branch` | `in0=mixed` -> `out=branch` | `weight=pfx`; `cache_refs={conv, ssm}` (4-tap Conv1d + Q/K L2 Norm + NAX `gated_delta_update` + RMSNormGated) | Full / Stub / Stub |
| `QSA_ATTENTION` | `mixed >> qsa_attention(pfx, k, v, idx_k) >> branch` | `in0=mixed` -> `out=branch` | `weight=pfx`; `cache_refs={k, v, idx_k}` (Partial RoPE + Indexer block Top-K sparse mask + sigmoid output gate) | Full / Stub / Stub |
| `SPARSE_MOE` | `mixed >> sparse_moe(pfx) >> branch` | `in0=mixed` -> `out=branch` | `weight=pfx` (Router Top-K + SwitchGLU routed experts + gated shared expert) | Full / Stub / Stub |
| `CASCADE_GQA_ATTENTION` | `q >> cascade_gqa_attention(pk, pv, sk, sv) >> o` | `in0=Q, in1=K_suf, in2=V_suf` -> `out` | `cache_refs={prefix_k, prefix_v}` (Split-P Hydragen prefix KV + private suffix LSE merge) | Full / Reuse / Reuse |

### 2.3 Extended Mainstream Primitive Ops (`LLMOO_HAS_EXTENDED_OPS`), Composable Blocks & Executable `.oom` Pipelines

In addition to the core & composite ops above, `llmoo` provides orthogonal N-D primitives across `.oom` (including infix `+`, `-`, `*`, `/`, unary `-`), `ModelIR`, and all backends:
- **Unary pointwise**: `TANH`, `EXP`, `LOG`, `SQRT`, `RSQRT`, `SQR`, `ABS`, `NEG`, `COS`, `SIN`, `CLAMP`, `SOFTPLUS`, `ADD_SCALAR`.
- **Binary / broadcast & selection**: `EW_SUB`, `EW_DIV`, `EW_MINMAX` (`maximum`/`minimum`), `WHERE` (`where_cond`), plus N-D broadcast on `EW_ADD`/`EW_SUB`/`EW_MUL`/`EW_DIV`/`EW_MINMAX`.
- **Reductions, indexing, padding & N-D shape**: `REDUCE_MEAN`, `REDUCE_SUM`, `REDUCE_MAX`, `SOFTMAX`, `MATMUL`, `CONCAT`, `REPEAT`, `PAD` (`pad(axis, left, right, mode="constant"|"reflect"|"edge")`), `GATHER` (`gather(indices, axis)`), N-D `reshape([...])` / `permute([...])`, axis-aware `slice(start, len, axis=...)`, and grid intrinsics `grid_b()`/`grid_t()`/`grid_h()`/`grid_w()`.
- **2D/3D spatial & audio hardware primitives**: `CONV1D` (including shared depthwise `[K, 1, 1]` filters), `CONV_TRANSPOSE_1D`, `CONV2D`, `CONV3D`, `GROUP_NORM`, `SPATIAL_2D`, and `ROPE_NEOX` (including `rope_2d`).
- **Composable pure-`.oom` blocks (zero specialized C++ op bloat)**: 6 former single-model ops (`SNAKE_BETA`, `ADALN_MODULATE`, `APPLY_ROPE`, `DEPTH_TO_SPACE_3D`, `LOGIT_SOFTCAP`, `SPATIAL_MERGE`) were deleted from `LLMOO_OP_LIST` (`kOpTypeCount = 68`) and replaced by calibrated pure-`.oom` blocks under `arch/blocks/{snake_beta1d,adaln_modulate,apply_rope,depth_to_space_3d}.oom` plus inline primitive expressions, backed by general MLX/CUDA/ROCm structural DAG fusions (`FusedElemChain`, `FusedSplitRope`, `FusedModulate`).
- **Strict Normal `.oom` vs Executable `.oom` Pipelines & `.oom`-Schema Weight IO**:
  - **Normal `.oom`** (`@arch`, `fn arch`, `fn forward`): single computation graph compiled to `ModelIR`.
  - **Executable `.oom`** (`@pipeline`, `@service`, `@bundle`, `import`, `importcpp`, `weights`, `module`, `fn main`): multi-file pipeline orchestrator executed by `OomPipelineRunner` (`src/model/oom_pipeline_runner.cpp`), with built-in generic C99 codecs (`tokenizer`, `video_muxer`, `image_codec`, `audio_codec` + dynamic `.dylib/.so` & JIT `.cpp`).
  - **Zero-C++ Video/Multimodal Serving**: `extract_weight_load_hints` (`src/oom/compiler.cpp`) derives `io::WeightLoadHints` (`Conv3d`/`Conv1d`/`ConvTranspose1d`/shared depthwise/`Rank1Flatten`/`Rank2FlattenND`) directly from `.oom` schemas, eliminating model-specific Safetensors heuristics in `src/io/model_io.cpp`. `ServerModelPool` + `PipelineSnapshotStore` + `/v1/videos/generations` serve `arch/pipelines/{ltx2_5,minimax_h3}.oom` and any new user `<bundle>/model.oom` with **zero C++ edits**.

### 2.4 Persistent `@use("...")` API (`LLMOO_HAS_USE_SYNC_API`)

`include/llmoo/oom/compiler.hpp` defines `#define LLMOO_HAS_USE_SYNC_API 1` with `sync_oom_use_directive(...)`, `compile_oom_to_ir_ex(...)`, and `compile_oom_file_to_ir_ex(..., bool apply_use = false)`:
- `@use("...")` is only allowed directly above `fn arch` (or before `fn forward`/EOF if `fn arch` is absent; `E055` otherwise) and is **never deleted**.
- Missing targets are ignored cleanly (`MissingTarget`) when `fn arch` exists (`E057` if `fn arch` is also absent).
- Conflicting `fn arch` emits `E056` with unified diff unless `--apply-use` (`apply_use=true`) is passed, which updates `fn arch` while preserving `@use("...")` directly above it.

---

## 3. Declarative Cache System (`cached_var` + `compile_ir`)

Models never manually allocate KV tensors or hardcode cache byte sizes. Instead:

```cpp
// Length 0 (default) => compile_ir binds length = cfg.n_ctx automatically.
auto k_cache = g.cached_var("k_cache");                 // Append, F16, len=cfg.n_ctx
auto v_cache = g.cached_var("v_cache");                 // Append, F16, len=cfg.n_ctx
// Fixed-length caches for Conv1D ring buffers or SSM recurrent states:
auto conv    = g.cached_var("ssm_conv",  3, DType::BF16); // Ring, len=3
auto state   = g.cached_var("ssm_state", 1, DType::F32);  // Set,  len=1
```

During `compile_ir(ir, cfg, weight_shapes, compiled, &err)` in `src/ir/pass.cpp`:
1. **Cache Resolution**: Walks every `OpNode`, infers `feature_dim` from upstream slot dimensions (or `ModelConfig` for composite ops), determines `CacheMode`, detects `per_layer` / `n_layers` from `node.layer_idx`, and computes exact `total_bytes` (`CompiledIR::total_cache_bytes`).
2. **Prefill Tail-Slice Pass**: Finds `last_cross_token_op` (the last op that depends on token history, such as Attention/Cache/RoPE/GDN/QSA/PLE), runs backward liveness to compute `slice_live_slots`, and sets `prefill_tail_slice_after_op`. During multi-token Prefill (`n_tokens > 1`), backends slice live slots to the last token right after that op, avoiding wasted FLOPs on the final RMSNorm + `lm_head` across all prompt tokens.

---

## 4. How to Add a New Model Architecture (`.oom` DSL)

All model architectures in `llmoo` are defined declaratively in `arch/<name>.oom` (C++ `src/arch/*.cpp` files have been completely removed). Follow these 4 steps to onboard a new architecture (e.g., `llama4`, `qwen3_5`, `deepseek_mla`):

### Step 1: Write the Strongly-Typed `.oom` Architecture File (`arch/<name>.oom`)
Every `.oom` script contains optional top-level `import` declarations plus two functions:
1. **Optional `import` sub-graph operators**:
   `import "blocks/swiglu_ffn.oom" [as alias] [mapping {"old.weight": "new.weight", ...}]`
   - Imports another `.oom` file (resolved relative to the importing file, embedded `arch/**/*.oom` virtual registry, or `arch/` on disk) and exposes it as an inlineable pipeline operator `x >> alias(...)`.
   - `mapping {...}` is optional (supports exact weight name mapping, prefix mapping ending with `.` or `*`, `{l}` loop-layer placeholders, and `{prefix}` call-site substitution).
   - `as alias` is optional and defaults to the filename stem when it is a valid `.oom` identifier (`[A-Za-z_][A-Za-z0-9_]*`, non-keyword/non-dtype); non-identifier filenames (e.g. `"my-block.oom"`) must specify `as <alias>` explicitly.
   - Imported sub-graphs inline directly into the parent `GraphBuilder` (and auto-collect `ParamSpec`s for `Model::init_empty`), so the 6-Pass IR optimizer fuses seamlessly across module boundaries (e.g., `arch/qwen3.oom` imports `arch/blocks/swiglu_ffn.oom`).
2. **`fn arch(cfg: Config) -> Arch`**: Unifies configuration lookups (`cfg.int/float/bool/str/str_list`), parameter declarations (`weight ... : dtype[dims...] optional/fallback/init/frozen`), composite module prefixes (`prefix ...`), persistent state caches (`cache ... : Append|Ring|Set<dtype>[len, dim]`), and repeated layer blocks (`layer blk[N]("prefix.{l}.") { ... }`).
3. **`fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab]`** (or continuous `f32[B, L, D]` input for vision/audio/MLP models): Declares explicit typed multi-dimensional input/output tensors, with full automatic dtype & symbolic shape inference for every intermediate `let` binding (verified live by `oom-lsp`!).

```oom
@arch("my_arch", "my_arch_alias")

fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 2048);
    let n_ff      = cfg.int("n_ff", 5632);
    let n_layer   = cfg.int("n_layer", 24);
    let n_head    = cfg.int("n_head", 16);
    let n_head_kv = cfg.int("n_head_kv", 4);
    let head_dim  = cfg.int("head_dim", n_embd / max(1, n_head));
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 32000);

    weight token_embd("token_embd.weight"):   f32[n_embd, n_vocab];
    weight output_norm("output_norm.weight"): f32[n_embd];
    weight output("output.weight"):           f32[n_embd, n_vocab] fallback(token_embd);

    cache k_cache: Append<f16>[0, kv_dim];
    cache v_cache: Append<f16>[0, kv_dim];

    layer blk[n_layer]("blk.{l}.") {
        weight attn_norm("attn_norm.weight"):   f32[n_embd];
        weight attn_q("attn_q.weight"):         f32[n_embd, n_head * head_dim];
        weight attn_k("attn_k.weight"):         f32[n_embd, kv_dim];
        weight attn_v("attn_v.weight"):         f32[n_embd, kv_dim];
        weight attn_out("attn_output.weight"):  f32[n_head * head_dim, n_embd];
        weight ffn_norm("ffn_norm.weight"):     f32[n_embd];
        weight ffn_gate("ffn_gate.weight"):     f32[n_embd, n_ff];
        weight ffn_up("ffn_up.weight"):         f32[n_embd, n_ff];
        weight ffn_down("ffn_down.weight"):     f32[n_ff, n_embd];
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);
    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm);
        let q = h >> linear(b.attn_q) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim);
        let k = h >> linear(b.attn_k) >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim) >> cache_append(a.k_cache);
        let v = h >> linear(b.attn_v) >> cache_append(a.v_cache);
        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_out) >> add(x);

        let fh   = x >> rmsnorm(b.ffn_norm);
        let gate = fh >> linear(b.ffn_gate);
        let up   = fh >> linear(b.ffn_up);
        x = up >> swiglu(gate) >> linear(b.ffn_down) >> add(x);
    }
    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}
```

### Step 2: Automatic Build-Time Embedding or Runtime `--oom` Hot-Override
- Any file placed in `arch/*.oom` is **automatically discovered and embedded** at build time by `cmake/embed_oom.py` (no CMake target edits needed!).
- You can also test a modified script with zero recompilation via `--oom path/to/my_arch.oom` (supported in `llmoo_server`, `bench_llmoo`, `verify_qwen`) or by placing `model.oom` inside the model directory.

### Step 3: Wire Metadata & Weight Loading (if the model introduces new config/tokenizer conventions)
- **GGUF models**: Check `normalize_gguf_config(...)` in `include/llmoo/core/types.hpp` (unbiased defaults — never hardcode one model family's `rope_base`/`bos_id`/`eos_id`).
- **Safetensors directory models (MLX)**: Check `load_safetensors_dir(...)` in `src/backend/mlx/mlx_backend.cpp` (`config.json` -> `cfg_.arch`, `tokenizer.json` / `tiktoken` loading, and quantization metadata).
- **Chat templates**: Add/verify the family formatter in `src/server/chat_template.cpp`.

### Step 4: Add Unit Tests & Parity Verification
1. Add an `.oom` typecheck & `compile_ir(...)` test in `tests/test_oom_dsl.cpp` verifying `ArchRegistry::instance().build("my_arch", cfg, shapes, ir)` and `compile_ir(...)`.
2. Build and run `ctest` across **all 3 local backends** (`build_mlx`, `build`, `build_cpu`).
3. Verify numerical logits and greedy token output parity against a reference runtime (`llama.cpp` or `mlx_lm`/`oMLX`) using `verify_qwen`, and benchmark against the Roofline physical wall with `bench_llmoo`.

---

## 5. How to Add a New IR Operator

1. **Register in `include/llmoo/ir/ops.hpp`**: Append `X(MY_OP)` to `LLMOO_OP_LIST(X)`.
2. **Add DSL descriptor in `include/llmoo/ir/graph.hpp`**: Define `struct MyOpDesc`, factory `inline MyOpDesc my_op(...)`, and `inline Slot operator>>(const PendingOp<MyOpDesc>& p, const Slot& out)`.
3. **Update `src/ir/pass.cpp`**:
   - Add `case OpType::MY_OP:` in `compile_ir` to propagate `slot_dims[node.out]` (and bind any `cache_refs`).
   - If the op accesses history/positions across tokens, add it to `is_cross_token_or_stateful_op(...)` so the Prefill tail-slice pass never slices before it!
4. **Implement across all active backends** (`wgpu_backend.cpp`, `mlx_backend.cpp`, `cuda_backend.cu`, `rocm_backend.hip`, `cpu_backend.cpp`):
   - Add `void op_MY_OP(const OpNode& node, ExecCtx& c)` (required by `dispatch_op` compile-time check).
   - In `wgpu_backend.cpp`, add the corresponding shared WGSL shader in `wgpu_shaders.hpp` (and backward kernel if trainable) so both Native `wgpu-native` and Browser WASM stay 100% in sync.
   - In `mlx_backend.cpp`, also handle `case OpType::MY_OP:` inside `build_exec_plan(...)` and `run_llm_plan_range(...)` so it works in the flattened LLM hot path.
5. **Verify**: Compile all 3 local presets (`wgpu-release`, `mlx-release`, `cpu-release`) and run `ctest`, plus verify `em++ -O2 -std=c++20 -D__EMSCRIPTEN__ -DLLMOO_BACKEND_WGPU` compiles cleanly.

---

## 5b. Platform Kernel Catalog & Compile-Time Kernel Selection (Pass 7)

Backends must **not** add new hardcoded `if (M <= ...)` / device-name kernel ladders. Instead, expose alternative implementations as *kernel variants* and let the compiler pick per step from on-device measurements (design & review: [`docs/kernel_selection_review_and_design.md`](docs/kernel_selection_review_and_design.md)).

1. **Declare** variants in `capabilities().kernel_catalog` (`include/llmoo/ir/kernel_catalog.hpp`): `KernelVariantDesc{id, op_class_mask (Linear|GateUp|QKV), dtype_mask, m_min, m_max, k_align}`. Ids are global strings such as `cpu.q8dot`, `wgpu.tile64x64`, `cuda.gemv.splitk4`.
2. **Dispatch**: read `step.kernel_for(M)` for the current `FusedExecStep`. If it returns your id and the shape is valid, use that kernel. Otherwise (`nullptr`/unknown id) keep the existing default heuristic, which stays as the zero-regression fallback.
3. **Tuning is automatic.** `Model::init*` runs `apply_kernel_selection` after `compile_ir`, and `llmoo compile` runs it before the DP. It measures every `(op_class, dtype, K, N)` in the model at `M ∈ {1,16,128,512}`: the default heuristic vs. each variant, through the production `Backend::execute` path on a scratch backend instance. Results are cached in `~/.llmoo/kernel_cache/<backend>-<device-hash>.json`. A variant is chosen only if it beats the default by ≥5%.
4. **Controls**: `LLMOO_AUTOTUNE=0|off` (disable, identical to the pre-catalog behaviour), `cache` (read-only), `force` (re-measure), `LLMOO_AUTOTUNE_VERBOSE=1` (print timings and per-step choices), `LLMOO_KERNEL_CACHE_DIR=<dir>`.
5. Bump `kTuneEpoch` in `src/ir/kernel_tuner.cpp` when a variant's implementation changes meaning, so stale caches are invalidated.

---

## 6. Apple Silicon MLX & Metal Microkernel Engineering Rules

When writing or optimizing Metal kernels inside `src/backend/mlx/mlx_backend.cpp`:

1. **Prevent Metal Command-Buffer Splitting Bubbles**:
   - `MlxBackend` sets `setenv("MLX_MAX_MB_PER_BUFFER", "4096", 0)` in its constructor. Without this, MLX's default 50 MB buffer threshold splits large MoE layers (`268-536 MB`) across dozens of tiny command buffers, destroying Decode latency.
2. **Threadgroup WAR (Write-After-Read) Race Rule**:
   - **Never** reuse the same `threadgroup` array (e.g., `sg_val[]`) for consecutive reductions separated by only a single `threadgroup_barrier`. Fast simdgroups can loop around and overwrite `sg_val[sg]` while slower simdgroups are still reading `sg_val[lane]` from the previous reduction!
   - Always either use separate arrays (`sg_max[]`, `sg_sum[]`, `sg_val[]`) or insert a second barrier after reading before writing. Verify determinism across repeated decode steps (`max_abs_diff == 0.0f`).
3. **Avoid MSL Reserved Keywords & Register Spilling**:
   - `half` is a reserved Metal type name — never name a variable `half` (use `half_dim` / `sub_half`).
   - Avoid dynamically-indexed local arrays (`float acc[4]` indexed by runtime loop vars inside high-register kernels) when Metal compiler spills them to thread-local memory; unroll into scalar registers `a0..a3` for hot GEMV/MoE loops.
4. **Vectorize 8-bit Affine Quantized Loads**:
   - Cast `uint32_t*` packed 8-bit weight rows to `const device uchar4*` and use `metal::dot(float4(x4), float4(w4))` rather than byte-by-byte scalar unpacking.
5. **Async GPU Pipelining (`mx::async_eval`)**:
   - For Qwen4 Decode (`L=1`) and MTP Verify (`L=2..4`), `run_llm_plan_range` triggers a mid-step `mx::async_eval` at `layer_idx == 4` so layers `0..4` start executing on GPU immediately while CPU builds layers `5..39`.
   - For non-MTP multi-step Decode (`decode_greedy_steps`), Layer 0 (`EMBEDDING -> PLE`) of step `s+1` is pipelined with `mx::async_eval` while host waits on step `s` token ID, with clean GDN/PLE state rollback on early EOS.
6. **Exact O(1) MTP Speculative Rollback**:
   - GDN uses `mx::fast::gated_delta_update(..., /*intermediate_states=*/true)` returning `[L, 1, Hv, Dv, Dk]`, slicing `[accepted]` in O(1) without recomputing accepted tokens.
   - GDN & PLE `conv_state` slice `[keep .. keep + state_len)` from saved `verify_conv_in`.
   - `Qwen4PleTable` snapshots/restores N-gram history via `save_history()` / `restore_history()` / `advance_history(ids, keep)`.
   - QSA & MTP KV caches roll back by decrementing `n_past` / `mtp_pos` and calling `trim_qsa_block_cache(...)`.
7. **PLE SSD Offload (`LLMOO_PLE_SSD_OFFLOAD`)**:
   - `LLMOO_PLE_SSD_OFFLOAD=1` (default) uses macOS GCD `dispatch_apply_f` capped at `<= 16` workers for parallel `pread` across the 128 N-gram shards (saving ~22 GiB RAM with virtually zero Decode stall). Set `LLMOO_PLE_SSD_OFFLOAD=0` to pin all PLE shards in unified memory.
8. **Benchmarking Discipline**:
   - Always warm up GPU clocks before timing (Prefill + Decode warmup in `bench_llmoo`).
   - For MTP benchmarks, always report both `--continue` (realistic natural-language continuation) and standard `bench_llmoo`, along with `MTP_ACCEPT_RATE` and `MTP_AVG_TOK_PER_ROUND`.

---

## 7. Common Build, Test & Benchmark Commands

```bash
# Build all three local backends (WGPU default, MLX, CPU)
cmake --preset wgpu-release && cmake --build --preset wgpu-release -j
cmake --preset mlx-release  && cmake --build --preset mlx-release  -j
cmake --preset cpu-release  && cmake --build --preset cpu-release  -j

# Run full unit test suite across all backends
ctest --test-dir build     --output-on-failure
ctest --test-dir build_mlx --output-on-failure
ctest --test-dir build_cpu --output-on-failure

# Qwen2.5-0.5B & Llama2C parity checks
./build/verify_qwen web/assets/llama2c/stories260K.bin "Once upon a time" 48
./build_mlx/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf

# Unified `llmoo` CLI, multi-model daemon, and installer
./build/llmoo --help
./build/llmoo server --port 8080 --cache-ttl 900          # Starts daemon + HTML dashboard at http://127.0.0.1:8080/
./build/llmoo status                                       # Live table of resident/idle models, VRAM & TTL countdown
./build/llmoo arch/llama2c.oom -n 48 "Once upon a time"    # Transparently reuses running llmoo_server (0 extra VRAM)
./build/bench_llmoo --help                                 # Roofline Prefill/Decode benchmark tool help
bash scripts/llmoo-installer.sh -h                         # Interactive/CLI macOS & Linux installer

# MNIST .oom-driven training with multi-format export (--format gguf|safetensors|llmoo)
./build/train_mnist --oom arch/mnist_mlp.oom --format safetensors web/assets/mnist_subset
```
