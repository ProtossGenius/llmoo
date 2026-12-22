# AGENT.md — `llmoo` Developer & Agent Guide

This document is the engineering guide for developers and AI agents working on `llmoo`. It explains the compiler-inspired IR pipeline, all registered operators, the declarative `cached_var` system, how to onboard a new model architecture or operator, and backend-specific performance/correctness rules.

---

## 1. Architecture Overview

`llmoo` separates **model definition**, **IR analysis/compilation**, and **backend execution** into four clean layers:

```text
  arch/*.oom (Strongly-typed .oom DSL: fn arch(cfg: Config) -> Arch + fn forward(a: Arch, ...) -> T[...])
       ├─ Built-in scripts embedded at build time via cmake/embed_oom.py
       └─ Runtime override via --oom <script.oom> or <model_dir>/model.oom
                │
                ▼
         llmoo::oom (lexer -> parser -> symbolic shape typechecker -> IR compiler)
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
       └─ Pass 6: Post-fusion Liveness interval coloring over exec_plan + in-place EW_ADD buffer coalescing
                │
                ▼
        llmoo::CompiledIR
                │
                ▼
     Backend (CUDA | MLX | GGML | CPU)
       ├─ init_caches(compiled)
       ├─ CUDA: zero-guess op_shapes execution + Liveness phys_bufs_ + CUDA Graph Decode
       └─ execute / execute_greedy / decode_greedy_steps / forward_batch / train_step
```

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
| `include/llmoo/server/openai_api.hpp` & `src/server/openai_api.cpp` | OpenAI-compatible HTTP/SSE & `/v1/shared_prefix/*` routes built on `third_party/cpp-httplib` |
| `include/llmoo/oom/*` & `src/oom/*` | Strongly-typed `.oom` DSL frontend (`llmoo_oom`: lexer, parser, symbolic shape typechecker, IR & `ParamSpec` compiler) |
| `tools/oom_lsp/oom_lsp.cpp` | Standalone C++20 LSP 3.17 server (`oom-lsp`) sharing `llmoo_oom` (diagnostics, hover shapes, inlay hints, completion, signatureHelp, definition, references, documentSymbol, formatting); macOS/Linux release binaries published on `oom-lsp-release` branch |
| `arch/*.oom` & `cmake/embed_oom.py` | **All model architecture definitions** (`qwen2`, `qwen3`, `qwen3_5`, `qwen4`, `gemma4`, `hunyuan`, `llama`/`mistral`, `deepseek_mla`, `qwen_vision`, `mnist_mlp`), embedded at build time and hot-overridable via `--oom` |
| `include/llmoo/ir/registry.hpp` | `ArchRegistry` backed by `.oom` scripts (`register_oom_arch`, `register_oom_file`, `extract_param_specs`) |
| `include/llmoo/backend/backend.hpp` | Abstract `Backend` interface (`load_gguf`, `init_empty`, `init_caches`, `execute`, `decode_greedy_steps`, `train_step`, `save_gguf`, MTP hooks) |
| `include/llmoo/model/model.hpp` & `src/model/model.cpp` | High-level `Model` facade (GGUF/Safetensors init, encode/decode, generation, training) |
| `include/llmoo/model/tokenizer.hpp` & `src/model/tokenizer.cpp` | GPT-2/SPM BPE (GGUF) + Tiktoken BPE (Qwen4) + HuggingFace `tokenizer.json` (HY-MT1.5 / Qwen3.5 / Llama 3+) |
| `include/llmoo/server/chat_template.hpp` & `src/server/chat_template.cpp` | Dynamic model-family chat prompt formatter (Qwen/ChatML, Gemma 3/4, Llama 3/4, Mistral, DeepSeek, HunYuan) |
| `src/backend/cuda/cuda_backend.cu` & `cuda_kernels.cuh` | Native CUDA backend (`sm_61` DP4A / `sm_80+` INT8 TensorCore / CUDA Graph / FlashAttention / Liveness `phys_bufs_`) |
| `src/backend/mlx/mlx_backend.cpp` | Apple Silicon MLX C++ backend (Metal 4 NAX, fused Metal microkernels, Qwen4 MTP, `async_eval` pipeline) |
| `src/backend/mlx/qwen4_ple.hpp` | Qwen4 128-shard N-gram PLE lookup engine (RAM mode & parallel `pread` SSD offload mode + O(1) MTP history rollback) |
| `src/backend/ggml/ggml_backend.cpp` | GGML backend (Metal / CUDA / CPU, `ggml_backend_sched`, FlashAttention, GPU argmax) |
| `src/backend/cpu/cpu_backend.cpp` | Zero-dependency pure C++20 CPU backend (debugging & lightweight training) |

---

## 2. Complete IR Operator Reference (`LLMOO_OP_LIST`)

All operators are registered via `LLMOO_OP_LIST(X)` in `include/llmoo/ir/ops.hpp`. Because `dispatch_op` expands `handler.op_##NAME(node, ctx)`, **every backend is compile-time forced to implement every operator**.

### 2.1 Core & Transformer Operators

| OpType | GraphBuilder DSL | Inputs -> Output | Weight / Cache Fields | Backends (`MLX` / `GGML` / `CPU`) |
| :--- | :--- | :--- | :--- | :---: |
| `EMBEDDING` | `g.tokens >> embedding(w) >> x` | `in0`: token IDs -> `out`: `[1, L, D]` | `weight` | Full / Full / Full |
| `RMS_NORM` | `x >> rmsnorm(w) >> y` | `in0` -> `out` | `weight` (1D `[D]`) | Full / Full / Full |
| `LINEAR` | `x >> linear(w, b="") >> y` | `in0` -> `out` | `weight`, optional `bias` | Full / Full / Full |
| `ROPE_NEOX` | `q >> rope_neox() >> q` | `in0` -> `out` (NeoX half-split RoPE) | uses `cfg.rope_base`, `head_dim` | Full / Full / Full |
| `CACHE_APPEND` | `k >> cache_append(c) >> k_all` | `in0` -> `out` (returns `[0..n_past+L)`) | `weight = c.name` (`CacheMode::Append`) | Full / Full / Full |
| `CACHE_RING` | `x >> cache_ring(c) >> buf` | `in0` -> `out` (fixed circular buffer) | `weight = c.name` (`CacheMode::Ring`) | Full / Full / Full |
| `CACHE_SET` | `x >> cache_set(c) >> st` | `in0` -> `out` (overwrite latest state) | `weight = c.name` (`CacheMode::Set`) | Full / Full / Full |
| `GQA_ATTENTION` | `q >> gqa_attention(k, v) >> o` | `in0=Q, in1=K, in2=V` -> `out` | causal FlashAttention / SDPA | Full / Full / Full |
| `SWIGLU` | `up >> swiglu(gate) >> h` | `in0=gate, in1=up` -> `SiLU(gate) * up` | — | Full / Full / Full |
| `RELU` | `x >> relu() >> y` | `in0` -> `max(0, x)` | — | Full / Full / Full |
| `GELU` | `x >> gelu() >> y` | `in0` -> `GELU(x)` | — | Full / Full / Full |
| `SILU` | `x >> silu() >> y` | `in0` -> `x * sigmoid(x)` | — | Full / Full / Full |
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

### 2.2 Hybrid / MoE / Qwen4 Composite Operators

| OpType | GraphBuilder DSL | Inputs -> Output | Weight Prefix & `cache_refs` | Backends (`MLX` / `GGML` / `CPU`) |
| :--- | :--- | :--- | :--- | :---: |
| `HC_EXPAND` | `emb >> hc_expand() >> hyper` | `[1, L, D]` -> `[1, L, hc*D]` | tiles `cfg.hc_count` streams | Full / Stub / Stub |
| `HC_PRE_MIX` | `hyper >> hc_pre_mix(pfx, inj_w) >> mixed` (or `hc_final_mix(pfx)`) | `in0=hyper` -> `out=mixed [1,L,D]`, optional `out2=inj_w [1,L,hc]` | `weight=pfx` (`hc_norm`, `input_mix_weight_down/up`, `block_inject_weight`) | Full / Stub / Stub |
| `HC_INJECT` | `branch >> hc_inject(hyper, inj_w)` | `in0=hyper, in1=branch, in2=inj_w` -> `out=hyper` | `hyper + branch * inj_w` per stream | Full / Stub / Stub |
| `PLE_LAYER` | `hyper >> ple_layer(pfx, tokens, tok_hist, conv) >> hyper` | `in0=hyper, in1=tokens` -> `out=hyper` | `weight=pfx`; `cache_refs={tok_hist, conv}` (128-shard N-gram table + dilated depthwise Conv1d) | Full / Stub / Stub |
| `GATED_DELTANET` | `mixed >> gated_deltanet(pfx, conv, ssm) >> branch` | `in0=mixed` -> `out=branch` | `weight=pfx`; `cache_refs={conv, ssm}` (4-tap Conv1d + Q/K L2 Norm + NAX `gated_delta_update` + RMSNormGated) | Full / Stub / Stub |
| `QSA_ATTENTION` | `mixed >> qsa_attention(pfx, k, v, idx_k) >> branch` | `in0=mixed` -> `out=branch` | `weight=pfx`; `cache_refs={k, v, idx_k}` (Partial RoPE + Indexer block Top-K sparse mask + sigmoid output gate) | Full / Stub / Stub |
| `SPARSE_MOE` | `mixed >> sparse_moe(pfx) >> branch` | `in0=mixed` -> `out=branch` | `weight=pfx` (Router Top-K + SwitchGLU routed experts + gated shared expert) | Full / Stub / Stub |
| `CASCADE_GQA_ATTENTION` | `q >> cascade_gqa_attention(pk, pv, sk, sv) >> o` | `in0=Q, in1=K_suf, in2=V_suf` -> `out` | `cache_refs={prefix_k, prefix_v}` (Split-P Hydragen prefix KV + private suffix LSE merge) | Full / Reuse / Reuse |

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

## 4. How to Add a New Model Architecture

Follow these 5 steps to onboard a new architecture (e.g., `llama3`, `gemma3`, `deepseek_v3`):

### Step 1: Add Any New Config Fields
If the architecture needs hyperparameters beyond `n_embd`, `n_ff`, `n_layer`, `n_head`, `n_head_kv`, `n_vocab`, `rms_eps`, `rope_base`, add them to `ModelConfig` in `include/llmoo/core/types.hpp` with sensible defaults so existing models remain unaffected.

### Step 2: Write the Declarative Architecture File (`src/arch/<name>.cpp`)
Create `src/arch/<name>.cpp` using the unified **`>>` pipeline DSL** and register it with `LLMOO_REGISTER_ARCH_WITH_SHAPES` when per-layer topology depends on GGUF tensor shapes (or `LLMOO_REGISTER_ARCH` for homogeneous models):
- **Pipeline DSL & Variable Rules**:
  1. **`cached_var` 必须声明变量**：`g.cached_var(...)` 会在 `ModelIR::cached_vars` 注册持久化状态，无论如何必须先声明为局部变量再复用，严禁在表达式中重复调用。
  2. **单次使用的命名槽位直接内联 `g.var("name")` 或链式省略**：`g.var("name")` 是无状态纯构造函数，可安全重复调用；只出现一次的中间变量优先直接串联 `a >> op1() >> op2() >> b` 或内联写 `g.var("xx")`，无需在顶部预先声明一堆局部变量。
  3. **异构层自动 SSA 槽位**：`Slot h = x >> rmsnorm(...) >> linear(...);` 通过 `PendingOp::operator Slot()` 自动分配唯一不可变 SSA 临时槽位，并配合显式 `OpAttr`（`head_dim`、`rope_base`、`ring_len`、`softcap`）彻底避免异构层同槽位维度冲突；物理显存复用由 `compile_ir` 的 Liveness Interval Coloring (`phys_buf_dims`) 自动完成。

```cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"

namespace llmoo {
namespace {

ModelIR build_my_arch(const ModelConfig& cfg) {
    GraphBuilder g("my_arch");
    auto k_cache = g.cached_var("k_cache");
    auto v_cache = g.cached_var("v_cache");

    auto x = g.var("x"), xb = g.var("xb"), xb2 = g.var("xb2");
    auto q = g.var("q"), k = g.var("k"), v = g.var("v");
    auto k_all = g.var("k_all"), v_all = g.var("v_all");
    auto hb = g.var("hb"), hb2 = g.var("hb2");

    g.tokens >> embedding("token_embd.weight") >> x;
    g.for_each_layer(cfg.n_layer, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };
        x   >> rmsnorm(L("attn_norm.weight"))  >> xb;
        xb  >> linear(L("attn_q.weight"))      >> q;
        xb  >> linear(L("attn_k.weight"))      >> k;
        xb  >> linear(L("attn_v.weight"))      >> v;
        q   >> rope_neox()                     >> q;
        k   >> rope_neox() >> cache_append(k_cache) >> k_all;
        v   >> cache_append(v_cache)           >> v_all;
        q   >> gqa_attention(k_all, v_all)     >> xb;
        xb  >> linear(L("attn_output.weight")) >> xb2;
        xb2 >> residual_add(x);

        x   >> rmsnorm(L("ffn_norm.weight"))   >> xb;
        xb  >> linear(L("ffn_gate.weight"))    >> hb;
        xb  >> linear(L("ffn_up.weight"))      >> hb2;
        hb2 >> swiglu(hb)                      >> hb;
        hb  >> linear(L("ffn_down.weight"))    >> xb;
        xb  >> residual_add(x);
    });
    x >> rmsnorm("output_norm.weight") >> x;
    x >> linear("output.weight")       >> g.logits;
    return g.build();
}

LLMOO_REGISTER_ARCH("my_arch", build_my_arch);

} // namespace
} // namespace llmoo
```

### Step 3: Register the Source File in `CMakeLists.txt`
**Critical**: Add `src/arch/<name>.cpp` to `target_sources(llmoo INTERFACE ...)` in `CMakeLists.txt` (NOT `add_library(llmoo STATIC ...)`!). Static archive linkers dead-strip object files with no direct external symbols, which would silently drop `LLMOO_REGISTER_ARCH` static initializers. Mounting arch files as `INTERFACE` ensures every executable links them directly.

### Step 4: Wire Metadata & Weight Loading
- **GGUF models**: Check `load_gguf(...)` in `src/backend/ggml/ggml_backend.cpp`, `src/backend/mlx/mlx_backend.cpp`, and `src/backend/cpu/cpu_backend.cpp`. Ensure `general.architecture` maps to your registered arch name and any arch-specific GGUF metadata keys (e.g. `<arch>.rope.freq_base`) are parsed into `out_cfg`.
- **Safetensors directory models (MLX)**: Check `load_safetensors_dir(...)` in `src/backend/mlx/mlx_backend.cpp` (`config.json` -> `cfg_.arch`, `model.safetensors.index.json` shard mapping, quantization metadata `quantization.bits` / `group_size`, and tokenizer loading).

### Step 5: Add Unit Tests & Parity Verification
1. Add an IR compilation test in `tests/test_ir_pass.cpp` verifying `ArchRegistry::instance().build("my_arch", cfg, ir)` and `compile_ir(...)` produce exact expected cache shapes and `total_cache_bytes`.
2. Build and run `ctest` across **all 3 backends** (`build_mlx`, `build`, `build_cpu`).
3. Verify numerical logits and greedy token output parity against a reference runtime (`llama.cpp` or `oMLX`/`transformers`) using `verify_qwen`.

---

## 5. How to Add a New IR Operator

1. **Register in `include/llmoo/ir/ops.hpp`**: Append `X(MY_OP)` to `LLMOO_OP_LIST(X)`.
2. **Add DSL descriptor in `include/llmoo/ir/graph.hpp`**: Define `struct MyOpDesc`, factory `inline MyOpDesc my_op(...)`, and `inline Slot operator>>(const PendingOp<MyOpDesc>& p, const Slot& out)`.
3. **Update `src/ir/pass.cpp`**:
   - Add `case OpType::MY_OP:` in `compile_ir` to propagate `slot_dims[node.out]` (and bind any `cache_refs`).
   - If the op accesses history/positions across tokens, add it to `is_cross_token_or_stateful_op(...)` so the Prefill tail-slice pass never slices before it!
4. **Implement in all 3 backends** (`mlx_backend.cpp`, `ggml_backend.cpp`, `cpu_backend.cpp`):
   - Add `void op_MY_OP(const OpNode& node, ExecCtx& c)` (required by `dispatch_op` compile-time check).
   - In `mlx_backend.cpp`, also handle `case OpType::MY_OP:` inside `build_exec_plan(...)` and `run_llm_plan_range(...)` so it works in the flattened LLM hot path.
5. **Verify**: Compile all 3 presets (`ggml-release`, `mlx-release`, `cpu-release`) and run `ctest`.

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
# Build all three backends
cmake --preset ggml-release && cmake --build --preset ggml-release -j
cmake --preset mlx-release  && cmake --build --preset mlx-release  -j
cmake --preset cpu-release  && cmake --build --preset cpu-release  -j

# Run full unit test suite across all backends
ctest --test-dir build     --output-on-failure
ctest --test-dir build_mlx --output-on-failure
ctest --test-dir build_cpu --output-on-failure

# Qwen2.5-0.5B parity & speed comparison vs llama.cpp
./build/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf
./build_mlx/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf
./scripts/bench_compare.sh

# Qwen4 parity (No-MTP vs MTP) & benchmarks
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/verify_qwen ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "The capital of France is" 64
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/verify_qwen --mtp ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp "The capital of France is" 64
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/bench_llmoo ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
LLMOO_PLE_SSD_OFFLOAD=0 ./build_mlx/bench_llmoo --mtp --continue ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp 583 128 3
```
