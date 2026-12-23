# Web Google Colab CUDA Roofline Physical-Wall Benchmarks, Meta Muse-Glimmer-1.5-30B Adaptation, & GoC Self-Hosting Compiler Validation

This report documents the NVIDIA CUDA backend validation on Web Google Colab (`NVIDIA L4 24GB sm_89` and `Tesla T4 16GB High-RAM sm_75`), the `.oom` + ATEM `/v1/responses` onboarding of Meta's 30B dense model (`Muse-Glimmer-1.5-30B-INT4-Q4_K`), memory-architecture optimizations (sparse per-cache layer compaction, per-step prefill scratch pooling, `LLMOOCUDAKV1` prefix KV caching, zero-copy pinned-host oversubscription), and the end-to-end **Codex + `llmoo_server` GoC Self-Hosting Compiler** stability test.

---

## 1. Web Google Colab `NVIDIA L4 24GB` (`sm_89`) Roofline Physical-Wall Benchmarks

### Hardware Theoretical Wall
- **GPU**: NVIDIA L4 (`23,034 MiB` GDDR6, `58 SMs`, compute capability `8.9`, driver `580.82.07`, CUDA `13.0.88`)
- **Peak Memory Bandwidth**: `300.0 GB/s`
- **Sustained Effective Bandwidth Wall (88% GDDR6)**: **`264.0 GB/s`**
- **Peak INT8 TensorCore Compute**: `242.3 TOPS`
- **CUDA Unit Tests**: **`42/42` CTest passed (`100%`, `6.04s` on L4 / `6.66s` on T4)**
- **25-Day Auto-Expiring Model Cache**: Supported via `/content/drive/MyDrive/llmoo_models_25d` (auto-prunes files older than `25` days by `mtime`, with automatic fallback to `/content/llmoo_models_25d` when Drive is unmounted).

### Measured Throughput vs. Physical Wall (`p=512, n=128, r=3`, 100% Pure GDDR6 VRAM)

| Model (`.oom` Script) | File Size | Active Traffic / Tok | KV Cache | Theo Decode Wall (`264 GB/s`) | Measured Prefill (`p=512`) | Measured Decode (`n=128`) | **Decode Physical-Wall %** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`arch/qwen2.oom`) | `0.68 GB` | `500.79 MB` | `8.25 MB` | `502.06 tok/s` | `34,052.54 tok/s` (`15.04 ms`) | **`371.90 tok/s`** | **`74.1%`** |
| **`Qwen3-8B-Q4_K_M`** (`arch/qwen3.oom` + `import "blocks/swiglu_ffn.oom"`) | `5.03 GB` | `4,455.35 MB` | `99.00 MB` | `56.40 tok/s` | `1,869.79 tok/s` (`273.83 ms`) | **`46.41 tok/s`** | **`82.3%`** |
| **`Meta Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`arch/muse_glimmer.oom`) | `15.69 GB` | `14,225.66 MB` | `137.75 MB` | `17.69 tok/s` | `563.17 tok/s` (`909.13 ms`) | **`14.62 tok/s`** | **`82.6%`** |

- **`Qwen3-8B-Q4_K_M`** exercises the new `.oom` `import "blocks/swiglu_ffn.oom"` sub-graph operator expansion across all 36 layers with zero abstraction overhead (`82.3%` of L4 physical bandwidth wall).
- **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`15.69 GB`, 52-layer dense hybrid 3:1 SWA + NoPE Global Attention) fits 100% inside 24 GB VRAM and reaches **`82.6%` of the L4 GDDR6 physical bandwidth wall** (`14.62 tok/s` decode, `563.17 tok/s` prefill).

---

## 2. `Muse-Glimmer-1.5-30B` Adaptation & General Engine Optimizations

1. **Declarative `.oom` Architecture ([`arch/muse_glimmer.oom`](../arch/muse_glimmer.oom))**:
   - 52 layers (`n_embd=6656`, `n_ff=19968`, `n_head=32`, `n_head_kv=2`, `head_dim=128`, `n_vocab=202048`), scaleless embedding RMSNorm, 3:1 alternating Sliding-Window Attention (`sliding_window=2048`, `interleaved=true` RoPE) and Global Attention (NoPE on layers `3, 7, ..., 51`), per-head QK-Norm, sigmoid attention gate, post-attention/post-FFN RMSNorm, output logit scale (`0.196116`), and logit softcap (`20.0`).
   - Added `pretokenize_qwen4` support for `>=190k` vocabularies, `add_bos_token` auto-BOS, `sliding_window` & `eot_token_id` metadata parsing, and parameterless `RMS_NORM` across all backends.
2. **ATEM Tool Calling & Hardened `/v1/responses` SSE (`src/server/chat_template.cpp`, `src/server/openai_api.cpp`)**:
   - Implemented Muse-Glimmer ATEM prompt formatting and tool-call parser (`<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`), hardened for both single/double-quoted attributes, whitespace before `>`, and truncated parameter blocks, plus 4-second `event: response.in_progress` SSE keepalive heartbeats for long agentic turns.
3. **Sparse Per-Cache Layer Compaction (`src/ir/pass.cpp`)**:
   - General IR compiler pass compacting `CACHE_APPEND`, `CACHE_RING`, and `CACHE_SET` `n_layers` and `node.layer_idx` to the sorted distinct layers that actually reference each cache bank.
   - Reduces `Muse-Glimmer-1.5-30B` Global KV cache from **`52 -> 13` layers (`4.0×` VRAM savings)** and SWA cache from **`51 -> 39` layers**, and automatically reduces `Gemma-3` (5:1 SWA) Global KV cache by **`6.0×`** and `Qwen3.5` (3:1 GDN+FullAttn) by **`4.0×`** across all 5 backends.
4. **Per-Step Fused-Temporary Scratch Pooling (`src/backend/cuda/cuda_backend.cu`, `src/backend/rocm/rocm_backend.hip`)**:
   - Eliminated `O(n_layers)` unshared prefill activation allocations for fused-internal slots omitted from `slot_to_phys_buf` (`gate`/`up` in `FusedGateUp*`, `rope_out` in `FusedRopeCache`, `lin_out` in `FusedLinearResidual`) by pooling them into `K <= 2` shared per-step scratch buffers across all layers — saving **`1.15 GiB` at `L=128`**, **`2.30 GiB` at `L=256`**, and **`4.60 GiB` at `L=512`** on 52-layer models.
5. **CUDA `LLMOOCUDAKV1` Disk Prefix KV Cache & Zero-Copy Pinned-Host Oversubscription (`src/backend/cuda/cuda_backend.cu`, `src/model/model.cpp`)**:
   - Added persistent disk prefix KV save/load (`LLMOOCUDAKV1`) for multi-turn agentic workloads (achieving 100% prefix hits up to `31,263 / 31,747` tokens) and configurable `LLMOO_PREFILL_CHUNK` (default `512`).
   - Added `cudaHostAlloc(..., cudaHostAllocMapped)` zero-copy pinned-host weight overflow (preserving `2.5 GiB` GPU VRAM reserve while remaining 100% pure `cudaMalloc` on `>=24 GB` GPUs). Combined with sparse cache compaction and per-step scratch pooling, **`Muse-Glimmer-1.5-30B-INT4-Q4_K` (`15.69 GB`) runs reliably at `49,152`-token (`48K`) context inside a 16 GB `Tesla T4 High-RAM` (`vram=11,975.0 MiB`, `host_mapped=2,972.1 MiB`, `1,280 MiB` free GDDR6 VRAM)** at `2.34–3.44 tok/s` (~80% of the hybrid GDDR6 + PCIe Gen3 Roofline wall)!

---

## 3. Codex + `Muse-Glimmer-1.5-30B` GoC Self-Hosting Compiler Stability Stress Test

To stress-test multi-turn tool calling, long-context coherence (`>31k` tokens), prefix KV caching, and numerical stability under sustained load, we ran the automated harness ([`scripts/run_codex_goc_bootstrap.sh`](../scripts/run_codex_goc_bootstrap.sh)) pairing **OpenAI Codex CLI (`codex-cli 0.180.0`)** exclusively against **`llmoo_server` serving `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` on Web Google Colab** (zero local Mac inference, zero hand-edits to generated `.py`/`.goc` files).

### Language Specification (Anti-Cheat C-Like Language with Go Functions & Multi-Return)
- Go-style top-level function definitions: `func name(a int, b int) int` and multi-return `func name(a int, b int) (int, int)` with multi-assignment `q, r = divmod10(n);` (Linux `x86_64` SysV ELF64 assembly returning `(rax, rdx)`).
- C-like imperative statements (`int x = expr;`, `if (...)`, `while (...)`, comments, char/string escapes, memory intrinsics `byte_get`/`byte_set`/`word_get`/`word_set`, libc `fopen`/`fgetc`/`fclose`/`malloc`/`putchar`).

### Generated Artifacts & Verification Results (`ALL 3 ANTI-CHEAT GATES PASSED`)

| Artifact (100% Codex + `Muse-Glimmer-1.5-30B` Authored) | Lines | Role |
| :--- | :---: | :--- |
| `sandbox_codex_goc_bootstrap/seed.py` | `255` | Stage-0 Python bootstrap compiler (`test_seed_full.goc` -> `SEED_OK`) |
| `sandbox_codex_goc_bootstrap/part1_lex.goc` | `335` | Globals, emitters, lexer, multi-return `divmod10` & `scan_ident` |
| `sandbox_codex_goc_bootstrap/part2_expr.goc` | `581` | Symbol tables (`ident_eq`), single-pass expression parser & x86_64 codegen |
| `sandbox_codex_goc_bootstrap/part3_main.goc` | `401` | Statement/function/program parser, `.data`/`.rodata` emitters, `main` |
| `sandbox_codex_goc_bootstrap/compiler.goc` | `1,317` | Concatenated self-hosting GoC compiler |
| `sandbox_codex_goc_bootstrap/stage2.s` & `stage3.s` | `8,760` | Generated Linux `x86_64` ELF64 assembly (`144 KB` each) |

### Independent 3-Gate Verification Summary

1. **Gate 1 (Static Anti-Cheat AST/Regex Audit) — `PASS`**:
   - `func_count = 51` Go-style functions (`>= 10` required)
   - `c_style_funcs = 0` (`== 0` required)
   - `multi_ret_defs = ['divmod10', 'scan_ident']` (`>= 2` defined **and** actively called inside `compiler.goc`)
2. **Gate 2 (4-Stage Self-Hosting Bootstrap Fixed Point) — `PASS`**:
   - `python3 seed.py compiler.goc > stage1.s && gcc -no-pie stage1.s -o stage1`
   - `./stage1 compiler.goc > stage2.s && gcc -no-pie stage2.s -o stage2` (`8,760` lines)
   - `./stage2 compiler.goc > stage3.s && diff -u stage2.s stage3.s` -> **exit `0`, `0` diff bytes (`stage2.s == stage3.s`)**
3. **Gate 3 (Independent Multi-Return Runtime Harness Test) — `PASS`**:
   - `./stage2 harness_multi_ret_test.goc > harness_multi_ret_test.s && gcc -no-pie harness_multi_ret_test.s -o harness_multi_ret_bin`
   - Exercised `divmod(47, 6)`, `divmod(1234, 17)`, recursive multi-return `fib_pair(10)`, and `sum_and_max(10)` -> exact output:
     ```text
     7 5
     72 10
     55 89
     55 10
     ```

### Sustained Server Stability Metrics During Final Repair Run (`Tesla T4 High-RAM`, `CTX_SIZE=49152`)
- **Duration**: `44 min` continuous single-session Codex execution (`23` `/v1/responses` turns, `0` crashes, `0` OOMs, `0` CUDA errors).
- **Peak Context**: **`31,747` tokens** with `100%` disk prefix KV cache hits (`31,263 / 31,747` cached, `484` delta prefill tokens).
- **VRAM Headroom**: `13,061 MiB` used / `1,852 MiB` free at startup -> `13,633 MiB` used / **`1,280 MiB` free** at peak `31,747` tokens (`LLMOO_PREFILL_CHUNK=256`).
- **Throughput**: Sustained `2.34–2.37 tok/s` across `26k–31.7k` context (`~80%` of the hybrid GDDR6 + PCIe Gen3 physical wall).
