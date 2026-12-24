# llmoo

[English](README.md) | [简体中文](README_ZH.md)

> **Try WebGPU Studio Online (Zero-Install, Pure Browser WASM + WebGPU Training/Inference, IR X-Ray & 11-Level Deep Learning Academy)**:
> - **Cloudflare Pages**: [https://www.liedown.top/llmoo/?lang=en](https://www.liedown.top/llmoo/?lang=en) ([中文](https://www.liedown.top/llmoo/))
> - **GitHub Pages**: [https://protossgenius.github.io/llmoo/?lang=en](https://protossgenius.github.io/llmoo/?lang=en) ([中文](https://protossgenius.github.io/llmoo/))

`llmoo` is a lightweight, modern C++20 multi-backend deep learning inference and training framework built around the strongly-typed **`.oom`** declarative model & training DSL, a strategy-driven 6-Pass IR optimizer, zero-`ggml` multi-format model I/O, and a zero-cost multi-process model-sharing daemon.

---

## Architecture Summary

```text
  Executable .oom Scripts (arch/*.oom + arch/blocks/*.oom)
    ├─ #!/usr/bin/env llmoo · # comments · $LLMOO_ARCH imports · @use("...") · @optimize(...)
    ├─ fn arch(cfg: Config) -> Arch         (hyperparameters, weights, 8 initializers, caches)
    ├─ fn forward(a: Arch, x: ...) -> ...   (symbolic-shape tensor pipeline >> & infix math)
    └─ fn train(a: Arch, cfg: Config)       (optional declarative dataset, optimizer & checkpoints)
                      │
                      ▼
       llmoo::oom Frontend + OomLspSession (standalone oom-lsp · ProtossGenius/llmoo-nvim · Web Studio)
                      │
                      ▼
       Strategy-Driven 6-Pass IR Optimizer (compile_ir + custom block algebraic folding + IR X-Ray)
       ├─ Pass 1: Canonicalization & algebraic folding of arch/blocks/*.oom to native/fused kernels
       ├─ Pass 2: DAG Def-Use uncapped N-way same-input LINEAR hoisting
       ├─ Pass 3: Static per-op shape propagation & exact dtype_nbytes cache accounting
       ├─ Pass 4: Backward liveness Prefill last-token slicing
       ├─ Pass 5: Capability/quant-aware fusion (FusedQKV, FusedGateUp*, FusedRopeCache, FusedElemChain, @optimize)
       └─ Pass 6: Liveness memory-pool coloring + 4x–6x sparse hybrid-cache layer compaction
                      │
                      ▼
       Zero-ggml Multi-Format Model I/O (GGUF v2/v3 · Safetensors · Llama2C · LlmooNative · streaming pread)
                      │
         ┌────────────┴─────────────────────────────────────────────┐
         ▼                                                          ▼
  6 Native & Browser Compute Backends                    llmoo_server Multi-Model Daemon
   • WGPU (default: Metal/Vulkan/DX12 + Browser WASM)     • Zero-cost cross-process reuse (0 ms / 0 extra VRAM)
   • Apple Silicon MLX C++ (Metal 4 NAX + Qwen4 MTP)      • Transparent auto-proxy inside llmoo::Model
   • Google Cloud TPU (OpenXLA PJRT + StableHLO MLIR)     • 15-minute (900s) Idle TTL cache + dead-PID sweeper
   • NVIDIA CUDA (DP4A / TensorCore / CUDA Graph)         • Self-contained HTML Control Dashboard (GET / & /admin)
   • AMD ROCm / HIP (RDNA3 Wave32 + WMMA + HIP Graph)     • Full OpenAI multimodal & /v1/shared_prefix/* APIs
   • Pure CPU (zero-dependency C++20 reference backend)
```

**Core Pillars at a Glance**:
- **`.oom` Strongly-Typed DSL**: Zero C++ architecture hardcoding — all 19 model architectures (`arch/*.oom`) and reusable custom blocks (`arch/blocks/*.oom`) are executable `.oom` scripts with `#` comments, `#!llmoo` / `#!/usr/bin/env llmoo` shebangs, persistent `@use("...")` / `@use(forward)` architecture sync, `$LLMOO_ARCH` module resolution, and `@optimize(...)` schedules (`ComputeSchedule` for single-machine KV precision/fusion/prefill slicing/flash attention, `MoeSchedule` for grouped GEMM MoE, and `ServingSchedule` for ragged/paged serving).
- **6-Pass IR Optimizer & Algebraic Folding**: Automatically folds pure `.oom` custom blocks (`rmsnorm_block`, `layernorm_block`, `swiglu_act`, `dyt_norm`) into native kernels or single-pass `FusedElemChain`, inspects compiled graphs via IR X-Ray, and models hardware Roofline physical walls.
- **Zero-`ggml` Multi-Format I/O**: Native file, in-memory, and streaming `pread` support for **GGUF v2/v3**, **Safetensors**, **Karpathy `llama2.c`**, and 64B-aligned **`LlmooNative` (`.llmoo`)**.
- **6 Compute Backends**: **WebGPU (`WGPU`, default)** sharing 53 WGSL shaders across native `wgpu-native` and browser WASM, **Apple Silicon MLX (Metal 4 NAX)**, **Google Cloud TPU (OpenXLA PJRT + StableHLO)**, **NVIDIA CUDA**, **AMD ROCm/HIP**, and **CPU**.
- **`llmoo_server` Zero-Cost Model Pool + Control Console**: Multiple CLI processes transparently share resident VRAM models with **0 ms load / 0 extra VRAM**, automatic **15-minute (`900s`) idle TTL eviction**, dead-PID lease reaping, and a dark-theme bilingual HTML Control Dashboard at `http://127.0.0.1:8080/`.
- **WebGPU Studio (11-Level Academy) & Neovim IDE**: Zero-install browser IDE + 11-level interactive deep learning progression (including Lv 11 Comprehensive Usage Example with Custom Block Algebraic Folding & IR X-Ray) plus the official Neovim plugin [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim).

---

## Installation & Usage

### 1. Install on macOS & Linux (`llmoo-installer`)

`llmoo-installer` automatically detects your optimal hardware accelerator (**Apple Silicon → `mlx`**, **macOS Intel → `wgpu`**, **Linux Google TPU → `tpu`**, **Linux NVIDIA → `cuda`**, **Linux AMD ROCm → `rocm`**, **Linux Vulkan → `wgpu`**, fallback **`cpu`**), guides you step-by-step interactively (or non-interactively via CLI flags), installs itself to `<bin_dir>/llmoo-installer` on `$PATH`, and registers `LLMOO_HOME`, `LLMOO_ARCH`, `LLMOO_MODELS`, `PATH`, and zsh `alias -s oom=llmoo`.

```bash
# Interactive step-by-step installation wizard (macOS & Linux)
curl -fsSL https://github.com/ProtossGenius/llmoo/releases/latest/download/llmoo-installer.sh | bash

# Or run from a cloned repository (interactive or non-interactive with -y)
bash scripts/llmoo-installer.sh
bash scripts/llmoo-installer.sh -y --source-dir . --prefix ~/.llmoo --arch-dir ~/my_oom_arch --backend auto

# Show all installer flags & hardware detection rules
llmoo-installer -h
llmoo-installer --detect-hardware

# Check install status, update in-place, reinstall to a new dir, or uninstall
# (STRICT GUARANTEE: updating, reinstalling, and --uninstall NEVER delete models/ or weight files!)
llmoo-installer --action status
llmoo-installer --action update -y
llmoo-installer --uninstall -y
```

### 2. Direct Executable `.oom` Scripts & Stdin Piping

Once installed (with `$LLMOO_ARCH` on `$PATH`), top-level `.oom` scripts carry `#!/usr/bin/env llmoo` and execute directly like native commands, automatically loading their `@use("...")` checkpoint:

```bash
# Run an executable .oom script directly (auto-loads checkpoint from @use("..."))
qwen4.oom "Why is the sky blue?"
llama2c.oom -n 48 "Once upon a time"

# Override the @use("...") model checkpoint with -m / --model
qwen4.oom -m /path/to/another-qwen4-dir "Explain speculative decoding in 3 bullets"

# Stdin redirection and piping
qwen4.oom < prompt.txt
echo "Why is the sky blue?" | qwen4.oom

# Combine a positional instruction with piped stdin content
cat src/ir/pass.cpp | qwen4.oom "Summarize the 6 IR optimization passes in this file"
```

### 3. Unified `llmoo` CLI (`llmoo --help`)

`llmoo` is the main unified CLI for inference, `.oom` execution, daemon management, training, and inspection. *(Note: `bench_llmoo` / `llmoo bench` is the dedicated Roofline Prefill/Decode throughput benchmark tool — run `bench_llmoo --help` for benchmark flags.)*

```bash
llmoo --help                                              # Full CLI reference
llmoo run arch/llama2c.oom -n 48 "Once upon a time"       # Explicit run subcommand
llmoo --xray arch/llama2c.oom                             # Print 6-Pass IR X-Ray + Roofline wall
llmoo inspect web/assets/llama2c/stories260K.bin          # Fast <5 ms header-only model inspection
llmoo train arch/mnist_mlp.oom                            # Train declaratively from fn train(...)
llmoo bench web/assets/llama2c/stories260K.bin 64 32 3    # Delegate to bench_llmoo Roofline benchmark
```

### 4. `llmoo_server` Zero-Cost Cross-Process Reuse, 15-Min Idle Cache & HTML Dashboard

Start `llmoo_server` (with or without `--model`) to share GPU/VRAM weights across all `llmoo` CLI processes and OpenAI API clients:

```bash
# Start daemon (empty pool or preloaded model; default idle cache TTL = 900s = 15 minutes)
llmoo server --port 8080 --cache-ttl 900
llmoo server --model ~/.omlx/models/Qwen4-35B-A3B-oQ8e-mtp --port 8080 --mtp --cache-ttl 900

# Open the self-contained dark-theme HTML Control Dashboard in your browser:
#   http://127.0.0.1:8080/   (or http://127.0.0.1:8080/admin)

# Inspect loaded models, VRAM usage, client PIDs, and live TTL countdowns from terminal
llmoo status
llmoo ps

# Preload, pin, or unload models remotely
llmoo load web/assets/llama2c/stories260K.bin --pin
llmoo unload --all-idle
```

**How transparent auto-proxy works**:
1. When `llmoo_server` starts, it atomically writes `$LLMOO_HOME/server.json` (`~/.llmoo/server.json`).
2. Any desktop `llmoo` CLI or `llmoo::Model` process detects the running server (or `$LLMOO_SERVER_URL`) and acquires a session via `POST /api/v1/sessions/acquire` — **0 local GPU VRAM allocated; if the model is already loaded or in the 15-minute idle cache, reuse is instantaneous (0 ms)**.
3. When all client processes exit (or crash, detected by the background dead-PID sweeper), the model transitions to **Idle Cached** and stays hot in VRAM for **15 minutes (`900s`)** before automatically unloading to reclaim VRAM (unless **Pinned**).
4. Pass `--local` (or set `LLMOO_NO_SERVER_PROXY=1`) anytime to bypass `llmoo_server` and run strictly in-process.

### 5. Building from Source (All 6 Backends + WebAssembly)

```bash
# 1. Default WebGPU backend (macOS: brew install wgpu-native [Metal]; Linux: Vulkan)
cmake --preset wgpu-release && cmake --build --preset wgpu-release -j
ctest --test-dir build --output-on-failure

# 2. Apple Silicon MLX C++ backend (builds third_party/mlx submodule with Metal 4 NAX)
cmake --preset mlx-release && cmake --build --preset mlx-release -j
ctest --test-dir build_mlx --output-on-failure

# 3. Google Cloud TPU backend (OpenXLA PJRT dlopen("libtpu.so") + StableHLO MLIR)
cmake -S . -B build_tpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMOO_BACKEND=TPU
cmake --build build_tpu -j && ctest --test-dir build_tpu --output-on-failure

# 4. NVIDIA CUDA / AMD ROCm / Pure CPU backends
cmake --preset cuda-release && cmake --build --preset cuda-release -j
cmake --preset rocm-release && cmake --build --preset rocm-release -j
cmake --preset cpu-release  && cmake --build --preset cpu-release  -j

# 5. Browser WebAssembly + WebGPU Studio bundle (web/dist/)
bash scripts/build_web.sh

# 6. Per-backend standalone release tarballs (dist/releases/)
bash scripts/package_releases.sh --targets native --backends cpu,wgpu
```

---

## Detailed Reference

### 1. Core Features & Supported 19 Model Architectures

- **Language Models (`arch/*.oom`)**: `qwen2.oom`, `qwen3.oom` (reuses `blocks/swiglu_ffn.oom` via `block swiglu_ffn;`), `qwen3_moe.oom` (Qwen3-MoE with `@optimize(moe_ffn)` `MoeSchedule` + `@optimize(forward)` `ComputeSchedule`), `qwen3_5.oom` (64-layer 3:1 GDN + Partial-RoPE Gated Full Attention), `qwen4.oom` (4-way Hyper-Connection, 128-shard N-gram PLE with SSD offload, GDN, QSA, 256-expert Top-8 MoE, MTP speculative decoding), `muse_glimmer.oom` (Meta `Muse-Glimmer-1.5-30B` 52-layer 3:1 SWA + NoPE + ATEM tool calling), `gemma3.oom` (5:1 SWA + QK-Norm + GeGLU), `gemma4.oom`, `hunyuan.oom` (`HY-MT1.5`), `llama.oom` (Llama 3/4 & Mistral with `interleaved=true` RoPE), `llama2c.oom` (Karpathy `llama2.c` inference + Causal LM `fn train`), `deepseek_mla.oom` (DeepSeek-V2/V3/R1 MLA).
- **Multimodal & Specialized Models**: `qwen_vision.oom` (ViT), `whisper.oom` (2×Conv1D + Bidirectional Encoder + Cross-Attention ASR), `embedding.oom` (MeanPool + L2Norm), `codec_tts.oom` (TTS & voice conversion), `outetts.oom` (OuteTTS-0.2-500M Qwen2-based & Llama-OuteTTS-1.0-1B neural audio codec TTS), `image_gen.oom` (DiT text-to-image), `mnist_mlp.oom` (IDX training & inference).
- **Reusable Differentiable Custom Blocks (`arch/blocks/*.oom`)**: `swiglu_ffn.oom`, `rmsnorm_block.oom`, `layernorm_block.oom`, `swiglu_act.oom`, `dyt_norm.oom`, `adaln_zero.oom`, `sdpa_attention.oom`, `convnext_block.oom`. `arch/blocks/*.oom` is strictly reserved for 100% automatically differentiable custom operators (non-differentiable / discrete-routing operators such as `sparse_moe` stay native built-ins and are statically rejected inside `fn train` graphs by `E061`). Pass 1/5 automatically folds equivalent sub-graphs to native kernels or `FusedElemChain` with zero abstraction overhead.
- **Zero-`ggml` Multi-Format I/O (`llmoo::io`)**: Unified file, in-memory, and random-access `pread` support for **GGUF v2/v3** (`F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q4_K/Q6_K/IQ4_XS`), **Safetensors**, **`llama2.c`** (`v0`/`ak42` + `tokenizer.bin`), and **`LlmooNative` (`.llmoo`)**.
- **Plugin Dataset Loaders (`DatasetLoaderRegistry`)**: Shared across native disk and browser WASM VFS (`idx`, `token_bin`, `text_tokens`, `csv`, `jsonl`, plus custom `register_loader(...)` plugins).

### 2. `.oom` Language Quick Reference (`#`, `#!llmoo`, `$LLMOO_ARCH`, `@use`, `@optimize`)

Complete specification lives in [`OOM-AGENT.md`](OOM-AGENT.md); C++/IR internals live in [`AGENT.md`](AGENT.md).

- **Comments & Shebang**: Supports `// ...`, `/* ... */`, `# ...` line comments, and line-1 `#!llmoo` / `#!/usr/bin/env llmoo` executable shebangs.
- **3-Function Structure & Symbolic Tensor Types**: `fn arch(cfg: Config) -> Arch` (weights, 8 `init(...)` initializers, `Append`/`Ring`/`Set` caches, layer groups), `fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> ...` (symbolic batch/sequence axes `B`/`L`, wildcards `_`, leading-rank ellipsis `..`, typed mutable bindings `let mut state: f32[B, L, _] = uninit();`, pipeline `>>`, infix `+`/`-`/`*`/`/`, 27 primitive tensor ops), and optional `fn train(a: Arch, cfg: Config) -> TrainSpec`.
- **`$LLMOO_ARCH` Modular `import` & `fn arch` `block ... mapping`**: Top-level `import "blocks/swiglu_ffn.oom" [as ffn]` searches (1) VFS/LSP overlay, (2) script directory & CWD, (3) colon-separated `$LLMOO_ARCH` directories, and (4) the build-time embedded `arch/` registry. Top-level `import` does not take `mapping` (`E013`); stateful blocks (those declaring weights or caches) are instantiated inside `fn arch` or `layer` via `block <name>: <alias> [("<prefix>")] [mapping { ... }];` or shorthand `block <alias>;` (enforced by `E062`) and called in `fn forward` via `x >> b.<block>()` / `x >> a.<block>()`. Stateless imports (`swiglu_act.oom`, `sdpa_attention.oom`) remain directly callable in `fn forward`.
- **Persistent `@use("...")` & `@use(forward)` Architecture Sync**: Placed directly above `fn arch` (or directly above `fn forward` when `fn arch` is omitted; enforced by `E055`, never deleted).
  - `@use("path/to/model.gguf")`: Automatically synthesizes `fn arch` from model headers (preserving `fn forward`-referenced hyperparameters, optional weights, and caches across variant checkpoints, and folding matching layer weight subsets into `block <alias>;`), silently falls back when the weight file is absent, and reports `E056` unified diff on drift (resolvable via `--apply-use` or editor action).
  - `@use(forward)`: Reverse-infers `fn arch` declarations directly from `fn forward` (and `import`/`fn train`/helpers) via bidirectional symbolic shape unification — deriving `cfg.int`/`float`/`bool`/`int_list`/`str_list`, `head_dim`/`q_dim`/`kv_dim`, `hidden1`/`hidden2`..., `layer` groups, `block` instances, `optional` weights from `exists(...)`, `Append`/`Ring`/`Set` caches, and training `init(...)` modifiers. Existing `cfg.*` defaults, custom tensor key strings, `fallback(...)`, and `init(...)` are preserved; structural disagreements emit `E056` with unified diff (`--apply-use` updates `fn arch` while keeping `@use(forward)`).
- **`@optimize(...)` Schedules**: Separates model math from execution controls:
  - `@optimize(forward) fn tune_local(s: ComputeSchedule, a: Arch)`: Safe single-machine compute controls — `s.kv_precision("f16" | "bf16" | "f32")` (overrides `Append`/`Ring` KV cache dtype), `s.prefill_last_token_only(bool)` (controls `L > 1` prefill last-token slicing), `s.fuse_projections(bool)` (toggles QKV/parallel linear/SwiGLU/GeGLU fusion), `s.fuse_epilogues(bool)` (toggles residual+norm/RoPE+cache/linear+residual/elem-chain fusion), and `s.flash_attention(bool, block_k=64)` (records tiled attention preference and KV block size). These 5 controls are also available on `ServingSchedule` without enabling `ragged_batch`.
  - `@optimize(<moe_fn>) fn tune_moe(s: MoeSchedule, a: Arch)`: Token-bucketed grouped GEMM tiling and router/TopK fusion (`FusedMoeRouterTopK`).
  - `@optimize(forward) fn opt_serving(s: ServingSchedule, a: Arch)`: Continuous ragged batching, PagedAttention over `Append`/`Ring` caches, and `SlotState` virtualization for hybrid `Set` states with static cache-algebra checking (`E060`).
- **Neovim IDE (`ProtossGenius/llmoo-nvim`)**: Official plugin backed by zero-backend-dependency `oom-lsp` providing live diagnostics, inlay hints, cursor-only `fn arch` symbol/weight/`block` cross-reference highlighting (0 background highlights while cursor is elsewhere; vivid highlight across the active symbol and its related dimensions on hover), 7-trigger completions (including `block` aliases and `mapping` keys), persistent `@use` floating diff confirmation (`:OomSyncUse`), `gd` cross-file go-to-definition, and format-on-save.

### 3. OpenAI Multimodal HTTP API & Shared-Prefix Multi-Request

`llmoo_server` exposes full OpenAI-compatible endpoints (routing across the multi-model pool by `"model"` ID) alongside `/api/v1/*` pool management and the HTML Control Dashboard:

| Route | Purpose |
| :--- | :--- |
| `GET /`, `GET /admin` | Self-contained dark-theme bilingual HTML Control Dashboard (zero external CDNs) |
| `GET /health`, `GET /v1/models` | OpenAI health check and active model list |
| `POST /v1/responses` | OpenAI Responses API (Codex CLI compatible, Qwen XML & Muse-Glimmer ATEM tool calls, SSE) |
| `POST /v1/chat/completions` | Chat completions (dynamic templates, SSE streaming, multimodal `image_url`/`input_audio`) |
| `POST /v1/completions`, `POST /v1/embeddings` | Text completions & L2-normalized embeddings |
| `POST /v1/audio/{transcriptions,speech,voice_conversion}` | Whisper ASR, Codec-TTS PCM16 WAV synthesis, pitch/formant voice conversion |
| `POST /v1/images/generations` | DiT text-to-image (`image_gen.oom` → PNG `b64_json`) |
| `POST /v1/shared_prefix/{completions,chat/completions}` | Hydragen / Cascade Attention shared-prefix batching (saves 80%–90% KV memory) |
| `GET /api/v1/{health,models,arch_presets}` | Pool telemetry, live TTL countdowns, VRAM breakdown, `$LLMOO_ARCH` presets |
| `POST /api/v1/models/{load,unload,pin,ttl}` | Hot-load, unload (single or `all_idle`), pin/unpin, and TTL timer control |
| `POST /api/v1/sessions/{acquire,release,generate,forward,encode}` | Zero-cost cross-process session proxy protocol used transparently by `llmoo::Model` |

Example curl calls:

```bash
# Chat Completions (SSE streaming)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Count from 1 to 5."}],"max_tokens":32,"stream":true}'

# Shared-Prefix Multi-Request Completions (compute shared prefix KV once across B suffixes)
curl http://127.0.0.1:8080/v1/shared_prefix/completions \
  -H "Content-Type: application/json" \
  -d '{"prefix":"Background: France->Paris, Japan->Tokyo.\n","suffixes":["Capital of France?\nAnswer:","Capital of Japan?\nAnswer:"],"max_tokens":24}'
```

### 4. WebGPU Studio (11-Level Academy) & GitHub Pages Deployment

- **Online Studio**: [Cloudflare Pages](https://www.liedown.top/llmoo/?lang=en) | [GitHub Pages](https://protossgenius.github.io/llmoo/?lang=en)
- Built 100% client-side on Emscripten WASM + WebGPU (`wgpu_hal_wasm.cpp`), offline CodeMirror 6 (`web/vendor/codemirror6.min.js`, Vim mode `jj`/`u`/`Ctrl-r`/`gd` + hot-reload `editor.json`), offline Temml MathML, JSZip, zero-upload `File.slice` streaming `pread`, and live in-memory `OomLspSession`.
- **11-Level Deep Learning Curriculum**:
  1. **Lv 1**: Linear Transformation & Perceptron (`linear`)
  2. **Lv 2**: Multi-Layer Perceptron & ReLU (`relu`)
  3. **Lv 3**: Deep RMSNorm & Real MNIST IDX Digits (`rmsnorm`)
  4. **Lv 4**: Residual Connections, SwiGLU & `import "arch/blocks/swiglu_ffn.oom"` + `fn arch` `block ... mapping`
  5. **Lv 5**: Waveform Classification (`layernorm`, `gelu`, `add`)
  6. **Lv 6**: Train an Autoregressive Transformer from Scratch (`embedding`, `rope_neox`, `gqa_attention`, `block swiglu_ffn;`)
  7. **Lv 7 Challenge**: Karpathy `llama2.c` Story LLM (`stories260K.bin`)
  8. **Lv 8 Challenge**: Whisper ASR Speech-to-Text (`conv1d`, `bidir_attention`, `cross_attention`)
  9. **Lv 9 Challenge**: Codec-TTS Speech Synthesis & Voice Conversion
  10. **Lv 10 Challenge**: Diffusion Transformer (DiT) Text-to-Image (`128×128` RGB PNG)
  11. **Lv 11 Comprehensive Usage Example**: Custom Block Algebraic Folding & 6-Pass IR X-Ray Inspector
- **Auto-Deployment**: [`.github/workflows/pages.yml`](.github/workflows/pages.yml) builds and deploys `web/dist` automatically on push to `master`/`main` (enable `Settings -> Pages -> Source: GitHub Actions`).

### 5. Directory Structure

```text
llmoo/
├── README.md / README_ZH.md     # Bilingual documentation (English default + Chinese companion)
├── AGENT.md / OOM-AGENT.md      # Developer/IR architecture guide & complete .oom DSL manual
├── CMakeLists.txt / CMakePresets.json / Makefile
├── cmake/                       # embed_oom.py, server_and_cli.cmake, tpu_backend.cmake, detect_gpu_flags.py
├── arch/                        # 17 executable .oom model scripts + arch/blocks/*.oom reusable custom blocks
├── include/llmoo/               # core/, io/, oom/, ir/, backend/, model/, server/, media/, data/, edit/
├── src/                         # Implementation (backend/{wgpu,mlx,tpu,cuda,rocm,cpu}, server/model_pool+remote_client)
├── apps/                        # llmoo_cli.cpp (llmoo), llmoo_server.cpp, bench_llmoo.cpp, verify_qwen.cpp, train_mnist.cpp, ...
├── tools/oom_lsp/               # Standalone zero-backend .oom LSP 3.17 stdio language server
├── web/                         # Pure-frontend WebGPU Studio (WASM bridge, CodeMirror6, 11-level curriculum, demo assets)
├── scripts/                     # llmoo-installer.sh, package_releases.sh, build_web.sh, benchmark scripts
├── .github/workflows/           # pages.yml (WebGPU Studio) & release.yml (multi-OS per-backend release matrix)
├── tests/                       # GoogleTest + CTest suites across IR, .oom, I/O, backends, HTTP pool & CLI
└── third_party/                 # mlx (Metal 4 NAX submodule) & cpp-httplib (HTTP/1.1 + SSE submodule)
```

---

## Hardware Roofline Benchmarks

### 1. Apple M5 Max (`MTLGPUFamilyApple10` / Metal 400, 128 GB Unified Memory, 553.6 GB/s Sustained BW)

#### Qwen2.5-0.5B-Instruct Q8_0 (`llmoo` vs `llama.cpp`, 5-run average)

| Engine / Backend | Prefill `p=128` | Prefill `p=512` | Decode `n=64` | Decode `n=128` | Parity vs `llama.cpp` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp`** (`llama-bench`, Metal FA=1) | 13,336 tok/s (9.60 ms) | 31,789 tok/s (16.11 ms) | 485.9 tok/s (2.06 ms/tok) | 486.4 tok/s (2.06 ms/tok) | Baseline |
| **`llmoo` (GGML, MTL0)** | 12,434 tok/s (93.2%) | **31,895 tok/s (100.3%)** | 474.4 tok/s (97.6%) | 474.9 tok/s (97.6%) | `0.000000e+00` exact |
| **`llmoo` (`third_party/mlx`, Metal 4 NAX)** | **28,083–34,117 tok/s (2.1–2.6×)** | **56,497 tok/s (1.78×)** | **552.8–573.0 tok/s (+14–18%)** | **555.4–570.9 tok/s (+14–17%)** | 100% character-exact |

#### Qwen4-35B-A3B-oQ8e-mtp (`llmoo` No-MTP & MTP vs `oMLX`, 3-run average)

| Engine / Config | `p=163` Prefill | `p=163` Decode | `p=583` Prefill | `p=583 / n=128` Decode | MTP (`accept` / `tok/round`) | Resident RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llmoo` (No-MTP, PLE RAM)** | **2,623.4 tok/s** | **121.60 tok/s** | **4,596.2 tok/s** | **120.17 tok/s** | — | ~57 GiB |
| **`llmoo` (No-MTP, PLE SSD Offload)** | 2,330.4 tok/s | **118.68 tok/s** | 3,760.9 tok/s | **119.67 tok/s** | — | **~35 GiB** (-22 GiB) |
| **`llmoo` (`--mtp` Auto, PLE RAM, `--continue`)** | 2,073.8 tok/s | **134.04 tok/s** | **3,799.1 tok/s** | **151.83 tok/s** (+26.3%) | `p=583: 75.8% / 2.44` | ~58 GiB |
| **`llmoo` (`--mtp --drafts 2`, PLE RAM)** | 2,073.8 tok/s | — | **3,797.0 tok/s** | **157.16 tok/s** (+30.8%) | `p=583: 78.0% / 2.56` | ~58 GiB |
| **`llmoo` (`--mtp` Auto, PLE SSD Offload)** | — | — | 3,221.6 tok/s | **147.38 tok/s** (+23.2%) | `p=583: 75.8% / 2.44` | **~36 GiB** (-22 GiB) |
| **`oMLX` Core Engine (No-MTP, PLE RAM)** | 2,403.6 tok/s | 110.74 tok/s | 4,153.3 tok/s | 109.67 tok/s | — | ~58 GiB |

#### Apple M5 Max Full-Architecture `.oom` Physical Wall (`p=512, n=128`, 553.6 GB/s)

| Model (`.oom` Script) | Backend | Active Traffic / Tok | BW Physical Wall | Prefill | Decode | **Decode Wall %** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | MLX NAX | `530.2 MB` | `994.3 tok/s` | `42,226 tok/s` | `556.6 tok/s` | `56.0%` |
| **`HY-MT1.5-7B-8bit`** (`hunyuan.oom`) | MLX NAX | `7.60 GB` | `69.35 tok/s` | `5,030 tok/s` | **`63.95 tok/s`** | **`92.2%`** |
| **`Qwen3.5-27B-6bit`** (`qwen3_5.oom`) | MLX NAX | `19.86 GB` | `26.06 tok/s` | `1,184 tok/s` | **`25.21 tok/s`** | **`96.7%`** |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`qwen4.oom`, No-MTP, PLE SSD) | MLX NAX | `3.35 GB` | `150.28 tok/s` | `3,559 tok/s` | **`118.88 tok/s`** | **`79.1%`** (~95% 8-bit qmv) |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`qwen4.oom`, `--mtp --continue`) | MLX NAX | `3.35 GB` | `148.38 tok/s` | `2,998 tok/s` | **`164.80 tok/s`** | **`111.1%`** (`2.91 tok/round`) |

### 2. AMD Radeon RX 7900 XTX (24 GB `gfx1100`, ROCm 7.1, 816.0 GB/s Wall)

Detailed report: [`reports/amd_7900xtx_24gb_rocm_phys_wall.md`](reports/amd_7900xtx_24gb_rocm_phys_wall.md).

| Model (`.oom`) | VRAM / Active Traffic | Decode Wall | `llmoo` Prefill | `llama.cpp` Prefill | `llmoo` Decode | **Wall %** | `llama.cpp` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Q8_0`** (`qwen2.oom`) | `0.63 GiB` / `500.8 MB` | `1,551.6 tok/s` | **`26,821.7` (+46.5%)** | `18,306.1` | **`615.1` (+36.6%)** | `39.6%` | `450.2` |
| **`Llama-3.2-3B-Q8_0`** (`llama.oom`) | `3.19 GiB` / `3,255.9 MB` | `238.5 tok/s` | **`4,006.9` (+5.0%)** | `3,814.7` | `153.9` | `64.5%` | `163.8` |
| **`Qwen3-8B-Q4_K_M`** (`qwen3.oom`) | `4.68 GiB` / `4,455.4 MB` | `174.3 tok/s` | `2,029.1` | `3,369.1` | `104.8` | `60.1%` | `124.6` |
| **`DeepSeek-R1-Distill-Qwen-14B-Q4_K_M`** (`qwen2.oom`) | `8.37 GiB` / `8,148.4 MB` | `95.4 tok/s` | `1,148.1` | `1,783.9` | `64.8` | **`68.0%`** | `75.5` |
| **`Gemma-3-27B-it-Q6_K_L`** (`gemma3.oom`, `p=64`) | `20.96 GiB` / `21,459.4 MB` | `36.2 tok/s` | `306.1` | `484.8` | **`29.2`** | **`80.8%`** | `32.9` |

### 3. NVIDIA L4 24 GB (`sm_89`) / T4 16 GB CUDA Physical Wall & Codex GoC Bootstrap

Detailed report: [`reports/colab_cuda_muse_glimmer_and_goc_bootstrap.md`](reports/colab_cuda_muse_glimmer_and_goc_bootstrap.md).

| Model (`.oom`) | Size / Active Traffic | Decode Wall (`264 GB/s`) | Prefill (`p=512`) | Decode (`n=128`) | **Decode Wall %** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.oom`) | `0.68 GB` / `500.8 MB` | `502.06 tok/s` | `34,052.54 tok/s` | **`371.90 tok/s`** | **`74.1%`** |
| **`Qwen3-8B-Q4_K_M`** (`qwen3.oom`) | `5.03 GB` / `4,455.4 MB` | `56.40 tok/s` | `1,869.79 tok/s` | **`46.41 tok/s`** | **`82.3%`** |
| **`Meta Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`muse_glimmer.oom`) | `15.69 GB` / `14,225.7 MB` | `17.69 tok/s` | `563.17 tok/s` | **`14.62 tok/s`** | **`82.6%`** |

### 4. Shared-Prefix Multi-Request (Apple M5 Max, Qwen2.5-0.5B Q8_0, MLX Hydragen Cascade, `G=64 tok/req`)

| Prefix `P` | Batch `B` | Shared KV | Independent KV | **KV Savings** | Shared Total | Indep Total | **Speedup** | **Aggregate Decode** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `8` | `13.41 MB` | `55.41 MB` | **75.8%** | `240.0 ms` | `1,003.0 ms` | **4.18×** | `2,325.7 tok/s` |
| `512` | `16` | **`20.81 MB`** | `110.81 MB` | **81.2%** | **`228.8 ms`** | `2,041.2 ms` | **8.92×** | **`4,832.7 tok/s`** |
| `1024` | `16` | **`26.81 MB`** | `206.81 MB` | **87.0%** | **`272.4 ms`** | `2,341.3 ms` | **8.60×** | **`4,305.2 tok/s`** |
| `2048` | `16` | **`38.81 MB`** | `398.81 MB` | **90.3%** | **`348.7 ms`** | `2,704.9 ms` | **7.76×** | **`3,559.1 tok/s`** |
