# OOM-AGENT.md — `.oom` Language Manual for AI Agents & Developers

This manual is the authoritative reference for authoring, debugging, importing, and training neural network models with **`llmoo`'s `.oom` DSL**. It is designed to be read both by AI coding agents and by human engineers (and is bundled read-only into `llmoo` Web Studio's virtual filesystem).

---

## 1. Overview & Design Philosophy

`.oom` is a **strongly-typed, statically shape-checked declarative computation-graph DSL** that separates model specification from backend execution:

1. **Zero C++ Hardcoding**: Every model architecture in `llmoo` (from MNIST MLPs to Llama, Qwen2/3/3.5/4, Gemma 3/4, DeepSeek MLA, Muse-Glimmer, Whisper, ViT, and `llama2.c`) is written in `.oom`.
2. **Static Symbolic Shape Verification**: Before any GPU buffer or weight file is touched, the `.oom` typechecker verifies dtypes, tensor ranks, symbolic feature dimensions (`a.n_embd`, `n_head * head_dim`), cache modes, mutability, and training configurations — and `oom-lsp` surfaces these errors live with Rust/Clang-style diagnostics and `= hint:` fix suggestions.
3. **Zero-Overhead Modular Composition (`import`)**: Reusable sub-graphs (`import "blocks/swiglu_ffn.oom"`) inline directly into the parent SSA IR so `compile_ir(...)` fuses across module boundaries (`FusedResidualNorm`, `FusedGateUpSwiGLU`, `FusedQKV`, `FusedRopeCache`, and Liveness memory aliasing).
4. **Unified Inference + Training**: A single `.oom` file can define:
   - `fn arch(cfg: Config) -> Arch` (required) — hyperparameters, weights, prefixes, caches, layer groups.
   - `fn forward(a: Arch, ...) -> dtype[dims...]` (required) — forward computation graph.
   - `fn train(a: Arch, cfg: Config) -> TrainSpec` (**optional**) — extensible dataset, optimizer, loss, logging, and multi-format checkpoint configuration. Existing inference-only `.oom` files remain 100% valid without `fn train`.

---

## 2. File Structure & Syntax Basics

```oom
#!/usr/bin/env llmoo                    # Optional line-1 shebang for direct execution (chmod +x)

@arch("my_model", "my_model_alias")     // Optional architecture registry name(s)
@config(llm_end_flag, "<|im_end|>", "<|endoftext|>") // Optional: model-level LLM end/stop flags (header directive)

import "blocks/swiglu_ffn.oom"          // Optional sub-graph module imports (resolves local + $LLMOO_ARCH + embedded)

@use("models/qwen2.5-0.5b.gguf")        // Optional: persistent model header link (strictly directly above fn arch; NEVER deleted!)
fn arch(cfg: Config) -> Arch {
    // The following code is generated from @use; please do not modify.
    ...
}

fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, a.n_vocab] { // Required: typed forward computation graph
    ...
    return logits;
}

fn train(a: Arch, cfg: Config) -> TrainSpec { // Optional: declarative training spec
    ...
    return train_spec(...);
}
```

> **Default 3-Function Skeleton**: Creating a new `*.oom` file with the [`ProtossGenius/llmoo-nvim`](https://github.com/ProtossGenius/llmoo-nvim) Neovim plugin (or calling `default_oom_skeleton()` in C++/Web Studio) populates a valid zero-diagnostic 3-function template (`@arch`, `fn arch`, `fn forward`, `fn train`).

### Comments, Shebang Execution & Literals
- Line comments: `// ...` and `# ...` (outside strings and `/* ... */`)
- Executable shebang (line 1): `#!/usr/bin/env llmoo` or `#!llmoo` — with `chmod +x` and `$LLMOO_ARCH` on `$PATH`, run scripts directly:
  - `qwen4.oom "Why is the sky blue?"` (auto-loads `@use("...")` checkpoint, transparently reusing `llmoo_server` if running!)
  - `qwen4.oom -m /path/to/model.gguf "Hello"` (overrides `@use("...")`)
  - `qwen4.oom < prompt.txt` / `echo "Hello" | qwen4.oom` / `cat foo.cpp | qwen4.oom "Explain this"` (stdin redirection & piping)
- `$LLMOO_ARCH` module resolution: `import "blocks/..."` searches (1) VFS/LSP overlay, (2) script dir & CWD, (3) colon-separated `$LLMOO_ARCH` dirs (matching both `<dir>/<path>` and stripped `arch/` prefix), and (4) build-time embedded `arch/`.
- `@optimize(...)` schedules: optional `@optimize(forward)` (`ComputeSchedule` for single-machine KV precision, prefill last-token slicing, projection/epilogue fusion, and flash attention `block_k`; or `ServingSchedule` for continuous ragged batching and paged KV / slot-state virtualization) and `@optimize(<moe_fn>)` (`MoeSchedule` for custom MoE grouped GEMM + router/TopK fusion).
- **`@config(llm_end_flag, "flag1", "flag2", ...)`** (Top-Level Header Directive): Declares default LLM end/stop tokens and multi-token text stop sequences directly in `.oom` files:
  - Placed in the top-level module header (before/after `@arch(...)` and `import`, and **above** `@use(...)` so `@use` remains directly above `fn arch`). Multiple `@config(llm_end_flag, ...)` directives merge & deduplicate in order, optional trailing commas are accepted, and `@use` sync / `--apply-use` always preserves `@config(...)` untouched.
  - **Zero-overhead single-token promotion**: Any flag string matching an exact vocabulary token (e.g. `"<end_of_turn>"` -> `106` in Gemma 3, `"<|im_end|>"` -> `151645` in Qwen, `"<|eot_id|>"` -> `128009` in Llama 3) or exact single-token `tokenizer.encode(flag, false)` roundtrip is promoted into `cfg.eos_ids` and `CompiledIR::eos_ids` so GPU/MLX/CPU greedy decode loops stop immediately.
  - **Multi-token & arbitrary text stop enforcement**: All configured flags are propagated from `OomModule` -> `ModelIR::llm_end_flags` -> `ModelConfig["llm_end_flags"]` and merged into default `stop_sequences` with holdback truncation (preventing any stop-flag leakage) across `Model::generate`, `Model::generate_stream`, `llmoo` CLI, OpenAI HTTP server, and Web Studio (`llmoo_compute_text` & `llmoo_compute_tokens`).
- Block comments: `/* ... */`
- Strings: double quotes `"..."` with `\n`, `\t`, `\r`, `\\`, `\"` escapes (do **not** use single quotes `'...'`)
- Numbers: integers (`42`, `-1`), floats (`0.002`, `1e-5`, `2.5e3`)
- Booleans: `true`, `false`
- Lists: string arrays `["loss", "accuracy"]`, integer arrays `[28, 28]`, float arrays `[0.1307, 0.3081]` (trailing commas allowed in multi-line lists and function calls)

### Operators & Control Flow
- **Tensor pipeline**: `lhs >> op(arg0, arg1, key=val)` (left-associative; **always** pipe tensors into operators with `>>`, never write `linear(x, a.w)`!)
- **Bindings & Typed Mutable Slots (`let mut ... : f32[B, L, _]`)**:
  - Immutable: `let h = x >> linear(a.w1);`
  - Mutable: `let mut x = tokens >> embedding(a.token_embd);` then `x = ... >> add(x);`
  - Explicit annotation: `let h: f32[B, a.hidden1] = x >> linear(a.w1);` or `let data: DatasetSpec = dataset(...);`
  - Uninitialized typed mutable tensor slot (for loop-carried or branch-assigned state where a trailing or sequence axis is resolved dynamically): `let mut ple_tok: f32[B, L, _] = uninit();` or `let mut last_k: f32[B, _, a.kv_dim] = uninit();`
  - Tuple destructuring: `let (q, k, v) = qkv >> split(3);`
- **Control flow**:
  - `for l in 0..a.n_layer { ... }` (half-open integer range `[start, end)`)
  - `if cond { ... } else if cond2 { ... } else { ... }`
  - Ternary expression: `cond ? then_expr : else_expr`
- **Scalar & infix tensor operators**:
  - Scalar operators: `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `!`, unary `-`, string concatenation `"a" + "b"`.
  - **Infix tensor arithmetic (`+`, `-`, `*`, `/`, unary `-`)**: Works directly on float tensors with automatic broadcasting (`[.., D]` with `[.., D]`, `[.., 1]`, `[D]`, `[1]`, scalar `int`/`float`, or 1D `weight`), e.g.:
    ```oom
    let inv_rms = (x >> sqr() >> reduce_mean(axis=-1, keepdim=true) + a.eps) >> rsqrt();
    return (x * inv_rms) * a.norm_w;
    ```
  - Pipeline operator `>>` binds tighter than `*`/`/` and `+`/`-`, so `x >> sqr() >> reduce_mean(...) + a.eps` and `((x * a.alpha) >> tanh()) * a.gamma + a.beta` parse naturally.

---

## 3. Type System & Symbolic Shape Inference

### Tensor Types (`dtype[dim0, dim1, ...]`), Symbolic `B`/`L` Axes & Leading-Rank Ellipsis (`..`)
In `.oom`, multi-dimensional tensors are written directly as **symbolic tensor types `dtype[dim0, dim1, ...]`** (for example `f32[B, L, a.n_embd]`, corresponding conceptually to `Tensor<dtype, rank>`):
- **Symbolic `B` and `L` input dims**: Free uppercase axis symbols `B` (batch size) and `L` (sequence length) in `fn forward` parameters and return types propagate statically through every operator (for example `tokens: i32[B, L]` -> `embedding(a.token_embd)` -> `f32[B, L, a.n_embd]` -> `linear(a.output)` -> `f32[B, L, a.n_vocab]`). Use `_` where a sequence/feature dimension varies dynamically across ops (e.g. `f32[B, _, a.n_vocab]` after strided `conv1d` or `let mut buf: f32[B, L, _] = uninit();`).
- Rank-1 `Tensor<i32, 1>`: `i32[L]`
- Rank-2 `Tensor<f32, 2>`: `f32[B, a.in_dim]` (e.g., MLP batch inputs/logits)
- Rank-2 `Tensor<i32, 2>`: `i32[B, L]` (e.g., batched token IDs)
- Rank-3 `Tensor<f32, 3>`: `f32[B, L, a.n_embd]` (hidden states) and `f32[B, L, a.n_vocab]` (Transformer logits)
- **Rank-polymorphic leading ellipsis `..`**: `f32[.., a.n_embd]` (valid **only** as the first dimension token in tensor annotations, never in `weight` shapes). `..` matches zero or more leading dimensions (`[D]`, `[B, D]`, `[B, L, D]`, `[B, H, L, D]`). When an imported submodule declares `f32[.., a.n_embd] -> f32[.., a.n_embd]`, calling it with `f32[B, 64]` captures `[B]` and returns `f32[B, 64]`, while calling it with `f32[B, L, 32]` captures `[B, L]` and returns `f32[B, L, 32]` — still validating that trailing fixed dimensions (like `a.n_embd`) match!

`oom-lsp` surfaces concrete domain types directly in completions, hovers, and symbols (e.g. `[2D Tensor]`, `[3D Tensor]`, `[N-D Tensor]`, `[2D Weight]`, `[Quant 2D Weight]`, `[KV Cache]`, `[LayerStack]`, `[Initializer]`, `[Op]`, `[Model File]`, `[Folder]`) alongside exact symbolic shapes like `f32[B, L, a.n_embd]` or `f32[.., a.n_embd]`.

#### Supported Element DTypes
| DType | Description | Trainable? |
| :--- | :--- | :---: |
| `f32` | 32-bit IEEE float (default for activations & trainable weights) | Yes |
| `f16` | 16-bit IEEE half float (common for KV caches & weights) | Yes |
| `bf16` | 16-bit bfloat16 | Yes |
| `i32`, `i64` | Signed integers (token ID inputs to `embedding()`) | N/A |
| `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q4_k`, `q6_k`, `iq4_xs` | Quantized weight formats | Only if `frozen` (E051 otherwise) |

#### Weight Layout Convention (`llmoo` / GGML)
- **2D Linear weight**: `[in_features, out_features]` — e.g. `weight w1("fc1.weight"): f32[784, 128];` transforms `f32[B, 784]` to `f32[B, 128]`.
- **2D Embedding weight**: `[n_embd, n_vocab]` — e.g. `weight token_embd("token_embd.weight"): f32[n_embd, n_vocab];` transforms `i32[B, L]` to `f32[B, L, n_embd]`.
- **1D Bias / Norm weight**: `[dim]` — e.g. `weight b1("fc1.bias"): f32[128];`.
- **3D Conv1D weight**: `[c_in, kernel_size, c_out]`.

#### Symbolic Dimensions & Automatic Type Inference
- **Explicit inputs & outputs**: `fn forward` parameters and return type MUST declare explicit tensor types (`dtype[dims...]`).
- **Full inference inside bodies**: Intermediate `let` bindings inside `fn arch`, `fn forward`, and `fn train` infer their exact types and symbolic shapes automatically (displayed as LSP inlay hints like `let h1: f32[B, hidden1] = ...`).
- **Dimension expressions**: Dimensions can be integer literals (`784`), arch variables (`a.n_embd`), arithmetic (`n_head * head_dim`), free symbolic axes (`B`, `L`), or wildcards (`_` or `_(default_expr)`).

#### Non-Tensor Built-in Types
| Type | Where Used |
| :--- | :--- |
| `Config` | Parameter of `fn arch(cfg: Config)` and `fn train(a: Arch, cfg: Config)` |
| `Arch` | Return type of `fn arch`, parameter of `fn forward` and `fn train` |
| `Layer<name>` | Indexed layer group `let b = a.blk[l];` |
| `weight<T[...]>`, `prefix`, `Append/Ring/Set<T>[len, dim]` | Declared inside `fn arch` |
| `int`, `float`, `bool`, `string`, `int[]`, `float[]`, `string[]` | Scalars and arrays |
| `DatasetSpec`, `OptimizerSpec`, `CheckpointSpec`, `TrainSpec` | Strongly-typed spec values inside `fn train` |

---

## 4. `import` Modular Sub-Graph Operators & `fn arch` `block` Instantiation

Reusable sub-graphs live in separate `.oom` files (e.g. the unified rank-polymorphic `arch/blocks/swiglu_ffn.oom`) and are imported at top level **without** weight mapping:

```oom
import "<path.oom>" [as <alias>]
```

- **No `mapping` on top-level `import` (`E013`)**: Weight key remapping and sub-block instantiation belong inside `fn arch` via `block` declarations. Writing `import "..." mapping { ... }` emits diagnostic **`E013`** (`"Weight 'mapping' is not allowed on 'import'; declare 'block <name>: <alias> mapping { ... };' inside 'fn arch'"`).
- **Resolution order**:
  1. Session virtual files (Browser WASM VFS / `OomLspSession::set_virtual_file`, trying relative to current dir first, then workspace root `/workspace/` or `/`, plus `arch/` prefixes)
  2. Absolute path on disk
  3. Relative to the importing `.oom` file's directory
  4. Colon-separated `$LLMOO_ARCH` directories
  5. Build-time embedded `arch/**/*.oom` virtual registry (supports both `"blocks/swiglu_ffn.oom"` and `"arch/blocks/swiglu_ffn.oom"`)
  6. Workspace-relative path / local `arch/<path>` fallback
- **`as <alias>` (optional)**: Defaults to the filename stem (e.g. `"blocks/swiglu_ffn.oom"` -> `swiglu_ffn`) **only if** the stem is a valid `.oom` identifier (`[A-Za-z_][A-Za-z0-9_]*`, not a keyword or dtype). Filenames with hyphens or leading digits (`"my-block.oom"`, `"2layer.oom"`) **must** specify `as <alias>` explicitly (otherwise `E013`).
- **First-class `block` declaration inside `fn arch` and `layer`**:
  Valid both at top-level of `fn arch(...)` body and inside `layer <L>[<count>]("<layer_prefix>") { ... }`:
  ```oom
  // Named form:
  block <inst_name>: <imported_alias> [("<sub_prefix>")] [mapping { "<block_weight_key>": "<target_weight_key>", ... }];
  // Shorthand form (inst_name == imported_alias):
  block <imported_alias> [("<sub_prefix>")] [mapping { "<block_weight_key>": "<target_weight_key>", ... }];
  ```
  - **Stateful vs. stateless imports (`E062`)**:
    - Any imported `.oom` module that declares at least one `weight` or `cache` in its `fn arch` (e.g. `swiglu_ffn`, `rmsnorm_block`, `layernorm_block`, `dyt_norm`, `adaln_zero`, `convnext_block`) **must** be instantiated via `block` in the caller's `fn arch` before being invoked in `fn forward` (otherwise **`E062`**).
    - Stateless imported modules with `0` weights and `0` caches (e.g. `swiglu_act.oom`, `sdpa_attention.oom`) remain directly callable in `fn forward` without requiring a `block` declaration.
  - **3-step key resolution**: For each weight/cache `w` (default key `k0`) declared in `<imported_alias>`'s `fn arch`:
    1. Look up `k0` (or `w.name`) in the `block`'s `mapping`; `k1 = mapped_to` if present, else `k0` (unknown source keys emit **`E044`** anchored at the bad key span).
    2. Prepend `sub_prefix` if provided: `k2 = sub_prefix + k1`.
    3. If declared inside `layer L[N]("layer_prefix")`, prepend `layer_prefix` (unless `k2` already starts with `layer_prefix`): `k_final = layer_prefix + k2`.
  - **Unknown alias / duplicate name (`E062`)**: Referencing an unimported `<imported_alias>` or declaring a duplicate block/member name in the same scope emits **`E062`**.
  - **Calling a `block` in `fn forward`**:
    - Layer-scoped block (`layer blk[n_layer]("blk.{l}.") { block swiglu_ffn; }` or `block ffn: swiglu_ffn ...;`, with `let b = a.blk[l];`):
      - Member call: `x >> b.swiglu_ffn(...)` / `x >> b.ffn(...)`
      - Operator-style call (when unambiguous): `x >> swiglu_ffn(b, ...)` / `x >> swiglu_ffn(l, ...)` / `x >> swiglu_ffn(b.ffn, ...)`
    - Top-level `fn arch` block (`block ffn: swiglu_ffn mapping { "ffn_norm.weight": "res.{b}.norm.weight", ... };`):
      - Both `x >> a.ffn(...)` and `x >> ffn(...)` are supported, expanding enclosing `{l}` / `{b}` loop variable placeholders in mapped keys when called inside a `for` loop.
- **Parent `fn arch` Scalar `let` Inheritance & Call-Site Overrides**:
  When typechecking and compiling an imported submodule, `cfg.int("key", default)` / `cfg.float(...)` / `cfg.bool(...)` / `cfg.str(...)` resolve in strict priority order:
  1. **Call-site named scalar overrides**: e.g. `x >> b.swiglu_ffn(n_embd=64, n_ff=128)`
  2. **Parent `fn arch` `let` scalar bindings**: e.g. if parent `fn arch` declares `let n_embd = 64; let n_ff = 128;`, then `arch/blocks/swiglu_ffn.oom`'s `cfg.int("n_embd", 2560)` automatically resolves to `64` and `cfg.int("n_ff", 9728)` to `128` in both compiler and LSP typechecker.
  3. **Model metadata `Config` (`cfg`)**
  4. **Submodule fallback default** (`2560` / `9728`)
- **Unified `arch/blocks/swiglu_ffn.oom` across 2D & 3D graphs**:
  `arch/blocks/swiglu_ffn.oom` declares `fn forward(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd]` with sensible `init(...)` defaults (`ones`, `he_normal`, `he_normal`, `xavier_uniform`), so the exact same block can be reused seamlessly in 2D MLP/ResNet graphs (`f32[B, 64]`), 3D Transformers (`f32[B, L, a.n_embd]`), and training pipelines.
- **Loop `block ... mapping`, Prefix Composition, Cache Scoping, & `W002`**:
  - **All enclosing loop variables**: Every active enclosing `for <var> in ...` loop variable is interpolated via `{<var>}` (e.g. `{b}`, `{s}`, `{l}`) in `block` prefixes, `mapping` targets, and call-site prefix strings; `{l}` also expands to the innermost active loop variable for backwards compatibility.
  - **Prefix remap**: Trailing `.` or `*` matches prefixes (`"ffn_": "mlp_"` or `"blk.*": "vision.blk.*"`).
  - **Looped `cache` scoping**: Imported `cache` declarations inside loops apply the exact same layer/block prefix and `{<loop_var>}` interpolation as weights, ensuring per-layer distinct cache keys.
  - **Static warning `W002`**: Invoking a top-level stateful `block` inside a `for <var> in ...` loop with **no** layer/prefix argument AND no `{<var>}`/`{l}` placeholder in its `block` prefix/`mapping` emits **`W002`** warning that all iterations will share identical weights/caches.
- **LSP Go-to-Definition, Hover, Completion & Cursor-Only `oom/archHighlights`**:
  - Cursor on `import "blocks/swiglu_ffn.oom"` path string -> jumps to imported file at `line 0, col 0`.
  - Cursor on `<alias>` in `block ffn: swiglu_ffn` (or shorthand `block swiglu_ffn;`) or on a stateless imported op call -> jumps directly to the imported `.oom` file (`fn forward`).
  - Cursor on `b.ffn` / `a.ffn` / `ffn` call in `fn forward` -> jumps to the `block` declaration in `fn arch`; hovering displays all expanded mapped weight/cache keys.
  - Cursor on `a.<weight_or_let>`, `b.<layer_weight>`, or `fallback(w)` -> jumps to the declaration in `fn arch`.
  - Cursor on a local variable (`let`, `for` index, function param) -> jumps to its declaration in the current function.
  - Completion suggests `block` inside `fn arch`/`layer`, imported aliases after `block ` / `block <name>: `, and source weight/cache keys inside `mapping { "`.
  - `oom/archHighlights` tracks `fn arch` parameters, weights, and `block` declarations/uses (`b.swiglu_ffn`, `a.ffn`, `ffn`, `swiglu_ffn(b)`) linked bidirectionally with the parent `fn arch` dimension `let` variables (`n_embd`, `n_ff`, `n_layer`, etc.). In `llmoo-nvim`, arch highlighting is strictly cursor-only: 0 background extmarks appear while idle, and moving the cursor onto an arch parameter, weight, or `block` symbol paints vivid highlights across all occurrences of that symbol and its related symbols.
- **Zero-cost fusion & ParamSpec collection**: Imported blocks inline directly into the parent `GraphBuilder` and automatically emit `ParamSpec`s during `extract_oom_param_specs(...)` / `Model::init_empty(...)`. `@use("...")` expands `block` declarations during sync comparison (preventing false `E056`) and folds matching layer weight subsets (such as `ffn_norm`/`ffn_gate`/`ffn_up`/`ffn_down`) into `block <alias>;` when synthesizing `fn arch` for scripts with top-level `import`s.

---

## 5. `fn arch(cfg: Config) -> Arch`, `@use("...")` Auto-Synthesis & Weight Initializers

### 5.1 Persistent `@use("...")` Model-Header Sync (Strict Placement, Never Deleted)

Place **`@use("<model_path>")`** **directly above `fn arch(cfg: Config) -> Arch {`** (or at top-level right before `fn forward` / EOF when `fn arch` has not been written yet; no `import` or `@arch` may appear between `@use` and `fn arch`, and `@use` is forbidden inside `fn arch { ... }` -> **`E055`**):

```oom
@arch("llama2c")

@use("models/llama2c/stories260K.bin")
fn arch(cfg: Config) -> Arch {
    // The following code is generated from @use; please do not modify.
    ...
}
```

- **Fast header-only inspection**: `inspect_model_metadata_file` / `inspect_model_metadata_memory` / `inspect_model_metadata_pread` reads only headers/metadata (zero weight-tensor payload copies) across **GGUF v2/v3**, **Safetensors** (single & sharded directories), **Llama2C** (`v0`/`v1`/`v2` `.bin`), and **LlmooNative** (`.llmoo`) — inspecting a 645 MB GGUF takes only a few milliseconds.
- **Persistent `@use` lifecycle (`sync_oom_use_directive` & JSON-RPC `oom/syncUse`)**:
  - **`@use("...")` is NEVER deleted** — every sync/synthesis preserves `@use("...")` on the line directly above `fn arch` and emits the mandatory English guard comment `// The following code is generated from @use; please do not modify.` on the first line inside `fn arch`.
  - **Missing target (`MissingTarget`)**: If the `@use` path does not exist on disk or VFS, `@use` is **ignored cleanly** and existing `fn arch` is compiled normally (`E057` is emitted only if `fn arch` is also missing/empty). Corrupted existing files emit `E020`.
  - **Auto-insert (`Inserted`)**: If the target exists and `fn arch` is absent/empty, `fn arch` is synthesized automatically directly below `@use`.
  - **Conflict (`Conflict` -> `E056`) & `--apply-use`**: If the target exists and current `fn arch` differs from `synthesize_arch_fn_from_model(meta)` (comparing canonical tokens, ignoring comments/whitespace), compilation and LSP emit **`E056`** with a unified diff and hint `pass '--apply-use' to ignore this conflict and apply latest @use`:
    - **CLI**: Pass `--apply-use` (`verify_qwen`, `bench_llmoo`, `llmoo_server`, `train_mnist`, `llmoo_shared_prefix`) to overwrite `fn arch` with the latest `@use` header (keeping `@use`) and compile cleanly.
    - **Neovim (`ProtossGenius/llmoo-nvim`)**: Auto-syncs via `oom/syncUse` on `InsertLeave`, debounced `TextChanged` (400ms), `BufWritePre`, and `:OomSyncUse` (`:OomSyncUse!` force-applies). On conflict, opens a bordered floating unified-diff preview (`a` Apply, `k` Keep without re-popping until edited, `q`/`<Esc>` Close) plus LSP CodeAction `"Apply latest @use(...) to fn arch (keep @use)"`.
    - **All 19 top-level `arch/*.oom` files** follow this persistent `@use("models/...")` convention verbatim.

### 5.1b `@use(forward)` — Reverse-Inferring `fn arch` Directly from `fn forward`

Place **`@use(forward)`** directly above `fn arch` (or directly above `fn forward` when `fn arch` is absent; uses the exact same `E055` placement rules and is never deleted):

```oom
@arch("my_mlp")

@use(forward)
fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    let h = x >> linear(a.w1, a.b1) >> relu();
    return h >> linear(a.w2, a.b2);
}
```

- **Bidirectional symbolic constraint solver (`synthesize_arch_fn_from_forward`)**:
  - Collects config scalars/lists from `a.<field>` reads (`cfg.int`, `cfg.float`, `cfg.bool`, `cfg.int_list`, `cfg.str_list`), imported stateful `.oom` block requirements, and `fn train`. Emits derived bindings (`head_dim = cfg.int("head_dim", n_embd / max(1, n_head))`, `q_dim = n_head * head_dim`, `kv_dim = n_head_kv * head_dim`) when `n_head`/`head_dim`/`n_head_kv` appear in `rope_neox` or `gqa_attention`.
  - Unifies tensor feature dimensions forward from `fn forward` inputs and backward from the return type, residual `add(...)`, norms (`rmsnorm`/`layernorm`/`groupnorm`), `rope_neox`, `gqa_attention`, `split(N)`, `conv1d`/`conv2d`, and chained `linear(...)` calls (introducing `hidden1`, `hidden2`, ... for unconstrained intermediate linear dimensions).
  - Synthesizes `layer <name>[<bound>]("<name>.{l}.")` groups, `block <inst>: <alias>;` / `block <alias>;` instances for imported stateful blocks, `optional` weights from `exists(...)`, `Append`/`Ring`/`Set` caches from `cache_append`/`cache_ring`/`cache_set`, `prefix` declarations for composite ops, and `init(...)` initializers when `fn train` is present.
- **Sync & preservation (`sync_oom_use_directive`)**:
  - Emits the guard comment `// The following code is generated from @use(forward); please do not modify.` inside `fn arch`.
  - Preserves existing `cfg.int`/`cfg.float`/`cfg.bool` literal defaults, custom tensor key strings `"..."`, `fallback(...)`, and `init(...)` on matching declarations. Emits `E056` with a unified diff only when declarations, layers, blocks, caches, optionality, or symbolic shapes structurally disagree with `fn forward`; `--apply-use` (or editor sync) updates `fn arch` while preserving `@use(forward)`.
  - In `oom-lsp`, typing `@use(` offers `forward` completion alongside file path completion inside `@use("...")`.

### 5.1c Safe Single-Machine `@optimize(forward)` (`ComputeSchedule`)

Attach **`@optimize(forward)`** with a `ComputeSchedule` parameter to tune single-machine compilation and memory/fusion tradeoffs without enabling multi-tenant ragged serving:

```oom
@optimize(forward)
fn tune_local(s: ComputeSchedule, a: Arch) {
    s.kv_precision("f16");              // "f16" | "bf16" | "f32" override for Append/Ring KV caches
    s.prefill_last_token_only(true);    // toggle L > 1 prefill last-token slicing before final norm + lm_head
    s.fuse_projections(true);           // toggle FusedQKV, FusedParallelLinear, FusedGateUpSwiGLU, FusedGateUpGeGLU
    s.fuse_epilogues(true);             // toggle FusedResidualNorm, FusedRopeCache, FusedLinearResidual, FusedElemChain
    s.flash_attention(true, block_k=64);// record tiled attention preference and KV block_k tile size
}
```

All 5 `ComputeSchedule` methods can also be called on `ServingSchedule` inside `@optimize(forward)` without enabling `ragged_batch`. Their active settings are exported in `CompiledIR::compute_schedule`, `format_compiled_ir_xray_json(compiled)`, and `explain_ir_optimization(compiled)`.

### 5.2 `Config` Methods
- `cfg.int("key", default)` -> `int`
- `cfg.float("key", default)` -> `float`
- `cfg.bool("key", default)` -> `bool`
- `cfg.str("key", default)` -> `string`
- `cfg.int_list("key")` -> `int[]` (supports `.len()`, `.contains(x)`, `[i]`)
- `cfg.str_list("key")` -> `string[]` (supports `.len()`, `.contains(s)`, `[i]`)
- `cfg.has("key")` -> `bool`

### 5.3 Declarations Inside `fn arch`
1. **Scalar constants**: `let kv_dim = n_head_kv * head_dim;`
2. **Top-level weights**:
   ```oom
   weight w1("fc1.weight"): f32[in_dim, hidden1] init(he_normal);
   weight output("output.weight"): f32[n_embd, n_vocab] fallback(token_embd);
   weight bias("attn_q.bias"): f32[q_dim] optional;
   weight backbone("enc.weight"): f32[d, d] frozen;
   ```
   - Modifiers (combinable in any order): `optional`, `frozen`, `fallback(<other_weight>)`, `init(<initializer>)`.

### 5.4 Supported `init(...)` Weight Initializers (All 8 Backends-Aligned)

Typing `init(` in Neovim or Web Studio immediately triggers completion for all 8 initializers (implemented consistently across `WGPU`, `MLX`, `CPU`, `CUDA`, and `ROCm` backends):

| Initializer | Distribution / Value | Recommended Use |
| :--- | :--- | :--- |
| **`he_normal`** | $\mathcal{N}(0, \sqrt{2 / \text{fan\_in}})$ | Kaiming normal; best for `relu` / `silu` / `swiglu` hidden layers |
| **`he_uniform`** | $\mathcal{U}(-\sqrt{6 / \text{fan\_in}}, +\sqrt{6 / \text{fan\_in}})$ | Kaiming uniform; `relu` / `silu` hidden layers with bounded init |
| **`xavier_uniform`** | $\mathcal{U}(-\sqrt{6 / (\text{fan\_in} + \text{fan\_out})}, +\text{lim})$ | Glorot uniform; linear output heads, attention Q/K/V/O projections, `tanh`/`sigmoid` |
| **`xavier_normal`** | $\mathcal{N}(0, \sqrt{2 / (\text{fan\_in} + \text{fan\_out})})$ | Glorot normal; balances forward activation and backward gradient variance |
| **`zeros`** | `0.0` | Bias vectors and zero-initialized residual gates |
| **`ones`** | `1.0` | `rmsnorm` / `layernorm` scale weights |
| **`normal`** | $\mathcal{N}(0, 0.02)$ | Small-variance Gaussian; `embedding` tables and Transformer weights |
| **`uniform`** | $\mathcal{U}(-0.05, 0.05)$ | Small symmetric uniform random weights |

3. **Module prefixes** (for composite ops): `prefix mlp("mlp.");`
4. **Persistent caches**:
   - `cache k_cache: Append<f16>[0, kv_dim];` (`len=0` auto-binds `cfg.n_ctx`)
   - `cache k_swa: Ring<f16>[sliding_window, kv_dim];` (fixed sliding-window ring buffer)
   - `cache ssm_state: Set<f32>[1, state_dim];` (in-place recurrent state)
5. **Sub-block instantiations (`block`)** (top-level or inside `layer`):
   ```oom
   block ffn: swiglu_ffn mapping {
       "ffn_norm.weight": "res.{b}.norm.weight",
       "ffn_gate.weight": "res.{b}.gate.weight"
   };
   ```
6. **Repeated layer groups**:
   ```oom
   layer blk[n_layer]("blk.{l}.") {
       weight attn_norm("attn_norm.weight"): f32[n_embd];
       weight attn_q("attn_q.weight"):       f32[n_embd, q_dim];
       block swiglu_ffn;
       prefix mlp("mlp.");
   }
   ```
   Access layer `l` inside `fn forward` with `let b = a.blk[l];`, weights with `b.attn_q`, and layer blocks with `x >> b.swiglu_ffn()`.

---

## 6. Optional `fn train(a: Arch, cfg: Config) -> TrainSpec` Reference

`fn train` declaratively configures training inside the same `.oom` file. Both `a: Arch` and `cfg: Config` are available, so hyperparameters can reference architecture dims (`a.out_dim`) or runtime config overrides (`cfg.int("epochs", 8)`).

### 6.1 `dataset(format=..., <any key=val>...) -> DatasetSpec`
Extensible by design: `format` is required (string), and **any additional `key=value` attributes** of type `string`, `int`, `float`, `bool`, `string[]`, `int[]`, or `float[]` are forwarded verbatim to `DatasetLoaderRegistry` (never hardcoded to MNIST!).

#### Built-in `DatasetLoaderRegistry` Formats
All built-in loaders read strictly through `FileReadProvider` so Native disk and Browser WASM VFS behave identically:

| Format | Required Attrs | Optional Attrs & Defaults | Output Layout |
| :--- | :--- | :--- | :--- |
| **`"idx"`** | `images`, `labels` | `val_images`, `val_labels`, `normalize=255.0`, `num_classes=0` (auto), `max_samples=0`, `val_max_samples=0` | Dense classification `[N, rows*cols]` + `int32[N]` |
| **`"token_bin"`** | `path` | `val_path`, `dtype="uint16"` (`"uint16"`\|`"int32"`), `seq_len=64`, `stride=seq_len`, `vocab_size=0` (auto), `max_samples=0`, `val_max_samples=0` | Causal LM `(x[W, L], y[W, L])`, `is_token_sequence=true` |
| **`"text_tokens"`** | `path` | `val_path`, `seq_len=64`, `stride=seq_len`, `vocab_size=0` (auto), `max_samples=0`, `val_max_samples=0` | UTF-8 text tokenized via `ByteBpeTokenizer` (or byte-level fallback `0..255`), `is_token_sequence=true` |
| **`"csv"`** | `path` | `val_path`, `label_col=-1` (last col), `has_header=true`, `normalize=1.0`, `num_classes=0` (auto), `delimiter=","`, `max_samples=0`, `val_max_samples=0` | Tabular numeric `[N, cols-1]` + `int32[N]` |
| **`"jsonl"`** | `path` | `val_path`, **text mode**: `text_field="text"`, `seq_len=64`, `stride=seq_len`, `vocab_size=0`; **tabular mode**: `features_field="features"`, `label_field="label"`, `normalize=1.0`, `num_classes=0`; `max_samples=0`, `val_max_samples=0` | Auto-detects `features` array vs `text` string if neither field is set |
| **`"<custom>"`** | Any plugin-defined keys | Any plugin-defined keys | Register in C++ via `DatasetLoaderRegistry::instance().register_loader("my_fmt", fn)` |

### 6.2 `optimizer(...) -> OptimizerSpec`
| Parameter | Type | Default | Allowed Values / Range |
| :--- | :--- | :--- | :--- |
| `type` | `string` | `"adamw"` | `"adamw"`, `"sgd"` |
| `lr` | `float` | `0.001` | `> 0.0` |
| `weight_decay` | `float` | `0.0` | `>= 0.0` |
| `beta1` | `float` | `0.9` | `(0.0, 1.0)` |
| `beta2` | `float` | `0.999` | `(0.0, 1.0)` |
| `grad_clip` | `float` | `1.0` | `>= 0.0` |
| `schedule` | `string` | `"constant"` | `"constant"`, `"cosine"`, `"linear_warmup"` |
| `warmup_steps` | `int` | `0` | `>= 0` |

### 6.3 `checkpoint(...) -> CheckpointSpec`
| Parameter | Type | Default | Allowed Values |
| :--- | :--- | :--- | :--- |
| `path` | `string` | `""` | Destination file path (e.g. `"mnist_mlp.gguf"`) |
| `format` | `string` | `"auto"` | `"auto"`, `"gguf"`, `"safetensors"`, `"llama2c"`, `"llmoo"` |
| `save_best` | `bool` | `true` | Save checkpoint whenever validation (or train) loss improves |
| `save_every_epochs` | `int` | `1` | `>= 0` (`0` disables periodic per-epoch saving) |

### 6.4 `train_spec(...) -> TrainSpec`
| Parameter | Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `data` | `DatasetSpec` | **Required** | Result of `dataset(...)` |
| `optimizer` | `OptimizerSpec` | AdamW (`lr=0.001`) | Result of `optimizer(...)` |
| `checkpoint` | `CheckpointSpec` | Optional | Result of `checkpoint(...)` |
| `loss` | `string` | `"cross_entropy"` | `"cross_entropy"`, `"causal_lm"`, `"mse"` |
| `epochs` | `int` | `5` | `> 0` |
| `batch_size` | `int` | `64` | `> 0` |
| `seed` | `int` | `42` | RNG seed for weight init & batch shuffling |
| `log_every` | `int` | `10` | `>= 0` (steps between progress logs) |
| `log_format` | `string` | Default template | Supports placeholders listed below |
| `metrics` | `string[]` | `["loss", "accuracy"]` | Tracked metric names |

#### `log_format` Placeholders (`format_train_log_line`)
| Placeholder | Rendered Example | Description |
| :--- | :--- | :--- |
| `{epoch}` / `{epochs}` | `3` / `8` | Current 1-based epoch and total epochs |
| `{step}` / `{steps}` | `120` / `938` | Current step and total steps in epoch |
| `{loss}` | `0.1428` | Training loss (4 decimal places) |
| `{acc}` | `95.80%` | Training accuracy percentage |
| `{val_loss}` | `0.1105` or `n/a` | Validation loss (when validation split exists) |
| `{val_acc}` | `96.70%` or `n/a` | Validation accuracy (when validation split exists) |
| `{lr}` | `0.002` | Active learning rate |
| `{ms}` | `42.5` | Elapsed time in milliseconds |
| `{samples_per_sec}` | `15058.8` | Throughput computed from `train_m.total / elapsed_ms` |

---

## 7. Complete Built-in Operator Reference (`fn forward`)

### Core & Projection Ops
| Operator | Signature | Description |
| :--- | :--- | :--- |
| `embedding` | `i32[B, L] >> embedding(weight: W[D, V]) -> f32[B, L, D]` | Token embedding lookup |
| `linear` | `T[.., In] >> linear(weight: W[In, Out], bias?: W[Out]) -> T[.., Out]` | Matrix multiply + optional bias |
| `conv1d` | `T[B, L, Cin] >> conv1d(w: W[Cin, K, Cout], bias?, stride?, padding?, dilation?, groups?) -> T[B, L_out, Cout]` | 1D convolution over sequence axis |

### Normalization & Positional Encoding
| Operator | Signature | Description |
| :--- | :--- | :--- |
| `rmsnorm` | `T[.., D] >> rmsnorm(w?: W[D], eps?, add_one?, head_dim?) -> T[.., D]` | RMSNorm (`add_one=true` for Gemma, `head_dim=...` for per-head QK-Norm) |
| `layernorm` | `T[.., D] >> layernorm(w: W[D], bias?: W[D], eps?) -> T[.., D]` | Standard LayerNorm |
| `l2_norm` | `T[.., D] >> l2_norm(eps?) -> T[.., D]` | Unit L2 normalization along last dim |
| `rope_neox` | `T[B, L, D] >> rope_neox(freqs?, n_head?, head_dim?, rope_base?, rotary_factor?, interleaved?) -> T[B, L, D]` | Rotary embeddings (`interleaved=false` NeoX split-half default; `interleaved=true` for Llama/Mistral/`llama2.c` adjacent pairs) |

### Attention & Caching
| Operator | Signature | Description |
| :--- | :--- | :--- |
| `cache_append` | `T[B, L, D] >> cache_append(c: Append<C>[Len, D]) -> T[B, L_cache, D]` | Append K/V to sequential KV cache (inference-only; emits `W001` if `fn train` present) |
| `cache_ring` | `T[B, L, D] >> cache_ring(c: Ring<C>[Len, D], ring_len?) -> T[B, L_cache, D]` | Sliding-window ring cache |
| `cache_set` | `T[B, L, D] >> cache_set(c: Set<C>[Len, D]) -> T[B, L, D]` | Overwrite recurrent state cache |
| `gqa_attention` | `T[B, L, QDim] >> gqa_attention(k, v, n_head?, n_head_kv?, head_dim?, scale?, ring_len?) -> T[B, L, QDim]` | Causal Grouped-Query Attention |
| `bidir_attention` | `T[B, L, QDim] >> bidir_attention(k, v, n_head?, head_dim?, scale?) -> T[B, L, QDim]` | Non-causal self-attention (ViT / encoder) |
| `cross_attention` | `T[B, Lq, QDim] >> cross_attention(k, v, n_head?, n_head_kv?, head_dim?, scale?) -> T[B, Lq, QDim]` | Encoder-decoder cross-attention |
| `cascade_gqa_attention` | `T[B, L, QDim] >> cascade_gqa_attention(pk, pv, sk, sv) -> T[B, L, QDim]` | Two-stage shared-prefix Cascade GQA |

### Activations, Pointwise Math & Reductions (Including 27 Mainstream Primitive Ops)
| Operator | Signature | Description |
| :--- | :--- | :--- |
| `relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `exp`, `log`, `sqrt`, `rsqrt`, `sqr`/`square`, `abs`, `neg`, `cos`, `sin`, `softplus` | `T[..S] >> op() -> T[..S]` | Standard unary pointwise math & activations |
| `clamp` | `T[..S] >> clamp(min_val, max_val) -> T[..S]` | Clamp values to `[min_val, max_val]` |
| `add_scalar` | `T[..S] >> add_scalar(s: float) -> T[..S]` | Elementwise `+ s` (same as infix `x + s`) |
| `swiglu`, `geglu` | `up: T[..S] >> swiglu(gate: T[..S]) -> T[..S]` | `SiLU(gate) * up` / `GELU(gate) * up` |
| `add`, `sub`, `mul`, `div`, `maximum`, `minimum` | `T[..S] >> op(other_or_1d_weight) -> T[..S]` | Elementwise binary ops with `[.., D]` vs `[.., 1]`/`[D]`/`[1]` broadcast (infix `+`, `-`, `*`, `/` also supported) |
| `where_cond` | `cond >> where_cond(then_val, else_val) -> T[..S]` | Elementwise ternary selection (`cond > 0 ? then : else`) |
| `reduce_mean`, `reduce_sum`, `reduce_max` | `T[.., D] >> reduce_mean(axis=-1, keepdim=true) -> T[.., 1]` | Axis reduction (supports `keepdim=true/false`) |
| `softmax` | `T[.., D] >> softmax(axis=-1) -> T[.., D]` | Numerically stable softmax along `axis` |
| `matmul` | `T[.., M, K] >> matmul(b: T[.., K, N], transpose_b=false) -> T[.., M, N]` | General batched matrix multiplication (`transpose_b=true` for `Q @ K^T`) |
| `scale` | `T[..S] >> scale(factor_or_weight) -> T[..S]` | Scalar or learned-weight scaling |
| `logit_softcap` | `T[..S] >> logit_softcap(cap: float) -> T[..S]` | `cap * tanh(x / cap)` |

### Shape, Vision 2D & Hybrid / MoE Composite Ops
| Operator | Signature | Description |
| :--- | :--- | :--- |
| `slice`, `concat`, `reshape`, `repeat`, `transpose` | Shape manipulation ops | Feature slice, axis concat, last-dim reshape, axis repeat, axis swap |
| `split`, `slice_qkv` | `T[.., 3*D] >> split(3) -> (T[.., D], T[.., D], T[.., D])` | Equal split into tuple |
| `conv2d` | `T[B, L, Cin] >> conv2d(w, bias?, stride?, padding?, groups?, kernel_h?, kernel_w?, in_h?, in_w?) -> T[B, L', Cout]` | Standard & depthwise (`groups=Cin`) 2D convolution (`[Cin_g, Kh, Kw, Cout]` / 3D / 2D weight) |
| `groupnorm` | `T[.., C] >> groupnorm(w?, b?, groups=32, eps=1e-5) -> T[.., C]` | Group Normalization over `groups` channel partitions |
| `avg_pool2d`, `max_pool2d`, `upsample2d` | 2D spatial pooling & upsampling | Spatial 2D pooling (`kernel`, `stride`, `padding`) and nearest/bilinear `upsample2d(scale=2)` |
| `rope_2d` | `T[B, L, D] >> rope_2d(n_head?, head_dim?, in_h?, in_w?, rope_base?) -> T[B, L, D]` | 2D Vision Rotary Positional Embedding (height + width halves) |
| `mean_pool` | `T[B, L, D] >> mean_pool() -> T[B, D]` | Sequence mean pooling |
| `spatial_merge` | `T[B, L, D] >> spatial_merge() -> T[B, L/4, D*4]` | 2x2 vision patch merger |
| `hc_expand`, `hc_pre_mix`, `hc_final_mix`, `hc_inject` | Hyper-Connection stream ops | Multi-stream residual mixing (Qwen4) |
| `ple_layer`, `gated_deltanet`, `qsa_attention`, `sparse_moe` | Hybrid composite blocks | Per-layer N-gram embedding, GDN SSM, Sparse Attention, Top-K MoE |

### Standard Reusable Custom Blocks (`arch/blocks/*.oom`) & IR Equivalence Folding
`arch/blocks/*.oom` is **strictly for 100% automatically differentiable custom operators** — operators that rely on discrete integer routing/selection and cannot compute automatic backpropagation (such as `sparse_moe`, `topk` + `dispatch_experts`, `where_cond`, `qsa_attention`, `gated_deltanet`, `ple_layer`, `hc_*`) must remain native built-ins (or inference-only graphs without `fn train`; using them alongside `fn train` triggers static error **`E061`**).

All 8 reusable blocks in `arch/blocks/` pass typechecking with 0 diagnostics, support full automatic differentiation on both CPU and WGPU backends, and compile with zero abstraction overhead thanks to `compile_ir(...)` Pass 1 (`pass_fold_custom_blocks`) & Pass 5 (`FusedElemChain`):
- `arch/blocks/swiglu_ffn.oom`: Rank-polymorphic residual SwiGLU FFN block.
- `arch/blocks/rmsnorm_block.oom`: Pure `.oom` RMSNorm (`sqr -> reduce_mean -> + eps -> rsqrt -> mul -> mul(w)`), automatically folded to native `RMS_NORM` + `FusedResidualNorm`.
- `arch/blocks/layernorm_block.oom`: Pure `.oom` LayerNorm, automatically folded to native `LAYER_NORM`.
- `arch/blocks/swiglu_act.oom`: Pure `.oom` SwiGLU activation (`(gate * sigmoid(gate)) * x`), automatically folded to `SWIGLU` / `FusedGateUpSwiGLU`.
- `arch/blocks/dyt_norm.oom`: Meta Dynamic Tanh (`((x * alpha) >> tanh()) * gamma + beta`), fused into a single `FusedElemChain` GPU/CPU kernel.
- `arch/blocks/adaln_zero.oom`: DiT / Flux Adaptive LayerNorm modulation block.
- `arch/blocks/sdpa_attention.oom`: Scaled Dot-Product Attention built from `matmul` + `softmax` + `matmul`.
- `arch/blocks/convnext_block.oom`: ConvNeXt depthwise `conv2d` + LayerNorm + 4x inverted bottleneck + LayerScale residual block.

### Built-in Scalar / Introspection Functions
- `exists(weight_or_prefix_or_slot) -> bool` — test checkpoint weight existence for dynamic graph pruning.
- `dim(weight, axis: int, fallback?: int) -> int` — inspect loaded tensor dimension at compile time.
- `uninit() -> T[...]` — uninitialized typed mutable slot (`let mut x: f32[B, _, D] = uninit();`).
- `sqrt(x)`, `max(a, b)`, `min(a, b)`, `int(x)`, `float(x)`.

---

## 8. Multi-Format Model Checkpoints

`llmoo` supports loading and saving weights across four model formats via `checkpoint(format="...")`:

| Format | Extension | Use Case & Notes |
| :--- | :--- | :--- |
| **`"gguf"`** | `.gguf` | Native zero-ggml GGUF v2/v3 reader & writer (F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K, full `ModelConfig` + vocab metadata). Best for cross-backend portability. |
| **`"safetensors"`** | `.safetensors` | HuggingFace Safetensors JSON header + raw tensor payload with `__metadata__` config & automatic PyTorch `[out, in]` <-> `llmoo` `[in, out]` layout handling. |
| **`"llama2c"`** | `.bin` (+ `tokenizer.bin`) | Karpathy `llama2.c` legacy v0 (7-int32 header) & `ak42` v1/v2 formats (e.g. `stories260K.bin`), mapped to standard `llmoo` weight names with `interleaved=true` RoPE. |
| **`"llmoo"`** | `.llmoo` | Native compact binary container preserving exact `ModelConfig`, vocab, and tensor layouts. |
| **`"auto"`** | inferred | Automatically inferred from checkpoint filename extension or file magic bytes. |

---

## 9. Human-Readable Diagnostics & Troubleshooting Checklist

All compiler and LSP diagnostics are rendered in Rust/Clang style via `format_oom_diagnostics_human(...)`:

```text
error[E034]: Pipeline operator 'linear' must be called with '>>', not as a standalone function
  --> model.oom:14:11
   |
14 |   let h = linear(x, a.fc1_w);
   |           ^^^^^^^^^^^^^^^^^^ missing '>>' pipeline operator
   |
   = hint: pipe the input tensor into 'linear', e.g. `x >> linear(...)`
```

### Diagnostic Code Table

| Code | Category | Meaning & Typical Fix |
| :--- | :--- | :--- |
| `E001` | Lexer | Unterminated `/* ... */` block comment -> add closing `*/` |
| `E002` | Lexer | Unterminated `"..."` string literal -> add closing `"` |
| `E003` | Lexer | Unexpected character -> use `"..."` (not `'...'`), `&&`/`||`/`>>` |
| `E004` | Lexer | Malformed float exponent (e.g. `1e-`) -> supply exponent digits (`1e-5`) |
| `E010` | Parser | Missing delimiter (`;`, `)`, `}`, `]`, `,`, `:`, `=`) or unexpected expression token |
| `E011` | Parser | Unknown top-level attribute, `@config` key, or function -> only `@arch`, `@config(llm_end_flag, ...)`, `@use`, `@optimize`, `import`, `fn arch`, `fn forward`, `fn train`, helper `fn` |
| `E012` | Parser | Duplicate `fn arch`, `fn forward`, or `fn train` |
| `E013` | Parser | Invalid `import` syntax, non-identifier stem without `as <alias>`, or `mapping` placed on top-level `import` instead of a `block` declaration inside `fn arch` |
| `E014` | Parser | Unknown tensor/cache dtype -> use `f32`, `f16`, `bf16`, `i32`, `i64`, `q8_0`, `q4_0`, `q4_k`, `q6_k` |
| `E015` | Parser | Unknown `init(...)` initializer or `cache` mode (`Append` / `Ring` / `Set`) |
| `E016` | Parser | Invalid `fn arch` / `fn forward` parameter or missing `-> dtype[dims...]` return type |
| `E020`–`E024` | Imports | Unresolved import path (`E020`), import cycle (`E021`), alias collision (`E022`), sub-module parse/type error (`E023`), missing tensor I/O (`E024`) |
| `E025`–`E029` | Symbols | Missing `fn arch`/`fn forward` (`E025`), undeclared identifier/member (`E026`, with typo suggestion), immutable reassignment (`E027`, add `let mut`), arch-only decl (`weight`/`cache`/`layer`/`block`) in forward or bad fallback (`E028`), missing `return` (`E029`) |
| `E030`–`E037` | Types & Shapes | Dtype mismatch (`E030`), tensor rank mismatch (`E031`), dimension mismatch (`E032`), invalid operand type (`E033`), unknown op/fn or missing `>>` (`E034`), wrong arg count/tuple arity/untyped `uninit()` (`E035`), cache mode mismatch (`E036`), `slice`/`split`/`transpose` bounds (`E037`) |
| `E044` | Blocks | Unknown source weight/cache key in `block ... mapping { "<bad_key>": "..." }` (anchored at the invalid key span) |
| `E050` | Training | Invalid `fn train` signature/return type, or `dataset`/`optimizer`/`checkpoint`/`train_spec` called outside `fn train` |
| `E051` | Training | Non-frozen quantized weight declared alongside `fn train` -> change dtype to `f32`/`f16`/`bf16` or add `frozen` |
| `E052` | Training | Invalid `dataset(...)` arguments (missing `format="..."`, positional extra args, unsupported value type) |
| `E053` | Training | Invalid `optimizer(...)` arguments (unknown `type`/`schedule`, `lr <= 0`, `beta1`/`beta2` outside `(0, 1)`, unknown key) |
| `E054` | Training | Invalid `checkpoint(...)` arguments (unknown `format`, negative `save_every_epochs`, unknown key) |
| `E055` | `@use` / Training | Invalid `@use(...)` placement (must be directly above `fn arch`, never inside `fn arch` or separated by `import`/`@arch`/`@config`), or invalid `train_spec(...)` arguments |
| `E056` | `@use` Sync | `fn arch` conflicts with existing `@use("...")` target model header -> pass `--apply-use` (CLI) or choose **Apply** in Neovim/Web Studio to overwrite `fn arch` while keeping `@use` |
| `E057` | `@use` Sync | `@use("...")` target model file not found AND no `fn arch` is defined in the script |
| `E060` | `@optimize` | Cache-algebra soundness error in `@optimize(forward)` (`ServingSchedule`): e.g. `s.page_cache(...)` on a `Set`/`Ring` cache or `s.slot_state_cache(...)` on an `Append` cache |
| `E061` | Training (Autodiff) | Non-differentiable / discrete-routing operator (`topk`, `dispatch_experts`, `sparse_moe`, `where_cond`, `qsa_attention`, `gated_deltanet`, `ple_layer`, `hc_*`, `cascade_gqa_attention`) used in `fn forward` (or transitively via helper/imported `.oom` ops) while `fn train` is present -> remove non-differentiable ops from training graphs or keep them for inference-only models |
| `E062` | Blocks | Unknown `<imported_alias>` in `block`, duplicate member/block name in same scope, or stateful imported module (declaring weights/caches) called in `fn forward` without being instantiated via `block` in `fn arch` |
| `W001` | Training (Warning) | Non-attention inference-only `cache_append`/`cache_ring`/`cache_set` used in `fn forward` while `fn train` is present (autoregressive `causal_lm` Transformers pairing `gqa_attention` + `cache_append` emit 0 warnings) |
| `W002` | Blocks (Warning) | Stateful top-level `block` called inside `for <var> in ...` with no layer/prefix argument and no `{<var>}`/`{l}` placeholder in its `block` prefix/`mapping` -> declare the `block` inside a `layer` (`>> b.<block>()`), pass a prefix arg, or add `{<var>}` to `mapping` |

### Agent Pre-Flight Troubleshooting Checklist
1. Did you pipe tensors with `>>` (`x >> linear(a.w)`) instead of C-style calls (`linear(x, a.w)`)?
2. Are all 2D linear weights shaped `[in_features, out_features]` and embeddings `[n_embd, n_vocab]`?
3. Did you prefix arch members with `a.` inside `fn forward` and `fn train` (e.g. `a.w1`, `a.n_embd`), and layer weights with `b.` (`let b = a.blk[l];`)?
4. Did you mark reassigned variables (`x = ...`) with `let mut x = ...;`?
5. If importing a hyphenated file (`"my-block.oom"`), did you add `as my_block`?
6. If defining `fn train`, are all trainable weights floating-point (`f32`/`f16`/`bf16`, not `q4_0`/`q8_0`) or explicitly `frozen`?

---

## 10. Copy-Pasteable Examples

### Example 1: MNIST MLP with `fn train` (`arch/mnist_mlp.oom`)

```oom
@arch("mnist_mlp")

fn arch(cfg: Config) -> Arch {
    let in_dim  = cfg.int("in_dim", 784);
    let hidden1 = cfg.int("hidden1", 128);
    let hidden2 = cfg.int("hidden2", 64);
    let out_dim = cfg.int("out_dim", 10);

    weight w1("fc1.weight"): f32[in_dim, hidden1]  init(he_normal);
    weight b1("fc1.bias"):   f32[hidden1]          init(zeros);
    weight w2("fc2.weight"): f32[hidden1, hidden2] init(he_normal);
    weight b2("fc2.bias"):   f32[hidden2]          init(zeros);
    weight w3("fc3.weight"): f32[hidden2, out_dim] init(xavier_uniform);
    weight b3("fc3.bias"):   f32[out_dim]          init(zeros);
}

fn forward(a: Arch, x: f32[B, a.in_dim]) -> f32[B, a.out_dim] {
    let h1 = x >> linear(a.w1, a.b1) >> relu();
    let h2 = h1 >> linear(a.w2, a.b2) >> relu();
    return h2 >> linear(a.w3, a.b3);
}

fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(
        format="idx",
        images="data/mnist/train-images-idx3-ubyte",
        labels="data/mnist/train-labels-idx1-ubyte",
        val_images="data/mnist/t10k-images-idx3-ubyte",
        val_labels="data/mnist/t10k-labels-idx1-ubyte",
        normalize=255.0,
        num_classes=10
    );
    let opt = optimizer(
        type="adamw",
        lr=0.002,
        weight_decay=0.0001
    );
    let ckpt = checkpoint(
        path="mnist_mlp.gguf",
        format="gguf",
        save_best=true
    );
    return train_spec(
        data=data,
        optimizer=opt,
        checkpoint=ckpt,
        loss="cross_entropy",
        epochs=8,
        batch_size=64,
        log_format="[Epoch {epoch}/{epochs} Step {step}/{steps}] loss={loss} acc={acc} val_loss={val_loss} val_acc={val_acc} lr={lr} ({ms}ms)",
        metrics=["loss", "accuracy"]
    );
}
```

### Example 2: `llama2.c` Transformer with Interleaved RoPE & Causal LM Training

```oom
@arch("llama2c")

fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 64);
    let n_ff      = cfg.int("n_ff", 172);
    let n_layer   = cfg.int("n_layer", 5);
    let n_head    = cfg.int("n_head", 8);
    let n_head_kv = cfg.int("n_head_kv", 4);
    let head_dim  = cfg.int("head_dim", n_embd / max(1, n_head));
    let q_dim     = n_head * head_dim;
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 512);

    weight token_embd("token_embd.weight"):   f32[n_embd, n_vocab] init(normal);
    weight output_norm("output_norm.weight"): f32[n_embd]          init(ones);
    weight output("output.weight"):           f32[n_embd, n_vocab] fallback(token_embd);

    cache k_cache: Append<f16>[0, kv_dim];
    cache v_cache: Append<f16>[0, kv_dim];

    layer blk[n_layer]("blk.{l}.") {
        weight attn_norm("attn_norm.weight"):   f32[n_embd]          init(ones);
        weight attn_q("attn_q.weight"):         f32[n_embd, q_dim]   init(xavier_uniform);
        weight attn_k("attn_k.weight"):         f32[n_embd, kv_dim]  init(xavier_uniform);
        weight attn_v("attn_v.weight"):         f32[n_embd, kv_dim]  init(xavier_uniform);
        weight attn_out("attn_output.weight"):  f32[q_dim, n_embd]   init(xavier_uniform);
        weight ffn_norm("ffn_norm.weight"):     f32[n_embd]          init(ones);
        weight ffn_gate("ffn_gate.weight"):     f32[n_embd, n_ff]    init(he_normal);
        weight ffn_up("ffn_up.weight"):         f32[n_embd, n_ff]    init(he_normal);
        weight ffn_down("ffn_down.weight"):     f32[n_ff, n_embd]    init(xavier_uniform);
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);

    for l in 0..a.n_layer {
        let b = a.blk[l];
        let h = x >> rmsnorm(b.attn_norm);

        let q = h >> linear(b.attn_q) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, interleaved=true);
        let k = h >> linear(b.attn_k) >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, interleaved=true)
                  >> cache_append(a.k_cache);
        let v = h >> linear(b.attn_v) >> cache_append(a.v_cache);

        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)
              >> linear(b.attn_out)
              >> add(x);

        let fh   = x >> rmsnorm(b.ffn_norm);
        let gate = fh >> linear(b.ffn_gate);
        let up   = fh >> linear(b.ffn_up);
        x = up >> swiglu(gate) >> linear(b.ffn_down) >> add(x);
    }

    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}

fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(
        format="text_tokens",
        path="tinystories_sample.txt",
        seq_len=cfg.int("seq_len", 64),
        stride=32,
        vocab_size=a.n_vocab
    );
    let opt = optimizer(
        type="adamw",
        lr=0.001,
        weight_decay=0.01,
        grad_clip=1.0,
        schedule="cosine",
        warmup_steps=20
    );
    let ckpt = checkpoint(
        path="stories260K_ft.bin",
        format="llama2c",
        save_best=true,
        save_every_epochs=1
    );
    return train_spec(
        data=data,
        optimizer=opt,
        checkpoint=ckpt,
        loss="causal_lm",
        epochs=cfg.int("epochs", 3),
        batch_size=16,
        seed=42,
        log_every=5,
        metrics=["loss"]
    );
}
```

### Example 3: Modular SwiGLU Sub-Graph `import` with `..`, Scalar Inheritance & Weight Mapping

Reusable block (`arch/blocks/swiglu_ffn.oom`):
```oom
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 2560);
    let n_ff   = cfg.int("n_ff", 9728);

    weight ffn_norm("ffn_norm.weight"): f32[n_embd]       init(ones);
    weight ffn_gate("ffn_gate.weight"): f32[n_embd, n_ff] init(he_normal);
    weight ffn_up("ffn_up.weight"):     f32[n_embd, n_ff] init(he_normal);
    weight ffn_down("ffn_down.weight"): f32[n_ff, n_embd] init(xavier_uniform);
}

fn forward(a: Arch, x: f32[.., a.n_embd]) -> f32[.., a.n_embd] {
    let fh   = x >> rmsnorm(a.ffn_norm);
    let gate = fh >> linear(a.ffn_gate);
    let up   = fh >> linear(a.ffn_up);
    return up >> swiglu(gate) >> linear(a.ffn_down) >> add(x);
}
```

Parent model importing the block and instantiating it inside `fn arch` (with `block ... mapping` and `{l}` loop placeholder):
```oom
@arch("modular_transformer")

import "blocks/swiglu_ffn.oom"

fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 256);
    let n_ff    = cfg.int("n_ff", 512);
    let n_layer = cfg.int("n_layer", 4);
    let n_vocab = cfg.int("n_vocab", 1024);

    weight emb("token_embd.weight"):   f32[n_embd, n_vocab];
    weight norm("output_norm.weight"): f32[n_embd];
    weight head("output.weight"):      f32[n_embd, n_vocab] fallback(emb);

    block my_ffn: swiglu_ffn mapping {
        "ffn_norm.weight": "layers.{l}.post_norm.weight",
        "ffn_gate.weight": "layers.{l}.mlp.gate.weight",
        "ffn_up.weight":   "layers.{l}.mlp.up.weight",
        "ffn_down.weight": "layers.{l}.mlp.down.weight"
    };
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.emb);
    for l in 0..a.n_layer {
        x = x >> a.my_ffn();
    }
    return x >> rmsnorm(a.norm) >> linear(a.head);
}
```

Or using shorthand `block swiglu_ffn;` inside `layer blk[n_layer]("blk.{l}.") { ... }` (as in `arch/qwen3.oom`) and invoking `x = x >> b.swiglu_ffn();` in `fn forward`.

---

## 11. Interactive 11-Level ML Progression Game (WebGPU Studio)

`llmoo` Web Studio (`web/levels/curriculum.min.js` + `web/assets/levels/*`) embeds an **11-level beginner-friendly guided deep learning progression** (including Lv 11 Comprehensive Usage Example with Custom Block Algebraic Folding & IR X-Ray) running 100% client-side on WebGPU + WASM with offline CodeMirror 6 (`web/vendor/codemirror6.min.js`), editable `editor.json` hot-reload, offline Temml MathML, Go-to-Definition, zero-upload streaming `pread`, and live `oom-lsp`:

| Level | Title | Core `.oom` Concepts & Operators | Dataset / Challenge Asset |
| :---: | :--- | :--- | :--- |
| **Lv 1** | 线性变换与单层感知机 | `linear`, `f32[B, a.in_dim]`, `init(xavier_uniform)` | `lv1_linear_blobs.csv` (GPU train >=92% val acc) |
| **Lv 2** | 多层感知机与非线性激活 | Multi-layer MLP, `relu`, `init(he_normal)` | `lv2_xor_rings.csv` (breaks linear ceiling >=90%) |
| **Lv 3** | 深层归一化与 MNIST 手写数字 | `rmsnorm`, deep MLP stabilization | Real MNIST IDX subset (`>=93%` train / `>=88%` val) |
| **Lv 4** | 残差连接、SwiGLU 与 `import` / `block` 复用 | `import "arch/blocks/swiglu_ffn.oom"`, `block ffn: swiglu_ffn mapping { ... };`, `a.ffn()`, `swiglu`, `add` | `lv4_deep_manifolds.csv` (`>=92%` val acc) |
| **Lv 5** | 波形频谱识别：LayerNorm 与平滑激活 GELU | `layernorm`, `gelu`, `add` temporal signal encoder | `lv5_wave_motifs.csv` (32D waveforms, `>=92%`) |
| **Lv 6** | 训练自回归 Transformer | `embedding`, `rope_neox`, `gqa_attention`, `layer` `block swiglu_ffn;`, `b.swiglu_ffn()` | `lv6_tiny_patterns.txt` (`loss<=1.2`, `acc>=70%`) |
| **Lv 7** | Challenge: Karpathy `llama2.c` 故事大模型 | KV-cached autoregressive LLM (`arch/llama2c.oom`) | `stories260K.bin` + `tokenizer.bin` story generation |
| **Lv 8** | Challenge: Whisper ASR 语音识别 | `conv1d`, `bidir_attention`, `cross_attention`, 80-Mel DSP | `tiny_whisper.safetensors`, `hello_sample.wav` |
| **Lv 9** | Challenge: Codec-TTS 语音合成与变声 | Neural audio vocoder & voice conversion (`arch/codec_tts.oom`) | `tiny_codec_tts.safetensors` -> playable PCM16 WAV |
| **Lv 10** | Challenge: Diffusion Transformer (DiT) 文生图 | Patch-based DiT (`arch/image_gen.oom`) -> 128×128 RGB PNG | `tiny_dit_art.safetensors` (`aurora`/`sunset`/`mandala`/`neon`) |
| **Lv 11** | Comprehensive Usage Example (综合使用样例): Custom Block Algebraic Folding & IR X-Ray | Pure `.oom` primitive blocks (`arch/blocks/*.oom`), `block ... mapping` in `fn arch`, infix tensor math, 6-Pass IR X-Ray | Live IR X-Ray inspector & folded execution parity |

---

## 12. Executable `.oom` Multi-File Pipelines & `importcpp` Codecs

`llmoo` strictly separates **Normal `.oom`** files (single neural computation graphs with `fn arch` + `fn forward`) from **Executable `.oom`** files (multi-file pipeline orchestrators with `@pipeline` + `fn main`):
- Normal `.oom` files cannot declare `importcpp`, `weights`, `module`, `@pipeline`, `@service`, or `@bundle` (`E063`).
- Executable `.oom` files cannot declare `fn arch`, `fn forward`, `weight`, `layer`, `cache`, or `block` (`E064`) — all neural graphs live in imported normal `.oom` files.

### Syntax Reference
```oom
#!/usr/bin/env llmoo

@pipeline("my-video-v1")
@service("video", endpoint="/v1/videos/generations", width=768, height=448, frames=49, fps=24)
@bundle(match=["diffusion_models/*my-video*.safetensors"])

import "text_enc.oom" as te_mod;
import "dit.oom" as dit_mod;
import "vae.oom" as vae_mod;

importcpp "tokenizer" as tok;         // Built-in generic C99 codecs: "tokenizer", "video_muxer", "image_codec", "audio_codec"
importcpp "image_codec" as img_codec; // Also supports dynamic "./my_codec.dylib" and JIT "./my_codec.cpp"!
importcpp "video_muxer" as muxer;

weights te_w("text_encoders/*.safetensors", residency="resident");
weights dit_w("diffusion_models/*.safetensors", residency="on_demand", lora="loras/*.safetensors", lora_strength=1.0);
weights vae_w("vae/*.safetensors", residency="on_demand");

module text_encoder = te_mod(weights=te_w, slice_last_token=false);
module dit          = dit_mod(weights=dit_w);
module vae_dec      = vae_mod(weights=vae_w);

fn main(req: Request, state: State) -> Response {
    let prompt = req.str("prompt", "");
    let ids = tok(prompt, weights=te_w, add_bos=true);
    let cond = text_encoder(ids);
    let lat = dit(randn([1, 16], seed=req.int("seed", 42)), cond);
    unload(dit_w);
    let rgb = vae_dec(lat);
    unload(vae_w);
    return response(
        video_mp4=muxer(rgb, fps=24),
        tail_png=img_codec(rgb, frame_idx=-1),
        width=768, height=448, frames=49, fps=24,
        state={"tail_latent": lat}
    );
}
```

### Runtime Built-ins & Zero-C++ Serving
- **Vectorized N-D Tensor Ops**: `zeros`, `ones`, `full`, `randn`, `arange`, `tensor`, `reshape`, `permute`, `transpose`, `slice`, `concat`, `scatter_slice`, `repeat`, `gather`, `sin`, `cos`, `exp`, `expm1`, `log`, `sqrt`, `rsqrt`, `pow`, `abs`, `tanh`, `sigmoid`, `silu`, `clamp`, `round_bf16`, `reduce_mean`, `reduce_sum`, `std`, and N-D broadcast `+ - * /`.
- **Lifecycle & Memoization**: `unload(weights_handle)`, `time_ms()`, `cache_has(key)`, `cache_get(key)`, `cache_put(key, val)`, plus handle methods `req.{str,int,float,bool,tensor,has}`, `state.{...}`, and `w.{exists,path,tensor,meta_int,meta_float}`.
- **Automatic Bundle Discovery & Server Integration**: Placing `<bundle>/model.oom` (or a matching `@bundle(match=[...])` file under `$LLMOO_ARCH` or built-in `arch/pipelines/{ltx2_5,minimax_h3}.oom`) lets `llmoo_server -m <bundle_dir>` load and serve `/v1/videos/generations` and `/api/v1/video/{state,reset_tail,set_active_tail}` with **zero C++ code changes**, while `extract_weight_load_hints` automatically derives Safetensors weight layouts from the imported `.oom` schemas.
