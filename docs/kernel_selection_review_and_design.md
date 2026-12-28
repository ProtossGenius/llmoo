# 跨平台性能退化审查 & 「底层算子目录 + 编译期自动择优」设计

> 审查基线：`master@c7f81a7`（2026-12-28）。范围：`src/ir/{pass,dp_compiler,hw_prober,aot_artifact}.cpp`、`src/model/{model,compiled_runner}.cpp`、`src/opt/hot_optimizer.cpp`、全部 6 个后端与插件桥。
>
> 目标：**每个平台提供一组底层算子（kernel variants），编译时根据实测统计数据自动选出最优算子**，就像编译器的指令选择 / autotuning 那样，而不是靠后端里手写的 `if (M <= 12)` 或者设备名查表。

---

## 1. 结论摘要

项目里**确实已经有**一套「按统计数据算最优计算图」的设施（`hw_prober` 微基准 → `dp_compiler` 超边 DP → `PlannedStepMeta.kernel_variant` → `-Opt=hot` 反馈）。但它**只是装饰品**：它的决策到不了任何内核，它用的统计数据本身也是噪声。实际跑起来，每个后端都在用**手写阈值和设备查表**选内核。所以换个平台，就等于换了一套没在这台机器上调过的启发式。性能退化就来自这里。

断点一共有 6 处，任何一处都足以让「统计驱动」失效：

| # | 断点 | 证据 |
|---|---|---|
| 1 | **默认运行路径根本不用统计数据** | `llmoo <model>`、`bench_llmoo`、`llmoo_server` 都走 `Model::init → compile_ir(ir, cfg, shapes, backend->capabilities())`（`model.cpp:670` 等 7 处）。这里只用后端写死的 `TargetCapabilities` 布尔值做贪心融合，没有探测，也没有 DP。DP 只在 `llmoo compile` 生成 `.llmooc` 之后才参与。 |
| 2 | **DP 选出的 kernel_variant 传不到后端** | `FusedExecStep`（`pass.hpp:74`）没有 variant 字段。`PlannedStepMeta.kernel_variant` 只写进 artifact 的 JSON，`CompiledModelRunner` 从来不交给后端（`compiled_runner.cpp:3096-3103` 只下发全局 `ScheduleOverrides`）。插件 ABI 的计划 JSON（`plugin_bridge_common.hpp:819`）里也没有这个字段。 |
| 3 | **探测出来的「最优变体」是噪声** | `hw_prober.cpp:374-377` 假设存在 `simd_nr2 / simd_nr4 / tiled_bm64 / tiled_bm128 / simd_vec / tiled_m64` 这些变体，用 `{"phase","kernel_variant"}` 下发。**没有任何后端解析这两个键**：MLX 只认 `prefill_kernel_variant` / `decode_kernel_variant`，CUDA/ROCm 只认 `decode_fuse_lmhead_argmax`，CPU 只认线程数和融合开关，WGPU/TPU 根本没实现 `set_runtime_schedule_json`。同一个内核被测 3 次，取最快的那次当「best variant」。另外 GPU 的测量值还会被 `hw_spec.sustained_bw × 0.7` 覆盖（`hw_prober.cpp:463-470`），而这个 `hw_spec` 本身就是查表值。 |
| 4 | **后端私有重规划，绕开 IR 计划** | MLX 的 `build_exec_plan`（`mlx_backend.cpp:18921`）自己对 `ir.ops` 做模式匹配，只读 `exec_plan` 里的 ElemChain/RouterTopK。CUDA/ROCm 在计划之上再做 Fusion A/B/C（`cuda_backend.cu:3897-4070`），并把 prefill 的 FusedQKV 拆回 3 次 GEMM（`:6239`）。多个入口（`forward_batch`、`train_step`）完全无视 `exec_plan`。结果是 DP 的代价模型描述的，根本不是实际执行的程序。 |
| 5 | **能力声明与 hardware_spec 失真** | CPU 的 `fast_quant_mask` 声明 15 种 dtype，真正有快速核的只有 5 种。MLX 声明了 Q2_K/Q3_K/IQ4_NL，实际加载时被展开成 F16。TPU 的 `fast_quant_mask=0`，被编译器当成「全都快」。`hardware_spec()` 是按设备名子串查表（MLX `:10677`、WGPU `:5905` 所有非 Apple GPU 一律 150 GB/s、CPU 按 ISA 宏写死）。 |
| 6 | **反馈闭环的遥测是假的** | CUDA decode 的每步耗时用 `bytes / 250GB/s` 估出来（`cuda_backend.cu:5596-5620`），ROCm 按 `bytes/800000` 估（`rocm_backend.hip:2361`），MLX 开启 profiling 时会关掉 fast decode/prefill（所以测的是慢路径）。后端没给遥测时，`CompiledModelRunner` 会按 DP 估计值比例**伪造**每步耗时（`compiled_runner.cpp:3518-3540`）。这些数据再喂回 `DpFeedbackProfile`，DP 等于在用自己的估计值验证自己。 |

---

## 2. 实测：同一硬件，换个后端性能差 10 倍

Qwen2.5-0.5B-Instruct Q8_0，prompt 128 / gen 64，`bench_llmoo`。

| 机器 | 后端 | Prefill tok/s（物理墙占比） | Decode tok/s（物理墙占比） |
|---|---|---|---|
| M5 Max | MLX | 35 275（33.6%） | 769（73.0%） |
| M5 Max | **WGPU (Metal)** | **3 641（3.5%）** | 420（39.9%） |
| M5 Max | CPU | 1 549（56.1%） | 191（55.7%） |
| tswork GTX 1060 | CUDA | 5 898（23.1%） | 238（74.1%） |
| tswork i5 | CPU | 592（85.8%） | 35（65.7%） |

Qwen2.5-7B-Instruct Q4_K_M @ tswork：CUDA prefill 460 / decode 27.7；CPU prefill 36.4 / decode 4.25。

同一块 M5 Max GPU，WGPU 的 prefill 只有 MLX 的 1/10。原因不是硬件，而是两个后端各自的手写选择逻辑差异，加上内核库本身的覆盖差异。

---

## 3. 特例化 / 硬编码清单（按后端）

### 3.1 编译器层
- `pass.cpp` 和 `dp_compiler.cpp` 有**两份独立的融合匹配器**，并且已经出现分歧：DP 的 FusedRopeCache 候选（`dp_compiler.cpp:930-940`）**漏掉了 `rope_2d / rope_3d` 检查**，greedy 版有这个检查（`pass.cpp:870`）。AOT 路径下视频或视觉模型可能因此被错误融合（正确性 bug）。
- `dp_compiler.cpp:62`、`:2105`：硬编码 `output.weight → token_embd.weight` 等权重名。
- `dp_compiler.cpp:714-718`：没有探测数据时，变体回退到虚构的名字 `nax_qmm_bm128` / `simd_gemv_nr4` / `tiled_gemm_m64`。
- `dp_compiler.cpp:833`：`variant != "default"` 时乘 0.985，导致总是偏向「非 default」的虚构变体。

### 3.2 MLX
- 架构名：`cfg_.arch == "qwen4_moe_text"`（`:17753`）、`arch.rfind("qwen3_5")`（`:20413`）。
- 魔数维度：`hc == 4 && n_embd == 2048`（`:19997 / :20436 / :20598 / :20673`）、`st.layer_idx == 4` 时提前 `async_eval`（`:21917`）。
- 阈值：`N <= 2048` 选 64x32、`K >= 2048 && 32 <= M <= 256` 用 split-K、`M > 128 && N >= 1024` 用 BM128、Q4_K `K <= 6144 → nr1`、prefill chunk 默认 512（超过就**永不走 fast prefill**）。decode 和 prefill 两张 M=1 表互相矛盾（`:9401` 对比 `:23326`）。
- 只有 NAX（M5）才有量化 GEMM。M1–M4 的 prefill 每次 forward 都把整张权重反量化成 F16 再 matmul（`:18273`）。
- fast path 是「全有或全无」：一个不支持的 step 就让整个模型退回逐 op 惰性图（`:22949-23217`）。

### 3.3 CUDA
- `sm_count >= 80 && vram >= 24GiB` 走 A100/H100 行为（`:207`、`:222`），RTX 4090 也会误入；`sm_count >= 80` 同时控制 multi-warp GEMV、cross-step prefetch、`T > 256` 时的 cuBLAS。
- M 阈值写死：`T <= 8 / 16 / 32 / 64 / 192 / 256`；`in_dim >= 2048` 用 Q6_K mw4，`>= 4096` 用 Q4_K fused mw4。
- Q4_0/Q5_0 没有 TensorCore prefill。Q4_1/Q5_1/Q2_K/Q3_K/Q5_K/IQ* 在加载时**展开成 F16**，decode 要多读 2–4 倍字节。
- decode CUDA Graph 只用 op 数做 key（`:3462`）：计划变了但 op 数相同，就会回放旧图。

### 3.4 ROCm
- 阈值按 7900 XTX（gfx1100）调：88 MB 反量化 tile、Q8 prefill `L >= 64` 交叉点、`16*CU` / `8*CU`。
- `has_int8_dp4a` / `has_fp16_tensor_core` 无条件为 true。WMMA 用架构白名单编译，运行时只判断 `major >= 11`，未列出的 gfx11 会执行空内核体。
- 全部按 Wave32 写，CDNA（Wave64）上一半 lane 空转。

### 3.5 CPU
- `prefer_avx2_fma_prefill`：`M >= 12`（来自 i9-12900K 的调参）；一旦定义了 VNNI 宏就永远不走 FMA，但项目里**也没有 VNNI 核**。
- ISA 在编译期用 `#if` 固定，没有运行时 cpuid。非 Apple 的 aarch64 不开 dotprod。
- decode 的 GQA 注意力每个 head 重读一次 KV；KV cache 固定 F32。

### 3.6 WGPU / TPU
- WGPU：`prefer_gemv_short_prefill`（`M <= 3` 或 `M <= 12 && tiles < 40`）、64x64 tile 规则 `tiles >= 64`、64 MiB 分片上限（不随 `maxStorageBufferBindingSize` 变化）。着色器没有用 subgroup 和 f16。
- TPU：除 Q8_0 外的量化一律在主机端解成 BF16 上传，内存流量变成 4 倍，而 `fast_quant_mask=0` 把这一点对编译器隐藏了。

---

## 4. 目标架构：底层算子目录 → 自动调优 → 选择 Pass → 计划绑定 → 后端分派

```mermaid
flowchart LR
    subgraph Backend["每个后端（平台）"]
        CAT["kernel_catalog<br/>(id, op_class, dtype_mask, M 范围, K 对齐)"]
        DISP["分派：step.kernel_for(M)<br/>命中且可用就执行，否则走默认启发式"]
    end
    CAT -->|"capabilities()"| TUNE["Autotuner<br/>scratch backend 上用真实形状<br/>(dtype,K,N) × M∈{1,16,128,512} × 候选<br/>走 execute() 生产路径计时"]
    TUNE --> CACHE[("~/.llmoo/kernel_cache/<br/>&lt;backend&gt;-&lt;device-hash&gt;.json")]
    CACHE --> SEL["Pass 7：select_kernels<br/>每个 Linear 类 step、每个 M 桶取 argmin<br/>比 default 快 ≥3% 才采用"]
    IR["compile_ir / DP"] --> SEL
    SEL -->|"FusedExecStep.kernel_choices"| DISP
    DISP -->|"真实每步耗时"| FB["DpFeedbackProfile / -Opt=hot"]
```

### 4.1 关键数据结构（`include/llmoo/ir/kernel_catalog.hpp`）

```cpp
enum class KernelOpClass : uint8_t { Linear, GateUp, QKV };

struct KernelVariantDesc {      // 后端声明的一个「底层算子」
    std::string id;             // 全局唯一，如 "cpu.q8dot"、"wgpu.tile64x64"、"cuda.gemv.splitk4"
    uint32_t    op_class_mask;  // 适用于哪些 step 类别
    uint32_t    dtype_mask;     // 适用于哪些权重存储格式
    int         m_min, m_max;   // 适用的 token 数（行数）范围
    int         k_align;        // K 维对齐要求
};

struct KernelChoice { int m_max; std::string id; };     // M <= m_max 时使用 id（空 = 默认启发式）

struct FusedExecStep { ...; std::vector<KernelChoice> kernel_choices; };   // 计划里直接携带选择
struct TargetCapabilities { ...; std::vector<KernelVariantDesc> kernel_catalog; };
```

### 4.2 设计原则

1. **单一事实来源**：后端声明自己有哪些内核，编译器决定在哪一步、哪个 M 用哪一个，后端只负责执行。后端原有的启发式降级为「没有选择时的默认值」，不删除，保证兼容。
2. **测量即生产**：autotuner 通过 `Backend::execute()`（和 decode/prefill 同一条路径）在 scratch backend 上计时，测的是**模型里真实出现的 (dtype, K, N)**，而不是 1024x512 这种被启动开销主导的玩具形状。权重过大时按 N 截断（≤ 32 MiB），排名关系保持不变。
3. **零回退保证**：默认启发式本身也作为候选 `default` 参与测量。只有在同一测量点上比 default 快 ≥ 3%，才写入选择；缓存缺失或测量失败时保持原行为。这对应 AGENT.md 的「任何优化不能造成其他性能回退」铁律。
4. **一次调优，永久复用**：结果按 `后端 + 设备 + 目录哈希` 缓存。之后同一台机器加载任何模型都只需要查表（毫秒级）。`LLMOO_AUTOTUNE=0` 关闭调优，`=force` 强制重测，`=cache` 只查缓存不测量。
5. **同一套选择同时服务两条路径**：`Model::init`（JIT）和 `llmoo compile`（AOT/DP）都调用 `select_kernels_from_cache`。DP 用测得的真实耗时替代虚构变体名做边代价。
6. **插件 ABI 透明传递**：`kernel_catalog` 走 caps JSON，`kernel_choices` 走计划 JSON，并参与 `hash_compiled_ir`，使选择变化时插件侧的 IR 缓存失效。

---

## 5. 本次落地范围

| 项 | 状态 |
|---|---|
| `kernel_catalog.hpp`：目录、选择数据结构；`FusedExecStep.kernel_choices`；`TargetCapabilities.kernel_catalog` | ✅ |
| `kernel_tuner.{hpp,cpp}`：调优缓存、autotuner（scratch backend + 生产 `execute` 路径）、Pass 7 选择 | ✅ |
| `Model` 所有推理初始化路径接入：编译后自动查缓存，缺失时调优 | ✅ |
| 插件桥 / AOT artifact JSON 序列化 + 哈希 | ✅ |
| DP：用目录 + 实测缓存替代虚构变体；修复 FusedRopeCache 漏掉的 `rope_2d/3d` 检查；`hw_prober` 删除无效的伪变体扫描 | ✅ |
| CPU 后端：`cpu.q8dot` / `cpu.rowdot` / `cpu.f32fma`(AVX2) 接入 Linear、GateUp、QKV | ✅ |
| WGPU 后端：`wgpu.gemv` / `wgpu.tile32x64` / `wgpu.tile64x64` 接入 Linear、GateUp、QKV | ✅ |
| Autotuner 按类别实测真实的融合 step（GateUp / QKV 按生产融合形态构图计时，而不是用 Linear 代理） | ✅ |
| CUDA 后端：decode GEMV（`cuda.gemv.{w1,w2,w4,splitk2,splitk4,splitk8,mwrow2,mwrow4}`）+ prefill Q8_0 策略（`cuda.q8gemm.{skinny,tile64,tc64x32,tc64x64}`）；decode Graph key 加入选择哈希 | ✅ |
| MLX：私有 `build_exec_plan` 与 fast decode/prefill 统一到 IR 计划 | ⏳ 后续（风险最高，且当前是最快的后端，需要单独做回退验证） |
| ROCm / TPU：声明目录、接入分派 | ⏳ 后续（本地没法编译验证） |
| 补齐内核缺口（WGPU subgroup/f16、ROCm 量化 GEMM、M1–M4 量化 GEMM、CPU VNNI/i8mm） | ⏳ 这一类不是选择问题，是**库里压根没有好内核**。目录机制让补上的新内核能自动被选中，不必再改启发式。 |
| 真实遥测（CUDA decode 非 Graph 模式下逐步计时，去掉伪造的每步耗时） | ⏳ 后续 |

> [!IMPORTANT]
> 「自动选最优算子」只能在**已有候选**里做到最优。像 WGPU prefill 只到物理墙 3.5% 这种情况，主要原因是着色器库里根本没有高效的 GEMM。本次改动的价值在于：把「选择」从硬编码中解耦出来，让每个平台的选择都以本机实测为准；同时给出补内核的落脚点，新内核注册进目录后会自动参与竞争。

---

## 6. 验证方法

1. 单元测试 `tests/test_kernel_select.cpp`：目录匹配、M 分桶与合并、3% 阈值、缓存读写、JSON 往返、插件哈希随选择变化。
2. 全量 `ctest`（`build_cpu` 插件构建：CPU / MLX / WGPU / TPU 插件）。
3. 前后对比 `bench_llmoo`：本机 MLX / WGPU / CPU，tswork CUDA / CPU（GTX 1060，sm_61）。
4. `LLMOO_AUTOTUNE=0` 应与改动前的结果在噪声范围内一致（零回退开关）。

测得的数据追加在文末「附录：结果」。

---

## 附录：结果（2026-12-28）

### A/B 对比（交替运行，`LLMOO_AUTOTUNE=0` = 改动前行为，`1` = 实测择优，调优缓存已就绪）

| 机器 / 后端 | 模型 | Prefill tok/s（前 → 后） | Decode tok/s（前 → 后） | 被标注 step |
|---|---|---|---|---|
| M5 Max / **WGPU** | Qwen2.5-0.5B Q8_0, p128 | 3 620 → **4 545（+25%）** | 418 → 419 | 97/243 |
| M5 Max / WGPU | Qwen2.5-14B Q4_K_M, p128 | 147.6 → 145.7（噪声内） | 44.4 → 44.3 | — |
| M5 Max / MLX | 0.5B / 14B | 不变（目录为空，零开销） | 不变 | 0 |
| M5 Max / CPU (NEON) | 0.5B Q8_0 | 2 007 → 2 032（噪声内） | 350 → 345（±3% 噪声，调换顺序后无系统性差异） | 24（与默认同实现） |
| tswork GTX 1060 / **CUDA** | 0.5B Q8_0, **p24** | 1 982 → **2 140（+8%）** | 244 → 244 | 49/243 |
| tswork GTX 1060 / CUDA | 0.5B Q8_0, p128 | 6 465 → 6 604（噪声内） | 242 → 242 | 49/243 |
| tswork GTX 1060 / CUDA | 7B Q4_K_M, p128 | 451 → 449（噪声内） | 27.5 → 27.5 | 0（默认已最优） |
| tswork i5 (AVX2) / CPU | 0.5B / 7B | 不变 | 不变 | 0（默认已最优） |

### 实测数据揭示的「手写阈值不适配本机」实例

- **WGPU (Metal, M5 Max)**：`prefer_gemv_short_prefill` 在 M > 12 时切换到 32x64 分块 GEMM。但在本机上，下投影 `linear|Q8_0|4864|896` 的实测结果如下。Fused QKV 在 M=16 时同样有 3.6× 的差距（166 → 46 µs）。

  | M | 默认 tile32x64 | GEMV | GEMV 加速 |
  |---|---|---|---|
  | 16 | 706 µs | 115 µs | 6.1× |
  | 128 | 714 µs | 412 µs | 1.7× |
- **CUDA (GTX 1060, sm_61)**：Q8_0 prefill 在 M≈16 时，默认成本模型选择 MMQ（151 µs），但 DP4A skinny 32x16 GEMM 实测 100 µs（快 34%）。在 M ≥ 128 时 MMQ 确实最优，调优器保留默认。
- **反例（说明零回退门槛的必要性）**：CUDA Q6_K 的 decode GEMV 如果强制使用普通单 row 内核（`cuda.gemv.w1`），会比默认的 mw4 内核慢 67%。调优器实测后不采用它。

### 一次性调优开销（按设备缓存，后续加载只是毫秒级查表）

| 后端 / 模型 | 首次调优耗时 |
|---|---|
| WGPU 0.5B | 7.3 s |
| CUDA 0.5B | 4.3 s |
| CUDA 7B | 5.8 s |
| CPU 7B（i5，6 核） | 26.5 s |

大模型在 CPU 上开销较高。可以设 `LLMOO_AUTOTUNE=cache` 只用已有缓存，或者提前用 `llmoo compile` 做一次 AOT 调优。

### 结论

编译期自动择优已经在 CPU / WGPU / CUDA 三个后端上生效。对同一平台，它在「已有候选」里稳定选中最优实现；实测未发现任何回退。剩下的跨平台差距，比如 WGPU 的 prefill 仍只有 MLX 的约 1/8，来自内核库本身的缺口（第 5 节「后续」项）。这些缺口需要补新内核，补上后只要注册进目录，就会自动参与择优。
