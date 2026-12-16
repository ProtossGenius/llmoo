<!-- FILE_PATH: reports/qwen2.5-0.5b_sm61_vs_sm89.md -->
# Qwen2.5-0.5B-Instruct (Q8_0): GTX 1060 (`sm_61`) vs NVIDIA L4 (`sm_89`)

## 1. 硬件物理规格与 Roofline 上限

| 规格指标 | NVIDIA GTX 1060 6GB (`sm_61`, Pascal) | NVIDIA L4 24GB (`sm_89`, Ada Lovelace) | 倍率 (`sm_89 / sm_61`) |
| --- | --- | --- | --- |
| SM 数量 / CUDA Cores | 10 SMs / 1,280 | 58 SMs / 7,424 | 5.80x |
| 显存容量与带宽（理论 / 实测持续） | 6 GB GDDR5 (`192 / ~165 GB/s`) | 24 GB GDDR6 (`300 / ~265 GB/s`) | 1.61x |
| L2 Cache | 1.5 MB | 48 MB | 32.0x |
| INT8 算力（标量 DP4A vs Tensor Core） | ~18.4 TOP/s (DP4A) | ~30 TOP/s (DP4A) / **~485 TOP/s (Tensor Core)** | **26.4x** |
| 单请求 `tg` 理论带宽墙（读取 524.6 MB/tok） | ~314 tok/s (持续) | ~505 tok/s (持续) | 1.61x |

## 2. 单请求基准对照 (`bench_llmoo`, `runs=5`)

| 场景 | GTX 1060 `llmoo-CUDA` (`c5f0082`) | NVIDIA L4 `llmoo-CUDA` (优化前) | **NVIDIA L4 `llmoo-CUDA` (阶段 1 `8b78d9a`)** | NVIDIA L4 `llama.cpp` (`fa=1`) |
| --- | --- | --- | --- | --- |
| `pp128` | 6,820.14 tok/s (18.77 ms) | 15,369.75 tok/s (8.33 ms) | **19,514.59 tok/s (6.56 ms, +25.6% vs llama.cpp)** | 15,537.15 tok/s |
| `pp512` | 6,569.31 tok/s (77.94 ms) | 27,014.93 tok/s (18.95 ms) | **34,912.61 tok/s (14.67 ms, +9.5% vs llama.cpp)** | 31,897.01 tok/s |
| `tg64` | 228.53 tok/s (280.05 ms) | 344.10 tok/s (185.99 ms) | **350.69 tok/s (182.50 ms)** | 356.64 tok/s |
| `tg128` | 214.22 tok/s (597.51 ms) | 311.94 tok/s (410.34 ms) | **317.50 tok/s (403.15 ms)** | 356.64 tok/s |

## 3. Shared-Prefix 多请求基准对照 (`P=512, G=64`)

| 并发 `B` | KV 节省 | GTX 1060 (`sm_61`) | L4 优化前 | **L4 阶段 1 (`8b78d9a`, INT8 TC + 2D Cascade)** | L4 相对加速 (`Shared vs Indep`) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0% | 161.5 t/s | 194.7 t/s | **198.6 t/s** (348.91 ms) | 1.43x |
| 2 | 43.6% | 200.1 t/s | 264.5 t/s | 234.4 t/s (571.78 ms) | 1.74x |
| 4 | 65.4% | 373.5 t/s | 485.5 t/s | 430.7 t/s (574.43 ms) | 3.21x |
| 8 | 75.8% | 749.9 t/s | 965.6 t/s | 895.5 t/s (576.94 ms) | 6.69x |
| 16 | 81.2% | 1,418.2 t/s | 1,764.3 t/s | **1,883.6 t/s** (562.65 ms) | 13.93x |
| 32 | 83.9% | 2,133.7 t/s | 3,488.9 t/s | **3,688.0 t/s** (579.87 ms) | 27.03x |
| 64 | 85.3% | 3,470.5 t/s | 4,979.1 t/s (38.12x) | **6,942.3 t/s** (632.54 ms) | **49.56x** |

## 4. `sm_89` 物理墙差距分析与优化方向

1. **单请求 Decode (`344.1 tok/s` vs `~505 tok/s` 持续带宽墙)**：L4 拥有 58 个 SM，当前 GEMV 核函数按 `out_dim` 切分在 `n_embd=896` 时仅发射 ~56 个 Block（每 SM 不足 1 个 Block），存在严重 SM 欠饱和；需引入 **Split-K / 多 Warp 协同 GEMV** 策略（按 `sm_count` 条件触发）。
2. **大并发与 Prefill (`B=64` `4,979 tok/s` / `pp512` `27,015 tok/s`)**：当前 `CudaArchPolicy` 仍统一派发标量 `__dp4a` 瓦片核函数，尚未启用 `sm_80+` 硬件 **INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)**；启用后 `B=32/64` 与 `pp512` 算力上限将提升一个量级。
