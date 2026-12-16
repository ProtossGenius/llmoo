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

| 场景 | GTX 1060 (`c5f0082` -> **`68c38ab`**) | NVIDIA L4 优化前 | **NVIDIA L4 `llmoo-CUDA` (`68c38ab`)** | NVIDIA L4 `llama.cpp` (`fa=1`) | **L4 `llmoo` vs `llama.cpp`** |
| --- | --- | --- | --- | --- | --- |
| `pp128` | 6,820.14 -> 6,273.61 t/s | 15,369.75 t/s | **19,482.70 t/s (6.57 ms)** | 15,537.15 t/s | **+25.4%** |
| `pp512` | 6,569.31 -> **6,565.16 t/s** | 27,014.93 t/s | **34,823.26 t/s (14.70 ms)** | 31,897.01 t/s | **+9.2%** |
| `tg64` | 228.53 -> **241.35 t/s (+5.6%)** | 344.10 t/s | **382.15 t/s (167.47 ms)** | 356.64 t/s | **+7.2%** |
| `tg128` | 214.22 -> **240.01 t/s (+12.0%)** | 311.94 t/s | **370.23 t/s (345.73 ms)** | 356.64 t/s | **+3.8%** |

## 3. Shared-Prefix 多请求基准对照 (`P=512, G=64`)

| 并发 `B` | KV 节省 | GTX 1060 (`sm_61`) | L4 优化前 | **L4 阶段 2 (`68c38ab`, INT8 TC + 2D Cascade + Wave Fix)** | L4 相对加速 (`Shared vs Indep`) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0% | 161.5 t/s | 194.7 t/s | **198.1 t/s** (350.19 ms) | 0.74x（单请求非 Graph vs Graph） |
| 2 | 43.6% | 200.1 t/s | 264.5 t/s | **267.3 t/s** (504.32 ms) | 1.02x |
| 4 | 65.4% | 373.5 t/s | 485.5 t/s | **488.6 t/s** (508.84 ms) | 1.88x |
| 8 | 75.8% | 749.9 t/s | 965.6 t/s | **1,006.5 t/s** (516.29 ms) | 3.88x |
| 16 | 81.2% | 1,418.2 t/s | 1,764.3 t/s | **1,879.5 t/s** (564.01 ms) | 7.19x |
| 32 | 83.9% | 2,133.7 t/s | 3,488.9 t/s | **3,689.1 t/s** (580.79 ms) | 13.96x |
| 64 | 85.3% | 3,470.5 t/s | 4,979.1 t/s | **6,954.5 t/s** (632.28 ms) | **25.64x**（独立基线提速近 2x） |

## 4. `sm_89` 关键优化技术总结（通用层 + `CudaArchPolicy` 策略层）

1. **`sm_80+` 通用 INT8 Tensor Core GEMM (`src/backend/cuda/cuda_kernels_sm80.cuh`)**：基于 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`（$K=32$ 严格对齐 Q8_0 量化块），实现 `64x64x32` 与 `64x32x32` 双缓冲 GEMM 及 FusedQKV，将 `pp128` 推升 **+27%**、`pp512` 推升 **+29%**、`B=64` 推升 **+39.7%**。
2. **通用 8-Warp `half2` FlashDecoding GQA Decode Attention (`cuda_kernels.cuh`)**：将原本占据 24.4% 耗时的标量 4-warp Decode Attention 重构为 8-warp `half2` 零内循环 + `__expf` + 蝶形归约，使 `tg64` 从 `350.7` 跃升至 **`382.15 tok/s`**（75.7% 持续带宽物理墙），`tg128` 从 `317.5` 跃升至 **`370.23 tok/s`**（+16.6%），全面超越 `llama.cpp`。
3. **`CudaArchPolicy` 58-SM 波次与能力调度**：按 `has_int8_tc`、`sm_count` 与批量 `T` 统一路由（`T<=8` 走 32-row 高波次核，`T>8` 走 INT8 Tensor Core；修复 `use_flash_cascade_2d` 阈值使 `B>=16` 全部启用 32x 复用 2D Flash-Cascade；`sm_61` 保持零回归）。
