<!-- FILE_PATH: reports/qwen4-35b-a3b_sm89.md -->
# Qwen4-35B-A3B (`Q4_0`): NVIDIA L4 (`sm_89`) Benchmark & Physical-Wall Analysis

## 1. 模型与量化结构 (`bartowski/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-Q4_0.gguf`)

- **架构**：`qwen4exp`（40 个计算层 + 1 个 MTP 层；30 层 Gated DeltaNet + 10 层 Qwen Sparse Attention；4-stream Hyper-Connections `hc_count=4, low_rank=256`；256-expert Top-8 Sparse MoE + Gated Shared Expert；20B PLE N-gram 表）
- **文件体积**：`29.95 GiB`（其中 `per_layer_token_embd.weight` 约 `10.7 GiB` 卸载至 SSD/CPU，主体约 `19.2 GiB` 驻留 L4 23 GB 显存）
- **混合量化张量分布（共 912 个张量）**：`Q4_0 (383)`、`F32 (335)`、`Q8_0 (94)`、`Q5_0 (60)`、`BF16 (24)`、`Q4_1 (10)`、`Q6_K (5)`、`F16 (1)`

## 2. NVIDIA L4 (`sm_89`) 单请求基准 (`llama.cpp` CUDA, `-ot per_layer_token_embd=CPU -fa 1`)

| 场景 | `llama.cpp` (CUDA `sm_89`, `runs=3`) | 备注 |
| --- | --- | --- |
| `pp128` | **176.49 ± 9.39 tok/s** | `ngl=-1` 自动拟合 |
| `pp512` | **196.76 ± 2.51 tok/s** | `ngl=-1` 自动拟合 |
| `tg64` | **56.26 ± 0.41 tok/s** | 理论持续带宽墙 ~130 tok/s（若全层驻留 VRAM） |
| `tg128` | **57.43 ± 0.20 tok/s** | — |

## 3. 多并发基准 (`llama-batched-bench`, `P=256, G=64`, `-ot per_layer_token_embd=CPU -fa 1`)

> 注：`qwen4exp` 含循环状态层（Gated DeltaNet），`llama-batched-bench` 开启 `-pps`（共享前缀状态克隆）会触发框架断言，以下为独立请求多并发（`is_pp_shared=0, n_batch=1024, n_ubatch=512`）实测：

| 并发 `B` | `N_KV` | `T_PP (s)` | `S_PP (tok/s)` | `T_TG (s)` | `S_TG (tok/s)` | 总吞吐 `S (tok/s)` |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | 320 | 0.284 | **900.70** | 0.841 | **76.10** | 284.39 |
| `4` | 1280 | 0.421 | **2434.86** | 2.445 | **104.72** | 446.76 |

## 4. `llmoo` 原生 CUDA Qwen4-35B-A3B 后端落地路线

1. **已完成基础设施**：量化感知 IR 路由（`TensorShape::dtype` + `TargetCapabilities::fast_quant_mask / can_fuse_quant`）、`gguf_loader.hpp` 全量化枚举（`Q4_0 / Q4_1 / Q5_0 / Q6_K / Q8_0 / BF16`）、`sm_80+` 通用 INT8 Tensor Core (`mma.sync.m16n8k32`) 与 8-Warp `half2` FlashDecoding。
2. **下一步里程碑（独立迭代）**：
   - **B1（混合量化权重与 PLE 卸载）**：在 `cuda_backend.cu` 中支持 `Q4_0/Q4_1/Q5_0/Q6_K/BF16` 显存权重与 `per_layer_token_embd` SSD-mmap 按需查表，使 `29.95 GiB` 模型主体（`19.2 GiB`）零 OOM 载入 L4 24 GB VRAM；
   - **B2（Qwen4 复合算子 CUDA 核）**：按 `src/arch/qwen4.cpp` 声明图实现 `HC_EXPAND/PRE_MIX/INJECT/FINAL_MIX`、`GATED_DELTANET`（30 层 SSM）、`QSA_ATTENTION`（10 层 Top-K 稀疏注意力）、`SPARSE_MOE`（256-expert Top-8 + Shared Expert）与 `PLE_LAYER`。
