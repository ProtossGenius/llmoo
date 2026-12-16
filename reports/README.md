<!-- FILE_PATH: reports/README.md -->
# llmoo Multi-Architecture Performance & Physical-Wall Reports

本目录汇总 `llmoo` 在不同 GPU/硬件架构上的单请求（`pp`/`tg`）与多请求共享前缀（Shared-Prefix `B=1..64`）实测基准、与 `llama.cpp` 的对照数据，以及各架构距离理论物理墙（Roofline 带宽/算力极限）的量化剖析。

## 报告索引

| 报告文件 | 目标模型 | 对比硬件架构 | 状态 |
| --- | --- | --- | --- |
| [`qwen2.5-0.5b_sm61_vs_sm89.md`](./qwen2.5-0.5b_sm61_vs_sm89.md) | Qwen2.5-0.5B-Instruct (`Q8_0`) | GTX 1060 (`sm_61`) vs NVIDIA L4 (`sm_89`) | 进行中（基线已就绪，待 `sm_89` 物理墙优化） |
| [`qwen4-35b-a3b_sm89.md`](./qwen4-35b-a3b_sm89.md) | Qwen4-35B-A3B (`Q4_0`) | NVIDIA L4 (`sm_89`) vs `llama.cpp` | 筹备中（模型下载与基准测试中） |
