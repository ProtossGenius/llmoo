#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/pass.hpp"
#include <cstddef>
#include <string>

namespace llmoo {

// 目标硬件物理规格（供 Roofline / 物理墙理论吞吐上限计算使用）
struct HardwareSpec {
    std::string device_name;
    double      peak_bw_gbps        = 0.0; // 标称峰值显存/统一内存带宽 (GB/s)
    double      sustained_bw_gbps   = 0.0; // 实测/经验持续只读带宽 (GB/s)
    double      peak_compute_tflops = 0.0; // 峰值矩阵算力 (FP16/BF16/INT8 TFLOP/s 或 TOP/s)
    int         compute_units       = 0;   // SM / GPU Core / CPU Core 数量
    size_t      vram_bytes          = 0;   // 显存或推荐 GPU 工作集容量 (bytes)
};

// 单次推理步的理论内存流量、计算量与物理墙极限
struct ModelTrafficStats {
    size_t total_weight_bytes          = 0;   // 模型总参数存储字节数
    size_t active_weight_bytes_per_tok = 0;   // 单 token 活跃读取权重字节数（MoE 按 Top-K/E 折算）
    size_t state_rw_bytes_per_tok      = 0;   // SSM / Conv 固定状态单步读写字节数
    size_t kv_read_bytes_per_tok       = 0;   // 在指定 n_past 下注意力读取 KV 字节数
    double flops_per_tok               = 0.0; // 单 token 前向矩阵乘理论 FLOPs (2 * M * K * N)
    double decode_bw_wall_tps          = 0.0; // Decode 单请求持续带宽物理墙 (tok/s)
    double decode_peak_bw_wall_tps     = 0.0; // Decode 单请求标称峰值带宽墙 (tok/s)
    double prefill_roofline_tps        = 0.0; // Prefill 长度 L 下的 Roofline 吞吐极限 (tok/s)
    double arithmetic_intensity_decode = 0.0; // Decode 算术强度 (FLOPs/Byte)
};

// 根据 CompiledIR、模型权重形状（精确 byte_size）、配置及目标硬件规格，计算物理墙理论性能
ModelTrafficStats compute_physical_wall(const CompiledIR&     compiled,
                                        const ModelConfig&    cfg,
                                        const TensorShapeMap& weight_shapes,
                                        const HardwareSpec&   hw,
                                        int                   prefill_len = 512,
                                        int                   decode_ctx  = 64);

} // namespace llmoo
