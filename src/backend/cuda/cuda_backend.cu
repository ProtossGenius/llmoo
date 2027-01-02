// FILE_PATH: src/backend/cuda/cuda_backend.cu
#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/plugin_abi.hpp"
#include "cuda_kernels.cuh"
#include "cuda_kernels_sm61.cuh"
#include "cuda_kernels_sm80.cuh"
#if __has_include("cuda_mmq_dp4a.cuh")
#include "cuda_mmq_dp4a.cuh"
#define LLMOO_HAS_CUDA_MMQ_DP4A 1
#else
#define LLMOO_HAS_CUDA_MMQ_DP4A 0
#endif
#include "cuda_safetensors_quant.cuh"
#include "gguf_loader.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llmoo {

namespace {

#define LLMOO_CUDA_CHECK(expr)                                                          \
    do {                                                                                \
        cudaError_t _err = (expr);                                                      \
        if (_err != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[llmoo/cuda] CUDA error %s at %s:%d\n",               \
                         cudaGetErrorString(_err), __FILE__, __LINE__);                 \
            return false;                                                               \
        }                                                                               \
    } while (0)

int pad_up(int value, int align) {
    return ((value + align - 1) / align) * align;
}

struct DeviceWeight {
    std::string                 name;
    cuda_detail::GgmlTensorType type     = cuda_detail::GgmlTensorType::F32;
    std::vector<int64_t>        dims;     // [in_features, out_features] or [dim]
    int                         in_dim   = 0;
    int                         out_dim  = 0;
    size_t                      numel    = 0;

    // 根据类型持有显存指针：
    // - Q8_0 (SoA): d_qs [numel] int8 + d_scales [numel/32] half
    // - F16:        d_f16 [numel] half
    // - BF16:       d_bf16 [numel] uint16_t (sm_80+ native BF16 TensorCore)
    // - F32:        d_f32 [numel] float
    int8_t*   d_qs      = nullptr;
    half*     d_scales  = nullptr;
    half*     d_f16     = nullptr;
    uint16_t* d_bf16    = nullptr;
    float*    d_f32     = nullptr;
    uint8_t*  d_raw          = nullptr;
    size_t    raw_bytes      = 0;
    bool      is_host_mapped = false;
    st_quant::StQuantDesc st_q{};

    bool has_st_quant() const noexcept {
        return st_q.format != st_quant::StQuantFormat::None;
    }

    void free_dev() {
        auto rel = [&](void* p) {
            if (!p) return;
            if (is_host_mapped) cudaFreeHost(p);
            else                cudaFree(p);
        };
        rel(d_qs);     d_qs     = nullptr;
        rel(d_scales); d_scales = nullptr;
        rel(d_f16);    d_f16    = nullptr;
        rel(d_bf16);   d_bf16   = nullptr;
        rel(d_f32);    d_f32    = nullptr;
        rel(d_raw);    d_raw    = nullptr; raw_bytes = 0;
        is_host_mapped = false;
        st_q           = st_quant::StQuantDesc{};
    }
};

struct DeviceCache {
    ResolvedCacheSpec    spec;
    half*                d_contiguous = nullptr; // Non-null when entire cache bank fits in one contiguous VRAM alloc
    std::vector<half*>   layer_f16;
    std::vector<void*>   layer_h_mapped;
    std::vector<uint8_t> layer_host_mapped; // 0=VRAM(cudaMalloc), 1=HostMapped(cudaHostAlloc), 2=Managed(cudaMallocManaged)
    size_t               layer_bytes = 0;
    size_t               bytes       = 0;

    half* layer_ptr(int layer) const noexcept {
        if (layer_f16.empty()) return nullptr;
        const size_t idx = (layer >= 0 && static_cast<size_t>(layer) < layer_f16.size())
            ? static_cast<size_t>(layer) : 0u;
        return layer_f16[idx];
    }

    void free_dev() {
        if (d_contiguous) {
            cudaFree(d_contiguous);
            d_contiguous = nullptr;
        } else {
            for (size_t l = 0; l < layer_f16.size(); ++l) {
                if (l < layer_host_mapped.size() && layer_host_mapped[l] == 1u) {
                    if (l < layer_h_mapped.size() && layer_h_mapped[l]) cudaFreeHost(layer_h_mapped[l]);
                    else if (layer_f16[l]) cudaFreeHost(layer_f16[l]);
                } else if (layer_f16[l]) {
                    cudaFree(layer_f16[l]);
                }
            }
        }
        layer_f16.clear();
        layer_h_mapped.clear();
        layer_host_mapped.clear();
        layer_bytes = 0;
        bytes       = 0;
    }
};

enum class Q8GemmStrategy {
    WarpGemv128B,       // T == 1: 128B 合并访存 Warp GEMV（带宽受限最优）
    Dp4aSkinny32x16K64, // sm_61~75 小批量 (2 <= T <= 16/32)：32x16x64 双缓冲 DP4A
    Dp4aTile64x64,      // sm_61~75 大并发/Prefill：64x64x32 双缓冲 DP4A
    TensorCore64x32,    // sm_80+ 中小批量 (2 <= T <= 32)：INT8 mma.sync.m16n8k32 64x32x32
    TensorCore64x64,    // sm_80+ 大批量/Prefill (T > 32)：INT8 mma.sync.m16n8k32 64x64x32
    FallbackCublasF32,  // 无硬件 DP4A 时的通用回退
};

// 基于硬件能力 (cudaDeviceProp) 与问题规模的通用调度策略层
struct CudaArchPolicy {
    int    major              = 0;
    int    minor              = 0;
    int    sm_count           = 1;
    size_t l2_bytes           = 4ULL << 20;
    size_t vram_bytes         = 4ULL << 30;
    size_t max_optin_smem     = 49152;
    bool   has_dp4a                   = false;
    bool   has_fp16_tc                = false;
    bool   has_int8_tc                = false;
    bool   has_turing_int8_tc         = false;
    bool   has_half_rate_fp16_f32_tc  = false;

    void init(const cudaDeviceProp& prop) {
        major                     = prop.major;
        minor                     = prop.minor;
        sm_count                  = std::max(1, prop.multiProcessorCount);
        l2_bytes                  = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (4ULL << 20);
        vram_bytes                = prop.totalGlobalMem;
        max_optin_smem            = static_cast<size_t>(std::max(prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin));
        has_dp4a                  = (major > 6) || (major == 6 && minor >= 1);
        has_fp16_tc               = (major >= 7);
        has_int8_tc               = (major >= 8);
        has_turing_int8_tc        = ((major > 7) || (major == 7 && minor >= 5)) &&
                                    (max_optin_smem >= cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES);
        // Architectures (sm_86/87/89) where FP16-TC with FP32 accumulation runs at half the rate of
        // FP16-accum and 1/4 the rate of INT8-TC (m16n8k32.s8), with <= 100 KB opt-in SMEM per SM.
        has_half_rate_fp16_f32_tc = (major == 8 && minor >= 6);
    }

    int gemv_warps_per_block(int out_dim) const {
        if (out_dim <= sm_count * 4) return 1;
        // High-SM GPUs (T4 40 SM / L4 58 SM / A100 108 SM / H100 132 SM): 2-warp/block doubles wave coverage
        if (sm_count >= 32 && out_dim <= sm_count * 64) return 2;
        return 4;
    }

    // Single-kernel multi-warp-per-row K-parallelism for high-SM HBM GPUs (sm_count >= 80):
    // Zero extra launch overhead & zero split-K DRAM buffer; boosts warps/SM from ~8-10 to 20-40 on skinny projections!
    int gemv_warps_per_row(int out_dim, int in_dim, bool is_k_quant) const {
        if (sm_count < 80 || out_dim <= 0 || out_dim >= sm_count * 16) return 1;
        const int n_units       = is_k_quant ? (in_dim >> 8) : (in_dim >> 5);
        const int min_per_warp  = is_k_quant ? 4 : 16;
        if (n_units < min_per_warp * 2) return 1;
        const int target_warps = sm_count * 24;
        int nw = (target_warps + out_dim - 1) / out_dim;
        if (nw >= 4 && n_units >= min_per_warp * 4) return 4;
        if (nw >= 2) return 2;
        return 1;
    }

    int gemv_split_k(int out_dim, int in_dim, bool is_k_quant) const {
        if (out_dim <= 0 || out_dim >= 2 * sm_count) return 1;
        const int n_units = is_k_quant ? (in_dim >> 8) : (in_dim >> 5);
        const int min_per_split = is_k_quant ? 4 : 8;
        if (n_units < min_per_split * 2) return 1;
        int sk = std::min(8, std::max(1, (sm_count * 2) / out_dim));
        sk = std::min(sk, std::max(1, n_units / min_per_split));
        return (sk >= 2) ? sk : 1;
    }

    // SM-occupancy & VRAM-bounded FP16 scratch tile budget for Prefill TensorCore GEMM:
    // - High-SM high-VRAM GPUs (sm_count >= 80 && vram >= 24 GiB): 144 MiB wave-saturating
    //   ping-pong tiles saturate all SMs at 140-285+ TFLOPS while 2-stream cross-step prefetch hides dequant!
    // - Mid/Small GPUs (sm_count < 80): retain proven 72/36/16 MiB full-wave tiles for zero regression.
    size_t prefill_tile_f16_elems() const {
        if (sm_count >= 80 && vram_bytes >= (size_t(24) << 30)) {
            return (size_t(144) << 20) / sizeof(half);
        }
        const size_t min_bytes = (vram_bytes >= (size_t(12) << 30))
            ? (size_t(72) << 20)
            : ((vram_bytes >= (size_t(8) << 30)) ? (size_t(36) << 20) : (size_t(16) << 20));
        const size_t max_bytes = std::max(min_bytes, size_t(32) << 20);
        const size_t target_bytes = std::clamp(std::max(l2_bytes * size_t(4), min_bytes), min_bytes, max_bytes);
        return target_bytes / sizeof(half);
    }

    // SM-wave-aligned chunk row count for 2-stream overlapped dequant + FP16 TensorCore GEMM:
    int prefill_wave_chunk_rows(int out_dim, int in_dim, int L) const {
        const size_t full_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * sizeof(half);
        const int max_rows = std::max(1, std::min(out_dim, static_cast<int>(prefill_tile_f16_elems() / std::max(1, in_dim))));
        if (sm_count >= 80 && vram_bytes >= (size_t(24) << 30)) {
            if (max_rows >= out_dim) return out_dim;
            // Balanced even split across the minimum number of 144 MiB wave-saturating chunks (eliminates tiny tail waves!)
            const int n_chunks = (out_dim + max_rows - 1) / max_rows;
            int ch = (out_dim + n_chunks - 1) / n_chunks;
            if (ch >= 128) ch = ((ch + 127) / 128) * 128;
            if (ch > max_rows) {
                ch = (max_rows >= 128) ? ((max_rows / 128) * 128) : max_rows;
            }
            return std::max(1, std::min(out_dim, ch));
        }
        const int nt_m     = std::max(1, (L + 127) / 128);
        const int wave_rows = std::max(256, ((sm_count + nt_m - 1) / nt_m) * 256);
        int ch = max_rows;
        if (out_dim >= wave_rows * 2 && ch >= out_dim &&
            full_bytes > l2_bytes * size_t(4)) {
            // Split large >=2-wave matrices into wave-aligned ping-pong chunks so dequant overlaps behind GEMM!
            ch = ((out_dim / 2) / wave_rows) * wave_rows;
            if (ch < wave_rows) ch = wave_rows;
        }
        if (ch < out_dim) {
            if (ch >= wave_rows)     ch = (ch / wave_rows) * wave_rows;
            else if (ch >= 256)      ch = (ch / 256) * 256;
            else if (ch >= 64)       ch = (ch / 64) * 64;
        }
        return std::max(1, ch);
    }

    // Architectures with FP16 TensorCores (major >= 7):
    // - Turing/Volta (!has_int8_tc): FP16 TC cublasGemmEx beats DP4A for M >= 16.
    // - Ampere+ (has_int8_tc): small L2-resident Q8_0 matrices that under-fill 2*sm_count CTAs
    //   use cuBLASLt Split-K FP16 TC to saturate all SMs while staying 100% L2-resident!
    bool use_fp16_tc_for_q8(int T, int out_dim = 0, int in_dim = 0) const {
        if (!has_fp16_tc || T < 16) return false;
        if (!has_int8_tc) return true;
        if (out_dim > 0 && in_dim > 0) {
            const size_t w_f16_bytes = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim) * sizeof(half);
            const int n_tiles = ((out_dim + 63) / 64) * ((T + 63) / 64);
            // 1) Small L2-resident projections (<= 50% L2) saturate better via cuBLASLt FP16 TC
            // 2) Large-M (T > 256) on high-SM GPUs: 2-stream cross-step dequant + cuBLAS FP16 TC (~190 TF) beats 64x64 INT8-TC (~58 TF)!
            if (w_f16_bytes * size_t(2) <= l2_bytes && (n_tiles < sm_count * 4 || sm_count >= 80)) {
                return true;
            }
            if (T > 256 && sm_count >= 80) {
                return true;
            }
        }
        return false;
    }

    // Ampere+ (sm_80+) Zero-Dequant W4A16 (Q4_K) / W6A16 (Q6_K) / W8A16 (Q8_0) FP16-TC Stream-K GEMM crossover:
    // Eliminates 4 B/weight FP16 HBM dequant write+read traffic (2x faster than dequant+cuBLAS at M <= 256
    // on full-rate FP16-F32 GPUs; on half-rate FP16-F32 GPUs, non-L2-resident matrices route to 4x-throughput INT8-TC MMQ).
    bool use_ampere_wxa16_tc(cuda_detail::GgmlTensorType type, int M, int N, int K) const {
        if (!has_int8_tc || M < 16 || M > 256 || N <= 0) return false;
        const size_t w_f16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(half);
        if (has_half_rate_fp16_f32_tc && w_f16_bytes * size_t(2) > l2_bytes) {
            return false;
        }
        if (type == cuda_detail::GgmlTensorType::Q4_K || type == cuda_detail::GgmlTensorType::Q6_K) {
            return (K & 255) == 0;
        }
        if (type == cuda_detail::GgmlTensorType::Q8_0 && (K & 63) == 0) {
            // Keep L2-resident small Q8_0 matrices on cuBLAS FP16-TC; route large HBM-bound Q8_0 matrices to W8A16!
            return (w_f16_bytes * size_t(2) > l2_bytes);
        }
        return false;
    }

    // General roofline crossover for zero-dequant INT8 TensorCore MMQ vs FP16-TC cuBLAS/W4A16:
    //   - sm_75 (!has_int8_tc, 4 MB L2): Stream-K 128x128x256 INT8-TC MMQ wins on large matrices (>4x L2) for M in 16..192.
    //   - sm_86/87/89 (has_half_rate_fp16_f32_tc): INT8-TC (m16n8k32.s8) delivers 4x the compute peak of FP16-F32 TC
    //     at 2 CTAs/SM (40 KB SMEM) with zero FP16 DRAM dequant amplification -> wins across all M >= 16 when > 50% L2!
    //   - sm_80/90/120 (full-rate FP16-F32): WxA16 / 2-stream FP16-TC cuBLAS sustains 190-280+ TFLOPS.
    bool use_turing_tc_mmq(cuda_detail::GgmlTensorType type, int M, int N, int K, size_t group_fp16_bytes = 0) const {
        if (!has_turing_int8_tc || M < 16 || (K & 31) != 0) return false;
        const size_t w_f16_bytes = (group_fp16_bytes > 0)
            ? group_fp16_bytes
            : (static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(half));
        if (has_half_rate_fp16_f32_tc) {
            if (w_f16_bytes * size_t(2) <= l2_bytes) return false;
            if ((K & 255) != 0) return false;
            return (type == cuda_detail::GgmlTensorType::Q4_K || type == cuda_detail::GgmlTensorType::Q6_K);
        }
        if (has_int8_tc || M > 192) return false;
        if (w_f16_bytes <= l2_bytes * size_t(4)) return false;
        if (type == cuda_detail::GgmlTensorType::Q8_0) return true;
        if ((K & 255) != 0) return false;
        return (type == cuda_detail::GgmlTensorType::Q4_K || type == cuda_detail::GgmlTensorType::Q6_K);
    }

    // Cost-model crossover hook for zero-dequant __dp4a MMQ (cuda_mmq_dp4a.cuh):
    // - sm_61 (!has_fp16_tc): always delegates to __dp4a MMQ for all M > 1.
    // - sm_75+ (has_fp16_tc): uses __dp4a MMQ at low-M below FP16 TensorCore fused-GEMM crossover.
#if LLMOO_HAS_CUDA_MMQ_DP4A
    bool should_use_mmq_prefill(int M, int N, int K, int bits_per_weight) const {
        if (!llmoo::cuda_mmq::should_use_mmq_prefill(major, minor, l2_bytes, M, N, K, bits_per_weight)) return false;
        if (!has_fp16_tc) return true;
        return M <= ((bits_per_weight >= 8) ? 32 : 16);
    }
#endif

    int argmax_grid_blocks(int out_dim, int warps_per_blk) const {
        // Wave-aligned grid for multi-SM GPUs (sm_count*16 blocks, eliminating wave tail on large vocab!)
        const int max_blocks  = (sm_count >= 32) ? std::min(2048, sm_count * 16)
                                                 : std::min(1024, std::max(256, sm_count * 24));
        const int need_blocks = (out_dim + warps_per_blk - 1) / warps_per_blk;
        return std::max(1, std::min(max_blocks, need_blocks));
    }

    Q8GemmStrategy select_q8_gemm(int T, int out_dim, int in_dim) const {
        if ((in_dim & 31) != 0) return Q8GemmStrategy::FallbackCublasF32;
        if (T == 1) return Q8GemmStrategy::WarpGemv128B;
        if (has_int8_tc) {
            if (T <= 8) return Q8GemmStrategy::Dp4aSkinny32x16K64;
            if (T <= 32) return Q8GemmStrategy::TensorCore64x32;
            return Q8GemmStrategy::TensorCore64x64;
        }
        if (!has_dp4a) return Q8GemmStrategy::FallbackCublasF32;
        if (T <= 16) return Q8GemmStrategy::Dp4aSkinny32x16K64;
        if (T <= 32 && ((out_dim + 63) / 64) < sm_count * 2) return Q8GemmStrategy::Dp4aSkinny32x16K64;
        return Q8GemmStrategy::Dp4aTile64x64;
    }

    // 通用带宽复用-波次感知策略：P >= 64 且至少填满 2 个 32-row tile 时启用 2D 32x 复用 Flash-Cascade
    bool use_flash_cascade_2d(int cur_T, int P, int n_head, int n_head_kv, int head_dim) const {
        if (head_dim != 64 || P < 64 || n_head_kv <= 0) return false;
        const int gqa_group  = n_head / n_head_kv;
        const int total_q    = cur_T * gqa_group;
        if (total_q < 64) return false;
        const int blocks_2d  = ((total_q + 31) / 32) * n_head_kv;
        const int min_blocks = std::min((sm_count * 4 + 4) / 5, 8);
        return blocks_2d >= min_blocks;
    }
};

inline int ggml_to_quant_kind(cuda_detail::GgmlTensorType t) noexcept {
    switch (t) {
        case cuda_detail::GgmlTensorType::Q8_0: return cuda_kernels::QK_Q8_0;
        case cuda_detail::GgmlTensorType::Q4_0: return cuda_kernels::QK_Q4_0;
        case cuda_detail::GgmlTensorType::Q5_0: return cuda_kernels::QK_Q5_0;
        case cuda_detail::GgmlTensorType::Q4_K: return cuda_kernels::QK_Q4_K;
        case cuda_detail::GgmlTensorType::Q6_K: return cuda_kernels::QK_Q6_K;
        default: return -1;
    }
}

[[maybe_unused]] inline int ggml_bits_per_weight(cuda_detail::GgmlTensorType t) noexcept {
    switch (t) {
        case cuda_detail::GgmlTensorType::Q4_0:
        case cuda_detail::GgmlTensorType::Q4_K: return 4;
        case cuda_detail::GgmlTensorType::Q5_0: return 5;
        case cuda_detail::GgmlTensorType::Q6_K: return 6;
        case cuda_detail::GgmlTensorType::Q8_0: return 8;
        default: return 16;
    }
}

inline const char* cuda_fused_step_kind_name(FusedStepKind k) noexcept {
    switch (k) {
        case FusedStepKind::SingleOp:            return "SingleOp";
        case FusedStepKind::FusedQKV:            return "FusedQKV";
        case FusedStepKind::FusedParallelLinear: return "FusedParallelLinear";
        case FusedStepKind::FusedGateUpSwiGLU:   return "FusedGateUpSwiGLU";
        case FusedStepKind::FusedGateUpGeGLU:    return "FusedGateUpGeGLU";
        case FusedStepKind::FusedRopeCache:      return "FusedRopeCache";
        case FusedStepKind::FusedResidualNorm:   return "FusedResidualNorm";
        case FusedStepKind::FusedLinearResidual: return "FusedLinearResidual";
        case FusedStepKind::FusedElemChain:      return "FusedElemChain";
        case FusedStepKind::FusedMoeRouterTopK:  return "FusedMoeRouterTopK";
        case FusedStepKind::FusedNormAdaLN:      return "FusedNormAdaLN";
        case FusedStepKind::FusedGateResidual:   return "FusedGateResidual";
    }
    return "SingleOp";
}

} // namespace

class CudaBackend final : public Backend {
public:
    CudaBackend() {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaGetDeviceProperties(&prop_, dev);
            policy_.init(prop_);
            std::snprintf(name_buf_, sizeof(name_buf_), "CUDA(%s,sm_%d%d)",
                          prop_.name, prop_.major, prop_.minor);
        } else {
            std::snprintf(name_buf_, sizeof(name_buf_), "CUDA");
        }
        cudaStreamCreate(&stream_);
        cudaStreamCreateWithFlags(&dequant_stream_, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&ev_act_ready_, cudaEventDisableTiming);
        for (int i = 0; i < 2; ++i) {
            cudaEventCreateWithFlags(&ev_deq_[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_gemm_[i], cudaEventDisableTiming);
        }
        cublasCreate(&cublas_);
        cublasSetStream(cublas_, stream_);
        cublasLtCreate(&cublas_lt_);
        cudaMallocHost(&h_tok_pinned_, sizeof(int32_t));
        if (policy_.has_turing_int8_tc) {
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x128_streamk_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x64_streamk_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q4K_64_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_64x128_streamk_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q4K_64x128_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_64x128_kernel<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_64x128_kernel<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x128_streamk_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q6K_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x64_streamk_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q6K_64_SMEM_BYTES));
            cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_64x128_streamk_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(cuda_kernels::MMQ_TC_Q6K_64x128_SMEM_BYTES));
            if (policy_.max_optin_smem >= cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES) {
                // Keep default L1/SMEM carveout (64 KB L1 + 64 KB SMEM since 57.3 KB <= 64 KB!) for max __ldg weight cache BW!
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_dp_kernel<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_dp_kernel<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_kernel<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_kernel<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<false, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<false, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<true, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<true, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_dp_kernel<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_dp_kernel<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_kernel<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES));
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_kernel<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES));
            }
            if (policy_.major >= 8 && policy_.max_optin_smem >= 2u * cuda_kernels::MMQ_TC_Q4K_64x128_SMEM_BYTES) {
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_64x128_streamk_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_64x128_streamk_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
            }
            if (policy_.major >= 8 && policy_.max_optin_smem >= 2u * cuda_kernels::MMQ_TC_Q4K_64_SMEM_BYTES) {
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q4_k_q8_1_128x64_streamk_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(cuda_kernels::mmq_tc_q6_k_q8_1_128x64_streamk_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
            }
        }
        if (policy_.has_int8_tc) {
            constexpr int smem64  = static_cast<int>(cuda_kernels_sm80::wxa16_tc_smem_bytes<64>());
            constexpr int smem128 = static_cast<int>(cuda_kernels_sm80::wxa16_tc_smem_bytes<128>());
            cudaFuncSetAttribute(cuda_kernels_sm80::w4a16_q4k_tc_streamk_sm80_kernel<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
            cudaFuncSetAttribute(cuda_kernels_sm80::w4a16_q4k_tc_streamk_sm80_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
            cudaFuncSetAttribute(cuda_kernels_sm80::w6a16_q6k_tc_streamk_sm80_kernel<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
            cudaFuncSetAttribute(cuda_kernels_sm80::w6a16_q6k_tc_streamk_sm80_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
            cudaFuncSetAttribute(cuda_kernels_sm80::w8a16_q8_0_tc_streamk_sm80_kernel<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
            cudaFuncSetAttribute(cuda_kernels_sm80::w8a16_q8_0_tc_streamk_sm80_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem128);
            cudaFuncSetAttribute(cuda_kernels_sm80::w4a16_q4k_tc_streamk_sm80_kernel<64>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(cuda_kernels_sm80::w4a16_q4k_tc_streamk_sm80_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(cuda_kernels_sm80::w6a16_q6k_tc_streamk_sm80_kernel<64>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(cuda_kernels_sm80::w6a16_q6k_tc_streamk_sm80_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(cuda_kernels_sm80::w8a16_q8_0_tc_streamk_sm80_kernel<64>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(cuda_kernels_sm80::w8a16_q8_0_tc_streamk_sm80_kernel<128>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
    }

    ~CudaBackend() override {
        release_all();
        if (h_tok_pinned_)   cudaFreeHost(h_tok_pinned_);
        if (cublas_lt_)      cublasLtDestroy(cublas_lt_);
        if (cublas_)         cublasDestroy(cublas_);
        for (int i = 0; i < 2; ++i) {
            if (ev_deq_[i])  cudaEventDestroy(ev_deq_[i]);
            if (ev_gemm_[i]) cudaEventDestroy(ev_gemm_[i]);
        }
        if (ev_act_ready_)   cudaEventDestroy(ev_act_ready_);
        if (dequant_stream_) cudaStreamDestroy(dequant_stream_);
        if (stream_)         cudaStreamDestroy(stream_);
    }

    const char* name() const override { return name_buf_; }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        hw.device_name   = name_buf_;
        hw.compute_units = prop_.multiProcessorCount;
        hw.vram_bytes    = prop_.totalGlobalMem;
        // 理论显存峰值带宽: memoryClockRate (kHz) * 2 (DDR) * (memoryBusWidth / 8)
        int mem_clock_khz = 0;
        cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
        int clock_khz = 0;
        cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
        if (mem_clock_khz > 0 && prop_.memoryBusWidth > 0) {
            hw.peak_bw_gbps      = 2.0 * static_cast<double>(mem_clock_khz) * 1e3 *
                                   (static_cast<double>(prop_.memoryBusWidth) / 8.0) / 1e9;
            hw.sustained_bw_gbps = hw.peak_bw_gbps * 0.88; // 典型 CUDA 持续只读带宽 (~88% 标称峰值)
        }
        // 按架构估算 INT8 TensorCore / DP4A 峰值算力 (TOP/s)
        const double ghz = (clock_khz > 0) ? (static_cast<double>(clock_khz) / 1e6) : 1.5;
        double ops_per_sm_per_clk = 128.0 * 2.0; // FP32 fallback
        if (prop_.major >= 9)      ops_per_sm_per_clk = 4096.0; // Hopper INT8 TC
        else if (prop_.major == 8) ops_per_sm_per_clk = 2048.0; // Ampere/Ada INT8 TC (sparse off)
        else if (prop_.major == 7) ops_per_sm_per_clk = 1024.0; // Turing INT8 TC
        else if (prop_.major == 6 && prop_.minor >= 1) ops_per_sm_per_clk = 1024.0; // Pascal DP4A
        hw.peak_compute_tflops = static_cast<double>(prop_.multiProcessorCount) * ops_per_sm_per_clk * ghz / 1e3;
        return hw;
    }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name          = name_buf_;
        caps.compute_major        = prop_.major;
        caps.compute_minor        = prop_.minor;
        caps.has_int8_dp4a        = (prop_.major > 6) || (prop_.major == 6 && prop_.minor >= 1);
        caps.has_fp16_tensor_core = (prop_.major >= 7);
        caps.supports_cuda_graph  = true;
        caps.preferred_kv_dtype   = DType::F16;

        // 明确声明原生支持的算子集合（Qwen2 / Llama / MLP 全原生，Qwen4 专属复合算子编译期拦截）
        caps.supported_ops_mask = 0;
        caps.allow_op(OpType::EMBEDDING);
        caps.allow_op(OpType::RMS_NORM);
        caps.allow_op(OpType::LINEAR);
        caps.allow_op(OpType::ROPE_NEOX);
        caps.allow_op(OpType::CACHE_APPEND);
        caps.allow_op(OpType::CACHE_RING);
        caps.allow_op(OpType::CACHE_SET);
        caps.allow_op(OpType::GQA_ATTENTION);
        caps.allow_op(OpType::CASCADE_GQA_ATTENTION);
        caps.allow_op(OpType::SWIGLU);
        caps.allow_op(OpType::RELU);
        caps.allow_op(OpType::GELU);
        caps.allow_op(OpType::SILU);
        caps.allow_op(OpType::SIGMOID);
        caps.allow_op(OpType::RESIDUAL_ADD);
        caps.allow_op(OpType::GEGLU);
        caps.allow_op(OpType::LAYER_NORM);
        caps.allow_op(OpType::SLICE_QKV);
        caps.allow_op(OpType::SPATIAL_MERGE);
        caps.allow_op(OpType::BIDIR_ATTENTION);
        caps.allow_op(OpType::LOGIT_SOFTCAP);
        caps.allow_op(OpType::EW_MUL);
        caps.allow_op(OpType::EW_ADD);
        caps.allow_op(OpType::SCALE);
        caps.allow_op(OpType::SLICE);
        caps.allow_op(OpType::CONV1D);
        caps.allow_op(OpType::CROSS_ATTENTION);
        caps.allow_op(OpType::MEAN_POOL);
        caps.allow_op(OpType::L2_NORM);
        caps.allow_op(OpType::TRANSPOSE);
        caps.allow_op(OpType::ADD_SCALAR);
        caps.allow_op(OpType::CONCAT);
        caps.allow_op(OpType::GROUP_NORM);
        caps.allow_op(OpType::CONV3D);
        caps.allow_op(OpType::DEPTH_TO_SPACE_3D);
        caps.allow_op(OpType::CONV_TRANSPOSE_1D);
        caps.allow_op(OpType::SNAKE_BETA);
        caps.allow_op(OpType::APPLY_ROPE);
        caps.allow_op(OpType::ADALN_MODULATE);

        // 启用量化感知 + 目标感知 IR 融合：支持同构与异构量化权重融合（QKV/GateUp），全原生高速量化核能力
        caps.fuse_qkv                 = true;
        caps.fuse_gate_up_swiglu      = true;
        caps.fuse_gate_up_geglu       = true;
        caps.fuse_residual_norm       = true;
        caps.fuse_rope_cache          = true;
        caps.fuse_linear_residual     = true;
        caps.fuse_elem_chain          = false;
        caps.fuse_norm_adaln          = true;
        caps.fuse_gate_residual       = true;
        caps.allow_mixed_quant_fusion = true;
        caps.fast_quant_mask          = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) |
                                        dtype_bit(DType::Q5_0) | dtype_bit(DType::Q4_K) |
                                        dtype_bit(DType::Q6_K) |
                                        dtype_bit(DType::F16)  | dtype_bit(DType::F32) |
                                        (policy_.major >= 8 ? dtype_bit(DType::BF16) : 0u);
        caps.kernel_catalog           = cuda_kernel_catalog();
        return caps;
    }

    // ========================================================================
    // 底层算子目录（Kernel Catalog）：由编译期 Pass 7 依据本机实测择优（未选择时沿用 CudaArchPolicy 默认启发式）
    //   Decode (M=1, Linear / GateUp / QKV)：
    //     - cuda.gemv.w{1,2,4}       : 融合/单矩阵 1-warp/row 内核，每 block 1/2/4 warp
    //     - cuda.gu.mw4              : Q4_K 融合 Gate+Up+GLU 每 row 4-warp 内核（突破硬编码 in_dim>=4096 门槛）
    //     - cuda.gemv.splitk{2,4,8}  : K 维切分 + reduce（融合 GateUp/QKV 选择时自动走 K 并行分拆 GEMV）
    //     - cuda.gemv.mwrow{2,4}     : 每 row 多 warp 协同归约
    //   Prefill (M>=2, Linear / FusedLinearResidual / GateUp / QKV)：
    //     - cuda.gemm.tc_mmq_fullk   : sm_80+ 128x128 Full-K 零反量化 INT8-TC MMQ（含 Q4_K 融合 Gate+Up+GLU）
    //     - cuda.gemm.tc_mmq_streamk : sm_75+ 2-CTA/SM (128x64 / 64x128 / 64x64) INT8-TC Stream-K MMQ
    //     - cuda.gemm.wxa16_bm{64,128}: sm_80+ 零反量化 W4A16/W6A16/W8A16 FP16-TC Stream-K（BM=64 / BM=128）
    //     - cuda.gemm.fp16_cublas    : 2-stream 异步 FP16 反量化 + cublasGemmEx（含打包 QKV / GateUp）
    //     - cuda.gemm.dp4a_mmq       : 零反量化标量 __dp4a MMQ
    //     - cuda.q8gemm.{skinny,tile64,tc64x32,tc64x64}: Q8_0 专用 INT8-TC / DP4A 分块 GEMM
    // ========================================================================
    std::vector<KernelVariantDesc> cuda_kernel_catalog() const {
        const uint32_t lin = kernel_op_class_bit(KernelOpClass::Linear);
        const uint32_t gu  = kernel_op_class_bit(KernelOpClass::GateUp);
        const uint32_t qkv = kernel_op_class_bit(KernelOpClass::QKV);
        const uint32_t all = lin | gu | qkv;
        const uint32_t q32 = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) | dtype_bit(DType::Q5_0);
        const uint32_t qk  = dtype_bit(DType::Q4_K) | dtype_bit(DType::Q6_K);
        const uint32_t q4k = dtype_bit(DType::Q4_K);
        const uint32_t q8  = dtype_bit(DType::Q8_0);

        std::vector<KernelVariantDesc> cat;
        auto add_q = [&](const char* id, uint32_t cls, int m_min, int m_max) {
            cat.push_back(KernelVariantDesc{id, cls, q32, m_min, m_max, 32});
            cat.push_back(KernelVariantDesc{id, cls, qk,  m_min, m_max, 256});
        };

        // Decode (M = 1)
        for (const char* id : {"cuda.gemv.w1", "cuda.gemv.w2", "cuda.gemv.w4",
                               "cuda.gemv.splitk2", "cuda.gemv.splitk4",
                               "cuda.gemv.mwrow2", "cuda.gemv.mwrow4"}) {
            add_q(id, all, 1, 1);
        }
        add_q("cuda.gemv.splitk8", lin, 1, 1);
        cat.push_back(KernelVariantDesc{"cuda.gu.mw4", gu, q4k, 1, 1, 256});

        // Prefill (M >= 2)
#if LLMOO_HAS_CUDA_MMQ_DP4A
        if (policy_.has_turing_int8_tc && policy_.major >= 8 &&
            policy_.max_optin_smem >= cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES) {
            cat.push_back(KernelVariantDesc{"cuda.gemm.tc_mmq_fullk", all, qk, 2, INT_MAX, 256});
        }
        if (policy_.has_turing_int8_tc) {
            cat.push_back(KernelVariantDesc{"cuda.gemm.tc_mmq_streamk", all, qk, 2, INT_MAX, 256});
            cat.push_back(KernelVariantDesc{"cuda.gemm.tc_mmq_streamk", all, q8, 2, INT_MAX, 32});
        }
        if (policy_.has_dp4a) {
            add_q("cuda.gemm.dp4a_mmq", all, 2, INT_MAX);
        }
#endif
        if (policy_.has_int8_tc) {
            for (const char* id : {"cuda.gemm.wxa16_bm64", "cuda.gemm.wxa16_bm128"}) {
                cat.push_back(KernelVariantDesc{id, all, qk, 2, INT_MAX, 256});
                cat.push_back(KernelVariantDesc{id, all, q8, 2, INT_MAX, 64});
            }
        }
        if (policy_.has_fp16_tc) {
            add_q("cuda.gemm.fp16_cublas", all, 2, INT_MAX);
        } else if (policy_.has_dp4a) {
            // 非 TensorCore GPU（如 Pascal sm_61）保留 no_mmq 作为反量化 cuBLAS SGEMM 对比基线
            add_q("cuda.gemm.no_mmq", lin, 2, INT_MAX);
        }
        if (policy_.has_dp4a) {
            cat.push_back(KernelVariantDesc{"cuda.q8gemm.skinny", lin | qkv, q8, 2, INT_MAX, 32});
            cat.push_back(KernelVariantDesc{"cuda.q8gemm.tile64", lin | qkv, q8, 2, INT_MAX, 32});
        }
        if (policy_.has_int8_tc) {
            cat.push_back(KernelVariantDesc{"cuda.q8gemm.tc64x32", all, q8, 2, INT_MAX, 32});
            cat.push_back(KernelVariantDesc{"cuda.q8gemm.tc64x64", all, q8, 2, INT_MAX, 32});
        }
        // Dense F16 / BF16 cuBLASLt GEMM + Epilogue heuristic cache
        if (policy_.has_fp16_tc) {
            const uint32_t dense_dt = dtype_bit(DType::F16) | (policy_.major >= 8 ? dtype_bit(DType::BF16) : 0u);
            cat.push_back(KernelVariantDesc{"cuda.gemm.cublaslt", lin, dense_dt, 2, INT_MAX, 8});
        }
        // Bidirectional / Cross-Attention kernels
        const uint32_t attn = kernel_op_class_bit(KernelOpClass::Attention);
        if (policy_.major >= 8) {
            cat.push_back(KernelVariantDesc{"cuda.attn.flash_mma_sm80", attn, 0u, 16, INT_MAX, 64});
        }
        if (policy_.has_fp16_tc) {
            cat.push_back(KernelVariantDesc{"cuda.attn.cublas_strided", attn, 0u, 8, INT_MAX, 8});
        }
        return cat;
    }

    // ===== 编译期选择结果的运行时索引（按 op 与按权重；存放副本，避免悬垂引用） =====
    static uint64_t kernel_choice_hash(const CompiledIR& c) noexcept {
        uint64_t h   = 1469598103934665603ULL;
        auto     mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(c.ir.ops.size()));
        for (const auto& st : c.exec_plan) {
            if (st.kernel_choices.empty()) continue;
            mix(static_cast<uint64_t>(st.op_begin));
            for (const auto& kc : st.kernel_choices) {
                mix(static_cast<uint64_t>(static_cast<uint32_t>(kc.m_max)));
                for (char ch : kc.id) mix(static_cast<unsigned char>(ch));
            }
        }
        return h;
    }

    void refresh_kernel_choices(const CompiledIR& c) {
        const uint64_t h = kernel_choice_hash(c);
        if (kc_ops_ptr_ == c.ir.ops.data() && h == kc_hash_ && kc_by_op_.size() == c.ir.ops.size()) return;
        kc_ops_ptr_ = c.ir.ops.data();
        kc_hash_    = h;
        kc_store_.clear();
        kc_by_op_.assign(c.ir.ops.size(), -1);
        kc_by_weight_.clear();
        for (const auto& st : c.exec_plan) {
            if (st.kernel_choices.empty()) continue;
            const int slot = static_cast<int>(kc_store_.size());
            kc_store_.push_back(st.kernel_choices);
            for (int i = std::max(0, st.op_begin); i < st.op_end && i < static_cast<int>(c.ir.ops.size()); ++i) {
                kc_by_op_[static_cast<size_t>(i)] = slot;
                const auto& op = c.ir.ops[static_cast<size_t>(i)];
                if (op.op == OpType::LINEAR) {
                    if (const DeviceWeight* w = find_weight(op.weight)) kc_by_weight_[w] = slot;
                }
            }
        }
    }

    const std::string* kernel_for_node(const OpNode& node, int M) const noexcept {
        if (kc_store_.empty() || !kc_ops_ptr_) return nullptr;
        const OpNode* b = kc_ops_ptr_;
        if (&node < b || &node >= b + kc_by_op_.size()) return nullptr;
        const int slot = kc_by_op_[static_cast<size_t>(&node - b)];
        return (slot >= 0) ? select_kernel_choice(kc_store_[static_cast<size_t>(slot)], M) : nullptr;
    }

    const std::string* kernel_for_weight(const DeviceWeight* w, int M) const noexcept {
        if (kc_store_.empty() || !w) return nullptr;
        auto it = kc_by_weight_.find(w);
        return (it != kc_by_weight_.end()) ? select_kernel_choice(kc_store_[static_cast<size_t>(it->second)], M) : nullptr;
    }

    static bool kernel_is(const std::string* id, const char* name) noexcept {
        return id && *id == name;
    }
    static bool kernel_is_q8gemm(const std::string* id) noexcept {
        return id && id->rfind("cuda.q8gemm.", 0) == 0;
    }
    static bool kernel_is_wxa16(const std::string* id) noexcept {
        return kernel_is(id, "cuda.gemm.wxa16_bm64") || kernel_is(id, "cuda.gemm.wxa16_bm128");
    }
    static bool kernel_is_tc_mmq(const std::string* id) noexcept {
        return kernel_is(id, "cuda.gemm.tc_mmq_fullk") || kernel_is(id, "cuda.gemm.tc_mmq_streamk");
    }
    static bool kernel_is_any_mmq(const std::string* id) noexcept {
        return kernel_is_tc_mmq(id) || kernel_is(id, "cuda.gemm.dp4a_mmq") || kernel_is(id, "cuda.gemm.mmq");
    }
    static bool kernel_disables_mmq(const std::string* id) noexcept {
        return kernel_is_q8gemm(id) || kernel_is_wxa16(id) ||
               kernel_is(id, "cuda.gemm.fp16_cublas") || kernel_is(id, "cuda.gemm.no_mmq");
    }
    static int decode_fused_warps_override(const std::string* id, bool& out_unfuse_kpar) noexcept {
        out_unfuse_kpar = false;
        if (!id) return 0;
        if (*id == "cuda.gemv.w1") return 1;
        if (*id == "cuda.gemv.w2") return 2;
        if (*id == "cuda.gemv.w4") return 4;
        if (*id == "cuda.gemv.splitk2" || *id == "cuda.gemv.splitk4" || *id == "cuda.gemv.splitk8" ||
            *id == "cuda.gemv.mwrow2"  || *id == "cuda.gemv.mwrow4") {
            out_unfuse_kpar = true;
        }
        return 0;
    }

    template <typename T>
    static bool cuda_alloc_or_managed(T** out_ptr, size_t nbytes) {
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(out_ptr), nbytes);
        if (err == cudaSuccess) return true;
        (void)cudaGetLastError();
        // Oversubscribed-VRAM fallback (e.g. KV-slightly-over-VRAM or spilled hybrid weights):
        // CUDA Unified Memory transparently pages scratch buffers without OOM crash.
        err = cudaMallocManaged(reinterpret_cast<void**>(out_ptr), nbytes);
        if (err == cudaSuccess) return true;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "[llmoo/cuda] cuda_alloc_or_managed failed for %.2f MB (free=%.2f MB): %s\n",
                     nbytes / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0), cudaGetErrorString(err));
        (void)cudaGetLastError();
        return false;
    }

    // Weight-First + L=512-Aware Workspace Reserve:
    // Hot model weights are read 100% on every decode token, whereas KV caches can be spilled
    // cleanly per-layer in init_caches(). Therefore reserve ONLY the L=512 prefill workspace,
    // activation slots, attention scratch, and cuBLAS/CUDA-Graph overhead (>= 512 MiB floor) —
    // NEVER subtract full max_ctx KV bytes from the weight VRAM budget!
    static size_t estimate_cuda_workspace_reserve_bytes(const ModelConfig& cfg, size_t total_vram_bytes) {
        constexpr size_t kMinWorkspaceReserve = 512ull * 1024ull * 1024ull; // 512 MiB safe floor
        constexpr size_t kBaseRuntimeOverhead = 320ull * 1024ull * 1024ull; // cuBLAS + CUDA context + graph + decode buffers
        const int n_embd   = std::max(512, cfg.get_int("n_embd", 2048));
        const int n_ff     = std::max(n_embd, cfg.get_int("n_ff", n_embd * 3));
        const int n_head   = std::max(1, cfg.get_int("n_head", 16));
        int head_dim       = cfg.get_int("head_dim", 0);
        if (head_dim <= 0) head_dim = std::max(64, n_embd / n_head);

        constexpr size_t kRefL = 512ull;
        const size_t slot_est  = 4ull * kRefL * static_cast<size_t>(std::max(n_embd, n_ff)) * sizeof(float);
        const size_t tmp_est   = 2ull * kRefL * static_cast<size_t>(n_ff * 2) * sizeof(half) +
                                 kRefL * static_cast<size_t>(n_head) * static_cast<size_t>(head_dim) * sizeof(float);
        size_t reserve = std::max(kMinWorkspaceReserve, kBaseRuntimeOverhead + slot_est + tmp_est);
        if (total_vram_bytes > 0) {
            const size_t max_cap = std::max(kMinWorkspaceReserve, total_vram_bytes / size_t(4));
            reserve = std::min(reserve, max_cap);
        }
        return reserve;
    }

    template <typename T>
    static bool cuda_upload_weight_buf(T**         out_ptr,
                                       const void* src_data,
                                       size_t      nbytes,
                                       bool&       out_host_mapped,
                                       size_t      reserve_bytes = 384ull * 1024ull * 1024ull) {
        size_t free_b = 0, total_b = 0;
        if (!out_host_mapped &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            free_b > nbytes + reserve_bytes) {
            if (cudaMalloc(reinterpret_cast<void**>(out_ptr), nbytes) == cudaSuccess) {
                if (cudaMemcpy(*out_ptr, src_data, nbytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    return true;
                }
                cudaFree(*out_ptr);
                *out_ptr = nullptr;
            }
        }
        // Zero-copy pinned host RAM fallback (0 bytes GPU VRAM, UVA-accessible by CUDA kernels)
        void* hptr = nullptr;
        if (cudaHostAlloc(&hptr, nbytes, cudaHostAllocMapped) != cudaSuccess) return false;
        std::memcpy(hptr, src_data, nbytes);
        void* dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, hptr, 0) != cudaSuccess) {
            cudaFreeHost(hptr);
            return false;
        }
        *out_ptr        = reinterpret_cast<T*>(dptr);
        out_host_mapped = true;
        return true;
    }

    static bool cuda_upload_q8_0_weight_buf(DeviceWeight&                dw,
                                            const std::vector<int8_t>&   soa_qs,
                                            const std::vector<uint16_t>& soa_d,
                                            size_t                       reserve_bytes) {
        const size_t qs_bytes = soa_qs.size() * sizeof(int8_t);
        const size_t sc_bytes = soa_d.size() * sizeof(uint16_t);
        const size_t q8_tot   = qs_bytes + sc_bytes;
        size_t free_b = 0, total_b = 0;
        const bool force_host = !(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                                  free_b > q8_tot + reserve_bytes);
        dw.is_host_mapped = force_host;
        if (!cuda_upload_weight_buf(&dw.d_qs, soa_qs.data(), qs_bytes, dw.is_host_mapped, reserve_bytes + sc_bytes)) {
            return false;
        }
        const bool qs_was_host = dw.is_host_mapped;
        const size_t sc_reserve = qs_was_host
            ? reserve_bytes
            : (reserve_bytes > (4ull << 20) ? reserve_bytes - (4ull << 20) : 0);
        if (!cuda_upload_weight_buf(&dw.d_scales, soa_d.data(), sc_bytes, dw.is_host_mapped, sc_reserve)) {
            dw.free_dev();
            return false;
        }
        if (!qs_was_host && dw.is_host_mapped) {
            // Keep d_qs and d_scales residency consistent for DeviceWeight::free_dev()
            cudaFree(dw.d_qs);
            dw.d_qs = nullptr;
            if (!cuda_upload_weight_buf(&dw.d_qs, soa_qs.data(), qs_bytes, dw.is_host_mapped, reserve_bytes)) {
                dw.free_dev();
                return false;
            }
        }
        return true;
    }

    static bool cuda_upload_st_quant_weight_buf(DeviceWeight&                       dw,
                                                const st_quant::StQuantHostPayload& payload,
                                                size_t                              reserve_bytes) {
        const size_t w_bytes  = payload.w_data.size();
        const size_t sc_bytes = payload.sb_f16.size() * sizeof(uint16_t);
        const size_t tot_b    = w_bytes + sc_bytes;
        size_t free_b = 0, total_b = 0;
        const bool force_host = !(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                                  free_b > tot_b + reserve_bytes);
        dw.is_host_mapped = force_host;
        dw.raw_bytes      = w_bytes;
        if (!cuda_upload_weight_buf(&dw.d_raw, payload.w_data.data(), w_bytes, dw.is_host_mapped, reserve_bytes + sc_bytes)) {
            return false;
        }
        const bool w_was_host = dw.is_host_mapped;
        const size_t sc_reserve = w_was_host
            ? reserve_bytes
            : (reserve_bytes > (4ull << 20) ? reserve_bytes - (4ull << 20) : 0);
        if (sc_bytes > 0) {
            if (!cuda_upload_weight_buf(&dw.d_scales, payload.sb_f16.data(), sc_bytes, dw.is_host_mapped, sc_reserve)) {
                dw.free_dev();
                return false;
            }
            if (!w_was_host && dw.is_host_mapped) {
                cudaFree(dw.d_raw);
                dw.d_raw = nullptr;
                if (!cuda_upload_weight_buf(&dw.d_raw, payload.w_data.data(), w_bytes, dw.is_host_mapped, reserve_bytes)) {
                    dw.free_dev();
                    return false;
                }
            }
        }
        dw.st_q = payload.desc;
        return true;
    }

    bool is_unified_memory() const noexcept override { return false; }

    void set_profiling_enabled(bool enabled) override {
        profiling_enabled_ = enabled;
        if (!enabled) step_telemetry_.clear();
    }

    std::vector<OpTelemetryEntry> take_step_telemetry() override {
        std::vector<OpTelemetryEntry> out;
        out.swap(step_telemetry_);
        return out;
    }

    void set_runtime_schedule_json(const std::string& json) override {
        runtime_schedule_json_ = json;
        bool new_fuse_lmhead = true;
        if (!json.empty()) {
            try {
                auto j = nlohmann::json::parse(json);
                if (j.contains("decode_fuse_lmhead_argmax") && j["decode_fuse_lmhead_argmax"].is_boolean()) {
                    new_fuse_lmhead = j["decode_fuse_lmhead_argmax"].get<bool>();
                }
            } catch (...) {
                // Keep defaults on partial/non-JSON hints
            }
        }
        if (new_fuse_lmhead != decode_fuse_lmhead_argmax_) {
            decode_fuse_lmhead_argmax_ = new_fuse_lmhead;
            destroy_decode_graph();
        }
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        return load_parsed_model_impl(parsed, nullptr, 0, out_cfg, out_vocab, out_weight_shapes);
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx,
                                    ModelConfig&                    out_cfg,
                                    VocabData&                      out_vocab,
                                    TensorShapeMap&                 out_weight_shapes) override {
        if (allowed_weights.empty()) {
            return load_parsed_model_impl(parsed, nullptr, max_ctx, out_cfg, out_vocab, out_weight_shapes);
        }
        std::unordered_set<std::string> keep(allowed_weights.begin(), allowed_weights.end());
        if (keep.count("output.weight")) keep.insert("token_embd.weight");
        return load_parsed_model_impl(parsed, &keep, max_ctx, out_cfg, out_vocab, out_weight_shapes);
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx) override {
        ModelConfig    tmp_cfg;
        VocabData      tmp_vocab;
        TensorShapeMap tmp_shapes;
        return load_parsed_model_filtered(parsed, allowed_weights, max_ctx, tmp_cfg, tmp_vocab, tmp_shapes);
    }

    bool upload_one_tensor_view(const std::string&          name,
                                const std::vector<int64_t>& dims,
                                DType                       dtype,
                                const uint8_t*              data,
                                size_t                      nbytes,
                                bool                        mlx_enabled,
                                int                         mlx_bits,
                                int                         mlx_gs,
                                DType                       mlx_scale_dtype,
                                const uint8_t*              mlx_scales,
                                size_t                      mlx_scales_bytes,
                                const uint8_t*              mlx_biases,
                                size_t                      mlx_biases_bytes,
                                bool                        fp8_enabled,
                                bool                        fp8_is_e5m2,
                                int                         fp8_scale_rows,
                                int                         fp8_scale_cols,
                                int                         fp8_blk_r,
                                int                         fp8_blk_c,
                                const uint16_t*             fp8_scales_f16,
                                size_t                      fp8_scales_count,
                                size_t                      vram_reserve_bytes,
                                std::vector<int8_t>&        soa_qs,
                                std::vector<uint16_t>&      soa_d,
                                TensorShapeMap&             out_weight_shapes) {
        DeviceWeight dw;
        dw.name    = name;
        dw.dims    = dims;
        dw.in_dim  = dims.empty() ? 0 : static_cast<int>(dims[0]);
        dw.out_dim = (dims.size() >= 2) ? static_cast<int>(dims[1]) : dw.in_dim;
        int64_t nel = dims.empty() ? 0 : 1;
        for (int64_t d : dims) nel *= d;
        dw.numel = static_cast<size_t>(std::max<int64_t>(0, nel));

        auto build_raw_for_decode = [&]() -> io::RawTensorData {
            io::RawTensorData rt;
            rt.name  = name;
            rt.dims  = dims;
            rt.dtype = dtype;
            if (data && nbytes > 0) rt.bytes.assign(data, data + nbytes);
            if (mlx_enabled) {
                rt.mlx_affine.enabled     = true;
                rt.mlx_affine.bits        = mlx_bits;
                rt.mlx_affine.group_size  = mlx_gs;
                rt.mlx_affine.scale_dtype = mlx_scale_dtype;
                if (mlx_scales && mlx_scales_bytes > 0) rt.mlx_affine.scales.assign(mlx_scales, mlx_scales + mlx_scales_bytes);
                if (mlx_biases && mlx_biases_bytes > 0) rt.mlx_affine.biases.assign(mlx_biases, mlx_biases + mlx_biases_bytes);
            }
            if (fp8_enabled) {
                rt.fp8_quant.enabled    = true;
                rt.fp8_quant.is_e5m2    = fp8_is_e5m2;
                rt.fp8_quant.scale_rows = fp8_scale_rows;
                rt.fp8_quant.scale_cols = fp8_scale_cols;
                rt.fp8_quant.blk_r      = fp8_blk_r;
                rt.fp8_quant.blk_c      = fp8_blk_c;
                if (fp8_scales_f16 && fp8_scales_count > 0) {
                    rt.fp8_quant.scale_f16.assign(fp8_scales_f16, fp8_scales_f16 + fp8_scales_count);
                }
            }
            return rt;
        };

        if (dims.size() == 2 && (dw.in_dim & 31) == 0 && mlx_enabled &&
            (mlx_bits == 4 || mlx_bits == 8) &&
            (mlx_gs == 32 || mlx_gs == 64 || mlx_gs == 128) &&
            (dw.in_dim % mlx_gs) == 0) {
            st_quant::StQuantHostPayload payload;
            const st_quant::StScaleDType sdt =
                (mlx_scale_dtype == DType::BF16) ? st_quant::StScaleDType::BF16
              : (mlx_scale_dtype == DType::F32)  ? st_quant::StScaleDType::F32
                                                 : st_quant::StScaleDType::F16;
            if (!st_quant::repack_mlx_affine_buffers_to_st_quant(
                    name, data, nbytes, mlx_scales, mlx_scales_bytes, mlx_biases, mlx_biases_bytes,
                    sdt, mlx_bits, mlx_gs, dw.out_dim, dw.in_dim, payload)) {
                return false;
            }
            dw.type = cuda_detail::GgmlTensorType::F32; // sentinel; dispatched via dw.has_st_quant()
            if (!cuda_upload_st_quant_weight_buf(dw, payload, vram_reserve_bytes)) return false;
        } else if (dims.size() == 2 && (dw.in_dim & 31) == 0 && fp8_enabled) {
            st_quant::StQuantHostPayload payload;
            if (!st_quant::pack_fp8_buffers_to_st_quant(
                    name, data, nbytes, fp8_is_e5m2, dw.out_dim, dw.in_dim,
                    reinterpret_cast<const uint8_t*>(fp8_scales_f16),
                    fp8_scales_count * sizeof(uint16_t),
                    st_quant::StScaleDType::F16,
                    fp8_scale_rows, fp8_scale_cols, fp8_blk_r, fp8_blk_c, payload)) {
                return false;
            }
            dw.type = cuda_detail::GgmlTensorType::F32;
            if (!cuda_upload_st_quant_weight_buf(dw, payload, vram_reserve_bytes)) return false;
        } else if (dtype == DType::Q8_0 && !mlx_enabled && !fp8_enabled) {
            dw.type = cuda_detail::GgmlTensorType::Q8_0;
            const size_t n_blocks = dw.numel / 32;
            cuda_detail::repack_q8_0_to_soa(data, n_blocks, soa_qs, soa_d);
            if (!cuda_upload_q8_0_weight_buf(dw, soa_qs, soa_d, vram_reserve_bytes)) {
                return false;
            }
        } else if (!mlx_enabled && !fp8_enabled && dims.size() >= 2 &&
                   (((dtype == DType::Q4_0 || dtype == DType::Q5_0) && (dw.in_dim & 31) == 0) ||
                    ((dtype == DType::Q4_K || dtype == DType::Q6_K) && (dw.in_dim & 255) == 0))) {
            dw.type = (dtype == DType::Q4_0) ? cuda_detail::GgmlTensorType::Q4_0
                    : (dtype == DType::Q5_0) ? cuda_detail::GgmlTensorType::Q5_0
                    : (dtype == DType::Q4_K) ? cuda_detail::GgmlTensorType::Q4_K
                                             : cuda_detail::GgmlTensorType::Q6_K;
            dw.raw_bytes = nbytes;
            if (!cuda_upload_weight_buf(&dw.d_raw, data, nbytes, dw.is_host_mapped, vram_reserve_bytes)) return false;
        } else if (dtype == DType::F16 && !fp8_enabled && dims.size() >= 2) {
            dw.type = cuda_detail::GgmlTensorType::F16;
            if (!cuda_upload_weight_buf(&dw.d_f16, data, nbytes, dw.is_host_mapped, vram_reserve_bytes)) return false;
        } else if (dtype == DType::BF16 && !fp8_enabled && dims.size() >= 2) {
            if (policy_.major >= 8) {
                dw.type = cuda_detail::GgmlTensorType::BF16;
                if (!cuda_upload_weight_buf(&dw.d_bf16, data, nbytes, dw.is_host_mapped, vram_reserve_bytes)) return false;
            } else {
                const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(data);
                std::vector<half> tmp_f16(dw.numel);
                for (size_t i = 0; i < dw.numel; ++i) {
                    uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &bits, sizeof(float));
                    tmp_f16[i] = __float2half(fv);
                }
                dw.type = cuda_detail::GgmlTensorType::F16;
                if (!cuda_upload_weight_buf(&dw.d_f16, tmp_f16.data(), dw.numel * sizeof(half), dw.is_host_mapped, vram_reserve_bytes)) return false;
            }
        } else if ((dtype_is_quantized(dtype) || mlx_enabled || fp8_enabled) && dims.size() >= 2) {
            std::vector<float> tmp_f32;
            io::RawTensorData rt = build_raw_for_decode();
            if (!io::decode_tensor_f32(rt, tmp_f32)) return false;
            std::vector<half> tmp_f16(tmp_f32.size());
            for (size_t i = 0; i < tmp_f32.size(); ++i) tmp_f16[i] = __float2half(tmp_f32[i]);
            dw.type = cuda_detail::GgmlTensorType::F16;
            if (!cuda_upload_weight_buf(&dw.d_f16, tmp_f16.data(), tmp_f16.size() * sizeof(half), dw.is_host_mapped, vram_reserve_bytes)) return false;
        } else {
            std::vector<float> tmp_f32;
            io::RawTensorData rt = build_raw_for_decode();
            if (!io::decode_tensor_f32(rt, tmp_f32)) return false;
            dw.type = cuda_detail::GgmlTensorType::F32;
            if (!cuda_upload_weight_buf(&dw.d_f32, tmp_f32.data(), tmp_f32.size() * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) return false;
        }

        const DType w_dt = dw.has_st_quant()
                               ? ((dw.st_q.format == st_quant::StQuantFormat::AffineQ4) ? DType::Q4_0 : DType::Q8_0)
                               : cuda_detail::ggml_tensor_type_to_dtype(dw.type);
        const size_t stored_bytes = dw.has_st_quant() ? dw.st_q.total_bytes()
                                  : (dw.type == cuda_detail::GgmlTensorType::F16 || dw.type == cuda_detail::GgmlTensorType::BF16) ? (dw.numel * sizeof(uint16_t))
                                  : (dw.type == cuda_detail::GgmlTensorType::F32) ? (dw.numel * sizeof(float))
                                  : nbytes;
        out_weight_shapes[name] = TensorShape{dims, w_dt, stored_bytes};
        weights_[name]          = std::move(dw);
        return true;
    }

    bool load_parsed_views_impl(const ModelConfig&                     cfg,
                                const VocabData&                       vocab,
                                const llmoo_c_tensor_view_t*           tensors,
                                size_t                                 n_tensors,
                                const std::unordered_set<std::string>& allow_set,
                                ModelConfig&                           out_cfg,
                                VocabData&                             out_vocab,
                                TensorShapeMap&                        out_weight_shapes) {
        release_model();
        cfg_       = cfg;
        out_cfg    = cfg_;
        out_vocab  = vocab;
        out_weight_shapes.clear();

        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;
        max_layer_weight_elems_  = 0;
        const size_t vram_reserve_bytes = estimate_cuda_workspace_reserve_bytes(cfg_, policy_.vram_bytes);
        workspace_reserve_bytes_ = vram_reserve_bytes;

        for (size_t i = 0; i < n_tensors; ++i) {
            const auto& tv = tensors[i];
            if (!tv.name) continue;
            const std::string tname(tv.name);
            if (!allow_set.empty() && allow_set.find(tname) == allow_set.end()) continue;
            const int nd = std::clamp(static_cast<int>(tv.n_dims), 0, 8);
            std::vector<int64_t> dims(tv.dims, tv.dims + nd);
            if (!upload_one_tensor_view(
                    tname, dims, static_cast<DType>(tv.dtype), tv.data, tv.byte_size,
                    tv.mlx_affine_enabled != 0, tv.mlx_bits, tv.mlx_group_size,
                    static_cast<DType>(tv.mlx_scale_dtype),
                    tv.mlx_scales_data, tv.mlx_scales_bytes,
                    tv.mlx_biases_data, tv.mlx_biases_bytes,
                    tv.fp8_quant_enabled != 0, tv.fp8_is_e5m2 != 0,
                    tv.fp8_scale_rows, tv.fp8_scale_cols, tv.fp8_blk_r, tv.fp8_blk_c,
                    tv.fp8_scales_f16_data, tv.fp8_scales_f16_count,
                    vram_reserve_bytes, soa_qs, soa_d, out_weight_shapes)) {
                return false;
            }
        }
        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
        }
        return true;
    }

    bool load_parsed_model_impl(const io::ParsedModel&                 parsed,
                                const std::unordered_set<std::string>* keep_weights,
                                int                                    max_ctx,
                                ModelConfig&                           out_cfg,
                                VocabData&                             out_vocab,
                                TensorShapeMap&                        out_weight_shapes) {
        release_model();
        cfg_             = parsed.cfg;
        if (max_ctx > 0) cfg_.set("n_ctx", max_ctx);
        out_cfg          = cfg_;
        out_vocab        = parsed.vocab;
        out_weight_shapes.clear();

        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;
        max_layer_weight_elems_ = 0;
        (void)max_ctx;
        const size_t vram_reserve_bytes = estimate_cuda_workspace_reserve_bytes(cfg_, policy_.vram_bytes);
        workspace_reserve_bytes_ = vram_reserve_bytes;

        for (const auto& raw_t : parsed.tensors) {
            if (keep_weights && keep_weights->find(raw_t.name) == keep_weights->end()) {
                continue;
            }
            if (!upload_one_tensor_view(
                    raw_t.name, raw_t.dims, raw_t.dtype,
                    raw_t.bytes.empty() ? nullptr : raw_t.bytes.data(), raw_t.bytes.size(),
                    raw_t.mlx_affine.enabled, raw_t.mlx_affine.bits, raw_t.mlx_affine.group_size,
                    raw_t.mlx_affine.scale_dtype,
                    raw_t.mlx_affine.scales.empty() ? nullptr : raw_t.mlx_affine.scales.data(),
                    raw_t.mlx_affine.scales.size(),
                    raw_t.mlx_affine.biases.empty() ? nullptr : raw_t.mlx_affine.biases.data(),
                    raw_t.mlx_affine.biases.size(),
                    raw_t.fp8_quant.enabled, raw_t.fp8_quant.is_e5m2,
                    raw_t.fp8_quant.scale_rows, raw_t.fp8_quant.scale_cols,
                    raw_t.fp8_quant.blk_r, raw_t.fp8_quant.blk_c,
                    raw_t.fp8_quant.scale_f16.empty() ? nullptr : raw_t.fp8_quant.scale_f16.data(),
                    raw_t.fp8_quant.scale_f16.size(),
                    vram_reserve_bytes, soa_qs, soa_d, out_weight_shapes)) {
                return false;
            }
        }
        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
        }
        return true;
    }

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        release_model();

        // Direct zero-inflation streaming load for Safetensors files / sharded directories (<512 MB peak host RAM!)
        if (gguf_path && io::detect_model_format_from_path(gguf_path) == io::ModelFileFormat::Safetensors) {
            TensorShapeMap streamed_all_shapes;
            out_weight_shapes.clear();
            std::vector<int8_t>   soa_qs;
            std::vector<uint16_t> soa_d;
            max_layer_weight_elems_ = 0;
            size_t vram_reserve_bytes = 0;
            std::string err;
            auto on_tensor = [&](io::RawTensorData&& raw_t) -> bool {
                if (vram_reserve_bytes == 0) {
                    vram_reserve_bytes       = estimate_cuda_workspace_reserve_bytes(cfg_, policy_.vram_bytes);
                    workspace_reserve_bytes_ = vram_reserve_bytes;
                }
                return upload_one_tensor_view(
                    raw_t.name, raw_t.dims, raw_t.dtype,
                    raw_t.bytes.empty() ? nullptr : raw_t.bytes.data(), raw_t.bytes.size(),
                    raw_t.mlx_affine.enabled, raw_t.mlx_affine.bits, raw_t.mlx_affine.group_size,
                    raw_t.mlx_affine.scale_dtype,
                    raw_t.mlx_affine.scales.empty() ? nullptr : raw_t.mlx_affine.scales.data(),
                    raw_t.mlx_affine.scales.size(),
                    raw_t.mlx_affine.biases.empty() ? nullptr : raw_t.mlx_affine.biases.data(),
                    raw_t.mlx_affine.biases.size(),
                    raw_t.fp8_quant.enabled, raw_t.fp8_quant.is_e5m2,
                    raw_t.fp8_quant.scale_rows, raw_t.fp8_quant.scale_cols,
                    raw_t.fp8_quant.blk_r, raw_t.fp8_quant.blk_c,
                    raw_t.fp8_quant.scale_f16.empty() ? nullptr : raw_t.fp8_quant.scale_f16.data(),
                    raw_t.fp8_quant.scale_f16.size(),
                    vram_reserve_bytes, soa_qs, soa_d, out_weight_shapes);
            };
            if (!io::load_model_file_streaming(gguf_path, max_ctx, cfg_, out_vocab, streamed_all_shapes, on_tensor, &err)) {
                release_model();
                return false;
            }
            if (max_ctx > 0) cfg_.set("n_ctx", max_ctx);
            out_cfg = cfg_;
            if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
                out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
                out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
            }
            return true;
        }

        cuda_detail::GgufFile gf;
        if (!cuda_detail::parse_gguf_header(gguf_path, gf)) {
            std::fprintf(stderr, "[llmoo/cuda] Failed to parse GGUF header: %s\n", gguf_path);
            return false;
        }

        const int ctx_padded = pad_up(std::max(32, max_ctx), 32);
        cuda_detail::populate_model_config(gf, cfg_, ctx_padded);

        out_vocab        = VocabData{};
        out_vocab.bos_id = cfg_.get_int("bos_id", -1);
        out_vocab.eos_id = cfg_.get_int("eos_id", -1);
        if (auto it = gf.kv_str_arr.find("tokenizer.ggml.tokens"); it != gf.kv_str_arr.end()) {
            out_vocab.tokens = std::move(it->second);
            if (cfg_.get_int("n_vocab", 0) <= 0) cfg_.set("n_vocab", static_cast<int>(out_vocab.tokens.size()));
        }
        if (auto it = gf.kv_str_arr.find("tokenizer.ggml.merges"); it != gf.kv_str_arr.end()) {
            out_vocab.merges = std::move(it->second);
        }
        if (auto it = gf.kv_f32_arr.find("tokenizer.ggml.scores"); it != gf.kv_f32_arr.end()) {
            out_vocab.scores = std::move(it->second);
        }
        if (auto it = gf.kv_i32_arr.find("tokenizer.ggml.token_type"); it != gf.kv_i32_arr.end()) {
            out_vocab.token_types = std::move(it->second);
        }
        // Mirror src/io/model_io.cpp:931-970 for exact tokenizer/EOS parity between raw CUDA and CPU/AOT paths
        if (auto it = gf.kv_int.find("tokenizer.ggml.add_bos_token"); it != gf.kv_int.end()) {
            out_vocab.has_add_bos = true;
            out_vocab.add_bos     = (it->second != 0);
        } else if (cfg_.has("tokenizer.ggml.add_bos_token")) {
            out_vocab.has_add_bos = true;
            bool bval = false;
            int  ival = 0;
            if (cfg_.try_get<bool>("tokenizer.ggml.add_bos_token", bval)) out_vocab.add_bos = bval;
            else if (cfg_.try_get<int>("tokenizer.ggml.add_bos_token", ival)) out_vocab.add_bos = (ival != 0);
        }
        if (auto it = gf.kv_int.find("tokenizer.ggml.add_space_prefix"); it != gf.kv_int.end()) {
            out_vocab.has_add_space_prefix = true;
            out_vocab.add_space_prefix     = (it->second != 0);
        } else if (cfg_.has("tokenizer.ggml.add_space_prefix")) {
            out_vocab.has_add_space_prefix = true;
            bool bval = true;
            int  ival = 1;
            if (cfg_.try_get<bool>("tokenizer.ggml.add_space_prefix", bval)) out_vocab.add_space_prefix = bval;
            else if (cfg_.try_get<int>("tokenizer.ggml.add_space_prefix", ival)) out_vocab.add_space_prefix = (ival != 0);
        }
        if (!out_vocab.tokens.empty()) {
            static const std::unordered_set<std::string> kEotTokens = {
                "<end_of_turn>",
                "<|im_end|>",
                "<|eot_id|>",
                "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                "<|end|>",
            };
            std::vector<int> eos_ids = cfg_.get_int_vec("eos_ids");
            if (out_vocab.eos_id >= 0 &&
                std::find(eos_ids.begin(), eos_ids.end(), out_vocab.eos_id) == eos_ids.end()) {
                eos_ids.push_back(out_vocab.eos_id);
            }
            bool added_eot = false;
            for (size_t tid = 0; tid < out_vocab.tokens.size(); ++tid) {
                if (kEotTokens.count(out_vocab.tokens[tid]) > 0) {
                    const int id_int = static_cast<int>(tid);
                    if (std::find(eos_ids.begin(), eos_ids.end(), id_int) == eos_ids.end()) {
                        eos_ids.push_back(id_int);
                        added_eot = true;
                    }
                }
            }
            if (added_eot || (!eos_ids.empty() && !cfg_.has("eos_ids"))) {
                cfg_.set("eos_ids", eos_ids);
            }
        }

        FILE* fp = std::fopen(gguf_path, "rb");
        if (!fp) return false;

        out_weight_shapes.clear();
        std::vector<uint8_t>  raw;
        std::vector<int8_t>   soa_qs;
        std::vector<uint16_t> soa_d;

        max_layer_weight_elems_ = 0;
        (void)ctx_padded;
        const size_t vram_reserve_bytes = estimate_cuda_workspace_reserve_bytes(cfg_, policy_.vram_bytes);
        workspace_reserve_bytes_ = vram_reserve_bytes;

        for (const auto& ti : gf.tensors) {
            const size_t nbytes = ti.nbytes();
            if (nbytes == 0) {
                std::fprintf(stderr, "[llmoo/cuda] Unsupported tensor type %u for '%s'\n",
                             static_cast<unsigned>(ti.type), ti.name.c_str());
                std::fclose(fp);
                return false;
            }
            raw.resize(nbytes);
            if (std::fseek(fp, static_cast<long>(gf.data_offset + ti.offset), SEEK_SET) != 0 ||
                std::fread(raw.data(), 1, nbytes, fp) != nbytes) {
                std::fclose(fp);
                return false;
            }

            DeviceWeight dw;
            dw.name    = ti.name;
            dw.type    = ti.type;
            dw.dims    = ti.dims;
            dw.in_dim  = ti.dims.empty() ? 0 : static_cast<int>(ti.dims[0]);
            dw.out_dim = (ti.dims.size() >= 2) ? static_cast<int>(ti.dims[1]) : dw.in_dim;
            dw.numel   = static_cast<size_t>(ti.numel());

            if (ti.type == cuda_detail::GgmlTensorType::Q8_0) {
                const size_t n_blocks = dw.numel / 32;
                cuda_detail::repack_q8_0_to_soa(raw.data(), n_blocks, soa_qs, soa_d);
                if (!cuda_upload_q8_0_weight_buf(dw, soa_qs, soa_d, vram_reserve_bytes)) {
                    std::fclose(fp);
                    return false;
                }
            } else if (ti.dims.size() >= 2 &&
                       (((ti.type == cuda_detail::GgmlTensorType::Q4_0 || ti.type == cuda_detail::GgmlTensorType::Q5_0) &&
                         (dw.in_dim & 31) == 0) ||
                        ((ti.type == cuda_detail::GgmlTensorType::Q4_K || ti.type == cuda_detail::GgmlTensorType::Q6_K) &&
                         (dw.in_dim & 255) == 0))) {
                dw.raw_bytes = nbytes;
                if (!cuda_upload_weight_buf(&dw.d_raw, raw.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                    std::fclose(fp);
                    return false;
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::F16) {
                if (ti.dims.size() <= 1) {
                    // 1D 权重（norm/bias/scale）转为 F32，避免 norm/bias 核函数访问空 d_f32
                    const uint16_t* src_f16 = reinterpret_cast<const uint16_t*>(raw.data());
                    std::vector<float> tmp_f32(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        const uint16_t h = src_f16[i];
                        const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
                        const uint32_t exp  = (h >> 10) & 0x1Fu;
                        const uint32_t mant = h & 0x03FFu;
                        uint32_t bits = 0;
                        if (exp == 0) {
                            if (mant == 0) {
                                bits = sign;
                            } else {
                                float v = std::ldexp(static_cast<float>(mant), -24);
                                if (sign) v = -v;
                                tmp_f32[i] = v;
                                continue;
                            }
                        } else if (exp == 31) {
                            bits = sign | 0x7F800000u | (mant << 13);
                        } else {
                            bits = sign | ((exp + 112u) << 23) | (mant << 13);
                        }
                        std::memcpy(&tmp_f32[i], &bits, sizeof(float));
                    }
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    if (!cuda_upload_weight_buf(&dw.d_f32, tmp_f32.data(), dw.numel * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    if (!cuda_upload_weight_buf(&dw.d_f16, raw.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::F32) {
                if (!cuda_upload_weight_buf(&dw.d_f32, raw.data(), nbytes, dw.is_host_mapped, vram_reserve_bytes)) {
                    std::fclose(fp);
                    return false;
                }
            } else if (ti.type == cuda_detail::GgmlTensorType::BF16) {
                const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(raw.data());
                if (ti.dims.size() <= 1) {
                    // 1D BF16 权重（norm/bias/scale）直接转为 F32 供 d_f32 路径使用
                    std::vector<float> tmp_f32(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                        std::memcpy(&tmp_f32[i], &bits, sizeof(float));
                    }
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    if (!cuda_upload_weight_buf(&dw.d_f32, tmp_f32.data(), dw.numel * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else if (policy_.major >= 8) {
                    dw.type = cuda_detail::GgmlTensorType::BF16;
                    if (!cuda_upload_weight_buf(&dw.d_bf16, raw.data(), dw.numel * sizeof(uint16_t), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    // 2D BF16 -> F16 加载转换（兼顾 sm_61 兼容与 6GB 显存友好）
                    std::vector<half> tmp_f16(dw.numel);
                    for (size_t i = 0; i < dw.numel; ++i) {
                        uint32_t bits = static_cast<uint32_t>(src_bf16[i]) << 16;
                        float fv = 0.0f;
                        std::memcpy(&fv, &bits, sizeof(float));
                        tmp_f16[i] = __float2half(fv);
                    }
                    dw.type = cuda_detail::GgmlTensorType::F16;
                    if (!cuda_upload_weight_buf(&dw.d_f16, tmp_f16.data(), dw.numel * sizeof(half), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                }
            } else {
                // Q4_1 / Q5_0 / Q5_1 / Q2_K / Q3_K / Q5_K / IQ4_NL / IQ4_XS -> unified decoder + F16 (2D) / F32 (1D)
                const DType src_dt = cuda_detail::ggml_tensor_type_to_dtype(ti.type);
                if (src_dt == DType::UNKNOWN) {
                    std::fprintf(stderr, "[llmoo/cuda] Tensor type %u not supported: %s\n",
                                 static_cast<unsigned>(ti.type), ti.name.c_str());
                    std::fclose(fp);
                    return false;
                }
                io::RawTensorData rt;
                rt.name  = ti.name;
                rt.dims  = ti.dims;
                rt.dtype = src_dt;
                rt.bytes = raw;
                std::vector<float> tmp_f32;
                if (!io::decode_tensor_f32(rt, tmp_f32)) {
                    std::fprintf(stderr, "[llmoo/cuda] Failed to decode tensor type %u: %s\n",
                                 static_cast<unsigned>(ti.type), ti.name.c_str());
                    std::fclose(fp);
                    return false;
                }
                if (ti.dims.size() <= 1) {
                    dw.type = cuda_detail::GgmlTensorType::F32;
                    if (!cuda_upload_weight_buf(&dw.d_f32, tmp_f32.data(), tmp_f32.size() * sizeof(float), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                } else {
                    std::vector<half> tmp_f16(tmp_f32.size());
                    for (size_t i = 0; i < tmp_f32.size(); ++i) tmp_f16[i] = __float2half(tmp_f32[i]);
                    dw.type = cuda_detail::GgmlTensorType::F16;
                    if (!cuda_upload_weight_buf(&dw.d_f16, tmp_f16.data(), tmp_f16.size() * sizeof(half), dw.is_host_mapped, vram_reserve_bytes)) {
                        std::fclose(fp);
                        return false;
                    }
                }
            }

            // 预估 Prefill 临时解量化缓冲需求（跳过嵌入表与 lm_head，避免 6GB 显存 OOM）
            if (ti.name != "token_embd.weight" &&
                ti.name != "output.weight" &&
                ti.name != "per_layer_token_embd.weight" &&
                ti.dims.size() == 2) {
                max_layer_weight_elems_ = std::max(max_layer_weight_elems_, dw.numel);
            }

            const DType w_dt = cuda_detail::ggml_tensor_type_to_dtype(dw.type);
            const size_t stored_bytes = (dw.type == cuda_detail::GgmlTensorType::F16 || dw.type == cuda_detail::GgmlTensorType::BF16) ? (dw.numel * sizeof(uint16_t))
                                      : (dw.type == cuda_detail::GgmlTensorType::F32) ? (dw.numel * sizeof(float))
                                      : nbytes;
            out_weight_shapes[ti.name] = TensorShape{ti.dims, w_dt, stored_bytes};
            weights_[ti.name]          = std::move(dw);
        }
        std::fclose(fp);
        if (out_weight_shapes.find("output.weight") == out_weight_shapes.end() &&
            out_weight_shapes.find("token_embd.weight") != out_weight_shapes.end()) {
            out_weight_shapes["output.weight"] = out_weight_shapes["token_embd.weight"];
        }

        // Defer d_dequant_buf_ allocation lazily (saves ~532 MB VRAM on pure Q4_K models like Muse-Glimmer-30B)
        max_layer_weight_elems_ = 0;

        size_t vram_w_bytes = 0, host_w_bytes = 0;
        for (const auto& [wname, dw] : weights_) {
            size_t wb = 0;
            auto it = out_weight_shapes.find(wname);
            if (it != out_weight_shapes.end()) wb = it->second.storage_bytes;
            if (dw.is_host_mapped) host_w_bytes += wb;
            else                   vram_w_bytes += wb;
        }
        std::fprintf(stderr, "[llmoo/cuda] Loaded %zu tensors (vram=%.1f MiB, host_mapped=%.1f MiB, reserve=%.1f MiB)\n",
                     weights_.size(),
                     vram_w_bytes / (1024.0 * 1024.0),
                     host_w_bytes / (1024.0 * 1024.0),
                     vram_reserve_bytes / (1024.0 * 1024.0));

        out_cfg = cfg_;
        return true;
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        release_model();
        cfg_ = cfg;
        out_weight_shapes.clear();

        std::mt19937_64 rng(seed);
        for (const auto& p : params) {
            DeviceWeight dw;
            dw.name    = p.name;
            dw.type    = cuda_detail::GgmlTensorType::F32;
            dw.dims    = p.shape;
            dw.in_dim  = p.shape.empty() ? 0 : static_cast<int>(p.shape[0]);
            dw.out_dim = (p.shape.size() >= 2) ? static_cast<int>(p.shape[1]) : 1;
            dw.numel   = static_cast<size_t>(std::max<int64_t>(1, TensorShape{p.shape}.numel()));

            std::vector<float> host(dw.numel, 0.0f);
            const float fan_in  = static_cast<float>(std::max(1, dw.in_dim));
            const float fan_out = static_cast<float>(std::max(1, dw.out_dim));
            if (p.init == InitType::HeNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::HeUniform) {
                const float lim = std::sqrt(6.0f / fan_in);
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::XavierUniform) {
                const float lim = std::sqrt(6.0f / (fan_in + fan_out));
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::XavierNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / (fan_in + fan_out)));
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::Ones) {
                std::fill(host.begin(), host.end(), 1.0f);
            } else if (p.init == InitType::Normal) {
                std::normal_distribution<float> dist(0.0f, 0.02f);
                for (float& v : host) v = dist(rng);
            } else if (p.init == InitType::Uniform) {
                std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
                for (float& v : host) v = dist(rng);
            }

            LLMOO_CUDA_CHECK(cudaMalloc(&dw.d_f32, dw.numel * sizeof(float)));
            LLMOO_CUDA_CHECK(cudaMemcpy(dw.d_f32, host.data(), dw.numel * sizeof(float), cudaMemcpyHostToDevice));

            float* dm = nullptr;
            float* dv = nullptr;
            LLMOO_CUDA_CHECK(cudaMalloc(&dm, dw.numel * sizeof(float)));
            LLMOO_CUDA_CHECK(cudaMalloc(&dv, dw.numel * sizeof(float)));
            LLMOO_CUDA_CHECK(cudaMemset(dm, 0, dw.numel * sizeof(float)));
            LLMOO_CUDA_CHECK(cudaMemset(dv, 0, dw.numel * sizeof(float)));
            adam_m_[p.name] = dm;
            adam_v_[p.name] = dv;

            out_weight_shapes[p.name] = TensorShape{p.shape};
            weights_[p.name]          = std::move(dw);
        }
        adam_step_ = 0;
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        release_caches();
        destroy_decode_graph();

        // Post-weight KV reserve: cudaMemGetInfo() ALREADY reflects CUDA context + cuBLAS handle +
        // loaded weights, so reserve ONLY post-init L=512 slot buffers + prefill scratch + headroom
        // (avoids double-counting 320 MiB context overhead and needlessly spilling tiny KV on 6 GB GPUs!).
        const size_t base_ws_reserve = (workspace_reserve_bytes_ > 0)
            ? workspace_reserve_bytes_
            : estimate_cuda_workspace_reserve_bytes(cfg_, policy_.vram_bytes);
        const size_t phys_elems_per_tok = (compiled.total_phys_buf_elems_per_tok > 0)
            ? compiled.total_phys_buf_elems_per_tok
            : static_cast<size_t>(std::max(1, cfg_.get_int("n_embd", 2048))) * 6u;
        const size_t slot_512_bytes = phys_elems_per_tok * 512ull * sizeof(float);
        const size_t scratch_bytes  = policy_.has_fp16_tc
            ? std::min<size_t>(224ull << 20, std::max<size_t>(64ull << 20, policy_.vram_bytes / 12u))
            : (64ull << 20);
        const size_t headroom_bytes = (policy_.vram_bytes > (10ull << 30)) ? (128ull << 20) : (64ull << 20);
        const size_t ws_reserve     = std::min(base_ws_reserve,
                                               std::max<size_t>(160ull << 20, slot_512_bytes + scratch_bytes + headroom_bytes));

        int max_layers = 0;
        size_t total_kv_req_bytes = 0;
        for (const auto& spec : compiled.caches) {
            DeviceCache dc;
            dc.spec        = spec;
            const int nl   = std::max(1, spec.n_layers);
            dc.layer_bytes = static_cast<size_t>(spec.length) * static_cast<size_t>(spec.feature_dim) * sizeof(half);
            dc.bytes       = dc.layer_bytes * static_cast<size_t>(nl);
            dc.layer_f16.assign(static_cast<size_t>(nl), nullptr);
            dc.layer_h_mapped.assign(static_cast<size_t>(nl), nullptr);
            dc.layer_host_mapped.assign(static_cast<size_t>(nl), 0u);
            total_kv_req_bytes += dc.bytes;
            caches_[spec.name] = std::move(dc);
            if (nl > max_layers) max_layers = nl;
        }

        // Fast path: when all KV banks fit cleanly in VRAM alongside ws_reserve, allocate ONE contiguous
        // VRAM buffer per cache bank (zero page fragmentation, optimal L2/TLB locality, single cudaMemGetInfo).
        size_t total_kv_vram_bytes = 0;
        size_t total_kv_host_bytes = 0;
        int    vram_layer_slices   = 0;
        int    host_layer_slices   = 0;
        int    total_layer_slices  = 0;
        bool   used_contiguous_fast_path = false;
        {
            size_t free_b0 = 0, total_b0 = 0;
            if (total_kv_req_bytes > 0 &&
                cudaMemGetInfo(&free_b0, &total_b0) == cudaSuccess &&
                free_b0 >= total_kv_req_bytes + ws_reserve) {
                bool all_ok = true;
                for (const auto& spec : compiled.caches) {
                    auto& dc = caches_.at(spec.name);
                    if (dc.bytes == 0) continue;
                    if (cudaMalloc(&dc.d_contiguous, dc.bytes) != cudaSuccess) {
                        (void)cudaGetLastError();
                        all_ok = false;
                        break;
                    }
                    LLMOO_CUDA_CHECK(cudaMemset(dc.d_contiguous, 0, dc.bytes));
                    const size_t layer_elems = dc.layer_bytes / sizeof(half);
                    for (size_t l = 0; l < dc.layer_f16.size(); ++l) {
                        dc.layer_f16[l]         = dc.d_contiguous + l * layer_elems;
                        dc.layer_host_mapped[l] = 0u;
                    }
                    total_kv_vram_bytes += dc.bytes;
                    vram_layer_slices   += static_cast<int>(dc.layer_f16.size());
                    total_layer_slices  += static_cast<int>(dc.layer_f16.size());
                }
                if (all_ok) {
                    used_contiguous_fast_path = true;
                } else {
                    for (const auto& spec : compiled.caches) {
                        auto& dc = caches_.at(spec.name);
                        if (dc.d_contiguous) { cudaFree(dc.d_contiguous); dc.d_contiguous = nullptr; }
                        std::fill(dc.layer_f16.begin(), dc.layer_f16.end(), nullptr);
                        std::fill(dc.layer_host_mapped.begin(), dc.layer_host_mapped.end(), 0u);
                    }
                    total_kv_vram_bytes = 0;
                    vram_layer_slices   = 0;
                    total_layer_slices  = 0;
                }
            }
        }

        // Spill path: interleave K/V allocation by layer index l = 0..max_layers-1:
        // Keeps full K+V pairs for early layers resident in HBM while leaving ws_reserve free for L=512 scratch,
        // and spills ONLY the overflow tail KV layers to zero-copy pinned host RAM (cudaHostAllocMapped)!
        if (!used_contiguous_fast_path) {
            for (int l = 0; l < max_layers; ++l) {
                for (const auto& spec : compiled.caches) {
                    auto& dc = caches_.at(spec.name);
                    if (l >= static_cast<int>(dc.layer_f16.size()) || dc.layer_bytes == 0) continue;
                    ++total_layer_slices;
                    size_t free_b = 0, total_b = 0;
                    bool placed_vram = false;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                        free_b >= dc.layer_bytes + ws_reserve) {
                        if (cudaMalloc(&dc.layer_f16[static_cast<size_t>(l)], dc.layer_bytes) == cudaSuccess) {
                            LLMOO_CUDA_CHECK(cudaMemset(dc.layer_f16[static_cast<size_t>(l)], 0, dc.layer_bytes));
                            dc.layer_host_mapped[static_cast<size_t>(l)] = 0u;
                            total_kv_vram_bytes += dc.layer_bytes;
                            ++vram_layer_slices;
                            placed_vram = true;
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                    if (!placed_vram) {
                        void* hptr = nullptr;
                        if (cudaHostAlloc(&hptr, dc.layer_bytes, cudaHostAllocMapped) == cudaSuccess) {
                            void* dptr = nullptr;
                            if (cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess) {
                                dc.layer_f16[static_cast<size_t>(l)]         = reinterpret_cast<half*>(dptr);
                                dc.layer_h_mapped[static_cast<size_t>(l)]    = hptr;
                                dc.layer_host_mapped[static_cast<size_t>(l)] = 1u;
                                std::memset(hptr, 0, dc.layer_bytes);
                                total_kv_host_bytes += dc.layer_bytes;
                                ++host_layer_slices;
                                continue;
                            }
                            cudaFreeHost(hptr);
                        }
                        (void)cudaGetLastError();
                        LLMOO_CUDA_CHECK(cudaMallocManaged(&dc.layer_f16[static_cast<size_t>(l)], dc.layer_bytes));
                        LLMOO_CUDA_CHECK(cudaMemset(dc.layer_f16[static_cast<size_t>(l)], 0, dc.layer_bytes));
                        dc.layer_host_mapped[static_cast<size_t>(l)] = 2u;
                        total_kv_host_bytes += dc.layer_bytes;
                        ++host_layer_slices;
                    }
                }
            }
        }
        bool any_weight_spilled = false;
        for (const auto& kv : weights_) {
            if (kv.second.is_host_mapped) { any_weight_spilled = true; break; }
        }
        size_t free_after_kv = 0, total_after_kv = 0;
        const bool tight_free = (cudaMemGetInfo(&free_after_kv, &total_after_kv) == cudaSuccess &&
                                 free_after_kv + d_fp16_buf_elems_ * sizeof(half) + d_fp16_buf2_elems_ * sizeof(half) < (768ULL << 20));
        prefill_tight_vram_ = (host_layer_slices > 0 || any_weight_spilled || tight_free);
        if (host_layer_slices > 0 || (total_kv_vram_bytes + total_kv_host_bytes) >= (256ull << 20)) {
            const int n_banks = std::max(1, static_cast<int>(compiled.caches.size()));
            std::fprintf(stderr,
                         "[llmoo/cuda] KV cache (per-layer): vram_layers=%d/%d (%.1f MiB HBM), host_mapped_layers=%d/%d (%.1f MiB PCIe), ws_reserve=%.1f MiB\n",
                         vram_layer_slices / n_banks, total_layer_slices / n_banks,
                         total_kv_vram_bytes / (1024.0 * 1024.0),
                         host_layer_slices / n_banks, total_layer_slices / n_banks,
                         total_kv_host_bytes / (1024.0 * 1024.0),
                         ws_reserve / (1024.0 * 1024.0));
        }

        // 分配 Decode 常量设备槽位（d_tok / d_pos / d_out_tok / argmax 临时缓冲）
        const int arg_cap = (policy_.sm_count >= 32)
                                ? std::min(2048, policy_.sm_count * 16)
                                : std::min(1024, std::max(256, policy_.sm_count * 24));
        if (!d_dec_tok_     && !cuda_alloc_or_managed(&d_dec_tok_, sizeof(int32_t))) return false;
        if (!d_dec_pos_     && !cuda_alloc_or_managed(&d_dec_pos_, sizeof(int))) return false;
        if (!d_dec_out_tok_ && !cuda_alloc_or_managed(&d_dec_out_tok_, sizeof(int32_t))) return false;
        if (arg_buf_cap_ < arg_cap) {
            if (d_arg_vals_) { cudaFree(d_arg_vals_); d_arg_vals_ = nullptr; }
            if (d_arg_idxs_) { cudaFree(d_arg_idxs_); d_arg_idxs_ = nullptr; }
            if (!cuda_alloc_or_managed(&d_arg_vals_, static_cast<size_t>(arg_cap) * sizeof(float))) return false;
            if (!cuda_alloc_or_managed(&d_arg_idxs_, static_cast<size_t>(arg_cap) * sizeof(int32_t))) return false;
            arg_buf_cap_ = arg_cap;
        }

        return true;
    }

    void reset_caches() override {
        for (auto& kv : caches_) {
            auto& dc = kv.second;
            if (dc.layer_bytes == 0) continue;
            for (size_t l = 0; l < dc.layer_f16.size(); ++l) {
                if (dc.layer_f16[l]) {
                    cudaMemsetAsync(dc.layer_f16[l], 0, dc.layer_bytes, stream_);
                }
            }
        }
    }

    bool save_prefix_state(const std::string& path, const std::vector<int32_t>& tokens) override {
        if (caches_.empty() || tokens.empty()) return false;
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;

        constexpr char kMagic[12] = {'L','L','M','O','O','C','U','D','A','K','V','1'};
        const uint64_t n_toks = tokens.size();
        const uint32_t n_caches = static_cast<uint32_t>(caches_.size());
        bool ok = (std::fwrite(kMagic, 1, 12, fp) == 12) &&
                  (std::fwrite(&n_toks, sizeof(n_toks), 1, fp) == 1) &&
                  (std::fwrite(tokens.data(), sizeof(int32_t), n_toks, fp) == n_toks) &&
                  (std::fwrite(&n_caches, sizeof(n_caches), 1, fp) == 1);

        std::vector<uint8_t> hbuf;
        for (const auto& [cname, dc] : caches_) {
            if (!ok) break;
            const uint32_t name_len = static_cast<uint32_t>(cname.size());
            const uint32_t mode_u32 = static_cast<uint32_t>(dc.spec.mode);
            const int32_t  n_layers = std::max(1, dc.spec.n_layers);
            const int32_t  fdim     = dc.spec.feature_dim;
            const int32_t  saved_len = (dc.spec.mode == CacheMode::Set)
                                           ? dc.spec.length
                                           : std::min<int32_t>(static_cast<int32_t>(tokens.size()), dc.spec.length);
            ok = ok &&
                 (std::fwrite(&name_len, sizeof(name_len), 1, fp) == 1) &&
                 (std::fwrite(cname.data(), 1, name_len, fp) == name_len) &&
                 (std::fwrite(&mode_u32, sizeof(mode_u32), 1, fp) == 1) &&
                 (std::fwrite(&n_layers, sizeof(n_layers), 1, fp) == 1) &&
                 (std::fwrite(&fdim, sizeof(fdim), 1, fp) == 1) &&
                 (std::fwrite(&saved_len, sizeof(saved_len), 1, fp) == 1);

            const size_t slice_bytes = static_cast<size_t>(saved_len) * static_cast<size_t>(fdim) * sizeof(half);
            if (slice_bytes > 0) {
                hbuf.resize(slice_bytes);
                for (int32_t l = 0; l < n_layers && ok; ++l) {
                    const half* src = dc.layer_ptr(l);
                    if (cudaMemcpy(hbuf.data(), src, slice_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                    if (std::fwrite(hbuf.data(), 1, slice_bytes, fp) != slice_bytes) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        std::fclose(fp);
        if (!ok) std::remove(path.c_str());
        return ok;
    }

    bool load_prefix_state(const std::string& path, std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;

        char magic[12] = {};
        uint64_t n_toks = 0;
        uint32_t n_caches = 0;
        if (std::fread(magic, 1, 12, fp) != 12 || std::memcmp(magic, "LLMOOCUDAKV1", 12) != 0 ||
            std::fread(&n_toks, sizeof(n_toks), 1, fp) != 1 || n_toks == 0 || n_toks > (1ULL << 24)) {
            std::fclose(fp);
            return false;
        }
        std::vector<int32_t> toks(static_cast<size_t>(n_toks));
        if (std::fread(toks.data(), sizeof(int32_t), n_toks, fp) != n_toks ||
            std::fread(&n_caches, sizeof(n_caches), 1, fp) != 1 || n_caches != caches_.size()) {
            std::fclose(fp);
            return false;
        }

        reset_caches();
        std::vector<uint8_t> hbuf;
        bool ok = true;
        for (uint32_t ci = 0; ci < n_caches && ok; ++ci) {
            uint32_t name_len = 0, mode_u32 = 0;
            int32_t n_layers = 0, fdim = 0, saved_len = 0;
            if (std::fread(&name_len, sizeof(name_len), 1, fp) != 1 || name_len > 256) { ok = false; break; }
            std::string cname(name_len, '\0');
            if (std::fread(cname.data(), 1, name_len, fp) != name_len ||
                std::fread(&mode_u32, sizeof(mode_u32), 1, fp) != 1 ||
                std::fread(&n_layers, sizeof(n_layers), 1, fp) != 1 ||
                std::fread(&fdim, sizeof(fdim), 1, fp) != 1 ||
                std::fread(&saved_len, sizeof(saved_len), 1, fp) != 1) {
                ok = false;
                break;
            }
            auto it = caches_.find(cname);
            if (it == caches_.end()) { ok = false; break; }
            const auto& dc = it->second;
            if (static_cast<uint32_t>(dc.spec.mode) != mode_u32 ||
                std::max(1, dc.spec.n_layers) != n_layers ||
                dc.spec.feature_dim != fdim ||
                saved_len < 0 || saved_len > dc.spec.length) {
                ok = false;
                break;
            }
            const size_t slice_bytes = static_cast<size_t>(saved_len) * static_cast<size_t>(fdim) * sizeof(half);
            if (slice_bytes > 0) {
                hbuf.resize(slice_bytes);
                for (int32_t l = 0; l < n_layers && ok; ++l) {
                    if (std::fread(hbuf.data(), 1, slice_bytes, fp) != slice_bytes) { ok = false; break; }
                    half* dst = dc.layer_ptr(l);
                    if (cudaMemcpyAsync(dst, hbuf.data(), slice_bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        std::fclose(fp);
        if (!ok) {
            reset_caches();
            return false;
        }
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_tokens = std::move(toks);
        return true;
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        const int L = static_cast<int>(tokens.size());
        const int min_ring = min_ring_cache_len(compiled);
        const bool need_ring_chunk = (L > 1 && min_ring > 0 && (n_past + L) > min_ring);
        const int max_chunk = need_ring_chunk ? std::max(1, min_ring / 2) : L;
        if (!ensure_slot_buffers(compiled, std::min(L, max_chunk))) return false;

        cudaEvent_t ev_s = nullptr, ev_e = nullptr;
        if (profiling_enabled_) {
            cudaEventCreate(&ev_s);
            cudaEventCreate(&ev_e);
            cudaEventRecord(ev_s, stream_);
        }

        std::vector<double> step_us;
        int last_chunk_len = L;
        if (L == 1) {
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_dec_tok_, tokens.data(), sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), cudaMemcpyHostToDevice, stream_));
            const bool ok_dec = profiling_enabled_
                ? emit_decode_plan(compiled, /*with_argmax=*/false, &step_us)
                : run_decode_graph_or_eager(compiled, /*run_argmax=*/false);
            if (!ok_dec) {
                if (ev_s) cudaEventDestroy(ev_s);
                if (ev_e) cudaEventDestroy(ev_e);
                return false;
            }
        } else {
            if (!ensure_prefill_tokens(std::min(L, max_chunk))) {
                if (ev_s) cudaEventDestroy(ev_s);
                if (ev_e) cudaEventDestroy(ev_e);
                return false;
            }
            for (int off = 0; off < L; off += max_chunk) {
                const int cur_chunk = std::min(max_chunk, L - off);
                last_chunk_len = cur_chunk;
                LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, tokens.data() + off,
                                                 static_cast<size_t>(cur_chunk) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream_));
                if (!run_prefill_plan(compiled, cur_chunk, n_past + off, /*run_argmax=*/false,
                                      /*keep_all_logits=*/false,
                                      profiling_enabled_ ? &step_us : nullptr)) {
                    if (ev_s) cudaEventDestroy(ev_s);
                    if (ev_e) cudaEventDestroy(ev_e);
                    return false;
                }
            }
        }

        int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            n_vocab = it->second;
        }
        out_logits.resize(static_cast<size_t>(n_vocab));
        const size_t last_row = (last_chunk_len > 1 && compiled.prefill_last_token_slice_op < 0)
                                    ? static_cast<size_t>(last_chunk_len - 1)
                                    : 0u;
        const float* d_logits = slot_bufs_.at("logits") + last_row * static_cast<size_t>(n_vocab);
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), d_logits,
                                         static_cast<size_t>(n_vocab) * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream_));
        if (profiling_enabled_ && ev_e) {
            cudaEventRecord(ev_e, stream_);
        }
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (profiling_enabled_ && ev_s && ev_e) {
            float total_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, ev_s, ev_e);
            cudaEventDestroy(ev_s);
            cudaEventDestroy(ev_e);
            record_step_telemetry(compiled, /*op_offset=*/0, L, static_cast<double>(total_ms),
                                  step_us.empty() ? nullptr : &step_us);
        }
        return true;
    }

    bool execute_subgraph(const CompiledIR&                                          compiled,
                          int                                                        op_begin,
                          int                                                        op_end,
                          const std::vector<int32_t>&                                tokens,
                          int                                                        n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) override {
        const int total_ops = static_cast<int>(compiled.ir.ops.size());
        if (op_begin < 0 || op_end > total_ops || op_begin >= op_end) return false;

        int max_rows = static_cast<int>(tokens.size());
        std::unordered_map<std::string, int> slot_rows;
        if (!tokens.empty()) {
            slot_rows["tokens"] = static_cast<int>(tokens.size());
        }
        int explicit_batch_B = 0;
        Grid3D init_grid;
        cross_attn_valid_lens_.clear();
        slot_grid_3d_.clear();
        struct CrossAttnLensGuard {
            std::vector<int>& ref;
            std::unordered_map<std::string, Grid3D>& gref;
            ~CrossAttnLensGuard() { ref.clear(); gref.clear(); }
        } cross_attn_guard{cross_attn_valid_lens_, slot_grid_3d_};
        const std::string first_param_alias = (!compiled.ir.input_param_names.empty() &&
                                               compiled.ir.input_param_names[0] != "inputs")
                                                  ? compiled.ir.input_param_names[0]
                                                  : std::string();
        for (const auto& kv : in_slots) {
            if (kv.first == "__batch_size") {
                if (!kv.second.empty()) {
                    explicit_batch_B = std::max(1, static_cast<int>(std::lround(kv.second[0])));
                }
                continue;
            }
            if (kv.first == "__grid_thw") {
                if (kv.second.size() >= 3u) {
                    init_grid.t = std::max(1, static_cast<int>(std::lround(kv.second[0])));
                    init_grid.h = std::max(1, static_cast<int>(std::lround(kv.second[1])));
                    init_grid.w = std::max(1, static_cast<int>(std::lround(kv.second[2])));
                }
                continue;
            }
            if (kv.first == "__cross_attn_valid_lens") {
                cross_attn_valid_lens_.reserve(kv.second.size());
                for (float fv : kv.second) cross_attn_valid_lens_.push_back(static_cast<int>(std::lround(fv)));
                continue;
            }
            if (kv.second.empty()) continue;
            const std::string mapped = (!first_param_alias.empty() && kv.first == first_param_alias &&
                                        in_slots.find("inputs") == in_slots.end())
                                           ? std::string("inputs")
                                           : kv.first;
            int feat = 0;
            auto dit = compiled.slot_feature_dims.find(mapped);
            if (dit == compiled.slot_feature_dims.end()) dit = compiled.slot_feature_dims.find(kv.first);
            if (dit != compiled.slot_feature_dims.end() && dit->second > 0) {
                feat = dit->second;
            }
            int rows = 0;
            if (feat > 0) {
                rows = static_cast<int>(kv.second.size() / static_cast<size_t>(feat));
            } else if (max_rows > 0) {
                rows = max_rows;
            } else {
                rows = 1;
            }
            if (rows > 0) {
                slot_rows[mapped] = rows;
                if (mapped != kv.first) slot_rows[kv.first] = rows;
                if (init_grid.valid() && (rows % (init_grid.t * init_grid.h * init_grid.w)) == 0) {
                    slot_grid_3d_[mapped] = init_grid;
                    if (mapped != kv.first) slot_grid_3d_[kv.first] = init_grid;
                }
                if (rows > max_rows) max_rows = rows;
            }
        }
        const int L = max_rows;
        if (L <= 0) return false;

        // Detect CFG / multi-sample batch_B from explicit __batch_size hint or cond_t fallback
        int batch_B = 1;
        if (explicit_batch_B > 0) {
            batch_B = explicit_batch_B;
        } else if (tokens.empty()) {
            auto cit = slot_rows.find("cond_t");
            if (cit != slot_rows.end() && cit->second >= 2) {
                const int cand_B = cit->second;
                bool all_div = true;
                for (const auto& kv : slot_rows) {
                    if (kv.second <= 0 || (kv.second % cand_B) != 0) {
                        all_div = false;
                        break;
                    }
                }
                if (all_div) batch_B = cand_B;
            }
        }
        const bool track_hetero_rows = tokens.empty() && !in_slots.empty();

        std::vector<std::string> wanted_outs;
        if (!out_slots.empty()) {
            wanted_outs.reserve(out_slots.size());
            for (const auto& kv : out_slots) wanted_outs.push_back(kv.first);
        } else {
            std::unordered_set<std::string> written;
            for (int oi = op_begin; oi < op_end; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.out.empty()) written.insert(nd.out);
                if (!nd.out2.empty()) written.insert(nd.out2);
                for (const auto& eo : nd.extra_outs) {
                    if (!eo.empty()) written.insert(eo);
                }
            }
            std::unordered_set<std::string> needed_after;
            for (int oi = op_end; oi < total_ops; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.in0.empty()) needed_after.insert(nd.in0);
                if (!nd.in1.empty()) needed_after.insert(nd.in1);
                if (!nd.in2.empty()) needed_after.insert(nd.in2);
            }
            if (written.count("logits")) needed_after.insert("logits");
            if (op_end == total_ops && !compiled.ir.output_slots.empty()) {
                for (const auto& os : compiled.ir.output_slots) {
                    if (!os.empty() && written.count(os)) needed_after.insert(os);
                }
            }
            for (const auto& s : written) {
                if (needed_after.count(s)) wanted_outs.push_back(s);
            }
            if (wanted_outs.empty() && op_end > op_begin) {
                const auto& last_nd = compiled.ir.ops[static_cast<size_t>(op_end - 1)];
                if (!last_nd.out.empty()) wanted_outs.push_back(last_nd.out);
            }
        }

        CompiledIR sliced_storage;
        const CompiledIR* run_ir = &compiled;
        if (op_begin > 0 || op_end < total_ops) {
            sliced_storage = CompiledIR{};
            sliced_storage.ir.arch_name                 = compiled.ir.arch_name;
            sliced_storage.ir.llm_end_flags             = compiled.ir.llm_end_flags;
            sliced_storage.caches                       = compiled.caches;
            sliced_storage.cache_index                  = compiled.cache_index;
            sliced_storage.total_cache_bytes            = compiled.total_cache_bytes;
            sliced_storage.slot_feature_dims            = compiled.slot_feature_dims;
            sliced_storage.slot_to_phys_buf             = compiled.slot_to_phys_buf;
            sliced_storage.phys_buf_dims                = compiled.phys_buf_dims;
            sliced_storage.total_phys_buf_elems_per_tok = compiled.total_phys_buf_elems_per_tok;
            sliced_storage.prefill_last_token_slice_op  = -1;
            sliced_storage.target_caps                  = compiled.target_caps;
            sliced_storage.moe_schedules                = compiled.moe_schedules;
            sliced_storage.serving_schedule             = compiled.serving_schedule;
            sliced_storage.compute_schedule             = compiled.compute_schedule;
            sliced_storage.eos_ids                      = compiled.eos_ids;
            for (int oi = op_begin; oi < op_end; ++oi) {
                sliced_storage.ir.ops.push_back(compiled.ir.ops[static_cast<size_t>(oi)]);
                if (oi < static_cast<int>(compiled.op_shapes.size())) {
                    sliced_storage.op_shapes.push_back(compiled.op_shapes[static_cast<size_t>(oi)]);
                } else {
                    sliced_storage.op_shapes.push_back(OpShapeInfo{});
                }
            }
            for (const auto& st : compiled.exec_plan) {
                if (st.op_begin >= op_begin && st.op_end <= op_end) {
                    FusedExecStep s2 = st;
                    s2.op_begin -= op_begin;
                    s2.op_end   -= op_begin;
                    if (s2.gate_op_idx >= 0) s2.gate_op_idx -= op_begin;
                    if (s2.up_op_idx >= 0)   s2.up_op_idx   -= op_begin;
                    sliced_storage.exec_plan.push_back(s2);
                } else if (!(st.op_end <= op_begin || st.op_begin >= op_end)) {
                    const int b = std::max(st.op_begin, op_begin);
                    const int e = std::min(st.op_end, op_end);
                    for (int k = b; k < e; ++k) {
                        FusedExecStep single;
                        single.kind         = FusedStepKind::SingleOp;
                        single.op_begin     = k - op_begin;
                        single.op_end       = k - op_begin + 1;
                        single.weight_dtype = st.weight_dtype;
                        sliced_storage.exec_plan.push_back(single);
                    }
                }
            }
            run_ir = &sliced_storage;
        }

        if (!ensure_slot_buffers(*run_ir, L)) return false;

        if (!tokens.empty()) {
            if (!ensure_prefill_tokens(L)) return false;
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, tokens.data(),
                                             static_cast<size_t>(L) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream_));
        }

        for (const auto& kv : in_slots) {
            if (kv.first == "__batch_size" || kv.first == "__cross_attn_valid_lens" ||
                kv.first == "__grid_thw" || kv.second.empty()) continue;
            const std::string mapped = (!first_param_alias.empty() && kv.first == first_param_alias &&
                                        slot_bufs_.find(kv.first) == slot_bufs_.end() &&
                                        slot_bufs_.find("inputs") != slot_bufs_.end())
                                           ? std::string("inputs")
                                           : kv.first;
            auto bit = slot_bufs_.find(mapped);
            if (bit == slot_bufs_.end()) {
                bool used_by_op = false;
                for (const auto& nd : run_ir->ir.ops) {
                    if (nd.in0 == kv.first || nd.in1 == kv.first || nd.in2 == kv.first) {
                        used_by_op = true;
                        break;
                    }
                }
                if (!used_by_op) continue;
                return false;
            }
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(bit->second, kv.second.data(),
                                             kv.second.size() * sizeof(float),
                                             cudaMemcpyHostToDevice, stream_));
        }

        const int min_ring = min_ring_cache_len(*run_ir);
        const bool need_ring_chunk = (!track_hetero_rows && L > 1 && min_ring > 0 && (n_past + L) > min_ring);
        const int max_chunk = need_ring_chunk ? std::max(1, min_ring / 2) : L;

        cudaEvent_t ev_s = nullptr, ev_e = nullptr;
        if (profiling_enabled_) {
            cudaEventCreate(&ev_s);
            cudaEventCreate(&ev_e);
            cudaEventRecord(ev_s, stream_);
        }

        std::vector<double> sub_step_us;
        if (!need_ring_chunk) {
            if (!run_prefill_plan(*run_ir, L, n_past, /*run_argmax=*/false, /*keep_all_logits=*/true,
                                  profiling_enabled_ ? &sub_step_us : nullptr,
                                  track_hetero_rows ? &slot_rows : nullptr, batch_B)) {
                if (ev_s) cudaEventDestroy(ev_s);
                if (ev_e) cudaEventDestroy(ev_e);
                return false;
            }
            for (const auto& sname : wanted_outs) {
                auto bit = slot_bufs_.find(sname);
                if (bit == slot_bufs_.end()) continue;
                int dim = 0;
                if (auto dit = run_ir->slot_feature_dims.find(sname); dit != run_ir->slot_feature_dims.end()) {
                    dim = dit->second;
                }
                if (dim <= 0 && sname == "logits") {
                    dim = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
                }
                if (dim <= 0) continue;
                int out_r = L;
                if (track_hetero_rows) {
                    if (auto rit = slot_rows.find(sname); rit != slot_rows.end() && rit->second > 0) {
                        out_r = rit->second;
                    }
                }
                const size_t n_elems = static_cast<size_t>(out_r) * static_cast<size_t>(dim);
                auto& dst = out_slots[sname];
                dst.resize(n_elems);
                LLMOO_CUDA_CHECK(cudaMemcpyAsync(dst.data(), bit->second,
                                                 n_elems * sizeof(float),
                                                 cudaMemcpyDeviceToHost, stream_));
            }
        } else {
            // Ring-safe chunked subgraph prefill: slice tokens & in_slots per chunk and concatenate out_slots
            for (const auto& sname : wanted_outs) {
                int dim = 0;
                if (auto dit = run_ir->slot_feature_dims.find(sname); dit != run_ir->slot_feature_dims.end()) dim = dit->second;
                if (dim <= 0 && sname == "logits") dim = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
                if (dim > 0) out_slots[sname].resize(static_cast<size_t>(L) * static_cast<size_t>(dim));
            }
            for (int off = 0; off < L; off += max_chunk) {
                const int cur_chunk = std::min(max_chunk, L - off);
                if (!tokens.empty()) {
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, tokens.data() + off,
                                                     static_cast<size_t>(cur_chunk) * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, stream_));
                }
                for (const auto& kv : in_slots) {
                    if (kv.second.empty()) continue;
                    auto bit = slot_bufs_.find(kv.first);
                    if (bit == slot_bufs_.end()) return false;
                    const size_t dim = kv.second.size() / static_cast<size_t>(L);
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(bit->second,
                                                     kv.second.data() + static_cast<size_t>(off) * dim,
                                                     static_cast<size_t>(cur_chunk) * dim * sizeof(float),
                                                     cudaMemcpyHostToDevice, stream_));
                }
                if (!run_prefill_plan(*run_ir, cur_chunk, n_past + off, /*run_argmax=*/false, /*keep_all_logits=*/true,
                                      profiling_enabled_ ? &sub_step_us : nullptr)) {
                    if (ev_s) cudaEventDestroy(ev_s);
                    if (ev_e) cudaEventDestroy(ev_e);
                    return false;
                }
                for (const auto& sname : wanted_outs) {
                    auto bit = slot_bufs_.find(sname);
                    if (bit == slot_bufs_.end()) continue;
                    int dim = 0;
                    if (auto dit = run_ir->slot_feature_dims.find(sname); dit != run_ir->slot_feature_dims.end()) dim = dit->second;
                    if (dim <= 0 && sname == "logits") dim = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
                    if (dim <= 0) continue;
                    auto& dst = out_slots[sname];
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(dst.data() + static_cast<size_t>(off) * static_cast<size_t>(dim),
                                                     bit->second,
                                                     static_cast<size_t>(cur_chunk) * static_cast<size_t>(dim) * sizeof(float),
                                                     cudaMemcpyDeviceToHost, stream_));
                }
            }
        }
        if (profiling_enabled_ && ev_e) {
            cudaEventRecord(ev_e, stream_);
        }
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (profiling_enabled_ && ev_s && ev_e) {
            float total_ms = 0.0f;
            cudaEventElapsedTime(&total_ms, ev_s, ev_e);
            cudaEventDestroy(ev_s);
            cudaEventDestroy(ev_e);
            record_step_telemetry(*run_ir, op_begin, L, static_cast<double>(total_ms),
                                  sub_step_us.empty() ? nullptr : &sub_step_us);
        }
        return true;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        const int L = static_cast<int>(tokens.size());
        const int min_ring = min_ring_cache_len(compiled);
        const bool need_ring_chunk = (L > 1 && min_ring > 0 && (n_past + L) > min_ring);
        const int max_chunk = need_ring_chunk ? std::max(1, min_ring / 2) : L;
        if (!ensure_slot_buffers(compiled, std::min(L, max_chunk))) return false;

        if (L == 1) {
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_dec_tok_, tokens.data(), sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), cudaMemcpyHostToDevice, stream_));
            if (!run_decode_graph_or_eager(compiled, /*run_argmax=*/true)) return false;
        } else {
            if (!ensure_prefill_tokens(std::min(L, max_chunk))) return false;
            for (int off = 0; off < L; off += max_chunk) {
                const int cur_chunk = std::min(max_chunk, L - off);
                const bool is_last  = (off + cur_chunk >= L);
                LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, tokens.data() + off,
                                                 static_cast<size_t>(cur_chunk) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream_));
                if (!run_prefill_plan(compiled, cur_chunk, n_past + off, /*run_argmax=*/is_last)) return false;
            }
        }

        LLMOO_CUDA_CHECK(cudaMemcpyAsync(h_tok_pinned_, d_dec_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_next_token = *h_tok_pinned_;
        return true;
    }

    bool decode_greedy_steps(const CompiledIR&     compiled,
                             int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             int                   eos_id,
                             int                   bos_id,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        if (n_steps <= 0) return true;
        if (!ensure_slot_buffers(compiled, 1)) return false;

        // 确保 Decode CUDA Graph 已捕获
        if (!ensure_decode_graph(compiled, /*with_argmax=*/true)) return false;

        LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_dec_tok_, &first_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_dec_pos_, &n_past, sizeof(int), cudaMemcpyHostToDevice, stream_));

        if (!stop_on_eos) {
            // 零 Host-Device 同步批量异步发射全部 n_steps 个 CUDA Graph，最后一次性回传 token 序列
            if (d_history_cap_ < n_steps) {
                if (d_history_) cudaFree(d_history_);
                if (!cuda_alloc_or_managed(&d_history_, static_cast<size_t>(n_steps) * sizeof(int32_t))) return false;
                d_history_cap_ = n_steps;
            }
            for (int s = 0; s < n_steps; ++s) {
                LLMOO_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_argmax_, stream_));
                cuda_kernels::advance_decode_state_kernel<<<1, 1, 0, stream_>>>(
                    d_dec_tok_, d_dec_pos_, d_dec_out_tok_, d_history_, s);
            }
            out_tokens.resize(static_cast<size_t>(n_steps));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(out_tokens.data(), d_history_,
                                             static_cast<size_t>(n_steps) * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, stream_));
            LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
            return true;
        }

        out_tokens.reserve(static_cast<size_t>(n_steps));
        auto is_eos_tok = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int32_t e : compiled.eos_ids) {
                if (tid == e) return true;
            }
            return false;
        };
        for (int s = 0; s < n_steps; ++s) {
            LLMOO_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_argmax_, stream_));
            cuda_kernels::advance_decode_state_kernel<<<1, 1, 0, stream_>>>(
                d_dec_tok_, d_dec_pos_, d_dec_out_tok_, nullptr, s);
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(h_tok_pinned_, d_dec_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
            const int32_t tok = *h_tok_pinned_;
            out_tokens.push_back(tok);
            if (is_eos_tok(tok)) break;
        }
        return true;
    }

    // 单次批量 Prefill 投机验证：一次前向计算全部 M=1+K 行 logits，GPU 端 argmax_batch_kernel 并行求全行 argmax，
    // 仅回传 M*4 字节 token_id；使用独立 d_verify_logits_ 缓冲不破坏已捕获的 Decode CUDA Graph。
    bool verify_draft_tokens(const CompiledIR&           compiled,
                             int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits = nullptr) override {
        out_accepted   = 0;
        out_next_token = 0;
        if (draft_tokens.empty()) {
            if (out_next_logits != nullptr) {
                if (!execute(compiled, {anchor_token}, n_past, *out_next_logits) || out_next_logits->empty()) {
                    return false;
                }
                int32_t best = 0;
                for (size_t i = 1; i < out_next_logits->size(); ++i) {
                    if ((*out_next_logits)[i] > (*out_next_logits)[static_cast<size_t>(best)]) {
                        best = static_cast<int32_t>(i);
                    }
                }
                out_next_token = best;
                return true;
            }
            return execute_greedy(compiled, {anchor_token}, n_past, out_next_token);
        }

        const int K = static_cast<int>(draft_tokens.size());
        const int M = K + 1;
        if (!ensure_slot_buffers(compiled, M)) return false;
        if (!ensure_prefill_tokens(M)) return false;

        int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            n_vocab = it->second;
        }
        if (n_vocab <= 0) return false;

        const size_t need_logits = static_cast<size_t>(M) * static_cast<size_t>(n_vocab);
        if (d_verify_logits_elems_ < need_logits) {
            if (d_verify_logits_) cudaFree(d_verify_logits_);
            LLMOO_CUDA_CHECK(cudaMalloc(&d_verify_logits_, need_logits * sizeof(float)));
            d_verify_logits_elems_ = need_logits;
        }
        if (d_verify_out_cap_ < M) {
            if (d_verify_out_toks_) cudaFree(d_verify_out_toks_);
            LLMOO_CUDA_CHECK(cudaMalloc(&d_verify_out_toks_, static_cast<size_t>(M) * sizeof(int32_t)));
            d_verify_out_cap_ = M;
        }

        std::vector<int32_t> batch;
        batch.reserve(static_cast<size_t>(M));
        batch.push_back(anchor_token);
        batch.insert(batch.end(), draft_tokens.begin(), draft_tokens.end());

        LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, batch.data(),
                                         static_cast<size_t>(M) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_));

        float* saved_logits_ptr = slot_bufs_.at("logits");
        slot_bufs_["logits"]    = d_verify_logits_;
        const bool ok = run_prefill_plan(compiled, M, n_past, /*run_argmax=*/false, /*keep_all_logits=*/true);
        slot_bufs_["logits"] = saved_logits_ptr;
        if (!ok) return false;

        cuda_kernels_sm61::argmax_batch_kernel<<<M, 256, 0, stream_>>>(d_verify_logits_, n_vocab, d_verify_out_toks_);

        std::vector<int32_t> h_preds(static_cast<size_t>(M), 0);
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(h_preds.data(), d_verify_out_toks_,
                                         static_cast<size_t>(M) * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream_));
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));

        int mismatch_idx = K;
        for (int i = 0; i < K; ++i) {
            if (h_preds[static_cast<size_t>(i)] == draft_tokens[static_cast<size_t>(i)]) {
                out_accepted += 1;
            } else {
                mismatch_idx = i;
                break;
            }
        }
        out_next_token = h_preds[static_cast<size_t>(mismatch_idx)];

        if (out_next_logits != nullptr) {
            out_next_logits->resize(static_cast<size_t>(n_vocab));
            const float* row_ptr = d_verify_logits_ + static_cast<size_t>(mismatch_idx) * static_cast<size_t>(n_vocab);
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(out_next_logits->data(), row_ptr,
                                             static_cast<size_t>(n_vocab) * sizeof(float),
                                             cudaMemcpyDeviceToHost, stream_));
            LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        return true;
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        if (batch_size <= 0) return false;
        if (!ensure_slot_buffers(compiled, batch_size)) return false;
        refresh_kernel_choices(compiled);

        float* d_in = slot_bufs_.at("inputs");
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_in, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));

        int cur_L = batch_size;
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto& op = compiled.ir.ops[i];
            if (!run_single_op_prefill(op, compiled.op_shapes[i], cur_L, 0)) return false;
            if (op.op == OpType::SPATIAL_MERGE) {
                cur_L = std::max(1, cur_L / 4);
            } else if (op.op == OpType::MEAN_POOL) {
                cur_L = 1;
            } else if (op.op == OpType::CONV1D) {
                const auto& w = weights_.at(op.weight);
                const int K   = (w.dims.size() == 3) ? static_cast<int>(w.dims[1]) : 1;
                const int st  = std::max(1, op.attr.stride);
                const int pad = std::max(0, op.attr.padding);
                const int dil = std::max(1, op.attr.dilation);
                cur_L = std::max(1, (cur_L + 2 * pad - ((K - 1) * dil + 1)) / st + 1);
            }
        }

        int out_dim = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            out_dim = it->second;
        }
        out_logits.resize(static_cast<size_t>(cur_L) * static_cast<size_t>(out_dim));
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), slot_bufs_.at("logits"),
                                         out_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        if (batch_size <= 0) return false;
        if (!ensure_slot_buffers(compiled, batch_size)) return false;

        // 1. 前向传播并保存各层输入激活
        float* d_in = slot_bufs_.at("inputs");
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_in, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));

        const size_t n_ops = compiled.ir.ops.size();
        std::vector<float*> saved_in(n_ops, nullptr);
        std::vector<int>    saved_dim(n_ops, 0);

        auto cleanup_saved = [&]() {
            for (float* p : saved_in) if (p) cudaFree(p);
        };

        for (size_t i = 0; i < n_ops; ++i) {
            const auto& node = compiled.ir.ops[i];
            if (!node.in0.empty() && slot_bufs_.count(node.in0)) {
                const int d = compiled.slot_feature_dims.at(node.in0);
                const size_t bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(d) * sizeof(float);
                if (cudaMalloc(&saved_in[i], bytes) != cudaSuccess) { cleanup_saved(); return false; }
                cudaMemcpyAsync(saved_in[i], slot_bufs_.at(node.in0), bytes, cudaMemcpyDeviceToDevice, stream_);
                saved_dim[i] = d;
            }
            if (!run_single_op_prefill(node, compiled.op_shapes[i], batch_size, 0)) { cleanup_saved(); return false; }
        }

        // 2. Host 端计算 Softmax + CrossEntropy 损失与 dLogits（batch_size × n_cls 极小）
        int n_cls = cfg_.get_any_or<int>({"n_cls", "n_vocab"}, 0);
        if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
            n_cls = it->second;
        }
        std::vector<float> h_logits(static_cast<size_t>(batch_size) * static_cast<size_t>(n_cls));
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), slot_bufs_.at("logits"),
                                         h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));

        std::vector<float> h_dlogits(h_logits.size(), 0.0f);
        double total_loss = 0.0;
        int    correct    = 0;
        const float inv_bs = 1.0f / static_cast<float>(batch_size);

        for (int b = 0; b < batch_size; ++b) {
            const float* row  = h_logits.data()  + static_cast<size_t>(b) * n_cls;
            float*       drow = h_dlogits.data() + static_cast<size_t>(b) * n_cls;
            float max_v = row[0];
            int   pred  = 0;
            for (int c = 1; c < n_cls; ++c) {
                if (row[c] > max_v) { max_v = row[c]; pred = c; }
            }
            float sum_exp = 0.0f;
            for (int c = 0; c < n_cls; ++c) {
                drow[c] = std::exp(row[c] - max_v);
                sum_exp += drow[c];
            }
            const int tgt = labels[static_cast<size_t>(b)];
            if (pred == tgt) correct += 1;
            total_loss += -(static_cast<double>(row[tgt] - max_v) - std::log(static_cast<double>(sum_exp)));
            for (int c = 0; c < n_cls; ++c) {
                float prob = drow[c] / sum_exp;
                drow[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_bs;
            }
        }

        // 3. GPU 反向传播 + AdamW/SGD
        std::unordered_map<std::string, float*> slot_grads;
        std::unordered_map<std::string, float*> param_grads;

        float* d_glogits = nullptr;
        LLMOO_CUDA_CHECK(cudaMalloc(&d_glogits, h_dlogits.size() * sizeof(float)));
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_glogits, h_dlogits.data(), h_dlogits.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        slot_grads["logits"] = d_glogits;

        const float alpha = 1.0f;
        const float beta0 = 0.0f;

        for (int i = static_cast<int>(n_ops) - 1; i >= 0; --i) {
            const auto& node = compiled.ir.ops[static_cast<size_t>(i)];
            auto git = slot_grads.find(node.out);
            if (git == slot_grads.end()) continue;
            float* d_dy = git->second;
            float* d_x  = saved_in[static_cast<size_t>(i)];
            const int in_d = saved_dim[static_cast<size_t>(i)];

            if (node.op == OpType::RELU || node.op == OpType::SILU) {
                const int n = batch_size * in_d;
                float* d_dx = nullptr;
                cudaMalloc(&d_dx, static_cast<size_t>(n) * sizeof(float));
                const int blk = (n + 255) / 256;
                if (node.op == OpType::RELU) {
                    cuda_kernels::relu_backward_kernel<<<blk, 256, 0, stream_>>>(d_x, d_dy, d_dx, n);
                } else {
                    cuda_kernels::silu_backward_kernel<<<blk, 256, 0, stream_>>>(d_x, d_dy, d_dx, n);
                }
                if (slot_grads.count(node.in0) && slot_grads[node.in0] != d_dy) cudaFree(slot_grads[node.in0]);
                slot_grads[node.in0] = d_dx;
            } else if (node.op == OpType::LINEAR) {
                const auto& w = weights_.at(node.weight);
                const int out_d = w.out_dim;

                // dW[out_d, in_d] = dy^T @ x => col-major: dW_cm[in_d, out_d] = x_cm[in_d, B] @ dy_cm[out_d, B]^T
                float* d_gw = nullptr;
                cudaMalloc(&d_gw, w.numel * sizeof(float));
                cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
                            in_d, out_d, batch_size,
                            &alpha, d_x, in_d, d_dy, out_d,
                            &beta0, d_gw, in_d);
                param_grads[node.weight] = d_gw;

                if (!node.bias.empty() && weights_.count(node.bias)) {
                    float* d_gb = nullptr;
                    cudaMalloc(&d_gb, static_cast<size_t>(out_d) * sizeof(float));
                    cuda_kernels::reduce_cols_sum_kernel<<<(out_d + 255) / 256, 256, 0, stream_>>>(d_dy, d_gb, batch_size, out_d);
                    param_grads[node.bias] = d_gb;
                }

                // dX[B, in_d] = dy[B, out_d] @ W[out_d, in_d] => col-major: dX_cm[in_d, B] = W_cm[in_d, out_d] @ dy_cm[out_d, B]
                float* d_dx = nullptr;
                cudaMalloc(&d_dx, static_cast<size_t>(batch_size) * static_cast<size_t>(in_d) * sizeof(float));
                cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                            in_d, batch_size, out_d,
                            &alpha, w.d_f32, in_d, d_dy, out_d,
                            &beta0, d_dx, in_d);
                if (slot_grads.count(node.in0) && slot_grads[node.in0] != d_dy) cudaFree(slot_grads[node.in0]);
                slot_grads[node.in0] = d_dx;
            }
        }

        adam_step_ += 1;
        const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step_));

        for (auto& kv : param_grads) {
            if (is_weight_frozen(kv.first, train_cfg.frozen_weights)) {
                cudaFree(kv.second);
                continue;
            }
            auto& w = weights_.at(kv.first);
            const int n = static_cast<int>(w.numel);
            const int blk = (n + 255) / 256;
            if (train_cfg.optimizer == OptimizerType::SGD) {
                cuda_kernels::sgd_step_kernel<<<blk, 256, 0, stream_>>>(
                    w.d_f32, kv.second, n, train_cfg.lr, train_cfg.weight_decay);
            } else {
                float*& dm = adam_m_[kv.first];
                float*& dv = adam_v_[kv.first];
                if (!dm) {
                    LLMOO_CUDA_CHECK(cudaMalloc(&dm, w.numel * sizeof(float)));
                    LLMOO_CUDA_CHECK(cudaMemsetAsync(dm, 0, w.numel * sizeof(float), stream_));
                }
                if (!dv) {
                    LLMOO_CUDA_CHECK(cudaMalloc(&dv, w.numel * sizeof(float)));
                    LLMOO_CUDA_CHECK(cudaMemsetAsync(dv, 0, w.numel * sizeof(float), stream_));
                }
                cuda_kernels::adamw_step_kernel<<<blk, 256, 0, stream_>>>(
                    w.d_f32, kv.second, dm, dv,
                    n, train_cfg.lr, train_cfg.beta1, train_cfg.beta2, train_cfg.eps,
                    train_cfg.weight_decay, bc1, bc2);
            }
            cudaFree(kv.second);
        }
        for (auto& kv : slot_grads) if (kv.second) cudaFree(kv.second);
        cleanup_saved();
        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));

        out_metrics.total    = batch_size;
        out_metrics.correct  = correct;
        out_metrics.loss     = total_loss / batch_size;
        out_metrics.accuracy = static_cast<double>(correct) / batch_size;
        return true;
    }

    bool execute_shared_prefix_batch(const CompiledIR&                        base_compiled,
                                     const CompiledSharedPrefixIR&            sp_compiled,
                                     const std::vector<int32_t>&              prefix_tokens,
                                     const std::vector<std::vector<int32_t>>& suffixes,
                                     int                                      max_new_tokens,
                                     int                                      eos_id,
                                     int                                      bos_id,
                                     const std::vector<int>&                  eos_ids,
                                     SharedPrefixResult&                      out_result) override {
        const int   cfg_n_embd    = cfg_.get_int("n_embd", 0);
        const int   cfg_n_ff      = cfg_.get_int("n_ff", 0);
        const int   cfg_n_layer   = cfg_.get_int("n_layer", 0);
        const int   cfg_n_head    = cfg_.get_int("n_head", 0);
        const int   cfg_n_head_kv = cfg_.get_int("n_head_kv", 0);
        const int   cfg_head_dim  = cfg_.get_int("head_dim", 0);
        const int   cfg_n_vocab   = cfg_.get_int("n_vocab", 0);
        const float cfg_rms_eps   = cfg_.get_float("rms_eps", 1e-6f);
        const float cfg_rope_base = cfg_.get_float("rope_base", 1000000.0f);
        const int   head_dim      = (cfg_head_dim > 0) ? cfg_head_dim : (cfg_n_embd / std::max(1, cfg_n_head));
        const int B        = static_cast<int>(suffixes.size());
        if (prefix_tokens.empty() || B <= 0 || !sp_compiled.uses_cascade_attention ||
            (head_dim != 64 && head_dim != 128) ||
            !caches_.count("k_cache") || !caches_.count("v_cache")) {
            return Backend::execute_shared_prefix_batch(
                base_compiled, sp_compiled, prefix_tokens, suffixes,
                max_new_tokens, eos_id, bos_id, eos_ids, out_result);
        }

        out_result = SharedPrefixResult{};
        const int P     = static_cast<int>(prefix_tokens.size());
        const int S_cap = std::max(1, sp_compiled.suffix_capacity);
        out_result.token_ids.resize(static_cast<size_t>(B));
        out_result.finish_reasons.assign(static_cast<size_t>(B), "stop");
        out_result.prefix_tokens        = P;
        out_result.shared_kv_bytes      = sp_compiled.total_shared_kv_bytes;
        out_result.independent_kv_bytes = sp_compiled.independent_kv_bytes;
        out_result.saved_kv_bytes       = sp_compiled.saved_kv_bytes;
        out_result.kv_savings_pct       = sp_compiled.kv_savings_pct;
        out_result.used_cascade_batch   = true;

        auto is_stop = [&](int32_t tid) {
            if (tid == eos_id || tid == bos_id) return true;
            for (int e : eos_ids) if (tid == e) return true;
            return false;
        };

        // 1. Phase 1: 单次计算共享前缀 [0..P) 写入 caches_["k_cache"] / caches_["v_cache"]
        reset_caches();
        int32_t prefix_next = 0;
        auto tp0 = std::chrono::steady_clock::now();
        if (!execute_greedy(base_compiled, prefix_tokens, 0, prefix_next)) return false;
        auto tp1 = std::chrono::steady_clock::now();
        out_result.prefix_prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        // 2. 分配私有后缀 KV 缓冲 [n_layer, B, S_cap, kv_dim] 与 Packed 索引缓冲
        const auto& kc_pre = caches_.at("k_cache");
        const auto& vc_pre = caches_.at("v_cache");
        const int   kv_dim = kc_pre.spec.feature_dim;
        const size_t suf_kv_elems = static_cast<size_t>(cfg_n_layer) * static_cast<size_t>(B) *
                                    static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim);
        if (suf_kv_elems > sp_kv_cap_elems_) {
            destroy_sp_decode_graph();
            if (d_sp_k_cache_) cudaFree(d_sp_k_cache_);
            if (d_sp_v_cache_) cudaFree(d_sp_v_cache_);
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_k_cache_, suf_kv_elems * sizeof(half)));
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_v_cache_, suf_kv_elems * sizeof(half)));
            sp_kv_cap_elems_ = suf_kv_elems;
        }

        // 组装 Packed 变长后缀元数据
        std::vector<int32_t> h_pack_toks;
        std::vector<int>     h_pack_pos;
        std::vector<int>     h_pack_req;
        std::vector<int>     h_pack_lpos;
        std::vector<int>     h_pack_slen;
        std::vector<int>     h_last_idx(static_cast<size_t>(B), -1);
        std::vector<int>     h_cur_slen(static_cast<size_t>(B), 0);

        for (int b = 0; b < B; ++b) {
            const auto& suf = suffixes[static_cast<size_t>(b)];
            const int   sb  = static_cast<int>(suf.size());
            out_result.suffix_tokens_total += sb;
            h_cur_slen[static_cast<size_t>(b)] = sb;
            for (int j = 0; j < sb; ++j) {
                h_pack_toks.push_back(suf[static_cast<size_t>(j)]);
                h_pack_pos.push_back(P + j);
                h_pack_req.push_back(b);
                h_pack_lpos.push_back(j);
                h_pack_slen.push_back(j + 1);
            }
            if (sb > 0) h_last_idx[static_cast<size_t>(b)] = static_cast<int>(h_pack_toks.size()) - 1;
        }
        const int total_S = static_cast<int>(h_pack_toks.size());

        const int max_T = std::max({P, total_S, B});
        if (!ensure_slot_buffers(base_compiled, max_T)) return false;
        if (!ensure_prefill_tokens(max_T)) return false;

        if (max_T > sp_meta_cap_) {
            destroy_sp_decode_graph();
            if (d_sp_pos_)   cudaFree(d_sp_pos_);
            if (d_sp_req_)   cudaFree(d_sp_req_);
            if (d_sp_lpos_)  cudaFree(d_sp_lpos_);
            if (d_sp_slen_)  cudaFree(d_sp_slen_);
            if (d_sp_last_)  cudaFree(d_sp_last_);
            if (d_sp_out_t_) cudaFree(d_sp_out_t_);
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_pos_,   static_cast<size_t>(max_T) * sizeof(int)));
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_req_,   static_cast<size_t>(max_T) * sizeof(int)));
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_lpos_,  static_cast<size_t>(max_T) * sizeof(int)));
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_slen_,  static_cast<size_t>(max_T) * sizeof(int)));
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_last_,  static_cast<size_t>(max_T) * sizeof(int)));
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_out_t_, static_cast<size_t>(max_T) * sizeof(int32_t)));
            sp_meta_cap_ = max_T;
        }
        const size_t logits_need = static_cast<size_t>(B) * static_cast<size_t>(cfg_n_vocab);
        if (logits_need > sp_logits_cap_) {
            destroy_sp_decode_graph();
            if (d_sp_logits_) cudaFree(d_sp_logits_);
            LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_logits_, logits_need * sizeof(float)));
            sp_logits_cap_ = logits_need;
        }

        // 通用 Cascade 前向步骤执行器（同时支持 Phase 2A Packed 后缀 Prefill 与 Phase 2B Batched Decode）
        const auto& suf_compiled = sp_compiled.suffix_compiled;
        const float attn_scale   = 1.0f / std::sqrt(static_cast<float>(head_dim));

        auto dispatch_q8_linear = [&](const DeviceWeight* w, const float* b_ptr,
                                      const std::string& in_slot, float* y_ptr, int T_cur) {
            if (prefill_q8_slot_ != in_slot || prefill_q8_L_ != T_cur) {
                const int total_blocks = T_cur * (w->in_dim >> 5);
                cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                    slot_bufs_.at(in_slot), d_act_qs_, d_act_d_, total_blocks);
                prefill_q8_slot_  = in_slot;
                prefill_q8_L_     = T_cur;
                prefill_q8_has_s_ = false;
            }
            const Q8GemmStrategy strat = policy_.select_q8_gemm(T_cur, w->out_dim, w->in_dim);
            if (strat == Q8GemmStrategy::WarpGemv128B) {
                const int warps   = policy_.gemv_warps_per_block(w->out_dim);
                const int grid_mv = (w->out_dim + warps - 1) / warps;
                if (policy_.has_int8_tc) {
                    cuda_kernels_sm80::gemv_q8_0_q8_1_blk32_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                        w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                } else {
                    cuda_kernels::gemv_q8_0_q8_1_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                        w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                }
            } else if (strat == Q8GemmStrategy::TensorCore64x32) {
                dim3 grid((w->out_dim + 63) / 64, (T_cur + 31) / 32);
                cuda_kernels_sm80::gemm_q8_0_q8_1_tc_64x32_sm80_kernel<<<grid, 128, 0, stream_>>>(
                    w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, T_cur, w->out_dim, w->in_dim);
            } else if (strat == Q8GemmStrategy::TensorCore64x64) {
                dim3 grid((w->out_dim + 63) / 64, (T_cur + 63) / 64);
                cuda_kernels_sm80::gemm_q8_0_q8_1_tc_64x64_sm80_kernel<<<grid, 256, 0, stream_>>>(
                    w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, T_cur, w->out_dim, w->in_dim);
            } else if (strat == Q8GemmStrategy::Dp4aSkinny32x16K64) {
                dim3 grid((w->out_dim + 31) / 32, (T_cur + 15) / 16);
                cuda_kernels_sm61::gemm_q8_0_q8_1_dp4a_32x16_k64_sm61_kernel<<<grid, 128, 0, stream_>>>(
                    w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, T_cur, w->out_dim, w->in_dim);
            } else {
                dim3 grid((w->out_dim + 63) / 64, (T_cur + 63) / 64);
                cuda_kernels_sm61::gemm_q8_0_q8_1_dp4a_64x64_sm61_kernel<<<grid, 256, 0, stream_>>>(
                    w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, T_cur, w->out_dim, w->in_dim);
            }
        };

        auto run_cascade_forward = [&](int T_in, bool gather_last_B) -> bool {
            const auto& ops      = suf_compiled.ir.ops;
            const int   slice_op = suf_compiled.prefill_last_token_slice_op;
            int         cur_T    = T_in;
            prefill_q8_slot_.clear();
            prefill_q8_L_     = 0;
            prefill_q8_has_s_ = false;

            for (const auto& step : suf_compiled.exec_plan) {
                if (gather_last_B && step.op_begin == slice_op && cur_T != B) {
                    for (const auto& sname : suf_compiled.slice_live_slots) {
                        const int dim = suf_compiled.slot_feature_dims.at(sname);
                        float* buf = slot_bufs_.at(sname);
                        // 借用 d_sp_logits_ 作为临时缓冲收集 B 行，再拷回 buf[0..B)
                        dim3 g((dim + 255) / 256, B);
                        cuda_kernels_sm61::gather_rows_f32_kernel<<<g, 256, 0, stream_>>>(
                            buf, d_sp_logits_, d_sp_last_, B, dim);
                        LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                            buf, d_sp_logits_, static_cast<size_t>(B) * static_cast<size_t>(dim) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream_));
                    }
                    cur_T = B;
                    prefill_q8_slot_.clear();
                    prefill_q8_L_     = 0;
                    prefill_q8_has_s_ = false;
                }

                if (step.kind == FusedStepKind::FusedResidualNorm) {
                    const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                    const auto& nn = ops[static_cast<size_t>(step.op_begin + 1)];
                    const DeviceWeight* wn = find_weight(nn.weight);
                    if (!wn) return false;
                    float* p_out = slot_bufs_.at(nr.out);
                    float* p_in0 = slot_bufs_.at(nr.in0);
                    float* p_in1 = slot_bufs_.at(nr.in1);
                    if (p_out != p_in0 && p_out == p_in1) std::swap(p_in0, p_in1);
                    if (p_out != p_in0) {
                        const int tot = cur_T * wn->in_dim;
                        cuda_kernels::ew_add_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, p_out, tot);
                        cuda_kernels_sm61::fused_residual_rmsnorm_quant_q8_1_prefill_kernel<<<cur_T, 256, 0, stream_>>>(
                            p_out, nullptr, wn->d_f32, slot_bufs_.at(nn.out), d_act_qs_, d_act_d_, cur_T, wn->in_dim, cfg_rms_eps);
                    } else {
                        cuda_kernels_sm61::fused_residual_rmsnorm_quant_q8_1_prefill_kernel<<<cur_T, 256, 0, stream_>>>(
                            p_in0, p_in1, wn->d_f32, slot_bufs_.at(nn.out), d_act_qs_, d_act_d_, cur_T, wn->in_dim, cfg_rms_eps);
                    }
                    prefill_q8_slot_  = nn.out;
                    prefill_q8_L_     = cur_T;
                    prefill_q8_has_s_ = false;
                    continue;
                }

                if (step.kind == FusedStepKind::FusedQKV) {
                    const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                    const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                    const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                    const DeviceWeight* wq = find_weight(nq.weight);
                    const DeviceWeight* wk = find_weight(nk.weight);
                    const DeviceWeight* wv = find_weight(nv.weight);
                    if (wq && wk && wv &&
                        wq->type == cuda_detail::GgmlTensorType::Q8_0 &&
                        wk->type == cuda_detail::GgmlTensorType::Q8_0 &&
                        wv->type == cuda_detail::GgmlTensorType::Q8_0 &&
                        (wq->in_dim & 31) == 0) {
                        if (prefill_q8_slot_ != nq.in0 || prefill_q8_L_ != cur_T) {
                            const int total_blocks = cur_T * (wq->in_dim >> 5);
                            cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                slot_bufs_.at(nq.in0), d_act_qs_, d_act_d_, total_blocks);
                            prefill_q8_slot_  = nq.in0;
                            prefill_q8_L_     = cur_T;
                            prefill_q8_has_s_ = false;
                        }
                        const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                        const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                        const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                        const int tot_rows = wq->out_dim + wk->out_dim + wv->out_dim;
                        const bool align64 = ((wq->out_dim & 63) == 0 && (wk->out_dim & 63) == 0 && (wv->out_dim & 63) == 0);
                        if (cur_T == 1) {
                            const int warps   = policy_.gemv_warps_per_block(tot_rows);
                            const int grid_mv = (tot_rows + warps - 1) / warps;
                            if (policy_.has_int8_tc) {
                                cuda_kernels_sm80::fused_qkv_q8_0_q8_1_blk32_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                                    wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                    wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                    wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                    d_act_qs_, d_act_d_,
                                    slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                    wq->in_dim);
                            } else {
                                cuda_kernels::fused_qkv_q8_0_q8_1_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                                    wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                    wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                    wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                    d_act_qs_, d_act_d_,
                                    slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                    wq->in_dim);
                            }
                        } else if (policy_.has_int8_tc && align64 && cur_T > 8 && cur_T <= 32) {
                            dim3 grid(tot_rows >> 6, (cur_T + 31) / 32);
                            cuda_kernels_sm80::fused_qkv_gemm_q8_0_q8_1_tc_64x32_sm80_kernel<<<grid, 128, 0, stream_>>>(
                                wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                d_act_qs_, d_act_d_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                cur_T, wq->in_dim);
                        } else if (policy_.has_int8_tc && align64 && cur_T > 32) {
                            dim3 grid(tot_rows >> 6, (cur_T + 63) / 64);
                            cuda_kernels_sm80::fused_qkv_gemm_q8_0_q8_1_tc_64x64_sm80_kernel<<<grid, 256, 0, stream_>>>(
                                wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                d_act_qs_, d_act_d_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                cur_T, wq->in_dim);
                        } else if (cur_T <= 16 && (wq->out_dim & 31) == 0 && (wk->out_dim & 31) == 0 && (wv->out_dim & 31) == 0) {
                            dim3 grid(tot_rows >> 5, 1);
                            cuda_kernels_sm61::fused_qkv_gemm_q8_0_q8_1_32x16_k64_sm61_kernel<<<grid, 128, 0, stream_>>>(
                                wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                d_act_qs_, d_act_d_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                cur_T, wq->in_dim);
                        } else if (cur_T > 16 && align64) {
                            dim3 grid(tot_rows >> 6, (cur_T + 63) / 64);
                            cuda_kernels_sm61::fused_qkv_gemm_q8_0_q8_1_64x64_sm61_kernel<<<grid, 256, 0, stream_>>>(
                                wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                d_act_qs_, d_act_d_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                cur_T, wq->in_dim);
                        } else {
                            dispatch_q8_linear(wq, bq, nq.in0, slot_bufs_.at(nq.out), cur_T);
                            dispatch_q8_linear(wk, bk, nk.in0, slot_bufs_.at(nk.out), cur_T);
                            dispatch_q8_linear(wv, bv, nv.in0, slot_bufs_.at(nv.out), cur_T);
                        }
                        continue;
                    }
                }

                if (step.kind == FusedStepKind::FusedRopeCache) {
                    const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                    const auto& nc = ops[static_cast<size_t>(step.op_begin + 1)];
                    const int layer = std::max(0, nc.layer_idx);
                    half* suf_k_layer = d_sp_k_cache_ + static_cast<size_t>(layer) * static_cast<size_t>(B) *
                                                        static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim);
                    const int total = cur_T * cfg_n_head_kv * (head_dim >> 1);
                    cuda_kernels_sm61::fused_rope_neox_cache_append_f16_packed_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(nr.in0), suf_k_layer, d_sp_pos_, d_sp_req_, d_sp_lpos_,
                        cur_T, S_cap, cfg_n_head_kv, head_dim, cfg_rope_base);
                    slot_cache_map_[nc.out] = {nc.weight, layer};
                    continue;
                }

                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    const auto& node = ops[static_cast<size_t>(oi)];
                    switch (node.op) {
                        case OpType::EMBEDDING: {
                            const DeviceWeight* w = find_weight(node.weight);
                            if (!w) return false;
                            dim3 grid((w->in_dim + 255) / 256, cur_T);
                            if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                                cuda_kernels::embedding_q8_0_soa_kernel<<<grid, 256, 0, stream_>>>(
                                    w->d_qs, w->d_scales, d_prefill_toks_, slot_bufs_.at(node.out), cur_T, w->in_dim);
                            } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                                cuda_kernels::embedding_q5_0_kernel<<<grid, 256, 0, stream_>>>(
                                    w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), cur_T, w->in_dim);
                            } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                                cuda_kernels::embedding_f16_kernel<<<grid, 256, 0, stream_>>>(
                                    w->d_f16, d_prefill_toks_, slot_bufs_.at(node.out), cur_T, w->in_dim);
                            } else if (w->type == cuda_detail::GgmlTensorType::BF16) {
                                cuda_kernels_sm80::embedding_bf16_kernel<<<grid, 256, 0, stream_>>>(
                                    w->d_bf16, d_prefill_toks_, slot_bufs_.at(node.out), cur_T, w->in_dim);
                            } else {
                                cuda_kernels::embedding_f32_kernel<<<grid, 256, 0, stream_>>>(
                                    w->d_f32, d_prefill_toks_, slot_bufs_.at(node.out), cur_T, w->in_dim);
                            }
                            prefill_q8_slot_.clear();
                            break;
                        }
                        case OpType::RMS_NORM: {
                            const DeviceWeight* w = find_weight(node.weight);
                            if (!w) return false;
                            cuda_kernels_sm61::fused_residual_rmsnorm_quant_q8_1_prefill_kernel<<<cur_T, 256, 0, stream_>>>(
                                slot_bufs_.at(node.in0), nullptr, w->d_f32,
                                slot_bufs_.at(node.out), d_act_qs_, d_act_d_, cur_T, w->in_dim, cfg_rms_eps);
                            prefill_q8_slot_  = node.out;
                            prefill_q8_L_     = cur_T;
                            prefill_q8_has_s_ = false;
                            break;
                        }
                        case OpType::LINEAR: {
                            const DeviceWeight* w = find_weight(node.weight);
                            if (!w) return false;
                            const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                            float* y_ptr = (node.out == "logits") ? d_sp_logits_ : slot_bufs_.at(node.out);
                            if (w->type == cuda_detail::GgmlTensorType::Q8_0 && (w->in_dim & 31) == 0) {
                                dispatch_q8_linear(w, b_ptr, node.in0, y_ptr, cur_T);
                            } else {
                                if (!run_single_op_prefill(node, suf_compiled.op_shapes[static_cast<size_t>(oi)], cur_T, 0)) return false;
                            }
                            if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                            break;
                        }
                        case OpType::ROPE_NEOX: {
                            const int dim = suf_compiled.slot_feature_dims.at(node.in0);
                            const int n_h = dim / head_dim;
                            const int total = cur_T * n_h * (head_dim >> 1);
                            cuda_kernels_sm61::rope_neox_packed_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                                d_sp_pos_, cur_T, n_h, head_dim, cfg_rope_base);
                            break;
                        }
                        case OpType::CACHE_APPEND: {
                            const int layer = std::max(0, node.layer_idx);
                            half* dst_layer = (node.weight.find('v') != std::string::npos)
                                ? (d_sp_v_cache_ + static_cast<size_t>(layer) * static_cast<size_t>(B) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim))
                                : (d_sp_k_cache_ + static_cast<size_t>(layer) * static_cast<size_t>(B) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim));
                            const int total = cur_T * kv_dim;
                            cuda_kernels_sm61::cache_append_f16_packed_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(node.in0), dst_layer, d_sp_req_, d_sp_lpos_, cur_T, S_cap, kv_dim);
                            slot_cache_map_[node.out] = {node.weight, layer};
                            break;
                        }
                        case OpType::CASCADE_GQA_ATTENTION: {
                            const int layer = std::max(0, slot_cache_map_.at(node.in1).second);
                            const half* pre_k = kc_pre.layer_ptr(layer);
                            const half* pre_v = vc_pre.layer_ptr(layer);
                            const half* suf_k = d_sp_k_cache_ + static_cast<size_t>(layer) * static_cast<size_t>(B) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim);
                            const half* suf_v = d_sp_v_cache_ + static_cast<size_t>(layer) * static_cast<size_t>(B) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim);
                            if (policy_.use_flash_cascade_2d(cur_T, P, cfg_n_head, cfg_n_head_kv, head_dim)) {
                                const int gqa_group      = cfg_n_head / cfg_n_head_kv;
                                const int total_Q_per_kv = cur_T * gqa_group;
                                dim3 grid((total_Q_per_kv + 31) / 32, cfg_n_head_kv);
                                cuda_kernels::gqa_attention_cascade_flash_2d_hd64_kernel<<<grid, 128, 0, stream_>>>(
                                    slot_bufs_.at(node.in0), pre_k, pre_v, suf_k, suf_v,
                                    d_sp_req_, d_sp_slen_, slot_bufs_.at(node.out),
                                    cur_T, P, S_cap, cfg_n_head, cfg_n_head_kv, attn_scale);
                            } else {
                                dim3 grid(cfg_n_head, cur_T);
                                if (head_dim == 64) {
                                    cuda_kernels_sm61::gqa_attention_cascade_f16_kernel<64><<<grid, 128, 0, stream_>>>(
                                        slot_bufs_.at(node.in0), pre_k, pre_v, suf_k, suf_v,
                                        d_sp_req_, d_sp_slen_, slot_bufs_.at(node.out),
                                        P, S_cap, cfg_n_head, cfg_n_head_kv, attn_scale);
                                } else {
                                    cuda_kernels_sm61::gqa_attention_cascade_f16_kernel<128><<<grid, 128, 0, stream_>>>(
                                        slot_bufs_.at(node.in0), pre_k, pre_v, suf_k, suf_v,
                                        d_sp_req_, d_sp_slen_, slot_bufs_.at(node.out),
                                        P, S_cap, cfg_n_head, cfg_n_head_kv, attn_scale);
                                }
                            }
                            if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                            break;
                        }
                        case OpType::SWIGLU: {
                            const int total_blocks = cur_T * (cfg_n_ff >> 5);
                            cuda_kernels_sm61::fused_swiglu_quant_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_qs_, d_act_d_, total_blocks);
                            prefill_q8_slot_  = node.out;
                            prefill_q8_L_     = cur_T;
                            prefill_q8_has_s_ = false;
                            break;
                        }
                        case OpType::RESIDUAL_ADD: {
                            const int n = cur_T * cfg_n_embd;
                            float* p_out = slot_bufs_.at(node.out);
                            float* p_in0 = slot_bufs_.at(node.in0);
                            float* p_in1 = slot_bufs_.at(node.in1);
                            if (p_out == p_in0) {
                                cuda_kernels::residual_add_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, n);
                            } else if (p_out == p_in1) {
                                cuda_kernels::residual_add_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in1, p_in0, n);
                            } else {
                                cuda_kernels::ew_add_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, p_out, n);
                            }
                            if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                            break;
                        }
                        case OpType::TOPK:
                        case OpType::MOE_DISPATCH:
                            return false;
                        default:
                            return false;
                    }
                }
            }
            cuda_kernels_sm61::argmax_batch_kernel<<<B, 256, 0, stream_>>>(d_sp_logits_, cfg_n_vocab, d_sp_out_t_);
            return true;
        };

        // 3. Phase 2A: Packed 变长后缀一次性批 Prefill
        std::vector<int32_t> cur_toks(static_cast<size_t>(B), prefix_next);
        if (total_S > 0) {
            auto ts0 = std::chrono::steady_clock::now();
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, h_pack_toks.data(), static_cast<size_t>(total_S) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_pos_,  h_pack_pos.data(),  static_cast<size_t>(total_S) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_req_,  h_pack_req.data(),  static_cast<size_t>(total_S) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_lpos_, h_pack_lpos.data(), static_cast<size_t>(total_S) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_slen_, h_pack_slen.data(), static_cast<size_t>(total_S) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_last_, h_last_idx.data(),  static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            if (!run_cascade_forward(total_S, /*gather_last_B=*/true)) return false;
            std::vector<int32_t> next_t(static_cast<size_t>(B));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(next_t.data(), d_sp_out_t_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto ts1 = std::chrono::steady_clock::now();
            out_result.suffix_prefill_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            for (int b = 0; b < B; ++b) {
                if (!suffixes[static_cast<size_t>(b)].empty()) cur_toks[static_cast<size_t>(b)] = next_t[static_cast<size_t>(b)];
            }
        }

        std::vector<bool> finished(static_cast<size_t>(B), false);
        int active_cnt = 0;
        for (int b = 0; b < B; ++b) {
            const int32_t t0 = cur_toks[static_cast<size_t>(b)];
            if (max_new_tokens <= 0 || is_stop(t0)) {
                finished[static_cast<size_t>(b)] = true;
                out_result.finish_reasons[static_cast<size_t>(b)] = (max_new_tokens <= 0) ? "length" : "stop";
            } else {
                out_result.token_ids[static_cast<size_t>(b)].push_back(t0);
                out_result.completion_tokens_total += 1;
                active_cnt += 1;
            }
        }

        // 4. Phase 2B: Batched Hydragen Cascade Decode + CUDA Graph（单次发射 + 设备端步进）
        if (max_new_tokens > 1 && active_cnt > 0) {
            std::vector<int> h_dec_req(static_cast<size_t>(B));
            std::vector<int> h_dec_pos(static_cast<size_t>(B));
            std::vector<int> h_dec_lpos(static_cast<size_t>(B));
            std::vector<int> h_dec_slen(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const int lp = h_cur_slen[static_cast<size_t>(b)];
                h_dec_req[static_cast<size_t>(b)]  = b;
                h_dec_pos[static_cast<size_t>(b)]  = P + lp;
                h_dec_lpos[static_cast<size_t>(b)] = lp;
                h_dec_slen[static_cast<size_t>(b)] = lp + 1;
            }
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_prefill_toks_, cur_toks.data(), static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_req_,  h_dec_req.data(),  static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_pos_,  h_dec_pos.data(),  static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_lpos_, h_dec_lpos.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, stream_));
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(d_sp_slen_, h_dec_slen.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice, stream_));

            // 捕获或复用 Batched Decode CUDA Graph（含 Cascade Forward + sp_decode_step_advance_kernel）
            if (!sp_decode_graph_exec_ || sp_graph_B_ != B || sp_graph_P_ != P ||
                sp_graph_S_cap_ != S_cap || sp_graph_ops_ != suf_compiled.ir.ops.size()) {
                destroy_sp_decode_graph();
                LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
                LLMOO_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                const bool cap_ok = run_cascade_forward(B, /*gather_last_B=*/false);
                if (cap_ok) {
                    cuda_kernels_sm61::sp_decode_step_advance_kernel<<<(B + 63) / 64, 64, 0, stream_>>>(
                        d_prefill_toks_, d_sp_out_t_, d_sp_pos_, d_sp_lpos_, d_sp_slen_, B, S_cap);
                }
                const cudaError_t cap_err = cudaStreamEndCapture(stream_, &sp_decode_graph_);
                if (!cap_ok || cap_err != cudaSuccess || !sp_decode_graph_) {
                    destroy_sp_decode_graph();
                    return false;
                }
                LLMOO_CUDA_CHECK(cudaGraphInstantiate(&sp_decode_graph_exec_, sp_decode_graph_, nullptr, nullptr, 0));
                sp_graph_B_     = B;
                sp_graph_P_     = P;
                sp_graph_S_cap_ = S_cap;
                sp_graph_ops_   = suf_compiled.ir.ops.size();
            }

            const bool has_stop_cond = (eos_id >= 0 || bos_id >= 0 || !eos_ids.empty());
            auto td0 = std::chrono::steady_clock::now();
            if (!has_stop_cond) {
                // 定长无早停模式：全异步连发所有 Graph 步骤，零中间同步，末尾一次性回拷历史
                const int    n_steps   = max_new_tokens - 1;
                const size_t hist_need = static_cast<size_t>(n_steps) * static_cast<size_t>(B);
                if (hist_need > sp_tok_hist_cap_) {
                    if (d_sp_tok_hist_) cudaFree(d_sp_tok_hist_);
                    LLMOO_CUDA_CHECK(cudaMalloc(&d_sp_tok_hist_, hist_need * sizeof(int32_t)));
                    sp_tok_hist_cap_ = hist_need;
                }
                for (int step = 0; step < n_steps; ++step) {
                    LLMOO_CUDA_CHECK(cudaGraphLaunch(sp_decode_graph_exec_, stream_));
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                        d_sp_tok_hist_ + static_cast<size_t>(step) * static_cast<size_t>(B),
                        d_sp_out_t_, static_cast<size_t>(B) * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream_));
                }
                std::vector<int32_t> h_hist(hist_need);
                LLMOO_CUDA_CHECK(cudaMemcpyAsync(h_hist.data(), d_sp_tok_hist_, hist_need * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int step = 0; step < n_steps; ++step) {
                    for (int b = 0; b < B; ++b) {
                        out_result.token_ids[static_cast<size_t>(b)].push_back(h_hist[static_cast<size_t>(step) * static_cast<size_t>(B) + b]);
                        out_result.completion_tokens_total += 1;
                    }
                }
            } else {
                // 带 EOS 早停模式：每步单次 Graph 发射 + 轻量回读 B 个 token
                for (int step = 1; step < max_new_tokens && active_cnt > 0; ++step) {
                    LLMOO_CUDA_CHECK(cudaGraphLaunch(sp_decode_graph_exec_, stream_));
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(cur_toks.data(), d_sp_out_t_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                    LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));

                    for (int b = 0; b < B; ++b) {
                        if (finished[static_cast<size_t>(b)]) continue;
                        const int32_t tok = cur_toks[static_cast<size_t>(b)];
                        if (is_stop(tok)) {
                            finished[static_cast<size_t>(b)] = true;
                            out_result.finish_reasons[static_cast<size_t>(b)] = "stop";
                            active_cnt -= 1;
                        } else {
                            out_result.token_ids[static_cast<size_t>(b)].push_back(tok);
                            out_result.completion_tokens_total += 1;
                        }
                    }
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            out_result.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        }
        for (int b = 0; b < B; ++b) {
            if (!finished[static_cast<size_t>(b)]) {
                out_result.finish_reasons[static_cast<size_t>(b)] = "length";
            }
        }
        return true;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (weights_.empty()) return false;
        out_tensors.clear();
        out_tensors.reserve(weights_.size());
        for (const auto& kv : weights_) {
            const auto& dw = kv.second;
            std::vector<float> host(dw.numel);
            if (dw.type == cuda_detail::GgmlTensorType::F32 && dw.d_f32) {
                cudaMemcpy(host.data(), dw.d_f32, dw.numel * sizeof(float), cudaMemcpyDeviceToHost);
            } else if (dw.type == cuda_detail::GgmlTensorType::F16 && dw.d_f16) {
                std::vector<half> h16(dw.numel);
                cudaMemcpy(h16.data(), dw.d_f16, dw.numel * sizeof(half), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < dw.numel; ++i) host[i] = __half2float(h16[i]);
            } else if (dw.type == cuda_detail::GgmlTensorType::BF16 && dw.d_bf16) {
                std::vector<uint16_t> hbf(dw.numel);
                cudaMemcpy(hbf.data(), dw.d_bf16, dw.numel * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < dw.numel; ++i) {
                    uint32_t bits = static_cast<uint32_t>(hbf[i]) << 16;
                    std::memcpy(&host[i], &bits, sizeof(float));
                }
            } else if ((dw.type == cuda_detail::GgmlTensorType::Q5_0 ||
                        dw.type == cuda_detail::GgmlTensorType::Q4_0 ||
                        dw.type == cuda_detail::GgmlTensorType::Q4_K ||
                        dw.type == cuda_detail::GgmlTensorType::Q6_K) && dw.d_raw && dw.raw_bytes > 0) {
                io::RawTensorData rt;
                rt.name  = dw.name;
                rt.dims  = dw.dims;
                rt.dtype = cuda_detail::ggml_tensor_type_to_dtype(dw.type);
                rt.bytes.resize(dw.raw_bytes);
                cudaMemcpy(rt.bytes.data(), dw.d_raw, dw.raw_bytes, cudaMemcpyDeviceToHost);
                if (!io::decode_tensor_f32(rt, host)) continue;
            } else {
                continue;
            }
            out_tensors.push_back(io::ExportTensorF32{dw.name, dw.dims, std::move(host)});
        }
        return !out_tensors.empty();
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        std::vector<std::vector<float>>          host_bufs;
        std::vector<cuda_detail::GgufWriteTensor> wt;
        host_bufs.reserve(weights_.size());
        wt.reserve(weights_.size());

        for (const auto& kv : weights_) {
            const auto& dw = kv.second;
            if (dw.type != cuda_detail::GgmlTensorType::F32 || !dw.d_f32) continue;
            host_bufs.emplace_back(dw.numel);
            cudaMemcpy(host_bufs.back().data(), dw.d_f32, dw.numel * sizeof(float), cudaMemcpyDeviceToHost);
            wt.push_back({dw.name, dw.dims, host_bufs.back().data(), dw.numel});
        }
        return cuda_detail::write_gguf_f32(gguf_path, cfg, wt);
    }

private:
    const DeviceWeight* find_weight(const std::string& name) const {
        auto it = weights_.find(name);
        if (it != weights_.end()) return &it->second;
        if (name == "output.weight") {
            auto emb = weights_.find("token_embd.weight");
            if (emb != weights_.end()) return &emb->second;
        }
        return nullptr;
    }

    bool ensure_prefill_tokens(int L) {
        if (d_prefill_toks_cap_ >= L) return true;
        destroy_sp_decode_graph();
        if (d_prefill_toks_) cudaFree(d_prefill_toks_);
        if (!cuda_alloc_or_managed(&d_prefill_toks_, static_cast<size_t>(L) * sizeof(int32_t))) return false;
        d_prefill_toks_cap_ = L;
        return true;
    }

    bool ensure_slot_buffers(const CompiledIR& compiled, int L) {
        if (slot_alloc_L_ >= L && !slot_bufs_.empty() &&
            slot_alloc_ir_ops_ == compiled.ir.ops.size() &&
            slot_alloc_slots_ == compiled.slot_feature_dims.size() &&
            slot_alloc_phys_elems_ == compiled.total_phys_buf_elems_per_tok) {
            return true;
        }
        // 若缓冲需要扩容或切换了 CompiledIR，必须失效已捕获的 CUDA Graph（因地址会变）
        if (slot_alloc_L_ > 0) destroy_decode_graph();

        for (float* p : phys_bufs_) if (p) cudaFree(p);
        phys_bufs_.clear();
        slot_bufs_.clear();

        int max_dim = std::max(cfg_.get_int("n_embd", 0), cfg_.get_int("n_ff", 0));
        for (const auto& kv : compiled.slot_feature_dims) {
            if (kv.first != "logits" && kv.second > 0) {
                max_dim = std::max(max_dim, kv.second);
            }
        }
        slot_dims_cache_ = compiled.slot_feature_dims;
        if (!compiled.phys_buf_dims.empty() && !compiled.slot_to_phys_buf.empty()) {
            const int logits_phys = compiled.slot_to_phys_buf.count("logits")
                                        ? compiled.slot_to_phys_buf.at("logits")
                                        : -1;
            phys_bufs_.resize(compiled.phys_buf_dims.size(), nullptr);
            for (size_t b = 0; b < compiled.phys_buf_dims.size(); ++b) {
                const int dim = compiled.phys_buf_dims[b];
                if (static_cast<int>(b) != logits_phys) {
                    max_dim = std::max(max_dim, dim);
                }
                const int rows = (static_cast<int>(b) == logits_phys && compiled.prefill_last_token_slice_op >= 0) ? 1 : L;
                if (!cuda_alloc_or_managed(&phys_bufs_[b], static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float))) return false;
            }
            for (const auto& kv : compiled.slot_to_phys_buf) {
                slot_bufs_[kv.first] = phys_bufs_[static_cast<size_t>(kv.second)];
            }

            // Unmapped slots are fused-internal temporaries (e.g. gate & up inside FusedGateUp*,
            // rope_out inside FusedRopeCache, lin_out inside FusedLinearResidual) whose lifetimes
            // are strictly confined to a single FusedStep when Prefill executes constituent ops.
            // Share a small per-step scratch pool across all layers instead of O(n_layers) buffers.
            std::vector<int> step_scratch_dims;
            std::vector<std::pair<std::string, size_t>> step_slot_assign;
            std::unordered_set<std::string> assigned_unmapped;
            for (const auto& step : compiled.exec_plan) {
                size_t local_idx = 0;
                auto bind_unmapped = [&](const std::string& s) {
                    if (s.empty() || s == "tokens" || s == "inputs") return;
                    if (slot_bufs_.count(s) || assigned_unmapped.count(s)) return;
                    auto dit = compiled.slot_feature_dims.find(s);
                    if (dit == compiled.slot_feature_dims.end() || dit->second <= 0) return;
                    if (local_idx >= step_scratch_dims.size()) {
                        step_scratch_dims.push_back(dit->second);
                    } else {
                        step_scratch_dims[local_idx] = std::max(step_scratch_dims[local_idx], dit->second);
                    }
                    step_slot_assign.emplace_back(s, local_idx);
                    assigned_unmapped.insert(s);
                    if (s != "logits") max_dim = std::max(max_dim, dit->second);
                    ++local_idx;
                };
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    const auto& op = compiled.ir.ops[static_cast<size_t>(oi)];
                    bind_unmapped(op.out);
                    bind_unmapped(op.out2);
                    for (const auto& eo : op.extra_outs) bind_unmapped(eo);
                }
            }
            std::vector<float*> step_scratch_ptrs(step_scratch_dims.size(), nullptr);
            for (size_t i = 0; i < step_scratch_dims.size(); ++i) {
                if (!cuda_alloc_or_managed(&step_scratch_ptrs[i],
                                           static_cast<size_t>(L) * static_cast<size_t>(step_scratch_dims[i]) * sizeof(float))) {
                    return false;
                }
                phys_bufs_.push_back(step_scratch_ptrs[i]);
            }
            for (const auto& [sname, sidx] : step_slot_assign) {
                slot_bufs_[sname] = step_scratch_ptrs[sidx];
            }

            // Fallback: share a single buffer for any remaining dead/unreferenced slots
            int dead_max_dim = 0;
            for (const auto& kv : compiled.slot_feature_dims) {
                if (slot_bufs_.find(kv.first) == slot_bufs_.end() && kv.second > 0) {
                    dead_max_dim = std::max(dead_max_dim, kv.second);
                }
            }
            if (dead_max_dim > 0) {
                float* dead_ptr = nullptr;
                if (!cuda_alloc_or_managed(&dead_ptr, static_cast<size_t>(L) * static_cast<size_t>(dead_max_dim) * sizeof(float))) {
                    return false;
                }
                phys_bufs_.push_back(dead_ptr);
                for (const auto& kv : compiled.slot_feature_dims) {
                    if (slot_bufs_.find(kv.first) == slot_bufs_.end()) {
                        slot_bufs_[kv.first] = dead_ptr;
                    }
                }
            }
        } else {
            for (const auto& kv : compiled.slot_feature_dims) {
                const int dim = kv.second;
                if (kv.first != "logits") {
                    max_dim = std::max(max_dim, dim);
                }
                const int rows = (kv.first == "logits" && compiled.prefill_last_token_slice_op >= 0) ? 1 : L;
                float* ptr = nullptr;
                if (!cuda_alloc_or_managed(&ptr, static_cast<size_t>(rows) * static_cast<size_t>(dim) * sizeof(float))) return false;
                phys_bufs_.push_back(ptr);
                slot_bufs_[kv.first] = ptr;
            }
        }

        const size_t q8_need = static_cast<size_t>(L) * static_cast<size_t>(pad_up(max_dim, 32));
        if (q8_need > static_cast<size_t>(q8_act_cap_)) {
            if (d_act_qs_) cudaFree(d_act_qs_);
            if (d_act_d_)  cudaFree(d_act_d_);
            if (d_act_s_)  cudaFree(d_act_s_);
            if (!cuda_alloc_or_managed(&d_act_qs_, q8_need * sizeof(int8_t)) ||
                !cuda_alloc_or_managed(&d_act_d_,  (q8_need / 32) * sizeof(float)) ||
                !cuda_alloc_or_managed(&d_act_s_,  (q8_need / 32) * sizeof(float))) return false;
            q8_act_cap_ = static_cast<int>(q8_need);
        }
        // Split-K FlashDecoding Decode workspace (up to 16 splits * max_heads * (2 + 256) floats <= ~1 MB)
        const int max_nh = std::max(64, cfg_.get_int("n_head", 32));
        const size_t sk_need = static_cast<size_t>(max_nh) * 16u * (2u + 256u);
        if (sk_need > d_splitk_elems_) {
            if (d_splitk_buf_) cudaFree(d_splitk_buf_);
            if (!cuda_alloc_or_managed(&d_splitk_buf_, sk_need * sizeof(float))) return false;
            d_splitk_elems_ = sk_need;
        }
        // Persistent Split-K GEMV partial buffer (covers 8 splits * max_dim for high-SM HBM latency hiding)
        const size_t gemv_sk_need = 8u * static_cast<size_t>(std::max({1024, max_dim, policy_.sm_count * 4}));
        if (gemv_sk_need > d_gemv_splitk_elems_) {
            if (d_gemv_splitk_) cudaFree(d_gemv_splitk_);
            if (!cuda_alloc_or_managed(&d_gemv_splitk_, gemv_sk_need * sizeof(float))) return false;
            d_gemv_splitk_elems_ = gemv_sk_need;
        }
        // Reusable Prefill FP16 activation cache buffer + pre-warm scratch buffers & cuBLASLt module cache
        if (policy_.has_fp16_tc && q8_need > d_act_f16_elems_) {
            if (d_act_f16_) cudaFree(d_act_f16_);
            if (!cuda_alloc_or_managed(&d_act_f16_, q8_need * sizeof(half))) return false;
            d_act_f16_elems_ = q8_need;
        }
        if (L > 1 && policy_.has_fp16_tc) {
            const size_t pre_w = std::min(policy_.prefill_tile_f16_elems(), static_cast<size_t>(16ULL << 20));
            if (pre_w > d_fp16_buf_elems_) {
                if (d_fp16_buf_) cudaFree(d_fp16_buf_);
                if (!cuda_alloc_or_managed(&d_fp16_buf_, pre_w * sizeof(half))) return false;
                d_fp16_buf_elems_ = pre_w;
            }
            const size_t pre_tmp = std::min(static_cast<size_t>(L) * static_cast<size_t>(max_dim) * 2u, static_cast<size_t>(16ULL << 20));
            if (pre_tmp > d_prefill_tmp_elems_) {
                if (d_prefill_tmp_) cudaFree(d_prefill_tmp_);
                if (!cuda_alloc_or_managed(&d_prefill_tmp_, pre_tmp * sizeof(float))) return false;
                d_prefill_tmp_elems_ = pre_tmp;
            }
            const int nh    = std::max(1, cfg_.get_int("n_head", 1));
            const int nhkv  = std::max(1, cfg_.get_int("n_head_kv", nh));
            const int cfg_hd = cfg_.get_int("head_dim", 0);
            const int hd    = (cfg_hd > 0) ? cfg_hd : std::max(64, cfg_.get_int("n_embd", 64) / nh);
            const int n_ctx = std::max(L, cfg_.get_int("n_ctx", L));
            const int bq_m  = std::min(L, 256);
            const int kv_pm = pad_up(std::min(n_ctx, 2048), 8);
            const size_t att_f16_need = 2u * static_cast<size_t>(nhkv) * kv_pm * hd +
                                        static_cast<size_t>(bq_m) * nh * hd +
                                        static_cast<size_t>(bq_m) * nh * kv_pm;
            if (att_f16_need > d_attn_f16_elems_ && att_f16_need <= (64ULL << 20)) {
                if (d_attn_f16_) cudaFree(d_attn_f16_);
                if (!cuda_alloc_or_managed(&d_attn_f16_, att_f16_need * sizeof(half))) return false;
                d_attn_f16_elems_ = att_f16_need;
            }
            const size_t att_f32_need = static_cast<size_t>(bq_m) * nh * kv_pm +
                                        ((nhkv > 1) ? (static_cast<size_t>(bq_m) * nh * hd) : 0u);
            if (att_f32_need > d_attn_tmp_elems_ && att_f32_need <= (32ULL << 20)) {
                if (d_attn_tmp_) cudaFree(d_attn_tmp_);
                if (!cuda_alloc_or_managed(&d_attn_tmp_, att_f32_need * sizeof(float))) return false;
                d_attn_tmp_elems_ = att_f32_need;
            }
            if (!cublas_warmed_ && d_fp16_buf_ && d_act_f16_ && d_prefill_tmp_ &&
                d_fp16_buf_elems_ >= 64u * 64u && d_act_f16_elems_ >= 64u * 64u && d_prefill_tmp_elems_ >= 64u * 64u) {
                const int w_emb = std::max(64, std::min(cfg_.get_int("n_embd", 256), 2048));
                const int w_ff  = std::max(64, std::min(cfg_.get_int("n_ff", 256), 8192));
                const int w_qkv = std::max(64, std::min(w_emb + 2 * nhkv * hd, 4096));
                const int w_n   = std::min(L, 32);
                const size_t clr_f16 = std::min(d_act_f16_elems_, static_cast<size_t>(std::max(64 * 64, w_n * w_ff)));
                const size_t clr_tmp = std::min(d_prefill_tmp_elems_, static_cast<size_t>(std::max(64 * 64, w_n * std::max(w_qkv, w_ff))));
                cudaMemsetAsync(d_fp16_buf_, 0, std::min(d_fp16_buf_elems_, static_cast<size_t>(64u * 64u)) * sizeof(half), stream_);
                cudaMemsetAsync(d_act_f16_, 0, clr_f16 * sizeof(half), stream_);
                cudaMemsetAsync(d_prefill_tmp_, 0, clr_tmp * sizeof(float), stream_);
                const float one_f = 1.0f, zero_f = 0.0f;
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &one_f,
                             d_fp16_buf_, CUDA_R_16F, 64, d_act_f16_, CUDA_R_16F, 64, &zero_f,
                             d_prefill_tmp_, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &one_f,
                             d_fp16_buf_, CUDA_R_16F, 64, d_act_f16_, CUDA_R_16F, 64, &one_f,
                             d_prefill_tmp_, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &one_f,
                             d_fp16_buf_, CUDA_R_16F, 64, d_act_f16_, CUDA_R_16F, 64, &zero_f,
                             reinterpret_cast<half*>(d_prefill_tmp_), CUDA_R_16F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &one_f,
                                           d_fp16_buf_, CUDA_R_16F, 64, 4096, d_act_f16_, CUDA_R_16F, 64, 4096, &zero_f,
                                           d_prefill_tmp_, CUDA_R_32F, 64, 4096, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &one_f,
                                           d_fp16_buf_, CUDA_R_16F, 64, 4096, d_act_f16_, CUDA_R_16F, 64, 4096, &zero_f,
                                           d_prefill_tmp_, CUDA_R_32F, 64, 4096, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                // Pre-load model-dimension cuBLASLt cubins (QKV, GateUp F16-out, tall-K Split-K Down beta=1) once outside timed/profiled runs
                if (static_cast<size_t>(w_qkv) * w_emb <= d_fp16_buf_elems_ &&
                    static_cast<size_t>(w_n) * w_emb <= d_act_f16_elems_ &&
                    static_cast<size_t>(w_n) * w_qkv <= d_prefill_tmp_elems_) {
                    cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, w_qkv, w_n, w_emb, &one_f,
                                 d_fp16_buf_, CUDA_R_16F, w_emb, d_act_f16_, CUDA_R_16F, w_emb, &zero_f,
                                 d_prefill_tmp_, CUDA_R_32F, w_qkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                if (static_cast<size_t>(w_emb) * w_ff <= d_fp16_buf_elems_ &&
                    static_cast<size_t>(w_n) * w_ff <= d_act_f16_elems_ &&
                    static_cast<size_t>(w_n) * w_emb <= d_prefill_tmp_elems_) {
                    cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, w_emb, w_n, w_ff, &one_f,
                                 d_fp16_buf_, CUDA_R_16F, w_ff, d_act_f16_, CUDA_R_16F, w_ff, &one_f,
                                 d_prefill_tmp_, CUDA_R_32F, w_emb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                if (static_cast<size_t>(2 * w_ff) * w_emb <= d_fp16_buf_elems_ &&
                    static_cast<size_t>(w_n) * w_emb <= d_act_f16_elems_ &&
                    static_cast<size_t>(w_n) * w_ff <= d_prefill_tmp_elems_) {
                    cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * w_ff, w_n, w_emb, &one_f,
                                 d_fp16_buf_, CUDA_R_16F, w_emb, d_act_f16_, CUDA_R_16F, w_emb, &zero_f,
                                 reinterpret_cast<half*>(d_prefill_tmp_), CUDA_R_16F, 2 * w_ff, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                cudaStreamSynchronize(stream_);
                cublas_warmed_ = true;
            }
        }
        slot_alloc_L_          = L;
        slot_alloc_ir_ops_     = compiled.ir.ops.size();
        slot_alloc_slots_      = compiled.slot_feature_dims.size();
        slot_alloc_phys_elems_ = compiled.total_phys_buf_elems_per_tok;
        return true;
    }

    void destroy_sp_decode_graph() {
        if (sp_decode_graph_exec_) { cudaGraphExecDestroy(sp_decode_graph_exec_); sp_decode_graph_exec_ = nullptr; }
        if (sp_decode_graph_)      { cudaGraphDestroy(sp_decode_graph_);          sp_decode_graph_      = nullptr; }
        sp_graph_B_     = 0;
        sp_graph_P_     = 0;
        sp_graph_S_cap_ = 0;
        sp_graph_ops_   = 0;
    }

    void destroy_decode_graph() {
        if (decode_graph_exec_argmax_) { cudaGraphExecDestroy(decode_graph_exec_argmax_); decode_graph_exec_argmax_ = nullptr; }
        if (decode_graph_argmax_)      { cudaGraphDestroy(decode_graph_argmax_);          decode_graph_argmax_      = nullptr; }
        if (decode_graph_exec_logits_) { cudaGraphExecDestroy(decode_graph_exec_logits_); decode_graph_exec_logits_ = nullptr; }
        if (decode_graph_logits_)      { cudaGraphDestroy(decode_graph_logits_);          decode_graph_logits_      = nullptr; }
        captured_ir_ops_ = 0;
        destroy_sp_decode_graph();
    }

    bool ensure_decode_graph(const CompiledIR& compiled, bool with_argmax) {
        cudaGraphExec_t& exec_ref = with_argmax ? decode_graph_exec_argmax_ : decode_graph_exec_logits_;
        cudaGraph_t&     graph_ref = with_argmax ? decode_graph_argmax_     : decode_graph_logits_;
        refresh_kernel_choices(compiled);
        if (exec_ref && captured_ir_ops_ == compiled.ir.ops.size() && captured_kc_hash_ == kc_hash_) return true;

        if (exec_ref)  { cudaGraphExecDestroy(exec_ref); exec_ref  = nullptr; }
        if (graph_ref) { cudaGraphDestroy(graph_ref);    graph_ref = nullptr; }

        LLMOO_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        const bool ok = emit_decode_plan(compiled, with_argmax);
        cudaError_t end_err = cudaStreamEndCapture(stream_, &graph_ref);
        if (!ok || end_err != cudaSuccess || !graph_ref) {
            if (graph_ref) { cudaGraphDestroy(graph_ref); graph_ref = nullptr; }
            return false;
        }
        LLMOO_CUDA_CHECK(cudaGraphInstantiate(&exec_ref, graph_ref, nullptr, nullptr, 0));
        captured_ir_ops_  = compiled.ir.ops.size();
        captured_kc_hash_ = kc_hash_;
        return true;
    }

    bool run_decode_graph_or_eager(const CompiledIR& compiled, bool run_argmax) {
        if (ensure_decode_graph(compiled, run_argmax)) {
            cudaGraphExec_t exec = run_argmax ? decode_graph_exec_argmax_ : decode_graph_exec_logits_;
            LLMOO_CUDA_CHECK(cudaGraphLaunch(exec, stream_));
            return true;
        }
        return emit_decode_plan(compiled, run_argmax);
    }

    cuda_st_quant::CudaStHwInfo st_quant_hw_info() const noexcept {
        return cuda_st_quant::CudaStHwInfo::from_device_prop(prop_);
    }

    bool st_quant_use_mmq(const DeviceWeight* w, int curL) const noexcept {
        if (!w || !w->has_st_quant() || curL <= 1 || (w->in_dim & 31) != 0) return false;
        if (!st_quant::st_quant_is_affine(w->st_q.format)) return false;
        if (w->is_host_mapped && curL > 128 && policy_.has_fp16_tc) return false;
        return (curL <= 64 || !policy_.has_fp16_tc);
    }

    static bool st_quant_fp8_scales_match(const st_quant::StQuantDesc& a,
                                          const st_quant::StQuantDesc& b) noexcept {
        return a.scale_rows == b.scale_rows && a.scale_cols == b.scale_cols &&
               a.blk_r == b.blk_r && a.blk_c == b.blk_c;
    }

    bool launch_rope_3d(const OpNode& node, const OpShapeInfo& sh,
                        const float* x_ptr, float* y_ptr, int rows, int batch_B) {
        const int hd = (sh.head_dim > 0) ? sh.head_dim : std::max(1, cfg_.get_int("head_dim", 64));
        const int nh = (sh.n_head > 0) ? sh.n_head : std::max(1, sh.in0_dim / hd);
        const int rope_dims = static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary));
        if (rope_dims < 6) {
            if (y_ptr != x_ptr) {
                LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                    y_ptr, x_ptr,
                    static_cast<size_t>(rows) * static_cast<size_t>(nh * hd) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            return true;
        }
        const int B = std::max(1, batch_B);
        const int L_per_b = (B > 1 && (rows % B) == 0) ? (rows / B) : rows;
        const int inner_dim = nh * hd;
        if (node.attr.rope_dim_t < 0 && inner_dim >= 6 && (inner_dim & 1) == 0) {
            // Exact Lightricks LTX-Video inner-dim centered 3D RoPE
            int T = (node.attr.in_t > 0) ? node.attr.in_t : std::max(1, cfg_.get_int("grid_t", 1));
            if (T > L_per_b) T = 1;
            const int hw_len = std::max(1, L_per_b / std::max(1, T));
            int H = (node.attr.in_h > 0) ? node.attr.in_h : cfg_.get_int("grid_h", 0);
            int W = (node.attr.in_w > 0) ? node.attr.in_w : cfg_.get_int("grid_w", 0);
            if (H <= 0 && W <= 0) {
                H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw_len)))));
                W = std::max(1, hw_len / H);
            } else if (H <= 0) {
                H = std::max(1, hw_len / std::max(1, W));
            } else if (W <= 0) {
                W = std::max(1, hw_len / std::max(1, H));
            }
            const int total_pairs = inner_dim >> 1;
            const int n_freqs     = inner_dim / 6;
            const int pad_pairs   = total_pairs - 3 * n_freqs;
            const int thw         = std::max(1, T * H * W);
            const int hw_g        = std::max(1, H * W);
            const float rbase     = (sh.rope_base > 0.0f) ? sh.rope_base : cfg_.get_float("rope_base", 10000.0f);
            const float st_sc     = (node.attr.rope_scale_t > 0.0f) ? node.attr.rope_scale_t : 1.0f;
            const float sh_sc     = (node.attr.rope_scale_h > 0.0f) ? node.attr.rope_scale_h : 1.0f;
            const float sw_sc     = (node.attr.rope_scale_w > 0.0f) ? node.attr.rope_scale_w : 1.0f;
            auto fbits = [](float v) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; };
            const Rope3dCacheKey key{L_per_b, T, H, W, -inner_dim, -1, -1,
                                     fbits(rbase), fbits(st_sc), fbits(sh_sc), fbits(sw_sc), nullptr};
            auto it = rope3d_cache_.find(key);
            if (it == rope3d_cache_.end()) {
                if (rope3d_cache_.size() >= 16u) {
                    for (auto& kv : rope3d_cache_) kv.second.free_dev();
                    rope3d_cache_.clear();
                }
                std::vector<double> indices(static_cast<size_t>(n_freqs));
                constexpr double kHalfPi = 1.57079632679489661923;
                for (int k = 0; k < n_freqs; ++k) {
                    const double frac = (n_freqs > 1) ? (static_cast<double>(k) / static_cast<double>(n_freqs - 1)) : 0.0;
                    indices[static_cast<size_t>(k)] = std::pow(static_cast<double>(rbase), frac) * kHalfPi;
                }
                const size_t tab_elems = static_cast<size_t>(L_per_b) * static_cast<size_t>(total_pairs);
                std::vector<float> h_cos(tab_elems, 1.0f), h_sin(tab_elems, 0.0f);
                for (int i = 0; i < L_per_b; ++i) {
                    const int pf  = i % thw;
                    const int it_ = pf / hw_g;
                    const int rem = pf % hw_g;
                    const int ih  = rem / W;
                    const int iw  = rem % W;
                    const double s_coord[3] = {
                        2.0 * (static_cast<double>(it_) * static_cast<double>(st_sc)) - 1.0,
                        2.0 * (static_cast<double>(ih)  * static_cast<double>(sh_sc)) - 1.0,
                        2.0 * (static_cast<double>(iw)  * static_cast<double>(sw_sc)) - 1.0,
                    };
                    float* ct = h_cos.data() + static_cast<size_t>(i) * static_cast<size_t>(total_pairs);
                    float* st = h_sin.data() + static_cast<size_t>(i) * static_cast<size_t>(total_pairs);
                    for (int k = 0; k < n_freqs; ++k) {
                        const double freq = indices[static_cast<size_t>(k)];
                        for (int a = 0; a < 3; ++a) {
                            const int p = pad_pairs + 3 * k + a;
                            const double ang = freq * s_coord[a];
                            ct[p] = static_cast<float>(std::cos(ang));
                            st[p] = static_cast<float>(std::sin(ang));
                        }
                    }
                }
                Rope3dCacheEntry entry;
                if (!cuda_alloc_or_managed(&entry.d_cos, tab_elems * sizeof(float)) ||
                    !cuda_alloc_or_managed(&entry.d_sin, tab_elems * sizeof(float))) {
                    entry.free_dev();
                    return false;
                }
                LLMOO_CUDA_CHECK(cudaMemcpy(entry.d_cos, h_cos.data(), tab_elems * sizeof(float), cudaMemcpyHostToDevice));
                LLMOO_CUDA_CHECK(cudaMemcpy(entry.d_sin, h_sin.data(), tab_elems * sizeof(float), cudaMemcpyHostToDevice));
                it = rope3d_cache_.emplace(key, entry).first;
            }
            const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(total_pairs);
            cuda_kernels::rope_3d_inner_interleaved_f32_kernel<<<(total + 255u) / 256u, 256, 0, stream_>>>(
                x_ptr, y_ptr, it->second.d_cos, it->second.d_sin,
                rows, L_per_b, inner_dim);
            return true;
        }
        int d_t = 0, d_h = 0, d_w = 0;
        if (node.attr.rope_dim_t > 0 || node.attr.rope_dim_h > 0 || node.attr.rope_dim_w > 0) {
            d_t = std::max(0, node.attr.rope_dim_t) & ~1;
            d_h = std::max(0, node.attr.rope_dim_h) & ~1;
            d_w = std::max(0, node.attr.rope_dim_w) & ~1;
            if (d_t + d_h + d_w > rope_dims) {
                d_h = 2 * (rope_dims / 6);
                d_w = 2 * (rope_dims / 6);
                d_t = (rope_dims - d_h - d_w) & ~1;
            }
        } else {
            d_h = 2 * (rope_dims / 6);
            d_w = 2 * (rope_dims / 6);
            d_t = (rope_dims - d_h - d_w) & ~1;
        }
        int T = (node.attr.in_t > 0) ? node.attr.in_t : std::max(1, cfg_.get_int("grid_t", 1));
        if (T > L_per_b) T = 1;
        const int hw_len = std::max(1, L_per_b / std::max(1, T));
        int H = (node.attr.in_h > 0) ? node.attr.in_h : cfg_.get_int("grid_h", 0);
        int W = (node.attr.in_w > 0) ? node.attr.in_w : cfg_.get_int("grid_w", 0);
        if (H <= 0 && W <= 0) {
            H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw_len)))));
            W = std::max(1, hw_len / H);
        } else if (H <= 0) {
            H = std::max(1, hw_len / std::max(1, W));
        } else if (W <= 0) {
            W = std::max(1, hw_len / std::max(1, H));
        }
        const int ht = d_t / 2, hh = d_h / 2, hw_d = d_w / 2;
        const int total_half = ht + hh + hw_d;
        const int thw  = std::max(1, T * H * W);
        const int hw_g = std::max(1, H * W);
        const float rbase = (sh.rope_base > 0.0f) ? sh.rope_base : cfg_.get_float("rope_base", 10000.0f);
        const float st_sc = (node.attr.rope_scale_t > 0.0f) ? node.attr.rope_scale_t : 1.0f;
        const float sh_sc = (node.attr.rope_scale_h > 0.0f) ? node.attr.rope_scale_h : 1.0f;
        const float sw_sc = (node.attr.rope_scale_w > 0.0f) ? node.attr.rope_scale_w : 1.0f;
        const DeviceWeight* fw = (!node.weight.empty()) ? find_weight(node.weight) : nullptr;
        const float* fw_ptr = (fw && fw->d_f32) ? fw->d_f32 : nullptr;

        auto fbits = [](float v) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; };
        const Rope3dCacheKey key{L_per_b, T, H, W, d_t, d_h, d_w,
                                 fbits(rbase), fbits(st_sc), fbits(sh_sc), fbits(sw_sc), fw_ptr};
        auto it = rope3d_cache_.find(key);
        if (it == rope3d_cache_.end()) {
            if (rope3d_cache_.size() >= 16u) {
                for (auto& kv : rope3d_cache_) kv.second.free_dev();
                rope3d_cache_.clear();
            }
            std::vector<float> h_freqs;
            if (fw && fw->d_f32 && fw->numel > 0) {
                h_freqs.resize(fw->numel);
                cudaMemcpy(h_freqs.data(), fw->d_f32, fw->numel * sizeof(float), cudaMemcpyDeviceToHost);
            }
            auto make_inv = [&](int d_a, std::vector<double>& out_f) {
                const int ha = d_a / 2;
                out_f.resize(static_cast<size_t>(ha));
                for (int j = 0; j < ha; ++j) {
                    double f = std::pow(static_cast<double>(rbase), -2.0 * j / d_a);
                    if (static_cast<size_t>(j) < h_freqs.size() && h_freqs[static_cast<size_t>(j)] != 0.0f) {
                        f /= static_cast<double>(h_freqs[static_cast<size_t>(j)]);
                    }
                    out_f[static_cast<size_t>(j)] = f;
                }
            };
            std::vector<double> ft, fh, fw_v;
            make_inv(d_t, ft); make_inv(d_h, fh); make_inv(d_w, fw_v);
            const size_t tab_elems = static_cast<size_t>(L_per_b) * static_cast<size_t>(total_half);
            std::vector<float> h_cos(tab_elems), h_sin(tab_elems);
            for (int i = 0; i < L_per_b; ++i) {
                const int pf = i % thw;
                const double pt = static_cast<double>(pf / hw_g) * static_cast<double>(st_sc);
                const int rem = pf % hw_g;
                const double ph = static_cast<double>(rem / W) * static_cast<double>(sh_sc);
                const double pw = static_cast<double>(rem % W) * static_cast<double>(sw_sc);
                float* ct = h_cos.data() + static_cast<size_t>(i) * static_cast<size_t>(total_half);
                float* st = h_sin.data() + static_cast<size_t>(i) * static_cast<size_t>(total_half);
                for (int j = 0; j < ht; ++j)   { ct[j]           = static_cast<float>(std::cos(pt * ft[j]));   st[j]           = static_cast<float>(std::sin(pt * ft[j])); }
                for (int j = 0; j < hh; ++j)   { ct[ht + j]      = static_cast<float>(std::cos(ph * fh[j]));   st[ht + j]      = static_cast<float>(std::sin(ph * fh[j])); }
                for (int j = 0; j < hw_d; ++j) { ct[ht + hh + j] = static_cast<float>(std::cos(pw * fw_v[j])); st[ht + hh + j] = static_cast<float>(std::sin(pw * fw_v[j])); }
            }
            Rope3dCacheEntry entry;
            if (!cuda_alloc_or_managed(&entry.d_cos, tab_elems * sizeof(float)) ||
                !cuda_alloc_or_managed(&entry.d_sin, tab_elems * sizeof(float))) {
                entry.free_dev();
                return false;
            }
            LLMOO_CUDA_CHECK(cudaMemcpy(entry.d_cos, h_cos.data(), tab_elems * sizeof(float), cudaMemcpyHostToDevice));
            LLMOO_CUDA_CHECK(cudaMemcpy(entry.d_sin, h_sin.data(), tab_elems * sizeof(float), cudaMemcpyHostToDevice));
            it = rope3d_cache_.emplace(key, entry).first;
        }
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(nh) * static_cast<size_t>(hd >> 1);
        cuda_kernels::rope_3d_table_f32_kernel<<<(total + 255u) / 256u, 256, 0, stream_>>>(
            x_ptr, y_ptr, it->second.d_cos, it->second.d_sin,
            rows, L_per_b, nh, hd, d_t, d_h, d_w, node.attr.rope_interleaved);
        return true;
    }

    // ------------------------------------------------------------------------
    // Decode 执行流（L == 1，按 CompiledIR::exec_plan 执行融合算子，可被 CUDA Graph 捕获）
    // ------------------------------------------------------------------------
    bool emit_decode_plan(const CompiledIR& compiled, bool with_argmax, std::vector<double>* out_step_us = nullptr) {
        refresh_kernel_choices(compiled);
        const auto& ops = compiled.ir.ops;
        std::string q8_ready_slot; // 当前 d_act_qs_/d_act_d_ 中缓存的已量化槽位名

        bool has_q4_weights = false;
        for (const auto& kv : weights_) {
            if (kv.second.type == cuda_detail::GgmlTensorType::Q4_0 ||
                kv.second.type == cuda_detail::GgmlTensorType::Q4_K ||
                (kv.second.has_st_quant() && st_quant::st_quant_is_affine(kv.second.st_q.format))) {
                has_q4_weights = true;
                break;
            }
        }
        float* d_act_s_opt = has_q4_weights ? d_act_s_ : nullptr;
        auto rmsnorm_decode_threads = [](int D) -> int {
            if (D <= 8192 && (D & 3) == 0) {
                return std::min(1024, std::max(256, ((D + 255) / 256) * 256));
            }
            return 256;
        };

        auto ensure_q8_act = [&](const std::string& slot, int dim) {
            if (q8_ready_slot == slot) return;
            const int n_blocks = dim >> 5;
            const int warps_per_blk = 4;
            const int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
            cuda_kernels::quantize_f32_to_q8_1_kernel<<<grid, warps_per_blk * 32, 0, stream_>>>(
                slot_bufs_.at(slot), d_act_qs_, d_act_d_, n_blocks, d_act_s_opt);
            q8_ready_slot = slot;
        };

        auto launch_gemv = [&](const OpNode& node, const float* residual = nullptr, const std::string* override_out = nullptr) -> bool {
            const DeviceWeight* w = find_weight(node.weight);
            if (!w) return false;
            const float* b_ptr = nullptr;
            if (!node.bias.empty()) {
                if (const DeviceWeight* bw = find_weight(node.bias)) b_ptr = bw->d_f32;
            }
            const std::string& out_slot = override_out ? *override_out : node.out;
            float* out_ptr = slot_bufs_.at(out_slot);
            if (w->has_st_quant()) {
                const auto sw = cuda_st_quant::CudaStQuantWeight::from_desc(w->st_q, w->d_raw, w->d_scales);
                if (st_quant::st_quant_is_affine(w->st_q.format)) {
                    ensure_q8_act(node.in0, w->in_dim);
                }
                cuda_st_quant::launch_st_quant_gemv(
                    sw, b_ptr, residual,
                    d_act_qs_, d_act_d_, d_act_s_, slot_bufs_.at(node.in0),
                    out_ptr, st_quant_hw_info(), d_gemv_splitk_, d_gemv_splitk_elems_, stream_);
                if (q8_ready_slot == out_slot) q8_ready_slot.clear();
                return true;
            }
            // 编译期选择（Pass 7）：覆盖 warps/block、每 row warp 数与 Split-K 因子；未选择时沿用 CudaArchPolicy
            const std::string* kv = kernel_for_node(node, 1);
            int  kv_warps = 0, kv_nw_row = 0, kv_sk = 0;
            if (kv) {
                if (*kv == "cuda.gemv.w1")           { kv_warps = 1; kv_nw_row = 1; kv_sk = 1; }
                else if (*kv == "cuda.gemv.w2")      { kv_warps = 2; kv_nw_row = 1; kv_sk = 1; }
                else if (*kv == "cuda.gemv.w4")      { kv_warps = 4; kv_nw_row = 1; kv_sk = 1; }
                else if (*kv == "cuda.gemv.splitk2") { kv_nw_row = 1; kv_sk = 2; }
                else if (*kv == "cuda.gemv.splitk4") { kv_nw_row = 1; kv_sk = 4; }
                else if (*kv == "cuda.gemv.splitk8") { kv_nw_row = 1; kv_sk = 8; }
                else if (*kv == "cuda.gemv.mwrow2")  { kv_nw_row = 2; kv_sk = 1; }
                else if (*kv == "cuda.gemv.mwrow4")  { kv_nw_row = 4; kv_sk = 1; }
            }
            const int warps = (kv_warps > 0) ? kv_warps : policy_.gemv_warps_per_block(w->out_dim);
            const int grid  = (w->out_dim + warps - 1) / warps;

            const int qkind = ggml_to_quant_kind(w->type);
            if (qkind >= 0 && (w->in_dim & 31) == 0) {
                ensure_q8_act(node.in0, w->in_dim);
                const bool is_kq = (qkind == cuda_kernels::QK_Q4_K || qkind == cuda_kernels::QK_Q6_K);
                const int nw_row = (kv_nw_row > 0) ? kv_nw_row : policy_.gemv_warps_per_row(w->out_dim, w->in_dim, is_kq);
                const int sk = (nw_row >= 2) ? 1 : ((kv_sk > 0) ? kv_sk : policy_.gemv_split_k(w->out_dim, w->in_dim, is_kq));
                if (nw_row >= 2) {
                    if (qkind == cuda_kernels::QK_Q8_0) {
                        cuda_kernels::gemv_quant_mw_row_kernel<cuda_kernels::QK_Q8_0><<<w->out_dim, nw_row * 32, 0, stream_>>>(
                            w->d_qs, w->d_scales, nullptr, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                    } else if (qkind == cuda_kernels::QK_Q4_0) {
                        cuda_kernels::gemv_quant_mw_row_kernel<cuda_kernels::QK_Q4_0><<<w->out_dim, nw_row * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                    } else if (qkind == cuda_kernels::QK_Q5_0) {
                        cuda_kernels::gemv_quant_mw_row_kernel<cuda_kernels::QK_Q5_0><<<w->out_dim, nw_row * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                    } else if (qkind == cuda_kernels::QK_Q4_K) {
                        cuda_kernels::gemv_quant_mw_row_kernel<cuda_kernels::QK_Q4_K><<<w->out_dim, nw_row * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                    } else {
                        cuda_kernels::gemv_quant_mw_row_kernel<cuda_kernels::QK_Q6_K><<<w->out_dim, nw_row * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                    }
                } else if (sk >= 2 && d_gemv_splitk_ &&
                    static_cast<size_t>(sk) * static_cast<size_t>(w->out_dim) <= d_gemv_splitk_elems_) {
                    dim3 sk_grid(grid, sk);
                    if (qkind == cuda_kernels::QK_Q8_0) {
                        cuda_kernels::gemv_quant_splitk_part_kernel<cuda_kernels::QK_Q8_0><<<sk_grid, warps * 32, 0, stream_>>>(
                            w->d_qs, w->d_scales, nullptr, d_act_qs_, d_act_d_, d_act_s_, d_gemv_splitk_, w->out_dim, w->in_dim, sk);
                    } else if (qkind == cuda_kernels::QK_Q4_0) {
                        cuda_kernels::gemv_quant_splitk_part_kernel<cuda_kernels::QK_Q4_0><<<sk_grid, warps * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, d_act_qs_, d_act_d_, d_act_s_, d_gemv_splitk_, w->out_dim, w->in_dim, sk);
                    } else if (qkind == cuda_kernels::QK_Q5_0) {
                        cuda_kernels::gemv_quant_splitk_part_kernel<cuda_kernels::QK_Q5_0><<<sk_grid, warps * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, d_act_qs_, d_act_d_, d_act_s_, d_gemv_splitk_, w->out_dim, w->in_dim, sk);
                    } else if (qkind == cuda_kernels::QK_Q4_K) {
                        cuda_kernels::gemv_quant_splitk_part_kernel<cuda_kernels::QK_Q4_K><<<sk_grid, warps * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, d_act_qs_, d_act_d_, d_act_s_, d_gemv_splitk_, w->out_dim, w->in_dim, sk);
                    } else {
                        cuda_kernels::gemv_quant_splitk_part_kernel<cuda_kernels::QK_Q6_K><<<sk_grid, warps * 32, 0, stream_>>>(
                            nullptr, nullptr, w->d_raw, d_act_qs_, d_act_d_, d_act_s_, d_gemv_splitk_, w->out_dim, w->in_dim, sk);
                    }
                    cuda_kernels::gemv_splitk_reduce_kernel<<<(w->out_dim + 255) / 256, 256, 0, stream_>>>(
                        d_gemv_splitk_, b_ptr, residual, out_ptr, w->out_dim, sk);
                } else if (qkind == cuda_kernels::QK_Q8_0) {
                    cuda_kernels::gemv_q8_0_q8_1_res_kernel<<<grid, warps * 32, 0, stream_>>>(
                        w->d_qs, w->d_scales, b_ptr, residual, d_act_qs_, d_act_d_, out_ptr, w->out_dim, w->in_dim);
                } else if (qkind == cuda_kernels::QK_Q4_0) {
                    cuda_kernels::gemv_q4_0_q8_1_kernel<<<grid, warps * 32, 0, stream_>>>(
                        w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                } else if (qkind == cuda_kernels::QK_Q5_0) {
                    cuda_kernels::gemv_q5_0_q8_1_kernel<<<grid, warps * 32, 0, stream_>>>(
                        w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, out_ptr, w->out_dim, w->in_dim);
                } else if (qkind == cuda_kernels::QK_Q4_K) {
                    cuda_kernels::gemv_q4_k_q8_1_kernel<<<grid, warps * 32, 0, stream_>>>(
                        w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, d_act_s_, out_ptr, w->out_dim, w->in_dim);
                } else if (w->in_dim >= 2048 && kv_warps == 0) {
                    cuda_kernels::gemv_q6_k_q8_1_mw4_kernel<<<w->out_dim, 128, 0, stream_>>>(
                        w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, out_ptr, w->out_dim, w->in_dim);
                } else {
                    cuda_kernels::gemv_q6_k_q8_1_kernel<<<grid, warps * 32, 0, stream_>>>(
                        w->d_raw, b_ptr, residual, d_act_qs_, d_act_d_, out_ptr, w->out_dim, w->in_dim);
                }
            } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                cuda_kernels::gemv_f16_kernel<<<grid, warps * 32, 0, stream_>>>(
                    w->d_f16, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim, residual);
            } else if (w->type == cuda_detail::GgmlTensorType::BF16) {
                cuda_kernels_sm80::gemv_bf16_kernel<<<grid, warps * 32, 0, stream_>>>(
                    w->d_bf16, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim, residual);
            } else {
                cuda_kernels::gemv_f32_kernel<<<grid, warps * 32, 0, stream_>>>(
                    w->d_f32, b_ptr, slot_bufs_.at(node.in0), out_ptr, w->out_dim, w->in_dim, residual);
            }
            if (q8_ready_slot == out_slot) q8_ready_slot.clear();
            return true;
        };

        // Universal FusedOutputHeadArgmax pattern detector (when with_argmax == true):
        // Matches terminal LINEAR -> [optional SCALE] -> [optional LOGIT_SOFTCAP] -> "logits"
        int          fused_head_step   = -1;
        int          fused_head_op_idx = -1;
        const float* tail_scale_w      = nullptr;
        float        tail_scale_f      = 1.0f;
        float        tail_softcap      = 0.0f;
        if (with_argmax && decode_fuse_lmhead_argmax_ && !compiled.exec_plan.empty() && d_arg_vals_ && d_arg_idxs_) {
            int         idx    = static_cast<int>(compiled.exec_plan.size()) - 1;
            std::string target = "logits";
            bool        ok_tail = true;
            if (idx >= 0 && compiled.exec_plan[static_cast<size_t>(idx)].kind == FusedStepKind::SingleOp) {
                const int opi = compiled.exec_plan[static_cast<size_t>(idx)].op_begin;
                const auto& op = ops[static_cast<size_t>(opi)];
                const auto& sh = compiled.op_shapes[static_cast<size_t>(opi)];
                if (op.op == OpType::LOGIT_SOFTCAP && op.out == target) {
                    tail_softcap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                    target       = op.in0;
                    --idx;
                }
            }
            if (idx >= 0 && compiled.exec_plan[static_cast<size_t>(idx)].kind == FusedStepKind::SingleOp) {
                const int opi = compiled.exec_plan[static_cast<size_t>(idx)].op_begin;
                const auto& op = ops[static_cast<size_t>(opi)];
                const auto& sh = compiled.op_shapes[static_cast<size_t>(opi)];
                if (op.op == OpType::SCALE && op.out == target) {
                    tail_scale_w = (!op.weight.empty() && find_weight(op.weight)) ? find_weight(op.weight)->d_f32 : nullptr;
                    tail_scale_f = sh.scale;
                    target       = op.in0;
                    --idx;
                }
            }
            if (ok_tail && idx >= 0 && compiled.exec_plan[static_cast<size_t>(idx)].kind == FusedStepKind::SingleOp) {
                const int opi = compiled.exec_plan[static_cast<size_t>(idx)].op_begin;
                const auto& op = ops[static_cast<size_t>(opi)];
                if (op.op == OpType::LINEAR && op.out == target) {
                    const DeviceWeight* w = find_weight(op.weight);
                    if (w && w->out_dim >= 256) {
                        const int qk = ggml_to_quant_kind(w->type);
                        if (w->has_st_quant() ||
                            (qk >= 0 && (w->in_dim & 31) == 0) ||
                            w->type == cuda_detail::GgmlTensorType::F16 ||
                            w->type == cuda_detail::GgmlTensorType::F32) {
                            fused_head_step   = idx;
                            fused_head_op_idx = opi;
                        }
                    }
                }
            }
        }

        const int   cfg_hd     = cfg_.get_int("head_dim", 0);
        const int   head_dim   = (cfg_hd > 0) ? cfg_hd : (cfg_.get_int("n_embd", 0) / std::max(1, cfg_.get_int("n_head", 1)));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int   n_plan     = static_cast<int>(compiled.exec_plan.size());
        const int   plan_limit = (fused_head_step >= 0) ? fused_head_step : n_plan;

        auto slot_read_after_op = [&](int after_op_idx, const std::string& slot) -> bool {
            if (slot.empty() || slot == "logits") return true;
            for (int k = after_op_idx + 1; k < static_cast<int>(ops.size()); ++k) {
                const auto& nk = ops[static_cast<size_t>(k)];
                if (nk.in0 == slot || nk.in1 == slot || nk.in2 == slot) return true;
            }
            return false;
        };

        const bool do_step_ev = (out_step_us != nullptr && n_plan > 0);
        struct DecodeEventPool {
            std::vector<cudaEvent_t> evs;
            ~DecodeEventPool() {
                for (auto e : evs) if (e) cudaEventDestroy(e);
            }
        } dec_ev_pool;
        std::vector<std::pair<int, int>> step_spans;
        if (do_step_ev) {
            dec_ev_pool.evs.resize(static_cast<size_t>(n_plan) + 1u, nullptr);
            for (auto& e : dec_ev_pool.evs) cudaEventCreate(&e);
            step_spans.reserve(static_cast<size_t>(n_plan));
            cudaEventRecord(dec_ev_pool.evs[0], stream_);
        }
        struct DecodeStepEventGuard {
            bool active;
            int  s_begin;
            int& s_cur;
            cudaStream_t stream;
            std::vector<cudaEvent_t>& evs;
            std::vector<std::pair<int, int>>& spans;
            ~DecodeStepEventGuard() {
                if (active) {
                    const size_t idx = spans.size();
                    if (idx + 1u < evs.size()) {
                        cudaEventRecord(evs[idx + 1u], stream);
                        spans.emplace_back(s_begin, s_cur);
                    }
                }
            }
        };

        for (int step_i = 0; step_i < plan_limit; ++step_i) {
            DecodeStepEventGuard step_guard{do_step_ev, step_i, step_i, stream_, dec_ev_pool.evs, step_spans};
            const auto& step = compiled.exec_plan[static_cast<size_t>(step_i)];

            // Universal IR-Topology Fusion A: Sandwich PostRMSNorm(branch->tmp) + FusedResidualNorm(x+=tmp, PreRMSNorm(x->y))
            if (step.kind == FusedStepKind::SingleOp && step_i + 1 < plan_limit) {
                const auto& next_step = compiled.exec_plan[static_cast<size_t>(step_i + 1)];
                if (next_step.kind == FusedStepKind::FusedResidualNorm) {
                    const auto& npost = ops[static_cast<size_t>(step.op_begin)];
                    const auto& spost = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                    const auto& nres  = ops[static_cast<size_t>(next_step.op_begin)];
                    const auto& npre  = ops[static_cast<size_t>(next_step.op_begin + 1)];
                    const auto& spre  = compiled.op_shapes[static_cast<size_t>(next_step.op_begin + 1)];
                    if (npost.op == OpType::RMS_NORM && !npost.weight.empty() && !npre.weight.empty()) {
                        const DeviceWeight* wpost = find_weight(npost.weight);
                        const DeviceWeight* wpre  = find_weight(npre.weight);
                        const int slot_dim = (spost.in0_dim > 0) ? spost.in0_dim : (wpost ? wpost->in_dim : 0);
                        if (wpost && wpre && wpost->in_dim == wpre->in_dim && wpost->in_dim == slot_dim &&
                            (wpost->in_dim & 31) == 0 &&
                            (nres.in0 == npost.out || nres.in1 == npost.out) &&
                            !slot_read_after_op(next_step.op_begin, npost.out)) {
                            const std::string& x_slot = (nres.in0 == npost.out) ? nres.in1 : nres.in0;
                            float* px_out = slot_bufs_.at(nres.out);
                            float* px_in  = slot_bufs_.at(x_slot);
                            if (px_out == px_in) {
                                const int D = wpost->in_dim;
                                const int n_thr = rmsnorm_decode_threads(D);
                                const float eps_post = (spost.eps > 0.0f) ? spost.eps : cfg_.get_float("rms_eps", 1e-6f);
                                const float eps_pre  = (spre.eps  > 0.0f) ? spre.eps  : cfg_.get_float("rms_eps", 1e-6f);
                                cuda_kernels::fused_postnorm_res_prenorm_quant_decode_kernel<<<1, n_thr, 0, stream_>>>(
                                    px_in, slot_bufs_.at(npost.in0), wpost->d_f32, wpre->d_f32,
                                    slot_bufs_.at(npre.out), d_act_qs_, d_act_d_, d_act_s_opt,
                                    D, eps_post, npost.attr.add_one_weight, eps_pre, npre.attr.add_one_weight);
                                q8_ready_slot = npre.out;
                                ++step_i; // consumed both step_i and step_i + 1!
                                continue;
                            }
                        }
                    }
                }
            }

            // Universal IR-Topology Fusion B: Q/K optional per-head RMSNorm + Q-RoPE + K-RoPE-Cache + V-Cache (1 launch!)
            if (step_i + 2 < plan_limit) {
                int         qn_op = -1, kn_op = -1, qr_op = -1, krc_step = -1, vc_op = -1;
                std::string q_src, q_dst, k_src, v_src;
                int         end_s = step_i;
                bool        ok_qk = true;
                for (int s = step_i; s < std::min(plan_limit, step_i + 5); ++s) {
                    const auto& st = compiled.exec_plan[static_cast<size_t>(s)];
                    if (st.kind == FusedStepKind::FusedRopeCache && krc_step < 0) {
                        krc_step = s;
                        end_s = s + 1;
                    } else if (st.kind == FusedStepKind::SingleOp) {
                        const auto& nd = ops[static_cast<size_t>(st.op_begin)];
                        if (nd.op == OpType::RMS_NORM && !nd.weight.empty()) {
                            const DeviceWeight* wn = find_weight(nd.weight);
                            const auto& shn = compiled.op_shapes[static_cast<size_t>(st.op_begin)];
                            if (!wn || wn->in_dim <= 0 || shn.in0_dim < wn->in_dim || (shn.in0_dim % wn->in_dim) != 0 || wn->in_dim > 512) {
                                break;
                            }
                            if (qn_op < 0) { qn_op = st.op_begin; end_s = s + 1; }
                            else if (kn_op < 0) { kn_op = st.op_begin; end_s = s + 1; }
                            else break;
                        } else if (nd.op == OpType::ROPE_NEOX && qr_op < 0) {
                            qr_op = st.op_begin;
                            end_s = s + 1;
                        } else if ((nd.op == OpType::CACHE_APPEND || nd.op == OpType::CACHE_RING) && vc_op < 0) {
                            vc_op = st.op_begin;
                            end_s = s + 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                    if (qr_op >= 0 && krc_step >= 0 && vc_op >= 0) break;
                }
                if (ok_qk && qr_op >= 0 && krc_step >= 0 && vc_op >= 0) {
                    const auto& n_qr  = ops[static_cast<size_t>(qr_op)];
                    const auto& s_qr  = compiled.op_shapes[static_cast<size_t>(qr_op)];
                    const auto& st_k  = compiled.exec_plan[static_cast<size_t>(krc_step)];
                    const auto& n_kr  = ops[static_cast<size_t>(st_k.op_begin)];
                    const auto& n_kc  = ops[static_cast<size_t>(st_k.op_begin + 1)];
                    const auto& s_kr  = compiled.op_shapes[static_cast<size_t>(st_k.op_begin)];
                    const auto& n_vc  = ops[static_cast<size_t>(vc_op)];
                    const auto& s_vc  = compiled.op_shapes[static_cast<size_t>(vc_op)];

                    const int cur_hd  = s_qr.head_dim;
                    const int cur_nhq = s_qr.n_head;
                    const int cur_nhk = (s_kr.n_head > 0) ? s_kr.n_head : s_kr.n_head_kv;
                    const int cur_hd_k = (s_kr.head_dim > 0) ? s_kr.head_dim : cur_hd;
                    const float rbase_q = (s_qr.rope_base > 0.0f) ? s_qr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                    const float rbase_k = (s_kr.rope_base > 0.0f) ? s_kr.rope_base : cfg_.get_float("rope_base", 1000000.0f);

                    // Match optional Q/K head norms to n_qr.in0 and n_kr.in0
                    const OpNode* qnorm_nd = nullptr;
                    const OpShapeInfo* qnorm_sh = nullptr;
                    const OpNode* knorm_nd = nullptr;
                    const OpShapeInfo* knorm_sh = nullptr;
                    int matched_norms = 0;
                    int total_norms   = (qn_op >= 0 ? 1 : 0) + (kn_op >= 0 ? 1 : 0);
                    for (int nop : {qn_op, kn_op}) {
                        if (nop < 0) continue;
                        const auto& nn = ops[static_cast<size_t>(nop)];
                        if (nn.out == n_qr.in0 && !qnorm_nd && !slot_read_after_op(qr_op, nn.out)) {
                            qnorm_nd = &nn; qnorm_sh = &compiled.op_shapes[static_cast<size_t>(nop)]; ++matched_norms;
                        } else if (nn.out == n_kr.in0 && !knorm_nd && !slot_read_after_op(st_k.op_begin, nn.out)) {
                            knorm_nd = &nn; knorm_sh = &compiled.op_shapes[static_cast<size_t>(nop)]; ++matched_norms;
                        }
                    }

                    const auto& dck = caches_.at(n_kc.weight);
                    const auto& dcv = caches_.at(n_vc.weight);
                    if (matched_norms == total_norms &&
                        cur_hd > 0 && cur_hd <= 512 && cur_hd == cur_hd_k &&
                        cur_nhq > 0 && cur_nhk > 0 &&
                        dcv.spec.feature_dim == cur_nhk * cur_hd &&
                        rbase_q == rbase_k &&
                        n_qr.weight == n_kr.weight &&
                        n_qr.attr.rope_rotary == n_kr.attr.rope_rotary &&
                        n_qr.attr.rope_interleaved == n_kr.attr.rope_interleaved &&
                        !n_qr.attr.rope_3d && !n_kr.attr.rope_3d &&
                        (!qnorm_nd || find_weight(qnorm_nd->weight)->in_dim == cur_hd) &&
                        (!knorm_nd || find_weight(knorm_nd->weight)->in_dim == cur_hd)) {
                        const int layer_k = std::max(0, n_kc.layer_idx);
                        const int layer_v = std::max(0, n_vc.layer_idx);
                        half* k_layer_ptr = dck.layer_ptr(layer_k);
                        half* v_layer_ptr = dcv.layer_ptr(layer_v);
                        const float* wqn  = qnorm_nd ? find_weight(qnorm_nd->weight)->d_f32 : nullptr;
                        const float* wkn  = knorm_nd ? find_weight(knorm_nd->weight)->d_f32 : nullptr;
                        const float eps_q = (qnorm_sh && qnorm_sh->eps > 0.0f) ? qnorm_sh->eps : cfg_.get_float("rms_eps", 1e-6f);
                        const float eps_k = (knorm_sh && knorm_sh->eps > 0.0f) ? knorm_sh->eps : cfg_.get_float("rms_eps", 1e-6f);
                        const float* rf_ptr = (!n_qr.weight.empty() && find_weight(n_qr.weight)) ? find_weight(n_qr.weight)->d_f32 : nullptr;
                        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * n_qr.attr.rope_rotary));
                        const int rlen_k = (n_kc.op == OpType::CACHE_RING) ? ((n_kc.attr.ring_len > 0) ? n_kc.attr.ring_len : dck.spec.length) : 0;
                        const int rlen_v = (n_vc.op == OpType::CACHE_RING) ? ((s_vc.ring_len > 0) ? s_vc.ring_len : dcv.spec.length) : 0;
                        const std::string& q_in_slot = qnorm_nd ? qnorm_nd->in0 : n_qr.in0;
                        const std::string& k_in_slot = knorm_nd ? knorm_nd->in0 : n_kr.in0;
                        float* pq_in  = slot_bufs_.at(q_in_slot);
                        float* pq_out = slot_bufs_.at(n_qr.out);
                        float* pk_in  = slot_bufs_.at(k_in_slot);
                        float* pv_in  = slot_bufs_.at(n_vc.in0);
                        const int blk_t = (cur_hd <= 64) ? 64 : 128;
                        const bool q_out_aliases_kv = (pq_out == pk_in || pq_out == pv_in);
                        if (!q_out_aliases_kv) {
                            const int grid_h = cur_nhq + cur_nhk + cur_nhk;
                            cuda_kernels::fused_qk_norm_rope_kv_cache_decode_kernel<<<grid_h, blk_t, 0, stream_>>>(
                                pq_in, pq_out, pk_in, k_layer_ptr, pv_in, v_layer_ptr,
                                wqn, wkn,
                                eps_q, qnorm_nd ? qnorm_nd->attr.add_one_weight : false,
                                eps_k, knorm_nd ? knorm_nd->attr.add_one_weight : false,
                                cur_nhq, cur_nhk, cur_hd, d_dec_pos_, rbase_q, rf_ptr, rope_dim,
                                rlen_k, rlen_v, n_qr.attr.rope_interleaved, 0);
                        } else {
                            // Physical buffer aliasing (e.g. IR liveness reused k_in/v_in buffer for q_out):
                            // run K+V cache write first, then Q norm+RoPE write so zero cross-block race occurs.
                            cuda_kernels::fused_qk_norm_rope_kv_cache_decode_kernel<<<cur_nhk + cur_nhk, blk_t, 0, stream_>>>(
                                pq_in, pq_out, pk_in, k_layer_ptr, pv_in, v_layer_ptr,
                                wqn, wkn,
                                eps_q, qnorm_nd ? qnorm_nd->attr.add_one_weight : false,
                                eps_k, knorm_nd ? knorm_nd->attr.add_one_weight : false,
                                cur_nhq, cur_nhk, cur_hd, d_dec_pos_, rbase_q, rf_ptr, rope_dim,
                                rlen_k, rlen_v, n_qr.attr.rope_interleaved, cur_nhq);
                            cuda_kernels::fused_qk_norm_rope_kv_cache_decode_kernel<<<cur_nhq, blk_t, 0, stream_>>>(
                                pq_in, pq_out, pk_in, k_layer_ptr, pv_in, v_layer_ptr,
                                wqn, wkn,
                                eps_q, qnorm_nd ? qnorm_nd->attr.add_one_weight : false,
                                eps_k, knorm_nd ? knorm_nd->attr.add_one_weight : false,
                                cur_nhq, cur_nhk, cur_hd, d_dec_pos_, rbase_q, rf_ptr, rope_dim,
                                rlen_k, rlen_v, n_qr.attr.rope_interleaved, 0);
                        }
                        slot_cache_map_[n_kc.out] = {n_kc.weight, layer_k};
                        slot_cache_map_[n_vc.out] = {n_vc.weight, layer_v};
                        if (q8_ready_slot == n_qr.out) q8_ready_slot.clear();
                        step_i = end_s - 1;
                        continue;
                    }
                }
            }
            if (step.kind == FusedStepKind::FusedQKV) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                if (wq && wk && wv && wq->has_st_quant() && wk->has_st_quant() && wv->has_st_quant() &&
                    wq->st_q.format == wk->st_q.format && wq->st_q.format == wv->st_q.format &&
                    wq->st_q.group_size == wk->st_q.group_size && wq->st_q.group_size == wv->st_q.group_size) {
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    if (st_quant::st_quant_is_affine(wq->st_q.format)) {
                        ensure_q8_act(nq.in0, wq->in_dim);
                    }
                    cuda_st_quant::launch_st_quant_fused_qkv(
                        cuda_st_quant::CudaStQuantWeight::from_desc(wq->st_q, wq->d_raw, wq->d_scales), bq,
                        cuda_st_quant::CudaStQuantWeight::from_desc(wk->st_q, wk->d_raw, wk->d_scales), bk,
                        cuda_st_quant::CudaStQuantWeight::from_desc(wv->st_q, wv->d_raw, wv->d_scales), bv,
                        d_act_qs_, d_act_d_, d_act_s_, slot_bufs_.at(nq.in0),
                        slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), stream_);
                    if (q8_ready_slot == nq.out || q8_ready_slot == nk.out || q8_ready_slot == nv.out) q8_ready_slot.clear();
                    continue;
                }
                const int qt = wq ? ggml_to_quant_kind(wq->type) : -1;
                const int kt = wk ? ggml_to_quant_kind(wk->type) : -1;
                const int vt = wv ? ggml_to_quant_kind(wv->type) : -1;
                const std::string* qkv_kv = step.kernel_for(1);
                bool unfuse_qkv_kpar      = false;
                const int qkv_warps_ov    = decode_fused_warps_override(qkv_kv, unfuse_qkv_kpar);
                if (!unfuse_qkv_kpar && wq && wk && wv && qt >= 0 && kt >= 0 && vt >= 0 && (wq->in_dim & 31) == 0) {
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    ensure_q8_act(nq.in0, wq->in_dim);
                    const int total_rows = wq->out_dim + wk->out_dim + wv->out_dim;
                    const int warps      = (qkv_warps_ov > 0) ? qkv_warps_ov : policy_.gemv_warps_per_block(total_rows);
                    const int grid       = (total_rows + warps - 1) / warps;
                    if (qt == kt && kt == vt) {
                        if (qt == cuda_kernels::QK_Q8_0) {
                            cuda_kernels_sm80::fused_qkv_q8_0_q8_1_blk32_kernel<<<grid, warps * 32, 0, stream_>>>(
                                wq->d_qs, wq->d_scales, bq, wq->out_dim,
                                wk->d_qs, wk->d_scales, bk, wk->out_dim,
                                wv->d_qs, wv->d_scales, bv, wv->out_dim,
                                d_act_qs_, d_act_d_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                                wq->in_dim);
                        } else if (qt == cuda_kernels::QK_Q4_0) {
                            cuda_kernels::fused_qkv_homog_quant_q8_1_kernel<cuda_kernels::QK_Q4_0><<<grid, warps * 32, 0, stream_>>>(
                                wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                d_act_qs_, d_act_d_, d_act_s_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        } else if (qt == cuda_kernels::QK_Q5_0) {
                            cuda_kernels::fused_qkv_homog_quant_q8_1_kernel<cuda_kernels::QK_Q5_0><<<grid, warps * 32, 0, stream_>>>(
                                wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                d_act_qs_, d_act_d_, d_act_s_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        } else if (qt == cuda_kernels::QK_Q4_K) {
                            cuda_kernels::fused_qkv_homog_quant_q8_1_kernel<cuda_kernels::QK_Q4_K><<<grid, warps * 32, 0, stream_>>>(
                                wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                d_act_qs_, d_act_d_, d_act_s_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        } else {
                            cuda_kernels::fused_qkv_homog_quant_q8_1_kernel<cuda_kernels::QK_Q6_K><<<grid, warps * 32, 0, stream_>>>(
                                wq->d_raw, bq, wq->out_dim, wk->d_raw, bk, wk->out_dim, wv->d_raw, bv, wv->out_dim,
                                d_act_qs_, d_act_d_, d_act_s_,
                                slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out), wq->in_dim);
                        }
                    } else {
                        cuda_kernels::fused_qkv_mixed_quant_q8_1_kernel<<<grid, warps * 32, 0, stream_>>>(
                            qt, wq->d_qs, wq->d_scales, wq->d_raw, bq, wq->out_dim,
                            kt, wk->d_qs, wk->d_scales, wk->d_raw, bk, wk->out_dim,
                            vt, wv->d_qs, wv->d_scales, wv->d_raw, bv, wv->out_dim,
                            d_act_qs_, d_act_d_, d_act_s_,
                            slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                            wq->in_dim);
                    }
                    if (q8_ready_slot == nq.out || q8_ready_slot == nk.out || q8_ready_slot == nv.out) q8_ready_slot.clear();
                    continue;
                }
                if (!launch_gemv(nq) || !launch_gemv(nk) || !launch_gemv(nv)) return false;
                continue;
            }

            if (step.kind == FusedStepKind::FusedParallelLinear) {
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    if (!launch_gemv(ops[static_cast<size_t>(oi)])) return false;
                }
                continue;
            }

            if (step.kind == FusedStepKind::FusedLinearResidual) {
                const auto& nl = ops[static_cast<size_t>(step.op_begin)];
                const auto& na = ops[static_cast<size_t>(step.op_begin + 1)];
                const std::string& res_slot = (na.in0 == nl.out) ? na.in1 : na.in0;
                if (!launch_gemv(nl, slot_bufs_.at(res_slot), &na.out)) return false;
                continue;
            }

            if (step.kind == FusedStepKind::FusedGateUpSwiGLU ||
                step.kind == FusedStepKind::FusedGateUpGeGLU) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (wg && wu && wg->has_st_quant() && wu->has_st_quant() &&
                    wg->out_dim == wu->out_dim &&
                    wg->st_q.format == wu->st_q.format &&
                    wg->st_q.group_size == wu->st_q.group_size &&
                    (!st_quant::st_quant_is_fp8(wg->st_q.format) || st_quant_fp8_scales_match(wg->st_q, wu->st_q))) {
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    if (st_quant::st_quant_is_affine(wg->st_q.format)) {
                        ensure_q8_act(ng.in0, wg->in_dim);
                    }
                    cuda_st_quant::launch_st_quant_fused_gate_up(
                        cuda_st_quant::CudaStQuantWeight::from_desc(wg->st_q, wg->d_raw, wg->d_scales), bg,
                        cuda_st_quant::CudaStQuantWeight::from_desc(wu->st_q, wu->d_raw, wu->d_scales), bu,
                        is_geglu, d_act_qs_, d_act_d_, d_act_s_, slot_bufs_.at(ng.in0),
                        slot_bufs_.at(ns.out), stream_);
                    if (q8_ready_slot == ns.out) q8_ready_slot.clear();
                    continue;
                }
                const int gt = wg ? ggml_to_quant_kind(wg->type) : -1;
                const int ut = wu ? ggml_to_quant_kind(wu->type) : -1;
                const std::string* gu_kv = step.kernel_for(1);
                bool unfuse_gu_kpar      = false;
                const int gu_warps_ov    = decode_fused_warps_override(gu_kv, unfuse_gu_kpar);
                const bool force_gu_mw4  = kernel_is(gu_kv, "cuda.gu.mw4");
                if (!unfuse_gu_kpar && wg && wu && gt >= 0 && ut >= 0 && wg->out_dim == wu->out_dim && (wg->in_dim & 31) == 0) {
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    ensure_q8_act(ng.in0, wg->in_dim);
                    const int warps = (gu_warps_ov > 0) ? gu_warps_ov : policy_.gemv_warps_per_block(wg->out_dim);
                    const int grid  = (wg->out_dim + warps - 1) / warps;
                    float* y_ptr = slot_bufs_.at(ns.out);
                    if (gt == ut) {
                        if (gt == cuda_kernels::QK_Q8_0) {
                            if (is_geglu) {
                                cuda_kernels::fused_gate_up_geglu_q8_0_q8_1_kernel<<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_qs, wg->d_scales, bg, wu->d_qs, wu->d_scales, bu,
                                    d_act_qs_, d_act_d_, y_ptr, wg->out_dim, wg->in_dim);
                            } else {
                                cuda_kernels_sm80::fused_gate_up_swiglu_q8_0_q8_1_blk32_kernel<<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_qs, wg->d_scales, bg, wu->d_qs, wu->d_scales, bu,
                                    d_act_qs_, d_act_d_, y_ptr, wg->out_dim, wg->in_dim);
                            }
                        } else if (gt == cuda_kernels::QK_Q4_0) {
                            if (is_geglu) {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q4_0, true><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            } else {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q4_0, false><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            }
                        } else if (gt == cuda_kernels::QK_Q5_0) {
                            if (is_geglu) {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q5_0, true><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            } else {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q5_0, false><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            }
                        } else if (gt == cuda_kernels::QK_Q4_K) {
                            const bool use_mw4 = force_gu_mw4 || (gu_warps_ov == 0 && wg->in_dim >= 4096);
                            if (use_mw4) {
                                if (is_geglu) {
                                    cuda_kernels::fused_gate_up_q4_k_q8_1_mw4_kernel<true><<<wg->out_dim, 128, 0, stream_>>>(
                                        wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                                } else {
                                    cuda_kernels::fused_gate_up_q4_k_q8_1_mw4_kernel<false><<<wg->out_dim, 128, 0, stream_>>>(
                                        wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                                }
                            } else if (is_geglu) {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q4_K, true><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            } else {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q4_K, false><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            }
                        } else {
                            if (is_geglu) {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q6_K, true><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            } else {
                                cuda_kernels::fused_gate_up_quant_q8_1_kernel<cuda_kernels::QK_Q6_K, false><<<grid, warps * 32, 0, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                            }
                        }
                    } else {
                        if (is_geglu) {
                            cuda_kernels::fused_gate_up_mixed_quant_q8_1_kernel<true><<<grid, warps * 32, 0, stream_>>>(
                                gt, wg->d_qs, wg->d_scales, wg->d_raw, bg,
                                ut, wu->d_qs, wu->d_scales, wu->d_raw, bu,
                                d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                        } else {
                            cuda_kernels::fused_gate_up_mixed_quant_q8_1_kernel<false><<<grid, warps * 32, 0, stream_>>>(
                                gt, wg->d_qs, wg->d_scales, wg->d_raw, bg,
                                ut, wu->d_qs, wu->d_scales, wu->d_raw, bu,
                                d_act_qs_, d_act_d_, d_act_s_, y_ptr, wg->out_dim, wg->in_dim);
                        }
                    }
                    if (q8_ready_slot == ns.out) q8_ready_slot.clear();
                    continue;
                }
                if (!launch_gemv(ng) || !launch_gemv(nu)) return false;
                const int n = is_geglu ? compiled.op_shapes[static_cast<size_t>(step.op_begin + 2)].out_dim
                                       : compiled.slot_feature_dims.at(ns.out);
                if (is_geglu) {
                    cuda_kernels::geglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                } else {
                    cuda_kernels::swiglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                }
                if (q8_ready_slot == ns.out) q8_ready_slot.clear();
                continue;
            }

            if (step.kind == FusedStepKind::FusedResidualNorm) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nn = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sn = compiled.op_shapes[static_cast<size_t>(step.op_begin + 1)];
                const DeviceWeight* wn = nn.weight.empty() ? nullptr : find_weight(nn.weight);
                const float* wn_ptr = (wn && wn->d_f32) ? wn->d_f32 : nullptr;
                const int D = wn ? wn->in_dim : sn.in0_dim;
                if (D <= 0) return false;
                const float eps = (sn.eps > 0.0f) ? sn.eps : cfg_.get_float("rms_eps", 1e-6f);
                float* p_out = slot_bufs_.at(nr.out);
                float* p_in0 = slot_bufs_.at(nr.in0);
                float* p_in1 = slot_bufs_.at(nr.in1);
                if (p_out != p_in0 && p_out == p_in1) std::swap(p_in0, p_in1);
                if (p_out != p_in0) {
                    cuda_kernels::ew_add_f32_kernel<<<(D + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, p_out, D);
                    if (wn_ptr && (D & 31) == 0) {
                        const int n_thr = rmsnorm_decode_threads(D);
                        cuda_kernels::rmsnorm_quant_q8_1_decode_kernel<<<1, n_thr, 0, stream_>>>(
                            p_out, nullptr, wn_ptr, slot_bufs_.at(nn.out),
                            d_act_qs_, d_act_d_, D, eps, d_act_s_opt, nn.attr.add_one_weight);
                        q8_ready_slot = nn.out;
                    } else {
                        cuda_kernels::rmsnorm_f32_kernel<<<1, 256, 0, stream_>>>(
                            p_out, wn_ptr, slot_bufs_.at(nn.out), 1, D, eps, wn_ptr ? nn.attr.add_one_weight : false);
                        q8_ready_slot.clear();
                    }
                } else if (wn_ptr && (D & 31) == 0) {
                    const int n_thr = rmsnorm_decode_threads(D);
                    cuda_kernels::rmsnorm_quant_q8_1_decode_kernel<<<1, n_thr, 0, stream_>>>(
                        p_in0, p_in1, wn_ptr,
                        slot_bufs_.at(nn.out), d_act_qs_, d_act_d_, D, eps, d_act_s_opt, nn.attr.add_one_weight);
                    q8_ready_slot = nn.out;
                } else {
                    cuda_kernels::fused_residual_rmsnorm_f32_kernel<<<1, 256, 0, stream_>>>(
                        p_in0, p_in1, wn_ptr,
                        slot_bufs_.at(nn.out), 1, D, eps, wn_ptr ? nn.attr.add_one_weight : false);
                    q8_ready_slot.clear();
                }
                continue;
            }

            if (step.kind == FusedStepKind::FusedRopeCache) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nc = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sr = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& dc = caches_.at(nc.weight);
                const int layer = std::max(0, nc.layer_idx);
                half* layer_ptr = dc.layer_ptr(layer);
                const int cur_hd = (sr.head_dim > 0) ? sr.head_dim : head_dim;
                const int cur_nh = (sr.n_head > 0) ? sr.n_head : sr.n_head_kv;
                const float rbase = (sr.rope_base > 0.0f) ? sr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                const float* rf_ptr = (!nr.weight.empty() && find_weight(nr.weight)) ? find_weight(nr.weight)->d_f32 : nullptr;
                const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nr.attr.rope_rotary));
                const int ring_len = (nc.op == OpType::CACHE_RING) ? ((nc.attr.ring_len > 0) ? nc.attr.ring_len : dc.spec.length) : 0;
                const int total = cur_nh * (cur_hd >> 1);
                cuda_kernels::fused_rope_neox_cache_append_f16_kernel<<<(total + 127) / 128, 128, 0, stream_>>>(
                    slot_bufs_.at(nr.in0), layer_ptr, 1, cur_nh, cur_hd, 0, d_dec_pos_, rbase, rf_ptr, rope_dim, ring_len, nr.attr.rope_interleaved);
                slot_cache_map_[nc.out] = {nc.weight, layer};
                continue;
            }

            // SingleOp（100% 消费编译期静态 OpShapeInfo，零运行期猜测）
            const int s_begin = step.op_begin;
            const int s_end   = (step.kind == FusedStepKind::FusedElemChain || step.kind == FusedStepKind::FusedMoeRouterTopK)
                                    ? step.op_end : (step.op_begin + 1);
            for (int op_i = s_begin; op_i < s_end; ++op_i) {
            const auto& node = ops[static_cast<size_t>(op_i)];
            const auto& sh   = compiled.op_shapes[static_cast<size_t>(op_i)];
            switch (node.op) {
                case OpType::EMBEDDING: {
                    const DeviceWeight* w = find_weight(node.weight);
                    if (!w) return false;
                    const int D = w->in_dim;
                    dim3 grid((D + 255) / 256, 1);
                    if (w->has_st_quant()) {
                        cuda_kernels::embedding_st_quant_kernel<<<grid, 256, 0, stream_>>>(
                            static_cast<int>(w->st_q.format), w->d_raw,
                            reinterpret_cast<const half2*>(w->d_scales), w->d_scales,
                            d_dec_tok_, slot_bufs_.at(node.out), 1, D,
                            w->st_q.group_size, w->st_q.scale_rows, w->st_q.scale_cols,
                            w->st_q.blk_r, w->st_q.blk_c);
                    } else if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                        cuda_kernels::embedding_q8_0_soa_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_qs, w->d_scales, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                        cuda_kernels::embedding_q4_0_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                        cuda_kernels::embedding_q5_0_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                        cuda_kernels::embedding_q4_k_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
                        cuda_kernels::embedding_q6_k_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_raw, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                        cuda_kernels::embedding_f16_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_f16, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else if (w->type == cuda_detail::GgmlTensorType::BF16) {
                        cuda_kernels_sm80::embedding_bf16_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_bf16, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    } else {
                        cuda_kernels::embedding_f32_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_f32, d_dec_tok_, slot_bufs_.at(node.out), 1, D);
                    }
                    q8_ready_slot.clear();
                    break;
                }
                case OpType::RMS_NORM: {
                    const float eps = (sh.eps > 0.0f) ? sh.eps : cfg_.get_float("rms_eps", 1e-6f);
                    const DeviceWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    if (!w) {
                        const int slot_dim = sh.in0_dim;
                        const int D = (sh.head_dim > 0) ? sh.head_dim : slot_dim;
                        const int rows = (D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (slot_dim / D) : 1;
                        cuda_kernels::rmsnorm_f32_kernel<<<rows, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), nullptr, slot_bufs_.at(node.out), rows, D, eps, false);
                        q8_ready_slot.clear();
                        break;
                    }
                    const int D = w->in_dim;
                    const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                    if (D > 0 && slot_dim > D && (slot_dim % D) == 0) {
                        const int rows = slot_dim / D;
                        cuda_kernels::rmsnorm_f32_kernel<<<rows, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), rows, D, eps, node.attr.add_one_weight);
                        q8_ready_slot.clear();
                    } else if ((D & 31) == 0) {
                        const int n_thr = rmsnorm_decode_threads(D);
                        cuda_kernels::rmsnorm_quant_q8_1_decode_kernel<<<1, n_thr, 0, stream_>>>(
                            slot_bufs_.at(node.in0), nullptr, w->d_f32,
                            slot_bufs_.at(node.out), d_act_qs_, d_act_d_, D, eps, d_act_s_opt, node.attr.add_one_weight);
                        q8_ready_slot = node.out;
                    } else {
                        cuda_kernels::rmsnorm_f32_kernel<<<1, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), 1, D, eps, node.attr.add_one_weight);
                        q8_ready_slot.clear();
                    }
                    break;
                }
                case OpType::LAYER_NORM: {
                    const DeviceWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const float* w_ptr = (w && w->d_f32) ? w->d_f32 : nullptr;
                    const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                    const int D = w ? w->in_dim : sh.in0_dim;
                    if (D <= 0) return false;
                    const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                    const int rows = (D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (slot_dim / D) : 1;
                    cuda_kernels::layernorm_f32_kernel<<<rows, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), w_ptr, b_ptr, slot_bufs_.at(node.out), rows, D, sh.eps);
                    q8_ready_slot.clear();
                    break;
                }
                case OpType::LINEAR: {
                    if (!launch_gemv(node)) return false;
                    break;
                }
                case OpType::ROPE_NEOX: {
                    if (node.attr.rope_3d) {
                        if (!launch_rope_3d(node, sh, slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, 1)) return false;
                    } else {
                        const float* rf_ptr = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(sh.head_dim) * node.attr.rope_rotary));
                        const int total = sh.n_head * (sh.head_dim >> 1);
                        cuda_kernels::rope_neox_kernel<<<(total + 127) / 128, 128, 0, stream_>>>(
                            slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                            1, sh.n_head, sh.head_dim, 0, d_dec_pos_, sh.rope_base, rf_ptr, rope_dim, node.attr.rope_interleaved);
                    }
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::CACHE_APPEND: {
                    const auto& dc = caches_.at(node.weight);
                    const int layer = std::max(0, node.layer_idx);
                    half* layer_ptr = dc.layer_ptr(layer);
                    const int dim = dc.spec.feature_dim;
                    cuda_kernels::cache_append_f16_kernel<<<(dim + 127) / 128, 128, 0, stream_>>>(
                        slot_bufs_.at(node.in0), layer_ptr, 1, dim, 0, d_dec_pos_);
                    slot_cache_map_[node.out] = {node.weight, layer};
                    break;
                }
                case OpType::CACHE_RING: {
                    const auto& dc = caches_.at(node.weight);
                    const int layer = std::max(0, node.layer_idx);
                    const int ring_len = (sh.ring_len > 0) ? sh.ring_len : dc.spec.length;
                    half* layer_ptr = dc.layer_ptr(layer);
                    const int dim = dc.spec.feature_dim;
                    cuda_kernels::cache_ring_f16_kernel<<<(dim + 127) / 128, 128, 0, stream_>>>(
                        slot_bufs_.at(node.in0), layer_ptr, 1, dim, 0, d_dec_pos_, ring_len);
                    slot_cache_map_[node.out] = {node.weight, layer};
                    break;
                }
                case OpType::GQA_ATTENTION: {
                    const auto& kref = slot_cache_map_.at(node.in1);
                    const auto& vref = slot_cache_map_.at(node.in2);
                    const auto& kc   = caches_.at(kref.first);
                    const auto& vc   = caches_.at(vref.first);
                    const half* k_ptr = kc.layer_ptr(kref.second);
                    const half* v_ptr = vc.layer_ptr(vref.second);
                    const int max_kv_len = (sh.ring_len > 0) ? std::min(sh.ring_len, kc.spec.length) : kc.spec.length;
                    const int split_k = (max_kv_len >= 128 && sh.head_dim <= 256 && d_splitk_buf_ && sh.n_head < policy_.sm_count)
                                            ? std::min(16, std::max(2, (policy_.sm_count * 2) / std::max(1, sh.n_head)))
                                            : 1;
                    const bool fuse_q8_out = ((sh.head_dim & 31) == 0 &&
                                              static_cast<size_t>(sh.n_head) * static_cast<size_t>(sh.head_dim) <= static_cast<size_t>(q8_act_cap_));
                    int8_t* oq8_qs = fuse_q8_out ? d_act_qs_ : nullptr;
                    float*  oq8_d  = fuse_q8_out ? d_act_d_  : nullptr;
                    float*  oq8_s  = fuse_q8_out ? d_act_s_opt : nullptr;
                    if (split_k >= 2) {
                        const size_t ml_cnt = static_cast<size_t>(sh.n_head) * static_cast<size_t>(split_k);
                        float* p_m   = d_splitk_buf_;
                        float* p_l   = p_m + ml_cnt;
                        float* p_acc = p_l + ml_cnt;
                        dim3 grid(sh.n_head, split_k);
                        if (sh.head_dim == 64) {
                            cuda_kernels::gqa_attention_decode_splitk_part_fast_f16_kernel<64><<<grid, 128, 0, stream_>>>(
                                slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                        } else if (sh.head_dim == 128) {
                            cuda_kernels::gqa_attention_decode_splitk_part_fast_f16_kernel<128><<<grid, 128, 0, stream_>>>(
                                slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                        } else if (sh.head_dim == 256) {
                            cuda_kernels::gqa_attention_decode_splitk_part_fast_f16_kernel<256><<<grid, 128, 0, stream_>>>(
                                slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                        } else {
                            cuda_kernels::gqa_attention_decode_splitk_part_f16_kernel<<<grid, 256, 0, stream_>>>(
                                slot_bufs_.at(node.in0), k_ptr, v_ptr, p_m, p_l, p_acc,
                                sh.n_head, sh.n_head_kv, sh.head_dim, 0, d_dec_pos_, sh.scale, sh.ring_len, split_k);
                        }
                        cuda_kernels::gqa_attention_decode_splitk_reduce_kernel<<<sh.n_head, sh.head_dim, 0, stream_>>>(
                            p_m, p_l, p_acc, slot_bufs_.at(node.out), sh.n_head, sh.head_dim, split_k,
                            oq8_qs, oq8_d, oq8_s);
                        if (fuse_q8_out) q8_ready_slot = node.out;
                        else if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    } else if (sh.head_dim == 64) {
                        cuda_kernels::gqa_attention_decode_fast_f16_kernel<64><<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len,
                            oq8_qs, oq8_d, oq8_s);
                        if (fuse_q8_out) q8_ready_slot = node.out;
                        else if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    } else if (sh.head_dim == 128) {
                        cuda_kernels::gqa_attention_decode_fast_f16_kernel<128><<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len,
                            oq8_qs, oq8_d, oq8_s);
                        if (fuse_q8_out) q8_ready_slot = node.out;
                        else if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    } else if (sh.head_dim == 256) {
                        cuda_kernels::gqa_attention_decode_fast_f16_kernel<256><<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, 0, d_dec_pos_, sh.scale, sh.ring_len,
                            oq8_qs, oq8_d, oq8_s);
                        if (fuse_q8_out) q8_ready_slot = node.out;
                        else if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    } else {
                        const int blk_threads = (max_kv_len >= 256) ? 256 : 128;
                        cuda_kernels::gqa_attention_decode_f16_kernel<<<sh.n_head, blk_threads, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, sh.head_dim, 0, d_dec_pos_, sh.scale, sh.ring_len);
                        if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    }
                    break;
                }
                case OpType::SLICE_QKV: {
                    const std::string& k_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[0] : node.out2;
                    const std::string& v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : "";
                    const int d = sh.out_dim;
                    const int total = 3 * d;
                    cuda_kernels::slice_qkv_f32_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0),
                        slot_bufs_.at(node.out),
                        slot_bufs_.at(k_slot),
                        slot_bufs_.at(v_slot),
                        1, d);
                    q8_ready_slot.clear();
                    break;
                }
                case OpType::BIDIR_ATTENTION: {
                    dim3 grid(1, std::max(1, sh.n_head));
                    cuda_kernels::bidir_attention_f32_kernel<<<grid, 32, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                        slot_bufs_.at(node.out), 1, std::max(1, sh.n_head), sh.head_dim, sh.scale);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::CROSS_ATTENTION: {
                    const int nh = std::max(1, sh.n_head);
                    const int hd = std::max(1, sh.head_dim);
                    const int nkv = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, sh.in1_dim / hd);
                    dim3 grid(1, nh);
                    cuda_kernels::cross_attention_f32_kernel<<<grid, 32, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2),
                        slot_bufs_.at(node.out), 1, 1, nh, nkv, hd, sh.scale);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::CONV1D: {
                    const auto& w = weights_.at(node.weight);
                    const float* b = (!node.bias.empty() && weights_.count(node.bias)) ? weights_.at(node.bias).d_f32 : nullptr;
                    const int cin  = sh.in0_dim;
                    const int K    = (w.dims.size() == 3) ? static_cast<int>(w.dims[1]) : 1;
                    const int cout = sh.out_dim;
                    const int gr   = std::max(1, node.attr.groups);
                    dim3 grid((cout + 255) / 256, 1);
                    cuda_kernels::conv1d_f32_kernel<<<grid, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), w.d_f32, b, slot_bufs_.at(node.out),
                        1, cin, K, cout, std::max(1, node.attr.stride), std::max(0, node.attr.padding),
                        std::max(1, node.attr.dilation), gr, 1);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::MEAN_POOL: {
                    const int d = sh.out_dim;
                    cuda_kernels::mean_pool_f32_kernel<<<(d + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, d);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::L2_NORM: {
                    const int d = sh.out_dim;
                    const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    cuda_kernels::l2_norm_f32_kernel<<<1, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, d, eps);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::TRANSPOSE: {
                    const int d = sh.out_dim;
                    cuda_kernels::transpose_2d_f32_kernel<<<(d + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, d);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::SPATIAL_MERGE: {
                    const int d = sh.in0_dim;
                    cuda_kernels::spatial_merge_2x2_f32_kernel<<<(4 * d + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, d);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::LOGIT_SOFTCAP: {
                    const int n = sh.out_dim;
                    const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                    cuda_kernels::logit_softcap_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n, cap);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::EW_MUL: {
                    const int n = sh.out_dim;
                    const float* b_ptr = !node.in1.empty()
                        ? slot_bufs_.at(node.in1)
                        : ((!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr);
                    if (!b_ptr) return false;
                    cuda_kernels::ew_mul_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), b_ptr, slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::EW_ADD: {
                    const int n = sh.out_dim;
                    const float* b_ptr = !node.in1.empty()
                        ? slot_bufs_.at(node.in1)
                        : ((!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr);
                    if (!b_ptr) return false;
                    cuda_kernels::ew_add_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), b_ptr, slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::ADD_SCALAR: {
                    const int n = sh.out_dim;
                    cuda_kernels::add_scalar_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), node.attr.scalar, slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::CONCAT: {
                    const int d0 = (sh.in0_dim > 0) ? sh.in0_dim : compiled.slot_feature_dims.at(node.in0);
                    const int d1 = !node.in1.empty() ? ((sh.in1_dim > 0) ? sh.in1_dim : compiled.slot_feature_dims.at(node.in1)) : 0;
                    const int d2 = !node.in2.empty() ? compiled.slot_feature_dims.at(node.in2) : 0;
                    const float* p0 = slot_bufs_.at(node.in0);
                    const float* p1 = !node.in1.empty() ? slot_bufs_.at(node.in1) : nullptr;
                    const float* p2 = !node.in2.empty() ? slot_bufs_.at(node.in2) : nullptr;
                    const int total = d0 + d1 + d2;
                    cuda_kernels::concat_last_dim_f32_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        p0, d0, p1, d1, p2, d2, slot_bufs_.at(node.out), 1);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::SCALE: {
                    const int n = sh.out_dim;
                    const float* ws = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                    cuda_kernels::scale_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), ws, sh.scale, slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::SLICE: {
                    const int n = sh.out_dim;
                    cuda_kernels::slice_feat_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), 1, sh.in0_dim, node.attr.slice_offset, n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::SWIGLU: {
                    const int n = sh.out_dim;
                    cuda_kernels::swiglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::GEGLU: {
                    const int n = sh.out_dim;
                    cuda_kernels::geglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), n);
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    const int n = compiled.slot_feature_dims.at(node.out);
                    float* p_out = slot_bufs_.at(node.out);
                    float* p_in0 = slot_bufs_.at(node.in0);
                    float* p_in1 = slot_bufs_.at(node.in1);
                    if (p_out == p_in0) {
                        cuda_kernels::residual_add_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, n);
                    } else if (p_out == p_in1) {
                        cuda_kernels::residual_add_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in1, p_in0, n);
                    } else {
                        cuda_kernels::ew_add_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, p_out, n);
                    }
                    if (q8_ready_slot == node.out) q8_ready_slot.clear();
                    break;
                }
                case OpType::RELU: {
                    const int n = compiled.slot_feature_dims.at(node.out);
                    cuda_kernels::relu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                    break;
                }
                case OpType::SILU: {
                    const int n = compiled.slot_feature_dims.at(node.out);
                    cuda_kernels::silu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                    break;
                }
                case OpType::SIGMOID: {
                    const int n = compiled.slot_feature_dims.at(node.out);
                    cuda_kernels::sigmoid_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                    break;
                }
                case OpType::GELU: {
                    const int n = compiled.slot_feature_dims.at(node.out);
                    cuda_kernels::gelu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
                    break;
                }
                case OpType::TOPK:
                case OpType::MOE_DISPATCH:
                    return false;
                default:
                    return false;
            }
            } // end op_i loop
        }

        if (with_argmax) {
            if (fused_head_op_idx >= 0) {
                const auto& head_op = ops[static_cast<size_t>(fused_head_op_idx)];
                const DeviceWeight* w = find_weight(head_op.weight);
                const float* b_ptr = (!head_op.bias.empty() && find_weight(head_op.bias)) ? find_weight(head_op.bias)->d_f32 : nullptr;
                if (w->has_st_quant()) {
                    if (st_quant::st_quant_is_affine(w->st_q.format)) {
                        ensure_q8_act(head_op.in0, w->in_dim);
                    }
                    cuda_st_quant::launch_st_quant_lmhead_argmax(
                        cuda_st_quant::CudaStQuantWeight::from_desc(w->st_q, w->d_raw, w->d_scales),
                        b_ptr, d_act_qs_, d_act_d_, d_act_s_, slot_bufs_.at(head_op.in0),
                        tail_scale_w, tail_scale_f, tail_softcap,
                        d_arg_vals_, d_arg_idxs_, arg_buf_cap_,
                        d_dec_out_tok_, nullptr, st_quant_hw_info(), stream_);
                } else {
                    const int qkind = ggml_to_quant_kind(w->type);
                    const int warps = (qkind >= 0) ? 8 : 4;
                    const int arg_grid = std::min(arg_buf_cap_, policy_.argmax_grid_blocks(w->out_dim, warps));
                    if (qkind >= 0) {
                        ensure_q8_act(head_op.in0, w->in_dim);
                        const bool use_smem_x = (w->in_dim <= 16384);
                        const size_t smem_bytes = use_smem_x
                                                      ? (static_cast<size_t>((w->in_dim >> 2) + (w->in_dim >> 5) * 2) * sizeof(float))
                                                      : 0u;
                        if (qkind == cuda_kernels::QK_Q8_0) {
                            cuda_kernels::gemv_quant_argmax_stage1_kernel<cuda_kernels::QK_Q8_0><<<arg_grid, warps * 32, smem_bytes, stream_>>>(
                                w->d_qs, w->d_scales, nullptr, b_ptr, d_act_qs_, d_act_d_, d_act_s_opt,
                                w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_, use_smem_x);
                        } else if (qkind == cuda_kernels::QK_Q4_0) {
                            cuda_kernels::gemv_quant_argmax_stage1_kernel<cuda_kernels::QK_Q4_0><<<arg_grid, warps * 32, smem_bytes, stream_>>>(
                                nullptr, nullptr, w->d_raw, b_ptr, d_act_qs_, d_act_d_, d_act_s_,
                                w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_, use_smem_x);
                        } else if (qkind == cuda_kernels::QK_Q5_0) {
                            cuda_kernels::gemv_quant_argmax_stage1_kernel<cuda_kernels::QK_Q5_0><<<arg_grid, warps * 32, smem_bytes, stream_>>>(
                                nullptr, nullptr, w->d_raw, b_ptr, d_act_qs_, d_act_d_, d_act_s_opt,
                                w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_, use_smem_x);
                        } else if (qkind == cuda_kernels::QK_Q4_K) {
                            cuda_kernels::gemv_quant_argmax_stage1_kernel<cuda_kernels::QK_Q4_K><<<arg_grid, warps * 32, smem_bytes, stream_>>>(
                                nullptr, nullptr, w->d_raw, b_ptr, d_act_qs_, d_act_d_, d_act_s_,
                                w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_, use_smem_x);
                        } else if (w->in_dim >= 2048) {
                            cuda_kernels::gemv_q6_k_argmax_stage1_mw4_kernel<<<arg_grid, 128, smem_bytes, stream_>>>(
                                w->d_raw, b_ptr, d_act_qs_, d_act_d_,
                                w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_, use_smem_x);
                        } else {
                            cuda_kernels::gemv_quant_argmax_stage1_kernel<cuda_kernels::QK_Q6_K><<<arg_grid, warps * 32, smem_bytes, stream_>>>(
                                nullptr, nullptr, w->d_raw, b_ptr, d_act_qs_, d_act_d_, d_act_s_opt,
                                w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_, use_smem_x);
                        }
                    } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                        cuda_kernels::gemv_f16_argmax_stage1_kernel<<<arg_grid, warps * 32, 0, stream_>>>(
                            w->d_f16, b_ptr, slot_bufs_.at(head_op.in0),
                            w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_);
                    } else {
                        cuda_kernels::gemv_f32_argmax_stage1_kernel<<<arg_grid, warps * 32, 0, stream_>>>(
                            w->d_f32, b_ptr, slot_bufs_.at(head_op.in0),
                            w->out_dim, w->in_dim, tail_scale_w, tail_scale_f, tail_softcap, d_arg_vals_, d_arg_idxs_);
                    }
                    cuda_kernels::argmax_stage2_kernel<<<1, 256, 0, stream_>>>(
                        d_arg_vals_, d_arg_idxs_, arg_grid, d_dec_out_tok_);
                }
            } else {
                const int arg_grid = std::min(arg_buf_cap_, 256);
                cuda_kernels::argmax_stage1_kernel<<<arg_grid, 256, 0, stream_>>>(
                    slot_bufs_.at("logits"), cfg_.get_int("n_vocab", 0), d_arg_vals_, d_arg_idxs_);
                cuda_kernels::argmax_stage2_kernel<<<1, 256, 0, stream_>>>(
                    d_arg_vals_, d_arg_idxs_, arg_grid, d_dec_out_tok_);
            }
            if (do_step_ev && plan_limit < n_plan && step_spans.size() + 1u < dec_ev_pool.evs.size()) {
                cudaEventRecord(dec_ev_pool.evs[step_spans.size() + 1u], stream_);
                step_spans.emplace_back(plan_limit, n_plan - 1);
            }
        }

        if (do_step_ev) {
            LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
            out_step_us->assign(static_cast<size_t>(n_plan), 0.0);
            for (size_t k = 0; k < step_spans.size(); ++k) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, dec_ev_pool.evs[k], dec_ev_pool.evs[k + 1u]);
                const int s0  = step_spans[k].first;
                const int s1  = step_spans[k].second;
                const int cnt = std::max(1, s1 - s0 + 1);
                const double each_us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(cnt);
                for (int s = s0; s <= s1 && s < n_plan; ++s) {
                    (*out_step_us)[static_cast<size_t>(s)] += each_us;
                }
            }
        }
        return true;
    }

    bool ensure_prefill_f16_buf(size_t x_elems) {
        if (x_elems <= d_act_f16_elems_) return true;
        if (d_act_f16_) cudaFree(d_act_f16_);
        if (!cuda_alloc_or_managed(&d_act_f16_, x_elems * sizeof(half))) return false;
        d_act_f16_elems_ = x_elems;
        prefill_f16_slot_.clear();
        return true;
    }

    // Ensure reusable FP16 Prefill activation buffer is populated for (slot, L)
    bool ensure_prefill_f16_act(const std::string& slot, const float* x_ptr, int L, int in_dim) {
        const size_t x_elems = static_cast<size_t>(L) * static_cast<size_t>(in_dim);
        if (!ensure_prefill_f16_buf(x_elems)) return false;
        if (prefill_f16_slot_ != slot || prefill_f16_L_ != L) {
            const size_t n4 = (x_elems + 3u) / 4u;
            cuda_kernels::cast_f32_to_f16_kernel<<<(n4 + 255u) / 256u, 256, 0, stream_>>>(x_ptr, d_act_f16_, x_elems);
            prefill_f16_slot_ = slot;
            prefill_f16_L_    = L;
        }
        return true;
    }

    bool ensure_prefill_bf16_buf(size_t x_elems) {
        if (x_elems <= d_act_bf16_elems_) return true;
        if (d_act_bf16_) cudaFree(d_act_bf16_);
        if (!cuda_alloc_or_managed(&d_act_bf16_, x_elems * sizeof(uint16_t))) return false;
        d_act_bf16_elems_ = x_elems;
        return true;
    }

    // cuBLASLt GEMM + Epilogue (DEFAULT / BIAS / GELU_BIAS) with lazy 32 MiB workspace & heuristic cache
    // epilogue_mode: 0=DEFAULT, 1=BIAS, 2=GELU, 3=GELU_BIAS
    bool run_cublaslt_gemm(const void*    w_dev,
                           cudaDataType_t w_dtype,
                           const float*   b_f32,
                           const float*   x_f32,
                           float*         y_f32,
                           int            M,
                           int            N,
                           int            K,
                           int            epilogue_mode    = 0,
                           bool           accumulate_beta1 = false) {
        const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
        const void*  x_dev   = nullptr;
        if (w_dtype == CUDA_R_16BF) {
            if (!ensure_prefill_bf16_buf(x_elems)) return false;
            cuda_kernels_sm80::cast_f32_to_bf16_kernel<<<(x_elems + 255u) / 256u, 256, 0, stream_>>>(
                x_f32, d_act_bf16_, x_elems);
            x_dev = d_act_bf16_;
        } else {
            if (!ensure_prefill_f16_buf(x_elems)) return false;
            const size_t n4 = (x_elems + 3u) / 4u;
            cuda_kernels::cast_f32_to_f16_kernel<<<(n4 + 255u) / 256u, 256, 0, stream_>>>(
                x_f32, d_act_f16_, x_elems);
            prefill_f16_slot_.clear();
            x_dev = d_act_f16_;
        }

        int epi = epilogue_mode;
        if (!b_f32 && epi == 1) epi = 0;
        if (!b_f32 && epi == 3) epi = 2;

        if (!d_lt_workspace_ && cublas_lt_) {
            constexpr size_t kLtWsBytes = 32ULL << 20;
            if (cudaMalloc(&d_lt_workspace_, kLtWsBytes) == cudaSuccess) {
                lt_workspace_bytes_ = kLtWsBytes;
            } else {
                (void)cudaGetLastError();
                d_lt_workspace_     = nullptr;
                lt_workspace_bytes_ = 0;
            }
        }

        bool ok = false;
        if (cublas_lt_) {
            cublasLtMatmulDesc_t   opDesc = nullptr;
            cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr;
            cublasOperation_t      transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            cublasLtEpilogue_t     ep = CUBLASLT_EPILOGUE_DEFAULT;
            if (epi == 1)      ep = CUBLASLT_EPILOGUE_BIAS;
            else if (epi == 2) ep = CUBLASLT_EPILOGUE_GELU;
            else if (epi == 3) ep = CUBLASLT_EPILOGUE_GELU_BIAS;

            if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&Adesc, w_dtype, K, N, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&Bdesc, w_dtype, K, M, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS) {
                bool ep_ok = true;
                if (epi == 1 || epi == 3) {
                    cudaDataType_t bdt = CUDA_R_32F;
                    ep_ok = (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &b_f32, sizeof(b_f32)) == CUBLAS_STATUS_SUCCESS &&
                             cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) == CUBLAS_STATUS_SUCCESS);
                }
                if (ep_ok) {
                    const uint64_t key = (static_cast<uint64_t>(M) << 40) ^
                                         (static_cast<uint64_t>(N) << 24) ^
                                         (static_cast<uint64_t>(K) << 8) ^
                                         (static_cast<uint64_t>(w_dtype == CUDA_R_16BF ? 1 : 0) << 4) ^
                                         static_cast<uint64_t>(epi & 15);
                    auto it = lt_algo_cache_.find(key);
                    if (it == lt_algo_cache_.end()) {
                        cublasLtMatmulPreference_t pref = nullptr;
                        cublasLtMatmulPreferenceCreate(&pref);
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                             &lt_workspace_bytes_, sizeof(lt_workspace_bytes_));
                        cublasLtMatmulHeuristicResult_t res{};
                        int returned = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(cublas_lt_, opDesc, Adesc, Bdesc, Cdesc, Cdesc,
                                                           pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                            it = lt_algo_cache_.emplace(key, res.algo).first;
                        }
                        if (pref) cublasLtMatmulPreferenceDestroy(pref);
                    }
                    if (it != lt_algo_cache_.end()) {
                        const float alpha = 1.0f;
                        const float beta  = accumulate_beta1 ? 1.0f : 0.0f;
                        if (cublasLtMatmul(cublas_lt_, opDesc, &alpha,
                                           w_dev, Adesc, x_dev, Bdesc,
                                           &beta, y_f32, Cdesc, y_f32, Cdesc,
                                           &it->second, d_lt_workspace_, lt_workspace_bytes_,
                                           stream_) == CUBLAS_STATUS_SUCCESS) {
                            ok = true;
                        }
                    }
                }
            }
            if (Cdesc)  cublasLtMatrixLayoutDestroy(Cdesc);
            if (Bdesc)  cublasLtMatrixLayoutDestroy(Bdesc);
            if (Adesc)  cublasLtMatrixLayoutDestroy(Adesc);
            if (opDesc) cublasLtMatmulDescDestroy(opDesc);
        }

        if (!ok) {
            const float alpha = 1.0f;
            const float beta  = accumulate_beta1 ? 1.0f : 0.0f;
            cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K, &alpha,
                         w_dev, w_dtype, K,
                         x_dev, w_dtype, K,
                         &beta,
                         y_f32, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if ((epi == 1 || epi == 3) && b_f32) {
                const int tot = M * N;
                cuda_kernels::add_bias_rows_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(y_f32, b_f32, M, N);
            }
            if (epi == 2 || epi == 3) {
                const int tot = M * N;
                cuda_kernels::gelu_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(y_f32, y_f32, tot);
            }
        }
        return true;
    }

    // Dequantize [r0, r0 + rc) rows of a weight tensor into dst_f16 (64B/128B vectorized coalesced)
    void dequant_weight_rows_to_f16(const DeviceWeight* w, half* dst_f16, int r0, int rc, cudaStream_t st = nullptr) {
        cudaStream_t use_st = st ? st : stream_;
        if (w->has_st_quant()) {
            cuda_st_quant::launch_st_quant_dequant_rows_to_f16(
                cuda_st_quant::CudaStQuantWeight::from_desc(w->st_q, w->d_raw, w->d_scales),
                dst_f16, r0, rc, use_st);
            return;
        }
        if (w->type == cuda_detail::GgmlTensorType::F16) {
            const half* src = w->d_f16 + static_cast<size_t>(r0) * static_cast<size_t>(w->in_dim);
            cudaMemcpyAsync(dst_f16, src, static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim) * sizeof(half),
                            cudaMemcpyDeviceToDevice, use_st);
        } else if (w->type == cuda_detail::GgmlTensorType::BF16) {
            const size_t tot = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim);
            cuda_kernels_sm80::dequant_bf16_rows_to_f16_kernel<<<(tot + 255u) / 256u, 256, 0, use_st>>>(
                w->d_bf16, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
            const size_t n8 = (static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim) + 7u) / 8u;
            cuda_kernels::dequant_q8_0_soa_rows_to_f16_kernel<<<(n8 + 255u) / 256u, 256, 0, use_st>>>(
                w->d_qs, w->d_scales, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
            const size_t n4 = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 5) * 4u;
            cuda_kernels::dequant_q4_0_rows_to_f16_kernel<<<(n4 + 255u) / 256u, 256, 0, use_st>>>(
                w->d_raw, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
            const size_t n4 = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 5) * 4u;
            cuda_kernels::dequant_q5_0_rows_to_f16_kernel<<<(n4 + 255u) / 256u, 256, 0, use_st>>>(
                w->d_raw, dst_f16, r0, rc, w->in_dim);
        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
            const size_t n16 = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 8) * 16u;
            cuda_kernels::dequant_q4_k_rows_to_f16_kernel<<<(n16 + 255u) / 256u, 256, 0, use_st>>>(
                w->d_raw, dst_f16, r0, rc, w->in_dim);
        } else {
            const size_t n16 = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim >> 8) * 16u;
            cuda_kernels::dequant_q6_k_rows_to_f16_kernel<<<(n16 + 255u) / 256u, 256, 0, use_st>>>(
                w->d_raw, dst_f16, r0, rc, w->in_dim);
        }
    }

    struct PrefillPrefetchTarget {
        enum class Kind { None, Single, BatchedQKV, BatchedGateUp };
        Kind kind = Kind::None;
        const DeviceWeight* w0 = nullptr;
        const DeviceWeight* w1 = nullptr;
        const DeviceWeight* w2 = nullptr;
        int rc0 = 0;
        size_t total_elems = 0;
        bool valid() const { return kind != Kind::None && w0 != nullptr && total_elems > 0; }
        bool matches(const PrefillPrefetchTarget& o) const {
            return kind == o.kind && w0 == o.w0 && w1 == o.w1 && w2 == o.w2 && rc0 == o.rc0;
        }
    };

    struct PrefillPrefetchState {
        bool active = false;
        int  buf_idx = 0;
        PrefillPrefetchTarget target{};
        bool ev_gemm_valid[2] = {false, false};
        void clear_all() {
            active = false;
            buf_idx = 0;
            target = PrefillPrefetchTarget{};
            ev_gemm_valid[0] = false;
            ev_gemm_valid[1] = false;
        }
    };

    void drain_prefill_prefetch_sync() {
        if (pf_.active || pf_.ev_gemm_valid[0] || pf_.ev_gemm_valid[1]) {
            if (dequant_stream_) cudaStreamSynchronize(dequant_stream_);
            if (stream_)         cudaStreamSynchronize(stream_);
            pf_.clear_all();
        }
    }

    void drain_prefill_prefetch_on_stream() {
        if (pf_.active) {
            cudaStreamWaitEvent(stream_, ev_deq_[pf_.buf_idx], 0);
            pf_.active = false;
            pf_.target = PrefillPrefetchTarget{};
        }
    }

    void start_prefill_prefetch(const PrefillPrefetchTarget& tgt, int buf_idx) {
        if (!dequant_stream_ || !tgt.valid()) return;
        if (tgt.total_elems > d_fp16_buf_elems_ || tgt.total_elems > d_fp16_buf2_elems_) return;
        half* w_bufs[2] = {d_fp16_buf_, d_fp16_buf2_};
        if (pf_.ev_gemm_valid[buf_idx]) {
            cudaStreamWaitEvent(dequant_stream_, ev_gemm_[buf_idx], 0);
        }
        half* dst = w_bufs[buf_idx];
        if (tgt.kind == PrefillPrefetchTarget::Kind::Single) {
            dequant_weight_rows_to_f16(tgt.w0, dst, 0, tgt.rc0, dequant_stream_);
        } else if (tgt.kind == PrefillPrefetchTarget::Kind::BatchedQKV) {
            dequant_weight_rows_to_f16(tgt.w0, dst, 0, tgt.w0->out_dim, dequant_stream_);
            dequant_weight_rows_to_f16(tgt.w1, dst + static_cast<size_t>(tgt.w0->out_dim) * static_cast<size_t>(tgt.w0->in_dim),
                                       0, tgt.w1->out_dim, dequant_stream_);
            dequant_weight_rows_to_f16(tgt.w2, dst + static_cast<size_t>(tgt.w0->out_dim + tgt.w1->out_dim) * static_cast<size_t>(tgt.w0->in_dim),
                                       0, tgt.w2->out_dim, dequant_stream_);
        } else if (tgt.kind == PrefillPrefetchTarget::Kind::BatchedGateUp) {
            dequant_weight_rows_to_f16(tgt.w0, dst, 0, tgt.w0->out_dim, dequant_stream_);
            dequant_weight_rows_to_f16(tgt.w1, dst + static_cast<size_t>(tgt.w0->out_dim) * static_cast<size_t>(tgt.w0->in_dim),
                                       0, tgt.w1->out_dim, dequant_stream_);
        }
        cudaEventRecord(ev_deq_[buf_idx], dequant_stream_);
        pf_.active  = true;
        pf_.buf_idx = buf_idx;
        pf_.target  = tgt;
    }

    bool ensure_fp16_w_buf(size_t need_elems) {
        if (need_elems <= d_fp16_buf_elems_) return true;
        drain_prefill_prefetch_sync();
        if (d_fp16_buf_) cudaFree(d_fp16_buf_);
        if (!cuda_alloc_or_managed(&d_fp16_buf_, need_elems * sizeof(half))) return false;
        d_fp16_buf_elems_ = need_elems;
        return true;
    }

    bool ensure_fp16_w_buf2(size_t need_elems) {
        if (need_elems <= d_fp16_buf2_elems_) return true;
        drain_prefill_prefetch_sync();
        if (d_fp16_buf2_) cudaFree(d_fp16_buf2_);
        if (!cuda_alloc_or_managed(&d_fp16_buf2_, need_elems * sizeof(half))) return false;
        d_fp16_buf2_elems_ = need_elems;
        return true;
    }

    bool ensure_prefill_tmp_f32(size_t need_elems) {
        if (need_elems <= d_prefill_tmp_elems_) return true;
        if (d_prefill_tmp_) cudaFree(d_prefill_tmp_);
        if (!cuda_alloc_or_managed(&d_prefill_tmp_, need_elems * sizeof(float))) return false;
        d_prefill_tmp_elems_ = need_elems;
        return true;
    }

    bool hw_supports_wxa16(const DeviceWeight* w) const noexcept {
        if (!w || !policy_.has_int8_tc || w->out_dim <= 0) return false;
        if (w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q6_K) {
            return (w->in_dim & 255) == 0;
        }
        if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
            return (w->in_dim & 63) == 0;
        }
        return false;
    }

    bool can_use_wxa16_weight(const DeviceWeight* w, int L) const {
        if (!w || L <= 1) return false;
        const std::string* kv = kernel_for_weight(w, L);
        if (kernel_is_wxa16(kv)) return hw_supports_wxa16(w);
        if (kernel_is_q8gemm(kv) || kernel_is_any_mmq(kv) ||
            kernel_is(kv, "cuda.gemm.fp16_cublas") || kernel_is(kv, "cuda.gemm.no_mmq")) {
            return false;
        }
        if (w->is_host_mapped && L > 128) return false;
        if (prefill_tight_vram_ && L >= 16 && hw_supports_wxa16(w)) return true;
        return policy_.use_ampere_wxa16_tc(w->type, L, w->out_dim, w->in_dim);
    }

    bool run_wxa16_linear(const DeviceWeight* w,
                          const float*        b_ptr,
                          const float*        res_ptr,
                          const std::string&  in_slot,
                          const float*        x_ptr,
                          float*              y_ptr,
                          int                 L) {
        if (!ensure_prefill_f16_act(in_slot, x_ptr, L, w->in_dim)) return false;
        const std::string* kv = kernel_for_weight(w, L);
        const bool use_bm128 = kernel_is(kv, "cuda.gemm.wxa16_bm128")
            ? true
            : (kernel_is(kv, "cuda.gemm.wxa16_bm64") ? false : (L > 64));
        const int BM         = use_bm128 ? 128 : 64;
        const size_t smem_b  = use_bm128 ? cuda_kernels_sm80::wxa16_tc_smem_bytes<128>()
                                         : cuda_kernels_sm80::wxa16_tc_smem_bytes<64>();
        const int ctas_per_sm = (policy_.max_optin_smem >= 2u * smem_b) ? 2 : 1;
        const int active_wave = policy_.sm_count * ctas_per_sm;
        const int n_tiles_n   = (w->out_dim + 127) / 128;
        const int n_tiles_m   = (L + BM - 1) / BM;
        const int n_tiles     = n_tiles_n * n_tiles_m;
        const int n_k_units   = (w->type == cuda_detail::GgmlTensorType::Q8_0) ? (w->in_dim >> 6) : (w->in_dim >> 8);
        const int total_iters = n_tiles * n_k_units;
        int n_ctas;
        if (n_tiles <= active_wave) {
            n_ctas = active_wave;
        } else if (n_tiles % active_wave == 0) {
            n_ctas = n_tiles;
        } else {
            const int max_waves = std::min(4, std::max(1, n_tiles / active_wave));
            n_ctas = active_wave * max_waves;
        }
        n_ctas = std::max(1, std::min(n_ctas, total_iters));
        const bool has_split = (n_tiles % n_ctas) != 0;
        const bool accum_y   = (res_ptr != nullptr);
        if (res_ptr && res_ptr != y_ptr) {
            LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                y_ptr, res_ptr,
                static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_));
        } else if (!res_ptr && has_split) {
            LLMOO_CUDA_CHECK(cudaMemsetAsync(
                y_ptr, 0,
                static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) * sizeof(float),
                stream_));
        }
        if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
            if (use_bm128) {
                cuda_kernels_sm80::w4a16_q4k_tc_streamk_sm80_kernel<128><<<n_ctas, 256, smem_b, stream_>>>(
                    w->d_raw, d_act_f16_, y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, total_iters, accum_y);
            } else {
                cuda_kernels_sm80::w4a16_q4k_tc_streamk_sm80_kernel<64><<<n_ctas, 256, smem_b, stream_>>>(
                    w->d_raw, d_act_f16_, y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, total_iters, accum_y);
            }
        } else if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
            if (use_bm128) {
                cuda_kernels_sm80::w8a16_q8_0_tc_streamk_sm80_kernel<128><<<n_ctas, 256, smem_b, stream_>>>(
                    w->d_qs, w->d_scales, d_act_f16_, y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, total_iters, accum_y);
            } else {
                cuda_kernels_sm80::w8a16_q8_0_tc_streamk_sm80_kernel<64><<<n_ctas, 256, smem_b, stream_>>>(
                    w->d_qs, w->d_scales, d_act_f16_, y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, total_iters, accum_y);
            }
        } else {
            if (use_bm128) {
                cuda_kernels_sm80::w6a16_q6k_tc_streamk_sm80_kernel<128><<<n_ctas, 256, smem_b, stream_>>>(
                    w->d_raw, d_act_f16_, y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, total_iters, accum_y);
            } else {
                cuda_kernels_sm80::w6a16_q6k_tc_streamk_sm80_kernel<64><<<n_ctas, 256, smem_b, stream_>>>(
                    w->d_raw, d_act_f16_, y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, total_iters, accum_y);
            }
        }
        return true;
    }

    bool hw_supports_tc_mmq(const DeviceWeight* w) const noexcept {
        if (!w || !policy_.has_turing_int8_tc || (w->in_dim & 31) != 0) return false;
        if (w->type == cuda_detail::GgmlTensorType::Q8_0) return true;
        if ((w->in_dim & 255) != 0) return false;
        return (w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q6_K);
    }

    bool hw_supports_fullk_tc_mmq(int K) const noexcept {
        return policy_.has_turing_int8_tc &&
               policy_.major >= 8 &&
               policy_.max_optin_smem >= cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES &&
               (K & 255) == 0;
    }

    // Universal Zero-Dequant MMQ Prefill Helper:
    //   - sm_75+ (Turing/Ampere/Ada): INT8-TC MMQ (128x128 Full-K or 2-CTA/SM Stream-K for Q4_K/Q6_K; 64x64 for Q8_0)
    //   - sm_61 & low-M fallback: scalar __dp4a MMQ (cuda_mmq_dp4a.cuh)
    bool can_use_tc_mmq_weight(const DeviceWeight* w, int L, size_t group_fp16_bytes = 0) const {
        if (!w || L <= 1) return false;
        const std::string* kv = kernel_for_weight(w, L);
        if (kernel_disables_mmq(kv) || kernel_is(kv, "cuda.gemm.dp4a_mmq")) {
            return false;
        }
        if (kernel_is(kv, "cuda.gemm.tc_mmq_fullk")) {
            return hw_supports_tc_mmq(w) &&
                   (w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q6_K) &&
                   hw_supports_fullk_tc_mmq(w->in_dim);
        }
        if (kernel_is(kv, "cuda.gemm.tc_mmq_streamk")) {
            return hw_supports_tc_mmq(w);
        }
        // Host-mapped (PCIe zero-copy spilled) weights at L > 128 should dequant ONCE over PCIe into HBM2e FP16
        // rather than re-reading weights over PCIe across ceil(L/128) MMQ M-tiles!
        if (w->is_host_mapped && L > 128) return false;
        return policy_.use_turing_tc_mmq(w->type, L, w->out_dim, w->in_dim, group_fp16_bytes);
    }

    bool can_use_mmq_weight(const DeviceWeight* w, int L, size_t group_fp16_bytes = 0) const {
        if (w && w->has_st_quant()) return st_quant_use_mmq(w, L);
        const std::string* kv = kernel_for_weight(w, L);
        if (kernel_disables_mmq(kv)) return false;
        if (can_use_tc_mmq_weight(w, L, group_fp16_bytes)) return true;
#if LLMOO_HAS_CUDA_MMQ_DP4A
        if (!w || L <= 1 || !policy_.has_dp4a || (w->in_dim & 31) != 0) return false;
        if ((w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q6_K) &&
            (w->in_dim & 255) != 0) {
            return false;
        }
        const int qk = ggml_to_quant_kind(w->type);
        if (qk < 0) return false;
        if (kernel_is(kv, "cuda.gemm.dp4a_mmq") || kernel_is(kv, "cuda.gemm.mmq")) return true;
        return policy_.should_use_mmq_prefill(L, w->out_dim, w->in_dim, ggml_bits_per_weight(w->type));
#else
        (void)w; (void)L; (void)group_fp16_bytes;
        return false;
#endif
    }

    bool ensure_prefill_mmq_bufs(int L, int K) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
        const size_t x_elems = static_cast<size_t>(L) * static_cast<size_t>(K);
        if (x_elems > mmq_act_cap_) {
            if (d_mmq_x_q_) cudaFree(d_mmq_x_q_);
            if (d_mmq_x_d_) cudaFree(d_mmq_x_d_);
            if (d_mmq_x_s_) cudaFree(d_mmq_x_s_);
            if (!cuda_alloc_or_managed(&d_mmq_x_q_, x_elems * sizeof(int8_t)) ||
                !cuda_alloc_or_managed(&d_mmq_x_d_, (x_elems / 32u) * sizeof(half)) ||
                !cuda_alloc_or_managed(&d_mmq_x_s_, (x_elems / 32u) * sizeof(half))) {
                return false;
            }
            mmq_act_cap_ = x_elems;
            prefill_mmq_slot_.clear();
        }
        return true;
#else
        (void)L; (void)K;
        return false;
#endif
    }

    bool use_fullk_tc_mmq(int L, int K) const {
        return hw_supports_fullk_tc_mmq(K) && L > 64;
    }

    bool use_fullk_tc_mmq_weight(const DeviceWeight* w, int L) const {
        if (!w || (w->type != cuda_detail::GgmlTensorType::Q4_K && w->type != cuda_detail::GgmlTensorType::Q6_K)) {
            return false;
        }
        if (!hw_supports_fullk_tc_mmq(w->in_dim)) return false;
        const std::string* kv = kernel_for_weight(w, L);
        if (kernel_is(kv, "cuda.gemm.tc_mmq_fullk"))   return true;
        if (kernel_is(kv, "cuda.gemm.tc_mmq_streamk")) return false;
        return L > 64;
    }

    bool ensure_prefill_mmq_pack_buf(int slot_idx, int L, int K) {
        const int M_pad = ((L + 127) / 128) * 128;
        const size_t need_u4 = static_cast<size_t>(K >> 7) * static_cast<size_t>(M_pad) * 9u;
        if (need_u4 > mmq_pack_cap_u4_[slot_idx]) {
            if (d_mmq_x_pack_[slot_idx]) cudaFree(d_mmq_x_pack_[slot_idx]);
            if (!cuda_alloc_or_managed(&d_mmq_x_pack_[slot_idx], need_u4 * sizeof(uint4))) {
                d_mmq_x_pack_[slot_idx] = nullptr;
                mmq_pack_cap_u4_[slot_idx] = 0;
                return false;
            }
            mmq_pack_cap_u4_[slot_idx] = need_u4;
            if (slot_idx == mmq_pack_cur_) prefill_mmq_pack_slot_.clear();
        }
        return true;
    }

    bool ensure_prefill_mmq_pack_act(const std::string& slot, const float* x_ptr, int L, int K) {
        if (!ensure_prefill_mmq_pack_buf(mmq_pack_cur_, L, K)) return false;
        if (prefill_mmq_pack_slot_ != slot || prefill_mmq_pack_L_ != L || prefill_mmq_pack_K_ != K) {
            const int M_pad = ((L + 127) / 128) * 128;
            const int total_blocks = M_pad * (K >> 5);
            cuda_kernels::quantize_f32_to_q8_1_mmq_pack_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                x_ptr, d_mmq_x_pack_[mmq_pack_cur_], L, M_pad, K);
            prefill_mmq_pack_slot_ = slot;
            prefill_mmq_pack_L_    = L;
            prefill_mmq_pack_K_    = K;
        }
        return true;
    }

    bool ensure_prefill_mmq_act(const std::string& slot, const float* x_ptr, int L, int K, bool need_s) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
        if (!ensure_prefill_mmq_bufs(L, K)) return false;
        if (prefill_mmq_slot_ != slot || prefill_mmq_L_ != L || (need_s && !prefill_mmq_has_s_)) {
            llmoo::cuda_mmq::launch_quantize_f32_to_q8_1_batch(
                x_ptr, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, L, K, stream_);
            prefill_mmq_slot_  = slot;
            prefill_mmq_L_     = L;
            prefill_mmq_has_s_ = true;
        }
        return true;
#else
        (void)slot; (void)x_ptr; (void)L; (void)K; (void)need_s;
        return false;
#endif
    }

    bool run_mmq_linear(const DeviceWeight* w,
                        const float*        b_ptr,
                        const float*        res_ptr,
                        const std::string&  in_slot,
                        const float*        x_ptr,
                        float*              y_ptr,
                        int                 L,
                        size_t              group_fp16_bytes = 0) {
        if (w && w->has_st_quant()) {
            const auto sw = cuda_st_quant::CudaStQuantWeight::from_desc(w->st_q, w->d_raw, w->d_scales);
#if LLMOO_HAS_CUDA_MMQ_DP4A
            if (!ensure_prefill_mmq_act(in_slot, x_ptr, L, w->in_dim, /*need_s=*/true)) return false;
            cuda_st_quant::launch_st_quant_mmq_prefill<half>(
                sw, b_ptr, res_ptr, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_,
                y_ptr, L, st_quant_hw_info(), stream_);
            return true;
#else
            if (prefill_q8_slot_ != in_slot || prefill_q8_L_ != L || !prefill_q8_has_s_) {
                const int total_blocks = L * (w->in_dim >> 5);
                cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                    x_ptr, d_act_qs_, d_act_d_, total_blocks, d_act_s_);
                prefill_q8_slot_  = in_slot;
                prefill_q8_L_     = L;
                prefill_q8_has_s_ = true;
            }
            cuda_st_quant::launch_st_quant_mmq_prefill<float>(
                sw, b_ptr, res_ptr, d_act_qs_, d_act_d_, d_act_s_,
                y_ptr, L, st_quant_hw_info(), stream_);
            return true;
#endif
        }
#if LLMOO_HAS_CUDA_MMQ_DP4A
        const bool need_s = (w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q4_0);
        const bool already_mmq_packed =
            (prefill_mmq_pack_slot_ == in_slot && prefill_mmq_pack_L_ == L && prefill_mmq_pack_K_ == w->in_dim &&
             (w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q6_K) &&
             hw_supports_fullk_tc_mmq(w->in_dim));
        const bool will_use_fullk = can_use_tc_mmq_weight(w, L, group_fp16_bytes) &&
            (already_mmq_packed || use_fullk_tc_mmq_weight(w, L));
        if (!will_use_fullk) {
            if (!ensure_prefill_mmq_act(in_slot, x_ptr, L, w->in_dim, need_s)) return false;
        }
        if (can_use_tc_mmq_weight(w, L, group_fp16_bytes)) {
            if (will_use_fullk) {
                if (!ensure_prefill_mmq_pack_act(in_slot, x_ptr, L, w->in_dim)) return false;
                const int M_pad       = ((L + 127) / 128) * 128;
                const int active_wave = policy_.sm_count;
                const int n_tiles_n   = (w->out_dim + 127) / 128;
                const int n_tiles_m   = M_pad / 128;
                const int n_tiles     = n_tiles_n * n_tiles_m;
                const int nsb         = w->in_dim >> 8;
                const int total_iters = n_tiles * nsb;
                const bool accum_y    = (res_ptr != nullptr);
                if (res_ptr && res_ptr != y_ptr) {
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                        y_ptr, res_ptr,
                        static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_));
                }
                // Dedicated low-register (185-188 regs, 0-spill) Pure-DP Full-K whenever tiles fill >= 1 SM wave!
                // Stream-K ONLY when under-filled (n_tiles < sm_count, e.g. skinny K/V or L=128 40-tile Q/O/down).
                if (n_tiles >= active_wave) {
                    if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                        if (accum_y) {
                            cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_dp_kernel<true><<<
                                n_tiles, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                                w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                                L, M_pad, w->out_dim, w->in_dim, n_tiles_m);
                        } else {
                            cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_dp_kernel<false><<<
                                n_tiles, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                                w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                                L, M_pad, w->out_dim, w->in_dim, n_tiles_m);
                        }
                    } else {
                        if (accum_y) {
                            cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_dp_kernel<true><<<
                                n_tiles, 256, cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES, stream_>>>(
                                w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                                L, M_pad, w->out_dim, w->in_dim, n_tiles_m);
                        } else {
                            cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_dp_kernel<false><<<
                                n_tiles, 256, cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES, stream_>>>(
                                w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                                L, M_pad, w->out_dim, w->in_dim, n_tiles_m);
                        }
                    }
                    return true;
                }
                const int sk_ctas   = std::max(1, std::min(active_wave, total_iters));
                const bool has_split = (n_tiles % sk_ctas) != 0;
                if (!res_ptr && has_split) {
                    LLMOO_CUDA_CHECK(cudaMemsetAsync(
                        y_ptr, 0,
                        static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) * sizeof(float),
                        stream_));
                }
                if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                    if (accum_y) {
                        cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_kernel<true><<<
                            sk_ctas, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                            w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                            L, M_pad, w->out_dim, w->in_dim, n_tiles_m, total_iters);
                    } else {
                        cuda_kernels::mmq_tc_q4_k_q8_1_128x128_fullk_kernel<false><<<
                            sk_ctas, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                            w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                            L, M_pad, w->out_dim, w->in_dim, n_tiles_m, total_iters);
                    }
                } else {
                    if (accum_y) {
                        cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_kernel<true><<<
                            sk_ctas, 256, cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES, stream_>>>(
                            w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                            L, M_pad, w->out_dim, w->in_dim, n_tiles_m, total_iters);
                    } else {
                        cuda_kernels::mmq_tc_q6_k_q8_1_128x128_fullk_kernel<false><<<
                            sk_ctas, 256, cuda_kernels::MMQ_TC_Q6K_FULLK_SMEM_BYTES, stream_>>>(
                            w->d_raw, d_mmq_x_pack_[mmq_pack_cur_], y_ptr, b_ptr,
                            L, M_pad, w->out_dim, w->in_dim, n_tiles_m, total_iters);
                    }
                }
                return true;
            }
            if (w->type == cuda_detail::GgmlTensorType::Q4_K || w->type == cuda_detail::GgmlTensorType::Q6_K) {
                // Hardware-parameterized tile selector:
                //   - On sm_80+ with >= 2*30KB SMEM:
                //       * L <= 64: 128(N) x 64(M) (2 CTAs/SM, zero M-padding waste)
                //       * L > 64:   64(N) x 128(M) (2 CTAs/SM, 29 KB SMEM, 0-spill unrolled dual-MMA, tm-inner L2 sharing!)
                //   - On sm_75 (64 KB opt-in SMEM): 128(N) x 128(M) (1 CTA/SM).
                const bool use_bm64     = (policy_.major >= 8 && L <= 64);
                const bool use_64x128   = (!use_bm64 && policy_.major >= 8 &&
                                           policy_.max_optin_smem >= 2u * cuda_kernels::MMQ_TC_Q4K_64x128_SMEM_BYTES);
                const int  BN           = use_64x128 ? 64 : 128;
                const int  BM           = use_bm64   ? 64 : 128;
                const size_t smem_bytes = (w->type == cuda_detail::GgmlTensorType::Q4_K)
                    ? (use_bm64 ? cuda_kernels::MMQ_TC_Q4K_64_SMEM_BYTES
                                : (use_64x128 ? cuda_kernels::MMQ_TC_Q4K_64x128_SMEM_BYTES : cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES))
                    : (use_bm64 ? cuda_kernels::MMQ_TC_Q6K_64_SMEM_BYTES
                                : (use_64x128 ? cuda_kernels::MMQ_TC_Q6K_64x128_SMEM_BYTES : cuda_kernels::MMQ_TC_Q6K_SMEM_BYTES));
                const int ctas_per_sm = ((use_bm64 || use_64x128) && policy_.max_optin_smem >= 2u * smem_bytes) ? 2 : 1;
                const int active_wave = policy_.sm_count * ctas_per_sm;
                const int n_tiles_n   = (w->out_dim + BN - 1) / BN;
                const int n_tiles_m   = (L + BM - 1) / BM;
                const int n_tiles     = n_tiles_n * n_tiles_m;
                const int nsb         = w->in_dim >> 8;
                const int total_iters = n_tiles * nsb;
                // Hybrid Data-Parallel + Tail Stream-K: full waves run unsplit with zero atomicAdd!
                const int n_full_tiles = (n_tiles / active_wave) * active_wave;
                const int n_tail_tiles = n_tiles - n_full_tiles;
                int n_ctas;
                bool has_split;
                if (n_tail_tiles == 0) {
                    n_ctas    = n_full_tiles;
                    has_split = false;
                } else {
                    const int tail_iters = n_tail_tiles * nsb;
                    const int sk_ctas    = std::max(1, std::min(active_wave, tail_iters));
                    n_ctas    = n_full_tiles + sk_ctas;
                    has_split = (n_tail_tiles % sk_ctas) != 0;
                }
                const bool accum_y   = (res_ptr != nullptr);
                if (res_ptr && res_ptr != y_ptr) {
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                        y_ptr, res_ptr,
                        static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_));
                } else if (!res_ptr && has_split) {
                    LLMOO_CUDA_CHECK(cudaMemsetAsync(
                        y_ptr, 0,
                        static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) * sizeof(float),
                        stream_));
                }
                if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                    if (use_bm64) {
                        cuda_kernels::mmq_tc_q4_k_q8_1_128x64_streamk_kernel<<<
                            n_ctas, 256, smem_bytes, stream_>>>(
                            w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_,
                            y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, n_full_tiles, total_iters, accum_y);
                    } else if (use_64x128) {
                        cuda_kernels::mmq_tc_q4_k_q8_1_64x128_streamk_kernel<<<
                            n_ctas, 256, smem_bytes, stream_>>>(
                            w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_,
                            y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, n_full_tiles, total_iters, accum_y);
                    } else {
                        cuda_kernels::mmq_tc_q4_k_q8_1_128x128_streamk_kernel<<<
                            n_ctas, 256, smem_bytes, stream_>>>(
                            w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_,
                            y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, n_full_tiles, total_iters, accum_y);
                    }
                } else {
                    if (use_bm64) {
                        cuda_kernels::mmq_tc_q6_k_q8_1_128x64_streamk_kernel<<<
                            n_ctas, 256, smem_bytes, stream_>>>(
                            w->d_raw, d_mmq_x_q_, d_mmq_x_d_,
                            y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, n_full_tiles, total_iters, accum_y);
                    } else if (use_64x128) {
                        cuda_kernels::mmq_tc_q6_k_q8_1_64x128_streamk_kernel<<<
                            n_ctas, 256, smem_bytes, stream_>>>(
                            w->d_raw, d_mmq_x_q_, d_mmq_x_d_,
                            y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, n_full_tiles, total_iters, accum_y);
                    } else {
                        cuda_kernels::mmq_tc_q6_k_q8_1_128x128_streamk_kernel<<<
                            n_ctas, 256, smem_bytes, stream_>>>(
                            w->d_raw, d_mmq_x_q_, d_mmq_x_d_,
                            y_ptr, b_ptr, L, w->out_dim, w->in_dim, n_tiles_m, n_full_tiles, total_iters, accum_y);
                    }
                }
                return true;
            }
            if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                dim3 grid((w->out_dim + 63) / 64, (L + 63) / 64);
                cuda_kernels::mmq_tc_q8_0_q8_1_64x64_kernel<<<grid, 256, 0, stream_>>>(
                    w->d_qs, w->d_scales, d_mmq_x_q_, d_mmq_x_d_, y_ptr, b_ptr, res_ptr, L, w->out_dim, w->in_dim);
                return true;
            }
        }
        switch (w->type) {
            case cuda_detail::GgmlTensorType::Q8_0:
                llmoo::cuda_mmq::mmq_q8_0_q8_1_launch(
                    w->d_qs, w->d_scales, d_mmq_x_q_, d_mmq_x_d_, y_ptr, L, w->out_dim, w->in_dim, stream_, b_ptr, res_ptr);
                return true;
            case cuda_detail::GgmlTensorType::Q4_0:
                llmoo::cuda_mmq::mmq_q4_0_q8_1_launch(
                    w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, y_ptr, L, w->out_dim, w->in_dim, stream_, b_ptr, res_ptr);
                return true;
            case cuda_detail::GgmlTensorType::Q5_0:
                llmoo::cuda_mmq::mmq_q5_0_q8_1_launch(
                    w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, y_ptr, L, w->out_dim, w->in_dim, stream_, b_ptr, res_ptr);
                return true;
            case cuda_detail::GgmlTensorType::Q4_K:
                llmoo::cuda_mmq::mmq_q4_k_q8_1_launch(
                    w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, y_ptr, L, w->out_dim, w->in_dim, stream_, b_ptr, res_ptr);
                return true;
            case cuda_detail::GgmlTensorType::Q6_K:
                llmoo::cuda_mmq::mmq_q6_k_q8_1_launch(
                    w->d_raw, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, y_ptr, L, w->out_dim, w->in_dim, stream_, b_ptr, res_ptr);
                return true;
            default:
                return false;
        }
#else
        (void)w; (void)b_ptr; (void)res_ptr; (void)in_slot; (void)x_ptr; (void)y_ptr; (void)L;
        return false;
#endif
    }

    // SM-Occupancy + Cross-Step 2-Stream Overlapped Tile Dequant + FP16 TensorCore cublasGemmEx
    bool run_fp16_tc_linear(const DeviceWeight*          w,
                            const float*                 b_ptr,
                            const std::string&           in_slot,
                            const float*                 x_ptr,
                            float*                       y_ptr,
                            int                          L,
                            bool                         accumulate_beta1 = false,
                            const PrefillPrefetchTarget* next_pf          = nullptr) {
        if (!ensure_prefill_f16_act(in_slot, x_ptr, L, w->in_dim)) return false;

        const float alpha = 1.0f;
        const float beta  = accumulate_beta1 ? 1.0f : 0.0f;
        const size_t sq_in_bytes = static_cast<size_t>(w->in_dim) * static_cast<size_t>(w->in_dim) * sizeof(half);
        const bool f16_accum_size_ok = policy_.has_half_rate_fp16_f32_tc
            ? (w->in_dim >= 1024)
            : (sq_in_bytes > policy_.l2_bytes * size_t(4));
        const bool use_f16_accum = (prefill_allow_fp16_accum_ &&
                                    L >= 256 &&
                                    f16_accum_size_ok &&
                                    w->in_dim <= 16384 &&
                                    (static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) + 1u) / 2u <= (32ULL << 20));
        half* d_out_f16 = nullptr;
        if (use_f16_accum) {
            const size_t tmp_f32_need = (static_cast<size_t>(L) * static_cast<size_t>(w->out_dim) + 1u) / 2u;
            if (!ensure_prefill_tmp_f32(tmp_f32_need)) return false;
            d_out_f16 = reinterpret_cast<half*>(d_prefill_tmp_);
        }
        const half ah = __float2half(1.0f);
        const half bh = __float2half(0.0f);

        auto launch_gemm_chunk = [&](const half* w_f16, int r0, int rc) {
            if (use_f16_accum) {
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                             rc, L, w->in_dim,
                             &ah,
                             w_f16, CUDA_R_16F, w->in_dim,
                             d_act_f16_, CUDA_R_16F, w->in_dim,
                             &bh,
                             d_out_f16 + r0, CUDA_R_16F, w->out_dim,
                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                             rc, L, w->in_dim,
                             &alpha,
                             w_f16, CUDA_R_16F, w->in_dim,
                             d_act_f16_, CUDA_R_16F, w->in_dim,
                             &beta,
                             y_ptr + r0, CUDA_R_32F, w->out_dim,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        };

        if (w->type == cuda_detail::GgmlTensorType::F16) {
            launch_gemm_chunk(w->d_f16, 0, w->out_dim);
            if (next_pf && next_pf->valid() && !pf_.active) {
                start_prefill_prefetch(*next_pf, 0);
            }
        } else {
            int chunk_rows = policy_.prefill_wave_chunk_rows(w->out_dim, w->in_dim, L);
            if (prefill_tight_vram_) {
                const int tight_cap = std::max(64, static_cast<int>((size_t(8) << 20) / std::max(1, w->in_dim)));
                if (chunk_rows > tight_cap) chunk_rows = (tight_cap / 64) * 64;
            }
            const size_t need_w_f16 = static_cast<size_t>(chunk_rows) * static_cast<size_t>(w->in_dim);
            if (!ensure_fp16_w_buf(need_w_f16)) return false;

            const bool use_2stream = (dequant_stream_ != nullptr) &&
                                     (chunk_rows < w->out_dim || pf_.active || (next_pf && next_pf->valid()));
            if (!use_2stream) {
                dequant_weight_rows_to_f16(w, d_fp16_buf_, 0, w->out_dim);
                launch_gemm_chunk(d_fp16_buf_, 0, w->out_dim);
            } else {
                if (!ensure_fp16_w_buf2(need_w_f16)) return false;
                half* w_bufs[2] = {d_fp16_buf_, d_fp16_buf2_};
                const int rc0 = std::min(chunk_rows, w->out_dim);
                PrefillPrefetchTarget want{PrefillPrefetchTarget::Kind::Single, w, nullptr, nullptr, rc0, need_w_f16};
                const bool hit0 = (pf_.active && pf_.target.matches(want));
                int b0 = hit0 ? pf_.buf_idx : (pf_.active ? (pf_.buf_idx ^ 1) : 0);
                if (pf_.active && !hit0) {
                    // Abandon stale prefetch cleanly before reusing buffers
                    drain_prefill_prefetch_on_stream();
                } else if (hit0) {
                    pf_.active = false;
                    pf_.target = PrefillPrefetchTarget{};
                }
                int last_b = b0;
                int ci = 0;
                for (int r0 = 0; r0 < w->out_dim; r0 += chunk_rows, ++ci) {
                    const int rc = std::min(chunk_rows, w->out_dim - r0);
                    const int b  = b0 ^ (ci & 1);
                    if (ci == 0 && hit0) {
                        cudaStreamWaitEvent(stream_, ev_deq_[b], 0);
                    } else {
                        if (pf_.ev_gemm_valid[b]) cudaStreamWaitEvent(dequant_stream_, ev_gemm_[b], 0);
                        dequant_weight_rows_to_f16(w, w_bufs[b], r0, rc, dequant_stream_);
                        cudaEventRecord(ev_deq_[b], dequant_stream_);
                        cudaStreamWaitEvent(stream_, ev_deq_[b], 0);
                    }
                    launch_gemm_chunk(w_bufs[b], r0, rc);
                    cudaEventRecord(ev_gemm_[b], stream_);
                    pf_.ev_gemm_valid[b] = true;
                    last_b = b;
                }
                if (next_pf && next_pf->valid()) {
                    start_prefill_prefetch(*next_pf, last_b ^ 1);
                }
            }
        }
        if (use_f16_accum) {
            const size_t elems = static_cast<size_t>(L) * static_cast<size_t>(w->out_dim);
            const size_t work  = ((w->out_dim & 1) == 0) ? (elems >> 1) : elems;
            cuda_kernels::cast_f16_to_f32_bias_res_kernel<<<(work + 255u) / 256u, 256, 0, stream_>>>(
                d_out_f16, b_ptr, y_ptr, L, w->out_dim, accumulate_beta1);
        } else if (b_ptr) {
            const int tot = L * w->out_dim;
            cuda_kernels::add_bias_rows_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                y_ptr, b_ptr, L, w->out_dim);
        }
        return true;
    }

    int min_ring_cache_len(const CompiledIR& compiled) const {
        int min_len = 0;
        for (const auto& spec : compiled.caches) {
            if (spec.mode == CacheMode::Ring && spec.length > 0) {
                if (min_len == 0 || spec.length < min_len) min_len = spec.length;
            }
        }
        return min_len;
    }

    bool save_ring_backup_if_needed(const std::string& cache_name,
                                    int                layer,
                                    const half*        layer_ptr,
                                    int                ring_len,
                                    int                feature_dim,
                                    int                cur_L,
                                    int                cur_n_past) {
        if (cur_L <= 1 || ring_len <= 0 || cur_n_past <= 0 || (cur_n_past + cur_L) <= ring_len) {
            return true;
        }
        int slot = 0;
        if (!ring_backups_[0].cache_name.empty() && ring_backups_[0].cache_name != cache_name) {
            slot = 1;
        }
        auto& bk = ring_backups_[slot];
        const size_t elems = static_cast<size_t>(ring_len) * static_cast<size_t>(feature_dim);
        if (elems > bk.cap_elems) {
            if (bk.d_buf) cudaFree(bk.d_buf);
            if (!cuda_alloc_or_managed(&bk.d_buf, elems * sizeof(half))) return false;
            bk.cap_elems = elems;
        }
        LLMOO_CUDA_CHECK(cudaMemcpyAsync(bk.d_buf, layer_ptr, elems * sizeof(half), cudaMemcpyDeviceToDevice, stream_));
        bk.cache_name = cache_name;
        bk.layer      = layer;
        bk.split_pos  = cur_n_past;
        bk.ring_len   = ring_len;
        return true;
    }

    const half* find_ring_backup(const std::string& cache_name, int layer, int n_past) const {
        for (int s = 0; s < 2; ++s) {
            const auto& bk = ring_backups_[s];
            if (bk.d_buf && bk.cache_name == cache_name && bk.layer == layer && bk.split_pos == n_past) {
                return bk.d_buf;
            }
        }
        return nullptr;
    }

    void record_step_telemetry(const CompiledIR&          ir,
                               int                        op_offset,
                               int                        L,
                               double                     total_ms,
                               const std::vector<double>* per_step_us) {
        const size_t n_steps = ir.exec_plan.size();
        if (n_steps == 0) return;

        // When per-step CUDA events were not recorded (e.g. CUDA Graph Decode L==1),
        // distribute total GPU time proportionally by per-step weight bytes / op work.
        std::vector<double> est_weights;
        double sum_w = 0.0;
        const bool use_measured = (per_step_us != nullptr && per_step_us->size() == n_steps);
        if (!use_measured) {
            est_weights.resize(n_steps, 3.0);
            for (size_t si = 0; si < n_steps; ++si) {
                const auto& st = ir.exec_plan[si];
                double w_cost = 3.0;
                for (int oi = st.op_begin; oi < st.op_end; ++oi) {
                    const auto& op = ir.ir.ops[static_cast<size_t>(oi)];
                    if (op.op == OpType::GQA_ATTENTION) {
                        w_cost += 12.0 * static_cast<double>(std::max(1, L));
                    } else if (!op.weight.empty()) {
                        if (const DeviceWeight* dw = find_weight(op.weight)) {
                            const DType dt = cuda_detail::ggml_tensor_type_to_dtype(dw->type);
                            const size_t wb = (dw->raw_bytes > 0) ? dw->raw_bytes : dtype_nbytes(dt, dw->numel);
                            // Bytes / ~250 GB/s in microseconds
                            w_cost += static_cast<double>(wb) / 250000.0;
                        }
                    }
                }
                est_weights[si] = w_cost;
                sum_w += w_cost;
            }
        }
        const double total_us = total_ms * 1000.0;

        for (size_t si = 0; si < n_steps; ++si) {
            const auto& st  = ir.exec_plan[si];
            const auto& op0 = ir.ir.ops[static_cast<size_t>(st.op_begin)];
            const DeviceWeight* primary_w = nullptr;
            std::string primary_wname = op0.weight;
            for (int oi = st.op_begin; oi < st.op_end; ++oi) {
                const auto& op = ir.ir.ops[static_cast<size_t>(oi)];
                if (!op.weight.empty()) {
                    if (const DeviceWeight* dw = find_weight(op.weight)) {
                        primary_w     = dw;
                        primary_wname = op.weight;
                        break;
                    }
                }
            }

            OpTelemetryEntry te;
            te.step_idx      = static_cast<int>(si);
            te.op_begin      = op_offset + st.op_begin;
            te.op_end        = op_offset + st.op_end;
            te.step_kind     = (st.kind == FusedStepKind::SingleOp)
                                   ? op_type_name(op0.op)
                                   : cuda_fused_step_kind_name(st.kind);
            te.weight_name   = primary_wname;
            te.planned_dtype = st.weight_dtype;
            if (primary_w) {
                if (primary_w->has_st_quant()) {
                    te.executed_dtype = (primary_w->st_q.format == st_quant::StQuantFormat::AffineQ4)
                                            ? DType::Q4_0 : DType::Q8_0;
                    te.bytes_read     = primary_w->st_q.total_bytes();
                } else {
                    te.executed_dtype = cuda_detail::ggml_tensor_type_to_dtype(primary_w->type);
                    te.bytes_read     = (primary_w->raw_bytes > 0)
                                            ? primary_w->raw_bytes
                                            : dtype_nbytes(te.executed_dtype, primary_w->numel);
                }
                te.used_fast_path = (te.planned_dtype == DType::UNKNOWN || te.executed_dtype == te.planned_dtype);
            } else {
                te.executed_dtype = st.weight_dtype;
                te.used_fast_path = true;
            }
            te.latency_us = use_measured
                                ? (*per_step_us)[si]
                                : (sum_w > 0.0 ? (total_us * est_weights[si] / sum_w) : (total_us / static_cast<double>(n_steps)));
            step_telemetry_.push_back(std::move(te));
        }
    }

    // ------------------------------------------------------------------------
    // Prefill 执行流（L > 1：L2-Resident TensorCore + DP4A/MMQ + 自动末 token 切片）
    // ------------------------------------------------------------------------
    bool run_prefill_plan(const CompiledIR&                     compiled,
                          int                                   L,
                          int                                   n_past,
                          bool                                  run_argmax,
                          bool                                  keep_all_logits = false,
                          std::vector<double>*                  out_step_us     = nullptr,
                          std::unordered_map<std::string, int>* slot_rows_ptr   = nullptr,
                          int                                   batch_B         = 1) {
        refresh_kernel_choices(compiled);
        const auto& ops        = compiled.ir.ops;
        const int   slice_op   = (keep_all_logits || slot_rows_ptr != nullptr) ? -1 : compiled.prefill_last_token_slice_op;
        int         cur_L      = L;
        int         cur_n_past = n_past;
        auto get_rows = [&](const std::string& slot) -> int {
            if (!slot_rows_ptr || slot.empty()) return cur_L;
            auto it = slot_rows_ptr->find(slot);
            return (it != slot_rows_ptr->end() && it->second > 0) ? it->second : cur_L;
        };
        auto set_rows = [&](const std::string& slot, int r) {
            if (slot_rows_ptr && !slot.empty() && r > 0) (*slot_rows_ptr)[slot] = r;
        };
        prefill_q8_slot_.clear();
        prefill_q8_L_     = 0;
        prefill_q8_has_s_ = false;
        prefill_f16_slot_.clear();
        prefill_f16_L_ = 0;
        prefill_mmq_slot_.clear();
        prefill_mmq_L_ = 0;
        prefill_mmq_has_s_ = false;
        prefill_mmq_pack_slot_.clear();
        prefill_mmq_pack_L_ = 0;
        prefill_mmq_pack_K_ = 0;
        ring_backups_[0].cache_name.clear();
        ring_backups_[1].cache_name.clear();

        const bool do_prof = (std::getenv("LLMOO_CUDA_PROFILE") != nullptr && L >= 64);
        double prof_ms[8] = {}; // 0:GEMM 1:ATTN 2:NORM_RES 3:ROPE_KV 4:SWIGLU 5:OTHER
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (do_prof) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
        }
        auto prof_begin = [&]() { if (do_prof) cudaEventRecord(ev0, stream_); };
        auto prof_end   = [&](int bucket) {
            if (!do_prof) return;
            cudaEventRecord(ev1, stream_);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            prof_ms[bucket] += ms;
        };

        const int cfg_hd   = cfg_.get_int("head_dim", 0);
        const int head_dim = (cfg_hd > 0) ? cfg_hd : (cfg_.get_int("n_embd", 0) / std::max(1, cfg_.get_int("n_head", 1)));

        // General FP16-accum safety check: disable on high-dynamic-range architectures (1+w RMSNorm or logit softcap)
        bool any_add_one = false;
        for (const auto& op : ops) {
            if (op.op == OpType::RMS_NORM && op.attr.add_one_weight) { any_add_one = true; break; }
        }
        prefill_allow_fp16_accum_ = (policy_.has_fp16_tc &&
                                     (!policy_.has_int8_tc || policy_.has_half_rate_fp16_f32_tc) &&
                                     !any_add_one &&
                                     cfg_.get_float("final_logit_softcap", 0.0f) == 0.0f &&
                                     cfg_.get_float("attn_logit_softcap", 0.0f) == 0.0f);

        auto rmsnorm_prefill_threads = [](int D) -> int {
            if (D <= 8192 && (D & 3) == 0 && D >= 4096) {
                return std::min(1024, std::max(256, ((D + 255) / 256) * 256));
            }
            return 256;
        };

        auto next_step_uses_tc_mmq = [&](int cur_step_i, int curL, bool* out_fullk = nullptr) -> bool {
            if (out_fullk) *out_fullk = false;
            if (curL <= 1 || !policy_.has_turing_int8_tc || cur_step_i + 1 >= static_cast<int>(compiled.exec_plan.size())) {
                return false;
            }
            const auto& nxt = compiled.exec_plan[static_cast<size_t>(cur_step_i + 1)];
            if (nxt.op_begin == slice_op) return false;
            if (nxt.kind == FusedStepKind::FusedQKV) {
                const DeviceWeight* wq = find_weight(ops[static_cast<size_t>(nxt.op_begin)].weight);
                const DeviceWeight* wk = find_weight(ops[static_cast<size_t>(nxt.op_begin + 1)].weight);
                const DeviceWeight* wv = find_weight(ops[static_cast<size_t>(nxt.op_begin + 2)].weight);
                const size_t qb = (wq && wk && wv)
                    ? (static_cast<size_t>(wq->out_dim + wk->out_dim + wv->out_dim) * static_cast<size_t>(wq->in_dim) * sizeof(half))
                    : 0u;
                const bool ok = can_use_tc_mmq_weight(wq, curL, qb) &&
                                can_use_tc_mmq_weight(wk, curL, qb) &&
                                can_use_tc_mmq_weight(wv, curL, qb);
                if (ok && out_fullk) {
                    *out_fullk = use_fullk_tc_mmq_weight(wq, curL) &&
                                 use_fullk_tc_mmq_weight(wk, curL) &&
                                 use_fullk_tc_mmq_weight(wv, curL);
                }
                return ok;
            }
            if (nxt.kind == FusedStepKind::FusedGateUpSwiGLU || nxt.kind == FusedStepKind::FusedGateUpGeGLU) {
                const int gi = (nxt.gate_op_idx >= 0) ? nxt.gate_op_idx : nxt.op_begin;
                const int ui = (nxt.up_op_idx   >= 0) ? nxt.up_op_idx   : (nxt.op_begin + 1);
                const DeviceWeight* wg = find_weight(ops[static_cast<size_t>(gi)].weight);
                const DeviceWeight* wu = find_weight(ops[static_cast<size_t>(ui)].weight);
                const bool ok = can_use_tc_mmq_weight(wg, curL) && can_use_tc_mmq_weight(wu, curL);
                if (ok && out_fullk) {
                    *out_fullk = use_fullk_tc_mmq_weight(wg, curL) && use_fullk_tc_mmq_weight(wu, curL);
                }
                return ok;
            }
            if ((nxt.kind == FusedStepKind::SingleOp || nxt.kind == FusedStepKind::FusedLinearResidual) &&
                ops[static_cast<size_t>(nxt.op_begin)].op == OpType::LINEAR) {
                const DeviceWeight* nw = find_weight(ops[static_cast<size_t>(nxt.op_begin)].weight);
                const bool ok = can_use_tc_mmq_weight(nw, curL);
                if (ok && out_fullk) *out_fullk = use_fullk_tc_mmq_weight(nw, curL);
                return ok;
            }
            return false;
        };

        auto is_fp16_tc_weight = [&](const DeviceWeight* w, int curL, int group_out_dim = 0) -> bool {
            if (!w || !policy_.has_fp16_tc || curL <= 1) return false;
            if (w->has_st_quant()) return !st_quant_use_mmq(w, curL);
            const std::string* kv = kernel_for_weight(w, curL);
            if (kernel_is_q8gemm(kv) || kernel_is_any_mmq(kv)) return false;
            const int eff_out = (group_out_dim > 0) ? group_out_dim : w->out_dim;
            return (w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                    w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                    w->type == cuda_detail::GgmlTensorType::Q4_K ||
                    w->type == cuda_detail::GgmlTensorType::Q6_K ||
                    w->type == cuda_detail::GgmlTensorType::F16 ||
                    (w->type == cuda_detail::GgmlTensorType::Q8_0 &&
                     (kernel_is(kv, "cuda.gemm.fp16_cublas") ||
                      policy_.use_fp16_tc_for_q8(curL, eff_out, w->in_dim) ||
                      can_use_wxa16_weight(w, curL))));
        };

        auto next_step_uses_fp16_tc = [&](int cur_step_i, int curL) -> bool {
            if (curL <= 1 || !policy_.has_fp16_tc || cur_step_i + 1 >= static_cast<int>(compiled.exec_plan.size())) {
                return false;
            }
            const auto& nxt = compiled.exec_plan[static_cast<size_t>(cur_step_i + 1)];
            if (nxt.op_begin == slice_op) return false;
            if (nxt.kind == FusedStepKind::FusedQKV) {
                const DeviceWeight* wq = find_weight(ops[static_cast<size_t>(nxt.op_begin)].weight);
                const DeviceWeight* wk = find_weight(ops[static_cast<size_t>(nxt.op_begin + 1)].weight);
                const DeviceWeight* wv = find_weight(ops[static_cast<size_t>(nxt.op_begin + 2)].weight);
                if (!wq || !wk || !wv) return false;
                const int tot_out = wq->out_dim + wk->out_dim + wv->out_dim;
                const size_t qb   = static_cast<size_t>(tot_out) * static_cast<size_t>(wq->in_dim) * sizeof(half);
                if (can_use_mmq_weight(wq, curL, qb) && can_use_mmq_weight(wk, curL, qb) && can_use_mmq_weight(wv, curL, qb)) {
                    return false;
                }
                return is_fp16_tc_weight(wq, curL, tot_out) &&
                       is_fp16_tc_weight(wk, curL, tot_out) &&
                       is_fp16_tc_weight(wv, curL, tot_out);
            }
            if (nxt.kind == FusedStepKind::FusedGateUpSwiGLU || nxt.kind == FusedStepKind::FusedGateUpGeGLU) {
                const int gi = (nxt.gate_op_idx >= 0) ? nxt.gate_op_idx : nxt.op_begin;
                const int ui = (nxt.up_op_idx   >= 0) ? nxt.up_op_idx   : (nxt.op_begin + 1);
                const DeviceWeight* wg = find_weight(ops[static_cast<size_t>(gi)].weight);
                const DeviceWeight* wu = find_weight(ops[static_cast<size_t>(ui)].weight);
                if (!wg || !wu) return false;
                if (can_use_mmq_weight(wg, curL) && can_use_mmq_weight(wu, curL)) return false;
                const int tot_out = wg->out_dim + wu->out_dim;
                return is_fp16_tc_weight(wg, curL, tot_out) && is_fp16_tc_weight(wu, curL, tot_out);
            }
            if ((nxt.kind == FusedStepKind::SingleOp || nxt.kind == FusedStepKind::FusedLinearResidual) &&
                ops[static_cast<size_t>(nxt.op_begin)].op == OpType::LINEAR) {
                const DeviceWeight* nw = find_weight(ops[static_cast<size_t>(nxt.op_begin)].weight);
                return nw && !can_use_mmq_weight(nw, curL) && is_fp16_tc_weight(nw, curL);
            }
            return false;
        };

        auto prefill_slot_read_after = [&](int after_op_idx, const std::string& slot) -> bool {
            if (slot.empty() || slot == "logits") return true;
            for (int k = after_op_idx + 1; k < static_cast<int>(ops.size()); ++k) {
                const auto& nk = ops[static_cast<size_t>(k)];
                if (nk.in0 == slot || nk.in1 == slot || nk.in2 == slot) return true;
            }
            return false;
        };

        const int n_plan = static_cast<int>(compiled.exec_plan.size());
        const bool use_cross_step_pf = (!slot_rows_ptr && !prefill_tight_vram_ && dequant_stream_ != nullptr &&
                                        policy_.has_fp16_tc && policy_.sm_count >= 80 && L > 1);
        pf_.clear_all();
        struct PrefetchDrainGuard {
            CudaBackend* self;
            ~PrefetchDrainGuard() { self->drain_prefill_prefetch_on_stream(); }
        } pf_guard{this};

        auto describe_step_fp16_pf = [&](int s, int curL) -> PrefillPrefetchTarget {
            PrefillPrefetchTarget tgt;
            if (!use_cross_step_pf || curL <= 1 || s < 0 || s >= n_plan) return tgt;
            const auto& st = compiled.exec_plan[static_cast<size_t>(s)];
            if (st.op_begin == slice_op) return tgt;
            if (st.kind == FusedStepKind::FusedQKV) {
                const DeviceWeight* wq = find_weight(ops[static_cast<size_t>(st.op_begin)].weight);
                const DeviceWeight* wk = find_weight(ops[static_cast<size_t>(st.op_begin + 1)].weight);
                const DeviceWeight* wv = find_weight(ops[static_cast<size_t>(st.op_begin + 2)].weight);
                if (!wq || !wk || !wv) return tgt;
                const int tot_out = wq->out_dim + wk->out_dim + wv->out_dim;
                const size_t qb   = static_cast<size_t>(tot_out) * static_cast<size_t>(wq->in_dim) * sizeof(half);
                if (can_use_mmq_weight(wq, curL, qb) && can_use_mmq_weight(wk, curL, qb) && can_use_mmq_weight(wv, curL, qb)) return tgt;
                if (can_use_wxa16_weight(wq, curL) && can_use_wxa16_weight(wk, curL) && can_use_wxa16_weight(wv, curL)) return tgt;
                if (is_fp16_tc_weight(wq, curL, tot_out) && is_fp16_tc_weight(wk, curL, tot_out) && is_fp16_tc_weight(wv, curL, tot_out)) {
                    const size_t w_elems   = static_cast<size_t>(tot_out) * static_cast<size_t>(wq->in_dim);
                    const size_t tmp_elems = static_cast<size_t>(curL) * static_cast<size_t>(tot_out);
                    if (w_elems <= policy_.prefill_tile_f16_elems() && tmp_elems <= (32ULL << 20)) {
                        tgt = {PrefillPrefetchTarget::Kind::BatchedQKV, wq, wk, wv, wq->out_dim, w_elems};
                    }
                }
                return tgt;
            }
            if (st.kind == FusedStepKind::FusedGateUpSwiGLU || st.kind == FusedStepKind::FusedGateUpGeGLU) {
                const int gi = (st.gate_op_idx >= 0) ? st.gate_op_idx : st.op_begin;
                const int ui = (st.up_op_idx   >= 0) ? st.up_op_idx   : (st.op_begin + 1);
                const DeviceWeight* wg = find_weight(ops[static_cast<size_t>(gi)].weight);
                const DeviceWeight* wu = find_weight(ops[static_cast<size_t>(ui)].weight);
                if (!wg || !wu || wg->out_dim != wu->out_dim) return tgt;
                if (can_use_mmq_weight(wg, curL) && can_use_mmq_weight(wu, curL)) return tgt;
                if (can_use_wxa16_weight(wg, curL) && can_use_wxa16_weight(wu, curL)) return tgt;
                const int tot_out = wg->out_dim * 2;
                if (is_fp16_tc_weight(wg, curL, tot_out) && is_fp16_tc_weight(wu, curL, tot_out)) {
                    const size_t tmp_f32_need = (static_cast<size_t>(curL) * static_cast<size_t>(tot_out) + 1u) / 2u;
                    if (tmp_f32_need <= (32ULL << 20)) {
                        const size_t w_elems = static_cast<size_t>(tot_out) * static_cast<size_t>(wg->in_dim);
                        if (w_elems <= policy_.prefill_tile_f16_elems()) {
                            tgt = {PrefillPrefetchTarget::Kind::BatchedGateUp, wg, wu, nullptr, wg->out_dim, w_elems};
                        } else {
                            const int ch = policy_.prefill_wave_chunk_rows(wg->out_dim, wg->in_dim, curL);
                            const int rc0 = std::min(ch, wg->out_dim);
                            tgt = {PrefillPrefetchTarget::Kind::Single, wg, nullptr, nullptr, rc0,
                                   static_cast<size_t>(rc0) * static_cast<size_t>(wg->in_dim)};
                        }
                    }
                }
                return tgt;
            }
            if (st.kind == FusedStepKind::FusedLinearResidual) {
                const auto& nl = ops[static_cast<size_t>(st.op_begin)];
                const auto& na = ops[static_cast<size_t>(st.op_begin + 1)];
                const std::string& res_slot = (na.in0 == nl.out) ? na.in1 : na.in0;
                const DeviceWeight* w = find_weight(nl.weight);
                if (w && w->type != cuda_detail::GgmlTensorType::F16 &&
                    na.out == res_slot && na.out != nl.in0 &&
                    !can_use_mmq_weight(w, curL) && !can_use_wxa16_weight(w, curL) && is_fp16_tc_weight(w, curL)) {
                    const int ch  = policy_.prefill_wave_chunk_rows(w->out_dim, w->in_dim, curL);
                    const int rc0 = std::min(ch, w->out_dim);
                    tgt = {PrefillPrefetchTarget::Kind::Single, w, nullptr, nullptr, rc0,
                           static_cast<size_t>(rc0) * static_cast<size_t>(w->in_dim)};
                }
                return tgt;
            }
            if (st.kind == FusedStepKind::SingleOp && ops[static_cast<size_t>(st.op_begin)].op == OpType::LINEAR) {
                const DeviceWeight* w = find_weight(ops[static_cast<size_t>(st.op_begin)].weight);
                if (w && w->type != cuda_detail::GgmlTensorType::F16 &&
                    !can_use_mmq_weight(w, curL) && !can_use_wxa16_weight(w, curL) && is_fp16_tc_weight(w, curL)) {
                    const int ch  = policy_.prefill_wave_chunk_rows(w->out_dim, w->in_dim, curL);
                    const int rc0 = std::min(ch, w->out_dim);
                    tgt = {PrefillPrefetchTarget::Kind::Single, w, nullptr, nullptr, rc0,
                           static_cast<size_t>(rc0) * static_cast<size_t>(w->in_dim)};
                }
                return tgt;
            }
            return tgt;
        };

        auto find_next_fp16_tc_target = [&](int start_s, int curL) -> PrefillPrefetchTarget {
            if (!use_cross_step_pf || curL <= 1) return PrefillPrefetchTarget{};
            for (int s = start_s; s < n_plan; ++s) {
                const auto& st = compiled.exec_plan[static_cast<size_t>(s)];
                if (st.op_begin == slice_op) break;
                PrefillPrefetchTarget t = describe_step_fp16_pf(s, curL);
                if (t.valid()) return t;
                // Stop scanning if an intervening non-FP16-TC GEMM step runs (avoid HBM contention)
                if (st.kind == FusedStepKind::FusedQKV ||
                    st.kind == FusedStepKind::FusedGateUpSwiGLU ||
                    st.kind == FusedStepKind::FusedGateUpGeGLU ||
                    st.kind == FusedStepKind::FusedLinearResidual ||
                    (st.kind == FusedStepKind::SingleOp && ops[static_cast<size_t>(st.op_begin)].op == OpType::LINEAR)) {
                    break;
                }
            }
            return PrefillPrefetchTarget{};
        };

        // Pre-size BOTH ping-pong FP16 weight buffers once before entering the loop so dequant_stream_ never hits realloc!
        if (use_cross_step_pf) {
            size_t max_pf_elems = 0;
            for (int s = 0; s < n_plan; ++s) {
                if (compiled.exec_plan[static_cast<size_t>(s)].op_begin == slice_op) break;
                const auto t = describe_step_fp16_pf(s, L);
                if (t.valid() && t.total_elems > max_pf_elems) max_pf_elems = t.total_elems;
            }
            if (max_pf_elems > 0) {
                if (!ensure_fp16_w_buf(max_pf_elems) || !ensure_fp16_w_buf2(max_pf_elems)) return false;
                const auto first_pf = find_next_fp16_tc_target(0, L);
                if (first_pf.valid()) start_prefill_prefetch(first_pf, 0);
            }
        }

        const bool do_step_ev = (out_step_us != nullptr && n_plan > 0);
        struct EventPoolGuard {
            std::vector<cudaEvent_t> evs;
            cudaEvent_t* p_ev0 = nullptr;
            cudaEvent_t* p_ev1 = nullptr;
            ~EventPoolGuard() {
                for (auto e : evs) if (e) cudaEventDestroy(e);
                if (p_ev0 && *p_ev0) { cudaEventDestroy(*p_ev0); *p_ev0 = nullptr; }
                if (p_ev1 && *p_ev1) { cudaEventDestroy(*p_ev1); *p_ev1 = nullptr; }
            }
        } ev_pool{{}, &ev0, &ev1};
        auto& step_ev = ev_pool.evs;
        std::vector<std::pair<int, int>> step_spans;
        if (do_step_ev) {
            step_ev.resize(static_cast<size_t>(n_plan) + 1u, nullptr);
            for (auto& e : step_ev) cudaEventCreate(&e);
            step_spans.reserve(static_cast<size_t>(n_plan));
            cudaEventRecord(step_ev[0], stream_);
        }
        auto destroy_step_ev = [&]() {};
        struct StepEventGuard {
            bool active;
            int  s_begin;
            int& s_cur;
            cudaStream_t stream;
            std::vector<cudaEvent_t>& evs;
            std::vector<std::pair<int, int>>& spans;
            ~StepEventGuard() {
                if (active) {
                    const size_t idx = spans.size();
                    if (idx + 1u < evs.size()) {
                        cudaEventRecord(evs[idx + 1u], stream);
                        spans.emplace_back(s_begin, s_cur);
                    }
                }
            }
        };

        for (int step_i = 0; step_i < n_plan; ++step_i) {
            StepEventGuard step_guard{do_step_ev, step_i, step_i, stream_, step_ev, step_spans};
            const auto& step = compiled.exec_plan[static_cast<size_t>(step_i)];
            if (step.op_begin == slice_op && cur_L > 1) {
                drain_prefill_prefetch_on_stream();
                for (const auto& sname : compiled.slice_live_slots) {
                    const int dim = compiled.slot_feature_dims.at(sname);
                    float* buf = slot_bufs_.at(sname);
                    LLMOO_CUDA_CHECK(cudaMemcpyAsync(
                        buf, buf + static_cast<size_t>(cur_L - 1) * static_cast<size_t>(dim),
                        static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                }
                cur_n_past = n_past + cur_L - 1;
                cur_L      = 1;
                prefill_q8_slot_.clear();
                prefill_q8_L_ = 0;
                prefill_f16_slot_.clear();
                prefill_f16_L_ = 0;
                prefill_mmq_slot_.clear();
                prefill_mmq_L_ = 0;
                prefill_mmq_has_s_ = false;
                prefill_mmq_pack_slot_.clear();
                prefill_mmq_pack_L_ = 0;
                prefill_mmq_pack_K_ = 0;
            }

            // Prefill Sandwich-Norm Fusion: PostRMSNorm(branch->tmp) + FusedResidualNorm(x+=tmp, PreRMSNorm(x->y + y_f16))
            if (!slot_rows_ptr && cur_L > 1 && step.kind == FusedStepKind::SingleOp && step_i + 1 < n_plan) {
                const auto& next_step = compiled.exec_plan[static_cast<size_t>(step_i + 1)];
                if (next_step.kind == FusedStepKind::FusedResidualNorm && next_step.op_begin != slice_op) {
                    const auto& npost = ops[static_cast<size_t>(step.op_begin)];
                    const auto& spost = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                    const auto& nres  = ops[static_cast<size_t>(next_step.op_begin)];
                    const auto& npre  = ops[static_cast<size_t>(next_step.op_begin + 1)];
                    const auto& spre  = compiled.op_shapes[static_cast<size_t>(next_step.op_begin + 1)];
                    if (npost.op == OpType::RMS_NORM && !npost.weight.empty() && !npre.weight.empty()) {
                        const DeviceWeight* wpost = find_weight(npost.weight);
                        const DeviceWeight* wpre  = find_weight(npre.weight);
                        const int slot_dim = (spost.in0_dim > 0) ? spost.in0_dim : (wpost ? wpost->in_dim : 0);
                        if (wpost && wpre && wpost->in_dim == wpre->in_dim && wpost->in_dim == slot_dim &&
                            (nres.in0 == npost.out || nres.in1 == npost.out) &&
                            !prefill_slot_read_after(next_step.op_begin, npost.out)) {
                            const std::string& x_slot = (nres.in0 == npost.out) ? nres.in1 : nres.in0;
                            float* px_out = slot_bufs_.at(nres.out);
                            float* px_in  = slot_bufs_.at(x_slot);
                            if (px_out == px_in) {
                                prof_begin();
                                const int D = wpost->in_dim;
                                const float eps_post = (spost.eps > 0.0f) ? spost.eps : cfg_.get_float("rms_eps", 1e-6f);
                                const float eps_pre  = (spre.eps  > 0.0f) ? spre.eps  : cfg_.get_float("rms_eps", 1e-6f);
                                const bool emit_f16  = (next_step_uses_fp16_tc(step_i + 1, cur_L) &&
                                                        ensure_prefill_f16_buf(static_cast<size_t>(cur_L) * static_cast<size_t>(D)));
                                cuda_kernels::fused_postnorm_res_prenorm_prefill_kernel<<<cur_L, 256, 0, stream_>>>(
                                    px_in, slot_bufs_.at(npost.in0), wpost->d_f32, wpre->d_f32,
                                    slot_bufs_.at(npre.out), emit_f16 ? d_act_f16_ : nullptr,
                                    cur_L, D, eps_post, npost.attr.add_one_weight, eps_pre, npre.attr.add_one_weight);
                                if (emit_f16) {
                                    prefill_f16_slot_ = npre.out;
                                    prefill_f16_L_    = cur_L;
                                } else if (prefill_f16_slot_ == npre.out || prefill_f16_slot_ == nres.out) {
                                    prefill_f16_slot_.clear();
                                }
                                prefill_q8_slot_.clear();
                                prefill_mmq_slot_.clear();
                                prefill_mmq_pack_slot_.clear();
                                prof_end(2);
                                ++step_i;
                                continue;
                            }
                        }
                    }
                }
            }

            // Prefill Universal Q/K Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache Fusion (1 launch across all cur_L tokens!)
            if (!slot_rows_ptr && cur_L > 1 && step_i + 2 < n_plan) {
                int qn_op = -1, kn_op = -1, qr_op = -1, krc_step = -1, vc_op = -1;
                int end_s = step_i;
                for (int s = step_i; s < std::min(n_plan, step_i + 5); ++s) {
                    const auto& st = compiled.exec_plan[static_cast<size_t>(s)];
                    if (s > step_i && st.op_begin == slice_op) break;
                    if (st.kind == FusedStepKind::FusedRopeCache && krc_step < 0) {
                        krc_step = s;
                        end_s = s + 1;
                    } else if (st.kind == FusedStepKind::SingleOp) {
                        const auto& nd = ops[static_cast<size_t>(st.op_begin)];
                        if (nd.op == OpType::RMS_NORM && !nd.weight.empty()) {
                            const DeviceWeight* wn = find_weight(nd.weight);
                            const auto& shn = compiled.op_shapes[static_cast<size_t>(st.op_begin)];
                            if (!wn || wn->in_dim <= 0 || shn.in0_dim < wn->in_dim || (shn.in0_dim % wn->in_dim) != 0 || wn->in_dim > 512) {
                                break;
                            }
                            if (qn_op < 0) { qn_op = st.op_begin; end_s = s + 1; }
                            else if (kn_op < 0) { kn_op = st.op_begin; end_s = s + 1; }
                            else break;
                        } else if (nd.op == OpType::ROPE_NEOX && qr_op < 0) {
                            qr_op = st.op_begin;
                            end_s = s + 1;
                        } else if ((nd.op == OpType::CACHE_APPEND || nd.op == OpType::CACHE_RING) && vc_op < 0) {
                            vc_op = st.op_begin;
                            end_s = s + 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                    if (qr_op >= 0 && krc_step >= 0 && vc_op >= 0) break;
                }
                if (qr_op >= 0 && krc_step >= 0 && vc_op >= 0) {
                    const auto& n_qr = ops[static_cast<size_t>(qr_op)];
                    const auto& s_qr = compiled.op_shapes[static_cast<size_t>(qr_op)];
                    const auto& st_k = compiled.exec_plan[static_cast<size_t>(krc_step)];
                    const auto& n_kr = ops[static_cast<size_t>(st_k.op_begin)];
                    const auto& n_kc = ops[static_cast<size_t>(st_k.op_begin + 1)];
                    const auto& s_kr = compiled.op_shapes[static_cast<size_t>(st_k.op_begin)];
                    const auto& n_vc = ops[static_cast<size_t>(vc_op)];
                    const auto& s_vc = compiled.op_shapes[static_cast<size_t>(vc_op)];

                    const int cur_hd   = s_qr.head_dim;
                    const int cur_nhq  = s_qr.n_head;
                    const int cur_nhk  = (s_kr.n_head > 0) ? s_kr.n_head : s_kr.n_head_kv;
                    const int cur_hd_k = (s_kr.head_dim > 0) ? s_kr.head_dim : cur_hd;
                    const float rbase_q = (s_qr.rope_base > 0.0f) ? s_qr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                    const float rbase_k = (s_kr.rope_base > 0.0f) ? s_kr.rope_base : cfg_.get_float("rope_base", 1000000.0f);

                    const OpNode* qnorm_nd = nullptr;
                    const OpShapeInfo* qnorm_sh = nullptr;
                    const OpNode* knorm_nd = nullptr;
                    const OpShapeInfo* knorm_sh = nullptr;
                    int matched_norms = 0;
                    int total_norms   = (qn_op >= 0 ? 1 : 0) + (kn_op >= 0 ? 1 : 0);
                    for (int nop : {qn_op, kn_op}) {
                        if (nop < 0) continue;
                        const auto& nn = ops[static_cast<size_t>(nop)];
                        if (nn.out == n_qr.in0 && !qnorm_nd && !prefill_slot_read_after(qr_op, nn.out)) {
                            qnorm_nd = &nn; qnorm_sh = &compiled.op_shapes[static_cast<size_t>(nop)]; ++matched_norms;
                        } else if (nn.out == n_kr.in0 && !knorm_nd && !prefill_slot_read_after(st_k.op_begin, nn.out)) {
                            knorm_nd = &nn; knorm_sh = &compiled.op_shapes[static_cast<size_t>(nop)]; ++matched_norms;
                        }
                    }

                    const auto& dck = caches_.at(n_kc.weight);
                    const auto& dcv = caches_.at(n_vc.weight);
                    if (matched_norms == total_norms &&
                        cur_hd > 0 && cur_hd <= 512 && cur_hd == cur_hd_k &&
                        cur_nhq > 0 && cur_nhk > 0 &&
                        dcv.spec.feature_dim == cur_nhk * cur_hd &&
                        rbase_q == rbase_k &&
                        n_qr.weight == n_kr.weight &&
                        n_qr.attr.rope_rotary == n_kr.attr.rope_rotary &&
                        n_qr.attr.rope_interleaved == n_kr.attr.rope_interleaved &&
                        !n_qr.attr.rope_3d && !n_kr.attr.rope_3d &&
                        (!qnorm_nd || find_weight(qnorm_nd->weight)->in_dim == cur_hd) &&
                        (!knorm_nd || find_weight(knorm_nd->weight)->in_dim == cur_hd)) {
                        prof_begin();
                        const int layer_k = std::max(0, n_kc.layer_idx);
                        const int layer_v = std::max(0, n_vc.layer_idx);
                        half* k_layer_ptr = dck.layer_ptr(layer_k);
                        half* v_layer_ptr = dcv.layer_ptr(layer_v);
                        const float* wqn  = qnorm_nd ? find_weight(qnorm_nd->weight)->d_f32 : nullptr;
                        const float* wkn  = knorm_nd ? find_weight(knorm_nd->weight)->d_f32 : nullptr;
                        const float eps_q = (qnorm_sh && qnorm_sh->eps > 0.0f) ? qnorm_sh->eps : cfg_.get_float("rms_eps", 1e-6f);
                        const float eps_k = (knorm_sh && knorm_sh->eps > 0.0f) ? knorm_sh->eps : cfg_.get_float("rms_eps", 1e-6f);
                        const float* rf_ptr = (!n_qr.weight.empty() && find_weight(n_qr.weight)) ? find_weight(n_qr.weight)->d_f32 : nullptr;
                        const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * n_qr.attr.rope_rotary));
                        const int rlen_k = (n_kc.op == OpType::CACHE_RING) ? ((n_kc.attr.ring_len > 0) ? n_kc.attr.ring_len : dck.spec.length) : 0;
                        const int rlen_v = (n_vc.op == OpType::CACHE_RING) ? ((s_vc.ring_len > 0) ? s_vc.ring_len : dcv.spec.length) : 0;
                        if (rlen_k > 0 && !save_ring_backup_if_needed(n_kc.weight, layer_k, k_layer_ptr, rlen_k, dck.spec.feature_dim, cur_L, cur_n_past)) {
                            step_guard.active = false; destroy_step_ev(); return false;
                        }
                        if (rlen_v > 0 && !save_ring_backup_if_needed(n_vc.weight, layer_v, v_layer_ptr, rlen_v, dcv.spec.feature_dim, cur_L, cur_n_past)) {
                            step_guard.active = false; destroy_step_ev(); return false;
                        }
                        const std::string& q_in_slot = qnorm_nd ? qnorm_nd->in0 : n_qr.in0;
                        const std::string& k_in_slot = knorm_nd ? knorm_nd->in0 : n_kr.in0;
                        float* pq_in  = slot_bufs_.at(q_in_slot);
                        float* pq_out = slot_bufs_.at(n_qr.out);
                        float* pk_in  = slot_bufs_.at(k_in_slot);
                        float* pv_in  = slot_bufs_.at(n_vc.in0);
                        const int blk_t = (cur_hd <= 64) ? 64 : 128;
                        const bool q_out_aliases_kv = (pq_out == pk_in || pq_out == pv_in);
                        if (!q_out_aliases_kv) {
                            dim3 grid_qk(cur_L, cur_nhq + cur_nhk + cur_nhk);
                            cuda_kernels::fused_qk_norm_rope_kv_cache_prefill_kernel<<<grid_qk, blk_t, 0, stream_>>>(
                                pq_in, pq_out, pk_in, k_layer_ptr, pv_in, v_layer_ptr,
                                wqn, wkn,
                                eps_q, qnorm_nd ? qnorm_nd->attr.add_one_weight : false,
                                eps_k, knorm_nd ? knorm_nd->attr.add_one_weight : false,
                                cur_L, cur_nhq, cur_nhk, cur_hd, cur_n_past, rbase_q, rf_ptr, rope_dim,
                                rlen_k, rlen_v, n_qr.attr.rope_interleaved, 0);
                        } else {
                            // Physical buffer aliasing (IR liveness reused k_in/v_in buffer for q_out):
                            // run K+V cache write first, then Q norm+RoPE write so zero cross-block race occurs at any L!
                            dim3 grid_kv(cur_L, cur_nhk + cur_nhk);
                            cuda_kernels::fused_qk_norm_rope_kv_cache_prefill_kernel<<<grid_kv, blk_t, 0, stream_>>>(
                                pq_in, pq_out, pk_in, k_layer_ptr, pv_in, v_layer_ptr,
                                wqn, wkn,
                                eps_q, qnorm_nd ? qnorm_nd->attr.add_one_weight : false,
                                eps_k, knorm_nd ? knorm_nd->attr.add_one_weight : false,
                                cur_L, cur_nhq, cur_nhk, cur_hd, cur_n_past, rbase_q, rf_ptr, rope_dim,
                                rlen_k, rlen_v, n_qr.attr.rope_interleaved, cur_nhq);
                            dim3 grid_q(cur_L, cur_nhq);
                            cuda_kernels::fused_qk_norm_rope_kv_cache_prefill_kernel<<<grid_q, blk_t, 0, stream_>>>(
                                pq_in, pq_out, pk_in, k_layer_ptr, pv_in, v_layer_ptr,
                                wqn, wkn,
                                eps_q, qnorm_nd ? qnorm_nd->attr.add_one_weight : false,
                                eps_k, knorm_nd ? knorm_nd->attr.add_one_weight : false,
                                cur_L, cur_nhq, cur_nhk, cur_hd, cur_n_past, rbase_q, rf_ptr, rope_dim,
                                rlen_k, rlen_v, n_qr.attr.rope_interleaved, 0);
                        }
                        slot_cache_map_[n_kc.out] = {n_kc.weight, layer_k};
                        slot_cache_map_[n_vc.out] = {n_vc.weight, layer_v};
                        if (prefill_q8_slot_ == n_qr.out)  prefill_q8_slot_.clear();
                        if (prefill_f16_slot_ == n_qr.out) prefill_f16_slot_.clear();
                        if (prefill_mmq_slot_ == n_qr.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == n_qr.out) prefill_mmq_pack_slot_.clear();
                        prof_end(3);
                        step_i = end_s - 1;
                        continue;
                    }
                }
            }

            // Prefill Zero-Dequant MMQ FusedQKV (sm_61 all M>1; sm_75 roofline Stream-K INT8-TC MMQ)
            if (step.kind == FusedStepKind::FusedQKV) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(nq.in0);
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                const size_t qkv_f16_bytes = (wq && wk && wv)
                    ? (static_cast<size_t>(wq->out_dim + wk->out_dim + wv->out_dim) * static_cast<size_t>(wq->in_dim) * sizeof(half))
                    : 0u;
                if (op_L > 1 &&
                    can_use_mmq_weight(wq, op_L, qkv_f16_bytes) &&
                    can_use_mmq_weight(wk, op_L, qkv_f16_bytes) &&
                    can_use_mmq_weight(wv, op_L, qkv_f16_bytes)) {
                    prof_begin();
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    if (!run_mmq_linear(wq, bq, nullptr, nq.in0, slot_bufs_.at(nq.in0), slot_bufs_.at(nq.out), op_L, qkv_f16_bytes) ||
                        !run_mmq_linear(wk, bk, nullptr, nk.in0, slot_bufs_.at(nk.in0), slot_bufs_.at(nk.out), op_L, qkv_f16_bytes) ||
                        !run_mmq_linear(wv, bv, nullptr, nv.in0, slot_bufs_.at(nv.in0), slot_bufs_.at(nv.out), op_L, qkv_f16_bytes)) {
                        return false;
                    }
                    set_rows(nq.out, op_L); set_rows(nk.out, op_L); set_rows(nv.out, op_L);
                    if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nq.out || prefill_f16_slot_ == nk.out || prefill_f16_slot_ == nv.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == nq.out || prefill_mmq_slot_ == nk.out || prefill_mmq_slot_ == nv.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == nq.out || prefill_mmq_pack_slot_ == nk.out || prefill_mmq_pack_slot_ == nv.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
            }

            // Prefill Ampere+ Zero-Dequant W4A16/W6A16 FP16-TC Stream-K FusedQKV (0 FP16 HBM dequant, 0 tmp split!)
            if (step.kind == FusedStepKind::FusedQKV && policy_.has_int8_tc) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(nq.in0);
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                if (op_L > 1 && can_use_wxa16_weight(wq, op_L) && can_use_wxa16_weight(wk, op_L) && can_use_wxa16_weight(wv, op_L)) {
                    prof_begin();
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    if (!run_wxa16_linear(wq, bq, nullptr, nq.in0, slot_bufs_.at(nq.in0), slot_bufs_.at(nq.out), op_L) ||
                        !run_wxa16_linear(wk, bk, nullptr, nk.in0, slot_bufs_.at(nk.in0), slot_bufs_.at(nk.out), op_L) ||
                        !run_wxa16_linear(wv, bv, nullptr, nv.in0, slot_bufs_.at(nv.in0), slot_bufs_.at(nv.out), op_L)) {
                        return false;
                    }
                    set_rows(nq.out, op_L); set_rows(nk.out, op_L); set_rows(nv.out, op_L);
                    if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nq.out || prefill_f16_slot_ == nk.out || prefill_f16_slot_ == nv.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == nq.out || prefill_mmq_slot_ == nk.out || prefill_mmq_slot_ == nv.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == nq.out || prefill_mmq_pack_slot_ == nk.out || prefill_mmq_pack_slot_ == nv.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
            }

            // Prefill Contiguous Batched FP16 TensorCore FusedQKV (1 cublasGemmEx + 1 split+bias kernel + cross-step prefetch!)
            if (step.kind == FusedStepKind::FusedQKV && policy_.has_fp16_tc) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(nq.in0);
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                if (op_L > 1 && wq && wk && wv) {
                    const int tot_out = wq->out_dim + wk->out_dim + wv->out_dim;
                    if (is_fp16_tc_weight(wq, op_L, tot_out) && is_fp16_tc_weight(wk, op_L, tot_out) && is_fp16_tc_weight(wv, op_L, tot_out)) {
                    const size_t w_elems   = static_cast<size_t>(tot_out) * static_cast<size_t>(wq->in_dim);
                    const size_t tmp_elems = static_cast<size_t>(op_L) * static_cast<size_t>(tot_out);
                    const size_t max_qkv_w = (policy_.sm_count >= 80) ? policy_.prefill_tile_f16_elems() : (size_t(16) << 20);
                    if (w_elems <= max_qkv_w && tmp_elems <= (32ULL << 20)) {
                        prof_begin();
                        if (!ensure_prefill_f16_act(nq.in0, slot_bufs_.at(nq.in0), op_L, wq->in_dim) ||
                            !ensure_fp16_w_buf(w_elems) ||
                            !ensure_prefill_tmp_f32(tmp_elems)) {
                            return false;
                        }
                        PrefillPrefetchTarget want{PrefillPrefetchTarget::Kind::BatchedQKV, wq, wk, wv, wq->out_dim, w_elems};
                        half* d_w = d_fp16_buf_;
                        int used_b = 0;
                        if (use_cross_step_pf && pf_.active && pf_.target.matches(want)) {
                            used_b = pf_.buf_idx;
                            pf_.active = false;
                            pf_.target = PrefillPrefetchTarget{};
                            cudaStreamWaitEvent(stream_, ev_deq_[used_b], 0);
                            d_w = (used_b == 0) ? d_fp16_buf_ : d_fp16_buf2_;
                        } else {
                            if (pf_.active) drain_prefill_prefetch_on_stream();
                            dequant_weight_rows_to_f16(wq, d_w, 0, wq->out_dim);
                            dequant_weight_rows_to_f16(wk, d_w + static_cast<size_t>(wq->out_dim) * static_cast<size_t>(wq->in_dim), 0, wk->out_dim);
                            dequant_weight_rows_to_f16(wv, d_w + static_cast<size_t>(wq->out_dim + wk->out_dim) * static_cast<size_t>(wq->in_dim), 0, wv->out_dim);
                        }

                        const float alpha = 1.0f, beta = 0.0f;
                        cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                                     tot_out, op_L, wq->in_dim,
                                     &alpha,
                                     d_w, CUDA_R_16F, wq->in_dim,
                                     d_act_f16_, CUDA_R_16F, wq->in_dim,
                                     &beta,
                                     d_prefill_tmp_, CUDA_R_32F, tot_out,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        if (use_cross_step_pf) {
                            cudaEventRecord(ev_gemm_[used_b], stream_);
                            pf_.ev_gemm_valid[used_b] = true;
                            const auto nxt_pf = find_next_fp16_tc_target(step_i + 1, op_L);
                            if (nxt_pf.valid()) start_prefill_prefetch(nxt_pf, used_b ^ 1);
                        }

                        const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                        const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                        const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                        cuda_kernels::split_qkv_bias_f32_kernel<<<(tmp_elems + 255u) / 256u, 256, 0, stream_>>>(
                            d_prefill_tmp_, bq, bk, bv,
                            slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                            op_L, wq->out_dim, wk->out_dim, wv->out_dim);

                        set_rows(nq.out, op_L); set_rows(nk.out, op_L); set_rows(nv.out, op_L);
                        if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) prefill_q8_slot_.clear();
                        if (prefill_f16_slot_ == nq.out || prefill_f16_slot_ == nk.out || prefill_f16_slot_ == nv.out) prefill_f16_slot_.clear();
                        if (prefill_mmq_slot_ == nq.out || prefill_mmq_slot_ == nk.out || prefill_mmq_slot_ == nv.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == nq.out || prefill_mmq_pack_slot_ == nk.out || prefill_mmq_pack_slot_ == nv.out) prefill_mmq_pack_slot_.clear();
                        prof_end(0);
                        continue;
                    }
                    }
                }
            }

            // Prefill Zero-Dequant MMQ FusedGateUp (sm_61 all M>1; sm_75 fused Q4_K Gate+Up+GLU + general MMQ)
            if (step.kind == FusedStepKind::FusedGateUpSwiGLU || step.kind == FusedStepKind::FusedGateUpGeGLU) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(ng.in0);
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (op_L > 1 && can_use_mmq_weight(wg, op_L) && can_use_mmq_weight(wu, op_L) && wg->out_dim == wu->out_dim) {
                    prof_begin();
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    bool direct_mmq_q8 = false;
                    bool direct_f16    = false;
                    if (!slot_rows_ptr && step.op_begin + 3 < static_cast<int>(ops.size())) {
                        const auto& next_op = ops[static_cast<size_t>(step.op_begin + 3)];
                        if (next_op.op == OpType::LINEAR && next_op.in0 == ns.out &&
                            !prefill_slot_read_after(step.op_begin + 3, ns.out)) {
                            const DeviceWeight* nw = find_weight(next_op.weight);
#if LLMOO_HAS_CUDA_MMQ_DP4A
                            if ((wg->out_dim & 31) == 0 && can_use_mmq_weight(nw, op_L) &&
                                ensure_prefill_mmq_bufs(op_L, wg->out_dim)) {
                                direct_mmq_q8 = true;
                            } else
#endif
                            if (is_fp16_tc_weight(nw, op_L) &&
                                ensure_prefill_f16_buf(static_cast<size_t>(op_L) * static_cast<size_t>(wg->out_dim))) {
                                direct_f16 = true;
                            }
                        }
                    }

                    // Single-kernel Full-K Fused Gate + Up + SwiGLU/GeGLU -> Direct In-SMEM Packed Q8_1 (ZERO F32 intermediate traffic!)
#if LLMOO_HAS_CUDA_MMQ_DP4A
                    if (wg->type == cuda_detail::GgmlTensorType::Q4_K &&
                        wu->type == cuda_detail::GgmlTensorType::Q4_K &&
                        can_use_tc_mmq_weight(wg, op_L) && can_use_tc_mmq_weight(wu, op_L) &&
                        use_fullk_tc_mmq_weight(wg, op_L) && use_fullk_tc_mmq_weight(wu, op_L)) {
                        if (!ensure_prefill_mmq_pack_act(ng.in0, slot_bufs_.at(ng.in0), op_L, wg->in_dim)) {
                            return false;
                        }
                        const int M_pad     = ((op_L + 127) / 128) * 128;
                        const int n_tiles_m = M_pad / 128;
                        const int n_tiles   = ((wg->out_dim + 63) / 64) * n_tiles_m;
                        const int out_pack_idx = mmq_pack_cur_ ^ 1;
                        const DeviceWeight* next_down_w =
                            (!slot_rows_ptr && step.op_begin + 3 < static_cast<int>(ops.size()) &&
                             ops[static_cast<size_t>(step.op_begin + 3)].op == OpType::LINEAR)
                                ? find_weight(ops[static_cast<size_t>(step.op_begin + 3)].weight)
                                : nullptr;
                        const bool direct_pack_out = direct_mmq_q8 &&
                                                     ((wg->out_dim & 127) == 0) &&
                                                     can_use_tc_mmq_weight(next_down_w, op_L) &&
                                                     (next_down_w->type == cuda_detail::GgmlTensorType::Q4_K ||
                                                      next_down_w->type == cuda_detail::GgmlTensorType::Q6_K) &&
                                                     hw_supports_fullk_tc_mmq(next_down_w->in_dim) &&
                                                     ensure_prefill_mmq_pack_buf(out_pack_idx, op_L, wg->out_dim);
                        uint4* pack_dst = direct_pack_out ? d_mmq_x_pack_[out_pack_idx] : nullptr;
                        float* f32_dst  = direct_pack_out ? nullptr : slot_bufs_.at(ns.out);
                        if (is_geglu) {
                            if (direct_pack_out) {
                                cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<true, true><<<
                                    n_tiles, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_mmq_x_pack_[mmq_pack_cur_],
                                    f32_dst, pack_dst, op_L, M_pad, wg->out_dim, wg->in_dim, n_tiles_m);
                            } else {
                                cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<true, false><<<
                                    n_tiles, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_mmq_x_pack_[mmq_pack_cur_],
                                    f32_dst, pack_dst, op_L, M_pad, wg->out_dim, wg->in_dim, n_tiles_m);
                            }
                        } else {
                            if (direct_pack_out) {
                                cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<false, true><<<
                                    n_tiles, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_mmq_x_pack_[mmq_pack_cur_],
                                    f32_dst, pack_dst, op_L, M_pad, wg->out_dim, wg->in_dim, n_tiles_m);
                            } else {
                                cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel<false, false><<<
                                    n_tiles, 256, cuda_kernels::MMQ_TC_Q4K_FULLK_SMEM_BYTES, stream_>>>(
                                    wg->d_raw, bg, wu->d_raw, bu, d_mmq_x_pack_[mmq_pack_cur_],
                                    f32_dst, pack_dst, op_L, M_pad, wg->out_dim, wg->in_dim, n_tiles_m);
                            }
                        }
                        if (direct_pack_out) {
                            mmq_pack_cur_          = out_pack_idx;
                            prefill_mmq_pack_slot_ = ns.out;
                            prefill_mmq_pack_L_    = op_L;
                            prefill_mmq_pack_K_    = wg->out_dim;
                            if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                            if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                        } else if (direct_mmq_q8) {
                            llmoo::cuda_mmq::launch_quantize_f32_to_q8_1_batch(
                                slot_bufs_.at(ns.out), d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, op_L, wg->out_dim, stream_);
                            prefill_mmq_slot_  = ns.out;
                            prefill_mmq_L_     = op_L;
                            prefill_mmq_has_s_ = true;
                            if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                            if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                        } else {
                            if (prefill_mmq_slot_ == ns.out)      prefill_mmq_slot_.clear();
                            if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                            if (prefill_f16_slot_ == ns.out)      prefill_f16_slot_.clear();
                        }
                        set_rows(ns.out, op_L);
                        if (prefill_q8_slot_ == ns.out) prefill_q8_slot_.clear();
                        prof_end(0);
                        continue;
                    }
                    // Fallback 40KB Fused Gate+Up for 1-CTA/SM GPUs with <56KB opt-in SMEM
                    if (wg->type == cuda_detail::GgmlTensorType::Q4_K &&
                        wu->type == cuda_detail::GgmlTensorType::Q4_K &&
                        can_use_tc_mmq_weight(wg, op_L) && can_use_tc_mmq_weight(wu, op_L) &&
                        !(policy_.major >= 8 && policy_.max_optin_smem >= 2u * cuda_kernels::MMQ_TC_Q4K_64x128_SMEM_BYTES) &&
                        op_L >= 64 && wg->out_dim >= policy_.sm_count * 64) {
                        if (!ensure_prefill_mmq_act(ng.in0, slot_bufs_.at(ng.in0), op_L, wg->in_dim, /*need_s=*/true)) {
                            return false;
                        }
                        dim3 grid_glu((wg->out_dim + 63) / 64, (op_L + 127) / 128);
                        if (is_geglu) {
                            cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_64x128_kernel<true><<<
                                grid_glu, 256, cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES, stream_>>>(
                                wg->d_raw, bg, wu->d_raw, bu, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_,
                                slot_bufs_.at(ns.out), op_L, wg->out_dim, wg->in_dim);
                        } else {
                            cuda_kernels::mmq_tc_q4_k_q8_1_fused_glu_64x128_kernel<false><<<
                                grid_glu, 256, cuda_kernels::MMQ_TC_Q4K_SMEM_BYTES, stream_>>>(
                                wg->d_raw, bg, wu->d_raw, bu, d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_,
                                slot_bufs_.at(ns.out), op_L, wg->out_dim, wg->in_dim);
                        }
                        if (direct_mmq_q8) {
                            llmoo::cuda_mmq::launch_quantize_f32_to_q8_1_batch(
                                slot_bufs_.at(ns.out), d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, op_L, wg->out_dim, stream_);
                            prefill_mmq_slot_  = ns.out;
                            prefill_mmq_L_     = op_L;
                            prefill_mmq_has_s_ = true;
                            if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                        } else {
                            if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                            if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                        }
                        set_rows(ns.out, op_L);
                        if (prefill_q8_slot_ == ns.out) prefill_q8_slot_.clear();
                        prof_end(0);
                        continue;
                    }
#endif
                    if (!run_mmq_linear(wg, bg, nullptr, ng.in0, slot_bufs_.at(ng.in0), slot_bufs_.at(ng.out), op_L) ||
                        !run_mmq_linear(wu, bu, nullptr, nu.in0, slot_bufs_.at(nu.in0), slot_bufs_.at(nu.out), op_L)) {
                        return false;
                    }
                    if (direct_mmq_q8) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                        const int total_blocks = op_L * (wg->out_dim >> 5);
                        if (is_geglu) {
                            cuda_kernels::fused_glu_quant_q8_1_batch_kernel<true><<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, total_blocks);
                        } else {
                            cuda_kernels::fused_glu_quant_q8_1_batch_kernel<false><<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, total_blocks);
                        }
                        prefill_mmq_slot_  = ns.out;
                        prefill_mmq_L_     = op_L;
                        prefill_mmq_has_s_ = true;
                        if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
#endif
                    } else if (direct_f16) {
                        const size_t n = static_cast<size_t>(op_L) * static_cast<size_t>(wg->out_dim);
                        if (is_geglu) {
                            cuda_kernels::fused_geglu_to_f16_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_act_f16_, nullptr, n);
                        } else {
                            cuda_kernels::fused_swiglu_to_f16_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_act_f16_, nullptr, n);
                        }
                        prefill_f16_slot_ = ns.out;
                        prefill_f16_L_    = op_L;
                        if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                    } else {
                        const int n = op_L * wg->out_dim;
                        if (is_geglu) {
                            cuda_kernels::geglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                        } else {
                            cuda_kernels::swiglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                        }
                        if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                        if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                    }
                    set_rows(ns.out, op_L);
                    if (prefill_q8_slot_ == ns.out) prefill_q8_slot_.clear();
                    prof_end(0);
                    continue;
                }
            }

            // Prefill Ampere+ Zero-Dequant W4A16/W6A16 FP16-TC Stream-K FusedGateUp -> direct d_act_f16_!
            if ((step.kind == FusedStepKind::FusedGateUpSwiGLU || step.kind == FusedStepKind::FusedGateUpGeGLU) &&
                policy_.has_int8_tc) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(ng.in0);
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (op_L > 1 && can_use_wxa16_weight(wg, op_L) && can_use_wxa16_weight(wu, op_L) && wg->out_dim == wu->out_dim) {
                    prof_begin();
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    bool direct_f16 = false;
                    if (!slot_rows_ptr && step.op_begin + 3 < static_cast<int>(ops.size())) {
                        const auto& next_op = ops[static_cast<size_t>(step.op_begin + 3)];
                        if (next_op.op == OpType::LINEAR && next_op.in0 == ns.out &&
                            !prefill_slot_read_after(step.op_begin + 3, ns.out)) {
                            const DeviceWeight* nw = find_weight(next_op.weight);
                            if (is_fp16_tc_weight(nw, op_L) &&
                                ensure_prefill_f16_buf(static_cast<size_t>(op_L) * static_cast<size_t>(wg->out_dim))) {
                                direct_f16 = true;
                            }
                        }
                    }
                    if (!run_wxa16_linear(wg, bg, nullptr, ng.in0, slot_bufs_.at(ng.in0), slot_bufs_.at(ng.out), op_L) ||
                        !run_wxa16_linear(wu, bu, nullptr, nu.in0, slot_bufs_.at(nu.in0), slot_bufs_.at(nu.out), op_L)) {
                        return false;
                    }
                    if (direct_f16) {
                        const size_t n = static_cast<size_t>(op_L) * static_cast<size_t>(wg->out_dim);
                        if (is_geglu) {
                            cuda_kernels::fused_geglu_to_f16_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_act_f16_, nullptr, n);
                        } else {
                            cuda_kernels::fused_swiglu_to_f16_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_act_f16_, nullptr, n);
                        }
                        prefill_f16_slot_ = ns.out;
                        prefill_f16_L_    = op_L;
                    } else {
                        const int n = op_L * wg->out_dim;
                        if (is_geglu) {
                            cuda_kernels::geglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                        } else {
                            cuda_kernels::swiglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                        }
                        if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                    }
                    set_rows(ns.out, op_L);
                    if (prefill_q8_slot_ == ns.out)  prefill_q8_slot_.clear();
                    if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
            }

            // Prefill Batched / 2-Stream Overlapped Chunked FP16 TensorCore FusedGateUp -> half2 SwiGLU/GeGLU -> direct d_act_f16_!
            if ((step.kind == FusedStepKind::FusedGateUpSwiGLU || step.kind == FusedStepKind::FusedGateUpGeGLU) &&
                policy_.has_fp16_tc) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(ng.in0);
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                if (op_L > 1 && wg && wu && wg->out_dim == wu->out_dim &&
                    is_fp16_tc_weight(wg, op_L, wg->out_dim * 2) && is_fp16_tc_weight(wu, op_L, wu->out_dim * 2)) {
                    const int out_d = wg->out_dim;
                    const int tot_out = out_d * 2;
                    const size_t w_elems       = static_cast<size_t>(tot_out) * static_cast<size_t>(wg->in_dim);
                    const size_t tmp_f16_elems = static_cast<size_t>(op_L) * static_cast<size_t>(tot_out);
                    const size_t tmp_f32_need  = (tmp_f16_elems + 1u) / 2u; // packed halfs in d_prefill_tmp_
                    if (tmp_f32_need <= (32ULL << 20)) {
                        prof_begin();
                        if (!ensure_prefill_f16_act(ng.in0, slot_bufs_.at(ng.in0), op_L, wg->in_dim) ||
                            !ensure_prefill_tmp_f32(tmp_f32_need)) {
                            return false;
                        }
                        half* d_out_f16 = reinterpret_cast<half*>(d_prefill_tmp_);
                        const size_t sq_in_bytes = static_cast<size_t>(wg->in_dim) * static_cast<size_t>(wg->in_dim) * sizeof(half);
                        const bool f16_accum_size_ok = policy_.has_half_rate_fp16_f32_tc
                            ? (wg->in_dim >= 1024)
                            : (sq_in_bytes > policy_.l2_bytes * size_t(4));
                        const bool use_f16_accum = (prefill_allow_fp16_accum_ &&
                                                    op_L >= 256 &&
                                                    f16_accum_size_ok &&
                                                    wg->in_dim <= 16384);
                        const float af = 1.0f, bf = 0.0f;
                        const half  ah = __float2half(1.0f), bh = __float2half(0.0f);
                        auto launch_gu_gemm = [&](const half* w_f16, int rc, int out_col_off) {
                            if (use_f16_accum) {
                                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                                             rc, op_L, wg->in_dim,
                                             &ah,
                                             w_f16, CUDA_R_16F, wg->in_dim,
                                             d_act_f16_, CUDA_R_16F, wg->in_dim,
                                             &bh,
                                             d_out_f16 + out_col_off, CUDA_R_16F, tot_out,
                                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            } else {
                                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                                             rc, op_L, wg->in_dim,
                                             &af,
                                             w_f16, CUDA_R_16F, wg->in_dim,
                                             d_act_f16_, CUDA_R_16F, wg->in_dim,
                                             &bf,
                                             d_out_f16 + out_col_off, CUDA_R_16F, tot_out,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            }
                        };

                        const bool single_shot_gu = use_cross_step_pf
                            ? (w_elems <= policy_.prefill_tile_f16_elems())
                            : (w_elems <= (size_t(16) << 20));
                        if (single_shot_gu) {
                            if (!ensure_fp16_w_buf(w_elems)) return false;
                            PrefillPrefetchTarget want{PrefillPrefetchTarget::Kind::BatchedGateUp, wg, wu, nullptr, out_d, w_elems};
                            half* d_w = d_fp16_buf_;
                            int used_b = 0;
                            if (use_cross_step_pf && pf_.active && pf_.target.matches(want)) {
                                used_b = pf_.buf_idx;
                                pf_.active = false;
                                pf_.target = PrefillPrefetchTarget{};
                                cudaStreamWaitEvent(stream_, ev_deq_[used_b], 0);
                                d_w = (used_b == 0) ? d_fp16_buf_ : d_fp16_buf2_;
                            } else {
                                if (pf_.active) drain_prefill_prefetch_on_stream();
                                dequant_weight_rows_to_f16(wg, d_w, 0, out_d);
                                dequant_weight_rows_to_f16(wu, d_w + static_cast<size_t>(out_d) * static_cast<size_t>(wg->in_dim), 0, out_d);
                            }
                            launch_gu_gemm(d_w, tot_out, 0);
                            if (use_cross_step_pf) {
                                cudaEventRecord(ev_gemm_[used_b], stream_);
                                pf_.ev_gemm_valid[used_b] = true;
                                const auto nxt_pf = find_next_fp16_tc_target(step_i + 1, op_L);
                                if (nxt_pf.valid()) start_prefill_prefetch(nxt_pf, used_b ^ 1);
                            }
                        } else {
                            // 2-stream overlapped SM-wave-aligned chunked Gate + Up pipelined seamlessly into [gate | up] FP16!
                            int ch = policy_.prefill_wave_chunk_rows(out_d, wg->in_dim, op_L);
                            if (prefill_tight_vram_) {
                                const int tight_cap = std::max(64, static_cast<int>((size_t(8) << 20) / std::max(1, wg->in_dim)));
                                if (ch > tight_cap) ch = (tight_cap / 64) * 64;
                            }
                            const size_t need_ch = static_cast<size_t>(ch) * static_cast<size_t>(wg->in_dim);
                            if (!ensure_fp16_w_buf(need_ch) || !ensure_fp16_w_buf2(need_ch)) return false;
                            half* w_bufs[2] = {d_fp16_buf_, d_fp16_buf2_};
                            const int rc0 = std::min(ch, out_d);
                            PrefillPrefetchTarget want{PrefillPrefetchTarget::Kind::Single, wg, nullptr, nullptr, rc0, need_ch};
                            const bool hit0 = (use_cross_step_pf && pf_.active && pf_.target.matches(want));
                            int b0 = hit0 ? pf_.buf_idx : 0;
                            if (pf_.active && !hit0) {
                                drain_prefill_prefetch_on_stream();
                            } else if (hit0) {
                                pf_.active = false;
                                pf_.target = PrefillPrefetchTarget{};
                            }
                            if (!use_cross_step_pf) {
                                cudaEventRecord(ev_act_ready_, stream_);
                                cudaStreamWaitEvent(dequant_stream_, ev_act_ready_, 0);
                            }
                            int ci = 0;
                            int last_b = b0;
                            for (int side = 0; side < 2; ++side) {
                                const DeviceWeight* ws = (side == 0) ? wg : wu;
                                const int col_base     = (side == 0) ? 0 : out_d;
                                for (int r0 = 0; r0 < out_d; r0 += ch, ++ci) {
                                    const int rc = std::min(ch, out_d - r0);
                                    const int b  = b0 ^ (ci & 1);
                                    if (ci == 0 && hit0) {
                                        cudaStreamWaitEvent(stream_, ev_deq_[b], 0);
                                    } else {
                                        if (use_cross_step_pf ? pf_.ev_gemm_valid[b] : (ci >= 2)) {
                                            cudaStreamWaitEvent(dequant_stream_, ev_gemm_[b], 0);
                                        }
                                        dequant_weight_rows_to_f16(ws, w_bufs[b], r0, rc, dequant_stream_);
                                        cudaEventRecord(ev_deq_[b], dequant_stream_);
                                        cudaStreamWaitEvent(stream_, ev_deq_[b], 0);
                                    }
                                    launch_gu_gemm(w_bufs[b], rc, col_base + r0);
                                    cudaEventRecord(ev_gemm_[b], stream_);
                                    pf_.ev_gemm_valid[b] = true;
                                    last_b = b;
                                }
                            }
                            if (use_cross_step_pf) {
                                const auto nxt_pf = find_next_fp16_tc_target(step_i + 1, op_L);
                                if (nxt_pf.valid()) start_prefill_prefetch(nxt_pf, last_b ^ 1);
                            }
                        }

                        const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                        const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                        const size_t act_elems = static_cast<size_t>(op_L) * static_cast<size_t>(out_d);
                        bool direct_f16 = false;
                        if (!slot_rows_ptr && step.op_begin + 3 < static_cast<int>(ops.size())) {
                            const auto& next_op = ops[static_cast<size_t>(step.op_begin + 3)];
                            if (next_op.op == OpType::LINEAR && next_op.in0 == ns.out &&
                                is_fp16_tc_weight(find_weight(next_op.weight), op_L) &&
                                !can_use_mmq_weight(find_weight(next_op.weight), op_L) &&
                                ensure_prefill_f16_buf(act_elems)) {
                                direct_f16 = true;
                            }
                        }
                        const size_t n_thr_work = ((out_d & 1) == 0) ? (act_elems >> 1) : act_elems;
                        if (is_geglu) {
                            cuda_kernels::fused_packed_gate_up_f16_act_to_f16_kernel<true><<<(n_thr_work + 255u) / 256u, 256, 0, stream_>>>(
                                d_out_f16, bg, bu, direct_f16 ? d_act_f16_ : nullptr,
                                direct_f16 ? nullptr : slot_bufs_.at(ns.out), op_L, out_d);
                        } else {
                            cuda_kernels::fused_packed_gate_up_f16_act_to_f16_kernel<false><<<(n_thr_work + 255u) / 256u, 256, 0, stream_>>>(
                                d_out_f16, bg, bu, direct_f16 ? d_act_f16_ : nullptr,
                                direct_f16 ? nullptr : slot_bufs_.at(ns.out), op_L, out_d);
                        }
                        set_rows(ns.out, op_L);
                        if (direct_f16) {
                            prefill_f16_slot_ = ns.out;
                            prefill_f16_L_    = op_L;
                        } else if (prefill_f16_slot_ == ns.out) {
                            prefill_f16_slot_.clear();
                        }
                        if (prefill_q8_slot_ == ns.out)  prefill_q8_slot_.clear();
                        if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                        prof_end(0);
                        continue;
                    }
                }
            }

            // Prefill sm_80+ Native INT8-TC FusedGateUp for Q8_0 (when weights exceed L2 FP16-TC path, e.g. 32B-Q8_0)
            if ((step.kind == FusedStepKind::FusedGateUpSwiGLU || step.kind == FusedStepKind::FusedGateUpGeGLU) &&
                policy_.has_int8_tc) {
                const bool is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);
                const int g_idx = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
                const int u_idx = (step.up_op_idx   >= 0) ? step.up_op_idx   : (step.op_begin + 1);
                const auto& ng = ops[static_cast<size_t>(g_idx)];
                const auto& nu = ops[static_cast<size_t>(u_idx)];
                const auto& ns = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(ng.in0);
                const DeviceWeight* wg = find_weight(ng.weight);
                const DeviceWeight* wu = find_weight(nu.weight);
                const std::string* gu_q8_kv = wg ? kernel_for_weight(wg, op_L) : nullptr;
                const bool force_gu_q8_tc32 = kernel_is(gu_q8_kv, "cuda.q8gemm.tc64x32");
                const bool force_gu_q8_tc64 = kernel_is(gu_q8_kv, "cuda.q8gemm.tc64x64");
                if (op_L > 1 && wg && wu && wg->type == cuda_detail::GgmlTensorType::Q8_0 && wu->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wg->out_dim == wu->out_dim && (wg->in_dim & 31) == 0 && (wg->out_dim & 63) == 0 &&
                    (force_gu_q8_tc32 || force_gu_q8_tc64 ||
                     (!gu_q8_kv && !policy_.use_fp16_tc_for_q8(op_L, wg->out_dim * 2, wg->in_dim)))) {
                    prof_begin();
                    if (prefill_q8_slot_ != ng.in0 || prefill_q8_L_ != op_L) {
                        const int total_blocks = op_L * (wg->in_dim >> 5);
                        cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                            slot_bufs_.at(ng.in0), d_act_qs_, d_act_d_, total_blocks);
                        prefill_q8_slot_  = ng.in0;
                        prefill_q8_L_     = op_L;
                        prefill_q8_has_s_ = false;
                    }
                    const float* bg = (!ng.bias.empty() && find_weight(ng.bias)) ? find_weight(ng.bias)->d_f32 : nullptr;
                    const float* bu = (!nu.bias.empty() && find_weight(nu.bias)) ? find_weight(nu.bias)->d_f32 : nullptr;
                    const int tot_gu = wg->out_dim * 2;
                    if (force_gu_q8_tc32 || (!force_gu_q8_tc64 && op_L <= 32)) {
                        dim3 grid(tot_gu >> 6, (op_L + 31) / 32);
                        cuda_kernels_sm80::fused_gate_up_gemm_q8_0_q8_1_tc_64x32_sm80_kernel<<<grid, 128, 0, stream_>>>(
                            wg->d_qs, wg->d_scales, bg, wu->d_qs, wu->d_scales, bu,
                            d_act_qs_, d_act_d_, slot_bufs_.at(ng.out), slot_bufs_.at(nu.out),
                            op_L, wg->out_dim, wg->in_dim);
                    } else {
                        dim3 grid(tot_gu >> 6, (op_L + 63) / 64);
                        cuda_kernels_sm80::fused_gate_up_gemm_q8_0_q8_1_tc_64x64_sm80_kernel<<<grid, 256, 0, stream_>>>(
                            wg->d_qs, wg->d_scales, bg, wu->d_qs, wu->d_scales, bu,
                            d_act_qs_, d_act_d_, slot_bufs_.at(ng.out), slot_bufs_.at(nu.out),
                            op_L, wg->out_dim, wg->in_dim);
                    }
                    bool direct_q8 = false;
                    if (!slot_rows_ptr && step.op_begin + 3 < static_cast<int>(ops.size())) {
                        const auto& next_op = ops[static_cast<size_t>(step.op_begin + 3)];
                        if (next_op.op == OpType::LINEAR && next_op.in0 == ns.out && !prefill_slot_read_after(step.op_begin + 3, ns.out)) {
                            const DeviceWeight* nw = find_weight(next_op.weight);
                            if (nw && nw->type == cuda_detail::GgmlTensorType::Q8_0 && (wg->out_dim & 31) == 0 &&
                                !policy_.use_fp16_tc_for_q8(op_L, nw->out_dim, nw->in_dim)) {
                                direct_q8 = true;
                            }
                        }
                    }
                    if (direct_q8) {
                        const int total_blocks = op_L * (wg->out_dim >> 5);
                        if (is_geglu) {
                            cuda_kernels::fused_geglu_quant_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_act_qs_, d_act_d_, total_blocks);
                        } else {
                            cuda_kernels_sm61::fused_swiglu_quant_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), d_act_qs_, d_act_d_, total_blocks);
                        }
                        prefill_q8_slot_  = ns.out;
                        prefill_q8_L_     = op_L;
                        prefill_q8_has_s_ = false;
                    } else {
                        const int n = op_L * wg->out_dim;
                        if (is_geglu) {
                            cuda_kernels::geglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                        } else {
                            cuda_kernels::swiglu_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                                slot_bufs_.at(ns.in0), slot_bufs_.at(ns.in1), slot_bufs_.at(ns.out), n);
                        }
                        if (prefill_q8_slot_ == ns.out) prefill_q8_slot_.clear();
                    }
                    set_rows(ns.out, op_L);
                    if (prefill_f16_slot_ == ns.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == ns.out) prefill_mmq_slot_.clear();
                        if (prefill_mmq_pack_slot_ == ns.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
            }

            if (step.kind == FusedStepKind::FusedNormAdaLN) {
                const auto& n0 = ops[static_cast<size_t>(step.op_begin)];
                const auto& n1 = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& s0 = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const int op_L = get_rows(n0.in0);
                const int D    = (s0.out_dim > 0) ? s0.out_dim : cfg_.get_int("n_embd", 0);
                const float eps = (s0.eps > 0.0f) ? s0.eps : 1e-6f;
                const DeviceWeight* nw = n0.weight.empty() ? nullptr : find_weight(n0.weight);
                const DeviceWeight* nb = n0.bias.empty() ? nullptr : find_weight(n0.bias);
                float* tmp_out = slot_bufs_.at(n0.out);
                if (n0.op == OpType::RMS_NORM) {
                    cuda_kernels::rmsnorm_f32_kernel<<<op_L, 256, 0, stream_>>>(
                        slot_bufs_.at(n0.in0), nw ? nw->d_f32 : nullptr, tmp_out, op_L, D, eps, n0.attr.add_one_weight);
                } else {
                    cuda_kernels::layernorm_f32_kernel<<<op_L, 256, 0, stream_>>>(
                        slot_bufs_.at(n0.in0), nw ? nw->d_f32 : nullptr, nb ? nb->d_f32 : nullptr, tmp_out, op_L, D, eps);
                }
                const float* mp = (!n1.in1.empty() && slot_bufs_.count(n1.in1)) ? slot_bufs_.at(n1.in1) : nullptr;
                const float* ip = (!n1.in2.empty() && slot_bufs_.count(n1.in2)) ? slot_bufs_.at(n1.in2) : nullptr;
                const DeviceWeight* tw = n1.weight.empty() ? nullptr : find_weight(n1.weight);
                const int mr = mp ? get_rows(n1.in1) : 0;
                const int mc = mp ? compiled.slot_feature_dims.at(n1.in1) : 0;
                const int ir = ip ? get_rows(n1.in2) : 0;
                const int sr = (tw && D > 0) ? static_cast<int>((static_cast<size_t>(tw->out_dim) * static_cast<size_t>(std::max(1, tw->in_dim))) / static_cast<size_t>(D)) : 0;
                const size_t tot = static_cast<size_t>(op_L) * static_cast<size_t>(D);
                cuda_kernels::adaln_modulate_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                    tmp_out, mp, ip, tw ? tw->d_f32 : nullptr, nullptr, slot_bufs_.at(n1.out),
                    op_L, D, mr, mc, ir, std::max(0, n1.attr.mod_scale_off), n1.attr.mod_shift_off, sr);
                if (prefill_f16_slot_ == n1.out) prefill_f16_slot_.clear();
                if (prefill_q8_slot_ == n1.out)  prefill_q8_slot_.clear();
                set_rows(n1.out, op_L);
                continue;
            }

            if (step.kind == FusedStepKind::FusedGateResidual) {
                const auto& n0 = ops[static_cast<size_t>(step.op_begin)];
                const auto& n1 = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& s0 = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const std::string& res_slot = (n1.in0 == n0.out) ? n1.in1 : n1.in0;
                const int op_L = get_rows(n0.in0);
                const int D    = (s0.out_dim > 0) ? s0.out_dim : compiled.slot_feature_dims.at(n1.out);
                const float* mp = (!n0.in1.empty() && slot_bufs_.count(n0.in1)) ? slot_bufs_.at(n0.in1) : nullptr;
                const float* ip = (!n0.in2.empty() && slot_bufs_.count(n0.in2)) ? slot_bufs_.at(n0.in2) : nullptr;
                const DeviceWeight* tw = n0.weight.empty() ? nullptr : find_weight(n0.weight);
                const int mr = mp ? get_rows(n0.in1) : 0;
                const int mc = mp ? compiled.slot_feature_dims.at(n0.in1) : 0;
                const int ir = ip ? get_rows(n0.in2) : 0;
                const int sr = (tw && D > 0) ? static_cast<int>((static_cast<size_t>(tw->out_dim) * static_cast<size_t>(std::max(1, tw->in_dim))) / static_cast<size_t>(D)) : 0;
                const size_t tot = static_cast<size_t>(op_L) * static_cast<size_t>(D);
                cuda_kernels::adaln_modulate_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                    slot_bufs_.at(n0.in0), mp, ip, tw ? tw->d_f32 : nullptr, slot_bufs_.at(res_slot),
                    slot_bufs_.at(n1.out), op_L, D, mr, mc, ir, std::max(0, n0.attr.mod_scale_off), -2, sr);
                if (prefill_f16_slot_ == n1.out) prefill_f16_slot_.clear();
                if (prefill_q8_slot_ == n1.out)  prefill_q8_slot_.clear();
                set_rows(n1.out, op_L);
                continue;
            }

            if (step.kind == FusedStepKind::FusedResidualNorm) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                const auto& nn = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sn = compiled.op_shapes[static_cast<size_t>(step.op_begin + 1)];
                const DeviceWeight* wn = nn.weight.empty() ? nullptr : find_weight(nn.weight);
                const int r0 = get_rows(nr.in0);
                const int r1 = nr.in1.empty() ? 1 : get_rows(nr.in1);
                if (wn && !nr.in1.empty() && r0 == r1) {
                prof_begin();
                const int op_L = r0;
                const float eps = (sn.eps > 0.0f) ? sn.eps : cfg_.get_float("rms_eps", 1e-6f);
                float* p_out = slot_bufs_.at(nr.out);
                float* p_in0 = slot_bufs_.at(nr.in0);
                float* p_in1 = slot_bufs_.at(nr.in1);
                if (p_out != p_in0 && p_out == p_in1) std::swap(p_in0, p_in1);
                bool       prefer_mmq_fullk = false;
                const bool prefer_mmq_q8  = (!slot_rows_ptr && (wn->in_dim & 31) == 0 && next_step_uses_tc_mmq(step_i, op_L, &prefer_mmq_fullk));
                const bool prefer_f16_act = (!slot_rows_ptr && !prefer_mmq_q8 && next_step_uses_fp16_tc(step_i, op_L));
                const size_t f16_need     = static_cast<size_t>(op_L) * static_cast<size_t>(wn->in_dim);
                const int n_thr           = rmsnorm_prefill_threads(wn->in_dim);
                if (p_out != p_in0) {
                    const int tot = op_L * wn->in_dim;
                    cuda_kernels::ew_add_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, p_out, tot);
                    if (prefer_mmq_q8 && prefer_mmq_fullk &&
                        ensure_prefill_mmq_pack_buf(mmq_pack_cur_, op_L, wn->in_dim)) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                        const int M_pad = ((op_L + 127) / 128) * 128;
                        cuda_kernels::fused_residual_rmsnorm_quant_q8_1_mmq_pack_kernel<<<M_pad, n_thr, 0, stream_>>>(
                            p_out, nullptr, wn->d_f32, slot_bufs_.at(nn.out),
                            d_mmq_x_pack_[mmq_pack_cur_], op_L, M_pad, wn->in_dim, eps, nn.attr.add_one_weight);
                        prefill_mmq_pack_slot_ = nn.out;
                        prefill_mmq_pack_L_    = op_L;
                        prefill_mmq_pack_K_    = wn->in_dim;
                        prefill_mmq_slot_.clear();
                        if (prefill_f16_slot_ == nn.out || prefill_f16_slot_ == nr.out) prefill_f16_slot_.clear();
#endif
                    } else if (prefer_mmq_q8 && ensure_prefill_mmq_bufs(op_L, wn->in_dim)) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                        cuda_kernels::fused_residual_rmsnorm_quant_q8_1_mmq_prefill_kernel<<<op_L, n_thr, 0, stream_>>>(
                            p_out, nullptr, wn->d_f32, slot_bufs_.at(nn.out),
                            d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, op_L, wn->in_dim, eps, nn.attr.add_one_weight);
                        prefill_mmq_slot_  = nn.out;
                        prefill_mmq_L_     = op_L;
                        prefill_mmq_has_s_ = true;
                        prefill_mmq_pack_slot_.clear();
                        if (prefill_f16_slot_ == nn.out || prefill_f16_slot_ == nr.out) prefill_f16_slot_.clear();
#endif
                    } else if (prefer_f16_act && ensure_prefill_f16_buf(f16_need)) {
                        cuda_kernels::fused_residual_rmsnorm_to_f16_prefill_kernel<<<op_L, n_thr, 0, stream_>>>(
                            p_out, nullptr, wn->d_f32, slot_bufs_.at(nn.out), d_act_f16_, op_L, wn->in_dim, eps, nn.attr.add_one_weight);
                        prefill_f16_slot_ = nn.out;
                        prefill_f16_L_    = op_L;
                        prefill_mmq_slot_.clear();
                        prefill_mmq_pack_slot_.clear();
                    } else {
                        cuda_kernels::rmsnorm_f32_kernel<<<op_L, 256, 0, stream_>>>(
                            p_out, wn->d_f32, slot_bufs_.at(nn.out), op_L, wn->in_dim, eps, nn.attr.add_one_weight);
                        if (prefill_f16_slot_ == nn.out || prefill_f16_slot_ == nr.out) prefill_f16_slot_.clear();
                        prefill_mmq_slot_.clear();
                        prefill_mmq_pack_slot_.clear();
                    }
                    prefill_q8_slot_.clear();
                } else if (prefer_mmq_q8 && prefer_mmq_fullk &&
                           ensure_prefill_mmq_pack_buf(mmq_pack_cur_, op_L, wn->in_dim)) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                    const int M_pad = ((op_L + 127) / 128) * 128;
                    cuda_kernels::fused_residual_rmsnorm_quant_q8_1_mmq_pack_kernel<<<M_pad, n_thr, 0, stream_>>>(
                        p_in0, p_in1, wn->d_f32, slot_bufs_.at(nn.out),
                        d_mmq_x_pack_[mmq_pack_cur_], op_L, M_pad, wn->in_dim, eps, nn.attr.add_one_weight);
                    prefill_mmq_pack_slot_ = nn.out;
                    prefill_mmq_pack_L_    = op_L;
                    prefill_mmq_pack_K_    = wn->in_dim;
                    prefill_mmq_slot_.clear();
                    prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nr.in0 || prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
#endif
                } else if (prefer_mmq_q8 && ensure_prefill_mmq_bufs(op_L, wn->in_dim)) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                    cuda_kernels::fused_residual_rmsnorm_quant_q8_1_mmq_prefill_kernel<<<op_L, n_thr, 0, stream_>>>(
                        p_in0, p_in1, wn->d_f32, slot_bufs_.at(nn.out),
                        d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, op_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    prefill_mmq_slot_  = nn.out;
                    prefill_mmq_L_     = op_L;
                    prefill_mmq_has_s_ = true;
                    prefill_mmq_pack_slot_.clear();
                    prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nr.in0 || prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
#endif
                } else if (prefer_f16_act && ensure_prefill_f16_buf(f16_need)) {
                    cuda_kernels::fused_residual_rmsnorm_to_f16_prefill_kernel<<<op_L, n_thr, 0, stream_>>>(
                        p_in0, p_in1, wn->d_f32, slot_bufs_.at(nn.out), d_act_f16_, op_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    prefill_f16_slot_ = nn.out;
                    prefill_f16_L_    = op_L;
                    prefill_q8_slot_.clear();
                    prefill_mmq_slot_.clear();
                    prefill_mmq_pack_slot_.clear();
                } else if (!nn.attr.add_one_weight && (wn->in_dim & 31) == 0) {
                    cuda_kernels_sm61::fused_residual_rmsnorm_quant_q8_1_prefill_kernel<<<op_L, 256, 0, stream_>>>(
                        p_in0, p_in1, wn->d_f32,
                        slot_bufs_.at(nn.out), d_act_qs_, d_act_d_, op_L, wn->in_dim, eps);
                    prefill_q8_slot_  = nn.out;
                    prefill_q8_L_     = op_L;
                    prefill_q8_has_s_ = false;
                    if (prefill_f16_slot_ == nr.in0 || prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
                    prefill_mmq_slot_.clear();
                    prefill_mmq_pack_slot_.clear();
                } else {
                    cuda_kernels::fused_residual_rmsnorm_f32_kernel<<<op_L, 256, 0, stream_>>>(
                        p_in0, p_in1, wn->d_f32,
                        slot_bufs_.at(nn.out), op_L, wn->in_dim, eps, nn.attr.add_one_weight);
                    if (prefill_q8_slot_ == nr.in0 || prefill_q8_slot_ == nn.out) prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == nr.in0 || prefill_f16_slot_ == nn.out) prefill_f16_slot_.clear();
                    prefill_mmq_slot_.clear();
                    prefill_mmq_pack_slot_.clear();
                }
                set_rows(nr.out, op_L);
                set_rows(nn.out, op_L);
                prof_end(2);
                continue;
                }
            }

            if (step.kind == FusedStepKind::FusedLinearResidual) {
                const auto& nl = ops[static_cast<size_t>(step.op_begin)];
                const auto& na = ops[static_cast<size_t>(step.op_begin + 1)];
                const std::string& res_slot = (na.in0 == nl.out) ? na.in1 : na.in0;
                const int op_L = get_rows(nl.in0);
                const bool same_rows = !res_slot.empty() && (get_rows(res_slot) == op_L);
                const DeviceWeight* w = find_weight(nl.weight);
                if (op_L > 1 && same_rows && w && na.out != nl.in0 && can_use_mmq_weight(w, op_L)) {
                    prof_begin();
                    const float* b_ptr = (!nl.bias.empty() && find_weight(nl.bias)) ? find_weight(nl.bias)->d_f32 : nullptr;
                    if (!run_mmq_linear(w, b_ptr, slot_bufs_.at(res_slot), nl.in0, slot_bufs_.at(nl.in0), slot_bufs_.at(na.out), op_L)) {
                        return false;
                    }
                    set_rows(na.out, op_L);
                    if (prefill_q8_slot_ == na.out)  prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == na.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == na.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == na.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
                if (op_L > 1 && same_rows && w && na.out != nl.in0 && can_use_wxa16_weight(w, op_L)) {
                    prof_begin();
                    const float* b_ptr = (!nl.bias.empty() && find_weight(nl.bias)) ? find_weight(nl.bias)->d_f32 : nullptr;
                    if (!run_wxa16_linear(w, b_ptr, slot_bufs_.at(res_slot), nl.in0, slot_bufs_.at(nl.in0), slot_bufs_.at(na.out), op_L)) {
                        return false;
                    }
                    set_rows(na.out, op_L);
                    if (prefill_q8_slot_ == na.out)  prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == na.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == na.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == na.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
                const bool use_tc = same_rows && is_fp16_tc_weight(w, op_L);
                if (op_L > 1 && use_tc && na.out == res_slot && na.out != nl.in0) {
                    prof_begin();
                    const float* b_ptr = (!nl.bias.empty() && find_weight(nl.bias)) ? find_weight(nl.bias)->d_f32 : nullptr;
                    const auto nxt_pf = use_cross_step_pf ? find_next_fp16_tc_target(step_i + 1, op_L) : PrefillPrefetchTarget{};
                    if (!run_fp16_tc_linear(w, b_ptr, nl.in0, slot_bufs_.at(nl.in0), slot_bufs_.at(na.out), op_L,
                                            /*accumulate_beta1=*/true, nxt_pf.valid() ? &nxt_pf : nullptr)) {
                        return false;
                    }
                    set_rows(na.out, op_L);
                    if (prefill_q8_slot_ == na.out)  prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == na.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == na.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == na.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
                // sm_80+ native INT8-TC FusedLinearResidual for Q8_0 (avoids separate residual_add round-trip)
                const std::string* lr_q8_kv = w ? kernel_for_weight(w, op_L) : nullptr;
                const bool force_lr_tc32 = kernel_is(lr_q8_kv, "cuda.q8gemm.tc64x32");
                const bool force_lr_tc64 = kernel_is(lr_q8_kv, "cuda.q8gemm.tc64x64");
                if (op_L > 1 && same_rows && policy_.has_int8_tc && w && w->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    (w->in_dim & 31) == 0 && na.out != nl.in0 &&
                    (force_lr_tc32 || force_lr_tc64 ||
                     (!lr_q8_kv && !policy_.use_fp16_tc_for_q8(op_L, w->out_dim, w->in_dim)))) {
                    prof_begin();
                    if (prefill_q8_slot_ != nl.in0 || prefill_q8_L_ != op_L) {
                        const int total_blocks = op_L * (w->in_dim >> 5);
                        cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                            slot_bufs_.at(nl.in0), d_act_qs_, d_act_d_, total_blocks);
                        prefill_q8_slot_  = nl.in0;
                        prefill_q8_L_     = op_L;
                        prefill_q8_has_s_ = false;
                    }
                    const float* b_ptr = (!nl.bias.empty() && find_weight(nl.bias)) ? find_weight(nl.bias)->d_f32 : nullptr;
                    const float* r_ptr = slot_bufs_.at(res_slot);
                    float*       y_ptr = slot_bufs_.at(na.out);
                    if (force_lr_tc32 || (!force_lr_tc64 && op_L <= 32)) {
                        dim3 grid((w->out_dim + 63) / 64, (op_L + 31) / 32);
                        cuda_kernels_sm80::gemm_q8_0_q8_1_tc_64x32_sm80_kernel<<<grid, 128, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, op_L, w->out_dim, w->in_dim, r_ptr);
                    } else {
                        dim3 grid((w->out_dim + 63) / 64, (op_L + 63) / 64);
                        cuda_kernels_sm80::gemm_q8_0_q8_1_tc_64x64_sm80_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, op_L, w->out_dim, w->in_dim, r_ptr);
                    }
                    set_rows(na.out, op_L);
                    if (prefill_q8_slot_ == na.out)  prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == na.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == na.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == na.out) prefill_mmq_pack_slot_.clear();
                    prof_end(0);
                    continue;
                }
            }

            if (step.kind == FusedStepKind::FusedQKV &&
                ((prop_.major > 6) || (prop_.major == 6 && prop_.minor >= 1))) {
                const auto& nq = ops[static_cast<size_t>(step.op_begin)];
                const auto& nk = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& nv = ops[static_cast<size_t>(step.op_begin + 2)];
                const int op_L = get_rows(nq.in0);
                const DeviceWeight* wq = find_weight(nq.weight);
                const DeviceWeight* wk = find_weight(nk.weight);
                const DeviceWeight* wv = find_weight(nv.weight);
                const std::string* qkv_q8_kv = wq ? kernel_for_weight(wq, op_L) : nullptr;
                const bool force_qkv_tc32  = policy_.has_int8_tc && kernel_is(qkv_q8_kv, "cuda.q8gemm.tc64x32");
                const bool force_qkv_tc64  = policy_.has_int8_tc && kernel_is(qkv_q8_kv, "cuda.q8gemm.tc64x64");
                const bool force_qkv_dp4a64 = !policy_.has_int8_tc && kernel_is(qkv_q8_kv, "cuda.q8gemm.tile64");
                if (op_L > 1 && wq && wk && wv &&
                    wq->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wk->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    wv->type == cuda_detail::GgmlTensorType::Q8_0 &&
                    (force_qkv_tc32 || force_qkv_tc64 || force_qkv_dp4a64 ||
                     (!qkv_q8_kv && !policy_.use_fp16_tc_for_q8(op_L, wq->out_dim + wk->out_dim + wv->out_dim, wq->in_dim))) &&
                    (wq->in_dim & 31) == 0 &&
                    (wq->out_dim & 63) == 0 && (wk->out_dim & 63) == 0 && (wv->out_dim & 63) == 0) {
                    prof_begin();
                    if (prefill_q8_slot_ != nq.in0 || prefill_q8_L_ != op_L) {
                        const int total_blocks = op_L * (wq->in_dim >> 5);
                        cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                            slot_bufs_.at(nq.in0), d_act_qs_, d_act_d_, total_blocks);
                        prefill_q8_slot_  = nq.in0;
                        prefill_q8_L_     = op_L;
                        prefill_q8_has_s_ = false;
                    }
                    const float* bq = (!nq.bias.empty() && find_weight(nq.bias)) ? find_weight(nq.bias)->d_f32 : nullptr;
                    const float* bk = (!nk.bias.empty() && find_weight(nk.bias)) ? find_weight(nk.bias)->d_f32 : nullptr;
                    const float* bv = (!nv.bias.empty() && find_weight(nv.bias)) ? find_weight(nv.bias)->d_f32 : nullptr;
                    const int tot_qkv = wq->out_dim + wk->out_dim + wv->out_dim;
                    if (force_qkv_tc32 || (policy_.has_int8_tc && !force_qkv_tc64 && op_L <= 32)) {
                        dim3 grid(tot_qkv >> 6, (op_L + 31) / 32);
                        cuda_kernels_sm80::fused_qkv_gemm_q8_0_q8_1_tc_64x32_sm80_kernel<<<grid, 128, 0, stream_>>>(
                            wq->d_qs, wq->d_scales, bq, wq->out_dim,
                            wk->d_qs, wk->d_scales, bk, wk->out_dim,
                            wv->d_qs, wv->d_scales, bv, wv->out_dim,
                            d_act_qs_, d_act_d_,
                            slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                            op_L, wq->in_dim);
                    } else if (policy_.has_int8_tc) {
                        dim3 grid(tot_qkv >> 6, (op_L + 63) / 64);
                        cuda_kernels_sm80::fused_qkv_gemm_q8_0_q8_1_tc_64x64_sm80_kernel<<<grid, 256, 0, stream_>>>(
                            wq->d_qs, wq->d_scales, bq, wq->out_dim,
                            wk->d_qs, wk->d_scales, bk, wk->out_dim,
                            wv->d_qs, wv->d_scales, bv, wv->out_dim,
                            d_act_qs_, d_act_d_,
                            slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                            op_L, wq->in_dim);
                    } else {
                        dim3 grid(tot_qkv >> 6, (op_L + 63) / 64);
                        cuda_kernels_sm61::fused_qkv_gemm_q8_0_q8_1_64x64_sm61_kernel<<<grid, 256, 0, stream_>>>(
                            wq->d_qs, wq->d_scales, bq, wq->out_dim,
                            wk->d_qs, wk->d_scales, bk, wk->out_dim,
                            wv->d_qs, wv->d_scales, bv, wv->out_dim,
                            d_act_qs_, d_act_d_,
                            slot_bufs_.at(nq.out), slot_bufs_.at(nk.out), slot_bufs_.at(nv.out),
                            op_L, wq->in_dim);
                    }
                    set_rows(nq.out, op_L); set_rows(nk.out, op_L); set_rows(nv.out, op_L);
                    if (prefill_q8_slot_ == nq.out || prefill_q8_slot_ == nk.out || prefill_q8_slot_ == nv.out) {
                        prefill_q8_slot_.clear();
                    }
                    prof_end(0);
                    continue;
                }
            }

            if (step.kind == FusedStepKind::FusedRopeCache) {
                const auto& nr = ops[static_cast<size_t>(step.op_begin)];
                if (!nr.attr.rope_3d) {
                prof_begin();
                const auto& nc = ops[static_cast<size_t>(step.op_begin + 1)];
                const auto& sr = compiled.op_shapes[static_cast<size_t>(step.op_begin)];
                const auto& dc = caches_.at(nc.weight);
                const int layer = std::max(0, nc.layer_idx);
                half* layer_ptr = dc.layer_ptr(layer);
                const int cur_hd = (sr.head_dim > 0) ? sr.head_dim : head_dim;
                const int cur_nh = (sr.n_head > 0) ? sr.n_head : sr.n_head_kv;
                const float rbase = (sr.rope_base > 0.0f) ? sr.rope_base : cfg_.get_float("rope_base", 1000000.0f);
                const float* rf_ptr = (!nr.weight.empty() && find_weight(nr.weight)) ? find_weight(nr.weight)->d_f32 : nullptr;
                const int rope_dim = static_cast<int>(std::lround(static_cast<float>(cur_hd) * nr.attr.rope_rotary));
                const int ring_len = (nc.op == OpType::CACHE_RING) ? ((nc.attr.ring_len > 0) ? nc.attr.ring_len : dc.spec.length) : 0;
                if (ring_len > 0 && !save_ring_backup_if_needed(nc.weight, layer, layer_ptr, ring_len, dc.spec.feature_dim, cur_L, cur_n_past)) {
                    step_guard.active = false; destroy_step_ev(); return false;
                }
                const int total = cur_L * cur_nh * (cur_hd >> 1);
                cuda_kernels::fused_rope_neox_cache_append_f16_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(nr.in0), layer_ptr, cur_L, cur_nh, cur_hd, cur_n_past, nullptr, rbase, rf_ptr, rope_dim, ring_len, nr.attr.rope_interleaved);
                slot_cache_map_[nc.out] = {nc.weight, layer};
                prof_end(3);
                continue;
                }
            }

            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                const auto& node = ops[static_cast<size_t>(oi)];
                const auto& sh   = compiled.op_shapes[static_cast<size_t>(oi)];
                const int op_L   = (node.op == OpType::EMBEDDING) ? cur_L : get_rows(node.in0);
                int bkt = 5;
                if (node.op == OpType::LINEAR) bkt = 0;
                else if (node.op == OpType::GQA_ATTENTION) bkt = 1;
                else if (node.op == OpType::RMS_NORM || node.op == OpType::RESIDUAL_ADD) bkt = 2;
                else if (node.op == OpType::ROPE_NEOX || node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING) bkt = 3;
                else if (node.op == OpType::SWIGLU || node.op == OpType::GEGLU) bkt = 4;
                bool allow_q8_only  = false;
                bool allow_f16_only = false;
                bool prefer_mmq_fullk_norm = false;
                bool prefer_mmq_q8_norm = (!slot_rows_ptr && node.op == OpType::RMS_NORM && oi == step.op_end - 1 && next_step_uses_tc_mmq(step_i, op_L, &prefer_mmq_fullk_norm));
                bool prefer_f16_norm    = (!slot_rows_ptr && !prefer_mmq_q8_norm && node.op == OpType::RMS_NORM && oi == step.op_end - 1 && next_step_uses_fp16_tc(step_i, op_L));
                if (!slot_rows_ptr && (node.op == OpType::SWIGLU || node.op == OpType::GEGLU) &&
                    oi + 1 < static_cast<int>(ops.size())) {
                    const auto& next = ops[static_cast<size_t>(oi + 1)];
                    if (next.op == OpType::LINEAR && next.in0 == node.out) {
                        const DeviceWeight* nw = find_weight(next.weight);
                        if (nw && !can_use_mmq_weight(nw, op_L)) {
                            const bool next_f16_tc = is_fp16_tc_weight(nw, op_L);
                            if (next_f16_tc) {
                                allow_f16_only = true;
                            } else if (nw->type == cuda_detail::GgmlTensorType::Q8_0) {
                                allow_q8_only = true;
                            }
                        }
                    }
                }
                prof_begin();
                const PrefillPrefetchTarget single_nxt_pf = (use_cross_step_pf && node.op == OpType::LINEAR && oi == step.op_end - 1)
                    ? find_next_fp16_tc_target(step_i + 1, op_L)
                    : PrefillPrefetchTarget{};
                if (!run_single_op_prefill(node, sh, op_L, cur_n_past, allow_q8_only, allow_f16_only, prefer_mmq_q8_norm, prefer_f16_norm,
                                           single_nxt_pf.valid() ? &single_nxt_pf : nullptr, slot_rows_ptr, batch_B, prefer_mmq_fullk_norm)) {
                    step_guard.active = false; destroy_step_ev(); return false;
                }
                prof_end(bkt);
            }
        }

        if (run_argmax) {
            int n_vocab = cfg_.get_any_or<int>({"n_vocab", "n_cls"}, 0);
            if (auto it = compiled.slot_feature_dims.find("logits"); it != compiled.slot_feature_dims.end() && it->second > 0) {
                n_vocab = it->second;
            }
            const size_t last_row = (cur_L > 1) ? static_cast<size_t>(cur_L - 1) : 0u;
            const int arg_grid = std::min(arg_buf_cap_, 256);
            cuda_kernels::argmax_stage1_kernel<<<arg_grid, 256, 0, stream_>>>(
                slot_bufs_.at("logits") + last_row * static_cast<size_t>(n_vocab),
                n_vocab, d_arg_vals_, d_arg_idxs_);
            cuda_kernels::argmax_stage2_kernel<<<1, 256, 0, stream_>>>(
                d_arg_vals_, d_arg_idxs_, arg_grid, d_dec_out_tok_);
        }

        if (do_step_ev) {
            LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (out_step_us->size() < static_cast<size_t>(n_plan)) {
                out_step_us->assign(static_cast<size_t>(n_plan), 0.0);
            }
            for (size_t k = 0; k < step_spans.size(); ++k) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, step_ev[k], step_ev[k + 1u]);
                const int s0  = step_spans[k].first;
                const int s1  = step_spans[k].second;
                const int cnt = std::max(1, s1 - s0 + 1);
                const double each_us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(cnt);
                for (int s = s0; s <= s1 && s < n_plan; ++s) {
                    (*out_step_us)[static_cast<size_t>(s)] += each_us;
                }
            }
        }

        if (do_prof) {
            std::fprintf(stderr, "[CUDA_PROF L=%d] GEMM=%.2fms ATTN=%.2fms NORM/RES=%.2fms ROPE/KV=%.2fms SWIGLU=%.2fms OTHER=%.2fms\n",
                         L, prof_ms[0], prof_ms[1], prof_ms[2], prof_ms[3], prof_ms[4], prof_ms[5]);
        }
        destroy_step_ev();
        return true;
    }

    bool run_single_op_prefill(const OpNode& node, const OpShapeInfo& sh, int L, int n_past,
                               bool allow_q8_only_act = false, bool allow_f16_only_act = false,
                               bool prefer_mmq_q8_norm = false, bool prefer_f16_norm = false,
                               const PrefillPrefetchTarget* next_pf = nullptr,
                               std::unordered_map<std::string, int>* slot_rows_ptr = nullptr,
                               int batch_B = 1,
                               bool prefer_mmq_fullk_norm = false) {
        auto invalidate_act = [&](const std::string& slot) {
            if (prefill_q8_slot_ == slot)       prefill_q8_slot_.clear();
            if (prefill_f16_slot_ == slot)      prefill_f16_slot_.clear();
            if (prefill_mmq_slot_ == slot)      prefill_mmq_slot_.clear();
            if (prefill_mmq_pack_slot_ == slot) prefill_mmq_pack_slot_.clear();
        };
        auto get_r = [&](const std::string& slot) -> int {
            if (!slot_rows_ptr || slot.empty()) return L;
            auto it = slot_rows_ptr->find(slot);
            return (it != slot_rows_ptr->end() && it->second > 0) ? it->second : L;
        };
        auto set_r = [&](const std::string& slot, int r) {
            if (slot_rows_ptr && !slot.empty() && r > 0) (*slot_rows_ptr)[slot] = r;
        };
        switch (node.op) {
            case OpType::EMBEDDING: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const int D = w->in_dim;
                dim3 grid((D + 255) / 256, L);
                if (w->has_st_quant()) {
                    cuda_kernels::embedding_st_quant_kernel<<<grid, 256, 0, stream_>>>(
                        static_cast<int>(w->st_q.format), w->d_raw,
                        reinterpret_cast<const half2*>(w->d_scales), w->d_scales,
                        d_prefill_toks_, slot_bufs_.at(node.out), L, D,
                        w->st_q.group_size, w->st_q.scale_rows, w->st_q.scale_cols,
                        w->st_q.blk_r, w->st_q.blk_c);
                } else if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                    cuda_kernels::embedding_q8_0_soa_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_qs, w->d_scales, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                    cuda_kernels::embedding_q4_0_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                    cuda_kernels::embedding_q5_0_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                    cuda_kernels::embedding_q4_k_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::Q6_K) {
                    cuda_kernels::embedding_q6_k_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_raw, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                    cuda_kernels::embedding_f16_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_f16, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else if (w->type == cuda_detail::GgmlTensorType::BF16) {
                    cuda_kernels_sm80::embedding_bf16_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_bf16, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                } else {
                    cuda_kernels::embedding_f32_kernel<<<grid, 256, 0, stream_>>>(
                        w->d_f32, d_prefill_toks_, slot_bufs_.at(node.out), L, D);
                }
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::RMS_NORM: {
                const float eps = (sh.eps > 0.0f) ? sh.eps : cfg_.get_float("rms_eps", 1e-6f);
                const DeviceWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                if (!w) {
                    const int slot_dim = sh.in0_dim;
                    const int D = (sh.head_dim > 0) ? sh.head_dim : slot_dim;
                    const int total_rows = L * ((D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (slot_dim / D) : 1);
                    cuda_kernels::rmsnorm_f32_kernel<<<total_rows, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), nullptr, slot_bufs_.at(node.out), total_rows, D, eps);
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }
                const int D = w->in_dim;
                const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                const size_t f16_need = static_cast<size_t>(L) * static_cast<size_t>(D);
                const int n_thr = (D <= 8192 && (D & 3) == 0 && D >= 4096)
                    ? std::min(1024, std::max(256, ((D + 255) / 256) * 256))
                    : 256;
                if (D > 0 && slot_dim > D && (slot_dim % D) == 0) {
                    const int total_rows = L * (slot_dim / D);
                    cuda_kernels::rmsnorm_f32_kernel<<<total_rows, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), total_rows, D, eps, node.attr.add_one_weight);
                    invalidate_act(node.out);
                } else if (prefer_mmq_q8_norm && prefer_mmq_fullk_norm &&
                           ensure_prefill_mmq_pack_buf(mmq_pack_cur_, L, D)) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                    const int M_pad = ((L + 127) / 128) * 128;
                    cuda_kernels::fused_residual_rmsnorm_quant_q8_1_mmq_pack_kernel<<<M_pad, n_thr, 0, stream_>>>(
                        slot_bufs_.at(node.in0), nullptr, w->d_f32, slot_bufs_.at(node.out),
                        d_mmq_x_pack_[mmq_pack_cur_], L, M_pad, D, eps, node.attr.add_one_weight);
                    prefill_mmq_pack_slot_ = node.out;
                    prefill_mmq_pack_L_    = L;
                    prefill_mmq_pack_K_    = D;
                    if (prefill_mmq_slot_ == node.out) prefill_mmq_slot_.clear();
                    if (prefill_q8_slot_ == node.out)  prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
#endif
                } else if (prefer_mmq_q8_norm && (D & 31) == 0 && ensure_prefill_mmq_bufs(L, D)) {
#if LLMOO_HAS_CUDA_MMQ_DP4A
                    cuda_kernels::fused_residual_rmsnorm_quant_q8_1_mmq_prefill_kernel<<<L, n_thr, 0, stream_>>>(
                        slot_bufs_.at(node.in0), nullptr, w->d_f32, slot_bufs_.at(node.out),
                        d_mmq_x_q_, d_mmq_x_d_, d_mmq_x_s_, L, D, eps, node.attr.add_one_weight);
                    prefill_mmq_slot_  = node.out;
                    prefill_mmq_L_     = L;
                    prefill_mmq_has_s_ = true;
                    if (prefill_mmq_pack_slot_ == node.out) prefill_mmq_pack_slot_.clear();
                    if (prefill_q8_slot_ == node.out)       prefill_q8_slot_.clear();
                    if (prefill_f16_slot_ == node.out)      prefill_f16_slot_.clear();
#endif
                } else if (prefer_f16_norm && ensure_prefill_f16_buf(f16_need)) {
                    cuda_kernels::fused_residual_rmsnorm_to_f16_prefill_kernel<<<L, n_thr, 0, stream_>>>(
                        slot_bufs_.at(node.in0), nullptr, w->d_f32, slot_bufs_.at(node.out), d_act_f16_, L, D, eps, node.attr.add_one_weight);
                    prefill_f16_slot_ = node.out;
                    prefill_f16_L_    = L;
                    if (prefill_q8_slot_ == node.out)  prefill_q8_slot_.clear();
                    if (prefill_mmq_slot_ == node.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == node.out) prefill_mmq_pack_slot_.clear();
                } else if (!node.attr.add_one_weight && (D & 31) == 0) {
                    cuda_kernels_sm61::fused_residual_rmsnorm_quant_q8_1_prefill_kernel<<<L, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), nullptr, w->d_f32,
                        slot_bufs_.at(node.out), d_act_qs_, d_act_d_, L, D, eps);
                    prefill_q8_slot_  = node.out;
                    prefill_q8_L_     = L;
                    prefill_q8_has_s_ = false;
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                    if (prefill_mmq_slot_ == node.out) prefill_mmq_slot_.clear();
                    if (prefill_mmq_pack_slot_ == node.out) prefill_mmq_pack_slot_.clear();
                } else {
                    cuda_kernels::rmsnorm_f32_kernel<<<L, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), w->d_f32, slot_bufs_.at(node.out), L, D, eps, node.attr.add_one_weight);
                    invalidate_act(node.out);
                }
                set_r(node.out, L);
                return true;
            }
            case OpType::LAYER_NORM: {
                const DeviceWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                const float* w_ptr = (w && w->d_f32) ? w->d_f32 : nullptr;
                const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                const int D = w ? w->in_dim : sh.in0_dim;
                if (D <= 0) return false;
                const int slot_dim = (sh.in0_dim > 0) ? sh.in0_dim : D;
                const int total_rows = (D > 0 && slot_dim > D && (slot_dim % D) == 0) ? (L * (slot_dim / D)) : L;
                cuda_kernels::layernorm_f32_kernel<<<total_rows, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), w_ptr, b_ptr, slot_bufs_.at(node.out), total_rows, D, sh.eps);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::LINEAR: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w) return false;
                const float* b_ptr = (!node.bias.empty() && find_weight(node.bias)) ? find_weight(node.bias)->d_f32 : nullptr;
                float* x_ptr = slot_bufs_.at(node.in0);
                float* y_ptr = slot_bufs_.at(node.out);

                // Zero-dequant __dp4a MMQ cost-model dispatch (sm_61 all M>1; sm_75+ low-M below TC crossover)
                if (L > 1 && can_use_mmq_weight(w, L)) {
                    if (!run_mmq_linear(w, b_ptr, nullptr, node.in0, x_ptr, y_ptr, L)) return false;
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }

                // Zero-Inflation Quantized Safetensors (AffineQ4/Q8 & FP8 E4M3/E5M2)
                if (w->has_st_quant()) {
                    if (L == 1) {
                        const auto sw = cuda_st_quant::CudaStQuantWeight::from_desc(w->st_q, w->d_raw, w->d_scales);
                        if (st_quant::st_quant_is_affine(w->st_q.format)) {
                            if (prefill_q8_slot_ != node.in0 || prefill_q8_L_ != 1 || !prefill_q8_has_s_) {
                                const int total_blocks = w->in_dim >> 5;
                                cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                                    x_ptr, d_act_qs_, d_act_d_, total_blocks, d_act_s_);
                                prefill_q8_slot_  = node.in0;
                                prefill_q8_L_     = 1;
                                prefill_q8_has_s_ = true;
                            }
                        }
                        cuda_st_quant::launch_st_quant_gemv(
                            sw, b_ptr, nullptr, d_act_qs_, d_act_d_, d_act_s_, x_ptr,
                            y_ptr, st_quant_hw_info(), d_gemv_splitk_, d_gemv_splitk_elems_, stream_);
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    if (policy_.has_fp16_tc) {
                        if (!run_fp16_tc_linear(w, b_ptr, node.in0, x_ptr, y_ptr, L, /*accumulate_beta1=*/false, next_pf)) return false;
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    // DP4A-only GPU (e.g. Pascal sm_61) FP8 L>1 chunked fallback: FP8 -> F16 -> F32 -> cublasSgemm
                    const int chunk_rows = std::min(w->out_dim, std::max(64, static_cast<int>((size_t(8) << 20) / std::max(1, w->in_dim))));
                    const size_t chunk_elems = static_cast<size_t>(chunk_rows) * static_cast<size_t>(w->in_dim);
                    if (!ensure_fp16_w_buf(chunk_elems)) return false;
                    if (chunk_elems > max_layer_weight_elems_) {
                        if (d_dequant_buf_) cudaFree(d_dequant_buf_);
                        if (!cuda_alloc_or_managed(&d_dequant_buf_, chunk_elems * sizeof(float))) return false;
                        max_layer_weight_elems_ = chunk_elems;
                    }
                    const float alpha = 1.0f, beta = 0.0f;
                    for (int r0 = 0; r0 < w->out_dim; r0 += chunk_rows) {
                        const int rc = std::min(chunk_rows, w->out_dim - r0);
                        const size_t nel = static_cast<size_t>(rc) * static_cast<size_t>(w->in_dim);
                        dequant_weight_rows_to_f16(w, d_fp16_buf_, r0, rc);
                        cuda_kernels::dequant_f16_to_f32_kernel<<<(nel + 255u) / 256u, 256, 0, stream_>>>(
                            d_fp16_buf_, d_dequant_buf_, nel);
                        cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                                    rc, L, w->in_dim,
                                    &alpha, d_dequant_buf_, w->in_dim, x_ptr, w->in_dim,
                                    &beta, y_ptr + r0, w->out_dim);
                    }
                    if (b_ptr) {
                        const int tot = L * w->out_dim;
                        cuda_kernels::add_bias_rows_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                            y_ptr, b_ptr, L, w->out_dim);
                    }
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }

                // Q8_0 权重：L==1 走 __dp4a GEMV，L>1 在 Turing/Volta 走 L2-Resident FP16 TensorCore，在 sm_80+ 走 W8A16 / FP16 TC / INT8 TC，在 sm_61 走 DP4A
                if (w->type == cuda_detail::GgmlTensorType::Q8_0 && (w->in_dim & 31) == 0) {
                    if (L > 1 && can_use_wxa16_weight(w, L)) {
                        if (!run_wxa16_linear(w, b_ptr, nullptr, node.in0, x_ptr, y_ptr, L)) return false;
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    const std::string* q8_kv = (L > 1) ? kernel_for_weight(w, L) : nullptr;
                    if (L > 1 && policy_.has_fp16_tc && !kernel_is_q8gemm(q8_kv) &&
                        (kernel_is(q8_kv, "cuda.gemm.fp16_cublas") || policy_.use_fp16_tc_for_q8(L, w->out_dim, w->in_dim))) {
                        if (!run_fp16_tc_linear(w, b_ptr, node.in0, x_ptr, y_ptr, L, /*accumulate_beta1=*/false, next_pf)) return false;
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    if (prefill_q8_slot_ != node.in0 || prefill_q8_L_ != L) {
                        const int total_blocks = L * (w->in_dim >> 5);
                        cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                            x_ptr, d_act_qs_, d_act_d_, total_blocks, d_act_s_);
                        prefill_q8_slot_  = node.in0;
                        prefill_q8_L_     = L;
                        prefill_q8_has_s_ = true;
                    }
                    Q8GemmStrategy strat = policy_.select_q8_gemm(L, w->out_dim, w->in_dim);
                    if (L > 1 && q8_kv) {
                        if (*q8_kv == "cuda.q8gemm.skinny" && policy_.has_dp4a)       strat = Q8GemmStrategy::Dp4aSkinny32x16K64;
                        else if (*q8_kv == "cuda.q8gemm.tile64" && policy_.has_dp4a)  strat = Q8GemmStrategy::Dp4aTile64x64;
                        else if (*q8_kv == "cuda.q8gemm.tc64x32" && policy_.has_int8_tc) strat = Q8GemmStrategy::TensorCore64x32;
                        else if (*q8_kv == "cuda.q8gemm.tc64x64" && policy_.has_int8_tc) strat = Q8GemmStrategy::TensorCore64x64;
                    }
                    if (strat == Q8GemmStrategy::WarpGemv128B) {
                        const int warps = policy_.gemv_warps_per_block(w->out_dim);
                        const int grid_mv = (w->out_dim + warps - 1) / warps;
                        cuda_kernels::gemv_q8_0_q8_1_res_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                    } else if (strat == Q8GemmStrategy::TensorCore64x32) {
                        dim3 grid((w->out_dim + 63) / 64, (L + 31) / 32);
                        cuda_kernels_sm80::gemm_q8_0_q8_1_tc_64x32_sm80_kernel<<<grid, 128, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                    } else if (strat == Q8GemmStrategy::TensorCore64x64) {
                        dim3 grid((w->out_dim + 63) / 64, (L + 63) / 64);
                        cuda_kernels_sm80::gemm_q8_0_q8_1_tc_64x64_sm80_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                    } else if (strat == Q8GemmStrategy::Dp4aSkinny32x16K64) {
                        dim3 grid((w->out_dim + 31) / 32, (L + 15) / 16);
                        cuda_kernels_sm61::gemm_q8_0_q8_1_dp4a_32x16_k64_sm61_kernel<<<grid, 128, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                    } else if (strat == Q8GemmStrategy::Dp4aTile64x64) {
                        dim3 grid((w->out_dim + 63) / 64, (L + 63) / 64);
                        cuda_kernels_sm61::gemm_q8_0_q8_1_dp4a_64x64_sm61_kernel<<<grid, 256, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                    } else {
                        dim3 block(16, 16);
                        dim3 grid((w->out_dim + 63) / 64, (L + 63) / 64);
                        cuda_kernels::gemm_q8_0_q8_1_dp4a_kernel<<<grid, block, 0, stream_>>>(
                            w->d_qs, w->d_scales, b_ptr, d_act_qs_, d_act_d_, y_ptr, L, w->out_dim, w->in_dim);
                    }
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }

                // Q4_0 / Q5_0 / Q4_K / Q6_K 权重：L==1 走原生 __dp4a GEMV，L>1 走 MMQ 成本模型钩子或 L2-Resident FP16 TensorCore GEMM
                if (w->type == cuda_detail::GgmlTensorType::Q4_0 ||
                    w->type == cuda_detail::GgmlTensorType::Q5_0 ||
                    w->type == cuda_detail::GgmlTensorType::Q4_K ||
                    w->type == cuda_detail::GgmlTensorType::Q6_K) {
                    if (L == 1) {
                        const int total_blocks = w->in_dim >> 5;
                        cuda_kernels::quantize_f32_to_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                            x_ptr, d_act_qs_, d_act_d_, total_blocks, d_act_s_);
                        const int warps   = policy_.gemv_warps_per_block(w->out_dim);
                        const int grid_mv = (w->out_dim + warps - 1) / warps;
                        if (w->type == cuda_detail::GgmlTensorType::Q4_0) {
                            cuda_kernels::gemv_q4_0_q8_1_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                                w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, d_act_s_, y_ptr, w->out_dim, w->in_dim);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q5_0) {
                            cuda_kernels::gemv_q5_0_q8_1_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                                w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        } else if (w->type == cuda_detail::GgmlTensorType::Q4_K) {
                            cuda_kernels::gemv_q4_k_q8_1_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                                w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, d_act_s_, y_ptr, w->out_dim, w->in_dim);
                        } else if (w->in_dim >= 2048) {
                            cuda_kernels::gemv_q6_k_q8_1_mw4_kernel<<<w->out_dim, 128, 0, stream_>>>(
                                w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        } else {
                            cuda_kernels::gemv_q6_k_q8_1_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                                w->d_raw, b_ptr, nullptr, d_act_qs_, d_act_d_, y_ptr, w->out_dim, w->in_dim);
                        }
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    if (can_use_wxa16_weight(w, L)) {
                        if (!run_wxa16_linear(w, b_ptr, nullptr, node.in0, x_ptr, y_ptr, L)) return false;
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    if (!run_fp16_tc_linear(w, b_ptr, node.in0, x_ptr, y_ptr, L, /*accumulate_beta1=*/false, next_pf)) return false;
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }

                // BF16 原生权重 (sm_80+)：L==1 走 BF16 GEMV，L>1 走 cuBLASLt TensorCore BF16 GEMM (+ Bias Epilogue)
                if (w->type == cuda_detail::GgmlTensorType::BF16) {
                    if (L == 1) {
                        const int warps   = policy_.gemv_warps_per_block(w->out_dim);
                        const int grid_mv = (w->out_dim + warps - 1) / warps;
                        cuda_kernels_sm80::gemv_bf16_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                            w->d_bf16, b_ptr, x_ptr, y_ptr, w->out_dim, w->in_dim, nullptr);
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    if (!run_cublaslt_gemm(w->d_bf16, CUDA_R_16BF, b_ptr, x_ptr, y_ptr, L, w->out_dim, w->in_dim,
                                           b_ptr ? 1 : 0, /*accumulate_beta1=*/false)) {
                        return false;
                    }
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }

                // F16 权重：L==1 走直接 F16 GEMV；L>1 在 major>=7 走 cuBLASLt 或零解量化 FP16 TensorCore cublasGemmEx，sm_61 走 FP32 cublasSgemm
                if (w->type == cuda_detail::GgmlTensorType::F16) {
                    if (L == 1) {
                        const int warps   = policy_.gemv_warps_per_block(w->out_dim);
                        const int grid_mv = (w->out_dim + warps - 1) / warps;
                        cuda_kernels::gemv_f16_kernel<<<grid_mv, warps * 32, 0, stream_>>>(
                            w->d_f16, b_ptr, x_ptr, y_ptr, w->out_dim, w->in_dim, nullptr);
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    const std::string* f16_kv = kernel_for_node(node, L);
                    if (policy_.has_fp16_tc && kernel_is(f16_kv, "cuda.gemm.cublaslt")) {
                        if (!run_cublaslt_gemm(w->d_f16, CUDA_R_16F, b_ptr, x_ptr, y_ptr, L, w->out_dim, w->in_dim,
                                               b_ptr ? 1 : 0, /*accumulate_beta1=*/false)) {
                            return false;
                        }
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                    if (policy_.has_fp16_tc) {
                        if (!run_fp16_tc_linear(w, b_ptr, node.in0, x_ptr, y_ptr, L, /*accumulate_beta1=*/false, next_pf)) return false;
                        invalidate_act(node.out);
                        set_r(node.out, L);
                        return true;
                    }
                }

                const float* w_f32 = w->d_f32;
                if (w->type == cuda_detail::GgmlTensorType::Q8_0) {
                    if (w->numel > max_layer_weight_elems_) {
                        if (d_dequant_buf_) cudaFree(d_dequant_buf_);
                        if (!cuda_alloc_or_managed(&d_dequant_buf_, w->numel * sizeof(float))) return false;
                        max_layer_weight_elems_ = w->numel;
                    }
                    const size_t n4 = (w->numel + 3) / 4;
                    cuda_kernels::dequant_q8_0_soa_to_f32_kernel<<<(n4 + 255) / 256, 256, 0, stream_>>>(
                        w->d_qs, w->d_scales, d_dequant_buf_, w->numel);
                    w_f32 = d_dequant_buf_;
                } else if (w->type == cuda_detail::GgmlTensorType::F16) {
                    if (w->numel > max_layer_weight_elems_) {
                        if (d_dequant_buf_) cudaFree(d_dequant_buf_);
                        if (!cuda_alloc_or_managed(&d_dequant_buf_, w->numel * sizeof(float))) return false;
                        max_layer_weight_elems_ = w->numel;
                    }
                    cuda_kernels::dequant_f16_to_f32_kernel<<<(w->numel + 255) / 256, 256, 0, stream_>>>(
                        w->d_f16, d_dequant_buf_, w->numel);
                    w_f32 = d_dequant_buf_;
                }

                // Row-major Y[L, out] = X[L, in] @ W[out, in]^T
                // <=> Col-major Y_cm[out, L] = W_cm[in, out]^T @ X_cm[in, L]
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                            w->out_dim, L, w->in_dim,
                            &alpha, w_f32, w->in_dim, x_ptr, w->in_dim,
                            &beta, y_ptr, w->out_dim);
                if (b_ptr) {
                    const int tot = L * w->out_dim;
                    cuda_kernels::add_bias_rows_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                        y_ptr, b_ptr, L, w->out_dim);
                }
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::ROPE_NEOX: {
                if (node.attr.rope_3d) {
                    if (!launch_rope_3d(node, sh, slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, batch_B)) return false;
                } else {
                    const float* rf_ptr = (!node.weight.empty() && find_weight(node.weight)) ? find_weight(node.weight)->d_f32 : nullptr;
                    const int rope_dim = static_cast<int>(std::lround(static_cast<float>(sh.head_dim) * node.attr.rope_rotary));
                    const int total = L * sh.n_head * (sh.head_dim >> 1);
                    cuda_kernels::rope_neox_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                        L, sh.n_head, sh.head_dim, n_past, nullptr, sh.rope_base, rf_ptr, rope_dim, node.attr.rope_interleaved);
                }
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::CACHE_APPEND: {
                const auto& dc = caches_.at(node.weight);
                const int layer = std::max(0, node.layer_idx);
                half* layer_ptr = dc.layer_ptr(layer);
                const int total = L * dc.spec.feature_dim;
                cuda_kernels::cache_append_f16_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), layer_ptr, L, dc.spec.feature_dim, n_past, nullptr);
                slot_cache_map_[node.out] = {node.weight, layer};
                return true;
            }
            case OpType::CACHE_RING: {
                const auto& dc = caches_.at(node.weight);
                const int layer = std::max(0, node.layer_idx);
                const int ring_len = (sh.ring_len > 0) ? sh.ring_len : dc.spec.length;
                half* layer_ptr = dc.layer_ptr(layer);
                if (!save_ring_backup_if_needed(node.weight, layer, layer_ptr, ring_len, dc.spec.feature_dim, L, n_past)) return false;
                const int total = L * dc.spec.feature_dim;
                cuda_kernels::cache_ring_f16_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), layer_ptr, L, dc.spec.feature_dim, n_past, nullptr, ring_len);
                slot_cache_map_[node.out] = {node.weight, layer};
                return true;
            }
            case OpType::GQA_ATTENTION: {
                const auto& kref = slot_cache_map_.at(node.in1);
                const auto& vref = slot_cache_map_.at(node.in2);
                const auto& kc   = caches_.at(kref.first);
                const auto& vc   = caches_.at(vref.first);
                const half* k_ptr = kc.layer_ptr(kref.second);
                const half* v_ptr = vc.layer_ptr(vref.second);
                const int cur_hd = sh.head_dim;
                const int ring_len = sh.ring_len;
                // 当总序列长度不超过 ring_len 时滑窗不会回绕，等价于线性因果 Attention
                const int eff_ring_len = (ring_len > 0 && (n_past + L) > ring_len) ? ring_len : 0;
                const half* prev_k_ptr = (eff_ring_len > 0) ? find_ring_backup(kref.first, kref.second, n_past) : nullptr;
                const half* prev_v_ptr = (eff_ring_len > 0) ? find_ring_backup(vref.first, vref.second, n_past) : nullptr;
                const bool has_ring_prev = (prev_k_ptr != nullptr && prev_v_ptr != nullptr);
                if (L == 1) {
                    if (cur_hd == 64) {
                        cuda_kernels::gqa_attention_decode_fast_f16_kernel<64><<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, n_past, nullptr, sh.scale, eff_ring_len);
                    } else if (cur_hd == 128) {
                        cuda_kernels::gqa_attention_decode_fast_f16_kernel<128><<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, n_past, nullptr, sh.scale, eff_ring_len);
                    } else if (cur_hd == 256) {
                        cuda_kernels::gqa_attention_decode_fast_f16_kernel<256><<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, n_past, nullptr, sh.scale, eff_ring_len);
                    } else {
                        cuda_kernels::gqa_attention_decode_f16_kernel<<<sh.n_head, 256, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            sh.n_head, sh.n_head_kv, cur_hd, n_past, nullptr, sh.scale, eff_ring_len);
                    }
                } else if (policy_.has_int8_tc && !has_ring_prev && L >= 16 &&
                           (cur_hd == 64 || cur_hd == 128)) {
                    // Single-kernel Ampere+ Online-Softmax FP16 TensorCore FlashAttention-2 (0 S/P DRAM traffic, 1 launch!)
                    dim3 grid((L + 63) / 64, sh.n_head);
                    if (cur_hd == 64) {
                        cuda_kernels_sm80::flash_gqa_prefill_tc_f16_sm80_kernel<64><<<grid, 128, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            L, sh.n_head, sh.n_head_kv, n_past, sh.scale, eff_ring_len);
                    } else {
                        cuda_kernels_sm80::flash_gqa_prefill_tc_f16_sm80_kernel<128><<<grid, 128, 0, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            L, sh.n_head, sh.n_head_kv, n_past, sh.scale, eff_ring_len);
                    }
                } else if (policy_.has_fp16_tc && (cur_hd & 7) == 0 &&
                           ((L >= 32 && cur_hd > 128) || (L >= 128) || (eff_ring_len > 0 && has_ring_prev))) {
                    // Universal FP16 TensorCore StridedBatched Attention (major >= 7, all head_dim % 8 == 0):
                    // Keeps KV in native FP16, pads N to multiple of 8 for peak HMMA TensorCore, FP32 softmax + FP32 accum!
                    const int gqa_ratio = sh.n_head / sh.n_head_kv;
                    const int bq_max    = std::min(L, 256);
                    const int full_kv   = n_past + L;
                    const int kv_span   = (eff_ring_len > 0) ? std::min(full_kv, eff_ring_len + bq_max - 1) : full_kv;
                    const int kv_pad_max = pad_up(kv_span, 8);

                    const size_t kv_f16_elems = static_cast<size_t>(sh.n_head_kv) * static_cast<size_t>(kv_pad_max) * static_cast<size_t>(cur_hd);
                    const size_t q_f16_elems  = static_cast<size_t>(bq_max) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                    const size_t p_f16_elems  = static_cast<size_t>(bq_max) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(kv_pad_max);
                    const size_t need_f16_att = 2 * kv_f16_elems + q_f16_elems + p_f16_elems;
                    if (need_f16_att > d_attn_f16_elems_) {
                        if (d_attn_f16_) cudaFree(d_attn_f16_);
                        if (!cuda_alloc_or_managed(&d_attn_f16_, need_f16_att * sizeof(half))) return false;
                        d_attn_f16_elems_ = need_f16_att;
                    }
                    const size_t o_f32_elems = (sh.n_head_kv > 1)
                                                   ? (static_cast<size_t>(bq_max) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd))
                                                   : 0u;
                    const size_t need_f32_att = p_f16_elems + o_f32_elems;
                    if (need_f32_att > d_attn_tmp_elems_) {
                        if (d_attn_tmp_) cudaFree(d_attn_tmp_);
                        if (!cuda_alloc_or_managed(&d_attn_tmp_, need_f32_att * sizeof(float))) return false;
                        d_attn_tmp_elems_ = need_f32_att;
                    }
                    half*  d_k_f16 = d_attn_f16_;
                    half*  d_v_f16 = d_k_f16 + kv_f16_elems;
                    half*  d_q_f16 = d_v_f16 + kv_f16_elems;
                    half*  d_p_f16 = d_q_f16 + q_f16_elems;
                    float* d_s_f32 = d_attn_tmp_;
                    float* d_o_grp = d_s_f32 + p_f16_elems;

                    const float* q_all = slot_bufs_.at(node.in0);
                    float*       o_all = slot_bufs_.at(node.out);
                    const float  zero_f = 0.0f;
                    const float  one_f  = 1.0f;

                    bool kv_unpacked_once = false;
                    const int full_kv_pad = pad_up(full_kv, 8);
                    for (int q_base = 0; q_base < L; q_base += bq_max) {
                        const int bq         = std::min(bq_max, L - q_base);
                        const int blk_end    = n_past + q_base + bq;
                        const int blk_t0     = (eff_ring_len > 0 && (n_past + q_base + 1) > eff_ring_len)
                                                   ? (n_past + q_base + 1 - eff_ring_len)
                                                   : 0;
                        const int cur_kv_len = blk_end - blk_t0;
                        const int cur_kv_pad = pad_up(cur_kv_len, 8);
                        if (eff_ring_len > 0 || !kv_unpacked_once) {
                            const int u_t0  = (eff_ring_len > 0) ? blk_t0 : 0;
                            const int u_len = (eff_ring_len > 0) ? cur_kv_len : full_kv;
                            const int u_pad = (eff_ring_len > 0) ? cur_kv_pad : full_kv_pad;
                            const size_t tot_h2 = static_cast<size_t>(sh.n_head_kv) * static_cast<size_t>(u_pad) * static_cast<size_t>(cur_hd >> 1);
                            cuda_kernels::unpack_kv_f16_to_f16_batched_kernel<<<(tot_h2 + 255u) / 256u, 256, 0, stream_>>>(
                                k_ptr, v_ptr, d_k_f16, d_v_f16, sh.n_head_kv, u_len, u_pad, cur_hd, u_t0, eff_ring_len,
                                prev_k_ptr, prev_v_ptr, n_past);
                            kv_unpacked_once = true;
                        }
                        const int kv_stride_n = (eff_ring_len > 0) ? cur_kv_pad : full_kv_pad;
                        const float* q_chunk  = q_all + static_cast<size_t>(q_base) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                        float*       o_chunk  = o_all + static_cast<size_t>(q_base) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                        float*       o_use    = o_chunk;
                        if (sh.n_head_kv > 1) {
                            const size_t tot_q2 = static_cast<size_t>(bq) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd >> 1);
                            cuda_kernels::pack_gqa_q_to_f16_kernel<<<(tot_q2 + 255u) / 256u, 256, 0, stream_>>>(
                                q_chunk, d_q_f16, bq, sh.n_head, sh.n_head_kv, cur_hd);
                            o_use = d_o_grp;
                        } else {
                            const size_t tot_q = static_cast<size_t>(bq) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                            const size_t n4    = (tot_q + 3u) / 4u;
                            cuda_kernels::cast_f32_to_f16_kernel<<<(n4 + 255u) / 256u, 256, 0, stream_>>>(q_chunk, d_q_f16, tot_q);
                        }
                        const int M = bq * gqa_ratio;
                        const int N = cur_kv_pad;
                        const int K = cur_hd;
                        // S_f32[M, N] = scale * Q_f16[M, K] @ K_f16[N, K]^T
                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                            N, M, K,
                            &sh.scale,
                            d_k_f16, CUDA_R_16F, K, static_cast<long long>(kv_stride_n) * K,
                            d_q_f16, CUDA_R_16F, K, static_cast<long long>(M) * K,
                            &zero_f,
                            d_s_f32, CUDA_R_32F, N, static_cast<long long>(M) * N,
                            sh.n_head_kv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        const int total_rows = sh.n_head_kv * M;
                        cuda_kernels::attn_causal_ring_softmax_f32_to_f16_kernel<<<(total_rows + 3) / 4, 128, 0, stream_>>>(
                            d_s_f32, d_p_f16, total_rows, M, gqa_ratio, cur_kv_len, N, n_past + q_base,
                            (eff_ring_len > 0) ? blk_t0 : 0, eff_ring_len);

                        // O_f32[M, K] = P_f16[M, N] @ V_f16[N, K]
                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                            K, M, N,
                            &one_f,
                            d_v_f16, CUDA_R_16F, K, static_cast<long long>(kv_stride_n) * K,
                            d_p_f16, CUDA_R_16F, N, static_cast<long long>(M) * N,
                            &zero_f,
                            o_use,   CUDA_R_32F, K, static_cast<long long>(M) * K,
                            sh.n_head_kv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        if (sh.n_head_kv > 1) {
                            const size_t tot_o = static_cast<size_t>(bq) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                            cuda_kernels::unpack_gqa_o_kernel<<<(tot_o + 255u) / 256u, 256, 0, stream_>>>(
                                d_o_grp, o_chunk, bq, sh.n_head, sh.n_head_kv, cur_hd);
                        }
                    }
                } else if (eff_ring_len == 0 && cur_hd == 64) {
                    dim3 grid((L + 31) / 32, sh.n_head);
                    cuda_kernels_sm61::gqa_attention_prefill_flash_2d_hd64_kernel<<<grid, 128, 0, stream_>>>(
                        slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                        L, sh.n_head, sh.n_head_kv, n_past, sh.scale);
                } else if (eff_ring_len == 0 && cur_hd == 128) {
                    dim3 grid((L + 31) / 32, sh.n_head);
                    cuda_kernels_sm61::gqa_attention_prefill_flash_opt_kernel<128><<<grid, 128, 0, stream_>>>(
                        slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                        L, sh.n_head, sh.n_head_kv, n_past, sh.scale);
                } else if (eff_ring_len == 0 && cur_hd <= 128 && (cur_hd & 1) == 0) {
                    dim3 grid((L + 3) / 4, sh.n_head);
                    const size_t smem_bytes = static_cast<size_t>(2 * 32 * cur_hd) * sizeof(half);
                    cuda_kernels::gqa_attention_prefill_flash_f16_kernel<<<grid, 128, smem_bytes, stream_>>>(
                        slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                        L, sh.n_head, sh.n_head_kv, cur_hd, n_past, sh.scale);
                } else if ((L >= 32 && cur_hd > 128) || (eff_ring_len > 0 && has_ring_prev)) {
                    // 通用分块 cuBLAS StridedBatched SGEMM + Causal/Ring Softmax：
                    // 支持任意 head_dim、任意 gqa_ratio、任意 ring_len，且将 gqa_ratio 合并进 M 维零重复读 K/V。
                    const int gqa_ratio = sh.n_head / sh.n_head_kv;
                    const int bq_max    = std::min(L, 256);
                    const int full_kv   = n_past + L;
                    const int kv_span   = (eff_ring_len > 0) ? std::min(full_kv, eff_ring_len + bq_max - 1) : full_kv;
                    const size_t kv_elems  = static_cast<size_t>(sh.n_head_kv) * static_cast<size_t>(kv_span) * static_cast<size_t>(cur_hd);
                    const size_t qo_elems  = (sh.n_head_kv > 1)
                                                 ? (static_cast<size_t>(bq_max) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd))
                                                 : 0;
                    const size_t s_elems   = static_cast<size_t>(bq_max) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(kv_span);
                    const size_t need_elems = 2 * kv_elems + 2 * qo_elems + s_elems;
                    if (need_elems > d_attn_tmp_elems_) {
                        if (d_attn_tmp_) cudaFree(d_attn_tmp_);
                        if (!cuda_alloc_or_managed(&d_attn_tmp_, need_elems * sizeof(float))) return false;
                        d_attn_tmp_elems_ = need_elems;
                    }
                    float* d_k_f32 = d_attn_tmp_;
                    float* d_v_f32 = d_k_f32 + kv_elems;
                    float* d_s_buf = d_v_f32 + kv_elems;
                    float* d_q_grp = d_s_buf + s_elems;
                    float* d_o_grp = d_q_grp + qo_elems;

                    const float* q_all = slot_bufs_.at(node.in0);
                    float*       o_all = slot_bufs_.at(node.out);
                    const float  zero_f = 0.0f;
                    const float  one_f  = 1.0f;

                    // 无回绕时只需解包一次完整 KV 供所有 Q 分块复用
                    bool kv_unpacked_once = false;
                    for (int q_base = 0; q_base < L; q_base += bq_max) {
                        const int bq       = std::min(bq_max, L - q_base);
                        const int blk_end  = n_past + q_base + bq;
                        const int blk_t0   = (eff_ring_len > 0 && (n_past + q_base + 1) > eff_ring_len)
                                                 ? (n_past + q_base + 1 - eff_ring_len)
                                                 : 0;
                        const int cur_kv_len = blk_end - blk_t0;
                        if (eff_ring_len > 0 || !kv_unpacked_once) {
                            const int u_t0  = (eff_ring_len > 0) ? blk_t0 : 0;
                            const int u_len = (eff_ring_len > 0) ? cur_kv_len : full_kv;
                            const size_t tot_kv = static_cast<size_t>(sh.n_head_kv) * static_cast<size_t>(u_len) * static_cast<size_t>(cur_hd);
                            cuda_kernels::unpack_kv_f16_to_f32_batched_kernel<<<(tot_kv + 255) / 256, 256, 0, stream_>>>(
                                k_ptr, v_ptr, d_k_f32, d_v_f32, sh.n_head_kv, u_len, cur_hd, u_t0, eff_ring_len,
                                prev_k_ptr, prev_v_ptr, n_past);
                            kv_unpacked_once = true;
                        }
                        const int kv_stride_n = (eff_ring_len > 0) ? cur_kv_len : full_kv;
                        const float* q_chunk = q_all + static_cast<size_t>(q_base) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                        float*       o_chunk = o_all + static_cast<size_t>(q_base) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                        const float* q_use   = q_chunk;
                        float*       o_use   = o_chunk;
                        if (sh.n_head_kv > 1) {
                            const size_t tot_q = static_cast<size_t>(bq) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                            cuda_kernels::pack_gqa_q_kernel<<<(tot_q + 255) / 256, 256, 0, stream_>>>(
                                q_chunk, d_q_grp, bq, sh.n_head, sh.n_head_kv, cur_hd);
                            q_use = d_q_grp;
                            o_use = d_o_grp;
                        }
                        const int M = bq * gqa_ratio;
                        const int N = cur_kv_len;
                        const int K = cur_hd;
                        // S[M, N] = scale * Q[M, K] @ K[N, K]^T
                        cublasSgemmStridedBatched(
                            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                            N, M, K,
                            &sh.scale,
                            d_k_f32, K, static_cast<long long>(kv_stride_n) * K,
                            q_use,   K, static_cast<long long>(M) * K,
                            &zero_f,
                            d_s_buf, N, static_cast<long long>(M) * N,
                            sh.n_head_kv);

                        const int total_rows = sh.n_head_kv * M;
                        cuda_kernels::attn_causal_ring_softmax_inplace_kernel<<<(total_rows + 3) / 4, 128, 0, stream_>>>(
                            d_s_buf, total_rows, M, gqa_ratio, N, n_past + q_base, (eff_ring_len > 0) ? blk_t0 : 0, eff_ring_len);

                        // O[M, K] = P[M, N] @ V[N, K]
                        cublasSgemmStridedBatched(
                            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                            K, M, N,
                            &one_f,
                            d_v_f32, K, static_cast<long long>(kv_stride_n) * K,
                            d_s_buf, N, static_cast<long long>(M) * N,
                            &zero_f,
                            o_use,   K, static_cast<long long>(M) * K,
                            sh.n_head_kv);

                        if (sh.n_head_kv > 1) {
                            const size_t tot_o = static_cast<size_t>(bq) * static_cast<size_t>(sh.n_head) * static_cast<size_t>(cur_hd);
                            cuda_kernels::unpack_gqa_o_kernel<<<(tot_o + 255) / 256, 256, 0, stream_>>>(
                                d_o_grp, o_chunk, bq, sh.n_head, sh.n_head_kv, cur_hd);
                        }
                    }
                } else if ((cur_hd & 1) == 0 && cur_hd <= 512) {
                    const int gqa_ratio = sh.n_head / sh.n_head_kv;
                    const int bh = (gqa_ratio % 8 == 0) ? 8 :
                                   (gqa_ratio % 4 == 0) ? 4 :
                                   (gqa_ratio % 2 == 0) ? 2 : 1;
                    const int bq = 8 / bh;
                    dim3 grid((L + bq - 1) / bq, sh.n_head / bh);
                    const size_t smem_bytes = static_cast<size_t>(2 * 16 * cur_hd) * sizeof(half);
                    if (eff_ring_len > 0) {
                        cuda_kernels::gqa_attention_prefill_tiled_f16_kernel<true><<<grid, 256, smem_bytes, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            L, sh.n_head, sh.n_head_kv, cur_hd, n_past, sh.scale, eff_ring_len, bh, bq);
                    } else {
                        cuda_kernels::gqa_attention_prefill_tiled_f16_kernel<false><<<grid, 256, smem_bytes, stream_>>>(
                            slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                            L, sh.n_head, sh.n_head_kv, cur_hd, n_past, sh.scale, 0, bh, bq);
                    }
                } else {
                    dim3 grid(L, sh.n_head);
                    cuda_kernels::gqa_attention_prefill_f16_kernel<<<grid, 32, 0, stream_>>>(
                        slot_bufs_.at(node.in0), k_ptr, v_ptr, slot_bufs_.at(node.out),
                        L, sh.n_head, sh.n_head_kv, cur_hd, n_past, sh.scale, eff_ring_len);
                }
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::SLICE_QKV: {
                const std::string& k_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[0] : node.out2;
                const std::string& v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : "";
                const int d = sh.out_dim;
                const int total = L * d;
                if (node.attr.head_dim > 0 && (d % node.attr.head_dim) == 0) {
                    cuda_kernels::slice_qkv_head_interleaved_f32_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                        slot_bufs_.at(k_slot), slot_bufs_.at(v_slot), L, d, node.attr.head_dim);
                } else {
                    cuda_kernels::slice_qkv_f32_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0),
                        slot_bufs_.at(node.out),
                        slot_bufs_.at(k_slot),
                        slot_bufs_.at(v_slot),
                        L, d);
                }
                invalidate_act(node.out);
                invalidate_act(k_slot);
                invalidate_act(v_slot);
                set_r(node.out, L);
                set_r(k_slot, L);
                set_r(v_slot, L);
                return true;
            }
            case OpType::BIDIR_ATTENTION: {
                const int nh     = std::max(1, sh.n_head);
                const int cur_hd = std::max(1, sh.head_dim);
                const int B      = (batch_B > 1 && (L % batch_B) == 0) ? batch_B : 1;
                const int L_per  = std::max(1, L / B);
                const std::string* attn_kv = kernel_for_node(node, L_per);
                if (policy_.major >= 8 && (cur_hd == 64 || cur_hd == 128) && L_per >= 16 &&
                    !kernel_is(attn_kv, "cuda.attn.cublas_strided")) {
                    const size_t qkv_elems = static_cast<size_t>(B) * static_cast<size_t>(nh) *
                                             static_cast<size_t>(L_per) * static_cast<size_t>(cur_hd);
                    const size_t need_bf16 = 3u * qkv_elems;
                    if (need_bf16 > d_attn_bf16_elems_) {
                        if (d_attn_bf16_) cudaFree(d_attn_bf16_);
                        if (!cuda_alloc_or_managed(&d_attn_bf16_, need_bf16 * sizeof(uint16_t))) return false;
                        d_attn_bf16_elems_ = need_bf16;
                    }
                    uint16_t* d_q_bf16 = d_attn_bf16_;
                    uint16_t* d_k_bf16 = d_q_bf16 + qkv_elems;
                    uint16_t* d_v_bf16 = d_k_bf16 + qkv_elems;
                    cuda_kernels_sm80::pack_batched_heads_f32_to_bf16_kernel<<<(qkv_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), d_q_bf16, B, L_per, nh, cur_hd);
                    cuda_kernels_sm80::pack_batched_heads_f32_to_bf16_kernel<<<(qkv_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in1), d_k_bf16, B, L_per, nh, cur_hd);
                    cuda_kernels_sm80::pack_batched_heads_f32_to_bf16_kernel<<<(qkv_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in2), d_v_bf16, B, L_per, nh, cur_hd);
                    dim3 grid((L_per + 63) / 64, B * nh);
                    if (cur_hd == 128) {
                        cuda_kernels_sm80::flash_bidir_cross_attn_mma_bf16_sm80_kernel<128><<<grid, 128, 0, stream_>>>(
                            d_q_bf16, d_k_bf16, d_v_bf16, slot_bufs_.at(node.out),
                            B, L_per, L_per, nh, nh, sh.scale, L_per, L_per);
                    } else {
                        cuda_kernels_sm80::flash_bidir_cross_attn_mma_bf16_sm80_kernel<64><<<grid, 128, 0, stream_>>>(
                            d_q_bf16, d_k_bf16, d_v_bf16, slot_bufs_.at(node.out),
                            B, L_per, L_per, nh, nh, sh.scale, L_per, L_per);
                    }
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }
                if (policy_.has_fp16_tc && L_per >= 16 && (cur_hd & 7) == 0) {
                    const int L_pad  = pad_up(L_per, 8);
                    const int bq_max = std::min(L_per, 256);
                    const int b_nh   = B * nh;
                    const size_t kv_elems = static_cast<size_t>(b_nh) * static_cast<size_t>(L_pad) * static_cast<size_t>(cur_hd);
                    const size_t q_elems  = static_cast<size_t>(b_nh) * static_cast<size_t>(bq_max) * static_cast<size_t>(cur_hd);
                    const size_t p_elems  = static_cast<size_t>(b_nh) * static_cast<size_t>(bq_max) * static_cast<size_t>(L_pad);
                    const size_t need_f16 = 2u * kv_elems + q_elems + p_elems;
                    if (need_f16 > d_attn_f16_elems_) {
                        if (d_attn_f16_) cudaFree(d_attn_f16_);
                        if (!cuda_alloc_or_managed(&d_attn_f16_, need_f16 * sizeof(half))) return false;
                        d_attn_f16_elems_ = need_f16;
                    }
                    const size_t o_elems  = q_elems;
                    const size_t need_f32 = p_elems + o_elems;
                    if (need_f32 > d_attn_tmp_elems_) {
                        if (d_attn_tmp_) cudaFree(d_attn_tmp_);
                        if (!cuda_alloc_or_managed(&d_attn_tmp_, need_f32 * sizeof(float))) return false;
                        d_attn_tmp_elems_ = need_f32;
                    }
                    half*  d_k_f16 = d_attn_f16_;
                    half*  d_v_f16 = d_k_f16 + kv_elems;
                    half*  d_q_f16 = d_v_f16 + kv_elems;
                    half*  d_p_f16 = d_q_f16 + q_elems;
                    float* d_s_f32 = d_attn_tmp_;
                    float* d_o_grp = d_s_f32 + p_elems;

                    const size_t kv_h2 = static_cast<size_t>(b_nh) * static_cast<size_t>(L_pad) * static_cast<size_t>(cur_hd >> 1);
                    cuda_kernels::pack_batched_heads_f32_to_f16_kernel<<<(kv_h2 + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in1), d_k_f16, B, L_per, L_pad, nh, cur_hd);
                    cuda_kernels::pack_batched_heads_f32_to_f16_kernel<<<(kv_h2 + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in2), d_v_f16, B, L_per, L_pad, nh, cur_hd);

                    const float* q_all = slot_bufs_.at(node.in0);
                    float*       o_all = slot_bufs_.at(node.out);
                    const float  zero_f = 0.0f, one_f = 1.0f;
                    for (int q_base = 0; q_base < L_per; q_base += bq_max) {
                        const int bq = std::min(bq_max, L_per - q_base);
                        const size_t q_h2 = static_cast<size_t>(b_nh) * static_cast<size_t>(bq) * static_cast<size_t>(cur_hd >> 1);
                        cuda_kernels::pack_batched_gqa_q_slice_f32_to_f16_kernel<<<(q_h2 + 255u) / 256u, 256, 0, stream_>>>(
                            q_all, d_q_f16, B, L_per, q_base, bq, nh, nh, cur_hd);
                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                            L_pad, bq, cur_hd,
                            &sh.scale,
                            d_k_f16, CUDA_R_16F, cur_hd, static_cast<long long>(L_pad) * cur_hd,
                            d_q_f16, CUDA_R_16F, cur_hd, static_cast<long long>(bq) * cur_hd,
                            &zero_f,
                            d_s_f32, CUDA_R_32F, L_pad, static_cast<long long>(bq) * L_pad,
                            b_nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        const int total_rows = b_nh * bq;
                        cuda_kernels::attn_bidir_softmax_f32_to_f16_kernel<<<(total_rows + 3) / 4, 128, 0, stream_>>>(
                            d_s_f32, d_p_f16, total_rows, L_per, L_pad);

                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                            cur_hd, bq, L_pad,
                            &one_f,
                            d_v_f16, CUDA_R_16F, cur_hd, static_cast<long long>(L_pad) * cur_hd,
                            d_p_f16, CUDA_R_16F, L_pad, static_cast<long long>(bq) * L_pad,
                            &zero_f,
                            d_o_grp, CUDA_R_32F, cur_hd, static_cast<long long>(bq) * cur_hd,
                            b_nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        const size_t tot_o = static_cast<size_t>(b_nh) * static_cast<size_t>(bq) * static_cast<size_t>(cur_hd);
                        cuda_kernels::unpack_batched_gqa_o_slice_kernel<<<(tot_o + 255u) / 256u, 256, 0, stream_>>>(
                            d_o_grp, o_all, B, L_per, q_base, bq, nh, nh, cur_hd);
                    }
                    invalidate_act(node.out);
                    set_r(node.out, L);
                    return true;
                }
                const size_t b_stride = static_cast<size_t>(L_per) * static_cast<size_t>(nh * cur_hd);
                for (int b = 0; b < B; ++b) {
                    dim3 grid(L_per, nh);
                    cuda_kernels::bidir_attention_f32_kernel<<<grid, 32, 0, stream_>>>(
                        slot_bufs_.at(node.in0) + static_cast<size_t>(b) * b_stride,
                        slot_bufs_.at(node.in1) + static_cast<size_t>(b) * b_stride,
                        slot_bufs_.at(node.in2) + static_cast<size_t>(b) * b_stride,
                        slot_bufs_.at(node.out) + static_cast<size_t>(b) * b_stride,
                        L_per, nh, cur_hd, sh.scale);
                }
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::CROSS_ATTENTION: {
                const int nh      = std::max(1, sh.n_head);
                const int hd      = std::max(1, sh.head_dim);
                const int nkv     = (sh.n_head_kv > 0) ? sh.n_head_kv : std::max(1, sh.in1_dim / hd);
                const int rows_q  = get_r(node.in0);
                const int rows_kv = get_r(node.in1);
                const int B       = (batch_B > 1 && (rows_q % batch_B) == 0 && (rows_kv % batch_B) == 0) ? batch_B : 1;
                const int L_q     = std::max(1, rows_q / B);
                const int L_kv    = std::max(1, rows_kv / B);
                auto valid_kv_for_b = [&](int b) -> int {
                    if (b < static_cast<int>(cross_attn_valid_lens_.size()) && cross_attn_valid_lens_[static_cast<size_t>(b)] > 0) {
                        return std::min(L_kv, cross_attn_valid_lens_[static_cast<size_t>(b)]);
                    }
                    return L_kv;
                };
                const bool fast_mask_ok = cross_attn_valid_lens_.empty() || B <= 2;
                const std::string* attn_kv = kernel_for_node(node, L_q);
                if (fast_mask_ok && policy_.major >= 8 && (hd == 64 || hd == 128) &&
                    L_q >= 16 && L_kv >= 1 && nkv > 0 && (nh % nkv) == 0 &&
                    !kernel_is(attn_kv, "cuda.attn.cublas_strided")) {
                    const size_t q_elems  = static_cast<size_t>(B) * static_cast<size_t>(nh) *
                                            static_cast<size_t>(L_q) * static_cast<size_t>(hd);
                    const size_t kv_elems = static_cast<size_t>(B) * static_cast<size_t>(nkv) *
                                            static_cast<size_t>(L_kv) * static_cast<size_t>(hd);
                    const size_t need_bf16 = q_elems + 2u * kv_elems;
                    if (need_bf16 > d_attn_bf16_elems_) {
                        if (d_attn_bf16_) cudaFree(d_attn_bf16_);
                        if (!cuda_alloc_or_managed(&d_attn_bf16_, need_bf16 * sizeof(uint16_t))) return false;
                        d_attn_bf16_elems_ = need_bf16;
                    }
                    uint16_t* d_q_bf16 = d_attn_bf16_;
                    uint16_t* d_k_bf16 = d_q_bf16 + q_elems;
                    uint16_t* d_v_bf16 = d_k_bf16 + kv_elems;
                    cuda_kernels_sm80::pack_batched_heads_f32_to_bf16_kernel<<<(q_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), d_q_bf16, B, L_q, nh, hd);
                    cuda_kernels_sm80::pack_batched_heads_f32_to_bf16_kernel<<<(kv_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in1), d_k_bf16, B, L_kv, nkv, hd);
                    cuda_kernels_sm80::pack_batched_heads_f32_to_bf16_kernel<<<(kv_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in2), d_v_bf16, B, L_kv, nkv, hd);
                    const int kv_len_b0 = valid_kv_for_b(0);
                    const int kv_len_b1 = (B >= 2) ? valid_kv_for_b(1) : kv_len_b0;
                    dim3 grid((L_q + 63) / 64, B * nh);
                    if (hd == 128) {
                        cuda_kernels_sm80::flash_bidir_cross_attn_mma_bf16_sm80_kernel<128><<<grid, 128, 0, stream_>>>(
                            d_q_bf16, d_k_bf16, d_v_bf16, slot_bufs_.at(node.out),
                            B, L_q, L_kv, nh, nkv, sh.scale, kv_len_b0, kv_len_b1);
                    } else {
                        cuda_kernels_sm80::flash_bidir_cross_attn_mma_bf16_sm80_kernel<64><<<grid, 128, 0, stream_>>>(
                            d_q_bf16, d_k_bf16, d_v_bf16, slot_bufs_.at(node.out),
                            B, L_q, L_kv, nh, nkv, sh.scale, kv_len_b0, kv_len_b1);
                    }
                    invalidate_act(node.out);
                    set_r(node.out, rows_q);
                    return true;
                }
                if (fast_mask_ok && policy_.has_fp16_tc && L_q >= 8 && L_kv >= 8 && (hd & 7) == 0 && nkv > 0 && (nh % nkv) == 0) {
                    const int gqa_ratio = nh / nkv;
                    const int L_kv_pad  = pad_up(L_kv, 8);
                    const int bq_max    = std::min(L_q, 256);
                    const int b_nkv     = B * nkv;
                    const size_t kv_elems = static_cast<size_t>(b_nkv) * static_cast<size_t>(L_kv_pad) * static_cast<size_t>(hd);
                    const size_t q_elems  = static_cast<size_t>(B * nh) * static_cast<size_t>(bq_max) * static_cast<size_t>(hd);
                    const size_t p_elems  = static_cast<size_t>(B * nh) * static_cast<size_t>(bq_max) * static_cast<size_t>(L_kv_pad);
                    const size_t need_f16 = 2u * kv_elems + q_elems + p_elems;
                    if (need_f16 > d_attn_f16_elems_) {
                        if (d_attn_f16_) cudaFree(d_attn_f16_);
                        if (!cuda_alloc_or_managed(&d_attn_f16_, need_f16 * sizeof(half))) return false;
                        d_attn_f16_elems_ = need_f16;
                    }
                    const size_t o_elems  = q_elems;
                    const size_t need_f32 = p_elems + o_elems;
                    if (need_f32 > d_attn_tmp_elems_) {
                        if (d_attn_tmp_) cudaFree(d_attn_tmp_);
                        if (!cuda_alloc_or_managed(&d_attn_tmp_, need_f32 * sizeof(float))) return false;
                        d_attn_tmp_elems_ = need_f32;
                    }
                    half*  d_k_f16 = d_attn_f16_;
                    half*  d_v_f16 = d_k_f16 + kv_elems;
                    half*  d_q_f16 = d_v_f16 + kv_elems;
                    half*  d_p_f16 = d_q_f16 + q_elems;
                    float* d_s_f32 = d_attn_tmp_;
                    float* d_o_grp = d_s_f32 + p_elems;

                    const size_t kv_h2 = static_cast<size_t>(b_nkv) * static_cast<size_t>(L_kv_pad) * static_cast<size_t>(hd >> 1);
                    cuda_kernels::pack_batched_heads_f32_to_f16_kernel<<<(kv_h2 + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in1), d_k_f16, B, L_kv, L_kv_pad, nkv, hd);
                    cuda_kernels::pack_batched_heads_f32_to_f16_kernel<<<(kv_h2 + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in2), d_v_f16, B, L_kv, L_kv_pad, nkv, hd);

                    const float* q_all = slot_bufs_.at(node.in0);
                    float*       o_all = slot_bufs_.at(node.out);
                    const float  zero_f = 0.0f, one_f = 1.0f;
                    for (int q_base = 0; q_base < L_q; q_base += bq_max) {
                        const int bq = std::min(bq_max, L_q - q_base);
                        const int M  = bq * gqa_ratio;
                        const size_t q_h2 = static_cast<size_t>(B * nh) * static_cast<size_t>(bq) * static_cast<size_t>(hd >> 1);
                        cuda_kernels::pack_batched_gqa_q_slice_f32_to_f16_kernel<<<(q_h2 + 255u) / 256u, 256, 0, stream_>>>(
                            q_all, d_q_f16, B, L_q, q_base, bq, nh, nkv, hd);
                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                            L_kv_pad, M, hd,
                            &sh.scale,
                            d_k_f16, CUDA_R_16F, hd, static_cast<long long>(L_kv_pad) * hd,
                            d_q_f16, CUDA_R_16F, hd, static_cast<long long>(M) * hd,
                            &zero_f,
                            d_s_f32, CUDA_R_32F, L_kv_pad, static_cast<long long>(M) * L_kv_pad,
                            b_nkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        const int total_rows = b_nkv * M;
                        const int kv_len_b0  = valid_kv_for_b(0);
                        const int kv_len_b1  = (B == 2) ? valid_kv_for_b(1) : kv_len_b0;
                        const int rows_per_b = (B == 2) ? (nkv * M) : 0;
                        cuda_kernels::attn_bidir_softmax_f32_to_f16_kernel<<<(total_rows + 3) / 4, 128, 0, stream_>>>(
                            d_s_f32, d_p_f16, total_rows, kv_len_b0, L_kv_pad, rows_per_b, kv_len_b1);

                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                            hd, M, L_kv_pad,
                            &one_f,
                            d_v_f16, CUDA_R_16F, hd, static_cast<long long>(L_kv_pad) * hd,
                            d_p_f16, CUDA_R_16F, L_kv_pad, static_cast<long long>(M) * L_kv_pad,
                            &zero_f,
                            d_o_grp, CUDA_R_32F, hd, static_cast<long long>(M) * hd,
                            b_nkv, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                        const size_t tot_o = static_cast<size_t>(B * nh) * static_cast<size_t>(bq) * static_cast<size_t>(hd);
                        cuda_kernels::unpack_batched_gqa_o_slice_kernel<<<(tot_o + 255u) / 256u, 256, 0, stream_>>>(
                            d_o_grp, o_all, B, L_q, q_base, bq, nh, nkv, hd);
                    }
                    invalidate_act(node.out);
                    set_r(node.out, rows_q);
                    return true;
                }
                const size_t q_b_stride  = static_cast<size_t>(L_q)  * static_cast<size_t>(nh * hd);
                const size_t kv_b_stride = static_cast<size_t>(L_kv) * static_cast<size_t>(nkv * hd);
                for (int b = 0; b < B; ++b) {
                    dim3 grid(L_q, nh);
                    cuda_kernels::cross_attention_f32_kernel<<<grid, 32, 0, stream_>>>(
                        slot_bufs_.at(node.in0) + static_cast<size_t>(b) * q_b_stride,
                        slot_bufs_.at(node.in1) + static_cast<size_t>(b) * kv_b_stride,
                        slot_bufs_.at(node.in2) + static_cast<size_t>(b) * kv_b_stride,
                        slot_bufs_.at(node.out) + static_cast<size_t>(b) * q_b_stride,
                        L_q, valid_kv_for_b(b), nh, nkv, hd, sh.scale);
                }
                invalidate_act(node.out);
                set_r(node.out, rows_q);
                return true;
            }
            case OpType::CONV1D: {
                const auto& w = weights_.at(node.weight);
                const float* b = (!node.bias.empty() && weights_.count(node.bias)) ? weights_.at(node.bias).d_f32 : nullptr;
                const int cin  = sh.in0_dim;
                const int K    = (w.dims.size() == 3) ? static_cast<int>(w.dims[1]) : 1;
                const int cout = sh.out_dim;
                const int st   = std::max(1, node.attr.stride);
                const int pad  = std::max(0, node.attr.padding);
                const int dil  = std::max(1, node.attr.dilation);
                const int gr   = std::max(1, node.attr.groups);
                const int l_out = std::max(1, (L + 2 * pad - ((K - 1) * dil + 1)) / st + 1);
                dim3 grid((cout + 255) / 256, l_out);
                cuda_kernels::conv1d_f32_kernel<<<grid, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), w.d_f32, b, slot_bufs_.at(node.out),
                    L, cin, K, cout, st, pad, dil, gr, l_out);
                invalidate_act(node.out);
                set_r(node.out, l_out);
                return true;
            }
            case OpType::MEAN_POOL: {
                const int d = sh.out_dim;
                cuda_kernels::mean_pool_f32_kernel<<<(d + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, d);
                invalidate_act(node.out);
                set_r(node.out, 1);
                return true;
            }
            case OpType::L2_NORM: {
                const int d = sh.out_dim;
                const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                cuda_kernels::l2_norm_f32_kernel<<<L, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, d, eps);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::TRANSPOSE: {
                const int d = sh.out_dim;
                const int tot = L * d;
                cuda_kernels::transpose_2d_f32_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, d);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::SPATIAL_MERGE: {
                const int d = sh.in0_dim;
                const int n_out = std::max(1, L / 4);
                const int total = n_out * 4 * d;
                cuda_kernels::spatial_merge_2x2_f32_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n_out, d);
                invalidate_act(node.out);
                set_r(node.out, n_out);
                return true;
            }
            case OpType::LOGIT_SOFTCAP: {
                const int n = L * sh.out_dim;
                const float cap = (sh.softcap > 0.0f) ? sh.softcap : 30.0f;
                cuda_kernels::logit_softcap_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n, cap);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::EW_MUL:
            case OpType::EW_ADD: {
                const int mode     = (node.op == OpType::EW_ADD) ? 0 : 2;
                const float* a_ptr = slot_bufs_.at(node.in0);
                const int a_rows   = get_r(node.in0);
                const float* b_ptr = nullptr;
                int b_rows         = a_rows;
                if (!node.in1.empty()) {
                    b_ptr  = slot_bufs_.at(node.in1);
                    b_rows = get_r(node.in1);
                } else if (!node.weight.empty()) {
                    const DeviceWeight* bw = find_weight(node.weight);
                    if (!bw || !bw->d_f32) return false;
                    b_ptr  = bw->d_f32;
                    b_rows = 1;
                } else {
                    return false;
                }
                const int cols     = sh.out_dim;
                const int out_rows = std::max(a_rows, b_rows);
                const size_t n     = static_cast<size_t>(out_rows) * static_cast<size_t>(cols);
                if (a_rows == b_rows) {
                    if (mode == 0) {
                        cuda_kernels::ew_add_f32_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                            a_ptr, b_ptr, slot_bufs_.at(node.out), static_cast<int>(n));
                    } else {
                        cuda_kernels::ew_mul_f32_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                            a_ptr, b_ptr, slot_bufs_.at(node.out), static_cast<int>(n));
                    }
                } else {
                    cuda_kernels::ew_binary_broadcast_f32_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                        a_ptr, a_rows, b_ptr, b_rows, slot_bufs_.at(node.out),
                        out_rows, cols, batch_B, mode);
                }
                invalidate_act(node.out);
                set_r(node.out, out_rows);
                return true;
            }
            case OpType::ADD_SCALAR: {
                const int n = L * sh.out_dim;
                cuda_kernels::add_scalar_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), node.attr.scalar, slot_bufs_.at(node.out), n);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::CONCAT: {
                const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                const int d0 = (sh.in0_dim > 0) ? sh.in0_dim : slot_dims_cache_.at(node.in0);
                const int d1 = !node.in1.empty() ? ((sh.in1_dim > 0) ? sh.in1_dim : slot_dims_cache_.at(node.in1)) : 0;
                const int d2 = !node.in2.empty() ? slot_dims_cache_.at(node.in2) : 0;
                if (axis0) {
                    const int r0 = get_r(node.in0);
                    const int r1 = !node.in1.empty() ? get_r(node.in1) : 0;
                    const int r2 = !node.in2.empty() ? get_r(node.in2) : 0;
                    float* dst = slot_bufs_.at(node.out);
                    size_t off = 0;
                    auto copy_in = [&](const std::string& s, int r) -> bool {
                        if (s.empty() || r <= 0) return true;
                        const size_t cnt = static_cast<size_t>(r) * static_cast<size_t>(d0);
                        LLMOO_CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_bufs_.at(s), cnt * sizeof(float),
                                                         cudaMemcpyDeviceToDevice, stream_));
                        off += cnt;
                        return true;
                    };
                    if (!copy_in(node.in0, r0) || !copy_in(node.in1, r1) || !copy_in(node.in2, r2)) return false;
                    invalidate_act(node.out);
                    set_r(node.out, r0 + r1 + r2);
                    return true;
                }
                const int rows = get_r(node.in0);
                const float* p0 = slot_bufs_.at(node.in0);
                const float* p1 = !node.in1.empty() ? slot_bufs_.at(node.in1) : nullptr;
                const float* p2 = !node.in2.empty() ? slot_bufs_.at(node.in2) : nullptr;
                const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(d0 + d1 + d2);
                cuda_kernels::concat_last_dim_f32_kernel<<<(total + 255u) / 256u, 256, 0, stream_>>>(
                    p0, d0, p1, d1, p2, d2, slot_bufs_.at(node.out), rows);
                invalidate_act(node.out);
                set_r(node.out, rows);
                return true;
            }
            case OpType::SCALE: {
                const DeviceWeight* w = !node.weight.empty() ? find_weight(node.weight) : nullptr;
                if (node.in0.empty() || !slot_bufs_.count(node.in0)) {
                    if (!w || !w->d_f32) return false;
                    const int C = (node.attr.reshape_dim > 0) ? node.attr.reshape_dim : std::max(1, sh.out_dim);
                    const size_t nel = static_cast<size_t>(std::max(1, w->out_dim)) * static_cast<size_t>(std::max(1, w->in_dim));
                    const int R = std::max(1, static_cast<int>(nel / static_cast<size_t>(C)));
                    const size_t tot = static_cast<size_t>(R) * static_cast<size_t>(C);
                    if (node.attr.scale != 0.0f && node.attr.scale != 1.0f) {
                        cuda_kernels::scale_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                            w->d_f32, nullptr, node.attr.scale, slot_bufs_.at(node.out), static_cast<int>(tot));
                    } else {
                        LLMOO_CUDA_CHECK(cudaMemcpyAsync(slot_bufs_.at(node.out), w->d_f32,
                                                         tot * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                    }
                    invalidate_act(node.out);
                    set_r(node.out, R);
                    return true;
                }
                const int n = L * sh.out_dim;
                const float* ws = w ? w->d_f32 : nullptr;
                cuda_kernels::scale_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), ws, sh.scale, slot_bufs_.at(node.out), n);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::SLICE: {
                if (node.attr.axis == 0 || node.attr.axis == -2) {
                    const int in_rows = get_r(node.in0);
                    const int D = (sh.out_dim > 0) ? sh.out_dim : sh.in0_dim;
                    int off = node.attr.slice_offset;
                    int len = node.attr.slice_len;
                    if (!node.in1.empty() && slot_bufs_.count(node.in1)) {
                        float rv[2] = {0.0f, 0.0f};
                        const int rcols = std::min(2, std::max(1, get_r(node.in1) * (slot_dims_cache_.count(node.in1) ? slot_dims_cache_.at(node.in1) : 1)));
                        LLMOO_CUDA_CHECK(cudaMemcpyAsync(rv, slot_bufs_.at(node.in1), static_cast<size_t>(rcols) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                        LLMOO_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        off = static_cast<int>(std::lround(rv[0]));
                        if (rcols >= 2) len = static_cast<int>(std::lround(rv[1]));
                    }
                    if (off < 0) off += in_rows;
                    off = std::max(0, std::min(in_rows, off));
                    if (len <= 0) len = in_rows - off;
                    len = std::max(0, std::min(in_rows - off, len));
                    if (len > 0) {
                        LLMOO_CUDA_CHECK(cudaMemcpyAsync(slot_bufs_.at(node.out),
                                                         slot_bufs_.at(node.in0) + static_cast<size_t>(off) * D,
                                                         static_cast<size_t>(len) * D * sizeof(float),
                                                         cudaMemcpyDeviceToDevice, stream_));
                    }
                    invalidate_act(node.out);
                    set_r(node.out, std::max(1, len));
                    return true;
                }
                const int n = L * sh.out_dim;
                cuda_kernels::slice_feat_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out), L, sh.in0_dim, node.attr.slice_offset, sh.out_dim);
                invalidate_act(node.out);
                set_r(node.out, L);
                return true;
            }
            case OpType::SWIGLU: {
                const int d = sh.out_dim > 0 ? sh.out_dim : cfg_.get_int("n_ff", 0);
                const size_t n = static_cast<size_t>(L) * static_cast<size_t>(d);
                if (allow_f16_only_act && n <= d_act_f16_elems_) {
                    cuda_kernels::fused_swiglu_to_f16_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_f16_, nullptr, n);
                    prefill_f16_slot_ = node.out;
                    prefill_f16_L_    = L;
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                } else if (allow_q8_only_act && (d & 31) == 0) {
                    const int total_blocks = L * (d >> 5);
                    cuda_kernels_sm61::fused_swiglu_quant_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_qs_, d_act_d_, total_blocks);
                    prefill_q8_slot_  = node.out;
                    prefill_q8_L_     = L;
                    prefill_q8_has_s_ = false;
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                } else {
                    cuda_kernels::swiglu_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), static_cast<int>(n));
                    invalidate_act(node.out);
                }
                set_r(node.out, L);
                return true;
            }
            case OpType::GEGLU: {
                const int d = sh.out_dim > 0 ? sh.out_dim : cfg_.get_int("n_ff", 0);
                const size_t n = static_cast<size_t>(L) * static_cast<size_t>(d);
                if (allow_f16_only_act && n <= d_act_f16_elems_) {
                    cuda_kernels::fused_geglu_to_f16_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_f16_, nullptr, n);
                    prefill_f16_slot_ = node.out;
                    prefill_f16_L_    = L;
                    if (prefill_q8_slot_ == node.out) prefill_q8_slot_.clear();
                } else if (allow_q8_only_act && (d & 31) == 0) {
                    const int total_blocks = L * (d >> 5);
                    cuda_kernels::fused_geglu_quant_q8_1_kernel<<<(total_blocks + 3) / 4, 128, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), d_act_qs_, d_act_d_, total_blocks);
                    prefill_q8_slot_  = node.out;
                    prefill_q8_L_     = L;
                    prefill_q8_has_s_ = false;
                    if (prefill_f16_slot_ == node.out) prefill_f16_slot_.clear();
                } else {
                    cuda_kernels::geglu_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.out), static_cast<int>(n));
                    invalidate_act(node.out);
                }
                set_r(node.out, L);
                return true;
            }
            case OpType::RESIDUAL_ADD: {
                const int d = (sh.out_dim > 0) ? sh.out_dim : cfg_.get_int("n_embd", 0);
                const int r0 = get_r(node.in0);
                const int r1 = get_r(node.in1);
                const int out_r = std::max(r0, r1);
                float* p_out = slot_bufs_.at(node.out);
                float* p_in0 = slot_bufs_.at(node.in0);
                float* p_in1 = slot_bufs_.at(node.in1);
                if (r0 != r1) {
                    const size_t n = static_cast<size_t>(out_r) * static_cast<size_t>(d);
                    cuda_kernels::ew_binary_broadcast_f32_kernel<<<(n + 255u) / 256u, 256, 0, stream_>>>(
                        p_in0, r0, p_in1, r1, p_out, out_r, d, batch_B, 0);
                } else {
                    const int n = out_r * d;
                    if (p_out == p_in0) {
                        cuda_kernels::residual_add_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, n);
                    } else if (p_out == p_in1) {
                        cuda_kernels::residual_add_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in1, p_in0, n);
                    } else {
                        cuda_kernels::ew_add_f32_kernel<<<(n + 255) / 256, 256, 0, stream_>>>(p_in0, p_in1, p_out, n);
                    }
                }
                invalidate_act(node.out);
                set_r(node.out, out_r);
                return true;
            }
            case OpType::GROUP_NORM: {
                const int in_rows = get_r(node.in0);
                const int C = (sh.out_dim > 0) ? sh.out_dim : sh.in0_dim;
                int G = (node.attr.groups > 0) ? node.attr.groups : 32;
                while (G > 1 && (C % G) != 0) --G;
                int spatial = 1;
                if (node.attr.in_h > 0 || node.attr.in_w > 0) {
                    const int H = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, in_rows / node.attr.in_w);
                    const int W = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, in_rows / node.attr.in_h);
                    if (H * W > 0 && (in_rows % (H * W)) == 0) spatial = H * W;
                } else {
                    auto git = slot_grid_3d_.find(node.in0);
                    if (git != slot_grid_3d_.end() && git->second.valid()) {
                        const int sp = git->second.t * git->second.h * git->second.w;
                        if (sp > 0 && (in_rows % sp) == 0) spatial = sp;
                    }
                }
                const int N = std::max(1, in_rows / spatial);
                const DeviceWeight* ww = node.weight.empty() ? nullptr : find_weight(node.weight);
                const DeviceWeight* wb = node.bias.empty() ? nullptr : find_weight(node.bias);
                const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
                cuda_kernels::group_norm_3d_f32_kernel<<<dim3(G, N), 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), ww ? ww->d_f32 : nullptr, wb ? wb->d_f32 : nullptr,
                    slot_bufs_.at(node.out), N, spatial, C, G, eps);
                invalidate_act(node.out);
                set_r(node.out, in_rows);
                if (slot_grid_3d_.count(node.in0)) slot_grid_3d_[node.out] = slot_grid_3d_[node.in0];
                return true;
            }
            case OpType::CONV3D: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w || !w->d_f32) return false;
                const DeviceWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                const int in_rows = get_r(node.in0);
                const int C_in = sh.in0_dim;
                int T_in = (node.attr.in_t > 0) ? node.attr.in_t : 1, H_in = node.attr.in_h, W_in = node.attr.in_w;
                auto git = slot_grid_3d_.find(node.in0);
                if (git != slot_grid_3d_.end() && git->second.valid()) {
                    T_in = git->second.t; H_in = git->second.h; W_in = git->second.w;
                }
                const int hw = std::max(1, in_rows / std::max(1, T_in));
                if (H_in <= 0 && W_in <= 0) {
                    H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw)))));
                    W_in = std::max(1, hw / H_in);
                } else if (H_in <= 0) H_in = std::max(1, hw / W_in);
                else if (W_in <= 0) W_in = std::max(1, hw / H_in);
                const int N = std::max(1, in_rows / std::max(1, T_in * H_in * W_in));
                const int groups = std::max(1, node.attr.groups);
                int w_cin = std::max(1, C_in / groups);
                int kT = std::max(1, node.attr.kernel_t), kH = std::max(1, node.attr.kernel_h), kW = std::max(1, node.attr.kernel_w);
                int C_out = sh.out_dim;
                if (w->dims.size() == 5u) {
                    w_cin = static_cast<int>(w->dims[0]); kW = static_cast<int>(w->dims[1]);
                    kH = static_cast<int>(w->dims[2]); kT = static_cast<int>(w->dims[3]); C_out = static_cast<int>(w->dims[4]);
                }
                const int st = std::max(1, node.attr.stride_t), sh_s = std::max(1, node.attr.stride_h), sw = std::max(1, node.attr.stride_w);
                const int dil = std::max(1, node.attr.dilation), pmode = node.attr.pad_mode;
                int pt = std::max(0, node.attr.pad_t), ph = std::max(0, node.attr.pad_h), pw = std::max(0, node.attr.pad_w);
                if (pmode == 2) {
                    if (ph <= 0) ph = ((kH - 1) * dil) / 2;
                    if (pw <= 0) pw = ((kW - 1) * dil) / 2;
                }
                const int pad_t_tot = (pmode == 2 || pmode == 3) ? ((kT - 1) * dil) : (2 * pt);
                const int pad_h_tot = (pmode == 3) ? 1 : (2 * ph);
                const int pad_w_tot = (pmode == 3) ? 1 : (2 * pw);
                const int T_out = std::max(1, (T_in + pad_t_tot - ((kT - 1) * dil + 1)) / st + 1);
                const int H_out = std::max(1, (H_in + pad_h_tot - ((kH - 1) * dil + 1)) / sh_s + 1);
                const int W_out = std::max(1, (W_in + pad_w_tot - ((kW - 1) * dil + 1)) / sw + 1);
                const int M_out = N * T_out * H_out * W_out;
                const int K_tot = kT * kH * kW * C_in;
                const size_t col_elems = static_cast<size_t>(M_out) * static_cast<size_t>(K_tot);
                if (groups == 1 && col_elems <= (64ULL << 20) && ensure_prefill_tmp_buf(col_elems)) {
                    cuda_kernels::im2col_3d_f32_kernel<<<(col_elems + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), d_prefill_tmp_, N, T_in, H_in, W_in, C_in,
                        T_out, H_out, W_out, kT, kH, kW, st, sh_s, sw, dil, pt, ph, pw, pmode);
                    const float alpha = 1.0f, beta = 0.0f;
                    (void)cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                                      C_out, M_out, K_tot, &alpha,
                                      w->d_f32, K_tot, d_prefill_tmp_, K_tot,
                                      &beta, slot_bufs_.at(node.out), C_out);
                    if (b && b->d_f32) {
                        const size_t tot = static_cast<size_t>(M_out) * C_out;
                        cuda_kernels::add_bias_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                            slot_bufs_.at(node.out), b->d_f32, M_out, C_out);
                    }
                } else {
                    const size_t tot = static_cast<size_t>(M_out) * C_out;
                    cuda_kernels::conv3d_direct_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), w->d_f32, b ? b->d_f32 : nullptr, slot_bufs_.at(node.out),
                        N, T_in, H_in, W_in, C_in, T_out, H_out, W_out, C_out,
                        kT, kH, kW, st, sh_s, sw, dil, pt, ph, pw, pmode, groups, w_cin);
                }
                slot_grid_3d_[node.out] = Grid3D{T_out, H_out, W_out};
                invalidate_act(node.out);
                set_r(node.out, M_out);
                return true;
            }
            case OpType::DEPTH_TO_SPACE_3D: {
                const int in_rows = get_r(node.in0);
                const int ut = std::max(1, node.attr.up_t), uh = std::max(1, node.attr.up_h), uw = std::max(1, node.attr.up_w);
                const int drop_t = std::max(0, node.attr.drop_t);
                int T = (node.attr.in_t > 0) ? node.attr.in_t : 1, H = node.attr.in_h, W = node.attr.in_w;
                auto git = slot_grid_3d_.find(node.in0);
                if (git != slot_grid_3d_.end() && git->second.valid()) { T = git->second.t; H = git->second.h; W = git->second.w; }
                const int hw = std::max(1, in_rows / std::max(1, T));
                if (H <= 0 && W <= 0) { H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw))))); W = std::max(1, hw / H); }
                else if (H <= 0) H = std::max(1, hw / W);
                else if (W <= 0) W = std::max(1, hw / H);
                const int N = std::max(1, in_rows / std::max(1, T * H * W));
                const int C_in = sh.in0_dim, C_out = std::max(1, C_in / (ut * uh * uw));
                const int T_out = std::max(1, T * ut - drop_t), H_out = H * uh, W_out = W * uw;
                const size_t tot = static_cast<size_t>(N) * T_out * H_out * W_out * C_out;
                cuda_kernels::depth_to_space_3d_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.out),
                    N, T, H, W, C_in, C_out, ut, uh, uw, drop_t, node.attr.spatial_mode, T_out);
                slot_grid_3d_[node.out] = Grid3D{T_out, H_out, W_out};
                invalidate_act(node.out);
                set_r(node.out, N * T_out * H_out * W_out);
                return true;
            }
            case OpType::CONV_TRANSPOSE_1D: {
                const DeviceWeight* w = find_weight(node.weight);
                if (!w || !w->d_f32) return false;
                const DeviceWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                const int in_rows = get_r(node.in0);
                const int B = (batch_B > 1 && (in_rows % batch_B) == 0) ? batch_B : 1;
                const int L_in = std::max(1, in_rows / B);
                int w_cin = sh.in0_dim, K = 1, C_out = sh.out_dim;
                if (w->dims.size() == 3u) { w_cin = static_cast<int>(w->dims[0]); K = static_cast<int>(w->dims[1]); C_out = static_cast<int>(w->dims[2]); }
                const int st = std::max(1, node.attr.stride), pad = std::max(0, node.attr.padding), dil = std::max(1, node.attr.dilation);
                const int L_out = std::max(1, (L_in - 1) * st - 2 * pad + dil * (K - 1) + 1);
                const size_t tot = static_cast<size_t>(B) * L_out * C_out;
                cuda_kernels::conv_transpose1d_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), w->d_f32, b ? b->d_f32 : nullptr, slot_bufs_.at(node.out),
                    B, L_in, sh.in0_dim, L_out, C_out, K, st, pad, dil, std::max(1, node.attr.groups), w_cin);
                invalidate_act(node.out);
                set_r(node.out, B * L_out);
                return true;
            }
            case OpType::SNAKE_BETA: {
                const DeviceWeight* aw = find_weight(node.weight);
                const DeviceWeight* bw = find_weight(node.bias);
                if (!aw || !aw->d_f32 || !bw || !bw->d_f32) return false;
                const DeviceWeight* ufw = node.aux_weight.empty()  ? nullptr : find_weight(node.aux_weight);
                const DeviceWeight* dfw = node.aux_weight2.empty() ? nullptr : find_weight(node.aux_weight2);
                const int in_rows = get_r(node.in0);
                const int B = (batch_B > 1 && (in_rows % batch_B) == 0) ? batch_B : 1;
                const int L_in = std::max(1, in_rows / B), C = sh.out_dim;
                if (ufw && ufw->d_f32 && dfw && dfw->d_f32) {
                    const int ku = std::max(1, ufw->in_dim * std::max(1, ufw->out_dim));
                    const int kd = std::max(1, dfw->in_dim * std::max(1, dfw->out_dim));
                    const int pad_u = std::max(0, ku / 2 - 1), trim = std::max(0, ku + ku / 4);
                    const int L_up = std::max(1, (L_in + 2 * pad_u - 1) * 2 + ku - 2 * trim);
                    const size_t up_el = static_cast<size_t>(B) * L_up * C;
                    if (!ensure_prefill_tmp_buf(up_el * 2u)) return false;
                    float* d_up  = d_prefill_tmp_;
                    float* d_act = d_prefill_tmp_ + up_el;
                    cuda_kernels::snake_up_down_1d_f32_kernel<<<(up_el + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), ufw->d_f32, d_up, B, L_in, C, L_up, ku, 0, pad_u, trim);
                    cuda_kernels::snake_beta_core_f32_kernel<<<(up_el + 255u) / 256u, 256, 0, stream_>>>(
                        d_up, aw->d_f32, bw->d_f32, d_act, B * L_up, C);
                    const int pl = std::max(0, kd / 2 - 1), pr = std::max(0, kd / 2);
                    const int L_out = std::max(1, (L_up + pl + pr - kd) / 2 + 1);
                    const size_t out_el = static_cast<size_t>(B) * L_out * C;
                    cuda_kernels::snake_up_down_1d_f32_kernel<<<(out_el + 255u) / 256u, 256, 0, stream_>>>(
                        d_act, dfw->d_f32, slot_bufs_.at(node.out), B, L_up, C, L_out, kd, 1, pl, 0);
                    invalidate_act(node.out);
                    set_r(node.out, B * L_out);
                } else {
                    const size_t tot = static_cast<size_t>(in_rows) * C;
                    cuda_kernels::snake_beta_core_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                        slot_bufs_.at(node.in0), aw->d_f32, bw->d_f32, slot_bufs_.at(node.out), in_rows, C);
                    invalidate_act(node.out);
                    set_r(node.out, in_rows);
                }
                return true;
            }
            case OpType::APPLY_ROPE: {
                const int S = get_r(node.in0), D = sh.out_dim;
                const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : ((sh.n_head > 0) ? std::max(1, D / sh.n_head) : D);
                const int H = std::max(1, D / std::max(1, hd));
                const int cos_cols = compiled.slot_feature_dims.at(node.in1);
                const int cos_rows = get_r(node.in1);
                int half = (node.attr.rope_rotary > 0.0f && node.attr.rope_rotary < 1.0f)
                               ? std::max(1, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)) / 2)
                               : ((cos_cols <= hd / 2) ? cos_cols : (((cos_cols % H) == 0 && (cos_cols / H) <= hd / 2) ? (cos_cols / H) : (hd / 2)));
                half = std::min(half, hd / 2);
                const int per_head = (cos_cols == H * half && H > 1) ? 1 : 0;
                const size_t tot = static_cast<size_t>(S) * D;
                cuda_kernels::apply_rope_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), slot_bufs_.at(node.in1), slot_bufs_.at(node.in2), slot_bufs_.at(node.out),
                    S, H, hd, half, cos_cols, per_head, node.attr.rope_interleaved ? 1 : 0, cos_rows);
                invalidate_act(node.out);
                set_r(node.out, S);
                return true;
            }
            case OpType::ADALN_MODULATE: {
                const int S = get_r(node.in0), D = sh.out_dim;
                const float* mp = (!node.in1.empty() && slot_bufs_.count(node.in1)) ? slot_bufs_.at(node.in1) : nullptr;
                const float* ip = (!node.in2.empty() && slot_bufs_.count(node.in2)) ? slot_bufs_.at(node.in2) : nullptr;
                const DeviceWeight* tw = node.weight.empty() ? nullptr : find_weight(node.weight);
                const int mr = mp ? get_r(node.in1) : 0;
                const int mc = mp ? compiled.slot_feature_dims.at(node.in1) : 0;
                const int ir = ip ? get_r(node.in2) : 0;
                const int sr = (tw && D > 0) ? static_cast<int>((static_cast<size_t>(tw->out_dim) * static_cast<size_t>(std::max(1, tw->in_dim))) / static_cast<size_t>(D)) : 0;
                const size_t tot = static_cast<size_t>(S) * D;
                cuda_kernels::adaln_modulate_f32_kernel<<<(tot + 255u) / 256u, 256, 0, stream_>>>(
                    slot_bufs_.at(node.in0), mp, ip, tw ? tw->d_f32 : nullptr, nullptr, slot_bufs_.at(node.out),
                    S, D, mr, mc, ir, std::max(0, node.attr.mod_scale_off), node.attr.mod_shift_off, sr);
                invalidate_act(node.out);
                set_r(node.out, S);
                return true;
            }
            case OpType::RELU:
            case OpType::SILU:
            case OpType::SIGMOID:
            case OpType::GELU:
                invalidate_act(node.out);
                set_r(node.out, L);
                return run_activation_op(node, L, sh.out_dim);
            default:
                return false;
        }
    }

    bool run_activation_op(const OpNode& node, int L, int hint_dim = 0) {
        int dim = hint_dim;
        if (dim <= 0) {
            auto it = slot_dims_cache_.find(node.out);
            if (it != slot_dims_cache_.end() && it->second > 0) dim = it->second;
        }
        if (dim <= 0) dim = cfg_.get_any_or<int>({"n_ff", "n_embd"}, 128);
        const int n = L * dim;
        const int blk = (n + 255) / 256;
        if (node.op == OpType::RELU) {
            cuda_kernels::relu_kernel<<<blk, 256, 0, stream_>>>(slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
        } else if (node.op == OpType::SILU) {
            cuda_kernels::silu_kernel<<<blk, 256, 0, stream_>>>(slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
        } else if (node.op == OpType::SIGMOID) {
            cuda_kernels::sigmoid_kernel<<<blk, 256, 0, stream_>>>(slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
        } else if (node.attr.gelu_tanh) {
            cuda_kernels::gelu_tanh_f32_kernel<<<blk, 256, 0, stream_>>>(slot_bufs_.at(node.in0), slot_bufs_.at(node.out), static_cast<size_t>(n));
        } else {
            cuda_kernels::gelu_kernel<<<blk, 256, 0, stream_>>>(slot_bufs_.at(node.in0), slot_bufs_.at(node.out), n);
        }
        return true;
    }

    void release_caches() {
        for (auto& kv : caches_) kv.second.free_dev();
        caches_.clear();
        slot_cache_map_.clear();
    }

    void release_model() {
        drain_prefill_prefetch_sync();
        destroy_decode_graph();
        release_caches();
        for (auto& kv : rope3d_cache_) kv.second.free_dev();
        rope3d_cache_.clear();
        for (auto& kv : weights_) kv.second.free_dev();
        weights_.clear();
        for (auto& kv : adam_m_) if (kv.second) cudaFree(kv.second);
        for (auto& kv : adam_v_) if (kv.second) cudaFree(kv.second);
        adam_m_.clear();
        adam_v_.clear();
        for (float* p : phys_bufs_) if (p) cudaFree(p);
        phys_bufs_.clear();
        slot_bufs_.clear();
        slot_dims_cache_.clear();
        slot_alloc_L_          = 0;
        slot_alloc_ir_ops_     = 0;
        slot_alloc_slots_      = 0;
        slot_alloc_phys_elems_ = 0;
        if (d_dequant_buf_) { cudaFree(d_dequant_buf_); d_dequant_buf_ = nullptr; max_layer_weight_elems_ = 0; }
        if (d_fp16_buf_)    { cudaFree(d_fp16_buf_);    d_fp16_buf_    = nullptr; d_fp16_buf_elems_ = 0; }
        if (d_fp16_buf2_)   { cudaFree(d_fp16_buf2_);   d_fp16_buf2_   = nullptr; d_fp16_buf2_elems_ = 0; }
        if (d_act_f16_)     { cudaFree(d_act_f16_);     d_act_f16_     = nullptr; d_act_f16_elems_ = 0; }
        if (d_prefill_tmp_) { cudaFree(d_prefill_tmp_); d_prefill_tmp_ = nullptr; d_prefill_tmp_elems_ = 0; }
        if (d_attn_tmp_)    { cudaFree(d_attn_tmp_);    d_attn_tmp_    = nullptr; d_attn_tmp_elems_ = 0; }
        if (d_attn_f16_)    { cudaFree(d_attn_f16_);    d_attn_f16_    = nullptr; d_attn_f16_elems_ = 0; }
        if (d_splitk_buf_)  { cudaFree(d_splitk_buf_);  d_splitk_buf_  = nullptr; d_splitk_elems_ = 0; }
        if (d_gemv_splitk_) { cudaFree(d_gemv_splitk_); d_gemv_splitk_ = nullptr; d_gemv_splitk_elems_ = 0; }
        for (int s = 0; s < 2; ++s) {
            if (ring_backups_[s].d_buf) { cudaFree(ring_backups_[s].d_buf); ring_backups_[s].d_buf = nullptr; }
            ring_backups_[s].cap_elems = 0;
            ring_backups_[s].cache_name.clear();
        }
        prefill_q8_slot_.clear();
        prefill_q8_L_     = 0;
        prefill_q8_has_s_ = false;
        prefill_f16_slot_.clear();
        prefill_mmq_slot_.clear();
        prefill_mmq_L_ = 0;
        prefill_mmq_has_s_ = false;
        prefill_mmq_pack_slot_.clear();
        prefill_mmq_pack_L_ = 0;
        prefill_mmq_pack_K_ = 0;
    }

    void release_all() {
        release_model();
        if (d_prefill_toks_) { cudaFree(d_prefill_toks_); d_prefill_toks_ = nullptr; d_prefill_toks_cap_ = 0; }
        if (d_dec_tok_)      { cudaFree(d_dec_tok_);      d_dec_tok_      = nullptr; }
        if (d_dec_pos_)      { cudaFree(d_dec_pos_);      d_dec_pos_      = nullptr; }
        if (d_dec_out_tok_)  { cudaFree(d_dec_out_tok_);  d_dec_out_tok_  = nullptr; }
        if (d_arg_vals_)     { cudaFree(d_arg_vals_);     d_arg_vals_     = nullptr; }
        if (d_arg_idxs_)     { cudaFree(d_arg_idxs_);     d_arg_idxs_     = nullptr; arg_buf_cap_ = 0; }
        if (d_act_qs_)       { cudaFree(d_act_qs_);       d_act_qs_       = nullptr; }
        if (d_act_d_)        { cudaFree(d_act_d_);        d_act_d_        = nullptr; }
        if (d_act_s_)        { cudaFree(d_act_s_);        d_act_s_        = nullptr; q8_act_cap_ = 0; }
        if (d_mmq_x_q_)      { cudaFree(d_mmq_x_q_);      d_mmq_x_q_      = nullptr; }
        if (d_mmq_x_d_)      { cudaFree(d_mmq_x_d_);      d_mmq_x_d_      = nullptr; }
        if (d_mmq_x_s_)      { cudaFree(d_mmq_x_s_);      d_mmq_x_s_      = nullptr; mmq_act_cap_ = 0; }
        for (int i = 0; i < 2; ++i) {
            if (d_mmq_x_pack_[i]) { cudaFree(d_mmq_x_pack_[i]); d_mmq_x_pack_[i] = nullptr; mmq_pack_cap_u4_[i] = 0; }
        }
        if (d_history_)         { cudaFree(d_history_);         d_history_         = nullptr; d_history_cap_ = 0; }
        if (d_verify_logits_)   { cudaFree(d_verify_logits_);   d_verify_logits_   = nullptr; d_verify_logits_elems_ = 0; }
        if (d_verify_out_toks_) { cudaFree(d_verify_out_toks_); d_verify_out_toks_ = nullptr; d_verify_out_cap_ = 0; }
        if (d_sp_k_cache_)   { cudaFree(d_sp_k_cache_);   d_sp_k_cache_   = nullptr; sp_kv_cap_elems_ = 0; }
        if (d_sp_v_cache_)   { cudaFree(d_sp_v_cache_);   d_sp_v_cache_   = nullptr; }
        if (d_sp_pos_)       { cudaFree(d_sp_pos_);       d_sp_pos_       = nullptr; sp_meta_cap_ = 0; }
        if (d_sp_req_)       { cudaFree(d_sp_req_);       d_sp_req_       = nullptr; }
        if (d_sp_lpos_)      { cudaFree(d_sp_lpos_);      d_sp_lpos_      = nullptr; }
        if (d_sp_slen_)      { cudaFree(d_sp_slen_);      d_sp_slen_      = nullptr; }
        if (d_sp_last_)      { cudaFree(d_sp_last_);      d_sp_last_      = nullptr; }
        if (d_sp_out_t_)     { cudaFree(d_sp_out_t_);     d_sp_out_t_     = nullptr; }
        if (d_sp_logits_)    { cudaFree(d_sp_logits_);    d_sp_logits_    = nullptr; sp_logits_cap_ = 0; }
        if (d_sp_tok_hist_)  { cudaFree(d_sp_tok_hist_);  d_sp_tok_hist_  = nullptr; sp_tok_hist_cap_ = 0; }
        if (d_lt_workspace_) { cudaFree(d_lt_workspace_); d_lt_workspace_ = nullptr; lt_workspace_bytes_ = 0; }
        lt_algo_cache_.clear();
        if (d_act_bf16_)     { cudaFree(d_act_bf16_);     d_act_bf16_     = nullptr; d_act_bf16_elems_ = 0; }
        if (d_attn_bf16_)    { cudaFree(d_attn_bf16_);    d_attn_bf16_    = nullptr; d_attn_bf16_elems_ = 0; }
    }

    // Compile-time dispatch_op completeness methods for all 64 LLMOO_OP_LIST entries
    struct DispatchStubCtx {};
#define LLMOO_CUDA_OP_STUB(NAME) void op_##NAME(const OpNode&, DispatchStubCtx&) {}
    LLMOO_OP_LIST(LLMOO_CUDA_OP_STUB)
#undef LLMOO_CUDA_OP_STUB

private:
    cudaDeviceProp prop_{};
    CudaArchPolicy policy_{};
    char           name_buf_[128] = {};
    cudaStream_t   stream_         = nullptr;
    cudaStream_t   dequant_stream_ = nullptr;
    cudaEvent_t    ev_act_ready_   = nullptr;
    cudaEvent_t    ev_deq_[2]      = {nullptr, nullptr};
    cudaEvent_t    ev_gemm_[2]     = {nullptr, nullptr};
    cublasHandle_t   cublas_         = nullptr;
    cublasLtHandle_t cublas_lt_      = nullptr;
    void*            d_lt_workspace_ = nullptr;
    size_t           lt_workspace_bytes_ = 0;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_algo_cache_;

    ModelConfig cfg_;
    std::unordered_map<std::string, DeviceWeight> weights_;
    std::unordered_map<std::string, float*>       adam_m_;
    std::unordered_map<std::string, float*>       adam_v_;
    int                                           adam_step_ = 0;

    struct Grid3D {
        int t = 0;
        int h = 0;
        int w = 0;
        bool valid() const noexcept { return t > 0 && h > 0 && w > 0; }
    };
    std::unordered_map<std::string, Grid3D>       slot_grid_3d_;

    std::unordered_map<std::string, DeviceCache>  caches_;
    std::vector<float*>                                          phys_bufs_;
    std::unordered_map<std::string, std::pair<std::string, int>> slot_cache_map_;

    std::unordered_map<std::string, float*>       slot_bufs_;
    std::unordered_map<std::string, int>          slot_dims_cache_;
    int                                           slot_alloc_L_          = 0;
    size_t                                        slot_alloc_ir_ops_     = 0;
    size_t                                        slot_alloc_slots_      = 0;
    size_t                                        slot_alloc_phys_elems_ = 0;

    float*   d_dequant_buf_          = nullptr;
    size_t   max_layer_weight_elems_ = 0;
    half*    d_fp16_buf_             = nullptr;
    size_t   d_fp16_buf_elems_       = 0;
    half*    d_fp16_buf2_            = nullptr;
    size_t   d_fp16_buf2_elems_      = 0;
    PrefillPrefetchState pf_{};
    half*    d_act_f16_              = nullptr;
    size_t   d_act_f16_elems_        = 0;
    uint16_t* d_act_bf16_            = nullptr;
    size_t   d_act_bf16_elems_       = 0;
    float*   d_prefill_tmp_          = nullptr;
    size_t   d_prefill_tmp_elems_    = 0;
    float*   d_attn_tmp_             = nullptr;
    size_t   d_attn_tmp_elems_       = 0;
    half*    d_attn_f16_             = nullptr;
    size_t   d_attn_f16_elems_       = 0;
    uint16_t* d_attn_bf16_           = nullptr;
    size_t   d_attn_bf16_elems_      = 0;
    float*   d_splitk_buf_           = nullptr;
    size_t   d_splitk_elems_         = 0;
    float*   d_gemv_splitk_          = nullptr;
    size_t   d_gemv_splitk_elems_    = 0;
    struct RingBackup {
        half*       d_buf      = nullptr;
        size_t      cap_elems  = 0;
        std::string cache_name;
        int         layer      = -1;
        int         split_pos  = 0;
        int         ring_len   = 0;
    };
    RingBackup ring_backups_[2];
    int32_t* d_prefill_toks_         = nullptr;
    int      d_prefill_toks_cap_     = 0;

    int32_t* d_dec_tok_              = nullptr;
    int*     d_dec_pos_              = nullptr;
    int32_t* d_dec_out_tok_          = nullptr;
    int32_t* h_tok_pinned_           = nullptr;
    float*   d_arg_vals_             = nullptr;
    int32_t* d_arg_idxs_             = nullptr;
    int      arg_buf_cap_            = 0;
    int8_t*  d_act_qs_               = nullptr;
    float*   d_act_d_                = nullptr;
    float*   d_act_s_                = nullptr;
    int         q8_act_cap_          = 0;
    int8_t*  d_mmq_x_q_              = nullptr;
    half*    d_mmq_x_d_              = nullptr;
    half*    d_mmq_x_s_              = nullptr;
    size_t      mmq_act_cap_         = 0;
    uint4*   d_mmq_x_pack_[2]        = {nullptr, nullptr};
    size_t      mmq_pack_cap_u4_[2]  = {0, 0};
    int         mmq_pack_cur_        = 0;
    std::string prefill_mmq_pack_slot_;
    int         prefill_mmq_pack_L_  = 0;
    int         prefill_mmq_pack_K_  = 0;
    std::string prefill_q8_slot_;
    int         prefill_q8_L_        = 0;
    bool        prefill_q8_has_s_    = false;
    std::string prefill_f16_slot_;
    int         prefill_f16_L_       = 0;
    std::string prefill_mmq_slot_;
    int         prefill_mmq_L_       = 0;
    bool        prefill_mmq_has_s_   = false;
    bool        prefill_allow_fp16_accum_ = false;
    bool        prefill_tight_vram_       = false;
    size_t      workspace_reserve_bytes_  = 0;
    bool        decode_fuse_lmhead_argmax_ = true;
    bool        cublas_warmed_       = false;
    int32_t*    d_history_           = nullptr;
    int         d_history_cap_       = 0;
    float*      d_verify_logits_     = nullptr;
    size_t      d_verify_logits_elems_ = 0;
    int32_t*    d_verify_out_toks_   = nullptr;
    int         d_verify_out_cap_    = 0;

    cudaGraph_t     decode_graph_argmax_      = nullptr;
    cudaGraphExec_t decode_graph_exec_argmax_ = nullptr;
    cudaGraph_t     decode_graph_logits_      = nullptr;
    cudaGraphExec_t decode_graph_exec_logits_ = nullptr;
    size_t          captured_ir_ops_          = 0;
    uint64_t        captured_kc_hash_         = 0;

    // 编译期 Pass 7 kernel_choices 运行时索引
    const OpNode*                                      kc_ops_ptr_ = nullptr;
    uint64_t                                           kc_hash_    = 0;
    std::vector<std::vector<KernelChoice>>             kc_store_;
    std::vector<int>                                   kc_by_op_;
    std::unordered_map<const DeviceWeight*, int>       kc_by_weight_;

    // 同前缀多请求（Hydragen Cascade Batch）私有后缀 KV 与 Packed 元数据缓冲
    half*    d_sp_k_cache_   = nullptr;
    half*    d_sp_v_cache_   = nullptr;
    size_t   sp_kv_cap_elems_ = 0;
    int*     d_sp_pos_       = nullptr;
    int*     d_sp_req_       = nullptr;
    int*     d_sp_lpos_      = nullptr;
    int*     d_sp_slen_      = nullptr;
    int*     d_sp_last_      = nullptr;
    int32_t* d_sp_out_t_     = nullptr;
    int      sp_meta_cap_    = 0;
    float*          d_sp_logits_          = nullptr;
    size_t          sp_logits_cap_        = 0;
    int32_t*        d_sp_tok_hist_        = nullptr;
    size_t          sp_tok_hist_cap_      = 0;
    cudaGraph_t     sp_decode_graph_      = nullptr;
    cudaGraphExec_t sp_decode_graph_exec_ = nullptr;
    int             sp_graph_B_           = 0;
    int             sp_graph_P_           = 0;
    int             sp_graph_S_cap_       = 0;
    size_t          sp_graph_ops_         = 0;

    struct Rope3dCacheKey {
        int L_per_b, T, H, W, d_t, d_h, d_w;
        uint32_t rbase_bits, st_bits, sh_bits, sw_bits;
        const float* freqs_ptr;
        bool operator==(const Rope3dCacheKey& o) const noexcept {
            return L_per_b == o.L_per_b && T == o.T && H == o.H && W == o.W &&
                   d_t == o.d_t && d_h == o.d_h && d_w == o.d_w &&
                   rbase_bits == o.rbase_bits && st_bits == o.st_bits &&
                   sh_bits == o.sh_bits && sw_bits == o.sw_bits &&
                   freqs_ptr == o.freqs_ptr;
        }
    };
    struct Rope3dCacheKeyHash {
        size_t operator()(const Rope3dCacheKey& k) const noexcept {
            size_t h = std::hash<int>{}(k.L_per_b);
            auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
            mix(std::hash<int>{}(k.T)); mix(std::hash<int>{}(k.H)); mix(std::hash<int>{}(k.W));
            mix(std::hash<int>{}(k.d_t)); mix(std::hash<int>{}(k.d_h)); mix(std::hash<int>{}(k.d_w));
            mix(std::hash<uint32_t>{}(k.rbase_bits)); mix(std::hash<uint32_t>{}(k.st_bits));
            mix(std::hash<uint32_t>{}(k.sh_bits)); mix(std::hash<uint32_t>{}(k.sw_bits));
            mix(std::hash<const void*>{}(k.freqs_ptr));
            return h;
        }
    };
    struct Rope3dCacheEntry {
        float* d_cos = nullptr;
        float* d_sin = nullptr;
        void free_dev() {
            if (d_cos) { cudaFree(d_cos); d_cos = nullptr; }
            if (d_sin) { cudaFree(d_sin); d_sin = nullptr; }
        }
    };
    std::unordered_map<Rope3dCacheKey, Rope3dCacheEntry, Rope3dCacheKeyHash> rope3d_cache_;
    std::vector<int> cross_attn_valid_lens_;

    bool                          profiling_enabled_ = false;
    std::vector<OpTelemetryEntry> step_telemetry_;
    std::string                   runtime_schedule_json_;
};

bool cuda_backend_load_parsed_views(Backend&                               backend,
                                    const ModelConfig&                     cfg,
                                    const VocabData&                       vocab,
                                    const llmoo_c_tensor_view_t*           tensors,
                                    size_t                                 n_tensors,
                                    const std::unordered_set<std::string>& allow_set,
                                    ModelConfig&                           out_cfg,
                                    VocabData&                             out_vocab,
                                    TensorShapeMap&                        out_shapes) {
    auto* cb = dynamic_cast<CudaBackend*>(&backend);
    if (!cb) return false;
    return cb->load_parsed_views_impl(cfg, vocab, tensors, n_tensors, allow_set, out_cfg, out_vocab, out_shapes);
}

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<CudaBackend>();
}

} // namespace llmoo
