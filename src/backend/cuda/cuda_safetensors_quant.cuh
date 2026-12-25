// FILE_PATH: src/backend/cuda/cuda_safetensors_quant.cuh
// Dedicated Zero-Inflation Quantized Safetensors CUDA Kernels
// Formats: AffineQ4 (gs=32/64/128), AffineQ8 (gs=32/64/128), FP8 E4M3FN, FP8 E5M2
// Targets: NVIDIA CUDA 12/13, sm_61 (Pascal DP4A) through sm_120 (Blackwell TensorCore)
// Designed for 100% GGUF VRAM & Prefill/Decode efficiency parity and <25-line backend drop-in wiring.
#pragma once

#include "llmoo/backend/safetensors_quant_pack.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llmoo::cuda_st_quant {

using llmoo::st_quant::StQuantDesc;
using llmoo::st_quant::StQuantFormat;

// ============================================================================
// 1. Lightweight GPU Weight View & Hardware Launch Config (Drop-in Backend API)
// ============================================================================
struct CudaStQuantWeight {
    StQuantFormat  format     = StQuantFormat::None;
    const uint8_t* w_u8       = nullptr; // AffineQ4 packed nibbles / FP8 raw bytes
    const int8_t*  w_i8       = nullptr; // AffineQ8 signed int8 (may alias w_u8)
    const half2*   w_sb       = nullptr; // AffineQ4/Q8 per-group half2(sc, bi')
    const half*    w_sc       = nullptr; // FP8 per-tensor/row/block weight_scale_inv
    int            out_dim    = 0;
    int            in_dim     = 0;
    int            group_size = 128;
    int            scale_rows = 1;
    int            scale_cols = 1;
    int            blk_r      = 1;
    int            blk_c      = 1;

    static CudaStQuantWeight from_desc(const StQuantDesc& d, const void* dev_w, const void* dev_sb) noexcept {
        CudaStQuantWeight w;
        w.format     = d.format;
        w.w_u8       = static_cast<const uint8_t*>(dev_w);
        w.w_i8       = static_cast<const int8_t*>(dev_w);
        w.w_sb       = static_cast<const half2*>(dev_sb);
        w.w_sc       = static_cast<const half*>(dev_sb);
        w.out_dim    = d.out_dim;
        w.in_dim     = d.in_dim;
        w.group_size = d.group_size;
        w.scale_rows = d.scale_rows;
        w.scale_cols = d.scale_cols;
        w.blk_r      = d.blk_r;
        w.blk_c      = d.blk_c;
        return w;
    }
};

struct CudaStHwInfo {
    int    cc_major = 6;
    int    cc_minor = 1;
    int    sm_count = 1;
    size_t l2_bytes = 2ULL << 20;

    static CudaStHwInfo from_device_prop(const cudaDeviceProp& prop) noexcept {
        CudaStHwInfo hw;
        hw.cc_major = prop.major;
        hw.cc_minor = prop.minor;
        hw.sm_count = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 1;
        hw.l2_bytes = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (2ULL << 20);
        return hw;
    }
};

// ============================================================================
// 2. Low-Level Device Primitives (sm_61 .. sm_120)
// ============================================================================
__device__ __forceinline__ int st_dp4a_i8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int sum = c;
    const signed char* pa = reinterpret_cast<const signed char*>(&a);
    const signed char* pb = reinterpret_cast<const signed char*>(&b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum += static_cast<int>(pa[i]) * static_cast<int>(pb[i]);
    }
    return sum;
#endif
}

__device__ __forceinline__ float st_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float st_warp_allreduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float st_gelu_tanh(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

__device__ __forceinline__ float st_apply_logit_epilogue(float v, float scale_val, float softcap) {
    v *= scale_val;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    return v;
}

// Convert 4 packed unsigned 4-bit nibbles in bytes [0..15] -> exact signed int8 [-8..+7] with zero inter-byte carry:
//   u in [0..15] -> u + 0x78 in [0x78..0x87] (no carry out of byte!) -> XOR 0x80 -> [0xF8..0x07] = [-8..+7]
__device__ __forceinline__ int st_u4x4_to_s8x4(uint32_t u4) {
    return static_cast<int>((u4 + 0x78787878u) ^ 0x80808080u);
}

__device__ __forceinline__ int st_gs_shift(int group_size) {
    // group_size in {32, 64, 128} -> sub-blocks per group in {1, 2, 4} -> shift in {0, 1, 2}
    return (group_size == 128) ? 2 : ((group_size == 64) ? 1 : 0);
}

// Branchless FP8 -> float2 conversion (0 ULP exact on all 254 finite E4M3FN and all 256 E5M2 values!):
// - E5M2 shares identical 5-bit exponent (bias=15) with FP16 -> pure 1-cycle __byte_perm shift!
// - E4M3FN maps (sign<<8) | ((exp4:mant3)<<7) directly to FP16 = exact value / 256.0 (including ALL subnormals!),
//   then scale 256.0f is folded into the block/row scale once per block (0 extra muls per weight!).
template <bool IS_E5M2>
__device__ __forceinline__ float2 st_fp8x2_lo_to_f2_unscaled(uint32_t q4) {
    if constexpr (IS_E5M2) {
        const uint32_t h2 = __byte_perm(q4, 0u, 0x1404u);
        return __half22float2(*reinterpret_cast<const half2*>(&h2));
    } else {
        const uint32_t p  = __byte_perm(q4, 0u, 0x4140u);
        const uint32_t h2 = ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7);
        return __half22float2(*reinterpret_cast<const half2*>(&h2));
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ float2 st_fp8x2_hi_to_f2_unscaled(uint32_t q4) {
    if constexpr (IS_E5M2) {
        const uint32_t h2 = __byte_perm(q4, 0u, 0x3424u);
        return __half22float2(*reinterpret_cast<const half2*>(&h2));
    } else {
        const uint32_t p  = __byte_perm(q4, 0u, 0x4342u);
        const uint32_t h2 = ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7);
        return __half22float2(*reinterpret_cast<const half2*>(&h2));
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ float st_fp8_scale_factor() {
    return IS_E5M2 ? 1.0f : 256.0f;
}

// Turing (sm_75) & Ampere+ (sm_80..sm_120) INT8 TensorCore MMA primitive
__device__ __forceinline__ void st_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
                 : "=r"(d0), "=r"(d1) : "r"(a0), "r"(b0), "r"(z), "r"(z));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
                 : "=r"(d2), "=r"(d3) : "r"(a1), "r"(b0), "r"(z), "r"(z));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d2), "+r"(d3) : "r"(a3), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = d1 = d2 = d3 = 0;
#endif
}

// ============================================================================
// 3. Decode (L=1) Row Dot-Product Device Primitives (Q8_1 Activation Reuse)
// ============================================================================

// AffineQ4 (gs=32/64/128) x Q8_1:
//   - 128-bit coalesced uint4 nibble load (16B = 32 weights per load, 100% cache-line coalesced!)
//   - s_q = u_q - 8 in [-8..+7] -> 8x __dp4a -> fmaf(dot * x_d[b], sc, bi' * x_s[b])
//   - Loads half2(sc, bi') from L1/const cache once per group_size.
__device__ __forceinline__ float dot_row_st_affine_q4_q8_1(const uint8_t* __restrict__ w_qs,
                                                           const half2* __restrict__ w_sb,
                                                           int row,
                                                           const int8_t* __restrict__ x_qs,
                                                           const float* __restrict__ x_d,
                                                           const float* __restrict__ x_s,
                                                           int in_dim,
                                                           int group_size,
                                                           int lane,
                                                           int blk_beg = 0,
                                                           int blk_end = -1) {
    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;
    const int b_end    = (blk_end < 0 || blk_end > n_blocks) ? n_blocks : blk_end;

    const uint4* w_row_q4 = reinterpret_cast<const uint4*>(
        w_qs + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 16u);
    const half2* w_row_sb = w_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*  x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int b = blk_beg + lane; b < b_end; b += 32) {
        const uint4 q  = __ldg(&w_row_q4[b]);
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];

        int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
        dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
        dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
        dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
        dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
        dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
        dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
        dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);

        const float2 sb = __half22float2(__ldg(&w_row_sb[b >> gs_shift]));
        acc = fmaf(static_cast<float>(dot) * x_d[b], sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), x_s[b], acc));
    }
    return st_warp_reduce_sum(acc);
}

// AffineQ8 (gs=32/64/128) x Q8_1:
//   - 2x LDG.E.128 (int4) per 32-weight block -> 8x __dp4a -> fmaf(dot * x_d[b], sc, bi' * x_s[b])
__device__ __forceinline__ float dot_row_st_affine_q8_q8_1(const int8_t* __restrict__ w_qs,
                                                           const half2* __restrict__ w_sb,
                                                           int row,
                                                           const int8_t* __restrict__ x_qs,
                                                           const float* __restrict__ x_d,
                                                           const float* __restrict__ x_s,
                                                           int in_dim,
                                                           int group_size,
                                                           int lane,
                                                           int blk_beg = 0,
                                                           int blk_end = -1) {
    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;
    const int b_end    = (blk_end < 0 || blk_end > n_blocks) ? n_blocks : blk_end;

    const int4*  w_row_q4 = reinterpret_cast<const int4*>(
        w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half2* w_row_sb = w_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*  x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int b = blk_beg + lane; b < b_end; b += 32) {
        const int  hb = b << 1;
        const int4 w0 = __ldg(&w_row_q4[hb]);
        const int4 w1 = __ldg(&w_row_q4[hb + 1]);
        const int4 x0 = x_q4[hb];
        const int4 x1 = x_q4[hb + 1];

        int dot = st_dp4a_i8(w0.x, x0.x, 0);
        dot     = st_dp4a_i8(w0.y, x0.y, dot);
        dot     = st_dp4a_i8(w0.z, x0.z, dot);
        dot     = st_dp4a_i8(w0.w, x0.w, dot);
        dot     = st_dp4a_i8(w1.x, x1.x, dot);
        dot     = st_dp4a_i8(w1.y, x1.y, dot);
        dot     = st_dp4a_i8(w1.z, x1.z, dot);
        dot     = st_dp4a_i8(w1.w, x1.w, dot);

        const float2 sb = __half22float2(__ldg(&w_row_sb[b >> gs_shift]));
        acc = fmaf(static_cast<float>(dot) * x_d[b], sb.x, fmaf(sb.y, x_s[b], acc));
    }
    return st_warp_reduce_sum(acc);
}

// Helper: dot 16 FP8 bytes (1x uint4) with 16 FP32 activations (4x float4)
template <bool IS_E5M2>
__device__ __forceinline__ float st_fp8_u4_dot16(uint4 q,
                                                 const float4& x0,
                                                 const float4& x1,
                                                 const float4& x2,
                                                 const float4& x3) {
    float s = 0.0f;
    {
        const float2 w0 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q.x);
        const float2 w1 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q.x);
        s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, s))));
    }
    {
        const float2 w0 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q.y);
        const float2 w1 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q.y);
        s = fmaf(w0.x, x1.x, fmaf(w0.y, x1.y, fmaf(w1.x, x1.z, fmaf(w1.y, x1.w, s))));
    }
    {
        const float2 w0 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q.z);
        const float2 w1 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q.z);
        s = fmaf(w0.x, x2.x, fmaf(w0.y, x2.y, fmaf(w1.x, x2.z, fmaf(w1.y, x2.w, s))));
    }
    {
        const float2 w0 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q.w);
        const float2 w1 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q.w);
        s = fmaf(w0.x, x3.x, fmaf(w0.y, x3.y, fmaf(w1.x, x3.z, fmaf(w1.y, x3.w, s))));
    }
    return s;
}

// FP8 (E4M3FN / E5M2) x F32:
//   - LDG.E.128 (uint4 = 16 FP8 weights/load!) + branchless register FP8->float2 conversion
//   - Supports per-tensor, per-row, and 2D block [blk_r, blk_c] weight_scale_inv at full DRAM BW!
template <bool IS_E5M2>
__device__ __forceinline__ float dot_row_st_fp8_f32(const uint8_t* __restrict__ w_fp8,
                                                    const half* __restrict__ w_sc,
                                                    int row,
                                                    const float* __restrict__ x_f32,
                                                    int in_dim,
                                                    int scale_rows,
                                                    int scale_cols,
                                                    int blk_r,
                                                    int blk_c,
                                                    int lane,
                                                    int vec_beg = 0,
                                                    int vec_end = -1) {
    const int n_vec = in_dim >> 4; // 16 weights per uint4
    const int v_end = (vec_end < 0 || vec_end > n_vec) ? n_vec : vec_end;
    const uint4*  w_row_u4 = reinterpret_cast<const uint4*>(
        w_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const float4* x_f4     = reinterpret_cast<const float4*>(x_f32);
    const int     sr       = (scale_rows <= 1) ? 0 : min(scale_rows - 1, row / max(1, blk_r));
    const half*   sc_row   = w_sc + static_cast<size_t>(sr) * static_cast<size_t>(max(1, scale_cols));
    const float   k_fac    = st_fp8_scale_factor<IS_E5M2>();

    float acc = 0.0f;
    if (scale_cols <= 1) {
        // Per-tensor or per-row scale: multiply ONCE after warp reduction!
        for (int v = vec_beg + lane; v < v_end; v += 32) {
            const uint4 q = __ldg(&w_row_u4[v]);
            const int   xb = v << 2;
            acc += st_fp8_u4_dot16<IS_E5M2>(q, x_f4[xb], x_f4[xb + 1], x_f4[xb + 2], x_f4[xb + 3]);
        }
        acc = st_warp_reduce_sum(acc);
        return acc * (__half2float(__ldg(&sc_row[0])) * k_fac);
    } else if ((blk_c & 15) == 0 && blk_c > 0) {
        // Block-wise scale (e.g. [128, 128] or [64, 64] or [32, 32]): entire uint4 shares 1 scale!
        const int blk_v = blk_c >> 4;
        if ((blk_v & (blk_v - 1)) == 0) {
            const int sh = __ffs(blk_v) - 1;
            for (int v = vec_beg + lane; v < v_end; v += 32) {
                const uint4 q    = __ldg(&w_row_u4[v]);
                const int   xb   = v << 2;
                const float sub  = st_fp8_u4_dot16<IS_E5M2>(q, x_f4[xb], x_f4[xb + 1], x_f4[xb + 2], x_f4[xb + 3]);
                const int   sc_i = min(scale_cols - 1, v >> sh);
                acc = fmaf(sub, __half2float(__ldg(&sc_row[sc_i])), acc);
            }
        } else {
            for (int v = vec_beg + lane; v < v_end; v += 32) {
                const uint4 q    = __ldg(&w_row_u4[v]);
                const int   xb   = v << 2;
                const float sub  = st_fp8_u4_dot16<IS_E5M2>(q, x_f4[xb], x_f4[xb + 1], x_f4[xb + 2], x_f4[xb + 3]);
                const int   sc_i = min(scale_cols - 1, v / blk_v);
                acc = fmaf(sub, __half2float(__ldg(&sc_row[sc_i])), acc);
            }
        }
        return st_warp_reduce_sum(acc) * k_fac;
    } else {
        // General arbitrary blk_c fallback
        const uint8_t* w_row = w_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
        const int c_beg = vec_beg << 4;
        const int c_end = min(in_dim, v_end << 4);
        for (int c = c_beg + lane * 2; c < c_end; c += 64) {
            const uint32_t pair = static_cast<uint32_t>(w_row[c]) | (static_cast<uint32_t>(w_row[c + 1]) << 8);
            const float2   wv   = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(pair);
            const float    s0   = __half2float(__ldg(&sc_row[min(scale_cols - 1, c / max(1, blk_c))]));
            const float    s1   = __half2float(__ldg(&sc_row[min(scale_cols - 1, (c + 1) / max(1, blk_c))]));
            acc = fmaf(wv.x * s0, x_f32[c], fmaf(wv.y * s1, x_f32[c + 1], acc));
        }
        return st_warp_reduce_sum(acc) * k_fac;
    }
}

// ============================================================================
// 4. Decode (L=1) Full Kernel Suite: GEMV (+NR2), Split-K, FusedQKV, FusedGateUp,
//    FusedLMHeadArgmax, and Quantized Embedding Lookup
// ============================================================================

// --- 4a. Single-Matrix GEMV (with optional bias + residual) ---
__global__ void gemv_st_affine_q4_kernel(const uint8_t* __restrict__ w_qs,
                                         const half2* __restrict__ w_sb,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ residual,
                                         const int8_t* __restrict__ x_qs,
                                         const float* __restrict__ x_d,
                                         const float* __restrict__ x_s,
                                         float* __restrict__ y,
                                         int out_dim,
                                         int in_dim,
                                         int group_size) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    float acc = dot_row_st_affine_q4_q8_1(w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane);
    if (lane == 0) {
        if (bias)     acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// 2-row-per-warp AffineQ4 GEMV (reuses x_qs/x_d/x_s in registers across 2 rows -> halves activation BW!)
__global__ void gemv_st_affine_q4_nr2_kernel(const uint8_t* __restrict__ w_qs,
                                             const half2* __restrict__ w_sb,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ residual,
                                             const int8_t* __restrict__ x_qs,
                                             const float* __restrict__ x_d,
                                             const float* __restrict__ x_s,
                                             float* __restrict__ y,
                                             int out_dim,
                                             int in_dim,
                                             int group_size) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0   = (blockIdx.x * (blockDim.x >> 5) + wid) * 2;
    if (r0 >= out_dim) return;
    const int  r1     = r0 + 1;
    const bool has_r1 = (r1 < out_dim);

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const uint4* w0_q4 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r0) * static_cast<size_t>(n_blocks) * 16u);
    const half2* w0_sb = w_sb + static_cast<size_t>(r0) * static_cast<size_t>(n_groups);
    const uint4* w1_q4 = has_r1 ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r1) * static_cast<size_t>(n_blocks) * 16u) : w0_q4;
    const half2* w1_sb = has_r1 ? (w_sb + static_cast<size_t>(r1) * static_cast<size_t>(n_groups)) : w0_sb;
    const int4*  x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[b];
        const float xs = x_s[b];
        const int   g  = b >> gs_shift;

        {
            const uint4 q = __ldg(&w0_q4[b]);
            int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
            dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);
            const float2 sb = __half22float2(__ldg(&w0_sb[g]));
            acc0 = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), xs, acc0));
        }
        if (has_r1) {
            const uint4 q = __ldg(&w1_q4[b]);
            int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
            dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);
            const float2 sb = __half22float2(__ldg(&w1_sb[g]));
            acc1 = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), xs, acc1));
        }
    }
    acc0 = st_warp_reduce_sum(acc0);
    acc1 = st_warp_reduce_sum(acc1);
    if (lane == 0) {
        if (bias)     acc0 += bias[r0];
        if (residual) acc0 += residual[r0];
        y[r0] = acc0;
        if (has_r1) {
            if (bias)     acc1 += bias[r1];
            if (residual) acc1 += residual[r1];
            y[r1] = acc1;
        }
    }
}

__global__ void gemv_st_affine_q8_kernel(const int8_t* __restrict__ w_qs,
                                         const half2* __restrict__ w_sb,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ residual,
                                         const int8_t* __restrict__ x_qs,
                                         const float* __restrict__ x_d,
                                         const float* __restrict__ x_s,
                                         float* __restrict__ y,
                                         int out_dim,
                                         int in_dim,
                                         int group_size) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    float acc = dot_row_st_affine_q8_q8_1(w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane);
    if (lane == 0) {
        if (bias)     acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

__global__ void gemv_st_affine_q8_nr2_kernel(const int8_t* __restrict__ w_qs,
                                             const half2* __restrict__ w_sb,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ residual,
                                             const int8_t* __restrict__ x_qs,
                                             const float* __restrict__ x_d,
                                             const float* __restrict__ x_s,
                                             float* __restrict__ y,
                                             int out_dim,
                                             int in_dim,
                                             int group_size) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0   = (blockIdx.x * (blockDim.x >> 5) + wid) * 2;
    if (r0 >= out_dim) return;
    const int  r1     = r0 + 1;
    const bool has_r1 = (r1 < out_dim);

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const int4*  w0_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r0) * static_cast<size_t>(in_dim));
    const half2* w0_sb = w_sb + static_cast<size_t>(r0) * static_cast<size_t>(n_groups);
    const int4*  w1_q4 = has_r1 ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r1) * static_cast<size_t>(in_dim)) : w0_q4;
    const half2* w1_sb = has_r1 ? (w_sb + static_cast<size_t>(r1) * static_cast<size_t>(n_groups)) : w0_sb;
    const int4*  x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[b];
        const float xs = x_s[b];
        const int   g  = b >> gs_shift;

        {
            const int4 wa0 = __ldg(&w0_q4[hb]);
            const int4 wa1 = __ldg(&w0_q4[hb + 1]);
            int dot = st_dp4a_i8(wa0.x, x0.x, 0);
            dot     = st_dp4a_i8(wa0.y, x0.y, dot);
            dot     = st_dp4a_i8(wa0.z, x0.z, dot);
            dot     = st_dp4a_i8(wa0.w, x0.w, dot);
            dot     = st_dp4a_i8(wa1.x, x1.x, dot);
            dot     = st_dp4a_i8(wa1.y, x1.y, dot);
            dot     = st_dp4a_i8(wa1.z, x1.z, dot);
            dot     = st_dp4a_i8(wa1.w, x1.w, dot);
            const float2 sb = __half22float2(__ldg(&w0_sb[g]));
            acc0 = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(sb.y, xs, acc0));
        }
        if (has_r1) {
            const int4 wb0 = __ldg(&w1_q4[hb]);
            const int4 wb1 = __ldg(&w1_q4[hb + 1]);
            int dot = st_dp4a_i8(wb0.x, x0.x, 0);
            dot     = st_dp4a_i8(wb0.y, x0.y, dot);
            dot     = st_dp4a_i8(wb0.z, x0.z, dot);
            dot     = st_dp4a_i8(wb0.w, x0.w, dot);
            dot     = st_dp4a_i8(wb1.x, x1.x, dot);
            dot     = st_dp4a_i8(wb1.y, x1.y, dot);
            dot     = st_dp4a_i8(wb1.z, x1.z, dot);
            dot     = st_dp4a_i8(wb1.w, x1.w, dot);
            const float2 sb = __half22float2(__ldg(&w1_sb[g]));
            acc1 = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(sb.y, xs, acc1));
        }
    }
    acc0 = st_warp_reduce_sum(acc0);
    acc1 = st_warp_reduce_sum(acc1);
    if (lane == 0) {
        if (bias)     acc0 += bias[r0];
        if (residual) acc0 += residual[r0];
        y[r0] = acc0;
        if (has_r1) {
            if (bias)     acc1 += bias[r1];
            if (residual) acc1 += residual[r1];
            y[r1] = acc1;
        }
    }
}

template <bool IS_E5M2>
__global__ void gemv_st_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                   const half* __restrict__ w_sc,
                                   const float* __restrict__ bias,
                                   const float* __restrict__ residual,
                                   const float* __restrict__ x_f32,
                                   float* __restrict__ y,
                                   int out_dim,
                                   int in_dim,
                                   int scale_rows,
                                   int scale_cols,
                                   int blk_r,
                                   int blk_c) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    float acc = dot_row_st_fp8_f32<IS_E5M2>(
        w_fp8, w_sc, row, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
    if (lane == 0) {
        if (bias)     acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// 2-row-per-warp FP8 GEMV: reuses 4x float4 FP32 activations in registers across 2 output rows!
template <bool IS_E5M2>
__global__ void gemv_st_fp8_nr2_kernel(const uint8_t* __restrict__ w_fp8,
                                       const half* __restrict__ w_sc,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ residual,
                                       const float* __restrict__ x_f32,
                                       float* __restrict__ y,
                                       int out_dim,
                                       int in_dim,
                                       int scale_rows,
                                       int scale_cols,
                                       int blk_r,
                                       int blk_c) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0   = (blockIdx.x * (blockDim.x >> 5) + wid) * 2;
    if (r0 >= out_dim) return;
    const int  r1     = r0 + 1;
    const bool has_r1 = (r1 < out_dim);

    const int n_vec = in_dim >> 4;
    const uint4*  w0_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r0) * static_cast<size_t>(in_dim));
    const uint4*  w1_u4 = has_r1 ? reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r1) * static_cast<size_t>(in_dim)) : w0_u4;
    const float4* x_f4  = reinterpret_cast<const float4*>(x_f32);

    const int   sr0   = (scale_rows <= 1) ? 0 : min(scale_rows - 1, r0 / max(1, blk_r));
    const int   sr1   = (scale_rows <= 1) ? 0 : min(scale_rows - 1, (has_r1 ? r1 : r0) / max(1, blk_r));
    const half* sc0   = w_sc + static_cast<size_t>(sr0) * static_cast<size_t>(max(1, scale_cols));
    const half* sc1   = w_sc + static_cast<size_t>(sr1) * static_cast<size_t>(max(1, scale_cols));
    const float k_fac = st_fp8_scale_factor<IS_E5M2>();

    float acc0 = 0.0f, acc1 = 0.0f;
    if (scale_cols <= 1) {
        for (int v = lane; v < n_vec; v += 32) {
            const int xb = v << 2;
            const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
            acc0 += st_fp8_u4_dot16<IS_E5M2>(__ldg(&w0_u4[v]), x0, x1, x2, x3);
            if (has_r1) acc1 += st_fp8_u4_dot16<IS_E5M2>(__ldg(&w1_u4[v]), x0, x1, x2, x3);
        }
        acc0 = st_warp_reduce_sum(acc0) * (__half2float(__ldg(&sc0[0])) * k_fac);
        acc1 = st_warp_reduce_sum(acc1) * (__half2float(__ldg(&sc1[0])) * k_fac);
    } else if ((blk_c & 15) == 0 && blk_c > 0) {
        const int blk_v = blk_c >> 4;
        if ((blk_v & (blk_v - 1)) == 0) {
            const int sh = __ffs(blk_v) - 1;
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v >> sh);
                acc0 = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&w0_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&sc0[sc_i])), acc0);
                if (has_r1) {
                    acc1 = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&w1_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&sc1[sc_i])), acc1);
                }
            }
        } else {
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v / blk_v);
                acc0 = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&w0_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&sc0[sc_i])), acc0);
                if (has_r1) {
                    acc1 = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&w1_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&sc1[sc_i])), acc1);
                }
            }
        }
        acc0 = st_warp_reduce_sum(acc0) * k_fac;
        acc1 = st_warp_reduce_sum(acc1) * k_fac;
    } else {
        acc0 = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, r0, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
        if (has_r1) acc1 = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, r1, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
    }
    if (lane == 0) {
        if (bias)     acc0 += bias[r0];
        if (residual) acc0 += residual[r0];
        y[r0] = acc0;
        if (has_r1) {
            if (bias)     acc1 += bias[r1];
            if (residual) acc1 += residual[r1];
            y[r1] = acc1;
        }
    }
}

// --- 4b. Deterministic Split-K GEMV Part + Reduce Kernels ---
__global__ void gemv_st_affine_q4_splitk_part_kernel(const uint8_t* __restrict__ w_qs,
                                                     const half2* __restrict__ w_sb,
                                                     const int8_t* __restrict__ x_qs,
                                                     const float* __restrict__ x_d,
                                                     const float* __restrict__ x_s,
                                                     float* __restrict__ part_out,
                                                     int out_dim,
                                                     int in_dim,
                                                     int group_size,
                                                     int split_k) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk   = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    const int n_blocks = in_dim >> 5;
    const int chunk    = (n_blocks + split_k - 1) / split_k;
    const int b_beg    = sk * chunk;
    const int b_end    = min(n_blocks, b_beg + chunk);
    const float acc    = dot_row_st_affine_q4_q8_1(
        w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane, b_beg, b_end);
    if (lane == 0) {
        part_out[static_cast<size_t>(sk) * static_cast<size_t>(out_dim) + row] = acc;
    }
}

__global__ void gemv_st_affine_q8_splitk_part_kernel(const int8_t* __restrict__ w_qs,
                                                     const half2* __restrict__ w_sb,
                                                     const int8_t* __restrict__ x_qs,
                                                     const float* __restrict__ x_d,
                                                     const float* __restrict__ x_s,
                                                     float* __restrict__ part_out,
                                                     int out_dim,
                                                     int in_dim,
                                                     int group_size,
                                                     int split_k) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk   = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    const int n_blocks = in_dim >> 5;
    const int chunk    = (n_blocks + split_k - 1) / split_k;
    const int b_beg    = sk * chunk;
    const int b_end    = min(n_blocks, b_beg + chunk);
    const float acc    = dot_row_st_affine_q8_q8_1(
        w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane, b_beg, b_end);
    if (lane == 0) {
        part_out[static_cast<size_t>(sk) * static_cast<size_t>(out_dim) + row] = acc;
    }
}

template <bool IS_E5M2>
__global__ void gemv_st_fp8_splitk_part_kernel(const uint8_t* __restrict__ w_fp8,
                                               const half* __restrict__ w_sc,
                                               const float* __restrict__ x_f32,
                                               float* __restrict__ part_out,
                                               int out_dim,
                                               int in_dim,
                                               int scale_rows,
                                               int scale_cols,
                                               int blk_r,
                                               int blk_c,
                                               int split_k) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk   = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    const int n_vec = in_dim >> 4;
    const int chunk = (n_vec + split_k - 1) / split_k;
    const int v_beg = sk * chunk;
    const int v_end = min(n_vec, v_beg + chunk);
    const float acc = dot_row_st_fp8_f32<IS_E5M2>(
        w_fp8, w_sc, row, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane, v_beg, v_end);
    if (lane == 0) {
        part_out[static_cast<size_t>(sk) * static_cast<size_t>(out_dim) + row] = acc;
    }
}

__global__ void gemv_st_splitk_reduce_kernel(const float* __restrict__ part_out,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ residual,
                                             float* __restrict__ y,
                                             int out_dim,
                                             int split_k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_dim) return;
    float acc = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        acc += part_out[static_cast<size_t>(sk) * static_cast<size_t>(out_dim) + row];
    }
    if (bias)     acc += bias[row];
    if (residual) acc += residual[row];
    y[row] = acc;
}

// --- 4c. Fused QKV Kernels (single launch, shared activation, 0 warp divergence) ---
__global__ void fused_qkv_st_affine_q4_kernel(
    const uint8_t* __restrict__ wq_qs, const half2* __restrict__ wq_sb, const float* __restrict__ bq, int q_out,
    const uint8_t* __restrict__ wk_qs, const half2* __restrict__ wk_sb, const float* __restrict__ bk, int k_out,
    const uint8_t* __restrict__ wv_qs, const half2* __restrict__ wv_sb, const float* __restrict__ bv, int v_out,
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim, int group_size) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g_row >= q_out + k_out + v_out) return;

    const uint8_t* w_qs;
    const half2*   w_sb;
    const float*   bias;
    float*         out;
    int            row;
    if (g_row < q_out) {
        w_qs = wq_qs; w_sb = wq_sb; bias = bq; out = yq; row = g_row;
    } else if (g_row < q_out + k_out) {
        w_qs = wk_qs; w_sb = wk_sb; bias = bk; out = yk; row = g_row - q_out;
    } else {
        w_qs = wv_qs; w_sb = wv_sb; bias = bv; out = yv; row = g_row - q_out - k_out;
    }
    const float acc = dot_row_st_affine_q4_q8_1(w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane);
    if (lane == 0) out[row] = bias ? (acc + bias[row]) : acc;
}

__global__ void fused_qkv_st_affine_q8_kernel(
    const int8_t* __restrict__ wq_qs, const half2* __restrict__ wq_sb, const float* __restrict__ bq, int q_out,
    const int8_t* __restrict__ wk_qs, const half2* __restrict__ wk_sb, const float* __restrict__ bk, int k_out,
    const int8_t* __restrict__ wv_qs, const half2* __restrict__ wv_sb, const float* __restrict__ bv, int v_out,
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim, int group_size) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g_row >= q_out + k_out + v_out) return;

    const int8_t* w_qs;
    const half2*  w_sb;
    const float*  bias;
    float*        out;
    int           row;
    if (g_row < q_out) {
        w_qs = wq_qs; w_sb = wq_sb; bias = bq; out = yq; row = g_row;
    } else if (g_row < q_out + k_out) {
        w_qs = wk_qs; w_sb = wk_sb; bias = bk; out = yk; row = g_row - q_out;
    } else {
        w_qs = wv_qs; w_sb = wv_sb; bias = bv; out = yv; row = g_row - q_out - k_out;
    }
    const float acc = dot_row_st_affine_q8_q8_1(w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane);
    if (lane == 0) out[row] = bias ? (acc + bias[row]) : acc;
}

template <bool IS_E5M2>
__global__ void fused_qkv_st_fp8_kernel(
    const uint8_t* __restrict__ wq_fp8, const half* __restrict__ wq_sc, const float* __restrict__ bq, int q_out, int q_sr, int q_sc_c, int q_br, int q_bc,
    const uint8_t* __restrict__ wk_fp8, const half* __restrict__ wk_sc, const float* __restrict__ bk, int k_out, int k_sr, int k_sc_c, int k_br, int k_bc,
    const uint8_t* __restrict__ wv_fp8, const half* __restrict__ wv_sc, const float* __restrict__ bv, int v_out, int v_sr, int v_sc_c, int v_br, int v_bc,
    const float* __restrict__ x_f32,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g_row >= q_out + k_out + v_out) return;

    const uint8_t* w_fp8;
    const half*    w_sc;
    const float*   bias;
    float*         out;
    int row, sr, sc_c, br, bc;
    if (g_row < q_out) {
        w_fp8 = wq_fp8; w_sc = wq_sc; bias = bq; out = yq; row = g_row;
        sr = q_sr; sc_c = q_sc_c; br = q_br; bc = q_bc;
    } else if (g_row < q_out + k_out) {
        w_fp8 = wk_fp8; w_sc = wk_sc; bias = bk; out = yk; row = g_row - q_out;
        sr = k_sr; sc_c = k_sc_c; br = k_br; bc = k_bc;
    } else {
        w_fp8 = wv_fp8; w_sc = wv_sc; bias = bv; out = yv; row = g_row - q_out - k_out;
        sr = v_sr; sc_c = v_sc_c; br = v_br; bc = v_bc;
    }
    const float acc = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, row, x_f32, in_dim, sr, sc_c, br, bc, lane);
    if (lane == 0) out[row] = bias ? (acc + bias[row]) : acc;
}

// --- 4d. Fused Gate+Up + SwiGLU/GeGLU Kernels (2x activation reuse in registers!) ---
template <bool IS_GEGLU>
__global__ void fused_gate_up_st_affine_q4_kernel(const uint8_t* __restrict__ wg_qs,
                                                  const half2* __restrict__ wg_sb,
                                                  const float* __restrict__ bg,
                                                  const uint8_t* __restrict__ wu_qs,
                                                  const half2* __restrict__ wu_sb,
                                                  const float* __restrict__ bu,
                                                  const int8_t* __restrict__ x_qs,
                                                  const float* __restrict__ x_d,
                                                  const float* __restrict__ x_s,
                                                  float* __restrict__ y,
                                                  int out_dim,
                                                  int in_dim,
                                                  int group_size) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const uint4* rg_q4 = reinterpret_cast<const uint4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 16u);
    const half2* rg_sb = wg_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const uint4* ru_q4 = reinterpret_cast<const uint4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 16u);
    const half2* ru_sb = wu_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*  x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[b];
        const float xs = x_s[b];
        const int   g  = b >> gs_shift;

        {
            const uint4 q = __ldg(&rg_q4[b]);
            int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
            dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);
            const float2 sb = __half22float2(__ldg(&rg_sb[g]));
            acc_g = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), xs, acc_g));
        }
        {
            const uint4 q = __ldg(&ru_q4[b]);
            int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
            dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);
            const float2 sb = __half22float2(__ldg(&ru_sb[g]));
            acc_u = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), xs, acc_u));
        }
    }
    acc_g = st_warp_reduce_sum(acc_g);
    acc_u = st_warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? st_gelu_tanh(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

template <bool IS_GEGLU>
__global__ void fused_gate_up_st_affine_q8_kernel(const int8_t* __restrict__ wg_qs,
                                                  const half2* __restrict__ wg_sb,
                                                  const float* __restrict__ bg,
                                                  const int8_t* __restrict__ wu_qs,
                                                  const half2* __restrict__ wu_sb,
                                                  const float* __restrict__ bu,
                                                  const int8_t* __restrict__ x_qs,
                                                  const float* __restrict__ x_d,
                                                  const float* __restrict__ x_s,
                                                  float* __restrict__ y,
                                                  int out_dim,
                                                  int in_dim,
                                                  int group_size) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const int4*  rg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half2* rg_sb = wg_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*  ru_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half2* ru_sb = wu_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*  x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[b];
        const float xs = x_s[b];
        const int   g  = b >> gs_shift;

        {
            const int4 w0 = __ldg(&rg_q4[hb]);
            const int4 w1 = __ldg(&rg_q4[hb + 1]);
            int dot = st_dp4a_i8(w0.x, x0.x, 0); dot = st_dp4a_i8(w0.y, x0.y, dot);
            dot     = st_dp4a_i8(w0.z, x0.z, dot); dot = st_dp4a_i8(w0.w, x0.w, dot);
            dot     = st_dp4a_i8(w1.x, x1.x, dot); dot = st_dp4a_i8(w1.y, x1.y, dot);
            dot     = st_dp4a_i8(w1.z, x1.z, dot); dot = st_dp4a_i8(w1.w, x1.w, dot);
            const float2 sb = __half22float2(__ldg(&rg_sb[g]));
            acc_g = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(sb.y, xs, acc_g));
        }
        {
            const int4 w0 = __ldg(&ru_q4[hb]);
            const int4 w1 = __ldg(&ru_q4[hb + 1]);
            int dot = st_dp4a_i8(w0.x, x0.x, 0); dot = st_dp4a_i8(w0.y, x0.y, dot);
            dot     = st_dp4a_i8(w0.z, x0.z, dot); dot = st_dp4a_i8(w0.w, x0.w, dot);
            dot     = st_dp4a_i8(w1.x, x1.x, dot); dot = st_dp4a_i8(w1.y, x1.y, dot);
            dot     = st_dp4a_i8(w1.z, x1.z, dot); dot = st_dp4a_i8(w1.w, x1.w, dot);
            const float2 sb = __half22float2(__ldg(&ru_sb[g]));
            acc_u = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(sb.y, xs, acc_u));
        }
    }
    acc_g = st_warp_reduce_sum(acc_g);
    acc_u = st_warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? st_gelu_tanh(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

template <bool IS_E5M2, bool IS_GEGLU>
__global__ void fused_gate_up_st_fp8_kernel(const uint8_t* __restrict__ wg_fp8,
                                            const half* __restrict__ wg_sc,
                                            const float* __restrict__ bg,
                                            const uint8_t* __restrict__ wu_fp8,
                                            const half* __restrict__ wu_sc,
                                            const float* __restrict__ bu,
                                            const float* __restrict__ x_f32,
                                            float* __restrict__ y,
                                            int out_dim,
                                            int in_dim,
                                            int scale_rows,
                                            int scale_cols,
                                            int blk_r,
                                            int blk_c) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_vec = in_dim >> 4;
    const uint4*  rg_u4 = reinterpret_cast<const uint4*>(wg_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const uint4*  ru_u4 = reinterpret_cast<const uint4*>(wu_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const float4* x_f4  = reinterpret_cast<const float4*>(x_f32);
    const int     sr    = (scale_rows <= 1) ? 0 : min(scale_rows - 1, row / max(1, blk_r));
    const half*   scg   = wg_sc + static_cast<size_t>(sr) * static_cast<size_t>(max(1, scale_cols));
    const half*   scu   = wu_sc + static_cast<size_t>(sr) * static_cast<size_t>(max(1, scale_cols));
    const float   k_fac = st_fp8_scale_factor<IS_E5M2>();

    float acc_g = 0.0f, acc_u = 0.0f;
    if (scale_cols <= 1) {
        for (int v = lane; v < n_vec; v += 32) {
            const int xb = v << 2;
            const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
            acc_g += st_fp8_u4_dot16<IS_E5M2>(__ldg(&rg_u4[v]), x0, x1, x2, x3);
            acc_u += st_fp8_u4_dot16<IS_E5M2>(__ldg(&ru_u4[v]), x0, x1, x2, x3);
        }
        acc_g = st_warp_reduce_sum(acc_g) * (__half2float(__ldg(&scg[0])) * k_fac);
        acc_u = st_warp_reduce_sum(acc_u) * (__half2float(__ldg(&scu[0])) * k_fac);
    } else if ((blk_c & 15) == 0 && blk_c > 0) {
        const int blk_v = blk_c >> 4;
        if ((blk_v & (blk_v - 1)) == 0) {
            const int sh = __ffs(blk_v) - 1;
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v >> sh);
                acc_g = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&rg_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&scg[sc_i])), acc_g);
                acc_u = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&ru_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&scu[sc_i])), acc_u);
            }
        } else {
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v / blk_v);
                acc_g = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&rg_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&scg[sc_i])), acc_g);
                acc_u = fmaf(st_fp8_u4_dot16<IS_E5M2>(__ldg(&ru_u4[v]), x0, x1, x2, x3), __half2float(__ldg(&scu[sc_i])), acc_u);
            }
        }
        acc_g = st_warp_reduce_sum(acc_g) * k_fac;
        acc_u = st_warp_reduce_sum(acc_u) * k_fac;
    } else {
        acc_g = dot_row_st_fp8_f32<IS_E5M2>(wg_fp8, wg_sc, row, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
        acc_u = dot_row_st_fp8_f32<IS_E5M2>(wu_fp8, wu_sc, row, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
    }
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? st_gelu_tanh(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

// --- 4e. Fused LMHead + Scale + Logit Softcap + Stage-1/Stage-2 Argmax ---
__global__ void fused_lmhead_argmax_st_affine_q4_kernel(const uint8_t* __restrict__ w_qs,
                                                        const half2* __restrict__ w_sb,
                                                        const float* __restrict__ bias,
                                                        const int8_t* __restrict__ x_qs,
                                                        const float* __restrict__ x_d,
                                                        const float* __restrict__ x_s,
                                                        int out_dim,
                                                        int in_dim,
                                                        int group_size,
                                                        const float* __restrict__ w_scale_ptr,
                                                        float scale_factor,
                                                        float softcap,
                                                        float* __restrict__ block_vals,
                                                        int32_t* __restrict__ block_idxs,
                                                        bool use_smem_x = false) {
    extern __shared__ char sm_raw[];
    const int8_t* xq_use = x_qs;
    const float*  xd_use = x_d;
    const float*  xs_use = x_s;
    if (use_smem_x) {
        const int n_i32 = in_dim >> 2;
        const int n_blk = in_dim >> 5;
        int*   sm_xq = reinterpret_cast<int*>(sm_raw);
        float* sm_xd = reinterpret_cast<float*>(sm_xq + n_i32);
        float* sm_xs = sm_xd + n_blk;
        const int* xq_i32 = reinterpret_cast<const int*>(x_qs);
        for (int i = threadIdx.x; i < n_i32; i += blockDim.x) sm_xq[i] = xq_i32[i];
        for (int i = threadIdx.x; i < n_blk; i += blockDim.x) sm_xd[i] = x_d[i];
        for (int i = threadIdx.x; i < n_blk; i += blockDim.x) sm_xs[i] = x_s[i];
        __syncthreads();
        xq_use = reinterpret_cast<const int8_t*>(sm_xq);
        xd_use = sm_xd;
        xs_use = sm_xs;
    }

    const int   n_warps = blockDim.x >> 5;
    const int   wid     = threadIdx.x >> 5;
    const int   lane    = threadIdx.x & 31;
    const int   stride  = gridDim.x * n_warps;
    const float sc      = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool  hoist   = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_warps + wid; row < out_dim; row += stride) {
        float acc = dot_row_st_affine_q4_q8_1(w_qs, w_sb, row, xq_use, xd_use, xs_use, in_dim, group_size, lane);
        if (lane == 0) {
            if (bias) acc += bias[row];
            if (!hoist) acc = st_apply_logit_epilogue(acc, sc, softcap);
            if (acc > best_v || (acc == best_v && row < best_i)) { best_v = acc; best_i = row; }
        }
    }

    __shared__ float   sw_v[16];
    __shared__ int32_t sw_i[16];
    if (lane == 0) {
        sw_v[wid] = (hoist && best_v > -FLT_MAX) ? st_apply_logit_epilogue(best_v, sc, softcap) : best_v;
        sw_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float bv = -FLT_MAX; int32_t bi = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) { bv = sw_v[w]; bi = sw_i[w]; }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

__global__ void fused_lmhead_argmax_st_affine_q8_kernel(const int8_t* __restrict__ w_qs,
                                                        const half2* __restrict__ w_sb,
                                                        const float* __restrict__ bias,
                                                        const int8_t* __restrict__ x_qs,
                                                        const float* __restrict__ x_d,
                                                        const float* __restrict__ x_s,
                                                        int out_dim,
                                                        int in_dim,
                                                        int group_size,
                                                        const float* __restrict__ w_scale_ptr,
                                                        float scale_factor,
                                                        float softcap,
                                                        float* __restrict__ block_vals,
                                                        int32_t* __restrict__ block_idxs,
                                                        bool use_smem_x = false) {
    extern __shared__ char sm_raw[];
    const int8_t* xq_use = x_qs;
    const float*  xd_use = x_d;
    const float*  xs_use = x_s;
    if (use_smem_x) {
        const int n_i32 = in_dim >> 2;
        const int n_blk = in_dim >> 5;
        int*   sm_xq = reinterpret_cast<int*>(sm_raw);
        float* sm_xd = reinterpret_cast<float*>(sm_xq + n_i32);
        float* sm_xs = sm_xd + n_blk;
        const int* xq_i32 = reinterpret_cast<const int*>(x_qs);
        for (int i = threadIdx.x; i < n_i32; i += blockDim.x) sm_xq[i] = xq_i32[i];
        for (int i = threadIdx.x; i < n_blk; i += blockDim.x) sm_xd[i] = x_d[i];
        for (int i = threadIdx.x; i < n_blk; i += blockDim.x) sm_xs[i] = x_s[i];
        __syncthreads();
        xq_use = reinterpret_cast<const int8_t*>(sm_xq);
        xd_use = sm_xd;
        xs_use = sm_xs;
    }

    const int   n_warps = blockDim.x >> 5;
    const int   wid     = threadIdx.x >> 5;
    const int   lane    = threadIdx.x & 31;
    const int   stride  = gridDim.x * n_warps;
    const float sc      = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool  hoist   = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_warps + wid; row < out_dim; row += stride) {
        float acc = dot_row_st_affine_q8_q8_1(w_qs, w_sb, row, xq_use, xd_use, xs_use, in_dim, group_size, lane);
        if (lane == 0) {
            if (bias) acc += bias[row];
            if (!hoist) acc = st_apply_logit_epilogue(acc, sc, softcap);
            if (acc > best_v || (acc == best_v && row < best_i)) { best_v = acc; best_i = row; }
        }
    }

    __shared__ float   sw_v[16];
    __shared__ int32_t sw_i[16];
    if (lane == 0) {
        sw_v[wid] = (hoist && best_v > -FLT_MAX) ? st_apply_logit_epilogue(best_v, sc, softcap) : best_v;
        sw_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float bv = -FLT_MAX; int32_t bi = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) { bv = sw_v[w]; bi = sw_i[w]; }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

template <bool IS_E5M2>
__global__ void fused_lmhead_argmax_st_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                                  const half* __restrict__ w_sc,
                                                  const float* __restrict__ bias,
                                                  const float* __restrict__ x_f32,
                                                  int out_dim,
                                                  int in_dim,
                                                  int scale_rows,
                                                  int scale_cols,
                                                  int blk_r,
                                                  int blk_c,
                                                  const float* __restrict__ w_scale_ptr,
                                                  float scale_factor,
                                                  float softcap,
                                                  float* __restrict__ block_vals,
                                                  int32_t* __restrict__ block_idxs,
                                                  bool use_smem_x = false) {
    extern __shared__ float sm_x[];
    const float* x_use = x_f32;
    if (use_smem_x) {
        for (int i = threadIdx.x; i < in_dim; i += blockDim.x) sm_x[i] = x_f32[i];
        __syncthreads();
        x_use = sm_x;
    }

    const int   n_warps = blockDim.x >> 5;
    const int   wid     = threadIdx.x >> 5;
    const int   lane    = threadIdx.x & 31;
    const int   stride  = gridDim.x * n_warps;
    const float sc      = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool  hoist   = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_warps + wid; row < out_dim; row += stride) {
        float acc = dot_row_st_fp8_f32<IS_E5M2>(
            w_fp8, w_sc, row, x_use, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
        if (lane == 0) {
            if (bias) acc += bias[row];
            if (!hoist) acc = st_apply_logit_epilogue(acc, sc, softcap);
            if (acc > best_v || (acc == best_v && row < best_i)) { best_v = acc; best_i = row; }
        }
    }

    __shared__ float   sw_v[16];
    __shared__ int32_t sw_i[16];
    if (lane == 0) {
        sw_v[wid] = (hoist && best_v > -FLT_MAX) ? st_apply_logit_epilogue(best_v, sc, softcap) : best_v;
        sw_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float bv = -FLT_MAX; int32_t bi = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) { bv = sw_v[w]; bi = sw_i[w]; }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

__global__ void argmax_st_stage2_kernel(const float* __restrict__ block_vals,
                                        const int32_t* __restrict__ block_idxs,
                                        int n_blocks,
                                        int32_t* __restrict__ out_token,
                                        float* __restrict__ out_val = nullptr) {
    float   bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        const float   v = block_vals[i];
        const int32_t idx = block_idxs[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float   sv[32];
    __shared__ int32_t si[32];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        const int nw = blockDim.x >> 5;
        float   fbv = -FLT_MAX;
        int32_t fbi = 0;
        for (int w = 0; w < nw; ++w) {
            if (sv[w] > fbv || (sv[w] == fbv && si[w] < fbi)) { fbv = sv[w]; fbi = si[w]; }
        }
        out_token[0] = fbi;
        if (out_val) out_val[0] = fbv;
    }
}

// --- 4f. Quantized Embedding Lookup (for zero-inflation tied embeddings) ---
__global__ void embedding_st_affine_q4_kernel(const uint8_t* __restrict__ w_qs,
                                              const half2* __restrict__ w_sb,
                                              const int32_t* __restrict__ tokens,
                                              float* __restrict__ out,
                                              int L, int D, int group_size) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok      = tokens[t];
    const int n_blocks = D >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;
    const int b        = c >> 5;
    const int l        = c & 31;
    const uint8_t byte = w_qs[(static_cast<size_t>(tok) * n_blocks + b) * 16u + (l & 15)];
    const int s_q      = static_cast<int>((l < 16) ? (byte & 0x0Fu) : (byte >> 4)) - 8;
    const float2 sb    = __half22float2(w_sb[static_cast<size_t>(tok) * n_groups + (b >> gs_shift)]);
    out[static_cast<size_t>(t) * D + c] = fmaf(sb.x, static_cast<float>(s_q), sb.y);
}

__global__ void embedding_st_affine_q8_kernel(const int8_t* __restrict__ w_qs,
                                              const half2* __restrict__ w_sb,
                                              const int32_t* __restrict__ tokens,
                                              float* __restrict__ out,
                                              int L, int D, int group_size) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok      = tokens[t];
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = (D >> 5) >> gs_shift;
    const int8_t s_q   = w_qs[static_cast<size_t>(tok) * D + c];
    const float2 sb    = __half22float2(w_sb[static_cast<size_t>(tok) * n_groups + ((c >> 5) >> gs_shift)]);
    out[static_cast<size_t>(t) * D + c] = fmaf(sb.x, static_cast<float>(s_q), sb.y);
}

template <bool IS_E5M2>
__global__ void embedding_st_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                        const half* __restrict__ w_sc,
                                        const int32_t* __restrict__ tokens,
                                        float* __restrict__ out,
                                        int L, int D, int scale_rows, int scale_cols, int blk_r, int blk_c) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok    = tokens[t];
    const uint8_t b  = w_fp8[static_cast<size_t>(tok) * D + c];
    const float2  v2 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(static_cast<uint32_t>(b));
    const int sr     = (scale_rows <= 1) ? 0 : min(scale_rows - 1, tok / max(1, blk_r));
    const int sc     = (scale_cols <= 1) ? 0 : min(scale_cols - 1, c / max(1, blk_c));
    const float sv   = __half2float(w_sc[static_cast<size_t>(sr) * max(1, scale_cols) + sc]) * st_fp8_scale_factor<IS_E5M2>();
    out[static_cast<size_t>(t) * D + c] = v2.x * sv;
}

// ============================================================================
// 5. Prefill (L>1) Vectorized STG.128 Row-Chunked FP16 Dequantizers
//    Drops directly into 2-stream wave-aligned cublasGemmEx FP16 TensorCore pipeline!
// ============================================================================

// AffineQ4 -> FP16: 2 threads per 32-elem sub-block, LDG.64 -> 2x STG.128 (uint4 = 8 halfs each!)
__global__ void dequant_st_affine_q4_rows_to_f16_kernel(const uint8_t* __restrict__ w_qs,
                                                        const half2* __restrict__ w_sb,
                                                        half* __restrict__ dst_f16,
                                                        int row_start,
                                                        int n_rows,
                                                        int in_dim,
                                                        int group_size) {
    const int    n_blocks     = in_dim >> 5;
    const int    gs_shift     = st_gs_shift(group_size);
    const int    n_groups     = n_blocks >> gs_shift;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(n_blocks);
    const size_t tid          = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t bid          = tid >> 1;
    const int    part         = static_cast<int>(tid & 1u); // 0 -> bytes 0..7, 1 -> bytes 8..15
    if (bid >= total_blocks) return;

    const int r = static_cast<int>(bid / n_blocks);
    const int b = static_cast<int>(bid % n_blocks);
    const size_t g_row = static_cast<size_t>(row_start + r);

    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(
        w_qs + (g_row * static_cast<size_t>(n_blocks) + static_cast<size_t>(b)) * 16u + static_cast<size_t>(part) * 8u));
    const float2 sb = __half22float2(__ldg(&w_sb[g_row * static_cast<size_t>(n_groups) + (b >> gs_shift)]));
    const float sc = sb.x, bi = sb.y;

    auto unpack8 = [&](uint32_t w0, uint32_t w1, int sh) -> uint4 {
        const half2 h0 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh +  0)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh +  8)) & 0xFu) - 8), bi));
        const half2 h1 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh + 16)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh + 24)) & 0xFu) - 8), bi));
        const half2 h2 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh +  0)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh +  8)) & 0xFu) - 8), bi));
        const half2 h3 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh + 16)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh + 24)) & 0xFu) - 8), bi));
        return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2),
                          *reinterpret_cast<const uint32_t*>(&h3));
    };

    half* out = dst_f16 + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + (static_cast<size_t>(b) << 5);
    reinterpret_cast<uint4*>(out)[part]     = unpack8(q2.x, q2.y, 0);
    reinterpret_cast<uint4*>(out)[part + 2] = unpack8(q2.x, q2.y, 4);
}

// AffineQ8 -> FP16: 1 thread per 8 weights, LDG.64 (int2) -> STG.128 (uint4 = 8 halfs!)
__global__ void dequant_st_affine_q8_rows_to_f16_kernel(const int8_t* __restrict__ w_qs,
                                                        const half2* __restrict__ w_sb,
                                                        half* __restrict__ dst_f16,
                                                        int row_start,
                                                        int n_rows,
                                                        int in_dim,
                                                        int group_size) {
    const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(in_dim)) >> 3;
    const size_t idx8       = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx8 >= total_vec8) return;

    const int    gs_shift = st_gs_shift(group_size);
    const int    n_groups = (in_dim >> 5) >> gs_shift;
    const size_t base     = idx8 << 3;
    const int    r        = static_cast<int>(base / static_cast<size_t>(in_dim));
    const int    c        = static_cast<int>(base % static_cast<size_t>(in_dim));
    const size_t g_row    = static_cast<size_t>(row_start + r);
    const size_t src_off  = g_row * static_cast<size_t>(in_dim) + static_cast<size_t>(c);

    const int2   q8 = __ldg(reinterpret_cast<const int2*>(w_qs + src_off));
    const char4  qa = *reinterpret_cast<const char4*>(&q8.x);
    const char4  qb = *reinterpret_cast<const char4*>(&q8.y);
    const float2 sb = __half22float2(__ldg(&w_sb[g_row * static_cast<size_t>(n_groups) + ((c >> 5) >> gs_shift)]));
    const float  sc = sb.x, bi = sb.y;

    const half2 h0 = __floats2half2_rn(fmaf(sc, static_cast<float>(qa.x), bi), fmaf(sc, static_cast<float>(qa.y), bi));
    const half2 h1 = __floats2half2_rn(fmaf(sc, static_cast<float>(qa.z), bi), fmaf(sc, static_cast<float>(qa.w), bi));
    const half2 h2 = __floats2half2_rn(fmaf(sc, static_cast<float>(qb.x), bi), fmaf(sc, static_cast<float>(qb.y), bi));
    const half2 h3 = __floats2half2_rn(fmaf(sc, static_cast<float>(qb.z), bi), fmaf(sc, static_cast<float>(qb.w), bi));
    reinterpret_cast<uint4*>(dst_f16)[idx8] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

// FP8 (E4M3FN / E5M2) -> FP16: 1 thread per 8 weights, LDG.64 (uint2) -> STG.128 (uint4 = 8 halfs!)
template <bool IS_E5M2>
__global__ void dequant_st_fp8_rows_to_f16_kernel(const uint8_t* __restrict__ w_fp8,
                                                  const half* __restrict__ w_sc,
                                                  half* __restrict__ dst_f16,
                                                  int row_start,
                                                  int n_rows,
                                                  int in_dim,
                                                  int scale_rows,
                                                  int scale_cols,
                                                  int blk_r,
                                                  int blk_c) {
    const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(in_dim)) >> 3;
    const size_t idx8       = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx8 >= total_vec8) return;

    const size_t base   = idx8 << 3;
    const int    r      = static_cast<int>(base / static_cast<size_t>(in_dim));
    const int    c      = static_cast<int>(base % static_cast<size_t>(in_dim));
    const int    g_row  = row_start + r;
    const size_t src    = static_cast<size_t>(g_row) * static_cast<size_t>(in_dim) + static_cast<size_t>(c);
    const uint2  q2     = __ldg(reinterpret_cast<const uint2*>(w_fp8 + src));
    const int    sr     = (scale_rows <= 1) ? 0 : min(scale_rows - 1, g_row / max(1, blk_r));
    const half*  sc_row = w_sc + static_cast<size_t>(sr) * static_cast<size_t>(max(1, scale_cols));
    const float  k_fac  = st_fp8_scale_factor<IS_E5M2>();

    const float2 w0 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q2.x);
    const float2 w1 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q2.x);
    const float2 w2 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q2.y);
    const float2 w3 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q2.y);

    if (scale_cols <= 1 || ((blk_c & 7) == 0 && blk_c > 0)) {
        const int   sc_i = (scale_cols <= 1) ? 0 : min(scale_cols - 1, c / blk_c);
        const float sv   = __half2float(__ldg(&sc_row[sc_i])) * k_fac;
        const half2 h0   = __floats2half2_rn(w0.x * sv, w0.y * sv);
        const half2 h1   = __floats2half2_rn(w1.x * sv, w1.y * sv);
        const half2 h2   = __floats2half2_rn(w2.x * sv, w2.y * sv);
        const half2 h3   = __floats2half2_rn(w3.x * sv, w3.y * sv);
        reinterpret_cast<uint4*>(dst_f16)[idx8] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    } else {
        auto sc_at = [&](int col) -> float {
            return __half2float(__ldg(&sc_row[min(scale_cols - 1, col / max(1, blk_c))])) * k_fac;
        };
        const half2 h0 = __floats2half2_rn(w0.x * sc_at(c + 0), w0.y * sc_at(c + 1));
        const half2 h1 = __floats2half2_rn(w1.x * sc_at(c + 2), w1.y * sc_at(c + 3));
        const half2 h2 = __floats2half2_rn(w2.x * sc_at(c + 4), w2.y * sc_at(c + 5));
        const half2 h3 = __floats2half2_rn(w3.x * sc_at(c + 6), w3.y * sc_at(c + 7));
        reinterpret_cast<uint4*>(dst_f16)[idx8] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    }
}

// ============================================================================
// 6. Prefill (L>1) Zero-Dequant INT8 TensorCore MMQ (sm_75+ / sm_80..sm_120)
//    Directly computes mma.sync.m16n8k32.s8 on s_q + bi' * x_s with ZERO FP16 dequant!
//    - AffineQ4: 128x128x64 (44 KB double-buffered SMEM) & 64x64x64 (22 KB)
//    - AffineQ8: 64x64x32 (10.5 KB double-buffered SMEM, 4 CTAs/SM!)
// ============================================================================

// Helper: accept either float* or half* for Q8_1 batch x_d / x_s (full FP32 precision in smXds!)
template <typename T>
__device__ __forceinline__ float st_to_float(T v);
template <> __device__ __forceinline__ float st_to_float<float>(float v) { return v; }
template <> __device__ __forceinline__ float st_to_float<half>(half v)   { return __half2float(v); }

// 6a. AffineQ4 128(N) x 128(M) x 64(K) Double-Buffered INT8 TensorCore MMQ (256 threads = 8 warps, 44 KB SMEM)
template <typename ScaleT = float>
__global__ __launch_bounds__(256, 1)
void mmq_tc_st_affine_q4_128x128x64_kernel(const uint8_t* __restrict__ w_qs,
                                           const half2* __restrict__ w_sb,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ residual,
                                           const int8_t* __restrict__ x_qs,
                                           const ScaleT* __restrict__ x_d,
                                           const ScaleT* __restrict__ x_s,
                                           float* __restrict__ y,
                                           int M,
                                           int N,
                                           int K,
                                           int group_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int n_base   = blockIdx.x * 128;
    const int m_base   = blockIdx.y * 128;
    const int tid      = threadIdx.x; // 0..255
    const int wid      = tid >> 5;    // 0..7
    const int lane     = tid & 31;
    const int warp_n   = wid >> 1;    // 0..3 -> 32 N-rows each (2 x 16)
    const int warp_m   = wid & 1;     // 0..1 -> 64 M-toks each (8 x 8)
    const int wn_base  = warp_n * 32;
    const int wm_base  = warp_m * 64;
    const int grp      = lane >> 2;   // 0..7
    const int t4       = lane & 3;    // 0..3
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    // Stride=20 uint32 -> 100% bank-conflict-free & 16-byte aligned! Total = 47,104 B (< 48 KB static SMEM)
    __shared__ __align__(16) uint32_t smW[2][128][20];
    __shared__ __align__(16) uint32_t smX[2][128][20];
    __shared__ __align__(16) half2    smWsb[2][2][128];
    __shared__ __align__(16) float2   smXds[2][2][128];

    float acc[2][8][4];
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
        }

    // 256 threads load 128 rows x 2 K-sub-blocks = 256 sub-blocks (1 thread = 1 32-elem sub-block!)
    const int  lrow  = tid >> 1; // 0..127
    const int  lksub = tid & 1;  // 0 or 1
    const int  gn_ld = n_base + lrow;
    const int  gm_ld = m_base + lrow;
    const bool w_vld = (gn_ld < N);
    const bool x_vld = (gm_ld < M);

    const uint4*  w_base_q4 = w_vld ? reinterpret_cast<const uint4*>(
        w_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(n_blocks) * 16u) : nullptr;
    const half2*  w_base_sb = w_vld ? (w_sb + static_cast<size_t>(gn_ld) * static_cast<size_t>(n_groups)) : nullptr;
    const int4*   x_base_q4 = x_vld ? reinterpret_cast<const int4*>(
        x_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(K)) : nullptr;
    const ScaleT* x_base_d  = x_vld ? (x_d + static_cast<size_t>(gm_ld) * static_cast<size_t>(n_blocks)) : nullptr;
    const ScaleT* x_base_s  = x_vld ? (x_s + static_cast<size_t>(gm_ld) * static_cast<size_t>(n_blocks)) : nullptr;

    auto load_tile = [&](int buf, int blk_base) {
        const int b    = blk_base + lksub;
        const int koff = lksub << 3;
        if (w_vld && b < n_blocks) {
            const uint4 q = __ldg(&w_base_q4[b]);
            smW[buf][lrow][koff + 0] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.x & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 1] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.y & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 2] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.z & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 3] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.w & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 4] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.x >> 4) & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 5] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.y >> 4) & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 6] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.z >> 4) & 0x0F0F0F0Fu));
            smW[buf][lrow][koff + 7] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.w >> 4) & 0x0F0F0F0Fu));
            smWsb[buf][lksub][lrow]  = __ldg(&w_base_sb[b >> gs_shift]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) smW[buf][lrow][koff + i] = 0u;
            smWsb[buf][lksub][lrow] = __floats2half2_rn(0.0f, 0.0f);
        }
        if (x_vld && b < n_blocks) {
            const int4 x0 = __ldg(&x_base_q4[b << 1]);
            const int4 x1 = __ldg(&x_base_q4[(b << 1) + 1]);
            *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 0]) = x0;
            *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 4]) = x1;
            smXds[buf][lksub][lrow] = make_float2(st_to_float(__ldg(&x_base_d[b])),
                                                  st_to_float(__ldg(&x_base_s[b])));
        } else {
            *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 0]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 4]) = make_int4(0, 0, 0, 0);
            smXds[buf][lksub][lrow] = make_float2(0.0f, 0.0f);
        }
    };

    const int n_steps = (n_blocks + 1) >> 1;
    if (n_steps <= 0) return;

    load_tile(0, 0);
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            load_tile(nxt, (step + 1) << 1);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 3;
            const int r0_0 = wn_base + grp;
            const int r8_0 = r0_0 + 8;
            const int r0_1 = wn_base + 16 + grp;
            const int r8_1 = r0_1 + 8;

            const uint32_t a00 = smW[cur][r0_0][koff + t4];
            const uint32_t a01 = smW[cur][r8_0][koff + t4];
            const uint32_t a02 = smW[cur][r0_0][koff + t4 + 4];
            const uint32_t a03 = smW[cur][r8_0][koff + t4 + 4];
            const uint32_t a10 = smW[cur][r0_1][koff + t4];
            const uint32_t a11 = smW[cur][r8_1][koff + t4];
            const uint32_t a12 = smW[cur][r0_1][koff + t4 + 4];
            const uint32_t a13 = smW[cur][r8_1][koff + t4 + 4];

            const float2 wsb00 = __half22float2(smWsb[cur][ks][r0_0]);
            const float2 wsb08 = __half22float2(smWsb[cur][ks][r8_0]);
            const float2 wsb10 = __half22float2(smWsb[cur][ks][r0_1]);
            const float2 wsb18 = __half22float2(smWsb[cur][ks][r8_1]);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int      nb    = wm_base + (nt << 3);
                const int      x_row = nb + grp;
                const uint32_t b0    = smX[cur][x_row][koff + t4];
                const uint32_t b1    = smX[cur][x_row][koff + t4 + 4];

                int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                st_mma_m16n8k32_s8(c0, c1, c2, c3, a00, a01, a02, a03, b0, b1);
                st_mma_m16n8k32_s8(c4, c5, c6, c7, a10, a11, a12, a13, b0, b1);

                const float2 xds0 = smXds[cur][ks][nb + (t4 << 1)];
                const float2 xds1 = smXds[cur][ks][nb + (t4 << 1) + 1];

                acc[0][nt][0] = fmaf(static_cast<float>(c0) * xds0.x, wsb00.x, fmaf(wsb00.y, xds0.y, acc[0][nt][0]));
                acc[0][nt][1] = fmaf(static_cast<float>(c1) * xds1.x, wsb00.x, fmaf(wsb00.y, xds1.y, acc[0][nt][1]));
                acc[0][nt][2] = fmaf(static_cast<float>(c2) * xds0.x, wsb08.x, fmaf(wsb08.y, xds0.y, acc[0][nt][2]));
                acc[0][nt][3] = fmaf(static_cast<float>(c3) * xds1.x, wsb08.x, fmaf(wsb08.y, xds1.y, acc[0][nt][3]));

                acc[1][nt][0] = fmaf(static_cast<float>(c4) * xds0.x, wsb10.x, fmaf(wsb10.y, xds0.y, acc[1][nt][0]));
                acc[1][nt][1] = fmaf(static_cast<float>(c5) * xds1.x, wsb10.x, fmaf(wsb10.y, xds1.y, acc[1][nt][1]));
                acc[1][nt][2] = fmaf(static_cast<float>(c6) * xds0.x, wsb18.x, fmaf(wsb18.y, xds0.y, acc[1][nt][2]));
                acc[1][nt][3] = fmaf(static_cast<float>(c7) * xds1.x, wsb18.x, fmaf(wsb18.y, xds1.y, acc[1][nt][3]));
            }
        }
        if (step + 1 < n_steps) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int   gn0 = n_base + wn_base + s * 16 + grp;
        const int   gn8 = gn0 + 8;
        const bool  v0  = (gn0 < N);
        const bool  v8  = (gn8 < N);
        const float bv0 = (bias && v0) ? bias[gn0] : 0.0f;
        const float bv8 = (bias && v8) ? bias[gn8] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int gm0 = m_base + wm_base + (nt << 3) + (t4 << 1);
            const int gm1 = gm0 + 1;
            if (gm0 < M) {
                const size_t ro = static_cast<size_t>(gm0) * static_cast<size_t>(N);
                if (v0) y[ro + gn0] = acc[s][nt][0] + bv0 + (residual ? residual[ro + gn0] : 0.0f);
                if (v8) y[ro + gn8] = acc[s][nt][2] + bv8 + (residual ? residual[ro + gn8] : 0.0f);
            }
            if (gm1 < M) {
                const size_t ro = static_cast<size_t>(gm1) * static_cast<size_t>(N);
                if (v0) y[ro + gn0] = acc[s][nt][1] + bv0 + (residual ? residual[ro + gn0] : 0.0f);
                if (v8) y[ro + gn8] = acc[s][nt][3] + bv8 + (residual ? residual[ro + gn8] : 0.0f);
            }
        }
    }
#else
    (void)w_qs; (void)w_sb; (void)bias; (void)residual;
    (void)x_qs; (void)x_d; (void)x_s; (void)y;
    (void)M; (void)N; (void)K; (void)group_size;
#endif
}

// 6b. AffineQ4 64(N) x 64(M) x 64(K) Double-Buffered INT8 TensorCore MMQ (256 threads, 22.5 KB SMEM -> 4 CTAs/SM!)
template <typename ScaleT = float>
__global__ __launch_bounds__(256, 2)
void mmq_tc_st_affine_q4_64x64x64_kernel(const uint8_t* __restrict__ w_qs,
                                         const half2* __restrict__ w_sb,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ residual,
                                         const int8_t* __restrict__ x_qs,
                                         const ScaleT* __restrict__ x_d,
                                         const ScaleT* __restrict__ x_s,
                                         float* __restrict__ y,
                                         int M,
                                         int N,
                                         int K,
                                         int group_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x; // 0..255
    const int wid      = tid >> 5;    // 0..7
    const int lane     = tid & 31;
    const int warp_n   = wid >> 1;    // 0..3 -> 16 N-rows each
    const int warp_m   = wid & 1;     // 0..1 -> 32 M-toks each (4 x 8)
    const int wn_base  = warp_n * 16;
    const int wm_base  = warp_m * 32;
    const int grp      = lane >> 2;
    const int t4       = lane & 3;
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    __shared__ __align__(16) uint32_t smW[2][64][20];
    __shared__ __align__(16) uint32_t smX[2][64][20];
    __shared__ __align__(16) half2    smWsb[2][2][64];
    __shared__ __align__(16) float2   smXds[2][2][64];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    // tid 0..127 load W (64 rows x 2 sub-blocks), tid 128..255 load X (64 toks x 2 sub-blocks)
    const bool is_w  = (tid < 128);
    const int  ltid  = tid & 127;
    const int  lrow  = ltid >> 1; // 0..63
    const int  lksub = ltid & 1;  // 0 or 1
    const int  grow  = (is_w ? n_base : m_base) + lrow;
    const bool v_ld  = is_w ? (grow < N) : (grow < M);

    const uint4*  w_q4  = (is_w && v_ld) ? reinterpret_cast<const uint4*>(
        w_qs + static_cast<size_t>(grow) * static_cast<size_t>(n_blocks) * 16u) : nullptr;
    const half2*  w_sbp = (is_w && v_ld) ? (w_sb + static_cast<size_t>(grow) * static_cast<size_t>(n_groups)) : nullptr;
    const int4*   x_q4  = (!is_w && v_ld) ? reinterpret_cast<const int4*>(
        x_qs + static_cast<size_t>(grow) * static_cast<size_t>(K)) : nullptr;
    const ScaleT* x_dp  = (!is_w && v_ld) ? (x_d + static_cast<size_t>(grow) * static_cast<size_t>(n_blocks)) : nullptr;
    const ScaleT* x_sp  = (!is_w && v_ld) ? (x_s + static_cast<size_t>(grow) * static_cast<size_t>(n_blocks)) : nullptr;

    auto load_tile = [&](int buf, int blk_base) {
        const int b    = blk_base + lksub;
        const int koff = lksub << 3;
        if (is_w) {
            if (v_ld && b < n_blocks) {
                const uint4 q = __ldg(&w_q4[b]);
                smW[buf][lrow][koff + 0] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.x & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 1] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.y & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 2] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.z & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 3] = static_cast<uint32_t>(st_u4x4_to_s8x4(q.w & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 4] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.x >> 4) & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 5] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.y >> 4) & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 6] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.z >> 4) & 0x0F0F0F0Fu));
                smW[buf][lrow][koff + 7] = static_cast<uint32_t>(st_u4x4_to_s8x4((q.w >> 4) & 0x0F0F0F0Fu));
                smWsb[buf][lksub][lrow]  = __ldg(&w_sbp[b >> gs_shift]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) smW[buf][lrow][koff + i] = 0u;
                smWsb[buf][lksub][lrow] = __floats2half2_rn(0.0f, 0.0f);
            }
        } else {
            if (v_ld && b < n_blocks) {
                *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 0]) = __ldg(&x_q4[b << 1]);
                *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 4]) = __ldg(&x_q4[(b << 1) + 1]);
                smXds[buf][lksub][lrow] = make_float2(st_to_float(__ldg(&x_dp[b])),
                                                      st_to_float(__ldg(&x_sp[b])));
            } else {
                *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 0]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&smX[buf][lrow][koff + 4]) = make_int4(0, 0, 0, 0);
                smXds[buf][lksub][lrow] = make_float2(0.0f, 0.0f);
            }
        }
    };

    const int n_steps = (n_blocks + 1) >> 1;
    if (n_steps <= 0) return;

    load_tile(0, 0);
    __syncthreads();

    const int r0 = wn_base + grp;
    const int r8 = r0 + 8;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) load_tile(nxt, (step + 1) << 1);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 3;
            const uint32_t a0 = smW[cur][r0][koff + t4];
            const uint32_t a1 = smW[cur][r8][koff + t4];
            const uint32_t a2 = smW[cur][r0][koff + t4 + 4];
            const uint32_t a3 = smW[cur][r8][koff + t4 + 4];
            const float2 wsb0 = __half22float2(smWsb[cur][ks][r0]);
            const float2 wsb8 = __half22float2(smWsb[cur][ks][r8]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int      nb    = wm_base + (nt << 3);
                const int      x_row = nb + grp;
                const uint32_t b0    = smX[cur][x_row][koff + t4];
                const uint32_t b1    = smX[cur][x_row][koff + t4 + 4];

                int32_t c0, c1, c2, c3;
                st_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                const float2 xds0 = smXds[cur][ks][nb + (t4 << 1)];
                const float2 xds1 = smXds[cur][ks][nb + (t4 << 1) + 1];

                acc[nt][0] = fmaf(static_cast<float>(c0) * xds0.x, wsb0.x, fmaf(wsb0.y, xds0.y, acc[nt][0]));
                acc[nt][1] = fmaf(static_cast<float>(c1) * xds1.x, wsb0.x, fmaf(wsb0.y, xds1.y, acc[nt][1]));
                acc[nt][2] = fmaf(static_cast<float>(c2) * xds0.x, wsb8.x, fmaf(wsb8.y, xds0.y, acc[nt][2]));
                acc[nt][3] = fmaf(static_cast<float>(c3) * xds1.x, wsb8.x, fmaf(wsb8.y, xds1.y, acc[nt][3]));
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    const int   gn0 = n_base + r0;
    const int   gn8 = n_base + r8;
    const bool  v0  = (gn0 < N);
    const bool  v8  = (gn8 < N);
    const float bv0 = (bias && v0) ? bias[gn0] : 0.0f;
    const float bv8 = (bias && v8) ? bias[gn8] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gm0 = m_base + wm_base + (nt << 3) + (t4 << 1);
        const int gm1 = gm0 + 1;
        if (gm0 < M) {
            const size_t ro = static_cast<size_t>(gm0) * static_cast<size_t>(N);
            if (v0) y[ro + gn0] = acc[nt][0] + bv0 + (residual ? residual[ro + gn0] : 0.0f);
            if (v8) y[ro + gn8] = acc[nt][2] + bv8 + (residual ? residual[ro + gn8] : 0.0f);
        }
        if (gm1 < M) {
            const size_t ro = static_cast<size_t>(gm1) * static_cast<size_t>(N);
            if (v0) y[ro + gn0] = acc[nt][1] + bv0 + (residual ? residual[ro + gn0] : 0.0f);
            if (v8) y[ro + gn8] = acc[nt][3] + bv8 + (residual ? residual[ro + gn8] : 0.0f);
        }
    }
#else
    (void)w_qs; (void)w_sb; (void)bias; (void)residual;
    (void)x_qs; (void)x_d; (void)x_s; (void)y;
    (void)M; (void)N; (void)K; (void)group_size;
#endif
}

// 6c. AffineQ8 64(N) x 64(M) x 32(K) Double-Buffered INT8 TensorCore MMQ (256 threads, 10.5 KB SMEM -> 4 CTAs/SM!)
template <typename ScaleT = float>
__global__ __launch_bounds__(256, 4)
void mmq_tc_st_affine_q8_64x64x32_kernel(const int8_t* __restrict__ w_qs,
                                         const half2* __restrict__ w_sb,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ residual,
                                         const int8_t* __restrict__ x_qs,
                                         const ScaleT* __restrict__ x_d,
                                         const ScaleT* __restrict__ x_s,
                                         float* __restrict__ y,
                                         int M,
                                         int N,
                                         int K,
                                         int group_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int warp_n   = wid >> 1;
    const int warp_m   = wid & 1;
    const int wn_base  = warp_n * 16;
    const int wm_base  = warp_m * 32;
    const int grp      = lane >> 2;
    const int t4       = lane & 3;
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    // Stride=12 uint32 (48B = 16B aligned, 12%32=12 -> 0 bank conflicts across grp=0..7, t4=0..3!)
    __shared__ __align__(16) uint32_t smW[2][64][12];
    __shared__ __align__(16) uint32_t smX[2][64][12];
    __shared__ __align__(16) half2    smWsb[2][64];
    __shared__ __align__(16) float2   smXds[2][64];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const bool is_w  = (tid < 128);
    const int  ltid  = tid & 127;
    const int  lrow  = ltid >> 1;
    const int  lhalf = ltid & 1;
    const int  kb    = lhalf << 2;
    const int  grow  = (is_w ? n_base : m_base) + lrow;
    const bool v_ld  = is_w ? (grow < N) : (grow < M);

    const int4* base_q4 = v_ld ? reinterpret_cast<const int4*>(
        (is_w ? w_qs : x_qs) + static_cast<size_t>(grow) * static_cast<size_t>(K)) : nullptr;

    const bool    do_sc = (ltid < 64);
    const int     gsc   = (is_w ? n_base : m_base) + ltid;
    const bool    v_sc  = do_sc && (is_w ? (gsc < N) : (gsc < M));
    const half2*  wsb_p = (is_w && v_sc) ? (w_sb + static_cast<size_t>(gsc) * static_cast<size_t>(n_groups)) : nullptr;
    const ScaleT* xd_p  = (!is_w && v_sc) ? (x_d + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;
    const ScaleT* xs_p  = (!is_w && v_sc) ? (x_s + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;

    auto load_blk = [&](int buf, int blk) {
        const int4 q4 = v_ld ? __ldg(&base_q4[(blk << 1) + lhalf]) : make_int4(0, 0, 0, 0);
        if (is_w) {
            *reinterpret_cast<int4*>(&smW[buf][lrow][kb]) = q4;
            if (do_sc) smWsb[buf][ltid] = v_sc ? __ldg(&wsb_p[blk >> gs_shift]) : __floats2half2_rn(0.0f, 0.0f);
        } else {
            *reinterpret_cast<int4*>(&smX[buf][lrow][kb]) = q4;
            if (do_sc) {
                smXds[buf][ltid] = v_sc
                    ? make_float2(st_to_float(__ldg(&xd_p[blk])), st_to_float(__ldg(&xs_p[blk])))
                    : make_float2(0.0f, 0.0f);
            }
        }
    };

    if (n_blocks <= 0) return;
    load_blk(0, 0);
    __syncthreads();

    const int r0 = wn_base + grp;
    const int r8 = r0 + 8;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        if (blk + 1 < n_blocks) load_blk(nxt, blk + 1);

        const uint32_t a0 = smW[cur][r0][t4];
        const uint32_t a1 = smW[cur][r8][t4];
        const uint32_t a2 = smW[cur][r0][t4 + 4];
        const uint32_t a3 = smW[cur][r8][t4 + 4];
        const float2 wsb0 = __half22float2(smWsb[cur][r0]);
        const float2 wsb8 = __half22float2(smWsb[cur][r8]);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int      nb    = wm_base + (nt << 3);
            const int      x_row = nb + grp;
            const uint32_t b0    = smX[cur][x_row][t4];
            const uint32_t b1    = smX[cur][x_row][t4 + 4];

            int32_t c0, c1, c2, c3;
            st_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

            const float2 xds0 = smXds[cur][nb + (t4 << 1)];
            const float2 xds1 = smXds[cur][nb + (t4 << 1) + 1];

            acc[nt][0] = fmaf(static_cast<float>(c0) * xds0.x, wsb0.x, fmaf(wsb0.y, xds0.y, acc[nt][0]));
            acc[nt][1] = fmaf(static_cast<float>(c1) * xds1.x, wsb0.x, fmaf(wsb0.y, xds1.y, acc[nt][1]));
            acc[nt][2] = fmaf(static_cast<float>(c2) * xds0.x, wsb8.x, fmaf(wsb8.y, xds0.y, acc[nt][2]));
            acc[nt][3] = fmaf(static_cast<float>(c3) * xds1.x, wsb8.x, fmaf(wsb8.y, xds1.y, acc[nt][3]));
        }
        if (blk + 1 < n_blocks) __syncthreads();
    }

    const int   gn0 = n_base + r0;
    const int   gn8 = n_base + r8;
    const bool  v0  = (gn0 < N);
    const bool  v8  = (gn8 < N);
    const float bv0 = (bias && v0) ? bias[gn0] : 0.0f;
    const float bv8 = (bias && v8) ? bias[gn8] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gm0 = m_base + wm_base + (nt << 3) + (t4 << 1);
        const int gm1 = gm0 + 1;
        if (gm0 < M) {
            const size_t ro = static_cast<size_t>(gm0) * static_cast<size_t>(N);
            if (v0) y[ro + gn0] = acc[nt][0] + bv0 + (residual ? residual[ro + gn0] : 0.0f);
            if (v8) y[ro + gn8] = acc[nt][2] + bv8 + (residual ? residual[ro + gn8] : 0.0f);
        }
        if (gm1 < M) {
            const size_t ro = static_cast<size_t>(gm1) * static_cast<size_t>(N);
            if (v0) y[ro + gn0] = acc[nt][1] + bv0 + (residual ? residual[ro + gn0] : 0.0f);
            if (v8) y[ro + gn8] = acc[nt][3] + bv8 + (residual ? residual[ro + gn8] : 0.0f);
        }
    }
#else
    (void)w_qs; (void)w_sb; (void)bias; (void)residual;
    (void)x_qs; (void)x_d; (void)x_s; (void)y;
    (void)M; (void)N; (void)K; (void)group_size;
#endif
}

// ============================================================================
// 7. Prefill (L>1) sm_61+ __dp4a MMQ Fallback (64x64x32 & 32x16x64)
//    Saturates Pascal GTX 1060 (~6 TOPS __dp4a compute wall!) with zero FP16 dequant!
// ============================================================================
template <typename ScaleT = float>
__global__ __launch_bounds__(256, 4)
void mmq_dp4a_st_affine_q4_64x64x32_kernel(const uint8_t* __restrict__ w_qs,
                                           const half2* __restrict__ w_sb,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ residual,
                                           const int8_t* __restrict__ x_qs,
                                           const ScaleT* __restrict__ x_d,
                                           const ScaleT* __restrict__ x_s,
                                           float* __restrict__ y,
                                           int M,
                                           int N,
                                           int K,
                                           int group_size) {
    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x; // 0..255
    const int ty       = tid >> 4;    // 0..15 -> 4 N-rows
    const int tx       = tid & 15;    // 0..15 -> 4 M-cols
    const int r0       = ty * 4;
    const int c0       = tx * 4;
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    __shared__ __align__(16) int32_t smW[2][8][68];
    __shared__ __align__(16) int32_t smX[2][8][68];
    __shared__ __align__(16) half2   smWsb[2][64];
    __shared__ __align__(16) float2  smXds[2][64];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    // tid 0..63 load 64 N-rows of AffineQ4 (1 uint4 + 1 half2 each)
    // tid 128..255 load 64 M-rows of Q8_1 (2 threads/row, 1 int4 each; tid 128..191 also load x_d, x_s)
    const bool    is_w  = (tid < 64);
    const bool    is_x  = (tid >= 128);
    const int     x_tid = tid - 128;
    const int     x_row = x_tid >> 1;
    const int     x_hlf = x_tid & 1;
    const int     w_gn  = n_base + tid;
    const int     x_gm  = m_base + x_row;
    const bool    w_vld = is_w && (w_gn < N);
    const bool    x_vld = is_x && (x_gm < M);
    const bool    x_dsc = (tid >= 128 && tid < 192);
    const bool    x_vsc = x_dsc && (m_base + x_tid < M);

    const uint4*  w_q4  = w_vld ? reinterpret_cast<const uint4*>(
        w_qs + static_cast<size_t>(w_gn) * static_cast<size_t>(n_blocks) * 16u) : nullptr;
    const half2*  w_sbp = w_vld ? (w_sb + static_cast<size_t>(w_gn) * static_cast<size_t>(n_groups)) : nullptr;
    const int4*   x_q4  = x_vld ? reinterpret_cast<const int4*>(
        x_qs + static_cast<size_t>(x_gm) * static_cast<size_t>(K)) : nullptr;
    const ScaleT* x_dp  = x_vsc ? (x_d + static_cast<size_t>(m_base + x_tid) * static_cast<size_t>(n_blocks)) : nullptr;
    const ScaleT* x_sp  = x_vsc ? (x_s + static_cast<size_t>(m_base + x_tid) * static_cast<size_t>(n_blocks)) : nullptr;

    auto load_blk = [&](int buf, int blk) {
        if (is_w) {
            if (w_vld) {
                const uint4 q = __ldg(&w_q4[blk]);
                smW[buf][0][tid] = st_u4x4_to_s8x4(q.x & 0x0F0F0F0Fu);
                smW[buf][1][tid] = st_u4x4_to_s8x4(q.y & 0x0F0F0F0Fu);
                smW[buf][2][tid] = st_u4x4_to_s8x4(q.z & 0x0F0F0F0Fu);
                smW[buf][3][tid] = st_u4x4_to_s8x4(q.w & 0x0F0F0F0Fu);
                smW[buf][4][tid] = st_u4x4_to_s8x4((q.x >> 4) & 0x0F0F0F0Fu);
                smW[buf][5][tid] = st_u4x4_to_s8x4((q.y >> 4) & 0x0F0F0F0Fu);
                smW[buf][6][tid] = st_u4x4_to_s8x4((q.z >> 4) & 0x0F0F0F0Fu);
                smW[buf][7][tid] = st_u4x4_to_s8x4((q.w >> 4) & 0x0F0F0F0Fu);
                smWsb[buf][tid]  = __ldg(&w_sbp[blk >> gs_shift]);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) smW[buf][k][tid] = 0;
                smWsb[buf][tid] = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        if (is_x) {
            const int4 q4 = x_vld ? __ldg(&x_q4[(blk << 1) + x_hlf]) : make_int4(0, 0, 0, 0);
            const int kb  = x_hlf << 2;
            smX[buf][kb + 0][x_row] = q4.x;
            smX[buf][kb + 1][x_row] = q4.y;
            smX[buf][kb + 2][x_row] = q4.z;
            smX[buf][kb + 3][x_row] = q4.w;
            if (x_dsc) {
                smXds[buf][x_tid] = x_vsc
                    ? make_float2(st_to_float(__ldg(&x_dp[blk])), st_to_float(__ldg(&x_sp[blk])))
                    : make_float2(0.0f, 0.0f);
            }
        }
    };

    if (n_blocks <= 0) return;
    load_blk(0, 0);
    __syncthreads();

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        if (blk + 1 < n_blocks) load_blk(nxt, blk + 1);

        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa = *reinterpret_cast<const int4*>(&smW[cur][k][r0]);
            const int4 xv = *reinterpret_cast<const int4*>(&smX[cur][k][c0]);
            dot[0][0] = st_dp4a_i8(wa.x, xv.x, dot[0][0]); dot[0][1] = st_dp4a_i8(wa.x, xv.y, dot[0][1]);
            dot[0][2] = st_dp4a_i8(wa.x, xv.z, dot[0][2]); dot[0][3] = st_dp4a_i8(wa.x, xv.w, dot[0][3]);
            dot[1][0] = st_dp4a_i8(wa.y, xv.x, dot[1][0]); dot[1][1] = st_dp4a_i8(wa.y, xv.y, dot[1][1]);
            dot[1][2] = st_dp4a_i8(wa.y, xv.z, dot[1][2]); dot[1][3] = st_dp4a_i8(wa.y, xv.w, dot[1][3]);
            dot[2][0] = st_dp4a_i8(wa.z, xv.x, dot[2][0]); dot[2][1] = st_dp4a_i8(wa.z, xv.y, dot[2][1]);
            dot[2][2] = st_dp4a_i8(wa.z, xv.z, dot[2][2]); dot[2][3] = st_dp4a_i8(wa.z, xv.w, dot[2][3]);
            dot[3][0] = st_dp4a_i8(wa.w, xv.x, dot[3][0]); dot[3][1] = st_dp4a_i8(wa.w, xv.y, dot[3][1]);
            dot[3][2] = st_dp4a_i8(wa.w, xv.z, dot[3][2]); dot[3][3] = st_dp4a_i8(wa.w, xv.w, dot[3][3]);
        }

        float2 wsb[4], xds[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wsb[i] = __half22float2(smWsb[cur][r0 + i]);
            xds[i] = smXds[cur][c0 + i];
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]) * xds[b].x, wsb[a].x,
                                 fmaf(wsb[a].y, xds[b].y, acc[a][b]));

        if (blk + 1 < n_blocks) __syncthreads();
    }

    const int  gn0   = n_base + r0;
    const bool full4 = ((N & 3) == 0) && ((gn0 & 3) == 0) && (gn0 + 3 < N);
    float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (bias && full4) bv = *reinterpret_cast<const float4*>(bias + gn0);

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int gm = m_base + c0 + b;
        if (gm >= M) continue;
        const size_t ro = static_cast<size_t>(gm) * static_cast<size_t>(N);
        float* y_row = y + ro;
        if (full4) {
            float4 rv = residual ? *reinterpret_cast<const float4*>(residual + ro + gn0) : make_float4(0, 0, 0, 0);
            *reinterpret_cast<float4*>(y_row + gn0) = make_float4(
                acc[0][b] + bv.x + rv.x, acc[1][b] + bv.y + rv.y,
                acc[2][b] + bv.z + rv.z, acc[3][b] + bv.w + rv.w);
        } else {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int gn = gn0 + a;
                if (gn < N) {
                    float v = acc[a][b];
                    if (bias)     v += bias[gn];
                    if (residual) v += residual[ro + gn];
                    y_row[gn] = v;
                }
            }
        }
    }
}

template <typename ScaleT = float>
__global__ __launch_bounds__(256, 4)
void mmq_dp4a_st_affine_q8_64x64x32_kernel(const int8_t* __restrict__ w_qs,
                                           const half2* __restrict__ w_sb,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ residual,
                                           const int8_t* __restrict__ x_qs,
                                           const ScaleT* __restrict__ x_d,
                                           const ScaleT* __restrict__ x_s,
                                           float* __restrict__ y,
                                           int M,
                                           int N,
                                           int K,
                                           int group_size) {
    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x;
    const int ty       = tid >> 4;
    const int tx       = tid & 15;
    const int r0       = ty * 4;
    const int c0       = tx * 4;
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    __shared__ __align__(16) int32_t smW[2][8][68];
    __shared__ __align__(16) int32_t smX[2][8][68];
    __shared__ __align__(16) half2   smWsb[2][64];
    __shared__ __align__(16) float2  smXds[2][64];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    const bool is_w  = (tid < 128);
    const int  ltid  = tid & 127;
    const int  lrow  = ltid >> 1;
    const int  lhalf = ltid & 1;
    const int  kb    = lhalf << 2;
    const int  grow  = (is_w ? n_base : m_base) + lrow;
    const bool v_ld  = is_w ? (grow < N) : (grow < M);

    const int4* base_q4 = v_ld ? reinterpret_cast<const int4*>(
        (is_w ? w_qs : x_qs) + static_cast<size_t>(grow) * static_cast<size_t>(K)) : nullptr;

    const bool    do_sc = (ltid < 64);
    const int     gsc   = (is_w ? n_base : m_base) + ltid;
    const bool    v_sc  = do_sc && (is_w ? (gsc < N) : (gsc < M));
    const half2*  wsb_p = (is_w && v_sc) ? (w_sb + static_cast<size_t>(gsc) * static_cast<size_t>(n_groups)) : nullptr;
    const ScaleT* xd_p  = (!is_w && v_sc) ? (x_d + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;
    const ScaleT* xs_p  = (!is_w && v_sc) ? (x_s + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;

    auto load_blk = [&](int buf, int blk) {
        const int4 q4 = v_ld ? __ldg(&base_q4[(blk << 1) + lhalf]) : make_int4(0, 0, 0, 0);
        if (is_w) {
            smW[buf][kb + 0][lrow] = q4.x; smW[buf][kb + 1][lrow] = q4.y;
            smW[buf][kb + 2][lrow] = q4.z; smW[buf][kb + 3][lrow] = q4.w;
            if (do_sc) smWsb[buf][ltid] = v_sc ? __ldg(&wsb_p[blk >> gs_shift]) : __floats2half2_rn(0.0f, 0.0f);
        } else {
            smX[buf][kb + 0][lrow] = q4.x; smX[buf][kb + 1][lrow] = q4.y;
            smX[buf][kb + 2][lrow] = q4.z; smX[buf][kb + 3][lrow] = q4.w;
            if (do_sc) {
                smXds[buf][ltid] = v_sc
                    ? make_float2(st_to_float(__ldg(&xd_p[blk])), st_to_float(__ldg(&xs_p[blk])))
                    : make_float2(0.0f, 0.0f);
            }
        }
    };

    if (n_blocks <= 0) return;
    load_blk(0, 0);
    __syncthreads();

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        if (blk + 1 < n_blocks) load_blk(nxt, blk + 1);

        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa = *reinterpret_cast<const int4*>(&smW[cur][k][r0]);
            const int4 xv = *reinterpret_cast<const int4*>(&smX[cur][k][c0]);
            dot[0][0] = st_dp4a_i8(wa.x, xv.x, dot[0][0]); dot[0][1] = st_dp4a_i8(wa.x, xv.y, dot[0][1]);
            dot[0][2] = st_dp4a_i8(wa.x, xv.z, dot[0][2]); dot[0][3] = st_dp4a_i8(wa.x, xv.w, dot[0][3]);
            dot[1][0] = st_dp4a_i8(wa.y, xv.x, dot[1][0]); dot[1][1] = st_dp4a_i8(wa.y, xv.y, dot[1][1]);
            dot[1][2] = st_dp4a_i8(wa.y, xv.z, dot[1][2]); dot[1][3] = st_dp4a_i8(wa.y, xv.w, dot[1][3]);
            dot[2][0] = st_dp4a_i8(wa.z, xv.x, dot[2][0]); dot[2][1] = st_dp4a_i8(wa.z, xv.y, dot[2][1]);
            dot[2][2] = st_dp4a_i8(wa.z, xv.z, dot[2][2]); dot[2][3] = st_dp4a_i8(wa.z, xv.w, dot[2][3]);
            dot[3][0] = st_dp4a_i8(wa.w, xv.x, dot[3][0]); dot[3][1] = st_dp4a_i8(wa.w, xv.y, dot[3][1]);
            dot[3][2] = st_dp4a_i8(wa.w, xv.z, dot[3][2]); dot[3][3] = st_dp4a_i8(wa.w, xv.w, dot[3][3]);
        }

        float2 wsb[4], xds[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wsb[i] = __half22float2(smWsb[cur][r0 + i]);
            xds[i] = smXds[cur][c0 + i];
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]) * xds[b].x, wsb[a].x,
                                 fmaf(wsb[a].y, xds[b].y, acc[a][b]));

        if (blk + 1 < n_blocks) __syncthreads();
    }

    const int  gn0   = n_base + r0;
    const bool full4 = ((N & 3) == 0) && ((gn0 & 3) == 0) && (gn0 + 3 < N);
    float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (bias && full4) bv = *reinterpret_cast<const float4*>(bias + gn0);

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int gm = m_base + c0 + b;
        if (gm >= M) continue;
        const size_t ro = static_cast<size_t>(gm) * static_cast<size_t>(N);
        float* y_row = y + ro;
        if (full4) {
            float4 rv = residual ? *reinterpret_cast<const float4*>(residual + ro + gn0) : make_float4(0, 0, 0, 0);
            *reinterpret_cast<float4*>(y_row + gn0) = make_float4(
                acc[0][b] + bv.x + rv.x, acc[1][b] + bv.y + rv.y,
                acc[2][b] + bv.z + rv.z, acc[3][b] + bv.w + rv.w);
        } else {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int gn = gn0 + a;
                if (gn < N) {
                    float v = acc[a][b];
                    if (bias)     v += bias[gn];
                    if (residual) v += residual[ro + gn];
                    y_row[gn] = v;
                }
            }
        }
    }
}

// Skinny small-batch 32(N) x 16(M) x 64(K) __dp4a MMQ (128 threads, 8 CTAs/SM on sm_61!)
template <bool IS_Q4, typename ScaleT = float>
__global__ __launch_bounds__(128, 6)
void mmq_dp4a_st_affine_32x16x64_kernel(const uint8_t* __restrict__ w_u8,
                                        const half2* __restrict__ w_sb,
                                        const float* __restrict__ bias,
                                        const float* __restrict__ residual,
                                        const int8_t* __restrict__ x_qs,
                                        const ScaleT* __restrict__ x_d,
                                        const ScaleT* __restrict__ x_s,
                                        float* __restrict__ y,
                                        int M,
                                        int N,
                                        int K,
                                        int group_size) {
    const int n_base   = blockIdx.x * 32;
    const int m_base   = blockIdx.y * 16;
    const int tid      = threadIdx.x; // 0..127
    const int ty       = tid >> 3;    // 0..15 -> 2 N-rows each
    const int tx       = tid & 7;     // 0..7  -> 2 M-cols each
    const int r0       = ty * 2;
    const int c0       = tx * 2;
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    __shared__ __align__(16) int32_t smW[2][16][36];
    __shared__ __align__(16) int32_t smX[2][16][20];
    __shared__ __align__(16) half2   smWsb[2][2][32];
    __shared__ __align__(16) float2  smXds[2][2][16];

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    auto load_step = [&](int buf, int blk_base) {
        if constexpr (IS_Q4) {
            // tid 0..63 load 32 N-rows x 2 sub-blocks of Q4
            if (tid < 64) {
                const int r  = tid >> 1;
                const int ks = tid & 1;
                const int b  = blk_base + ks;
                const int gn = n_base + r;
                const int ko = ks << 3;
                if (gn < N && b < n_blocks) {
                    const uint4 q = __ldg(reinterpret_cast<const uint4*>(
                        w_u8 + (static_cast<size_t>(gn) * static_cast<size_t>(n_blocks) + b) * 16u));
                    smW[buf][ko + 0][r] = st_u4x4_to_s8x4(q.x & 0x0F0F0F0Fu);
                    smW[buf][ko + 1][r] = st_u4x4_to_s8x4(q.y & 0x0F0F0F0Fu);
                    smW[buf][ko + 2][r] = st_u4x4_to_s8x4(q.z & 0x0F0F0F0Fu);
                    smW[buf][ko + 3][r] = st_u4x4_to_s8x4(q.w & 0x0F0F0F0Fu);
                    smW[buf][ko + 4][r] = st_u4x4_to_s8x4((q.x >> 4) & 0x0F0F0F0Fu);
                    smW[buf][ko + 5][r] = st_u4x4_to_s8x4((q.y >> 4) & 0x0F0F0F0Fu);
                    smW[buf][ko + 6][r] = st_u4x4_to_s8x4((q.z >> 4) & 0x0F0F0F0Fu);
                    smW[buf][ko + 7][r] = st_u4x4_to_s8x4((q.w >> 4) & 0x0F0F0F0Fu);
                    smWsb[buf][ks][r]   = __ldg(&w_sb[static_cast<size_t>(gn) * n_groups + (b >> gs_shift)]);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) smW[buf][ko + k][r] = 0;
                    smWsb[buf][ks][r] = __floats2half2_rn(0.0f, 0.0f);
                }
            }
        } else {
            // All 128 threads load 32 N-rows x 2 sub-blocks x 2 int4 = 128 int4s of Q8
            const int r    = tid >> 2; // 0..31
            const int ks   = (tid >> 1) & 1;
            const int hlf  = tid & 1;
            const int b    = blk_base + ks;
            const int gn   = n_base + r;
            const int ko   = (ks << 3) + (hlf << 2);
            if (gn < N && b < n_blocks) {
                const int4 q4 = __ldg(reinterpret_cast<const int4*>(
                    w_u8 + static_cast<size_t>(gn) * K + (static_cast<size_t>(b) << 5) + (hlf << 4)));
                smW[buf][ko + 0][r] = q4.x; smW[buf][ko + 1][r] = q4.y;
                smW[buf][ko + 2][r] = q4.z; smW[buf][ko + 3][r] = q4.w;
                if (hlf == 0) smWsb[buf][ks][r] = __ldg(&w_sb[static_cast<size_t>(gn) * n_groups + (b >> gs_shift)]);
            } else {
                smW[buf][ko + 0][r] = 0; smW[buf][ko + 1][r] = 0;
                smW[buf][ko + 2][r] = 0; smW[buf][ko + 3][r] = 0;
                if (hlf == 0) smWsb[buf][ks][r] = __floats2half2_rn(0.0f, 0.0f);
            }
        }
        // tid 64..127 load 16 M-toks x 2 sub-blocks x 2 int4 = 64 int4s of X
        if (tid >= 64) {
            const int xt  = tid - 64; // 0..63
            const int c   = xt >> 2;  // 0..15
            const int ks  = (xt >> 1) & 1;
            const int hlf = xt & 1;
            const int b   = blk_base + ks;
            const int gm  = m_base + c;
            const int ko  = (ks << 3) + (hlf << 2);
            if (gm < M && b < n_blocks) {
                const int4 q4 = __ldg(reinterpret_cast<const int4*>(
                    x_qs + static_cast<size_t>(gm) * K + (static_cast<size_t>(b) << 5) + (hlf << 4)));
                smX[buf][ko + 0][c] = q4.x; smX[buf][ko + 1][c] = q4.y;
                smX[buf][ko + 2][c] = q4.z; smX[buf][ko + 3][c] = q4.w;
                if (hlf == 0) {
                    const size_t off = static_cast<size_t>(gm) * n_blocks + b;
                    smXds[buf][ks][c] = make_float2(st_to_float(__ldg(&x_d[off])),
                                                    st_to_float(__ldg(&x_s[off])));
                }
            } else {
                smX[buf][ko + 0][c] = 0; smX[buf][ko + 1][c] = 0;
                smX[buf][ko + 2][c] = 0; smX[buf][ko + 3][c] = 0;
                if (hlf == 0) smXds[buf][ks][c] = make_float2(0.0f, 0.0f);
            }
        }
    };

    const int n_steps = (n_blocks + 1) >> 1;
    if (n_steps <= 0) return;

    load_step(0, 0);
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) load_step(nxt, (step + 1) << 1);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks << 3;
            int d00 = 0, d01 = 0, d10 = 0, d11 = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int w0 = smW[cur][ko + k][r0];
                const int w1 = smW[cur][ko + k][r0 + 1];
                const int x0 = smX[cur][ko + k][c0];
                const int x1 = smX[cur][ko + k][c0 + 1];
                d00 = st_dp4a_i8(w0, x0, d00); d01 = st_dp4a_i8(w0, x1, d01);
                d10 = st_dp4a_i8(w1, x0, d10); d11 = st_dp4a_i8(w1, x1, d11);
            }
            const float2 wsb0 = __half22float2(smWsb[cur][ks][r0]);
            const float2 wsb1 = __half22float2(smWsb[cur][ks][r0 + 1]);
            const float2 xds0 = smXds[cur][ks][c0];
            const float2 xds1 = smXds[cur][ks][c0 + 1];
            acc[0][0] = fmaf(static_cast<float>(d00) * xds0.x, wsb0.x, fmaf(wsb0.y, xds0.y, acc[0][0]));
            acc[0][1] = fmaf(static_cast<float>(d01) * xds1.x, wsb0.x, fmaf(wsb0.y, xds1.y, acc[0][1]));
            acc[1][0] = fmaf(static_cast<float>(d10) * xds0.x, wsb1.x, fmaf(wsb1.y, xds0.y, acc[1][0]));
            acc[1][1] = fmaf(static_cast<float>(d11) * xds1.x, wsb1.x, fmaf(wsb1.y, xds1.y, acc[1][1]));
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int gm = m_base + c0 + b;
        if (gm >= M) continue;
        const size_t ro = static_cast<size_t>(gm) * static_cast<size_t>(N);
        #pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int gn = n_base + r0 + a;
            if (gn < N) {
                float v = acc[a][b];
                if (bias)     v += bias[gn];
                if (residual) v += residual[ro + gn];
                y[ro + gn] = v;
            }
        }
    }
}

// ============================================================================
// 8. Hardware-Parameterized High-Level Drop-In Launch Dispatchers (<25-line Wiring!)
// ============================================================================
inline int choose_st_splitk(const CudaStHwInfo& hw, int out_dim, int in_dim, int block_elems) noexcept {
    const int min_rows = hw.sm_count * 4;
    if (out_dim >= min_rows || in_dim < block_elems * 32) return 1;
    int sk = (min_rows + out_dim - 1) / std::max(1, out_dim);
    sk = std::min(sk, std::max(1, in_dim / (block_elems * 16)));
    sk = std::min(sk, 16);
    return std::max(1, sk);
}

inline void launch_st_quant_gemv(const CudaStQuantWeight& w,
                                 const float*             bias,
                                 const float*             residual,
                                 const int8_t*            x_qs,  // Q8_1 (AffineQ4/Q8)
                                 const float*             x_d,
                                 const float*             x_s,
                                 const float*             x_f32, // FP32 (FP8)
                                 float*                   y,
                                 const CudaStHwInfo&      hw,
                                 float*                   splitk_scratch = nullptr,
                                 size_t                   splitk_scratch_floats = 0,
                                 cudaStream_t             stream = nullptr) {
    constexpr int kWarps = 4;
    const int block_elems = (w.format == StQuantFormat::Fp8E4M3 || w.format == StQuantFormat::Fp8E5M2) ? 16 : 32;
    const int sk = choose_st_splitk(hw, w.out_dim, w.in_dim, block_elems);
    const bool do_sk = (sk > 1 && splitk_scratch &&
                        splitk_scratch_floats >= static_cast<size_t>(sk) * static_cast<size_t>(w.out_dim));

    if (do_sk) {
        const dim3 grid((w.out_dim + kWarps - 1) / kWarps, sk);
        if (w.format == StQuantFormat::AffineQ4) {
            gemv_st_affine_q4_splitk_part_kernel<<<grid, kWarps * 32, 0, stream>>>(
                w.w_u8, w.w_sb, x_qs, x_d, x_s, splitk_scratch, w.out_dim, w.in_dim, w.group_size, sk);
        } else if (w.format == StQuantFormat::AffineQ8) {
            gemv_st_affine_q8_splitk_part_kernel<<<grid, kWarps * 32, 0, stream>>>(
                w.w_i8, w.w_sb, x_qs, x_d, x_s, splitk_scratch, w.out_dim, w.in_dim, w.group_size, sk);
        } else if (w.format == StQuantFormat::Fp8E4M3) {
            gemv_st_fp8_splitk_part_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
                w.w_u8, w.w_sc, x_f32, splitk_scratch, w.out_dim, w.in_dim,
                w.scale_rows, w.scale_cols, w.blk_r, w.blk_c, sk);
        } else if (w.format == StQuantFormat::Fp8E5M2) {
            gemv_st_fp8_splitk_part_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
                w.w_u8, w.w_sc, x_f32, splitk_scratch, w.out_dim, w.in_dim,
                w.scale_rows, w.scale_cols, w.blk_r, w.blk_c, sk);
        }
        gemv_st_splitk_reduce_kernel<<<(w.out_dim + 255) / 256, 256, 0, stream>>>(
            splitk_scratch, bias, residual, y, w.out_dim, sk);
        return;
    }

    const bool use_nr2 = (w.out_dim >= hw.sm_count * kWarps * 8);
    if (use_nr2) {
        const int grid = ((w.out_dim + 1) / 2 + kWarps - 1) / kWarps;
        if (w.format == StQuantFormat::AffineQ4) {
            gemv_st_affine_q4_nr2_kernel<<<grid, kWarps * 32, 0, stream>>>(
                w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
        } else if (w.format == StQuantFormat::AffineQ8) {
            gemv_st_affine_q8_nr2_kernel<<<grid, kWarps * 32, 0, stream>>>(
                w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
        } else if (w.format == StQuantFormat::Fp8E4M3) {
            gemv_st_fp8_nr2_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
                w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
                w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
        } else if (w.format == StQuantFormat::Fp8E5M2) {
            gemv_st_fp8_nr2_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
                w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
                w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
        }
        return;
    }

    const int grid = (w.out_dim + kWarps - 1) / kWarps;
    if (w.format == StQuantFormat::AffineQ4) {
        gemv_st_affine_q4_kernel<<<grid, kWarps * 32, 0, stream>>>(
            w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::AffineQ8) {
        gemv_st_affine_q8_kernel<<<grid, kWarps * 32, 0, stream>>>(
            w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::Fp8E4M3) {
        gemv_st_fp8_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
            w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
            w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    } else if (w.format == StQuantFormat::Fp8E5M2) {
        gemv_st_fp8_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
            w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
            w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    }
}

inline void launch_st_quant_fused_qkv(const CudaStQuantWeight& wq, const float* bq,
                                      const CudaStQuantWeight& wk, const float* bk,
                                      const CudaStQuantWeight& wv, const float* bv,
                                      const int8_t* x_qs, const float* x_d, const float* x_s,
                                      const float* x_f32,
                                      float* yq, float* yk, float* yv,
                                      cudaStream_t stream = nullptr) {
    constexpr int kWarps = 4;
    const int total = wq.out_dim + wk.out_dim + wv.out_dim;
    const int grid  = (total + kWarps - 1) / kWarps;
    if (wq.format == StQuantFormat::AffineQ4) {
        fused_qkv_st_affine_q4_kernel<<<grid, kWarps * 32, 0, stream>>>(
            wq.w_u8, wq.w_sb, bq, wq.out_dim,
            wk.w_u8, wk.w_sb, bk, wk.out_dim,
            wv.w_u8, wv.w_sb, bv, wv.out_dim,
            x_qs, x_d, x_s, yq, yk, yv, wq.in_dim, wq.group_size);
    } else if (wq.format == StQuantFormat::AffineQ8) {
        fused_qkv_st_affine_q8_kernel<<<grid, kWarps * 32, 0, stream>>>(
            wq.w_i8, wq.w_sb, bq, wq.out_dim,
            wk.w_i8, wk.w_sb, bk, wk.out_dim,
            wv.w_i8, wv.w_sb, bv, wv.out_dim,
            x_qs, x_d, x_s, yq, yk, yv, wq.in_dim, wq.group_size);
    } else if (wq.format == StQuantFormat::Fp8E4M3) {
        fused_qkv_st_fp8_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
            wq.w_u8, wq.w_sc, bq, wq.out_dim, wq.scale_rows, wq.scale_cols, wq.blk_r, wq.blk_c,
            wk.w_u8, wk.w_sc, bk, wk.out_dim, wk.scale_rows, wk.scale_cols, wk.blk_r, wk.blk_c,
            wv.w_u8, wv.w_sc, bv, wv.out_dim, wv.scale_rows, wv.scale_cols, wv.blk_r, wv.blk_c,
            x_f32, yq, yk, yv, wq.in_dim);
    } else if (wq.format == StQuantFormat::Fp8E5M2) {
        fused_qkv_st_fp8_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
            wq.w_u8, wq.w_sc, bq, wq.out_dim, wq.scale_rows, wq.scale_cols, wq.blk_r, wq.blk_c,
            wk.w_u8, wk.w_sc, bk, wk.out_dim, wk.scale_rows, wk.scale_cols, wk.blk_r, wk.blk_c,
            wv.w_u8, wv.w_sc, bv, wv.out_dim, wv.scale_rows, wv.scale_cols, wv.blk_r, wv.blk_c,
            x_f32, yq, yk, yv, wq.in_dim);
    }
}

inline void launch_st_quant_fused_gate_up(const CudaStQuantWeight& wg, const float* bg,
                                          const CudaStQuantWeight& wu, const float* bu,
                                          bool is_geglu,
                                          const int8_t* x_qs, const float* x_d, const float* x_s,
                                          const float* x_f32,
                                          float* y,
                                          cudaStream_t stream = nullptr) {
    constexpr int kWarps = 4;
    const int grid = (wg.out_dim + kWarps - 1) / kWarps;
    if (wg.format == StQuantFormat::AffineQ4) {
        if (is_geglu) {
            fused_gate_up_st_affine_q4_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_u8, wg.w_sb, bg, wu.w_u8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        } else {
            fused_gate_up_st_affine_q4_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_u8, wg.w_sb, bg, wu.w_u8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        }
    } else if (wg.format == StQuantFormat::AffineQ8) {
        if (is_geglu) {
            fused_gate_up_st_affine_q8_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_i8, wg.w_sb, bg, wu.w_i8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        } else {
            fused_gate_up_st_affine_q8_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_i8, wg.w_sb, bg, wu.w_i8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        }
    } else if (wg.format == StQuantFormat::Fp8E4M3) {
        if (is_geglu) {
            fused_gate_up_st_fp8_kernel<false, true><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        } else {
            fused_gate_up_st_fp8_kernel<false, false><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        }
    } else if (wg.format == StQuantFormat::Fp8E5M2) {
        if (is_geglu) {
            fused_gate_up_st_fp8_kernel<true, true><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        } else {
            fused_gate_up_st_fp8_kernel<true, false><<<grid, kWarps * 32, 0, stream>>>(
                wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        }
    }
}

inline void launch_st_quant_lmhead_argmax(const CudaStQuantWeight& w,
                                          const float*             bias,
                                          const int8_t*            x_qs,
                                          const float*             x_d,
                                          const float*             x_s,
                                          const float*             x_f32,
                                          const float*             w_scale_ptr,
                                          float                    scale_factor,
                                          float                    softcap,
                                          float*                   scratch_vals,
                                          int32_t*                 scratch_idxs,
                                          int                      max_blocks,
                                          int32_t*                 out_token,
                                          float*                   out_val,
                                          const CudaStHwInfo&      hw,
                                          cudaStream_t             stream = nullptr) {
    constexpr int kWarps = 8;
    const int n_blocks   = std::min(max_blocks, std::max(1, std::min(hw.sm_count * 4, (w.out_dim + kWarps - 1) / kWarps)));
    const size_t q8_smem = static_cast<size_t>(w.in_dim) + static_cast<size_t>(w.in_dim >> 5) * 8u;
    const size_t fp_smem = static_cast<size_t>(w.in_dim) * sizeof(float);
    const bool   use_q8_sm = (q8_smem <= 32768u);
    const bool   use_fp_sm = (fp_smem <= 32768u);

    if (w.format == StQuantFormat::AffineQ4) {
        fused_lmhead_argmax_st_affine_q4_kernel<<<n_blocks, kWarps * 32, use_q8_sm ? q8_smem : 0u, stream>>>(
            w.w_u8, w.w_sb, bias, x_qs, x_d, x_s, w.out_dim, w.in_dim, w.group_size,
            w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_q8_sm);
    } else if (w.format == StQuantFormat::AffineQ8) {
        fused_lmhead_argmax_st_affine_q8_kernel<<<n_blocks, kWarps * 32, use_q8_sm ? q8_smem : 0u, stream>>>(
            w.w_i8, w.w_sb, bias, x_qs, x_d, x_s, w.out_dim, w.in_dim, w.group_size,
            w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_q8_sm);
    } else if (w.format == StQuantFormat::Fp8E4M3) {
        fused_lmhead_argmax_st_fp8_kernel<false><<<n_blocks, kWarps * 32, use_fp_sm ? fp_smem : 0u, stream>>>(
            w.w_u8, w.w_sc, bias, x_f32, w.out_dim, w.in_dim,
            w.scale_rows, w.scale_cols, w.blk_r, w.blk_c,
            w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_fp_sm);
    } else if (w.format == StQuantFormat::Fp8E5M2) {
        fused_lmhead_argmax_st_fp8_kernel<true><<<n_blocks, kWarps * 32, use_fp_sm ? fp_smem : 0u, stream>>>(
            w.w_u8, w.w_sc, bias, x_f32, w.out_dim, w.in_dim,
            w.scale_rows, w.scale_cols, w.blk_r, w.blk_c,
            w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_fp_sm);
    }
    argmax_st_stage2_kernel<<<1, 256, 0, stream>>>(scratch_vals, scratch_idxs, n_blocks, out_token, out_val);
}

inline void launch_st_quant_dequant_rows_to_f16(const CudaStQuantWeight& w,
                                                half*                    dst_f16,
                                                int                      row_start,
                                                int                      n_rows,
                                                cudaStream_t             stream = nullptr) {
    if (n_rows <= 0 || w.in_dim <= 0) return;
    if (w.format == StQuantFormat::AffineQ4) {
        const size_t total_threads = static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim >> 5) * 2u;
        const int    grid          = static_cast<int>((total_threads + 255u) / 256u);
        dequant_st_affine_q4_rows_to_f16_kernel<<<grid, 256, 0, stream>>>(
            w.w_u8, w.w_sb, dst_f16, row_start, n_rows, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::AffineQ8) {
        const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim)) >> 3;
        const int    grid       = static_cast<int>((total_vec8 + 255u) / 256u);
        dequant_st_affine_q8_rows_to_f16_kernel<<<grid, 256, 0, stream>>>(
            w.w_i8, w.w_sb, dst_f16, row_start, n_rows, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::Fp8E4M3) {
        const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim)) >> 3;
        const int    grid       = static_cast<int>((total_vec8 + 255u) / 256u);
        dequant_st_fp8_rows_to_f16_kernel<false><<<grid, 256, 0, stream>>>(
            w.w_u8, w.w_sc, dst_f16, row_start, n_rows, w.in_dim,
            w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    } else if (w.format == StQuantFormat::Fp8E5M2) {
        const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim)) >> 3;
        const int    grid       = static_cast<int>((total_vec8 + 255u) / 256u);
        dequant_st_fp8_rows_to_f16_kernel<true><<<grid, 256, 0, stream>>>(
            w.w_u8, w.w_sc, dst_f16, row_start, n_rows, w.in_dim,
            w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    }
}

template <typename ScaleT = float>
inline void launch_st_quant_mmq_prefill(const CudaStQuantWeight& w,
                                        const float*             bias,
                                        const float*             residual,
                                        const int8_t*            x_qs,
                                        const ScaleT*            x_d,
                                        const ScaleT*            x_s,
                                        float*                   y,
                                        int                      M,
                                        const CudaStHwInfo&      hw,
                                        cudaStream_t             stream = nullptr) {
    const bool has_int8_tc = (hw.cc_major > 7) || (hw.cc_major == 7 && hw.cc_minor >= 5);
    if (w.format == StQuantFormat::AffineQ4) {
        if (has_int8_tc) {
            if (M >= 96 && w.out_dim >= 256) {
                const dim3 grid((w.out_dim + 127) / 128, (M + 127) / 128);
                mmq_tc_st_affine_q4_128x128x64_kernel<ScaleT><<<grid, 256, 0, stream>>>(
                    w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
            } else {
                const dim3 grid((w.out_dim + 63) / 64, (M + 63) / 64);
                mmq_tc_st_affine_q4_64x64x64_kernel<ScaleT><<<grid, 256, 0, stream>>>(
                    w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
            }
        } else if (M <= 16) {
            const dim3 grid((w.out_dim + 31) / 32, (M + 15) / 16);
            mmq_dp4a_st_affine_32x16x64_kernel<true, ScaleT><<<grid, 128, 0, stream>>>(
                w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        } else {
            const dim3 grid((w.out_dim + 63) / 64, (M + 63) / 64);
            mmq_dp4a_st_affine_q4_64x64x32_kernel<ScaleT><<<grid, 256, 0, stream>>>(
                w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        }
    } else if (w.format == StQuantFormat::AffineQ8) {
        if (has_int8_tc) {
            const dim3 grid((w.out_dim + 63) / 64, (M + 63) / 64);
            mmq_tc_st_affine_q8_64x64x32_kernel<ScaleT><<<grid, 256, 0, stream>>>(
                w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        } else if (M <= 16) {
            const dim3 grid((w.out_dim + 31) / 32, (M + 15) / 16);
            mmq_dp4a_st_affine_32x16x64_kernel<false, ScaleT><<<grid, 128, 0, stream>>>(
                w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        } else {
            const dim3 grid((w.out_dim + 63) / 64, (M + 63) / 64);
            mmq_dp4a_st_affine_q8_64x64x32_kernel<ScaleT><<<grid, 256, 0, stream>>>(
                w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        }
    }
}

} // namespace llmoo::cuda_st_quant
