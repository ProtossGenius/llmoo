// FILE_PATH: src/backend/rocm/rocm_safetensors_quant.cuh
// Dedicated Zero-Inflation Quantized Safetensors AMD ROCm / HIP Kernels
// Formats: AffineQ4 (gs=32/64/128), AffineQ8 (gs=32/64/128), FP8 E4M3FN, FP8 E5M2
// Targets: ROCm 7.1 (clang 21), RDNA3 gfx1100 Wave32 (__builtin_amdgcn_sudot4 + INT8 WMMA) & CDNA/RDNA2 (__builtin_amdgcn_sdot4)
// Designed for 100% GGUF VRAM & Prefill/Decode efficiency parity and <25-line backend drop-in wiring.
#pragma once

#include "llmoo/backend/safetensors_quant_pack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llmoo::rocm_st_quant {

using llmoo::st_quant::StQuantDesc;
using llmoo::st_quant::StQuantFormat;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
#define LLMOO_ROCM_ST_HAS_WMMA_I8 1
using st_wmma_v4i32 = int __attribute__((ext_vector_type(4)));
using st_wmma_v8i32 = int __attribute__((ext_vector_type(8)));
#endif

// ============================================================================
// 1. Lightweight GPU Weight View & Hardware Launch Config (Drop-in Backend API)
// ============================================================================
struct RocmStQuantWeight {
    StQuantFormat  format     = StQuantFormat::None;
    const uint8_t* w_u8       = nullptr; // AffineQ4 packed nibbles / FP8 raw bytes
    const int8_t*  w_i8       = nullptr; // AffineQ8 signed int8 (may alias w_u8)
    const __half2* w_sb       = nullptr; // AffineQ4/Q8 per-group half2(sc, bi')
    const __half*  w_sc       = nullptr; // FP8 per-tensor/row/block weight_scale_inv
    int            out_dim    = 0;
    int            in_dim     = 0;
    int            group_size = 128;
    int            scale_rows = 1;
    int            scale_cols = 1;
    int            blk_r      = 1;
    int            blk_c      = 1;

    static RocmStQuantWeight from_desc(const StQuantDesc& d, const void* dev_w, const void* dev_sb) noexcept {
        RocmStQuantWeight w;
        w.format     = d.format;
        w.w_u8       = static_cast<const uint8_t*>(dev_w);
        w.w_i8       = static_cast<const int8_t*>(dev_w);
        w.w_sb       = static_cast<const __half2*>(dev_sb);
        w.w_sc       = static_cast<const __half*>(dev_sb);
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

struct RocmStHwInfo {
    int    cu_count    = 1;
    int    warp_size   = 32;
    size_t l2_bytes    = 4ULL << 20;
    bool   has_wmma_i8 = false;

    static RocmStHwInfo from_device_prop(const hipDeviceProp_t& prop) noexcept {
        RocmStHwInfo hw;
        hw.cu_count    = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 1;
        hw.warp_size   = (prop.warpSize > 0) ? prop.warpSize : 32;
        hw.l2_bytes    = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (4ULL << 20);
        hw.has_wmma_i8 = (std::strstr(prop.gcnArchName, "gfx11") != nullptr ||
                          std::strstr(prop.gcnArchName, "gfx12") != nullptr);
        return hw;
    }
};

// ============================================================================
// 2. Low-Level Wave32 Device Primitives (ROCm 7.1 clang 21 / gfx1100 + CDNA)
// ============================================================================
__device__ __forceinline__ int st_dp4a_i8(int a, int b, int c) {
#if defined(LLMOO_ROCM_ST_HAS_WMMA_I8)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
      defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1011__) || defined(__gfx1012__) || \
      defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const signed char* pa = reinterpret_cast<const signed char*>(&a);
    const signed char* pb = reinterpret_cast<const signed char*>(&b);
    return c + static_cast<int>(pa[0]) * pb[0] + static_cast<int>(pa[1]) * pb[1] +
               static_cast<int>(pa[2]) * pb[2] + static_cast<int>(pa[3]) * pb[3];
#endif
}

__device__ __forceinline__ float st_wave32_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float st_wave32_allreduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, 32));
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

__device__ __forceinline__ int st_u4x4_to_s8x4(uint32_t u4) {
    return static_cast<int>((u4 + 0x78787878u) ^ 0x80808080u);
}

__device__ __forceinline__ int st_gs_shift(int group_size) {
    return (group_size == 128) ? 2 : ((group_size == 64) ? 1 : 0);
}

// Branchless FP8 -> float2 conversion (0 ULP exact on all 254 finite E4M3FN and all 256 E5M2 values!)
template <bool IS_E5M2>
__device__ __forceinline__ float2 st_fp8x2_lo_to_f2_unscaled(uint32_t q4) {
    if constexpr (IS_E5M2) {
#if defined(__AMDGCN__)
        const uint32_t h2 = __builtin_amdgcn_perm(0u, q4, 0x01040004u);
#else
        const uint32_t h2 = ((q4 & 0x000000FFu) << 8) | ((q4 & 0x0000FF00u) << 16);
#endif
        return __half22float2(*reinterpret_cast<const __half2*>(&h2));
    } else {
#if defined(__AMDGCN__)
        const uint32_t p  = __builtin_amdgcn_perm(0u, q4, 0x04010400u);
#else
        const uint32_t p  = (q4 & 0x000000FFu) | ((q4 & 0x0000FF00u) << 8);
#endif
        const uint32_t h2 = ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7);
        return __half22float2(*reinterpret_cast<const __half2*>(&h2));
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ float2 st_fp8x2_hi_to_f2_unscaled(uint32_t q4) {
    if constexpr (IS_E5M2) {
#if defined(__AMDGCN__)
        const uint32_t h2 = __builtin_amdgcn_perm(0u, q4, 0x03040204u);
#else
        const uint32_t h2 = ((q4 & 0x00FF0000u) >> 8) | (q4 & 0xFF000000u);
#endif
        return __half22float2(*reinterpret_cast<const __half2*>(&h2));
    } else {
#if defined(__AMDGCN__)
        const uint32_t p  = __builtin_amdgcn_perm(0u, q4, 0x04030402u);
#else
        const uint32_t p  = ((q4 >> 16) & 0x000000FFu) | ((q4 >> 8) & 0x00FF0000u);
#endif
        const uint32_t h2 = ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7);
        return __half22float2(*reinterpret_cast<const __half2*>(&h2));
    }
}

template <bool IS_E5M2>
__device__ __forceinline__ float st_fp8_scale_factor() {
    return IS_E5M2 ? 1.0f : 256.0f;
}

template <typename T>
__device__ __forceinline__ float st_to_float(T v);
template <> __device__ __forceinline__ float st_to_float<float>(float v)   { return v; }
template <> __device__ __forceinline__ float st_to_float<__half>(__half v) { return __half2float(v); }

// ============================================================================
// 3. Decode (L=1) Wave32 Row Dot-Product Device Primitives
// ============================================================================
__device__ __forceinline__ float dot_row_st_affine_q4_q8_1(const uint8_t* __restrict__ w_qs,
                                                           const __half2* __restrict__ w_sb,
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

    const uint4*   w_row_q4 = reinterpret_cast<const uint4*>(
        w_qs + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 16u);
    const __half2* w_row_sb = w_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*    x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int b = blk_beg + lane; b < b_end; b += 32) {
        const uint4 q  = w_row_q4[b];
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

        const float2 sb = __half22float2(w_row_sb[b >> gs_shift]);
        acc = fmaf(static_cast<float>(dot) * x_d[b], sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), x_s[b], acc));
    }
    return st_wave32_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_st_affine_q8_q8_1(const int8_t* __restrict__ w_qs,
                                                           const __half2* __restrict__ w_sb,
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

    const int4*    w_row_q4 = reinterpret_cast<const int4*>(
        w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half2* w_row_sb = w_sb + static_cast<size_t>(row) * static_cast<size_t>(n_groups);
    const int4*    x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int b = blk_beg + lane; b < b_end; b += 32) {
        const int  hb = b << 1;
        const int4 w0 = w_row_q4[hb];
        const int4 w1 = w_row_q4[hb + 1];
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

        const float2 sb = __half22float2(w_row_sb[b >> gs_shift]);
        acc = fmaf(static_cast<float>(dot) * x_d[b], sb.x, fmaf(sb.y, x_s[b], acc));
    }
    return st_wave32_reduce_sum(acc);
}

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

template <bool IS_E5M2>
__device__ __forceinline__ float dot_row_st_fp8_f32(const uint8_t* __restrict__ w_fp8,
                                                    const __half* __restrict__ w_sc,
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
    const int n_vec = in_dim >> 4;
    const int v_end = (vec_end < 0 || vec_end > n_vec) ? n_vec : vec_end;
    const uint4*  w_row_u4 = reinterpret_cast<const uint4*>(
        w_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const float4* x_f4     = reinterpret_cast<const float4*>(x_f32);
    const int     sr       = (scale_rows <= 1) ? 0 : min(scale_rows - 1, row / max(1, blk_r));
    const __half* sc_row   = w_sc + static_cast<size_t>(sr) * static_cast<size_t>(max(1, scale_cols));
    const float   k_fac    = st_fp8_scale_factor<IS_E5M2>();

    float acc = 0.0f;
    if (scale_cols <= 1) {
        for (int v = vec_beg + lane; v < v_end; v += 32) {
            const int xb = v << 2;
            acc += st_fp8_u4_dot16<IS_E5M2>(w_row_u4[v], x_f4[xb], x_f4[xb + 1], x_f4[xb + 2], x_f4[xb + 3]);
        }
        return st_wave32_reduce_sum(acc) * (__half2float(sc_row[0]) * k_fac);
    } else if ((blk_c & 15) == 0 && blk_c > 0) {
        const int blk_v = blk_c >> 4;
        if ((blk_v & (blk_v - 1)) == 0) {
            const int sh = __ffs(blk_v) - 1;
            for (int v = vec_beg + lane; v < v_end; v += 32) {
                const int   xb   = v << 2;
                const float sub  = st_fp8_u4_dot16<IS_E5M2>(w_row_u4[v], x_f4[xb], x_f4[xb + 1], x_f4[xb + 2], x_f4[xb + 3]);
                const int   sc_i = min(scale_cols - 1, v >> sh);
                acc = fmaf(sub, __half2float(sc_row[sc_i]), acc);
            }
        } else {
            for (int v = vec_beg + lane; v < v_end; v += 32) {
                const int   xb   = v << 2;
                const float sub  = st_fp8_u4_dot16<IS_E5M2>(w_row_u4[v], x_f4[xb], x_f4[xb + 1], x_f4[xb + 2], x_f4[xb + 3]);
                const int   sc_i = min(scale_cols - 1, v / blk_v);
                acc = fmaf(sub, __half2float(sc_row[sc_i]), acc);
            }
        }
        return st_wave32_reduce_sum(acc) * k_fac;
    } else {
        const uint8_t* w_row = w_fp8 + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
        const int c_beg = vec_beg << 4;
        const int c_end = min(in_dim, v_end << 4);
        for (int c = c_beg + lane * 2; c < c_end; c += 64) {
            const uint32_t pair = static_cast<uint32_t>(w_row[c]) | (static_cast<uint32_t>(w_row[c + 1]) << 8);
            const float2   wv   = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(pair);
            const float    s0   = __half2float(sc_row[min(scale_cols - 1, c / max(1, blk_c))]);
            const float    s1   = __half2float(sc_row[min(scale_cols - 1, (c + 1) / max(1, blk_c))]);
            acc = fmaf(wv.x * s0, x_f32[c], fmaf(wv.y * s1, x_f32[c + 1], acc));
        }
        return st_wave32_reduce_sum(acc) * k_fac;
    }
}

// ============================================================================
// 4. Decode (L=1) Wave32 Kernel Suite: GEMV (+4-Row RDNA3 Reuse), Split-K,
//    FusedQKV, FusedGateUp, FusedLMHeadArgmax, and Quantized Embeddings
// ============================================================================

// --- 4a. Single-Matrix GEMV (NR1 & 4-Row/Wave NR4 for RDNA3 GDDR6 saturation) ---
__global__ void gemv_st_affine_q4_kernel(const uint8_t* __restrict__ w_qs,
                                         const __half2* __restrict__ w_sb,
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

__global__ void gemv_st_affine_q4_nr4_kernel(const uint8_t* __restrict__ w_qs,
                                             const __half2* __restrict__ w_sb,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ residual,
                                             const int8_t* __restrict__ x_qs,
                                             const float* __restrict__ x_d,
                                             const float* __restrict__ x_s,
                                             float* __restrict__ y,
                                             int out_dim,
                                             int in_dim,
                                             int group_size) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 4;
    if (row_base >= out_dim) return;
    const int r0 = row_base;
    const int r1 = (row_base + 1 < out_dim) ? (row_base + 1) : r0;
    const int r2 = (row_base + 2 < out_dim) ? (row_base + 2) : r0;
    const int r3 = (row_base + 3 < out_dim) ? (row_base + 3) : r0;

    const int    n_blocks = in_dim >> 5;
    const int    gs_shift = st_gs_shift(group_size);
    const int    n_groups = n_blocks >> gs_shift;
    const size_t w_stride = static_cast<size_t>(n_blocks) * 16u;

    const uint4* w0 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r0) * w_stride);
    const uint4* w1 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r1) * w_stride);
    const uint4* w2 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r2) * w_stride);
    const uint4* w3 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r3) * w_stride);
    const __half2* sb0 = w_sb + static_cast<size_t>(r0) * n_groups;
    const __half2* sb1 = w_sb + static_cast<size_t>(r1) * n_groups;
    const __half2* sb2 = w_sb + static_cast<size_t>(r2) * n_groups;
    const __half2* sb3 = w_sb + static_cast<size_t>(r3) * n_groups;
    const int4*  x_q4  = reinterpret_cast<const int4*>(x_qs);

    auto dot_one = [](uint4 q, const int4& x0, const int4& x1) -> int {
        int d = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
        d     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, d);
        d     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, d);
        d     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, d);
        d     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, d);
        d     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, d);
        d     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, d);
        d     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, d);
        return d;
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb], x1 = x_q4[hb + 1];
        const float xd = x_d[b],   xs = x_s[b];
        const int   g  = b >> gs_shift;

        const float2 s0 = __half22float2(sb0[g]);
        const float2 s1 = __half22float2(sb1[g]);
        const float2 s2 = __half22float2(sb2[g]);
        const float2 s3 = __half22float2(sb3[g]);
        acc0 = fmaf(static_cast<float>(dot_one(w0[b], x0, x1)) * xd, s0.x, fmaf(fmaf(-8.0f, s0.x, s0.y), xs, acc0));
        acc1 = fmaf(static_cast<float>(dot_one(w1[b], x0, x1)) * xd, s1.x, fmaf(fmaf(-8.0f, s1.x, s1.y), xs, acc1));
        acc2 = fmaf(static_cast<float>(dot_one(w2[b], x0, x1)) * xd, s2.x, fmaf(fmaf(-8.0f, s2.x, s2.y), xs, acc2));
        acc3 = fmaf(static_cast<float>(dot_one(w3[b], x0, x1)) * xd, s3.x, fmaf(fmaf(-8.0f, s3.x, s3.y), xs, acc3));
    }
    acc0 = st_wave32_reduce_sum(acc0);
    acc1 = st_wave32_reduce_sum(acc1);
    acc2 = st_wave32_reduce_sum(acc2);
    acc3 = st_wave32_reduce_sum(acc3);
    if (lane == 0) {
        y[r0] = acc0 + (bias ? bias[r0] : 0.0f) + (residual ? residual[r0] : 0.0f);
        if (row_base + 1 < out_dim) y[r1] = acc1 + (bias ? bias[r1] : 0.0f) + (residual ? residual[r1] : 0.0f);
        if (row_base + 2 < out_dim) y[r2] = acc2 + (bias ? bias[r2] : 0.0f) + (residual ? residual[r2] : 0.0f);
        if (row_base + 3 < out_dim) y[r3] = acc3 + (bias ? bias[r3] : 0.0f) + (residual ? residual[r3] : 0.0f);
    }
}

__global__ void gemv_st_affine_q8_kernel(const int8_t* __restrict__ w_qs,
                                         const __half2* __restrict__ w_sb,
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

__global__ void gemv_st_affine_q8_nr4_kernel(const int8_t* __restrict__ w_qs,
                                             const __half2* __restrict__ w_sb,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ residual,
                                             const int8_t* __restrict__ x_qs,
                                             const float* __restrict__ x_d,
                                             const float* __restrict__ x_s,
                                             float* __restrict__ y,
                                             int out_dim,
                                             int in_dim,
                                             int group_size) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 4;
    if (row_base >= out_dim) return;
    const int r0 = row_base;
    const int r1 = (row_base + 1 < out_dim) ? (row_base + 1) : r0;
    const int r2 = (row_base + 2 < out_dim) ? (row_base + 2) : r0;
    const int r3 = (row_base + 3 < out_dim) ? (row_base + 3) : r0;

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const int4* w0 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r0) * in_dim);
    const int4* w1 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r1) * in_dim);
    const int4* w2 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r2) * in_dim);
    const int4* w3 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r3) * in_dim);
    const __half2* sb0 = w_sb + static_cast<size_t>(r0) * n_groups;
    const __half2* sb1 = w_sb + static_cast<size_t>(r1) * n_groups;
    const __half2* sb2 = w_sb + static_cast<size_t>(r2) * n_groups;
    const __half2* sb3 = w_sb + static_cast<size_t>(r3) * n_groups;
    const int4* x_q4   = reinterpret_cast<const int4*>(x_qs);

    auto dot_one = [](const int4& wa, const int4& wb, const int4& x0, const int4& x1) -> int {
        int d = st_dp4a_i8(wa.x, x0.x, 0); d = st_dp4a_i8(wa.y, x0.y, d);
        d     = st_dp4a_i8(wa.z, x0.z, d); d = st_dp4a_i8(wa.w, x0.w, d);
        d     = st_dp4a_i8(wb.x, x1.x, d); d = st_dp4a_i8(wb.y, x1.y, d);
        d     = st_dp4a_i8(wb.z, x1.z, d); d = st_dp4a_i8(wb.w, x1.w, d);
        return d;
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb], x1 = x_q4[hb + 1];
        const float xd = x_d[b],   xs = x_s[b];
        const int   g  = b >> gs_shift;

        const float2 s0 = __half22float2(sb0[g]);
        const float2 s1 = __half22float2(sb1[g]);
        const float2 s2 = __half22float2(sb2[g]);
        const float2 s3 = __half22float2(sb3[g]);
        acc0 = fmaf(static_cast<float>(dot_one(w0[hb], w0[hb + 1], x0, x1)) * xd, s0.x, fmaf(s0.y, xs, acc0));
        acc1 = fmaf(static_cast<float>(dot_one(w1[hb], w1[hb + 1], x0, x1)) * xd, s1.x, fmaf(s1.y, xs, acc1));
        acc2 = fmaf(static_cast<float>(dot_one(w2[hb], w2[hb + 1], x0, x1)) * xd, s2.x, fmaf(s2.y, xs, acc2));
        acc3 = fmaf(static_cast<float>(dot_one(w3[hb], w3[hb + 1], x0, x1)) * xd, s3.x, fmaf(s3.y, xs, acc3));
    }
    acc0 = st_wave32_reduce_sum(acc0);
    acc1 = st_wave32_reduce_sum(acc1);
    acc2 = st_wave32_reduce_sum(acc2);
    acc3 = st_wave32_reduce_sum(acc3);
    if (lane == 0) {
        y[r0] = acc0 + (bias ? bias[r0] : 0.0f) + (residual ? residual[r0] : 0.0f);
        if (row_base + 1 < out_dim) y[r1] = acc1 + (bias ? bias[r1] : 0.0f) + (residual ? residual[r1] : 0.0f);
        if (row_base + 2 < out_dim) y[r2] = acc2 + (bias ? bias[r2] : 0.0f) + (residual ? residual[r2] : 0.0f);
        if (row_base + 3 < out_dim) y[r3] = acc3 + (bias ? bias[r3] : 0.0f) + (residual ? residual[r3] : 0.0f);
    }
}

template <bool IS_E5M2>
__global__ void gemv_st_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                   const __half* __restrict__ w_sc,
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

template <bool IS_E5M2>
__global__ void gemv_st_fp8_nr4_kernel(const uint8_t* __restrict__ w_fp8,
                                       const __half* __restrict__ w_sc,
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
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 4;
    if (row_base >= out_dim) return;
    const int r0 = row_base;
    const int r1 = (row_base + 1 < out_dim) ? (row_base + 1) : r0;
    const int r2 = (row_base + 2 < out_dim) ? (row_base + 2) : r0;
    const int r3 = (row_base + 3 < out_dim) ? (row_base + 3) : r0;

    const int n_vec = in_dim >> 4;
    const uint4*  w0 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r0) * in_dim);
    const uint4*  w1 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r1) * in_dim);
    const uint4*  w2 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r2) * in_dim);
    const uint4*  w3 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(r3) * in_dim);
    const float4* x_f4 = reinterpret_cast<const float4*>(x_f32);

    const int s_c_stride = max(1, scale_cols);
    const __half* sc0 = w_sc + static_cast<size_t>((scale_rows <= 1) ? 0 : min(scale_rows - 1, r0 / max(1, blk_r))) * s_c_stride;
    const __half* sc1 = w_sc + static_cast<size_t>((scale_rows <= 1) ? 0 : min(scale_rows - 1, r1 / max(1, blk_r))) * s_c_stride;
    const __half* sc2 = w_sc + static_cast<size_t>((scale_rows <= 1) ? 0 : min(scale_rows - 1, r2 / max(1, blk_r))) * s_c_stride;
    const __half* sc3 = w_sc + static_cast<size_t>((scale_rows <= 1) ? 0 : min(scale_rows - 1, r3 / max(1, blk_r))) * s_c_stride;
    const float k_fac = st_fp8_scale_factor<IS_E5M2>();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (scale_cols <= 1) {
        for (int v = lane; v < n_vec; v += 32) {
            const int xb = v << 2;
            const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
            acc0 += st_fp8_u4_dot16<IS_E5M2>(w0[v], x0, x1, x2, x3);
            acc1 += st_fp8_u4_dot16<IS_E5M2>(w1[v], x0, x1, x2, x3);
            acc2 += st_fp8_u4_dot16<IS_E5M2>(w2[v], x0, x1, x2, x3);
            acc3 += st_fp8_u4_dot16<IS_E5M2>(w3[v], x0, x1, x2, x3);
        }
        acc0 = st_wave32_reduce_sum(acc0) * (__half2float(sc0[0]) * k_fac);
        acc1 = st_wave32_reduce_sum(acc1) * (__half2float(sc1[0]) * k_fac);
        acc2 = st_wave32_reduce_sum(acc2) * (__half2float(sc2[0]) * k_fac);
        acc3 = st_wave32_reduce_sum(acc3) * (__half2float(sc3[0]) * k_fac);
    } else if ((blk_c & 15) == 0 && blk_c > 0) {
        const int blk_v = blk_c >> 4;
        if ((blk_v & (blk_v - 1)) == 0) {
            const int sh = __ffs(blk_v) - 1;
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v >> sh);
                acc0 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w0[v], x0, x1, x2, x3), __half2float(sc0[sc_i]), acc0);
                acc1 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w1[v], x0, x1, x2, x3), __half2float(sc1[sc_i]), acc1);
                acc2 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w2[v], x0, x1, x2, x3), __half2float(sc2[sc_i]), acc2);
                acc3 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w3[v], x0, x1, x2, x3), __half2float(sc3[sc_i]), acc3);
            }
        } else {
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v / blk_v);
                acc0 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w0[v], x0, x1, x2, x3), __half2float(sc0[sc_i]), acc0);
                acc1 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w1[v], x0, x1, x2, x3), __half2float(sc1[sc_i]), acc1);
                acc2 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w2[v], x0, x1, x2, x3), __half2float(sc2[sc_i]), acc2);
                acc3 = fmaf(st_fp8_u4_dot16<IS_E5M2>(w3[v], x0, x1, x2, x3), __half2float(sc3[sc_i]), acc3);
            }
        }
        acc0 = st_wave32_reduce_sum(acc0) * k_fac;
        acc1 = st_wave32_reduce_sum(acc1) * k_fac;
        acc2 = st_wave32_reduce_sum(acc2) * k_fac;
        acc3 = st_wave32_reduce_sum(acc3) * k_fac;
    } else {
        acc0 = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, r0, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
        acc1 = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, r1, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
        acc2 = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, r2, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
        acc3 = dot_row_st_fp8_f32<IS_E5M2>(w_fp8, w_sc, r3, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane);
    }
    if (lane == 0) {
        y[r0] = acc0 + (bias ? bias[r0] : 0.0f) + (residual ? residual[r0] : 0.0f);
        if (row_base + 1 < out_dim) y[r1] = acc1 + (bias ? bias[r1] : 0.0f) + (residual ? residual[r1] : 0.0f);
        if (row_base + 2 < out_dim) y[r2] = acc2 + (bias ? bias[r2] : 0.0f) + (residual ? residual[r2] : 0.0f);
        if (row_base + 3 < out_dim) y[r3] = acc3 + (bias ? bias[r3] : 0.0f) + (residual ? residual[r3] : 0.0f);
    }
}

// --- 4b. Deterministic Split-K GEMV ---
__global__ void gemv_st_affine_q4_splitk_part_kernel(const uint8_t* __restrict__ w_qs,
                                                     const __half2* __restrict__ w_sb,
                                                     const int8_t* __restrict__ x_qs,
                                                     const float* __restrict__ x_d,
                                                     const float* __restrict__ x_s,
                                                     float* __restrict__ part_out,
                                                     int out_dim, int in_dim, int group_size, int split_k) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk  = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    const int n_blocks = in_dim >> 5;
    const int chunk    = (n_blocks + split_k - 1) / split_k;
    const int b_beg    = sk * chunk;
    const int b_end    = min(n_blocks, b_beg + chunk);
    const float acc    = dot_row_st_affine_q4_q8_1(
        w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane, b_beg, b_end);
    if (lane == 0) part_out[static_cast<size_t>(sk) * out_dim + row] = acc;
}

__global__ void gemv_st_affine_q8_splitk_part_kernel(const int8_t* __restrict__ w_qs,
                                                     const __half2* __restrict__ w_sb,
                                                     const int8_t* __restrict__ x_qs,
                                                     const float* __restrict__ x_d,
                                                     const float* __restrict__ x_s,
                                                     float* __restrict__ part_out,
                                                     int out_dim, int in_dim, int group_size, int split_k) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk  = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    const int n_blocks = in_dim >> 5;
    const int chunk    = (n_blocks + split_k - 1) / split_k;
    const int b_beg    = sk * chunk;
    const int b_end    = min(n_blocks, b_beg + chunk);
    const float acc    = dot_row_st_affine_q8_q8_1(
        w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane, b_beg, b_end);
    if (lane == 0) part_out[static_cast<size_t>(sk) * out_dim + row] = acc;
}

template <bool IS_E5M2>
__global__ void gemv_st_fp8_splitk_part_kernel(const uint8_t* __restrict__ w_fp8,
                                               const __half* __restrict__ w_sc,
                                               const float* __restrict__ x_f32,
                                               float* __restrict__ part_out,
                                               int out_dim, int in_dim,
                                               int scale_rows, int scale_cols, int blk_r, int blk_c,
                                               int split_k) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk  = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    const int n_vec = in_dim >> 4;
    const int chunk = (n_vec + split_k - 1) / split_k;
    const int v_beg = sk * chunk;
    const int v_end = min(n_vec, v_beg + chunk);
    const float acc = dot_row_st_fp8_f32<IS_E5M2>(
        w_fp8, w_sc, row, x_f32, in_dim, scale_rows, scale_cols, blk_r, blk_c, lane, v_beg, v_end);
    if (lane == 0) part_out[static_cast<size_t>(sk) * out_dim + row] = acc;
}

__global__ void gemv_st_splitk_reduce_kernel(const float* __restrict__ part_out,
                                             const float* __restrict__ bias,
                                             const float* __restrict__ residual,
                                             float* __restrict__ y,
                                             int out_dim, int split_k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_dim) return;
    float acc = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        acc += part_out[static_cast<size_t>(sk) * out_dim + row];
    }
    if (bias)     acc += bias[row];
    if (residual) acc += residual[row];
    y[row] = acc;
}

// --- 4c. Fused QKV ---
__global__ void fused_qkv_st_affine_q4_kernel(
    const uint8_t* __restrict__ wq_qs, const __half2* __restrict__ wq_sb, const float* __restrict__ bq, int q_out,
    const uint8_t* __restrict__ wk_qs, const __half2* __restrict__ wk_sb, const float* __restrict__ bk, int k_out,
    const uint8_t* __restrict__ wv_qs, const __half2* __restrict__ wv_sb, const float* __restrict__ bv, int v_out,
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim, int group_size) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g_row >= q_out + k_out + v_out) return;

    const uint8_t* w_qs; const __half2* w_sb; const float* bias; float* out; int row;
    if (g_row < q_out)              { w_qs = wq_qs; w_sb = wq_sb; bias = bq; out = yq; row = g_row; }
    else if (g_row < q_out + k_out) { w_qs = wk_qs; w_sb = wk_sb; bias = bk; out = yk; row = g_row - q_out; }
    else                            { w_qs = wv_qs; w_sb = wv_sb; bias = bv; out = yv; row = g_row - q_out - k_out; }
    const float acc = dot_row_st_affine_q4_q8_1(w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane);
    if (lane == 0) out[row] = bias ? (acc + bias[row]) : acc;
}

__global__ void fused_qkv_st_affine_q8_kernel(
    const int8_t* __restrict__ wq_qs, const __half2* __restrict__ wq_sb, const float* __restrict__ bq, int q_out,
    const int8_t* __restrict__ wk_qs, const __half2* __restrict__ wk_sb, const float* __restrict__ bk, int k_out,
    const int8_t* __restrict__ wv_qs, const __half2* __restrict__ wv_sb, const float* __restrict__ bv, int v_out,
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim, int group_size) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g_row >= q_out + k_out + v_out) return;

    const int8_t* w_qs; const __half2* w_sb; const float* bias; float* out; int row;
    if (g_row < q_out)              { w_qs = wq_qs; w_sb = wq_sb; bias = bq; out = yq; row = g_row; }
    else if (g_row < q_out + k_out) { w_qs = wk_qs; w_sb = wk_sb; bias = bk; out = yk; row = g_row - q_out; }
    else                            { w_qs = wv_qs; w_sb = wv_sb; bias = bv; out = yv; row = g_row - q_out - k_out; }
    const float acc = dot_row_st_affine_q8_q8_1(w_qs, w_sb, row, x_qs, x_d, x_s, in_dim, group_size, lane);
    if (lane == 0) out[row] = bias ? (acc + bias[row]) : acc;
}

template <bool IS_E5M2>
__global__ void fused_qkv_st_fp8_kernel(
    const uint8_t* __restrict__ wq_fp8, const __half* __restrict__ wq_sc, const float* __restrict__ bq, int q_out, int q_sr, int q_sc_c, int q_br, int q_bc,
    const uint8_t* __restrict__ wk_fp8, const __half* __restrict__ wk_sc, const float* __restrict__ bk, int k_out, int k_sr, int k_sc_c, int k_br, int k_bc,
    const uint8_t* __restrict__ wv_fp8, const __half* __restrict__ wv_sc, const float* __restrict__ bv, int v_out, int v_sr, int v_sc_c, int v_br, int v_bc,
    const float* __restrict__ x_f32,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g_row >= q_out + k_out + v_out) return;

    const uint8_t* w_fp8; const __half* w_sc; const float* bias; float* out;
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

// --- 4d. Fused Gate+Up + SwiGLU/GeGLU ---
template <bool IS_GEGLU>
__global__ void fused_gate_up_st_affine_q4_kernel(const uint8_t* __restrict__ wg_qs,
                                                  const __half2* __restrict__ wg_sb,
                                                  const float* __restrict__ bg,
                                                  const uint8_t* __restrict__ wu_qs,
                                                  const __half2* __restrict__ wu_sb,
                                                  const float* __restrict__ bu,
                                                  const int8_t* __restrict__ x_qs,
                                                  const float* __restrict__ x_d,
                                                  const float* __restrict__ x_s,
                                                  float* __restrict__ y,
                                                  int out_dim, int in_dim, int group_size) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const uint4*   rg_q4 = reinterpret_cast<const uint4*>(wg_qs + static_cast<size_t>(row) * n_blocks * 16u);
    const __half2* rg_sb = wg_sb + static_cast<size_t>(row) * n_groups;
    const uint4*   ru_q4 = reinterpret_cast<const uint4*>(wu_qs + static_cast<size_t>(row) * n_blocks * 16u);
    const __half2* ru_sb = wu_sb + static_cast<size_t>(row) * n_groups;
    const int4*    x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb], x1 = x_q4[hb + 1];
        const float xd = x_d[b],   xs = x_s[b];
        const int   g  = b >> gs_shift;

        {
            const uint4 q = rg_q4[b];
            int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
            dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);
            const float2 sb = __half22float2(rg_sb[g]);
            acc_g = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), xs, acc_g));
        }
        {
            const uint4 q = ru_q4[b];
            int dot = st_dp4a_i8(static_cast<int>(q.x & 0x0F0F0F0Fu), x0.x, 0);
            dot     = st_dp4a_i8(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x1.x, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.y & 0x0F0F0F0Fu), x0.y, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x1.y, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.z & 0x0F0F0F0Fu), x0.z, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x1.z, dot);
            dot     = st_dp4a_i8(static_cast<int>(q.w & 0x0F0F0F0Fu), x0.w, dot);
            dot     = st_dp4a_i8(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x1.w, dot);
            const float2 sb = __half22float2(ru_sb[g]);
            acc_u = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(fmaf(-8.0f, sb.x, sb.y), xs, acc_u));
        }
    }
    acc_g = st_wave32_reduce_sum(acc_g);
    acc_u = st_wave32_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? st_gelu_tanh(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

template <bool IS_GEGLU>
__global__ void fused_gate_up_st_affine_q8_kernel(const int8_t* __restrict__ wg_qs,
                                                  const __half2* __restrict__ wg_sb,
                                                  const float* __restrict__ bg,
                                                  const int8_t* __restrict__ wu_qs,
                                                  const __half2* __restrict__ wu_sb,
                                                  const float* __restrict__ bu,
                                                  const int8_t* __restrict__ x_qs,
                                                  const float* __restrict__ x_d,
                                                  const float* __restrict__ x_s,
                                                  float* __restrict__ y,
                                                  int out_dim, int in_dim, int group_size) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    const int4*    rg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * in_dim);
    const __half2* rg_sb = wg_sb + static_cast<size_t>(row) * n_groups;
    const int4*    ru_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * in_dim);
    const __half2* ru_sb = wu_sb + static_cast<size_t>(row) * n_groups;
    const int4*    x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const int   hb = b << 1;
        const int4  x0 = x_q4[hb], x1 = x_q4[hb + 1];
        const float xd = x_d[b],   xs = x_s[b];
        const int   g  = b >> gs_shift;

        {
            const int4 w0 = rg_q4[hb], w1 = rg_q4[hb + 1];
            int dot = st_dp4a_i8(w0.x, x0.x, 0); dot = st_dp4a_i8(w0.y, x0.y, dot);
            dot     = st_dp4a_i8(w0.z, x0.z, dot); dot = st_dp4a_i8(w0.w, x0.w, dot);
            dot     = st_dp4a_i8(w1.x, x1.x, dot); dot = st_dp4a_i8(w1.y, x1.y, dot);
            dot     = st_dp4a_i8(w1.z, x1.z, dot); dot = st_dp4a_i8(w1.w, x1.w, dot);
            const float2 sb = __half22float2(rg_sb[g]);
            acc_g = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(sb.y, xs, acc_g));
        }
        {
            const int4 w0 = ru_q4[hb], w1 = ru_q4[hb + 1];
            int dot = st_dp4a_i8(w0.x, x0.x, 0); dot = st_dp4a_i8(w0.y, x0.y, dot);
            dot     = st_dp4a_i8(w0.z, x0.z, dot); dot = st_dp4a_i8(w0.w, x0.w, dot);
            dot     = st_dp4a_i8(w1.x, x1.x, dot); dot = st_dp4a_i8(w1.y, x1.y, dot);
            dot     = st_dp4a_i8(w1.z, x1.z, dot); dot = st_dp4a_i8(w1.w, x1.w, dot);
            const float2 sb = __half22float2(ru_sb[g]);
            acc_u = fmaf(static_cast<float>(dot) * xd, sb.x, fmaf(sb.y, xs, acc_u));
        }
    }
    acc_g = st_wave32_reduce_sum(acc_g);
    acc_u = st_wave32_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? st_gelu_tanh(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

template <bool IS_E5M2, bool IS_GEGLU>
__global__ void fused_gate_up_st_fp8_kernel(const uint8_t* __restrict__ wg_fp8,
                                            const __half* __restrict__ wg_sc,
                                            const float* __restrict__ bg,
                                            const uint8_t* __restrict__ wu_fp8,
                                            const __half* __restrict__ wu_sc,
                                            const float* __restrict__ bu,
                                            const float* __restrict__ x_f32,
                                            float* __restrict__ y,
                                            int out_dim, int in_dim,
                                            int scale_rows, int scale_cols, int blk_r, int blk_c) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_vec = in_dim >> 4;
    const uint4*  rg_u4 = reinterpret_cast<const uint4*>(wg_fp8 + static_cast<size_t>(row) * in_dim);
    const uint4*  ru_u4 = reinterpret_cast<const uint4*>(wu_fp8 + static_cast<size_t>(row) * in_dim);
    const float4* x_f4  = reinterpret_cast<const float4*>(x_f32);
    const int     sr    = (scale_rows <= 1) ? 0 : min(scale_rows - 1, row / max(1, blk_r));
    const __half* scg   = wg_sc + static_cast<size_t>(sr) * max(1, scale_cols);
    const __half* scu   = wu_sc + static_cast<size_t>(sr) * max(1, scale_cols);
    const float   k_fac = st_fp8_scale_factor<IS_E5M2>();

    float acc_g = 0.0f, acc_u = 0.0f;
    if (scale_cols <= 1) {
        for (int v = lane; v < n_vec; v += 32) {
            const int xb = v << 2;
            const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
            acc_g += st_fp8_u4_dot16<IS_E5M2>(rg_u4[v], x0, x1, x2, x3);
            acc_u += st_fp8_u4_dot16<IS_E5M2>(ru_u4[v], x0, x1, x2, x3);
        }
        acc_g = st_wave32_reduce_sum(acc_g) * (__half2float(scg[0]) * k_fac);
        acc_u = st_wave32_reduce_sum(acc_u) * (__half2float(scu[0]) * k_fac);
    } else if ((blk_c & 15) == 0 && blk_c > 0) {
        const int blk_v = blk_c >> 4;
        if ((blk_v & (blk_v - 1)) == 0) {
            const int sh = __ffs(blk_v) - 1;
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v >> sh);
                acc_g = fmaf(st_fp8_u4_dot16<IS_E5M2>(rg_u4[v], x0, x1, x2, x3), __half2float(scg[sc_i]), acc_g);
                acc_u = fmaf(st_fp8_u4_dot16<IS_E5M2>(ru_u4[v], x0, x1, x2, x3), __half2float(scu[sc_i]), acc_u);
            }
        } else {
            for (int v = lane; v < n_vec; v += 32) {
                const int xb = v << 2;
                const float4 x0 = x_f4[xb], x1 = x_f4[xb + 1], x2 = x_f4[xb + 2], x3 = x_f4[xb + 3];
                const int sc_i = min(scale_cols - 1, v / blk_v);
                acc_g = fmaf(st_fp8_u4_dot16<IS_E5M2>(rg_u4[v], x0, x1, x2, x3), __half2float(scg[sc_i]), acc_g);
                acc_u = fmaf(st_fp8_u4_dot16<IS_E5M2>(ru_u4[v], x0, x1, x2, x3), __half2float(scu[sc_i]), acc_u);
            }
        }
        acc_g = st_wave32_reduce_sum(acc_g) * k_fac;
        acc_u = st_wave32_reduce_sum(acc_u) * k_fac;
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
                                                        const __half2* __restrict__ w_sb,
                                                        const float* __restrict__ bias,
                                                        const int8_t* __restrict__ x_qs,
                                                        const float* __restrict__ x_d,
                                                        const float* __restrict__ x_s,
                                                        int out_dim, int in_dim, int group_size,
                                                        const float* __restrict__ w_scale_ptr,
                                                        float scale_factor, float softcap,
                                                        float* __restrict__ block_vals,
                                                        int32_t* __restrict__ block_idxs,
                                                        bool use_smem_x = false) {
    HIP_DYNAMIC_SHARED(char, sm_raw);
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

    const int   n_waves = blockDim.x >> 5;
    const int   wid     = threadIdx.x >> 5;
    const int   lane    = threadIdx.x & 31;
    const int   stride  = gridDim.x * n_waves;
    const float sc      = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool  hoist   = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_waves + wid; row < out_dim; row += stride) {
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
        for (int w = 0; w < n_waves; ++w) {
            if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) { bv = sw_v[w]; bi = sw_i[w]; }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

__global__ void fused_lmhead_argmax_st_affine_q8_kernel(const int8_t* __restrict__ w_qs,
                                                        const __half2* __restrict__ w_sb,
                                                        const float* __restrict__ bias,
                                                        const int8_t* __restrict__ x_qs,
                                                        const float* __restrict__ x_d,
                                                        const float* __restrict__ x_s,
                                                        int out_dim, int in_dim, int group_size,
                                                        const float* __restrict__ w_scale_ptr,
                                                        float scale_factor, float softcap,
                                                        float* __restrict__ block_vals,
                                                        int32_t* __restrict__ block_idxs,
                                                        bool use_smem_x = false) {
    HIP_DYNAMIC_SHARED(char, sm_raw);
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

    const int   n_waves = blockDim.x >> 5;
    const int   wid     = threadIdx.x >> 5;
    const int   lane    = threadIdx.x & 31;
    const int   stride  = gridDim.x * n_waves;
    const float sc      = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool  hoist   = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_waves + wid; row < out_dim; row += stride) {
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
        for (int w = 0; w < n_waves; ++w) {
            if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) { bv = sw_v[w]; bi = sw_i[w]; }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

template <bool IS_E5M2>
__global__ void fused_lmhead_argmax_st_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                                  const __half* __restrict__ w_sc,
                                                  const float* __restrict__ bias,
                                                  const float* __restrict__ x_f32,
                                                  int out_dim, int in_dim,
                                                  int scale_rows, int scale_cols, int blk_r, int blk_c,
                                                  const float* __restrict__ w_scale_ptr,
                                                  float scale_factor, float softcap,
                                                  float* __restrict__ block_vals,
                                                  int32_t* __restrict__ block_idxs,
                                                  bool use_smem_x = false) {
    HIP_DYNAMIC_SHARED(float, sm_x);
    const float* x_use = x_f32;
    if (use_smem_x) {
        for (int i = threadIdx.x; i < in_dim; i += blockDim.x) sm_x[i] = x_f32[i];
        __syncthreads();
        x_use = sm_x;
    }

    const int   n_waves = blockDim.x >> 5;
    const int   wid     = threadIdx.x >> 5;
    const int   lane    = threadIdx.x & 31;
    const int   stride  = gridDim.x * n_waves;
    const float sc      = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool  hoist   = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_waves + wid; row < out_dim; row += stride) {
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
        for (int w = 0; w < n_waves; ++w) {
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
        const float   v   = block_vals[i];
        const int32_t idx = block_idxs[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down(bv, off, 32);
        const int32_t oi = __shfl_down(bi, off, 32);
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
        float fbv = -FLT_MAX; int32_t fbi = 0;
        for (int w = 0; w < nw; ++w) {
            if (sv[w] > fbv || (sv[w] == fbv && si[w] < fbi)) { fbv = sv[w]; fbi = si[w]; }
        }
        out_token[0] = fbi;
        if (out_val) out_val[0] = fbv;
    }
}

// --- 4f. Quantized Embedding Lookup ---
__global__ void embedding_st_affine_q4_kernel(const uint8_t* __restrict__ w_qs,
                                              const __half2* __restrict__ w_sb,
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
                                              const __half2* __restrict__ w_sb,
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
                                        const __half* __restrict__ w_sc,
                                        const int32_t* __restrict__ tokens,
                                        float* __restrict__ out,
                                        int L, int D, int scale_rows, int scale_cols, int blk_r, int blk_c) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok   = tokens[t];
    const uint8_t b = w_fp8[static_cast<size_t>(tok) * D + c];
    const float2 v2 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(static_cast<uint32_t>(b));
    const int sr    = (scale_rows <= 1) ? 0 : min(scale_rows - 1, tok / max(1, blk_r));
    const int sc    = (scale_cols <= 1) ? 0 : min(scale_cols - 1, c / max(1, blk_c));
    const float sv  = __half2float(w_sc[static_cast<size_t>(sr) * max(1, scale_cols) + sc]) * st_fp8_scale_factor<IS_E5M2>();
    out[static_cast<size_t>(t) * D + c] = v2.x * sv;
}

// ============================================================================
// 5. Prefill (L>1) Vectorized STG.128 Row-Chunked FP16 Dequantizers
//    Feeds 2-stream hipblasGemmEx RDNA3 FP16 WMMA Prefill!
// ============================================================================
__global__ void dequant_st_affine_q4_rows_to_f16_kernel(const uint8_t* __restrict__ w_qs,
                                                        const __half2* __restrict__ w_sb,
                                                        __half* __restrict__ dst_f16,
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
    const int    part         = static_cast<int>(tid & 1u);
    if (bid >= total_blocks) return;

    const int    r     = static_cast<int>(bid / n_blocks);
    const int    b     = static_cast<int>(bid % n_blocks);
    const size_t g_row = static_cast<size_t>(row_start + r);

    const uint2 q2 = *reinterpret_cast<const uint2*>(
        w_qs + (g_row * static_cast<size_t>(n_blocks) + static_cast<size_t>(b)) * 16u + static_cast<size_t>(part) * 8u);
    const float2 sb = __half22float2(w_sb[g_row * static_cast<size_t>(n_groups) + (b >> gs_shift)]);
    const float sc = sb.x, bi = sb.y;

    auto unpack8 = [&](uint32_t w0, uint32_t w1, int sh) -> uint4 {
        const __half2 h0 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh +  0)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh +  8)) & 0xFu) - 8), bi));
        const __half2 h1 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh + 16)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w0 >> (sh + 24)) & 0xFu) - 8), bi));
        const __half2 h2 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh +  0)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh +  8)) & 0xFu) - 8), bi));
        const __half2 h3 = __floats2half2_rn(
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh + 16)) & 0xFu) - 8), bi),
            fmaf(sc, static_cast<float>(static_cast<int>((w1 >> (sh + 24)) & 0xFu) - 8), bi));
        return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2),
                          *reinterpret_cast<const uint32_t*>(&h3));
    };

    __half* out = dst_f16 + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + (static_cast<size_t>(b) << 5);
    reinterpret_cast<uint4*>(out)[part]     = unpack8(q2.x, q2.y, 0);
    reinterpret_cast<uint4*>(out)[part + 2] = unpack8(q2.x, q2.y, 4);
}

__global__ void dequant_st_affine_q8_rows_to_f16_kernel(const int8_t* __restrict__ w_qs,
                                                        const __half2* __restrict__ w_sb,
                                                        __half* __restrict__ dst_f16,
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

    const int2   q8 = *reinterpret_cast<const int2*>(w_qs + src_off);
    const char4  qa = *reinterpret_cast<const char4*>(&q8.x);
    const char4  qb = *reinterpret_cast<const char4*>(&q8.y);
    const float2 sb = __half22float2(w_sb[g_row * static_cast<size_t>(n_groups) + ((c >> 5) >> gs_shift)]);
    const float  sc = sb.x, bi = sb.y;

    const __half2 h0 = __floats2half2_rn(fmaf(sc, static_cast<float>(qa.x), bi), fmaf(sc, static_cast<float>(qa.y), bi));
    const __half2 h1 = __floats2half2_rn(fmaf(sc, static_cast<float>(qa.z), bi), fmaf(sc, static_cast<float>(qa.w), bi));
    const __half2 h2 = __floats2half2_rn(fmaf(sc, static_cast<float>(qb.x), bi), fmaf(sc, static_cast<float>(qb.y), bi));
    const __half2 h3 = __floats2half2_rn(fmaf(sc, static_cast<float>(qb.z), bi), fmaf(sc, static_cast<float>(qb.w), bi));
    reinterpret_cast<uint4*>(dst_f16)[idx8] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

template <bool IS_E5M2>
__global__ void dequant_st_fp8_rows_to_f16_kernel(const uint8_t* __restrict__ w_fp8,
                                                  const __half* __restrict__ w_sc,
                                                  __half* __restrict__ dst_f16,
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
    const uint2  q2     = *reinterpret_cast<const uint2*>(w_fp8 + src);
    const int    sr     = (scale_rows <= 1) ? 0 : min(scale_rows - 1, g_row / max(1, blk_r));
    const __half* sc_row = w_sc + static_cast<size_t>(sr) * static_cast<size_t>(max(1, scale_cols));
    const float  k_fac  = st_fp8_scale_factor<IS_E5M2>();

    const float2 w0 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q2.x);
    const float2 w1 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q2.x);
    const float2 w2 = st_fp8x2_lo_to_f2_unscaled<IS_E5M2>(q2.y);
    const float2 w3 = st_fp8x2_hi_to_f2_unscaled<IS_E5M2>(q2.y);

    if (scale_cols <= 1 || ((blk_c & 7) == 0 && blk_c > 0)) {
        const int   sc_i = (scale_cols <= 1) ? 0 : min(scale_cols - 1, c / blk_c);
        const float sv   = __half2float(sc_row[sc_i]) * k_fac;
        const __half2 h0 = __floats2half2_rn(w0.x * sv, w0.y * sv);
        const __half2 h1 = __floats2half2_rn(w1.x * sv, w1.y * sv);
        const __half2 h2 = __floats2half2_rn(w2.x * sv, w2.y * sv);
        const __half2 h3 = __floats2half2_rn(w3.x * sv, w3.y * sv);
        reinterpret_cast<uint4*>(dst_f16)[idx8] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    } else {
        auto sc_at = [&](int col) -> float {
            return __half2float(sc_row[min(scale_cols - 1, col / max(1, blk_c))]) * k_fac;
        };
        const __half2 h0 = __floats2half2_rn(w0.x * sc_at(c + 0), w0.y * sc_at(c + 1));
        const __half2 h1 = __floats2half2_rn(w1.x * sc_at(c + 2), w1.y * sc_at(c + 3));
        const __half2 h2 = __floats2half2_rn(w2.x * sc_at(c + 4), w2.y * sc_at(c + 5));
        const __half2 h3 = __floats2half2_rn(w3.x * sc_at(c + 6), w3.y * sc_at(c + 7));
        reinterpret_cast<uint4*>(dst_f16)[idx8] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    }
}

// ============================================================================
// 6. Prefill (L>1) RDNA3 gfx1100 INT8 WMMA Zero-Dequant MMQ
//    Uses __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 directly on s_q + bi' * x_s!
//    Double-buffered LDS (~13.8 KB), 1 __syncthreads() per K=32 block!
// ============================================================================
template <typename ScaleT = float>
__global__ __launch_bounds__(256, 2)
void mmq_wmma_st_affine_q4_128x64x32_kernel(const uint8_t* __restrict__ w_qs,
                                            const __half2* __restrict__ w_sb,
                                            const float* __restrict__ bias,
                                            const float* __restrict__ residual,
                                            const int8_t* __restrict__ x_qs,
                                            const ScaleT* __restrict__ x_d,
                                            const ScaleT* __restrict__ x_s,
                                            float* __restrict__ y,
                                            int M, int N, int K, int group_size) {
#if defined(LLMOO_ROCM_ST_HAS_WMMA_I8)
    const int n_base   = blockIdx.x * 128;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x; // 0..255 (8 Wave32s)
    const int wid      = tid >> 5;    // 0..7
    const int lane     = tid & 31;
    const int l16      = lane & 15;
    const int lane_hlf = lane >> 4;   // 0 or 1
    const int wn_base  = (wid >> 1) * 32; // 0..3 -> 32 N-rows each
    const int wm_base  = (wid & 1)  * 32; // 0..1 -> 32 M-toks each
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    __shared__ __align__(16) int4    smW[2][128][2];
    __shared__ __align__(16) int4    smX[2][64][2];
    __shared__ __align__(16) __half2 smWsb[2][128];
    __shared__ __align__(16) float2  smXds[2][64];

    float acc[2][2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[im][in][i] = 0.0f;

    // tid 0..127 load 128 rows of AffineQ4 (1 uint4 + 1 half2 each)
    // tid 128..255 load 64 toks of Q8_1 (2 threads/tok, 1 int4 each; tid 128..191 also load x_d, x_s)
    const bool    is_w  = (tid < 128);
    const int     x_tid = tid - 128;
    const int     x_row = x_tid >> 1;
    const int     x_hlf = x_tid & 1;
    const int     gn_ld = n_base + tid;
    const int     gm_ld = m_base + x_row;
    const bool    w_vld = is_w && (gn_ld < N);
    const bool    x_vld = (!is_w) && (gm_ld < M);
    const bool    x_dsc = (!is_w) && (x_tid < 64);
    const bool    x_vsc = x_dsc && (m_base + x_tid < M);

    const uint4*   w_q4  = w_vld ? reinterpret_cast<const uint4*>(
        w_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(n_blocks) * 16u) : nullptr;
    const __half2* w_sbp = w_vld ? (w_sb + static_cast<size_t>(gn_ld) * static_cast<size_t>(n_groups)) : nullptr;
    const int4*    x_q4  = x_vld ? reinterpret_cast<const int4*>(
        x_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(K)) : nullptr;
    const ScaleT*  x_dp  = x_vsc ? (x_d + static_cast<size_t>(m_base + x_tid) * static_cast<size_t>(n_blocks)) : nullptr;
    const ScaleT*  x_sp  = x_vsc ? (x_s + static_cast<size_t>(m_base + x_tid) * static_cast<size_t>(n_blocks)) : nullptr;

    auto load_blk = [&](int buf, int blk) {
        if (is_w) {
            if (w_vld) {
                const uint4 q = w_q4[blk];
                smW[buf][tid][0] = make_int4(
                    st_u4x4_to_s8x4(q.x & 0x0F0F0F0Fu), st_u4x4_to_s8x4(q.y & 0x0F0F0F0Fu),
                    st_u4x4_to_s8x4(q.z & 0x0F0F0F0Fu), st_u4x4_to_s8x4(q.w & 0x0F0F0F0Fu));
                smW[buf][tid][1] = make_int4(
                    st_u4x4_to_s8x4((q.x >> 4) & 0x0F0F0F0Fu), st_u4x4_to_s8x4((q.y >> 4) & 0x0F0F0F0Fu),
                    st_u4x4_to_s8x4((q.z >> 4) & 0x0F0F0F0Fu), st_u4x4_to_s8x4((q.w >> 4) & 0x0F0F0F0Fu));
                smWsb[buf][tid] = w_sbp[blk >> gs_shift];
            } else {
                smW[buf][tid][0] = make_int4(0, 0, 0, 0);
                smW[buf][tid][1] = make_int4(0, 0, 0, 0);
                smWsb[buf][tid]  = __floats2half2_rn(0.0f, 0.0f);
            }
        } else {
            smX[buf][x_row][x_hlf] = x_vld ? x_q4[(blk << 1) + x_hlf] : make_int4(0, 0, 0, 0);
            if (x_dsc) {
                smXds[buf][x_tid] = x_vsc
                    ? make_float2(st_to_float(x_dp[blk]), st_to_float(x_sp[blk]))
                    : make_float2(0.0f, 0.0f);
            }
        }
    };

    if (n_blocks <= 0) return;
    load_blk(0, 0);
    __syncthreads();

    const st_wmma_v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        if (blk + 1 < n_blocks) load_blk(nxt, blk + 1);

        st_wmma_v4i32 a0_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + l16][0]);
        st_wmma_v4i32 a0_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + l16][1]);
        st_wmma_v4i32 a1_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + 16 + l16][0]);
        st_wmma_v4i32 a1_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + 16 + l16][1]);

        st_wmma_v4i32 b0_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + l16][0]);
        st_wmma_v4i32 b0_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + l16][1]);
        st_wmma_v4i32 b1_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + 16 + l16][0]);
        st_wmma_v4i32 b1_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + 16 + l16][1]);

        st_wmma_v8i32 d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b0_k0, zero8, false);
        d00               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b0_k1, d00,   false);
        st_wmma_v8i32 d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b1_k0, zero8, false);
        d01               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b1_k1, d01,   false);
        st_wmma_v8i32 d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b0_k0, zero8, false);
        d10               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b0_k1, d10,   false);
        st_wmma_v8i32 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b1_k0, zero8, false);
        d11               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b1_k1, d11,   false);

        const float2 xds0 = smXds[cur][wm_base + l16];
        const float2 xds1 = smXds[cur][wm_base + 16 + l16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 wsb0 = __half22float2(smWsb[cur][wn_base + i * 2 + lane_hlf]);
            const float2 wsb1 = __half22float2(smWsb[cur][wn_base + 16 + i * 2 + lane_hlf]);
            acc[0][0][i] = fmaf(static_cast<float>(d00[i]) * xds0.x, wsb0.x, fmaf(wsb0.y, xds0.y, acc[0][0][i]));
            acc[0][1][i] = fmaf(static_cast<float>(d01[i]) * xds1.x, wsb0.x, fmaf(wsb0.y, xds1.y, acc[0][1][i]));
            acc[1][0][i] = fmaf(static_cast<float>(d10[i]) * xds0.x, wsb1.x, fmaf(wsb1.y, xds0.y, acc[1][0][i]));
            acc[1][1][i] = fmaf(static_cast<float>(d11[i]) * xds1.x, wsb1.x, fmaf(wsb1.y, xds1.y, acc[1][1][i]));
        }
        if (blk + 1 < n_blocks) __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int gm = m_base + wm_base + im * 16 + l16;
        if (gm >= M) continue;
        const size_t ro = static_cast<size_t>(gm) * static_cast<size_t>(N);
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gn = n_base + wn_base + in * 16 + i * 2 + lane_hlf;
                if (gn < N) {
                    float v = acc[in][im][i];
                    if (bias)     v += bias[gn];
                    if (residual) v += residual[ro + gn];
                    y[ro + gn] = v;
                }
            }
        }
    }
#else
    (void)w_qs; (void)w_sb; (void)bias; (void)residual;
    (void)x_qs; (void)x_d; (void)x_s; (void)y;
    (void)M; (void)N; (void)K; (void)group_size;
#endif
}

template <typename ScaleT = float>
__global__ __launch_bounds__(256, 2)
void mmq_wmma_st_affine_q8_128x64x32_kernel(const int8_t* __restrict__ w_qs,
                                            const __half2* __restrict__ w_sb,
                                            const float* __restrict__ bias,
                                            const float* __restrict__ residual,
                                            const int8_t* __restrict__ x_qs,
                                            const ScaleT* __restrict__ x_d,
                                            const ScaleT* __restrict__ x_s,
                                            float* __restrict__ y,
                                            int M, int N, int K, int group_size) {
#if defined(LLMOO_ROCM_ST_HAS_WMMA_I8)
    const int n_base   = blockIdx.x * 128;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int l16      = lane & 15;
    const int lane_hlf = lane >> 4;
    const int wn_base  = (wid >> 1) * 32;
    const int wm_base  = (wid & 1)  * 32;
    const int n_blocks = K >> 5;
    const int gs_shift = st_gs_shift(group_size);
    const int n_groups = n_blocks >> gs_shift;

    __shared__ __align__(16) int4    smW[2][128][2];
    __shared__ __align__(16) int4    smX[2][64][2];
    __shared__ __align__(16) __half2 smWsb[2][128];
    __shared__ __align__(16) float2  smXds[2][64];

    float acc[2][2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[im][in][i] = 0.0f;

    const int w_row  = tid >> 1; // 0..127
    const int w_hlf  = tid & 1;
    const int gn_ld  = n_base + w_row;
    const int gm_ld  = m_base + (tid >> 1);
    const int4* w_q4 = (gn_ld < N)
        ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gn_ld) * K) : nullptr;
    const int4* x_q4 = (tid < 128 && gm_ld < M)
        ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(gm_ld) * K) : nullptr;

    auto load_blk = [&](int buf, int blk) {
        const int hb = (blk << 1) + w_hlf;
        smW[buf][w_row][w_hlf] = w_q4 ? w_q4[hb] : make_int4(0, 0, 0, 0);
        if (tid < 128) {
            smX[buf][w_row][w_hlf] = x_q4 ? x_q4[hb] : make_int4(0, 0, 0, 0);
            smWsb[buf][tid] = (n_base + tid < N)
                ? w_sb[static_cast<size_t>(n_base + tid) * n_groups + (blk >> gs_shift)]
                : __floats2half2_rn(0.0f, 0.0f);
        } else if (tid < 192) {
            const int sm = tid - 128;
            const int gm = m_base + sm;
            if (gm < M) {
                const size_t off = static_cast<size_t>(gm) * n_blocks + blk;
                smXds[buf][sm] = make_float2(st_to_float(x_d[off]), st_to_float(x_s[off]));
            } else {
                smXds[buf][sm] = make_float2(0.0f, 0.0f);
            }
        }
    };

    if (n_blocks <= 0) return;
    load_blk(0, 0);
    __syncthreads();

    const st_wmma_v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur = blk & 1;
        const int nxt = cur ^ 1;
        if (blk + 1 < n_blocks) load_blk(nxt, blk + 1);

        st_wmma_v4i32 a0_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + l16][0]);
        st_wmma_v4i32 a0_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + l16][1]);
        st_wmma_v4i32 a1_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + 16 + l16][0]);
        st_wmma_v4i32 a1_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smW[cur][wn_base + 16 + l16][1]);

        st_wmma_v4i32 b0_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + l16][0]);
        st_wmma_v4i32 b0_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + l16][1]);
        st_wmma_v4i32 b1_k0 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + 16 + l16][0]);
        st_wmma_v4i32 b1_k1 = *reinterpret_cast<const st_wmma_v4i32*>(&smX[cur][wm_base + 16 + l16][1]);

        st_wmma_v8i32 d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b0_k0, zero8, false);
        d00               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b0_k1, d00,   false);
        st_wmma_v8i32 d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b1_k0, zero8, false);
        d01               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b1_k1, d01,   false);
        st_wmma_v8i32 d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b0_k0, zero8, false);
        d10               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b0_k1, d10,   false);
        st_wmma_v8i32 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b1_k0, zero8, false);
        d11               = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b1_k1, d11,   false);

        const float2 xds0 = smXds[cur][wm_base + l16];
        const float2 xds1 = smXds[cur][wm_base + 16 + l16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 wsb0 = __half22float2(smWsb[cur][wn_base + i * 2 + lane_hlf]);
            const float2 wsb1 = __half22float2(smWsb[cur][wn_base + 16 + i * 2 + lane_hlf]);
            acc[0][0][i] = fmaf(static_cast<float>(d00[i]) * xds0.x, wsb0.x, fmaf(wsb0.y, xds0.y, acc[0][0][i]));
            acc[0][1][i] = fmaf(static_cast<float>(d01[i]) * xds1.x, wsb0.x, fmaf(wsb0.y, xds1.y, acc[0][1][i]));
            acc[1][0][i] = fmaf(static_cast<float>(d10[i]) * xds0.x, wsb1.x, fmaf(wsb1.y, xds0.y, acc[1][0][i]));
            acc[1][1][i] = fmaf(static_cast<float>(d11[i]) * xds1.x, wsb1.x, fmaf(wsb1.y, xds1.y, acc[1][1][i]));
        }
        if (blk + 1 < n_blocks) __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int gm = m_base + wm_base + im * 16 + l16;
        if (gm >= M) continue;
        const size_t ro = static_cast<size_t>(gm) * static_cast<size_t>(N);
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gn = n_base + wn_base + in * 16 + i * 2 + lane_hlf;
                if (gn < N) {
                    float v = acc[in][im][i];
                    if (bias)     v += bias[gn];
                    if (residual) v += residual[ro + gn];
                    y[ro + gn] = v;
                }
            }
        }
    }
#else
    (void)w_qs; (void)w_sb; (void)bias; (void)residual;
    (void)x_qs; (void)x_d; (void)x_s; (void)y;
    (void)M; (void)N; (void)K; (void)group_size;
#endif
}

// Generic sdot4/sudot4 64x64x32 MMQ fallback for non-WMMA AMD GPUs (gfx9/gfx10)
template <bool IS_Q4, typename ScaleT = float>
__global__ __launch_bounds__(256, 2)
void mmq_dp4a_st_affine_64x64x32_kernel(const uint8_t* __restrict__ w_u8,
                                        const __half2* __restrict__ w_sb,
                                        const float* __restrict__ bias,
                                        const float* __restrict__ residual,
                                        const int8_t* __restrict__ x_qs,
                                        const ScaleT* __restrict__ x_d,
                                        const ScaleT* __restrict__ x_s,
                                        float* __restrict__ y,
                                        int M, int N, int K, int group_size) {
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

    __shared__ __align__(16) int32_t smW[8][68];
    __shared__ __align__(16) int32_t smX[8][68];
    __shared__ __align__(16) __half2 smWsb[64];
    __shared__ __align__(16) float2  smXds[64];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    for (int blk = 0; blk < n_blocks; ++blk) {
        if constexpr (IS_Q4) {
            if (tid < 64) {
                const int gn = n_base + tid;
                if (gn < N) {
                    const uint4 q = *reinterpret_cast<const uint4*>(
                        w_u8 + (static_cast<size_t>(gn) * n_blocks + blk) * 16u);
                    smW[0][tid] = st_u4x4_to_s8x4(q.x & 0x0F0F0F0Fu);
                    smW[1][tid] = st_u4x4_to_s8x4(q.y & 0x0F0F0F0Fu);
                    smW[2][tid] = st_u4x4_to_s8x4(q.z & 0x0F0F0F0Fu);
                    smW[3][tid] = st_u4x4_to_s8x4(q.w & 0x0F0F0F0Fu);
                    smW[4][tid] = st_u4x4_to_s8x4((q.x >> 4) & 0x0F0F0F0Fu);
                    smW[5][tid] = st_u4x4_to_s8x4((q.y >> 4) & 0x0F0F0F0Fu);
                    smW[6][tid] = st_u4x4_to_s8x4((q.z >> 4) & 0x0F0F0F0Fu);
                    smW[7][tid] = st_u4x4_to_s8x4((q.w >> 4) & 0x0F0F0F0Fu);
                    smWsb[tid]  = w_sb[static_cast<size_t>(gn) * n_groups + (blk >> gs_shift)];
                } else {
                    for (int k = 0; k < 8; ++k) smW[k][tid] = 0;
                    smWsb[tid] = __floats2half2_rn(0.0f, 0.0f);
                }
            }
        } else {
            if (tid < 128) {
                const int lrow = tid >> 1, lhlf = tid & 1, kb = lhlf << 2;
                const int gn = n_base + lrow;
                const int4 q4 = (gn < N) ? *reinterpret_cast<const int4*>(
                    w_u8 + static_cast<size_t>(gn) * K + (static_cast<size_t>(blk) << 5) + (lhlf << 4)) : make_int4(0, 0, 0, 0);
                smW[kb + 0][lrow] = q4.x; smW[kb + 1][lrow] = q4.y;
                smW[kb + 2][lrow] = q4.z; smW[kb + 3][lrow] = q4.w;
                if (tid < 64) {
                    smWsb[tid] = (n_base + tid < N)
                        ? w_sb[static_cast<size_t>(n_base + tid) * n_groups + (blk >> gs_shift)]
                        : __floats2half2_rn(0.0f, 0.0f);
                }
            }
        }
        if (tid >= 128) {
            const int xt = tid - 128, lrow = xt >> 1, lhlf = xt & 1, kb = lhlf << 2;
            const int gm = m_base + lrow;
            const int4 q4 = (gm < M) ? *reinterpret_cast<const int4*>(
                x_qs + static_cast<size_t>(gm) * K + (static_cast<size_t>(blk) << 5) + (lhlf << 4)) : make_int4(0, 0, 0, 0);
            smX[kb + 0][lrow] = q4.x; smX[kb + 1][lrow] = q4.y;
            smX[kb + 2][lrow] = q4.z; smX[kb + 3][lrow] = q4.w;
            if (xt < 64) {
                const int gsc = m_base + xt;
                if (gsc < M) {
                    const size_t off = static_cast<size_t>(gsc) * n_blocks + blk;
                    smXds[xt] = make_float2(st_to_float(x_d[off]), st_to_float(x_s[off]));
                } else {
                    smXds[xt] = make_float2(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa = *reinterpret_cast<const int4*>(&smW[k][r0]);
            const int4 xv = *reinterpret_cast<const int4*>(&smX[k][c0]);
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
            wsb[i] = __half22float2(smWsb[r0 + i]);
            xds[i] = smXds[c0 + i];
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]) * xds[b].x, wsb[a].x,
                                 fmaf(wsb[a].y, xds[b].y, acc[a][b]));
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int gm = m_base + c0 + b;
        if (gm >= M) continue;
        const size_t ro = static_cast<size_t>(gm) * static_cast<size_t>(N);
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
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
// 7. Hardware-Parameterized High-Level Drop-In Launch Dispatchers (<25-line Wiring!)
// ============================================================================
inline int choose_st_splitk(const RocmStHwInfo& hw, int out_dim, int in_dim, int block_elems) noexcept {
    const int min_rows = hw.cu_count * 4;
    if (out_dim >= min_rows || in_dim < block_elems * 32) return 1;
    int sk = (min_rows + out_dim - 1) / std::max(1, out_dim);
    sk = std::min(sk, std::max(1, in_dim / (block_elems * 16)));
    sk = std::min(sk, 16);
    return std::max(1, sk);
}

inline void launch_st_quant_gemv(const RocmStQuantWeight& w,
                                 const float*             bias,
                                 const float*             residual,
                                 const int8_t*            x_qs,
                                 const float*             x_d,
                                 const float*             x_s,
                                 const float*             x_f32,
                                 float*                   y,
                                 const RocmStHwInfo&      hw,
                                 float*                   splitk_scratch = nullptr,
                                 size_t                   splitk_scratch_floats = 0,
                                 hipStream_t              stream = nullptr) {
    constexpr int kWaves = 4;
    const int block_elems = (w.format == StQuantFormat::Fp8E4M3 || w.format == StQuantFormat::Fp8E5M2) ? 16 : 32;
    const int sk = choose_st_splitk(hw, w.out_dim, w.in_dim, block_elems);
    const bool do_sk = (sk > 1 && splitk_scratch &&
                        splitk_scratch_floats >= static_cast<size_t>(sk) * static_cast<size_t>(w.out_dim));

    if (do_sk) {
        const dim3 grid((w.out_dim + kWaves - 1) / kWaves, sk);
        if (w.format == StQuantFormat::AffineQ4) {
            hipLaunchKernelGGL(gemv_st_affine_q4_splitk_part_kernel, grid, kWaves * 32, 0, stream,
                               w.w_u8, w.w_sb, x_qs, x_d, x_s, splitk_scratch, w.out_dim, w.in_dim, w.group_size, sk);
        } else if (w.format == StQuantFormat::AffineQ8) {
            hipLaunchKernelGGL(gemv_st_affine_q8_splitk_part_kernel, grid, kWaves * 32, 0, stream,
                               w.w_i8, w.w_sb, x_qs, x_d, x_s, splitk_scratch, w.out_dim, w.in_dim, w.group_size, sk);
        } else if (w.format == StQuantFormat::Fp8E4M3) {
            hipLaunchKernelGGL((gemv_st_fp8_splitk_part_kernel<false>), grid, kWaves * 32, 0, stream,
                               w.w_u8, w.w_sc, x_f32, splitk_scratch, w.out_dim, w.in_dim,
                               w.scale_rows, w.scale_cols, w.blk_r, w.blk_c, sk);
        } else if (w.format == StQuantFormat::Fp8E5M2) {
            hipLaunchKernelGGL((gemv_st_fp8_splitk_part_kernel<true>), grid, kWaves * 32, 0, stream,
                               w.w_u8, w.w_sc, x_f32, splitk_scratch, w.out_dim, w.in_dim,
                               w.scale_rows, w.scale_cols, w.blk_r, w.blk_c, sk);
        }
        hipLaunchKernelGGL(gemv_st_splitk_reduce_kernel, (w.out_dim + 255) / 256, 256, 0, stream,
                           splitk_scratch, bias, residual, y, w.out_dim, sk);
        return;
    }

    // Use 4-row/wave activation reuse only when out_dim is large enough to saturate all CUs;
    // for AffineQ4 (0.53B/w, lower per-row DRAM traffic), NR1 preserves 4x higher wave occupancy on medium shapes!
    const bool use_nr4 = (w.format == StQuantFormat::AffineQ4)
                             ? (w.out_dim >= hw.cu_count * kWaves * 64)
                             : (w.out_dim >= hw.cu_count * kWaves * 16);
    if (use_nr4) {
        const int grid = ((w.out_dim + 3) / 4 + kWaves - 1) / kWaves;
        if (w.format == StQuantFormat::AffineQ4) {
            hipLaunchKernelGGL(gemv_st_affine_q4_nr4_kernel, grid, kWaves * 32, 0, stream,
                               w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
        } else if (w.format == StQuantFormat::AffineQ8) {
            hipLaunchKernelGGL(gemv_st_affine_q8_nr4_kernel, grid, kWaves * 32, 0, stream,
                               w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
        } else if (w.format == StQuantFormat::Fp8E4M3) {
            hipLaunchKernelGGL((gemv_st_fp8_nr4_kernel<false>), grid, kWaves * 32, 0, stream,
                               w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
                               w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
        } else if (w.format == StQuantFormat::Fp8E5M2) {
            hipLaunchKernelGGL((gemv_st_fp8_nr4_kernel<true>), grid, kWaves * 32, 0, stream,
                               w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
                               w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
        }
        return;
    }

    const int grid = (w.out_dim + kWaves - 1) / kWaves;
    if (w.format == StQuantFormat::AffineQ4) {
        hipLaunchKernelGGL(gemv_st_affine_q4_kernel, grid, kWaves * 32, 0, stream,
                           w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::AffineQ8) {
        hipLaunchKernelGGL(gemv_st_affine_q8_kernel, grid, kWaves * 32, 0, stream,
                           w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, w.out_dim, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::Fp8E4M3) {
        hipLaunchKernelGGL((gemv_st_fp8_kernel<false>), grid, kWaves * 32, 0, stream,
                           w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
                           w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    } else if (w.format == StQuantFormat::Fp8E5M2) {
        hipLaunchKernelGGL((gemv_st_fp8_kernel<true>), grid, kWaves * 32, 0, stream,
                           w.w_u8, w.w_sc, bias, residual, x_f32, y, w.out_dim, w.in_dim,
                           w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    }
}

inline void launch_st_quant_fused_qkv(const RocmStQuantWeight& wq, const float* bq,
                                      const RocmStQuantWeight& wk, const float* bk,
                                      const RocmStQuantWeight& wv, const float* bv,
                                      const int8_t* x_qs, const float* x_d, const float* x_s,
                                      const float* x_f32,
                                      float* yq, float* yk, float* yv,
                                      hipStream_t stream = nullptr) {
    constexpr int kWaves = 4;
    const int total = wq.out_dim + wk.out_dim + wv.out_dim;
    const int grid  = (total + kWaves - 1) / kWaves;
    if (wq.format == StQuantFormat::AffineQ4) {
        hipLaunchKernelGGL(fused_qkv_st_affine_q4_kernel, grid, kWaves * 32, 0, stream,
                           wq.w_u8, wq.w_sb, bq, wq.out_dim,
                           wk.w_u8, wk.w_sb, bk, wk.out_dim,
                           wv.w_u8, wv.w_sb, bv, wv.out_dim,
                           x_qs, x_d, x_s, yq, yk, yv, wq.in_dim, wq.group_size);
    } else if (wq.format == StQuantFormat::AffineQ8) {
        hipLaunchKernelGGL(fused_qkv_st_affine_q8_kernel, grid, kWaves * 32, 0, stream,
                           wq.w_i8, wq.w_sb, bq, wq.out_dim,
                           wk.w_i8, wk.w_sb, bk, wk.out_dim,
                           wv.w_i8, wv.w_sb, bv, wv.out_dim,
                           x_qs, x_d, x_s, yq, yk, yv, wq.in_dim, wq.group_size);
    } else if (wq.format == StQuantFormat::Fp8E4M3) {
        hipLaunchKernelGGL((fused_qkv_st_fp8_kernel<false>), grid, kWaves * 32, 0, stream,
                           wq.w_u8, wq.w_sc, bq, wq.out_dim, wq.scale_rows, wq.scale_cols, wq.blk_r, wq.blk_c,
                           wk.w_u8, wk.w_sc, bk, wk.out_dim, wk.scale_rows, wk.scale_cols, wk.blk_r, wk.blk_c,
                           wv.w_u8, wv.w_sc, bv, wv.out_dim, wv.scale_rows, wv.scale_cols, wv.blk_r, wv.blk_c,
                           x_f32, yq, yk, yv, wq.in_dim);
    } else if (wq.format == StQuantFormat::Fp8E5M2) {
        hipLaunchKernelGGL((fused_qkv_st_fp8_kernel<true>), grid, kWaves * 32, 0, stream,
                           wq.w_u8, wq.w_sc, bq, wq.out_dim, wq.scale_rows, wq.scale_cols, wq.blk_r, wq.blk_c,
                           wk.w_u8, wk.w_sc, bk, wk.out_dim, wk.scale_rows, wk.scale_cols, wk.blk_r, wk.blk_c,
                           wv.w_u8, wv.w_sc, bv, wv.out_dim, wv.scale_rows, wv.scale_cols, wv.blk_r, wv.blk_c,
                           x_f32, yq, yk, yv, wq.in_dim);
    }
}

inline void launch_st_quant_fused_gate_up(const RocmStQuantWeight& wg, const float* bg,
                                          const RocmStQuantWeight& wu, const float* bu,
                                          bool is_geglu,
                                          const int8_t* x_qs, const float* x_d, const float* x_s,
                                          const float* x_f32,
                                          float* y,
                                          hipStream_t stream = nullptr) {
    constexpr int kWaves = 4;
    const int grid = (wg.out_dim + kWaves - 1) / kWaves;
    if (wg.format == StQuantFormat::AffineQ4) {
        if (is_geglu) {
            hipLaunchKernelGGL((fused_gate_up_st_affine_q4_kernel<true>), grid, kWaves * 32, 0, stream,
                               wg.w_u8, wg.w_sb, bg, wu.w_u8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        } else {
            hipLaunchKernelGGL((fused_gate_up_st_affine_q4_kernel<false>), grid, kWaves * 32, 0, stream,
                               wg.w_u8, wg.w_sb, bg, wu.w_u8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        }
    } else if (wg.format == StQuantFormat::AffineQ8) {
        if (is_geglu) {
            hipLaunchKernelGGL((fused_gate_up_st_affine_q8_kernel<true>), grid, kWaves * 32, 0, stream,
                               wg.w_i8, wg.w_sb, bg, wu.w_i8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        } else {
            hipLaunchKernelGGL((fused_gate_up_st_affine_q8_kernel<false>), grid, kWaves * 32, 0, stream,
                               wg.w_i8, wg.w_sb, bg, wu.w_i8, wu.w_sb, bu, x_qs, x_d, x_s, y, wg.out_dim, wg.in_dim, wg.group_size);
        }
    } else if (wg.format == StQuantFormat::Fp8E4M3) {
        if (is_geglu) {
            hipLaunchKernelGGL((fused_gate_up_st_fp8_kernel<false, true>), grid, kWaves * 32, 0, stream,
                               wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                               wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        } else {
            hipLaunchKernelGGL((fused_gate_up_st_fp8_kernel<false, false>), grid, kWaves * 32, 0, stream,
                               wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                               wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        }
    } else if (wg.format == StQuantFormat::Fp8E5M2) {
        if (is_geglu) {
            hipLaunchKernelGGL((fused_gate_up_st_fp8_kernel<true, true>), grid, kWaves * 32, 0, stream,
                               wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                               wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        } else {
            hipLaunchKernelGGL((fused_gate_up_st_fp8_kernel<true, false>), grid, kWaves * 32, 0, stream,
                               wg.w_u8, wg.w_sc, bg, wu.w_u8, wu.w_sc, bu, x_f32, y,
                               wg.out_dim, wg.in_dim, wg.scale_rows, wg.scale_cols, wg.blk_r, wg.blk_c);
        }
    }
}

inline void launch_st_quant_lmhead_argmax(const RocmStQuantWeight& w,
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
                                          const RocmStHwInfo&      hw,
                                          hipStream_t              stream = nullptr) {
    constexpr int kWaves = 8;
    const int n_blocks   = std::min(max_blocks, std::max(1, std::min(hw.cu_count * 4, (w.out_dim + kWaves - 1) / kWaves)));
    const size_t q8_smem = static_cast<size_t>(w.in_dim) + static_cast<size_t>(w.in_dim >> 5) * 8u;
    const size_t fp_smem = static_cast<size_t>(w.in_dim) * sizeof(float);
    const bool   use_q8_sm = (q8_smem <= 32768u);
    const bool   use_fp_sm = (fp_smem <= 32768u);

    if (w.format == StQuantFormat::AffineQ4) {
        hipLaunchKernelGGL(fused_lmhead_argmax_st_affine_q4_kernel, n_blocks, kWaves * 32, use_q8_sm ? q8_smem : 0u, stream,
                           w.w_u8, w.w_sb, bias, x_qs, x_d, x_s, w.out_dim, w.in_dim, w.group_size,
                           w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_q8_sm);
    } else if (w.format == StQuantFormat::AffineQ8) {
        hipLaunchKernelGGL(fused_lmhead_argmax_st_affine_q8_kernel, n_blocks, kWaves * 32, use_q8_sm ? q8_smem : 0u, stream,
                           w.w_i8, w.w_sb, bias, x_qs, x_d, x_s, w.out_dim, w.in_dim, w.group_size,
                           w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_q8_sm);
    } else if (w.format == StQuantFormat::Fp8E4M3) {
        hipLaunchKernelGGL((fused_lmhead_argmax_st_fp8_kernel<false>), n_blocks, kWaves * 32, use_fp_sm ? fp_smem : 0u, stream,
                           w.w_u8, w.w_sc, bias, x_f32, w.out_dim, w.in_dim,
                           w.scale_rows, w.scale_cols, w.blk_r, w.blk_c,
                           w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_fp_sm);
    } else if (w.format == StQuantFormat::Fp8E5M2) {
        hipLaunchKernelGGL((fused_lmhead_argmax_st_fp8_kernel<true>), n_blocks, kWaves * 32, use_fp_sm ? fp_smem : 0u, stream,
                           w.w_u8, w.w_sc, bias, x_f32, w.out_dim, w.in_dim,
                           w.scale_rows, w.scale_cols, w.blk_r, w.blk_c,
                           w_scale_ptr, scale_factor, softcap, scratch_vals, scratch_idxs, use_fp_sm);
    }
    hipLaunchKernelGGL(argmax_st_stage2_kernel, 1, 256, 0, stream, scratch_vals, scratch_idxs, n_blocks, out_token, out_val);
}

inline void launch_st_quant_dequant_rows_to_f16(const RocmStQuantWeight& w,
                                                __half*                  dst_f16,
                                                int                      row_start,
                                                int                      n_rows,
                                                hipStream_t              stream = nullptr) {
    if (n_rows <= 0 || w.in_dim <= 0) return;
    if (w.format == StQuantFormat::AffineQ4) {
        const size_t total_threads = static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim >> 5) * 2u;
        const int    grid          = static_cast<int>((total_threads + 255u) / 256u);
        hipLaunchKernelGGL(dequant_st_affine_q4_rows_to_f16_kernel, grid, 256, 0, stream,
                           w.w_u8, w.w_sb, dst_f16, row_start, n_rows, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::AffineQ8) {
        const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim)) >> 3;
        const int    grid       = static_cast<int>((total_vec8 + 255u) / 256u);
        hipLaunchKernelGGL(dequant_st_affine_q8_rows_to_f16_kernel, grid, 256, 0, stream,
                           w.w_i8, w.w_sb, dst_f16, row_start, n_rows, w.in_dim, w.group_size);
    } else if (w.format == StQuantFormat::Fp8E4M3) {
        const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim)) >> 3;
        const int    grid       = static_cast<int>((total_vec8 + 255u) / 256u);
        hipLaunchKernelGGL((dequant_st_fp8_rows_to_f16_kernel<false>), grid, 256, 0, stream,
                           w.w_u8, w.w_sc, dst_f16, row_start, n_rows, w.in_dim,
                           w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    } else if (w.format == StQuantFormat::Fp8E5M2) {
        const size_t total_vec8 = (static_cast<size_t>(n_rows) * static_cast<size_t>(w.in_dim)) >> 3;
        const int    grid       = static_cast<int>((total_vec8 + 255u) / 256u);
        hipLaunchKernelGGL((dequant_st_fp8_rows_to_f16_kernel<true>), grid, 256, 0, stream,
                           w.w_u8, w.w_sc, dst_f16, row_start, n_rows, w.in_dim,
                           w.scale_rows, w.scale_cols, w.blk_r, w.blk_c);
    }
}

template <typename ScaleT = float>
inline void launch_st_quant_mmq_prefill(const RocmStQuantWeight& w,
                                        const float*             bias,
                                        const float*             residual,
                                        const int8_t*            x_qs,
                                        const ScaleT*            x_d,
                                        const ScaleT*            x_s,
                                        float*                   y,
                                        int                      M,
                                        const RocmStHwInfo&      hw,
                                        hipStream_t              stream = nullptr) {
    if (w.format == StQuantFormat::AffineQ4) {
        if (hw.has_wmma_i8) {
            const dim3 grid((w.out_dim + 127) / 128, (M + 63) / 64);
            hipLaunchKernelGGL((mmq_wmma_st_affine_q4_128x64x32_kernel<ScaleT>), grid, 256, 0, stream,
                               w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        } else {
            const dim3 grid((w.out_dim + 63) / 64, (M + 63) / 64);
            hipLaunchKernelGGL((mmq_dp4a_st_affine_64x64x32_kernel<true, ScaleT>), grid, 256, 0, stream,
                               w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        }
    } else if (w.format == StQuantFormat::AffineQ8) {
        if (hw.has_wmma_i8) {
            const dim3 grid((w.out_dim + 127) / 128, (M + 63) / 64);
            hipLaunchKernelGGL((mmq_wmma_st_affine_q8_128x64x32_kernel<ScaleT>), grid, 256, 0, stream,
                               w.w_i8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        } else {
            const dim3 grid((w.out_dim + 63) / 64, (M + 63) / 64);
            hipLaunchKernelGGL((mmq_dp4a_st_affine_64x64x32_kernel<false, ScaleT>), grid, 256, 0, stream,
                               w.w_u8, w.w_sb, bias, residual, x_qs, x_d, x_s, y, M, w.out_dim, w.in_dim, w.group_size);
        }
    }
}

} // namespace llmoo::rocm_st_quant
