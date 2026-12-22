// FILE_PATH: src/backend/rocm/rocm_kernels.cuh
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace llmoo::rocm_kernels {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
#define LLMOO_ROCM_HAS_WMMA_I8 1
using wmma_v4i32 = int __attribute__((ext_vector_type(4)));
using wmma_v8i32 = int __attribute__((ext_vector_type(8)));
#endif

// RDNA3 (gfx1100) / RDNA2 / CDNA 硬件 INT8 点积原语
__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(LLMOO_ROCM_HAS_WMMA_I8)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
      defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1011__) || defined(__gfx1012__) || \
      defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const signed char* pa = reinterpret_cast<const signed char*>(&a);
    const signed char* pb = reinterpret_cast<const signed char*>(&b);
    return c + (int)pa[0]*pb[0] + (int)pa[1]*pb[1] + (int)pa[2]*pb[2] + (int)pa[3]*pb[3];
#endif
}

__device__ __forceinline__ float wave32_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float wave32_allreduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float wave32_allreduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, 32));
    }
    return v;
}

__device__ __forceinline__ float gelu_tanh_approx(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

// ============================================================================
// 1. Embedding Lookup (Q8_0 SoA / F16 / F32)
// ============================================================================
__global__ void embedding_q8_0_soa_kernel(const int8_t* __restrict__ w_qs,
                                          const __half* __restrict__ w_d,
                                          const int32_t* __restrict__ tokens,
                                          float* __restrict__ out,
                                          int L,
                                          int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int32_t tok     = tokens[t];
    const size_t  row_off = static_cast<size_t>(tok) * static_cast<size_t>(D);
    const int     blk     = c >> 5;
    const float   scale   = __half2float(w_d[static_cast<size_t>(tok) * static_cast<size_t>(D >> 5) + blk]);
    out[static_cast<size_t>(t) * static_cast<size_t>(D) + c] =
        static_cast<float>(w_qs[row_off + c]) * scale;
}

__global__ void embedding_f16_kernel(const __half* __restrict__ w,
                                     const int32_t* __restrict__ tokens,
                                     float* __restrict__ out,
                                     int L,
                                     int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int32_t tok = tokens[t];
    out[static_cast<size_t>(t) * static_cast<size_t>(D) + c] =
        __half2float(w[static_cast<size_t>(tok) * static_cast<size_t>(D) + c]);
}

__global__ void embedding_f32_kernel(const float* __restrict__ w,
                                     const int32_t* __restrict__ tokens,
                                     float* __restrict__ out,
                                     int L,
                                     int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int32_t tok = tokens[t];
    out[static_cast<size_t>(t) * static_cast<size_t>(D) + c] =
        w[static_cast<size_t>(tok) * static_cast<size_t>(D) + c];
}

// ============================================================================
// 2. RMSNorm / Fused ResidualAdd + RMSNorm + 在线 Q8_1 量化
// ============================================================================
__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ y,
                                   int L,
                                   int D,
                                   float eps) {
    const int row = blockIdx.x;
    if (row >= L) return;
    const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    float*       yr = y + static_cast<size_t>(row) * static_cast<size_t>(D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave32_reduce_sum(ss);
    __shared__ float smem[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * (w ? w[i] : 1.0f);
    }
}

__global__ void fused_residual_rmsnorm_f32_kernel(float* __restrict__ x,
                                                  const float* __restrict__ branch,
                                                  const float* __restrict__ w,
                                                  float* __restrict__ y,
                                                  int L,
                                                  int D,
                                                  float eps) {
    const int row = blockIdx.x;
    if (row >= L) return;
    float*       xr = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br = branch + static_cast<size_t>(row) * static_cast<size_t>(D);
    float*       yr = y + static_cast<size_t>(row) * static_cast<size_t>(D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i] + br[i];
        xr[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = wave32_reduce_sum(ss);
    __shared__ float smem[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

// 通用 (可选 ResidualAdd) + RMSNorm + Q8_1 在线打包核（Decode L=1 与 Prefill L>1 共用，D%32==0）
__global__ void fused_residual_rmsnorm_quant_q8_1_kernel(float* __restrict__ x,
                                                         const float* __restrict__ branch,
                                                         const float* __restrict__ w,
                                                         float* __restrict__ y_f32,
                                                         int8_t* __restrict__ y_qs,
                                                         float* __restrict__ y_d,
                                                         int L,
                                                         int D,
                                                         float eps) {
    const int row = blockIdx.x;
    if (row >= L) return;

    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_blocks = D >> 5;

    float*       xr  = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br  = branch ? (branch + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    float*       yr  = y_f32  ? (y_f32  + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    int8_t*      qsr = y_qs   + static_cast<size_t>(row) * static_cast<size_t>(D);
    float*       dr  = y_d    + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        if (br) {
            v += br[i];
            xr[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = wave32_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int b = wid; b < n_blocks; b += n_warps) {
        const int   idx  = (b << 5) + lane;
        const float v    = xr[idx] * inv_rms * w[idx];
        if (yr) yr[idx]  = v;
        const float amax = wave32_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        qsr[idx] = static_cast<int8_t>(q);
        if (lane == 0) dr[b] = d;
    }
}

__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ x,
                                            int8_t* __restrict__ out_qs,
                                            float* __restrict__ out_d,
                                            int n_blocks) {
    const int b    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const int   idx  = (b << 5) + lane;
    const float v    = x[idx];
    const float amax = wave32_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    out_qs[idx] = static_cast<int8_t>(q);
    if (lane == 0) out_d[b] = d;
}

// ============================================================================
// 3. RDNA3 Wave32 Blk32 向量化 sdot4 Q8_0 (SoA) × Q8_1 GEMV / FusedQKV / FusedMLP
// ============================================================================
__global__ void gemv_q8_0_q8_1_blk32_kernel(const int8_t* __restrict__ w_qs,
                                            const __half* __restrict__ w_d,
                                            const float* __restrict__ bias,
                                            const int8_t* __restrict__ x_qs,
                                            const float* __restrict__ x_d,
                                            float* __restrict__ y,
                                            int out_dim,
                                            int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int4*   w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int  hb = blk << 1;
        const int4 w0 = w_row_q4[hb];
        const int4 w1 = w_row_q4[hb + 1];
        const int4 x0 = x_q4[hb];
        const int4 x1 = x_q4[hb + 1];
        int dot = dp4a_i8(w0.x, x0.x, 0);
        dot     = dp4a_i8(w0.y, x0.y, dot);
        dot     = dp4a_i8(w0.z, x0.z, dot);
        dot     = dp4a_i8(w0.w, x0.w, dot);
        dot     = dp4a_i8(w1.x, x1.x, dot);
        dot     = dp4a_i8(w1.y, x1.y, dot);
        dot     = dp4a_i8(w1.z, x1.z, dot);
        dot     = dp4a_i8(w1.w, x1.w, dot);
        acc = fmaf(static_cast<float>(dot), __half2float(w_row_d[blk]) * x_d[blk], acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        y[row] = bias ? (acc + bias[row]) : acc;
    }
}

// 4-Row/Wave Q8_0 × Q8_1 GEMV：共享激活 x0/x1/xd 复用 4x，显著加速 lm_head 与大矩阵 Decode
__global__ __launch_bounds__(128)
void gemv_q8_0_q8_1_blk32_4row_kernel(const int8_t* __restrict__ w_qs,
                                      const __half* __restrict__ w_d,
                                      const float* __restrict__ bias,
                                      const int8_t* __restrict__ x_qs,
                                      const float* __restrict__ x_d,
                                      float* __restrict__ y,
                                      int out_dim,
                                      int in_dim) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 4;
    if (row_base >= out_dim) return;

    const int   n_blocks = in_dim >> 5;
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

    const int r0 = row_base;
    const int r1 = (row_base + 1 < out_dim) ? (row_base + 1) : r0;
    const int r2 = (row_base + 2 < out_dim) ? (row_base + 2) : r0;
    const int r3 = (row_base + 3 < out_dim) ? (row_base + 3) : r0;

    const int4*   w0_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r0) * static_cast<size_t>(in_dim));
    const int4*   w1_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r1) * static_cast<size_t>(in_dim));
    const int4*   w2_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r2) * static_cast<size_t>(in_dim));
    const int4*   w3_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(r3) * static_cast<size_t>(in_dim));
    const __half* w0_d  = w_d + static_cast<size_t>(r0) * static_cast<size_t>(n_blocks);
    const __half* w1_d  = w_d + static_cast<size_t>(r1) * static_cast<size_t>(n_blocks);
    const __half* w2_d  = w_d + static_cast<size_t>(r2) * static_cast<size_t>(n_blocks);
    const __half* w3_d  = w_d + static_cast<size_t>(r3) * static_cast<size_t>(n_blocks);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int   hb = blk << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[blk];

        {
            const int4 wa = w0_q4[hb], wb = w0_q4[hb + 1];
            int d = dp4a_i8(wa.x, x0.x, 0); d = dp4a_i8(wa.y, x0.y, d);
            d = dp4a_i8(wa.z, x0.z, d);     d = dp4a_i8(wa.w, x0.w, d);
            d = dp4a_i8(wb.x, x1.x, d);     d = dp4a_i8(wb.y, x1.y, d);
            d = dp4a_i8(wb.z, x1.z, d);     d = dp4a_i8(wb.w, x1.w, d);
            acc0 = fmaf(static_cast<float>(d), __half2float(w0_d[blk]) * xd, acc0);
        }
        {
            const int4 wa = w1_q4[hb], wb = w1_q4[hb + 1];
            int d = dp4a_i8(wa.x, x0.x, 0); d = dp4a_i8(wa.y, x0.y, d);
            d = dp4a_i8(wa.z, x0.z, d);     d = dp4a_i8(wa.w, x0.w, d);
            d = dp4a_i8(wb.x, x1.x, d);     d = dp4a_i8(wb.y, x1.y, d);
            d = dp4a_i8(wb.z, x1.z, d);     d = dp4a_i8(wb.w, x1.w, d);
            acc1 = fmaf(static_cast<float>(d), __half2float(w1_d[blk]) * xd, acc1);
        }
        {
            const int4 wa = w2_q4[hb], wb = w2_q4[hb + 1];
            int d = dp4a_i8(wa.x, x0.x, 0); d = dp4a_i8(wa.y, x0.y, d);
            d = dp4a_i8(wa.z, x0.z, d);     d = dp4a_i8(wa.w, x0.w, d);
            d = dp4a_i8(wb.x, x1.x, d);     d = dp4a_i8(wb.y, x1.y, d);
            d = dp4a_i8(wb.z, x1.z, d);     d = dp4a_i8(wb.w, x1.w, d);
            acc2 = fmaf(static_cast<float>(d), __half2float(w2_d[blk]) * xd, acc2);
        }
        {
            const int4 wa = w3_q4[hb], wb = w3_q4[hb + 1];
            int d = dp4a_i8(wa.x, x0.x, 0); d = dp4a_i8(wa.y, x0.y, d);
            d = dp4a_i8(wa.z, x0.z, d);     d = dp4a_i8(wa.w, x0.w, d);
            d = dp4a_i8(wb.x, x1.x, d);     d = dp4a_i8(wb.y, x1.y, d);
            d = dp4a_i8(wb.z, x1.z, d);     d = dp4a_i8(wb.w, x1.w, d);
            acc3 = fmaf(static_cast<float>(d), __half2float(w3_d[blk]) * xd, acc3);
        }
    }
    acc0 = wave32_reduce_sum(acc0);
    acc1 = wave32_reduce_sum(acc1);
    acc2 = wave32_reduce_sum(acc2);
    acc3 = wave32_reduce_sum(acc3);
    if (lane == 0) {
        y[r0] = bias ? (acc0 + bias[r0]) : acc0;
        if (row_base + 1 < out_dim) y[row_base + 1] = bias ? (acc1 + bias[row_base + 1]) : acc1;
        if (row_base + 2 < out_dim) y[row_base + 2] = bias ? (acc2 + bias[row_base + 2]) : acc2;
        if (row_base + 3 < out_dim) y[row_base + 3] = bias ? (acc3 + bias[row_base + 3]) : acc3;
    }
}

// Decode 融合 Gate+Up+SwiGLU + 直接输出 Q8_1（8 Waves × 4 Rows = 32 Rows/Block = 1 Q8_1 Block）
__global__ __launch_bounds__(256)
void fused_gate_up_swiglu_quant_q8_1_blk32_kernel(
    const int8_t* __restrict__ wg_qs, const __half* __restrict__ wg_d, const float* __restrict__ bg,
    const int8_t* __restrict__ wu_qs, const __half* __restrict__ wu_d, const float* __restrict__ bu,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    int8_t* __restrict__ out_qs, float* __restrict__ out_d,
    int out_dim,
    int in_dim) {
    const int wid      = threadIdx.x >> 5; // 0..7
    const int lane     = threadIdx.x & 31; // 0..31
    const int blk_out  = blockIdx.x;       // 1 block = 32 output rows
    const int row_base = blk_out * 32 + wid * 4;
    if (blk_out * 32 >= out_dim) return;

    const int   n_blocks = in_dim >> 5;
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int4*   wg_q4[4];
    const __half* wg_dr[4];
    const int4*   wu_q4[4];
    const __half* wu_dr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = row_base + r;
        wg_q4[r] = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(rr) * static_cast<size_t>(in_dim));
        wg_dr[r] = wg_d + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
        wu_q4[r] = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(rr) * static_cast<size_t>(in_dim));
        wu_dr[r] = wu_d + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
    }

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int   hb = blk << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[blk];

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int4 g0 = wg_q4[r][hb], g1 = wg_q4[r][hb + 1];
            int dg = dp4a_i8(g0.x, x0.x, 0); dg = dp4a_i8(g0.y, x0.y, dg);
            dg = dp4a_i8(g0.z, x0.z, dg);    dg = dp4a_i8(g0.w, x0.w, dg);
            dg = dp4a_i8(g1.x, x1.x, dg);    dg = dp4a_i8(g1.y, x1.y, dg);
            dg = dp4a_i8(g1.z, x1.z, dg);    dg = dp4a_i8(g1.w, x1.w, dg);
            acc_g[r] = fmaf(static_cast<float>(dg), __half2float(wg_dr[r][blk]) * xd, acc_g[r]);

            const int4 u0 = wu_q4[r][hb], u1 = wu_q4[r][hb + 1];
            int du = dp4a_i8(u0.x, x0.x, 0); du = dp4a_i8(u0.y, x0.y, du);
            du = dp4a_i8(u0.z, x0.z, du);    du = dp4a_i8(u0.w, x0.w, du);
            du = dp4a_i8(u1.x, x1.x, du);    du = dp4a_i8(u1.y, x1.y, du);
            du = dp4a_i8(u1.z, x1.z, du);    du = dp4a_i8(u1.w, x1.w, du);
            acc_u[r] = fmaf(static_cast<float>(du), __half2float(wu_dr[r][blk]) * xd, acc_u[r]);
        }
    }

    __shared__ float sm_y[32];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc_g[r] = wave32_reduce_sum(acc_g[r]);
        acc_u[r] = wave32_reduce_sum(acc_u[r]);
        if (lane == 0) {
            const int rr = row_base + r;
            float g = acc_g[r] + (bg ? bg[rr] : 0.0f);
            float u = acc_u[r] + (bu ? bu[rr] : 0.0f);
            sm_y[wid * 4 + r] = (g / (1.0f + __expf(-g))) * u;
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float v    = sm_y[lane];
        const float amax = wave32_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        out_qs[blk_out * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) out_d[blk_out] = d;
    }
}

__global__ void fused_qkv_q8_0_q8_1_blk32_kernel(
    const int8_t* __restrict__ wq_qs, const __half* __restrict__ wq_d, const float* __restrict__ bq, int q_out,
    const int8_t* __restrict__ wk_qs, const __half* __restrict__ wk_d, const float* __restrict__ bk, int k_out,
    const int8_t* __restrict__ wv_qs, const __half* __restrict__ wv_d, const float* __restrict__ bv, int v_out,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int total = q_out + k_out + v_out;
    if (g_row >= total) return;

    const int8_t* w_qs = nullptr;
    const __half* w_d  = nullptr;
    const float*  bias = nullptr;
    float*        out  = nullptr;
    int           row  = 0;

    if (g_row < q_out) {
        w_qs = wq_qs; w_d = wq_d; bias = bq; out = yq; row = g_row;
    } else if (g_row < q_out + k_out) {
        w_qs = wk_qs; w_d = wk_d; bias = bk; out = yk; row = g_row - q_out;
    } else {
        w_qs = wv_qs; w_d = wv_d; bias = bv; out = yv; row = g_row - q_out - k_out;
    }

    const int n_blocks = in_dim >> 5;
    const int4*   w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int  hb = blk << 1;
        const int4 w0 = w_row_q4[hb];
        const int4 w1 = w_row_q4[hb + 1];
        const int4 x0 = x_q4[hb];
        const int4 x1 = x_q4[hb + 1];
        int dot = dp4a_i8(w0.x, x0.x, 0);
        dot     = dp4a_i8(w0.y, x0.y, dot);
        dot     = dp4a_i8(w0.z, x0.z, dot);
        dot     = dp4a_i8(w0.w, x0.w, dot);
        dot     = dp4a_i8(w1.x, x1.x, dot);
        dot     = dp4a_i8(w1.y, x1.y, dot);
        dot     = dp4a_i8(w1.z, x1.z, dot);
        dot     = dp4a_i8(w1.w, x1.w, dot);
        acc = fmaf(static_cast<float>(dot), __half2float(w_row_d[blk]) * x_d[blk], acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        out[row] = bias ? (acc + bias[row]) : acc;
    }
}

__global__ void fused_gate_up_swiglu_q8_0_q8_1_blk32_kernel(
    const int8_t* __restrict__ wg_qs, const __half* __restrict__ wg_d, const float* __restrict__ bg,
    const int8_t* __restrict__ wu_qs, const __half* __restrict__ wu_d, const float* __restrict__ bu,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ y,
    int out_dim,
    int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int4*   wg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* wg_dr = wg_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   wu_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* wu_dr = wu_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int   hb = blk << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[blk];

        const int4 g0 = wg_q4[hb];
        const int4 g1 = wg_q4[hb + 1];
        int dg = dp4a_i8(g0.x, x0.x, 0);
        dg     = dp4a_i8(g0.y, x0.y, dg);
        dg     = dp4a_i8(g0.z, x0.z, dg);
        dg     = dp4a_i8(g0.w, x0.w, dg);
        dg     = dp4a_i8(g1.x, x1.x, dg);
        dg     = dp4a_i8(g1.y, x1.y, dg);
        dg     = dp4a_i8(g1.z, x1.z, dg);
        dg     = dp4a_i8(g1.w, x1.w, dg);
        acc_g = fmaf(static_cast<float>(dg), __half2float(wg_dr[blk]) * xd, acc_g);

        const int4 u0 = wu_q4[hb];
        const int4 u1 = wu_q4[hb + 1];
        int du = dp4a_i8(u0.x, x0.x, 0);
        du     = dp4a_i8(u0.y, x0.y, du);
        du     = dp4a_i8(u0.z, x0.z, du);
        du     = dp4a_i8(u0.w, x0.w, du);
        du     = dp4a_i8(u1.x, x1.x, du);
        du     = dp4a_i8(u1.y, x1.y, du);
        du     = dp4a_i8(u1.z, x1.z, du);
        du     = dp4a_i8(u1.w, x1.w, du);
        acc_u = fmaf(static_cast<float>(du), __half2float(wu_dr[blk]) * xd, acc_u);
    }
    acc_g = wave32_reduce_sum(acc_g);
    acc_u = wave32_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float silu = acc_g / (1.0f + __expf(-acc_g));
        y[row] = silu * acc_u;
    }
}

__global__ void fused_gate_up_geglu_q8_0_q8_1_blk32_kernel(
    const int8_t* __restrict__ wg_qs, const __half* __restrict__ wg_d, const float* __restrict__ bg,
    const int8_t* __restrict__ wu_qs, const __half* __restrict__ wu_d, const float* __restrict__ bu,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ y,
    int out_dim,
    int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int4*   wg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* wg_dr = wg_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   wu_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* wu_dr = wu_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int   hb = blk << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[blk];

        const int4 g0 = wg_q4[hb];
        const int4 g1 = wg_q4[hb + 1];
        int dg = dp4a_i8(g0.x, x0.x, 0);
        dg     = dp4a_i8(g0.y, x0.y, dg);
        dg     = dp4a_i8(g0.z, x0.z, dg);
        dg     = dp4a_i8(g0.w, x0.w, dg);
        dg     = dp4a_i8(g1.x, x1.x, dg);
        dg     = dp4a_i8(g1.y, x1.y, dg);
        dg     = dp4a_i8(g1.z, x1.z, dg);
        dg     = dp4a_i8(g1.w, x1.w, dg);
        acc_g = fmaf(static_cast<float>(dg), __half2float(wg_dr[blk]) * xd, acc_g);

        const int4 u0 = wu_q4[hb];
        const int4 u1 = wu_q4[hb + 1];
        int du = dp4a_i8(u0.x, x0.x, 0);
        du     = dp4a_i8(u0.y, x0.y, du);
        du     = dp4a_i8(u0.z, x0.z, du);
        du     = dp4a_i8(u0.w, x0.w, du);
        du     = dp4a_i8(u1.x, x1.x, du);
        du     = dp4a_i8(u1.y, x1.y, du);
        du     = dp4a_i8(u1.z, x1.z, du);
        du     = dp4a_i8(u1.w, x1.w, du);
        acc_u = fmaf(static_cast<float>(du), __half2float(wu_dr[blk]) * xd, acc_u);
    }
    acc_g = wave32_reduce_sum(acc_g);
    acc_u = wave32_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        y[row] = gelu_tanh_approx(acc_g) * acc_u;
    }
}

// ============================================================================
// 4. Prefill 高性能 128x64x32 转置共享内存 + 128-bit Load + sdot4 GEMM
// ============================================================================
__global__ __launch_bounds__(256, 2)
void gemm_q8_0_q8_1_sdot4_128x64_kernel(const int8_t* __restrict__ w_qs,
                                        const __half* __restrict__ w_d,
                                        const float* __restrict__ bias,
                                        const int8_t* __restrict__ x_qs,
                                        const float* __restrict__ x_d,
                                        float* __restrict__ y,
                                        int L,
                                        int out_dim,
                                        int in_dim) {
    const int m_base   = blockIdx.x * 128;
    const int n_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x; // 0..255
    const int ty       = tid >> 4;    // 0..15 -> 8 rows along M
    const int tx       = tid & 15;    // 0..15 -> 4 cols along N
    const int r0       = ty * 8;
    const int c0       = tx * 4;
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) int32_t smW[8][128];
    __shared__ __align__(16) int32_t smX[8][64];
    __shared__ __align__(16) float   smWd[128];
    __shared__ __align__(16) float   smXd[64];

    float acc[8][4];
    #pragma unroll
    for (int a = 0; a < 8; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int gm_ld  = m_base + w_row;
    const int gm_sc  = m_base + tid;
    const int gn_ld  = n_base + (tid >> 1);
    const int gn_sc  = n_base + (tid - 128);

    for (int blk = 0; blk < n_blocks; ++blk) {
        const size_t k_off = static_cast<size_t>(blk) << 5;
        {
            const int4 w4 = (gm_ld < out_dim)
                ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(in_dim) + k_off)[w_half]
                : make_int4(0, 0, 0, 0);
            const int kb = w_half << 2;
            smW[kb + 0][w_row] = w4.x;
            smW[kb + 1][w_row] = w4.y;
            smW[kb + 2][w_row] = w4.z;
            smW[kb + 3][w_row] = w4.w;
        }
        if (tid < 128) {
            const int4 x4 = (gn_ld < L)
                ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(in_dim) + k_off)[w_half]
                : make_int4(0, 0, 0, 0);
            const int kb = w_half << 2;
            smX[kb + 0][w_row] = x4.x;
            smX[kb + 1][w_row] = x4.y;
            smX[kb + 2][w_row] = x4.z;
            smX[kb + 3][w_row] = x4.w;

            smWd[tid] = (gm_sc < out_dim)
                ? __half2float(w_d[static_cast<size_t>(gm_sc) * static_cast<size_t>(n_blocks) + blk])
                : 0.0f;
        } else if (tid < 192) {
            smXd[tid - 128] = (gn_sc < L)
                ? x_d[static_cast<size_t>(gn_sc) * static_cast<size_t>(n_blocks) + blk]
                : 0.0f;
        }
        __syncthreads();

        int dot[8][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa = *reinterpret_cast<const int4*>(&smW[k][r0]);
            const int4 wb = *reinterpret_cast<const int4*>(&smW[k][r0 + 4]);
            const int4 xv = *reinterpret_cast<const int4*>(&smX[k][c0]);

            dot[0][0] = dp4a_i8(wa.x, xv.x, dot[0][0]); dot[0][1] = dp4a_i8(wa.x, xv.y, dot[0][1]);
            dot[0][2] = dp4a_i8(wa.x, xv.z, dot[0][2]); dot[0][3] = dp4a_i8(wa.x, xv.w, dot[0][3]);

            dot[1][0] = dp4a_i8(wa.y, xv.x, dot[1][0]); dot[1][1] = dp4a_i8(wa.y, xv.y, dot[1][1]);
            dot[1][2] = dp4a_i8(wa.y, xv.z, dot[1][2]); dot[1][3] = dp4a_i8(wa.y, xv.w, dot[1][3]);

            dot[2][0] = dp4a_i8(wa.z, xv.x, dot[2][0]); dot[2][1] = dp4a_i8(wa.z, xv.y, dot[2][1]);
            dot[2][2] = dp4a_i8(wa.z, xv.z, dot[2][2]); dot[2][3] = dp4a_i8(wa.z, xv.w, dot[2][3]);

            dot[3][0] = dp4a_i8(wa.w, xv.x, dot[3][0]); dot[3][1] = dp4a_i8(wa.w, xv.y, dot[3][1]);
            dot[3][2] = dp4a_i8(wa.w, xv.z, dot[3][2]); dot[3][3] = dp4a_i8(wa.w, xv.w, dot[3][3]);

            dot[4][0] = dp4a_i8(wb.x, xv.x, dot[4][0]); dot[4][1] = dp4a_i8(wb.x, xv.y, dot[4][1]);
            dot[4][2] = dp4a_i8(wb.x, xv.z, dot[4][2]); dot[4][3] = dp4a_i8(wb.x, xv.w, dot[4][3]);

            dot[5][0] = dp4a_i8(wb.y, xv.x, dot[5][0]); dot[5][1] = dp4a_i8(wb.y, xv.y, dot[5][1]);
            dot[5][2] = dp4a_i8(wb.y, xv.z, dot[5][2]); dot[5][3] = dp4a_i8(wb.y, xv.w, dot[5][3]);

            dot[6][0] = dp4a_i8(wb.z, xv.x, dot[6][0]); dot[6][1] = dp4a_i8(wb.z, xv.y, dot[6][1]);
            dot[6][2] = dp4a_i8(wb.z, xv.z, dot[6][2]); dot[6][3] = dp4a_i8(wb.z, xv.w, dot[6][3]);

            dot[7][0] = dp4a_i8(wb.w, xv.x, dot[7][0]); dot[7][1] = dp4a_i8(wb.w, xv.y, dot[7][1]);
            dot[7][2] = dp4a_i8(wb.w, xv.z, dot[7][2]); dot[7][3] = dp4a_i8(wb.w, xv.w, dot[7][3]);
        }

        const float4 wda = *reinterpret_cast<const float4*>(&smWd[r0]);
        const float4 wdb = *reinterpret_cast<const float4*>(&smWd[r0 + 4]);
        const float4 xdv = *reinterpret_cast<const float4*>(&smXd[c0]);
        const float  wd[8] = {wda.x, wda.y, wda.z, wda.w, wdb.x, wdb.y, wdb.z, wdb.w};
        const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
        #pragma unroll
        for (int a = 0; a < 8; ++a) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int gn = n_base + c0 + b;
        if (gn >= L) continue;
        float* y_row = y + static_cast<size_t>(gn) * static_cast<size_t>(out_dim);
        #pragma unroll
        for (int a = 0; a < 8; ++a) {
            const int gm = m_base + r0 + a;
            if (gm < out_dim) {
                y_row[gm] = bias ? (acc[a][b] + bias[gm]) : acc[a][b];
            }
        }
    }
}

// Prefill 64x64x32 分块 sdot4 GEMM（适合中小维度与 FusedQKV）
__device__ __forceinline__ void gemm_q8_0_q8_1_sdot4_64x64_tile_device(
    const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d,
    const float* __restrict__ bias,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ y,
    int m_base,
    int n_base,
    int L,
    int out_dim,
    int in_dim) {
    const int tid      = threadIdx.x; // 0..255
    const int ty       = tid >> 4;    // 0..15 -> 4 rows along M
    const int tx       = tid & 15;    // 0..15 -> 4 cols along N
    const int r0       = ty * 4;
    const int c0       = tx * 4;
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) int32_t smW[8][64];
    __shared__ __align__(16) int32_t smX[8][64];
    __shared__ __align__(16) float   smWd[64];
    __shared__ __align__(16) float   smXd[64];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    const bool is_w  = (tid < 128);
    const int  ltid  = tid & 127;
    const int  lrow  = ltid >> 1; // 0..63
    const int  lhalf = ltid & 1;  // 0 or 1
    const int  kb    = lhalf << 2;
    const int  grow  = (is_w ? m_base : n_base) + lrow;
    const bool v_ld  = is_w ? (grow < out_dim) : (grow < L);

    const int4* base_q4 = v_ld
        ? reinterpret_cast<const int4*>((is_w ? w_qs : x_qs) + static_cast<size_t>(grow) * static_cast<size_t>(in_dim))
        : nullptr;

    const bool    do_sc  = (ltid < 64);
    const int     gsc    = (is_w ? m_base : n_base) + ltid;
    const bool    v_sc   = do_sc && (is_w ? (gsc < out_dim) : (gsc < L));
    const __half* wd_ptr = (is_w && v_sc) ? (w_d + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;
    const float*  xd_ptr = (!is_w && v_sc) ? (x_d + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int4 q4 = v_ld ? base_q4[(blk << 1) + lhalf] : make_int4(0, 0, 0, 0);
        if (is_w) {
            smW[kb + 0][lrow] = q4.x;
            smW[kb + 1][lrow] = q4.y;
            smW[kb + 2][lrow] = q4.z;
            smW[kb + 3][lrow] = q4.w;
            if (do_sc) smWd[ltid] = v_sc ? __half2float(wd_ptr[blk]) : 0.0f;
        } else {
            smX[kb + 0][lrow] = q4.x;
            smX[kb + 1][lrow] = q4.y;
            smX[kb + 2][lrow] = q4.z;
            smX[kb + 3][lrow] = q4.w;
            if (do_sc) smXd[ltid] = v_sc ? xd_ptr[blk] : 0.0f;
        }
        __syncthreads();

        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wv = *reinterpret_cast<const int4*>(&smW[k][r0]);
            const int4 xv = *reinterpret_cast<const int4*>(&smX[k][c0]);
            dot[0][0] = dp4a_i8(wv.x, xv.x, dot[0][0]); dot[0][1] = dp4a_i8(wv.x, xv.y, dot[0][1]);
            dot[0][2] = dp4a_i8(wv.x, xv.z, dot[0][2]); dot[0][3] = dp4a_i8(wv.x, xv.w, dot[0][3]);

            dot[1][0] = dp4a_i8(wv.y, xv.x, dot[1][0]); dot[1][1] = dp4a_i8(wv.y, xv.y, dot[1][1]);
            dot[1][2] = dp4a_i8(wv.y, xv.z, dot[1][2]); dot[1][3] = dp4a_i8(wv.y, xv.w, dot[1][3]);

            dot[2][0] = dp4a_i8(wv.z, xv.x, dot[2][0]); dot[2][1] = dp4a_i8(wv.z, xv.y, dot[2][1]);
            dot[2][2] = dp4a_i8(wv.z, xv.z, dot[2][2]); dot[2][3] = dp4a_i8(wv.z, xv.w, dot[2][3]);

            dot[3][0] = dp4a_i8(wv.w, xv.x, dot[3][0]); dot[3][1] = dp4a_i8(wv.w, xv.y, dot[3][1]);
            dot[3][2] = dp4a_i8(wv.w, xv.z, dot[3][2]); dot[3][3] = dp4a_i8(wv.w, xv.w, dot[3][3]);
        }

        const float4 wdv = *reinterpret_cast<const float4*>(&smWd[r0]);
        const float4 xdv = *reinterpret_cast<const float4*>(&smXd[c0]);
        const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
        const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int gn = n_base + c0 + b;
        if (gn >= L) continue;
        float* y_row = y + static_cast<size_t>(gn) * static_cast<size_t>(out_dim);
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int gm = m_base + r0 + a;
            if (gm < out_dim) {
                y_row[gm] = bias ? (acc[a][b] + bias[gm]) : acc[a][b];
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void gemm_q8_0_q8_1_sdot4_64x64_kernel(const int8_t* __restrict__ w_qs,
                                       const __half* __restrict__ w_d,
                                       const float* __restrict__ bias,
                                       const int8_t* __restrict__ x_qs,
                                       const float* __restrict__ x_d,
                                       float* __restrict__ y,
                                       int L,
                                       int out_dim,
                                       int in_dim) {
    gemm_q8_0_q8_1_sdot4_64x64_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 64, L, out_dim, in_dim);
}

__global__ __launch_bounds__(256, 4)
void fused_qkv_gemm_q8_0_q8_1_64x64_kernel(
    const int8_t* __restrict__ wq_qs, const __half* __restrict__ wq_d, const float* __restrict__ bq, int q_dim,
    const int8_t* __restrict__ wk_qs, const __half* __restrict__ wk_d, const float* __restrict__ bk, int k_dim,
    const int8_t* __restrict__ wv_qs, const __half* __restrict__ wv_d, const float* __restrict__ bv, int v_dim,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int L, int in_dim) {
    const int g_m = blockIdx.x * 64;
    const int n0  = blockIdx.y * 64;
    if (g_m < q_dim) {
        gemm_q8_0_q8_1_sdot4_64x64_tile_device(wq_qs, wq_d, bq, x_qs, x_d, yq, g_m, n0, L, q_dim, in_dim);
    } else if (g_m < q_dim + k_dim) {
        gemm_q8_0_q8_1_sdot4_64x64_tile_device(wk_qs, wk_d, bk, x_qs, x_d, yk, g_m - q_dim, n0, L, k_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_sdot4_64x64_tile_device(wv_qs, wv_d, bv, x_qs, x_d, yv, g_m - q_dim - k_dim, n0, L, v_dim, in_dim);
    }
}

// ============================================================================
// 4b. RDNA3 (gfx1100) 硬件 INT8 WMMA 16x16x16 Prefill GEMM (128x64 & 64x64)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void gemm_q8_0_q8_1_wmma_128x64_kernel(const int8_t* __restrict__ w_qs,
                                       const __half* __restrict__ w_d,
                                       const float* __restrict__ bias,
                                       const int8_t* __restrict__ x_qs,
                                       const float* __restrict__ x_d,
                                       float* __restrict__ y,
                                       int L,
                                       int out_dim,
                                       int in_dim) {
#if defined(LLMOO_ROCM_HAS_WMMA_I8)
    const int m_base   = blockIdx.x * 128;
    const int n_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x; // 0..255 (8 waves)
    const int wid      = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int l16      = lane & 15;
    const int half     = lane >> 4;   // 0 or 1
    const int wm       = wid >> 1;    // 0..3 -> 32 rows
    const int wn       = wid & 1;     // 0..1 -> 32 cols
    const int m_w      = wm * 32;
    const int n_w      = wn * 32;
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) int4  smW[128][2];
    __shared__ __align__(16) int4  smX[64][2];
    __shared__ __align__(16) float smWd[128];
    __shared__ __align__(16) float smXd[64];

    float acc[2][2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[im][in][i] = 0.0f;

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;
    const int gm_ld  = m_base + w_row;
    const int gm_sc  = m_base + tid;
    const int gn_ld  = n_base + (tid >> 1);
    const int gn_sc  = n_base + (tid - 128);

    const int4* w_base_q4 = (gm_ld < out_dim)
        ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(in_dim))
        : nullptr;
    const int4* x_base_q4 = (tid < 128 && gn_ld < L)
        ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(in_dim))
        : nullptr;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int hb = (blk << 1) + w_half;
        smW[w_row][w_half] = w_base_q4 ? w_base_q4[hb] : make_int4(0, 0, 0, 0);
        if (tid < 128) {
            smX[w_row][w_half] = x_base_q4 ? x_base_q4[hb] : make_int4(0, 0, 0, 0);
            smWd[tid] = (gm_sc < out_dim)
                ? __half2float(w_d[static_cast<size_t>(gm_sc) * static_cast<size_t>(n_blocks) + blk])
                : 0.0f;
        } else if (tid < 192) {
            smXd[tid - 128] = (gn_sc < L)
                ? x_d[static_cast<size_t>(gn_sc) * static_cast<size_t>(n_blocks) + blk]
                : 0.0f;
        }
        __syncthreads();

        wmma_v4i32 a0_k0 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + l16][0]);
        wmma_v4i32 a0_k1 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + l16][1]);
        wmma_v4i32 a1_k0 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + 16 + l16][0]);
        wmma_v4i32 a1_k1 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + 16 + l16][1]);

        wmma_v4i32 b0_k0 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + l16][0]);
        wmma_v4i32 b0_k1 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + l16][1]);
        wmma_v4i32 b1_k0 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + 16 + l16][0]);
        wmma_v4i32 b1_k1 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + 16 + l16][1]);

        const wmma_v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_v8i32 d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b0_k0, zero8, false);
        d00            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b0_k1, d00,   false);
        wmma_v8i32 d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b1_k0, zero8, false);
        d01            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b1_k1, d01,   false);
        wmma_v8i32 d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b0_k0, zero8, false);
        d10            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b0_k1, d10,   false);
        wmma_v8i32 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b1_k0, zero8, false);
        d11            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b1_k1, d11,   false);

        const float xd0 = smXd[n_w + l16];
        const float xd1 = smXd[n_w + 16 + l16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wd0 = smWd[m_w + i * 2 + half];
            const float wd1 = smWd[m_w + 16 + i * 2 + half];
            acc[0][0][i] = fmaf(static_cast<float>(d00[i]), wd0 * xd0, acc[0][0][i]);
            acc[0][1][i] = fmaf(static_cast<float>(d01[i]), wd0 * xd1, acc[0][1][i]);
            acc[1][0][i] = fmaf(static_cast<float>(d10[i]), wd1 * xd0, acc[1][0][i]);
            acc[1][1][i] = fmaf(static_cast<float>(d11[i]), wd1 * xd1, acc[1][1][i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int gn = n_base + n_w + in * 16 + l16;
        if (gn >= L) continue;
        float* y_row = y + static_cast<size_t>(gn) * static_cast<size_t>(out_dim);
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = m_base + m_w + im * 16 + i * 2 + half;
                if (gm < out_dim) {
                    y_row[gm] = bias ? (acc[im][in][i] + bias[gm]) : acc[im][in][i];
                }
            }
        }
    }
#endif
}

__device__ __forceinline__ void gemm_q8_0_q8_1_wmma_64x64_tile_device(
    const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d,
    const float* __restrict__ bias,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ y,
    int m_base,
    int n_base,
    int L,
    int out_dim,
    int in_dim) {
#if defined(LLMOO_ROCM_HAS_WMMA_I8)
    const int tid      = threadIdx.x; // 0..127 (4 waves)
    const int wid      = tid >> 5;    // 0..3
    const int lane     = tid & 31;
    const int l16      = lane & 15;
    const int half     = lane >> 4;
    const int m_w      = (wid >> 1) * 32; // 0 or 32
    const int n_w      = (wid & 1)  * 32; // 0 or 32
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) int4  smW[64][2];
    __shared__ __align__(16) int4  smX[64][2];
    __shared__ __align__(16) float smWd[64];
    __shared__ __align__(16) float smXd[64];

    float acc[2][2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[im][in][i] = 0.0f;

    const int row   = tid >> 1; // 0..63
    const int lhalf = tid & 1;
    const int gm_ld = m_base + row;
    const int gn_ld = n_base + row;
    const int4* w_base_q4 = (gm_ld < out_dim)
        ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(in_dim))
        : nullptr;
    const int4* x_base_q4 = (gn_ld < L)
        ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(in_dim))
        : nullptr;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int hb = (blk << 1) + lhalf;
        smW[row][lhalf] = w_base_q4 ? w_base_q4[hb] : make_int4(0, 0, 0, 0);
        smX[row][lhalf] = x_base_q4 ? x_base_q4[hb] : make_int4(0, 0, 0, 0);
        if (tid < 64) {
            smWd[tid] = (m_base + tid < out_dim)
                ? __half2float(w_d[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_blocks) + blk])
                : 0.0f;
        } else {
            const int sn = tid - 64;
            smXd[sn] = (n_base + sn < L)
                ? x_d[static_cast<size_t>(n_base + sn) * static_cast<size_t>(n_blocks) + blk]
                : 0.0f;
        }
        __syncthreads();

        wmma_v4i32 a0_k0 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + l16][0]);
        wmma_v4i32 a0_k1 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + l16][1]);
        wmma_v4i32 a1_k0 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + 16 + l16][0]);
        wmma_v4i32 a1_k1 = *reinterpret_cast<const wmma_v4i32*>(&smW[m_w + 16 + l16][1]);

        wmma_v4i32 b0_k0 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + l16][0]);
        wmma_v4i32 b0_k1 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + l16][1]);
        wmma_v4i32 b1_k0 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + 16 + l16][0]);
        wmma_v4i32 b1_k1 = *reinterpret_cast<const wmma_v4i32*>(&smX[n_w + 16 + l16][1]);

        const wmma_v8i32 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_v8i32 d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b0_k0, zero8, false);
        d00            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b0_k1, d00,   false);
        wmma_v8i32 d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k0, true, b1_k0, zero8, false);
        d01            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_k1, true, b1_k1, d01,   false);
        wmma_v8i32 d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b0_k0, zero8, false);
        d10            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b0_k1, d10,   false);
        wmma_v8i32 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k0, true, b1_k0, zero8, false);
        d11            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_k1, true, b1_k1, d11,   false);

        const float xd0 = smXd[n_w + l16];
        const float xd1 = smXd[n_w + 16 + l16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wd0 = smWd[m_w + i * 2 + half];
            const float wd1 = smWd[m_w + 16 + i * 2 + half];
            acc[0][0][i] = fmaf(static_cast<float>(d00[i]), wd0 * xd0, acc[0][0][i]);
            acc[0][1][i] = fmaf(static_cast<float>(d01[i]), wd0 * xd1, acc[0][1][i]);
            acc[1][0][i] = fmaf(static_cast<float>(d10[i]), wd1 * xd0, acc[1][0][i]);
            acc[1][1][i] = fmaf(static_cast<float>(d11[i]), wd1 * xd1, acc[1][1][i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int gn = n_base + n_w + in * 16 + l16;
        if (gn >= L) continue;
        float* y_row = y + static_cast<size_t>(gn) * static_cast<size_t>(out_dim);
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = m_base + m_w + im * 16 + i * 2 + half;
                if (gm < out_dim) {
                    y_row[gm] = bias ? (acc[im][in][i] + bias[gm]) : acc[im][in][i];
                }
            }
        }
    }
#endif
}

__global__ __launch_bounds__(128, 4)
void gemm_q8_0_q8_1_wmma_64x64_kernel(const int8_t* __restrict__ w_qs,
                                      const __half* __restrict__ w_d,
                                      const float* __restrict__ bias,
                                      const int8_t* __restrict__ x_qs,
                                      const float* __restrict__ x_d,
                                      float* __restrict__ y,
                                      int L,
                                      int out_dim,
                                      int in_dim) {
    gemm_q8_0_q8_1_wmma_64x64_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 64, L, out_dim, in_dim);
}

__global__ __launch_bounds__(128, 4)
void fused_qkv_gemm_q8_0_q8_1_wmma_64x64_kernel(
    const int8_t* __restrict__ wq_qs, const __half* __restrict__ wq_d, const float* __restrict__ bq, int q_dim,
    const int8_t* __restrict__ wk_qs, const __half* __restrict__ wk_d, const float* __restrict__ bk, int k_dim,
    const int8_t* __restrict__ wv_qs, const __half* __restrict__ wv_d, const float* __restrict__ bv, int v_dim,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int L, int in_dim) {
    const int g_m = blockIdx.x * 64;
    const int n0  = blockIdx.y * 64;
    if (g_m < q_dim) {
        gemm_q8_0_q8_1_wmma_64x64_tile_device(wq_qs, wq_d, bq, x_qs, x_d, yq, g_m, n0, L, q_dim, in_dim);
    } else if (g_m < q_dim + k_dim) {
        gemm_q8_0_q8_1_wmma_64x64_tile_device(wk_qs, wk_d, bk, x_qs, x_d, yk, g_m - q_dim, n0, L, k_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_wmma_64x64_tile_device(wv_qs, wv_d, bv, x_qs, x_d, yv, g_m - q_dim - k_dim, n0, L, v_dim, in_dim);
    }
}

// F16 / F32 GEMV 回退与解量化辅助
__global__ void gemv_f16_kernel(const __half* __restrict__ w,
                                const float* __restrict__ bias,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int out_dim,
                                int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;
    const __half* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        acc = fmaf(__half2float(wr[i]), x[i], acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) y[row] = bias ? (acc + bias[row]) : acc;
}

__global__ void gemv_f32_kernel(const float* __restrict__ w,
                                const float* __restrict__ bias,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int out_dim,
                                int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;
    const float* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        acc = fmaf(wr[i], x[i], acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) y[row] = bias ? (acc + bias[row]) : acc;
}

__global__ void dequant_q8_0_soa_to_f32_kernel(const int8_t* __restrict__ w_qs,
                                               const __half* __restrict__ w_d,
                                               float* __restrict__ out,
                                               size_t numel) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx  = idx4 * 4;
    if (idx + 3 >= numel) {
        for (size_t k = idx; k < numel; ++k) {
            out[k] = static_cast<float>(w_qs[k]) * __half2float(w_d[k >> 5]);
        }
        return;
    }
    const char4 q4 = reinterpret_cast<const char4*>(w_qs)[idx4];
    const float sc = __half2float(w_d[idx >> 5]);
    float4 o4;
    o4.x = static_cast<float>(q4.x) * sc;
    o4.y = static_cast<float>(q4.y) * sc;
    o4.z = static_cast<float>(q4.z) * sc;
    o4.w = static_cast<float>(q4.w) * sc;
    reinterpret_cast<float4*>(out)[idx4] = o4;
}

__global__ void dequant_f16_to_f32_kernel(const __half* __restrict__ w,
                                          float* __restrict__ out,
                                          size_t numel) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) out[idx] = __half2float(w[idx]);
}

__global__ void add_bias_rows_kernel(float* __restrict__ y,
                                     const float* __restrict__ bias,
                                     int rows,
                                     int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = rows * cols;
    if (idx < tot) y[idx] += bias[idx % cols];
}

// ============================================================================
// 5. RoPE NeoX & KV Cache Append (支持设备端 d_pos 兼容 HIP Graph)
// ============================================================================
__global__ void rope_neox_kernel(const float* __restrict__ x_in,
                                 float* __restrict__ x_out,
                                 int L,
                                 int n_heads,
                                 int head_dim,
                                 int n_past,
                                 const int* __restrict__ d_pos,
                                 float rope_base,
                                 const float* __restrict__ rope_freqs = nullptr) {
    const int half_dim = head_dim >> 1;
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int total    = L * n_heads * half_dim;
    if (tid >= total) return;

    const int i   = tid % half_dim;
    const int tmp = tid / half_dim;
    const int h   = tmp % n_heads;
    const int t   = tmp / n_heads;

    const int pos = (d_pos ? *d_pos : n_past) + t;
    float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    if (rope_freqs) {
        const float rf = rope_freqs[i];
        freq = (rf > 1e20f) ? 0.0f : (freq / rf);
    }
    const float angle = static_cast<float>(pos) * freq;
    float s, c;
    __sincosf(angle, &s, &c);

    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
    const float x0 = x_in[base + i];
    const float x1 = x_in[base + i + half_dim];
    x_out[base + i]            = x0 * c - x1 * s;
    x_out[base + i + half_dim] = x0 * s + x1 * c;
}

__global__ void fused_rope_neox_cache_append_f16_kernel(const float* __restrict__ k_in,
                                                        __half* __restrict__ k_cache_layer,
                                                        int L,
                                                        int n_head_kv,
                                                        int head_dim,
                                                        int n_past,
                                                        const int* __restrict__ d_pos,
                                                        float rope_base,
                                                        const float* __restrict__ rope_freqs = nullptr) {
    const int half_dim = head_dim >> 1;
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int total    = L * n_head_kv * half_dim;
    if (tid >= total) return;

    const int i   = tid % half_dim;
    const int tmp = tid / half_dim;
    const int h   = tmp % n_head_kv;
    const int t   = tmp / n_head_kv;

    const int pos = (d_pos ? *d_pos : n_past) + t;
    float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    if (rope_freqs) {
        const float rf = rope_freqs[i];
        freq = (rf > 1e20f) ? 0.0f : (freq / rf);
    }
    const float angle = static_cast<float>(pos) * freq;
    float s, c;
    __sincosf(angle, &s, &c);

    const int    kv_dim = n_head_kv * head_dim;
    const size_t in_b   = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + h * head_dim;
    const size_t out_b  = static_cast<size_t>(pos) * static_cast<size_t>(kv_dim) + h * head_dim;

    const float x0 = k_in[in_b + i];
    const float x1 = k_in[in_b + i + half_dim];
    k_cache_layer[out_b + i]            = __float2half(x0 * c - x1 * s);
    k_cache_layer[out_b + i + half_dim] = __float2half(x0 * s + x1 * c);
}

__global__ void cache_append_f16_kernel(const float* __restrict__ src,
                                        __half* __restrict__ cache_layer,
                                        int L,
                                        int dim,
                                        int n_past,
                                        const int* __restrict__ d_pos) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = L * dim;
    if (tid >= total) return;
    const int t   = tid / dim;
    const int c   = tid % dim;
    const int pos = (d_pos ? *d_pos : n_past) + t;
    cache_layer[static_cast<size_t>(pos) * static_cast<size_t>(dim) + c] = __float2half(src[tid]);
}

__global__ void cache_ring_f16_kernel(const float* __restrict__ src,
                                      __half* __restrict__ cache_layer,
                                      int L,
                                      int dim,
                                      int n_past,
                                      const int* __restrict__ d_pos,
                                      int ring_len) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = L * dim;
    if (tid >= total || ring_len <= 0) return;
    const int t   = tid / dim;
    const int c   = tid % dim;
    const int pos = ((d_pos ? *d_pos : n_past) + t) % ring_len;
    cache_layer[static_cast<size_t>(pos) * static_cast<size_t>(dim) + c] = __float2half(src[tid]);
}

// 三合一核：单次启动同时完成 Q-RoPE + K-RoPE->K_cache + V->V_cache (消除每层 2 次启动开销)
__global__ void fused_qkv_rope_cache_f16_kernel(float* __restrict__ q_buf,
                                                const float* __restrict__ k_in,
                                                const float* __restrict__ v_in,
                                                __half* __restrict__ k_cache_layer,
                                                __half* __restrict__ v_cache_layer,
                                                int L,
                                                int n_head,
                                                int n_head_kv,
                                                int head_dim,
                                                int n_past,
                                                const int* __restrict__ d_pos,
                                                float rope_base,
                                                const float* __restrict__ rope_freqs = nullptr) {
    const int half_dim = head_dim >> 1;
    const int q_pairs  = L * n_head * half_dim;
    const int kv_pairs = L * n_head_kv * half_dim;
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos_base = d_pos ? *d_pos : n_past;

    if (tid < q_pairs) {
        const int i   = tid % half_dim;
        const int tmp = tid / half_dim;
        const int h   = tmp % n_head;
        const int t   = tmp / n_head;
        const int pos = pos_base + t;
        float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            freq = (rf > 1e20f) ? 0.0f : (freq / rf);
        }
        float s, c;
        __sincosf(static_cast<float>(pos) * freq, &s, &c);
        const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);
        const float x0 = q_buf[base + i];
        const float x1 = q_buf[base + i + half_dim];
        q_buf[base + i]            = x0 * c - x1 * s;
        q_buf[base + i + half_dim] = x0 * s + x1 * c;
    }

    if (tid < kv_pairs) {
        const int i   = tid % half_dim;
        const int tmp = tid / half_dim;
        const int h   = tmp % n_head_kv;
        const int t   = tmp / n_head_kv;
        const int pos = pos_base + t;
        float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            freq = (rf > 1e20f) ? 0.0f : (freq / rf);
        }
        float s, c;
        __sincosf(static_cast<float>(pos) * freq, &s, &c);
        const int    kv_dim = n_head_kv * head_dim;
        const size_t in_b   = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + h * head_dim;
        const size_t out_b  = static_cast<size_t>(pos) * static_cast<size_t>(kv_dim) + h * head_dim;

        const float kx0 = k_in[in_b + i];
        const float kx1 = k_in[in_b + i + half_dim];
        k_cache_layer[out_b + i]            = __float2half(kx0 * c - kx1 * s);
        k_cache_layer[out_b + i + half_dim] = __float2half(kx0 * s + kx1 * c);

        v_cache_layer[out_b + i]            = __float2half(v_in[in_b + i]);
        v_cache_layer[out_b + i + half_dim] = __float2half(v_in[in_b + i + half_dim]);
    }
}

// ============================================================================
// 6. Wave32 Online-Softmax GQA Attention (FP16 KV Cache)
// ============================================================================
__global__ void gqa_attention_decode_f16_kernel(const float* __restrict__ q,
                                                const __half* __restrict__ k_cache,
                                                const __half* __restrict__ v_cache,
                                                float* __restrict__ out,
                                                int n_head,
                                                int n_head_kv,
                                                int head_dim,
                                                int n_past,
                                                const int* __restrict__ d_pos,
                                                float scale,
                                                int ring_len = 0) {
    const int h      = blockIdx.x;
    if (h >= n_head) return;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_warp = blockDim.x >> 5; // 8 warps = 256 threads

    const int kv_h    = h / (n_head / n_head_kv);
    const int kv_dim  = n_head_kv * head_dim;
    const int raw_len = (d_pos ? *d_pos : n_past) + 1;
    const int kv_len  = (ring_len > 0 && raw_len > ring_len) ? ring_len : raw_len;

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][512];

    if (head_dim == 64) {
        const float2 q2 = reinterpret_cast<const float2*>(q + h * 64)[lane];
        float2 o2 = make_float2(0.0f, 0.0f);
        float m_w = -1e20f;
        float l_w = 0.0f;

        for (int t = wid; t < kv_len; t += n_warp) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * 64);
            const float2 k2 = __half22float2(reinterpret_cast<const __half2*>(k_cache + base)[lane]);
            float dot = fmaf(q2.x, k2.x, q2.y * k2.y);
            dot = wave32_allreduce_sum(dot) * scale;

            const float m_new = fmaxf(m_w, dot);
            const float alpha = __expf(m_w - m_new);
            const float p     = __expf(dot - m_new);
            l_w = fmaf(l_w, alpha, p);

            const float2 v2 = __half22float2(reinterpret_cast<const __half2*>(v_cache + base)[lane]);
            o2.x = fmaf(p, v2.x, o2.x * alpha);
            o2.y = fmaf(p, v2.y, o2.y * alpha);
            m_w  = m_new;
        }

        if (lane == 0) {
            sm_m[wid] = (l_w > 0.0f) ? m_w : -FLT_MAX;
            sm_l[wid] = l_w;
        }
        sm_o[wid][lane * 2]     = o2.x;
        sm_o[wid][lane * 2 + 1] = o2.y;
        __syncthreads();

        if (wid == 0) {
            float m_all = -FLT_MAX;
            for (int w = 0; w < n_warp; ++w) {
                if (sm_l[w] > 0.0f) m_all = fmaxf(m_all, sm_m[w]);
            }
            float l_all = 0.0f;
            float w_fac[8];
            for (int w = 0; w < n_warp; ++w) {
                w_fac[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - m_all) : 0.0f;
                l_all += sm_l[w] * w_fac[w];
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int w = 0; w < n_warp; ++w) {
                acc0 = fmaf(sm_o[w][lane * 2],     w_fac[w], acc0);
                acc1 = fmaf(sm_o[w][lane * 2 + 1], w_fac[w], acc1);
            }
            reinterpret_cast<float2*>(out + h * 64)[lane] = make_float2(acc0 * inv_l, acc1 * inv_l);
        }
        return;
    }

    float q_reg[16];
    float o_reg[16];
    int   n_elem = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_elem] = q[h * head_dim + d];
        o_reg[n_elem] = 0.0f;
        n_elem++;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t = wid; t < kv_len; t += n_warp) {
        const __half* kt = k_cache + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;
        const __half* vt = v_cache + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;

        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(q_reg[e++], __half2float(kt[d]), dot);
        }
        dot = wave32_allreduce_sum(dot) * scale;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float p     = __expf(dot - m_new);
        l_w = fmaf(l_w, alpha, p);

        e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            o_reg[e] = fmaf(p, __half2float(vt[d]), o_reg[e] * alpha);
            e++;
        }
        m_w = m_new;
    }

    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    {
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            sm_o[wid][d] = o_reg[e++];
        }
    }
    __syncthreads();

    if (wid == 0) {
        float m_all = -FLT_MAX;
        for (int w = 0; w < n_warp; ++w) {
            if (sm_l[w] > 0.0f) m_all = fmaxf(m_all, sm_m[w]);
        }
        float l_all = 0.0f;
        float w_fac[8];
        for (int w = 0; w < n_warp; ++w) {
            w_fac[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - m_all) : 0.0f;
            l_all += sm_l[w] * w_fac[w];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float acc = 0.0f;
            for (int w = 0; w < n_warp; ++w) {
                acc = fmaf(sm_o[w][d], w_fac[w], acc);
            }
            out[h * head_dim + d] = acc * inv_l;
        }
    }
}

// 4-Wave (128 threads) half2 向量化 Prefill FlashAttention：支持任意偶数 head_dim <= 512 与滑窗 ring_len
__global__ void gqa_attention_prefill_fast_f16_kernel(const float* __restrict__ q,
                                                      const __half* __restrict__ k_cache,
                                                      const __half* __restrict__ v_cache,
                                                      float* __restrict__ out,
                                                      int L,
                                                      int n_head,
                                                      int n_head_kv,
                                                      int head_dim,
                                                      int n_past,
                                                      float scale,
                                                      int ring_len) {
    const int q_idx = blockIdx.x;
    const int h     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    if (q_idx >= L || h >= n_head) return;

    const int kv_h    = h / (n_head / n_head_kv);
    const int kv_dim  = n_head_kv * head_dim;
    const int kv_len  = n_past + q_idx + 1;
    const int t_start = (ring_len > 0 && kv_len > ring_len) ? (kv_len - ring_len) : 0;
    const int half2_d = head_dim >> 1;

    const float2* q_ptr2 = reinterpret_cast<const float2*>(
        q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim));
    float* o_ptr = out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);

    float2 q_reg[8];
    float2 o_reg[8];
    int n_pair = 0;
    for (int p = lane; p < half2_d; p += 32) {
        q_reg[n_pair] = q_ptr2[p];
        o_reg[n_pair] = make_float2(0.0f, 0.0f);
        n_pair++;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t = t_start + wid; t < kv_len; t += 4) {
        const int slot_t = (ring_len > 0) ? (t % ring_len) : t;
        const __half2* kt2 = reinterpret_cast<const __half2*>(
            k_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);
        const __half2* vt2 = reinterpret_cast<const __half2*>(
            v_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);

        float dot = 0.0f;
        int e = 0;
        for (int p = lane; p < half2_d; p += 32) {
            const float2 kf = __half22float2(kt2[p]);
            dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
            e++;
        }
        dot = wave32_allreduce_sum(dot) * scale;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float prob  = __expf(dot - m_new);
        l_w = fmaf(l_w, alpha, prob);

        e = 0;
        for (int p = lane; p < half2_d; p += 32) {
            const float2 vf = __half22float2(vt2[p]);
            o_reg[e].x = fmaf(prob, vf.x, o_reg[e].x * alpha);
            o_reg[e].y = fmaf(prob, vf.y, o_reg[e].y * alpha);
            e++;
        }
        m_w = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][512];

    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    int e = 0;
    for (int p = lane; p < half2_d; p += 32) {
        sm_o[wid][(p << 1) + 0] = o_reg[e].x;
        sm_o[wid][(p << 1) + 1] = o_reg[e].y;
        e++;
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 4; ++w) m_max = fmaxf(m_max, sm_m[w]);

    float w_scale[4];
    float l_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        w_scale[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - m_max) : 0.0f;
        l_sum += sm_l[w] * w_scale[w];
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    for (int d = tid; d < head_dim; d += 128) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) acc = fmaf(sm_o[w][d], w_scale[w], acc);
        o_ptr[d] = acc * inv_l;
    }
}

// 2D Tiled Prefill FlashAttention (head_dim == 64): 16 Queries 共享 32 个 KV 的 LDS Tile (KV 带宽降低 16x)
__global__ __launch_bounds__(256)
void gqa_attention_prefill_tiled2d_hd64_f16_kernel(const float* __restrict__ q,
                                                   const __half* __restrict__ k_cache,
                                                   const __half* __restrict__ v_cache,
                                                   float* __restrict__ out,
                                                   int L,
                                                   int n_head,
                                                   int n_head_kv,
                                                   int n_past,
                                                   float scale) {
    constexpr int BM = 16;
    constexpr int BK = 32;
    const int q_base = blockIdx.x * BM;
    const int h      = blockIdx.y;
    if (q_base >= L || h >= n_head) return;

    const int tid    = threadIdx.x; // 0..255 (8 waves)
    const int wid    = tid >> 5;    // 0..7 -> handles 2 queries
    const int lane   = tid & 31;    // 0..31 -> handles 2 dims (float2) of head_dim=64
    const int kv_h   = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * 64;

    __shared__ __align__(16) __half2 smK[BK][32];
    __shared__ __align__(16) __half2 smV[BK][32];

    const int q_i0 = q_base + wid * 2;
    const int q_i1 = q_i0 + 1;
    const float2 q0 = (q_i0 < L)
        ? reinterpret_cast<const float2*>(q + (static_cast<size_t>(q_i0) * static_cast<size_t>(n_head) + h) * 64)[lane]
        : make_float2(0.0f, 0.0f);
    const float2 q1 = (q_i1 < L)
        ? reinterpret_cast<const float2*>(q + (static_cast<size_t>(q_i1) * static_cast<size_t>(n_head) + h) * 64)[lane]
        : make_float2(0.0f, 0.0f);

    float2 o0 = make_float2(0.0f, 0.0f);
    float2 o1 = make_float2(0.0f, 0.0f);
    float  m0 = -FLT_MAX, l0 = 0.0f;
    float  m1 = -FLT_MAX, l1 = 0.0f;

    const int max_kv_len = n_past + min(L - 1, q_base + BM - 1) + 1;
    const int kv_limit0  = n_past + q_i0 + 1;
    const int kv_limit1  = n_past + q_i1 + 1;

    for (int t0 = 0; t0 < max_kv_len; t0 += BK) {
        const int r = tid >> 5;
        const int c = tid & 31;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kr = r + step * 8;
            const int gt = t0 + kr;
            if (gt < max_kv_len) {
                const size_t base = static_cast<size_t>(gt) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * 64);
                smK[kr][c] = reinterpret_cast<const __half2*>(k_cache + base)[c];
                smV[kr][c] = reinterpret_cast<const __half2*>(v_cache + base)[c];
            }
        }
        __syncthreads();

        const int t_end = min(BK, max_kv_len - t0);
        for (int kt = 0; kt < t_end; ++kt) {
            const int gt = t0 + kt;
            const float2 kf = __half22float2(smK[kt][lane]);
            const float2 vf = __half22float2(smV[kt][lane]);

            if (q_i0 < L && gt < kv_limit0) {
                float dot0 = wave32_allreduce_sum(fmaf(q0.x, kf.x, q0.y * kf.y)) * scale;
                const float mn = fmaxf(m0, dot0);
                const float al = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - mn);
                const float pr = __expf(dot0 - mn);
                l0 = fmaf(l0, al, pr);
                o0.x = fmaf(pr, vf.x, o0.x * al);
                o0.y = fmaf(pr, vf.y, o0.y * al);
                m0 = mn;
            }
            if (q_i1 < L && gt < kv_limit1) {
                float dot1 = wave32_allreduce_sum(fmaf(q1.x, kf.x, q1.y * kf.y)) * scale;
                const float mn = fmaxf(m1, dot1);
                const float al = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - mn);
                const float pr = __expf(dot1 - mn);
                l1 = fmaf(l1, al, pr);
                o1.x = fmaf(pr, vf.x, o1.x * al);
                o1.y = fmaf(pr, vf.y, o1.y * al);
                m1 = mn;
            }
        }
        __syncthreads();
    }

    if (q_i0 < L) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        reinterpret_cast<float2*>(out + (static_cast<size_t>(q_i0) * static_cast<size_t>(n_head) + h) * 64)[lane] =
            make_float2(o0.x * inv0, o0.y * inv0);
    }
    if (q_i1 < L) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        reinterpret_cast<float2*>(out + (static_cast<size_t>(q_i1) * static_cast<size_t>(n_head) + h) * 64)[lane] =
            make_float2(o1.x * inv1, o1.y * inv1);
    }
}

// ============================================================================
// 7. 逐元素算子、融合激活量化与辅助核
// ============================================================================
__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

__global__ void fused_swiglu_quant_q8_1_kernel(const float* __restrict__ gate,
                                               const float* __restrict__ up,
                                               int8_t* __restrict__ x_qs,
                                               float* __restrict__ x_d,
                                               int total_blocks) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid;
    if (blk >= total_blocks) return;
    const int   idx  = (blk << 5) + lane;
    const float g    = gate[idx];
    const float v    = (g / (1.0f + __expf(-g))) * up[idx];
    const float amax = wave32_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    x_qs[idx] = static_cast<int8_t>(q);
    if (lane == 0) x_d[blk] = d;
}

__global__ void geglu_kernel(const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ y,
                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu_tanh_approx(gate[i]) * up[i];
}

__global__ void fused_geglu_quant_q8_1_kernel(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              int8_t* __restrict__ x_qs,
                                              float* __restrict__ x_d,
                                              int total_blocks) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk  = blockIdx.x * 4 + wid;
    if (blk >= total_blocks) return;
    const int   idx  = (blk << 5) + lane;
    const float v    = gelu_tanh_approx(gate[idx]) * up[idx];
    const float amax = wave32_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    x_qs[idx] = static_cast<int8_t>(q);
    if (lane == 0) x_d[blk] = d;
}

__global__ void residual_add_kernel(float* __restrict__ x, const float* __restrict__ branch, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += branch[i];
}

__global__ void relu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(0.0f, x[i]);
}

__global__ void silu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        y[i] = v / (1.0f + __expf(-v));
    }
}

__global__ void sigmoid_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = 1.0f / (1.0f + __expf(-x[i]));
    }
}

__global__ void conv1d_f32_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  const float* __restrict__ b,
                                  float* __restrict__ y,
                                  int L_in, int Cin, int K, int Cout,
                                  int stride, int pad, int dil, int groups, int L_out) {
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (oc >= Cout || t >= L_out) return;
    const int cin_g  = Cin / groups;
    const int cout_g = Cout / groups;
    const int g      = oc / cout_g;
    float acc = b ? b[oc] : 0.0f;
    const float* wrow = w + static_cast<size_t>(oc) * static_cast<size_t>(K * cin_g);
    for (int ki = 0; ki < K; ++ki) {
        const int tin = t * stride - pad + ki * dil;
        if (tin < 0 || tin >= L_in) continue;
        const float* xrow = x + static_cast<size_t>(tin) * Cin + g * cin_g;
        const float* wk   = wrow + static_cast<size_t>(ki) * cin_g;
        for (int ci = 0; ci < cin_g; ++ci) acc += xrow[ci] * wk[ci];
    }
    y[static_cast<size_t>(t) * Cout + oc] = acc;
}

__global__ void mean_pool_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int L, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int t = 0; t < L; ++t) acc += x[static_cast<size_t>(t) * D + d];
    y[d] = (L > 0) ? (acc / static_cast<float>(L)) : 0.0f;
}

__global__ void l2_norm_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int L, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= L) return;
    const float* xr = x + static_cast<size_t>(row) * D;
    float*       yr = y + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += xr[i] * xr[i];
    const float inv = rsqrtf(ss + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv;
}

__global__ void transpose_2d_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = rows * cols;
    if (idx >= tot) return;
    const int r = idx / cols;
    const int c = idx % cols;
    y[static_cast<size_t>(c) * rows + r] = x[idx];
}

__global__ void gelu_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu_tanh_approx(x[i]);
}

__global__ void ew_mul_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

__global__ void ew_add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void scale_f32_kernel(const float* __restrict__ x, const float* __restrict__ w_scalar, float factor, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = w_scalar ? w_scalar[0] : factor;
        out[i] = x[i] * s;
    }
}

__global__ void slice_feat_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, int L, int in_dim, int offset, int out_dim) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = L * out_dim;
    if (tid >= total) return;
    const int row = tid / out_dim;
    const int col = tid - row * out_dim;
    dst[tid] = src[static_cast<size_t>(row) * static_cast<size_t>(in_dim) + offset + col];
}

__global__ void logit_softcap_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (cap > 0.0f) ? (cap * tanhf(x[i] / cap)) : x[i];
}

// ============================================================================
// 8. 两段式 GPU Argmax、Decode 状态步进、训练反向与优化器
// ============================================================================
__global__ void argmax_stage1_kernel(const float* __restrict__ logits,
                                     int n,
                                     float* __restrict__ block_vals,
                                     int32_t* __restrict__ block_idxs) {
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_vals[blockIdx.x] = sv[0];
        block_idxs[blockIdx.x] = si[0];
    }
}

__global__ void argmax_stage2_kernel(const float* __restrict__ block_vals,
                                     const int32_t* __restrict__ block_idxs,
                                     int n_blocks,
                                     int32_t* __restrict__ out_token) {
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        if (block_vals[i] > best_v) { best_v = block_vals[i]; best_i = block_idxs[i]; }
    }
    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + s];
            si[threadIdx.x] = si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_token = si[0];
}

__global__ void advance_decode_state_kernel(int32_t* __restrict__ d_token,
                                            int* __restrict__ d_pos,
                                            const int32_t* __restrict__ d_out_token,
                                            int32_t* __restrict__ d_history,
                                            int step) {
    if (threadIdx.x == 0) {
        const int32_t tok = *d_out_token;
        *d_token = tok;
        *d_pos += 1;
        if (d_history) d_history[step] = tok;
    }
}

__global__ void relu_backward_kernel(const float* __restrict__ x, const float* __restrict__ dy, float* __restrict__ dx, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = (x[i] > 0.0f) ? dy[i] : 0.0f;
}

__global__ void silu_backward_kernel(const float* __restrict__ x, const float* __restrict__ dy, float* __restrict__ dx, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        const float s = 1.0f / (1.0f + __expf(-v));
        dx[i] = dy[i] * (s + v * s * (1.0f - s));
    }
}

__global__ void reduce_cols_sum_kernel(const float* __restrict__ dy, float* __restrict__ gb, int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += dy[static_cast<size_t>(r) * cols + c];
    gb[c] = s;
}

__global__ void adamw_step_kernel(float* __restrict__ w, const float* __restrict__ g,
                                  float* __restrict__ m, float* __restrict__ v,
                                  int n, float lr, float beta1, float beta2,
                                  float eps, float wd, float bc1, float bc2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    const float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float mh = mi / bc1;
    const float vh = vi / bc2;
    w[i] = w[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
}

__global__ void sgd_step_kernel(float* __restrict__ w, const float* __restrict__ g, int n, float lr, float wd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    w[i] -= lr * (g[i] + wd * w[i]);
}

} // namespace llmoo::rocm_kernels
