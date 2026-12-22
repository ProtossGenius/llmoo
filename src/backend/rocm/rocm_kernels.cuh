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
                                   float eps,
                                   bool add_one = false) {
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
        const float wi = w ? (add_one ? (1.0f + w[i]) : w[i]) : 1.0f;
        yr[i] = xr[i] * inv_rms * wi;
    }
}

__global__ void fused_residual_rmsnorm_f32_kernel(float* __restrict__ x,
                                                  const float* __restrict__ branch,
                                                  const float* __restrict__ w,
                                                  float* __restrict__ y,
                                                  int L,
                                                  int D,
                                                  float eps,
                                                  bool add_one = false) {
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
        const float wi = add_one ? (1.0f + w[i]) : w[i];
        yr[i] = xr[i] * inv_rms * wi;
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
                                                         float eps,
                                                         float* __restrict__ y_s = nullptr,
                                                         bool add_one = false) {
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
    float*       sr  = y_s    ? (y_s + static_cast<size_t>(row) * static_cast<size_t>(n_blocks)) : nullptr;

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
        const float wi   = add_one ? (1.0f + w[idx]) : w[idx];
        const float v    = xr[idx] * inv_rms * wi;
        if (yr) yr[idx]  = v;
        const float amax = wave32_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        qsr[idx] = static_cast<int8_t>(q);
        if (sr) {
            float bsum = wave32_reduce_sum(static_cast<float>(q) * d);
            if (lane == 0) sr[b] = bsum;
        }
        if (lane == 0) dr[b] = d;
    }
}

__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ x,
                                            int8_t* __restrict__ out_qs,
                                            float* __restrict__ out_d,
                                            int n_blocks,
                                            float* __restrict__ out_s = nullptr) {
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
    if (out_s) {
        float bsum = wave32_reduce_sum(static_cast<float>(q) * d);
        if (lane == 0) out_s[b] = bsum;
    }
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
// 5. RoPE NeoX & KV Cache Append (支持设备端 d_pos 兼容 HIP Graph，支持 partial RoPE 与 ring_len)
// ============================================================================
__global__ void rope_neox_kernel(const float* __restrict__ x_in,
                                 float* __restrict__ x_out,
                                 int L,
                                 int n_heads,
                                 int head_dim,
                                 int n_past,
                                 const int* __restrict__ d_pos,
                                 float rope_base,
                                 const float* __restrict__ rope_freqs = nullptr,
                                 int rope_dim = 0,
                                 bool interleaved = false) {
    const int half_dim = head_dim >> 1;
    const int rdim     = (rope_dim > 0 && rope_dim < head_dim) ? rope_dim : head_dim;
    const int half_r   = rdim >> 1;
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int total    = L * n_heads * half_dim;
    if (tid >= total) return;

    const int i   = tid % half_dim;
    const int tmp = tid / half_dim;
    const int h   = tmp % n_heads;
    const int t   = tmp / n_heads;

    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + h) * static_cast<size_t>(head_dim);
    if (i < half_r) {
        const int pos = (d_pos ? *d_pos : n_past) + t;
        float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            freq = (rf > 1e20f) ? 0.0f : (freq / rf);
        }
        const float angle = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(angle, &s, &c);

        const int i0 = interleaved ? (i * 2) : i;
        const int i1 = interleaved ? (i * 2 + 1) : (i + half_r);
        const float x0 = x_in[base + i0];
        const float x1 = x_in[base + i1];
        x_out[base + i0] = x0 * c - x1 * s;
        x_out[base + i1] = x0 * s + x1 * c;
    } else {
        const int p0 = rdim + (i - half_r) * 2;
        x_out[base + p0]     = x_in[base + p0];
        x_out[base + p0 + 1] = x_in[base + p0 + 1];
    }
}

__global__ void fused_rope_neox_cache_append_f16_kernel(const float* __restrict__ k_in,
                                                        __half* __restrict__ k_cache_layer,
                                                        int L,
                                                        int n_head_kv,
                                                        int head_dim,
                                                        int n_past,
                                                        const int* __restrict__ d_pos,
                                                        float rope_base,
                                                        const float* __restrict__ rope_freqs = nullptr,
                                                        int rope_dim = 0,
                                                        int ring_len = 0,
                                                        bool interleaved = false) {
    const int half_dim = head_dim >> 1;
    const int rdim     = (rope_dim > 0 && rope_dim < head_dim) ? rope_dim : head_dim;
    const int half_r   = rdim >> 1;
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int total    = L * n_head_kv * half_dim;
    if (tid >= total) return;

    const int i   = tid % half_dim;
    const int tmp = tid / half_dim;
    const int h   = tmp % n_head_kv;
    const int t   = tmp / n_head_kv;

    const int pos    = (d_pos ? *d_pos : n_past) + t;
    const int slot   = (ring_len > 0) ? (pos % ring_len) : pos;
    const int kv_dim = n_head_kv * head_dim;
    const size_t in_b  = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + h * head_dim;
    const size_t out_b = static_cast<size_t>(slot) * static_cast<size_t>(kv_dim) + h * head_dim;

    if (i < half_r) {
        float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
        if (rope_freqs) {
            const float rf = rope_freqs[i];
            freq = (rf > 1e20f) ? 0.0f : (freq / rf);
        }
        const float angle = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(angle, &s, &c);

        const int i0 = interleaved ? (i * 2) : i;
        const int i1 = interleaved ? (i * 2 + 1) : (i + half_r);
        const float x0 = k_in[in_b + i0];
        const float x1 = k_in[in_b + i1];
        k_cache_layer[out_b + i0] = __float2half(x0 * c - x1 * s);
        k_cache_layer[out_b + i1] = __float2half(x0 * s + x1 * c);
    } else {
        const int p0 = rdim + (i - half_r) * 2;
        k_cache_layer[out_b + p0]     = __float2half(k_in[in_b + p0]);
        k_cache_layer[out_b + p0 + 1] = __float2half(k_in[in_b + p0 + 1]);
    }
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

// ============================================================================
// 9. Universal Multimodal/Vision Kernels (LayerNorm, SliceQKV, SpatialMerge, Bidir/CrossAttn)
// ============================================================================
__global__ void layernorm_f32_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     const float* __restrict__ b,
                                     float* __restrict__ y,
                                     int rows,
                                     int dim,
                                     float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(dim);
    float*       yr = y + static_cast<size_t>(row) * static_cast<size_t>(dim);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
    sum = wave32_reduce_sum(sum);
    __shared__ float sm[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float mean = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        mean = wave32_reduce_sum(mean) / static_cast<float>(dim);
        if (lane == 0) sm[0] = mean;
    }
    __syncthreads();
    const float mean = sm[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        var = fmaf(d, d, var);
    }
    var = wave32_reduce_sum(var);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = wave32_reduce_sum(v) / static_cast<float>(dim);
        if (lane == 0) sm[0] = rsqrtf(v + eps);
    }
    __syncthreads();
    const float inv_std = sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (w) v *= w[i];
        if (b) v += b[i];
        yr[i] = v;
    }
}

__global__ void slice_qkv_f32_kernel(const float* __restrict__ qkv,
                                     float* __restrict__ q,
                                     float* __restrict__ k,
                                     float* __restrict__ v,
                                     int L,
                                     int d) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = L * d;
    if (tid >= total) return;
    const int t = tid / d;
    const int c = tid % d;
    const float* row = qkv + static_cast<size_t>(t) * static_cast<size_t>(3 * d);
    q[tid] = row[c];
    k[tid] = row[d + c];
    v[tid] = row[2 * d + c];
}

__global__ void spatial_merge_2x2_f32_kernel(const float* __restrict__ src,
                                             float* __restrict__ dst,
                                             int n_out_tokens,
                                             int d) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_out_tokens * 4 * d;
    if (tid >= total) return;
    dst[tid] = src[tid];
}

__global__ void bidir_attention_f32_kernel(const float* __restrict__ q,
                                           const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           float* __restrict__ out,
                                           int L,
                                           int n_head,
                                           int head_dim,
                                           float scale) {
    const int q_idx = blockIdx.x;
    const int h     = blockIdx.y;
    const int lane  = threadIdx.x;
    if (q_idx >= L || h >= n_head || lane >= 32) return;

    const int dim = n_head * head_dim;
    const float* qp = q   + static_cast<size_t>(q_idx) * dim + h * head_dim;
    float*       op = out + static_cast<size_t>(q_idx) * dim + h * head_dim;

    float q_reg[16];
    float o_reg[16];
    int n_elem = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_elem] = qp[d];
        o_reg[n_elem] = 0.0f;
        n_elem++;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    for (int t = 0; t < L; ++t) {
        const float* kt = k + static_cast<size_t>(t) * dim + h * head_dim;
        const float* vt = v + static_cast<size_t>(t) * dim + h * head_dim;
        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(q_reg[e++], kt[d], dot);
        dot = wave32_allreduce_sum(dot) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float p     = __expf(dot - m_new);
        l_w = fmaf(l_w, alpha, p);
        e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            o_reg[e] = fmaf(p, vt[d], o_reg[e] * alpha);
            e++;
        }
        m_w = m_new;
    }
    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    int e = 0;
    for (int d = lane; d < head_dim; d += 32) op[d] = o_reg[e++] * inv_l;
}

__global__ void cross_attention_f32_kernel(const float* __restrict__ q,
                                           const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           float* __restrict__ out,
                                           int Lq,
                                           int Lk,
                                           int n_head,
                                           int n_head_kv,
                                           int head_dim,
                                           float scale) {
    const int qi   = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    if (qi >= Lq || h >= n_head || lane >= 32) return;
    const int gsz = (n_head_kv > 0 && n_head >= n_head_kv) ? (n_head / n_head_kv) : 1;
    const int kh  = h / gsz;
    const float* qh = q   + static_cast<size_t>(qi) * (n_head * head_dim) + h * head_dim;
    float*       oh = out + static_cast<size_t>(qi) * (n_head * head_dim) + h * head_dim;

    float m = -1e30f;
    for (int ki = 0; ki < Lk; ++ki) {
        const float* kptr = k + static_cast<size_t>(ki) * (n_head_kv * head_dim) + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], kptr[d], dot);
        dot = wave32_allreduce_sum(dot) * scale;
        if (dot > m) m = dot;
    }
    float l = 0.0f;
    for (int d = lane; d < head_dim; d += 32) oh[d] = 0.0f;
    for (int ki = 0; ki < Lk; ++ki) {
        const float* kptr = k + static_cast<size_t>(ki) * (n_head_kv * head_dim) + kh * head_dim;
        const float* vptr = v + static_cast<size_t>(ki) * (n_head_kv * head_dim) + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], kptr[d], dot);
        const float w = __expf(wave32_allreduce_sum(dot) * scale - m);
        l += w;
        for (int d = lane; d < head_dim; d += 32) oh[d] = fmaf(w, vptr[d], oh[d]);
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = lane; d < head_dim; d += 32) oh[d] *= inv;
}

// ============================================================================
// 10. Physical-Wall RDNA3 Kernels: Native Q4_0 / Q4_K / Q6_K (dp4a GEMV + FP16 Chunked Dequant + Embedding),
//     FusedLinearResidual, and Split-K FlashDecoding GQA (Wave32)
// ============================================================================
__device__ __forceinline__ float load_half_unaligned(const uint8_t* p) {
    uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    __half hv = *reinterpret_cast<const __half*>(&h);
    return __half2float(hv);
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ int pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<int>(static_cast<uint8_t>(a))) |
           (static_cast<int>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<int>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<int>(static_cast<uint8_t>(d)) << 24);
}

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

__global__ void cast_f16_chunk_to_f32_bias_kernel(const __half* __restrict__ src_cm, // [rc, L] col-major (ld=rc)
                                                  const float* __restrict__ bias,
                                                  float* __restrict__ dst_cm,        // [out_dim, L] col-major (ld=out_dim)
                                                  int r0,
                                                  int rc,
                                                  int out_dim,
                                                  int L) {
    const size_t tot = static_cast<size_t>(rc) * static_cast<size_t>(L);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int r = static_cast<int>(idx % static_cast<size_t>(rc));
    const int c = static_cast<int>(idx / static_cast<size_t>(rc));
    const int gr = r0 + r;
    float v = __half2float(src_cm[idx]);
    if (bias) v += bias[gr];
    dst_cm[static_cast<size_t>(c) * static_cast<size_t>(out_dim) + gr] = v;
}

// Q8_0 GEMV with fused residual add (FusedLinearResidual)
__global__ void gemv_q8_0_q8_1_res_kernel(const int8_t* __restrict__ w_qs,
                                          const __half* __restrict__ w_d,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ residual,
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
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// 4-Row/Wave Q8_0 GEMV with optional fused residual add
__global__ __launch_bounds__(128)
void gemv_q8_0_q8_1_blk32_4row_res_kernel(const int8_t* __restrict__ w_qs,
                                          const __half* __restrict__ w_d,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ residual,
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
        y[r0] = acc0 + (bias ? bias[r0] : 0.0f) + (residual ? residual[r0] : 0.0f);
        if (row_base + 1 < out_dim) y[row_base + 1] = acc1 + (bias ? bias[row_base + 1] : 0.0f) + (residual ? residual[row_base + 1] : 0.0f);
        if (row_base + 2 < out_dim) y[row_base + 2] = acc2 + (bias ? bias[row_base + 2] : 0.0f) + (residual ? residual[row_base + 2] : 0.0f);
        if (row_base + 3 < out_dim) y[row_base + 3] = acc3 + (bias ? bias[row_base + 3] : 0.0f) + (residual ? residual[row_base + 3] : 0.0f);
    }
}

// Native Q4_0 -> Q8_1 dp4a Wave32 GEMV (18 bytes / 32 weights)
__global__ void gemv_q4_0_q8_1_kernel(const uint8_t* __restrict__ w_raw,
                                      const float* __restrict__ bias,
                                      const float* __restrict__ residual,
                                      const int8_t* __restrict__ x_qs,
                                      const float* __restrict__ x_d,
                                      const float* __restrict__ x_s,
                                      float* __restrict__ y,
                                      int out_dim,
                                      int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 18u;
    float acc = 0.0f;

    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * 18u;
        const float dw = load_half_unaligned(bp);
        const uint8_t* qs = bp + 2;
        const int* x_i32 = reinterpret_cast<const int*>(x_qs + (b << 5));

        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t q0 = qs[j * 4 + 0], q1 = qs[j * 4 + 1], q2 = qs[j * 4 + 2], q3 = qs[j * 4 + 3];
            int lo = pack_i8x4(static_cast<int8_t>(q0 & 0xF), static_cast<int8_t>(q1 & 0xF),
                               static_cast<int8_t>(q2 & 0xF), static_cast<int8_t>(q3 & 0xF));
            int hi = pack_i8x4(static_cast<int8_t>(q0 >> 4), static_cast<int8_t>(q1 >> 4),
                               static_cast<int8_t>(q2 >> 4), static_cast<int8_t>(q3 >> 4));
            dot = dp4a_i8(lo, x_i32[j], dot);
            dot = dp4a_i8(hi, x_i32[j + 4], dot);
        }
        acc = fmaf(dw, static_cast<float>(dot) * x_d[b] - 8.0f * x_s[b], acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Physical-Wall Native Q4_K -> Q8_1 dp4a Wave32 2-Row GEMV (8 lanes/super-block, 128B coalesced uint4 loads, 2x activation reuse!)
__global__ void gemv_q4_k_q8_1_kernel(const uint8_t* __restrict__ w_raw,
                                      const float* __restrict__ bias,
                                      const float* __restrict__ residual,
                                      const int8_t* __restrict__ x_qs,
                                      const float* __restrict__ x_d,
                                      const float* __restrict__ x_s,
                                      float* __restrict__ y,
                                      int out_dim,
                                      int in_dim) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 2;
    if (row_base >= out_dim) return;
    const int r0 = row_base;
    const int r1 = (row_base + 1 < out_dim) ? (row_base + 1) : r0;

    const int n_sblocks = in_dim >> 8;
    const size_t row_stride = static_cast<size_t>(n_sblocks) * 144u;
    const uint8_t* row0 = w_raw + static_cast<size_t>(r0) * row_stride;
    const uint8_t* row1 = w_raw + static_cast<size_t>(r1) * row_stride;

    const int sb_off    = lane >> 3;
    const int tid_in_sb = lane & 7;
    const int g         = tid_in_sb >> 1;
    const int part      = tid_in_sb & 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int sb = sb_off; sb < n_sblocks; sb += 4) {
        const int blk0 = sb * 8 + 2 * g + 0;
        const int blk1 = sb * 8 + 2 * g + 1;
        const int4 xv0 = *reinterpret_cast<const int4*>(x_qs + (blk0 << 5) + part * 16);
        const int4 xv1 = *reinterpret_cast<const int4*>(x_qs + (blk1 << 5) + part * 16);
        const float xd0 = x_d[blk0], xd1 = x_d[blk1];
        const float xs0 = (part == 0) ? x_s[blk0] : 0.0f;
        const float xs1 = (part == 0) ? x_s[blk1] : 0.0f;

        {
            const uint8_t* bp = row0 + static_cast<size_t>(sb) * 144u;
            const float d = load_half_unaligned(bp), dmin = load_half_unaligned(bp + 2);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(2 * g + 0, bp + 4, sc0, m0);
            get_scale_min_k4_dev(2 * g + 1, bp + 4, sc1, m1);
            const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + g * 32 + part * 16);
            int d0 = dp4a_i8(static_cast<int>(qv.x & 0x0F0F0F0Fu), xv0.x, 0);
            d0 = dp4a_i8(static_cast<int>(qv.y & 0x0F0F0F0Fu), xv0.y, d0);
            d0 = dp4a_i8(static_cast<int>(qv.z & 0x0F0F0F0Fu), xv0.z, d0);
            d0 = dp4a_i8(static_cast<int>(qv.w & 0x0F0F0F0Fu), xv0.w, d0);
            int d1 = dp4a_i8(static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
            d1 = dp4a_i8(static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu), xv1.y, d1);
            d1 = dp4a_i8(static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu), xv1.z, d1);
            d1 = dp4a_i8(static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu), xv1.w, d1);
            acc0 = fmaf(d * static_cast<float>(sc0) * xd0, static_cast<float>(d0), acc0);
            acc0 = fmaf(d * static_cast<float>(sc1) * xd1, static_cast<float>(d1), acc0);
            if (part == 0) acc0 -= dmin * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
        }
        {
            const uint8_t* bp = row1 + static_cast<size_t>(sb) * 144u;
            const float d = load_half_unaligned(bp), dmin = load_half_unaligned(bp + 2);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(2 * g + 0, bp + 4, sc0, m0);
            get_scale_min_k4_dev(2 * g + 1, bp + 4, sc1, m1);
            const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + g * 32 + part * 16);
            int d0 = dp4a_i8(static_cast<int>(qv.x & 0x0F0F0F0Fu), xv0.x, 0);
            d0 = dp4a_i8(static_cast<int>(qv.y & 0x0F0F0F0Fu), xv0.y, d0);
            d0 = dp4a_i8(static_cast<int>(qv.z & 0x0F0F0F0Fu), xv0.z, d0);
            d0 = dp4a_i8(static_cast<int>(qv.w & 0x0F0F0F0Fu), xv0.w, d0);
            int d1 = dp4a_i8(static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
            d1 = dp4a_i8(static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu), xv1.y, d1);
            d1 = dp4a_i8(static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu), xv1.z, d1);
            d1 = dp4a_i8(static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu), xv1.w, d1);
            acc1 = fmaf(d * static_cast<float>(sc0) * xd0, static_cast<float>(d0), acc1);
            acc1 = fmaf(d * static_cast<float>(sc1) * xd1, static_cast<float>(d1), acc1);
            if (part == 0) acc1 -= dmin * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
        }
    }
    acc0 = wave32_reduce_sum(acc0);
    acc1 = wave32_reduce_sum(acc1);
    if (lane == 0) {
        y[r0] = acc0 + (bias ? bias[r0] : 0.0f) + (residual ? residual[r0] : 0.0f);
        if (row_base + 1 < out_dim) {
            y[r1] = acc1 + (bias ? bias[r1] : 0.0f) + (residual ? residual[r1] : 0.0f);
        }
    }
}

// Physical-Wall Native Q6_K -> Q8_1 dp4a Wave32 GEMV (8 lanes/super-block, hardware dp4a_i8, 100% Wave32 utilization)
__global__ void gemv_q6_k_q8_1_kernel(const uint8_t* __restrict__ w_raw,
                                      const float* __restrict__ bias,
                                      const float* __restrict__ residual,
                                      const int8_t* __restrict__ x_qs,
                                      const float* __restrict__ x_d,
                                      float* __restrict__ y,
                                      int out_dim,
                                      int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_sblocks = in_dim >> 8;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 210u;

    // 8 lanes collaborate per 256-weight super-block (4 super-blocks per Wave32 step):
    //   n = (lane & 7) >> 2 (0..1), seg = lane & 3 (0..3 -> 8 bytes l = seg*8..seg*8+7, half16 = seg >> 1)
    const int sb_off = lane >> 3;
    const int n      = (lane >> 2) & 1;
    const int seg    = lane & 3;
    const int half16 = seg >> 1;
    const int l_base = seg * 8;

    float acc = 0.0f;
    for (int sb = sb_off; sb < n_sblocks; sb += 4) {
        const uint8_t* bp   = row_ptr + static_cast<size_t>(sb) * 210u;
        const uint8_t* ql_p = bp + n * 64 + l_base;
        const uint8_t* qh_p = bp + 128 + n * 32 + l_base;
        const int8_t*  sc_p = reinterpret_cast<const int8_t*>(bp + 192) + n * 8;
        const float    d    = load_half_unaligned(bp + 208);

        const int blk_base = sb * 8 + n * 4;
        const int x_base   = (blk_base << 5) + l_base;

        int dot1 = 0, dot2 = 0, dot3 = 0, dot4 = 0;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int o = k * 4;
            uint32_t ql0 = static_cast<uint32_t>(ql_p[o+0]) | (static_cast<uint32_t>(ql_p[o+1]) << 8)
                         | (static_cast<uint32_t>(ql_p[o+2]) << 16) | (static_cast<uint32_t>(ql_p[o+3]) << 24);
            uint32_t ql1 = static_cast<uint32_t>(ql_p[32+o+0]) | (static_cast<uint32_t>(ql_p[32+o+1]) << 8)
                         | (static_cast<uint32_t>(ql_p[32+o+2]) << 16) | (static_cast<uint32_t>(ql_p[32+o+3]) << 24);
            uint32_t qh  = static_cast<uint32_t>(qh_p[o+0]) | (static_cast<uint32_t>(qh_p[o+1]) << 8)
                         | (static_cast<uint32_t>(qh_p[o+2]) << 16) | (static_cast<uint32_t>(qh_p[o+3]) << 24);

            // Reconstruct signed int8x4 (range [-32, 31]) with zero byte-level carry: (val_u8 - 32) == (val_u8 ^ 0x20) ? No, use subtraction per lane (0x20202020 since val_u8 in [0..63] fits unsigned then signed two's complement!)
            // Specifically: each byte b in [0..63]: (b - 32) as int8 is ((b + 0xE0) & 0xFF) where no borrow crosses bytes because we mask or pack cleanly:
            const uint32_t u1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
            const uint32_t u2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t u3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t u4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);

            // Safe SWAR subtract 32 per byte for bytes in [0..63]:
            //   high bit of byte (0x80) = 0; set 0x80 -> [128..191]; subtract 32 (0x20) -> [96..159]; XOR 0x80 -> [-32..31] in exact two's complement!
            const int q1 = static_cast<int>(((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int q2 = static_cast<int>(((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int q3 = static_cast<int>(((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int q4 = static_cast<int>(((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);

            const int x1 = *reinterpret_cast<const int*>(x_qs + x_base + 0  + o);
            const int x2 = *reinterpret_cast<const int*>(x_qs + x_base + 32 + o);
            const int x3 = *reinterpret_cast<const int*>(x_qs + x_base + 64 + o);
            const int x4 = *reinterpret_cast<const int*>(x_qs + x_base + 96 + o);

            dot1 = dp4a_i8(q1, x1, dot1);
            dot2 = dp4a_i8(q2, x2, dot2);
            dot3 = dp4a_i8(q3, x3, dot3);
            dot4 = dp4a_i8(q4, x4, dot4);
        }
        acc = fmaf(d,
                   static_cast<float>(sc_p[half16 + 0]) * x_d[blk_base + 0] * static_cast<float>(dot1)
                 + static_cast<float>(sc_p[half16 + 2]) * x_d[blk_base + 1] * static_cast<float>(dot2)
                 + static_cast<float>(sc_p[half16 + 4]) * x_d[blk_base + 2] * static_cast<float>(dot3)
                 + static_cast<float>(sc_p[half16 + 6]) * x_d[blk_base + 3] * static_cast<float>(dot4),
                   acc);
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Row-chunked GPU dequant to FP16 for RDNA3 WMMA Prefill (hipblasGemmEx) — Wave32 coalesced (32 threads / super-block!)
__global__ void dequant_q4_0_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_blocks = in_dim >> 5;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(n_blocks);
    const size_t bid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blocks) return;
    const int r = static_cast<int>(bid / n_blocks);
    const int b = static_cast<int>(bid % n_blocks);
    const uint8_t* bp = w_raw + (static_cast<size_t>(row_start + r) * n_blocks + b) * 18u;
    const float dw = load_half_unaligned(bp);
    const uint8_t* qs = bp + 2;
    __half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (b << 5));
    for (int j = 0; j < 16; ++j) {
        out[j]      = __float2half(dw * static_cast<float>(static_cast<int>(qs[j] & 0xF) - 8));
        out[j + 16] = __float2half(dw * static_cast<float>(static_cast<int>(qs[j] >> 4)  - 8));
    }
}

// 1 Wave32 (32 threads) per 256-weight Q4_K super-block -> 32x parallelism & 100% coalesced 64B FP16 stores!
__global__ void dequant_q4_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_sblocks = in_dim >> 8;
    const size_t total_sb = static_cast<size_t>(n_rows) * static_cast<size_t>(n_sblocks);
    const size_t sbid = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    if (sbid >= total_sb) return;
    const int r  = static_cast<int>(sbid / n_sblocks);
    const int sb = static_cast<int>(sbid % n_sblocks);
    const uint8_t* bp     = w_raw + (static_cast<size_t>(row_start + r) * n_sblocks + sb) * 144u;
    const float d         = load_half_unaligned(bp);
    const float dmin      = load_half_unaligned(bp + 2);
    const uint8_t* scales = bp + 4;
    const uint8_t* qs     = bp + 16;
    __half* out           = dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8));
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_dev(2 * g + 0, scales, sc0, m0);
        get_scale_min_k4_dev(2 * g + 1, scales, sc1, m1);
        const float d0 = d * sc0, min0 = dmin * m0;
        const float d1 = d * sc1, min1 = dmin * m1;
        const uint8_t q = qs[g * 32 + l];
        out[(2 * g + 0) * 32 + l] = __float2half(d0 * static_cast<float>(q & 0xF) - min0);
        out[(2 * g + 1) * 32 + l] = __float2half(d1 * static_cast<float>(q >> 4)  - min1);
    }
}

// 1 Wave32 (32 threads) per 256-weight Q6_K super-block -> 32x parallelism & 100% coalesced 64B FP16 stores!
__global__ void dequant_q6_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_sblocks = in_dim >> 8;
    const size_t total_sb = static_cast<size_t>(n_rows) * static_cast<size_t>(n_sblocks);
    const size_t sbid = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    if (sbid >= total_sb) return;
    const int r  = static_cast<int>(sbid / n_sblocks);
    const int sb = static_cast<int>(sbid % n_sblocks);
    const uint8_t* bp = w_raw + (static_cast<size_t>(row_start + r) * n_sblocks + sb) * 210u;
    const uint8_t* ql = bp;
    const uint8_t* qh = bp + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
    const float    d  = load_half_unaligned(bp + 208);
    __half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8));
    const int is = l >> 4;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql_p = ql + n * 64;
        const uint8_t* qh_p = qh + n * 32;
        const int8_t*  sc_p = sc + n * 8;
        __half* on = out + n * 128;
        const uint8_t qlo0 = ql_p[l];
        const uint8_t qlo1 = ql_p[l + 32];
        const uint8_t qhi  = qh_p[l];
        const int q1 = static_cast<int>((qlo0 & 0xF) | (((qhi >> 0) & 3) << 4)) - 32;
        const int q2 = static_cast<int>((qlo1 & 0xF) | (((qhi >> 2) & 3) << 4)) - 32;
        const int q3 = static_cast<int>((qlo0 >> 4)  | (((qhi >> 4) & 3) << 4)) - 32;
        const int q4 = static_cast<int>((qlo1 >> 4)  | (((qhi >> 6) & 3) << 4)) - 32;
        on[l +  0] = __float2half(d * sc_p[is + 0] * q1);
        on[l + 32] = __float2half(d * sc_p[is + 2] * q2);
        on[l + 64] = __float2half(d * sc_p[is + 4] * q3);
        on[l + 96] = __float2half(d * sc_p[is + 6] * q4);
    }
}

// Quantized Embedding Lookup (Q4_0 / Q4_K / Q6_K)
__global__ void embedding_q4_0_kernel(const uint8_t* __restrict__ w_raw,
                                      const int32_t* __restrict__ tokens,
                                      float* __restrict__ out,
                                      int L, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok = tokens[t];
    const int n_blocks = D >> 5;
    const int b = c >> 5;
    const int l = c & 31;
    const uint8_t* bp = w_raw + (static_cast<size_t>(tok) * n_blocks + b) * 18u;
    const float dw = load_half_unaligned(bp);
    const uint8_t byte = bp[2 + (l & 15)];
    const int q = (l < 16) ? (byte & 0xF) : (byte >> 4);
    out[static_cast<size_t>(t) * D + c] = dw * static_cast<float>(q - 8);
}

__global__ void embedding_q4_k_kernel(const uint8_t* __restrict__ w_raw,
                                      const int32_t* __restrict__ tokens,
                                      float* __restrict__ out,
                                      int L, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok = tokens[t];
    const int n_sblocks = D >> 8;
    const int sb = c >> 8;
    const int rem = c & 255;
    const int g = rem >> 6;
    const int sub = (rem >> 5) & 1;
    const int l = rem & 31;
    const uint8_t* bp = w_raw + (static_cast<size_t>(tok) * n_sblocks + sb) * 144u;
    const float d    = load_half_unaligned(bp);
    const float dmin = load_half_unaligned(bp + 2);
    uint8_t sc, m;
    get_scale_min_k4_dev(2 * g + sub, bp + 4, sc, m);
    const uint8_t byte = bp[16 + g * 32 + l];
    const int q = (sub == 0) ? (byte & 0xF) : (byte >> 4);
    out[static_cast<size_t>(t) * D + c] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m);
}

__global__ void embedding_q6_k_kernel(const uint8_t* __restrict__ w_raw,
                                      const int32_t* __restrict__ tokens,
                                      float* __restrict__ out,
                                      int L, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int tok = tokens[t];
    const int n_sblocks = D >> 8;
    const int sb = c >> 8;
    const int rem = c & 255;
    const int n = rem >> 7;
    const int r128 = rem & 127;
    const int qgrp = r128 >> 5;
    const int l = r128 & 31;
    const uint8_t* bp = w_raw + (static_cast<size_t>(tok) * n_sblocks + sb) * 210u;
    const uint8_t* ql_p = bp + n * 64;
    const uint8_t* qh_p = bp + 128 + n * 32;
    const int8_t*  sc_p = reinterpret_cast<const int8_t*>(bp + 192) + n * 8;
    const float d = load_half_unaligned(bp + 208);
    const int is = l >> 4;
    int q = 0;
    if (qgrp == 0)      q = ((ql_p[l]      & 0xF) | (((qh_p[l] >> 0) & 3) << 4)) - 32;
    else if (qgrp == 1) q = ((ql_p[l + 32] & 0xF) | (((qh_p[l] >> 2) & 3) << 4)) - 32;
    else if (qgrp == 2) q = ((ql_p[l]      >> 4)  | (((qh_p[l] >> 4) & 3) << 4)) - 32;
    else                q = ((ql_p[l + 32] >> 4)  | (((qh_p[l] >> 6) & 3) << 4)) - 32;
    out[static_cast<size_t>(t) * D + c] = d * static_cast<float>(sc_p[is + qgrp * 2]) * static_cast<float>(q);
}

// Split-K FlashDecoding GQA Decode Attention (Wave32: saturates all 96 CUs on RX 7900 XTX)
__global__ void gqa_attention_decode_splitk_part_f16_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_acc,
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_past,
    const int* __restrict__ d_pos,
    float scale,
    int ring_len,
    int split_k) {
    const int h       = blockIdx.x;
    const int sk      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    if (h >= n_head || sk >= split_k) return;

    const int cur_pos  = d_pos ? *d_pos : n_past;
    const int full_len = cur_pos + 1;
    const int t_start  = (ring_len > 0 && full_len > ring_len) ? (full_len - ring_len) : 0;
    const int kv_len   = full_len - t_start;
    const int chunk    = (kv_len + split_k - 1) / split_k;
    const int k_beg    = sk * chunk;
    const int k_end    = min(kv_len, k_beg + chunk);

    const int kv_dim = n_head_kv * head_dim;
    const int kh     = (h * n_head_kv) / n_head;
    const float* qh  = q + h * head_dim;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float acc_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc_reg[r] = 0.0f;

    for (int t = k_beg + wid; t < k_end; t += n_warps) {
        const int abs_t  = t_start + t;
        const int slot_t = (ring_len > 0) ? (abs_t % ring_len) : abs_t;
        const __half* kt = k_cache + static_cast<size_t>(slot_t) * kv_dim + kh * head_dim;
        const __half* vt = v_cache + static_cast<size_t>(slot_t) * kv_dim + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], __half2float(kt[d]), dot);
        const float score = wave32_allreduce_sum(dot) * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float p     = __expf(score - m_new);
        l_w = fmaf(l_w, alpha, p);
        for (int r = 0, d = lane; d < head_dim; ++r, d += 32) {
            acc_reg[r] = fmaf(p, __half2float(vt[d]), acc_reg[r] * alpha);
        }
        m_w = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];
    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
    for (int r = 0, d = lane; d < head_dim; ++r, d += 32) {
        sm_o[wid * head_dim + d] = acc_reg[r];
    }
    __syncthreads();

    if (wid == 0) {
        float m_tot = -FLT_MAX;
        for (int w = 0; w < n_warps; ++w) m_tot = fmaxf(m_tot, sm_m[w]);
        float l_tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            if (sm_m[w] != -FLT_MAX) l_tot += sm_l[w] * __expf(sm_m[w] - m_tot);
        }
        if (lane == 0) {
            part_m[h * split_k + sk] = m_tot;
            part_l[h * split_k + sk] = l_tot;
        }
        float* dst = part_acc + (static_cast<size_t>(h) * split_k + sk) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float s = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                if (sm_m[w] != -FLT_MAX) s = fmaf(sm_o[w * head_dim + d], __expf(sm_m[w] - m_tot), s);
            }
            dst[d] = s;
        }
    }
}

__global__ void gqa_attention_decode_splitk_reduce_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_acc,
    float* __restrict__ out,
    int n_head,
    int head_dim,
    int split_k) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_head || d >= head_dim) return;

    float m_max = -FLT_MAX;
    for (int sk = 0; sk < split_k; ++sk) {
        m_max = fmaxf(m_max, part_m[h * split_k + sk]);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float mk = part_m[h * split_k + sk];
        if (mk == -FLT_MAX) continue;
        const float w = __expf(mk - m_max);
        l_sum += part_l[h * split_k + sk] * w;
        o_sum = fmaf(part_acc[(static_cast<size_t>(h) * split_k + sk) * head_dim + d], w, o_sum);
    }
    out[h * head_dim + d] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}

} // namespace llmoo::rocm_kernels
