// FILE_PATH: src/backend/cuda/cuda_kernels.cuh
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace llmoo::cuda_kernels {

__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// ============================================================================
// 1. Embedding Lookup (Q8_0 SoA / F16 / F32)
// ============================================================================
__global__ void embedding_q8_0_soa_kernel(const int8_t* __restrict__ w_qs,
                                          const half* __restrict__ w_d,
                                          const int32_t* __restrict__ tokens,
                                          float* __restrict__ out,
                                          int L,
                                          int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int32_t tok = tokens[t];
    const size_t  row_off = static_cast<size_t>(tok) * static_cast<size_t>(D);
    const int     blk = c >> 5;
    const float   scale = __half2float(w_d[static_cast<size_t>(tok) * static_cast<size_t>(D >> 5) + blk]);
    out[static_cast<size_t>(t) * static_cast<size_t>(D) + c] =
        static_cast<float>(w_qs[row_off + c]) * scale;
}

__global__ void embedding_f16_kernel(const half* __restrict__ w,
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
// 2. RMSNorm / Fused ResidualAdd + RMSNorm (+ Decode 在线 Q8_1 量化)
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
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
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
        float v = xr[i] + br[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float wi = add_one ? (1.0f + w[i]) : w[i];
        yr[i] = xr[i] * inv_rms * wi;
    }
}

// Decode 专用（L=1, D%32==0）：单核函数完成 (可选 ResidualAdd) + RMSNorm + Q8_1 打包（含每块和 y_s 供 Q4_0/Q4_K）
__global__ void rmsnorm_quant_q8_1_decode_kernel(float* __restrict__ x,
                                                 const float* __restrict__ branch, // nullptr 表示无残差
                                                 const float* __restrict__ w,
                                                 float* __restrict__ y_f32,
                                                 int8_t* __restrict__ y_qs,
                                                 float* __restrict__ y_d,
                                                 int D,
                                                 float eps,
                                                 float* __restrict__ y_s = nullptr,
                                                 bool add_one = false) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_blocks = D >> 5;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = x[i];
        if (branch) {
            v += branch[i];
            x[i] = v;
        }
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int b = wid; b < n_blocks; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float wi = add_one ? (1.0f + w[idx]) : w[idx];
        const float v = x[idx] * inv_rms * wi;
        if (y_f32) y_f32[idx] = v;
        const float amax = warp_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   qi   = __float2int_rn(v * id);
        y_qs[idx] = static_cast<int8_t>(qi);
        if (y_s) {
            float bsum = warp_reduce_sum(static_cast<float>(qi) * d);
            if (lane == 0) y_s[b] = bsum;
        }
        if (lane == 0) y_d[b] = d;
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
    const float amax = warp_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int   qi   = __float2int_rn(v * id);
    out_qs[idx] = static_cast<int8_t>(qi);
    if (out_s) {
        float bsum = warp_reduce_sum(static_cast<float>(qi) * d);
        if (lane == 0) out_s[b] = bsum;
    }
    if (lane == 0) out_d[b] = d;
}

// Prefill 高性能 128x64x32 转置共享内存 + LDG.E.128 + LDS.128 __dp4a GEMM（零 bank conflict，32 DP4A / 3 LDS.128）
// Y[L, out_dim] = X_q8[L, in_dim] @ W_q8[out_dim, in_dim]^T + bias
__global__ void gemm_q8_0_q8_1_dp4a_128x64_kernel(const int8_t* __restrict__ w_qs,
                                                  const half* __restrict__ w_d,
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

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;  // 0 or 1 (each int4 = 16 bytes = 4 int32s)
    const int gm_ld  = m_base + w_row;
    const int gm_sc  = m_base + tid;
    const int gn_ld  = n_base + (tid >> 1);
    const int gn_sc  = n_base + (tid - 128);

    for (int blk = 0; blk < n_blocks; ++blk) {
        const size_t k_off = static_cast<size_t>(blk) << 5;

        // 1. 全 256 线程单步 LDG.E.128 拉取 128x32 W 块并转置写入 smW[8][128]
        {
            int4 w4 = (gm_ld < out_dim)
                          ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(in_dim) + k_off)[w_half]
                          : make_int4(0, 0, 0, 0);
            const int kb = w_half << 2;
            smW[kb + 0][w_row] = w4.x;
            smW[kb + 1][w_row] = w4.y;
            smW[kb + 2][w_row] = w4.z;
            smW[kb + 3][w_row] = w4.w;
        }

        // 2. 前 128 线程单步 LDG.E.128 拉取 64x32 X 块 + W scales；128..191 拉取 X scales
        if (tid < 128) {
            int4 x4 = (gn_ld < L)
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

        // 3. 8 步 K 循环：每步 3 条 LDS.128 喂 32 条硬件 __dp4a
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
                acc[a][b] += static_cast<float>(dot[a][b]) * (wd[a] * xd[b]);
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

// Prefill 备用 64x64x32 分块 __dp4a Q8_0 (SoA) × Q8_1 GEMM 核函数（适合小维度矩阵）
// Y[L, out_dim] = X_q8[L, in_dim] @ W_q8[out_dim, in_dim]^T + bias
__global__ void gemm_q8_0_q8_1_dp4a_kernel(const int8_t* __restrict__ w_qs,
                                           const half* __restrict__ w_d,
                                           const float* __restrict__ bias,
                                           const int8_t* __restrict__ x_qs,
                                           const float* __restrict__ x_d,
                                           float* __restrict__ y,
                                           int L,
                                           int out_dim,
                                           int in_dim) {
    const int m_base   = blockIdx.x * 64;
    const int n_base   = blockIdx.y * 64;
    const int tid      = threadIdx.y * 16 + threadIdx.x;
    const int n_blocks = in_dim >> 5;

    __shared__ int32_t smW[64][9]; // +1 padding 消除共享内存 bank conflict
    __shared__ int32_t smX[64][9];
    __shared__ float   smWd[64];
    __shared__ float   smXd[64];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    const int r0 = threadIdx.y * 4;
    const int c0 = threadIdx.x * 4;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const size_t k_off = static_cast<size_t>(blk) << 5;
        #pragma unroll
        for (int i = tid; i < 512; i += 256) {
            const int r  = i >> 3;
            const int c  = i & 7;
            const int gm = m_base + r;
            const int gn = n_base + r;
            smW[r][c] = (gm < out_dim)
                            ? reinterpret_cast<const int32_t*>(w_qs + static_cast<size_t>(gm) * static_cast<size_t>(in_dim) + k_off)[c]
                            : 0;
            smX[r][c] = (gn < L)
                            ? reinterpret_cast<const int32_t*>(x_qs + static_cast<size_t>(gn) * static_cast<size_t>(in_dim) + k_off)[c]
                            : 0;
        }
        if (tid < 64) {
            const int gm = m_base + tid;
            const int gn = n_base + tid;
            smWd[tid] = (gm < out_dim) ? __half2float(w_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]) : 0.0f;
            smXd[tid] = (gn < L)       ? x_d[static_cast<size_t>(gn) * static_cast<size_t>(n_blocks) + blk] : 0.0f;
        }
        __syncthreads();

        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int wv[4] = {smW[r0 + 0][k], smW[r0 + 1][k], smW[r0 + 2][k], smW[r0 + 3][k]};
            int xv[4] = {smX[c0 + 0][k], smX[c0 + 1][k], smX[c0 + 2][k], smX[c0 + 3][k]};
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    dot[a][b] = dp4a_i8(wv[a], xv[b], dot[a][b]);
                }
            }
        }

        const float wd0 = smWd[r0 + 0], wd1 = smWd[r0 + 1], wd2 = smWd[r0 + 2], wd3 = smWd[r0 + 3];
        const float xd0 = smXd[c0 + 0], xd1 = smXd[c0 + 1], xd2 = smXd[c0 + 2], xd3 = smXd[c0 + 3];
        acc[0][0] += static_cast<float>(dot[0][0]) * (wd0 * xd0);
        acc[0][1] += static_cast<float>(dot[0][1]) * (wd0 * xd1);
        acc[0][2] += static_cast<float>(dot[0][2]) * (wd0 * xd2);
        acc[0][3] += static_cast<float>(dot[0][3]) * (wd0 * xd3);
        acc[1][0] += static_cast<float>(dot[1][0]) * (wd1 * xd0);
        acc[1][1] += static_cast<float>(dot[1][1]) * (wd1 * xd1);
        acc[1][2] += static_cast<float>(dot[1][2]) * (wd1 * xd2);
        acc[1][3] += static_cast<float>(dot[1][3]) * (wd1 * xd3);
        acc[2][0] += static_cast<float>(dot[2][0]) * (wd2 * xd0);
        acc[2][1] += static_cast<float>(dot[2][1]) * (wd2 * xd1);
        acc[2][2] += static_cast<float>(dot[2][2]) * (wd2 * xd2);
        acc[2][3] += static_cast<float>(dot[2][3]) * (wd2 * xd3);
        acc[3][0] += static_cast<float>(dot[3][0]) * (wd3 * xd0);
        acc[3][1] += static_cast<float>(dot[3][1]) * (wd3 * xd1);
        acc[3][2] += static_cast<float>(dot[3][2]) * (wd3 * xd2);
        acc[3][3] += static_cast<float>(dot[3][3]) * (wd3 * xd3);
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

// ============================================================================
// 3. Warp 向量化 __dp4a Q8_0 (SoA) × Q8_1 GEMV / FusedQKV / FusedGateUpSwiGLU
// ============================================================================
__global__ void gemv_q8_0_q8_1_kernel(const int8_t* __restrict__ w_qs,
                                      const half* __restrict__ w_d,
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
    const int n_half   = n_blocks << 1; // 每个 int4 = 16 个 int8 = 半个 block

    const int4* w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int hb = lane; hb < n_half; hb += 32) {
        const int  blk = hb >> 1;
        const int4 wv  = w_row_q4[hb];
        const int4 xv  = x_q4[hb];
        int dot = dp4a_i8(wv.x, xv.x, 0);
        dot     = dp4a_i8(wv.y, xv.y, dot);
        dot     = dp4a_i8(wv.z, xv.z, dot);
        dot     = dp4a_i8(wv.w, xv.w, dot);
        acc += static_cast<float>(dot) * (__half2float(w_row_d[blk]) * x_d[blk]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = bias ? (acc + bias[row]) : acc;
    }
}

__global__ void fused_qkv_q8_0_q8_1_kernel(const int8_t* __restrict__ wq_qs, const half* __restrict__ wq_d, const float* __restrict__ bq, int q_out,
                                           const int8_t* __restrict__ wk_qs, const half* __restrict__ wk_d, const float* __restrict__ bk, int k_out,
                                           const int8_t* __restrict__ wv_qs, const half* __restrict__ wv_d, const float* __restrict__ bv, int v_out,
                                           const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
                                           float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
                                           int in_dim) {
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g_row  = blockIdx.x * (blockDim.x >> 5) + wid;
    const int total  = q_out + k_out + v_out;
    if (g_row >= total) return;

    const int8_t* w_qs = nullptr;
    const half*   w_d  = nullptr;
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
    const int n_half   = n_blocks << 1;
    const int4* w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int hb = lane; hb < n_half; hb += 32) {
        const int  blk = hb >> 1;
        const int4 wv  = w_row_q4[hb];
        const int4 xv  = x_q4[hb];
        int dot = dp4a_i8(wv.x, xv.x, 0);
        dot     = dp4a_i8(wv.y, xv.y, dot);
        dot     = dp4a_i8(wv.z, xv.z, dot);
        dot     = dp4a_i8(wv.w, xv.w, dot);
        acc += static_cast<float>(dot) * (__half2float(w_row_d[blk]) * x_d[blk]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = bias ? (acc + bias[row]) : acc;
    }
}

__global__ void fused_gate_up_swiglu_q8_0_q8_1_kernel(const int8_t* __restrict__ wg_qs, const half* __restrict__ wg_d, const float* __restrict__ bg,
                                                      const int8_t* __restrict__ wu_qs, const half* __restrict__ wu_d, const float* __restrict__ bu,
                                                      const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
                                                      float* __restrict__ y,
                                                      int out_dim,
                                                      int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int n_half   = n_blocks << 1;

    const int4* wg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* wg_dr = wg_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* wu_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* wu_dr = wu_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hb = lane; hb < n_half; hb += 32) {
        const int  blk = hb >> 1;
        const int4 xv  = x_q4[hb];
        const float xd = x_d[blk];

        const int4 gv = wg_q4[hb];
        int dg = dp4a_i8(gv.x, xv.x, 0);
        dg     = dp4a_i8(gv.y, xv.y, dg);
        dg     = dp4a_i8(gv.z, xv.z, dg);
        dg     = dp4a_i8(gv.w, xv.w, dg);
        acc_g += static_cast<float>(dg) * (__half2float(wg_dr[blk]) * xd);

        const int4 uv = wu_q4[hb];
        int du = dp4a_i8(uv.x, xv.x, 0);
        du     = dp4a_i8(uv.y, xv.y, du);
        du     = dp4a_i8(uv.z, xv.z, du);
        du     = dp4a_i8(uv.w, xv.w, du);
        acc_u += static_cast<float>(du) * (__half2float(wu_dr[blk]) * xd);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float silu = acc_g / (1.0f + expf(-acc_g));
        y[row] = silu * acc_u;
    }
}

__device__ __forceinline__ float gelu_tanh_approx(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

__global__ void fused_gate_up_geglu_q8_0_q8_1_kernel(const int8_t* __restrict__ wg_qs, const half* __restrict__ wg_d, const float* __restrict__ bg,
                                                     const int8_t* __restrict__ wu_qs, const half* __restrict__ wu_d, const float* __restrict__ bu,
                                                     const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
                                                     float* __restrict__ y,
                                                     int out_dim,
                                                     int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int n_half   = n_blocks << 1;

    const int4* wg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* wg_dr = wg_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* wu_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* wu_dr = wu_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int hb = lane; hb < n_half; hb += 32) {
        const int   blk = hb >> 1;
        const int4  xv  = x_q4[hb];
        const float xd  = x_d[blk];

        const int4 gv = wg_q4[hb];
        int dg = dp4a_i8(gv.x, xv.x, 0);
        dg     = dp4a_i8(gv.y, xv.y, dg);
        dg     = dp4a_i8(gv.z, xv.z, dg);
        dg     = dp4a_i8(gv.w, xv.w, dg);
        acc_g += static_cast<float>(dg) * (__half2float(wg_dr[blk]) * xd);

        const int4 uv = wu_q4[hb];
        int du = dp4a_i8(uv.x, xv.x, 0);
        du     = dp4a_i8(uv.y, xv.y, du);
        du     = dp4a_i8(uv.z, xv.z, du);
        du     = dp4a_i8(uv.w, xv.w, du);
        acc_u += static_cast<float>(du) * (__half2float(wu_dr[blk]) * xd);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        y[row] = gelu_tanh_approx(acc_g) * acc_u;
    }
}

__global__ void geglu_kernel(const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ y,
                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = gelu_tanh_approx(gate[i]) * up[i];
    }
}

// Prefill 融合 GeGLU + Q8_1 激活量化：4 warps/block，每 warp 处理 1 个 32 元素块，省掉中间写回与重读
__global__ void fused_geglu_quant_q8_1_kernel(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              int8_t* __restrict__ x_qs,
                                              float* __restrict__ x_d,
                                              int total_blocks) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + wid;
    if (blk >= total_blocks) return;

    const int idx = (blk << 5) + lane;
    const float v = gelu_tanh_approx(gate[idx]) * up[idx];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    x_qs[idx] = static_cast<int8_t>(q);
    if (lane == 0) x_d[blk] = d;
}

__global__ void ew_mul_f32_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ out,
                                  int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

__global__ void ew_add_f32_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ out,
                                  int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void scale_f32_kernel(const float* __restrict__ x,
                                 const float* __restrict__ w_scalar,
                                 float factor,
                                 float* __restrict__ out,
                                 int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = w_scalar ? w_scalar[0] : factor;
        out[i] = x[i] * s;
    }
}

__global__ void slice_feat_f32_kernel(const float* __restrict__ src,
                                      float* __restrict__ dst,
                                      int L,
                                      int in_dim,
                                      int offset,
                                      int out_dim) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = L * out_dim;
    if (tid >= total) return;
    const int row = tid / out_dim;
    const int col = tid - row * out_dim;
    dst[tid] = src[static_cast<size_t>(row) * static_cast<size_t>(in_dim) + offset + col];
}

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
    sum = warp_reduce_sum(sum);
    __shared__ float sm[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    float mean = 0.0f;
    if (wid == 0) {
        mean = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        mean = warp_reduce_sum(mean) / static_cast<float>(dim);
        if (lane == 0) sm[0] = mean;
    }
    __syncthreads();
    mean = sm[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v) / static_cast<float>(dim);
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
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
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
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_out_tokens * 4 * d;
    if (tid >= total) return;
    dst[tid] = src[tid];
}

__global__ void logit_softcap_f32_kernel(const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int n,
                                         float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = (cap > 0.0f) ? (cap * tanhf(x[i] / cap)) : x[i];
    }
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
    if (q_idx >= L || h >= n_head) return;

    const int dim = n_head * head_dim;
    const float* qp = q + static_cast<size_t>(q_idx) * dim + h * head_dim;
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
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;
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

// F16 / F32 GEMV 回退（用于非 Q8_0 权重 Decode）
__global__ void gemv_f16_kernel(const half* __restrict__ w,
                                const float* __restrict__ bias,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int out_dim,
                                int in_dim,
                                const float* __restrict__ residual = nullptr) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;
    const half* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        acc += __half2float(wr[i]) * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float v = bias ? (acc + bias[row]) : acc;
        y[row] = residual ? (v + residual[row]) : v;
    }
}

__global__ void gemv_f32_kernel(const float* __restrict__ w,
                                const float* __restrict__ bias,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int out_dim,
                                int in_dim,
                                const float* __restrict__ residual = nullptr) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;
    const float* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        acc += wr[i] * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float v = bias ? (acc + bias[row]) : acc;
        y[row] = residual ? (v + residual[row]) : v;
    }
}

// Prefill cuBLAS 辅助：将 Q8_0 SoA / F16 权重按块解量化到 FP32 临时缓冲区
__global__ void dequant_q8_0_soa_to_f32_kernel(const int8_t* __restrict__ w_qs,
                                               const half* __restrict__ w_d,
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

__global__ void dequant_f16_to_f32_kernel(const half* __restrict__ w,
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
    if (idx < tot) {
        y[idx] += bias[idx % cols];
    }
}

// ============================================================================
// 4. RoPE NeoX & KV Cache Append (支持设备端 d_pos 以兼容 CUDA Graph)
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

    const int i = tid % half_dim;
    const int tmp = tid / half_dim;
    const int h = tmp % n_heads;
    const int t = tmp / n_heads;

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
                                                        half* __restrict__ k_cache_layer,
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

    const int pos = (d_pos ? *d_pos : n_past) + t;
    const int dst_pos = (ring_len > 0) ? (pos % ring_len) : pos;
    const int    kv_dim = n_head_kv * head_dim;
    const size_t in_b   = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + h * head_dim;
    const size_t out_b  = static_cast<size_t>(dst_pos) * static_cast<size_t>(kv_dim) + h * head_dim;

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
                                        half* __restrict__ cache_layer,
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
                                      half* __restrict__ cache_layer,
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

// ============================================================================
// 5. Online-Softmax GQA Attention (FP16 KV Cache)
// ============================================================================
// Decode (L == 1): 1 Block (4 Warps = 128 threads) per Query Head，并行切分 kv_len 后合并
__global__ void gqa_attention_decode_f16_kernel(const float* __restrict__ q,
                                                const half* __restrict__ k_cache,
                                                const half* __restrict__ v_cache,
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
    const int n_warp = blockDim.x >> 5; // up to 8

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
            const float2 k2 = __half22float2(reinterpret_cast<const half2*>(k_cache + base)[lane]);
            float dot = fmaf(q2.x, k2.x, q2.y * k2.y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            dot *= scale;

            const float m_new = fmaxf(m_w, dot);
            const float alpha = __expf(m_w - m_new);
            const float p     = __expf(dot - m_new);
            l_w = fmaf(l_w, alpha, p);

            const float2 v2 = __half22float2(reinterpret_cast<const half2*>(v_cache + base)[lane]);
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
        const half* kt = k_cache + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;
        const half* vt = v_cache + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;

        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(q_reg[e++], __half2float(kt[d]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        dot *= scale;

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

// Prefill FlashAttention-style 分块 GQA 核函数：
// Grid = ((L + 3) / 4, n_head), Block = 128 (4 Warps = 4 个相邻 Query 共享 32xhead_dim K/V 共享内存)
__global__ void gqa_attention_prefill_flash_f16_kernel(const float* __restrict__ q,
                                                       const half* __restrict__ k_cache,
                                                       const half* __restrict__ v_cache,
                                                       float* __restrict__ out,
                                                       int L,
                                                       int n_head,
                                                       int n_head_kv,
                                                       int head_dim,
                                                       int n_past,
                                                       float scale) {
    constexpr int BKV = 32;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int q_base = blockIdx.x * 4;
    const int q_idx  = q_base + wid;
    const int h      = blockIdx.y;
    if (h >= n_head) return;

    const int kv_h       = h / (n_head / n_head_kv);
    const int kv_dim     = n_head_kv * head_dim;
    const int my_kv_len  = (q_idx < L) ? (n_past + q_idx + 1) : 0;
    const int max_kv_len = n_past + min(L, q_base + 4);

    extern __shared__ half smem_kv[];
    half* smK = smem_kv;
    half* smV = smem_kv + BKV * head_dim;

    float q_reg[8];
    float o_reg[8];
    if (q_idx < L) {
        const float* q_ptr = q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            q_reg[e] = q_ptr[d];
            o_reg[e] = 0.0f;
            e++;
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    const int hd2      = head_dim >> 1;
    const int total_h2 = BKV * hd2;

    for (int t0 = 0; t0 < max_kv_len; t0 += BKV) {
        // 128 线程协作以 half2 合并加载 32 x head_dim 的 K 和 V 到共享内存
        for (int idx = tid; idx < total_h2; idx += 128) {
            const int tk = idx / hd2;
            const int d2 = idx % hd2;
            const int t  = t0 + tk;
            half2 k2 = __floats2half2_rn(0.0f, 0.0f);
            half2 v2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < max_kv_len) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;
                k2 = reinterpret_cast<const half2*>(k_cache + off)[d2];
                v2 = reinterpret_cast<const half2*>(v_cache + off)[d2];
            }
            reinterpret_cast<half2*>(smK + tk * head_dim)[d2] = k2;
            reinterpret_cast<half2*>(smV + tk * head_dim)[d2] = v2;
        }
        __syncthreads();

        if (q_idx < L && t0 < my_kv_len) {
            const int t_end = min(BKV, my_kv_len - t0);
            for (int tk = 0; tk < t_end; ++tk) {
                const half* kt = smK + tk * head_dim;
                const half* vt = smV + tk * head_dim;
                float dot = 0.0f;
                int e = 0;
                for (int d = lane; d < head_dim; d += 32) {
                    dot += q_reg[e++] * __half2float(kt[d]);
                }
                dot = warp_reduce_sum(dot) * scale;
                dot = __shfl_sync(0xffffffffu, dot, 0);

                const float m_new = fmaxf(m_w, dot);
                const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
                const float p     = expf(dot - m_new);
                l_w = l_w * alpha + p;

                e = 0;
                for (int d = lane; d < head_dim; d += 32) {
                    o_reg[e] = o_reg[e] * alpha + p * __half2float(vt[d]);
                    e++;
                }
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < L) {
        float* o_ptr = out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            o_ptr[d] = o_reg[e++] * inv_l;
        }
    }
}

// Prefill (L > 1): Grid = (L, n_head), 1 Warp (32 threads) per (query_pos, head)
__global__ void gqa_attention_prefill_f16_kernel(const float* __restrict__ q,
                                                 const half* __restrict__ k_cache,
                                                 const half* __restrict__ v_cache,
                                                 float* __restrict__ out,
                                                 int L,
                                                 int n_head,
                                                 int n_head_kv,
                                                 int head_dim,
                                                 int n_past,
                                                 float scale,
                                                 int ring_len = 0) {
    const int q_idx = blockIdx.x;
    const int h     = blockIdx.y;
    const int lane  = threadIdx.x;
    if (q_idx >= L || h >= n_head) return;

    const int kv_h    = h / (n_head / n_head_kv);
    const int kv_dim  = n_head_kv * head_dim;
    const int kv_len  = n_past + q_idx + 1;
    const int t_start = (ring_len > 0 && kv_len > ring_len) ? (kv_len - ring_len) : 0;

    const float* q_ptr = q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);
    float*       o_ptr = out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);

    float q_reg[16];
    float o_reg[16];
    int   n_elem = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_elem] = q_ptr[d];
        o_reg[n_elem] = 0.0f;
        n_elem++;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t = t_start; t < kv_len; ++t) {
        const int slot_t = (ring_len > 0) ? (t % ring_len) : t;
        const half* kt = k_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;
        const half* vt = v_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim;

        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            dot += q_reg[e++] * __half2float(kt[d]);
        }
        dot = warp_reduce_sum(dot) * scale;
        dot = __shfl_sync(0xffffffffu, dot, 0);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;

        e = 0;
        for (int d = lane; d < head_dim; d += 32) {
            o_reg[e] = o_reg[e] * alpha + p * __half2float(vt[d]);
            e++;
        }
        m_w = m_new;
    }

    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    int e = 0;
    for (int d = lane; d < head_dim; d += 32) {
        o_ptr[d] = o_reg[e++] * inv_l;
    }
}

// ============================================================================
// 6. 逐元素算子：SwiGLU / ResidualAdd / ReLU / GELU / SiLU
// ============================================================================
__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void residual_add_kernel(float* __restrict__ x,
                                    const float* __restrict__ branch,
                                    int n) {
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
        y[i] = v / (1.0f + expf(-v));
    }
}

__global__ void sigmoid_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

__global__ void conv1d_f32_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  const float* __restrict__ b,
                                  float* __restrict__ y,
                                  int L_in,
                                  int Cin,
                                  int K,
                                  int Cout,
                                  int stride,
                                  int pad,
                                  int dil,
                                  int groups,
                                  int L_out) {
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
    const int qi = blockIdx.x;
    const int h  = blockIdx.y;
    const int lane = threadIdx.x;
    if (qi >= Lq || h >= n_head) return;
    const int gsz = (n_head_kv > 0 && n_head >= n_head_kv) ? (n_head / n_head_kv) : 1;
    const int kh  = h / gsz;
    const float* qh = q + static_cast<size_t>(qi) * (n_head * head_dim) + h * head_dim;
    float*       oh = out + static_cast<size_t>(qi) * (n_head * head_dim) + h * head_dim;

    float m = -1e30f;
    for (int ki = 0; ki < Lk; ++ki) {
        const float* kptr = k + static_cast<size_t>(ki) * (n_head_kv * head_dim) + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot += qh[d] * kptr[d];
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0) * scale;
        if (dot > m) m = dot;
    }
    float l = 0.0f;
    for (int d = lane; d < head_dim; d += 32) oh[d] = 0.0f;
    for (int ki = 0; ki < Lk; ++ki) {
        const float* kptr = k + static_cast<size_t>(ki) * (n_head_kv * head_dim) + kh * head_dim;
        const float* vptr = v + static_cast<size_t>(ki) * (n_head_kv * head_dim) + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot += qh[d] * kptr[d];
        dot = warp_reduce_sum(dot);
        float w = expf(__shfl_sync(0xffffffffu, dot, 0) * scale - m);
        l += w;
        for (int d = lane; d < head_dim; d += 32) oh[d] += w * vptr[d];
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = lane; d < head_dim; d += 32) oh[d] *= inv;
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
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v + eps);
    }
    __syncthreads();
    const float inv = smem[0];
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
    if (i < n) {
        const float v = x[i];
        const float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}

// ============================================================================
// 7. 两段式 GPU Argmax 与 Decode 状态步进核函数
// ============================================================================
__global__ void argmax_stage1_kernel(const float* __restrict__ logits,
                                     int n,
                                     float* __restrict__ block_vals,
                                     int32_t* __restrict__ block_idxs) {
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x]) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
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
        if (block_vals[i] > best_v) {
            best_v = block_vals[i];
            best_i = block_idxs[i];
        }
    }
    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x]) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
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

// ============================================================================
// 8. 训练辅助核函数（Softmax+CE 反向、ReLU/SiLU 反向、Bias 梯度、AdamW/SGD）
// ============================================================================
__global__ void relu_backward_kernel(const float* __restrict__ x,
                                     const float* __restrict__ dy,
                                     float* __restrict__ dx,
                                     int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = (x[i] > 0.0f) ? dy[i] : 0.0f;
}

__global__ void silu_backward_kernel(const float* __restrict__ x,
                                     const float* __restrict__ dy,
                                     float* __restrict__ dx,
                                     int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        const float s = 1.0f / (1.0f + expf(-v));
        dx[i] = dy[i] * (s + v * s * (1.0f - s));
    }
}

__global__ void reduce_cols_sum_kernel(const float* __restrict__ dy,
                                       float* __restrict__ gb,
                                       int rows,
                                       int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += dy[static_cast<size_t>(r) * cols + c];
    gb[c] = s;
}

__global__ void adamw_step_kernel(float* __restrict__ w,
                                  const float* __restrict__ g,
                                  float* __restrict__ m,
                                  float* __restrict__ v,
                                  int n,
                                  float lr,
                                  float beta1,
                                  float beta2,
                                  float eps,
                                  float wd,
                                  float bc1,
                                  float bc2) {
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

__global__ void sgd_step_kernel(float* __restrict__ w,
                                const float* __restrict__ g,
                                int n,
                                float lr,
                                float wd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    w[i] -= lr * (g[i] + wd * w[i]);
}

// ============================================================================
// 通用 2D GQA-Grouped Flash-Cascade Attention (HEAD_DIM = 64，全 CUDA 架构通用)
// - Phase 1（共享只读前缀 [0..P)）：按 kv_head 聚合 cur_T * gqa_group 条 Query，
//   以 BQ=32, BKV=32 2D 外积在 SMEM 中将前缀 KV 复用 32 倍
// - Phase 2（私有后缀 [req, 0..s_len)）：复用 smKV 作为 smO 零全局写回，4 线程/Q
//   采用子 Warp 安全掩码 (0xfu << lane_group) 无缝续接 Online-Softmax LSE 归并
// ============================================================================
__global__ __launch_bounds__(128, 2)
void gqa_attention_cascade_flash_2d_hd64_kernel(const float* __restrict__ q,
                                              const half* __restrict__ pre_k,
                                              const half* __restrict__ pre_v,
                                              const half* __restrict__ suf_k,
                                              const half* __restrict__ suf_v,
                                              const int* __restrict__ q_req,
                                              const int* __restrict__ q_slen,
                                              float* __restrict__ out,
                                              int cur_T,
                                              int P,
                                              int S_cap,
                                              int n_head,
                                              int n_head_kv,
                                              float scale) {
    const int tid    = threadIdx.x; // 0..127
    const int ty     = tid >> 4;    // 0..7  -> r0 = ty*4 (32 Q rows)
    const int tx     = tid & 15;    // 0..15 -> k0 = tx*2 (32 K cols), c0 = tx*4 (64 D cols)
    const int r0     = ty * 4;
    const int k0     = tx * 2;
    const int c0     = tx * 4;

    const int q_row  = tid >> 2;    // 0..31 (4 threads per Q row)
    const int k_sub  = tid & 3;     // 0..3

    const int kv_h           = blockIdx.y;
    const int gqa_group      = n_head / n_head_kv;
    const int total_Q_per_kv = cur_T * gqa_group;
    const int q_base         = blockIdx.x * 32;
    const int kv_dim         = n_head_kv * 64;

    __shared__ __align__(16) float smQ[64][32];
    __shared__ __align__(16) float smKV[2048];   // Phase 1A: smK[64][32], 1C: smV[32][64], Phase 2: smO[32][64]
    __shared__ __align__(16) float smS[32][32];  // [tk][q_local]
    __shared__ __align__(16) float smAlpha[32];  // Phase 1: alpha, Phase 2 handoff: m_row
    __shared__ __align__(16) float smL[32];      // Phase 2 handoff: l_row

    // 1. 一次性加载本块 32 条 (q_idx, h) 的 Q*scale 到 smQ[d][ql]
    #pragma unroll
    for (int idx = tid; idx < 512; idx += 128) {
        const int ql   = idx >> 4;        // 0..31
        const int d4   = (idx & 15) << 2; // 0, 4, ..., 60
        const int g_qi = q_base + ql;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g_qi < total_Q_per_kv) {
            const int q_idx = g_qi / gqa_group;
            const int h     = kv_h * gqa_group + (g_qi - q_idx * gqa_group);
            const size_t off = (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * 64;
            v = *reinterpret_cast<const float4*>(q + off + d4);
            v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        }
        smQ[d4 + 0][ql] = v.x;
        smQ[d4 + 1][ql] = v.y;
        smQ[d4 + 2][ql] = v.z;
        smQ[d4 + 3][ql] = v.w;
    }
    __syncthreads();

    float o[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            o[a][b] = 0.0f;

    float m_row = -FLT_MAX;
    float l_row = 0.0f;
    const int  g_qi_sm = q_base + q_row;
    const bool valid_q = (g_qi_sm < total_Q_per_kv);

    // 2. Phase 1: 共享只读前缀 KV [0..P) —— 2D 外积 32x 复用
    for (int t0 = 0; t0 < P; t0 += 32) {
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            const int tk = idx >> 4;
            const int d4 = (idx & 15) << 2;
            const int t  = t0 + tk;
            float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < P) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * 64;
                const uint2  raw = reinterpret_cast<const uint2*>(pre_k + off)[d4 >> 2];
                const float2 lo  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                const float2 hi  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                f4 = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            smKV[(d4 + 0) * 32 + tk] = f4.x;
            smKV[(d4 + 1) * 32 + tk] = f4.y;
            smKV[(d4 + 2) * 32 + tk] = f4.z;
            smKV[(d4 + 3) * 32 + tk] = f4.w;
        }
        __syncthreads();

        float s[4][2] = {};
        #pragma unroll 8
        for (int d = 0; d < 64; ++d) {
            const float4 qv = *reinterpret_cast<const float4*>(&smQ[d][r0]);
            const float2 kv = *reinterpret_cast<const float2*>(&smKV[d * 32 + k0]);
            s[0][0] = fmaf(qv.x, kv.x, s[0][0]); s[0][1] = fmaf(qv.x, kv.y, s[0][1]);
            s[1][0] = fmaf(qv.y, kv.x, s[1][0]); s[1][1] = fmaf(qv.y, kv.y, s[1][1]);
            s[2][0] = fmaf(qv.z, kv.x, s[2][0]); s[2][1] = fmaf(qv.z, kv.y, s[2][1]);
            s[3][0] = fmaf(qv.w, kv.x, s[3][0]); s[3][1] = fmaf(qv.w, kv.y, s[3][1]);
        }
        *reinterpret_cast<float4*>(&smS[k0 + 0][r0]) = make_float4(s[0][0], s[1][0], s[2][0], s[3][0]);
        *reinterpret_cast<float4*>(&smS[k0 + 1][r0]) = make_float4(s[0][1], s[1][1], s[2][1], s[3][1]);
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            const int tk = idx >> 4;
            const int d4 = idx & 15;
            const int t  = t0 + tk;
            float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < P) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * 64;
                const uint2  raw = reinterpret_cast<const uint2*>(pre_v + off)[d4];
                const float2 lo  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                const float2 hi  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                f4 = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            reinterpret_cast<float4*>(smKV + tk * 64)[d4] = f4;
        }

        float sv[8];
        float m_local = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tk = (k_sub << 3) + i;
            float v = (valid_q && (t0 + tk < P)) ? smS[tk][q_row] : -FLT_MAX;
            sv[i]   = v;
            m_local = fmaxf(m_local, v);
        }
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 1));
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 2));

        const float m_new = valid_q ? fmaxf(m_row, m_local) : m_row;
        const float alpha = (valid_q && m_row != -FLT_MAX) ? __expf(m_row - m_new) : (valid_q ? 0.0f : 1.0f);

        float l_local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int   tk = (k_sub << 3) + i;
            const float p  = (sv[i] > -FLT_MAX) ? __expf(sv[i] - m_new) : 0.0f;
            smS[tk][q_row] = p;
            l_local += p;
        }
        l_local += __shfl_xor_sync(0xffffffffu, l_local, 1);
        l_local += __shfl_xor_sync(0xffffffffu, l_local, 2);

        if (valid_q) {
            l_row = l_row * alpha + l_local;
            m_row = m_new;
        }
        if (k_sub == 0) {
            smAlpha[q_row] = alpha;
        }
        __syncthreads();

        const float4 av = *reinterpret_cast<const float4*>(&smAlpha[r0]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            o[0][b] *= av.x; o[1][b] *= av.y; o[2][b] *= av.z; o[3][b] *= av.w;
        }
        #pragma unroll 8
        for (int tk = 0; tk < 32; ++tk) {
            const float4 pv = *reinterpret_cast<const float4*>(&smS[tk][r0]);
            const float4 vv = *reinterpret_cast<const float4*>(&smKV[tk * 64 + c0]);
            o[0][0] = fmaf(pv.x, vv.x, o[0][0]); o[0][1] = fmaf(pv.x, vv.y, o[0][1]);
            o[0][2] = fmaf(pv.x, vv.z, o[0][2]); o[0][3] = fmaf(pv.x, vv.w, o[0][3]);

            o[1][0] = fmaf(pv.y, vv.x, o[1][0]); o[1][1] = fmaf(pv.y, vv.y, o[1][1]);
            o[1][2] = fmaf(pv.y, vv.z, o[1][2]); o[1][3] = fmaf(pv.y, vv.w, o[1][3]);

            o[2][0] = fmaf(pv.z, vv.x, o[2][0]); o[2][1] = fmaf(pv.z, vv.y, o[2][1]);
            o[2][2] = fmaf(pv.z, vv.z, o[2][2]); o[2][3] = fmaf(pv.z, vv.w, o[2][3]);

            o[3][0] = fmaf(pv.w, vv.x, o[3][0]); o[3][1] = fmaf(pv.w, vv.y, o[3][1]);
            o[3][2] = fmaf(pv.w, vv.z, o[3][2]); o[3][3] = fmaf(pv.w, vv.w, o[3][3]);
        }
        __syncthreads();
    }

    // 3. 将前缀结果 o[4][4] 转存至 smKV[q_local * 64 + d]，交接给 Phase 2
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        *reinterpret_cast<float4*>(&smKV[(r0 + a) * 64 + c0]) =
            make_float4(o[a][0], o[a][1], o[a][2], o[a][3]);
    }
    if (k_sub == 0) {
        smAlpha[q_row] = m_row;
        smL[q_row]     = l_row;
    }
    __syncthreads();

    // 4. Phase 2: 私有后缀 KV [req, 0..s_len) —— 4 线程/Q 向量化续接 Online-Softmax
    if (valid_q) {
        const int q_idx = g_qi_sm / gqa_group;
        const int h     = kv_h * gqa_group + (g_qi_sm - q_idx * gqa_group);
        const int req   = q_req[q_idx];
        const int s_len = q_slen[q_idx];
        const int d0    = k_sub << 4; // 0, 16, 32, 48
        const unsigned sub_mask = 0xfu << ((tid & 31) & ~3);

        float q_r[16];
        float o_r[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_r[i] = smQ[d0 + i][q_row];
            o_r[i] = smKV[q_row * 64 + d0 + i];
        }
        float m_q = smAlpha[q_row];
        float l_q = smL[q_row];

        const half* sk_base = suf_k + static_cast<size_t>(req) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim) +
                              static_cast<size_t>(kv_h) * 64 + d0;
        const half* sv_base = suf_v + static_cast<size_t>(req) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim) +
                              static_cast<size_t>(kv_h) * 64 + d0;

        for (int t = 0; t < s_len; ++t) {
            const uint2* k_u2 = reinterpret_cast<const uint2*>(sk_base + static_cast<size_t>(t) * static_cast<size_t>(kv_dim));
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint2  raw = k_u2[u];
                const float2 lo  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                const float2 hi  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                const int    bi  = u << 2;
                dot = fmaf(q_r[bi + 0], lo.x, dot);
                dot = fmaf(q_r[bi + 1], lo.y, dot);
                dot = fmaf(q_r[bi + 2], hi.x, dot);
                dot = fmaf(q_r[bi + 3], hi.y, dot);
            }
            dot += __shfl_xor_sync(sub_mask, dot, 1);
            dot += __shfl_xor_sync(sub_mask, dot, 2);

            const float m_new = fmaxf(m_q, dot);
            const float alpha = (m_q == -FLT_MAX) ? 0.0f : __expf(m_q - m_new);
            const float p     = __expf(dot - m_new);
            l_q = l_q * alpha + p;
            m_q = m_new;

            const uint2* v_u2 = reinterpret_cast<const uint2*>(sv_base + static_cast<size_t>(t) * static_cast<size_t>(kv_dim));
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint2  raw = v_u2[u];
                const float2 lo  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                const float2 hi  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                const int    bi  = u << 2;
                o_r[bi + 0] = fmaf(p, lo.x, o_r[bi + 0] * alpha);
                o_r[bi + 1] = fmaf(p, lo.y, o_r[bi + 1] * alpha);
                o_r[bi + 2] = fmaf(p, hi.x, o_r[bi + 2] * alpha);
                o_r[bi + 3] = fmaf(p, hi.y, o_r[bi + 3] * alpha);
            }
        }

        const float inv_l = (l_q > 0.0f) ? (1.0f / l_q) : 0.0f;
        float4* out4 = reinterpret_cast<float4*>(
            out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * 64 + d0);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int bi = u << 2;
            out4[u] = make_float4(o_r[bi + 0] * inv_l, o_r[bi + 1] * inv_l,
                                  o_r[bi + 2] * inv_l, o_r[bi + 3] * inv_l);
        }
    }
}

// 4-Warp (128 threads) half2 向量化 Prefill FlashAttention：支持任意偶数 head_dim <= 512 与 ring_len 滑窗
__global__ void gqa_attention_prefill_fast_f16_kernel(const float* __restrict__ q,
                                                      const half* __restrict__ k_cache,
                                                      const half* __restrict__ v_cache,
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
        const half2* kt2 = reinterpret_cast<const half2*>(
            k_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);
        const half2* vt2 = reinterpret_cast<const half2*>(
            v_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);

        float dot = 0.0f;
        int e = 0;
        for (int p = lane; p < half2_d; p += 32) {
            const float2 kf = __half22float2(kt2[p]);
            dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
            e++;
        }
        dot = warp_reduce_sum(dot) * scale;
        dot = __shfl_sync(0xffffffffu, dot, 0);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float prob  = expf(dot - m_new);
        l_w = l_w * alpha + prob;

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
        w_scale[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - m_max) : 0.0f;
        l_sum += sm_l[w] * w_scale[w];
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    for (int d = tid; d < head_dim; d += 128) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            acc += sm_o[w][d] * w_scale[w];
        }
        o_ptr[d] = acc * inv_l;
    }
}

// 8-Warp (256 threads) 通用分块 GQA FlashAttention Prefill：
// 支持任意偶数 head_dim <= 512、滑窗 ring_len（编译期 HAS_RING 消除取模），
// 自动按 gqa_ratio 共享 kv_h（bh * bq == 8），BKV=16 tile 级 online softmax。
template <bool HAS_RING>
__global__ void gqa_attention_prefill_tiled_f16_kernel(const float* __restrict__ q,
                                                       const half* __restrict__ k_cache,
                                                       const half* __restrict__ v_cache,
                                                       float* __restrict__ out,
                                                       int L,
                                                       int n_head,
                                                       int n_head_kv,
                                                       int head_dim,
                                                       int n_past,
                                                       float scale,
                                                       int ring_len,
                                                       int bh,
                                                       int bq) {
    constexpr int BKV = 16;

    const int tid       = threadIdx.x; // 0..255
    const int wid       = tid >> 5;    // 0..7
    const int lane      = tid & 31;    // 0..31
    const int h_local   = wid % bh;
    const int q_local   = wid / bh;
    const int h         = blockIdx.y * bh + h_local;
    const int q_base    = blockIdx.x * bq;
    const int q_idx     = q_base + q_local;
    const int gqa_ratio = n_head / n_head_kv;
    const int kv_h      = (blockIdx.y * bh) / gqa_ratio;
    const int kv_dim    = n_head_kv * head_dim;
    const int half2_d   = head_dim >> 1;

    const bool active   = (q_idx < L) && (h < n_head);
    const int my_kv_len = active ? (n_past + q_idx + 1) : 0;
    const int my_t_start = (HAS_RING && my_kv_len > ring_len) ? (my_kv_len - ring_len) : 0;

    const int block_kv_len  = n_past + min(L, q_base + bq);
    const int block_t_start = (HAS_RING && (n_past + q_base + 1) > ring_len)
                                  ? (n_past + q_base + 1 - ring_len)
                                  : 0;

    extern __shared__ __align__(16) half sm_kv[];
    half2* smK2 = reinterpret_cast<half2*>(sm_kv);
    half2* smV2 = smK2 + BKV * half2_d;

    float2 q_reg[8];
    float2 o_reg[8];
    int n_pair = 0;
    if (active) {
        const float2* q_ptr2 = reinterpret_cast<const float2*>(
            q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim));
        for (int p = lane; p < half2_d; p += 32) {
            const float2 qv = q_ptr2[p];
            q_reg[n_pair] = make_float2(qv.x * scale, qv.y * scale);
            o_reg[n_pair] = make_float2(0.0f, 0.0f);
            n_pair++;
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t0 = block_t_start; t0 < block_kv_len; t0 += BKV) {
        const int tile_len = min(BKV, block_kv_len - t0);
        const int total_h2 = tile_len * half2_d;

        for (int idx = tid; idx < total_h2; idx += 256) {
            const int tk = idx / half2_d;
            const int p  = idx % half2_d;
            const int t  = t0 + tk;
            const int slot_t = HAS_RING ? (t % ring_len) : t;
            const half2* gk2 = reinterpret_cast<const half2*>(
                k_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);
            const half2* gv2 = reinterpret_cast<const half2*>(
                v_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);
            smK2[idx] = gk2[p];
            smV2[idx] = gv2[p];
        }
        __syncthreads();

        if (active) {
            const int valid_start = max(t0, my_t_start);
            const int valid_end   = min(t0 + tile_len, my_kv_len);
            if (valid_start < valid_end) {
                const int tk_lo = valid_start - t0;
                const int tk_hi = valid_end - t0;

                float tile_max = m_w;
                float my_score = -FLT_MAX;
                for (int tk = tk_lo; tk < tk_hi; ++tk) {
                    const half2* kt2 = smK2 + tk * half2_d;
                    float dot = 0.0f;
                    int e = 0;
                    for (int p = lane; p < half2_d; p += 32) {
                        const float2 kf = __half22float2(kt2[p]);
                        dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
                        e++;
                    }
                    dot = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);
                    if (dot > tile_max) tile_max = dot;
                    if (lane == tk) my_score = dot;
                }

                const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - tile_max);
                l_w *= alpha;
                for (int e = 0; e < n_pair; ++e) {
                    o_reg[e].x *= alpha;
                    o_reg[e].y *= alpha;
                }

                const float my_prob = (lane >= tk_lo && lane < tk_hi) ? expf(my_score - tile_max) : 0.0f;
                const float tile_l  = __shfl_sync(0xffffffffu, warp_reduce_sum(my_prob), 0);
                l_w += tile_l;

                for (int tk = tk_lo; tk < tk_hi; ++tk) {
                    const float prob = __shfl_sync(0xffffffffu, my_prob, tk);
                    const half2* vt2 = smV2 + tk * half2_d;
                    int e = 0;
                    for (int p = lane; p < half2_d; p += 32) {
                        const float2 vf = __half22float2(vt2[p]);
                        o_reg[e].x = fmaf(prob, vf.x, o_reg[e].x);
                        o_reg[e].y = fmaf(prob, vf.y, o_reg[e].y);
                        e++;
                    }
                }
                m_w = tile_max;
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        float2* o_ptr2 = reinterpret_cast<float2*>(
            out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim));
        int e = 0;
        for (int p = lane; p < half2_d; p += 32) {
            o_ptr2[p] = make_float2(o_reg[e].x * inv_l, o_reg[e].y * inv_l);
            e++;
        }
    }
}

// 通用 Batched-GEMM Prefill Attention 辅助核函数：
// 1) 从 F16 KV Cache 解包 [t_start, t_start + kv_len) 为 [n_head_kv, kv_len, head_dim] F32
__global__ void unpack_kv_f16_to_f32_batched_kernel(const half* __restrict__ k_cache,
                                                    const half* __restrict__ v_cache,
                                                    float* __restrict__ k_out,
                                                    float* __restrict__ v_out,
                                                    int n_head_kv,
                                                    int kv_len,
                                                    int head_dim,
                                                    int t_start,
                                                    int ring_len) {
    const size_t total = static_cast<size_t>(n_head_kv) * static_cast<size_t>(kv_len) * static_cast<size_t>(head_dim);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d   = static_cast<int>(idx % static_cast<size_t>(head_dim));
    const size_t r = idx / static_cast<size_t>(head_dim);
    const int t   = static_cast<int>(r % static_cast<size_t>(kv_len));
    const int kvh = static_cast<int>(r / static_cast<size_t>(kv_len));
    const int g_t = t_start + t;
    const int slot_t = (ring_len > 0) ? (g_t % ring_len) : g_t;
    const size_t src_off = (static_cast<size_t>(slot_t) * static_cast<size_t>(n_head_kv) + kvh) * static_cast<size_t>(head_dim) + d;
    k_out[idx] = __half2float(k_cache[src_off]);
    v_out[idx] = __half2float(v_cache[src_off]);
}

// 2) 当 n_head_kv > 1 时，将 Q[q_base..q_base+bq, n_head, hd] 重排为 [n_head_kv, bq * gqa_ratio, hd]
__global__ void pack_gqa_q_kernel(const float* __restrict__ q_in,
                                  float* __restrict__ q_out,
                                  int bq,
                                  int n_head,
                                  int n_head_kv,
                                  int head_dim) {
    const int gqa_ratio = n_head / n_head_kv;
    const size_t total  = static_cast<size_t>(bq) * static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d   = static_cast<int>(idx % static_cast<size_t>(head_dim));
    const size_t r = idx / static_cast<size_t>(head_dim);
    const int h   = static_cast<int>(r % static_cast<size_t>(n_head));
    const int ql  = static_cast<int>(r / static_cast<size_t>(n_head));
    const int kvh = h / gqa_ratio;
    const int g   = h % gqa_ratio;
    const size_t dst = ((static_cast<size_t>(kvh) * static_cast<size_t>(bq * gqa_ratio) +
                         static_cast<size_t>(ql * gqa_ratio + g)) * static_cast<size_t>(head_dim)) + d;
    q_out[dst] = q_in[idx];
}

// 3) 当 n_head_kv > 1 时，将 O[n_head_kv, bq * gqa_ratio, hd] 写回 [q_base..q_base+bq, n_head, hd]
__global__ void unpack_gqa_o_kernel(const float* __restrict__ o_in,
                                    float* __restrict__ o_out,
                                    int bq,
                                    int n_head,
                                    int n_head_kv,
                                    int head_dim) {
    const int gqa_ratio = n_head / n_head_kv;
    const size_t total  = static_cast<size_t>(bq) * static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d   = static_cast<int>(idx % static_cast<size_t>(head_dim));
    const size_t r = idx / static_cast<size_t>(head_dim);
    const int h   = static_cast<int>(r % static_cast<size_t>(n_head));
    const int ql  = static_cast<int>(r / static_cast<size_t>(n_head));
    const int kvh = h / gqa_ratio;
    const int g   = h % gqa_ratio;
    const size_t src = ((static_cast<size_t>(kvh) * static_cast<size_t>(bq * gqa_ratio) +
                         static_cast<size_t>(ql * gqa_ratio + g)) * static_cast<size_t>(head_dim)) + d;
    o_out[idx] = o_in[src];
}

// 4) 原地 Causal + 可选 Sliding Window Softmax：每 block 4 warps 处理 4 行（每 warp 1 行）
__global__ void attn_causal_ring_softmax_inplace_kernel(float* __restrict__ scores,
                                                        int total_rows,
                                                        int rows_per_kvh,
                                                        int gqa_ratio,
                                                        int kv_len,
                                                        int q_pos_base,
                                                        int t_start,
                                                        int ring_len) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= total_rows) return;

    const int local_r = row % rows_per_kvh;
    const int q_local = local_r / gqa_ratio;
    const int q_pos   = q_pos_base + q_local;
    const int min_t   = (ring_len > 0 && (q_pos + 1) > ring_len) ? (q_pos + 1 - ring_len) : 0;
    const int j_lo    = max(0, min_t - t_start);
    const int j_hi    = min(kv_len, q_pos + 1 - t_start);

    float* s = scores + static_cast<size_t>(row) * static_cast<size_t>(kv_len);

    float vmax = -FLT_MAX;
    for (int j = j_lo + lane; j < j_hi; j += 32) {
        vmax = fmaxf(vmax, s[j]);
    }
    vmax = warp_allreduce_max(vmax);

    float vsum = 0.0f;
    for (int j = lane; j < kv_len; j += 32) {
        if (j >= j_lo && j < j_hi) {
            const float p = expf(s[j] - vmax);
            s[j] = p;
            vsum += p;
        } else {
            s[j] = 0.0f;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        vsum += __shfl_xor_sync(0xffffffffu, vsum, off);
    }
    const float inv = (vsum > 0.0f) ? (1.0f / vsum) : 0.0f;
    for (int j = j_lo + lane; j < j_hi; j += 32) {
        s[j] *= inv;
    }
}

// ============================================================================
// 11. Physical-Wall Kernels: Native Q4_0 / Q4_K / Q6_K (dp4a GEMV + FP16 Chunked Dequant + Embedding),
//     FusedLinearResidual, FusedGateUpSwiGLU -> Q8_1, and Split-K FlashDecoding GQA
// ============================================================================
__device__ __forceinline__ float load_half_unaligned(const uint8_t* p) {
    uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    half hv = *reinterpret_cast<const half*>(&h);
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

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

// Q8_0 GEMV with optional fused residual add (FusedLinearResidual)
__global__ void gemv_q8_0_q8_1_res_kernel(const int8_t* __restrict__ w_qs,
                                          const half* __restrict__ w_d,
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
    const int n_half   = n_blocks << 1;
    const int4* w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
    for (int hb = lane; hb < n_half; hb += 32) {
        const int  blk = hb >> 1;
        const int4 wv  = w_row_q4[hb];
        const int4 xv  = x_q4[hb];
        int dot = dp4a_i8(wv.x, xv.x, 0);
        dot     = dp4a_i8(wv.y, xv.y, dot);
        dot     = dp4a_i8(wv.z, xv.z, dot);
        dot     = dp4a_i8(wv.w, xv.w, dot);
        acc += static_cast<float>(dot) * (__half2float(w_row_d[blk]) * x_d[blk]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Native Q4_0 -> Q8_1 dp4a Warp GEMV (18 bytes / 32 weights)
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
        acc += dw * (static_cast<float>(dot) * x_d[b] - 8.0f * x_s[b]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Physical-Wall Native Q4_K -> Q8_1 dp4a Warp GEMV (8 lanes/super-block, 128B coalesced uint4 loads, 100% Warp utilization)
__global__ void gemv_q4_k_q8_1_kernel(const uint8_t* __restrict__ w_raw,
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

    const int n_sblocks = in_dim >> 8;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;

    const int sb_off    = lane >> 3;
    const int tid_in_sb = lane & 7;
    const int g         = tid_in_sb >> 1;
    const int part      = tid_in_sb & 1;

    float acc = 0.0f;
    for (int sb = sb_off; sb < n_sblocks; sb += 4) {
        const uint8_t* bp     = row_ptr + static_cast<size_t>(sb) * 144u;
        const float    d      = load_half_unaligned(bp);
        const float    dmin   = load_half_unaligned(bp + 2);
        const uint8_t* scales = bp + 4;

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_dev(2 * g + 0, scales, sc0, m0);
        get_scale_min_k4_dev(2 * g + 1, scales, sc1, m1);

        const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + g * 32 + part * 16);
        const int blk0 = sb * 8 + 2 * g + 0;
        const int blk1 = sb * 8 + 2 * g + 1;
        const int4 xv0 = *reinterpret_cast<const int4*>(x_qs + (blk0 << 5) + part * 16);
        const int4 xv1 = *reinterpret_cast<const int4*>(x_qs + (blk1 << 5) + part * 16);

        int dot0 = dp4a_i8(static_cast<int>(qv.x & 0x0F0F0F0Fu), xv0.x, 0);
        dot0     = dp4a_i8(static_cast<int>(qv.y & 0x0F0F0F0Fu), xv0.y, dot0);
        dot0     = dp4a_i8(static_cast<int>(qv.z & 0x0F0F0F0Fu), xv0.z, dot0);
        dot0     = dp4a_i8(static_cast<int>(qv.w & 0x0F0F0F0Fu), xv0.w, dot0);

        int dot1 = dp4a_i8(static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
        dot1     = dp4a_i8(static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
        dot1     = dp4a_i8(static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
        dot1     = dp4a_i8(static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);

        acc = fmaf(d * static_cast<float>(sc0) * x_d[blk0], static_cast<float>(dot0), acc);
        acc = fmaf(d * static_cast<float>(sc1) * x_d[blk1], static_cast<float>(dot1), acc);
        if (part == 0) {
            acc -= dmin * (static_cast<float>(m0) * x_s[blk0] + static_cast<float>(m1) * x_s[blk1]);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Physical-Wall Native Q6_K -> Q8_1 dp4a Warp GEMV (8 lanes/super-block, SWAR int8x4 unpack + hardware __dp4a)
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

            const uint32_t u1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
            const uint32_t u2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t u3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t u4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);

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
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Row-chunked GPU dequant to FP16 for TensorCore Prefill (cublasGemmEx) — 32 threads / super-block coalesced!
__global__ void dequant_q4_0_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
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
    half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (b << 5));
    for (int j = 0; j < 16; ++j) {
        out[j]      = __float2half(dw * static_cast<float>(static_cast<int>(qs[j] & 0xF) - 8));
        out[j + 16] = __float2half(dw * static_cast<float>(static_cast<int>(qs[j] >> 4)  - 8));
    }
}

__global__ void dequant_q4_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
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
    half* out             = dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8));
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

__global__ void dequant_q6_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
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
    half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8));
    const int is = l >> 4;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql_p = ql + n * 64;
        const uint8_t* qh_p = qh + n * 32;
        const int8_t*  sc_p = sc + n * 8;
        half* on = out + n * 128;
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
    const int g = rem >> 6;        // 0..3
    const int sub = (rem >> 5) & 1; // 0=lo, 1=hi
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
    const int n = rem >> 7;        // 0..1
    const int r128 = rem & 127;
    const int qgrp = r128 >> 5;    // 0..3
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

// Split-K FlashDecoding GQA Decode Attention (saturates all 58 SMs on L4 when n_head < 64)
__global__ void gqa_attention_decode_splitk_part_f16_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ part_m,   // [n_head, split_k]
    float* __restrict__ part_l,   // [n_head, split_k]
    float* __restrict__ part_acc, // [n_head, split_k, head_dim]
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_past,
    const int* __restrict__ d_pos,
    float scale,
    int ring_len,
    int split_k) {
    const int h   = blockIdx.x;
    const int sk  = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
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
    float acc_reg[8]; // up to 256 head_dim (8 per lane)
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc_reg[r] = 0.0f;

    for (int t = k_beg + wid; t < k_end; t += n_warps) {
        const int abs_t  = t_start + t;
        const int slot_t = (ring_len > 0) ? (abs_t % ring_len) : abs_t;
        const half* kt = k_cache + static_cast<size_t>(slot_t) * kv_dim + kh * head_dim;
        const half* vt = v_cache + static_cast<size_t>(slot_t) * kv_dim + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot += qh[d] * __half2float(kt[d]);
        dot = warp_reduce_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p     = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (int r = 0, d = lane; d < head_dim; ++r, d += 32) {
            acc_reg[r] = acc_reg[r] * alpha + p * __half2float(vt[d]);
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
            if (sm_m[w] != -FLT_MAX) l_tot += sm_l[w] * expf(sm_m[w] - m_tot);
        }
        if (lane == 0) {
            part_m[h * split_k + sk] = m_tot;
            part_l[h * split_k + sk] = l_tot;
        }
        float* dst = part_acc + (static_cast<size_t>(h) * split_k + sk) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float s = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                if (sm_m[w] != -FLT_MAX) s += sm_o[w * head_dim + d] * expf(sm_m[w] - m_tot);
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
        const float w = expf(mk - m_max);
        l_sum += part_l[h * split_k + sk] * w;
        o_sum += part_acc[(static_cast<size_t>(h) * split_k + sk) * head_dim + d] * w;
    }
    out[h * head_dim + d] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}

} // namespace llmoo::cuda_kernels
