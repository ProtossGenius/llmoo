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

// Decode 专用（L=1, D%32==0）：SMEM 缓存 + float4 向量化单遍读取 + 高并行 Warp (最高 1024t/32w) 零 Local-Memory 溢出完成 (可选 ResidualAdd) + RMSNorm + Q8_1 打包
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
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_blocks = D >> 5;
    __shared__ float smem[32];

    // Fast SMEM-cached + float4 path for D <= 8192 (0 local memory spills, single DRAM pass over x & branch!)
    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_x[8192];
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(x);
        const float4* b4 = reinterpret_cast<const float4*>(branch);
        float4*       s4 = reinterpret_cast<float4*>(sm_x);
        float ss = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            if (b4) {
                const float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                x4[i] = v;
            }
            s4[i] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = warp_reduce_sum(ss);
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
            const int idx  = (b << 5) + lane;
            const float wi = add_one ? (1.0f + w[idx]) : w[idx];
            const float v  = sm_x[idx] * inv_rms * wi;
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
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        if (branch) {
            v += branch[i];
            x[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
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

// Universal Sandwich-Norm Fusion (Decode L==1):
// Single-block SMEM-cached + float4 kernel fusing PostRMSNorm(branch) + ResidualAdd(x += branch_norm) + PreRMSNorm(x -> y) + QuantQ8_1(y)!
__global__ void fused_postnorm_res_prenorm_quant_decode_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w_post,
    const float* __restrict__ w_pre,
    float* __restrict__ y_f32,
    int8_t* __restrict__ y_qs,
    float* __restrict__ y_d,
    float* __restrict__ y_s,
    int D,
    float eps_post,
    bool add_one_post,
    float eps_pre,
    bool add_one_pre) {
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_blocks = D >> 5;
    __shared__ float smem[32];

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_b[8192];
        const int d4 = D >> 2;
        float4*       x4  = reinterpret_cast<float4*>(x);
        const float4* b4  = reinterpret_cast<const float4*>(branch);
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        float4*       s4  = reinterpret_cast<float4*>(sm_b);

        float ss_post = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 bv = b4[i];
            s4[i] = bv;
            ss_post = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, ss_post))));
        }
        ss_post = warp_reduce_sum(ss_post);
        if (lane == 0) smem[wid] = ss_post;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_post);
        }
        __syncthreads();
        const float inv_post = smem[0];

        float ss_pre = 0.0f;
        const float bias_post = add_one_post ? 1.0f : 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 xv = x4[i];
            const float4 bv = s4[i];
            const float4 wp = wp4[i];
            xv.x = fmaf(bv.x * inv_post, bias_post + wp.x, xv.x);
            xv.y = fmaf(bv.y * inv_post, bias_post + wp.y, xv.y);
            xv.z = fmaf(bv.z * inv_post, bias_post + wp.z, xv.z);
            xv.w = fmaf(bv.w * inv_post, bias_post + wp.w, xv.w);
            x4[i] = xv;
            s4[i] = xv;
            ss_pre = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss_pre))));
        }
        ss_pre = warp_reduce_sum(ss_pre);
        if (lane == 0) smem[wid] = ss_pre;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_pre);
        }
        __syncthreads();
        const float inv_pre = smem[0];

        for (int b = wid; b < n_blocks; b += n_warps) {
            const int idx   = (b << 5) + lane;
            const float wpr = add_one_pre ? (1.0f + w_pre[idx]) : w_pre[idx];
            const float v   = sm_b[idx] * inv_pre * wpr;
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
        return;
    }

    // Fallback for huge D > 4096
    float ss_post = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float bv = branch[i];
        ss_post = fmaf(bv, bv, ss_post);
    }
    ss_post = warp_reduce_sum(ss_post);
    if (lane == 0) smem[wid] = ss_post;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_post);
    }
    __syncthreads();
    const float inv_post = smem[0];

    float ss_pre = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float wp = add_one_post ? (1.0f + w_post[i]) : w_post[i];
        const float xv = x[i] + branch[i] * inv_post * wp;
        x[i] = xv;
        ss_pre = fmaf(xv, xv, ss_pre);
    }
    ss_pre = warp_reduce_sum(ss_pre);
    if (lane == 0) smem[wid] = ss_pre;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_pre);
    }
    __syncthreads();
    const float inv_pre = smem[0];

    for (int b = wid; b < n_blocks; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float wpr = add_one_pre ? (1.0f + w_pre[idx]) : w_pre[idx];
        const float v   = x[idx] * inv_pre * wpr;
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

// Universal Sandwich-Norm Fusion (Prefill L > 1):
// 1 block per token, SMEM-cached + float4/half2 vectorized PostRMSNorm(branch) + ResidualAdd(x += branch_norm) + PreRMSNorm(x -> y_f32 + optional y_f16)
__global__ void fused_postnorm_res_prenorm_prefill_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w_post,
    const float* __restrict__ w_pre,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int L,
    int D,
    float eps_post,
    bool add_one_post,
    float eps_pre,
    bool add_one_pre) {
    const int row = blockIdx.x;
    if (row >= L) return;
    float*       xr = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br = branch + static_cast<size_t>(row) * static_cast<size_t>(D);
    float*       yr = y_f32 ? (y_f32 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    half*        yh = y_f16 ? (y_f16 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float smem[16];

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_b[8192];
        const int d4 = D >> 2;
        float4*       x4  = reinterpret_cast<float4*>(xr);
        const float4* b4  = reinterpret_cast<const float4*>(br);
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        const float4* wr4 = reinterpret_cast<const float4*>(w_pre);
        float4*       s4  = reinterpret_cast<float4*>(sm_b);

        float ss_post = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 bv = b4[i];
            s4[i] = bv;
            ss_post = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, ss_post))));
        }
        ss_post = warp_reduce_sum(ss_post);
        if (lane == 0) smem[wid] = ss_post;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_post);
        }
        __syncthreads();
        const float inv_post = smem[0];

        float ss_pre = 0.0f;
        const float bpost = add_one_post ? 1.0f : 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 xv = x4[i];
            const float4 bv = s4[i];
            const float4 wp = wp4[i];
            xv.x = fmaf(bv.x * inv_post, bpost + wp.x, xv.x);
            xv.y = fmaf(bv.y * inv_post, bpost + wp.y, xv.y);
            xv.z = fmaf(bv.z * inv_post, bpost + wp.z, xv.z);
            xv.w = fmaf(bv.w * inv_post, bpost + wp.w, xv.w);
            x4[i] = xv;
            s4[i] = xv;
            ss_pre = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss_pre))));
        }
        ss_pre = warp_reduce_sum(ss_pre);
        if (lane == 0) smem[wid] = ss_pre;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_pre);
        }
        __syncthreads();
        const float inv_pre = smem[0];
        const float bpre = add_one_pre ? 1.0f : 0.0f;
        float4* yr4 = reinterpret_cast<float4*>(yr);
        uint2*  yh4 = reinterpret_cast<uint2*>(yh);
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 xv = s4[i];
            const float4 wr = wr4[i];
            const float4 ov = make_float4(
                xv.x * inv_pre * (bpre + wr.x),
                xv.y * inv_pre * (bpre + wr.y),
                xv.z * inv_pre * (bpre + wr.z),
                xv.w * inv_pre * (bpre + wr.w));
            if (yr4) yr4[i] = ov;
            if (yh4) {
                const half2 h0 = __floats2half2_rn(ov.x, ov.y);
                const half2 h1 = __floats2half2_rn(ov.z, ov.w);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&h0);
                pack.y = *reinterpret_cast<const uint32_t*>(&h1);
                yh4[i] = pack;
            }
        }
        return;
    }

    float ss_post = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float bv = br[i];
        ss_post = fmaf(bv, bv, ss_post);
    }
    ss_post = warp_reduce_sum(ss_post);
    if (lane == 0) smem[wid] = ss_post;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_post);
    }
    __syncthreads();
    const float inv_post = smem[0];

    float ss_pre = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float wp = add_one_post ? (1.0f + w_post[i]) : w_post[i];
        const float xv = xr[i] + br[i] * inv_post * wp;
        xr[i] = xv;
        ss_pre = fmaf(xv, xv, ss_pre);
    }
    ss_pre = warp_reduce_sum(ss_pre);
    if (lane == 0) smem[wid] = ss_pre;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps_pre);
    }
    __syncthreads();
    const float inv_pre = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        const float wpr = add_one_pre ? (1.0f + w_pre[i]) : w_pre[i];
        const float v   = xr[i] * inv_pre * wpr;
        if (yr) yr[i] = v;
        if (yh) yh[i] = __float2half(v);
    }
}

// Universal Fused Prefill (L > 1) Q/K Per-Head Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache (1 launch!)
// Grid = (L, n_head_q + n_head_kv + n_head_kv), Block = (head_dim <= 64 ? 64 : 128)
__global__ void fused_qk_norm_rope_kv_cache_prefill_kernel(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_in,
    half* __restrict__ k_cache_layer,
    const float* __restrict__ v_in,
    half* __restrict__ v_cache_layer,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    float eps_q,
    bool add_one_q,
    float eps_k,
    bool add_one_k,
    int L,
    int n_head_q,
    int n_head_kv,
    int head_dim,
    int n_past,
    float rope_base,
    const float* __restrict__ rope_freqs,
    int rope_dim,
    int ring_len_k,
    int ring_len_v,
    bool interleaved,
    int b_offset = 0) {
    const int t   = blockIdx.x;
    const int b   = blockIdx.y + b_offset;
    const int tid = threadIdx.x;
    if (t >= L) return;
    const int pos    = n_past + t;
    const int q_dim  = n_head_q * head_dim;
    const int kv_dim = n_head_kv * head_dim;

    if (b >= n_head_q + n_head_kv) {
        const int h = b - n_head_q - n_head_kv;
        if (h >= n_head_kv) return;
        const int dst_pos = (ring_len_v > 0) ? (pos % ring_len_v) : pos;
        const float* src = v_in + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        half*        dst = v_cache_layer + static_cast<size_t>(dst_pos) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            dst[i] = __float2half(src[i]);
        }
        return;
    }

    const bool   is_q = (b < n_head_q);
    const int    h    = is_q ? b : (b - n_head_q);
    const float* src  = is_q
                            ? (q_in + static_cast<size_t>(t) * static_cast<size_t>(q_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim))
                            : (k_in + static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim));
    const float* wn   = is_q ? w_q_norm : w_k_norm;
    const float  eps  = is_q ? eps_q : eps_k;
    const bool   add1 = is_q ? add_one_q : add_one_k;

    __shared__ float sm[512];
    __shared__ float sm_red[8];

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = src[i];
        sm[i] = v;
        if (wn) ss = fmaf(v, v, ss);
    }
    if (wn) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < (blockDim.x >> 5)) ? sm_red[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) sm_red[0] = rsqrtf(val / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv_rms = sm_red[0];
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float wi = add1 ? (1.0f + wn[i]) : wn[i];
            sm[i] *= inv_rms * wi;
        }
    }
    __syncthreads();

    const int half_dim = head_dim >> 1;
    const int rdim     = (rope_dim > 0 && rope_dim < head_dim) ? rope_dim : head_dim;
    const int half_r   = rdim >> 1;

    float* dst_q = is_q ? (q_out + static_cast<size_t>(t) * static_cast<size_t>(q_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim)) : nullptr;
    const int dst_pos_k = (ring_len_k > 0) ? (pos % ring_len_k) : pos;
    half*  dst_k = is_q ? nullptr : (k_cache_layer + static_cast<size_t>(dst_pos_k) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim));

    for (int i = tid; i < half_dim; i += blockDim.x) {
        if (i < half_r) {
            float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
            if (rope_freqs) {
                const float rf = rope_freqs[i];
                freq = (rf > 1e20f) ? 0.0f : ((rf != 0.0f) ? (freq / rf) : freq);
            }
            float s, c;
            __sincosf(static_cast<float>(pos) * freq, &s, &c);
            const int i0 = interleaved ? (i * 2) : i;
            const int i1 = interleaved ? (i * 2 + 1) : (i + half_r);
            const float x0 = sm[i0];
            const float x1 = sm[i1];
            const float o0 = x0 * c - x1 * s;
            const float o1 = x0 * s + x1 * c;
            if (is_q) {
                dst_q[i0] = o0;
                dst_q[i1] = o1;
            } else {
                dst_k[i0] = __float2half(o0);
                dst_k[i1] = __float2half(o1);
            }
        } else {
            const int p0 = rdim + (i - half_r) * 2;
            if (is_q) {
                dst_q[p0]     = sm[p0];
                dst_q[p0 + 1] = sm[p0 + 1];
            } else {
                dst_k[p0]     = __float2half(sm[p0]);
                dst_k[p0 + 1] = __float2half(sm[p0 + 1]);
            }
        }
    }
}

// Universal Fused Decode Q/K Per-Head Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache (1 launch instead of 3-5!)
__global__ void fused_qk_norm_rope_kv_cache_decode_kernel(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_in,
    half* __restrict__ k_cache_layer,
    const float* __restrict__ v_in,
    half* __restrict__ v_cache_layer,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    float eps_q,
    bool add_one_q,
    float eps_k,
    bool add_one_k,
    int n_head_q,
    int n_head_kv,
    int head_dim,
    const int* __restrict__ d_pos,
    float rope_base,
    const float* __restrict__ rope_freqs,
    int rope_dim,
    int ring_len_k,
    int ring_len_v,
    bool interleaved,
    int b_offset = 0) {
    const int b   = blockIdx.x + b_offset;
    const int tid = threadIdx.x;
    const int pos = *d_pos;
    const int kv_dim = n_head_kv * head_dim;

    // Group 2: V Cache Append / Ring
    if (b >= n_head_q + n_head_kv) {
        const int h = b - n_head_q - n_head_kv;
        if (h >= n_head_kv) return;
        const int dst_pos = (ring_len_v > 0) ? (pos % ring_len_v) : pos;
        const float* src = v_in + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        half*        dst = v_cache_layer + static_cast<size_t>(dst_pos) * static_cast<size_t>(kv_dim) +
                           static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            dst[i] = __float2half(src[i]);
        }
        return;
    }

    const bool   is_q   = (b < n_head_q);
    const int    h      = is_q ? b : (b - n_head_q);
    const float* src    = (is_q ? q_in : k_in) + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    const float* wn     = is_q ? w_q_norm : w_k_norm;
    const float  eps    = is_q ? eps_q : eps_k;
    const bool   add1   = is_q ? add_one_q : add_one_k;

    __shared__ float sm[512];
    __shared__ float sm_red[8];

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = src[i];
        sm[i] = v;
        if (wn) ss = fmaf(v, v, ss);
    }
    if (wn) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < (blockDim.x >> 5)) ? sm_red[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) sm_red[0] = rsqrtf(val / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv_rms = sm_red[0];
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float wi = add1 ? (1.0f + wn[i]) : wn[i];
            sm[i] *= inv_rms * wi;
        }
    }
    __syncthreads();

    const int half_dim = head_dim >> 1;
    const int rdim     = (rope_dim > 0 && rope_dim < head_dim) ? rope_dim : head_dim;
    const int half_r   = rdim >> 1;

    float* dst_q = is_q ? (q_out + static_cast<size_t>(h) * static_cast<size_t>(head_dim)) : nullptr;
    const int dst_pos_k = (ring_len_k > 0) ? (pos % ring_len_k) : pos;
    half*  dst_k = is_q ? nullptr : (k_cache_layer + static_cast<size_t>(dst_pos_k) * static_cast<size_t>(kv_dim) +
                                     static_cast<size_t>(h) * static_cast<size_t>(head_dim));

    for (int i = tid; i < half_dim; i += blockDim.x) {
        if (i < half_r) {
            float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
            if (rope_freqs) {
                const float rf = rope_freqs[i];
                freq = (rf > 1e20f) ? 0.0f : ((rf != 0.0f) ? (freq / rf) : freq);
            }
            float s, c;
            __sincosf(static_cast<float>(pos) * freq, &s, &c);
            const int i0 = interleaved ? (i * 2) : i;
            const int i1 = interleaved ? (i * 2 + 1) : (i + half_r);
            const float x0 = sm[i0];
            const float x1 = sm[i1];
            const float o0 = x0 * c - x1 * s;
            const float o1 = x0 * s + x1 * c;
            if (is_q) {
                dst_q[i0] = o0;
                dst_q[i1] = o1;
            } else {
                dst_k[i0] = __float2half(o0);
                dst_k[i1] = __float2half(o1);
            }
        } else {
            const int p0 = rdim + (i - half_r) * 2;
            if (is_q) {
                dst_q[p0]     = sm[p0];
                dst_q[p0 + 1] = sm[p0 + 1];
            } else {
                dst_k[p0]     = __float2half(sm[p0]);
                dst_k[p0 + 1] = __float2half(sm[p0 + 1]);
            }
        }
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
            freq = (rf > 1e20f) ? 0.0f : ((rf != 0.0f) ? (freq / rf) : freq);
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
            freq = (rf > 1e20f) ? 0.0f : ((rf != 0.0f) ? (freq / rf) : freq);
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
// Fast low-SMEM templated GQA Decode kernel for HEAD_DIM = 64 / 128 / 256 + optional fused Q8_1 output quantization
template <int HEAD_DIM>
__global__ void gqa_attention_decode_fast_f16_kernel(const float* __restrict__ q,
                                                     const half* __restrict__ k_cache,
                                                     const half* __restrict__ v_cache,
                                                     float* __restrict__ out,
                                                     int n_head,
                                                     int n_head_kv,
                                                     int n_past,
                                                     const int* __restrict__ d_pos,
                                                     float scale,
                                                     int ring_len = 0,
                                                     int8_t* __restrict__ out_q8_qs = nullptr,
                                                     float* __restrict__ out_q8_d   = nullptr,
                                                     float* __restrict__ out_q8_s   = nullptr) {
    constexpr int HALF2_D = HEAD_DIM >> 1;
    constexpr int N_PAIR  = HALF2_D / 32; // 1 (hd=64), 2 (hd=128), 4 (hd=256)
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int n_warp = blockDim.x >> 5; // 4 or 8

    const int kv_h    = h / (n_head / n_head_kv);
    const int kv_dim  = n_head_kv * HEAD_DIM;
    const int raw_len = (d_pos ? *d_pos : n_past) + 1;
    const int kv_len  = (ring_len > 0 && raw_len > ring_len) ? ring_len : raw_len;

    const float2* q2_ptr = reinterpret_cast<const float2*>(q + h * HEAD_DIM);
    float2 q_reg[N_PAIR];
    float2 o_reg[N_PAIR];
    #pragma unroll
    for (int e = 0; e < N_PAIR; ++e) {
        const float2 qv = q2_ptr[lane + e * 32];
        q_reg[e] = make_float2(qv.x * scale, qv.y * scale);
        o_reg[e] = make_float2(0.0f, 0.0f);
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t = wid; t < kv_len; t += n_warp) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
        const half2* kt2 = reinterpret_cast<const half2*>(k_cache + base);
        const half2* vt2 = reinterpret_cast<const half2*>(v_cache + base);

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const float2 kf = __half22float2(kt2[lane + e * 32]);
            dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float prob  = __expf(dot - m_new);
        l_w = fmaf(l_w, alpha, prob);

        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const float2 vf = __half22float2(vt2[lane + e * 32]);
            o_reg[e].x = fmaf(prob, vf.x, o_reg[e].x * alpha);
            o_reg[e].y = fmaf(prob, vf.y, o_reg[e].y * alpha);
        }
        m_w = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][HEAD_DIM];

    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < N_PAIR; ++e) {
        const int p = lane + e * 32;
        sm_o[wid][(p << 1) + 0] = o_reg[e].x;
        sm_o[wid][(p << 1) + 1] = o_reg[e].y;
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
        float2* o2_ptr = reinterpret_cast<float2*>(out + h * HEAD_DIM);
        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const int p = lane + e * 32;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int w = 0; w < n_warp; ++w) {
                acc0 = fmaf(sm_o[w][(p << 1) + 0], w_fac[w], acc0);
                acc1 = fmaf(sm_o[w][(p << 1) + 1], w_fac[w], acc1);
            }
            const float v0 = acc0 * inv_l;
            const float v1 = acc1 * inv_l;
            o2_ptr[p] = make_float2(v0, v1);
            if (out_q8_qs) {
                sm_o[0][(p << 1) + 0] = v0;
                sm_o[0][(p << 1) + 1] = v1;
            }
        }
        if (out_q8_qs) {
            __syncwarp();
            constexpr int N_Q8_BLK = HEAD_DIM >> 5;
            const int blk_base = h * N_Q8_BLK;
            #pragma unroll
            for (int qb = 0; qb < N_Q8_BLK; ++qb) {
                const float v    = sm_o[0][(qb << 5) + lane];
                const float amax = warp_allreduce_max(fabsf(v));
                const float d    = amax * (1.0f / 127.0f);
                const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int   qi   = __float2int_rn(v * id);
                out_q8_qs[(blk_base + qb) * 32 + lane] = static_cast<int8_t>(qi);
                if (out_q8_s) {
                    const float bsum = warp_reduce_sum(static_cast<float>(qi) * d);
                    if (lane == 0) out_q8_s[blk_base + qb] = bsum;
                }
                if (lane == 0) out_q8_d[blk_base + qb] = d;
            }
        }
    }
}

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

    // Vectorized half2/float2 fast path for arbitrary even head_dim <= 512 (e.g. 128, 256)
    if ((head_dim & 1) == 0 && head_dim <= 512) {
        const int half2_d = head_dim >> 1;
        const float2* q2_ptr = reinterpret_cast<const float2*>(q + h * head_dim);
        float2 q_reg2[8];
        float2 o_reg2[8];
        int n_pair = 0;
        for (int p = lane; p < half2_d; p += 32) {
            q_reg2[n_pair] = q2_ptr[p];
            o_reg2[n_pair] = make_float2(0.0f, 0.0f);
            n_pair++;
        }

        float m_w = -FLT_MAX;
        float l_w = 0.0f;
        for (int t = wid; t < kv_len; t += n_warp) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * head_dim);
            const half2* kt2 = reinterpret_cast<const half2*>(k_cache + base);
            const half2* vt2 = reinterpret_cast<const half2*>(v_cache + base);
            float dot = 0.0f;
            int e = 0;
            for (int p = lane; p < half2_d; p += 32) {
                const float2 kf = __half22float2(kt2[p]);
                dot = fmaf(q_reg2[e].x, kf.x, fmaf(q_reg2[e].y, kf.y, dot));
                e++;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            dot *= scale;

            const float m_new = fmaxf(m_w, dot);
            const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
            const float prob  = __expf(dot - m_new);
            l_w = fmaf(l_w, alpha, prob);

            e = 0;
            for (int p = lane; p < half2_d; p += 32) {
                const float2 vf = __half22float2(vt2[p]);
                o_reg2[e].x = fmaf(prob, vf.x, o_reg2[e].x * alpha);
                o_reg2[e].y = fmaf(prob, vf.y, o_reg2[e].y * alpha);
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
            for (int p = lane; p < half2_d; p += 32) {
                sm_o[wid][(p << 1) + 0] = o_reg2[e].x;
                sm_o[wid][(p << 1) + 1] = o_reg2[e].y;
                e++;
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
            float2* o2_ptr = reinterpret_cast<float2*>(out + h * head_dim);
            for (int p = lane; p < half2_d; p += 32) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int w = 0; w < n_warp; ++w) {
                    acc0 = fmaf(sm_o[w][(p << 1) + 0], w_fac[w], acc0);
                    acc1 = fmaf(sm_o[w][(p << 1) + 1], w_fac[w], acc1);
                }
                o2_ptr[p] = make_float2(acc0 * inv_l, acc1 * inv_l);
            }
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

    float q_reg[16];
    float o_reg[16];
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
            if (sv[threadIdx.x + s] > sv[threadIdx.x] ||
                (sv[threadIdx.x + s] == sv[threadIdx.x] && si[threadIdx.x + s] < si[threadIdx.x])) {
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
        const float   v = block_vals[i];
        const int32_t idx = block_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x] ||
                (sv[threadIdx.x + s] == sv[threadIdx.x] && si[threadIdx.x + s] < si[threadIdx.x])) {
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
                                                    int ring_len,
                                                    const half* __restrict__ prev_k = nullptr,
                                                    const half* __restrict__ prev_v = nullptr,
                                                    int split_pos = 0) {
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
    const half* ks = (prev_k && g_t < split_pos) ? prev_k : k_cache;
    const half* vs = (prev_v && g_t < split_pos) ? prev_v : v_cache;
    k_out[idx] = __half2float(ks[src_off]);
    v_out[idx] = __half2float(vs[src_off]);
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

// Universal FP16 TensorCore Batched-GEMM Prefill Attention helpers (zero F16->F32 KV conversion, N_pad%8==0 aligned!)
__global__ void unpack_kv_f16_to_f16_batched_kernel(const half* __restrict__ k_cache,
                                                    const half* __restrict__ v_cache,
                                                    half* __restrict__ k_out,
                                                    half* __restrict__ v_out,
                                                    int n_head_kv,
                                                    int kv_len,
                                                    int kv_pad,
                                                    int head_dim,
                                                    int t_start,
                                                    int ring_len,
                                                    const half* __restrict__ prev_k = nullptr,
                                                    const half* __restrict__ prev_v = nullptr,
                                                    int split_pos = 0) {
    const int hd2 = head_dim >> 1;
    const size_t total = static_cast<size_t>(n_head_kv) * static_cast<size_t>(kv_pad) * static_cast<size_t>(hd2);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p   = static_cast<int>(idx % static_cast<size_t>(hd2));
    const size_t r = idx / static_cast<size_t>(hd2);
    const int t   = static_cast<int>(r % static_cast<size_t>(kv_pad));
    const int kvh = static_cast<int>(r / static_cast<size_t>(kv_pad));
    half2 kz = __floats2half2_rn(0.0f, 0.0f);
    half2 vz = kz;
    if (t < kv_len) {
        const int g_t    = t_start + t;
        const int slot_t = (ring_len > 0) ? (g_t % ring_len) : g_t;
        const size_t src_off = (static_cast<size_t>(slot_t) * static_cast<size_t>(n_head_kv) + kvh) * static_cast<size_t>(hd2) + p;
        const half* ks = (prev_k && g_t < split_pos) ? prev_k : k_cache;
        const half* vs = (prev_v && g_t < split_pos) ? prev_v : v_cache;
        kz = reinterpret_cast<const half2*>(ks)[src_off];
        vz = reinterpret_cast<const half2*>(vs)[src_off];
    }
    reinterpret_cast<half2*>(k_out)[idx] = kz;
    reinterpret_cast<half2*>(v_out)[idx] = vz;
}

__global__ void pack_gqa_q_to_f16_kernel(const float* __restrict__ q_in,
                                         half* __restrict__ q_out,
                                         int bq,
                                         int n_head,
                                         int n_head_kv,
                                         int head_dim) {
    const int gqa_ratio = n_head / n_head_kv;
    const int hd2       = head_dim >> 1;
    const size_t total  = static_cast<size_t>(bq) * static_cast<size_t>(n_head) * static_cast<size_t>(hd2);
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p    = static_cast<int>(idx % static_cast<size_t>(hd2));
    const size_t r = idx / static_cast<size_t>(hd2);
    const int h    = static_cast<int>(r % static_cast<size_t>(n_head));
    const int ql   = static_cast<int>(r / static_cast<size_t>(n_head));
    const int kvh  = h / gqa_ratio;
    const int g    = h % gqa_ratio;
    const float2 q2 = reinterpret_cast<const float2*>(q_in)[idx];
    const size_t dst = ((static_cast<size_t>(kvh) * static_cast<size_t>(bq * gqa_ratio) +
                         static_cast<size_t>(ql * gqa_ratio + g)) * static_cast<size_t>(hd2)) + p;
    reinterpret_cast<half2*>(q_out)[dst] = __floats2half2_rn(q2.x, q2.y);
}

// Non-causal Bidirectional Attention padded Q/K/V packer: [L, n_head, head_dim] FP32 -> [n_head, L_pad, head_dim] FP16
__global__ void pack_bidir_f32_to_f16_kernel(const float* __restrict__ src,
                                             half* __restrict__ dst,
                                             int L,
                                             int L_pad,
                                             int n_head,
                                             int head_dim) {
    const int hd2      = head_dim >> 1;
    const size_t total = static_cast<size_t>(n_head) * static_cast<size_t>(L_pad) * static_cast<size_t>(hd2);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p    = static_cast<int>(idx % static_cast<size_t>(hd2));
    const size_t r = idx / static_cast<size_t>(hd2);
    const int t    = static_cast<int>(r % static_cast<size_t>(L_pad));
    const int h    = static_cast<int>(r / static_cast<size_t>(L_pad));
    half2 out_val  = __floats2half2_rn(0.0f, 0.0f);
    if (t < L) {
        const size_t s_idx = (static_cast<size_t>(t) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * static_cast<size_t>(hd2) + p;
        const float2 v2 = reinterpret_cast<const float2*>(src)[s_idx];
        out_val = __floats2half2_rn(v2.x, v2.y);
    }
    reinterpret_cast<half2*>(dst)[idx] = out_val;
}

// Non-causal Bidirectional Softmax converting FP32 scores[total_rows, kv_pad] -> FP16 probs[total_rows, kv_pad]
__global__ void attn_bidir_softmax_f32_to_f16_kernel(const float* __restrict__ scores,
                                                     half* __restrict__ probs_f16,
                                                     int total_rows,
                                                     int kv_len,
                                                     int kv_pad,
                                                     int rows_per_batch = 0,
                                                     int kv_len_b1      = 0) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= total_rows) return;

    const int eff_kv_len = (rows_per_batch > 0 && kv_len_b1 > 0 && row >= rows_per_batch) ? kv_len_b1 : kv_len;

    const float* s = scores + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);
    half*        p = probs_f16 + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);

    float vmax = -FLT_MAX;
    for (int j = lane; j < eff_kv_len; j += 32) {
        vmax = fmaxf(vmax, s[j]);
    }
    vmax = warp_allreduce_max(vmax);

    float vsum = 0.0f;
    for (int j = lane; j < eff_kv_len; j += 32) {
        vsum += __expf(s[j] - vmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vsum += __shfl_xor_sync(0xffffffffu, vsum, off);
    }
    const float inv = (vsum > 0.0f) ? (1.0f / vsum) : 0.0f;
    const half  hz  = __float2half(0.0f);
    for (int j = lane; j < kv_pad; j += 32) {
        p[j] = (j < eff_kv_len) ? __float2half(__expf(s[j] - vmax) * inv) : hz;
    }
}

// Causal + Optional Sliding-Window Softmax converting FP32 scores[rows, kv_pad] -> FP16 probs[rows, kv_pad]
__global__ void attn_causal_ring_softmax_f32_to_f16_kernel(const float* __restrict__ scores,
                                                           half* __restrict__ probs_f16,
                                                           int total_rows,
                                                           int rows_per_kvh,
                                                           int gqa_ratio,
                                                           int kv_len,
                                                           int kv_pad,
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

    const float* s = scores + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);
    half*        p = probs_f16 + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);

    float vmax = -FLT_MAX;
    for (int j = j_lo + lane; j < j_hi; j += 32) {
        vmax = fmaxf(vmax, s[j]);
    }
    vmax = warp_allreduce_max(vmax);

    float vsum = 0.0f;
    for (int j = j_lo + lane; j < j_hi; j += 32) {
        vsum += __expf(s[j] - vmax);
    }
    for (int off = 16; off > 0; off >>= 1) {
        vsum += __shfl_xor_sync(0xffffffffu, vsum, off);
    }
    const float inv = (vsum > 0.0f) ? (1.0f / vsum) : 0.0f;
    const half  hz  = __float2half(0.0f);
    for (int j = lane; j < kv_pad; j += 32) {
        p[j] = (j >= j_lo && j < j_hi) ? __float2half(__expf(s[j] - vmax) * inv) : hz;
    }
}

// Prefill batched QKV split + optional bias epilogue (1 kernel replacing 3 GEMM launches + 3 bias launches!)
__global__ void split_qkv_bias_f32_kernel(const float* __restrict__ qkv,
                                          const float* __restrict__ bq,
                                          const float* __restrict__ bk,
                                          const float* __restrict__ bv,
                                          float* __restrict__ yq,
                                          float* __restrict__ yk,
                                          float* __restrict__ yv,
                                          int L,
                                          int q_dim,
                                          int k_dim,
                                          int v_dim) {
    const int tot_dim = q_dim + k_dim + v_dim;
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(tot_dim);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<size_t>(tot_dim));
    const int c = static_cast<int>(idx % static_cast<size_t>(tot_dim));
    const float v = qkv[idx];
    if (c < q_dim) {
        yq[static_cast<size_t>(t) * static_cast<size_t>(q_dim) + c] = bq ? (v + bq[c]) : v;
    } else if (c < q_dim + k_dim) {
        const int kc = c - q_dim;
        yk[static_cast<size_t>(t) * static_cast<size_t>(k_dim) + kc] = bk ? (v + bk[kc]) : v;
    } else {
        const int vc = c - q_dim - k_dim;
        yv[static_cast<size_t>(t) * static_cast<size_t>(v_dim) + vc] = bv ? (v + bv[vc]) : v;
    }
}

// Prefill batched packed [gate | up] activation -> direct FP16 (or FP32) output
template <bool IS_GEGLU>
__global__ void fused_packed_gate_up_act_to_f16_kernel(const float* __restrict__ packed_gu,
                                                       const float* __restrict__ bg,
                                                       const float* __restrict__ bu,
                                                       half* __restrict__ dst_f16,
                                                       float* __restrict__ dst_f32,
                                                       int L,
                                                       int out_dim) {
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(out_dim);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<size_t>(out_dim));
    const int c = static_cast<int>(idx % static_cast<size_t>(out_dim));
    const float* row = packed_gu + static_cast<size_t>(t) * static_cast<size_t>(2 * out_dim);
    float g = row[c];
    float u = row[out_dim + c];
    if (bg) g += bg[c];
    if (bu) u += bu[c];
    const float v = (IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + expf(-g)))) * u;
    if (dst_f16) dst_f16[idx] = __float2half(v);
    if (dst_f32) dst_f32[idx] = v;
}

// Vectorized half2 Prefill packed [gate | up] (from FP16 cublasGemmEx w/ FP32 accum) -> direct FP16 (or FP32) output!
// Cuts Prefill FusedGateUp DRAM write + read traffic in HALF!
template <bool IS_GEGLU>
__global__ void fused_packed_gate_up_f16_act_to_f16_kernel(const half* __restrict__ packed_gu,
                                                           const float* __restrict__ bg,
                                                           const float* __restrict__ bu,
                                                           half* __restrict__ dst_f16,
                                                           float* __restrict__ dst_f32,
                                                           int L,
                                                           int out_dim) {
    if ((out_dim & 1) == 0) {
        const int half_d   = out_dim >> 1;
        const size_t total = static_cast<size_t>(L) * static_cast<size_t>(half_d);
        const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int t  = static_cast<int>(idx / static_cast<size_t>(half_d));
        const int c2 = static_cast<int>(idx % static_cast<size_t>(half_d));
        const half2* row2 = reinterpret_cast<const half2*>(packed_gu + static_cast<size_t>(t) * static_cast<size_t>(2 * out_dim));
        float2 g = __half22float2(row2[c2]);
        float2 u = __half22float2(row2[half_d + c2]);
        if (bg) {
            const float2 b2 = reinterpret_cast<const float2*>(bg)[c2];
            g.x += b2.x; g.y += b2.y;
        }
        if (bu) {
            const float2 b2 = reinterpret_cast<const float2*>(bu)[c2];
            u.x += b2.x; u.y += b2.y;
        }
        const float v0 = (IS_GEGLU ? gelu_tanh_approx(g.x) : (g.x / (1.0f + expf(-g.x)))) * u.x;
        const float v1 = (IS_GEGLU ? gelu_tanh_approx(g.y) : (g.y / (1.0f + expf(-g.y)))) * u.y;
        if (dst_f16) reinterpret_cast<half2*>(dst_f16)[idx] = __floats2half2_rn(v0, v1);
        if (dst_f32) reinterpret_cast<float2*>(dst_f32)[idx] = make_float2(v0, v1);
        return;
    }
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(out_dim);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<size_t>(out_dim));
    const int c = static_cast<int>(idx % static_cast<size_t>(out_dim));
    const half* row = packed_gu + static_cast<size_t>(t) * static_cast<size_t>(2 * out_dim);
    float g = __half2float(row[c]);
    float u = __half2float(row[out_dim + c]);
    if (bg) g += bg[c];
    if (bu) u += bu[c];
    const float v = (IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + expf(-g)))) * u;
    if (dst_f16) dst_f16[idx] = __float2half(v);
    if (dst_f32) dst_f32[idx] = v;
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
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < n) {
        const float4 f = reinterpret_cast<const float4*>(src)[idx4];
        const half2 h0 = __floats2half2_rn(f.x, f.y);
        const half2 h1 = __floats2half2_rn(f.z, f.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(dst)[idx4] = out;
    } else {
        for (size_t i = base; i < n; ++i) {
            dst[i] = __float2half(src[i]);
        }
    }
}

__global__ void fused_swiglu_to_f16_kernel(const float* __restrict__ gate,
                                           const float* __restrict__ up,
                                           half* __restrict__ dst_f16,
                                           float* __restrict__ dst_f32,
                                           size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        const float v = (g / (1.0f + expf(-g))) * up[idx];
        dst_f16[idx] = __float2half(v);
        if (dst_f32) dst_f32[idx] = v;
    }
}

__global__ void fused_geglu_to_f16_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          half* __restrict__ dst_f16,
                                          float* __restrict__ dst_f32,
                                          size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = gelu_tanh_approx(gate[idx]) * up[idx];
        dst_f16[idx] = __float2half(v);
        if (dst_f32) dst_f32[idx] = v;
    }
}

// Prefill fused (optional ResidualAdd) + RMSNorm + direct FP16 activation output for TensorCore GEMM (SMEM + float4/half2 vectorized)
// Vectorized half2 -> float2 conversion with optional bias & residual accumulate (for CUBLAS_COMPUTE_16F epilogue)
__global__ void cast_f16_to_f32_bias_res_kernel(const half* __restrict__ src_f16,
                                                const float* __restrict__ bias,
                                                float* __restrict__ dst_f32,
                                                int L,
                                                int out_dim,
                                                bool accumulate) {
    if ((out_dim & 1) == 0) {
        const int half_d = out_dim >> 1;
        const size_t total = static_cast<size_t>(L) * static_cast<size_t>(half_d);
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int c2 = static_cast<int>(idx % static_cast<size_t>(half_d));
        float2 v = __half22float2(reinterpret_cast<const half2*>(src_f16)[idx]);
        if (bias) {
            const float2 b2 = reinterpret_cast<const float2*>(bias)[c2];
            v.x += b2.x;
            v.y += b2.y;
        }
        float2* dst2 = reinterpret_cast<float2*>(dst_f32);
        if (accumulate) {
            const float2 prev = dst2[idx];
            v.x += prev.x;
            v.y += prev.y;
        }
        dst2[idx] = v;
        return;
    }
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(out_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % static_cast<size_t>(out_dim));
    float v = __half2float(src_f16[idx]);
    if (bias) v += bias[c];
    if (accumulate) dst_f32[idx] += v;
    else            dst_f32[idx]  = v;
}

__global__ void fused_residual_rmsnorm_to_f16_prefill_kernel(float* __restrict__ x,
                                                             const float* __restrict__ branch,
                                                             const float* __restrict__ w,
                                                             float* __restrict__ y_f32,
                                                             half* __restrict__ y_f16,
                                                             int L,
                                                             int D,
                                                             float eps,
                                                             bool add_one) {
    const int row = blockIdx.x;
    if (row >= L) return;
    float*       xr  = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br  = branch ? (branch + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    float*       yr  = y_f32 ? (y_f32 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    half*        yh  = y_f16 + static_cast<size_t>(row) * static_cast<size_t>(D);

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    __shared__ float smem[32];

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_x[8192];
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(xr);
        const float4* b4 = reinterpret_cast<const float4*>(br);
        float4*       s4 = reinterpret_cast<float4*>(sm_x);
        float ss = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            if (b4) {
                const float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                x4[i] = v;
            }
            s4[i] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv_rms = smem[0];
        const float bias_w = add_one ? 1.0f : 0.0f;
        const float4* w4  = reinterpret_cast<const float4*>(w);
        float4*       yr4 = reinterpret_cast<float4*>(yr);
        uint2*        yh4 = reinterpret_cast<uint2*>(yh);
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 xv = s4[i];
            float4 ov;
            if (w4) {
                const float4 wv = w4[i];
                ov = make_float4(xv.x * inv_rms * (bias_w + wv.x),
                                 xv.y * inv_rms * (bias_w + wv.y),
                                 xv.z * inv_rms * (bias_w + wv.z),
                                 xv.w * inv_rms * (bias_w + wv.w));
            } else {
                ov = make_float4(xv.x * inv_rms, xv.y * inv_rms, xv.z * inv_rms, xv.w * inv_rms);
            }
            if (yr4) yr4[i] = ov;
            const half2 h0 = __floats2half2_rn(ov.x, ov.y);
            const half2 h1 = __floats2half2_rn(ov.z, ov.w);
            uint2 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(&h0);
            pack.y = *reinterpret_cast<const uint32_t*>(&h1);
            yh4[i] = pack;
        }
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xr[i];
        if (br) {
            v += br[i];
            xr[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        const float wi = w ? (add_one ? (1.0f + w[i]) : w[i]) : 1.0f;
        const float v  = xr[i] * inv_rms * wi;
        if (yr) yr[i] = v;
        yh[i] = __float2half(v);
    }
}

// ============================================================================
// Universal Quantized Row Dot-Product Device Primitives (Q8_0/Q4_0/Q5_0/Q4_K/Q6_K)
// ============================================================================
enum QuantKind : int {
    QK_Q8_0 = 0,
    QK_Q4_0 = 1,
    QK_Q5_0 = 2,
    QK_Q4_K = 3,
    QK_Q6_K = 4,
};

// Map 4 inverted Q5_0 high bits (bit k == 1 => original 5th bit == 0 => negative => 0xF0 in byte k)
// Zero carries across bytes: 4 disjoint bit sets {4,11,18,25}, {5,12,19,26}, {6,13,20,27}, {7,14,21,28}.
__device__ __forceinline__ uint32_t q5_0_sign_mask(uint32_t inv_qh4) {
    return (((inv_qh4 & 0xFu) * 0x02040810u) & 0x10101010u) * 15u;
}

__device__ __forceinline__ float dot_row_q8_0_q8_1_blk32(const int8_t* __restrict__ w_qs,
                                                         const half* __restrict__ w_d,
                                                         int row,
                                                         const int8_t* __restrict__ x_qs,
                                                         const float* __restrict__ x_d,
                                                         int in_dim,
                                                         int lane,
                                                         int blk_beg = 0,
                                                         int blk_end = -1) {
    const int n_blocks = in_dim >> 5;
    const int b_end    = (blk_end < 0 || blk_end > n_blocks) ? n_blocks : blk_end;
    const int4* w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int blk = blk_beg + lane;
    if (blk < b_end) {
        int hb_cur = blk << 1;
        int4 w0_cur = __ldg(&w_row_q4[hb_cur]);
        int4 w1_cur = __ldg(&w_row_q4[hb_cur + 1]);
        half wd_cur = __ldg(&w_row_d[blk]);
        for (; blk < b_end; blk += 32) {
            const int blk_nxt = blk + 32;
            int4 w0_nxt, w1_nxt;
            half wd_nxt;
            if (blk_nxt < b_end) {
                const int hb_nxt = blk_nxt << 1;
                w0_nxt = __ldg(&w_row_q4[hb_nxt]);
                w1_nxt = __ldg(&w_row_q4[hb_nxt + 1]);
                wd_nxt = __ldg(&w_row_d[blk_nxt]);
            }
            const int4 x0 = x_q4[hb_cur];
            const int4 x1 = x_q4[hb_cur + 1];
            int dot = dp4a_i8(w0_cur.x, x0.x, 0);
            dot     = dp4a_i8(w0_cur.y, x0.y, dot);
            dot     = dp4a_i8(w0_cur.z, x0.z, dot);
            dot     = dp4a_i8(w0_cur.w, x0.w, dot);
            dot     = dp4a_i8(w1_cur.x, x1.x, dot);
            dot     = dp4a_i8(w1_cur.y, x1.y, dot);
            dot     = dp4a_i8(w1_cur.z, x1.z, dot);
            dot     = dp4a_i8(w1_cur.w, x1.w, dot);
            acc = fmaf(static_cast<float>(dot), __half2float(wd_cur) * x_d[blk], acc);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            wd_cur = wd_nxt;
            hb_cur = blk_nxt << 1;
        }
    }
#else
    for (int blk = blk_beg + lane; blk < b_end; blk += 32) {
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
#endif
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q4_0_q8_1(const uint8_t* __restrict__ w_raw,
                                                   int row,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   const float* __restrict__ x_s,
                                                   int in_dim,
                                                   int lane,
                                                   int blk_beg = 0,
                                                   int blk_end = -1) {
    const int n_blocks = in_dim >> 5;
    const int b_end    = (blk_end < 0 || blk_end > n_blocks) ? n_blocks : blk_end;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 18u;
    float acc = 0.0f;

    for (int b = blk_beg + lane; b < b_end; b += 32) {
        const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(row_ptr + static_cast<size_t>(b) * 18u);
        const uint16_t d_bits = bp16[0];
        const float dw = __half2float(*reinterpret_cast<const half*>(&d_bits));
        const int* x_i32 = reinterpret_cast<const int*>(x_qs + (b << 5));

        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4 = static_cast<uint32_t>(bp16[1 + 2 * j]) |
                                (static_cast<uint32_t>(bp16[2 + 2 * j]) << 16);
            dot = dp4a_i8(static_cast<int>(q4 & 0x0F0F0F0Fu), x_i32[j], dot);
            dot = dp4a_i8(static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu), x_i32[j + 4], dot);
        }
        acc = fmaf(dw, static_cast<float>(dot) * x_d[b] - 8.0f * x_s[b], acc);
    }
    return warp_reduce_sum(acc);
}

// 6-load 4B-aligned Q5_0 block loader (22B/block: 5x LDG.32 + 1x LDG.16 vs 11x LDG.16 -> +9.3% higher DRAM BW!)
__device__ __forceinline__ void load_q5_0_blk(const uint8_t* bp,
                                              float& dw,
                                              uint32_t& inv_qh,
                                              uint32_t& q0,
                                              uint32_t& q1,
                                              uint32_t& q2,
                                              uint32_t& q3) {
    if ((reinterpret_cast<uintptr_t>(bp) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp);
        const uint32_t w0 = __ldg(&p32[0]);
        const uint32_t w1 = __ldg(&p32[1]);
        const uint32_t w2 = __ldg(&p32[2]);
        const uint32_t w3 = __ldg(&p32[3]);
        const uint32_t w4 = __ldg(&p32[4]);
        const uint16_t h5 = __ldg(reinterpret_cast<const uint16_t*>(bp + 20));
        const uint16_t db = static_cast<uint16_t>(w0 & 0xFFFFu);
        dw     = __half2float(*reinterpret_cast<const half*>(&db));
        inv_qh = ~((w0 >> 16) | ((w1 & 0xFFFFu) << 16));
        q0     = (w1 >> 16) | (w2 << 16);
        q1     = (w2 >> 16) | (w3 << 16);
        q2     = (w3 >> 16) | (w4 << 16);
        q3     = (w4 >> 16) | (static_cast<uint32_t>(h5) << 16);
    } else {
        const uint16_t  db  = __ldg(reinterpret_cast<const uint16_t*>(bp));
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp + 2);
        dw     = __half2float(*reinterpret_cast<const half*>(&db));
        inv_qh = ~__ldg(&p32[0]);
        q0     = __ldg(&p32[1]);
        q1     = __ldg(&p32[2]);
        q2     = __ldg(&p32[3]);
        q3     = __ldg(&p32[4]);
    }
}

// Native Q5_0 block (22 bytes / 32 weights: fp16 d + u32 qh + u8 qs[16]), exact match with model_io.cpp
__device__ __forceinline__ float dot_row_q5_0_q8_1(const uint8_t* __restrict__ w_raw,
                                                   int row,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   int in_dim,
                                                   int lane,
                                                   int blk_beg = 0,
                                                   int blk_end = -1) {
    const int n_blocks = in_dim >> 5;
    const int b_end    = (blk_end < 0 || blk_end > n_blocks) ? n_blocks : blk_end;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 22u;
    float acc = 0.0f;

    for (int b = blk_beg + lane; b < b_end; b += 32) {
        float dw;
        uint32_t inv_qh, q0, q1, q2, q3;
        load_q5_0_blk(row_ptr + static_cast<size_t>(b) * 22u, dw, inv_qh, q0, q1, q2, q3);
        const int4* x4 = reinterpret_cast<const int4*>(x_qs + (b << 5));
        const int4 v0 = x4[0], v1 = x4[1];

        int dot = 0;
        dot = dp4a_i8(static_cast<int>((q0 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 0)), v0.x, dot);
        dot = dp4a_i8(static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 16)), v1.x, dot);
        dot = dp4a_i8(static_cast<int>((q1 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 4)), v0.y, dot);
        dot = dp4a_i8(static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 20)), v1.y, dot);
        dot = dp4a_i8(static_cast<int>((q2 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 8)), v0.z, dot);
        dot = dp4a_i8(static_cast<int>(((q2 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 24)), v1.z, dot);
        dot = dp4a_i8(static_cast<int>((q3 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 12)), v0.w, dot);
        dot = dp4a_i8(static_cast<int>(((q3 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 28)), v1.w, dot);
        acc = fmaf(dw * x_d[b], static_cast<float>(dot), acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ void unpack_scale_min_k4_hdr(int g,
                                                        uint32_t hy,
                                                        uint32_t hz,
                                                        uint32_t hw,
                                                        uint8_t& sc0,
                                                        uint8_t& m0,
                                                        uint8_t& sc1,
                                                        uint8_t& m1) {
    if (g < 2) {
        const int sh0 = (2 * g) * 8;
        const int sh1 = sh0 + 8;
        sc0 = static_cast<uint8_t>((hy >> sh0) & 63u);
        m0  = static_cast<uint8_t>((hz >> sh0) & 63u);
        sc1 = static_cast<uint8_t>((hy >> sh1) & 63u);
        m1  = static_cast<uint8_t>((hz >> sh1) & 63u);
    } else {
        const int sh0 = (2 * g - 4) * 8;
        const int sh1 = sh0 + 8;
        sc0 = static_cast<uint8_t>(((hw >> sh0) & 0xFu) | (((hy >> (sh0 + 6)) & 3u) << 4));
        m0  = static_cast<uint8_t>(((hw >> (sh0 + 4)) & 0xFu) | (((hz >> (sh0 + 6)) & 3u) << 4));
        sc1 = static_cast<uint8_t>(((hw >> sh1) & 0xFu) | (((hy >> (sh1 + 6)) & 3u) << 4));
        m1  = static_cast<uint8_t>(((hw >> (sh1 + 4)) & 0xFu) | (((hz >> (sh1 + 6)) & 3u) << 4));
    }
}

__device__ __forceinline__ float dot_row_q4_k_q8_1(const uint8_t* __restrict__ w_raw,
                                                   int row,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   const float* __restrict__ x_s,
                                                   int in_dim,
                                                   int lane,
                                                   int sb_beg = 0,
                                                   int sb_end = -1) {
    const int n_sblocks = in_dim >> 8;
    const int s_end     = (sb_end < 0 || sb_end > n_sblocks) ? n_sblocks : sb_end;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;

    const int sb_off    = lane >> 3;
    const int tid_in_sb = lane & 7;
    const int g         = tid_in_sb >> 1;
    const int part      = tid_in_sb & 1;

    float acc = 0.0f;
    int sb = sb_beg + sb_off;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 2-superblock software prefetch for high-BW HBM2e/HBM3 latency hiding (2x memory-level parallelism per warp)
    if (sb < s_end) {
        const uint8_t* bp_cur = row_ptr + static_cast<size_t>(sb) * 144u;
        uint4 hdr_cur = __ldg(reinterpret_cast<const uint4*>(bp_cur));
        uint4 qv_cur  = __ldg(reinterpret_cast<const uint4*>(bp_cur + 16 + g * 32 + part * 16));
        for (; sb < s_end; sb += 4) {
            const int sb_nxt = sb + 4;
            uint4 hdr_nxt, qv_nxt;
            if (sb_nxt < s_end) {
                const uint8_t* bp_nxt = row_ptr + static_cast<size_t>(sb_nxt) * 144u;
                hdr_nxt = __ldg(reinterpret_cast<const uint4*>(bp_nxt));
                qv_nxt  = __ldg(reinterpret_cast<const uint4*>(bp_nxt + 16 + g * 32 + part * 16));
            }
            const float2 d2   = __half22float2(*reinterpret_cast<const half2*>(&hdr_cur.x));
            const float  d    = d2.x;
            const float  dmin = d2.y;

            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4_hdr(g, hdr_cur.y, hdr_cur.z, hdr_cur.w, sc0, m0, sc1, m1);

            const int blk0 = sb * 8 + 2 * g + 0;
            const int blk1 = sb * 8 + 2 * g + 1;
            const int4 xv0 = *reinterpret_cast<const int4*>(x_qs + (blk0 << 5) + part * 16);
            const int4 xv1 = *reinterpret_cast<const int4*>(x_qs + (blk1 << 5) + part * 16);

            int dot0 = dp4a_i8(static_cast<int>(qv_cur.x & 0x0F0F0F0Fu), xv0.x, 0);
            dot0     = dp4a_i8(static_cast<int>(qv_cur.y & 0x0F0F0F0Fu), xv0.y, dot0);
            dot0     = dp4a_i8(static_cast<int>(qv_cur.z & 0x0F0F0F0Fu), xv0.z, dot0);
            dot0     = dp4a_i8(static_cast<int>(qv_cur.w & 0x0F0F0F0Fu), xv0.w, dot0);

            int dot1 = dp4a_i8(static_cast<int>((qv_cur.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
            dot1     = dp4a_i8(static_cast<int>((qv_cur.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
            dot1     = dp4a_i8(static_cast<int>((qv_cur.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
            dot1     = dp4a_i8(static_cast<int>((qv_cur.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);

            acc = fmaf(d * static_cast<float>(sc0) * x_d[blk0], static_cast<float>(dot0), acc);
            acc = fmaf(d * static_cast<float>(sc1) * x_d[blk1], static_cast<float>(dot1), acc);
            if (part == 0) {
                acc -= dmin * (static_cast<float>(m0) * x_s[blk0] + static_cast<float>(m1) * x_s[blk1]);
            }
            hdr_cur = hdr_nxt;
            qv_cur  = qv_nxt;
        }
    }
#else
    for (; sb < s_end; sb += 4) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 144u;
        // 144 bytes is 16-byte aligned: load d, dmin, and all 12 scale bytes in ONE LDG.E.128!
        const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
        const float2 d2   = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
        const float  d    = d2.x;
        const float  dmin = d2.y;

        uint8_t sc0, m0, sc1, m1;
        unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);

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
#endif
    return warp_reduce_sum(acc);
}

// Coalesced 32-lane/super-block Q6_K dot product (128B contiguous ql + 64B contiguous qh + __vsub4!)
// Supports both single-warp (sb_step=1) and cooperative multi-warp (sb_beg=wid, sb_step=4 -> 253 GB/s!)
__device__ __forceinline__ float dot_row_q6_k_q8_1(const uint8_t* __restrict__ w_raw,
                                                   int row,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   int in_dim,
                                                   int lane,
                                                   int sb_beg = 0,
                                                   int sb_end = -1,
                                                   int sb_step = 1) {
    const int n_sblocks = in_dim >> 8;
    const int s_end     = (sb_end < 0 || sb_end > n_sblocks) ? n_sblocks : sb_end;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 210u;

    const int n       = lane >> 4;                      // 0 or 1 (two 128-elem halves)
    const int l16     = lane & 15;                      // 0..15 (ql offset = n*64 + l16*4)
    const int half64  = l16 >> 3;                       // 0 or 1
    const int seg8    = l16 & 7;                        // 0..7
    const int qh_off  = 128 + n * 32 + seg8 * 4;        // 64B contiguous across warp
    const int qh_sh   = half64 << 1;                    // 0 or 2
    const int sc_off  = 192 + n * 8 + (l16 >> 2);       // 0..3 or 8..11 (+4 for hi)
    const int blk_off = n * 4 + half64;                 // 0,1 or 4,5 (+2 for hi)
    const int x_sub   = seg8 << 2;                      // 0, 4, ..., 28

    float acc = 0.0f;
    for (int sb = sb_beg; sb < s_end; sb += sb_step) {
        const uint8_t*  bp   = row_ptr + static_cast<size_t>(sb) * 210u;
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(bp + lane * 4);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(bp + qh_off);
        const uint32_t  ql   = static_cast<uint32_t>(__ldg(&ql16[0])) | (static_cast<uint32_t>(__ldg(&ql16[1])) << 16);
        const uint32_t  qh   = static_cast<uint32_t>(__ldg(&qh16[0])) | (static_cast<uint32_t>(__ldg(&qh16[1])) << 16);
        const uint16_t  db   = __ldg(reinterpret_cast<const uint16_t*>(bp + 208));
        const int8_t    sc0  = __ldg(reinterpret_cast<const int8_t*>(bp + sc_off));
        const int8_t    sc1  = __ldg(reinterpret_cast<const int8_t*>(bp + sc_off + 4));

        const uint32_t qh0 = ((qh >> qh_sh) << 4) & 0x30303030u;
        const uint32_t qh1 =  (qh >> qh_sh)       & 0x30303030u;
        const int q0 = static_cast<int>(__vsub4((ql & 0x0F0F0F0Fu) | qh0, 0x20202020u));
        const int q1 = static_cast<int>(__vsub4(((ql >> 4) & 0x0F0F0F0Fu) | qh1, 0x20202020u));

        const int blk0 = sb * 8 + blk_off;
        const int blk1 = blk0 + 2;
        const int x0   = *reinterpret_cast<const int*>(x_qs + (blk0 << 5) + x_sub);
        const int x1   = *reinterpret_cast<const int*>(x_qs + (blk1 << 5) + x_sub);

        const float d = __half2float(*reinterpret_cast<const half*>(&db));
        acc = fmaf(d,
                   static_cast<float>(sc0) * x_d[blk0] * static_cast<float>(dp4a_i8(q0, x0, 0))
                 + static_cast<float>(sc1) * x_d[blk1] * static_cast<float>(dp4a_i8(q1, x1, 0)),
                   acc);
    }
    return warp_reduce_sum(acc);
}

// Q8_0 GEMV with optional fused residual add (FusedLinearResidual) — blk32 full-block vectorized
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

    float acc = dot_row_q8_0_q8_1_blk32(w_qs, w_d, row, x_qs, x_d, in_dim, lane);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// 2-row-per-warp Q8_0 GEMV (shares x_qs/x_d loads in registers across 2 output rows for high-out_dim projections)
__global__ void gemv_q8_0_q8_1_nr2_kernel(const int8_t* __restrict__ w_qs,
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
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + wid) * 2;
    if (row0 >= out_dim) return;
    const int row1 = row0 + 1;
    const bool has_r1 = (row1 < out_dim);

    const int n_blocks = in_dim >> 5;
    const int4* w0_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row0) * static_cast<size_t>(in_dim));
    const half* w0_d  = w_d + static_cast<size_t>(row0) * static_cast<size_t>(n_blocks);
    const int4* w1_q4 = has_r1 ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row1) * static_cast<size_t>(in_dim)) : w0_q4;
    const half* w1_d  = has_r1 ? (w_d + static_cast<size_t>(row1) * static_cast<size_t>(n_blocks)) : w0_d;
    const int4* x_q4  = reinterpret_cast<const int4*>(x_qs);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const int   hb = blk << 1;
        const int4  x0 = x_q4[hb];
        const int4  x1 = x_q4[hb + 1];
        const float xd = x_d[blk];

        const int4 wa0 = w0_q4[hb];
        const int4 wa1 = w0_q4[hb + 1];
        int d0 = dp4a_i8(wa0.x, x0.x, 0);
        d0     = dp4a_i8(wa0.y, x0.y, d0);
        d0     = dp4a_i8(wa0.z, x0.z, d0);
        d0     = dp4a_i8(wa0.w, x0.w, d0);
        d0     = dp4a_i8(wa1.x, x1.x, d0);
        d0     = dp4a_i8(wa1.y, x1.y, d0);
        d0     = dp4a_i8(wa1.z, x1.z, d0);
        d0     = dp4a_i8(wa1.w, x1.w, d0);
        acc0 = fmaf(static_cast<float>(d0), __half2float(w0_d[blk]) * xd, acc0);

        if (has_r1) {
            const int4 wb0 = w1_q4[hb];
            const int4 wb1 = w1_q4[hb + 1];
            int d1 = dp4a_i8(wb0.x, x0.x, 0);
            d1     = dp4a_i8(wb0.y, x0.y, d1);
            d1     = dp4a_i8(wb0.z, x0.z, d1);
            d1     = dp4a_i8(wb0.w, x0.w, d1);
            d1     = dp4a_i8(wb1.x, x1.x, d1);
            d1     = dp4a_i8(wb1.y, x1.y, d1);
            d1     = dp4a_i8(wb1.z, x1.z, d1);
            d1     = dp4a_i8(wb1.w, x1.w, d1);
            acc1 = fmaf(static_cast<float>(d1), __half2float(w1_d[blk]) * xd, acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        if (bias) acc0 += bias[row0];
        if (residual) acc0 += residual[row0];
        y[row0] = acc0;
        if (has_r1) {
            if (bias) acc1 += bias[row1];
            if (residual) acc1 += residual[row1];
            y[row1] = acc1;
        }
    }
}

// Native Q5_0 -> Q8_1 dp4a Warp GEMV (22 bytes / 32 weights) with optional bias & residual epilogue
__global__ void gemv_q5_0_q8_1_kernel(const uint8_t* __restrict__ w_raw,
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

    float acc = dot_row_q5_0_q8_1(w_raw, row, x_qs, x_d, in_dim, lane);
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

    float acc = dot_row_q4_0_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Physical-Wall Native Q4_K -> Q8_1 dp4a Warp GEMV (16B-aligned uint4 header + uint4 qs loads!)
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

    float acc = dot_row_q4_k_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Physical-Wall Native Q6_K -> Q8_1 dp4a Warp GEMV (32-lane/sb coalesced loads + __vsub4)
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

    float acc = dot_row_q6_k_q8_1(w_raw, row, x_qs, x_d, in_dim, lane);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// 4-Warp-Per-Row Cooperative Q6_K -> Q8_1 dp4a GEMV (128 threads/row streaming 4 consecutive super-blocks = 840B/step!)
// Eliminates DRAM row-buffer thrashing across distant rows on large K (>= 2048) -> 249-253 GB/s (95% sustained GDDR6 peak!)
__global__ void gemv_q6_k_q8_1_mw4_kernel(const uint8_t* __restrict__ w_raw,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ residual,
                                          const int8_t* __restrict__ x_qs,
                                          const float* __restrict__ x_d,
                                          float* __restrict__ y,
                                          int out_dim,
                                          int in_dim) {
    const int row = blockIdx.x;
    if (row >= out_dim) return;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;

    float acc = dot_row_q6_k_q8_1(w_raw, row, x_qs, x_d, in_dim, lane, wid, -1, 4);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        if (bias) tot += bias[row];
        if (residual) tot += residual[row];
        y[row] = tot;
    }
}

// Row-chunked GPU dequant to FP16 for TensorCore Prefill (cublasGemmEx):
// 128-bit STG.128 for Q8_0 (8 elems/thread); 64-bit STG.64 for Q4_0/Q5_0 (4 threads/block = 8 elems/thread)!
__global__ void dequant_q8_0_soa_rows_to_f16_kernel(const int8_t* __restrict__ w_qs,
                                                    const half* __restrict__ w_d,
                                                    half* __restrict__ dst_f16,
                                                    int row_start,
                                                    int n_rows,
                                                    int in_dim) {
    const size_t total_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(in_dim);
    const size_t idx8        = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base        = idx8 * 8u;
    if (base >= total_elems) return;

    const size_t src_base = static_cast<size_t>(row_start) * static_cast<size_t>(in_dim) + base;
    if (base + 7u < total_elems) {
        const int2 q8 = reinterpret_cast<const int2*>(w_qs + src_base)[0];
        const char4 qa = *reinterpret_cast<const char4*>(&q8.x);
        const char4 qb = *reinterpret_cast<const char4*>(&q8.y);
        const float sc = __half2float(w_d[src_base >> 5]);
        const half2 h0 = __floats2half2_rn(static_cast<float>(qa.x) * sc, static_cast<float>(qa.y) * sc);
        const half2 h1 = __floats2half2_rn(static_cast<float>(qa.z) * sc, static_cast<float>(qa.w) * sc);
        const half2 h2 = __floats2half2_rn(static_cast<float>(qb.x) * sc, static_cast<float>(qb.y) * sc);
        const half2 h3 = __floats2half2_rn(static_cast<float>(qb.z) * sc, static_cast<float>(qb.w) * sc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
        reinterpret_cast<uint4*>(dst_f16)[idx8] = out;
    } else {
        for (size_t k = base; k < total_elems; ++k) {
            const size_t sk = static_cast<size_t>(row_start) * static_cast<size_t>(in_dim) + k;
            dst_f16[k] = __float2half(static_cast<float>(w_qs[sk]) * __half2float(w_d[sk >> 5]));
        }
    }
}

__global__ void dequant_q4_0_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_blocks = in_dim >> 5;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(n_blocks);
    // 4 threads per Q4_0 block (8 blocks/warp): each thread writes 2x uint2 (8 halfs = STG.64 coalesced!)
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t bid = tid >> 2;
    const int    j   = static_cast<int>(tid & 3u);
    if (bid >= total_blocks) return;
    const int r = static_cast<int>(bid / n_blocks);
    const int b = static_cast<int>(bid % n_blocks);
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(
        w_raw + (static_cast<size_t>(row_start + r) * n_blocks + b) * 18u);
    const uint16_t d_bits = bp16[0];
    const float    dw     = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const uint32_t q4     = static_cast<uint32_t>(bp16[1 + 2 * j]) |
                            (static_cast<uint32_t>(bp16[2 + 2 * j]) << 16);
    const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
    const half2 lo0 = __floats2half2_rn(dw * (static_cast<int>(b0 & 0xFu) - 8), dw * (static_cast<int>(b1 & 0xFu) - 8));
    const half2 lo1 = __floats2half2_rn(dw * (static_cast<int>(b2 & 0xFu) - 8), dw * (static_cast<int>(b3 & 0xFu) - 8));
    const half2 hi0 = __floats2half2_rn(dw * (static_cast<int>(b0 >> 4)   - 8), dw * (static_cast<int>(b1 >> 4)   - 8));
    const half2 hi1 = __floats2half2_rn(dw * (static_cast<int>(b2 >> 4)   - 8), dw * (static_cast<int>(b3 >> 4)   - 8));
    half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (b << 5));
    reinterpret_cast<uint2*>(out)[j]     = make_uint2(*reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
    reinterpret_cast<uint2*>(out)[j + 4] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
}

__global__ void dequant_q5_0_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_blocks = in_dim >> 5;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(n_blocks);
    // 4 threads per Q5_0 block (8 blocks/warp): 4x fewer header loads + 64-bit STG.64 coalesced writes!
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t bid = tid >> 2;
    const int    j   = static_cast<int>(tid & 3u);
    if (bid >= total_blocks) return;
    const int r = static_cast<int>(bid / n_blocks);
    const int b = static_cast<int>(bid % n_blocks);
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(
        w_raw + (static_cast<size_t>(row_start + r) * n_blocks + b) * 22u);
    const uint16_t d_bits = bp16[0];
    const float    dw     = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const uint32_t qh     = static_cast<uint32_t>(bp16[1]) | (static_cast<uint32_t>(bp16[2]) << 16);
    const uint32_t q4     = static_cast<uint32_t>(bp16[3 + 2 * j]) | (static_cast<uint32_t>(bp16[4 + 2 * j]) << 16);
    const int sh_lo = j * 4;
    const int sh_hi = 16 + j * 4;
    const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
    const int l0 = static_cast<int>((b0 & 0xFu) | (((qh >> (sh_lo + 0)) & 1u) << 4)) - 16;
    const int l1 = static_cast<int>((b1 & 0xFu) | (((qh >> (sh_lo + 1)) & 1u) << 4)) - 16;
    const int l2 = static_cast<int>((b2 & 0xFu) | (((qh >> (sh_lo + 2)) & 1u) << 4)) - 16;
    const int l3 = static_cast<int>((b3 & 0xFu) | (((qh >> (sh_lo + 3)) & 1u) << 4)) - 16;
    const int h0 = static_cast<int>((b0 >> 4)   | (((qh >> (sh_hi + 0)) & 1u) << 4)) - 16;
    const int h1 = static_cast<int>((b1 >> 4)   | (((qh >> (sh_hi + 1)) & 1u) << 4)) - 16;
    const int h2 = static_cast<int>((b2 >> 4)   | (((qh >> (sh_hi + 2)) & 1u) << 4)) - 16;
    const int h3 = static_cast<int>((b3 >> 4)   | (((qh >> (sh_hi + 3)) & 1u) << 4)) - 16;
    const half2 lo0 = __floats2half2_rn(dw * l0, dw * l1);
    const half2 lo1 = __floats2half2_rn(dw * l2, dw * l3);
    const half2 hi0 = __floats2half2_rn(dw * h0, dw * h1);
    const half2 hi1 = __floats2half2_rn(dw * h2, dw * h3);
    half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (b << 5));
    reinterpret_cast<uint2*>(out)[j]     = make_uint2(*reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
    reinterpret_cast<uint2*>(out)[j + 4] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
}

__global__ void dequant_q4_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_sblocks = in_dim >> 8;
    const size_t total_sb = static_cast<size_t>(n_rows) * static_cast<size_t>(n_sblocks);
    // 16 threads/super-block (2 super-blocks/warp): 128-bit LDG.128 header + 32-bit LDG qs + 64-bit STG.64 coalesced half4 stores!
    // Each thread handles 4 contiguous elements at a time per group -> 2x wider stores & 2x fewer header unpacks!
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t sbid = tid >> 4;
    const int    l16  = static_cast<int>(tid & 15u); // 0..15 -> g_pair = l16 >> 3 (0 or 1), seg4 = l16 & 7 (0..7 -> 4 bytes = 4 lo + 4 hi!)
    if (sbid >= total_sb) return;
    const int r  = static_cast<int>(sbid / n_sblocks);
    const int sb = static_cast<int>(sbid % n_sblocks);
    const uint8_t* bp = w_raw + (static_cast<size_t>(row_start + r) * n_sblocks + sb) * 144u;
    const uint4  hdr  = __ldg(reinterpret_cast<const uint4*>(bp));
    const float2 d2   = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
    const float  d    = d2.x;
    const float  dmin = d2.y;
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(bp + 16);
    uint2* out4 = reinterpret_cast<uint2*>(dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8)));
    const int g0   = (l16 >> 3) * 2; // 0 or 2
    const int seg4 = l16 & 7;        // 0..7 (8 threads x 4 halfs = 32 contiguous halfs = 64B coalesced STG.64!)
    #pragma unroll
    for (int dg = 0; dg < 2; ++dg) {
        const int g = g0 + dg;
        uint8_t sc0, m0, sc1, m1;
        unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
        const float d0 = d * sc0, min0 = dmin * m0;
        const float d1 = d * sc1, min1 = dmin * m1;
        const uint32_t q4 = __ldg(&qs32[g * 8 + seg4]);
        const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
        const half2 lo0 = __floats2half2_rn(fmaf(d0, static_cast<float>(b0 & 0xFu), -min0),
                                            fmaf(d0, static_cast<float>(b1 & 0xFu), -min0));
        const half2 lo1 = __floats2half2_rn(fmaf(d0, static_cast<float>(b2 & 0xFu), -min0),
                                            fmaf(d0, static_cast<float>(b3 & 0xFu), -min0));
        const half2 hi0 = __floats2half2_rn(fmaf(d1, static_cast<float>(b0 >> 4),   -min1),
                                            fmaf(d1, static_cast<float>(b1 >> 4),   -min1));
        const half2 hi1 = __floats2half2_rn(fmaf(d1, static_cast<float>(b2 >> 4),   -min1),
                                            fmaf(d1, static_cast<float>(b3 >> 4),   -min1));
        out4[(2 * g + 0) * 8 + seg4] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo0),
                                                  *reinterpret_cast<const uint32_t*>(&lo1));
        out4[(2 * g + 1) * 8 + seg4] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi0),
                                                  *reinterpret_cast<const uint32_t*>(&hi1));
    }
}

__global__ void dequant_q6_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_sblocks = in_dim >> 8;
    const size_t total_sb = static_cast<size_t>(n_rows) * static_cast<size_t>(n_sblocks);
    // 16 threads/super-block (2 super-blocks/warp): 16-bit aligned uint32 loads + 64-bit STG.64 coalesced half4 stores!
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t sbid = tid >> 4;
    const int    l16  = static_cast<int>(tid & 15u); // 0..15 -> n = l16 >> 3, seg4 = l16 & 7 (4 elems/thread -> 32 elems across 8 threads)
    if (sbid >= total_sb) return;
    const int r    = static_cast<int>(sbid / n_sblocks);
    const int sb   = static_cast<int>(sbid % n_sblocks);
    const int n    = l16 >> 3;
    const int seg4 = l16 & 7;
    const int is   = seg4 >> 2; // 0 for l=0..15, 1 for l=16..31
    const uint8_t*  bp   = w_raw + (static_cast<size_t>(row_start + r) * n_sblocks + sb) * 210u;
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(bp);
    const int ql0_i = (n * 64 + seg4 * 4) >> 1;
    const int qh_i  = (128 + n * 32 + seg4 * 4) >> 1;
    const uint32_t ql0 = static_cast<uint32_t>(__ldg(&bp16[ql0_i]))      | (static_cast<uint32_t>(__ldg(&bp16[ql0_i + 1]))  << 16);
    const uint32_t ql1 = static_cast<uint32_t>(__ldg(&bp16[ql0_i + 16])) | (static_cast<uint32_t>(__ldg(&bp16[ql0_i + 17])) << 16);
    const uint32_t qh  = static_cast<uint32_t>(__ldg(&bp16[qh_i]))       | (static_cast<uint32_t>(__ldg(&bp16[qh_i + 1]))   << 16);
    const uint16_t d_bits = __ldg(&bp16[104]);
    const float    d      = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const int8_t*  sc_p   = reinterpret_cast<const int8_t*>(bp + 192) + n * 8;
    const float ds0 = d * static_cast<float>(sc_p[is + 0]);
    const float ds2 = d * static_cast<float>(sc_p[is + 2]);
    const float ds4 = d * static_cast<float>(sc_p[is + 4]);
    const float ds6 = d * static_cast<float>(sc_p[is + 6]);

    uint2* out4 = reinterpret_cast<uint2*>(dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8) + n * 128));
    auto pack4 = [](uint32_t u, float ds) -> uint2 {
        const int q0 = static_cast<int>(u & 0xFFu) - 32;
        const int q1 = static_cast<int>((u >> 8) & 0xFFu) - 32;
        const int q2 = static_cast<int>((u >> 16) & 0xFFu) - 32;
        const int q3 = static_cast<int>((u >> 24) & 0xFFu) - 32;
        const half2 h0 = __floats2half2_rn(ds * q0, ds * q1);
        const half2 h1 = __floats2half2_rn(ds * q2, ds * q3);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    };
    out4[0 * 8 + seg4] = pack4((ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4),        ds0);
    out4[1 * 8 + seg4] = pack4((ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4), ds2);
    out4[2 * 8 + seg4] = pack4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4), ds4);
    out4[3 * 8 + seg4] = pack4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4), ds6);
}

// Quantized Embedding Lookup (Q4_0 / Q5_0 / Q4_K / Q6_K)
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

__global__ void embedding_q5_0_kernel(const uint8_t* __restrict__ w_raw,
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
    const uint8_t*  bp   = w_raw + (static_cast<size_t>(tok) * n_blocks + b) * 22u;
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(bp);
    const uint16_t  d_bits = bp16[0];
    const float     dw   = __half2float(*reinterpret_cast<const half*>(&d_bits));
    const uint32_t  qh   = static_cast<uint32_t>(bp16[1]) | (static_cast<uint32_t>(bp16[2]) << 16);
    const int       j    = l & 15;
    const uint8_t   byte = bp[6 + j];
    const int q = (l < 16)
        ? static_cast<int>((byte & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16
        : static_cast<int>((byte >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
    out[static_cast<size_t>(t) * D + c] = dw * static_cast<float>(q);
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
    float acc_reg[16]; // up to 512 head_dim (16 per lane)
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc_reg[r] = 0.0f;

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
    __shared__ float sm_o[8 * 512];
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

// Fast vectorized low-SMEM Split-K GQA Decode Part kernel (HEAD_DIM = 64 / 128 / 256)
template <int HEAD_DIM>
__global__ void gqa_attention_decode_splitk_part_fast_f16_kernel(
    const float* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_acc,
    int n_head,
    int n_head_kv,
    int n_past,
    const int* __restrict__ d_pos,
    float scale,
    int ring_len,
    int split_k) {
    constexpr int HALF2_D = HEAD_DIM >> 1;
    constexpr int N_PAIR  = HALF2_D / 32;
    const int h  = blockIdx.x;
    const int sk = blockIdx.y;
    if (h >= n_head || sk >= split_k) return;

    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    const int raw_len = (d_pos ? *d_pos : n_past) + 1;
    const int kv_len  = (ring_len > 0 && raw_len > ring_len) ? ring_len : raw_len;
    const int chunk   = (kv_len + split_k - 1) / split_k;
    const int t_beg   = sk * chunk;
    const int t_end   = min(kv_len, t_beg + chunk);

    if (t_beg >= t_end) {
        if (threadIdx.x == 0) {
            part_m[h * split_k + sk] = -FLT_MAX;
            part_l[h * split_k + sk] = 0.0f;
        }
        return;
    }

    const int kv_h   = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * HEAD_DIM;
    const float2* q2_ptr = reinterpret_cast<const float2*>(q + h * HEAD_DIM);
    float2 q_reg[N_PAIR];
    float2 o_reg[N_PAIR];
    #pragma unroll
    for (int e = 0; e < N_PAIR; ++e) {
        const float2 qv = q2_ptr[lane + e * 32];
        q_reg[e] = make_float2(qv.x * scale, qv.y * scale);
        o_reg[e] = make_float2(0.0f, 0.0f);
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    for (int t = t_beg + wid; t < t_end; t += n_warps) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
        const half2* kt2 = reinterpret_cast<const half2*>(k_cache + base);
        const half2* vt2 = reinterpret_cast<const half2*>(v_cache + base);

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const float2 kf = __half22float2(kt2[lane + e * 32]);
            dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float prob  = __expf(dot - m_new);
        l_w = fmaf(l_w, alpha, prob);

        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const float2 vf = __half22float2(vt2[lane + e * 32]);
            o_reg[e].x = fmaf(prob, vf.x, o_reg[e].x * alpha);
            o_reg[e].y = fmaf(prob, vf.y, o_reg[e].y * alpha);
        }
        m_w = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][HEAD_DIM];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < N_PAIR; ++e) {
        const int p = lane + e * 32;
        sm_o[wid][(p << 1) + 0] = o_reg[e].x;
        sm_o[wid][(p << 1) + 1] = o_reg[e].y;
    }
    __syncthreads();

    if (wid == 0) {
        float m_tot = -FLT_MAX;
        for (int w = 0; w < n_warps; ++w) {
            if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
        }
        float l_tot = 0.0f;
        float w_fac[8];
        for (int w = 0; w < n_warps; ++w) {
            w_fac[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - m_tot) : 0.0f;
            l_tot += sm_l[w] * w_fac[w];
        }
        if (lane == 0) {
            part_m[h * split_k + sk] = m_tot;
            part_l[h * split_k + sk] = l_tot;
        }
        float2* dst2 = reinterpret_cast<float2*>(part_acc + (static_cast<size_t>(h) * split_k + sk) * HEAD_DIM);
        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const int p = lane + e * 32;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                acc0 = fmaf(sm_o[w][(p << 1) + 0], w_fac[w], acc0);
                acc1 = fmaf(sm_o[w][(p << 1) + 1], w_fac[w], acc1);
            }
            dst2[p] = make_float2(acc0, acc1);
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
    int split_k,
    int8_t* __restrict__ out_q8_qs = nullptr,
    float* __restrict__ out_q8_d   = nullptr,
    float* __restrict__ out_q8_s   = nullptr) {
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
        o_sum += part_acc[(static_cast<size_t>(h) * split_k + sk) * head_dim + d] * w;
    }
    const float val = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const int gidx = h * head_dim + d;
    out[gidx] = val;

    // Optional fused Q8_1 quantization (when head_dim % 32 == 0, every warp owns 1 exact 32-elem Q8_1 block!)
    if (out_q8_qs && (head_dim & 31) == 0) {
        const int lane = d & 31;
        const int blk  = gidx >> 5;
        const float amax = warp_allreduce_max(fabsf(val));
        const float sc   = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int   qi   = __float2int_rn(val * id);
        out_q8_qs[gidx] = static_cast<int8_t>(qi);
        if (out_q8_s) {
            const float bsum = warp_reduce_sum(static_cast<float>(qi) * sc);
            if (lane == 0) out_q8_s[blk] = bsum;
        }
        if (lane == 0) out_q8_d[blk] = sc;
    }
}

// ============================================================================
// 12. Universal Fused Quantized Decode Kernels:
//     - FusedGateUp (SwiGLU & GeGLU in registers across Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K)
//     - FusedQKV (Homogeneous & Mixed-Quant across Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K)
//     - Universal FusedOutputHeadArgmax (LM-Head + optional Scale + optional Softcap + Stage-1 Argmax)
//     - SM-Aware Deterministic Split-K GEMV for skinny projections (out_dim < 2 * SM)
// ============================================================================
__device__ __forceinline__ float dispatch_dot_row_quant(int qtype,
                                                        const int8_t* w_qs,
                                                        const half* w_d,
                                                        const uint8_t* w_raw,
                                                        int row,
                                                        const int8_t* x_qs,
                                                        const float* x_d,
                                                        const float* x_s,
                                                        int in_dim,
                                                        int lane) {
    switch (qtype) {
        case QK_Q8_0: return dot_row_q8_0_q8_1_blk32(w_qs, w_d, row, x_qs, x_d, in_dim, lane);
        case QK_Q4_0: return dot_row_q4_0_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
        case QK_Q5_0: return dot_row_q5_0_q8_1(w_raw, row, x_qs, x_d, in_dim, lane);
        case QK_Q4_K: return dot_row_q4_k_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
        case QK_Q6_K: return dot_row_q6_k_q8_1(w_raw, row, x_qs, x_d, in_dim, lane);
        default:      return 0.0f;
    }
}

template <int QTYPE, bool IS_GEGLU>
__global__ void fused_gate_up_quant_q8_1_kernel(const uint8_t* __restrict__ wg_raw,
                                                const float* __restrict__ bg,
                                                const uint8_t* __restrict__ wu_raw,
                                                const float* __restrict__ bu,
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

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if constexpr (QTYPE == QK_Q5_0) {
        const int n_blocks = in_dim >> 5;
        const uint8_t* rg = wg_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 22u;
        const uint8_t* ru = wu_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 22u;
        for (int b = lane; b < n_blocks; b += 32) {
            const float xd = x_d[b];
            const int4* x4 = reinterpret_cast<const int4*>(x_qs + (b << 5));
            const int4 v0 = x4[0], v1 = x4[1];

            float dw;
            uint32_t inv_qh, q0, q1, q2, q3;
            load_q5_0_blk(rg + static_cast<size_t>(b) * 22u, dw, inv_qh, q0, q1, q2, q3);
            int dg = 0;
            dg = dp4a_i8(static_cast<int>((q0 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 0)), v0.x, dg);
            dg = dp4a_i8(static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 16)), v1.x, dg);
            dg = dp4a_i8(static_cast<int>((q1 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 4)), v0.y, dg);
            dg = dp4a_i8(static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 20)), v1.y, dg);
            dg = dp4a_i8(static_cast<int>((q2 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 8)), v0.z, dg);
            dg = dp4a_i8(static_cast<int>(((q2 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 24)), v1.z, dg);
            dg = dp4a_i8(static_cast<int>((q3 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 12)), v0.w, dg);
            dg = dp4a_i8(static_cast<int>(((q3 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 28)), v1.w, dg);
            acc_g = fmaf(dw * xd, static_cast<float>(dg), acc_g);

            load_q5_0_blk(ru + static_cast<size_t>(b) * 22u, dw, inv_qh, q0, q1, q2, q3);
            int du = 0;
            du = dp4a_i8(static_cast<int>((q0 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 0)), v0.x, du);
            du = dp4a_i8(static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 16)), v1.x, du);
            du = dp4a_i8(static_cast<int>((q1 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 4)), v0.y, du);
            du = dp4a_i8(static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 20)), v1.y, du);
            du = dp4a_i8(static_cast<int>((q2 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 8)), v0.z, du);
            du = dp4a_i8(static_cast<int>(((q2 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 24)), v1.z, du);
            du = dp4a_i8(static_cast<int>((q3 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 12)), v0.w, du);
            du = dp4a_i8(static_cast<int>(((q3 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 28)), v1.w, du);
            acc_u = fmaf(dw * xd, static_cast<float>(du), acc_u);
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    } else if constexpr (QTYPE == QK_Q4_0) {
        const int n_blocks = in_dim >> 5;
        const uint8_t* rg = wg_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 18u;
        const uint8_t* ru = wu_raw + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 18u;
        for (int b = lane; b < n_blocks; b += 32) {
            const float xd = x_d[b];
            const float xs = 8.0f * x_s[b];
            const int* x_i32 = reinterpret_cast<const int*>(x_qs + (b << 5));
            const uint16_t* bg16 = reinterpret_cast<const uint16_t*>(rg + static_cast<size_t>(b) * 18u);
            const uint16_t* bu16 = reinterpret_cast<const uint16_t*>(ru + static_cast<size_t>(b) * 18u);
            const uint16_t dg_b = bg16[0], du_b = bu16[0];
            const float dwg = __half2float(*reinterpret_cast<const half*>(&dg_b));
            const float dwu = __half2float(*reinterpret_cast<const half*>(&du_b));
            int dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int xl = x_i32[j], xh = x_i32[j + 4];
                const uint32_t qg = static_cast<uint32_t>(bg16[1 + 2 * j]) | (static_cast<uint32_t>(bg16[2 + 2 * j]) << 16);
                const uint32_t qu = static_cast<uint32_t>(bu16[1 + 2 * j]) | (static_cast<uint32_t>(bu16[2 + 2 * j]) << 16);
                dg = dp4a_i8(static_cast<int>(qg & 0x0F0F0F0Fu), xl, dg);
                dg = dp4a_i8(static_cast<int>((qg >> 4) & 0x0F0F0F0Fu), xh, dg);
                du = dp4a_i8(static_cast<int>(qu & 0x0F0F0F0Fu), xl, du);
                du = dp4a_i8(static_cast<int>((qu >> 4) & 0x0F0F0F0Fu), xh, du);
            }
            acc_g = fmaf(dwg, static_cast<float>(dg) * xd - xs, acc_g);
            acc_u = fmaf(dwu, static_cast<float>(du) * xd - xs, acc_u);
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    } else if constexpr (QTYPE == QK_Q4_K) {
        const int n_sblocks = in_dim >> 8;
        const uint8_t* rg = wg_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;
        const uint8_t* ru = wu_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;
        const int sb_off = lane >> 3, tid_in_sb = lane & 7, g = tid_in_sb >> 1, part = tid_in_sb & 1;
        // Gate + Up already issues 4 independent LDG.128 per warp; avoid 8-uint4 double-prefetch register bloat (80 -> ~48 regs!)
        for (int sb = sb_off; sb < n_sblocks; sb += 4) {
            const uint8_t* bpg = rg + static_cast<size_t>(sb) * 144u;
            const uint8_t* bpu = ru + static_cast<size_t>(sb) * 144u;
            const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(bpg));
            const uint4 qvg  = __ldg(reinterpret_cast<const uint4*>(bpg + 16 + g * 32 + part * 16));
            const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(bpu));
            const uint4 qvu  = __ldg(reinterpret_cast<const uint4*>(bpu + 16 + g * 32 + part * 16));
            const int blk0 = sb * 8 + 2 * g + 0;
            const int blk1 = sb * 8 + 2 * g + 1;
            const int4 xv0 = *reinterpret_cast<const int4*>(x_qs + (blk0 << 5) + part * 16);
            const int4 xv1 = *reinterpret_cast<const int4*>(x_qs + (blk1 << 5) + part * 16);
            const float xd0 = x_d[blk0], xd1 = x_d[blk1];
            const float xs0 = (part == 0) ? x_s[blk0] : 0.0f;
            const float xs1 = (part == 0) ? x_s[blk1] : 0.0f;
            {
                const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&hdrg.x));
                uint8_t sc0, m0, sc1, m1;
                unpack_scale_min_k4_hdr(g, hdrg.y, hdrg.z, hdrg.w, sc0, m0, sc1, m1);
                int dot0 = dp4a_i8(static_cast<int>(qvg.x & 0x0F0F0F0Fu), xv0.x, 0);
                dot0 = dp4a_i8(static_cast<int>(qvg.y & 0x0F0F0F0Fu), xv0.y, dot0);
                dot0 = dp4a_i8(static_cast<int>(qvg.z & 0x0F0F0F0Fu), xv0.z, dot0);
                dot0 = dp4a_i8(static_cast<int>(qvg.w & 0x0F0F0F0Fu), xv0.w, dot0);
                int dot1 = dp4a_i8(static_cast<int>((qvg.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
                dot1 = dp4a_i8(static_cast<int>((qvg.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
                dot1 = dp4a_i8(static_cast<int>((qvg.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
                dot1 = dp4a_i8(static_cast<int>((qvg.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);
                acc_g = fmaf(d2.x * static_cast<float>(sc0) * xd0, static_cast<float>(dot0), acc_g);
                acc_g = fmaf(d2.x * static_cast<float>(sc1) * xd1, static_cast<float>(dot1), acc_g);
                if (part == 0) acc_g -= d2.y * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
            }
            {
                const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&hdru.x));
                uint8_t sc0, m0, sc1, m1;
                unpack_scale_min_k4_hdr(g, hdru.y, hdru.z, hdru.w, sc0, m0, sc1, m1);
                int dot0 = dp4a_i8(static_cast<int>(qvu.x & 0x0F0F0F0Fu), xv0.x, 0);
                dot0 = dp4a_i8(static_cast<int>(qvu.y & 0x0F0F0F0Fu), xv0.y, dot0);
                dot0 = dp4a_i8(static_cast<int>(qvu.z & 0x0F0F0F0Fu), xv0.z, dot0);
                dot0 = dp4a_i8(static_cast<int>(qvu.w & 0x0F0F0F0Fu), xv0.w, dot0);
                int dot1 = dp4a_i8(static_cast<int>((qvu.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
                dot1 = dp4a_i8(static_cast<int>((qvu.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
                dot1 = dp4a_i8(static_cast<int>((qvu.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
                dot1 = dp4a_i8(static_cast<int>((qvu.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);
                acc_u = fmaf(d2.x * static_cast<float>(sc0) * xd0, static_cast<float>(dot0), acc_u);
                acc_u = fmaf(d2.x * static_cast<float>(sc1) * xd1, static_cast<float>(dot1), acc_u);
                if (part == 0) acc_u -= d2.y * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
            }
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
    } else if constexpr (QTYPE == QK_Q6_K) {
        acc_g = dot_row_q6_k_q8_1(wg_raw, row, x_qs, x_d, in_dim, lane);
        acc_u = dot_row_q6_k_q8_1(wu_raw, row, x_qs, x_d, in_dim, lane);
    }

    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? gelu_tanh_approx(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

// 4-Warp-Per-Row Cooperative Fused Gate + Up + SwiGLU/GeGLU Q4_K Decode GEMV (128 threads/row -> 255+ GB/s on GDDR6!)
// Streams 16 consecutive Q4_K super-blocks (2,304 B) per row step, eliminating DRAM row-buffer thrashing on K >= 4096.
template <bool IS_GEGLU>
__global__ void fused_gate_up_q4_k_q8_1_mw4_kernel(const uint8_t* __restrict__ wg_raw,
                                                   const float* __restrict__ bg,
                                                   const uint8_t* __restrict__ wu_raw,
                                                   const float* __restrict__ bu,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   const float* __restrict__ x_s,
                                                   float* __restrict__ y,
                                                   int out_dim,
                                                   int in_dim) {
    const int row = blockIdx.x;
    if (row >= out_dim) return;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int n_sblocks = in_dim >> 8;
    const uint8_t* rg = wg_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;
    const uint8_t* ru = wu_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;

    const int sb_off    = lane >> 3;
    const int tid_in_sb = lane & 7;
    const int g         = tid_in_sb >> 1;
    const int part      = tid_in_sb & 1;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int sb = wid * 4 + sb_off; sb < n_sblocks; sb += 16) {
        const uint8_t* bpg = rg + static_cast<size_t>(sb) * 144u;
        const uint8_t* bpu = ru + static_cast<size_t>(sb) * 144u;
        const uint4 hdrg = __ldg(reinterpret_cast<const uint4*>(bpg));
        const uint4 qvg  = __ldg(reinterpret_cast<const uint4*>(bpg + 16 + g * 32 + part * 16));
        const uint4 hdru = __ldg(reinterpret_cast<const uint4*>(bpu));
        const uint4 qvu  = __ldg(reinterpret_cast<const uint4*>(bpu + 16 + g * 32 + part * 16));
        const int blk0 = sb * 8 + 2 * g + 0;
        const int blk1 = sb * 8 + 2 * g + 1;
        const int4 xv0 = *reinterpret_cast<const int4*>(x_qs + (blk0 << 5) + part * 16);
        const int4 xv1 = *reinterpret_cast<const int4*>(x_qs + (blk1 << 5) + part * 16);
        const float xd0 = x_d[blk0], xd1 = x_d[blk1];
        const float xs0 = (part == 0) ? x_s[blk0] : 0.0f;
        const float xs1 = (part == 0) ? x_s[blk1] : 0.0f;
        {
            const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&hdrg.x));
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4_hdr(g, hdrg.y, hdrg.z, hdrg.w, sc0, m0, sc1, m1);
            int d0 = dp4a_i8(static_cast<int>(qvg.x & 0x0F0F0F0Fu), xv0.x, 0);
            d0 = dp4a_i8(static_cast<int>(qvg.y & 0x0F0F0F0Fu), xv0.y, d0);
            d0 = dp4a_i8(static_cast<int>(qvg.z & 0x0F0F0F0Fu), xv0.z, d0);
            d0 = dp4a_i8(static_cast<int>(qvg.w & 0x0F0F0F0Fu), xv0.w, d0);
            int d1 = dp4a_i8(static_cast<int>((qvg.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
            d1 = dp4a_i8(static_cast<int>((qvg.y >> 4) & 0x0F0F0F0Fu), xv1.y, d1);
            d1 = dp4a_i8(static_cast<int>((qvg.z >> 4) & 0x0F0F0F0Fu), xv1.z, d1);
            d1 = dp4a_i8(static_cast<int>((qvg.w >> 4) & 0x0F0F0F0Fu), xv1.w, d1);
            acc_g = fmaf(d2.x * static_cast<float>(sc0) * xd0, static_cast<float>(d0), acc_g);
            acc_g = fmaf(d2.x * static_cast<float>(sc1) * xd1, static_cast<float>(d1), acc_g);
            if (part == 0) acc_g -= d2.y * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
        }
        {
            const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&hdru.x));
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4_hdr(g, hdru.y, hdru.z, hdru.w, sc0, m0, sc1, m1);
            int d0 = dp4a_i8(static_cast<int>(qvu.x & 0x0F0F0F0Fu), xv0.x, 0);
            d0 = dp4a_i8(static_cast<int>(qvu.y & 0x0F0F0F0Fu), xv0.y, d0);
            d0 = dp4a_i8(static_cast<int>(qvu.z & 0x0F0F0F0Fu), xv0.z, d0);
            d0 = dp4a_i8(static_cast<int>(qvu.w & 0x0F0F0F0Fu), xv0.w, d0);
            int d1 = dp4a_i8(static_cast<int>((qvu.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
            d1 = dp4a_i8(static_cast<int>((qvu.y >> 4) & 0x0F0F0F0Fu), xv1.y, d1);
            d1 = dp4a_i8(static_cast<int>((qvu.z >> 4) & 0x0F0F0F0Fu), xv1.z, d1);
            d1 = dp4a_i8(static_cast<int>((qvu.w >> 4) & 0x0F0F0F0Fu), xv1.w, d1);
            acc_u = fmaf(d2.x * static_cast<float>(sc0) * xd0, static_cast<float>(d0), acc_u);
            acc_u = fmaf(d2.x * static_cast<float>(sc1) * xd1, static_cast<float>(d1), acc_u);
            if (part == 0) acc_u -= d2.y * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    __shared__ float sg[4], su[4];
    if (lane == 0) { sg[wid] = acc_g; su[wid] = acc_u; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tg = sg[0] + sg[1] + sg[2] + sg[3];
        float tu = su[0] + su[1] + su[2] + su[3];
        if (bg) tg += bg[row];
        if (bu) tu += bu[row];
        const float act = IS_GEGLU ? gelu_tanh_approx(tg) : (tg / (1.0f + __expf(-tg)));
        y[row] = act * tu;
    }
}

template <bool IS_GEGLU>
__global__ void fused_gate_up_mixed_quant_q8_1_kernel(int g_type, const int8_t* wg_qs, const half* wg_d, const uint8_t* wg_raw, const float* bg,
                                                      int u_type, const int8_t* wu_qs, const half* wu_d, const uint8_t* wu_raw, const float* bu,
                                                      const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
                                                      float* __restrict__ y, int out_dim, int in_dim) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= out_dim) return;

    float acc_g = dispatch_dot_row_quant(g_type, wg_qs, wg_d, wg_raw, row, x_qs, x_d, x_s, in_dim, lane);
    float acc_u = dispatch_dot_row_quant(u_type, wu_qs, wu_d, wu_raw, row, x_qs, x_d, x_s, in_dim, lane);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? gelu_tanh_approx(acc_g) : (acc_g / (1.0f + expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

template <int QTYPE>
__global__ void fused_qkv_homog_quant_q8_1_kernel(const uint8_t* __restrict__ wq_raw, const float* __restrict__ bq, int q_out,
                                                  const uint8_t* __restrict__ wk_raw, const float* __restrict__ bk, int k_out,
                                                  const uint8_t* __restrict__ wv_raw, const float* __restrict__ bv, int v_out,
                                                  const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
                                                  float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
                                                  int in_dim) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int total = q_out + k_out + v_out;
    if (g_row >= total) return;

    const uint8_t* w_raw = nullptr;
    const float*   bias  = nullptr;
    float*         out   = nullptr;
    int            row   = 0;
    if (g_row < q_out) {
        w_raw = wq_raw; bias = bq; out = yq; row = g_row;
    } else if (g_row < q_out + k_out) {
        w_raw = wk_raw; bias = bk; out = yk; row = g_row - q_out;
    } else {
        w_raw = wv_raw; bias = bv; out = yv; row = g_row - q_out - k_out;
    }

    float acc = 0.0f;
    if constexpr (QTYPE == QK_Q4_0)      acc = dot_row_q4_0_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
    else if constexpr (QTYPE == QK_Q5_0) acc = dot_row_q5_0_q8_1(w_raw, row, x_qs, x_d, in_dim, lane);
    else if constexpr (QTYPE == QK_Q4_K) acc = dot_row_q4_k_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
    else if constexpr (QTYPE == QK_Q6_K) acc = dot_row_q6_k_q8_1(w_raw, row, x_qs, x_d, in_dim, lane);

    if (lane == 0) {
        out[row] = bias ? (acc + bias[row]) : acc;
    }
}

// Universal Heterogeneous FusedQKV: each warp owns one row of Q, K, or V (0 warp divergence!)
__global__ void fused_qkv_mixed_quant_q8_1_kernel(
    int qt, const int8_t* wq_qs, const half* wq_d, const uint8_t* wq_raw, const float* bq, int q_out,
    int kt, const int8_t* wk_qs, const half* wk_d, const uint8_t* wk_raw, const float* bk, int k_out,
    int vt, const int8_t* wv_qs, const half* wv_d, const uint8_t* wv_raw, const float* bv, int v_out,
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d, const float* __restrict__ x_s,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int total = q_out + k_out + v_out;
    if (g_row >= total) return;

    int            qtype = 0;
    const int8_t*  w_qs  = nullptr;
    const half*    w_d   = nullptr;
    const uint8_t* w_raw = nullptr;
    const float*   bias  = nullptr;
    float*         out   = nullptr;
    int            row   = 0;

    if (g_row < q_out) {
        qtype = qt; w_qs = wq_qs; w_d = wq_d; w_raw = wq_raw; bias = bq; out = yq; row = g_row;
    } else if (g_row < q_out + k_out) {
        qtype = kt; w_qs = wk_qs; w_d = wk_d; w_raw = wk_raw; bias = bk; out = yk; row = g_row - q_out;
    } else {
        qtype = vt; w_qs = wv_qs; w_d = wv_d; w_raw = wv_raw; bias = bv; out = yv; row = g_row - q_out - k_out;
    }

    float acc = dispatch_dot_row_quant(qtype, w_qs, w_d, w_raw, row, x_qs, x_d, x_s, in_dim, lane);
    if (lane == 0) {
        out[row] = bias ? (acc + bias[row]) : acc;
    }
}

// Universal FusedOutputHeadArgmax: LM-Head GEMV + optional Scale + optional Softcap + Stage-1 Block Argmax
// Eliminates global logits DRAM write + softcap read/write + argmax_stage1 read (1.2-4.2 MB/tok!)
__device__ __forceinline__ float apply_logit_epilogue(float v, float scale_val, float softcap) {
    v *= scale_val;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    return v;
}

template <int QTYPE>
__global__ void gemv_quant_argmax_stage1_kernel(const int8_t* __restrict__ w_qs,
                                                const half* __restrict__ w_d,
                                                const uint8_t* __restrict__ w_raw,
                                                const float* __restrict__ bias,
                                                const int8_t* __restrict__ x_qs,
                                                const float* __restrict__ x_d,
                                                const float* __restrict__ x_s,
                                                int out_dim,
                                                int in_dim,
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
        if (x_s && (QTYPE == QK_Q4_0 || QTYPE == QK_Q4_K)) {
            for (int i = threadIdx.x; i < n_blk; i += blockDim.x) sm_xs[i] = x_s[i];
            xs_use = sm_xs;
        }
        __syncthreads();
        xq_use = reinterpret_cast<const int8_t*>(sm_xq);
        xd_use = sm_xd;
    }

    const int n_warps = blockDim.x >> 5;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int stride  = gridDim.x * n_warps;
    const float sc    = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    // Strict monotonicity: for sc > 0 and softcap >= 0, softcap*tanh(v*sc/softcap) preserves argmax order!
    // Hoisting epilogue out of the 150K-262K row loop eliminates 262K tanhf calls per token!
    const bool monotonic_hoist = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;

    // NR1 blk32 grid-stride loop + SMEM-cached X: saturates T4 GDDR6 at 263-275 GB/s (95-99% of raw hardware read BW!)
    for (int row = blockIdx.x * n_warps + wid; row < out_dim; row += stride) {
        float acc = 0.0f;
        if constexpr (QTYPE == QK_Q8_0)      acc = dot_row_q8_0_q8_1_blk32(w_qs, w_d, row, xq_use, xd_use, in_dim, lane);
        else if constexpr (QTYPE == QK_Q4_0) acc = dot_row_q4_0_q8_1(w_raw, row, xq_use, xd_use, xs_use, in_dim, lane);
        else if constexpr (QTYPE == QK_Q5_0) acc = dot_row_q5_0_q8_1(w_raw, row, xq_use, xd_use, in_dim, lane);
        else if constexpr (QTYPE == QK_Q4_K) acc = dot_row_q4_k_q8_1(w_raw, row, xq_use, xd_use, xs_use, in_dim, lane);
        else if constexpr (QTYPE == QK_Q6_K) acc = dot_row_q6_k_q8_1(w_raw, row, xq_use, xd_use, in_dim, lane);
        if (lane == 0) {
            if (bias) acc += bias[row];
            if (!monotonic_hoist) acc = apply_logit_epilogue(acc, sc, softcap);
            if (acc > best_v || (acc == best_v && row < best_i)) {
                best_v = acc;
                best_i = row;
            }
        }
    }

    __shared__ float   sw_v[16];
    __shared__ int32_t sw_i[16];
    if (lane == 0) {
        sw_v[wid] = (monotonic_hoist && best_v > -FLT_MAX) ? apply_logit_epilogue(best_v, sc, softcap) : best_v;
        sw_i[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float   bv = -FLT_MAX;
        int32_t bi = 0;
        for (int w = 0; w < n_warps; ++w) {
            const float   v = sw_v[w];
            const int32_t idx = sw_i[w];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

// 4-Warp-Per-Row Cooperative Q6_K Fused Output-Head + Argmax Stage-1 (streams 840B contiguous/row -> 253+ GB/s on 150K-262K vocab!)
__global__ void gemv_q6_k_argmax_stage1_mw4_kernel(const uint8_t* __restrict__ w_raw,
                                                   const float* __restrict__ bias,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   int out_dim,
                                                   int in_dim,
                                                   const float* __restrict__ w_scale_ptr,
                                                   float scale_factor,
                                                   float softcap,
                                                   float* __restrict__ block_vals,
                                                   int32_t* __restrict__ block_idxs,
                                                   bool use_smem_x = false) {
    extern __shared__ char sm_raw[];
    const int8_t* xq_use = x_qs;
    const float*  xd_use = x_d;
    if (use_smem_x) {
        const int n_i32 = in_dim >> 2;
        const int n_blk = in_dim >> 5;
        int*   sm_xq = reinterpret_cast<int*>(sm_raw);
        float* sm_xd = reinterpret_cast<float*>(sm_xq + n_i32);
        const int* xq_i32 = reinterpret_cast<const int*>(x_qs);
        for (int i = threadIdx.x; i < n_i32; i += blockDim.x) sm_xq[i] = xq_i32[i];
        for (int i = threadIdx.x; i < n_blk; i += blockDim.x) sm_xd[i] = x_d[i];
        __syncthreads();
        xq_use = reinterpret_cast<const int8_t*>(sm_xq);
        xd_use = sm_xd;
    }

    const int wid    = threadIdx.x >> 5; // 0..3
    const int lane   = threadIdx.x & 31;
    const float sc   = w_scale_ptr ? w_scale_ptr[0] : scale_factor;
    const bool monotonic_hoist = (sc > 0.0f && softcap >= 0.0f);

    __shared__ float sm_row[4];
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int row = blockIdx.x; row < out_dim; row += gridDim.x) {
        float acc = dot_row_q6_k_q8_1(w_raw, row, xq_use, xd_use, in_dim, lane, wid, -1, 4);
        if (lane == 0) sm_row[wid] = acc;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float tot = sm_row[0] + sm_row[1] + sm_row[2] + sm_row[3];
            if (bias) tot += bias[row];
            if (!monotonic_hoist) tot = apply_logit_epilogue(tot, sc, softcap);
            if (tot > best_v || (tot == best_v && row < best_i)) {
                best_v = tot;
                best_i = row;
            }
        }
        __syncthreads();
    }
    if (wid == 0 && lane == 0) {
        block_vals[blockIdx.x] = (monotonic_hoist && best_v > -FLT_MAX) ? apply_logit_epilogue(best_v, sc, softcap) : best_v;
        block_idxs[blockIdx.x] = best_i;
    }
}

__global__ void gemv_f16_argmax_stage1_kernel(const half* __restrict__ w,
                                              const float* __restrict__ bias,
                                              const float* __restrict__ x,
                                              int out_dim,
                                              int in_dim,
                                              const float* __restrict__ w_scale_ptr,
                                              float scale_factor,
                                              float softcap,
                                              float* __restrict__ block_vals,
                                              int32_t* __restrict__ block_idxs) {
    const int n_warps = blockDim.x >> 5;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int stride  = gridDim.x * n_warps;
    const float sc    = w_scale_ptr ? w_scale_ptr[0] : scale_factor;

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_warps + wid; row < out_dim; row += stride) {
        const half* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
        float acc = 0.0f;
        for (int i = lane; i < in_dim; i += 32) {
            acc = fmaf(__half2float(wr[i]), x[i], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (bias) acc += bias[row];
            acc = apply_logit_epilogue(acc, sc, softcap);
            if (acc > best_v || (acc == best_v && row < best_i)) { best_v = acc; best_i = row; }
        }
    }
    __shared__ float   sw_v[16];
    __shared__ int32_t sw_i[16];
    if (lane == 0) { sw_v[wid] = best_v; sw_i[wid] = best_i; }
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

__global__ void gemv_f32_argmax_stage1_kernel(const float* __restrict__ w,
                                              const float* __restrict__ bias,
                                              const float* __restrict__ x,
                                              int out_dim,
                                              int in_dim,
                                              const float* __restrict__ w_scale_ptr,
                                              float scale_factor,
                                              float softcap,
                                              float* __restrict__ block_vals,
                                              int32_t* __restrict__ block_idxs) {
    const int n_warps = blockDim.x >> 5;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int stride  = gridDim.x * n_warps;
    const float sc    = w_scale_ptr ? w_scale_ptr[0] : scale_factor;

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int row = blockIdx.x * n_warps + wid; row < out_dim; row += stride) {
        const float* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
        float acc = 0.0f;
        for (int i = lane; i < in_dim; i += 32) {
            acc = fmaf(wr[i], x[i], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (bias) acc += bias[row];
            acc = apply_logit_epilogue(acc, sc, softcap);
            if (acc > best_v || (acc == best_v && row < best_i)) { best_v = acc; best_i = row; }
        }
    }
    __shared__ float   sw_v[16];
    __shared__ int32_t sw_i[16];
    if (lane == 0) { sw_v[wid] = best_v; sw_i[wid] = best_i; }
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

// Single-Kernel Multi-Warp-Per-Row Quantized GEMV (1 block = 1 output row, NW warps cooperate along K, 0 split-K DRAM buffer & 1 launch!)
// Ideal for high-SM HBM GPUs (sm_count >= 80) when out_dim < 16*SM so warps/SM jumps 2x-4x with zero extra launch overhead.
template <int QTYPE>
__global__ void gemv_quant_mw_row_kernel(const int8_t* __restrict__ w_qs,
                                         const half* __restrict__ w_d,
                                         const uint8_t* __restrict__ w_raw,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ residual,
                                         const int8_t* __restrict__ x_qs,
                                         const float* __restrict__ x_d,
                                         const float* __restrict__ x_s,
                                         float* __restrict__ y,
                                         int out_dim,
                                         int in_dim) {
    const int row     = blockIdx.x;
    if (row >= out_dim) return;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    float acc = 0.0f;
    if constexpr (QTYPE == QK_Q8_0 || QTYPE == QK_Q4_0 || QTYPE == QK_Q5_0) {
        const int n_blocks = in_dim >> 5;
        const int chunk    = (n_blocks + n_warps - 1) / n_warps;
        const int b_beg    = wid * chunk;
        const int b_end    = min(n_blocks, b_beg + chunk);
        if (b_beg < b_end) {
            if constexpr (QTYPE == QK_Q8_0)      acc = dot_row_q8_0_q8_1_blk32(w_qs, w_d, row, x_qs, x_d, in_dim, lane, b_beg, b_end);
            else if constexpr (QTYPE == QK_Q4_0) acc = dot_row_q4_0_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane, b_beg, b_end);
            else                                 acc = dot_row_q5_0_q8_1(w_raw, row, x_qs, x_d, in_dim, lane, b_beg, b_end);
        }
    } else {
        const int n_sb  = in_dim >> 8;
        const int chunk = (n_sb + n_warps - 1) / n_warps;
        const int s_beg = wid * chunk;
        const int s_end = min(n_sb, s_beg + chunk);
        if (s_beg < s_end) {
            if constexpr (QTYPE == QK_Q4_K) acc = dot_row_q4_k_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane, s_beg, s_end);
            else                            acc = dot_row_q6_k_q8_1(w_raw, row, x_qs, x_d, in_dim, lane, s_beg, s_end);
        }
    }

    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float sum = 0.0f;
        for (int w = 0; w < n_warps; ++w) sum += sm[w];
        if (bias)     sum += bias[row];
        if (residual) sum += residual[row];
        y[row] = sum;
    }
}

// Deterministic Split-K Quantized GEMV (saturates all SMs when out_dim < 2 * multiProcessorCount)
template <int QTYPE>
__global__ void gemv_quant_splitk_part_kernel(const int8_t* __restrict__ w_qs,
                                              const half* __restrict__ w_d,
                                              const uint8_t* __restrict__ w_raw,
                                              const int8_t* __restrict__ x_qs,
                                              const float* __restrict__ x_d,
                                              const float* __restrict__ x_s,
                                              float* __restrict__ part_out,
                                              int out_dim,
                                              int in_dim,
                                              int split_k) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    const int sk   = blockIdx.y;
    if (row >= out_dim || sk >= split_k) return;

    float acc = 0.0f;
    if constexpr (QTYPE == QK_Q8_0 || QTYPE == QK_Q4_0 || QTYPE == QK_Q5_0) {
        const int n_blocks = in_dim >> 5;
        const int chunk    = (n_blocks + split_k - 1) / split_k;
        const int b_beg    = sk * chunk;
        const int b_end    = min(n_blocks, b_beg + chunk);
        if constexpr (QTYPE == QK_Q8_0)      acc = dot_row_q8_0_q8_1_blk32(w_qs, w_d, row, x_qs, x_d, in_dim, lane, b_beg, b_end);
        else if constexpr (QTYPE == QK_Q4_0) acc = dot_row_q4_0_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane, b_beg, b_end);
        else                                 acc = dot_row_q5_0_q8_1(w_raw, row, x_qs, x_d, in_dim, lane, b_beg, b_end);
    } else {
        const int n_sb  = in_dim >> 8;
        const int chunk = (n_sb + split_k - 1) / split_k;
        const int s_beg = sk * chunk;
        const int s_end = min(n_sb, s_beg + chunk);
        if constexpr (QTYPE == QK_Q4_K) acc = dot_row_q4_k_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane, s_beg, s_end);
        else                            acc = dot_row_q6_k_q8_1(w_raw, row, x_qs, x_d, in_dim, lane, s_beg, s_end);
    }
    if (lane == 0) {
        part_out[static_cast<size_t>(sk) * static_cast<size_t>(out_dim) + row] = acc;
    }
}

__global__ void gemv_splitk_reduce_kernel(const float* __restrict__ part_out,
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
    if (bias) acc += bias[row];
    if (residual) acc += residual[row];
    y[row] = acc;
}

// ============================================================================
// Universal Turing (sm_75) & Ampere+ (sm_80+) Zero-Dequant INT8 TensorCore MMQ
//   - Q4_K / Q6_K: Stream-K 128(N) x 128(M) x 256(K) with ldmatrix.x4 + zero-RAW
//     dual m8n8k16 (sm_75) / m16n8k32 (sm_80+), full 256-elem super-block loaded
//     once per K-step, exact zero-wave-tail load balancing across SMs!
//   - Q8_0: Double-buffered 64(N) x 64(M) x 32(K) INT8 TensorCore MMQ.
// ============================================================================
static constexpr size_t MMQ_TC_Q4K_SMEM_BYTES        = (128u * 36u + 4u * 256u + 128u * 36u) * sizeof(uint32_t); // 40,960 B (128x128, 1 CTA/SM)
static constexpr size_t MMQ_TC_Q4K_64_SMEM_BYTES     = (128u * 36u + 4u * 256u +  64u * 36u) * sizeof(uint32_t); // 31,744 B (128x64,  2 CTAs/SM)
static constexpr size_t MMQ_TC_Q4K_64x128_SMEM_BYTES = ( 64u * 36u + 512u      + 128u * 36u) * sizeof(uint32_t); // 29,696 B (64x128,  2 CTAs/SM, 0-spill)
static constexpr size_t MMQ_TC_Q4K_FULLK_SMEM_BYTES  = (128u * 68u + 1024u     + 128u * 36u) * sizeof(uint32_t); // 57,344 B (128x128 Full-K, 1 load/sb, 0-spill!)
static constexpr size_t MMQ_TC_Q6K_SMEM_BYTES        = (128u * 36u + 640u      + 128u * 36u) * sizeof(uint32_t); // 39,424 B (128x128, 1 CTA/SM)
static constexpr size_t MMQ_TC_Q6K_64_SMEM_BYTES     = (128u * 36u + 640u      +  64u * 36u) * sizeof(uint32_t); // 30,208 B (128x64,  2 CTAs/SM)
static constexpr size_t MMQ_TC_Q6K_64x128_SMEM_BYTES = ( 64u * 36u + 320u      + 128u * 36u) * sizeof(uint32_t); // 28,928 B (64x128,  2 CTAs/SM, 0-spill)
static constexpr size_t MMQ_TC_Q6K_FULLK_SMEM_BYTES  = (128u * 68u + 640u      + 128u * 36u) * sizeof(uint32_t); // 55,808 B (128x128 Full-K, 1 load/sb, 0-spill!)

__device__ __forceinline__ void tc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void tc_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = 0;
#endif
}

__device__ __forceinline__ void tc_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    d0 = d1 = d2 = d3 = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    d0 = d1 = d2 = d3 = 0;
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3) : "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a2), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3) : "r"(a3), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = d1 = d2 = d3 = 0;
#endif
}

// Zero-RAW-stall dual m16n8k32: issues 4 independent m8n8k16 before any RAW dependency on Turing
__device__ __forceinline__ void tc_mma_dual_m16n8k32_s8(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    int32_t& c4, int32_t& c5, int32_t& c6, int32_t& c7,
    uint32_t a00, uint32_t a01, uint32_t a02, uint32_t a03,
    uint32_t a10, uint32_t a11, uint32_t a12, uint32_t a13,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    tc_mma_m16n8k32_s8(c0, c1, c2, c3, a00, a01, a02, a03, b0, b1);
    tc_mma_m16n8k32_s8(c4, c5, c6, c7, a10, a11, a12, a13, b0, b1);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0;
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a00), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c2), "+r"(c3) : "r"(a01), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c4), "+r"(c5) : "r"(a10), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c6), "+r"(c7) : "r"(a11), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a02), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c2), "+r"(c3) : "r"(a03), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c4), "+r"(c5) : "r"(a12), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c6), "+r"(c7) : "r"(a13), "r"(b1));
#else
    (void)a00; (void)a01; (void)a02; (void)a03;
    (void)a10; (void)a11; (void)a12; (void)a13; (void)b0; (void)b1;
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0;
#endif
}

__device__ __forceinline__ void tc_mma_dual_m16n8k16_s8(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    int32_t& c4, int32_t& c5, int32_t& c6, int32_t& c7,
    uint32_t a00, uint32_t a01, uint32_t a10, uint32_t a11, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a00), "r"(a01), "r"(b0));
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c4), "+r"(c5), "+r"(c6), "+r"(c7) : "r"(a10), "r"(a11), "r"(b0));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0;
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a00), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c2), "+r"(c3) : "r"(a01), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c4), "+r"(c5) : "r"(a10), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(c6), "+r"(c7) : "r"(a11), "r"(b0));
#else
    (void)a00; (void)a01; (void)a10; (void)a11; (void)b0;
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0;
#endif
}

__device__ __forceinline__ uint32_t tc_ld_u32_from_u16(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Fused SwiGLU / GeGLU + Q8_1 (int8 + half d + half s) batch activation quantizer for MMQ Prefill
template <bool IS_GEGLU>
__global__ void fused_glu_quant_q8_1_batch_kernel(const float* __restrict__ gate,
                                                  const float* __restrict__ up,
                                                  int8_t* __restrict__ q_out,
                                                  half* __restrict__ d_out,
                                                  half* __restrict__ s_out,
                                                  int total_blocks) {
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const size_t idx = (static_cast<size_t>(blk) << 5) + static_cast<size_t>(lane);
    const float  g   = gate[idx];
    const float  u   = up[idx];
    const float  act = IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + expf(-g)));
    const float  v   = act * u;

    const float amax = warp_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int         qi   = __float2int_rn(v * id);
    qi               = max(-127, min(127, qi));
    q_out[idx]       = static_cast<int8_t>(qi);

    int sumi = qi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
    if (lane == 0) {
        d_out[blk] = __float2half(d);
        if (s_out) s_out[blk] = __float2half(static_cast<float>(sumi) * d);
    }
}

// Fused (optional ResidualAdd) + RMSNorm + Q8_1 (int8 + half d + half s) for MMQ Prefill
__global__ void fused_residual_rmsnorm_quant_q8_1_mmq_prefill_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch, // nullptr for standalone RMSNorm
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    int8_t* __restrict__ q_out,
    half* __restrict__ d_out,
    half* __restrict__ s_out,
    int L,
    int D,
    float eps,
    bool add_one = false) {
    const int row = blockIdx.x;
    if (row >= L) return;
    float*       xr = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br = branch ? (branch + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    float*       yr = y_f32 ? (y_f32 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_blocks = D >> 5;
    __shared__ float smem[32];

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_x[8192];
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(xr);
        const float4* b4 = reinterpret_cast<const float4*>(br);
        float4*       s4 = reinterpret_cast<float4*>(sm_x);
        float ss = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            if (b4) {
                const float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                x4[i] = v;
            }
            s4[i] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv_rms = smem[0];

        const size_t row_q_off  = static_cast<size_t>(row) * static_cast<size_t>(D);
        const size_t row_sc_off = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
        for (int b = wid; b < n_blocks; b += n_warps) {
            const int idx = (b << 5) + lane;
            const float wi = add_one ? (1.0f + w[idx]) : w[idx];
            const float v  = sm_x[idx] * inv_rms * wi;
            if (yr) yr[idx] = v;
            const float amax = warp_allreduce_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int         qi   = __float2int_rn(v * id);
            qi               = max(-127, min(127, qi));
            q_out[row_q_off + idx] = static_cast<int8_t>(qi);
            int sumi = qi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
            if (lane == 0) {
                d_out[row_sc_off + b] = __float2half(d);
                if (s_out) s_out[row_sc_off + b] = __float2half(static_cast<float>(sumi) * d);
            }
        }
        return;
    }

    float ss = 0.0f;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(xr);
        const float4* b4 = reinterpret_cast<const float4*>(br);
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            if (b4) {
                const float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                x4[i] = v;
            }
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (int i = tid; i < D; i += blockDim.x) {
            float v = xr[i];
            if (br) { v += br[i]; xr[i] = v; }
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const size_t row_q_off  = static_cast<size_t>(row) * static_cast<size_t>(D);
    const size_t row_sc_off = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    for (int b = wid; b < n_blocks; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float wi = add_one ? (1.0f + w[idx]) : w[idx];
        const float v  = xr[idx] * inv_rms * wi;
        if (yr) yr[idx] = v;
        const float amax = warp_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int         qi   = __float2int_rn(v * id);
        qi               = max(-127, min(127, qi));
        q_out[row_q_off + idx] = static_cast<int8_t>(qi);
        int sumi = qi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
        if (lane == 0) {
            d_out[row_sc_off + b] = __float2half(d);
            if (s_out) s_out[row_sc_off + b] = __float2half(static_cast<float>(sumi) * d);
        }
    }
}

// Packed K-half-major Q8_1 batch quantizer for Full-K 128x128 MMQ:
// Layout: pack_out[(kh_idx * M_pad + m) * 9u], where each 9*uint4 (144 B) holds
//   - bytes 0..127 (8 x uint4): 128 int8 quantized values (4 consecutive Q8_1 blocks of 32)
//   - bytes 128..143 (1 x uint4): 4 half2(d, s) pairs for those 4 blocks
// Rows m in [M .. M_pad - 1] are zero-filled so the inner MMQ smX loader executes zero bounds checks!
__global__ void quantize_f32_to_q8_1_mmq_pack_kernel(const float* __restrict__ x,
                                                     uint4* __restrict__ pack_out,
                                                     int M,
                                                     int M_pad,
                                                     int K) {
    const int n_blocks = K >> 5;
    const int total_blocks = M_pad * n_blocks;
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const int m      = blk / n_blocks;
    const int b      = blk - m * n_blocks;
    const int kh_idx = b >> 2;
    const int boff   = b & 3;
    uint4* dst_tok   = pack_out + (static_cast<size_t>(kh_idx) * static_cast<size_t>(M_pad) + static_cast<size_t>(m)) * 9u;
    int8_t* dst_q    = reinterpret_cast<int8_t*>(dst_tok) + (boff << 5);
    half2*  dst_ds   = reinterpret_cast<half2*>(dst_tok + 8);

    if (m >= M) {
        dst_q[lane] = 0;
        if (lane == 0) dst_ds[boff] = __floats2half2_rn(0.0f, 0.0f);
        return;
    }

    const float v    = x[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b << 5) + static_cast<size_t>(lane)];
    const float amax = warp_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi           = max(-127, min(127, __float2int_rn(v * id)));
    dst_q[lane]      = static_cast<int8_t>(qi);

    int sumi = qi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
    if (lane == 0) dst_ds[boff] = __floats2half2_rn(d, static_cast<float>(sumi) * d);
}

// Fused (optional ResidualAdd) + RMSNorm + direct packed K-half-major Q8_1 output (zero separate quantize launch!)
// Launched with grid = M_pad blocks: rows >= L zero-fill pack_out cleanly for unguarded linear smX loads.
__global__ void fused_residual_rmsnorm_quant_q8_1_mmq_pack_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    uint4* __restrict__ pack_out,
    int L,
    int M_pad,
    int D,
    float eps,
    bool add_one = false) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int n_warps  = blockDim.x >> 5;
    const int n_blocks = D >> 5;

    if (row >= L) {
        const int n_kh = D >> 7;
        for (int kh = wid; kh < n_kh; kh += n_warps) {
            uint4* dst_tok = pack_out + (static_cast<size_t>(kh) * static_cast<size_t>(M_pad) + static_cast<size_t>(row)) * 9u;
            if (lane < 9) dst_tok[lane] = make_uint4(0, 0, 0, 0);
        }
        return;
    }

    float*       xr = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br = branch ? (branch + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    float*       yr = y_f32 ? (y_f32 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    __shared__ float smem[32];

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_x[8192];
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(xr);
        const float4* b4 = reinterpret_cast<const float4*>(br);
        float4*       s4 = reinterpret_cast<float4*>(sm_x);
        float ss = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            if (b4) {
                const float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                x4[i] = v;
            }
            s4[i] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = warp_reduce_sum(ss);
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
            const int idx  = (b << 5) + lane;
            const float wi = add_one ? (1.0f + w[idx]) : w[idx];
            const float v  = sm_x[idx] * inv_rms * wi;
            if (yr) yr[idx] = v;
            const float amax = warp_allreduce_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi           = max(-127, min(127, __float2int_rn(v * id)));
            const int kh_idx = b >> 2;
            const int boff   = b & 3;
            uint4* dst_tok   = pack_out + (static_cast<size_t>(kh_idx) * static_cast<size_t>(M_pad) + static_cast<size_t>(row)) * 9u;
            reinterpret_cast<int8_t*>(dst_tok)[(boff << 5) + lane] = static_cast<int8_t>(qi);
            int sumi = qi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
            if (lane == 0) reinterpret_cast<half2*>(dst_tok + 8)[boff] = __floats2half2_rn(d, static_cast<float>(sumi) * d);
        }
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xr[i];
        if (br) { v += br[i]; xr[i] = v; }
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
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
        const int idx  = (b << 5) + lane;
        const float wi = add_one ? (1.0f + w[idx]) : w[idx];
        const float v  = xr[idx] * inv_rms * wi;
        if (yr) yr[idx] = v;
        const float amax = warp_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi           = max(-127, min(127, __float2int_rn(v * id)));
        const int kh_idx = b >> 2;
        const int boff   = b & 3;
        uint4* dst_tok   = pack_out + (static_cast<size_t>(kh_idx) * static_cast<size_t>(M_pad) + static_cast<size_t>(row)) * 9u;
        reinterpret_cast<int8_t*>(dst_tok)[(boff << 5) + lane] = static_cast<int8_t>(qi);
        int sumi = qi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
        if (lane == 0) reinterpret_cast<half2*>(dst_tok + 8)[boff] = __floats2half2_rn(d, static_cast<float>(sumi) * d);
    }
}

// 1. Q4_K (144B/256) x Q8_1 Stream-K 128(N) x BM(M in {64, 128}) x 256(K) INT8 TensorCore MMQ
//    - BM=128: __launch_bounds__(256, 1) -> ZERO register spills (128x128 tile, 40 KB SMEM)
//    - BM=64:  __launch_bounds__(256, 2) -> ZERO register spills + 2 CTAs/SM (128x64 tile, 31 KB SMEM)
//    - Coalesced LDG.128 (uint4) + STS.128 for both smW (2 passes) & smX (2-4 passes) + ldmatrix.x4/.x2!
template <int BM>
__device__ __forceinline__ void mmq_tc_q4_k_q8_1_streamk_impl(const uint8_t* __restrict__ w_raw,
                                                              const int8_t* __restrict__ x_q,
                                                              const half* __restrict__ x_d,
                                                              const half* __restrict__ x_s,
                                                              float* __restrict__ y,
                                                              const float* __restrict__ bias,
                                                              int M,
                                                              int N,
                                                              int K,
                                                              int n_tiles_m,
                                                              int n_full_tiles,
                                                              int total_iters,
                                                              bool accumulate_into_y) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int NT = BM / 16; // 4 for BM=64 (32 cols/warp), 8 for BM=128 (64 cols/warp)

    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem);                        // 18,432 B
    half2    (*smWdm)[128] = reinterpret_cast<half2 (*)[128]>(smem + 128 * 36);               //  4,096 B
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 36 + 4 * 256);   // BM*144 B

    const int nsb    = K >> 8;
    const int nbk    = K >> 5;
    const int cid    = blockIdx.x;
    if (nsb <= 0) return;

    // Hybrid Data-Parallel + Tail Stream-K:
    //   - CTAs [0 .. n_full_tiles - 1] execute 1 full unsplit tile (ZERO atomicAdd, direct store!)
    //   - Tail CTAs [n_full_tiles .. gridDim.x - 1] Stream-K balance ONLY the remaining tail tiles.
    int iter_begin, iter_end;
    if (cid < n_full_tiles) {
        iter_begin = cid * nsb;
        iter_end   = iter_begin + nsb;
    } else {
        const int sk_ctas  = gridDim.x - n_full_tiles;
        const int sk_cid   = cid - n_full_tiles;
        const int sk_base  = n_full_tiles * nsb;
        const int sk_iters = total_iters - sk_base;
        if (sk_ctas <= 0 || sk_iters <= 0) return;
        iter_begin = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid) * sk_iters) / sk_ctas);
        iter_end   = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid + 1) * sk_iters) / sk_ctas);
    }
    if (iter_begin >= iter_end) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;   // 0..3 -> 32 N-rows each (2 x 16)
    const int warp_m = wid & 1;    // 0..1 -> (BM/2) M-toks each (NT x 8)
    const int grp    = lane >> 2;  // 0..7
    const int t4     = lane & 3;   // 0..3
    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

    const int w_r64       = tid >> 2; // 0..63 (64 rows/pass via LDG.128 -> 2 passes!)
    const int w_c4        = tid & 3;  // 0..3 (4 x 16B = 64B coalesced!)
    const int w_g0        = w_c4 >> 1;
    const int w_o_base    = (w_c4 & 1) << 2;
    const int w_hdr_row   = tid >> 1; // 0..127
    const int w_hdr_half  = tid & 1;  // 0..1
    const int x_r32       = tid >> 3; // 0..31 (32 rows/pass via LDG.128)
    const int x_c8        = tid & 7;  // 0..7 (8 x 16B = 128B coalesced!)

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx = cur_iter / nsb;
        const int sb_start = cur_iter - tile_idx * nsb;
        const int tile_end = (tile_idx + 1) * nsb;
        const int sb_stop  = (iter_end < tile_end) ? (iter_end - tile_idx * nsb) : nsb;
        const bool is_partial = (sb_start > 0 || sb_stop < nsb);

        const int tn = tile_idx / n_tiles_m;
        const int tm = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 128;
        const int m_base = tm * BM;

        float acc[2][NT][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        for (int sb = sb_start; sb < sb_stop; ++sb) {
            {
                const int gn     = n_base + w_hdr_row;
                const int g_base = w_hdr_half * 2;
                if (gn < N) {
                    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(
                        w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 144u));
                    const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
                    #pragma unroll
                    for (int dg = 0; dg < 2; ++dg) {
                        const int g = g_base + dg;
                        uint8_t sc0, m0, sc1, m1;
                        unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                        smWdm[2 * g + 0][w_hdr_row] = __floats2half2_rn(dmf.x * static_cast<float>(sc0), -dmf.y * static_cast<float>(m0));
                        smWdm[2 * g + 1][w_hdr_row] = __floats2half2_rn(dmf.x * static_cast<float>(sc1), -dmf.y * static_cast<float>(m1));
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) smWdm[2 * g_base + d][w_hdr_row] = __floats2half2_rn(0.0f, 0.0f);
                }
            }

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                // Coalesced LDG.128 + STS.128 weight load (2 passes for 128 rows x 64 bytes)
                #pragma unroll
                for (int r0 = 0; r0 < 128; r0 += 64) {
                    const int r  = r0 + w_r64;
                    const int gn = n_base + r;
                    const int col_lo = 16 * w_g0 + w_o_base;
                    const int col_hi = col_lo + 8;
                    if (gn < N) {
                        const uint4* q4p = reinterpret_cast<const uint4*>(
                            w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 144u + 16u + kh * 64u);
                        const uint4 v = __ldg(&q4p[w_c4]);
                        *reinterpret_cast<uint4*>(&smW[r][col_lo]) = make_uint4(
                            v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu, v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu);
                        *reinterpret_cast<uint4*>(&smW[r][col_hi]) = make_uint4(
                            (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu, (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu);
                    } else {
                        *reinterpret_cast<uint4*>(&smW[r][col_lo]) = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(&smW[r][col_hi]) = make_uint4(0, 0, 0, 0);
                    }
                }
                // Coalesced LDG.128 + STS.128 activation load (8 contiguous lanes = 128B cache line/row)
                const int b_base = sb * 8 + kh * 4;
                #pragma unroll
                for (int r0 = 0; r0 < BM; r0 += 32) {
                    const int r  = r0 + x_r32;
                    const int gm = m_base + r;
                    if (gm < M) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(b_base) * 32u);
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = __ldg(&xp[x_c8]);
                        if (x_c8 < 4) {
                            const int b_idx = b_base + x_c8;
                            const half d_v = __ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + b_idx]);
                            const half s_v = x_s ? __ldg(&x_s[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + b_idx]) : __float2half(0.0f);
                            reinterpret_cast<half2*>(&smX[r][32])[x_c8] = __halves2half2(d_v, s_v);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = make_uint4(0, 0, 0, 0);
                        if (x_c8 < 4) {
                            reinterpret_cast<half2*>(&smX[r][32])[x_c8] = __floats2half2_rn(0.0f, 0.0f);
                        }
                    }
                }
                __syncthreads();

                #pragma unroll 1
                for (int boff = 0; boff < 4; ++boff) {
                    const int dm_idx = kh * 4 + boff;
                    const int k_w    = boff * 8;
                    const int wr0    = warp_n * 32;
                    const int wr1    = wr0 + 16;
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    tc_ldmatrix_x4(a00, a01, a02, a03, &smW[wr0 + (lane & 15)][k_w + ((lane >> 4) << 2)]);
                    tc_ldmatrix_x4(a10, a11, a12, a13, &smW[wr1 + (lane & 15)][k_w + ((lane >> 4) << 2)]);
                    const float2 w00 = __half22float2(smWdm[dm_idx][wr0 + grp]);
                    const float2 w01 = __half22float2(smWdm[dm_idx][wr0 + grp + 8]);
                    const float2 w10 = __half22float2(smWdm[dm_idx][wr1 + grp]);
                    const float2 w11 = __half22float2(smWdm[dm_idx][wr1 + grp + 8]);

                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int xm_base = warp_m * (BM / 2) + nt * 8;
                        // Bank-conflict-free direct SMEM loads: (grp*36 + t4) % 32 == grp*4 + t4 (0..31 distinct banks!)
                        const uint32_t b0_reg = smX[xm_base + grp][boff * 8 + t4];
                        const uint32_t b1_reg = smX[xm_base + grp][boff * 8 + t4 + 4];
                        const float2 ds0 = __half22float2(reinterpret_cast<const half2*>(&smX[xm_base + t4 * 2][32])[boff]);
                        const float2 ds1 = __half22float2(reinterpret_cast<const half2*>(&smX[xm_base + t4 * 2 + 1][32])[boff]);

                        int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                        tc_mma_dual_m16n8k32_s8(c0, c1, c2, c3, c4, c5, c6, c7,
                                                a00, a01, a02, a03, a10, a11, a12, a13, b0_reg, b1_reg);

                        acc[0][nt][0] = fmaf(w00.y, ds0.y, fmaf(static_cast<float>(c0), w00.x * ds0.x, acc[0][nt][0]));
                        acc[0][nt][1] = fmaf(w00.y, ds1.y, fmaf(static_cast<float>(c1), w00.x * ds1.x, acc[0][nt][1]));
                        acc[0][nt][2] = fmaf(w01.y, ds0.y, fmaf(static_cast<float>(c2), w01.x * ds0.x, acc[0][nt][2]));
                        acc[0][nt][3] = fmaf(w01.y, ds1.y, fmaf(static_cast<float>(c3), w01.x * ds1.x, acc[0][nt][3]));
                        acc[1][nt][0] = fmaf(w10.y, ds0.y, fmaf(static_cast<float>(c4), w10.x * ds0.x, acc[1][nt][0]));
                        acc[1][nt][1] = fmaf(w10.y, ds1.y, fmaf(static_cast<float>(c5), w10.x * ds1.x, acc[1][nt][1]));
                        acc[1][nt][2] = fmaf(w11.y, ds0.y, fmaf(static_cast<float>(c6), w11.x * ds0.x, acc[1][nt][2]));
                        acc[1][nt][3] = fmaf(w11.y, ds1.y, fmaf(static_cast<float>(c7), w11.x * ds1.x, acc[1][nt][3]));
                    }
                }
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && sb_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int c0 = m_base + warp_m * (BM / 2) + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
}

__global__ __launch_bounds__(256, 1)
void mmq_tc_q4_k_q8_1_128x128_streamk_kernel(const uint8_t* __restrict__ w_raw,
                                             const int8_t* __restrict__ x_q,
                                             const half* __restrict__ x_d,
                                             const half* __restrict__ x_s,
                                             float* __restrict__ y,
                                             const float* __restrict__ bias,
                                             int M, int N, int K,
                                             int n_tiles_m, int n_full_tiles, int total_iters, bool accumulate_into_y) {
    mmq_tc_q4_k_q8_1_streamk_impl<128>(w_raw, x_q, x_d, x_s, y, bias, M, N, K, n_tiles_m, n_full_tiles, total_iters, accumulate_into_y);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 1)
#endif
void mmq_tc_q4_k_q8_1_128x64_streamk_kernel(const uint8_t* __restrict__ w_raw,
                                            const int8_t* __restrict__ x_q,
                                            const half* __restrict__ x_d,
                                            const half* __restrict__ x_s,
                                            float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            int M, int N, int K,
                                            int n_tiles_m, int n_full_tiles, int total_iters, bool accumulate_into_y) {
    mmq_tc_q4_k_q8_1_streamk_impl<64>(w_raw, x_q, x_d, x_s, y, bias, M, N, K, n_tiles_m, n_full_tiles, total_iters, accumulate_into_y);
}

// 1a. High-Occupancy 2-CTA/SM Zero-Spill Q4_K (144B/256) x Q8_1 INT8-TC MMQ: 64(N) x 128(M) x 256(K), 29.7 KB SMEM
//     - 2(N) x 4(M) warps -> 32 accum regs/thread -> <= 128 regs, 0 spills, 2 CTAs/SM (16 warps/SM hiding GDDR6 latency!)
//     - Single-pass LDG.128 weight load, dual-MMA (2x A reuse per B load), fully unrolled boff=0..3,
//       1D tm-inner Hybrid Data-Parallel + Tail Stream-K (L2 weight sharing across M-tiles + zero-tail SM saturation).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 1)
#endif
void mmq_tc_q4_k_q8_1_64x128_streamk_kernel(const uint8_t* __restrict__ w_raw,
                                            const int8_t* __restrict__ x_q,
                                            const half* __restrict__ x_d,
                                            const half* __restrict__ x_s,
                                            float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            int M, int N, int K,
                                            int n_tiles_m, int n_full_tiles, int total_iters, bool accumulate_into_y) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[36]   = reinterpret_cast<uint32_t (*)[36]>(smem);                //  9,216 B
    half2    (*smWdm)[64] = reinterpret_cast<half2 (*)[64]>(smem + 64 * 36);         //  2,048 B
    uint32_t (*smX)[36]   = reinterpret_cast<uint32_t (*)[36]>(smem + 64 * 36 + 512);// 18,432 B

    const int nsb = K >> 8;
    const int nbk = K >> 5;
    const int cid = blockIdx.x;
    if (nsb <= 0) return;

    int iter_begin, iter_end;
    if (cid < n_full_tiles) {
        iter_begin = cid * nsb;
        iter_end   = iter_begin + nsb;
    } else {
        const int sk_ctas  = gridDim.x - n_full_tiles;
        const int sk_cid   = cid - n_full_tiles;
        const int sk_base  = n_full_tiles * nsb;
        const int sk_iters = total_iters - sk_base;
        if (sk_ctas <= 0 || sk_iters <= 0) return;
        iter_begin = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid) * sk_iters) / sk_ctas);
        iter_end   = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid + 1) * sk_iters) / sk_ctas);
    }
    if (iter_begin >= iter_end) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 2;  // 0..1 -> 32 N-rows (2 x 16)
    const int warp_m = wid & 3;   // 0..3 -> 32 M-toks (4 x 8)
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

    const int w_r   = tid >> 2; // 0..63 (single-pass LDG.128!)
    const int w_c4  = tid & 3;
    const int w_g0  = w_c4 >> 1;
    const int w_o   = (w_c4 & 1) << 2;
    const int x_r32 = tid >> 3;
    const int x_c8  = tid & 7;

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx   = cur_iter / nsb;
        const int sb_start   = cur_iter - tile_idx * nsb;
        const int tile_end   = (tile_idx + 1) * nsb;
        const int sb_stop    = (iter_end < tile_end) ? (iter_end - tile_idx * nsb) : nsb;
        const bool is_partial = (sb_start > 0 || sb_stop < nsb);

        const int tn     = tile_idx / n_tiles_m;
        const int tm     = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 64;
        const int m_base = tm * 128;

        float acc[2][4][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        for (int sb = sb_start; sb < sb_stop; ++sb) {
            if (tid < 128) {
                const int r  = tid >> 1;
                const int h  = tid & 1;
                const int gn = n_base + r;
                if (gn < N) {
                    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(
                        w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 144u));
                    const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
                    #pragma unroll
                    for (int dg = 0; dg < 2; ++dg) {
                        const int g = h * 2 + dg;
                        uint8_t sc0, m0, sc1, m1;
                        unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                        smWdm[2 * g + 0][r] = __floats2half2_rn(dmf.x * static_cast<float>(sc0), -dmf.y * static_cast<float>(m0));
                        smWdm[2 * g + 1][r] = __floats2half2_rn(dmf.x * static_cast<float>(sc1), -dmf.y * static_cast<float>(m1));
                    }
                } else {
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) smWdm[h * 4 + d][r] = __floats2half2_rn(0.0f, 0.0f);
                }
            }

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int gn     = n_base + w_r;
                const int col_lo = 16 * w_g0 + w_o;
                if (gn < N) {
                    const uint4* q4p = reinterpret_cast<const uint4*>(
                        w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 144u + 16u + kh * 64u);
                    const uint4 v = __ldg(&q4p[w_c4]);
                    *reinterpret_cast<uint4*>(&smW[w_r][col_lo])     = make_uint4(
                        v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu, v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu);
                    *reinterpret_cast<uint4*>(&smW[w_r][col_lo + 8]) = make_uint4(
                        (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu, (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu);
                } else {
                    *reinterpret_cast<uint4*>(&smW[w_r][col_lo])     = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&smW[w_r][col_lo + 8]) = make_uint4(0, 0, 0, 0);
                }

                const int b_base = sb * 8 + kh * 4;
                #pragma unroll
                for (int r0 = 0; r0 < 128; r0 += 32) {
                    const int r  = r0 + x_r32;
                    const int gm = m_base + r;
                    if (gm < M) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(b_base) * 32u);
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = __ldg(&xp[x_c8]);
                        if (x_c8 < 4) {
                            const int bi = b_base + x_c8;
                            const half d_v = __ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + bi]);
                            const half s_v = x_s ? __ldg(&x_s[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + bi]) : __float2half(0.0f);
                            reinterpret_cast<half2*>(&smX[r][32])[x_c8] = __halves2half2(d_v, s_v);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = make_uint4(0, 0, 0, 0);
                        if (x_c8 < 4) reinterpret_cast<half2*>(&smX[r][32])[x_c8] = __floats2half2_rn(0.0f, 0.0f);
                    }
                }
                __syncthreads();

                const int wr0 = warp_n * 32;
                const int wr1 = wr0 + 16;
                #pragma unroll
                for (int boff = 0; boff < 4; ++boff) {
                    const int dm_idx = kh * 4 + boff;
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    tc_ldmatrix_x4(a00, a01, a02, a03, &smW[wr0 + (lane & 15)][boff * 8 + ((lane >> 4) << 2)]);
                    tc_ldmatrix_x4(a10, a11, a12, a13, &smW[wr1 + (lane & 15)][boff * 8 + ((lane >> 4) << 2)]);
                    const float2 w00 = __half22float2(smWdm[dm_idx][wr0 + grp]);
                    const float2 w01 = __half22float2(smWdm[dm_idx][wr0 + grp + 8]);
                    const float2 w10 = __half22float2(smWdm[dm_idx][wr1 + grp]);
                    const float2 w11 = __half22float2(smWdm[dm_idx][wr1 + grp + 8]);

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int xm = warp_m * 32 + nt * 8;
                        const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                        const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                        const float2 ds0 = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2][32])[boff]);
                        const float2 ds1 = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2 + 1][32])[boff]);
                        int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                        tc_mma_dual_m16n8k32_s8(c0, c1, c2, c3, c4, c5, c6, c7,
                                                a00, a01, a02, a03, a10, a11, a12, a13, b0, b1);
                        acc[0][nt][0] = fmaf(w00.y, ds0.y, fmaf(static_cast<float>(c0), w00.x * ds0.x, acc[0][nt][0]));
                        acc[0][nt][1] = fmaf(w00.y, ds1.y, fmaf(static_cast<float>(c1), w00.x * ds1.x, acc[0][nt][1]));
                        acc[0][nt][2] = fmaf(w01.y, ds0.y, fmaf(static_cast<float>(c2), w01.x * ds0.x, acc[0][nt][2]));
                        acc[0][nt][3] = fmaf(w01.y, ds1.y, fmaf(static_cast<float>(c3), w01.x * ds1.x, acc[0][nt][3]));
                        acc[1][nt][0] = fmaf(w10.y, ds0.y, fmaf(static_cast<float>(c4), w10.x * ds0.x, acc[1][nt][0]));
                        acc[1][nt][1] = fmaf(w10.y, ds1.y, fmaf(static_cast<float>(c5), w10.x * ds1.x, acc[1][nt][1]));
                        acc[1][nt][2] = fmaf(w11.y, ds0.y, fmaf(static_cast<float>(c6), w11.x * ds0.x, acc[1][nt][2]));
                        acc[1][nt][3] = fmaf(w11.y, ds1.y, fmaf(static_cast<float>(c7), w11.x * ds1.x, acc[1][nt][3]));
                    }
                }
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && sb_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = m_base + warp_m * 32 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
}

// 1b-dp. Software-Pipelined Pure-DP Full-K 128(N) x 128(M) x 256(K) Q4_K x Q8_1 INT8-TC MMQ (225 regs, 0 spills!)
//        Branchless min(n_base+r, N-1) loads + unrolled kh=0/1 with rx[5] X-prefetch overlapped with IMMA compute!
template <bool ACCUM_Y>
__global__ __launch_bounds__(256, 1)
void mmq_tc_q4_k_q8_1_128x128_fullk_dp_kernel(const uint8_t* __restrict__ w_raw,
                                              const uint4* __restrict__ x_pack,
                                              float* __restrict__ y,
                                              const float* __restrict__ bias,
                                              int M, int M_pad, int N, int K, int n_tiles_m) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[68]    = reinterpret_cast<uint32_t (*)[68]>(smem);
    half2    (*smWdm)[128] = reinterpret_cast<half2 (*)[128]>(smem + 128 * 68);
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 68 + 1024);

    const int nsb = K >> 8;
    if (nsb <= 0 || N <= 0) return;

    const int tile_idx = blockIdx.x;
    const int tn       = tile_idx / n_tiles_m;
    const int tm       = tile_idx - tn * n_tiles_m;
    const int n_base   = tn * 128;
    const int m_base   = tm * 128;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

    const int w_r32  = tid >> 3;
    const int w_c8   = tid & 7;
    const int w_g    = w_c8 >> 1;
    const int w_o    = (w_c8 & 1) << 2;
    const int col_lo = 16 * w_g + w_o;
    const int hdr_r  = tid >> 1;
    const int hdr_h  = tid & 1;

    const uint8_t* w_hdr_base = w_raw + static_cast<size_t>(min(n_base + hdr_r, N - 1)) * w_stride;
    const uint8_t* w_row_base[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w_row_base[i] = w_raw + static_cast<size_t>(min(n_base + i * 32 + w_r32, N - 1)) * w_stride + 16u + w_c8 * 16u;
    }
    uint4* smx4 = reinterpret_cast<uint4*>(smX);
    const size_t x_kh_stride = static_cast<size_t>(M_pad) * 9u;
    const uint4* x_base = x_pack + static_cast<size_t>(m_base) * 9u;

    auto ld_x = [&](const uint4* xp, uint4 rx[5]) __attribute__((always_inline)) {
        rx[0] = __ldg(&xp[tid + 0]);
        rx[1] = __ldg(&xp[tid + 256]);
        rx[2] = __ldg(&xp[tid + 512]);
        rx[3] = __ldg(&xp[tid + 768]);
        if (tid < 128) rx[4] = __ldg(&xp[tid + 1024]);
    };
    auto st_x = [&](const uint4 rx[5]) __attribute__((always_inline)) {
        smx4[tid + 0]   = rx[0];
        smx4[tid + 256] = rx[1];
        smx4[tid + 512] = rx[2];
        smx4[tid + 768] = rx[3];
        if (tid < 128) smx4[tid + 1024] = rx[4];
    };
    auto load_w_sb = [&](int sb_idx) __attribute__((always_inline)) {
        const size_t sb_off = static_cast<size_t>(sb_idx) * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(w_hdr_base + sb_off));
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
        #pragma unroll
        for (int dg = 0; dg < 2; ++dg) {
            const int g = hdr_h * 2 + dg;
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
            smWdm[2 * g + 0][hdr_r] = __floats2half2_rn(dmf.x * static_cast<float>(sc0), -dmf.y * static_cast<float>(m0));
            smWdm[2 * g + 1][hdr_r] = __floats2half2_rn(dmf.x * static_cast<float>(sc1), -dmf.y * static_cast<float>(m1));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i * 32 + w_r32;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(w_row_base[i] + sb_off));
            *reinterpret_cast<uint4*>(&smW[r][col_lo])     = make_uint4(
                v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu, v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu);
            *reinterpret_cast<uint4*>(&smW[r][col_lo + 8]) = make_uint4(
                (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu, (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu);
        }
    };

    float acc[2][8][4];
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
        }

    const int wr0 = warp_n * 32;
    const int wr1 = wr0 + 16;
    auto compute_kh = [&](int kh_const) __attribute__((always_inline)) {
        uint32_t A0[4][4], A1[4][4];
        float2 w00[4], w01[4], w10[4], w11[4];
        #pragma unroll
        for (int boff = 0; boff < 4; ++boff) {
            const int kw = kh_const * 32 + boff * 8;
            tc_ldmatrix_x4(A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3], &smW[wr0 + (lane & 15)][kw + ((lane >> 4) << 2)]);
            tc_ldmatrix_x4(A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], &smW[wr1 + (lane & 15)][kw + ((lane >> 4) << 2)]);
            w00[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr0 + grp]);
            w01[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr0 + grp + 8]);
            w10[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr1 + grp]);
            w11[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr1 + grp + 8]);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int xm = warp_m * 64 + nt * 8;
            #pragma unroll
            for (int boff = 0; boff < 4; ++boff) {
                const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                const float2 ds0  = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2][32])[boff]);
                const float2 ds1  = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2 + 1][32])[boff]);
                int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                tc_mma_dual_m16n8k32_s8(c0, c1, c2, c3, c4, c5, c6, c7,
                                        A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3],
                                        A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], b0, b1);
                acc[0][nt][0] = fmaf(w00[boff].y, ds0.y, fmaf(static_cast<float>(c0), w00[boff].x * ds0.x, acc[0][nt][0]));
                acc[0][nt][1] = fmaf(w00[boff].y, ds1.y, fmaf(static_cast<float>(c1), w00[boff].x * ds1.x, acc[0][nt][1]));
                acc[0][nt][2] = fmaf(w01[boff].y, ds0.y, fmaf(static_cast<float>(c2), w01[boff].x * ds0.x, acc[0][nt][2]));
                acc[0][nt][3] = fmaf(w01[boff].y, ds1.y, fmaf(static_cast<float>(c3), w01[boff].x * ds1.x, acc[0][nt][3]));
                acc[1][nt][0] = fmaf(w10[boff].y, ds0.y, fmaf(static_cast<float>(c4), w10[boff].x * ds0.x, acc[1][nt][0]));
                acc[1][nt][1] = fmaf(w10[boff].y, ds1.y, fmaf(static_cast<float>(c5), w10[boff].x * ds1.x, acc[1][nt][1]));
                acc[1][nt][2] = fmaf(w11[boff].y, ds0.y, fmaf(static_cast<float>(c6), w11[boff].x * ds0.x, acc[1][nt][2]));
                acc[1][nt][3] = fmaf(w11[boff].y, ds1.y, fmaf(static_cast<float>(c7), w11[boff].x * ds1.x, acc[1][nt][3]));
            }
        }
    };

    uint4 rx[5];
    load_w_sb(0);
    ld_x(x_base, rx);
    st_x(rx);
    __syncthreads();

    for (int sb = 0; sb < nsb; ++sb) {
        ld_x(x_base + static_cast<size_t>(sb * 2 + 1) * x_kh_stride, rx);
        compute_kh(0);
        __syncthreads();
        st_x(rx);
        __syncthreads();

        const int sb_next = sb + 1;
        if (sb_next < nsb) ld_x(x_base + static_cast<size_t>(sb_next * 2) * x_kh_stride, rx);
        compute_kh(1);
        if (sb_next < nsb) {
            __syncthreads();
            load_w_sb(sb_next);
            st_x(rx);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int r0 = n_base + warp_n * 32 + s * 16 + grp;
        const int r1 = r0 + 8;
        const float bv0 = (bias && r0 < N) ? bias[r0] : 0.0f;
        const float bv1 = (bias && r1 < N) ? bias[r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = m_base + warp_m * 64 + nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const float v00 = acc[s][nt][0] + bv0, v01 = acc[s][nt][1] + bv0;
            const float v10 = acc[s][nt][2] + bv1, v11 = acc[s][nt][3] + bv1;
            if constexpr (ACCUM_Y) {
                if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01; }
                if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11; }
            } else {
                if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01; }
                if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11; }
            }
        }
    }
}

// 1b. Software-Pipelined Stream-K Full-K 128(N) x 128(M) x 256(K) Q4_K x Q8_1 INT8-TC MMQ (0 spills!)
//     Used ONLY when n_tiles < sm_count (skinny K/V or M=128 40-tile projections); rx[4] X-prefetch overlapped with IMMA!
template <bool ACCUM_Y>
__global__ __launch_bounds__(256, 1)
void mmq_tc_q4_k_q8_1_128x128_fullk_kernel(const uint8_t* __restrict__ w_raw,
                                           const uint4* __restrict__ x_pack,
                                           float* __restrict__ y,
                                           const float* __restrict__ bias,
                                           int M, int M_pad, int N, int K,
                                           int n_tiles_m, int total_iters) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[68]    = reinterpret_cast<uint32_t (*)[68]>(smem);                   // 34,816 B
    half2    (*smWdm)[128] = reinterpret_cast<half2 (*)[128]>(smem + 128 * 68);          //  4,096 B
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 68 + 1024); // 18,432 B

    const int nsb = K >> 8;
    const int cid = blockIdx.x;
    if (nsb <= 0 || N <= 0) return;

    const int iter_begin = static_cast<int>((static_cast<int64_t>(cid) * total_iters) / gridDim.x);
    const int iter_end   = static_cast<int>((static_cast<int64_t>(cid + 1) * total_iters) / gridDim.x);
    if (iter_begin >= iter_end) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;  // 0..3 -> 32 rows each
    const int warp_m = wid & 1;   // 0..1 -> 64 cols each
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

    const int w_r32  = tid >> 3;         // 0..31
    const int w_c8   = tid & 7;          // 0..7 (8 x 16B = all 128B qs in one pass!)
    const int w_g    = w_c8 >> 1;        // 0..3
    const int w_o    = (w_c8 & 1) << 2;  // 0 or 4
    const int col_lo = 16 * w_g + w_o;
    const int hdr_r  = tid >> 1;         // 0..127
    const int hdr_h  = tid & 1;

    uint4* smx4 = reinterpret_cast<uint4*>(smX);
    const size_t x_kh_stride = static_cast<size_t>(M_pad) * 9u;
    const int wr0 = warp_n * 32;
    const int wr1 = wr0 + 16;

    auto ld_x = [&](const uint4* xp, uint4 rx[4]) __attribute__((always_inline)) {
        rx[0] = __ldg(&xp[tid + 0]);
        rx[1] = __ldg(&xp[tid + 256]);
        rx[2] = __ldg(&xp[tid + 512]);
        rx[3] = __ldg(&xp[tid + 768]);
    };
    auto st_x = [&](const uint4* xp, const uint4 rx[4]) __attribute__((always_inline)) {
        smx4[tid + 0]   = rx[0];
        smx4[tid + 256] = rx[1];
        smx4[tid + 512] = rx[2];
        smx4[tid + 768] = rx[3];
        if (tid < 128) smx4[tid + 1024] = __ldg(&xp[tid + 1024]);
    };

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx   = cur_iter / nsb;
        const int sb_start   = cur_iter - tile_idx * nsb;
        const int tile_end   = (tile_idx + 1) * nsb;
        const int sb_stop    = (iter_end < tile_end) ? (iter_end - tile_idx * nsb) : nsb;
        const bool is_partial = (sb_start > 0 || sb_stop < nsb);

        const int tn     = tile_idx / n_tiles_m;
        const int tm     = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 128;
        const int m_base = tm * 128;
        const uint4* x_base = x_pack + static_cast<size_t>(m_base) * 9u;

        auto load_w_sb = [&](int sb_idx) __attribute__((always_inline)) {
            const size_t sb_off = static_cast<size_t>(sb_idx) * 144u;
            {
                const int gn = min(n_base + hdr_r, N - 1);
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(
                    w_raw + static_cast<size_t>(gn) * w_stride + sb_off));
                const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
                #pragma unroll
                for (int dg = 0; dg < 2; ++dg) {
                    const int g = hdr_h * 2 + dg;
                    uint8_t sc0, m0, sc1, m1;
                    unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                    smWdm[2 * g + 0][hdr_r] = __floats2half2_rn(dmf.x * static_cast<float>(sc0), -dmf.y * static_cast<float>(m0));
                    smWdm[2 * g + 1][hdr_r] = __floats2half2_rn(dmf.x * static_cast<float>(sc1), -dmf.y * static_cast<float>(m1));
                }
            }
            #pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r  = r0 + w_r32;
                const int gn = min(n_base + r, N - 1);
                const uint4* q4p = reinterpret_cast<const uint4*>(
                    w_raw + static_cast<size_t>(gn) * w_stride + sb_off + 16u);
                const uint4 v = __ldg(&q4p[w_c8]);
                *reinterpret_cast<uint4*>(&smW[r][col_lo])     = make_uint4(
                    v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu, v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu);
                *reinterpret_cast<uint4*>(&smW[r][col_lo + 8]) = make_uint4(
                    (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu, (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu);
            }
        };

        float acc[2][8][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        auto compute_kh = [&](int kh_const) __attribute__((always_inline)) {
            uint32_t A0[4][4], A1[4][4];
            float2 w00[4], w01[4], w10[4], w11[4];
            #pragma unroll
            for (int boff = 0; boff < 4; ++boff) {
                const int kw = kh_const * 32 + boff * 8;
                tc_ldmatrix_x4(A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3], &smW[wr0 + (lane & 15)][kw + ((lane >> 4) << 2)]);
                tc_ldmatrix_x4(A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], &smW[wr1 + (lane & 15)][kw + ((lane >> 4) << 2)]);
                w00[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr0 + grp]);
                w01[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr0 + grp + 8]);
                w10[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr1 + grp]);
                w11[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr1 + grp + 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int xm = warp_m * 64 + nt * 8;
                #pragma unroll
                for (int boff = 0; boff < 4; ++boff) {
                    const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                    const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                    const float2 ds0  = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2][32])[boff]);
                    const float2 ds1  = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2 + 1][32])[boff]);
                    int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                    tc_mma_dual_m16n8k32_s8(c0, c1, c2, c3, c4, c5, c6, c7,
                                            A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3],
                                            A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], b0, b1);
                    acc[0][nt][0] = fmaf(w00[boff].y, ds0.y, fmaf(static_cast<float>(c0), w00[boff].x * ds0.x, acc[0][nt][0]));
                    acc[0][nt][1] = fmaf(w00[boff].y, ds1.y, fmaf(static_cast<float>(c1), w00[boff].x * ds1.x, acc[0][nt][1]));
                    acc[0][nt][2] = fmaf(w01[boff].y, ds0.y, fmaf(static_cast<float>(c2), w01[boff].x * ds0.x, acc[0][nt][2]));
                    acc[0][nt][3] = fmaf(w01[boff].y, ds1.y, fmaf(static_cast<float>(c3), w01[boff].x * ds1.x, acc[0][nt][3]));
                    acc[1][nt][0] = fmaf(w10[boff].y, ds0.y, fmaf(static_cast<float>(c4), w10[boff].x * ds0.x, acc[1][nt][0]));
                    acc[1][nt][1] = fmaf(w10[boff].y, ds1.y, fmaf(static_cast<float>(c5), w10[boff].x * ds1.x, acc[1][nt][1]));
                    acc[1][nt][2] = fmaf(w11[boff].y, ds0.y, fmaf(static_cast<float>(c6), w11[boff].x * ds0.x, acc[1][nt][2]));
                    acc[1][nt][3] = fmaf(w11[boff].y, ds1.y, fmaf(static_cast<float>(c7), w11[boff].x * ds1.x, acc[1][nt][3]));
                }
            }
        };

        uint4 rx[4];
        const uint4* xp_init = x_base + static_cast<size_t>(sb_start * 2) * x_kh_stride;
        load_w_sb(sb_start);
        ld_x(xp_init, rx);
        st_x(xp_init, rx);
        __syncthreads();

        for (int sb = sb_start; sb < sb_stop; ++sb) {
            const uint4* xp1 = x_base + static_cast<size_t>(sb * 2 + 1) * x_kh_stride;
            ld_x(xp1, rx);
            compute_kh(0);
            __syncthreads();
            st_x(xp1, rx);
            __syncthreads();

            const int sb_next = sb + 1;
            const uint4* xp_next = x_base + static_cast<size_t>(sb_next * 2) * x_kh_stride;
            if (sb_next < sb_stop) ld_x(xp_next, rx);
            compute_kh(1);
            __syncthreads();
            if (sb_next < sb_stop) {
                load_w_sb(sb_next);
                st_x(xp_next, rx);
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && sb_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = m_base + warp_m * 64 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0, v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1, v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if constexpr (ACCUM_Y) {
                        if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01; }
                        if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11; }
                    } else {
                        if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01; }
                        if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11; }
                    }
                } else {
                    if (r0 < N) { if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r0], v00); if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r0], v01); }
                    if (r1 < N) { if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r1], v10); if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r1], v11); }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
}

// 1c. Software-Pipelined Full-K Fused Gate + Up + SwiGLU/GeGLU -> Direct In-SMEM Packed Q8_1 Epilogue (56 KB SMEM, 0 spills!)
//     - Branchless min(n_base+(r&63), N-1) loads + unrolled kh=0/1 with rx[5] X-prefetch overlapped with IMMA compute,
//       then reuses smem (34.8 KB smOut[128][68], 0 bank conflicts!) to quantize directly into pack_out!
template <bool IS_GEGLU, bool PACK_OUT>
__global__ __launch_bounds__(256, 1)
void mmq_tc_q4_k_q8_1_fused_glu_128x128_fullk_kernel(const uint8_t* __restrict__ wg_raw,
                                                     const float* __restrict__ bg,
                                                     const uint8_t* __restrict__ wu_raw,
                                                     const float* __restrict__ bu,
                                                     const uint4* __restrict__ x_pack,
                                                     float* __restrict__ y,
                                                     uint4* __restrict__ pack_out,
                                                     int M, int M_pad, int N, int K, int n_tiles_m) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[68]    = reinterpret_cast<uint32_t (*)[68]>(smem);                   // 34,816 B (0..63=Gate, 64..127=Up)
    half2    (*smWdm)[128] = reinterpret_cast<half2 (*)[128]>(smem + 128 * 68);          //  4,096 B
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 68 + 1024); // 18,432 B

    const int nsb = K >> 8;
    if (nsb <= 0 || N <= 0) return;

    const int tile_idx = blockIdx.x;
    const int tn       = tile_idx / n_tiles_m;
    const int tm       = tile_idx - tn * n_tiles_m;
    const int n_base   = tn * 64;
    const int m_base   = tm * 128;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;  // 0..3 -> 16 Gate + same 16 Up rows
    const int warp_m = wid & 1;   // 0..1 -> 64 M-toks
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

    const int w_r32  = tid >> 3;
    const int w_c8   = tid & 7;
    const int w_g    = w_c8 >> 1;
    const int w_o    = (w_c8 & 1) << 2;
    const int col_lo = 16 * w_g + w_o;
    const int hdr_r  = tid >> 1;   // 0..127 (0..63=Gate, 64..127=Up)
    const int hdr_h  = tid & 1;

    uint4* smx4 = reinterpret_cast<uint4*>(smX);
    const size_t x_kh_stride = static_cast<size_t>(M_pad) * 9u;
    const uint4* x_base = x_pack + static_cast<size_t>(m_base) * 9u;

    auto ld_x = [&](const uint4* xp, uint4 rx[4]) __attribute__((always_inline)) {
        rx[0] = __ldg(&xp[tid + 0]);
        rx[1] = __ldg(&xp[tid + 256]);
        rx[2] = __ldg(&xp[tid + 512]);
        rx[3] = __ldg(&xp[tid + 768]);
    };
    auto st_x = [&](const uint4* xp, const uint4 rx[4]) __attribute__((always_inline)) {
        smx4[tid + 0]   = rx[0];
        smx4[tid + 256] = rx[1];
        smx4[tid + 512] = rx[2];
        smx4[tid + 768] = rx[3];
        if (tid < 128) smx4[tid + 1024] = __ldg(&xp[tid + 1024]);
    };
    auto load_w_sb = [&](int sb_idx) __attribute__((always_inline)) {
        const size_t sb_off = static_cast<size_t>(sb_idx) * 144u;
        {
            const uint8_t* wb = (hdr_r >= 64) ? wu_raw : wg_raw;
            const int gn = min(n_base + (hdr_r & 63), N - 1);
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb + static_cast<size_t>(gn) * w_stride + sb_off));
            const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
            #pragma unroll
            for (int dg = 0; dg < 2; ++dg) {
                const int g = hdr_h * 2 + dg;
                uint8_t sc0, m0, sc1, m1;
                unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                smWdm[2 * g + 0][hdr_r] = __floats2half2_rn(dmf.x * static_cast<float>(sc0), -dmf.y * static_cast<float>(m0));
                smWdm[2 * g + 1][hdr_r] = __floats2half2_rn(dmf.x * static_cast<float>(sc1), -dmf.y * static_cast<float>(m1));
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i * 32 + w_r32;
            const uint8_t* wb = (i >= 2) ? wu_raw : wg_raw;
            const int gn = min(n_base + (r & 63), N - 1);
            const uint4* q4p = reinterpret_cast<const uint4*>(wb + static_cast<size_t>(gn) * w_stride + sb_off + 16u);
            const uint4 v = __ldg(&q4p[w_c8]);
            *reinterpret_cast<uint4*>(&smW[r][col_lo])     = make_uint4(
                v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu, v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu);
            *reinterpret_cast<uint4*>(&smW[r][col_lo + 8]) = make_uint4(
                (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu, (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu);
        }
    };

    float acc[2][8][4]; // acc[0]=Gate, acc[1]=Up
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
        }

    const int wr0 = warp_n * 16;      // Gate 0..63
    const int wr1 = 64 + warp_n * 16; // Up   64..127
    auto compute_kh = [&](int kh_const) __attribute__((always_inline)) {
        uint32_t A0[4][4], A1[4][4];
        float2 w00[4], w01[4], w10[4], w11[4];
        #pragma unroll
        for (int boff = 0; boff < 4; ++boff) {
            const int kw = kh_const * 32 + boff * 8;
            tc_ldmatrix_x4(A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3], &smW[wr0 + (lane & 15)][kw + ((lane >> 4) << 2)]);
            tc_ldmatrix_x4(A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], &smW[wr1 + (lane & 15)][kw + ((lane >> 4) << 2)]);
            w00[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr0 + grp]);
            w01[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr0 + grp + 8]);
            w10[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr1 + grp]);
            w11[boff] = __half22float2(smWdm[kh_const * 4 + boff][wr1 + grp + 8]);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int xm = warp_m * 64 + nt * 8;
            #pragma unroll
            for (int boff = 0; boff < 4; ++boff) {
                const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                const float2 ds0  = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2][32])[boff]);
                const float2 ds1  = __half22float2(reinterpret_cast<const half2*>(&smX[xm + t4 * 2 + 1][32])[boff]);
                int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                tc_mma_dual_m16n8k32_s8(c0, c1, c2, c3, c4, c5, c6, c7,
                                        A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3],
                                        A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], b0, b1);
                acc[0][nt][0] = fmaf(w00[boff].y, ds0.y, fmaf(static_cast<float>(c0), w00[boff].x * ds0.x, acc[0][nt][0]));
                acc[0][nt][1] = fmaf(w00[boff].y, ds1.y, fmaf(static_cast<float>(c1), w00[boff].x * ds1.x, acc[0][nt][1]));
                acc[0][nt][2] = fmaf(w01[boff].y, ds0.y, fmaf(static_cast<float>(c2), w01[boff].x * ds0.x, acc[0][nt][2]));
                acc[0][nt][3] = fmaf(w01[boff].y, ds1.y, fmaf(static_cast<float>(c3), w01[boff].x * ds1.x, acc[0][nt][3]));
                acc[1][nt][0] = fmaf(w10[boff].y, ds0.y, fmaf(static_cast<float>(c4), w10[boff].x * ds0.x, acc[1][nt][0]));
                acc[1][nt][1] = fmaf(w10[boff].y, ds1.y, fmaf(static_cast<float>(c5), w10[boff].x * ds1.x, acc[1][nt][1]));
                acc[1][nt][2] = fmaf(w11[boff].y, ds0.y, fmaf(static_cast<float>(c6), w11[boff].x * ds0.x, acc[1][nt][2]));
                acc[1][nt][3] = fmaf(w11[boff].y, ds1.y, fmaf(static_cast<float>(c7), w11[boff].x * ds1.x, acc[1][nt][3]));
            }
        }
    };

    uint4 rx[4];
    load_w_sb(0);
    ld_x(x_base, rx);
    st_x(x_base, rx);
    __syncthreads();

    for (int sb = 0; sb < nsb; ++sb) {
        const uint4* xp1 = x_base + static_cast<size_t>(sb * 2 + 1) * x_kh_stride;
        ld_x(xp1, rx);
        compute_kh(0);
        __syncthreads();
        st_x(xp1, rx);
        __syncthreads();

        const int sb_next = sb + 1;
        const uint4* xp_next = x_base + static_cast<size_t>(sb_next * 2) * x_kh_stride;
        if (sb_next < nsb) ld_x(xp_next, rx);
        compute_kh(1);
        if (sb_next < nsb) {
            __syncthreads();
            load_w_sb(sb_next);
            st_x(xp_next, rx);
            __syncthreads();
        }
    }

    const int lr0 = warp_n * 16 + grp;
    const int lr1 = lr0 + 8;
    const int r0  = n_base + lr0;
    const int r1  = n_base + lr1;
    const float bg0 = (bg && r0 < N) ? bg[r0] : 0.0f;
    const float bg1 = (bg && r1 < N) ? bg[r1] : 0.0f;
    const float bu0 = (bu && r0 < N) ? bu[r0] : 0.0f;
    const float bu1 = (bu && r1 < N) ? bu[r1] : 0.0f;
    auto apply_glu = [](float g, float u) -> float {
        const float act = IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + __expf(-g)));
        return act * u;
    };

    if constexpr (PACK_OUT) {
        // Ensure all warps finished reading smX from kh=1 before reusing smem for smOut!
        __syncthreads();
        // Reuse smem (34,816 B <= 57,344 B; stride 68 eliminates all SMEM bank conflicts!) to quantize directly into pack_out!
        float (*smOut)[68] = reinterpret_cast<float (*)[68]>(smem);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int lc0 = warp_m * 64 + nt * 8 + t4 * 2;
            const int lc1 = lc0 + 1;
            const bool vm0 = (m_base + lc0) < M;
            const bool vm1 = (m_base + lc1) < M;
            smOut[lc0][lr0] = (vm0 && r0 < N) ? apply_glu(acc[0][nt][0] + bg0, acc[1][nt][0] + bu0) : 0.0f;
            smOut[lc1][lr0] = (vm1 && r0 < N) ? apply_glu(acc[0][nt][1] + bg0, acc[1][nt][1] + bu0) : 0.0f;
            smOut[lc0][lr1] = (vm0 && r1 < N) ? apply_glu(acc[0][nt][2] + bg1, acc[1][nt][2] + bu1) : 0.0f;
            smOut[lc1][lr1] = (vm1 && r1 < N) ? apply_glu(acc[0][nt][3] + bg1, acc[1][nt][3] + bu1) : 0.0f;
        }
        __syncthreads();
        const int kh_out = tn >> 1;         // 64 cols/tile -> 2 tiles per 128-elem K-half
        const int boff0  = (tn & 1) << 1;   // 0 or 2 (disjoint non-overlapping bytes & half2s!)
        for (int r = wid; r < 128; r += 8) {
            uint4*  dst_tok = pack_out + (static_cast<size_t>(kh_out) * static_cast<size_t>(M_pad) + static_cast<size_t>(m_base + r)) * 9u;
            int8_t* dst_q   = reinterpret_cast<int8_t*>(dst_tok);
            half2*  dst_ds  = reinterpret_cast<half2*>(dst_tok + 8);
            #pragma unroll
            for (int b2 = 0; b2 < 2; ++b2) {
                const float v    = smOut[r][b2 * 32 + lane];
                const float amax = warp_allreduce_max(fabsf(v));
                const float d    = amax * (1.0f / 127.0f);
                const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi           = max(-127, min(127, __float2int_rn(v * id)));
                dst_q[(boff0 + b2) * 32 + lane] = static_cast<int8_t>(qi);
                int sumi = qi;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sumi += __shfl_down_sync(0xffffffffu, sumi, off);
                if (lane == 0) dst_ds[boff0 + b2] = __floats2half2_rn(d, static_cast<float>(sumi) * d);
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = m_base + warp_m * 64 + nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            if (r0 < N) {
                if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = apply_glu(acc[0][nt][0] + bg0, acc[1][nt][0] + bu0);
                if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = apply_glu(acc[0][nt][1] + bg0, acc[1][nt][1] + bu0);
            }
            if (r1 < N) {
                if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = apply_glu(acc[0][nt][2] + bg1, acc[1][nt][2] + bu1);
                if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = apply_glu(acc[0][nt][3] + bg1, acc[1][nt][3] + bu1);
            }
        }
    }
}

// 1d. Fused Gate + Up + SwiGLU/GeGLU Q4_K x Q8_1 INT8-TC MMQ (64(N) x 128(M) x 256(K), 40 KB SMEM)
//     - Shares smX ONCE across both Gate (smW[0..63]) and Up (smW[64..127]) in the same CTA!
//     - Eliminates 2x intermediate F32 gate/up global writes + reads, zero cudaMemset, zero atomicAdd!
template <bool IS_GEGLU>
__global__ __launch_bounds__(256, 1)
void mmq_tc_q4_k_q8_1_fused_glu_64x128_kernel(const uint8_t* __restrict__ wg_raw,
                                              const float* __restrict__ bg,
                                              const uint8_t* __restrict__ wu_raw,
                                              const float* __restrict__ bu,
                                              const int8_t* __restrict__ x_q,
                                              const half* __restrict__ x_d,
                                              const half* __restrict__ x_s,
                                              float* __restrict__ y,
                                              int M, int N, int K) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem);                        // 18,432 B (0..63=gate, 64..127=up)
    half2    (*smWdm)[128] = reinterpret_cast<half2 (*)[128]>(smem + 128 * 36);               //  4,096 B
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 36 + 4 * 256);   // 18,432 B

    const int nsb    = K >> 8;
    const int nbk    = K >> 5;
    if (nsb <= 0) return;

    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int m_base = static_cast<int>(blockIdx.y) * 128;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;   // 0..3 -> 16 N-rows each (same 16 rows for gate & up!)
    const int warp_m = wid & 1;    // 0..1 -> 64 M-toks each (8 x 8)
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

    const int w_r64      = tid >> 2; // 0..63
    const int w_c4       = tid & 3;  // 0..3
    const int w_g0       = w_c4 >> 1;
    const int w_o_base   = (w_c4 & 1) << 2;
    const int w_hdr_row  = tid >> 1; // 0..127 (0..63=gate, 64..127=up)
    const int w_hdr_half = tid & 1;
    const int x_r32      = tid >> 3;
    const int x_c8       = tid & 7;

    float acc[2][8][4]; // acc[0] = Gate, acc[1] = Up
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
        }

    for (int sb = 0; sb < nsb; ++sb) {
        {
            const bool is_up = (w_hdr_row >= 64);
            const int  gn    = n_base + (w_hdr_row & 63);
            const int  g_base = w_hdr_half * 2;
            if (gn < N) {
                const uint8_t* wbase = is_up ? wu_raw : wg_raw;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(
                    wbase + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 144u));
                const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&hdr.x));
                #pragma unroll
                for (int dg = 0; dg < 2; ++dg) {
                    const int g = g_base + dg;
                    uint8_t sc0, m0, sc1, m1;
                    unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                    smWdm[2 * g + 0][w_hdr_row] = __floats2half2_rn(dmf.x * static_cast<float>(sc0), -dmf.y * static_cast<float>(m0));
                    smWdm[2 * g + 1][w_hdr_row] = __floats2half2_rn(dmf.x * static_cast<float>(sc1), -dmf.y * static_cast<float>(m1));
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 4; ++d) smWdm[2 * g_base + d][w_hdr_row] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int col_lo = 16 * w_g0 + w_o_base;
            const int col_hi = col_lo + 8;
            const int gn = n_base + w_r64;
            if (gn < N) {
                const size_t off_q = static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 144u + 16u + kh * 64u;
                const uint4 vg = __ldg(&reinterpret_cast<const uint4*>(wg_raw + off_q)[w_c4]);
                *reinterpret_cast<uint4*>(&smW[w_r64][col_lo]) = make_uint4(
                    vg.x & 0x0F0F0F0Fu, vg.y & 0x0F0F0F0Fu, vg.z & 0x0F0F0F0Fu, vg.w & 0x0F0F0F0Fu);
                *reinterpret_cast<uint4*>(&smW[w_r64][col_hi]) = make_uint4(
                    (vg.x >> 4) & 0x0F0F0F0Fu, (vg.y >> 4) & 0x0F0F0F0Fu, (vg.z >> 4) & 0x0F0F0F0Fu, (vg.w >> 4) & 0x0F0F0F0Fu);
                const uint4 vu = __ldg(&reinterpret_cast<const uint4*>(wu_raw + off_q)[w_c4]);
                *reinterpret_cast<uint4*>(&smW[64 + w_r64][col_lo]) = make_uint4(
                    vu.x & 0x0F0F0F0Fu, vu.y & 0x0F0F0F0Fu, vu.z & 0x0F0F0F0Fu, vu.w & 0x0F0F0F0Fu);
                *reinterpret_cast<uint4*>(&smW[64 + w_r64][col_hi]) = make_uint4(
                    (vu.x >> 4) & 0x0F0F0F0Fu, (vu.y >> 4) & 0x0F0F0F0Fu, (vu.z >> 4) & 0x0F0F0F0Fu, (vu.w >> 4) & 0x0F0F0F0Fu);
            } else {
                *reinterpret_cast<uint4*>(&smW[w_r64][col_lo])      = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[w_r64][col_hi])      = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[64 + w_r64][col_lo]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[64 + w_r64][col_hi]) = make_uint4(0, 0, 0, 0);
            }

            const int b_base = sb * 8 + kh * 4;
            #pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 32) {
                const int r  = r0 + x_r32;
                const int gm = m_base + r;
                if (gm < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(b_base) * 32u);
                    *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = __ldg(&xp[x_c8]);
                    if (x_c8 < 4) {
                        const int b_idx = b_base + x_c8;
                        const half d_v = __ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + b_idx]);
                        const half s_v = x_s ? __ldg(&x_s[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + b_idx]) : __float2half(0.0f);
                        reinterpret_cast<half2*>(&smX[r][32])[x_c8] = __halves2half2(d_v, s_v);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = make_uint4(0, 0, 0, 0);
                    if (x_c8 < 4) {
                        reinterpret_cast<half2*>(&smX[r][32])[x_c8] = __floats2half2_rn(0.0f, 0.0f);
                    }
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int boff = 0; boff < 4; ++boff) {
                const int dm_idx = kh * 4 + boff;
                const int k_w    = boff * 8;
                const int wr0    = warp_n * 16;      // Gate rows 0..63
                const int wr1    = 64 + warp_n * 16; // Up   rows 64..127 (exact same output rows!)
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                tc_ldmatrix_x4(a00, a01, a02, a03, &smW[wr0 + (lane & 15)][k_w + ((lane >> 4) << 2)]);
                tc_ldmatrix_x4(a10, a11, a12, a13, &smW[wr1 + (lane & 15)][k_w + ((lane >> 4) << 2)]);
                const float2 w00 = __half22float2(smWdm[dm_idx][wr0 + grp]);
                const float2 w01 = __half22float2(smWdm[dm_idx][wr0 + grp + 8]);
                const float2 w10 = __half22float2(smWdm[dm_idx][wr1 + grp]);
                const float2 w11 = __half22float2(smWdm[dm_idx][wr1 + grp + 8]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int xm_base = warp_m * 64 + nt * 8;
                    const uint32_t b0_reg = smX[xm_base + grp][boff * 8 + t4];
                    const uint32_t b1_reg = smX[xm_base + grp][boff * 8 + t4 + 4];
                    const float2 ds0 = __half22float2(reinterpret_cast<const half2*>(&smX[xm_base + t4 * 2][32])[boff]);
                    const float2 ds1 = __half22float2(reinterpret_cast<const half2*>(&smX[xm_base + t4 * 2 + 1][32])[boff]);

                    int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                    tc_mma_dual_m16n8k32_s8(c0, c1, c2, c3, c4, c5, c6, c7,
                                            a00, a01, a02, a03, a10, a11, a12, a13, b0_reg, b1_reg);

                    acc[0][nt][0] = fmaf(w00.y, ds0.y, fmaf(static_cast<float>(c0), w00.x * ds0.x, acc[0][nt][0]));
                    acc[0][nt][1] = fmaf(w00.y, ds1.y, fmaf(static_cast<float>(c1), w00.x * ds1.x, acc[0][nt][1]));
                    acc[0][nt][2] = fmaf(w01.y, ds0.y, fmaf(static_cast<float>(c2), w01.x * ds0.x, acc[0][nt][2]));
                    acc[0][nt][3] = fmaf(w01.y, ds1.y, fmaf(static_cast<float>(c3), w01.x * ds1.x, acc[0][nt][3]));
                    acc[1][nt][0] = fmaf(w10.y, ds0.y, fmaf(static_cast<float>(c4), w10.x * ds0.x, acc[1][nt][0]));
                    acc[1][nt][1] = fmaf(w10.y, ds1.y, fmaf(static_cast<float>(c5), w10.x * ds1.x, acc[1][nt][1]));
                    acc[1][nt][2] = fmaf(w11.y, ds0.y, fmaf(static_cast<float>(c6), w11.x * ds0.x, acc[1][nt][2]));
                    acc[1][nt][3] = fmaf(w11.y, ds1.y, fmaf(static_cast<float>(c7), w11.x * ds1.x, acc[1][nt][3]));
                }
            }
            __syncthreads();
        }
    }

    const int r0 = n_base + warp_n * 16 + grp;
    const int r1 = r0 + 8;
    const float bg0 = (bg && r0 < N) ? bg[r0] : 0.0f;
    const float bg1 = (bg && r1 < N) ? bg[r1] : 0.0f;
    const float bu0 = (bu && r0 < N) ? bu[r0] : 0.0f;
    const float bu1 = (bu && r1 < N) ? bu[r1] : 0.0f;
    auto apply_glu = [](float g, float u) -> float {
        const float act = IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + __expf(-g)));
        return act * u;
    };
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = m_base + warp_m * 64 + nt * 8 + t4 * 2;
        const int c1 = c0 + 1;
        if (r0 < N) {
            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = apply_glu(acc[0][nt][0] + bg0, acc[1][nt][0] + bu0);
            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = apply_glu(acc[0][nt][1] + bg0, acc[1][nt][1] + bu0);
        }
        if (r1 < N) {
            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = apply_glu(acc[0][nt][2] + bg1, acc[1][nt][2] + bu1);
            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = apply_glu(acc[0][nt][3] + bg1, acc[1][nt][3] + bu1);
        }
    }
}

// 2. Q6_K (210B/256) x Q8_1 Stream-K 128(N) x BM(M in {64, 128}) x 256(K) INT8 TensorCore MMQ
//    - BM=128: __launch_bounds__(256, 1) -> ZERO register spills (39 KB SMEM)
//    - BM=64:  __launch_bounds__(256, 2) -> ZERO register spills + 2 CTAs/SM (30 KB SMEM)
template <int BM>
__device__ __forceinline__ void mmq_tc_q6_k_q8_1_streamk_impl(const uint8_t* __restrict__ w_raw,
                                                              const int8_t* __restrict__ x_q,
                                                              const half* __restrict__ x_d,
                                                              float* __restrict__ y,
                                                              const float* __restrict__ bias,
                                                              int M,
                                                              int N,
                                                              int K,
                                                              int n_tiles_m,
                                                              int n_full_tiles,
                                                              int total_iters,
                                                              bool accumulate_into_y) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int NT = BM / 16;

    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem);                        // 18,432 B
    uint32_t (*smWsc)[128] = reinterpret_cast<uint32_t (*)[128]>(smem + 128 * 36);            //  2,048 B (4 words x 128 rows)
    float*    smWd         = reinterpret_cast<float*>(smem + 128 * 36 + 512);                 //    512 B
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 36 + 640);       // BM*144 B

    const int nsb    = K >> 8;
    const int nbk    = K >> 5;
    const int cid    = blockIdx.x;
    if (nsb <= 0) return;

    // Hybrid Data-Parallel + Tail Stream-K:
    //   - CTAs [0 .. n_full_tiles - 1] execute 1 full unsplit tile (ZERO atomicAdd, direct store!)
    //   - Tail CTAs [n_full_tiles .. gridDim.x - 1] Stream-K balance ONLY the remaining tail tiles.
    int iter_begin, iter_end;
    if (cid < n_full_tiles) {
        iter_begin = cid * nsb;
        iter_end   = iter_begin + nsb;
    } else {
        const int sk_ctas  = gridDim.x - n_full_tiles;
        const int sk_cid   = cid - n_full_tiles;
        const int sk_base  = n_full_tiles * nsb;
        const int sk_iters = total_iters - sk_base;
        if (sk_ctas <= 0 || sk_iters <= 0) return;
        iter_begin = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid) * sk_iters) / sk_ctas);
        iter_end   = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid + 1) * sk_iters) / sk_ctas);
    }
    if (iter_begin >= iter_end) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 210u;

    const int w_r32       = tid >> 3; // 0..31 (32 rows/pass across 256 threads)
    const int w_l4        = tid & 7;  // 0..7
    const int x_r32       = tid >> 3; // 0..31
    const int x_c8        = tid & 7;  // 0..7 (8 x 16B = 128B coalesced!)

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx = cur_iter / nsb;
        const int sb_start = cur_iter - tile_idx * nsb;
        const int tile_end = (tile_idx + 1) * nsb;
        const int sb_stop  = (iter_end < tile_end) ? (iter_end - tile_idx * nsb) : nsb;
        const bool is_partial = (sb_start > 0 || sb_stop < nsb);

        const int tn = tile_idx / n_tiles_m;
        const int tm = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 128;
        const int m_base = tm * BM;

        float acc[2][NT][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        for (int sb = sb_start; sb < sb_stop; ++sb) {
            {
                const int r  = tid >> 1;
                const int h  = tid & 1;
                const int gn = n_base + r;
                if (gn < N) {
                    const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 210u;
                    smWsc[h * 2 + 0][r] = tc_ld_u32_from_u16(bp + 192 + h * 8);
                    smWsc[h * 2 + 1][r] = tc_ld_u32_from_u16(bp + 192 + h * 8 + 4);
                    if (h == 0) {
                        const uint16_t d_bits = __ldg(reinterpret_cast<const uint16_t*>(bp + 208));
                        smWd[r] = __half2float(*reinterpret_cast<const half*>(&d_bits));
                    }
                } else {
                    smWsc[h * 2 + 0][r] = 0;
                    smWsc[h * 2 + 1][r] = 0;
                    if (h == 0) smWd[r] = 0.0f;
                }
            }

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int r0 = 0; r0 < 128; r0 += 32) {
                    const int r  = r0 + w_r32;
                    const int gn = n_base + r;
                    if (gn < N) {
                        const uint8_t* bp   = w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 210u;
                        const uint8_t* ql_p = bp + kh * 64 + w_l4 * 4;
                        const uint8_t* qh_p = bp + 128 + kh * 32 + w_l4 * 4;
                        const uint32_t ql0 = tc_ld_u32_from_u16(ql_p);
                        const uint32_t ql1 = tc_ld_u32_from_u16(ql_p + 32);
                        const uint32_t qh  = tc_ld_u32_from_u16(qh_p);
                        const uint32_t p1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
                        const uint32_t p2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
                        const uint32_t p3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
                        const uint32_t p4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
                        smW[r][w_l4 +  0] = ((p1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        smW[r][w_l4 +  8] = ((p2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        smW[r][w_l4 + 16] = ((p3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        smW[r][w_l4 + 24] = ((p4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                    } else {
                        smW[r][w_l4 +  0] = 0;
                        smW[r][w_l4 +  8] = 0;
                        smW[r][w_l4 + 16] = 0;
                        smW[r][w_l4 + 24] = 0;
                    }
                }
                const int b_base = sb * 8 + kh * 4;
                #pragma unroll
                for (int r0 = 0; r0 < BM; r0 += 32) {
                    const int r  = r0 + x_r32;
                    const int gm = m_base + r;
                    if (gm < M) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(b_base) * 32u);
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = __ldg(&xp[x_c8]);
                        if (x_c8 < 4) {
                            reinterpret_cast<half*>(&smX[r][32])[x_c8] =
                                __ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + b_base + x_c8]);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = make_uint4(0, 0, 0, 0);
                        if (x_c8 < 4) {
                            reinterpret_cast<half*>(&smX[r][32])[x_c8] = __float2half(0.0f);
                        }
                    }
                }
                __syncthreads();

                const int wr0 = warp_n * 32;
                const int wr1 = wr0 + 16;
                const float wd00 = smWd[wr0 + grp];
                const float wd01 = smWd[wr0 + grp + 8];
                const float wd10 = smWd[wr1 + grp];
                const float wd11 = smWd[wr1 + grp + 8];

                const uint32_t sw0_00 = smWsc[kh * 2 + 0][wr0 + grp],     sw1_00 = smWsc[kh * 2 + 1][wr0 + grp];
                const uint32_t sw0_01 = smWsc[kh * 2 + 0][wr0 + grp + 8], sw1_01 = smWsc[kh * 2 + 1][wr0 + grp + 8];
                const uint32_t sw0_10 = smWsc[kh * 2 + 0][wr1 + grp],     sw1_10 = smWsc[kh * 2 + 1][wr1 + grp];
                const uint32_t sw0_11 = smWsc[kh * 2 + 0][wr1 + grp + 8], sw1_11 = smWsc[kh * 2 + 1][wr1 + grp + 8];

                #pragma unroll 1
                for (int boff = 0; boff < 4; ++boff) {
                    const int k_w = boff * 8;
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    tc_ldmatrix_x4(a00, a01, a02, a03, &smW[wr0 + (lane & 15)][k_w + ((lane >> 4) << 2)]);
                    tc_ldmatrix_x4(a10, a11, a12, a13, &smW[wr1 + (lane & 15)][k_w + ((lane >> 4) << 2)]);
                    const uint32_t pw00 = (boff < 2) ? sw0_00 : sw1_00;
                    const uint32_t pw01 = (boff < 2) ? sw0_01 : sw1_01;
                    const uint32_t pw10 = (boff < 2) ? sw0_10 : sw1_10;
                    const uint32_t pw11 = (boff < 2) ? sw0_11 : sw1_11;
                    const int sh_a = ((boff & 1) == 0) ? 24 : 8;
                    const int sh_b = sh_a - 8;
                    const int32_t s00a = static_cast<int32_t>(pw00 << sh_a) >> 24;
                    const int32_t s00b = static_cast<int32_t>(pw00 << sh_b) >> 24;
                    const int32_t s01a = static_cast<int32_t>(pw01 << sh_a) >> 24;
                    const int32_t s01b = static_cast<int32_t>(pw01 << sh_b) >> 24;
                    const int32_t s10a = static_cast<int32_t>(pw10 << sh_a) >> 24;
                    const int32_t s10b = static_cast<int32_t>(pw10 << sh_b) >> 24;
                    const int32_t s11a = static_cast<int32_t>(pw11 << sh_a) >> 24;
                    const int32_t s11b = static_cast<int32_t>(pw11 << sh_b) >> 24;

                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int xm_base = warp_m * (BM / 2) + nt * 8;
                        const uint32_t b0_reg = smX[xm_base + grp][boff * 8 + t4];
                        const uint32_t b1_reg = smX[xm_base + grp][boff * 8 + t4 + 4];
                        const float xd0 = __half2float(reinterpret_cast<const half*>(&smX[xm_base + t4 * 2][32])[boff]);
                        const float xd1 = __half2float(reinterpret_cast<const half*>(&smX[xm_base + t4 * 2 + 1][32])[boff]);

                        int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                        tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, a00, a01, a10, a11, b0_reg);
                        int32_t v0 = c0 * s00a, v1 = c1 * s00a, v2 = c2 * s01a, v3 = c3 * s01a;
                        int32_t v4 = c4 * s10a, v5 = c5 * s10a, v6 = c6 * s11a, v7 = c7 * s11a;

                        tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, a02, a03, a12, a13, b1_reg);
                        v0 += c0 * s00b; v1 += c1 * s00b; v2 += c2 * s01b; v3 += c3 * s01b;
                        v4 += c4 * s10b; v5 += c5 * s10b; v6 += c6 * s11b; v7 += c7 * s11b;

                        acc[0][nt][0] = fmaf(static_cast<float>(v0), xd0 * wd00, acc[0][nt][0]);
                        acc[0][nt][1] = fmaf(static_cast<float>(v1), xd1 * wd00, acc[0][nt][1]);
                        acc[0][nt][2] = fmaf(static_cast<float>(v2), xd0 * wd01, acc[0][nt][2]);
                        acc[0][nt][3] = fmaf(static_cast<float>(v3), xd1 * wd01, acc[0][nt][3]);
                        acc[1][nt][0] = fmaf(static_cast<float>(v4), xd0 * wd10, acc[1][nt][0]);
                        acc[1][nt][1] = fmaf(static_cast<float>(v5), xd1 * wd10, acc[1][nt][1]);
                        acc[1][nt][2] = fmaf(static_cast<float>(v6), xd0 * wd11, acc[1][nt][2]);
                        acc[1][nt][3] = fmaf(static_cast<float>(v7), xd1 * wd11, acc[1][nt][3]);
                    }
                }
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && sb_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int c0 = m_base + warp_m * (BM / 2) + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
}

__global__ __launch_bounds__(256, 1)
void mmq_tc_q6_k_q8_1_128x128_streamk_kernel(const uint8_t* __restrict__ w_raw,
                                             const int8_t* __restrict__ x_q,
                                             const half* __restrict__ x_d,
                                             float* __restrict__ y,
                                             const float* __restrict__ bias,
                                             int M, int N, int K,
                                             int n_tiles_m, int n_full_tiles, int total_iters, bool accumulate_into_y) {
    mmq_tc_q6_k_q8_1_streamk_impl<128>(w_raw, x_q, x_d, y, bias, M, N, K, n_tiles_m, n_full_tiles, total_iters, accumulate_into_y);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 1)
#endif
void mmq_tc_q6_k_q8_1_128x64_streamk_kernel(const uint8_t* __restrict__ w_raw,
                                            const int8_t* __restrict__ x_q,
                                            const half* __restrict__ x_d,
                                            float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            int M, int N, int K,
                                            int n_tiles_m, int n_full_tiles, int total_iters, bool accumulate_into_y) {
    mmq_tc_q6_k_q8_1_streamk_impl<64>(w_raw, x_q, x_d, y, bias, M, N, K, n_tiles_m, n_full_tiles, total_iters, accumulate_into_y);
}

// 2a. High-Occupancy 2-CTA/SM Zero-Spill Q6_K (210B/256) x Q8_1 INT8-TC MMQ: 64(N) x 128(M) x 256(K), 28.9 KB SMEM
//     - 2(N) x 4(M) warps -> 32 accum regs/thread -> <= 125 regs, 0 spills, 2 CTAs/SM, fully unrolled boff=0..3,
//       1D tm-inner Hybrid Data-Parallel + Tail Stream-K.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 1)
#endif
void mmq_tc_q6_k_q8_1_64x128_streamk_kernel(const uint8_t* __restrict__ w_raw,
                                            const int8_t* __restrict__ x_q,
                                            const half* __restrict__ x_d,
                                            float* __restrict__ y,
                                            const float* __restrict__ bias,
                                            int M, int N, int K,
                                            int n_tiles_m, int n_full_tiles, int total_iters, bool accumulate_into_y) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[36]   = reinterpret_cast<uint32_t (*)[36]>(smem);                //  9,216 B
    uint32_t (*smWsc)[64] = reinterpret_cast<uint32_t (*)[64]>(smem + 64 * 36);      //  1,024 B
    float*    smWd        = reinterpret_cast<float*>(smem + 64 * 36 + 256);          //    256 B
    uint32_t (*smX)[36]   = reinterpret_cast<uint32_t (*)[36]>(smem + 64 * 36 + 320);// 18,432 B

    const int nsb = K >> 8;
    const int nbk = K >> 5;
    const int cid = blockIdx.x;
    if (nsb <= 0) return;

    int iter_begin, iter_end;
    if (cid < n_full_tiles) {
        iter_begin = cid * nsb;
        iter_end   = iter_begin + nsb;
    } else {
        const int sk_ctas  = gridDim.x - n_full_tiles;
        const int sk_cid   = cid - n_full_tiles;
        const int sk_base  = n_full_tiles * nsb;
        const int sk_iters = total_iters - sk_base;
        if (sk_ctas <= 0 || sk_iters <= 0) return;
        iter_begin = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid) * sk_iters) / sk_ctas);
        iter_end   = sk_base + static_cast<int>((static_cast<int64_t>(sk_cid + 1) * sk_iters) / sk_ctas);
    }
    if (iter_begin >= iter_end) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 2;
    const int warp_m = wid & 3;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 210u;

    const int w_r32 = tid >> 3;
    const int w_l4  = tid & 7;
    const int x_r32 = tid >> 3;
    const int x_c8  = tid & 7;

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx   = cur_iter / nsb;
        const int sb_start   = cur_iter - tile_idx * nsb;
        const int tile_end   = (tile_idx + 1) * nsb;
        const int sb_stop    = (iter_end < tile_end) ? (iter_end - tile_idx * nsb) : nsb;
        const bool is_partial = (sb_start > 0 || sb_stop < nsb);

        const int tn     = tile_idx / n_tiles_m;
        const int tm     = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 64;
        const int m_base = tm * 128;

        float acc[2][4][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        for (int sb = sb_start; sb < sb_stop; ++sb) {
            if (tid < 128) {
                const int r  = tid >> 1;
                const int h  = tid & 1;
                const int gn = n_base + r;
                if (gn < N) {
                    const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 210u;
                    smWsc[h * 2 + 0][r] = tc_ld_u32_from_u16(bp + 192 + h * 8);
                    smWsc[h * 2 + 1][r] = tc_ld_u32_from_u16(bp + 192 + h * 8 + 4);
                    if (h == 0) {
                        const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(bp + 208));
                        smWd[r] = __half2float(*reinterpret_cast<const half*>(&db));
                    }
                } else {
                    smWsc[h * 2 + 0][r] = 0;
                    smWsc[h * 2 + 1][r] = 0;
                    if (h == 0) smWd[r] = 0.0f;
                }
            }

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                #pragma unroll
                for (int r0 = 0; r0 < 64; r0 += 32) {
                    const int r  = r0 + w_r32;
                    const int gn = n_base + r;
                    if (gn < N) {
                        const uint8_t* bp   = w_raw + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(sb) * 210u;
                        const uint8_t* ql_p = bp + kh * 64 + w_l4 * 4;
                        const uint8_t* qh_p = bp + 128 + kh * 32 + w_l4 * 4;
                        const uint32_t ql0  = tc_ld_u32_from_u16(ql_p);
                        const uint32_t ql1  = tc_ld_u32_from_u16(ql_p + 32);
                        const uint32_t qh   = tc_ld_u32_from_u16(qh_p);
                        const uint32_t p1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
                        const uint32_t p2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
                        const uint32_t p3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
                        const uint32_t p4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);
                        smW[r][w_l4 +  0] = ((p1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        smW[r][w_l4 +  8] = ((p2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        smW[r][w_l4 + 16] = ((p3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        smW[r][w_l4 + 24] = ((p4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                    } else {
                        smW[r][w_l4 +  0] = 0;
                        smW[r][w_l4 +  8] = 0;
                        smW[r][w_l4 + 16] = 0;
                        smW[r][w_l4 + 24] = 0;
                    }
                }

                const int b_base = sb * 8 + kh * 4;
                #pragma unroll
                for (int r0 = 0; r0 < 128; r0 += 32) {
                    const int r  = r0 + x_r32;
                    const int gm = m_base + r;
                    if (gm < M) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(b_base) * 32u);
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = __ldg(&xp[x_c8]);
                        if (x_c8 < 4) {
                            reinterpret_cast<half*>(&smX[r][32])[x_c8] =
                                __ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(nbk) + b_base + x_c8]);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&smX[r][x_c8 * 4]) = make_uint4(0, 0, 0, 0);
                        if (x_c8 < 4) reinterpret_cast<half*>(&smX[r][32])[x_c8] = __float2half(0.0f);
                    }
                }
                __syncthreads();

                const int wr0 = warp_n * 32;
                const int wr1 = wr0 + 16;
                const float wd00 = smWd[wr0 + grp], wd01 = smWd[wr0 + grp + 8];
                const float wd10 = smWd[wr1 + grp], wd11 = smWd[wr1 + grp + 8];
                const uint32_t sw0_00 = smWsc[kh * 2 + 0][wr0 + grp],     sw1_00 = smWsc[kh * 2 + 1][wr0 + grp];
                const uint32_t sw0_01 = smWsc[kh * 2 + 0][wr0 + grp + 8], sw1_01 = smWsc[kh * 2 + 1][wr0 + grp + 8];
                const uint32_t sw0_10 = smWsc[kh * 2 + 0][wr1 + grp],     sw1_10 = smWsc[kh * 2 + 1][wr1 + grp];
                const uint32_t sw0_11 = smWsc[kh * 2 + 0][wr1 + grp + 8], sw1_11 = smWsc[kh * 2 + 1][wr1 + grp + 8];

                #pragma unroll
                for (int boff = 0; boff < 4; ++boff) {
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    tc_ldmatrix_x4(a00, a01, a02, a03, &smW[wr0 + (lane & 15)][boff * 8 + ((lane >> 4) << 2)]);
                    tc_ldmatrix_x4(a10, a11, a12, a13, &smW[wr1 + (lane & 15)][boff * 8 + ((lane >> 4) << 2)]);
                    const uint32_t pw00 = (boff < 2) ? sw0_00 : sw1_00;
                    const uint32_t pw01 = (boff < 2) ? sw0_01 : sw1_01;
                    const uint32_t pw10 = (boff < 2) ? sw0_10 : sw1_10;
                    const uint32_t pw11 = (boff < 2) ? sw0_11 : sw1_11;
                    const int sh_a = ((boff & 1) == 0) ? 24 : 8;
                    const int sh_b = sh_a - 8;
                    const int32_t s00a = static_cast<int32_t>(pw00 << sh_a) >> 24, s00b = static_cast<int32_t>(pw00 << sh_b) >> 24;
                    const int32_t s01a = static_cast<int32_t>(pw01 << sh_a) >> 24, s01b = static_cast<int32_t>(pw01 << sh_b) >> 24;
                    const int32_t s10a = static_cast<int32_t>(pw10 << sh_a) >> 24, s10b = static_cast<int32_t>(pw10 << sh_b) >> 24;
                    const int32_t s11a = static_cast<int32_t>(pw11 << sh_a) >> 24, s11b = static_cast<int32_t>(pw11 << sh_b) >> 24;

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int xm = warp_m * 32 + nt * 8;
                        const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                        const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                        const float xd0 = __half2float(reinterpret_cast<const half*>(&smX[xm + t4 * 2][32])[boff]);
                        const float xd1 = __half2float(reinterpret_cast<const half*>(&smX[xm + t4 * 2 + 1][32])[boff]);
                        int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                        tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, a00, a01, a10, a11, b0);
                        int32_t v0 = c0 * s00a, v1 = c1 * s00a, v2 = c2 * s01a, v3 = c3 * s01a;
                        int32_t v4 = c4 * s10a, v5 = c5 * s10a, v6 = c6 * s11a, v7 = c7 * s11a;

                        tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, a02, a03, a12, a13, b1);
                        v0 += c0 * s00b; v1 += c1 * s00b; v2 += c2 * s01b; v3 += c3 * s01b;
                        v4 += c4 * s10b; v5 += c5 * s10b; v6 += c6 * s11b; v7 += c7 * s11b;

                        acc[0][nt][0] = fmaf(static_cast<float>(v0), xd0 * wd00, acc[0][nt][0]);
                        acc[0][nt][1] = fmaf(static_cast<float>(v1), xd1 * wd00, acc[0][nt][1]);
                        acc[0][nt][2] = fmaf(static_cast<float>(v2), xd0 * wd01, acc[0][nt][2]);
                        acc[0][nt][3] = fmaf(static_cast<float>(v3), xd1 * wd01, acc[0][nt][3]);
                        acc[1][nt][0] = fmaf(static_cast<float>(v4), xd0 * wd10, acc[1][nt][0]);
                        acc[1][nt][1] = fmaf(static_cast<float>(v5), xd1 * wd10, acc[1][nt][1]);
                        acc[1][nt][2] = fmaf(static_cast<float>(v6), xd0 * wd11, acc[1][nt][2]);
                        acc[1][nt][3] = fmaf(static_cast<float>(v7), xd1 * wd11, acc[1][nt][3]);
                    }
                }
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && sb_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = m_base + warp_m * 32 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
}

// 2b-dp. Software-Pipelined Pure-DP Full-K 128(N) x 128(M) x 256(K) Q6_K x Q8_1 INT8-TC MMQ (0 spills!)
//        Branchless min(n_base+r, N-1) weight loads + unrolled kh=0/1 with rx[5] X-prefetch overlapped with IMMA compute!
template <bool ACCUM_Y>
__global__ __launch_bounds__(256, 1)
void mmq_tc_q6_k_q8_1_128x128_fullk_dp_kernel(const uint8_t* __restrict__ w_raw,
                                              const uint4* __restrict__ x_pack,
                                              float* __restrict__ y,
                                              const float* __restrict__ bias,
                                              int M, int M_pad, int N, int K, int n_tiles_m) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[68]    = reinterpret_cast<uint32_t (*)[68]>(smem);
    uint32_t (*smWsc)[128] = reinterpret_cast<uint32_t (*)[128]>(smem + 128 * 68);
    float*    smWd         = reinterpret_cast<float*>(smem + 128 * 68 + 512);
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 68 + 640);

    const int nsb = K >> 8;
    if (nsb <= 0 || N <= 0) return;

    const int tile_idx = blockIdx.x;
    const int tn       = tile_idx / n_tiles_m;
    const int tm       = tile_idx - tn * n_tiles_m;
    const int n_base   = tn * 128;
    const int m_base   = tm * 128;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 210u;

    const int qh_lane = 8 * (lane >> 4) + (lane & 7);
    const int qh_sh   = (lane & 8) >> 2;
    const int kq0     = 2 * lane - (lane & 15);
    const int kq1     = kq0 + 16;

    uint4* smx4 = reinterpret_cast<uint4*>(smX);
    const size_t x_kh_stride = static_cast<size_t>(M_pad) * 9u;
    const uint4* x_base = x_pack + static_cast<size_t>(m_base) * 9u;

    auto ld_x = [&](const uint4* xp, uint4 rx[5]) __attribute__((always_inline)) {
        rx[0] = __ldg(&xp[tid + 0]);
        rx[1] = __ldg(&xp[tid + 256]);
        rx[2] = __ldg(&xp[tid + 512]);
        rx[3] = __ldg(&xp[tid + 768]);
        if (tid < 128) rx[4] = __ldg(&xp[tid + 1024]);
    };
    auto st_x = [&](const uint4 rx[5]) __attribute__((always_inline)) {
        smx4[tid + 0]   = rx[0];
        smx4[tid + 256] = rx[1];
        smx4[tid + 512] = rx[2];
        smx4[tid + 768] = rx[3];
        if (tid < 128) smx4[tid + 1024] = rx[4];
    };
    auto load_w_sb = [&](int sb_idx) __attribute__((always_inline)) {
        const size_t sb_off = static_cast<size_t>(sb_idx) * 210u;
        {
            const int r  = tid >> 1;
            const int h  = tid & 1;
            const int gn = min(n_base + r, N - 1);
            const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_stride + sb_off;
            smWsc[h * 2 + 0][r] = tc_ld_u32_from_u16(bp + 192 + h * 8);
            smWsc[h * 2 + 1][r] = tc_ld_u32_from_u16(bp + 192 + h * 8 + 4);
            if (h == 0) {
                const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(bp + 208));
                smWd[r] = __half2float(*reinterpret_cast<const half*>(&db));
            }
        }
        #pragma unroll
        for (int r0 = 0; r0 < 128; r0 += 8) {
            const int r  = r0 + wid;
            const int gn = min(n_base + r, N - 1);
            const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_stride + sb_off;
            const uint32_t ql  = tc_ld_u32_from_u16(bp + lane * 4);
            const uint32_t qh  = tc_ld_u32_from_u16(bp + 128 + qh_lane * 4);
            const uint32_t ql0 = (ql >> 0) & 0x0F0F0F0Fu;
            const uint32_t ql1 = (ql >> 4) & 0x0F0F0F0Fu;
            const uint32_t qh0 = ((qh >> qh_sh) << 4) & 0x30303030u;
            const uint32_t qh1 =  (qh >> qh_sh)       & 0x30303030u;
            smW[r][kq0] = __vsub4(ql0 | qh0, 0x20202020u);
            smW[r][kq1] = __vsub4(ql1 | qh1, 0x20202020u);
        }
    };

    float acc[2][8][4];
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
        }

    const int wr0 = warp_n * 32;
    const int wr1 = wr0 + 16;
    auto compute_kh = [&](int kh_const) __attribute__((always_inline)) {
        const float wd00 = smWd[wr0 + grp], wd01 = smWd[wr0 + grp + 8];
        const float wd10 = smWd[wr1 + grp], wd11 = smWd[wr1 + grp + 8];
        const uint32_t sw0_00 = smWsc[kh_const * 2 + 0][wr0 + grp],     sw1_00 = smWsc[kh_const * 2 + 1][wr0 + grp];
        const uint32_t sw0_01 = smWsc[kh_const * 2 + 0][wr0 + grp + 8], sw1_01 = smWsc[kh_const * 2 + 1][wr0 + grp + 8];
        const uint32_t sw0_10 = smWsc[kh_const * 2 + 0][wr1 + grp],     sw1_10 = smWsc[kh_const * 2 + 1][wr1 + grp];
        const uint32_t sw0_11 = smWsc[kh_const * 2 + 0][wr1 + grp + 8], sw1_11 = smWsc[kh_const * 2 + 1][wr1 + grp + 8];

        uint32_t A0[4][4], A1[4][4];
        #pragma unroll
        for (int boff = 0; boff < 4; ++boff) {
            const int kw = kh_const * 32 + boff * 8;
            tc_ldmatrix_x4(A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3], &smW[wr0 + (lane & 15)][kw + ((lane >> 4) << 2)]);
            tc_ldmatrix_x4(A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], &smW[wr1 + (lane & 15)][kw + ((lane >> 4) << 2)]);
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int xm = warp_m * 64 + nt * 8;
            float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
            float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
            #pragma unroll
            for (int boff = 0; boff < 4; ++boff) {
                const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                const float xd0 = __half2float(reinterpret_cast<const half2*>(&smX[xm + t4 * 2][32])[boff].x);
                const float xd1 = __half2float(reinterpret_cast<const half2*>(&smX[xm + t4 * 2 + 1][32])[boff].x);
                const uint32_t pw00 = (boff < 2) ? sw0_00 : sw1_00;
                const uint32_t pw01 = (boff < 2) ? sw0_01 : sw1_01;
                const uint32_t pw10 = (boff < 2) ? sw0_10 : sw1_10;
                const uint32_t pw11 = (boff < 2) ? sw0_11 : sw1_11;
                const int sha = ((boff & 1) == 0) ? 24 : 8;
                const int shb = sha - 8;
                const int32_t s00a = static_cast<int32_t>(pw00 << sha) >> 24, s00b = static_cast<int32_t>(pw00 << shb) >> 24;
                const int32_t s01a = static_cast<int32_t>(pw01 << sha) >> 24, s01b = static_cast<int32_t>(pw01 << shb) >> 24;
                const int32_t s10a = static_cast<int32_t>(pw10 << sha) >> 24, s10b = static_cast<int32_t>(pw10 << shb) >> 24;
                const int32_t s11a = static_cast<int32_t>(pw11 << sha) >> 24, s11b = static_cast<int32_t>(pw11 << shb) >> 24;
                int32_t c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7;
                tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, A0[boff][0], A0[boff][1], A1[boff][0], A1[boff][1], b0);
                tc_mma_dual_m16n8k16_s8(d0, d1, d2, d3, d4, d5, d6, d7, A0[boff][2], A0[boff][3], A1[boff][2], A1[boff][3], b1);
                t00 = fmaf(static_cast<float>(c0 * s00a + d0 * s00b), xd0, t00);
                t01 = fmaf(static_cast<float>(c1 * s00a + d1 * s00b), xd1, t01);
                t02 = fmaf(static_cast<float>(c2 * s01a + d2 * s01b), xd0, t02);
                t03 = fmaf(static_cast<float>(c3 * s01a + d3 * s01b), xd1, t03);
                t10 = fmaf(static_cast<float>(c4 * s10a + d4 * s10b), xd0, t10);
                t11 = fmaf(static_cast<float>(c5 * s10a + d5 * s10b), xd1, t11);
                t12 = fmaf(static_cast<float>(c6 * s11a + d6 * s11b), xd0, t12);
                t13 = fmaf(static_cast<float>(c7 * s11a + d7 * s11b), xd1, t13);
            }
            acc[0][nt][0] = fmaf(t00, wd00, acc[0][nt][0]); acc[0][nt][1] = fmaf(t01, wd00, acc[0][nt][1]);
            acc[0][nt][2] = fmaf(t02, wd01, acc[0][nt][2]); acc[0][nt][3] = fmaf(t03, wd01, acc[0][nt][3]);
            acc[1][nt][0] = fmaf(t10, wd10, acc[1][nt][0]); acc[1][nt][1] = fmaf(t11, wd10, acc[1][nt][1]);
            acc[1][nt][2] = fmaf(t12, wd11, acc[1][nt][2]); acc[1][nt][3] = fmaf(t13, wd11, acc[1][nt][3]);
        }
    };

    uint4 rx[5];
    load_w_sb(0);
    ld_x(x_base, rx);
    st_x(rx);
    __syncthreads();

    for (int sb = 0; sb < nsb; ++sb) {
        ld_x(x_base + static_cast<size_t>(sb * 2 + 1) * x_kh_stride, rx);
        compute_kh(0);
        __syncthreads();
        st_x(rx);
        __syncthreads();

        const int sb_next = sb + 1;
        if (sb_next < nsb) ld_x(x_base + static_cast<size_t>(sb_next * 2) * x_kh_stride, rx);
        compute_kh(1);
        if (sb_next < nsb) {
            __syncthreads();
            load_w_sb(sb_next);
            st_x(rx);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int r0 = n_base + warp_n * 32 + s * 16 + grp;
        const int r1 = r0 + 8;
        const float bv0 = (bias && r0 < N) ? bias[r0] : 0.0f;
        const float bv1 = (bias && r1 < N) ? bias[r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = m_base + warp_m * 64 + nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const float v00 = acc[s][nt][0] + bv0, v01 = acc[s][nt][1] + bv0;
            const float v10 = acc[s][nt][2] + bv1, v11 = acc[s][nt][3] + bv1;
            if constexpr (ACCUM_Y) {
                if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01; }
                if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11; }
            } else {
                if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01; }
                if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11; }
            }
        }
    }
}

// 2b. Software-Pipelined Stream-K Full-K 128(N) x 128(M) x 256(K) Q6_K x Q8_1 INT8-TC MMQ (0 spills!)
//     Used ONLY when n_tiles < sm_count; compact register budget (rx[4], reused c0..c7, SMEM smWd -> 0 spills!).
template <bool ACCUM_Y>
__global__ __launch_bounds__(256, 1)
void mmq_tc_q6_k_q8_1_128x128_fullk_kernel(const uint8_t* __restrict__ w_raw,
                                           const uint4* __restrict__ x_pack,
                                           float* __restrict__ y,
                                           const float* __restrict__ bias,
                                           int M, int M_pad, int N, int K,
                                           int n_tiles_m, int total_iters) {
    extern __shared__ uint32_t smem[];
    uint32_t (*smW)[68]    = reinterpret_cast<uint32_t (*)[68]>(smem);                  // 34,816 B
    uint32_t (*smWsc)[128] = reinterpret_cast<uint32_t (*)[128]>(smem + 128 * 68);      //  2,048 B
    float*    smWd         = reinterpret_cast<float*>(smem + 128 * 68 + 512);           //    512 B
    uint32_t (*smX)[36]    = reinterpret_cast<uint32_t (*)[36]>(smem + 128 * 68 + 640); // 18,432 B

    const int nsb = K >> 8;
    const int cid = blockIdx.x;
    if (nsb <= 0 || N <= 0) return;

    const int iter_begin = static_cast<int>((static_cast<int64_t>(cid) * total_iters) / gridDim.x);
    const int iter_end   = static_cast<int>((static_cast<int64_t>(cid + 1) * total_iters) / gridDim.x);
    if (iter_begin >= iter_end) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const size_t w_stride = static_cast<size_t>(nsb) * 210u;

    const int qh_lane = 8 * (lane >> 4) + (lane & 7);
    const int qh_sh   = (lane & 8) >> 2;
    const int kq0     = 2 * lane - (lane & 15);
    const int kq1     = kq0 + 16;

    uint4* smx4 = reinterpret_cast<uint4*>(smX);
    const size_t x_kh_stride = static_cast<size_t>(M_pad) * 9u;
    const int wr0 = warp_n * 32;
    const int wr1 = wr0 + 16;

    auto ld_x = [&](const uint4* xp, uint4 rx[4]) __attribute__((always_inline)) {
        rx[0] = __ldg(&xp[tid + 0]);
        rx[1] = __ldg(&xp[tid + 256]);
        rx[2] = __ldg(&xp[tid + 512]);
        rx[3] = __ldg(&xp[tid + 768]);
    };
    auto st_x = [&](const uint4* xp, const uint4 rx[4]) __attribute__((always_inline)) {
        smx4[tid + 0]   = rx[0];
        smx4[tid + 256] = rx[1];
        smx4[tid + 512] = rx[2];
        smx4[tid + 768] = rx[3];
        if (tid < 128) smx4[tid + 1024] = __ldg(&xp[tid + 1024]);
    };

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx   = cur_iter / nsb;
        const int sb_start   = cur_iter - tile_idx * nsb;
        const int tile_end   = (tile_idx + 1) * nsb;
        const int sb_stop    = (iter_end < tile_end) ? (iter_end - tile_idx * nsb) : nsb;
        const bool is_partial = (sb_start > 0 || sb_stop < nsb);

        const int tn     = tile_idx / n_tiles_m;
        const int tm     = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 128;
        const int m_base = tm * 128;
        const uint4* x_base = x_pack + static_cast<size_t>(m_base) * 9u;

        auto load_w_sb = [&](int sb_idx) __attribute__((always_inline)) {
            const size_t sb_off = static_cast<size_t>(sb_idx) * 210u;
            {
                const int r  = tid >> 1;
                const int h  = tid & 1;
                const int gn = min(n_base + r, N - 1);
                const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_stride + sb_off;
                smWsc[h * 2 + 0][r] = tc_ld_u32_from_u16(bp + 192 + h * 8);
                smWsc[h * 2 + 1][r] = tc_ld_u32_from_u16(bp + 192 + h * 8 + 4);
                if (h == 0) {
                    const uint16_t db = __ldg(reinterpret_cast<const uint16_t*>(bp + 208));
                    smWd[r] = __half2float(*reinterpret_cast<const half*>(&db));
                }
            }
            #pragma unroll
            for (int r0 = 0; r0 < 128; r0 += 8) {
                const int r  = r0 + wid;
                const int gn = min(n_base + r, N - 1);
                const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_stride + sb_off;
                const uint32_t ql  = tc_ld_u32_from_u16(bp + lane * 4);
                const uint32_t qh  = tc_ld_u32_from_u16(bp + 128 + qh_lane * 4);
                const uint32_t ql0 = (ql >> 0) & 0x0F0F0F0Fu;
                const uint32_t ql1 = (ql >> 4) & 0x0F0F0F0Fu;
                const uint32_t qh0 = ((qh >> qh_sh) << 4) & 0x30303030u;
                const uint32_t qh1 =  (qh >> qh_sh)       & 0x30303030u;
                smW[r][kq0] = __vsub4(ql0 | qh0, 0x20202020u);
                smW[r][kq1] = __vsub4(ql1 | qh1, 0x20202020u);
            }
        };

        float acc[2][8][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        auto compute_kh = [&](int kh_const) __attribute__((always_inline)) {
            const uint32_t sw0_00 = smWsc[kh_const * 2 + 0][wr0 + grp],     sw1_00 = smWsc[kh_const * 2 + 1][wr0 + grp];
            const uint32_t sw0_01 = smWsc[kh_const * 2 + 0][wr0 + grp + 8], sw1_01 = smWsc[kh_const * 2 + 1][wr0 + grp + 8];
            const uint32_t sw0_10 = smWsc[kh_const * 2 + 0][wr1 + grp],     sw1_10 = smWsc[kh_const * 2 + 1][wr1 + grp];
            const uint32_t sw0_11 = smWsc[kh_const * 2 + 0][wr1 + grp + 8], sw1_11 = smWsc[kh_const * 2 + 1][wr1 + grp + 8];

            uint32_t A0[4][4], A1[4][4];
            #pragma unroll
            for (int boff = 0; boff < 4; ++boff) {
                const int kw = kh_const * 32 + boff * 8;
                tc_ldmatrix_x4(A0[boff][0], A0[boff][1], A0[boff][2], A0[boff][3], &smW[wr0 + (lane & 15)][kw + ((lane >> 4) << 2)]);
                tc_ldmatrix_x4(A1[boff][0], A1[boff][1], A1[boff][2], A1[boff][3], &smW[wr1 + (lane & 15)][kw + ((lane >> 4) << 2)]);
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int xm = warp_m * 64 + nt * 8;
                float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
                float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
                #pragma unroll
                for (int boff = 0; boff < 4; ++boff) {
                    const uint32_t b0 = smX[xm + grp][boff * 8 + t4];
                    const uint32_t b1 = smX[xm + grp][boff * 8 + t4 + 4];
                    const float xd0 = __half2float(reinterpret_cast<const half2*>(&smX[xm + t4 * 2][32])[boff].x);
                    const float xd1 = __half2float(reinterpret_cast<const half2*>(&smX[xm + t4 * 2 + 1][32])[boff].x);
                    const uint32_t pw00 = (boff < 2) ? sw0_00 : sw1_00;
                    const uint32_t pw01 = (boff < 2) ? sw0_01 : sw1_01;
                    const uint32_t pw10 = (boff < 2) ? sw0_10 : sw1_10;
                    const uint32_t pw11 = (boff < 2) ? sw0_11 : sw1_11;
                    const int sha = ((boff & 1) == 0) ? 24 : 8;
                    const int shb = sha - 8;
                    const int32_t s00a = static_cast<int32_t>(pw00 << sha) >> 24, s00b = static_cast<int32_t>(pw00 << shb) >> 24;
                    const int32_t s01a = static_cast<int32_t>(pw01 << sha) >> 24, s01b = static_cast<int32_t>(pw01 << shb) >> 24;
                    const int32_t s10a = static_cast<int32_t>(pw10 << sha) >> 24, s10b = static_cast<int32_t>(pw10 << shb) >> 24;
                    const int32_t s11a = static_cast<int32_t>(pw11 << sha) >> 24, s11b = static_cast<int32_t>(pw11 << shb) >> 24;
                    int32_t c0, c1, c2, c3, c4, c5, c6, c7;
                    tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, A0[boff][0], A0[boff][1], A1[boff][0], A1[boff][1], b0);
                    int32_t v0 = c0 * s00a, v1 = c1 * s00a, v2 = c2 * s01a, v3 = c3 * s01a;
                    int32_t v4 = c4 * s10a, v5 = c5 * s10a, v6 = c6 * s11a, v7 = c7 * s11a;
                    tc_mma_dual_m16n8k16_s8(c0, c1, c2, c3, c4, c5, c6, c7, A0[boff][2], A0[boff][3], A1[boff][2], A1[boff][3], b1);
                    v0 += c0 * s00b; v1 += c1 * s00b; v2 += c2 * s01b; v3 += c3 * s01b;
                    v4 += c4 * s10b; v5 += c5 * s10b; v6 += c6 * s11b; v7 += c7 * s11b;
                    t00 = fmaf(static_cast<float>(v0), xd0, t00); t01 = fmaf(static_cast<float>(v1), xd1, t01);
                    t02 = fmaf(static_cast<float>(v2), xd0, t02); t03 = fmaf(static_cast<float>(v3), xd1, t03);
                    t10 = fmaf(static_cast<float>(v4), xd0, t10); t11 = fmaf(static_cast<float>(v5), xd1, t11);
                    t12 = fmaf(static_cast<float>(v6), xd0, t12); t13 = fmaf(static_cast<float>(v7), xd1, t13);
                }
                const float wd00 = smWd[wr0 + grp], wd01 = smWd[wr0 + grp + 8];
                const float wd10 = smWd[wr1 + grp], wd11 = smWd[wr1 + grp + 8];
                acc[0][nt][0] = fmaf(t00, wd00, acc[0][nt][0]); acc[0][nt][1] = fmaf(t01, wd00, acc[0][nt][1]);
                acc[0][nt][2] = fmaf(t02, wd01, acc[0][nt][2]); acc[0][nt][3] = fmaf(t03, wd01, acc[0][nt][3]);
                acc[1][nt][0] = fmaf(t10, wd10, acc[1][nt][0]); acc[1][nt][1] = fmaf(t11, wd10, acc[1][nt][1]);
                acc[1][nt][2] = fmaf(t12, wd11, acc[1][nt][2]); acc[1][nt][3] = fmaf(t13, wd11, acc[1][nt][3]);
            }
        };

        uint4 rx[4];
        const uint4* xp_init = x_base + static_cast<size_t>(sb_start * 2) * x_kh_stride;
        load_w_sb(sb_start);
        ld_x(xp_init, rx);
        st_x(xp_init, rx);
        __syncthreads();

        for (int sb = sb_start; sb < sb_stop; ++sb) {
            const uint4* xp1 = x_base + static_cast<size_t>(sb * 2 + 1) * x_kh_stride;
            ld_x(xp1, rx);
            compute_kh(0);
            __syncthreads();
            st_x(xp1, rx);
            __syncthreads();

            const int sb_next = sb + 1;
            const uint4* xp_next = x_base + static_cast<size_t>(sb_next * 2) * x_kh_stride;
            if (sb_next < sb_stop) ld_x(xp_next, rx);
            compute_kh(1);
            __syncthreads();
            if (sb_next < sb_stop) {
                load_w_sb(sb_next);
                st_x(xp_next, rx);
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && sb_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = m_base + warp_m * 64 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0, v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1, v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if constexpr (ACCUM_Y) {
                        if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] += v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] += v01; }
                        if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] += v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] += v11; }
                    } else {
                        if (r0 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r0] = v00; if (c1 < M) y[static_cast<size_t>(c1) * N + r0] = v01; }
                        if (r1 < N) { if (c0 < M) y[static_cast<size_t>(c0) * N + r1] = v10; if (c1 < M) y[static_cast<size_t>(c1) * N + r1] = v11; }
                    }
                } else {
                    if (r0 < N) { if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r0], v00); if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r0], v01); }
                    if (r1 < N) { if (c0 < M) atomicAdd(&y[static_cast<size_t>(c0) * N + r1], v10); if (c1 < M) atomicAdd(&y[static_cast<size_t>(c1) * N + r1], v11); }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
}

// 3. Q8_0 (SoA) x Q8_1 Double-Buffered INT8 TensorCore MMQ: 64(N) x 64(M) x 32(K), 13.3 KB SMEM, 0 bank conflicts
__global__ __launch_bounds__(256, 4)
void mmq_tc_q8_0_q8_1_64x64_kernel(const int8_t* __restrict__ w_qs,
                                   const half* __restrict__ w_d,
                                   const int8_t* __restrict__ x_q,
                                   const half* __restrict__ x_d,
                                   float* __restrict__ y,
                                   const float* __restrict__ bias,
                                   const float* __restrict__ residual,
                                   int M,
                                   int N,
                                   int K) {
    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * 64;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int warp_n   = wid >> 1;
    const int warp_m   = wid & 1;
    const int grp      = lane >> 2;
    const int t4       = lane & 3;
    const int n_blocks = K >> 5;
    if (n_blocks <= 0) return;

    __shared__ __align__(16) uint32_t smW[2][64][12]; // stride 12 = 4*3 -> 0 bank conflicts + 16B aligned
    __shared__ __align__(16) uint32_t smX[2][64][12];
    __shared__ __align__(16) float    smWd[2][64];
    __shared__ __align__(16) float    smXd[2][64];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const bool  is_w  = (tid < 128);
    const int   ltid  = tid & 127;
    const int   lrow  = ltid >> 1;
    const int   lhalf = ltid & 1;
    const int   kb    = lhalf << 2;
    const int   grow  = (is_w ? n_base : m_base) + lrow;
    const bool  v_ld  = is_w ? (grow < N) : (grow < M);
    const int4* base4 = v_ld ? reinterpret_cast<const int4*>((is_w ? w_qs : x_q) + static_cast<size_t>(grow) * static_cast<size_t>(K)) : nullptr;
    const bool  do_sc = (ltid < 64);
    const int   gsc   = (is_w ? n_base : m_base) + ltid;
    const bool  v_sc  = do_sc && (is_w ? (gsc < N) : (gsc < M));
    const half* sc_p  = v_sc ? ((is_w ? w_d : x_d) + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;

    {
        const int4  q4 = v_ld ? __ldg(&base4[lhalf]) : make_int4(0, 0, 0, 0);
        const float sc = v_sc ? __half2float(__ldg(&sc_p[0])) : 0.0f;
        if (is_w) {
            *reinterpret_cast<int4*>(&smW[0][lrow][kb]) = q4;
            if (do_sc) smWd[0][ltid] = sc;
        } else {
            *reinterpret_cast<int4*>(&smX[0][lrow][kb]) = q4;
            if (do_sc) smXd[0][ltid] = sc;
        }
    }
    __syncthreads();

    const int r0 = warp_n * 16 + grp;
    const int r8 = r0 + 8;
    const int wm_base = warp_m * 32;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        int4  next_q4 = make_int4(0, 0, 0, 0);
        float next_sc = 0.0f;
        if (nblk < n_blocks) {
            if (v_ld) next_q4 = __ldg(&base4[(nblk << 1) + lhalf]);
            if (v_sc) next_sc = __half2float(__ldg(&sc_p[nblk]));
        }

        const uint32_t a0 = smW[cur][r0][t4], a1 = smW[cur][r8][t4], a2 = smW[cur][r0][t4 + 4], a3 = smW[cur][r8][t4 + 4];
        const float wd0 = smWd[cur][r0], wd8 = smWd[cur][r8];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nb    = wm_base + (nt << 3);
            const int x_row = nb + grp;
            const uint32_t b0 = smX[cur][x_row][t4];
            const uint32_t b1 = smX[cur][x_row][t4 + 4];
            int32_t c0, c1, c2, c3;
            tc_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

            const float xd0 = smXd[cur][nb + (t4 << 1)];
            const float xd1 = smXd[cur][nb + (t4 << 1) + 1];
            acc[nt][0] = fmaf(static_cast<float>(c0), wd0 * xd0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), wd0 * xd1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), wd8 * xd0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), wd8 * xd1, acc[nt][3]);
        }

        if (nblk < n_blocks) {
            if (is_w) {
                *reinterpret_cast<int4*>(&smW[nxt][lrow][kb]) = next_q4;
                if (do_sc) smWd[nxt][ltid] = next_sc;
            } else {
                *reinterpret_cast<int4*>(&smX[nxt][lrow][kb]) = next_q4;
                if (do_sc) smXd[nxt][ltid] = next_sc;
            }
            __syncthreads();
        }
    }

    const int gn0 = n_base + r0, gn8 = n_base + r8;
    const bool v0 = (gn0 < N), v8 = (gn8 < N);
    const float bv0 = (bias && v0) ? bias[gn0] : 0.0f;
    const float bv8 = (bias && v8) ? bias[gn8] : 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int tok0 = m_base + wm_base + (nt << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
            const size_t roff = static_cast<size_t>(tok0) * static_cast<size_t>(N);
            float* yr = y + roff;
            const float* rr = residual ? (residual + roff) : nullptr;
            if (v0) yr[gn0] = acc[nt][0] + bv0 + (rr ? rr[gn0] : 0.0f);
            if (v8) yr[gn8] = acc[nt][2] + bv8 + (rr ? rr[gn8] : 0.0f);
        }
        if (tok1 < M) {
            const size_t roff = static_cast<size_t>(tok1) * static_cast<size_t>(N);
            float* yr = y + roff;
            const float* rr = residual ? (residual + roff) : nullptr;
            if (v0) yr[gn0] = acc[nt][1] + bv0 + (rr ? rr[gn0] : 0.0f);
            if (v8) yr[gn8] = acc[nt][3] + bv8 + (rr ? rr[gn8] : 0.0f);
        }
    }
}

// ============================================================================
// Video DiT & Quantized Safetensors Kernels (ADD_SCALAR, CONCAT, Broadcast EW,
// 3D Axial/Fractional RoPE, Batched FP16 TC Attention Pack/Unpack, ST Embedding)
// ============================================================================
__global__ void add_scalar_f32_kernel(const float* __restrict__ x,
                                      float scalar,
                                      float* __restrict__ out,
                                      int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + scalar;
}

__global__ void concat_last_dim_f32_kernel(const float* __restrict__ in0, int d0,
                                           const float* __restrict__ in1, int d1,
                                           const float* __restrict__ in2, int d2,
                                           float* __restrict__ out,
                                           int rows) {
    const int    out_d = d0 + d1 + d2;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(out_d);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(out_d));
    const int c = static_cast<int>(idx % static_cast<size_t>(out_d));
    if (c < d0) {
        out[idx] = in0[static_cast<size_t>(r) * static_cast<size_t>(d0) + c];
    } else if (c < d0 + d1) {
        out[idx] = in1[static_cast<size_t>(r) * static_cast<size_t>(d1) + (c - d0)];
    } else {
        out[idx] = in2[static_cast<size_t>(r) * static_cast<size_t>(d2) + (c - d0 - d1)];
    }
}

// Broadcast elementwise ADD (mode==0) / MUL (mode==2) supporting [1, D] and [B, 1, D] <-> [B, L, D]
__global__ void ew_binary_broadcast_f32_kernel(const float* __restrict__ a, int a_rows,
                                               const float* __restrict__ b, int b_rows,
                                               float* __restrict__ out,
                                               int out_rows, int cols, int batch_B, int mode) {
    const size_t total = static_cast<size_t>(out_rows) * static_cast<size_t>(cols);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<size_t>(cols));
    const int c = static_cast<int>(idx % static_cast<size_t>(cols));
    const bool b_per_batch = (batch_B > 1 && b_rows == batch_B && a_rows > batch_B && (a_rows % batch_B) == 0);
    const bool a_per_batch = (batch_B > 1 && a_rows == batch_B && b_rows > batch_B && (b_rows % batch_B) == 0);
    const int  per_b_len   = b_per_batch ? (a_rows / batch_B) : (a_per_batch ? (b_rows / batch_B) : 1);
    const int  ar          = (a_rows == 1) ? 0 : (a_per_batch ? (r / per_b_len) : r);
    const int  br          = (b_rows == 1) ? 0 : (b_per_batch ? (r / per_b_len) : r);
    const float av         = a[static_cast<size_t>(ar) * static_cast<size_t>(cols) + c];
    const float bv         = b[static_cast<size_t>(br) * static_cast<size_t>(cols) + c];
    out[idx] = (mode == 0) ? (av + bv) : (av * bv);
}

// 3D Spatiotemporal RoPE (Wan2.1 & LTX-Video exact axis partition + fractional scales + B batching)
__global__ void rope_3d_table_f32_kernel(const float* __restrict__ x_in,
                                         float* __restrict__ y_out,
                                         const float* __restrict__ cos_tab,
                                         const float* __restrict__ sin_tab,
                                         int rows,
                                         int L_per_b,
                                         int n_head,
                                         int head_dim,
                                         int d_t,
                                         int d_h,
                                         int d_w,
                                         bool interleaved) {
    const int    hd_half = head_dim >> 1;
    const size_t total   = static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(hd_half);
    const size_t idx     = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int j   = static_cast<int>(idx % static_cast<size_t>(hd_half));
    const size_t r = idx / static_cast<size_t>(hd_half);
    const int h   = static_cast<int>(r % static_cast<size_t>(n_head));
    const int t   = static_cast<int>(r / static_cast<size_t>(n_head));

    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                        static_cast<size_t>(head_dim);
    const float* xr = x_in + base;
    float*       yr = y_out + base;

    const int ht         = d_t >> 1;
    const int hh         = d_h >> 1;
    const int hw_d       = d_w >> 1;
    const int total_half = ht + hh + hw_d;

    if (j >= total_half) {
        const int i0 = j << 1;
        yr[i0]     = xr[i0];
        yr[i0 + 1] = xr[i0 + 1];
        return;
    }

    int off = 0, half_a = ht, jj = j;
    if (j < ht) {
        off = 0; half_a = ht; jj = j;
    } else if (j < ht + hh) {
        off = d_t; half_a = hh; jj = j - ht;
    } else {
        off = d_t + d_h; half_a = hw_d; jj = j - ht - hh;
    }

    const int   li = t % L_per_b;
    const float c0 = cos_tab[static_cast<size_t>(li) * static_cast<size_t>(total_half) + j];
    const float s0 = sin_tab[static_cast<size_t>(li) * static_cast<size_t>(total_half) + j];

    const int i0 = interleaved ? (off + 2 * jj) : (off + jj);
    const int i1 = interleaved ? (off + 2 * jj + 1) : (off + jj + half_a);
    const float x0 = xr[i0];
    const float x1 = xr[i1];
    yr[i0] = fmaf(x0, c0, -x1 * s0);
    yr[i1] = fmaf(x0, s0,  x1 * c0);
}

// Exact Lightricks LTX-Video inner-dim centered interleaved 3D RoPE (rope_dim_t < 0)
__global__ void rope_3d_inner_interleaved_f32_kernel(const float* __restrict__ x_in,
                                                     float* __restrict__ y_out,
                                                     const float* __restrict__ cos_tab,
                                                     const float* __restrict__ sin_tab,
                                                     int rows,
                                                     int L_per_b,
                                                     int inner_dim) {
    const int    total_pairs = inner_dim >> 1;
    const size_t total       = static_cast<size_t>(rows) * static_cast<size_t>(total_pairs);
    const size_t idx         = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int p  = static_cast<int>(idx % static_cast<size_t>(total_pairs));
    const int t  = static_cast<int>(idx / static_cast<size_t>(total_pairs));
    const int li = t % L_per_b;

    const float c0 = cos_tab[static_cast<size_t>(li) * static_cast<size_t>(total_pairs) + p];
    const float s0 = sin_tab[static_cast<size_t>(li) * static_cast<size_t>(total_pairs) + p];

    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(inner_dim) + static_cast<size_t>(p << 1);
    const float x0 = x_in[base];
    const float x1 = x_in[base + 1];
    y_out[base]     = fmaf(x0, c0, -x1 * s0);
    y_out[base + 1] = fmaf(x0, s0,  x1 * c0);
}

// Batched [B, L_src, n_head, head_dim] FP32 -> [B * n_head, L_pad, head_dim] FP16
__global__ void pack_batched_heads_f32_to_f16_kernel(const float* __restrict__ src,
                                                     half* __restrict__ dst,
                                                     int B,
                                                     int L_src,
                                                     int L_pad,
                                                     int n_head,
                                                     int head_dim) {
    const int    hd2   = head_dim >> 1;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(n_head) *
                         static_cast<size_t>(L_pad) * static_cast<size_t>(hd2);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int    p  = static_cast<int>(idx % static_cast<size_t>(hd2));
    const size_t r  = idx / static_cast<size_t>(hd2);
    const int    t  = static_cast<int>(r % static_cast<size_t>(L_pad));
    const int    bh = static_cast<int>(r / static_cast<size_t>(L_pad));
    const int    b  = bh / n_head;
    const int    h  = bh % n_head;
    half2 out_val   = __floats2half2_rn(0.0f, 0.0f);
    if (t < L_src) {
        const size_t s_idx = ((static_cast<size_t>(b) * static_cast<size_t>(L_src) + static_cast<size_t>(t)) *
                              static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                             static_cast<size_t>(hd2) + p;
        const float2 v2 = reinterpret_cast<const float2*>(src)[s_idx];
        out_val = __floats2half2_rn(v2.x, v2.y);
    }
    reinterpret_cast<half2*>(dst)[idx] = out_val;
}

// Batched Q slice packer: [B, L_q_total, n_head, head_dim] -> [B * n_head_kv, bq * gqa_ratio, head_dim] FP16
__global__ void pack_batched_gqa_q_slice_f32_to_f16_kernel(const float* __restrict__ q_in,
                                                           half* __restrict__ q_out,
                                                           int B,
                                                           int L_q_total,
                                                           int q_base,
                                                           int bq,
                                                           int n_head,
                                                           int n_head_kv,
                                                           int head_dim) {
    const int    gqa_ratio = n_head / n_head_kv;
    const int    M         = bq * gqa_ratio;
    const int    hd2       = head_dim >> 1;
    const size_t total     = static_cast<size_t>(B) * static_cast<size_t>(bq) *
                             static_cast<size_t>(n_head) * static_cast<size_t>(hd2);
    const size_t idx       = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int    p   = static_cast<int>(idx % static_cast<size_t>(hd2));
    const size_t r   = idx / static_cast<size_t>(hd2);
    const int    h   = static_cast<int>(r % static_cast<size_t>(n_head));
    const size_t rem = r / static_cast<size_t>(n_head);
    const int    ql  = static_cast<int>(rem % static_cast<size_t>(bq));
    const int    b   = static_cast<int>(rem / static_cast<size_t>(bq));
    const int    kvh = h / gqa_ratio;
    const int    g   = h % gqa_ratio;
    const size_t s_idx = ((static_cast<size_t>(b) * static_cast<size_t>(L_q_total) + static_cast<size_t>(q_base + ql)) *
                          static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                         static_cast<size_t>(hd2) + p;
    const size_t d_idx = ((static_cast<size_t>(b * n_head_kv + kvh) * static_cast<size_t>(M) +
                           static_cast<size_t>(ql * gqa_ratio + g)) * static_cast<size_t>(hd2)) + p;
    const float2 q2 = reinterpret_cast<const float2*>(q_in)[s_idx];
    reinterpret_cast<half2*>(q_out)[d_idx] = __floats2half2_rn(q2.x, q2.y);
}

// Batched O slice unpacker: [B * n_head_kv, bq * gqa_ratio, head_dim] FP32 -> [B, L_q_total, n_head, head_dim] FP32
__global__ void unpack_batched_gqa_o_slice_kernel(const float* __restrict__ o_in,
                                                  float* __restrict__ o_out,
                                                  int B,
                                                  int L_q_total,
                                                  int q_base,
                                                  int bq,
                                                  int n_head,
                                                  int n_head_kv,
                                                  int head_dim) {
    const int    gqa_ratio = n_head / n_head_kv;
    const int    M         = bq * gqa_ratio;
    const size_t total     = static_cast<size_t>(B) * static_cast<size_t>(bq) *
                             static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
    const size_t idx       = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int    d   = static_cast<int>(idx % static_cast<size_t>(head_dim));
    const size_t r   = idx / static_cast<size_t>(head_dim);
    const int    h   = static_cast<int>(r % static_cast<size_t>(n_head));
    const size_t rem = r / static_cast<size_t>(n_head);
    const int    ql  = static_cast<int>(rem % static_cast<size_t>(bq));
    const int    b   = static_cast<int>(rem / static_cast<size_t>(bq));
    const int    kvh = h / gqa_ratio;
    const int    g   = h % gqa_ratio;
    const size_t s_idx = ((static_cast<size_t>(b * n_head_kv + kvh) * static_cast<size_t>(M) +
                           static_cast<size_t>(ql * gqa_ratio + g)) * static_cast<size_t>(head_dim)) + d;
    const size_t d_idx = ((static_cast<size_t>(b) * static_cast<size_t>(L_q_total) + static_cast<size_t>(q_base + ql)) *
                          static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                         static_cast<size_t>(head_dim) + d;
    o_out[d_idx] = o_in[s_idx];
}

// Zero-inflation Quantized Safetensors Embedding lookup (AffineQ4 / AffineQ8 / FP8 E4M3 / FP8 E5M2)
__global__ void embedding_st_quant_kernel(int fmt,
                                          const uint8_t* __restrict__ w_u8,
                                          const half2* __restrict__ w_sb,
                                          const half* __restrict__ w_sc,
                                          const int32_t* __restrict__ tokens,
                                          float* __restrict__ out,
                                          int L,
                                          int D,
                                          int group_size,
                                          int scale_rows,
                                          int scale_cols,
                                          int blk_r,
                                          int blk_c) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L || c >= D) return;
    const int32_t tok = tokens[t];
    float val = 0.0f;
    if (tok >= 0) {
        if (fmt == 1) { // AffineQ4
            const int n_blocks = D >> 5;
            const int b        = c >> 5;
            const int j        = c & 31;
            const uint8_t bv   = w_u8[(static_cast<size_t>(tok) * static_cast<size_t>(n_blocks) + b) * 16u + (j & 15)];
            const int q_u      = (j < 16) ? (bv & 0x0F) : (bv >> 4);
            const int n_groups = D / group_size;
            const float2 sb    = __half22float2(w_sb[static_cast<size_t>(tok) * static_cast<size_t>(n_groups) + (c / group_size)]);
            val = fmaf(static_cast<float>(q_u - 8), sb.x, sb.y);
        } else if (fmt == 2) { // AffineQ8
            const int8_t sq    = reinterpret_cast<const int8_t*>(w_u8)[static_cast<size_t>(tok) * static_cast<size_t>(D) + c];
            const int n_groups = D / group_size;
            const float2 sb    = __half22float2(w_sb[static_cast<size_t>(tok) * static_cast<size_t>(n_groups) + (c / group_size)]);
            val = fmaf(static_cast<float>(sq), sb.x, sb.y);
        } else { // FP8 E4M3 (3) / E5M2 (4)
            const uint8_t fb = w_u8[static_cast<size_t>(tok) * static_cast<size_t>(D) + c];
            float fv = 0.0f;
            if (fmt == 4) {
                const uint16_t hbits = static_cast<uint16_t>(fb) << 8;
                fv = __half2float(*reinterpret_cast<const half*>(&hbits));
            } else {
                const uint16_t hbits = static_cast<uint16_t>(((fb & 0x80u) << 8) | ((fb & 0x7Fu) << 7));
                fv = __half2float(*reinterpret_cast<const half*>(&hbits)) * 256.0f;
            }
            const int sr = (scale_rows <= 1) ? 0 : min(scale_rows - 1, tok / max(1, blk_r));
            const int sc = (scale_cols <= 1) ? 0 : min(scale_cols - 1, c / max(1, blk_c));
            val = fv * __half2float(w_sc[static_cast<size_t>(sr) * static_cast<size_t>(scale_cols) + sc]);
        }
    }
    out[static_cast<size_t>(t) * static_cast<size_t>(D) + c] = val;
}

// ============================================================================
// Stage 2 Video / Audio Primitive Kernels (Strictly C++17)
// ============================================================================

__device__ __forceinline__ int reflect_idx_dev(int idx, int sz) {
    if (sz <= 1) return 0;
    while (idx < 0 || idx >= sz) {
        if (idx < 0) idx = -idx;
        if (idx >= sz) idx = 2 * (sz - 1) - idx;
    }
    return idx;
}

__global__ void gelu_tanh_f32_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.0f + tanhf(fminf(15.0f, fmaxf(-15.0f, c))));
}

__global__ void slice_qkv_head_interleaved_f32_kernel(const float* __restrict__ x,
                                                      float* __restrict__ q,
                                                      float* __restrict__ k,
                                                      float* __restrict__ v,
                                                      int rows,
                                                      int d,
                                                      int head_dim) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(d);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = static_cast<int>(i / static_cast<size_t>(d));
    const int c = static_cast<int>(i % static_cast<size_t>(d));
    const int h = c / head_dim;
    const int e = c - h * head_dim;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(3 * d) +
                        static_cast<size_t>(h) * static_cast<size_t>(3 * head_dim);
    q[i] = x[base + e];
    k[i] = x[base + head_dim + e];
    v[i] = x[base + 2 * head_dim + e];
}

// im2col_3d: [N, T_in, H_in, W_in, C_in] -> [N*T_out*H_out*W_out, kT*kH*kW*C_in]
// pad_mode: 0=zeros, 1=replicate_t, 2=causal_reflect_hw, 3=asym_down2_hw
__global__ void im2col_3d_f32_kernel(const float* __restrict__ x,
                                     float* __restrict__ col,
                                     int N, int T_in, int H_in, int W_in, int C_in,
                                     int T_out, int H_out, int W_out,
                                     int kT, int kH, int kW,
                                     int st, int sh, int sw, int dil,
                                     int pt, int ph, int pw, int pad_mode) {
    const int K_tot = kT * kH * kW * C_in;
    const size_t M = static_cast<size_t>(N) * T_out * H_out * W_out;
    const size_t total = M * static_cast<size_t>(K_tot);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int k_flat = static_cast<int>(idx % static_cast<size_t>(K_tot));
    const size_t m   = idx / static_cast<size_t>(K_tot);
    const int ic     = k_flat % C_in;
    int rem          = k_flat / C_in;
    const int kw     = rem % kW; rem /= kW;
    const int kh     = rem % kH; rem /= kH;
    const int kt     = rem;

    const int ow = static_cast<int>(m % static_cast<size_t>(W_out));
    size_t rm    = m / static_cast<size_t>(W_out);
    const int oh = static_cast<int>(rm % static_cast<size_t>(H_out));
    rm          /= static_cast<size_t>(H_out);
    const int ot = static_cast<int>(rm % static_cast<size_t>(T_out));
    const int n  = static_cast<int>(rm / static_cast<size_t>(T_out));

    const int pt_l = (pad_mode == 2 || pad_mode == 3) ? ((kT - 1) * dil) : pt;
    const int ph_l = (pad_mode == 3) ? 0 : ph;
    const int pw_l = (pad_mode == 3) ? 0 : pw;

    int it = ot * st + kt * dil - pt_l;
    if (pad_mode == 1) {
        it = max(0, min(T_in - 1, it));
    } else if (it < 0 || it >= T_in) {
        col[idx] = 0.0f;
        return;
    }
    int ih = oh * sh + kh * dil - ph_l;
    if (pad_mode == 2 || pad_mode == 3) {
        ih = reflect_idx_dev(ih, H_in);
    } else if (ih < 0 || ih >= H_in) {
        col[idx] = 0.0f;
        return;
    }
    int iw = ow * sw + kw * dil - pw_l;
    if (pad_mode == 2 || pad_mode == 3) {
        iw = reflect_idx_dev(iw, W_in);
    } else if (iw < 0 || iw >= W_in) {
        col[idx] = 0.0f;
        return;
    }
    const size_t x_off = ((((static_cast<size_t>(n) * T_in + it) * H_in + ih) * W_in + iw) * C_in) + ic;
    col[idx] = x[x_off];
}

__global__ void conv3d_direct_f32_kernel(const float* __restrict__ x,
                                         const float* __restrict__ w,
                                         const float* __restrict__ b,
                                         float* __restrict__ y,
                                         int N, int T_in, int H_in, int W_in, int C_in,
                                         int T_out, int H_out, int W_out, int C_out,
                                         int kT, int kH, int kW,
                                         int st, int sh, int sw, int dil,
                                         int pt, int ph, int pw, int pad_mode,
                                         int groups, int w_cin) {
    const size_t total = static_cast<size_t>(N) * T_out * H_out * W_out * C_out;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx % static_cast<size_t>(C_out));
    size_t rm = idx / static_cast<size_t>(C_out);
    const int ow = static_cast<int>(rm % static_cast<size_t>(W_out)); rm /= static_cast<size_t>(W_out);
    const int oh = static_cast<int>(rm % static_cast<size_t>(H_out)); rm /= static_cast<size_t>(H_out);
    const int ot = static_cast<int>(rm % static_cast<size_t>(T_out));
    const int n  = static_cast<int>(rm / static_cast<size_t>(T_out));

    const int cin_g  = max(1, C_in / max(1, groups));
    const int cout_g = max(1, C_out / max(1, groups));
    const int g      = oc / cout_g;
    const int ic0    = g * cin_g;
    float acc = b ? b[oc] : 0.0f;

    const int pt_l = (pad_mode == 2 || pad_mode == 3) ? ((kT - 1) * dil) : pt;
    const int ph_l = (pad_mode == 3) ? 0 : ph;
    const int pw_l = (pad_mode == 3) ? 0 : pw;

    for (int kt = 0; kt < kT; ++kt) {
        int it = ot * st + kt * dil - pt_l;
        if (pad_mode == 1) it = max(0, min(T_in - 1, it));
        else if (it < 0 || it >= T_in) continue;
        for (int kh = 0; kh < kH; ++kh) {
            int ih = oh * sh + kh * dil - ph_l;
            if (pad_mode == 2 || pad_mode == 3) ih = reflect_idx_dev(ih, H_in);
            else if (ih < 0 || ih >= H_in) continue;
            for (int kw = 0; kw < kW; ++kw) {
                int iw = ow * sw + kw * dil - pw_l;
                if (pad_mode == 2 || pad_mode == 3) iw = reflect_idx_dev(iw, W_in);
                else if (iw < 0 || iw >= W_in) continue;
                const float* xp = x + ((((static_cast<size_t>(n) * T_in + it) * H_in + ih) * W_in + iw) * C_in) + ic0;
                const float* wp = w + ((((static_cast<size_t>(oc) * kT + kt) * kH + kh) * kW + kw) * w_cin);
                for (int ic = 0; ic < cin_g; ++ic) acc = fmaf(xp[ic], wp[ic], acc);
            }
        }
    }
    y[idx] = acc;
}

__global__ void depth_to_space_3d_f32_kernel(const float* __restrict__ x,
                                             float* __restrict__ y,
                                             int N, int T, int H, int W,
                                             int C_in, int C_out,
                                             int up_t, int up_h, int up_w,
                                             int drop_t, int mode, int T_out) {
    const int H_out = H * up_h;
    const int W_out = W * up_w;
    const size_t total = static_cast<size_t>(N) * T_out * H_out * W_out * C_out;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx % static_cast<size_t>(C_out));
    size_t rm = idx / static_cast<size_t>(C_out);
    const int ow = static_cast<int>(rm % static_cast<size_t>(W_out)); rm /= static_cast<size_t>(W_out);
    const int oh = static_cast<int>(rm % static_cast<size_t>(H_out)); rm /= static_cast<size_t>(H_out);
    const int ot = static_cast<int>(rm % static_cast<size_t>(T_out));
    const int n  = static_cast<int>(rm / static_cast<size_t>(T_out));

    const int tf = ot + drop_t;
    const int it = tf / up_t, dt = tf - it * up_t;
    const int ih = oh / up_h, dh = oh - ih * up_h;
    const int iw = ow / up_w, dw = ow - iw * up_w;
    int ic = 0;
    if (mode == 1)      ic = ((oc * up_t + dt) * up_w + dw) * up_h + dh;
    else if (mode == 2) ic = ((dt * up_h + dh) * up_w + dw) * C_out + oc;
    else                ic = ((oc * up_t + dt) * up_h + dh) * up_w + dw;
    y[idx] = x[((((static_cast<size_t>(n) * T + it) * H + ih) * W + iw) * C_in) + ic];
}

__global__ void conv_transpose1d_f32_kernel(const float* __restrict__ x,
                                            const float* __restrict__ w,
                                            const float* __restrict__ b,
                                            float* __restrict__ y,
                                            int B, int L_in, int C_in,
                                            int L_out, int C_out,
                                            int K, int stride, int pad, int dil,
                                            int groups, int w_cin) {
    const size_t total = static_cast<size_t>(B) * L_out * C_out;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx % static_cast<size_t>(C_out));
    const size_t t0 = idx / static_cast<size_t>(C_out);
    const int ol = static_cast<int>(t0 % static_cast<size_t>(L_out));
    const int bi = static_cast<int>(t0 / static_cast<size_t>(L_out));

    const int cin_g  = max(1, C_in / max(1, groups));
    const int cout_g = max(1, C_out / max(1, groups));
    const int g      = oc / cout_g;
    const int ic0    = g * cin_g;
    float acc = b ? b[oc] : 0.0f;
    for (int k = 0; k < K; ++k) {
        const int num = ol + pad - k * dil;
        if (num < 0 || (num % stride) != 0) continue;
        const int il = num / stride;
        if (il >= L_in) continue;
        const float* xp = x + (static_cast<size_t>(bi) * L_in + il) * C_in + ic0;
        const float* wp = w + (static_cast<size_t>(oc) * K + k) * w_cin;
        for (int ic = 0; ic < cin_g; ++ic) acc = fmaf(xp[ic], wp[ic], acc);
    }
    y[idx] = acc;
}

__global__ void snake_up_down_1d_f32_kernel(const float* __restrict__ x,
                                            const float* __restrict__ filt,
                                            float* __restrict__ y,
                                            int B, int L_in, int C, int L_out,
                                            int K, int mode, int pad_l, int trim) {
    const size_t total = static_cast<size_t>(B) * L_out * C;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c  = static_cast<int>(idx % static_cast<size_t>(C));
    const size_t t0 = idx / static_cast<size_t>(C);
    const int ol = static_cast<int>(t0 % static_cast<size_t>(L_out));
    const int bi = static_cast<int>(t0 / static_cast<size_t>(L_out));
    float acc = 0.0f;
    if (mode == 0) {
        const int raw_o = ol + trim;
        const int lp = L_in + 2 * pad_l;
        for (int k = 0; k < K; ++k) {
            const int num = raw_o - k;
            if (num < 0 || (num & 1) != 0) continue;
            const int ip = num >> 1;
            if (ip >= lp) continue;
            const int il = max(0, min(L_in - 1, ip - pad_l));
            acc = fmaf(x[(static_cast<size_t>(bi) * L_in + il) * C + c], filt[k], acc);
        }
        acc *= 2.0f;
    } else {
        for (int k = 0; k < K; ++k) {
            const int il = max(0, min(L_in - 1, ol * 2 + k - pad_l));
            acc = fmaf(x[(static_cast<size_t>(bi) * L_in + il) * C + c], filt[k], acc);
        }
    }
    y[idx] = acc;
}

__global__ void snake_beta_core_f32_kernel(const float* __restrict__ x,
                                           const float* __restrict__ alpha,
                                           const float* __restrict__ beta,
                                           float* __restrict__ y,
                                           int rows, int C) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(C);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = static_cast<int>(i % static_cast<size_t>(C));
    const float v = x[i];
    const float a = expf(alpha[c]);
    const float b = expf(beta[c]) + 1e-9f;
    const float s = sinf(a * v);
    y[i] = v + (s * s) / b;
}

__global__ void apply_rope_f32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ cos_t,
                                      const float* __restrict__ sin_t,
                                      float* __restrict__ y,
                                      int S, int H, int hd, int half_rot,
                                      int cos_cols, int per_head, int interleaved, int cos_rows) {
    const int D = H * hd;
    const size_t total = static_cast<size_t>(S) * static_cast<size_t>(D);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(D));
    const int s   = static_cast<int>(idx / static_cast<size_t>(D));
    const int h   = col / hd;
    const int e   = col - h * hd;
    const int rot_dim = half_rot * 2;
    if (e >= rot_dim) {
        y[idx] = x[idx];
        return;
    }
    const int cs = s % max(1, cos_rows);
    const size_t cbase = static_cast<size_t>(cs) * cos_cols + (per_head ? static_cast<size_t>(h * half_rot) : 0u);
    if (interleaved) {
        const int d = e >> 1;
        const float cv = cos_t[cbase + d];
        const float sv = sin_t[cbase + d];
        const size_t b0 = static_cast<size_t>(s) * D + h * hd + d * 2;
        const float x0 = x[b0], x1 = x[b0 + 1];
        y[idx] = ((e & 1) == 0) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    } else {
        const bool is_hi = (e >= half_rot);
        const int d = is_hi ? (e - half_rot) : e;
        const float cv = cos_t[cbase + d];
        const float sv = sin_t[cbase + d];
        const size_t b0 = static_cast<size_t>(s) * D + h * hd;
        const float x0 = x[b0 + d], x1 = x[b0 + half_rot + d];
        y[idx] = is_hi ? (x1 * cv + x0 * sv) : (x0 * cv - x1 * sv);
    }
}

__global__ void adaln_modulate_f32_kernel(const float* __restrict__ x,
                                          const float* __restrict__ mod_t,
                                          const float* __restrict__ idx_t,
                                          const float* __restrict__ sst_t,
                                          const float* __restrict__ res_t,
                                          float* __restrict__ y,
                                          int L, int D, int mod_rows, int mod_cols,
                                          int idx_rows, int sc_off, int sh_off, int sst_rows) {
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(D);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = static_cast<int>(i % static_cast<size_t>(D));
    const int r = static_cast<int>(i / static_cast<size_t>(D));
    int mr = 0;
    if (mod_t && mod_rows > 1) {
        if (idx_t && idx_rows > 0) {
            const int ir = (idx_rows == 1) ? 0 : min(r, idx_rows - 1);
            mr = max(0, min(mod_rows - 1, __float2int_rn(idx_t[ir])));
        } else {
            mr = r % mod_rows;
        }
    }
    float sc = 0.0f;
    if (mod_t) {
        const int off_c = (mod_cols >= (sc_off + 1) * D) ? (sc_off * D) : 0;
        sc += mod_t[static_cast<size_t>(mr) * mod_cols + off_c + d];
    }
    if (sst_t && sc_off < sst_rows) sc += sst_t[static_cast<size_t>(sc_off) * D + d];
    const float xv = x[i];
    float out_v = xv;
    if (sh_off == -2) {
        out_v = xv * sc;
    } else if (sh_off == -1) {
        out_v = xv * (1.0f + sc);
    } else {
        float sh = 0.0f;
        if (mod_t) {
            const int off_c = (mod_cols >= (sh_off + 1) * D) ? (sh_off * D) : 0;
            sh += mod_t[static_cast<size_t>(mr) * mod_cols + off_c + d];
        }
        if (sst_t && sh_off < sst_rows) sh += sst_t[static_cast<size_t>(sh_off) * D + d];
        out_v = fmaf(xv, 1.0f + sc, sh);
    }
    if (res_t) out_v += res_t[i];
    y[i] = out_v;
}

__global__ void group_norm_3d_f32_kernel(const float* __restrict__ x,
                                         const float* __restrict__ w,
                                         const float* __restrict__ b,
                                         float* __restrict__ y,
                                         int N, int spatial, int C, int G, float eps) {
    const int g = blockIdx.x;
    const int n = blockIdx.y;
    if (g >= G || n >= N) return;
    const int cpg = C / G;
    const int count = spatial * cpg;
    float sum = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int sp = i / cpg;
        const int cc = g * cpg + (i - sp * cpg);
        const float v = x[(static_cast<size_t>(n) * spatial + sp) * C + cc];
        sum += v;
        sq  = fmaf(v, v, sq);
    }
    __shared__ float sm_sum[256];
    __shared__ float sm_sq[256];
    sm_sum[threadIdx.x] = sum;
    sm_sq[threadIdx.x]  = sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sm_sum[threadIdx.x] += sm_sum[threadIdx.x + stride];
            sm_sq[threadIdx.x]  += sm_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float mean = sm_sum[0] / static_cast<float>(max(1, count));
    const float var  = fmaxf(0.0f, sm_sq[0] / static_cast<float>(max(1, count)) - mean * mean);
    const float rstd = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int sp = i / cpg;
        const int cc = g * cpg + (i - sp * cpg);
        const size_t off = (static_cast<size_t>(n) * spatial + sp) * C + cc;
        float v = (x[off] - mean) * rstd;
        if (w) v *= w[cc];
        if (b) v += b[cc];
        y[off] = v;
    }
}

} // namespace llmoo::cuda_kernels
