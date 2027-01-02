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
#define LLMOO_ROCM_HAS_WMMA_F16 1
using wmma_v4i32  = int      __attribute__((ext_vector_type(4)));
using wmma_v8i32  = int      __attribute__((ext_vector_type(8)));
using wmma_v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using wmma_v8f32  = float    __attribute__((ext_vector_type(8)));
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

// Fast LDS-cached float4 Decode RMSNorm (+ optional ResidualAdd) + Q8_1 Quantization (D <= 8192)
__global__ void rmsnorm_quant_q8_1_decode_kernel(float* __restrict__ x,
                                                 const float* __restrict__ branch,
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

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_x[8192];
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(x);
        const float4* b4 = branch ? reinterpret_cast<const float4*>(branch) : nullptr;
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
        ss = wave32_reduce_sum(ss);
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
            const float v    = sm_x[idx] * inv_rms * wi;
            if (y_f32) y_f32[idx] = v;
            const float amax = wave32_allreduce_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            y_qs[idx] = static_cast<int8_t>(q);
            if (y_s) {
                float bsum = wave32_reduce_sum(static_cast<float>(q) * d);
                if (lane == 0) y_s[b] = bsum;
            }
            if (lane == 0) y_d[b] = d;
        }
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        if (branch) { v += branch[i]; x[i] = v; }
        ss = fmaf(v, v, ss);
    }
    ss = wave32_reduce_sum(ss);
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
        const float v    = x[idx] * inv_rms * wi;
        if (y_f32) y_f32[idx] = v;
        const float amax = wave32_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        y_qs[idx] = static_cast<int8_t>(q);
        if (y_s) {
            float bsum = wave32_reduce_sum(static_cast<float>(q) * d);
            if (lane == 0) y_s[b] = bsum;
        }
        if (lane == 0) y_d[b] = d;
    }
}

// Universal Sandwich-Norm Fusion (Decode L==1):
// Single-block LDS-cached + float4 kernel fusing PostRMSNorm(branch) + ResidualAdd(x += branch_norm) + PreRMSNorm(x -> y) + QuantQ8_1(y)!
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
    __shared__ float smem_post[8];
    __shared__ float smem_pre[8];
    __shared__ float sm_inv_post;
    __shared__ float sm_inv_pre;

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
        ss_post = wave32_reduce_sum(ss_post);
        if (lane == 0) smem_post[wid] = ss_post;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem_post[lane] : 0.0f;
            val = wave32_reduce_sum(val);
            if (lane == 0) sm_inv_post = rsqrtf(val / static_cast<float>(D) + eps_post);
        }
        __syncthreads();
        const float inv_post = sm_inv_post;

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
        ss_pre = wave32_reduce_sum(ss_pre);
        if (lane == 0) smem_pre[wid] = ss_pre;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem_pre[lane] : 0.0f;
            val = wave32_reduce_sum(val);
            if (lane == 0) sm_inv_pre = rsqrtf(val / static_cast<float>(D) + eps_pre);
        }
        __syncthreads();
        const float inv_pre = sm_inv_pre;

        for (int b = wid; b < n_blocks; b += n_warps) {
            const int idx   = (b << 5) + lane;
            const float wpr = add_one_pre ? (1.0f + w_pre[idx]) : w_pre[idx];
            const float v   = sm_b[idx] * inv_pre * wpr;
            if (y_f32) y_f32[idx] = v;
            const float amax = wave32_allreduce_max(fabsf(v));
            const float d    = amax * (1.0f / 127.0f);
            const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi = __float2int_rn(v * id);
            qi = max(-127, min(127, qi));
            y_qs[idx] = static_cast<int8_t>(qi);
            if (y_s) {
                float bsum = wave32_reduce_sum(static_cast<float>(qi) * d);
                if (lane == 0) y_s[b] = bsum;
            }
            if (lane == 0) y_d[b] = d;
        }
        return;
    }

    float ss_post = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float bv = branch[i];
        ss_post = fmaf(bv, bv, ss_post);
    }
    ss_post = wave32_reduce_sum(ss_post);
    if (lane == 0) smem_post[wid] = ss_post;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem_post[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) sm_inv_post = rsqrtf(val / static_cast<float>(D) + eps_post);
    }
    __syncthreads();
    const float inv_post = sm_inv_post;

    float ss_pre = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float wp = add_one_post ? (1.0f + w_post[i]) : w_post[i];
        const float xv = x[i] + branch[i] * inv_post * wp;
        x[i] = xv;
        ss_pre = fmaf(xv, xv, ss_pre);
    }
    ss_pre = wave32_reduce_sum(ss_pre);
    if (lane == 0) smem_pre[wid] = ss_pre;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem_pre[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) sm_inv_pre = rsqrtf(val / static_cast<float>(D) + eps_pre);
    }
    __syncthreads();
    const float inv_pre = sm_inv_pre;

    for (int b = wid; b < n_blocks; b += n_warps) {
        const int idx = (b << 5) + lane;
        const float wpr = add_one_pre ? (1.0f + w_pre[idx]) : w_pre[idx];
        const float v   = x[idx] * inv_pre * wpr;
        if (y_f32) y_f32[idx] = v;
        const float amax = wave32_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * id);
        qi = max(-127, min(127, qi));
        y_qs[idx] = static_cast<int8_t>(qi);
        if (y_s) {
            float bsum = wave32_reduce_sum(static_cast<float>(qi) * d);
            if (lane == 0) y_s[b] = bsum;
        }
        if (lane == 0) y_d[b] = d;
    }
}

// Prefill (L > 1): Fused optional ResidualAdd + RMSNorm + dynamic per-token scaled FP16 emission
// Guaranteeing every FP16 element is in [-16, +16] prevents FP16 overflow on high-magnitude models
// while preserving full 11-bit FP16 mantissa precision and 76-105 TFLOPS FP16 WMMA speed!
__global__ void fused_residual_rmsnorm_to_f16_prefill_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w,
    float* __restrict__ y_f32,
    __half* __restrict__ y_f16,
    float* __restrict__ y_row_scales,
    int L,
    int D,
    float eps,
    bool add_one = false) {
    const int row = blockIdx.x;
    if (row >= L) return;
    float*       xr = x + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* br = branch ? (branch + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    float*       yr = y_f32 ? (y_f32 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    __half*      yh = y_f16 ? (y_f16 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float smem_ss[8];
    __shared__ float smem_mx[8];
    __shared__ float sm_inv_rms;
    __shared__ float sm_inv_rs;

    if (D <= 8192 && (D & 3) == 0) {
        __shared__ float sm_x[8192];
        const int d4 = D >> 2;
        float4*       x4 = reinterpret_cast<float4*>(xr);
        const float4* b4 = br ? reinterpret_cast<const float4*>(br) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(w);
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
        ss = wave32_reduce_sum(ss);
        if (lane == 0) smem_ss[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem_ss[lane] : 0.0f;
            val = wave32_reduce_sum(val);
            if (lane == 0) sm_inv_rms = rsqrtf(val / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv_rms = sm_inv_rms;
        const float b1 = add_one ? 1.0f : 0.0f;
        float4* yr4 = reinterpret_cast<float4*>(yr);
        float amax = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 xv = s4[i];
            const float4 wv = w4[i];
            const float4 ov = make_float4(
                xv.x * inv_rms * (b1 + wv.x),
                xv.y * inv_rms * (b1 + wv.y),
                xv.z * inv_rms * (b1 + wv.z),
                xv.w * inv_rms * (b1 + wv.w));
            if (yr4) yr4[i] = ov;
            s4[i] = ov;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
        }
        if (yh) {
            amax = wave32_allreduce_max(amax);
            if (lane == 0) smem_mx[wid] = amax;
            __syncthreads();
            if (wid == 0) {
                float mx = (lane < n_warps) ? smem_mx[lane] : 0.0f;
                mx = wave32_allreduce_max(mx);
                if (lane == 0) {
                    const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
                    sm_inv_rs = 1.0f / rs;
                    if (y_row_scales) y_row_scales[row] = rs;
                }
            }
            __syncthreads();
            const float inv_rs = sm_inv_rs;
            uint2* yh4 = reinterpret_cast<uint2*>(yh);
            for (int i = tid; i < d4; i += blockDim.x) {
                const float4 ov = s4[i];
                const __half2 h0 = __floats2half2_rn(ov.x * inv_rs, ov.y * inv_rs);
                const __half2 h1 = __floats2half2_rn(ov.z * inv_rs, ov.w * inv_rs);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&h0);
                pack.y = *reinterpret_cast<const uint32_t*>(&h1);
                yh4[i] = pack;
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xr[i];
        if (br) { v += br[i]; xr[i] = v; }
        ss = fmaf(v, v, ss);
    }
    ss = wave32_reduce_sum(ss);
    if (lane == 0) smem_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem_ss[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) sm_inv_rms = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;
    float amax = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float wi = add_one ? (1.0f + w[i]) : w[i];
        const float v  = xr[i] * inv_rms * wi;
        if (yr) yr[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    if (yh) {
        amax = wave32_allreduce_max(amax);
        if (lane == 0) smem_mx[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < n_warps) ? smem_mx[lane] : 0.0f;
            mx = wave32_allreduce_max(mx);
            if (lane == 0) {
                const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
                sm_inv_rs = 1.0f / rs;
                if (y_row_scales) y_row_scales[row] = rs;
            }
        }
        __syncthreads();
        const float inv_rs = sm_inv_rs;
        for (int i = tid; i < D; i += blockDim.x) {
            const float wi = add_one ? (1.0f + w[i]) : w[i];
            yh[i] = __float2half((xr[i] * inv_rms * wi) * inv_rs);
        }
    }
}

// Universal Sandwich-Norm Fusion (Prefill L > 1):
// 1 block/token LDS-cached + float4/half2 PostRMSNorm(branch) + ResidualAdd + PreRMSNorm + dynamic scaled FP16!
__global__ void fused_postnorm_res_prenorm_prefill_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w_post,
    const float* __restrict__ w_pre,
    float* __restrict__ y_f32,
    __half* __restrict__ y_f16,
    float* __restrict__ y_row_scales,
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
    __half*      yh = y_f16 ? (y_f16 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float smem_post[8];
    __shared__ float smem_pre[8];
    __shared__ float smem_mx[8];
    __shared__ float sm_inv_post;
    __shared__ float sm_inv_pre;
    __shared__ float sm_inv_rs;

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
        ss_post = wave32_reduce_sum(ss_post);
        if (lane == 0) smem_post[wid] = ss_post;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem_post[lane] : 0.0f;
            val = wave32_reduce_sum(val);
            if (lane == 0) sm_inv_post = rsqrtf(val / static_cast<float>(D) + eps_post);
        }
        __syncthreads();
        const float inv_post = sm_inv_post;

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
        ss_pre = wave32_reduce_sum(ss_pre);
        if (lane == 0) smem_pre[wid] = ss_pre;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < n_warps) ? smem_pre[lane] : 0.0f;
            val = wave32_reduce_sum(val);
            if (lane == 0) sm_inv_pre = rsqrtf(val / static_cast<float>(D) + eps_pre);
        }
        __syncthreads();
        const float inv_pre = sm_inv_pre;
        const float bpre = add_one_pre ? 1.0f : 0.0f;
        float4* yr4 = reinterpret_cast<float4*>(yr);
        float amax = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 xv = s4[i];
            const float4 wr = wr4[i];
            const float4 ov = make_float4(
                xv.x * inv_pre * (bpre + wr.x),
                xv.y * inv_pre * (bpre + wr.y),
                xv.z * inv_pre * (bpre + wr.z),
                xv.w * inv_pre * (bpre + wr.w));
            if (yr4) yr4[i] = ov;
            s4[i] = ov;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
        }
        if (yh) {
            amax = wave32_allreduce_max(amax);
            if (lane == 0) smem_mx[wid] = amax;
            __syncthreads();
            if (wid == 0) {
                float mx = (lane < n_warps) ? smem_mx[lane] : 0.0f;
                mx = wave32_allreduce_max(mx);
                if (lane == 0) {
                    const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
                    sm_inv_rs = 1.0f / rs;
                    if (y_row_scales) y_row_scales[row] = rs;
                }
            }
            __syncthreads();
            const float inv_rs = sm_inv_rs;
            uint2* yh4 = reinterpret_cast<uint2*>(yh);
            for (int i = tid; i < d4; i += blockDim.x) {
                const float4 ov = s4[i];
                const __half2 h0 = __floats2half2_rn(ov.x * inv_rs, ov.y * inv_rs);
                const __half2 h1 = __floats2half2_rn(ov.z * inv_rs, ov.w * inv_rs);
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
    ss_post = wave32_reduce_sum(ss_post);
    if (lane == 0) smem_post[wid] = ss_post;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem_post[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) sm_inv_post = rsqrtf(val / static_cast<float>(D) + eps_post);
    }
    __syncthreads();
    const float inv_post = sm_inv_post;

    float ss_pre = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float wp = add_one_post ? (1.0f + w_post[i]) : w_post[i];
        const float xv = xr[i] + br[i] * inv_post * wp;
        xr[i] = xv;
        ss_pre = fmaf(xv, xv, ss_pre);
    }
    ss_pre = wave32_reduce_sum(ss_pre);
    if (lane == 0) smem_pre[wid] = ss_pre;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem_pre[lane] : 0.0f;
        val = wave32_reduce_sum(val);
        if (lane == 0) sm_inv_pre = rsqrtf(val / static_cast<float>(D) + eps_pre);
    }
    __syncthreads();
    const float inv_pre = sm_inv_pre;

    float amax = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float wpr = add_one_pre ? (1.0f + w_pre[i]) : w_pre[i];
        const float v   = xr[i] * inv_pre * wpr;
        if (yr) yr[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    if (yh) {
        amax = wave32_allreduce_max(amax);
        if (lane == 0) smem_mx[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < n_warps) ? smem_mx[lane] : 0.0f;
            mx = wave32_allreduce_max(mx);
            if (lane == 0) {
                const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
                sm_inv_rs = 1.0f / rs;
                if (y_row_scales) y_row_scales[row] = rs;
            }
        }
        __syncthreads();
        const float inv_rs = sm_inv_rs;
        for (int i = tid; i < D; i += blockDim.x) {
            const float wpr = add_one_pre ? (1.0f + w_pre[i]) : w_pre[i];
            yh[i] = __float2half((xr[i] * inv_pre * wpr) * inv_rs);
        }
    }
}

// Universal Fused Prefill (L > 1) Q/K Per-Head Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache (1 launch!)
__global__ void fused_qk_norm_rope_kv_cache_prefill_kernel(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_in,
    __half* __restrict__ k_cache_layer,
    const float* __restrict__ v_in,
    __half* __restrict__ v_cache_layer,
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
        __half*      dst = v_cache_layer + static_cast<size_t>(dst_pos) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int i = tid; i < head_dim; i += blockDim.x) dst[i] = __float2half(src[i]);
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
        ss = wave32_reduce_sum(ss);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < (blockDim.x >> 5)) ? sm_red[lane] : 0.0f;
            val = wave32_reduce_sum(val);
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
    __half* dst_k = is_q ? nullptr : (k_cache_layer + static_cast<size_t>(dst_pos_k) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim));

    for (int i = tid; i < half_dim; i += blockDim.x) {
        if (i < half_r) {
            float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
            if (rope_freqs) {
                const float rf = rope_freqs[i];
                freq = (rf > 1e20f) ? 0.0f : (freq / rf);
            }
            float s, c;
            __sincosf(static_cast<float>(pos) * freq, &s, &c);
            const int i0 = interleaved ? (i * 2) : i;
            const int i1 = interleaved ? (i * 2 + 1) : (i + half_r);
            const float x0 = sm[i0];
            const float x1 = sm[i1];
            const float o0 = x0 * c - x1 * s;
            const float o1 = x0 * s + x1 * c;
            if (is_q) { dst_q[i0] = o0; dst_q[i1] = o1; }
            else      { dst_k[i0] = __float2half(o0); dst_k[i1] = __float2half(o1); }
        } else {
            const int p0 = rdim + (i - half_r) * 2;
            if (is_q) { dst_q[p0] = sm[p0]; dst_q[p0 + 1] = sm[p0 + 1]; }
            else      { dst_k[p0] = __float2half(sm[p0]); dst_k[p0 + 1] = __float2half(sm[p0 + 1]); }
        }
    }
}

// Universal Fused Decode Q/K Per-Head Norm (optional) + Q-RoPE + K-RoPE-Cache + V-Cache (1 launch!)
__global__ void fused_qk_norm_rope_kv_cache_decode_kernel(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_in,
    __half* __restrict__ k_cache_layer,
    const float* __restrict__ v_in,
    __half* __restrict__ v_cache_layer,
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
    const int b      = blockIdx.x + b_offset;
    const int tid    = threadIdx.x;
    const int pos    = *d_pos;
    const int kv_dim = n_head_kv * head_dim;

    if (b >= n_head_q + n_head_kv) {
        const int h = b - n_head_q - n_head_kv;
        if (h >= n_head_kv) return;
        const int dst_pos = (ring_len_v > 0) ? (pos % ring_len_v) : pos;
        const float* src = v_in + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        __half*      dst = v_cache_layer + static_cast<size_t>(dst_pos) * static_cast<size_t>(kv_dim) +
                           static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int i = tid; i < head_dim; i += blockDim.x) dst[i] = __float2half(src[i]);
        return;
    }

    const bool   is_q = (b < n_head_q);
    const int    h    = is_q ? b : (b - n_head_q);
    const float* src  = (is_q ? q_in : k_in) + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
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
        ss = wave32_reduce_sum(ss);
        if (lane == 0) sm_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < (blockDim.x >> 5)) ? sm_red[lane] : 0.0f;
            val = wave32_reduce_sum(val);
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
    __half* dst_k = is_q ? nullptr : (k_cache_layer + static_cast<size_t>(dst_pos_k) * static_cast<size_t>(kv_dim) + static_cast<size_t>(h) * static_cast<size_t>(head_dim));

    for (int i = tid; i < half_dim; i += blockDim.x) {
        if (i < half_r) {
            float freq = powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(rdim));
            if (rope_freqs) {
                const float rf = rope_freqs[i];
                freq = (rf > 1e20f) ? 0.0f : (freq / rf);
            }
            float s, c;
            __sincosf(static_cast<float>(pos) * freq, &s, &c);
            const int i0 = interleaved ? (i * 2) : i;
            const int i1 = interleaved ? (i * 2 + 1) : (i + half_r);
            const float x0 = sm[i0];
            const float x1 = sm[i1];
            const float o0 = x0 * c - x1 * s;
            const float o1 = x0 * s + x1 * c;
            if (is_q) { dst_q[i0] = o0; dst_q[i1] = o1; }
            else      { dst_k[i0] = __float2half(o0); dst_k[i1] = __float2half(o1); }
        } else {
            const int p0 = rdim + (i - half_r) * 2;
            if (is_q) { dst_q[p0] = sm[p0]; dst_q[p0 + 1] = sm[p0 + 1]; }
            else      { dst_k[p0] = __float2half(sm[p0]); dst_k[p0 + 1] = __float2half(sm[p0 + 1]); }
        }
    }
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

// F16 / F32 GEMV 回退与解量化辅助 (supports fused in-place residual add so y == residual never clobbers residual!)
__global__ void gemv_f16_kernel(const __half* __restrict__ w,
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
    const __half* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    if ((in_dim & 1) == 0) {
        const __half2* wr2 = reinterpret_cast<const __half2*>(wr);
        const float2*  x2  = reinterpret_cast<const float2*>(x);
        const int n2 = in_dim >> 1;
        for (int i = lane; i < n2; i += 32) {
            const float2 wf = __half22float2(wr2[i]);
            const float2 xv = x2[i];
            acc = fmaf(wf.x, xv.x, fmaf(wf.y, xv.y, acc));
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) {
            acc = fmaf(__half2float(wr[i]), x[i], acc);
        }
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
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
    if ((in_dim & 3) == 0) {
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* x4  = reinterpret_cast<const float4*>(x);
        const int n4 = in_dim >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 wv = wr4[i];
            const float4 xv = x4[i];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) {
            acc = fmaf(wr[i], x[i], acc);
        }
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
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
    __shared__ float sm_s[8];
    __shared__ float sm_v[8];
    __shared__ float sm_mean;
    __shared__ float sm_inv_std;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm_s[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float mean = (lane < (blockDim.x >> 5)) ? sm_s[lane] : 0.0f;
        mean = wave32_reduce_sum(mean) / static_cast<float>(dim);
        if (lane == 0) sm_mean = mean;
    }
    __syncthreads();
    const float mean = sm_mean;

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        var = fmaf(d, d, var);
    }
    var = wave32_reduce_sum(var);
    if (lane == 0) sm_v[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm_v[lane] : 0.0f;
        v = wave32_reduce_sum(v) / static_cast<float>(dim);
        if (lane == 0) sm_inv_std = rsqrtf(v + eps);
    }
    __syncthreads();
    const float inv_std = sm_inv_std;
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

// Per-token dynamically scaled F32 -> F16 cast (1 block per token; guarantees every F16 elem in [-16, +16]!)
__global__ void cast_f32_to_f16_rowscaled_kernel(const float* __restrict__ src,
                                                 __half* __restrict__ dst,
                                                 float* __restrict__ row_scales,
                                                 int L,
                                                 int D) {
    const int row = blockIdx.x;
    if (row >= L) return;
    const float* xr = src + static_cast<size_t>(row) * static_cast<size_t>(D);
    __half*      yh = dst + static_cast<size_t>(row) * static_cast<size_t>(D);

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float smem[32];

    float amax = 0.0f;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 v = x4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = tid; i < D; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    }
    amax = wave32_allreduce_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? smem[lane] : 0.0f;
        mx = wave32_allreduce_max(mx);
        if (lane == 0) {
            const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
            smem[0] = 1.0f / rs;
            row_scales[row] = rs;
        }
    }
    __syncthreads();
    const float inv_rs = smem[0];

    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        uint2* yh4 = reinterpret_cast<uint2*>(yh);
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 v = x4[i];
            const __half2 h0 = __floats2half2_rn(v.x * inv_rs, v.y * inv_rs);
            const __half2 h1 = __floats2half2_rn(v.z * inv_rs, v.w * inv_rs);
            uint2 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(&h0);
            pack.y = *reinterpret_cast<const uint32_t*>(&h1);
            yh4[i] = pack;
        }
    } else {
        for (int i = tid; i < D; i += blockDim.x) yh[i] = __float2half(xr[i] * inv_rs);
    }
}

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base >= n) return;
    if (base + 3u < n) {
        const float4 v = reinterpret_cast<const float4*>(src)[idx4];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h0);
        pack.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(dst)[idx4] = pack;
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __float2half(src[i]);
    }
}

__global__ void cast_f16_to_f32_bias_res_kernel(const __half* __restrict__ src,
                                                const float* __restrict__ bias,
                                                float* __restrict__ dst,
                                                int L,
                                                int out_dim,
                                                bool accumulate) {
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(out_dim);
    if ((out_dim & 1) == 0) {
        const size_t idx2 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t base = idx2 << 1;
        if (base >= total) return;
        const float2 v = __half22float2(reinterpret_cast<const __half2*>(src)[idx2]);
        const int col = static_cast<int>(base % static_cast<size_t>(out_dim));
        float a = v.x + (bias ? bias[col] : 0.0f);
        float b = v.y + (bias ? bias[col + 1] : 0.0f);
        if (accumulate) {
            const float2 prev = reinterpret_cast<const float2*>(dst)[idx2];
            a += prev.x;
            b += prev.y;
        }
        reinterpret_cast<float2*>(dst)[idx2] = make_float2(a, b);
    } else {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int col = static_cast<int>(idx % static_cast<size_t>(out_dim));
        float v = __half2float(src[idx]) + (bias ? bias[col] : 0.0f);
        if (accumulate) v += dst[idx];
        dst[idx] = v;
    }
}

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

__global__ void fused_swiglu_to_f16_kernel(const float* __restrict__ gate,
                                           const float* __restrict__ up,
                                           __half* __restrict__ out_f16,
                                           float* __restrict__ out_f32,
                                           size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float v = (g / (1.0f + __expf(-g))) * up[i];
    if (out_f16) out_f16[i] = __float2half(v);
    if (out_f32) out_f32[i] = v;
}

__global__ void fused_geglu_to_f16_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          __half* __restrict__ out_f16,
                                          float* __restrict__ out_f32,
                                          size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = gelu_tanh_approx(gate[i]) * up[i];
    if (out_f16) out_f16[i] = __float2half(v);
    if (out_f32) out_f32[i] = v;
}

template <bool IS_GEGLU>
__global__ void fused_packed_gate_up_f16_act_to_f16_kernel(const __half* __restrict__ gu_f16,
                                                           const float* __restrict__ bg,
                                                           const float* __restrict__ bu,
                                                           const float* __restrict__ in_row_scales,
                                                           __half* __restrict__ out_f16,
                                                           float* __restrict__ out_row_scales,
                                                           float* __restrict__ out_f32,
                                                           int L,
                                                           int out_dim) {
    // 1 block per token: computes exact FP32 GeGLU/SwiGLU, dynamic row_scale for overflow-free FP16!
    const int row = blockIdx.x;
    if (row >= L) return;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float smem[32];

    const float in_s = in_row_scales ? in_row_scales[row] : 1.0f;
    const __half* g_row = gu_f16 + static_cast<size_t>(row) * static_cast<size_t>(out_dim * 2);
    const __half* u_row = g_row + out_dim;
    __half* o_h_row = out_f16 ? (out_f16 + static_cast<size_t>(row) * static_cast<size_t>(out_dim)) : nullptr;
    float*  o_f_row = out_f32 ? (out_f32 + static_cast<size_t>(row) * static_cast<size_t>(out_dim)) : nullptr;

    float amax = 0.0f;
    if ((out_dim & 1) == 0) {
        const int d2 = out_dim >> 1;
        const __half2* g2 = reinterpret_cast<const __half2*>(g_row);
        const __half2* u2 = reinterpret_cast<const __half2*>(u_row);
        float2* of2 = reinterpret_cast<float2*>(o_f_row);
        for (int i = tid; i < d2; i += blockDim.x) {
            const int c = i << 1;
            const float2 gv = __half22float2(g2[i]);
            const float2 uv = __half22float2(u2[i]);
            const float g0 = fmaf(gv.x, in_s, bg ? bg[c]     : 0.0f);
            const float g1 = fmaf(gv.y, in_s, bg ? bg[c + 1] : 0.0f);
            const float u0 = fmaf(uv.x, in_s, bu ? bu[c]     : 0.0f);
            const float u1 = fmaf(uv.y, in_s, bu ? bu[c + 1] : 0.0f);
            const float v0 = (IS_GEGLU ? gelu_tanh_approx(g0) : (g0 / (1.0f + __expf(-g0)))) * u0;
            const float v1 = (IS_GEGLU ? gelu_tanh_approx(g1) : (g1 / (1.0f + __expf(-g1)))) * u1;
            if (of2) of2[i] = make_float2(v0, v1);
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    } else {
        for (int c = tid; c < out_dim; c += blockDim.x) {
            const float g = fmaf(__half2float(g_row[c]), in_s, bg ? bg[c] : 0.0f);
            const float u = fmaf(__half2float(u_row[c]), in_s, bu ? bu[c] : 0.0f);
            const float v = (IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + __expf(-g)))) * u;
            if (o_f_row) o_f_row[c] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    if (!o_h_row) return;
    amax = wave32_allreduce_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? smem[lane] : 0.0f;
        mx = wave32_allreduce_max(mx);
        if (lane == 0) {
            const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
            smem[0] = 1.0f / rs;
            if (out_row_scales) out_row_scales[row] = rs;
        }
    }
    __syncthreads();
    const float inv_rs = smem[0];

    if ((out_dim & 1) == 0) {
        const int d2 = out_dim >> 1;
        const __half2* g2 = reinterpret_cast<const __half2*>(g_row);
        const __half2* u2 = reinterpret_cast<const __half2*>(u_row);
        __half2* oh2 = reinterpret_cast<__half2*>(o_h_row);
        if (o_f_row) {
            const float2* of2 = reinterpret_cast<const float2*>(o_f_row);
            for (int i = tid; i < d2; i += blockDim.x) {
                const float2 v = of2[i];
                oh2[i] = __floats2half2_rn(v.x * inv_rs, v.y * inv_rs);
            }
        } else {
            for (int i = tid; i < d2; i += blockDim.x) {
                const int c = i << 1;
                const float2 gv = __half22float2(g2[i]);
                const float2 uv = __half22float2(u2[i]);
                const float g0 = fmaf(gv.x, in_s, bg ? bg[c]     : 0.0f);
                const float g1 = fmaf(gv.y, in_s, bg ? bg[c + 1] : 0.0f);
                const float u0 = fmaf(uv.x, in_s, bu ? bu[c]     : 0.0f);
                const float u1 = fmaf(uv.y, in_s, bu ? bu[c + 1] : 0.0f);
                const float v0 = (IS_GEGLU ? gelu_tanh_approx(g0) : (g0 / (1.0f + __expf(-g0)))) * u0;
                const float v1 = (IS_GEGLU ? gelu_tanh_approx(g1) : (g1 / (1.0f + __expf(-g1)))) * u1;
                oh2[i] = __floats2half2_rn(v0 * inv_rs, v1 * inv_rs);
            }
        }
    } else {
        for (int c = tid; c < out_dim; c += blockDim.x) {
            const float v = o_f_row
                ? o_f_row[c]
                : ((IS_GEGLU ? gelu_tanh_approx(fmaf(__half2float(g_row[c]), in_s, bg ? bg[c] : 0.0f))
                             : (fmaf(__half2float(g_row[c]), in_s, bg ? bg[c] : 0.0f) /
                                (1.0f + __expf(-fmaf(__half2float(g_row[c]), in_s, bg ? bg[c] : 0.0f))))) *
                   fmaf(__half2float(u_row[c]), in_s, bu ? bu[c] : 0.0f));
            o_h_row[c] = __float2half(v * inv_rs);
        }
    }
}

template <bool IS_GEGLU>
__global__ void fused_split_gate_up_f16_act_to_f16_kernel(const __half* __restrict__ g_f16,
                                                          const __half* __restrict__ u_f16,
                                                          const float* __restrict__ bg,
                                                          const float* __restrict__ bu,
                                                          const float* __restrict__ in_row_scales,
                                                          __half* __restrict__ out_f16,
                                                          float* __restrict__ out_row_scales,
                                                          float* __restrict__ out_f32,
                                                          int L,
                                                          int out_dim) {
    // 1 block per token: computes exact FP32 GeGLU/SwiGLU + dynamic row_scale -> overflow-free FP16!
    const int row = blockIdx.x;
    if (row >= L) return;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int lane    = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float smem[32];

    const float in_s = in_row_scales ? in_row_scales[row] : 1.0f;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(out_dim);
    const __half* g_row = g_f16 + row_off;
    const __half* u_row = u_f16 + row_off;
    __half* o_h_row = out_f16 ? (out_f16 + row_off) : nullptr;
    float*  o_f_row = out_f32 ? (out_f32 + row_off) : nullptr;

    float amax = 0.0f;
    if ((out_dim & 1) == 0) {
        const int d2 = out_dim >> 1;
        const __half2* g2 = reinterpret_cast<const __half2*>(g_row);
        const __half2* u2 = reinterpret_cast<const __half2*>(u_row);
        float2* of2 = reinterpret_cast<float2*>(o_f_row);
        for (int i = tid; i < d2; i += blockDim.x) {
            const int c = i << 1;
            const float2 gv = __half22float2(g2[i]);
            const float2 uv = __half22float2(u2[i]);
            const float g0 = fmaf(gv.x, in_s, bg ? bg[c]     : 0.0f);
            const float g1 = fmaf(gv.y, in_s, bg ? bg[c + 1] : 0.0f);
            const float u0 = fmaf(uv.x, in_s, bu ? bu[c]     : 0.0f);
            const float u1 = fmaf(uv.y, in_s, bu ? bu[c + 1] : 0.0f);
            const float v0 = (IS_GEGLU ? gelu_tanh_approx(g0) : (g0 / (1.0f + __expf(-g0)))) * u0;
            const float v1 = (IS_GEGLU ? gelu_tanh_approx(g1) : (g1 / (1.0f + __expf(-g1)))) * u1;
            if (of2) of2[i] = make_float2(v0, v1);
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    } else {
        for (int c = tid; c < out_dim; c += blockDim.x) {
            const float g = fmaf(__half2float(g_row[c]), in_s, bg ? bg[c] : 0.0f);
            const float u = fmaf(__half2float(u_row[c]), in_s, bu ? bu[c] : 0.0f);
            const float v = (IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + __expf(-g)))) * u;
            if (o_f_row) o_f_row[c] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    if (!o_h_row) return;
    amax = wave32_allreduce_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? smem[lane] : 0.0f;
        mx = wave32_allreduce_max(mx);
        if (lane == 0) {
            const float rs = (mx > 16.0f) ? (mx * (1.0f / 16.0f)) : 1.0f;
            smem[0] = 1.0f / rs;
            if (out_row_scales) out_row_scales[row] = rs;
        }
    }
    __syncthreads();
    const float inv_rs = smem[0];

    if ((out_dim & 1) == 0) {
        const int d2 = out_dim >> 1;
        const __half2* g2 = reinterpret_cast<const __half2*>(g_row);
        const __half2* u2 = reinterpret_cast<const __half2*>(u_row);
        __half2* oh2 = reinterpret_cast<__half2*>(o_h_row);
        if (o_f_row) {
            const float2* of2 = reinterpret_cast<const float2*>(o_f_row);
            for (int i = tid; i < d2; i += blockDim.x) {
                const float2 v = of2[i];
                oh2[i] = __floats2half2_rn(v.x * inv_rs, v.y * inv_rs);
            }
        } else {
            for (int i = tid; i < d2; i += blockDim.x) {
                const int c = i << 1;
                const float2 gv = __half22float2(g2[i]);
                const float2 uv = __half22float2(u2[i]);
                const float g0 = fmaf(gv.x, in_s, bg ? bg[c]     : 0.0f);
                const float g1 = fmaf(gv.y, in_s, bg ? bg[c + 1] : 0.0f);
                const float u0 = fmaf(uv.x, in_s, bu ? bu[c]     : 0.0f);
                const float u1 = fmaf(uv.y, in_s, bu ? bu[c + 1] : 0.0f);
                const float v0 = (IS_GEGLU ? gelu_tanh_approx(g0) : (g0 / (1.0f + __expf(-g0)))) * u0;
                const float v1 = (IS_GEGLU ? gelu_tanh_approx(g1) : (g1 / (1.0f + __expf(-g1)))) * u1;
                oh2[i] = __floats2half2_rn(v0 * inv_rs, v1 * inv_rs);
            }
        }
    } else {
        for (int c = tid; c < out_dim; c += blockDim.x) {
            const float g = fmaf(__half2float(g_row[c]), in_s, bg ? bg[c] : 0.0f);
            const float u = fmaf(__half2float(u_row[c]), in_s, bu ? bu[c] : 0.0f);
            const float v = o_f_row ? o_f_row[c] : ((IS_GEGLU ? gelu_tanh_approx(g) : (g / (1.0f + __expf(-g)))) * u);
            o_h_row[c] = __float2half(v * inv_rs);
        }
    }
}

__global__ void split_qkv_f16_bias_f32_kernel(const __half* __restrict__ qkv_f16,
                                              const float* __restrict__ bq,
                                              const float* __restrict__ bk,
                                              const float* __restrict__ bv,
                                              const float* __restrict__ row_scales,
                                              float* __restrict__ yq,
                                              float* __restrict__ yk,
                                              float* __restrict__ yv,
                                              int L,
                                              int q_dim,
                                              int k_dim,
                                              int v_dim) {
    const int tot_dim = q_dim + k_dim + v_dim;
    if (((q_dim | k_dim | v_dim) & 1) == 0) {
        const size_t total2 = (static_cast<size_t>(L) * static_cast<size_t>(tot_dim)) >> 1;
        const size_t idx2   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx2 >= total2) return;
        const size_t base = idx2 << 1;
        const int t = static_cast<int>(base / static_cast<size_t>(tot_dim));
        const int c = static_cast<int>(base % static_cast<size_t>(tot_dim));
        const float rs = row_scales ? row_scales[t] : 1.0f;
        const float2 v2 = __half22float2(reinterpret_cast<const __half2*>(qkv_f16)[idx2]);
        if (c < q_dim) {
            const float a = fmaf(v2.x, rs, bq ? bq[c]     : 0.0f);
            const float b = fmaf(v2.y, rs, bq ? bq[c + 1] : 0.0f);
            *reinterpret_cast<float2*>(yq + static_cast<size_t>(t) * static_cast<size_t>(q_dim) + c) = make_float2(a, b);
        } else if (c < q_dim + k_dim) {
            const int kc = c - q_dim;
            const float a = fmaf(v2.x, rs, bk ? bk[kc]     : 0.0f);
            const float b = fmaf(v2.y, rs, bk ? bk[kc + 1] : 0.0f);
            *reinterpret_cast<float2*>(yk + static_cast<size_t>(t) * static_cast<size_t>(k_dim) + kc) = make_float2(a, b);
        } else {
            const int vc = c - q_dim - k_dim;
            const float a = fmaf(v2.x, rs, bv ? bv[vc]     : 0.0f);
            const float b = fmaf(v2.y, rs, bv ? bv[vc + 1] : 0.0f);
            *reinterpret_cast<float2*>(yv + static_cast<size_t>(t) * static_cast<size_t>(v_dim) + vc) = make_float2(a, b);
        }
        return;
    }
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(tot_dim);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<size_t>(tot_dim));
    const int c = static_cast<int>(idx % static_cast<size_t>(tot_dim));
    const float rs = row_scales ? row_scales[t] : 1.0f;
    const float v = __half2float(qkv_f16[idx]) * rs;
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

__global__ void cast_f16_chunk_to_f32_bias_kernel(const __half* __restrict__ src_cm,
                                                  const float* __restrict__ bias,
                                                  const float* __restrict__ row_scales,
                                                  float* __restrict__ dst_cm,
                                                  int r0,
                                                  int rc,
                                                  int out_dim,
                                                  int L,
                                                  bool accumulate = false) {
    if (((r0 | rc | out_dim) & 1) == 0) {
        const size_t rc2  = static_cast<size_t>(rc >> 1);
        const size_t tot2 = rc2 * static_cast<size_t>(L);
        const size_t idx2 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx2 >= tot2) return;
        const int r2 = static_cast<int>(idx2 % rc2);
        const int c  = static_cast<int>(idx2 / rc2);
        const int gr = r0 + (r2 << 1);
        const float rs = row_scales ? row_scales[c] : 1.0f;
        const float2 v = __half22float2(reinterpret_cast<const __half2*>(src_cm)[idx2]);
        float a = fmaf(v.x, rs, bias ? bias[gr]     : 0.0f);
        float b = fmaf(v.y, rs, bias ? bias[gr + 1] : 0.0f);
        float2* dp = reinterpret_cast<float2*>(dst_cm + static_cast<size_t>(c) * static_cast<size_t>(out_dim) + gr);
        if (accumulate) {
            const float2 prev = *dp;
            a += prev.x;
            b += prev.y;
        }
        *dp = make_float2(a, b);
        return;
    }
    const size_t tot = static_cast<size_t>(rc) * static_cast<size_t>(L);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int r = static_cast<int>(idx % static_cast<size_t>(rc));
    const int c = static_cast<int>(idx / static_cast<size_t>(rc));
    const int gr = r0 + r;
    const float rs = row_scales ? row_scales[c] : 1.0f;
    float v = __half2float(src_cm[idx]) * rs;
    if (bias) v += bias[gr];
    float& dst = dst_cm[static_cast<size_t>(c) * static_cast<size_t>(out_dim) + gr];
    dst = accumulate ? (dst + v) : v;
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
__device__ __forceinline__ uint32_t q5_0_sign_mask(uint32_t inv_qh4) {
    return (((inv_qh4 & 0xFu) * 0x02040810u) & 0x10101010u) * 15u;
}

// 6-load 4B-aligned Q5_0 block loader (22B/block: 5x 32b + 1x 16b vs 11x 16b!)
__device__ __forceinline__ void load_q5_0_blk(const uint8_t* bp,
                                              float& dw,
                                              uint32_t& inv_qh,
                                              uint32_t& q0,
                                              uint32_t& q1,
                                              uint32_t& q2,
                                              uint32_t& q3) {
    if ((reinterpret_cast<uintptr_t>(bp) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp);
        const uint32_t w0 = p32[0];
        const uint32_t w1 = p32[1];
        const uint32_t w2 = p32[2];
        const uint32_t w3 = p32[3];
        const uint32_t w4 = p32[4];
        const uint16_t h5 = *reinterpret_cast<const uint16_t*>(bp + 20);
        const uint16_t db = static_cast<uint16_t>(w0 & 0xFFFFu);
        dw     = __half2float(*reinterpret_cast<const __half*>(&db));
        inv_qh = ~((w0 >> 16) | ((w1 & 0xFFFFu) << 16));
        q0     = (w1 >> 16) | (w2 << 16);
        q1     = (w2 >> 16) | (w3 << 16);
        q2     = (w3 >> 16) | (w4 << 16);
        q3     = (w4 >> 16) | (static_cast<uint32_t>(h5) << 16);
    } else {
        const uint16_t  db  = *reinterpret_cast<const uint16_t*>(bp);
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp + 2);
        dw     = __half2float(*reinterpret_cast<const __half*>(&db));
        inv_qh = ~p32[0];
        q0     = p32[1];
        q1     = p32[2];
        q2     = p32[3];
        q3     = p32[4];
    }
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

__device__ __forceinline__ float dot_row_q8_0_q8_1_blk32(const int8_t* __restrict__ w_qs,
                                                         const __half* __restrict__ w_d,
                                                         int row,
                                                         const int8_t* __restrict__ x_qs,
                                                         const float* __restrict__ x_d,
                                                         int in_dim,
                                                         int lane,
                                                         int blk_beg = 0,
                                                         int blk_end = -1) {
    const int n_blocks = in_dim >> 5;
    const int b_end    = (blk_end < 0 || blk_end > n_blocks) ? n_blocks : blk_end;
    const int4*   w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const __half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4*   x_q4     = reinterpret_cast<const int4*>(x_qs);

    float acc = 0.0f;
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
    return wave32_reduce_sum(acc);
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
        const float dw = __half2float(*reinterpret_cast<const __half*>(&d_bits));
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
    return wave32_reduce_sum(acc);
}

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
    return wave32_reduce_sum(acc);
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
    for (int sb = sb_beg + sb_off; sb < s_end; sb += 4) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 144u;
        const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
        const float2 d2   = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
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
    return wave32_reduce_sum(acc);
}

// Coalesced 16-lane/super-block Q6_K dot product (2B-aligned uint16_t loads + SWAR dp4a_i8)
__device__ __forceinline__ float dot_row_q6_k_q8_1(const uint8_t* __restrict__ w_raw,
                                                   int row,
                                                   const int8_t* __restrict__ x_qs,
                                                   const float* __restrict__ x_d,
                                                   int in_dim,
                                                   int lane,
                                                   int sb_beg = 0,
                                                   int sb_end = -1) {
    const int n_sblocks = in_dim >> 8;
    const int s_end     = (sb_end < 0 || sb_end > n_sblocks) ? n_sblocks : sb_end;
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 210u;

    const int sb_off = lane >> 4;
    const int tid16  = lane & 15;
    const int n      = tid16 >> 3;
    const int seg    = tid16 & 7;
    const int half16 = seg >> 2;
    const int l_base = seg << 2;

    float acc = 0.0f;
    for (int sb = sb_beg + sb_off; sb < s_end; sb += 2) {
        const uint8_t*  bp   = row_ptr + static_cast<size_t>(sb) * 210u;
        const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(bp);
        const int ql0_i = (n * 64 + l_base) >> 1;
        const int qh_i  = (128 + n * 32 + l_base) >> 1;

        const uint32_t ql0 = static_cast<uint32_t>(bp16[ql0_i])      | (static_cast<uint32_t>(bp16[ql0_i + 1])  << 16);
        const uint32_t ql1 = static_cast<uint32_t>(bp16[ql0_i + 16]) | (static_cast<uint32_t>(bp16[ql0_i + 17]) << 16);
        const uint32_t qh  = static_cast<uint32_t>(bp16[qh_i])       | (static_cast<uint32_t>(bp16[qh_i + 1])   << 16);

        const uint16_t d_bits = bp16[104];
        const float    d      = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const int8_t*  sc_p   = reinterpret_cast<const int8_t*>(bp + 192) + n * 8;

        const uint32_t u1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
        const uint32_t u2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
        const uint32_t u3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
        const uint32_t u4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);

        const int q1 = static_cast<int>(((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int q2 = static_cast<int>(((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int q3 = static_cast<int>(((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int q4 = static_cast<int>(((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);

        const int blk_base = sb * 8 + n * 4;
        const int x_base   = (blk_base << 5) + l_base;
        const int x1 = *reinterpret_cast<const int*>(x_qs + x_base + 0);
        const int x2 = *reinterpret_cast<const int*>(x_qs + x_base + 32);
        const int x3 = *reinterpret_cast<const int*>(x_qs + x_base + 64);
        const int x4 = *reinterpret_cast<const int*>(x_qs + x_base + 96);

        const int dot1 = dp4a_i8(q1, x1, 0);
        const int dot2 = dp4a_i8(q2, x2, 0);
        const int dot3 = dp4a_i8(q3, x3, 0);
        const int dot4 = dp4a_i8(q4, x4, 0);

        acc = fmaf(d,
                   static_cast<float>(sc_p[half16 + 0]) * x_d[blk_base + 0] * static_cast<float>(dot1)
                 + static_cast<float>(sc_p[half16 + 2]) * x_d[blk_base + 1] * static_cast<float>(dot2)
                 + static_cast<float>(sc_p[half16 + 4]) * x_d[blk_base + 2] * static_cast<float>(dot3)
                 + static_cast<float>(sc_p[half16 + 6]) * x_d[blk_base + 3] * static_cast<float>(dot4),
                   acc);
    }
    return wave32_reduce_sum(acc);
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

    float acc = dot_row_q8_0_q8_1_blk32(w_qs, w_d, row, x_qs, x_d, in_dim, lane);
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

    float acc = dot_row_q4_0_q8_1(w_raw, row, x_qs, x_d, x_s, in_dim, lane);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (residual) acc += residual[row];
        y[row] = acc;
    }
}

// Native Q5_0 -> Q8_1 dp4a Wave32 GEMV (22 bytes / 32 weights)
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

// 2-Row/Wave Q5_0 GEMV (shares Q8_1 activation loads in registers across 2 rows!)
__global__ void gemv_q5_0_q8_1_2row_kernel(const uint8_t* __restrict__ w_raw,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ residual,
                                           const int8_t* __restrict__ x_qs,
                                           const float* __restrict__ x_d,
                                           float* __restrict__ y,
                                           int out_dim,
                                           int in_dim) {
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 2;
    if (row_base >= out_dim) return;
    const int r0 = row_base;
    const int r1 = (row_base + 1 < out_dim) ? (row_base + 1) : r0;

    const int n_blocks = in_dim >> 5;
    const size_t row_stride = static_cast<size_t>(n_blocks) * 22u;
    const uint8_t* row0 = w_raw + static_cast<size_t>(r0) * row_stride;
    const uint8_t* row1 = w_raw + static_cast<size_t>(r1) * row_stride;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const float xd = x_d[b];
        const int4* x4 = reinterpret_cast<const int4*>(x_qs + (b << 5));
        const int4 v0 = x4[0], v1 = x4[1];

        float dw;
        uint32_t inv_qh, q0, q1, q2, q3;
        load_q5_0_blk(row0 + static_cast<size_t>(b) * 22u, dw, inv_qh, q0, q1, q2, q3);
        int d0 = 0;
        d0 = dp4a_i8(static_cast<int>((q0 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 0)), v0.x, d0);
        d0 = dp4a_i8(static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 16)), v1.x, d0);
        d0 = dp4a_i8(static_cast<int>((q1 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 4)), v0.y, d0);
        d0 = dp4a_i8(static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 20)), v1.y, d0);
        d0 = dp4a_i8(static_cast<int>((q2 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 8)), v0.z, d0);
        d0 = dp4a_i8(static_cast<int>(((q2 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 24)), v1.z, d0);
        d0 = dp4a_i8(static_cast<int>((q3 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 12)), v0.w, d0);
        d0 = dp4a_i8(static_cast<int>(((q3 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 28)), v1.w, d0);
        acc0 = fmaf(dw * xd, static_cast<float>(d0), acc0);

        load_q5_0_blk(row1 + static_cast<size_t>(b) * 22u, dw, inv_qh, q0, q1, q2, q3);
        int d1 = 0;
        d1 = dp4a_i8(static_cast<int>((q0 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 0)), v0.x, d1);
        d1 = dp4a_i8(static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 16)), v1.x, d1);
        d1 = dp4a_i8(static_cast<int>((q1 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 4)), v0.y, d1);
        d1 = dp4a_i8(static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 20)), v1.y, d1);
        d1 = dp4a_i8(static_cast<int>((q2 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 8)), v0.z, d1);
        d1 = dp4a_i8(static_cast<int>(((q2 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 24)), v1.z, d1);
        d1 = dp4a_i8(static_cast<int>((q3 & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 12)), v0.w, d1);
        d1 = dp4a_i8(static_cast<int>(((q3 >> 4) & 0x0F0F0F0Fu) | q5_0_sign_mask(inv_qh >> 28)), v1.w, d1);
        acc1 = fmaf(dw * xd, static_cast<float>(d1), acc1);
    }
    acc0 = wave32_reduce_sum(acc0);
    acc1 = wave32_reduce_sum(acc1);
    if (lane == 0) {
        y[r0] = acc0 + (bias ? bias[r0] : 0.0f) + (residual ? residual[r0] : 0.0f);
        if (row_base + 1 < out_dim) y[r1] = acc1 + (bias ? bias[r1] : 0.0f) + (residual ? residual[r1] : 0.0f);
    }
}

// 1-Row/Wave Q4_K GEMV (for smaller out_dim to maximize CU wave coverage)
__global__ void gemv_q4_k_q8_1_1row_kernel(const uint8_t* __restrict__ w_raw,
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

// Physical-Wall Native Q4_K -> Q8_1 dp4a Wave32 2-Row GEMV (128-bit uint4 header + uint4 qs loads, 2x activation reuse!)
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
            const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
            const float2 d2   = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            const float  d    = d2.x, dmin = d2.y;
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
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
            const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
            const float2 d2   = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            const float  d    = d2.x, dmin = d2.y;
            uint8_t sc0, m0, sc1, m1;
            unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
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

// Physical-Wall Native Q6_K -> Q8_1 dp4a Wave32 GEMV (16-lane/sb coalesced uint16_t loads + SWAR dp4a_i8)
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

// Row-chunked GPU dequant to FP16 for RDNA3 FP16 WMMA Prefill (hipblasGemmEx)
__global__ void dequant_q8_0_soa_rows_to_f16_kernel(const int8_t* __restrict__ w_qs,
                                                    const __half* __restrict__ w_d,
                                                    __half* __restrict__ dst_f16,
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
        const __half2 h0 = __floats2half2_rn(static_cast<float>(qa.x) * sc, static_cast<float>(qa.y) * sc);
        const __half2 h1 = __floats2half2_rn(static_cast<float>(qa.z) * sc, static_cast<float>(qa.w) * sc);
        const __half2 h2 = __floats2half2_rn(static_cast<float>(qb.x) * sc, static_cast<float>(qb.y) * sc);
        const __half2 h3 = __floats2half2_rn(static_cast<float>(qb.z) * sc, static_cast<float>(qb.w) * sc);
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
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_blocks = in_dim >> 5;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(n_blocks);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t bid = tid >> 2;
    const int    j   = static_cast<int>(tid & 3u);
    if (bid >= total_blocks) return;
    const int r = static_cast<int>(bid / n_blocks);
    const int b = static_cast<int>(bid % n_blocks);
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(
        w_raw + (static_cast<size_t>(row_start + r) * n_blocks + b) * 18u);
    const uint16_t d_bits = bp16[0];
    const float    dw     = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const uint32_t q4     = static_cast<uint32_t>(bp16[1 + 2 * j]) |
                            (static_cast<uint32_t>(bp16[2 + 2 * j]) << 16);
    const uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = (q4 >> 24) & 0xFFu;
    const __half2 lo0 = __floats2half2_rn(dw * (static_cast<int>(b0 & 0xFu) - 8), dw * (static_cast<int>(b1 & 0xFu) - 8));
    const __half2 lo1 = __floats2half2_rn(dw * (static_cast<int>(b2 & 0xFu) - 8), dw * (static_cast<int>(b3 & 0xFu) - 8));
    const __half2 hi0 = __floats2half2_rn(dw * (static_cast<int>(b0 >> 4)   - 8), dw * (static_cast<int>(b1 >> 4)   - 8));
    const __half2 hi1 = __floats2half2_rn(dw * (static_cast<int>(b2 >> 4)   - 8), dw * (static_cast<int>(b3 >> 4)   - 8));
    __half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (b << 5));
    reinterpret_cast<uint2*>(out)[j]     = make_uint2(*reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
    reinterpret_cast<uint2*>(out)[j + 4] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
}

__global__ void dequant_q5_0_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_blocks = in_dim >> 5;
    const size_t total_blocks = static_cast<size_t>(n_rows) * static_cast<size_t>(n_blocks);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t bid = tid >> 2;
    const int    j   = static_cast<int>(tid & 3u);
    if (bid >= total_blocks) return;
    const int r = static_cast<int>(bid / n_blocks);
    const int b = static_cast<int>(bid % n_blocks);
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(
        w_raw + (static_cast<size_t>(row_start + r) * n_blocks + b) * 22u);
    const uint16_t d_bits = bp16[0];
    const float    dw     = __half2float(*reinterpret_cast<const __half*>(&d_bits));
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
    const __half2 lo0 = __floats2half2_rn(dw * l0, dw * l1);
    const __half2 lo1 = __floats2half2_rn(dw * l2, dw * l3);
    const __half2 hi0 = __floats2half2_rn(dw * h0, dw * h1);
    const __half2 hi1 = __floats2half2_rn(dw * h2, dw * h3);
    __half* out = dst_f16 + (static_cast<size_t>(r) * in_dim + (b << 5));
    reinterpret_cast<uint2*>(out)[j]     = make_uint2(*reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&lo1));
    reinterpret_cast<uint2*>(out)[j + 4] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi0), *reinterpret_cast<const uint32_t*>(&hi1));
}

// 8 threads per Q4_K super-block (4 super-blocks/wave): 128-bit uint4 header + 128-bit uint4 (8 half) stores!
__global__ void dequant_q4_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_sblocks = in_dim >> 8;
    const size_t total_sb = static_cast<size_t>(n_rows) * static_cast<size_t>(n_sblocks);
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t sbid = tid >> 3;
    const int    l8   = static_cast<int>(tid & 7u); // 0..7 -> 4 consecutive bytes = 4 lo + 4 hi weights
    if (sbid >= total_sb) return;
    const int r  = static_cast<int>(sbid / n_sblocks);
    const int sb = static_cast<int>(sbid % n_sblocks);
    const uint8_t* bp = w_raw + (static_cast<size_t>(row_start + r) * n_sblocks + sb) * 144u;
    const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
    const float2 d2   = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    const float  d    = d2.x;
    const float  dmin = d2.y;
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(bp + 16);
    uint2* out4 = reinterpret_cast<uint2*>(dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8)));
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
        const float d0 = d * sc0, min0 = dmin * m0;
        const float d1 = d * sc1, min1 = dmin * m1;
        const uint32_t w4 = qs32[g * 8 + l8];
        const uint8_t b0 = w4 & 0xFFu, b1 = (w4 >> 8) & 0xFFu, b2 = (w4 >> 16) & 0xFFu, b3 = (w4 >> 24) & 0xFFu;
        const __half2 lo0 = __floats2half2_rn(d0 * static_cast<float>(b0 & 0xFu) - min0,
                                              d0 * static_cast<float>(b1 & 0xFu) - min0);
        const __half2 lo1 = __floats2half2_rn(d0 * static_cast<float>(b2 & 0xFu) - min0,
                                              d0 * static_cast<float>(b3 & 0xFu) - min0);
        const __half2 hi0 = __floats2half2_rn(d1 * static_cast<float>(b0 >> 4)   - min1,
                                              d1 * static_cast<float>(b1 >> 4)   - min1);
        const __half2 hi1 = __floats2half2_rn(d1 * static_cast<float>(b2 >> 4)   - min1,
                                              d1 * static_cast<float>(b3 >> 4)   - min1);
        out4[(2 * g + 0) * 8 + l8] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo0),
                                                *reinterpret_cast<const uint32_t*>(&lo1));
        out4[(2 * g + 1) * 8 + l8] = make_uint2(*reinterpret_cast<const uint32_t*>(&hi0),
                                                *reinterpret_cast<const uint32_t*>(&hi1));
    }
}

// 16 threads per Q6_K super-block (2 super-blocks/wave): uint16_t coalesced loads + uint2 (4 half) coalesced stores!
__global__ void dequant_q6_k_rows_to_f16_kernel(const uint8_t* __restrict__ w_raw,
                                                __half* __restrict__ dst_f16,
                                                int row_start,
                                                int n_rows,
                                                int in_dim) {
    const int n_sblocks = in_dim >> 8;
    const size_t total_sb = static_cast<size_t>(n_rows) * static_cast<size_t>(n_sblocks);
    const size_t tid  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t sbid = tid >> 4;
    const int    l16  = static_cast<int>(tid & 15u); // 0..15 -> 2 consecutive weights per group (x4 groups x2 halves = 16 weights)
    if (sbid >= total_sb) return;
    const int r  = static_cast<int>(sbid / n_sblocks);
    const int sb = static_cast<int>(sbid % n_sblocks);
    const uint8_t*  bp   = w_raw + (static_cast<size_t>(row_start + r) * n_sblocks + sb) * 210u;
    const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(bp);
    const uint16_t  d_b  = bp16[104];
    const float     d    = __half2float(*reinterpret_cast<const __half*>(&d_b));
    const int8_t*   sc   = reinterpret_cast<const int8_t*>(bp + 192);
    __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + (static_cast<size_t>(r) * in_dim + (sb << 8)));
    const int is = l16 >> 3; // 0 for l16 in [0..7] (elems 0..15), 1 for l16 in [8..15] (elems 16..31)
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint16_t qlo0 = bp16[n * 32 + l16];
        const uint16_t qlo1 = bp16[n * 32 + 16 + l16];
        const uint16_t qhi  = bp16[64 + n * 16 + l16];
        const int8_t*  sc_p = sc + n * 8;
        __half2* on2 = out2 + n * 64;

        const uint8_t a0 = qlo0 & 0xFFu, a1 = qlo0 >> 8;
        const uint8_t b0 = qlo1 & 0xFFu, b1 = qlo1 >> 8;
        const uint8_t h0 = qhi  & 0xFFu, h1 = qhi  >> 8;

        const float s0 = d * static_cast<float>(sc_p[is + 0]);
        const float s2 = d * static_cast<float>(sc_p[is + 2]);
        const float s4 = d * static_cast<float>(sc_p[is + 4]);
        const float s6 = d * static_cast<float>(sc_p[is + 6]);

        on2[l16 +  0] = __floats2half2_rn(s0 * (static_cast<int>((a0 & 0xFu) | (((h0 >> 0) & 3u) << 4)) - 32),
                                          s0 * (static_cast<int>((a1 & 0xFu) | (((h1 >> 0) & 3u) << 4)) - 32));
        on2[l16 + 16] = __floats2half2_rn(s2 * (static_cast<int>((b0 & 0xFu) | (((h0 >> 2) & 3u) << 4)) - 32),
                                          s2 * (static_cast<int>((b1 & 0xFu) | (((h1 >> 2) & 3u) << 4)) - 32));
        on2[l16 + 32] = __floats2half2_rn(s4 * (static_cast<int>((a0 >> 4)   | (((h0 >> 4) & 3u) << 4)) - 32),
                                          s4 * (static_cast<int>((a1 >> 4)   | (((h1 >> 4) & 3u) << 4)) - 32));
        on2[l16 + 48] = __floats2half2_rn(s6 * (static_cast<int>((b0 >> 4)   | (((h0 >> 6) & 3u) << 4)) - 32),
                                          s6 * (static_cast<int>((b1 >> 4)   | (((h1 >> 6) & 3u) << 4)) - 32));
    }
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
    const float     dw   = __half2float(*reinterpret_cast<const __half*>(&d_bits));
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

// Fast vectorized low-LDS GQA Decode Attention (HEAD_DIM = 64 / 128 / 256) with optional fused Q8_1 output
template <int HEAD_DIM>
__global__ void gqa_attention_decode_fast_f16_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int n_past,
    const int* __restrict__ d_pos,
    float scale,
    int ring_len,
    int8_t* __restrict__ out_q8_qs = nullptr,
    float* __restrict__ out_q8_d   = nullptr,
    float* __restrict__ out_q8_s   = nullptr) {
    constexpr int HALF2_D = HEAD_DIM >> 1;
    constexpr int N_PAIR  = HALF2_D / 32;
    const int h = blockIdx.x;
    if (h >= n_head) return;

    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    const int raw_len = (d_pos ? *d_pos : n_past) + 1;
    const int kv_len  = (ring_len > 0 && raw_len > ring_len) ? ring_len : raw_len;
    const int kv_h    = h / (n_head / n_head_kv);
    const int kv_dim  = n_head_kv * HEAD_DIM;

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
    for (int t = wid; t < kv_len; t += n_warps) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
        const __half2* kt2 = reinterpret_cast<const __half2*>(k_cache + base);
        const __half2* vt2 = reinterpret_cast<const __half2*>(v_cache + base);

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const float2 kf = __half22float2(kt2[lane + e * 32]);
            dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
        }
        dot = wave32_allreduce_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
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
    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
    #pragma unroll
    for (int e = 0; e < N_PAIR; ++e) {
        const int p = lane + e * 32;
        sm_o[wid][(p << 1) + 0] = o_reg[e].x;
        sm_o[wid][(p << 1) + 1] = o_reg[e].y;
    }
    __syncthreads();

    constexpr int OUT_WARPS = HEAD_DIM >> 5;
    if (wid < OUT_WARPS) {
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
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const int d    = (wid << 5) + lane;
        const int gidx = h * HEAD_DIM + d;
        float acc = 0.0f;
        for (int w = 0; w < n_warps; ++w) acc = fmaf(sm_o[w][d], w_fac[w], acc);
        const float val = acc * inv_l;
        out[gidx] = val;

        if (out_q8_qs) {
            const int blk = gidx >> 5;
            const float amax = wave32_allreduce_max(fabsf(val));
            const float sc   = amax * (1.0f / 127.0f);
            const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi = __float2int_rn(val * id);
            qi = max(-127, min(127, qi));
            out_q8_qs[gidx] = static_cast<int8_t>(qi);
            if (out_q8_s) {
                const float bsum = wave32_reduce_sum(static_cast<float>(qi) * sc);
                if (lane == 0) out_q8_s[blk] = bsum;
            }
            if (lane == 0) out_q8_d[blk] = sc;
        }
    }
}

// Split-K FlashDecoding GQA Decode Attention (Wave32: saturates all CUs on RDNA3)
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
    float acc_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc_reg[r] = 0.0f;

    for (int t = k_beg + wid; t < k_end; t += n_warps) {
        const int abs_t  = t_start + t;
        const int slot_t = (ring_len > 0) ? (abs_t % ring_len) : abs_t;
        const __half* kt = k_cache + static_cast<size_t>(slot_t) * kv_dim + kh * head_dim;
        const __half* vt = v_cache + static_cast<size_t>(slot_t) * kv_dim + kh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], __half2float(kt[d]), dot);
        const float score = wave32_allreduce_sum(dot) * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float p     = __expf(score - m_new);
        l_w = fmaf(l_w, alpha, p);
        for (int r = 0, d = lane; d < head_dim; ++r, d += 32) {
            acc_reg[r] = fmaf(p, __half2float(vt[d]), acc_reg[r] * alpha);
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
        for (int w = 0; w < n_warps; ++w) {
            if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
        }
        float l_tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            if (sm_l[w] > 0.0f) l_tot += sm_l[w] * __expf(sm_m[w] - m_tot);
        }
        if (lane == 0) {
            part_m[h * split_k + sk] = m_tot;
            part_l[h * split_k + sk] = l_tot;
        }
        float* dst = part_acc + (static_cast<size_t>(h) * split_k + sk) * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float s = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                if (sm_l[w] > 0.0f) s = fmaf(sm_o[w * head_dim + d], __expf(sm_m[w] - m_tot), s);
            }
            dst[d] = s;
        }
    }
}

template <int HEAD_DIM>
__global__ void gqa_attention_decode_splitk_part_fast_f16_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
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
        const __half2* kt2 = reinterpret_cast<const __half2*>(k_cache + base);
        const __half2* vt2 = reinterpret_cast<const __half2*>(v_cache + base);

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_PAIR; ++e) {
            const float2 kf = __half22float2(kt2[lane + e * 32]);
            dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
        }
        dot = wave32_allreduce_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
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
    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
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
        if (part_l[h * split_k + sk] > 0.0f) {
            m_max = fmaxf(m_max, part_m[h * split_k + sk]);
        }
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float lk = part_l[h * split_k + sk];
        if (lk <= 0.0f) continue;
        const float w = __expf(part_m[h * split_k + sk] - m_max);
        l_sum += lk * w;
        o_sum = fmaf(part_acc[(static_cast<size_t>(h) * split_k + sk) * head_dim + d], w, o_sum);
    }
    const float val = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const int gidx = h * head_dim + d;
    out[gidx] = val;

    if (out_q8_qs && (head_dim & 31) == 0) {
        const int lane = d & 31;
        const int blk  = gidx >> 5;
        const float amax = wave32_allreduce_max(fabsf(val));
        const float sc   = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(val * id);
        qi = max(-127, min(127, qi));
        out_q8_qs[gidx] = static_cast<int8_t>(qi);
        if (out_q8_s) {
            const float bsum = wave32_reduce_sum(static_cast<float>(qi) * sc);
            if (lane == 0) out_q8_s[blk] = bsum;
        }
        if (lane == 0) out_q8_d[blk] = sc;
    }
}

// ============================================================================
// 11. Universal Tiled Prefill FlashAttention (Any even head_dim <= 512, Ring-safe)
//     & 2D Tiled Bidirectional Attention (Image/Video DiT)
// ============================================================================
template <bool HAS_RING>
__global__ void gqa_attention_prefill_tiled_f16_kernel(const float* __restrict__ q,
                                                       const __half* __restrict__ k_cache,
                                                       const __half* __restrict__ v_cache,
                                                       float* __restrict__ out,
                                                       int L,
                                                       int n_head,
                                                       int n_head_kv,
                                                       int head_dim,
                                                       int n_past,
                                                       float scale,
                                                       int ring_len,
                                                       int bh,
                                                       int bq,
                                                       const __half* __restrict__ prev_k = nullptr,
                                                       const __half* __restrict__ prev_v = nullptr,
                                                       int split_pos = 0) {
    constexpr int BKV = 16;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int h_local   = wid % bh;
    const int q_local   = wid / bh;
    const int h         = blockIdx.y * bh + h_local;
    const int q_base    = blockIdx.x * bq;
    const int q_idx     = q_base + q_local;
    const int gqa_ratio = n_head / n_head_kv;
    const int kv_h      = (blockIdx.y * bh) / gqa_ratio;
    const int kv_dim    = n_head_kv * head_dim;
    const int half2_d   = head_dim >> 1;

    const bool active    = (q_idx < L) && (h < n_head);
    const int my_kv_len  = active ? (n_past + q_idx + 1) : 0;
    const int my_t_start = (HAS_RING && my_kv_len > ring_len) ? (my_kv_len - ring_len) : 0;

    const int block_kv_len  = n_past + min(L, q_base + bq);
    const int block_t_start = (HAS_RING && (n_past + q_base + 1) > ring_len)
                                  ? (n_past + q_base + 1 - ring_len)
                                  : 0;

    extern __shared__ __align__(16) __half sm_kv[];
    __half2* smK2 = reinterpret_cast<__half2*>(sm_kv);
    __half2* smV2 = smK2 + BKV * half2_d;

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
            const __half* k_src = (HAS_RING && prev_k && t < split_pos) ? prev_k : k_cache;
            const __half* v_src = (HAS_RING && prev_v && t < split_pos) ? prev_v : v_cache;
            const __half2* gk2 = reinterpret_cast<const __half2*>(
                k_src + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);
            const __half2* gv2 = reinterpret_cast<const __half2*>(
                v_src + static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + kv_h * head_dim);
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
                    const __half2* kt2 = smK2 + tk * half2_d;
                    float dot = 0.0f;
                    int e = 0;
                    for (int p = lane; p < half2_d; p += 32) {
                        const float2 kf = __half22float2(kt2[p]);
                        dot = fmaf(q_reg[e].x, kf.x, fmaf(q_reg[e].y, kf.y, dot));
                        e++;
                    }
                    dot = wave32_allreduce_sum(dot);
                    if (dot > tile_max) tile_max = dot;
                    if (lane == tk) my_score = dot;
                }

                const float alpha = (l_w > 0.0f) ? __expf(m_w - tile_max) : 0.0f;
                l_w *= alpha;
                for (int e = 0; e < n_pair; ++e) {
                    o_reg[e].x *= alpha;
                    o_reg[e].y *= alpha;
                }

                const float my_prob = (lane >= tk_lo && lane < tk_hi) ? __expf(my_score - tile_max) : 0.0f;
                const float tile_l  = wave32_allreduce_sum(my_prob);
                l_w += tile_l;

                for (int tk = tk_lo; tk < tk_hi; ++tk) {
                    const float prob = __shfl(my_prob, tk, 32);
                    const __half2* vt2 = smV2 + tk * half2_d;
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

// ============================================================================
// 11b. RDNA3 Hardware FP16 WMMA FlashAttention-2 (122.8 TFLOPS Matrix Engine!)
//      Computes S = K * Q^T and O = V^T * P using __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//      with ZERO smP LDS round-trips (4 packed half2 shfl_xor(16) register interleaves),
//      optional ring-buffer sliding-window support, and optional direct FP16 output emission!
// ============================================================================
template <int HEAD_DIM, int N_WAVES, bool HAS_RING>
__global__ __launch_bounds__(N_WAVES * 32)
void gqa_attention_prefill_wmma_f16_kernel(const float* __restrict__ q,
                                           const __half* __restrict__ k_cache,
                                           const __half* __restrict__ v_cache,
                                           float* __restrict__ out,
                                           __half* __restrict__ out_f16,
                                           int L,
                                           int n_head,
                                           int n_head_kv,
                                           int n_past,
                                           float scale,
                                           int ring_len,
                                           const __half* __restrict__ prev_k = nullptr,
                                           const __half* __restrict__ prev_v = nullptr,
                                           int split_pos = 0) {
#if defined(LLMOO_ROCM_HAS_WMMA_F16)
    constexpr int D_BLKS    = HEAD_DIM / 16;
    constexpr int BM        = N_WAVES * 16;
    constexpr int BK        = 16;
    constexpr int KV_STRIDE = HEAD_DIM + 8; // +8 halfs eliminates 32-bank LDS conflicts on transposed V reads!

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int half   = lane >> 4;
    const int q_base = blockIdx.x * BM;
    const int h      = blockIdx.y;
    if (q_base >= L || h >= n_head) return;

    const int kv_h   = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * HEAD_DIM;

    const int q_idx      = q_base + wid * 16 + l16;
    const bool q_valid   = (q_idx < L);
    const int my_kv_len  = q_valid ? (n_past + q_idx + 1) : 0;
    const int my_t_start = (HAS_RING && my_kv_len > ring_len) ? (my_kv_len - ring_len) : 0;

    const int block_kv_len  = n_past + min(L, q_base + BM);
    const int block_t_start = (HAS_RING && (n_past + q_base + 1) > ring_len)
                                  ? (n_past + q_base + 1 - ring_len)
                                  : 0;

    __shared__ __align__(16) __half smK[BK][KV_STRIDE];
    __shared__ __align__(16) __half smV[BK][KV_STRIDE];
    // For HEAD_DIM == 256, keep Q in LDS to prevent VGPR spills; for 64/128 keep Q in registers!
    __shared__ __align__(16) __half smQ[(HEAD_DIM > 128) ? BM : 1][(HEAD_DIM > 128) ? HEAD_DIM : 1];

    wmma_v16f16 q_reg[(HEAD_DIM <= 128) ? D_BLKS : 1];
    if constexpr (HEAD_DIM <= 128) {
        if (q_valid) {
            const float* qp = q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
            #pragma unroll
            for (int db = 0; db < D_BLKS; ++db) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    q_reg[db][k] = static_cast<_Float16>(qp[db * 16 + k] * scale);
                }
            }
        } else {
            #pragma unroll
            for (int db = 0; db < D_BLKS; ++db) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) q_reg[db][k] = static_cast<_Float16>(0.0f);
            }
        }
    } else {
        if (half == 0) {
            const int qr = wid * 16 + l16;
            if (q_valid) {
                const float* qp = q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
                for (int k = 0; k < HEAD_DIM; ++k) {
                    smQ[qr][k] = __float2half(qp[k] * scale);
                }
            } else {
                for (int k = 0; k < HEAD_DIM; ++k) smQ[qr][k] = __float2half(0.0f);
            }
        }
        __syncthreads();
    }

    wmma_v8f32 o_acc[D_BLKS];
    #pragma unroll
    for (int db = 0; db < D_BLKS; ++db) {
        o_acc[db] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    constexpr int TOTAL_THREADS = N_WAVES * 32;
    constexpr int D_VEC8        = HEAD_DIM >> 3; // 8 halfs per uint4 (128-bit coalesced load!)

    for (int t0 = block_t_start; t0 < block_kv_len; t0 += BK) {
        const int tile_len = min(BK, block_kv_len - t0);
        const int tot_v8   = tile_len * D_VEC8;

        for (int idx = tid; idx < tot_v8; idx += TOTAL_THREADS) {
            const int tk = idx / D_VEC8;
            const int c8 = idx % D_VEC8;
            const int t  = t0 + tk;
            const int slot_t = HAS_RING ? (t % ring_len) : t;
            const __half* k_src = (HAS_RING && prev_k && t < split_pos) ? prev_k : k_cache;
            const __half* v_src = (HAS_RING && prev_v && t < split_pos) ? prev_v : v_cache;
            const size_t base = static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
            reinterpret_cast<uint4*>(&smK[tk][c8 << 3])[0] = reinterpret_cast<const uint4*>(k_src + base)[c8];
            reinterpret_cast<uint4*>(&smV[tk][c8 << 3])[0] = reinterpret_cast<const uint4*>(v_src + base)[c8];
        }
        // Zero out any partial tail rows in smK/smV so WMMA never multiplies NaN/garbage!
        if (tile_len < BK) {
            for (int tk = tile_len; tk < BK; ++tk) {
                for (int c8 = tid; c8 < D_VEC8; c8 += TOTAL_THREADS) {
                    reinterpret_cast<uint4*>(&smK[tk][c8 << 3])[0] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(&smV[tk][c8 << 3])[0] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        // 1. S = K[16, D] * Q[16, D]^T -> s_reg[i] is score for key (2*i + half) and query (wid*16 + l16)
        wmma_v8f32 s_reg = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            const wmma_v16f16 a_k = *reinterpret_cast<const wmma_v16f16*>(&smK[l16][db * 16]);
            wmma_v16f16 b_q;
            if constexpr (HEAD_DIM <= 128) {
                b_q = q_reg[db];
            } else {
                b_q = *reinterpret_cast<const wmma_v16f16*>(&smQ[wid * 16 + l16][db * 16]);
            }
            s_reg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_k, b_q, s_reg);
        }

        // 2. Causal / Ring mask + Online Softmax in registers (ONLY 2 shfl_xor(16) per 16x16 tile!)
        float m_tile = m_w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tk = i * 2 + half;
            const int gt = t0 + tk;
            if (!q_valid || tk >= tile_len || gt < my_t_start || gt >= my_kv_len) {
                s_reg[i] = -FLT_MAX;
            } else {
                m_tile = fmaxf(m_tile, s_reg[i]);
            }
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

        float p_f[8];
        if (m_tile > -1e30f) {
            const float alpha = (l_w > 0.0f) ? __expf(m_w - m_tile) : 0.0f;
            l_w *= alpha;
            #pragma unroll
            for (int db = 0; db < D_BLKS; ++db) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[db][i] *= alpha;
            }
            float l_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pv = (s_reg[i] > -1e30f) ? __expf(s_reg[i] - m_tile) : 0.0f;
                p_f[i] = pv;
                l_part += pv;
            }
            l_w += l_part + __shfl_xor(l_part, 16, 32);
            m_w = m_tile;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) p_f[i] = 0.0f;
        }

        // 3. Interleave P[0..15] from even/odd lanes into b_p via 4 half2 shfl_xor(16) (ZERO LDS!)
        __half2 hp_mine[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            hp_mine[j] = __floats2half2_rn(p_f[2 * j], p_f[2 * j + 1]);
        }
        __half2 hp_other[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bits  = *reinterpret_cast<const uint32_t*>(&hp_mine[j]);
            const uint32_t obits = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), 16, 32));
            hp_other[j] = *reinterpret_cast<const __half2*>(&obits);
        }
        wmma_v16f16 b_p;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 ev = (half == 0) ? hp_mine[j]  : hp_other[j];
            const __half2 od = (half == 0) ? hp_other[j] : hp_mine[j];
            const _Float16* ev_p = reinterpret_cast<const _Float16*>(&ev);
            const _Float16* od_p = reinterpret_cast<const _Float16*>(&od);
            b_p[4 * j + 0] = ev_p[0];
            b_p[4 * j + 1] = od_p[0];
            b_p[4 * j + 2] = ev_p[1];
            b_p[4 * j + 3] = od_p[1];
        }

        // 4. O_acc += V^T * P via RDNA3 FP16 WMMA
        #pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            wmma_v16f16 a_v;
            const int d_col = db * 16 + l16;
            #pragma unroll
            for (int tk = 0; tk < 16; ++tk) {
                a_v[tk] = *reinterpret_cast<const _Float16*>(&smV[tk][d_col]);
            }
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_v, b_p, o_acc[db]);
        }

        __syncthreads();
    }

    // 5. Final normalization + write F32 out (and optional fused F16 out for wo!)
    if (q_valid) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        const size_t base = (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
        float*  op   = out + base;
        __half* op16 = out_f16 ? (out_f16 + base) : nullptr;
        #pragma unroll
        for (int db = 0; db < D_BLKS; ++db) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = db * 16 + i * 2 + half;
                const float val = o_acc[db][i] * inv_l;
                op[d] = val;
                if (op16) op16[d] = __float2half(val);
            }
        }
    }
#endif
}

// 8-Wave (256 threads) 2D Shared-Memory Tiled Bidirectional Attention (for Image/Video DiT: head_dim <= 256)
__global__ void bidir_attention_f32_tiled_kernel(const float* __restrict__ q,
                                                 const float* __restrict__ k,
                                                 const float* __restrict__ v,
                                                 float* __restrict__ out,
                                                 int L,
                                                 int n_head,
                                                 int head_dim,
                                                 float scale) {
    constexpr int BKV = 16;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int q_idx  = blockIdx.x * 8 + wid;
    const int h      = blockIdx.y;
    const int dim    = n_head * head_dim;
    const bool active = (q_idx < L) && (h < n_head);

    extern __shared__ __align__(16) float sm_bidir[];
    float* smK = sm_bidir;
    float* smV = smK + BKV * head_dim;

    float q_reg[8];
    float o_reg[8];
    int n_elem = 0;
    if (active) {
        const float* qp = q + static_cast<size_t>(q_idx) * dim + h * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            q_reg[n_elem] = qp[d] * scale;
            o_reg[n_elem] = 0.0f;
            n_elem++;
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t0 = 0; t0 < L; t0 += BKV) {
        const int tile_len  = min(BKV, L - t0);
        const int total_f32 = tile_len * head_dim;
        for (int idx = tid; idx < total_f32; idx += 256) {
            const int tk = idx / head_dim;
            const int d  = idx % head_dim;
            const size_t off = static_cast<size_t>(t0 + tk) * dim + h * head_dim + d;
            smK[idx] = k[off];
            smV[idx] = v[off];
        }
        __syncthreads();

        if (active) {
            float tile_max = m_w;
            float my_score = -FLT_MAX;
            for (int tk = 0; tk < tile_len; ++tk) {
                const float* kt = smK + tk * head_dim;
                float dot = 0.0f;
                int e = 0;
                for (int d = lane; d < head_dim; d += 32) dot = fmaf(q_reg[e++], kt[d], dot);
                dot = wave32_allreduce_sum(dot);
                if (dot > tile_max) tile_max = dot;
                if (lane == tk) my_score = dot;
            }
            const float alpha = (l_w > 0.0f) ? __expf(m_w - tile_max) : 0.0f;
            l_w *= alpha;
            for (int e = 0; e < n_elem; ++e) o_reg[e] *= alpha;

            const float my_prob = (lane < tile_len) ? __expf(my_score - tile_max) : 0.0f;
            l_w += wave32_allreduce_sum(my_prob);

            for (int tk = 0; tk < tile_len; ++tk) {
                const float prob = __shfl(my_prob, tk, 32);
                const float* vt = smV + tk * head_dim;
                int e = 0;
                for (int d = lane; d < head_dim; d += 32) {
                    o_reg[e] = fmaf(prob, vt[d], o_reg[e]);
                    ++e;
                }
            }
            m_w = tile_max;
        }
        __syncthreads();
    }

    if (active) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        float* op = out + static_cast<size_t>(q_idx) * dim + h * head_dim;
        int e = 0;
        for (int d = lane; d < head_dim; d += 32) op[d] = o_reg[e++] * inv_l;
    }
}

// ============================================================================
// 12. Universal Fused Quantized Decode Kernels:
//     - FusedGateUp (SwiGLU & GeGLU across Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K + mixed)
//     - FusedQKV (Homogeneous & Mixed-Quant across Q8_0 / Q4_0 / Q5_0 / Q4_K / Q6_K)
//     - Universal FusedOutputHeadArgmax (LM-Head + optional Scale + optional Softcap + Stage-1 Argmax)
//     - CU-Aware Deterministic Split-K GEMV for skinny projections
// ============================================================================
__device__ __forceinline__ float dispatch_dot_row_quant(int qtype,
                                                        const int8_t* w_qs,
                                                        const __half* w_d,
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
        acc_g = wave32_reduce_sum(acc_g);
        acc_u = wave32_reduce_sum(acc_u);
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
            const float dwg = __half2float(*reinterpret_cast<const __half*>(&dg_b));
            const float dwu = __half2float(*reinterpret_cast<const __half*>(&du_b));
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
        acc_g = wave32_reduce_sum(acc_g);
        acc_u = wave32_reduce_sum(acc_u);
    } else if constexpr (QTYPE == QK_Q4_K) {
        const int n_sblocks = in_dim >> 8;
        const uint8_t* rg = wg_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;
        const uint8_t* ru = wu_raw + static_cast<size_t>(row) * static_cast<size_t>(n_sblocks) * 144u;
        const int sb_off = lane >> 3, tid_in_sb = lane & 7, g = tid_in_sb >> 1, part = tid_in_sb & 1;
        for (int sb = sb_off; sb < n_sblocks; sb += 4) {
            const int blk0 = sb * 8 + 2 * g + 0;
            const int blk1 = sb * 8 + 2 * g + 1;
            const int4 xv0 = *reinterpret_cast<const int4*>(x_qs + (blk0 << 5) + part * 16);
            const int4 xv1 = *reinterpret_cast<const int4*>(x_qs + (blk1 << 5) + part * 16);
            const float xd0 = x_d[blk0], xd1 = x_d[blk1];
            const float xs0 = (part == 0) ? x_s[blk0] : 0.0f;
            const float xs1 = (part == 0) ? x_s[blk1] : 0.0f;
            {
                const uint8_t* bp = rg + static_cast<size_t>(sb) * 144u;
                const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
                const float2 d2   = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
                const float  d    = d2.x, dmin = d2.y;
                uint8_t sc0, m0, sc1, m1;
                unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + g * 32 + part * 16);
                int dot0 = dp4a_i8(static_cast<int>(qv.x & 0x0F0F0F0Fu), xv0.x, 0);
                dot0 = dp4a_i8(static_cast<int>(qv.y & 0x0F0F0F0Fu), xv0.y, dot0);
                dot0 = dp4a_i8(static_cast<int>(qv.z & 0x0F0F0F0Fu), xv0.z, dot0);
                dot0 = dp4a_i8(static_cast<int>(qv.w & 0x0F0F0F0Fu), xv0.w, dot0);
                int dot1 = dp4a_i8(static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
                dot1 = dp4a_i8(static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
                dot1 = dp4a_i8(static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
                dot1 = dp4a_i8(static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);
                acc_g = fmaf(d * static_cast<float>(sc0) * xd0, static_cast<float>(dot0), acc_g);
                acc_g = fmaf(d * static_cast<float>(sc1) * xd1, static_cast<float>(dot1), acc_g);
                if (part == 0) acc_g -= dmin * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
            }
            {
                const uint8_t* bp = ru + static_cast<size_t>(sb) * 144u;
                const uint4  hdr  = *reinterpret_cast<const uint4*>(bp);
                const float2 d2   = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
                const float  d    = d2.x, dmin = d2.y;
                uint8_t sc0, m0, sc1, m1;
                unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                const uint4 qv = *reinterpret_cast<const uint4*>(bp + 16 + g * 32 + part * 16);
                int dot0 = dp4a_i8(static_cast<int>(qv.x & 0x0F0F0F0Fu), xv0.x, 0);
                dot0 = dp4a_i8(static_cast<int>(qv.y & 0x0F0F0F0Fu), xv0.y, dot0);
                dot0 = dp4a_i8(static_cast<int>(qv.z & 0x0F0F0F0Fu), xv0.z, dot0);
                dot0 = dp4a_i8(static_cast<int>(qv.w & 0x0F0F0F0Fu), xv0.w, dot0);
                int dot1 = dp4a_i8(static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu), xv1.x, 0);
                dot1 = dp4a_i8(static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu), xv1.y, dot1);
                dot1 = dp4a_i8(static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu), xv1.z, dot1);
                dot1 = dp4a_i8(static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu), xv1.w, dot1);
                acc_u = fmaf(d * static_cast<float>(sc0) * xd0, static_cast<float>(dot0), acc_u);
                acc_u = fmaf(d * static_cast<float>(sc1) * xd1, static_cast<float>(dot1), acc_u);
                if (part == 0) acc_u -= dmin * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
            }
        }
        acc_g = wave32_reduce_sum(acc_g);
        acc_u = wave32_reduce_sum(acc_u);
    } else if constexpr (QTYPE == QK_Q6_K) {
        acc_g = dot_row_q6_k_q8_1(wg_raw, row, x_qs, x_d, in_dim, lane);
        acc_u = dot_row_q6_k_q8_1(wu_raw, row, x_qs, x_d, in_dim, lane);
    }

    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float act = IS_GEGLU ? gelu_tanh_approx(acc_g) : (acc_g / (1.0f + __expf(-acc_g)));
        y[row] = act * acc_u;
    }
}

template <bool IS_GEGLU>
__global__ void fused_gate_up_mixed_quant_q8_1_kernel(int g_type, const int8_t* wg_qs, const __half* wg_d, const uint8_t* wg_raw, const float* bg,
                                                      int u_type, const int8_t* wu_qs, const __half* wu_d, const uint8_t* wu_raw, const float* bu,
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
        const float act = IS_GEGLU ? gelu_tanh_approx(acc_g) : (acc_g / (1.0f + __expf(-acc_g)));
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

__global__ void fused_qkv_mixed_quant_q8_1_kernel(
    int qt, const int8_t* wq_qs, const __half* wq_d, const uint8_t* wq_raw, const float* bq, int q_out,
    int kt, const int8_t* wk_qs, const __half* wk_d, const uint8_t* wk_raw, const float* bk, int k_out,
    int vt, const int8_t* wv_qs, const __half* wv_d, const uint8_t* wv_raw, const float* bv, int v_out,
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
    const __half*  w_d   = nullptr;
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

__device__ __forceinline__ float apply_logit_epilogue(float v, float scale_val, float softcap) {
    v *= scale_val;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

// Universal FusedOutputHeadArgmax: LM-Head GEMV + optional Scale + optional Softcap + Stage-1 Block Argmax
template <int QTYPE>
__global__ void gemv_quant_argmax_stage1_kernel(const int8_t* __restrict__ w_qs,
                                                const __half* __restrict__ w_d,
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
    const bool monotonic_hoist = (sc > 0.0f && softcap >= 0.0f);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;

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
            const float   v   = sw_v[w];
            const int32_t idx = sw_i[w];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

__global__ void gemv_f16_argmax_stage1_kernel(const __half* __restrict__ w,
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
        const __half* wr = w + static_cast<size_t>(row) * static_cast<size_t>(in_dim);
        float acc = 0.0f;
        for (int i = lane; i < in_dim; i += 32) acc = fmaf(__half2float(wr[i]), x[i], acc);
        acc = wave32_reduce_sum(acc);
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
        for (int i = lane; i < in_dim; i += 32) acc = fmaf(wr[i], x[i], acc);
        acc = wave32_reduce_sum(acc);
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

// Deterministic Split-K Quantized GEMV (saturates all CUs when out_dim < 2 * cu_count)
template <int QTYPE>
__global__ void gemv_quant_splitk_part_kernel(const int8_t* __restrict__ w_qs,
                                              const __half* __restrict__ w_d,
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
// Video DiT & Quantized Safetensors Kernels (ADD_SCALAR, CONCAT, Broadcast EW,
// 3D Axial/Fractional RoPE, Batched FP16 TC Attention Pack/Softmax/Unpack, ST Embedding)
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

    const int j    = static_cast<int>(idx % static_cast<size_t>(hd_half));
    const size_t r = idx / static_cast<size_t>(hd_half);
    const int h    = static_cast<int>(r % static_cast<size_t>(n_head));
    const int t    = static_cast<int>(r / static_cast<size_t>(n_head));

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

    const int p = static_cast<int>(idx % static_cast<size_t>(total_pairs));
    const int t = static_cast<int>(idx / static_cast<size_t>(total_pairs));
    const int li = t % L_per_b;

    const float c0 = cos_tab[static_cast<size_t>(li) * static_cast<size_t>(total_pairs) + p];
    const float s0 = sin_tab[static_cast<size_t>(li) * static_cast<size_t>(total_pairs) + p];

    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(inner_dim) + static_cast<size_t>(p << 1);
    const float x0 = x_in[base];
    const float x1 = x_in[base + 1];
    y_out[base]     = fmaf(x0, c0, -x1 * s0);
    y_out[base + 1] = fmaf(x0, s0,  x1 * c0);
}

__global__ void pack_batched_heads_f32_to_f16_kernel(const float* __restrict__ src,
                                                     __half* __restrict__ dst,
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
    __half2 out_val = __floats2half2_rn(0.0f, 0.0f);
    if (t < L_src) {
        const size_t s_idx = ((static_cast<size_t>(b) * static_cast<size_t>(L_src) + static_cast<size_t>(t)) *
                              static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                             static_cast<size_t>(hd2) + p;
        const float2 v2 = reinterpret_cast<const float2*>(src)[s_idx];
        out_val = __floats2half2_rn(v2.x, v2.y);
    }
    reinterpret_cast<__half2*>(dst)[idx] = out_val;
}

__global__ void pack_batched_gqa_q_slice_f32_to_f16_kernel(const float* __restrict__ q_in,
                                                           __half* __restrict__ q_out,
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
    reinterpret_cast<__half2*>(q_out)[d_idx] = __floats2half2_rn(q2.x, q2.y);
}

__global__ void attn_bidir_softmax_f32_to_f16_kernel(const float* __restrict__ scores,
                                                     __half* __restrict__ probs_f16,
                                                     int total_rows,
                                                     int kv_len,
                                                     int kv_pad) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= total_rows) return;

    const float* s = scores + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);
    __half*      p = probs_f16 + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);

    float vmax = -FLT_MAX;
    for (int j = lane; j < kv_len; j += 32) {
        vmax = fmaxf(vmax, s[j]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor(vmax, off, 32));
    }

    float vsum = 0.0f;
    for (int j = lane; j < kv_len; j += 32) {
        vsum += __expf(s[j] - vmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vsum += __shfl_xor(vsum, off, 32);
    }
    const float  inv = (vsum > 0.0f) ? (1.0f / vsum) : 0.0f;
    const __half hz  = __float2half(0.0f);
    for (int j = lane; j < kv_pad; j += 32) {
        p[j] = (j < kv_len) ? __float2half(__expf(s[j] - vmax) * inv) : hz;
    }
}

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

__global__ void attn_bidir_softmax_f16_to_f16_kernel(const __half* __restrict__ scores_f16,
                                                     __half* __restrict__ probs_f16,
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

    const __half* s = scores_f16 + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);
    __half*       p = probs_f16  + static_cast<size_t>(row) * static_cast<size_t>(kv_pad);

    float vmax = -FLT_MAX;
    for (int j = lane; j < eff_kv_len; j += 32) {
        vmax = fmaxf(vmax, __half2float(s[j]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor(vmax, off, 32));
    }

    float vsum = 0.0f;
    for (int j = lane; j < eff_kv_len; j += 32) {
        vsum += __expf(__half2float(s[j]) - vmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vsum += __shfl_xor(vsum, off, 32);
    }
    const float  inv = (vsum > 0.0f) ? (1.0f / vsum) : 0.0f;
    const __half hz  = __float2half(0.0f);
    for (int j = lane; j < kv_pad; j += 32) {
        p[j] = (j < eff_kv_len) ? __float2half(__expf(__half2float(s[j]) - vmax) * inv) : hz;
    }
}

__global__ void unpack_batched_gqa_o_slice_f16_kernel(const __half* __restrict__ o_in,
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
    const size_t s_idx = ((static_cast<size_t>(b * n_head_kv + kvh) * static_cast<size_t>(M) +
                           static_cast<size_t>(ql * gqa_ratio + g)) * static_cast<size_t>(hd2)) + p;
    const size_t d_idx = ((static_cast<size_t>(b) * static_cast<size_t>(L_q_total) + static_cast<size_t>(q_base + ql)) *
                          static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                         static_cast<size_t>(hd2) + p;
    const __half2 h2 = reinterpret_cast<const __half2*>(o_in)[s_idx];
    reinterpret_cast<float2*>(o_out)[d_idx] = __half22float2(h2);
}

__global__ void embedding_st_quant_kernel(int fmt,
                                          const uint8_t* __restrict__ w_u8,
                                          const __half2* __restrict__ w_sb,
                                          const __half* __restrict__ w_sc,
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
                fv = __half2float(*reinterpret_cast<const __half*>(&hbits));
            } else {
                const uint16_t hbits = static_cast<uint16_t>(((fb & 0x80u) << 8) | ((fb & 0x7Fu) << 7));
                fv = __half2float(*reinterpret_cast<const __half*>(&hbits)) * 256.0f;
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
                                                      int rows, int d, int head_dim) {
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

} // namespace llmoo::rocm_kernels
