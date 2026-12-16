// FILE_PATH: src/backend/cuda/cuda_kernels_sm61.cuh
#pragma once

#include "cuda_kernels.cuh"

namespace llmoo::cuda_kernels_sm61 {

using llmoo::cuda_kernels::dp4a_i8;
using llmoo::cuda_kernels::warp_allreduce_max;

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// ============================================================================
// 1. 高占用率双缓冲 64x64x32 __dp4a GEMM (sm_61+ Pascal 调优)
//    - 4x4 线程块 + 128/128 分工加载，寄存器压至 <=64 regs（4 blocks/SM = 50% 占用率）
//    - 双缓冲共享内存（9 KB），每 K-block 仅 1 次 __syncthreads()
//    - 复用同一设备函数支持单矩阵 GEMM 与 Prefill FusedQKV GEMM
// ============================================================================
__device__ __forceinline__ void gemm_q8_0_q8_1_64x64_tile_device(const int8_t* __restrict__ w_qs,
                                                                 const half* __restrict__ w_d,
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

    __shared__ __align__(16) int32_t smW[2][8][68];
    __shared__ __align__(16) int32_t smX[2][8][68];
    __shared__ __align__(16) float   smWd[2][64];
    __shared__ __align__(16) float   smXd[2][64];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    // 线程 0..127 负责加载 W (64 行 x 2 int4)，线程 128..255 负责加载 X (64 行 x 2 int4)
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

    const bool   do_sc  = (ltid < 64);
    const int    gsc    = (is_w ? m_base : n_base) + ltid;
    const bool   v_sc   = do_sc && (is_w ? (gsc < out_dim) : (gsc < L));
    const half*  wd_ptr = (is_w && v_sc) ? (w_d + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;
    const float* xd_ptr = (!is_w && v_sc) ? (x_d + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;

    // Prologue: 加载第 0 块到 buffer 0
    {
        const int4 q4 = v_ld ? base_q4[lhalf] : make_int4(0, 0, 0, 0);
        if (is_w) {
            smW[0][kb + 0][lrow] = q4.x;
            smW[0][kb + 1][lrow] = q4.y;
            smW[0][kb + 2][lrow] = q4.z;
            smW[0][kb + 3][lrow] = q4.w;
            if (do_sc) smWd[0][ltid] = v_sc ? __half2float(wd_ptr[0]) : 0.0f;
        } else {
            smX[0][kb + 0][lrow] = q4.x;
            smX[0][kb + 1][lrow] = q4.y;
            smX[0][kb + 2][lrow] = q4.z;
            smX[0][kb + 3][lrow] = q4.w;
            if (do_sc) smXd[0][ltid] = v_sc ? xd_ptr[0] : 0.0f;
        }
    }
    __syncthreads();

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        // 发起下一 K-block 全局预取（每线程仅 1 个 int4 + 1 个 scale，与下方 128 条 __dp4a 重叠）
        int4  next_q4 = make_int4(0, 0, 0, 0);
        float next_sc = 0.0f;
        if (nblk < n_blocks) {
            const int q4_off = (nblk << 1) + lhalf;
            if (v_ld) next_q4 = base_q4[q4_off];
            if (v_sc) next_sc = is_w ? __half2float(wd_ptr[nblk]) : xd_ptr[nblk];
        }

        int dot[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa = *reinterpret_cast<const int4*>(&smW[cur][k][r0]);
            const int4 xv = *reinterpret_cast<const int4*>(&smX[cur][k][c0]);

            dot[0][0] = dp4a_i8(wa.x, xv.x, dot[0][0]); dot[0][1] = dp4a_i8(wa.x, xv.y, dot[0][1]);
            dot[0][2] = dp4a_i8(wa.x, xv.z, dot[0][2]); dot[0][3] = dp4a_i8(wa.x, xv.w, dot[0][3]);

            dot[1][0] = dp4a_i8(wa.y, xv.x, dot[1][0]); dot[1][1] = dp4a_i8(wa.y, xv.y, dot[1][1]);
            dot[1][2] = dp4a_i8(wa.y, xv.z, dot[1][2]); dot[1][3] = dp4a_i8(wa.y, xv.w, dot[1][3]);

            dot[2][0] = dp4a_i8(wa.z, xv.x, dot[2][0]); dot[2][1] = dp4a_i8(wa.z, xv.y, dot[2][1]);
            dot[2][2] = dp4a_i8(wa.z, xv.z, dot[2][2]); dot[2][3] = dp4a_i8(wa.z, xv.w, dot[2][3]);

            dot[3][0] = dp4a_i8(wa.w, xv.x, dot[3][0]); dot[3][1] = dp4a_i8(wa.w, xv.y, dot[3][1]);
            dot[3][2] = dp4a_i8(wa.w, xv.z, dot[3][2]); dot[3][3] = dp4a_i8(wa.w, xv.w, dot[3][3]);
        }

        const float4 wdv = *reinterpret_cast<const float4*>(&smWd[cur][r0]);
        const float4 xdv = *reinterpret_cast<const float4*>(&smXd[cur][c0]);
        const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
        const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]);
            }
        }

        // 将预取块写入另一半双缓冲（无需在写入前同步）
        if (nblk < n_blocks) {
            if (is_w) {
                smW[nxt][kb + 0][lrow] = next_q4.x;
                smW[nxt][kb + 1][lrow] = next_q4.y;
                smW[nxt][kb + 2][lrow] = next_q4.z;
                smW[nxt][kb + 3][lrow] = next_q4.w;
                if (do_sc) smWd[nxt][ltid] = next_sc;
            } else {
                smX[nxt][kb + 0][lrow] = next_q4.x;
                smX[nxt][kb + 1][lrow] = next_q4.y;
                smX[nxt][kb + 2][lrow] = next_q4.z;
                smX[nxt][kb + 3][lrow] = next_q4.w;
                if (do_sc) smXd[nxt][ltid] = next_sc;
            }
            __syncthreads();
        }
    }

    // Epilogue: 当 4 个连续输出元素均在界内时使用 float4 128-bit 写回
    const int  gm0   = m_base + r0;
    const bool full4 = (gm0 + 3 < out_dim);
    float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (bias && full4) {
        bv = *reinterpret_cast<const float4*>(bias + gm0);
    }

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int gn = n_base + c0 + b;
        if (gn >= L) continue;
        float* y_row = y + static_cast<size_t>(gn) * static_cast<size_t>(out_dim);
        if (full4) {
            *reinterpret_cast<float4*>(y_row + gm0) = make_float4(
                acc[0][b] + bv.x, acc[1][b] + bv.y, acc[2][b] + bv.z, acc[3][b] + bv.w);
        } else {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int gm = gm0 + a;
                if (gm < out_dim) {
                    y_row[gm] = bias ? (acc[a][b] + bias[gm]) : acc[a][b];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void gemm_q8_0_q8_1_dp4a_64x64_sm61_kernel(const int8_t* __restrict__ w_qs,
                                           const half* __restrict__ w_d,
                                           const float* __restrict__ bias,
                                           const int8_t* __restrict__ x_qs,
                                           const float* __restrict__ x_d,
                                           float* __restrict__ y,
                                           int L,
                                           int out_dim,
                                           int in_dim) {
    gemm_q8_0_q8_1_64x64_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 64, L, out_dim, in_dim);
}

__global__ __launch_bounds__(256, 4)
void fused_qkv_gemm_q8_0_q8_1_64x64_sm61_kernel(const int8_t* __restrict__ wq_qs,
                                                const half* __restrict__ wq_d,
                                                const float* __restrict__ bq,
                                                int q_dim,
                                                const int8_t* __restrict__ wk_qs,
                                                const half* __restrict__ wk_d,
                                                const float* __restrict__ bk,
                                                int k_dim,
                                                const int8_t* __restrict__ wv_qs,
                                                const half* __restrict__ wv_d,
                                                const float* __restrict__ bv,
                                                int v_dim,
                                                const int8_t* __restrict__ x_qs,
                                                const float* __restrict__ x_d,
                                                float* __restrict__ yq,
                                                float* __restrict__ yk,
                                                float* __restrict__ yv,
                                                int L,
                                                int in_dim) {
    const int q_tiles = q_dim >> 6;
    const int k_tiles = k_dim >> 6;
    const int bx      = blockIdx.x;
    const int n_base  = blockIdx.y * 64;

    if (bx < q_tiles) {
        gemm_q8_0_q8_1_64x64_tile_device(
            wq_qs, wq_d, bq, x_qs, x_d, yq, bx * 64, n_base, L, q_dim, in_dim);
    } else if (bx < q_tiles + k_tiles) {
        gemm_q8_0_q8_1_64x64_tile_device(
            wk_qs, wk_d, bk, x_qs, x_d, yk, (bx - q_tiles) * 64, n_base, L, k_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_64x64_tile_device(
            wv_qs, wv_d, bv, x_qs, x_d, yv, (bx - q_tiles - k_tiles) * 64, n_base, L, v_dim, in_dim);
    }
}

// ============================================================================
// 2. 广播式 2D 寄存器分块 FlashAttention Prefill GQA (HEAD_DIM = 64 / 128)
//    - 128 线程/Block (4 Warps, BQ=32, BKV=32): 每 Warp 8 个 Q，每 4 线程协作 1 个 Q
//    - Phase A (Q@K^T) 与 Phase C (P@V) 均实现 8-way LDS.128 硬件广播，零 Bank Conflict
//    - 单份 smKV[32][HEAD_DIM] 复用 (hd=64 仅 8 KB) + 零 smS，4 线程子组并行 Softmax
// ============================================================================
template <int HEAD_DIM, int MIN_BLOCKS = (HEAD_DIM <= 64 ? 6 : 4)>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gqa_attention_prefill_flash_opt_kernel(const float* __restrict__ q,
                                            const half* __restrict__ k_cache,
                                            const half* __restrict__ v_cache,
                                            float* __restrict__ out,
                                            int L,
                                            int n_head,
                                            int n_head_kv,
                                            int n_past,
                                            float scale) {
    constexpr int BQ       = 32;
    constexpr int BKV      = 16;
    constexpr int HD4      = HEAD_DIM / 4;  // 16 (hd=64) or 32 (hd=128)
    constexpr int Q_F4     = HEAD_DIM / 16; // 4 float4/thread (hd=64) or 8 (hd=128)
    constexpr int TOTAL_F4 = BKV * HD4;     // 256 (hd=64) or 512 (hd=128)

    const int tid       = threadIdx.x; // 0..127
    const int wid       = tid >> 5;    // 0..3
    const int lane      = tid & 31;    // 0..31
    const int q_local   = lane >> 2;   // 0..7 -> 8 Q rows per warp
    const int d_chunk   = lane & 3;    // 0..3 -> 4 threads per Q row
    const int base_lane = lane & ~3;
    const int f4_start  = d_chunk * Q_F4;

    const int q_base = blockIdx.x * BQ;
    const int q_idx  = q_base + wid * 8 + q_local;
    const int h      = blockIdx.y;
    if (h >= n_head) return;

    const int kv_h       = h / (n_head / n_head_kv);
    const int kv_dim     = n_head_kv * HEAD_DIM;
    const int my_kv_len  = (q_idx < L) ? (n_past + q_idx + 1) : 0;
    const int max_kv_len = n_past + min(L, q_base + BQ);

    __shared__ __align__(16) float smK[BKV][HEAD_DIM];
    __shared__ __align__(16) float smV[BKV][HEAD_DIM];

    float4 q_reg[Q_F4];
    float4 o_reg[Q_F4];
    #pragma unroll
    for (int j = 0; j < Q_F4; ++j) {
        q_reg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o_reg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if (q_idx < L) {
        const float4* q_f4 = reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM));
        #pragma unroll
        for (int j = 0; j < Q_F4; ++j) {
            const float4 v = q_f4[f4_start + j];
            q_reg[j] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int t0 = 0; t0 < max_kv_len; t0 += BKV) {
        // 1. 一次协作加载 K/V 块（仅 2 次循环，LDG.E.64 half4 -> float4 STS.128）
        #pragma unroll
        for (int idx = tid; idx < TOTAL_F4; idx += 128) {
            const int tk = idx / HD4;
            const int d4 = idx % HD4;
            const int t  = t0 + tk;
            float4 kf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < max_kv_len) {
                const size_t off  = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * HEAD_DIM;
                const uint2  kraw = reinterpret_cast<const uint2*>(k_cache + off)[d4];
                const uint2  vraw = reinterpret_cast<const uint2*>(v_cache + off)[d4];
                const float2 klo  = __half22float2(*reinterpret_cast<const half2*>(&kraw.x));
                const float2 khi  = __half22float2(*reinterpret_cast<const half2*>(&kraw.y));
                const float2 vlo  = __half22float2(*reinterpret_cast<const half2*>(&vraw.x));
                const float2 vhi  = __half22float2(*reinterpret_cast<const half2*>(&vraw.y));
                kf4 = make_float4(klo.x, klo.y, khi.x, khi.y);
                vf4 = make_float4(vlo.x, vlo.y, vhi.x, vhi.y);
            }
            reinterpret_cast<float4*>(smK[tk])[d4] = kf4;
            reinterpret_cast<float4*>(smV[tk])[d4] = vf4;
        }
        __syncthreads();

        // 2. Phase A: Q @ K^T（8-way 硬件广播零冲突，s_reg 缩至 4 寄存器彻底零溢出）
        float s_reg[4];
        #pragma unroll
        for (int tk = 0; tk < BKV; ++tk) {
            const float4* k_f4 = reinterpret_cast<const float4*>(smK[tk]) + f4_start;
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < Q_F4; ++j) {
                const float4 kv = k_f4[j];
                dot = fmaf(q_reg[j].x, kv.x, dot);
                dot = fmaf(q_reg[j].y, kv.y, dot);
                dot = fmaf(q_reg[j].z, kv.z, dot);
                dot = fmaf(q_reg[j].w, kv.w, dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            if ((tk >> 2) == d_chunk) {
                s_reg[tk & 3] = dot;
            }
        }

        // 3. Phase B: 4 线程子组并行 Online Softmax（零 smem，每线程仅 4 次 expf）
        const bool valid_q = (q_idx < L) && (t0 < my_kv_len);
        float m_local = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tk = (d_chunk << 2) + i;
            if (!valid_q || (t0 + tk >= my_kv_len)) {
                s_reg[i] = -FLT_MAX;
            }
            m_local = fmaxf(m_local, s_reg[i]);
        }
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 1));
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 2));

        const float m_new = valid_q ? fmaxf(m_w, m_local) : m_w;
        const float alpha = (valid_q && m_w != -FLT_MAX) ? expf(m_w - m_new) : (valid_q ? 0.0f : 1.0f);

        float l_local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = (s_reg[i] > -FLT_MAX) ? expf(s_reg[i] - m_new) : 0.0f;
            s_reg[i] = p;
            l_local += p;
        }
        l_local += __shfl_xor_sync(0xffffffffu, l_local, 1);
        l_local += __shfl_xor_sync(0xffffffffu, l_local, 2);

        if (valid_q) {
            l_w = l_w * alpha + l_local;
            m_w = m_new;
            #pragma unroll
            for (int j = 0; j < Q_F4; ++j) {
                o_reg[j].x *= alpha;
                o_reg[j].y *= alpha;
                o_reg[j].z *= alpha;
                o_reg[j].w *= alpha;
            }
        }

        // 4. Phase C: P @ V（8-way LDS.128 广播 + Warp Shuffle 广播 pv）
        #pragma unroll
        for (int src = 0; src < 4; ++src) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int     tk   = (src << 2) + i;
                const float   pv   = __shfl_sync(0xffffffffu, s_reg[i], base_lane | src);
                const float4* v_f4 = reinterpret_cast<const float4*>(smV[tk]) + f4_start;
                #pragma unroll
                for (int j = 0; j < Q_F4; ++j) {
                    const float4 vv = v_f4[j];
                    o_reg[j].x = fmaf(pv, vv.x, o_reg[j].x);
                    o_reg[j].y = fmaf(pv, vv.y, o_reg[j].y);
                    o_reg[j].z = fmaf(pv, vv.z, o_reg[j].z);
                    o_reg[j].w = fmaf(pv, vv.w, o_reg[j].w);
                }
            }
        }
        __syncthreads();
    }

    if (q_idx < L) {
        float4* o_f4 = reinterpret_cast<float4*>(
            out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM));
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        #pragma unroll
        for (int j = 0; j < Q_F4; ++j) {
            o_f4[f4_start + j] = make_float4(
                o_reg[j].x * inv_l, o_reg[j].y * inv_l,
                o_reg[j].z * inv_l, o_reg[j].w * inv_l);
        }
    }
}

// ============================================================================
// 2b. 2D 寄存器外积分块 FlashAttention Prefill GQA (HEAD_DIM = 64, sm_61 专用)
//     - BQ=32, BKV=32, 128 线程/Block，总 smem = 20.1 KB (4 blocks/SM = 512 threads/SM)
//     - Phase A: 4x2 外积 (零 Shuffle)；Phase C: 4x4 外积 (8 FMA / LDS.128，零溢出)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void gqa_attention_prefill_flash_2d_hd64_kernel(const float* __restrict__ q,
                                                const half* __restrict__ k_cache,
                                                const half* __restrict__ v_cache,
                                                float* __restrict__ out,
                                                int L,
                                                int n_head,
                                                int n_head_kv,
                                                int n_past,
                                                float scale) {
    const int tid    = threadIdx.x; // 0..127
    const int ty     = tid >> 4;    // 0..7  -> r0 = ty*4 (32 Q rows)
    const int tx     = tid & 15;    // 0..15 -> k0 = tx*2 (32 K cols), c0 = tx*4 (64 D cols)
    const int r0     = ty * 4;
    const int k0     = tx * 2;
    const int c0     = tx * 4;

    const int q_row  = tid >> 2;    // 0..31 (4 threads per Q row for Phase B Softmax)
    const int k_sub  = tid & 3;     // 0..3

    const int q_base = blockIdx.x * 32;
    const int h      = blockIdx.y;
    if (h >= n_head) return;

    const int kv_h       = h / (n_head / n_head_kv);
    const int kv_dim     = n_head_kv * 64;
    const int max_kv_len = n_past + min(L, q_base + 32);

    const int qi_sm      = q_base + q_row;
    const int my_kv_sm   = (qi_sm < L) ? (n_past + qi_sm + 1) : 0;

    __shared__ __align__(16) float smQ[64][32];
    __shared__ __align__(16) float smKV[2048];   // Phase A: smK[64][32], Phase C: smV[32][64]
    __shared__ __align__(16) float smS[32][32];  // [tk][q_local]
    __shared__ __align__(16) float smAlpha[32];

    // 一次性转置加载 Q*scale 到 smQ[d][q_local]
    #pragma unroll
    for (int idx = tid; idx < 512; idx += 128) {
        const int ql = idx >> 4;        // 0..31
        const int d4 = (idx & 15) << 2; // 0, 4, ..., 60
        const int qi = q_base + ql;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi < L) {
            const size_t off = (static_cast<size_t>(qi) * static_cast<size_t>(n_head) + h) * 64;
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

    for (int t0 = 0; t0 < max_kv_len; t0 += 32) {
        // 1. 转置加载 K 块到 smKV[d * 32 + tk]
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            const int tk = idx >> 4;
            const int d4 = (idx & 15) << 2;
            const int t  = t0 + tk;
            float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < max_kv_len) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * 64;
                const uint2  raw = reinterpret_cast<const uint2*>(k_cache + off)[d4 >> 2];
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

        // 2. Phase A: 2D 外积 Q @ K^T (每线程 4 Q-rows x 2 K-cols，零 Shuffle)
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

        // 3. 加载 V 块到 smKV[tk * 64 + d]（与下方 Phase B Softmax 重叠）
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            const int tk = idx >> 4;
            const int d4 = idx & 15;
            const int t  = t0 + tk;
            float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < max_kv_len) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * 64;
                const uint2  raw = reinterpret_cast<const uint2*>(v_cache + off)[d4];
                const float2 lo  = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                const float2 hi  = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                f4 = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            reinterpret_cast<float4*>(smKV + tk * 64)[d4] = f4;
        }

        // 4. Phase B: 4 线程/Q 并行 Online Softmax
        const bool valid_q = (qi_sm < L) && (t0 < my_kv_sm);
        float sv[8];
        float m_local = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tk = (k_sub << 3) + i;
            float v = (valid_q && (t0 + tk < my_kv_sm)) ? smS[tk][q_row] : -FLT_MAX;
            sv[i]   = v;
            m_local = fmaxf(m_local, v);
        }
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 1));
        m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, 2));

        const float m_new = valid_q ? fmaxf(m_row, m_local) : m_row;
        const float alpha = (valid_q && m_row != -FLT_MAX) ? expf(m_row - m_new) : (valid_q ? 0.0f : 1.0f);

        float l_local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int   tk = (k_sub << 3) + i;
            const float p  = (sv[i] > -FLT_MAX) ? expf(sv[i] - m_new) : 0.0f;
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

        // 5. Phase C: 2D 外积 P @ V (每线程 4 Q-rows x 4 D-cols，2 LDS.128 -> 16 FMA)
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

    if (k_sub == 0) {
        smAlpha[q_row] = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    }
    __syncthreads();

    const float4 il = *reinterpret_cast<const float4*>(&smAlpha[r0]);
    const float  inv_l[4] = {il.x, il.y, il.z, il.w};
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int qi = q_base + r0 + a;
        if (qi < L) {
            const size_t off = (static_cast<size_t>(qi) * static_cast<size_t>(n_head) + h) * 64 + c0;
            *reinterpret_cast<float4*>(out + off) = make_float4(
                o[a][0] * inv_l[a], o[a][1] * inv_l[a], o[a][2] * inv_l[a], o[a][3] * inv_l[a]);
        }
    }
}

// ============================================================================
// 3. Prefill 融合核函数：Residual+RMSNorm+QuantQ8_1 与 SwiGLU+QuantQ8_1
//    省去中间 FP32 写回与二次读取（pp512 下每步省 ~640 MB 显存流量）
// ============================================================================
__global__ void fused_residual_rmsnorm_quant_q8_1_prefill_kernel(float* __restrict__ x,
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
    float*       yr  = y_f32 ? (y_f32 + static_cast<size_t>(row) * static_cast<size_t>(D)) : nullptr;
    int8_t*      yqr = y_qs + static_cast<size_t>(row) * static_cast<size_t>(D);
    float*       ydr = y_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        if (br) {
            v += br[i];
            xr[i] = v;
        }
        ss += v * v;
    }
    ss = cuda_kernels::warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        val = cuda_kernels::warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int b = wid; b < n_blocks; b += n_warps) {
        const int   idx  = (b << 5) + lane;
        const float v    = xr[idx] * inv_rms * w[idx];
        if (yr) yr[idx]  = v;
        const float amax = warp_allreduce_max(fabsf(v));
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yqr[idx] = static_cast<int8_t>(__float2int_rn(v * id));
        if (lane == 0) ydr[b] = d;
    }
}

__global__ void fused_swiglu_quant_q8_1_kernel(const float* __restrict__ gate,
                                               const float* __restrict__ up,
                                               int8_t* __restrict__ out_qs,
                                               float* __restrict__ out_d,
                                               int total_blocks) {
    const int b    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    const int   idx  = (b << 5) + lane;
    const float g    = gate[idx];
    const float v    = (g / (1.0f + expf(-g))) * up[idx];
    const float amax = warp_allreduce_max(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_qs[idx] = static_cast<int8_t>(__float2int_rn(v * id));
    if (lane == 0) out_d[b] = d;
}

} // namespace llmoo::cuda_kernels_sm61
