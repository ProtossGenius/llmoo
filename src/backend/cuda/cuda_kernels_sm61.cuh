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

// ============================================================================
// 4. Skinny-N 32x16x64 双缓冲 Shared-Memory __dp4a GEMM (2 <= B <= 32)
//    - 128 线程 (4 Warp) 计算 32 行 x 16 列，每线程仅 2x2=4 累加器（低寄存器满 Occupancy）
//    - BK=64 (2 个 Q8 块)：每行 4 线程连续 int4 加载 64B，同步减半且 o_proj/down_proj Grid 翻倍
// ============================================================================
__device__ __forceinline__ void gemm_q8_0_q8_1_dp4a_32x16_k64_tile_device(const int8_t* __restrict__ w_qs,
                                                                          const half* __restrict__ w_d,
                                                                          const float* __restrict__ bias,
                                                                          const int8_t* __restrict__ x_qs,
                                                                          const float* __restrict__ x_d,
                                                                          float* __restrict__ y,
                                                                          int m0,
                                                                          int n0,
                                                                          int T,
                                                                          int out_dim,
                                                                          int in_dim) {
    __shared__ int32_t smW[2][16][36];
    __shared__ float   smWd[2][2][36];
    __shared__ int32_t smX[2][16][17];
    __shared__ float   smXd[2][2][16];

    const int tid      = threadIdx.x; // 0..127
    const int ty       = tid >> 3;    // 0..15 -> 2 rows
    const int tx       = tid & 7;     // 0..7  -> 2 cols
    const int r0       = ty << 1;     // 0..30
    const int c0       = tx << 1;     // 0..14
    const int n_blocks = in_dim >> 5;
    const int in_dim4  = in_dim >> 2;
    if (n_blocks <= 0) return;

    const int w_row     = tid >> 2;          // 0..31
    const int w_k4_base = (tid & 3) << 2;    // 0, 4, 8, 12 (16B aligned, 4 threads = 64B/row)
    const int w_bhalf   = w_k4_base >> 3;    // 0 or 1
    const int x_col     = tid >> 3;          // 0..15
    const int x_k4      = tid & 7;           // 0..7

    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_qs);

    auto load_stage = [&](int blk0, int buf) {
        const int gr = m0 + w_row;
        if (gr < out_dim && (blk0 + w_bhalf) < n_blocks) {
            const int4 v = *reinterpret_cast<const int4*>(
                w_qs + static_cast<size_t>(gr) * static_cast<size_t>(in_dim) + (blk0 << 5) + (w_k4_base << 2));
            smW[buf][w_k4_base + 0][w_row] = v.x;
            smW[buf][w_k4_base + 1][w_row] = v.y;
            smW[buf][w_k4_base + 2][w_row] = v.z;
            smW[buf][w_k4_base + 3][w_row] = v.w;
        } else {
            smW[buf][w_k4_base + 0][w_row] = 0;
            smW[buf][w_k4_base + 1][w_row] = 0;
            smW[buf][w_k4_base + 2][w_row] = 0;
            smW[buf][w_k4_base + 3][w_row] = 0;
        }
        if (tid < 64) {
            const int bh  = tid >> 5;
            const int r   = tid & 31;
            const int gr2 = m0 + r;
            const int blk = blk0 + bh;
            smWd[buf][bh][r] = (gr2 < out_dim && blk < n_blocks)
                ? __half2float(w_d[static_cast<size_t>(gr2) * static_cast<size_t>(n_blocks) + blk])
                : 0.0f;
        }
        const int gc = n0 + x_col;
        smX[buf][x_k4][x_col] = (gc < T && blk0 < n_blocks)
            ? x32[static_cast<size_t>(gc) * static_cast<size_t>(in_dim4) + (blk0 << 3) + x_k4]
            : 0;
        smX[buf][8 + x_k4][x_col] = (gc < T && (blk0 + 1) < n_blocks)
            ? x32[static_cast<size_t>(gc) * static_cast<size_t>(in_dim4) + ((blk0 + 1) << 3) + x_k4]
            : 0;
        if (tid < 32) {
            const int bh  = tid >> 4;
            const int c   = tid & 15;
            const int gc2 = n0 + c;
            const int blk = blk0 + bh;
            smXd[buf][bh][c] = (gc2 < T && blk < n_blocks)
                ? x_d[static_cast<size_t>(gc2) * static_cast<size_t>(n_blocks) + blk]
                : 0.0f;
        }
    };

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    load_stage(0, 0);
    __syncthreads();

    for (int blk0 = 0, step = 0; blk0 < n_blocks; blk0 += 2, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (blk0 + 2 < n_blocks) {
            load_stage(blk0 + 2, nxt);
        }

        #pragma unroll
        for (int bh = 0; bh < 2; ++bh) {
            int isum00 = 0, isum01 = 0, isum10 = 0, isum11 = 0;
            const int kbase = bh << 3;
            #pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                const int32_t w0 = smW[cur][kbase + k4][r0 + 0];
                const int32_t w1 = smW[cur][kbase + k4][r0 + 1];
                const int32_t x0 = smX[cur][kbase + k4][c0 + 0];
                const int32_t x1 = smX[cur][kbase + k4][c0 + 1];
                isum00 = dp4a_i8(w0, x0, isum00);
                isum01 = dp4a_i8(w0, x1, isum01);
                isum10 = dp4a_i8(w1, x0, isum10);
                isum11 = dp4a_i8(w1, x1, isum11);
            }
            const float wd0 = smWd[cur][bh][r0 + 0];
            const float wd1 = smWd[cur][bh][r0 + 1];
            const float xd0 = smXd[cur][bh][c0 + 0];
            const float xd1 = smXd[cur][bh][c0 + 1];
            acc00 = fmaf(static_cast<float>(isum00), wd0 * xd0, acc00);
            acc01 = fmaf(static_cast<float>(isum01), wd0 * xd1, acc01);
            acc10 = fmaf(static_cast<float>(isum10), wd1 * xd0, acc10);
            acc11 = fmaf(static_cast<float>(isum11), wd1 * xd1, acc11);
        }

        if (blk0 + 2 < n_blocks) {
            __syncthreads();
        }
    }

    const int gr0 = m0 + r0;
    const int gr1 = gr0 + 1;
    const int gc0 = n0 + c0;
    const int gc1 = gc0 + 1;
    if (gr0 < out_dim) {
        const float b0 = bias ? bias[gr0] : 0.0f;
        if (gc0 < T) y[static_cast<size_t>(gc0) * static_cast<size_t>(out_dim) + gr0] = acc00 + b0;
        if (gc1 < T) y[static_cast<size_t>(gc1) * static_cast<size_t>(out_dim) + gr0] = acc01 + b0;
    }
    if (gr1 < out_dim) {
        const float b1 = bias ? bias[gr1] : 0.0f;
        if (gc0 < T) y[static_cast<size_t>(gc0) * static_cast<size_t>(out_dim) + gr1] = acc10 + b1;
        if (gc1 < T) y[static_cast<size_t>(gc1) * static_cast<size_t>(out_dim) + gr1] = acc11 + b1;
    }
}

__global__ void gemm_q8_0_q8_1_dp4a_32x16_k64_sm61_kernel(const int8_t* __restrict__ w_qs,
                                                          const half* __restrict__ w_d,
                                                          const float* __restrict__ bias,
                                                          const int8_t* __restrict__ x_qs,
                                                          const float* __restrict__ x_d,
                                                          float* __restrict__ y,
                                                          int T,
                                                          int out_dim,
                                                          int in_dim) {
    gemm_q8_0_q8_1_dp4a_32x16_k64_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x << 5, blockIdx.y << 4, T, out_dim, in_dim);
}

__global__ void fused_qkv_gemm_q8_0_q8_1_32x16_k64_sm61_kernel(const int8_t* __restrict__ wq_qs,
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
                                                               int T,
                                                               int in_dim) {
    const int gm0 = blockIdx.x << 5;
    const int n0  = blockIdx.y << 4;
    if (gm0 < q_dim) {
        gemm_q8_0_q8_1_dp4a_32x16_k64_tile_device(wq_qs, wq_d, bq, x_qs, x_d, yq, gm0, n0, T, q_dim, in_dim);
    } else if (gm0 < q_dim + k_dim) {
        gemm_q8_0_q8_1_dp4a_32x16_k64_tile_device(wk_qs, wk_d, bk, x_qs, x_d, yk, gm0 - q_dim, n0, T, k_dim, in_dim);
    } else if (gm0 < q_dim + k_dim + v_dim) {
        gemm_q8_0_q8_1_dp4a_32x16_k64_tile_device(wv_qs, wv_d, bv, x_qs, x_d, yv, gm0 - q_dim - k_dim, n0, T, v_dim, in_dim);
    }
}

// ============================================================================
// 5. 同前缀多请求专用核函数：Packed/Batched RoPE+KVAppend、Cascade Attention、Gather & Batch Argmax
// ============================================================================
__global__ void rope_neox_packed_kernel(const float* __restrict__ x_in,
                                        float* __restrict__ x_out,
                                        const int* __restrict__ pos_arr,
                                        int total_T,
                                        int n_head,
                                        int head_dim,
                                        float rope_base) {
    const int half_d = head_dim >> 1;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int total  = total_T * n_head * half_d;
    if (idx >= total) return;

    const int d   = idx % half_d;
    const int tmp = idx / half_d;
    const int h   = tmp % n_head;
    const int t   = tmp / n_head;

    const float pos   = static_cast<float>(pos_arr[t]);
    const float freq  = powf(rope_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    float s, c;
    __sincosf(pos * freq, &s, &c);

    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(head_dim);
    const float  x0   = x_in[base + d];
    const float  x1   = x_in[base + d + half_d];
    x_out[base + d]          = x0 * c - x1 * s;
    x_out[base + d + half_d] = x0 * s + x1 * c;
}

__global__ void fused_rope_neox_cache_append_f16_packed_kernel(const float* __restrict__ x,
                                                               half* __restrict__ suf_cache,
                                                               const int* __restrict__ pos_arr,
                                                               const int* __restrict__ req_arr,
                                                               const int* __restrict__ lpos_arr,
                                                               int total_T,
                                                               int S_cap,
                                                               int n_head_kv,
                                                               int head_dim,
                                                               float rope_base) {
    const int half_d = head_dim >> 1;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int total  = total_T * n_head_kv * half_d;
    if (idx >= total) return;

    const int d   = idx % half_d;
    const int tmp = idx / half_d;
    const int h   = tmp % n_head_kv;
    const int t   = tmp / n_head_kv;

    const int   req  = req_arr[t];
    const int   lp   = lpos_arr[t];
    if (lp >= S_cap) return;

    const float pos  = static_cast<float>(pos_arr[t]);
    const float freq = powf(rope_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    float s, c;
    __sincosf(pos * freq, &s, &c);

    const int    kv_dim = n_head_kv * head_dim;
    const size_t in_off = (static_cast<size_t>(t) * static_cast<size_t>(n_head_kv) + h) * static_cast<size_t>(head_dim);
    const size_t dst    = (static_cast<size_t>(req) * static_cast<size_t>(S_cap) + lp) * static_cast<size_t>(kv_dim) +
                          static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    const float x0 = x[in_off + d];
    const float x1 = x[in_off + d + half_d];
    suf_cache[dst + d]          = __float2half(x0 * c - x1 * s);
    suf_cache[dst + d + half_d] = __float2half(x0 * s + x1 * c);
}

__global__ void cache_append_f16_packed_kernel(const float* __restrict__ x,
                                               half* __restrict__ suf_cache,
                                               const int* __restrict__ req_arr,
                                               const int* __restrict__ lpos_arr,
                                               int total_T,
                                               int S_cap,
                                               int kv_dim) {
    const int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = total_T * kv_dim;
    if (idx >= total) return;
    const int d   = idx % kv_dim;
    const int t   = idx / kv_dim;
    const int req = req_arr[t];
    const int lp  = lpos_arr[t];
    if (lp >= S_cap) return;
    suf_cache[(static_cast<size_t>(req) * static_cast<size_t>(S_cap) + lp) * static_cast<size_t>(kv_dim) + d] =
        __float2half(x[idx]);
}

// Hydragen / Cascade GQA Attention（单份只读共享前缀 KV + 私有后缀 KV，4-Warp Online-Softmax LSE 合并）
template <int HEAD_DIM>
__global__ void gqa_attention_cascade_f16_kernel(const float* __restrict__ q,
                                                 const half* __restrict__ pre_k,
                                                 const half* __restrict__ pre_v,
                                                 const half* __restrict__ suf_k,
                                                 const half* __restrict__ suf_v,
                                                 const int* __restrict__ q_req,
                                                 const int* __restrict__ q_slen,
                                                 float* __restrict__ out,
                                                 int P,
                                                 int S_cap,
                                                 int n_head,
                                                 int n_head_kv,
                                                 float scale) {
    constexpr int E = HEAD_DIM / 32;
    const int h     = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int wid   = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31;

    const int kv_h   = h / (n_head / n_head_kv);
    const int kv_dim = n_head_kv * HEAD_DIM;
    const int req    = q_req[q_idx];
    const int s_len  = q_slen[q_idx];

    const float* q_ptr = q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
    float q_r[E];
    float o_r[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        q_r[e] = q_ptr[lane + e * 32] * scale;
        o_r[e] = 0.0f;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    // 1. 共享只读前缀 KV [0 .. P)（全批次 B 请求共享同一 L2 缓存数据）
    for (int t = wid; t < P; t += 4) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h) * HEAD_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            dot = fmaf(q_r[e], __half2float(pre_k[off + lane + e * 32]), dot);
        }
        dot = warp_allreduce_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        #pragma unroll
        for (int e = 0; e < E; ++e) {
            o_r[e] = fmaf(p, __half2float(pre_v[off + lane + e * 32]), o_r[e] * alpha);
        }
    }

    // 2. 私有后缀 KV [req, 0 .. s_len)（无缝续接 Online-Softmax，与连续 KV 100% 数学等价）
    const half* sk_base = suf_k + static_cast<size_t>(req) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim);
    const half* sv_base = suf_v + static_cast<size_t>(req) * static_cast<size_t>(S_cap) * static_cast<size_t>(kv_dim);
    for (int t = wid; t < s_len; t += 4) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h) * HEAD_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            dot = fmaf(q_r[e], __half2float(sk_base[off + lane + e * 32]), dot);
        }
        dot = warp_allreduce_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        const float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        #pragma unroll
        for (int e = 0; e < E; ++e) {
            o_r[e] = fmaf(p, __half2float(sv_base[off + lane + e * 32]), o_r[e] * alpha);
        }
    }

    // 3. 4-Warp LSE 归并
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][HEAD_DIM];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        sm_o[wid][lane + e * 32] = o_r[e];
    }
    __syncthreads();

    if (wid == 0) {
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w[4];
        float l_all = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]   = (sm_m[k] == -FLT_MAX) ? 0.0f : expf(sm_m[k] - m_all);
            l_all += sm_l[k] * w[k];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* o_ptr = out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            const int d = lane + e * 32;
            const float sum = sm_o[0][d] * w[0] + sm_o[1][d] * w[1] + sm_o[2][d] * w[2] + sm_o[3][d] * w[3];
            o_ptr[d] = sum * inv_l;
        }
    }
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src,
                                       float* __restrict__ dst,
                                       const int* __restrict__ row_indices,
                                       int B,
                                       int D) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= D) return;
    const int src_row = row_indices[b];
    dst[static_cast<size_t>(b) * static_cast<size_t>(D) + d] =
        src[static_cast<size_t>(src_row) * static_cast<size_t>(D) + d];
}

__global__ void argmax_batch_kernel(const float* __restrict__ logits,
                                    int n_vocab,
                                    int32_t* __restrict__ out_toks) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(b) * static_cast<size_t>(n_vocab);

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float   sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sm_v[tid + s] > sm_v[tid] || (sm_v[tid + s] == sm_v[tid] && sm_i[tid + s] < sm_i[tid])) {
                sm_v[tid] = sm_v[tid + s];
                sm_i[tid] = sm_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_toks[b] = sm_i[0];
}

__global__ void sp_decode_step_advance_kernel(int32_t* __restrict__ cur_toks,
                                              const int32_t* __restrict__ next_toks,
                                              int* __restrict__ pos_arr,
                                              int* __restrict__ lpos_arr,
                                              int* __restrict__ slen_arr,
                                              int B,
                                              int S_cap) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    cur_toks[b] = next_toks[b];
    const int next_lp = lpos_arr[b] + 1;
    if (next_lp < S_cap) {
        pos_arr[b]  += 1;
        lpos_arr[b]  = next_lp;
        slen_arr[b]  = next_lp + 1;
    }
}

// ============================================================================
// 高算术强度双缓冲 128x64x32 (8x4 微核) __dp4a GEMM (sm_61+ Pascal 调优)
//   - 256 线程 (16x16)，每线程计算 8(M) x 4(N) = 32 输出（256 条 __dp4a / K-block）
//   - X 激活全局读取减半，256 线程 1:1 LDG.128 无分支加载 W，双缓冲共享内存 14.3 KB
// ============================================================================
__device__ __forceinline__ void gemm_q8_0_q8_1_128x64_tile_device(const int8_t* __restrict__ w_qs,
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
    const int ty       = tid >> 4;    // 0..15 -> 8 rows along M
    const int tx       = tid & 15;    // 0..15 -> 4 cols along N
    const int r0       = ty * 8;
    const int c0       = tx * 4;
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) int32_t smW[2][8][132];
    __shared__ __align__(16) int32_t smX[2][8][68];
    __shared__ __align__(16) float   smWd[2][128];
    __shared__ __align__(16) float   smXd[2][64];

    float acc[8][4];
    #pragma unroll
    for (int a = 0; a < 8; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    // 全部 256 线程各加载 1 个 int4 的 W (128 行 x 2 int4)
    const int  w_row  = tid >> 1; // 0..127
    const int  w_half = tid & 1;  // 0 or 1
    const int  w_kb   = w_half << 2;
    const int  gw_row = m_base + w_row;
    const bool vw_ld  = (gw_row < out_dim);
    const int4* w_q4_base = vw_ld
        ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gw_row) * static_cast<size_t>(in_dim))
        : nullptr;

    // 线程 0..127 同时加载 1 个 int4 的 X (64 行 x 2 int4)
    const bool do_x   = (tid < 128);
    const int  x_row  = tid >> 1; // 0..63
    const int  x_half = tid & 1;
    const int  x_kb   = x_half << 2;
    const int  gx_row = n_base + x_row;
    const bool vx_ld  = do_x && (gx_row < L);
    const int4* x_q4_base = vx_ld
        ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(gx_row) * static_cast<size_t>(in_dim))
        : nullptr;

    // 线程 0..127 加载 smWd，线程 128..191 加载 smXd
    const bool  do_wd  = (tid < 128);
    const int   gwd    = m_base + tid;
    const bool  v_wd   = do_wd && (gwd < out_dim);
    const half* wd_ptr = v_wd ? (w_d + static_cast<size_t>(gwd) * static_cast<size_t>(n_blocks)) : nullptr;

    const bool   do_xd  = (tid >= 128 && tid < 192);
    const int    xd_idx = tid - 128;
    const int    gxd    = n_base + xd_idx;
    const bool   v_xd   = do_xd && (gxd < L);
    const float* xd_ptr = v_xd ? (x_d + static_cast<size_t>(gxd) * static_cast<size_t>(n_blocks)) : nullptr;

    // Prologue: 加载第 0 块
    {
        const int4 wq4 = vw_ld ? w_q4_base[w_half] : make_int4(0, 0, 0, 0);
        smW[0][w_kb + 0][w_row] = wq4.x;
        smW[0][w_kb + 1][w_row] = wq4.y;
        smW[0][w_kb + 2][w_row] = wq4.z;
        smW[0][w_kb + 3][w_row] = wq4.w;
        if (do_x) {
            const int4 xq4 = vx_ld ? x_q4_base[x_half] : make_int4(0, 0, 0, 0);
            smX[0][x_kb + 0][x_row] = xq4.x;
            smX[0][x_kb + 1][x_row] = xq4.y;
            smX[0][x_kb + 2][x_row] = xq4.z;
            smX[0][x_kb + 3][x_row] = xq4.w;
        }
        if (do_wd) smWd[0][tid] = v_wd ? __half2float(wd_ptr[0]) : 0.0f;
        if (do_xd) smXd[0][xd_idx] = v_xd ? xd_ptr[0] : 0.0f;
    }
    __syncthreads();

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        int4  nxt_wq4 = make_int4(0, 0, 0, 0);
        int4  nxt_xq4 = make_int4(0, 0, 0, 0);
        float nxt_wd  = 0.0f;
        float nxt_xd  = 0.0f;
        if (nblk < n_blocks) {
            if (vw_ld) nxt_wq4 = w_q4_base[(nblk << 1) + w_half];
            if (vx_ld) nxt_xq4 = x_q4_base[(nblk << 1) + x_half];
            if (v_wd)  nxt_wd  = __half2float(wd_ptr[nblk]);
            if (v_xd)  nxt_xd  = xd_ptr[nblk];
        }

        int dot[8][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa0 = *reinterpret_cast<const int4*>(&smW[cur][k][r0]);
            const int4 wa1 = *reinterpret_cast<const int4*>(&smW[cur][k][r0 + 4]);
            const int4 xv  = *reinterpret_cast<const int4*>(&smX[cur][k][c0]);

            dot[0][0] = dp4a_i8(wa0.x, xv.x, dot[0][0]); dot[0][1] = dp4a_i8(wa0.x, xv.y, dot[0][1]);
            dot[0][2] = dp4a_i8(wa0.x, xv.z, dot[0][2]); dot[0][3] = dp4a_i8(wa0.x, xv.w, dot[0][3]);

            dot[1][0] = dp4a_i8(wa0.y, xv.x, dot[1][0]); dot[1][1] = dp4a_i8(wa0.y, xv.y, dot[1][1]);
            dot[1][2] = dp4a_i8(wa0.y, xv.z, dot[1][2]); dot[1][3] = dp4a_i8(wa0.y, xv.w, dot[1][3]);

            dot[2][0] = dp4a_i8(wa0.z, xv.x, dot[2][0]); dot[2][1] = dp4a_i8(wa0.z, xv.y, dot[2][1]);
            dot[2][2] = dp4a_i8(wa0.z, xv.z, dot[2][2]); dot[2][3] = dp4a_i8(wa0.z, xv.w, dot[2][3]);

            dot[3][0] = dp4a_i8(wa0.w, xv.x, dot[3][0]); dot[3][1] = dp4a_i8(wa0.w, xv.y, dot[3][1]);
            dot[3][2] = dp4a_i8(wa0.w, xv.z, dot[3][2]); dot[3][3] = dp4a_i8(wa0.w, xv.w, dot[3][3]);

            dot[4][0] = dp4a_i8(wa1.x, xv.x, dot[4][0]); dot[4][1] = dp4a_i8(wa1.x, xv.y, dot[4][1]);
            dot[4][2] = dp4a_i8(wa1.x, xv.z, dot[4][2]); dot[4][3] = dp4a_i8(wa1.x, xv.w, dot[4][3]);

            dot[5][0] = dp4a_i8(wa1.y, xv.x, dot[5][0]); dot[5][1] = dp4a_i8(wa1.y, xv.y, dot[5][1]);
            dot[5][2] = dp4a_i8(wa1.y, xv.z, dot[5][2]); dot[5][3] = dp4a_i8(wa1.y, xv.w, dot[5][3]);

            dot[6][0] = dp4a_i8(wa1.z, xv.x, dot[6][0]); dot[6][1] = dp4a_i8(wa1.z, xv.y, dot[6][1]);
            dot[6][2] = dp4a_i8(wa1.z, xv.z, dot[6][2]); dot[6][3] = dp4a_i8(wa1.z, xv.w, dot[6][3]);

            dot[7][0] = dp4a_i8(wa1.w, xv.x, dot[7][0]); dot[7][1] = dp4a_i8(wa1.w, xv.y, dot[7][1]);
            dot[7][2] = dp4a_i8(wa1.w, xv.z, dot[7][2]); dot[7][3] = dp4a_i8(wa1.w, xv.w, dot[7][3]);
        }

        const float4 wdv0 = *reinterpret_cast<const float4*>(&smWd[cur][r0]);
        const float4 wdv1 = *reinterpret_cast<const float4*>(&smWd[cur][r0 + 4]);
        const float4 xdv  = *reinterpret_cast<const float4*>(&smXd[cur][c0]);
        const float  wd[8] = {wdv0.x, wdv0.y, wdv0.z, wdv0.w, wdv1.x, wdv1.y, wdv1.z, wdv1.w};
        const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
        #pragma unroll
        for (int a = 0; a < 8; ++a) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]);
            }
        }

        if (nblk < n_blocks) {
            smW[nxt][w_kb + 0][w_row] = nxt_wq4.x;
            smW[nxt][w_kb + 1][w_row] = nxt_wq4.y;
            smW[nxt][w_kb + 2][w_row] = nxt_wq4.z;
            smW[nxt][w_kb + 3][w_row] = nxt_wq4.w;
            if (do_x) {
                smX[nxt][x_kb + 0][x_row] = nxt_xq4.x;
                smX[nxt][x_kb + 1][x_row] = nxt_xq4.y;
                smX[nxt][x_kb + 2][x_row] = nxt_xq4.z;
                smX[nxt][x_kb + 3][x_row] = nxt_xq4.w;
            }
            if (do_wd) smWd[nxt][tid] = nxt_wd;
            if (do_xd) smXd[nxt][xd_idx] = nxt_xd;
            __syncthreads();
        }
    }

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int col = n_base + c0 + b;
        if (col < L) {
            float* y_row = y + static_cast<size_t>(col) * static_cast<size_t>(out_dim);
            #pragma unroll
            for (int a = 0; a < 8; ++a) {
                const int row = m_base + r0 + a;
                if (row < out_dim) {
                    y_row[row] = bias ? (acc[a][b] + bias[row]) : acc[a][b];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void gemm_q8_0_q8_1_dp4a_128x64_sm61_kernel(const int8_t* __restrict__ w_qs,
                                            const half* __restrict__ w_d,
                                            const float* __restrict__ bias,
                                            const int8_t* __restrict__ x_qs,
                                            const float* __restrict__ x_d,
                                            float* __restrict__ y,
                                            int L,
                                            int out_dim,
                                            int in_dim) {
    gemm_q8_0_q8_1_128x64_tile_device(w_qs, w_d, bias, x_qs, x_d, y,
                                      blockIdx.x * 128, blockIdx.y * 64, L, out_dim, in_dim);
}

} // namespace llmoo::cuda_kernels_sm61
