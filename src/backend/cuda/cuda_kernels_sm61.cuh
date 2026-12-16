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
// 1. 软件流水 128x64x32 转置共享内存 __dp4a GEMM (sm_61+ Pascal/Turing/Ampere+)
//    计算当前 K-tile 的 32x8=256 条 __dp4a 时，提前预取下一 K-tile 的 LDG.E.128 掩盖显存延迟
// ============================================================================
__global__ void gemm_q8_0_q8_1_dp4a_128x64_pipe_kernel(const int8_t* __restrict__ w_qs,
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

    const int  w_row   = tid >> 1; // 0..127
    const int  w_half  = tid & 1;  // 0 or 1
    const int  kb      = w_half << 2;
    const int  gm_ld   = m_base + w_row;
    const int  gm_sc   = m_base + tid;
    const int  gn_ld   = n_base + w_row;
    const int  gn_sc   = n_base + (tid - 128);
    const bool v_gm_ld = (gm_ld < out_dim);
    const bool v_gm_sc = (tid < 128) && (gm_sc < out_dim);
    const bool v_gn_ld = (tid < 128) && (gn_ld < L);
    const bool v_gn_sc = (tid >= 128 && tid < 192) && (gn_sc < L);

    const int4* w_base_q4 = v_gm_ld ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gm_ld) * static_cast<size_t>(in_dim)) : nullptr;
    const int4* x_base_q4 = v_gn_ld ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(in_dim)) : nullptr;
    const half* wd_base   = v_gm_sc ? (w_d + static_cast<size_t>(gm_sc) * static_cast<size_t>(n_blocks)) : nullptr;
    const float* xd_base  = v_gn_sc ? (x_d + static_cast<size_t>(gn_sc) * static_cast<size_t>(n_blocks)) : nullptr;

    // 预取第 0 块到寄存器
    int4  next_w4 = v_gm_ld ? w_base_q4[w_half] : make_int4(0, 0, 0, 0);
    int4  next_x4 = v_gn_ld ? x_base_q4[w_half] : make_int4(0, 0, 0, 0);
    float next_wd = v_gm_sc ? __half2float(wd_base[0]) : 0.0f;
    float next_xd = v_gn_sc ? xd_base[0] : 0.0f;

    for (int blk = 0; blk < n_blocks; ++blk) {
        // 写入当前预取块到共享内存
        smW[kb + 0][w_row] = next_w4.x;
        smW[kb + 1][w_row] = next_w4.y;
        smW[kb + 2][w_row] = next_w4.z;
        smW[kb + 3][w_row] = next_w4.w;
        if (tid < 128) {
            smX[kb + 0][w_row] = next_x4.x;
            smX[kb + 1][w_row] = next_x4.y;
            smX[kb + 2][w_row] = next_x4.z;
            smX[kb + 3][w_row] = next_x4.w;
            smWd[tid]          = next_wd;
        } else if (tid < 192) {
            smXd[tid - 128]    = next_xd;
        }
        __syncthreads();

        // 发起下一块的全局预取（与下方 256 条 __dp4a 重叠执行）
        const int nblk = blk + 1;
        if (nblk < n_blocks) {
            const int q4_off = (nblk << 1) + w_half;
            next_w4 = v_gm_ld ? w_base_q4[q4_off] : make_int4(0, 0, 0, 0);
            next_x4 = v_gn_ld ? x_base_q4[q4_off] : make_int4(0, 0, 0, 0);
            next_wd = v_gm_sc ? __half2float(wd_base[nblk]) : 0.0f;
            next_xd = v_gn_sc ? xd_base[nblk] : 0.0f;
        }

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

// ============================================================================
// 2. 模板化 8-Warp FlashAttention Prefill GQA 核函数 (HEAD_DIM = 64 / 128)
//    - 零 Local Memory 寄存器溢出（编译期展开 N_ELEM = HEAD_DIM / 32）
//    - 8 Warps 共享 32xHEAD_DIM K/V 块（8x KV 显存复用）
//    - 4 线程/Key 并行算分 + Tile 级 Online Softmax（每 32 token 仅 1 次 expf）
// ============================================================================
template <int HEAD_DIM>
__global__ void gqa_attention_prefill_flash_opt_kernel(const float* __restrict__ q,
                                                       const half* __restrict__ k_cache,
                                                       const half* __restrict__ v_cache,
                                                       float* __restrict__ out,
                                                       int L,
                                                       int n_head,
                                                       int n_head_kv,
                                                       int n_past,
                                                       float scale) {
    constexpr int BQ     = 8;
    constexpr int BKV    = 32;
    constexpr int N_ELEM = HEAD_DIM / 32; // 2 (hd=64) or 4 (hd=128)
    constexpr int HD2    = HEAD_DIM / 2;

    const int tid    = threadIdx.x; // 0..255
    const int wid    = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int q_base = blockIdx.x * BQ;
    const int q_idx  = q_base + wid;
    const int h      = blockIdx.y;
    if (h >= n_head) return;

    const int kv_h       = h / (n_head / n_head_kv);
    const int kv_dim     = n_head_kv * HEAD_DIM;
    const int my_kv_len  = (q_idx < L) ? (n_past + q_idx + 1) : 0;
    const int max_kv_len = n_past + min(L, q_base + BQ);

    __shared__ __align__(16) half  smK[BKV * HEAD_DIM];
    __shared__ __align__(16) half  smV[BKV * HEAD_DIM];
    __shared__ __align__(16) float smQ[BQ][HEAD_DIM];
    __shared__ __align__(16) float smS[BQ][BKV];

    float o_reg[N_ELEM];
    #pragma unroll
    for (int e = 0; e < N_ELEM; ++e) o_reg[e] = 0.0f;

    if (q_idx < L) {
        const float* q_ptr = q + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
        #pragma unroll
        for (int e = 0; e < N_ELEM; ++e) {
            smQ[wid][e * 32 + lane] = q_ptr[e * 32 + lane];
        }
    }
    __syncwarp();

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    const int k_group = lane >> 2; // 0..7 (8 keys computed in parallel per step)
    const int k_lane  = lane & 3;  // 0..3 (4 threads per key -> HEAD_DIM/4 elems/thread)
    constexpr int K_CHUNK_H2 = HD2 / 4; // 8 half2 (hd=64) or 16 half2 (hd=128)
    const int d2_start = k_lane * K_CHUNK_H2;

    constexpr int TOTAL_H2 = BKV * HD2;

    for (int t0 = 0; t0 < max_kv_len; t0 += BKV) {
        // 256 线程以 half2 合并加载 32 x HEAD_DIM 的 K 和 V
        #pragma unroll
        for (int idx = tid; idx < TOTAL_H2; idx += 256) {
            const int tk = idx / HD2;
            const int d2 = idx % HD2;
            const int t  = t0 + tk;
            half2 k2 = __floats2half2_rn(0.0f, 0.0f);
            half2 v2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < max_kv_len) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h * HEAD_DIM;
                k2 = reinterpret_cast<const half2*>(k_cache + off)[d2];
                v2 = reinterpret_cast<const half2*>(v_cache + off)[d2];
            }
            reinterpret_cast<half2*>(smK + tk * HEAD_DIM)[d2] = k2;
            reinterpret_cast<half2*>(smV + tk * HEAD_DIM)[d2] = v2;
        }
        __syncthreads();

        if (q_idx < L && t0 < my_kv_len) {
            const float2* q_f2 = reinterpret_cast<const float2*>(&smQ[wid][0]) + d2_start;

            // Phase A: 4 线程/Key 并行计算 32 个 Key 的点积（4 步 x 8 Keys）
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int tk = step * 8 + k_group;
                const half2* k_h2 = reinterpret_cast<const half2*>(smK + tk * HEAD_DIM) + d2_start;
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < K_CHUNK_H2; ++j) {
                    const float2 qv = q_f2[j];
                    const float2 kv = __half22float2(k_h2[j]);
                    dot = fmaf(qv.x, kv.x, dot);
                    dot = fmaf(qv.y, kv.y, dot);
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                if (k_lane == 0) {
                    smS[wid][tk] = dot * scale;
                }
            }
            __syncwarp();

            // Phase B: Tile 级 Online Softmax（32 线程各算 1 个 key，全块仅 1 次 expf）
            const int   t_glob = t0 + lane;
            const float s      = (t_glob < my_kv_len) ? smS[wid][lane] : -FLT_MAX;
            const float m_tile = warp_allreduce_max(s);
            const float m_new  = fmaxf(m_w, m_tile);
            const float p      = (t_glob < my_kv_len) ? expf(s - m_new) : 0.0f;
            const float l_tile = warp_allreduce_sum(p);
            const float alpha  = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
            l_w = l_w * alpha + l_tile;
            m_w = m_new;
            smS[wid][lane] = p;
            __syncwarp();

            // Phase C: P @ V（纯寄存器累加，零 Local Memory 溢出）
            #pragma unroll
            for (int e = 0; e < N_ELEM; ++e) o_reg[e] *= alpha;

            const int t_end = min(BKV, my_kv_len - t0);
            for (int tk = 0; tk < t_end; ++tk) {
                const float pv = smS[wid][tk];
                const half* vt = smV + tk * HEAD_DIM;
                #pragma unroll
                for (int e = 0; e < N_ELEM; ++e) {
                    o_reg[e] = fmaf(pv, __half2float(vt[e * 32 + lane]), o_reg[e]);
                }
            }
        }
        __syncthreads();
    }

    if (q_idx < L) {
        float* o_ptr = out + (static_cast<size_t>(q_idx) * static_cast<size_t>(n_head) + h) * static_cast<size_t>(HEAD_DIM);
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        #pragma unroll
        for (int e = 0; e < N_ELEM; ++e) {
            o_ptr[e * 32 + lane] = o_reg[e] * inv_l;
        }
    }
}

} // namespace llmoo::cuda_kernels_sm61
