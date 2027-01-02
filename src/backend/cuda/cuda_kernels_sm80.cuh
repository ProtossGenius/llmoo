// FILE_PATH: src/backend/cuda/cuda_kernels_sm80.cuh
#pragma once

#include "cuda_kernels.cuh"
#include <cuda_bf16.h>

namespace llmoo::cuda_kernels_sm80 {

using llmoo::cuda_kernels::dp4a_i8;
using llmoo::cuda_kernels::warp_reduce_sum;

// ============================================================================
// 1. sm_80+ 通用 INT8 Tensor Core 原语：mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//    - K = 32 严格对齐单个 Q8_0 / Q8_1 量化块，每次 MMA 直接产出整块整数点积
//    - 非 sm_80+ 编译目标由 #if 安全回退，保证 sm_61 零语法/二进制负担
// ============================================================================
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = d1 = d2 = d3 = 0;
#endif
}

// ============================================================================
// 2. 双缓冲 64x64x32 INT8 Tensor Core Q8_0 × Q8_1 GEMM (256 threads = 8 warps)
//    - Warp 划分 4(M) x 2(N)：每个 Warp 负责 16(M) x 32(N) = 4 次 m16n8k32
//    - 共享内存 stride=9 uint32 消除 bank conflict，总计 ~10.2 KB
// ============================================================================
__device__ __forceinline__ void gemm_q8_0_q8_1_tc_64x64_tile_device(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_d,
    const float* __restrict__ bias,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ y,
    int m_base,
    int n_base,
    int L,
    int out_dim,
    int in_dim,
    const float* __restrict__ residual = nullptr) {
    const int tid      = threadIdx.x; // 0..255
    const int wid      = tid >> 5;    // 0..7
    const int lane     = tid & 31;    // 0..31
    const int warp_m   = wid >> 1;    // 0..3 -> 16 rows each
    const int warp_n   = wid & 1;     // 0..1 -> 32 cols each
    const int wm_base  = warp_m * 16;
    const int wn_base  = warp_n * 32;
    const int grp      = lane >> 2;   // 0..7
    const int t4       = lane & 3;    // 0..3
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) uint32_t smW[2][64][9];
    __shared__ __align__(16) uint32_t smX[2][64][9];
    __shared__ __align__(16) float    smWd[2][64];
    __shared__ __align__(16) float    smXd[2][64];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // 协作加载：tid 0..127 加载 W (64行x2 int4)，tid 128..255 加载 X (64行x2 int4)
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

    // Prologue: 预载第 0 块到 buffer 0
    {
        const int4 q4 = v_ld ? base_q4[lhalf] : make_int4(0, 0, 0, 0);
        if (is_w) {
            smW[0][lrow][kb + 0] = static_cast<uint32_t>(q4.x);
            smW[0][lrow][kb + 1] = static_cast<uint32_t>(q4.y);
            smW[0][lrow][kb + 2] = static_cast<uint32_t>(q4.z);
            smW[0][lrow][kb + 3] = static_cast<uint32_t>(q4.w);
            if (do_sc) smWd[0][ltid] = v_sc ? __half2float(wd_ptr[0]) : 0.0f;
        } else {
            smX[0][lrow][kb + 0] = static_cast<uint32_t>(q4.x);
            smX[0][lrow][kb + 1] = static_cast<uint32_t>(q4.y);
            smX[0][lrow][kb + 2] = static_cast<uint32_t>(q4.z);
            smX[0][lrow][kb + 3] = static_cast<uint32_t>(q4.w);
            if (do_sc) smXd[0][ltid] = v_sc ? xd_ptr[0] : 0.0f;
        }
    }
    __syncthreads();

    const int r0 = wm_base + grp;
    const int r8 = r0 + 8;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        int4  next_q4 = make_int4(0, 0, 0, 0);
        float next_sc = 0.0f;
        if (nblk < n_blocks) {
            if (v_ld) next_q4 = base_q4[(nblk << 1) + lhalf];
            if (v_sc) next_sc = is_w ? __half2float(wd_ptr[nblk]) : xd_ptr[nblk];
        }

        // 加载 A 片段（16x32）与 W 缩放，复用于 4 个 N-tile
        const uint32_t a0  = smW[cur][r0][t4];
        const uint32_t a1  = smW[cur][r8][t4];
        const uint32_t a2  = smW[cur][r0][t4 + 4];
        const uint32_t a3  = smW[cur][r8][t4 + 4];
        const float    wd0 = smWd[cur][r0];
        const float    wd8 = smWd[cur][r8];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int      nb    = wn_base + (nt << 3);
            const int      x_row = nb + grp;
            const uint32_t b0    = smX[cur][x_row][t4];
            const uint32_t b1    = smX[cur][x_row][t4 + 4];

            int32_t c0, c1, c2, c3;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

            const float xd0 = smXd[cur][nb + (t4 << 1)];
            const float xd1 = smXd[cur][nb + (t4 << 1) + 1];

            acc[nt][0] = fmaf(static_cast<float>(c0), wd0 * xd0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), wd0 * xd1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), wd8 * xd0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), wd8 * xd1, acc[nt][3]);
        }

        if (nblk < n_blocks) {
            if (is_w) {
                smW[nxt][lrow][kb + 0] = static_cast<uint32_t>(next_q4.x);
                smW[nxt][lrow][kb + 1] = static_cast<uint32_t>(next_q4.y);
                smW[nxt][lrow][kb + 2] = static_cast<uint32_t>(next_q4.z);
                smW[nxt][lrow][kb + 3] = static_cast<uint32_t>(next_q4.w);
                if (do_sc) smWd[nxt][ltid] = next_sc;
            } else {
                smX[nxt][lrow][kb + 0] = static_cast<uint32_t>(next_q4.x);
                smX[nxt][lrow][kb + 1] = static_cast<uint32_t>(next_q4.y);
                smX[nxt][lrow][kb + 2] = static_cast<uint32_t>(next_q4.z);
                smX[nxt][lrow][kb + 3] = static_cast<uint32_t>(next_q4.w);
                if (do_sc) smXd[nxt][ltid] = next_sc;
            }
            __syncthreads();
        }
    }

    // Epilogue 写回：同一 t4 的 8 个 lane 沿 gm 连续写回
    const int   gm0 = m_base + r0;
    const int   gm8 = m_base + r8;
    const bool  v0  = (gm0 < out_dim);
    const bool  v8  = (gm8 < out_dim);
    const float bv0 = (bias && v0) ? bias[gm0] : 0.0f;
    const float bv8 = (bias && v8) ? bias[gm8] : 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gn0 = n_base + wn_base + (nt << 3) + (t4 << 1);
        const int gn1 = gn0 + 1;
        if (gn0 < L) {
            const size_t roff0 = static_cast<size_t>(gn0) * static_cast<size_t>(out_dim);
            float*       y_row0 = y + roff0;
            const float* r_row0 = residual ? (residual + roff0) : nullptr;
            if (v0) y_row0[gm0] = acc[nt][0] + bv0 + (r_row0 ? r_row0[gm0] : 0.0f);
            if (v8) y_row0[gm8] = acc[nt][2] + bv8 + (r_row0 ? r_row0[gm8] : 0.0f);
        }
        if (gn1 < L) {
            const size_t roff1 = static_cast<size_t>(gn1) * static_cast<size_t>(out_dim);
            float*       y_row1 = y + roff1;
            const float* r_row1 = residual ? (residual + roff1) : nullptr;
            if (v0) y_row1[gm0] = acc[nt][1] + bv0 + (r_row1 ? r_row1[gm0] : 0.0f);
            if (v8) y_row1[gm8] = acc[nt][3] + bv8 + (r_row1 ? r_row1[gm8] : 0.0f);
        }
    }
}

// ============================================================================
// 3. 双缓冲 64x32x32 INT8 Tensor Core Q8_0 × Q8_1 GEMM (128 threads = 4 warps)
//    - 面向 2 <= T <= 32（Shared-Prefix B=2..32 与小批量 Prefill）
//    - 共享内存 ~7.7 KB，高波次占用率
// ============================================================================
__device__ __forceinline__ void gemm_q8_0_q8_1_tc_64x32_tile_device(
    const int8_t* __restrict__ w_qs,
    const half* __restrict__ w_d,
    const float* __restrict__ bias,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ y,
    int m_base,
    int n_base,
    int L,
    int out_dim,
    int in_dim,
    const float* __restrict__ residual = nullptr) {
    const int tid      = threadIdx.x; // 0..127
    const int wid      = tid >> 5;    // 0..3 -> 16 rows each
    const int lane     = tid & 31;    // 0..31
    const int wm_base  = wid * 16;
    const int grp      = lane >> 2;   // 0..7
    const int t4       = lane & 3;    // 0..3
    const int n_blocks = in_dim >> 5;

    __shared__ __align__(16) uint32_t smW[2][64][9];
    __shared__ __align__(16) uint32_t smX[2][32][9];
    __shared__ __align__(16) float    smWd[2][64];
    __shared__ __align__(16) float    smXd[2][32];

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // 128 线程全部加载 W (64行x2 int4)；tid < 64 同时加载 X (32行x2 int4)
    const int   w_lrow  = tid >> 1; // 0..63
    const int   w_lhalf = tid & 1;  // 0 or 1
    const int   w_kb    = w_lhalf << 2;
    const int   w_grow  = m_base + w_lrow;
    const bool  w_vld   = (w_grow < out_dim);
    const int4* w_base  = w_vld
        ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(w_grow) * static_cast<size_t>(in_dim))
        : nullptr;

    const bool  w_dosc  = (tid < 64);
    const bool  w_vsc   = w_dosc && (m_base + tid < out_dim);
    const half* wd_ptr  = w_vsc ? (w_d + static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_blocks)) : nullptr;

    const bool  x_act   = (tid < 64);
    const int   x_lrow  = tid >> 1; // 0..31 when x_act
    const int   x_lhalf = tid & 1;
    const int   x_kb    = x_lhalf << 2;
    const int   x_grow  = n_base + x_lrow;
    const bool  x_vld   = x_act && (x_grow < L);
    const int4* x_base  = x_vld
        ? reinterpret_cast<const int4*>(x_qs + static_cast<size_t>(x_grow) * static_cast<size_t>(in_dim))
        : nullptr;

    const bool   x_dosc = (tid < 32);
    const bool   x_vsc  = x_dosc && (n_base + tid < L);
    const float* xd_ptr = x_vsc ? (x_d + static_cast<size_t>(n_base + tid) * static_cast<size_t>(n_blocks)) : nullptr;

    // Prologue
    {
        const int4 wq4 = w_vld ? w_base[w_lhalf] : make_int4(0, 0, 0, 0);
        smW[0][w_lrow][w_kb + 0] = static_cast<uint32_t>(wq4.x);
        smW[0][w_lrow][w_kb + 1] = static_cast<uint32_t>(wq4.y);
        smW[0][w_lrow][w_kb + 2] = static_cast<uint32_t>(wq4.z);
        smW[0][w_lrow][w_kb + 3] = static_cast<uint32_t>(wq4.w);
        if (w_dosc) smWd[0][tid] = w_vsc ? __half2float(wd_ptr[0]) : 0.0f;

        if (x_act) {
            const int4 xq4 = x_vld ? x_base[x_lhalf] : make_int4(0, 0, 0, 0);
            smX[0][x_lrow][x_kb + 0] = static_cast<uint32_t>(xq4.x);
            smX[0][x_lrow][x_kb + 1] = static_cast<uint32_t>(xq4.y);
            smX[0][x_lrow][x_kb + 2] = static_cast<uint32_t>(xq4.z);
            smX[0][x_lrow][x_kb + 3] = static_cast<uint32_t>(xq4.w);
        }
        if (x_dosc) smXd[0][tid] = x_vsc ? xd_ptr[0] : 0.0f;
    }
    __syncthreads();

    const int r0 = wm_base + grp;
    const int r8 = r0 + 8;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        int4  next_wq4 = make_int4(0, 0, 0, 0);
        int4  next_xq4 = make_int4(0, 0, 0, 0);
        float next_wsc = 0.0f;
        float next_xsc = 0.0f;
        if (nblk < n_blocks) {
            if (w_vld) next_wq4 = w_base[(nblk << 1) + w_lhalf];
            if (w_vsc) next_wsc = __half2float(wd_ptr[nblk]);
            if (x_vld) next_xq4 = x_base[(nblk << 1) + x_lhalf];
            if (x_vsc) next_xsc = xd_ptr[nblk];
        }

        const uint32_t a0  = smW[cur][r0][t4];
        const uint32_t a1  = smW[cur][r8][t4];
        const uint32_t a2  = smW[cur][r0][t4 + 4];
        const uint32_t a3  = smW[cur][r8][t4 + 4];
        const float    wd0 = smWd[cur][r0];
        const float    wd8 = smWd[cur][r8];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int      nb    = nt << 3;
            const int      x_row = nb + grp;
            const uint32_t b0    = smX[cur][x_row][t4];
            const uint32_t b1    = smX[cur][x_row][t4 + 4];

            int32_t c0, c1, c2, c3;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

            const float xd0 = smXd[cur][nb + (t4 << 1)];
            const float xd1 = smXd[cur][nb + (t4 << 1) + 1];

            acc[nt][0] = fmaf(static_cast<float>(c0), wd0 * xd0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), wd0 * xd1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), wd8 * xd0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), wd8 * xd1, acc[nt][3]);
        }

        if (nblk < n_blocks) {
            smW[nxt][w_lrow][w_kb + 0] = static_cast<uint32_t>(next_wq4.x);
            smW[nxt][w_lrow][w_kb + 1] = static_cast<uint32_t>(next_wq4.y);
            smW[nxt][w_lrow][w_kb + 2] = static_cast<uint32_t>(next_wq4.z);
            smW[nxt][w_lrow][w_kb + 3] = static_cast<uint32_t>(next_wq4.w);
            if (w_dosc) smWd[nxt][tid] = next_wsc;

            if (x_act) {
                smX[nxt][x_lrow][x_kb + 0] = static_cast<uint32_t>(next_xq4.x);
                smX[nxt][x_lrow][x_kb + 1] = static_cast<uint32_t>(next_xq4.y);
                smX[nxt][x_lrow][x_kb + 2] = static_cast<uint32_t>(next_xq4.z);
                smX[nxt][x_lrow][x_kb + 3] = static_cast<uint32_t>(next_xq4.w);
            }
            if (x_dosc) smXd[nxt][tid] = next_xsc;
            __syncthreads();
        }
    }

    const int   gm0 = m_base + r0;
    const int   gm8 = m_base + r8;
    const bool  v0  = (gm0 < out_dim);
    const bool  v8  = (gm8 < out_dim);
    const float bv0 = (bias && v0) ? bias[gm0] : 0.0f;
    const float bv8 = (bias && v8) ? bias[gm8] : 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gn0 = n_base + (nt << 3) + (t4 << 1);
        const int gn1 = gn0 + 1;
        if (gn0 < L) {
            const size_t roff0 = static_cast<size_t>(gn0) * static_cast<size_t>(out_dim);
            float*       y_row0 = y + roff0;
            const float* r_row0 = residual ? (residual + roff0) : nullptr;
            if (v0) y_row0[gm0] = acc[nt][0] + bv0 + (r_row0 ? r_row0[gm0] : 0.0f);
            if (v8) y_row0[gm8] = acc[nt][2] + bv8 + (r_row0 ? r_row0[gm8] : 0.0f);
        }
        if (gn1 < L) {
            const size_t roff1 = static_cast<size_t>(gn1) * static_cast<size_t>(out_dim);
            float*       y_row1 = y + roff1;
            const float* r_row1 = residual ? (residual + roff1) : nullptr;
            if (v0) y_row1[gm0] = acc[nt][1] + bv0 + (r_row1 ? r_row1[gm0] : 0.0f);
            if (v8) y_row1[gm8] = acc[nt][3] + bv8 + (r_row1 ? r_row1[gm8] : 0.0f);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void gemm_q8_0_q8_1_tc_64x64_sm80_kernel(const int8_t* __restrict__ w_qs,
                                         const half* __restrict__ w_d,
                                         const float* __restrict__ bias,
                                         const int8_t* __restrict__ x_qs,
                                         const float* __restrict__ x_d,
                                         float* __restrict__ y,
                                         int L,
                                         int out_dim,
                                         int in_dim,
                                         const float* __restrict__ residual = nullptr) {
    gemm_q8_0_q8_1_tc_64x64_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 64, L, out_dim, in_dim, residual);
}

__global__ __launch_bounds__(128, 6)
void gemm_q8_0_q8_1_tc_64x32_sm80_kernel(const int8_t* __restrict__ w_qs,
                                         const half* __restrict__ w_d,
                                         const float* __restrict__ bias,
                                         const int8_t* __restrict__ x_qs,
                                         const float* __restrict__ x_d,
                                         float* __restrict__ y,
                                         int L,
                                         int out_dim,
                                         int in_dim,
                                         const float* __restrict__ residual = nullptr) {
    gemm_q8_0_q8_1_tc_64x32_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 32, L, out_dim, in_dim, residual);
}

__global__ __launch_bounds__(256, 4)
void fused_gate_up_gemm_q8_0_q8_1_tc_64x64_sm80_kernel(
    const int8_t* __restrict__ wg_qs, const half* __restrict__ wg_d, const float* __restrict__ bg,
    const int8_t* __restrict__ wu_qs, const half* __restrict__ wu_d, const float* __restrict__ bu,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yg, float* __restrict__ yu,
    int L, int out_dim, int in_dim) {
    const int g_m = blockIdx.x * 64;
    const int n0  = blockIdx.y * 64;
    if (g_m < out_dim) {
        gemm_q8_0_q8_1_tc_64x64_tile_device(wg_qs, wg_d, bg, x_qs, x_d, yg, g_m, n0, L, out_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_tc_64x64_tile_device(wu_qs, wu_d, bu, x_qs, x_d, yu, g_m - out_dim, n0, L, out_dim, in_dim);
    }
}

__global__ __launch_bounds__(128, 6)
void fused_gate_up_gemm_q8_0_q8_1_tc_64x32_sm80_kernel(
    const int8_t* __restrict__ wg_qs, const half* __restrict__ wg_d, const float* __restrict__ bg,
    const int8_t* __restrict__ wu_qs, const half* __restrict__ wu_d, const float* __restrict__ bu,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yg, float* __restrict__ yu,
    int L, int out_dim, int in_dim) {
    const int g_m = blockIdx.x * 64;
    const int n0  = blockIdx.y * 32;
    if (g_m < out_dim) {
        gemm_q8_0_q8_1_tc_64x32_tile_device(wg_qs, wg_d, bg, x_qs, x_d, yg, g_m, n0, L, out_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_tc_64x32_tile_device(wu_qs, wu_d, bu, x_qs, x_d, yu, g_m - out_dim, n0, L, out_dim, in_dim);
    }
}

__global__ __launch_bounds__(256, 4)
void fused_qkv_gemm_q8_0_q8_1_tc_64x64_sm80_kernel(
    const int8_t* __restrict__ wq_qs, const half* __restrict__ wq_d, const float* __restrict__ bq, int q_dim,
    const int8_t* __restrict__ wk_qs, const half* __restrict__ wk_d, const float* __restrict__ bk, int k_dim,
    const int8_t* __restrict__ wv_qs, const half* __restrict__ wv_d, const float* __restrict__ bv, int v_dim,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int L, int in_dim) {
    const int g_m = blockIdx.x * 64;
    const int n0  = blockIdx.y * 64;
    if (g_m < q_dim) {
        gemm_q8_0_q8_1_tc_64x64_tile_device(wq_qs, wq_d, bq, x_qs, x_d, yq, g_m, n0, L, q_dim, in_dim);
    } else if (g_m < q_dim + k_dim) {
        gemm_q8_0_q8_1_tc_64x64_tile_device(wk_qs, wk_d, bk, x_qs, x_d, yk, g_m - q_dim, n0, L, k_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_tc_64x64_tile_device(wv_qs, wv_d, bv, x_qs, x_d, yv, g_m - q_dim - k_dim, n0, L, v_dim, in_dim);
    }
}

__global__ __launch_bounds__(128, 6)
void fused_qkv_gemm_q8_0_q8_1_tc_64x32_sm80_kernel(
    const int8_t* __restrict__ wq_qs, const half* __restrict__ wq_d, const float* __restrict__ bq, int q_dim,
    const int8_t* __restrict__ wk_qs, const half* __restrict__ wk_d, const float* __restrict__ bk, int k_dim,
    const int8_t* __restrict__ wv_qs, const half* __restrict__ wv_d, const float* __restrict__ bv, int v_dim,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int L, int in_dim) {
    const int g_m = blockIdx.x * 64;
    const int n0  = blockIdx.y * 32;
    if (g_m < q_dim) {
        gemm_q8_0_q8_1_tc_64x32_tile_device(wq_qs, wq_d, bq, x_qs, x_d, yq, g_m, n0, L, q_dim, in_dim);
    } else if (g_m < q_dim + k_dim) {
        gemm_q8_0_q8_1_tc_64x32_tile_device(wk_qs, wk_d, bk, x_qs, x_d, yk, g_m - q_dim, n0, L, k_dim, in_dim);
    } else {
        gemm_q8_0_q8_1_tc_64x32_tile_device(wv_qs, wv_d, bv, x_qs, x_d, yv, g_m - q_dim - k_dim, n0, L, v_dim, in_dim);
    }
}

// ============================================================================
// 4. Blk32 整块 Q8_0 GEMV / FusedQKV / FusedGateUpSwiGLU（通用高 SM 饱和版）
//    - 每 lane 每轮处理完整 32B Q8_0 块（8x dp4a 合并后再乘一次 wd*xd）
//    - scale 访存与 fmaf 减半，配合自适应 2-warp/block 提升 58+ SM 饱和度
// ============================================================================
__global__ void gemv_q8_0_q8_1_blk32_kernel(const int8_t* __restrict__ w_qs,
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
    const int4* w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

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
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = bias ? (acc + bias[row]) : acc;
    }
}

__global__ void fused_qkv_q8_0_q8_1_blk32_kernel(
    const int8_t* __restrict__ wq_qs, const half* __restrict__ wq_d, const float* __restrict__ bq, int q_out,
    const int8_t* __restrict__ wk_qs, const half* __restrict__ wk_d, const float* __restrict__ bk, int k_out,
    const int8_t* __restrict__ wv_qs, const half* __restrict__ wv_d, const float* __restrict__ bv, int v_out,
    const int8_t* __restrict__ x_qs,  const float* __restrict__ x_d,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int in_dim) {
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g_row = blockIdx.x * (blockDim.x >> 5) + wid;
    const int total = q_out + k_out + v_out;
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
    const int4* w_row_q4 = reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* w_row_d  = w_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4     = reinterpret_cast<const int4*>(x_qs);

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
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = bias ? (acc + bias[row]) : acc;
    }
}

__global__ void fused_gate_up_swiglu_q8_0_q8_1_blk32_kernel(
    const int8_t* __restrict__ wg_qs, const half* __restrict__ wg_d, const float* __restrict__ bg,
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
    const int4* wg_q4 = reinterpret_cast<const int4*>(wg_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* wg_dr = wg_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* wu_q4 = reinterpret_cast<const int4*>(wu_qs + static_cast<size_t>(row) * static_cast<size_t>(in_dim));
    const half* wu_dr = wu_d + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    const int4* x_q4  = reinterpret_cast<const int4*>(x_qs);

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
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (bg) acc_g += bg[row];
        if (bu) acc_u += bu[row];
        const float silu = acc_g / (1.0f + expf(-acc_g));
        y[row] = silu * acc_u;
    }
}

// ============================================================================
// 5. Ampere+ (sm_80+) Single-Kernel Online-Softmax FP16 TensorCore FlashAttention-2
//    - Direct FP32 Q & in-place FP16 KV Cache reads -> 0 S/P DRAM materialization, 1 launch!
//    - Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + ldmatrix.x4(.trans)
//    - Supports HEAD_DIM = 64, 128 (4 warps x 16Q, BLOCK_M=64, BLOCK_N=64)
//      and HEAD_DIM = 256 (2 warp-rows x 2 warp-D-halves, BLOCK_M=32, BLOCK_N=32)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ uint32_t pack_f2_to_h2_u32(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int HEAD_DIM>
__global__ __launch_bounds__(128, 2)
void flash_gqa_prefill_tc_f16_sm80_kernel(const float* __restrict__ q,
                                          const half* __restrict__ k_cache,
                                          const half* __restrict__ v_cache,
                                          float* __restrict__ out,
                                          int L,
                                          int n_head,
                                          int n_head_kv,
                                          int n_past,
                                          float scale,
                                          int ring_len) {
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128, "Use hd256 specialization for HEAD_DIM==256");
    constexpr int BLOCK_M = 64;
    constexpr int BLOCK_N = 64;
    constexpr int S_D     = HEAD_DIM + 8;
    constexpr int D_TILES = HEAD_DIM / 8;

    const int q_base = blockIdx.x * BLOCK_M;
    const int h      = blockIdx.y;
    if (q_base >= L || h >= n_head) return;

    const int tid    = threadIdx.x; // 0..127
    const int wid    = tid >> 5;    // 0..3 -> 16 Q rows each
    const int lane   = tid & 31;
    const int grp    = lane >> 2;   // 0..7
    const int t4     = lane & 3;    // 0..3
    const int kv_h   = h / (n_head / n_head_kv);
    const int q_dim  = n_head * HEAD_DIM;
    const int kv_dim = n_head_kv * HEAD_DIM;

    __shared__ __align__(16) half smQ[BLOCK_M][S_D];
    __shared__ __align__(16) half smKV[BLOCK_N][S_D];

    // Load Q[q_base..q_base+63, HEAD_DIM] FP32 -> smQ FP16
    constexpr int HD2 = HEAD_DIM >> 1;
    constexpr int TOTAL_Q_H2 = BLOCK_M * HD2;
    for (int idx = tid; idx < TOTAL_Q_H2; idx += 128) {
        const int qr = idx / HD2;
        const int d2 = idx - qr * HD2;
        const int gq = q_base + qr;
        half2 h2 = __floats2half2_rn(0.0f, 0.0f);
        if (gq < L) {
            const float2 qv = reinterpret_cast<const float2*>(
                q + static_cast<size_t>(gq) * static_cast<size_t>(q_dim) + static_cast<size_t>(h * HEAD_DIM))[d2];
            h2 = __floats2half2_rn(qv.x, qv.y);
        }
        reinterpret_cast<half2*>(&smQ[qr][0])[d2] = h2;
    }
    __syncthreads();

    float O[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;

    const int q_rows_this_blk = min(BLOCK_M, L - q_base);
    const int max_kv_len      = n_past + q_base + q_rows_this_blk;
    const int min_kv_blk      = (ring_len > 0 && (n_past + q_base + 1) > ring_len)
                                    ? (((n_past + q_base + 1 - ring_len) / BLOCK_N) * BLOCK_N)
                                    : 0;
    const int q_abs0 = n_past + q_base + wid * 16 + grp;
    const int q_abs1 = q_abs0 + 8;
    const int min_k0 = (ring_len > 0 && (q_abs0 + 1) > ring_len) ? (q_abs0 + 1 - ring_len) : 0;
    const int min_k1 = (ring_len > 0 && (q_abs1 + 1) > ring_len) ? (q_abs1 + 1 - ring_len) : 0;

    constexpr int TOTAL_KV_H2 = BLOCK_N * HD2;

    for (int t0 = min_kv_blk; t0 < max_kv_len; t0 += BLOCK_N) {
        // 1. Load K[t0..t0+63] into smKV
        for (int idx = tid; idx < TOTAL_KV_H2; idx += 128) {
            const int kr = idx / HD2;
            const int d2 = idx - kr * HD2;
            const int t  = t0 + kr;
            half2 k2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < max_kv_len) {
                const int slot_t = (ring_len > 0) ? (t % ring_len) : t;
                const size_t off = static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
                k2 = __ldg(&reinterpret_cast<const half2*>(k_cache + off)[d2]);
            }
            reinterpret_cast<half2*>(&smKV[kr][0])[d2] = k2;
        }
        __syncthreads();

        // 2. S[16, 64] = Q[16, D] @ K[64, D]^T
        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int dk = 0; dk < HEAD_DIM; dk += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4_b16(a0, a1, a2, a3, &smQ[wid * 16 + (lane & 15)][dk + ((lane >> 4) << 3)]);
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4_b16(b00, b01, b10, b11,
                                &smKV[nt2 * 16 + ((lane >> 4) << 3) + (lane & 7)][dk + (((lane >> 3) & 1) << 3)]);
                mma_m16n8k16_f16_f32(S[nt2 * 2 + 0][0], S[nt2 * 2 + 0][1], S[nt2 * 2 + 0][2], S[nt2 * 2 + 0][3],
                                     a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f16_f32(S[nt2 * 2 + 1][0], S[nt2 * 2 + 1][1], S[nt2 * 2 + 1][2], S[nt2 * 2 + 1][3],
                                     a0, a1, a2, a3, b10, b11);
            }
        }

        // 3. Scale + causal/ring mask + warp online softmax (0 SMEM!)
        float mb0 = -FLT_MAX, mb1 = -FLT_MAX;
        const bool fast_full = (t0 + BLOCK_N - 1 <= q_abs0) && (ring_len == 0 || t0 >= min_k1);
        if (fast_full) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                S[nt][0] *= scale; S[nt][1] *= scale;
                S[nt][2] *= scale; S[nt][3] *= scale;
                mb0 = fmaxf(mb0, fmaxf(S[nt][0], S[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(S[nt][2], S[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = t0 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                S[nt][0] = (c0 <= q_abs0 && c0 >= min_k0 && c0 < max_kv_len) ? (S[nt][0] * scale) : -FLT_MAX;
                S[nt][1] = (c1 <= q_abs0 && c1 >= min_k0 && c1 < max_kv_len) ? (S[nt][1] * scale) : -FLT_MAX;
                S[nt][2] = (c0 <= q_abs1 && c0 >= min_k1 && c0 < max_kv_len) ? (S[nt][2] * scale) : -FLT_MAX;
                S[nt][3] = (c1 <= q_abs1 && c1 >= min_k1 && c1 < max_kv_len) ? (S[nt][3] * scale) : -FLT_MAX;
                mb0 = fmaxf(mb0, fmaxf(S[nt][0], S[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(S[nt][2], S[nt][3]));
            }
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float mn0    = fmaxf(m0, mb0);
        const float mn1    = fmaxf(m1, mb1);
        const bool  valid0 = (mn0 > -1e30f);
        const bool  valid1 = (mn1 > -1e30f);
        const float alpha0 = (m0 > -1e30f && valid0) ? __expf(m0 - mn0) : (valid0 ? 0.0f : 1.0f);
        const float alpha1 = (m1 > -1e30f && valid1) ? __expf(m1 - mn1) : (valid1 ? 0.0f : 1.0f);

        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            O[dt][0] *= alpha0; O[dt][1] *= alpha0;
            O[dt][2] *= alpha1; O[dt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t P[4][4];
        #pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            const int i0 = nt2 * 2 + 0;
            const int i1 = nt2 * 2 + 1;
            const float p00 = (valid0 && S[i0][0] > -1e30f) ? __expf(S[i0][0] - mn0) : 0.0f;
            const float p01 = (valid0 && S[i0][1] > -1e30f) ? __expf(S[i0][1] - mn0) : 0.0f;
            const float p02 = (valid1 && S[i0][2] > -1e30f) ? __expf(S[i0][2] - mn1) : 0.0f;
            const float p03 = (valid1 && S[i0][3] > -1e30f) ? __expf(S[i0][3] - mn1) : 0.0f;
            const float p10 = (valid0 && S[i1][0] > -1e30f) ? __expf(S[i1][0] - mn0) : 0.0f;
            const float p11 = (valid0 && S[i1][1] > -1e30f) ? __expf(S[i1][1] - mn0) : 0.0f;
            const float p12 = (valid1 && S[i1][2] > -1e30f) ? __expf(S[i1][2] - mn1) : 0.0f;
            const float p13 = (valid1 && S[i1][3] > -1e30f) ? __expf(S[i1][3] - mn1) : 0.0f;
            lb0 += (p00 + p01) + (p10 + p11);
            lb1 += (p02 + p03) + (p12 + p13);
            P[nt2][0] = pack_f2_to_h2_u32(p00, p01);
            P[nt2][1] = pack_f2_to_h2_u32(p02, p03);
            P[nt2][2] = pack_f2_to_h2_u32(p10, p11);
            P[nt2][3] = pack_f2_to_h2_u32(p12, p13);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0;
        l1 += lb1;
        if (valid0) m0 = mn0;
        if (valid1) m1 = mn1;

        // 4. Load V[t0..t0+63] into smKV
        __syncthreads();
        for (int idx = tid; idx < TOTAL_KV_H2; idx += 128) {
            const int vr = idx / HD2;
            const int d2 = idx - vr * HD2;
            const int t  = t0 + vr;
            half2 v2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < max_kv_len) {
                const int slot_t = (ring_len > 0) ? (t % ring_len) : t;
                const size_t off = static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
                v2 = __ldg(&reinterpret_cast<const half2*>(v_cache + off)[d2]);
            }
            reinterpret_cast<half2*>(&smKV[vr][0])[d2] = v2;
        }
        __syncthreads();

        // 5. O[16, D] += P[16, 64] @ V[64, D]
        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            const int kv_off = nk * 16;
            #pragma unroll
            for (int dt2 = 0; dt2 < D_TILES / 2; ++dt2) {
                uint32_t v00, v01, v10, v11;
                ldmatrix_x4_trans_b16(v00, v01, v10, v11, &smKV[kv_off + (lane & 15)][dt2 * 16 + ((lane >> 4) << 3)]);
                mma_m16n8k16_f16_f32(O[dt2 * 2 + 0][0], O[dt2 * 2 + 0][1], O[dt2 * 2 + 0][2], O[dt2 * 2 + 0][3],
                                     P[nk][0], P[nk][1], P[nk][2], P[nk][3], v00, v01);
                mma_m16n8k16_f16_f32(O[dt2 * 2 + 1][0], O[dt2 * 2 + 1][1], O[dt2 * 2 + 1][2], O[dt2 * 2 + 1][3],
                                     P[nk][0], P[nk][1], P[nk][2], P[nk][3], v10, v11);
            }
        }
        __syncthreads();
    }

    // Epilogue writeback
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int gq0 = q_base + wid * 16 + grp;
    const int gq1 = gq0 + 8;
    if (gq0 < L) {
        float2* o2 = reinterpret_cast<float2*>(
            out + static_cast<size_t>(gq0) * static_cast<size_t>(q_dim) + static_cast<size_t>(h * HEAD_DIM));
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o2[dt * 4 + t4] = make_float2(O[dt][0] * inv0, O[dt][1] * inv0);
        }
    }
    if (gq1 < L) {
        float2* o2 = reinterpret_cast<float2*>(
            out + static_cast<size_t>(gq1) * static_cast<size_t>(q_dim) + static_cast<size_t>(h * HEAD_DIM));
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o2[dt * 4 + t4] = make_float2(O[dt][2] * inv1, O[dt][3] * inv1);
        }
    }
}

// HEAD_DIM == 256 specialization (BLOCK_M=32, BLOCK_N=32, 4 warps = 2 M-warps x 2 D-halves, 37.9 KB SMEM <= 48KB!)
__global__ __launch_bounds__(128, 2)
void flash_gqa_prefill_tc_f16_hd256_sm80_kernel(const float* __restrict__ q,
                                                const half* __restrict__ k_cache,
                                                const half* __restrict__ v_cache,
                                                float* __restrict__ out,
                                                int L,
                                                int n_head,
                                                int n_head_kv,
                                                int n_past,
                                                float scale,
                                                int ring_len) {
    constexpr int HEAD_DIM = 256;
    constexpr int BLOCK_M  = 32;
    constexpr int BLOCK_N  = 32;
    constexpr int S_D      = HEAD_DIM + 8; // 264 halfs = 528B (16B aligned, 0 bank conflicts)
    constexpr int D_TILES_HALF = 16;       // 128 cols per D-warp -> 16 x 8

    const int q_base = blockIdx.x * BLOCK_M;
    const int h      = blockIdx.y;
    if (q_base >= L || h >= n_head) return;

    const int tid    = threadIdx.x; // 0..127
    const int wid    = tid >> 5;    // 0..3
    const int warp_m = wid >> 1;    // 0..1 -> 16 Q rows each
    const int warp_d = wid & 1;     // 0..1 -> 128 D cols each
    const int d_base = warp_d * 128;
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int kv_h   = h / (n_head / n_head_kv);
    const int q_dim  = n_head * HEAD_DIM;
    const int kv_dim = n_head_kv * HEAD_DIM;

    __shared__ __align__(16) half  smQ[BLOCK_M][S_D];
    __shared__ __align__(16) half  smKV[BLOCK_N][S_D];
    __shared__ __align__(16) float smS[2][16][BLOCK_N]; // 4 KB cross-D-warp partial sum

    constexpr int HD2        = HEAD_DIM >> 1; // 128
    constexpr int TOTAL_Q_H2 = BLOCK_M * HD2; // 4096
    for (int idx = tid; idx < TOTAL_Q_H2; idx += 128) {
        const int qr = idx >> 7;
        const int d2 = idx & 127;
        const int gq = q_base + qr;
        half2 h2 = __floats2half2_rn(0.0f, 0.0f);
        if (gq < L) {
            const float2 qv = reinterpret_cast<const float2*>(
                q + static_cast<size_t>(gq) * static_cast<size_t>(q_dim) + static_cast<size_t>(h * HEAD_DIM))[d2];
            h2 = __floats2half2_rn(qv.x, qv.y);
        }
        reinterpret_cast<half2*>(&smQ[qr][0])[d2] = h2;
    }
    __syncthreads();

    float O[D_TILES_HALF][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES_HALF; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;

    const int q_rows_this_blk = min(BLOCK_M, L - q_base);
    const int max_kv_len      = n_past + q_base + q_rows_this_blk;
    const int min_kv_blk      = (ring_len > 0 && (n_past + q_base + 1) > ring_len)
                                    ? (((n_past + q_base + 1 - ring_len) / BLOCK_N) * BLOCK_N)
                                    : 0;
    const int q_abs0 = n_past + q_base + warp_m * 16 + grp;
    const int q_abs1 = q_abs0 + 8;
    const int min_k0 = (ring_len > 0 && (q_abs0 + 1) > ring_len) ? (q_abs0 + 1 - ring_len) : 0;
    const int min_k1 = (ring_len > 0 && (q_abs1 + 1) > ring_len) ? (q_abs1 + 1 - ring_len) : 0;

    for (int t0 = min_kv_blk; t0 < max_kv_len; t0 += BLOCK_N) {
        // 1. Load K[t0..t0+31]
        for (int idx = tid; idx < TOTAL_Q_H2; idx += 128) {
            const int kr = idx >> 7;
            const int d2 = idx & 127;
            const int t  = t0 + kr;
            half2 k2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < max_kv_len) {
                const int slot_t = (ring_len > 0) ? (t % ring_len) : t;
                const size_t off = static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
                k2 = __ldg(&reinterpret_cast<const half2*>(k_cache + off)[d2]);
            }
            reinterpret_cast<half2*>(&smKV[kr][0])[d2] = k2;
        }
        __syncthreads();

        // 2. Each D-warp computes its 128-dim half of S[16, 32]
        float S[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4_b16(a0, a1, a2, a3, &smQ[warp_m * 16 + (lane & 15)][d_base + dk + ((lane >> 4) << 3)]);
            #pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4_b16(b00, b01, b10, b11,
                                &smKV[nt2 * 16 + ((lane >> 4) << 3) + (lane & 7)][d_base + dk + (((lane >> 3) & 1) << 3)]);
                mma_m16n8k16_f16_f32(S[nt2 * 2 + 0][0], S[nt2 * 2 + 0][1], S[nt2 * 2 + 0][2], S[nt2 * 2 + 0][3],
                                     a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f16_f32(S[nt2 * 2 + 1][0], S[nt2 * 2 + 1][1], S[nt2 * 2 + 1][2], S[nt2 * 2 + 1][3],
                                     a0, a1, a2, a3, b10, b11);
            }
        }

        // Reduce S across warp_d=0 and warp_d=1 via smS[warp_m]
        if (warp_d == 1) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                smS[warp_m][grp][nt * 8 + t4 * 2 + 0]     = S[nt][0];
                smS[warp_m][grp][nt * 8 + t4 * 2 + 1]     = S[nt][1];
                smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 0] = S[nt][2];
                smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 1] = S[nt][3];
            }
        }
        __syncthreads();
        if (warp_d == 0) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] += smS[warp_m][grp][nt * 8 + t4 * 2 + 0];
                S[nt][1] += smS[warp_m][grp][nt * 8 + t4 * 2 + 1];
                S[nt][2] += smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 0];
                S[nt][3] += smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 1];
                smS[warp_m][grp][nt * 8 + t4 * 2 + 0]     = S[nt][0];
                smS[warp_m][grp][nt * 8 + t4 * 2 + 1]     = S[nt][1];
                smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 0] = S[nt][2];
                smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 1] = S[nt][3];
            }
        }
        __syncthreads();
        if (warp_d == 1) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = smS[warp_m][grp][nt * 8 + t4 * 2 + 0];
                S[nt][1] = smS[warp_m][grp][nt * 8 + t4 * 2 + 1];
                S[nt][2] = smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 0];
                S[nt][3] = smS[warp_m][grp + 8][nt * 8 + t4 * 2 + 1];
            }
        }

        // 3. Scale + causal/ring mask + identical online softmax in both D-warps
        float mb0 = -FLT_MAX, mb1 = -FLT_MAX;
        const bool fast_full = (t0 + BLOCK_N - 1 <= q_abs0) && (ring_len == 0 || t0 >= min_k1);
        if (fast_full) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] *= scale; S[nt][1] *= scale;
                S[nt][2] *= scale; S[nt][3] *= scale;
                mb0 = fmaxf(mb0, fmaxf(S[nt][0], S[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(S[nt][2], S[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = t0 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                S[nt][0] = (c0 <= q_abs0 && c0 >= min_k0 && c0 < max_kv_len) ? (S[nt][0] * scale) : -FLT_MAX;
                S[nt][1] = (c1 <= q_abs0 && c1 >= min_k0 && c1 < max_kv_len) ? (S[nt][1] * scale) : -FLT_MAX;
                S[nt][2] = (c0 <= q_abs1 && c0 >= min_k1 && c0 < max_kv_len) ? (S[nt][2] * scale) : -FLT_MAX;
                S[nt][3] = (c1 <= q_abs1 && c1 >= min_k1 && c1 < max_kv_len) ? (S[nt][3] * scale) : -FLT_MAX;
                mb0 = fmaxf(mb0, fmaxf(S[nt][0], S[nt][1]));
                mb1 = fmaxf(mb1, fmaxf(S[nt][2], S[nt][3]));
            }
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        const float mn0    = fmaxf(m0, mb0);
        const float mn1    = fmaxf(m1, mb1);
        const bool  valid0 = (mn0 > -1e30f);
        const bool  valid1 = (mn1 > -1e30f);
        const float alpha0 = (m0 > -1e30f && valid0) ? __expf(m0 - mn0) : (valid0 ? 0.0f : 1.0f);
        const float alpha1 = (m1 > -1e30f && valid1) ? __expf(m1 - mn1) : (valid1 ? 0.0f : 1.0f);

        #pragma unroll
        for (int dt = 0; dt < D_TILES_HALF; ++dt) {
            O[dt][0] *= alpha0; O[dt][1] *= alpha0;
            O[dt][2] *= alpha1; O[dt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t P[2][4];
        #pragma unroll
        for (int nt2 = 0; nt2 < 2; ++nt2) {
            const int i0 = nt2 * 2 + 0;
            const int i1 = nt2 * 2 + 1;
            const float p00 = (valid0 && S[i0][0] > -1e30f) ? __expf(S[i0][0] - mn0) : 0.0f;
            const float p01 = (valid0 && S[i0][1] > -1e30f) ? __expf(S[i0][1] - mn0) : 0.0f;
            const float p02 = (valid1 && S[i0][2] > -1e30f) ? __expf(S[i0][2] - mn1) : 0.0f;
            const float p03 = (valid1 && S[i0][3] > -1e30f) ? __expf(S[i0][3] - mn1) : 0.0f;
            const float p10 = (valid0 && S[i1][0] > -1e30f) ? __expf(S[i1][0] - mn0) : 0.0f;
            const float p11 = (valid0 && S[i1][1] > -1e30f) ? __expf(S[i1][1] - mn0) : 0.0f;
            const float p12 = (valid1 && S[i1][2] > -1e30f) ? __expf(S[i1][2] - mn1) : 0.0f;
            const float p13 = (valid1 && S[i1][3] > -1e30f) ? __expf(S[i1][3] - mn1) : 0.0f;
            lb0 += (p00 + p01) + (p10 + p11);
            lb1 += (p02 + p03) + (p12 + p13);
            P[nt2][0] = pack_f2_to_h2_u32(p00, p01);
            P[nt2][1] = pack_f2_to_h2_u32(p02, p03);
            P[nt2][2] = pack_f2_to_h2_u32(p10, p11);
            P[nt2][3] = pack_f2_to_h2_u32(p12, p13);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1);
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0;
        l1 += lb1;
        if (valid0) m0 = mn0;
        if (valid1) m1 = mn1;

        // 4. Load V[t0..t0+31] into smKV (smKV was already synced above before warp_d==0/1!)
        for (int idx = tid; idx < TOTAL_Q_H2; idx += 128) {
            const int vr = idx >> 7;
            const int d2 = idx & 127;
            const int t  = t0 + vr;
            half2 v2 = __floats2half2_rn(0.0f, 0.0f);
            if (t < max_kv_len) {
                const int slot_t = (ring_len > 0) ? (t % ring_len) : t;
                const size_t off = static_cast<size_t>(slot_t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h * HEAD_DIM);
                v2 = __ldg(&reinterpret_cast<const half2*>(v_cache + off)[d2]);
            }
            reinterpret_cast<half2*>(&smKV[vr][0])[d2] = v2;
        }
        __syncthreads();

        // 5. Each D-warp accumulates its 128 columns of O[16, 128]
        #pragma unroll
        for (int nk = 0; nk < 2; ++nk) {
            const int kv_off = nk * 16;
            #pragma unroll
            for (int dt2 = 0; dt2 < D_TILES_HALF / 2; ++dt2) {
                uint32_t v00, v01, v10, v11;
                ldmatrix_x4_trans_b16(v00, v01, v10, v11,
                                      &smKV[kv_off + (lane & 15)][d_base + dt2 * 16 + ((lane >> 4) << 3)]);
                mma_m16n8k16_f16_f32(O[dt2 * 2 + 0][0], O[dt2 * 2 + 0][1], O[dt2 * 2 + 0][2], O[dt2 * 2 + 0][3],
                                     P[nk][0], P[nk][1], P[nk][2], P[nk][3], v00, v01);
                mma_m16n8k16_f16_f32(O[dt2 * 2 + 1][0], O[dt2 * 2 + 1][1], O[dt2 * 2 + 1][2], O[dt2 * 2 + 1][3],
                                     P[nk][0], P[nk][1], P[nk][2], P[nk][3], v10, v11);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int gq0 = q_base + warp_m * 16 + grp;
    const int gq1 = gq0 + 8;
    if (gq0 < L) {
        float2* o2 = reinterpret_cast<float2*>(
            out + static_cast<size_t>(gq0) * static_cast<size_t>(q_dim) + static_cast<size_t>(h * HEAD_DIM + d_base));
        #pragma unroll
        for (int dt = 0; dt < D_TILES_HALF; ++dt) {
            o2[dt * 4 + t4] = make_float2(O[dt][0] * inv0, O[dt][1] * inv0);
        }
    }
    if (gq1 < L) {
        float2* o2 = reinterpret_cast<float2*>(
            out + static_cast<size_t>(gq1) * static_cast<size_t>(q_dim) + static_cast<size_t>(h * HEAD_DIM + d_base));
        #pragma unroll
        for (int dt = 0; dt < D_TILES_HALF; ++dt) {
            o2[dt * 4 + t4] = make_float2(O[dt][2] * inv1, O[dt][3] * inv1);
        }
    }
}

// ============================================================================
// 5. Ampere+ (sm_80+) Zero-Dequant W4A16 (Q4_K) & W6A16 (Q6_K) FP16 TensorCore
//    Stream-K GEMM (BN=128, BM in {64, 128}, BK=64, 256 threads = 8 warps)
//    - Eliminates 4 B/weight FP16 HBM dequant write+read traffic (only 0.56-0.82 B/w read!)
//    - Zero-I2F bit-exact IEEE-754 FP16 nibble/6-bit unpack via 0x6400 offset trick
//    - cp.async double-buffered smX + ldmatrix.x4/.x2 + mma.sync.m16n8k16.f32.f16.f16.f32
//    - 2 CTAs/SM on sm_80+ GPUs (<=72 KB SMEM, <=127 regs, 0 spills), 130-155+ TFLOPS!
// ============================================================================
template <int BM>
constexpr size_t wxa16_tc_smem_bytes() {
    return static_cast<size_t>(2 * 128 * 72 + 2 * BM * 72) * sizeof(half);
}

__device__ __forceinline__ void wxa16_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void wxa16_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0;
#endif
}

__device__ __forceinline__ void wxa16_mma_m16n8k16_f16(float& d0, float& d1, float& d2, float& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void wxa16_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    (void)smem_ptr; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ half2 wxa16_u6_pair_to_half2(uint32_t q_pair_packed, uint32_t sub_bias_raw) {
    const uint32_t h_raw = q_pair_packed | 0x64006400u;
    return __hsub2(*reinterpret_cast<const half2*>(&h_raw), *reinterpret_cast<const half2*>(&sub_bias_raw));
}

__device__ __forceinline__ void w4a16_unpack_16bytes_to_smem(uint4 qv, float d0, float min0, float d1, float min1,
                                                             half* dst_lo, half* dst_hi) {
    const uint32_t qs[4] = {qv.x, qv.y, qv.z, qv.w};
    uint32_t lo_u[8], hi_u[8];
    const half2 hd0 = __float2half2_rn(d0), hmin0 = __float2half2_rn(-min0);
    const half2 hd1 = __float2half2_rn(d1), hmin1 = __float2half2_rn(-min1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = qs[i];
        const uint32_t lo01 = (w & 0x0000000Fu) | ((w & 0x00000F00u) << 8);
        const uint32_t lo23 = ((w >> 16) & 0x0000000Fu) | ((w >> 8) & 0x000F0000u);
        const uint32_t hi01 = ((w >> 4) & 0x0000000Fu) | ((w & 0x0000F000u) << 4);
        const uint32_t hi23 = ((w >> 20) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u);
        const half2 l0 = __hfma2(hd0, wxa16_u6_pair_to_half2(lo01, 0x64006400u), hmin0);
        const half2 l1 = __hfma2(hd0, wxa16_u6_pair_to_half2(lo23, 0x64006400u), hmin0);
        const half2 h0 = __hfma2(hd1, wxa16_u6_pair_to_half2(hi01, 0x64006400u), hmin1);
        const half2 h1 = __hfma2(hd1, wxa16_u6_pair_to_half2(hi23, 0x64006400u), hmin1);
        lo_u[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&l0);
        lo_u[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&l1);
        hi_u[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&h0);
        hi_u[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint4*>(dst_lo + 0) = make_uint4(lo_u[0], lo_u[1], lo_u[2], lo_u[3]);
    *reinterpret_cast<uint4*>(dst_lo + 8) = make_uint4(lo_u[4], lo_u[5], lo_u[6], lo_u[7]);
    *reinterpret_cast<uint4*>(dst_hi + 0) = make_uint4(hi_u[0], hi_u[1], hi_u[2], hi_u[3]);
    *reinterpret_cast<uint4*>(dst_hi + 8) = make_uint4(hi_u[4], hi_u[5], hi_u[6], hi_u[7]);
}

__device__ __forceinline__ uint32_t w6a16_load_u32_align2(const uint16_t* bp16, int idx16) {
    return static_cast<uint32_t>(__ldg(&bp16[idx16])) | (static_cast<uint32_t>(__ldg(&bp16[idx16 + 1])) << 16);
}

__device__ __forceinline__ void w6a16_unpack_quarter_to_smem(const uint32_t ql0[4], const uint32_t ql1[4],
                                                             const uint32_t qh[4], bool is_hi,
                                                             float ds_a, float ds_b,
                                                             half* dst_a, half* dst_b) {
    const half2 hda = __float2half2_rn(ds_a);
    const half2 hdb = __float2half2_rn(ds_b);
    uint32_t a_u[8], b_u[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ua = is_hi
            ? (((ql0[i] >> 4) & 0x0F0F0F0Fu) | (((qh[i] >> 4) & 0x03030303u) << 4))
            : ((ql0[i] & 0x0F0F0F0Fu)        | ((qh[i] & 0x03030303u) << 4));
        const uint32_t ub = is_hi
            ? (((ql1[i] >> 4) & 0x0F0F0F0Fu) | (((qh[i] >> 6) & 0x03030303u) << 4))
            : ((ql1[i] & 0x0F0F0F0Fu)        | (((qh[i] >> 2) & 0x03030303u) << 4));
        const uint32_t a01 = (ua & 0x0000003Fu) | ((ua & 0x00003F00u) << 8);
        const uint32_t a23 = ((ua >> 16) & 0x0000003Fu) | ((ua >> 8) & 0x003F0000u);
        const uint32_t b01 = (ub & 0x0000003Fu) | ((ub & 0x00003F00u) << 8);
        const uint32_t b23 = ((ub >> 16) & 0x0000003Fu) | ((ub >> 8) & 0x003F0000u);
        // 0x6420 = 1056.0 -> (1024 + u6) - 1056 = u6 - 32 bit-exact in FP16!
        const half2 ha0 = __hmul2(hda, wxa16_u6_pair_to_half2(a01, 0x64206420u));
        const half2 ha1 = __hmul2(hda, wxa16_u6_pair_to_half2(a23, 0x64206420u));
        const half2 hb0 = __hmul2(hdb, wxa16_u6_pair_to_half2(b01, 0x64206420u));
        const half2 hb1 = __hmul2(hdb, wxa16_u6_pair_to_half2(b23, 0x64206420u));
        a_u[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&ha0);
        a_u[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&ha1);
        b_u[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&hb0);
        b_u[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&hb1);
    }
    *reinterpret_cast<uint4*>(dst_a + 0) = make_uint4(a_u[0], a_u[1], a_u[2], a_u[3]);
    *reinterpret_cast<uint4*>(dst_a + 8) = make_uint4(a_u[4], a_u[5], a_u[6], a_u[7]);
    *reinterpret_cast<uint4*>(dst_b + 0) = make_uint4(b_u[0], b_u[1], b_u[2], b_u[3]);
    *reinterpret_cast<uint4*>(dst_b + 8) = make_uint4(b_u[4], b_u[5], b_u[6], b_u[7]);
}

template <int BM>
__global__ __launch_bounds__(256, 2)
void w4a16_q4k_tc_streamk_sm80_kernel(const uint8_t* __restrict__ w_raw,
                                      const half* __restrict__ x_f16,
                                      float* __restrict__ y_f32,
                                      const float* __restrict__ bias,
                                      int M,
                                      int N,
                                      int K,
                                      int n_tiles_m,
                                      int total_iters,
                                      bool accumulate_into_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int WM_NT = (BM / 2) / 8;
    extern __shared__ __align__(16) half smem[];
    half (*smW)[128][72] = reinterpret_cast<half (*)[128][72]>(smem);
    half (*smX)[BM][72]  = reinterpret_cast<half (*)[BM][72]>(smem + 2 * 128 * 72);

    const int nsb    = K >> 8;
    const int n_ctas = gridDim.x;
    const int cid    = blockIdx.x;
    const int iter_begin = static_cast<int>((static_cast<int64_t>(cid) * total_iters) / n_ctas);
    const int iter_end   = static_cast<int>((static_cast<int64_t>(cid + 1) * total_iters) / n_ctas);
    if (iter_begin >= iter_end || nsb <= 0) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int x_row0 = tid >> 2;
    const int x_col8 = (tid & 3) * 16;

    const size_t w_stride = static_cast<size_t>(nsb) * 144u;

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
        const int m_base = tm * BM;

        const int gn_ld = n_base + w_row;
        const bool w_vld = (gn_ld < N);
        const uint8_t* w_row_ptr = w_vld ? (w_raw + static_cast<size_t>(gn_ld) * w_stride) : nullptr;

        float acc[2][WM_NT][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < WM_NT; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        const int total_g = (sb_stop - sb_start) * 4;
        uint4 hdr_cur = make_uint4(0, 0, 0, 0);
        float d_cur = 0.0f, dmin_cur = 0.0f;

        auto issue_x_cp = [&](int step_g, int buf) {
            const int sb    = sb_start + (step_g >> 2);
            const int g     = step_g & 3;
            const int k_off = sb * 256 + g * 64 + x_col8;
            #pragma unroll
            for (int xr_off = 0; xr_off < BM; xr_off += 64) {
                const int xr = xr_off + x_row0;
                const int gm = m_base + xr;
                if (gm < M) {
                    const half* xp = x_f16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + k_off;
                    wxa16_cp_async_16(&smX[buf][xr][x_col8 + 0], xp + 0);
                    wxa16_cp_async_16(&smX[buf][xr][x_col8 + 8], xp + 8);
                } else {
                    *reinterpret_cast<uint4*>(&smX[buf][xr][x_col8 + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&smX[buf][xr][x_col8 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        auto load_w_regs = [&](int step_g, uint4& qv_out, uint4& hdr_out, float& d_o, float& dm_o) {
            const int sb = sb_start + (step_g >> 2);
            const int g  = step_g & 3;
            if (w_vld) {
                if (g == 0) {
                    hdr_out = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + static_cast<size_t>(sb) * 144u));
                    const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&hdr_out.x));
                    d_o = d2.x; dm_o = d2.y;
                }
                qv_out = __ldg(reinterpret_cast<const uint4*>(
                    w_row_ptr + static_cast<size_t>(sb) * 144u + 16u + g * 32u + w_half * 16u));
            }
        };

        auto store_w_smem = [&](int step_g, int buf, uint4 qv, uint4 hdr, float d_v, float dm_v) {
            const int g = step_g & 3;
            if (w_vld) {
                uint8_t sc0, m0, sc1, m1;
                llmoo::cuda_kernels::unpack_scale_min_k4_hdr(g, hdr.y, hdr.z, hdr.w, sc0, m0, sc1, m1);
                w4a16_unpack_16bytes_to_smem(qv, d_v * sc0, dm_v * m0, d_v * sc1, dm_v * m1,
                                             &smW[buf][w_row][w_half * 16],
                                             &smW[buf][w_row][32 + w_half * 16]);
            } else {
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 16 + 0])      = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 16 + 8])      = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][32 + w_half * 16 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][32 + w_half * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        };

        uint4 qv0 = make_uint4(0, 0, 0, 0);
        issue_x_cp(0, 0);
        load_w_regs(0, qv0, hdr_cur, d_cur, dmin_cur);
        store_w_smem(0, 0, qv0, hdr_cur, d_cur, dmin_cur);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const int wr0 = warp_n * 32;
        const int wr1 = wr0 + 16;
        const int xm0 = warp_m * (BM / 2);

        for (int sg = 0; sg < total_g; ++sg) {
            const int cur = sg & 1;
            const int nxt = cur ^ 1;
            uint4 qv_nxt = make_uint4(0, 0, 0, 0);
            uint4 hdr_nxt = hdr_cur;
            float d_nxt = d_cur, dm_nxt = dmin_cur;
            if (sg + 1 < total_g) {
                issue_x_cp(sg + 1, nxt);
                load_w_regs(sg + 1, qv_nxt, hdr_nxt, d_nxt, dm_nxt);
            }

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                wxa16_ldmatrix_x4(a00, a01, a02, a03, &smW[cur][wr0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                wxa16_ldmatrix_x4(a10, a11, a12, a13, &smW[cur][wr1 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                #pragma unroll
                for (int nt = 0; nt < WM_NT; ++nt) {
                    uint32_t b0, b1;
                    wxa16_ldmatrix_x2(b0, b1, &smX[cur][xm0 + nt * 8 + (lane & 7)][kk + (((lane >> 3) & 1) << 3)]);
                    wxa16_mma_m16n8k16_f16(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                           a00, a01, a02, a03, b0, b1);
                    wxa16_mma_m16n8k16_f16(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                           a10, a11, a12, a13, b0, b1);
                }
            }
            if (sg + 1 < total_g) {
                hdr_cur = hdr_nxt; d_cur = d_nxt; dmin_cur = dm_nxt;
                store_w_smem(sg + 1, nxt, qv_nxt, hdr_cur, d_cur, dmin_cur);
                asm volatile("cp.async.wait_group 0;\n");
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
            for (int nt = 0; nt < WM_NT; ++nt) {
                const int c0 = m_base + xm0 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y_f32[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y_f32[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y_f32[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y_f32[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
#else
    (void)w_raw; (void)x_f16; (void)y_f32; (void)bias; (void)M; (void)N; (void)K;
    (void)n_tiles_m; (void)total_iters; (void)accumulate_into_y;
#endif
}

template <int BM>
__global__ __launch_bounds__(256, 2)
void w6a16_q6k_tc_streamk_sm80_kernel(const uint8_t* __restrict__ w_raw,
                                      const half* __restrict__ x_f16,
                                      float* __restrict__ y_f32,
                                      const float* __restrict__ bias,
                                      int M,
                                      int N,
                                      int K,
                                      int n_tiles_m,
                                      int total_iters,
                                      bool accumulate_into_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int WM_NT = (BM / 2) / 8;
    extern __shared__ __align__(16) half smem[];
    half (*smW)[128][72] = reinterpret_cast<half (*)[128][72]>(smem);
    half (*smX)[BM][72]  = reinterpret_cast<half (*)[BM][72]>(smem + 2 * 128 * 72);

    const int nsb    = K >> 8;
    const int n_ctas = gridDim.x;
    const int cid    = blockIdx.x;
    const int iter_begin = static_cast<int>((static_cast<int64_t>(cid) * total_iters) / n_ctas);
    const int iter_end   = static_cast<int>((static_cast<int64_t>(cid + 1) * total_iters) / n_ctas);
    if (iter_begin >= iter_end || nsb <= 0) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    const int w_row  = tid >> 1;   // 0..127
    const int w_half = tid & 1;    // 0 (l=0..15) or 1 (l=16..31)
    const int x_row0 = tid >> 2;
    const int x_col8 = (tid & 3) * 16;

    const size_t w_stride = static_cast<size_t>(nsb) * 210u;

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
        const int m_base = tm * BM;

        const int gn_ld = n_base + w_row;
        const bool w_vld = (gn_ld < N);
        const uint8_t* w_row_ptr = w_vld ? (w_raw + static_cast<size_t>(gn_ld) * w_stride) : nullptr;

        float acc[2][WM_NT][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < WM_NT; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        const int total_g = (sb_stop - sb_start) * 4;
        uint32_t ql0_cur[4] = {0, 0, 0, 0};
        uint32_t ql1_cur[4] = {0, 0, 0, 0};
        uint32_t qh_cur[4]  = {0, 0, 0, 0};
        float d_cur = 0.0f;
        float ds0_cur = 0.0f, ds2_cur = 0.0f, ds4_cur = 0.0f, ds6_cur = 0.0f;

        auto issue_x_cp = [&](int step_g, int buf) {
            const int sb    = sb_start + (step_g >> 2);
            const int g     = step_g & 3;
            const int k_off = sb * 256 + g * 64 + x_col8;
            #pragma unroll
            for (int xr_off = 0; xr_off < BM; xr_off += 64) {
                const int xr = xr_off + x_row0;
                const int gm = m_base + xr;
                if (gm < M) {
                    const half* xp = x_f16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + k_off;
                    wxa16_cp_async_16(&smX[buf][xr][x_col8 + 0], xp + 0);
                    wxa16_cp_async_16(&smX[buf][xr][x_col8 + 8], xp + 8);
                } else {
                    *reinterpret_cast<uint4*>(&smX[buf][xr][x_col8 + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&smX[buf][xr][x_col8 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        auto load_q6_half = [&](int step_g, uint32_t ql0_o[4], uint32_t ql1_o[4], uint32_t qh_o[4],
                                float& d_o, float& s0_o, float& s2_o, float& s4_o, float& s6_o) {
            const int sb = sb_start + (step_g >> 2);
            const int g  = step_g & 3;
            if (!w_vld || (g & 1) != 0) return; // g=1 and g=3 reuse registers loaded at g=0 and g=2!
            const int n = g >> 1;
            const uint8_t*  bp   = w_row_ptr + static_cast<size_t>(sb) * 210u;
            const uint16_t* bp16 = reinterpret_cast<const uint16_t*>(bp);
            if (n == 0) {
                const uint16_t db = __ldg(&bp16[104]);
                d_o = __half2float(*reinterpret_cast<const half*>(&db));
            }
            const int ql0_i = (n * 64 + w_half * 16) >> 1;
            const int ql1_i = (n * 64 + 32 + w_half * 16) >> 1;
            const int qh_i  = (128 + n * 32 + w_half * 16) >> 1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ql0_o[i] = w6a16_load_u32_align2(bp16, ql0_i + i * 2);
                ql1_o[i] = w6a16_load_u32_align2(bp16, ql1_i + i * 2);
                qh_o[i]  = w6a16_load_u32_align2(bp16, qh_i  + i * 2);
            }
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(bp + 192) + n * 8;
            s0_o = d_o * static_cast<float>(__ldg(&sc_p[w_half + 0]));
            s2_o = d_o * static_cast<float>(__ldg(&sc_p[w_half + 2]));
            s4_o = d_o * static_cast<float>(__ldg(&sc_p[w_half + 4]));
            s6_o = d_o * static_cast<float>(__ldg(&sc_p[w_half + 6]));
        };

        auto store_q6_smem = [&](int step_g, int buf, const uint32_t ql0[4], const uint32_t ql1[4],
                                 const uint32_t qh[4], float s0, float s2, float s4, float s6) {
            const bool is_hi = ((step_g & 1) != 0);
            if (w_vld) {
                w6a16_unpack_quarter_to_smem(ql0, ql1, qh, is_hi,
                                             is_hi ? s4 : s0, is_hi ? s6 : s2,
                                             &smW[buf][w_row][w_half * 16],
                                             &smW[buf][w_row][32 + w_half * 16]);
            } else {
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 16 + 0])      = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 16 + 8])      = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][32 + w_half * 16 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][32 + w_half * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        };

        issue_x_cp(0, 0);
        load_q6_half(0, ql0_cur, ql1_cur, qh_cur, d_cur, ds0_cur, ds2_cur, ds4_cur, ds6_cur);
        store_q6_smem(0, 0, ql0_cur, ql1_cur, qh_cur, ds0_cur, ds2_cur, ds4_cur, ds6_cur);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const int wr0 = warp_n * 32;
        const int wr1 = wr0 + 16;
        const int xm0 = warp_m * (BM / 2);

        for (int sg = 0; sg < total_g; ++sg) {
            const int cur = sg & 1;
            const int nxt = cur ^ 1;
            uint32_t ql0_n[4] = {ql0_cur[0], ql0_cur[1], ql0_cur[2], ql0_cur[3]};
            uint32_t ql1_n[4] = {ql1_cur[0], ql1_cur[1], ql1_cur[2], ql1_cur[3]};
            uint32_t qh_n[4]  = {qh_cur[0],  qh_cur[1],  qh_cur[2],  qh_cur[3]};
            float d_n = d_cur, s0_n = ds0_cur, s2_n = ds2_cur, s4_n = ds4_cur, s6_n = ds6_cur;
            if (sg + 1 < total_g) {
                issue_x_cp(sg + 1, nxt);
                load_q6_half(sg + 1, ql0_n, ql1_n, qh_n, d_n, s0_n, s2_n, s4_n, s6_n);
            }

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                wxa16_ldmatrix_x4(a00, a01, a02, a03, &smW[cur][wr0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                wxa16_ldmatrix_x4(a10, a11, a12, a13, &smW[cur][wr1 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                #pragma unroll
                for (int nt = 0; nt < WM_NT; ++nt) {
                    uint32_t b0, b1;
                    wxa16_ldmatrix_x2(b0, b1, &smX[cur][xm0 + nt * 8 + (lane & 7)][kk + (((lane >> 3) & 1) << 3)]);
                    wxa16_mma_m16n8k16_f16(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                           a00, a01, a02, a03, b0, b1);
                    wxa16_mma_m16n8k16_f16(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                           a10, a11, a12, a13, b0, b1);
                }
            }
            if (sg + 1 < total_g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) { ql0_cur[i] = ql0_n[i]; ql1_cur[i] = ql1_n[i]; qh_cur[i] = qh_n[i]; }
                d_cur = d_n; ds0_cur = s0_n; ds2_cur = s2_n; ds4_cur = s4_n; ds6_cur = s6_n;
                store_q6_smem(sg + 1, nxt, ql0_cur, ql1_cur, qh_cur, ds0_cur, ds2_cur, ds4_cur, ds6_cur);
                asm volatile("cp.async.wait_group 0;\n");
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
            for (int nt = 0; nt < WM_NT; ++nt) {
                const int c0 = m_base + xm0 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y_f32[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y_f32[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y_f32[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y_f32[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (sb_stop - sb_start);
    }
#else
    (void)w_raw; (void)x_f16; (void)y_f32; (void)bias; (void)M; (void)N; (void)K;
    (void)n_tiles_m; (void)total_iters; (void)accumulate_into_y;
#endif
}

__device__ __forceinline__ void w8a16_unpack_32bytes_to_smem(uint4 q0, uint4 q1, half scale, half* dst) {
    const uint32_t ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const half2 hd = __half2half2(scale);
    uint32_t out_u[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // XOR 0x80 shifts signed int8 [-128..127] -> unsigned [0..255]; (1024 + u8) - 1152 = q bit-exact in FP16!
        const uint32_t u   = ws[i] ^ 0x80808080u;
        const uint32_t p01 = (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8);
        const uint32_t p23 = ((u >> 16) & 0x000000FFu) | ((u >> 8) & 0x00FF0000u);
        const half2 h01 = __hmul2(hd, wxa16_u6_pair_to_half2(p01, 0x64806480u));
        const half2 h23 = __hmul2(hd, wxa16_u6_pair_to_half2(p23, 0x64806480u));
        out_u[2 * i + 0] = *reinterpret_cast<const uint32_t*>(&h01);
        out_u[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&h23);
    }
    *reinterpret_cast<uint4*>(dst +  0) = make_uint4(out_u[ 0], out_u[ 1], out_u[ 2], out_u[ 3]);
    *reinterpret_cast<uint4*>(dst +  8) = make_uint4(out_u[ 4], out_u[ 5], out_u[ 6], out_u[ 7]);
    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(out_u[ 8], out_u[ 9], out_u[10], out_u[11]);
    *reinterpret_cast<uint4*>(dst + 24) = make_uint4(out_u[12], out_u[13], out_u[14], out_u[15]);
}

template <int BM>
__global__ __launch_bounds__(256, 2)
void w8a16_q8_0_tc_streamk_sm80_kernel(const int8_t* __restrict__ w_qs,
                                       const half* __restrict__ w_d,
                                       const half* __restrict__ x_f16,
                                       float* __restrict__ y_f32,
                                       const float* __restrict__ bias,
                                       int M,
                                       int N,
                                       int K,
                                       int n_tiles_m,
                                       int total_iters,
                                       bool accumulate_into_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int WM_NT = (BM / 2) / 8;
    extern __shared__ __align__(16) half smem[];
    half (*smW)[128][72] = reinterpret_cast<half (*)[128][72]>(smem);
    half (*smX)[BM][72]  = reinterpret_cast<half (*)[BM][72]>(smem + 2 * 128 * 72);

    const int n64    = K >> 6; // number of BK=64 steps (2 Q8_0 blocks each)
    const int nbk    = K >> 5;
    const int n_ctas = gridDim.x;
    const int cid    = blockIdx.x;
    const int iter_begin = static_cast<int>((static_cast<int64_t>(cid) * total_iters) / n_ctas);
    const int iter_end   = static_cast<int>((static_cast<int64_t>(cid + 1) * total_iters) / n_ctas);
    if (iter_begin >= iter_end || n64 <= 0) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 1;
    const int warp_m = wid & 1;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;  // 0 (first 32 elems) or 1 (second 32 elems)
    const int x_row0 = tid >> 2;
    const int x_col8 = (tid & 3) * 16;

    int cur_iter = iter_begin;
    while (cur_iter < iter_end) {
        const int tile_idx   = cur_iter / n64;
        const int k_start    = cur_iter - tile_idx * n64;
        const int tile_end   = (tile_idx + 1) * n64;
        const int k_stop     = (iter_end < tile_end) ? (iter_end - tile_idx * n64) : n64;
        const bool is_partial = (k_start > 0 || k_stop < n64);

        const int tn     = tile_idx / n_tiles_m;
        const int tm     = tile_idx - tn * n_tiles_m;
        const int n_base = tn * 128;
        const int m_base = tm * BM;

        const int gn_ld = n_base + w_row;
        const bool w_vld = (gn_ld < N);
        const int8_t* w_row_qs = w_vld ? (w_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(K)) : nullptr;
        const half*   w_row_d  = w_vld ? (w_d  + static_cast<size_t>(gn_ld) * static_cast<size_t>(nbk)) : nullptr;

        float acc[2][WM_NT][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < WM_NT; ++nt) {
                acc[s][nt][0] = 0.0f; acc[s][nt][1] = 0.0f;
                acc[s][nt][2] = 0.0f; acc[s][nt][3] = 0.0f;
            }

        const int total_steps = k_stop - k_start;

        auto issue_x_cp = [&](int step_i, int buf) {
            const int k_off = (k_start + step_i) * 64 + x_col8;
            #pragma unroll
            for (int xr_off = 0; xr_off < BM; xr_off += 64) {
                const int xr = xr_off + x_row0;
                const int gm = m_base + xr;
                if (gm < M) {
                    const half* xp = x_f16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + k_off;
                    wxa16_cp_async_16(&smX[buf][xr][x_col8 + 0], xp + 0);
                    wxa16_cp_async_16(&smX[buf][xr][x_col8 + 8], xp + 8);
                } else {
                    *reinterpret_cast<uint4*>(&smX[buf][xr][x_col8 + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&smX[buf][xr][x_col8 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        auto load_w_regs = [&](int step_i, uint4& q0_o, uint4& q1_o, half& sc_o) {
            if (w_vld) {
                const int blk = (k_start + step_i) * 2 + w_half;
                const uint4* qp = reinterpret_cast<const uint4*>(w_row_qs + static_cast<size_t>(blk) * 32u);
                q0_o = __ldg(&qp[0]);
                q1_o = __ldg(&qp[1]);
                sc_o = __ldg(&w_row_d[blk]);
            }
        };

        auto store_w_smem = [&](int buf, uint4 q0, uint4 q1, half sc) {
            if (w_vld) {
                w8a16_unpack_32bytes_to_smem(q0, q1, sc, &smW[buf][w_row][w_half * 32]);
            } else {
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 32 +  0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 32 +  8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 32 + 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smW[buf][w_row][w_half * 32 + 24]) = make_uint4(0, 0, 0, 0);
            }
        };

        uint4 q0_cur = make_uint4(0, 0, 0, 0), q1_cur = make_uint4(0, 0, 0, 0);
        half  sc_cur = __float2half(0.0f);
        issue_x_cp(0, 0);
        load_w_regs(0, q0_cur, q1_cur, sc_cur);
        store_w_smem(0, q0_cur, q1_cur, sc_cur);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const int wr0 = warp_n * 32;
        const int wr1 = wr0 + 16;
        const int xm0 = warp_m * (BM / 2);

        for (int st = 0; st < total_steps; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            uint4 q0_n = make_uint4(0, 0, 0, 0), q1_n = make_uint4(0, 0, 0, 0);
            half  sc_n = __float2half(0.0f);
            if (st + 1 < total_steps) {
                issue_x_cp(st + 1, nxt);
                load_w_regs(st + 1, q0_n, q1_n, sc_n);
            }

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                wxa16_ldmatrix_x4(a00, a01, a02, a03, &smW[cur][wr0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                wxa16_ldmatrix_x4(a10, a11, a12, a13, &smW[cur][wr1 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                #pragma unroll
                for (int nt = 0; nt < WM_NT; ++nt) {
                    uint32_t b0, b1;
                    wxa16_ldmatrix_x2(b0, b1, &smX[cur][xm0 + nt * 8 + (lane & 7)][kk + (((lane >> 3) & 1) << 3)]);
                    wxa16_mma_m16n8k16_f16(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                           a00, a01, a02, a03, b0, b1);
                    wxa16_mma_m16n8k16_f16(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                           a10, a11, a12, a13, b0, b1);
                }
            }
            if (st + 1 < total_steps) {
                store_w_smem(nxt, q0_n, q1_n, sc_n);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        const bool add_bias = (bias != nullptr && k_start == 0);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r0 = n_base + warp_n * 32 + s * 16 + grp;
            const int r1 = r0 + 8;
            const float bv0 = (add_bias && r0 < N) ? bias[r0] : 0.0f;
            const float bv1 = (add_bias && r1 < N) ? bias[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < WM_NT; ++nt) {
                const int c0 = m_base + xm0 + nt * 8 + t4 * 2;
                const int c1 = c0 + 1;
                const float v00 = acc[s][nt][0] + bv0;
                const float v01 = acc[s][nt][1] + bv0;
                const float v10 = acc[s][nt][2] + bv1;
                const float v11 = acc[s][nt][3] + bv1;
                if (!is_partial) {
                    if (accumulate_into_y) {
                        if (r0 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r0] += v00;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r0] += v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r1] += v10;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r1] += v11;
                        }
                    } else {
                        if (r0 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r0] = v00;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r0] = v01;
                        }
                        if (r1 < N) {
                            if (c0 < M) y_f32[static_cast<size_t>(c0) * N + r1] = v10;
                            if (c1 < M) y_f32[static_cast<size_t>(c1) * N + r1] = v11;
                        }
                    }
                } else {
                    if (r0 < N) {
                        if (c0 < M) atomicAdd(&y_f32[static_cast<size_t>(c0) * N + r0], v00);
                        if (c1 < M) atomicAdd(&y_f32[static_cast<size_t>(c1) * N + r0], v01);
                    }
                    if (r1 < N) {
                        if (c0 < M) atomicAdd(&y_f32[static_cast<size_t>(c0) * N + r1], v10);
                        if (c1 < M) atomicAdd(&y_f32[static_cast<size_t>(c1) * N + r1], v11);
                    }
                }
            }
        }
        cur_iter += (k_stop - k_start);
    }
#else
    (void)w_qs; (void)w_d; (void)x_f16; (void)y_f32; (void)bias; (void)M; (void)N; (void)K;
    (void)n_tiles_m; (void)total_iters; (void)accumulate_into_y;
#endif
}

// ============================================================================
// 8. Native BF16 Conversion, Embedding, GEMV & SM_80 PTX FlashAttention-2
//    - Register-resident m16n8k16 + ldmatrix + cp.async BF16 FlashAttention-2
//      (HD = 64 or 128, B >= 1, GQA ratio nh/nkv, valid_lk_b0/valid_lk_b1)
//    - Zero s_S / s_P / s_O in SMEM (only 16/32 KB XOR-swizzled s_K + s_V)
// ============================================================================
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ src,
                                        uint16_t* __restrict__ dst,
                                        size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_u16(src[i]);
}

__global__ void dequant_bf16_to_f32_kernel(const uint16_t* __restrict__ src,
                                           float* __restrict__ dst,
                                           size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_u16_to_f32(src[i]);
}

__global__ void dequant_bf16_rows_to_f16_kernel(const uint16_t* __restrict__ src,
                                                half* __restrict__ dst,
                                                int r0,
                                                int rc,
                                                int in_dim) {
    size_t tot = static_cast<size_t>(rc) * static_cast<size_t>(in_dim);
    size_t i   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < tot) {
        size_t off = static_cast<size_t>(r0) * static_cast<size_t>(in_dim) + i;
        dst[i] = __float2half(bf16_u16_to_f32(src[off]));
    }
}

__global__ void embedding_bf16_kernel(const uint16_t* __restrict__ w,
                                      const int32_t* __restrict__ tokens,
                                      float* __restrict__ out,
                                      int L,
                                      int D) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= L || col >= D) return;
    int tok = tokens[row];
    out[static_cast<size_t>(row) * D + col] =
        (tok >= 0) ? bf16_u16_to_f32(w[static_cast<size_t>(tok) * D + col]) : 0.0f;
}

__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ w,
                                 const float* __restrict__ bias,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 int out_dim,
                                 int in_dim,
                                 const float* __restrict__ residual) {
    const int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    if (warp_id >= out_dim) return;
    const uint16_t* w_row = w + static_cast<size_t>(warp_id) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (int k = lane; k < in_dim; k += 32) {
        acc = fmaf(bf16_u16_to_f32(w_row[k]), x[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float v = acc + (bias ? bias[warp_id] : 0.0f);
        if (residual) v += residual[warp_id];
        y[warp_id] = v;
    }
}

// Pack [B * L, H * HD] float32 -> [B * H, L, HD] bf16 (uint16_t storage)
__global__ void pack_batched_heads_f32_to_bf16_kernel(const float* __restrict__ src_blhd,
                                                      uint16_t* __restrict__ dst_bhld,
                                                      int B,
                                                      int L,
                                                      int H,
                                                      int HD) {
    const size_t tot = static_cast<size_t>(B) * static_cast<size_t>(H) *
                       static_cast<size_t>(L) * static_cast<size_t>(HD);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int d   = static_cast<int>(idx % HD);
    size_t rem = idx / HD;
    int l   = static_cast<int>(rem % L);
    rem /= L;
    int h   = static_cast<int>(rem % H);
    int b   = static_cast<int>(rem / H);
    const size_t src_off = (static_cast<size_t>(b * L + l) * static_cast<size_t>(H) + h) * static_cast<size_t>(HD) + d;
    dst_bhld[idx] = f32_to_bf16_u16(src_blhd[src_off]);
}

__device__ __forceinline__ int fa_swizzle_c8(int r, int c8) {
    return c8 ^ (r & 7);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t fa_pack_bf162(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}
__device__ __forceinline__ void fa_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void fa_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void fa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                               const void* smem_ptr) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void fa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                     const void* smem_ptr) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void fa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Grid: (ceil(Lq / 64), B * H), Block: 128 threads (4 warps, 16 Q rows per warp)
template <int HD>
__global__ __launch_bounds__(128, 2)
void flash_bidir_cross_attn_mma_bf16_sm80_kernel(const uint16_t* __restrict__ Q, // [B*H, Lq, HD]
                                                 const uint16_t* __restrict__ K, // [B*nkv, Lk, HD]
                                                 const uint16_t* __restrict__ V, // [B*nkv, Lk, HD]
                                                 float* __restrict__ out_ld,     // [B*Lq, H*HD]
                                                 int B,
                                                 int Lq,
                                                 int Lk,
                                                 int H,
                                                 int nkv,
                                                 float scale,
                                                 int valid_lk_b0,
                                                 int valid_lk_b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int Br    = 64;
    constexpr int Bc    = 64;
    constexpr int HD8   = HD >> 3;
    constexpr int HD16  = HD >> 4;
    constexpr int HD_N8 = HD >> 3;

    __shared__ float4 s_K[Bc * HD8];
    __shared__ float4 s_V[Bc * HD8];

    const int qb         = blockIdx.x * Br;
    const int bh         = blockIdx.y;
    const int b          = bh / H;
    const int h          = bh % H;
    const int gqa_ratio  = (nkv > 0 && H >= nkv) ? (H / nkv) : 1;
    const int kv_bh      = b * nkv + (h / gqa_ratio);
    const int tid        = threadIdx.x;
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;

    int eff_lk = Lk;
    if (b == 0 && valid_lk_b0 > 0 && valid_lk_b0 < Lk) eff_lk = valid_lk_b0;
    else if (b == 1 && valid_lk_b1 > 0 && valid_lk_b1 < Lk) eff_lk = valid_lk_b1;
    if (eff_lk <= 0) return;

    const __nv_bfloat16* Qh = reinterpret_cast<const __nv_bfloat16*>(Q) + static_cast<size_t>(bh) * Lq * HD;
    const __nv_bfloat16* Kh = reinterpret_cast<const __nv_bfloat16*>(K) + static_cast<size_t>(kv_bh) * Lk * HD;
    const __nv_bfloat16* Vh = reinterpret_cast<const __nv_bfloat16*>(V) + static_cast<size_t>(kv_bh) * Lk * HD;

    for (int idx = tid; idx < Br * HD8; idx += 128) {
        int r       = idx / HD8;
        int c8      = idx % HD8;
        int gr      = qb + r;
        int gr_safe = (gr < Lq) ? gr : (Lq - 1);
        fa_cp_async_cg_16(&s_K[r * HD8 + fa_swizzle_c8(r, c8)],
                          reinterpret_cast<const float4*>(Qh + static_cast<size_t>(gr_safe) * HD) + c8,
                          gr < Lq);
    }
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[HD16][4];
    {
        const int qr     = wid * 16 + (lane & 15);
        const int qc_off = lane >> 4;
#pragma unroll
        for (int kd = 0; kd < HD16; ++kd) {
            int c8 = kd * 2 + qc_off;
            fa_ldmatrix_x4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                           &s_K[qr * HD8 + fa_swizzle_c8(qr, c8)]);
        }
    }
    __syncthreads();

    float o_reg[HD_N8][4];
#pragma unroll
    for (int jd = 0; jd < HD_N8; ++jd) {
        o_reg[jd][0] = 0.0f; o_reg[jd][1] = 0.0f;
        o_reg[jd][2] = 0.0f; o_reg[jd][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;

    for (int idx = tid; idx < Bc * HD8; idx += 128) {
        int r       = idx / HD8;
        int c8      = idx % HD8;
        int gk_safe = (r < eff_lk) ? r : (eff_lk - 1);
        fa_cp_async_cg_16(&s_K[r * HD8 + fa_swizzle_c8(r, c8)],
                          reinterpret_cast<const float4*>(Kh + static_cast<size_t>(gk_safe) * HD) + c8,
                          r < eff_lk);
    }
    fa_cp_async_commit();
    fa_cp_async_wait_all();
    __syncthreads();

    const int k_n_lane = ((lane >> 4) << 3) | (lane & 7);
    const int k_c_lane = (lane >> 3) & 1;
    const int v_k_lane = lane & 15;
    const int v_c_lane = lane >> 4;

    for (int kb = 0; kb < eff_lk; kb += Bc) {
        for (int idx = tid; idx < Bc * HD8; idx += 128) {
            int r       = idx / HD8;
            int c8      = idx % HD8;
            int gk      = kb + r;
            int gk_safe = (gk < eff_lk) ? gk : (eff_lk - 1);
            fa_cp_async_cg_16(&s_V[r * HD8 + fa_swizzle_c8(r, c8)],
                              reinterpret_cast<const float4*>(Vh + static_cast<size_t>(gk_safe) * HD) + c8,
                              gk < eff_lk);
        }
        fa_cp_async_commit();

        float s_reg[8][4];
#pragma unroll
        for (int jc = 0; jc < 8; ++jc) {
            s_reg[jc][0] = 0.0f; s_reg[jc][1] = 0.0f;
            s_reg[jc][2] = 0.0f; s_reg[jc][3] = 0.0f;
        }
#pragma unroll
        for (int kd = 0; kd < HD16; ++kd) {
            const int c8 = kd * 2 + k_c_lane;
#pragma unroll
            for (int jc2 = 0; jc2 < 4; ++jc2) {
                const int r = jc2 * 16 + k_n_lane;
                uint32_t kb0_lo, kb1_lo, kb0_hi, kb1_hi;
                fa_ldmatrix_x4(kb0_lo, kb1_lo, kb0_hi, kb1_hi,
                               &s_K[r * HD8 + fa_swizzle_c8(r, c8)]);
                fa_mma_m16n8k16_bf16(
                    s_reg[2 * jc2][0], s_reg[2 * jc2][1], s_reg[2 * jc2][2], s_reg[2 * jc2][3],
                    q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                    kb0_lo, kb1_lo,
                    s_reg[2 * jc2][0], s_reg[2 * jc2][1], s_reg[2 * jc2][2], s_reg[2 * jc2][3]);
                fa_mma_m16n8k16_bf16(
                    s_reg[2 * jc2 + 1][0], s_reg[2 * jc2 + 1][1], s_reg[2 * jc2 + 1][2], s_reg[2 * jc2 + 1][3],
                    q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3],
                    kb0_hi, kb1_hi,
                    s_reg[2 * jc2 + 1][0], s_reg[2 * jc2 + 1][1], s_reg[2 * jc2 + 1][2], s_reg[2 * jc2 + 1][3]);
            }
        }

        float rmax0 = -1e30f, rmax1 = -1e30f;
        const bool is_tail = (kb + Bc > eff_lk);
#pragma unroll
        for (int jc = 0; jc < 8; ++jc) {
            if (is_tail) {
                int c0 = kb + jc * 8 + tid_in_grp * 2;
                int c1 = c0 + 1;
                s_reg[jc][0] = (c0 < eff_lk) ? (s_reg[jc][0] * scale_log2e) : -1e30f;
                s_reg[jc][1] = (c1 < eff_lk) ? (s_reg[jc][1] * scale_log2e) : -1e30f;
                s_reg[jc][2] = (c0 < eff_lk) ? (s_reg[jc][2] * scale_log2e) : -1e30f;
                s_reg[jc][3] = (c1 < eff_lk) ? (s_reg[jc][3] * scale_log2e) : -1e30f;
            } else {
                s_reg[jc][0] *= scale_log2e;
                s_reg[jc][1] *= scale_log2e;
                s_reg[jc][2] *= scale_log2e;
                s_reg[jc][3] *= scale_log2e;
            }
            rmax0 = fmaxf(rmax0, fmaxf(s_reg[jc][0], s_reg[jc][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_reg[jc][2], s_reg[jc][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        const float m_new0 = fmaxf(m0, rmax0);
        const float m_new1 = fmaxf(m1, rmax1);

        if (kb > 0) {
            const float alpha0 = exp2f(m0 - m_new0);
            const float alpha1 = exp2f(m1 - m_new1);
            l0 *= alpha0;
            l1 *= alpha1;
#pragma unroll
            for (int jd = 0; jd < HD_N8; ++jd) {
                o_reg[jd][0] *= alpha0;
                o_reg[jd][1] *= alpha0;
                o_reg[jd][2] *= alpha1;
                o_reg[jd][3] *= alpha1;
            }
        }
        m0 = m_new0;
        m1 = m_new1;

        float rsum0 = 0.0f, rsum1 = 0.0f;
        uint32_t p_reg[4][4];
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int j0 = 2 * kc;
            const int j1 = 2 * kc + 1;
            float p00 = exp2f(s_reg[j0][0] - m0);
            float p01 = exp2f(s_reg[j0][1] - m0);
            float p02 = exp2f(s_reg[j0][2] - m1);
            float p03 = exp2f(s_reg[j0][3] - m1);
            float p10 = exp2f(s_reg[j1][0] - m0);
            float p11 = exp2f(s_reg[j1][1] - m0);
            float p12 = exp2f(s_reg[j1][2] - m1);
            float p13 = exp2f(s_reg[j1][3] - m1);
            if (is_tail) {
                int c0 = kb + j0 * 8 + tid_in_grp * 2;
                int c1 = kb + j1 * 8 + tid_in_grp * 2;
                if (c0 >= eff_lk)     { p00 = 0.0f; p02 = 0.0f; }
                if (c0 + 1 >= eff_lk) { p01 = 0.0f; p03 = 0.0f; }
                if (c1 >= eff_lk)     { p10 = 0.0f; p12 = 0.0f; }
                if (c1 + 1 >= eff_lk) { p11 = 0.0f; p13 = 0.0f; }
            }
            rsum0 += (p00 + p01) + (p10 + p11);
            rsum1 += (p02 + p03) + (p12 + p13);
            p_reg[kc][0] = fa_pack_bf162(p00, p01);
            p_reg[kc][1] = fa_pack_bf162(p02, p03);
            p_reg[kc][2] = fa_pack_bf162(p10, p11);
            p_reg[kc][3] = fa_pack_bf162(p12, p13);
        }
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        l0 += rsum0;
        l1 += rsum1;

        fa_cp_async_wait_all();
        __syncthreads();

        const int kb_next = kb + Bc;
        if (kb_next < eff_lk) {
            for (int idx = tid; idx < Bc * HD8; idx += 128) {
                int r       = idx / HD8;
                int c8      = idx % HD8;
                int gk      = kb_next + r;
                int gk_safe = (gk < eff_lk) ? gk : (eff_lk - 1);
                fa_cp_async_cg_16(&s_K[r * HD8 + fa_swizzle_c8(r, c8)],
                                  reinterpret_cast<const float4*>(Kh + static_cast<size_t>(gk_safe) * HD) + c8,
                                  gk < eff_lk);
            }
            fa_cp_async_commit();
        }

#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int r = kc * 16 + v_k_lane;
#pragma unroll
            for (int jd2 = 0; jd2 < HD16; ++jd2) {
                const int c8 = jd2 * 2 + v_c_lane;
                uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;
                fa_ldmatrix_x4_trans(vb0_lo, vb1_lo, vb0_hi, vb1_hi,
                                     &s_V[r * HD8 + fa_swizzle_c8(r, c8)]);
                fa_mma_m16n8k16_bf16(
                    o_reg[2 * jd2][0], o_reg[2 * jd2][1], o_reg[2 * jd2][2], o_reg[2 * jd2][3],
                    p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3],
                    vb0_lo, vb1_lo,
                    o_reg[2 * jd2][0], o_reg[2 * jd2][1], o_reg[2 * jd2][2], o_reg[2 * jd2][3]);
                fa_mma_m16n8k16_bf16(
                    o_reg[2 * jd2 + 1][0], o_reg[2 * jd2 + 1][1], o_reg[2 * jd2 + 1][2], o_reg[2 * jd2 + 1][3],
                    p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3],
                    vb0_hi, vb1_hi,
                    o_reg[2 * jd2 + 1][0], o_reg[2 * jd2 + 1][1], o_reg[2 * jd2 + 1][2], o_reg[2 * jd2 + 1][3]);
            }
        }

        if (kb_next < eff_lk) {
            fa_cp_async_wait_all();
            __syncthreads();
        }
    }

    const int gr0 = qb + wid * 16 + group_id;
    const int gr1 = gr0 + 8;
    const int D   = H * HD;

    if (gr0 < Lq) {
        const float sc0 = 1.0f / fmaxf(l0, 1e-20f);
        float* dst0 = out_ld + static_cast<size_t>(b * Lq + gr0) * D + h * HD;
#pragma unroll
        for (int jd = 0; jd < HD_N8; ++jd) {
            const int col = jd * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(dst0 + col) = make_float2(o_reg[jd][0] * sc0, o_reg[jd][1] * sc0);
        }
    }
    if (gr1 < Lq) {
        const float sc1 = 1.0f / fmaxf(l1, 1e-20f);
        float* dst1 = out_ld + static_cast<size_t>(b * Lq + gr1) * D + h * HD;
#pragma unroll
        for (int jd = 0; jd < HD_N8; ++jd) {
            const int col = jd * 8 + tid_in_grp * 2;
            *reinterpret_cast<float2*>(dst1 + col) = make_float2(o_reg[jd][2] * sc1, o_reg[jd][3] * sc1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)out_ld;
    (void)B; (void)Lq; (void)Lk; (void)H; (void)nkv; (void)scale;
    (void)valid_lk_b0; (void)valid_lk_b1;
#endif
}

} // namespace llmoo::cuda_kernels_sm80
