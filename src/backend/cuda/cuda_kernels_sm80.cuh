// FILE_PATH: src/backend/cuda/cuda_kernels_sm80.cuh
#pragma once

#include "cuda_kernels.cuh"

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
    int in_dim) {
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
            float* y_row0 = y + static_cast<size_t>(gn0) * static_cast<size_t>(out_dim);
            if (v0) y_row0[gm0] = acc[nt][0] + bv0;
            if (v8) y_row0[gm8] = acc[nt][2] + bv8;
        }
        if (gn1 < L) {
            float* y_row1 = y + static_cast<size_t>(gn1) * static_cast<size_t>(out_dim);
            if (v0) y_row1[gm0] = acc[nt][1] + bv0;
            if (v8) y_row1[gm8] = acc[nt][3] + bv8;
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
    int in_dim) {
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
            float* y_row0 = y + static_cast<size_t>(gn0) * static_cast<size_t>(out_dim);
            if (v0) y_row0[gm0] = acc[nt][0] + bv0;
            if (v8) y_row0[gm8] = acc[nt][2] + bv8;
        }
        if (gn1 < L) {
            float* y_row1 = y + static_cast<size_t>(gn1) * static_cast<size_t>(out_dim);
            if (v0) y_row1[gm0] = acc[nt][1] + bv0;
            if (v8) y_row1[gm8] = acc[nt][3] + bv8;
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
                                         int in_dim) {
    gemm_q8_0_q8_1_tc_64x64_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 64, L, out_dim, in_dim);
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
                                         int in_dim) {
    gemm_q8_0_q8_1_tc_64x32_tile_device(
        w_qs, w_d, bias, x_qs, x_d, y,
        blockIdx.x * 64, blockIdx.y * 32, L, out_dim, in_dim);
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

} // namespace llmoo::cuda_kernels_sm80
