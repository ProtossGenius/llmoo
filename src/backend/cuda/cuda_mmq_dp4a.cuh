// FILE_PATH: src/backend/cuda/cuda_mmq_dp4a.cuh
// Universal Self-Contained Shared-Memory __dp4a Quantized Matrix-Matrix Multiply (MMQ)
// Compatible with C++17/C++20, CUDA 12/13, and sm_61 / sm_75 / sm_80 / sm_89 / sm_90 / sm_120.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace llmoo::cuda_mmq {

// ============================================================================
// Low-level Device Helpers (sm_61+ __dp4a, safe aligned loads, SWAR bit-unpacking)
// ============================================================================
__device__ __forceinline__ int mmq_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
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

__device__ __forceinline__ float mmq_warp_allreduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int mmq_warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint16_t mmq_ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t mmq_ld_u32_from_u16(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float mmq_ld_half_f32(const uint8_t* p) {
    const uint16_t bits = mmq_ld_u16(p);
    return __half2float(*reinterpret_cast<const half*>(&bits));
}

__device__ __forceinline__ void mmq_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

// Subtract constant byte bias from 4 packed unsigned bytes (safe against inter-byte borrow):
// Input bytes in [0..15] with bias=8 -> signed int8 in [-8..7]
// Input bytes in [0..63] with bias=32 -> signed int8 in [-32..31]
__device__ __forceinline__ int32_t mmq_sub_u8x4_to_s8x4(uint32_t u, uint32_t bias_splat) {
    return static_cast<int32_t>(((u | 0x80808080u) - bias_splat) ^ 0x80808080u);
}

// Spread 4 high bits (m in 0..15) into 4 signed-extension masks (0xF0 if bit==0, 0x00 if bit==1)
// and combine with 4-bit low nibbles lo4 -> exact signed int8 in [-16..15] for Q5_0.
__device__ __forceinline__ int32_t mmq_unpack_q5_0_s8x4(uint32_t lo4, uint32_t m4) {
    const uint32_t inv_m    = (~m4) & 0x0Fu;
    const uint32_t bit4_neg = (inv_m * 0x02040810u) & 0x10101010u; // 0x10 where high bit == 0
    const uint32_t sign_ext = bit4_neg * 0x0Fu;                    // 0xF0 where high bit == 0, else 0x00
    return static_cast<int32_t>(lo4 | sign_ext);
}

// ============================================================================
// 1. Batch Activation Quantization: F32 [M, K] -> Q8_1 (q [M,K], d [M,K/32], s [M,K/32])
//    - 4 warps / block (128 threads); 1 warp = 1 block of 32 floats (128B coalesced load)
//    - Quantizes X ONCE per input slot for reuse across Q/K/V, Gate/Up, and all N tiles.
// ============================================================================
__global__ void quantize_f32_to_q8_1_batch_kernel(const float* __restrict__ x,
                                                  int8_t* __restrict__ q_out,
                                                  half* __restrict__ d_out,
                                                  half* __restrict__ s_out,
                                                  int total_blocks) {
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const size_t idx  = (static_cast<size_t>(blk) << 5) + static_cast<size_t>(lane);
    const float  v    = x[idx];
    const float  amax = mmq_warp_allreduce_max(fabsf(v));
    const float  d    = amax * (1.0f / 127.0f);
    const float  id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int          qi   = __float2int_rn(v * id);
    qi                = max(-127, min(127, qi));
    q_out[idx]        = static_cast<int8_t>(qi);

    if (s_out) {
        const int sumi = mmq_warp_reduce_sum_i32(qi);
        if (lane == 0) {
            d_out[blk] = __float2half(d);
            s_out[blk] = __float2half(static_cast<float>(sumi) * d);
        }
    } else if (lane == 0) {
        d_out[blk] = __float2half(d);
    }
}

inline void launch_quantize_f32_to_q8_1_batch(const float* x,
                                              int8_t*      q_out,
                                              half*        d_out,
                                              half*        s_out,
                                              int          M,
                                              int          K,
                                              cudaStream_t stream = nullptr) {
    if (!x || !q_out || !d_out || M <= 0 || K <= 0 || (K & 31) != 0) return;
    const int total_blocks = M * (K >> 5);
    const int grid         = (total_blocks + 3) >> 2;
    quantize_f32_to_q8_1_batch_kernel<<<grid, 128, 0, stream>>>(x, q_out, d_out, s_out, total_blocks);
}

// ============================================================================
// 2. Universal Hardware-Parameterized Roofline Cost-Model Selector
//    Returns true when zero-dequant __dp4a MMQ beats FP16-dequant + cublasGemmEx:
//    - On !has_fp16_tensor_core (e.g. sm_61 Pascal GTX 1060): ALWAYS true for M > 1!
//    - On sm_75+ (T4/L4/A100/H100): true for small/medium M below TC dequant-amortization crossover.
// ============================================================================
inline bool should_use_mmq_prefill(int    cc_major,
                                   int    cc_minor,
                                   size_t l2_bytes,
                                   int    M,
                                   int    N,
                                   int    K,
                                   int    bits_per_weight) noexcept {
    if (M <= 1 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    const bool has_dp4a = (cc_major > 6) || (cc_major == 6 && cc_minor >= 1);
    if (!has_dp4a) return false;

    const bool has_fp16_tc = (cc_major >= 7);
    if (!has_fp16_tc) return true; // sm_61 Pascal: NO FP16 TC, __dp4a MMQ always wins!

    // sm_75+ with FP16 TensorCore: compare zero-dequant MMQ against L2-tiled FP16 dequant + TC GEMM.
    const int    bpw          = (bits_per_weight > 0) ? bits_per_weight : 4;
    const int    base_cross   = (cc_major == 7) ? 48 : 24;
    const int    scaled_cross = (bpw <= 5) ? base_cross
                              : (bpw <= 6) ? ((base_cross * 3) / 4)
                                           : (base_cross / 2);
    const size_t fp16_w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * 2u;
    const size_t l2_budget    = (l2_bytes > 0) ? ((l2_bytes * 55u) / 100u) : (2u * 1024u * 1024u);
    const int    m_limit      = (fp16_w_bytes > l2_budget) ? ((scaled_cross * 4) / 3) : scaled_cross;
    return M <= m_limit;
}

// ============================================================================
// Common Epilogue Helper: write RN(N) x RM(M) tile to Y[M, N] (+ bias + residual)
// ============================================================================
template <int RN, int RM>
__device__ __forceinline__ void mmq_store_epilogue(float* __restrict__ y,
                                                   const float* __restrict__ bias,
                                                   const float* __restrict__ residual,
                                                   const float acc[RN][RM],
                                                   int n_base,
                                                   int m_base,
                                                   int r0,
                                                   int c0,
                                                   int M,
                                                   int N) {
    const int  gn0    = n_base + r0;
    const bool align4 = ((N & 3) == 0) && ((gn0 & 3) == 0);

    #pragma unroll
    for (int g = 0; g < RN; g += 4) {
        const int  gng   = gn0 + g;
        const bool full4 = align4 && (gng + 3 < N);
        float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (bias && full4) {
            bv = *reinterpret_cast<const float4*>(bias + gng);
        }
        #pragma unroll
        for (int b = 0; b < RM; ++b) {
            const int gm = m_base + c0 + b;
            if (gm >= M) continue;
            const size_t row_off = static_cast<size_t>(gm) * static_cast<size_t>(N);
            float*       y_row   = y + row_off;
            if (full4) {
                float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (residual) {
                    rv = *reinterpret_cast<const float4*>(residual + row_off + gng);
                }
                *reinterpret_cast<float4*>(y_row + gng) = make_float4(
                    acc[g + 0][b] + bv.x + rv.x,
                    acc[g + 1][b] + bv.y + rv.y,
                    acc[g + 2][b] + bv.z + rv.z,
                    acc[g + 3][b] + bv.w + rv.w);
            } else {
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const int gn = gng + a;
                    if (gn < N) {
                        float v = acc[g + a][b];
                        if (bias)     v += bias[gn];
                        if (residual) v += residual[row_off + gn];
                        y_row[gn] = v;
                    }
                }
            }
        }
    }
}

// Common 4x4 __dp4a block-32 compute (<= 64 regs -> 4 blocks/SM = 1024 threads/SM!)
__device__ __forceinline__ void mmq_dot_block32_4x4(const int32_t (*smW)[68],
                                                    const int32_t (*smX)[68],
                                                    const float* smWd,
                                                    const float* smXd,
                                                    const float* smWm,
                                                    const float* smXs,
                                                    int kb,
                                                    int r0,
                                                    int c0,
                                                    float acc[4][4]) {
    int dot[4][4] = {};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
        const int4 xv = *reinterpret_cast<const int4*>(&smX[kb + k][c0]);
        dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
        dot[0][2] = mmq_dp4a(wa.x, xv.z, dot[0][2]); dot[0][3] = mmq_dp4a(wa.x, xv.w, dot[0][3]);

        dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
        dot[1][2] = mmq_dp4a(wa.y, xv.z, dot[1][2]); dot[1][3] = mmq_dp4a(wa.y, xv.w, dot[1][3]);

        dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
        dot[2][2] = mmq_dp4a(wa.z, xv.z, dot[2][2]); dot[2][3] = mmq_dp4a(wa.z, xv.w, dot[2][3]);

        dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
        dot[3][2] = mmq_dp4a(wa.w, xv.z, dot[3][2]); dot[3][3] = mmq_dp4a(wa.w, xv.w, dot[3][3]);
    }
    const float4 wdv = *reinterpret_cast<const float4*>(&smWd[r0]);
    const float4 xdv = *reinterpret_cast<const float4*>(&smXd[c0]);
    const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
    const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
    if (smWm && smXs) {
        const float4 wmv = *reinterpret_cast<const float4*>(&smWm[r0]);
        const float4 xsv = *reinterpret_cast<const float4*>(&smXs[c0]);
        const float  wm[4] = {wmv.x, wmv.y, wmv.z, wmv.w};
        const float  xs[4] = {xsv.x, xsv.y, xsv.z, xsv.w};
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(wm[a], xs[b], fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]));
    } else {
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]);
    }
}

// Common 8x4 __dp4a block-32 compute (32 dp4a / 3 LDS.128, 2 blocks/SM)
__device__ __forceinline__ void mmq_dot_block32_8x4(const int32_t (*smW)[132],
                                                    const int32_t (*smX)[68],
                                                    const float* smWd,
                                                    const float* smXd,
                                                    const float* smWm,
                                                    const float* smXs,
                                                    int kb,
                                                    int r0,
                                                    int c0,
                                                    float acc[8][4]) {
    int dot[8][4] = {};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
        const int4 wb = *reinterpret_cast<const int4*>(&smW[kb + k][r0 + 4]);
        const int4 xv = *reinterpret_cast<const int4*>(&smX[kb + k][c0]);

        dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
        dot[0][2] = mmq_dp4a(wa.x, xv.z, dot[0][2]); dot[0][3] = mmq_dp4a(wa.x, xv.w, dot[0][3]);
        dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
        dot[1][2] = mmq_dp4a(wa.y, xv.z, dot[1][2]); dot[1][3] = mmq_dp4a(wa.y, xv.w, dot[1][3]);
        dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
        dot[2][2] = mmq_dp4a(wa.z, xv.z, dot[2][2]); dot[2][3] = mmq_dp4a(wa.z, xv.w, dot[2][3]);
        dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
        dot[3][2] = mmq_dp4a(wa.w, xv.z, dot[3][2]); dot[3][3] = mmq_dp4a(wa.w, xv.w, dot[3][3]);

        dot[4][0] = mmq_dp4a(wb.x, xv.x, dot[4][0]); dot[4][1] = mmq_dp4a(wb.x, xv.y, dot[4][1]);
        dot[4][2] = mmq_dp4a(wb.x, xv.z, dot[4][2]); dot[4][3] = mmq_dp4a(wb.x, xv.w, dot[4][3]);
        dot[5][0] = mmq_dp4a(wb.y, xv.x, dot[5][0]); dot[5][1] = mmq_dp4a(wb.y, xv.y, dot[5][1]);
        dot[5][2] = mmq_dp4a(wb.y, xv.z, dot[5][2]); dot[5][3] = mmq_dp4a(wb.y, xv.w, dot[5][3]);
        dot[6][0] = mmq_dp4a(wb.z, xv.x, dot[6][0]); dot[6][1] = mmq_dp4a(wb.z, xv.y, dot[6][1]);
        dot[6][2] = mmq_dp4a(wb.z, xv.z, dot[6][2]); dot[6][3] = mmq_dp4a(wb.z, xv.w, dot[6][3]);
        dot[7][0] = mmq_dp4a(wb.w, xv.x, dot[7][0]); dot[7][1] = mmq_dp4a(wb.w, xv.y, dot[7][1]);
        dot[7][2] = mmq_dp4a(wb.w, xv.z, dot[7][2]); dot[7][3] = mmq_dp4a(wb.w, xv.w, dot[7][3]);
    }
    const float4 wda = *reinterpret_cast<const float4*>(&smWd[r0]);
    const float4 wdb = *reinterpret_cast<const float4*>(&smWd[r0 + 4]);
    const float4 xdv = *reinterpret_cast<const float4*>(&smXd[c0]);
    const float  wd[8] = {wda.x, wda.y, wda.z, wda.w, wdb.x, wdb.y, wdb.z, wdb.w};
    const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
    if (smWm && smXs) {
        const float4 wma = *reinterpret_cast<const float4*>(&smWm[r0]);
        const float4 wmb = *reinterpret_cast<const float4*>(&smWm[r0 + 4]);
        const float4 xsv = *reinterpret_cast<const float4*>(&smXs[c0]);
        const float  wm[8] = {wma.x, wma.y, wma.z, wma.w, wmb.x, wmb.y, wmb.z, wmb.w};
        const float  xs[4] = {xsv.x, xsv.y, xsv.z, xsv.w};
        #pragma unroll
        for (int a = 0; a < 8; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(wm[a], xs[b], fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]));
    } else {
        #pragma unroll
        for (int a = 0; a < 8; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[a][b] = fmaf(static_cast<float>(dot[a][b]), wd[a] * xd[b], acc[a][b]);
    }
}

// ============================================================================
// 3. Q8_0 (SoA) x Q8_1 Software-Pipelined Double-Buffered 64x64x32 __dp4a MMQ
//    - 64 regs, 9.7 KB smem, 4 blocks/SM (50% occupancy), 1 __syncthreads() per 32 K-elems
// ============================================================================
__global__ __launch_bounds__(256, 4)
void mmq_q8_0_q8_1_64x64_kernel(const int8_t* __restrict__ w_qs,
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
    const int ty       = tid >> 4;
    const int tx       = tid & 15;
    const int r0       = ty * 4;
    const int c0       = tx * 4;
    const int n_blocks = K >> 5;
    if (n_blocks <= 0) return;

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

    const bool  is_w   = (tid < 128);
    const int   ltid   = tid & 127;
    const int   lrow   = ltid >> 1;
    const int   lhalf  = ltid & 1;
    const int   kb     = lhalf << 2;
    const int   grow   = (is_w ? n_base : m_base) + lrow;
    const bool  v_ld   = is_w ? (grow < N) : (grow < M);
    const int4* base4  = v_ld ? reinterpret_cast<const int4*>((is_w ? w_qs : x_q) + static_cast<size_t>(grow) * static_cast<size_t>(K)) : nullptr;
    const bool  do_sc  = (ltid < 64);
    const int   gsc    = (is_w ? n_base : m_base) + ltid;
    const bool  v_sc   = do_sc && (is_w ? (gsc < N) : (gsc < M));
    const half* sc_ptr = v_sc ? ((is_w ? w_d : x_d) + static_cast<size_t>(gsc) * static_cast<size_t>(n_blocks)) : nullptr;

    {
        const int4  q4 = v_ld ? __ldg(&base4[lhalf]) : make_int4(0, 0, 0, 0);
        const float sc = v_sc ? __half2float(__ldg(&sc_ptr[0])) : 0.0f;
        if (is_w) {
            smW[0][kb + 0][lrow] = q4.x; smW[0][kb + 1][lrow] = q4.y;
            smW[0][kb + 2][lrow] = q4.z; smW[0][kb + 3][lrow] = q4.w;
            if (do_sc) smWd[0][ltid] = sc;
        } else {
            smX[0][kb + 0][lrow] = q4.x; smX[0][kb + 1][lrow] = q4.y;
            smX[0][kb + 2][lrow] = q4.z; smX[0][kb + 3][lrow] = q4.w;
            if (do_sc) smXd[0][ltid] = sc;
        }
    }
    __syncthreads();

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        int4  next_q4 = make_int4(0, 0, 0, 0);
        float next_sc = 0.0f;
        if (nblk < n_blocks) {
            if (v_ld) next_q4 = __ldg(&base4[(nblk << 1) + lhalf]);
            if (v_sc) next_sc = __half2float(__ldg(&sc_ptr[nblk]));
        }

        mmq_dot_block32_4x4(smW[cur], smX[cur], smWd[cur], smXd[cur], nullptr, nullptr, 0, r0, c0, acc);

        if (nblk < n_blocks) {
            if (is_w) {
                smW[nxt][kb + 0][lrow] = next_q4.x; smW[nxt][kb + 1][lrow] = next_q4.y;
                smW[nxt][kb + 2][lrow] = next_q4.z; smW[nxt][kb + 3][lrow] = next_q4.w;
                if (do_sc) smWd[nxt][ltid] = next_sc;
            } else {
                smX[nxt][kb + 0][lrow] = next_q4.x; smX[nxt][kb + 1][lrow] = next_q4.y;
                smX[nxt][kb + 2][lrow] = next_q4.z; smX[nxt][kb + 3][lrow] = next_q4.w;
                if (do_sc) smXd[nxt][ltid] = next_sc;
            }
            __syncthreads();
        }
    }

    mmq_store_epilogue<4, 4>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

__global__ __launch_bounds__(128, 6)
void mmq_q8_0_q8_1_64x16_kernel(const int8_t* __restrict__ w_qs,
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
    const int m_base   = blockIdx.y * 16;
    const int tid      = threadIdx.x;
    const int ty       = tid >> 3;
    const int tx       = tid & 7;
    const int r0       = ty * 4;
    const int c0       = tx * 2;
    const int n_blocks = K >> 5;
    if (n_blocks <= 0) return;

    __shared__ __align__(16) int32_t smW[2][8][68];
    __shared__ __align__(16) int32_t smX[2][8][20];
    __shared__ __align__(16) float   smWd[2][64];
    __shared__ __align__(16) float   smXd[2][16];

    float acc[4][2];
    #pragma unroll
    for (int a = 0; a < 4; ++a) { acc[a][0] = 0.0f; acc[a][1] = 0.0f; }

    const int   w_row  = tid >> 1;
    const int   w_half = tid & 1;
    const int   w_kb   = w_half << 2;
    const int   gn_ld  = n_base + w_row;
    const bool  vw_ld  = (gn_ld < N);
    const int4* w_q4   = vw_ld ? reinterpret_cast<const int4*>(w_qs + static_cast<size_t>(gn_ld) * static_cast<size_t>(K)) : nullptr;
    const bool  vw_sc  = (tid < 64) && (n_base + tid < N);
    const half* wd_ptr = vw_sc ? (w_d + static_cast<size_t>(n_base + tid) * static_cast<size_t>(n_blocks)) : nullptr;

    const bool  do_x   = (tid < 32);
    const int   x_row  = tid >> 1;
    const int   x_half = tid & 1;
    const int   x_kb   = x_half << 2;
    const int   gm_ld  = m_base + x_row;
    const bool  vx_ld  = do_x && (gm_ld < M);
    const int4* x_q4   = vx_ld ? reinterpret_cast<const int4*>(x_q + static_cast<size_t>(gm_ld) * static_cast<size_t>(K)) : nullptr;
    const bool  vx_sc  = (tid < 16) && (m_base + tid < M);
    const half* xd_ptr = vx_sc ? (x_d + static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_blocks)) : nullptr;

    {
        const int4 wv = vw_ld ? __ldg(&w_q4[w_half]) : make_int4(0, 0, 0, 0);
        smW[0][w_kb + 0][w_row] = wv.x; smW[0][w_kb + 1][w_row] = wv.y;
        smW[0][w_kb + 2][w_row] = wv.z; smW[0][w_kb + 3][w_row] = wv.w;
        if (tid < 64) smWd[0][tid] = vw_sc ? __half2float(__ldg(&wd_ptr[0])) : 0.0f;
        if (do_x) {
            const int4 xv = vx_ld ? __ldg(&x_q4[x_half]) : make_int4(0, 0, 0, 0);
            smX[0][x_kb + 0][x_row] = xv.x; smX[0][x_kb + 1][x_row] = xv.y;
            smX[0][x_kb + 2][x_row] = xv.z; smX[0][x_kb + 3][x_row] = xv.w;
        }
        if (tid < 16) smXd[0][tid] = vx_sc ? __half2float(__ldg(&xd_ptr[0])) : 0.0f;
    }
    __syncthreads();

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int cur  = blk & 1;
        const int nxt  = cur ^ 1;
        const int nblk = blk + 1;

        int4  nw = make_int4(0, 0, 0, 0), nx = make_int4(0, 0, 0, 0);
        float nwd = 0.0f, nxd = 0.0f;
        if (nblk < n_blocks) {
            if (vw_ld) nw  = __ldg(&w_q4[(nblk << 1) + w_half]);
            if (vw_sc) nwd = __half2float(__ldg(&wd_ptr[nblk]));
            if (vx_ld) nx  = __ldg(&x_q4[(nblk << 1) + x_half]);
            if (vx_sc) nxd = __half2float(__ldg(&xd_ptr[nblk]));
        }

        int dot[4][2] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int4 wa = *reinterpret_cast<const int4*>(&smW[cur][k][r0]);
            const int2 xv = *reinterpret_cast<const int2*>(&smX[cur][k][c0]);
            dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
            dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
            dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
            dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
        }
        const float4 wdv = *reinterpret_cast<const float4*>(&smWd[cur][r0]);
        const float2 xdv = *reinterpret_cast<const float2*>(&smXd[cur][c0]);
        const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            acc[a][0] = fmaf(static_cast<float>(dot[a][0]), wd[a] * xdv.x, acc[a][0]);
            acc[a][1] = fmaf(static_cast<float>(dot[a][1]), wd[a] * xdv.y, acc[a][1]);
        }

        if (nblk < n_blocks) {
            smW[nxt][w_kb + 0][w_row] = nw.x; smW[nxt][w_kb + 1][w_row] = nw.y;
            smW[nxt][w_kb + 2][w_row] = nw.z; smW[nxt][w_kb + 3][w_row] = nw.w;
            if (tid < 64) smWd[nxt][tid] = nwd;
            if (do_x) {
                smX[nxt][x_kb + 0][x_row] = nx.x; smX[nxt][x_kb + 1][x_row] = nx.y;
                smX[nxt][x_kb + 2][x_row] = nx.z; smX[nxt][x_kb + 3][x_row] = nx.w;
            }
            if (tid < 16) smXd[nxt][tid] = nxd;
            __syncthreads();
        }
    }

    mmq_store_epilogue<4, 2>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

inline void mmq_q8_0_q8_1_launch(const int8_t* w_qs,
                                 const half*   w_d,
                                 const int8_t* x_q,
                                 const half*   x_d,
                                 float*        y,
                                 int           M,
                                 int           N,
                                 int           K,
                                 cudaStream_t  stream   = nullptr,
                                 const float*  bias     = nullptr,
                                 const float*  residual = nullptr) {
    if (!w_qs || !w_d || !x_q || !x_d || !y || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        mmq_q8_0_q8_1_64x16_kernel<<<grid, 128, 0, stream>>>(w_qs, w_d, x_q, x_d, y, bias, residual, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        mmq_q8_0_q8_1_64x64_kernel<<<grid, 256, 0, stream>>>(w_qs, w_d, x_q, x_d, y, bias, residual, M, N, K);
    }
}

// ============================================================================
// 4. Q4_0 (18B/32) x Q8_1 High-Occupancy 64x64x64 __dp4a MMQ (63 regs, 0 spills, 4 blocks/SM!)
//    - 1 thread unpacks 1 full 32-elem Q4_0 block (no redundant scale loads), aligned uint32 fast path!
// ============================================================================
template <int TILE_M, int THREADS>
__global__ __launch_bounds__(THREADS, (TILE_M == 64 ? 4 : 6))
void mmq_q4_0_q8_1_kernel(const uint8_t* __restrict__ w_raw,
                          const int8_t* __restrict__ x_q,
                          const half* __restrict__ x_d,
                          float* __restrict__ y,
                          const float* __restrict__ bias,
                          const float* __restrict__ residual,
                          int M,
                          int N,
                          int K) {
    constexpr int BM_TH   = (TILE_M == 64) ? 4 : 2;
    constexpr int SM_X_LD = (TILE_M == 64) ? 68 : 20;

    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * TILE_M;
    const int tid      = threadIdx.x;
    const int ty       = (TILE_M == 64) ? (tid >> 4) : (tid >> 3);
    const int tx       = (TILE_M == 64) ? (tid & 15) : (tid & 7);
    const int r0       = ty * 4;
    const int c0       = tx * BM_TH;
    const int n_blocks = K >> 5;
    if (n_blocks <= 0) return;

    __shared__ __align__(16) int32_t smW[16][68];
    __shared__ __align__(16) int32_t smX[16][SM_X_LD];
    __shared__ __align__(16) float   smWd[2][64];
    __shared__ __align__(16) float   smXd[2][TILE_M];

    float acc[4][BM_TH];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < BM_TH; ++b)
            acc[a][b] = 0.0f;

    const size_t w_row_stride = static_cast<size_t>(n_blocks) * 18u;
    const bool   aligned32    = ((n_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_raw) & 3u) == 0u);

    for (int blk0 = 0; blk0 < n_blocks; blk0 += 2) {
        if (tid < 128) {
            // Warp-uniform boff (warps 0-1 load boff=0, warps 2-3 load boff=1) -> zero branch divergence!
            const int boff = tid >> 6;
            const int lrow = tid & 63;
            const int blk  = blk0 + boff;
            const int gn   = n_base + lrow;
            const int kb   = boff << 3;
            if (gn < N && blk < n_blocks) {
                const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_row_stride + static_cast<size_t>(blk) * 18u;
                uint32_t raw[4];
                if (aligned32 && boff == 0) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp);
                    const uint32_t w0 = __ldg(&p32[0]);
                    const uint32_t w1 = __ldg(&p32[1]);
                    const uint32_t w2 = __ldg(&p32[2]);
                    const uint32_t w3 = __ldg(&p32[3]);
                    const uint32_t w4 = __ldg(&p32[4]);
                    const uint16_t dh = static_cast<uint16_t>(w0 & 0xFFFFu);
                    smWd[0][lrow] = __half2float(*reinterpret_cast<const half*>(&dh));
                    raw[0] = __funnelshift_r(w0, w1, 16);
                    raw[1] = __funnelshift_r(w1, w2, 16);
                    raw[2] = __funnelshift_r(w2, w3, 16);
                    raw[3] = __funnelshift_r(w3, w4, 16);
                } else if (aligned32) {
                    smWd[1][lrow] = mmq_ld_half_f32(bp);
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp + 2);
                    raw[0] = __ldg(&p32[0]);
                    raw[1] = __ldg(&p32[1]);
                    raw[2] = __ldg(&p32[2]);
                    raw[3] = __ldg(&p32[3]);
                } else {
                    smWd[boff][lrow] = mmq_ld_half_f32(bp);
                    const uint8_t* qs = bp + 2;
                    raw[0] = mmq_ld_u32_from_u16(qs + 0);
                    raw[1] = mmq_ld_u32_from_u16(qs + 4);
                    raw[2] = mmq_ld_u32_from_u16(qs + 8);
                    raw[3] = mmq_ld_u32_from_u16(qs + 12);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    smW[kb + j][lrow]     = mmq_sub_u8x4_to_s8x4(raw[j] & 0x0F0F0F0Fu, 0x08080808u);
                    smW[kb + j + 4][lrow] = mmq_sub_u8x4_to_s8x4((raw[j] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                }
            } else {
                smWd[boff][lrow] = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) smW[kb + j][lrow] = 0;
            }
        }

        if constexpr (TILE_M == 64) {
            if (tid >= 128) {
                const int ltid = tid - 128;
                const int lrow = ltid >> 1;
                const int boff = ltid & 1;
                const int blk  = blk0 + boff;
                const int gm   = m_base + lrow;
                const int kb   = boff << 3;
                if (gm < M && blk < n_blocks) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[kb + 0][lrow] = v0.x; smX[kb + 1][lrow] = v0.y; smX[kb + 2][lrow] = v0.z; smX[kb + 3][lrow] = v0.w;
                    smX[kb + 4][lrow] = v1.x; smX[kb + 5][lrow] = v1.y; smX[kb + 6][lrow] = v1.z; smX[kb + 7][lrow] = v1.w;
                    smXd[boff][lrow]  = __half2float(__ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]));
                } else {
                    smXd[boff][lrow] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[kb + j][lrow] = 0;
                }
            }
        } else {
            if (tid < 32) {
                const int lrow = tid >> 1;
                const int boff = tid & 1;
                const int blk  = blk0 + boff;
                const int gm   = m_base + lrow;
                const int kb   = boff << 3;
                if (gm < M && blk < n_blocks) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[kb + 0][lrow] = v0.x; smX[kb + 1][lrow] = v0.y; smX[kb + 2][lrow] = v0.z; smX[kb + 3][lrow] = v0.w;
                    smX[kb + 4][lrow] = v1.x; smX[kb + 5][lrow] = v1.y; smX[kb + 6][lrow] = v1.z; smX[kb + 7][lrow] = v1.w;
                    smXd[boff][lrow]  = __half2float(__ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]));
                } else {
                    smXd[boff][lrow] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[kb + j][lrow] = 0;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int boff = 0; boff < 2; ++boff) {
            if constexpr (BM_TH == 4) {
                mmq_dot_block32_4x4(smW, smX, smWd[boff], smXd[boff], nullptr, nullptr, boff << 3, r0, c0, acc);
            } else {
                const int kb = boff << 3;
                int dot[4][2] = {};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
                    const int2 xv = *reinterpret_cast<const int2*>(&smX[kb + k][c0]);
                    dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
                    dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
                    dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
                    dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
                }
                const float4 wdv = *reinterpret_cast<const float4*>(&smWd[boff][r0]);
                const float2 xdv = *reinterpret_cast<const float2*>(&smXd[boff][c0]);
                const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    acc[a][0] = fmaf(static_cast<float>(dot[a][0]), wd[a] * xdv.x, acc[a][0]);
                    acc[a][1] = fmaf(static_cast<float>(dot[a][1]), wd[a] * xdv.y, acc[a][1]);
                }
            }
        }
        __syncthreads();
    }

    mmq_store_epilogue<4, BM_TH>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

inline void mmq_q4_0_q8_1_launch(const uint8_t* w_raw,
                                 const int8_t*  x_q,
                                 const half*    x_d,
                                 const half*    x_s,
                                 float*         y,
                                 int            M,
                                 int            N,
                                 int            K,
                                 cudaStream_t   stream   = nullptr,
                                 const float*   bias     = nullptr,
                                 const float*   residual = nullptr) {
    (void)x_s;
    if (!w_raw || !x_q || !x_d || !y || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        mmq_q4_0_q8_1_kernel<16, 128><<<grid, 128, 0, stream>>>(w_raw, x_q, x_d, y, bias, residual, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        mmq_q4_0_q8_1_kernel<64, 256><<<grid, 256, 0, stream>>>(w_raw, x_q, x_d, y, bias, residual, M, N, K);
    }
}

// ============================================================================
// 5. Q5_0 (22B/32) x Q8_1 High-Occupancy 64x64x64 __dp4a MMQ (63 regs, 0 spills, 4 blocks/SM!)
//    - Uses aligned 32-bit __ldg + __funnelshift_r when n_blocks is even (cuts LDG count in half!).
//    - Critical hot path for Gemma-3-1B-Q4_K_M (117 Q5_0 tensors: Q/K/Gate/Up).
// ============================================================================
template <int TILE_M, int THREADS>
__global__ __launch_bounds__(THREADS, (TILE_M == 64 ? 4 : 6))
void mmq_q5_0_q8_1_kernel(const uint8_t* __restrict__ w_raw,
                          const int8_t* __restrict__ x_q,
                          const half* __restrict__ x_d,
                          float* __restrict__ y,
                          const float* __restrict__ bias,
                          const float* __restrict__ residual,
                          int M,
                          int N,
                          int K) {
    constexpr int BM_TH   = (TILE_M == 64) ? 4 : 2;
    constexpr int SM_X_LD = (TILE_M == 64) ? 68 : 20;

    const int n_base   = blockIdx.x * 64;
    const int m_base   = blockIdx.y * TILE_M;
    const int tid      = threadIdx.x;
    const int ty       = (TILE_M == 64) ? (tid >> 4) : (tid >> 3);
    const int tx       = (TILE_M == 64) ? (tid & 15) : (tid & 7);
    const int r0       = ty * 4;
    const int c0       = tx * BM_TH;
    const int n_blocks = K >> 5;
    if (n_blocks <= 0) return;

    __shared__ __align__(16) int32_t smW[16][68];
    __shared__ __align__(16) int32_t smX[16][SM_X_LD];
    __shared__ __align__(16) float   smWd[2][64];
    __shared__ __align__(16) float   smXd[2][TILE_M];

    float acc[4][BM_TH];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < BM_TH; ++b)
            acc[a][b] = 0.0f;

    const size_t w_row_stride = static_cast<size_t>(n_blocks) * 22u;
    const bool   aligned32    = ((n_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(w_raw) & 3u) == 0u);

    for (int blk0 = 0; blk0 < n_blocks; blk0 += 2) {
        if (tid < 128) {
            // Warp-uniform boff (warps 0-1 load boff=0, warps 2-3 load boff=1) -> zero branch divergence!
            const int boff = tid >> 6;
            const int lrow = tid & 63;
            const int blk  = blk0 + boff;
            const int gn   = n_base + lrow;
            const int kb   = boff << 3;
            if (gn < N && blk < n_blocks) {
                const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_row_stride + static_cast<size_t>(blk) * 22u;
                uint32_t qh = 0;
                uint32_t raw[4];
                if (aligned32 && boff == 0) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp);
                    const uint32_t w0 = __ldg(&p32[0]);
                    const uint32_t w1 = __ldg(&p32[1]);
                    const uint32_t w2 = __ldg(&p32[2]);
                    const uint32_t w3 = __ldg(&p32[3]);
                    const uint32_t w4 = __ldg(&p32[4]);
                    const uint32_t w5 = __ldg(&p32[5]);
                    const uint16_t dh = static_cast<uint16_t>(w0 & 0xFFFFu);
                    smWd[0][lrow] = __half2float(*reinterpret_cast<const half*>(&dh));
                    qh     = __funnelshift_r(w0, w1, 16);
                    raw[0] = __funnelshift_r(w1, w2, 16);
                    raw[1] = __funnelshift_r(w2, w3, 16);
                    raw[2] = __funnelshift_r(w3, w4, 16);
                    raw[3] = __funnelshift_r(w4, w5, 16);
                } else if (aligned32) {
                    smWd[1][lrow] = mmq_ld_half_f32(bp);
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp + 2);
                    qh     = __ldg(&p32[0]);
                    raw[0] = __ldg(&p32[1]);
                    raw[1] = __ldg(&p32[2]);
                    raw[2] = __ldg(&p32[3]);
                    raw[3] = __ldg(&p32[4]);
                } else {
                    smWd[boff][lrow] = mmq_ld_half_f32(bp);
                    qh = mmq_ld_u32_from_u16(bp + 2);
                    const uint8_t* qs = bp + 6;
                    raw[0] = mmq_ld_u32_from_u16(qs + 0);
                    raw[1] = mmq_ld_u32_from_u16(qs + 4);
                    raw[2] = mmq_ld_u32_from_u16(qs + 8);
                    raw[3] = mmq_ld_u32_from_u16(qs + 12);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    smW[kb + j][lrow]     = mmq_unpack_q5_0_s8x4(raw[j] & 0x0F0F0F0Fu,        (qh >> (j * 4)) & 0x0Fu);
                    smW[kb + j + 4][lrow] = mmq_unpack_q5_0_s8x4((raw[j] >> 4) & 0x0F0F0F0Fu, (qh >> (16 + j * 4)) & 0x0Fu);
                }
            } else {
                smWd[boff][lrow] = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) smW[kb + j][lrow] = 0;
            }
        }

        if constexpr (TILE_M == 64) {
            if (tid >= 128) {
                const int ltid = tid - 128;
                const int lrow = ltid >> 1;
                const int boff = ltid & 1;
                const int blk  = blk0 + boff;
                const int gm   = m_base + lrow;
                const int kb   = boff << 3;
                if (gm < M && blk < n_blocks) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[kb + 0][lrow] = v0.x; smX[kb + 1][lrow] = v0.y; smX[kb + 2][lrow] = v0.z; smX[kb + 3][lrow] = v0.w;
                    smX[kb + 4][lrow] = v1.x; smX[kb + 5][lrow] = v1.y; smX[kb + 6][lrow] = v1.z; smX[kb + 7][lrow] = v1.w;
                    smXd[boff][lrow]  = __half2float(__ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]));
                } else {
                    smXd[boff][lrow] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[kb + j][lrow] = 0;
                }
            }
        } else {
            if (tid < 32) {
                const int lrow = tid >> 1;
                const int boff = tid & 1;
                const int blk  = blk0 + boff;
                const int gm   = m_base + lrow;
                const int kb   = boff << 3;
                if (gm < M && blk < n_blocks) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[kb + 0][lrow] = v0.x; smX[kb + 1][lrow] = v0.y; smX[kb + 2][lrow] = v0.z; smX[kb + 3][lrow] = v0.w;
                    smX[kb + 4][lrow] = v1.x; smX[kb + 5][lrow] = v1.y; smX[kb + 6][lrow] = v1.z; smX[kb + 7][lrow] = v1.w;
                    smXd[boff][lrow]  = __half2float(__ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]));
                } else {
                    smXd[boff][lrow] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[kb + j][lrow] = 0;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int boff = 0; boff < 2; ++boff) {
            if constexpr (BM_TH == 4) {
                mmq_dot_block32_4x4(smW, smX, smWd[boff], smXd[boff], nullptr, nullptr, boff << 3, r0, c0, acc);
            } else {
                const int kb = boff << 3;
                int dot[4][2] = {};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
                    const int2 xv = *reinterpret_cast<const int2*>(&smX[kb + k][c0]);
                    dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
                    dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
                    dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
                    dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
                }
                const float4 wdv = *reinterpret_cast<const float4*>(&smWd[boff][r0]);
                const float2 xdv = *reinterpret_cast<const float2*>(&smXd[boff][c0]);
                const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    acc[a][0] = fmaf(static_cast<float>(dot[a][0]), wd[a] * xdv.x, acc[a][0]);
                    acc[a][1] = fmaf(static_cast<float>(dot[a][1]), wd[a] * xdv.y, acc[a][1]);
                }
            }
        }
        __syncthreads();
    }

    mmq_store_epilogue<4, BM_TH>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

inline void mmq_q5_0_q8_1_launch(const uint8_t* w_raw,
                                 const int8_t*  x_q,
                                 const half*    x_d,
                                 const half*    x_s,
                                 float*         y,
                                 int            M,
                                 int            N,
                                 int            K,
                                 cudaStream_t   stream   = nullptr,
                                 const float*   bias     = nullptr,
                                 const float*   residual = nullptr) {
    (void)x_s;
    if (!w_raw || !x_q || !x_d || !y || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        mmq_q5_0_q8_1_kernel<16, 128><<<grid, 128, 0, stream>>>(w_raw, x_q, x_d, y, bias, residual, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        mmq_q5_0_q8_1_kernel<64, 256><<<grid, 256, 0, stream>>>(w_raw, x_q, x_d, y, bias, residual, M, N, K);
    }
}

// ============================================================================
// 6. Q4_K (144B/256) x Q8_1 Tiled Shared-Memory __dp4a MMQ
//    - 128x64x128 half-superblock (0 spills, 2 syncs/256 K-elems, 32 dp4a/3 LDS.128) for large grids
//    - 64x64x64 high-occupancy (0 spills, 4 blocks/SM) for smaller grids (e.g. O-proj)
//    - 64x16x64 skinny tile for M <= 16
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mmq_q4_k_q8_1_128x64_kernel(const uint8_t* __restrict__ w_raw,
                                 const int8_t* __restrict__ x_q,
                                 const half* __restrict__ x_d,
                                 const half* __restrict__ x_s,
                                 float* __restrict__ y,
                                 const float* __restrict__ bias,
                                 const float* __restrict__ residual,
                                 int M,
                                 int N,
                                 int K) {
    const int n_base    = blockIdx.x * 128;
    const int m_base    = blockIdx.y * 64;
    const int tid       = threadIdx.x;
    const int ty        = tid >> 4;
    const int tx        = tid & 15;
    const int r0        = ty * 8;
    const int c0        = tx * 4;
    const int n_sblocks = K >> 8;
    const int n_blocks  = K >> 5;
    if (n_sblocks <= 0) return;

    __shared__ __align__(16) int32_t smW[32][132];
    __shared__ __align__(16) int32_t smX[32][68];
    __shared__ __align__(16) float   smWd[4][128];
    __shared__ __align__(16) float   smWm[4][128];
    __shared__ __align__(16) float   smXd[4][64];
    __shared__ __align__(16) float   smXs[4][64];

    float acc[8][4];
    #pragma unroll
    for (int a = 0; a < 8; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    const size_t w_row_stride = static_cast<size_t>(n_sblocks) * 144u;

    for (int sb = 0; sb < n_sblocks; ++sb) {
        #pragma unroll 1
        for (int nh = 0; nh < 2; ++nh) {
            const int blk0 = sb * 8 + nh * 4;
            {
                // 256 threads -> 128 rows x 2 groups (g_loc=0..1, each 32B = 64 nibbles)
                const int lrow  = tid >> 1;
                const int g_loc = tid & 1;
                const int g     = nh * 2 + g_loc;
                const int gn    = n_base + lrow;
                const int kb0   = g_loc << 4;
                if (gn < N) {
                    const uint8_t* bp  = w_raw + static_cast<size_t>(gn) * w_row_stride + static_cast<size_t>(sb) * 144u;
                    const uint4*   q16 = reinterpret_cast<const uint4*>(bp + 16 + g * 32);
                    const uint4    qv0 = __ldg(&q16[0]);
                    const uint4    qv1 = __ldg(&q16[1]);
                    smW[kb0 +  0][lrow] = static_cast<int32_t>(qv0.x & 0x0F0F0F0Fu);
                    smW[kb0 +  1][lrow] = static_cast<int32_t>(qv0.y & 0x0F0F0F0Fu);
                    smW[kb0 +  2][lrow] = static_cast<int32_t>(qv0.z & 0x0F0F0F0Fu);
                    smW[kb0 +  3][lrow] = static_cast<int32_t>(qv0.w & 0x0F0F0F0Fu);
                    smW[kb0 +  4][lrow] = static_cast<int32_t>(qv1.x & 0x0F0F0F0Fu);
                    smW[kb0 +  5][lrow] = static_cast<int32_t>(qv1.y & 0x0F0F0F0Fu);
                    smW[kb0 +  6][lrow] = static_cast<int32_t>(qv1.z & 0x0F0F0F0Fu);
                    smW[kb0 +  7][lrow] = static_cast<int32_t>(qv1.w & 0x0F0F0F0Fu);
                    smW[kb0 +  8][lrow] = static_cast<int32_t>((qv0.x >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 +  9][lrow] = static_cast<int32_t>((qv0.y >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 + 10][lrow] = static_cast<int32_t>((qv0.z >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 + 11][lrow] = static_cast<int32_t>((qv0.w >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 + 12][lrow] = static_cast<int32_t>((qv1.x >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 + 13][lrow] = static_cast<int32_t>((qv1.y >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 + 14][lrow] = static_cast<int32_t>((qv1.z >> 4) & 0x0F0F0F0Fu);
                    smW[kb0 + 15][lrow] = static_cast<int32_t>((qv1.w >> 4) & 0x0F0F0F0Fu);
                    const float d    = mmq_ld_half_f32(bp);
                    const float dmin = mmq_ld_half_f32(bp + 2);
                    uint8_t sc0, m0, sc1, m1;
                    mmq_get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                    mmq_get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                    smWd[g_loc * 2 + 0][lrow] = d * static_cast<float>(sc0);
                    smWm[g_loc * 2 + 0][lrow] = -dmin * static_cast<float>(m0);
                    smWd[g_loc * 2 + 1][lrow] = d * static_cast<float>(sc1);
                    smWm[g_loc * 2 + 1][lrow] = -dmin * static_cast<float>(m1);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) smW[kb0 + j][lrow] = 0;
                    smWd[g_loc * 2 + 0][lrow] = 0.0f; smWm[g_loc * 2 + 0][lrow] = 0.0f;
                    smWd[g_loc * 2 + 1][lrow] = 0.0f; smWm[g_loc * 2 + 1][lrow] = 0.0f;
                }
            }
            {
                // 256 threads -> 64 M-rows x 4 blocks of 32 int8
                const int xr   = tid >> 2;
                const int boff = tid & 3;
                const int blk  = blk0 + boff;
                const int gm   = m_base + xr;
                const int xkb  = boff << 3;
                if (gm < M) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[xkb + 0][xr] = v0.x; smX[xkb + 1][xr] = v0.y; smX[xkb + 2][xr] = v0.z; smX[xkb + 3][xr] = v0.w;
                    smX[xkb + 4][xr] = v1.x; smX[xkb + 5][xr] = v1.y; smX[xkb + 6][xr] = v1.z; smX[xkb + 7][xr] = v1.w;
                    const size_t sc_idx = static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + static_cast<size_t>(blk);
                    smXd[boff][xr] = __half2float(__ldg(&x_d[sc_idx]));
                    smXs[boff][xr] = x_s ? __half2float(__ldg(&x_s[sc_idx])) : 0.0f;
                } else {
                    smXd[boff][xr] = 0.0f; smXs[boff][xr] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[xkb + j][xr] = 0;
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int boff = 0; boff < 4; ++boff) {
                mmq_dot_block32_8x4(smW, smX,
                                    smWd[boff], smXd[boff],
                                    smWm[boff], smXs[boff],
                                    boff << 3, r0, c0, acc);
            }
            __syncthreads();
        }
    }

    mmq_store_epilogue<8, 4>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

template <int TILE_M, int THREADS>
__global__ __launch_bounds__(THREADS, (TILE_M == 64 ? 4 : 6))
void mmq_q4_k_q8_1_64_kernel(const uint8_t* __restrict__ w_raw,
                             const int8_t* __restrict__ x_q,
                             const half* __restrict__ x_d,
                             const half* __restrict__ x_s,
                             float* __restrict__ y,
                             const float* __restrict__ bias,
                             const float* __restrict__ residual,
                             int M,
                             int N,
                             int K) {
    constexpr int BM_TH   = (TILE_M == 64) ? 4 : 2;
    constexpr int SM_X_LD = (TILE_M == 64) ? 68 : 20;

    const int n_base    = blockIdx.x * 64;
    const int m_base    = blockIdx.y * TILE_M;
    const int tid       = threadIdx.x;
    const int ty        = (TILE_M == 64) ? (tid >> 4) : (tid >> 3);
    const int tx        = (TILE_M == 64) ? (tid & 15) : (tid & 7);
    const int r0        = ty * 4;
    const int c0        = tx * BM_TH;
    const int n_sblocks = K >> 8;
    const int n_blocks  = K >> 5;
    if (n_sblocks <= 0) return;

    __shared__ __align__(16) int32_t smW[16][68];
    __shared__ __align__(16) int32_t smX[16][SM_X_LD];
    __shared__ __align__(16) float   smWd[2][64];
    __shared__ __align__(16) float   smWm[2][64];
    __shared__ __align__(16) float   smXd[2][TILE_M];
    __shared__ __align__(16) float   smXs[2][TILE_M];

    float acc[4][BM_TH];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < BM_TH; ++b)
            acc[a][b] = 0.0f;

    const size_t w_row_stride = static_cast<size_t>(n_sblocks) * 144u;

    for (int sb = 0; sb < n_sblocks; ++sb) {
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int blk0 = sb * 8 + g * 2;
            if (tid < 128) {
                const int lrow  = tid >> 1;
                const int lhalf = tid & 1;
                const int gn    = n_base + lrow;
                const int kb    = lhalf << 2;
                if (gn < N) {
                    const uint8_t* bp = w_raw + static_cast<size_t>(gn) * w_row_stride + static_cast<size_t>(sb) * 144u;
                    const uint4    qv = __ldg(reinterpret_cast<const uint4*>(bp + 16 + g * 32 + lhalf * 16));
                    smW[0 + kb + 0][lrow] = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
                    smW[0 + kb + 1][lrow] = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
                    smW[0 + kb + 2][lrow] = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
                    smW[0 + kb + 3][lrow] = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
                    smW[8 + kb + 0][lrow] = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
                    smW[8 + kb + 1][lrow] = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
                    smW[8 + kb + 2][lrow] = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
                    smW[8 + kb + 3][lrow] = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
                    if (lhalf == 0) {
                        const float d    = mmq_ld_half_f32(bp);
                        const float dmin = mmq_ld_half_f32(bp + 2);
                        uint8_t sc0, m0, sc1, m1;
                        mmq_get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                        mmq_get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                        smWd[0][lrow] = d * static_cast<float>(sc0);
                        smWm[0][lrow] = -dmin * static_cast<float>(m0);
                        smWd[1][lrow] = d * static_cast<float>(sc1);
                        smWm[1][lrow] = -dmin * static_cast<float>(m1);
                    }
                } else {
                    smW[0 + kb + 0][lrow] = 0; smW[0 + kb + 1][lrow] = 0; smW[0 + kb + 2][lrow] = 0; smW[0 + kb + 3][lrow] = 0;
                    smW[8 + kb + 0][lrow] = 0; smW[8 + kb + 1][lrow] = 0; smW[8 + kb + 2][lrow] = 0; smW[8 + kb + 3][lrow] = 0;
                    if (lhalf == 0) {
                        smWd[0][lrow] = 0.0f; smWm[0][lrow] = 0.0f;
                        smWd[1][lrow] = 0.0f; smWm[1][lrow] = 0.0f;
                    }
                }
            }
            if constexpr (TILE_M == 64) {
                if (tid >= 128) {
                    const int ltid = tid - 128;
                    const int lrow = ltid >> 1;
                    const int boff = ltid & 1;
                    const int blk  = blk0 + boff;
                    const int gm   = m_base + lrow;
                    const int xkb  = boff << 3;
                    if (gm < M) {
                        const int4* x4 = reinterpret_cast<const int4*>(
                            x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                        const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                        smX[xkb + 0][lrow] = v0.x; smX[xkb + 1][lrow] = v0.y; smX[xkb + 2][lrow] = v0.z; smX[xkb + 3][lrow] = v0.w;
                        smX[xkb + 4][lrow] = v1.x; smX[xkb + 5][lrow] = v1.y; smX[xkb + 6][lrow] = v1.z; smX[xkb + 7][lrow] = v1.w;
                        const size_t sc_idx = static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + static_cast<size_t>(blk);
                        smXd[boff][lrow] = __half2float(__ldg(&x_d[sc_idx]));
                        smXs[boff][lrow] = x_s ? __half2float(__ldg(&x_s[sc_idx])) : 0.0f;
                    } else {
                        smXd[boff][lrow] = 0.0f; smXs[boff][lrow] = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) smX[xkb + j][lrow] = 0;
                    }
                }
            } else {
                if (tid < 32) {
                    const int xr   = tid >> 1;
                    const int boff = tid & 1;
                    const int blk  = blk0 + boff;
                    const int gm   = m_base + xr;
                    const int xkb  = boff << 3;
                    if (gm < M) {
                        const int4* x4 = reinterpret_cast<const int4*>(
                            x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                        const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                        smX[xkb + 0][xr] = v0.x; smX[xkb + 1][xr] = v0.y; smX[xkb + 2][xr] = v0.z; smX[xkb + 3][xr] = v0.w;
                        smX[xkb + 4][xr] = v1.x; smX[xkb + 5][xr] = v1.y; smX[xkb + 6][xr] = v1.z; smX[xkb + 7][xr] = v1.w;
                        const size_t sc_idx = static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + static_cast<size_t>(blk);
                        smXd[boff][xr] = __half2float(__ldg(&x_d[sc_idx]));
                        smXs[boff][xr] = x_s ? __half2float(__ldg(&x_s[sc_idx])) : 0.0f;
                    } else {
                        smXd[boff][xr] = 0.0f; smXs[boff][xr] = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) smX[xkb + j][xr] = 0;
                    }
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int boff = 0; boff < 2; ++boff) {
                if constexpr (BM_TH == 4) {
                    mmq_dot_block32_4x4(smW, smX, smWd[boff], smXd[boff], smWm[boff], smXs[boff], boff << 3, r0, c0, acc);
                } else {
                    const int kbc = boff << 3;
                    int dot[4][2] = {};
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int4 wa = *reinterpret_cast<const int4*>(&smW[kbc + k][r0]);
                        const int2 xv = *reinterpret_cast<const int2*>(&smX[kbc + k][c0]);
                        dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
                        dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
                        dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
                        dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
                    }
                    const float4 wdv = *reinterpret_cast<const float4*>(&smWd[boff][r0]);
                    const float4 wmv = *reinterpret_cast<const float4*>(&smWm[boff][r0]);
                    const float2 xdv = *reinterpret_cast<const float2*>(&smXd[boff][c0]);
                    const float2 xsv = *reinterpret_cast<const float2*>(&smXs[boff][c0]);
                    const float  wd[4] = {wdv.x, wdv.y, wdv.z, wdv.w};
                    const float  wm[4] = {wmv.x, wmv.y, wmv.z, wmv.w};
                    #pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        acc[a][0] = fmaf(wm[a], xsv.x, fmaf(static_cast<float>(dot[a][0]), wd[a] * xdv.x, acc[a][0]));
                        acc[a][1] = fmaf(wm[a], xsv.y, fmaf(static_cast<float>(dot[a][1]), wd[a] * xdv.y, acc[a][1]));
                    }
                }
            }
            __syncthreads();
        }
    }

    mmq_store_epilogue<4, BM_TH>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

inline void mmq_q4_k_q8_1_launch(const uint8_t* w_raw,
                                 const int8_t*  x_q,
                                 const half*    x_d,
                                 const half*    x_s,
                                 float*         y,
                                 int            M,
                                 int            N,
                                 int            K,
                                 cudaStream_t   stream   = nullptr,
                                 const float*   bias     = nullptr,
                                 const float*   residual = nullptr) {
    if (!w_raw || !x_q || !x_d || !y || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        mmq_q4_k_q8_1_64_kernel<16, 128><<<grid, 128, 0, stream>>>(w_raw, x_q, x_d, x_s, y, bias, residual, M, N, K);
    } else if (((N + 127) / 128) * ((M + 63) / 64) >= 32 || K >= 4096) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        mmq_q4_k_q8_1_128x64_kernel<<<grid, 256, 0, stream>>>(w_raw, x_q, x_d, x_s, y, bias, residual, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        mmq_q4_k_q8_1_64_kernel<64, 256><<<grid, 256, 0, stream>>>(w_raw, x_q, x_d, x_s, y, bias, residual, M, N, K);
    }
}

// ============================================================================
// 7. Q6_K (210B/256) x Q8_1 Zero-Spill Tiled Shared-Memory __dp4a MMQ
//    - 128x64x128 (0 spills, 28 KB smem, 32 dp4a/3 LDS.128) for M > 16
//    - 64x16x128  (0 spills, 12 KB smem, 6 blocks/SM) for skinny M <= 16
// ============================================================================
__global__ __launch_bounds__(256, 2)
void mmq_q6_k_q8_1_128x64_kernel(const uint8_t* __restrict__ w_raw,
                                 const int8_t* __restrict__ x_q,
                                 const half* __restrict__ x_d,
                                 float* __restrict__ y,
                                 const float* __restrict__ bias,
                                 const float* __restrict__ residual,
                                 int M,
                                 int N,
                                 int K) {
    const int n_base    = blockIdx.x * 128;
    const int m_base    = blockIdx.y * 64;
    const int tid       = threadIdx.x;
    const int ty        = tid >> 4;
    const int tx        = tid & 15;
    const int r0        = ty * 8;
    const int c0        = tx * 4;
    const int n_sblocks = K >> 8;
    const int n_blocks  = K >> 5;
    if (n_sblocks <= 0) return;

    __shared__ __align__(16) int32_t smW[32][132];
    __shared__ __align__(16) int32_t smX[32][68];
    __shared__ __align__(16) int8_t  smSc[8][128];
    __shared__ __align__(16) float   smD[128];
    __shared__ __align__(16) float   smXd[4][64];

    float acc[8][4];
    #pragma unroll
    for (int a = 0; a < 8; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b] = 0.0f;

    const size_t w_row_stride = static_cast<size_t>(n_sblocks) * 210u;

    for (int sb = 0; sb < n_sblocks; ++sb) {
        #pragma unroll 1
        for (int nh = 0; nh < 2; ++nh) {
            const int blk0 = sb * 8 + nh * 4;
            {
                const int lrow = tid >> 1;
                const int half = tid & 1;
                const int l0   = half * 16;
                const int gn   = n_base + lrow;
                if (gn < N) {
                    const uint8_t* bp   = w_raw + static_cast<size_t>(gn) * w_row_stride + static_cast<size_t>(sb) * 210u;
                    const uint8_t* ql_p = bp + nh * 64 + l0;
                    const uint8_t* qh_p = bp + 128 + nh * 32 + l0;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int o   = p * 4;
                        const int k_i = half * 4 + p;
                        const uint32_t ql0 = mmq_ld_u32_from_u16(ql_p + o);
                        const uint32_t ql1 = mmq_ld_u32_from_u16(ql_p + 32 + o);
                        const uint32_t qh  = mmq_ld_u32_from_u16(qh_p + o);

                        const uint32_t u1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
                        const uint32_t u2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
                        const uint32_t u3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
                        const uint32_t u4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);

                        smW[0  + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u1, 0x20202020u);
                        smW[8  + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u2, 0x20202020u);
                        smW[16 + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u3, 0x20202020u);
                        smW[24 + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u4, 0x20202020u);
                    }
                    const int8_t* sc_p = reinterpret_cast<const int8_t*>(bp + 192) + nh * 8;
                    smSc[half * 4 + 0][lrow] = sc_p[half * 4 + 0];
                    smSc[half * 4 + 1][lrow] = sc_p[half * 4 + 1];
                    smSc[half * 4 + 2][lrow] = sc_p[half * 4 + 2];
                    smSc[half * 4 + 3][lrow] = sc_p[half * 4 + 3];
                    if (half == 0) smD[lrow] = mmq_ld_half_f32(bp + 208);
                } else {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int k_i = half * 4 + p;
                        smW[0  + k_i][lrow] = 0; smW[8  + k_i][lrow] = 0;
                        smW[16 + k_i][lrow] = 0; smW[24 + k_i][lrow] = 0;
                    }
                    smSc[half * 4 + 0][lrow] = 0; smSc[half * 4 + 1][lrow] = 0;
                    smSc[half * 4 + 2][lrow] = 0; smSc[half * 4 + 3][lrow] = 0;
                    if (half == 0) smD[lrow] = 0.0f;
                }
            }
            {
                const int lrow = tid >> 2;
                const int boff = tid & 3;
                const int blk  = blk0 + boff;
                const int gm   = m_base + lrow;
                const int kb   = boff << 3;
                if (gm < M) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[kb + 0][lrow] = v0.x; smX[kb + 1][lrow] = v0.y; smX[kb + 2][lrow] = v0.z; smX[kb + 3][lrow] = v0.w;
                    smX[kb + 4][lrow] = v1.x; smX[kb + 5][lrow] = v1.y; smX[kb + 6][lrow] = v1.z; smX[kb + 7][lrow] = v1.w;
                    smXd[boff][lrow]  = __half2float(__ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]));
                } else {
                    smXd[boff][lrow] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[kb + j][lrow] = 0;
                }
            }
            __syncthreads();

            const float4 da = *reinterpret_cast<const float4*>(&smD[r0]);
            const float4 db = *reinterpret_cast<const float4*>(&smD[r0 + 4]);
            const float  wd[8] = {da.x, da.y, da.z, da.w, db.x, db.y, db.z, db.w};

            #pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int kb   = sub << 2;
                const int boff = sub >> 1;
                int dot[8][4] = {};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
                    const int4 wb = *reinterpret_cast<const int4*>(&smW[kb + k][r0 + 4]);
                    const int4 xv = *reinterpret_cast<const int4*>(&smX[kb + k][c0]);
                    dot[0][0] = mmq_dp4a(wa.x, xv.x, dot[0][0]); dot[0][1] = mmq_dp4a(wa.x, xv.y, dot[0][1]);
                    dot[0][2] = mmq_dp4a(wa.x, xv.z, dot[0][2]); dot[0][3] = mmq_dp4a(wa.x, xv.w, dot[0][3]);
                    dot[1][0] = mmq_dp4a(wa.y, xv.x, dot[1][0]); dot[1][1] = mmq_dp4a(wa.y, xv.y, dot[1][1]);
                    dot[1][2] = mmq_dp4a(wa.y, xv.z, dot[1][2]); dot[1][3] = mmq_dp4a(wa.y, xv.w, dot[1][3]);
                    dot[2][0] = mmq_dp4a(wa.z, xv.x, dot[2][0]); dot[2][1] = mmq_dp4a(wa.z, xv.y, dot[2][1]);
                    dot[2][2] = mmq_dp4a(wa.z, xv.z, dot[2][2]); dot[2][3] = mmq_dp4a(wa.z, xv.w, dot[2][3]);
                    dot[3][0] = mmq_dp4a(wa.w, xv.x, dot[3][0]); dot[3][1] = mmq_dp4a(wa.w, xv.y, dot[3][1]);
                    dot[3][2] = mmq_dp4a(wa.w, xv.z, dot[3][2]); dot[3][3] = mmq_dp4a(wa.w, xv.w, dot[3][3]);
                    dot[4][0] = mmq_dp4a(wb.x, xv.x, dot[4][0]); dot[4][1] = mmq_dp4a(wb.x, xv.y, dot[4][1]);
                    dot[4][2] = mmq_dp4a(wb.x, xv.z, dot[4][2]); dot[4][3] = mmq_dp4a(wb.x, xv.w, dot[4][3]);
                    dot[5][0] = mmq_dp4a(wb.y, xv.x, dot[5][0]); dot[5][1] = mmq_dp4a(wb.y, xv.y, dot[5][1]);
                    dot[5][2] = mmq_dp4a(wb.y, xv.z, dot[5][2]); dot[5][3] = mmq_dp4a(wb.y, xv.w, dot[5][3]);
                    dot[6][0] = mmq_dp4a(wb.z, xv.x, dot[6][0]); dot[6][1] = mmq_dp4a(wb.z, xv.y, dot[6][1]);
                    dot[6][2] = mmq_dp4a(wb.z, xv.z, dot[6][2]); dot[6][3] = mmq_dp4a(wb.z, xv.w, dot[6][3]);
                    dot[7][0] = mmq_dp4a(wb.w, xv.x, dot[7][0]); dot[7][1] = mmq_dp4a(wb.w, xv.y, dot[7][1]);
                    dot[7][2] = mmq_dp4a(wb.w, xv.z, dot[7][2]); dot[7][3] = mmq_dp4a(wb.w, xv.w, dot[7][3]);
                }
                const float4 xdv = *reinterpret_cast<const float4*>(&smXd[boff][c0]);
                const float  xd[4] = {xdv.x, xdv.y, xdv.z, xdv.w};
                #pragma unroll
                for (int a = 0; a < 8; ++a) {
                    const float ws = wd[a] * static_cast<float>(smSc[sub][r0 + a]);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        acc[a][b] = fmaf(static_cast<float>(dot[a][b]), ws * xd[b], acc[a][b]);
                    }
                }
            }
            __syncthreads();
        }
    }

    mmq_store_epilogue<8, 4>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

__global__ __launch_bounds__(128, 6)
void mmq_q6_k_q8_1_64x16_kernel(const uint8_t* __restrict__ w_raw,
                                const int8_t* __restrict__ x_q,
                                const half* __restrict__ x_d,
                                float* __restrict__ y,
                                const float* __restrict__ bias,
                                const float* __restrict__ residual,
                                int M,
                                int N,
                                int K) {
    const int n_base    = blockIdx.x * 64;
    const int m_base    = blockIdx.y * 16;
    const int tid       = threadIdx.x;
    const int ty        = tid >> 3;
    const int tx        = tid & 7;
    const int r0        = ty * 4;
    const int c0        = tx * 2;
    const int n_sblocks = K >> 8;
    const int n_blocks  = K >> 5;
    if (n_sblocks <= 0) return;

    __shared__ __align__(16) int32_t smW[32][68];
    __shared__ __align__(16) int32_t smX[32][20];
    __shared__ __align__(16) int8_t  smSc[8][64];
    __shared__ __align__(16) float   smD[64];
    __shared__ __align__(16) float   smXd[4][16];

    float acc[4][2];
    #pragma unroll
    for (int a = 0; a < 4; ++a) { acc[a][0] = 0.0f; acc[a][1] = 0.0f; }

    const size_t w_row_stride = static_cast<size_t>(n_sblocks) * 210u;

    for (int sb = 0; sb < n_sblocks; ++sb) {
        #pragma unroll 1
        for (int nh = 0; nh < 2; ++nh) {
            const int blk0 = sb * 8 + nh * 4;
            {
                const int lrow = tid >> 1;
                const int half = tid & 1;
                const int l0   = half * 16;
                const int gn   = n_base + lrow;
                if (gn < N) {
                    const uint8_t* bp   = w_raw + static_cast<size_t>(gn) * w_row_stride + static_cast<size_t>(sb) * 210u;
                    const uint8_t* ql_p = bp + nh * 64 + l0;
                    const uint8_t* qh_p = bp + 128 + nh * 32 + l0;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int o   = p * 4;
                        const int k_i = half * 4 + p;
                        const uint32_t ql0 = mmq_ld_u32_from_u16(ql_p + o);
                        const uint32_t ql1 = mmq_ld_u32_from_u16(ql_p + 32 + o);
                        const uint32_t qh  = mmq_ld_u32_from_u16(qh_p + o);

                        const uint32_t u1 = (ql0 & 0x0F0F0F0Fu)        | ((qh & 0x03030303u) << 4);
                        const uint32_t u2 = (ql1 & 0x0F0F0F0Fu)        | (((qh >> 2) & 0x03030303u) << 4);
                        const uint32_t u3 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
                        const uint32_t u4 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);

                        smW[0  + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u1, 0x20202020u);
                        smW[8  + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u2, 0x20202020u);
                        smW[16 + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u3, 0x20202020u);
                        smW[24 + k_i][lrow] = mmq_sub_u8x4_to_s8x4(u4, 0x20202020u);
                    }
                    const int8_t* sc_p = reinterpret_cast<const int8_t*>(bp + 192) + nh * 8;
                    smSc[half * 4 + 0][lrow] = sc_p[half * 4 + 0];
                    smSc[half * 4 + 1][lrow] = sc_p[half * 4 + 1];
                    smSc[half * 4 + 2][lrow] = sc_p[half * 4 + 2];
                    smSc[half * 4 + 3][lrow] = sc_p[half * 4 + 3];
                    if (half == 0) smD[lrow] = mmq_ld_half_f32(bp + 208);
                } else {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int k_i = half * 4 + p;
                        smW[0  + k_i][lrow] = 0; smW[8  + k_i][lrow] = 0;
                        smW[16 + k_i][lrow] = 0; smW[24 + k_i][lrow] = 0;
                    }
                    smSc[half * 4 + 0][lrow] = 0; smSc[half * 4 + 1][lrow] = 0;
                    smSc[half * 4 + 2][lrow] = 0; smSc[half * 4 + 3][lrow] = 0;
                    if (half == 0) smD[lrow] = 0.0f;
                }
            }
            if (tid < 64) {
                const int lrow = tid >> 2;
                const int boff = tid & 3;
                const int blk  = blk0 + boff;
                const int gm   = m_base + lrow;
                const int kb   = boff << 3;
                if (gm < M) {
                    const int4* x4 = reinterpret_cast<const int4*>(
                        x_q + static_cast<size_t>(gm) * static_cast<size_t>(K) + (static_cast<size_t>(blk) << 5));
                    const int4 v0 = __ldg(&x4[0]), v1 = __ldg(&x4[1]);
                    smX[kb + 0][lrow] = v0.x; smX[kb + 1][lrow] = v0.y; smX[kb + 2][lrow] = v0.z; smX[kb + 3][lrow] = v0.w;
                    smX[kb + 4][lrow] = v1.x; smX[kb + 5][lrow] = v1.y; smX[kb + 6][lrow] = v1.z; smX[kb + 7][lrow] = v1.w;
                    smXd[boff][lrow]  = __half2float(__ldg(&x_d[static_cast<size_t>(gm) * static_cast<size_t>(n_blocks) + blk]));
                } else {
                    smXd[boff][lrow] = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) smX[kb + j][lrow] = 0;
                }
            }
            __syncthreads();

            const float4 da = *reinterpret_cast<const float4*>(&smD[r0]);
            const float  wd[4] = {da.x, da.y, da.z, da.w};

            #pragma unroll 1
            for (int boff = 0; boff < 4; ++boff) {
                const int kb   = boff << 3;
                const int sub0 = boff << 1;
                int dot_lo[4][2] = {};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
                    const int2 xv = *reinterpret_cast<const int2*>(&smX[kb + k][c0]);
                    dot_lo[0][0] = mmq_dp4a(wa.x, xv.x, dot_lo[0][0]); dot_lo[0][1] = mmq_dp4a(wa.x, xv.y, dot_lo[0][1]);
                    dot_lo[1][0] = mmq_dp4a(wa.y, xv.x, dot_lo[1][0]); dot_lo[1][1] = mmq_dp4a(wa.y, xv.y, dot_lo[1][1]);
                    dot_lo[2][0] = mmq_dp4a(wa.z, xv.x, dot_lo[2][0]); dot_lo[2][1] = mmq_dp4a(wa.z, xv.y, dot_lo[2][1]);
                    dot_lo[3][0] = mmq_dp4a(wa.w, xv.x, dot_lo[3][0]); dot_lo[3][1] = mmq_dp4a(wa.w, xv.y, dot_lo[3][1]);
                }
                int dot_hi[4][2] = {};
                #pragma unroll
                for (int k = 4; k < 8; ++k) {
                    const int4 wa = *reinterpret_cast<const int4*>(&smW[kb + k][r0]);
                    const int2 xv = *reinterpret_cast<const int2*>(&smX[kb + k][c0]);
                    dot_hi[0][0] = mmq_dp4a(wa.x, xv.x, dot_hi[0][0]); dot_hi[0][1] = mmq_dp4a(wa.x, xv.y, dot_hi[0][1]);
                    dot_hi[1][0] = mmq_dp4a(wa.y, xv.x, dot_hi[1][0]); dot_hi[1][1] = mmq_dp4a(wa.y, xv.y, dot_hi[1][1]);
                    dot_hi[2][0] = mmq_dp4a(wa.z, xv.x, dot_hi[2][0]); dot_hi[2][1] = mmq_dp4a(wa.z, xv.y, dot_hi[2][1]);
                    dot_hi[3][0] = mmq_dp4a(wa.w, xv.x, dot_hi[3][0]); dot_hi[3][1] = mmq_dp4a(wa.w, xv.y, dot_hi[3][1]);
                }
                const float2 xdv = *reinterpret_cast<const float2*>(&smXd[boff][c0]);
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const int sc0 = static_cast<int>(smSc[sub0][r0 + a]);
                    const int sc1 = static_cast<int>(smSc[sub0 + 1][r0 + a]);
                    const int s0  = sc0 * dot_lo[a][0] + sc1 * dot_hi[a][0];
                    const int s1  = sc0 * dot_lo[a][1] + sc1 * dot_hi[a][1];
                    acc[a][0] = fmaf(static_cast<float>(s0), wd[a] * xdv.x, acc[a][0]);
                    acc[a][1] = fmaf(static_cast<float>(s1), wd[a] * xdv.y, acc[a][1]);
                }
            }
            __syncthreads();
        }
    }

    mmq_store_epilogue<4, 2>(y, bias, residual, acc, n_base, m_base, r0, c0, M, N);
}

inline void mmq_q6_k_q8_1_launch(const uint8_t* w_raw,
                                 const int8_t*  x_q,
                                 const half*    x_d,
                                 const half*    x_s,
                                 float*         y,
                                 int            M,
                                 int            N,
                                 int            K,
                                 cudaStream_t   stream   = nullptr,
                                 const float*   bias     = nullptr,
                                 const float*   residual = nullptr) {
    (void)x_s;
    if (!w_raw || !x_q || !x_d || !y || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        mmq_q6_k_q8_1_64x16_kernel<<<grid, 128, 0, stream>>>(w_raw, x_q, x_d, y, bias, residual, M, N, K);
    } else {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        mmq_q6_k_q8_1_128x64_kernel<<<grid, 256, 0, stream>>>(w_raw, x_q, x_d, y, bias, residual, M, N, K);
    }
}

} // namespace llmoo::cuda_mmq
