#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/cpu_thread_pool.hpp"
#include "llmoo/io/model_io.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <unordered_map>
#include <unordered_set>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#if (defined(__AVX2__) && defined(__FMA__)) || defined(__F16C__)
#include <immintrin.h>
#endif

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define LLMOO_CPU_HAS_POSIX_MMAP 1
#endif

#ifdef LLMOO_HAS_BACKEND_PLUGINS
#define LLMOO_CPU_PLUGIN_OVERRIDE override
#else
#define LLMOO_CPU_PLUGIN_OVERRIDE
#endif

namespace llmoo {

namespace cpu_quant_detail {

constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

inline uint16_t rd_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t rd_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 fh;
    std::memcpy(&fh, &h, 2);
    return static_cast<float>(fh);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            float v = 0.0f;
            std::memcpy(&v, &sign, 4);
            return v;
        }
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    const uint32_t bits = (exp == 31u)
                              ? (sign | 0x7F800000u | (mant << 13))
                              : (sign | ((exp + 112u) << 23) | (mant << 13));
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
#endif
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

#ifdef __ARM_NEON
inline float hsum_f32x4(float32x4_t v) noexcept {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t r = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(r, r), 0);
#endif
}

inline float32x4_t dot_s8x16_f32(int8x16_t q, const float* x, float32x4_t acc) noexcept {
    const int16x8_t q_lo = vmovl_s8(vget_low_s8(q));
    const int16x8_t q_hi = vmovl_s8(vget_high_s8(q));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo))),  vld1q_f32(x + 0));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_lo))), vld1q_f32(x + 4));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi))),  vld1q_f32(x + 8));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q_hi))), vld1q_f32(x + 12));
    return acc;
}

inline float32x4_t dot_u8x16_f32(uint8x16_t q, const float* x, float32x4_t acc) noexcept {
    const uint16x8_t q_lo = vmovl_u8(vget_low_u8(q));
    const uint16x8_t q_hi = vmovl_u8(vget_high_u8(q));
    acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_lo))),  vld1q_f32(x + 0));
    acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_lo))), vld1q_f32(x + 4));
    acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_hi))),  vld1q_f32(x + 8));
    acc = vfmaq_f32(acc, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_hi))), vld1q_f32(x + 12));
    return acc;
}

inline float sum16_f32(const float* x) noexcept {
    const float32x4_t s = vaddq_f32(vaddq_f32(vld1q_f32(x + 0), vld1q_f32(x + 4)),
                                    vaddq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12)));
    return hsum_f32x4(s);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum_f32x8(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline __m256 dot_s8x16_f32_avx2(__m128i q, const float* x, __m256 acc) noexcept {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
    acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + 0), acc);
    acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + 8), acc);
    return acc;
}

inline __m256 dot_u8x16_f32_avx2(__m128i q, const float* x, __m256 acc) noexcept {
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q, 8)));
    acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + 0), acc);
    acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + 8), acc);
    return acc;
}

inline float sum16_f32_avx2(const float* x) noexcept {
    return hsum_f32x8(_mm256_add_ps(_mm256_loadu_ps(x + 0), _mm256_loadu_ps(x + 8)));
}
#endif

inline void axpy_f32(float* dst, float a, const float* src, int K) noexcept {
    int k = 0;
#ifdef __ARM_NEON
    const float32x4_t va = vdupq_n_f32(a);
    for (; k + 15 < K; k += 16) {
        vst1q_f32(dst + k +  0, vfmaq_f32(vld1q_f32(dst + k +  0), va, vld1q_f32(src + k +  0)));
        vst1q_f32(dst + k +  4, vfmaq_f32(vld1q_f32(dst + k +  4), va, vld1q_f32(src + k +  4)));
        vst1q_f32(dst + k +  8, vfmaq_f32(vld1q_f32(dst + k +  8), va, vld1q_f32(src + k +  8)));
        vst1q_f32(dst + k + 12, vfmaq_f32(vld1q_f32(dst + k + 12), va, vld1q_f32(src + k + 12)));
    }
    for (; k + 3 < K; k += 4) {
        vst1q_f32(dst + k, vfmaq_f32(vld1q_f32(dst + k), va, vld1q_f32(src + k)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(a);
    for (; k + 15 < K; k += 16) {
        _mm256_storeu_ps(dst + k + 0, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + k + 0), _mm256_loadu_ps(dst + k + 0)));
        _mm256_storeu_ps(dst + k + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + k + 8), _mm256_loadu_ps(dst + k + 8)));
    }
    for (; k + 7 < K; k += 8) {
        _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + k), _mm256_loadu_ps(dst + k)));
    }
#endif
    for (; k < K; ++k) dst[k] += a * src[k];
}

inline float dot_f32(const float* w, const float* x, int K) noexcept {
#ifdef __ARM_NEON
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 15 < K; k += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + k +  0), vld1q_f32(x + k +  0));
        a1 = vfmaq_f32(a1, vld1q_f32(w + k +  4), vld1q_f32(x + k +  4));
        a2 = vfmaq_f32(a2, vld1q_f32(w + k +  8), vld1q_f32(x + k +  8));
        a3 = vfmaq_f32(a3, vld1q_f32(w + k + 12), vld1q_f32(x + k + 12));
    }
    a0 = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    for (; k + 3 < K; k += 4) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + k), vld1q_f32(x + k));
    }
    float sum = hsum_f32x4(a0);
    for (; k < K; ++k) sum += w[k] * x[k];
    return sum;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 31 < K; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k +  0), _mm256_loadu_ps(x + k +  0), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k +  8), _mm256_loadu_ps(x + k +  8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
    }
    a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    for (; k + 7 < K; k += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0);
    }
    float sum = hsum_f32x8(a0);
    for (; k < K; ++k) sum += w[k] * x[k];
    return sum;
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k = 0;
    for (; k + 3 < K; k += 4) {
        a0 += w[k + 0] * x[k + 0];
        a1 += w[k + 1] * x[k + 1];
        a2 += w[k + 2] * x[k + 2];
        a3 += w[k + 3] * x[k + 3];
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; k < K; ++k) sum += w[k] * x[k];
    return sum;
#endif
}

inline void dot_f32_x4(const float* w,
                       const float* x0,
                       const float* x1,
                       const float* x2,
                       const float* x3,
                       int          K,
                       float&       r0,
                       float&       r1,
                       float&       r2,
                       float&       r3) noexcept {
#ifdef __ARM_NEON
    float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 7 < K; k += 8) {
        const float32x4_t w0 = vld1q_f32(w + k + 0);
        const float32x4_t w1 = vld1q_f32(w + k + 4);
        a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + k + 0));
        b0 = vfmaq_f32(b0, w1, vld1q_f32(x0 + k + 4));
        a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + k + 0));
        b1 = vfmaq_f32(b1, w1, vld1q_f32(x1 + k + 4));
        a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + k + 0));
        b2 = vfmaq_f32(b2, w1, vld1q_f32(x2 + k + 4));
        a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + k + 0));
        b3 = vfmaq_f32(b3, w1, vld1q_f32(x3 + k + 4));
    }
    a0 = vaddq_f32(a0, b0);
    a1 = vaddq_f32(a1, b1);
    a2 = vaddq_f32(a2, b2);
    a3 = vaddq_f32(a3, b3);
    for (; k + 3 < K; k += 4) {
        const float32x4_t wv = vld1q_f32(w + k);
        a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + k));
        a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + k));
        a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + k));
        a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + k));
    }
    r0 = hsum_f32x4(a0); r1 = hsum_f32x4(a1); r2 = hsum_f32x4(a2); r3 = hsum_f32x4(a3);
    for (; k < K; ++k) {
        const float wv = w[k];
        r0 += wv * x0[k]; r1 += wv * x1[k]; r2 += wv * x2[k]; r3 += wv * x3[k];
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < K; k += 8) {
        const __m256 wv = _mm256_loadu_ps(w + k);
        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
        a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
        a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
    }
    r0 = hsum_f32x8(a0); r1 = hsum_f32x8(a1); r2 = hsum_f32x8(a2); r3 = hsum_f32x8(a3);
    for (; k < K; ++k) {
        const float wv = w[k];
        r0 += wv * x0[k]; r1 += wv * x1[k]; r2 += wv * x2[k]; r3 += wv * x3[k];
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float wv = w[k];
        s0 += wv * x0[k]; s1 += wv * x1[k]; s2 += wv * x2[k]; s3 += wv * x3[k];
    }
    r0 = s0; r1 = s1; r2 = s2; r3 = s3;
#endif
}

inline float dot_f16(const uint8_t* row, const float* x, int K) noexcept {
    int k = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const __fp16* h = reinterpret_cast<const __fp16*>(row);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; k + 15 < K; k += 16) {
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vld1_f16(h + k +  0)), vld1q_f32(x + k +  0));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vld1_f16(h + k +  4)), vld1q_f32(x + k +  4));
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vld1_f16(h + k +  8)), vld1q_f32(x + k +  8));
        a3 = vfmaq_f32(a3, vcvt_f32_f16(vld1_f16(h + k + 12)), vld1q_f32(x + k + 12));
    }
    a0 = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    for (; k + 3 < K; k += 4) {
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vld1_f16(h + k)), vld1q_f32(x + k));
    }
    float sum = hsum_f32x4(a0);
    for (; k < K; ++k) sum += static_cast<float>(h[k]) * x[k];
    return sum;
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; k + 15 < K; k += 16) {
        const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(k) * 2u)));
        const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(k + 8) * 2u)));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k + 0), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    for (; k + 7 < K; k += 8) {
        const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(k) * 2u)));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), a0);
    }
    float sum = hsum_f32x8(a0);
    for (; k < K; ++k) sum += fp16_to_f32(rd_u16_le(row + static_cast<size_t>(k) * 2u)) * x[k];
    return sum;
#else
    float sum = 0.0f;
    for (; k < K; ++k) sum += fp16_to_f32(rd_u16_le(row + static_cast<size_t>(k) * 2u)) * x[k];
    return sum;
#endif
}

inline float dot_bf16(const uint8_t* row, const float* x, int K) noexcept {
    int k = 0;
#ifdef __ARM_NEON
    const uint16_t* b = reinterpret_cast<const uint16_t*>(row);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; k + 15 < K; k += 16) {
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + k +  0), 16)), vld1q_f32(x + k +  0));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + k +  4), 16)), vld1q_f32(x + k +  4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + k +  8), 16)), vld1q_f32(x + k +  8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + k + 12), 16)), vld1q_f32(x + k + 12));
    }
    a0 = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    for (; k + 3 < K; k += 4) {
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + k), 16)), vld1q_f32(x + k));
    }
    float sum = hsum_f32x4(a0);
    for (; k < K; ++k) sum += bf16_to_f32(b[k]) * x[k];
    return sum;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; k + 15 < K; k += 16) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(k) * 2u))), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(k + 8) * 2u))), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k + 0), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    for (; k + 7 < K; k += 8) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(k) * 2u))), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), a0);
    }
    float sum = hsum_f32x8(a0);
    for (; k < K; ++k) sum += bf16_to_f32(rd_u16_le(row + static_cast<size_t>(k) * 2u)) * x[k];
    return sum;
#else
    float sum = 0.0f;
    for (; k < K; ++k) sum += bf16_to_f32(rd_u16_le(row + static_cast<size_t>(k) * 2u)) * x[k];
    return sum;
#endif
}

inline float dot_q8_0(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 34u;
        const float    d  = fp16_to_f32(rd_u16_le(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        const float*   xb = x + static_cast<size_t>(b) * 32u;
#ifdef __ARM_NEON
        float32x4_t acc = dot_s8x16_f32(vld1q_s8(qs), xb, vdupq_n_f32(0.0f));
        acc = dot_s8x16_f32(vld1q_s8(qs + 16), xb + 16, acc);
        sum += d * hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 acc = dot_s8x16_f32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs)), xb, _mm256_setzero_ps());
        acc = dot_s8x16_f32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16)), xb + 16, acc);
        sum += d * hsum_f32x8(acc);
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int i = 0; i < 32; i += 4) {
            s0 += static_cast<float>(qs[i + 0]) * xb[i + 0];
            s1 += static_cast<float>(qs[i + 1]) * xb[i + 1];
            s2 += static_cast<float>(qs[i + 2]) * xb[i + 2];
            s3 += static_cast<float>(qs[i + 3]) * xb[i + 3];
        }
        sum += d * ((s0 + s1) + (s2 + s3));
#endif
    }
    return sum;
}

inline float dot_q4_0(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 32;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  off8    = vdupq_n_s8(8);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i off8    = _mm_set1_epi8(8);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 18u;
        const float    d  = fp16_to_f32(rd_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const float*   xb = x + static_cast<size_t>(b) * 32u;
#ifdef __ARM_NEON
        const uint8x16_t raw = vld1q_u8(qs);
        const int8x16_t  q0  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), off8);
        const int8x16_t  q1  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), off8);
        float32x4_t acc = dot_s8x16_f32(q0, xb, vdupq_n_f32(0.0f));
        acc = dot_s8x16_f32(q1, xb + 16, acc);
        sum += d * hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i q0  = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), off8);
        const __m128i q1  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), off8);
        __m256 acc = dot_s8x16_f32_avx2(q0, xb, _mm256_setzero_ps());
        acc = dot_s8x16_f32_avx2(q1, xb + 16, acc);
        sum += d * hsum_f32x8(acc);
#else
        float s0 = 0.0f, s1 = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s0 += static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * xb[j];
            s1 += static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * xb[j + 16];
        }
        sum += d * (s0 + s1);
#endif
    }
    return sum;
}

inline float dot_q4_1(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 32;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 20u;
        const float    d  = fp16_to_f32(rd_u16_le(bp));
        const float    m  = fp16_to_f32(rd_u16_le(bp + 2));
        const uint8_t* qs = bp + 4;
        const float*   xb = x + static_cast<size_t>(b) * 32u;
#ifdef __ARM_NEON
        const uint8x16_t raw = vld1q_u8(qs);
        const uint8x16_t q0  = vandq_u8(raw, mask_lo);
        const uint8x16_t q1  = vshrq_n_u8(raw, 4);
        float32x4_t acc = dot_u8x16_f32(q0, xb, vdupq_n_f32(0.0f));
        acc = dot_u8x16_f32(q1, xb + 16, acc);
        const float xsum = sum16_f32(xb) + sum16_f32(xb + 16);
        sum += d * hsum_f32x4(acc) + m * xsum;
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i q0  = _mm_and_si128(raw, mask_lo);
        const __m128i q1  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        __m256 acc = dot_u8x16_f32_avx2(q0, xb, _mm256_setzero_ps());
        acc = dot_u8x16_f32_avx2(q1, xb + 16, acc);
        const float xsum = sum16_f32_avx2(xb) + sum16_f32_avx2(xb + 16);
        sum += d * hsum_f32x8(acc) + m * xsum;
#else
        float s0 = 0.0f, s1 = 0.0f, xs = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s0 += static_cast<float>(qs[j] & 0x0Fu) * xb[j];
            s1 += static_cast<float>(qs[j] >> 4) * xb[j + 16];
            xs += xb[j] + xb[j + 16];
        }
        sum += d * (s0 + s1) + m * xs;
#endif
    }
    return sum;
}

inline float dot_q5_0(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 32;
    float sum = 0.0f;
#ifdef __ARM_NEON
    static const uint8_t kBitMaskArr[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bit_mask = vld1q_u8(kBitMaskArr);
    const uint8x16_t mask_lo  = vdupq_n_u8(0x0Fu);
    const uint8x16_t bit16    = vdupq_n_u8(16u);
    const int8x16_t  off16    = vdupq_n_s8(16);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m128i mask_lo  = _mm_set1_epi8(0x0F);
    const __m128i bit16    = _mm_set1_epi8(16);
    const __m128i off16    = _mm_set1_epi8(16);
    const __m128i shuf_lo  = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi  = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 22u;
        const float    d  = fp16_to_f32(rd_u16_le(bp));
        const uint32_t qh = rd_u32_le(bp + 2);
        const uint8_t* qs = bp + 6;
        const float*   xb = x + static_cast<size_t>(b) * 32u;
#ifdef __ARM_NEON
        const uint8x16_t raw  = vld1q_u8(qs);
        const uint8x16_t m_lo = vcombine_u8(vdup_n_u8(static_cast<uint8_t>(qh & 0xFFu)),
                                            vdup_n_u8(static_cast<uint8_t>((qh >> 8) & 0xFFu)));
        const uint8x16_t m_hi = vcombine_u8(vdup_n_u8(static_cast<uint8_t>((qh >> 16) & 0xFFu)),
                                            vdup_n_u8(static_cast<uint8_t>((qh >> 24) & 0xFFu)));
        const uint8x16_t h_lo = vandq_u8(vtstq_u8(m_lo, bit_mask), bit16);
        const uint8x16_t h_hi = vandq_u8(vtstq_u8(m_hi, bit_mask), bit16);
        const int8x16_t  q0   = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, mask_lo), h_lo)), off16);
        const int8x16_t  q1   = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw, 4), h_hi)), off16);
        float32x4_t acc = dot_s8x16_f32(q0, xb, vdupq_n_f32(0.0f));
        acc = dot_s8x16_f32(q1, xb + 16, acc);
        sum += d * hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i qhv  = _mm_cvtsi32_si128(static_cast<int>(qh));
        const __m128i m_lo = _mm_shuffle_epi8(qhv, shuf_lo);
        const __m128i m_hi = _mm_shuffle_epi8(qhv, shuf_hi);
        const __m128i h_lo = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(m_lo, bit_mask), bit_mask), bit16);
        const __m128i h_hi = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(m_hi, bit_mask), bit_mask), bit16);
        const __m128i q0   = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, mask_lo), h_lo), off16);
        const __m128i q1   = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), h_hi), off16);
        __m256 acc = dot_s8x16_f32_avx2(q0, xb, _mm256_setzero_ps());
        acc = dot_s8x16_f32_avx2(q1, xb + 16, acc);
        sum += d * hsum_f32x8(acc);
#else
        float s0 = 0.0f, s1 = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t xh0 = ((qh >> j) & 1u) << 4;
            const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            s0 += static_cast<float>(static_cast<int>((qs[j] & 0x0Fu) | xh0) - 16) * xb[j];
            s1 += static_cast<float>(static_cast<int>((qs[j] >> 4) | xh1) - 16) * xb[j + 16];
        }
        sum += d * (s0 + s1);
#endif
    }
    return sum;
}

inline float dot_q5_1(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 32;
    float sum = 0.0f;
#ifdef __ARM_NEON
    static const uint8_t kBitMaskArr[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bit_mask = vld1q_u8(kBitMaskArr);
    const uint8x16_t mask_lo  = vdupq_n_u8(0x0Fu);
    const uint8x16_t bit16    = vdupq_n_u8(16u);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i bit_mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m128i mask_lo  = _mm_set1_epi8(0x0F);
    const __m128i bit16    = _mm_set1_epi8(16);
    const __m128i shuf_lo  = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi  = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 24u;
        const float    d  = fp16_to_f32(rd_u16_le(bp));
        const float    m  = fp16_to_f32(rd_u16_le(bp + 2));
        const uint32_t qh = rd_u32_le(bp + 4);
        const uint8_t* qs = bp + 8;
        const float*   xb = x + static_cast<size_t>(b) * 32u;
#ifdef __ARM_NEON
        const uint8x16_t raw  = vld1q_u8(qs);
        const uint8x16_t m_lo = vcombine_u8(vdup_n_u8(static_cast<uint8_t>(qh & 0xFFu)),
                                            vdup_n_u8(static_cast<uint8_t>((qh >> 8) & 0xFFu)));
        const uint8x16_t m_hi = vcombine_u8(vdup_n_u8(static_cast<uint8_t>((qh >> 16) & 0xFFu)),
                                            vdup_n_u8(static_cast<uint8_t>((qh >> 24) & 0xFFu)));
        const uint8x16_t h_lo = vandq_u8(vtstq_u8(m_lo, bit_mask), bit16);
        const uint8x16_t h_hi = vandq_u8(vtstq_u8(m_hi, bit_mask), bit16);
        const uint8x16_t q0   = vorrq_u8(vandq_u8(raw, mask_lo), h_lo);
        const uint8x16_t q1   = vorrq_u8(vshrq_n_u8(raw, 4), h_hi);
        float32x4_t acc = dot_u8x16_f32(q0, xb, vdupq_n_f32(0.0f));
        acc = dot_u8x16_f32(q1, xb + 16, acc);
        const float xsum = sum16_f32(xb) + sum16_f32(xb + 16);
        sum += d * hsum_f32x4(acc) + m * xsum;
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i qhv  = _mm_cvtsi32_si128(static_cast<int>(qh));
        const __m128i m_lo = _mm_shuffle_epi8(qhv, shuf_lo);
        const __m128i m_hi = _mm_shuffle_epi8(qhv, shuf_hi);
        const __m128i h_lo = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(m_lo, bit_mask), bit_mask), bit16);
        const __m128i h_hi = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(m_hi, bit_mask), bit_mask), bit16);
        const __m128i q0   = _mm_or_si128(_mm_and_si128(raw, mask_lo), h_lo);
        const __m128i q1   = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), h_hi);
        __m256 acc = dot_u8x16_f32_avx2(q0, xb, _mm256_setzero_ps());
        acc = dot_u8x16_f32_avx2(q1, xb + 16, acc);
        const float xsum = sum16_f32_avx2(xb) + sum16_f32_avx2(xb + 16);
        sum += d * hsum_f32x8(acc) + m * xsum;
#else
        float s0 = 0.0f, s1 = 0.0f, xs = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t xh0 = ((qh >> j) & 1u) << 4;
            const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            s0 += static_cast<float>((qs[j] & 0x0Fu) | xh0) * xb[j];
            s1 += static_cast<float>((qs[j] >> 4) | xh1) * xb[j + 16];
            xs += xb[j] + xb[j + 16];
        }
        sum += d * (s0 + s1) + m * xs;
#endif
    }
    return sum;
}

inline float dot_q2_k(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 256;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask3 = vdupq_n_u8(3u);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask3 = _mm_set1_epi8(3);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp     = row + static_cast<size_t>(b) * 84u;
        const uint8_t* scales = bp;
        const uint8_t* qs     = bp + 16;
        const float    d      = fp16_to_f32(rd_u16_le(bp + 80));
        const float    dmin   = fp16_to_f32(rd_u16_le(bp + 82));
        const float*   xb     = x + static_cast<size_t>(b) * 256u;
        int is = 0;
        for (int n_half = 0; n_half < 2; ++n_half) {
            const uint8_t* q = qs + n_half * 32;
#ifdef __ARM_NEON
            uint8x16_t qv0 = vld1q_u8(q);
            uint8x16_t qv1 = vld1q_u8(q + 16);
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc0 = scales[is++];
                const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
                const float ml0 = dmin * static_cast<float>(sc0 >> 4);
                const float dot0 = hsum_f32x4(dot_u8x16_f32(vandq_u8(qv0, mask3), xb, vdupq_n_f32(0.0f)));
                const float xs0  = sum16_f32(xb);
                sum += dl0 * dot0 - ml0 * xs0;
                xb += 16;

                const uint8_t sc1 = scales[is++];
                const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
                const float ml1 = dmin * static_cast<float>(sc1 >> 4);
                const float dot1 = hsum_f32x4(dot_u8x16_f32(vandq_u8(qv1, mask3), xb, vdupq_n_f32(0.0f)));
                const float xs1  = sum16_f32(xb);
                sum += dl1 * dot1 - ml1 * xs1;
                xb += 16;

                qv0 = vshrq_n_u8(qv0, 2);
                qv1 = vshrq_n_u8(qv1, 2);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            __m128i qv0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            __m128i qv1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc0 = scales[is++];
                const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
                const float ml0 = dmin * static_cast<float>(sc0 >> 4);
                const float dot0 = hsum_f32x8(dot_u8x16_f32_avx2(_mm_and_si128(qv0, mask3), xb, _mm256_setzero_ps()));
                sum += dl0 * dot0 - ml0 * sum16_f32_avx2(xb);
                xb += 16;

                const uint8_t sc1 = scales[is++];
                const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
                const float ml1 = dmin * static_cast<float>(sc1 >> 4);
                const float dot1 = hsum_f32x8(dot_u8x16_f32_avx2(_mm_and_si128(qv1, mask3), xb, _mm256_setzero_ps()));
                sum += dl1 * dot1 - ml1 * sum16_f32_avx2(xb);
                xb += 16;

                qv0 = _mm_srli_epi16(qv0, 2);
                qv1 = _mm_srli_epi16(qv1, 2);
            }
#else
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc0 = scales[is++];
                const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
                const float ml0 = dmin * static_cast<float>(sc0 >> 4);
                float dot0 = 0.0f, xs0 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    dot0 += static_cast<float>((q[l] >> shift) & 3u) * xb[l];
                    xs0  += xb[l];
                }
                sum += dl0 * dot0 - ml0 * xs0;
                xb += 16;

                const uint8_t sc1 = scales[is++];
                const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
                const float ml1 = dmin * static_cast<float>(sc1 >> 4);
                float dot1 = 0.0f, xs1 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    dot1 += static_cast<float>((q[l + 16] >> shift) & 3u) * xb[l];
                    xs1  += xb[l];
                }
                sum += dl1 * dot1 - ml1 * xs1;
                xb += 16;
                shift += 2;
            }
#endif
        }
    }
    return sum;
}

inline float dot_q3_k(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 256;
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask3 = vdupq_n_u8(3u);
    const uint8x16_t mask1 = vdupq_n_u8(1u);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask3 = _mm_set1_epi8(3);
    const __m128i mask1 = _mm_set1_epi8(1);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp     = row + static_cast<size_t>(b) * 110u;
        const uint8_t* hm     = bp;
        const uint8_t* qs     = bp + 32;
        const uint8_t* sc_raw = bp + 96;
        const float    d_all  = fp16_to_f32(rd_u16_le(bp + 108));
        uint32_t aux[4] = {rd_u32_le(sc_raw + 0), rd_u32_le(sc_raw + 4), rd_u32_le(sc_raw + 8), 0u};
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        uint8_t scales[16];
        std::memcpy(scales, aux, 16);

        const float* xb = x + static_cast<size_t>(b) * 256u;
        int is = 0;
#ifdef __ARM_NEON
        uint8x16_t hm0 = vld1q_u8(hm);
        uint8x16_t hm1 = vld1q_u8(hm + 16);
        for (int n_half = 0; n_half < 2; ++n_half) {
            uint8x16_t qv0 = vld1q_u8(qs + n_half * 32);
            uint8x16_t qv1 = vld1q_u8(qs + n_half * 32 + 16);
            for (int j = 0; j < 4; ++j) {
                const uint8x16_t q2_0  = vandq_u8(qv0, mask3);
                const uint8x16_t sub40 = vshlq_n_u8(vsubq_u8(mask1, vandq_u8(hm0, mask1)), 2);
                const int8x16_t  sq0   = vsubq_s8(vreinterpretq_s8_u8(q2_0), vreinterpretq_s8_u8(sub40));
                const float dl0 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                sum += dl0 * hsum_f32x4(dot_s8x16_f32(sq0, xb, vdupq_n_f32(0.0f)));
                xb += 16;

                const uint8x16_t q2_1  = vandq_u8(qv1, mask3);
                const uint8x16_t sub41 = vshlq_n_u8(vsubq_u8(mask1, vandq_u8(hm1, mask1)), 2);
                const int8x16_t  sq1   = vsubq_s8(vreinterpretq_s8_u8(q2_1), vreinterpretq_s8_u8(sub41));
                const float dl1 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                sum += dl1 * hsum_f32x4(dot_s8x16_f32(sq1, xb, vdupq_n_f32(0.0f)));
                xb += 16;

                qv0 = vshrq_n_u8(qv0, 2);
                qv1 = vshrq_n_u8(qv1, 2);
                hm0 = vshrq_n_u8(hm0, 1);
                hm1 = vshrq_n_u8(hm1, 1);
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        __m128i hm0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hm));
        __m128i hm1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hm + 16));
        const __m128i mask7f = _mm_set1_epi8(0x7F);
        for (int n_half = 0; n_half < 2; ++n_half) {
            __m128i qv0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + n_half * 32));
            __m128i qv1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + n_half * 32 + 16));
            for (int j = 0; j < 4; ++j) {
                const __m128i q2_0  = _mm_and_si128(qv0, mask3);
                const __m128i sub40 = _mm_slli_epi16(_mm_sub_epi8(mask1, _mm_and_si128(hm0, mask1)), 2);
                const __m128i sq0   = _mm_sub_epi8(q2_0, sub40);
                const float dl0 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                sum += dl0 * hsum_f32x8(dot_s8x16_f32_avx2(sq0, xb, _mm256_setzero_ps()));
                xb += 16;

                const __m128i q2_1  = _mm_and_si128(qv1, mask3);
                const __m128i sub41 = _mm_slli_epi16(_mm_sub_epi8(mask1, _mm_and_si128(hm1, mask1)), 2);
                const __m128i sq1   = _mm_sub_epi8(q2_1, sub41);
                const float dl1 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                sum += dl1 * hsum_f32x8(dot_s8x16_f32_avx2(sq1, xb, _mm256_setzero_ps()));
                xb += 16;

                qv0 = _mm_srli_epi16(qv0, 2);
                qv1 = _mm_srli_epi16(qv1, 2);
                hm0 = _mm_and_si128(_mm_srli_epi16(hm0, 1), mask7f);
                hm1 = _mm_and_si128(_mm_srli_epi16(hm1, 1), mask7f);
            }
        }
#else
        uint8_t m = 1u;
        for (int n_half = 0; n_half < 2; ++n_half) {
            const uint8_t* q = qs + n_half * 32;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                float dot0 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    dot0 += static_cast<float>(qv) * xb[l];
                }
                sum += dl0 * dot0;
                xb += 16;

                const float dl1 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                float dot1 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    dot1 += static_cast<float>(qv) * xb[l];
                }
                sum += dl1 * dot1;
                xb += 16;
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
        }
#endif
    }
    return sum;
}

inline float dot_q4_k(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 256;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp     = row + static_cast<size_t>(b) * 144u;
        const float    d      = fp16_to_f32(rd_u16_le(bp));
        const float    dmin   = fp16_to_f32(rd_u16_le(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* qs     = bp + 16;
        const float*   xb     = x + static_cast<size_t>(b) * 256u;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * g + 0, scales, sc0, m0);
            get_scale_min_k4(2 * g + 1, scales, sc1, m1);
            const float d0 = d * static_cast<float>(sc0), min0 = dmin * static_cast<float>(m0);
            const float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
            const uint8_t* qg  = qs + g * 32;
            const float*   xb0 = xb + (2 * g + 0) * 32;
            const float*   xb1 = xb + (2 * g + 1) * 32;
#ifdef __ARM_NEON
            const uint8x16_t r0 = vld1q_u8(qg);
            const uint8x16_t r1 = vld1q_u8(qg + 16);
            float32x4_t a0 = dot_u8x16_f32(vandq_u8(r0, mask_lo), xb0,      vdupq_n_f32(0.0f));
            a0             = dot_u8x16_f32(vandq_u8(r1, mask_lo), xb0 + 16, a0);
            float32x4_t a1 = dot_u8x16_f32(vshrq_n_u8(r0, 4),     xb1,      vdupq_n_f32(0.0f));
            a1             = dot_u8x16_f32(vshrq_n_u8(r1, 4),     xb1 + 16, a1);
            const float xs0 = sum16_f32(xb0) + sum16_f32(xb0 + 16);
            const float xs1 = sum16_f32(xb1) + sum16_f32(xb1 + 16);
            sum += d0 * hsum_f32x4(a0) - min0 * xs0 + d1 * hsum_f32x4(a1) - min1 * xs1;
#elif defined(__AVX2__) && defined(__FMA__)
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg + 16));
            __m256 a0 = dot_u8x16_f32_avx2(_mm_and_si128(r0, mask_lo), xb0,      _mm256_setzero_ps());
            a0        = dot_u8x16_f32_avx2(_mm_and_si128(r1, mask_lo), xb0 + 16, a0);
            __m256 a1 = dot_u8x16_f32_avx2(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_lo), xb1,      _mm256_setzero_ps());
            a1        = dot_u8x16_f32_avx2(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_lo), xb1 + 16, a1);
            const float xs0 = sum16_f32_avx2(xb0) + sum16_f32_avx2(xb0 + 16);
            const float xs1 = sum16_f32_avx2(xb1) + sum16_f32_avx2(xb1 + 16);
            sum += d0 * hsum_f32x8(a0) - min0 * xs0 + d1 * hsum_f32x8(a1) - min1 * xs1;
#else
            float dot0 = 0.0f, dot1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                dot0 += static_cast<float>(qg[l] & 0x0Fu) * xb0[l];
                dot1 += static_cast<float>(qg[l] >> 4)    * xb1[l];
                xs0  += xb0[l];
                xs1  += xb1[l];
            }
            sum += d0 * dot0 - min0 * xs0 + d1 * dot1 - min1 * xs1;
#endif
        }
    }
    return sum;
}

inline float dot_q5_k(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 256;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const uint8x16_t bit16   = vdupq_n_u8(16u);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bit16   = _mm_set1_epi8(16);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp     = row + static_cast<size_t>(b) * 176u;
        const float    d      = fp16_to_f32(rd_u16_le(bp));
        const float    dmin   = fp16_to_f32(rd_u16_le(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* qh     = bp + 16;
        const uint8_t* qs     = bp + 48;
        const float*   xb     = x + static_cast<size_t>(b) * 256u;
#ifdef __ARM_NEON
        const uint8x16_t qh0 = vld1q_u8(qh);
        const uint8x16_t qh1 = vld1q_u8(qh + 16);
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16));
#endif
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * g + 0, scales, sc0, m0);
            get_scale_min_k4(2 * g + 1, scales, sc1, m1);
            const float d0 = d * static_cast<float>(sc0), min0 = dmin * static_cast<float>(m0);
            const float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
            const uint8_t u2 = static_cast<uint8_t>(1u << (2 * g + 1));
            const uint8_t* qg  = qs + g * 32;
            const float*   xb0 = xb + (2 * g + 0) * 32;
            const float*   xb1 = xb + (2 * g + 1) * 32;
#ifdef __ARM_NEON
            const uint8x16_t r0 = vld1q_u8(qg);
            const uint8x16_t r1 = vld1q_u8(qg + 16);
            const uint8x16_t vu1 = vdupq_n_u8(u1);
            const uint8x16_t vu2 = vdupq_n_u8(u2);
            const uint8x16_t q0a = vorrq_u8(vandq_u8(r0, mask_lo), vandq_u8(vtstq_u8(qh0, vu1), bit16));
            const uint8x16_t q0b = vorrq_u8(vandq_u8(r1, mask_lo), vandq_u8(vtstq_u8(qh1, vu1), bit16));
            const uint8x16_t q1a = vorrq_u8(vshrq_n_u8(r0, 4),     vandq_u8(vtstq_u8(qh0, vu2), bit16));
            const uint8x16_t q1b = vorrq_u8(vshrq_n_u8(r1, 4),     vandq_u8(vtstq_u8(qh1, vu2), bit16));
            float32x4_t a0 = dot_u8x16_f32(q0a, xb0, vdupq_n_f32(0.0f));
            a0             = dot_u8x16_f32(q0b, xb0 + 16, a0);
            float32x4_t a1 = dot_u8x16_f32(q1a, xb1, vdupq_n_f32(0.0f));
            a1             = dot_u8x16_f32(q1b, xb1 + 16, a1);
            const float xs0 = sum16_f32(xb0) + sum16_f32(xb0 + 16);
            const float xs1 = sum16_f32(xb1) + sum16_f32(xb1 + 16);
            sum += d0 * hsum_f32x4(a0) - min0 * xs0 + d1 * hsum_f32x4(a1) - min1 * xs1;
#elif defined(__AVX2__) && defined(__FMA__)
            const __m128i r0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg));
            const __m128i r1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg + 16));
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(u1));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(u2));
            const __m128i q0a = _mm_or_si128(_mm_and_si128(r0, mask_lo), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), vu1), bit16));
            const __m128i q0b = _mm_or_si128(_mm_and_si128(r1, mask_lo), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), vu1), bit16));
            const __m128i q1a = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_lo), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), vu2), bit16));
            const __m128i q1b = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_lo), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), vu2), bit16));
            __m256 a0 = dot_u8x16_f32_avx2(q0a, xb0, _mm256_setzero_ps());
            a0        = dot_u8x16_f32_avx2(q0b, xb0 + 16, a0);
            __m256 a1 = dot_u8x16_f32_avx2(q1a, xb1, _mm256_setzero_ps());
            a1        = dot_u8x16_f32_avx2(q1b, xb1 + 16, a1);
            const float xs0 = sum16_f32_avx2(xb0) + sum16_f32_avx2(xb0 + 16);
            const float xs1 = sum16_f32_avx2(xb1) + sum16_f32_avx2(xb1 + 16);
            sum += d0 * hsum_f32x8(a0) - min0 * xs0 + d1 * hsum_f32x8(a1) - min1 * xs1;
#else
            float dot0 = 0.0f, dot1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const uint32_t q0 = static_cast<uint32_t>(qg[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u);
                const uint32_t q1 = static_cast<uint32_t>(qg[l] >> 4)    + ((qh[l] & u2) ? 16u : 0u);
                dot0 += static_cast<float>(q0) * xb0[l];
                dot1 += static_cast<float>(q1) * xb1[l];
                xs0  += xb0[l];
                xs1  += xb1[l];
            }
            sum += d0 * dot0 - min0 * xs0 + d1 * dot1 - min1 * xs1;
#endif
        }
    }
    return sum;
}

inline float dot_q6_k(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 256;
    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask3   = vdupq_n_u8(3u);
    const int8x16_t  off32   = vdupq_n_s8(32);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i mask3   = _mm_set1_epi8(3);
    const __m128i off32   = _mm_set1_epi8(32);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 210u;
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float    d  = fp16_to_f32(rd_u16_le(bp + 208));
        const float*   xb = x + static_cast<size_t>(b) * 256u;
        float blk_acc = 0.0f;
        for (int blk = 0; blk < 2; ++blk) {
            const uint8_t* ql_p = ql + blk * 64;
            const uint8_t* qh_p = qh + blk * 32;
            const int8_t*  sc_p = sc + blk * 8;
            const float*   xn   = xb + blk * 128;
#ifdef __ARM_NEON
            for (int is = 0; is < 2; ++is) {
                const int loff = is * 16;
                const uint8x16_t qlo0 = vld1q_u8(ql_p + loff);
                const uint8x16_t qlo1 = vld1q_u8(ql_p + 32 + loff);
                const uint8x16_t qhi  = vld1q_u8(qh_p + loff);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlo0, mask_lo), vshlq_n_u8(vandq_u8(qhi, mask3), 4))), off32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlo1, mask_lo), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhi, 2), mask3), 4))), off32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlo0, 4),     vshlq_n_u8(vandq_u8(vshrq_n_u8(qhi, 4), mask3), 4))), off32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlo1, 4),     vshlq_n_u8(vshrq_n_u8(qhi, 6), 4))), off32);
                blk_acc += static_cast<float>(sc_p[is + 0]) * hsum_f32x4(dot_s8x16_f32(q1, xn + loff +  0, vdupq_n_f32(0.0f)));
                blk_acc += static_cast<float>(sc_p[is + 2]) * hsum_f32x4(dot_s8x16_f32(q2, xn + loff + 32, vdupq_n_f32(0.0f)));
                blk_acc += static_cast<float>(sc_p[is + 4]) * hsum_f32x4(dot_s8x16_f32(q3, xn + loff + 64, vdupq_n_f32(0.0f)));
                blk_acc += static_cast<float>(sc_p[is + 6]) * hsum_f32x4(dot_s8x16_f32(q4, xn + loff + 96, vdupq_n_f32(0.0f)));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            for (int is = 0; is < 2; ++is) {
                const int loff = is * 16;
                const __m128i qlo0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql_p + loff));
                const __m128i qlo1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql_p + 32 + loff));
                const __m128i qhi  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh_p + loff));
                const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qlo0, mask_lo), _mm_slli_epi16(_mm_and_si128(qhi, mask3), 4)), off32);
                const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qlo1, mask_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhi, 2), mask3), 4)), off32);
                const __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlo0, 4), mask_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhi, 4), mask3), 4)), off32);
                const __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qlo1, 4), mask_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhi, 6), mask3), 4)), off32);
                blk_acc += static_cast<float>(sc_p[is + 0]) * hsum_f32x8(dot_s8x16_f32_avx2(q1, xn + loff +  0, _mm256_setzero_ps()));
                blk_acc += static_cast<float>(sc_p[is + 2]) * hsum_f32x8(dot_s8x16_f32_avx2(q2, xn + loff + 32, _mm256_setzero_ps()));
                blk_acc += static_cast<float>(sc_p[is + 4]) * hsum_f32x8(dot_s8x16_f32_avx2(q3, xn + loff + 64, _mm256_setzero_ps()));
                blk_acc += static_cast<float>(sc_p[is + 6]) * hsum_f32x8(dot_s8x16_f32_avx2(q4, xn + loff + 96, _mm256_setzero_ps()));
            }
#else
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const uint8_t qlo0 = ql_p[l];
                const uint8_t qlo1 = ql_p[l + 32];
                const uint8_t qhi  = qh_p[l];
                const int q1 = static_cast<int>((qlo0 & 0x0Fu) | (((qhi >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((qlo1 & 0x0Fu) | (((qhi >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((qlo0 >> 4)    | (((qhi >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((qlo1 >> 4)    | (((qhi >> 6) & 3u) << 4)) - 32;
                blk_acc += static_cast<float>(sc_p[is + 0] * q1) * xn[l +  0] +
                           static_cast<float>(sc_p[is + 2] * q2) * xn[l + 32] +
                           static_cast<float>(sc_p[is + 4] * q3) * xn[l + 64] +
                           static_cast<float>(sc_p[is + 6] * q4) * xn[l + 96];
            }
#endif
        }
        sum += d * blk_acc;
    }
    return sum;
}

inline float dot_iq4_nl(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 32;
    float sum = 0.0f;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const int8x16_t  lut     = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i lut     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * 18u;
        const float    d  = fp16_to_f32(rd_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const float*   xb = x + static_cast<size_t>(b) * 32u;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint8x16_t raw = vld1q_u8(qs);
        const int8x16_t  q0  = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
        const int8x16_t  q1  = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        float32x4_t acc = dot_s8x16_f32(q0, xb, vdupq_n_f32(0.0f));
        acc = dot_s8x16_f32(q1, xb + 16, acc);
        sum += d * hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i q0  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
        const __m128i q1  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        __m256 acc = dot_s8x16_f32_avx2(q0, xb, _mm256_setzero_ps());
        acc = dot_s8x16_f32_avx2(q1, xb + 16, acc);
        sum += d * hsum_f32x8(acc);
#else
        float s0 = 0.0f, s1 = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s0 += static_cast<float>(kValuesIq4Nl[qs[j] & 0x0Fu]) * xb[j];
            s1 += static_cast<float>(kValuesIq4Nl[qs[j] >> 4])    * xb[j + 16];
        }
        sum += d * (s0 + s1);
#endif
    }
    return sum;
}

inline float dot_iq4_xs(const uint8_t* row, const float* x, int K) noexcept {
    const int nb = K / 256;
    float sum = 0.0f;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const int8x16_t  lut     = vld1q_s8(kValuesIq4Nl);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i lut     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIq4Nl));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp       = row + static_cast<size_t>(b) * 136u;
        const float    d        = fp16_to_f32(rd_u16_le(bp));
        const uint16_t scales_h = rd_u16_le(bp + 2);
        const uint8_t* scales_l = bp + 4;
        const uint8_t* qs       = bp + 8;
        const float*   xb       = x + static_cast<size_t>(b) * 256u;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                           static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
            const float    dl  = d * static_cast<float>(ls - 32);
            const uint8_t* q   = qs + ib * 16;
            const float*   xib = xb + ib * 32;
#if defined(__ARM_NEON) && defined(__aarch64__)
            const uint8x16_t raw = vld1q_u8(q);
            const int8x16_t  q0  = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
            const int8x16_t  q1  = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
            float32x4_t acc = dot_s8x16_f32(q0, xib, vdupq_n_f32(0.0f));
            acc = dot_s8x16_f32(q1, xib + 16, acc);
            sum += dl * hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            const __m128i q0  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
            const __m128i q1  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            __m256 acc = dot_s8x16_f32_avx2(q0, xib, _mm256_setzero_ps());
            acc = dot_s8x16_f32_avx2(q1, xib + 16, acc);
            sum += dl * hsum_f32x8(acc);
#else
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = 0; j < 16; ++j) {
                s0 += static_cast<float>(kValuesIq4Nl[q[j] & 0x0Fu]) * xib[j];
                s1 += static_cast<float>(kValuesIq4Nl[q[j] >> 4])    * xib[j + 16];
            }
            sum += dl * (s0 + s1);
#endif
        }
    }
    return sum;
}

inline float dot_mlx_affine_row(const uint8_t*              w_row,
                                const io::MlxAffineQuantMeta& meta,
                                size_t                      row_idx,
                                const float*                x,
                                int                         K) noexcept {
    const int    bits     = meta.bits;
    const int    gs       = meta.group_size;
    const size_t n_groups = static_cast<size_t>(K / gs);
    const DType  sdt      = meta.scale_dtype;
    auto rd_sb = [&](const std::vector<uint8_t>& buf, size_t idx) -> float {
        if (sdt == DType::BF16) return bf16_to_f32(rd_u16_le(buf.data() + idx * 2u));
        if (sdt == DType::F16)  return fp16_to_f32(rd_u16_le(buf.data() + idx * 2u));
        float v = 0.0f;
        std::memcpy(&v, buf.data() + idx * 4u, 4u);
        return v;
    };

    float sum = 0.0f;
#ifdef __ARM_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
#endif
    for (size_t g = 0; g < n_groups; ++g) {
        const float  sc = rd_sb(meta.scales, row_idx * n_groups + g);
        const float  bi = rd_sb(meta.biases, row_idx * n_groups + g);
        const size_t k0 = g * static_cast<size_t>(gs);
        const float* xg = x + k0;
        if (bits == 8) {
            const uint8_t* wg = w_row + k0;
            float dot = 0.0f, xs = 0.0f;
            int j = 0;
#ifdef __ARM_NEON
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (; j + 15 < gs; j += 16) {
                acc = dot_u8x16_f32(vld1q_u8(wg + j), xg + j, acc);
                xs += sum16_f32(xg + j);
            }
            dot = hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 acc = _mm256_setzero_ps();
            for (; j + 15 < gs; j += 16) {
                acc = dot_u8x16_f32_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wg + j)), xg + j, acc);
                xs += sum16_f32_avx2(xg + j);
            }
            dot = hsum_f32x8(acc);
#endif
            for (; j < gs; ++j) {
                dot += static_cast<float>(wg[j]) * xg[j];
                xs  += xg[j];
            }
            sum += sc * dot + bi * xs;
        } else {
            const uint8_t* wg = w_row + (k0 >> 1);
            float dot = 0.0f, xs = 0.0f;
            int j = 0;
#ifdef __ARM_NEON
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (; j + 31 < gs; j += 32) {
                const uint8x16_t raw = vld1q_u8(wg + (j >> 1));
                const uint8x16_t lo  = vandq_u8(raw, mask_lo);
                const uint8x16_t hi  = vshrq_n_u8(raw, 4);
                const uint8x16x2_t zipped = vzipq_u8(lo, hi);
                acc = dot_u8x16_f32(zipped.val[0], xg + j,      acc);
                acc = dot_u8x16_f32(zipped.val[1], xg + j + 16, acc);
                xs += sum16_f32(xg + j) + sum16_f32(xg + j + 16);
            }
            dot = hsum_f32x4(acc);
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 acc = _mm256_setzero_ps();
            for (; j + 31 < gs; j += 32) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wg + (j >> 1)));
                const __m128i lo  = _mm_and_si128(raw, mask_lo);
                const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
                const __m128i z0  = _mm_unpacklo_epi8(lo, hi);
                const __m128i z1  = _mm_unpackhi_epi8(lo, hi);
                acc = dot_u8x16_f32_avx2(z0, xg + j,      acc);
                acc = dot_u8x16_f32_avx2(z1, xg + j + 16, acc);
                xs += sum16_f32_avx2(xg + j) + sum16_f32_avx2(xg + j + 16);
            }
            dot = hsum_f32x8(acc);
#endif
            for (; j < gs; j += 2) {
                const uint8_t bv = wg[j >> 1];
                dot += static_cast<float>(bv & 0x0Fu) * xg[j] + static_cast<float>(bv >> 4) * xg[j + 1];
                xs  += xg[j] + xg[j + 1];
            }
            sum += sc * dot + bi * xs;
        }
    }
    return sum;
}

inline float dot_quant_row(DType                         dtype,
                           const uint8_t*                row,
                           const io::MlxAffineQuantMeta& mlx_affine,
                           size_t                        row_idx,
                           const float*                  x,
                           int                           K) noexcept {
    if (mlx_affine.enabled) {
        return dot_mlx_affine_row(row, mlx_affine, row_idx, x, K);
    }
    switch (dtype) {
        case DType::F16:    return dot_f16(row, x, K);
        case DType::BF16:   return dot_bf16(row, x, K);
        case DType::Q8_0:   return dot_q8_0(row, x, K);
        case DType::Q4_0:   return dot_q4_0(row, x, K);
        case DType::Q4_1:   return dot_q4_1(row, x, K);
        case DType::Q5_0:   return dot_q5_0(row, x, K);
        case DType::Q5_1:   return dot_q5_1(row, x, K);
        case DType::Q2_K:   return dot_q2_k(row, x, K);
        case DType::Q3_K:   return dot_q3_k(row, x, K);
        case DType::Q4_K:   return dot_q4_k(row, x, K);
        case DType::Q5_K:   return dot_q5_k(row, x, K);
        case DType::Q6_K:   return dot_q6_k(row, x, K);
        case DType::IQ4_NL: return dot_iq4_nl(row, x, K);
        case DType::IQ4_XS: return dot_iq4_xs(row, x, K);
        default:            return 0.0f;
    }
}

// Fast single-row dequantization into an L1-resident FP32 buffer for M >= 4 Prefill GEMM reuse.
inline void dequant_quant_row_f32(DType                         dtype,
                                  const uint8_t*                row,
                                  const io::MlxAffineQuantMeta& mlx_affine,
                                  size_t                        row_idx,
                                  float*                        dst,
                                  int                           K) noexcept {
    if (mlx_affine.enabled) {
        const int    bits     = mlx_affine.bits;
        const int    gs       = mlx_affine.group_size;
        const size_t n_groups = static_cast<size_t>(K / gs);
        const DType  sdt      = mlx_affine.scale_dtype;
        auto rd_sb = [&](const std::vector<uint8_t>& buf, size_t idx) -> float {
            if (sdt == DType::BF16) return bf16_to_f32(rd_u16_le(buf.data() + idx * 2u));
            if (sdt == DType::F16)  return fp16_to_f32(rd_u16_le(buf.data() + idx * 2u));
            float v = 0.0f;
            std::memcpy(&v, buf.data() + idx * 4u, 4u);
            return v;
        };
        for (size_t g = 0; g < n_groups; ++g) {
            const float  sc = rd_sb(mlx_affine.scales, row_idx * n_groups + g);
            const float  bi = rd_sb(mlx_affine.biases, row_idx * n_groups + g);
            const size_t k0 = g * static_cast<size_t>(gs);
            float* dg = dst + k0;
            if (bits == 8) {
                const uint8_t* wg = row + k0;
                for (int j = 0; j < gs; ++j) dg[j] = sc * static_cast<float>(wg[j]) + bi;
            } else {
                const uint8_t* wg = row + (k0 >> 1);
                for (int j = 0; j < gs; j += 2) {
                    const uint8_t bv = wg[j >> 1];
                    dg[j + 0] = sc * static_cast<float>(bv & 0x0Fu) + bi;
                    dg[j + 1] = sc * static_cast<float>(bv >> 4) + bi;
                }
            }
        }
        return;
    }
    switch (dtype) {
        case DType::F16: {
            for (int k = 0; k < K; ++k) dst[k] = fp16_to_f32(rd_u16_le(row + static_cast<size_t>(k) * 2u));
            return;
        }
        case DType::BF16: {
            for (int k = 0; k < K; ++k) dst[k] = bf16_to_f32(rd_u16_le(row + static_cast<size_t>(k) * 2u));
            return;
        }
        case DType::Q8_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 34u;
                const float    d  = fp16_to_f32(rd_u16_le(bp));
                const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
                float*         db = dst + static_cast<size_t>(b) * 32u;
                for (int i = 0; i < 32; ++i) db[i] = static_cast<float>(qs[i]) * d;
            }
            return;
        }
        case DType::Q4_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 18u;
                const float    d  = fp16_to_f32(rd_u16_le(bp));
                const uint8_t* qs = bp + 2;
                float*         db = dst + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    db[j]      = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                    db[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                }
            }
            return;
        }
        case DType::Q4_1: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 20u;
                const float    d  = fp16_to_f32(rd_u16_le(bp));
                const float    m  = fp16_to_f32(rd_u16_le(bp + 2));
                const uint8_t* qs = bp + 4;
                float*         db = dst + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    db[j]      = static_cast<float>(qs[j] & 0x0Fu) * d + m;
                    db[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
                }
            }
            return;
        }
        case DType::Q5_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 22u;
                const float    d  = fp16_to_f32(rd_u16_le(bp));
                const uint32_t qh = rd_u32_le(bp + 2);
                const uint8_t* qs = bp + 6;
                float*         db = dst + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    const uint32_t xh0 = ((qh >> j) & 1u) << 4;
                    const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    db[j]      = static_cast<float>(static_cast<int>((qs[j] & 0x0Fu) | xh0) - 16) * d;
                    db[j + 16] = static_cast<float>(static_cast<int>((qs[j] >> 4) | xh1) - 16) * d;
                }
            }
            return;
        }
        case DType::Q5_1: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 24u;
                const float    d  = fp16_to_f32(rd_u16_le(bp));
                const float    m  = fp16_to_f32(rd_u16_le(bp + 2));
                const uint32_t qh = rd_u32_le(bp + 4);
                const uint8_t* qs = bp + 8;
                float*         db = dst + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    const uint32_t xh0 = ((qh >> j) & 1u) << 4;
                    const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    db[j]      = static_cast<float>((qs[j] & 0x0Fu) | xh0) * d + m;
                    db[j + 16] = static_cast<float>((qs[j] >> 4) | xh1) * d + m;
                }
            }
            return;
        }
        case DType::Q2_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp     = row + static_cast<size_t>(b) * 84u;
                const uint8_t* scales = bp;
                const uint8_t* qs     = bp + 16;
                const float    d      = fp16_to_f32(rd_u16_le(bp + 80));
                const float    dmin   = fp16_to_f32(rd_u16_le(bp + 82));
                float*         db     = dst + static_cast<size_t>(b) * 256u;
                int is = 0;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t* q = qs + n_half * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t sc0 = scales[is++];
                        const float dl0 = d * static_cast<float>(sc0 & 0x0Fu), ml0 = dmin * static_cast<float>(sc0 >> 4);
                        for (int l = 0; l < 16; ++l) db[l] = dl0 * static_cast<float>((q[l] >> shift) & 3u) - ml0;
                        db += 16;
                        const uint8_t sc1 = scales[is++];
                        const float dl1 = d * static_cast<float>(sc1 & 0x0Fu), ml1 = dmin * static_cast<float>(sc1 >> 4);
                        for (int l = 0; l < 16; ++l) db[l] = dl1 * static_cast<float>((q[l + 16] >> shift) & 3u) - ml1;
                        db += 16;
                        shift += 2;
                    }
                }
            }
            return;
        }
        case DType::Q3_K: {
            const int nb = K / 256;
            constexpr uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp     = row + static_cast<size_t>(b) * 110u;
                const uint8_t* hm     = bp;
                const uint8_t* qs     = bp + 32;
                const uint8_t* sc_raw = bp + 96;
                const float    d_all  = fp16_to_f32(rd_u16_le(bp + 108));
                uint32_t aux[4] = {rd_u32_le(sc_raw + 0), rd_u32_le(sc_raw + 4), rd_u32_le(sc_raw + 8), 0u};
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                uint8_t scales[16];
                std::memcpy(scales, aux, 16);
                float* db = dst + static_cast<size_t>(b) * 256u;
                int is = 0;
                uint8_t m = 1u;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t* q = qs + n_half * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const float dl0 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            db[l] = dl0 * static_cast<float>(static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        }
                        db += 16;
                        const float dl1 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            db[l] = dl1 * static_cast<float>(static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        }
                        db += 16;
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            return;
        }
        case DType::Q4_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp     = row + static_cast<size_t>(b) * 144u;
                const float    d      = fp16_to_f32(rd_u16_le(bp));
                const float    dmin   = fp16_to_f32(rd_u16_le(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qs     = bp + 16;
                float*         db     = dst + static_cast<size_t>(b) * 256u;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * g + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * g + 1, scales, sc1, m1);
                    const float d0 = d * static_cast<float>(sc0), min0 = dmin * static_cast<float>(m0);
                    const float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
                    const uint8_t* qg  = qs + g * 32;
                    float*         db0 = db + (2 * g + 0) * 32;
                    float*         db1 = db + (2 * g + 1) * 32;
                    for (int l = 0; l < 32; ++l) {
                        db0[l] = d0 * static_cast<float>(qg[l] & 0x0Fu) - min0;
                        db1[l] = d1 * static_cast<float>(qg[l] >> 4)    - min1;
                    }
                }
            }
            return;
        }
        case DType::Q5_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp     = row + static_cast<size_t>(b) * 176u;
                const float    d      = fp16_to_f32(rd_u16_le(bp));
                const float    dmin   = fp16_to_f32(rd_u16_le(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qh     = bp + 16;
                const uint8_t* qs     = bp + 48;
                float*         db     = dst + static_cast<size_t>(b) * 256u;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * g + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * g + 1, scales, sc1, m1);
                    const float d0 = d * static_cast<float>(sc0), min0 = dmin * static_cast<float>(m0);
                    const float d1 = d * static_cast<float>(sc1), min1 = dmin * static_cast<float>(m1);
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
                    const uint8_t u2 = static_cast<uint8_t>(1u << (2 * g + 1));
                    const uint8_t* qg  = qs + g * 32;
                    float*         db0 = db + (2 * g + 0) * 32;
                    float*         db1 = db + (2 * g + 1) * 32;
                    for (int l = 0; l < 32; ++l) {
                        db0[l] = d0 * static_cast<float>(static_cast<uint32_t>(qg[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min0;
                        db1[l] = d1 * static_cast<float>(static_cast<uint32_t>(qg[l] >> 4)    + ((qh[l] & u2) ? 16u : 0u)) - min1;
                    }
                }
            }
            return;
        }
        case DType::Q6_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 210u;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float    d  = fp16_to_f32(rd_u16_le(bp + 208));
                float*         db = dst + static_cast<size_t>(b) * 256u;
                for (int blk = 0; blk < 2; ++blk) {
                    const uint8_t* ql_p = ql + blk * 64;
                    const uint8_t* qh_p = qh + blk * 32;
                    const int8_t*  sc_p = sc + blk * 8;
                    float*         dn   = db + blk * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4;
                        const uint8_t qlo0 = ql_p[l], qlo1 = ql_p[l + 32], qhi = qh_p[l];
                        const int q1 = static_cast<int>((qlo0 & 0x0Fu) | (((qhi >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((qlo1 & 0x0Fu) | (((qhi >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((qlo0 >> 4)    | (((qhi >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((qlo1 >> 4)    | (((qhi >> 6) & 3u) << 4)) - 32;
                        dn[l +  0] = d * static_cast<float>(sc_p[is + 0] * q1);
                        dn[l + 32] = d * static_cast<float>(sc_p[is + 2] * q2);
                        dn[l + 64] = d * static_cast<float>(sc_p[is + 4] * q3);
                        dn[l + 96] = d * static_cast<float>(sc_p[is + 6] * q4);
                    }
                }
            }
            return;
        }
        case DType::IQ4_NL: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + static_cast<size_t>(b) * 18u;
                const float    d  = fp16_to_f32(rd_u16_le(bp));
                const uint8_t* qs = bp + 2;
                float*         db = dst + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    db[j]      = static_cast<float>(kValuesIq4Nl[qs[j] & 0x0Fu]) * d;
                    db[j + 16] = static_cast<float>(kValuesIq4Nl[qs[j] >> 4])    * d;
                }
            }
            return;
        }
        case DType::IQ4_XS: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp       = row + static_cast<size_t>(b) * 136u;
                const float    d        = fp16_to_f32(rd_u16_le(bp));
                const uint16_t scales_h = rd_u16_le(bp + 2);
                const uint8_t* scales_l = bp + 4;
                const uint8_t* qs       = bp + 8;
                float*         db       = dst + static_cast<size_t>(b) * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                   static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
                    const float    dl  = d * static_cast<float>(ls - 32);
                    const uint8_t* q   = qs + ib * 16;
                    float*         dib = db + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        dib[j]      = static_cast<float>(kValuesIq4Nl[q[j] & 0x0Fu]) * dl;
                        dib[j + 16] = static_cast<float>(kValuesIq4Nl[q[j] >> 4])    * dl;
                    }
                }
            }
            return;
        }
        default:
            std::memset(dst, 0, static_cast<size_t>(K) * sizeof(float));
            return;
    }
}

// ============================================================================
// Universal Q8_1 Activation Quantization & Native Integer-SIMD Dot / Micro-Kernel
// Supports AVX2+FMA (_mm256_maddubs_epi16 + _mm256_madd_epi16) on x86_64 and
// ARM64 NEON (vdotq_s32 / vmull_s8+vpadalq_s16) for Q8_0, Q4_0, Q5_0, Q4_K, Q6_K.
// ============================================================================
struct QuantizedActQ8_1 {
    int                 M      = 0;
    int                 K      = 0;
    int                 nb     = 0; // K / 32
    std::vector<int8_t> qs_raw;
    int8_t*             qs     = nullptr; // 64B-aligned [M, K]
    std::vector<float>  d;                // [M, nb]
    std::vector<float>  s;                // [M, nb]     = d * sum(q[0..31])
    std::vector<float>  s16;              // [M, nb * 2] = d * sum(q[0..15]), d * sum(q[16..31])

    void resize(int m, int k) {
        M  = m;
        K  = k;
        nb = k / 32;
        const size_t q_need = static_cast<size_t>(M) * static_cast<size_t>(K) + 64u;
        if (qs_raw.size() < q_need) qs_raw.resize(q_need);
        const uintptr_t addr    = reinterpret_cast<uintptr_t>(qs_raw.data());
        const uintptr_t aligned = (addr + 63u) & ~static_cast<uintptr_t>(63u);
        qs                      = reinterpret_cast<int8_t*>(aligned);
        const size_t nb_tot     = static_cast<size_t>(M) * static_cast<size_t>(nb);
        if (d.size() < nb_tot) d.resize(nb_tot);
        if (s.size() < nb_tot) s.resize(nb_tot);
        if (s16.size() < nb_tot * 2u) s16.resize(nb_tot * 2u);
    }
};

inline bool dtype_supports_q8_1_dot(DType dt, int K) noexcept {
    if (K <= 0) return false;
    switch (dt) {
        case DType::Q8_0:
        case DType::Q4_0:
        case DType::Q5_0:
            return (K & 31) == 0;
        case DType::Q4_K:
        case DType::Q6_K:
            return (K & 255) == 0;
        default:
            return false;
    }
}

inline void quantize_row_f32_to_q8_1(const float* x,
                                     int          K,
                                     int8_t*      qs,
                                     float*       d_out,
                                     float*       s_out,
                                     float*       s16_out) noexcept {
    const int nb = K >> 5;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256  sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v127      = _mm256_set1_epi32(127);
    const __m256i vn127     = _mm256_set1_epi32(-127);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (static_cast<size_t>(b) << 5);
        const __m256 f0 = _mm256_loadu_ps(xb +  0);
        const __m256 f1 = _mm256_loadu_ps(xb +  8);
        const __m256 f2 = _mm256_loadu_ps(xb + 16);
        const __m256 f3 = _mm256_loadu_ps(xb + 24);

        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, f0), _mm256_andnot_ps(sign_mask, f1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, f2), _mm256_andnot_ps(sign_mask, f3));
        __m256 mv  = _mm256_max_ps(m01, m23);
        __m128 m4  = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4         = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4         = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        const float d    = amax * (1.0f / 127.0f);
        const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const __m256 vid = _mm256_set1_ps(id);

        const __m256i i0 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f0, vid)), v127), vn127);
        const __m256i i1 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f1, vid)), v127), vn127);
        const __m256i i2 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f2, vid)), v127), vn127);
        const __m256i i3 = _mm256_max_epi32(_mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f3, vid)), v127), vn127);

        const __m128i lo0 = _mm256_castsi256_si128(i0), hi0 = _mm256_extracti128_si256(i0, 1);
        const __m128i lo1 = _mm256_castsi256_si128(i1), hi1 = _mm256_extracti128_si256(i1, 1);
        const __m128i lo2 = _mm256_castsi256_si128(i2), hi2 = _mm256_extracti128_si256(i2, 1);
        const __m128i lo3 = _mm256_castsi256_si128(i3), hi3 = _mm256_extracti128_si256(i3, 1);

        const __m128i q0 = _mm_packs_epi16(_mm_packs_epi32(lo0, hi0), _mm_packs_epi32(lo1, hi1));
        const __m128i q1 = _mm_packs_epi16(_mm_packs_epi32(lo2, hi2), _mm_packs_epi32(lo3, hi3));
        int8_t* qdst     = qs + (static_cast<size_t>(b) << 5);
        _mm_store_si128(reinterpret_cast<__m128i*>(qdst +  0), q0);
        _mm_store_si128(reinterpret_cast<__m128i*>(qdst + 16), q1);

        const __m128i s0_4 = _mm_add_epi32(_mm_add_epi32(lo0, hi0), _mm_add_epi32(lo1, hi1));
        const __m128i s1_4 = _mm_add_epi32(_mm_add_epi32(lo2, hi2), _mm_add_epi32(lo3, hi3));
        const __m128i h0_2 = _mm_add_epi32(s0_4, _mm_srli_si128(s0_4, 8));
        const int     sum0 = _mm_cvtsi128_si32(_mm_add_epi32(h0_2, _mm_srli_si128(h0_2, 4)));
        const __m128i h1_2 = _mm_add_epi32(s1_4, _mm_srli_si128(s1_4, 8));
        const int     sum1 = _mm_cvtsi128_si32(_mm_add_epi32(h1_2, _mm_srli_si128(h1_2, 4)));

        d_out[b]           = d;
        const float ds0    = d * static_cast<float>(sum0);
        const float ds1    = d * static_cast<float>(sum1);
        s16_out[2 * b + 0] = ds0;
        s16_out[2 * b + 1] = ds1;
        s_out[b]           = ds0 + ds1;
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const int32x4_t v127  = vdupq_n_s32(127);
    const int32x4_t vn127 = vdupq_n_s32(-127);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (static_cast<size_t>(b) << 5);
        const float32x4_t f0 = vld1q_f32(xb +  0), f1 = vld1q_f32(xb +  4);
        const float32x4_t f2 = vld1q_f32(xb +  8), f3 = vld1q_f32(xb + 12);
        const float32x4_t f4 = vld1q_f32(xb + 16), f5 = vld1q_f32(xb + 20);
        const float32x4_t f6 = vld1q_f32(xb + 24), f7 = vld1q_f32(xb + 28);
        const float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1)), vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3)));
        const float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5)), vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7)));
        const float amax     = vmaxvq_f32(vmaxq_f32(m0, m1));
        const float d        = amax * (1.0f / 127.0f);
        const float id       = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float32x4_t vid = vdupq_n_f32(id);

        const int32x4_t i0 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f0, vid)), v127), vn127);
        const int32x4_t i1 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f1, vid)), v127), vn127);
        const int32x4_t i2 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f2, vid)), v127), vn127);
        const int32x4_t i3 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f3, vid)), v127), vn127);
        const int32x4_t i4 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f4, vid)), v127), vn127);
        const int32x4_t i5 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f5, vid)), v127), vn127);
        const int32x4_t i6 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f6, vid)), v127), vn127);
        const int32x4_t i7 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_f32(f7, vid)), v127), vn127);

        const int8x16_t q0 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                         vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
        const int8x16_t q1 = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5))),
                                         vqmovn_s16(vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7))));
        int8_t* qdst       = qs + (static_cast<size_t>(b) << 5);
        vst1q_s8(qdst +  0, q0);
        vst1q_s8(qdst + 16, q1);

        const int sum0     = vaddvq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3)));
        const int sum1     = vaddvq_s32(vaddq_s32(vaddq_s32(i4, i5), vaddq_s32(i6, i7)));
        d_out[b]           = d;
        const float ds0    = d * static_cast<float>(sum0);
        const float ds1    = d * static_cast<float>(sum1);
        s16_out[2 * b + 0] = ds0;
        s16_out[2 * b + 1] = ds1;
        s_out[b]           = ds0 + ds1;
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (static_cast<size_t>(b) << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t* qdst   = qs + (static_cast<size_t>(b) << 5);
        int sum0 = 0, sum1 = 0;
        for (int i = 0; i < 16; ++i) {
            const int q = std::clamp(static_cast<int>(std::lround(xb[i] * id)), -127, 127);
            qdst[i] = static_cast<int8_t>(q);
            sum0 += q;
        }
        for (int i = 16; i < 32; ++i) {
            const int q = std::clamp(static_cast<int>(std::lround(xb[i] * id)), -127, 127);
            qdst[i] = static_cast<int8_t>(q);
            sum1 += q;
        }
        d_out[b]           = d;
        const float ds0    = d * static_cast<float>(sum0);
        const float ds1    = d * static_cast<float>(sum1);
        s16_out[2 * b + 0] = ds0;
        s16_out[2 * b + 1] = ds1;
        s_out[b]           = ds0 + ds1;
    }
#endif
}

inline void quantize_matrix_f32_to_q8_1(const float*     x,
                                        int              M,
                                        int              x_stride,
                                        int              K,
                                        QuantizedActQ8_1& out) {
    out.resize(M, K);
    const int nb = out.nb;
    auto run_m = [&](int64_t mb, int64_t me) {
        for (int m = static_cast<int>(mb); m < static_cast<int>(me); ++m) {
            quantize_row_f32_to_q8_1(
                x + static_cast<size_t>(m) * static_cast<size_t>(x_stride),
                K,
                out.qs + static_cast<size_t>(m) * static_cast<size_t>(K),
                out.d.data() + static_cast<size_t>(m) * static_cast<size_t>(nb),
                out.s.data() + static_cast<size_t>(m) * static_cast<size_t>(nb),
                out.s16.data() + static_cast<size_t>(m) * static_cast<size_t>(nb) * 2u);
        }
    };
    auto& pool = CpuThreadPool::instance();
    if (pool.num_threads() > 1 && M >= 4 && static_cast<int64_t>(M) * K >= 16384) {
        const int64_t grain = std::max<int64_t>(1, M / std::max(1, pool.num_threads() * 2));
        pool.parallel_for(0, M, grain, run_m);
    } else {
        run_m(0, M);
    }
}

#if defined(__ARM_NEON)
inline int32x4_t neon_dot_s8x16(int32x4_t acc, int8x16_t a, int8x16_t b) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
}
#endif

// ---- Decode Multi-Row (NR = 1..4) Integer-SIMD Dot-Products sharing L1d-resident x_q8 ----
template <int NR>
inline void dot_q8_0_q8_1_nr(const uint8_t* w_base,
                             size_t         row_bytes,
                             const int8_t*  qx_row,
                             const float*   xd_row,
                             int            K,
                             float          out[NR]) noexcept {
    const int nb = K >> 5;
    const uint8_t* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = w_base + static_cast<size_t>(r) * row_bytes;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(b) << 5)));
        const float   dx = xd_row[b];
        const size_t  bo = static_cast<size_t>(b) * 34u;
        for (int r = 0; r < NR; ++r) {
            const uint8_t* bp = rp[r] + bo;
            const float    dw = fp16_to_f32(rd_u16_le(bp));
            const __m256i  qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2));
            const __m256i  aw = _mm256_sign_epi8(qw, qw);
            const __m256i  sx = _mm256_sign_epi8(qx, qw);
            const __m256i  p16 = _mm256_maddubs_epi16(aw, sx);
            const __m256i  p32 = _mm256_madd_epi16(p16, ones16);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), acc[r]);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x8(acc[r]);
#elif defined(__ARM_NEON)
    float32x4_t acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const int8_t* xb = qx_row + (static_cast<size_t>(b) << 5);
        const int8x16_t qx0 = vld1q_s8(xb +  0);
        const int8x16_t qx1 = vld1q_s8(xb + 16);
        const float     dx  = xd_row[b];
        const size_t    bo  = static_cast<size_t>(b) * 34u;
        for (int r = 0; r < NR; ++r) {
            const uint8_t* bp = rp[r] + bo;
            const float    dw = fp16_to_f32(rd_u16_le(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            int32x4_t d32 = neon_dot_s8x16(vdupq_n_s32(0), vld1q_s8(qs), qx0);
            d32           = neon_dot_s8x16(d32, vld1q_s8(qs + 16), qx1);
            acc[r]        = vmlaq_n_f32(acc[r], vcvtq_f32_s32(d32), dw * dx);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x4(acc[r]);
#else
    for (int r = 0; r < NR; ++r) {
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = rp[r] + static_cast<size_t>(b) * 34u;
            const float    dw = fp16_to_f32(rd_u16_le(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            const int8_t*  xb = qx_row + (static_cast<size_t>(b) << 5);
            int dot = 0;
            for (int i = 0; i < 32; ++i) dot += static_cast<int>(qs[i]) * static_cast<int>(xb[i]);
            sum += (dw * xd_row[b]) * static_cast<float>(dot);
        }
        out[r] = sum;
    }
#endif
}

template <int NR>
inline void dot_q4_0_q8_1_nr(const uint8_t* w_base,
                             size_t         row_bytes,
                             const int8_t*  qx_row,
                             const float*   xd_row,
                             const float*   xs_row,
                             int            K,
                             float          out[NR]) noexcept {
    const int nb = K >> 5;
    const uint8_t* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = w_base + static_cast<size_t>(r) * row_bytes;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256 acc[NR];
    float  bacc[NR];
    for (int r = 0; r < NR; ++r) { acc[r] = _mm256_setzero_ps(); bacc[r] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const __m256i qx  = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(b) << 5)));
        const float   dx  = xd_row[b];
        const float   m8s = -8.0f * xs_row[b];
        const size_t  bo  = static_cast<size_t>(b) * 18u;
        for (int r = 0; r < NR; ++r) {
            const uint8_t* bp  = rp[r] + bo;
            const float    dw  = fp16_to_f32(rd_u16_le(bp));
            const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
            const __m256i  qw  = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
            const __m256i  p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
            acc[r]             = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), acc[r]);
            bacc[r]           += dw * m8s;
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x8(acc[r]) + bacc[r];
#elif defined(__ARM_NEON)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t  off8   = vdupq_n_s8(8);
    float32x4_t acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const int8_t*   xb  = qx_row + (static_cast<size_t>(b) << 5);
        const int8x16_t qx0 = vld1q_s8(xb +  0);
        const int8x16_t qx1 = vld1q_s8(xb + 16);
        const float     dx  = xd_row[b];
        const size_t    bo  = static_cast<size_t>(b) * 18u;
        for (int r = 0; r < NR; ++r) {
            const uint8_t*   bp  = rp[r] + bo;
            const float      dw  = fp16_to_f32(rd_u16_le(bp));
            const uint8x16_t raw = vld1q_u8(bp + 2);
            const int8x16_t  q0  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), off8);
            const int8x16_t  q1  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), off8);
            int32x4_t d32 = neon_dot_s8x16(vdupq_n_s32(0), q0, qx0);
            d32           = neon_dot_s8x16(d32, q1, qx1);
            acc[r]        = vmlaq_n_f32(acc[r], vcvtq_f32_s32(d32), dw * dx);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x4(acc[r]);
#else
    (void)xs_row;
    for (int r = 0; r < NR; ++r) {
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = rp[r] + static_cast<size_t>(b) * 18u;
            const float    dw = fp16_to_f32(rd_u16_le(bp));
            const uint8_t* qs = bp + 2;
            const int8_t*  xb = qx_row + (static_cast<size_t>(b) << 5);
            int dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += (static_cast<int>(qs[j] & 0x0Fu) - 8) * static_cast<int>(xb[j]) +
                       (static_cast<int>(qs[j] >> 4)    - 8) * static_cast<int>(xb[j + 16]);
            }
            sum += (dw * xd_row[b]) * static_cast<float>(dot);
        }
        out[r] = sum;
    }
#endif
}

template <int NR>
inline void dot_q5_0_q8_1_nr(const uint8_t* w_base,
                             size_t         row_bytes,
                             const int8_t*  qx_row,
                             const float*   xd_row,
                             const float*   xs_row,
                             int            K,
                             float          out[NR]) noexcept {
    const int nb = K >> 5;
    const uint8_t* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = w_base + static_cast<size_t>(r) * row_bytes;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16     = _mm256_set1_epi16(1);
    const __m256i mask0f     = _mm256_set1_epi8(0x0F);
    const __m256i mask16     = _mm256_set1_epi8(16);
    const __m256i bitmask_q5 = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i shuf_q5 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    __m256 acc[NR];
    float  bacc[NR];
    for (int r = 0; r < NR; ++r) { acc[r] = _mm256_setzero_ps(); bacc[r] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const __m256i qx   = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(b) << 5)));
        const float   dx   = xd_row[b];
        const float   m16s = -16.0f * xs_row[b];
        const size_t  bo   = static_cast<size_t>(b) * 22u;
        for (int r = 0; r < NR; ++r) {
            const uint8_t* bp  = rp[r] + bo;
            const float    dw  = fp16_to_f32(rd_u16_le(bp));
            const uint32_t qh  = rd_u32_le(bp + 2);
            const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
            const __m256i  qlo = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
            const __m256i  mb  = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_q5);
            const __m256i  hi  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(mb, bitmask_q5), bitmask_q5), mask16);
            const __m256i  qw  = _mm256_or_si256(qlo, hi); // unsigned u8 in [0..31]
            const __m256i  p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16);
            acc[r]             = _mm256_fmadd_ps(_mm256_set1_ps(dw * dx), _mm256_cvtepi32_ps(p32), acc[r]);
            bacc[r]           += dw * m16s;
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x8(acc[r]) + bacc[r];
#elif defined(__ARM_NEON)
    static const uint8_t kBitMaskArr[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bit_mask = vld1q_u8(kBitMaskArr);
    const uint8x16_t mask0f   = vdupq_n_u8(0x0Fu);
    const uint8x16_t bit16    = vdupq_n_u8(16u);
    const int8x16_t  off16    = vdupq_n_s8(16);
    float32x4_t acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const int8_t*   xb  = qx_row + (static_cast<size_t>(b) << 5);
        const int8x16_t qx0 = vld1q_s8(xb +  0);
        const int8x16_t qx1 = vld1q_s8(xb + 16);
        const float     dx  = xd_row[b];
        const size_t    bo  = static_cast<size_t>(b) * 22u;
        for (int r = 0; r < NR; ++r) {
            const uint8_t*   bp   = rp[r] + bo;
            const float      dw   = fp16_to_f32(rd_u16_le(bp));
            const uint32_t   qh   = rd_u32_le(bp + 2);
            const uint8x16_t raw  = vld1q_u8(bp + 6);
            const uint8x16_t m_lo = vcombine_u8(vdup_n_u8(static_cast<uint8_t>(qh & 0xFFu)),
                                                vdup_n_u8(static_cast<uint8_t>((qh >> 8) & 0xFFu)));
            const uint8x16_t m_hi = vcombine_u8(vdup_n_u8(static_cast<uint8_t>((qh >> 16) & 0xFFu)),
                                                vdup_n_u8(static_cast<uint8_t>((qh >> 24) & 0xFFu)));
            const uint8x16_t h_lo = vandq_u8(vtstq_u8(m_lo, bit_mask), bit16);
            const uint8x16_t h_hi = vandq_u8(vtstq_u8(m_hi, bit_mask), bit16);
            const int8x16_t  q0   = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, mask0f), h_lo)), off16);
            const int8x16_t  q1   = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw, 4), h_hi)), off16);
            int32x4_t d32 = neon_dot_s8x16(vdupq_n_s32(0), q0, qx0);
            d32           = neon_dot_s8x16(d32, q1, qx1);
            acc[r]        = vmlaq_n_f32(acc[r], vcvtq_f32_s32(d32), dw * dx);
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x4(acc[r]);
#else
    (void)xs_row;
    for (int r = 0; r < NR; ++r) {
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = rp[r] + static_cast<size_t>(b) * 22u;
            const float    dw = fp16_to_f32(rd_u16_le(bp));
            const uint32_t qh = rd_u32_le(bp + 2);
            const uint8_t* qs = bp + 6;
            const int8_t*  xb = qx_row + (static_cast<size_t>(b) << 5);
            int dot = 0;
            for (int j = 0; j < 16; ++j) {
                const int q0 = static_cast<int>((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
                const int q1 = static_cast<int>((qs[j] >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                dot += q0 * static_cast<int>(xb[j]) + q1 * static_cast<int>(xb[j + 16]);
            }
            sum += (dw * xd_row[b]) * static_cast<float>(dot);
        }
        out[r] = sum;
    }
#endif
}

template <int NR>
inline void dot_q4_k_q8_1_nr(const uint8_t* w_base,
                             size_t         row_bytes,
                             const int8_t*  qx_row,
                             const float*   xd_row,
                             const float*   xs_row,
                             int            K,
                             float          out[NR]) noexcept {
    const int nsb = K >> 8;
    const uint8_t* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = w_base + static_cast<size_t>(r) * row_bytes;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256 acc[NR];
    float  bacc[NR];
    for (int r = 0; r < NR; ++r) { acc[r] = _mm256_setzero_ps(); bacc[r] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t bo    = static_cast<size_t>(sb) * 144u;
        const int    bbase = sb << 3;
        float d_arr[NR], dmin_arr[NR];
        for (int r = 0; r < NR; ++r) {
            const uint8_t* bp = rp[r] + bo;
            d_arr[r]          = fp16_to_f32(rd_u16_le(bp));
            dmin_arr[r]       = fp16_to_f32(rd_u16_le(bp + 2));
        }
        for (int g = 0; g < 4; ++g) {
            const int     b0  = bbase + 2 * g;
            const int     b1  = b0 + 1;
            const __m256i qx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(b0) << 5)));
            const __m256i qx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(b1) << 5)));
            const float   xd0 = xd_row[b0], xd1 = xd_row[b1];
            const float   xs0 = xs_row[b0], xs1 = xs_row[b1];
            for (int r = 0; r < NR; ++r) {
                const uint8_t* bp = rp[r] + bo;
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16 + g * 32));
                const __m256i q0  = _mm256_and_si256(raw, mask0f);
                const __m256i q1  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
                const __m256i p0  = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, qx0), ones16);
                const __m256i p1  = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, qx1), ones16);
                acc[r]  = _mm256_fmadd_ps(_mm256_set1_ps(d_arr[r] * static_cast<float>(sc0) * xd0), _mm256_cvtepi32_ps(p0), acc[r]);
                acc[r]  = _mm256_fmadd_ps(_mm256_set1_ps(d_arr[r] * static_cast<float>(sc1) * xd1), _mm256_cvtepi32_ps(p1), acc[r]);
                bacc[r] -= dmin_arr[r] * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
            }
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x8(acc[r]) + bacc[r];
#elif defined(__ARM_NEON)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float32x4_t acc[NR];
    float       bacc[NR];
    for (int r = 0; r < NR; ++r) { acc[r] = vdupq_n_f32(0.0f); bacc[r] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t bo    = static_cast<size_t>(sb) * 144u;
        const int    bbase = sb << 3;
        float d_arr[NR], dmin_arr[NR];
        for (int r = 0; r < NR; ++r) {
            const uint8_t* bp = rp[r] + bo;
            d_arr[r]          = fp16_to_f32(rd_u16_le(bp));
            dmin_arr[r]       = fp16_to_f32(rd_u16_le(bp + 2));
        }
        for (int g = 0; g < 4; ++g) {
            const int       b0   = bbase + 2 * g;
            const int       b1   = b0 + 1;
            const int8_t*   xb0  = qx_row + (static_cast<size_t>(b0) << 5);
            const int8_t*   xb1  = qx_row + (static_cast<size_t>(b1) << 5);
            const int8x16_t qx0a = vld1q_s8(xb0 +  0), qx0b = vld1q_s8(xb0 + 16);
            const int8x16_t qx1a = vld1q_s8(xb1 +  0), qx1b = vld1q_s8(xb1 + 16);
            const float     xd0  = xd_row[b0], xd1 = xd_row[b1];
            const float     xs0  = xs_row[b0], xs1 = xs_row[b1];
            for (int r = 0; r < NR; ++r) {
                const uint8_t* bp = rp[r] + bo;
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                const uint8x16_t r0 = vld1q_u8(bp + 16 + g * 32 +  0);
                const uint8x16_t r1 = vld1q_u8(bp + 16 + g * 32 + 16);
                int32x4_t p0 = neon_dot_s8x16(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), qx0a);
                p0           = neon_dot_s8x16(p0,             vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), qx0b);
                int32x4_t p1 = neon_dot_s8x16(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)),    qx1a);
                p1           = neon_dot_s8x16(p1,             vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)),    qx1b);
                acc[r]  = vmlaq_n_f32(acc[r], vcvtq_f32_s32(p0), d_arr[r] * static_cast<float>(sc0) * xd0);
                acc[r]  = vmlaq_n_f32(acc[r], vcvtq_f32_s32(p1), d_arr[r] * static_cast<float>(sc1) * xd1);
                bacc[r] -= dmin_arr[r] * (static_cast<float>(m0) * xs0 + static_cast<float>(m1) * xs1);
            }
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x4(acc[r]) + bacc[r];
#else
    for (int r = 0; r < NR; ++r) {
        float sum = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* bp   = rp[r] + static_cast<size_t>(sb) * 144u;
            const float    d    = fp16_to_f32(rd_u16_le(bp));
            const float    dmin = fp16_to_f32(rd_u16_le(bp + 2));
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                const int b0 = sb * 8 + 2 * g;
                const int b1 = b0 + 1;
                const uint8_t* qg  = bp + 16 + g * 32;
                const int8_t*  xb0 = qx_row + (static_cast<size_t>(b0) << 5);
                const int8_t*  xb1 = qx_row + (static_cast<size_t>(b1) << 5);
                int dot0 = 0, dot1 = 0;
                for (int l = 0; l < 32; ++l) {
                    dot0 += static_cast<int>(qg[l] & 0x0Fu) * static_cast<int>(xb0[l]);
                    dot1 += static_cast<int>(qg[l] >> 4)    * static_cast<int>(xb1[l]);
                }
                sum += d * static_cast<float>(sc0) * xd_row[b0] * static_cast<float>(dot0) - dmin * static_cast<float>(m0) * xs_row[b0] +
                       d * static_cast<float>(sc1) * xd_row[b1] * static_cast<float>(dot1) - dmin * static_cast<float>(m1) * xs_row[b1];
            }
        }
        out[r] = sum;
    }
#endif
}

template <int NR>
inline void dot_q6_k_q8_1_nr(const uint8_t* w_base,
                             size_t         row_bytes,
                             const int8_t*  qx_row,
                             const float*   xd_row,
                             const float*   xs16_row,
                             int            K,
                             float          out[NR]) noexcept {
    const int nsb = K >> 8;
    const uint8_t* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = w_base + static_cast<size_t>(r) * row_bytes;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    __m256 acc[NR];
    float  bacc[NR];
    for (int r = 0; r < NR; ++r) { acc[r] = _mm256_setzero_ps(); bacc[r] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t bo = static_cast<size_t>(sb) * 210u;
        float d_arr[NR];
        for (int r = 0; r < NR; ++r) d_arr[r] = fp16_to_f32(rd_u16_le(rp[r] + bo + 208));

        for (int blk = 0; blk < 2; ++blk) {
            const int bbase = sb * 8 + blk * 4;
            const __m256i qx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(bbase + 0) << 5)));
            const __m256i qx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(bbase + 1) << 5)));
            const __m256i qx2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(bbase + 2) << 5)));
            const __m256i qx3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx_row + (static_cast<size_t>(bbase + 3) << 5)));
            const float xd0 = xd_row[bbase + 0], xd1 = xd_row[bbase + 1];
            const float xd2 = xd_row[bbase + 2], xd3 = xd_row[bbase + 3];
            const float* s16 = xs16_row + (static_cast<size_t>(bbase) << 1);

            for (int r = 0; r < NR; ++r) {
                const uint8_t* bp   = rp[r] + bo;
                const uint8_t* ql_p = bp + blk * 64;
                const uint8_t* qh_p = bp + 128 + blk * 32;
                const int8_t*  sc_p = reinterpret_cast<const int8_t*>(bp + 192) + blk * 8;
                const float    d    = d_arr[r];

                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p + 32));
                const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_p));

                const __m256i u0 = _mm256_or_si256(_mm256_and_si256(ql0, mask0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(qh, mask03), 4));
                const __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql1, mask0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask03), 4));
                const __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask03), 4));
                const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask03), 4));

                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qx0), ones16);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qx1), ones16);
                const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, qx2), ones16);
                const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, qx3), ones16);

                const float dxd0 = d * xd0, dxd1 = d * xd1, dxd2 = d * xd2, dxd3 = d * xd3;
                acc[r] = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(dxd0 * sc_p[1]), _mm_set1_ps(dxd0 * sc_p[0])), _mm256_cvtepi32_ps(p0), acc[r]);
                acc[r] = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(dxd1 * sc_p[3]), _mm_set1_ps(dxd1 * sc_p[2])), _mm256_cvtepi32_ps(p1), acc[r]);
                acc[r] = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(dxd2 * sc_p[5]), _mm_set1_ps(dxd2 * sc_p[4])), _mm256_cvtepi32_ps(p2), acc[r]);
                acc[r] = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(dxd3 * sc_p[7]), _mm_set1_ps(dxd3 * sc_p[6])), _mm256_cvtepi32_ps(p3), acc[r]);

                bacc[r] -= (32.0f * d) * (
                    static_cast<float>(sc_p[0]) * s16[0] + static_cast<float>(sc_p[1]) * s16[1] +
                    static_cast<float>(sc_p[2]) * s16[2] + static_cast<float>(sc_p[3]) * s16[3] +
                    static_cast<float>(sc_p[4]) * s16[4] + static_cast<float>(sc_p[5]) * s16[5] +
                    static_cast<float>(sc_p[6]) * s16[6] + static_cast<float>(sc_p[7]) * s16[7]);
            }
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x8(acc[r]) + bacc[r];
#elif defined(__ARM_NEON)
    (void)xs16_row;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
    const int8x16_t  off32  = vdupq_n_s8(32);
    float32x4_t acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = vdupq_n_f32(0.0f);

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t bo = static_cast<size_t>(sb) * 210u;
        float d_arr[NR];
        for (int r = 0; r < NR; ++r) d_arr[r] = fp16_to_f32(rd_u16_le(rp[r] + bo + 208));

        for (int blk = 0; blk < 2; ++blk) {
            const int bbase = sb * 8 + blk * 4;
            const int8_t* xbase = qx_row + (static_cast<size_t>(bbase) << 5);
            const float xd0 = xd_row[bbase + 0], xd1 = xd_row[bbase + 1];
            const float xd2 = xd_row[bbase + 2], xd3 = xd_row[bbase + 3];
            for (int is = 0; is < 2; ++is) {
                const int loff = is * 16;
                const int8x16_t qx0 = vld1q_s8(xbase + loff +  0);
                const int8x16_t qx1 = vld1q_s8(xbase + loff + 32);
                const int8x16_t qx2 = vld1q_s8(xbase + loff + 64);
                const int8x16_t qx3 = vld1q_s8(xbase + loff + 96);
                for (int r = 0; r < NR; ++r) {
                    const uint8_t* bp   = rp[r] + bo;
                    const uint8_t* ql_p = bp + blk * 64 + loff;
                    const uint8_t* qh_p = bp + 128 + blk * 32 + loff;
                    const int8_t*  sc_p = reinterpret_cast<const int8_t*>(bp + 192) + blk * 8;
                    const float    d    = d_arr[r];
                    const uint8x16_t qlo0 = vld1q_u8(ql_p);
                    const uint8x16_t qlo1 = vld1q_u8(ql_p + 32);
                    const uint8x16_t qhi  = vld1q_u8(qh_p);
                    const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlo0, mask0f), vshlq_n_u8(vandq_u8(qhi, mask03), 4))), off32);
                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlo1, mask0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhi, 2), mask03), 4))), off32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlo0, 4),    vshlq_n_u8(vandq_u8(vshrq_n_u8(qhi, 4), mask03), 4))), off32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlo1, 4),    vshlq_n_u8(vshrq_n_u8(qhi, 6), 4))), off32);
                    acc[r] = vmlaq_n_f32(acc[r], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), q0, qx0)), d * xd0 * static_cast<float>(sc_p[is + 0]));
                    acc[r] = vmlaq_n_f32(acc[r], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), q1, qx1)), d * xd1 * static_cast<float>(sc_p[is + 2]));
                    acc[r] = vmlaq_n_f32(acc[r], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), q2, qx2)), d * xd2 * static_cast<float>(sc_p[is + 4]));
                    acc[r] = vmlaq_n_f32(acc[r], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), q3, qx3)), d * xd3 * static_cast<float>(sc_p[is + 6]));
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) out[r] = hsum_f32x4(acc[r]);
#else
    (void)xs16_row;
    for (int r = 0; r < NR; ++r) {
        float sum = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* bp = rp[r] + static_cast<size_t>(sb) * 210u;
            const float    d  = fp16_to_f32(rd_u16_le(bp + 208));
            float blk_acc = 0.0f;
            for (int blk = 0; blk < 2; ++blk) {
                const uint8_t* ql_p = bp + blk * 64;
                const uint8_t* qh_p = bp + 128 + blk * 32;
                const int8_t*  sc_p = reinterpret_cast<const int8_t*>(bp + 192) + blk * 8;
                const int bbase     = sb * 8 + blk * 4;
                const int8_t* xn    = qx_row + (static_cast<size_t>(bbase) << 5);
                for (int is = 0; is < 2; ++is) {
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int l = is * 16; l < is * 16 + 16; ++l) {
                        const uint8_t qlo0 = ql_p[l], qlo1 = ql_p[l + 32], qhi = qh_p[l];
                        d0 += (static_cast<int>((qlo0 & 0x0Fu) | (((qhi >> 0) & 3u) << 4)) - 32) * static_cast<int>(xn[l +  0]);
                        d1 += (static_cast<int>((qlo1 & 0x0Fu) | (((qhi >> 2) & 3u) << 4)) - 32) * static_cast<int>(xn[l + 32]);
                        d2 += (static_cast<int>((qlo0 >> 4)    | (((qhi >> 4) & 3u) << 4)) - 32) * static_cast<int>(xn[l + 64]);
                        d3 += (static_cast<int>((qlo1 >> 4)    | (((qhi >> 6) & 3u) << 4)) - 32) * static_cast<int>(xn[l + 96]);
                    }
                    blk_acc += static_cast<float>(sc_p[is + 0]) * xd_row[bbase + 0] * static_cast<float>(d0) +
                               static_cast<float>(sc_p[is + 2]) * xd_row[bbase + 1] * static_cast<float>(d1) +
                               static_cast<float>(sc_p[is + 4]) * xd_row[bbase + 2] * static_cast<float>(d2) +
                               static_cast<float>(sc_p[is + 6]) * xd_row[bbase + 3] * static_cast<float>(d3);
                }
            }
            sum += d * blk_acc;
        }
        out[r] = sum;
    }
#endif
}

template <int NR>
inline void dot_quant_q8_1_nr(DType                   dt,
                              const uint8_t*          w_base,
                              size_t                  row_bytes,
                              const QuantizedActQ8_1& xq,
                              int                     m,
                              int                     K,
                              float                   out[NR]) noexcept {
    const int8_t* qx  = xq.qs + static_cast<size_t>(m) * static_cast<size_t>(K);
    const float*  xd  = xq.d.data() + static_cast<size_t>(m) * static_cast<size_t>(xq.nb);
    const float*  xs  = xq.s.data() + static_cast<size_t>(m) * static_cast<size_t>(xq.nb);
    const float*  x16 = xq.s16.data() + static_cast<size_t>(m) * static_cast<size_t>(xq.nb) * 2u;
    switch (dt) {
        case DType::Q8_0: dot_q8_0_q8_1_nr<NR>(w_base, row_bytes, qx, xd, K, out); break;
        case DType::Q4_0: dot_q4_0_q8_1_nr<NR>(w_base, row_bytes, qx, xd, xs, K, out); break;
        case DType::Q5_0: dot_q5_0_q8_1_nr<NR>(w_base, row_bytes, qx, xd, xs, K, out); break;
        case DType::Q4_K: dot_q4_k_q8_1_nr<NR>(w_base, row_bytes, qx, xd, xs, K, out); break;
        case DType::Q6_K: dot_q6_k_q8_1_nr<NR>(w_base, row_bytes, qx, xd, x16, K, out); break;
        default:          for (int r = 0; r < NR; ++r) out[r] = 0.0f; break;
    }
}

// ---- L1d-Cache-Parameterized Prefill Micro-Panel (K_BLK = 256, NR = 4, MR = 4) ----
// Unpacks nr (1..4) compressed weight rows for K-chunk [k0, k0+kb) ONCE into L1d (~2 KiB),
// then streams M_blk quantized Q8_1 activation rows with register-blocked MR=4 integer SIMD!
struct UnpackedWPanel256 {
    alignas(64) uint8_t u8[4][256]; // u8 weights for Q4_0/Q5_0/Q4_K/Q6_K (or abs(s8) for AVX2 Q8_0)
    alignas(64) int8_t  s8[4][256]; // s8 weights for Q8_0 (AVX2) and Q8_0/Q4_0/Q5_0/Q4_K/Q6_K (NEON)
    float               d[4][16];   // per-32 scale [0..7], or per-16 scale [0..15] for Q6_K
    float               b[4][16];   // bias multiplier for xs [0..7] or xs16 [0..15]
};

inline void unpack_w_panel_256(DType              dt,
                               const uint8_t*     w_base,
                               size_t             row_bytes,
                               int                nr,
                               int                k0,
                               int                kb,
                               UnpackedWPanel256& p) noexcept {
    const int nb = kb >> 5;
    const int b0 = k0 >> 5;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask16 = _mm256_set1_epi8(16);
    const __m256i bitmask_q5 = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i shuf_q5 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
#elif defined(__ARM_NEON)
    static const uint8_t kBitMaskArr[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bit_mask = vld1q_u8(kBitMaskArr);
    const uint8x16_t mask0f   = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask03   = vdupq_n_u8(0x03u);
    const uint8x16_t bit16    = vdupq_n_u8(16u);
    const int8x16_t  off8     = vdupq_n_s8(8);
    const int8x16_t  off16    = vdupq_n_s8(16);
    const int8x16_t  off32    = vdupq_n_s8(32);
#endif

    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = w_base + static_cast<size_t>(r) * row_bytes;
        switch (dt) {
            case DType::Q8_0: {
                for (int bi = 0; bi < nb; ++bi) {
                    const uint8_t* bp = row + static_cast<size_t>(b0 + bi) * 34u;
                    p.d[r][bi]        = fp16_to_f32(rd_u16_le(bp));
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.s8[r] + bi * 32), qw);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + bi * 32), _mm256_sign_epi8(qw, qw));
#else
                    std::memcpy(p.s8[r] + bi * 32, bp + 2, 32u);
#endif
                }
                break;
            }
            case DType::Q4_0: {
                for (int bi = 0; bi < nb; ++bi) {
                    const uint8_t* bp = row + static_cast<size_t>(b0 + bi) * 18u;
                    const float    dw = fp16_to_f32(rd_u16_le(bp));
                    p.d[r][bi]        = dw;
                    p.b[r][bi]        = -8.0f * dw;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                    const __m256i qw  = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + bi * 32), qw);
#elif defined(__ARM_NEON)
                    const uint8x16_t raw = vld1q_u8(bp + 2);
                    vst1q_s8(p.s8[r] + bi * 32 +  0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), off8));
                    vst1q_s8(p.s8[r] + bi * 32 + 16, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), off8));
#else
                    const uint8_t* qs = bp + 2;
                    for (int j = 0; j < 16; ++j) {
                        p.s8[r][bi * 32 + j]      = static_cast<int8_t>(static_cast<int>(qs[j] & 0x0Fu) - 8);
                        p.s8[r][bi * 32 + j + 16] = static_cast<int8_t>(static_cast<int>(qs[j] >> 4) - 8);
                    }
#endif
                }
                break;
            }
            case DType::Q5_0: {
                for (int bi = 0; bi < nb; ++bi) {
                    const uint8_t* bp = row + static_cast<size_t>(b0 + bi) * 22u;
                    const float    dw = fp16_to_f32(rd_u16_le(bp));
                    const uint32_t qh = rd_u32_le(bp + 2);
                    p.d[r][bi]        = dw;
                    p.b[r][bi]        = -16.0f * dw;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
                    const __m256i qlo = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
                    const __m256i mb  = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_q5);
                    const __m256i hi  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(mb, bitmask_q5), bitmask_q5), mask16);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + bi * 32), _mm256_or_si256(qlo, hi));
#elif defined(__ARM_NEON)
                    const uint8x16_t raw  = vld1q_u8(bp + 6);
                    const uint8x16_t m_lo = vcombine_u8(vdup_n_u8(static_cast<uint8_t>(qh & 0xFFu)),
                                                        vdup_n_u8(static_cast<uint8_t>((qh >> 8) & 0xFFu)));
                    const uint8x16_t m_hi = vcombine_u8(vdup_n_u8(static_cast<uint8_t>((qh >> 16) & 0xFFu)),
                                                        vdup_n_u8(static_cast<uint8_t>((qh >> 24) & 0xFFu)));
                    const uint8x16_t h_lo = vandq_u8(vtstq_u8(m_lo, bit_mask), bit16);
                    const uint8x16_t h_hi = vandq_u8(vtstq_u8(m_hi, bit_mask), bit16);
                    vst1q_s8(p.s8[r] + bi * 32 +  0, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, mask0f), h_lo)), off16));
                    vst1q_s8(p.s8[r] + bi * 32 + 16, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw, 4), h_hi)), off16));
#else
                    const uint8_t* qs = bp + 6;
                    for (int j = 0; j < 16; ++j) {
                        p.s8[r][bi * 32 + j]      = static_cast<int8_t>(static_cast<int>((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16);
                        p.s8[r][bi * 32 + j + 16] = static_cast<int8_t>(static_cast<int>((qs[j] >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16);
                    }
#endif
                }
                break;
            }
            case DType::Q4_K: {
                const int      sb   = k0 >> 8;
                const uint8_t* bp   = row + static_cast<size_t>(sb) * 144u;
                const float    d    = fp16_to_f32(rd_u16_le(bp));
                const float    dmin = fp16_to_f32(rd_u16_le(bp + 2));
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                    get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                    p.d[r][2 * g + 0] = d * static_cast<float>(sc0);
                    p.b[r][2 * g + 0] = -dmin * static_cast<float>(m0);
                    p.d[r][2 * g + 1] = d * static_cast<float>(sc1);
                    p.b[r][2 * g + 1] = -dmin * static_cast<float>(m1);
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16 + g * 32));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + (2 * g + 0) * 32), _mm256_and_si256(raw, mask0f));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + (2 * g + 1) * 32), _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
#elif defined(__ARM_NEON)
                    const uint8x16_t r0 = vld1q_u8(bp + 16 + g * 32 +  0);
                    const uint8x16_t r1 = vld1q_u8(bp + 16 + g * 32 + 16);
                    vst1q_s8(p.s8[r] + (2 * g + 0) * 32 +  0, vreinterpretq_s8_u8(vandq_u8(r0, mask0f)));
                    vst1q_s8(p.s8[r] + (2 * g + 0) * 32 + 16, vreinterpretq_s8_u8(vandq_u8(r1, mask0f)));
                    vst1q_s8(p.s8[r] + (2 * g + 1) * 32 +  0, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)));
                    vst1q_s8(p.s8[r] + (2 * g + 1) * 32 + 16, vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)));
#else
                    const uint8_t* qg = bp + 16 + g * 32;
                    for (int l = 0; l < 32; ++l) {
                        p.s8[r][(2 * g + 0) * 32 + l] = static_cast<int8_t>(qg[l] & 0x0Fu);
                        p.s8[r][(2 * g + 1) * 32 + l] = static_cast<int8_t>(qg[l] >> 4);
                    }
#endif
                }
                break;
            }
            case DType::Q6_K: {
                const int      sb = k0 >> 8;
                const uint8_t* bp = row + static_cast<size_t>(sb) * 210u;
                const float    d  = fp16_to_f32(rd_u16_le(bp + 208));
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                for (int s = 0; s < 16; ++s) {
                    const float ds = d * static_cast<float>(sc[s]);
                    p.d[r][s]      = ds;
                    p.b[r][s]      = -32.0f * ds;
                }
                for (int blk = 0; blk < 2; ++blk) {
                    const uint8_t* ql_p = bp + blk * 64;
                    const uint8_t* qh_p = bp + 128 + blk * 32;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p));
                    const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p + 32));
                    const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_p));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + blk * 128 +  0),
                                       _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_slli_epi16(_mm256_and_si256(qh, mask03), 4)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + blk * 128 + 32),
                                       _mm256_or_si256(_mm256_and_si256(ql1, mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask03), 4)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + blk * 128 + 64),
                                       _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask03), 4)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p.u8[r] + blk * 128 + 96),
                                       _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask03), 4)));
#elif defined(__ARM_NEON)
                    for (int is = 0; is < 2; ++is) {
                        const int loff = is * 16;
                        const uint8x16_t qlo0 = vld1q_u8(ql_p + loff);
                        const uint8x16_t qlo1 = vld1q_u8(ql_p + 32 + loff);
                        const uint8x16_t qhi  = vld1q_u8(qh_p + loff);
                        vst1q_s8(p.s8[r] + blk * 128 + loff +  0, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlo0, mask0f), vshlq_n_u8(vandq_u8(qhi, mask03), 4))), off32));
                        vst1q_s8(p.s8[r] + blk * 128 + loff + 32, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlo1, mask0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhi, 2), mask03), 4))), off32));
                        vst1q_s8(p.s8[r] + blk * 128 + loff + 64, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlo0, 4),    vshlq_n_u8(vandq_u8(vshrq_n_u8(qhi, 4), mask03), 4))), off32));
                        vst1q_s8(p.s8[r] + blk * 128 + loff + 96, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlo1, 4),    vshlq_n_u8(vshrq_n_u8(qhi, 6), 4))), off32));
                    }
#else
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t qlo0 = ql_p[l], qlo1 = ql_p[l + 32], qhi = qh_p[l];
                        p.s8[r][blk * 128 + l +  0] = static_cast<int8_t>(static_cast<int>((qlo0 & 0x0Fu) | (((qhi >> 0) & 3u) << 4)) - 32);
                        p.s8[r][blk * 128 + l + 32] = static_cast<int8_t>(static_cast<int>((qlo1 & 0x0Fu) | (((qhi >> 2) & 3u) << 4)) - 32);
                        p.s8[r][blk * 128 + l + 64] = static_cast<int8_t>(static_cast<int>((qlo0 >> 4)    | (((qhi >> 4) & 3u) << 4)) - 32);
                        p.s8[r][blk * 128 + l + 96] = static_cast<int8_t>(static_cast<int>((qlo1 >> 4)    | (((qhi >> 6) & 3u) << 4)) - 32);
                    }
#endif
                }
                break;
            }
            default: break;
        }
    }
}

// Accumulates y_tile[m * 4 + r] += X_q8[m0 + m, k0..k0+kb) . W_panel[r, 0..kb)
inline void gemm_panel_accum_q8_1(DType                   dt,
                                  const UnpackedWPanel256& p,
                                  int                     nr,
                                  const QuantizedActQ8_1& xq,
                                  int                     m0,
                                  int                     m_cnt,
                                  int                     k0,
                                  int                     kb,
                                  float*                  y_tile) noexcept {
    const int nb  = kb >> 5;
    const int b0  = k0 >> 5;
    const int K   = xq.K;
    const int xnb = xq.nb;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    int m = 0;
    for (; m + 3 < m_cnt; m += 4) {
        const int gm = m0 + m;
        const int8_t* qx0 = xq.qs + static_cast<size_t>(gm + 0) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const int8_t* qx1 = xq.qs + static_cast<size_t>(gm + 1) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const int8_t* qx2 = xq.qs + static_cast<size_t>(gm + 2) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const int8_t* qx3 = xq.qs + static_cast<size_t>(gm + 3) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const float*  xd0 = xq.d.data() + static_cast<size_t>(gm + 0) * static_cast<size_t>(xnb) + b0;
        const float*  xd1 = xq.d.data() + static_cast<size_t>(gm + 1) * static_cast<size_t>(xnb) + b0;
        const float*  xd2 = xq.d.data() + static_cast<size_t>(gm + 2) * static_cast<size_t>(xnb) + b0;
        const float*  xd3 = xq.d.data() + static_cast<size_t>(gm + 3) * static_cast<size_t>(xnb) + b0;

        if (dt == DType::Q8_0) {
            for (int r0 = 0; r0 < nr; r0 += 2) {
                const bool has_r1 = (r0 + 1 < nr);
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                for (int bi = 0; bi < nb; ++bi) {
                    const int    off = bi << 5;
                    const __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.s8[r0] + off));
                    const __m256i u0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r0] + off));
                    const float   w0 = p.d[r0][bi];
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx0 + off));
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx1 + off));
                    const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx2 + off));
                    const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx3 + off));

                    a00 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd0[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(x0, s0)), ones16)), a00);
                    a01 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd1[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(x1, s0)), ones16)), a01);
                    a02 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd2[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(x2, s0)), ones16)), a02);
                    a03 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd3[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(x3, s0)), ones16)), a03);

                    if (has_r1) {
                        const __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.s8[r0 + 1] + off));
                        const __m256i u1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r0 + 1] + off));
                        const float   w1 = p.d[r0 + 1][bi];
                        a10 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd0[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(x0, s1)), ones16)), a10);
                        a11 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd1[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(x1, s1)), ones16)), a11);
                        a12 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd2[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(x2, s1)), ones16)), a12);
                        a13 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd3[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(x3, s1)), ones16)), a13);
                    }
                }
                y_tile[(m + 0) * 4 + r0] += hsum_f32x8(a00);
                y_tile[(m + 1) * 4 + r0] += hsum_f32x8(a01);
                y_tile[(m + 2) * 4 + r0] += hsum_f32x8(a02);
                y_tile[(m + 3) * 4 + r0] += hsum_f32x8(a03);
                if (has_r1) {
                    y_tile[(m + 0) * 4 + r0 + 1] += hsum_f32x8(a10);
                    y_tile[(m + 1) * 4 + r0 + 1] += hsum_f32x8(a11);
                    y_tile[(m + 2) * 4 + r0 + 1] += hsum_f32x8(a12);
                    y_tile[(m + 3) * 4 + r0 + 1] += hsum_f32x8(a13);
                }
            }
        } else if (dt == DType::Q6_K) {
            const float* s16_0 = xq.s16.data() + (static_cast<size_t>(gm + 0) * static_cast<size_t>(xnb) + b0) * 2u;
            const float* s16_1 = xq.s16.data() + (static_cast<size_t>(gm + 1) * static_cast<size_t>(xnb) + b0) * 2u;
            const float* s16_2 = xq.s16.data() + (static_cast<size_t>(gm + 2) * static_cast<size_t>(xnb) + b0) * 2u;
            const float* s16_3 = xq.s16.data() + (static_cast<size_t>(gm + 3) * static_cast<size_t>(xnb) + b0) * 2u;
            for (int r0 = 0; r0 < nr; r0 += 2) {
                const bool has_r1 = (r0 + 1 < nr);
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                float  b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
                float  b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
                for (int bi = 0; bi < nb; ++bi) {
                    const int    off = bi << 5;
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx0 + off));
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx1 + off));
                    const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx2 + off));
                    const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx3 + off));
                    const __m256i u0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r0] + off));
                    const float   d0a = p.d[r0][2 * bi + 0], d0b = p.d[r0][2 * bi + 1];
                    const float   m0a = p.b[r0][2 * bi + 0], m0b = p.b[r0][2 * bi + 1];

                    a00 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d0b * xd0[bi]), _mm_set1_ps(d0a * xd0[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x0), ones16)), a00);
                    a01 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d0b * xd1[bi]), _mm_set1_ps(d0a * xd1[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x1), ones16)), a01);
                    a02 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d0b * xd2[bi]), _mm_set1_ps(d0a * xd2[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x2), ones16)), a02);
                    a03 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d0b * xd3[bi]), _mm_set1_ps(d0a * xd3[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x3), ones16)), a03);
                    b00 += m0a * s16_0[2 * bi] + m0b * s16_0[2 * bi + 1];
                    b01 += m0a * s16_1[2 * bi] + m0b * s16_1[2 * bi + 1];
                    b02 += m0a * s16_2[2 * bi] + m0b * s16_2[2 * bi + 1];
                    b03 += m0a * s16_3[2 * bi] + m0b * s16_3[2 * bi + 1];

                    if (has_r1) {
                        const __m256i u1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r0 + 1] + off));
                        const float   d1a = p.d[r0 + 1][2 * bi + 0], d1b = p.d[r0 + 1][2 * bi + 1];
                        const float   m1a = p.b[r0 + 1][2 * bi + 0], m1b = p.b[r0 + 1][2 * bi + 1];
                        a10 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d1b * xd0[bi]), _mm_set1_ps(d1a * xd0[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x0), ones16)), a10);
                        a11 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d1b * xd1[bi]), _mm_set1_ps(d1a * xd1[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x1), ones16)), a11);
                        a12 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d1b * xd2[bi]), _mm_set1_ps(d1a * xd2[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x2), ones16)), a12);
                        a13 = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(d1b * xd3[bi]), _mm_set1_ps(d1a * xd3[bi])), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x3), ones16)), a13);
                        b10 += m1a * s16_0[2 * bi] + m1b * s16_0[2 * bi + 1];
                        b11 += m1a * s16_1[2 * bi] + m1b * s16_1[2 * bi + 1];
                        b12 += m1a * s16_2[2 * bi] + m1b * s16_2[2 * bi + 1];
                        b13 += m1a * s16_3[2 * bi] + m1b * s16_3[2 * bi + 1];
                    }
                }
                y_tile[(m + 0) * 4 + r0] += hsum_f32x8(a00) + b00;
                y_tile[(m + 1) * 4 + r0] += hsum_f32x8(a01) + b01;
                y_tile[(m + 2) * 4 + r0] += hsum_f32x8(a02) + b02;
                y_tile[(m + 3) * 4 + r0] += hsum_f32x8(a03) + b03;
                if (has_r1) {
                    y_tile[(m + 0) * 4 + r0 + 1] += hsum_f32x8(a10) + b10;
                    y_tile[(m + 1) * 4 + r0 + 1] += hsum_f32x8(a11) + b11;
                    y_tile[(m + 2) * 4 + r0 + 1] += hsum_f32x8(a12) + b12;
                    y_tile[(m + 3) * 4 + r0 + 1] += hsum_f32x8(a13) + b13;
                }
            }
        } else {
            // Q4_0, Q5_0, Q4_K: unsigned u8 in [0..31], per-32 scale d and bias b!
            const float* xs0 = xq.s.data() + static_cast<size_t>(gm + 0) * static_cast<size_t>(xnb) + b0;
            const float* xs1 = xq.s.data() + static_cast<size_t>(gm + 1) * static_cast<size_t>(xnb) + b0;
            const float* xs2 = xq.s.data() + static_cast<size_t>(gm + 2) * static_cast<size_t>(xnb) + b0;
            const float* xs3 = xq.s.data() + static_cast<size_t>(gm + 3) * static_cast<size_t>(xnb) + b0;
            for (int r0 = 0; r0 < nr; r0 += 2) {
                const bool has_r1 = (r0 + 1 < nr);
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                float  b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
                float  b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
                for (int bi = 0; bi < nb; ++bi) {
                    const int    off = bi << 5;
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx0 + off));
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx1 + off));
                    const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx2 + off));
                    const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx3 + off));
                    const __m256i u0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r0] + off));
                    const float   w0 = p.d[r0][bi];
                    const float   m0v = p.b[r0][bi];

                    a00 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd0[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x0), ones16)), a00);
                    a01 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd1[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x1), ones16)), a01);
                    a02 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd2[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x2), ones16)), a02);
                    a03 = _mm256_fmadd_ps(_mm256_set1_ps(w0 * xd3[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x3), ones16)), a03);
                    b00 += m0v * xs0[bi]; b01 += m0v * xs1[bi]; b02 += m0v * xs2[bi]; b03 += m0v * xs3[bi];

                    if (has_r1) {
                        const __m256i u1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r0 + 1] + off));
                        const float   w1 = p.d[r0 + 1][bi];
                        const float   m1v = p.b[r0 + 1][bi];
                        a10 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd0[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x0), ones16)), a10);
                        a11 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd1[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x1), ones16)), a11);
                        a12 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd2[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x2), ones16)), a12);
                        a13 = _mm256_fmadd_ps(_mm256_set1_ps(w1 * xd3[bi]), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x3), ones16)), a13);
                        b10 += m1v * xs0[bi]; b11 += m1v * xs1[bi]; b12 += m1v * xs2[bi]; b13 += m1v * xs3[bi];
                    }
                }
                y_tile[(m + 0) * 4 + r0] += hsum_f32x8(a00) + b00;
                y_tile[(m + 1) * 4 + r0] += hsum_f32x8(a01) + b01;
                y_tile[(m + 2) * 4 + r0] += hsum_f32x8(a02) + b02;
                y_tile[(m + 3) * 4 + r0] += hsum_f32x8(a03) + b03;
                if (has_r1) {
                    y_tile[(m + 0) * 4 + r0 + 1] += hsum_f32x8(a10) + b10;
                    y_tile[(m + 1) * 4 + r0 + 1] += hsum_f32x8(a11) + b11;
                    y_tile[(m + 2) * 4 + r0 + 1] += hsum_f32x8(a12) + b12;
                    y_tile[(m + 3) * 4 + r0 + 1] += hsum_f32x8(a13) + b13;
                }
            }
        }
    }
    for (; m < m_cnt; ++m) {
        const int gm = m0 + m;
        const int8_t* qx  = xq.qs + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const float*  xd  = xq.d.data() + static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0;
        const float*  xs  = xq.s.data() + static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0;
        const float*  x16 = xq.s16.data() + (static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0) * 2u;
        for (int r = 0; r < nr; ++r) {
            __m256 acc = _mm256_setzero_ps();
            float  ba  = 0.0f;
            if (dt == DType::Q8_0) {
                for (int bi = 0; bi < nb; ++bi) {
                    const int off = bi << 5;
                    const __m256i x  = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + off));
                    const __m256i sw = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.s8[r] + off));
                    const __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r] + off));
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(p.d[r][bi] * xd[bi]),
                                          _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw, _mm256_sign_epi8(x, sw)), ones16)), acc);
                }
            } else if (dt == DType::Q6_K) {
                for (int bi = 0; bi < nb; ++bi) {
                    const int off = bi << 5;
                    const __m256i x  = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + off));
                    const __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r] + off));
                    acc = _mm256_fmadd_ps(_mm256_set_m128(_mm_set1_ps(p.d[r][2 * bi + 1] * xd[bi]), _mm_set1_ps(p.d[r][2 * bi] * xd[bi])),
                                          _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw, x), ones16)), acc);
                    ba += p.b[r][2 * bi] * x16[2 * bi] + p.b[r][2 * bi + 1] * x16[2 * bi + 1];
                }
            } else {
                for (int bi = 0; bi < nb; ++bi) {
                    const int off = bi << 5;
                    const __m256i x  = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + off));
                    const __m256i uw = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.u8[r] + off));
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(p.d[r][bi] * xd[bi]),
                                          _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(uw, x), ones16)), acc);
                    ba += p.b[r][bi] * xs[bi];
                }
            }
            y_tile[m * 4 + r] += hsum_f32x8(acc) + ba;
        }
    }
#elif defined(__ARM_NEON)
    const bool need_q4k_bias = (dt == DType::Q4_K);
    const bool is_q6k        = (dt == DType::Q6_K);
    int m = 0;
    for (; m + 3 < m_cnt; m += 4) {
        const int gm = m0 + m;
        const int8_t* qx0 = xq.qs + static_cast<size_t>(gm + 0) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const int8_t* qx1 = xq.qs + static_cast<size_t>(gm + 1) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const int8_t* qx2 = xq.qs + static_cast<size_t>(gm + 2) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const int8_t* qx3 = xq.qs + static_cast<size_t>(gm + 3) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const float*  xd0 = xq.d.data() + static_cast<size_t>(gm + 0) * static_cast<size_t>(xnb) + b0;
        const float*  xd1 = xq.d.data() + static_cast<size_t>(gm + 1) * static_cast<size_t>(xnb) + b0;
        const float*  xd2 = xq.d.data() + static_cast<size_t>(gm + 2) * static_cast<size_t>(xnb) + b0;
        const float*  xd3 = xq.d.data() + static_cast<size_t>(gm + 3) * static_cast<size_t>(xnb) + b0;
        const float*  xs0 = xq.s.data() + static_cast<size_t>(gm + 0) * static_cast<size_t>(xnb) + b0;
        const float*  xs1 = xq.s.data() + static_cast<size_t>(gm + 1) * static_cast<size_t>(xnb) + b0;
        const float*  xs2 = xq.s.data() + static_cast<size_t>(gm + 2) * static_cast<size_t>(xnb) + b0;
        const float*  xs3 = xq.s.data() + static_cast<size_t>(gm + 3) * static_cast<size_t>(xnb) + b0;

        float32x4_t acc[4][4];
        float       bacc[4][4] = {};
        for (int r = 0; r < nr; ++r)
            for (int c = 0; c < 4; ++c)
                acc[r][c] = vdupq_n_f32(0.0f);

        for (int bi = 0; bi < nb; ++bi) {
            const int off = bi << 5;
            const int8x16_t x0a = vld1q_s8(qx0 + off), x0b = vld1q_s8(qx0 + off + 16);
            const int8x16_t x1a = vld1q_s8(qx1 + off), x1b = vld1q_s8(qx1 + off + 16);
            const int8x16_t x2a = vld1q_s8(qx2 + off), x2b = vld1q_s8(qx2 + off + 16);
            const int8x16_t x3a = vld1q_s8(qx3 + off), x3b = vld1q_s8(qx3 + off + 16);
            const float d0 = xd0[bi], d1 = xd1[bi], d2 = xd2[bi], d3 = xd3[bi];

            if (!is_q6k) {
                for (int r = 0; r < nr; ++r) {
                    const int8x16_t wa = vld1q_s8(p.s8[r] + off);
                    const int8x16_t wb = vld1q_s8(p.s8[r] + off + 16);
                    const float     wd = p.d[r][bi];
                    acc[r][0] = vmlaq_n_f32(acc[r][0], vcvtq_f32_s32(neon_dot_s8x16(neon_dot_s8x16(vdupq_n_s32(0), wa, x0a), wb, x0b)), wd * d0);
                    acc[r][1] = vmlaq_n_f32(acc[r][1], vcvtq_f32_s32(neon_dot_s8x16(neon_dot_s8x16(vdupq_n_s32(0), wa, x1a), wb, x1b)), wd * d1);
                    acc[r][2] = vmlaq_n_f32(acc[r][2], vcvtq_f32_s32(neon_dot_s8x16(neon_dot_s8x16(vdupq_n_s32(0), wa, x2a), wb, x2b)), wd * d2);
                    acc[r][3] = vmlaq_n_f32(acc[r][3], vcvtq_f32_s32(neon_dot_s8x16(neon_dot_s8x16(vdupq_n_s32(0), wa, x3a), wb, x3b)), wd * d3);
                    if (need_q4k_bias) {
                        const float mv = p.b[r][bi];
                        bacc[r][0] += mv * xs0[bi]; bacc[r][1] += mv * xs1[bi];
                        bacc[r][2] += mv * xs2[bi]; bacc[r][3] += mv * xs3[bi];
                    }
                }
            } else {
                for (int r = 0; r < nr; ++r) {
                    const int8x16_t wa = vld1q_s8(p.s8[r] + off);
                    const int8x16_t wb = vld1q_s8(p.s8[r] + off + 16);
                    const float     wda = p.d[r][2 * bi + 0], wdb = p.d[r][2 * bi + 1];
                    acc[r][0] = vmlaq_n_f32(acc[r][0], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wa, x0a)), wda * d0);
                    acc[r][0] = vmlaq_n_f32(acc[r][0], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wb, x0b)), wdb * d0);
                    acc[r][1] = vmlaq_n_f32(acc[r][1], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wa, x1a)), wda * d1);
                    acc[r][1] = vmlaq_n_f32(acc[r][1], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wb, x1b)), wdb * d1);
                    acc[r][2] = vmlaq_n_f32(acc[r][2], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wa, x2a)), wda * d2);
                    acc[r][2] = vmlaq_n_f32(acc[r][2], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wb, x2b)), wdb * d2);
                    acc[r][3] = vmlaq_n_f32(acc[r][3], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wa, x3a)), wda * d3);
                    acc[r][3] = vmlaq_n_f32(acc[r][3], vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wb, x3b)), wdb * d3);
                }
            }
        }
        for (int r = 0; r < nr; ++r) {
            y_tile[(m + 0) * 4 + r] += hsum_f32x4(acc[r][0]) + bacc[r][0];
            y_tile[(m + 1) * 4 + r] += hsum_f32x4(acc[r][1]) + bacc[r][1];
            y_tile[(m + 2) * 4 + r] += hsum_f32x4(acc[r][2]) + bacc[r][2];
            y_tile[(m + 3) * 4 + r] += hsum_f32x4(acc[r][3]) + bacc[r][3];
        }
    }
    for (; m < m_cnt; ++m) {
        const int gm = m0 + m;
        const int8_t* qx = xq.qs + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const float*  xd = xq.d.data() + static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0;
        const float*  xs = xq.s.data() + static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0;
        for (int r = 0; r < nr; ++r) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            float       ba  = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                const int off = bi << 5;
                const int8x16_t xa = vld1q_s8(qx + off), xb = vld1q_s8(qx + off + 16);
                const int8x16_t wa = vld1q_s8(p.s8[r] + off), wb = vld1q_s8(p.s8[r] + off + 16);
                if (!is_q6k) {
                    acc = vmlaq_n_f32(acc, vcvtq_f32_s32(neon_dot_s8x16(neon_dot_s8x16(vdupq_n_s32(0), wa, xa), wb, xb)), p.d[r][bi] * xd[bi]);
                    if (need_q4k_bias) ba += p.b[r][bi] * xs[bi];
                } else {
                    acc = vmlaq_n_f32(acc, vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wa, xa)), p.d[r][2 * bi + 0] * xd[bi]);
                    acc = vmlaq_n_f32(acc, vcvtq_f32_s32(neon_dot_s8x16(vdupq_n_s32(0), wb, xb)), p.d[r][2 * bi + 1] * xd[bi]);
                }
            }
            y_tile[m * 4 + r] += hsum_f32x4(acc) + ba;
        }
    }
#else
    const bool need_q4k_bias = (dt == DType::Q4_K);
    const bool is_q6k        = (dt == DType::Q6_K);
    for (int m = 0; m < m_cnt; ++m) {
        const int gm = m0 + m;
        const int8_t* qx = xq.qs + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        const float*  xd = xq.d.data() + static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0;
        const float*  xs = xq.s.data() + static_cast<size_t>(gm) * static_cast<size_t>(xnb) + b0;
        for (int r = 0; r < nr; ++r) {
            float sum = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                const int off = bi << 5;
                if (!is_q6k) {
                    int dot = 0;
                    for (int i = 0; i < 32; ++i) dot += static_cast<int>(p.s8[r][off + i]) * static_cast<int>(qx[off + i]);
                    sum += p.d[r][bi] * xd[bi] * static_cast<float>(dot);
                    if (need_q4k_bias) sum += p.b[r][bi] * xs[bi];
                } else {
                    int d0 = 0, d1 = 0;
                    for (int i = 0; i < 16; ++i) {
                        d0 += static_cast<int>(p.s8[r][off + i]) * static_cast<int>(qx[off + i]);
                        d1 += static_cast<int>(p.s8[r][off + 16 + i]) * static_cast<int>(qx[off + 16 + i]);
                    }
                    sum += (p.d[r][2 * bi] * static_cast<float>(d0) + p.d[r][2 * bi + 1] * static_cast<float>(d1)) * xd[bi];
                }
            }
            y_tile[m * 4 + r] += sum;
        }
    }
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
// Fast accurate AVX2 exp(x) (Cephes/Cody-Waite range reduction + deg-5 minimax polynomial, max rel err < 2e-7).
inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 fx     = _mm256_round_ps(_mm256_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r      = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p        = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

    const __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

// Fast accurate AVX2 tanh(x) via exp(-2|x|) (max abs err < 3e-7 across all x in (-inf, +inf)).
inline __m256 fast_tanh_avx2(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign      = _mm256_and_ps(x, sign_mask);
    const __m256 ax        = _mm256_andnot_ps(sign_mask, x);
    const __m256 e         = fast_exp_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    const __m256 one       = _mm256_set1_ps(1.0f);
    const __m256 res       = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    return _mm256_or_ps(res, sign);
}

inline void apply_geglu_avx2(const float* g, const float* u, float* out, int n) noexcept {
    const __m256 c0   = _mm256_set1_ps(0.7978845608f);
    const __m256 c1   = _mm256_set1_ps(0.044715f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one  = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 gv    = _mm256_loadu_ps(g + i);
        const __m256 uv    = _mm256_loadu_ps(u + i);
        const __m256 g2    = _mm256_mul_ps(gv, gv);
        const __m256 inner = _mm256_mul_ps(c0, _mm256_fmadd_ps(c1, _mm256_mul_ps(g2, gv), gv));
        const __m256 gelu  = _mm256_mul_ps(_mm256_mul_ps(half, gv), _mm256_add_ps(one, fast_tanh_avx2(inner)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(gelu, uv));
    }
    for (; i < n; ++i) {
        const float gv = g[i];
        out[i] = 0.5f * gv * (1.0f + std::tanh(0.7978845608f * (gv + 0.044715f * gv * gv * gv))) * u[i];
    }
}

inline void apply_swiglu_avx2(const float* g, const float* u, float* out, int n) noexcept {
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 gv  = _mm256_loadu_ps(g + i);
        const __m256 uv  = _mm256_loadu_ps(u + i);
        const __m256 sig = _mm256_div_ps(gv, _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, gv))));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(sig, uv));
    }
    for (; i < n; ++i) {
        const float gv = g[i];
        out[i] = (gv / (1.0f + std::exp(-std::clamp(gv, -80.0f, 80.0f)))) * u[i];
    }
}

// ============================================================================
// Hardware-Parameterized AVX2+FMA Prefill Micro-Kernel (MR=6, NR=16, KC=256)
// Used on x86_64 AVX2+FMA CPUs without VNNI where FP32 FMA (16 MACs/cyc/core)
// delivers 2.2x higher silicon throughput than emulated maddubs+madd+cvt!
// Compressed weights are read ONCE from DRAM/L3, SIMD-unpacked directly into an
// L1d-resident [KC, 16] FP32 panel, and streamed across M tokens at ~100% FMA peak.
// ============================================================================
inline bool prefer_avx2_fma_prefill(int M) noexcept {
#if !defined(__AVX512VNNI__) && !defined(__AVXVNNI__)
    return M >= 12;
#else
    (void)M;
    return false;
#endif
}

inline void transpose_8x8_ps_to_stride16(const float* r0, const float* r1, const float* r2, const float* r3,
                                         const float* r4, const float* r5, const float* r6, const float* r7,
                                         float* dst) noexcept {
    const __m256 a0 = _mm256_load_ps(r0), a1 = _mm256_load_ps(r1);
    const __m256 a2 = _mm256_load_ps(r2), a3 = _mm256_load_ps(r3);
    const __m256 a4 = _mm256_load_ps(r4), a5 = _mm256_load_ps(r5);
    const __m256 a6 = _mm256_load_ps(r6), a7 = _mm256_load_ps(r7);

    const __m256 t0 = _mm256_unpacklo_ps(a0, a1), t1 = _mm256_unpackhi_ps(a0, a1);
    const __m256 t2 = _mm256_unpacklo_ps(a2, a3), t3 = _mm256_unpackhi_ps(a2, a3);
    const __m256 t4 = _mm256_unpacklo_ps(a4, a5), t5 = _mm256_unpackhi_ps(a4, a5);
    const __m256 t6 = _mm256_unpacklo_ps(a6, a7), t7 = _mm256_unpackhi_ps(a6, a7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_store_ps(dst + 0 * 16, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst + 1 * 16, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst + 2 * 16, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst + 3 * 16, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst + 4 * 16, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst + 5 * 16, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst + 6 * 16, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst + 7 * 16, _mm256_permute2f128_ps(s3, s7, 0x31));
}

inline void dequant_s8x32_scaled_avx2(__m256i q, __m256 vd, float* dst) noexcept {
    const __m128i lo = _mm256_castsi256_si128(q);
    const __m128i hi = _mm256_extracti128_si256(q, 1);
    _mm256_store_ps(dst +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd));
    _mm256_store_ps(dst +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd));
    _mm256_store_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd));
    _mm256_store_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd));
}

inline void dequant_u8x32_affine_avx2(__m256i q, __m256 vd, __m256 vneg_m, float* dst) noexcept {
    const __m128i lo = _mm256_castsi256_si128(q);
    const __m128i hi = _mm256_extracti128_si256(q, 1);
    _mm256_store_ps(dst +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vd, vneg_m));
    _mm256_store_ps(dst +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vd, vneg_m));
    _mm256_store_ps(dst + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vd, vneg_m));
    _mm256_store_ps(dst + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vd, vneg_m));
}

// SIMD-dequantize nr (1..16) rows of slice [k0, k0+kb) (kb <= 256, multiple of 32) and pack into B_pack[kb * 16]
// using a tiny 2 KiB L1d staging buffer w_tmp[16][32] (never evicts Y_tile or X from 32 KiB L1d!).
inline void pack_w_f32_16x256_avx2(DType          dt,
                                   const uint8_t* w_base,
                                   size_t         row_bytes,
                                   int            nr,
                                   int            k0,
                                   int            kb,
                                   float*         b_pack) noexcept {
    alignas(64) float w_tmp[16][32];
    const int nb = kb >> 5;
    const int b0 = k0 >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask16 = _mm256_set1_epi8(16);
    const __m256i off8   = _mm256_set1_epi8(8);
    const __m256i off16  = _mm256_set1_epi8(16);
    const __m256i off32  = _mm256_set1_epi8(32);
    const __m256i bitmask_q5 = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i shuf_q5 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);

    auto flush_32 = [&](int k_off) noexcept {
        for (int r = nr; r < 16; ++r) {
            _mm256_store_ps(w_tmp[r] +  0, _mm256_setzero_ps());
            _mm256_store_ps(w_tmp[r] +  8, _mm256_setzero_ps());
            _mm256_store_ps(w_tmp[r] + 16, _mm256_setzero_ps());
            _mm256_store_ps(w_tmp[r] + 24, _mm256_setzero_ps());
        }
        for (int k = 0; k < 32; k += 8) {
            transpose_8x8_ps_to_stride16(w_tmp[0] + k, w_tmp[1] + k, w_tmp[2] + k, w_tmp[3] + k,
                                         w_tmp[4] + k, w_tmp[5] + k, w_tmp[6] + k, w_tmp[7] + k,
                                         b_pack + (k_off + k) * 16 + 0);
            transpose_8x8_ps_to_stride16(w_tmp[8] + k, w_tmp[9] + k, w_tmp[10] + k, w_tmp[11] + k,
                                         w_tmp[12] + k, w_tmp[13] + k, w_tmp[14] + k, w_tmp[15] + k,
                                         b_pack + (k_off + k) * 16 + 8);
        }
    };

    if (dt == DType::Q8_0) {
        for (int bi = 0; bi < nb; ++bi) {
            const size_t bo = static_cast<size_t>(b0 + bi) * 34u;
            for (int r = 0; r < nr; ++r) {
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + bo;
                const __m256   vd = _mm256_set1_ps(fp16_to_f32(rd_u16_le(bp)));
                const __m256i  qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2));
                dequant_s8x32_scaled_avx2(qw, vd, w_tmp[r]);
            }
            flush_32(bi << 5);
        }
        return;
    }
    if (dt == DType::Q4_0) {
        for (int bi = 0; bi < nb; ++bi) {
            const size_t bo = static_cast<size_t>(b0 + bi) * 18u;
            for (int r = 0; r < nr; ++r) {
                const uint8_t* bp  = w_base + static_cast<size_t>(r) * row_bytes + bo;
                const __m256   vd  = _mm256_set1_ps(fp16_to_f32(rd_u16_le(bp)));
                const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                const __m256i  qw  = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f), off8);
                dequant_s8x32_scaled_avx2(qw, vd, w_tmp[r]);
            }
            flush_32(bi << 5);
        }
        return;
    }
    if (dt == DType::Q5_0) {
        for (int bi = 0; bi < nb; ++bi) {
            const size_t bo = static_cast<size_t>(b0 + bi) * 22u;
            for (int r = 0; r < nr; ++r) {
                const uint8_t* bp  = w_base + static_cast<size_t>(r) * row_bytes + bo;
                const __m256   vd  = _mm256_set1_ps(fp16_to_f32(rd_u16_le(bp)));
                const uint32_t qh  = rd_u32_le(bp + 2);
                const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
                const __m256i  qlo = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask0f);
                const __m256i  mb  = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(qh)), shuf_q5);
                const __m256i  hi  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(mb, bitmask_q5), bitmask_q5), mask16);
                const __m256i  qw  = _mm256_sub_epi8(_mm256_or_si256(qlo, hi), off16);
                dequant_s8x32_scaled_avx2(qw, vd, w_tmp[r]);
            }
            flush_32(bi << 5);
        }
        return;
    }
    if (dt == DType::Q4_K) {
        const int sb = k0 >> 8;
        const size_t sbo = static_cast<size_t>(sb) * 144u;
        const int g_begin = (k0 & 255) >> 6;
        const int g_end   = g_begin + (kb >> 6);
        float d_arr[16], dmin_arr[16];
        for (int r = 0; r < nr; ++r) {
            const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + sbo;
            d_arr[r]          = fp16_to_f32(rd_u16_le(bp));
            dmin_arr[r]       = fp16_to_f32(rd_u16_le(bp + 2));
        }
        for (int g = g_begin; g < g_end; ++g) {
            const int k_base = (g - g_begin) * 64;
            for (int r = 0; r < nr; ++r) {
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + sbo;
                uint8_t sc0 = 0, m0 = 0;
                get_scale_min_k4(2 * g + 0, bp + 4, sc0, m0);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16 + g * 32));
                dequant_u8x32_affine_avx2(_mm256_and_si256(raw, mask0f),
                                          _mm256_set1_ps(d_arr[r] * static_cast<float>(sc0)),
                                          _mm256_set1_ps(-dmin_arr[r] * static_cast<float>(m0)),
                                          w_tmp[r]);
            }
            flush_32(k_base + 0);
            for (int r = 0; r < nr; ++r) {
                const uint8_t* bp = w_base + static_cast<size_t>(r) * row_bytes + sbo;
                uint8_t sc1 = 0, m1 = 0;
                get_scale_min_k4(2 * g + 1, bp + 4, sc1, m1);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16 + g * 32));
                dequant_u8x32_affine_avx2(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f),
                                          _mm256_set1_ps(d_arr[r] * static_cast<float>(sc1)),
                                          _mm256_set1_ps(-dmin_arr[r] * static_cast<float>(m1)),
                                          w_tmp[r]);
            }
            flush_32(k_base + 32);
        }
        return;
    }
    if (dt == DType::Q6_K) {
        const int sb = k0 >> 8;
        const size_t sbo = static_cast<size_t>(sb) * 210u;
        const int blk_begin = (k0 & 255) >> 7;
        const int blk_end   = blk_begin + (kb >> 7);
        float d_arr[16];
        for (int r = 0; r < nr; ++r) {
            d_arr[r] = fp16_to_f32(rd_u16_le(w_base + static_cast<size_t>(r) * row_bytes + sbo + 208));
        }
        for (int blk = blk_begin; blk < blk_end; ++blk) {
            const int k_base = (blk - blk_begin) * 128;
            for (int j = 0; j < 4; ++j) {
                for (int r = 0; r < nr; ++r) {
                    const uint8_t* bp   = w_base + static_cast<size_t>(r) * row_bytes + sbo;
                    const uint8_t* ql_p = bp + blk * 64;
                    const uint8_t* qh_p = bp + 128 + blk * 32;
                    const int8_t*  sc_p = reinterpret_cast<const int8_t*>(bp + 192) + blk * 8;
                    const __m256i  ql   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_p + ((j & 1) ? 32 : 0)));
                    const __m256i  qh   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_p));
                    const __m256i  ql_n = (j < 2) ? _mm256_and_si256(ql, mask0f)
                                                  : _mm256_and_si256(_mm256_srli_epi16(ql, 4), mask0f);
                    const __m256i  qh_n = (j == 0) ? _mm256_and_si256(qh, mask03)
                                        : (j == 1) ? _mm256_and_si256(_mm256_srli_epi16(qh, 2), mask03)
                                        : (j == 2) ? _mm256_and_si256(_mm256_srli_epi16(qh, 4), mask03)
                                                   : _mm256_and_si256(_mm256_srli_epi16(qh, 6), mask03);
                    const __m256i  qj   = _mm256_sub_epi8(_mm256_or_si256(ql_n, _mm256_slli_epi16(qh_n, 4)), off32);
                    const __m128i  lo   = _mm256_castsi256_si128(qj);
                    const __m128i  hi   = _mm256_extracti128_si256(qj, 1);
                    const __m256   d0   = _mm256_set1_ps(d_arr[r] * static_cast<float>(sc_p[2 * j + 0]));
                    const __m256   d1   = _mm256_set1_ps(d_arr[r] * static_cast<float>(sc_p[2 * j + 1]));
                    _mm256_store_ps(w_tmp[r] +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d0));
                    _mm256_store_ps(w_tmp[r] +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), d0));
                    _mm256_store_ps(w_tmp[r] + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d1));
                    _mm256_store_ps(w_tmp[r] + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), d1));
                }
                flush_32(k_base + j * 32);
            }
        }
        return;
    }
    std::memset(b_pack, 0, static_cast<size_t>(kb) * 16u * sizeof(float));
}

// 100% FMA-bound MR=6 x NR=16 AVX2+FMA micro-kernel (12 YMM acc + 2 B + 2 A = 16 YMM, 0 spills, 2x K-unrolled!)
// Accumulates y_tile[m * 16 + 0..15] += X[m0+m, k0..k0+kb) @ b_pack[0..kb, 0..15]
inline void gemm_f32_panel16_avx2(const float* x_base,
                                  int          x_stride,
                                  int          m0,
                                  int          m_cnt,
                                  int          k0,
                                  int          kb,
                                  const float* b_pack,
                                  float*       y_tile) noexcept {
    int m = 0;
    for (; m + 5 < m_cnt; m += 6) {
        const float* x0 = x_base + static_cast<size_t>(m0 + m + 0) * static_cast<size_t>(x_stride) + k0;
        const float* x1 = x_base + static_cast<size_t>(m0 + m + 1) * static_cast<size_t>(x_stride) + k0;
        const float* x2 = x_base + static_cast<size_t>(m0 + m + 2) * static_cast<size_t>(x_stride) + k0;
        const float* x3 = x_base + static_cast<size_t>(m0 + m + 3) * static_cast<size_t>(x_stride) + k0;
        const float* x4 = x_base + static_cast<size_t>(m0 + m + 4) * static_cast<size_t>(x_stride) + k0;
        const float* x5 = x_base + static_cast<size_t>(m0 + m + 5) * static_cast<size_t>(x_stride) + k0;

        float* yp = y_tile + static_cast<size_t>(m) * 16u;
        __m256 c00 = _mm256_load_ps(yp +  0), c01 = _mm256_load_ps(yp +  8);
        __m256 c10 = _mm256_load_ps(yp + 16), c11 = _mm256_load_ps(yp + 24);
        __m256 c20 = _mm256_load_ps(yp + 32), c21 = _mm256_load_ps(yp + 40);
        __m256 c30 = _mm256_load_ps(yp + 48), c31 = _mm256_load_ps(yp + 56);
        __m256 c40 = _mm256_load_ps(yp + 64), c41 = _mm256_load_ps(yp + 72);
        __m256 c50 = _mm256_load_ps(yp + 80), c51 = _mm256_load_ps(yp + 88);

        const float* bp = b_pack;
        for (int k = 0; k < kb; k += 2) {
            __m256 b0 = _mm256_load_ps(bp + 0);
            __m256 b1 = _mm256_load_ps(bp + 8);
            __m256 a0 = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
            __m256 a1 = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
            a0        = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(a0, b0, c20); c21 = _mm256_fmadd_ps(a0, b1, c21);
            a1        = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(a1, b0, c30); c31 = _mm256_fmadd_ps(a1, b1, c31);
            a0        = _mm256_broadcast_ss(x4 + k); c40 = _mm256_fmadd_ps(a0, b0, c40); c41 = _mm256_fmadd_ps(a0, b1, c41);
            a1        = _mm256_broadcast_ss(x5 + k); c50 = _mm256_fmadd_ps(a1, b0, c50); c51 = _mm256_fmadd_ps(a1, b1, c51);

            b0        = _mm256_load_ps(bp + 16);
            b1        = _mm256_load_ps(bp + 24);
            a0        = _mm256_broadcast_ss(x0 + k + 1); c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
            a1        = _mm256_broadcast_ss(x1 + k + 1); c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
            a0        = _mm256_broadcast_ss(x2 + k + 1); c20 = _mm256_fmadd_ps(a0, b0, c20); c21 = _mm256_fmadd_ps(a0, b1, c21);
            a1        = _mm256_broadcast_ss(x3 + k + 1); c30 = _mm256_fmadd_ps(a1, b0, c30); c31 = _mm256_fmadd_ps(a1, b1, c31);
            a0        = _mm256_broadcast_ss(x4 + k + 1); c40 = _mm256_fmadd_ps(a0, b0, c40); c41 = _mm256_fmadd_ps(a0, b1, c41);
            a1        = _mm256_broadcast_ss(x5 + k + 1); c50 = _mm256_fmadd_ps(a1, b0, c50); c51 = _mm256_fmadd_ps(a1, b1, c51);
            bp += 32;
        }
        _mm256_store_ps(yp +  0, c00); _mm256_store_ps(yp +  8, c01);
        _mm256_store_ps(yp + 16, c10); _mm256_store_ps(yp + 24, c11);
        _mm256_store_ps(yp + 32, c20); _mm256_store_ps(yp + 40, c21);
        _mm256_store_ps(yp + 48, c30); _mm256_store_ps(yp + 56, c31);
        _mm256_store_ps(yp + 64, c40); _mm256_store_ps(yp + 72, c41);
        _mm256_store_ps(yp + 80, c50); _mm256_store_ps(yp + 88, c51);
    }
    if (m + 3 < m_cnt) {
        const float* x0 = x_base + static_cast<size_t>(m0 + m + 0) * static_cast<size_t>(x_stride) + k0;
        const float* x1 = x_base + static_cast<size_t>(m0 + m + 1) * static_cast<size_t>(x_stride) + k0;
        const float* x2 = x_base + static_cast<size_t>(m0 + m + 2) * static_cast<size_t>(x_stride) + k0;
        const float* x3 = x_base + static_cast<size_t>(m0 + m + 3) * static_cast<size_t>(x_stride) + k0;
        float* yp = y_tile + static_cast<size_t>(m) * 16u;
        __m256 c00 = _mm256_load_ps(yp +  0), c01 = _mm256_load_ps(yp +  8);
        __m256 c10 = _mm256_load_ps(yp + 16), c11 = _mm256_load_ps(yp + 24);
        __m256 c20 = _mm256_load_ps(yp + 32), c21 = _mm256_load_ps(yp + 40);
        __m256 c30 = _mm256_load_ps(yp + 48), c31 = _mm256_load_ps(yp + 56);
        const float* bp = b_pack;
        for (int k = 0; k < kb; ++k) {
            const __m256 b0 = _mm256_load_ps(bp + 0), b1 = _mm256_load_ps(bp + 8);
            bp += 16;
            __m256 a0 = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
            __m256 a1 = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
            a0        = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(a0, b0, c20); c21 = _mm256_fmadd_ps(a0, b1, c21);
            a1        = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(a1, b0, c30); c31 = _mm256_fmadd_ps(a1, b1, c31);
        }
        _mm256_store_ps(yp +  0, c00); _mm256_store_ps(yp +  8, c01);
        _mm256_store_ps(yp + 16, c10); _mm256_store_ps(yp + 24, c11);
        _mm256_store_ps(yp + 32, c20); _mm256_store_ps(yp + 40, c21);
        _mm256_store_ps(yp + 48, c30); _mm256_store_ps(yp + 56, c31);
        m += 4;
    }
    if (m + 1 < m_cnt) {
        const float* x0 = x_base + static_cast<size_t>(m0 + m + 0) * static_cast<size_t>(x_stride) + k0;
        const float* x1 = x_base + static_cast<size_t>(m0 + m + 1) * static_cast<size_t>(x_stride) + k0;
        float* yp = y_tile + static_cast<size_t>(m) * 16u;
        __m256 c00 = _mm256_load_ps(yp +  0), c01 = _mm256_load_ps(yp +  8);
        __m256 c10 = _mm256_load_ps(yp + 16), c11 = _mm256_load_ps(yp + 24);
        const float* bp = b_pack;
        for (int k = 0; k < kb; ++k) {
            const __m256 b0 = _mm256_load_ps(bp + 0), b1 = _mm256_load_ps(bp + 8);
            bp += 16;
            const __m256 a0 = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
            const __m256 a1 = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
        }
        _mm256_store_ps(yp +  0, c00); _mm256_store_ps(yp +  8, c01);
        _mm256_store_ps(yp + 16, c10); _mm256_store_ps(yp + 24, c11);
        m += 2;
    }
    if (m < m_cnt) {
        const float* x0 = x_base + static_cast<size_t>(m0 + m) * static_cast<size_t>(x_stride) + k0;
        float* yp       = y_tile + static_cast<size_t>(m) * 16u;
        __m256 c00      = _mm256_load_ps(yp + 0);
        __m256 c01      = _mm256_load_ps(yp + 8);
        const float* bp = b_pack;
        for (int k = 0; k < kb; ++k) {
            const __m256 b0 = _mm256_load_ps(bp + 0), b1 = _mm256_load_ps(bp + 8);
            bp += 16;
            const __m256 a0 = _mm256_broadcast_ss(x0 + k);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);
        }
        _mm256_store_ps(yp + 0, c00);
        _mm256_store_ps(yp + 8, c01);
    }
}
#endif

} // namespace cpu_quant_detail

// ============================================================================
// 底层算子目录（Kernel Catalog）：CPU 后端可供编译期选择的 Linear / GateUp / QKV 实现
//   cpu.q8dot  : 激活一次量化为 Q8_1 后整数 SIMD 点积（M=1 NR=4 GEMV / M>1 L1d 分块 4x4 panel）
//   cpu.f32fma : AVX2+FMA 压缩权重即时解包 FP32 MR=6xNR=16 panel（仅 x86 AVX2 构建，M>=2）
//   cpu.rowdot : 逐行反量化到 L1 + FP32 点积（激活保持 FP32，精度最高）
// 未选择（Auto）时沿用原默认启发式（prefer_avx2_fma_prefill: M>=12 走 FMA，否则 Q8_1）。
// ============================================================================
enum class CpuLinKernel : uint8_t { Auto, Q8Dot, F32Fma, RowDot };

inline CpuLinKernel parse_cpu_kernel(const std::string* id) noexcept {
    if (!id || id->empty()) return CpuLinKernel::Auto;
    if (*id == "cpu.q8dot") return CpuLinKernel::Q8Dot;
    if (*id == "cpu.rowdot") return CpuLinKernel::RowDot;
#if defined(__AVX2__) && defined(__FMA__)
    if (*id == "cpu.f32fma") return CpuLinKernel::F32Fma;
#endif
    return CpuLinKernel::Auto;
}

// 对支持 Q8_1 点积的权重：是否走 AVX2 FP32 FMA panel 路径
inline bool cpu_linear_use_fma(CpuLinKernel kk, int M) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    switch (kk) {
        case CpuLinKernel::F32Fma: return M > 1;
        case CpuLinKernel::Q8Dot:
        case CpuLinKernel::RowDot: return false;
        case CpuLinKernel::Auto:   break;
    }
    return cpu_quant_detail::prefer_avx2_fma_prefill(M);
#else
    (void)kk;
    (void)M;
    return false;
#endif
}

inline std::vector<KernelVariantDesc> cpu_kernel_catalog() {
    const uint32_t q32  = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) | dtype_bit(DType::Q5_0);
    const uint32_t qk   = dtype_bit(DType::Q4_K) | dtype_bit(DType::Q6_K);
    const uint32_t lin  = kernel_op_class_bit(KernelOpClass::Linear);
    const uint32_t all3 = lin | kernel_op_class_bit(KernelOpClass::GateUp) | kernel_op_class_bit(KernelOpClass::QKV);
    std::vector<KernelVariantDesc> cat;
    cat.push_back(KernelVariantDesc{"cpu.q8dot", all3, q32, 1, INT_MAX, 32});
    cat.push_back(KernelVariantDesc{"cpu.q8dot", all3, qk, 1, INT_MAX, 256});
#if defined(__AVX2__) && defined(__FMA__)
    cat.push_back(KernelVariantDesc{"cpu.f32fma", all3, q32, 2, INT_MAX, 32});
    cat.push_back(KernelVariantDesc{"cpu.f32fma", all3, qk, 2, INT_MAX, 256});
#endif
    cat.push_back(KernelVariantDesc{"cpu.rowdot", lin, q32, 1, INT_MAX, 32});
    cat.push_back(KernelVariantDesc{"cpu.rowdot", lin, qk, 1, INT_MAX, 256});
    return cat;
}

// 纯 CPU 参考后端（零第三方依赖，支持压缩量化直算 GEMV、空模型初始化、前向推理与完整反向传播 AdamW/SGD 训练）
class CpuBackend final : public Backend {
public:
    struct Tensor2D {
        int                cols        = 0;       // feature_dim / in_features
        int                rows        = 0;       // batch_size / out_features
        std::vector<float> data;                  // row-major [rows, cols]
        int                ring_len    = 0;       // non-zero for Ring cache view
        int                logical_len = 0;       // total logical tokens written for Ring cache view
        const float*       view_ptr    = nullptr; // non-null for zero-copy KV cache views
        float*             arena_ptr   = nullptr; // non-null for L3-resident physical buffer arena
        std::vector<int>   nd_shape;              // optional N-D shape (empty => 2D {rows, cols})

        std::vector<int> eff_shape() const {
            if (!nd_shape.empty()) return nd_shape;
            return {rows, cols};
        }

        inline const float* cptr() const noexcept {
            return view_ptr ? view_ptr : (arena_ptr ? arena_ptr : data.data());
        }
        inline float* mptr() noexcept {
            return arena_ptr ? arena_ptr : data.data();
        }
        inline size_t numel() const noexcept {
            return static_cast<size_t>(std::max(0, rows)) * static_cast<size_t>(std::max(0, cols));
        }
    };

    struct QuantWeight {
        int                    cols       = 0;
        int                    rows       = 0;
        DType                  dtype      = DType::F32;
        size_t                 row_bytes  = 0;
        std::vector<uint8_t>   bytes;      // owned heap storage (non-mmap path)
        const uint8_t*         mmap_ptr   = nullptr; // zero-copy view into mmap_file_
        size_t                 mmap_bytes = 0;
        io::MlxAffineQuantMeta mlx_affine;

        inline const uint8_t* data_ptr() const noexcept {
            return mmap_ptr ? mmap_ptr : bytes.data();
        }
        inline size_t data_bytes() const noexcept {
            return mmap_ptr ? mmap_bytes : bytes.size();
        }
    };

    struct MmapFile {
        uint8_t* ptr  = nullptr;
        size_t   size = 0;

        void reset() noexcept {
#ifdef LLMOO_CPU_HAS_POSIX_MMAP
            if (ptr && size > 0) {
                ::munmap(ptr, size);
            }
#endif
            ptr  = nullptr;
            size = 0;
        }
        ~MmapFile() { reset(); }
    };

    struct PagedCacheSlotRef {
        std::string cache_name;
        int         layer_idx = 0;
        int         window    = 0; // >0 for PagedRing
    };

    struct Grid3D {
        int t = 0;
        int h = 0;
        int w = 0;
        bool valid() const noexcept { return t > 0 && h > 0 && w > 0; }
    };

    struct ExecCtx {
        int                                                  batch                = 1;
        int                                                  num_batches          = 1; // CFG batching (B >= 1; 1 for LLMs)
        std::vector<int>                                     cross_attn_valid_lens;    // Optional per-batch valid KV len for padded cross-attn
        std::unordered_map<std::string, Grid3D>              slot_grid_3d;             // Live (T, H, W) per slot for 3D Conv / DepthToSpace / GroupNorm
        int                                                  n_past               = 0;
        bool                                                 is_training          = false;
        bool                                                 can_slice_last_token = false;
        const std::vector<int32_t>*                          tokens               = nullptr;
        const CompiledIR*                                    compiled             = nullptr;
        size_t                                               op_idx               = 0;
        const FusedExecStep*                                 cur_step             = nullptr; // 当前执行的计划 step（携带 kernel_choices）
        std::unordered_map<std::string, Tensor2D>            slots;
        // L3-resident liveness-colored physical activation arena (owned by CpuBackend)
        std::vector<std::vector<float>>*                     phys_arena           = nullptr;
        // Reusable persistent Q8_1 activation scratch + slot cache (owned by CpuBackend)
        cpu_quant_detail::QuantizedActQ8_1*                  q8_scratch           = nullptr;
        bool                                                 q8_valid             = false;
        std::string                                          q8_slot_name;
        const float*                                         q8_src_ptr           = nullptr;
        int                                                  q8_m                 = 0;
        int                                                  q8_k                 = 0;
        // Phase 3B ragged/paged execution context (nullptr when running normal B=1 execute)
        const RaggedBatchEnvelope*                           ragged_env           = nullptr;
        PagedKvPool*                                         paged_pool           = nullptr;
        std::unordered_map<std::string, PagedCacheSlotRef>   paged_refs;
    };

    static inline bool can_use_phys_arena(const CompiledIR& compiled) noexcept {
        if (compiled.slot_to_phys_buf.empty() || compiled.phys_buf_dims.empty()) return false;
        for (const auto& nd : compiled.ir.ops) {
            switch (nd.op) {
                case OpType::EMBEDDING:
                case OpType::SCALE:
                case OpType::RMS_NORM:
                case OpType::LINEAR:
                case OpType::ROPE_NEOX:
                case OpType::CACHE_APPEND:
                case OpType::CACHE_RING:
                case OpType::GQA_ATTENTION:
                case OpType::RESIDUAL_ADD:
                case OpType::SWIGLU:
                case OpType::GEGLU:
                    break;
                default:
                    return false;
            }
        }
        return true;
    }

    static inline bool shares_phys_buf(const ExecCtx& c, const std::string& a, const std::string& b) noexcept {
        if (a == b) return true;
        if (!c.phys_arena || !c.compiled) return false;
        auto ia = c.compiled->slot_to_phys_buf.find(a);
        auto ib = c.compiled->slot_to_phys_buf.find(b);
        return ia != c.compiled->slot_to_phys_buf.end() &&
               ib != c.compiled->slot_to_phys_buf.end() &&
               ia->second == ib->second;
    }

    void prepare_phys_arena(const CompiledIR& compiled, int batch, bool can_slice_last_token) {
        const size_t n_bufs = compiled.phys_buf_dims.size();
        if (phys_arena_.size() < n_bufs) phys_arena_.resize(n_bufs);
        int logits_pid = -1;
        if (auto it = compiled.slot_to_phys_buf.find("logits"); it != compiled.slot_to_phys_buf.end()) {
            logits_pid = it->second;
        }
        const bool will_slice = can_slice_last_token && (compiled.prefill_last_token_slice_op >= 0);
        for (size_t pid = 0; pid < n_bufs; ++pid) {
            const int dim = compiled.phys_buf_dims[pid];
            if (dim <= 0) continue;
            const int    eff_rows = (static_cast<int>(pid) == logits_pid && will_slice) ? 1 : batch;
            const size_t need     = static_cast<size_t>(std::max(1, eff_rows)) * static_cast<size_t>(dim);
            if (phys_arena_[pid].size() < need) {
                phys_arena_[pid].resize(need);
            }
        }
    }

    // Zero-alloc output slot reuse helper (prefers L3-resident liveness-colored phys_arena_).
    static inline Tensor2D& prepare_out_slot(ExecCtx&           c,
                                             const std::string& name,
                                             int                cols,
                                             int                rows,
                                             bool               zero_init = false) {
        Tensor2D& y   = c.slots[name];
        y.cols        = cols;
        y.rows        = rows;
        y.ring_len    = 0;
        y.logical_len = 0;
        y.view_ptr    = nullptr;
        y.arena_ptr   = nullptr;
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        if (c.phys_arena && c.compiled) {
            auto pit = c.compiled->slot_to_phys_buf.find(name);
            if (pit != c.compiled->slot_to_phys_buf.end()) {
                const int pid = pit->second;
                if (pid >= 0 && static_cast<size_t>(pid) < c.phys_arena->size()) {
                    auto& buf = (*c.phys_arena)[static_cast<size_t>(pid)];
                    if (buf.size() < n) buf.resize(n);
                    y.arena_ptr = buf.data();
                    if (zero_init && n > 0u) {
                        std::memset(y.arena_ptr, 0, n * sizeof(float));
                    }
                    if (c.q8_valid && c.q8_src_ptr == y.arena_ptr) c.q8_valid = false;
                    return y;
                }
            }
        }
        if (y.data.size() != n) {
            y.data.resize(n);
        }
        if (zero_init && n > 0u) {
            std::memset(y.data.data(), 0, n * sizeof(float));
        }
        if (c.q8_valid && c.q8_src_ptr == y.data.data()) c.q8_valid = false;
        return y;
    }

    // Quantizes input slot ONCE to Q8_1 and caches it across shared-input linears (FusedQKV, FusedGateUp, etc.).
    const cpu_quant_detail::QuantizedActQ8_1& ensure_q8_activation(ExecCtx&           c,
                                                                   const std::string& slot_name,
                                                                   const Tensor2D&    x,
                                                                   int                K) {
        cpu_quant_detail::QuantizedActQ8_1& q8 = c.q8_scratch ? *c.q8_scratch : q8_act_;
        const float* xp = x.cptr();
        if (c.q8_valid && c.q8_slot_name == slot_name && c.q8_src_ptr == xp && c.q8_m == x.rows && c.q8_k == K) {
            return q8;
        }
        cpu_quant_detail::quantize_matrix_f32_to_q8_1(xp, x.rows, x.cols, K, q8);
        c.q8_valid     = true;
        c.q8_slot_name = slot_name;
        c.q8_src_ptr   = xp;
        c.q8_m         = x.rows;
        c.q8_k         = K;
        return q8;
    }

    struct CpuTelemetryRecord {
        int         step_idx       = 0;
        int         op_begin       = 0;
        int         op_end         = 0;
        std::string step_kind;
        std::string weight_name;
        DType       planned_dtype  = DType::UNKNOWN;
        DType       executed_dtype = DType::UNKNOWN;
        bool        used_fast_path = true;
        double      latency_us     = 0.0;
        size_t      bytes_read     = 0;
    };

    struct SavedOpTensors {
        Tensor2D in0;
        Tensor2D in1;
        Tensor2D in2;
        Tensor2D out;
    };

    struct CpuCacheBank {
        ResolvedCacheSpec               spec;
        std::vector<std::vector<float>> layers; // each [length * feature_dim]
        std::vector<int>                filled; // current valid len per layer
    };

    const char* name() const override { return "CPU"; }

    TargetCapabilities capabilities() const override {
        TargetCapabilities caps;
        caps.target_name        = "CPU";
        caps.supported_ops_mask = 0;
        caps.allow_op(OpType::EMBEDDING);
        caps.allow_op(OpType::RMS_NORM);
        caps.allow_op(OpType::LINEAR);
        caps.allow_op(OpType::ROPE_NEOX);
        caps.allow_op(OpType::CACHE_APPEND);
        caps.allow_op(OpType::CACHE_RING);
        caps.allow_op(OpType::CACHE_SET);
        caps.allow_op(OpType::GQA_ATTENTION);
        caps.allow_op(OpType::BIDIR_ATTENTION);
        caps.allow_op(OpType::SWIGLU);
        caps.allow_op(OpType::GEGLU);
        caps.allow_op(OpType::LAYER_NORM);
        caps.allow_op(OpType::SLICE_QKV);
        caps.allow_op(OpType::RELU);
        caps.allow_op(OpType::GELU);
        caps.allow_op(OpType::SILU);
        caps.allow_op(OpType::SIGMOID);
        caps.allow_op(OpType::EW_MUL);
        caps.allow_op(OpType::EW_ADD);
        caps.allow_op(OpType::SCALE);
        caps.allow_op(OpType::SLICE);
        caps.allow_op(OpType::CONV1D);
        caps.allow_op(OpType::CROSS_ATTENTION);
        caps.allow_op(OpType::MEAN_POOL);
        caps.allow_op(OpType::L2_NORM);
        caps.allow_op(OpType::TRANSPOSE);
        caps.allow_op(OpType::RESIDUAL_ADD);
        caps.allow_op(OpType::TANH);
        caps.allow_op(OpType::EXP);
        caps.allow_op(OpType::LOG);
        caps.allow_op(OpType::SQRT);
        caps.allow_op(OpType::RSQRT);
        caps.allow_op(OpType::SQR);
        caps.allow_op(OpType::ABS);
        caps.allow_op(OpType::NEG);
        caps.allow_op(OpType::COS);
        caps.allow_op(OpType::SIN);
        caps.allow_op(OpType::CLAMP);
        caps.allow_op(OpType::SOFTPLUS);
        caps.allow_op(OpType::ADD_SCALAR);
        caps.allow_op(OpType::EW_SUB);
        caps.allow_op(OpType::EW_DIV);
        caps.allow_op(OpType::EW_MINMAX);
        caps.allow_op(OpType::REDUCE_MEAN);
        caps.allow_op(OpType::REDUCE_SUM);
        caps.allow_op(OpType::REDUCE_MAX);
        caps.allow_op(OpType::SOFTMAX);
        caps.allow_op(OpType::MATMUL);
        caps.allow_op(OpType::CONCAT);
        caps.allow_op(OpType::REPEAT);
        caps.allow_op(OpType::WHERE);
        caps.allow_op(OpType::CONV2D);
        caps.allow_op(OpType::GROUP_NORM);
        caps.allow_op(OpType::SPATIAL_2D);
        caps.allow_op(OpType::TOPK);
        caps.allow_op(OpType::MOE_DISPATCH);
        caps.allow_op(OpType::CONV3D);
        caps.allow_op(OpType::CONV_TRANSPOSE_1D);
        caps.allow_op(OpType::PAD);
        caps.allow_op(OpType::GATHER);
        caps.fuse_qkv                 = true;
        caps.fuse_gate_up_swiglu      = true;
        caps.fuse_gate_up_geglu       = true;
        caps.allow_mixed_quant_fusion = true;
        caps.fuse_elem_chain          = true;
        caps.fuse_moe_router_topk     = true;
        caps.preferred_kv_dtype       = DType::F32;
        caps.kernel_catalog           = cpu_kernel_catalog();
        caps.fast_quant_mask          = dtype_bit(DType::F32)    | dtype_bit(DType::F16)  | dtype_bit(DType::BF16) |
                                        dtype_bit(DType::Q8_0)   | dtype_bit(DType::Q4_0) | dtype_bit(DType::Q4_1) |
                                        dtype_bit(DType::Q5_0)   | dtype_bit(DType::Q5_1) |
                                        dtype_bit(DType::Q2_K)   | dtype_bit(DType::Q3_K) |
                                        dtype_bit(DType::Q4_K)   | dtype_bit(DType::Q5_K) | dtype_bit(DType::Q6_K) |
                                        dtype_bit(DType::IQ4_NL) | dtype_bit(DType::IQ4_XS);
        return caps;
    }

    HardwareSpec hardware_spec() const override {
        HardwareSpec hw;
        const int nt           = std::max(1, CpuThreadPool::instance().num_threads());
        hw.device_name         = "CPU(" + std::to_string(nt) + "T)";
        hw.compute_units       = nt;
#if defined(__APPLE__) && defined(__aarch64__)
        hw.peak_bw_gbps        = 400.0;
        hw.sustained_bw_gbps   = 180.0;
        hw.peak_compute_tflops = 0.12 * static_cast<double>(nt);
#elif defined(__AVX2__) && defined(__FMA__)
        hw.peak_bw_gbps        = 42.0;
        hw.sustained_bw_gbps   = 28.0;
        hw.peak_compute_tflops = 0.08 * static_cast<double>(nt);
#else
        hw.peak_bw_gbps        = 60.0;
        hw.sustained_bw_gbps   = 35.0;
        hw.peak_compute_tflops = 0.05 * static_cast<double>(nt);
#endif
        return hw;
    }

    bool is_unified_memory() const noexcept LLMOO_CPU_PLUGIN_OVERRIDE { return false; }

    void set_profiling_enabled(bool enabled) LLMOO_CPU_PLUGIN_OVERRIDE {
        profiling_enabled_ = enabled;
        if (!enabled) telemetry_records_.clear();
    }

#ifdef LLMOO_HAS_OP_TELEMETRY
    std::vector<OpTelemetryEntry> take_step_telemetry() override {
        std::vector<OpTelemetryEntry> out;
        out.reserve(telemetry_records_.size());
        for (const auto& r : telemetry_records_) {
            OpTelemetryEntry e;
            e.step_idx       = r.step_idx;
            e.op_begin       = r.op_begin;
            e.op_end         = r.op_end;
            e.step_kind      = r.step_kind;
            e.weight_name    = r.weight_name;
            e.planned_dtype  = r.planned_dtype;
            e.executed_dtype = r.executed_dtype;
            e.used_fast_path = r.used_fast_path;
            e.latency_us     = r.latency_us;
            e.bytes_read     = r.bytes_read;
            out.push_back(std::move(e));
        }
        telemetry_records_.clear();
        return out;
    }
#endif

    std::vector<CpuTelemetryRecord> take_cpu_telemetry() {
        auto out = std::move(telemetry_records_);
        telemetry_records_.clear();
        return out;
    }

    void set_runtime_schedule_json(const std::string& json_str) LLMOO_CPU_PLUGIN_OVERRIDE {
        if (json_str.empty()) return;
        try {
            auto j = nlohmann::json::parse(json_str);
            if (!j.is_object()) return;
            if (j.contains("cpu_threads_override") && j["cpu_threads_override"].is_number_integer()) {
                const int nt = j["cpu_threads_override"].get<int>();
                if (nt > 0) CpuThreadPool::instance().set_num_threads(nt);
            } else if (j.contains("num_threads") && j["num_threads"].is_number_integer()) {
                const int nt = j["num_threads"].get<int>();
                if (nt > 0) CpuThreadPool::instance().set_num_threads(nt);
            }
            if (j.contains("active_spin_us") && j["active_spin_us"].is_number_integer()) {
                CpuThreadPool::instance().set_active_spin_us(j["active_spin_us"].get<int>());
            }
            if (j.contains("prefill_fuse_qkv") && j["prefill_fuse_qkv"].is_boolean()) {
                sched_fuse_qkv_ = j["prefill_fuse_qkv"].get<bool>();
            }
            if (j.contains("prefill_fuse_gate_up") && j["prefill_fuse_gate_up"].is_boolean()) {
                sched_fuse_gate_up_ = j["prefill_fuse_gate_up"].get<bool>();
            }
            if (j.contains("loras") && j["loras"].is_array()) {
                pending_loras_.clear();
                for (const auto& item : j["loras"]) {
                    if (!item.is_object()) continue;
                    io::LoraLoadSpec sp;
                    sp.path     = item.value("path", std::string());
                    sp.strength = item.value("strength", 1.0f);
                    if (!sp.path.empty() && std::fabs(sp.strength) >= 1e-9f) {
                        pending_loras_.push_back(std::move(sp));
                    }
                }
            }
            if (j.contains("weight_load_hints") && j["weight_load_hints"].is_object()) {
                pending_weight_hints_ = io::WeightLoadHints::from_json(j["weight_load_hints"]);
            }
        } catch (...) {
        }
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx,
                                    ModelConfig&                    out_cfg,
                                    VocabData&                      out_vocab,
                                    TensorShapeMap&                 out_weight_shapes) LLMOO_CPU_PLUGIN_OVERRIDE {
        (void)max_ctx;
        return load_parsed_model_impl(parsed, &allowed_weights, out_cfg, out_vocab, out_weight_shapes);
    }

    bool load_parsed_model_filtered(const io::ParsedModel&          parsed,
                                    const std::vector<std::string>& allowed_weights,
                                    int                             max_ctx) LLMOO_CPU_PLUGIN_OVERRIDE {
        ModelConfig    cfg;
        VocabData      vocab;
        TensorShapeMap shapes;
        return load_parsed_model_filtered(parsed, allowed_weights, max_ctx, cfg, vocab, shapes);
    }

    bool load_parsed_model(const io::ParsedModel& parsed,
                           ModelConfig&           out_cfg,
                           VocabData&             out_vocab,
                           TensorShapeMap&        out_weight_shapes) override {
        return load_parsed_model_impl(parsed, nullptr, out_cfg, out_vocab, out_weight_shapes);
    }

    bool load_parsed_model_impl(const io::ParsedModel&          parsed,
                                const std::vector<std::string>* allowed_weights,
                                ModelConfig&                    out_cfg,
                                VocabData&                      out_vocab,
                                TensorShapeMap&                 out_weight_shapes) {
        cfg_      = parsed.cfg;
        out_cfg   = cfg_;
        out_vocab = parsed.vocab;

        weights_.clear();
        qweights_.clear();
        mmap_file_.reset();
        weight_shapes_.clear();
        weight_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        persistent_slots_.clear();
        phys_arena_.clear();
        rope_cache_.clear();
        rope3d_cache_.clear();
        adam_step_ = 0;
        out_weight_shapes.clear();

        std::unordered_set<std::string> filter_set;
        if (allowed_weights && !allowed_weights->empty()) {
            filter_set.reserve(allowed_weights->size() * 2u);
            for (const auto& nm : *allowed_weights) filter_set.insert(nm);
            // Preserve tied embedding fallback when output.weight is requested
            if (filter_set.count("output.weight")) {
                filter_set.insert("token_embd.weight");
            }
        }

        for (const auto& raw_t : parsed.tensors) {
            if (!filter_set.empty() && !filter_set.count(raw_t.name)) {
                continue;
            }
            if (raw_t.dims.size() == 2) {
                const int cols = static_cast<int>(raw_t.dims[0]);
                const int rows = static_cast<int>(raw_t.dims[1]);
                const bool can_mlx = raw_t.mlx_affine.enabled &&
                                     (raw_t.mlx_affine.bits == 4 || raw_t.mlx_affine.bits == 8) &&
                                     raw_t.mlx_affine.group_size > 0 &&
                                     cols > 0 && (cols % raw_t.mlx_affine.group_size) == 0 &&
                                     ((cols * raw_t.mlx_affine.bits) % 32) == 0;
                const size_t blk_e = dtype_block_elems(raw_t.dtype);
                const bool can_gguf_q = !raw_t.mlx_affine.enabled &&
                                        dtype_is_quantized(raw_t.dtype) &&
                                        cols > 0 && (static_cast<size_t>(cols) % blk_e) == 0u;
                const bool can_compact_f16 = !raw_t.mlx_affine.enabled &&
                                             (raw_t.dtype == DType::F16 || raw_t.dtype == DType::BF16) &&
                                             cols > 0 && rows > 0;
                if (can_mlx || can_gguf_q || can_compact_f16) {
                    const size_t row_bytes = can_mlx
                                                 ? ((static_cast<size_t>(cols) * static_cast<size_t>(raw_t.mlx_affine.bits)) / 8u)
                                                 : (can_compact_f16
                                                        ? (static_cast<size_t>(cols) * 2u)
                                                        : dtype_nbytes(raw_t.dtype, static_cast<size_t>(cols)));
                    const size_t need_bytes = static_cast<size_t>(rows) * row_bytes;
                    if (raw_t.bytes.size() >= need_bytes) {
                        QuantWeight qw;
                        qw.cols       = cols;
                        qw.rows       = rows;
                        qw.dtype      = raw_t.dtype;
                        qw.row_bytes  = row_bytes;
                        qw.bytes      = raw_t.bytes;
                        qw.mlx_affine = raw_t.mlx_affine;
                        const size_t storage_b = qw.bytes.size() +
                                                 qw.mlx_affine.scales.size() +
                                                 qw.mlx_affine.biases.size();
                        qweights_[raw_t.name]         = std::move(qw);
                        weight_shapes_[raw_t.name]    = raw_t.dims;
                        weight_order_.push_back(raw_t.name);
                        out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, raw_t.dtype, storage_b};
                        continue;
                    }
                }
            }

            Tensor2D t;
            if (raw_t.dims.size() == 1) {
                t.cols = static_cast<int>(raw_t.dims[0]);
                t.rows = 1;
            } else if (raw_t.dims.size() == 2) {
                t.cols = static_cast<int>(raw_t.dims[0]);
                t.rows = static_cast<int>(raw_t.dims[1]);
            } else if (raw_t.dims.size() == 3) {
                t.cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1]);
                t.rows = static_cast<int>(raw_t.dims[2]);
            } else if (raw_t.dims.size() == 4) {
                // [Cin_g, Kh, Kw, Cout] stored row-major as [Cout, Kh * Kw * Cin_g]
                t.cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1] * raw_t.dims[2]);
                t.rows = static_cast<int>(raw_t.dims[3]);
            } else if (raw_t.dims.size() == 5) {
                // [Cin_g, Kw, Kh, Kt, Cout] stored row-major as [Cout, Kt * Kh * Kw * Cin_g]
                t.cols = static_cast<int>(raw_t.dims[0] * raw_t.dims[1] * raw_t.dims[2] * raw_t.dims[3]);
                t.rows = static_cast<int>(raw_t.dims[4]);
            } else {
                std::fprintf(stderr, "[llmoo/cpu] Unsupported tensor rank %zu for '%s'\n",
                             raw_t.dims.size(), raw_t.name.c_str());
                return false;
            }
            std::string dec_err;
            if (!io::decode_tensor_f32(raw_t, t.data, &dec_err)) {
                std::fprintf(stderr, "[llmoo/cpu] Failed to decode tensor '%s': %s\n",
                             raw_t.name.c_str(), dec_err.c_str());
                return false;
            }
            const size_t n = static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols);
            if (t.data.size() != n) {
                std::fprintf(stderr, "[llmoo/cpu] Decoded size mismatch for '%s'\n", raw_t.name.c_str());
                return false;
            }
            weights_[raw_t.name]          = std::move(t);
            weight_shapes_[raw_t.name]    = raw_t.dims;
            weight_order_.push_back(raw_t.name);
            out_weight_shapes[raw_t.name] = TensorShape{raw_t.dims, DType::F32, n * sizeof(float)};
        }
        return true;
    }

#ifdef LLMOO_CPU_HAS_POSIX_MMAP
    bool load_gguf_mmap(const char*     gguf_path,
                        int             max_ctx,
                        ModelConfig&    out_cfg,
                        VocabData&      out_vocab,
                        TensorShapeMap& out_weight_shapes) {
        if (!gguf_path || gguf_path[0] == '\0') return false;
        const int fd = ::open(gguf_path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
            ::close(fd);
            return false;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED || !mapped) return false;

        const uint8_t* base = static_cast<const uint8_t*>(mapped);
        if (std::memcmp(base, "GGUF", 4) != 0) {
            ::munmap(mapped, file_size);
            return false;
        }

        // RAII guard for mapped region until committed to mmap_file_.
        struct LocalMapGuard {
            void*  p = nullptr;
            size_t n = 0;
            ~LocalMapGuard() { if (p && n > 0) ::munmap(p, n); }
        } guard{mapped, file_size};

        size_t pos = 4;
        auto read_pod = [&](auto& v) -> bool {
            if (sizeof(v) > file_size - pos) return false;
            std::memcpy(&v, base + pos, sizeof(v));
            pos += sizeof(v);
            return true;
        };
        auto read_str = [&](std::string& s) -> bool {
            uint64_t len = 0;
            if (!read_pod(len) || len > file_size - pos) return false;
            s.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
            pos += static_cast<size_t>(len);
            return true;
        };
        auto skip_bytes = [&](size_t n) -> bool {
            if (n > file_size - pos) return false;
            pos += n;
            return true;
        };
        std::function<bool(uint32_t)> skip_val;
        auto skip_arr = [&](uint32_t etype, uint64_t count) -> bool {
            size_t fsz = 0;
            switch (etype) {
                case 0: case 1: case 7:   fsz = 1; break; // UINT8/INT8/BOOL
                case 2: case 3:           fsz = 2; break; // UINT16/INT16
                case 4: case 5: case 6:   fsz = 4; break; // UINT32/INT32/FLOAT32
                case 10: case 11: case 12: fsz = 8; break; // UINT64/INT64/FLOAT64
                default: break;
            }
            if (fsz > 0) {
                if (count > (file_size - pos) / fsz) return false;
                return skip_bytes(static_cast<size_t>(count * fsz));
            }
            if (etype == 8) { // STRING
                for (uint64_t i = 0; i < count; ++i) {
                    uint64_t sl = 0;
                    if (!read_pod(sl) || sl > file_size - pos) return false;
                    pos += static_cast<size_t>(sl);
                }
                return true;
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_val(etype)) return false;
            }
            return true;
        };
        skip_val = [&](uint32_t vt) -> bool {
            switch (vt) {
                case 0: case 1: case 7:    return skip_bytes(1);
                case 2: case 3:            return skip_bytes(2);
                case 4: case 5: case 6:    return skip_bytes(4);
                case 10: case 11: case 12: return skip_bytes(8);
                case 8: {
                    uint64_t sl = 0;
                    if (!read_pod(sl) || sl > file_size - pos) return false;
                    pos += static_cast<size_t>(sl);
                    return true;
                }
                case 9: {
                    uint32_t et = 0;
                    uint64_t cnt = 0;
                    if (!read_pod(et) || !read_pod(cnt)) return false;
                    return skip_arr(et, cnt);
                }
                default: return false;
            }
        };

        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!read_pod(version) || !read_pod(n_tensors) || !read_pod(n_kv)) return false;
        if (version != 2 && version != 3) return false;

        ModelConfig local_cfg;
        VocabData   local_vocab;
        uint64_t    alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!read_str(key) || !read_pod(vt)) return false;
            switch (vt) {
                case 0: { uint8_t  v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); break; }
                case 1: { int8_t   v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); break; }
                case 2: { uint16_t v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); break; }
                case 3: { int16_t  v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); break; }
                case 4: { uint32_t v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); if (key == "general.alignment" && v > 0) alignment = v; break; }
                case 5: { int32_t  v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); if (key == "general.alignment" && v > 0) alignment = static_cast<uint64_t>(v); break; }
                case 6: { float    v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<double>(v)); break; }
                case 7: { uint8_t  v; if (!read_pod(v)) return false; local_cfg.set(key, v != 0); break; }
                case 8: { std::string v; if (!read_str(v)) return false; local_cfg.set(key, v); break; }
                case 10: { uint64_t v; if (!read_pod(v)) return false; local_cfg.set(key, static_cast<int64_t>(v)); if (key == "general.alignment" && v > 0) alignment = v; break; }
                case 11: { int64_t  v; if (!read_pod(v)) return false; local_cfg.set(key, v); if (key == "general.alignment" && v > 0) alignment = static_cast<uint64_t>(v); break; }
                case 12: { double   v; if (!read_pod(v)) return false; local_cfg.set(key, v); break; }
                case 9: {
                    uint32_t et = 0;
                    uint64_t cnt = 0;
                    if (!read_pod(et) || !read_pod(cnt)) return false;
                    if (key == "tokenizer.ggml.tokens" && et == 8) {
                        local_vocab.tokens.resize(static_cast<size_t>(cnt));
                        for (uint64_t j = 0; j < cnt; ++j) {
                            if (!read_str(local_vocab.tokens[static_cast<size_t>(j)])) return false;
                        }
                    } else if (key == "tokenizer.ggml.merges" && et == 8) {
                        local_vocab.merges.resize(static_cast<size_t>(cnt));
                        for (uint64_t j = 0; j < cnt; ++j) {
                            if (!read_str(local_vocab.merges[static_cast<size_t>(j)])) return false;
                        }
                    } else if (key == "tokenizer.ggml.scores" && et == 6) {
                        const size_t nb = static_cast<size_t>(cnt) * sizeof(float);
                        if (nb > file_size - pos) return false;
                        local_vocab.scores.resize(static_cast<size_t>(cnt));
                        if (nb > 0) std::memcpy(local_vocab.scores.data(), base + pos, nb);
                        pos += nb;
                    } else if (key == "tokenizer.ggml.token_type" && et == 5) {
                        const size_t nb = static_cast<size_t>(cnt) * sizeof(int32_t);
                        if (nb > file_size - pos) return false;
                        local_vocab.token_types.resize(static_cast<size_t>(cnt));
                        if (nb > 0) std::memcpy(local_vocab.token_types.data(), base + pos, nb);
                        pos += nb;
                    } else {
                        if (!skip_arr(et, cnt)) return false;
                    }
                    break;
                }
                default: return false;
            }
        }

        const int ctx_padded = (max_ctx > 0) ? (((std::max(32, max_ctx) + 31) / 32) * 32) : 0;
        normalize_gguf_config(local_cfg, ctx_padded);
        if (!local_vocab.tokens.empty() && local_cfg.get_int("n_vocab", 0) <= 0) {
            local_cfg.set("n_vocab", static_cast<int>(local_vocab.tokens.size()));
        }
        local_vocab.bos_id = local_cfg.get_int("bos_id", -1);
        local_vocab.eos_id = local_cfg.get_int("eos_id", -1);
        if (local_cfg.has("tokenizer.ggml.add_bos_token")) {
            local_vocab.has_add_bos = true;
            bool bval = false;
            int  ival = 0;
            if (local_cfg.try_get<bool>("tokenizer.ggml.add_bos_token", bval)) local_vocab.add_bos = bval;
            else if (local_cfg.try_get<int>("tokenizer.ggml.add_bos_token", ival)) local_vocab.add_bos = (ival != 0);
        }
        if (local_cfg.has("tokenizer.ggml.add_space_prefix")) {
            local_vocab.has_add_space_prefix = true;
            bool bval = true;
            int  ival = 1;
            if (local_cfg.try_get<bool>("tokenizer.ggml.add_space_prefix", bval)) local_vocab.add_space_prefix = bval;
            else if (local_cfg.try_get<int>("tokenizer.ggml.add_space_prefix", ival)) local_vocab.add_space_prefix = (ival != 0);
        }
        if (!local_vocab.tokens.empty()) {
            static const std::unordered_set<std::string> kEotTokens = {
                "<end_of_turn>",
                "<|im_end|>",
                "<|eot_id|>",
                "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                "<|end|>",
            };
            std::vector<int> eos_ids = local_cfg.get_int_vec("eos_ids");
            if (local_vocab.eos_id >= 0 &&
                std::find(eos_ids.begin(), eos_ids.end(), local_vocab.eos_id) == eos_ids.end()) {
                eos_ids.push_back(local_vocab.eos_id);
            }
            bool added_eot = false;
            for (size_t tid = 0; tid < local_vocab.tokens.size(); ++tid) {
                if (kEotTokens.count(local_vocab.tokens[tid]) > 0) {
                    const int id_int = static_cast<int>(tid);
                    if (std::find(eos_ids.begin(), eos_ids.end(), id_int) == eos_ids.end()) {
                        eos_ids.push_back(id_int);
                        added_eot = true;
                    }
                }
            }
            if (added_eot || (!eos_ids.empty() && !local_cfg.has("eos_ids"))) {
                local_cfg.set("eos_ids", eos_ids);
            }
        }

        struct GgufEntry {
            std::string          name;
            std::vector<int64_t> dims;
            uint32_t             raw_type = 0;
            uint64_t             offset   = 0;
        };
        std::vector<GgufEntry> entries(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& e = entries[static_cast<size_t>(i)];
            uint32_t nd = 0;
            if (!read_str(e.name) || !read_pod(nd) || nd > 8) return false;
            e.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t dv = 0;
                if (!read_pod(dv)) return false;
                e.dims[d] = static_cast<int64_t>(dv);
            }
            if (!read_pod(e.raw_type) || !read_pod(e.offset)) return false;
        }
        const uint64_t data_offset = ((static_cast<uint64_t>(pos) + alignment - 1u) / alignment) * alignment;

        auto map_ggml_dtype = [](uint32_t raw) noexcept -> DType {
            switch (raw) {
                case 0:  return DType::F32;
                case 1:  return DType::F16;
                case 2:  return DType::Q4_0;
                case 3:  return DType::Q4_1;
                case 6:  return DType::Q5_0;
                case 7:  return DType::Q5_1;
                case 8:  return DType::Q8_0;
                case 10: return DType::Q2_K;
                case 11: return DType::Q3_K;
                case 12: return DType::Q4_K;
                case 13: return DType::Q5_K;
                case 14: return DType::Q6_K;
                case 20: return DType::IQ4_NL;
                case 23: return DType::IQ4_XS;
                case 30: return DType::BF16;
                default: return DType::UNKNOWN;
            }
        };

        // Pre-validate all tensor types & bounds before mutating backend state (seamless fallback if extra types appear).
        for (const auto& e : entries) {
            const DType dt = map_ggml_dtype(e.raw_type);
            if (dt == DType::UNKNOWN) return false;
            if (e.dims.size() == 1u &&
                (dt == DType::Q5_1 || dt == DType::Q5_K || dt == DType::Q2_K || dt == DType::Q3_K)) {
                return false;
            }
            int64_t nel = 1;
            for (int64_t d : e.dims) {
                if (d <= 0) return false;
                nel *= d;
            }
            const size_t nbytes = dtype_nbytes(dt, static_cast<size_t>(nel));
            if (e.offset > file_size || data_offset > file_size - e.offset || nbytes > file_size - (data_offset + e.offset)) {
                return false;
            }
        }

        // Commit zero-copy mmap into backend state!
        weights_.clear();
        qweights_.clear();
        mmap_file_.reset();
        weight_shapes_.clear();
        weight_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        persistent_slots_.clear();
        phys_arena_.clear();
        rope_cache_.clear();
        rope3d_cache_.clear();
        adam_step_ = 0;
        out_weight_shapes.clear();

        mmap_file_.ptr  = static_cast<uint8_t*>(guard.p);
        mmap_file_.size = guard.n;
        guard.p         = nullptr;
        guard.n         = 0;

        cfg_      = std::move(local_cfg);
        out_cfg   = cfg_;
        out_vocab = std::move(local_vocab);

        for (const auto& e : entries) {
            const DType dt = map_ggml_dtype(e.raw_type);
            int64_t nel = 1;
            for (int64_t d : e.dims) nel *= d;
            const size_t raw_nbytes = dtype_nbytes(dt, static_cast<size_t>(nel));
            const uint8_t* tptr     = mmap_file_.ptr + static_cast<size_t>(data_offset + e.offset);

            if (e.dims.size() == 2) {
                const int cols = static_cast<int>(e.dims[0]);
                const int rows = static_cast<int>(e.dims[1]);
                const size_t blk_e = dtype_block_elems(dt);
                const bool can_gguf_q = dtype_is_quantized(dt) && cols > 0 && (static_cast<size_t>(cols) % blk_e) == 0u;
                const bool can_compact_f16 = (dt == DType::F16 || dt == DType::BF16) && cols > 0 && rows > 0;
                if (can_gguf_q || can_compact_f16) {
                    const size_t row_bytes  = can_compact_f16 ? (static_cast<size_t>(cols) * 2u)
                                                              : dtype_nbytes(dt, static_cast<size_t>(cols));
                    const size_t need_bytes = static_cast<size_t>(rows) * row_bytes;
                    if (raw_nbytes >= need_bytes) {
                        QuantWeight qw;
                        qw.cols       = cols;
                        qw.rows       = rows;
                        qw.dtype      = dt;
                        qw.row_bytes  = row_bytes;
                        qw.mmap_ptr   = tptr;
                        qw.mmap_bytes = raw_nbytes;
                        qweights_[e.name]         = std::move(qw);
                        weight_shapes_[e.name]    = e.dims;
                        weight_order_.push_back(e.name);
                        out_weight_shapes[e.name] = TensorShape{e.dims, dt, raw_nbytes};
                        continue;
                    }
                }
            }

            Tensor2D t;
            if (e.dims.size() == 1) {
                t.cols = static_cast<int>(e.dims[0]);
                t.rows = 1;
            } else if (e.dims.size() == 2) {
                t.cols = static_cast<int>(e.dims[0]);
                t.rows = static_cast<int>(e.dims[1]);
            } else if (e.dims.size() == 3) {
                t.cols = static_cast<int>(e.dims[0] * e.dims[1]);
                t.rows = static_cast<int>(e.dims[2]);
            } else if (e.dims.size() == 4) {
                t.cols = static_cast<int>(e.dims[0] * e.dims[1] * e.dims[2]);
                t.rows = static_cast<int>(e.dims[3]);
            } else if (e.dims.size() == 5) {
                t.cols = static_cast<int>(e.dims[0] * e.dims[1] * e.dims[2] * e.dims[3]);
                t.rows = static_cast<int>(e.dims[4]);
            } else {
                qweights_.clear();
                mmap_file_.reset();
                return false;
            }
            const size_t n = static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols);
            if (dt == DType::F32 && raw_nbytes == n * sizeof(float)) {
                t.data.resize(n);
                if (n > 0) std::memcpy(t.data.data(), tptr, raw_nbytes);
            } else {
                io::RawTensorData rt;
                rt.name  = e.name;
                rt.dims  = e.dims;
                rt.dtype = dt;
                rt.bytes.assign(tptr, tptr + raw_nbytes);
                if (!io::decode_tensor_f32(rt, t.data) || t.data.size() != n) {
                    qweights_.clear();
                    mmap_file_.reset();
                    return false;
                }
            }
            weights_[e.name]          = std::move(t);
            weight_shapes_[e.name]    = e.dims;
            weight_order_.push_back(e.name);
            out_weight_shapes[e.name] = TensorShape{e.dims, DType::F32, n * sizeof(float)};
        }
        return true;
    }
#endif

    bool load_gguf(const char*     gguf_path,
                   int             max_ctx,
                   ModelConfig&    out_cfg,
                   VocabData&      out_vocab,
                   TensorShapeMap& out_weight_shapes) override {
        std::vector<io::LoraLoadSpec> active_loras = std::move(pending_loras_);
        pending_loras_.clear();
        io::WeightLoadHints active_hints = std::move(pending_weight_hints_);
        pending_weight_hints_ = io::WeightLoadHints{};
        const io::WeightLoadHints* hints_ptr = active_hints.empty() ? nullptr : &active_hints;
#ifdef LLMOO_CPU_HAS_POSIX_MMAP
        if (active_loras.empty() && gguf_path &&
            io::detect_model_format_from_path(gguf_path) == io::ModelFileFormat::GGUF &&
            load_gguf_mmap(gguf_path, max_ctx, out_cfg, out_vocab, out_weight_shapes)) {
            return true;
        }
#endif
        io::ParsedModel parsed;
        std::string err;
        const bool ok = active_loras.empty()
            ? io::load_model_file(gguf_path ? std::string(gguf_path) : std::string(), max_ctx, parsed, &err, "", hints_ptr)
            : io::load_model_file_with_lora(gguf_path ? std::string(gguf_path) : std::string(), max_ctx, active_loras, parsed, &err, "", hints_ptr);
        if (!ok) {
            std::fprintf(stderr, "[llmoo/cpu] Failed to load model '%s': %s\n",
                         gguf_path ? gguf_path : "", err.c_str());
            return false;
        }
        return load_parsed_model(parsed, out_cfg, out_vocab, out_weight_shapes);
    }

    bool init_empty(const ModelConfig&            cfg,
                    const std::vector<ParamSpec>& params,
                    uint64_t                      seed,
                    TensorShapeMap&               out_weight_shapes) override {
        cfg_ = cfg;
        weights_.clear();
        qweights_.clear();
        mmap_file_.reset();
        weight_shapes_.clear();
        weight_order_.clear();
        adam_m_.clear();
        adam_v_.clear();
        persistent_slots_.clear();
        phys_arena_.clear();
        rope_cache_.clear();
        rope3d_cache_.clear();
        adam_step_ = 0;
        out_weight_shapes.clear();

        std::mt19937_64 rng(seed);
        for (const auto& p : params) {
            Tensor2D t;
            if (p.shape.size() == 1) {
                t.cols = static_cast<int>(p.shape[0]);
                t.rows = 1;
            } else if (p.shape.size() == 2) {
                t.cols = static_cast<int>(p.shape[0]);
                t.rows = static_cast<int>(p.shape[1]);
            } else if (p.shape.size() == 3) {
                // [Cin, K, Cout] stored row-major as [Cout, K * Cin]
                t.cols = static_cast<int>(p.shape[0] * p.shape[1]);
                t.rows = static_cast<int>(p.shape[2]);
            } else if (p.shape.size() == 4) {
                // [Cin_g, Kh, Kw, Cout] stored row-major as [Cout, Kh * Kw * Cin_g]
                t.cols = static_cast<int>(p.shape[0] * p.shape[1] * p.shape[2]);
                t.rows = static_cast<int>(p.shape[3]);
            } else {
                return false;
            }
            t.data.resize(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols), 0.0f);

            const float fan_in  = static_cast<float>(std::max(1, t.cols));
            const float fan_out = static_cast<float>(std::max(1, t.rows));
            if (p.init == InitType::HeNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::HeUniform) {
                float lim = std::sqrt(6.0f / fan_in);
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::XavierUniform) {
                float lim = std::sqrt(6.0f / (fan_in + fan_out));
                std::uniform_real_distribution<float> dist(-lim, lim);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::XavierNormal) {
                std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / (fan_in + fan_out)));
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::Ones) {
                std::fill(t.data.begin(), t.data.end(), 1.0f);
            } else if (p.init == InitType::Normal) {
                std::normal_distribution<float> dist(0.0f, 0.02f);
                for (float& v : t.data) v = dist(rng);
            } else if (p.init == InitType::Uniform) {
                std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
                for (float& v : t.data) v = dist(rng);
            }

            adam_m_[p.name].assign(t.data.size(), 0.0f);
            adam_v_[p.name].assign(t.data.size(), 0.0f);
            weights_[p.name]          = std::move(t);
            weight_shapes_[p.name]    = p.shape;
            weight_order_.push_back(p.name);
            out_weight_shapes[p.name] = TensorShape{p.shape};
        }
        return true;
    }

    bool init_caches(const CompiledIR& compiled) override {
        persistent_slots_.clear();
        caches_.clear();
        for (const auto& spec : compiled.caches) {
            CpuCacheBank bank;
            bank.spec = spec;
            bank.layers.assign(static_cast<size_t>(spec.n_layers),
                               std::vector<float>(static_cast<size_t>(spec.length) * static_cast<size_t>(spec.feature_dim), 0.0f));
            bank.filled.assign(static_cast<size_t>(spec.n_layers), 0);
            caches_.emplace(spec.name, std::move(bank));
        }
        return true;
    }

    void reset_caches() override {
        persistent_slots_.clear();
        for (auto& [_, bank] : caches_) {
            for (auto& buf : bank.layers) std::fill(buf.begin(), buf.end(), 0.0f);
            std::fill(bank.filled.begin(), bank.filled.end(), 0);
        }
    }

    void truncate_caches(int n_past) override {
        for (auto& [_, bank] : caches_) {
            for (auto& f : bank.filled) f = std::min(f, std::max(0, n_past));
        }
    }

    void exec_fused_elem_chain(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops   = compiled.ir.ops;
        const auto& first = ops[static_cast<size_t>(step.op_begin)];
        const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
        const auto& x     = c.slots.at(first.in0);
        const int   rows  = x.rows;
        const int   cols  = x.cols;
        const int   klen  = step.op_end - step.op_begin;

        struct ChainOp {
            OpType          op;
            OpAttr          attr;
            const Tensor2D* w = nullptr;
        };
        std::vector<ChainOp> chain;
        chain.reserve(static_cast<size_t>(klen));
        for (int oi = step.op_begin; oi < step.op_end; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            const Tensor2D* w = nd.weight.empty() ? nullptr : find_weight(nd.weight);
            chain.push_back({nd.op, nd.attr, w});
        }

        Tensor2D y{cols, rows, std::vector<float>(x.data.size(), 0.0f)};
        for (int r = 0; r < rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            float*       yr = y.data.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (int col = 0; col < cols; ++col) {
                float v = xr[col];
                for (const auto& co : chain) {
                    auto w_val = [&]() -> float {
                        if (!co.w || co.w->data.empty()) return 0.0f;
                        return (co.w->data.size() == 1u)
                                   ? co.w->data[0]
                                   : co.w->data[static_cast<size_t>(col % static_cast<int>(co.w->data.size()))];
                    };
                    switch (co.op) {
                        case OpType::RELU:       v = v > 0.0f ? v : 0.0f; break;
                        case OpType::GELU:       v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))); break;
                        case OpType::SILU:       v = v / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::SIGMOID:    v = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::TANH:       v = std::tanh(std::clamp(v, -15.0f, 15.0f)); break;
                        case OpType::EXP:        v = std::exp(v); break;
                        case OpType::LOG:        v = std::log(std::max(v, 1e-20f)); break;
                        case OpType::SQRT:       v = std::sqrt(std::max(v, 0.0f)); break;
                        case OpType::RSQRT:      v = 1.0f / std::sqrt(std::max(v, 1e-20f)); break;
                        case OpType::SQR:        v = v * v; break;
                        case OpType::ABS:        v = std::fabs(v); break;
                        case OpType::NEG:        v = -v; break;
                        case OpType::COS:        v = std::cos(v); break;
                        case OpType::SIN:        v = std::sin(v); break;
                        case OpType::CLAMP:      v = std::clamp(v, co.attr.clamp_min, co.attr.clamp_max); break;
                        case OpType::SOFTPLUS:   v = (v > 20.0f) ? v : std::log(1.0f + std::exp(v)); break;
                        case OpType::ADD_SCALAR: v = v + co.attr.scalar; break;
                        case OpType::SCALE:      v = v * (co.w ? w_val() : co.attr.scale); break;
                        case OpType::EW_ADD:     v = v + w_val(); break;
                        case OpType::EW_SUB:     v = v - w_val(); break;
                        case OpType::EW_MUL:     v = v * w_val(); break;
                        case OpType::EW_DIV:     v = v / w_val(); break;
                        default: break;
                    }
                }
                yr[col] = v;
            }
        }
        c.slots[last.out] = std::move(y);
    }

    static void topk_select_row(const float* scores,
                                int          E,
                                int          K,
                                bool         norm_topk,
                                float        routed_scale,
                                float*       out_probs,
                                float*       out_idx) {
        std::vector<int> picked;
        picked.reserve(static_cast<size_t>(K));
        std::vector<float> vals;
        vals.reserve(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            int   best_e = -1;
            float best_v = -1e38f;
            for (int e = 0; e < E; ++e) {
                bool used = false;
                for (int p : picked) {
                    if (p == e) { used = true; break; }
                }
                if (used) continue;
                const float v = scores[e];
                if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            if (best_e < 0) { best_e = 0; best_v = 0.0f; }
            picked.push_back(best_e);
            vals.push_back(best_v);
        }
        float sum = 0.0f;
        for (float v : vals) sum += v;
        for (int k = 0; k < K; ++k) {
            float w = vals[static_cast<size_t>(k)];
            if (norm_topk) {
                w = (sum > 1e-12f) ? (w / sum) : (1.0f / static_cast<float>(K));
            }
            out_probs[k] = w * routed_scale;
            out_idx[k]   = static_cast<float>(picked[static_cast<size_t>(k)]);
        }
    }

    void exec_fused_moe_router_topk(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops     = compiled.ir.ops;
        const auto& first   = ops[static_cast<size_t>(step.op_begin)];
        const auto& topk_nd = ops[static_cast<size_t>(step.op_end - 1)];
        const auto& x       = c.slots.at(first.in0);
        const int   rows    = x.rows;
        const int   E       = x.cols;
        const int   K       = std::clamp(topk_nd.attr.top_k, 1, std::max(1, E));

        struct RouterOp {
            OpType          op;
            OpAttr          attr;
            const Tensor2D* w = nullptr;
        };
        std::vector<RouterOp> chain;
        chain.reserve(static_cast<size_t>(step.op_end - step.op_begin - 1));
        for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            chain.push_back({nd.op, nd.attr, nd.weight.empty() ? nullptr : find_weight(nd.weight)});
        }

        Tensor2D probs{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        Tensor2D inds{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        std::vector<float> row_buf(static_cast<size_t>(E), 0.0f);

        for (int r = 0; r < rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * static_cast<size_t>(E);
            std::copy_n(xr, E, row_buf.data());
            for (const auto& ro : chain) {
                if (ro.op == OpType::SOFTMAX) {
                    float mx = -1e30f;
                    for (int e = 0; e < E; ++e) mx = std::max(mx, row_buf[static_cast<size_t>(e)]);
                    double s = 0.0;
                    for (int e = 0; e < E; ++e) {
                        row_buf[static_cast<size_t>(e)] = std::exp(row_buf[static_cast<size_t>(e)] - mx);
                        s += static_cast<double>(row_buf[static_cast<size_t>(e)]);
                    }
                    const float inv = (s > 0.0) ? static_cast<float>(1.0 / s) : 0.0f;
                    for (int e = 0; e < E; ++e) row_buf[static_cast<size_t>(e)] *= inv;
                    continue;
                }
                for (int e = 0; e < E; ++e) {
                    float v = row_buf[static_cast<size_t>(e)];
                    auto w_val = [&]() -> float {
                        if (!ro.w || ro.w->data.empty()) return 0.0f;
                        return (ro.w->data.size() == 1u)
                                   ? ro.w->data[0]
                                   : ro.w->data[static_cast<size_t>(e % static_cast<int>(ro.w->data.size()))];
                    };
                    switch (ro.op) {
                        case OpType::RELU:          v = v > 0.0f ? v : 0.0f; break;
                        case OpType::GELU:          v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))); break;
                        case OpType::SILU:          v = v / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::SIGMOID:       v = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f))); break;
                        case OpType::TANH:          v = std::tanh(std::clamp(v, -15.0f, 15.0f)); break;
                        case OpType::EXP:           v = std::exp(v); break;
                        case OpType::LOG:           v = std::log(std::max(v, 1e-20f)); break;
                        case OpType::SQRT:          v = std::sqrt(std::max(v, 0.0f)); break;
                        case OpType::RSQRT:         v = 1.0f / std::sqrt(std::max(v, 1e-20f)); break;
                        case OpType::SQR:           v = v * v; break;
                        case OpType::ABS:           v = std::fabs(v); break;
                        case OpType::NEG:           v = -v; break;
                        case OpType::COS:           v = std::cos(v); break;
                        case OpType::SIN:           v = std::sin(v); break;
                        case OpType::CLAMP:         v = std::clamp(v, ro.attr.clamp_min, ro.attr.clamp_max); break;
                        case OpType::SOFTPLUS:      v = (v > 20.0f) ? v : std::log(1.0f + std::exp(v)); break;
                        case OpType::ADD_SCALAR:    v = v + ro.attr.scalar; break;
                        case OpType::SCALE:         v = v * (ro.w ? w_val() : ro.attr.scale); break;
                        case OpType::EW_ADD:        v = v + w_val(); break;
                        case OpType::EW_SUB:        v = v - w_val(); break;
                        case OpType::EW_MUL:        v = v * w_val(); break;
                        case OpType::EW_DIV:        v = v / w_val(); break;
                        default: break;
                    }
                    row_buf[static_cast<size_t>(e)] = v;
                }
            }
            topk_select_row(row_buf.data(), E, K,
                            topk_nd.attr.norm_topk, topk_nd.attr.routed_scale,
                            probs.data.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                            inds.data.data()  + static_cast<size_t>(r) * static_cast<size_t>(K));
        }

        c.slots[topk_nd.out] = std::move(probs);
        const std::string idx_out = !topk_nd.out2.empty()
                                        ? topk_nd.out2
                                        : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots[idx_out] = std::move(inds);
        }
    }

    void ensure_f32_weights_for_training() {
        if (qweights_.empty()) return;
        for (auto& [wname, qw] : qweights_) {
            if (weights_.count(wname)) continue;
            Tensor2D t;
            t.cols = qw.cols;
            t.rows = qw.rows;
            t.data.resize(static_cast<size_t>(qw.rows) * static_cast<size_t>(qw.cols), 0.0f);
            for (int r = 0; r < qw.rows; ++r) {
                cpu_quant_detail::dequant_quant_row_f32(
                    qw.dtype,
                    qw.data_ptr() + static_cast<size_t>(r) * qw.row_bytes,
                    qw.mlx_affine,
                    static_cast<size_t>(r),
                    t.data.data() + static_cast<size_t>(r) * static_cast<size_t>(qw.cols),
                    qw.cols);
            }
            adam_m_[wname].assign(t.data.size(), 0.0f);
            adam_v_[wname].assign(t.data.size(), 0.0f);
            weights_.emplace(wname, std::move(t));
        }
        qweights_.clear();
        mmap_file_.reset();
    }

    // Helper: compute output rows [o_begin, o_end) via Q8_1 integer-SIMD (Decode NR=4, Prefill L1d-tiled K_BLK=256)
    // or AVX2+FMA MR=6xNR=16 on-the-fly compressed-panel micro-kernel on non-VNNI AVX2 Prefill (M >= 12).
    static void compute_linear_q8_1_range(const float*                              x_f32,
                                          int                                       x_stride,
                                          int                                       M,
                                          const cpu_quant_detail::QuantizedActQ8_1* xq,
                                          const QuantWeight*                        qw,
                                          const Tensor2D*                           bias,
                                          float*                                    y_data,
                                          int                                       out_stride,
                                          int                                       col_offset,
                                          int                                       o_begin,
                                          int                                       o_end,
                                          bool                                      use_fma = false) noexcept {
        const int K = qw->cols;
        const DType dt = qw->dtype;
        const size_t rb = qw->row_bytes;

        if (M == 1 && xq) {
            const uint8_t* w_data = qw->data_ptr();
            int o = o_begin;
            for (; o + 3 < o_end; o += 4) {
                float res[4];
                cpu_quant_detail::dot_quant_q8_1_nr<4>(
                    dt, w_data + static_cast<size_t>(o) * rb, rb, *xq, 0, K, res);
                const float* bp = bias ? (bias->data.data() + o) : nullptr;
                y_data[col_offset + o + 0] = (bp ? bp[0] : 0.0f) + res[0];
                y_data[col_offset + o + 1] = (bp ? bp[1] : 0.0f) + res[1];
                y_data[col_offset + o + 2] = (bp ? bp[2] : 0.0f) + res[2];
                y_data[col_offset + o + 3] = (bp ? bp[3] : 0.0f) + res[3];
            }
            for (; o < o_end; ++o) {
                float res[1];
                cpu_quant_detail::dot_quant_q8_1_nr<1>(
                    dt, w_data + static_cast<size_t>(o) * rb, rb, *xq, 0, K, res);
                y_data[col_offset + o] = (bias ? bias->data[static_cast<size_t>(o)] : 0.0f) + res[0];
            }
            return;
        }

#if defined(__AVX2__) && defined(__FMA__)
        if (x_f32 && use_fma) {
            const size_t l1d   = cpu_pool_detail::query_l1d_cache_bytes();
            const int    m_blk = (M <= 144) ? M : std::clamp(static_cast<int>((l1d * 4u) / (256u * 4u)) & ~5, 48, 192);
            alignas(64) float b_pack[256 * 16];
            thread_local std::vector<float> tl_yt16_raw;
            const size_t need = static_cast<size_t>(m_blk) * 16u + 16u;
            if (tl_yt16_raw.size() < need) tl_yt16_raw.resize(need);
            float* yt16 = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(tl_yt16_raw.data()) + 63u) & ~static_cast<uintptr_t>(63u));

            // o-outer + KC=256: keeps b_pack (16 KiB) + w_tmp (2 KiB) + yt16 (<=9 KiB) inside L1d,
            // reads each Q4_K/Q6_K superblock header ONCE, and writes output Y ONCE!
            for (int m0 = 0; m0 < M; m0 += m_blk) {
                const int m_cnt = std::min(m_blk, M - m0);
                for (int o = o_begin; o < o_end; o += 16) {
                    const int nr = std::min(16, o_end - o);
                    const uint8_t* w_base = qw->data_ptr() + static_cast<size_t>(o) * rb;
                    if (bias) {
                        alignas(64) float b16[16] = {};
                        for (int r = 0; r < nr; ++r) b16[r] = bias->data[static_cast<size_t>(o + r)];
                        const __m256 b0 = _mm256_load_ps(b16 + 0);
                        const __m256 b1 = _mm256_load_ps(b16 + 8);
                        for (int m = 0; m < m_cnt; ++m) {
                            _mm256_store_ps(yt16 + static_cast<size_t>(m) * 16u + 0, b0);
                            _mm256_store_ps(yt16 + static_cast<size_t>(m) * 16u + 8, b1);
                        }
                    } else {
                        std::memset(yt16, 0, static_cast<size_t>(m_cnt) * 16u * sizeof(float));
                    }
                    for (int k0 = 0; k0 < K; k0 += 256) {
                        const int kb = std::min(256, K - k0);
                        cpu_quant_detail::pack_w_f32_16x256_avx2(dt, w_base, rb, nr, k0, kb, b_pack);
                        cpu_quant_detail::gemm_f32_panel16_avx2(x_f32, x_stride, m0, m_cnt, k0, kb, b_pack, yt16);
                    }
                    if (nr == 16) {
                        for (int m = 0; m < m_cnt; ++m) {
                            float* dst = y_data + static_cast<size_t>(m0 + m) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_offset + o);
                            _mm256_storeu_ps(dst + 0, _mm256_load_ps(yt16 + static_cast<size_t>(m) * 16u + 0));
                            _mm256_storeu_ps(dst + 8, _mm256_load_ps(yt16 + static_cast<size_t>(m) * 16u + 8));
                        }
                    } else {
                        for (int m = 0; m < m_cnt; ++m) {
                            float* dst = y_data + static_cast<size_t>(m0 + m) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_offset + o);
                            std::memcpy(dst, yt16 + static_cast<size_t>(m) * 16u, static_cast<size_t>(nr) * sizeof(float));
                        }
                    }
                }
            }
            return;
        }
#else
        (void)x_f32;
        (void)x_stride;
        (void)use_fma;
#endif

        // Prefill (M > 1) native Q8_1 integer-SIMD path (ARM64 NEON dotprod, x86 VNNI, or small M < 12)
        const size_t l1d = cpu_pool_detail::query_l1d_cache_bytes();
        const int l1_m   = std::clamp(static_cast<int>((l1d / 2u) / 352u) & ~3, 16, 128);
        const int m_blk  = (M <= l1_m * 4) ? M : (l1_m * 4);

        thread_local cpu_quant_detail::UnpackedWPanel256 tl_panel;
        thread_local std::vector<float>                  tl_ytile;
        if (static_cast<int>(tl_ytile.size()) < m_blk * 4) {
            tl_ytile.resize(static_cast<size_t>(m_blk) * 4u);
        }

        for (int m0 = 0; m0 < M; m0 += m_blk) {
            const int m_cnt = std::min(m_blk, M - m0);
            for (int o = o_begin; o < o_end; o += 4) {
                const int nr = std::min(4, o_end - o);
                const uint8_t* w_base = qw->data_ptr() + static_cast<size_t>(o) * rb;
                for (int r = 0; r < nr; ++r) {
                    const float bv = bias ? bias->data[static_cast<size_t>(o + r)] : 0.0f;
                    for (int m = 0; m < m_cnt; ++m) tl_ytile[static_cast<size_t>(m) * 4u + r] = bv;
                }
                for (int k0 = 0; k0 < K; k0 += 256) {
                    const int kb = std::min(256, K - k0);
                    cpu_quant_detail::unpack_w_panel_256(dt, w_base, rb, nr, k0, kb, tl_panel);
                    cpu_quant_detail::gemm_panel_accum_q8_1(dt, tl_panel, nr, *xq, m0, m_cnt, k0, kb, tl_ytile.data());
                }
                for (int m = 0; m < m_cnt; ++m) {
                    float* dst = y_data + static_cast<size_t>(m0 + m) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_offset + o);
                    for (int r = 0; r < nr; ++r) dst[r] = tl_ytile[static_cast<size_t>(m) * 4u + r];
                }
            }
        }
    }

    // Helper: compute output row `o` of a linear projection (quantized/F16/BF16 or F32) across M input rows.
    static void compute_linear_row_range(const Tensor2D&     x,
                                         const QuantWeight*  qw,
                                         const Tensor2D*     fw,
                                         const Tensor2D*     bias,
                                         float*              y_data,
                                         int                 out_stride,
                                         int                 col_offset,
                                         int                 o_begin,
                                         int                 o_end,
                                         const cpu_quant_detail::QuantizedActQ8_1* xq = nullptr,
                                         CpuLinKernel        kk = CpuLinKernel::Auto) noexcept {
        if (qw && !qw->mlx_affine.enabled && cpu_quant_detail::dtype_supports_q8_1_dot(qw->dtype, qw->cols)) {
            const bool use_fma = cpu_linear_use_fma(kk, x.rows);
            if (xq || use_fma) {
                compute_linear_q8_1_range(x.cptr(), x.cols, x.rows, xq, qw, bias, y_data, out_stride, col_offset,
                                          o_begin, o_end, use_fma);
                return;
            }
        }
        const int M = x.rows;
        const int K = qw ? qw->cols : fw->cols;
        const float* x_ptr = x.cptr();
        const bool use_l1_dequant = (qw != nullptr && M >= 4 && K <= 16384);
        thread_local std::vector<float> tl_wrow;
        if (use_l1_dequant && static_cast<int>(tl_wrow.size()) < K) {
            tl_wrow.resize(static_cast<size_t>(K));
        }

        for (int o = o_begin; o < o_end; ++o) {
            const float bv      = bias ? bias->data[static_cast<size_t>(o)] : 0.0f;
            const int   out_col = col_offset + o;
            const float* w_f32  = nullptr;

            if (qw) {
                const uint8_t* w_row = qw->data_ptr() + static_cast<size_t>(o) * qw->row_bytes;
                if (!use_l1_dequant) {
                    for (int n = 0; n < M; ++n) {
                        const float* xr = x_ptr + static_cast<size_t>(n) * static_cast<size_t>(x.cols);
                        y_data[static_cast<size_t>(n) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col)] =
                            bv + cpu_quant_detail::dot_quant_row(qw->dtype, w_row, qw->mlx_affine,
                                                                 static_cast<size_t>(o), xr, K);
                    }
                    continue;
                }
                cpu_quant_detail::dequant_quant_row_f32(
                    qw->dtype, w_row, qw->mlx_affine, static_cast<size_t>(o), tl_wrow.data(), K);
                w_f32 = tl_wrow.data();
            } else {
                w_f32 = fw->data.data() + static_cast<size_t>(o) * static_cast<size_t>(K);
            }

            int n = 0;
            for (; n + 3 < M; n += 4) {
                const float* x0 = x_ptr + static_cast<size_t>(n + 0) * static_cast<size_t>(x.cols);
                const float* x1 = x_ptr + static_cast<size_t>(n + 1) * static_cast<size_t>(x.cols);
                const float* x2 = x_ptr + static_cast<size_t>(n + 2) * static_cast<size_t>(x.cols);
                const float* x3 = x_ptr + static_cast<size_t>(n + 3) * static_cast<size_t>(x.cols);
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                cpu_quant_detail::dot_f32_x4(w_f32, x0, x1, x2, x3, K, r0, r1, r2, r3);
                y_data[static_cast<size_t>(n + 0) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col)] = bv + r0;
                y_data[static_cast<size_t>(n + 1) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col)] = bv + r1;
                y_data[static_cast<size_t>(n + 2) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col)] = bv + r2;
                y_data[static_cast<size_t>(n + 3) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col)] = bv + r3;
            }
            for (; n < M; ++n) {
                const float* xr = x_ptr + static_cast<size_t>(n) * static_cast<size_t>(x.cols);
                y_data[static_cast<size_t>(n) * static_cast<size_t>(out_stride) + static_cast<size_t>(out_col)] =
                    bv + cpu_quant_detail::dot_f32(w_f32, xr, K);
            }
        }
    }

    // Fused QKV: quantizes X ONCE to Q8_1 and computes Q, K, V in ONE parallel dispatch!
    void exec_fused_qkv(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops = compiled.ir.ops;
        const auto& n0  = ops[static_cast<size_t>(step.op_begin + 0)];
        const auto& n1  = ops[static_cast<size_t>(step.op_begin + 1)];
        const auto& n2  = ops[static_cast<size_t>(step.op_begin + 2)];
        const auto& x   = c.slots.at(n0.in0);
        const int   M   = x.rows;

        struct ProjRef {
            const QuantWeight* qw = nullptr;
            const Tensor2D*    fw = nullptr;
            const Tensor2D*    b  = nullptr;
            int                N  = 0;
            int                K  = 0;
            bool               use_q8 = false;
        };
        const OpNode* nodes[3] = {&n0, &n1, &n2};
        ProjRef p[3];
        bool any_q8 = false;
        for (int i = 0; i < 3; ++i) {
            p[i].qw = find_qweight(nodes[i]->weight);
            p[i].fw = p[i].qw ? nullptr : find_weight(nodes[i]->weight);
            p[i].b  = (!nodes[i]->bias.empty()) ? find_weight(nodes[i]->bias) : nullptr;
            if (!p[i].qw && !p[i].fw) {
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    c.op_idx = static_cast<size_t>(oi);
                    dispatch_op(*this, ops[static_cast<size_t>(oi)], c);
                }
                return;
            }
            p[i].N      = p[i].qw ? p[i].qw->rows : p[i].fw->rows;
            p[i].K      = p[i].qw ? p[i].qw->cols : p[i].fw->cols;
            p[i].use_q8 = p[i].qw && !p[i].qw->mlx_affine.enabled &&
                          cpu_quant_detail::dtype_supports_q8_1_dot(p[i].qw->dtype, p[i].K);
            if (p[i].use_q8) any_q8 = true;
        }

        const CpuLinKernel kk      = parse_cpu_kernel(step.kernel_for(M));
        const bool         need_q8 = any_q8 && !cpu_linear_use_fma(kk, M);
        const cpu_quant_detail::QuantizedActQ8_1* xq =
            need_q8 ? &ensure_q8_activation(c, n0.in0, x, p[0].K) : nullptr;

        const bool alias_in = shares_phys_buf(c, n0.out, n0.in0) ||
                              shares_phys_buf(c, n1.out, n0.in0) ||
                              shares_phys_buf(c, n2.out, n0.in0);
        const Tensor2D x_snap{x.cols, x.rows, {}, x.ring_len, x.logical_len, x.cptr(), nullptr};
        Tensor2D tmp0, tmp1, tmp2;
        Tensor2D* py0 = alias_in ? &tmp0 : &prepare_out_slot(c, n0.out, p[0].N, M, false);
        Tensor2D* py1 = alias_in ? &tmp1 : &prepare_out_slot(c, n1.out, p[1].N, M, false);
        Tensor2D* py2 = alias_in ? &tmp2 : &prepare_out_slot(c, n2.out, p[2].N, M, false);
        if (alias_in) {
            tmp0 = Tensor2D{p[0].N, M, std::vector<float>(static_cast<size_t>(M) * p[0].N)};
            tmp1 = Tensor2D{p[1].N, M, std::vector<float>(static_cast<size_t>(M) * p[1].N)};
            tmp2 = Tensor2D{p[2].N, M, std::vector<float>(static_cast<size_t>(M) * p[2].N)};
        }

        const int N0    = p[0].N;
        const int N01   = N0 + p[1].N;
        const int N_tot = N01 + p[2].N;
        const int64_t work = static_cast<int64_t>(M) * static_cast<int64_t>(N_tot) * static_cast<int64_t>(p[0].K);

        auto run_range = [&](int64_t rb, int64_t re) {
            const int b0 = static_cast<int>(rb);
            const int e0 = static_cast<int>(re);
            if (b0 < N0) {
                compute_linear_row_range(x_snap, p[0].qw, p[0].fw, p[0].b, py0->mptr(), p[0].N, 0,
                                         b0, std::min(e0, N0), p[0].use_q8 ? xq : nullptr, kk);
            }
            if (e0 > N0 && b0 < N01) {
                compute_linear_row_range(x_snap, p[1].qw, p[1].fw, p[1].b, py1->mptr(), p[1].N, 0,
                                         std::max(0, b0 - N0), std::min(e0, N01) - N0, p[1].use_q8 ? xq : nullptr, kk);
            }
            if (e0 > N01) {
                compute_linear_row_range(x_snap, p[2].qw, p[2].fw, p[2].b, py2->mptr(), p[2].N, 0,
                                         std::max(0, b0 - N01), e0 - N01, p[2].use_q8 ? xq : nullptr, kk);
            }
        };

        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && work >= 32768 && N_tot >= 16) {
            const int64_t align = (kk == CpuLinKernel::Auto) ? ((M >= 12) ? 16 : 4) : (cpu_linear_use_fma(kk, M) ? 16 : 4);
            const int64_t cap_g = 64;
            const int64_t raw_g = N_tot / std::max(1, pool.num_threads() * 4);
            const int64_t grain = std::max<int64_t>(align, std::min<int64_t>(cap_g, (raw_g + align - 1) & ~(align - 1)));
            if (M == 1) {
                pool.parallel_for_capped(0, N_tot, grain, pool.decode_thread_cap(), run_range);
            } else {
                pool.parallel_for(0, N_tot, grain, run_range);
            }
        } else {
            run_range(0, N_tot);
        }

        if (alias_in) {
            c.slots[n0.out] = std::move(tmp0);
            c.slots[n1.out] = std::move(tmp1);
            c.slots[n2.out] = std::move(tmp2);
            c.q8_valid = false;
        }
    }

    // Fused Gate + Up + SwiGLU/GeGLU: quantizes X ONCE to Q8_1, single parallel dispatch, zero intermediate buffers!
    void exec_fused_gate_up(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops      = compiled.ir.ops;
        const int   g_idx    = (step.gate_op_idx >= 0) ? step.gate_op_idx : step.op_begin;
        const int   u_idx    = (step.up_op_idx >= 0)   ? step.up_op_idx   : (step.op_begin + 1);
        const auto& g_node   = ops[static_cast<size_t>(g_idx)];
        const auto& u_node   = ops[static_cast<size_t>(u_idx)];
        const auto& act_node = ops[static_cast<size_t>(step.op_begin + 2)];
        const bool  is_geglu = (step.kind == FusedStepKind::FusedGateUpGeGLU);

        const QuantWeight* g_qw = find_qweight(g_node.weight);
        const Tensor2D*    g_fw = g_qw ? nullptr : find_weight(g_node.weight);
        const QuantWeight* u_qw = find_qweight(u_node.weight);
        const Tensor2D*    u_fw = u_qw ? nullptr : find_weight(u_node.weight);
        if ((!g_qw && !g_fw) || (!u_qw && !u_fw)) {
            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                c.op_idx = static_cast<size_t>(oi);
                dispatch_op(*this, ops[static_cast<size_t>(oi)], c);
            }
            return;
        }

        const Tensor2D* g_b = (!g_node.bias.empty()) ? find_weight(g_node.bias) : nullptr;
        const Tensor2D* u_b = (!u_node.bias.empty()) ? find_weight(u_node.bias) : nullptr;
        const auto& x       = c.slots.at(g_node.in0);
        const int   M       = x.rows;
        const int   N       = g_qw ? g_qw->rows : g_fw->rows;
        const int   K       = g_qw ? g_qw->cols : g_fw->cols;

        const bool g_q8 = g_qw && !g_qw->mlx_affine.enabled && cpu_quant_detail::dtype_supports_q8_1_dot(g_qw->dtype, K);
        const bool u_q8 = u_qw && !u_qw->mlx_affine.enabled && cpu_quant_detail::dtype_supports_q8_1_dot(u_qw->dtype, K);
        const CpuLinKernel kk              = parse_cpu_kernel(step.kernel_for(M));
        const bool         use_fma_prefill = g_q8 && u_q8 && cpu_linear_use_fma(kk, M);
        const bool         need_q8         = (g_q8 || u_q8) && !use_fma_prefill;
        const cpu_quant_detail::QuantizedActQ8_1* xq =
            need_q8 ? &ensure_q8_activation(c, g_node.in0, x, K) : nullptr;

        const bool alias_in = shares_phys_buf(c, act_node.out, g_node.in0);
        const float* x_cptr = x.cptr();
        const int    x_cols = x.cols;
        Tensor2D tmp_y;
        Tensor2D* py = alias_in ? &tmp_y : &prepare_out_slot(c, act_node.out, N, M, false);
        if (alias_in) {
            tmp_y = Tensor2D{N, M, std::vector<float>(static_cast<size_t>(M) * static_cast<size_t>(N))};
        }
        float* y_ptr = py->mptr();

        auto act_fn = [&](float g, float u) -> float {
            if (is_geglu) {
                const float gelu = 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
                return gelu * u;
            }
            return (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * u;
        };

        auto run_range = [&](int64_t rb, int64_t re) {
            const int o_begin = static_cast<int>(rb);
            const int o_end   = static_cast<int>(re);

#if defined(__AVX2__) && defined(__FMA__)
            if (use_fma_prefill) {
                const size_t l1d   = cpu_pool_detail::query_l1d_cache_bytes();
                const int    m_blk = (M <= 144) ? M : std::clamp(static_cast<int>((l1d * 4u) / (256u * 4u)) & ~5, 48, 192);
                alignas(64) float b_pack[256 * 16];
                thread_local std::vector<float> tl_gt16_raw, tl_ut16_raw;
                const size_t need = static_cast<size_t>(m_blk) * 16u + 16u;
                if (tl_gt16_raw.size() < need) tl_gt16_raw.resize(need);
                if (tl_ut16_raw.size() < need) tl_ut16_raw.resize(need);
                float* gt16 = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(tl_gt16_raw.data()) + 63u) & ~static_cast<uintptr_t>(63u));
                float* ut16 = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(tl_ut16_raw.data()) + 63u) & ~static_cast<uintptr_t>(63u));

                for (int m0 = 0; m0 < M; m0 += m_blk) {
                    const int m_cnt = std::min(m_blk, M - m0);
                    for (int o = o_begin; o < o_end; o += 16) {
                        const int nr = std::min(16, o_end - o);
                        const uint8_t* g_base = g_qw->data_ptr() + static_cast<size_t>(o) * g_qw->row_bytes;
                        const uint8_t* u_base = u_qw->data_ptr() + static_cast<size_t>(o) * u_qw->row_bytes;
                        if (g_b) {
                            alignas(64) float b16[16] = {};
                            for (int r = 0; r < nr; ++r) b16[r] = g_b->data[static_cast<size_t>(o + r)];
                            const __m256 b0 = _mm256_load_ps(b16 + 0), b1 = _mm256_load_ps(b16 + 8);
                            for (int m = 0; m < m_cnt; ++m) {
                                _mm256_store_ps(gt16 + static_cast<size_t>(m) * 16u + 0, b0);
                                _mm256_store_ps(gt16 + static_cast<size_t>(m) * 16u + 8, b1);
                            }
                        } else {
                            std::memset(gt16, 0, static_cast<size_t>(m_cnt) * 16u * sizeof(float));
                        }
                        if (u_b) {
                            alignas(64) float b16[16] = {};
                            for (int r = 0; r < nr; ++r) b16[r] = u_b->data[static_cast<size_t>(o + r)];
                            const __m256 b0 = _mm256_load_ps(b16 + 0), b1 = _mm256_load_ps(b16 + 8);
                            for (int m = 0; m < m_cnt; ++m) {
                                _mm256_store_ps(ut16 + static_cast<size_t>(m) * 16u + 0, b0);
                                _mm256_store_ps(ut16 + static_cast<size_t>(m) * 16u + 8, b1);
                            }
                        } else {
                            std::memset(ut16, 0, static_cast<size_t>(m_cnt) * 16u * sizeof(float));
                        }
                        for (int k0 = 0; k0 < K; k0 += 256) {
                            const int kb = std::min(256, K - k0);
                            cpu_quant_detail::pack_w_f32_16x256_avx2(g_qw->dtype, g_base, g_qw->row_bytes, nr, k0, kb, b_pack);
                            cpu_quant_detail::gemm_f32_panel16_avx2(x_cptr, x_cols, m0, m_cnt, k0, kb, b_pack, gt16);
                            cpu_quant_detail::pack_w_f32_16x256_avx2(u_qw->dtype, u_base, u_qw->row_bytes, nr, k0, kb, b_pack);
                            cpu_quant_detail::gemm_f32_panel16_avx2(x_cptr, x_cols, m0, m_cnt, k0, kb, b_pack, ut16);
                        }
                        for (int m = 0; m < m_cnt; ++m) {
                            const float* gp = gt16 + static_cast<size_t>(m) * 16u;
                            const float* up = ut16 + static_cast<size_t>(m) * 16u;
                            float* dst      = y_ptr + static_cast<size_t>(m0 + m) * static_cast<size_t>(N) + static_cast<size_t>(o);
                            if (is_geglu) cpu_quant_detail::apply_geglu_avx2(gp, up, dst, nr);
                            else          cpu_quant_detail::apply_swiglu_avx2(gp, up, dst, nr);
                        }
                    }
                }
                return;
            }
#endif

            // Fast native Q8_1 integer-SIMD path for both Gate & Up!
            if (g_q8 && u_q8 && xq) {
                if (M == 1) {
                    // Stream Gate slice contiguously FIRST, then Up slice contiguously (eliminates DRAM row-buffer thrashing!).
                    const uint8_t* g_data = g_qw->data_ptr();
                    const uint8_t* u_data = u_qw->data_ptr();
                    const int n_loc = o_end - o_begin;
                    thread_local std::vector<float> tl_gout, tl_uout;
                    if (static_cast<int>(tl_gout.size()) < n_loc) tl_gout.resize(static_cast<size_t>(n_loc));
                    if (static_cast<int>(tl_uout.size()) < n_loc) tl_uout.resize(static_cast<size_t>(n_loc));
                    int o = o_begin;
                    for (; o + 3 < o_end; o += 4) {
                        float gres[4];
                        cpu_quant_detail::dot_quant_q8_1_nr<4>(
                            g_qw->dtype, g_data + static_cast<size_t>(o) * g_qw->row_bytes,
                            g_qw->row_bytes, *xq, 0, K, gres);
                        for (int r = 0; r < 4; ++r)
                            tl_gout[static_cast<size_t>(o - o_begin + r)] = (g_b ? g_b->data[static_cast<size_t>(o + r)] : 0.0f) + gres[r];
                    }
                    for (; o < o_end; ++o) {
                        float gres[1];
                        cpu_quant_detail::dot_quant_q8_1_nr<1>(
                            g_qw->dtype, g_data + static_cast<size_t>(o) * g_qw->row_bytes,
                            g_qw->row_bytes, *xq, 0, K, gres);
                        tl_gout[static_cast<size_t>(o - o_begin)] = (g_b ? g_b->data[static_cast<size_t>(o)] : 0.0f) + gres[0];
                    }
                    o = o_begin;
                    for (; o + 3 < o_end; o += 4) {
                        float ures[4];
                        cpu_quant_detail::dot_quant_q8_1_nr<4>(
                            u_qw->dtype, u_data + static_cast<size_t>(o) * u_qw->row_bytes,
                            u_qw->row_bytes, *xq, 0, K, ures);
                        for (int r = 0; r < 4; ++r)
                            tl_uout[static_cast<size_t>(o - o_begin + r)] = (u_b ? u_b->data[static_cast<size_t>(o + r)] : 0.0f) + ures[r];
                    }
                    for (; o < o_end; ++o) {
                        float ures[1];
                        cpu_quant_detail::dot_quant_q8_1_nr<1>(
                            u_qw->dtype, u_data + static_cast<size_t>(o) * u_qw->row_bytes,
                            u_qw->row_bytes, *xq, 0, K, ures);
                        tl_uout[static_cast<size_t>(o - o_begin)] = (u_b ? u_b->data[static_cast<size_t>(o)] : 0.0f) + ures[0];
                    }
                    for (int i = 0; i < n_loc; ++i) {
                        y_ptr[o_begin + i] = act_fn(tl_gout[static_cast<size_t>(i)], tl_uout[static_cast<size_t>(i)]);
                    }
                    return;
                }

                // Prefill (M > 1): L1d-parameterized M blocking + K_BLK=256 panel unpack for Gate & Up!
                const size_t l1d   = cpu_pool_detail::query_l1d_cache_bytes();
                const int    l1_m  = std::clamp(static_cast<int>((l1d / 2u) / 352u) & ~3, 16, 128);
                const int    m_blk = (M <= l1_m * 4) ? M : (l1_m * 4);
                thread_local cpu_quant_detail::UnpackedWPanel256 tl_panel;
                thread_local std::vector<float>                  tl_gtile, tl_utile;
                if (static_cast<int>(tl_gtile.size()) < m_blk * 4) tl_gtile.resize(static_cast<size_t>(m_blk) * 4u);
                if (static_cast<int>(tl_utile.size()) < m_blk * 4) tl_utile.resize(static_cast<size_t>(m_blk) * 4u);

                for (int m0 = 0; m0 < M; m0 += m_blk) {
                    const int m_cnt = std::min(m_blk, M - m0);
                    for (int o = o_begin; o < o_end; o += 4) {
                        const int nr = std::min(4, o_end - o);
                        const uint8_t* g_base = g_qw->data_ptr() + static_cast<size_t>(o) * g_qw->row_bytes;
                        const uint8_t* u_base = u_qw->data_ptr() + static_cast<size_t>(o) * u_qw->row_bytes;
                        for (int r = 0; r < nr; ++r) {
                            const float gb = g_b ? g_b->data[static_cast<size_t>(o + r)] : 0.0f;
                            const float ub = u_b ? u_b->data[static_cast<size_t>(o + r)] : 0.0f;
                            for (int m = 0; m < m_cnt; ++m) {
                                tl_gtile[static_cast<size_t>(m) * 4u + r] = gb;
                                tl_utile[static_cast<size_t>(m) * 4u + r] = ub;
                            }
                        }
                        for (int k0 = 0; k0 < K; k0 += 256) {
                            const int kb = std::min(256, K - k0);
                            cpu_quant_detail::unpack_w_panel_256(g_qw->dtype, g_base, g_qw->row_bytes, nr, k0, kb, tl_panel);
                            cpu_quant_detail::gemm_panel_accum_q8_1(g_qw->dtype, tl_panel, nr, *xq, m0, m_cnt, k0, kb, tl_gtile.data());
                            cpu_quant_detail::unpack_w_panel_256(u_qw->dtype, u_base, u_qw->row_bytes, nr, k0, kb, tl_panel);
                            cpu_quant_detail::gemm_panel_accum_q8_1(u_qw->dtype, tl_panel, nr, *xq, m0, m_cnt, k0, kb, tl_utile.data());
                        }
                        for (int m = 0; m < m_cnt; ++m) {
                            float* dst = y_ptr + static_cast<size_t>(m0 + m) * static_cast<size_t>(N) + static_cast<size_t>(o);
                            for (int r = 0; r < nr; ++r) {
                                dst[r] = act_fn(tl_gtile[static_cast<size_t>(m) * 4u + r],
                                                tl_utile[static_cast<size_t>(m) * 4u + r]);
                            }
                        }
                    }
                }
                return;
            }

            // Fallback path for non-Q8_1 formats (F32, F16, BF16, Q2_K, Q3_K, IQ4_*, mlx_affine, etc.)
            const float* x_ptr = x_cptr;
            const bool use_l1 = (M >= 4 && K <= 16384 && (g_qw != nullptr || u_qw != nullptr));
            thread_local std::vector<float> tl_g, tl_u;
            if (use_l1) {
                if (static_cast<int>(tl_g.size()) < K) tl_g.resize(static_cast<size_t>(K));
                if (static_cast<int>(tl_u.size()) < K) tl_u.resize(static_cast<size_t>(K));
            }
            for (int o = o_begin; o < o_end; ++o) {
                const float gb = g_b ? g_b->data[static_cast<size_t>(o)] : 0.0f;
                const float ub = u_b ? u_b->data[static_cast<size_t>(o)] : 0.0f;

                if (M < 4 || K > 16384) {
                    const uint8_t* g_qr = g_qw ? (g_qw->data_ptr() + static_cast<size_t>(o) * g_qw->row_bytes) : nullptr;
                    const uint8_t* u_qr = u_qw ? (u_qw->data_ptr() + static_cast<size_t>(o) * u_qw->row_bytes) : nullptr;
                    const float*   g_fr = g_fw ? (g_fw->data.data()  + static_cast<size_t>(o) * static_cast<size_t>(K)) : nullptr;
                    const float*   u_fr = u_fw ? (u_fw->data.data()  + static_cast<size_t>(o) * static_cast<size_t>(K)) : nullptr;
                    for (int n = 0; n < M; ++n) {
                        const float* xr = x_ptr + static_cast<size_t>(n) * static_cast<size_t>(x_cols);
                        const float gv  = gb + (g_qw ? cpu_quant_detail::dot_quant_row(g_qw->dtype, g_qr, g_qw->mlx_affine, static_cast<size_t>(o), xr, K)
                                                     : cpu_quant_detail::dot_f32(g_fr, xr, K));
                        const float uv  = ub + (u_qw ? cpu_quant_detail::dot_quant_row(u_qw->dtype, u_qr, u_qw->mlx_affine, static_cast<size_t>(o), xr, K)
                                                     : cpu_quant_detail::dot_f32(u_fr, xr, K));
                        y_ptr[static_cast<size_t>(n) * static_cast<size_t>(N) + static_cast<size_t>(o)] = act_fn(gv, uv);
                    }
                    continue;
                }

                const float* wg = nullptr;
                const float* wu = nullptr;
                if (g_qw) {
                    cpu_quant_detail::dequant_quant_row_f32(
                        g_qw->dtype, g_qw->data_ptr() + static_cast<size_t>(o) * g_qw->row_bytes,
                        g_qw->mlx_affine, static_cast<size_t>(o), tl_g.data(), K);
                    wg = tl_g.data();
                } else {
                    wg = g_fw->data.data() + static_cast<size_t>(o) * static_cast<size_t>(K);
                }
                if (u_qw) {
                    cpu_quant_detail::dequant_quant_row_f32(
                        u_qw->dtype, u_qw->data_ptr() + static_cast<size_t>(o) * u_qw->row_bytes,
                        u_qw->mlx_affine, static_cast<size_t>(o), tl_u.data(), K);
                    wu = tl_u.data();
                } else {
                    wu = u_fw->data.data() + static_cast<size_t>(o) * static_cast<size_t>(K);
                }

                int n = 0;
                for (; n + 3 < M; n += 4) {
                    const float* x0 = x_ptr + static_cast<size_t>(n + 0) * static_cast<size_t>(x_cols);
                    const float* x1 = x_ptr + static_cast<size_t>(n + 1) * static_cast<size_t>(x_cols);
                    const float* x2 = x_ptr + static_cast<size_t>(n + 2) * static_cast<size_t>(x_cols);
                    const float* x3 = x_ptr + static_cast<size_t>(n + 3) * static_cast<size_t>(x_cols);
                    float g0, g1, g2, g3, u0, u1, u2, u3;
                    cpu_quant_detail::dot_f32_x4(wg, x0, x1, x2, x3, K, g0, g1, g2, g3);
                    cpu_quant_detail::dot_f32_x4(wu, x0, x1, x2, x3, K, u0, u1, u2, u3);
                    y_ptr[static_cast<size_t>(n + 0) * static_cast<size_t>(N) + static_cast<size_t>(o)] = act_fn(gb + g0, ub + u0);
                    y_ptr[static_cast<size_t>(n + 1) * static_cast<size_t>(N) + static_cast<size_t>(o)] = act_fn(gb + g1, ub + u1);
                    y_ptr[static_cast<size_t>(n + 2) * static_cast<size_t>(N) + static_cast<size_t>(o)] = act_fn(gb + g2, ub + u2);
                    y_ptr[static_cast<size_t>(n + 3) * static_cast<size_t>(N) + static_cast<size_t>(o)] = act_fn(gb + g3, ub + u3);
                }
                for (; n < M; ++n) {
                    const float* xr = x_ptr + static_cast<size_t>(n) * static_cast<size_t>(x_cols);
                    const float gv  = gb + cpu_quant_detail::dot_f32(wg, xr, K);
                    const float uv  = ub + cpu_quant_detail::dot_f32(wu, xr, K);
                    y_ptr[static_cast<size_t>(n) * static_cast<size_t>(N) + static_cast<size_t>(o)] = act_fn(gv, uv);
                }
            }
        };

        auto& pool = CpuThreadPool::instance();
        const int64_t work = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K) * 2;
        if (pool.num_threads() > 1 && work >= 32768 && N >= 16) {
            const int64_t align = use_fma_prefill ? 16 : 4;
            const int64_t cap_g = 64;
            const int64_t raw_g = N / std::max(1, pool.num_threads() * 4);
            const int64_t grain = std::max<int64_t>(align, std::min<int64_t>(cap_g, (raw_g + align - 1) & ~(align - 1)));
            if (M == 1) {
                pool.parallel_for_capped(0, N, grain, pool.decode_thread_cap(), run_range);
            } else {
                pool.parallel_for(0, N, grain, run_range);
            }
        } else {
            run_range(0, N);
        }

        if (alias_in) {
            c.slots[act_node.out] = std::move(tmp_y);
            c.q8_valid = false;
        }
    }

    static const char* cpu_step_kind_name(FusedStepKind k, OpType op) noexcept {
        switch (k) {
            case FusedStepKind::FusedQKV:            return "FusedQKV";
            case FusedStepKind::FusedParallelLinear: return "FusedParallelLinear";
            case FusedStepKind::FusedGateUpSwiGLU:   return "FusedGateUpSwiGLU";
            case FusedStepKind::FusedGateUpGeGLU:    return "FusedGateUpGeGLU";
            case FusedStepKind::FusedRopeCache:      return "FusedRopeCache";
            case FusedStepKind::FusedResidualNorm:   return "FusedResidualNorm";
            case FusedStepKind::FusedLinearResidual: return "FusedLinearResidual";
            case FusedStepKind::FusedElemChain:      return "FusedElemChain";
            case FusedStepKind::FusedMoeRouterTopK:  return "FusedMoeRouterTopK";
            case FusedStepKind::FusedNormAdaLN:      return "FusedNormAdaLN";
            case FusedStepKind::FusedGateResidual:   return "FusedGateResidual";
            case FusedStepKind::SingleOp:            return op_type_name(op);
        }
        return "SingleOp";
    }

    DType executed_weight_dtype(const std::string& wname, size_t& out_bytes) const noexcept {
        if (wname.empty()) return DType::UNKNOWN;
        if (const auto* qw = find_qweight(wname)) {
            out_bytes = qw->data_bytes() + qw->mlx_affine.scales.size() + qw->mlx_affine.biases.size();
            return qw->dtype;
        }
        if (const auto* fw = find_weight(wname)) {
            out_bytes = fw->data.size() * sizeof(float);
            return DType::F32;
        }
        return DType::UNKNOWN;
    }

    void maybe_slice_last_token_slot(const CompiledIR& compiled, ExecCtx& ctx) {
        if (!ctx.can_slice_last_token) return;
        const int cur_b = ctx.batch;
        if (cur_b <= 1) return;
        for (const auto& sname : compiled.slice_live_slots) {
            auto it = ctx.slots.find(sname);
            if (it == ctx.slots.end()) continue;
            auto& t = it->second;
            if (t.rows == cur_b && t.cols > 0) {
                const int cols = t.cols;
                const int last = t.rows - 1;
                if (t.view_ptr) {
                    const float* src = t.view_ptr + static_cast<size_t>(last) * static_cast<size_t>(cols);
                    t.data.assign(src, src + cols);
                    t.view_ptr  = nullptr;
                    t.arena_ptr = nullptr;
                } else if (t.arena_ptr) {
                    std::memmove(t.arena_ptr,
                                 t.arena_ptr + static_cast<size_t>(last) * static_cast<size_t>(cols),
                                 static_cast<size_t>(cols) * sizeof(float));
                } else {
                    std::memmove(t.data.data(),
                                 t.data.data() + static_cast<size_t>(last) * static_cast<size_t>(cols),
                                 static_cast<size_t>(cols) * sizeof(float));
                    t.data.resize(static_cast<size_t>(cols));
                }
                t.rows = 1;
            }
        }
        ctx.n_past              += (cur_b - 1);
        ctx.batch                = 1;
        ctx.can_slice_last_token = false;
        ctx.q8_valid             = false;
    }

    void execute_compiled_plan_range(const CompiledIR& compiled, ExecCtx& ctx, int range_begin, int range_end) {
        const auto& ops      = compiled.ir.ops;
        const int   n_ops    = static_cast<int>(ops.size());
        range_begin          = std::clamp(range_begin, 0, n_ops);
        range_end            = std::clamp(range_end, range_begin, n_ops);
        const int   slice_op = ctx.can_slice_last_token ? compiled.prefill_last_token_slice_op : -1;

        if (compiled.exec_plan.empty()) {
            for (int oi = range_begin; oi < range_end; ++oi) {
                const auto& nd = ops[static_cast<size_t>(oi)];
                if (oi == slice_op) maybe_slice_last_token_slot(compiled, ctx);
                ctx.op_idx = static_cast<size_t>(oi);
                if (!profiling_enabled_) {
                    dispatch_op(*this, nd, ctx);
                } else {
                    const auto t0 = std::chrono::steady_clock::now();
                    dispatch_op(*this, nd, ctx);
                    const auto t1 = std::chrono::steady_clock::now();
                    size_t br = 0;
                    const DType edt = executed_weight_dtype(nd.weight, br);
                    telemetry_records_.push_back(CpuTelemetryRecord{
                        oi, oi, oi + 1, op_type_name(nd.op), nd.weight,
                        edt, edt, true,
                        std::chrono::duration<double, std::micro>(t1 - t0).count(), br
                    });
                }
                if (nd.op != OpType::LINEAR) ctx.q8_valid = false;
            }
            return;
        }

        int step_idx = 0;
        for (const auto& step : compiled.exec_plan) {
            const int sb = step.op_begin;
            const int se = step.op_end;
            if (se <= range_begin) { ++step_idx; continue; }
            if (sb >= range_end)   break;

            const bool full_step = (sb >= range_begin && se <= range_end);
            const bool can_fuse  = full_step && !(slice_op > sb && slice_op < se);
            if (slice_op == sb && sb < n_ops) {
                maybe_slice_last_token_slot(compiled, ctx);
            }

            const auto t0 = profiling_enabled_ ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
            bool used_fused = false;
            ctx.cur_step    = &step;

            if (can_fuse && step.kind == FusedStepKind::FusedElemChain) {
                ctx.op_idx = static_cast<size_t>(sb);
                exec_fused_elem_chain(compiled, step, ctx);
                ctx.q8_valid = false;
                used_fused = true;
            } else if (can_fuse && step.kind == FusedStepKind::FusedMoeRouterTopK) {
                ctx.op_idx = static_cast<size_t>(sb);
                exec_fused_moe_router_topk(compiled, step, ctx);
                ctx.q8_valid = false;
                used_fused = true;
            } else if (can_fuse && sched_fuse_qkv_ && step.kind == FusedStepKind::FusedQKV) {
                ctx.op_idx = static_cast<size_t>(sb);
                exec_fused_qkv(compiled, step, ctx);
                used_fused = true;
            } else if (can_fuse && sched_fuse_gate_up_ &&
                       (step.kind == FusedStepKind::FusedGateUpSwiGLU ||
                        step.kind == FusedStepKind::FusedGateUpGeGLU)) {
                ctx.op_idx = static_cast<size_t>(sb);
                exec_fused_gate_up(compiled, step, ctx);
                used_fused = true;
            } else {
                const int lo = std::max(sb, range_begin);
                const int hi = std::min(se, range_end);
                for (int oi = lo; oi < hi; ++oi) {
                    const auto& nd = ops[static_cast<size_t>(oi)];
                    if (oi == slice_op) maybe_slice_last_token_slot(compiled, ctx);
                    ctx.op_idx = static_cast<size_t>(oi);
                    dispatch_op(*this, nd, ctx);
                    if (nd.op != OpType::CONV3D && nd.op != OpType::CONV2D && nd.op != OpType::PAD &&
                        !(nd.op == OpType::REPEAT && nd.attr.nd_rank > 0) && !nd.out.empty() && !nd.in0.empty()) {
                        auto git = ctx.slot_grid_3d.find(nd.in0);
                        if (git != ctx.slot_grid_3d.end() && git->second.valid()) {
                            auto sit = ctx.slots.find(nd.out);
                            const int gprod = git->second.t * git->second.h * git->second.w;
                            if (sit != ctx.slots.end() && gprod > 0 && (sit->second.rows % gprod) == 0) {
                                ctx.slot_grid_3d[nd.out] = git->second;
                            }
                        }
                    }
                    if (nd.op != OpType::LINEAR) ctx.q8_valid = false;
                }
            }
            ctx.cur_step = nullptr;

            if (profiling_enabled_) {
                const auto t1 = std::chrono::steady_clock::now();
                const auto& lead = ops[static_cast<size_t>(sb)];
                size_t total_br  = 0;
                DType  edt       = DType::UNKNOWN;
                std::string wnm  = lead.weight;
                for (int oi = std::max(sb, range_begin); oi < std::min(se, range_end); ++oi) {
                    const auto& nd = ops[static_cast<size_t>(oi)];
                    size_t b = 0;
                    const DType dt = executed_weight_dtype(nd.weight, b);
                    if (dt != DType::UNKNOWN) {
                        if (edt == DType::UNKNOWN) edt = dt;
                        else if (edt != dt) edt = DType::UNKNOWN;
                        if (wnm.empty()) wnm = nd.weight;
                    }
                    total_br += b;
                }
                telemetry_records_.push_back(CpuTelemetryRecord{
                    step_idx,
                    std::max(sb, range_begin),
                    std::min(se, range_end),
                    cpu_step_kind_name(step.kind, lead.op),
                    wnm,
                    (step.weight_dtype != DType::UNKNOWN) ? step.weight_dtype : edt,
                    edt,
                    used_fused || step.kind == FusedStepKind::SingleOp,
                    std::chrono::duration<double, std::micro>(t1 - t0).count(),
                    total_br
                });
            }
            ++step_idx;
        }
    }

    void execute_compiled_plan(const CompiledIR& compiled, ExecCtx& ctx) {
        execute_compiled_plan_range(compiled, ctx, 0, static_cast<int>(compiled.ir.ops.size()));
    }

    static inline int32_t argmax_row_f32(const float* row, int V) {
        auto& pool = CpuThreadPool::instance();
        const int cap_t = pool.decode_thread_cap();
        if (cap_t > 1 && V >= 16384) {
            std::vector<int32_t> best_ids(static_cast<size_t>(cap_t), 0);
            std::vector<float>   best_vals(static_cast<size_t>(cap_t), -1e38f);
            const int64_t grain = std::max<int64_t>(2048, V / (cap_t * 2));
            pool.parallel_for_capped(0, V, grain, cap_t, [&](int64_t b, int64_t e, int tid) {
                int32_t loc_id  = static_cast<int32_t>(b);
                float   loc_val = row[b];
                for (int64_t i = b + 1; i < e; ++i) {
                    if (row[i] > loc_val) { loc_val = row[i]; loc_id = static_cast<int32_t>(i); }
                }
                if (loc_val > best_vals[static_cast<size_t>(tid)] ||
                    (loc_val == best_vals[static_cast<size_t>(tid)] && loc_id < best_ids[static_cast<size_t>(tid)])) {
                    best_vals[static_cast<size_t>(tid)] = loc_val;
                    best_ids[static_cast<size_t>(tid)]  = loc_id;
                }
            });
            int32_t g_id  = best_ids[0];
            float   g_val = best_vals[0];
            for (int t = 1; t < cap_t; ++t) {
                if (best_vals[static_cast<size_t>(t)] > g_val ||
                    (best_vals[static_cast<size_t>(t)] == g_val && best_ids[static_cast<size_t>(t)] < g_id)) {
                    g_val = best_vals[static_cast<size_t>(t)];
                    g_id  = best_ids[static_cast<size_t>(t)];
                }
            }
            return g_id;
        }
        int32_t best_id  = 0;
        float   best_val = row[0];
        for (int i = 1; i < V; ++i) {
            if (row[i] > best_val) { best_val = row[i]; best_id = i; }
        }
        return best_id;
    }

    int min_ring_cache_len(const CompiledIR& compiled) const noexcept {
        int min_len = 0;
        for (const auto& spec : compiled.caches) {
            if (spec.mode == CacheMode::Ring && spec.length > 0) {
                min_len = (min_len == 0) ? spec.length : std::min(min_len, spec.length);
            }
        }
        return min_len;
    }

    bool execute_single(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        std::vector<float>&         out_logits) {
        ExecCtx ctx;
        ctx.slots.swap(persistent_slots_);
        ctx.q8_scratch           = &q8_act_;
        ctx.batch                = static_cast<int>(tokens.size());
        ctx.n_past               = n_past;
        ctx.can_slice_last_token = (tokens.size() > 1);
        ctx.tokens               = &tokens;
        ctx.compiled             = &compiled;
        if (can_use_phys_arena(compiled)) {
            prepare_phys_arena(compiled, ctx.batch, ctx.can_slice_last_token);
            ctx.phys_arena = &phys_arena_;
        }

        execute_compiled_plan(compiled, ctx);
        bool ok = false;
        auto it = ctx.slots.find("logits");
        if (it != ctx.slots.end() && it->second.rows > 0 && it->second.cols > 0) {
            const int    cols     = it->second.cols;
            const int    last_row = it->second.rows - 1;
            const float* row      = it->second.cptr() + static_cast<size_t>(last_row) * static_cast<size_t>(cols);
            out_logits.assign(row, row + cols);
            ok = true;
        }
        persistent_slots_.swap(ctx.slots);
        return ok;
    }

    bool execute(const CompiledIR&           compiled,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        if (tokens.empty()) return false;
        CpuActiveComputeGuard guard;
        const int min_ring = min_ring_cache_len(compiled);
        if (min_ring > 0 && tokens.size() > 1u &&
            (n_past + static_cast<int>(tokens.size())) > min_ring) {
            int cur_past = n_past;
            size_t pos   = 0;
            if (cur_past < min_ring) {
                const size_t n_take = std::min<size_t>(static_cast<size_t>(min_ring - cur_past), tokens.size());
                std::vector<int32_t> slice(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(n_take));
                if (!execute_single(compiled, slice, cur_past, out_logits)) return false;
                cur_past += static_cast<int>(n_take);
                pos      += n_take;
            }
            std::vector<int32_t> one(1, 0);
            while (pos < tokens.size()) {
                one[0] = tokens[pos++];
                if (!execute_single(compiled, one, cur_past++, out_logits)) return false;
            }
            return true;
        }
        return execute_single(compiled, tokens, n_past, out_logits);
    }

    bool execute_greedy_single(const CompiledIR&           compiled,
                               const std::vector<int32_t>& tokens,
                               int                         n_past,
                               int32_t&                    out_next_token) {
        ExecCtx ctx;
        ctx.slots.swap(persistent_slots_);
        ctx.q8_scratch           = &q8_act_;
        ctx.batch                = static_cast<int>(tokens.size());
        ctx.n_past               = n_past;
        ctx.can_slice_last_token = (tokens.size() > 1);
        ctx.tokens               = &tokens;
        ctx.compiled             = &compiled;
        if (can_use_phys_arena(compiled)) {
            prepare_phys_arena(compiled, ctx.batch, ctx.can_slice_last_token);
            ctx.phys_arena = &phys_arena_;
        }

        execute_compiled_plan(compiled, ctx);
        bool ok = false;
        auto it = ctx.slots.find("logits");
        if (it != ctx.slots.end() && it->second.rows > 0 && it->second.cols > 0) {
            const int    V    = it->second.cols;
            const int    last = it->second.rows - 1;
            const float* row  = it->second.cptr() + static_cast<size_t>(last) * static_cast<size_t>(V);
            out_next_token    = argmax_row_f32(row, V);
            ok                = true;
        }
        persistent_slots_.swap(ctx.slots);
        return ok;
    }

    bool execute_greedy(const CompiledIR&           compiled,
                        const std::vector<int32_t>& tokens,
                        int                         n_past,
                        int32_t&                    out_next_token) override {
        if (tokens.empty()) return false;
        CpuActiveComputeGuard guard;
        const int min_ring = min_ring_cache_len(compiled);
        if (min_ring > 0 && tokens.size() > 1u &&
            (n_past + static_cast<int>(tokens.size())) > min_ring) {
            int cur_past = n_past;
            size_t pos   = 0;
            if (cur_past < min_ring) {
                const size_t n_take = std::min<size_t>(static_cast<size_t>(min_ring - cur_past), tokens.size());
                std::vector<int32_t> slice(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(n_take));
                if (!execute_greedy_single(compiled, slice, cur_past, out_next_token)) return false;
                cur_past += static_cast<int>(n_take);
                pos      += n_take;
            }
            std::vector<int32_t> one(1, 0);
            while (pos < tokens.size()) {
                one[0] = tokens[pos++];
                if (!execute_greedy_single(compiled, one, cur_past++, out_next_token)) return false;
            }
            return true;
        }
        return execute_greedy_single(compiled, tokens, n_past, out_next_token);
    }

    bool decode_greedy_steps(const CompiledIR&     compiled,
                             int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             int                   eos_id,
                             int                   bos_id,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens) override {
        out_tokens.clear();
        if (n_steps <= 0) return true;
        CpuActiveComputeGuard guard;
        out_tokens.reserve(static_cast<size_t>(n_steps));

        ExecCtx ctx;
        ctx.slots.swap(persistent_slots_);
        ctx.q8_scratch           = &q8_act_;
        ctx.compiled             = &compiled;
        ctx.can_slice_last_token = false;
        if (can_use_phys_arena(compiled)) {
            prepare_phys_arena(compiled, 1, false);
            ctx.phys_arena = &phys_arena_;
        }

        std::vector<int32_t> tok_buf(1, first_token);
        ctx.tokens = &tok_buf;

        bool ok = true;
        int32_t cur = first_token;
        for (int step = 0; step < n_steps; ++step) {
            tok_buf[0]   = cur;
            ctx.batch    = 1;
            ctx.n_past   = n_past + step;
            ctx.q8_valid = false;

            execute_compiled_plan(compiled, ctx);
            auto it = ctx.slots.find("logits");
            if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) {
                ok = false;
                break;
            }
            const int    V    = it->second.cols;
            const int    last = it->second.rows - 1;
            const float* row  = it->second.cptr() + static_cast<size_t>(last) * static_cast<size_t>(V);
            const int32_t nxt = argmax_row_f32(row, V);
            out_tokens.push_back(nxt);
            cur = nxt;
            if (stop_on_eos && (nxt == eos_id || (bos_id >= 0 && nxt == bos_id && eos_id < 0))) {
                break;
            }
        }
        persistent_slots_.swap(ctx.slots);
        return ok;
    }

    bool execute_subgraph(const CompiledIR&                                        compiled,
                          int                                                      op_begin,
                          int                                                      op_end,
                          const std::vector<int32_t>&                              tokens,
                          int                                                      n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) LLMOO_CPU_PLUGIN_OVERRIDE {
        const int n_ops = static_cast<int>(compiled.ir.ops.size());
        if (op_begin < 0 || op_end < op_begin || op_end > n_ops) return false;
        CpuActiveComputeGuard guard;

        ExecCtx ctx;
        ctx.batch                = std::max(1, static_cast<int>(tokens.size()));
        ctx.n_past               = n_past;
        ctx.can_slice_last_token = false;
        ctx.tokens               = tokens.empty() ? nullptr : &tokens;
        ctx.compiled             = &compiled;

        int explicit_batch_B = 0;
        Grid3D init_grid{};
        for (const auto& [sname, vec] : in_slots) {
            if (sname == "__batch_size") {
                if (!vec.empty()) {
                    explicit_batch_B = std::max(1, static_cast<int>(std::lround(vec[0])));
                }
                continue;
            }
            if (sname == "__grid_thw") {
                if (vec.size() >= 3u) {
                    init_grid.t = std::max(1, static_cast<int>(std::lround(vec[0])));
                    init_grid.h = std::max(1, static_cast<int>(std::lround(vec[1])));
                    init_grid.w = std::max(1, static_cast<int>(std::lround(vec[2])));
                }
                continue;
            }
            if (sname == "__cross_attn_valid_lens") {
                ctx.cross_attn_valid_lens.clear();
                ctx.cross_attn_valid_lens.reserve(vec.size());
                for (float fv : vec) ctx.cross_attn_valid_lens.push_back(static_cast<int>(std::lround(fv)));
                continue;
            }
            const std::string target_name =
                (!compiled.ir.input_param_names.empty() && sname == compiled.ir.input_param_names[0] &&
                 in_slots.find("inputs") == in_slots.end())
                    ? std::string("inputs")
                    : sname;
            int cols = 0;
            if (auto it = compiled.slot_feature_dims.find(target_name); it != compiled.slot_feature_dims.end() && it->second > 0) {
                cols = it->second;
            } else if (auto it2 = compiled.slot_feature_dims.find(sname); it2 != compiled.slot_feature_dims.end() && it2->second > 0) {
                cols = it2->second;
            }
            int rows = ctx.batch;
            if (cols <= 0) {
                cols = (rows > 0 && static_cast<int>(vec.size()) % rows == 0)
                           ? static_cast<int>(vec.size()) / rows
                           : static_cast<int>(vec.size());
            } else if (static_cast<int>(vec.size()) % cols == 0 && static_cast<int>(vec.size()) > 0) {
                rows = static_cast<int>(vec.size()) / cols;
            }
            if (tokens.empty() && rows > 0) {
                ctx.batch = rows;
            }
            ctx.slots[target_name] = Tensor2D{cols, rows, vec};
            if (target_name != sname) {
                ctx.slots[sname] = Tensor2D{cols, rows, vec};
            }
        }
        if (init_grid.valid()) {
            const int gprod = init_grid.t * init_grid.h * init_grid.w;
            for (const auto& [sn, st] : ctx.slots) {
                if (gprod > 0 && st.rows > 0 && (st.rows % gprod) == 0) {
                    ctx.slot_grid_3d[sn] = init_grid;
                }
            }
        }
        if (explicit_batch_B > 0) {
            ctx.num_batches = explicit_batch_B;
        } else if (tokens.empty()) {
            auto cit = ctx.slots.find("cond_t");
            if (cit != ctx.slots.end() && cit->second.rows >= 2) {
                const int cand_B = cit->second.rows;
                bool all_div = true;
                for (const auto& [sn, st] : ctx.slots) {
                    if (st.rows <= 0 || (st.rows % cand_B) != 0) { all_div = false; break; }
                }
                if (all_div) ctx.num_batches = cand_B;
            }
        }

        execute_compiled_plan_range(compiled, ctx, op_begin, op_end);

        if (!out_slots.empty()) {
            for (auto& [sname, dst] : out_slots) {
                auto it = ctx.slots.find(sname);
                if (it != ctx.slots.end()) {
                    const float* p = it->second.cptr();
                    dst.assign(p, p + it->second.numel());
                }
            }
        } else {
            // Export slots produced inside [op_begin, op_end) that are consumed after op_end (plus "logits").
            std::unordered_set<std::string> produced;
            for (int oi = op_begin; oi < op_end; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (!nd.out.empty()) produced.insert(nd.out);
                if (!nd.out2.empty()) produced.insert(nd.out2);
                for (const auto& eo : nd.extra_outs) {
                    if (!eo.empty()) produced.insert(eo);
                }
            }
            std::unordered_set<std::string> live_out;
            for (int oi = op_end; oi < n_ops; ++oi) {
                const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
                if (produced.count(nd.in0)) live_out.insert(nd.in0);
                if (produced.count(nd.in1)) live_out.insert(nd.in1);
                if (produced.count(nd.in2)) live_out.insert(nd.in2);
            }
            if (produced.count("logits")) live_out.insert("logits");
            if (op_end == n_ops) {
                for (const auto& os : compiled.ir.output_slots) {
                    if (!os.empty() && (produced.count(os) || ctx.slots.count(os))) {
                        live_out.insert(os);
                    }
                }
            }
            if (live_out.empty() && op_end > op_begin) {
                const auto& last_nd = compiled.ir.ops[static_cast<size_t>(op_end - 1)];
                if (!last_nd.out.empty()) live_out.insert(last_nd.out);
            }
            for (const auto& sname : live_out) {
                auto it = ctx.slots.find(sname);
                if (it != ctx.slots.end()) {
                    const float* p = it->second.cptr();
                    out_slots[sname].assign(p, p + it->second.numel());
                }
            }
        }
        return true;
    }

    bool execute_op_range(const CompiledIR&                                        compiled,
                          int                                                      op_begin,
                          int                                                      op_end,
                          const std::vector<int32_t>&                              tokens,
                          int                                                      n_past,
                          const std::unordered_map<std::string, std::vector<float>>& in_slots,
                          std::unordered_map<std::string, std::vector<float>>&       out_slots) {
        return execute_subgraph(compiled, op_begin, op_end, tokens, n_past, in_slots, out_slots);
    }

    bool execute_ragged_paged(const CompiledIR&          compiled,
                              const RaggedBatchEnvelope& env,
                              PagedKvPool&               pool,
                              std::vector<float>&        out_seq_last_logits) override {
        const int B = static_cast<int>(env.cu_seqlens.size()) - 1;
        const int T = static_cast<int>(env.tokens_flat.size());
        if (B <= 0 || T <= 0) return false;
        if (static_cast<int>(env.pos_ids.size()) != T ||
            static_cast<int>(env.seq_ids.size()) != T ||
            static_cast<int>(env.context_lens.size()) != B ||
            env.cu_seqlens.back() != T) {
            return false;
        }

        CpuActiveComputeGuard guard;
        ExecCtx ctx;
        ctx.batch      = T;
        ctx.n_past     = 0;
        ctx.tokens     = &env.tokens_flat;
        ctx.compiled   = &compiled;
        ctx.ragged_env = &env;
        ctx.paged_pool = &pool;

        execute_compiled_plan(compiled, ctx);

        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows < T || it->second.cols <= 0) return false;
        const int V = it->second.cols;
        out_seq_last_logits.assign(static_cast<size_t>(B) * static_cast<size_t>(V), 0.0f);
        for (int b = 0; b < B; ++b) {
            const int last_t = env.cu_seqlens[static_cast<size_t>(b + 1)] - 1;
            if (last_t < 0 || last_t >= it->second.rows) return false;
            std::copy_n(it->second.data.data() + static_cast<size_t>(last_t) * static_cast<size_t>(V),
                        V, out_seq_last_logits.data() + static_cast<size_t>(b) * static_cast<size_t>(V));
        }
        return true;
    }

    int resolve_input_dim(const CompiledIR& compiled) const {
        if (auto it = compiled.slot_feature_dims.find("inputs");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            return it->second;
        }
        return cfg_.get_any_or<int>({"input_dim", "in_dim"}, 0);
    }

    bool forward_batch(const CompiledIR&         compiled,
                       const std::vector<float>& inputs,
                       int                       batch_size,
                       std::vector<float>&       out_logits) override {
        const int in_dim = resolve_input_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0) return false;
        CpuActiveComputeGuard guard;
        ExecCtx ctx;
        ctx.slots.swap(persistent_slots_);
        ctx.q8_scratch      = &q8_act_;
        ctx.batch           = batch_size;
        ctx.compiled        = &compiled;
        Tensor2D& in_slot   = prepare_out_slot(ctx, "inputs", in_dim, batch_size, false);
        const size_t n_in   = std::min(inputs.size(), in_slot.data.size());
        std::memcpy(in_slot.data.data(), inputs.data(), n_in * sizeof(float));
        execute_compiled_plan(compiled, ctx);
        bool ok = false;
        auto it = ctx.slots.find("logits");
        if (it != ctx.slots.end()) {
            const float* p = it->second.cptr();
            out_logits.assign(p, p + it->second.numel());
            ok = true;
        }
        persistent_slots_.swap(ctx.slots);
        return ok;
    }

    std::string resolve_weight_name(const std::string& wname) const {
        if (weights_.count(wname) || qweights_.count(wname)) return wname;
        if (wname == "output.weight" && (weights_.count("token_embd.weight") || qweights_.count("token_embd.weight"))) {
            return "token_embd.weight";
        }
        return wname;
    }

    static void resolve_spatial_dims(int rows, int attr_h, int attr_w, int& N, int& H_in, int& W_in) {
        H_in = attr_h;
        W_in = attr_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
            W_in = std::max(1, rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, rows / H_in);
        }
        N = std::max(1, rows / std::max(1, H_in * W_in));
    }

    bool run_backward_and_optimize(const CompiledIR&                  compiled,
                                   const std::vector<SavedOpTensors>& saved,
                                   Tensor2D                           d_logits,
                                   const std::vector<int32_t>*        tokens,
                                   const TrainConfig&                 train_cfg,
                                   float                              max_grad_norm) {
        std::unordered_map<std::string, std::vector<float>> grads;
        std::unordered_map<std::string, Tensor2D>           slot_grads;

        auto accum_slot_grad = [&](const std::string& sname, const Tensor2D& dg) {
            if (sname.empty() || dg.data.empty()) return;
            auto it = slot_grads.find(sname);
            if (it == slot_grads.end()) {
                slot_grads.emplace(sname, dg);
            } else {
                auto& dst = it->second;
                const size_t n = std::min(dst.data.size(), dg.data.size());
                for (size_t k = 0; k < n; ++k) dst.data[k] += dg.data[k];
            }
        };

        auto get_wgrad = [&](const std::string& raw_wname, size_t n) -> std::vector<float>* {
            const std::string wname = resolve_weight_name(raw_wname);
            if (is_weight_frozen(wname, train_cfg.frozen_weights)) return nullptr;
            if (!weights_.count(wname)) return nullptr;
            auto& g = grads[wname];
            if (g.empty()) g.assign(n, 0.0f);
            return &g;
        };

        slot_grads["logits"] = std::move(d_logits);

        for (int i = static_cast<int>(compiled.ir.ops.size()) - 1; i >= 0; --i) {
            const auto& node = compiled.ir.ops[static_cast<size_t>(i)];
            const auto& sv   = saved[static_cast<size_t>(i)];

            // Multi-output SLICE_QKV: gather any active gradients across q/k/v outputs
            if (node.op == OpType::SLICE_QKV) {
                const std::string k_slot = (node.extra_outs.size() >= 1) ? node.extra_outs[0] : std::string();
                const std::string v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : std::string();
                const bool has_q = !node.out.empty() && slot_grads.count(node.out) > 0;
                const bool has_k = !k_slot.empty() && slot_grads.count(k_slot) > 0;
                const bool has_v = !v_slot.empty() && slot_grads.count(v_slot) > 0;
                if (!has_q && !has_k && !has_v) continue;

                const int rows = sv.in0.rows;
                const int d    = sv.in0.cols / 3;
                Tensor2D dx{sv.in0.cols, rows, std::vector<float>(sv.in0.data.size(), 0.0f)};
                auto copy_part = [&](const std::string& s, int part) {
                    if (s.empty()) return;
                    auto it = slot_grads.find(s);
                    if (it == slot_grads.end()) return;
                    const Tensor2D g = std::move(it->second);
                    slot_grads.erase(it);
                    for (int r = 0; r < rows; ++r) {
                        std::copy_n(g.data.data() + static_cast<size_t>(r) * d, d,
                                    dx.data.data() + static_cast<size_t>(r) * sv.in0.cols + static_cast<size_t>(part) * d);
                    }
                };
                copy_part(node.out, 0);
                copy_part(k_slot, 1);
                copy_part(v_slot, 2);
                accum_slot_grad(node.in0, dx);
                continue;
            }

            auto git = slot_grads.find(node.out);
            if (git == slot_grads.end()) continue;
            Tensor2D dy = std::move(git->second);
            slot_grads.erase(git);

            const Tensor2D& x = sv.in0;

            switch (node.op) {
                case OpType::LINEAR: {
                    const Tensor2D* w = find_weight(node.weight);
                    if (!w) {
                        std::fprintf(stderr, "[llmoo/cpu] Backward error: missing weight '%s' for LINEAR #%d\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    const int M     = x.rows;
                    const int in_d  = w->cols;
                    const int out_d = w->rows;

                    if (auto* gw = get_wgrad(node.weight, w->data.size())) {
                        for (int m = 0; m < M; ++m) {
                            const float* xr  = x.data.data()  + static_cast<size_t>(m) * static_cast<size_t>(in_d);
                            const float* dyr = dy.data.data() + static_cast<size_t>(m) * static_cast<size_t>(out_d);
                            for (int o = 0; o < out_d; ++o) {
                                const float dy_o = dyr[o];
                                float* gwr = gw->data() + static_cast<size_t>(o) * static_cast<size_t>(in_d);
                                for (int k = 0; k < in_d; ++k) gwr[k] += dy_o * xr[k];
                            }
                        }
                    }
                    if (!node.bias.empty()) {
                        if (auto* gb = get_wgrad(node.bias, static_cast<size_t>(out_d))) {
                            for (int m = 0; m < M; ++m) {
                                const float* dyr = dy.data.data() + static_cast<size_t>(m) * static_cast<size_t>(out_d);
                                for (int o = 0; o < out_d; ++o) (*gb)[static_cast<size_t>(o)] += dyr[o];
                            }
                        }
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        Tensor2D dx{in_d, M, std::vector<float>(static_cast<size_t>(M) * static_cast<size_t>(in_d), 0.0f)};
                        for (int m = 0; m < M; ++m) {
                            const float* dyr = dy.data.data() + static_cast<size_t>(m) * static_cast<size_t>(out_d);
                            float* dxr       = dx.data.data() + static_cast<size_t>(m) * static_cast<size_t>(in_d);
                            for (int o = 0; o < out_d; ++o) {
                                const float dy_o = dyr[o];
                                const float* wr  = w->data.data() + static_cast<size_t>(o) * static_cast<size_t>(in_d);
                                for (int k = 0; k < in_d; ++k) dxr[k] += dy_o * wr[k];
                            }
                        }
                        accum_slot_grad(node.in0, dx);
                    }
                    break;
                }
                case OpType::EMBEDDING: {
                    const Tensor2D* w = find_weight(node.weight);
                    if (!w) {
                        std::fprintf(stderr, "[llmoo/cpu] Backward error: missing weight '%s' for EMBEDDING #%d\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    if (tokens && !tokens->empty()) {
                        if (auto* gw = get_wgrad(node.weight, w->data.size())) {
                            const int D = w->cols;
                            const int V = w->rows;
                            const int L = std::min(static_cast<int>(tokens->size()), dy.rows);
                            for (int t = 0; t < L; ++t) {
                                const int32_t id = std::clamp((*tokens)[static_cast<size_t>(t)], 0, std::max(0, V - 1));
                                const float* dyr = dy.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
                                float* gwr       = gw->data() + static_cast<size_t>(id) * static_cast<size_t>(D);
                                for (int c = 0; c < D; ++c) gwr[c] += dyr[c];
                            }
                        }
                    }
                    break;
                }
                case OpType::MATMUL: {
                    const Tensor2D& a = sv.in0;
                    const Tensor2D& b = sv.in1;
                    const int M = a.rows;
                    const int K = a.cols;
                    const int N = node.attr.transpose_b ? b.rows : b.cols;
                    Tensor2D da{K, M, std::vector<float>(a.data.size(), 0.0f)};
                    Tensor2D db{b.cols, b.rows, std::vector<float>(b.data.size(), 0.0f)};
                    if (node.attr.transpose_b) {
                        // Y[M,N] = A[M,K] @ B[N,K]^T -> dA = dY @ B, dB = dY^T @ A
                        for (int m = 0; m < M; ++m) {
                            const float* dyr = dy.data.data() + static_cast<size_t>(m) * N;
                            const float* ar  = a.data.data()  + static_cast<size_t>(m) * K;
                            float* dar       = da.data.data() + static_cast<size_t>(m) * K;
                            for (int n = 0; n < N; ++n) {
                                const float g   = dyr[n];
                                const float* br = b.data.data()  + static_cast<size_t>(n) * K;
                                float* dbr      = db.data.data() + static_cast<size_t>(n) * K;
                                for (int k = 0; k < K; ++k) {
                                    dar[k] += g * br[k];
                                    dbr[k] += g * ar[k];
                                }
                            }
                        }
                    } else {
                        // Y[M,N] = A[M,K] @ B[K,N] -> dA = dY @ B^T, dB = A^T @ dY
                        for (int m = 0; m < M; ++m) {
                            const float* dyr = dy.data.data() + static_cast<size_t>(m) * N;
                            const float* ar  = a.data.data()  + static_cast<size_t>(m) * K;
                            float* dar       = da.data.data() + static_cast<size_t>(m) * K;
                            for (int k = 0; k < K; ++k) {
                                const float av  = ar[k];
                                const float* br = b.data.data()  + static_cast<size_t>(k) * N;
                                float* dbr      = db.data.data() + static_cast<size_t>(k) * N;
                                float acc_a     = 0.0f;
                                for (int n = 0; n < N; ++n) {
                                    acc_a  += dyr[n] * br[n];
                                    dbr[n] += av * dyr[n];
                                }
                                dar[k] = acc_a;
                            }
                        }
                    }
                    accum_slot_grad(node.in0, da);
                    accum_slot_grad(node.in1, db);
                    break;
                }
                case OpType::RELU: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = (x.data[k] > 0.0f) ? dy.data[k] : 0.0f;
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::GELU: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    constexpr float c0 = 0.7978845608f;
                    constexpr float c1 = 0.044715f;
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        const float v     = x.data[k];
                        const float inner = std::clamp(c0 * (v + c1 * v * v * v), -15.0f, 15.0f);
                        const float th    = std::tanh(inner);
                        const float sech2 = 1.0f - th * th;
                        const float deriv = 0.5f * (1.0f + th) + 0.5f * v * sech2 * c0 * (1.0f + 3.0f * c1 * v * v);
                        dx.data[k]        = dy.data[k] * deriv;
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SILU: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        const float v = x.data[k];
                        const float s = 1.0f / (1.0f + std::exp(-std::clamp(v, -80.0f, 80.0f)));
                        dx.data[k]    = dy.data[k] * (s + v * s * (1.0f - s));
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SIGMOID: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        const float s = 1.0f / (1.0f + std::exp(-std::clamp(x.data[k], -80.0f, 80.0f)));
                        dx.data[k]    = dy.data[k] * s * (1.0f - s);
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::TANH: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        const float th = std::tanh(std::clamp(x.data[k], -15.0f, 15.0f));
                        dx.data[k]     = dy.data[k] * (1.0f - th * th);
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SOFTPLUS: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        const float s = 1.0f / (1.0f + std::exp(-std::clamp(x.data[k], -80.0f, 80.0f)));
                        dx.data[k]    = dy.data[k] * s;
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SWIGLU: {
                    const Tensor2D& g = sv.in0;
                    const Tensor2D& u = sv.in1;
                    Tensor2D dg{g.cols, g.rows, std::vector<float>(g.data.size(), 0.0f)};
                    Tensor2D du{u.cols, u.rows, std::vector<float>(u.data.size(), 0.0f)};
                    for (size_t k = 0; k < g.data.size(); ++k) {
                        const float gv    = g.data[k];
                        const float s     = 1.0f / (1.0f + std::exp(-std::clamp(gv, -80.0f, 80.0f)));
                        const float silu  = gv * s;
                        const float dsilu = s + gv * s * (1.0f - s);
                        dg.data[k]        = dy.data[k] * u.data[k] * dsilu;
                        du.data[k]        = dy.data[k] * silu;
                    }
                    accum_slot_grad(node.in0, dg);
                    accum_slot_grad(node.in1, du);
                    break;
                }
                case OpType::GEGLU: {
                    const Tensor2D& g = sv.in0;
                    const Tensor2D& u = sv.in1;
                    Tensor2D dg{g.cols, g.rows, std::vector<float>(g.data.size(), 0.0f)};
                    Tensor2D du{u.cols, u.rows, std::vector<float>(u.data.size(), 0.0f)};
                    constexpr float c0 = 0.7978845608f;
                    constexpr float c1 = 0.044715f;
                    for (size_t k = 0; k < g.data.size(); ++k) {
                        const float gv    = g.data[k];
                        const float inner = std::clamp(c0 * (gv + c1 * gv * gv * gv), -15.0f, 15.0f);
                        const float th    = std::tanh(inner);
                        const float gelu  = 0.5f * gv * (1.0f + th);
                        const float dgelu = 0.5f * (1.0f + th) + 0.5f * gv * (1.0f - th * th) * c0 * (1.0f + 3.0f * c1 * gv * gv);
                        dg.data[k]        = dy.data[k] * u.data[k] * dgelu;
                        du.data[k]        = dy.data[k] * gelu;
                    }
                    accum_slot_grad(node.in0, dg);
                    accum_slot_grad(node.in1, du);
                    break;
                }
                case OpType::EXP: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = dy.data[k] * std::exp(x.data[k]);
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::LOG: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        dx.data[k] = (x.data[k] > 1e-20f) ? (dy.data[k] / x.data[k]) : 0.0f;
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SQRT: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        dx.data[k] = (x.data[k] > 0.0f) ? (dy.data[k] * 0.5f / std::sqrt(std::max(x.data[k], 1e-20f))) : 0.0f;
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::RSQRT: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        if (x.data[k] > 1e-20f) {
                            const float r = 1.0f / std::sqrt(x.data[k]);
                            dx.data[k]    = -0.5f * dy.data[k] * r * r * r;
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SQR: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = dy.data[k] * 2.0f * x.data[k];
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::ABS: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        dx.data[k] = (x.data[k] > 0.0f) ? dy.data[k] : ((x.data[k] < 0.0f) ? -dy.data[k] : 0.0f);
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::NEG: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = -dy.data[k];
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::COS: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = -dy.data[k] * std::sin(x.data[k]);
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SIN: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = dy.data[k] * std::cos(x.data[k]);
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::CLAMP: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) {
                        dx.data[k] = (x.data[k] >= node.attr.clamp_min && x.data[k] <= node.attr.clamp_max) ? dy.data[k] : 0.0f;
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::ADD_SCALAR: {
                    accum_slot_grad(node.in0, dy);
                    break;
                }
                case OpType::SCALE: {
                    const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const float s = (w && !w->data.empty()) ? w->data[0] : node.attr.scale;
                    if (w && !w->data.empty()) {
                        if (auto* gw = get_wgrad(node.weight, w->data.size())) {
                            double acc = 0.0;
                            for (size_t k = 0; k < x.data.size(); ++k) acc += static_cast<double>(dy.data[k]) * x.data[k];
                            (*gw)[0] += static_cast<float>(acc);
                        }
                    }
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (size_t k = 0; k < x.data.size(); ++k) dx.data[k] = dy.data[k] * s;
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    accum_slot_grad(node.in0, dy);
                    accum_slot_grad(node.in1, dy);
                    break;
                }
                case OpType::EW_ADD:
                case OpType::EW_SUB:
                case OpType::EW_MUL:
                case OpType::EW_DIV:
                case OpType::EW_MINMAX: {
                    const Tensor2D& a = sv.in0;
                    const Tensor2D* b = nullptr;
                    bool b_is_weight  = false;
                    if (!node.in1.empty()) {
                        b = &sv.in1;
                    } else if (!node.weight.empty()) {
                        b = find_weight(node.weight);
                        b_is_weight = true;
                    }
                    if (!b) {
                        std::fprintf(stderr, "[llmoo/cpu] Backward error: missing rhs for %s #%d\n",
                                     op_type_name(node.op), i);
                        return false;
                    }
                    const int b_rows = b_is_weight ? 1 : b->rows;
                    const int b_cols = b_is_weight ? static_cast<int>(b->data.size()) : b->cols;
                    const int out_r  = dy.rows;
                    const int out_c  = dy.cols;

                    Tensor2D da{a.cols, a.rows, std::vector<float>(a.data.size(), 0.0f)};
                    Tensor2D db;
                    std::vector<float>* gw = nullptr;
                    if (b_is_weight) {
                        gw = get_wgrad(node.weight, b->data.size());
                    } else {
                        db = Tensor2D{b->cols, b->rows, std::vector<float>(b->data.size(), 0.0f)};
                    }

                    for (int r = 0; r < out_r; ++r) {
                        const int ar = (a.rows == 1) ? 0 : r;
                        const int br = (b_rows == 1) ? 0 : r;
                        const float* arow  = a.data.data()  + static_cast<size_t>(ar) * a.cols;
                        const float* brow  = b->data.data() + static_cast<size_t>(br) * b_cols;
                        const float* dyrow = dy.data.data() + static_cast<size_t>(r) * out_c;
                        float*       darow = da.data.data() + static_cast<size_t>(ar) * a.cols;
                        float*       dbrow = b_is_weight ? (gw ? gw->data() : nullptr)
                                                         : (db.data.data() + static_cast<size_t>(br) * b_cols);

                        for (int col = 0; col < out_c; ++col) {
                            const int ac = (a.cols == 1) ? 0 : col;
                            const int bc = (b_cols == 1) ? 0 : col;
                            const float av = arow[ac];
                            const float bv = brow[bc];
                            const float g  = dyrow[col];
                            float ga = 0.0f, gb = 0.0f;
                            switch (node.op) {
                                case OpType::EW_ADD: ga = g; gb = g; break;
                                case OpType::EW_SUB: ga = g; gb = -g; break;
                                case OpType::EW_MUL: ga = g * bv; gb = g * av; break;
                                case OpType::EW_DIV: ga = g / bv; gb = -g * av / (bv * bv); break;
                                case OpType::EW_MINMAX: {
                                    if (node.attr.is_min) {
                                        if (av < bv) { ga = g; } else if (bv < av) { gb = g; } else { ga = 0.5f * g; gb = 0.5f * g; }
                                    } else {
                                        if (av > bv) { ga = g; } else if (bv > av) { gb = g; } else { ga = 0.5f * g; gb = 0.5f * g; }
                                    }
                                    break;
                                }
                                default: break;
                            }
                            darow[ac] += ga;
                            if (dbrow) dbrow[bc] += gb;
                        }
                    }
                    accum_slot_grad(node.in0, da);
                    if (!b_is_weight) accum_slot_grad(node.in1, db);
                    break;
                }
                case OpType::RMS_NORM: {
                    const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const float eps   = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_.get_float("rms_eps", 1e-6f);
                    const int norm_d  = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : x.cols);
                    const int n_grp   = (norm_d > 0 && x.cols % norm_d == 0) ? (x.cols / norm_d) : 1;
                    const int g_dim   = x.cols / n_grp;

                    std::vector<float>* gw = w ? get_wgrad(node.weight, w->data.size()) : nullptr;
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};

                    for (int r = 0; r < x.rows; ++r) {
                        for (int g = 0; g < n_grp; ++g) {
                            const size_t base = static_cast<size_t>(r) * x.cols + static_cast<size_t>(g) * g_dim;
                            const float* xr   = x.data.data()  + base;
                            const float* dyr  = dy.data.data() + base;
                            float*       dxr  = dx.data.data() + base;
                            double ss = 0.0;
                            for (int k = 0; k < g_dim; ++k) ss += static_cast<double>(xr[k]) * xr[k];
                            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / g_dim) + eps);
                            double dot = 0.0;
                            for (int k = 0; k < g_dim; ++k) {
                                const float wi = w ? (node.attr.add_one_weight ? (1.0f + w->data[static_cast<size_t>(k)]) : w->data[static_cast<size_t>(k)]) : 1.0f;
                                if (gw) (*gw)[static_cast<size_t>(k)] += dyr[k] * xr[k] * inv;
                                dot += static_cast<double>(dyr[k]) * wi * xr[k];
                            }
                            const float c_coeff = static_cast<float>(dot / g_dim) * inv * inv * inv;
                            for (int k = 0; k < g_dim; ++k) {
                                const float wi = w ? (node.attr.add_one_weight ? (1.0f + w->data[static_cast<size_t>(k)]) : w->data[static_cast<size_t>(k)]) : 1.0f;
                                dxr[k] = dyr[k] * wi * inv - xr[k] * c_coeff;
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::LAYER_NORM: {
                    const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const Tensor2D* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                    const float eps   = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    std::vector<float>* gw = w ? get_wgrad(node.weight, w->data.size()) : nullptr;
                    std::vector<float>* gb = b ? get_wgrad(node.bias, b->data.size()) : nullptr;

                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (int r = 0; r < x.rows; ++r) {
                        const float* xr  = x.data.data()  + static_cast<size_t>(r) * x.cols;
                        const float* dyr = dy.data.data() + static_cast<size_t>(r) * x.cols;
                        float*       dxr = dx.data.data() + static_cast<size_t>(r) * x.cols;
                        double mean = 0.0;
                        for (int k = 0; k < x.cols; ++k) mean += xr[k];
                        mean /= x.cols;
                        double var = 0.0;
                        for (int k = 0; k < x.cols; ++k) { double d = xr[k] - mean; var += d * d; }
                        const float inv = 1.0f / std::sqrt(static_cast<float>(var / x.cols) + eps);
                        double s1 = 0.0, s2 = 0.0;
                        for (int k = 0; k < x.cols; ++k) {
                            const float xhat = static_cast<float>(xr[k] - mean) * inv;
                            if (gw) (*gw)[static_cast<size_t>(k)] += dyr[k] * xhat;
                            if (gb) (*gb)[static_cast<size_t>(k)] += dyr[k];
                            const float g = dyr[k] * (w ? w->data[static_cast<size_t>(k)] : 1.0f);
                            s1 += g;
                            s2 += g * xhat;
                        }
                        const float mean_g  = static_cast<float>(s1 / x.cols);
                        const float mean_gx = static_cast<float>(s2 / x.cols);
                        for (int k = 0; k < x.cols; ++k) {
                            const float xhat = static_cast<float>(xr[k] - mean) * inv;
                            const float g    = dyr[k] * (w ? w->data[static_cast<size_t>(k)] : 1.0f);
                            dxr[k]           = (g - mean_g - xhat * mean_gx) * inv;
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::GROUP_NORM: {
                    const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const Tensor2D* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                    const float eps   = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
                    const int C       = x.cols;
                    int G             = (node.attr.groups > 0) ? node.attr.groups : 32;
                    if (G > C || (C % G) != 0) {
                        G = std::min(G, C);
                        while (G > 1 && (C % G) != 0) --G;
                    }
                    const int cpg = std::max(1, C / G);
                    int spatial = 1;
                    if (node.attr.in_h > 0 || node.attr.in_w > 0) {
                        const int H  = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, x.rows / node.attr.in_w);
                        const int W  = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, x.rows / node.attr.in_h);
                        const int sp = H * W;
                        if (sp > 0 && (x.rows % sp) == 0) spatial = sp;
                    }
                    const int N       = std::max(1, x.rows / spatial);
                    const int g_elems = spatial * cpg;
                    std::vector<float>* gw = w ? get_wgrad(node.weight, w->data.size()) : nullptr;
                    std::vector<float>* gb = b ? get_wgrad(node.bias, b->data.size()) : nullptr;

                    Tensor2D dx{C, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (int n = 0; n < N; ++n) {
                        for (int g = 0; g < G; ++g) {
                            const int c_start = g * cpg;
                            double mean = 0.0;
                            for (int s = 0; s < spatial; ++s) {
                                const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                                for (int ci = 0; ci < cpg; ++ci) mean += xr[ci];
                            }
                            mean /= static_cast<double>(g_elems);
                            double var = 0.0;
                            for (int s = 0; s < spatial; ++s) {
                                const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                                for (int ci = 0; ci < cpg; ++ci) { double d = xr[ci] - mean; var += d * d; }
                            }
                            const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(g_elems)) + eps);
                            double s1 = 0.0, s2 = 0.0;
                            for (int s = 0; s < spatial; ++s) {
                                const float* xr  = x.data.data()  + static_cast<size_t>(n * spatial + s) * C + c_start;
                                const float* dyr = dy.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                                for (int ci = 0; ci < cpg; ++ci) {
                                    const int ch     = c_start + ci;
                                    const float xhat = static_cast<float>(xr[ci] - mean) * inv_std;
                                    if (gw && static_cast<size_t>(ch) < gw->size()) (*gw)[static_cast<size_t>(ch)] += dyr[ci] * xhat;
                                    if (gb && static_cast<size_t>(ch) < gb->size()) (*gb)[static_cast<size_t>(ch)] += dyr[ci];
                                    const float wi   = (w && static_cast<size_t>(ch) < w->data.size()) ? w->data[static_cast<size_t>(ch)] : 1.0f;
                                    const float gv   = dyr[ci] * wi;
                                    s1 += gv;
                                    s2 += gv * xhat;
                                }
                            }
                            const float mean_g  = static_cast<float>(s1 / static_cast<double>(g_elems));
                            const float mean_gx = static_cast<float>(s2 / static_cast<double>(g_elems));
                            for (int s = 0; s < spatial; ++s) {
                                const float* xr  = x.data.data()  + static_cast<size_t>(n * spatial + s) * C + c_start;
                                const float* dyr = dy.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                                float*       dxr = dx.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                                for (int ci = 0; ci < cpg; ++ci) {
                                    const int ch     = c_start + ci;
                                    const float xhat = static_cast<float>(xr[ci] - mean) * inv_std;
                                    const float wi   = (w && static_cast<size_t>(ch) < w->data.size()) ? w->data[static_cast<size_t>(ch)] : 1.0f;
                                    const float gv   = dyr[ci] * wi;
                                    dxr[ci]          = (gv - mean_g - xhat * mean_gx) * inv_std;
                                }
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::L2_NORM: {
                    const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (int r = 0; r < x.rows; ++r) {
                        const float* xr  = x.data.data()  + static_cast<size_t>(r) * x.cols;
                        const float* dyr = dy.data.data() + static_cast<size_t>(r) * x.cols;
                        float*       dxr = dx.data.data() + static_cast<size_t>(r) * x.cols;
                        double ss = 0.0, dot = 0.0;
                        for (int c = 0; c < x.cols; ++c) {
                            ss  += static_cast<double>(xr[c]) * xr[c];
                            dot += static_cast<double>(dyr[c]) * xr[c];
                        }
                        const float inv  = 1.0f / std::sqrt(static_cast<float>(ss) + eps);
                        const float inv3 = inv * inv * inv;
                        for (int c = 0; c < x.cols; ++c) {
                            dxr[c] = dyr[c] * inv - xr[c] * static_cast<float>(dot) * inv3;
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::REDUCE_MEAN:
                case OpType::REDUCE_SUM:
                case OpType::MEAN_POOL: {
                    const bool axis0 = (node.op == OpType::MEAN_POOL) || (node.attr.axis == 0 || node.attr.axis == -2);
                    const bool is_mean = (node.op == OpType::REDUCE_MEAN || node.op == OpType::MEAN_POOL);
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    if (axis0) {
                        const float scale = is_mean ? (1.0f / static_cast<float>(std::max(1, x.rows))) : 1.0f;
                        for (int r = 0; r < x.rows; ++r) {
                            float* dxr = dx.data.data() + static_cast<size_t>(r) * x.cols;
                            for (int c = 0; c < x.cols; ++c) dxr[c] = dy.data[static_cast<size_t>(c)] * scale;
                        }
                    } else {
                        const float scale = is_mean ? (1.0f / static_cast<float>(std::max(1, x.cols))) : 1.0f;
                        for (int r = 0; r < x.rows; ++r) {
                            const float g = dy.data[static_cast<size_t>(r)] * scale;
                            float* dxr    = dx.data.data() + static_cast<size_t>(r) * x.cols;
                            for (int c = 0; c < x.cols; ++c) dxr[c] = g;
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::REDUCE_MAX: {
                    const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    if (axis0) {
                        for (int c = 0; c < x.cols; ++c) {
                            int best_r = 0;
                            float best_v = -1e38f;
                            for (int r = 0; r < x.rows; ++r) {
                                const float v = x.data[static_cast<size_t>(r) * x.cols + c];
                                if (r == 0 || v > best_v) { best_v = v; best_r = r; }
                            }
                            if (x.rows > 0) dx.data[static_cast<size_t>(best_r) * x.cols + c] = dy.data[static_cast<size_t>(c)];
                        }
                    } else {
                        for (int r = 0; r < x.rows; ++r) {
                            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                            int best_c = 0;
                            float best_v = -1e38f;
                            for (int c = 0; c < x.cols; ++c) {
                                if (c == 0 || xr[c] > best_v) { best_v = xr[c]; best_c = c; }
                            }
                            if (x.cols > 0) dx.data[static_cast<size_t>(r) * x.cols + best_c] = dy.data[static_cast<size_t>(r)];
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SOFTMAX: {
                    const Tensor2D& y = sv.out;
                    const bool axis0  = (node.attr.axis == 0 || node.attr.axis == -2);
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    if (axis0) {
                        for (int c = 0; c < x.cols; ++c) {
                            double dot = 0.0;
                            for (int r = 0; r < x.rows; ++r) {
                                const size_t idx = static_cast<size_t>(r) * x.cols + c;
                                dot += static_cast<double>(dy.data[idx]) * y.data[idx];
                            }
                            for (int r = 0; r < x.rows; ++r) {
                                const size_t idx = static_cast<size_t>(r) * x.cols + c;
                                dx.data[idx] = y.data[idx] * (dy.data[idx] - static_cast<float>(dot));
                            }
                        }
                    } else {
                        for (int r = 0; r < x.rows; ++r) {
                            const float* yr  = y.data.data()  + static_cast<size_t>(r) * x.cols;
                            const float* dyr = dy.data.data() + static_cast<size_t>(r) * x.cols;
                            float*       dxr = dx.data.data() + static_cast<size_t>(r) * x.cols;
                            double dot = 0.0;
                            for (int c = 0; c < x.cols; ++c) dot += static_cast<double>(dyr[c]) * yr[c];
                            for (int c = 0; c < x.cols; ++c) dxr[c] = yr[c] * (dyr[c] - static_cast<float>(dot));
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::CONCAT: {
                    const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                    std::vector<std::pair<std::string, const Tensor2D*>> ins;
                    ins.push_back({node.in0, &sv.in0});
                    if (!node.in1.empty()) ins.push_back({node.in1, &sv.in1});
                    if (!node.in2.empty()) ins.push_back({node.in2, &sv.in2});
                    if (axis0) {
                        size_t off = 0;
                        for (const auto& [sname, tin] : ins) {
                            Tensor2D dg{tin->cols, tin->rows,
                                        std::vector<float>(dy.data.begin() + static_cast<std::ptrdiff_t>(off),
                                                           dy.data.begin() + static_cast<std::ptrdiff_t>(off + tin->data.size()))};
                            off += tin->data.size();
                            accum_slot_grad(sname, dg);
                        }
                    } else {
                        int coff = 0;
                        for (const auto& [sname, tin] : ins) {
                            Tensor2D dg{tin->cols, tin->rows, std::vector<float>(tin->data.size(), 0.0f)};
                            for (int r = 0; r < tin->rows; ++r) {
                                std::copy_n(dy.data.data() + static_cast<size_t>(r) * dy.cols + coff,
                                            tin->cols, dg.data.data() + static_cast<size_t>(r) * tin->cols);
                            }
                            coff += tin->cols;
                            accum_slot_grad(sname, dg);
                        }
                    }
                    break;
                }
                case OpType::SLICE: {
                    const int off = node.attr.slice_offset;
                    const int len = node.attr.slice_len;
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    for (int r = 0; r < x.rows; ++r) {
                        std::copy_n(dy.data.data() + static_cast<size_t>(r) * len, len,
                                    dx.data.data() + static_cast<size_t>(r) * x.cols + off);
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::REPEAT: {
                    const int rep    = node.attr.repeats;
                    const int rdim   = node.attr.reshape_dim;
                    const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                    if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != x.cols)) {
                        Tensor2D dx{x.cols, x.rows, dy.data};
                        accum_slot_grad(node.in0, dx);
                        break;
                    }
                    const int k = std::max(1, rep);
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    if (axis0) {
                        for (int t = 0; t < k; ++t) {
                            const float* src = dy.data.data() + static_cast<size_t>(t) * x.data.size();
                            for (size_t j = 0; j < x.data.size(); ++j) dx.data[j] += src[j];
                        }
                    } else if (rdim > 0 && k > 1 && (x.cols % rdim) == 0) {
                        const int n_blk = x.cols / rdim;
                        const int out_c = x.cols * k;
                        for (int r = 0; r < x.rows; ++r) {
                            const float* dyr = dy.data.data() + static_cast<size_t>(r) * out_c;
                            float*       dxr = dx.data.data() + static_cast<size_t>(r) * x.cols;
                            for (int b = 0; b < n_blk; ++b) {
                                for (int t = 0; t < k; ++t) {
                                    const float* src = dyr + (b * k + t) * rdim;
                                    float*       dst = dxr + b * rdim;
                                    for (int j = 0; j < rdim; ++j) dst[j] += src[j];
                                }
                            }
                        }
                    } else {
                        const int out_c = x.cols * k;
                        for (int r = 0; r < x.rows; ++r) {
                            const float* dyr = dy.data.data() + static_cast<size_t>(r) * out_c;
                            float*       dxr = dx.data.data() + static_cast<size_t>(r) * x.cols;
                            for (int t = 0; t < k; ++t) {
                                const float* src = dyr + t * x.cols;
                                for (int c = 0; c < x.cols; ++c) dxr[c] += src[c];
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::TRANSPOSE: {
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
                    if (node.attr.groups > 1 && x.cols >= node.attr.groups && (x.cols % node.attr.groups) == 0) {
                        const int g = node.attr.groups;
                        const int k = x.cols / g;
                        for (int r = 0; r < x.rows; ++r) {
                            const float* src = dy.data.data() + static_cast<size_t>(r) * x.cols;
                            float*       dst = dx.data.data() + static_cast<size_t>(r) * x.cols;
                            for (int ig = 0; ig < g; ++ig) {
                                for (int ik = 0; ik < k; ++ik) {
                                    dst[static_cast<size_t>(ig) * k + ik] = src[static_cast<size_t>(ik) * g + ig];
                                }
                            }
                        }
                    } else {
                        for (int r = 0; r < x.rows; ++r) {
                            for (int c = 0; c < x.cols; ++c) {
                                dx.data[static_cast<size_t>(r) * x.cols + c] = dy.data[static_cast<size_t>(c) * x.rows + r];
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::SPATIAL_2D: {
                    int N = 1, H_in = 1, W_in = 1;
                    resolve_spatial_dims(x.rows, node.attr.in_h, node.attr.in_w, N, H_in, W_in);
                    const int C = x.cols;
                    Tensor2D dx{C, x.rows, std::vector<float>(x.data.size(), 0.0f)};

                    if (node.attr.spatial_mode == 2) {
                        const int sf    = std::max(1, node.attr.scale_factor);
                        const int H_out = H_in * sf;
                        const int W_out = W_in * sf;
                        for (int n = 0; n < N; ++n) {
                            for (int oh = 0; oh < H_out; ++oh) {
                                const int ih = oh / sf;
                                for (int ow = 0; ow < W_out; ++ow) {
                                    const int iw = ow / sf;
                                    const float* dyr = dy.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C;
                                    float*       dxr = dx.data.data() + (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C;
                                    for (int ch = 0; ch < C; ++ch) dxr[ch] += dyr[ch];
                                }
                            }
                        }
                    } else {
                        const int kh    = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
                        const int kw    = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
                        const int st    = std::max(1, node.attr.stride);
                        const int pad   = std::max(0, node.attr.padding);
                        const int H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
                        const int W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
                        const bool is_max = (node.attr.spatial_mode == 1);

                        for (int n = 0; n < N; ++n) {
                            for (int oh = 0; oh < H_out; ++oh) {
                                for (int ow = 0; ow < W_out; ++ow) {
                                    const float* dyr = dy.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C;
                                    if (is_max) {
                                        for (int ch = 0; ch < C; ++ch) {
                                            float best_v = -1e38f;
                                            int best_ih = -1, best_iw = -1;
                                            for (int ky = 0; ky < kh; ++ky) {
                                                const int ih = oh * st - pad + ky;
                                                if (ih < 0 || ih >= H_in) continue;
                                                for (int kx = 0; kx < kw; ++kx) {
                                                    const int iw = ow * st - pad + kx;
                                                    if (iw < 0 || iw >= W_in) continue;
                                                    const float v = x.data[(static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C + ch];
                                                    if (best_ih < 0 || v > best_v) {
                                                        best_v  = v;
                                                        best_ih = ih;
                                                        best_iw = iw;
                                                    }
                                                }
                                            }
                                            if (best_ih >= 0) {
                                                dx.data[(static_cast<size_t>(n) * H_in * W_in + best_ih * W_in + best_iw) * C + ch] += dyr[ch];
                                            }
                                        }
                                    } else {
                                        int cnt = 0;
                                        for (int ky = 0; ky < kh; ++ky) {
                                            const int ih = oh * st - pad + ky;
                                            if (ih < 0 || ih >= H_in) continue;
                                            for (int kx = 0; kx < kw; ++kx) {
                                                const int iw = ow * st - pad + kx;
                                                if (iw >= 0 && iw < W_in) ++cnt;
                                            }
                                        }
                                        if (cnt > 0) {
                                            const float inv_cnt = 1.0f / static_cast<float>(cnt);
                                            for (int ky = 0; ky < kh; ++ky) {
                                                const int ih = oh * st - pad + ky;
                                                if (ih < 0 || ih >= H_in) continue;
                                                for (int kx = 0; kx < kw; ++kx) {
                                                    const int iw = ow * st - pad + kx;
                                                    if (iw < 0 || iw >= W_in) continue;
                                                    float* dxr = dx.data.data() + (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C;
                                                    for (int ch = 0; ch < C; ++ch) dxr[ch] += dyr[ch] * inv_cnt;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::CONV1D: {
                    const Tensor2D* w = find_weight(node.weight);
                    if (!w) {
                        std::fprintf(stderr, "[llmoo/cpu] Backward error: missing weight '%s' for CONV1D #%d\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    int w_cin = x.cols, K = 1, cout_c = w->rows;
                    if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end() && it->second.size() == 3) {
                        w_cin  = static_cast<int>(it->second[0]);
                        K      = static_cast<int>(it->second[1]);
                        cout_c = static_cast<int>(it->second[2]);
                    } else if (w->cols > 0 && w_cin > 0 && (w->cols % w_cin) == 0) {
                        K = w->cols / w_cin;
                    }
                    const int stride = std::max(1, node.attr.stride);
                    const int pad    = std::max(0, node.attr.padding);
                    const int dil    = std::max(1, node.attr.dilation);
                    const int groups = std::max(1, node.attr.groups);
                    const int eff_k  = (K - 1) * dil + 1;
                    const int l_out  = std::max(1, (x.rows + 2 * pad - eff_k) / stride + 1);
                    const int cin_g  = std::max(1, x.cols / groups);
                    const int cout_g = std::max(1, cout_c / groups);
                    const int c_lim  = std::min(w_cin, cin_g);

                    std::vector<float>* gw = get_wgrad(node.weight, w->data.size());
                    std::vector<float>* gb = (!node.bias.empty()) ? get_wgrad(node.bias, static_cast<size_t>(cout_c)) : nullptr;
                    Tensor2D dx{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};

                    for (int t = 0; t < l_out; ++t) {
                        const float* dyr = dy.data.data() + static_cast<size_t>(t) * cout_c;
                        for (int oc = 0; oc < cout_c; ++oc) {
                            const float gval = dyr[oc];
                            if (gb) (*gb)[static_cast<size_t>(oc)] += gval;
                            const int g = std::min(groups - 1, oc / cout_g);
                            const size_t w_oc = static_cast<size_t>(oc) * static_cast<size_t>(K * w_cin);
                            for (int ki = 0; ki < K; ++ki) {
                                const int tin = t * stride - pad + ki * dil;
                                if (tin < 0 || tin >= x.rows) continue;
                                const float* xrow = x.data.data()  + static_cast<size_t>(tin) * x.cols + g * cin_g;
                                float*       dxr  = dx.data.data() + static_cast<size_t>(tin) * x.cols + g * cin_g;
                                const size_t woff = w_oc + static_cast<size_t>(ki) * w_cin;
                                const float* wk   = w->data.data() + woff;
                                float*       gwk  = gw ? (gw->data() + woff) : nullptr;
                                for (int ci = 0; ci < c_lim; ++ci) {
                                    dxr[ci] += gval * wk[ci];
                                    if (gwk) gwk[ci] += gval * xrow[ci];
                                }
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::CONV2D: {
                    const Tensor2D* w = find_weight(node.weight);
                    if (!w) {
                        std::fprintf(stderr, "[llmoo/cpu] Backward error: missing weight '%s' for CONV2D #%d\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    int N = 1, H_in = 1, W_in = 1;
                    resolve_spatial_dims(x.rows, node.attr.in_h, node.attr.in_w, N, H_in, W_in);
                    const int C_in   = x.cols;
                    const int groups = std::max(1, node.attr.groups);
                    const int cin_g  = std::max(1, C_in / groups);
                    int w_cin = cin_g, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = w->rows;
                    if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end()) {
                        const auto& d = it->second;
                        if (d.size() == 4) {
                            w_cin = static_cast<int>(d[0]);
                            if (KH <= 0) KH = static_cast<int>(d[1]);
                            if (KW <= 0) KW = static_cast<int>(d[2]);
                            C_out = static_cast<int>(d[3]);
                        } else if (d.size() == 3) {
                            w_cin = static_cast<int>(d[0]);
                            C_out = static_cast<int>(d[2]);
                            const int kk = static_cast<int>(d[1]);
                            if (KH <= 0 && KW <= 0) {
                                KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                                 : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                                KW = std::max(1, kk / KH);
                            } else if (KH <= 0) KH = std::max(1, kk / KW);
                            else if (KW <= 0) KW = std::max(1, kk / KH);
                        } else if (d.size() == 2) {
                            C_out = static_cast<int>(d[1]);
                            const int kk = std::max(1, static_cast<int>(d[0]) / std::max(1, cin_g));
                            if (KH <= 0 && KW <= 0) {
                                KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                                 : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                                KW = std::max(1, kk / KH);
                            } else if (KH <= 0) KH = std::max(1, kk / KW);
                            else if (KW <= 0) KW = std::max(1, kk / KH);
                        }
                    }
                    if (KH <= 0) KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
                    if (KW <= 0) KW = (node.attr.kernel_size > 0) ? node.attr.kernel_size : KH;

                    const int st     = std::max(1, node.attr.stride);
                    const int pad    = std::max(0, node.attr.padding);
                    const int dil    = std::max(1, node.attr.dilation);
                    const int H_out  = std::max(1, (H_in + 2 * pad - ((KH - 1) * dil + 1)) / st + 1);
                    const int W_out  = std::max(1, (W_in + 2 * pad - ((KW - 1) * dil + 1)) / st + 1);
                    const int cout_g = std::max(1, C_out / groups);
                    const int c_lim  = std::min(w_cin, cin_g);

                    std::vector<float>* gw = get_wgrad(node.weight, w->data.size());
                    std::vector<float>* gb = (!node.bias.empty()) ? get_wgrad(node.bias, static_cast<size_t>(C_out)) : nullptr;
                    Tensor2D dx{C_in, x.rows, std::vector<float>(x.data.size(), 0.0f)};

                    for (int n = 0; n < N; ++n) {
                        for (int oh = 0; oh < H_out; ++oh) {
                            for (int ow = 0; ow < W_out; ++ow) {
                                const float* dyr = dy.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C_out;
                                for (int oc = 0; oc < C_out; ++oc) {
                                    const float gval = dyr[oc];
                                    if (gb) (*gb)[static_cast<size_t>(oc)] += gval;
                                    const int g = std::min(groups - 1, oc / cout_g);
                                    const size_t w_oc = static_cast<size_t>(oc) * KH * KW * w_cin;
                                    for (int kh = 0; kh < KH; ++kh) {
                                        const int ih = oh * st - pad + kh * dil;
                                        if (ih < 0 || ih >= H_in) continue;
                                        for (int kw = 0; kw < KW; ++kw) {
                                            const int iw = ow * st - pad + kw * dil;
                                            if (iw < 0 || iw >= W_in) continue;
                                            const size_t xoff = (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C_in + g * cin_g;
                                            const size_t woff = w_oc + (static_cast<size_t>(kh) * KW + kw) * w_cin;
                                            const float* xrow = x.data.data()  + xoff;
                                            float*       dxr  = dx.data.data() + xoff;
                                            const float* wk   = w->data.data() + woff;
                                            float*       gwk  = gw ? (gw->data() + woff) : nullptr;
                                            for (int ci = 0; ci < c_lim; ++ci) {
                                                dxr[ci] += gval * wk[ci];
                                                if (gwk) gwk[ci] += gval * xrow[ci];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size())
                                                ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                    const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                                 : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg_.get_int("head_dim", 64));
                    const int nh = dy.cols / std::max(1, hd);
                    const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
                    const int half = rope_dims / 2;
                    const float rbase = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg_.get_float("rope_base", 10000.0f);
                    const Tensor2D* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

                    Tensor2D dx = dy;
                    if (node.attr.rope_2d && rope_dims >= 4) {
                        int N_unused = 1, H = 1, W = 1;
                        resolve_spatial_dims(dy.rows, node.attr.in_h, node.attr.in_w, N_unused, H, W);
                        const int hw        = std::max(1, H * W);
                        const int quarter   = rope_dims / 4;
                        const int axis_dims = quarter * 2;
                        for (int t = 0; t < dy.rows; ++t) {
                            const int pos_f = t % hw;
                            const float py  = static_cast<float>(pos_f / W);
                            const float px  = static_cast<float>(pos_f % W);
                            for (int h = 0; h < nh; ++h) {
                                const float* dyr = dy.data.data() + static_cast<size_t>(t) * dy.cols + static_cast<size_t>(h) * hd;
                                float*       dxr = dx.data.data() + static_cast<size_t>(t) * dy.cols + static_cast<size_t>(h) * hd;
                                for (int j = 0; j < quarter; ++j) {
                                    double freq = std::pow(static_cast<double>(rbase), -2.0 * j / axis_dims);
                                    if (freqs && static_cast<size_t>(j) < freqs->data.size() && freqs->data[static_cast<size_t>(j)] != 0.0f) {
                                        freq /= static_cast<double>(freqs->data[static_cast<size_t>(j)]);
                                    }
                                    const float cy = static_cast<float>(std::cos(static_cast<double>(py) * freq));
                                    const float sy = static_cast<float>(std::sin(static_cast<double>(py) * freq));
                                    const float cx = static_cast<float>(std::cos(static_cast<double>(px) * freq));
                                    const float sx = static_cast<float>(std::sin(static_cast<double>(px) * freq));
                                    if (node.attr.rope_interleaved) {
                                        float y0 = dyr[2 * j], y1 = dyr[2 * j + 1];
                                        dxr[2 * j]     =  y0 * cy + y1 * sy;
                                        dxr[2 * j + 1] = -y0 * sy + y1 * cy;
                                        float x0 = dyr[axis_dims + 2 * j], x1 = dyr[axis_dims + 2 * j + 1];
                                        dxr[axis_dims + 2 * j]     =  x0 * cx + x1 * sx;
                                        dxr[axis_dims + 2 * j + 1] = -x0 * sx + x1 * cx;
                                    } else {
                                        float y0 = dyr[j], y1 = dyr[j + quarter];
                                        dxr[j]           =  y0 * cy + y1 * sy;
                                        dxr[j + quarter] = -y0 * sy + y1 * cy;
                                        float x0 = dyr[axis_dims + j], x1 = dyr[axis_dims + j + quarter];
                                        dxr[axis_dims + j]           =  x0 * cx + x1 * sx;
                                        dxr[axis_dims + j + quarter] = -x0 * sx + x1 * cx;
                                    }
                                }
                            }
                        }
                    } else {
                        for (int t = 0; t < dy.rows; ++t) {
                            const float pos = static_cast<float>(t);
                            for (int h = 0; h < nh; ++h) {
                                const float* dyr = dy.data.data() + static_cast<size_t>(t) * dy.cols + static_cast<size_t>(h) * hd;
                                float*       dxr = dx.data.data() + static_cast<size_t>(t) * dy.cols + static_cast<size_t>(h) * hd;
                                for (int j = 0; j < half; ++j) {
                                    double freq = std::pow(static_cast<double>(rbase), -2.0 * j / rope_dims);
                                    if (freqs && static_cast<size_t>(j) < freqs->data.size() && freqs->data[static_cast<size_t>(j)] != 0.0f) {
                                        freq /= static_cast<double>(freqs->data[static_cast<size_t>(j)]);
                                    }
                                    const double ang = static_cast<double>(pos) * freq;
                                    const float cs   = static_cast<float>(std::cos(ang));
                                    const float sn   = static_cast<float>(std::sin(ang));
                                    if (node.attr.rope_interleaved) {
                                        float y0 = dyr[2 * j], y1 = dyr[2 * j + 1];
                                        dxr[2 * j]     =  y0 * cs + y1 * sn;
                                        dxr[2 * j + 1] = -y0 * sn + y1 * cs;
                                    } else {
                                        float y0 = dyr[j], y1 = dyr[j + half];
                                        dxr[j]        =  y0 * cs + y1 * sn;
                                        dxr[j + half] = -y0 * sn + y1 * cs;
                                    }
                                }
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dx);
                    break;
                }
                case OpType::CACHE_APPEND:
                case OpType::CACHE_RING:
                case OpType::CACHE_SET: {
                    accum_slot_grad(node.in0, dy);
                    break;
                }
                case OpType::GQA_ATTENTION:
                case OpType::BIDIR_ATTENTION:
                case OpType::CROSS_ATTENTION: {
                    const Tensor2D& q = sv.in0;
                    const Tensor2D& k = sv.in1;
                    const Tensor2D& v = sv.in2;
                    const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size())
                                                ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                    const int nh = (node.attr.n_head > 0) ? node.attr.n_head
                                 : ((sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg_.get_int("n_head", 1)));
                    const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim
                                 : ((sh && sh->head_dim > 0) ? sh->head_dim : std::max(1, q.cols / nh));
                    const int nkv = (node.op == OpType::BIDIR_ATTENTION)
                                        ? std::max(1, k.cols / hd)
                                        : ((node.attr.n_head_kv > 0) ? node.attr.n_head_kv
                                                                     : ((sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, k.cols / hd)));
                    const int grp = std::max(1, nh / nkv);
                    const float sc = (node.attr.scale > 0.0f) ? node.attr.scale
                                   : ((sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd))));
                    const bool causal = (node.op == OpType::GQA_ATTENTION);
                    const int rlen = causal ? ((node.attr.ring_len > 0) ? node.attr.ring_len
                                                                        : ((sh && sh->ring_len > 0) ? sh->ring_len : 0))
                                            : 0;
                    const float cap = (sh && sh->softcap > 0.0f) ? sh->softcap : node.attr.softcap;

                    Tensor2D dq{q.cols, q.rows, std::vector<float>(q.data.size(), 0.0f)};
                    Tensor2D dk{k.cols, k.rows, std::vector<float>(k.data.size(), 0.0f)};
                    Tensor2D dv{v.cols, v.rows, std::vector<float>(v.data.size(), 0.0f)};

                    std::vector<float> probs(static_cast<size_t>(std::max(1, k.rows)));
                    std::vector<float> ds_draw(static_cast<size_t>(std::max(1, k.rows)));
                    std::vector<float> dp_vec(static_cast<size_t>(std::max(1, k.rows)));

                    for (int t = 0; t < q.rows; ++t) {
                        const int k_end = causal ? std::min(k.rows, t + 1) : k.rows;
                        const int k_st  = (rlen > 0 && k_end > rlen) ? (k_end - rlen) : 0;
                        const int k_cnt = std::max(0, k_end - k_st);
                        if (k_cnt <= 0) continue;

                        for (int h = 0; h < nh; ++h) {
                            const int kvh   = h / grp;
                            const float* qr = q.data.data()  + static_cast<size_t>(t) * q.cols + static_cast<size_t>(h) * hd;
                            const float* dr = dy.data.data() + static_cast<size_t>(t) * dy.cols + static_cast<size_t>(h) * hd;
                            float* dqr      = dq.data.data() + static_cast<size_t>(t) * dq.cols + static_cast<size_t>(h) * hd;

                            float max_s = -1e38f;
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const int j = k_st + ji;
                                const float* kr = k.data.data() + static_cast<size_t>(j) * k.cols + static_cast<size_t>(kvh) * hd;
                                float dot = 0.0f;
                                for (int d = 0; d < hd; ++d) dot += qr[d] * kr[d];
                                float s = dot * sc;
                                float dsc = 1.0f;
                                if (cap > 0.0f) {
                                    const float th = std::tanh(std::clamp(s / cap, -15.0f, 15.0f));
                                    s   = cap * th;
                                    dsc = 1.0f - th * th;
                                }
                                probs[static_cast<size_t>(ji)]   = s;
                                ds_draw[static_cast<size_t>(ji)] = dsc;
                                if (s > max_s) max_s = s;
                            }
                            double sum_e = 0.0;
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                probs[static_cast<size_t>(ji)] = std::exp(probs[static_cast<size_t>(ji)] - max_s);
                                sum_e += static_cast<double>(probs[static_cast<size_t>(ji)]);
                            }
                            const float inv_e = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
                            double D_i = 0.0;
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const float p = probs[static_cast<size_t>(ji)] * inv_e;
                                probs[static_cast<size_t>(ji)] = p;
                                const int j = k_st + ji;
                                const float* vr = v.data.data()  + static_cast<size_t>(j) * v.cols + static_cast<size_t>(kvh) * hd;
                                float* dvr      = dv.data.data() + static_cast<size_t>(j) * dv.cols + static_cast<size_t>(kvh) * hd;
                                float dp = 0.0f;
                                for (int d = 0; d < hd; ++d) {
                                    dp     += dr[d] * vr[d];
                                    dvr[d] += p * dr[d];
                                }
                                dp_vec[static_cast<size_t>(ji)] = dp;
                                D_i += static_cast<double>(p) * dp;
                            }
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const int j = k_st + ji;
                                const float ds = probs[static_cast<size_t>(ji)] *
                                                 (dp_vec[static_cast<size_t>(ji)] - static_cast<float>(D_i)) *
                                                 ds_draw[static_cast<size_t>(ji)] * sc;
                                const float* kr = k.data.data()  + static_cast<size_t>(j) * k.cols + static_cast<size_t>(kvh) * hd;
                                float* dkr      = dk.data.data() + static_cast<size_t>(j) * dk.cols + static_cast<size_t>(kvh) * hd;
                                for (int d = 0; d < hd; ++d) {
                                    dqr[d] += ds * kr[d];
                                    dkr[d] += ds * qr[d];
                                }
                            }
                        }
                    }
                    accum_slot_grad(node.in0, dq);
                    accum_slot_grad(node.in1, dk);
                    accum_slot_grad(node.in2, dv);
                    break;
                }
                default: {
                    std::fprintf(stderr,
                                 "[llmoo/cpu] Backward error: operator '%s' (op #%d) is non-differentiable or unsupported in autograd\n",
                                 op_type_name(node.op), i);
                    return false;
                }
            }
        }

        // Global L2 gradient norm clipping
        float grad_scale = 1.0f;
        if (max_grad_norm > 0.0f && !grads.empty()) {
            double total_sq = 0.0;
            for (const auto& [pname, g] : grads) {
                if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
                for (float v : g) total_sq += static_cast<double>(v) * v;
            }
            const double norm = std::sqrt(total_sq);
            if (norm > static_cast<double>(max_grad_norm) && norm > 1e-12) {
                grad_scale = static_cast<float>(static_cast<double>(max_grad_norm) / norm);
            }
        }

        // Optimizer update (AdamW / SGD)
        adam_step_ += 1;
        const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step_));
        const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step_));

        for (auto& [pname, g] : grads) {
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            auto wit = weights_.find(pname);
            if (wit == weights_.end()) continue;
            auto& w = wit->second.data;
            if (train_cfg.optimizer == OptimizerType::SGD) {
                for (size_t k = 0; k < w.size(); ++k) {
                    w[k] -= train_cfg.lr * (g[k] * grad_scale + train_cfg.weight_decay * w[k]);
                }
            } else {
                auto& m = adam_m_[pname];
                auto& v = adam_v_[pname];
                if (m.size() != w.size()) m.assign(w.size(), 0.0f);
                if (v.size() != w.size()) v.assign(w.size(), 0.0f);
                for (size_t k = 0; k < w.size(); ++k) {
                    const float gk = g[k] * grad_scale;
                    w[k] *= (1.0f - train_cfg.lr * train_cfg.weight_decay);
                    m[k] = train_cfg.beta1 * m[k] + (1.0f - train_cfg.beta1) * gk;
                    v[k] = train_cfg.beta2 * v[k] + (1.0f - train_cfg.beta2) * gk * gk;
                    const float mhat = m[k] / bc1;
                    const float vhat = v[k] / bc2;
                    w[k] -= train_cfg.lr * mhat / (std::sqrt(vhat) + train_cfg.eps);
                }
            }
        }
        return true;
    }

    bool train_step(const CompiledIR&           compiled,
                    const std::vector<float>&   inputs,
                    const std::vector<int32_t>& labels,
                    int                         batch_size,
                    const TrainConfig&          train_cfg,
                    TrainMetrics&               out_metrics) override {
        ensure_f32_weights_for_training();
        const int in_dim = resolve_input_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0) return false;
        if (static_cast<int>(labels.size()) < batch_size) return false;
        if (inputs.size() < static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim)) return false;

        ExecCtx ctx;
        ctx.batch       = batch_size;
        ctx.is_training = true;
        ctx.compiled    = &compiled;
        ctx.slots["inputs"] = Tensor2D{in_dim, batch_size,
                                       std::vector<float>(inputs.begin(),
                                                          inputs.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(batch_size) * in_dim))};

        std::vector<SavedOpTensors> saved(compiled.ir.ops.size());
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto& node = compiled.ir.ops[i];
            ctx.op_idx = i;
            if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
            if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
            if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
            dispatch_op(*this, node, ctx);
            if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
        }

        auto lit = ctx.slots.find("logits");
        if (lit == ctx.slots.end()) return false;
        const auto& logits = lit->second;
        const int rows     = logits.rows;
        const int n_cls    = logits.cols;
        if (rows <= 0 || n_cls <= 0 || static_cast<int>(labels.size()) < rows) return false;

        int valid_cnt = 0;
        for (int b = 0; b < rows; ++b) {
            if (labels[static_cast<size_t>(b)] >= 0 && labels[static_cast<size_t>(b)] < n_cls) ++valid_cnt;
        }
        const float inv_scale = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

        Tensor2D d_logits{n_cls, rows, std::vector<float>(logits.data.size(), 0.0f)};
        double total_loss = 0.0;
        int    correct    = 0;

        for (int b = 0; b < rows; ++b) {
            const int tgt = labels[static_cast<size_t>(b)];
            if (tgt < 0 || tgt >= n_cls) continue;
            const float* row = logits.data.data()   + static_cast<size_t>(b) * n_cls;
            float* drow      = d_logits.data.data() + static_cast<size_t>(b) * n_cls;

            float max_v = row[0];
            int   pred  = 0;
            for (int c = 1; c < n_cls; ++c) {
                if (row[c] > max_v) { max_v = row[c]; pred = c; }
            }
            double sum_exp = 0.0;
            for (int c = 0; c < n_cls; ++c) {
                drow[c] = std::exp(row[c] - max_v);
                sum_exp += static_cast<double>(drow[c]);
            }
            if (pred == tgt) correct += 1;
            total_loss += -(static_cast<double>(row[tgt] - max_v) - std::log(std::max(sum_exp, 1e-30)));

            const float inv_exp = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
            for (int c = 0; c < n_cls; ++c) {
                const float prob = drow[c] * inv_exp;
                drow[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_scale;
            }
        }

        if (!run_backward_and_optimize(compiled, saved, std::move(d_logits), nullptr, train_cfg, 0.0f)) {
            return false;
        }

        out_metrics.total    = valid_cnt;
        out_metrics.correct  = correct;
        out_metrics.loss     = (valid_cnt > 0) ? (total_loss / static_cast<double>(valid_cnt)) : 0.0;
        out_metrics.accuracy = (valid_cnt > 0) ? (static_cast<double>(correct) / static_cast<double>(valid_cnt)) : 0.0;
        return true;
    }

    bool train_step_tokens(const CompiledIR&           compiled,
                           const std::vector<int32_t>& tokens,
                           const std::vector<int32_t>& targets,
                           const TrainConfig&          train_cfg,
                           TrainMetrics&               out_metrics,
                           float                       max_grad_norm = 0.0f) override {
        ensure_f32_weights_for_training();
        if (tokens.empty() || targets.size() != tokens.size()) return false;
        const int L = static_cast<int>(tokens.size());

        ExecCtx ctx;
        ctx.batch       = L;
        ctx.n_past      = 0;
        ctx.is_training = true;
        ctx.tokens      = &tokens;
        ctx.compiled    = &compiled;

        std::vector<SavedOpTensors> saved(compiled.ir.ops.size());
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto& node = compiled.ir.ops[i];
            ctx.op_idx = i;
            if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
            if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
            if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
            dispatch_op(*this, node, ctx);
            if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
        }

        auto lit = ctx.slots.find("logits");
        if (lit == ctx.slots.end()) return false;
        const auto& logits = lit->second;
        const int rows     = logits.rows;
        const int n_vocab  = logits.cols;
        if (rows <= 0 || n_vocab <= 0 || static_cast<int>(targets.size()) < rows) return false;

        int valid_cnt = 0;
        for (int r = 0; r < rows; ++r) {
            if (targets[static_cast<size_t>(r)] >= 0 && targets[static_cast<size_t>(r)] < n_vocab) ++valid_cnt;
        }
        const float inv_scale = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

        Tensor2D d_logits{n_vocab, rows, std::vector<float>(logits.data.size(), 0.0f)};
        double total_loss = 0.0;
        int    correct    = 0;

        for (int r = 0; r < rows; ++r) {
            const int tgt = targets[static_cast<size_t>(r)];
            if (tgt < 0 || tgt >= n_vocab) continue;
            const float* row = logits.data.data()   + static_cast<size_t>(r) * n_vocab;
            float* drow      = d_logits.data.data() + static_cast<size_t>(r) * n_vocab;

            float max_v = row[0];
            int   pred  = 0;
            for (int c = 1; c < n_vocab; ++c) {
                if (row[c] > max_v) { max_v = row[c]; pred = c; }
            }
            double sum_exp = 0.0;
            for (int c = 0; c < n_vocab; ++c) {
                drow[c] = std::exp(row[c] - max_v);
                sum_exp += static_cast<double>(drow[c]);
            }
            if (pred == tgt) correct += 1;
            total_loss += -(static_cast<double>(row[tgt] - max_v) - std::log(std::max(sum_exp, 1e-30)));

            const float inv_exp = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
            for (int c = 0; c < n_vocab; ++c) {
                const float prob = drow[c] * inv_exp;
                drow[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_scale;
            }
        }

        if (!run_backward_and_optimize(compiled, saved, std::move(d_logits), &tokens, train_cfg, max_grad_norm)) {
            return false;
        }

        out_metrics.total    = valid_cnt;
        out_metrics.correct  = correct;
        out_metrics.loss     = (valid_cnt > 0) ? (total_loss / static_cast<double>(valid_cnt)) : 0.0;
        out_metrics.accuracy = (valid_cnt > 0) ? (static_cast<double>(correct) / static_cast<double>(valid_cnt)) : 0.0;
        return true;
    }

    bool train_step_mse(const CompiledIR&         compiled,
                        const std::vector<float>& inputs,
                        const std::vector<float>& targets,
                        int                       batch_size,
                        const TrainConfig&        train_cfg,
                        TrainMetrics&             out_metrics,
                        float                     max_grad_norm = 0.0f) override {
        ensure_f32_weights_for_training();
        const int in_dim = resolve_input_dim(compiled);
        if (batch_size <= 0 || in_dim <= 0) return false;
        if (inputs.size() < static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim)) return false;

        ExecCtx ctx;
        ctx.batch       = batch_size;
        ctx.is_training = true;
        ctx.compiled    = &compiled;
        ctx.slots["inputs"] = Tensor2D{in_dim, batch_size,
                                       std::vector<float>(inputs.begin(),
                                                          inputs.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(batch_size) * in_dim))};

        std::vector<SavedOpTensors> saved(compiled.ir.ops.size());
        for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
            const auto& node = compiled.ir.ops[i];
            ctx.op_idx = i;
            if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
            if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
            if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
            dispatch_op(*this, node, ctx);
            if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
        }

        auto lit = ctx.slots.find("logits");
        if (lit == ctx.slots.end()) return false;
        const auto& pred = lit->second;
        const size_t n   = pred.data.size();
        if (n == 0 || targets.size() < n) return false;

        Tensor2D d_pred{pred.cols, pred.rows, std::vector<float>(n, 0.0f)};
        const float inv_n = 1.0f / static_cast<float>(n);
        double sum_sq = 0.0;
        for (size_t k = 0; k < n; ++k) {
            const float diff = pred.data[k] - targets[k];
            sum_sq          += static_cast<double>(diff) * diff;
            d_pred.data[k]   = 2.0f * diff * inv_n;
        }

        if (!run_backward_and_optimize(compiled, saved, std::move(d_pred), nullptr, train_cfg, max_grad_norm)) {
            return false;
        }

        out_metrics.total    = batch_size;
        out_metrics.correct  = 0;
        out_metrics.loss     = sum_sq / static_cast<double>(n);
        out_metrics.accuracy = 0.0;
        return true;
    }

    bool export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const override {
        if (weight_order_.empty()) return false;
        out_tensors.clear();
        out_tensors.reserve(weight_order_.size());
        for (const auto& name : weight_order_) {
            if (auto qit = qweights_.find(name); qit != qweights_.end()) {
                const auto& qw = qit->second;
                io::RawTensorData rt;
                rt.name       = name;
                rt.dims       = {qw.cols, qw.rows};
                rt.dtype      = qw.dtype;
                if (qw.mmap_ptr) rt.bytes.assign(qw.mmap_ptr, qw.mmap_ptr + qw.mmap_bytes);
                else             rt.bytes = qw.bytes;
                rt.mlx_affine = qw.mlx_affine;
                std::vector<float> f32;
                if (!io::decode_tensor_f32(rt, f32)) return false;
                std::vector<int64_t> dims = {qw.cols, qw.rows};
                if (auto sit = weight_shapes_.find(name); sit != weight_shapes_.end() && !sit->second.empty()) {
                    dims = sit->second;
                }
                out_tensors.push_back(io::ExportTensorF32{name, std::move(dims), std::move(f32)});
                continue;
            }
            const auto& t = weights_.at(name);
            std::vector<int64_t> dims;
            if (auto sit = weight_shapes_.find(name); sit != weight_shapes_.end() && !sit->second.empty()) {
                dims = sit->second;
            } else if (t.rows == 1) {
                dims = {t.cols};
            } else {
                dims = {t.cols, t.rows};
            }
            out_tensors.push_back(io::ExportTensorF32{name, std::move(dims), t.data});
        }
        return true;
    }

    bool save_gguf(const char* gguf_path, const ModelConfig& cfg) const override {
        std::vector<io::ExportTensorF32> tensors;
        if (!export_weights_f32(tensors)) return false;
        return io::save_model_file(gguf_path ? std::string(gguf_path) : std::string(),
                                   io::ModelFileFormat::GGUF, cfg, VocabData{}, tensors);
    }

    // 完整参考算子分发（支持 Transformer / Vision / Gemma / Qwen / Llama / DeepSeek 全图数值校验）
    const Tensor2D* find_weight(const std::string& wname) const {
        auto it = weights_.find(wname);
        if (it != weights_.end()) return &it->second;
        if (wname == "output.weight") {
            auto e = weights_.find("token_embd.weight");
            if (e != weights_.end()) return &e->second;
        }
        return nullptr;
    }

    const QuantWeight* find_qweight(const std::string& wname) const {
        auto it = qweights_.find(wname);
        if (it != qweights_.end()) return &it->second;
        if (wname == "output.weight" && weights_.find("output.weight") == weights_.end()) {
            auto e = qweights_.find("token_embd.weight");
            if (e != qweights_.end()) return &e->second;
        }
        return nullptr;
    }

    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        if (!c.tokens) return;
        const int L = static_cast<int>(c.tokens->size());
        if (const auto* qw = find_qweight(node.weight)) {
            const int D = qw->cols;
            Tensor2D& out = prepare_out_slot(c, node.out, D, L, false);
            float* op = out.mptr();
            for (int t = 0; t < L; ++t) {
                const int32_t id = std::clamp((*c.tokens)[static_cast<size_t>(t)], 0, std::max(0, qw->rows - 1));
                cpu_quant_detail::dequant_quant_row_f32(
                    qw->dtype,
                    qw->data_ptr() + static_cast<size_t>(id) * qw->row_bytes,
                    qw->mlx_affine,
                    static_cast<size_t>(id),
                    op + static_cast<size_t>(t) * static_cast<size_t>(D),
                    D);
            }
            return;
        }
        const auto* w = find_weight(node.weight);
        if (!w) return;
        const int D = w->cols;
        Tensor2D& out = prepare_out_slot(c, node.out, D, L, false);
        float* op = out.mptr();
        for (int t = 0; t < L; ++t) {
            int32_t id = std::clamp((*c.tokens)[static_cast<size_t>(t)], 0, std::max(0, w->rows - 1));
            std::copy_n(w->data.data() + static_cast<size_t>(id) * static_cast<size_t>(D),
                        D, op + static_cast<size_t>(t) * static_cast<size_t>(D));
        }
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_.get_float("rms_eps", 1e-6f);
        const int cols   = x.cols;
        const int rows   = x.rows;
        const int norm_d = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : cols);
        const int n_grp  = (norm_d > 0 && cols % norm_d == 0) ? (cols / norm_d) : 1;
        const int g_dim  = cols / n_grp;
        const bool add1  = node.attr.add_one_weight;

        const float* x_base = x.cptr();
        Tensor2D& y         = prepare_out_slot(c, node.out, cols, rows, false);
        float*       y_base = y.mptr();

        auto run_rows = [&](int64_t rb, int64_t re) {
            for (int r = static_cast<int>(rb); r < static_cast<int>(re); ++r) {
                for (int g = 0; g < n_grp; ++g) {
                    const float* xr = x_base + static_cast<size_t>(r) * cols + static_cast<size_t>(g) * g_dim;
                    float* yr       = y_base + static_cast<size_t>(r) * cols + static_cast<size_t>(g) * g_dim;
                    const float ss  = cpu_quant_detail::dot_f32(xr, xr, g_dim);
                    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(g_dim) + eps);
                    int k = 0;
                    if (w) {
                        const float* wp = w->data.data();
#if defined(__AVX2__) && defined(__FMA__)
                        const __m256 vinv = _mm256_set1_ps(inv);
                        if (add1) {
                            const __m256 vone = _mm256_set1_ps(1.0f);
                            for (; k + 7 < g_dim; k += 8) {
                                const __m256 xv = _mm256_mul_ps(_mm256_loadu_ps(xr + k), vinv);
                                const __m256 wv = _mm256_add_ps(vone, _mm256_loadu_ps(wp + k));
                                _mm256_storeu_ps(yr + k, _mm256_mul_ps(xv, wv));
                            }
                        } else {
                            for (; k + 7 < g_dim; k += 8) {
                                const __m256 xv = _mm256_mul_ps(_mm256_loadu_ps(xr + k), vinv);
                                _mm256_storeu_ps(yr + k, _mm256_mul_ps(xv, _mm256_loadu_ps(wp + k)));
                            }
                        }
#elif defined(__ARM_NEON)
                        const float32x4_t vinv = vdupq_n_f32(inv);
                        if (add1) {
                            const float32x4_t vone = vdupq_n_f32(1.0f);
                            for (; k + 3 < g_dim; k += 4) {
                                vst1q_f32(yr + k, vmulq_f32(vmulq_f32(vld1q_f32(xr + k), vinv), vaddq_f32(vone, vld1q_f32(wp + k))));
                            }
                        } else {
                            for (; k + 3 < g_dim; k += 4) {
                                vst1q_f32(yr + k, vmulq_f32(vmulq_f32(vld1q_f32(xr + k), vinv), vld1q_f32(wp + k)));
                            }
                        }
#endif
                        if (add1) {
                            for (; k < g_dim; ++k) yr[k] = xr[k] * inv * (1.0f + wp[k]);
                        } else {
                            for (; k < g_dim; ++k) yr[k] = xr[k] * inv * wp[k];
                        }
                    } else {
#if defined(__AVX2__) && defined(__FMA__)
                        const __m256 vinv = _mm256_set1_ps(inv);
                        for (; k + 7 < g_dim; k += 8) _mm256_storeu_ps(yr + k, _mm256_mul_ps(_mm256_loadu_ps(xr + k), vinv));
#elif defined(__ARM_NEON)
                        const float32x4_t vinv = vdupq_n_f32(inv);
                        for (; k + 3 < g_dim; k += 4) vst1q_f32(yr + k, vmulq_f32(vld1q_f32(xr + k), vinv));
#endif
                        for (; k < g_dim; ++k) yr[k] = xr[k] * inv;
                    }
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && rows >= 16 && static_cast<int64_t>(rows) * cols >= 65536) {
            const int64_t grain = std::max<int64_t>(4, rows / std::max(1, pool.num_threads() * 2));
            pool.parallel_for(0, rows, grain, run_rows);
        } else {
            run_rows(0, rows);
        }
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int cols = x.cols;
        const int rows = x.rows;
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                     : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg_.get_int("head_dim", 64));
        const int nh = cols / std::max(1, hd);
        const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const int half = rope_dims / 2;
        const float rbase = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg_.get_float("rope_base", 10000.0f);
        const Tensor2D* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

        const float* x_base = x.cptr();
        Tensor2D& y = prepare_out_slot(c, node.out, cols, rows, false);
        float* y_base = y.mptr();
        if (y_base != x_base && (rope_dims < hd || node.attr.rope_2d || node.attr.rope_3d)) {
            std::memcpy(y_base, x_base, static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float));
        }

        if (node.attr.rope_3d && rope_dims >= 6) {
            const int B = std::max(1, c.num_batches);
            const int L_per_b = (B > 1 && (rows % B) == 0) ? (rows / B) : rows;
            if (node.attr.rope_dim_t < 0 && cols >= 6 && (cols & 1) == 0) {
                // Exact Lightricks LTX-Video inner-dim centered 3D RoPE:
                //   n_freqs = inner_dim // 6, pad_pairs = (inner_dim % 6) // 2 prepended with (cos=1, sin=0),
                //   indices[k] = theta^(k / (n_freqs - 1)) * (pi / 2),
                //   s[a] = 2 * (coord[a] * scale[a]) - 1, pair = pad_pairs + 3*k + a.
                int T = (node.attr.in_t > 0) ? node.attr.in_t : std::max(1, cfg_.get_int("grid_t", 1));
                if (T > L_per_b) T = 1;
                const int hw_len = std::max(1, L_per_b / std::max(1, T));
                int H = (node.attr.in_h > 0) ? node.attr.in_h : cfg_.get_int("grid_h", 0);
                int W = (node.attr.in_w > 0) ? node.attr.in_w : cfg_.get_int("grid_w", 0);
                if (H <= 0 && W <= 0) {
                    H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw_len)))));
                    W = std::max(1, hw_len / H);
                } else if (H <= 0) {
                    H = std::max(1, hw_len / std::max(1, W));
                } else if (W <= 0) {
                    W = std::max(1, hw_len / std::max(1, H));
                }
                const int total_pairs = cols / 2;
                const int n_freqs     = cols / 6;
                const int pad_pairs   = total_pairs - 3 * n_freqs;
                const int thw         = std::max(1, T * H * W);
                const int hw_g        = std::max(1, H * W);
                const float st_sc     = (node.attr.rope_scale_t > 0.0f) ? node.attr.rope_scale_t : 1.0f;
                const float sh_sc     = (node.attr.rope_scale_h > 0.0f) ? node.attr.rope_scale_h : 1.0f;
                const float sw_sc     = (node.attr.rope_scale_w > 0.0f) ? node.attr.rope_scale_w : 1.0f;

                const Rope3dCacheKey r3k{L_per_b, T, H, W, -cols, -1, -1, rbase, st_sc, sh_sc, sw_sc, freqs};
                auto rit3 = rope3d_cache_.find(r3k);
                if (rit3 == rope3d_cache_.end()) {
                    if (rope3d_cache_.size() >= 16u) rope3d_cache_.clear();
                    RopeCacheEntry entry;
                    entry.cos_tab.assign(static_cast<size_t>(L_per_b) * static_cast<size_t>(total_pairs), 1.0f);
                    entry.sin_tab.assign(static_cast<size_t>(L_per_b) * static_cast<size_t>(total_pairs), 0.0f);
                    std::vector<double> indices(static_cast<size_t>(n_freqs));
                    constexpr double kHalfPi = 1.57079632679489661923;
                    for (int k = 0; k < n_freqs; ++k) {
                        const double frac = (n_freqs > 1) ? (static_cast<double>(k) / static_cast<double>(n_freqs - 1)) : 0.0;
                        indices[static_cast<size_t>(k)] = std::pow(static_cast<double>(rbase), frac) * kHalfPi;
                    }
                    for (int i = 0; i < L_per_b; ++i) {
                        const int pf  = i % thw;
                        const int it  = pf / hw_g;
                        const int rem = pf % hw_g;
                        const int ih  = rem / W;
                        const int iw  = rem % W;
                        const double s_coord[3] = {
                            2.0 * (static_cast<double>(it) * static_cast<double>(st_sc)) - 1.0,
                            2.0 * (static_cast<double>(ih) * static_cast<double>(sh_sc)) - 1.0,
                            2.0 * (static_cast<double>(iw) * static_cast<double>(sw_sc)) - 1.0,
                        };
                        float* ct = entry.cos_tab.data() + static_cast<size_t>(i) * static_cast<size_t>(total_pairs);
                        float* st = entry.sin_tab.data() + static_cast<size_t>(i) * static_cast<size_t>(total_pairs);
                        for (int k = 0; k < n_freqs; ++k) {
                            const double freq = indices[static_cast<size_t>(k)];
                            for (int a = 0; a < 3; ++a) {
                                const int p = pad_pairs + 3 * k + a;
                                const double ang = freq * s_coord[a];
                                ct[p] = static_cast<float>(std::cos(ang));
                                st[p] = static_cast<float>(std::sin(ang));
                            }
                        }
                    }
                    rit3 = rope3d_cache_.emplace(r3k, std::move(entry)).first;
                }
                const float* cs_tab = rit3->second.cos_tab.data();
                const float* sn_tab = rit3->second.sin_tab.data();
                auto run_rows_inner = [&](int64_t rb, int64_t re) {
                    for (int t = static_cast<int>(rb); t < static_cast<int>(re); ++t) {
                        const int li = t % L_per_b;
                        const float* ct = cs_tab + static_cast<size_t>(li) * static_cast<size_t>(total_pairs);
                        const float* st = sn_tab + static_cast<size_t>(li) * static_cast<size_t>(total_pairs);
                        const float* xr = x_base + static_cast<size_t>(t) * static_cast<size_t>(cols);
                        float*       yr = y_base + static_cast<size_t>(t) * static_cast<size_t>(cols);
                        for (int p = 0; p < total_pairs; ++p) {
                            const float c0 = ct[p], s0 = st[p];
                            const float x0 = xr[2 * p], x1 = xr[2 * p + 1];
                            yr[2 * p]     = x0 * c0 - x1 * s0;
                            yr[2 * p + 1] = x0 * s0 + x1 * c0;
                        }
                    }
                };
                auto& pool = CpuThreadPool::instance();
                if (pool.num_threads() > 1 && rows >= 32) {
                    const int64_t grain = std::max<int64_t>(8, rows / std::max(1, pool.num_threads() * 2));
                    pool.parallel_for(0, rows, grain, run_rows_inner);
                } else {
                    run_rows_inner(0, rows);
                }
                return;
            }
            int d_t = 0, d_h = 0, d_w = 0;
            if (node.attr.rope_dim_t > 0 || node.attr.rope_dim_h > 0 || node.attr.rope_dim_w > 0) {
                d_t = std::max(0, node.attr.rope_dim_t) & ~1;
                d_h = std::max(0, node.attr.rope_dim_h) & ~1;
                d_w = std::max(0, node.attr.rope_dim_w) & ~1;
                if (d_t + d_h + d_w > rope_dims) {
                    d_h = 2 * (rope_dims / 6);
                    d_w = 2 * (rope_dims / 6);
                    d_t = (rope_dims - d_h - d_w) & ~1;
                }
            } else {
                d_h = 2 * (rope_dims / 6);
                d_w = 2 * (rope_dims / 6);
                d_t = (rope_dims - d_h - d_w) & ~1;
            }
            int T = (node.attr.in_t > 0) ? node.attr.in_t : std::max(1, cfg_.get_int("grid_t", 1));
            if (T > L_per_b) T = 1;
            const int hw_len = std::max(1, L_per_b / std::max(1, T));
            int H = (node.attr.in_h > 0) ? node.attr.in_h : cfg_.get_int("grid_h", 0);
            int W = (node.attr.in_w > 0) ? node.attr.in_w : cfg_.get_int("grid_w", 0);
            if (H <= 0 && W <= 0) {
                H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw_len)))));
                W = std::max(1, hw_len / H);
            } else if (H <= 0) {
                H = std::max(1, hw_len / std::max(1, W));
            } else if (W <= 0) {
                W = std::max(1, hw_len / std::max(1, H));
            }
            const int ht = d_t / 2, hh = d_h / 2, hw_d = d_w / 2;
            const int total_half = ht + hh + hw_d;
            const int thw = std::max(1, T * H * W);
            const int hw_g = std::max(1, H * W);

            const float st_sc = (node.attr.rope_scale_t > 0.0f) ? node.attr.rope_scale_t : 1.0f;
            const float sh_sc = (node.attr.rope_scale_h > 0.0f) ? node.attr.rope_scale_h : 1.0f;
            const float sw_sc = (node.attr.rope_scale_w > 0.0f) ? node.attr.rope_scale_w : 1.0f;

            const Rope3dCacheKey r3k{L_per_b, T, H, W, d_t, d_h, d_w, rbase, st_sc, sh_sc, sw_sc, freqs};
            auto rit3 = rope3d_cache_.find(r3k);
            if (rit3 == rope3d_cache_.end()) {
                if (rope3d_cache_.size() >= 16u) rope3d_cache_.clear();
                RopeCacheEntry entry;
                entry.cos_tab.resize(static_cast<size_t>(L_per_b) * static_cast<size_t>(total_half));
                entry.sin_tab.resize(static_cast<size_t>(L_per_b) * static_cast<size_t>(total_half));
                auto make_inv = [&](int d_a, std::vector<double>& out_f) {
                    const int ha = d_a / 2;
                    out_f.resize(static_cast<size_t>(ha));
                    for (int j = 0; j < ha; ++j) {
                        double f = std::pow(static_cast<double>(rbase), -2.0 * j / d_a);
                        if (freqs && static_cast<size_t>(j) < freqs->data.size() && freqs->data[static_cast<size_t>(j)] != 0.0f) {
                            f /= static_cast<double>(freqs->data[static_cast<size_t>(j)]);
                        }
                        out_f[static_cast<size_t>(j)] = f;
                    }
                };
                std::vector<double> ft, fh, fw;
                make_inv(d_t, ft); make_inv(d_h, fh); make_inv(d_w, fw);
                for (int i = 0; i < L_per_b; ++i) {
                    const int pf  = i % thw;
                    const double pt = static_cast<double>(pf / hw_g) * static_cast<double>(st_sc);
                    const int rem   = pf % hw_g;
                    const double ph = static_cast<double>(rem / W) * static_cast<double>(sh_sc);
                    const double pw = static_cast<double>(rem % W) * static_cast<double>(sw_sc);
                    float* ct = entry.cos_tab.data() + static_cast<size_t>(i) * static_cast<size_t>(total_half);
                    float* st = entry.sin_tab.data() + static_cast<size_t>(i) * static_cast<size_t>(total_half);
                    for (int j = 0; j < ht; ++j)   { ct[j]            = static_cast<float>(std::cos(pt * ft[j])); st[j]            = static_cast<float>(std::sin(pt * ft[j])); }
                    for (int j = 0; j < hh; ++j)   { ct[ht + j]       = static_cast<float>(std::cos(ph * fh[j])); st[ht + j]       = static_cast<float>(std::sin(ph * fh[j])); }
                    for (int j = 0; j < hw_d; ++j) { ct[ht + hh + j]  = static_cast<float>(std::cos(pw * fw[j])); st[ht + hh + j]  = static_cast<float>(std::sin(pw * fw[j])); }
                }
                rit3 = rope3d_cache_.emplace(r3k, std::move(entry)).first;
            }
            const float* cs_tab = rit3->second.cos_tab.data();
            const float* sn_tab = rit3->second.sin_tab.data();
            const bool inter = node.attr.rope_interleaved;

            auto run_rows = [&](int64_t rb, int64_t re) {
                for (int t = static_cast<int>(rb); t < static_cast<int>(re); ++t) {
                    const int li = t % L_per_b;
                    const float* ct = cs_tab + static_cast<size_t>(li) * static_cast<size_t>(total_half);
                    const float* st = sn_tab + static_cast<size_t>(li) * static_cast<size_t>(total_half);
                    for (int h = 0; h < nh; ++h) {
                        const float* xr = x_base + static_cast<size_t>(t) * cols + static_cast<size_t>(h) * hd;
                        float*       yr = y_base + static_cast<size_t>(t) * cols + static_cast<size_t>(h) * hd;
                        auto rot_slice = [&](int off, int half_a, int tab_off) {
                            if (inter) {
                                for (int j = 0; j < half_a; ++j) {
                                    const float c0 = ct[tab_off + j], s0 = st[tab_off + j];
                                    const float x0 = xr[off + 2 * j], x1 = xr[off + 2 * j + 1];
                                    yr[off + 2 * j]     = x0 * c0 - x1 * s0;
                                    yr[off + 2 * j + 1] = x0 * s0 + x1 * c0;
                                }
                            } else {
                                for (int j = 0; j < half_a; ++j) {
                                    const float c0 = ct[tab_off + j], s0 = st[tab_off + j];
                                    const float x0 = xr[off + j], x1 = xr[off + j + half_a];
                                    yr[off + j]          = x0 * c0 - x1 * s0;
                                    yr[off + j + half_a] = x0 * s0 + x1 * c0;
                                }
                            }
                        };
                        rot_slice(0, ht, 0);
                        rot_slice(d_t, hh, ht);
                        rot_slice(d_t + d_h, hw_d, ht + hh);
                    }
                }
            };
            auto& pool = CpuThreadPool::instance();
            if (pool.num_threads() > 1 && rows >= 32) {
                const int64_t grain = std::max<int64_t>(8, rows / std::max(1, pool.num_threads() * 2));
                pool.parallel_for(0, rows, grain, run_rows);
            } else {
                run_rows(0, rows);
            }
            return;
        }

        if (node.attr.rope_2d && rope_dims >= 4) {
            int H = node.attr.in_h;
            int W = node.attr.in_w;
            if (H <= 0 && W <= 0) {
                H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
                W = std::max(1, rows / H);
            } else if (H <= 0) {
                H = std::max(1, rows / W);
            } else if (W <= 0) {
                W = std::max(1, rows / H);
            }
            const int hw        = std::max(1, H * W);
            const int quarter   = rope_dims / 4;
            const int axis_dims = quarter * 2;
            thread_local std::vector<double> tl_inv_f;
            if (static_cast<int>(tl_inv_f.size()) < quarter) tl_inv_f.resize(static_cast<size_t>(quarter));
            for (int j = 0; j < quarter; ++j) {
                double freq = std::pow(static_cast<double>(rbase), -2.0 * j / axis_dims);
                if (freqs && static_cast<size_t>(j) < freqs->data.size() && freqs->data[static_cast<size_t>(j)] != 0.0f) {
                    freq /= static_cast<double>(freqs->data[static_cast<size_t>(j)]);
                }
                tl_inv_f[static_cast<size_t>(j)] = freq;
            }
            for (int t = 0; t < rows; ++t) {
                const int pos_f = t % hw;
                const float py  = static_cast<float>(pos_f / W);
                const float px  = static_cast<float>(pos_f % W);
                for (int h = 0; h < nh; ++h) {
                    const float* xr = x_base + static_cast<size_t>(t) * cols + static_cast<size_t>(h) * hd;
                    float* yr       = y_base + static_cast<size_t>(t) * cols + static_cast<size_t>(h) * hd;
                    for (int j = 0; j < quarter; ++j) {
                        const double freq = tl_inv_f[static_cast<size_t>(j)];
                        const float cy = static_cast<float>(std::cos(static_cast<double>(py) * freq));
                        const float sy = static_cast<float>(std::sin(static_cast<double>(py) * freq));
                        const float cx = static_cast<float>(std::cos(static_cast<double>(px) * freq));
                        const float sx = static_cast<float>(std::sin(static_cast<double>(px) * freq));
                        if (node.attr.rope_interleaved) {
                            float y0 = xr[2 * j], y1 = xr[2 * j + 1];
                            yr[2 * j]     = y0 * cy - y1 * sy;
                            yr[2 * j + 1] = y0 * sy + y1 * cy;
                            float x0 = xr[axis_dims + 2 * j], x1 = xr[axis_dims + 2 * j + 1];
                            yr[axis_dims + 2 * j]     = x0 * cx - x1 * sx;
                            yr[axis_dims + 2 * j + 1] = x0 * sx + x1 * cx;
                        } else {
                            float y0 = xr[j], y1 = xr[j + quarter];
                            yr[j]           = y0 * cy - y1 * sy;
                            yr[j + quarter] = y0 * sy + y1 * cy;
                            float x0 = xr[axis_dims + j], x1 = xr[axis_dims + j + quarter];
                            yr[axis_dims + j]           = x0 * cx - x1 * sx;
                            yr[axis_dims + j + quarter] = x0 * sx + x1 * cx;
                        }
                    }
                }
            }
            return;
        }

        // Cache RoPE (cos, sin) table per (rbase, rope_dims, n_past, rows, freqs) across Q/K and layers!
        const bool can_cache_rope = !c.is_training && !c.ragged_env;
        const RopeCacheKey rkey{rbase, rope_dims, c.n_past, rows, freqs};
        const float* cached_cs = nullptr;
        const float* cached_sn = nullptr;
        if (can_cache_rope) {
            auto rit = rope_cache_.find(rkey);
            if (rit == rope_cache_.end()) {
                if (rope_cache_.size() >= 16u) rope_cache_.clear();
                RopeCacheEntry entry;
                entry.cos_tab.resize(static_cast<size_t>(rows) * static_cast<size_t>(half));
                entry.sin_tab.resize(static_cast<size_t>(rows) * static_cast<size_t>(half));
                std::vector<double> inv_freq(static_cast<size_t>(half));
                for (int i = 0; i < half; ++i) {
                    double freq = std::pow(static_cast<double>(rbase), -2.0 * i / rope_dims);
                    if (freqs && static_cast<size_t>(i) < freqs->data.size() && freqs->data[static_cast<size_t>(i)] != 0.0f) {
                        freq /= static_cast<double>(freqs->data[static_cast<size_t>(i)]);
                    }
                    inv_freq[static_cast<size_t>(i)] = freq;
                }
                for (int t = 0; t < rows; ++t) {
                    const double pos = static_cast<double>(c.n_past + t);
                    float* ct = entry.cos_tab.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
                    float* st = entry.sin_tab.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
                    for (int i = 0; i < half; ++i) {
                        const double ang = pos * inv_freq[static_cast<size_t>(i)];
                        ct[i] = static_cast<float>(std::cos(ang));
                        st[i] = static_cast<float>(std::sin(ang));
                    }
                }
                rit = rope_cache_.emplace(rkey, std::move(entry)).first;
            }
            cached_cs = rit->second.cos_tab.data();
            cached_sn = rit->second.sin_tab.data();
        }

        std::vector<double> inv_freq_fallback;
        if (!cached_cs) {
            inv_freq_fallback.resize(static_cast<size_t>(half));
            for (int i = 0; i < half; ++i) {
                double freq = std::pow(static_cast<double>(rbase), -2.0 * i / rope_dims);
                if (freqs && static_cast<size_t>(i) < freqs->data.size() && freqs->data[static_cast<size_t>(i)] != 0.0f) {
                    freq /= static_cast<double>(freqs->data[static_cast<size_t>(i)]);
                }
                inv_freq_fallback[static_cast<size_t>(i)] = freq;
            }
        }

        auto run_tokens = [&](int64_t tb, int64_t te) {
            thread_local std::vector<float> tl_cs, tl_sn;
            if (!cached_cs && static_cast<int>(tl_cs.size()) < half) {
                tl_cs.resize(static_cast<size_t>(half));
                tl_sn.resize(static_cast<size_t>(half));
            }
            for (int t = static_cast<int>(tb); t < static_cast<int>(te); ++t) {
                const float* cs = nullptr;
                const float* sn = nullptr;
                if (cached_cs) {
                    cs = cached_cs + static_cast<size_t>(t) * static_cast<size_t>(half);
                    sn = cached_sn + static_cast<size_t>(t) * static_cast<size_t>(half);
                } else {
                    const double pos = (c.ragged_env && t < static_cast<int>(c.ragged_env->pos_ids.size()))
                                           ? static_cast<double>(c.ragged_env->pos_ids[static_cast<size_t>(t)])
                                           : static_cast<double>(c.n_past + t);
                    for (int i = 0; i < half; ++i) {
                        const double ang = pos * inv_freq_fallback[static_cast<size_t>(i)];
                        tl_cs[static_cast<size_t>(i)] = static_cast<float>(std::cos(ang));
                        tl_sn[static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
                    }
                    cs = tl_cs.data();
                    sn = tl_sn.data();
                }
                for (int h = 0; h < nh; ++h) {
                    const float* xr = x_base + static_cast<size_t>(t) * cols + static_cast<size_t>(h) * hd;
                    float* yr       = y_base + static_cast<size_t>(t) * cols + static_cast<size_t>(h) * hd;
                    if (node.attr.rope_interleaved) {
                        for (int i = 0; i < half; ++i) {
                            const float x0 = xr[2 * i], x1 = xr[2 * i + 1];
                            yr[2 * i]     = x0 * cs[i] - x1 * sn[i];
                            yr[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
                        }
                    } else {
                        int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        for (; i + 7 < half; i += 8) {
                            const __m256 x0 = _mm256_loadu_ps(xr + i);
                            const __m256 x1 = _mm256_loadu_ps(xr + i + half);
                            const __m256 vc = _mm256_loadu_ps(cs + i);
                            const __m256 vs = _mm256_loadu_ps(sn + i);
                            _mm256_storeu_ps(yr + i,        _mm256_fmsub_ps(x0, vc, _mm256_mul_ps(x1, vs)));
                            _mm256_storeu_ps(yr + i + half, _mm256_fmadd_ps(x0, vs, _mm256_mul_ps(x1, vc)));
                        }
#elif defined(__ARM_NEON)
                        for (; i + 3 < half; i += 4) {
                            const float32x4_t x0 = vld1q_f32(xr + i);
                            const float32x4_t x1 = vld1q_f32(xr + i + half);
                            const float32x4_t vc = vld1q_f32(cs + i);
                            const float32x4_t vs = vld1q_f32(sn + i);
                            vst1q_f32(yr + i,        vfmsq_f32(vmulq_f32(x0, vc), x1, vs));
                            vst1q_f32(yr + i + half, vfmaq_f32(vmulq_f32(x0, vs), x1, vc));
                        }
#endif
                        for (; i < half; ++i) {
                            const float x0 = xr[i], x1 = xr[i + half];
                            yr[i]        = x0 * cs[i] - x1 * sn[i];
                            yr[i + half] = x0 * sn[i] + x1 * cs[i];
                        }
                    }
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && rows >= 16 && static_cast<int64_t>(rows) * nh * half >= 65536) {
            const int64_t grain = std::max<int64_t>(4, rows / std::max(1, pool.num_threads() * 2));
            pool.parallel_for(0, rows, grain, run_tokens);
        } else {
            run_tokens(0, rows);
        }
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        if (c.ragged_env && c.paged_pool) {
            auto* pb = c.paged_pool->find_paged_bank(node.weight);
            if (!pb) return;
            const int l  = std::clamp(node.layer_idx, 0, pb->n_layers - 1);
            const int D  = pb->feature_dim;
            const int ps = pb->page_size;
            auto& lbuf   = pb->layers[static_cast<size_t>(l)];
            for (int t = 0; t < src.rows; ++t) {
                const int b    = c.ragged_env->seq_ids[static_cast<size_t>(t)];
                const int pos  = c.ragged_env->pos_ids[static_cast<size_t>(t)];
                const int lp   = pos / ps;
                const int off  = pos % ps;
                const int phys = c.ragged_env->page_tables[static_cast<size_t>(b)][static_cast<size_t>(lp)];
                const size_t dst_row = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off);
                std::copy_n(src.cptr() + static_cast<size_t>(t) * static_cast<size_t>(D),
                            D, lbuf.data() + dst_row * static_cast<size_t>(D));
            }
            c.paged_refs[node.out] = PagedCacheSlotRef{node.weight, l, 0};
            c.slots[node.out]      = src;
            return;
        }
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int D = bank.spec.feature_dim;
        const float* sp = src.cptr();
        for (int t = 0; t < src.rows; ++t) {
            int pos = c.n_past + t;
            if (pos >= 0 && pos < bank.spec.length) {
                std::copy_n(sp + static_cast<size_t>(t) * D, D,
                            bank.layers[l].data() + static_cast<size_t>(pos) * D);
            }
        }
        const int total_len = std::min(bank.spec.length, c.n_past + src.rows);
        bank.filled[l] = total_len;
        // Zero-copy KV cache view directly into bank.layers[l] (eliminates per-layer full-history copy!)
        Tensor2D& view   = c.slots[node.out];
        view.cols        = D;
        view.rows        = total_len;
        view.ring_len    = 0;
        view.logical_len = 0;
        view.view_ptr    = bank.layers[l].data();
        view.arena_ptr   = nullptr;
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        if (c.ragged_env && c.paged_pool) {
            auto* pb = c.paged_pool->find_paged_bank(node.weight);
            if (!pb) return;
            const int l  = std::clamp(node.layer_idx, 0, pb->n_layers - 1);
            const int D  = pb->feature_dim;
            const int ps = pb->page_size;
            auto& lbuf   = pb->layers[static_cast<size_t>(l)];
            for (int t = 0; t < src.rows; ++t) {
                const int b    = c.ragged_env->seq_ids[static_cast<size_t>(t)];
                const int pos  = c.ragged_env->pos_ids[static_cast<size_t>(t)];
                const int lp   = pos / ps;
                const int off  = pos % ps;
                const int phys = c.ragged_env->page_tables[static_cast<size_t>(b)][static_cast<size_t>(lp)];
                const size_t dst_row = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(off);
                std::copy_n(src.cptr() + static_cast<size_t>(t) * static_cast<size_t>(D),
                            D, lbuf.data() + dst_row * static_cast<size_t>(D));
            }
            const int win = (pb->window > 0) ? pb->window : node.attr.ring_len;
            c.paged_refs[node.out] = PagedCacheSlotRef{node.weight, l, win};
            c.slots[node.out]      = src;
            return;
        }
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len : bank.spec.length;
        const int D = bank.spec.feature_dim;
        const float* sp = src.cptr();
        for (int t = 0; t < src.rows; ++t) {
            int pos = (c.n_past + t) % rlen;
            std::copy_n(sp + static_cast<size_t>(t) * D, D,
                        bank.layers[l].data() + static_cast<size_t>(pos) * D);
        }
        const int logical_len = c.n_past + src.rows;
        bank.filled[l] = std::min(rlen, logical_len);
        Tensor2D& view   = c.slots[node.out];
        view.cols        = D;
        view.rows        = bank.filled[l];
        view.ring_len    = rlen;
        view.logical_len = logical_len;
        view.view_ptr    = bank.layers[l].data();
        view.arena_ptr   = nullptr;
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        if (c.ragged_env && c.paged_pool) {
            auto* sb = c.paged_pool->find_slot_bank(node.weight);
            if (sb) {
                const int l      = std::clamp(node.layer_idx, 0, sb->n_layers - 1);
                const int D      = sb->feature_dim;
                const int slen   = sb->state_len;
                const int B      = static_cast<int>(c.ragged_env->cu_seqlens.size()) - 1;
                const size_t str = static_cast<size_t>(slen) * static_cast<size_t>(D);
                auto& lbuf       = sb->layers[static_cast<size_t>(l)];
                for (int b = 0; b < B; ++b) {
                    const int slot = (b < static_cast<int>(c.ragged_env->state_slots.size()))
                                         ? c.ragged_env->state_slots[static_cast<size_t>(b)] : b;
                    if (slot < 0 || slot >= sb->max_concurrent_seqs) continue;
                    const int t0 = c.ragged_env->cu_seqlens[static_cast<size_t>(b)];
                    const int t1 = c.ragged_env->cu_seqlens[static_cast<size_t>(b + 1)];
                    const int seq_len = t1 - t0;
                    if (seq_len <= 0) continue;
                    const int copy_rows = std::min(seq_len, slen);
                    const int src_start = t1 - copy_rows;
                    std::copy_n(src.data.data() + static_cast<size_t>(src_start) * static_cast<size_t>(D),
                                static_cast<size_t>(copy_rows) * static_cast<size_t>(D),
                                lbuf.data() + static_cast<size_t>(slot) * str);
                }
            }
            c.slots[node.out] = src;
            return;
        }
        auto& bank = caches_.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int D = bank.spec.feature_dim;
        const int rows = std::min(src.rows, bank.spec.length);
        const int src_start = std::max(0, src.rows - rows);
        std::copy_n(src.data.data() + static_cast<size_t>(src_start) * static_cast<size_t>(D),
                    static_cast<size_t>(rows) * static_cast<size_t>(D),
                    bank.layers[l].data());
        bank.filled[l] = rows;
        c.slots[node.out] = src;
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int nh   = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int nkv  = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, cfg_.get_int("n_head_kv", 1));
        const int hd   = (sh && sh->head_dim > 0) ? sh->head_dim : (q.cols / nh);
        const float sc = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float cap = (sh && sh->softcap > 0.0f) ? sh->softcap : node.attr.softcap;
        const int Lq = q.rows;
        const int grp = std::max(1, nh / nkv);

        if (c.ragged_env && c.paged_pool &&
            c.paged_refs.count(node.in1) && c.paged_refs.count(node.in2)) {
            const auto& kref = c.paged_refs.at(node.in1);
            const auto& vref = c.paged_refs.at(node.in2);
            const auto* kbank = c.paged_pool->find_paged_bank(kref.cache_name);
            const auto* vbank = c.paged_pool->find_paged_bank(vref.cache_name);
            if (!kbank || !vbank) return;
            const auto& kbuf = kbank->layers[static_cast<size_t>(kref.layer_idx)];
            const auto& vbuf = vbank->layers[static_cast<size_t>(vref.layer_idx)];
            const int ps     = kbank->page_size;
            const int kv_dim = kbank->feature_dim;
            const int win    = (kref.window > 0) ? kref.window
                             : ((node.attr.ring_len > 0) ? node.attr.ring_len
                                                         : ((sh && sh->ring_len > 0) ? sh->ring_len : 0));

            Tensor2D out{nh * hd, Lq, std::vector<float>(static_cast<size_t>(Lq) * nh * hd, 0.0f)};
            const int64_t total_tasks = static_cast<int64_t>(Lq) * static_cast<int64_t>(nh);
            auto run_paged_range = [&](int64_t tb, int64_t te) {
                thread_local std::vector<float> tl_scores;
                for (int64_t idx = tb; idx < te; ++idx) {
                    const int t     = static_cast<int>(idx / nh);
                    const int h     = static_cast<int>(idx % nh);
                    const int b     = c.ragged_env->seq_ids[static_cast<size_t>(t)];
                    const int q_pos = c.ragged_env->pos_ids[static_cast<size_t>(t)];
                    const int k_end = std::min(c.ragged_env->context_lens[static_cast<size_t>(b)], q_pos + 1);
                    const int k_st  = (win > 0 && k_end > win) ? (k_end - win) : 0;
                    const int k_cnt = std::max(0, k_end - k_st);
                    const auto& pt  = c.ragged_env->page_tables[static_cast<size_t>(b)];
                    if (static_cast<int>(tl_scores.size()) < k_cnt) tl_scores.resize(static_cast<size_t>(k_cnt));

                    const int kvh = h / grp;
                    const float* qr = q.data.data() + static_cast<size_t>(t) * q.cols + static_cast<size_t>(h) * hd;
                    float max_s = -1e30f;
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const int j = k_st + ji;
                        const int phys = pt[static_cast<size_t>(j / ps)];
                        const size_t row_idx = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(j % ps);
                        const float* kr = kbuf.data() + row_idx * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * hd;
                        float s = cpu_quant_detail::dot_f32(qr, kr, hd) * sc;
                        if (cap > 0.0f) s = cap * std::tanh(s / cap);
                        tl_scores[static_cast<size_t>(ji)] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        tl_scores[static_cast<size_t>(ji)] = std::exp(tl_scores[static_cast<size_t>(ji)] - max_s);
                        sum_e += tl_scores[static_cast<size_t>(ji)];
                    }
                    float* orow = out.data.data() + static_cast<size_t>(t) * out.cols + static_cast<size_t>(h) * hd;
                    const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const float p = tl_scores[static_cast<size_t>(ji)] * inv_e;
                        const int j = k_st + ji;
                        const int phys = pt[static_cast<size_t>(j / ps)];
                        const size_t row_idx = static_cast<size_t>(phys) * static_cast<size_t>(ps) + static_cast<size_t>(j % ps);
                        const float* vr = vbuf.data() + row_idx * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * hd;
                        cpu_quant_detail::axpy_f32(orow, p, vr, hd);
                    }
                }
            };
            auto& pool = CpuThreadPool::instance();
            if (pool.num_threads() > 1 && total_tasks >= 2) {
                pool.parallel_for_dynamic(0, total_tasks, 1, run_paged_range);
            } else {
                run_paged_range(0, total_tasks);
            }
            c.slots[node.out] = std::move(out);
            return;
        }

        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len
                       : ((sh && sh->ring_len > 0) ? sh->ring_len : k.ring_len);
        const int Lk = (rlen > 0 && k.logical_len > 0) ? k.logical_len : k.rows;
        const float* q_ptr = q.cptr();
        const float* k_ptr = k.cptr();
        const float* v_ptr = v.cptr();
        const int    q_cols = q.cols;
        const int    k_cols = k.cols;
        const int    v_cols = v.cols;
        const int    k_ring = k.ring_len;
        const int    v_ring = v.ring_len;

        const bool alias_in = shares_phys_buf(c, node.out, node.in0) ||
                              shares_phys_buf(c, node.out, node.in1) ||
                              shares_phys_buf(c, node.out, node.in2);
        Tensor2D tmp_out;
        Tensor2D* pout = alias_in ? &tmp_out : &prepare_out_slot(c, node.out, nh * hd, Lq, true);
        if (alias_in) {
            tmp_out = Tensor2D{nh * hd, Lq, std::vector<float>(static_cast<size_t>(Lq) * nh * hd, 0.0f)};
        }
        float* out_ptr = pout->mptr();
        const int out_cols = nh * hd;

        auto& pool = CpuThreadPool::instance();
        const int64_t total_tasks = static_cast<int64_t>(Lq) * static_cast<int64_t>(nh);
        const int64_t approx_work = total_tasks * static_cast<int64_t>(std::max(1, Lk)) * static_cast<int64_t>(hd);

        // Prefill GQA-grouped path (Lq >= 8, grp >= 2): reads each K and V row ONCE across all `grp`
        // query heads sharing the KV head (4x-7x less KV traffic!) and register-blocks V accumulation.
        if (Lq >= 8 && grp >= 2) {
            const int64_t kv_tasks = static_cast<int64_t>(Lq) * static_cast<int64_t>(nkv);
            auto run_gqa_grouped = [&](int64_t tb, int64_t te) {
                thread_local std::vector<float> tl_scores;
                thread_local std::vector<float> tl_maxs;
                for (int64_t idx = tb; idx < te; ++idx) {
                    const int t     = static_cast<int>(idx / nkv);
                    const int kvh   = static_cast<int>(idx % nkv);
                    const int h0    = kvh * grp;
                    const int q_pos = c.n_past + t;
                    const int k_end = std::min(Lk, q_pos + 1);
                    const int k_st  = (rlen > 0 && k_end > rlen) ? (k_end - rlen) : 0;
                    const int k_cnt = std::max(0, k_end - k_st);
                    if (k_cnt == 0) continue;

                    const size_t need_sc = static_cast<size_t>(grp) * static_cast<size_t>(k_cnt);
                    if (tl_scores.size() < need_sc) tl_scores.resize(need_sc);
                    if (static_cast<int>(tl_maxs.size()) < grp) tl_maxs.resize(static_cast<size_t>(grp));
                    for (int g = 0; g < grp; ++g) tl_maxs[static_cast<size_t>(g)] = -1e30f;

                    const float* q_base = q_ptr + static_cast<size_t>(t) * q_cols + static_cast<size_t>(h0) * hd;

                    // 1. Q @ K^T reading each K row ONCE across 4 query heads at a time!
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const int j      = k_st + ji;
                        const int slot_j = (!c.is_training && k_ring > 0) ? (j % k_ring) : j;
                        const float* kr  = k_ptr + static_cast<size_t>(slot_j) * k_cols + static_cast<size_t>(kvh) * hd;
                        int g = 0;
                        for (; g + 3 < grp; g += 4) {
                            float s0, s1, s2, s3;
                            cpu_quant_detail::dot_f32_x4(kr,
                                                         q_base + static_cast<size_t>(g + 0) * hd,
                                                         q_base + static_cast<size_t>(g + 1) * hd,
                                                         q_base + static_cast<size_t>(g + 2) * hd,
                                                         q_base + static_cast<size_t>(g + 3) * hd,
                                                         hd, s0, s1, s2, s3);
                            s0 *= sc; s1 *= sc; s2 *= sc; s3 *= sc;
                            if (cap > 0.0f) {
                                s0 = cap * std::tanh(s0 / cap);
                                s1 = cap * std::tanh(s1 / cap);
                                s2 = cap * std::tanh(s2 / cap);
                                s3 = cap * std::tanh(s3 / cap);
                            }
                            tl_scores[static_cast<size_t>(g + 0) * k_cnt + ji] = s0;
                            tl_scores[static_cast<size_t>(g + 1) * k_cnt + ji] = s1;
                            tl_scores[static_cast<size_t>(g + 2) * k_cnt + ji] = s2;
                            tl_scores[static_cast<size_t>(g + 3) * k_cnt + ji] = s3;
                            if (s0 > tl_maxs[static_cast<size_t>(g + 0)]) tl_maxs[static_cast<size_t>(g + 0)] = s0;
                            if (s1 > tl_maxs[static_cast<size_t>(g + 1)]) tl_maxs[static_cast<size_t>(g + 1)] = s1;
                            if (s2 > tl_maxs[static_cast<size_t>(g + 2)]) tl_maxs[static_cast<size_t>(g + 2)] = s2;
                            if (s3 > tl_maxs[static_cast<size_t>(g + 3)]) tl_maxs[static_cast<size_t>(g + 3)] = s3;
                        }
                        for (; g < grp; ++g) {
                            float s = cpu_quant_detail::dot_f32(q_base + static_cast<size_t>(g) * hd, kr, hd) * sc;
                            if (cap > 0.0f) s = cap * std::tanh(s / cap);
                            tl_scores[static_cast<size_t>(g) * k_cnt + ji] = s;
                            if (s > tl_maxs[static_cast<size_t>(g)]) tl_maxs[static_cast<size_t>(g)] = s;
                        }
                    }

                    // 2. Softmax per head in-place
                    for (int g = 0; g < grp; ++g) {
                        float* sc_row = tl_scores.data() + static_cast<size_t>(g) * k_cnt;
                        const float max_s = tl_maxs[static_cast<size_t>(g)];
                        float sum_e = 0.0f;
                        int ji = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        if (k_cnt >= 32) {
                            const __m256 vmax = _mm256_set1_ps(max_s);
                            __m256 vsum = _mm256_setzero_ps();
                            for (; ji + 7 < k_cnt; ji += 8) {
                                const __m256 ev = cpu_quant_detail::fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc_row + ji), vmax));
                                _mm256_storeu_ps(sc_row + ji, ev);
                                vsum = _mm256_add_ps(vsum, ev);
                            }
                            sum_e = cpu_quant_detail::hsum_f32x8(vsum);
                        }
#endif
                        for (; ji < k_cnt; ++ji) {
                            sc_row[ji] = std::exp(sc_row[ji] - max_s);
                            sum_e += sc_row[ji];
                        }
                        const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                        int si = 0;
#if defined(__AVX2__) && defined(__FMA__)
                        const __m256 vinv = _mm256_set1_ps(inv_e);
                        for (; si + 7 < k_cnt; si += 8) {
                            _mm256_storeu_ps(sc_row + si, _mm256_mul_ps(_mm256_loadu_ps(sc_row + si), vinv));
                        }
#endif
                        for (; si < k_cnt; ++si) sc_row[si] *= inv_e;
                    }

                    // 3. P @ V reading each V row ONCE across 4 query heads with register-blocked output!
                    float* o_base = out_ptr + static_cast<size_t>(t) * out_cols + static_cast<size_t>(h0) * hd;
#if defined(__AVX2__) && defined(__FMA__)
                    int g = 0;
                    for (; g + 3 < grp; g += 4) {
                        const float* sc0 = tl_scores.data() + static_cast<size_t>(g + 0) * k_cnt;
                        const float* sc1 = tl_scores.data() + static_cast<size_t>(g + 1) * k_cnt;
                        const float* sc2 = tl_scores.data() + static_cast<size_t>(g + 2) * k_cnt;
                        const float* sc3 = tl_scores.data() + static_cast<size_t>(g + 3) * k_cnt;
                        float* o0 = o_base + static_cast<size_t>(g + 0) * hd;
                        float* o1 = o_base + static_cast<size_t>(g + 1) * hd;
                        float* o2 = o_base + static_cast<size_t>(g + 2) * hd;
                        float* o3 = o_base + static_cast<size_t>(g + 3) * hd;
                        int d = 0;
                        for (; d + 15 < hd; d += 16) {
                            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const int j      = k_st + ji;
                                const int slot_j = (!c.is_training && v_ring > 0) ? (j % v_ring) : j;
                                const float* vr  = v_ptr + static_cast<size_t>(slot_j) * v_cols + static_cast<size_t>(kvh) * hd + d;
                                const __m256 v0  = _mm256_loadu_ps(vr + 0);
                                const __m256 v1  = _mm256_loadu_ps(vr + 8);
                                __m256 p = _mm256_set1_ps(sc0[ji]); a00 = _mm256_fmadd_ps(p, v0, a00); a01 = _mm256_fmadd_ps(p, v1, a01);
                                p        = _mm256_set1_ps(sc1[ji]); a10 = _mm256_fmadd_ps(p, v0, a10); a11 = _mm256_fmadd_ps(p, v1, a11);
                                p        = _mm256_set1_ps(sc2[ji]); a20 = _mm256_fmadd_ps(p, v0, a20); a21 = _mm256_fmadd_ps(p, v1, a21);
                                p        = _mm256_set1_ps(sc3[ji]); a30 = _mm256_fmadd_ps(p, v0, a30); a31 = _mm256_fmadd_ps(p, v1, a31);
                            }
                            _mm256_storeu_ps(o0 + d + 0, a00); _mm256_storeu_ps(o0 + d + 8, a01);
                            _mm256_storeu_ps(o1 + d + 0, a10); _mm256_storeu_ps(o1 + d + 8, a11);
                            _mm256_storeu_ps(o2 + d + 0, a20); _mm256_storeu_ps(o2 + d + 8, a21);
                            _mm256_storeu_ps(o3 + d + 0, a30); _mm256_storeu_ps(o3 + d + 8, a31);
                        }
                        if (d < hd) {
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const int j      = k_st + ji;
                                const int slot_j = (!c.is_training && v_ring > 0) ? (j % v_ring) : j;
                                const float* vr  = v_ptr + static_cast<size_t>(slot_j) * v_cols + static_cast<size_t>(kvh) * hd;
                                for (int k = d; k < hd; ++k) {
                                    const float vv = vr[k];
                                    o0[k] += sc0[ji] * vv; o1[k] += sc1[ji] * vv;
                                    o2[k] += sc2[ji] * vv; o3[k] += sc3[ji] * vv;
                                }
                            }
                        }
                    }
                    if (g < grp) {
                        const int rem_g = grp - g;
                        int d = 0;
                        for (; d + 15 < hd; d += 16) {
                            __m256 a0[3], a1[3];
                            for (int rg = 0; rg < rem_g; ++rg) { a0[rg] = _mm256_setzero_ps(); a1[rg] = _mm256_setzero_ps(); }
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const int j      = k_st + ji;
                                const int slot_j = (!c.is_training && v_ring > 0) ? (j % v_ring) : j;
                                const float* vr  = v_ptr + static_cast<size_t>(slot_j) * v_cols + static_cast<size_t>(kvh) * hd + d;
                                const __m256 v0  = _mm256_loadu_ps(vr + 0);
                                const __m256 v1  = _mm256_loadu_ps(vr + 8);
                                for (int rg = 0; rg < rem_g; ++rg) {
                                    const __m256 p = _mm256_set1_ps(tl_scores[static_cast<size_t>(g + rg) * k_cnt + ji]);
                                    a0[rg] = _mm256_fmadd_ps(p, v0, a0[rg]);
                                    a1[rg] = _mm256_fmadd_ps(p, v1, a1[rg]);
                                }
                            }
                            for (int rg = 0; rg < rem_g; ++rg) {
                                float* og = o_base + static_cast<size_t>(g + rg) * hd + d;
                                _mm256_storeu_ps(og + 0, a0[rg]);
                                _mm256_storeu_ps(og + 8, a1[rg]);
                            }
                        }
                        if (d < hd) {
                            for (int ji = 0; ji < k_cnt; ++ji) {
                                const int j      = k_st + ji;
                                const int slot_j = (!c.is_training && v_ring > 0) ? (j % v_ring) : j;
                                const float* vr  = v_ptr + static_cast<size_t>(slot_j) * v_cols + static_cast<size_t>(kvh) * hd;
                                for (int rg = 0; rg < rem_g; ++rg) {
                                    const float p = tl_scores[static_cast<size_t>(g + rg) * k_cnt + ji];
                                    float* og = o_base + static_cast<size_t>(g + rg) * hd;
                                    for (int k = d; k < hd; ++k) og[k] += p * vr[k];
                                }
                            }
                        }
                    }
#else
                    for (int ji = 0; ji < k_cnt; ++ji) {
                        const int j      = k_st + ji;
                        const int slot_j = (!c.is_training && v_ring > 0) ? (j % v_ring) : j;
                        const float* vr  = v_ptr + static_cast<size_t>(slot_j) * v_cols + static_cast<size_t>(kvh) * hd;
                        for (int g = 0; g < grp; ++g) {
                            cpu_quant_detail::axpy_f32(o_base + static_cast<size_t>(g) * hd,
                                                       tl_scores[static_cast<size_t>(g) * k_cnt + ji], vr, hd);
                        }
                    }
#endif
                }
            };
            if (pool.num_threads() > 1 && kv_tasks >= 2 && approx_work >= 131072) {
                const int64_t grain = (kv_tasks >= 64) ? 2 : 1;
                pool.parallel_for_dynamic(0, kv_tasks, grain, run_gqa_grouped);
            } else {
                run_gqa_grouped(0, kv_tasks);
            }
            if (alias_in) c.slots[node.out] = std::move(tmp_out);
            return;
        }

        auto run_gqa_range = [&](int64_t tb, int64_t te) {
            thread_local std::vector<float> tl_scores;
            for (int64_t idx = tb; idx < te; ++idx) {
                const int t     = static_cast<int>(idx / nh);
                const int h     = static_cast<int>(idx % nh);
                const int q_pos = c.n_past + t;
                const int k_end = std::min(Lk, q_pos + 1);
                const int k_st  = (rlen > 0 && k_end > rlen) ? (k_end - rlen) : 0;
                const int k_cnt = std::max(0, k_end - k_st);
                if (static_cast<int>(tl_scores.size()) < k_cnt) tl_scores.resize(static_cast<size_t>(k_cnt));

                const int kvh = h / grp;
                const float* qr = q_ptr + static_cast<size_t>(t) * q_cols + static_cast<size_t>(h) * hd;
                float max_s = -1e30f;
                for (int ji = 0; ji < k_cnt; ++ji) {
                    const int j = k_st + ji;
                    const int slot_j = (!c.is_training && k_ring > 0) ? (j % k_ring) : j;
                    const float* kr = k_ptr + static_cast<size_t>(slot_j) * k_cols + static_cast<size_t>(kvh) * hd;
                    float s = cpu_quant_detail::dot_f32(qr, kr, hd) * sc;
                    if (cap > 0.0f) s = cap * std::tanh(s / cap);
                    tl_scores[static_cast<size_t>(ji)] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                int ji = 0;
#if defined(__AVX2__) && defined(__FMA__)
                if (k_cnt >= 32) {
                    const __m256 vmax = _mm256_set1_ps(max_s);
                    __m256 vsum = _mm256_setzero_ps();
                    for (; ji + 7 < k_cnt; ji += 8) {
                        const __m256 ev = cpu_quant_detail::fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(tl_scores.data() + ji), vmax));
                        _mm256_storeu_ps(tl_scores.data() + ji, ev);
                        vsum = _mm256_add_ps(vsum, ev);
                    }
                    sum_e = cpu_quant_detail::hsum_f32x8(vsum);
                }
#endif
                for (; ji < k_cnt; ++ji) {
                    tl_scores[static_cast<size_t>(ji)] = std::exp(tl_scores[static_cast<size_t>(ji)] - max_s);
                    sum_e += tl_scores[static_cast<size_t>(ji)];
                }
                float* orow = out_ptr + static_cast<size_t>(t) * out_cols + static_cast<size_t>(h) * hd;
                const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                for (int ji = 0; ji < k_cnt; ++ji) {
                    const float p = tl_scores[static_cast<size_t>(ji)] * inv_e;
                    const int j = k_st + ji;
                    const int slot_j = (!c.is_training && v_ring > 0) ? (j % v_ring) : j;
                    const float* vr = v_ptr + static_cast<size_t>(slot_j) * v_cols + static_cast<size_t>(kvh) * hd;
                    cpu_quant_detail::axpy_f32(orow, p, vr, hd);
                }
            }
        };
        if (pool.num_threads() > 1 && total_tasks >= 2 && approx_work >= 262144) {
            if (Lq == 1) {
                pool.parallel_for_capped(0, total_tasks, 1, pool.decode_thread_cap(), run_gqa_range);
            } else {
                pool.parallel_for_dynamic(0, total_tasks, 1, run_gqa_range);
            }
        } else {
            run_gqa_range(0, total_tasks);
        }
        if (alias_in) c.slots[node.out] = std::move(tmp_out);
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        const float* gp = g.cptr();
        const float* up = u.cptr();
        const size_t n  = g.numel();
        const int cols  = g.cols;
        const int rows  = g.rows;
        Tensor2D& y     = prepare_out_slot(c, node.out, cols, rows, false);
        float* yp       = y.mptr();
        for (size_t i = 0; i < n; ++i) {
            float v = gp[i];
            yp[i]   = (v / (1.0f + std::exp(-v))) * up[i];
        }
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        const float* gp = g.cptr();
        const float* up = u.cptr();
        const size_t n  = g.numel();
        const int cols  = g.cols;
        const int rows  = g.rows;
        Tensor2D& y     = prepare_out_slot(c, node.out, cols, rows, false);
        float* yp       = y.mptr();
        for (size_t i = 0; i < n; ++i) {
            float v = gp[i];
            float gelu = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            yp[i] = gelu * up[i];
        }
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const Tensor2D* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        Tensor2D y{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        auto run_rows = [&](int64_t rb, int64_t re) {
            for (int r = static_cast<int>(rb); r < static_cast<int>(re); ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                float* yr       = y.data.data() + static_cast<size_t>(r) * x.cols;
                double mean = 0.0;
                for (int k = 0; k < x.cols; ++k) mean += xr[k];
                mean /= x.cols;
                double var = 0.0;
                for (int k = 0; k < x.cols; ++k) { double d = xr[k] - mean; var += d * d; }
                const float inv = 1.0f / std::sqrt(static_cast<float>(var / x.cols) + eps);
                for (int k = 0; k < x.cols; ++k) {
                    float v = static_cast<float>(xr[k] - mean) * inv;
                    if (w) v *= w->data[static_cast<size_t>(k)];
                    if (b) v += b->data[static_cast<size_t>(k)];
                    yr[k] = v;
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && x.rows >= 4 && static_cast<int64_t>(x.rows) * x.cols >= 4096) {
            const int64_t grain = std::max<int64_t>(1, x.rows / std::max(1, pool.num_threads() * 2));
            pool.parallel_for(0, x.rows, grain, run_rows);
        } else {
            run_rows(0, x.rows);
        }
        c.slots[node.out] = std::move(y);
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int d = x.cols / 3;
        Tensor2D q{d, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * d)};
        Tensor2D k{d, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * d)};
        Tensor2D v{d, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * d)};
        if (node.attr.head_dim > 0 && (d % node.attr.head_dim) == 0) {
            const int hd = node.attr.head_dim;
            const int H  = d / hd;
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                float* qr = q.data.data() + static_cast<size_t>(r) * d;
                float* kr = k.data.data() + static_cast<size_t>(r) * d;
                float* vr = v.data.data() + static_cast<size_t>(r) * d;
                for (int h = 0; h < H; ++h) {
                    const float* xh = xr + static_cast<size_t>(h) * (3 * hd);
                    std::copy_n(xh,          hd, qr + static_cast<size_t>(h) * hd);
                    std::copy_n(xh + hd,     hd, kr + static_cast<size_t>(h) * hd);
                    std::copy_n(xh + 2 * hd, hd, vr + static_cast<size_t>(h) * hd);
                }
            }
        } else {
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                std::copy_n(xr,         d, q.data.data() + static_cast<size_t>(r) * d);
                std::copy_n(xr + d,     d, k.data.data() + static_cast<size_t>(r) * d);
                std::copy_n(xr + 2 * d, d, v.data.data() + static_cast<size_t>(r) * d);
            }
        }
        c.slots[node.out] = std::move(q);
        if (node.extra_outs.size() >= 2) {
            c.slots[node.extra_outs[0]] = std::move(k);
            c.slots[node.extra_outs[1]] = std::move(v);
        }
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int nh   = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd   = (node.attr.head_dim > 0) ? node.attr.head_dim : (q.cols / nh);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int B    = (c.num_batches > 1 && (q.rows % c.num_batches) == 0 && (k.rows % c.num_batches) == 0)
                             ? c.num_batches : 1;
        const int Lq   = q.rows / B;
        const int Lk   = k.rows / B;

        Tensor2D out{nh * hd, q.rows, std::vector<float>(static_cast<size_t>(q.rows) * nh * hd, 0.0f)};
        const int64_t total_jobs = static_cast<int64_t>(B) * static_cast<int64_t>(nh) * static_cast<int64_t>(Lq);
        auto run_jobs = [&](int64_t jb, int64_t je) {
            std::vector<float> scores(static_cast<size_t>(Lk));
            for (int64_t job = jb; job < je; ++job) {
                const int b = static_cast<int>(job / (static_cast<int64_t>(nh) * Lq));
                const int rem = static_cast<int>(job % (static_cast<int64_t>(nh) * Lq));
                const int h = rem / Lq;
                const int t = rem % Lq;
                const int q_row = b * Lq + t;
                const int k_base_row = b * Lk;
                const float* qr = q.cptr() + static_cast<size_t>(q_row) * q.cols + static_cast<size_t>(h) * hd;
                float max_s = -1e30f;
                for (int j = 0; j < Lk; ++j) {
                    const float* kr = k.cptr() + static_cast<size_t>(k_base_row + j) * k.cols + static_cast<size_t>(h) * hd;
                    const float s = cpu_quant_detail::dot_f32(qr, kr, hd) * sc;
                    scores[static_cast<size_t>(j)] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int j = 0; j < Lk; ++j) {
                    const float e = std::exp(scores[static_cast<size_t>(j)] - max_s);
                    scores[static_cast<size_t>(j)] = e;
                    sum_e += e;
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                float* orow = out.data.data() + static_cast<size_t>(q_row) * out.cols + static_cast<size_t>(h) * hd;
                for (int j = 0; j < Lk; ++j) {
                    const float p = scores[static_cast<size_t>(j)] * inv_sum;
                    const float* vr = v.cptr() + static_cast<size_t>(k_base_row + j) * v.cols + static_cast<size_t>(h) * hd;
                    int d = 0;
#if defined(__ARM_NEON)
                    const float32x4_t vp = vdupq_n_f32(p);
                    for (; d + 3 < hd; d += 4) {
                        vst1q_f32(orow + d, vmlaq_f32(vld1q_f32(orow + d), vp, vld1q_f32(vr + d)));
                    }
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vp = _mm256_set1_ps(p);
                    for (; d + 7 < hd; d += 8) {
                        _mm256_storeu_ps(orow + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vr + d), _mm256_loadu_ps(orow + d)));
                    }
#endif
                    for (; d < hd; ++d) orow[d] += p * vr[d];
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && total_jobs * static_cast<int64_t>(Lk) >= 16384) {
            const int64_t grain = std::max<int64_t>(4, total_jobs / std::max(1, pool.num_threads() * 4));
            pool.parallel_for(0, total_jobs, grain, run_jobs);
        } else {
            run_jobs(0, total_jobs);
        }
        c.slots[node.out] = std::move(out);
    }
    void run_binary_broadcast(const OpNode& node, ExecCtx& c, int mode) {
        const auto& a = c.slots.at(node.in0);
        const Tensor2D* b = nullptr;
        if (!node.in1.empty()) {
            b = &c.slots.at(node.in1);
        } else if (!node.weight.empty()) {
            b = find_weight(node.weight);
        }
        if (!b) return;
        if (!a.nd_shape.empty() || !b->nd_shape.empty()) {
            const auto sa = a.eff_shape();
            const auto sb = b->eff_shape();
            const size_t ra = sa.size(), rb = sb.size(), ro = std::max(ra, rb);
            std::vector<int> pa(ro, 1), pb(ro, 1), so(ro, 1);
            for (size_t i = 0; i < ra; ++i) pa[ro - ra + i] = sa[i];
            for (size_t i = 0; i < rb; ++i) pb[ro - rb + i] = sb[i];
            size_t total = 1;
            for (size_t i = 0; i < ro; ++i) {
                so[i] = std::max(pa[i], pb[i]);
                total *= static_cast<size_t>(std::max(1, so[i]));
            }
            std::vector<size_t> sta(ro, 1), stb(ro, 1);
            for (int i = static_cast<int>(ro) - 2; i >= 0; --i) {
                sta[static_cast<size_t>(i)] = sta[static_cast<size_t>(i + 1)] * static_cast<size_t>(pa[static_cast<size_t>(i + 1)]);
                stb[static_cast<size_t>(i)] = stb[static_cast<size_t>(i + 1)] * static_cast<size_t>(pb[static_cast<size_t>(i + 1)]);
            }
            const int out_c = so.back();
            const int out_r = std::max(1, static_cast<int>(total / static_cast<size_t>(std::max(1, out_c))));
            Tensor2D y{out_c, out_r, std::vector<float>(total, 0.0f)};
            y.nd_shape = so;
            std::vector<int> coord(ro, 0);
            const float* ap = a.cptr();
            const float* bp = b->cptr();
            for (size_t flat = 0; flat < total; ++flat) {
                size_t ia = 0, ib = 0;
                for (size_t d = 0; d < ro; ++d) {
                    if (pa[d] > 1) ia += static_cast<size_t>(coord[d]) * sta[d];
                    if (pb[d] > 1) ib += static_cast<size_t>(coord[d]) * stb[d];
                }
                const float av = ap[ia], bv = bp[ib];
                float res = 0.0f;
                switch (mode) {
                    case 0: res = av + bv; break;
                    case 1: res = av - bv; break;
                    case 2: res = av * bv; break;
                    case 3: res = av / bv; break;
                    case 4: res = std::max(av, bv); break;
                    case 5: res = std::min(av, bv); break;
                }
                y.data[flat] = res;
                for (int d = static_cast<int>(ro) - 1; d >= 0; --d) {
                    if (++coord[static_cast<size_t>(d)] < so[static_cast<size_t>(d)]) break;
                    coord[static_cast<size_t>(d)] = 0;
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        const int out_r = std::max(a.rows, b->rows);
        const int out_c = std::max(a.cols, b->cols);
        const int B     = std::max(1, c.num_batches);
        const bool b_per_batch = (B > 1 && b->rows == B && a.rows > B && (a.rows % B) == 0);
        const bool a_per_batch = (B > 1 && a.rows == B && b->rows > B && (b->rows % B) == 0);
        const int  per_b_len   = b_per_batch ? (a.rows / B) : (a_per_batch ? (b->rows / B) : 1);
        Tensor2D y{out_c, out_r, std::vector<float>(static_cast<size_t>(out_r) * static_cast<size_t>(out_c), 0.0f)};
        for (int r = 0; r < out_r; ++r) {
            const int ar = (a.rows == 1) ? 0 : (a_per_batch ? (r / per_b_len) : r);
            const int br = (b->rows == 1) ? 0 : (b_per_batch ? (r / per_b_len) : r);
            const float* arow = a.cptr() + static_cast<size_t>(ar) * static_cast<size_t>(a.cols);
            const float* brow = b->cptr() + static_cast<size_t>(br) * static_cast<size_t>(b->cols);
            float*       yrow = y.data.data() + static_cast<size_t>(r) * static_cast<size_t>(out_c);
            for (int col = 0; col < out_c; ++col) {
                const float av = arow[(a.cols == 1) ? 0 : col];
                const float bv = brow[(b->cols == 1) ? 0 : col];
                float res = 0.0f;
                switch (mode) {
                    case 0: res = av + bv; break;
                    case 1: res = av - bv; break;
                    case 2: res = av * bv; break;
                    case 3: res = av / bv; break;
                    case 4: res = std::max(av, bv); break;
                    case 5: res = std::min(av, bv); break;
                }
                yrow[col] = res;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 2); }
    void op_EW_ADD(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 0); }
    void op_EW_SUB(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 1); }
    void op_EW_DIV(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 3); }
    void op_EW_MINMAX(const OpNode& node, ExecCtx& c) { run_binary_broadcast(node, c, node.attr.is_min ? 5 : 4); }
    void op_SCALE(const OpNode& node, ExecCtx& c) {
        if (node.in0.empty() && !node.weight.empty()) {
            std::vector<float> buf;
            int wt_cols = 0;
            if (const Tensor2D* wt = find_weight(node.weight)) {
                buf     = wt->data;
                wt_cols = wt->cols;
            } else if (const QuantWeight* qw = find_qweight(node.weight)) {
                wt_cols = qw->cols;
                buf.resize(static_cast<size_t>(qw->rows) * static_cast<size_t>(qw->cols));
                for (int r = 0; r < qw->rows; ++r) {
                    cpu_quant_detail::dequant_quant_row_f32(
                        qw->dtype,
                        qw->data_ptr() + static_cast<size_t>(r) * qw->row_bytes,
                        qw->mlx_affine,
                        static_cast<size_t>(r),
                        buf.data() + static_cast<size_t>(r) * static_cast<size_t>(qw->cols),
                        qw->cols);
                }
            } else {
                return;
            }
            const size_t nel = buf.size();
            int cols = (node.attr.reshape_dim > 0) ? node.attr.reshape_dim : std::max(1, wt_cols);
            if (cols <= 0 || (nel % static_cast<size_t>(cols)) != 0) cols = static_cast<int>(nel);
            const int rows = std::max(1, static_cast<int>(nel / static_cast<size_t>(cols)));
            const float sc = (node.attr.scale != 0.0f && node.attr.scale != 1.0f) ? node.attr.scale : 1.0f;
            if (sc != 1.0f) {
                for (float& v : buf) v *= sc;
            }
            c.slots[node.out] = Tensor2D{cols, rows, std::move(buf)};
            return;
        }
        const auto& x = c.slots.at(node.in0);
        float s = node.attr.scale;
        if (!node.weight.empty() && weights_.count(node.weight) && !weights_.at(node.weight).data.empty()) {
            s = weights_.at(node.weight).data[0];
        }
        const float* xp = x.cptr();
        const size_t n  = x.numel();
        const int cols  = x.cols;
        const int rows  = x.rows;
        Tensor2D& y     = prepare_out_slot(c, node.out, cols, rows, false);
        float* yp       = y.mptr();
        size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vs = _mm256_set1_ps(s);
        for (; i + 15 < n; i += 16) {
            _mm256_storeu_ps(yp + i + 0, _mm256_mul_ps(_mm256_loadu_ps(xp + i + 0), vs));
            _mm256_storeu_ps(yp + i + 8, _mm256_mul_ps(_mm256_loadu_ps(xp + i + 8), vs));
        }
        for (; i + 7 < n; i += 8) {
            _mm256_storeu_ps(yp + i, _mm256_mul_ps(_mm256_loadu_ps(xp + i), vs));
        }
#elif defined(__ARM_NEON)
        const float32x4_t vs = vdupq_n_f32(s);
        for (; i + 7 < n; i += 8) {
            vst1q_f32(yp + i + 0, vmulq_f32(vld1q_f32(xp + i + 0), vs));
            vst1q_f32(yp + i + 4, vmulq_f32(vld1q_f32(xp + i + 4), vs));
        }
        for (; i + 3 < n; i += 4) {
            vst1q_f32(yp + i, vmulq_f32(vld1q_f32(xp + i), vs));
        }
#endif
        for (; i < n; ++i) yp[i] = xp[i] * s;
        if (node.attr.cast_dtype == 2) {
            for (size_t k = 0; k < n; ++k) {
                uint32_t u = 0;
                std::memcpy(&u, &yp[k], sizeof(u));
                if ((u & 0x7FFFFFFFu) <= 0x7F800000u) {
                    u += 0x7FFFu + ((u >> 16) & 1u);
                    u &= 0xFFFF0000u;
                    std::memcpy(&yp[k], &u, sizeof(u));
                }
            }
        } else if (node.attr.cast_dtype == 1) {
            for (size_t k = 0; k < n; ++k) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                __fp16 fh = static_cast<__fp16>(yp[k]);
                yp[k] = static_cast<float>(fh);
#else
                uint32_t u = 0;
                std::memcpy(&u, &yp[k], sizeof(u));
                const uint32_t sign = (u >> 16) & 0x8000u;
                const int      exp  = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
                uint32_t       mant = u & 0x007FFFFFu;
                uint16_t       h    = 0;
                if (exp <= 0) {
                    if (exp >= -10) {
                        const uint32_t sig   = (mant | 0x00800000u);
                        const int      shift = 14 - exp;
                        const uint32_t half  = 1u << (shift - 1);
                        h = static_cast<uint16_t>(sign | ((sig + half + ((sig >> shift) & 1u)) >> shift));
                    } else {
                        h = static_cast<uint16_t>(sign);
                    }
                } else if (exp >= 31) {
                    h = static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
                } else {
                    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
                    if (rounded & 0x00800000u) {
                        h = static_cast<uint16_t>(sign | ((exp + 1) << 10));
                    } else {
                        h = static_cast<uint16_t>(sign | (exp << 10) | (rounded >> 13));
                    }
                }
                yp[k] = cpu_quant_detail::fp16_to_f32(h);
#endif
            }
        }
    }
    void op_SLICE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const bool has_dyn = (!node.in1.empty() && c.slots.count(node.in1));
        if (!x.nd_shape.empty() || (node.attr.axis != -1 && node.attr.axis != 0 && node.attr.axis != -2)) {
            const auto sh = x.eff_shape();
            const int nd = static_cast<int>(sh.size());
            int ax = (node.attr.axis == -2 && nd == 2) ? 0 : ((node.attr.axis < 0) ? (nd + node.attr.axis) : node.attr.axis);
            ax = std::clamp(ax, 0, std::max(0, nd - 1));
            const int dim = sh[static_cast<size_t>(ax)];
            int start = node.attr.slice_offset;
            int len   = node.attr.slice_len;
            if (has_dyn) {
                const auto& rng = c.slots.at(node.in1);
                if (rng.numel() >= 1) start = static_cast<int>(std::lround(rng.cptr()[0]));
                if (rng.numel() >= 2) len   = static_cast<int>(std::lround(rng.cptr()[1]));
            }
            if (start < 0) start += dim;
            start = std::clamp(start, 0, dim);
            int end = dim;
            if (has_dyn)       end = (len < 0) ? (dim + len) : (start + len);
            else if (len == 0) end = dim;
            else if (len < 0)  end = dim + len;
            else               end = start + len;
            end = std::clamp(end, start, dim);
            const int out_len = std::max(0, end - start);
            std::vector<int> out_sh = sh;
            out_sh[static_cast<size_t>(ax)] = out_len;
            size_t outer = 1, inner = 1;
            for (int i = 0; i < ax; ++i) outer *= static_cast<size_t>(sh[static_cast<size_t>(i)]);
            for (int i = ax + 1; i < nd; ++i) inner *= static_cast<size_t>(sh[static_cast<size_t>(i)]);
            const size_t tot = outer * static_cast<size_t>(out_len) * inner;
            const int out_c = out_sh.back();
            const int out_r = std::max(1, static_cast<int>(tot / static_cast<size_t>(std::max(1, out_c))));
            Tensor2D y{out_c, out_r, std::vector<float>(tot, 0.0f)};
            if (!x.nd_shape.empty()) y.nd_shape = out_sh;
            for (size_t o = 0; o < outer; ++o) {
                if (static_cast<size_t>(out_len) * inner > 0) {
                    std::memcpy(y.data.data() + (o * static_cast<size_t>(out_len)) * inner,
                                x.cptr() + (o * static_cast<size_t>(dim) + static_cast<size_t>(start)) * inner,
                                static_cast<size_t>(out_len) * inner * sizeof(float));
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        if (node.attr.axis == 0 || node.attr.axis == -2) {
            int start = node.attr.slice_offset;
            int len   = node.attr.slice_len;
            if (has_dyn) {
                const auto& rng = c.slots.at(node.in1);
                if (rng.numel() >= 1) start = static_cast<int>(std::lround(rng.cptr()[0]));
                if (rng.numel() >= 2) len   = static_cast<int>(std::lround(rng.cptr()[1]));
            }
            const int B = (c.num_batches > 1 && (x.rows % c.num_batches) == 0 && x.rows > c.num_batches) ? c.num_batches : 1;
            const int per_b = std::max(1, x.rows / B);
            if (start < 0) start = std::max(0, per_b + start);
            start = std::clamp(start, 0, per_b);
            int end = (len > 0 || (has_dyn && len == 0))
                          ? std::min(per_b, start + len)
                          : (len == 0 ? per_b : std::max(start, per_b + len));
            const int out_per_b = std::max(0, end - start);
            Tensor2D y{x.cols, B * out_per_b, std::vector<float>(static_cast<size_t>(B * out_per_b) * static_cast<size_t>(x.cols), 0.0f)};
            for (int bi = 0; bi < B; ++bi) {
                if (out_per_b > 0) {
                    std::memcpy(y.data.data() + static_cast<size_t>(bi * out_per_b) * static_cast<size_t>(x.cols),
                                x.cptr() + static_cast<size_t>(bi * per_b + start) * static_cast<size_t>(x.cols),
                                static_cast<size_t>(out_per_b) * static_cast<size_t>(x.cols) * sizeof(float));
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        const int off = node.attr.slice_offset;
        const int len = (node.attr.slice_len == 0) ? (x.cols - off)
                      : ((node.attr.slice_len < 0) ? (x.cols + node.attr.slice_len - off) : node.attr.slice_len);
        Tensor2D y{len, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(len), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            for (int k = 0; k < len; ++k) {
                y.data[static_cast<size_t>(r) * len + k] = x.data[static_cast<size_t>(r) * x.cols + off + k];
            }
        }
        c.slots[node.out] = std::move(y);
    }
    void op_HC_EXPAND(const OpNode&, ExecCtx&) {}
    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}
    void op_CASCADE_GQA_ATTENTION(const OpNode&, ExecCtx&) {}

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0);
        const Tensor2D* b = (!node.bias.empty()) ? find_weight(node.bias) : nullptr;
        const QuantWeight* qw = find_qweight(node.weight);
        const Tensor2D*    fw = qw ? nullptr : find_weight(node.weight);
        if (!qw && !fw) return;

        const int M = x.rows;
        const int N = qw ? qw->rows : fw->rows;
        const int K = qw ? qw->cols : fw->cols;
        const bool supports_q8 = qw && !qw->mlx_affine.enabled &&
                                 cpu_quant_detail::dtype_supports_q8_1_dot(qw->dtype, K);
        // 编译期选择（Pass 7 kernel_choices）：cpu.q8dot / cpu.f32fma / cpu.rowdot；未选择时沿用默认启发式
        const CpuLinKernel kk              = parse_cpu_kernel(c.cur_step ? c.cur_step->kernel_for(M) : nullptr);
        const bool         use_fma_prefill = supports_q8 && cpu_linear_use_fma(kk, M);
        const bool         need_q8         = supports_q8 && !use_fma_prefill && kk != CpuLinKernel::RowDot;
        const cpu_quant_detail::QuantizedActQ8_1* xq =
            need_q8 ? &ensure_q8_activation(c, node.in0, x, K) : nullptr;

        const bool alias_in = shares_phys_buf(c, node.out, node.in0);
        const Tensor2D x_snap{x.cols, x.rows, {}, x.ring_len, x.logical_len, x.cptr(), nullptr};
        Tensor2D tmp_y;
        Tensor2D* py = alias_in ? &tmp_y : &prepare_out_slot(c, node.out, N, M, false);
        if (alias_in) {
            tmp_y = Tensor2D{N, M, std::vector<float>(static_cast<size_t>(M) * static_cast<size_t>(N))};
        }
        float* y_ptr = py->mptr();

        auto& pool = CpuThreadPool::instance();
        const int64_t work = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);
        if (pool.num_threads() > 1 && work >= 32768 && N >= 16) {
            const int64_t align = use_fma_prefill ? 16 : 4;
            const int64_t cap_g = 64;
            const int64_t raw_g = N / std::max(1, pool.num_threads() * 4);
            const int64_t grain = std::max<int64_t>(align, std::min<int64_t>(cap_g, (raw_g + align - 1) & ~(align - 1)));
            auto run_lin = [&](int64_t ob, int64_t oe) {
                compute_linear_row_range(x_snap, qw, fw, b, y_ptr, N, 0,
                                         static_cast<int>(ob), static_cast<int>(oe), xq, kk);
            };
            if (M == 1) {
                pool.parallel_for_capped(0, N, grain, pool.decode_thread_cap(), run_lin);
            } else {
                pool.parallel_for(0, N, grain, run_lin);
            }
        } else {
            compute_linear_row_range(x_snap, qw, fw, b, y_ptr, N, 0, 0, N, xq, kk);
        }
        if (alias_in) {
            c.slots[node.out] = std::move(tmp_y);
            c.q8_valid = false;
        } else if (c.q8_valid && node.out == c.q8_slot_name) {
            c.q8_valid = false;
        }
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = v > 0.0f ? v : 0.0f;
        c.slots[node.out] = std::move(y);
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) {
            v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        }
        c.slots[node.out] = std::move(y);
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = v / (1.0f + std::exp(-v));
        c.slots[node.out] = std::move(y);
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = 1.0f / (1.0f + std::exp(-v));
        c.slots[node.out] = std::move(y);
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0); // [B * L, Cin]
        const Tensor2D& w = !node.weight.empty() ? weights_.at(node.weight) : c.slots.at(node.in1);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;
        const int stride = std::max(1, node.attr.stride);
        const int pad    = std::max(0, node.attr.padding);
        const int dil    = std::max(1, node.attr.dilation);
        const int groups = std::max(1, node.attr.groups);
        const int B      = (c.num_batches > 1 && (x.rows % c.num_batches) == 0) ? c.num_batches : 1;
        const int l_in   = std::max(1, x.rows / B);

        // Shared 1D depthwise filter (e.g. [K] or [1, K, 1] with groups == Cin)
        const bool shared_dw = (groups > 1 && groups == x.cols &&
                                (static_cast<int>(w.numel()) < x.cols ||
                                 (weight_shapes_.count(node.weight) && weight_shapes_.at(node.weight).size() == 1u) ||
                                 (weight_shapes_.count(node.weight) && weight_shapes_.at(node.weight).size() == 3u &&
                                  weight_shapes_.at(node.weight)[2] == 1)));
        if (shared_dw) {
            const int K = static_cast<int>(w.numel());
            const int eff_k = (K - 1) * dil + 1;
            const int l_out = std::max(1, (l_in + 2 * pad - eff_k) / stride + 1);
            const int C = x.cols;
            const float* wf = w.cptr();
            Tensor2D y{C, B * l_out, std::vector<float>(static_cast<size_t>(B * l_out) * static_cast<size_t>(C), 0.0f)};
            for (int bi = 0; bi < B; ++bi) {
                const float* xb = x.cptr() + static_cast<size_t>(bi * l_in) * C;
                float*       yb = y.data.data() + static_cast<size_t>(bi * l_out) * C;
                for (int t = 0; t < l_out; ++t) {
                    float* yr = yb + static_cast<size_t>(t) * C;
                    if (b) std::copy_n(b->data.data(), C, yr);
                    for (int ki = 0; ki < K; ++ki) {
                        const int tin = t * stride - pad + ki * dil;
                        if (tin < 0 || tin >= l_in) continue;
                        const float fk = wf[ki];
                        const float* xr = xb + static_cast<size_t>(tin) * C;
                        for (int ci = 0; ci < C; ++ci) yr[ci] += xr[ci] * fk;
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }

        int cin = x.cols, K = 1, cout_c = w.rows;
        if (!node.weight.empty()) {
            if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end() && it->second.size() == 3) {
                cin    = static_cast<int>(it->second[0]);
                K      = static_cast<int>(it->second[1]);
                cout_c = static_cast<int>(it->second[2]);
            } else if (w.cols > 0 && cin > 0 && (w.cols % cin) == 0) {
                K = w.cols / cin;
            }
        } else if (w.cols > 0 && cin > 0 && (w.cols % cin) == 0) {
            K = w.cols / cin;
        }
        const int eff_k  = (K - 1) * dil + 1;
        const int l_out  = std::max(1, (l_in + 2 * pad - eff_k) / stride + 1);
        const int cin_g  = std::max(1, x.cols / groups);
        const int cout_g = std::max(1, cout_c / groups);
        Tensor2D y{cout_c, B * l_out, std::vector<float>(static_cast<size_t>(B * l_out) * static_cast<size_t>(cout_c), 0.0f)};
        for (int bi = 0; bi < B; ++bi) {
            const float* xb = x.data.data() + static_cast<size_t>(bi * l_in) * static_cast<size_t>(x.cols);
            float*       yb = y.data.data() + static_cast<size_t>(bi * l_out) * static_cast<size_t>(cout_c);
            for (int t = 0; t < l_out; ++t) {
                for (int oc = 0; oc < cout_c; ++oc) {
                    const int g = std::min(groups - 1, oc / cout_g);
                    float acc = b ? b->data[static_cast<size_t>(oc)] : 0.0f;
                    const float* wrow = w.cptr() + static_cast<size_t>(oc) * static_cast<size_t>(K * cin);
                    for (int ki = 0; ki < K; ++ki) {
                        const int tin = t * stride - pad + ki * dil;
                        if (tin < 0 || tin >= l_in) continue;
                        const float* xrow = xb + static_cast<size_t>(tin) * static_cast<size_t>(x.cols) + g * cin_g;
                        const float* wk   = wrow + static_cast<size_t>(ki) * static_cast<size_t>(cin);
                        const int c_lim   = std::min(cin, cin_g);
                        for (int ci = 0; ci < c_lim; ++ci) acc += xrow[ci] * wk[ci];
                    }
                    yb[static_cast<size_t>(t) * static_cast<size_t>(cout_c) + oc] = acc;
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0); // [B*Lq, nh * hd]
        const auto& k = c.slots.at(node.in1); // [B*Lk, nkv * hd]
        const auto& v = c.slots.at(node.in2); // [B*Lk, nkv * hd]
        const int nh  = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg_.get_int("n_head", 1));
        const int hd  = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, q.cols / nh);
        const int nkv = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.cols / hd);
        const int gsz = std::max(1, nh / nkv);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const int B  = (c.num_batches > 1 && (q.rows % c.num_batches) == 0 && (k.rows % c.num_batches) == 0)
                           ? c.num_batches : 1;
        const int Lq = q.rows / B;
        const int Lk = k.rows / B;
        Tensor2D out{q.cols, q.rows, std::vector<float>(static_cast<size_t>(q.rows) * q.cols, 0.0f)};
        const int64_t total_jobs = static_cast<int64_t>(B) * static_cast<int64_t>(nh) * static_cast<int64_t>(Lq);
        auto run_jobs = [&](int64_t jb, int64_t je) {
            std::vector<float> scores(static_cast<size_t>(Lk));
            for (int64_t job = jb; job < je; ++job) {
                const int b   = static_cast<int>(job / (static_cast<int64_t>(nh) * Lq));
                const int rem = static_cast<int>(job % (static_cast<int64_t>(nh) * Lq));
                const int h   = rem / Lq;
                const int qi  = rem % Lq;
                const int kh  = h / gsz;
                const int q_row      = b * Lq + qi;
                const int k_base_row = b * Lk;
                const int kv_lim     = (b < static_cast<int>(c.cross_attn_valid_lens.size()) &&
                                        c.cross_attn_valid_lens[static_cast<size_t>(b)] > 0)
                                           ? std::min(Lk, c.cross_attn_valid_lens[static_cast<size_t>(b)])
                                           : Lk;
                const float* qh = q.cptr() + static_cast<size_t>(q_row) * q.cols + static_cast<size_t>(h) * hd;
                float m = -1e30f;
                for (int ki = 0; ki < kv_lim; ++ki) {
                    const float* kptr = k.cptr() + static_cast<size_t>(k_base_row + ki) * k.cols + static_cast<size_t>(kh) * hd;
                    const float s = cpu_quant_detail::dot_f32(qh, kptr, hd) * sc;
                    scores[static_cast<size_t>(ki)] = s;
                    if (s > m) m = s;
                }
                float sum = 0.0f;
                for (int ki = 0; ki < kv_lim; ++ki) {
                    const float e = std::exp(scores[static_cast<size_t>(ki)] - m);
                    scores[static_cast<size_t>(ki)] = e;
                    sum += e;
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                float* oh = out.data.data() + static_cast<size_t>(q_row) * out.cols + static_cast<size_t>(h) * hd;
                for (int ki = 0; ki < kv_lim; ++ki) {
                    const float p = scores[static_cast<size_t>(ki)] * inv;
                    const float* vptr = v.cptr() + static_cast<size_t>(k_base_row + ki) * v.cols + static_cast<size_t>(kh) * hd;
                    int d = 0;
#if defined(__ARM_NEON)
                    const float32x4_t vp = vdupq_n_f32(p);
                    for (; d + 3 < hd; d += 4) {
                        vst1q_f32(oh + d, vmlaq_f32(vld1q_f32(oh + d), vp, vld1q_f32(vptr + d)));
                    }
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vp = _mm256_set1_ps(p);
                    for (; d + 7 < hd; d += 8) {
                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr + d), _mm256_loadu_ps(oh + d)));
                    }
#endif
                    for (; d < hd; ++d) oh[d] += p * vptr[d];
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && total_jobs * static_cast<int64_t>(Lk) >= 16384) {
            const int64_t grain = std::max<int64_t>(4, total_jobs / std::max(1, pool.num_threads() * 4));
            pool.parallel_for(0, total_jobs, grain, run_jobs);
        } else {
            run_jobs(0, total_jobs);
        }
        c.slots[node.out] = std::move(out);
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        Tensor2D y{x.cols, 1, std::vector<float>(static_cast<size_t>(x.cols), 0.0f)};
        const float inv = (x.rows > 0) ? (1.0f / static_cast<float>(x.rows)) : 0.0f;
        for (int r = 0; r < x.rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
            for (int col = 0; col < x.cols; ++col) y.data[static_cast<size_t>(col)] += xr[col] * inv;
        }
        c.slots[node.out] = std::move(y);
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        Tensor2D y = x;
        for (int r = 0; r < y.rows; ++r) {
            float* yr = y.data.data() + static_cast<size_t>(r) * y.cols;
            float ss = 0.0f;
            for (int col = 0; col < y.cols; ++col) ss += yr[col] * yr[col];
            const float inv = 1.0f / std::sqrt(ss + eps);
            for (int col = 0; col < y.cols; ++col) yr[col] *= inv;
        }
        c.slots[node.out] = std::move(y);
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        if (node.attr.nd_rank > 0) {
            const auto in_sh = x.eff_shape();
            const size_t rk = static_cast<size_t>(std::min<int>(8, node.attr.nd_rank));
            std::vector<int> perm(rk), out_sh(rk);
            for (size_t i = 0; i < rk; ++i) {
                int ax = node.attr.nd_dims[i];
                if (ax < 0) ax += static_cast<int>(rk);
                perm[i]   = ax;
                out_sh[i] = in_sh[static_cast<size_t>(ax)];
            }
            std::vector<size_t> in_st(rk, 1);
            for (int i = static_cast<int>(rk) - 2; i >= 0; --i) {
                in_st[static_cast<size_t>(i)] = in_st[static_cast<size_t>(i + 1)] * static_cast<size_t>(in_sh[static_cast<size_t>(i + 1)]);
            }
            const size_t total = x.numel();
            const int out_c = out_sh.back();
            const int out_r = std::max(1, static_cast<int>(total / static_cast<size_t>(std::max(1, out_c))));
            Tensor2D y{out_c, out_r, std::vector<float>(total, 0.0f)};
            y.nd_shape = out_sh;
            std::vector<int> coord(rk, 0);
            const float* xp = x.cptr();
            for (size_t flat = 0; flat < total; ++flat) {
                size_t si = 0;
                for (size_t d = 0; d < rk; ++d) si += static_cast<size_t>(coord[d]) * in_st[static_cast<size_t>(perm[d])];
                y.data[flat] = xp[si];
                for (int d = static_cast<int>(rk) - 1; d >= 0; --d) {
                    if (++coord[static_cast<size_t>(d)] < out_sh[static_cast<size_t>(d)]) break;
                    coord[static_cast<size_t>(d)] = 0;
                }
            }
            c.slots[node.out] = std::move(y);
            if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
                c.slot_grid_3d[node.out] = git->second;
            }
            return;
        }
        if (node.attr.groups > 1 && x.cols >= node.attr.groups && (x.cols % node.attr.groups) == 0) {
            const int g = node.attr.groups;
            const int k = x.cols / g;
            Tensor2D y{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
            for (int r = 0; r < x.rows; ++r) {
                const float* src = x.data.data() + static_cast<size_t>(r) * x.cols;
                float*       dst = y.data.data() + static_cast<size_t>(r) * x.cols;
                for (int ig = 0; ig < g; ++ig) {
                    for (int ik = 0; ik < k; ++ik) {
                        dst[static_cast<size_t>(ik) * g + ig] = src[static_cast<size_t>(ig) * k + ik];
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        Tensor2D y{x.rows, x.cols, std::vector<float>(x.data.size(), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            for (int col = 0; col < x.cols; ++col) {
                y.data[static_cast<size_t>(col) * x.rows + r] = x.data[static_cast<size_t>(r) * x.cols + col];
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        const float* ap = a.cptr();
        const float* bp = b.cptr();
        const size_t n  = std::min(a.numel(), b.numel());
        const int cols  = a.cols;
        const int rows  = a.rows;
        Tensor2D& y     = prepare_out_slot(c, node.out, cols, rows, false);
        float* yp       = y.mptr();
        size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (; i + 15 < n; i += 16) {
            _mm256_storeu_ps(yp + i + 0, _mm256_add_ps(_mm256_loadu_ps(ap + i + 0), _mm256_loadu_ps(bp + i + 0)));
            _mm256_storeu_ps(yp + i + 8, _mm256_add_ps(_mm256_loadu_ps(ap + i + 8), _mm256_loadu_ps(bp + i + 8)));
        }
        for (; i + 7 < n; i += 8) {
            _mm256_storeu_ps(yp + i, _mm256_add_ps(_mm256_loadu_ps(ap + i), _mm256_loadu_ps(bp + i)));
        }
#elif defined(__ARM_NEON)
        for (; i + 7 < n; i += 8) {
            vst1q_f32(yp + i + 0, vaddq_f32(vld1q_f32(ap + i + 0), vld1q_f32(bp + i + 0)));
            vst1q_f32(yp + i + 4, vaddq_f32(vld1q_f32(ap + i + 4), vld1q_f32(bp + i + 4)));
        }
        for (; i + 3 < n; i += 4) {
            vst1q_f32(yp + i, vaddq_f32(vld1q_f32(ap + i), vld1q_f32(bp + i)));
        }
#endif
        for (; i < n; ++i) yp[i] = ap[i] + bp[i];
    }

    void op_TANH(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::tanh(std::clamp(v, -15.0f, 15.0f));
        c.slots[node.out] = std::move(y);
    }
    void op_EXP(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::exp(v);
        c.slots[node.out] = std::move(y);
    }
    void op_LOG(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::log(std::max(v, 1e-20f));
        c.slots[node.out] = std::move(y);
    }
    void op_SQRT(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::sqrt(std::max(v, 0.0f));
        c.slots[node.out] = std::move(y);
    }
    void op_RSQRT(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = 1.0f / std::sqrt(std::max(v, 1e-20f));
        c.slots[node.out] = std::move(y);
    }
    void op_SQR(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = v * v;
        c.slots[node.out] = std::move(y);
    }
    void op_ABS(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::fabs(v);
        c.slots[node.out] = std::move(y);
    }
    void op_NEG(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = -v;
        c.slots[node.out] = std::move(y);
    }
    void op_COS(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::cos(v);
        c.slots[node.out] = std::move(y);
    }
    void op_SIN(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::sin(v);
        c.slots[node.out] = std::move(y);
    }
    void op_CLAMP(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = std::clamp(v, node.attr.clamp_min, node.attr.clamp_max);
        c.slots[node.out] = std::move(y);
    }
    void op_SOFTPLUS(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        for (float& v : y.data) v = (v > 20.0f) ? v : std::log(1.0f + std::exp(v));
        c.slots[node.out] = std::move(y);
    }
    void op_ADD_SCALAR(const OpNode& node, ExecCtx& c) {
        Tensor2D y = c.slots.at(node.in0);
        const float sc = node.attr.scalar;
        for (float& v : y.data) v += sc;
        c.slots[node.out] = std::move(y);
    }

    void run_reduce(const OpNode& node, ExecCtx& c, int mode) {
        const auto& x = c.slots.at(node.in0);
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            Tensor2D y{x.cols, 1, std::vector<float>(static_cast<size_t>(x.cols), 0.0f)};
            for (int col = 0; col < x.cols; ++col) {
                double acc = (mode == 2) ? -1e30 : 0.0;
                for (int r = 0; r < x.rows; ++r) {
                    const float v = x.data[static_cast<size_t>(r) * x.cols + col];
                    if (mode == 2) acc = std::max(acc, static_cast<double>(v));
                    else           acc += static_cast<double>(v);
                }
                if (mode == 0 && x.rows > 0) acc /= static_cast<double>(x.rows);
                y.data[static_cast<size_t>(col)] = static_cast<float>(acc);
            }
            c.slots[node.out] = std::move(y);
        } else {
            Tensor2D y{1, x.rows, std::vector<float>(static_cast<size_t>(x.rows), 0.0f)};
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                double acc = (mode == 2) ? -1e30 : 0.0;
                for (int col = 0; col < x.cols; ++col) {
                    if (mode == 2) acc = std::max(acc, static_cast<double>(xr[col]));
                    else           acc += static_cast<double>(xr[col]);
                }
                if (mode == 0 && x.cols > 0) acc /= static_cast<double>(x.cols);
                y.data[static_cast<size_t>(r)] = static_cast<float>(acc);
            }
            c.slots[node.out] = std::move(y);
        }
    }
    void op_REDUCE_MEAN(const OpNode& node, ExecCtx& c) { run_reduce(node, c, 0); }
    void op_REDUCE_SUM(const OpNode& node, ExecCtx& c)  { run_reduce(node, c, 1); }
    void op_REDUCE_MAX(const OpNode& node, ExecCtx& c)  { run_reduce(node, c, 2); }

    void op_SOFTMAX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        Tensor2D y{x.cols, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            for (int col = 0; col < x.cols; ++col) {
                float mx = -1e30f;
                for (int r = 0; r < x.rows; ++r) mx = std::max(mx, x.data[static_cast<size_t>(r) * x.cols + col]);
                double sum = 0.0;
                for (int r = 0; r < x.rows; ++r) {
                    float e = std::exp(x.data[static_cast<size_t>(r) * x.cols + col] - mx);
                    y.data[static_cast<size_t>(r) * x.cols + col] = e;
                    sum += static_cast<double>(e);
                }
                const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                for (int r = 0; r < x.rows; ++r) y.data[static_cast<size_t>(r) * x.cols + col] *= inv;
            }
        } else {
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                float* yr       = y.data.data() + static_cast<size_t>(r) * x.cols;
                float mx = -1e30f;
                for (int col = 0; col < x.cols; ++col) mx = std::max(mx, xr[col]);
                double sum = 0.0;
                for (int col = 0; col < x.cols; ++col) {
                    yr[col] = std::exp(xr[col] - mx);
                    sum += static_cast<double>(yr[col]);
                }
                const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                for (int col = 0; col < x.cols; ++col) yr[col] *= inv;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_MATMUL(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        const int M = a.rows;
        const int K = a.cols;
        const int N = node.attr.transpose_b ? b.rows : b.cols;
        Tensor2D y{N, M, std::vector<float>(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f)};
        auto run_m = [&](int64_t mb, int64_t me) {
            for (int m = static_cast<int>(mb); m < static_cast<int>(me); ++m) {
                const float* ar = a.data.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
                float* yr       = y.data.data() + static_cast<size_t>(m) * static_cast<size_t>(N);
                if (node.attr.transpose_b) {
                    for (int n = 0; n < N; ++n) {
                        const float* br = b.data.data() + static_cast<size_t>(n) * static_cast<size_t>(b.cols);
                        yr[n] = cpu_quant_detail::dot_f32(ar, br, K);
                    }
                } else {
                    for (int k = 0; k < K; ++k) {
                        const float av  = ar[k];
                        const float* br = b.data.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
                        cpu_quant_detail::axpy_f32(yr, av, br, N);
                    }
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        const int64_t work = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);
        if (pool.num_threads() > 1 && M >= 2 && work >= 32768) {
            pool.parallel_for(0, M, std::max<int64_t>(1, M / std::max(1, pool.num_threads() * 2)), run_m);
        } else {
            run_m(0, M);
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CONCAT(const OpNode& node, ExecCtx& c) {
        std::vector<const Tensor2D*> ins;
        ins.push_back(&c.slots.at(node.in0));
        if (!node.in1.empty()) ins.push_back(&c.slots.at(node.in1));
        if (!node.in2.empty()) ins.push_back(&c.slots.at(node.in2));
        if (!ins[0]->nd_shape.empty()) {
            const auto sh0 = ins[0]->eff_shape();
            const int nd = static_cast<int>(sh0.size());
            int ax = (node.attr.axis == -2 && nd == 2) ? 0 : ((node.attr.axis < 0) ? (nd + node.attr.axis) : node.attr.axis);
            ax = std::clamp(ax, 0, std::max(0, nd - 1));
            int cat_dim = 0;
            for (const auto* t : ins) cat_dim += t->eff_shape()[static_cast<size_t>(ax)];
            std::vector<int> out_sh = sh0;
            out_sh[static_cast<size_t>(ax)] = cat_dim;
            size_t outer = 1, inner = 1;
            for (int i = 0; i < ax; ++i) outer *= static_cast<size_t>(out_sh[static_cast<size_t>(i)]);
            for (int i = ax + 1; i < nd; ++i) inner *= static_cast<size_t>(out_sh[static_cast<size_t>(i)]);
            const size_t tot = outer * static_cast<size_t>(cat_dim) * inner;
            const int out_c = out_sh.back();
            const int out_r = std::max(1, static_cast<int>(tot / static_cast<size_t>(std::max(1, out_c))));
            Tensor2D y{out_c, out_r, std::vector<float>(tot, 0.0f)};
            y.nd_shape = out_sh;
            for (size_t o = 0; o < outer; ++o) {
                size_t off = 0;
                for (const auto* t : ins) {
                    const size_t len = static_cast<size_t>(t->eff_shape()[static_cast<size_t>(ax)]);
                    if (len * inner > 0) {
                        std::memcpy(y.data.data() + (o * static_cast<size_t>(cat_dim) + off) * inner,
                                    t->cptr() + (o * len) * inner,
                                    len * inner * sizeof(float));
                    }
                    off += len;
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            int total_r = 0;
            const int cols = ins[0]->cols;
            for (const auto* t : ins) total_r += t->rows;
            Tensor2D y{cols, total_r, std::vector<float>(static_cast<size_t>(total_r) * static_cast<size_t>(cols), 0.0f)};
            size_t off = 0;
            for (const auto* t : ins) {
                std::copy(t->data.begin(), t->data.end(), y.data.begin() + static_cast<std::ptrdiff_t>(off));
                off += t->data.size();
            }
            c.slots[node.out] = std::move(y);
        } else {
            const int rows = ins[0]->rows;
            int total_c = 0;
            for (const auto* t : ins) total_c += t->cols;
            Tensor2D y{total_c, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(total_c), 0.0f)};
            for (int r = 0; r < rows; ++r) {
                float* yr = y.data.data() + static_cast<size_t>(r) * static_cast<size_t>(total_c);
                int coff = 0;
                for (const auto* t : ins) {
                    const float* tr = t->data.data() + static_cast<size_t>(r) * static_cast<size_t>(t->cols);
                    std::copy_n(tr, t->cols, yr + coff);
                    coff += t->cols;
                }
            }
            c.slots[node.out] = std::move(y);
        }
    }

    void op_REPEAT(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        if (node.attr.nd_rank > 0) {
            const int rk = std::min(8, node.attr.nd_rank);
            const auto in_sh = x.eff_shape();
            const int nd_in  = static_cast<int>(in_sh.size());
            const size_t total = x.numel();

            Grid3D ig{};
            if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
                ig = git->second;
            } else if (auto git2 = c.slot_grid_3d.find("inputs");
                       git2 != c.slot_grid_3d.end() && git2->second.valid() &&
                       git2->second.t * git2->second.h * git2->second.w == x.rows) {
                ig = git2->second;
            }
            int T = ig.valid() ? ig.t : ((node.attr.in_t > 0) ? node.attr.in_t : 1);
            int H = ig.valid() ? ig.h : node.attr.in_h;
            int W = ig.valid() ? ig.w : node.attr.in_w;
            if (H <= 0 || W <= 0) {
                const int hw = std::max(1, x.rows / std::max(1, T));
                if (H <= 0 && W <= 0) {
                    H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw)))));
                    W = std::max(1, hw / H);
                } else if (H <= 0) H = std::max(1, hw / W);
                else if (W <= 0)   W = std::max(1, hw / H);
            }
            const int N_batch = (nd_in >= 5) ? in_sh[0] : std::max(1, x.rows / std::max(1, T * H * W));
            auto decode_grid = [&](int32_t d) -> int {
                if (d <= -4001) return N_batch * (-4000 - d);
                if (d <= -3001) return W * (-3000 - d);
                if (d <= -2001) return H * (-2000 - d);
                if (d <= -1001) return T * (-1000 - d);
                return d;
            };
            std::vector<int> target;
            if (node.attr.nd_dims[0] == 0) {
                bool has_neg1 = false;
                for (int ri = 1; ri < rk; ++ri) if (node.attr.nd_dims[ri] == -1) has_neg1 = true;
                if (has_neg1) {
                    for (int li = 0; li < nd_in - 1; ++li) target.push_back(in_sh[static_cast<size_t>(li)]);
                    int64_t known = 1; int neg_pos = -1;
                    for (int ri = 1; ri < rk; ++ri) {
                        int v = decode_grid(node.attr.nd_dims[ri]);
                        if (v == -1) { neg_pos = static_cast<int>(target.size()); target.push_back(1); }
                        else         { known *= std::max(1, v); target.push_back(v); }
                    }
                    if (neg_pos >= 0) target[static_cast<size_t>(neg_pos)] = static_cast<int>(in_sh.back() / std::max<int64_t>(1, known));
                } else {
                    int64_t tail_prod = 1;
                    for (int ri = 1; ri < rk; ++ri) tail_prod *= std::max(1, decode_grid(node.attr.nd_dims[ri]));
                    int p = nd_in - 1;
                    if (nd_in >= 1 && in_sh.back() == tail_prod) {
                        p = nd_in - 1;
                    } else {
                        int64_t suf = 1; p = nd_in;
                        for (int k = nd_in - 1; k >= 0; --k) {
                            suf *= in_sh[static_cast<size_t>(k)];
                            if (suf == tail_prod) { p = k; break; }
                        }
                    }
                    for (int li = 0; li < p; ++li) target.push_back(in_sh[static_cast<size_t>(li)]);
                    for (int ri = 1; ri < rk; ++ri) target.push_back(decode_grid(node.attr.nd_dims[ri]));
                }
            } else {
                int neg_pos = -1; int64_t known = 1;
                for (int ri = 0; ri < rk; ++ri) {
                    int v = decode_grid(node.attr.nd_dims[ri]);
                    if (v == -1) { neg_pos = ri; target.push_back(1); }
                    else         { known *= std::max(1, v); target.push_back(v); }
                }
                if (neg_pos >= 0) target[static_cast<size_t>(neg_pos)] = static_cast<int>(static_cast<int64_t>(total) / std::max<int64_t>(1, known));
            }
            const int out_c = target.back();
            const int out_r = std::max(1, static_cast<int>(total / static_cast<size_t>(std::max(1, out_c))));
            Tensor2D y{out_c, out_r, std::vector<float>(x.cptr(), x.cptr() + total)};
            if (target.size() != 2u) y.nd_shape = target;
            if (nd_in == 5 && target.size() <= 3u) {
                c.slot_grid_3d[node.out] = Grid3D{in_sh[1], in_sh[2], in_sh[3]};
            } else if (target.size() == 5u) {
                c.slot_grid_3d[node.out] = Grid3D{target[1], target[2], target[3]};
            } else if (ig.valid()) {
                c.slot_grid_3d[node.out] = ig;
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        const int rep  = node.attr.repeats;
        const int rdim = node.attr.reshape_dim;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);

        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != x.cols)) {
            const int tot = static_cast<int>(x.data.size());
            const int out_r = std::max(1, tot / rdim);
            c.slots[node.out] = Tensor2D{rdim, out_r, x.data};
            return;
        }
        const int k = std::max(1, rep);
        if (axis0) {
            Tensor2D y{x.cols, x.rows * k, std::vector<float>(x.data.size() * static_cast<size_t>(k), 0.0f)};
            for (int t = 0; t < k; ++t) {
                std::copy(x.data.begin(), x.data.end(), y.data.begin() + static_cast<std::ptrdiff_t>(t * x.data.size()));
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        if (rdim > 0 && k > 1 && (x.cols % rdim) == 0) {
            const int n_blk = x.cols / rdim;
            const int out_c = x.cols * k;
            Tensor2D y{out_c, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(out_c), 0.0f)};
            for (int r = 0; r < x.rows; ++r) {
                const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
                float* yr       = y.data.data() + static_cast<size_t>(r) * out_c;
                for (int b = 0; b < n_blk; ++b) {
                    for (int t = 0; t < k; ++t) {
                        std::copy_n(xr + b * rdim, rdim, yr + (b * k + t) * rdim);
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }
        const int out_c = x.cols * k;
        Tensor2D y{out_c, x.rows, std::vector<float>(static_cast<size_t>(x.rows) * static_cast<size_t>(out_c), 0.0f)};
        for (int r = 0; r < x.rows; ++r) {
            const float* xr = x.data.data() + static_cast<size_t>(r) * x.cols;
            float* yr       = y.data.data() + static_cast<size_t>(r) * out_c;
            for (int t = 0; t < k; ++t) {
                std::copy_n(xr, x.cols, yr + t * x.cols);
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_WHERE(const OpNode& node, ExecCtx& c) {
        const auto& cond = c.slots.at(node.in0);
        const Tensor2D* tv = node.in1.empty() ? nullptr : &c.slots.at(node.in1);
        const Tensor2D* fv = node.in2.empty() ? nullptr : &c.slots.at(node.in2);
        const int out_r = std::max({cond.rows, tv ? tv->rows : 1, fv ? fv->rows : 1});
        const int out_c = std::max({cond.cols, tv ? tv->cols : 1, fv ? fv->cols : 1});
        Tensor2D y{out_c, out_r, std::vector<float>(static_cast<size_t>(out_r) * static_cast<size_t>(out_c), 0.0f)};
        for (int r = 0; r < out_r; ++r) {
            for (int col = 0; col < out_c; ++col) {
                const float cv = cond.data[static_cast<size_t>(cond.rows == 1 ? 0 : r) * cond.cols + (cond.cols == 1 ? 0 : col)];
                const float a  = tv ? tv->data[static_cast<size_t>(tv->rows == 1 ? 0 : r) * tv->cols + (tv->cols == 1 ? 0 : col)]
                                    : node.attr.scalar;
                const float b  = fv ? fv->data[static_cast<size_t>(fv->rows == 1 ? 0 : r) * fv->cols + (fv->cols == 1 ? 0 : col)]
                                    : node.attr.scalar;
                y.data[static_cast<size_t>(r) * out_c + col] = (cv > 0.0f) ? a : b;
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_CONV2D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0); // [N * H * W, C_in]
        const auto& w = weights_.at(node.weight);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;

        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        Grid3D in_g{};
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            in_g = git->second;
            if (H_in <= 0 && W_in <= 0) {
                H_in = in_g.h;
                W_in = in_g.w;
            }
        }
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
            W_in = std::max(1, x.rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / H_in);
        }
        const int N      = std::max(1, x.rows / std::max(1, H_in * W_in));
        const int C_in   = x.cols;
        const int groups = std::max(1, node.attr.groups);
        const int cin_g  = std::max(1, C_in / groups);
        int w_cin = cin_g, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = w.rows;

        if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end()) {
            const auto& d = it->second;
            if (d.size() == 4) {
                w_cin = static_cast<int>(d[0]);
                if (KH <= 0) KH = static_cast<int>(d[1]);
                if (KW <= 0) KW = static_cast<int>(d[2]);
                C_out = static_cast<int>(d[3]);
            } else if (d.size() == 3) {
                w_cin = static_cast<int>(d[0]);
                C_out = static_cast<int>(d[2]);
                const int kk = static_cast<int>(d[1]);
                if (KH <= 0 && KW <= 0) {
                    KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                     : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                    KW = std::max(1, kk / KH);
                } else if (KH <= 0) KH = std::max(1, kk / KW);
                else if (KW <= 0) KW = std::max(1, kk / KH);
            } else if (d.size() == 2) {
                C_out = static_cast<int>(d[1]);
                const int kk = std::max(1, static_cast<int>(d[0]) / std::max(1, cin_g));
                if (KH <= 0 && KW <= 0) {
                    KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                     : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                    KW = std::max(1, kk / KH);
                } else if (KH <= 0) KH = std::max(1, kk / KW);
                else if (KW <= 0) KW = std::max(1, kk / KH);
            }
        }
        if (KH <= 0) KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
        if (KW <= 0) KW = (node.attr.kernel_size > 0) ? node.attr.kernel_size : KH;

        const int st    = std::max(1, node.attr.stride);
        const int pad   = std::max(0, node.attr.padding);
        const int dil   = std::max(1, node.attr.dilation);
        const int eff_h = (KH - 1) * dil + 1;
        const int eff_w = (KW - 1) * dil + 1;
        const int H_out = std::max(1, (H_in + 2 * pad - eff_h) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - eff_w) / st + 1);
        const int cout_g = std::max(1, C_out / groups);
        const int c_lim  = std::min(w_cin, cin_g);

        Tensor2D y{C_out, N * H_out * W_out,
                   std::vector<float>(static_cast<size_t>(N) * H_out * W_out * C_out, 0.0f)};
        for (int n = 0; n < N; ++n) {
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    float* yrow = y.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C_out;
                    for (int oc = 0; oc < C_out; ++oc) {
                        const int g = std::min(groups - 1, oc / cout_g);
                        float acc = b ? b->data[static_cast<size_t>(oc)] : 0.0f;
                        const float* w_oc = w.data.data() + static_cast<size_t>(oc) * KH * KW * w_cin;
                        for (int kh = 0; kh < KH; ++kh) {
                            const int ih = oh * st - pad + kh * dil;
                            if (ih < 0 || ih >= H_in) continue;
                            for (int kw = 0; kw < KW; ++kw) {
                                const int iw = ow * st - pad + kw * dil;
                                if (iw < 0 || iw >= W_in) continue;
                                const float* xrow = x.data.data() +
                                                    (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C_in +
                                                    g * cin_g;
                                const float* wk = w_oc + (static_cast<size_t>(kh) * KW + kw) * w_cin;
                                for (int ci = 0; ci < c_lim; ++ci) acc += xrow[ci] * wk[ci];
                            }
                        }
                        yrow[oc] = acc;
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
        if (in_g.valid()) {
            c.slot_grid_3d[node.out] = Grid3D{in_g.t, H_out, W_out};
        }
    }

    void op_GROUP_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const Tensor2D* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const Tensor2D* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps   = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
        const int C       = x.cols;
        int G             = (node.attr.groups > 0) ? node.attr.groups : 32;
        if (G > C || (C % G) != 0) {
            G = std::min(G, C);
            while (G > 1 && (C % G) != 0) --G;
        }
        const int cpg = std::max(1, C / G);

        int spatial = 1;
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            const int sp = git->second.t * git->second.h * git->second.w;
            if (sp > 0 && (x.rows % sp) == 0) spatial = sp;
        } else if (node.attr.in_h > 0 || node.attr.in_w > 0) {
            const int H = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, x.rows / node.attr.in_w);
            const int W = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, x.rows / node.attr.in_h);
            const int sp = H * W;
            if (sp > 0 && (x.rows % sp) == 0) spatial = sp;
        }
        const int N = std::max(1, x.rows / spatial);
        const int g_elems = spatial * cpg;

        Tensor2D y{C, x.rows, std::vector<float>(x.data.size(), 0.0f)};
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < G; ++g) {
                const int c_start = g * cpg;
                double mean = 0.0;
                for (int s = 0; s < spatial; ++s) {
                    const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    for (int ci = 0; ci < cpg; ++ci) mean += xr[ci];
                }
                mean /= static_cast<double>(g_elems);
                double var = 0.0;
                for (int s = 0; s < spatial; ++s) {
                    const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    for (int ci = 0; ci < cpg; ++ci) {
                        double d = xr[ci] - mean;
                        var += d * d;
                    }
                }
                const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(g_elems)) + eps);
                for (int s = 0; s < spatial; ++s) {
                    const float* xr = x.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    float* yr       = y.data.data() + static_cast<size_t>(n * spatial + s) * C + c_start;
                    for (int ci = 0; ci < cpg; ++ci) {
                        float v = static_cast<float>(xr[ci] - mean) * inv_std;
                        const int ch = c_start + ci;
                        if (w && static_cast<size_t>(ch) < w->data.size()) v *= w->data[static_cast<size_t>(ch)];
                        if (b && static_cast<size_t>(ch) < b->data.size()) v += b->data[static_cast<size_t>(ch)];
                        yr[ci] = v;
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_SPATIAL_2D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        Grid3D in_g{};
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            in_g = git->second;
            if (H_in <= 0 && W_in <= 0) {
                H_in = in_g.h;
                W_in = in_g.w;
            }
        }
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
            W_in = std::max(1, x.rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / H_in);
        }
        const int N = std::max(1, x.rows / std::max(1, H_in * W_in));
        const int C = x.cols;

        if (node.attr.spatial_mode == 2) {
            const int sf    = std::max(1, node.attr.scale_factor);
            const int H_out = H_in * sf;
            const int W_out = W_in * sf;
            Tensor2D y{C, N * H_out * W_out,
                       std::vector<float>(static_cast<size_t>(N) * H_out * W_out * C, 0.0f)};
            for (int n = 0; n < N; ++n) {
                for (int oh = 0; oh < H_out; ++oh) {
                    const int ih = oh / sf;
                    for (int ow = 0; ow < W_out; ++ow) {
                        const int iw = ow / sf;
                        const float* xr = x.data.data() + (static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C;
                        float* yr       = y.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C;
                        std::copy_n(xr, C, yr);
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }

        const int kh    = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
        const int kw    = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
        const int st    = std::max(1, node.attr.stride);
        const int pad   = std::max(0, node.attr.padding);
        const int H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
        const bool is_max = (node.attr.spatial_mode == 1);

        Tensor2D y{C, N * H_out * W_out,
                   std::vector<float>(static_cast<size_t>(N) * H_out * W_out * C, 0.0f)};
        for (int n = 0; n < N; ++n) {
            for (int oh = 0; oh < H_out; ++oh) {
                for (int ow = 0; ow < W_out; ++ow) {
                    float* yr = y.data.data() + (static_cast<size_t>(n) * H_out * W_out + oh * W_out + ow) * C;
                    for (int ch = 0; ch < C; ++ch) {
                        float acc = is_max ? -1e30f : 0.0f;
                        int   cnt = 0;
                        for (int dy = 0; dy < kh; ++dy) {
                            const int ih = oh * st - pad + dy;
                            if (ih < 0 || ih >= H_in) continue;
                            for (int dx = 0; dx < kw; ++dx) {
                                const int iw = ow * st - pad + dx;
                                if (iw < 0 || iw >= W_in) continue;
                                const float v = x.data[(static_cast<size_t>(n) * H_in * W_in + ih * W_in + iw) * C + ch];
                                if (is_max) acc = std::max(acc, v);
                                else        acc += v;
                                ++cnt;
                            }
                        }
                        yr[ch] = is_max ? (cnt > 0 ? acc : 0.0f) : (cnt > 0 ? acc / static_cast<float>(cnt) : 0.0f);
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_TOPK(const OpNode& node, ExecCtx& c) {
        const auto& scores = c.slots.at(node.in0);
        const int rows     = scores.rows;
        const int E        = scores.cols;
        const int K        = std::clamp(node.attr.top_k, 1, std::max(1, E));
        Tensor2D probs{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        Tensor2D inds{K, rows, std::vector<float>(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0f)};
        for (int r = 0; r < rows; ++r) {
            topk_select_row(scores.data.data() + static_cast<size_t>(r) * static_cast<size_t>(E),
                            E, K, node.attr.norm_topk, node.attr.routed_scale,
                            probs.data.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                            inds.data.data()  + static_cast<size_t>(r) * static_cast<size_t>(K));
        }
        c.slots[node.out] = std::move(probs);
        const std::string idx_out = !node.out2.empty()
                                        ? node.out2
                                        : (!node.extra_outs.empty() ? node.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots[idx_out] = std::move(inds);
        }
    }

    static bool resolve_moe_3d_gate_layout(const std::vector<int64_t>& dims,
                                           int                         D,
                                           int                         attr_e,
                                           int&                        out_E,
                                           int&                        out_FF,
                                           bool&                       out_is_gguf) {
        if (dims.size() != 3) return false;
        const int d0 = static_cast<int>(dims[0]);
        const int d1 = static_cast<int>(dims[1]);
        const int d2 = static_cast<int>(dims[2]);
        const bool match_gguf = (d0 == D) && (attr_e <= 0 || d2 == attr_e);
        const bool match_lead = (d1 == D) && (attr_e <= 0 || d0 == attr_e);
        if (match_gguf && (!match_lead || (d2 == attr_e && d1 != D) || (attr_e <= 0 && d1 != D))) {
            out_E       = d2;
            out_FF      = d1;
            out_is_gguf = true;
            return true;
        }
        if (match_lead) {
            out_E       = d0;
            out_FF      = d2;
            out_is_gguf = false;
            return true;
        }
        out_E       = d2;
        out_FF      = d1;
        out_is_gguf = true;
        return true;
    }

    static bool resolve_moe_3d_down_layout(const std::vector<int64_t>& dims,
                                           int                         E,
                                           int                         FF,
                                           int                         D) {
        if (dims.size() != 3) return true;
        if (dims[0] == FF && dims[1] == D && dims[2] == E) return true;
        if (dims[0] == E && dims[1] == FF && dims[2] == D) return false;
        return dims[2] == E;
    }

    static inline float moe_act_apply(float g, float u, int act_mode) noexcept {
        switch (act_mode) {
            case 0:
                return (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * u;
            case 1: {
                const float gelu = 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
                return gelu * u;
            }
            case 2:
                return 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
            case 3:
                return g > 0.0f ? g : 0.0f;
            default:
                return (g / (1.0f + std::exp(-std::clamp(g, -80.0f, 80.0f)))) * u;
        }
    }

    void op_MOE_DISPATCH(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0);
        const auto& probs = c.slots.at(node.in1);
        const auto& inds  = c.slots.at(node.in2);
        const int T       = x.rows;
        const int D       = x.cols;
        const int K       = std::min(probs.cols, inds.cols);
        const int act     = node.attr.moe_act;
        const bool gated  = (act == 0 || act == 1);

        int E = node.attr.n_experts;
        int FF = 0;
        const Tensor2D* w_gate3 = nullptr;
        const Tensor2D* w_up3   = nullptr;
        const Tensor2D* w_down3 = nullptr;
        bool gate_gguf = true, up_gguf = true, down_gguf = true;
        bool packed_gu = false;
        std::vector<const Tensor2D*>    exp_gate, exp_up, exp_down;
        std::vector<const QuantWeight*> exp_qgate, exp_qup, exp_qdown;

        if (node.cache_refs.size() >= 2) {
            w_gate3 = find_weight(node.weight);
            w_up3   = node.cache_refs[0].empty() ? nullptr : find_weight(node.cache_refs[0]);
            w_down3 = find_weight(node.cache_refs[1]);
            if (w_gate3 && weight_shapes_.count(node.weight)) {
                resolve_moe_3d_gate_layout(weight_shapes_.at(node.weight), D, E, E, FF, gate_gguf);
            }
            if (w_up3 && weight_shapes_.count(node.cache_refs[0])) {
                int tmp_e = E, tmp_ff = FF;
                resolve_moe_3d_gate_layout(weight_shapes_.at(node.cache_refs[0]), D, E, tmp_e, tmp_ff, up_gguf);
            }
            if (w_down3 && weight_shapes_.count(node.cache_refs[1])) {
                down_gguf = resolve_moe_3d_down_layout(weight_shapes_.at(node.cache_refs[1]), E, FF, D);
            }
        } else {
            const std::string& pfx = node.weight;
            auto try_packed3 = [&](const std::string& gk, const std::string& uk, const std::string& dk) -> bool {
                const Tensor2D* gw = find_weight(gk);
                const Tensor2D* dw = find_weight(dk);
                if (!gw || !dw) return false;
                w_gate3 = gw;
                w_up3   = find_weight(uk);
                w_down3 = dw;
                if (weight_shapes_.count(gk)) {
                    resolve_moe_3d_gate_layout(weight_shapes_.at(gk), D, E, E, FF, gate_gguf);
                }
                if (w_up3 && weight_shapes_.count(uk)) {
                    int tmp_e = E, tmp_ff = FF;
                    resolve_moe_3d_gate_layout(weight_shapes_.at(uk), D, E, tmp_e, tmp_ff, up_gguf);
                }
                if (weight_shapes_.count(dk)) {
                    down_gguf = resolve_moe_3d_down_layout(weight_shapes_.at(dk), E, FF, D);
                }
                return true;
            };
            if (!try_packed3(pfx + ".gate_proj.weight", pfx + ".up_proj.weight", pfx + ".down_proj.weight") &&
                !try_packed3(pfx + ".switch_mlp.gate_proj.weight", pfx + ".switch_mlp.up_proj.weight", pfx + ".switch_mlp.down_proj.weight")) {
                const std::string gu_k = pfx + ".gate_up_proj.weight";
                const std::string dn_k = pfx + ".down_proj.weight";
                if (const Tensor2D* guw = find_weight(gu_k); guw && find_weight(dn_k)) {
                    w_gate3   = guw;
                    w_up3     = guw;
                    w_down3   = find_weight(dn_k);
                    packed_gu = true;
                    int ff2   = 0;
                    if (weight_shapes_.count(gu_k)) {
                        resolve_moe_3d_gate_layout(weight_shapes_.at(gu_k), D, E, E, ff2, gate_gguf);
                        up_gguf = gate_gguf;
                        FF = ff2 / 2;
                    }
                    if (weight_shapes_.count(dn_k)) {
                        down_gguf = resolve_moe_3d_down_layout(weight_shapes_.at(dn_k), E, FF, D);
                    }
                } else {
                    const int max_probe = (E > 0) ? E : 1024;
                    for (int e = 0; e < max_probe; ++e) {
                        const std::string es = std::to_string(e);
                        const std::string k_g1 = pfx + ".experts." + es + ".gate_proj.weight";
                        const std::string k_u1 = pfx + ".experts." + es + ".up_proj.weight";
                        const std::string k_d1 = pfx + ".experts." + es + ".down_proj.weight";
                        const std::string k_g2 = pfx + ".ffn_gate." + es + ".weight";
                        const std::string k_u2 = pfx + ".ffn_up." + es + ".weight";
                        const std::string k_d2 = pfx + ".ffn_down." + es + ".weight";
                        const Tensor2D*    gw  = find_weight(k_g1);
                        const Tensor2D*    uw  = find_weight(k_u1);
                        const Tensor2D*    dw  = find_weight(k_d1);
                        const QuantWeight* qgw = find_qweight(k_g1);
                        const QuantWeight* quw = find_qweight(k_u1);
                        const QuantWeight* qdw = find_qweight(k_d1);
                        if (!gw && !qgw) {
                            gw  = find_weight(k_g2);
                            uw  = find_weight(k_u2);
                            dw  = find_weight(k_d2);
                            qgw = find_qweight(k_g2);
                            quw = find_qweight(k_u2);
                            qdw = find_qweight(k_d2);
                        }
                        if ((!gw && !qgw) || (!dw && !qdw)) break;
                        exp_gate.push_back(gw);
                        exp_up.push_back(uw);
                        exp_down.push_back(dw);
                        exp_qgate.push_back(qgw);
                        exp_qup.push_back(quw);
                        exp_qdown.push_back(qdw);
                        if (FF <= 0) FF = gw ? gw->rows : qgw->rows;
                    }
                    E = static_cast<int>(exp_gate.size());
                }
            }
        }

        if (E <= 0 || FF <= 0 || T <= 0 || K <= 0) {
            c.slots[node.out] = Tensor2D{D, T, std::vector<float>(static_cast<size_t>(T) * static_cast<size_t>(D), 0.0f)};
            return;
        }

        auto dot_gate = [&](int e, int ff, const float* xr) -> float {
            if (!exp_qgate.empty() && exp_qgate[static_cast<size_t>(e)]) {
                const auto* qw = exp_qgate[static_cast<size_t>(e)];
                return cpu_quant_detail::dot_quant_row(qw->dtype,
                                                       qw->data_ptr() + static_cast<size_t>(ff) * qw->row_bytes,
                                                       qw->mlx_affine, static_cast<size_t>(ff), xr, D);
            }
            if (!exp_gate.empty() && exp_gate[static_cast<size_t>(e)]) {
                const float* wr = exp_gate[static_cast<size_t>(e)]->data.data() + static_cast<size_t>(ff) * static_cast<size_t>(D);
                return cpu_quant_detail::dot_f32(wr, xr, D);
            }
            if (gate_gguf) {
                const int stride_ff = packed_gu ? (2 * FF) : FF;
                const float* wr = w_gate3->data.data() + (static_cast<size_t>(e) * static_cast<size_t>(stride_ff) + static_cast<size_t>(ff)) * static_cast<size_t>(D);
                return cpu_quant_detail::dot_f32(wr, xr, D);
            }
            float acc = 0.0f;
            const size_t base = static_cast<size_t>(ff) * static_cast<size_t>(D) * static_cast<size_t>(E) + static_cast<size_t>(e);
            for (int i = 0; i < D; ++i) acc += xr[i] * w_gate3->data[base + static_cast<size_t>(i) * static_cast<size_t>(E)];
            return acc;
        };
        auto dot_up = [&](int e, int ff, const float* xr) -> float {
            if (!gated) return 1.0f;
            if (!exp_qup.empty() && exp_qup[static_cast<size_t>(e)]) {
                const auto* qw = exp_qup[static_cast<size_t>(e)];
                return cpu_quant_detail::dot_quant_row(qw->dtype,
                                                       qw->data_ptr() + static_cast<size_t>(ff) * qw->row_bytes,
                                                       qw->mlx_affine, static_cast<size_t>(ff), xr, D);
            }
            if (!exp_up.empty() && exp_up[static_cast<size_t>(e)]) {
                const float* wr = exp_up[static_cast<size_t>(e)]->data.data() + static_cast<size_t>(ff) * static_cast<size_t>(D);
                return cpu_quant_detail::dot_f32(wr, xr, D);
            }
            if (w_up3) {
                const int off_ff    = packed_gu ? (FF + ff) : ff;
                const int stride_ff = packed_gu ? (2 * FF) : FF;
                if (up_gguf) {
                    const float* wr = w_up3->data.data() + (static_cast<size_t>(e) * static_cast<size_t>(stride_ff) + static_cast<size_t>(off_ff)) * static_cast<size_t>(D);
                    return cpu_quant_detail::dot_f32(wr, xr, D);
                }
                float acc = 0.0f;
                const size_t base = static_cast<size_t>(off_ff) * static_cast<size_t>(D) * static_cast<size_t>(E) + static_cast<size_t>(e);
                for (int i = 0; i < D; ++i) acc += xr[i] * w_up3->data[base + static_cast<size_t>(i) * static_cast<size_t>(E)];
                return acc;
            }
            return 1.0f;
        };
        auto dot_down = [&](int e, int d_out, const float* hr) -> float {
            if (!exp_qdown.empty() && exp_qdown[static_cast<size_t>(e)]) {
                const auto* qw = exp_qdown[static_cast<size_t>(e)];
                return cpu_quant_detail::dot_quant_row(qw->dtype,
                                                       qw->data_ptr() + static_cast<size_t>(d_out) * qw->row_bytes,
                                                       qw->mlx_affine, static_cast<size_t>(d_out), hr, FF);
            }
            if (!exp_down.empty() && exp_down[static_cast<size_t>(e)]) {
                const float* wr = exp_down[static_cast<size_t>(e)]->data.data() + static_cast<size_t>(d_out) * static_cast<size_t>(FF);
                return cpu_quant_detail::dot_f32(wr, hr, FF);
            }
            if (down_gguf) {
                const float* wr = w_down3->data.data() + (static_cast<size_t>(e) * static_cast<size_t>(D) + static_cast<size_t>(d_out)) * static_cast<size_t>(FF);
                return cpu_quant_detail::dot_f32(wr, hr, FF);
            }
            float acc = 0.0f;
            const size_t base = static_cast<size_t>(d_out) * static_cast<size_t>(FF) * static_cast<size_t>(E) + static_cast<size_t>(e);
            for (int f = 0; f < FF; ++f) acc += hr[f] * w_down3->data[base + static_cast<size_t>(f) * static_cast<size_t>(E)];
            return acc;
        };

        Tensor2D out{D, T, std::vector<float>(static_cast<size_t>(T) * static_cast<size_t>(D), 0.0f)};

        if (!node.attr.moe_grouped_gemm) {
            auto& pool = CpuThreadPool::instance();
            std::vector<float> h_tmp(static_cast<size_t>(FF), 0.0f);
            for (int t = 0; t < T; ++t) {
                const float* xr = x.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
                float*       yr = out.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
                for (int k = 0; k < K; ++k) {
                    const int   e = std::clamp(static_cast<int>(std::lround(inds.data[static_cast<size_t>(t) * static_cast<size_t>(inds.cols) + static_cast<size_t>(k)])), 0, E - 1);
                    const float w = probs.data[static_cast<size_t>(t) * static_cast<size_t>(probs.cols) + static_cast<size_t>(k)];
                    if (pool.num_threads() > 1 && static_cast<int64_t>(FF) * D >= 32768) {
                        const int64_t gf = std::max<int64_t>(1, FF / std::max(1, pool.num_threads() * 4));
                        pool.parallel_for(0, FF, gf, [&](int64_t fb, int64_t fe) {
                            for (int f = static_cast<int>(fb); f < static_cast<int>(fe); ++f) {
                                h_tmp[static_cast<size_t>(f)] = moe_act_apply(dot_gate(e, f, xr), dot_up(e, f, xr), act);
                            }
                        });
                        const int64_t gd = std::max<int64_t>(1, D / std::max(1, pool.num_threads() * 4));
                        pool.parallel_for(0, D, gd, [&](int64_t db, int64_t de) {
                            for (int d = static_cast<int>(db); d < static_cast<int>(de); ++d) {
                                yr[d] += w * dot_down(e, d, h_tmp.data());
                            }
                        });
                    } else {
                        for (int f = 0; f < FF; ++f) {
                            const float gv = dot_gate(e, f, xr);
                            const float uv = dot_up(e, f, xr);
                            h_tmp[static_cast<size_t>(f)] = moe_act_apply(gv, uv, act);
                        }
                        for (int d = 0; d < D; ++d) {
                            yr[d] += w * dot_down(e, d, h_tmp.data());
                        }
                    }
                }
            }
            c.slots[node.out] = std::move(out);
            return;
        }

        const int block_m = std::max(1, node.attr.moe_block_m);
        std::vector<int> cnt(static_cast<size_t>(E), 0);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = std::clamp(static_cast<int>(std::lround(inds.data[static_cast<size_t>(t) * static_cast<size_t>(inds.cols) + static_cast<size_t>(k)])), 0, E - 1);
                cnt[static_cast<size_t>(e)] += 1;
            }
        }

        std::vector<int> bucket_start(static_cast<size_t>(E), 0);
        std::vector<int> tile_expert;
        int m_padded = 0;
        for (int e = 0; e < E; ++e) {
            bucket_start[static_cast<size_t>(e)] = m_padded;
            if (cnt[static_cast<size_t>(e)] > 0) {
                const int n_tiles = (cnt[static_cast<size_t>(e)] + block_m - 1) / block_m;
                for (int ti = 0; ti < n_tiles; ++ti) tile_expert.push_back(e);
                m_padded += n_tiles * block_m;
            }
        }

        std::vector<int>   write_cursor = bucket_start;
        std::vector<int>   bucket_tok(static_cast<size_t>(m_padded), -1);
        std::vector<int>   inv_pos(static_cast<size_t>(T) * static_cast<size_t>(K), 0);
        std::vector<float> x_bucket(static_cast<size_t>(m_padded) * static_cast<size_t>(D), 0.0f);

        for (int t = 0; t < T; ++t) {
            const float* xr = x.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
            for (int k = 0; k < K; ++k) {
                const int e   = std::clamp(static_cast<int>(std::lround(inds.data[static_cast<size_t>(t) * static_cast<size_t>(inds.cols) + static_cast<size_t>(k)])), 0, E - 1);
                const int pos = write_cursor[static_cast<size_t>(e)]++;
                bucket_tok[static_cast<size_t>(pos)] = t;
                inv_pos[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = pos;
                std::copy_n(xr, D, x_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D));
            }
        }

        std::vector<float> h_bucket(static_cast<size_t>(m_padded) * static_cast<size_t>(FF), 0.0f);
        const int num_tiles = static_cast<int>(tile_expert.size());
        for (int ti = 0; ti < num_tiles; ++ti) {
            const int e        = tile_expert[static_cast<size_t>(ti)];
            const int row_base = ti * block_m;
            for (int r = 0; r < block_m; ++r) {
                const int pos = row_base + r;
                if (bucket_tok[static_cast<size_t>(pos)] < 0) continue;
                const float* xr = x_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
                float*       hr = h_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
                for (int f = 0; f < FF; ++f) {
                    const float gv = dot_gate(e, f, xr);
                    const float uv = dot_up(e, f, xr);
                    hr[f] = moe_act_apply(gv, uv, act);
                }
            }
        }

        std::vector<float> y_bucket(static_cast<size_t>(m_padded) * static_cast<size_t>(D), 0.0f);
        for (int ti = 0; ti < num_tiles; ++ti) {
            const int e        = tile_expert[static_cast<size_t>(ti)];
            const int row_base = ti * block_m;
            for (int r = 0; r < block_m; ++r) {
                const int pos = row_base + r;
                if (bucket_tok[static_cast<size_t>(pos)] < 0) continue;
                const float* hr = h_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(FF);
                float*       yr = y_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) {
                    yr[d] = dot_down(e, d, hr);
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            float* yr = out.data.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
            for (int k = 0; k < K; ++k) {
                const float w   = probs.data[static_cast<size_t>(t) * static_cast<size_t>(probs.cols) + static_cast<size_t>(k)];
                const int   pos = inv_pos[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                const float* yb = y_bucket.data() + static_cast<size_t>(pos) * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) yr[d] += w * yb[d];
            }
        }
        c.slots[node.out] = std::move(out);
    }

    void op_CONV3D(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0); // [B * T * H * W, C_in]
        const auto& w     = weights_.at(node.weight);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;

        int T_in = node.attr.in_t;
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            if (T_in <= 0) T_in = git->second.t;
            if (H_in <= 0) H_in = git->second.h;
            if (W_in <= 0) W_in = git->second.w;
        }
        if (T_in <= 0) T_in = 1;
        if (H_in <= 0 && W_in <= 0) {
            const int hw = std::max(1, x.rows / T_in);
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw)))));
            W_in = std::max(1, hw / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / std::max(1, T_in * W_in));
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / std::max(1, T_in * H_in));
        }
        const int B    = std::max(1, x.rows / std::max(1, T_in * H_in * W_in));
        const int C_in = x.cols;
        const int groups = std::max(1, node.attr.groups);
        const int cin_g  = std::max(1, C_in / groups);

        int w_cin = cin_g, KT = node.attr.kernel_t, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = w.rows;
        if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end()) {
            const auto& d = it->second;
            if (d.size() == 5u) {
                w_cin = static_cast<int>(d[0]);
                if (KW <= 0) KW = static_cast<int>(d[1]);
                if (KH <= 0) KH = static_cast<int>(d[2]);
                if (KT <= 0) KT = static_cast<int>(d[3]);
                C_out = static_cast<int>(d[4]);
            }
        }
        if (KT <= 0) KT = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
        if (KH <= 0) KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
        if (KW <= 0) KW = (node.attr.kernel_size > 0) ? node.attr.kernel_size : KH;

        const int st = std::max(1, node.attr.stride_t);
        const int sh = (node.attr.stride_h > 1 || node.attr.stride <= 1) ? std::max(1, node.attr.stride_h) : node.attr.stride;
        const int sw = (node.attr.stride_w > 1 || node.attr.stride <= 1) ? std::max(1, node.attr.stride_w) : node.attr.stride;
        const int dil = std::max(1, node.attr.dilation);

        int pt_f = node.attr.pad_t, pt_b = node.attr.pad_t;
        int ph_t = node.attr.pad_h, ph_b = node.attr.pad_h;
        int pw_l = node.attr.pad_w, pw_r = node.attr.pad_w;
        if (node.attr.padding > 0 && pt_f == 0 && ph_t == 0 && pw_l == 0) {
            pt_f = pt_b = ph_t = ph_b = pw_l = pw_r = node.attr.padding;
        }

        const int eff_t = (KT - 1) * dil + 1;
        const int eff_h = (KH - 1) * dil + 1;
        const int eff_w = (KW - 1) * dil + 1;
        const int T_out = std::max(1, (T_in + pt_f + pt_b - eff_t) / st + 1);
        const int H_out = std::max(1, (H_in + ph_t + ph_b - eff_h) / sh + 1);
        const int W_out = std::max(1, (W_in + pw_l + pw_r - eff_w) / sw + 1);
        const int cout_g = std::max(1, C_out / groups);
        const int c_lim  = std::min(w_cin, cin_g);

        Tensor2D y{C_out, B * T_out * H_out * W_out,
                   std::vector<float>(static_cast<size_t>(B) * T_out * H_out * W_out * C_out, 0.0f)};
        const int64_t total_vox = static_cast<int64_t>(B) * T_out * H_out * W_out;
        auto run_vox = [&](int64_t vb, int64_t ve) {
            for (int64_t v = vb; v < ve; ++v) {
                int ow = static_cast<int>(v % W_out);
                int64_t rem = v / W_out;
                int oh = static_cast<int>(rem % H_out);
                rem /= H_out;
                int ot = static_cast<int>(rem % T_out);
                int nb = static_cast<int>(rem / T_out);
                float* yrow = y.data.data() + static_cast<size_t>(v) * C_out;
                const float* xb = x.data.data() + static_cast<size_t>(nb) * T_in * H_in * W_in * C_in;
                for (int oc = 0; oc < C_out; ++oc) {
                    const int g = std::min(groups - 1, oc / cout_g);
                    float acc = b ? b->data[static_cast<size_t>(oc)] : 0.0f;
                    const float* w_oc = w.data.data() + static_cast<size_t>(oc) * KT * KH * KW * w_cin;
                    for (int kt = 0; kt < KT; ++kt) {
                        const int it = ot * st - pt_f + kt * dil;
                        if (it < 0 || it >= T_in) continue;
                        for (int kh = 0; kh < KH; ++kh) {
                            const int ih = oh * sh - ph_t + kh * dil;
                            if (ih < 0 || ih >= H_in) continue;
                            for (int kw = 0; kw < KW; ++kw) {
                                const int iw = ow * sw - pw_l + kw * dil;
                                if (iw < 0 || iw >= W_in) continue;
                                const float* xr = xb + ((static_cast<size_t>(it) * H_in + ih) * W_in + iw) * C_in + g * cin_g;
                                const float* wk = w_oc + ((static_cast<size_t>(kt) * KH + kh) * KW + kw) * w_cin;
                                acc += cpu_quant_detail::dot_f32(xr, wk, c_lim);
                            }
                        }
                    }
                    yrow[oc] = acc;
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && total_vox >= 4 && static_cast<int64_t>(total_vox) * C_out >= 16384) {
            pool.parallel_for(0, total_vox, std::max<int64_t>(1, total_vox / (pool.num_threads() * 4)), run_vox);
        } else {
            run_vox(0, total_vox);
        }
        c.slots[node.out]        = std::move(y);
        c.slot_grid_3d[node.out] = Grid3D{T_out, H_out, W_out};
    }

    void op_CONV_TRANSPOSE_1D(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0); // [B * L_in, C_in]
        const Tensor2D& w = !node.weight.empty() ? weights_.at(node.weight) : c.slots.at(node.in1);
        const Tensor2D* b = (!node.bias.empty() && weights_.count(node.bias)) ? &weights_.at(node.bias) : nullptr;
        const int stride = std::max(1, node.attr.stride);
        const int pad    = std::max(0, node.attr.padding);
        const int dil    = std::max(1, node.attr.dilation);
        const int groups = std::max(1, node.attr.groups);
        const int B      = (c.num_batches > 1 && (x.rows % c.num_batches) == 0) ? c.num_batches : 1;
        const int l_in   = std::max(1, x.rows / B);

        const bool shared_dw = (groups > 1 && groups == x.cols &&
                                (static_cast<int>(w.numel()) < x.cols ||
                                 (weight_shapes_.count(node.weight) && weight_shapes_.at(node.weight).size() == 1u) ||
                                 (weight_shapes_.count(node.weight) && weight_shapes_.at(node.weight).size() == 3u &&
                                  weight_shapes_.at(node.weight)[2] == 1)));
        if (shared_dw) {
            const int K     = static_cast<int>(w.numel());
            const int l_out = std::max(1, (l_in - 1) * stride - 2 * pad + dil * (K - 1) + 1);
            const int C     = x.cols;
            const float* wf = w.cptr();
            Tensor2D y{C, B * l_out, std::vector<float>(static_cast<size_t>(B * l_out) * static_cast<size_t>(C), 0.0f)};
            for (int bi = 0; bi < B; ++bi) {
                const float* xb = x.cptr() + static_cast<size_t>(bi * l_in) * C;
                float*       yb = y.data.data() + static_cast<size_t>(bi * l_out) * C;
                if (b) {
                    for (int t = 0; t < l_out; ++t) std::copy_n(b->data.data(), C, yb + static_cast<size_t>(t) * C);
                }
                for (int ti = 0; ti < l_in; ++ti) {
                    const float* xr = xb + static_cast<size_t>(ti) * C;
                    for (int ki = 0; ki < K; ++ki) {
                        const int to = ti * stride - pad + ki * dil;
                        if (to < 0 || to >= l_out) continue;
                        const float fk = wf[ki];
                        float* yr = yb + static_cast<size_t>(to) * C;
                        for (int ci = 0; ci < C; ++ci) yr[ci] += xr[ci] * fk;
                    }
                }
            }
            c.slots[node.out] = std::move(y);
            return;
        }

        int cin = x.cols, K = 1, cout_c = w.rows;
        if (!node.weight.empty()) {
            if (auto it = weight_shapes_.find(node.weight); it != weight_shapes_.end() && it->second.size() == 3u) {
                cin    = static_cast<int>(it->second[0]);
                K      = static_cast<int>(it->second[1]);
                cout_c = static_cast<int>(it->second[2]);
            } else if (w.cols > 0 && cin > 0 && (w.cols % cin) == 0) {
                K = w.cols / cin;
            }
        } else if (w.cols > 0 && cin > 0 && (w.cols % cin) == 0) {
            K = w.cols / cin;
        }
        const int l_out  = std::max(1, (l_in - 1) * stride - 2 * pad + dil * (K - 1) + 1);
        const int cin_g  = std::max(1, x.cols / groups);
        const int cout_g = std::max(1, cout_c / groups);
        const int c_lim  = std::min(cin, cin_g);

        Tensor2D y{cout_c, B * l_out, std::vector<float>(static_cast<size_t>(B * l_out) * static_cast<size_t>(cout_c), 0.0f)};
        for (int bi = 0; bi < B; ++bi) {
            const float* xb = x.data.data() + static_cast<size_t>(bi * l_in) * x.cols;
            float*       yb = y.data.data() + static_cast<size_t>(bi * l_out) * cout_c;
            if (b) {
                for (int t = 0; t < l_out; ++t) {
                    std::copy_n(b->data.data(), cout_c, yb + static_cast<size_t>(t) * cout_c);
                }
            }
            for (int ti = 0; ti < l_in; ++ti) {
                const float* xr = xb + static_cast<size_t>(ti) * x.cols;
                for (int ki = 0; ki < K; ++ki) {
                    const int to = ti * stride - pad + ki * dil;
                    if (to < 0 || to >= l_out) continue;
                    float* yr = yb + static_cast<size_t>(to) * cout_c;
                    for (int oc = 0; oc < cout_c; ++oc) {
                        const int g = std::min(groups - 1, oc / cout_g);
                        const float* wk = w.cptr() + (static_cast<size_t>(oc) * K + ki) * cin;
                        yr[oc] += cpu_quant_detail::dot_f32(xr + g * cin_g, wk, c_lim);
                    }
                }
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_PAD(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int pm  = node.attr.pad_mode; // 0=constant, 1=replicate, 2=reflect
        const float fill = node.attr.scalar;
        auto map_idx = [&](int i, int lim) -> int {
            if (i >= 0 && i < lim) return i;
            if (pm == 1) return std::clamp(i, 0, std::max(0, lim - 1));
            if (pm == 2) {
                if (lim <= 1) return 0;
                int v = i;
                while (v < 0 || v >= lim) {
                    if (v < 0) v = -v;
                    if (v >= lim) v = 2 * (lim - 1) - v;
                }
                return std::clamp(v, 0, lim - 1);
            }
            return -1;
        };

        if (node.attr.pad_rank == 3) {
            int T = node.attr.in_t, H = node.attr.in_h, W = node.attr.in_w;
            if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
                if (T <= 0) T = git->second.t;
                if (H <= 0) H = git->second.h;
                if (W <= 0) W = git->second.w;
            }
            if (T <= 0) T = 1;
            const int hw = std::max(1, x.rows / T);
            if (H <= 0 && W <= 0) {
                H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw)))));
                W = std::max(1, hw / H);
            } else if (H <= 0) H = std::max(1, hw / W);
            else if (W <= 0)   W = std::max(1, hw / H);
            const int B = std::max(1, x.rows / std::max(1, T * H * W));
            const int C = x.cols;
            const int pt_b = std::max(0, node.attr.pad_pairs[0]), pt_a = std::max(0, node.attr.pad_pairs[1]);
            const int ph_b = std::max(0, node.attr.pad_pairs[2]), ph_a = std::max(0, node.attr.pad_pairs[3]);
            const int pw_b = std::max(0, node.attr.pad_pairs[4]), pw_a = std::max(0, node.attr.pad_pairs[5]);
            const int To = T + pt_b + pt_a, Ho = H + ph_b + ph_a, Wo = W + pw_b + pw_a;
            Tensor2D y{C, B * To * Ho * Wo, std::vector<float>(static_cast<size_t>(B) * To * Ho * Wo * C, fill)};
            for (int b = 0; b < B; ++b) {
                const float* xb = x.cptr() + static_cast<size_t>(b) * T * H * W * C;
                float*       yb = y.data.data() + static_cast<size_t>(b) * To * Ho * Wo * C;
                for (int ot = 0; ot < To; ++ot) {
                    const int it = map_idx(ot - pt_b, T);
                    if (it < 0) continue;
                    for (int oh = 0; oh < Ho; ++oh) {
                        const int ih = map_idx(oh - ph_b, H);
                        if (ih < 0) continue;
                        for (int ow = 0; ow < Wo; ++ow) {
                            const int iw = map_idx(ow - pw_b, W);
                            if (iw < 0) continue;
                            std::memcpy(yb + ((static_cast<size_t>(ot) * Ho + oh) * Wo + ow) * C,
                                        xb + ((static_cast<size_t>(it) * H + ih) * W + iw) * C,
                                        static_cast<size_t>(C) * sizeof(float));
                        }
                    }
                }
            }
            c.slots[node.out]        = std::move(y);
            c.slot_grid_3d[node.out] = Grid3D{To, Ho, Wo};
            return;
        }

        const int pl = std::max(0, node.attr.pad_pairs[0]);
        const int pr = std::max(0, node.attr.pad_pairs[1]);
        const int B  = (c.num_batches > 1 && (x.rows % c.num_batches) == 0) ? c.num_batches : 1;
        const int L  = std::max(1, x.rows / B);
        const int Lo = L + pl + pr;
        const int C  = x.cols;
        Tensor2D y{C, B * Lo, std::vector<float>(static_cast<size_t>(B * Lo) * C, fill)};
        for (int b = 0; b < B; ++b) {
            const float* xb = x.cptr() + static_cast<size_t>(b * L) * C;
            float*       yb = y.data.data() + static_cast<size_t>(b * Lo) * C;
            for (int ol = 0; ol < Lo; ++ol) {
                const int il = map_idx(ol - pl, L);
                if (il < 0) continue;
                std::memcpy(yb + static_cast<size_t>(ol) * C, xb + static_cast<size_t>(il) * C, static_cast<size_t>(C) * sizeof(float));
            }
        }
        c.slots[node.out] = std::move(y);
    }

    void op_GATHER(const OpNode& node, ExecCtx& c) {
        const auto& x   = c.slots.at(node.in0);
        const auto& idx = c.slots.at(node.in1);
        const int B = (c.num_batches > 1 && (x.rows % c.num_batches) == 0 && x.rows >= c.num_batches) ? c.num_batches : 1;
        const int R = std::max(1, x.rows / B);
        const int D = x.cols;
        const int n_idx = static_cast<int>(idx.numel());
        const int L_out = (B > 1 && n_idx > 1 && (n_idx % B) == 0 && n_idx != R) ? (n_idx / B) : n_idx;
        const bool idx_per_b = (B > 1 && n_idx == B * L_out);
        Tensor2D y{D, B * L_out, std::vector<float>(static_cast<size_t>(B * L_out) * D, 0.0f)};
        for (int b = 0; b < B; ++b) {
            const float* xb = x.cptr() + static_cast<size_t>(b * R) * D;
            const float* ip = idx.cptr() + (idx_per_b ? static_cast<size_t>(b * L_out) : 0u);
            float*       yb = y.data.data() + static_cast<size_t>(b * L_out) * D;
            for (int i = 0; i < L_out; ++i) {
                const int r = std::clamp(static_cast<int>(std::lround(ip[i])), 0, R - 1);
                std::memcpy(yb + static_cast<size_t>(i) * D, xb + static_cast<size_t>(r) * D, static_cast<size_t>(D) * sizeof(float));
            }
        }
        c.slots[node.out] = std::move(y);
    }

private:
    ModelConfig                                         cfg_;
    MmapFile                                            mmap_file_;
    std::unordered_map<std::string, Tensor2D>             weights_;
    std::unordered_map<std::string, QuantWeight>          qweights_;
    std::unordered_map<std::string, std::vector<int64_t>> weight_shapes_;
    std::vector<std::string>                              weight_order_;
    std::unordered_map<std::string, CpuCacheBank>       caches_;
    std::unordered_map<std::string, std::vector<float>> adam_m_;
    std::unordered_map<std::string, std::vector<float>> adam_v_;
    int                                                 adam_step_         = 0;
    struct RopeCacheKey {
        float           rbase     = 0.0f;
        int             rope_dims = 0;
        int             n_past    = 0;
        int             rows      = 0;
        const Tensor2D* freqs     = nullptr;
        bool operator==(const RopeCacheKey& o) const noexcept {
            return rbase == o.rbase && rope_dims == o.rope_dims && n_past == o.n_past &&
                   rows == o.rows && freqs == o.freqs;
        }
    };
    struct RopeCacheKeyHash {
        size_t operator()(const RopeCacheKey& k) const noexcept {
            size_t h = std::hash<float>{}(k.rbase);
            h ^= std::hash<int>{}(k.rope_dims) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<int>{}(k.n_past)    + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<int>{}(k.rows)      + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<const void*>{}(k.freqs) + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct RopeCacheEntry {
        std::vector<float> cos_tab;
        std::vector<float> sin_tab;
    };

    bool                                                profiling_enabled_ = false;
    bool                                                sched_fuse_qkv_    = true;
    bool                                                sched_fuse_gate_up_ = true;
    std::vector<io::LoraLoadSpec>                       pending_loras_;
    io::WeightLoadHints                                 pending_weight_hints_;
    std::vector<CpuTelemetryRecord>                     telemetry_records_;
    std::unordered_map<std::string, Tensor2D>           persistent_slots_;
    std::vector<std::vector<float>>                     phys_arena_;
    cpu_quant_detail::QuantizedActQ8_1                  q8_act_;
    struct Rope3dCacheKey {
        int             L = 0, T = 0, H = 0, W = 0;
        int             d_t = 0, d_h = 0, d_w = 0;
        float           rbase = 10000.0f;
        float           scale_t = 1.0f, scale_h = 1.0f, scale_w = 1.0f;
        const Tensor2D* freqs = nullptr;
        bool operator==(const Rope3dCacheKey& o) const noexcept {
            return L == o.L && T == o.T && H == o.H && W == o.W &&
                   d_t == o.d_t && d_h == o.d_h && d_w == o.d_w &&
                   rbase == o.rbase && scale_t == o.scale_t && scale_h == o.scale_h && scale_w == o.scale_w &&
                   freqs == o.freqs;
        }
    };
    struct Rope3dCacheKeyHash {
        size_t operator()(const Rope3dCacheKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.L) * 2654435761u;
            auto mix = [&](size_t v) { h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2); };
            mix(static_cast<size_t>(k.T)); mix(static_cast<size_t>(k.H)); mix(static_cast<size_t>(k.W));
            mix(static_cast<size_t>(k.d_t)); mix(static_cast<size_t>(k.d_h)); mix(static_cast<size_t>(k.d_w));
            mix(std::hash<float>{}(k.rbase));
            mix(std::hash<float>{}(k.scale_t)); mix(std::hash<float>{}(k.scale_h)); mix(std::hash<float>{}(k.scale_w));
            mix(std::hash<const void*>{}(k.freqs));
            return h;
        }
    };
    std::unordered_map<RopeCacheKey, RopeCacheEntry, RopeCacheKeyHash>       rope_cache_;
    std::unordered_map<Rope3dCacheKey, RopeCacheEntry, Rope3dCacheKeyHash>   rope3d_cache_;
};

std::unique_ptr<Backend> create_cpu_backend() {
    return std::make_unique<CpuBackend>();
}

#ifdef LLMOO_BACKEND_CPU
std::unique_ptr<Backend> create_backend() {
    return create_cpu_backend();
}
#endif

} // namespace llmoo
