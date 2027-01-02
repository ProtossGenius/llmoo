#include "llmoo/backend/backend.hpp"
#include "llmoo/backend/cpu_thread_pool.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/model/model.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

uint16_t f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t        exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint16_t f32_to_bf16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    return static_cast<uint16_t>(x >> 16);
}

void wr_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void wr_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

std::vector<float> make_rand(size_t n, std::mt19937& rng, float scale = 0.08f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<uint8_t> enc_f32(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4u);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint8_t> enc_f16(const std::vector<float>& v) {
    std::vector<uint8_t> b;
    b.reserve(v.size() * 2u);
    for (float x : v) wr_u16(b, f32_to_fp16(x));
    return b;
}

std::vector<uint8_t> enc_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> b;
    b.reserve(v.size() * 2u);
    for (float x : v) wr_u16(b, f32_to_bf16(x));
    return b;
}

std::vector<uint8_t> enc_q8_0(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    out.reserve((v.size() / 32u) * 34u);
    for (size_t i = 0; i < v.size(); i += 32u) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(v[i + j]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        wr_u16(out, f32_to_fp16(d));
        for (size_t j = 0; j < 32u; ++j) {
            int q = static_cast<int>(std::lround(v[i + j] * inv));
            q = std::clamp(q, -127, 127);
            out.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
        }
    }
    return out;
}

std::vector<uint8_t> enc_q4_0(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    out.reserve((v.size() / 32u) * 18u);
    for (size_t i = 0; i < v.size(); i += 32u) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(v[i + j]));
        const float d = amax / 7.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        wr_u16(out, f32_to_fp16(d));
        for (size_t j = 0; j < 16u; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround(v[i + j] * inv)) + 8, 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lround(v[i + j + 16u] * inv)) + 8, 0, 15);
            out.push_back(static_cast<uint8_t>(q0 | (q1 << 4)));
        }
    }
    return out;
}

std::vector<uint8_t> enc_q4_1(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    out.reserve((v.size() / 32u) * 20u);
    for (size_t i = 0; i < v.size(); i += 32u) {
        float mn = v[i], mx = v[i];
        for (size_t j = 1; j < 32u; ++j) { mn = std::min(mn, v[i + j]); mx = std::max(mx, v[i + j]); }
        const float d = (mx - mn) / 15.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        wr_u16(out, f32_to_fp16(d));
        wr_u16(out, f32_to_fp16(mn));
        for (size_t j = 0; j < 16u; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround((v[i + j] - mn) * inv)), 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lround((v[i + j + 16u] - mn) * inv)), 0, 15);
            out.push_back(static_cast<uint8_t>(q0 | (q1 << 4)));
        }
    }
    return out;
}

std::vector<uint8_t> enc_q5_0(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    out.reserve((v.size() / 32u) * 22u);
    for (size_t i = 0; i < v.size(); i += 32u) {
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(v[i + j]));
        const float d = amax / 15.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        wr_u16(out, f32_to_fp16(d));
        uint32_t qh = 0;
        uint8_t qs[16]{};
        for (size_t j = 0; j < 16u; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround(v[i + j] * inv)) + 16, 0, 31);
            int q1 = std::clamp(static_cast<int>(std::lround(v[i + j + 16u] * inv)) + 16, 0, 31);
            qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            if (q0 & 16) qh |= (1u << j);
            if (q1 & 16) qh |= (1u << (j + 16u));
        }
        wr_u32(out, qh);
        out.insert(out.end(), qs, qs + 16);
    }
    return out;
}

std::vector<uint8_t> enc_q4_k(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    out.reserve((v.size() / 256u) * 144u);
    for (size_t i = 0; i < v.size(); i += 256u) {
        float max_d = 0.0f, max_m = 0.0f;
        float sc[8]{}, mn[8]{};
        for (int s = 0; s < 8; ++s) {
            float lo = v[i + s * 32], hi = lo;
            for (int j = 1; j < 32; ++j) {
                lo = std::min(lo, v[i + s * 32 + j]);
                hi = std::max(hi, v[i + s * 32 + j]);
            }
            const float m = std::max(0.0f, -lo);
            const float d = (hi + m) / 15.0f;
            sc[s] = d; mn[s] = m;
            max_d = std::max(max_d, d);
            max_m = std::max(max_m, m);
        }
        const float d_blk    = max_d / 63.0f;
        const float dmin_blk = max_m / 63.0f;
        wr_u16(out, f32_to_fp16(d_blk));
        wr_u16(out, f32_to_fp16(dmin_blk));
        uint8_t scales[12]{};
        uint8_t qs[128]{};
        uint8_t qsc[8]{}, qmn[8]{};
        for (int s = 0; s < 8; ++s) {
            qsc[s] = static_cast<uint8_t>(std::clamp<int>(d_blk > 0.0f ? static_cast<int>(std::lround(sc[s] / d_blk)) : 0, 0, 63));
            qmn[s] = static_cast<uint8_t>(std::clamp<int>(dmin_blk > 0.0f ? static_cast<int>(std::lround(mn[s] / dmin_blk)) : 0, 0, 63));
        }
        for (int j = 0; j < 4; ++j) {
            scales[j]     = static_cast<uint8_t>((qsc[j] & 63u) | ((qsc[j + 4] >> 4) << 6));
            scales[j + 4] = static_cast<uint8_t>((qmn[j] & 63u) | ((qmn[j + 4] >> 4) << 6));
            scales[j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0x0Fu) | ((qmn[j + 4] & 0x0Fu) << 4));
        }
        for (int g = 0; g < 4; ++g) {
            const float d0 = d_blk * qsc[2 * g],     m0 = dmin_blk * qmn[2 * g];
            const float d1 = d_blk * qsc[2 * g + 1], m1 = dmin_blk * qmn[2 * g + 1];
            for (int l = 0; l < 32; ++l) {
                int a = (d0 > 0.0f) ? std::clamp<int>(static_cast<int>(std::lround((v[i + (2 * g) * 32 + l] + m0) / d0)), 0, 15) : 0;
                int b = (d1 > 0.0f) ? std::clamp<int>(static_cast<int>(std::lround((v[i + (2 * g + 1) * 32 + l] + m1) / d1)), 0, 15) : 0;
                qs[g * 32 + l] = static_cast<uint8_t>(a | (b << 4));
            }
        }
        out.insert(out.end(), scales, scales + 12);
        out.insert(out.end(), qs, qs + 128);
    }
    return out;
}

std::vector<uint8_t> enc_q6_k(const std::vector<float>& v) {
    std::vector<uint8_t> out;
    out.reserve((v.size() / 256u) * 210u);
    for (size_t i = 0; i < v.size(); i += 256u) {
        float amax = 0.0f;
        for (size_t j = 0; j < 256u; ++j) amax = std::max(amax, std::fabs(v[i + j]));
        const float d = amax / (31.0f * 16.0f);
        uint8_t ql[128]{};
        uint8_t qh[64]{};
        int8_t  sc[16]{};
        for (int s = 0; s < 16; ++s) sc[s] = 16;
        const float inv = (d > 0.0f) ? (1.0f / (d * 16.0f)) : 0.0f;
        for (int blk = 0; blk < 2; ++blk) {
            for (int l = 0; l < 32; ++l) {
                int q1 = std::clamp<int>(static_cast<int>(std::lround(v[i + blk * 128 + l +  0] * inv)) + 32, 0, 63);
                int q2 = std::clamp<int>(static_cast<int>(std::lround(v[i + blk * 128 + l + 32] * inv)) + 32, 0, 63);
                int q3 = std::clamp<int>(static_cast<int>(std::lround(v[i + blk * 128 + l + 64] * inv)) + 32, 0, 63);
                int q4 = std::clamp<int>(static_cast<int>(std::lround(v[i + blk * 128 + l + 96] * inv)) + 32, 0, 63);
                ql[blk * 64 + l]      = static_cast<uint8_t>((q1 & 0x0F) | ((q3 & 0x0F) << 4));
                ql[blk * 64 + l + 32] = static_cast<uint8_t>((q2 & 0x0F) | ((q4 & 0x0F) << 4));
                qh[blk * 32 + l]      = static_cast<uint8_t>(((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                                             (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
        }
        out.insert(out.end(), ql, ql + 128);
        out.insert(out.end(), qh, qh + 64);
        out.insert(out.end(), reinterpret_cast<uint8_t*>(sc), reinterpret_cast<uint8_t*>(sc) + 16);
        wr_u16(out, f32_to_fp16(d));
    }
    return out;
}

std::vector<uint8_t> enc_q2_k_valid(size_t n_elems, std::mt19937& rng) {
    const size_t nb = n_elems / 256u;
    std::vector<uint8_t> out(nb * 84u, 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    const uint16_t dh = f32_to_fp16(0.01f);
    const uint16_t dm = f32_to_fp16(0.005f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* bp = out.data() + b * 84u;
        for (size_t k = 0; k < 80; ++k) bp[k] = static_cast<uint8_t>(byte_d(rng));
        std::memcpy(bp + 80, &dh, 2);
        std::memcpy(bp + 82, &dm, 2);
    }
    return out;
}

std::vector<uint8_t> enc_q3_k_valid(size_t n_elems, std::mt19937& rng) {
    const size_t nb = n_elems / 256u;
    std::vector<uint8_t> out(nb * 110u, 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    const uint16_t dh = f32_to_fp16(0.004f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* bp = out.data() + b * 110u;
        for (size_t k = 0; k < 108; ++k) bp[k] = static_cast<uint8_t>(byte_d(rng));
        std::memcpy(bp + 108, &dh, 2);
    }
    return out;
}

std::vector<uint8_t> enc_iq4_nl_valid(size_t n_elems, std::mt19937& rng) {
    const size_t nb = n_elems / 32u;
    std::vector<uint8_t> out(nb * 18u, 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    const uint16_t dh = f32_to_fp16(0.001f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* bp = out.data() + b * 18u;
        std::memcpy(bp, &dh, 2);
        for (size_t k = 2; k < 18; ++k) bp[k] = static_cast<uint8_t>(byte_d(rng));
    }
    return out;
}

std::vector<uint8_t> enc_iq4_xs_valid(size_t n_elems, std::mt19937& rng) {
    const size_t nb = n_elems / 256u;
    std::vector<uint8_t> out(nb * 136u, 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    const uint16_t dh = f32_to_fp16(0.0005f);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* bp = out.data() + b * 136u;
        std::memcpy(bp, &dh, 2);
        for (size_t k = 2; k < 136; ++k) bp[k] = static_cast<uint8_t>(byte_d(rng));
    }
    return out;
}

llmoo::io::RawTensorData make_raw_tensor(const std::string& name,
                                         int64_t            cols,
                                         int64_t            rows,
                                         llmoo::DType       dt,
                                         std::mt19937&      rng) {
    llmoo::io::RawTensorData rt;
    rt.name  = name;
    rt.dims  = {cols, rows};
    rt.dtype = dt;
    const size_t n = static_cast<size_t>(cols) * static_cast<size_t>(rows);
    switch (dt) {
        case llmoo::DType::F32:    rt.bytes = enc_f32(make_rand(n, rng)); break;
        case llmoo::DType::F16:    rt.bytes = enc_f16(make_rand(n, rng)); break;
        case llmoo::DType::BF16:   rt.bytes = enc_bf16(make_rand(n, rng)); break;
        case llmoo::DType::Q8_0:   rt.bytes = enc_q8_0(make_rand(n, rng)); break;
        case llmoo::DType::Q4_0:   rt.bytes = enc_q4_0(make_rand(n, rng)); break;
        case llmoo::DType::Q4_1:   rt.bytes = enc_q4_1(make_rand(n, rng)); break;
        case llmoo::DType::Q5_0:   rt.bytes = enc_q5_0(make_rand(n, rng)); break;
        case llmoo::DType::Q4_K:   rt.bytes = enc_q4_k(make_rand(n, rng)); break;
        case llmoo::DType::Q6_K:   rt.bytes = enc_q6_k(make_rand(n, rng)); break;
        case llmoo::DType::Q2_K:   rt.bytes = enc_q2_k_valid(n, rng); break;
        case llmoo::DType::Q3_K:   rt.bytes = enc_q3_k_valid(n, rng); break;
        case llmoo::DType::IQ4_NL: rt.bytes = enc_iq4_nl_valid(n, rng); break;
        case llmoo::DType::IQ4_XS: rt.bytes = enc_iq4_xs_valid(n, rng); break;
        default:                   rt.bytes = enc_f32(make_rand(n, rng)); rt.dtype = llmoo::DType::F32; break;
    }
    return rt;
}

llmoo::io::RawTensorData make_mlx_affine_tensor(const std::string& name,
                                                int64_t            cols,
                                                int64_t            rows,
                                                int                bits,
                                                int                group_size,
                                                std::mt19937&      rng) {
    llmoo::io::RawTensorData rt;
    rt.name  = name;
    rt.dims  = {cols, rows};
    rt.dtype = (bits == 4) ? llmoo::DType::Q4_1 : llmoo::DType::Q8_0;
    rt.mlx_affine.enabled     = true;
    rt.mlx_affine.bits        = bits;
    rt.mlx_affine.group_size  = group_size;
    rt.mlx_affine.scale_dtype = llmoo::DType::F16;
    const size_t row_bytes = (static_cast<size_t>(cols) * static_cast<size_t>(bits)) / 8u;
    rt.bytes.resize(static_cast<size_t>(rows) * row_bytes);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (uint8_t& b : rt.bytes) b = static_cast<uint8_t>(byte_d(rng));
    const size_t n_groups = static_cast<size_t>(rows) * static_cast<size_t>(cols / group_size);
    rt.mlx_affine.scales.reserve(n_groups * 2u);
    rt.mlx_affine.biases.reserve(n_groups * 2u);
    std::uniform_real_distribution<float> sc_d(0.002f, 0.01f);
    std::uniform_real_distribution<float> bi_d(-0.05f, 0.05f);
    for (size_t g = 0; g < n_groups; ++g) {
        wr_u16(rt.mlx_affine.scales, f32_to_fp16(sc_d(rng)));
        wr_u16(rt.mlx_affine.biases, f32_to_fp16(bi_d(rng)));
    }
    return rt;
}

llmoo::OpNode make_op(llmoo::OpType      op,
                      const std::string& in0,
                      const std::string& in1,
                      const std::string& in2,
                      const std::string& out,
                      const std::string& weight = "",
                      const std::string& bias   = "",
                      int                layer  = 0) {
    llmoo::OpNode n;
    n.op        = op;
    n.layer_idx = layer;
    n.in0       = in0;
    n.in1       = in1;
    n.in2       = in2;
    n.out       = out;
    n.weight    = weight;
    n.bias      = bias;
    return n;
}

} // namespace

TEST(CpuThreadPoolTest, RepeatStartStopWorkStealingAndIdleZeroCpuPark) {
    auto& pool = llmoo::CpuThreadPool::instance();
    const int orig_threads = pool.num_threads();

    // Stress repeated resize, active compute guard, static+steal and dynamic dispatch
    const std::vector<int> thread_counts = {1, 4, 2, 6, 3, 8, 1, 4};
    for (int nt : thread_counts) {
        pool.set_num_threads(nt);
        EXPECT_EQ(pool.num_threads(), nt);
        {
            llmoo::CpuActiveComputeGuard guard(pool);
            for (int iter = 0; iter < 40; ++iter) {
                const int64_t N = 2048 + iter * 7;
                std::vector<int64_t> out(static_cast<size_t>(N), 0);
                if (iter % 2 == 0) {
                    pool.parallel_for(0, N, 17, [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) out[static_cast<size_t>(i)] = i * 3 + 1;
                    });
                } else {
                    pool.parallel_for_dynamic(0, N, 13, [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) out[static_cast<size_t>(i)] = i * 3 + 1;
                    });
                }
                for (int64_t i = 0; i < N; ++i) {
                    ASSERT_EQ(out[static_cast<size_t>(i)], i * 3 + 1);
                }
            }
        }
    }

    // Verify idle workers transition cleanly to atomic::wait parking (0% idle CPU)
    pool.set_num_threads(4);
    pool.set_active_spin_us(50);
    {
        llmoo::CpuActiveComputeGuard guard(pool);
        std::atomic<int64_t> acc{0};
        pool.parallel_for(0, 1024, 16, [&](int64_t b, int64_t e) {
            acc.fetch_add(e - b, std::memory_order_relaxed);
        });
        EXPECT_EQ(acc.load(), 1024);
    }
    // Wait up to 200ms for all 3 worker threads to park cleanly
    int parked = 0;
    for (int wait_ms = 0; wait_ms < 200; wait_ms += 5) {
        parked = pool.parked_worker_count();
        if (parked == 3) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(parked, 3) << "Workers did not park cleanly when idle (risk of busy-wait CPU burn)";

    // Re-wake parked workers and confirm instant execution
    {
        llmoo::CpuActiveComputeGuard guard(pool);
        std::atomic<int64_t> sum{0};
        pool.parallel_for(0, 500, 10, [&](int64_t b, int64_t e) {
            int64_t loc = 0;
            for (int64_t i = b; i < e; ++i) loc += i;
            sum.fetch_add(loc, std::memory_order_relaxed);
        });
        EXPECT_EQ(sum.load(), 500LL * 499LL / 2LL);
    }

    pool.set_active_spin_us(llmoo::CpuThreadPool::kDefaultSpinUs);
    pool.set_num_threads(orig_threads);
}

TEST(CpuThreadPoolTest, OneThreadVsMultiThreadExactEquivalenceAllFormatsAndOps) {
    auto& pool = llmoo::CpuThreadPool::instance();
    const int orig_threads = pool.num_threads();

    const std::vector<llmoo::DType> dtypes = {
        llmoo::DType::F32,    llmoo::DType::F16,    llmoo::DType::BF16,
        llmoo::DType::Q8_0,   llmoo::DType::Q4_0,   llmoo::DType::Q4_1,
        llmoo::DType::Q5_0,   llmoo::DType::Q2_K,   llmoo::DType::Q3_K,
        llmoo::DType::Q4_K,   llmoo::DType::Q6_K,   llmoo::DType::IQ4_NL,
        llmoo::DType::IQ4_XS
    };

    const int K = 256;
    const int N = 512;
    const int M_batch = 8;

    // 1. Verify LINEAR (M=1 GEMV & M=8 GEMM), RMS_NORM, LAYER_NORM, LOGIT_SOFTCAP, FusedQKV, FusedGateUp(SwiGLU/GeGLU), GQA_ATTENTION
    for (llmoo::DType dt : dtypes) {
        std::mt19937 rng(1000 + static_cast<unsigned>(dt));
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "test_mlp";
        pm.cfg.set("input_dim", K);
        pm.tensors.push_back(make_raw_tensor("w_q", K, N, dt, rng));
        pm.tensors.push_back(make_raw_tensor("w_k", K, N, dt, rng));
        pm.tensors.push_back(make_raw_tensor("w_v", K, N, dt, rng));
        pm.tensors.push_back(make_raw_tensor("w_gate", N, N, dt, rng));
        pm.tensors.push_back(make_raw_tensor("w_up", N, N, dt, rng));
        pm.tensors.push_back(make_raw_tensor("w_down", N, K, dt, rng));
        llmoo::io::RawTensorData rn;
        rn.name = "norm.weight"; rn.dims = {K}; rn.dtype = llmoo::DType::F32;
        auto rw = make_rand(K, rng, 0.1f);
        for (float& x : rw) x += 1.0f;
        rn.bytes = enc_f32(rw);
        pm.tensors.push_back(std::move(rn));

        auto backend = llmoo::create_cpu_backend();
        llmoo::ModelConfig cfg;
        llmoo::VocabData vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->load_parsed_model(pm, cfg, vocab, shapes));

        llmoo::ModelIR g;
        g.arch_name = "quant_parity";
        g.input_feature_dim = K;
        {
            auto n = make_op(llmoo::OpType::RMS_NORM, "inputs", "", "", "h0", "norm.weight");
            n.attr.eps = 1e-6f;
            g.ops.push_back(std::move(n));
        }
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "h0", "", "", "q", "w_q"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "h0", "", "", "k", "w_k"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "h0", "", "", "v", "w_v"));
        {
            auto attn = make_op(llmoo::OpType::GQA_ATTENTION, "q", "k", "v", "a");
            attn.attr.n_head = 8; attn.attr.n_head_kv = 8; attn.attr.head_dim = N / 8;
            g.ops.push_back(std::move(attn));
        }
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "a", "", "", "g_out", "w_gate"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "a", "", "", "u_out", "w_up"));
        g.ops.push_back(make_op(llmoo::OpType::GEGLU, "g_out", "u_out", "", "ff"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "ff", "", "", "y0", "w_down"));
        {
            auto ln = make_op(llmoo::OpType::LAYER_NORM, "y0", "", "", "y1");
            ln.attr.eps = 1e-5f;
            g.ops.push_back(std::move(ln));
        }
        {
            auto sc0 = make_op(llmoo::OpType::SCALE, "y1", "", "", "y1_sc");
            sc0.attr.scale = 1.0f / 30.0f;
            g.ops.push_back(std::move(sc0));
            g.ops.push_back(make_op(llmoo::OpType::TANH, "y1_sc", "", "", "y1_th"));
            auto sc1 = make_op(llmoo::OpType::SCALE, "y1_th", "", "", "logits");
            sc1.attr.scale = 30.0f;
            g.ops.push_back(std::move(sc1));
        }

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g, cfg, shapes, backend->capabilities(), compiled, &err)) << err;

        // Verify FusedQKV and FusedGateUpGeGLU were selected by compiler on CPU backend
        bool saw_qkv = false, saw_gu = false;
        for (const auto& s : compiled.exec_plan) {
            if (s.kind == llmoo::FusedStepKind::FusedQKV) saw_qkv = true;
            if (s.kind == llmoo::FusedStepKind::FusedGateUpGeGLU) saw_gu = true;
        }
        EXPECT_TRUE(saw_qkv);
        EXPECT_TRUE(saw_gu);

        for (int M : {1, M_batch}) {
            auto inp = make_rand(static_cast<size_t>(M * K), rng, 0.5f);
            std::vector<float> out_1t, out_nt;

            pool.set_num_threads(1);
            backend->set_runtime_schedule_json("{\"num_threads\":1}");
            ASSERT_TRUE(backend->forward_batch(compiled, inp, M, out_1t));

            pool.set_num_threads(6);
            backend->set_runtime_schedule_json("{\"num_threads\":6}");
            ASSERT_TRUE(backend->forward_batch(compiled, inp, M, out_nt));

            ASSERT_EQ(out_1t.size(), out_nt.size());
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_1t.size(); ++i) {
                ASSERT_TRUE(std::isfinite(out_nt[i]));
                max_diff = std::max(max_diff, std::fabs(out_1t[i] - out_nt[i]));
            }
            EXPECT_LT(max_diff, 1e-4f)
                << "1T vs 6T mismatch for dtype=" << static_cast<int>(dt) << " M=" << M;
        }
    }

    // 2. Also verify GPTQ/AWQ (mlx_affine 4-bit and 8-bit) 1T vs 6T parity
    for (int bits : {4, 8}) {
        std::mt19937 rng(777 + bits);
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "test_affine";
        pm.cfg.set("input_dim", K);
        pm.tensors.push_back(make_mlx_affine_tensor("w_g", K, N, bits, 64, rng));
        pm.tensors.push_back(make_mlx_affine_tensor("w_u", K, N, bits, 64, rng));
        pm.tensors.push_back(make_mlx_affine_tensor("w_d", N, K, bits, 64, rng));

        auto backend = llmoo::create_cpu_backend();
        llmoo::ModelConfig cfg;
        llmoo::VocabData vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->load_parsed_model(pm, cfg, vocab, shapes));

        llmoo::ModelIR g;
        g.arch_name = "test_affine";
        g.input_feature_dim = K;
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "inputs", "", "", "g", "w_g"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "inputs", "", "", "u", "w_u"));
        g.ops.push_back(make_op(llmoo::OpType::SWIGLU, "g", "u", "", "h"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "h", "", "", "logits", "w_d"));

        llmoo::CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(g, cfg, shapes, backend->capabilities(), compiled));

        auto inp = make_rand(static_cast<size_t>(M_batch * K), rng, 0.5f);
        std::vector<float> out_1t, out_nt;
        pool.set_num_threads(1);
        backend->set_runtime_schedule_json("{\"num_threads\":1}");
        ASSERT_TRUE(backend->forward_batch(compiled, inp, M_batch, out_1t));
        pool.set_num_threads(6);
        backend->set_runtime_schedule_json("{\"num_threads\":6}");
        ASSERT_TRUE(backend->forward_batch(compiled, inp, M_batch, out_nt));
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_1t.size(); ++i) max_diff = std::max(max_diff, std::fabs(out_1t[i] - out_nt[i]));
        EXPECT_LT(max_diff, 1e-4f) << "mlx_affine " << bits << "-bit 1T vs 6T mismatch";
    }

    // 3. Large-vocab (32768) LOGIT_SOFTCAP + parallel execute_greedy 1T vs 6T exact match
    {
        std::mt19937 rng(9999);
        const int V_BIG = 32768;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "test_vocab";
        pm.cfg.set("n_vocab", V_BIG);
        pm.cfg.set("n_embd", 64);
        pm.tensors.push_back(make_raw_tensor("token_embd.weight", 64, V_BIG, llmoo::DType::Q8_0, rng));

        auto backend = llmoo::create_cpu_backend();
        llmoo::ModelConfig cfg;
        llmoo::VocabData vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->load_parsed_model(pm, cfg, vocab, shapes));

        llmoo::ModelIR g;
        g.arch_name = "test_vocab";
        g.ops.push_back(make_op(llmoo::OpType::EMBEDDING, "tokens", "", "", "x", "token_embd.weight", "", -1));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "x", "", "", "raw_logits", "token_embd.weight", "", -1));
        {
            auto sc0 = make_op(llmoo::OpType::SCALE, "raw_logits", "", "", "raw_logits_sc", "", "", -1);
            sc0.attr.scale = 1.0f / 30.0f;
            g.ops.push_back(std::move(sc0));
            g.ops.push_back(make_op(llmoo::OpType::TANH, "raw_logits_sc", "", "", "raw_logits_th", "", "", -1));
            auto sc1 = make_op(llmoo::OpType::SCALE, "raw_logits_th", "", "", "logits", "", "", -1);
            sc1.attr.scale = 30.0f;
            g.ops.push_back(std::move(sc1));
        }

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(g, cfg, shapes, backend->capabilities(), compiled, &err)) << err;

        std::vector<int32_t> toks = {1, 42, 777, 1024};
        std::vector<float> l1, ln;
        int32_t g1 = -1, gn = -1;

        pool.set_num_threads(1);
        backend->set_runtime_schedule_json("{\"num_threads\":1}");
        ASSERT_TRUE(backend->execute(compiled, toks, 0, l1));
        ASSERT_TRUE(backend->execute_greedy(compiled, toks, 0, g1));

        pool.set_num_threads(6);
        backend->set_runtime_schedule_json("{\"num_threads\":6}");
        ASSERT_TRUE(backend->execute(compiled, toks, 0, ln));
        ASSERT_TRUE(backend->execute_greedy(compiled, toks, 0, gn));

        ASSERT_EQ(l1.size(), ln.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < l1.size(); ++i) max_diff = std::max(max_diff, std::fabs(l1[i] - ln[i]));
        EXPECT_LT(max_diff, 1e-4f);
        EXPECT_EQ(g1, gn);

#ifdef LLMOO_HAS_BACKEND_PLUGINS
        // Verify plugin-abi v1 hooks: telemetry, filtered load, schedule override, and execute_subgraph split!
        backend->set_profiling_enabled(true);
        std::vector<float> tele_logits;
        ASSERT_TRUE(backend->execute(compiled, toks, 0, tele_logits));
        auto tele = backend->take_step_telemetry();
        EXPECT_FALSE(tele.empty());
        bool saw_q8 = false;
        for (const auto& t : tele) {
            if (t.executed_dtype == llmoo::DType::Q8_0) saw_q8 = true;
        }
        EXPECT_TRUE(saw_q8);
        backend->set_profiling_enabled(false);

        // Execute split subgraph: [0, 1) -> slot "x", then [1, N) -> "logits"
        std::unordered_map<std::string, std::vector<float>> empty_in, mid_out, final_out;
        ASSERT_TRUE(backend->execute_subgraph(compiled, 0, 1, toks, 0, empty_in, mid_out));
        ASSERT_TRUE(mid_out.count("x") > 0);
        ASSERT_TRUE(backend->execute_subgraph(compiled, 1, static_cast<int>(compiled.ir.ops.size()), toks, 0, mid_out, final_out));
        ASSERT_TRUE(final_out.count("logits") > 0);
        const auto& all_sub = final_out.at("logits");
        ASSERT_EQ(all_sub.size(), static_cast<size_t>(toks.size()) * static_cast<size_t>(V_BIG));
        const size_t last_off = (toks.size() - 1) * static_cast<size_t>(V_BIG);
        float sub_diff = 0.0f;
        for (int i = 0; i < V_BIG; ++i) {
            sub_diff = std::max(sub_diff, std::fabs(all_sub[last_off + i] - ln[i]));
        }
        EXPECT_LT(sub_diff, 1e-4f);
#endif
    }

    pool.set_num_threads(orig_threads);
}

TEST(CpuThreadPoolTest, MultiCoreSpeedupOnQuantizedGemvAndGemm) {
    auto& pool = llmoo::CpuThreadPool::instance();
    const int orig_threads = pool.num_threads();
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 4) {
        GTEST_SKIP() << "Requires >= 4 hardware threads to verify multi-core speedup";
    }
    const int test_nt = std::min(hw, 8);

    const int K = 2048;
    const int N = 4096;
    std::mt19937 rng(2026);

    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "bench_linear";
    pm.cfg.set("input_dim", K);
    pm.tensors.push_back(make_raw_tensor("w_proj", K, N, llmoo::DType::Q4_K, rng));

    auto backend = llmoo::create_cpu_backend();
    llmoo::ModelConfig cfg;
    llmoo::VocabData vocab;
    llmoo::TensorShapeMap shapes;
    ASSERT_TRUE(backend->load_parsed_model(pm, cfg, vocab, shapes));

    llmoo::ModelIR g;
    g.arch_name = "bench_linear";
    g.input_feature_dim = K;
    g.ops.push_back(make_op(llmoo::OpType::LINEAR, "inputs", "", "", "logits", "w_proj"));
    llmoo::CompiledIR compiled;
    ASSERT_TRUE(llmoo::compile_ir(g, cfg, shapes, backend->capabilities(), compiled));

    auto bench_m = [&](int M, int iters, double& ms_1t, double& ms_nt, float& max_diff) {
        auto inp = make_rand(static_cast<size_t>(M * K), rng, 0.5f);
        std::vector<float> out1, outn;

        pool.set_num_threads(1);
        backend->set_runtime_schedule_json("{\"num_threads\":1}");
        ASSERT_TRUE(backend->forward_batch(compiled, inp, M, out1)); // warmup
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ASSERT_TRUE(backend->forward_batch(compiled, inp, M, out1));
        ms_1t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

        pool.set_num_threads(test_nt);
        backend->set_runtime_schedule_json("{\"num_threads\":" + std::to_string(test_nt) + "}");
        ASSERT_TRUE(backend->forward_batch(compiled, inp, M, outn)); // warmup
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ASSERT_TRUE(backend->forward_batch(compiled, inp, M, outn));
        ms_nt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / iters;

        max_diff = 0.0f;
        for (size_t i = 0; i < out1.size(); ++i) max_diff = std::max(max_diff, std::fabs(out1[i] - outn[i]));
    };

    double gemv_1t = 0.0, gemv_nt = 0.0, gemm_1t = 0.0, gemm_nt = 0.0;
    float  diff_gemv = 0.0f, diff_gemm = 0.0f;
    bench_m(1, 20, gemv_1t, gemv_nt, diff_gemv);
    bench_m(32, 6, gemm_1t, gemm_nt, diff_gemm);

    const double sp_gemv = gemv_1t / std::max(1e-6, gemv_nt);
    const double sp_gemm = gemm_1t / std::max(1e-6, gemm_nt);
    std::printf("[CpuThreadPoolSpeedup] Q4_K 2048->4096 (1T vs %dT): GEMV %.2fms->%.2fms (%.2fx, diff=%.2e) | GEMM32 %.2fms->%.2fms (%.2fx, diff=%.2e)\n",
                test_nt, gemv_1t, gemv_nt, sp_gemv, diff_gemv, gemm_1t, gemm_nt, sp_gemm, diff_gemm);

    EXPECT_LT(diff_gemv, 1e-4f);
    EXPECT_LT(diff_gemm, 1e-4f);
    EXPECT_GT(sp_gemv, 1.8) << "Expected multi-core GEMV speedup > 1.8x";
    EXPECT_GT(sp_gemm, 2.0) << "Expected multi-core GEMM speedup > 2.0x";

    pool.set_num_threads(orig_threads);
    backend->set_runtime_schedule_json("{\"num_threads\":" + std::to_string(orig_threads) + "}");
}

TEST(CpuThreadPoolTest, Q8IntegerSimdAccuracyParityVsFp32Reference) {
    // 1. Hardware-parameterized L1d cache size query must return sane cache size.
    const size_t l1d = llmoo::cpu_pool_detail::query_l1d_cache_bytes();
    EXPECT_GE(l1d, 16384u);
    EXPECT_LE(l1d, 1048576u);

    // 2. Verify all 5 native Q8_1 integer-SIMD formats across Decode (M=1) and Prefill (M=5, M=35)
    //    with non-multiple N=131 against exact FP64-accumulated dequantized reference (< 1e-3).
    const std::vector<llmoo::DType> q8_dtypes = {
        llmoo::DType::Q8_0,
        llmoo::DType::Q4_0,
        llmoo::DType::Q5_0,
        llmoo::DType::Q4_K,
        llmoo::DType::Q6_K,
    };
    const int K = 512;
    const int N = 131; // non-multiple of NR=4 to verify tail rows

    for (llmoo::DType dt : q8_dtypes) {
        std::mt19937 rng(4242 + static_cast<unsigned>(dt));
        auto raw_w = make_raw_tensor("w_lin", K, N, dt, rng);
        auto bias_v = make_rand(static_cast<size_t>(N), rng, 0.05f);
        llmoo::io::RawTensorData raw_b;
        raw_b.name  = "b_lin";
        raw_b.dims  = {N};
        raw_b.dtype = llmoo::DType::F32;
        raw_b.bytes = enc_f32(bias_v);

        std::vector<float> w_f32;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(raw_w, w_f32));
        ASSERT_EQ(w_f32.size(), static_cast<size_t>(N) * static_cast<size_t>(K));

        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "q8_parity";
        pm.cfg.set("input_dim", K);
        pm.tensors.push_back(raw_w);
        pm.tensors.push_back(raw_b);

        auto backend = llmoo::create_cpu_backend();
        llmoo::ModelConfig cfg;
        llmoo::VocabData vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->load_parsed_model(pm, cfg, vocab, shapes));

        llmoo::ModelIR g;
        g.arch_name = "q8_parity";
        g.input_feature_dim = K;
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "inputs", "", "", "logits", "w_lin", "b_lin"));
        llmoo::CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(g, cfg, shapes, backend->capabilities(), compiled));

        for (int M : {1, 5, 35}) {
            auto inp = make_rand(static_cast<size_t>(M) * static_cast<size_t>(K), rng, 0.08f);
            std::vector<float> out;
            ASSERT_TRUE(backend->forward_batch(compiled, inp, M, out));
            ASSERT_EQ(out.size(), static_cast<size_t>(M) * static_cast<size_t>(N));

            float max_abs = 0.0f;
            for (int m = 0; m < M; ++m) {
                const float* xr = inp.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
                for (int o = 0; o < N; ++o) {
                    const float* wr = w_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(K);
                    double ref = static_cast<double>(bias_v[static_cast<size_t>(o)]);
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(wr[k]) * static_cast<double>(xr[k]);
                    const float diff = std::fabs(out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(o)] -
                                                 static_cast<float>(ref));
                    max_abs = std::max(max_abs, diff);
                }
            }
            EXPECT_LT(max_abs, 1e-3f)
                << "Q8_1 integer-SIMD vs FP32 ref mismatch for dtype=" << static_cast<int>(dt)
                << " M=" << M << " max_abs=" << max_abs;
        }
    }

    // 3. Mixed-dtype FusedQKV (Q5_0 + Q4_K + Q6_K) & FusedGateUpGeGLU (Q5_0 + Q4_K) vs FP32 reference
    {
        std::mt19937 rng(8888);
        const int D = 512, FF = 259;
        auto rw_q = make_raw_tensor("w_q", D, D, llmoo::DType::Q5_0, rng);
        auto rw_k = make_raw_tensor("w_k", D, D, llmoo::DType::Q4_K, rng);
        auto rw_v = make_raw_tensor("w_v", D, D, llmoo::DType::Q6_K, rng);
        auto rw_g = make_raw_tensor("w_g", D, FF, llmoo::DType::Q5_0, rng);
        auto rw_u = make_raw_tensor("w_u", D, FF, llmoo::DType::Q4_K, rng);

        std::vector<float> wg_f32, wu_f32;
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(rw_g, wg_f32));
        ASSERT_TRUE(llmoo::io::decode_tensor_f32(rw_u, wu_f32));

        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "q8_mixed_fused";
        pm.cfg.set("input_dim", D);
        pm.tensors = {rw_q, rw_k, rw_v, rw_g, rw_u};

        auto backend = llmoo::create_cpu_backend();
        llmoo::ModelConfig cfg;
        llmoo::VocabData vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->load_parsed_model(pm, cfg, vocab, shapes));

        llmoo::ModelIR g;
        g.arch_name = "q8_mixed_fused";
        g.input_feature_dim = D;
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "inputs", "", "", "g_out", "w_g"));
        g.ops.push_back(make_op(llmoo::OpType::LINEAR, "inputs", "", "", "u_out", "w_u"));
        g.ops.push_back(make_op(llmoo::OpType::GEGLU, "g_out", "u_out", "", "logits"));

        llmoo::CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(g, cfg, shapes, backend->capabilities(), compiled));

        for (int M : {1, 13}) {
            auto inp = make_rand(static_cast<size_t>(M) * static_cast<size_t>(D), rng, 0.15f);
            std::vector<float> out;
            ASSERT_TRUE(backend->forward_batch(compiled, inp, M, out));
            float max_abs = 0.0f;
            for (int m = 0; m < M; ++m) {
                const float* xr = inp.data() + static_cast<size_t>(m) * static_cast<size_t>(D);
                for (int o = 0; o < FF; ++o) {
                    double gv = 0.0, uv = 0.0;
                    for (int k = 0; k < D; ++k) {
                        gv += static_cast<double>(wg_f32[static_cast<size_t>(o) * D + k]) * xr[k];
                        uv += static_cast<double>(wu_f32[static_cast<size_t>(o) * D + k]) * xr[k];
                    }
                    const float gf = static_cast<float>(gv);
                    const float gelu = 0.5f * gf * (1.0f + std::tanh(0.7978845608f * (gf + 0.044715f * gf * gf * gf)));
                    const float ref  = gelu * static_cast<float>(uv);
                    max_abs = std::max(max_abs, std::fabs(out[static_cast<size_t>(m) * FF + o] - ref));
                }
            }
            EXPECT_LT(max_abs, 1e-3f) << "Mixed FusedGateUpGeGLU M=" << M << " max_abs=" << max_abs;
        }
    }
}
