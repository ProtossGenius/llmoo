#include "llmoo/media/codec_registry.hpp"
#include "llmoo/backend/cpu_thread_pool.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/media/image_io.hpp"
#include "llmoo/model/tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
#include <mach-o/dyld.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace llmoo {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
    return s.substr(b, e - b);
}

std::string expand_tilde(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() == 1 || p[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home && home[0] != '\0') return std::string(home) + p.substr(1);
    }
    return p;
}

std::string get_executable_dir() {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::error_code ec;
            auto canon = std::filesystem::weakly_canonical(buf.c_str(), ec);
            if (!ec) return canon.parent_path().string();
            return std::filesystem::path(buf.c_str()).parent_path().string();
        }
    }
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(buf, ec);
        if (!ec) return canon.parent_path().string();
        return std::filesystem::path(buf).parent_path().string();
    }
#endif
    return {};
}

bool ends_with_ci(const std::string& s, const char* suffix) {
    const std::string ls  = to_lower_ascii(s);
    const std::string lsf = to_lower_ascii(suffix);
    return ls.size() >= lsf.size() && ls.compare(ls.size() - lsf.size(), lsf.size(), lsf) == 0;
}

bool looks_like_library_path(const std::string& spec) {
    if (spec.empty()) return false;
    if (spec.find('/') != std::string::npos || spec.find('\\') != std::string::npos) return true;
    if (ends_with_ci(spec, ".so") || ends_with_ci(spec, ".dylib") || ends_with_ci(spec, ".dll")) return true;
    std::error_code ec;
    return std::filesystem::is_regular_file(spec, ec);
}

bool is_dynamic_codec_filename(const std::string& fname) {
#if defined(__APPLE__)
    const bool ext_ok = ends_with_ci(fname, ".dylib") || ends_with_ci(fname, ".so");
#elif defined(_WIN32)
    const bool ext_ok = ends_with_ci(fname, ".dll");
#else
    const bool ext_ok = ends_with_ci(fname, ".so");
#endif
    if (!ext_ok) return false;
    const std::string low = to_lower_ascii(fname);
    return low.find("codec") != std::string::npos;
}

std::vector<std::string> split_csv_lower(const char* csv) {
    std::vector<std::string> out;
    if (!csv || csv[0] == '\0') return out;
    std::string s(csv);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        std::string tok = to_lower_ascii(trim_ascii(s.substr(pos, comma - pos)));
        if (!tok.empty()) out.push_back(std::move(tok));
        if (comma == s.size()) break;
        pos = comma + 1;
    }
    return out;
}

bool arch_matches_list(const std::string& arch_lower, const std::vector<std::string>& bound_archs) {
    for (const auto& a : bound_archs) {
        if (a == "*" || a == arch_lower) return true;
    }
    // Canonical alias fallback for ltx / wan / outetts
    if (arch_lower.find("ltx") != std::string::npos) {
        for (const auto& a : bound_archs) {
            if (a == "ltx_video" || a == "ltxv" || a == "ltx") return true;
        }
    }
    if (arch_lower.find("wan") != std::string::npos) {
        for (const auto& a : bound_archs) {
            if (a == "wan_t2v" || a == "wan") return true;
        }
    }
    if (arch_lower.find("outetts") != std::string::npos) {
        for (const auto& a : bound_archs) {
            if (a == "outetts") return true;
        }
    }
    return false;
}

// ============================================================================
// High-Performance SIMD / Accelerate / ROCm hipBLAS Host Compute Engine
// ============================================================================

inline float dot_f32_simd(const float* a, const float* b, int K) noexcept {
    int k = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; k + 15 < K; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),     _mm256_loadu_ps(b + k),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; k + 7 < K; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    sh = _mm_movehl_ps(sh, s2);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, sh));
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; k + 7 < K; k += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k),     vld1q_f32(b + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; k + 3 < K; k += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    float sum = vaddvq_f32(acc0);
#else
    float sum = 0.0f;
#endif
    for (; k < K; ++k) sum += a[k] * b[k];
    return sum;
}

void cpu_matmul_f32(const float* A,
                    const float* B,
                    const float* bias,
                    int32_t      M,
                    int32_t      N,
                    int32_t      K,
                    bool         b_transposed,
                    float*       C) {
    // Transpose B into contiguous [N, K] when !b_transposed for linear SIMD dot products
    std::vector<float> b_t;
    const float* Bt = B;
    if (!b_transposed) {
        b_t.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
        for (int32_t k = 0; k < K; ++k) {
            const float* src = B + static_cast<size_t>(k) * static_cast<size_t>(N);
            for (int32_t n = 0; n < N; ++n) {
                b_t[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] = src[n];
            }
        }
        Bt = b_t.data();
    }

    auto run_rows = [&](int64_t mb, int64_t me) {
        for (int64_t m = mb; m < me; ++m) {
            const float* arow = A + static_cast<size_t>(m) * static_cast<size_t>(K);
            float*       crow = C + static_cast<size_t>(m) * static_cast<size_t>(N);
            for (int32_t n = 0; n < N; ++n) {
                const float* brow = Bt + static_cast<size_t>(n) * static_cast<size_t>(K);
                const float  bv   = bias ? bias[n] : 0.0f;
                crow[n] = dot_f32_simd(arow, brow, K) + bv;
            }
        }
    };

    auto& pool = CpuThreadPool::instance();
    const int64_t work = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);
    if (pool.num_threads() > 1 && M >= 8 && work >= 65536LL) {
        const int64_t grain = std::max<int64_t>(1, M / (pool.num_threads() * 4));
        pool.parallel_for(0, M, grain, run_rows);
    } else {
        run_rows(0, M);
    }
}

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
// Dynamically loaded Apple Accelerate cblas_sgemm (AMX-accelerated on Apple Silicon, zero extra link deps)
class AccelerateBlasHost {
public:
    using cblas_sgemm_fn = void (*)(int, int, int, int, int, int, float,
                                    const float*, int, const float*, int, float, float*, int);

    static AccelerateBlasHost& instance() {
        static AccelerateBlasHost* inst = new AccelerateBlasHost();
        return *inst;
    }

    bool available() const noexcept { return sgemm_ != nullptr; }

    void sgemm_rowmajor(const float* A,
                        const float* B,
                        const float* bias,
                        int32_t      M,
                        int32_t      N,
                        int32_t      K,
                        bool         b_transposed,
                        float*       C) const {
        constexpr int kCblasRowMajor = 101;
        constexpr int kCblasNoTrans  = 111;
        constexpr int kCblasTrans    = 112;
        sgemm_(kCblasRowMajor,
               kCblasNoTrans,
               b_transposed ? kCblasTrans : kCblasNoTrans,
               M, N, K,
               1.0f,
               A, K,
               B, b_transposed ? K : N,
               0.0f,
               C, N);
        if (bias) {
            for (int32_t m = 0; m < M; ++m) {
                float* row = C + static_cast<size_t>(m) * static_cast<size_t>(N);
                for (int32_t n = 0; n < N; ++n) row[n] += bias[n];
            }
        }
    }

private:
    AccelerateBlasHost() {
        void* h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            sgemm_ = reinterpret_cast<cblas_sgemm_fn>(dlsym(h, "cblas_sgemm"));
        }
    }

    cblas_sgemm_fn sgemm_ = nullptr;
};
#endif

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
// Dynamically loaded ROCm HIP + hipBLAS host accelerator (zero compile-time HIP dependency in llmoo core!)
class RocmCodecBlasHost {
public:
    static constexpr int kHipMemcpyH2D          = 1;
    static constexpr int kHipMemcpyD2H          = 2;
    static constexpr int kHipblasOpN            = 111;
    static constexpr int kHipblasOpT            = 112;
    static constexpr int kHipR32F               = 0;
    static constexpr int kHipR16BF              = 14;
    static constexpr int kHipblasCompute32F     = 2;
    static constexpr int kHipblasGemmDefault    = 160;

    using hipGetDeviceCount_fn       = int (*)(int*);
    using hipStreamCreate_fn         = int (*)(void**);
    using hipStreamSynchronize_fn    = int (*)(void*);
    using hipMalloc_fn               = int (*)(void**, size_t);
    using hipFree_fn                 = int (*)(void*);
    using hipHostMalloc_fn           = int (*)(void**, size_t, unsigned int);
    using hipHostFree_fn             = int (*)(void*);
    using hipMemcpy_fn               = int (*)(void*, const void*, size_t, int);
    using hipMemcpyAsync_fn          = int (*)(void*, const void*, size_t, int, void*);
    using hipModuleLoadData_fn       = int (*)(void**, const void*);
    using hipModuleGetFunction_fn    = int (*)(void**, void*, const char*);
    using hipModuleLaunchKernel_fn   = int (*)(void*, unsigned int, unsigned int, unsigned int,
                                               unsigned int, unsigned int, unsigned int,
                                               unsigned int, void*, void**, void**);
    using hiprtcCreateProgram_fn     = int (*)(void**, const char*, const char*, int, const char* const*, const char* const*);
    using hiprtcCompileProgram_fn    = int (*)(void*, int, const char* const*);
    using hiprtcGetCodeSize_fn       = int (*)(void*, size_t*);
    using hiprtcGetCode_fn           = int (*)(void*, char*);
    using hiprtcDestroyProgram_fn    = int (*)(void**);
    using hipblasCreate_fn           = int (*)(void**);
    using hipblasSetStream_fn        = int (*)(void*, void*);
    using hipblasSgemm_fn            = int (*)(void*, int, int, int, int, int,
                                               const float*, const float*, int,
                                               const float*, int, const float*,
                                               float*, int);
    using hipblasSgemmStridedBatched_fn = int (*)(void*, int, int, int, int, int,
                                                  const float*, const float*, int, long long,
                                                  const float*, int, long long, const float*,
                                                  float*, int, long long, int);
    using hipblasGemmStridedBatchedEx_fn = int (*)(void*, int, int, int, int, int,
                                                   const void*, const void*, int, int, long long,
                                                   const void*, int, int, long long,
                                                   const void*, void*, int, int, long long,
                                                   int, int, int);

    static RocmCodecBlasHost& instance() {
        static RocmCodecBlasHost* inst = new RocmCodecBlasHost();
        return *inst;
    }

    bool available() const noexcept { return ok_; }

    bool matmul_f32(const float* A,
                    const float* B,
                    const float* bias,
                    int32_t      M,
                    int32_t      N,
                    int32_t      K,
                    bool         b_transposed,
                    float*       C) {
        if (!ok_) return false;
        std::lock_guard<std::mutex> lk(mu_);

        const size_t a_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
        const size_t b_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        if (!ensure_dev_buf(d_a_, d_a_cap_, a_bytes) ||
            !ensure_dev_buf(d_b_, d_b_cap_, b_bytes) ||
            !ensure_dev_buf(d_c_, d_c_cap_, c_bytes)) {
            return false;
        }
        if (hipMemcpyAsync_(d_a_, A, a_bytes, kHipMemcpyH2D, stream_) != 0 ||
            hipMemcpyAsync_(d_b_, B, b_bytes, kHipMemcpyH2D, stream_) != 0) {
            return false;
        }
        const float alpha = 1.0f;
        const float beta  = 0.0f;
        // Row-major C[M, N] = A[M, K] @ op(B)[K, N]
        // Column-major equivalent: C_cm[N, M] = op(B)_cm[N, K] @ A_cm[K, M]
        const int transA = b_transposed ? kHipblasOpT : kHipblasOpN;
        const int lda    = b_transposed ? K : N;
        const int st = hipblasSgemm_(blas_,
                                     transA,
                                     kHipblasOpN,
                                     N, M, K,
                                     &alpha,
                                     static_cast<const float*>(d_b_), lda,
                                     static_cast<const float*>(d_a_), K,
                                     &beta,
                                     static_cast<float*>(d_c_), N);
        if (st != 0) return false;
        if (hipMemcpyAsync_(C, d_c_, c_bytes, kHipMemcpyD2H, stream_) != 0 ||
            hipStreamSynchronize_(stream_) != 0) {
            return false;
        }
        if (bias) {
            auto& pool = CpuThreadPool::instance();
            auto add_b = [&](int64_t mb, int64_t me) {
                for (int64_t m = mb; m < me; ++m) {
                    float* row = C + static_cast<size_t>(m) * static_cast<size_t>(N);
                    for (int32_t n = 0; n < N; ++n) row[n] += bias[n];
                }
            };
            if (pool.num_threads() > 1 && M >= 64) {
                pool.parallel_for(0, M, std::max<int64_t>(16, M / (pool.num_threads() * 2)), add_b);
            } else {
                add_b(0, M);
            }
        }
        return true;
    }

    bool conv3d_3x3x3_f32(const float* x_pad,
                          int          T,
                          int          H,
                          int          W,
                          int          C_in,
                          int          C_out,
                          const float* w_taps_27_co_ci,
                          uint64_t     weight_owner_id,
                          uint64_t     weight_cache_key,
                          const float* bias,
                          float*       y_out) {
        if (!ok_ || !hipblasSgemmStridedBatched_) return false;
        std::lock_guard<std::mutex> lk(mu_);

        const int H_pad = H + 2;
        const int W_pad = W + 2;
        const size_t x_elems = (static_cast<size_t>(T + 2) * static_cast<size_t>(H_pad) + 2u) *
                               static_cast<size_t>(W_pad) * static_cast<size_t>(C_in);
        const int batch_count = T * H_pad;
        const size_t y_pad_elems = static_cast<size_t>(batch_count) * static_cast<size_t>(W) *
                                   static_cast<size_t>(C_out);
        const size_t w_elems = static_cast<size_t>(27) * static_cast<size_t>(C_out) * static_cast<size_t>(C_in);

        const size_t x_bytes = x_elems * sizeof(float);
        const size_t y_bytes = y_pad_elems * sizeof(float);
        const size_t w_bytes = w_elems * sizeof(float);

        if (!ensure_dev_buf(d_x_, d_x_cap_, x_bytes) ||
            !ensure_dev_buf(d_y_, d_y_cap_, y_bytes)) {
            return false;
        }

        // Resolve or upload cached VRAM weight tensor [27, C_out, C_in]
        const float* d_w = nullptr;
        if (weight_cache_key != 0) {
            auto it = w_cache_.find(weight_cache_key);
            if (it != w_cache_.end() && it->second.bytes == w_bytes) {
                d_w = static_cast<const float*>(it->second.ptr);
            } else {
                void* wptr = nullptr;
                if (hipMalloc_(&wptr, w_bytes) == 0 && wptr) {
                    if (hipMemcpy_(wptr, w_taps_27_co_ci, w_bytes, kHipMemcpyH2D) == 0) {
                        if (it != w_cache_.end() && it->second.ptr) hipFree_(it->second.ptr);
                        w_cache_[weight_cache_key] = CachedWeight{wptr, w_bytes, weight_owner_id};
                        d_w = static_cast<const float*>(wptr);
                    } else {
                        hipFree_(wptr);
                    }
                }
            }
        }
        if (!d_w) {
            if (!ensure_dev_buf(d_w_tmp_, d_w_tmp_cap_, w_bytes)) return false;
            if (hipMemcpyAsync_(d_w_tmp_, w_taps_27_co_ci, w_bytes, kHipMemcpyH2D, stream_) != 0) return false;
            d_w = static_cast<const float*>(d_w_tmp_);
        }

        // Pinned host staging for peak PCIe DMA bandwidth
        const bool use_pin_x = ensure_pin_buf(h_x_pin_, h_x_pin_cap_, x_bytes);
        const bool use_pin_y = ensure_pin_buf(h_y_pin_, h_y_pin_cap_, y_bytes);
        if (use_pin_x) {
            std::memcpy(h_x_pin_, x_pad, x_bytes);
            if (hipMemcpyAsync_(d_x_, h_x_pin_, x_bytes, kHipMemcpyH2D, stream_) != 0) return false;
        } else {
            if (hipMemcpyAsync_(d_x_, x_pad, x_bytes, kHipMemcpyH2D, stream_) != 0) return false;
        }

        const float* d_xf = static_cast<const float*>(d_x_);
        float*       d_yf = static_cast<float*>(d_y_);
        const size_t w_tap_stride = static_cast<size_t>(C_out) * static_cast<size_t>(C_in);
        const long long stride_x = static_cast<long long>(W_pad) * static_cast<long long>(C_in);
        const long long stride_y = static_cast<long long>(W) * static_cast<long long>(C_out);
        const float alpha = 1.0f;

        // 27 strided-batched SGEMMs across all T * (H + 2) rows: zero im2col expansion!
        for (int dt = 0; dt < 3; ++dt) {
            for (int dy = 0; dy < 3; ++dy) {
                for (int dx = 0; dx < 3; ++dx) {
                    const int tap = (dt * 3 + dy) * 3 + dx;
                    const float beta = (tap == 0) ? 0.0f : 1.0f;
                    const float* w_tap = d_w + static_cast<size_t>(tap) * w_tap_stride;
                    const size_t x_off = ((static_cast<size_t>(dt) * static_cast<size_t>(H_pad) +
                                           static_cast<size_t>(dy)) * static_cast<size_t>(W_pad) +
                                          static_cast<size_t>(dx)) * static_cast<size_t>(C_in);
                    const int st = hipblasSgemmStridedBatched_(
                        blas_,
                        kHipblasOpT,
                        kHipblasOpN,
                        C_out, W, C_in,
                        &alpha,
                        w_tap, C_in, 0LL,
                        d_xf + x_off, C_in, stride_x,
                        &beta,
                        d_yf, C_out, stride_y,
                        batch_count);
                    if (st != 0) return false;
                }
            }
        }

        std::vector<float> y_tmp;
        float* y_host = nullptr;
        if (use_pin_y) {
            y_host = static_cast<float*>(h_y_pin_);
        } else {
            y_tmp.resize(y_pad_elems);
            y_host = y_tmp.data();
        }
        if (hipMemcpyAsync_(y_host, d_y_, y_bytes, kHipMemcpyD2H, stream_) != 0 ||
            hipStreamSynchronize_(stream_) != 0) {
            return false;
        }

        // Strip 2 padding rows per frame and add bias in parallel
        const size_t row_elems = static_cast<size_t>(W) * static_cast<size_t>(C_out);
        auto copy_frames = [&](int64_t tb, int64_t te) {
            for (int64_t t = tb; t < te; ++t) {
                for (int y = 0; y < H; ++y) {
                    const float* src = y_host + (static_cast<size_t>(t) * static_cast<size_t>(H_pad) +
                                                 static_cast<size_t>(y)) * row_elems;
                    float*       dst = y_out + (static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                static_cast<size_t>(y)) * row_elems;
                    if (!bias) {
                        std::memcpy(dst, src, row_elems * sizeof(float));
                    } else {
                        for (int x = 0; x < W; ++x) {
                            const float* sx = src + static_cast<size_t>(x) * static_cast<size_t>(C_out);
                            float*       dx_p = dst + static_cast<size_t>(x) * static_cast<size_t>(C_out);
                            for (int c = 0; c < C_out; ++c) dx_p[c] = sx[c] + bias[c];
                        }
                    }
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && T >= 4 && static_cast<size_t>(T) * H * row_elems >= 65536u) {
            pool.parallel_for(0, T, std::max<int64_t>(1, T / pool.num_threads()), copy_frames);
        } else {
            copy_frames(0, T);
        }
        return true;
    }

    static inline uint16_t host_f32_to_bf16(float x) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7FFFFFFFu) < 0x7F800000u) {
            u += 0x7FFFu + ((u >> 16) & 1u);
        }
        return static_cast<uint16_t>(u >> 16);
    }

    bool ensure_ltx_rtc_kernels_locked() {
        if (rtc_ready_) return true;
        if (rtc_tried_) return false;
        rtc_tried_ = true;
        if (!ok_ || !hipblasGemmStridedBatchedEx_ || !hipModuleLoadData_ ||
            !hipModuleGetFunction_ || !hipModuleLaunchKernel_) {
            return false;
        }
        void* h_rtc = nullptr;
        for (const char* name : {"libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"}) {
            h_rtc = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (h_rtc) break;
        }
        if (!h_rtc) return false;

        auto create_prog  = reinterpret_cast<hiprtcCreateProgram_fn>(dlsym(h_rtc, "hiprtcCreateProgram"));
        auto compile_prog = reinterpret_cast<hiprtcCompileProgram_fn>(dlsym(h_rtc, "hiprtcCompileProgram"));
        auto get_sz       = reinterpret_cast<hiprtcGetCodeSize_fn>(dlsym(h_rtc, "hiprtcGetCodeSize"));
        auto get_code     = reinterpret_cast<hiprtcGetCode_fn>(dlsym(h_rtc, "hiprtcGetCode"));
        auto destroy_prog = reinterpret_cast<hiprtcDestroyProgram_fn>(dlsym(h_rtc, "hiprtcDestroyProgram"));
        if (!create_prog || !compile_prog || !get_sz || !get_code || !destroy_prog) return false;

        static const char* kSrc = R"HIP(
extern "C" {

__device__ __forceinline__ unsigned short f32_to_bf16_d(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) < 0x7F800000u) {
        u += 0x7FFFu + ((u >> 16) & 1u);
    }
    return (unsigned short)(u >> 16);
}

__global__ void pnorm_silu_f32_k(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int n_vox,
                                 int C) {
    __shared__ float sh[64];
    int v = (int)blockIdx.x;
    if (v >= n_vox) return;
    int tid = (int)threadIdx.x;
    const float* src = in + (size_t)v * (size_t)C;
    float*       dst = out + (size_t)v * (size_t)C;
    float acc = 0.0f;
    for (int c = tid; c < C; c += 64) {
        float val = src[c];
        acc += val * val;
    }
    sh[tid] = acc;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)C + 1e-8f);
    for (int c = tid; c < C; c += 64) {
        float y = src[c] * inv;
        dst[c] = y / (1.0f + expf(-y));
    }
}

__global__ void im2col_3x3x3_bf16_k(const float* __restrict__ x,
                                    unsigned short* __restrict__ col,
                                    int T, int H, int W, int C,
                                    int t_start, int chunk_T) {
    (void)chunk_T;
    int v     = (int)blockIdx.x;
    int tap   = (int)blockIdx.y;
    int tid   = (int)threadIdx.x;
    int HW    = H * W;
    int t_loc = v / HW;
    int rem   = v - t_loc * HW;
    int y_i   = rem / W;
    int x_i   = rem - y_i * W;

    int dt    = tap / 9;
    int rem_t = tap - dt * 9;
    int dy    = rem_t / 3;
    int dx    = rem_t - dy * 3;

    int ti = t_start + t_loc + dt - 1;
    if (ti < 0) ti = 0; else if (ti >= T) ti = T - 1;
    int yi = y_i + dy - 1;
    if (yi < 0) yi = (H > 1 ? 1 : 0); else if (yi >= H) yi = (H > 1 ? H - 2 : 0);
    int xi = x_i + dx - 1;
    if (xi < 0) xi = (W > 1 ? 1 : 0); else if (xi >= W) xi = (W > 1 ? W - 2 : 0);

    const float*    src = x   + (((size_t)ti * (size_t)H + (size_t)yi) * (size_t)W + (size_t)xi) * (size_t)C;
    unsigned short* dst = col + ((size_t)v * 27u + (size_t)tap) * (size_t)C;
    for (int c = tid; c < C; c += 128) {
        dst[c] = f32_to_bf16_d(src[c]);
    }
}

__global__ void d2s_2x2x2_trim_f32_k(const float* __restrict__ in,
                                     float* __restrict__ out,
                                     int T_in, int H_in, int W_in, int C_out) {
    int T_out = (T_in * 2 > 1) ? (T_in * 2 - 1) : 1;
    int H_out = H_in * 2;
    int W_out = W_in * 2;
    int C_in  = C_out * 8;
    size_t total = (size_t)T_out * (size_t)H_out * (size_t)W_out * (size_t)C_out;
    size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (idx >= total) return;
    int c = (int)(idx % (size_t)C_out);
    size_t v = idx / (size_t)C_out;
    int xo = (int)(v % (size_t)W_out);
    v /= (size_t)W_out;
    int yo = (int)(v % (size_t)H_out);
    int to = (int)(v / (size_t)H_out);
    int to_full = to + 1;
    int ti = to_full >> 1;
    int dt = to_full & 1;
    int yi = yo >> 1;
    int dy = yo & 1;
    int xi = xo >> 1;
    int dx = xo & 1;
    int ic = ((c * 2 + dt) * 2 + dy) * 2 + dx;
    size_t src_i = (((size_t)ti * (size_t)H_in + (size_t)yi) * (size_t)W_in + (size_t)xi) * (size_t)C_in + (size_t)ic;
    out[idx] = in[src_i];
}

__global__ void layernorm_f32_to_bf16_k(const float* __restrict__ in,
                                        const float* __restrict__ w,
                                        const float* __restrict__ b,
                                        unsigned short* __restrict__ out,
                                        int n_vox, int C) {
    __shared__ float sh[64];
    int v = (int)blockIdx.x;
    if (v >= n_vox) return;
    int tid = (int)threadIdx.x;
    const float* src = in + (size_t)v * (size_t)C;
    unsigned short* dst = out + (size_t)v * (size_t)C;
    float acc = 0.0f;
    for (int c = tid; c < C; c += 64) acc += src[c];
    sh[tid] = acc;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    float mean = sh[0] / (float)C;
    float var_acc = 0.0f;
    for (int c = tid; c < C; c += 64) {
        float d = src[c] - mean;
        var_acc += d * d;
    }
    sh[tid] = var_acc;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)C + 1e-6f);
    for (int c = tid; c < C; c += 64) {
        float n = (src[c] - mean) * inv;
        float val = n * (w ? w[c] : 1.0f) + (b ? b[c] : 0.0f);
        dst[c] = f32_to_bf16_d(val);
    }
}

__device__ __forceinline__ float bf16_to_f32_d(unsigned short x) {
    return __uint_as_float(((unsigned int)x) << 16);
}

__global__ void bias_add_bf16_to_f32_k(const unsigned short* __restrict__ a_bf16,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ b,
                                       float* __restrict__ out,
                                       int n_vox, int C) {
    size_t total = (size_t)n_vox * (size_t)C;
    size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (idx >= total) return;
    int c = (int)(idx % (size_t)C);
    float val = bf16_to_f32_d(a_bf16[idx]);
    if (bias) val += bias[c];
    if (b)    val += b[idx];
    out[idx] = val;
}

__global__ void unpatchify_4x4_rgb_f32_k(const float* __restrict__ in,
                                         float* __restrict__ out,
                                         int T, int H, int W) {
    int H_out = H * 4, W_out = W * 4;
    size_t total = (size_t)T * (size_t)H_out * (size_t)W_out * 3u;
    size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (idx >= total) return;
    int c = (int)(idx % 3u);
    size_t v = idx / 3u;
    int xo = (int)(v % (size_t)W_out);
    v /= (size_t)W_out;
    int yo = (int)(v % (size_t)H_out);
    int t  = (int)(v / (size_t)H_out);
    int xi = xo >> 2, dx = xo & 3;
    int yi = yo >> 2, dy = yo & 3;
    int ic = (c * 4 + dx) * 4 + dy;
    size_t src_i = (((size_t)t * (size_t)H + (size_t)yi) * (size_t)W + (size_t)xi) * 48u + (size_t)ic;
    out[idx] = in[src_i];
}

}
)HIP";

        void* prog = nullptr;
        if (create_prog(&prog, kSrc, "llmoo_ltx_vae.hip", 0, nullptr, nullptr) != 0 || !prog) return false;
        if (compile_prog(prog, 0, nullptr) != 0) {
            destroy_prog(&prog);
            return false;
        }
        size_t code_sz = 0;
        if (get_sz(prog, &code_sz) != 0 || code_sz == 0) {
            destroy_prog(&prog);
            return false;
        }
        std::vector<char> code(code_sz);
        if (get_code(prog, code.data()) != 0) {
            destroy_prog(&prog);
            return false;
        }
        destroy_prog(&prog);

        if (hipModuleLoadData_(&rtc_mod_, code.data()) != 0 || !rtc_mod_) return false;
        if (hipModuleGetFunction_(&fn_pnorm_silu_,  rtc_mod_, "pnorm_silu_f32_k") != 0 ||
            hipModuleGetFunction_(&fn_im2col_bf16_, rtc_mod_, "im2col_3x3x3_bf16_k") != 0 ||
            hipModuleGetFunction_(&fn_d2s_,         rtc_mod_, "d2s_2x2x2_trim_f32_k") != 0 ||
            hipModuleGetFunction_(&fn_ln_bf16_,     rtc_mod_, "layernorm_f32_to_bf16_k") != 0 ||
            hipModuleGetFunction_(&fn_bias_add_,    rtc_mod_, "bias_add_bf16_to_f32_k") != 0 ||
            hipModuleGetFunction_(&fn_unpatch_,     rtc_mod_, "unpatchify_4x4_rgb_f32_k") != 0) {
            return false;
        }
        rtc_ready_ = true;
        return true;
    }

    const void* get_or_upload_bf16_conv3_flat_locked(const float* w_taps_27_co_ci,
                                                     int          c_out,
                                                     int          c_in,
                                                     uint64_t     owner_id,
                                                     uint64_t     cache_key) {
        const uint64_t bf_key = cache_key ^ 0xBF16F1A700000001ULL;
        const size_t K_full   = static_cast<size_t>(27) * static_cast<size_t>(c_in);
        const size_t n_elems  = static_cast<size_t>(c_out) * K_full;
        const size_t bytes    = n_elems * sizeof(uint16_t);
        auto it = w_cache_.find(bf_key);
        if (it != w_cache_.end() && it->second.bytes == bytes) return it->second.ptr;
        // Pack [27, C_out, C_in] -> [C_out, 27 * C_in] BF16 for single giant WMMA GEMM
        std::vector<uint16_t> h_bf(n_elems);
        for (int tap = 0; tap < 27; ++tap) {
            const float* wt = w_taps_27_co_ci + static_cast<size_t>(tap) * static_cast<size_t>(c_out) * static_cast<size_t>(c_in);
            for (int oc = 0; oc < c_out; ++oc) {
                const float* src = wt + static_cast<size_t>(oc) * static_cast<size_t>(c_in);
                uint16_t*    dst = h_bf.data() + static_cast<size_t>(oc) * K_full + static_cast<size_t>(tap) * static_cast<size_t>(c_in);
                for (int ic = 0; ic < c_in; ++ic) dst[ic] = host_f32_to_bf16(src[ic]);
            }
        }
        void* ptr = nullptr;
        if (hipMalloc_(&ptr, bytes) != 0 || !ptr) return nullptr;
        if (hipMemcpy_(ptr, h_bf.data(), bytes, kHipMemcpyH2D) != 0) {
            hipFree_(ptr);
            return nullptr;
        }
        if (it != w_cache_.end() && it->second.ptr) hipFree_(it->second.ptr);
        w_cache_[bf_key] = CachedWeight{ptr, bytes, owner_id};
        return ptr;
    }

    const void* get_or_upload_bf16_weight_locked(const float* w_f32, size_t n_elems,
                                                 uint64_t owner_id, uint64_t cache_key) {
        const uint64_t bf_key = cache_key ^ 0xBF16000000000001ULL;
        const size_t bytes = n_elems * sizeof(uint16_t);
        auto it = w_cache_.find(bf_key);
        if (it != w_cache_.end() && it->second.bytes == bytes) return it->second.ptr;
        std::vector<uint16_t> h_bf(n_elems);
        for (size_t i = 0; i < n_elems; ++i) h_bf[i] = host_f32_to_bf16(w_f32[i]);
        void* ptr = nullptr;
        if (hipMalloc_(&ptr, bytes) != 0 || !ptr) return nullptr;
        if (hipMemcpy_(ptr, h_bf.data(), bytes, kHipMemcpyH2D) != 0) {
            hipFree_(ptr);
            return nullptr;
        }
        if (it != w_cache_.end() && it->second.ptr) hipFree_(it->second.ptr);
        w_cache_[bf_key] = CachedWeight{ptr, bytes, owner_id};
        return ptr;
    }

    const float* get_or_upload_f32_vec_locked(const float* v_f32, size_t n_elems,
                                              uint64_t owner_id, uint64_t cache_key) {
        if (!v_f32 || n_elems == 0) return nullptr;
        const size_t bytes = n_elems * sizeof(float);
        auto it = w_cache_.find(cache_key);
        if (it != w_cache_.end() && it->second.bytes == bytes) return static_cast<const float*>(it->second.ptr);
        void* ptr = nullptr;
        if (hipMalloc_(&ptr, bytes) != 0 || !ptr) return nullptr;
        if (hipMemcpy_(ptr, v_f32, bytes, kHipMemcpyH2D) != 0) {
            hipFree_(ptr);
            return nullptr;
        }
        if (it != w_cache_.end() && it->second.ptr) hipFree_(it->second.ptr);
        w_cache_[cache_key] = CachedWeight{ptr, bytes, owner_id};
        return static_cast<const float*>(ptr);
    }

    bool run_ltx_vae_gpu(const LtxVaeGpuGraph& g,
                         const float*          z_unnorm,
                         int                   t_lat,
                         int                   h_lat,
                         int                   w_lat,
                         int                   c_lat,
                         float*                out_rgb_f32) {
        if (!ok_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ensure_ltx_rtc_kernels_locked()) return false;

        // Worst-case activation buffer sizes across the entire 99-tensor pyramid:
        // Final resolution after 3x 2x2x2 upsample: T3 = 8*t_lat - 7, H3 = 8*h_lat, W3 = 8*w_lat, C = 128
        const int T3 = std::max(1, 8 * t_lat - 7);
        const int H3 = h_lat * 8;
        const int W3 = w_lat * 8;
        const size_t max_act_elems = std::max<size_t>({
            static_cast<size_t>(t_lat) * h_lat * w_lat * 4096u,
            static_cast<size_t>(std::max(1, 2 * t_lat - 1)) * (h_lat * 2) * (w_lat * 2) * 2048u,
            static_cast<size_t>(std::max(1, 4 * t_lat - 3)) * (h_lat * 4) * (w_lat * 4) * 1024u,
            static_cast<size_t>(T3) * H3 * W3 * 128u,
            static_cast<size_t>(T3) * (H3 * 4) * (W3 * 4) * 3u,
        });
        // Cap chunked im2col BF16 scratch at 384 MB (single giant WMMA GEMM per chunk!)
        constexpr size_t kMaxIm2ColBytes = 384u * 1024u * 1024u;
        const size_t min_im2col_bytes = std::max<size_t>({
            static_cast<size_t>(h_lat) * w_lat * 27u * 512u * sizeof(uint16_t),
            static_cast<size_t>(h_lat * 2) * (w_lat * 2) * 27u * 512u * sizeof(uint16_t),
            static_cast<size_t>(h_lat * 4) * (w_lat * 4) * 27u * 256u * sizeof(uint16_t),
            static_cast<size_t>(H3) * W3 * 27u * 128u * sizeof(uint16_t),
        });
        const size_t im2col_buf_bytes = std::max(min_im2col_bytes, kMaxIm2ColBytes);

        if (!ensure_dev_buf(d_vae_x_,    d_vae_x_cap_,    max_act_elems * sizeof(float)) ||
            !ensure_dev_buf(d_vae_h_,    d_vae_h_cap_,    max_act_elems * sizeof(float)) ||
            !ensure_dev_buf(d_vae_h2_,   d_vae_h2_cap_,   max_act_elems * sizeof(float)) ||
            !ensure_dev_buf(d_vae_sc_,   d_vae_sc_cap_,   max_act_elems * sizeof(float)) ||
            !ensure_dev_buf(d_vae_xpad_, d_vae_xpad_cap_, im2col_buf_bytes)) {
            return false;
        }

        // Upload un-normalized latent z (tiny ~400 KB!)
        const size_t z_bytes = static_cast<size_t>(t_lat) * h_lat * w_lat * c_lat * sizeof(float);
        if (hipMemcpyAsync_(d_vae_h_, z_unnorm, z_bytes, kHipMemcpyH2D, stream_) != 0) return false;

        auto launch_pnorm_silu = [&](void* in_p, void* out_p, int n_vox, int C) -> bool {
            void* args[] = {&in_p, &out_p, &n_vox, &C};
            return hipModuleLaunchKernel_(fn_pnorm_silu_, static_cast<unsigned int>(n_vox), 1, 1,
                                          64, 1, 1, 0, stream_, args, nullptr) == 0;
        };

        auto launch_conv3 = [&](void* in_f32, int T, int H, int W, const LtxVaeConvDesc& conv,
                                void* res_f32, void* out_f32) -> bool {
            const void* d_w = get_or_upload_bf16_conv3_flat_locked(
                conv.w_taps, conv.c_out, conv.c_in, g.owner_id, conv.cache_key);
            const float* d_b = get_or_upload_f32_vec_locked(
                conv.bias, static_cast<size_t>(conv.c_out), g.owner_id, conv.cache_key ^ 0xB1A5000000000001ULL);
            if (!d_w) return false;

            const int K_full = 27 * conv.c_in;
            const size_t per_frame_col_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) *
                                               static_cast<size_t>(K_full) * sizeof(uint16_t);
            const int max_chunk_mem = std::max(1, static_cast<int>(d_vae_xpad_cap_ / std::max<size_t>(1, per_frame_col_bytes)));
            const int max_chunk_grd = std::max(1, 65535 / std::max(1, H * W));
            const int chunk_step    = std::min({T, max_chunk_mem, max_chunk_grd});

            auto*        gemm_dst_bf16 = static_cast<uint16_t*>(d_vae_sc_);
            const float  alpha = 1.0f, beta = 0.0f;

            for (int t0 = 0; t0 < T; t0 += chunk_step) {
                const int ct = std::min(chunk_step, T - t0);
                const int M  = ct * H * W;
                int ci = conv.c_in, ts = t0, cti = ct;
                void* args_col[] = {&in_f32, &d_vae_xpad_, &T, &H, &W, &ci, &ts, &cti};
                if (hipModuleLaunchKernel_(fn_im2col_bf16_, static_cast<unsigned int>(M), 27u, 1u,
                                           128, 1, 1, 0, stream_, args_col, nullptr) != 0) {
                    return false;
                }
                uint16_t* y_chunk = gemm_dst_bf16 + static_cast<size_t>(t0) * static_cast<size_t>(H) *
                                                    static_cast<size_t>(W) * static_cast<size_t>(conv.c_out);
                const int st = hipblasGemmStridedBatchedEx_(
                    blas_,
                    kHipblasOpT, kHipblasOpN,
                    conv.c_out, M, K_full,
                    &alpha,
                    d_w, kHipR16BF, K_full, 0LL,
                    d_vae_xpad_, kHipR16BF, K_full, 0LL,
                    &beta,
                    y_chunk, kHipR16BF, conv.c_out, 0LL,
                    1,
                    kHipblasCompute32F, kHipblasGemmDefault);
                if (st != 0) return false;
            }

            {
                int nv_i = T * H * W;
                int co   = conv.c_out;
                const size_t out_total = static_cast<size_t>(nv_i) * static_cast<size_t>(co);
                void* a_p  = gemm_dst_bf16;
                const void* bp = d_b;
                void* args_ba[] = {&a_p, &bp, &res_f32, &out_f32, &nv_i, &co};
                return hipModuleLaunchKernel_(fn_bias_add_, static_cast<unsigned int>((out_total + 255u) / 256u), 1, 1,
                                              256, 1, 1, 0, stream_, args_ba, nullptr) == 0;
            }
        };

        auto launch_res_same = [&](int T, int H, int W, int C,
                                   const LtxVaeConvDesc& c1, const LtxVaeConvDesc& c2) -> bool {
            const int nv = T * H * W;
            if (!launch_pnorm_silu(d_vae_x_, d_vae_h_, nv, C)) return false;
            if (!launch_conv3(d_vae_h_, T, H, W, c1, nullptr, d_vae_h2_)) return false;
            if (!launch_pnorm_silu(d_vae_h2_, d_vae_h_, nv, C)) return false;
            return launch_conv3(d_vae_h_, T, H, W, c2, d_vae_x_, d_vae_x_);
        };

        auto launch_res_halve = [&](int T, int H, int W, int C_in, int C_out,
                                    const LtxVaeConvDesc& c1, const LtxVaeConvDesc& c2,
                                    const LtxVaeConvDesc& c_sc, const LtxVaeNormDesc& norm3) -> bool {
            const int nv = T * H * W;
            if (!launch_pnorm_silu(d_vae_x_, d_vae_h_, nv, C_in)) return false;
            if (!launch_conv3(d_vae_h_, T, H, W, c1, nullptr, d_vae_h2_)) return false;
            if (!launch_pnorm_silu(d_vae_h2_, d_vae_h_, nv, C_out)) return false;
            if (!launch_conv3(d_vae_h_, T, H, W, c2, nullptr, d_vae_h2_)) return false;

            // Shortcut: LayerNorm(norm3) -> BF16 -> 1x1x1 conv_shortcut -> + h2 -> d_vae_x_
            const float* d_nw = get_or_upload_f32_vec_locked(norm3.weight, static_cast<size_t>(C_in), g.owner_id, norm3.cache_key);
            const float* d_nb = get_or_upload_f32_vec_locked(norm3.bias,   static_cast<size_t>(C_in), g.owner_id, norm3.cache_key ^ 0xB1A5000000000002ULL);
            const void*  d_sw = get_or_upload_bf16_weight_locked(c_sc.w_taps, static_cast<size_t>(C_out) * C_in, g.owner_id, c_sc.cache_key);
            const float* d_sb = get_or_upload_f32_vec_locked(c_sc.bias, static_cast<size_t>(C_out), g.owner_id, c_sc.cache_key ^ 0xB1A5000000000001ULL);
            if (!d_sw) return false;

            int nv_i = nv, ci = C_in, co = C_out;
            void* args_ln[] = {&d_vae_x_, &d_nw, &d_nb, &d_vae_xpad_, &nv_i, &ci};
            if (hipModuleLaunchKernel_(fn_ln_bf16_, static_cast<unsigned int>(nv), 1, 1,
                                       64, 1, 1, 0, stream_, args_ln, nullptr) != 0) {
                return false;
            }
            const float alpha = 1.0f, beta = 0.0f;
            if (hipblasGemmStridedBatchedEx_(
                    blas_, kHipblasOpT, kHipblasOpN,
                    C_out, nv, C_in,
                    &alpha,
                    d_sw, kHipR16BF, C_in, 0LL,
                    d_vae_xpad_, kHipR16BF, C_in, 0LL,
                    &beta,
                    d_vae_sc_, kHipR16BF, C_out, 0LL,
                    1, kHipblasCompute32F, kHipblasGemmDefault) != 0) {
                return false;
            }
            const size_t total = static_cast<size_t>(nv) * static_cast<size_t>(C_out);
            const void* sbp = d_sb;
            void* args_ba[] = {&d_vae_sc_, &sbp, &d_vae_h2_, &d_vae_x_, &nv_i, &co};
            return hipModuleLaunchKernel_(fn_bias_add_, static_cast<unsigned int>((total + 255u) / 256u), 1, 1,
                                          256, 1, 1, 0, stream_, args_ba, nullptr) == 0;
        };

        auto launch_d2s_up = [&](int& T, int& H, int& W, int C, const LtxVaeConvDesc& conv) -> bool {
            if (!launch_conv3(d_vae_x_, T, H, W, conv, nullptr, d_vae_h_)) return false;
            const int T_out = std::max(1, T * 2 - 1);
            const int H_out = H * 2;
            const int W_out = W * 2;
            const size_t total = static_cast<size_t>(T_out) * H_out * W_out * static_cast<size_t>(C);
            int ti = T, hi = H, wi = W, co = C;
            void* args_d2s[] = {&d_vae_h_, &d_vae_x_, &ti, &hi, &wi, &co};
            if (hipModuleLaunchKernel_(fn_d2s_, static_cast<unsigned int>((total + 255u) / 256u), 1, 1,
                                       256, 1, 1, 0, stream_, args_d2s, nullptr) != 0) {
                return false;
            }
            T = T_out; H = H_out; W = W_out;
            return true;
        };

        int T = t_lat, H = h_lat, W = w_lat;
        if (!launch_conv3(d_vae_h_, T, H, W, g.conv_in, nullptr, d_vae_x_)) return false;
        for (int r = 0; r < 4; ++r) if (!launch_res_same(T, H, W, 512, g.up0_c1[r], g.up0_c2[r])) return false;
        for (int r = 0; r < 3; ++r) if (!launch_res_same(T, H, W, 512, g.up1_c1[r], g.up1_c2[r])) return false;
        if (!launch_d2s_up(T, H, W, 512, g.up2_conv)) return false;
        for (int r = 0; r < 3; ++r) if (!launch_res_same(T, H, W, 512, g.up3_c1[r], g.up3_c2[r])) return false;
        if (!launch_res_halve(T, H, W, 512, 256, g.up4_c1, g.up4_c2, g.up4_sc, g.up4_norm3)) return false;
        if (!launch_d2s_up(T, H, W, 256, g.up5_conv)) return false;
        for (int r = 0; r < 3; ++r) if (!launch_res_same(T, H, W, 256, g.up6_c1[r], g.up6_c2[r])) return false;
        if (!launch_res_halve(T, H, W, 256, 128, g.up7_c1, g.up7_c2, g.up7_sc, g.up7_norm3)) return false;
        if (!launch_d2s_up(T, H, W, 128, g.up8_conv)) return false;
        for (int r = 0; r < 4; ++r) if (!launch_res_same(T, H, W, 128, g.up9_c1[r], g.up9_c2[r])) return false;

        // Output head: PixelNorm -> SiLU -> conv_out(128->48) -> unpatchify(4, 1) -> RGB F32
        if (!launch_pnorm_silu(d_vae_x_, d_vae_h_, T * H * W, 128)) return false;
        if (!launch_conv3(d_vae_h_, T, H, W, g.conv_out, nullptr, d_vae_h2_)) return false;
        const size_t rgb_elems = static_cast<size_t>(T) * (H * 4) * (W * 4) * 3u;
        void* args_up[] = {&d_vae_h2_, &d_vae_x_, &T, &H, &W};
        if (hipModuleLaunchKernel_(fn_unpatch_, static_cast<unsigned int>((rgb_elems + 255u) / 256u), 1, 1,
                                   256, 1, 1, 0, stream_, args_up, nullptr) != 0) {
            return false;
        }
        const size_t rgb_bytes = rgb_elems * sizeof(float);
        if (ensure_pin_buf(h_y_pin_, h_y_pin_cap_, rgb_bytes)) {
            if (hipMemcpyAsync_(h_y_pin_, d_vae_x_, rgb_bytes, kHipMemcpyD2H, stream_) != 0 ||
                hipStreamSynchronize_(stream_) != 0) {
                return false;
            }
            std::memcpy(out_rgb_f32, h_y_pin_, rgb_bytes);
        } else {
            if (hipMemcpyAsync_(out_rgb_f32, d_vae_x_, rgb_bytes, kHipMemcpyD2H, stream_) != 0 ||
                hipStreamSynchronize_(stream_) != 0) {
                return false;
            }
        }
        return true;
    }

    void release_weights(uint64_t owner_id) {
        if (!ok_ || owner_id == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = w_cache_.begin(); it != w_cache_.end(); ) {
            if (it->second.owner_id == owner_id) {
                if (it->second.ptr) hipFree_(it->second.ptr);
                it = w_cache_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    struct CachedWeight {
        void*    ptr      = nullptr;
        size_t   bytes    = 0;
        uint64_t owner_id = 0;
    };

    bool ensure_dev_buf(void*& ptr, size_t& cap, size_t need) {
        if (cap >= need && ptr) return true;
        if (ptr) {
            hipFree_(ptr);
            ptr = nullptr;
            cap = 0;
        }
        const size_t alloc_sz = std::max(need, static_cast<size_t>(4096));
        if (hipMalloc_(&ptr, alloc_sz) != 0 || !ptr) {
            ptr = nullptr;
            cap = 0;
            return false;
        }
        cap = alloc_sz;
        return true;
    }

    bool ensure_pin_buf(void*& ptr, size_t& cap, size_t need) {
        if (!hipHostMalloc_ || !hipHostFree_) return false;
        if (cap >= need && ptr) return true;
        if (ptr) {
            hipHostFree_(ptr);
            ptr = nullptr;
            cap = 0;
        }
        if (hipHostMalloc_(&ptr, need, 0u) != 0 || !ptr) {
            ptr = nullptr;
            cap = 0;
            return false;
        }
        cap = need;
        return true;
    }

    RocmCodecBlasHost() {
        const char* disable = std::getenv("LLMOO_CODEC_DISABLE_GPU");
        if (disable && disable[0] == '1') return;

        void* h_hip = nullptr;
        for (const char* name : {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"}) {
            h_hip = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (h_hip) break;
        }
        if (!h_hip) return;

        void* h_blas = nullptr;
        for (const char* name : {"libhipblas.so", "libhipblas.so.3", "libhipblas.so.2"}) {
            h_blas = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (h_blas) break;
        }
        if (!h_blas) return;

        hipGetDeviceCount_          = reinterpret_cast<hipGetDeviceCount_fn>(dlsym(h_hip, "hipGetDeviceCount"));
        hipStreamCreate_            = reinterpret_cast<hipStreamCreate_fn>(dlsym(h_hip, "hipStreamCreate"));
        hipStreamSynchronize_       = reinterpret_cast<hipStreamSynchronize_fn>(dlsym(h_hip, "hipStreamSynchronize"));
        hipMalloc_                  = reinterpret_cast<hipMalloc_fn>(dlsym(h_hip, "hipMalloc"));
        hipFree_                    = reinterpret_cast<hipFree_fn>(dlsym(h_hip, "hipFree"));
        hipHostMalloc_              = reinterpret_cast<hipHostMalloc_fn>(dlsym(h_hip, "hipHostMalloc"));
        hipHostFree_                = reinterpret_cast<hipHostFree_fn>(dlsym(h_hip, "hipHostFree"));
        hipMemcpy_                  = reinterpret_cast<hipMemcpy_fn>(dlsym(h_hip, "hipMemcpy"));
        hipMemcpyAsync_             = reinterpret_cast<hipMemcpyAsync_fn>(dlsym(h_hip, "hipMemcpyAsync"));
        hipModuleLoadData_          = reinterpret_cast<hipModuleLoadData_fn>(dlsym(h_hip, "hipModuleLoadData"));
        hipModuleGetFunction_       = reinterpret_cast<hipModuleGetFunction_fn>(dlsym(h_hip, "hipModuleGetFunction"));
        hipModuleLaunchKernel_      = reinterpret_cast<hipModuleLaunchKernel_fn>(dlsym(h_hip, "hipModuleLaunchKernel"));
        hipblasCreate_              = reinterpret_cast<hipblasCreate_fn>(dlsym(h_blas, "hipblasCreate"));
        hipblasSetStream_           = reinterpret_cast<hipblasSetStream_fn>(dlsym(h_blas, "hipblasSetStream"));
        hipblasSgemm_               = reinterpret_cast<hipblasSgemm_fn>(dlsym(h_blas, "hipblasSgemm"));
        hipblasSgemmStridedBatched_ = reinterpret_cast<hipblasSgemmStridedBatched_fn>(dlsym(h_blas, "hipblasSgemmStridedBatched"));
        hipblasGemmStridedBatchedEx_ = reinterpret_cast<hipblasGemmStridedBatchedEx_fn>(dlsym(h_blas, "hipblasGemmStridedBatchedEx"));

        if (!hipGetDeviceCount_ || !hipStreamCreate_ || !hipStreamSynchronize_ ||
            !hipMalloc_ || !hipFree_ || !hipMemcpy_ || !hipMemcpyAsync_ ||
            !hipblasCreate_ || !hipblasSetStream_ || !hipblasSgemm_) {
            return;
        }

        int ndev = 0;
        if (hipGetDeviceCount_(&ndev) != 0 || ndev <= 0) return;
        if (hipStreamCreate_(&stream_) != 0 || !stream_) return;
        if (hipblasCreate_(&blas_) != 0 || !blas_) return;
        if (hipblasSetStream_(blas_, stream_) != 0) return;
        ok_ = true;
    }

    std::mutex mu_;
    bool       ok_     = false;
    void*      stream_ = nullptr;
    void*      blas_   = nullptr;

    hipGetDeviceCount_fn          hipGetDeviceCount_          = nullptr;
    hipStreamCreate_fn            hipStreamCreate_            = nullptr;
    hipStreamSynchronize_fn       hipStreamSynchronize_       = nullptr;
    hipMalloc_fn                  hipMalloc_                  = nullptr;
    hipFree_fn                    hipFree_                    = nullptr;
    hipHostMalloc_fn              hipHostMalloc_              = nullptr;
    hipHostFree_fn                hipHostFree_                = nullptr;
    hipMemcpy_fn                  hipMemcpy_                  = nullptr;
    hipMemcpyAsync_fn             hipMemcpyAsync_             = nullptr;
    hipModuleLoadData_fn          hipModuleLoadData_          = nullptr;
    hipModuleGetFunction_fn       hipModuleGetFunction_       = nullptr;
    hipModuleLaunchKernel_fn      hipModuleLaunchKernel_      = nullptr;
    hipblasCreate_fn              hipblasCreate_              = nullptr;
    hipblasSetStream_fn           hipblasSetStream_           = nullptr;
    hipblasSgemm_fn               hipblasSgemm_               = nullptr;
    hipblasSgemmStridedBatched_fn hipblasSgemmStridedBatched_ = nullptr;
    hipblasGemmStridedBatchedEx_fn hipblasGemmStridedBatchedEx_ = nullptr;

    bool  rtc_tried_      = false;
    bool  rtc_ready_      = false;
    void* rtc_mod_        = nullptr;
    void* fn_pnorm_silu_  = nullptr;
    void* fn_im2col_bf16_ = nullptr;
    void* fn_d2s_         = nullptr;
    void* fn_ln_bf16_     = nullptr;
    void* fn_bias_add_    = nullptr;
    void* fn_unpatch_     = nullptr;

    void*  d_a_        = nullptr; size_t d_a_cap_        = 0;
    void*  d_b_        = nullptr; size_t d_b_cap_        = 0;
    void*  d_c_        = nullptr; size_t d_c_cap_        = 0;
    void*  d_x_        = nullptr; size_t d_x_cap_        = 0;
    void*  d_y_        = nullptr; size_t d_y_cap_        = 0;
    void*  d_w_tmp_    = nullptr; size_t d_w_tmp_cap_    = 0;
    void*  h_x_pin_    = nullptr; size_t h_x_pin_cap_    = 0;
    void*  h_y_pin_    = nullptr; size_t h_y_pin_cap_    = 0;
    void*  d_vae_x_    = nullptr; size_t d_vae_x_cap_    = 0;
    void*  d_vae_h_    = nullptr; size_t d_vae_h_cap_    = 0;
    void*  d_vae_h2_   = nullptr; size_t d_vae_h2_cap_   = 0;
    void*  d_vae_sc_   = nullptr; size_t d_vae_sc_cap_   = 0;
    void*  d_vae_xpad_ = nullptr; size_t d_vae_xpad_cap_ = 0;
    void*  d_vae_ypad_ = nullptr; size_t d_vae_ypad_cap_ = 0;

    std::unordered_map<uint64_t, CachedWeight> w_cache_;
};
#endif

// C99 host_api trampolines
int32_t host_api_matmul_f32_c(llmoo_codec_host_ctx_t* ctx,
                              const float*            A,
                              const float*            B,
                              const float*            bias,
                              int32_t                 M,
                              int32_t                 N,
                              int32_t                 K,
                              int32_t                 b_transposed,
                              float*                  C) {
    auto* backend = reinterpret_cast<Backend*>(ctx);
    return codec_host_matmul_f32(A, B, bias, M, N, K, b_transposed != 0, C, backend) ? 1 : 0;
}

void host_api_log_msg_c(llmoo_codec_host_ctx_t* /*ctx*/, int32_t level, const char* msg) {
    if (!msg) return;
    const char* tag = "INFO";
    if (level <= LLMOO_CODEC_LOG_DEBUG) tag = "DEBUG";
    else if (level == LLMOO_CODEC_LOG_WARN) tag = "WARN";
    else if (level >= LLMOO_CODEC_LOG_ERROR) tag = "ERROR";
    std::fprintf(stderr, "[llmoo codec][%s] %s\n", tag, msg);
}

// ============================================================================
// Global Registry State
// ============================================================================

struct CodecRegistryState {
    std::mutex                    mu;
    bool                          builtins_registered = false;
    bool                          dynamic_scanned     = false;
    std::vector<CodecPluginInfo>  static_plugins;
    std::vector<CodecPluginInfo>  dynamic_plugins;
    std::vector<std::string>      extra_search_dirs;
    std::unordered_set<std::string> loaded_so_paths;
};

CodecRegistryState& registry() {
    static CodecRegistryState* g = new CodecRegistryState();
    return *g;
}

bool validate_vtable(const llmoo_codec_plugin_v1* vt, std::string* out_err) {
    if (!vt) {
        if (out_err) *out_err = "Codec plugin returned null vtable";
        return false;
    }
    if (vt->abi_version != LLMOO_CODEC_PLUGIN_ABI_VERSION) {
        if (out_err) {
            *out_err = "Codec plugin ABI mismatch: expected " +
                       std::to_string(LLMOO_CODEC_PLUGIN_ABI_VERSION) + ", got " +
                       std::to_string(vt->abi_version);
        }
        return false;
    }
    if (vt->struct_size < sizeof(llmoo_codec_plugin_v1)) {
        if (out_err) *out_err = "Codec plugin struct_size too small";
        return false;
    }
    if (!vt->plugin_id || vt->plugin_id[0] == '\0' || !vt->create || !vt->destroy || !vt->process_c) {
        if (out_err) *out_err = "Codec plugin missing required id/create/destroy/process_c entry points";
        return false;
    }
    if ((vt->role & LLMOO_CODEC_ROLE_BOTH) == 0) {
        if (out_err) *out_err = "Codec plugin has invalid role bitmask";
        return false;
    }
    return true;
}

CodecPluginInfo make_plugin_info(const llmoo_codec_plugin_v1* vt,
                                 bool                         is_static,
                                 const std::string&           lib_path) {
    CodecPluginInfo info;
    info.plugin_id    = to_lower_ascii(vt->plugin_id);
    info.display_name = (vt->display_name && vt->display_name[0] != '\0') ? vt->display_name : info.plugin_id;
    info.role         = vt->role;
    info.modality     = vt->modality;
    info.bound_archs  = split_csv_lower(vt->bound_archs_csv);
    info.priority     = (vt->priority > 0)
                            ? vt->priority
                            : (is_static ? LLMOO_CODEC_PRIORITY_STATIC_DEFAULT
                                         : LLMOO_CODEC_PRIORITY_DYNAMIC_DEFAULT);
    info.is_static    = is_static;
    info.library_path = lib_path;
    info.vtable       = vt;
    return info;
}

void ensure_builtins_locked(CodecRegistryState& st) {
    if (st.builtins_registered) return;
    st.builtins_registered = true;
    const llmoo_codec_plugin_v1* builtins[] = {
        builtin_generic_tokenizer_codec_plugin(),
        builtin_generic_video_muxer_codec_plugin(),
        builtin_generic_image_codec_plugin(),
        builtin_generic_audio_codec_plugin(),
        builtin_ltx_t5_encoder_codec_plugin(),
        builtin_ltx_vae_decoder_codec_plugin(),
        builtin_wan_t5_encoder_codec_plugin(),
        builtin_wan_vae_decoder_codec_plugin(),
        builtin_outetts_text_encoder_codec_plugin(),
        builtin_outetts_vocoder_decoder_codec_plugin(),
    };
    for (const auto* vt : builtins) {
        if (!vt || !validate_vtable(vt, nullptr)) continue;
        CodecPluginInfo info = make_plugin_info(vt, /*is_static=*/true, "<static>");
        auto it = std::find_if(st.static_plugins.begin(), st.static_plugins.end(),
                               [&](const CodecPluginInfo& e) { return e.plugin_id == info.plugin_id; });
        if (it == st.static_plugins.end()) {
            st.static_plugins.push_back(std::move(info));
        }
    }
}

std::vector<std::string> collect_search_dirs_locked(const CodecRegistryState& st) {
    std::vector<std::string> dirs;
    auto push_unique = [&](const std::string& raw) {
        std::string p = expand_tilde(trim_ascii(raw));
        if (p.empty()) return;
        if (std::find(dirs.begin(), dirs.end(), p) == dirs.end()) dirs.push_back(std::move(p));
    };

    if (const char* env = std::getenv("LLMOO_CODEC_PATH")) {
        std::string s(env);
#if defined(_WIN32)
        const char sep = ';';
#else
        const char sep = ':';
#endif
        size_t pos = 0;
        while (pos <= s.size()) {
            size_t nxt = s.find(sep, pos);
            if (nxt == std::string::npos) nxt = s.size();
            push_unique(s.substr(pos, nxt - pos));
            if (nxt == s.size()) break;
            pos = nxt + 1;
        }
    }
    for (const auto& d : st.extra_search_dirs) push_unique(d);
    const std::string exe_dir = get_executable_dir();
    if (!exe_dir.empty()) {
        push_unique((std::filesystem::path(exe_dir) / "codecs").string());
    }
    push_unique("~/.llmoo/codecs");
    return dirs;
}

bool load_so_locked(CodecRegistryState& st,
                    const std::string&  so_path,
                    CodecPluginInfo*    out_info,
                    std::string*        out_err) {
#if defined(__EMSCRIPTEN__) || defined(_WIN32)
    (void)st; (void)so_path; (void)out_info;
    if (out_err) *out_err = "Dynamic codec plugins are not supported on this target";
    return false;
#else
    std::error_code ec;
    std::string canon = std::filesystem::weakly_canonical(so_path, ec).string();
    if (ec || canon.empty()) canon = so_path;

    // If already registered in dynamic_plugins from this path, return it directly
    for (const auto& dp : st.dynamic_plugins) {
        if (dp.library_path == canon) {
            if (out_info) *out_info = dp;
            return true;
        }
    }

    void* handle = dlopen(canon.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        const char* dl_err = dlerror();
        if (out_err) *out_err = std::string("dlopen('") + canon + "') failed: " + (dl_err ? dl_err : "unknown");
        return false;
    }

    dlerror();
    auto entry_fn = reinterpret_cast<llmoo_codec_plugin_entry_fn>(
        dlsym(handle, LLMOO_CODEC_PLUGIN_ENTRY_SYMBOL));
    if (!entry_fn) {
        const char* dl_err = dlerror();
        if (out_err) {
            *out_err = std::string("Missing symbol '") + LLMOO_CODEC_PLUGIN_ENTRY_SYMBOL +
                       "' in '" + canon + "': " + (dl_err ? dl_err : "not found");
        }
        return false;
    }

    const llmoo_codec_plugin_v1* vt = entry_fn();
    if (!validate_vtable(vt, out_err)) {
        return false;
    }

    CodecPluginInfo info = make_plugin_info(vt, /*is_static=*/false, canon);
    st.loaded_so_paths.insert(canon);

    // Replace existing dynamic entry with same plugin_id, or append
    auto it = std::find_if(st.dynamic_plugins.begin(), st.dynamic_plugins.end(),
                           [&](const CodecPluginInfo& e) { return e.plugin_id == info.plugin_id; });
    if (it != st.dynamic_plugins.end()) {
        *it = info;
    } else {
        st.dynamic_plugins.push_back(info);
    }
    if (out_info) *out_info = std::move(info);
    return true;
#endif
}

void scan_dynamic_dirs_locked(CodecRegistryState& st) {
    if (st.dynamic_scanned) return;
    st.dynamic_scanned = true;
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
    const auto dirs = collect_search_dirs_locked(st);
    for (const auto& entry_path : dirs) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(entry_path, ec)) {
            (void)load_so_locked(st, entry_path, nullptr, nullptr);
            continue;
        }
        if (!std::filesystem::is_directory(entry_path, ec)) continue;
        std::vector<std::filesystem::path> files;
        for (const auto& it : std::filesystem::directory_iterator(entry_path, ec)) {
            if (it.is_regular_file(ec) && is_dynamic_codec_filename(it.path().filename().string())) {
                files.push_back(it.path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& fp : files) {
            (void)load_so_locked(st, fp.string(), nullptr, nullptr);
        }
    }
#endif
}

int32_t err_sink_to_string(void* ctx, const void* data, size_t nbytes) {
    auto* out = static_cast<std::string*>(ctx);
    if (!out) return 0;
    if (data && nbytes > 0) out->assign(static_cast<const char*>(data), nbytes);
    else                    out->clear();
    return 1;
}

int32_t tensor_sink_to_vec(void*          ctx,
                           const char*    name,
                           const int64_t* dims,
                           int32_t        n_dims,
                           int32_t        dtype,
                           const void*    data,
                           size_t         byte_size) {
    auto* out = static_cast<std::vector<CodecTensor>*>(ctx);
    if (!out) return 0;
    CodecTensor t;
    t.name  = name ? std::string(name) : std::string();
    t.dtype = static_cast<DType>(dtype);
    if (dims && n_dims > 0) t.dims.assign(dims, dims + n_dims);
    if (data && byte_size > 0) {
        t.bytes.resize(byte_size);
        std::memcpy(t.bytes.data(), data, byte_size);
    }
    out->push_back(std::move(t));
    return 1;
}

} // namespace

// ============================================================================
// CodecInstance
// ============================================================================

CodecInstance::CodecInstance(CodecPluginInfo                info,
                             llmoo_codec_handle_t*          handle,
                             const llmoo_codec_host_api_v1* host_api)
    : info_(std::move(info)), handle_(handle), host_api_(host_api) {}

CodecInstance::~CodecInstance() {
    if (handle_ && info_.vtable && info_.vtable->destroy) {
        info_.vtable->destroy(handle_);
    }
    handle_ = nullptr;
}

bool CodecInstance::load_weights(const std::string&                        model_path,
                                 const std::vector<llmoo_c_tensor_view_t>& tensors,
                                 std::string*                              out_err) {
    if (!handle_ || !info_.vtable) {
        if (out_err) *out_err = "CodecInstance is not initialized";
        return false;
    }
    if (!info_.vtable->load_weights_c) return true; // weightless codec plugin
    std::string err_buf;
    const int32_t ok = info_.vtable->load_weights_c(
        handle_,
        model_path.empty() ? nullptr : model_path.c_str(),
        tensors.empty() ? nullptr : tensors.data(),
        tensors.size(),
        &err_sink_to_string,
        &err_buf);
    if (ok == 0) {
        if (out_err) *out_err = err_buf.empty() ? ("Codec plugin '" + info_.plugin_id + "' load_weights failed") : err_buf;
        return false;
    }
    return true;
}

bool CodecInstance::process(const std::vector<llmoo_c_tensor_view_t>& inputs,
                            const std::string&                        params_json,
                            std::vector<CodecTensor>&                 outputs,
                            std::string*                              out_err) {
    outputs.clear();
    if (!handle_ || !info_.vtable || !info_.vtable->process_c) {
        if (out_err) *out_err = "CodecInstance is not initialized";
        return false;
    }
    std::string err_buf;
    const int32_t ok = info_.vtable->process_c(
        handle_,
        inputs.empty() ? nullptr : inputs.data(),
        inputs.size(),
        params_json.empty() ? nullptr : params_json.c_str(),
        params_json.size(),
        host_api_ ? host_api_ : get_default_codec_host_api(nullptr),
        &tensor_sink_to_vec,
        &outputs,
        &err_sink_to_string,
        &err_buf);
    if (ok == 0) {
        if (out_err) *out_err = err_buf.empty() ? ("Codec plugin '" + info_.plugin_id + "' process failed") : err_buf;
        return false;
    }
    return true;
}

// ============================================================================
// Public Registry & Host API Functions
// ============================================================================

void register_static_codec_plugin(const llmoo_codec_plugin_v1* vtable,
                                  const std::string&           source_tag) {
    if (!validate_vtable(vtable, nullptr)) return;
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    CodecPluginInfo info = make_plugin_info(vtable, /*is_static=*/true, source_tag);
    auto it = std::find_if(st.static_plugins.begin(), st.static_plugins.end(),
                           [&](const CodecPluginInfo& e) { return e.plugin_id == info.plugin_id; });
    if (it != st.static_plugins.end()) {
        *it = std::move(info);
    } else {
        st.static_plugins.push_back(std::move(info));
    }
}

void register_builtin_static_codec_plugins() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_builtins_locked(st);
}

void add_codec_plugin_search_dir(const std::string& path) {
    if (path.empty()) return;
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    if (std::find(st.extra_search_dirs.begin(), st.extra_search_dirs.end(), path) == st.extra_search_dirs.end()) {
        st.extra_search_dirs.push_back(path);
        st.dynamic_scanned = false;
    }
}

std::vector<std::string> get_codec_plugin_search_dirs() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    return collect_search_dirs_locked(st);
}

void reset_codec_plugin_cache() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    st.dynamic_plugins.clear();
    st.loaded_so_paths.clear();
    st.extra_search_dirs.clear();
    st.dynamic_scanned = false;
}

bool load_codec_plugin_from_path(const std::string& so_path,
                                 CodecPluginInfo*   out_info,
                                 std::string*       out_err) {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_builtins_locked(st);
    return load_so_locked(st, so_path, out_info, out_err);
}

std::vector<CodecPluginInfo> list_codec_plugins() {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_builtins_locked(st);
    scan_dynamic_dirs_locked(st);

    std::vector<CodecPluginInfo> all;
    all.reserve(st.static_plugins.size() + st.dynamic_plugins.size());
    for (const auto& p : st.dynamic_plugins) all.push_back(p);
    for (const auto& p : st.static_plugins)  all.push_back(p);

    std::stable_sort(all.begin(), all.end(), [](const CodecPluginInfo& a, const CodecPluginInfo& b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        if (a.is_static != b.is_static) return !a.is_static;
        return a.plugin_id < b.plugin_id;
    });
    return all;
}

bool resolve_codec_for_arch(const std::string& arch,
                            int32_t            role,
                            int32_t            modality,
                            const std::string& explicit_id_or_path,
                            CodecPluginInfo&   out_info,
                            std::string*       out_err) {
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_builtins_locked(st);
    scan_dynamic_dirs_locked(st);

    const std::string spec = trim_ascii(explicit_id_or_path);
    if (!spec.empty()) {
        if (looks_like_library_path(spec)) {
            CodecPluginInfo loaded;
            if (!load_so_locked(st, spec, &loaded, out_err)) return false;
            if (role != 0 && (loaded.role & role) == 0) {
                if (out_err) {
                    *out_err = "Codec plugin '" + loaded.plugin_id + "' at '" + spec +
                               "' does not support requested role";
                }
                return false;
            }
            out_info = std::move(loaded);
            return true;
        }
        const std::string want_id = to_lower_ascii(spec);
        // Prefer dynamic plugins matching explicit id, then static plugins
        for (const auto* vec : {&st.dynamic_plugins, &st.static_plugins}) {
            for (const auto& p : *vec) {
                if (p.plugin_id == want_id && (role == 0 || (p.role & role) != 0)) {
                    out_info = p;
                    return true;
                }
            }
        }
        if (out_err) *out_err = "Codec plugin '" + spec + "' not found";
        return false;
    }

    const std::string arch_l = to_lower_ascii(trim_ascii(arch));
    const CodecPluginInfo* best = nullptr;
    auto consider = [&](const CodecPluginInfo& p) {
        if (role != 0 && (p.role & role) == 0) return;
        if (modality != 0 && p.modality != modality) return;
        if (!arch_matches_list(arch_l, p.bound_archs)) return;
        if (!best) {
            best = &p;
            return;
        }
        if (p.priority > best->priority ||
            (p.priority == best->priority && !p.is_static && best->is_static)) {
            best = &p;
        }
    };
    for (const auto& p : st.static_plugins)  consider(p);
    for (const auto& p : st.dynamic_plugins) consider(p);

    if (!best) {
        if (out_err) {
            *out_err = "No codec plugin registered for arch='" + arch +
                       "' role=" + std::to_string(role) +
                       " modality=" + std::to_string(modality);
        }
        return false;
    }
    out_info = *best;
    return true;
}

std::unique_ptr<CodecInstance> create_codec_instance(const CodecPluginInfo& info,
                                                     const std::string&     options_json,
                                                     Backend*               active_backend,
                                                     std::string*           out_err) {
    if (!info.vtable || !info.vtable->create) {
        if (out_err) *out_err = "Invalid CodecPluginInfo vtable";
        return nullptr;
    }
    const llmoo_codec_host_api_v1* host_api = get_default_codec_host_api(active_backend);
    llmoo_codec_handle_t* h = info.vtable->create(
        options_json.empty() ? nullptr : options_json.c_str(),
        options_json.size(),
        host_api);
    if (!h) {
        if (out_err) *out_err = "Codec plugin '" + info.plugin_id + "' create() returned null";
        return nullptr;
    }
    return std::make_unique<CodecInstance>(info, h, host_api);
}

const llmoo_codec_host_api_v1* get_default_codec_host_api(Backend* active_backend) {
    if (!active_backend) {
        static const llmoo_codec_host_api_v1 kDefaultApi = {
            LLMOO_CODEC_PLUGIN_ABI_VERSION,
            sizeof(llmoo_codec_host_api_v1),
            nullptr,
            &host_api_matmul_f32_c,
            &host_api_log_msg_c,
        };
        return &kDefaultApi;
    }
    // Thread-local wrapper carrying the active Backend* without heap allocation
    thread_local llmoo_codec_host_api_v1 tl_api = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_host_api_v1),
        nullptr,
        &host_api_matmul_f32_c,
        &host_api_log_msg_c,
    };
    tl_api.host_ctx = reinterpret_cast<llmoo_codec_host_ctx_t*>(active_backend);
    return &tl_api;
}

bool codec_host_matmul_f32(const float* A,
                           const float* B,
                           const float* bias,
                           int32_t      M,
                           int32_t      N,
                           int32_t      K,
                           bool         b_transposed,
                           float*       C,
                           Backend*     /*active_backend*/) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return false;
    const int64_t ops = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    // Offload large dense matmuls to ROCm hipBLAS when GPU is present
    if (ops >= 2000000LL) {
        auto& rocm = RocmCodecBlasHost::instance();
        if (rocm.available() && rocm.matmul_f32(A, B, bias, M, N, K, b_transposed, C)) {
            return true;
        }
    }
#endif

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
    if (ops >= 16384LL) {
        auto& acc = AccelerateBlasHost::instance();
        if (acc.available()) {
            acc.sgemm_rowmajor(A, B, bias, M, N, K, b_transposed, C);
            return true;
        }
    }
#endif

    (void)ops;
    cpu_matmul_f32(A, B, bias, M, N, K, b_transposed, C);
    return true;
}

bool codec_host_gpu_available() {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    return RocmCodecBlasHost::instance().available();
#else
    return false;
#endif
}

bool codec_host_conv3d_3x3x3_f32(const float* x_pad,
                                 int          T,
                                 int          H,
                                 int          W,
                                 int          C_in,
                                 int          C_out,
                                 const float* w_taps_27_co_ci,
                                 uint64_t     weight_owner_id,
                                 uint64_t     weight_cache_key,
                                 const float* bias,
                                 float*       y_out) {
    if (!x_pad || !w_taps_27_co_ci || !y_out || T <= 0 || H <= 0 || W <= 0 || C_in <= 0 || C_out <= 0) {
        return false;
    }

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    const int64_t macs = static_cast<int64_t>(T) * H * W * C_in * C_out * 27LL;
    if (macs >= 262144LL) {
        auto& rocm = RocmCodecBlasHost::instance();
        if (rocm.available() &&
            rocm.conv3d_3x3x3_f32(x_pad, T, H, W, C_in, C_out,
                                  w_taps_27_co_ci, weight_owner_id, weight_cache_key, bias, y_out)) {
            return true;
        }
    }
#else
    (void)weight_owner_id;
    (void)weight_cache_key;
#endif

    // Fast BLAS/SIMD fallback: pack weights [C_out, 27 * C_in] and execute frame-by-frame im2col + GEMM
    const int K_full = 27 * C_in;
    std::vector<float> w_flat(static_cast<size_t>(C_out) * static_cast<size_t>(K_full));
    for (int tap = 0; tap < 27; ++tap) {
        const float* wt = w_taps_27_co_ci + static_cast<size_t>(tap) * static_cast<size_t>(C_out) * static_cast<size_t>(C_in);
        for (int oc = 0; oc < C_out; ++oc) {
            std::memcpy(w_flat.data() + static_cast<size_t>(oc) * static_cast<size_t>(K_full) +
                            static_cast<size_t>(tap) * static_cast<size_t>(C_in),
                        wt + static_cast<size_t>(oc) * static_cast<size_t>(C_in),
                        static_cast<size_t>(C_in) * sizeof(float));
        }
    }

    const int H_pad = H + 2;
    const int W_pad = W + 2;
    const int M_frame = H * W;
    std::vector<float> im2col(static_cast<size_t>(M_frame) * static_cast<size_t>(K_full));

    for (int t = 0; t < T; ++t) {
        auto build_rows = [&](int64_t yb, int64_t ye) {
            for (int y = static_cast<int>(yb); y < static_cast<int>(ye); ++y) {
                for (int x = 0; x < W; ++x) {
                    float* dst = im2col.data() + (static_cast<size_t>(y) * static_cast<size_t>(W) +
                                                  static_cast<size_t>(x)) * static_cast<size_t>(K_full);
                    for (int dt = 0; dt < 3; ++dt) {
                        const size_t t_off = static_cast<size_t>(t + dt) * static_cast<size_t>(H_pad);
                        for (int dy = 0; dy < 3; ++dy) {
                            const size_t y_off = (t_off + static_cast<size_t>(y + dy)) * static_cast<size_t>(W_pad);
                            for (int dx = 0; dx < 3; ++dx) {
                                const int tap = (dt * 3 + dy) * 3 + dx;
                                const float* src = x_pad + (y_off + static_cast<size_t>(x + dx)) * static_cast<size_t>(C_in);
                                std::memcpy(dst + static_cast<size_t>(tap) * static_cast<size_t>(C_in),
                                            src, static_cast<size_t>(C_in) * sizeof(float));
                            }
                        }
                    }
                }
            }
        };
        auto& pool = CpuThreadPool::instance();
        if (pool.num_threads() > 1 && H >= 8 && static_cast<size_t>(M_frame) * K_full >= 65536u) {
            pool.parallel_for(0, H, std::max<int64_t>(2, H / (pool.num_threads() * 2)), build_rows);
        } else {
            build_rows(0, H);
        }

        float* y_frame = y_out + static_cast<size_t>(t) * static_cast<size_t>(M_frame) * static_cast<size_t>(C_out);
        if (!codec_host_matmul_f32(im2col.data(), w_flat.data(), bias,
                                   M_frame, C_out, K_full, /*b_transposed=*/true, y_frame, nullptr)) {
            return false;
        }
    }
    return true;
}

void codec_host_release_gpu_weights(uint64_t weight_owner_id) {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    RocmCodecBlasHost::instance().release_weights(weight_owner_id);
#else
    (void)weight_owner_id;
#endif
}

bool codec_host_run_ltx_vae_gpu(const LtxVaeGpuGraph& graph,
                                const float*          z_unnorm,
                                int                   t_lat,
                                int                   h_lat,
                                int                   w_lat,
                                int                   c_lat,
                                float*                out_rgb_f32) {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    return RocmCodecBlasHost::instance().run_ltx_vae_gpu(
        graph, z_unnorm, t_lat, h_lat, w_lat, c_lat, out_rgb_f32);
#else
    (void)graph; (void)z_unnorm; (void)t_lat; (void)h_lat; (void)w_lat; (void)c_lat; (void)out_rgb_f32;
    return false;
#endif
}

// ============================================================================
// Built-in Generic Model-Agnostic C++ Codec Operators (for `importcpp`)
// ============================================================================
namespace {

void emit_c_err(llmoo_c_bytes_sink_fn sink, void* ctx, const std::string& msg) {
    if (sink) sink(ctx, msg.data(), msg.size());
}

uint64_t fnv1a_64_bytes(const void* data, size_t n, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex_u64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// Extract embedded U8 "tokenizer_json" blob from a single-file safetensors header if present
bool extract_safetensors_embedded_tokenizer(const std::string& st_path,
                                            std::string&       out_tok_json_path,
                                            int32_t&           out_bos_id) {
    namespace fs = std::filesystem;
    std::ifstream ifs(st_path, std::ios::binary);
    if (!ifs) return false;
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (128ULL << 20)) return false;
    std::string raw(static_cast<size_t>(hdr_len), '\0');
    ifs.read(raw.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;
    auto hdr = nlohmann::json::parse(raw, nullptr, false);
    if (!hdr.is_object()) return false;

    // Inspect optional nested bos_token_id metadata generically (any config JSON string in __metadata__)
    if (hdr.contains("__metadata__") && hdr["__metadata__"].is_object()) {
        for (auto it = hdr["__metadata__"].begin(); it != hdr["__metadata__"].end(); ++it) {
            if (!it.value().is_string()) continue;
            auto j = nlohmann::json::parse(it.value().get<std::string>(), nullptr, false);
            if (!j.is_object()) continue;
            if (j.contains("text_config") && j["text_config"].is_object() &&
                j["text_config"].contains("bos_token_id") && j["text_config"]["bos_token_id"].is_number_integer()) {
                out_bos_id = j["text_config"]["bos_token_id"].get<int32_t>();
            } else if (j.contains("bos_token_id") && j["bos_token_id"].is_number_integer()) {
                out_bos_id = j["bos_token_id"].get<int32_t>();
            }
        }
    }

    if (!hdr.contains("tokenizer_json") || !hdr["tokenizer_json"].is_object() ||
        !hdr["tokenizer_json"].contains("data_offsets")) {
        return false;
    }
    const auto& offs = hdr["tokenizer_json"]["data_offsets"];
    if (!offs.is_array() || offs.size() != 2u) return false;
    const uint64_t beg = offs[0].get<uint64_t>();
    const uint64_t end = offs[1].get<uint64_t>();
    if (end <= beg) return false;
    const size_t nbytes = static_cast<size_t>(end - beg);

    std::error_code ec;
    const fs::path cache_dir = fs::temp_directory_path(ec) / "llmoo_tok_cache";
    fs::create_directories(cache_dir, ec);
    const std::string tag = hex_u64(fnv1a_64_bytes(st_path.data(), st_path.size()));
    const fs::path tok_file = cache_dir / ("tok_" + tag + "_" + std::to_string(nbytes) + ".json");
    if (!fs::exists(tok_file, ec) || fs::file_size(tok_file, ec) != nbytes) {
        ifs.seekg(static_cast<std::streamoff>(8ULL + hdr_len + beg), std::ios::beg);
        std::string buf(nbytes, '\0');
        ifs.read(buf.data(), static_cast<std::streamsize>(nbytes));
        if (!ifs) return false;
        std::ofstream ofs(tok_file, std::ios::binary | std::ios::trunc);
        ofs.write(buf.data(), static_cast<std::streamsize>(nbytes));
        if (!ofs) return false;
    }
    out_tok_json_path = tok_file.string();
    return true;
}

// ---------- 1. Generic Tokenizer Codec (`importcpp "tokenizer";`) ----------
struct GenericTokenizerHandle {
    std::mutex mu;
    struct CachedTok {
        ByteBpeTokenizer tok;
        int32_t          bos_id = -1;
    };
    std::unordered_map<std::string, CachedTok> cache;

    bool get_or_load(const std::string& path, CachedTok*& out_ct, std::string& out_err) {
        namespace fs = std::filesystem;
        auto it = cache.find(path);
        if (it != cache.end()) {
            out_ct = &it->second;
            return true;
        }
        CachedTok ct;
        bool ok = false;
        std::error_code ec;
        if (!path.empty() && fs::exists(path, ec)) {
            if (fs::is_regular_file(path, ec)) {
                const std::string ext = to_lower_ascii(fs::path(path).extension().string());
                if (ext == ".json") {
                    ok = ct.tok.load_hf_tokenizer_json(path);
                } else if (ext == ".safetensors") {
                    std::string extracted;
                    if (extract_safetensors_embedded_tokenizer(path, extracted, ct.bos_id)) {
                        ok = ct.tok.load_hf_tokenizer_json(extracted);
                    }
                    if (!ok) {
                        const std::string parent = fs::path(path).parent_path().string();
                        ok = ct.tok.load_hf_tokenizer_json(parent) ||
                             ct.tok.load_hf_vocab_merges(parent) ||
                             ct.tok.load_tiktoken(parent);
                    }
                } else {
                    io::ParsedModel meta;
                    if (io::inspect_model_metadata_file(path, meta, nullptr) && !meta.vocab.tokens.empty()) {
                        ct.tok.init(meta.vocab);
                        ct.bos_id = meta.vocab.bos_id;
                        ok = true;
                    } else {
                        const std::string parent = fs::path(path).parent_path().string();
                        ok = ct.tok.load_hf_tokenizer_json(parent) ||
                             ct.tok.load_hf_vocab_merges(parent) ||
                             ct.tok.load_tiktoken(parent);
                    }
                }
            } else if (fs::is_directory(path, ec)) {
                ok = ct.tok.load_hf_tokenizer_json(path) ||
                     ct.tok.load_hf_vocab_merges(path) ||
                     ct.tok.load_tiktoken(path);
            }
        }
        if (!ok) {
            out_err = "Generic tokenizer codec failed to load vocabulary from '" + path + "'";
            return false;
        }
        auto [ins_it, _] = cache.emplace(path, std::move(ct));
        out_ct = &ins_it->second;
        return true;
    }
};

llmoo_codec_handle_t* gen_tok_create(const char*, size_t, const llmoo_codec_host_api_v1*) {
    return reinterpret_cast<llmoo_codec_handle_t*>(new GenericTokenizerHandle());
}
void gen_tok_destroy(llmoo_codec_handle_t* h) {
    delete reinterpret_cast<GenericTokenizerHandle*>(h);
}
int32_t gen_tok_process(llmoo_codec_handle_t*          h,
                        const llmoo_c_tensor_view_t*   inputs,
                        size_t                         n_inputs,
                        const char*                    params_json,
                        size_t                         params_len,
                        const llmoo_codec_host_api_v1*,
                        llmoo_codec_tensor_sink_fn     out_sink,
                        void*                          out_ctx,
                        llmoo_c_bytes_sink_fn          err_sink,
                        void*                          err_ctx) {
    auto* th = reinterpret_cast<GenericTokenizerHandle*>(h);
    if (!th || !out_sink) return 0;
    nlohmann::json params = nlohmann::json::object();
    if (params_json && params_len > 0) {
        auto parsed = nlohmann::json::parse(params_json, params_json + params_len, nullptr, false);
        if (parsed.is_object()) params = std::move(parsed);
    }

    const std::string mode       = params.value("mode", "encode");
    const std::string model_path = params.value("model_path",
                                                params.value("tokenizer_path",
                                                             params.value("weights", "")));
    std::lock_guard<std::mutex> lk(th->mu);
    GenericTokenizerHandle::CachedTok* ct = nullptr;
    std::string err;
    if (!th->get_or_load(model_path, ct, err)) {
        emit_c_err(err_sink, err_ctx, err);
        return 0;
    }

    if (mode == "decode") {
        std::vector<int32_t> ids;
        if (n_inputs > 0 && inputs && inputs[0].data && inputs[0].byte_size > 0) {
            if (inputs[0].dtype == static_cast<int32_t>(DType::I32)) {
                const size_t n = inputs[0].byte_size / sizeof(int32_t);
                ids.resize(n);
                std::memcpy(ids.data(), inputs[0].data, n * sizeof(int32_t));
            } else {
                const size_t n = inputs[0].byte_size / sizeof(float);
                const auto* fp = reinterpret_cast<const float*>(inputs[0].data);
                ids.resize(n);
                for (size_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>(std::lround(fp[i]));
            }
        }
        std::string text;
        for (int32_t id : ids) {
            const String piece = ct->tok.decode_token(id);
            text.append(piece.c_str(), piece.size());
        }
        const int64_t dims[1] = {static_cast<int64_t>(text.size())};
        return out_sink(out_ctx, "text", dims, 1, kCodecDTypeBytes, text.data(), text.size());
    }

    // mode == "encode"
    std::string text = params.value("text", "");
    if (text.empty() && n_inputs > 0 && inputs && inputs[0].data && inputs[0].byte_size > 0) {
        text.assign(reinterpret_cast<const char*>(inputs[0].data), inputs[0].byte_size);
    }
    if (params.value("strip", false)) {
        text = trim_ascii(text);
    }
    const bool add_bos     = params.value("add_bos", false);
    const int  explicit_bos = params.value("bos_id", -1);
    const int  max_len     = params.value("max_len", 0);
    const int  fallback_id = params.value("fallback_id", -1);

    std::vector<int32_t> ids = ct->tok.encode(String(text), /*add_bos=*/false);
    if (add_bos) {
        const int32_t bos = (explicit_bos >= 0) ? static_cast<int32_t>(explicit_bos) : ct->bos_id;
        if (bos >= 0 && (ids.empty() || ids[0] != bos)) {
            ids.insert(ids.begin(), bos);
        }
    }
    if (ids.empty() && fallback_id >= 0) {
        ids.push_back(static_cast<int32_t>(fallback_id));
    }
    if (max_len > 0 && static_cast<int>(ids.size()) > max_len) {
        ids.resize(static_cast<size_t>(max_len));
    }
    const int64_t dims[2] = {1, static_cast<int64_t>(ids.size())};
    return out_sink(out_ctx, "tokens", dims, 2, static_cast<int32_t>(DType::I32),
                    ids.data(), ids.size() * sizeof(int32_t));
}

// ---------- 2. Generic Video Muxer Codec (`importcpp "video_muxer";`) ----------
struct GenericStatelessCodecHandle { int dummy = 0; };

llmoo_codec_handle_t* gen_stateless_create(const char*, size_t, const llmoo_codec_host_api_v1*) {
    return reinterpret_cast<llmoo_codec_handle_t*>(new GenericStatelessCodecHandle());
}
void gen_stateless_destroy(llmoo_codec_handle_t* h) {
    delete reinterpret_cast<GenericStatelessCodecHandle*>(h);
}

std::vector<uint8_t> encode_wav_pcm16_interleaved(const float* pcm, int channels, size_t n_samples, int sample_rate) {
    const uint16_t num_ch      = static_cast<uint16_t>(std::clamp(channels, 1, 2));
    const uint16_t bits        = 16;
    const uint32_t data_bytes  = static_cast<uint32_t>(n_samples * num_ch * 2);
    const uint32_t riff_size   = 36 + data_bytes;
    const uint32_t fmt_size    = 16;
    const uint16_t audio_fmt   = 1;
    const uint32_t sr32        = static_cast<uint32_t>(std::max(8000, sample_rate));
    const uint32_t byte_rate   = sr32 * num_ch * 2;
    const uint16_t block_align = num_ch * 2;

    std::vector<uint8_t> out(44u + data_bytes);
    auto wr = [&](size_t off, const void* src, size_t sz) { std::memcpy(out.data() + off, src, sz); };
    wr(0,  "RIFF", 4);
    wr(4,  &riff_size, 4);
    wr(8,  "WAVEfmt ", 8);
    wr(16, &fmt_size, 4);
    wr(20, &audio_fmt, 2);
    wr(22, &num_ch, 2);
    wr(24, &sr32, 4);
    wr(28, &byte_rate, 4);
    wr(32, &block_align, 2);
    wr(34, &bits, 2);
    wr(36, "data", 4);
    wr(40, &data_bytes, 4);

    auto* dst = reinterpret_cast<int16_t*>(out.data() + 44u);
    if (num_ch == 1) {
        for (size_t i = 0; i < n_samples; ++i) {
            const float v = std::isfinite(pcm[i]) ? std::clamp(pcm[i], -1.0f, 1.0f) : 0.0f;
            dst[i] = static_cast<int16_t>(std::lround(v * 32767.0f));
        }
    } else {
        const float* ch0 = pcm;
        const float* ch1 = pcm + n_samples;
        for (size_t i = 0; i < n_samples; ++i) {
            const float v0 = std::isfinite(ch0[i]) ? std::clamp(ch0[i], -1.0f, 1.0f) : 0.0f;
            const float v1 = std::isfinite(ch1[i]) ? std::clamp(ch1[i], -1.0f, 1.0f) : 0.0f;
            dst[i * 2 + 0] = static_cast<int16_t>(std::lround(v0 * 32767.0f));
            dst[i * 2 + 1] = static_cast<int16_t>(std::lround(v1 * 32767.0f));
        }
    }
    return out;
}

int32_t gen_video_muxer_process(llmoo_codec_handle_t*,
                                const llmoo_c_tensor_view_t*   inputs,
                                size_t                         n_inputs,
                                const char*                    params_json,
                                size_t                         params_len,
                                const llmoo_codec_host_api_v1*,
                                llmoo_codec_tensor_sink_fn     out_sink,
                                void*                          out_ctx,
                                llmoo_c_bytes_sink_fn          err_sink,
                                void*                          err_ctx) {
    if (!out_sink || !inputs || n_inputs == 0 || !inputs[0].data) {
        emit_c_err(err_sink, err_ctx, "video_muxer requires RGB float32 tensor as input 0");
        return 0;
    }
    nlohmann::json params = nlohmann::json::object();
    if (params_json && params_len > 0) {
        auto parsed = nlohmann::json::parse(params_json, params_json + params_len, nullptr, false);
        if (parsed.is_object()) params = std::move(parsed);
    }

    const auto& rgb_v = inputs[0];
    int F = params.value("frames", 0);
    int H = params.value("height", 0);
    int W = params.value("width",  0);
    if (rgb_v.n_dims == 4) {
        if (F <= 0) F = static_cast<int>(rgb_v.dims[0]);
        if (H <= 0) H = static_cast<int>(rgb_v.dims[1]);
        if (W <= 0) W = static_cast<int>(rgb_v.dims[2]);
    } else if (rgb_v.n_dims == 3) {
        if (F <= 0) F = 1;
        if (H <= 0) H = static_cast<int>(rgb_v.dims[0]);
        if (W <= 0) W = static_cast<int>(rgb_v.dims[1]);
    }
    const size_t total_f32 = rgb_v.byte_size / sizeof(float);
    if (F <= 0 || H <= 0 || W <= 0 || total_f32 < static_cast<size_t>(F) * H * W * 3u) {
        emit_c_err(err_sink, err_ctx, "video_muxer: invalid RGB frame dimensions");
        return 0;
    }
    const float fps         = params.value("fps", 24.0f);
    const int   crf         = params.value("crf", 18);
    const int   sample_rate = params.value("sample_rate", 32000);
    const std::string out_path = params.value("out_path", "");

#if defined(__EMSCRIPTEN__)
    emit_c_err(err_sink, err_ctx, "video_muxer ffmpeg pipe is unavailable in WASM");
    return 0;
#else
    namespace fs = std::filesystem;
    static std::atomic<uint64_t> s_seq{1};
    std::error_code ec;
    const fs::path tdir = fs::temp_directory_path(ec) / "llmoo_muxer_tmp";
    fs::create_directories(tdir, ec);
    const uint64_t seq = s_seq.fetch_add(1);
    const std::string tmp_mp4 = (tdir / ("mux_" + std::to_string(seq) + ".mp4")).string();
    std::string tmp_wav;

    if (n_inputs >= 2 && inputs[1].data && inputs[1].byte_size >= sizeof(float)) {
        const auto& av = inputs[1];
        int ch = 1;
        size_t ns = av.byte_size / sizeof(float);
        if (av.n_dims >= 2 && av.dims[0] == 2) {
            ch = 2;
            ns = static_cast<size_t>(av.dims[1]);
        }
        if (ns > 0) {
            auto wav_bytes = encode_wav_pcm16_interleaved(
                reinterpret_cast<const float*>(av.data), ch, ns, sample_rate);
            tmp_wav = (tdir / ("mux_" + std::to_string(seq) + ".wav")).string();
            std::ofstream wfs(tmp_wav, std::ios::binary | std::ios::trunc);
            wfs.write(reinterpret_cast<const char*>(wav_bytes.data()),
                      static_cast<std::streamsize>(wav_bytes.size()));
        }
    }

    std::ostringstream cmd;
    cmd << "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s " << W << "x" << H
        << " -r " << fps << " -i - ";
    if (!tmp_wav.empty()) cmd << "-i '" << tmp_wav << "' ";
    cmd << "-c:v libx264 -preset veryfast -crf " << crf << " -pix_fmt yuv420p ";
    if (!tmp_wav.empty()) cmd << "-c:a aac -b:a 192k -shortest ";
    cmd << "-movflags +faststart '" << tmp_mp4 << "'";

    FILE* pipe = ::popen(cmd.str().c_str(), "w");
    if (!pipe) {
        if (!tmp_wav.empty()) fs::remove(tmp_wav, ec);
        emit_c_err(err_sink, err_ctx, "video_muxer: failed to spawn ffmpeg");
        return 0;
    }

    const float* rgb = reinterpret_cast<const float*>(rgb_v.data);
    const size_t frame_elems = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u;
    std::vector<uint8_t> u8(frame_elems);
    for (int f = 0; f < F; ++f) {
        const float* src = rgb + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            const float v = std::clamp(src[i] * 255.0f, 0.0f, 255.0f);
            u8[i] = static_cast<uint8_t>(std::lround(v));
        }
        if (std::fwrite(u8.data(), 1, frame_elems, pipe) != frame_elems) {
            ::pclose(pipe);
            fs::remove(tmp_mp4, ec);
            if (!tmp_wav.empty()) fs::remove(tmp_wav, ec);
            emit_c_err(err_sink, err_ctx, "video_muxer: ffmpeg write failed");
            return 0;
        }
    }
    const int rc = ::pclose(pipe);
    if (!tmp_wav.empty()) fs::remove(tmp_wav, ec);
    if (rc != 0) {
        fs::remove(tmp_mp4, ec);
        emit_c_err(err_sink, err_ctx, "video_muxer: ffmpeg exited with status " + std::to_string(rc));
        return 0;
    }

    std::ifstream ifs(tmp_mp4, std::ios::binary | std::ios::ate);
    if (!ifs) {
        fs::remove(tmp_mp4, ec);
        emit_c_err(err_sink, err_ctx, "video_muxer: failed to read muxed mp4");
        return 0;
    }
    const auto sz = ifs.tellg();
    std::vector<uint8_t> mp4_bytes(static_cast<size_t>(std::max<std::streamoff>(0, sz)));
    ifs.seekg(0, std::ios::beg);
    if (!mp4_bytes.empty()) ifs.read(reinterpret_cast<char*>(mp4_bytes.data()), sz);
    ifs.close();

    if (!out_path.empty()) {
        if (fs::path(out_path).has_parent_path()) fs::create_directories(fs::path(out_path).parent_path(), ec);
        fs::copy_file(tmp_mp4, out_path, fs::copy_options::overwrite_existing, ec);
    }
    fs::remove(tmp_mp4, ec);

    const int64_t dims[1] = {static_cast<int64_t>(mp4_bytes.size())};
    return out_sink(out_ctx, "mp4", dims, 1, kCodecDTypeBytes, mp4_bytes.data(), mp4_bytes.size());
#endif
}

// ---------- 3. Generic Image Codec (`importcpp "image_codec";`) ----------
int32_t gen_image_codec_process(llmoo_codec_handle_t*,
                                const llmoo_c_tensor_view_t*   inputs,
                                size_t                         n_inputs,
                                const char*                    params_json,
                                size_t                         params_len,
                                const llmoo_codec_host_api_v1*,
                                llmoo_codec_tensor_sink_fn     out_sink,
                                void*                          out_ctx,
                                llmoo_c_bytes_sink_fn          err_sink,
                                void*                          err_ctx) {
    if (!out_sink || !inputs || n_inputs == 0 || !inputs[0].data) {
        emit_c_err(err_sink, err_ctx, "image_codec requires input tensor or bytes");
        return 0;
    }
    nlohmann::json params = nlohmann::json::object();
    if (params_json && params_len > 0) {
        auto parsed = nlohmann::json::parse(params_json, params_json + params_len, nullptr, false);
        if (parsed.is_object()) params = std::move(parsed);
    }
    const std::string mode = params.value("mode", "encode");
    if (mode == "decode" || mode == "decode_png") {
        std::string raw(reinterpret_cast<const char*>(inputs[0].data), inputs[0].byte_size);
        media::ImageInfo info;
        if (!media::inspect_or_decode_image(raw, info) || info.width <= 0 || info.height <= 0) {
            emit_c_err(err_sink, err_ctx, "image_codec: failed to decode image bytes");
            return 0;
        }
        const size_t n = static_cast<size_t>(info.height) * static_cast<size_t>(info.width) * 3u;
        std::vector<float> rgb(n, 0.0f);
        for (size_t i = 0; i < std::min(n, info.rgb.size()); ++i) {
            rgb[i] = static_cast<float>(info.rgb[i]) / 255.0f;
        }
        const int64_t dims[3] = {info.height, info.width, 3};
        return out_sink(out_ctx, "rgb", dims, 3, static_cast<int32_t>(DType::F32),
                        rgb.data(), rgb.size() * sizeof(float));
    }

    // mode == "encode" / "encode_png"
    const auto& v = inputs[0];
    int F = 1, H = params.value("height", 0), W = params.value("width", 0);
    if (v.n_dims == 4) {
        F = static_cast<int>(v.dims[0]);
        if (H <= 0) H = static_cast<int>(v.dims[1]);
        if (W <= 0) W = static_cast<int>(v.dims[2]);
    } else if (v.n_dims == 3) {
        if (H <= 0) H = static_cast<int>(v.dims[0]);
        if (W <= 0) W = static_cast<int>(v.dims[1]);
    }
    const size_t frame_elems = static_cast<size_t>(std::max(1, H)) * static_cast<size_t>(std::max(1, W)) * 3u;
    const size_t total_f32 = v.byte_size / sizeof(float);
    if (H <= 0 || W <= 0 || total_f32 < frame_elems) {
        emit_c_err(err_sink, err_ctx, "image_codec: invalid RGB dimensions for PNG encoding");
        return 0;
    }
    const int avail_f = std::max(1, static_cast<int>(total_f32 / frame_elems));
    int frame_idx = params.value("frame_idx", -1);
    if (frame_idx < 0) frame_idx = avail_f + frame_idx;
    frame_idx = std::clamp(frame_idx, 0, avail_f - 1);

    const float* fp = reinterpret_cast<const float*>(v.data) + static_cast<size_t>(frame_idx) * frame_elems;
    std::vector<uint8_t> u8(frame_elems);
    for (size_t i = 0; i < frame_elems; ++i) {
        u8[i] = static_cast<uint8_t>(std::lround(std::clamp(fp[i] * 255.0f, 0.0f, 255.0f)));
    }
    std::string png = media::encode_rgb_png(u8, W, H);
    const int64_t dims[1] = {static_cast<int64_t>(png.size())};
    return out_sink(out_ctx, "png", dims, 1, kCodecDTypeBytes, png.data(), png.size());
}

// ---------- 4. Generic Audio Codec (`importcpp "audio_codec";`) ----------
int32_t gen_audio_codec_process(llmoo_codec_handle_t*,
                                const llmoo_c_tensor_view_t*   inputs,
                                size_t                         n_inputs,
                                const char*                    params_json,
                                size_t                         params_len,
                                const llmoo_codec_host_api_v1*,
                                llmoo_codec_tensor_sink_fn     out_sink,
                                void*                          out_ctx,
                                llmoo_c_bytes_sink_fn          err_sink,
                                void*                          err_ctx) {
    if (!out_sink || !inputs || n_inputs == 0 || !inputs[0].data) {
        emit_c_err(err_sink, err_ctx, "audio_codec requires input tensor or WAV bytes");
        return 0;
    }
    nlohmann::json params = nlohmann::json::object();
    if (params_json && params_len > 0) {
        auto parsed = nlohmann::json::parse(params_json, params_json + params_len, nullptr, false);
        if (parsed.is_object()) params = std::move(parsed);
    }
    const std::string mode = params.value("mode", "encode_wav");
    if (mode == "decode_wav") {
        const int target_sr = params.value("sample_rate", 16000);
        std::string raw(reinterpret_cast<const char*>(inputs[0].data), inputs[0].byte_size);
        media::WavAudio wav;
        if (!media::read_wav_bytes(raw, wav, target_sr)) {
            emit_c_err(err_sink, err_ctx, "audio_codec: failed to decode WAV bytes");
            return 0;
        }
        const int64_t dims[2] = {1, static_cast<int64_t>(wav.samples.size())};
        return out_sink(out_ctx, "pcm", dims, 2, static_cast<int32_t>(DType::F32),
                        wav.samples.data(), wav.samples.size() * sizeof(float));
    }
    if (mode == "log_mel") {
        const int sr = params.value("sample_rate", 16000);
        const size_t n = inputs[0].byte_size / sizeof(float);
        std::vector<float> pcm(n);
        if (n > 0) std::memcpy(pcm.data(), inputs[0].data, n * sizeof(float));
        int n_frames = 0;
        std::vector<float> mel = media::compute_log_mel_80(pcm, n_frames, sr);
        const int64_t dims[3] = {1, n_frames, 80};
        return out_sink(out_ctx, "mel", dims, 3, static_cast<int32_t>(DType::F32),
                        mel.data(), mel.size() * sizeof(float));
    }

    // mode == "encode_wav"
    const int sr = params.value("sample_rate", 32000);
    int ch = params.value("channels", 0);
    size_t ns = inputs[0].byte_size / sizeof(float);
    if (ch <= 0) {
        if (inputs[0].n_dims >= 2 && inputs[0].dims[0] == 2) {
            ch = 2;
            ns = static_cast<size_t>(inputs[0].dims[1]);
        } else {
            ch = 1;
        }
    } else if (ch == 2) {
        ns /= 2u;
    }
    auto wav_bytes = encode_wav_pcm16_interleaved(
        reinterpret_cast<const float*>(inputs[0].data), ch, ns, sr);
    const int64_t dims[1] = {static_cast<int64_t>(wav_bytes.size())};
    return out_sink(out_ctx, "wav", dims, 1, kCodecDTypeBytes, wav_bytes.data(), wav_bytes.size());
}

bool is_cpp_source_ext(const std::string& p) {
    return ends_with_ci(p, ".cpp") || ends_with_ci(p, ".cc") || ends_with_ci(p, ".cxx") || ends_with_ci(p, ".c");
}

bool compile_cpp_codec_source_to_dso(const std::string& src_path,
                                     std::string&       out_dso_path,
                                     std::string*       out_err) {
#if defined(__EMSCRIPTEN__) || defined(_WIN32)
    (void)src_path; (void)out_dso_path;
    if (out_err) *out_err = "On-demand .cpp codec compilation is unsupported on this platform";
    return false;
#else
    namespace fs = std::filesystem;
    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs) {
        if (out_err) *out_err = "Cannot open C++ codec source file: " + src_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src_text = oss.str();

    std::string inc_dir;
#ifdef LLMOO_SOURCE_DIR
    inc_dir = std::string(LLMOO_SOURCE_DIR) + "/include";
#endif
    if (inc_dir.empty() || !fs::is_directory(inc_dir)) {
        std::error_code ec;
        if (fs::is_directory("include/llmoo", ec)) inc_dir = fs::weakly_canonical("include", ec).string();
    }

    const uint64_t h = fnv1a_64_bytes(src_text.data(), src_text.size(),
                                      fnv1a_64_bytes(inc_dir.data(), inc_dir.size()));
    std::error_code ec;
    const fs::path cache_dir = fs::path(expand_tilde("~/.llmoo/codec_cache"));
    fs::create_directories(cache_dir, ec);
#if defined(__APPLE__)
    const char* ext = ".dylib";
#else
    const char* ext = ".so";
#endif
    const fs::path dso_path = cache_dir / ("codec_" + hex_u64(h) + ext);
    if (fs::is_regular_file(dso_path, ec) && fs::file_size(dso_path, ec) > 0) {
        out_dso_path = dso_path.string();
        return true;
    }

    const fs::path tmp_dso = cache_dir / ("codec_" + hex_u64(h) + ".tmp" + ext);
    const bool is_c = ends_with_ci(src_path, ".c");
    std::ostringstream cmd;
    cmd << (is_c ? "cc -std=c99 " : "c++ -std=c++20 ")
        << "-O3 -shared -fPIC ";
    if (!inc_dir.empty()) cmd << "-I'" << inc_dir << "' ";
    cmd << "'" << src_path << "' -o '" << tmp_dso.string() << "' 2>&1";

    FILE* p = ::popen(cmd.str().c_str(), "r");
    if (!p) {
        if (out_err) *out_err = "Failed to invoke compiler for C++ codec: " + src_path;
        return false;
    }
    std::string build_log;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p)) build_log += buf;
    const int rc = ::pclose(p);
    if (rc != 0) {
        fs::remove(tmp_dso, ec);
        if (out_err) *out_err = "Failed to compile C++ codec '" + src_path + "':\n" + build_log;
        return false;
    }
    fs::rename(tmp_dso, dso_path, ec);
    if (ec) {
        out_dso_path = tmp_dso.string();
    } else {
        out_dso_path = dso_path.string();
    }
    return true;
#endif
}

} // namespace

const llmoo_codec_plugin_v1* builtin_generic_tokenizer_codec_plugin() {
    static const llmoo_codec_plugin_v1 kPlugin = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_plugin_v1),
        "tokenizer",
        "Generic Multi-Format Tokenizer (HF/GGUF/Tiktoken/Safetensors)",
        LLMOO_CODEC_ROLE_BOTH,
        LLMOO_CODEC_MODALITY_TEXT_COND,
        "",
        10,
        &gen_tok_create,
        &gen_tok_destroy,
        nullptr,
        &gen_tok_process,
    };
    return &kPlugin;
}

const llmoo_codec_plugin_v1* builtin_generic_video_muxer_codec_plugin() {
    static const llmoo_codec_plugin_v1 kPlugin = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_plugin_v1),
        "video_muxer",
        "Generic Video+Audio MP4 Muxer",
        LLMOO_CODEC_ROLE_DECODER,
        LLMOO_CODEC_MODALITY_VIDEO_LATENT_VAE,
        "",
        10,
        &gen_stateless_create,
        &gen_stateless_destroy,
        nullptr,
        &gen_video_muxer_process,
    };
    return &kPlugin;
}

const llmoo_codec_plugin_v1* builtin_generic_image_codec_plugin() {
    static const llmoo_codec_plugin_v1 kPlugin = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_plugin_v1),
        "image_codec",
        "Generic PNG Image Encoder/Decoder",
        LLMOO_CODEC_ROLE_BOTH,
        LLMOO_CODEC_MODALITY_IMAGE_LATENT_VAE,
        "",
        10,
        &gen_stateless_create,
        &gen_stateless_destroy,
        nullptr,
        &gen_image_codec_process,
    };
    return &kPlugin;
}

const llmoo_codec_plugin_v1* builtin_generic_audio_codec_plugin() {
    static const llmoo_codec_plugin_v1 kPlugin = {
        LLMOO_CODEC_PLUGIN_ABI_VERSION,
        sizeof(llmoo_codec_plugin_v1),
        "audio_codec",
        "Generic WAV PCM16 & Log-Mel Audio Codec",
        LLMOO_CODEC_ROLE_BOTH,
        LLMOO_CODEC_MODALITY_AUDIO_VOCODER,
        "",
        10,
        &gen_stateless_create,
        &gen_stateless_destroy,
        nullptr,
        &gen_audio_codec_process,
    };
    return &kPlugin;
}

bool resolve_importcpp_codec(const std::string& spec_raw,
                             const std::string& base_dir,
                             CodecPluginInfo&   out_info,
                             std::string*       out_err) {
    namespace fs = std::filesystem;
    const std::string spec = trim_ascii(spec_raw);
    if (spec.empty()) {
        if (out_err) *out_err = "Empty importcpp codec specification";
        return false;
    }

    // 1. Canonical built-in generic aliases
    const std::string low = to_lower_ascii(spec);
    std::string canonical_id = low;
    if (low == "text_tokenizer" || low == "bpe_tokenizer" || low == "hf_tokenizer") canonical_id = "tokenizer";
    else if (low == "mp4_muxer" || low == "mp4_encoder" || low == "mp4_codec")    canonical_id = "video_muxer";
    else if (low == "png_codec" || low == "png_encoder")                           canonical_id = "image_codec";
    else if (low == "wav_codec" || low == "audio_dsp")                             canonical_id = "audio_codec";

    // 2. Check for .cpp / .c source file path (JIT-compiled & cached via C99 ABI v1)
    if (is_cpp_source_ext(spec)) {
        std::error_code ec;
        fs::path cand(expand_tilde(spec));
        if (!cand.is_absolute() && !base_dir.empty()) {
            fs::path rel = (fs::path(base_dir) / cand).lexically_normal();
            if (fs::is_regular_file(rel, ec)) cand = rel;
        }
        if (!fs::is_regular_file(cand, ec)) {
            if (out_err) *out_err = "Cannot find C++ codec source '" + spec + "'";
            return false;
        }
        std::string dso_path;
        if (!compile_cpp_codec_source_to_dso(cand.string(), dso_path, out_err)) {
            return false;
        }
        return load_codec_plugin_from_path(dso_path, &out_info, out_err);
    }

    // 3. Check for explicit .dylib/.so/.dll path relative to base_dir or CWD
    if (looks_like_library_path(spec)) {
        std::error_code ec;
        fs::path cand(expand_tilde(spec));
        if (!cand.is_absolute() && !base_dir.empty()) {
            fs::path rel = (fs::path(base_dir) / cand).lexically_normal();
            if (fs::is_regular_file(rel, ec)) cand = rel;
        }
        return load_codec_plugin_from_path(cand.string(), &out_info, out_err);
    }

    // 4. Resolve by registered plugin ID (dynamic plugins take priority over static built-ins)
    return resolve_codec_for_arch("*", 0, 0, canonical_id, out_info, out_err);
}

} // namespace llmoo
