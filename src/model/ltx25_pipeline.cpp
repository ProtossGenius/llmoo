#include "llmoo/model/ltx25_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace llmoo {

namespace {

constexpr float kDistilledSigmas[9] = {
    1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f
};
constexpr float kStage2DistilledSigmas[4] = {
    0.909375f, 0.725f, 0.421875f, 0.0f
};

std::string get_exe_dir() {
    namespace fs = std::filesystem;
#ifdef __APPLE__
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            return fs::path(buf.c_str()).parent_path().string();
        }
    }
#elif defined(__linux__)
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf).parent_path().string();
    }
#endif
    return ".";
}

bool read_f32_file(const std::string& path, std::vector<float>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open f32 file: " + path;
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        if (err) *err = "Invalid f32 file size: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz / 4));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return static_cast<bool>(ifs);
}

bool write_f32_file(const std::string& path, const std::vector<float>& data) {
    namespace fs = std::filesystem;
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(ofs);
}

// Convert [C, T, H, W] -> patchified [T*H*W, C] (exact VideoLatentPatchifier(patch_size=1))
void ncthw_to_tokens(const float* src, int C, int T, int H, int W, float* dst) {
    const int L = T * H * W;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                const int tok = (t * H + h) * W + w;
                float* d = dst + static_cast<size_t>(tok) * static_cast<size_t>(C);
                for (int c = 0; c < C; ++c) {
                    d[c] = src[((static_cast<size_t>(c) * T + t) * H + h) * W + w];
                }
            }
        }
    }
}

// Convert patchified [T*H*W, C] -> [C, T, H, W]
void tokens_to_ncthw(const float* src, int C, int T, int H, int W, float* dst) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                const int tok = (t * H + h) * W + w;
                const float* s = src + static_cast<size_t>(tok) * static_cast<size_t>(C);
                for (int c = 0; c < C; ++c) {
                    dst[((static_cast<size_t>(c) * T + t) * H + h) * W + w] = s[c];
                }
            }
        }
    }
}

// Audio [C=8, T_aud, F=16] -> patchified [T_aud, 128] (exact AudioPatchifier: "b c t f -> b t (c f)")
void audio_nctm_to_tokens(const float* src, int C, int T_aud, int F, float* dst) {
    const int D = C * F;
    for (int t = 0; t < T_aud; ++t) {
        float* d = dst + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int c = 0; c < C; ++c) {
            for (int f = 0; f < F; ++f) {
                d[c * F + f] = src[(static_cast<size_t>(c) * T_aud + t) * F + f];
            }
        }
    }
}

// Audio patchified [T_aud, 128] -> [C=8, T_aud, F=16]
void audio_tokens_to_nctm(const float* src, int C, int T_aud, int F, float* dst) {
    const int D = C * F;
    for (int t = 0; t < T_aud; ++t) {
        const float* s = src + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int c = 0; c < C; ++c) {
            for (int f = 0; f < F; ++f) {
                dst[(static_cast<size_t>(c) * T_aud + t) * F + f] = s[c * F + f];
            }
        }
    }
}

// Slice tail `k` temporal frames from [C, T, H, W] -> [C, k, H, W]
std::vector<float> slice_video_tail_ncthw(const std::vector<float>& src, int C, int T, int H, int W, int k) {
    k = std::min(k, T);
    std::vector<float> out(static_cast<size_t>(C) * k * H * W);
    const size_t hw = static_cast<size_t>(H) * W;
    const int t0 = T - k;
    for (int c = 0; c < C; ++c) {
        const float* sp = src.data() + (static_cast<size_t>(c) * T + t0) * hw;
        float*       dp = out.data() + (static_cast<size_t>(c) * k) * hw;
        std::memcpy(dp, sp, static_cast<size_t>(k) * hw * sizeof(float));
    }
    return out;
}

// Slice tail `k` frames from audio [C=8, T_aud, F=16] -> [C=8, k, F=16]
std::vector<float> slice_audio_tail_nctm(const std::vector<float>& src, int C, int T_aud, int F, int k) {
    k = std::min(k, T_aud);
    std::vector<float> out(static_cast<size_t>(C) * k * F);
    const int t0 = T_aud - k;
    for (int c = 0; c < C; ++c) {
        const float* sp = src.data() + (static_cast<size_t>(c) * T_aud + t0) * F;
        float*       dp = out.data() + (static_cast<size_t>(c) * k) * F;
        std::memcpy(dp, sp, static_cast<size_t>(k) * F * sizeof(float));
    }
    return out;
}

// Linear video overlap blend (exact LTX-2.5 _crossfade_video_overlap)
void crossfade_video_overlap_inplace(float* prev_tail, const float* next_overlap, int count, int H, int W) {
    const size_t frame_elems = static_cast<size_t>(H) * W * 3;
    for (int f = 0; f < count; ++f) {
        const float w = static_cast<float>(f + 1) / static_cast<float>(count + 1);
        const float omw = 1.0f - w;
        float*       p = prev_tail + static_cast<size_t>(f) * frame_elems;
        const float* q = next_overlap + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            p[i] = omw * p[i] + w * q[i];
        }
    }
}

} // namespace

Ltx25Pipeline::~Ltx25Pipeline() {
    release();
}

void Ltx25Pipeline::release() {
    if (ops_ && ctx_) {
        ops_->destroy(ctx_);
        ctx_ = nullptr;
    }
    ops_ = nullptr;
#ifndef _WIN32
    if (dl_handle_) {
        ::dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
#endif
    has_vae_ = false;
    has_up_  = false;
}

int Ltx25Pipeline::audio_latent_frames_for_duration(double duration_sec) noexcept {
    // Exact AudioLatentShape.from_duration:
    //   audio_sample_rate=16000, hop_length=160, downsample_factor=4 -> latent_fps = 16000/(160*4) = 25.0 Hz
    //   frames = round(duration_sec * 16000 / 160 / 4) (matches ltx_core/types.py!)
    constexpr double kAudioLatentFps = 16000.0 / (160.0 * 4.0);
    return std::max(1, static_cast<int>(std::round(duration_sec * kAudioLatentFps)));
}

void Ltx25Pipeline::compute_video_split_rope(int T, int H, int W, float fps,
                                             std::vector<float>& out_cos,
                                             std::vector<float>& out_sin,
                                             std::vector<float>& out_cross_cos,
                                             std::vector<float>& out_cross_sin) {
    // Exact match to LTX-2.5:
    //   - VideoLatentTools: causal_fix=True, scale_factors=(8, 32, 32), positions[:,0] /= fps
    //   - use_middle_indices_grid=True -> mid = (start + end) / 2.0
    //   - double_precision_rope=True -> generate_freq_grid_np(10000.0, n_pos_dims, inner_dim)
    //   - rope_type = SPLIT -> shape [H_heads, L_vid, head_dim/2]
    constexpr double kTheta = 10000.0;
    constexpr double kHalfPi = 1.57079632679489661923;
    const int L = T * H * W;

    // 1. Video 3D RoPE: inner_dim = 4096, heads = 32, head_dim = 128, n_pos = 3
    {
        constexpr int kInner = 4096;
        constexpr int kHeads = 32;
        constexpr int kHalfHead = 64;
        constexpr int kExpectedFreqs = kInner / 2; // 2048
        constexpr int kNFreq = kInner / 6;         // 682
        constexpr int kPadSize = kExpectedFreqs - 3 * kNFreq; // 2048 - 2046 = 2
        constexpr double kMaxPos[3] = {20.0, 2048.0, 2048.0};

        std::vector<double> indices(kNFreq);
        for (int k = 0; k < kNFreq; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(kNFreq - 1);
            indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
        }

        out_cos.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 1.0f);
        out_sin.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 0.0f);

        std::vector<float> row_cos(kExpectedFreqs, 1.0f);
        std::vector<float> row_sin(kExpectedFreqs, 0.0f);

        for (int it = 0; it < T; ++it) {
            // get_pixel_coords with causal_fix=True for axis 0 (scale=8):
            //   start = max(0, it*8 + 1 - 8), end = max(0, (it+1)*8 + 1 - 8)
            const double t_start = std::max(0.0, static_cast<double>(it * 8 - 7)) / static_cast<double>(fps);
            const double t_end   = std::max(0.0, static_cast<double>((it + 1) * 8 - 7)) / static_cast<double>(fps);
            const double t_mid   = 0.5 * (t_start + t_end);
            const double s_t     = (t_mid / kMaxPos[0]) * 2.0 - 1.0;

            for (int ih = 0; ih < H; ++ih) {
                const double h_mid = 0.5 * (static_cast<double>(ih * 32) + static_cast<double>((ih + 1) * 32));
                const double s_h   = (h_mid / kMaxPos[1]) * 2.0 - 1.0;

                for (int iw = 0; iw < W; ++iw) {
                    const double w_mid = 0.5 * (static_cast<double>(iw * 32) + static_cast<double>((iw + 1) * 32));
                    const double s_w   = (w_mid / kMaxPos[2]) * 2.0 - 1.0;

                    const double s_coord[3] = {s_t, s_h, s_w};
                    for (int p = 0; p < kPadSize; ++p) {
                        row_cos[p] = 1.0f;
                        row_sin[p] = 0.0f;
                    }
                    // generate_freqs: (indices * (frac*2-1)).transpose(-1, -2).flatten(2)
                    // indices shape [kNFreq], frac shape [3, 1] -> outer [3, kNFreq], transpose -> [kNFreq, 3] -> flatten:
                    // WAIT! Verify axis order in rope.py line 153:
                    //   fractional_positions: [B, T, 3] -> unsqueeze(-1) -> [B, T, 3, 1]
                    //   indices: [kNFreq]
                    //   indices * (frac.unsqueeze(-1)*2 - 1) -> [B, T, 3, kNFreq]
                    //   .transpose(-1, -2) -> [B, T, kNFreq, 3]
                    //   .flatten(2) -> [B, T, kNFreq * 3] where axis order is (k, axis) -> index = k*3 + a!
                    for (int k = 0; k < kNFreq; ++k) {
                        const float f = static_cast<float>(indices[static_cast<size_t>(k)]);
                        const int base = kPadSize + k * 3;
                        const float a0 = f * static_cast<float>(s_coord[0]);
                        const float a1 = f * static_cast<float>(s_coord[1]);
                        const float a2 = f * static_cast<float>(s_coord[2]);
                        row_cos[base + 0] = std::cos(a0);
                        row_sin[base + 0] = std::sin(a0);
                        row_cos[base + 1] = std::cos(a1);
                        row_sin[base + 1] = std::sin(a1);
                        row_cos[base + 2] = std::cos(a2);
                        row_sin[base + 2] = std::sin(a2);
                    }

                    // split_freqs_cis: reshape(B, L, kHeads, kHalfHead) -> swapaxes(1, 2) -> (kHeads, L, kHalfHead)
                    const int tok = (it * H + ih) * W + iw;
                    for (int hd = 0; hd < kHeads; ++hd) {
                        const size_t dst_off = (static_cast<size_t>(hd) * L + tok) * kHalfHead;
                        std::memcpy(out_cos.data() + dst_off, row_cos.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                        std::memcpy(out_sin.data() + dst_off, row_sin.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                    }
                }
            }
        }
    }

    // 2. Video Cross-Modal 1D Temporal RoPE: inner_dim = 2048, heads = 32, head_dim = 64, max_pos = [20]
    {
        constexpr int kInner = 2048;
        constexpr int kHeads = 32;
        constexpr int kHalfHead = 32;
        constexpr int kNFreq = kInner / 2; // 1024 (pad_size = 0)
        constexpr double kMaxPos = 20.0;

        std::vector<double> indices(kNFreq);
        for (int k = 0; k < kNFreq; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(kNFreq - 1);
            indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
        }

        out_cross_cos.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 1.0f);
        out_cross_sin.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 0.0f);

        std::vector<float> row_cos(kNFreq);
        std::vector<float> row_sin(kNFreq);

        for (int it = 0; it < T; ++it) {
            const double t_start = std::max(0.0, static_cast<double>(it * 8 - 7)) / static_cast<double>(fps);
            const double t_end   = std::max(0.0, static_cast<double>((it + 1) * 8 - 7)) / static_cast<double>(fps);
            const double t_mid   = 0.5 * (t_start + t_end);
            const double s_t     = (t_mid / kMaxPos) * 2.0 - 1.0;

            for (int k = 0; k < kNFreq; ++k) {
                const float ang = static_cast<float>(indices[static_cast<size_t>(k)]) * static_cast<float>(s_t);
                row_cos[k] = std::cos(ang);
                row_sin[k] = std::sin(ang);
            }
            // Same temporal RoPE for all H*W spatial positions in frame `it`
            for (int ih = 0; ih < H; ++ih) {
                for (int iw = 0; iw < W; ++iw) {
                    const int tok = (it * H + ih) * W + iw;
                    for (int hd = 0; hd < kHeads; ++hd) {
                        const size_t dst_off = (static_cast<size_t>(hd) * L + tok) * kHalfHead;
                        std::memcpy(out_cross_cos.data() + dst_off, row_cos.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                        std::memcpy(out_cross_sin.data() + dst_off, row_sin.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                    }
                }
            }
        }
    }
}

void Ltx25Pipeline::compute_audio_split_rope(int T_aud,
                                             std::vector<float>& out_cos,
                                             std::vector<float>& out_sin) {
    // Exact AudioPatchifier: sample_rate=16000, hop_length=160, downsample=4, is_causal=True, max_pos=[20]
    // Audio self-attn AND audio cross-modal RoPE are IDENTICAL (both inner_dim=2048, heads=32, max_pos=[20])!
    constexpr double kTheta = 10000.0;
    constexpr double kHalfPi = 1.57079632679489661923;
    constexpr int kInner = 2048;
    constexpr int kHeads = 32;
    constexpr int kHalfHead = 32;
    constexpr int kNFreq = kInner / 2; // 1024
    constexpr double kMaxPos = 20.0;

    std::vector<double> indices(kNFreq);
    for (int k = 0; k < kNFreq; ++k) {
        const double frac = static_cast<double>(k) / static_cast<double>(kNFreq - 1);
        indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
    }

    out_cos.assign(static_cast<size_t>(kHeads) * T_aud * kHalfHead, 1.0f);
    out_sin.assign(static_cast<size_t>(kHeads) * T_aud * kHalfHead, 0.0f);

    std::vector<float> row_cos(kNFreq);
    std::vector<float> row_sin(kNFreq);
    auto time_sec = [](int idx) -> double {
        double mel = static_cast<double>(idx) * 4.0 + 1.0 - 4.0;
        if (mel < 0.0) mel = 0.0;
        return mel * 160.0 / 16000.0;
    };

    for (int it = 0; it < T_aud; ++it) {
        const double t_mid = 0.5 * (time_sec(it) + time_sec(it + 1));
        const double s_t   = (t_mid / kMaxPos) * 2.0 - 1.0;
        for (int k = 0; k < kNFreq; ++k) {
            const float ang = static_cast<float>(indices[static_cast<size_t>(k)]) * static_cast<float>(s_t);
            row_cos[k] = std::cos(ang);
            row_sin[k] = std::sin(ang);
        }
        for (int hd = 0; hd < kHeads; ++hd) {
            const size_t dst_off = (static_cast<size_t>(hd) * T_aud + it) * kHalfHead;
            std::memcpy(out_cos.data() + dst_off, row_cos.data() + hd * kHalfHead, kHalfHead * sizeof(float));
            std::memcpy(out_sin.data() + dst_off, row_sin.data() + hd * kHalfHead, kHalfHead * sizeof(float));
        }
    }
}

bool Ltx25Pipeline::init(const Ltx25ModelPaths& paths,
                         const std::string&     preferred_backend,
                         std::string*           out_err) {
    release();
#ifdef _WIN32
    if (out_err) *out_err = "Ltx25Pipeline dynamic plugin loader not implemented on Windows";
    return false;
#else
    namespace fs = std::filesystem;
    const std::string exe_dir = get_exe_dir();
    std::vector<std::string> candidates;
    auto push_cand = [&](const std::string& name) {
        candidates.push_back((fs::path(exe_dir) / name).string());
        candidates.push_back(name);
    };

#ifdef __APPLE__
    if (preferred_backend.empty() || preferred_backend == "mlx" || preferred_backend == "auto") {
        push_cand("libllmoo_backend_mlx.dylib");
    }
#else
    if (preferred_backend.empty() || preferred_backend == "cuda" || preferred_backend == "auto") {
        push_cand("libllmoo_backend_cuda.so");
    }
#endif

    for (const auto& p : candidates) {
        void* h = ::dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto fn = reinterpret_cast<llmoo_ltx25_ops_entry_fn>(::dlsym(h, "llmoo_ltx25_ops_entry"));
        if (!fn) {
            ::dlclose(h);
            continue;
        }
        const llmoo_ltx25_ops_v1* ops = fn();
        if (!ops || ops->abi_version != LLMOO_LTX25_OPS_ABI_VERSION) {
            ::dlclose(h);
            continue;
        }
        dl_handle_ = h;
        ops_ = ops;
        break;
    }

    if (!ops_) {
        if (out_err) *out_err = "No backend plugin exporting llmoo_ltx25_ops_entry found near " + exe_dir;
        return false;
    }

    char err_buf[1024] = {0};
    ctx_ = ops_->create(0, err_buf, sizeof(err_buf));
    if (!ctx_) {
        if (out_err) *out_err = std::string("LTX-2.5 backend create failed: ") + err_buf;
        release();
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (!paths.dit_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading DiT (%s) on %s...\n",
                     paths.dit_path.c_str(), ops_->backend_name);
        if (ops_->load_dit(ctx_, paths.dit_path.c_str(), err_buf, sizeof(err_buf)) != 0) {
            if (out_err) *out_err = std::string("load_dit failed: ") + err_buf;
            release();
            return false;
        }
    }
    if (!paths.video_vae_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading Conv3D Video VAE (%s)...\n", paths.video_vae_path.c_str());
        if (ops_->load_video_vae(ctx_, paths.video_vae_path.c_str(), err_buf, sizeof(err_buf)) != 0) {
            if (out_err) *out_err = std::string("load_video_vae failed: ") + err_buf;
            release();
            return false;
        }
        has_vae_ = true;
    }
    if (!paths.upsampler_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading Latent Spatial Upsampler x2 (%s)...\n", paths.upsampler_path.c_str());
        if (ops_->load_upsampler(ctx_, paths.upsampler_path.c_str(), err_buf, sizeof(err_buf)) != 0) {
            if (out_err) *out_err = std::string("load_upsampler failed: ") + err_buf;
            release();
            return false;
        }
        has_up_ = true;
    }
    auto t1 = std::chrono::steady_clock::now();
    double alloc_gb = 0.0, free_gb = 0.0;
    if (ops_->memory_stats) ops_->memory_stats(ctx_, &alloc_gb, &free_gb);
    std::fprintf(stderr, "[llmoo-ltx25] READY in %.2fs on %s (mem=%.2fGB, free=%.2fGB)\n",
                 std::chrono::duration<double>(t1 - t0).count(),
                 ops_->backend_name, alloc_gb, free_gb);
    return true;
#endif
}

bool Ltx25Pipeline::write_rgb_f32_mp4(const float*       rgb_fhwc,
                                      int                F,
                                      int                H,
                                      int                W,
                                      float              fps,
                                      const std::string& out_mp4,
                                      std::string*       out_err) {
    namespace fs = std::filesystem;
    if (fs::path(out_mp4).has_parent_path()) {
        fs::create_directories(fs::path(out_mp4).parent_path());
    }
    const std::string tmp_mp4 = out_mp4 + ".tmp.mp4";
    char cmd[1024];
    std::snprintf(
        cmd, sizeof(cmd),
        "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %.4f -i - "
        "-c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart '%s'",
        W, H, fps, tmp_mp4.c_str());

    FILE* pipe = ::popen(cmd, "w");
    if (!pipe) {
        if (out_err) *out_err = "Failed to spawn ffmpeg";
        return false;
    }

    const size_t frame_elems = static_cast<size_t>(H) * W * 3;
    std::vector<uint8_t> u8_frame(frame_elems);
    for (int f = 0; f < F; ++f) {
        const float* src = rgb_fhwc + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            float v = src[i] * 255.0f;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            u8_frame[i] = static_cast<uint8_t>(std::lround(v));
        }
        if (std::fwrite(u8_frame.data(), 1, frame_elems, pipe) != frame_elems) {
            ::pclose(pipe);
            if (out_err) *out_err = "ffmpeg pipe write failed";
            return false;
        }
    }
    int rc = ::pclose(pipe);
    if (rc != 0) {
        if (out_err) *out_err = "ffmpeg exited with status " + std::to_string(rc);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp_mp4, out_mp4, ec);
    if (ec) {
        if (out_err) *out_err = "Failed to rename tmp mp4: " + ec.message();
        return false;
    }
    return true;
}

bool Ltx25Pipeline::generate_clip(const Ltx25ClipConfig&    cfg,
                                  const std::vector<float>* carry_v_s1_ncthw,
                                  int                       carry_v_frames,
                                  const std::vector<float>* carry_a_s1_nctm,
                                  int                       carry_a_frames,
                                  const std::vector<float>* carry_v_s2_ncthw,
                                  const std::vector<float>* carry_a_s2_nctm,
                                  Ltx25ClipOutput&          out,
                                  std::string*              out_err) {
    if (!is_ready()) {
        if (out_err) *out_err = "Ltx25Pipeline not initialized";
        return false;
    }

    const auto t_all0 = std::chrono::steady_clock::now();
    out = Ltx25ClipOutput{};
    const bool two_stage = cfg.two_stage && has_up_;
    const int s1_w_px = two_stage ? (cfg.width / 2) : cfg.width;
    const int s1_h_px = two_stage ? (cfg.height / 2) : cfg.height;
    const int T_lat   = (cfg.num_frames - 1) / 8 + 1;
    const int H1      = s1_h_px / 32;
    const int W1      = s1_w_px / 32;
    const int L_v1    = T_lat * H1 * W1;
    const int T_aud   = audio_latent_frames_for_duration(static_cast<double>(cfg.num_frames) / static_cast<double>(cfg.fps));
    const int L_txt   = cfg.l_txt;

    // 1. Load text contexts (video_context [L_txt, 4096], audio_context [L_txt, 2048])
    std::vector<float> v_ctx, a_ctx;
    if (!cfg.video_context_f32.empty() && !cfg.audio_context_f32.empty()) {
        if (!read_f32_file(cfg.video_context_f32, v_ctx, out_err)) return false;
        if (!read_f32_file(cfg.audio_context_f32, a_ctx, out_err)) return false;
    } else {
        if (out_err) *out_err = "video_context_f32 and audio_context_f32 required (or wire Gemma4 encoder)";
        return false;
    }
    const int eff_l_txt = static_cast<int>(v_ctx.size() / 4096);
    if (eff_l_txt <= 0 || static_cast<int>(a_ctx.size()) != eff_l_txt * 2048) {
        if (out_err) *out_err = "Invalid video/audio context dimensions";
        return false;
    }

    const uint64_t prompt_tag = prompt_id_++;

    // 2. Prepare Stage 1 initial latents, clean carries, and masks
    std::vector<float> v1_lat_tok(static_cast<size_t>(L_v1) * 128, 0.0f);
    std::vector<float> v1_clean_tok(static_cast<size_t>(L_v1) * 128, 0.0f);
    std::vector<float> v1_mask(static_cast<size_t>(L_v1), 1.0f);

    std::vector<float> a1_lat_tok(static_cast<size_t>(T_aud) * 128, 0.0f);
    std::vector<float> a1_clean_tok(static_cast<size_t>(T_aud) * 128, 0.0f);
    std::vector<float> a1_mask(static_cast<size_t>(T_aud), 1.0f);

    if (!cfg.stage1_zT_video_ncthw_f32.empty()) {
        std::vector<float> v1_ncthw;
        if (!read_f32_file(cfg.stage1_zT_video_ncthw_f32, v1_ncthw, out_err)) return false;
        if (static_cast<int>(v1_ncthw.size()) != 128 * L_v1) {
            if (out_err) *out_err = "stage1_zT_video_ncthw_f32 size mismatch";
            return false;
        }
        ncthw_to_tokens(v1_ncthw.data(), 128, T_lat, H1, W1, v1_lat_tok.data());
    } else {
        std::mt19937_64 rng(cfg.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& x : v1_lat_tok) x = nd(rng);
    }

    if (!cfg.stage1_zT_audio_f32.empty()) {
        std::vector<float> a1_nctm;
        if (!read_f32_file(cfg.stage1_zT_audio_f32, a1_nctm, out_err)) return false;
        if (static_cast<int>(a1_nctm.size()) != 8 * T_aud * 16) {
            if (out_err) *out_err = "stage1_zT_audio_f32 size mismatch";
            return false;
        }
        audio_nctm_to_tokens(a1_nctm.data(), 8, T_aud, 16, a1_lat_tok.data());
    } else {
        std::mt19937_64 rng(cfg.seed ^ 0xA0D10ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& x : a1_lat_tok) x = nd(rng);
    }

    // Apply incoming Stage 1 latent carries (VideoConditionByLatentIndex + AudioConditionByLatentIndex, strength=1.0)
    if (carry_v_s1_ncthw && !carry_v_s1_ncthw->empty() && carry_v_frames > 0) {
        const int cf = std::min(carry_v_frames, T_lat);
        std::vector<float> c_tok(static_cast<size_t>(cf) * H1 * W1 * 128);
        ncthw_to_tokens(carry_v_s1_ncthw->data(), 128, cf, H1, W1, c_tok.data());
        const int c_n = cf * H1 * W1;
        std::memcpy(v1_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        std::memcpy(v1_lat_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        for (int i = 0; i < c_n; ++i) v1_mask[i] = 0.0f;
    }
    if (carry_a_s1_nctm && !carry_a_s1_nctm->empty() && carry_a_frames > 0) {
        const int ca = std::min(carry_a_frames, T_aud);
        std::vector<float> c_tok(static_cast<size_t>(ca) * 128);
        audio_nctm_to_tokens(carry_a_s1_nctm->data(), 8, ca, 16, c_tok.data());
        std::memcpy(a1_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        std::memcpy(a1_lat_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        for (int i = 0; i < ca; ++i) a1_mask[i] = 0.0f;
    }

    // Compute Stage 1 RoPE tables
    std::vector<float> v1_cos, v1_sin, v1_xcos, v1_xsin, a_cos, a_sin;
    compute_video_split_rope(T_lat, H1, W1, cfg.fps, v1_cos, v1_sin, v1_xcos, v1_xsin);
    compute_audio_split_rope(T_aud, a_cos, a_sin);

    // 3. Run Stage 1 (8-step Distilled Euler X0 ODE on GPU)
    char err_buf[1024] = {0};
    const auto t_s1_0 = std::chrono::steady_clock::now();
    llmoo_ltx25_loop_params_t lp1{};
    lp1.v_lat            = v1_lat_tok.data();
    lp1.v_clean          = v1_clean_tok.data();
    lp1.v_mask           = v1_mask.data();
    lp1.l_vid            = L_v1;
    // VideoLatentTools.create_initial_state sets keyframes_mask=1 on frame 0 (first H*W tokens)
    lp1.first_frame_toks = H1 * W1;
    lp1.v_cos            = v1_cos.data();
    lp1.v_sin            = v1_sin.data();
    lp1.v_cross_cos      = v1_xcos.data();
    lp1.v_cross_sin      = v1_xsin.data();
    lp1.v_ctx            = v_ctx.data();
    lp1.l_txt            = eff_l_txt;
    lp1.a_lat            = a1_lat_tok.data();
    lp1.a_clean          = a1_clean_tok.data();
    lp1.a_mask           = a1_mask.data();
    lp1.l_aud            = T_aud;
    lp1.a_cos            = a_cos.data();
    lp1.a_sin            = a_sin.data();
    lp1.a_cross_cos      = a_cos.data();
    lp1.a_cross_sin      = a_sin.data();
    lp1.a_ctx            = a_ctx.data();
    lp1.sigmas           = kDistilledSigmas;
    lp1.num_steps        = 8;
    lp1.prompt_cache_id  = prompt_tag;

    if (ops_->dit_euler_loop(ctx_, &lp1, err_buf, sizeof(err_buf)) != 0) {
        if (out_err) *out_err = std::string("Stage 1 dit_euler_loop failed: ") + err_buf;
        return false;
    }
    const auto t_s1_1 = std::chrono::steady_clock::now();
    out.timings.stage1_sec = std::chrono::duration<double>(t_s1_1 - t_s1_0).count();

    out.s1_video_ncthw.resize(static_cast<size_t>(128) * L_v1);
    tokens_to_ncthw(v1_lat_tok.data(), 128, T_lat, H1, W1, out.s1_video_ncthw.data());
    out.s1_audio_nctm.resize(static_cast<size_t>(8) * T_aud * 16);
    audio_tokens_to_nctm(a1_lat_tok.data(), 8, T_aud, 16, out.s1_audio_nctm.data());

    if (!cfg.out_dir.empty() && cfg.dump_latents) {
        write_f32_file(cfg.out_dir + "/llmoo_stage1_denoised_video_ncthw.f32", out.s1_video_ncthw);
        write_f32_file(cfg.out_dir + "/llmoo_stage1_denoised_audio.f32", out.s1_audio_nctm);
    }
    if (!cfg.out_dir.empty() && cfg.dump_stage1_mp4 && has_vae_) {
        const int F_out = 8 * (T_lat - 1) + 1;
        std::vector<float> s1_rgb(static_cast<size_t>(F_out) * s1_h_px * s1_w_px * 3);
        if (ops_->decode_video_vae(ctx_, out.s1_video_ncthw.data(), T_lat, H1, W1, s1_rgb.data(), err_buf, sizeof(err_buf)) == 0) {
            write_rgb_f32_mp4(s1_rgb.data(), F_out, s1_h_px, s1_w_px, cfg.fps, cfg.out_dir + "/stage1_llmoo.mp4");
        }
    }

    // 4. Optional Stage 2 (2x Latent Spatial Upsampler + 3-step Refinement)
    int final_H = H1;
    int final_W = W1;
    if (two_stage) {
        const auto t_up0 = std::chrono::steady_clock::now();
        final_H = H1 * 2;
        final_W = W1 * 2;
        const int L_v2 = T_lat * final_H * final_W;
        std::vector<float> up_v_ncthw(static_cast<size_t>(128) * L_v2);
        if (ops_->upsample_video_latent(ctx_, out.s1_video_ncthw.data(), T_lat, H1, W1, up_v_ncthw.data(), err_buf, sizeof(err_buf)) != 0) {
            if (out_err) *out_err = std::string("upsample_video_latent failed: ") + err_buf;
            return false;
        }
        const auto t_up1 = std::chrono::steady_clock::now();
        out.timings.upsample_sec = std::chrono::duration<double>(t_up1 - t_up0).count();

        std::vector<float> v2_clean_tok(static_cast<size_t>(L_v2) * 128);
        ncthw_to_tokens(up_v_ncthw.data(), 128, T_lat, final_H, final_W, v2_clean_tok.data());
        std::vector<float> v2_mask(static_cast<size_t>(L_v2), 1.0f);
        std::vector<float> v2_lat_tok(static_cast<size_t>(L_v2) * 128);

        std::vector<float> a2_clean_tok = a1_lat_tok;
        std::vector<float> a2_mask(static_cast<size_t>(T_aud), 1.0f);
        std::vector<float> a2_lat_tok(static_cast<size_t>(T_aud) * 128);

        // Apply Stage 2 incoming carries BEFORE adding Stage 2 initial noise
        if (carry_v_s2_ncthw && !carry_v_s2_ncthw->empty() && carry_v_frames > 0) {
            const int cf = std::min(carry_v_frames, T_lat);
            std::vector<float> c_tok(static_cast<size_t>(cf) * final_H * final_W * 128);
            ncthw_to_tokens(carry_v_s2_ncthw->data(), 128, cf, final_H, final_W, c_tok.data());
            const int c_n = cf * final_H * final_W;
            std::memcpy(v2_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
            for (int i = 0; i < c_n; ++i) v2_mask[i] = 0.0f;
        }
        if (carry_a_s2_nctm && !carry_a_s2_nctm->empty() && carry_a_frames > 0) {
            const int ca = std::min(carry_a_frames, T_aud);
            std::vector<float> c_tok(static_cast<size_t>(ca) * 128);
            audio_nctm_to_tokens(carry_a_s2_nctm->data(), 8, ca, 16, c_tok.data());
            std::memcpy(a2_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
            for (int i = 0; i < ca; ++i) a2_mask[i] = 0.0f;
        }

        // Initialize Stage 2 noisy latents (exact injected pure eps, post-noised zT, or seeded Gaussian)
        const float s2_sig0 = kStage2DistilledSigmas[0];
        if (!cfg.stage2_eps_video_ncthw_f32.empty()) {
            std::vector<float> v2_eps_ncthw;
            if (!read_f32_file(cfg.stage2_eps_video_ncthw_f32, v2_eps_ncthw, out_err)) return false;
            std::vector<float> v2_eps_tok(static_cast<size_t>(L_v2) * 128);
            ncthw_to_tokens(v2_eps_ncthw.data(), 128, T_lat, final_H, final_W, v2_eps_tok.data());
            for (int i = 0; i < L_v2; ++i) {
                const float sc = v2_mask[i] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    v2_lat_tok[idx] = om * v2_clean_tok[idx] + sc * v2_eps_tok[idx];
                }
            }
        } else if (!cfg.stage2_zT_video_ncthw_f32.empty()) {
            std::vector<float> v2_z_ncthw;
            if (!read_f32_file(cfg.stage2_zT_video_ncthw_f32, v2_z_ncthw, out_err)) return false;
            ncthw_to_tokens(v2_z_ncthw.data(), 128, T_lat, final_H, final_W, v2_lat_tok.data());
        } else {
            std::mt19937_64 rng(cfg.seed + 20000);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int i = 0; i < L_v2; ++i) {
                const float sc = v2_mask[i] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    v2_lat_tok[idx] = om * v2_clean_tok[idx] + sc * nd(rng);
                }
            }
        }
        if (!cfg.stage2_eps_audio_f32.empty()) {
            std::vector<float> a2_eps_nctm;
            if (!read_f32_file(cfg.stage2_eps_audio_f32, a2_eps_nctm, out_err)) return false;
            std::vector<float> a2_eps_tok(static_cast<size_t>(T_aud) * 128);
            audio_nctm_to_tokens(a2_eps_nctm.data(), 8, T_aud, 16, a2_eps_tok.data());
            for (int i = 0; i < T_aud; ++i) {
                const float sc = a2_mask[i] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    a2_lat_tok[idx] = om * a2_clean_tok[idx] + sc * a2_eps_tok[idx];
                }
            }
        } else if (!cfg.stage2_zT_audio_f32.empty()) {
            std::vector<float> a2_z_nctm;
            if (!read_f32_file(cfg.stage2_zT_audio_f32, a2_z_nctm, out_err)) return false;
            audio_nctm_to_tokens(a2_z_nctm.data(), 8, T_aud, 16, a2_lat_tok.data());
        } else {
            std::mt19937_64 rng((cfg.seed + 20000) ^ 0xA0D10ULL);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int i = 0; i < T_aud; ++i) {
                const float sc = a2_mask[i] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    a2_lat_tok[idx] = om * a2_clean_tok[idx] + sc * nd(rng);
                }
            }
        }

        std::vector<float> v2_cos, v2_sin, v2_xcos, v2_xsin;
        compute_video_split_rope(T_lat, final_H, final_W, cfg.fps, v2_cos, v2_sin, v2_xcos, v2_xsin);

        const auto t_s2_0 = std::chrono::steady_clock::now();
        llmoo_ltx25_loop_params_t lp2{};
        lp2.v_lat            = v2_lat_tok.data();
        lp2.v_clean          = v2_clean_tok.data();
        lp2.v_mask           = v2_mask.data();
        lp2.l_vid            = L_v2;
        lp2.first_frame_toks = final_H * final_W;
        lp2.v_cos            = v2_cos.data();
        lp2.v_sin            = v2_sin.data();
        lp2.v_cross_cos      = v2_xcos.data();
        lp2.v_cross_sin      = v2_xsin.data();
        lp2.v_ctx            = v_ctx.data();
        lp2.l_txt            = eff_l_txt;
        lp2.a_lat            = a2_lat_tok.data();
        lp2.a_clean          = a2_clean_tok.data();
        lp2.a_mask           = a2_mask.data();
        lp2.l_aud            = T_aud;
        lp2.a_cos            = a_cos.data();
        lp2.a_sin            = a_sin.data();
        lp2.a_cross_cos      = a_cos.data();
        lp2.a_cross_sin      = a_sin.data();
        lp2.a_ctx            = a_ctx.data();
        lp2.sigmas           = kStage2DistilledSigmas;
        lp2.num_steps        = 3;
        lp2.prompt_cache_id  = prompt_tag;

        if (ops_->dit_euler_loop(ctx_, &lp2, err_buf, sizeof(err_buf)) != 0) {
            if (out_err) *out_err = std::string("Stage 2 dit_euler_loop failed: ") + err_buf;
            return false;
        }
        const auto t_s2_1 = std::chrono::steady_clock::now();
        out.timings.stage2_sec = std::chrono::duration<double>(t_s2_1 - t_s2_0).count();

        out.final_video_ncthw.resize(static_cast<size_t>(128) * L_v2);
        tokens_to_ncthw(v2_lat_tok.data(), 128, T_lat, final_H, final_W, out.final_video_ncthw.data());
        out.final_audio_nctm.resize(static_cast<size_t>(8) * T_aud * 16);
        audio_tokens_to_nctm(a2_lat_tok.data(), 8, T_aud, 16, out.final_audio_nctm.data());
    } else {
        out.final_video_ncthw = out.s1_video_ncthw;
        out.final_audio_nctm  = out.s1_audio_nctm;
    }

    if (!cfg.out_dir.empty() && cfg.dump_latents) {
        write_f32_file(cfg.out_dir + "/llmoo_final_denoised_video_ncthw.f32", out.final_video_ncthw);
        write_f32_file(cfg.out_dir + "/llmoo_final_denoised_audio.f32", out.final_audio_nctm);
    }

    // 5. Conv3D Video VAE Decode
    if (has_vae_) {
        const auto t_v0 = std::chrono::steady_clock::now();
        out.num_frames = 8 * (T_lat - 1) + 1;
        out.height     = final_H * 32;
        out.width      = final_W * 32;
        out.rgb_fhwc.resize(static_cast<size_t>(out.num_frames) * out.height * out.width * 3);
        if (ops_->decode_video_vae(ctx_, out.final_video_ncthw.data(), T_lat, final_H, final_W,
                                   out.rgb_fhwc.data(), err_buf, sizeof(err_buf)) != 0) {
            if (out_err) *out_err = std::string("decode_video_vae failed: ") + err_buf;
            return false;
        }
        const auto t_v1 = std::chrono::steady_clock::now();
        out.timings.vae_decode_sec = std::chrono::duration<double>(t_v1 - t_v0).count();

        if (!cfg.out_mp4.empty()) {
            const auto t_e0 = std::chrono::steady_clock::now();
            if (!write_rgb_f32_mp4(out.rgb_fhwc.data(), out.num_frames, out.height, out.width, cfg.fps, cfg.out_mp4, out_err)) {
                return false;
            }
            const auto t_e1 = std::chrono::steady_clock::now();
            out.timings.encode_mp4_sec = std::chrono::duration<double>(t_e1 - t_e0).count();
        }
    }

    if (ops_->memory_stats) {
        ops_->memory_stats(ctx_, &out.timings.vram_alloc_gb, &out.timings.vram_free_gb);
    }
    const auto t_all1 = std::chrono::steady_clock::now();
    out.timings.total_sec = std::chrono::duration<double>(t_all1 - t_all0).count();
    return true;
}

bool Ltx25Pipeline::generate_chain(const std::vector<Ltx25ClipConfig>& clips,
                                   int                                 carry_video_px,
                                   int                                 blend_frames,
                                   const std::string&                  combined_mp4_path,
                                   std::vector<Ltx25ClipTimings>&      out_timings,
                                   std::string*                        out_err) {
    out_timings.clear();
    if (clips.empty()) return true;

    const int carry_v_lat = (carry_video_px > 0) ? ((carry_video_px - 1) / 8 + 1) : 0;
    const int carry_a_lat = (carry_video_px > 0)
                                ? audio_latent_frames_for_duration(static_cast<double>(carry_video_px) / clips[0].fps)
                                : 0;

    std::vector<float> cv1, ca1, cv2, ca2;
    std::vector<float> stitched_rgb;
    int stitched_frames = 0;
    int out_H = 0, out_W = 0;

    for (size_t i = 0; i < clips.size(); ++i) {
        const auto& c = clips[i];
        Ltx25ClipOutput res;
        const bool has_carry = (i > 0 && carry_v_lat > 0);
        std::fprintf(stderr, "[llmoo-ltx25] Chain [%zu/%zu] %s (carry=%df, %dx%dx%df)...\n",
                     i + 1, clips.size(), c.clip_name.c_str(),
                     has_carry ? carry_video_px : 0, c.width, c.height, c.num_frames);

        if (!generate_clip(c,
                           has_carry ? &cv1 : nullptr, has_carry ? carry_v_lat : 0,
                           has_carry ? &ca1 : nullptr, has_carry ? carry_a_lat : 0,
                           has_carry ? &cv2 : nullptr,
                           has_carry ? &ca2 : nullptr,
                           res, out_err)) {
            return false;
        }
        out_timings.push_back(res.timings);
        std::fprintf(stderr,
                     "  -> DONE %s in %.2fs [s1=%.2fs up=%.2fs s2=%.2fs vae=%.2fs enc=%.2fs] mem=%.2fGB\n",
                     c.clip_name.c_str(), res.timings.total_sec,
                     res.timings.stage1_sec, res.timings.upsample_sec,
                     res.timings.stage2_sec, res.timings.vae_decode_sec,
                     res.timings.encode_mp4_sec, res.timings.vram_alloc_gb);

        // Slice outgoing carries for clip i+1
        const int T_lat = (c.num_frames - 1) / 8 + 1;
        const bool two_stage = c.two_stage && has_up_;
        const int H1 = (two_stage ? c.height / 2 : c.height) / 32;
        const int W1 = (two_stage ? c.width / 2 : c.width) / 32;
        const int H2 = (two_stage ? H1 * 2 : H1);
        const int W2 = (two_stage ? W1 * 2 : W1);
        const int T_aud = audio_latent_frames_for_duration(static_cast<double>(c.num_frames) / static_cast<double>(c.fps));
        if (carry_v_lat > 0) {
            cv1 = slice_video_tail_ncthw(res.s1_video_ncthw, 128, T_lat, H1, W1, carry_v_lat);
            ca1 = slice_audio_tail_nctm(res.s1_audio_nctm, 8, T_aud, 16, carry_a_lat);
            cv2 = slice_video_tail_ncthw(res.final_video_ncthw, 128, T_lat, H2, W2, carry_v_lat);
            ca2 = slice_audio_tail_nctm(res.final_audio_nctm, 8, T_aud, 16, carry_a_lat);
        }

        // Accumulate seam-blended continuous video
        if (!res.rgb_fhwc.empty()) {
            out_H = res.height;
            out_W = res.width;
            const size_t frame_elems = static_cast<size_t>(out_H) * out_W * 3;
            if (i == 0) {
                stitched_rgb = res.rgb_fhwc;
                stitched_frames = res.num_frames;
            } else {
                const int b = std::min({blend_frames, carry_video_px, stitched_frames});
                if (b > 0) {
                    float* prev_tail = stitched_rgb.data() + static_cast<size_t>(stitched_frames - b) * frame_elems;
                    const float* cur_ov = res.rgb_fhwc.data() + static_cast<size_t>(carry_video_px - b) * frame_elems;
                    crossfade_video_overlap_inplace(prev_tail, cur_ov, b, out_H, out_W);
                }
                const int keep_start = std::min(carry_video_px, res.num_frames);
                const int keep_n = res.num_frames - keep_start;
                if (keep_n > 0) {
                    const size_t old_sz = stitched_rgb.size();
                    stitched_rgb.resize(old_sz + static_cast<size_t>(keep_n) * frame_elems);
                    std::memcpy(stitched_rgb.data() + old_sz,
                                res.rgb_fhwc.data() + static_cast<size_t>(keep_start) * frame_elems,
                                static_cast<size_t>(keep_n) * frame_elems * sizeof(float));
                    stitched_frames += keep_n;
                }
            }
        }
    }

    if (!combined_mp4_path.empty() && stitched_frames > 0) {
        if (!write_rgb_f32_mp4(stitched_rgb.data(), stitched_frames, out_H, out_W, clips[0].fps, combined_mp4_path, out_err)) {
            return false;
        }
        std::fprintf(stderr, "[llmoo-ltx25] Wrote combined %zu-clip continuous video: %s (%d frames)\n",
                     clips.size(), combined_mp4_path.c_str(), stitched_frames);
    }
    return true;
}

} // namespace llmoo
