#include "llmoo/model/minimax_h3_pipeline.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

std::string get_exe_dir() {
#ifdef __APPLE__
    char buf[4096];
    uint32_t sz = sizeof(buf);
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        return std::filesystem::canonical(buf).parent_path().string();
    }
#elif defined(__linux__)
    char buf[4096];
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return std::filesystem::path(buf).parent_path().string();
    }
#endif
    return ".";
}

bool read_f32_file(const std::string& path, std::vector<float>& out, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open float32 file: " + path;
        return false;
    }
    const auto sz = f.tellg();
    if (sz < 0 || (sz % static_cast<std::streamoff>(sizeof(float))) != 0) {
        if (err) *err = "Invalid float32 file size: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz) / sizeof(float));
    f.seekg(0, std::ios::beg);
    if (!out.empty()) f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good() || f.eof();
}

bool read_i32_file(const std::string& path, std::vector<int32_t>& out, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open int32 file: " + path;
        return false;
    }
    const auto sz = f.tellg();
    if (sz < 0 || (sz % static_cast<std::streamoff>(sizeof(int32_t))) != 0) {
        if (err) *err = "Invalid int32 file size: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz) / sizeof(int32_t));
    f.seekg(0, std::ios::beg);
    if (!out.empty()) f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good() || f.eof();
}

bool write_f32_file(const std::string& path, const std::vector<float>& data) {
    namespace fs = std::filesystem;
    if (fs::path(path).has_parent_path()) fs::create_directories(fs::path(path).parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (!data.empty()) f.write(reinterpret_cast<const char*>(data.data()),
                               static_cast<std::streamsize>(data.size() * sizeof(float)));
    return f.good();
}

} // namespace

MiniMaxH3Pipeline::~MiniMaxH3Pipeline() { release(); }

void MiniMaxH3Pipeline::release() {
    if (ops_ && ctx_) {
        ops_->destroy(ctx_);
        ctx_ = nullptr;
    }
#ifndef _WIN32
    if (dl_handle_) {
        ::dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
#endif
    ops_ = nullptr;
}

int MiniMaxH3Pipeline::align_frame_count(int n) {
    if (n < 5) n = 5;
    while ((n % 17) != 5) ++n;
    return n;
}

int MiniMaxH3Pipeline::video_latent_t(int frame_count) {
    if (frame_count <= 5) return 2;
    return ((frame_count - 5) / 17) * 5 + 2;
}

int MiniMaxH3Pipeline::audio_latent_t(int frame_count, int fps) {
    const double dur = static_cast<double>(frame_count) / static_cast<double>(fps);
    return static_cast<int>(std::llround(dur * 40.0));
}

std::vector<float> MiniMaxH3Pipeline::compute_simple_sigmas(int steps, float shift) {
    // Exact ComfyUI BasicScheduler("simple", steps, 1.0) on ModelSamplingDiscreteFlow(shift=12.0, timesteps=1000)
    // sigmas table has 1000 entries: time_snr_shift(shift, (i+1)/1000) for i=0..999
    std::vector<float> table(1000);
    for (int i = 0; i < 1000; ++i) {
        double t = static_cast<double>(i + 1) / 1000.0;
        table[static_cast<size_t>(i)] = static_cast<float>((shift * t) / (1.0 + (shift - 1.0) * t));
    }
    std::vector<float> out;
    out.reserve(static_cast<size_t>(steps) + 1);
    const double ss = 1000.0 / static_cast<double>(steps);
    for (int x = 0; x < steps; ++x) {
        int idx = 1000 - 1 - static_cast<int>(x * ss);
        idx = std::clamp(idx, 0, 999);
        out.push_back(table[static_cast<size_t>(idx)]);
    }
    out.push_back(0.0f);
    return out;
}

bool MiniMaxH3Pipeline::init(const MiniMaxH3ModelPaths& paths,
                             const std::string&         preferred_backend,
                             std::string*               out_err) {
    release();
    paths_ = paths;
#ifdef _WIN32
    if (out_err) *out_err = "MiniMaxH3Pipeline dynamic plugin loader not implemented on Windows";
    return false;
#else
    namespace fs = std::filesystem;
    const std::string exe_dir = get_exe_dir();
    std::vector<std::string> cands;
    auto add_cand = [&](const std::string& name) {
        cands.push_back((fs::path(exe_dir) / name).string());
        cands.push_back(name);
    };
#ifdef __APPLE__
    if (preferred_backend.empty() || preferred_backend == "mlx" || preferred_backend == "auto") {
        add_cand("libllmoo_backend_mlx.dylib");
    }
#else
    if (preferred_backend.empty() || preferred_backend == "cuda" || preferred_backend == "auto") {
        add_cand("libllmoo_backend_cuda.so");
    }
#endif
    for (const auto& p : cands) {
        void* h = ::dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto fn = reinterpret_cast<llmoo_minimax_h3_ops_entry_fn>(::dlsym(h, "llmoo_minimax_h3_ops_entry"));
        if (!fn) { ::dlclose(h); continue; }
        const llmoo_minimax_h3_ops_v1* ops = fn();
        if (!ops || ops->abi_version != LLMOO_MINIMAX_H3_OPS_ABI_VERSION) { ::dlclose(h); continue; }
        dl_handle_ = h;
        ops_ = ops;
        break;
    }
    if (!ops_) {
        if (out_err) *out_err = "No backend plugin exporting llmoo_minimax_h3_ops_entry found near " + exe_dir;
        return false;
    }
    char err_buf[1024] = {0};
    ctx_ = ops_->create(0, err_buf, sizeof(err_buf));
    if (!ctx_) {
        if (out_err) *out_err = std::string("MiniMaxH3 backend create failed: ") + err_buf;
        release();
        return false;
    }
    std::fprintf(stderr, "[llmoo-h3] Initialized backend: %s\n", ops_->backend_name);
    return true;
#endif
}

bool MiniMaxH3Pipeline::write_wav_pcm16(const float*       wave_2l,
                                        size_t             n_samples,
                                        int                sample_rate,
                                        const std::string& out_wav,
                                        std::string*       out_err) {
    namespace fs = std::filesystem;
    if (fs::path(out_wav).has_parent_path()) fs::create_directories(fs::path(out_wav).parent_path());
    std::ofstream f(out_wav, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (out_err) *out_err = "Cannot create wav: " + out_wav;
        return false;
    }
    const uint16_t num_ch = 2;
    const uint16_t bits = 16;
    const uint32_t data_bytes = static_cast<uint32_t>(n_samples * num_ch * 2);
    const uint32_t riff_size = 36 + data_bytes;
    const uint32_t fmt_size = 16;
    const uint16_t audio_fmt = 1;
    const uint32_t sr32 = static_cast<uint32_t>(sample_rate);
    const uint32_t byte_rate = sr32 * num_ch * 2;
    const uint16_t block_align = num_ch * 2;

    f.write("RIFF", 4);
    f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVEfmt ", 8);
    f.write(reinterpret_cast<const char*>(&fmt_size), 4);
    f.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    f.write(reinterpret_cast<const char*>(&num_ch), 2);
    f.write(reinterpret_cast<const char*>(&sr32), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&block_align), 2);
    f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4);
    f.write(reinterpret_cast<const char*>(&data_bytes), 4);

    std::vector<int16_t> pcm(n_samples * 2);
    const float* ch0 = wave_2l;
    const float* ch1 = wave_2l + n_samples;
    for (size_t i = 0; i < n_samples; ++i) {
        float v0 = std::isfinite(ch0[i]) ? std::clamp(ch0[i], -1.0f, 1.0f) : 0.0f;
        float v1 = std::isfinite(ch1[i]) ? std::clamp(ch1[i], -1.0f, 1.0f) : 0.0f;
        pcm[i * 2 + 0] = static_cast<int16_t>(std::lround(v0 * 32767.0f));
        pcm[i * 2 + 1] = static_cast<int16_t>(std::lround(v1 * 32767.0f));
    }
    f.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(pcm.size() * sizeof(int16_t)));
    return f.good();
}

bool MiniMaxH3Pipeline::write_rgb_wav_mp4(const float*       rgb_fhwc,
                                          int                F,
                                          int                H,
                                          int                W,
                                          int                fps,
                                          const std::string& wav_path,
                                          const std::string& out_mp4,
                                          std::string*       out_err) {
    namespace fs = std::filesystem;
    if (fs::path(out_mp4).has_parent_path()) fs::create_directories(fs::path(out_mp4).parent_path());
    const std::string tmp_mp4 = out_mp4 + ".tmp.mp4";
    std::string cmd = "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s " +
                      std::to_string(W) + "x" + std::to_string(H) + " -r " + std::to_string(fps) + " -i - ";
    const bool has_wav = !wav_path.empty() && fs::exists(wav_path) && fs::file_size(wav_path) > 64;
    if (has_wav) cmd += "-i '" + wav_path + "' ";
    cmd += "-c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p ";
    if (has_wav) cmd += "-c:a aac -b:a 192k -shortest ";
    cmd += "-movflags +faststart '" + tmp_mp4 + "'";

    FILE* pipe = ::popen(cmd.c_str(), "w");
    if (!pipe) {
        if (out_err) *out_err = "Failed to spawn ffmpeg";
        return false;
    }
    const size_t frame_elems = static_cast<size_t>(H) * W * 3;
    std::vector<uint8_t> u8(frame_elems);
    for (int f = 0; f < F; ++f) {
        const float* src = rgb_fhwc + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            float v = std::clamp(src[i] * 255.0f, 0.0f, 255.0f);
            u8[i] = static_cast<uint8_t>(std::lround(v));
        }
        if (std::fwrite(u8.data(), 1, frame_elems, pipe) != frame_elems) {
            ::pclose(pipe);
            if (out_err) *out_err = "ffmpeg pipe write failed";
            return false;
        }
    }
    int rc = ::pclose(pipe);
    if (rc != 0) {
        if (out_err) *out_err = "ffmpeg exited with rc=" + std::to_string(rc);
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

bool MiniMaxH3Pipeline::generate_chain(const std::vector<MiniMaxH3ClipConfig>& clips,
                                       const std::string&                      combined_out_mp4,
                                       const std::string&                      timings_json_path,
                                       std::string*                            out_err) {
    if (!is_ready()) {
        if (out_err) *out_err = "MiniMaxH3Pipeline not initialized";
        return false;
    }
    if (clips.empty()) return true;

    char err_buf[1024] = {0};
    std::vector<float> carry_kf_latent;
    int carry_kf_h = 0, carry_kf_w = 0;

    std::vector<float> stitched_rgb;
    int stitched_F = 0, stitched_H = 0, stitched_W = 0, stitched_fps = 24;
    std::vector<float> stitched_a0, stitched_a1;
    nlohmann::json j_clips = nlohmann::json::array();

    for (size_t ci = 0; ci < clips.size(); ++ci) {
        const auto& cfg = clips[ci];
        const auto t_clip0 = std::chrono::steady_clock::now();
        MiniMaxH3ClipTimings tm{};

        const int W = (cfg.width / 32) * 32;
        const int H = (cfg.height / 32) * 32;
        const int F_aligned = align_frame_count(cfg.num_frames);
        const int T_lat = video_latent_t(F_aligned);
        const int H_lat = H / 16;
        const int W_lat = W / 16;
        const int T_aud = audio_latent_t(F_aligned, cfg.fps);

        std::fprintf(stderr, "\n[llmoo-h3] === Chain [%zu/%zu] %s (%dx%dx%df, T_lat=%d, T_aud=%d, steps=%d, %s) ===\n",
                     ci + 1, clips.size(), cfg.clip_name.c_str(), W, H, F_aligned, T_lat, T_aud,
                     cfg.steps, cfg.sampler.c_str());

        // 1. Load conditioning & initial noise
        std::vector<float> cond_raw;
        if (!read_f32_file(cfg.cond_raw_f32, cond_raw, out_err)) return false;
        const int text_dim = 5120;
        const int l_txt = static_cast<int>(cond_raw.size() / text_dim);
        if (l_txt <= 0) { if (out_err) *out_err = "Empty cond_raw_f32"; return false; }

        std::vector<int32_t> token_tags;
        if (!cfg.token_tags_i32.empty() && std::filesystem::exists(cfg.token_tags_i32)) {
            if (!read_i32_file(cfg.token_tags_i32, token_tags, out_err)) return false;
        }

        std::vector<float> v_lat(static_cast<size_t>(24) * T_lat * H_lat * W_lat, 0.0f);
        std::vector<float> a_lat(static_cast<size_t>(32) * 2 * T_aud, 0.0f);
        if (!cfg.init_noise_video_f32.empty()) {
            if (!read_f32_file(cfg.init_noise_video_f32, v_lat, out_err)) return false;
        } else {
            std::mt19937_64 rng(cfg.seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : v_lat) v = nd(rng);
        }
        if (!cfg.init_noise_audio_f32.empty()) {
            if (!read_f32_file(cfg.init_noise_audio_f32, a_lat, out_err)) return false;
        } else {
            std::mt19937_64 rng(cfg.seed ^ 0xA0D10ULL);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : a_lat) v = nd(rng);
        }

        // Keyframe latent: explicit file OR previous clip's encoded tail frame!
        std::vector<float> kf_lat;
        if (!cfg.keyframe_latent_f32.empty() && std::filesystem::exists(cfg.keyframe_latent_f32)) {
            if (!read_f32_file(cfg.keyframe_latent_f32, kf_lat, out_err)) return false;
        } else if (cfg.chain_from_prev_tail && !carry_kf_latent.empty() && carry_kf_h == H_lat && carry_kf_w == W_lat) {
            kf_lat = carry_kf_latent;
        }

        std::vector<float> sigmas = cfg.sigmas.empty()
            ? compute_simple_sigmas(cfg.steps, cfg.sigma_shift_video)
            : cfg.sigmas;

        // 2. Load 33B BF16 DiT (+ merge Turbo LoRA), run sampling, then UNLOAD DiT to free 66GB!
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (ops_->load_dit(ctx_, paths_.dit_path.c_str(),
                               paths_.lora_path.empty() ? nullptr : paths_.lora_path.c_str(),
                               paths_.lora_strength, err_buf, sizeof(err_buf)) != 0) {
                if (out_err) *out_err = std::string("load_dit failed: ") + err_buf;
                return false;
            }
            tm.dit_load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        std::vector<float> cond_ref_dump, step0_v_dump, step0_a_dump;
        if (cfg.dump_latents) {
            cond_ref_dump.resize(static_cast<size_t>(l_txt) * 5376);
            step0_v_dump.resize(v_lat.size());
            step0_a_dump.resize(a_lat.size());
        }

        {
            const auto t0 = std::chrono::steady_clock::now();
            llmoo_minimax_h3_sample_params_t sp{};
            sp.cond_raw              = cond_raw.data();
            sp.token_tags            = token_tags.empty() ? nullptr : token_tags.data();
            sp.l_txt                 = l_txt;
            sp.text_dim              = text_dim;
            sp.keyframe_latent       = kf_lat.empty() ? nullptr : kf_lat.data();
            sp.keyframe_frame_idx    = 0;
            sp.visual_cond_noise_aug = cfg.visual_cond_noise_aug;
            sp.video_latent          = v_lat.data();
            sp.audio_latent          = a_lat.data();
            sp.lat_t                 = T_lat;
            sp.lat_h                 = H_lat;
            sp.lat_w                 = W_lat;
            sp.aud_t                 = T_aud;
            sp.sigmas                = sigmas.data();
            sp.num_steps             = static_cast<int32_t>(sigmas.size()) - 1;
            sp.sampler_kind          = (cfg.sampler == "euler") ? 1 : 0;
            sp.sigma_shift_video     = cfg.sigma_shift_video;
            sp.sigma_shift_audio     = cfg.sigma_shift_audio;
            sp.audio_scale           = cfg.audio_scale;
            sp.seed                  = cfg.seed;
            sp.out_cond_refined      = cfg.dump_latents ? cond_ref_dump.data() : nullptr;
            sp.out_step0_vel_video   = cfg.dump_latents ? step0_v_dump.data() : nullptr;
            sp.out_step0_vel_audio   = cfg.dump_latents ? step0_a_dump.data() : nullptr;

            if (ops_->dit_sample_loop(ctx_, &sp, err_buf, sizeof(err_buf)) != 0) {
                if (out_err) *out_err = std::string("dit_sample_loop failed: ") + err_buf;
                return false;
            }
            tm.dit_sample_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double alloc_gb = 0.0, free_gb = 0.0;
            if (ops_->memory_stats) ops_->memory_stats(ctx_, &alloc_gb, &free_gb);
            tm.mem_peak_gb = alloc_gb;
        }

        // Unload 66.3 GB DiT before loading Video/Audio VAEs (keeps peak unified memory ~70 GB!)
        if (ops_->unload_dit) ops_->unload_dit(ctx_);

        if (!cfg.out_dir.empty() && cfg.dump_latents) {
            write_f32_file(cfg.out_dir + "/llmoo_cond_refined.f32", cond_ref_dump);
            write_f32_file(cfg.out_dir + "/llmoo_step0_vel_video.f32", step0_v_dump);
            write_f32_file(cfg.out_dir + "/llmoo_step0_vel_audio.f32", step0_a_dump);
            write_f32_file(cfg.out_dir + "/llmoo_denoised_video_latent.f32", v_lat);
            write_f32_file(cfg.out_dir + "/llmoo_denoised_audio_latent.f32", a_lat);
        }

        // 3. Decode Video VAE (+ encode tail frame for next clip's continuous chaining!)
        std::vector<float> rgb_fhwc(static_cast<size_t>(F_aligned + 16) * H * W * 3, 0.0f);
        int32_t out_F = F_aligned;
        if (!paths_.video_vae_path.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ops_->load_video_vae(ctx_, paths_.video_vae_path.c_str(), err_buf, sizeof(err_buf)) != 0) {
                if (out_err) *out_err = std::string("load_video_vae failed: ") + err_buf;
                return false;
            }
            if (ops_->decode_video_vae(ctx_, v_lat.data(), T_lat, H_lat, W_lat,
                                       rgb_fhwc.data(), &out_F, err_buf, sizeof(err_buf)) != 0) {
                if (out_err) *out_err = std::string("decode_video_vae failed: ") + err_buf;
                return false;
            }
            rgb_fhwc.resize(static_cast<size_t>(out_F) * H * W * 3);
            tm.video_vae_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            // Encode last decoded frame as next clip's keyframe latent if needed!
            if (ci + 1 < clips.size() && clips[ci + 1].chain_from_prev_tail &&
                clips[ci + 1].keyframe_latent_f32.empty() && out_F > 0) {
                const auto tk0 = std::chrono::steady_clock::now();
                carry_kf_latent.resize(static_cast<size_t>(24) * H_lat * W_lat);
                const float* tail_rgb = rgb_fhwc.data() + static_cast<size_t>(out_F - 1) * H * W * 3;
                if (ops_->encode_video_keyframe(ctx_, tail_rgb, H, W, carry_kf_latent.data(),
                                                err_buf, sizeof(err_buf)) != 0) {
                    if (out_err) *out_err = std::string("encode_video_keyframe failed: ") + err_buf;
                    return false;
                }
                carry_kf_h = H_lat;
                carry_kf_w = W_lat;
                tm.keyframe_encode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tk0).count();
                if (!cfg.out_dir.empty() && cfg.dump_latents) {
                    write_f32_file(cfg.out_dir + "/llmoo_tail_keyframe_latent.f32", carry_kf_latent);
                }
            }
            if (ops_->unload_video_vae) ops_->unload_video_vae(ctx_);
        }

        // 4. Decode 32 kHz Stereo Audio VAE (BigVGAN)
        const size_t n_audio_samples = static_cast<size_t>(T_aud) * 800;
        std::vector<float> audio_2l(2 * n_audio_samples, 0.0f);
        std::string wav_path;
        if (!paths_.audio_vae_path.empty() && ops_->decode_audio_vae) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ops_->load_audio_vae(ctx_, paths_.audio_vae_path.c_str(), err_buf, sizeof(err_buf)) != 0) {
                if (out_err) *out_err = std::string("load_audio_vae failed: ") + err_buf;
                return false;
            }
            if (ops_->decode_audio_vae(ctx_, a_lat.data(), T_aud, audio_2l.data(), err_buf, sizeof(err_buf)) != 0) {
                if (out_err) *out_err = std::string("decode_audio_vae failed: ") + err_buf;
                return false;
            }
            if (ops_->unload_audio_vae) ops_->unload_audio_vae(ctx_);
            tm.audio_vae_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!cfg.out_dir.empty()) {
                wav_path = cfg.out_dir + "/llmoo_audio.wav";
                write_wav_pcm16(audio_2l.data(), n_audio_samples, 32000, wav_path, out_err);
            }
        }

        // 5. Write per-clip MP4
        if (!cfg.out_dir.empty() && !rgb_fhwc.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!write_rgb_wav_mp4(rgb_fhwc.data(), out_F, H, W, cfg.fps, wav_path, cfg.out_dir + "/llmoo.mp4", out_err)) {
                return false;
            }
            tm.encode_mp4_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        // 6. Append to stitched continuous 3-clip movie (trim 1 duplicated anchor frame on clips > 0 + 40ms audio crossfade!)
        if (!combined_out_mp4.empty() && out_F > 0) {
            stitched_H = H; stitched_W = W; stitched_fps = cfg.fps;
            const int start_f = (ci > 0) ? 1 : 0;
            const size_t frame_elems = static_cast<size_t>(H) * W * 3;
            stitched_rgb.insert(stitched_rgb.end(),
                                rgb_fhwc.begin() + static_cast<ptrdiff_t>(start_f * frame_elems),
                                rgb_fhwc.end());
            stitched_F += (out_F - start_f);

            const size_t trim_a = (ci > 0) ? static_cast<size_t>(std::llround(32000.0 / cfg.fps)) : 0;
            const size_t cur_len = (n_audio_samples > trim_a) ? (n_audio_samples - trim_a) : 0;
            const float* c0 = audio_2l.data() + trim_a;
            const float* c1 = audio_2l.data() + n_audio_samples + trim_a;
            if (stitched_a0.empty()) {
                stitched_a0.assign(c0, c0 + cur_len);
                stitched_a1.assign(c1, c1 + cur_len);
            } else if (cur_len > 0) {
                const size_t fade = std::min({static_cast<size_t>(1280), stitched_a0.size(), cur_len}); // 40ms @ 32kHz
                const size_t prev_n = stitched_a0.size();
                for (size_t k = 0; k < fade; ++k) {
                    const double t = static_cast<double>(k) / static_cast<double>(std::max<size_t>(1, fade - 1));
                    const float w0 = static_cast<float>(std::cos(t * 1.5707963267948966));
                    const float w1 = static_cast<float>(std::sin(t * 1.5707963267948966));
                    stitched_a0[prev_n - fade + k] = stitched_a0[prev_n - fade + k] * w0 + c0[k] * w1;
                    stitched_a1[prev_n - fade + k] = stitched_a1[prev_n - fade + k] * w0 + c1[k] * w1;
                }
                stitched_a0.insert(stitched_a0.end(), c0 + fade, c0 + cur_len);
                stitched_a1.insert(stitched_a1.end(), c1 + fade, c1 + cur_len);
            }
        }

        tm.total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_clip0).count();
        std::fprintf(stderr,
                     "  -> DONE %s in %.2fs [load=%.2fs dit=%.2fs vvae=%.2fs avae=%.2fs kf=%.2fs enc=%.2fs] peak=%.2fGB\n",
                     cfg.clip_name.c_str(), tm.total_sec, tm.dit_load_sec, tm.dit_sample_sec,
                     tm.video_vae_decode_sec, tm.audio_vae_decode_sec, tm.keyframe_encode_sec,
                     tm.encode_mp4_sec, tm.mem_peak_gb);

        j_clips.push_back({
            {"clip_name", cfg.clip_name},
            {"dit_load_sec", tm.dit_load_sec},
            {"dit_sample_sec", tm.dit_sample_sec},
            {"video_vae_decode_sec", tm.video_vae_decode_sec},
            {"audio_vae_decode_sec", tm.audio_vae_decode_sec},
            {"keyframe_encode_sec", tm.keyframe_encode_sec},
            {"encode_mp4_sec", tm.encode_mp4_sec},
            {"compute_only_sec", tm.dit_sample_sec + tm.video_vae_decode_sec + tm.audio_vae_decode_sec},
            {"total_sec", tm.total_sec},
            {"mem_peak_gb", tm.mem_peak_gb},
            {"out_frames", out_F},
        });
    }

    if (!combined_out_mp4.empty() && stitched_F > 0) {
        std::string comb_wav;
        if (!stitched_a0.empty()) {
            comb_wav = combined_out_mp4 + ".wav";
            std::vector<float> flat(stitched_a0.size() * 2);
            std::memcpy(flat.data(), stitched_a0.data(), stitched_a0.size() * sizeof(float));
            std::memcpy(flat.data() + stitched_a0.size(), stitched_a1.data(), stitched_a1.size() * sizeof(float));
            write_wav_pcm16(flat.data(), stitched_a0.size(), 32000, comb_wav, out_err);
        }
        if (!write_rgb_wav_mp4(stitched_rgb.data(), stitched_F, stitched_H, stitched_W,
                               stitched_fps, comb_wav, combined_out_mp4, out_err)) {
            return false;
        }
        std::fprintf(stderr, "[llmoo-h3] Wrote combined continuous video: %s (%d frames = %.2fs)\n",
                     combined_out_mp4.c_str(), stitched_F, static_cast<double>(stitched_F) / stitched_fps);
    }

    if (!timings_json_path.empty()) {
        nlohmann::json root = {
            {"backend", backend_name()},
            {"clips", j_clips},
        };
        std::ofstream f(timings_json_path, std::ios::trunc);
        f << root.dump(2) << "\n";
    }
    return true;
}

} // namespace llmoo
