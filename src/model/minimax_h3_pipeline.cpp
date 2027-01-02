#include "llmoo/model/minimax_h3_pipeline.hpp"

#include "llmoo/ir/registry.hpp"
#include "llmoo/model/tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <tuple>
#include <unordered_map>

namespace llmoo {

namespace {

constexpr int    kFramePerToken[5] = {1, 4, 4, 4, 4};
constexpr double kFrameRescale     = 5.0 / 3.0;
constexpr float  kImageNetMean[3]  = {0.485f, 0.456f, 0.406f};
constexpr float  kImageNetStd[3]   = {0.229f, 0.224f, 0.225f};

constexpr float kVaeLatentsMean[24] = {
     0.858090341091156f,  -0.9606591463088989f,  1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f,  0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f,  0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f,
};
constexpr float kVaeLatentsStd[24] = {
    1.2223774194717407f,  1.2767263650894165f,  1.6831774711608887f,  1.7549455165863037f,
    1.5636216402053833f,  2.194143533706665f,   0.9653137922286988f,  1.0569885969161988f,
    0.841948926448822f,   0.7729952931404114f,  1.8955937623977661f,  0.946841835975647f,
    0.7996809482574463f,  0.44988900423049925f, 0.7197399735450745f,  0.6936293244361878f,
    2.961095094680786f,   2.7694199085235595f,  3.0496184825897217f,  2.1088054180145265f,
    3.276226282119751f,   3.1627357006073f,     2.2816812992095948f,  2.6127843856811525f,
};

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

bool read_safetensors_f32_tensor(const std::string& path, const std::string& key, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (128ULL << 20)) return false;
    std::string raw(static_cast<size_t>(hdr_len), '\0');
    ifs.read(raw.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;
    auto hdr = nlohmann::json::parse(raw, nullptr, false);
    if (!hdr.is_object()) return false;
    std::string eff_key = key;
    if (!hdr.contains(eff_key)) eff_key = "model.diffusion_model." + key;
    if (!hdr.contains(eff_key) || !hdr[eff_key].is_object()) return false;
    const auto& entry = hdr[eff_key];
    const auto& offs = entry["data_offsets"];
    if (!offs.is_array() || offs.size() != 2u) return false;
    const uint64_t beg = offs[0].get<uint64_t>();
    const uint64_t end = offs[1].get<uint64_t>();
    if (end <= beg || entry.value("dtype", "") != "F32") return false;
    const size_t n = static_cast<size_t>((end - beg) / 4);
    out.resize(n);
    ifs.seekg(static_cast<std::streamoff>(8ULL + hdr_len + beg), std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * 4));
    return static_cast<bool>(ifs);
}

double time_shift_sigma(double sigma, double from_shift, double to_shift) {
    double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return (to_shift * base) / (1.0 + (to_shift - 1.0) * base);
}

// patchify_video: [24, T, H, W] -> [T*(H/2)*(W/2), 96]
std::vector<float> patchify_video_cpu(const float* src, int T, int H, int W) {
    const int h2 = H / 2;
    const int w2 = W / 2;
    std::vector<float> out(static_cast<size_t>(T) * h2 * w2 * 96);
    for (int t = 0; t < T; ++t) {
        for (int ih = 0; ih < h2; ++ih) {
            for (int iw = 0; iw < w2; ++iw) {
                float* dst = out.data() + ((static_cast<size_t>(t) * h2 + ih) * w2 + iw) * 96;
                for (int c = 0; c < 24; ++c) {
                    const size_t c_base = (static_cast<size_t>(c) * T + t) * H * W;
                    dst[c * 4 + 0] = src[c_base + (ih * 2 + 0) * W + (iw * 2 + 0)];
                    dst[c * 4 + 1] = src[c_base + (ih * 2 + 0) * W + (iw * 2 + 1)];
                    dst[c * 4 + 2] = src[c_base + (ih * 2 + 1) * W + (iw * 2 + 0)];
                    dst[c * 4 + 3] = src[c_base + (ih * 2 + 1) * W + (iw * 2 + 1)];
                }
            }
        }
    }
    return out;
}

// unpatchify_video + negate: [T*(H/2)*(W/2), 96] -> [24, T, H, W]
std::vector<float> unpatchify_video_neg_cpu(const float* rows, int T, int H, int W) {
    const int h2 = H / 2;
    const int w2 = W / 2;
    std::vector<float> out(static_cast<size_t>(24) * T * H * W);
    for (int t = 0; t < T; ++t) {
        for (int ih = 0; ih < h2; ++ih) {
            for (int iw = 0; iw < w2; ++iw) {
                const float* src = rows + ((static_cast<size_t>(t) * h2 + ih) * w2 + iw) * 96;
                for (int c = 0; c < 24; ++c) {
                    const size_t c_base = (static_cast<size_t>(c) * T + t) * H * W;
                    out[c_base + (ih * 2 + 0) * W + (iw * 2 + 0)] = -src[c * 4 + 0];
                    out[c_base + (ih * 2 + 0) * W + (iw * 2 + 1)] = -src[c * 4 + 1];
                    out[c_base + (ih * 2 + 1) * W + (iw * 2 + 0)] = -src[c * 4 + 2];
                    out[c_base + (ih * 2 + 1) * W + (iw * 2 + 1)] = -src[c * 4 + 3];
                }
            }
        }
    }
    return out;
}

// pack_audio: [32, 2, T] -> [2*T, 32] (channel-major)
std::vector<float> pack_audio_cpu(const float* src, int T) {
    std::vector<float> out(static_cast<size_t>(2 * T) * 32);
    for (int ch = 0; ch < 2; ++ch) {
        for (int t = 0; t < T; ++t) {
            float* dst = out.data() + static_cast<size_t>(ch * T + t) * 32;
            for (int c = 0; c < 32; ++c) {
                dst[c] = src[(static_cast<size_t>(c) * 2 + ch) * T + t];
            }
        }
    }
    return out;
}

// unpack_audio + negate: [2*T, 32] -> [32, 2, T]
std::vector<float> unpack_audio_neg_cpu(const float* rows, int T) {
    std::vector<float> out(static_cast<size_t>(32) * 2 * T);
    for (int ch = 0; ch < 2; ++ch) {
        for (int t = 0; t < T; ++t) {
            const float* src = rows + static_cast<size_t>(ch * T + t) * 32;
            for (int c = 0; c < 32; ++c) {
                out[(static_cast<size_t>(c) * 2 + ch) * T + t] = -src[c];
            }
        }
    }
    return out;
}

std::vector<float> make_h3_sinusoidal_256(const std::vector<float>& unique_t) {
    const size_t M = unique_t.size();
    std::vector<float> emb(M * 256u);
    const double scale = -std::log(10000.0) / 128.0;
    for (size_t m = 0; m < M; ++m) {
        const float tv = unique_t[m];
        for (int k = 0; k < 128; ++k) {
            const float freq = static_cast<float>(std::exp(scale * k));
            const float ang  = tv * freq;
            emb[m * 256u + static_cast<size_t>(k)]       = std::cos(ang);
            emb[m * 256u + static_cast<size_t>(128 + k)] = std::sin(ang);
        }
    }
    return emb;
}

struct H3PackedInfo {
    int seq_len = 0;
    int text_a = 0, text_b = 0;
    bool has_cond = false;
    int cond_a = 0, cond_b = 0;
    int aud_a = 0, aud_b = 0;
    int vid_a = 0, vid_b = 0;
    std::vector<float> cos_s48; // [S, 48]
    std::vector<float> sin_s48; // [S, 48]
};

H3PackedInfo build_packed_layout_and_rope(int l_txt, bool has_cond, int lat_t, int lat_h, int lat_w, int aud_t,
                                          const std::vector<float>& inv_freq_16) {
    H3PackedInfo info;
    const int ph = lat_h / 2;
    const int pw = lat_w / 2;
    const int frame_rows = ph * pw;

    const double area = std::sqrt(static_cast<double>(lat_h) * static_cast<double>(lat_w));
    auto make_axis = [&](int dim) {
        const double ratio = static_cast<double>(dim) / area;
        const int n = dim / 2;
        std::vector<double> ax(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            ax[static_cast<size_t>(i)] = (static_cast<double>(i) * (ratio / n) + (1.0 - ratio) * 0.5) * 32.0;
        }
        return ax;
    };
    std::vector<double> ax_h = make_axis(lat_h);
    std::vector<double> ax_w = make_axis(lat_w);
    const double w_low  = ax_w.front();
    const double w_high = ax_w.back();

    auto make_vt = [&](int n, double origin) {
        std::vector<double> vt(static_cast<size_t>(n), origin);
        double acc = origin;
        for (int k = 1; k < n; ++k) {
            acc += kFrameRescale * static_cast<double>(kFramePerToken[(k - 1) % 5]);
            vt[static_cast<size_t>(k)] = acc;
        }
        return vt;
    };

    int row = 0;
    info.text_a = row; row += l_txt; info.text_b = row;
    info.has_cond = has_cond;
    if (has_cond) {
        info.cond_a = row; row += frame_rows; info.cond_b = row;
    }
    info.aud_a = row; row += aud_t * 2; info.aud_b = row;
    info.vid_a = row; row += lat_t * frame_rows; info.vid_b = row;
    info.seq_len = row;

    std::vector<float> pos(static_cast<size_t>(info.seq_len) * 3, 0.0f);
    auto set_p = [&](int r, double t, double h, double w) {
        pos[static_cast<size_t>(r) * 3 + 0] = static_cast<float>(t);
        pos[static_cast<size_t>(r) * 3 + 1] = static_cast<float>(h);
        pos[static_cast<size_t>(r) * 3 + 2] = static_cast<float>(w);
    };

    for (int i = 0; i < l_txt; ++i) set_p(info.text_a + i, static_cast<double>(i), 0.0, 0.0);
    const double cursor = static_cast<double>(l_txt);

    if (has_cond) {
        int r = info.cond_a;
        for (int ih = 0; ih < ph; ++ih) {
            for (int iw = 0; iw < pw; ++iw) {
                set_p(r++, cursor, ax_h[static_cast<size_t>(ih)], ax_w[static_cast<size_t>(iw)]);
            }
        }
    }

    for (int t = 0; t < aud_t; ++t) {
        set_p(info.aud_a + t,         cursor + static_cast<double>(t), 0.0, w_low);
        set_p(info.aud_a + aud_t + t, cursor + static_cast<double>(t), 0.0, w_high);
    }

    std::vector<double> vt = make_vt(lat_t, cursor);
    int r = info.vid_a;
    for (int it = 0; it < lat_t; ++it) {
        for (int ih = 0; ih < ph; ++ih) {
            for (int iw = 0; iw < pw; ++iw) {
                set_p(r++, vt[static_cast<size_t>(it)], ax_h[static_cast<size_t>(ih)], ax_w[static_cast<size_t>(iw)]);
            }
        }
    }

    info.cos_s48.resize(static_cast<size_t>(info.seq_len) * 48);
    info.sin_s48.resize(static_cast<size_t>(info.seq_len) * 48);
    for (int s = 0; s < info.seq_len; ++s) {
        for (int ax = 0; ax < 3; ++ax) {
            const float pv = pos[static_cast<size_t>(s) * 3 + ax];
            for (int k = 0; k < 16; ++k) {
                const float ang = pv * inv_freq_16[static_cast<size_t>(k)];
                info.cos_s48[static_cast<size_t>(s) * 48 + ax * 16 + k] = std::cos(ang);
                info.sin_s48[static_cast<size_t>(s) * 48 + ax * 16 + k] = std::sin(ang);
            }
        }
    }
    return info;
}

std::tuple<std::vector<int>, std::vector<int>, std::vector<int>>
split_vae_tiles(int input_len, int tile_size = 256, int tile_overlap_min = 64, int vae_ratio = 16) {
    if (tile_size >= input_len) return {{0}, {input_len}, {}};
    int N = (input_len + tile_size - 1) / tile_size;
    std::vector<int> overlaps;
    int remaining = 0;
    while (true) {
        overlaps.assign(static_cast<size_t>(N - 1), tile_overlap_min);
        remaining = tile_size * N - (N - 1) * tile_overlap_min - input_len;
        if (remaining < 0) ++N;
        else break;
    }
    int rem_units = remaining / vae_ratio;
    for (int i = 0; i < rem_units; ++i) overlaps[static_cast<size_t>(i % (N - 1))] += vae_ratio;
    std::vector<int> starts = {0};
    for (int i = 0; i < N - 1; ++i) starts.push_back(starts.back() + tile_size - overlaps[static_cast<size_t>(i)]);
    return {starts, std::vector<int>(static_cast<size_t>(N), tile_size), overlaps};
}

// 4D tensor helper [T, H, W, C] for clean spatial/temporal overlap blending
struct VolTHWC {
    int T = 0, H = 0, W = 0, C = 0;
    std::vector<float> data;
    float* ptr(int t, int h, int w) {
        return data.data() + ((static_cast<size_t>(t) * H + h) * W + w) * C;
    }
    const float* ptr(int t, int h, int w) const {
        return data.data() + ((static_cast<size_t>(t) * H + h) * W + w) * C;
    }
};

VolTHWC blend_w(const VolTHWC& a, const VolTHWC& b, int ov) {
    const int ext = std::min({a.W, b.W, ov});
    VolTHWC out = b;
    if (ext <= 0) return out;
    for (int t = 0; t < b.T; ++t) {
        for (int h = 0; h < b.H; ++h) {
            for (int i = 0; i < ext; ++i) {
                const float wb = static_cast<float>(i) / static_cast<float>(ext);
                const float wa = 1.0f - wb;
                const float* pa = a.ptr(t, h, a.W - ext + i);
                const float* pb = b.ptr(t, h, i);
                float* po = out.ptr(t, h, i);
                for (int c = 0; c < b.C; ++c) po[c] = pa[c] * wa + pb[c] * wb;
            }
        }
    }
    return out;
}

VolTHWC blend_h(const VolTHWC& a, const VolTHWC& b, int ov) {
    const int ext = std::min({a.H, b.H, ov});
    VolTHWC out = b;
    if (ext <= 0) return out;
    for (int t = 0; t < b.T; ++t) {
        for (int i = 0; i < ext; ++i) {
            const float wb = static_cast<float>(i) / static_cast<float>(ext);
            const float wa = 1.0f - wb;
            for (int w = 0; w < b.W; ++w) {
                const float* pa = a.ptr(t, a.H - ext + i, w);
                const float* pb = b.ptr(t, i, w);
                float* po = out.ptr(t, i, w);
                for (int c = 0; c < b.C; ++c) po[c] = pa[c] * wa + pb[c] * wb;
            }
        }
    }
    return out;
}

VolTHWC blend_t(const VolTHWC& a, const VolTHWC& b, int ov) {
    const int ext = std::min({a.T, b.T, ov});
    VolTHWC out = b;
    if (ext <= 0) return out;
    const size_t slice_n = static_cast<size_t>(b.H) * b.W * b.C;
    for (int i = 0; i < ext; ++i) {
        const float wb = static_cast<float>(i) / static_cast<float>(ext);
        const float wa = 1.0f - wb;
        const float* pa = a.data.data() + static_cast<size_t>(a.T - ext + i) * slice_n;
        const float* pb = b.data.data() + static_cast<size_t>(i) * slice_n;
        float* po       = out.data.data() + static_cast<size_t>(i) * slice_n;
        for (size_t k = 0; k < slice_n; ++k) po[k] = pa[k] * wa + pb[k] * wb;
    }
    return out;
}

VolTHWC concat_w(const std::vector<VolTHWC>& parts, const std::vector<int>& trim_right) {
    if (parts.size() == 1u) return parts[0];
    int total_w = 0;
    for (size_t j = 0; j < parts.size(); ++j) total_w += (parts[j].W - trim_right[j]);
    VolTHWC out{parts[0].T, parts[0].H, total_w, parts[0].C,
                std::vector<float>(static_cast<size_t>(parts[0].T) * parts[0].H * total_w * parts[0].C)};
    for (int t = 0; t < out.T; ++t) {
        for (int h = 0; h < out.H; ++h) {
            int w_off = 0;
            for (size_t j = 0; j < parts.size(); ++j) {
                const int keep_w = parts[j].W - trim_right[j];
                std::memcpy(out.ptr(t, h, w_off), parts[j].ptr(t, h, 0),
                            static_cast<size_t>(keep_w) * out.C * sizeof(float));
                w_off += keep_w;
            }
        }
    }
    return out;
}

VolTHWC concat_h(const std::vector<VolTHWC>& parts, const std::vector<int>& trim_bottom) {
    if (parts.size() == 1u) return parts[0];
    int total_h = 0;
    for (size_t i = 0; i < parts.size(); ++i) total_h += (parts[i].H - trim_bottom[i]);
    VolTHWC out{parts[0].T, total_h, parts[0].W, parts[0].C,
                std::vector<float>(static_cast<size_t>(parts[0].T) * total_h * parts[0].W * parts[0].C)};
    const size_t row_elems = static_cast<size_t>(out.W) * out.C;
    for (int t = 0; t < out.T; ++t) {
        int h_off = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const int keep_h = parts[i].H - trim_bottom[i];
            std::memcpy(out.ptr(t, h_off, 0), parts[i].ptr(t, 0, 0),
                        static_cast<size_t>(keep_h) * row_elems * sizeof(float));
            h_off += keep_h;
        }
    }
    return out;
}

} // namespace

MiniMaxH3Pipeline::~MiniMaxH3Pipeline() { release(); }

void MiniMaxH3Pipeline::release() {
    unload_dit();
    unload_video_vae();
    unload_audio_vae();
    prompt_cache_.clear();
    initialized_ = false;
    active_backend_name_.clear();
}

void MiniMaxH3Pipeline::unload_dit() {
    dit_be_.reset();
    refiner_cir_ = CompiledIR{};
    dit_cir_     = CompiledIR{};
    dit_shapes_.clear();
    rope_inv_freq_.clear();
}

void MiniMaxH3Pipeline::unload_video_vae() {
    vvae_be_.reset();
    vdec_cir_ = CompiledIR{};
    venc_cir_ = CompiledIR{};
    vvae_shapes_.clear();
}

void MiniMaxH3Pipeline::unload_audio_vae() {
    avae_be_.reset();
    avae_cir_ = CompiledIR{};
    avae_shapes_.clear();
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
    preferred_backend_ = preferred_backend;
#ifndef _WIN32
    // Keep FP32 islands (video/audio patch proj, time_embedder, final heads) in true IEEE-754 FP32!
    ::setenv("MLX_ENABLE_TF32", "0", 0);
#endif
    auto probe = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
    if (!probe) {
        if (out_err) *out_err = "Failed to initialize unified llmoo Backend for MiniMax-H3";
        return false;
    }
    active_backend_name_ = probe->name();
    initialized_ = true;
    std::fprintf(stderr, "[llmoo-h3] Initialized backend: %s (100%% .oom + unified Backend)\n",
                 active_backend_name_.c_str());
    return true;
}

bool MiniMaxH3Pipeline::load_dit(const std::string& dit_path,
                                 const std::string& lora_path,
                                 float              lora_strength,
                                 std::string*       out_err) {
    unload_dit();
#ifndef _WIN32
    ::setenv("MLX_ENABLE_TF32", "0", 0);
#endif
    dit_be_ = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
    if (!dit_be_) {
        if (out_err) *out_err = "Failed to create backend for MiniMax-H3 DiT";
        return false;
    }
    active_backend_name_ = dit_be_->name();

    if (!lora_path.empty() && std::fabs(lora_strength) >= 1e-9f) {
        nlohmann::json j = {
            {"loras", nlohmann::json::array({{{"path", lora_path}, {"strength", lora_strength}}})}
        };
        dit_be_->set_runtime_schedule_json(j.dump());
    }

    VocabData vocab;
    if (!dit_be_->load_gguf(dit_path.c_str(), /*max_ctx=*/0, dit_cfg_, vocab, dit_shapes_)) {
        if (out_err) *out_err = "Failed to load MiniMax-H3 DiT: " + dit_path;
        unload_dit();
        return false;
    }

    if (!read_safetensors_f32_tensor(dit_path, "rope.inv_freq", rope_inv_freq_) || rope_inv_freq_.size() != 16u) {
        // Fallback standard theta=10000 16-freq schedule if not found in header
        rope_inv_freq_.resize(16);
        for (int k = 0; k < 16; ++k) {
            rope_inv_freq_[static_cast<size_t>(k)] = static_cast<float>(std::pow(10000.0, -2.0 * k / 32.0));
        }
    }

    // Compile BOTH minimax_h3_refiner and minimax_h3 against the single loaded dit_be_!
    {
        ModelConfig rcfg = dit_cfg_;
        rcfg.arch = "minimax_h3_refiner";
        rcfg.set("arch", "minimax_h3_refiner");
        ModelIR rir;
        if (!ArchRegistry::instance().build("minimax_h3_refiner", rcfg, dit_shapes_, rir)) {
            if (out_err) *out_err = "Failed to build arch/minimax_h3_refiner.oom IR";
            unload_dit();
            return false;
        }
        std::string cerr;
        if (!compile_ir(rir, rcfg, dit_shapes_, dit_be_->capabilities(), refiner_cir_, &cerr)) {
            if (out_err) *out_err = "compile_ir(minimax_h3_refiner) failed: " + cerr;
            unload_dit();
            return false;
        }
        if (!dit_be_->init_caches(refiner_cir_)) {
            if (out_err) *out_err = "init_caches(minimax_h3_refiner) failed";
            unload_dit();
            return false;
        }
    }
    {
        dit_cfg_.arch = "minimax_h3";
        dit_cfg_.set("arch", "minimax_h3");
        ModelIR dir;
        if (!ArchRegistry::instance().build("minimax_h3", dit_cfg_, dit_shapes_, dir)) {
            if (out_err) *out_err = "Failed to build arch/minimax_h3.oom IR";
            unload_dit();
            return false;
        }
        std::string cerr;
        if (!compile_ir(dir, dit_cfg_, dit_shapes_, dit_be_->capabilities(), dit_cir_, &cerr)) {
            if (out_err) *out_err = "compile_ir(minimax_h3) failed: " + cerr;
            unload_dit();
            return false;
        }
        if (!dit_be_->init_caches(dit_cir_)) {
            if (out_err) *out_err = "init_caches(minimax_h3) failed";
            unload_dit();
            return false;
        }
    }

    std::fprintf(stderr, "[llmoo-h3] Loaded 50-layer 33B MiniMax-H3 Omni-DiT via arch/minimax_h3.oom on %s (lora=%s)\n",
                 dit_be_->name(), (!lora_path.empty() ? "merged" : "none"));
    return true;
}

bool MiniMaxH3Pipeline::load_video_vae(const std::string& vae_path, std::string* out_err) {
    unload_video_vae();
    vvae_be_ = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
    if (!vvae_be_) {
        if (out_err) *out_err = "Failed to create backend for MiniMax-H3 Video VAE";
        return false;
    }
    VocabData vocab;
    if (!vvae_be_->load_gguf(vae_path.c_str(), /*max_ctx=*/0, vvae_cfg_, vocab, vvae_shapes_)) {
        if (out_err) *out_err = "Failed to load MiniMax-H3 Video VAE: " + vae_path;
        unload_video_vae();
        return false;
    }

    {
        ModelConfig dcfg = vvae_cfg_;
        dcfg.arch = "minimax_h3_vae_dec";
        dcfg.set("arch", "minimax_h3_vae_dec");
        ModelIR dir;
        if (!ArchRegistry::instance().build("minimax_h3_vae_dec", dcfg, vvae_shapes_, dir)) {
            if (out_err) *out_err = "Failed to build arch/minimax_h3_vae_dec.oom IR";
            unload_video_vae();
            return false;
        }
        std::string cerr;
        if (!compile_ir(dir, dcfg, vvae_shapes_, vvae_be_->capabilities(), vdec_cir_, &cerr)) {
            if (out_err) *out_err = "compile_ir(minimax_h3_vae_dec) failed: " + cerr;
            unload_video_vae();
            return false;
        }
        if (!vvae_be_->init_caches(vdec_cir_)) {
            if (out_err) *out_err = "init_caches(minimax_h3_vae_dec) failed";
            unload_video_vae();
            return false;
        }
    }
    {
        ModelConfig ecfg = vvae_cfg_;
        ecfg.arch = "minimax_h3_vae_enc";
        ecfg.set("arch", "minimax_h3_vae_enc");
        ModelIR eir;
        if (!ArchRegistry::instance().build("minimax_h3_vae_enc", ecfg, vvae_shapes_, eir)) {
            if (out_err) *out_err = "Failed to build arch/minimax_h3_vae_enc.oom IR";
            unload_video_vae();
            return false;
        }
        std::string cerr;
        if (!compile_ir(eir, ecfg, vvae_shapes_, vvae_be_->capabilities(), venc_cir_, &cerr)) {
            if (out_err) *out_err = "compile_ir(minimax_h3_vae_enc) failed: " + cerr;
            unload_video_vae();
            return false;
        }
        if (!vvae_be_->init_caches(venc_cir_)) {
            if (out_err) *out_err = "init_caches(minimax_h3_vae_enc) failed";
            unload_video_vae();
            return false;
        }
    }
    return true;
}

bool MiniMaxH3Pipeline::load_audio_vae(const std::string& audio_vae_path, std::string* out_err) {
    unload_audio_vae();
    avae_be_ = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
    if (!avae_be_) {
        if (out_err) *out_err = "Failed to create backend for MiniMax-H3 Audio VAE";
        return false;
    }
    VocabData vocab;
    if (!avae_be_->load_gguf(audio_vae_path.c_str(), /*max_ctx=*/0, avae_cfg_, vocab, avae_shapes_)) {
        if (out_err) *out_err = "Failed to load MiniMax-H3 Audio VAE: " + audio_vae_path;
        unload_audio_vae();
        return false;
    }
    avae_cfg_.arch = "minimax_h3_audio_vae";
    avae_cfg_.set("arch", "minimax_h3_audio_vae");
    ModelIR air;
    if (!ArchRegistry::instance().build("minimax_h3_audio_vae", avae_cfg_, avae_shapes_, air)) {
        if (out_err) *out_err = "Failed to build arch/minimax_h3_audio_vae.oom IR";
        unload_audio_vae();
        return false;
    }
    std::string cerr;
    if (!compile_ir(air, avae_cfg_, avae_shapes_, avae_be_->capabilities(), avae_cir_, &cerr)) {
        if (out_err) *out_err = "compile_ir(minimax_h3_audio_vae) failed: " + cerr;
        unload_audio_vae();
        return false;
    }
    if (!avae_be_->init_caches(avae_cir_)) {
        if (out_err) *out_err = "init_caches(minimax_h3_audio_vae) failed";
        unload_audio_vae();
        return false;
    }
    return true;
}

bool MiniMaxH3Pipeline::dit_sample_loop(const MiniMaxH3SampleParams& p, std::string* out_err) {
    if (!dit_be_ || dit_cir_.ir.ops.empty() || refiner_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "MiniMax-H3 DiT not loaded";
        return false;
    }

    const int T_lat = p.lat_t, H_lat = p.lat_h, W_lat = p.lat_w, T_aud = p.aud_t;
    const bool use_cfg = (p.cfg_scale > 1.0001f && p.neg_cond_raw != nullptr && p.neg_l_txt > 0);

    auto run_refiner = [&](const float* raw_ptr, int32_t l_tok, std::vector<float>& out_ref) -> bool {
        std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
        in_slots["inputs"] = std::vector<float>(raw_ptr, raw_ptr + static_cast<size_t>(l_tok) * p.text_dim);
        if (!dit_be_->execute_subgraph(refiner_cir_, 0, static_cast<int>(refiner_cir_.ir.ops.size()),
                                       {}, 0, in_slots, out_slots)) {
            if (out_err) *out_err = "MiniMax-H3 TokenRefiner execute_subgraph failed";
            return false;
        }
        auto it = out_slots.find("logits");
        if (it == out_slots.end() || it->second.size() != static_cast<size_t>(l_tok) * 5376) {
            if (out_err) *out_err = "MiniMax-H3 TokenRefiner output size mismatch";
            return false;
        }
        out_ref = std::move(it->second);
        return true;
    };

    // 1. Run TokenRefiner ONCE per clip via arch/minimax_h3_refiner.oom
    std::vector<float> text_ref;
    if (!run_refiner(p.cond_raw, p.l_txt, text_ref)) return false;
    if (p.out_cond_refined) {
        std::memcpy(p.out_cond_refined, text_ref.data(), text_ref.size() * sizeof(float));
    }

    std::vector<float> neg_text_ref;
    if (use_cfg) {
        if (!run_refiner(p.neg_cond_raw, p.neg_l_txt, neg_text_ref)) return false;
    }

    // Build text tag runs (defaults to tag=1)
    std::vector<std::pair<int, int>> text_tag_runs;
    if (p.token_tags) {
        int run_s = 0;
        for (int i = 1; i <= p.l_txt; ++i) {
            if (i == p.l_txt || p.token_tags[i] != p.token_tags[run_s]) {
                text_tag_runs.push_back({i - run_s, static_cast<int>(p.token_tags[run_s])});
                run_s = i;
            }
        }
    } else {
        text_tag_runs.push_back({p.l_txt, 1});
    }
    const std::vector<std::pair<int, int>> neg_tag_runs = {{p.neg_l_txt, 1}};

    // 2. Prepare optional keyframe condition patches [frame_rows, 96] (with noise aug)
    const bool has_cond = (p.keyframe_latent != nullptr);
    const int frame_rows = (H_lat / 2) * (W_lat / 2);
    std::vector<float> kf_patches;
    if (has_cond) {
        kf_patches = patchify_video_cpu(p.keyframe_latent, 1, H_lat, W_lat);
        const float aug = p.visual_cond_noise_aug;
        if (aug < 1.0f) {
            std::mt19937_64 rng(p.seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : kf_patches) v = aug * v + (1.0f - aug) * nd(rng);
        }
    }
    const int cond_rows = has_cond ? frame_rows : 0;
    const int vid_rows  = T_lat * frame_rows;

    // 3. Static PackedLayout + partial 3D RoPE [S, 48]
    const H3PackedInfo pinfo = build_packed_layout_and_rope(p.l_txt, has_cond, T_lat, H_lat, W_lat, T_aud, rope_inv_freq_);
    H3PackedInfo pinfo_neg;
    if (use_cfg) {
        pinfo_neg = build_packed_layout_and_rope(p.neg_l_txt, has_cond, T_lat, H_lat, W_lat, T_aud, rope_inv_freq_);
    }

    // 4. Initial carried latents: x_0 = sigma_0 * noise
    const float sig0 = p.sigmas[0];
    const size_t nv = static_cast<size_t>(24) * T_lat * H_lat * W_lat;
    const size_t na = static_cast<size_t>(32) * 2 * T_aud;
    std::vector<float> x_v(nv), x_a(na);
    for (size_t k = 0; k < nv; ++k) x_v[k] = sig0 * p.video_latent[k];
    for (size_t k = 0; k < na; ++k) x_a[k] = sig0 * p.audio_latent[k];

    std::vector<float> old_den_v, old_den_a;
    bool has_old_den = false;
    float old_sigma = 0.0f;
    const float a_scale = p.audio_scale;
    const int dit_n_ops = static_cast<int>(dit_cir_.ir.ops.size());

    for (int step = 0; step < p.num_steps; ++step) {
        const float sig_v    = std::max(1e-6f, p.sigmas[step]);
        const float sig_next = p.sigmas[step + 1];
        const float sig_a    = static_cast<float>(time_shift_sigma(sig_v, p.sigma_shift_video, p.sigma_shift_audio));
        const float carry    = (std::fabs(a_scale - 1.0f) > 1e-6f) ? (sig_a / sig_v) : 1.0f;

        std::vector<float> audio_in(na);
        if (std::fabs(a_scale - 1.0f) > 1e-6f) {
            for (size_t k = 0; k < na; ++k) audio_in[k] = x_a[k] * carry;
        } else {
            audio_in = x_a;
        }

        const float t_v    = 1.0f - sig_v;
        const float t_a    = 1.0f - sig_a;
        const float t_cond = std::max(t_v, p.visual_cond_noise_aug);
        std::set<float> u_set = {t_v, t_a};
        if (has_cond) u_set.insert(t_cond);
        std::vector<float> unique_t(u_set.begin(), u_set.end());
        auto find_row = [&](float val) -> int {
            for (size_t idx = 0; idx < unique_t.size(); ++idx) {
                if (unique_t[idx] == val) return static_cast<int>(idx);
            }
            return 0;
        };
        const int rv = find_row(t_v);
        const int ra = find_row(t_a);
        const int rc = find_row(t_cond);

        // Pack [cond_kf?; patchify(x_v)] into v_patches and pack audio once
        std::vector<float> vid_p = patchify_video_cpu(x_v.data(), T_lat, H_lat, W_lat);
        std::vector<float> v_patches;
        v_patches.reserve(kf_patches.size() + vid_p.size());
        if (!kf_patches.empty()) v_patches.insert(v_patches.end(), kf_patches.begin(), kf_patches.end());
        v_patches.insert(v_patches.end(), vid_p.begin(), vid_p.end());
        const std::vector<float> a_patches = pack_audio_cpu(audio_in.data(), T_aud);
        const std::vector<float> t_sin     = make_h3_sinusoidal_256(unique_t);

        auto run_dit_branch = [&](const std::vector<float>& tref,
                                  const H3PackedInfo& pi,
                                  const std::vector<std::pair<int, int>>& tag_runs,
                                  std::vector<float>& branch_v,
                                  std::vector<float>& branch_a) -> bool {
            std::vector<float> mod_idx(static_cast<size_t>(pi.seq_len), 0.0f);
            {
                int off = pi.text_a;
                for (const auto& [len, tag] : tag_runs) {
                    const float rval = static_cast<float>(rv * 3 + tag);
                    for (int k = 0; k < len; ++k) mod_idx[static_cast<size_t>(off + k)] = rval;
                    off += len;
                }
            }
            if (has_cond) {
                const float rval = static_cast<float>(rc * 3 + 0);
                for (int k = pi.cond_a; k < pi.cond_b; ++k) mod_idx[static_cast<size_t>(k)] = rval;
            }
            {
                const float rval = static_cast<float>(ra * 3 + 2);
                for (int k = pi.aud_a; k < pi.aud_b; ++k) mod_idx[static_cast<size_t>(k)] = rval;
            }
            {
                const float rval = static_cast<float>(rv * 3 + 0);
                for (int k = pi.vid_a; k < pi.vid_b; ++k) mod_idx[static_cast<size_t>(k)] = rval;
            }

            std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
            in_slots["inputs"]      = v_patches;
            in_slots["a_patches"]   = a_patches;
            in_slots["text_emb"]    = tref;
            in_slots["t_sin"]       = t_sin;
            in_slots["mod_idx"]     = std::move(mod_idx);
            in_slots["rope_cos"]    = pi.cos_s48;
            in_slots["rope_sin"]    = pi.sin_s48;
            in_slots["cond_range"]  = {0.0f, static_cast<float>(cond_rows)};
            in_slots["v_emb_range"] = {static_cast<float>(cond_rows), static_cast<float>(vid_rows)};
            in_slots["aud_range"]   = {static_cast<float>(pi.aud_a), static_cast<float>(pi.aud_b - pi.aud_a)};
            in_slots["vid_range"]   = {static_cast<float>(pi.vid_a), static_cast<float>(pi.vid_b - pi.vid_a)};
            in_slots["ra_idx"]      = {static_cast<float>(ra)};
            in_slots["rv_idx"]      = {static_cast<float>(rv)};

            if (!dit_be_->execute_subgraph(dit_cir_, 0, dit_n_ops, {}, 0, in_slots, out_slots)) {
                if (out_err) *out_err = "MiniMax-H3 DiT execute_subgraph failed";
                return false;
            }
            auto it_v = out_slots.find("logits");
            auto it_a = out_slots.find("logits_1");
            if (it_v == out_slots.end() || it_a == out_slots.end() ||
                it_v->second.size() != static_cast<size_t>(vid_rows) * 96 ||
                it_a->second.size() != static_cast<size_t>(2 * T_aud) * 32) {
                if (out_err) *out_err = "MiniMax-H3 DiT output slot size mismatch";
                return false;
            }

            branch_v = unpatchify_video_neg_cpu(it_v->second.data(), T_lat, H_lat, W_lat);
            std::vector<float> out_a_raw = unpack_audio_neg_cpu(it_a->second.data(), T_aud);

            // Convert audio velocity to carried domain (ModelSamplingAV)
            if (std::fabs(a_scale - 1.0f) > 1e-6f) {
                branch_a.resize(na);
                const float c1 = 1.0f - a_scale;
                const float c2 = 1.0f + (a_scale - 1.0f) * sig_a;
                for (size_t k = 0; k < na; ++k) branch_a[k] = c1 * audio_in[k] + c2 * out_a_raw[k];
            } else {
                branch_a = std::move(out_a_raw);
            }
            return true;
        };

        std::vector<float> out_v, out_a;
        if (!run_dit_branch(text_ref, pinfo, text_tag_runs, out_v, out_a)) return false;

        if (use_cfg) {
            std::vector<float> out_v_neg, out_a_neg;
            if (!run_dit_branch(neg_text_ref, pinfo_neg, neg_tag_runs, out_v_neg, out_a_neg)) return false;
            const float g = p.cfg_scale - 1.0f;
            for (size_t k = 0; k < nv; ++k) out_v[k] += g * (out_v[k] - out_v_neg[k]);
            for (size_t k = 0; k < na; ++k) out_a[k] += g * (out_a[k] - out_a_neg[k]);
        }

        if (step == 0 && p.out_step0_vel_video && p.out_step0_vel_audio) {
            std::memcpy(p.out_step0_vel_video, out_v.data(), nv * sizeof(float));
            std::memcpy(p.out_step0_vel_audio, out_a.data(), na * sizeof(float));
        }

        // CONST.calculate_denoised: denoised = x - sigma * model_output
        std::vector<float> den_v(nv), den_a(na);
        for (size_t k = 0; k < nv; ++k) den_v[k] = x_v[k] - sig_v * out_v[k];
        for (size_t k = 0; k < na; ++k) den_a[k] = x_a[k] - sig_v * out_a[k];

        if (p.sampler_kind == 1 || sig_next <= 0.0f || !has_old_den) {
            if (sig_next <= 0.0f) {
                x_v = den_v;
                x_a = den_a;
            } else {
                const float ratio = (sig_next - sig_v) / sig_v;
                for (size_t k = 0; k < nv; ++k) x_v[k] = x_v[k] + (x_v[k] - den_v[k]) * ratio;
                for (size_t k = 0; k < na; ++k) x_a[k] = x_a[k] + (x_a[k] - den_a[k]) * ratio;
            }
        } else {
            const double t      = -std::log(static_cast<double>(sig_v));
            const double t_old  = -std::log(static_cast<double>(old_sigma));
            const double t_next = -std::log(static_cast<double>(sig_next));
            const double t_prev = -std::log(static_cast<double>(p.sigmas[step - 1]));
            const double h      = t_next - t;
            const double c2     = (t_prev - t_old) / h;
            const double phi1   = std::expm1(-h) / (-h);
            const double phi2   = (phi1 - 1.0) / (-h);
            const double b2_d   = (std::fabs(c2) > 1e-12) ? (phi2 / c2) : 0.0;
            const double b1_d   = phi1 - b2_d;
            const float  ef     = static_cast<float>(std::exp(-h));
            const float  hb1    = static_cast<float>(h * b1_d);
            const float  hb2    = static_cast<float>(h * b2_d);
            for (size_t k = 0; k < nv; ++k) x_v[k] = ef * x_v[k] + hb1 * den_v[k] + hb2 * old_den_v[k];
            for (size_t k = 0; k < na; ++k) x_a[k] = ef * x_a[k] + hb1 * den_a[k] + hb2 * old_den_a[k];
        }

        old_den_v   = std::move(den_v);
        old_den_a   = std::move(den_a);
        has_old_den = true;
        old_sigma   = sig_next;
        std::fprintf(stderr, "  [llmoo-h3] step %d/%d (sigma=%.4f -> %.4f)\n",
                     step + 1, p.num_steps, sig_v, sig_next);
    }

    std::memcpy(p.video_latent, x_v.data(), nv * sizeof(float));
    if (std::fabs(a_scale - 1.0f) > 1e-6f) {
        const float inv = 1.0f / a_scale;
        for (size_t k = 0; k < na; ++k) p.audio_latent[k] = x_a[k] * inv;
    } else {
        std::memcpy(p.audio_latent, x_a.data(), na * sizeof(float));
    }
    return true;
}

bool MiniMaxH3Pipeline::encode_video_keyframe(const float* rgb_hwc_01, int32_t H, int32_t W,
                                              float* out_latent_24hw, std::string* out_err) {
    if (!vvae_be_ || venc_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "MiniMax-H3 Video VAE not loaded";
        return false;
    }

    // ImageNet normalize: (rgb_01 - mean) / std
    std::vector<float> norm_img(static_cast<size_t>(H) * W * 3);
    for (int i = 0; i < H * W; ++i) {
        for (int c = 0; c < 3; ++c) {
            norm_img[static_cast<size_t>(i) * 3 + c] =
                (rgb_hwc_01[static_cast<size_t>(i) * 3 + c] - kImageNetMean[c]) / kImageNetStd[c];
        }
    }

    auto [y_idx, y_len, y_ov] = split_vae_tiles(H, 256, 64, 16);
    auto [x_idx, x_len, x_ov] = split_vae_tiles(W, 256, 64, 16);
    const int n_ops = static_cast<int>(venc_cir_.ir.ops.size());

    std::vector<VolTHWC> row_strips;
    for (size_t i = 0; i < y_idx.size(); ++i) {
        std::vector<VolTHWC> col_tiles;
        for (size_t j = 0; j < x_idx.size(); ++j) {
            const int th = y_len[i], tw = x_len[j];
            std::vector<float> tile_in(static_cast<size_t>(th) * tw * 3);
            for (int r = 0; r < th; ++r) {
                std::memcpy(tile_in.data() + static_cast<size_t>(r) * tw * 3,
                            norm_img.data() + (static_cast<size_t>(y_idx[i] + r) * W + x_idx[j]) * 3,
                            static_cast<size_t>(tw) * 3 * sizeof(float));
            }
            std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
            in_slots["inputs"]     = std::move(tile_in);
            in_slots["__grid_thw"] = {1.0f, static_cast<float>(th), static_cast<float>(tw)};
            if (!vvae_be_->execute_subgraph(venc_cir_, 0, n_ops, {}, 0, in_slots, out_slots)) {
                if (out_err) *out_err = "MiniMax-H3 Video VAE encoder execute_subgraph failed";
                return false;
            }
            auto it = out_slots.find("logits");
            const int ho = th / 16, wo = tw / 16;
            if (it == out_slots.end() || it->second.size() != static_cast<size_t>(ho) * wo * 48) {
                if (out_err) *out_err = "MiniMax-H3 Video VAE encoder output size mismatch";
                return false;
            }
            col_tiles.push_back(VolTHWC{1, ho, wo, 48, std::move(it->second)});
        }
        std::vector<VolTHWC> blended_cols;
        std::vector<int> trims;
        for (size_t j = 0; j < col_tiles.size(); ++j) {
            VolTHWC cur = (j > 0) ? blend_w(col_tiles[j - 1], col_tiles[j], x_ov[j - 1] / 16) : col_tiles[j];
            trims.push_back((j + 1 < col_tiles.size()) ? (x_ov[j] / 16) : 0);
            blended_cols.push_back(std::move(cur));
        }
        row_strips.push_back(concat_w(blended_cols, trims));
    }

    std::vector<VolTHWC> blended_rows;
    std::vector<int> vtrims;
    for (size_t i = 0; i < row_strips.size(); ++i) {
        VolTHWC cur = (i > 0) ? blend_h(row_strips[i - 1], row_strips[i], y_ov[i - 1] / 16) : row_strips[i];
        vtrims.push_back((i + 1 < row_strips.size()) ? (y_ov[i] / 16) : 0);
        blended_rows.push_back(std::move(cur));
    }
    const VolTHWC moments = concat_h(blended_rows, vtrims);

    // Slice first 24 channels (mean), normalize by (mean - latents_mean) / latents_std -> [24, H/16, W/16]
    const int Ho = H / 16, Wo = W / 16;
    for (int c = 0; c < 24; ++c) {
        const float mu  = kVaeLatentsMean[c];
        const float inv = 1.0f / kVaeLatentsStd[c];
        for (int ih = 0; ih < Ho; ++ih) {
            for (int iw = 0; iw < Wo; ++iw) {
                const float v = moments.ptr(0, ih, iw)[c];
                out_latent_24hw[(static_cast<size_t>(c) * Ho + ih) * Wo + iw] = (v - mu) * inv;
            }
        }
    }
    return true;
}

bool MiniMaxH3Pipeline::decode_video_vae(const float* latent_24thw, int32_t T, int32_t H_lat, int32_t W_lat,
                                         float* out_rgb_fhwc, int32_t* out_num_frames, std::string* out_err) {
    if (!vvae_be_ || vdec_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "MiniMax-H3 Video VAE not loaded";
        return false;
    }

    // Un-normalize latent [24, T, H_lat, W_lat] -> [T, H_lat, W_lat, 24]
    constexpr int vae_ratio_t       = 4;
    constexpr int clip_length       = 17;
    constexpr int token_drop        = 3;
    constexpr int frame_pre_padding = 3;
    constexpr int tokens_chunk_size = 5;
    constexpr int token_overlap     = 2;
    constexpr int frame_overlap     = 5;
    constexpr int chunk_dec         = tokens_chunk_size * vae_ratio_t; // 20

    int pseudo_total = T + token_drop;
    int pad_tokens = (tokens_chunk_size - (pseudo_total % tokens_chunk_size)) % tokens_chunk_size;
    pseudo_total += pad_tokens;
    int num_chunks = pseudo_total / tokens_chunk_size - 1;
    if (num_chunks < 1) { pad_tokens += tokens_chunk_size; ++num_chunks; }

    const int z_len = T + pad_tokens;
    VolTHWC z_vol{z_len, H_lat, W_lat, 24, std::vector<float>(static_cast<size_t>(z_len) * H_lat * W_lat * 24)};
    for (int t = 0; t < z_len; ++t) {
        const int src_t = std::min(t, T - 1);
        for (int ih = 0; ih < H_lat; ++ih) {
            for (int iw = 0; iw < W_lat; ++iw) {
                float* dst = z_vol.ptr(t, ih, iw);
                for (int c = 0; c < 24; ++c) {
                    const float zv = latent_24thw[((static_cast<size_t>(c) * T + src_t) * H_lat + ih) * W_lat + iw];
                    dst[c] = zv * kVaeLatentsStd[c] + kVaeLatentsMean[c];
                }
            }
        }
    }

    int total_frames = 0, final_ov = 0;
    for (int i = 0; i < num_chunks; ++i) {
        int ts = i * tokens_chunk_size;
        int te = ts + tokens_chunk_size + token_overlap;
        int cl = std::max(0, std::min(te, z_len) - std::min(ts, z_len));
        int cf = cl * vae_ratio_t;
        for (int j = 0; j < 2; ++j) {
            int fs = j * chunk_dec;
            int fe = std::min(fs + chunk_dec, cf);
            int nf = std::max(0, fe - fs - frame_pre_padding);
            if (j == 0) total_frames += nf;
            else final_ov = nf;
        }
    }
    int pad_f = 0;
    const int z_orig = z_len - pad_tokens;
    for (int k = 0; k < pad_tokens; ++k) {
        pad_f += (((z_orig + k) % tokens_chunk_size) == 0) ? (clip_length % vae_ratio_t) : vae_ratio_t;
    }
    const int expected_F = total_frames + final_ov - pad_f;
    const int H_px = H_lat * 16, W_px = W_lat * 16;
    const size_t frame_elems = static_cast<size_t>(H_px) * W_px * 3;

    const int n_ops = static_cast<int>(vdec_cir_.ir.ops.size());
    float inv_f[8];
    for (int k = 0; k < 8; ++k) inv_f[k] = static_cast<float>(std::pow(100.0, -static_cast<double>(k) / 8.0));
    constexpr float kTwoPi = 6.2831853071795864769f;

    auto decode_vit3d_tile = [&](int ts, int te, int zi, int zl, int xj, int xl, VolTHWC& out_tile) -> bool {
        const int t_sub = te - ts;
        const int num_patches = t_sub * zl * xl;
        const int S = num_patches + 5;
        std::vector<float> z_tok(static_cast<size_t>(num_patches) * 24);
        int p = 0;
        for (int it = 0; it < t_sub; ++it) {
            for (int ih = 0; ih < zl; ++ih) {
                for (int iw = 0; iw < xl; ++iw) {
                    std::memcpy(z_tok.data() + static_cast<size_t>(p++) * 24,
                                z_vol.ptr(ts + it, zi + ih, xj + iw), 24 * sizeof(float));
                }
            }
        }
        std::vector<float> rcos(static_cast<size_t>(S) * 24, 1.0f);
        std::vector<float> rsin(static_cast<size_t>(S) * 24, 0.0f);
        int idx = 0;
        for (int it = 0; it < t_sub; ++it) {
            const float ct = 2.0f * ((static_cast<float>(it) + 0.5f) / static_cast<float>(t_sub)) - 1.0f;
            for (int ih = 0; ih < zl; ++ih) {
                const float ch = 2.0f * ((static_cast<float>(ih) + 0.5f) / static_cast<float>(zl)) - 1.0f;
                for (int iw = 0; iw < xl; ++iw) {
                    const float cw = 2.0f * ((static_cast<float>(iw) + 0.5f) / static_cast<float>(xl)) - 1.0f;
                    const float coords[3] = {ct, ch, cw};
                    for (int ax = 0; ax < 3; ++ax) {
                        for (int k = 0; k < 8; ++k) {
                            const float ang = kTwoPi * coords[ax] * inv_f[k];
                            rcos[static_cast<size_t>(idx) * 24 + ax * 8 + k] = std::cos(ang);
                            rsin[static_cast<size_t>(idx) * 24 + ax * 8 + k] = std::sin(ang);
                        }
                    }
                    ++idx;
                }
            }
        }

        std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
        in_slots["inputs"]      = std::move(z_tok);
        in_slots["rope_cos"]    = std::move(rcos);
        in_slots["rope_sin"]    = std::move(rsin);
        in_slots["patch_range"] = {0.0f, static_cast<float>(num_patches)};
        in_slots["__grid_thw"]  = {static_cast<float>(t_sub), static_cast<float>(zl), static_cast<float>(xl)};
        if (!vvae_be_->execute_subgraph(vdec_cir_, 0, n_ops, {}, 0, in_slots, out_slots)) {
            if (out_err) *out_err = "MiniMax-H3 ViT3D Video VAE execute_subgraph failed";
            return false;
        }
        auto it = out_slots.find("logits");
        const int F_out = t_sub * 4, H_out = zl * 16, W_out = xl * 16;
        if (it == out_slots.end() || it->second.size() != static_cast<size_t>(F_out) * H_out * W_out * 3) {
            if (out_err) *out_err = "MiniMax-H3 ViT3D Video VAE output size mismatch";
            return false;
        }
        out_tile = VolTHWC{F_out, H_out, W_out, 3, std::move(it->second)};
        return true;
    };

    auto [y_idx, y_len, y_ov] = split_vae_tiles(H_px, 256, 64, 16);
    auto [x_idx, x_len, x_ov] = split_vae_tiles(W_px, 256, 64, 16);

    int write_pos = 0;
    auto write_part = [&](const VolTHWC& part) {
        const int copy_f = std::min(part.T, std::max(0, expected_F - write_pos));
        if (copy_f <= 0) return;
        for (int f = 0; f < copy_f; ++f) {
            const float* src = part.data.data() + static_cast<size_t>(f) * frame_elems;
            float* dst = out_rgb_fhwc + static_cast<size_t>(write_pos + f) * frame_elems;
            for (size_t px = 0; px < static_cast<size_t>(H_px) * W_px; ++px) {
                for (int c = 0; c < 3; ++c) {
                    dst[px * 3 + c] = std::clamp(src[px * 3 + c] * kImageNetStd[c] + kImageNetMean[c], 0.0f, 1.0f);
                }
            }
        }
        write_pos += copy_f;
    };

    VolTHWC dec_overlap{};
    bool has_dec_overlap = false;
    for (int i = 0; i < num_chunks; ++i) {
        const int ts = i * tokens_chunk_size;
        const int te = std::min(z_len, ts + tokens_chunk_size + token_overlap);

        std::vector<VolTHWC> row_strips;
        for (size_t yi = 0; yi < y_idx.size(); ++yi) {
            const int zi = y_idx[yi] / 16, zl = y_len[yi] / 16;
            std::vector<VolTHWC> col_tiles;
            for (size_t xi = 0; xi < x_idx.size(); ++xi) {
                const int xj = x_idx[xi] / 16, xl = x_len[xi] / 16;
                VolTHWC tile;
                if (!decode_vit3d_tile(ts, te, zi, zl, xj, xl, tile)) return false;
                col_tiles.push_back(std::move(tile));
            }
            std::vector<VolTHWC> blended_cols;
            std::vector<int> trims;
            for (size_t xi = 0; xi < col_tiles.size(); ++xi) {
                VolTHWC cur = (xi > 0) ? blend_w(col_tiles[xi - 1], col_tiles[xi], x_ov[xi - 1]) : col_tiles[xi];
                trims.push_back((xi + 1 < col_tiles.size()) ? x_ov[xi] : 0);
                blended_cols.push_back(std::move(cur));
            }
            row_strips.push_back(concat_w(blended_cols, trims));
        }
        std::vector<VolTHWC> blended_rows;
        std::vector<int> vtrims;
        for (size_t yi = 0; yi < row_strips.size(); ++yi) {
            VolTHWC cur = (yi > 0) ? blend_h(row_strips[yi - 1], row_strips[yi], y_ov[yi - 1]) : row_strips[yi];
            vtrims.push_back((yi + 1 < row_strips.size()) ? y_ov[yi] : 0);
            blended_rows.push_back(std::move(cur));
        }
        const VolTHWC clip_dec = concat_h(blended_rows, vtrims);
        const int F_c = clip_dec.T;

        for (int j = 0; j < 2; ++j) {
            const int fs = j * chunk_dec;
            const int fe = std::min(fs + chunk_dec, F_c);
            if (fe <= fs + frame_pre_padding) continue;
            const int f_beg = fs + frame_pre_padding;
            const int f_cnt = fe - f_beg;
            VolTHWC chk{f_cnt, H_px, W_px, 3,
                        std::vector<float>(clip_dec.data.begin() + static_cast<ptrdiff_t>(f_beg * frame_elems),
                                           clip_dec.data.begin() + static_cast<ptrdiff_t>(fe * frame_elems))};
            if (j == 0) {
                if (has_dec_overlap) {
                    chk = blend_t(dec_overlap, chk, frame_overlap);
                    has_dec_overlap = false;
                }
                write_part(chk);
            } else {
                dec_overlap = std::move(chk);
                has_dec_overlap = true;
            }
        }
        if (i == num_chunks - 1 && has_dec_overlap) {
            write_part(dec_overlap);
            has_dec_overlap = false;
        }
    }

    if (out_num_frames) *out_num_frames = write_pos;
    return true;
}

bool MiniMaxH3Pipeline::decode_audio_vae(const float* latent_32_2_t, int32_t T_aud,
                                         float* out_wave_2l, std::string* out_err) {
    if (!avae_be_ || avae_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "MiniMax-H3 Audio VAE not loaded";
        return false;
    }

    const size_t expected = static_cast<size_t>(T_aud) * 800;
    const int n_ops = static_cast<int>(avae_cir_.ir.ops.size());

    // Execute once per stereo channel (left=0, right=1) so 1D convs never bleed across stereo channels!
    for (int ch = 0; ch < 2; ++ch) {
        std::vector<float> z_lc(static_cast<size_t>(T_aud) * 32);
        for (int t = 0; t < T_aud; ++t) {
            float* dst = z_lc.data() + static_cast<size_t>(t) * 32;
            for (int c = 0; c < 32; ++c) {
                dst[c] = latent_32_2_t[(static_cast<size_t>(c) * 2 + ch) * T_aud + t];
            }
        }
        std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
        in_slots["inputs"] = std::move(z_lc);
        if (!avae_be_->execute_subgraph(avae_cir_, 0, n_ops, {}, 0, in_slots, out_slots)) {
            if (out_err) *out_err = "MiniMax-H3 Audio VAE execute_subgraph failed";
            return false;
        }
        auto it = out_slots.find("logits");
        if (it == out_slots.end() || it->second.empty()) {
            if (out_err) *out_err = "MiniMax-H3 Audio VAE produced empty output";
            return false;
        }
        const size_t copy_n = std::min(expected, it->second.size());
        float* dst = out_wave_2l + static_cast<size_t>(ch) * expected;
        std::memcpy(dst, it->second.data(), copy_n * sizeof(float));
        if (copy_n < expected) std::memset(dst + copy_n, 0, (expected - copy_n) * sizeof(float));
    }
    return true;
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

        std::vector<float> kf_lat;
        if (!cfg.keyframe_latent_f32.empty() && std::filesystem::exists(cfg.keyframe_latent_f32)) {
            if (!read_f32_file(cfg.keyframe_latent_f32, kf_lat, out_err)) return false;
        } else if (cfg.chain_from_prev_tail && !carry_kf_latent.empty() && carry_kf_h == H_lat && carry_kf_w == W_lat) {
            kf_lat = carry_kf_latent;
        }

        std::vector<float> sigmas = cfg.sigmas.empty()
            ? compute_simple_sigmas(cfg.steps, cfg.sigma_shift_video)
            : cfg.sigmas;

        {
            const auto t0 = std::chrono::steady_clock::now();
            if (!load_dit(paths_.dit_path, paths_.lora_path, paths_.lora_strength, out_err)) return false;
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
            MiniMaxH3SampleParams sp{};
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

            if (!dit_sample_loop(sp, out_err)) return false;
            tm.dit_sample_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        unload_dit();

        if (!cfg.out_dir.empty() && cfg.dump_latents) {
            write_f32_file(cfg.out_dir + "/llmoo_cond_refined.f32", cond_ref_dump);
            write_f32_file(cfg.out_dir + "/llmoo_step0_vel_video.f32", step0_v_dump);
            write_f32_file(cfg.out_dir + "/llmoo_step0_vel_audio.f32", step0_a_dump);
            write_f32_file(cfg.out_dir + "/llmoo_denoised_video_latent.f32", v_lat);
            write_f32_file(cfg.out_dir + "/llmoo_denoised_audio_latent.f32", a_lat);
        }

        std::vector<float> rgb_fhwc(static_cast<size_t>(F_aligned + 16) * H * W * 3, 0.0f);
        int32_t out_F = F_aligned;
        if (!paths_.video_vae_path.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!load_video_vae(paths_.video_vae_path, out_err)) return false;
            if (!decode_video_vae(v_lat.data(), T_lat, H_lat, W_lat, rgb_fhwc.data(), &out_F, out_err)) return false;
            rgb_fhwc.resize(static_cast<size_t>(out_F) * H * W * 3);
            tm.video_vae_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            if (ci + 1 < clips.size() && clips[ci + 1].chain_from_prev_tail &&
                clips[ci + 1].keyframe_latent_f32.empty() && out_F > 0) {
                const auto tk0 = std::chrono::steady_clock::now();
                carry_kf_latent.resize(static_cast<size_t>(24) * H_lat * W_lat);
                const float* tail_rgb = rgb_fhwc.data() + static_cast<size_t>(out_F - 1) * H * W * 3;
                if (!encode_video_keyframe(tail_rgb, H, W, carry_kf_latent.data(), out_err)) return false;
                carry_kf_h = H_lat;
                carry_kf_w = W_lat;
                tm.keyframe_encode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tk0).count();
                if (!cfg.out_dir.empty() && cfg.dump_latents) {
                    write_f32_file(cfg.out_dir + "/llmoo_tail_keyframe_latent.f32", carry_kf_latent);
                }
            }
            unload_video_vae();
        }

        const size_t n_audio_samples = static_cast<size_t>(T_aud) * 800;
        std::vector<float> audio_2l(2 * n_audio_samples, 0.0f);
        std::string wav_path;
        if (!paths_.audio_vae_path.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!load_audio_vae(paths_.audio_vae_path, out_err)) return false;
            if (!decode_audio_vae(a_lat.data(), T_aud, audio_2l.data(), out_err)) return false;
            unload_audio_vae();
            tm.audio_vae_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!cfg.out_dir.empty()) {
                wav_path = cfg.out_dir + "/llmoo_audio.wav";
                write_wav_pcm16(audio_2l.data(), n_audio_samples, 32000, wav_path, out_err);
            }
        }

        if (!cfg.out_dir.empty() && !rgb_fhwc.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!write_rgb_wav_mp4(rgb_fhwc.data(), out_F, H, W, cfg.fps, wav_path, cfg.out_dir + "/llmoo.mp4", out_err)) {
                return false;
            }
            tm.encode_mp4_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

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
                const size_t fade = std::min({static_cast<size_t>(1280), stitched_a0.size(), cur_len});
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
                     "  -> DONE %s in %.2fs [load=%.2fs dit=%.2fs vvae=%.2fs avae=%.2fs kf=%.2fs enc=%.2fs]\n",
                     cfg.clip_name.c_str(), tm.total_sec, tm.dit_load_sec, tm.dit_sample_sec,
                     tm.video_vae_decode_sec, tm.audio_vae_decode_sec, tm.keyframe_encode_sec,
                     tm.encode_mp4_sec);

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

std::string MiniMaxH3Pipeline::format_context_ir_prompt(const std::string& raw_prompt) {
    if (raw_prompt.find("integrated_multimodal_description:") != std::string::npos) {
        return raw_prompt;
    }
    return "integrated_multimodal_description: [Shot 1] " + raw_prompt +
           "\noverall_soundscape: Realistic ambient environmental sound matching the scene."
           "\nnon_diegetic_music: Subtle atmospheric cinematic score.";
}

bool MiniMaxH3Pipeline::encode_prompt_pair(const std::string&  pos_prompt,
                                           const std::string&  neg_prompt,
                                           bool                want_neg,
                                           std::vector<float>& out_pos_cond,
                                           int32_t&            out_pos_l_txt,
                                           std::vector<float>& out_neg_cond,
                                           int32_t&            out_neg_l_txt,
                                           std::string*        out_err) {
    if (paths_.text_encoder_path.empty()) {
        if (out_err) *out_err = "MiniMax-H3 text_encoder_path is empty";
        return false;
    }

    auto find_cached = [&](const std::string& key, std::vector<float>& dst, int32_t& dst_l) -> bool {
        for (const auto& e : prompt_cache_) {
            if (e.prompt == key && !e.cond_raw.empty() && e.l_txt > 0) {
                dst   = e.cond_raw;
                dst_l = e.l_txt;
                return true;
            }
        }
        return false;
    };
    auto put_cached = [&](const std::string& key, const std::vector<float>& data, int32_t l_tok) {
        for (auto& e : prompt_cache_) {
            if (e.prompt == key) {
                e.cond_raw = data;
                e.l_txt    = l_tok;
                return;
            }
        }
        if (prompt_cache_.size() >= 8u) {
            prompt_cache_.erase(prompt_cache_.begin());
        }
        prompt_cache_.push_back(H3PromptCacheEntry{key, data, l_tok});
    };

    const bool hit_pos = find_cached(pos_prompt, out_pos_cond, out_pos_l_txt);
    const bool hit_neg = !want_neg || find_cached(neg_prompt, out_neg_cond, out_neg_l_txt);
    if (hit_pos && hit_neg) {
        return true;
    }

    // Free heavy modules before loading 51.5 GB Qwen3-VL-32B text encoder ONCE for all cache-missed prompts
    unload_dit();
    unload_video_vae();
    unload_audio_vae();

    ByteBpeTokenizer tok;
    const auto te_dir = std::filesystem::path(paths_.text_encoder_path).parent_path();
    bool tok_ok = tok.load_hf_tokenizer_json(te_dir.string());
    if (!tok_ok) tok_ok = tok.load_hf_vocab_merges(te_dir.string());
    if (!tok_ok) {
        if (out_err) *out_err = "Failed to load Qwen3-VL tokenizer from " + te_dir.string();
        return false;
    }

    auto te_be = preferred_backend_.empty() ? create_backend() : create_backend(preferred_backend_);
    if (!te_be) {
        if (out_err) *out_err = "Failed to create backend for MiniMax-H3 Text Encoder";
        return false;
    }

    ModelConfig te_cfg;
    VocabData vocab;
    TensorShapeMap te_shapes;
    std::fprintf(stderr, "[llmoo-h3] Loading Qwen3-VL-32B Text Encoder (%s)...\n", paths_.text_encoder_path.c_str());
    if (!te_be->load_gguf(paths_.text_encoder_path.c_str(), /*max_ctx=*/0, te_cfg, vocab, te_shapes)) {
        if (out_err) *out_err = "Failed to load MiniMax-H3 Text Encoder: " + paths_.text_encoder_path;
        return false;
    }
    te_cfg.arch = "minimax_h3_text_encoder";
    te_cfg.set("arch", "minimax_h3_text_encoder");
    te_cfg.set("n_embd", 5120);
    te_cfg.set("n_layer", 50);
    te_cfg.set("n_head", 64);
    te_cfg.set("n_head_kv", 8);
    te_cfg.set("head_dim", 128);
    te_cfg.set("n_ff", 25600);
    te_cfg.set("n_vocab", 151936);
    ModelIR ir;
    if (!ArchRegistry::instance().build("minimax_h3_text_encoder", te_cfg, te_shapes, ir)) {
        if (out_err) *out_err = "Failed to build arch/minimax_h3_text_encoder.oom IR";
        return false;
    }
    CompiledIR cir;
    std::string cerr;
    if (!compile_ir(ir, te_cfg, te_shapes, te_be->capabilities(), cir, &cerr)) {
        if (out_err) *out_err = "compile_ir(minimax_h3_text_encoder) failed: " + cerr;
        return false;
    }
    cir.prefill_last_token_slice_op = -1;
    if (!te_be->init_caches(cir)) {
        if (out_err) *out_err = "init_caches(minimax_h3_text_encoder) failed";
        return false;
    }

    auto run_te_single = [&](const std::string& text, std::vector<float>& dst, int32_t& dst_l) -> bool {
        // MiniMax-H3 uses raw prompt text with NO BOS/EOS special tokens
        std::vector<int32_t> ids = tok.encode(String(text), /*allow_bos=*/false);
        if (ids.empty()) ids.push_back(151643);
        if (ids.size() > 2048u) ids.resize(2048u);
        const int32_t l_tok = static_cast<int32_t>(ids.size());

        std::unordered_map<std::string, std::vector<float>> out_slots;
        if (!te_be->execute_subgraph(cir, 0, static_cast<int>(cir.ir.ops.size()), ids, /*n_past=*/0, {}, out_slots)) {
            if (out_err) *out_err = "MiniMax-H3 Text Encoder execute_subgraph failed";
            return false;
        }
        auto it = out_slots.find("logits");
        if (it == out_slots.end() || it->second.size() != static_cast<size_t>(l_tok) * 5120u) {
            if (out_err) *out_err = "MiniMax-H3 Text Encoder output size mismatch";
            return false;
        }
        dst   = std::move(it->second);
        dst_l = l_tok;
        put_cached(text, dst, dst_l);
        return true;
    };

    if (!hit_pos) {
        if (!run_te_single(pos_prompt, out_pos_cond, out_pos_l_txt)) return false;
    }
    if (want_neg && !hit_neg) {
        if (neg_prompt == pos_prompt) {
            out_neg_cond  = out_pos_cond;
            out_neg_l_txt = out_pos_l_txt;
        } else {
            if (!run_te_single(neg_prompt, out_neg_cond, out_neg_l_txt)) return false;
        }
    }
    return true;
}

bool MiniMaxH3Pipeline::encode_prompt(const std::string&  prompt,
                                      std::vector<float>& out_cond_raw,
                                      int32_t&            out_l_txt,
                                      std::string*        out_err) {
    std::vector<float> dummy_neg;
    int32_t dummy_neg_l = 0;
    return encode_prompt_pair(prompt, "", /*want_neg=*/false,
                              out_cond_raw, out_l_txt, dummy_neg, dummy_neg_l, out_err);
}

bool MiniMaxH3Pipeline::generate_interactive_clip(const std::string&        prompt,
                                                  int                       width,
                                                  int                       height,
                                                  int                       num_frames,
                                                  int                       fps,
                                                  int                       steps,
                                                  uint64_t                  seed,
                                                  const std::vector<float>* incoming_keyframe_latent,
                                                  const std::string&        out_mp4_path,
                                                  MiniMaxH3ClipOutput&      out,
                                                  std::vector<float>&       out_tail_keyframe_latent,
                                                  std::string*              out_err,
                                                  const std::string&        negative_prompt,
                                                  float                     cfg_scale) {
    if (!is_ready()) {
        if (out_err) *out_err = "MiniMaxH3Pipeline not initialized";
        return false;
    }
    const auto t_all0 = std::chrono::steady_clock::now();
    out = MiniMaxH3ClipOutput{};
    out_tail_keyframe_latent.clear();

    const int W         = std::max(64, (width / 32) * 32);
    const int H         = std::max(64, (height / 32) * 32);
    const int F_aligned = align_frame_count(num_frames);
    const int T_lat     = video_latent_t(F_aligned);
    const int H_lat     = H / 16;
    const int W_lat     = W / 16;
    const int T_aud     = audio_latent_t(F_aligned, fps);
    const int eff_steps = std::clamp(steps, 1, 50);

    const std::string formatted = format_context_ir_prompt(prompt);
    const bool want_cfg = (cfg_scale > 1.0001f);
    const std::string neg_formatted =
        negative_prompt.empty() ? std::string() : ("integrated_multimodal_description: [Shot 1] " + negative_prompt);
    std::vector<float> cond_raw, neg_cond_raw;
    int32_t l_txt = 0, neg_l_txt = 0;
    if (!encode_prompt_pair(formatted, neg_formatted, want_cfg,
                            cond_raw, l_txt, neg_cond_raw, neg_l_txt, out_err)) {
        return false;
    }

    std::vector<float> v_lat(static_cast<size_t>(24) * T_lat * H_lat * W_lat, 0.0f);
    std::vector<float> a_lat(static_cast<size_t>(32) * 2 * T_aud, 0.0f);
    {
        std::mt19937_64 rng_v(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : v_lat) v = nd(rng_v);
        std::mt19937_64 rng_a(seed ^ 0xA0D10ULL);
        for (float& v : a_lat) v = nd(rng_a);
    }

    const std::vector<float> sigmas = compute_simple_sigmas(eff_steps, 12.0f);
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (!load_dit(paths_.dit_path, paths_.lora_path, paths_.lora_strength, out_err)) return false;
        out.timings.dit_load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        MiniMaxH3SampleParams sp{};
        sp.cond_raw              = cond_raw.data();
        sp.token_tags            = nullptr;
        sp.l_txt                 = l_txt;
        sp.text_dim              = 5120;
        if (want_cfg && !neg_cond_raw.empty() && neg_l_txt > 0) {
            sp.neg_cond_raw = neg_cond_raw.data();
            sp.neg_l_txt    = neg_l_txt;
            sp.cfg_scale    = cfg_scale;
        }
        sp.keyframe_latent       = (incoming_keyframe_latent &&
                                    incoming_keyframe_latent->size() == static_cast<size_t>(24) * H_lat * W_lat)
                                       ? incoming_keyframe_latent->data()
                                       : nullptr;
        sp.keyframe_frame_idx    = 0;
        sp.visual_cond_noise_aug = 0.999f;
        sp.video_latent          = v_lat.data();
        sp.audio_latent          = a_lat.data();
        sp.lat_t                 = T_lat;
        sp.lat_h                 = H_lat;
        sp.lat_w                 = W_lat;
        sp.aud_t                 = T_aud;
        sp.sigmas                = sigmas.data();
        sp.num_steps             = eff_steps;
        sp.sampler_kind          = 0; // res_multistep
        sp.sigma_shift_video     = 12.0f;
        sp.sigma_shift_audio     = 3.0f;
        sp.audio_scale           = 4.0f;
        sp.seed                  = seed;
        if (!dit_sample_loop(sp, out_err)) {
            unload_dit();
            return false;
        }
        out.timings.dit_sample_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    unload_dit();

    out.denoised_video_latent = v_lat;
    out.denoised_audio_latent = a_lat;

    int32_t out_F = F_aligned;
    out.rgb_fhwc.assign(static_cast<size_t>(F_aligned + 16) * H * W * 3, 0.0f);
    if (!paths_.video_vae_path.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!load_video_vae(paths_.video_vae_path, out_err)) return false;
        if (!decode_video_vae(v_lat.data(), T_lat, H_lat, W_lat, out.rgb_fhwc.data(), &out_F, out_err)) {
            unload_video_vae();
            return false;
        }
        out.rgb_fhwc.resize(static_cast<size_t>(out_F) * H * W * 3);
        out.timings.video_vae_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        if (out_F > 0) {
            const auto tk0 = std::chrono::steady_clock::now();
            out_tail_keyframe_latent.resize(static_cast<size_t>(24) * H_lat * W_lat);
            const float* tail_rgb = out.rgb_fhwc.data() + static_cast<size_t>(out_F - 1) * H * W * 3;
            if (!encode_video_keyframe(tail_rgb, H, W, out_tail_keyframe_latent.data(), out_err)) {
                out_tail_keyframe_latent.clear();
            }
            out.timings.keyframe_encode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tk0).count();
        }
        unload_video_vae();
    }
    out.out_frames = out_F;
    out.out_h      = H;
    out.out_w      = W;

    const size_t n_audio_samples = static_cast<size_t>(T_aud) * 800;
    std::string tmp_wav;
    if (!paths_.audio_vae_path.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        out.audio_2l.assign(2 * n_audio_samples, 0.0f);
        if (load_audio_vae(paths_.audio_vae_path, out_err)) {
            if (decode_audio_vae(a_lat.data(), T_aud, out.audio_2l.data(), out_err)) {
                tmp_wav = out_mp4_path + ".wav";
                (void)write_wav_pcm16(out.audio_2l.data(), n_audio_samples, 32000, tmp_wav, nullptr);
            }
            unload_audio_vae();
        }
        out.timings.audio_vae_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    if (!out_mp4_path.empty() && !out.rgb_fhwc.empty() && out_F > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!write_rgb_wav_mp4(out.rgb_fhwc.data(), out_F, H, W, fps, tmp_wav, out_mp4_path, out_err)) {
            if (!tmp_wav.empty()) { std::error_code ec; std::filesystem::remove(tmp_wav, ec); }
            return false;
        }
        if (!tmp_wav.empty()) { std::error_code ec; std::filesystem::remove(tmp_wav, ec); }
        out.timings.encode_mp4_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    out.timings.total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
    return true;
}

} // namespace llmoo
