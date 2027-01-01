#include "llmoo/model/minimax_h3_ops_abi.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace {

void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

// ============================================================================
// Constants matching ComfyUI MiniMax-H3 reference 1:1
// ============================================================================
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

// ============================================================================
// Core MLX Helper Primitives
// ============================================================================
struct MlxLin {
    mx::array wt = mx::zeros({1, 1}, mx::bfloat16); // [in, out]
    std::optional<mx::array> b;
    bool present = false;

    mx::array operator()(const mx::array& x) const {
        if (b.has_value()) return mx::addmm(*b, x, wt);
        return mx::matmul(x, wt);
    }
};

mx::array silu_mx(const mx::array& x) {
    return mx::multiply(x, mx::sigmoid(x));
}

// Exact ComfyUI _swiglu_eager: gate, up = x.chunk(2, dim=-1); return silu(gate) * up
mx::array swiglu_mx(const mx::array& x) {
    auto parts = mx::split(x, 2, -1);
    return mx::multiply(silu_mx(parts[0]), parts[1]);
}

mx::array get_req(const std::unordered_map<std::string, mx::array>& m, const std::string& k) {
    auto it = m.find(k);
    if (it != m.end()) return it->second;
    it = m.find("model.diffusion_model." + k);
    if (it != m.end()) return it->second;
    throw std::runtime_error("Missing tensor in safetensors: " + k);
}

bool has_key(const std::unordered_map<std::string, mx::array>& m, const std::string& k) {
    return m.count(k) > 0 || m.count("model.diffusion_model." + k) > 0;
}

// Merge ComfyUI LoRA delta into base weight W [out, in] in FP32, then cast back to target dtype!
mx::array maybe_merge_lora(const mx::array& w_oi,
                           const std::string& base_key,
                           const std::unordered_map<std::string, mx::array>* lora_map,
                           float lora_strength,
                           mx::Dtype target_dtype) {
    if (!lora_map || std::fabs(lora_strength) < 1e-9f) {
        return mx::astype(w_oi, target_dtype);
    }
    const std::string pfx = "diffusion_model." + base_key;
    auto itA = lora_map->find(pfx + ".lora_A.weight");
    auto itB = lora_map->find(pfx + ".lora_B.weight");
    if (itA == lora_map->end() || itB == lora_map->end()) {
        return mx::astype(w_oi, target_dtype);
    }
    const mx::array& A = itA->second; // [rank, in]
    const mx::array& B = itB->second; // [out, rank]
    const float rank = static_cast<float>(A.shape(0));
    float alpha = rank;
    auto itAlp = lora_map->find(pfx + ".alpha");
    if (itAlp != lora_map->end()) {
        mx::array a_f32 = mx::astype(itAlp->second, mx::float32);
        mx::eval(a_f32);
        alpha = a_f32.item<float>();
    }
    const float scale = lora_strength * (alpha / std::max(1.0f, rank));
    mx::array delta = mx::multiply(mx::array(scale, mx::float32),
                                   mx::matmul(mx::astype(B, mx::float32), mx::astype(A, mx::float32)));
    mx::array merged = mx::astype(mx::add(mx::astype(w_oi, mx::float32), delta), target_dtype);
    return merged;
}

MlxLin load_lin(const std::unordered_map<std::string, mx::array>& m,
                const std::string& pfx,
                mx::Dtype dt = mx::bfloat16,
                const std::unordered_map<std::string, mx::array>* lora_map = nullptr,
                float lora_strength = 0.0f) {
    MlxLin l;
    mx::array w = maybe_merge_lora(get_req(m, pfx + ".weight"), pfx, lora_map, lora_strength, dt);
    l.wt = mx::transpose(w);
    if (has_key(m, pfx + ".bias")) {
        l.b = mx::astype(get_req(m, pfx + ".bias"), dt);
    }
    l.present = true;
    return l;
}

// ============================================================================
// MiniMax-H3 33B Packed Omni-DiT Structures
// ============================================================================
struct H3Attn {
    MlxLin    qkv_proj; // [5376, 21504] (3 * 56 * 128)
    MlxLin    out_proj; // [7168, 5376]
    mx::array q_norm = mx::zeros({128}, mx::bfloat16);
    mx::array k_norm = mx::zeros({128}, mx::bfloat16);
    int       heads = 56;
    int       hd    = 128;
};

struct H3Mlp {
    MlxLin fc1; // [5376, 28672]
    MlxLin fc2; // [14336, 5376]
};

struct H3RefinerBlock {
    mx::array norm1 = mx::zeros({5376}, mx::bfloat16);
    mx::array norm2 = mx::zeros({5376}, mx::bfloat16);
    H3Attn    attn;
    H3Mlp     mlp;
};

struct H3DiTBlock {
    mx::array norm1 = mx::zeros({5376}, mx::bfloat16);
    mx::array norm2 = mx::zeros({5376}, mx::bfloat16);
    H3Attn    attn;
    H3Mlp     mlp;
    MlxLin    adaln; // [2688, 96768] (6 * 3 * 5376)
};

// ============================================================================
// MiniMax-H3 Video VAE Structures (ViT3D Decoder + Single-Frame EncoderFCN3D)
// ============================================================================
struct VaeVitBlock {
    mx::array norm1  = mx::zeros({2048}, mx::float16);
    mx::array norm2  = mx::zeros({2048}, mx::float16);
    mx::array scale1 = mx::zeros({2048}, mx::float16);
    mx::array scale2 = mx::zeros({2048}, mx::float16);
    MlxLin    to_qkv, to_out, w1, w2;
};

struct EncConv2d {
    mx::array w = mx::zeros({1, 1, 1, 1}, mx::float32); // [C_out, kH, kW, C_in] (t = -1 slice of 3D conv!)
    mx::array b = mx::zeros({1}, mx::float32);
    int       stride = 1;
    bool      present = false;
};

struct EncResBlock {
    mx::array n1w = mx::zeros({1}, mx::float32), n1b = mx::zeros({1}, mx::float32);
    mx::array n2w = mx::zeros({1}, mx::float32), n2b = mx::zeros({1}, mx::float32);
    EncConv2d conv1, conv2, shortcut;
};

struct EncLevel {
    std::vector<EncResBlock> blocks;
    EncConv2d downsample;
    int       space_stride = 1;
};

// ============================================================================
// MiniMax-H3 Audio VAE (BigVGAN 32kHz Stereo Decoder) Structures
// ============================================================================
struct AudConv1d {
    mx::array w = mx::zeros({1, 1, 1}, mx::float32); // [C_out, K, C_in]
    std::optional<mx::array> b;
    int stride   = 1;
    int padding  = 0;
    int dilation = 1;
};

struct AudAct1d {
    mx::array alpha = mx::zeros({1}, mx::float32); // log-scale
    mx::array beta  = mx::zeros({1}, mx::float32); // log-scale
    mx::array up_filt   = mx::zeros({1, 12, 1}, mx::float32); // [C, 12, 1] for depthwise conv_transpose1d
    mx::array down_filt = mx::zeros({1, 12, 1}, mx::float32); // [C, 12, 1] for depthwise conv1d
};

struct AudAmpBlock {
    AudConv1d convs1[3];
    AudConv1d convs2[3];
    AudAct1d  acts[6];
};

// ============================================================================
// Context Struct
// ============================================================================
struct H3DitState {
    bool      loaded = false;
    int       hidden = 5376;
    int       num_layers = 50;
    int       heads = 56;
    int       hd = 128;

    MlxLin    video_patch_proj; // FP32
    MlxLin    audio_patch_proj; // FP32
    MlxLin    condition_proj;   // BF16
    MlxLin    time_proj_in;     // FP32
    MlxLin    time_proj_out;    // FP32
    mx::array rope_inv_freq = mx::zeros({16}, mx::float32);

    std::vector<H3RefinerBlock> refiner_blocks;
    mx::array refiner_final_norm = mx::zeros({5376}, mx::bfloat16);

    std::vector<H3DiTBlock> blocks;

    mx::array final_norm = mx::zeros({5376}, mx::bfloat16);
    MlxLin    final_adaln;      // BF16 [2688, 10752]
    MlxLin    final_video_out;  // FP32 [5376, 96]
    MlxLin    final_audio_out;  // FP32 [5376, 32]
};

struct H3VideoVaeState {
    bool loaded = false;
    mx::array latents_mean = mx::zeros({24}, mx::float32);
    mx::array latents_std  = mx::ones({24}, mx::float32);

    // Decoder (36-layer ViT3D)
    MlxLin    post_quant_lin; // [24, 24]
    MlxLin    x_embedder;     // [24, 2048]
    mx::array register_tokens = mx::zeros({1, 4, 2048}, mx::float16);
    std::vector<VaeVitBlock> blocks;
    mx::array norm_out_w = mx::zeros({2048}, mx::float16);
    mx::array norm_out_b = mx::zeros({2048}, mx::float16);
    MlxLin    proj_out;       // [2048, 3072]

    // Single-frame EncoderFCN3D (for continuous FL2VA keyframe chaining!)
    EncConv2d enc_conv_in, enc_conv_out;
    mx::array enc_norm_out_w = mx::zeros({1024}, mx::float32);
    mx::array enc_norm_out_b = mx::zeros({1024}, mx::float32);
    std::vector<EncLevel> enc_levels;
    MlxLin    quant_lin; // [48, 48]
};

struct H3AudioVaeState {
    bool loaded = false;
    mx::array latents_mean = mx::zeros({32}, mx::float32);
    mx::array latents_std  = mx::ones({32}, mx::float32);
    AudConv1d dec_in_proj;
    AudConv1d conv_pre;
    std::vector<AudConv1d> ups;        // 7 ConvTranspose1d stages
    std::vector<AudAmpBlock> resblocks; // 21 AMPBlock1s (7 * 3)
    AudAct1d  act_post;
    AudConv1d conv_post;
};

} // namespace

struct llmoo_minimax_h3_ctx {
    std::unique_ptr<H3DitState>      dit;
    std::unique_ptr<H3VideoVaeState> vvae;
    std::unique_ptr<H3AudioVaeState> avae;
};

namespace {

// ============================================================================
// DiT Forward Helpers (Exact ComfyUI MiniMaxH3Model math)
// ============================================================================
double time_shift_sigma(double sigma, double from_shift, double to_shift) {
    double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return (to_shift * base) / (1.0 + (to_shift - 1.0) * base);
}

// Partial split-half RoPE on [1, H, S, hd] with cos_s / sin_s [1, 1, S, rot_dim/2]
mx::array apply_partial_split_half_rope(const mx::array& x_1hsd,
                                        const mx::array& cos_11sr,
                                        const mx::array& sin_11sr,
                                        int rot_dim) {
    const int H  = x_1hsd.shape(1);
    const int S  = x_1hsd.shape(2);
    const int hd = x_1hsd.shape(3);
    const int half = rot_dim / 2;
    mx::array r0   = mx::slice(x_1hsd, {0, 0, 0, 0},       {1, H, S, half});
    mx::array r1   = mx::slice(x_1hsd, {0, 0, 0, half},    {1, H, S, rot_dim});
    mx::array y0   = mx::subtract(mx::multiply(r0, cos_11sr), mx::multiply(r1, sin_11sr));
    mx::array y1   = mx::add(mx::multiply(r1, cos_11sr), mx::multiply(r0, sin_11sr));
    if (rot_dim < hd) {
        mx::array pass = mx::slice(x_1hsd, {0, 0, 0, rot_dim}, {1, H, S, hd});
        return mx::concatenate({y0, y1, pass}, -1);
    }
    return mx::concatenate({y0, y1}, -1);
}

mx::array run_h3_attn(const H3Attn& attn,
                      const mx::array& x_sd,
                      const mx::array* cos_11sr,
                      const mx::array* sin_11sr) {
    const int S  = x_sd.shape(0);
    const int H  = attn.heads;
    const int hd = attn.hd;
    auto parts = mx::split(attn.qkv_proj(x_sd), 3, -1); // 3 x [S, 7168]
    mx::array q = mx::fast::rms_norm(mx::reshape(parts[0], {S, H, hd}), attn.q_norm, 1e-5f);
    mx::array k = mx::fast::rms_norm(mx::reshape(parts[1], {S, H, hd}), attn.k_norm, 1e-5f);
    mx::array v = mx::reshape(parts[2], {S, H, hd});

    mx::array q4 = mx::reshape(mx::transpose(q, {1, 0, 2}), {1, H, S, hd});
    mx::array k4 = mx::reshape(mx::transpose(k, {1, 0, 2}), {1, H, S, hd});
    mx::array v4 = mx::reshape(mx::transpose(v, {1, 0, 2}), {1, H, S, hd});

    if (cos_11sr && sin_11sr) {
        q4 = apply_partial_split_half_rope(q4, *cos_11sr, *sin_11sr, 96);
        k4 = apply_partial_split_half_rope(k4, *cos_11sr, *sin_11sr, 96);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    mx::array out4 = mx::fast::scaled_dot_product_attention(q4, k4, v4, scale);
    mx::array out2 = mx::reshape(mx::transpose(mx::squeeze(out4, 0), {1, 0, 2}), {S, H * hd});
    return attn.out_proj(out2);
}

mx::array run_h3_mlp(const H3Mlp& mlp, const mx::array& x_sd) {
    const int S = x_sd.shape(0);
    if (S <= 8192) {
        return mlp.fc2(swiglu_mx(mlp.fc1(x_sd)));
    }
    // Chunk in 2 halves along token axis (exact match to model.py MLP_CHUNK_TOKENS=8192)
    const int mid = S / 2;
    const int D   = x_sd.shape(1);
    mx::array h0 = mx::slice(x_sd, {0, 0},   {mid, D});
    mx::array h1 = mx::slice(x_sd, {mid, 0}, {S, D});
    mx::array y0 = mlp.fc2(swiglu_mx(mlp.fc1(h0)));
    mx::array y1 = mlp.fc2(swiglu_mx(mlp.fc1(h1)));
    return mx::concatenate({y0, y1}, 0);
}

struct ModSeg { int a, b, row; };

mx::array apply_mod_scale_shift(const mx::array& h_sd,
                                const mx::array& shift_md,
                                const mx::array& scale_md,
                                const std::vector<ModSeg>& segs) {
    const int D = h_sd.shape(1);
    const mx::array one_bf(1.0f, h_sd.dtype());
    std::vector<mx::array> parts;
    parts.reserve(segs.size());
    for (const auto& s : segs) {
        mx::array sub = mx::slice(h_sd, {s.a, 0}, {s.b, D});
        mx::array sc  = mx::slice(scale_md, {s.row, 0}, {s.row + 1, D});
        mx::array sh  = mx::slice(shift_md, {s.row, 0}, {s.row + 1, D});
        parts.push_back(mx::add(mx::multiply(sub, mx::add(one_bf, sc)), sh));
    }
    return mx::concatenate(parts, 0);
}

mx::array apply_mod_gate(const mx::array& x_sd,
                         const mx::array& gate_md,
                         const mx::array& y_sd,
                         const std::vector<ModSeg>& segs) {
    const int D = x_sd.shape(1);
    std::vector<mx::array> gparts;
    gparts.reserve(segs.size());
    for (const auto& s : segs) {
        mx::array g = mx::slice(gate_md, {s.row, 0}, {s.row + 1, D});
        gparts.push_back(mx::broadcast_to(g, {s.b - s.a, D}));
    }
    return mx::add(x_sd, mx::multiply(y_sd, mx::concatenate(gparts, 0)));
}

// Exact _frame_grid, _video_t_grid, _audio_grid -> returns [S, 3] float32 position_ids
struct H3PackedInfo {
    int seq_len = 0;
    int text_a = 0, text_b = 0;
    bool has_cond = false;
    int cond_a = 0, cond_b = 0;
    int aud_a = 0, aud_b = 0;
    int vid_a = 0, vid_b = 0;
    mx::array cos_11sr = mx::zeros({1, 1, 1, 48}, mx::bfloat16);
    mx::array sin_11sr = mx::zeros({1, 1, 1, 48}, mx::bfloat16);
};

H3PackedInfo build_packed_layout_and_rope(int l_txt, bool has_cond, int lat_t, int lat_h, int lat_w, int aud_t,
                                          const mx::array& inv_freq_16) {
    H3PackedInfo info;
    const int ph = lat_h / 2;
    const int pw = lat_w / 2;
    const int frame_rows = ph * pw;

    // _axis_from_sqrt_area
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

    // _video_t_grid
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

    // 1. text
    for (int i = 0; i < l_txt; ++i) set_p(info.text_a + i, static_cast<double>(i), 0.0, 0.0);
    const double cursor = static_cast<double>(l_txt);

    // 2. cond (first-frame keyframe at frame_idx = 0)
    if (has_cond) {
        int r = info.cond_a;
        for (int ih = 0; ih < ph; ++ih) {
            for (int iw = 0; iw < pw; ++iw) {
                set_p(r++, cursor, ax_h[static_cast<size_t>(ih)], ax_w[static_cast<size_t>(iw)]);
            }
        }
    }

    // 3. audio (channel-major stereo: ch0 t=0..T-1, ch1 t=0..T-1)
    for (int t = 0; t < aud_t; ++t) {
        set_p(info.aud_a + t,         cursor + static_cast<double>(t), 0.0, w_low);
        set_p(info.aud_a + aud_t + t, cursor + static_cast<double>(t), 0.0, w_high);
    }

    // 4. video
    std::vector<double> vt = make_vt(lat_t, cursor);
    int r = info.vid_a;
    for (int it = 0; it < lat_t; ++it) {
        for (int ih = 0; ih < ph; ++ih) {
            for (int iw = 0; iw < pw; ++iw) {
                set_p(r++, vt[static_cast<size_t>(it)], ax_h[static_cast<size_t>(ih)], ax_w[static_cast<size_t>(iw)]);
            }
        }
    }

    // Compute rope_freqs: pos [S, 3, 1] * inv_freq [1, 1, 16] -> [S, 48] -> cos, sin in BF16!
    mx::array pos_mx(pos.data(), {info.seq_len, 3, 1}, mx::float32);
    mx::array inv_mx = mx::reshape(inv_freq_16, {1, 1, 16});
    mx::array half = mx::reshape(mx::multiply(pos_mx, inv_mx), {info.seq_len, 48});
    info.cos_11sr = mx::reshape(mx::astype(mx::cos(half), mx::bfloat16), {1, 1, info.seq_len, 48});
    info.sin_11sr = mx::reshape(mx::astype(mx::sin(half), mx::bfloat16), {1, 1, info.seq_len, 48});
    mx::eval({info.cos_11sr, info.sin_11sr});
    return info;
}

// patchify_video: [1, 24, T, H, W] -> [T*(H/2)*(W/2), 96] (exact einsum "nctrhpwq->nthwcrpq", pt=1, ph=2, pw=2)
mx::array patchify_video_mx(const mx::array& lat_cthw) {
    const int C = lat_cthw.shape(0), T = lat_cthw.shape(1), H = lat_cthw.shape(2), W = lat_cthw.shape(3);
    const int h2 = H / 2, w2 = W / 2;
    mx::array x = mx::reshape(lat_cthw, {C, T, h2, 2, w2, 2});
    x = mx::transpose(x, {1, 2, 4, 0, 3, 5}); // [T, h2, w2, C, 2, 2]
    return mx::reshape(x, {T * h2 * w2, C * 4});
}

// unpatchify_video: [T*(H/2)*(W/2), 96] -> [24, T, H, W]
mx::array unpatchify_video_mx(const mx::array& rows, int T, int H, int W) {
    const int h2 = H / 2, w2 = W / 2;
    mx::array x = mx::reshape(rows, {T, h2, w2, 24, 2, 2});
    x = mx::transpose(x, {3, 0, 1, 4, 2, 5}); // [24, T, h2, 2, w2, 2]
    return mx::reshape(x, {24, T, H, W});
}

// pack_audio: [32, 2, T] -> [2*T, 32] (channel-major)
mx::array pack_audio_mx(const mx::array& lat_32_2_t) {
    const int T = lat_32_2_t.shape(2);
    return mx::reshape(mx::transpose(lat_32_2_t, {1, 2, 0}), {2 * T, 32});
}

// unpack_audio: [2*T, 32] -> [32, 2, T]
mx::array unpack_audio_mx(const mx::array& rows, int T) {
    return mx::transpose(mx::reshape(rows, {2, T, 32}), {2, 0, 1});
}

mx::array eval_time_embedder(const H3DitState& dit, const std::vector<float>& unique_t) {
    const int M = static_cast<int>(unique_t.size());
    std::vector<float> emb(static_cast<size_t>(M) * 256);
    const double scale = -std::log(10000.0) / 128.0;
    for (int m = 0; m < M; ++m) {
        const float tv = unique_t[static_cast<size_t>(m)];
        for (int k = 0; k < 128; ++k) {
            const float freq = static_cast<float>(std::exp(scale * k));
            const float ang  = tv * freq;
            emb[static_cast<size_t>(m) * 256 + k]       = std::cos(ang);
            emb[static_cast<size_t>(m) * 256 + 128 + k] = std::sin(ang);
        }
    }
    mx::array emb_mx(emb.data(), {M, 256}, mx::float32);
    mx::array h = dit.time_proj_out(silu_mx(dit.time_proj_in(emb_mx)));
    return mx::astype(h, mx::bfloat16);
}

// Single DiT forward step (_forward): returns {-video_vel [24,T,H,W] f32, -audio_vel [32,2,T_a] f32}
std::pair<mx::array, mx::array> dit_forward_step(
    const H3DitState& dit,
    const mx::array& video_x_f32,
    const mx::array& audio_x_f32,
    const mx::array& text_refined_bf16,
    const std::optional<mx::array>& cond_video_embed_bf16,
    const std::vector<std::pair<int, int>>& text_tag_runs, // (length, tag)
    const H3PackedInfo& pinfo,
    float sigma_v,
    float shift_v,
    float shift_a,
    float vis_aug) {

    const int T_lat = video_x_f32.shape(1), H_lat = video_x_f32.shape(2), W_lat = video_x_f32.shape(3);
    const int T_aud = audio_x_f32.shape(2);
    const float t_v = 1.0f - sigma_v;
    const float sigma_a = static_cast<float>(time_shift_sigma(sigma_v, shift_v, shift_a));
    const float t_a = 1.0f - sigma_a;
    const float t_cond = std::max(t_v, vis_aug);

    // Unique sorted timesteps -> row indices
    std::set<float> u_set = {t_v, t_a};
    if (pinfo.has_cond) u_set.insert(t_cond);
    std::vector<float> unique_t(u_set.begin(), u_set.end());
    auto find_row = [&](float val) -> int {
        for (size_t i = 0; i < unique_t.size(); ++i) {
            if (unique_t[i] == val) return static_cast<int>(i);
        }
        return 0;
    };
    const int rv = find_row(t_v);
    const int ra = find_row(t_a);
    const int rc = find_row(t_cond);

    // Build contiguous mod_segments: tag 0=visual, 1=text, 2=audio; mod_row = t_idx * 3 + tag
    std::vector<ModSeg> mod_segs;
    {
        int off = pinfo.text_a;
        for (const auto& [len, tag] : text_tag_runs) {
            mod_segs.push_back({off, off + len, rv * 3 + tag});
            off += len;
        }
    }
    if (pinfo.has_cond) mod_segs.push_back({pinfo.cond_a, pinfo.cond_b, rc * 3 + 0});
    mod_segs.push_back({pinfo.aud_a, pinfo.aud_b, ra * 3 + 2});
    mod_segs.push_back({pinfo.vid_a, pinfo.vid_b, rv * 3 + 0});

    // Embed & pack: [text | cond? | audio | video]
    mx::array v_emb = mx::astype(dit.video_patch_proj(patchify_video_mx(video_x_f32)), mx::bfloat16);
    mx::array a_emb = mx::astype(dit.audio_patch_proj(pack_audio_mx(audio_x_f32)), mx::bfloat16);
    std::vector<mx::array> seg_list = {text_refined_bf16};
    if (pinfo.has_cond && cond_video_embed_bf16.has_value()) seg_list.push_back(*cond_video_embed_bf16);
    seg_list.push_back(a_emb);
    seg_list.push_back(v_emb);
    mx::array h = mx::concatenate(seg_list, 0);

    mx::array t_emb = eval_time_embedder(dit, unique_t); // [M, 2688] BF16
    mx::array t_silu = silu_mx(t_emb);
    const int M = static_cast<int>(unique_t.size());
    const int D = dit.hidden;

    for (int l = 0; l < dit.num_layers; ++l) {
        const auto& blk = dit.blocks[static_cast<size_t>(l)];
        // AdalnProj: [M, 2688] -> [M, 96768] -> view [M*3, 6*5376] -> chunk(6)
        mx::array ad = mx::reshape(blk.adaln(t_silu), {M * 3, 6 * D});
        auto chunks = mx::split(ad, 6, -1); // shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

        mx::array h_sa = apply_mod_scale_shift(mx::fast::rms_norm(h, blk.norm1, 1e-5f), chunks[0], chunks[1], mod_segs);
        mx::array y_sa = run_h3_attn(blk.attn, h_sa, &pinfo.cos_11sr, &pinfo.sin_11sr);
        h = apply_mod_gate(h, chunks[2], y_sa, mod_segs);

        mx::array h_ff = apply_mod_scale_shift(mx::fast::rms_norm(h, blk.norm2, 1e-5f), chunks[3], chunks[4], mod_segs);
        mx::array y_ff = run_h3_mlp(blk.mlp, h_ff);
        h = apply_mod_gate(h, chunks[5], y_ff, mod_segs);

        if ((l & 3) == 3) {
            mx::eval(h);
        }
    }

    // FinalLayer
    mx::array fad = mx::reshape(dit.final_adaln(t_silu), {M, 2 * D});
    auto fchunks = mx::split(fad, 2, -1); // shift [M, D], scale [M, D]
    const mx::array one_bf(1.0f, mx::bfloat16);

    auto mod_final = [&](int a, int b, int row) {
        mx::array sub = mx::slice(h, {a, 0}, {b, D});
        mx::array rn  = mx::fast::rms_norm(sub, dit.final_norm, 1e-5f);
        mx::array sc  = mx::slice(fchunks[1], {row, 0}, {row + 1, D});
        mx::array sh  = mx::slice(fchunks[0], {row, 0}, {row + 1, D});
        return mx::astype(mx::add(mx::multiply(rn, mx::add(one_bf, sc)), sh), mx::float32);
    };

    mx::array v_rows = dit.final_video_out(mod_final(pinfo.vid_a, pinfo.vid_b, rv));
    mx::array a_rows = dit.final_audio_out(mod_final(pinfo.aud_a, pinfo.aud_b, ra));

    mx::array v_out = mx::negative(unpatchify_video_mx(v_rows, T_lat, H_lat, W_lat));
    mx::array a_out = mx::negative(unpack_audio_mx(a_rows, T_aud));
    return {v_out, a_out};
}

// ============================================================================
// Video VAE Helpers (Exact MiniMaxH3VideoVAE ViT3D Decoder + Single-Frame Encoder)
// ============================================================================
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

mx::array vae_blend(const mx::array& a, const mx::array& b, int blend_extent, int dim) {
    const int ext = std::min({a.shape(dim), b.shape(dim), blend_extent});
    if (ext <= 0) return b;
    std::vector<float> wb_v(static_cast<size_t>(ext));
    for (int i = 0; i < ext; ++i) wb_v[static_cast<size_t>(i)] = static_cast<float>(i) / static_cast<float>(ext);
    mx::Shape wshape(a.ndim(), 1);
    wshape[static_cast<size_t>(dim)] = ext;
    mx::array wb = mx::astype(mx::array(wb_v.data(), wshape, mx::float32), b.dtype());
    mx::array wa = mx::subtract(mx::array(1.0f, b.dtype()), wb);

    mx::Shape a0(a.ndim(), 0), a1 = a.shape();
    a0[static_cast<size_t>(dim)] = a.shape(dim) - ext;
    mx::Shape b0(b.ndim(), 0), b1 = b.shape();
    b1[static_cast<size_t>(dim)] = ext;

    mx::array blended = mx::add(mx::multiply(mx::slice(a, a0, a1), wa),
                                mx::multiply(mx::slice(b, b0, b1), wb));
    if (ext < b.shape(dim)) {
        mx::Shape r0(b.ndim(), 0), r1 = b.shape();
        r0[static_cast<size_t>(dim)] = ext;
        return mx::concatenate({blended, mx::slice(b, r0, r1)}, dim);
    }
    return blended;
}

// Decode a single spatial-temporal latent tile z [1, 24, T, H, W] -> pixels [1, 3, T*4, H*16, W*16] float32 (pre-finalize)
mx::array vae_decode_vit3d_tile(const H3VideoVaeState& vae, const mx::array& z_1cthw) {
    const int T = z_1cthw.shape(2), H = z_1cthw.shape(3), W = z_1cthw.shape(4);
    const int num_patches = T * H * W;
    const int num_suffix = 5; // 4 register tokens + 1 zero token
    const int S = num_patches + num_suffix;

    // post_quant_conv (1x1x1) + x_embedder: [1, 24, T, H, W] -> [T*H*W, 24] -> [T*H*W, 2048]
    mx::array z_tok = mx::reshape(mx::transpose(mx::squeeze(z_1cthw, 0), {1, 2, 3, 0}), {num_patches, 24});
    z_tok = mx::astype(z_tok, mx::float16);
    mx::array h = vae.x_embedder(vae.post_quant_lin(z_tok)); // [num_patches, 2048] fp16

    mx::array reg = mx::squeeze(vae.register_tokens, 0); // [4, 2048]
    mx::array z0  = mx::zeros({1, 2048}, mx::float16);
    h = mx::concatenate({h, reg, z0}, 0); // [S, 2048]

    // Build RotaryEmbeddingND(dim=48, base=100.0, n_dim=3) -> cos/sin [1, 1, S, 24]
    std::vector<float> ids(static_cast<size_t>(S) * 3, 0.0f);
    int idx = 0;
    for (int it = 0; it < T; ++it) {
        float ct = 2.0f * ((static_cast<float>(it) + 0.5f) / static_cast<float>(T)) - 1.0f;
        for (int ih = 0; ih < H; ++ih) {
            float ch = 2.0f * ((static_cast<float>(ih) + 0.5f) / static_cast<float>(H)) - 1.0f;
            for (int iw = 0; iw < W; ++iw) {
                float cw = 2.0f * ((static_cast<float>(iw) + 0.5f) / static_cast<float>(W)) - 1.0f;
                ids[static_cast<size_t>(idx) * 3 + 0] = ct;
                ids[static_cast<size_t>(idx) * 3 + 1] = ch;
                ids[static_cast<size_t>(idx) * 3 + 2] = cw;
                ++idx;
            }
        }
    }
    // inv_freq: 1 / 100**(arange(0, 1, 6/48)) -> 8 frequencies per axis -> 24 pairs!
    std::vector<float> inv_f(8);
    for (int k = 0; k < 8; ++k) inv_f[static_cast<size_t>(k)] = static_cast<float>(std::pow(100.0, -static_cast<double>(k) / 8.0));
    constexpr float kTwoPi = 6.2831853071795864769f;
    mx::array ids_mx(ids.data(), {S, 3, 1}, mx::float32);
    mx::array inv_mx(inv_f.data(), {1, 1, 8}, mx::float32);
    mx::array ang = mx::reshape(mx::multiply(mx::array(kTwoPi), mx::multiply(ids_mx, inv_mx)), {S, 24});
    mx::array cos_11s24 = mx::reshape(mx::astype(mx::cos(ang), mx::float16), {1, 1, S, 24});
    mx::array sin_11s24 = mx::reshape(mx::astype(mx::sin(ang), mx::float16), {1, 1, S, 24});

    const float attn_scale = 1.0f / std::sqrt(64.0f);
    for (size_t l = 0; l < vae.blocks.size(); ++l) {
        const auto& blk = vae.blocks[l];
        mx::array hn = mx::fast::rms_norm(h, blk.norm1, 1e-5f);
        // to_qkv: [S, 6144] -> view [S, 32, 192] -> chunk(3, -1) -> 3 x [S, 32, 64]
        mx::array qkv = mx::reshape(blk.to_qkv(hn), {S, 32, 192});
        auto qkv_p = mx::split(qkv, 3, -1);
        // Non-affine per-head RMSNorm (eps=1e-5) + partial split-half RoPE (rot_dim=48)
        mx::array q4 = mx::reshape(mx::transpose(mx::fast::rms_norm(qkv_p[0], std::nullopt, 1e-5f), {1, 0, 2}), {1, 32, S, 64});
        mx::array k4 = mx::reshape(mx::transpose(mx::fast::rms_norm(qkv_p[1], std::nullopt, 1e-5f), {1, 0, 2}), {1, 32, S, 64});
        mx::array v4 = mx::reshape(mx::transpose(qkv_p[2], {1, 0, 2}), {1, 32, S, 64});

        q4 = apply_partial_split_half_rope(q4, cos_11s24, sin_11s24, 48);
        k4 = apply_partial_split_half_rope(k4, cos_11s24, sin_11s24, 48);

        mx::array ao = mx::fast::scaled_dot_product_attention(q4, k4, v4, attn_scale);
        mx::array ao2 = mx::reshape(mx::transpose(mx::squeeze(ao, 0), {1, 0, 2}), {S, 2048});
        h = mx::add(h, mx::multiply(blk.to_out(ao2), mx::reshape(blk.scale1, {1, 2048})));

        mx::array h2 = mx::fast::rms_norm(h, blk.norm2, 1e-5f);
        mx::array ff = blk.w2(swiglu_mx(blk.w1(h2)));
        h = mx::add(h, mx::multiply(ff, mx::reshape(blk.scale2, {1, 2048})));

        if ((l & 5) == 5) mx::eval(h);
    }

    mx::array h_patches = mx::slice(h, {0, 0}, {num_patches, 2048});
    mx::array out_tok = vae.proj_out(mx::fast::layer_norm(h_patches, vae.norm_out_w, vae.norm_out_b, 1e-5f));
    // unpatchify: [T, H, W, 3, 4, 16, 16] -> [1, 3, T*4, H*16, W*16]
    mx::array u = mx::reshape(out_tok, {T, H, W, 3, 4, 16, 16});
    u = mx::transpose(u, {3, 0, 4, 1, 5, 2, 6}); // [3, T, 4, H, 16, W, 16]
    mx::array pix = mx::reshape(mx::astype(u, mx::float32), {1, 3, T * 4, H * 16, W * 16});
    mx::eval(pix);
    return pix;
}

// Spatial tiled decode for a temporal latent chunk [1, 24, T, H_lat, W_lat] -> [1, 3, T*4, H_px, W_px] float32
mx::array vae_tiled_decode_chunk(const H3VideoVaeState& vae, const mx::array& z_1cthw) {
    const int H_lat = z_1cthw.shape(3), W_lat = z_1cthw.shape(4);
    const int H_px = H_lat * 16, W_px = W_lat * 16;
    auto [y_idx, y_len, y_ov] = split_vae_tiles(H_px, 256, 64, 16);
    auto [x_idx, x_len, x_ov] = split_vae_tiles(W_px, 256, 64, 16);

    const int T = z_1cthw.shape(2);
    std::vector<mx::array> row_strips;
    for (size_t i = 0; i < y_idx.size(); ++i) {
        const int zi = y_idx[i] / 16, zl = y_len[i] / 16;
        std::vector<mx::array> col_tiles;
        for (size_t j = 0; j < x_idx.size(); ++j) {
            const int xj = x_idx[j] / 16, xl = x_len[j] / 16;
            mx::array zsub = mx::slice(z_1cthw, {0, 0, 0, zi, xj}, {1, 24, T, zi + zl, xj + xl});
            mx::array tile = vae_decode_vit3d_tile(vae, zsub);
            col_tiles.push_back(tile);
        }
        // Horizontal blend along dim=4
        mx::array row_cat = col_tiles[0];
        if (col_tiles.size() > 1) {
            std::vector<mx::array> parts;
            for (size_t j = 0; j < col_tiles.size(); ++j) {
                mx::array t = col_tiles[j];
                if (j > 0) t = vae_blend(col_tiles[j - 1], t, x_ov[j - 1], 4);
                if (j + 1 < col_tiles.size()) {
                    t = mx::slice(t, {0, 0, 0, 0, 0}, {1, 3, T * 4, y_len[i], t.shape(4) - x_ov[j]});
                }
                parts.push_back(t);
            }
            row_cat = mx::concatenate(parts, 4);
        }
        mx::eval(row_cat);
        row_strips.push_back(row_cat);
    }
    if (row_strips.size() == 1) return row_strips[0];
    // Vertical blend along dim=3
    std::vector<mx::array> vparts;
    for (size_t i = 0; i < row_strips.size(); ++i) {
        mx::array r = row_strips[i];
        if (i > 0) r = vae_blend(row_strips[i - 1], r, y_ov[i - 1], 3);
        if (i + 1 < row_strips.size()) {
            r = mx::slice(r, {0, 0, 0, 0, 0}, {1, 3, T * 4, r.shape(3) - y_ov[i], W_px});
        }
        vparts.push_back(r);
    }
    mx::array full = mx::concatenate(vparts, 3);
    mx::eval(full);
    return full;
}

// Reflect spatial pad on [1, H, W, C] (exact match to PyTorch F.pad(..., mode="reflect"))
mx::array reflect_pad_hw(const mx::array& x_1hwc, int pl, int pr, int pt, int pb) {
    mx::array out = x_1hwc;
    const int C = out.shape(3);
    if (pl > 0 || pr > 0) {
        const int H = out.shape(1), W = out.shape(2);
        std::vector<mx::array> segs;
        if (pl > 0) {
            std::vector<int> idx;
            for (int i = pl; i >= 1; --i) idx.push_back(std::min(W - 1, i));
            segs.push_back(mx::take(out, mx::array(idx.data(), {pl}, mx::int32), 2));
        }
        segs.push_back(out);
        if (pr > 0) {
            std::vector<int> idx;
            for (int i = 1; i <= pr; ++i) idx.push_back(std::max(0, W - 1 - i));
            segs.push_back(mx::take(out, mx::array(idx.data(), {pr}, mx::int32), 2));
        }
        out = mx::concatenate(segs, 2);
    }
    if (pt > 0 || pb > 0) {
        const int H = out.shape(1);
        std::vector<mx::array> segs;
        if (pt > 0) {
            std::vector<int> idx;
            for (int i = pt; i >= 1; --i) idx.push_back(std::min(H - 1, i));
            segs.push_back(mx::take(out, mx::array(idx.data(), {pt}, mx::int32), 1));
        }
        segs.push_back(out);
        if (pb > 0) {
            std::vector<int> idx;
            for (int i = 1; i <= pb; ++i) idx.push_back(std::max(0, H - 1 - i));
            segs.push_back(mx::take(out, mx::array(idx.data(), {pb}, mx::int32), 1));
        }
        out = mx::concatenate(segs, 1);
    }
    (void)C;
    return out;
}

mx::array enc_group_norm_silu(const mx::array& x_1hwc, const mx::array& w, const mx::array& b) {
    const int H = x_1hwc.shape(1), W = x_1hwc.shape(2), C = x_1hwc.shape(3);
    const int G = 32, Cg = C / G;
    mx::array xf = mx::transpose(mx::reshape(x_1hwc, {1, H, W, G, Cg}), {0, 3, 1, 2, 4});
    mx::array flat = mx::reshape(xf, {1, G, H * W * Cg});
    mx::array mean = mx::mean(flat, -1, true);
    mx::array diff = mx::subtract(flat, mean);
    mx::array var  = mx::mean(mx::multiply(diff, diff), -1, true);
    mx::array norm = mx::multiply(diff, mx::rsqrt(mx::add(var, mx::array(1e-6f))));
    mx::array back = mx::reshape(mx::transpose(mx::reshape(norm, {1, G, H, W, Cg}), {0, 2, 3, 1, 4}), {1, H, W, C});
    mx::array y = mx::add(mx::multiply(back, mx::reshape(w, {1, 1, 1, C})), mx::reshape(b, {1, 1, 1, C}));
    return silu_mx(y);
}

mx::array enc_conv2d_apply(const EncConv2d& c, const mx::array& x_1hwc, int pl, int pr, int pt, int pb) {
    mx::array inp = (pl || pr || pt || pb) ? reflect_pad_hw(x_1hwc, pl, pr, pt, pb) : x_1hwc;
    mx::array y = mx::conv2d(inp, c.w, {c.stride, c.stride}, {0, 0});
    return mx::add(y, mx::reshape(c.b, {1, 1, 1, c.b.shape(0)}));
}

mx::array enc_single_frame_tile(const H3VideoVaeState& vae, const mx::array& x_1hw3) {
    // x_1hw3 already ImageNet-normalized float32
    mx::array h = enc_conv2d_apply(vae.enc_conv_in, x_1hw3, 1, 1, 1, 1);
    for (const auto& lv : vae.enc_levels) {
        for (const auto& rb : lv.blocks) {
            mx::array t = enc_conv2d_apply(rb.conv1, enc_group_norm_silu(h, rb.n1w, rb.n1b), 1, 1, 1, 1);
            t = enc_conv2d_apply(rb.conv2, enc_group_norm_silu(t, rb.n2w, rb.n2b), 1, 1, 1, 1);
            mx::array sc = rb.shortcut.present ? enc_conv2d_apply(rb.shortcut, h, 0, 0, 0, 0) : h;
            h = mx::add(t, sc);
            mx::eval(h);
        }
        if (lv.downsample.present) {
            if (lv.space_stride == 2) h = enc_conv2d_apply(lv.downsample, h, 0, 1, 0, 1);
            else h = enc_conv2d_apply(lv.downsample, h, 0, 0, 0, 0);
            mx::eval(h);
        }
    }
    h = enc_conv2d_apply(vae.enc_conv_out, enc_group_norm_silu(h, vae.enc_norm_out_w, vae.enc_norm_out_b), 1, 1, 1, 1);
    // quant_conv (1x1 -> linear on last dim) -> [1, H/16, W/16, 48] -> transpose [1, 48, 1, H/16, W/16]
    const int Ho = h.shape(1), Wo = h.shape(2);
    mx::array q = mx::reshape(vae.quant_lin(mx::reshape(h, {Ho * Wo, 48})), {1, Ho, Wo, 48});
    mx::array out = mx::reshape(mx::transpose(q, {0, 3, 1, 2}), {1, 48, 1, Ho, Wo});
    mx::eval(out);
    return out;
}

// ============================================================================
// Audio VAE (BigVGAN) Helpers
// ============================================================================
mx::array replicate_pad_1d(const mx::array& x_blc, int pl, int pr) {
    const int B = x_blc.shape(0), L = x_blc.shape(1), C = x_blc.shape(2);
    std::vector<mx::array> segs;
    if (pl > 0) {
        mx::array f0 = mx::slice(x_blc, {0, 0, 0}, {B, 1, C});
        segs.push_back(mx::broadcast_to(f0, {B, pl, C}));
    }
    segs.push_back(x_blc);
    if (pr > 0) {
        mx::array fl = mx::slice(x_blc, {0, L - 1, 0}, {B, L, C});
        segs.push_back(mx::broadcast_to(fl, {B, pr, C}));
    }
    return mx::concatenate(segs, 1);
}

mx::array aud_conv1d_apply(const AudConv1d& c, const mx::array& x_blc) {
    mx::array y = mx::conv1d(x_blc, c.w, c.stride, c.padding, c.dilation, 1);
    if (c.b.has_value()) y = mx::add(y, mx::reshape(*c.b, {1, 1, c.b->shape(0)}));
    return y;
}

mx::array aud_act1d_apply(const AudAct1d& act, const mx::array& x_blc) {
    const int B = x_blc.shape(0), C = x_blc.shape(2);
    // 1. UpSample1d(ratio=2, k=12): pad=5, pad_left=15, pad_right=15
    mx::array xp = replicate_pad_1d(x_blc, 5, 5);
    mx::array up = mx::multiply(mx::conv_transpose1d(xp, act.up_filt, /*stride=*/2, /*pad=*/0, /*dil=*/1, /*out_pad=*/0, /*groups=*/C),
                                mx::array(2.0f, mx::float32));
    const int Lup = up.shape(1);
    up = mx::slice(up, {0, 15, 0}, {B, Lup - 15, C});

    // 2. SnakeBeta: x + (1 / (exp(beta) + 1e-9)) * sin^2(exp(alpha) * x)
    mx::array a = mx::reshape(mx::exp(act.alpha), {1, 1, C});
    mx::array b = mx::reshape(mx::exp(act.beta),  {1, 1, C});
    mx::array s = mx::sin(mx::multiply(a, up));
    mx::array y = mx::add(up, mx::divide(mx::multiply(s, s), mx::add(b, mx::array(1e-9f))));

    // 3. DownSample1d(ratio=2, k=12): pad_left=5, pad_right=6, stride=2
    mx::array yp = replicate_pad_1d(y, 5, 6);
    return mx::conv1d(yp, act.down_filt, /*stride=*/2, /*pad=*/0, /*dil=*/1, /*groups=*/C);
}

// ============================================================================
// C99 ABI Entrypoints
// ============================================================================
llmoo_minimax_h3_ctx_t h3_mlx_create(int32_t, char* err_buf, size_t err_cap) {
    try {
        // Keep FP32 islands (video/audio patch proj, time_embedder, final heads, LoRA merge)
        // in true IEEE-754 FP32 rather than 10-bit TF32 NAX, while keeping full Metal 4 NAX speed on BF16 DiT!
        ::setenv("MLX_ENABLE_TF32", "0", 0);
        if (!mx::metal::is_available()) {
            set_err(err_buf, err_cap, "MLX Metal GPU not available");
            return nullptr;
        }
        mx::set_cache_limit(4ULL * 1024 * 1024 * 1024);
        return new llmoo_minimax_h3_ctx();
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

void h3_mlx_destroy(llmoo_minimax_h3_ctx_t ctx) {
    delete ctx;
    mx::clear_cache();
}

void h3_mlx_unload_dit(llmoo_minimax_h3_ctx_t ctx) {
    if (ctx && ctx->dit) {
        ctx->dit.reset();
        mx::clear_cache();
    }
}

void h3_mlx_unload_video_vae(llmoo_minimax_h3_ctx_t ctx) {
    if (ctx && ctx->vvae) {
        ctx->vvae.reset();
        mx::clear_cache();
    }
}

void h3_mlx_unload_audio_vae(llmoo_minimax_h3_ctx_t ctx) {
    if (ctx && ctx->avae) {
        ctx->avae.reset();
        mx::clear_cache();
    }
}

int32_t h3_mlx_load_dit(llmoo_minimax_h3_ctx_t ctx,
                        const char* dit_path,
                        const char* lora_path,
                        float       lora_strength,
                        char*       err_buf,
                        size_t      err_cap) {
    try {
        h3_mlx_unload_dit(ctx);
        auto dit = std::make_unique<H3DitState>();

        auto [tensors, meta] = mx::load_safetensors(dit_path);
        std::unordered_map<std::string, mx::array> lora_tensors;
        const std::unordered_map<std::string, mx::array>* lptr = nullptr;
        if (lora_path && lora_path[0] != '\0' && std::fabs(lora_strength) > 1e-9f) {
            auto [lt, lm] = mx::load_safetensors(lora_path);
            lora_tensors = std::move(lt);
            lptr = &lora_tensors;
        }

        dit->video_patch_proj = load_lin(tensors, "video_patch_proj", mx::float32);
        dit->audio_patch_proj = load_lin(tensors, "audio_patch_proj", mx::float32);
        dit->condition_proj   = load_lin(tensors, "condition_proj",   mx::bfloat16);
        dit->time_proj_in     = load_lin(tensors, "time_embedder.proj_in",  mx::float32);
        dit->time_proj_out    = load_lin(tensors, "time_embedder.proj_out", mx::float32);
        dit->rope_inv_freq    = mx::astype(get_req(tensors, "rope.inv_freq"), mx::float32);

        dit->refiner_blocks.resize(2);
        for (int i = 0; i < 2; ++i) {
            const std::string p = "token_refiner.blocks." + std::to_string(i) + ".";
            auto& rb = dit->refiner_blocks[static_cast<size_t>(i)];
            rb.norm1 = mx::astype(get_req(tensors, p + "norm1.weight"), mx::bfloat16);
            rb.norm2 = mx::astype(get_req(tensors, p + "norm2.weight"), mx::bfloat16);
            rb.attn.qkv_proj = load_lin(tensors, p + "attn.qkv_proj", mx::bfloat16, lptr, lora_strength);
            rb.attn.out_proj = load_lin(tensors, p + "attn.out_proj", mx::bfloat16, lptr, lora_strength);
            rb.attn.q_norm   = mx::astype(get_req(tensors, p + "attn.q_norm.weight"), mx::bfloat16);
            rb.attn.k_norm   = mx::astype(get_req(tensors, p + "attn.k_norm.weight"), mx::bfloat16);
            rb.mlp.fc1 = load_lin(tensors, p + "mlp.fc1", mx::bfloat16, lptr, lora_strength);
            rb.mlp.fc2 = load_lin(tensors, p + "mlp.fc2", mx::bfloat16, lptr, lora_strength);
            mx::eval({rb.attn.qkv_proj.wt, rb.attn.out_proj.wt, rb.mlp.fc1.wt, rb.mlp.fc2.wt});
        }
        dit->refiner_final_norm = mx::astype(get_req(tensors, "token_refiner.final_norm.weight"), mx::bfloat16);

        dit->num_layers = 50;
        dit->blocks.resize(static_cast<size_t>(dit->num_layers));
        for (int l = 0; l < dit->num_layers; ++l) {
            const std::string p = "blocks." + std::to_string(l) + ".";
            auto& b = dit->blocks[static_cast<size_t>(l)];
            b.norm1 = mx::astype(get_req(tensors, p + "norm1.weight"), mx::bfloat16);
            b.norm2 = mx::astype(get_req(tensors, p + "norm2.weight"), mx::bfloat16);
            b.attn.qkv_proj = load_lin(tensors, p + "attn.qkv_proj", mx::bfloat16, lptr, lora_strength);
            b.attn.out_proj = load_lin(tensors, p + "attn.out_proj", mx::bfloat16, lptr, lora_strength);
            b.attn.q_norm   = mx::astype(get_req(tensors, p + "attn.q_norm.weight"), mx::bfloat16);
            b.attn.k_norm   = mx::astype(get_req(tensors, p + "attn.k_norm.weight"), mx::bfloat16);
            b.mlp.fc1   = load_lin(tensors, p + "mlp.fc1", mx::bfloat16, lptr, lora_strength);
            b.mlp.fc2   = load_lin(tensors, p + "mlp.fc2", mx::bfloat16, lptr, lora_strength);
            b.adaln     = load_lin(tensors, p + "adaln_proj.linear", mx::bfloat16);

            // Evaluate per block and erase consumed raw tensors to keep peak RAM <= 70GB during LoRA merge!
            mx::eval({b.attn.qkv_proj.wt, b.attn.out_proj.wt, b.mlp.fc1.wt, b.mlp.fc2.wt, b.adaln.wt});
            tensors.erase(p + "attn.qkv_proj.weight");
            tensors.erase(p + "attn.out_proj.weight");
            tensors.erase(p + "mlp.fc1.weight");
            tensors.erase(p + "mlp.fc2.weight");
            tensors.erase(p + "adaln_proj.linear.weight");
            if ((l & 7) == 7) mx::clear_cache();
        }

        dit->final_norm      = mx::astype(get_req(tensors, "final_layer.norm.weight"), mx::bfloat16);
        dit->final_adaln     = load_lin(tensors, "final_layer.adaln_proj.linear", mx::bfloat16);
        dit->final_video_out = load_lin(tensors, "final_layer.video_out", mx::float32);
        dit->final_audio_out = load_lin(tensors, "final_layer.audio_out", mx::float32);
        mx::eval({dit->video_patch_proj.wt, dit->audio_patch_proj.wt, dit->condition_proj.wt,
                  dit->final_adaln.wt, dit->final_video_out.wt, dit->final_audio_out.wt, dit->rope_inv_freq});

        tensors.clear();
        lora_tensors.clear();
        mx::clear_cache();

        dit->loaded = true;
        ctx->dit = std::move(dit);
        std::fprintf(stderr, "[llmoo-h3/mlx] Loaded 50-layer 33B BF16 MiniMax-H3 Omni-DiT (lora=%s, active=%.2fGB)\n",
                     (lptr ? "merged" : "none"), static_cast<double>(mx::get_active_memory()) / 1e9);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t h3_mlx_dit_sample_loop(llmoo_minimax_h3_ctx_t ctx,
                               const llmoo_minimax_h3_sample_params_t* p,
                               char* err_buf, size_t err_cap) {
    try {
        if (!ctx->dit || !ctx->dit->loaded) {
            set_err(err_buf, err_cap, "MiniMax-H3 DiT not loaded");
            return -1;
        }
        const auto& dit = *ctx->dit;
        const int T_lat = p->lat_t, H_lat = p->lat_h, W_lat = p->lat_w, T_aud = p->aud_t;

        // 1. Run TokenRefiner ONCE per clip!
        mx::array cond_raw = mx::astype(mx::array(p->cond_raw, {p->l_txt, p->text_dim}, mx::float32), mx::bfloat16);
        mx::array text_ref = dit.condition_proj(cond_raw);
        for (const auto& rb : dit.refiner_blocks) {
            text_ref = mx::add(text_ref, run_h3_attn(rb.attn, mx::fast::rms_norm(text_ref, rb.norm1, 1e-5f), nullptr, nullptr));
            text_ref = mx::add(text_ref, run_h3_mlp(rb.mlp, mx::fast::rms_norm(text_ref, rb.norm2, 1e-5f)));
            mx::eval(text_ref);
        }
        text_ref = mx::fast::rms_norm(text_ref, dit.refiner_final_norm, 1e-5f);
        mx::eval(text_ref);

        if (p->out_cond_refined) {
            mx::array cf = mx::contiguous(mx::astype(text_ref, mx::float32));
            mx::eval(cf);
            std::memcpy(p->out_cond_refined, cf.data<float>(), static_cast<size_t>(p->l_txt) * 5376 * sizeof(float));
        }

        // Build text tag runs (defaults to tag=1 if nullptr)
        std::vector<std::pair<int, int>> text_tag_runs;
        if (p->token_tags) {
            int run_s = 0;
            for (int i = 1; i <= p->l_txt; ++i) {
                if (i == p->l_txt || p->token_tags[i] != p->token_tags[run_s]) {
                    text_tag_runs.push_back({i - run_s, static_cast<int>(p->token_tags[run_s])});
                    run_s = i;
                }
            }
        } else {
            text_tag_runs.push_back({p->l_txt, 1});
        }

        // 2. Pre-embed keyframe condition rows if FL2VA
        const bool has_cond = (p->keyframe_latent != nullptr);
        std::optional<mx::array> cond_video_embed;
        if (has_cond) {
            mx::array kf_4d(p->keyframe_latent, {24, 1, H_lat, W_lat}, mx::float32);
            mx::array kf_rows = patchify_video_mx(kf_4d); // [frame_rows, 96]
            const float aug = p->visual_cond_noise_aug;
            if (aug < 1.0f) {
                std::mt19937_64 rng(p->seed);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                const size_t nel = static_cast<size_t>(kf_rows.shape(0)) * 96;
                std::vector<float> nbuf(nel);
                for (float& v : nbuf) v = nd(rng);
                mx::array n_mx(nbuf.data(), kf_rows.shape(), mx::float32);
                kf_rows = mx::add(mx::multiply(mx::array(aug), kf_rows), mx::multiply(mx::array(1.0f - aug), n_mx));
            }
            cond_video_embed = mx::astype(dit.video_patch_proj(kf_rows), mx::bfloat16);
            mx::eval(*cond_video_embed);
        }

        // 3. Build static PackedLayout + partial 3D RoPE table ONCE!
        H3PackedInfo pinfo = build_packed_layout_and_rope(p->l_txt, has_cond, T_lat, H_lat, W_lat, T_aud, dit.rope_inv_freq);

        // 4. Initial carried latent: x_0 = sigma_0 * noise (since empty latent is 0)
        const float sig0 = p->sigmas[0];
        mx::array x_v = mx::multiply(mx::array(sig0, mx::float32), mx::array(p->video_latent, {24, T_lat, H_lat, W_lat}, mx::float32));
        mx::array x_a = mx::multiply(mx::array(sig0, mx::float32), mx::array(p->audio_latent, {32, 2, T_aud}, mx::float32));
        mx::eval({x_v, x_a});

        std::optional<mx::array> old_den_v, old_den_a;
        float old_sigma = 0.0f;
        const float a_scale = p->audio_scale;

        for (int i = 0; i < p->num_steps; ++i) {
            const float sig_v    = std::max(1e-6f, p->sigmas[i]);
            const float sig_next = p->sigmas[i + 1];
            const float sig_a    = static_cast<float>(time_shift_sigma(sig_v, p->sigma_shift_video, p->sigma_shift_audio));
            const float carry    = (std::fabs(a_scale - 1.0f) > 1e-6f) ? (sig_a / sig_v) : 1.0f;

            mx::array audio_in = (std::fabs(a_scale - 1.0f) > 1e-6f) ? mx::multiply(x_a, mx::array(carry)) : x_a;

            auto [out_v, out_a_raw] = dit_forward_step(
                dit, x_v, audio_in, text_ref, cond_video_embed, text_tag_runs, pinfo,
                sig_v, p->sigma_shift_video, p->sigma_shift_audio, p->visual_cond_noise_aug);

            // Convert audio velocity to carried domain (ModelSamplingAV wrapper in model.py:678)
            mx::array out_a = (std::fabs(a_scale - 1.0f) > 1e-6f)
                ? mx::add(mx::multiply(mx::array(1.0f - a_scale), audio_in),
                          mx::multiply(mx::array(1.0f + (a_scale - 1.0f) * sig_a), out_a_raw))
                : out_a_raw;

            if (i == 0 && p->out_step0_vel_video && p->out_step0_vel_audio) {
                mx::array ov = mx::contiguous(out_v);
                mx::array oa = mx::contiguous(out_a);
                mx::eval({ov, oa});
                std::memcpy(p->out_step0_vel_video, ov.data<float>(), static_cast<size_t>(24) * T_lat * H_lat * W_lat * sizeof(float));
                std::memcpy(p->out_step0_vel_audio, oa.data<float>(), static_cast<size_t>(32) * 2 * T_aud * sizeof(float));
            }

            // CONST.calculate_denoised: denoised = x - sigma * model_output
            mx::array den_v = mx::subtract(x_v, mx::multiply(mx::array(sig_v), out_v));
            mx::array den_a = mx::subtract(x_a, mx::multiply(mx::array(sig_v), out_a));

            if (p->sampler_kind == 1 || sig_next <= 0.0f || !old_den_v.has_value()) {
                // Euler step (exact when sig_next == 0 -> x = denoised!)
                if (sig_next <= 0.0f) {
                    x_v = den_v;
                    x_a = den_a;
                } else {
                    const float ratio = (sig_next - sig_v) / sig_v;
                    x_v = mx::add(x_v, mx::multiply(mx::subtract(x_v, den_v), mx::array(ratio)));
                    x_a = mx::add(x_a, mx::multiply(mx::subtract(x_a, den_a), mx::array(ratio)));
                }
            } else {
                // Exact ComfyUI res_multistep (eta = 0.0)
                const double t      = -std::log(static_cast<double>(sig_v));
                const double t_old  = -std::log(static_cast<double>(old_sigma));
                const double t_next = -std::log(static_cast<double>(sig_next));
                const double t_prev = -std::log(static_cast<double>(p->sigmas[i - 1]));
                const double h      = t_next - t;
                const double c2     = (t_prev - t_old) / h;
                const double phi1   = std::expm1(-h) / (-h);
                const double phi2   = (phi1 - 1.0) / (-h);
                const double b2_d   = (std::fabs(c2) > 1e-12) ? (phi2 / c2) : 0.0;
                const double b1_d   = phi1 - b2_d;
                const float  ef     = static_cast<float>(std::exp(-h));
                const float  hb1    = static_cast<float>(h * b1_d);
                const float  hb2    = static_cast<float>(h * b2_d);

                x_v = mx::add(mx::multiply(mx::array(ef), x_v),
                              mx::add(mx::multiply(mx::array(hb1), den_v), mx::multiply(mx::array(hb2), *old_den_v)));
                x_a = mx::add(mx::multiply(mx::array(ef), x_a),
                              mx::add(mx::multiply(mx::array(hb1), den_a), mx::multiply(mx::array(hb2), *old_den_a)));
            }

            old_den_v = den_v;
            old_den_a = den_a;
            old_sigma = sig_next;
            mx::eval({x_v, x_a, *old_den_v, *old_den_a});
            std::fprintf(stderr, "  [llmoo-h3/mlx] step %d/%d (sigma=%.4f -> %.4f)\n",
                         i + 1, p->num_steps, sig_v, sig_next);
        }

        // process_latent_out: unscale audio by 1 / audio_scale!
        mx::array final_v = mx::contiguous(x_v);
        mx::array final_a = mx::contiguous((std::fabs(a_scale - 1.0f) > 1e-6f)
                                           ? mx::divide(x_a, mx::array(a_scale)) : x_a);
        mx::eval({final_v, final_a});
        std::memcpy(p->video_latent, final_v.data<float>(), static_cast<size_t>(24) * T_lat * H_lat * W_lat * sizeof(float));
        std::memcpy(p->audio_latent, final_a.data<float>(), static_cast<size_t>(32) * 2 * T_aud * sizeof(float));
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t h3_mlx_load_video_vae(llmoo_minimax_h3_ctx_t ctx, const char* vae_path, char* err_buf, size_t err_cap) {
    try {
        h3_mlx_unload_video_vae(ctx);
        auto vae = std::make_unique<H3VideoVaeState>();
        auto [tensors, meta] = mx::load_safetensors(vae_path);

        vae->latents_mean = mx::array(kVaeLatentsMean, {1, 24, 1, 1, 1}, mx::float32);
        vae->latents_std  = mx::array(kVaeLatentsStd,  {1, 24, 1, 1, 1}, mx::float32);

        // Decoder (ViT3D 36 layers, FP16)
        {
            mx::array pqw = mx::reshape(mx::astype(get_req(tensors, "post_quant_conv.weight"), mx::float16), {24, 24});
            vae->post_quant_lin.wt = mx::transpose(pqw);
            vae->post_quant_lin.b  = mx::astype(get_req(tensors, "post_quant_conv.bias"), mx::float16);
            vae->post_quant_lin.present = true;
        }
        vae->x_embedder = load_lin(tensors, "decoder.x_embedder", mx::float16);
        vae->register_tokens = mx::astype(get_req(tensors, "decoder.register_tokens"), mx::float16);
        vae->norm_out_w = mx::astype(get_req(tensors, "decoder.norm_out.weight"), mx::float16);
        vae->norm_out_b = mx::astype(get_req(tensors, "decoder.norm_out.bias"), mx::float16);
        vae->proj_out   = load_lin(tensors, "decoder.proj_out", mx::float16);

        vae->blocks.resize(36);
        for (int l = 0; l < 36; ++l) {
            const std::string p = "decoder.transformer_blocks." + std::to_string(l) + ".";
            auto& b = vae->blocks[static_cast<size_t>(l)];
            b.norm1  = mx::astype(get_req(tensors, p + "norm1.weight"), mx::float16);
            b.norm2  = mx::astype(get_req(tensors, p + "norm2.weight"), mx::float16);
            b.scale1 = mx::astype(get_req(tensors, p + "scale1"), mx::float16);
            b.scale2 = mx::astype(get_req(tensors, p + "scale2"), mx::float16);
            b.to_qkv = load_lin(tensors, p + "attn.to_qkv", mx::float16);
            b.to_out = load_lin(tensors, p + "attn.to_out", mx::float16);
            b.w1     = load_lin(tensors, p + "ff.w1", mx::float16);
            b.w2     = load_lin(tensors, p + "ff.w2", mx::float16);
        }

        // Single-frame EncoderFCN3D (extract t = -1 slice of 3D conv weights for exact T=1 causal_zero!)
        auto load_enc_conv = [&](const std::string& pfx, int stride) -> EncConv2d {
            EncConv2d c;
            if (!has_key(tensors, pfx + ".weight")) return c;
            mx::array w5 = mx::astype(get_req(tensors, pfx + ".weight"), mx::float32); // [O, I, kT, kH, kW]
            const int O = w5.shape(0), I = w5.shape(1), kT = w5.shape(2), kH = w5.shape(3), kW = w5.shape(4);
            mx::array w4 = mx::squeeze(mx::slice(w5, {0, 0, kT - 1, 0, 0}, {O, I, kT, kH, kW}), 2); // [O, I, kH, kW]
            c.w = mx::transpose(w4, {0, 2, 3, 1}); // MLX Conv2d [O, kH, kW, I]
            c.b = mx::astype(get_req(tensors, pfx + ".bias"), mx::float32);
            c.stride = stride;
            c.present = true;
            return c;
        };

        vae->enc_conv_in  = load_enc_conv("encoder.conv_in", 1);
        vae->enc_conv_out = load_enc_conv("encoder.conv_out", 1);
        vae->enc_norm_out_w = mx::astype(get_req(tensors, "encoder.norm_out.weight"), mx::float32);
        vae->enc_norm_out_b = mx::astype(get_req(tensors, "encoder.norm_out.bias"), mx::float32);
        {
            mx::array qw = mx::reshape(mx::astype(get_req(tensors, "quant_conv.weight"), mx::float32), {48, 48});
            vae->quant_lin.wt = mx::transpose(qw);
            vae->quant_lin.b  = mx::astype(get_req(tensors, "quant_conv.bias"), mx::float32);
            vae->quant_lin.present = true;
        }
        const int space_down[6] = {2, 2, 2, 2, 1, 1};
        vae->enc_levels.resize(6);
        for (int i = 0; i < 6; ++i) {
            auto& lv = vae->enc_levels[static_cast<size_t>(i)];
            lv.space_stride = space_down[i];
            lv.blocks.resize(2);
            for (int j = 0; j < 2; ++j) {
                const std::string bp = "encoder.down." + std::to_string(i) + ".block." + std::to_string(j) + ".";
                auto& rb = lv.blocks[static_cast<size_t>(j)];
                rb.n1w = mx::astype(get_req(tensors, bp + "norm1.weight"), mx::float32);
                rb.n1b = mx::astype(get_req(tensors, bp + "norm1.bias"),   mx::float32);
                rb.n2w = mx::astype(get_req(tensors, bp + "norm2.weight"), mx::float32);
                rb.n2b = mx::astype(get_req(tensors, bp + "norm2.bias"),   mx::float32);
                rb.conv1 = load_enc_conv(bp + "conv1", 1);
                rb.conv2 = load_enc_conv(bp + "conv2", 1);
                rb.shortcut = load_enc_conv(bp + "nin_shortcut", 1);
            }
            const std::string dp = "encoder.down." + std::to_string(i) + ".downsample.conv";
            if (has_key(tensors, dp + ".weight")) {
                lv.downsample = load_enc_conv(dp, space_down[i]);
            }
        }

        mx::eval({vae->x_embedder.wt, vae->proj_out.wt, vae->enc_conv_in.w});
        vae->loaded = true;
        ctx->vvae = std::move(vae);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t h3_mlx_encode_video_keyframe(llmoo_minimax_h3_ctx_t ctx,
                                     const float* rgb_hwc_01,
                                     int32_t H, int32_t W,
                                     float* out_latent_24hw,
                                     char* err_buf, size_t err_cap) {
    try {
        if (!ctx->vvae || !ctx->vvae->loaded) { set_err(err_buf, err_cap, "Video VAE not loaded"); return -1; }
        const auto& vae = *ctx->vvae;
        // ImageNet normalize: (rgb_01 - mean) / std
        mx::array img(rgb_hwc_01, {1, H, W, 3}, mx::float32);
        mx::array mean_im(kImageNetMean, {1, 1, 1, 3}, mx::float32);
        mx::array std_im(kImageNetStd,   {1, 1, 1, 3}, mx::float32);
        mx::array x = mx::divide(mx::subtract(img, mean_im), std_im);

        auto [y_idx, y_len, y_ov] = split_vae_tiles(H, 256, 64, 16);
        auto [x_idx, x_len, x_ov] = split_vae_tiles(W, 256, 64, 16);

        std::vector<mx::array> row_strips;
        for (size_t i = 0; i < y_idx.size(); ++i) {
            std::vector<mx::array> col_tiles;
            for (size_t j = 0; j < x_idx.size(); ++j) {
                mx::array tile_in = mx::slice(x, {0, y_idx[i], x_idx[j], 0}, {1, y_idx[i] + y_len[i], x_idx[j] + x_len[j], 3});
                col_tiles.push_back(enc_single_frame_tile(vae, tile_in));
            }
            mx::array row_cat = col_tiles[0];
            if (col_tiles.size() > 1) {
                std::vector<mx::array> parts;
                for (size_t j = 0; j < col_tiles.size(); ++j) {
                    mx::array t = col_tiles[j];
                    if (j > 0) t = vae_blend(col_tiles[j - 1], t, x_ov[j - 1] / 16, 4);
                    if (j + 1 < col_tiles.size()) {
                        t = mx::slice(t, {0, 0, 0, 0, 0}, {1, 48, 1, y_len[i] / 16, t.shape(4) - x_ov[j] / 16});
                    }
                    parts.push_back(t);
                }
                row_cat = mx::concatenate(parts, 4);
            }
            row_strips.push_back(row_cat);
        }
        mx::array moments = row_strips[0];
        if (row_strips.size() > 1) {
            std::vector<mx::array> vparts;
            for (size_t i = 0; i < row_strips.size(); ++i) {
                mx::array r = row_strips[i];
                if (i > 0) r = vae_blend(row_strips[i - 1], r, y_ov[i - 1] / 16, 3);
                if (i + 1 < row_strips.size()) {
                    r = mx::slice(r, {0, 0, 0, 0, 0}, {1, 48, 1, r.shape(3) - y_ov[i] / 16, W / 16});
                }
                vparts.push_back(r);
            }
            moments = mx::concatenate(vparts, 3);
        }
        mx::array mean = mx::slice(moments, {0, 0, 0, 0, 0}, {1, 24, 1, H / 16, W / 16});
        mx::array z = mx::contiguous(mx::divide(mx::subtract(mean, vae.latents_mean), vae.latents_std));
        mx::eval(z);
        std::memcpy(out_latent_24hw, z.data<float>(), static_cast<size_t>(24) * (H / 16) * (W / 16) * sizeof(float));
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t h3_mlx_decode_video_vae(llmoo_minimax_h3_ctx_t ctx,
                                const float* latent_24thw,
                                int32_t T, int32_t H_lat, int32_t W_lat,
                                float* out_rgb_fhwc, int32_t* out_num_frames,
                                char* err_buf, size_t err_cap) {
    try {
        if (!ctx->vvae || !ctx->vvae->loaded) { set_err(err_buf, err_cap, "Video VAE not loaded"); return -1; }
        const auto& vae = *ctx->vvae;
        mx::array z(latent_24thw, {1, 24, T, H_lat, W_lat}, mx::float32);
        z = mx::add(mx::multiply(z, vae.latents_std), vae.latents_mean);

        // Exact MiniMaxH3VideoVAE temporal chunking (clip_length=17, vae_ratio_t=4, token_drop=3)
        constexpr int vae_ratio_t       = 4;
        constexpr int clip_length       = 17;
        constexpr int token_drop        = 3;
        constexpr int frame_pre_padding = 3; // (-17) % 4 = 3
        constexpr int tokens_chunk_size = 5; // ceil(17 / 4) = 5
        constexpr int token_overlap     = 2; // (-3) % 5 = 2
        constexpr int frame_overlap     = 5; // 2*4 - 3 = 5
        constexpr int chunk_dec         = tokens_chunk_size * vae_ratio_t; // 20

        int pseudo_total = T + token_drop;
        int pad_tokens = (tokens_chunk_size - (pseudo_total % tokens_chunk_size)) % tokens_chunk_size;
        pseudo_total += pad_tokens;
        int num_chunks = pseudo_total / tokens_chunk_size - 1;
        if (num_chunks < 1) { pad_tokens += tokens_chunk_size; ++num_chunks; }

        if (pad_tokens > 0) {
            mx::array last_t = mx::slice(z, {0, 0, T - 1, 0, 0}, {1, 24, T, H_lat, W_lat});
            mx::array pad_z  = mx::broadcast_to(last_t, {1, 24, pad_tokens, H_lat, W_lat});
            z = mx::concatenate({z, pad_z}, 2);
        }
        const int z_len = z.shape(2);

        // Exact target frame count (matches decode_output_shape -> 124 for T=37)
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

        mx::array mean_im(kImageNetMean, {1, 3, 1, 1, 1}, mx::float32);
        mx::array std_im(kImageNetStd,   {1, 3, 1, 1, 1}, mx::float32);

        int write_pos = 0;
        auto write_part = [&](const mx::array& part_1cfhw) {
            const int pf = part_1cfhw.shape(2);
            if (pf <= 0) return;
            const int copy_f = std::min(pf, std::max(0, expected_F - write_pos));
            if (copy_f <= 0) return;
            mx::array fin = mx::clip(mx::add(mx::multiply(part_1cfhw, std_im), mean_im), mx::array(0.0f), mx::array(1.0f));
            mx::array sub = mx::slice(fin, {0, 0, 0, 0, 0}, {1, 3, copy_f, H_px, W_px});
            mx::array fhwc = mx::contiguous(mx::transpose(mx::squeeze(sub, 0), {1, 2, 3, 0})); // [copy_f, H, W, 3]
            mx::eval(fhwc);
            std::memcpy(out_rgb_fhwc + static_cast<size_t>(write_pos) * frame_elems,
                        fhwc.data<float>(), static_cast<size_t>(copy_f) * frame_elems * sizeof(float));
            write_pos += copy_f;
        };

        std::optional<mx::array> dec_overlap;
        for (int i = 0; i < num_chunks; ++i) {
            int ts = i * tokens_chunk_size;
            int te = std::min(z_len, ts + tokens_chunk_size + token_overlap);
            mx::array clip_z = mx::slice(z, {0, 0, ts, 0, 0}, {1, 24, te, H_lat, W_lat});
            mx::array clip_dec = vae_tiled_decode_chunk(vae, clip_z); // [1, 3, F_c, H, W]
            const int F_c = clip_dec.shape(2);

            for (int j = 0; j < 2; ++j) {
                int fs = j * chunk_dec;
                int fe = std::min(fs + chunk_dec, F_c);
                if (fe <= fs + frame_pre_padding) continue;
                mx::array chk = mx::slice(clip_dec, {0, 0, fs + frame_pre_padding, 0, 0}, {1, 3, fe, H_px, W_px});
                if (j == 0) {
                    if (dec_overlap.has_value()) {
                        chk = vae_blend(*dec_overlap, chk, frame_overlap, 2);
                        dec_overlap.reset();
                    }
                    write_part(chk);
                } else {
                    mx::eval(chk);
                    dec_overlap = chk;
                }
            }
            if (i == num_chunks - 1 && dec_overlap.has_value()) {
                write_part(*dec_overlap);
                dec_overlap.reset();
            }
            mx::clear_cache();
        }

        if (out_num_frames) *out_num_frames = write_pos;
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t h3_mlx_load_audio_vae(llmoo_minimax_h3_ctx_t ctx, const char* audio_vae_path, char* err_buf, size_t err_cap) {
    try {
        h3_mlx_unload_audio_vae(ctx);
        auto avae = std::make_unique<H3AudioVaeState>();
        auto [tensors, meta] = mx::load_safetensors(audio_vae_path);

        avae->latents_mean = mx::astype(get_req(tensors, "latents_mean"), mx::float32);
        avae->latents_std  = mx::astype(get_req(tensors, "latents_std"),  mx::float32);

        auto load_c1 = [&](const std::string& pfx, int stride, int pad, int dil) -> AudConv1d {
            AudConv1d c;
            // PyTorch Conv1d [O, I, K] -> MLX [O, K, I]
            c.w = mx::transpose(mx::astype(get_req(tensors, pfx + ".weight"), mx::float32), {0, 2, 1});
            if (has_key(tensors, pfx + ".bias")) c.b = mx::astype(get_req(tensors, pfx + ".bias"), mx::float32);
            c.stride = stride; c.padding = pad; c.dilation = dil;
            return c;
        };
        auto load_ct1 = [&](const std::string& pfx, int stride, int pad) -> AudConv1d {
            AudConv1d c;
            // PyTorch ConvTranspose1d [I, O, K] -> MLX [O, K, I]
            c.w = mx::transpose(mx::astype(get_req(tensors, pfx + ".weight"), mx::float32), {1, 2, 0});
            if (has_key(tensors, pfx + ".bias")) c.b = mx::astype(get_req(tensors, pfx + ".bias"), mx::float32);
            c.stride = stride; c.padding = pad; c.dilation = 1;
            return c;
        };
        auto load_act1 = [&](const std::string& pfx, int ch) -> AudAct1d {
            AudAct1d a;
            a.alpha = mx::astype(get_req(tensors, pfx + ".act.alpha"), mx::float32);
            a.beta  = mx::astype(get_req(tensors, pfx + ".act.beta"),  mx::float32);
            // Filters stored [1, 1, 12] -> broadcast to depthwise MLX [C, 12, 1]!
            mx::array uf = mx::reshape(mx::astype(get_req(tensors, pfx + ".upsample.filter"), mx::float32), {1, 12, 1});
            mx::array df = mx::reshape(mx::astype(get_req(tensors, pfx + ".downsample.lowpass.filter"), mx::float32), {1, 12, 1});
            a.up_filt   = mx::contiguous(mx::broadcast_to(uf, {ch, 12, 1}));
            a.down_filt = mx::contiguous(mx::broadcast_to(df, {ch, 12, 1}));
            return a;
        };

        avae->dec_in_proj = load_c1("dec_in_proj", 1, 0, 1);
        avae->conv_pre    = load_c1("decoder.conv_pre", 1, 3, 1);

        const int up_rates[7]   = {5, 5, 2, 2, 2, 2, 2};
        const int up_kernels[7] = {9, 9, 4, 4, 4, 4, 4};
        const int rk[3] = {3, 7, 11};
        const int rd[3] = {1, 3, 5};

        avae->ups.resize(7);
        avae->resblocks.resize(21);
        for (int i = 0; i < 7; ++i) {
            const int u = up_rates[i], k = up_kernels[i];
            avae->ups[static_cast<size_t>(i)] = load_ct1("decoder.ups." + std::to_string(i) + ".0", u, (k - u) / 2);
            const int ch = 1024 >> (i + 1);
            for (int j = 0; j < 3; ++j) {
                const int rb_idx = i * 3 + j;
                const std::string rp = "decoder.resblocks." + std::to_string(rb_idx) + ".";
                auto& rb = avae->resblocks[static_cast<size_t>(rb_idx)];
                for (int d = 0; d < 3; ++d) {
                    const int pad1 = ((rk[j] - 1) * rd[d]) / 2;
                    const int pad2 = (rk[j] - 1) / 2;
                    rb.convs1[d] = load_c1(rp + "convs1." + std::to_string(d), 1, pad1, rd[d]);
                    rb.convs2[d] = load_c1(rp + "convs2." + std::to_string(d), 1, pad2, 1);
                }
                for (int a = 0; a < 6; ++a) {
                    rb.acts[a] = load_act1(rp + "activations." + std::to_string(a), ch);
                }
            }
        }
        avae->act_post  = load_act1("decoder.activation_post", 8);
        avae->conv_post = load_c1("decoder.conv_post", 1, 3, 1);

        mx::eval({avae->dec_in_proj.w, avae->conv_pre.w, avae->conv_post.w});
        avae->loaded = true;
        ctx->avae = std::move(avae);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t h3_mlx_decode_audio_vae(llmoo_minimax_h3_ctx_t ctx,
                                const float* latent_32_2_t,
                                int32_t T_aud,
                                float* out_wave_2l,
                                char* err_buf, size_t err_cap) {
    try {
        if (!ctx->avae || !ctx->avae->loaded) { set_err(err_buf, err_cap, "Audio VAE not loaded"); return -1; }
        const auto& avae = *ctx->avae;
        // Input [32, 2, T_aud] -> [2, T_aud, 32] (stereo batch=2, L=T_aud, C=32)
        mx::array z(latent_32_2_t, {32, 2, T_aud}, mx::float32);
        mx::array z_blc = mx::transpose(z, {1, 2, 0});
        z_blc = mx::add(mx::multiply(z_blc, mx::reshape(avae.latents_std, {1, 1, 32})),
                        mx::reshape(avae.latents_mean, {1, 1, 32}));

        mx::array x = aud_conv1d_apply(avae.conv_pre, aud_conv1d_apply(avae.dec_in_proj, z_blc));
        mx::eval(x);

        for (int i = 0; i < 7; ++i) {
            const auto& u = avae.ups[static_cast<size_t>(i)];
            x = mx::conv_transpose1d(x, u.w, u.stride, u.padding, 1, 0, 1);
            if (u.b.has_value()) x = mx::add(x, mx::reshape(*u.b, {1, 1, u.b->shape(0)}));

            mx::array xs = mx::zeros_like(x);
            for (int j = 0; j < 3; ++j) {
                const auto& rb = avae.resblocks[static_cast<size_t>(i * 3 + j)];
                mx::array cur = x;
                for (int d = 0; d < 3; ++d) {
                    mx::array xt = aud_act1d_apply(rb.acts[2 * d + 0], cur);
                    xt = aud_conv1d_apply(rb.convs1[d], xt);
                    xt = aud_act1d_apply(rb.acts[2 * d + 1], xt);
                    xt = aud_conv1d_apply(rb.convs2[d], xt);
                    cur = mx::add(cur, xt);
                }
                xs = (j == 0) ? cur : mx::add(xs, cur);
            }
            x = mx::divide(xs, mx::array(3.0f, mx::float32));
            mx::eval(x);
        }

        x = aud_act1d_apply(avae.act_post, x);
        x = mx::clip(aud_conv1d_apply(avae.conv_post, x), mx::array(-1.0f), mx::array(1.0f)); // [2, L, 1]
        mx::array out = mx::contiguous(mx::squeeze(x, -1)); // [2, L]
        mx::eval(out);
        const size_t expected = static_cast<size_t>(T_aud) * 800;
        const size_t actual   = static_cast<size_t>(out.shape(1));
        const size_t copy_n   = std::min(expected, actual);
        const float* sp = out.data<float>();
        std::memcpy(out_wave_2l,            sp,          copy_n * sizeof(float));
        std::memcpy(out_wave_2l + expected, sp + actual, copy_n * sizeof(float));
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

void h3_mlx_memory_stats(llmoo_minimax_h3_ctx_t, double* out_alloc_gb, double* out_free_gb) {
    if (out_alloc_gb) *out_alloc_gb = static_cast<double>(mx::get_active_memory()) / 1e9;
    if (out_free_gb)  *out_free_gb  = 0.0;
}

const llmoo_minimax_h3_ops_v1 kMlxMiniMaxH3Ops = {
    LLMOO_MINIMAX_H3_OPS_ABI_VERSION,
    "MLX (Apple Metal 4 BF16 MiniMax-H3 Omni-DiT + ViT3D VAE + BigVGAN)",
    h3_mlx_create,
    h3_mlx_destroy,
    h3_mlx_load_dit,
    h3_mlx_unload_dit,
    h3_mlx_load_video_vae,
    h3_mlx_unload_video_vae,
    h3_mlx_load_audio_vae,
    h3_mlx_unload_audio_vae,
    h3_mlx_dit_sample_loop,
    h3_mlx_encode_video_keyframe,
    h3_mlx_decode_video_vae,
    h3_mlx_decode_audio_vae,
    h3_mlx_memory_stats,
};

} // namespace

extern "C" __attribute__((visibility("default"))) const llmoo_minimax_h3_ops_v1* llmoo_minimax_h3_ops_entry(void) {
    return &kMlxMiniMaxH3Ops;
}
