#include "llmoo/model/ltx25_ops_abi.hpp"

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;

namespace {

void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

struct MlxLinear {
    mx::array wt = mx::zeros({1, 1}, mx::bfloat16); // [in, out] pre-transposed for x @ wt
    std::optional<mx::array> b;
    bool present = false;

    mx::array operator()(const mx::array& x) const {
        if (b.has_value()) {
            return mx::addmm(*b, x, wt);
        }
        return mx::matmul(x, wt);
    }
};

struct MlxAdaLnSingle {
    MlxLinear lin1;
    MlxLinear lin2;
    MlxLinear proj;
    bool present = false;
};

struct MlxAttn {
    MlxLinear to_qkv; // Fused [D, 3*D] for self-attention
    MlxLinear to_kv;  // Fused [D_kv, 2*D] for cross-attention
    MlxLinear to_q, to_k, to_v, to_out, to_gate;
    mx::array q_norm = mx::zeros({1}, mx::bfloat16);
    mx::array k_norm = mx::zeros({1}, mx::bfloat16);
    int heads = 32;
    int head_dim = 128;
};

struct MlxFF {
    MlxLinear proj_in;
    MlxLinear proj_out;
};

struct MlxBlock {
    mx::array v_sst   = mx::zeros({9, 4096}, mx::bfloat16);
    mx::array v_psst  = mx::zeros({2, 4096}, mx::bfloat16);
    mx::array a_sst   = mx::zeros({9, 2048}, mx::bfloat16);
    mx::array a_psst  = mx::zeros({2, 2048}, mx::bfloat16);
    mx::array ca_v_sst = mx::zeros({5, 4096}, mx::bfloat16);
    mx::array ca_a_sst = mx::zeros({5, 2048}, mx::bfloat16);

    MlxAttn attn1, attn2;
    MlxFF   ff;
    MlxAttn audio_attn1, audio_attn2;
    MlxFF   audio_ff;
    MlxAttn a2v_attn, v2a_attn;
};

struct MlxConv3d {
    mx::array w = mx::zeros({1, 1, 1, 1, 1}, mx::bfloat16); // [C_out, kT, kH, kW, C_in]
    mx::array b = mx::zeros({1}, mx::bfloat16);
    bool present = false;
};

struct MlxConv2d {
    mx::array w = mx::zeros({1, 1, 1, 1}, mx::bfloat16); // [C_out, kH, kW, C_in]
    mx::array b = mx::zeros({1}, mx::bfloat16);
    bool present = false;
};

struct MlxVaeResBlock {
    MlxConv3d conv1;
    MlxConv3d conv2;
};

struct MlxVaeUpStage {
    bool is_upsample = false;
    int stride_t = 1, stride_h = 1, stride_w = 1;
    int out_ch_red = 1;
    MlxConv3d up_conv;
    std::vector<MlxVaeResBlock> res_blocks;
};

struct MlxUpResBlock {
    MlxConv3d conv1, conv2;
    mx::array n1_w = mx::zeros({1}, mx::bfloat16), n1_b = mx::zeros({1}, mx::bfloat16);
    mx::array n2_w = mx::zeros({1}, mx::bfloat16), n2_b = mx::zeros({1}, mx::bfloat16);
};

// Static text cross-attention KV cache when use_prompt_adaln_single == false
struct MlxPromptKvCache {
    uint64_t cache_id = 0;
    std::vector<mx::array> v_k, v_v; // [1, 32, L_txt, 128] per block
    std::vector<mx::array> a_k, a_v; // [1, 32, L_txt, 64] per block
};

mx::array strip_get(const std::unordered_map<std::string, mx::array>& m,
                    const std::string& key, bool& found) {
    auto it = m.find(key);
    if (it != m.end()) { found = true; return it->second; }
    it = m.find("model.diffusion_model." + key);
    if (it != m.end()) { found = true; return it->second; }
    found = false;
    return mx::zeros({1}, mx::bfloat16);
}

MlxLinear load_linear(const std::unordered_map<std::string, mx::array>& m, const std::string& prefix) {
    MlxLinear lin;
    bool ok = false;
    mx::array w = strip_get(m, prefix + ".weight", ok);
    if (!ok) return lin;
    lin.wt = mx::transpose(mx::astype(w, mx::bfloat16));
    bool okb = false;
    mx::array bv = strip_get(m, prefix + ".bias", okb);
    if (okb) lin.b = mx::astype(bv, mx::bfloat16);
    lin.present = true;
    return lin;
}

MlxAdaLnSingle load_adaln(const std::unordered_map<std::string, mx::array>& m, const std::string& prefix) {
    MlxAdaLnSingle a;
    a.lin1 = load_linear(m, prefix + ".emb.timestep_embedder.linear_1");
    a.lin2 = load_linear(m, prefix + ".emb.timestep_embedder.linear_2");
    a.proj = load_linear(m, prefix + ".linear");
    a.present = a.lin1.present && a.lin2.present && a.proj.present;
    return a;
}

MlxLinear load_fused_linear(const std::unordered_map<std::string, mx::array>& m,
                            const std::vector<std::string>& prefixes) {
    MlxLinear lin;
    std::vector<mx::array> wts, bs;
    bool all_bias = true;
    for (const auto& pfx : prefixes) {
        bool ok = false;
        mx::array w = strip_get(m, pfx + ".weight", ok);
        if (!ok) return MlxLinear{};
        wts.push_back(mx::transpose(mx::astype(w, mx::bfloat16)));
        bool okb = false;
        mx::array bv = strip_get(m, pfx + ".bias", okb);
        if (okb) bs.push_back(mx::astype(bv, mx::bfloat16));
        else all_bias = false;
    }
    lin.wt = mx::concatenate(wts, 1); // [in, sum(out)]
    if (all_bias && bs.size() == prefixes.size()) {
        lin.b = mx::concatenate(bs, 0);
    }
    lin.present = true;
    return lin;
}

MlxAttn load_attn(const std::unordered_map<std::string, mx::array>& m,
                  const std::string& prefix, int heads, int head_dim, bool is_self_attn) {
    MlxAttn a;
    a.heads = heads;
    a.head_dim = head_dim;
    if (is_self_attn) {
        a.to_qkv = load_fused_linear(m, {prefix + ".to_q", prefix + ".to_k", prefix + ".to_v"});
    } else {
        a.to_q  = load_linear(m, prefix + ".to_q");
        a.to_kv = load_fused_linear(m, {prefix + ".to_k", prefix + ".to_v"});
    }
    a.to_out  = load_linear(m, prefix + ".to_out.0");
    a.to_gate = load_linear(m, prefix + ".to_gate_logits");
    bool ok1 = false, ok2 = false;
    a.q_norm = mx::astype(strip_get(m, prefix + ".q_norm.weight", ok1), mx::bfloat16);
    a.k_norm = mx::astype(strip_get(m, prefix + ".k_norm.weight", ok2), mx::bfloat16);
    return a;
}

MlxConv3d load_conv3d(const std::unordered_map<std::string, mx::array>& m, const std::string& prefix) {
    MlxConv3d c;
    auto itw = m.find(prefix + ".weight");
    if (itw == m.end()) return c;
    // PyTorch [O, I, kT, kH, kW] -> MLX [O, kT, kH, kW, I]
    c.w = mx::transpose(mx::astype(itw->second, mx::bfloat16), {0, 2, 3, 4, 1});
    auto itb = m.find(prefix + ".bias");
    if (itb != m.end()) c.b = mx::astype(itb->second, mx::bfloat16);
    else c.b = mx::zeros({c.w.shape(0)}, mx::bfloat16);
    c.present = true;
    return c;
}

mx::array silu_mx(const mx::array& x) {
    return mx::multiply(x, mx::sigmoid(x));
}

mx::array gelu_approx_mx(const mx::array& x) {
    // Exact tanh-approx GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    mx::array xf = mx::astype(x, mx::float32);
    mx::array x3 = mx::multiply(mx::multiply(xf, xf), xf);
    mx::array inner = mx::multiply(mx::array(0.7978845608028654f), mx::add(xf, mx::multiply(mx::array(0.044715f), x3)));
    mx::array out = mx::multiply(mx::multiply(mx::array(0.5f), xf), mx::add(mx::array(1.0f), mx::tanh(inner)));
    return mx::astype(out, x.dtype());
}

mx::array sinusoidal_timesteps_bf16(const mx::array& t_scaled_1d) {
    // Exact PixArtAlpha Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)
    static const mx::array freqs = []() {
        std::vector<float> f(128);
        const double scale = -std::log(10000.0) / 128.0;
        for (int i = 0; i < 128; ++i) f[i] = static_cast<float>(std::exp(scale * i));
        mx::array arr(f.data(), {1, 128}, mx::float32);
        mx::eval(arr);
        return arr;
    }();
    mx::array tf = mx::reshape(mx::astype(t_scaled_1d, mx::float32), {-1, 1});
    mx::array ang = mx::multiply(tf, freqs);
    mx::array emb = mx::concatenate({mx::cos(ang), mx::sin(ang)}, -1);
    return mx::astype(emb, mx::bfloat16);
}

std::pair<mx::array, mx::array> eval_adaln(const MlxAdaLnSingle& a, const mx::array& t_scaled_1d) {
    mx::array proj = sinusoidal_timesteps_bf16(t_scaled_1d);
    mx::array emb  = a.lin2(silu_mx(a.lin1(proj)));
    mx::array mod  = a.proj(silu_mx(emb));
    return {mod, emb};
}

// Exact LTXRopeType.SPLIT on x [L, H*hd] -> returns [1, H, L, hd] ready for SDPA!
mx::array apply_split_rope_to_bhld(const mx::array& x, const mx::array& cos_hld2, const mx::array& sin_hld2,
                                   int heads, int head_dim) {
    const int L = x.shape(0);
    const int half = head_dim / 2;
    // x: [L, H, 2, half] -> transpose to [H, L, 2, half]
    mx::array xh = mx::transpose(mx::reshape(x, {L, heads, 2, half}), {1, 0, 2, 3});
    mx::array x0 = mx::squeeze(mx::slice(xh, {0, 0, 0, 0}, {heads, L, 1, half}), 2);
    mx::array x1 = mx::squeeze(mx::slice(xh, {0, 0, 1, 0}, {heads, L, 2, half}), 2);
    mx::array y0 = mx::subtract(mx::multiply(x0, cos_hld2), mx::multiply(x1, sin_hld2));
    mx::array y1 = mx::add(mx::multiply(x1, cos_hld2), mx::multiply(x0, sin_hld2));
    mx::array y  = mx::concatenate({y0, y1}, -1); // [H, L, hd]
    return mx::reshape(y, {1, heads, L, head_dim});
}

mx::array to_bhld(const mx::array& x, int heads, int head_dim) {
    const int L = x.shape(0);
    return mx::reshape(mx::transpose(mx::reshape(x, {L, heads, head_dim}), {1, 0, 2}), {1, heads, L, head_dim});
}

mx::array run_attention(const MlxAttn& attn,
                        const mx::array& x,
                        const mx::array& ctx,
                        const mx::array* q_cos, const mx::array* q_sin,
                        const mx::array* k_cos, const mx::array* k_sin,
                        const mx::array* cached_k = nullptr,
                        const mx::array* cached_v = nullptr) {
    const int Lq = x.shape(0);
    const int H  = attn.heads;
    const int D  = attn.head_dim;

    mx::array q4 = mx::zeros({1}, mx::bfloat16);
    mx::array k4 = mx::zeros({1}, mx::bfloat16);
    mx::array v4 = mx::zeros({1}, mx::bfloat16);

    if (attn.to_qkv.present && &x == &ctx && !cached_k && !cached_v) {
        auto parts = mx::split(attn.to_qkv(x), 3, -1);
        mx::array q = mx::fast::rms_norm(parts[0], attn.q_norm, 1e-6f);
        mx::array k = mx::fast::rms_norm(parts[1], attn.k_norm, 1e-6f);
        q4 = (q_cos && q_sin) ? apply_split_rope_to_bhld(q, *q_cos, *q_sin, H, D) : to_bhld(q, H, D);
        k4 = (k_cos && k_sin) ? apply_split_rope_to_bhld(k, *k_cos, *k_sin, H, D) : to_bhld(k, H, D);
        v4 = to_bhld(parts[2], H, D);
    } else {
        mx::array q = mx::fast::rms_norm(attn.to_q(x), attn.q_norm, 1e-6f);
        q4 = (q_cos && q_sin) ? apply_split_rope_to_bhld(q, *q_cos, *q_sin, H, D) : to_bhld(q, H, D);
        if (cached_k && cached_v) {
            k4 = *cached_k;
            v4 = *cached_v;
        } else if (attn.to_kv.present) {
            auto parts = mx::split(attn.to_kv(ctx), 2, -1);
            mx::array k = mx::fast::rms_norm(parts[0], attn.k_norm, 1e-6f);
            k4 = (k_cos && k_sin) ? apply_split_rope_to_bhld(k, *k_cos, *k_sin, H, D) : to_bhld(k, H, D);
            v4 = to_bhld(parts[1], H, D);
        } else {
            mx::array k = mx::fast::rms_norm(attn.to_k(ctx), attn.k_norm, 1e-6f);
            k4 = (k_cos && k_sin) ? apply_split_rope_to_bhld(k, *k_cos, *k_sin, H, D) : to_bhld(k, H, D);
            v4 = to_bhld(attn.to_v(ctx), H, D);
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    mx::array out4 = mx::fast::scaled_dot_product_attention(q4, k4, v4, scale);
    // [1, H, Lq, D] -> [Lq, H, D]
    mx::array out3 = mx::transpose(mx::squeeze(out4, 0), {1, 0, 2});
    if (attn.to_gate.present) {
        mx::array g = mx::multiply(mx::array(2.0f, mx::bfloat16), mx::sigmoid(attn.to_gate(x)));
        out3 = mx::multiply(out3, mx::reshape(g, {Lq, H, 1}));
    }
    return attn.to_out(mx::reshape(out3, {Lq, H * D}));
}

mx::array run_ff(const MlxFF& ff, const mx::array& x) {
    return ff.proj_out(gelu_approx_mx(ff.proj_in(x)));
}

// Ultra-compact 1-row or 2-row AdaLN slice (ZERO [L, 9, D] materialization!)
mx::array slice_ada(const mx::array& mod_rsd, const mx::array& sst_sd, int idx, int D,
                    const mx::array* active_mask_l1 = nullptr) {
    const int R = mod_rsd.shape(0); // 1 (no carry) or 2 (carry: row 0 = t=0, row 1 = t=sigma)
    mx::array m = mx::squeeze(mx::slice(mod_rsd, {0, idx, 0}, {R, idx + 1, D}), 1); // [R, D]
    mx::array t = mx::slice(sst_sd, {idx, 0}, {idx + 1, D});                       // [1, D]
    mx::array mt = mx::add(m, t);                                                  // [R, D] (<= 16KB!)
    if (R == 1 || !active_mask_l1) return mt;
    mx::array r0 = mx::slice(mt, {0, 0}, {1, D});
    mx::array r1 = mx::slice(mt, {1, 0}, {2, D});
    return mx::where(*active_mask_l1, r1, r0);
}

mx::array eval_adaln_compact(const MlxAdaLnSingle& a, float sigma,
                             int n_slots, int D, mx::array& out_emb, bool has_carry) {
    if (!has_carry) {
        auto [m1, e1] = eval_adaln(a, mx::array({sigma * 1000.0f}, {1}, mx::float32));
        out_emb = e1; // [1, D]
        return mx::reshape(m1, {1, n_slots, D});
    }
    auto [m2, e2] = eval_adaln(a, mx::array({0.0f, sigma * 1000.0f}, {2}, mx::float32));
    out_emb = e2; // [2, D]
    return mx::reshape(m2, {2, n_slots, D}); // ONLY 147KB instead of 669MB!
}

// CausalConv3d(causal=False): replicate 1 frame front & back along T, zero-pad 1 on H & W!
mx::array conv3d_replicate_t_zero_hw(const MlxConv3d& c, const mx::array& x_1thwc) {
    const int T = x_1thwc.shape(1);
    const int H = x_1thwc.shape(2);
    const int W = x_1thwc.shape(3);
    const int C = x_1thwc.shape(4);
    mx::array f0 = mx::slice(x_1thwc, {0, 0, 0, 0, 0}, {1, 1, H, W, C});
    mx::array fl = mx::slice(x_1thwc, {0, T - 1, 0, 0, 0}, {1, T, H, W, C});
    mx::array xp = mx::concatenate({f0, x_1thwc, fl}, 1); // [1, T+2, H, W, C]
    mx::array y  = mx::conv3d(xp, c.w, {1, 1, 1}, {0, 1, 1});
    return mx::add(y, mx::reshape(c.b, {1, 1, 1, 1, c.b.shape(0)}));
}

mx::array pixel_norm_last(const mx::array& x, float eps) {
    // x / sqrt(mean(x^2, axis=-1, keepdims=True) + eps)
    mx::array xf = mx::astype(x, mx::float32);
    mx::array ms = mx::mean(mx::multiply(xf, xf), -1, /*keepdims=*/true);
    return mx::astype(mx::multiply(xf, mx::rsqrt(mx::add(ms, mx::array(eps)))), x.dtype());
}

mx::array group_norm_32_last(const mx::array& x_1thwc, const mx::array& w, const mx::array& b, float eps = 1e-5f) {
    const int T = x_1thwc.shape(1), H = x_1thwc.shape(2), W = x_1thwc.shape(3), C = x_1thwc.shape(4);
    const int G = 32;
    const int Cg = C / G;
    // GroupNorm in PyTorch normalizes over (Cg, T, H, W) per group G!
    // Transpose [1, T, H, W, G, Cg] -> [1, G, T, H, W, Cg] -> flatten last 4 dims -> normalize
    mx::array xf = mx::astype(mx::transpose(mx::reshape(x_1thwc, {1, T, H, W, G, Cg}), {0, 4, 1, 2, 3, 5}), mx::float32);
    mx::array flat = mx::reshape(xf, {1, G, T * H * W * Cg});
    mx::array mean = mx::mean(flat, -1, true);
    mx::array diff = mx::subtract(flat, mean);
    mx::array var  = mx::mean(mx::multiply(diff, diff), -1, true);
    mx::array norm = mx::multiply(diff, mx::rsqrt(mx::add(var, mx::array(eps))));
    mx::array back = mx::reshape(mx::transpose(mx::reshape(norm, {1, G, T, H, W, Cg}), {0, 2, 3, 4, 1, 5}), {1, T, H, W, C});
    mx::array out  = mx::add(mx::multiply(mx::astype(back, x_1thwc.dtype()), mx::reshape(w, {1, 1, 1, 1, C})),
                             mx::reshape(b, {1, 1, 1, 1, C}));
    return out;
}

} // namespace

struct llmoo_ltx25_ctx {
    // DiT weights
    bool dit_loaded = false;
    int  num_layers = 48;
    float av_ca_ts_mult = 1000.0f;
    MlxLinear v_patchify, v_proj_out;
    MlxLinear a_patchify, a_proj_out;
    MlxAdaLnSingle v_adaln, a_adaln;
    MlxAdaLnSingle v_prompt_adaln, a_prompt_adaln;
    MlxAdaLnSingle av_ca_v_ss, av_ca_a_ss, av_ca_a2v_gate, av_ca_v2a_gate;
    mx::array v_head_sst = mx::zeros({2, 4096}, mx::bfloat16);
    mx::array a_head_sst = mx::zeros({2, 2048}, mx::bfloat16);
    std::optional<mx::array> keyframes_abs_pos;
    std::vector<MlxBlock> blocks;
    MlxPromptKvCache kv_cache;

    // Conv3D Video VAE decoder
    bool vae_loaded = false;
    mx::array vae_mean = mx::zeros({128}, mx::bfloat16);
    mx::array vae_std  = mx::ones({128}, mx::bfloat16);
    MlxConv3d vae_conv_in, vae_conv_out;
    std::vector<MlxVaeUpStage> vae_stages;

    // Spatial Latent Upsampler x2
    bool up_loaded = false;
    MlxConv3d up_init_conv, up_final_conv;
    mx::array up_init_nw = mx::zeros({1024}, mx::bfloat16), up_init_nb = mx::zeros({1024}, mx::bfloat16);
    std::vector<MlxUpResBlock> up_pre_res, up_post_res;
    MlxConv2d up_ps_conv;
};

namespace {

llmoo_ltx25_ctx_t mlx_create(int32_t, char* err_buf, size_t err_cap) {
    try {
        if (!mx::metal::is_available()) {
            set_err(err_buf, err_cap, "MLX Metal GPU is not available");
            return nullptr;
        }
        // Cap MLX dead-buffer cache to 4 GB so Metal allocator stays fast across multi-clip chains!
        mx::set_cache_limit(4ULL * 1024 * 1024 * 1024);
        return new llmoo_ltx25_ctx();
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

void mlx_destroy(llmoo_ltx25_ctx_t ctx) {
    delete ctx;
}

int32_t mlx_load_dit(llmoo_ltx25_ctx_t ctx, const char* dit_path, char* err_buf, size_t err_cap) {
    try {
        auto [tensors, meta] = mx::load_safetensors(dit_path);
        ctx->num_layers = 48;
        ctx->av_ca_ts_mult = 1000.0f;
        if (auto it = meta.find("config"); it != meta.end()) {
            auto j = nlohmann::json::parse(it->second, nullptr, false);
            if (j.is_object() && j.contains("transformer")) {
                const auto& tc = j["transformer"];
                ctx->num_layers = tc.value("num_layers", 48);
                ctx->av_ca_ts_mult = tc.value("av_ca_timestep_scale_multiplier", 1000.0f);
            }
        }

        ctx->v_patchify = load_linear(tensors, "patchify_proj");
        ctx->v_proj_out = load_linear(tensors, "proj_out");
        ctx->a_patchify = load_linear(tensors, "audio_patchify_proj");
        ctx->a_proj_out = load_linear(tensors, "audio_proj_out");
        ctx->v_adaln        = load_adaln(tensors, "adaln_single");
        ctx->a_adaln        = load_adaln(tensors, "audio_adaln_single");
        ctx->v_prompt_adaln = load_adaln(tensors, "prompt_adaln_single");
        ctx->a_prompt_adaln = load_adaln(tensors, "audio_prompt_adaln_single");
        ctx->av_ca_v_ss     = load_adaln(tensors, "av_ca_video_scale_shift_adaln_single");
        ctx->av_ca_a_ss     = load_adaln(tensors, "av_ca_audio_scale_shift_adaln_single");
        ctx->av_ca_a2v_gate = load_adaln(tensors, "av_ca_a2v_gate_adaln_single");
        ctx->av_ca_v2a_gate = load_adaln(tensors, "av_ca_v2a_gate_adaln_single");

        bool ok = false;
        ctx->v_head_sst = mx::astype(strip_get(tensors, "scale_shift_table", ok), mx::bfloat16);
        ctx->a_head_sst = mx::astype(strip_get(tensors, "audio_scale_shift_table", ok), mx::bfloat16);
        mx::array kf = strip_get(tensors, "keyframes_abs_pos_embedding", ok);
        if (ok) ctx->keyframes_abs_pos = mx::astype(kf, mx::bfloat16);

        ctx->blocks.clear();
        ctx->blocks.resize(static_cast<size_t>(ctx->num_layers));
        for (int l = 0; l < ctx->num_layers; ++l) {
            const std::string p = "transformer_blocks." + std::to_string(l) + ".";
            auto& b = ctx->blocks[static_cast<size_t>(l)];
            b.v_sst    = mx::astype(strip_get(tensors, p + "scale_shift_table", ok), mx::bfloat16);
            b.v_psst   = mx::astype(strip_get(tensors, p + "prompt_scale_shift_table", ok), mx::bfloat16);
            b.a_sst    = mx::astype(strip_get(tensors, p + "audio_scale_shift_table", ok), mx::bfloat16);
            b.a_psst   = mx::astype(strip_get(tensors, p + "audio_prompt_scale_shift_table", ok), mx::bfloat16);
            b.ca_v_sst = mx::astype(strip_get(tensors, p + "scale_shift_table_a2v_ca_video", ok), mx::bfloat16);
            b.ca_a_sst = mx::astype(strip_get(tensors, p + "scale_shift_table_a2v_ca_audio", ok), mx::bfloat16);

            b.attn1 = load_attn(tensors, p + "attn1", 32, 128, true);
            b.attn2 = load_attn(tensors, p + "attn2", 32, 128, false);
            b.ff.proj_in  = load_linear(tensors, p + "ff.net.0.proj");
            b.ff.proj_out = load_linear(tensors, p + "ff.net.2");

            b.audio_attn1 = load_attn(tensors, p + "audio_attn1", 32, 64, true);
            b.audio_attn2 = load_attn(tensors, p + "audio_attn2", 32, 64, false);
            b.audio_ff.proj_in  = load_linear(tensors, p + "audio_ff.net.0.proj");
            b.audio_ff.proj_out = load_linear(tensors, p + "audio_ff.net.2");

            b.a2v_attn = load_attn(tensors, p + "audio_to_video_attn", 32, 64, false);
            b.v2a_attn = load_attn(tensors, p + "video_to_audio_attn", 32, 64, false);
        }

        // Materialize fused & transposed weights once on GPU unified memory
        std::vector<mx::array> to_eval = {
            ctx->v_patchify.wt, ctx->v_proj_out.wt, ctx->a_patchify.wt, ctx->a_proj_out.wt,
            ctx->v_head_sst, ctx->a_head_sst,
        };
        for (auto& b : ctx->blocks) {
            to_eval.push_back(b.attn1.to_qkv.wt);
            to_eval.push_back(b.attn2.to_kv.wt);
            to_eval.push_back(b.audio_attn1.to_qkv.wt);
            to_eval.push_back(b.audio_attn2.to_kv.wt);
            to_eval.push_back(b.a2v_attn.to_kv.wt);
            to_eval.push_back(b.v2a_attn.to_kv.wt);
            to_eval.push_back(b.ff.proj_in.wt);
        }
        mx::eval(to_eval);
        mx::clear_cache();
        ctx->dit_loaded = true;
        ctx->kv_cache = MlxPromptKvCache{};
        std::fprintf(stderr, "[llmoo-ltx25/mlx] Loaded %d-layer LTX-2.5 AV-DiT (FusedQKV + 2-Row AdaLN, prompt_adaln=%d, keyframes_emb=%d)\n",
                     ctx->num_layers, ctx->v_prompt_adaln.present ? 1 : 0,
                     ctx->keyframes_abs_pos.has_value() ? 1 : 0);
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t mlx_load_video_vae(llmoo_ltx25_ctx_t ctx, const char* vae_path, char* err_buf, size_t err_cap) {
    try {
        auto [tensors, meta] = mx::load_safetensors(vae_path);
        ctx->vae_mean = mx::astype(tensors.at("per_channel_statistics.mean-of-means"), mx::bfloat16);
        ctx->vae_std  = mx::astype(tensors.at("per_channel_statistics.std-of-means"), mx::bfloat16);
        ctx->vae_conv_in  = load_conv3d(tensors, "decoder.conv_in.conv");
        ctx->vae_conv_out = load_conv3d(tensors, "decoder.conv_out.conv");

        // Parse reversed decoder_blocks from safetensors metadata (or exact LTX-2.5 default)
        ctx->vae_stages.clear();
        nlohmann::json dec_blocks;
        if (auto it = meta.find("config"); it != meta.end()) {
            auto j = nlohmann::json::parse(it->second, nullptr, false);
            if (j.is_object() && j.contains("vae") && j["vae"].contains("decoder_blocks")) {
                dec_blocks = j["vae"]["decoder_blocks"];
            }
        }
        if (!dec_blocks.is_array() || dec_blocks.empty()) {
            dec_blocks = nlohmann::json::parse(R"([
                ["res_x", {"num_layers": 4}], ["compress_space", {"multiplier": 2}],
                ["res_x", {"num_layers": 6}], ["compress_time", {"multiplier": 2}],
                ["res_x", {"num_layers": 4}], ["compress_all", {"multiplier": 1}],
                ["res_x", {"num_layers": 2}], ["compress_all", {"multiplier": 2}],
                ["res_x", {"num_layers": 2}]
            ])");
        }
        const int n_stages = static_cast<int>(dec_blocks.size());
        for (int si = 0; si < n_stages; ++si) {
            const auto& entry = dec_blocks[static_cast<size_t>(n_stages - 1 - si)];
            const std::string btype = entry[0].get<std::string>();
            const auto& bcfg = entry[1];
            const std::string pfx = "decoder.up_blocks." + std::to_string(si) + ".";
            MlxVaeUpStage st;
            if (btype == "res_x") {
                const int nl = bcfg.is_number_integer() ? bcfg.get<int>() : bcfg.value("num_layers", 2);
                st.is_upsample = false;
                for (int r = 0; r < nl; ++r) {
                    MlxVaeResBlock rb;
                    const std::string rp = pfx + "res_blocks." + std::to_string(r) + ".";
                    rb.conv1 = load_conv3d(tensors, rp + "conv1.conv");
                    rb.conv2 = load_conv3d(tensors, rp + "conv2.conv");
                    st.res_blocks.push_back(std::move(rb));
                }
            } else {
                st.is_upsample = true;
                st.out_ch_red = bcfg.is_object() ? bcfg.value("multiplier", 1) : 1;
                if (btype == "compress_all") { st.stride_t = 2; st.stride_h = 2; st.stride_w = 2; }
                else if (btype == "compress_time") { st.stride_t = 2; st.stride_h = 1; st.stride_w = 1; }
                else if (btype == "compress_space") { st.stride_t = 1; st.stride_h = 2; st.stride_w = 2; }
                st.up_conv = load_conv3d(tensors, pfx + "conv.conv");
            }
            ctx->vae_stages.push_back(std::move(st));
        }
        mx::eval({ctx->vae_mean, ctx->vae_std, ctx->vae_conv_in.w, ctx->vae_conv_out.w});
        ctx->vae_loaded = true;
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t mlx_load_upsampler(llmoo_ltx25_ctx_t ctx, const char* up_path, char* err_buf, size_t err_cap) {
    try {
        auto [tensors, meta] = mx::load_safetensors(up_path);
        ctx->up_init_conv  = load_conv3d(tensors, "initial_conv");
        ctx->up_final_conv = load_conv3d(tensors, "final_conv");
        ctx->up_init_nw = mx::astype(tensors.at("initial_norm.weight"), mx::bfloat16);
        ctx->up_init_nb = mx::astype(tensors.at("initial_norm.bias"), mx::bfloat16);

        auto load_res_list = [&](const std::string& pfx) {
            std::vector<MlxUpResBlock> res;
            for (int i = 0; i < 4; ++i) {
                const std::string rp = pfx + "." + std::to_string(i) + ".";
                MlxUpResBlock r;
                r.conv1 = load_conv3d(tensors, rp + "conv1");
                r.conv2 = load_conv3d(tensors, rp + "conv2");
                r.n1_w  = mx::astype(tensors.at(rp + "norm1.weight"), mx::bfloat16);
                r.n1_b  = mx::astype(tensors.at(rp + "norm1.bias"), mx::bfloat16);
                r.n2_w  = mx::astype(tensors.at(rp + "norm2.weight"), mx::bfloat16);
                r.n2_b  = mx::astype(tensors.at(rp + "norm2.bias"), mx::bfloat16);
                res.push_back(std::move(r));
            }
            return res;
        };
        ctx->up_pre_res  = load_res_list("res_blocks");
        ctx->up_post_res = load_res_list("post_upsample_res_blocks");

        // upsampler.0 is Conv2d [4096, 1024, 3, 3] -> MLX [4096, 3, 3, 1024]
        ctx->up_ps_conv.w = mx::transpose(mx::astype(tensors.at("upsampler.0.weight"), mx::bfloat16), {0, 2, 3, 1});
        ctx->up_ps_conv.b = mx::astype(tensors.at("upsampler.0.bias"), mx::bfloat16);
        ctx->up_ps_conv.present = true;

        mx::eval({ctx->up_init_conv.w, ctx->up_final_conv.w, ctx->up_ps_conv.w});
        ctx->up_loaded = true;
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t mlx_load_audio_vae(llmoo_ltx25_ctx_t, const char*, char*, size_t) { return 0; }
int32_t mlx_load_text_encoder(llmoo_ltx25_ctx_t, const char*, char*, size_t) { return 0; }

// Internal GPU-only DiT forward step (all inputs/outputs are mx::array BF16 on GPU)
std::pair<mx::array, mx::array> dit_forward_gpu(
    llmoo_ltx25_ctx* ctx,
    const mx::array& v_lat_bf16, const mx::array& v_ts_f32, float v_sigma, int first_frame_toks,
    const mx::array& v_cos, const mx::array& v_sin,
    const mx::array& v_xcos, const mx::array& v_xsin,
    const mx::array& v_ctx_bf16,
    const mx::array& a_lat_bf16, const mx::array& a_ts_f32, float a_sigma,
    const mx::array& a_cos, const mx::array& a_sin,
    const mx::array& a_xcos, const mx::array& a_xsin,
    const mx::array& a_ctx_bf16,
    uint64_t prompt_cache_id) {

    const int Lv = v_lat_bf16.shape(0);
    const int La = a_lat_bf16.shape(0);
    const int Lt = v_ctx_bf16.shape(0);

    // 1. Patchify projections
    mx::array vx = ctx->v_patchify(v_lat_bf16);
    if (ctx->keyframes_abs_pos.has_value() && first_frame_toks > 0 && first_frame_toks <= Lv) {
        mx::array kf_add = mx::concatenate({
            mx::broadcast_to(*ctx->keyframes_abs_pos, {first_frame_toks, 4096}),
            mx::zeros({Lv - first_frame_toks, 4096}, mx::bfloat16)
        }, 0);
        vx = mx::add(vx, kf_add);
    }
    mx::array ax = ctx->a_patchify(a_lat_bf16);

    // 2. Ultra-Compact 1-Row / 2-Row Timestep AdaLN (ZERO [L, 9, D] materialization!)
    mx::array v_active = mx::reshape(mx::greater(v_ts_f32, mx::array(0.0f)), {Lv, 1});
    mx::array a_active = mx::reshape(mx::greater(a_ts_f32, mx::array(0.0f)), {La, 1});
    mx::array v_has_zero = mx::any(mx::logical_not(v_active));
    mx::array a_has_zero = mx::any(mx::logical_not(a_active));
    mx::eval({v_has_zero, a_has_zero});
    const bool v_carry = v_has_zero.item<bool>();
    const bool a_carry = a_has_zero.item<bool>();
    const mx::array* v_act_ptr = v_carry ? &v_active : nullptr;
    const mx::array* a_act_ptr = a_carry ? &a_active : nullptr;

    mx::array v_emb = mx::zeros({1, 4096}, mx::bfloat16);
    mx::array v_mod = eval_adaln_compact(ctx->v_adaln, v_sigma, 9, 4096, v_emb, v_carry);

    mx::array a_emb = mx::zeros({1, 2048}, mx::bfloat16);
    mx::array a_mod = eval_adaln_compact(ctx->a_adaln, a_sigma, 9, 2048, a_emb, a_carry);

    std::optional<mx::array> v_pmod, a_pmod;
    if (ctx->v_prompt_adaln.present) {
        auto [pm, _] = eval_adaln(ctx->v_prompt_adaln, mx::array({v_sigma * 1000.0f}, {1}, mx::float32));
        v_pmod = mx::reshape(pm, {2, 4096});
    }
    if (ctx->a_prompt_adaln.present) {
        auto [pm, _] = eval_adaln(ctx->a_prompt_adaln, mx::array({a_sigma * 1000.0f}, {1}, mx::float32));
        a_pmod = mx::reshape(pm, {2, 2048});
    }

    mx::array _v1 = mx::zeros({1, 4096}, mx::bfloat16);
    mx::array v_ca_ss = eval_adaln_compact(ctx->av_ca_v_ss, v_sigma, 4, 4096, _v1, v_carry);
    mx::array _a1 = mx::zeros({1, 2048}, mx::bfloat16);
    mx::array a_ca_ss = eval_adaln_compact(ctx->av_ca_a_ss, a_sigma, 4, 2048, _a1, a_carry);

    auto [v_a2v_g, _g1] = eval_adaln(ctx->av_ca_a2v_gate, mx::array({a_sigma * ctx->av_ca_ts_mult}, {1}, mx::float32));
    auto [a_v2a_g, _g2] = eval_adaln(ctx->av_ca_v2a_gate, mx::array({v_sigma * ctx->av_ca_ts_mult}, {1}, mx::float32));

    // Populate static text KV cache when prompt_adaln_single is absent (LTX-2.5 KV-cacheable checkpoints!)
    const bool use_static_kv = (!ctx->v_prompt_adaln.present && !ctx->a_prompt_adaln.present && prompt_cache_id != 0);
    if (use_static_kv && ctx->kv_cache.cache_id != prompt_cache_id) {
        ctx->kv_cache.cache_id = prompt_cache_id;
        ctx->kv_cache.v_k.clear(); ctx->kv_cache.v_v.clear();
        ctx->kv_cache.a_k.clear(); ctx->kv_cache.a_v.clear();
        ctx->kv_cache.v_k.reserve(ctx->blocks.size());
        ctx->kv_cache.v_v.reserve(ctx->blocks.size());
        ctx->kv_cache.a_k.reserve(ctx->blocks.size());
        ctx->kv_cache.a_v.reserve(ctx->blocks.size());
        mx::array one_bf(1.0f, mx::bfloat16);
        for (const auto& blk : ctx->blocks) {
            mx::array v_sh = mx::slice(blk.v_psst, {0, 0}, {1, 4096});
            mx::array v_sc = mx::slice(blk.v_psst, {1, 0}, {2, 4096});
            mx::array v_ehs = mx::add(mx::multiply(v_ctx_bf16, mx::add(one_bf, v_sc)), v_sh);
            auto vp = mx::split(blk.attn2.to_kv(v_ehs), 2, -1);
            ctx->kv_cache.v_k.push_back(to_bhld(mx::fast::rms_norm(vp[0], blk.attn2.k_norm, 1e-6f), 32, 128));
            ctx->kv_cache.v_v.push_back(to_bhld(vp[1], 32, 128));

            mx::array a_sh = mx::slice(blk.a_psst, {0, 0}, {1, 2048});
            mx::array a_sc = mx::slice(blk.a_psst, {1, 0}, {2, 2048});
            mx::array a_ehs = mx::add(mx::multiply(a_ctx_bf16, mx::add(one_bf, a_sc)), a_sh);
            auto ap = mx::split(blk.audio_attn2.to_kv(a_ehs), 2, -1);
            ctx->kv_cache.a_k.push_back(to_bhld(mx::fast::rms_norm(ap[0], blk.audio_attn2.k_norm, 1e-6f), 32, 64));
            ctx->kv_cache.a_v.push_back(to_bhld(ap[1], 32, 64));
        }
        mx::eval(ctx->kv_cache.v_k);
        mx::eval(ctx->kv_cache.v_v);
        mx::eval(ctx->kv_cache.a_k);
        mx::eval(ctx->kv_cache.a_v);
    }

    const mx::array one_bf(1.0f, mx::bfloat16);
    for (int l = 0; l < ctx->num_layers; ++l) {
        const auto& b = ctx->blocks[static_cast<size_t>(l)];

        // 1. Video Self-Attention
        {
            mx::array sh = slice_ada(v_mod, b.v_sst, 0, 4096, v_act_ptr);
            mx::array sc = slice_ada(v_mod, b.v_sst, 1, 4096, v_act_ptr);
            mx::array gt = slice_ada(v_mod, b.v_sst, 2, 4096, v_act_ptr);
            mx::array h  = mx::add(mx::multiply(mx::fast::rms_norm(vx, std::nullopt, 1e-6f), mx::add(one_bf, sc)), sh);
            mx::array y  = run_attention(b.attn1, h, h, &v_cos, &v_sin, &v_cos, &v_sin);
            vx = mx::add(vx, mx::multiply(y, gt));
        }

        // 2. Video Text Cross-Attention (with AdaLN)
        {
            mx::array sh_q = slice_ada(v_mod, b.v_sst, 6, 4096, v_act_ptr);
            mx::array sc_q = slice_ada(v_mod, b.v_sst, 7, 4096, v_act_ptr);
            mx::array gt_q = slice_ada(v_mod, b.v_sst, 8, 4096, v_act_ptr);
            mx::array q_in = mx::add(mx::multiply(mx::fast::rms_norm(vx, std::nullopt, 1e-6f), mx::add(one_bf, sc_q)), sh_q);
            mx::array y = use_static_kv
                ? run_attention(b.attn2, q_in, v_ctx_bf16, nullptr, nullptr, nullptr, nullptr,
                                &ctx->kv_cache.v_k[static_cast<size_t>(l)],
                                &ctx->kv_cache.v_v[static_cast<size_t>(l)])
                : [&]() {
                    mx::array kv_m = v_pmod.has_value() ? mx::add(b.v_psst, *v_pmod) : b.v_psst;
                    mx::array sh_kv = mx::slice(kv_m, {0, 0}, {1, 4096});
                    mx::array sc_kv = mx::slice(kv_m, {1, 0}, {2, 4096});
                    mx::array kv_in = mx::add(mx::multiply(v_ctx_bf16, mx::add(one_bf, sc_kv)), sh_kv);
                    return run_attention(b.attn2, q_in, kv_in, nullptr, nullptr, nullptr, nullptr);
                }();
            vx = mx::add(vx, mx::multiply(y, gt_q));
        }

        // 3. Audio Self-Attention
        {
            mx::array sh = slice_ada(a_mod, b.a_sst, 0, 2048, a_act_ptr);
            mx::array sc = slice_ada(a_mod, b.a_sst, 1, 2048, a_act_ptr);
            mx::array gt = slice_ada(a_mod, b.a_sst, 2, 2048, a_act_ptr);
            mx::array h  = mx::add(mx::multiply(mx::fast::rms_norm(ax, std::nullopt, 1e-6f), mx::add(one_bf, sc)), sh);
            mx::array y  = run_attention(b.audio_attn1, h, h, &a_cos, &a_sin, &a_cos, &a_sin);
            ax = mx::add(ax, mx::multiply(y, gt));
        }

        // 4. Audio Text Cross-Attention (with AdaLN)
        {
            mx::array sh_q = slice_ada(a_mod, b.a_sst, 6, 2048, a_act_ptr);
            mx::array sc_q = slice_ada(a_mod, b.a_sst, 7, 2048, a_act_ptr);
            mx::array gt_q = slice_ada(a_mod, b.a_sst, 8, 2048, a_act_ptr);
            mx::array q_in = mx::add(mx::multiply(mx::fast::rms_norm(ax, std::nullopt, 1e-6f), mx::add(one_bf, sc_q)), sh_q);
            mx::array y = use_static_kv
                ? run_attention(b.audio_attn2, q_in, a_ctx_bf16, nullptr, nullptr, nullptr, nullptr,
                                &ctx->kv_cache.a_k[static_cast<size_t>(l)],
                                &ctx->kv_cache.a_v[static_cast<size_t>(l)])
                : [&]() {
                    mx::array kv_m = a_pmod.has_value() ? mx::add(b.a_psst, *a_pmod) : b.a_psst;
                    mx::array sh_kv = mx::slice(kv_m, {0, 0}, {1, 2048});
                    mx::array sc_kv = mx::slice(kv_m, {1, 0}, {2, 2048});
                    mx::array kv_in = mx::add(mx::multiply(a_ctx_bf16, mx::add(one_bf, sc_kv)), sh_kv);
                    return run_attention(b.audio_attn2, q_in, kv_in, nullptr, nullptr, nullptr, nullptr);
                }();
            ax = mx::add(ax, mx::multiply(y, gt_q));
        }

        // 5. Bidirectional Audio <-> Video Cross-Attention (using pre-AV snapshot!)
        {
            mx::array vx_pre = vx;
            mx::array ax_pre = ax;
            mx::array vx_rn  = mx::fast::rms_norm(vx_pre, std::nullopt, 1e-6f);
            mx::array ax_rn  = mx::fast::rms_norm(ax_pre, std::nullopt, 1e-6f);

            // A2V: Q=video, KV=audio (Note: scale is row 0, shift is row 1, gate is row 4!)
            mx::array v_sc0 = slice_ada(v_ca_ss, b.ca_v_sst, 0, 4096, v_act_ptr);
            mx::array v_sh0 = slice_ada(v_ca_ss, b.ca_v_sst, 1, 4096, v_act_ptr);
            mx::array a_sc0 = slice_ada(a_ca_ss, b.ca_a_sst, 0, 2048, a_act_ptr);
            mx::array a_sh0 = slice_ada(a_ca_ss, b.ca_a_sst, 1, 2048, a_act_ptr);
            mx::array g_a2v = mx::add(mx::slice(b.ca_v_sst, {4, 0}, {5, 4096}), v_a2v_g);
            mx::array q_a2v = mx::add(mx::multiply(vx_rn, mx::add(one_bf, v_sc0)), v_sh0);
            mx::array k_a2v = mx::add(mx::multiply(ax_rn, mx::add(one_bf, a_sc0)), a_sh0);
            vx = mx::add(vx, mx::multiply(run_attention(b.a2v_attn, q_a2v, k_a2v, &v_xcos, &v_xsin, &a_xcos, &a_xsin), g_a2v));

            // V2A: Q=audio, KV=video (scale is row 2, shift is row 3, gate is row 4!)
            mx::array a_sc2 = slice_ada(a_ca_ss, b.ca_a_sst, 2, 2048, a_act_ptr);
            mx::array a_sh2 = slice_ada(a_ca_ss, b.ca_a_sst, 3, 2048, a_act_ptr);
            mx::array v_sc2 = slice_ada(v_ca_ss, b.ca_v_sst, 2, 4096, v_act_ptr);
            mx::array v_sh2 = slice_ada(v_ca_ss, b.ca_v_sst, 3, 4096, v_act_ptr);
            mx::array g_v2a = mx::add(mx::slice(b.ca_a_sst, {4, 0}, {5, 2048}), a_v2a_g);
            mx::array q_v2a = mx::add(mx::multiply(ax_rn, mx::add(one_bf, a_sc2)), a_sh2);
            mx::array k_v2a = mx::add(mx::multiply(vx_rn, mx::add(one_bf, v_sc2)), v_sh2);
            ax = mx::add(ax, mx::multiply(run_attention(b.v2a_attn, q_v2a, k_v2a, &a_xcos, &a_xsin, &v_xcos, &v_xsin), g_v2a));
        }

        // 6. Video FFN
        {
            mx::array sh = slice_ada(v_mod, b.v_sst, 3, 4096, v_act_ptr);
            mx::array sc = slice_ada(v_mod, b.v_sst, 4, 4096, v_act_ptr);
            mx::array gt = slice_ada(v_mod, b.v_sst, 5, 4096, v_act_ptr);
            mx::array h  = mx::add(mx::multiply(mx::fast::rms_norm(vx, std::nullopt, 1e-6f), mx::add(one_bf, sc)), sh);
            vx = mx::add(vx, mx::multiply(run_ff(b.ff, h), gt));
        }

        // 7. Audio FFN
        {
            mx::array sh = slice_ada(a_mod, b.a_sst, 3, 2048, a_act_ptr);
            mx::array sc = slice_ada(a_mod, b.a_sst, 4, 2048, a_act_ptr);
            mx::array gt = slice_ada(a_mod, b.a_sst, 5, 2048, a_act_ptr);
            mx::array h  = mx::add(mx::multiply(mx::fast::rms_norm(ax, std::nullopt, 1e-6f), mx::add(one_bf, sc)), sh);
            ax = mx::add(ax, mx::multiply(run_ff(b.audio_ff, h), gt));
        }

        // Periodic eval every 4 blocks to bound MLX graph & intermediate memory cleanly
        if ((l & 3) == 3) {
            mx::eval({vx, ax});
        }
    }

    // Output Heads (weightless LayerNorm + Compact 1/2-Row AdaLN + proj_out)
    auto expand_emb = [](const mx::array& emb_rd, const mx::array* act_l1, int D) -> mx::array {
        if (emb_rd.shape(0) == 1 || !act_l1) return emb_rd;
        mx::array r0 = mx::slice(emb_rd, {0, 0}, {1, D});
        mx::array r1 = mx::slice(emb_rd, {1, 0}, {2, D});
        return mx::where(*act_l1, r1, r0);
    };
    mx::array v_emb_l = expand_emb(v_emb, v_act_ptr, 4096);
    mx::array v_h_sh = mx::add(v_emb_l, mx::slice(ctx->v_head_sst, {0, 0}, {1, 4096}));
    mx::array v_h_sc = mx::add(v_emb_l, mx::slice(ctx->v_head_sst, {1, 0}, {2, 4096}));
    mx::array v_out  = ctx->v_proj_out(mx::add(mx::multiply(mx::fast::layer_norm(vx, std::nullopt, std::nullopt, 1e-6f),
                                                            mx::add(one_bf, v_h_sc)), v_h_sh));

    mx::array a_emb_l = expand_emb(a_emb, a_act_ptr, 2048);
    mx::array a_h_sh = mx::add(a_emb_l, mx::slice(ctx->a_head_sst, {0, 0}, {1, 2048}));
    mx::array a_h_sc = mx::add(a_emb_l, mx::slice(ctx->a_head_sst, {1, 0}, {2, 2048}));
    mx::array a_out  = ctx->a_proj_out(mx::add(mx::multiply(mx::fast::layer_norm(ax, std::nullopt, std::nullopt, 1e-6f),
                                                            mx::add(one_bf, a_h_sc)), a_h_sh));
    return {v_out, a_out};
}

int32_t mlx_dit_step(llmoo_ltx25_ctx_t ctx, const llmoo_ltx25_step_params_t* p, char* err_buf, size_t err_cap) {
    try {
        mx::array v_lat  = mx::astype(mx::array(p->v_lat, {p->l_vid, 128}, mx::float32), mx::bfloat16);
        mx::array v_ts   = mx::array(p->v_timesteps, {p->l_vid}, mx::float32);
        mx::array v_cos  = mx::astype(mx::array(p->v_cos, {32, p->l_vid, 64}, mx::float32), mx::bfloat16);
        mx::array v_sin  = mx::astype(mx::array(p->v_sin, {32, p->l_vid, 64}, mx::float32), mx::bfloat16);
        mx::array v_xcos = mx::astype(mx::array(p->v_cross_cos, {32, p->l_vid, 32}, mx::float32), mx::bfloat16);
        mx::array v_xsin = mx::astype(mx::array(p->v_cross_sin, {32, p->l_vid, 32}, mx::float32), mx::bfloat16);
        mx::array v_ctx  = mx::astype(mx::array(p->v_ctx, {p->l_txt, 4096}, mx::float32), mx::bfloat16);

        mx::array a_lat  = mx::astype(mx::array(p->a_lat, {p->l_aud, 128}, mx::float32), mx::bfloat16);
        mx::array a_ts   = mx::array(p->a_timesteps, {p->l_aud}, mx::float32);
        mx::array a_cos  = mx::astype(mx::array(p->a_cos, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_sin  = mx::astype(mx::array(p->a_sin, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_xcos = mx::astype(mx::array(p->a_cross_cos, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_xsin = mx::astype(mx::array(p->a_cross_sin, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_ctx  = mx::astype(mx::array(p->a_ctx, {p->l_txt, 2048}, mx::float32), mx::bfloat16);

        auto [vv, av] = dit_forward_gpu(
            ctx, v_lat, v_ts, p->v_sigma, p->first_frame_toks,
            v_cos, v_sin, v_xcos, v_xsin, v_ctx,
            a_lat, a_ts, p->a_sigma,
            a_cos, a_sin, a_xcos, a_xsin, a_ctx, p->prompt_cache_id);

        mx::array vv_f32 = mx::contiguous(mx::astype(vv, mx::float32));
        mx::array av_f32 = mx::contiguous(mx::astype(av, mx::float32));
        mx::eval({vv_f32, av_f32});
        std::memcpy(p->out_v_vel, vv_f32.data<float>(), static_cast<size_t>(p->l_vid) * 128 * sizeof(float));
        std::memcpy(p->out_a_vel, av_f32.data<float>(), static_cast<size_t>(p->l_aud) * 128 * sizeof(float));
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t mlx_dit_euler_loop(llmoo_ltx25_ctx_t ctx, const llmoo_ltx25_loop_params_t* p, char* err_buf, size_t err_cap) {
    try {
        mx::array v_lat   = mx::astype(mx::array(p->v_lat, {p->l_vid, 128}, mx::float32), mx::bfloat16);
        mx::array v_clean = mx::astype(mx::array(p->v_clean, {p->l_vid, 128}, mx::float32), mx::bfloat16);
        mx::array v_mask  = mx::array(p->v_mask, {p->l_vid}, mx::float32);
        mx::array v_m2    = mx::reshape(v_mask, {p->l_vid, 1});
        mx::array v_cos   = mx::astype(mx::array(p->v_cos, {32, p->l_vid, 64}, mx::float32), mx::bfloat16);
        mx::array v_sin   = mx::astype(mx::array(p->v_sin, {32, p->l_vid, 64}, mx::float32), mx::bfloat16);
        mx::array v_xcos  = mx::astype(mx::array(p->v_cross_cos, {32, p->l_vid, 32}, mx::float32), mx::bfloat16);
        mx::array v_xsin  = mx::astype(mx::array(p->v_cross_sin, {32, p->l_vid, 32}, mx::float32), mx::bfloat16);
        mx::array v_ctx   = mx::astype(mx::array(p->v_ctx, {p->l_txt, 4096}, mx::float32), mx::bfloat16);

        mx::array a_lat   = mx::astype(mx::array(p->a_lat, {p->l_aud, 128}, mx::float32), mx::bfloat16);
        mx::array a_clean = mx::astype(mx::array(p->a_clean, {p->l_aud, 128}, mx::float32), mx::bfloat16);
        mx::array a_mask  = mx::array(p->a_mask, {p->l_aud}, mx::float32);
        mx::array a_m2    = mx::reshape(a_mask, {p->l_aud, 1});
        mx::array a_cos   = mx::astype(mx::array(p->a_cos, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_sin   = mx::astype(mx::array(p->a_sin, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_xcos  = mx::astype(mx::array(p->a_cross_cos, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_xsin  = mx::astype(mx::array(p->a_cross_sin, {32, p->l_aud, 32}, mx::float32), mx::bfloat16);
        mx::array a_ctx   = mx::astype(mx::array(p->a_ctx, {p->l_txt, 2048}, mx::float32), mx::bfloat16);

        mx::eval({v_lat, v_clean, v_cos, v_sin, v_xcos, v_xsin, v_ctx, a_lat, a_clean, a_cos, a_sin, a_ctx});

        auto euler_update = [](const mx::array& sample, const mx::array& vel,
                               const mx::array& clean, const mx::array& m2,
                               float sigma, float sigma_next) -> mx::array {
            // Exact X0Model + post_process_latent + EulerDiffusionStep:
            //   denoised = to_denoised(sample, vel, sigma * m2)
            //   denoised = denoised * m2 + clean * (1 - m2)
            //   v_eff = (sample - denoised) / sigma
            //   sample_next = sample + v_eff * (sigma_next - sigma)
            mx::array s_f = mx::astype(sample, mx::float32);
            mx::array v_f = mx::astype(vel, mx::float32);
            mx::array c_f = mx::astype(clean, mx::float32);
            mx::array t_tok = mx::multiply(mx::array(sigma), m2);
            mx::array x0 = mx::astype(mx::subtract(s_f, mx::multiply(v_f, t_tok)), mx::bfloat16);
            mx::array x0_f = mx::astype(x0, mx::float32);
            mx::array x0_post = mx::add(mx::multiply(x0_f, m2), mx::multiply(c_f, mx::subtract(mx::array(1.0f), m2)));
            mx::array v_eff = mx::divide(mx::subtract(s_f, x0_post), mx::array(sigma));
            mx::array next_f = mx::add(s_f, mx::multiply(v_eff, mx::array(sigma_next - sigma)));
            return mx::astype(next_f, mx::bfloat16);
        };

        for (int s = 0; s < p->num_steps; ++s) {
            const float sig = p->sigmas[s];
            const float sig_next = p->sigmas[s + 1];
            mx::array v_ts = mx::multiply(v_mask, mx::array(sig));
            mx::array a_ts = mx::multiply(a_mask, mx::array(sig));
            auto [vv, av] = dit_forward_gpu(
                ctx, v_lat, v_ts, sig, p->first_frame_toks,
                v_cos, v_sin, v_xcos, v_xsin, v_ctx,
                a_lat, a_ts, sig,
                a_cos, a_sin, a_xcos, a_xsin, a_ctx, p->prompt_cache_id);

            v_lat = euler_update(v_lat, vv, v_clean, v_m2, sig, sig_next);
            a_lat = euler_update(a_lat, av, a_clean, a_m2, sig, sig_next);
            mx::eval({v_lat, a_lat});
        }

        mx::array v_out = mx::contiguous(mx::astype(v_lat, mx::float32));
        mx::array a_out = mx::contiguous(mx::astype(a_lat, mx::float32));
        mx::eval({v_out, a_out});
        std::memcpy(p->v_lat, v_out.data<float>(), static_cast<size_t>(p->l_vid) * 128 * sizeof(float));
        std::memcpy(p->a_lat, a_out.data<float>(), static_cast<size_t>(p->l_aud) * 128 * sizeof(float));
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

int32_t mlx_upsample_video_latent(llmoo_ltx25_ctx_t ctx,
                                  const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                                  float* out_ncthw, char* err_buf, size_t err_cap) {
    try {
        // [128, T, H, W] -> [1, T, H, W, 128]
        mx::array x = mx::transpose(mx::astype(mx::array(in_ncthw, {1, 128, T, H, W}, mx::float32), mx::bfloat16), {0, 2, 3, 4, 1});
        mx::array m = mx::reshape(ctx->vae_mean, {1, 1, 1, 1, 128});
        mx::array s = mx::reshape(ctx->vae_std,  {1, 1, 1, 1, 128});
        // un_normalize
        x = mx::add(mx::multiply(x, s), m);

        // LatentUpsampler forward (standard zero-padded 3D convs, GroupNorm(32), SiLU)
        auto conv3d_z = [](const MlxConv3d& c, const mx::array& inp) {
            return mx::add(mx::conv3d(inp, c.w, {1, 1, 1}, {1, 1, 1}),
                           mx::reshape(c.b, {1, 1, 1, 1, c.b.shape(0)}));
        };
        auto run_res = [&](const MlxUpResBlock& r, const mx::array& inp) {
            mx::array h = silu_mx(group_norm_32_last(conv3d_z(r.conv1, inp), r.n1_w, r.n1_b));
            h = group_norm_32_last(conv3d_z(r.conv2, h), r.n2_w, r.n2_b);
            return silu_mx(mx::add(h, inp));
        };

        x = silu_mx(group_norm_32_last(conv3d_z(ctx->up_init_conv, x), ctx->up_init_nw, ctx->up_init_nb));
        for (const auto& rb : ctx->up_pre_res) { x = run_res(rb, x); mx::eval(x); }

        // Spatial 2x PixelShuffleND(2): [1, T, H, W, 1024] -> [T, H, W, 1024] -> Conv2d -> [T, H, W, 4096]
        mx::array x2d = mx::reshape(x, {T, H, W, 1024});
        x2d = mx::add(mx::conv2d(x2d, ctx->up_ps_conv.w, {1, 1}, {1, 1}),
                      mx::reshape(ctx->up_ps_conv.b, {1, 1, 1, 4096}));
        // PixelShuffleND(2): (c, p1=2, p2=2) in channel dim -> (H*p1, W*p2, c)
        x2d = mx::reshape(x2d, {T, H, W, 1024, 2, 2});
        x2d = mx::transpose(x2d, {0, 1, 4, 2, 5, 3}); // [T, H, 2, W, 2, 1024]
        x = mx::reshape(x2d, {1, T, H * 2, W * 2, 1024});
        mx::eval(x);

        for (const auto& rb : ctx->up_post_res) { x = run_res(rb, x); mx::eval(x); }
        x = conv3d_z(ctx->up_final_conv, x);

        // re-normalize
        x = mx::divide(mx::subtract(x, m), s);
        // [1, T, 2H, 2W, 128] -> contiguous [128, T, 2H, 2W] float32 (CRITICAL: mx::transpose is strided!)
        mx::array out = mx::contiguous(mx::astype(mx::transpose(mx::squeeze(x, 0), {3, 0, 1, 2}), mx::float32));
        mx::eval(out);
        std::memcpy(out_ncthw, out.data<float>(), static_cast<size_t>(128) * T * (H * 2) * (W * 2) * sizeof(float));
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

mx::array decode_vae_chunk_mlx(llmoo_ltx25_ctx* ctx, const mx::array& lat_1thwc) {
    mx::array m = mx::reshape(ctx->vae_mean, {1, 1, 1, 1, 128});
    mx::array s = mx::reshape(ctx->vae_std,  {1, 1, 1, 1, 128});
    mx::array x = mx::add(mx::multiply(lat_1thwc, s), m);
    x = conv3d_replicate_t_zero_hw(ctx->vae_conv_in, x);

    for (const auto& st : ctx->vae_stages) {
        if (!st.is_upsample) {
            for (const auto& rb : st.res_blocks) {
                mx::array h = silu_mx(pixel_norm_last(x, 1e-8f));
                h = conv3d_replicate_t_zero_hw(rb.conv1, h);
                h = silu_mx(pixel_norm_last(h, 1e-8f));
                h = conv3d_replicate_t_zero_hw(rb.conv2, h);
                x = mx::add(x, h);
                mx::eval(x);
            }
        } else {
            x = conv3d_replicate_t_zero_hw(st.up_conv, x);
            const int T  = x.shape(1), H = x.shape(2), W = x.shape(3), Ctot = x.shape(4);
            const int pt = st.stride_t, ph = st.stride_h, pw = st.stride_w;
            const int Cout = Ctot / (pt * ph * pw);
            // DepthToSpaceUpsample: "b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)"
            x = mx::reshape(x, {1, T, H, W, Cout, pt, ph, pw});
            x = mx::transpose(x, {0, 1, 5, 2, 6, 3, 7, 4}); // [1, T, pt, H, ph, W, pw, Cout]
            x = mx::reshape(x, {1, T * pt, H * ph, W * pw, Cout});
            if (pt == 2) {
                x = mx::slice(x, {0, 1, 0, 0, 0}, {1, T * pt, H * ph, W * pw, Cout});
            }
            mx::eval(x);
        }
    }

    x = silu_mx(pixel_norm_last(x, 1e-8f));
    x = conv3d_replicate_t_zero_hw(ctx->vae_conv_out, x); // [1, F, H/4, W/4, 48]
    const int F = x.shape(1), H4 = x.shape(2), W4 = x.shape(3);
    // Exact LTX unpatchify(4, 1): "b (c p r q) f h w -> b c (f p) (h q) (w r)" (r=W sub, q=H sub!)
    x = mx::reshape(x, {F, H4, W4, 3, 4, 4});   // [F, H4, W4, c=3, r=4, q=4]
    x = mx::transpose(x, {0, 1, 5, 2, 4, 3});   // [F, H4, q=4, W4, r=4, c=3]
    x = mx::reshape(x, {F, H4 * 4, W4 * 4, 3});
    // clamp((x + 1) * 0.5, 0, 1)
    mx::array rgb = mx::contiguous(mx::clip(mx::multiply(mx::add(mx::astype(x, mx::float32), mx::array(1.0f)), mx::array(0.5f)),
                             mx::array(0.0f), mx::array(1.0f)));
    mx::eval(rgb);
    return rgb;
}

int32_t mlx_decode_video_vae(llmoo_ltx25_ctx_t ctx,
                             const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                             float* out_rgb_fhwc, char* err_buf, size_t err_cap) {
    try {
        mx::array full = mx::transpose(
            mx::astype(mx::array(in_ncthw, {1, 128, T, H, W}, mx::float32), mx::bfloat16),
            {0, 2, 3, 4, 1}); // [1, T, H, W, 128]

        const int out_F = 8 * (T - 1) + 1;
        const int out_H = H * 32;
        const int out_W = W * 32;
        const size_t frame_elems = static_cast<size_t>(out_H) * out_W * 3;

        // Decode with exact LTX-2.5 TileSizeConfig.default() temporal tiling (tile_T=10, overlap=3)
        // Exact map_temporal_slice: tile [t0, t1) -> pixel frames [t0*8, 1 + (t1-1)*8)
        if (T <= 10) {
            mx::array rgb = decode_vae_chunk_mlx(ctx, full);
            std::memcpy(out_rgb_fhwc, rgb.data<float>(), static_cast<size_t>(out_F) * frame_elems * sizeof(float));
            mx::clear_cache();
            return 0;
        }

        std::vector<float> accum(static_cast<size_t>(out_F) * frame_elems, 0.0f);
        std::vector<float> wsum(static_cast<size_t>(out_F), 0.0f);
        const int tile_t = 10;
        const int ov_t   = 3;
        const int step_t = tile_t - ov_t; // 7
        for (int t0 = 0; t0 < T; t0 += step_t) {
            int t1 = std::min(T, t0 + tile_t);
            if (t1 == T && t1 - t0 < 4 && t0 > 0) t0 = std::max(0, T - tile_t);
            mx::array sub = mx::slice(full, {0, t0, 0, 0, 0}, {1, t1, H, W, 128});
            mx::array rgb = decode_vae_chunk_mlx(ctx, sub);
            const int sub_F = rgb.shape(0);
            const float* src = rgb.data<float>();
            const int dst_f0 = t0 * 8;
            const int fade_l = (t0 > 0) ? (1 + (ov_t - 1) * 8) : 0;
            const int fade_r = (t1 < T) ? (ov_t * 8) : 0;

            for (int fi = 0; fi < sub_F; ++fi) {
                const int gf = dst_f0 + fi;
                if (gf < 0 || gf >= out_F) continue;
                float wt = 1.0f;
                if (fade_l > 0 && fi < fade_l) wt = std::min(wt, static_cast<float>(fi + 1) / static_cast<float>(fade_l + 1));
                if (fade_r > 0 && fi >= sub_F - fade_r) wt = std::min(wt, static_cast<float>(sub_F - fi) / static_cast<float>(fade_r + 1));
                float* dp = accum.data() + static_cast<size_t>(gf) * frame_elems;
                const float* sp = src + static_cast<size_t>(fi) * frame_elems;
                for (size_t k = 0; k < frame_elems; ++k) dp[k] += wt * sp[k];
                wsum[static_cast<size_t>(gf)] += wt;
            }
            mx::clear_cache();
            if (t1 >= T) break;
        }
        for (int gf = 0; gf < out_F; ++gf) {
            const float inv = (wsum[gf] > 0.0f) ? (1.0f / wsum[gf]) : 1.0f;
            float* dp = out_rgb_fhwc + static_cast<size_t>(gf) * frame_elems;
            const float* sp = accum.data() + static_cast<size_t>(gf) * frame_elems;
            for (size_t k = 0; k < frame_elems; ++k) dp[k] = sp[k] * inv;
        }
        mx::clear_cache();
        return 0;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return -1;
    }
}

void mlx_memory_stats(llmoo_ltx25_ctx_t, double* out_alloc_gb, double* out_free_gb) {
    if (out_alloc_gb) *out_alloc_gb = static_cast<double>(mx::get_active_memory()) / 1e9;
    if (out_free_gb)  *out_free_gb  = 0.0;
}

const llmoo_ltx25_ops_v1 kMlxLtx25Ops = {
    LLMOO_LTX25_OPS_ABI_VERSION,
    "MLX (Apple Metal 4 BF16)",
    mlx_create,
    mlx_destroy,
    mlx_load_dit,
    mlx_load_video_vae,
    mlx_load_upsampler,
    mlx_load_audio_vae,
    mlx_load_text_encoder,
    mlx_dit_step,
    mlx_dit_euler_loop,
    mlx_upsample_video_latent,
    mlx_decode_video_vae,
    nullptr,
    mlx_memory_stats,
};

} // namespace

extern "C" __attribute__((visibility("default"))) const llmoo_ltx25_ops_v1* llmoo_ltx25_ops_entry(void) {
    return &kMlxLtx25Ops;
}
