#include <gtest/gtest.h>

#include "llmoo/backend/backend.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/oom/compiler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::string arch_root_dir() {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / "arch").string();
#else
    return "arch";
#endif
}

std::vector<float> make_rand(size_t n, uint64_t seed, float scale = 0.5f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

llmoo::io::RawTensorData make_f32_weight(const std::string& name,
                                         std::vector<int64_t> dims,
                                         const std::vector<float>& vals) {
    llmoo::io::RawTensorData t;
    t.name  = name;
    t.dims  = std::move(dims);
    t.dtype = llmoo::DType::F32;
    t.bytes.resize(vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    return t;
}

struct DiffMetrics {
    float  max_abs = 0.0f;
    double cosine  = 1.0;
};

DiffMetrics compute_diff(const std::vector<float>& a, const std::vector<float>& b) {
    DiffMetrics m;
    if (a.size() != b.size() || a.empty()) {
        m.max_abs = 1e9f;
        m.cosine  = -1.0;
        return m;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m.max_abs) m.max_abs = d;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    m.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return m;
}

bool run_oom_graph(const std::string&                                        backend_name,
                   const std::string&                                        oom_src,
                   const llmoo::io::ParsedModel&                             pm,
                   const std::unordered_map<std::string, std::vector<float>>& in_slots,
                   std::vector<float>&                                       out_logits,
                   std::string*                                              out_err = nullptr,
                   double*                                                   out_ms  = nullptr,
                   int                                                       bench_iters = 0) {
    auto be = llmoo::create_backend(backend_name);
    if (!be) {
        if (out_err) *out_err = "Failed to create backend: " + backend_name;
        return false;
    }
    llmoo::ModelConfig cfg;
    llmoo::VocabData vocab;
    llmoo::TensorShapeMap shapes;
    if (!be->load_parsed_model(pm, cfg, vocab, shapes)) {
        if (out_err) *out_err = "load_parsed_model failed on " + backend_name;
        return false;
    }
    llmoo::ModelIR ir;
    std::string cerr;
    if (!llmoo::oom::compile_oom_to_ir(oom_src, cfg, shapes, ir, &cerr, arch_root_dir())) {
        if (out_err) *out_err = "compile_oom_to_ir failed: " + cerr;
        return false;
    }
    llmoo::CompiledIR cir;
    if (!llmoo::compile_ir(ir, cfg, shapes, be->capabilities(), cir, &cerr)) {
        if (out_err) *out_err = "compile_ir failed: " + cerr;
        return false;
    }
    cir.prefill_last_token_slice_op = -1;
    if (!be->init_caches(cir)) {
        if (out_err) *out_err = "init_caches failed";
        return false;
    }
    const int n_ops = static_cast<int>(cir.ir.ops.size());
    std::unordered_map<std::string, std::vector<float>> out_slots;
    if (!be->execute_subgraph(cir, 0, n_ops, {}, 0, in_slots, out_slots)) {
        if (out_err) *out_err = "execute_subgraph failed on " + backend_name;
        return false;
    }
    out_logits = std::move(out_slots["logits"]);

    if (bench_iters > 0 && out_ms) {
        for (int w = 0; w < 2; ++w) {
            std::unordered_map<std::string, std::vector<float>> tmp_out;
            if (!be->execute_subgraph(cir, 0, n_ops, {}, 0, in_slots, tmp_out)) return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < bench_iters; ++it) {
            std::unordered_map<std::string, std::vector<float>> tmp_out;
            if (!be->execute_subgraph(cir, 0, n_ops, {}, 0, in_slots, tmp_out)) return false;
        }
        auto t1 = std::chrono::steady_clock::now();
        *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(bench_iters);
    }
    return true;
}

std::vector<std::string> test_backends() {
    std::vector<std::string> bs = {"cpu"};
    if (auto mlx = llmoo::create_backend("mlx")) {
        if (std::string(mlx->name()).find("MLX") != std::string::npos ||
            std::string(mlx->name()).find("mlx") != std::string::npos) {
            bs.push_back("mlx");
        }
    }
    return bs;
}

// ============================================================================
// Ground-Truth Pure C++ Reference Math for Calibrated .oom Blocks
// ============================================================================

std::vector<float> ref_snake_beta1d(const std::vector<float>& x,
                                    int                       L,
                                    int                       C,
                                    const std::vector<float>& alpha,
                                    const std::vector<float>& beta,
                                    const std::vector<float>& up_f,
                                    const std::vector<float>& down_f) {
    const int K     = static_cast<int>(up_f.size());
    const int pad_u = K / 2 - 1;
    const int trim  = K + K / 4;
    const int Lp    = L + 2 * pad_u;

    std::vector<float> xp(static_cast<size_t>(Lp) * C);
    for (int i = 0; i < Lp; ++i) {
        const int si = std::clamp(i - pad_u, 0, L - 1);
        std::memcpy(xp.data() + static_cast<size_t>(i) * C,
                    x.data() + static_cast<size_t>(si) * C,
                    static_cast<size_t>(C) * sizeof(float));
    }

    const int Lup = (Lp - 1) * 2 + K;
    std::vector<float> up(static_cast<size_t>(Lup) * C, 0.0f);
    for (int i = 0; i < Lp; ++i) {
        for (int k = 0; k < K; ++k) {
            const int o = i * 2 + k;
            const float fk = 2.0f * up_f[static_cast<size_t>(k)];
            for (int c = 0; c < C; ++c) {
                up[static_cast<size_t>(o) * C + c] += xp[static_cast<size_t>(i) * C + c] * fk;
            }
        }
    }

    const int Lu = Lup - 2 * trim;
    std::vector<float> act(static_cast<size_t>(Lu) * C);
    for (int t = 0; t < Lu; ++t) {
        for (int c = 0; c < C; ++c) {
            const float u = up[static_cast<size_t>(t + trim) * C + c];
            const float a = std::exp(alpha[static_cast<size_t>(c)]);
            const float b = std::exp(beta[static_cast<size_t>(c)]) + 1e-9f;
            const float s = std::sin(u * a);
            act[static_cast<size_t>(t) * C + c] = u + (s * s) / b;
        }
    }

    const int pd_l = K / 2 - 1;
    const int pd_r = K / 2;
    const int Lap  = Lu + pd_l + pd_r;
    std::vector<float> ap(static_cast<size_t>(Lap) * C);
    for (int i = 0; i < Lap; ++i) {
        const int si = std::clamp(i - pd_l, 0, Lu - 1);
        std::memcpy(ap.data() + static_cast<size_t>(i) * C,
                    act.data() + static_cast<size_t>(si) * C,
                    static_cast<size_t>(C) * sizeof(float));
    }

    const int Lout = (Lap - K) / 2 + 1;
    std::vector<float> out(static_cast<size_t>(Lout) * C, 0.0f);
    for (int o = 0; o < Lout; ++o) {
        for (int k = 0; k < K; ++k) {
            const float fk = down_f[static_cast<size_t>(k)];
            for (int c = 0; c < C; ++c) {
                out[static_cast<size_t>(o) * C + c] += ap[static_cast<size_t>(o * 2 + k) * C + c] * fk;
            }
        }
    }
    return out;
}

std::vector<float> ref_adaln_gate(const std::vector<float>& x,
                                  int                       S,
                                  int                       D,
                                  const std::vector<float>& mod,
                                  const std::vector<float>& sst,
                                  const std::vector<float>& idx) {
    std::vector<float> out(static_cast<size_t>(S) * D);
    for (int s = 0; s < S; ++s) {
        const int r = static_cast<int>(std::llround(idx[static_cast<size_t>(s)]));
        for (int d = 0; d < D; ++d) {
            const float shift = mod[static_cast<size_t>(r) * 6u * D + 0u * D + d] + sst[0u * D + d];
            const float scale = mod[static_cast<size_t>(r) * 6u * D + 1u * D + d] + sst[1u * D + d];
            const float gate  = mod[static_cast<size_t>(r) * 6u * D + 2u * D + d] + sst[2u * D + d];
            const float h     = x[static_cast<size_t>(s) * D + d] * (1.0f + scale) + shift;
            out[static_cast<size_t>(s) * D + d] = h * gate;
        }
    }
    return out;
}

std::vector<float> ref_apply_rope(const std::vector<float>& x,
                                  const std::vector<float>& c,
                                  const std::vector<float>& s,
                                  int                       S,
                                  int                       H,
                                  int                       hd,
                                  int                       cos_cols,
                                  float                     rotary,
                                  bool                      interleaved) {
    const int rot_dim  = static_cast<int>(std::round(static_cast<double>(hd) * rotary));
    const int half     = rot_dim / 2;
    const bool per_hd  = (cos_cols == H * half);
    std::vector<float> out = x;
    for (int t = 0; t < S; ++t) {
        for (int h = 0; h < H; ++h) {
            const float* xr = x.data() + (static_cast<size_t>(t) * H + h) * hd;
            float*       yr = out.data() + (static_cast<size_t>(t) * H + h) * hd;
            const size_t cs_base = static_cast<size_t>(t) * cos_cols + (per_hd ? static_cast<size_t>(h) * half : 0u);
            for (int k = 0; k < half; ++k) {
                const float cv = c[cs_base + k];
                const float sv = s[cs_base + k];
                if (interleaved) {
                    const float x0 = xr[2 * k];
                    const float x1 = xr[2 * k + 1];
                    yr[2 * k]     = x0 * cv - x1 * sv;
                    yr[2 * k + 1] = x0 * sv + x1 * cv;
                } else {
                    const float x0 = xr[k];
                    const float x1 = xr[k + half];
                    yr[k]        = x0 * cv - x1 * sv;
                    yr[k + half] = x1 * cv + x0 * sv;
                }
            }
        }
    }
    return out;
}

std::vector<float> ref_depth_to_space_3d(const std::vector<float>& x,
                                         int T, int H, int W, int c_out,
                                         int ut, int uh, int uw, int drop_t,
                                         const std::string& mode) {
    const int c_in  = c_out * ut * uh * uw;
    const int T_out = T * ut - drop_t;
    const int H_out = H * uh;
    const int W_out = W * uw;
    std::vector<float> out(static_cast<size_t>(T_out) * H_out * W_out * c_out);
    for (int ot = 0; ot < T_out; ++ot) {
        const int tf = ot + drop_t;
        const int it = tf / ut, dt = tf % ut;
        for (int oh = 0; oh < H_out; ++oh) {
            const int ih = oh / uh, dh = oh % uh;
            for (int ow = 0; ow < W_out; ++ow) {
                const int iw = ow / uw, dw = ow % uw;
                for (int oc = 0; oc < c_out; ++oc) {
                    int ic = 0;
                    if (mode == "ltx_unpatchify") {
                        ic = ((oc * ut + dt) * uw + dw) * uh + dh;
                    } else if (mode == "spatial_first") {
                        ic = ((dt * uh + dh) * uw + dw) * c_out + oc;
                    } else {
                        ic = ((oc * ut + dt) * uh + dh) * uw + dw;
                    }
                    out[(((static_cast<size_t>(ot) * H_out + oh) * W_out + ow) * c_out) + oc] =
                        x[(((static_cast<size_t>(it) * H + ih) * W + iw) * c_in) + ic];
                }
            }
        }
    }
    return out;
}

int reflect_idx(int idx, int n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0)  idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return idx;
}

std::vector<float> ref_conv3d_padded(const std::vector<float>& x,
                                     int T, int H, int W, int Cin,
                                     const std::vector<float>& w,
                                     const std::vector<float>& b,
                                     int Cout, int kT, int kH, int kW,
                                     int st, int sh, int sw,
                                     int pt0, int pt1, int t_mode,
                                     int ph0, int ph1, int pw0, int pw1, int hw_mode) {
    // mode: 0 = constant zero, 1 = replicate, 2 = reflect
    const int Tp = T + pt0 + pt1;
    const int Hp = H + ph0 + ph1;
    const int Wp = W + pw0 + pw1;
    std::vector<float> xp(static_cast<size_t>(Tp) * Hp * Wp * Cin, 0.0f);
    for (int it = 0; it < Tp; ++it) {
        int rt = it - pt0;
        if (rt < 0 || rt >= T) {
            if (t_mode == 0) continue;
            rt = (t_mode == 1) ? std::clamp(rt, 0, T - 1) : reflect_idx(rt, T);
        }
        for (int ih = 0; ih < Hp; ++ih) {
            int rh = ih - ph0;
            if (rh < 0 || rh >= H) {
                if (hw_mode == 0) continue;
                rh = (hw_mode == 1) ? std::clamp(rh, 0, H - 1) : reflect_idx(rh, H);
            }
            for (int iw = 0; iw < Wp; ++iw) {
                int rw = iw - pw0;
                if (rw < 0 || rw >= W) {
                    if (hw_mode == 0) continue;
                    rw = (hw_mode == 1) ? std::clamp(rw, 0, W - 1) : reflect_idx(rw, W);
                }
                std::memcpy(xp.data() + ((static_cast<size_t>(it) * Hp + ih) * Wp + iw) * Cin,
                            x.data() + ((static_cast<size_t>(rt) * H + rh) * W + rw) * Cin,
                            static_cast<size_t>(Cin) * sizeof(float));
            }
        }
    }

    const int To = (Tp - kT) / st + 1;
    const int Ho = (Hp - kH) / sh + 1;
    const int Wo = (Wp - kW) / sw + 1;
    std::vector<float> out(static_cast<size_t>(To) * Ho * Wo * Cout, 0.0f);
    for (int ot = 0; ot < To; ++ot) {
        for (int oh = 0; oh < Ho; ++oh) {
            for (int ow = 0; ow < Wo; ++ow) {
                for (int co = 0; co < Cout; ++co) {
                    double acc = b[static_cast<size_t>(co)];
                    for (int kt = 0; kt < kT; ++kt) {
                        for (int kh = 0; kh < kH; ++kh) {
                            for (int kw = 0; kw < kW; ++kw) {
                                const float* xptr = xp.data() + ((static_cast<size_t>(ot * st + kt) * Hp + (oh * sh + kh)) * Wp + (ow * sw + kw)) * Cin;
                                const float* wptr = w.data() + (((static_cast<size_t>(co) * kT + kt) * kH + kh) * kW + kw) * Cin;
                                for (int ci = 0; ci < Cin; ++ci) acc += static_cast<double>(xptr[ci]) * static_cast<double>(wptr[ci]);
                            }
                        }
                    }
                    out[((static_cast<size_t>(ot) * Ho + oh) * Wo + ow) * Cout + co] = static_cast<float>(acc);
                }
            }
        }
    }
    return out;
}

} // namespace

// ============================================================================
// Phase 2A — Exact Accuracy Calibration: .oom Compositions vs Ground-Truth Math
// ============================================================================

TEST(OomOpCompositionCalibration, SnakeBeta1dExactParity) {
    const int L = 16, C = 16, K = 12;
    const auto alpha = make_rand(C, 1, 0.3f);
    const auto beta  = make_rand(C, 2, 0.3f);
    const auto up_f  = make_rand(K, 3, 0.2f);
    const auto dn_f  = make_rand(K, 4, 0.2f);

    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "cal_snake";
    pm.cfg.set("n_embd", C);
    pm.tensors.push_back(make_f32_weight("act.alpha", {C}, alpha));
    pm.tensors.push_back(make_f32_weight("act.beta", {C}, beta));
    pm.tensors.push_back(make_f32_weight("upsample.filter", {K, 1, 1}, up_f));
    pm.tensors.push_back(make_f32_weight("downsample.lowpass.filter", {K, 1, 1}, dn_f));

    const std::string composed_oom = R"(
@arch("cal_snake")
import "blocks/snake_beta1d.oom" as snake_beta1d;
fn arch(cfg: Config) -> Arch {
    let c = cfg.int("n_embd", 16);
    block act: snake_beta1d("");
}
fn forward(a: Arch, x: f32[.., a.c]) -> f32[.., a.c] {
    return x >> a.act(channels=a.c);
}
)";

    const auto x_in = make_rand(static_cast<size_t>(L) * C, 10, 1.0f);
    const auto y_ref = ref_snake_beta1d(x_in, L, C, alpha, beta, up_f, dn_f);

    std::unordered_map<std::string, std::vector<float>> in_slots;
    in_slots["inputs"] = x_in;

    for (const auto& bk : test_backends()) {
        std::vector<float> y_new;
        std::string err;
        ASSERT_TRUE(run_oom_graph(bk, composed_oom, pm, in_slots, y_new, &err)) << bk << " composed: " << err;
        auto m = compute_diff(y_ref, y_new);
        std::fprintf(stderr, "[cal][%s] SnakeBeta1d: max_abs=%.3e cos=%.8f\n", bk.c_str(), m.max_abs, m.cosine);
        EXPECT_LT(m.max_abs, 1e-5f) << bk;
        EXPECT_GT(m.cosine, 0.999999) << bk;
    }
}

TEST(OomOpCompositionCalibration, AdaLnModulateAndGateScaleExactParity) {
    const int S = 12, D = 32, R = 2;
    const auto sst = make_rand(6u * D, 20, 0.4f);
    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "cal_adaln";
    pm.cfg.set("n_embd", D);
    pm.tensors.push_back(make_f32_weight("scale_shift_table", {6, D}, sst));

    const std::string composed_oom = R"(
@arch("cal_adaln")
import "blocks/adaln_modulate.oom" as adaln;
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 32);
    block mod_blk: adaln("");
}
fn forward(a: Arch, x: f32[.., a.d], mod: f32[.., 6 * a.d], idx: f32[.., 1]) -> f32[.., a.d] {
    let h = x >> a.mod_blk(mod, idx, dim=a.d, scale_off=1, shift_off=0);
    return h >> a.mod_blk(mod, idx, dim=a.d, scale_off=2, gate_only=true);
}
)";

    const auto x_in = make_rand(static_cast<size_t>(S) * D, 21, 1.0f);
    const auto mod  = make_rand(static_cast<size_t>(R) * 6u * D, 22, 0.5f);
    std::vector<float> idx(static_cast<size_t>(S));
    for (int i = 0; i < S; ++i) idx[static_cast<size_t>(i)] = static_cast<float>(i % R);
    const auto y_ref = ref_adaln_gate(x_in, S, D, mod, sst, idx);

    std::unordered_map<std::string, std::vector<float>> in_slots;
    in_slots["inputs"] = x_in;
    in_slots["mod"]    = mod;
    in_slots["idx"]    = idx;

    for (const auto& bk : test_backends()) {
        std::vector<float> y_new;
        std::string err;
        ASSERT_TRUE(run_oom_graph(bk, composed_oom, pm, in_slots, y_new, &err)) << bk << " composed: " << err;
        auto m = compute_diff(y_ref, y_new);
        std::fprintf(stderr, "[cal][%s] AdaLN+GateScale: max_abs=%.3e cos=%.8f\n", bk.c_str(), m.max_abs, m.cosine);
        EXPECT_LT(m.max_abs, 1e-5f) << bk;
        EXPECT_GT(m.cosine, 0.999999) << bk;
    }
}

TEST(OomOpCompositionCalibration, ApplyRopeAllModesExactParity) {
    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "cal_rope";
    pm.cfg.set("n_embd", 128);
    pm.tensors.push_back(make_f32_weight("dummy", {1}, {1.0f}));

    struct Case {
        const char* name;
        int         H, hd, cos_cols;
        float       rotary;
        bool        interleaved;
    };
    const Case cases[] = {
        {"per_head_split", 4, 32, 4 * 16, 1.0f,  false},
        {"shared_partial", 4, 32, 12,     0.75f, false},
        {"interleaved",    4, 32, 16,     1.0f,  true},
    };
    const int S = 10;

    for (const auto& tc : cases) {
        const std::string composed_oom =
            "@arch(\"cal_rope\")\n"
            "import \"blocks/apply_rope.oom\" as rope_apply;\n"
            "fn arch(cfg: Config) -> Arch { let d = " + std::to_string(tc.H * tc.hd) + "; }\n"
            "fn forward(a: Arch, x: f32[.., a.d], c: f32[.., " + std::to_string(tc.cos_cols) + "], s: f32[.., " + std::to_string(tc.cos_cols) + "]) -> f32[.., a.d] {\n"
            "    return x >> rope_apply(c, s, head_dim=" + std::to_string(tc.hd) + ", n_head=" + std::to_string(tc.H) +
            ", rotary=" + std::to_string(tc.rotary) + ", interleaved=" + (tc.interleaved ? "true" : "false") + ");\n"
            "}\n";

        const auto x_in = make_rand(static_cast<size_t>(S) * tc.H * tc.hd, 30, 1.0f);
        auto ang = make_rand(static_cast<size_t>(S) * tc.cos_cols, 31, 3.14f);
        std::vector<float> cv(ang.size()), sv(ang.size());
        for (size_t i = 0; i < ang.size(); ++i) { cv[i] = std::cos(ang[i]); sv[i] = std::sin(ang[i]); }
        const auto y_ref = ref_apply_rope(x_in, cv, sv, S, tc.H, tc.hd, tc.cos_cols, tc.rotary, tc.interleaved);

        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"] = x_in;
        in_slots["c"]      = cv;
        in_slots["s"]      = sv;

        for (const auto& bk : test_backends()) {
            std::vector<float> y_new;
            std::string err;
            ASSERT_TRUE(run_oom_graph(bk, composed_oom, pm, in_slots, y_new, &err)) << bk << " " << tc.name << " composed: " << err;
            auto m = compute_diff(y_ref, y_new);
            std::fprintf(stderr, "[cal][%s] ApplyRoPE(%s): max_abs=%.3e cos=%.8f\n", bk.c_str(), tc.name, m.max_abs, m.cosine);
            EXPECT_LT(m.max_abs, 1e-5f) << bk << " " << tc.name;
            EXPECT_GT(m.cosine, 0.999999) << bk << " " << tc.name;
        }
    }
}

TEST(OomOpCompositionCalibration, DepthToSpace3dAllModesExactParity) {
    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "cal_d2s";
    pm.tensors.push_back(make_f32_weight("dummy", {1}, {1.0f}));

    struct Case {
        const char* name;
        const char* mode;
        int T, H, W, c_out, ut, uh, uw, drop_t;
    };
    const Case cases[] = {
        {"crd_drop1",      "crd",            3, 2, 2, 4, 2, 2, 2, 1},
        {"ltx_unpatchify", "ltx_unpatchify", 2, 2, 3, 3, 1, 4, 4, 0},
        {"spatial_first",  "spatial_first",  2, 2, 2, 3, 2, 2, 2, 0},
    };

    for (const auto& tc : cases) {
        const int c_in = tc.c_out * tc.ut * tc.uh * tc.uw;
        const std::string composed_oom =
            "@arch(\"cal_d2s\")\n"
            "import \"blocks/depth_to_space_3d.oom\" as d2s3d;\n"
            "fn arch(cfg: Config) -> Arch { let ci = " + std::to_string(c_in) + "; let co = " + std::to_string(tc.c_out) + "; }\n"
            "fn forward(a: Arch, x: f32[.., a.ci]) -> f32[.., a.co] {\n"
            "    return x >> d2s3d(c_out=a.co, up_t=" + std::to_string(tc.ut) + ", up_h=" + std::to_string(tc.uh) +
            ", up_w=" + std::to_string(tc.uw) + ", drop_t=" + std::to_string(tc.drop_t) +
            ", mode=\"" + tc.mode + "\");\n"
            "}\n";

        const auto x_in = make_rand(static_cast<size_t>(tc.T) * tc.H * tc.W * c_in, 40, 1.0f);
        const auto y_ref = ref_depth_to_space_3d(x_in, tc.T, tc.H, tc.W, tc.c_out, tc.ut, tc.uh, tc.uw, tc.drop_t, tc.mode);

        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"]     = x_in;
        in_slots["__grid_thw"] = {static_cast<float>(tc.T), static_cast<float>(tc.H), static_cast<float>(tc.W)};

        for (const auto& bk : test_backends()) {
            std::vector<float> y_new;
            std::string err;
            ASSERT_TRUE(run_oom_graph(bk, composed_oom, pm, in_slots, y_new, &err)) << bk << " " << tc.name << " composed: " << err;
            auto m = compute_diff(y_ref, y_new);
            std::fprintf(stderr, "[cal][%s] DepthToSpace3D(%s): max_abs=%.3e cos=%.8f\n", bk.c_str(), tc.name, m.max_abs, m.cosine);
            EXPECT_EQ(y_ref.size(), y_new.size());
            EXPECT_LT(m.max_abs, 1e-6f) << bk << " " << tc.name;
        }
    }
}

TEST(OomOpCompositionCalibration, Conv3dExplicitPadModesExactParity) {
    const int T = 3, H = 4, W = 4, Cin = 4, Cout = 6;
    const auto w = make_rand(static_cast<size_t>(Cout) * 27 * Cin, 50, 0.2f);
    const auto b = make_rand(Cout, 51, 0.1f);
    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "cal_c3d";
    pm.tensors.push_back(make_f32_weight("w", {Cin, 3, 3, 3, Cout}, w));
    pm.tensors.push_back(make_f32_weight("b", {Cout}, b));

    struct Case {
        const char* name;
        const char* composed_expr;
        int st, sh, sw;
        int pt0, pt1, t_mode;
        int ph0, ph1, pw0, pw1, hw_mode;
    };
    const Case cases[] = {
        {"replicate_t",
         "x >> pad(t=[1, 1], mode=\"replicate\") >> conv3d(a.w, a.b, pad_t=0, pad_h=1, pad_w=1)",
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0},
        {"causal_reflect_hw",
         "x >> pad(t=[2, 0], mode=\"constant\") >> pad(h=[1, 1], w=[1, 1], mode=\"reflect\") >> conv3d(a.w, a.b)",
         1, 1, 1, 2, 0, 0, 1, 1, 1, 1, 2},
        {"asym_down2_hw",
         "x >> pad(t=[2, 0], mode=\"constant\") >> pad(h=[0, 1], w=[0, 1], mode=\"reflect\") >> conv3d(a.w, a.b, stride_t=1, stride_h=2, stride_w=2)",
         1, 2, 2, 2, 0, 0, 0, 1, 0, 1, 2},
    };

    const auto x_in = make_rand(static_cast<size_t>(T) * H * W * Cin, 52, 1.0f);
    std::unordered_map<std::string, std::vector<float>> in_slots;
    in_slots["inputs"]     = x_in;
    in_slots["__grid_thw"] = {static_cast<float>(T), static_cast<float>(H), static_cast<float>(W)};

    for (const auto& tc : cases) {
        const auto y_ref = ref_conv3d_padded(x_in, T, H, W, Cin, w, b, Cout, 3, 3, 3,
                                             tc.st, tc.sh, tc.sw,
                                             tc.pt0, tc.pt1, tc.t_mode,
                                             tc.ph0, tc.ph1, tc.pw0, tc.pw1, tc.hw_mode);
        const std::string composed_oom =
            "@arch(\"cal_c3d\")\nfn arch(cfg: Config) -> Arch { weight w(\"w\"): f32[4, 3, 3, 3, 6]; weight b(\"b\"): f32[6]; }\n"
            "fn forward(a: Arch, x: f32[.., 4]) -> f32[.., 6] { return " + std::string(tc.composed_expr) + "; }\n";

        for (const auto& bk : test_backends()) {
            std::vector<float> y_new;
            std::string err;
            ASSERT_TRUE(run_oom_graph(bk, composed_oom, pm, in_slots, y_new, &err)) << bk << " " << tc.name << " composed: " << err;
            auto m = compute_diff(y_ref, y_new);
            std::fprintf(stderr, "[cal][%s] Conv3D(%s): max_abs=%.3e cos=%.8f\n", bk.c_str(), tc.name, m.max_abs, m.cosine);
            EXPECT_EQ(y_ref.size(), y_new.size());
            EXPECT_LT(m.max_abs, 1e-5f) << bk << " " << tc.name;
        }
    }
}

TEST(OomOpCompositionCalibration, LogitSoftcapAndSpatialMergeExactParity) {
    llmoo::io::ParsedModel pm;
    pm.cfg.arch = "cal_misc";
    pm.tensors.push_back(make_f32_weight("dummy", {1}, {1.0f}));

    const std::string softcap_composed =
        "@arch(\"cal_misc\")\nfn arch(cfg: Config) -> Arch {}\n"
        "fn forward(a: Arch, x: f32[.., 16]) -> f32[.., 16] { return ((x * (1.0 / 30.0)) >> tanh()) * 30.0; }\n";
    const std::string sm_composed =
        "@arch(\"cal_misc\")\nfn arch(cfg: Config) -> Arch {}\n"
        "fn forward(a: Arch, x: f32[.., 16]) -> f32[.., 64] { return x >> reshape(64); }\n";

    const auto x_in = make_rand(8u * 16u, 60, 15.0f);
    std::vector<float> r_softcap(x_in.size());
    for (size_t i = 0; i < x_in.size(); ++i) r_softcap[i] = 30.0f * std::tanh(x_in[i] / 30.0f);

    std::unordered_map<std::string, std::vector<float>> in_slots;
    in_slots["inputs"] = x_in;

    for (const auto& bk : test_backends()) {
        std::vector<float> n1, n2;
        std::string err;
        ASSERT_TRUE(run_oom_graph(bk, softcap_composed, pm, in_slots, n1, &err)) << err;
        auto m1 = compute_diff(r_softcap, n1);
        EXPECT_LT(m1.max_abs, 1e-5f) << bk << " softcap";

        ASSERT_TRUE(run_oom_graph(bk, sm_composed, pm, in_slots, n2, &err)) << err;
        auto m2 = compute_diff(x_in, n2);
        EXPECT_EQ(x_in.size(), n2.size());
        EXPECT_LT(m2.max_abs, 1e-6f) << bk << " spatial_merge";
    }
}

// ============================================================================
// Phase 2B — Speed Benchmark on Realistic LTX-2.5 & MiniMax-H3 Shapes (MLX)
// ============================================================================

TEST(OomOpCompositionCalibration, SpeedBenchmarkMlxRealisticShapes) {
    auto mlx = llmoo::create_backend("mlx");
    if (!mlx || (std::string(mlx->name()).find("MLX") == std::string::npos &&
                 std::string(mlx->name()).find("mlx") == std::string::npos)) {
        GTEST_SKIP() << "MLX backend unavailable";
    }

    auto assert_all_finite = [](const std::vector<float>& v, size_t expected_sz, const char* label) {
        ASSERT_EQ(v.size(), expected_sz) << label;
        for (size_t i = 0; i < v.size(); ++i) {
            ASSERT_TRUE(std::isfinite(v[i])) << label << " idx=" << i;
        }
    };

    // 1. LTX-2.5 Norm + AdaLN + Gate + Residual ([4096, 4096] realistic token chunk)
    {
        const int S = 4096, D = 4096, R = 2;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "bench_adaln";
        pm.cfg.set("n_embd", D);
        pm.tensors.push_back(make_f32_weight("scale_shift_table", {6, D}, make_rand(6u * D, 100, 0.1f)));

        const std::string cmp = R"(
@arch("bench_adaln")
import "blocks/adaln_modulate.oom" as adaln;
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 4096);
    block mb: adaln("");
}
fn forward(a: Arch, x: f32[.., a.d], mod: f32[.., 6 * a.d], idx: f32[.., 1]) -> f32[.., a.d] {
    let h = x >> rmsnorm(eps=1e-6) >> a.mb(mod, idx, dim=a.d, scale_off=1, shift_off=0);
    let g = h >> a.mb(mod, idx, dim=a.d, scale_off=2, gate_only=true);
    return x + g;
}
)";
        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"] = make_rand(static_cast<size_t>(S) * D, 101, 0.5f);
        in_slots["mod"]    = make_rand(static_cast<size_t>(R) * 6u * D, 102, 0.2f);
        std::vector<float> idx(S);
        for (int i = 0; i < S; ++i) idx[static_cast<size_t>(i)] = static_cast<float>(i < 256 ? 0 : 1);
        in_slots["idx"] = std::move(idx);

        std::vector<float> yn;
        double ms_cmp = 0.0;
        std::string err;
        ASSERT_TRUE(run_oom_graph("mlx", cmp, pm, in_slots, yn, &err, &ms_cmp, 10)) << err;
        assert_all_finite(yn, static_cast<size_t>(S) * D, "Norm+AdaLN+Gate+Res [4096,4096]");
        std::fprintf(stderr, "[bench][mlx] Norm+AdaLN+Gate+Res [4096,4096]: composed=%.3f ms\n", ms_cmp);
    }

    // 2. LTX-2.5 Per-head RoPE ([4096, 4096], H=32, hd=128)
    {
        const int S = 4096, H = 32, hd = 128, half = 64;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "bench_rope";
        pm.tensors.push_back(make_f32_weight("dummy", {1}, {1.0f}));
        const std::string cmp = R"(
@arch("bench_rope")
import "blocks/apply_rope.oom" as rope_apply;
fn arch(cfg: Config) -> Arch {}
fn forward(a: Arch, x: f32[.., 4096], c: f32[.., 2048], s: f32[.., 2048]) -> f32[.., 4096] {
    return x >> rope_apply(c, s, head_dim=128, n_head=32);
}
)";
        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"] = make_rand(static_cast<size_t>(S) * H * hd, 110, 0.5f);
        in_slots["c"]      = make_rand(static_cast<size_t>(S) * H * half, 111, 1.0f);
        in_slots["s"]      = make_rand(static_cast<size_t>(S) * H * half, 112, 1.0f);
        std::vector<float> yn;
        double ms_cmp = 0.0;
        std::string err;
        ASSERT_TRUE(run_oom_graph("mlx", cmp, pm, in_slots, yn, &err, &ms_cmp, 10)) << err;
        assert_all_finite(yn, static_cast<size_t>(S) * H * hd, "ApplyRoPE [4096,4096]");
        std::fprintf(stderr, "[bench][mlx] ApplyRoPE [4096,4096] H=32: composed=%.3f ms\n", ms_cmp);
    }

    // 3. BigVGAN SnakeBeta1d ([1024, 256] -> upsample 2x -> SnakeBeta -> downsample 2x)
    {
        const int L = 1024, C = 256, K = 12;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "bench_snake";
        pm.cfg.set("n_embd", C);
        pm.tensors.push_back(make_f32_weight("act.alpha", {C}, make_rand(C, 120, 0.3f)));
        pm.tensors.push_back(make_f32_weight("act.beta", {C}, make_rand(C, 121, 0.3f)));
        pm.tensors.push_back(make_f32_weight("upsample.filter", {K, 1, 1}, make_rand(K, 122, 0.2f)));
        pm.tensors.push_back(make_f32_weight("downsample.lowpass.filter", {K, 1, 1}, make_rand(K, 123, 0.2f)));

        const std::string cmp = R"(
@arch("bench_snake")
import "blocks/snake_beta1d.oom" as snake_beta1d;
fn arch(cfg: Config) -> Arch {
    let c = cfg.int("n_embd", 256);
    block act: snake_beta1d("");
}
fn forward(a: Arch, x: f32[.., a.c]) -> f32[.., a.c] {
    return x >> a.act(channels=a.c);
}
)";
        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"] = make_rand(static_cast<size_t>(L) * C, 124, 1.0f);
        std::vector<float> yn;
        double ms_cmp = 0.0;
        std::string err;
        ASSERT_TRUE(run_oom_graph("mlx", cmp, pm, in_slots, yn, &err, &ms_cmp, 10)) << err;
        assert_all_finite(yn, static_cast<size_t>(L) * C, "SnakeBeta1d [1024,256]");
        std::fprintf(stderr, "[bench][mlx] SnakeBeta1d [1024,256]: composed=%.3f ms\n", ms_cmp);
    }

    // 4. DepthToSpace3D ([5, 16, 24, 1024] -> [9, 32, 48, 128])
    {
        const int T = 5, H = 16, W = 24, Cout = 128, Cin = 1024;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "bench_d2s";
        pm.tensors.push_back(make_f32_weight("dummy", {1}, {1.0f}));
        const std::string cmp = R"(
@arch("bench_d2s")
import "blocks/depth_to_space_3d.oom" as d2s3d;
fn arch(cfg: Config) -> Arch {}
fn forward(a: Arch, x: f32[.., 1024]) -> f32[.., 128] {
    return x >> d2s3d(c_out=128, up_t=2, up_h=2, up_w=2, drop_t=1);
}
)";
        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"]     = make_rand(static_cast<size_t>(T) * H * W * Cin, 130, 0.5f);
        in_slots["__grid_thw"] = {static_cast<float>(T), static_cast<float>(H), static_cast<float>(W)};
        std::vector<float> yn;
        double ms_cmp = 0.0;
        std::string err;
        ASSERT_TRUE(run_oom_graph("mlx", cmp, pm, in_slots, yn, &err, &ms_cmp, 10)) << err;
        assert_all_finite(yn, static_cast<size_t>(9) * 32 * 48 * Cout, "DepthToSpace3D [5,16,24,1024]");
        std::fprintf(stderr, "[bench][mlx] DepthToSpace3D [5,16,24,1024]: composed=%.3f ms\n", ms_cmp);
    }

    // 5. LTX-2.5 Stage-2 Full Sequence Norm + AdaLN + Gate + Residual ([36288, 4096])
    {
        const int S = 36288, D = 4096, R = 2;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "bench_adaln_big";
        pm.cfg.set("n_embd", D);
        pm.tensors.push_back(make_f32_weight("scale_shift_table", {6, D}, make_rand(6u * D, 140, 0.1f)));

        const std::string cmp = R"(
@arch("bench_adaln_big")
import "blocks/adaln_modulate.oom" as adaln;
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("n_embd", 4096);
    block mb: adaln("");
}
fn forward(a: Arch, x: f32[.., a.d], mod: f32[.., 6 * a.d], idx: f32[.., 1]) -> f32[.., a.d] {
    let h = x >> rmsnorm(eps=1e-6) >> a.mb(mod, idx, dim=a.d, scale_off=1, shift_off=0);
    let g = h >> a.mb(mod, idx, dim=a.d, scale_off=2, gate_only=true);
    return x + g;
}
)";
        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"] = make_rand(static_cast<size_t>(S) * D, 141, 0.5f);
        in_slots["mod"]    = make_rand(static_cast<size_t>(R) * 6u * D, 142, 0.2f);
        std::vector<float> idx(S);
        for (int i = 0; i < S; ++i) idx[static_cast<size_t>(i)] = static_cast<float>(i < 1024 ? 0 : 1);
        in_slots["idx"] = std::move(idx);

        std::vector<float> yn;
        double ms_cmp = 0.0;
        std::string err;
        ASSERT_TRUE(run_oom_graph("mlx", cmp, pm, in_slots, yn, &err, &ms_cmp, 5)) << err;
        assert_all_finite(yn, static_cast<size_t>(S) * D, "Norm+AdaLN+Gate+Res [36288,4096]");
        std::fprintf(stderr, "[bench][mlx] Norm+AdaLN+Gate+Res [36288,4096]: composed=%.3f ms\n", ms_cmp);
    }

    // 6. T=1 Single-Frame Causal+Reflect PAD + CONV3D ([1, 64, 64, 128] -> 128)
    {
        const int T = 1, H = 64, W = 64, Cin = 128, Cout = 128, kT = 3, kH = 3, kW = 3;
        llmoo::io::ParsedModel pm;
        pm.cfg.arch = "bench_c3d_t1";
        pm.tensors.push_back(make_f32_weight("c.w", {Cin, kW, kH, kT, Cout},
                                             make_rand(static_cast<size_t>(Cout) * kT * kH * kW * Cin, 150, 0.1f)));
        pm.tensors.push_back(make_f32_weight("c.b", {Cout}, make_rand(Cout, 151, 0.1f)));

        const std::string cmp = R"(
@arch("bench_c3d_t1")
fn arch(cfg: Config) -> Arch {
    weight cw("c.w"): f32[128, 3, 3, 3, 128];
    weight cb("c.b"): f32[128];
}
fn forward(a: Arch, x: f32[.., 128]) -> f32[.., 128] {
    return x >> pad(t=[2, 0], h=[0, 0], w=[0, 0], mode="constant", value=0.0)
             >> pad(t=[0, 0], h=[1, 1], w=[1, 1], mode="reflect")
             >> conv3d(a.cw, a.cb, stride=[1,1,1], pad=[0,0,0], pad_mode="zeros");
}
)";
        std::unordered_map<std::string, std::vector<float>> in_slots;
        in_slots["inputs"]     = make_rand(static_cast<size_t>(T) * H * W * Cin, 152, 0.5f);
        in_slots["__grid_thw"] = {static_cast<float>(T), static_cast<float>(H), static_cast<float>(W)};
        std::vector<float> yn;
        double ms_cmp = 0.0;
        std::string err;
        ASSERT_TRUE(run_oom_graph("mlx", cmp, pm, in_slots, yn, &err, &ms_cmp, 10)) << err;
        assert_all_finite(yn, static_cast<size_t>(T) * H * W * Cout, "T=1 CausalReflect PAD+Conv3D [1,64,64,128]");
        std::fprintf(stderr, "[bench][mlx] T=1 CausalReflect PAD+Conv3D [1,64,64,128]: composed=%.3f ms\n", ms_cmp);
    }
}
