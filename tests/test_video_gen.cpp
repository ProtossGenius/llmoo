#include "llmoo/llmoo.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/media/image_io.hpp"
#include "llmoo/media/video_io.hpp"
#include "llmoo/model/video_pipeline.hpp"
#include "llmoo/oom/lsp_session.hpp"

#ifdef LLMOO_HAS_HTTP_SERVER
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"
#endif

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string source_root() {
#ifdef LLMOO_SOURCE_DIR
    return LLMOO_SOURCE_DIR;
#else
    return ".";
#endif
}

// Reference scalar double-precision 3D Spatiotemporal Axial / Fractional RoPE
std::vector<float> reference_rope_3d(const std::vector<float>& x,
                                     int B, int L, int nh, int hd,
                                     int T, int H, int W,
                                     float rbase, bool interleaved,
                                     int d_t_in = 0, int d_h_in = 0, int d_w_in = 0,
                                     float scale_t = 1.0f, float scale_h = 1.0f, float scale_w = 1.0f) {
    int d_t = d_t_in, d_h = d_h_in, d_w = d_w_in;
    if (d_t <= 0 && d_h <= 0 && d_w <= 0) {
        d_h = 2 * (hd / 6);
        d_w = 2 * (hd / 6);
        d_t = (hd - d_h - d_w) & ~1;
    }
    const int C   = nh * hd;
    const int thw = std::max(1, T * H * W);
    const int hw  = std::max(1, H * W);
    std::vector<float> out = x;
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < L; ++i) {
            const int pf = i % thw;
            const double pt = static_cast<double>(pf / hw) * static_cast<double>(scale_t);
            const double ph = static_cast<double>((pf % hw) / W) * static_cast<double>(scale_h);
            const double pw = static_cast<double>((pf % hw) % W) * static_cast<double>(scale_w);
            for (int h = 0; h < nh; ++h) {
                const size_t base = (static_cast<size_t>(b * L + i) * C) + static_cast<size_t>(h) * hd;
                auto apply_axis = [&](int off, int d_a, double pos) {
                    const int half = d_a / 2;
                    for (int j = 0; j < half; ++j) {
                        const double freq = std::pow(static_cast<double>(rbase), -2.0 * j / d_a);
                        const double cs   = std::cos(pos * freq);
                        const double sn   = std::sin(pos * freq);
                        if (interleaved) {
                            const double x0 = x[base + off + 2 * j];
                            const double x1 = x[base + off + 2 * j + 1];
                            out[base + off + 2 * j]     = static_cast<float>(x0 * cs - x1 * sn);
                            out[base + off + 2 * j + 1] = static_cast<float>(x0 * sn + x1 * cs);
                        } else {
                            const double x0 = x[base + off + j];
                            const double x1 = x[base + off + j + half];
                            out[base + off + j]        = static_cast<float>(x0 * cs - x1 * sn);
                            out[base + off + j + half] = static_cast<float>(x0 * sn + x1 * cs);
                        }
                    }
                };
                apply_axis(0, d_t, pt);
                apply_axis(d_t, d_h, ph);
                apply_axis(d_t + d_h, d_w, pw);
            }
        }
    }
    return out;
}

// Reference double-precision non-causal scaled dot-product attention (supports BIDIR & CROSS, B >= 1)
std::vector<float> reference_sdpa_noncausal(const std::vector<float>& q,
                                            const std::vector<float>& k,
                                            const std::vector<float>& v,
                                            int B, int Lq, int Lk, int nh, int nkv, int hd) {
    const int Cq  = nh * hd;
    const int Ck  = nkv * hd;
    const int gsz = std::max(1, nh / nkv);
    const double sc = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<float> out(static_cast<size_t>(B) * Lq * Cq, 0.0f);
    std::vector<double> scores(static_cast<size_t>(Lk));
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < nh; ++h) {
            const int kh = h / gsz;
            for (int qi = 0; qi < Lq; ++qi) {
                const size_t qoff = static_cast<size_t>(b * Lq + qi) * Cq + static_cast<size_t>(h) * hd;
                double mx = -1e30;
                for (int ki = 0; ki < Lk; ++ki) {
                    const size_t koff = static_cast<size_t>(b * Lk + ki) * Ck + static_cast<size_t>(kh) * hd;
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += static_cast<double>(q[qoff + d]) * k[koff + d];
                    scores[static_cast<size_t>(ki)] = dot * sc;
                    if (scores[static_cast<size_t>(ki)] > mx) mx = scores[static_cast<size_t>(ki)];
                }
                double sm = 0.0;
                for (int ki = 0; ki < Lk; ++ki) {
                    scores[static_cast<size_t>(ki)] = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    sm += scores[static_cast<size_t>(ki)];
                }
                const size_t ooff = static_cast<size_t>(b * Lq + qi) * Cq + static_cast<size_t>(h) * hd;
                for (int ki = 0; ki < Lk; ++ki) {
                    const double p = scores[static_cast<size_t>(ki)] / sm;
                    const size_t voff = static_cast<size_t>(b * Lk + ki) * Ck + static_cast<size_t>(kh) * hd;
                    for (int d = 0; d < hd; ++d) {
                        out[ooff + d] += static_cast<float>(p * v[voff + d]);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<uint8_t> build_synthetic_safetensors_bytes(
    const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, size_t>>& specs) {
    nlohmann::json hdr = nlohmann::json::object();
    uint64_t off = 0;
    for (const auto& [name, dtype, shape, nbytes] : specs) {
        hdr[name] = {
            {"dtype", dtype},
            {"shape", shape},
            {"data_offsets", {off, off + nbytes}},
        };
        off += nbytes;
    }
    std::string hstr = hdr.dump();
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    uint64_t hlen = hstr.size();
    std::vector<uint8_t> out(8u + hlen + off, 0u);
    std::memcpy(out.data(), &hlen, 8u);
    std::memcpy(out.data() + 8u, hstr.data(), hlen);
    return out;
}

// Build a minimal valid GGUF v3 binary buffer (supporting native quantized tensors like Q4_0 = type 2)
std::vector<uint8_t> build_synthetic_gguf_v3_bytes(
    const std::string& arch_name,
    const std::vector<std::tuple<std::string, uint32_t, std::vector<uint64_t>, size_t>>& tensors) {
    std::vector<uint8_t> out;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_str = [&](const std::string& s) {
        push_u64(static_cast<uint64_t>(s.size()));
        push_bytes(s.data(), s.size());
    };

    push_bytes("GGUF", 4);
    push_u32(3u);                                  // version 3
    push_u64(static_cast<uint64_t>(tensors.size()));
    push_u64(arch_name.empty() ? 0u : 1u);         // metadata kv count
    if (!arch_name.empty()) {
        push_str("general.architecture");
        push_u32(8u);                              // GGUF_TYPE_STRING
        push_str(arch_name);
    }

    uint64_t rel_off = 0;
    for (const auto& [name, ggml_type, dims, nbytes] : tensors) {
        push_str(name);
        push_u32(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) push_u64(d);
        push_u32(ggml_type);
        push_u64(rel_off);
        rel_off += (static_cast<uint64_t>(nbytes) + 31u) & ~31ULL;
    }
    while ((out.size() % 32u) != 0u) out.push_back(0u);
    out.resize(out.size() + static_cast<size_t>(rel_off), 0u);
    return out;
}

} // namespace

// ============================================================================
// 1. wan_t2v.oom Typecheck, 1.3B / 14B / T2I IR Compilation & Weight Normalization
// ============================================================================
TEST(VideoGenTest, Wan21OomTypecheckIrCompileAndFormatNormalization) {
    const std::filesystem::path oom_path = std::filesystem::path(source_root()) / "arch" / "wan_t2v.oom";
    ASSERT_TRUE(std::filesystem::exists(oom_path));

    std::ifstream ifs(oom_path, std::ios::binary);
    std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    llmoo::oom::OomLspSession session;
    auto diag = session.analyze_document("file://" + oom_path.string(), src);
    EXPECT_TRUE(diag.ok) << diag.formatted_diagnostics;
    EXPECT_TRUE(diag.diagnostics.empty()) << diag.formatted_diagnostics;

    // Compile IR for Wan2.1-T2V-1.3B, Wan2.1-T2V-14B, and frames=1 Text-to-Image shapes
    struct Variant { const char* name; int embd, layers, heads, hd, ff, gt; };
    const Variant variants[] = {
        {"Wan2.1-T2V-1.3B", 1536, 30, 12, 128,  8960, 5},
        {"Wan2.1-T2V-14B",  5120, 40, 40, 128, 13824, 5},
        {"Wan2.1-T2I-1F",   1536,  2, 12, 128,  8960, 1},
    };
    for (const auto& v : variants) {
        llmoo::ModelConfig cfg;
        cfg.arch = "wan_t2v";
        cfg.set("n_embd", v.embd);
        cfg.set("n_layer", v.layers);
        cfg.set("n_head", v.heads);
        cfg.set("head_dim", v.hd);
        cfg.set("n_ff", v.ff);
        cfg.set("patch_in_dim", 64);
        cfg.set("patch_out_dim", 64);
        cfg.set("time_dim", 256);
        cfg.set("text_dim", 4096);
        cfg.set("rope_base", 10000.0);
        cfg.set("grid_t", v.gt);
        cfg.set("grid_h", 30);
        cfg.set("grid_w", 52);

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("wan_t2v", cfg, specs, &err))
            << v.name << ": " << err;
        llmoo::TensorShapeMap shapes;
        for (const auto& ps : specs) {
            shapes[ps.name] = llmoo::TensorShape{ps.shape, ps.dtype, 0};
        }

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("wan_t2v", cfg, shapes, ir))
            << v.name;
        llmoo::CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, compiled, &err))
            << v.name << ": " << err;

        int rope3d_count = 0, bidir_count = 0, cross_count = 0;
        for (const auto& nd : compiled.ir.ops) {
            if (nd.op == llmoo::OpType::ROPE_NEOX && nd.attr.rope_3d) ++rope3d_count;
            if (nd.op == llmoo::OpType::BIDIR_ATTENTION) ++bidir_count;
            if (nd.op == llmoo::OpType::CROSS_ATTENTION) ++cross_count;
        }
        EXPECT_EQ(rope3d_count, v.layers * 2) << v.name;
        EXPECT_EQ(bidir_count, v.layers) << v.name;
        EXPECT_EQ(cross_count, v.layers) << v.name;
        EXPECT_EQ(compiled.slot_feature_dims["inputs"], 64);
        EXPECT_EQ(compiled.slot_feature_dims["cond_t"], 256);
        EXPECT_EQ(compiled.slot_feature_dims["context"], 4096);
        EXPECT_EQ(compiled.slot_feature_dims["logits"], 64);
    }

    // Verify Diffusers Wan2.1 Safetensors normalization (5D Conv3d patch_embedding + 3D scale_shift_table)
    auto st_bytes = build_synthetic_safetensors_bytes({
        {"patch_embedding.weight", "F16", {32, 16, 1, 2, 2}, 32u * 64u * 2u},
        {"condition_embedder.time_embedder.linear_1.weight", "F16", {32, 16}, 32u * 16u * 2u},
        {"condition_embedder.text_embedder.linear_1.weight", "F16", {32, 48}, 32u * 48u * 2u},
        {"blocks.0.scale_shift_table", "F32", {1, 6, 32}, 6u * 32u * 4u},
        {"blocks.0.attn1.to_q.weight", "F16", {32, 32}, 32u * 32u * 2u},
        {"blocks.0.ffn.net.0.proj.weight", "F16", {64, 32}, 64u * 32u * 2u},
        {"scale_shift_table", "F32", {1, 2, 32}, 2u * 32u * 4u},
        {"proj_out.weight", "F16", {64, 32}, 64u * 32u * 2u},
    });
    llmoo::io::ParsedModel parsed;
    std::string io_err;
    ASSERT_TRUE(llmoo::io::load_model_memory(st_bytes.data(), st_bytes.size(), 512, parsed, &io_err,
                                             nullptr, 0, "wan2.1_diffusers.safetensors")) << io_err;
    EXPECT_EQ(parsed.cfg.arch, "wan_t2v");
    EXPECT_EQ(parsed.cfg.get_int("n_embd"), 32);
    EXPECT_EQ(parsed.cfg.get_int("patch_in_dim"), 64);
    EXPECT_EQ(parsed.cfg.get_int("patch_out_dim"), 64);
    EXPECT_EQ(parsed.cfg.get_int("time_dim"), 16);
    EXPECT_EQ(parsed.cfg.get_int("text_dim"), 48);
    EXPECT_EQ(parsed.cfg.get_int("n_ff"), 64);
    EXPECT_EQ(parsed.cfg.get_int("n_layer"), 1);
    ASSERT_TRUE(parsed.weight_shapes.count("patch_embedding.weight") > 0);
    EXPECT_EQ(parsed.weight_shapes["patch_embedding.weight"].dims, (std::vector<int64_t>{64, 32}));
    ASSERT_TRUE(parsed.weight_shapes.count("blocks.0.modulation") > 0);
    EXPECT_EQ(parsed.weight_shapes["blocks.0.modulation"].dims, (std::vector<int64_t>{192}));
    EXPECT_TRUE(parsed.weight_shapes.count("blocks.0.self_attn.q.weight") > 0);
    EXPECT_TRUE(parsed.weight_shapes.count("head.modulation") > 0);
    EXPECT_TRUE(parsed.weight_shapes.count("head.head.weight") > 0);
}

// ============================================================================
// 2. 3D Spatiotemporal Axial RoPE Numerical Accuracy (CPU & MLX, Interleaved & Split)
// ============================================================================
TEST(VideoGenTest, Rope3DAxialNumericalAccuracyCpuAndMlx) {
    const int T = 3, H = 4, W = 5;
    const int L = T * H * W;
    const int nh = 2, hd = 128; // Official Wan2.1 head_dim=128 -> [44, 42, 42]
    const int C = nh * hd;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_in(static_cast<size_t>(L) * C);
    for (float& v : x_in) v = dist(rng);

    std::vector<std::unique_ptr<llmoo::Backend>> backends;
    backends.push_back(llmoo::create_cpu_backend());
    if (auto mlx = llmoo::create_backend("mlx")) {
        backends.push_back(std::move(mlx));
    }

    for (bool interleaved : {true, false}) {
        auto ref = reference_rope_3d(x_in, 1, L, nh, hd, T, H, W, 10000.0f, interleaved);

        llmoo::GraphBuilder g("rope3d_test");
        llmoo::OpAttr attr;
        attr.rope_3d          = true;
        attr.rope_interleaved = interleaved;
        attr.n_head           = nh;
        attr.head_dim         = hd;
        attr.rope_base        = 10000.0f;
        attr.in_t             = T;
        attr.in_h             = H;
        attr.in_w             = W;
        g.inputs >> llmoo::rope_neox(attr) >> g.logits;
        llmoo::ModelIR ir = g.build();
        ir.input_feature_dim  = C;
        ir.output_feature_dim = C;

        llmoo::ModelConfig cfg;
        cfg.arch = "rope3d_test";
        cfg.set("input_dim", C);
        cfg.set("n_embd", C);
        cfg.set("n_head", nh);
        cfg.set("head_dim", hd);
        cfg.set("rope_base", 10000.0);

        llmoo::CompiledIR compiled;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, {}, compiled, &err)) << err;

        for (auto& b : backends) {
            llmoo::TensorShapeMap ws;
            ASSERT_TRUE(b->init_empty(cfg, {}, 1, ws));
            std::unordered_map<std::string, std::vector<float>> in_slots = {{"inputs", x_in}};
            std::unordered_map<std::string, std::vector<float>> out_slots = {{"logits", {}}};
            ASSERT_TRUE(b->execute_subgraph(compiled, 0, static_cast<int>(compiled.ir.ops.size()), {}, 0, in_slots, out_slots))
                << "Backend: " << b->name();
            const auto& got = out_slots["logits"];
            ASSERT_EQ(got.size(), ref.size()) << "Backend: " << b->name();
            float max_err = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                ASSERT_TRUE(std::isfinite(got[i]));
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            }
            EXPECT_LT(max_err, 2e-4f) << "Backend=" << b->name() << " interleaved=" << interleaved;
        }
    }
}

// ============================================================================
// 3. Flash BIDIR_ATTENTION & CROSS_ATTENTION Parity + CFG Batch=2 Isolation (CPU & MLX)
// ============================================================================
TEST(VideoGenTest, FlashBidirAndCrossAttentionParityVsScalarReference) {
    const int B  = 2; // Tests CFG Batch=2 Fusion isolation directly!
    const int Lq = 96;
    const int Lk = 24;
    const int nh = 4, hd = 32;
    const int C  = nh * hd;

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> q_in(static_cast<size_t>(B * Lq) * C);
    std::vector<float> k_bidir(static_cast<size_t>(B * Lq) * C);
    std::vector<float> v_bidir(static_cast<size_t>(B * Lq) * C);
    std::vector<float> k_cross(static_cast<size_t>(B * Lk) * C);
    std::vector<float> v_cross(static_cast<size_t>(B * Lk) * C);
    std::vector<float> cond_t(static_cast<size_t>(B) * 4, 1.0f); // signals B=2 batching
    for (float& v : q_in)    v = dist(rng);
    for (float& v : k_bidir) v = dist(rng);
    for (float& v : v_bidir) v = dist(rng);
    for (float& v : k_cross) v = dist(rng);
    for (float& v : v_cross) v = dist(rng);

    auto ref_bidir = reference_sdpa_noncausal(q_in, k_bidir, v_bidir, B, Lq, Lq, nh, nh, hd);
    auto ref_cross = reference_sdpa_noncausal(q_in, k_cross, v_cross, B, Lq, Lk, nh, nh, hd);

    std::vector<std::unique_ptr<llmoo::Backend>> backends;
    backends.push_back(llmoo::create_cpu_backend());
    if (auto mlx = llmoo::create_backend("mlx")) {
        backends.push_back(std::move(mlx));
    }

    llmoo::ModelConfig cfg;
    cfg.arch = "attn_parity";
    cfg.set("input_dim", C);
    cfg.set("n_embd", C);
    cfg.set("n_head", nh);
    cfg.set("head_dim", hd);

    // Build BIDIR_ATTENTION IR
    llmoo::GraphBuilder gb("bidir_test");
    auto ks_b = gb.var("k_in");
    auto vs_b = gb.var("v_in");
    llmoo::OpAttr ab; ab.n_head = nh; ab.head_dim = hd;
    gb.inputs >> llmoo::bidir_attention(ks_b, vs_b, ab) >> gb.logits;
    llmoo::ModelIR ir_b = gb.build();
    ir_b.input_feature_dim = C; ir_b.output_feature_dim = C;
    llmoo::CompiledIR comp_b;
    ASSERT_TRUE(llmoo::compile_ir(ir_b, cfg, {}, comp_b));
    comp_b.slot_feature_dims["k_in"]   = C;
    comp_b.slot_feature_dims["v_in"]   = C;
    comp_b.slot_feature_dims["cond_t"] = 4;

    // Build CROSS_ATTENTION IR
    llmoo::GraphBuilder gc("cross_test");
    auto ks_c = gc.var("k_in");
    auto vs_c = gc.var("v_in");
    llmoo::OpAttr ac; ac.n_head = nh; ac.n_head_kv = nh; ac.head_dim = hd;
    gc.inputs >> llmoo::cross_attention(ks_c, vs_c, ac) >> gc.logits;
    llmoo::ModelIR ir_c = gc.build();
    ir_c.input_feature_dim = C; ir_c.output_feature_dim = C;
    llmoo::CompiledIR comp_c;
    ASSERT_TRUE(llmoo::compile_ir(ir_c, cfg, {}, comp_c));
    comp_c.slot_feature_dims["k_in"]   = C;
    comp_c.slot_feature_dims["v_in"]   = C;
    comp_c.slot_feature_dims["cond_t"] = 4;

    for (auto& b : backends) {
        llmoo::TensorShapeMap ws;
        ASSERT_TRUE(b->init_empty(cfg, {}, 1, ws));

        // 1. BIDIR_ATTENTION parity
        {
            std::unordered_map<std::string, std::vector<float>> ins = {
                {"inputs", q_in}, {"k_in", k_bidir}, {"v_in", v_bidir}, {"cond_t", cond_t}
            };
            std::unordered_map<std::string, std::vector<float>> outs = {{"logits", {}}};
            ASSERT_TRUE(b->execute_subgraph(comp_b, 0, 1, {}, 0, ins, outs)) << b->name();
            ASSERT_EQ(outs["logits"].size(), ref_bidir.size());
            float max_err = 0.0f;
            for (size_t i = 0; i < ref_bidir.size(); ++i) {
                max_err = std::max(max_err, std::fabs(outs["logits"][i] - ref_bidir[i]));
            }
            EXPECT_LT(max_err, 5e-4f) << "BIDIR_ATTENTION backend=" << b->name();
        }

        // 2. CROSS_ATTENTION parity
        {
            std::unordered_map<std::string, std::vector<float>> ins = {
                {"inputs", q_in}, {"k_in", k_cross}, {"v_in", v_cross}, {"cond_t", cond_t}
            };
            std::unordered_map<std::string, std::vector<float>> outs = {{"logits", {}}};
            ASSERT_TRUE(b->execute_subgraph(comp_c, 0, 1, {}, 0, ins, outs)) << b->name();
            ASSERT_EQ(outs["logits"].size(), ref_cross.size());
            float max_err = 0.0f;
            for (size_t i = 0; i < ref_cross.size(); ++i) {
                max_err = std::max(max_err, std::fabs(outs["logits"][i] - ref_cross[i]));
            }
            EXPECT_LT(max_err, 5e-4f) << "CROSS_ATTENTION backend=" << b->name();
        }
    }
}

// ============================================================================
// 4. Shifted Flow-Matching Scheduler & TeaCache Adaptive Step Skipping
// ============================================================================
TEST(VideoGenTest, FlowMatchingSchedulerAndTeaCacheStepSkipping) {
    llmoo::FlowMatchingScheduler sched;
    sched.configure(20, 5.0f, llmoo::FlowSchedulerKind::UniPC);
    ASSERT_EQ(sched.num_steps(), 20);
    EXPECT_NEAR(sched.sigma_at(0), 1.0f, 1e-6f);
    EXPECT_NEAR(sched.sigma_at(20), 0.0f, 1e-6f);
    // Shifted schedule (shift=5.0) spends more steps at higher sigma than linear: sigma(10) > 0.5
    EXPECT_GT(sched.sigma_at(10), 0.75f);
    for (int i = 0; i < 20; ++i) {
        EXPECT_GT(sched.sigma_at(i), sched.sigma_at(i + 1));
    }

    // Sinusoidal timestep embedding finiteness and boundedness
    auto emb = llmoo::FlowMatchingScheduler::sinusoidal_embedding(500.0f, 256);
    ASSERT_EQ(emb.size(), 256u);
    for (float v : emb) {
        ASSERT_TRUE(std::isfinite(v));
        EXPECT_GE(v, -1.0001f);
        EXPECT_LE(v,  1.0001f);
    }

    // Verify ODE integration convergence on constant velocity v = x_1 - x_0 = 2.0 (x_1=3 -> x_0=1)
    for (auto kind : {llmoo::FlowSchedulerKind::Euler, llmoo::FlowSchedulerKind::UniPC}) {
        llmoo::FlowMatchingScheduler s;
        s.configure(12, 3.0f, kind);
        std::vector<float> x(16, 3.0f);
        std::vector<float> v(16, 2.0f);
        for (int i = 0; i < 12; ++i) s.step(i, v, x);
        for (float val : x) EXPECT_NEAR(val, 1.0f, 1e-4f);
    }

    // TeaCacheController: skips smoothly changing middle steps, never skips step 0, 1, or N-1
    llmoo::TeaCacheController tc;
    tc.reset(/*threshold=*/0.15f, /*total_steps=*/20, /*use_wan21_poly=*/false);
    std::vector<float> residual(32, 0.25f);
    for (int step = 0; step < 20; ++step) {
        std::vector<float> mod_in(64);
        for (size_t k = 0; k < mod_in.size(); ++k) {
            mod_in[k] = 1.0f + 0.04f * static_cast<float>(step) + 0.01f * static_cast<float>(k);
        }
        const bool skip = tc.should_skip(step, mod_in);
        if (step <= 1 || step == 19) {
            EXPECT_FALSE(skip) << "Warmup/final step must never be skipped: step=" << step;
        }
        if (skip) tc.record_skipped();
        else      tc.record_executed(mod_in, residual);
    }
    EXPECT_GT(tc.skipped_steps(), 5) << "TeaCache should skip middle steps on smooth trajectory";
    EXPECT_LT(tc.skipped_steps(), 17);
    EXPECT_EQ(tc.skipped_steps() + tc.executed_steps(), 20);

    // Calibrated Wan2.1-1.3B ret_steps polynomial at default threshold=0.15 -> ~1.8-2.2x step skipping
    llmoo::TeaCacheController tc_wan;
    tc_wan.reset(/*threshold=*/0.15f, /*total_steps=*/20, /*use_wan21_poly=*/true, /*is_14b=*/false);
    for (int step = 0; step < 20; ++step) {
        std::vector<float> mod_in(64);
        for (size_t k = 0; k < mod_in.size(); ++k) {
            mod_in[k] = 2.0f + 0.025f * static_cast<float>(step) + 0.01f * static_cast<float>(k);
        }
        const bool skip = tc_wan.should_skip(step, mod_in);
        if (step <= 1 || step == 19) EXPECT_FALSE(skip);
        if (skip) tc_wan.record_skipped();
        else      tc_wan.record_executed(mod_in, residual);
    }
    EXPECT_GE(tc_wan.skipped_steps(), 7) << "Wan2.1 calibrated TeaCache at 0.15 should skip ~40-60% of steps";
    EXPECT_LE(tc_wan.skipped_steps(), 16);
}

// ============================================================================
// 5. 3D Causal Video VAE Decoder: Shapes, Strict Temporal Causality & Finiteness
// ============================================================================
TEST(VideoGenTest, Causal3DVaeDecodeShapesCausalityAndFiniteness) {
    llmoo::Causal3DVaeDecoder vae;
    EXPECT_EQ(llmoo::Causal3DVaeDecoder::output_frames_for_latent_t(1, 4), 1);
    EXPECT_EQ(llmoo::Causal3DVaeDecoder::output_frames_for_latent_t(2, 4), 5);
    EXPECT_EQ(llmoo::Causal3DVaeDecoder::output_frames_for_latent_t(5, 4), 17);
    EXPECT_EQ(llmoo::Causal3DVaeDecoder::latent_t_for_output_frames(17, 4), 5);
    EXPECT_EQ(llmoo::Causal3DVaeDecoder::latent_t_for_output_frames(1, 4), 1);

    // Test RMS-ChannelNorm unit RMS invariant
    std::vector<float> x = {3.0f, -4.0f, 0.0f, 5.0f};
    llmoo::Causal3DVaeDecoder::rms_channel_norm(x, 1, 1, 1, 4);
    double ms = 0.0;
    for (float v : x) ms += v * v;
    EXPECT_NEAR(std::sqrt(ms / 4.0), 1.0, 1e-4);

    // Decode 5 latent frames -> 17 RGB frames at 64x64 and verify strict temporal causality
    const int t_lat = 5, h_lat = 8, w_lat = 8, c_lat = 16;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> z1(static_cast<size_t>(t_lat) * h_lat * w_lat * c_lat);
    for (float& v : z1) v = dist(rng);

    std::vector<std::vector<uint8_t>> frames1;
    bool synth = false;
    ASSERT_TRUE(vae.decode(z1, t_lat, h_lat, w_lat, c_lat, 17, 64, 64, frames1, &synth));
    EXPECT_TRUE(synth);
    ASSERT_EQ(frames1.size(), 17u);
    for (const auto& fr : frames1) {
        ASSERT_EQ(fr.size(), 64u * 64u * 3u);
    }

    // Mutate future latent frames t >= 2 heavily -> earlier frames [0..4] MUST remain bit-exact!
    std::vector<float> z2 = z1;
    const size_t per_lat = static_cast<size_t>(h_lat) * w_lat * c_lat;
    for (size_t i = 2 * per_lat; i < z2.size(); ++i) z2[i] += 10.0f;

    std::vector<std::vector<uint8_t>> frames2;
    ASSERT_TRUE(vae.decode(z2, t_lat, h_lat, w_lat, c_lat, 17, 64, 64, frames2));
    ASSERT_EQ(frames2.size(), 17u);
    for (int f = 0; f < 5; ++f) {
        EXPECT_EQ(frames1[static_cast<size_t>(f)], frames2[static_cast<size_t>(f)])
            << "Causal 3D VAE leaked future frame into output frame " << f;
    }
    EXPECT_NE(frames1[16], frames2[16]) << "Later frames should reflect mutated future latents";
}

// ============================================================================
// 6. Zero-Dependency Video Encoders (.avi, .gif, .y4m, .png, and .mp4 via ffmpeg)
// ============================================================================
TEST(VideoGenTest, ZeroDependencyVideoEncodersAndMp4Pipe) {
    const int W = 64, H = 48, T = 5, FPS = 12;
    std::vector<std::vector<uint8_t>> frames(static_cast<size_t>(T), std::vector<uint8_t>(static_cast<size_t>(W) * H * 3u));
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t i = (static_cast<size_t>(y) * W + x) * 3u;
                frames[t][i + 0] = static_cast<uint8_t>((x * 4 + t * 25) & 255);
                frames[t][i + 1] = static_cast<uint8_t>((y * 5 + t * 15) & 255);
                frames[t][i + 2] = static_cast<uint8_t>((128 + t * 20) & 255);
            }
        }
    }

    // 1. MJPEG .avi
    {
        std::string avi = llmoo::media::encode_mjpeg_avi(frames, W, H, FPS);
        ASSERT_GT(avi.size(), 512u);
        EXPECT_EQ(avi.substr(0, 4), "RIFF");
        EXPECT_EQ(avi.substr(8, 4), "AVI ");
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(avi, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Avi);
        EXPECT_EQ(info.width, W);
        EXPECT_EQ(info.height, H);
        EXPECT_EQ(info.frames, T);
        EXPECT_EQ(info.fps, FPS);
    }

    // 2. Animated .gif (GIF89a)
    {
        std::string gif = llmoo::media::encode_animated_gif(frames, W, H, FPS);
        ASSERT_GT(gif.size(), 1024u);
        EXPECT_EQ(gif.substr(0, 6), "GIF89a");
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(gif, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Gif);
        EXPECT_EQ(info.width, W);
        EXPECT_EQ(info.height, H);
    }

    // 3. YUV4MPEG2 .y4m
    {
        std::string y4m = llmoo::media::encode_y4m(frames, W, H, FPS);
        ASSERT_GT(y4m.size(), 512u);
        EXPECT_EQ(y4m.substr(0, 9), "YUV4MPEG2");
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(y4m, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Y4m);
        EXPECT_EQ(info.width, W);
        EXPECT_EQ(info.height, H);
        EXPECT_EQ(info.frames, T);
        EXPECT_EQ(info.fps, FPS);
    }

    // 4. H.264 .mp4 via ffmpeg (or clean fallback to .avi if ffmpeg absent)
    {
        const std::filesystem::path tmp_mp4 = std::filesystem::temp_directory_path() / "llmoo_test_video_gen.mp4";
        std::string actual_path, status;
        ASSERT_TRUE(llmoo::media::save_video_file(tmp_mp4.string(), frames, W, H, FPS,
                                                  llmoo::media::VideoFormat::Auto, &actual_path, &status)) << status;
        std::ifstream ifs(actual_path, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(bytes, info)) << "actual_path=" << actual_path;
        if (llmoo::media::has_ffmpeg()) {
            EXPECT_EQ(info.format, llmoo::media::VideoFormat::Mp4);
        } else {
            EXPECT_EQ(info.format, llmoo::media::VideoFormat::Avi);
        }
        std::error_code ec;
        std::filesystem::remove(actual_path, ec);
    }
}

// ============================================================================
// 7. End-to-End VideoPipeline (Multi-Frame Video + TeaCache + CFG Batch=2 & 1-Frame T2I)
// ============================================================================
TEST(VideoGenTest, EndToEndVideoPipelineAndUnifiedTextToImageMode) {
    llmoo::ModelConfig cfg;
    cfg.arch = "wan_t2v";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 128);
    cfg.set("patch_in_dim", 64);
    cfg.set("patch_out_dim", 64);
    cfg.set("time_dim", 64);
    cfg.set("text_dim", 64);
    cfg.set("rope_base", 10000.0);

    llmoo::VideoPipeline pipeline(llmoo::VideoArchSpec::wan21_t2v());
    std::string err;
    ASSERT_TRUE(pipeline.init_dit_synthetic(cfg, /*seed=*/1234, "", &err)) << err;
    ASSERT_TRUE(pipeline.has_teacache_split()) << "Expected Wan2.1 IR to expose TeaCache pre/blocks/head split";

    // A. Multi-frame Text-to-Video with CFG Batch=2 Fusion + TeaCache skipping
    {
        llmoo::VideoGenerationRequest req;
        req.prompt             = "A golden retriever running on a sunlit beach, cinematic 4k";
        req.frames             = 5;
        req.width              = 64;
        req.height             = 64;
        req.steps              = 12;
        req.fps                = 8;
        req.cfg_scale          = 5.0f;
        req.flow_shift         = 5.0f;
        // Untrained random He-normal weights produce ~0.95 rel_l1 across sinusoidal steps (vs ~0.03 on trained Wan2.1);
        // use 1.40f to verify live end-to-end TeaCache pre -> residual-reuse -> head skip execution on MLX & CPU.
        req.teacache_threshold = 1.40f;
        req.seed               = 42;

        llmoo::VideoGenerationResult res;
        ASSERT_TRUE(pipeline.generate(req, res, &err)) << err;
        EXPECT_EQ(res.num_frames, 5);
        EXPECT_EQ(res.width, 64);
        EXPECT_EQ(res.height, 64);
        EXPECT_TRUE(res.stats.used_cfg_batch2);
        EXPECT_EQ(res.stats.total_steps, 12);
        EXPECT_GT(res.stats.teacache_skipped_steps, 0)
            << "Expected TeaCache to skip at least 1 step on synthetic 12-step run";
        EXPECT_LE(res.stats.teacache_skipped_steps, 9)
            << "Warmup (0, 1) and final (11) steps must remain unskipped";
        EXPECT_GT(res.stats.vid_steps_per_sec, 0.0);
        EXPECT_GT(res.stats.vid_fps, 0.0);
        std::printf("[VideoGenTest] E2E Video (%s): TEACACHE_SKIPPED_STEPS=%d/%d VID_STEPS_PER_SEC=%.2f VID_FPS=%.2f\n",
                    res.stats.backend_name.c_str(),
                    res.stats.teacache_skipped_steps, res.stats.total_steps,
                    res.stats.vid_steps_per_sec, res.stats.vid_fps);
    }

    // B. Unified Single-Frame Text-to-Image mode (frames == 1, cfg == 1.0 single-pass)
    {
        llmoo::VideoGenerationRequest req;
        req.prompt             = "Snowy Fuji peak at dawn, minimalist woodblock print";
        req.frames             = 1;
        req.width              = 64;
        req.height             = 64;
        req.steps              = 4;
        req.cfg_scale          = 1.0f;
        req.teacache_threshold = 0.0f;
        req.seed               = 7;

        llmoo::VideoGenerationResult res;
        ASSERT_TRUE(pipeline.generate(req, res, &err)) << err;
        EXPECT_EQ(res.num_frames, 1);
        EXPECT_FALSE(res.stats.used_cfg_batch2);
        EXPECT_EQ(res.stats.teacache_skipped_steps, 0);
        std::string png = llmoo::media::encode_rgb_png(res.frames_rgb[0], res.width, res.height);
        llmoo::media::ImageInfo info;
        ASSERT_TRUE(llmoo::media::inspect_or_decode_image(png, info));
        EXPECT_EQ(info.width, 64);
        EXPECT_EQ(info.height, 64);
    }
}

#ifdef LLMOO_HAS_HTTP_SERVER
// ============================================================================
// 8. Live OpenAI HTTP Route: POST /v1/videos/generations
// ============================================================================
TEST(VideoGenTest, OpenAiVideosGenerationsHttpRoute) {
    llmoo::ModelConfig cfg;
    cfg.arch = "qwen2";
    cfg.set("n_embd", 32);
    cfg.set("n_ff", 64);
    cfg.set("n_layer", 1);
    cfg.set("n_head", 4);
    cfg.set("n_head_kv", 2);
    cfg.set("head_dim", 8);
    cfg.set("n_vocab", 64);
    cfg.set("n_ctx", 64);

    llmoo::Model model;
    ASSERT_TRUE(model.init_empty(cfg, 88));
    std::mutex mu;
    llmoo::OpenAiServerContext ctx{model, mu, "test-video-server"};

    httplib::Server svr;
    llmoo::register_openai_routes(svr, ctx);
    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });
    struct ServerStopGuard {
        httplib::Server& svr;
        std::thread&     th;
        ~ServerStopGuard() {
            svr.stop();
            if (th.joinable()) th.join();
        }
    } stop_guard{svr, srv_thread};

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(30, 0);

    // 1. Multi-frame AVI generation with TeaCache
    {
        auto r = cli.Post("/v1/videos/generations",
                          R"({"model":"wan2.1","prompt":"ocean waves under starry sky","frames":5,"size":"64x64","steps":6,"fps":8,"cfg_scale":5.0,"teacache":0.25,"format":"avi"})",
                          "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200) << r->body;
        auto j = llmoo::JsonValue::parse(r->body);
        ASSERT_EQ(j["data"].as_array().size(), 1u);
        EXPECT_EQ(j["data"].as_array()[0]["format"].as_string(), "avi");
        EXPECT_EQ(j["data"].as_array()[0]["frames"].as_int(), 5);
        std::string raw;
        ASSERT_TRUE(llmoo::media::base64_decode(j["data"].as_array()[0]["b64_json"].as_string(), raw));
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(raw, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Avi);
        EXPECT_EQ(info.width, 64);
        EXPECT_EQ(info.height, 64);
        EXPECT_EQ(info.frames, 5);
        EXPECT_GT(j["metrics"]["vid_steps_per_sec"].as_double(), 0.0);
    }

    // 2. Animated GIF generation
    {
        auto r = cli.Post("/v1/videos/generations",
                          R"({"model":"wan2.1","prompt":"neon cyber city rain","frames":5,"size":"48x48","steps":4,"fps":8,"cfg_scale":1.0,"format":"gif"})",
                          "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200) << r->body;
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_EQ(j["data"].as_array()[0]["format"].as_string(), "gif");
        std::string raw;
        ASSERT_TRUE(llmoo::media::base64_decode(j["data"].as_array()[0]["b64_json"].as_string(), raw));
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(raw, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Gif);
    }

    // 3. Auto-selected LTX-Video-2B 8-step distilled AVI generation
    {
        auto r = cli.Post("/v1/videos/generations",
                          R"({"model":"ltx-video-2b","prompt":"bioluminescent jellyfish drifting in deep ocean","frames":9,"size":"64x64","steps":8,"fps":24,"distilled":true,"format":"avi"})",
                          "application/json");
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->status, 200) << r->body;
        auto j = llmoo::JsonValue::parse(r->body);
        EXPECT_EQ(j["metrics"]["arch"].as_string(), "ltx_video");
        EXPECT_TRUE(j["metrics"]["distilled"].as_bool());
        EXPECT_EQ(j["data"].as_array()[0]["frames"].as_int(), 9);
        std::string raw;
        ASSERT_TRUE(llmoo::media::base64_decode(j["data"].as_array()[0]["b64_json"].as_string(), raw));
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(raw, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Avi);
        EXPECT_EQ(info.frames, 9);
        EXPECT_EQ(info.width, 64);
        EXPECT_EQ(info.height, 64);
    }
}
#endif

// ============================================================================
// 9. LTX-Video-2B: arch/ltx_video.oom LSP/IR + GGUF (Q4_0 Zero-Inflation) & Safetensors Normalization
// ============================================================================
TEST(VideoGenTest, LtxVideo2BOomTypecheckIrCompileAndFormatNormalization) {
    const std::filesystem::path oom_path = std::filesystem::path(source_root()) / "arch" / "ltx_video.oom";
    ASSERT_TRUE(std::filesystem::exists(oom_path));

    std::ifstream ifs(oom_path, std::ios::binary);
    std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    llmoo::oom::OomLspSession session;
    auto diag = session.analyze_document("file://" + oom_path.string(), src);
    EXPECT_TRUE(diag.ok) << diag.formatted_diagnostics;
    EXPECT_TRUE(diag.diagnostics.empty()) << diag.formatted_diagnostics;

    // Compile IR for full LTX-Video-2B (28L, d=2048, 32x64, ff=8192, in_ch=128) & frames=1 T2I mode
    struct Variant { const char* name; int embd, layers, heads, hd, ff, gt; };
    const Variant variants[] = {
        {"LTX-Video-2B",     2048, 28, 32, 64, 8192, 4},
        {"LTX-Video-T2I-1F", 2048,  2, 32, 64, 8192, 1},
    };
    for (const auto& v : variants) {
        llmoo::ModelConfig cfg;
        cfg.arch = "ltx_video";
        cfg.set("n_embd", v.embd);
        cfg.set("n_layer", v.layers);
        cfg.set("n_head", v.heads);
        cfg.set("head_dim", v.hd);
        cfg.set("n_ff", v.ff);
        cfg.set("patch_in_dim", 128);
        cfg.set("patch_out_dim", 128);
        cfg.set("time_dim", 256);
        cfg.set("text_dim", 4096);
        cfg.set("rope_base", 10000.0);
        cfg.set("grid_t", v.gt);
        cfg.set("grid_h", 16);
        cfg.set("grid_w", 24);
        cfg.set("rope_dim_t", 20);
        cfg.set("rope_dim_h", 20);
        cfg.set("rope_dim_w", 20);
        cfg.set("rope_scale_t", 8.0 / 24.0);
        cfg.set("rope_scale_h", 0.5);
        cfg.set("rope_scale_w", 0.5);

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("ltx_video", cfg, specs, &err))
            << v.name << ": " << err;
        llmoo::TensorShapeMap shapes;
        for (const auto& ps : specs) {
            shapes[ps.name] = llmoo::TensorShape{ps.shape, ps.dtype, 0};
        }

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("ltx_video", cfg, shapes, ir)) << v.name;
        llmoo::CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, compiled, &err)) << v.name << ": " << err;

        int rope3d_count = 0, bidir_count = 0, cross_count = 0;
        for (const auto& nd : compiled.ir.ops) {
            if (nd.op == llmoo::OpType::ROPE_NEOX && nd.attr.rope_3d) {
                ++rope3d_count;
                EXPECT_NEAR(nd.attr.rope_scale_t, 8.0f / 24.0f, 1e-5f);
                EXPECT_EQ(nd.attr.rope_dim_t, 20);
            }
            if (nd.op == llmoo::OpType::BIDIR_ATTENTION) ++bidir_count;
            if (nd.op == llmoo::OpType::CROSS_ATTENTION) ++cross_count;
        }
        EXPECT_EQ(rope3d_count, v.layers * 2) << v.name;
        EXPECT_EQ(bidir_count, v.layers) << v.name;
        EXPECT_EQ(cross_count, v.layers) << v.name;
        EXPECT_EQ(compiled.slot_feature_dims["inputs"], 128);
        EXPECT_EQ(compiled.slot_feature_dims["cond_t"], 256);
        EXPECT_EQ(compiled.slot_feature_dims["context"], 4096);
        EXPECT_EQ(compiled.slot_feature_dims["logits"], 128);
    }

    // A. Lightricks / ComfyUI Safetensors (`model.diffusion_model.` prefix)
    {
        auto st_bytes = build_synthetic_safetensors_bytes({
            {"model.diffusion_model.patchify_proj.weight", "BF16", {64, 128}, 64u * 128u * 2u},
            {"model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight", "BF16", {64, 32}, 64u * 32u * 2u},
            {"model.diffusion_model.caption_projection.linear_1.weight", "BF16", {64, 48}, 64u * 48u * 2u},
            {"model.diffusion_model.transformer_blocks.0.scale_shift_table", "F32", {6, 64}, 6u * 64u * 4u},
            {"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", "BF16", {64, 64}, 64u * 64u * 2u},
            {"model.diffusion_model.transformer_blocks.0.attn1.q_norm.weight", "BF16", {64}, 64u * 2u},
            {"model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight", "BF16", {256, 64}, 256u * 64u * 2u},
            {"model.diffusion_model.scale_shift_table", "F32", {2, 64}, 2u * 64u * 4u},
            {"model.diffusion_model.proj_out.weight", "BF16", {128, 64}, 128u * 64u * 2u},
        });
        llmoo::io::ParsedModel parsed;
        std::string io_err;
        ASSERT_TRUE(llmoo::io::load_model_memory(st_bytes.data(), st_bytes.size(), 512, parsed, &io_err,
                                                 nullptr, 0, "ltx-video-2b-v0.9.safetensors")) << io_err;
        EXPECT_EQ(parsed.cfg.arch, "ltx_video");
        EXPECT_EQ(parsed.cfg.get_int("n_embd"), 64);
        EXPECT_EQ(parsed.cfg.get_int("head_dim"), 64);
        EXPECT_EQ(parsed.cfg.get_int("n_head"), 1);
        EXPECT_EQ(parsed.cfg.get_int("patch_in_dim"), 128);
        EXPECT_EQ(parsed.cfg.get_int("patch_out_dim"), 128);
        EXPECT_EQ(parsed.cfg.get_int("time_dim"), 32);
        EXPECT_EQ(parsed.cfg.get_int("text_dim"), 48);
        EXPECT_EQ(parsed.cfg.get_int("n_ff"), 256);
        EXPECT_EQ(parsed.cfg.get_int("n_layer"), 1);
        ASSERT_TRUE(parsed.weight_shapes.count("transformer_blocks.0.scale_shift_table") > 0);
        EXPECT_EQ(parsed.weight_shapes["transformer_blocks.0.scale_shift_table"].dims, (std::vector<int64_t>{384}));
        ASSERT_TRUE(parsed.weight_shapes.count("scale_shift_table") > 0);
        EXPECT_EQ(parsed.weight_shapes["scale_shift_table"].dims, (std::vector<int64_t>{128}));
    }

    // B. Diffusers LTXVideoTransformer3DModel Safetensors (`proj_in`, `time_embed.*`, `norm_q`)
    {
        auto st_bytes = build_synthetic_safetensors_bytes({
            {"proj_in.weight", "F16", {128, 128}, 128u * 128u * 2u},
            {"time_embed.emb.timestep_embedder.linear_1.weight", "F16", {128, 64}, 128u * 64u * 2u},
            {"time_embed.linear.weight", "F16", {768, 128}, 768u * 128u * 2u},
            {"caption_projection.linear_1.weight", "F16", {128, 96}, 128u * 96u * 2u},
            {"transformer_blocks.0.scale_shift_table", "F32", {1, 6, 128}, 6u * 128u * 4u},
            {"transformer_blocks.0.attn1.to_q.weight", "F16", {128, 128}, 128u * 128u * 2u},
            {"transformer_blocks.0.attn1.norm_q.weight", "F16", {128}, 128u * 2u},
            {"transformer_blocks.0.attn2.norm_k.weight", "F16", {128}, 128u * 2u},
            {"transformer_blocks.0.ff.net.0.proj.weight", "F16", {512, 128}, 512u * 128u * 2u},
            {"scale_shift_table", "F32", {1, 2, 128}, 2u * 128u * 4u},
            {"proj_out.weight", "F16", {128, 128}, 128u * 128u * 2u},
        });
        llmoo::io::ParsedModel parsed;
        std::string io_err;
        ASSERT_TRUE(llmoo::io::load_model_memory(st_bytes.data(), st_bytes.size(), 512, parsed, &io_err,
                                                 nullptr, 0, "diffusers_ltx.safetensors")) << io_err;
        EXPECT_EQ(parsed.cfg.arch, "ltx_video");
        EXPECT_EQ(parsed.cfg.get_int("n_embd"), 128);
        EXPECT_EQ(parsed.cfg.get_int("head_dim"), 64);
        EXPECT_EQ(parsed.cfg.get_int("n_head"), 2);
        EXPECT_TRUE(parsed.weight_shapes.count("patchify_proj.weight") > 0);
        EXPECT_TRUE(parsed.weight_shapes.count("adaln_single.linear.weight") > 0);
        EXPECT_TRUE(parsed.weight_shapes.count("transformer_blocks.0.attn1.q_norm.weight") > 0);
        EXPECT_TRUE(parsed.weight_shapes.count("transformer_blocks.0.attn2.k_norm.weight") > 0);
    }

    // C. city96/LTX-Video-gguf with native Q4_0 quantized weights (ZERO dequant/inflation!)
    {
        // Q4_0 = ggml_type 2, 18 bytes per 32 elements
        auto q4_bytes = [](uint64_t nel) -> size_t { return static_cast<size_t>((nel / 32u) * 18u); };
        auto gguf_bytes = build_synthetic_gguf_v3_bytes("ltxv", {
            {"model.diffusion_model.patchify_proj.weight", 2u, {128u, 64u}, q4_bytes(128u * 64u)},
            {"model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight", 2u, {32u, 64u}, q4_bytes(32u * 64u)},
            {"model.diffusion_model.caption_projection.linear_1.weight", 2u, {64u, 64u}, q4_bytes(64u * 64u)},
            {"model.diffusion_model.transformer_blocks.0.scale_shift_table", 0u, {64u, 6u}, 6u * 64u * 4u},
            {"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", 2u, {64u, 64u}, q4_bytes(64u * 64u)},
            {"model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight", 2u, {64u, 256u}, q4_bytes(64u * 256u)},
            {"model.diffusion_model.scale_shift_table", 0u, {64u, 2u}, 2u * 64u * 4u},
            {"model.diffusion_model.proj_out.weight", 2u, {64u, 128u}, q4_bytes(64u * 128u)},
        });
        llmoo::io::ParsedModel parsed;
        std::string io_err;
        ASSERT_TRUE(llmoo::io::load_model_memory(gguf_bytes.data(), gguf_bytes.size(), 512, parsed, &io_err,
                                                 nullptr, 0, "ltx-video-2b-v0.9-Q4_0.gguf")) << io_err;
        EXPECT_EQ(parsed.cfg.arch, "ltx_video");
        EXPECT_EQ(parsed.cfg.get_int("n_embd"), 64);
        EXPECT_EQ(parsed.cfg.get_int("patch_in_dim"), 128);
        EXPECT_EQ(parsed.cfg.get_int("n_ff"), 256);
        EXPECT_EQ(parsed.cfg.get_int("n_layer"), 1);
        ASSERT_TRUE(parsed.weight_shapes.count("patchify_proj.weight") > 0);
        EXPECT_EQ(parsed.weight_shapes["patchify_proj.weight"].dtype, llmoo::DType::Q4_0)
            << "GGUF Q4_0 weights must remain natively quantized with zero inflation!";
        ASSERT_TRUE(parsed.weight_shapes.count("transformer_blocks.0.attn1.to_q.weight") > 0);
        EXPECT_EQ(parsed.weight_shapes["transformer_blocks.0.attn1.to_q.weight"].dtype, llmoo::DType::Q4_0);
        ASSERT_TRUE(parsed.weight_shapes.count("transformer_blocks.0.scale_shift_table") > 0);
        EXPECT_EQ(parsed.weight_shapes["transformer_blocks.0.scale_shift_table"].dims, (std::vector<int64_t>{384}));
    }
}

// ============================================================================
// 10. LTX-Video 3D Fractional RoPE (CPU & MLX) + 8-Step Distilled & Dynamic Shift Schedules
// ============================================================================
TEST(VideoGenTest, LtxFractionalRope3DAndDistilledScheduleAccuracy) {
    // 1. Fractional 3D Spatiotemporal RoPE with head_dim=64 -> [20, 20, 20] + 4 unrotated passthrough dims, B=2
    const int B = 2, T = 3, H = 3, W = 4;
    const int L = T * H * W;
    const int nh = 2, hd = 64;
    const int C = nh * hd;
    const float sc_t = 8.0f / 24.0f, sc_h = 0.5f, sc_w = 0.5f;

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_in(static_cast<size_t>(B * L) * C);
    for (float& v : x_in) v = dist(rng);
    std::vector<float> cond_t(static_cast<size_t>(B) * 4, 1.0f);

    auto ref = reference_rope_3d(x_in, B, L, nh, hd, T, H, W, 10000.0f, true, 20, 20, 20, sc_t, sc_h, sc_w);

    llmoo::GraphBuilder g("ltx_frac_rope3d");
    llmoo::OpAttr attr;
    attr.rope_3d          = true;
    attr.rope_interleaved = true;
    attr.n_head           = nh;
    attr.head_dim         = hd;
    attr.rope_base        = 10000.0f;
    attr.in_t             = T;
    attr.in_h             = H;
    attr.in_w             = W;
    attr.rope_dim_t       = 20;
    attr.rope_dim_h       = 20;
    attr.rope_dim_w       = 20;
    attr.rope_scale_t     = sc_t;
    attr.rope_scale_h     = sc_h;
    attr.rope_scale_w     = sc_w;
    g.inputs >> llmoo::rope_neox(attr) >> g.logits;
    llmoo::ModelIR ir = g.build();
    ir.input_feature_dim = C; ir.output_feature_dim = C;

    llmoo::ModelConfig cfg;
    cfg.arch = "ltx_frac_rope3d";
    cfg.set("input_dim", C);
    cfg.set("n_embd", C);
    cfg.set("n_head", nh);
    cfg.set("head_dim", hd);
    cfg.set("rope_base", 10000.0);
    llmoo::CompiledIR compiled;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, {}, compiled));
    compiled.slot_feature_dims["cond_t"] = 4;

    std::vector<std::unique_ptr<llmoo::Backend>> backends;
    backends.push_back(llmoo::create_cpu_backend());
    if (auto mlx = llmoo::create_backend("mlx")) backends.push_back(std::move(mlx));

    for (auto& b : backends) {
        llmoo::TensorShapeMap ws;
        ASSERT_TRUE(b->init_empty(cfg, {}, 1, ws));
        std::unordered_map<std::string, std::vector<float>> ins = {{"inputs", x_in}, {"cond_t", cond_t}};
        std::unordered_map<std::string, std::vector<float>> outs = {{"logits", {}}};
        ASSERT_TRUE(b->execute_subgraph(compiled, 0, static_cast<int>(compiled.ir.ops.size()), {}, 0, ins, outs))
            << b->name();
        const auto& got = outs["logits"];
        ASSERT_EQ(got.size(), ref.size());
        float max_err = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i]));
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        }
        EXPECT_LT(max_err, 2e-4f) << "Fractional 3D RoPE backend=" << b->name();
        // Verify last 4 passthrough dims per head (60..63) are completely unrotated
        for (int r = 0; r < B * L; ++r) {
            for (int h = 0; h < nh; ++h) {
                for (int d = 60; d < 64; ++d) {
                    const size_t idx = static_cast<size_t>(r) * C + static_cast<size_t>(h) * hd + d;
                    EXPECT_NEAR(got[idx], x_in[idx], 1e-6f);
                }
            }
        }
    }

    // 2. Official 8-step LTX distilled schedule & dynamic token-count flow shift
    llmoo::FlowMatchingScheduler dist_sched;
    dist_sched.configure(8, 2.05f, llmoo::FlowSchedulerKind::LtxDistilled);
    ASSERT_EQ(dist_sched.num_steps(), 8);
    EXPECT_NEAR(dist_sched.sigma_at(0), 1.0f, 1e-6f);
    EXPECT_NEAR(dist_sched.sigma_at(4), 0.975f, 1e-6f);
    EXPECT_NEAR(dist_sched.sigma_at(6), 0.725f, 1e-6f);
    EXPECT_NEAR(dist_sched.sigma_at(7), 0.421875f, 1e-6f);
    EXPECT_NEAR(dist_sched.sigma_at(8), 0.0f, 1e-6f);

    std::vector<float> x(16, 4.0f), v(16, 3.0f);
    for (int i = 0; i < 8; ++i) dist_sched.step(i, v, x);
    for (float val : x) EXPECT_NEAR(val, 1.0f, 1e-4f);

    const float sh_lo = llmoo::FlowMatchingScheduler::ltx_dynamic_shift(512);
    const float sh_hi = llmoo::FlowMatchingScheduler::ltx_dynamic_shift(4096);
    EXPECT_NEAR(sh_lo, std::exp(0.95f), 1e-4f);
    EXPECT_NEAR(sh_hi, std::exp(2.05f), 1e-4f);
    EXPECT_GT(sh_hi, sh_lo);
}

// ============================================================================
// 11. LTX-Video 32x32x8 Causal 3D VAE Decoder: Depth-to-Space, Latent Stats & Causality
// ============================================================================
TEST(VideoGenTest, LtxCausal3DVae32x32x8DepthToSpaceStatsAndCausality) {
    EXPECT_EQ(llmoo::LtxCausal3DVaeDecoder::output_frames_for_latent_t(1, 8), 1);
    EXPECT_EQ(llmoo::LtxCausal3DVaeDecoder::output_frames_for_latent_t(2, 8), 9);
    EXPECT_EQ(llmoo::LtxCausal3DVaeDecoder::output_frames_for_latent_t(3, 8), 17);
    EXPECT_EQ(llmoo::LtxCausal3DVaeDecoder::output_frames_for_latent_t(4, 8), 25);
    EXPECT_EQ(llmoo::LtxCausal3DVaeDecoder::latent_t_for_output_frames(25, 8), 4);
    EXPECT_EQ(llmoo::LtxCausal3DVaeDecoder::latent_t_for_output_frames(1, 8), 1);

    // 1. Direct unit test of depth_to_space_3d (2x2x2 with and without causal first-frame trim)
    {
        std::vector<float> x(16);
        for (int i = 0; i < 16; ++i) x[i] = static_cast<float>(i + 1);
        auto full = llmoo::LtxCausal3DVaeDecoder::depth_to_space_3d(x, 1, 1, 1, 2, 2, 2, 2, /*trim_first_causal=*/false);
        ASSERT_EQ(full.size(), 16u);
        auto trimmed = llmoo::LtxCausal3DVaeDecoder::depth_to_space_3d(x, 1, 1, 1, 2, 2, 2, 2, /*trim_first_causal=*/true);
        ASSERT_EQ(trimmed.size(), 8u); // dropped dt=0, kept dt=1 (1x2x2x2)
        // Channel 0, dt=1, dy=0, dx=0 -> index ((0*2+1)*2+0)*2+0 = 4 => value 5.0f
        EXPECT_FLOAT_EQ(trimmed[0], 5.0f);
        // Channel 1, dt=1, dy=0, dx=0 -> index ((1*2+1)*2+0)*2+0 = 12 => value 13.0f
        EXPECT_FLOAT_EQ(trimmed[1], 13.0f);
    }

    // 2. Load synthetic LTX-Video-VAE-BF16.safetensors with per_channel_statistics & conv_in
    const std::filesystem::path tmp_vae = std::filesystem::temp_directory_path() / "llmoo_test_ltx_vae_bf16.safetensors";
    {
        auto vae_bytes = build_synthetic_safetensors_bytes({
            {"per_channel_statistics.mean-of-means", "F32", {128}, 128u * 4u},
            {"per_channel_statistics.std-of-means",  "F32", {128}, 128u * 4u},
            {"decoder.conv_in.conv.weight",          "BF16", {64, 128, 3, 3, 3}, 64u * 128u * 27u * 2u},
        });
        // Fill non-zero mean & unit std into the safetensors data section
        uint64_t hlen = 0;
        std::memcpy(&hlen, vae_bytes.data(), 8u);
        float* mean_p = reinterpret_cast<float*>(vae_bytes.data() + 8u + hlen);
        float* std_p  = mean_p + 128;
        for (int c = 0; c < 128; ++c) {
            mean_p[c] = 0.25f * ((c & 1) ? 1.0f : -1.0f);
            std_p[c]  = 1.5f;
        }
        std::ofstream ofs(tmp_vae, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(vae_bytes.data()), static_cast<std::streamsize>(vae_bytes.size()));
    }

    llmoo::LtxCausal3DVaeDecoder vae_loaded;
    std::string err;
    ASSERT_TRUE(vae_loaded.load(tmp_vae.string(), &err)) << err;
    EXPECT_TRUE(vae_loaded.is_loaded());
    EXPECT_TRUE(vae_loaded.has_latent_stats());
    std::error_code ec;
    std::filesystem::remove(tmp_vae, ec);

    // 3. Decode [T_lat=3, H_lat=2, W_lat=2, C_lat=128] -> 17 frames at 64x64 (exact 32x32x8!) + causality test
    llmoo::LtxCausal3DVaeDecoder vae;
    const int t_lat = 3, h_lat = 2, w_lat = 2, c_lat = 128;
    std::mt19937 rng(32328);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> z1(static_cast<size_t>(t_lat) * h_lat * w_lat * c_lat);
    for (float& v : z1) v = dist(rng);

    std::vector<std::vector<uint8_t>> frames1;
    bool synth = false;
    ASSERT_TRUE(vae.decode(z1, t_lat, h_lat, w_lat, c_lat, 17, 64, 64, frames1, &synth));
    EXPECT_TRUE(synth);
    ASSERT_EQ(frames1.size(), 17u);
    for (const auto& fr : frames1) ASSERT_EQ(fr.size(), 64u * 64u * 3u);

    // Mutate future latent chunk t=2 -> frames [0..8] MUST remain bit-exact!
    std::vector<float> z2 = z1;
    const size_t per_lat = static_cast<size_t>(h_lat) * w_lat * c_lat;
    for (size_t i = 2 * per_lat; i < z2.size(); ++i) z2[i] += 12.0f;

    std::vector<std::vector<uint8_t>> frames2;
    ASSERT_TRUE(vae.decode(z2, t_lat, h_lat, w_lat, c_lat, 17, 64, 64, frames2));
    ASSERT_EQ(frames2.size(), 17u);
    for (int f = 0; f < 9; ++f) {
        EXPECT_EQ(frames1[static_cast<size_t>(f)], frames2[static_cast<size_t>(f)])
            << "LTX Causal 3D VAE leaked future latent chunk t=2 into frame " << f;
    }
    EXPECT_NE(frames1[16], frames2[16]);

    // Verify per-channel latent un-normalization meaningfully transforms decoded frames
    vae.set_latent_stats(std::vector<float>(128, 1.5f), std::vector<float>(128, 2.0f));
    std::vector<std::vector<uint8_t>> frames_unnorm;
    ASSERT_TRUE(vae.decode(z1, t_lat, h_lat, w_lat, c_lat, 17, 64, 64, frames_unnorm));
    EXPECT_NE(frames1[0], frames_unnorm[0]);
}

// ============================================================================
// 12. LTX-Video-2B End-to-End Pipeline: 8-Step Distilled, TeaCache OFF/ON, Media Containers & T2I
// ============================================================================
TEST(VideoGenTest, LtxVideo2BEndToEndTeaCacheDistilledAndMediaFormats) {
    llmoo::ModelConfig cfg;
    cfg.arch = "ltx_video";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 128);
    cfg.set("patch_in_dim", 128);
    cfg.set("patch_out_dim", 128);
    cfg.set("time_dim", 64);
    cfg.set("text_dim", 64);
    cfg.set("rope_base", 10000.0);

    llmoo::VideoPipeline pipeline(llmoo::VideoArchSpec::ltx_video());
    std::string err;
    ASSERT_TRUE(pipeline.init_dit_synthetic(cfg, /*seed=*/2026, "", &err)) << err;
    ASSERT_TRUE(pipeline.has_teacache_split()) << "Expected LTX-Video IR to expose TeaCache pre/blocks/head split";

    // A. 8-step Distilled mode + TeaCache OFF -> export .avi, .gif, and .mp4 (via ffmpeg or .avi fallback)
    {
        llmoo::VideoGenerationRequest req;
        req.prompt             = "A drone gliding over emerald alpine waterfalls at sunrise, 24fps";
        req.frames             = 9; // T_lat = 2 -> exact 1 + 8*(2-1) = 9 frames
        req.width              = 64;
        req.height             = 64;
        req.steps              = 8;
        req.fps                = 24;
        req.cfg_scale          = 1.0f;
        req.distilled          = true;
        req.teacache_threshold = 0.0f;
        req.seed               = 101;

        llmoo::VideoGenerationResult res;
        ASSERT_TRUE(pipeline.generate(req, res, &err)) << err;
        EXPECT_EQ(res.stats.arch_name, "ltx_video");
        EXPECT_TRUE(res.stats.used_distilled_sched);
        EXPECT_FALSE(res.stats.used_cfg_batch2);
        EXPECT_EQ(res.num_frames, 9);
        EXPECT_EQ(res.stats.teacache_skipped_steps, 0);
        EXPECT_EQ(res.stats.executed_steps, 8);

        // Verify .avi, .gif, and .mp4 outputs
        std::string avi = llmoo::media::encode_mjpeg_avi(res.frames_rgb, res.width, res.height, res.fps);
        llmoo::media::VideoContainerInfo info;
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(avi, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Avi);
        EXPECT_EQ(info.frames, 9);

        std::string gif = llmoo::media::encode_animated_gif(res.frames_rgb, res.width, res.height, res.fps);
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(gif, info));
        EXPECT_EQ(info.format, llmoo::media::VideoFormat::Gif);

        const std::filesystem::path tmp_mp4 = std::filesystem::temp_directory_path() / "llmoo_test_ltx_distilled.mp4";
        std::string actual_path, status;
        ASSERT_TRUE(llmoo::media::save_video_file(tmp_mp4.string(), res.frames_rgb, res.width, res.height, res.fps,
                                                  llmoo::media::VideoFormat::Auto, &actual_path, &status)) << status;
        std::ifstream ifs(actual_path, std::ios::binary);
        std::string mp4_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ASSERT_TRUE(llmoo::media::inspect_video_bytes(mp4_bytes, info));
        EXPECT_EQ(info.format, llmoo::media::has_ffmpeg() ? llmoo::media::VideoFormat::Mp4 : llmoo::media::VideoFormat::Avi);
        std::error_code ec;
        std::filesystem::remove(actual_path, ec);
    }

    // B. Full Flow-Matching schedule + CFG Batch=2 Fusion + TeaCache ON
    {
        llmoo::VideoGenerationRequest req;
        req.prompt             = "Cyberpunk tram rolling through misty Tokyo neon streets";
        req.frames             = 9;
        req.width              = 64;
        req.height             = 64;
        req.steps              = 12;
        req.fps                = 24;
        req.cfg_scale          = 3.0f;
        req.teacache_threshold = 1.40f;
        req.seed               = 202;

        llmoo::VideoGenerationResult res;
        ASSERT_TRUE(pipeline.generate(req, res, &err)) << err;
        EXPECT_EQ(res.stats.arch_name, "ltx_video");
        EXPECT_FALSE(res.stats.used_distilled_sched);
        EXPECT_TRUE(res.stats.used_cfg_batch2);
        EXPECT_EQ(res.num_frames, 9);
        EXPECT_GT(res.stats.teacache_skipped_steps, 0)
            << "Expected TeaCache to skip middle steps on LTX-Video-2B 12-step run";
        EXPECT_LE(res.stats.teacache_skipped_steps, 9);
        std::printf("[VideoGenTest] E2E LTX-Video (%s): TEACACHE_SKIPPED_STEPS=%d/%d VID_STEPS_PER_SEC=%.2f VID_FPS=%.2f\n",
                    res.stats.backend_name.c_str(),
                    res.stats.teacache_skipped_steps, res.stats.total_steps,
                    res.stats.vid_steps_per_sec, res.stats.vid_fps);
    }

    // C. LTX-Video Single-Frame Text-to-Image mode (frames == 1 -> PNG)
    {
        llmoo::VideoGenerationRequest req;
        req.prompt             = "Macro photograph of a dewdrop on a lotus petal, golden hour";
        req.frames             = 1;
        req.width              = 64;
        req.height             = 64;
        req.steps              = 8;
        req.cfg_scale          = 1.0f;
        req.distilled          = true;
        req.teacache_threshold = 0.0f;
        req.seed               = 303;

        llmoo::VideoGenerationResult res;
        ASSERT_TRUE(pipeline.generate(req, res, &err)) << err;
        EXPECT_EQ(res.num_frames, 1);
        EXPECT_TRUE(res.stats.used_distilled_sched);
        std::string png = llmoo::media::encode_rgb_png(res.frames_rgb[0], res.width, res.height);
        llmoo::media::ImageInfo img_info;
        ASSERT_TRUE(llmoo::media::inspect_or_decode_image(png, img_info));
        EXPECT_EQ(img_info.width, 64);
        EXPECT_EQ(img_info.height, 64);
    }
}

// ============================================================================
// 13. Diffusers PixArt-XL-2 Out-of-the-Box Support (pos_embed.proj + Parameterless AdaLN LN)
// ============================================================================
TEST(VideoGenTest, DiffusersPixArtOutOfTheBoxLoadAndRun) {
    // Build a synthetic Diffusers PixArt-XL-2-layout .safetensors (pos_embed.proj, transformer_blocks,
    // proj_out, and NO norm1/norm2/norm_out weights due to elementwise_affine=False AdaLN LayerNorm).
    constexpr int D = 64, FF = 256, IN_C = 4, P = 2, PATCH_OUT = 32;
    const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, size_t>> specs = {
        {"pos_embed.proj.weight",                       "F32", {D, IN_C, P, P}, static_cast<size_t>(D * IN_C * P * P) * 4u},
        {"pos_embed.proj.bias",                         "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.0.attn1.to_q.weight",      "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.0.attn1.to_q.bias",        "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.0.attn1.to_k.weight",      "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.0.attn1.to_k.bias",        "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.0.attn1.to_v.weight",      "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.0.attn1.to_v.bias",        "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.0.attn1.to_out.0.weight",  "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.0.attn1.to_out.0.bias",    "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.0.ff.net.0.proj.weight",   "F32", {FF, D},         static_cast<size_t>(FF * D) * 4u},
        {"transformer_blocks.0.ff.net.0.proj.bias",     "F32", {FF},            static_cast<size_t>(FF) * 4u},
        {"transformer_blocks.0.ff.net.2.weight",        "F32", {D, FF},         static_cast<size_t>(D * FF) * 4u},
        {"transformer_blocks.0.ff.net.2.bias",          "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.1.attn1.to_q.weight",      "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.1.attn1.to_q.bias",        "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.1.attn1.to_k.weight",      "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.1.attn1.to_k.bias",        "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.1.attn1.to_v.weight",      "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.1.attn1.to_v.bias",        "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.1.attn1.to_out.0.weight",  "F32", {D, D},          static_cast<size_t>(D * D) * 4u},
        {"transformer_blocks.1.attn1.to_out.0.bias",    "F32", {D},             static_cast<size_t>(D) * 4u},
        {"transformer_blocks.1.ff.net.0.proj.weight",   "F32", {FF, D},         static_cast<size_t>(FF * D) * 4u},
        {"transformer_blocks.1.ff.net.0.proj.bias",     "F32", {FF},            static_cast<size_t>(FF) * 4u},
        {"transformer_blocks.1.ff.net.2.weight",        "F32", {D, FF},         static_cast<size_t>(D * FF) * 4u},
        {"transformer_blocks.1.ff.net.2.bias",          "F32", {D},             static_cast<size_t>(D) * 4u},
        {"proj_out.weight",                             "F32", {PATCH_OUT, D},  static_cast<size_t>(PATCH_OUT * D) * 4u},
        {"proj_out.bias",                               "F32", {PATCH_OUT},     static_cast<size_t>(PATCH_OUT) * 4u},
    };
    auto st_bytes = build_synthetic_safetensors_bytes(specs);
    uint64_t hlen = 0;
    std::memcpy(&hlen, st_bytes.data(), 8u);
    std::mt19937 rng(202612);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    float* fdata = reinterpret_cast<float*>(st_bytes.data() + 8u + hlen);
    const size_t nfloats = (st_bytes.size() - 8u - static_cast<size_t>(hlen)) / 4u;
    for (size_t i = 0; i < nfloats; ++i) fdata[i] = dist(rng);

    // 1. Header-only metadata inspection (must register synthesized ln1/ln2/final_ln shapes with empty bytes)
    {
        llmoo::io::ParsedModel meta;
        std::string err;
        ASSERT_TRUE(llmoo::io::inspect_model_metadata_memory(st_bytes.data(), st_bytes.size(), meta, &err,
                                                             "PixArt-XL-2-synthetic.safetensors")) << err;
        EXPECT_EQ(meta.cfg.arch, "image_gen");
        EXPECT_EQ(meta.cfg.get_int("n_embd"), D);
        EXPECT_EQ(meta.cfg.get_int("n_layer"), 2);
        EXPECT_EQ(meta.cfg.get_int("n_ff"), FF);
        EXPECT_EQ(meta.cfg.get_int("input_dim"), IN_C * P * P);
        EXPECT_EQ(meta.cfg.get_int("patch_dim"), PATCH_OUT);
        EXPECT_EQ(meta.weight_shapes.size(), meta.tensors.size());
        for (const char* w : {"dit.blk.0.ln1.weight", "dit.blk.0.ln2.weight",
                              "dit.blk.1.ln1.weight", "dit.blk.1.ln2.weight", "final_ln.weight"}) {
            ASSERT_TRUE(meta.weight_shapes.count(w) > 0) << "Missing synthesized shape: " << w;
            EXPECT_EQ(meta.weight_shapes[w].dims, (std::vector<int64_t>{D}));
            EXPECT_EQ(meta.weight_shapes[w].dtype, llmoo::DType::F32);
        }
        for (const auto& t : meta.tensors) {
            EXPECT_TRUE(t.bytes.empty()) << "metadata_only must keep bytes empty for: " << t.name;
        }
    }

    // 2. Full load + arch/image_gen.oom compile + execution parity across CPU & MLX
    llmoo::io::ParsedModel parsed;
    std::string err;
    ASSERT_TRUE(llmoo::io::load_model_memory(st_bytes.data(), st_bytes.size(), 512, parsed, &err,
                                             nullptr, 0, "PixArt-XL-2-synthetic.safetensors")) << err;
    // Verify synthesized unit-1.0f weights
    int synth_found = 0;
    for (const auto& td : parsed.tensors) {
        if (td.name == "dit.blk.0.ln1.weight" || td.name == "dit.blk.1.ln2.weight" || td.name == "final_ln.weight") {
            ++synth_found;
            ASSERT_EQ(td.bytes.size(), static_cast<size_t>(D) * 4u);
            const auto* fp = reinterpret_cast<const float*>(td.bytes.data());
            for (int c = 0; c < D; ++c) EXPECT_FLOAT_EQ(fp[c], 1.0f);
        }
    }
    EXPECT_EQ(synth_found, 3);

    // Also verify streaming load emits the synthesized LayerNorm weights
    {
        llmoo::ModelConfig    st_cfg;
        llmoo::VocabData      st_voc;
        llmoo::TensorShapeMap st_ws;
        int streamed_ln = 0;
        auto pread_mem = [&](size_t off, uint8_t* dst, size_t n) -> bool {
            if (off + n > st_bytes.size()) return false;
            std::memcpy(dst, st_bytes.data() + off, n);
            return true;
        };
        ASSERT_TRUE(llmoo::io::load_model_pread_streaming(
            pread_mem, st_bytes.size(), 512, st_cfg, st_voc, st_ws,
            [&](llmoo::io::RawTensorData&& td) -> bool {
                if (td.name == "dit.blk.0.ln1.weight" || td.name == "dit.blk.0.ln2.weight" ||
                    td.name == "dit.blk.1.ln1.weight" || td.name == "dit.blk.1.ln2.weight" ||
                    td.name == "final_ln.weight") {
                    ++streamed_ln;
                }
                return true;
            },
            &err, nullptr, 0, "PixArt-XL-2-synthetic.safetensors")) << err;
        EXPECT_EQ(streamed_ln, 5);
    }

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build("image_gen", parsed.cfg, parsed.weight_shapes, ir));
    llmoo::CompiledIR compiled;
    ASSERT_TRUE(llmoo::compile_ir(ir, parsed.cfg, parsed.weight_shapes, compiled, &err)) << err;

    const int L = 16;
    std::vector<float> patch_in(static_cast<size_t>(L * IN_C * P * P));
    for (float& v : patch_in) v = dist(rng) * 4.0f;

    std::vector<float> cpu_out;
    {
        auto b = llmoo::create_cpu_backend();
        llmoo::ModelConfig bcfg;
        llmoo::VocabData bvoc;
        llmoo::TensorShapeMap bws;
        ASSERT_TRUE(b->load_parsed_model(parsed, bcfg, bvoc, bws));
        ASSERT_TRUE(b->forward_batch(compiled, patch_in, L, cpu_out));
        ASSERT_EQ(cpu_out.size(), static_cast<size_t>(L * PATCH_OUT));
        for (float v : cpu_out) {
            ASSERT_TRUE(std::isfinite(v));
            EXPECT_GT(v, 0.0f);
            EXPECT_LT(v, 1.0f);
        }
    }
    if (auto mlx = llmoo::create_backend("mlx")) {
        llmoo::ModelConfig bcfg;
        llmoo::VocabData bvoc;
        llmoo::TensorShapeMap bws;
        ASSERT_TRUE(mlx->load_parsed_model(parsed, bcfg, bvoc, bws));
        std::vector<float> mlx_out;
        ASSERT_TRUE(mlx->forward_batch(compiled, patch_in, L, mlx_out));
        ASSERT_EQ(mlx_out.size(), cpu_out.size());
        float max_err = 0.0f;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            max_err = std::max(max_err, std::fabs(mlx_out[i] - cpu_out[i]));
        }
        EXPECT_LT(max_err, 5e-3f);
    }

    // 3. If real PixArt-XL-2-512x512-dit.safetensors exists on disk, verify fast header-only inspection
    const std::filesystem::path real_pixart = "/Users/suremoon/workspace/llmoo/models/PixArt-XL-2-512x512-dit.safetensors";
    std::error_code ec;
    if (std::filesystem::is_regular_file(real_pixart, ec)) {
        llmoo::io::ParsedModel rmeta;
        std::string rerr;
        ASSERT_TRUE(llmoo::io::inspect_model_metadata_file(real_pixart.string(), rmeta, &rerr)) << rerr;
        EXPECT_EQ(rmeta.cfg.arch, "image_gen");
        EXPECT_EQ(rmeta.cfg.get_int("n_embd"), 1152);
        EXPECT_EQ(rmeta.cfg.get_int("n_layer"), 28);
        EXPECT_EQ(rmeta.cfg.get_int("n_ff"), 4608);
        EXPECT_EQ(rmeta.cfg.get_int("input_dim"), 16);
        EXPECT_EQ(rmeta.cfg.get_int("patch_dim"), 32);
        EXPECT_TRUE(rmeta.weight_shapes.count("patch_embed.weight") > 0);
        EXPECT_TRUE(rmeta.weight_shapes.count("dit.blk.0.ln1.weight") > 0);
        EXPECT_TRUE(rmeta.weight_shapes.count("dit.blk.27.ln2.weight") > 0);
        EXPECT_TRUE(rmeta.weight_shapes.count("final_ln.weight") > 0);
        llmoo::ModelIR rir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("image_gen", rmeta.cfg, rmeta.weight_shapes, rir));
        llmoo::CompiledIR rcomp;
        ASSERT_TRUE(llmoo::compile_ir(rir, rmeta.cfg, rmeta.weight_shapes, rcomp, &rerr)) << rerr;
    }
}

// ============================================================================
// 14. HuggingFace Unigram tokenizer.json Viterbi DP, Sidecar Auto-Discovery & T5 Padding Mask
// ============================================================================
TEST(VideoGenTest, Umt5UnigramTokenizerViterbiAndSidecarDiscovery) {
    // 1. Default text_seq_len must be 0 (auto/dynamic) with max_text_seq_len = 4096
    llmoo::VideoGenerationRequest default_req;
    EXPECT_EQ(default_req.text_seq_len, 0);
    EXPECT_EQ(default_req.max_text_seq_len, 4096);

    const auto tmp_dir = std::filesystem::temp_directory_path() / "llmoo_test_unigram_tok";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);

    // 2. Build a HuggingFace Unigram tokenizer.json containing:
    //    - Real T5-v1.1 ground-truth pieces & log-prob scores for "hello world",
    //      "A golden retriever running on a sunlit beach, cinematic 4k", and "你好世界 hello"
    //    - A classic Viterbi vs greedy counterexample:
    //      "▁abcd" -> greedy picks "▁abc"(-10) + "d"(-10) = -20, whereas exact Viterbi picks "▁ab"(-2) + "cd"(-2) = -4!
    const auto t5_tok_path = tmp_dir / "t5_unigram.tokenizer.json";
    {
        nlohmann::json tj = {
            {"version", "1.0"},
            {"added_tokens", nlohmann::json::array({
                {{"id", 0}, {"content", "<pad>"}, {"special", true}},
                {{"id", 1}, {"content", "</s>"},  {"special", true}},
                {{"id", 2}, {"content", "<unk>"}, {"special", true}},
            })},
            {"normalizer", {
                {"type", "Sequence"},
                {"normalizers", nlohmann::json::array({
                    {{"type", "Precompiled"}},
                    {{"type", "Strip"}, {"strip_left", false}, {"strip_right", true}},
                    {{"type", "Replace"}, {"pattern", {{"Regex", " {2,}"}}}, {"content", "\xe2\x96\x81"}},
                })},
            }},
            {"pre_tokenizer", {
                {"type", "Metaspace"},
                {"replacement", "\xe2\x96\x81"},
                {"add_prefix_space", true},
            }},
            {"model", {
                {"type", "Unigram"},
                {"unk_id", 2},
                {"byte_fallback", false},
                {"vocab", nlohmann::json::array({
                    {"<pad>", 0.0},
                    {"</s>", 0.0},
                    {"<unk>", 0.0},
                    {"\xe2\x96\x81", -2.01229286},
                    {",", -3.64924741},
                    {"a", -4.09710455},
                    {"r", -4.8},
                    {"k", -5.2},
                    {"\xe2\x96\x81" "hello", -7.5},
                    {"\xe2\x96\x81" "world", -6.2},
                    {"\xe2\x96\x81" "A", -5.1},
                    {"\xe2\x96\x81" "golden", -8.0},
                    {"\xe2\x96\x81" "retrieve", -9.5},
                    {"\xe2\x96\x81" "running", -7.4},
                    {"\xe2\x96\x81" "on", -4.5},
                    {"\xe2\x96\x81" "sun", -7.1},
                    {"lit", -8.2},
                    {"\xe2\x96\x81" "beach", -7.8},
                    {"\xe2\x96\x81" "cinema", -8.1},
                    {"tic", -7.0},
                    {"\xe2\x96\x81" "4", -6.5},
                    // Viterbi vs greedy trap:
                    {"\xe2\x96\x81" "abc", -10.0}, // id=21 (longer but worse score!)
                    {"d", -10.0},                  // id=22
                    {"\xe2\x96\x81" "ab", -2.0},   // id=23 (Viterbi optimal!)
                    {"cd", -2.0},                  // id=24 (Viterbi optimal!)
                })},
            }},
        };
        std::ofstream ofs(t5_tok_path);
        ofs << tj.dump();
    }

    llmoo::Umt5TextEncoder enc;
    std::string err;
    ASSERT_TRUE(enc.load_tokenizer_json(t5_tok_path.string(), &err)) << err;
    EXPECT_EQ(enc.tokenizer_vocab_size(), 25u);
    EXPECT_EQ(enc.pad_token_id(), 0);
    EXPECT_EQ(enc.eos_token_id(), 1);
    EXPECT_EQ(enc.unk_token_id(), 2);

    // Exact Viterbi DP beats greedy longest-match on "abcd"
    {
        int unks = 0, reals = 0;
        auto ids = enc.tokenize("abcd", 8, &unks, &reals);
        ASSERT_EQ(ids.size(), 8u);
        EXPECT_EQ(ids[0], 23) << "Viterbi must choose '▁ab' (-2) over greedy '▁abc' (-10)";
        EXPECT_EQ(ids[1], 24) << "Viterbi must choose 'cd' (-2)";
        EXPECT_EQ(ids[2], 1);  // </s>
        EXPECT_EQ(ids[3], 0);  // <pad>
        EXPECT_EQ(unks, 0);
        EXPECT_EQ(reals, 2);
    }

    // Exact T5 sentence segmentation + trailing </s> + <pad> + fullwidth comma NFKC
    {
        auto ids = enc.tokenize("A golden retriever running on a sunlit beach, cinematic 4k", 32);
        const std::vector<int32_t> expected_prefix = {10, 11, 12, 6, 13, 14, 3, 5, 15, 16, 17, 4, 18, 19, 20, 7, 1};
        ASSERT_GE(ids.size(), expected_prefix.size());
        for (size_t i = 0; i < expected_prefix.size(); ++i) {
            EXPECT_EQ(ids[i], expected_prefix[i]) << "Mismatch at token " << i;
        }
        for (size_t i = expected_prefix.size(); i < ids.size(); ++i) {
            EXPECT_EQ(ids[i], 0);
        }
    }

    // Unknown CJK codepoints fuse into single <unk> (id=2) and fullwidth comma '，' normalizes to ',' (id=4)
    {
        int unks = 0, reals = 0;
        auto ids = enc.tokenize("你好世界，hello", 12, &unks, &reals);
        // '▁' (3), '<unk>' (2, fused for 你好世界), ',' (4), 'hello' -> wait: no space after comma -> '▁' + 你好世界 + ',' + ...
        auto ids2 = enc.tokenize("你好世界 hello", 12, &unks, &reals);
        EXPECT_EQ(ids2[0], 3); // ▁
        EXPECT_EQ(ids2[1], 2); // fused <unk> for 你好世界
        EXPECT_EQ(ids2[2], 8); // ▁hello
        EXPECT_EQ(ids2[3], 1); // </s>
        EXPECT_EQ(unks, 1);
        EXPECT_EQ(reals, 3);
        EXPECT_EQ(ids[2], 4);  // fullwidth '，' -> ASCII ','
    }

    // Empty prompt -> [</s>, <pad>, ...]
    {
        auto ids = enc.tokenize("", 4);
        EXPECT_EQ(ids, (std::vector<int32_t>{1, 0, 0, 0}));
    }

    // 3. UMT5-style tokenizer.json with unk_id = 3 (id=2 is <s>) + CJK vocabulary
    const auto umt5_tok_path = tmp_dir / "umt5_unigram.tokenizer.json";
    {
        nlohmann::json uj = {
            {"version", "1.0"},
            {"added_tokens", nlohmann::json::array({
                {{"id", 0}, {"content", "<pad>"}, {"special", true}},
                {{"id", 1}, {"content", "</s>"},  {"special", true}},
                {{"id", 2}, {"content", "<s>"},   {"special", true}},
                {{"id", 3}, {"content", "<unk>"}, {"special", true}},
            })},
            {"normalizer", {
                {"type", "Replace"}, {"pattern", {{"Regex", " {2,}"}}}, {"content", " "},
            }},
            {"model", {
                {"type", "Unigram"},
                {"unk_id", 3},
                {"vocab", nlohmann::json::array({
                    {"<pad>", 0.0},
                    {"</s>", 0.0},
                    {"<s>", 0.0},
                    {"<unk>", 0.0},
                    {"\xe2\x96\x81", -2.5},
                    {"\xe4\xbd\xa0", -5.0},        // 你
                    {"\xe5\xa5\xbd", -5.1},        // 好
                    {"\xe4\xb8\x96\xe7\x95\x8c", -4.8}, // 世界
                    {"\xe2\x96\x81hello", -6.0},
                })},
            }},
        };
        std::ofstream ofs(umt5_tok_path);
        ofs << uj.dump();
    }
    {
        llmoo::Umt5TextEncoder uenc;
        ASSERT_TRUE(uenc.load_tokenizer_json(umt5_tok_path.string(), &err)) << err;
        EXPECT_EQ(uenc.unk_token_id(), 3);
        int unks = 0, reals = 0;
        auto ids = uenc.tokenize("你好世界 hello", 10, &unks, &reals);
        EXPECT_EQ(unks, 0);
        EXPECT_EQ(ids[0], 4); // ▁
        EXPECT_EQ(ids[1], 5); // 你
        EXPECT_EQ(ids[2], 6); // 好
        EXPECT_EQ(ids[3], 7); // 世界
        EXPECT_EQ(ids[4], 8); // ▁hello
        EXPECT_EQ(ids[5], 1); // </s>
    }

    // 4. Sidecar auto-discovery (<gguf_stem>.tokenizer.json) on vocab-less GGUF + T5 padding mask invariance
    const auto gguf_path    = tmp_dir / "tiny_t5_novocab.gguf";
    const auto sidecar_path = tmp_dir / "tiny_t5_novocab.tokenizer.json";
    std::filesystem::copy_file(t5_tok_path, sidecar_path, std::filesystem::copy_options::overwrite_existing, ec);
    {
        constexpr uint64_t D = 32, V = 32, FF = 64, NH = 4, NB = 32;
        auto gguf_bytes = build_synthetic_gguf_v3_bytes("t5encoder", {
            {"token_embd.weight",          0u, {D, V},   static_cast<size_t>(D * V * 4u)},
            {"enc.blk.0.attn_norm.weight", 0u, {D},      static_cast<size_t>(D * 4u)},
            {"enc.blk.0.attn_q.weight",    0u, {D, D},   static_cast<size_t>(D * D * 4u)},
            {"enc.blk.0.attn_k.weight",    0u, {D, D},   static_cast<size_t>(D * D * 4u)},
            {"enc.blk.0.attn_v.weight",    0u, {D, D},   static_cast<size_t>(D * D * 4u)},
            {"enc.blk.0.attn_o.weight",    0u, {D, D},   static_cast<size_t>(D * D * 4u)},
            {"enc.blk.0.attn_rel_b.weight",0u, {NH, NB}, static_cast<size_t>(NH * NB * 4u)},
            {"enc.blk.0.ffn_norm.weight",  0u, {D},      static_cast<size_t>(D * 4u)},
            {"enc.blk.0.ffn_gate.weight",  0u, {D, FF},  static_cast<size_t>(D * FF * 4u)},
            {"enc.blk.0.ffn_up.weight",    0u, {D, FF},  static_cast<size_t>(D * FF * 4u)},
            {"enc.blk.0.ffn_down.weight",  0u, {FF, D},  static_cast<size_t>(FF * D * 4u)},
            {"enc.output_norm.weight",     0u, {D},      static_cast<size_t>(D * 4u)},
        });
        // Fill non-zero deterministic weights in the data section (at end of GGUF)
        const size_t data_bytes = (D * V + D + 4 * D * D + NH * NB + D + 3 * D * FF + D) * 4u;
        // Write deterministic floats across the tensor payload region
        std::mt19937 rng(1337);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        const size_t data_start = gguf_bytes.size() - ((data_bytes + 31u) & ~31u);
        (void)data_start;
        // Simpler: build safetensors? Wait: test GGUF specifically since city96 is GGUF!
        // Fill every aligned tensor payload at the tail cleanly by parsing tensor offsets or setting non-zero floats after header
        size_t hdr_end = gguf_bytes.size();
        {
            // Find exact aligned start of tensor data using total padded tensor sizes
            size_t total_padded = 0;
            for (size_t nb : {D * V * 4u, D * 4u, D * D * 4u, D * D * 4u, D * D * 4u, D * D * 4u,
                              NH * NB * 4u, D * 4u, D * FF * 4u, D * FF * 4u, FF * D * 4u, D * 4u}) {
                total_padded += (nb + 31u) & ~31u;
            }
            hdr_end = gguf_bytes.size() - total_padded;
        }
        float* fp = reinterpret_cast<float*>(gguf_bytes.data() + hdr_end);
        const size_t n_fl = (gguf_bytes.size() - hdr_end) / 4u;
        for (size_t i = 0; i < n_fl; ++i) fp[i] = nd(rng);

        std::ofstream ofs(gguf_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(gguf_bytes.data()), static_cast<std::streamsize>(gguf_bytes.size()));
    }

    llmoo::Umt5TextEncoder auto_enc;
    ASSERT_TRUE(auto_enc.load(gguf_path.string(), &err)) << err;
    EXPECT_EQ(auto_enc.tokenizer_vocab_size(), 25u) << "Expected auto-discovery of <stem>.tokenizer.json";
    EXPECT_EQ(auto_enc.loaded_tokenizer_path(), sidecar_path.string());

    // Padding-mask invariance: real tokens [0..2] ("▁hello", "▁world", "</s>") must be bit-exact
    // regardless of whether seq_len is 8 or 64, and all padded rows [3..seq_len) must be exact 0.0f!
    bool synth1 = true, synth2 = true;
    auto emb8  = auto_enc.encode("hello world", 8,  32, &synth1);
    auto emb64 = auto_enc.encode("hello world", 64, 32, &synth2);
    EXPECT_FALSE(synth1);
    EXPECT_FALSE(synth2);
    ASSERT_EQ(emb8.size(),  8u * 32u);
    ASSERT_EQ(emb64.size(), 64u * 32u);
    float real_norm = 0.0f;
    for (size_t i = 0; i < 3u * 32u; ++i) {
        EXPECT_FLOAT_EQ(emb8[i], emb64[i]) << "Padding corrupted real token embedding at index " << i;
        real_norm += emb8[i] * emb8[i];
    }
    EXPECT_GT(real_norm, 1e-4f);
    for (size_t i = 3u * 32u; i < emb64.size(); ++i) {
        EXPECT_FLOAT_EQ(emb64[i], 0.0f) << "Padded position must be zeroed at index " << i;
    }

    // 5. Dynamic model-adaptive prompt length (>300 tokens expands L_txt above 256 without truncating at 32 or 256!)
    {
        std::string long_prompt;
        for (int i = 0; i < 180; ++i) {
            if (i > 0) long_prompt += ' ';
            long_prompt += "hello world";
        }
        // 180 * 2 = 360 real tokens + 1 EOS = 361 tokens!
        const int cnt = auto_enc.count_tokens(long_prompt, 4096);
        EXPECT_EQ(cnt, 361) << "Dynamic count_tokens must not truncate at 32 or 256";
        auto long_ids = auto_enc.tokenize(long_prompt, 512);
        ASSERT_EQ(long_ids.size(), 512u);
        EXPECT_EQ(long_ids[359], 9); // last "▁world" at index 359
        EXPECT_EQ(long_ids[360], 1); // </s> at index 360
        EXPECT_EQ(long_ids[361], 0); // <pad>

        // Verify end-to-end VideoPipeline::generate dynamically expands resolved_text_seq_len > 256 (368)
        // for a >300-token prompt while keeping short prompts compact at 64!
        llmoo::ModelConfig ltx_cfg;
        ltx_cfg.arch = "ltx_video";
        ltx_cfg.set("n_embd", 32);
        ltx_cfg.set("n_layer", 1);
        ltx_cfg.set("n_head", 2);
        ltx_cfg.set("head_dim", 16);
        ltx_cfg.set("n_ff", 64);
        ltx_cfg.set("patch_in_dim", 128);
        ltx_cfg.set("patch_out_dim", 128);
        ltx_cfg.set("time_dim", 32);
        ltx_cfg.set("text_dim", 32);
        ltx_cfg.set("rope_base", 10000.0);

        llmoo::VideoPipeline pipe(llmoo::VideoArchSpec::ltx_video());
        ASSERT_TRUE(pipe.init_dit_synthetic(ltx_cfg, 11, "cpu", &err)) << err;
        ASSERT_TRUE(pipe.init_t5(gguf_path.string(), &err)) << err;

        llmoo::VideoGenerationRequest long_req;
        long_req.prompt                 = long_prompt;
        long_req.frames                 = 1;
        long_req.width                  = 64;
        long_req.height                 = 64;
        long_req.steps                  = 1;
        long_req.cfg_scale              = 1.0f;
        long_req.teacache_threshold     = 0.0f;
        long_req.unload_t5_after_encode = false;
        // text_seq_len == 0 (auto/dynamic), max_text_seq_len == 4096

        llmoo::VideoGenerationResult long_res;
        ASSERT_TRUE(pipe.generate(long_req, long_res, &err)) << err;
        EXPECT_GT(long_res.stats.resolved_text_seq_len, 256)
            << "361-token prompt must dynamically expand L_txt above 256!";
        EXPECT_EQ(long_res.stats.resolved_text_seq_len, 368); // ((361 + 15) / 16) * 16 == 368

        // Short prompt stays compact at 64 (zero wasted pad FLOPs)
        llmoo::VideoGenerationRequest short_req = long_req;
        short_req.prompt = "hello world";
        llmoo::VideoGenerationResult short_res;
        ASSERT_TRUE(pipe.generate(short_req, short_res, &err)) << err;
        EXPECT_EQ(short_res.stats.resolved_text_seq_len, 64);

        // Explicit max_text_seq_len ceiling respected
        llmoo::VideoGenerationRequest cap_req = long_req;
        cap_req.max_text_seq_len = 256;
        llmoo::VideoGenerationResult cap_res;
        ASSERT_TRUE(pipe.generate(cap_req, cap_res, &err)) << err;
        EXPECT_EQ(cap_res.stats.resolved_text_seq_len, 256);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

// ============================================================================
// 15. Real 94-Tensor LtxCausal3DVaeEncoder: Patchify, Causality, Normalize & Round-Trip
// ============================================================================
TEST(VideoGenTest, LtxCausal3DVaeEncoder94TensorShapeCausalityAndRoundTrip) {
    // 1. Verify patchify_spatial_4x4 exact channel layout (c * 4 + dx) * 4 + dy
    {
        const int T = 1, H = 8, W = 8;
        std::vector<float> rgb(static_cast<size_t>(T) * H * W * 3u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                for (int c = 0; c < 3; ++c) {
                    rgb[(static_cast<size_t>(y) * W + x) * 3u + c] =
                        static_cast<float>(c * 1000 + y * 10 + x);
                }
            }
        }
        auto p = llmoo::LtxCausal3DVaeEncoder::patchify_spatial_4x4(rgb, T, H, W);
        ASSERT_EQ(p.size(), static_cast<size_t>(T) * 2u * 2u * 48u);
        // Check patch (y=1, x=1) subpixel (dy=2, dx=3, c=2) -> original (y=6, x=7, c=2)
        const float* p11 = p.data() + (1u * 2u + 1u) * 48u;
        EXPECT_FLOAT_EQ(p11[(2 * 4 + 3) * 4 + 2], 2067.0f);
    }

    // 2. Verify aspect-preserving center_crop_resize_rgb
    {
        const int sw = 128, sh = 64;
        std::vector<uint8_t> img(static_cast<size_t>(sw) * sh * 3u, 0u);
        // Paint center 64x64 square bright red (250, 20, 10), outer left/right wings blue (0, 0, 255)
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const size_t i = (static_cast<size_t>(y) * sw + x) * 3u;
                if (x >= 32 && x < 96) { img[i] = 250; img[i + 1] = 20; img[i + 2] = 10; }
                else                   { img[i] = 0;   img[i + 1] = 0;  img[i + 2] = 255; }
            }
        }
        auto sq = llmoo::VideoPipeline::center_crop_resize_rgb(img, sw, sh, 32, 32);
        ASSERT_EQ(sq.size(), 32u * 32u * 3u);
        // Center crop of 128x64 -> 32x32 should capture strictly the red center square!
        EXPECT_GT(sq[0], 200u);
        EXPECT_LT(sq[2], 30u);
    }

    // 3. Build a complete 94-tensor synthetic LTX-Video VAE encoder + stats safetensors file
    const auto tmp_vae = std::filesystem::temp_directory_path() / "llmoo_test_ltx_vae_94_enc.safetensors";
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, size_t>> specs;
    auto add_conv = [&](const std::string& base, int co, int ci, int k) {
        const size_t w_el = static_cast<size_t>(co) * ci * k * k * k;
        specs.emplace_back(base + ".weight", "BF16", std::vector<int64_t>{co, ci, k, k, k}, w_el * 2u);
        specs.emplace_back(base + ".bias",   "BF16", std::vector<int64_t>{co},              static_cast<size_t>(co) * 2u);
    };
    auto add_res_same = [&](const std::string& pfx, int c) {
        add_conv(pfx + ".conv1.conv", c, c, 3);
        add_conv(pfx + ".conv2.conv", c, c, 3);
    };
    auto add_res_change = [&](const std::string& pfx, int ci, int co) {
        add_conv(pfx + ".conv1.conv", co, ci, 3);
        add_conv(pfx + ".conv2.conv", co, co, 3);
        add_conv(pfx + ".conv_shortcut", co, ci, 1);
        specs.emplace_back(pfx + ".norm3.norm.weight", "BF16", std::vector<int64_t>{ci}, static_cast<size_t>(ci) * 2u);
        specs.emplace_back(pfx + ".norm3.norm.bias",   "BF16", std::vector<int64_t>{ci}, static_cast<size_t>(ci) * 2u);
    };

    // Exact 94 encoder tensors matching ComfyUI VideoVAE(version=0)
    add_conv("encoder.conv_in.conv", 128, 48, 3);
    for (int r = 0; r < 4; ++r) add_res_same("encoder.down_blocks.0.res_blocks." + std::to_string(r), 128);
    add_conv("encoder.down_blocks.1.conv", 128, 128, 3);
    add_res_change("encoder.down_blocks.2", 128, 256);
    for (int r = 0; r < 3; ++r) add_res_same("encoder.down_blocks.3.res_blocks." + std::to_string(r), 256);
    add_conv("encoder.down_blocks.4.conv", 256, 256, 3);
    add_res_change("encoder.down_blocks.5", 256, 512);
    for (int r = 0; r < 3; ++r) add_res_same("encoder.down_blocks.6.res_blocks." + std::to_string(r), 512);
    add_conv("encoder.down_blocks.7.conv", 512, 512, 3);
    for (int r = 0; r < 3; ++r) add_res_same("encoder.down_blocks.8.res_blocks." + std::to_string(r), 512);
    for (int r = 0; r < 4; ++r) add_res_same("encoder.down_blocks.9.res_blocks." + std::to_string(r), 512);
    add_conv("encoder.conv_out.conv", 129, 512, 3);
    ASSERT_EQ(specs.size(), 94u) << "Expected exact 94 LTX encoder tensors";

    // Add per_channel_statistics
    specs.emplace_back("per_channel_statistics.mean-of-means", "F32", std::vector<int64_t>{128}, 128u * 4u);
    specs.emplace_back("per_channel_statistics.std-of-means",  "F32", std::vector<int64_t>{128}, 128u * 4u);

    auto vae_bytes = build_synthetic_safetensors_bytes(specs);
    uint64_t hlen = 0;
    std::memcpy(&hlen, vae_bytes.data(), 8u);
    // Fill small non-zero BF16 weights (0x3B00 ~= +0.002f, 0xBB00 ~= -0.002f) so outputs are non-zero & finite
    const size_t data_off = 8u + static_cast<size_t>(hlen);
    const size_t stats_bytes = 256u * 4u;
    const size_t bf16_bytes  = vae_bytes.size() - data_off - stats_bytes;
    auto* bf16_p = reinterpret_cast<uint16_t*>(vae_bytes.data() + data_off);
    const size_t n_bf16 = bf16_bytes / 2u;
    for (size_t i = 0; i < n_bf16; ++i) {
        bf16_p[i] = ((i * 2654435761u) & 0x80000000u) ? 0xBB40u : 0x3B40u; // +/- ~0.003f
    }
    float* mean_p = reinterpret_cast<float*>(vae_bytes.data() + data_off + bf16_bytes);
    float* std_p  = mean_p + 128;
    for (int c = 0; c < 128; ++c) {
        mean_p[c] = 0.05f * ((c & 1) ? 1.0f : -1.0f);
        std_p[c]  = 1.25f;
    }
    {
        std::ofstream ofs(tmp_vae, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(vae_bytes.data()), static_cast<std::streamsize>(vae_bytes.size()));
    }

    llmoo::LtxCausal3DVaeEncoder vae_enc;
    std::string err;
    ASSERT_TRUE(vae_enc.load(tmp_vae.string(), &err)) << err;
    EXPECT_TRUE(vae_enc.is_loaded());
    EXPECT_TRUE(vae_enc.has_full_weights());
    EXPECT_TRUE(vae_enc.has_latent_stats());

    // Encode single image (T=1, 64x64) -> [1, 2, 2, 128]
    const int W = 64, H = 64;
    std::vector<uint8_t> img0(static_cast<size_t>(W) * H * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 3u;
            img0[i + 0] = static_cast<uint8_t>((x * 4) & 255);
            img0[i + 1] = static_cast<uint8_t>((y * 4) & 255);
            img0[i + 2] = 128u;
        }
    }

    std::vector<float> lat1;
    int t_lat = 0, h_lat = 0, w_lat = 0;
    bool used_synth = true;
    ASSERT_TRUE(vae_enc.encode_rgb_frames({img0}, W, H, W, H, lat1, t_lat, h_lat, w_lat, &used_synth));
    EXPECT_FALSE(used_synth);
    EXPECT_EQ(t_lat, 1);
    EXPECT_EQ(h_lat, 2);
    EXPECT_EQ(w_lat, 2);
    ASSERT_EQ(lat1.size(), 1u * 2u * 2u * 128u);
    double energy = 0.0;
    for (float v : lat1) {
        ASSERT_TRUE(std::isfinite(v));
        energy += static_cast<double>(v) * v;
    }
    EXPECT_GT(energy, 1e-4);

    // Encode 9 frames -> [2, 2, 2, 128] & verify strict temporal causality (frame 0 independent of frames 1..8)
    std::vector<std::vector<uint8_t>> vid9(9, img0);
    std::vector<float> lat9a, lat9b;
    int t9 = 0, h9 = 0, w9 = 0;
    ASSERT_TRUE(vae_enc.encode_rgb_frames(vid9, W, H, W, H, lat9a, t9, h9, w9, &used_synth));
    EXPECT_EQ(t9, 2);
    EXPECT_EQ(h9, 2);
    EXPECT_EQ(w9, 2);
    ASSERT_EQ(lat9a.size(), 2u * 2u * 2u * 128u);

    // Mutate frames [1..8] drastically -> t_lat=0 must remain bit-exact identical to lat1 AND lat9a[0]!
    for (size_t f = 1; f < 9; ++f) std::fill(vid9[f].begin(), vid9[f].end(), 255u);
    ASSERT_TRUE(vae_enc.encode_rgb_frames(vid9, W, H, W, H, lat9b, t9, h9, w9, &used_synth));
    const size_t one_lat_slice = 2u * 2u * 128u;
    for (size_t i = 0; i < one_lat_slice; ++i) {
        EXPECT_NEAR(lat9a[i], lat9b[i], 1e-5f) << "Causal LTX encoder leaked future frame into t_lat=0 at " << i;
        EXPECT_NEAR(lat1[i],  lat9a[i], 1e-5f) << "T=1 and T=9 first latent frame must match at " << i;
    }

    // Verify per_channel_statistics.normalize scaling (doubling std halves normalized output when mean=0)
    vae_enc.set_latent_stats(std::vector<float>(128, 0.0f), std::vector<float>(128, 1.0f));
    std::vector<float> lat_s1, lat_s2;
    ASSERT_TRUE(vae_enc.encode_rgb_frames({img0}, W, H, W, H, lat_s1, t_lat, h_lat, w_lat));
    vae_enc.set_latent_stats(std::vector<float>(128, 0.0f), std::vector<float>(128, 2.0f));
    ASSERT_TRUE(vae_enc.encode_rgb_frames({img0}, W, H, W, H, lat_s2, t_lat, h_lat, w_lat));
    for (size_t i = 0; i < lat_s1.size(); ++i) {
        EXPECT_NEAR(lat_s2[i], lat_s1[i] * 0.5f, 1e-5f);
    }

    // Round-trip encode -> decode shape & finiteness
    llmoo::LtxCausal3DVaeDecoder vae_dec;
    std::vector<std::vector<uint8_t>> decoded_frames;
    ASSERT_TRUE(vae_dec.decode(lat9a, t9, h9, w9, 128, 9, W, H, decoded_frames));
    ASSERT_EQ(decoded_frames.size(), 9u);
    for (const auto& fr : decoded_frames) ASSERT_EQ(fr.size(), static_cast<size_t>(W) * H * 3u);

    std::error_code ec;
    std::filesystem::remove(tmp_vae, ec);
}

// ============================================================================
// 16. Per-Token cond_t (L_t == L) on CPU & MLX + Multi-Reference Image Guide Append & Strip
// ============================================================================
TEST(VideoGenTest, LtxPerTokenCondTAndMultiRefImageGuidesCpuAndMlx) {
    llmoo::ModelConfig cfg;
    cfg.arch = "ltx_video";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 128);
    cfg.set("patch_in_dim", 128);
    cfg.set("patch_out_dim", 128);
    cfg.set("time_dim", 64);
    cfg.set("text_dim", 64);
    cfg.set("rope_base", 10000.0);

    std::vector<std::string> backend_names = {"cpu"};
    if (auto mlx = llmoo::create_backend("mlx")) {
        backend_names.push_back("mlx");
    }

    // 1. Direct backend test of L_t == 1 vs uniform L_t == L AND non-uniform L_t == L
    //    for BOTH B=1 and B=2 with L=16, L_txt=256 (power-of-2 divisors of L_txt!).
    {
        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("ltx_video", cfg, specs, &err)) << err;

        const int T = 4, H = 2, W = 2, L = T * H * W; // L = 16 (divides L_txt = 256!)
        const int L_txt = 256;
        std::mt19937 rng(9876);
        std::normal_distribution<float> dist(0.0f, 0.5f);

        for (const auto& bname : backend_names) {
            auto backend = llmoo::create_backend(bname);
            ASSERT_TRUE(backend != nullptr) << bname;
            llmoo::TensorShapeMap ws;
            ASSERT_TRUE(backend->init_empty(cfg, specs, 4242, ws)) << bname;

            llmoo::ModelIR ir;
            ASSERT_TRUE(llmoo::ArchRegistry::instance().build("ltx_video", cfg, ws, ir));
            llmoo::ArchRegistry::apply_ir_config(ir, cfg);
            llmoo::CompiledIR compiled;
            ASSERT_TRUE(llmoo::compile_ir(ir, cfg, ws, backend->capabilities(), compiled, &err)) << err;
            for (auto& nd : compiled.ir.ops) {
                if (nd.op == llmoo::OpType::ROPE_NEOX && nd.attr.rope_3d) {
                    nd.attr.in_t = T; nd.attr.in_h = H; nd.attr.in_w = W;
                    nd.attr.rope_dim_t = -1; nd.attr.rope_dim_h = -1; nd.attr.rope_dim_w = -1;
                    nd.attr.rope_scale_t = 8.0f / (24.0f * 20.0f);
                    nd.attr.rope_scale_h = 32.0f / 2048.0f;
                    nd.attr.rope_scale_w = 32.0f / 2048.0f;
                }
            }

            for (int B : {1, 2}) {
                std::vector<float> lat_in(static_cast<size_t>(B * L) * 128u);
                std::vector<float> ctx_in(static_cast<size_t>(B * L_txt) * 64u);
                for (float& v : lat_in) v = dist(rng);
                for (float& v : ctx_in) v = dist(rng);

                auto t_500 = llmoo::FlowMatchingScheduler::sinusoidal_embedding(500.0f, 64);
                auto t_0   = llmoo::FlowMatchingScheduler::sinusoidal_embedding(0.0f, 64);

                // Broadcast cond_t: [B, 1, 64]
                std::vector<float> cond_bcast(static_cast<size_t>(B) * 64u);
                for (int b = 0; b < B; ++b) {
                    std::memcpy(cond_bcast.data() + static_cast<size_t>(b) * 64u, t_500.data(), 64u * sizeof(float));
                }
                // Uniform per-token cond_t: [B, L, 64] (all tokens = t_500)
                std::vector<float> cond_unif(static_cast<size_t>(B * L) * 64u);
                for (int r = 0; r < B * L; ++r) {
                    std::memcpy(cond_unif.data() + static_cast<size_t>(r) * 64u, t_500.data(), 64u * sizeof(float));
                }
                // Mixed per-token cond_t: frame 0 at t=0, frames 1..3 at t=500
                std::vector<float> cond_mixed = cond_unif;
                for (int b = 0; b < B; ++b) {
                    for (int tk = 0; tk < H * W; ++tk) {
                        std::memcpy(cond_mixed.data() + static_cast<size_t>(b * L + tk) * 64u,
                                    t_0.data(), 64u * sizeof(float));
                    }
                }

                const int n_ops = static_cast<int>(compiled.ir.ops.size());
                auto run = [&](const std::vector<float>& ct) {
                    std::unordered_map<std::string, std::vector<float>> ins = {
                        {"inputs",       lat_in},
                        {"cond_t",       ct},
                        {"context",      ctx_in},
                        {"__batch_size", {static_cast<float>(B)}},
                    };
                    std::unordered_map<std::string, std::vector<float>> outs = {{"logits", {}}};
                    EXPECT_TRUE(backend->execute_subgraph(compiled, 0, n_ops, {}, 0, ins, outs))
                        << "backend=" << bname << " B=" << B;
                    return outs["logits"];
                };

                auto y_bcast = run(cond_bcast);
                auto y_unif  = run(cond_unif);
                auto y_mixed = run(cond_mixed);
                ASSERT_EQ(y_bcast.size(), static_cast<size_t>(B * L) * 128u);
                ASSERT_EQ(y_unif.size(),  y_bcast.size());
                ASSERT_EQ(y_mixed.size(), y_bcast.size());

                float max_unif_diff = 0.0f;
                float max_mix_diff  = 0.0f;
                for (size_t i = 0; i < y_bcast.size(); ++i) {
                    ASSERT_TRUE(std::isfinite(y_unif[i]));
                    ASSERT_TRUE(std::isfinite(y_mixed[i]));
                    max_unif_diff = std::max(max_unif_diff, std::fabs(y_bcast[i] - y_unif[i]));
                    max_mix_diff  = std::max(max_mix_diff,  std::fabs(y_bcast[i] - y_mixed[i]));
                }
                EXPECT_LT(max_unif_diff, 1e-3f)
                    << "Uniform per-token L_t==L must match broadcast L_t==1 on backend=" << bname << " B=" << B;
                EXPECT_GT(max_mix_diff, 1e-3f)
                    << "Mixed per-token cond_t (t=0 vs t=500) must modulate tokens differently on backend=" << bname << " B=" << B;
            }
        }
    }

    // 2. Verify Lightricks 3D RoPE temporal coordinate invariance when appending N_ref guide frames
    {
        const int H = 2, W = 2, nh = 2, hd = 32, C = nh * hd;
        const int T_base = 2, T_ext = 4;
        std::mt19937 rng(555);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> x_ext(static_cast<size_t>(T_ext * H * W) * C);
        for (float& v : x_ext) v = dist(rng);
        std::vector<float> x_base(x_ext.begin(), x_ext.begin() + static_cast<std::ptrdiff_t>(T_base * H * W * C));

        auto run_ltx_rope = [&](const std::vector<float>& x, int T_g) {
            llmoo::GraphBuilder g("ltx_rope_inv");
            llmoo::OpAttr a;
            a.rope_3d = true; a.rope_interleaved = true;
            a.n_head = nh; a.head_dim = hd; a.rope_base = 10000.0f;
            a.in_t = T_g; a.in_h = H; a.in_w = W;
            a.rope_dim_t = -1; a.rope_dim_h = -1; a.rope_dim_w = -1;
            a.rope_scale_t = 8.0f / (24.0f * 20.0f);
            a.rope_scale_h = 32.0f / 2048.0f;
            a.rope_scale_w = 32.0f / 2048.0f;
            g.inputs >> llmoo::rope_neox(a) >> g.logits;
            llmoo::ModelIR ir = g.build();
            ir.input_feature_dim = C; ir.output_feature_dim = C;
            llmoo::ModelConfig mc;
            mc.arch = "ltx_rope_inv"; mc.set("input_dim", C); mc.set("n_embd", C);
            mc.set("n_head", nh); mc.set("head_dim", hd);
            llmoo::CompiledIR comp;
            EXPECT_TRUE(llmoo::compile_ir(ir, mc, {}, comp));
            auto cpu = llmoo::create_cpu_backend();
            llmoo::TensorShapeMap ws;
            EXPECT_TRUE(cpu->init_empty(mc, {}, 1, ws));
            std::unordered_map<std::string, std::vector<float>> ins = {{"inputs", x}};
            std::unordered_map<std::string, std::vector<float>> outs = {{"logits", {}}};
            EXPECT_TRUE(cpu->execute_subgraph(comp, 0, 1, {}, 0, ins, outs));
            return outs["logits"];
        };

        auto y_base = run_ltx_rope(x_base, T_base);
        auto y_ext  = run_ltx_rope(x_ext,  T_ext);
        ASSERT_EQ(y_base.size(), static_cast<size_t>(T_base * H * W) * C);
        for (size_t i = 0; i < y_base.size(); ++i) {
            EXPECT_FLOAT_EQ(y_base[i], y_ext[i])
                << "Appending reference frames must not alter RoPE coordinates for t in [0, T_base)!";
        }
    }

    // 3. End-to-End VideoPipeline::generate with init_first + init_last + 2 ref PNG images + 1 ref latent
    //    Verifies append + per-token denoise_mask + self-attention conditioning + exact strip before VAE & .lat!
    const auto tmp_ref1 = std::filesystem::temp_directory_path() / "llmoo_test_ref_guide_1.png";
    const auto tmp_ref2 = std::filesystem::temp_directory_path() / "llmoo_test_ref_guide_2.png";
    auto write_solid_png = [](const std::filesystem::path& p, uint8_t r, uint8_t g, uint8_t b) {
        std::vector<uint8_t> rgb(64u * 64u * 3u);
        for (size_t i = 0; i < 64u * 64u; ++i) {
            rgb[i * 3 + 0] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b;
        }
        std::string png = llmoo::media::encode_rgb_png(rgb, 64, 64);
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(png.data(), static_cast<std::streamsize>(png.size()));
    };
    write_solid_png(tmp_ref1, 240, 30, 20);
    write_solid_png(tmp_ref2, 20, 40, 240);

    for (const auto& bname : backend_names) {
        llmoo::VideoPipeline pipeline(llmoo::VideoArchSpec::ltx_video());
        std::string err;
        ASSERT_TRUE(pipeline.init_dit_synthetic(cfg, /*seed=*/7777, bname, &err)) << bname << ": " << err;

        const size_t slice_elems = 2u * 2u * 128u; // 64x64 / 32 = 2x2 latent
        std::vector<float> z_first(slice_elems, 0.35f);
        std::vector<float> z_last(slice_elems, -0.45f);
        std::vector<float> z_ref_a(slice_elems,  1.25f);
        std::vector<float> z_ref_b(slice_elems, -1.75f);

        llmoo::VideoGenerationRequest req;
        req.prompt                = "Hero character wearing red armor standing under blue neon rain";
        req.frames                = 17; // t_lat = 3 (0=first, 1=free denoised, 2=last) + 3 guides = 6 exec frames!
        req.width                 = 64;
        req.height                = 64;
        req.steps                 = 4;
        req.fps                   = 24;
        req.cfg_scale             = 3.0f; // B = 2 CFG Batch=2 Fusion!
        req.teacache_threshold    = 0.0f;
        req.seed                  = 42;
        req.init_first_latent     = z_first;
        req.init_last_latent      = z_last;
        req.reference_image_paths = {tmp_ref1.string(), tmp_ref2.string()};
        req.reference_latents     = {z_ref_a};

        llmoo::VideoGenerationResult res_a;
        ASSERT_TRUE(pipeline.generate(req, res_a, &err)) << bname << ": " << err;
        EXPECT_TRUE(res_a.stats.used_per_token_cond_t) << bname;
        EXPECT_TRUE(res_a.stats.used_cfg_batch2) << bname;
        EXPECT_EQ(res_a.stats.num_reference_guides, 3) << bname;
        EXPECT_EQ(res_a.latent_t, 3) << "Trailing N_ref=3 guide frames MUST be stripped before export/decode!";
        EXPECT_EQ(res_a.num_frames, 17) << "Output frame count must match target frames (not inflated by guides)!";
        EXPECT_LT(llmoo::VideoPipeline::latent_l2_distance(res_a.first_latent_slice, z_first), 1e-6);
        EXPECT_LT(llmoo::VideoPipeline::latent_l2_distance(res_a.last_latent_slice,  z_last),  1e-6);

        // Verify reference guide tokens actually influence generation through DiT self-attention:
        // run with different reference latent z_ref_b on an unpinned t_lat=2 clip and check last_latent_slice differs!
        llmoo::VideoGenerationRequest req_g1;
        req_g1.prompt             = "Character portrait";
        req_g1.frames             = 9; // t_lat = 2, both free
        req_g1.width              = 64;
        req_g1.height             = 64;
        req_g1.steps              = 3;
        req_g1.fps                = 24;
        req_g1.cfg_scale          = 1.0f;
        req_g1.teacache_threshold = 0.0f;
        req_g1.seed               = 123;
        req_g1.reference_latents  = {z_ref_a};

        llmoo::VideoGenerationRequest req_g2 = req_g1;
        req_g2.reference_latents = {z_ref_b};

        llmoo::VideoGenerationResult r1, r2;
        ASSERT_TRUE(pipeline.generate(req_g1, r1, &err)) << err;
        ASSERT_TRUE(pipeline.generate(req_g2, r2, &err)) << err;
        EXPECT_EQ(r1.latent_t, 2);
        EXPECT_EQ(r2.latent_t, 2);
        EXPECT_GT(llmoo::VideoPipeline::latent_l2_distance(r1.last_latent_slice, r2.last_latent_slice), 1e-4)
            << "Reference image guide must influence denoised video frames via DiT self-attention on " << bname;
    }

    std::error_code ec;
    std::filesystem::remove(tmp_ref1, ec);
    std::filesystem::remove(tmp_ref2, ec);
}

TEST(VideoGenTest, CrossAttentionValidLensMasksPaddedTextKeys) {
    // Verify __cross_attn_valid_lens completely masks padded text tokens [L_act .. L_kv) in B=2 CFG
    // cross-attention (matching ComfyUI LTXV attention_mask) on CPU and MLX.
    llmoo::ModelIR ir;
    ir.arch_name = "cross_mask_test";
    llmoo::OpNode ca;
    ca.op             = llmoo::OpType::CROSS_ATTENTION;
    ca.in0            = "q";
    ca.in1            = "k";
    ca.in2            = "v";
    ca.out            = "logits";
    ca.attr.n_head    = 2;
    ca.attr.n_head_kv = 2;
    ca.attr.head_dim  = 8;
    ca.attr.scale     = 1.0f / std::sqrt(8.0f);
    ir.ops.push_back(ca);

    llmoo::ModelConfig cfg;
    cfg.arch = "cross_mask_test";
    cfg.set("n_embd", 16);
    cfg.set("n_head", 2);
    cfg.set("head_dim", 8);

    std::vector<std::string> backends = {"cpu"};
#ifdef LLMOO_ENABLE_MLX
    backends.push_back("mlx");
#endif
    for (const auto& bname : backends) {
        auto be = llmoo::create_backend(bname);
        if (!be) continue;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(be->init_empty(cfg, {}, 42, shapes));
        llmoo::CompiledIR cir;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, be->capabilities(), cir, &err)) << err;
        cir.slot_feature_dims["q"]      = 16;
        cir.slot_feature_dims["k"]      = 16;
        cir.slot_feature_dims["v"]      = 16;
        cir.slot_feature_dims["logits"] = 16;

        // B=2, Lq=8, Lk=16. Valid lens: b0=3, b1=2.
        // Put HUGE garbage values in padded key/value slots [valid_len .. 16) that would dominate unmasked softmax!
        constexpr int B = 2, Lq = 8, Lk = 16, D = 16;
        std::vector<float> q(B * Lq * D, 0.5f);
        std::vector<float> k_clean(B * Lk * D, 0.0f), v_clean(B * Lk * D, 0.0f);
        for (int b = 0; b < B; ++b) {
            const int lim = (b == 0) ? 3 : 2;
            for (int t = 0; t < lim; ++t) {
                for (int d = 0; d < D; ++d) {
                    k_clean[(b * Lk + t) * D + d] = 0.25f * static_cast<float>((t + d + b) % 5 - 2);
                    v_clean[(b * Lk + t) * D + d] = static_cast<float>(b == 0 ? (t + 1) : -(t + 1));
                }
            }
        }
        std::vector<float> k_dirty = k_clean, v_dirty = v_clean;
        for (int b = 0; b < B; ++b) {
            const int lim = (b == 0) ? 3 : 2;
            for (int t = lim; t < Lk; ++t) {
                for (int d = 0; d < D; ++d) {
                    k_dirty[(b * Lk + t) * D + d] = 50.0f;
                    v_dirty[(b * Lk + t) * D + d] = 999.0f;
                }
            }
        }

        // With __cross_attn_valid_lens = {3, 2}, dirty padded KV MUST match clean KV bit-for-bit!
        std::unordered_map<std::string, std::vector<float>> in_clean = {
            {"q", q}, {"k", k_clean}, {"v", v_clean},
            {"__batch_size", {2.0f}}, {"__cross_attn_valid_lens", {3.0f, 2.0f}},
        };
        std::unordered_map<std::string, std::vector<float>> in_dirty = {
            {"q", q}, {"k", k_dirty}, {"v", v_dirty},
            {"__batch_size", {2.0f}}, {"__cross_attn_valid_lens", {3.0f, 2.0f}},
        };
        std::unordered_map<std::string, std::vector<float>> out_clean, out_dirty;
        ASSERT_TRUE(be->execute_subgraph(cir, 0, 1, {}, 0, in_clean, out_clean)) << bname;
        ASSERT_TRUE(be->execute_subgraph(cir, 0, 1, {}, 0, in_dirty, out_dirty)) << bname;
        ASSERT_EQ(out_clean["logits"].size(), static_cast<size_t>(B * Lq * D));
        ASSERT_EQ(out_dirty["logits"].size(), static_cast<size_t>(B * Lq * D));
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_clean["logits"].size(); ++i) {
            max_diff = std::max(max_diff, std::abs(out_clean["logits"][i] - out_dirty["logits"][i]));
        }
        EXPECT_LT(max_diff, 1e-4f) << "Padded cross-attention keys leaked into output on " << bname;
        // Also verify b0 > 0 and b1 < 0 (distinct valid values per batch)
        EXPECT_GT(out_dirty["logits"][0], 0.5f) << bname;
        EXPECT_LT(out_dirty["logits"][Lq * D], -0.5f) << bname;
    }
}

TEST(VideoGenTest, DeterministicInitNoiseLatentAndFinalLatentsExport) {
    llmoo::ModelConfig cfg;
    cfg.arch = "wan_t2v";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 128);
    cfg.set("patch_in_dim", 64);
    cfg.set("patch_out_dim", 64);
    cfg.set("time_dim", 64);
    cfg.set("text_dim", 64);
    cfg.set("rope_base", 10000.0);

    llmoo::VideoPipeline pipeline(llmoo::VideoArchSpec::wan21_t2v());
    std::string err;
    ASSERT_TRUE(pipeline.init_dit_synthetic(cfg, /*seed=*/2026, "", &err)) << err;

    // For Wan2.1: frames=5 -> t_lat=2, width=64 -> w_lat=8, height=64 -> h_lat=8, c_lat=16 -> 2048 floats.
    const size_t n_elems = 2u * 8u * 8u * 16u;
    std::vector<float> shared_z(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        shared_z[i] = std::sin(static_cast<float>(i) * 0.137f) * 0.85f;
    }

    llmoo::VideoGenerationRequest req1;
    req1.prompt             = "Deterministic Western courtyard at golden hour";
    req1.frames             = 5;
    req1.width              = 64;
    req1.height             = 64;
    req1.steps              = 4;
    req1.cfg_scale          = 3.5f;
    req1.teacache_threshold = 0.0f;
    req1.seed               = 111;
    req1.init_noise_latent  = shared_z;

    llmoo::VideoGenerationRequest req2 = req1;
    req2.seed = 999999; // Different RNG seed MUST be overridden verbatim by init_noise_latent!

    llmoo::VideoGenerationResult res1, res2;
    ASSERT_TRUE(pipeline.generate(req1, res1, &err)) << err;
    ASSERT_TRUE(pipeline.generate(req2, res2, &err)) << err;
    ASSERT_EQ(res1.final_latents.size(), n_elems);
    ASSERT_EQ(res2.final_latents.size(), n_elems);

    float max_diff = 0.0f;
    for (size_t i = 0; i < n_elems; ++i) {
        max_diff = std::max(max_diff, std::abs(res1.final_latents[i] - res2.final_latents[i]));
    }
    EXPECT_LT(max_diff, 1e-5f) << "Shared init_noise_latent must yield deterministic identical final_latents";
}

TEST(VideoGenTest, LtxRollingLatentPrefixExtensionAndMultiFrameTail) {
    llmoo::ModelConfig cfg;
    cfg.arch = "ltx_video";
    cfg.set("n_embd", 64);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("head_dim", 16);
    cfg.set("n_ff", 128);
    cfg.set("patch_in_dim", 128);
    cfg.set("patch_out_dim", 128);
    cfg.set("time_dim", 64);
    cfg.set("text_dim", 64);
    cfg.set("rope_base", 10000.0);

    llmoo::VideoPipeline pipeline(llmoo::VideoArchSpec::ltx_video());
    std::string err;
    ASSERT_TRUE(pipeline.init_dit_synthetic(cfg, /*seed=*/2027, "", &err)) << err;

    // 1) Shot 1: 49 frames => t_lat = 7 latent frames; rolling init=3, prefix=2, extend=2 => 3 hops (3 + 2 + 2 = 7)
    llmoo::VideoGenerationRequest req1;
    req1.prompt                 = "Beat 0 establishing shot";
    req1.chunk_prompts          = {"Beat 0 establishing shot", "Beat 1 actor steps forward", "Beat 2 close-up reaction"};
    req1.frames                 = 49;
    req1.width                  = 64;
    req1.height                 = 64;
    req1.steps                  = 3;
    req1.fps                    = 24;
    req1.cfg_scale              = 3.5f;
    req1.teacache_threshold     = 0.0f;
    req1.seed                   = 7001;
    req1.rolling_init_latents   = 3;
    req1.rolling_prefix_latents = 2;
    req1.rolling_extend_latents = 2;
    req1.prefix_noise_aug       = 0.05f;
    req1.tail_latent_frames     = 2;

    llmoo::VideoGenerationResult res1;
    ASSERT_TRUE(pipeline.generate(req1, res1, &err)) << err;
    EXPECT_EQ(res1.latent_t, 7);
    EXPECT_EQ(res1.num_frames, 49);
    EXPECT_EQ(res1.fps, 24);
    EXPECT_EQ(res1.stats.total_steps, 9); // 3 hops * 3 steps
    const size_t slice_elems = static_cast<size_t>(res1.latent_h) * static_cast<size_t>(res1.latent_w) * static_cast<size_t>(res1.latent_c);
    ASSERT_EQ(res1.last_latent_slice.size(), 2u * slice_elems);

    // 2) Shot 2: continue directly from Shot 1's 2-frame tail latent prefix!
    llmoo::VideoGenerationRequest req2 = req1;
    req2.seed              = 7002;
    req2.frames            = 33; // t_lat = 5 => hop0(ext 2 + new 2), hop1(pref 2 + new 2), hop2(pref 2 + new 1)
    req2.init_first_latent = res1.last_latent_slice;
    llmoo::VideoGenerationResult res2;
    ASSERT_TRUE(pipeline.generate(req2, res2, &err)) << err;
    EXPECT_EQ(res2.latent_t, 5);
    EXPECT_EQ(res2.num_frames, 33);
    EXPECT_EQ(res2.stats.total_steps, 9);
    for (float v : res2.final_latents) {
        ASSERT_TRUE(std::isfinite(v));
    }
}
