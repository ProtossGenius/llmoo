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
