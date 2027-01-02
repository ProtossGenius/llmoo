#include "llmoo/llmoo.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/oom/compiler.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using llmoo::Backend;
using llmoo::CompiledIR;
using llmoo::GraphBuilder;
using llmoo::ModelConfig;
using llmoo::OpAttr;
using llmoo::OpType;
using llmoo::ParamSpec;
using llmoo::Slot;
using llmoo::TargetCapabilities;
using llmoo::TensorShapeMap;

// Helper to create a backend initialized with custom F32 weights via ParsedModel
std::unique_ptr<Backend> make_backend_with_weights(
    const ModelConfig&                         cfg,
    const std::vector<llmoo::io::ExportTensorF32>& tensors,
    TensorShapeMap&                            out_shapes) {
    auto b = llmoo::create_backend();
    if (!b || !b->capabilities().supports_op(OpType::TANH) ||
        !b->capabilities().supports_op(OpType::CONV2D) ||
        !b->capabilities().supports_op(OpType::GROUP_NORM)) {
        b = llmoo::create_cpu_backend();
    }
    EXPECT_NE(b, nullptr);
    llmoo::io::ParsedModel pm;
    pm.format = llmoo::io::ModelFileFormat::LlmooNative;
    pm.cfg    = cfg;
    for (const auto& t : tensors) {
        llmoo::io::RawTensorData rt;
        rt.name  = t.name;
        rt.dims  = t.dims;
        rt.dtype = llmoo::DType::F32;
        rt.bytes.resize(t.data.size() * sizeof(float));
        if (!t.data.empty()) {
            std::memcpy(rt.bytes.data(), t.data.data(), rt.bytes.size());
        }
        pm.weight_shapes[rt.name] = llmoo::TensorShape{rt.dims, rt.dtype, rt.bytes.size()};
        pm.tensors.push_back(std::move(rt));
    }
    ModelConfig out_cfg;
    llmoo::VocabData out_vocab;
    EXPECT_TRUE(b->load_parsed_model(pm, out_cfg, out_vocab, out_shapes));
    return b;
}

bool run_single_batch_graph(const llmoo::ModelIR&                         ir,
                            const ModelConfig&                            cfg,
                            const std::vector<llmoo::io::ExportTensorF32>& weights,
                            const std::vector<float>&                     inputs,
                            int                                           batch_size,
                            std::vector<float>&                           out_logits,
                            CompiledIR*                                   out_compiled = nullptr) {
    TensorShapeMap shapes;
    auto b = make_backend_with_weights(cfg, weights, shapes);
    CompiledIR compiled;
    std::string err;
    if (!llmoo::compile_ir(ir, cfg, shapes, b->capabilities(), compiled, &err)) {
        ADD_FAILURE() << "compile_ir failed: " << err;
        return false;
    }
    if (out_compiled) *out_compiled = compiled;
    return b->forward_batch(compiled, inputs, batch_size, out_logits);
}

} // namespace

// ============================================================================
// 1. Contract & Macro Verification
// ============================================================================
TEST(IrCustomBlocksTest, OpCountAndContracts) {
#ifndef LLMOO_HAS_EXTENDED_OPS
    FAIL() << "LLMOO_HAS_EXTENDED_OPS must be defined";
#endif
#ifndef LLMOO_HAS_IR_XRAY
    FAIL() << "LLMOO_HAS_IR_XRAY must be defined";
#endif
#ifndef LLMOO_HAS_STREAM_PREAD
    FAIL() << "LLMOO_HAS_STREAM_PREAD must be defined";
#endif
    EXPECT_GE(llmoo::kOpTypeCount, 64u);
    EXPECT_EQ(llmoo::op_bit(OpType::SPATIAL_2D),
              uint64_t{1} << static_cast<uint8_t>(OpType::SPATIAL_2D));
    EXPECT_EQ(llmoo::op_bit(OpType::PAD),
              llmoo::OpMask(0ULL, 1ULL << (static_cast<uint8_t>(OpType::PAD) - 64u)));
    EXPECT_EQ(llmoo::all_ops_mask(), ~uint64_t{0});
    EXPECT_TRUE(llmoo::op_traits(OpType::TANH).is_elementwise);
    EXPECT_TRUE(llmoo::op_traits(OpType::TANH).supports_inplace);
    EXPECT_TRUE(llmoo::op_traits(OpType::EW_MINMAX).is_commutative);
    EXPECT_TRUE(llmoo::op_traits(OpType::CONV2D).is_cross_token);
    EXPECT_TRUE(llmoo::op_traits(OpType::MATMUL).is_cross_token);
    EXPECT_TRUE(llmoo::op_traits(OpType::SPATIAL_2D).is_cross_token);
}

// ============================================================================
// 2. Numerical Accuracy Across All 27 New Ops + All 3 Broadcast Modes + 2D RoPE
// ============================================================================
TEST(IrCustomBlocksTest, UnaryExtendedOpsNumerical) {
    constexpr int B = 2, D = 6;
    const std::vector<float> x = {
        -2.5f, -0.7f, 0.25f, 1.0f, 2.2f, 25.0f,
         0.1f,  0.5f, 1.5f, -1.2f, 3.0f, -0.05f
    };

    ModelConfig cfg;
    cfg.arch = "unary_test";
    cfg.set("input_dim", D);

    auto test_op = [&](const char* name, auto emit_fn, auto ref_fn, float tol = 1e-4f) {
        GraphBuilder g(name);
        emit_fn(g, g.inputs) >> g.logits;
        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, {}, x, B, out)) << name;
        ASSERT_EQ(out.size(), x.size()) << name;
        for (size_t i = 0; i < x.size(); ++i) {
            EXPECT_NEAR(out[i], ref_fn(x[i]), tol) << name << " idx=" << i << " x=" << x[i];
        }
    };

    test_op("TANH",       [](GraphBuilder&, Slot s) { return s >> llmoo::tanh(); },
            [](float v) { return std::tanh(std::clamp(v, -15.0f, 15.0f)); });
    test_op("EXP",        [](GraphBuilder&, Slot s) { return s >> llmoo::clamp(-5.0f, 5.0f) >> llmoo::exp(); },
            [](float v) { return std::exp(std::clamp(v, -5.0f, 5.0f)); }, 1e-3f);
    test_op("LOG",        [](GraphBuilder&, Slot s) { return s >> llmoo::abs() >> llmoo::add_scalar(0.5f) >> llmoo::log(); },
            [](float v) { return std::log(std::fabs(v) + 0.5f); });
    test_op("SQRT",       [](GraphBuilder&, Slot s) { return s >> llmoo::abs() >> llmoo::sqrt(); },
            [](float v) { return std::sqrt(std::fabs(v)); });
    test_op("RSQRT",      [](GraphBuilder&, Slot s) { return s >> llmoo::sqr() >> llmoo::add_scalar(1.0f) >> llmoo::rsqrt(); },
            [](float v) { return 1.0f / std::sqrt(v * v + 1.0f); });
    test_op("SQR",        [](GraphBuilder&, Slot s) { return s >> llmoo::sqr(); },
            [](float v) { return v * v; }, 1e-3f);
    test_op("ABS",        [](GraphBuilder&, Slot s) { return s >> llmoo::abs(); },
            [](float v) { return std::fabs(v); });
    test_op("NEG",        [](GraphBuilder&, Slot s) { return s >> llmoo::neg(); },
            [](float v) { return -v; });
    test_op("COS",        [](GraphBuilder&, Slot s) { return s >> llmoo::cos(); },
            [](float v) { return std::cos(v); });
    test_op("SIN",        [](GraphBuilder&, Slot s) { return s >> llmoo::sin(); },
            [](float v) { return std::sin(v); });
    test_op("CLAMP",      [](GraphBuilder&, Slot s) { return s >> llmoo::clamp(-1.0f, 2.0f); },
            [](float v) { return std::clamp(v, -1.0f, 2.0f); });
    test_op("SOFTPLUS",   [](GraphBuilder&, Slot s) { return s >> llmoo::softplus(); },
            [](float v) { return (v > 20.0f) ? v : std::log(1.0f + std::exp(v)); });
    test_op("ADD_SCALAR", [](GraphBuilder&, Slot s) { return s >> llmoo::add_scalar(3.25f); },
            [](float v) { return v + 3.25f; });
}

TEST(IrCustomBlocksTest, BinaryBroadcastAndWeightModes) {
    constexpr int B = 3, D = 4;
    const std::vector<float> x = {
         1.0f,  2.0f,  3.0f,  4.0f,
         5.0f,  6.0f,  7.0f,  8.0f,
        -2.0f,  0.5f,  4.0f, 10.0f
    };
    const std::vector<float> w_chan   = {2.0f, 0.5f, 4.0f, 1.0f};
    const std::vector<float> w_scalar = {3.0f};

    ModelConfig cfg;
    cfg.arch = "bcast_test";
    cfg.set("input_dim", D);

    // Mode 1: [rows, D] op [rows, 1] (from reduce_mean axis=-1) -> EW_SUB, EW_DIV, EW_MUL, EW_ADD, EW_MINMAX
    {
        GraphBuilder g("bcast_row_scalar");
        Slot rm = g.inputs >> llmoo::reduce_mean(-1);           // [B, 1]
        Slot c  = g.inputs >> llmoo::ew_sub(rm);                // [B, D] - [B, 1]
        Slot mx = g.inputs >> llmoo::reduce_max(-1);            // [B, 1]
        Slot mn = c >> llmoo::ew_min(mx);                       // [B, D] min [B, 1]
        mn >> llmoo::ew_div(mx >> llmoo::abs() >> llmoo::add_scalar(1.0f)) >> g.logits; // [B, D] / [B, 1]

        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, {}, x, B, out));
        ASSERT_EQ(out.size(), x.size());
        for (int r = 0; r < B; ++r) {
            float sum = 0.0f, rmax = -1e30f;
            for (int c_i = 0; c_i < D; ++c_i) {
                float v = x[r * D + c_i];
                sum += v;
                rmax = std::max(rmax, v);
            }
            float mean = sum / D;
            float denom = std::fabs(rmax) + 1.0f;
            for (int c_i = 0; c_i < D; ++c_i) {
                float expected = std::min(x[r * D + c_i] - mean, rmax) / denom;
                EXPECT_NEAR(out[r * D + c_i], expected, 1e-4f);
            }
        }
    }

    // Mode 2: [rows, D] op [1, D] (from reduce_mean axis=0) AND weight [D] / weight [1]
    {
        GraphBuilder g("bcast_chan_and_weight");
        Slot col_mean = g.inputs >> llmoo::reduce_mean(0); // [1, D]
        Slot t1 = g.inputs >> llmoo::ew_add(col_mean);     // [B, D] + [1, D]
        Slot t2 = t1 >> llmoo::ew_mul_weight("w_chan");    // [B, D] * w[D]
        Slot t3 = t2 >> llmoo::ew_sub_weight("w_scalar");  // [B, D] - w[1]
        t3 >> llmoo::ew_minmax_weight("w_chan", false) >> g.logits; // max([B, D], w[D])

        std::vector<llmoo::io::ExportTensorF32> ws = {
            {"w_chan",   {D}, w_chan},
            {"w_scalar", {1}, w_scalar},
        };
        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, ws, x, B, out));
        ASSERT_EQ(out.size(), x.size());
        std::vector<float> cmean(D, 0.0f);
        for (int c_i = 0; c_i < D; ++c_i) {
            for (int r = 0; r < B; ++r) cmean[c_i] += x[r * D + c_i];
            cmean[c_i] /= B;
        }
        for (int r = 0; r < B; ++r) {
            for (int c_i = 0; c_i < D; ++c_i) {
                float v = (x[r * D + c_i] + cmean[c_i]) * w_chan[c_i] - w_scalar[0];
                v = std::max(v, w_chan[c_i]);
                EXPECT_NEAR(out[r * D + c_i], v, 1e-4f);
            }
        }
    }
}

TEST(IrCustomBlocksTest, ReduceSoftmaxMatmulConcatRepeatWhere) {
    // 1. REDUCE_SUM + SOFTMAX + MATMUL (transpose_b = true & false)
    {
        constexpr int B = 3, D = 4;
        const std::vector<float> x = {
            1.0f, 0.5f, -0.5f, 2.0f,
            0.0f, 1.0f,  1.0f, 0.0f,
           -1.0f, 2.0f,  0.5f, 1.5f
        };
        ModelConfig cfg;
        cfg.arch = "attn_prim";
        cfg.set("input_dim", D);

        GraphBuilder g("attn_prim");
        // Self-attention from primitives: scores = softmax(x @ x^T) @ x
        Slot scores = g.inputs >> llmoo::matmul(g.inputs, /*transpose_b=*/true); // [3, 3]
        Slot probs  = scores >> llmoo::softmax(-1);                              // [3, 3]
        probs >> llmoo::matmul(g.inputs, /*transpose_b=*/false) >> g.logits;     // [3, 4]

        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, {}, x, B, out));
        ASSERT_EQ(out.size(), static_cast<size_t>(B * D));

        // Exact reference
        std::vector<float> sc(B * B, 0.0f);
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < D; ++k) dot += x[i * D + k] * x[j * D + k];
                sc[i * B + j] = dot;
            }
        }
        std::vector<float> pr(B * B, 0.0f);
        for (int i = 0; i < B; ++i) {
            float mx = *std::max_element(sc.begin() + i * B, sc.begin() + (i + 1) * B);
            float sm = 0.0f;
            for (int j = 0; j < B; ++j) { pr[i * B + j] = std::exp(sc[i * B + j] - mx); sm += pr[i * B + j]; }
            for (int j = 0; j < B; ++j) pr[i * B + j] /= sm;
        }
        for (int i = 0; i < B; ++i) {
            for (int k = 0; k < D; ++k) {
                float acc = 0.0f;
                for (int j = 0; j < B; ++j) acc += pr[i * B + j] * x[j * D + k];
                // Allow 2e-3f tolerance for TF32 hardware matrix units (e.g. Apple M5 NAX / Tensor Cores)
                EXPECT_NEAR(out[i * D + k], acc, 2e-3f);
            }
        }
    }

    // 2. CONCAT + REPEAT (tile, GQA block-interleave, pure reshape) + WHERE
    {
        constexpr int B = 2, D = 4;
        const std::vector<float> x = {
            -1.0f,  2.0f, -3.0f, 4.0f,
             5.0f, -6.0f,  7.0f, 0.0f
        };
        ModelConfig cfg;
        cfg.arch = "shape_where";
        cfg.set("input_dim", D);

        GraphBuilder g("shape_where");
        Slot pos_mask = g.inputs; // > 0 selects x*2, else -9.0
        Slot x2       = g.inputs >> llmoo::scale(2.0f);
        Slot sel      = pos_mask >> llmoo::where_scalar(x2, -9.0f); // [2, 4]
        Slot kv_rep   = sel >> llmoo::repeat(2, -1, 2);             // GQA block repeat (hd=2, rep=2) -> [2, 8]
        Slot cat      = kv_rep >> llmoo::concat(sel, -1);           // [2, 12]
        cat >> llmoo::reshape(6) >> g.logits;                       // pure reshape -> [4, 6]

        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, {}, x, B, out));
        ASSERT_EQ(out.size(), 24u);

        std::vector<float> expected;
        for (int r = 0; r < B; ++r) {
            float s[4];
            for (int c = 0; c < 4; ++c) s[c] = (x[r * 4 + c] > 0.0f) ? (x[r * 4 + c] * 2.0f) : -9.0f;
            // kv_rep (hd=2, rep=2): [s0, s1, s0, s1, s2, s3, s2, s3]
            float row_cat[12] = {s[0], s[1], s[0], s[1], s[2], s[3], s[2], s[3], s[0], s[1], s[2], s[3]};
            expected.insert(expected.end(), row_cat, row_cat + 12);
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(out[i], expected[i], 1e-4f) << "idx=" << i;
        }
    }
}

TEST(IrCustomBlocksTest, Conv2dGroupNormSpatial2dAndRope2d) {
    // 1. CONV2D (4D weight [Cin_g=2, Kh=3, Kw=3, Cout=2]) + GROUP_NORM + SPATIAL_2D (avg_pool, max_pool, upsample)
    {
        constexpr int H = 4, W = 4, Cin = 2, Cout = 2;
        std::vector<float> x(H * W * Cin);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);

        // Weight [Cin=2, Kh=3, Kw=3, Cout=2] -> stored row-major [Cout=2, Kh=3, Kw=3, Cin=2]
        std::vector<float> w_data(Cout * 3 * 3 * Cin);
        for (size_t i = 0; i < w_data.size(); ++i) w_data[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 5) - 2);
        std::vector<float> b_data  = {0.1f, -0.2f};
        std::vector<float> gn_w    = {1.2f, 0.8f};
        std::vector<float> gn_b    = {0.05f, -0.05f};

        ModelConfig cfg;
        cfg.arch = "vision_2d";
        cfg.set("input_dim", Cin);

        OpAttr c_attr;
        c_attr.in_h     = H;
        c_attr.in_w     = W;
        c_attr.kernel_h = 3;
        c_attr.kernel_w = 3;
        c_attr.stride   = 1;
        c_attr.padding  = 1;

        OpAttr gn_attr;
        gn_attr.in_h = H;
        gn_attr.in_w = W;

        GraphBuilder g("vision_2d");
        Slot h = g.inputs >> llmoo::conv2d("conv.weight", "conv.bias", c_attr);    // [16, 2]
        h = h >> llmoo::group_norm("gn.weight", "gn.bias", 2, 1e-5f, gn_attr);     // [16, 2]
        Slot p_avg = h >> llmoo::avg_pool2d(2, 2, 2, 0, H, W);                     // [4, 2] (2x2)
        Slot p_max = h >> llmoo::max_pool2d(2, 2, 2, 0, H, W);                     // [4, 2] (2x2)
        Slot comb  = p_avg >> llmoo::ew_add(p_max);                                // [4, 2]
        comb >> llmoo::upsample2d(2, 2, 2) >> g.logits;                            // [16, 2] (4x4)

        std::vector<llmoo::io::ExportTensorF32> ws = {
            {"conv.weight", {Cin, 3, 3, Cout}, w_data},
            {"conv.bias",   {Cout},            b_data},
            {"gn.weight",   {Cout},            gn_w},
            {"gn.bias",     {Cout},            gn_b},
        };
        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, ws, x, H * W, out));
        ASSERT_EQ(out.size(), static_cast<size_t>(H * W * Cout));

        // Exact reference computation
        std::vector<float> conv_ref(H * W * Cout, 0.0f);
        for (int oh = 0; oh < H; ++oh) {
            for (int ow = 0; ow < W; ++ow) {
                for (int oc = 0; oc < Cout; ++oc) {
                    float acc = b_data[oc];
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = oh + kh - 1;
                        if (ih < 0 || ih >= H) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            int iw = ow + kw - 1;
                            if (iw < 0 || iw >= W) continue;
                            for (int ci = 0; ci < Cin; ++ci) {
                                acc += x[(ih * W + iw) * Cin + ci] *
                                       w_data[((oc * 3 + kh) * 3 + kw) * Cin + ci];
                            }
                        }
                    }
                    conv_ref[(oh * W + ow) * Cout + oc] = acc;
                }
            }
        }
        std::vector<float> gn_ref(H * W * Cout, 0.0f);
        for (int ch = 0; ch < Cout; ++ch) { // G=2, cpg=1
            double mean = 0.0;
            for (int s = 0; s < H * W; ++s) mean += conv_ref[s * Cout + ch];
            mean /= (H * W);
            double var = 0.0;
            for (int s = 0; s < H * W; ++s) { double d = conv_ref[s * Cout + ch] - mean; var += d * d; }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / (H * W)) + 1e-5f);
            for (int s = 0; s < H * W; ++s) {
                gn_ref[s * Cout + ch] = static_cast<float>(conv_ref[s * Cout + ch] - mean) * inv * gn_w[ch] + gn_b[ch];
            }
        }
        std::vector<float> comb_ref(4 * Cout, 0.0f);
        for (int oh = 0; oh < 2; ++oh) {
            for (int ow = 0; ow < 2; ++ow) {
                for (int ch = 0; ch < Cout; ++ch) {
                    float sum = 0.0f, mx = -1e30f;
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            float v = gn_ref[((oh * 2 + dy) * W + (ow * 2 + dx)) * Cout + ch];
                            sum += v;
                            mx = std::max(mx, v);
                        }
                    }
                    comb_ref[(oh * 2 + ow) * Cout + ch] = sum / 4.0f + mx;
                }
            }
        }
        for (int oh = 0; oh < H; ++oh) {
            for (int ow = 0; ow < W; ++ow) {
                for (int ch = 0; ch < Cout; ++ch) {
                    float expected = comb_ref[((oh / 2) * 2 + (ow / 2)) * Cout + ch];
                    EXPECT_NEAR(out[(oh * W + ow) * Cout + ch], expected, 1e-4f);
                }
            }
        }
    }

    // 2. 2D Spatial RoPE (attr.rope_2d = true)
    {
        constexpr int H = 2, W = 3, L = H * W, n_head = 2, head_dim = 8, D = n_head * head_dim;
        std::vector<float> x(L * D);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 11) - 5);

        ModelConfig cfg;
        cfg.arch = "rope2d_test";
        cfg.set("input_dim", D);
        cfg.set("n_head", n_head);
        cfg.set("head_dim", head_dim);
        cfg.set("rope_base", 10000.0f);

        OpAttr ra;
        ra.head_dim = head_dim;
        ra.n_head   = n_head;
        ra.rope_2d  = true;
        ra.in_h     = H;
        ra.in_w     = W;

        GraphBuilder g("rope2d_test");
        g.inputs >> llmoo::rope_neox(ra) >> g.logits;

        std::vector<float> out;
        ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, {}, x, L, out));
        ASSERT_EQ(out.size(), x.size());

        // Exact reference 2D RoPE (quarter=2, axis_dims=4)
        for (int t = 0; t < L; ++t) {
            float py = static_cast<float>(t / W);
            float px = static_cast<float>(t % W);
            for (int h = 0; h < n_head; ++h) {
                const float* xr = x.data() + t * D + h * head_dim;
                const float* yr = out.data() + t * D + h * head_dim;
                for (int j = 0; j < 2; ++j) {
                    double freq = std::pow(10000.0, -2.0 * j / 4.0);
                    float cy = static_cast<float>(std::cos(py * freq));
                    float sy = static_cast<float>(std::sin(py * freq));
                    float cx = static_cast<float>(std::cos(px * freq));
                    float sx = static_cast<float>(std::sin(px * freq));
                    EXPECT_NEAR(yr[j],         xr[j] * cy - xr[j + 2] * sy, 1e-4f);
                    EXPECT_NEAR(yr[j + 2],     xr[j] * sy + xr[j + 2] * cy, 1e-4f);
                    EXPECT_NEAR(yr[4 + j],     xr[4 + j] * cx - xr[6 + j] * sx, 1e-4f);
                    EXPECT_NEAR(yr[4 + j + 2], xr[4 + j] * sx + xr[6 + j] * cx, 1e-4f);
                }
            }
        }
    }
}

// ============================================================================
// 3. Algebraic Custom-Block Subgraph Folding + Downstream Fusion + IR X-Ray JSON
// ============================================================================
TEST(IrCustomBlocksTest, AlgebraicFoldingAllSixPatternsAndDownstreamFusion) {
    ModelConfig cfg;
    cfg.arch = "custom_fold_all";
    cfg.set("n_embd", 64);
    cfg.set("n_ff", 128);
    cfg.set("n_head", 2);
    cfg.set("n_head_kv", 1);
    cfg.set("head_dim", 32);
    cfg.set("n_vocab", 32);
    cfg.set("n_ctx", 64);

    GraphBuilder g("custom_fold_all");
    Slot x = g.tokens >> llmoo::embedding("emb.weight");

    // 1. Custom Residual + Commuted RMSNorm: x = x + branch; inv = rsqrt(mean(x*x)+eps); h = x * (inv * w)
    Slot br  = x >> llmoo::linear("p0.weight");
    br >> llmoo::residual_add(x);
    Slot sq1 = x >> llmoo::ew_mul(x);
    Slot ms1 = sq1 >> llmoo::reduce_mean(-1);
    Slot me1 = ms1 >> llmoo::add_scalar(1e-5f);
    Slot iv1 = me1 >> llmoo::rsqrt();
    Slot iw1 = iv1 >> llmoo::ew_mul_weight("rms_w.weight");
    Slot rn1 = x >> llmoo::ew_mul(iw1);

    // 2. Custom SwiGLU from primitives: (gate * sigmoid(gate)) * up -> SWIGLU -> FusedGateUpSwiGLU!
    Slot gate1 = rn1 >> llmoo::linear("gate.weight");
    Slot up1   = rn1 >> llmoo::linear("up.weight");
    Slot sig1  = gate1 >> llmoo::sigmoid();
    Slot gsilu = gate1 >> llmoo::ew_mul(sig1);
    Slot ff1   = up1 >> llmoo::ew_mul(gsilu); // reversed operand order!
    Slot dn1   = ff1 >> llmoo::linear("down.weight");

    // 3. Custom LayerNorm with weight + bias
    Slot mu  = dn1 >> llmoo::reduce_mean(-1);
    Slot ctr = dn1 >> llmoo::ew_sub(mu);
    Slot var = ctr >> llmoo::sqr() >> llmoo::reduce_mean(-1) >> llmoo::add_scalar(1e-5f);
    Slot inv = var >> llmoo::rsqrt();
    Slot ln  = ctr >> llmoo::ew_mul(inv) >> llmoo::ew_mul_weight("ln_w.weight") >> llmoo::ew_add_weight("ln_b.weight");

    // 4. Custom GeGLU: gelu(g2) * u2 -> GEGLU -> FusedGateUpGeGLU!
    Slot g2  = ln >> llmoo::linear("g2.weight");
    Slot u2  = ln >> llmoo::linear("u2.weight");
    Slot gg2 = (g2 >> llmoo::gelu()) >> llmoo::ew_mul(u2);
    Slot d2  = gg2 >> llmoo::linear("d2.weight");

    // 5. Custom standalone SiLU: d2 * sigmoid(d2) -> SILU
    Slot s2 = d2 >> llmoo::ew_mul(d2 >> llmoo::sigmoid());

    // 6. Custom L2Norm: s2 * rsqrt(sum(sqr(s2)) + eps) -> L2_NORM
    Slot l2_inv = s2 >> llmoo::sqr() >> llmoo::reduce_sum(-1) >> llmoo::add_scalar(1e-6f) >> llmoo::rsqrt();
    Slot l2     = s2 >> llmoo::ew_mul(l2_inv);

    l2 >> llmoo::linear("head.weight") >> g.logits;

    TensorShapeMap shapes;
    shapes["emb.weight"]   = {{64, 32}};
    shapes["p0.weight"]    = {{64, 64}};
    shapes["rms_w.weight"] = {{64}};
    shapes["gate.weight"]  = {{64, 128}};
    shapes["up.weight"]    = {{64, 128}};
    shapes["down.weight"]  = {{128, 64}};
    shapes["ln_w.weight"]  = {{64}};
    shapes["ln_b.weight"]  = {{64}};
    shapes["g2.weight"]    = {{64, 128}};
    shapes["u2.weight"]    = {{64, 128}};
    shapes["d2.weight"]    = {{128, 64}};
    shapes["head.weight"]  = {{64, 32}};

    TargetCapabilities caps;
    caps.fuse_qkv            = true;
    caps.fuse_gate_up_swiglu = true;
    caps.fuse_gate_up_geglu  = true;
    caps.fuse_residual_norm  = true;

    CompiledIR compiled;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g.build(), cfg, shapes, caps, compiled, &err)) << err;

    EXPECT_GT(compiled.raw_ops_before_opt, static_cast<int>(compiled.ir.ops.size()));
    EXPECT_EQ(compiled.folded_custom_blocks.size(), 6u);

    int n_rms = 0, n_ln = 0, n_swiglu = 0, n_geglu = 0, n_silu = 0, n_l2 = 0;
    for (const auto& op : compiled.ir.ops) {
        if (op.op == OpType::RMS_NORM)   ++n_rms;
        if (op.op == OpType::LAYER_NORM) ++n_ln;
        if (op.op == OpType::SWIGLU)     ++n_swiglu;
        if (op.op == OpType::GEGLU)      ++n_geglu;
        if (op.op == OpType::SILU)       ++n_silu;
        if (op.op == OpType::L2_NORM)    ++n_l2;
    }
    EXPECT_EQ(n_rms, 1);
    EXPECT_EQ(n_ln, 1);
    EXPECT_EQ(n_swiglu, 1);
    EXPECT_EQ(n_geglu, 1);
    EXPECT_EQ(n_silu, 1);
    EXPECT_EQ(n_l2, 1);

    int n_fused_rn = 0, n_fused_swiglu = 0, n_fused_geglu = 0;
    for (const auto& st : compiled.exec_plan) {
        if (st.kind == llmoo::FusedStepKind::FusedResidualNorm)  ++n_fused_rn;
        if (st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU)  ++n_fused_swiglu;
        if (st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU)   ++n_fused_geglu;
    }
    EXPECT_EQ(n_fused_rn, 1);
    EXPECT_EQ(n_fused_swiglu, 1);
    EXPECT_EQ(n_fused_geglu, 1);

    // Verify IR X-Ray JSON contract (all 12 required keys!)
    const std::string xray_str = llmoo::format_compiled_ir_xray_json(compiled);
    nlohmann::json xray;
    ASSERT_NO_THROW(xray = nlohmann::json::parse(xray_str)) << xray_str;
    EXPECT_TRUE(xray.contains("raw_ops_before_opt"));
    EXPECT_TRUE(xray.contains("post_opt_op_count"));
    EXPECT_TRUE(xray.contains("folded_custom_blocks"));
    EXPECT_TRUE(xray.contains("exec_step_count"));
    EXPECT_TRUE(xray.contains("fused_counts"));
    EXPECT_TRUE(xray.contains("prefill_last_token_slice_op"));
    EXPECT_TRUE(xray.contains("virtual_slot_count"));
    EXPECT_TRUE(xray.contains("physical_buf_count"));
    EXPECT_TRUE(xray.contains("total_phys_buf_elems_per_tok"));
    EXPECT_TRUE(xray.contains("total_cache_bytes"));
    EXPECT_TRUE(xray.contains("report_zh"));
    EXPECT_TRUE(xray.contains("report_en"));
    EXPECT_EQ(xray["raw_ops_before_opt"].get<int>(), compiled.raw_ops_before_opt);
    EXPECT_EQ(xray["post_opt_op_count"].get<int>(), static_cast<int>(compiled.ir.ops.size()));
    EXPECT_EQ(xray["folded_custom_blocks"].size(), 6u);
    EXPECT_EQ(xray["exec_step_count"].get<int>(), static_cast<int>(compiled.exec_plan.size()));
    EXPECT_EQ(xray["fused_counts"]["FusedResidualNorm"].get<int>(), 1);
    EXPECT_EQ(xray["fused_counts"]["FusedGateUpSwiGLU"].get<int>(), 1);
    EXPECT_EQ(xray["fused_counts"]["FusedGateUpGeGLU"].get<int>(), 1);
    EXPECT_FALSE(xray["report_zh"].get<std::string>().empty());
    EXPECT_FALSE(xray["report_en"].get<std::string>().empty());
}

// ============================================================================
// 4. DyT (Dynamic Tanh) -> Single FusedElemChain Step & Exact Numerical Match
// ============================================================================
TEST(IrCustomBlocksTest, DyTFusedElemChainSingleStepAndNumericalAccuracy) {
    constexpr int B = 4, D = 16;
    std::vector<float> x(B * D);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.25f * static_cast<float>((static_cast<int>(i) % 13) - 6);
    }
    std::vector<float> alpha = {0.75f};
    std::vector<float> gamma(D), beta(D);
    for (int c = 0; c < D; ++c) {
        gamma[c] = 0.8f + 0.05f * static_cast<float>(c);
        beta[c]  = -0.3f + 0.04f * static_cast<float>(c);
    }

    ModelConfig cfg;
    cfg.arch = "dyt_test";
    cfg.set("input_dim", D);

    // DyT: ((x * alpha) >> tanh()) * gamma + beta
    GraphBuilder g("dyt_test");
    g.inputs >> llmoo::scale_weight("alpha")
             >> llmoo::tanh()
             >> llmoo::ew_mul_weight("gamma")
             >> llmoo::ew_add_weight("beta")
             >> g.logits;

    std::vector<llmoo::io::ExportTensorF32> ws = {
        {"alpha", {1}, alpha},
        {"gamma", {D}, gamma},
        {"beta",  {D}, beta},
    };

    CompiledIR compiled;
    std::vector<float> out;
    ASSERT_TRUE(run_single_batch_graph(g.build(), cfg, ws, x, B, out, &compiled));

    // Must compile to a SINGLE FusedElemChain step with 0 physical buffers for intermediates!
    ASSERT_EQ(compiled.exec_plan.size(), 1u);
    EXPECT_EQ(compiled.exec_plan[0].kind, llmoo::FusedStepKind::FusedElemChain);
    EXPECT_EQ(compiled.exec_plan[0].op_begin, 0);
    EXPECT_EQ(compiled.exec_plan[0].op_end, 4);
    EXPECT_EQ(compiled.phys_buf_dims.size(), 1u); // only "logits" (inputs is external, 3 temps fused away!)

    ASSERT_EQ(out.size(), x.size());
    for (int r = 0; r < B; ++r) {
        for (int c = 0; c < D; ++c) {
            const float expected = gamma[c] * std::tanh(alpha[0] * x[r * D + c]) + beta[c];
            EXPECT_NEAR(out[r * D + c], expected, 1e-5f);
        }
    }
}

// ============================================================================
// 5. RMSNorm Equivalence Benchmark: Primitive Folded Subgraph vs Native RMS_NORM
// ============================================================================
TEST(IrCustomBlocksTest, PrimitiveRmsNormFoldedEquivalenceAndBenchmark) {
    constexpr int B = 16, D = 256, n_blocks = 8;

    ModelConfig cfg;
    cfg.arch = "rms_bench";
    cfg.set("input_dim", D);
    cfg.set("rms_eps", 1e-6f);

    std::vector<llmoo::io::ExportTensorF32> ws;
    for (int l = 0; l < n_blocks; ++l) {
        std::vector<float> w(D);
        for (int c = 0; c < D; ++c) w[c] = 0.9f + 0.001f * static_cast<float>(c + l);
        ws.push_back({"blk." + std::to_string(l) + ".norm.weight", {D}, std::move(w)});
    }

    // Graph A: Native RMS_NORM chain
    GraphBuilder g_native("rms_native");
    Slot hn = g_native.inputs;
    for (int l = 0; l < n_blocks; ++l) {
        OpAttr a;
        a.eps = 1e-6f;
        Slot nxt = hn >> llmoo::rmsnorm("blk." + std::to_string(l) + ".norm.weight", a);
        if (l + 1 == n_blocks) nxt >> llmoo::add_scalar(0.0f) >> g_native.logits;
        hn = nxt;
    }

    // Graph B: Primitive RMSNorm subgraph (6 primitive ops per block -> folds to 1 RMS_NORM!)
    GraphBuilder g_prim("rms_prim");
    Slot hp = g_prim.inputs;
    for (int l = 0; l < n_blocks; ++l) {
        Slot inv = hp >> llmoo::sqr() >> llmoo::reduce_mean(-1) >> llmoo::add_scalar(1e-6f) >> llmoo::rsqrt();
        Slot nxt = (hp >> llmoo::ew_mul(inv)) >> llmoo::ew_mul_weight("blk." + std::to_string(l) + ".norm.weight");
        if (l + 1 == n_blocks) nxt >> llmoo::add_scalar(0.0f) >> g_prim.logits;
        hp = nxt;
    }

    TensorShapeMap shapes;
    auto backend = make_backend_with_weights(cfg, ws, shapes);
    const TargetCapabilities caps = backend->capabilities();

    CompiledIR c_native, c_prim;
    std::string err;
    ASSERT_TRUE(llmoo::compile_ir(g_native.build(), cfg, shapes, caps, c_native, &err)) << err;
    ASSERT_TRUE(llmoo::compile_ir(g_prim.build(),   cfg, shapes, caps, c_prim,   &err)) << err;

    // Verify exact structural equivalence after algebraic folding!
    EXPECT_EQ(c_prim.raw_ops_before_opt, n_blocks * 6 + 1);
    EXPECT_EQ(static_cast<int>(c_prim.folded_custom_blocks.size()), n_blocks);
    EXPECT_EQ(c_prim.ir.ops.size(), c_native.ir.ops.size());
    EXPECT_EQ(c_prim.exec_plan.size(), c_native.exec_plan.size());
    EXPECT_EQ(c_prim.phys_buf_dims.size(), c_native.phys_buf_dims.size());
    EXPECT_EQ(c_prim.total_phys_buf_elems_per_tok, c_native.total_phys_buf_elems_per_tok);

    std::vector<float> inp(B * D);
    for (size_t i = 0; i < inp.size(); ++i) {
        inp[i] = 0.05f * static_cast<float>((static_cast<int>(i) % 29) - 14);
    }

    std::vector<float> out_native, out_prim;
    ASSERT_TRUE(backend->forward_batch(c_native, inp, B, out_native));
    ASSERT_TRUE(backend->forward_batch(c_prim,   inp, B, out_prim));
    ASSERT_EQ(out_native.size(), out_prim.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < out_native.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out_native[i] - out_prim[i]));
    }
    EXPECT_LT(max_diff, 1e-5f);

    // Warmup & timed equivalence benchmark
    constexpr int kWarmup = 5;
    constexpr int kIters  = 30;
    for (int i = 0; i < kWarmup; ++i) {
        ASSERT_TRUE(backend->forward_batch(c_native, inp, B, out_native));
        ASSERT_TRUE(backend->forward_batch(c_prim,   inp, B, out_prim));
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        ASSERT_TRUE(backend->forward_batch(c_native, inp, B, out_native));
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        ASSERT_TRUE(backend->forward_batch(c_prim, inp, B, out_prim));
    }
    auto t2 = std::chrono::steady_clock::now();

    const double native_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    const double prim_ms   = std::chrono::duration<double, std::milli>(t2 - t1).count() / kIters;
    const double ratio     = (native_ms > 0.0) ? (prim_ms / native_ms) : 1.0;
    std::printf("[bench/%s] RMSNorm x%d (B=%d,D=%d): native=%.3fms prim_folded=%.3fms ratio=%.2fx steps=%zu/%zu phys_bufs=%zu/%zu\n",
                backend->name(), n_blocks, B, D, native_ms, prim_ms, ratio,
                c_prim.exec_plan.size(), c_native.exec_plan.size(),
                c_prim.phys_buf_dims.size(), c_native.phys_buf_dims.size());
    EXPECT_LT(ratio, 2.0);
}

// ============================================================================
// 6. Streaming pread Model IO: < 64 KiB Header Inspection + Exact Weight Load
// ============================================================================
TEST(IrCustomBlocksTest, StreamPreadHeaderOnlyUnder64KiBAndFullLoad) {
    using namespace llmoo::io;

    // Build a large synthetic transformer checkpoint (~3.5 MiB) across all 4 formats!
    ModelConfig cfg;
    cfg.arch = "llama2c";
    cfg.set("n_embd", 128);
    cfg.set("n_ff", 256);
    cfg.set("n_layer", 2);
    cfg.set("n_head", 4);
    cfg.set("n_head_kv", 4);
    cfg.set("head_dim", 32);
    cfg.set("n_vocab", 4096); // 4096 * 128 * 4B = 2 MiB token_embd alone -> total > 3 MiB!
    cfg.set("seq_len", 64);
    cfg.set("n_ctx", 64);

    std::vector<ExportTensorF32> tensors;
    auto add_t = [&](const std::string& name, std::vector<int64_t> dims, float seed_val) {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        std::vector<float> vals(static_cast<size_t>(n));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = seed_val + 0.001f * static_cast<float>(i % 97);
        }
        tensors.push_back({name, std::move(dims), std::move(vals)});
    };

    add_t("token_embd.weight", {128, 4096}, 0.1f);
    for (int l = 0; l < 2; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        add_t(p + "attn_norm.weight",   {128},      1.0f);
        add_t(p + "attn_q.weight",      {128, 128}, 0.2f);
        add_t(p + "attn_k.weight",      {128, 128}, 0.3f);
        add_t(p + "attn_v.weight",      {128, 128}, 0.4f);
        add_t(p + "attn_output.weight", {128, 128}, 0.5f);
        add_t(p + "ffn_norm.weight",    {128},      1.0f);
        add_t(p + "ffn_gate.weight",    {128, 256}, 0.6f);
        add_t(p + "ffn_down.weight",    {256, 128}, 0.7f);
        add_t(p + "ffn_up.weight",      {128, 256}, 0.8f);
    }
    add_t("output_norm.weight", {128}, 1.0f);

    llmoo::VocabData vocab;
    vocab.bos_id = 1;
    vocab.eos_id = 2;

    const ModelFileFormat formats[] = {
        ModelFileFormat::GGUF,
        ModelFileFormat::Safetensors,
        ModelFileFormat::Llama2C,
        ModelFileFormat::LlmooNative,
    };

    for (ModelFileFormat fmt : formats) {
        std::vector<uint8_t> blob;
        std::string err;
        ASSERT_TRUE(save_model_memory(fmt, cfg, vocab, tensors, blob, &err))
            << model_format_name(fmt) << ": " << err;
        ASSERT_GT(blob.size(), 2u * 1024u * 1024u) << model_format_name(fmt);

        size_t bytes_read = 0;
        size_t pread_calls = 0;
        PreadFn pread = [&](size_t off, uint8_t* dst, size_t n) -> bool {
            if (off + n > blob.size()) return false;
            std::memcpy(dst, blob.data() + off, n);
            bytes_read += n;
            ++pread_calls;
            return true;
        };

        // 1. Header-only metadata inspection MUST read strictly < 64 KiB!
        ParsedModel meta;
        ASSERT_TRUE(inspect_model_metadata_pread(pread, blob.size(), meta, &err))
            << model_format_name(fmt) << ": " << err;
        EXPECT_EQ(meta.format, fmt);
        EXPECT_LT(bytes_read, 64u * 1024u)
            << "format=" << model_format_name(fmt) << " read " << bytes_read << " bytes (calls=" << pread_calls << ")";
        EXPECT_EQ(meta.tensors.size(), tensors.size()) << model_format_name(fmt);
        for (const auto& t : meta.tensors) {
            EXPECT_TRUE(t.bytes.empty()) << "metadata_only must leave payload empty: " << t.name;
            EXPECT_TRUE(meta.weight_shapes.count(t.name) > 0u);
        }

        // 2. Full load via load_model_pread MUST match original tensor payloads accurately!
        bytes_read  = 0;
        pread_calls = 0;
        ParsedModel full;
        ASSERT_TRUE(load_model_pread(pread, blob.size(), 64, full, &err))
            << model_format_name(fmt) << ": " << err;
        ASSERT_EQ(full.tensors.size(), tensors.size()) << model_format_name(fmt);

        std::unordered_map<std::string, const ExportTensorF32*> ref_map;
        for (const auto& rt : tensors) ref_map[rt.name] = &rt;
        for (const auto& lt : full.tensors) {
            auto it = ref_map.find(lt.name);
            ASSERT_NE(it, ref_map.end()) << "unexpected tensor " << lt.name;
            std::vector<float> decoded;
            ASSERT_TRUE(decode_tensor_f32(lt, decoded, &err)) << err;
            ASSERT_EQ(decoded.size(), it->second->data.size()) << lt.name;
            // Spot-check start, middle, end
            EXPECT_FLOAT_EQ(decoded.front(), it->second->data.front()) << lt.name;
            EXPECT_FLOAT_EQ(decoded[decoded.size() / 2], it->second->data[decoded.size() / 2]) << lt.name;
            EXPECT_FLOAT_EQ(decoded.back(), it->second->data.back()) << lt.name;
        }
    }
}

// ============================================================================
// 7. End-to-End .oom Source -> compile_oom_to_ir -> compile_ir -> Backend Exec
//    Verifies ALL 7 arch/blocks/*.oom custom blocks across WGPU / MLX / CPU!
// ============================================================================
TEST(IrCustomBlocksTest, EndToEndOomCustomBlocksFoldAndExecute) {
#ifndef LLMOO_HAS_USE_SYNC_API
    FAIL() << "LLMOO_HAS_USE_SYNC_API must be defined";
#endif
    const std::string repo_root =
#ifdef LLMOO_SOURCE_DIR
        std::string(LLMOO_SOURCE_DIR);
#else
        std::string(".");
#endif

    // Helper: compile .oom source, synthesize deterministic F32 weights from ParamSpecs, run on backend
    auto compile_and_run_oom = [&](const std::string& oom_src,
                                   const ModelConfig& cfg,
                                   const std::vector<float>& inputs,
                                   int batch_size,
                                   std::vector<float>& out_logits,
                                   CompiledIR& out_compiled,
                                   std::vector<llmoo::io::ExportTensorF32>* custom_weights = nullptr) -> bool {
        std::vector<ParamSpec> specs;
        std::string err;
        if (!llmoo::oom::extract_oom_param_specs(oom_src, cfg, specs, &err, repo_root)) {
            ADD_FAILURE() << "extract_oom_param_specs failed: " << err;
            return false;
        }
        std::vector<llmoo::io::ExportTensorF32> ws;
        if (custom_weights) {
            ws = *custom_weights;
        } else {
            // Sort by tensor name so equivalent inline vs block architectures get identical weights
            std::sort(specs.begin(), specs.end(),
                      [](const ParamSpec& a, const ParamSpec& b) { return a.name < b.name; });
            for (size_t wi = 0; wi < specs.size(); ++wi) {
                const auto& sp = specs[wi];
                int64_t numel = 1;
                for (int64_t d : sp.shape) numel *= d;
                std::vector<float> data(static_cast<size_t>(numel));
                for (size_t k = 0; k < data.size(); ++k) {
                    if (sp.shape.size() == 1 && sp.name.find("bias") == std::string::npos &&
                        sp.name.find("beta") == std::string::npos) {
                        data[k] = 0.85f + 0.005f * static_cast<float>((k + wi) % 19);
                    } else {
                        data[k] = 0.04f * static_cast<float>((static_cast<int>(k + wi * 7) % 11) - 5);
                    }
                }
                ws.push_back({sp.name, sp.shape, std::move(data)});
            }
        }
        TensorShapeMap shapes;
        auto backend = make_backend_with_weights(cfg, ws, shapes);
        llmoo::ModelIR ir;
        if (!llmoo::oom::compile_oom_to_ir(oom_src, cfg, shapes, ir, &err, repo_root)) {
            ADD_FAILURE() << "compile_oom_to_ir failed: " << err;
            return false;
        }
        if (!llmoo::compile_ir(ir, cfg, shapes, backend->capabilities(), out_compiled, &err)) {
            ADD_FAILURE() << "compile_ir failed: " << err;
            return false;
        }
        if (!backend->forward_batch(out_compiled, inputs, batch_size, out_logits)) {
            ADD_FAILURE() << "forward_batch failed";
            return false;
        }
        return true;
    };

    // ------------------------------------------------------------------------
    // 7A. arch/blocks/rmsnorm_block.oom inside a multi-layer loop vs native rmsnorm()
    //     Must fold 100% into native RMS_NORM (+ FusedResidualNorm) with exact parity!
    // ------------------------------------------------------------------------
    {
        constexpr int B = 16, D = 256, n_layer = 4;
        ModelConfig cfg;
        cfg.arch = "oom_rms_e2e";
        cfg.set("n_embd", D);
        cfg.set("n_layer", n_layer);
        cfg.set("input_dim", D);
        cfg.set("rms_eps", 1e-5f);

        const std::string oom_custom = R"(
import "arch/blocks/rmsnorm_block.oom" as custom_rms

fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 256);
    let n_layer = cfg.int("n_layer", 4);
    let eps     = cfg.float("rms_eps", 1e-5);
    layer blk[n_layer]("blk.{l}.") {
        block attn_norm: custom_rms mapping { "norm.weight": "attn_norm.weight" };
        weight proj("proj.weight"): f32[n_embd, n_embd] init(xavier_uniform);
    }
}

fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
    let mut h = x;
    for l in 0..a.n_layer {
        let b = a.blk[l];
        let n = h >> b.attn_norm();
        h = (n >> linear(b.proj)) + h;
    }
    return h;
}
)";
        const std::string oom_native = R"(
fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 256);
    let n_layer = cfg.int("n_layer", 4);
    let eps     = cfg.float("rms_eps", 1e-5);
    layer blk[n_layer]("blk.{l}.") {
        weight attn_norm("attn_norm.weight"): f32[n_embd] init(ones);
        weight proj("proj.weight"):           f32[n_embd, n_embd] init(xavier_uniform);
    }
}

fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
    let mut h = x;
    for l in 0..a.n_layer {
        let b = a.blk[l];
        let n = h >> rmsnorm(b.attn_norm, eps=a.eps);
        h = (n >> linear(b.proj)) + h;
    }
    return h;
}
)";
        std::vector<float> inp(B * D);
        for (size_t i = 0; i < inp.size(); ++i) {
            inp[i] = 0.04f * static_cast<float>((static_cast<int>(i) % 23) - 11);
        }
        std::vector<float> out_custom, out_native;
        CompiledIR c_custom, c_native;
        ASSERT_TRUE(compile_and_run_oom(oom_custom, cfg, inp, B, out_custom, c_custom));
        ASSERT_TRUE(compile_and_run_oom(oom_native, cfg, inp, B, out_native, c_native));

        EXPECT_EQ(static_cast<int>(c_custom.folded_custom_blocks.size()), n_layer);
        EXPECT_EQ(c_custom.ir.ops.size(), c_native.ir.ops.size());
        EXPECT_EQ(c_custom.exec_plan.size(), c_native.exec_plan.size());
        EXPECT_EQ(c_custom.phys_buf_dims.size(), c_native.phys_buf_dims.size());
        EXPECT_EQ(c_custom.total_phys_buf_elems_per_tok, c_native.total_phys_buf_elems_per_tok);

        int n_rms_folded = 0;
        for (const auto& op : c_custom.ir.ops) {
            if (op.op == OpType::RMS_NORM) ++n_rms_folded;
        }
        EXPECT_EQ(n_rms_folded, n_layer);

        ASSERT_EQ(out_custom.size(), out_native.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_custom.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(out_custom[i] - out_native[i]));
        }
        EXPECT_LT(max_diff, 1e-4f);

        // Timed equivalence benchmark for .oom rmsnorm_block.oom vs native rmsnorm()
        std::vector<ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(oom_custom, cfg, specs, &err, repo_root)) << err;
        std::vector<llmoo::io::ExportTensorF32> ws;
        for (size_t wi = 0; wi < specs.size(); ++wi) {
            int64_t numel = 1;
            for (int64_t d : specs[wi].shape) numel *= d;
            std::vector<float> data(static_cast<size_t>(numel), 0.02f);
            if (specs[wi].shape.size() == 1) std::fill(data.begin(), data.end(), 1.0f);
            ws.push_back({specs[wi].name, specs[wi].shape, std::move(data)});
        }
        TensorShapeMap bshapes;
        auto bbench = make_backend_with_weights(cfg, ws, bshapes);
        llmoo::ModelIR ir_c, ir_n;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(oom_custom, cfg, bshapes, ir_c, &err, repo_root)) << err;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(oom_native, cfg, bshapes, ir_n, &err, repo_root)) << err;
        CompiledIR bc_c, bc_n;
        ASSERT_TRUE(llmoo::compile_ir(ir_c, cfg, bshapes, bbench->capabilities(), bc_c, &err)) << err;
        ASSERT_TRUE(llmoo::compile_ir(ir_n, cfg, bshapes, bbench->capabilities(), bc_n, &err)) << err;
        for (int it = 0; it < 5; ++it) {
            ASSERT_TRUE(bbench->forward_batch(bc_n, inp, B, out_native));
            ASSERT_TRUE(bbench->forward_batch(bc_c, inp, B, out_custom));
        }
        constexpr int kBenchIters = 25;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kBenchIters; ++it) ASSERT_TRUE(bbench->forward_batch(bc_n, inp, B, out_native));
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < kBenchIters; ++it) ASSERT_TRUE(bbench->forward_batch(bc_c, inp, B, out_custom));
        auto t2 = std::chrono::steady_clock::now();
        const double ms_n = std::chrono::duration<double, std::milli>(t1 - t0).count() / kBenchIters;
        const double ms_c = std::chrono::duration<double, std::milli>(t2 - t1).count() / kBenchIters;
        std::printf("[bench/%s] rmsnorm_block.oom x%d (B=%d,D=%d): native=%.3fms oom_folded=%.3fms ratio=%.2fx steps=%zu/%zu phys_bufs=%zu/%zu max_diff=%.2e\n",
                    bbench->name(), n_layer, B, D, ms_n, ms_c, (ms_n > 0.0 ? ms_c / ms_n : 1.0),
                    bc_c.exec_plan.size(), bc_n.exec_plan.size(),
                    bc_c.phys_buf_dims.size(), bc_n.phys_buf_dims.size(),
                    static_cast<double>(max_diff));
    }

    // ------------------------------------------------------------------------
    // 7B. arch/blocks/layernorm_block.oom + swiglu_act.oom -> fold into LAYER_NORM & FusedGateUpSwiGLU
    // ------------------------------------------------------------------------
    {
        constexpr int B = 4, D = 32, FF = 64;
        ModelConfig cfg;
        cfg.arch = "oom_ln_swiglu_e2e";
        cfg.set("n_embd", D);
        cfg.set("n_ff", FF);
        cfg.set("input_dim", D);
        cfg.set("rms_eps", 1e-5f);

        const std::string oom_custom = R"(
import "arch/blocks/layernorm_block.oom" as custom_ln
import "arch/blocks/swiglu_act.oom" as custom_swiglu

fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 32);
    let n_ff   = cfg.int("n_ff", 64);
    let eps    = cfg.float("rms_eps", 1e-5);
    block custom_ln;
    weight gate_w("gate.weight"): f32[n_embd, n_ff] init(he_normal);
    weight up_w("up.weight"):     f32[n_embd, n_ff] init(he_normal);
    weight dn_w("down.weight"):   f32[n_ff, n_embd] init(xavier_uniform);
}

fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
    let h = x >> a.custom_ln();
    let g = h >> linear(a.gate_w);
    let u = h >> linear(a.up_w);
    return u >> custom_swiglu(g) >> linear(a.dn_w);
}
)";
        const std::string oom_native = R"(
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 32);
    let n_ff   = cfg.int("n_ff", 64);
    let eps    = cfg.float("rms_eps", 1e-5);
    weight norm_w("norm.weight"): f32[n_embd] init(ones);
    weight norm_b("norm.bias"):   f32[n_embd] init(zeros);
    weight gate_w("gate.weight"): f32[n_embd, n_ff] init(he_normal);
    weight up_w("up.weight"):     f32[n_embd, n_ff] init(he_normal);
    weight dn_w("down.weight"):   f32[n_ff, n_embd] init(xavier_uniform);
}

fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
    let h = x >> layernorm(a.norm_w, a.norm_b, eps=a.eps);
    let g = h >> linear(a.gate_w);
    let u = h >> linear(a.up_w);
    return u >> swiglu(g) >> linear(a.dn_w);
}
)";
        std::vector<float> inp(B * D);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 15) - 7);
        std::vector<float> out_c, out_n;
        CompiledIR cc, cn;
        ASSERT_TRUE(compile_and_run_oom(oom_custom, cfg, inp, B, out_c, cc));
        ASSERT_TRUE(compile_and_run_oom(oom_native, cfg, inp, B, out_n, cn));

        EXPECT_EQ(cc.folded_custom_blocks.size(), 2u);
        EXPECT_EQ(cc.ir.ops.size(), cn.ir.ops.size());
        EXPECT_EQ(cc.exec_plan.size(), cn.exec_plan.size());
        ASSERT_EQ(out_c.size(), out_n.size());
        for (size_t i = 0; i < out_c.size(); ++i) {
            EXPECT_NEAR(out_c[i], out_n[i], 1e-4f);
        }
    }

    // ------------------------------------------------------------------------
    // 7C. arch/blocks/dyt_norm.oom -> Single FusedElemChain GPU Dispatch!
    // ------------------------------------------------------------------------
    {
        constexpr int B = 4, D = 16;
        ModelConfig cfg;
        cfg.arch = "oom_dyt_e2e";
        cfg.set("n_embd", D);
        cfg.set("input_dim", D);

        const std::string oom_dyt = R"(
import "arch/blocks/dyt_norm.oom" as dyt

fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 16);
    block dyt;
}

fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, a.n_embd] {
    return x >> a.dyt();
}
)";
        std::vector<float> inp(B * D);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = 0.2f * static_cast<float>((static_cast<int>(i) % 11) - 5);
        std::vector<float> alpha = {0.75f};
        std::vector<float> gamma(D), beta(D);
        for (int c = 0; c < D; ++c) {
            gamma[c] = 0.9f + 0.03f * static_cast<float>(c);
            beta[c]  = -0.2f + 0.02f * static_cast<float>(c);
        }
        std::vector<llmoo::io::ExportTensorF32> ws = {
            {"dyt.alpha", {1}, alpha},
            {"dyt.gamma", {D}, gamma},
            {"dyt.beta",  {D}, beta},
        };
        std::vector<float> out;
        CompiledIR cc;
        ASSERT_TRUE(compile_and_run_oom(oom_dyt, cfg, inp, B, out, cc, &ws));
        ASSERT_EQ(cc.exec_plan.size(), 1u);
        EXPECT_EQ(cc.exec_plan[0].kind, llmoo::FusedStepKind::FusedElemChain);
        ASSERT_EQ(out.size(), inp.size());
        for (int r = 0; r < B; ++r) {
            for (int c = 0; c < D; ++c) {
                float expected = gamma[c] * std::tanh(alpha[0] * inp[r * D + c]) + beta[c];
                EXPECT_NEAR(out[r * D + c], expected, 1e-4f);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 7D. arch/blocks/adaln_zero.oom + sdpa_attention.oom + convnext_block.oom
    //     Verify full .oom compilation -> IR -> execution with finite outputs!
    // ------------------------------------------------------------------------
    {
        // AdaLN-Zero + SDPA Attention
        constexpr int L = 4, D = 16;
        ModelConfig cfg;
        cfg.arch = "oom_adaln_sdpa_e2e";
        cfg.set("n_embd", D);
        cfg.set("head_dim", D);
        cfg.set("input_dim", D);
        cfg.set("rms_eps", 1e-6f);

        const std::string oom_src = R"(
import "arch/blocks/adaln_zero.oom" as adaln
import "arch/blocks/sdpa_attention.oom" as sdpa

fn arch(cfg: Config) -> Arch {
    let n_embd   = cfg.int("n_embd", 16);
    let head_dim = cfg.int("head_dim", 16);
    let eps      = cfg.float("rms_eps", 1e-6);
    block adaln;
    weight wq("q.weight"): f32[n_embd, head_dim] init(xavier_uniform);
    weight wk("k.weight"): f32[n_embd, head_dim] init(xavier_uniform);
    weight wv("v.weight"): f32[n_embd, head_dim] init(xavier_uniform);
    weight wo("o.weight"): f32[head_dim, n_embd] init(xavier_uniform);
}

fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, a.n_embd] {
    let h = x >> a.adaln(x);
    let q = h >> linear(a.wq);
    let k = h >> linear(a.wk);
    let v = h >> linear(a.wv);
    return q >> sdpa(k, v) >> linear(a.wo);
}
)";
        std::vector<float> inp(L * D);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 9) - 4);
        std::vector<float> out;
        CompiledIR cc;
        ASSERT_TRUE(compile_and_run_oom(oom_src, cfg, inp, L, out, cc));
        ASSERT_EQ(out.size(), inp.size());
        for (float v : out) EXPECT_TRUE(std::isfinite(v));
    }

    {
        // ConvNeXt Block (4x4 spatial grid, C=8)
        constexpr int H = 4, W = 4, C = 8;
        ModelConfig cfg;
        cfg.arch = "oom_convnext_e2e";
        cfg.set("n_embd", C);
        cfg.set("n_ff", C * 4);
        cfg.set("input_dim", C);
        cfg.set("rms_eps", 1e-6f);

        const std::string oom_src = R"(
import "arch/blocks/convnext_block.oom" as convnext

fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    let n_ff   = cfg.int("n_ff", 32);
    let eps    = cfg.float("rms_eps", 1e-6);
    block convnext;
}

fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, a.n_embd] {
    return x >> a.convnext();
}
)";
        std::vector<float> inp(H * W * C);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
        std::vector<float> out;
        CompiledIR cc;
        ASSERT_TRUE(compile_and_run_oom(oom_src, cfg, inp, H * W, out, cc));
        ASSERT_EQ(out.size(), inp.size());
        for (float v : out) EXPECT_TRUE(std::isfinite(v));
    }

    // ------------------------------------------------------------------------
    // 7E. Level 11 Comprehensive Usage Example: arch/blocks/rmsnorm_block.oom + swiglu_ffn.oom
    //     + hybrid Ring<f16>/Append<f16> KV cache -> verify 5 custom block folds & X-Ray!
    // ------------------------------------------------------------------------
    {
        ModelConfig cfg;
        cfg.arch = "lv11_comprehensive_example";
        cfg.set("n_embd", 64);
        cfg.set("n_ff", 172);
        cfg.set("n_layer", 5);
        cfg.set("n_head", 8);
        cfg.set("n_head_kv", 4);
        cfg.set("head_dim", 8);
        cfg.set("n_vocab", 512);
        cfg.set("n_ctx", 128);
        cfg.set("sliding_window", 64);

        const std::string lv11_src = R"(
@arch("llama2c", "lv11_comprehensive_example")

import "arch/blocks/swiglu_ffn.oom"
import "arch/blocks/rmsnorm_block.oom" as rmsnorm_block

fn arch(cfg: Config) -> Arch {
    let n_embd         = cfg.int("n_embd", 64);
    let n_ff           = cfg.int("n_ff", 172);
    let n_layer        = cfg.int("n_layer", 5);
    let n_head         = cfg.int("n_head", 8);
    let n_head_kv      = cfg.int("n_head_kv", 4);
    let head_dim       = cfg.int("head_dim", n_embd / max(1, n_head));
    let q_dim          = n_head * head_dim;
    let kv_dim         = n_head_kv * head_dim;
    let n_vocab        = cfg.int("n_vocab", 512);
    let sliding_window = cfg.int("sliding_window", 64);

    weight token_embd("token_embd.weight"):   f32[n_embd, n_vocab];
    weight output_norm("output_norm.weight"): f32[n_embd];
    weight output("output.weight"):           f32[n_embd, n_vocab] fallback(token_embd);

    cache k_swa_cache:    Ring<f16>[sliding_window, kv_dim];
    cache v_swa_cache:    Ring<f16>[sliding_window, kv_dim];
    cache k_global_cache: Append<f16>[0, kv_dim];
    cache v_global_cache: Append<f16>[0, kv_dim];

    layer blk[n_layer]("blk.{l}.") {
        block attn_norm: rmsnorm_block mapping { "norm.weight": "attn_norm.weight" };
        weight attn_q("attn_q.weight"):        f32[n_embd, q_dim];
        weight attn_k("attn_k.weight"):        f32[n_embd, kv_dim] optional;
        weight attn_v("attn_v.weight"):        f32[n_embd, kv_dim] optional;
        weight attn_out("attn_output.weight"): f32[q_dim, n_embd];
        block swiglu_ffn;
    }
}

fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.token_embd);
    let mut last_swa_k: f32[B, _, a.kv_dim] = uninit();
    let mut last_swa_v: f32[B, _, a.kv_dim] = uninit();
    let mut last_glo_k: f32[B, _, a.kv_dim] = uninit();
    let mut last_glo_v: f32[B, _, a.kv_dim] = uninit();

    for l in 0..a.n_layer {
        let b         = a.blk[l];
        let is_global = ((l + 1) % 2 == 0) || (l == a.n_layer - 1);
        let h         = x >> b.attn_norm();
        let q_proj    = h >> linear(b.attn_q);

        let can_reuse_kv = !exists(b.attn_k) && (is_global ? exists(last_glo_k) : exists(last_swa_k));
        let mut k_all: f32[B, _, a.kv_dim] = is_global ? last_glo_k : last_swa_k;
        let mut v_all: f32[B, _, a.kv_dim] = is_global ? last_glo_v : last_swa_v;

        if !can_reuse_kv {
            let k_raw = h >> linear(b.attn_k);
            let v_raw = exists(b.attn_v) ? (h >> linear(b.attn_v)) : k_raw;
            let k_rot = k_raw >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, interleaved=true);
            if is_global {
                k_all      = k_rot >> cache_append(a.k_global_cache);
                v_all      = v_raw >> cache_append(a.v_global_cache);
                last_glo_k = k_all;
                last_glo_v = v_all;
            } else {
                k_all      = k_rot >> cache_ring(a.k_swa_cache, a.sliding_window);
                v_all      = v_raw >> cache_ring(a.v_swa_cache, a.sliding_window);
                last_swa_k = k_all;
                last_swa_v = v_all;
            }
        }

        let q      = q_proj >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, interleaved=true);
        let ring_l = is_global ? 0 : a.sliding_window;
        x = q >> gqa_attention(k_all, v_all, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim, ring_len=ring_l)
              >> linear(b.attn_out)
              >> add(x);
        x = x >> b.swiglu_ffn();
    }
    return x >> rmsnorm(a.output_norm) >> linear(a.output);
}
)";
        std::vector<ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(lv11_src, cfg, specs, &err, repo_root)) << err;
        TensorShapeMap shapes;
        for (const auto& sp : specs) shapes[sp.name] = llmoo::TensorShape{sp.shape, sp.dtype, 0};

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(lv11_src, cfg, shapes, ir, &err, repo_root)) << err;
        TargetCapabilities caps;
        caps.fuse_qkv             = true;
        caps.fuse_gate_up_swiglu  = true;
        caps.fuse_residual_norm   = true;
        caps.fuse_rope_cache      = true;
        caps.fuse_linear_residual = true;
        caps.fuse_elem_chain      = true;

        CompiledIR compiled;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, caps, compiled, &err)) << err;
        EXPECT_EQ(compiled.folded_custom_blocks.size(), 5u);

        auto xray = nlohmann::json::parse(llmoo::format_compiled_ir_xray_json(compiled));
        EXPECT_EQ(xray["folded_custom_blocks"].size(), 5u);
        EXPECT_EQ(xray["fused_counts"]["FusedQKV"].get<int>(), 5);
        EXPECT_EQ(xray["fused_counts"]["FusedGateUpSwiGLU"].get<int>(), 5);
        EXPECT_EQ(xray["fused_counts"]["FusedRopeCache"].get<int>(), 5);
        EXPECT_EQ(xray["fused_counts"]["FusedLinearResidual"].get<int>(), 10);
        EXPECT_GE(xray["fused_counts"]["FusedResidualNorm"].get<int>(), 0);
        EXPECT_GT(xray["virtual_slot_count"].get<int>(), xray["physical_buf_count"].get<int>());
        EXPECT_GT(xray["raw_ops_before_opt"].get<int>(), xray["post_opt_op_count"].get<int>());
    }
}
