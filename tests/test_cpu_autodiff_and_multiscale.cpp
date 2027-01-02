#include "llmoo/backend/backend.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/pass.hpp"
#include "llmoo/model/model.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string source_root() {
#ifdef LLMOO_SOURCE_DIR
    return std::string(LLMOO_SOURCE_DIR);
#else
    return std::string(".");
#endif
}

std::vector<float> make_rand_vec(size_t n, uint64_t seed, float lo = -0.6f, float hi = 0.6f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

std::string write_temp_oom(const std::string& filename, const std::string& content) {
    fs::path p = fs::temp_directory_path() / ("llmoo_autodiff_test_" + filename);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs << content;
    ofs.close();
    return p.string();
}

llmoo::io::ParsedModel make_parsed_model_from_exports(
    const llmoo::ModelConfig&                      cfg,
    const std::vector<llmoo::io::ExportTensorF32>& tensors) {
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
        pm.tensors.push_back(std::move(rt));
    }
    return pm;
}

double eval_mse_loss_on_backend(llmoo::Backend&                                backend,
                                const llmoo::CompiledIR&                       compiled,
                                const llmoo::ModelConfig&                      cfg,
                                const std::vector<llmoo::io::ExportTensorF32>& tensors,
                                const std::vector<float>&                      inputs,
                                const std::vector<float>&                      targets,
                                int                                            batch_size) {
    auto pm = make_parsed_model_from_exports(cfg, tensors);
    llmoo::ModelConfig out_cfg;
    llmoo::VocabData out_vocab;
    llmoo::TensorShapeMap out_shapes;
    EXPECT_TRUE(backend.load_parsed_model(pm, out_cfg, out_vocab, out_shapes));
    std::vector<float> pred;
    EXPECT_TRUE(backend.forward_batch(compiled, inputs, batch_size, pred));
    EXPECT_EQ(pred.size(), targets.size());
    double sum_sq = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        const double d = static_cast<double>(pred[i]) - static_cast<double>(targets[i]);
        sum_sq += d * d;
    }
    return pred.empty() ? 0.0 : (sum_sq / static_cast<double>(pred.size()));
}

double eval_ce_tokens_loss_on_backend(llmoo::Backend&                                backend,
                                      const llmoo::CompiledIR&                       compiled,
                                      const llmoo::ModelConfig&                      cfg,
                                      const std::vector<llmoo::io::ExportTensorF32>& tensors,
                                      const std::vector<int32_t>&                    tokens,
                                      const std::vector<int32_t>&                    targets) {
    // Evaluate full sequence logits by running 1-step SGD with lr=0.0f (or CPU reference forward via train_step_tokens lr=0)
    auto pm = make_parsed_model_from_exports(cfg, tensors);
    llmoo::ModelConfig out_cfg;
    llmoo::VocabData out_vocab;
    llmoo::TensorShapeMap out_shapes;
    EXPECT_TRUE(backend.load_parsed_model(pm, out_cfg, out_vocab, out_shapes));
    EXPECT_TRUE(backend.init_caches(compiled));
    llmoo::TrainConfig tc;
    tc.optimizer    = llmoo::OptimizerType::SGD;
    tc.lr           = 0.0f;
    tc.weight_decay = 0.0f;
    llmoo::TrainMetrics m;
    EXPECT_TRUE(backend.train_step_tokens(compiled, tokens, targets, tc, m, 0.0f));
    return m.loss;
}

// Compute exact analytic gradients via 1-step SGD (weight_decay=0) and verify against
// central finite differences on BOTH CpuBackend and the default build backend!
void verify_oom_mse_gradients_both_backends(const std::string&        label,
                                            const std::string&        oom_src,
                                            const llmoo::ModelConfig& cfg,
                                            int                       batch_size,
                                            int                       in_dim,
                                            uint64_t                  seed,
                                            float                     fd_eps         = 1e-3f,
                                            float                     rel_tol        = 2e-2f,
                                            float                     abs_tol        = 2e-3f,
                                            int                       max_checks_per = 12,
                                            bool                      require_nonzero_first = true) {
    const std::string arch_dir = source_root() + "/arch";
    std::vector<llmoo::ParamSpec> params;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(oom_src, cfg, params, &err, arch_dir))
        << label << " extract_oom_param_specs failed: " << err;
    ASSERT_FALSE(params.empty()) << label << " has no trainable params";

    auto cpu_init = llmoo::create_cpu_backend();
    ASSERT_NE(cpu_init, nullptr);
    llmoo::TensorShapeMap shapes;
    ASSERT_TRUE(cpu_init->init_empty(cfg, params, seed, shapes)) << label;

    std::vector<llmoo::io::ExportTensorF32> base_weights;
    ASSERT_TRUE(cpu_init->export_weights_f32(base_weights)) << label;

    // Ensure non-zero initial weights for zero-initialized biases/gates so upstream/downstream grads are non-trivial
    {
        std::mt19937_64 rng(seed + 101);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        for (auto& t : base_weights) {
            bool all_zero = true;
            for (float v : t.data) {
                if (std::fabs(v) > 1e-9f) { all_zero = false; break; }
            }
            if (all_zero) {
                for (float& v : t.data) v = dist(rng);
            }
        }
    }

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(oom_src, cfg, shapes, ir, &err, arch_dir))
        << label << " compile_oom_to_ir failed: " << err;

    llmoo::CompiledIR comp_cpu;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, cpu_init->capabilities(), comp_cpu, &err))
        << label << " compile_ir(CPU) failed: " << err;

    const auto x_in = make_rand_vec(static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim), seed + 7, 0.15f, 0.85f);

    // Run CPU forward to get output size & generate random targets
    std::vector<float> base_out;
    {
        auto pm = make_parsed_model_from_exports(cfg, base_weights);
        llmoo::ModelConfig oc;
        llmoo::VocabData ov;
        llmoo::TensorShapeMap os;
        ASSERT_TRUE(cpu_init->load_parsed_model(pm, oc, ov, os));
        ASSERT_TRUE(cpu_init->forward_batch(comp_cpu, x_in, batch_size, base_out)) << label;
        ASSERT_FALSE(base_out.empty()) << label;
        for (float v : base_out) ASSERT_TRUE(std::isfinite(v)) << label << " non-finite forward";
    }
    const auto targets = make_rand_vec(base_out.size(), seed + 13, -0.5f, 0.5f);

    auto run_analytic_grads = [&](llmoo::Backend&           backend,
                                  const llmoo::CompiledIR&  comp,
                                  std::map<std::string, std::vector<float>>& out_grads,
                                  std::vector<float>&       out_fwd) {
        auto pm = make_parsed_model_from_exports(cfg, base_weights);
        llmoo::ModelConfig oc;
        llmoo::VocabData ov;
        llmoo::TensorShapeMap os;
        ASSERT_TRUE(backend.load_parsed_model(pm, oc, ov, os)) << label << " [" << backend.name() << "]";
        ASSERT_TRUE(backend.init_caches(comp)) << label << " [" << backend.name() << "]";
        ASSERT_TRUE(backend.forward_batch(comp, x_in, batch_size, out_fwd)) << label << " [" << backend.name() << "]";

        constexpr float kStepLr = 0.05f;
        llmoo::TrainConfig tc;
        tc.optimizer    = llmoo::OptimizerType::SGD;
        tc.lr           = kStepLr;
        tc.weight_decay = 0.0f;
        llmoo::TrainMetrics metrics;
        ASSERT_TRUE(backend.train_step_mse(comp, x_in, targets, batch_size, tc, metrics, 0.0f))
            << label << " train_step_mse failed on [" << backend.name() << "]";
        ASSERT_TRUE(std::isfinite(metrics.loss)) << label << " [" << backend.name() << "]";

        std::vector<llmoo::io::ExportTensorF32> after_weights;
        ASSERT_TRUE(backend.export_weights_f32(after_weights)) << label << " [" << backend.name() << "]";
        ASSERT_EQ(after_weights.size(), base_weights.size());
        for (size_t ti = 0; ti < base_weights.size(); ++ti) {
            std::vector<float> g(base_weights[ti].data.size(), 0.0f);
            for (size_t k = 0; k < g.size(); ++k) {
                g[k] = (base_weights[ti].data[k] - after_weights[ti].data[k]) / kStepLr;
                ASSERT_TRUE(std::isfinite(g[k])) << label << " non-finite grad on " << base_weights[ti].name;
            }
            out_grads[base_weights[ti].name] = std::move(g);
        }
    };

    std::map<std::string, std::vector<float>> cpu_grads, def_grads;
    std::vector<float> cpu_fwd, def_fwd;

    auto cpu_be = llmoo::create_cpu_backend();
    run_analytic_grads(*cpu_be, comp_cpu, cpu_grads, cpu_fwd);

    auto def_be = llmoo::create_backend();
    if (!def_be || !def_be->capabilities().supports_op(llmoo::OpType::REPEAT) ||
        !def_be->capabilities().supports_op(llmoo::OpType::SOFTPLUS) ||
        !def_be->capabilities().supports_op(llmoo::OpType::GROUP_NORM)) {
        def_be = llmoo::create_cpu_backend();
    }
    ASSERT_NE(def_be, nullptr);
    llmoo::CompiledIR comp_def;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, def_be->capabilities(), comp_def, &err))
        << label << " compile_ir(default) failed: " << err;
    run_analytic_grads(*def_be, comp_def, def_grads, def_fwd);

    // Forward parity between CPU and default backend
    ASSERT_EQ(cpu_fwd.size(), def_fwd.size());
    for (size_t k = 0; k < cpu_fwd.size(); ++k) {
        EXPECT_NEAR(cpu_fwd[k], def_fwd[k], 5e-3f) << label << " forward parity mismatch at " << k;
    }

    // Central finite-difference verification on sampled indices of EVERY trainable parameter
    auto fd_be = llmoo::create_cpu_backend();
    double max_err_cpu = 0.0, max_err_def = 0.0;
    double first_param_norm = 0.0;

    for (size_t ti = 0; ti < base_weights.size(); ++ti) {
        const auto& wname = base_weights[ti].name;
        const auto& cg    = cpu_grads.at(wname);
        const auto& dg    = def_grads.at(wname);
        ASSERT_EQ(cg.size(), dg.size());

        // Check CPU vs default backend analytic gradient agreement across ALL elements
        for (size_t k = 0; k < cg.size(); ++k) {
            const float diff = std::fabs(cg[k] - dg[k]);
            const float tol  = abs_tol + rel_tol * std::max(std::fabs(cg[k]), std::fabs(dg[k]));
            EXPECT_LE(diff, tol)
                << label << " CPU vs " << def_be->name() << " grad mismatch on " << wname
                << "[" << k << "]: cpu=" << cg[k] << " def=" << dg[k];
            if (ti == 0) first_param_norm += static_cast<double>(cg[k]) * cg[k];
        }

        // Sample elements across the tensor for central finite differences
        const size_t n = base_weights[ti].data.size();
        const size_t step = std::max<size_t>(1, n / static_cast<size_t>(std::max(1, max_checks_per)));
        for (size_t k = 0; k < n; k += step) {
            auto w_plus  = base_weights;
            auto w_minus = base_weights;
            w_plus[ti].data[k]  += fd_eps;
            w_minus[ti].data[k] -= fd_eps;

            const double lp = eval_mse_loss_on_backend(*fd_be, comp_cpu, cfg, w_plus,  x_in, targets, batch_size);
            const double lm = eval_mse_loss_on_backend(*fd_be, comp_cpu, cfg, w_minus, x_in, targets, batch_size);
            const double fd = (lp - lm) / (2.0 * static_cast<double>(fd_eps));

            const double ec = std::fabs(static_cast<double>(cg[k]) - fd);
            const double ed = std::fabs(static_cast<double>(dg[k]) - fd);
            max_err_cpu = std::max(max_err_cpu, ec);
            max_err_def = std::max(max_err_def, ed);

            const double tol = static_cast<double>(abs_tol) +
                               static_cast<double>(rel_tol) * std::max(std::fabs(fd), static_cast<double>(std::fabs(cg[k])));
            EXPECT_LE(ec, tol)
                << label << " CPU FD mismatch on " << wname << "[" << k << "]: analytic=" << cg[k] << " fd=" << fd;
            EXPECT_LE(ed, tol)
                << label << " " << def_be->name() << " FD mismatch on " << wname << "[" << k << "]: analytic=" << dg[k] << " fd=" << fd;
        }
    }

    if (require_nonzero_first) {
        EXPECT_GT(std::sqrt(first_param_norm), 1e-6) << label << " first parameter received zero gradient!";
    }
    std::printf("[FD %s] CPU max_err=%.3e | %s max_err=%.3e\n",
                label.c_str(), max_err_cpu, def_be->name(), max_err_def);
}

} // namespace

// ============================================================================
// Test 1: Exact `mnist_multiscale` Static Shape Propagation (784 -> 1029) & Training
// ============================================================================
TEST(CpuAutodiffAndMultiscaleTest, Test1MnistMultiscaleShapePropagationAndTraining) {
    // Notice: NO cfg.int("in_dim", 784)! Feature dim comes purely from `x: f32[B, 784]`!
    const std::string mnist_multiscale_oom = R"oom(
@arch("mnist_multiscale")

fn arch(cfg: Config) -> Arch {
    let hidden = cfg.int("hidden", 64);

    weight norm_w("norm.weight"): f32[1029]        init(ones);
    weight fc1("fc1.weight"):     f32[1029, hidden] init(he_normal);
    weight fc1_b("fc1.bias"):     f32[hidden]      init(zeros);
    weight fc2("fc2.weight"):     f32[hidden, 10]  init(xavier_uniform);
    weight fc2_b("fc2.bias"):     f32[10]          init(zeros);
}

fn forward(a: Arch, x: f32[B, 784]) -> f32[B, 10] {
    let img28 = x >> reshape(1);
    let p14   = img28 >> avg_pool2d(kernel=2, stride=2, in_h=28, in_w=28);
    let img14 = p14 >> reshape(196);
    let p7    = p14 >> avg_pool2d(kernel=2, stride=2, in_h=14, in_w=14);
    let img7  = p7 >> reshape(49);
    let feat  = x >> concat(img14, axis=-1) >> concat(img7, axis=-1);
    return feat >> rmsnorm(a.norm_w) >> relu() >> linear(a.fc1, a.fc1_b) >> relu() >> linear(a.fc2, a.fc2_b);
}
)oom";

    llmoo::ModelConfig cfg;
    cfg.arch = "mnist_multiscale";
    cfg.set("hidden", 64);

    // 1a. Verify compile_oom_to_ir & compile_ir resolve in_dim == 784, concat == 1029, 0 errors
    std::vector<llmoo::ParamSpec> params;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(mnist_multiscale_oom, cfg, params, &err)) << err;
    auto cpu_be = llmoo::create_cpu_backend();
    llmoo::TensorShapeMap shapes;
    ASSERT_TRUE(cpu_be->init_empty(cfg, params, 42, shapes));

    llmoo::ModelIR ir;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(mnist_multiscale_oom, cfg, shapes, ir, &err)) << err;
    EXPECT_EQ(ir.input_feature_dim, 784);
    EXPECT_EQ(ir.output_feature_dim, 10);

    llmoo::CompiledIR comp;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, cpu_be->capabilities(), comp, &err)) << err;
    ASSERT_TRUE(comp.slot_feature_dims.count("inputs"));
    EXPECT_EQ(comp.slot_feature_dims.at("inputs"), 784);

    bool found_concat_1029 = false;
    for (size_t i = 0; i < comp.ir.ops.size(); ++i) {
        if (comp.ir.ops[i].op == llmoo::OpType::CONCAT && comp.op_shapes[i].out_dim == 1029) {
            found_concat_1029 = true;
        }
    }
    EXPECT_TRUE(found_concat_1029) << "Expected second CONCAT op to have out_dim == 1029";

    // Also verify arithmetic dim (`28 * 28`) and arch-field dim (`a.in_dim`) propagation
    {
        const std::string expr_oom = R"oom(
fn arch(cfg: Config) -> Arch {
    let in_dim = 28 * 28;
    weight fc("fc.weight"): f32[in_dim, 10] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, 28 * 28]) -> f32[B, 10] {
    return x >> linear(a.fc);
}
)oom";
        llmoo::ModelConfig ec;
        std::vector<llmoo::ParamSpec> ep;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(expr_oom, ec, ep, &err)) << err;
        llmoo::TensorShapeMap es;
        ASSERT_TRUE(cpu_be->init_empty(ec, ep, 7, es));
        llmoo::ModelIR eir;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(expr_oom, ec, es, eir, &err)) << err;
        EXPECT_EQ(eir.input_feature_dim, 784);
        EXPECT_EQ(eir.output_feature_dim, 10);
    }

    // 1b. End-to-end Model::init_empty + 10 train_step on BOTH CpuBackend AND default backend
    const std::string oom_path = write_temp_oom("mnist_multiscale.oom", mnist_multiscale_oom);
    constexpr int B = 8;
    const auto batch_x = make_rand_vec(static_cast<size_t>(B * 784), 2026, 0.0f, 1.0f);
    std::vector<int32_t> batch_y = {0, 1, 2, 3, 4, 5, 6, 7};

    auto test_model_training = [&](llmoo::Model& model, const char* tag) {
        ASSERT_TRUE(model.init_empty(cfg, 42, oom_path))
            << tag << " init_empty failed: " << model.last_error();
        EXPECT_TRUE(model.last_error().empty());
        ASSERT_TRUE(model.compiled_ir().slot_feature_dims.count("inputs"));
        EXPECT_EQ(model.compiled_ir().slot_feature_dims.at("inputs"), 784);

        llmoo::TrainConfig tc;
        tc.optimizer    = llmoo::OptimizerType::AdamW;
        tc.lr           = 0.01f;
        tc.weight_decay = 0.0f;

        double first_loss = 0.0, last_loss = 0.0;
        for (int step = 0; step < 20; ++step) {
            llmoo::TrainMetrics m;
            ASSERT_TRUE(model.train_step(batch_x, batch_y, B, tc, m))
                << tag << " train_step #" << step << " failed: " << model.last_error();
            ASSERT_TRUE(std::isfinite(m.loss));
            if (step == 0) first_loss = m.loss;
            last_loss = m.loss;
        }
        EXPECT_LT(last_loss, first_loss * 0.5)
            << tag << " loss did not decrease cleanly: first=" << first_loss << " last=" << last_loss;
        std::printf("[Test1 mnist_multiscale %s (%s)] loss: %.4f -> %.4f\n",
                    tag, model.backend_name(), first_loss, last_loss);
    };

    {
        llmoo::Model cpu_model(llmoo::create_cpu_backend());
        EXPECT_STREQ(cpu_model.backend_name(), "CPU");
        EXPECT_FALSE(cpu_model.is_remote_proxied());
        test_model_training(cpu_model, "ExplicitCPU");
    }
    {
        auto def_be = llmoo::create_backend();
        if (def_be && def_be->capabilities().supports_op(llmoo::OpType::REPEAT) &&
            def_be->capabilities().supports_op(llmoo::OpType::CONV2D)) {
            llmoo::Model def_model(std::move(def_be));
            test_model_training(def_model, "DefaultBackend");
        }
    }
    {
        // Verify set_backend + last_error on invalid path
        llmoo::Model m;
        m.set_backend(llmoo::create_cpu_backend());
        EXPECT_STREQ(m.backend_name(), "CPU");
        EXPECT_FALSE(m.init_empty(cfg, 42, "/nonexistent/path/to/broken.oom"));
        EXPECT_FALSE(m.last_error().empty());
    }
}

// ============================================================================
// Test 2: Multiscale MNIST with Trainable `conv2d` UPSTREAM of `avg_pool2d` + `concat`
// ============================================================================
TEST(CpuAutodiffAndMultiscaleTest, Test2UpstreamConv2DThroughAvgPool2DAndConcat) {
    // Small 8x8 image (64 pixels) so FD across conv2d weights runs fast while exercising full multi-scale DAG!
    const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let c_mid = cfg.int("c_mid", 2);

    weight conv_w("conv.weight"): f32[1, 3, 3, c_mid] init(he_normal);
    weight conv_b("conv.bias"):   f32[c_mid]          init(zeros);
    weight fc_w("fc.weight"):     f32[168, 4]         init(xavier_uniform);
    weight fc_b("fc.bias"):       f32[4]              init(zeros);
}

fn forward(a: Arch, x: f32[B, 64]) -> f32[B, 4] {
    // 8x8 -> conv2d(1->2, k=3, pad=1) -> [B*64, 2]
    let f8  = x >> reshape(1) >> conv2d(a.conv_w, a.conv_b, stride=1, padding=1, in_h=8, in_w=8, kernel_h=3, kernel_w=3) >> silu();
    let v8  = f8 >> reshape(128);
    // 8x8 -> avg_pool2d(2,2) -> 4x4 -> [B*16, 2] -> reshape(32)
    let f4  = f8 >> avg_pool2d(kernel=2, stride=2, in_h=8, in_w=8);
    let v4  = f4 >> reshape(32);
    // 4x4 -> avg_pool2d(2,2) -> 2x2 -> [B*4, 2] -> reshape(8)
    let f2  = f4 >> avg_pool2d(kernel=2, stride=2, in_h=4, in_w=4);
    let v2  = f2 >> reshape(8);
    // Multi-scale concat: 128 + 32 + 8 = 168 (fans out from f8 and f4!)
    let cat = v8 >> concat(v4, axis=-1) >> concat(v2, axis=-1);
    return cat >> linear(a.fc_w, a.fc_b);
}
)oom";

    llmoo::ModelConfig cfg;
    cfg.arch = "multiscale_conv2d";
    cfg.set("c_mid", 2);

    // Batch size B=2 verifies multi-batch N>1 spatial conv2d + avg_pool2d + concat backward!
    verify_oom_mse_gradients_both_backends("Test2_UpstreamConv2D_MultiScale",
                                           oom_src, cfg, /*batch_size=*/2, /*in_dim=*/64,
                                           /*seed=*/303, /*fd_eps=*/1e-3f, /*rel_tol=*/2e-2f,
                                           /*abs_tol=*/2e-3f, /*max_checks_per=*/18,
                                           /*require_nonzero_first=*/true);
}

// ============================================================================
// Test 3a: Central Finite-Difference Verification Across Foundational Ops
// ============================================================================
TEST(CpuAutodiffAndMultiscaleTest, Test3aFoundationalOperatorsFiniteDifferences) {
    // 1. Unary & Binary Broadcast Ops: EW_SUB, EW_DIV, SQR, RSQRT, EXP, LOG, TANH, SOFTPLUS,
    //    SQRT, ABS, NEG, COS, SIN, CLAMP, ADD_SCALAR, SCALE(weight), REDUCE_MEAN, REDUCE_SUM, L2_NORM
    {
        const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 6);
    weight w1("w1.weight"): f32[d, d] init(xavier_uniform);
    weight sc("sc.weight"): f32[1]    init(ones);
    weight g("g.weight"):   f32[d]    init(ones);
    weight b("b.weight"):   f32[d]    init(zeros);
    weight w2("w2.weight"): f32[d, 4] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, 4] {
    let h0 = x >> linear(a.w1) >> scale(a.sc);
    // Positive branch exercising EXP, LOG, SQRT, RSQRT, SQR, SOFTPLUS, EW_DIV
    let pos = (h0 >> softplus() >> add_scalar(0.5));
    let u1  = (pos >> sqr() >> add_scalar(0.25) >> rsqrt()) + (pos >> sqrt()) + (pos >> log()) + ((h0 * 0.25) >> exp());
    let u2  = (h0 >> tanh()) + (h0 >> cos()) + (h0 >> sin()) + (h0 >> neg()) + (h0 >> clamp(-0.8, 0.8));
    let mu  = u1 >> reduce_mean(axis=-1, keepdim=true);
    let sm  = (pos >> reduce_sum(axis=-1, keepdim=true)) + 1.0;
    let c   = (u1 >> sub(mu)) >> div(sm);
    let n   = (c + u2) >> l2_norm(eps=1e-4);
    return (n * a.g + a.b) >> linear(a.w2);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("d", 6);
        verify_oom_mse_gradients_both_backends("Ops_UnaryBinaryReduceL2", oom_src, cfg, 3, 6, 401);
    }

    // 2. SOFTMAX, MATMUL (transpose_b=true & false), SLICE, CONCAT(axis=-1 & axis=0), REPEAT, MEAN_POOL
    {
        const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 8);
    weight wq("wq.weight"): f32[d, 4] init(xavier_uniform);
    weight wk("wk.weight"): f32[d, 4] init(xavier_uniform);
    weight wv("wv.weight"): f32[d, 4] init(xavier_uniform);
    weight wo("wo.weight"): f32[12, 4] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[4] {
    let q = x >> linear(a.wq);
    let k = x >> linear(a.wk);
    let v = x >> linear(a.wv);
    let scores = (q >> matmul(k, transpose_b=true)) * 0.5;
    let probs  = scores >> softmax(axis=-1);
    let attn   = probs >> matmul(v);
    let rep    = attn >> repeat(2, axis=-1);
    let sl     = rep >> slice(2, 4);
    let cat_c  = attn >> concat(rep, axis=-1);
    let cat_r  = cat_c >> concat(cat_c, axis=0);
    let pooled = cat_r >> mean_pool();
    let sl_p   = sl >> mean_pool();
    return (pooled >> linear(a.wo)) + sl_p;
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("d", 8);
        verify_oom_mse_gradients_both_backends("Ops_SoftmaxMatmulSliceConcatRepeatMeanPool", oom_src, cfg, 3, 8, 402);
    }

    // 3. SPATIAL_2D (max_pool2d + upsample2d + avg_pool2d), CONV1D, GROUP_NORM, RMS_NORM (add_one=true), LAYER_NORM
    {
        const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let c = cfg.int("c", 4);
    weight c1_w("c1.weight"): f32[c, 3, c] init(he_normal);
    weight c1_b("c1.bias"):   f32[c]       init(zeros);
    weight gn_w("gn.weight"): f32[c]       init(ones);
    weight gn_b("gn.bias"):   f32[c]       init(zeros);
    weight rn_w("rn.weight"): f32[c]       init(zeros);
    weight ln_w("ln.weight"): f32[c]       init(ones);
    weight ln_b("ln.bias"):   f32[c]       init(zeros);
    weight wo("wo.weight"):   f32[c, 2]    init(xavier_uniform);
}
fn forward(a: Arch, x: f32[L, a.c]) -> f32[L, 2] {
    let h0 = x >> conv1d(a.c1_w, a.c1_b, stride=1, padding=1)
               >> groupnorm(a.gn_w, a.gn_b, groups=2, eps=1e-4)
               >> rmsnorm(a.rn_w, add_one=true, eps=1e-4)
               >> layernorm(a.ln_w, a.ln_b, eps=1e-4);
    let mp = h0 >> max_pool2d(kernel=2, stride=2, in_h=4, in_w=4);
    let up = mp >> upsample2d(scale=2, in_h=2, in_w=2);
    return (h0 + up) >> linear(a.wo);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("c", 4);
        // L = 16 = 4 * 4 spatial tokens (N=1, H=4, W=4, C=4)
        verify_oom_mse_gradients_both_backends("Ops_Conv1dGroupNormRmsLnMaxPoolUpsample", oom_src, cfg, 16, 4, 403);
    }

    // 4. Causal LM Tokens (EMBEDDING + RMS_NORM + ROPE_NEOX + CACHE_APPEND + GQA_ATTENTION + SWIGLU + LINEAR)
    {
        const std::string lm_oom = R"oom(
fn arch(cfg: Config) -> Arch {
    let n_embd    = cfg.int("n_embd", 8);
    let n_ff      = cfg.int("n_ff", 12);
    let n_head    = cfg.int("n_head", 2);
    let n_head_kv = cfg.int("n_head_kv", 1);
    let head_dim  = cfg.int("head_dim", 4);
    let kv_dim    = n_head_kv * head_dim;
    let n_vocab   = cfg.int("n_vocab", 10);

    weight emb("token_embd.weight"): f32[n_embd, n_vocab] init(normal);
    weight an("attn_norm.weight"):   f32[n_embd]          init(ones);
    weight wq("wq.weight"):          f32[n_embd, n_embd]  init(xavier_uniform);
    weight wk("wk.weight"):          f32[n_embd, kv_dim]  init(xavier_uniform);
    weight wv("wv.weight"):          f32[n_embd, kv_dim]  init(xavier_uniform);
    weight wo("wo.weight"):          f32[n_embd, n_embd]  init(xavier_uniform);
    weight fn_("ffn_norm.weight"):   f32[n_embd]          init(ones);
    weight wg("wg.weight"):          f32[n_embd, n_ff]    init(he_normal);
    weight wu("wu.weight"):          f32[n_embd, n_ff]    init(he_normal);
    weight wd("wd.weight"):          f32[n_ff, n_embd]    init(xavier_uniform);
    weight on("out_norm.weight"):    f32[n_embd]          init(ones);
    weight out("output.weight"):     f32[n_embd, n_vocab] init(xavier_uniform);

    cache kc: Append<f32>[16, kv_dim];
    cache vc: Append<f32>[16, kv_dim];
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    let mut x = tokens >> embedding(a.emb);
    let h = x >> rmsnorm(a.an);
    let q = h >> linear(a.wq) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, interleaved=true);
    let k = h >> linear(a.wk) >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, interleaved=true) >> cache_append(a.kc);
    let v = h >> linear(a.wv) >> cache_append(a.vc);
    x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim) >> linear(a.wo) >> add(x);
    let fh = x >> rmsnorm(a.fn_);
    let gate = fh >> linear(a.wg);
    let up   = fh >> linear(a.wu);
    x = up >> swiglu(gate) >> linear(a.wd) >> add(x);
    return x >> rmsnorm(a.on) >> linear(a.out);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        cfg.set("n_ff", 12);
        cfg.set("n_head", 2);
        cfg.set("n_head_kv", 1);
        cfg.set("head_dim", 4);
        cfg.set("n_vocab", 10);
        cfg.set("n_ctx", 16);

        std::vector<llmoo::ParamSpec> params;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(lm_oom, cfg, params, &err)) << err;
        auto cpu_be = llmoo::create_cpu_backend();
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(cpu_be->init_empty(cfg, params, 505, shapes));
        std::vector<llmoo::io::ExportTensorF32> base_w;
        ASSERT_TRUE(cpu_be->export_weights_f32(base_w));

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(lm_oom, cfg, shapes, ir, &err)) << err;
        llmoo::CompiledIR comp_cpu, comp_def;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, cpu_be->capabilities(), comp_cpu, &err)) << err;
        auto def_be = llmoo::create_backend();
        if (!def_be || !def_be->capabilities().supports_op(llmoo::OpType::REPEAT)) {
            def_be = llmoo::create_cpu_backend();
        }
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, def_be->capabilities(), comp_def, &err)) << err;

        const std::vector<int32_t> tokens  = {1, 3, 2, 5, 4};
        const std::vector<int32_t> targets = {3, 2, 5, 4, 7};

        auto get_tok_grads = [&](llmoo::Backend& be, const llmoo::CompiledIR& comp,
                                 std::map<std::string, std::vector<float>>& out_g) {
            auto pm = make_parsed_model_from_exports(cfg, base_w);
            llmoo::ModelConfig oc;
            llmoo::VocabData ov;
            llmoo::TensorShapeMap os;
            ASSERT_TRUE(be.load_parsed_model(pm, oc, ov, os));
            ASSERT_TRUE(be.init_caches(comp));
            constexpr float kLr = 0.05f;
            llmoo::TrainConfig tc;
            tc.optimizer    = llmoo::OptimizerType::SGD;
            tc.lr           = kLr;
            tc.weight_decay = 0.0f;
            llmoo::TrainMetrics m;
            ASSERT_TRUE(be.train_step_tokens(comp, tokens, targets, tc, m, 0.0f));
            std::vector<llmoo::io::ExportTensorF32> after_w;
            ASSERT_TRUE(be.export_weights_f32(after_w));
            for (size_t i = 0; i < base_w.size(); ++i) {
                std::vector<float> g(base_w[i].data.size());
                for (size_t k = 0; k < g.size(); ++k) g[k] = (base_w[i].data[k] - after_w[i].data[k]) / kLr;
                out_g[base_w[i].name] = std::move(g);
            }
        };

        std::map<std::string, std::vector<float>> cg, dg;
        get_tok_grads(*cpu_be, comp_cpu, cg);
        get_tok_grads(*def_be, comp_def, dg);

        auto fd_be = llmoo::create_cpu_backend();
        constexpr float kEps = 1e-3f;
        for (size_t ti = 0; ti < base_w.size(); ++ti) {
            const auto& wname = base_w[ti].name;
            const auto& cvec  = cg.at(wname);
            const auto& dvec  = dg.at(wname);
            for (size_t k = 0; k < cvec.size(); ++k) {
                EXPECT_NEAR(cvec[k], dvec[k], 2e-3f + 2e-2f * std::max(std::fabs(cvec[k]), std::fabs(dvec[k])))
                    << "CausalLM CPU vs " << def_be->name() << " mismatch on " << wname << "[" << k << "]";
            }
            const size_t step = std::max<size_t>(1, base_w[ti].data.size() / 6);
            for (size_t k = 0; k < base_w[ti].data.size(); k += step) {
                auto wp = base_w, wm = base_w;
                wp[ti].data[k] += kEps;
                wm[ti].data[k] -= kEps;
                const double lp = eval_ce_tokens_loss_on_backend(*fd_be, comp_cpu, cfg, wp, tokens, targets);
                const double lm = eval_ce_tokens_loss_on_backend(*fd_be, comp_cpu, cfg, wm, tokens, targets);
                const double fd = (lp - lm) / (2.0 * kEps);
                const double tol = 2e-3 + 2e-2 * std::fabs(fd);
                EXPECT_NEAR(cvec[k], fd, tol) << "CausalLM CPU FD mismatch on " << wname << "[" << k << "]";
                EXPECT_NEAR(dvec[k], fd, tol) << "CausalLM " << def_be->name() << " FD mismatch on " << wname << "[" << k << "]";
            }
        }
    }
    // 5. GEGLU, LOGIT_SOFTCAP, ABS, TRANSPOSE, ROPE_2D, BIDIR_ATTENTION, SLICE_QKV + frozen_weights & max_grad_norm
    {
        const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 8);
    weight wqkv("wqkv.weight"): f32[d, 3 * d] init(xavier_uniform);
    weight wg("wg.weight"):     f32[d, d]     init(he_normal);
    weight wu("wu.weight"):     f32[d, d]     init(he_normal);
    weight wo("wo.weight"):     f32[d, 4]     init(xavier_uniform);
}
fn forward(a: Arch, x: f32[L, a.d]) -> f32[L, 4] {
    let (q, k, v) = x >> linear(a.wqkv) >> slice_qkv();
    let qr = q >> rope_2d(n_head=1, head_dim=a.d, in_h=2, in_w=2);
    let kr = k >> rope_2d(n_head=1, head_dim=a.d, in_h=2, in_w=2);
    let att = qr >> bidir_attention(kr, v, n_head=1, head_dim=a.d);
    let g = att >> linear(a.wg);
    let u = att >> linear(a.wu);
    let h = (u >> geglu(g) >> scale(0.1) >> tanh() >> scale(10.0)) + ((att >> add_scalar(1.35)) >> abs());
    return h >> linear(a.wo);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("d", 8);
        cfg.set("n_head", 1);
        cfg.set("head_dim", 8);
        verify_oom_mse_gradients_both_backends("Ops_SliceQkvRope2dBidirGegluSoftcapAbs", oom_src, cfg, 4, 8, 404);
    }

    // 6. Verify frozen_weights & max_grad_norm clipping parity on CpuBackend & default backend
    {
        const std::string oom_src = R"oom(
fn arch(cfg: Config) -> Arch {
    weight w1("w1.weight"): f32[4, 4] init(xavier_uniform);
    weight w2("w2.weight"): f32[4, 2] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, 4]) -> f32[B, 2] {
    return x >> linear(a.w1) >> relu() >> linear(a.w2);
}
)oom";
        llmoo::ModelConfig cfg;
        std::vector<llmoo::ParamSpec> params;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(oom_src, cfg, params, &err)) << err;
        auto cpu_be = llmoo::create_cpu_backend();
        auto def_be = llmoo::create_backend();
        if (!def_be || !def_be->capabilities().supports_op(llmoo::OpType::REPEAT)) {
            def_be = llmoo::create_cpu_backend();
        }
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(cpu_be->init_empty(cfg, params, 707, shapes));
        std::vector<llmoo::io::ExportTensorF32> base_w;
        ASSERT_TRUE(cpu_be->export_weights_f32(base_w));

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(oom_src, cfg, shapes, ir, &err)) << err;
        llmoo::CompiledIR cc, cd;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, cpu_be->capabilities(), cc, &err)) << err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, def_be->capabilities(), cd, &err)) << err;

        const auto x_in = make_rand_vec(8, 11, 0.5f, 1.5f);
        const auto tgt  = make_rand_vec(4, 12, 10.0f, 12.0f); // large error to trigger grad clipping

        auto run_clipped = [&](llmoo::Backend& be, const llmoo::CompiledIR& comp,
                               std::vector<llmoo::io::ExportTensorF32>& after_w) {
            auto pm = make_parsed_model_from_exports(cfg, base_w);
            llmoo::ModelConfig oc;
            llmoo::VocabData ov;
            llmoo::TensorShapeMap os;
            ASSERT_TRUE(be.load_parsed_model(pm, oc, ov, os));
            llmoo::TrainConfig tc;
            tc.optimizer               = llmoo::OptimizerType::SGD;
            tc.lr                      = 0.1f;
            tc.weight_decay            = 0.0f;
            tc.frozen_weights.patterns = {"^w1\\.weight$"};
            llmoo::TrainMetrics m;
            ASSERT_TRUE(be.train_step_mse(comp, x_in, tgt, 2, tc, m, /*max_grad_norm=*/0.25f));
            ASSERT_TRUE(be.export_weights_f32(after_w));
        };

        std::vector<llmoo::io::ExportTensorF32> aw_cpu, aw_def;
        run_clipped(*cpu_be, cc, aw_cpu);
        run_clipped(*def_be, cd, aw_def);
        for (size_t i = 0; i < base_w.size(); ++i) {
            if (base_w[i].name == "w1.weight") {
                // Frozen weight MUST remain bit-exact unchanged!
                EXPECT_EQ(aw_cpu[i].data, base_w[i].data);
                EXPECT_EQ(aw_def[i].data, base_w[i].data);
            } else {
                double sq_diff_cpu = 0.0;
                for (size_t k = 0; k < base_w[i].data.size(); ++k) {
                    const double d = (base_w[i].data[k] - aw_cpu[i].data[k]) / 0.1;
                    sq_diff_cpu += d * d;
                    EXPECT_NEAR(aw_cpu[i].data[k], aw_def[i].data[k], 1e-4f);
                }
                // Clipped effective gradient norm must be <= 0.25 (+ tiny float slack)
                EXPECT_LE(std::sqrt(sq_diff_cpu), 0.255);
                EXPECT_GT(std::sqrt(sq_diff_cpu), 0.20);
            }
        }
    }
}

// ============================================================================
// Test 3b: Central Finite-Difference Verification Across ALL 8 `arch/blocks/*.oom`
// ============================================================================
TEST(CpuAutodiffAndMultiscaleTest, Test3bAllEightArchBlocksFiniteDifferences) {
    // 1. swiglu_ffn.oom
    {
        const std::string oom = R"oom(
import "blocks/swiglu_ffn.oom" as ffn
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    let n_ff   = cfg.int("n_ff", 12);
    block ffn;
    weight head("head.weight"): f32[n_embd, 4] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, 4] {
    return x >> a.ffn() >> linear(a.head);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        cfg.set("n_ff", 12);
        verify_oom_mse_gradients_both_backends("Block1_swiglu_ffn", oom, cfg, 3, 8, 601);
    }

    // 2. rmsnorm_block.oom
    {
        const std::string oom = R"oom(
import "blocks/rmsnorm_block.oom" as rms
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    block rms;
    weight w1("w1.weight"): f32[n_embd, n_embd] init(xavier_uniform);
    weight w2("w2.weight"): f32[n_embd, 4]      init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, 4] {
    return x >> linear(a.w1) >> a.rms() >> linear(a.w2);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        verify_oom_mse_gradients_both_backends("Block2_rmsnorm_block", oom, cfg, 3, 8, 602);
    }

    // 3. layernorm_block.oom
    {
        const std::string oom = R"oom(
import "blocks/layernorm_block.oom" as ln
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    block ln;
    weight w1("w1.weight"): f32[n_embd, n_embd] init(xavier_uniform);
    weight w2("w2.weight"): f32[n_embd, 4]      init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, 4] {
    return x >> linear(a.w1) >> a.ln() >> linear(a.w2);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        verify_oom_mse_gradients_both_backends("Block3_layernorm_block", oom, cfg, 3, 8, 603);
    }

    // 4. swiglu_act.oom
    {
        const std::string oom = R"oom(
import "blocks/swiglu_act.oom" as swi
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    let n_ff   = cfg.int("n_ff", 10);
    weight wg("wg.weight"): f32[n_embd, n_ff] init(he_normal);
    weight wu("wu.weight"): f32[n_embd, n_ff] init(he_normal);
    weight wd("wd.weight"): f32[n_ff, 4]      init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, 4] {
    let gate = x >> linear(a.wg);
    let up   = x >> linear(a.wu);
    return up >> swi(gate) >> linear(a.wd);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        cfg.set("n_ff", 10);
        verify_oom_mse_gradients_both_backends("Block4_swiglu_act", oom, cfg, 3, 8, 604);
    }

    // 5. dyt_norm.oom (exercises learned [1] alpha, [C] gamma, [C] beta!)
    {
        const std::string oom = R"oom(
import "blocks/dyt_norm.oom" as dyt
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    block dyt;
    weight w1("w1.weight"): f32[n_embd, n_embd] init(xavier_uniform);
    weight w2("w2.weight"): f32[n_embd, 4]      init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, 4] {
    return x >> linear(a.w1) >> a.dyt() >> linear(a.w2);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        verify_oom_mse_gradients_both_backends("Block5_dyt_norm", oom, cfg, 3, 8, 605);
    }

    // 6. adaln_zero.oom (exercises split(3), silu, reduce_mean, sub/mul broadcast, rsqrt, residual)
    {
        const std::string oom = R"oom(
import "blocks/adaln_zero.oom" as adaln
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 8);
    block adaln;
    weight wc("wc.weight"): f32[n_embd, n_embd] init(xavier_uniform);
    weight wo("wo.weight"): f32[n_embd, 4]      init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.n_embd]) -> f32[B, 4] {
    let cond = x >> linear(a.wc);
    return x >> a.adaln(cond) >> linear(a.wo);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 8);
        verify_oom_mse_gradients_both_backends("Block6_adaln_zero", oom, cfg, 3, 8, 606);
    }

    // 7. sdpa_attention.oom (exercises matmul transpose_b=true, scale, softmax, matmul)
    {
        const std::string oom = R"oom(
import "blocks/sdpa_attention.oom" as sdpa
fn arch(cfg: Config) -> Arch {
    let head_dim = cfg.int("head_dim", 6);
    weight wq("wq.weight"): f32[head_dim, head_dim] init(xavier_uniform);
    weight wk("wk.weight"): f32[head_dim, head_dim] init(xavier_uniform);
    weight wv("wv.weight"): f32[head_dim, head_dim] init(xavier_uniform);
    weight wo("wo.weight"): f32[head_dim, 4]        init(xavier_uniform);
}
fn forward(a: Arch, x: f32[L, a.head_dim]) -> f32[L, 4] {
    let q = x >> linear(a.wq);
    let k = x >> linear(a.wk);
    let v = x >> linear(a.wv);
    return q >> sdpa(k, v) >> linear(a.wo);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("head_dim", 6);
        verify_oom_mse_gradients_both_backends("Block7_sdpa_attention", oom, cfg, 4, 6, 607);
    }

    // 8. convnext_block.oom (exercises depthwise 7x7 conv2d, layernorm, 4x MLP, gelu, learned gamma, residual)
    {
        const std::string oom = R"oom(
import "blocks/convnext_block.oom" as cnx
fn arch(cfg: Config) -> Arch {
    let n_embd = cfg.int("n_embd", 4);
    let n_ff   = cfg.int("n_ff", 8);
    block cnx;
    weight wo("wo.weight"): f32[n_embd, 2] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, L, a.n_embd]) -> f32[B, L, 2] {
    return x >> a.cnx() >> linear(a.wo);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("n_embd", 4);
        cfg.set("n_ff", 8);
        // 16 spatial rows = 4x4 grid (N=1, H=4, W=4, C=4)
        verify_oom_mse_gradients_both_backends("Block8_convnext_block", oom, cfg, 16, 4, 608,
                                               /*fd_eps=*/1e-3f, /*rel_tol=*/3e-2f, /*abs_tol=*/3e-3f, 8);
    }

    // 9. Explicit failure (never silently drop gradients) when non-differentiable op sits on active backward path
    {
        const std::string non_diff_oom = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 4);
    weight w("w.weight"): f32[d, d] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
    let h = x >> linear(a.w);
    return h >> where_cond(h, x);
}
)oom";
        llmoo::ModelConfig cfg;
        cfg.set("d", 4);
        std::vector<llmoo::ParamSpec> params;
        std::string err;
        ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(non_diff_oom, cfg, params, &err)) << err;

        auto check_fails = [&](std::unique_ptr<llmoo::Backend> be) {
            llmoo::TensorShapeMap shapes;
            ASSERT_TRUE(be->init_empty(cfg, params, 11, shapes));
            llmoo::ModelIR ir;
            ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(non_diff_oom, cfg, shapes, ir, &err)) << err;
            llmoo::CompiledIR comp;
            ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, be->capabilities(), comp, &err)) << err;
            llmoo::TrainConfig tc;
            llmoo::TrainMetrics m;
            const auto x = make_rand_vec(8, 1);
            const auto t = make_rand_vec(8, 2);
            EXPECT_FALSE(be->train_step_mse(comp, x, t, 2, tc, m, 0.0f))
                << "Expected non-differentiable WHERE op to explicitly fail backward on " << be->name();
        };
        check_fails(llmoo::create_cpu_backend());
        auto def_be = llmoo::create_backend();
        if (def_be && def_be->capabilities().supports_op(llmoo::OpType::WHERE)) {
            check_fails(std::move(def_be));
        }
    }
}

// ============================================================================
// Test 4: Static `E061` Differentiability Rule & Removal of `arch/blocks/custom_moe.oom`
// ============================================================================
TEST(CpuAutodiffAndMultiscaleTest, Test4StaticE061AndNoCustomMoeBlock) {
    using namespace llmoo::oom;

    // 4a. Verify `arch/blocks/custom_moe.oom` does NOT exist, and all 12 reusable blocks exist
    const fs::path blocks_dir = fs::path(source_root()) / "arch" / "blocks";
    EXPECT_FALSE(fs::exists(blocks_dir / "custom_moe.oom"))
        << "Non-differentiable arch/blocks/custom_moe.oom must be removed!";

    int block_count = 0;
    for (const auto& ent : fs::directory_iterator(blocks_dir)) {
        if (ent.is_regular_file() && ent.path().extension() == ".oom") ++block_count;
    }
    EXPECT_EQ(block_count, 12);

    auto has_e061 = [](const std::string& src, const std::string& base_dir = "") -> int {
        OomModule mod;
        std::vector<Diagnostic> pdiags;
        if (!parse_oom(src, mod, pdiags)) return -1;
        auto tc = typecheck_oom(mod, base_dir);
        int cnt = 0;
        for (const auto& d : tc.diagnostics) {
            if (d.code == "E061" && d.severity == Diagnostic::Severity::Error) ++cnt;
        }
        return cnt;
    };

    // 4b. Direct `topk` + `dispatch_experts` with `fn train` -> E061
    {
        const std::string src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
    weight rw("rw.weight"): f32[d, 4]       init(xavier_uniform);
    weight eg("eg.weight"): f32[4, d, 32]   init(he_normal);
    weight eu("eu.weight"): f32[4, d, 32]   init(he_normal);
    weight ed("ed.weight"): f32[4, 32, d]   init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
    let scores = x >> linear(a.rw) >> sigmoid();
    let (probs, idx) = scores >> topk(k=2, normalize=true, scale=1.0);
    return x >> dispatch_experts(idx, probs, a.eg, a.eu, a.ed, act="swiglu");
}
fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(format="csv", path="dummy.csv");
    return train_spec(data=data, loss="mse", epochs=1, batch_size=4);
}
)oom";
        EXPECT_GE(has_e061(src), 2) << "Expected E061 for both topk and dispatch_experts";
    }

    // 4c. Direct `sparse_moe` with `fn train` -> E061
    {
        const std::string src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
    prefix mlp("mlp.");
}
fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {
    return x >> sparse_moe(a.mlp);
}
fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(format="csv", path="dummy.csv");
    return train_spec(data=data, loss="mse", epochs=1, batch_size=4);
}
)oom";
        EXPECT_GE(has_e061(src), 1) << "Expected E061 for sparse_moe with fn train";
    }

    // 4d. Transitive helper function `fn my_moe(...)` called from `fn forward` with `fn train` -> E061
    {
        const std::string src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
    weight rw("rw.weight"): f32[d, 4]     init(xavier_uniform);
    weight eg("eg.weight"): f32[4, d, 32] init(he_normal);
    weight eu("eu.weight"): f32[4, d, 32] init(he_normal);
    weight ed("ed.weight"): f32[4, 32, d] init(xavier_uniform);
}
fn my_moe(a: Arch, x: f32[.., a.d]) -> f32[.., a.d] {
    let (probs, idx) = (x >> linear(a.rw)) >> topk(k=2);
    return x >> dispatch_experts(idx, probs, a.eg, a.eu, a.ed);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
    return x >> my_moe(a);
}
fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(format="csv", path="dummy.csv");
    return train_spec(data=data, loss="mse", epochs=1, batch_size=4);
}
)oom";
        EXPECT_GE(has_e061(src), 2) << "Expected transitive E061 inside helper fn my_moe";
    }

    // 4e. Transitive imported `.oom` module containing `where_cond` / `topk` with `fn train` -> E061
    {
        const std::string sub_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
}
fn forward(a: Arch, x: f32[.., a.d]) -> f32[.., a.d] {
    return x >> where_cond(x, x);
}
)oom";
        const std::string parent_src = R"oom(
import "test_nondiff_sub.oom" as nondiff
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
    return x >> nondiff();
}
fn train(a: Arch, cfg: Config) -> TrainSpec {
    let data = dataset(format="csv", path="dummy.csv");
    return train_spec(data=data, loss="mse", epochs=1, batch_size=4);
}
)oom";
        OomLspSession sess;
        sess.set_virtual_file("test_nondiff_sub.oom", sub_src);
        auto res = sess.analyze_document("vfs:///parent_train.oom", parent_src);
        EXPECT_FALSE(res.ok);
        bool saw_e061 = false;
        for (const auto& d : res.diagnostics) {
            if (d.code == "E061") saw_e061 = true;
        }
        EXPECT_TRUE(saw_e061) << res.formatted_diagnostics;
    }

    // 4f. Inference-only (NO `fn train`) with `topk` + `dispatch_experts` MUST still succeed with 0 E061 errors!
    {
        const std::string inf_src = R"oom(
fn arch(cfg: Config) -> Arch {
    let d = cfg.int("d", 16);
    weight rw("rw.weight"): f32[d, 4]     init(xavier_uniform);
    weight eg("eg.weight"): f32[4, d, 32] init(he_normal);
    weight eu("eu.weight"): f32[4, d, 32] init(he_normal);
    weight ed("ed.weight"): f32[4, 32, d] init(xavier_uniform);
}
fn forward(a: Arch, x: f32[B, a.d]) -> f32[B, a.d] {
    let (probs, idx) = (x >> linear(a.rw) >> sigmoid()) >> topk(k=2);
    return x >> dispatch_experts(idx, probs, a.eg, a.eu, a.ed);
}
)oom";
        EXPECT_EQ(has_e061(inf_src), 0);
    }
}
