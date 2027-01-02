#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/dp_compiler.hpp"
#include "llmoo/ir/hw_prober.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/model/model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace llmoo {
namespace {

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::filesystem::path make_temp_test_dir(const std::string& tag) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("llmoo_aot_dp_" + tag + "_" + std::to_string(static_cast<unsigned long>(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

// Build a synthetic causal GQA + RoPE + SwiGLU Transformer IR where layers in [shared_begin, shared_end]
// optionally share a single set of block weights ("blk.shared.*")
ModelIR build_synthetic_transformer_ir(const std::string& arch_name,
                                       int                n_layers,
                                       int                shared_begin = -1,
                                       int                shared_end   = -1) {
    GraphBuilder gb(arch_name);
    auto k_cache = gb.cached_var("k_cache", 0, DType::F16);
    auto v_cache = gb.cached_var("v_cache", 0, DType::F16);

    Slot x = gb.tokens >> embedding("token_embd.weight");

    gb.for_each_layer(n_layers, [&](int l) {
        const bool is_shared = (shared_begin >= 0 && l >= shared_begin && l <= shared_end);
        const std::string pfx = is_shared ? "blk.shared." : ("blk." + std::to_string(l) + ".");

        Slot h = x >> rmsnorm(pfx + "attn_norm.weight");
        Slot q = h >> linear(pfx + "attn_q.weight") >> rope_neox();
        Slot k = h >> linear(pfx + "attn_k.weight") >> rope_neox() >> cache_append(k_cache);
        Slot v = h >> linear(pfx + "attn_v.weight") >> cache_append(v_cache);
        Slot a = q >> gqa_attention(k, v) >> linear(pfx + "attn_output.weight");
        x      = a >> ew_add(x);

        Slot f    = x >> rmsnorm(pfx + "ffn_norm.weight");
        Slot gate = f >> linear(pfx + "ffn_gate.weight");
        Slot up   = f >> linear(pfx + "ffn_up.weight");
        Slot down = up >> swiglu(gate) >> linear(pfx + "ffn_down.weight");
        x         = down >> ew_add(x);
    });

    x >> rmsnorm("output_norm.weight") >> linear("output.weight") >> gb.logits;
    return gb.build();
}

// Create an initialized in-memory ParsedModel (and optional GGUF file) matching build_synthetic_transformer_ir
io::ParsedModel create_synthetic_parsed_model(const std::string& arch_name,
                                              int                n_layers,
                                              int                n_embd,
                                              int                n_head,
                                              int                n_head_kv,
                                              int                n_ff,
                                              int                n_vocab,
                                              int                max_ctx,
                                              int                shared_begin = -1,
                                              int                shared_end   = -1,
                                              uint64_t           seed         = 1337) {
    io::ParsedModel pm;
    pm.format = io::ModelFileFormat::GGUF;
    pm.cfg.set("arch", arch_name)
        .set("n_layer", n_layers)
        .set("n_embd", n_embd)
        .set("n_head", n_head)
        .set("n_head_kv", n_head_kv)
        .set("head_dim", n_embd / n_head)
        .set("n_ff", n_ff)
        .set("n_vocab", n_vocab)
        .set("n_ctx", max_ctx)
        .set("rms_eps", 1e-5f)
        .set("rope_base", 10000.0f)
        .set("bos_id", 1)
        .set("eos_id", 2);

    pm.vocab.bos_id = 1;
    pm.vocab.eos_id = 2;
    pm.vocab.tokens.resize(static_cast<size_t>(n_vocab));
    pm.vocab.scores.assign(static_cast<size_t>(n_vocab), 0.0f);
    pm.vocab.token_types.assign(static_cast<size_t>(n_vocab), 1);
    for (int i = 0; i < n_vocab; ++i) {
        pm.vocab.tokens[static_cast<size_t>(i)] = "tok" + std::to_string(i);
    }

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);

    auto add_f32_tensor = [&](const std::string& name, std::vector<int64_t> dims, bool is_norm = false) {
        if (pm.weight_shapes.count(name)) return;
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        std::vector<float> vals(static_cast<size_t>(n));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = is_norm ? (1.0f + 0.05f * dist(rng)) : dist(rng);
        }
        io::RawTensorData rt;
        rt.name  = name;
        rt.dims  = dims;
        rt.dtype = DType::F32;
        rt.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(rt.bytes.data(), vals.data(), rt.bytes.size());
        pm.weight_shapes[name] = TensorShape{dims, DType::F32, rt.bytes.size()};
        pm.tensors.push_back(std::move(rt));
    };

    const int kv_dim = n_head_kv * (n_embd / n_head);
    add_f32_tensor("token_embd.weight", {n_embd, n_vocab});
    for (int l = 0; l < n_layers; ++l) {
        const bool is_shared  = (shared_begin >= 0 && l >= shared_begin && l <= shared_end);
        const std::string pfx = is_shared ? "blk.shared." : ("blk." + std::to_string(l) + ".");
        add_f32_tensor(pfx + "attn_norm.weight",   {n_embd}, true);
        add_f32_tensor(pfx + "attn_q.weight",      {n_embd, n_embd});
        add_f32_tensor(pfx + "attn_k.weight",      {n_embd, kv_dim});
        add_f32_tensor(pfx + "attn_v.weight",      {n_embd, kv_dim});
        add_f32_tensor(pfx + "attn_output.weight", {n_embd, n_embd});
        add_f32_tensor(pfx + "ffn_norm.weight",    {n_embd}, true);
        add_f32_tensor(pfx + "ffn_gate.weight",    {n_embd, n_ff});
        add_f32_tensor(pfx + "ffn_up.weight",      {n_embd, n_ff});
        add_f32_tensor(pfx + "ffn_down.weight",    {n_ff, n_embd});
    }
    add_f32_tensor("output_norm.weight", {n_embd}, true);
    add_f32_tensor("output.weight",      {n_embd, n_vocab});
    return pm;
}

TEST(AotDpAndHeterogeneousTest, HardwareProberQuantBenchmarksLinksAndDiskCache) {
    const auto dir = make_temp_test_dir("prober");

    HwProbeOptions opts;
    opts.cache_dir          = (dir / "hw_cache").string();
    opts.force_reprobe      = true;
    opts.probe_tcp_loopback = true;
    opts.warmup_iters       = 1;
    opts.bench_iters        = 2;

    ProbedHardwareProfile prof1;
    std::string err;
    ASSERT_TRUE(probe_hardware_profile(prof1, opts, "cpu", &err)) << err;
    EXPECT_FALSE(prof1.loaded_from_cache);
    EXPECT_GT(prof1.primary.total_ram_bytes, 0u);
    EXPECT_GE(prof1.primary.cpu_cores, 1);
    EXPECT_GT(prof1.primary.measured_read_bw_gbps, 0.0);

    // Verify all 7 required dtypes were micro-benchmarked for M=1 GEMV and M=128 GEMM
    for (DType dt : {DType::F32, DType::F16, DType::Q8_0, DType::Q4_0, DType::Q5_0, DType::Q4_K, DType::Q6_K}) {
        const auto* qp = prof1.primary.find_quant_profile(dt);
        ASSERT_NE(qp, nullptr) << "Missing quant profile for " << dtype_name(dt);
        EXPECT_GT(qp->gemv_bw_gbps, 0.0) << "Zero GEMV BW for " << dtype_name(dt);
        EXPECT_GT(qp->gemm_tflops, 0.0)  << "Zero GEMM TFLOPS for " << dtype_name(dt);
    }

    // Verify inter-slave link benchmarks across 2KB, 64KB, 1MB payloads
    for (const char* tr : {"zero_copy_unified", "pinned_thread_shm", "tcp_socket"}) {
        LinkMetrics lm = benchmark_inter_slave_link(tr, false, "s0", "s1");
        EXPECT_EQ(lm.transport, tr);
        ASSERT_EQ(lm.samples.size(), 3u);
        EXPECT_EQ(lm.samples[0].payload_bytes, 2048u);
        EXPECT_EQ(lm.samples[1].payload_bytes, 65536u);
        EXPECT_EQ(lm.samples[2].payload_bytes, 1048576u);
        EXPECT_GT(lm.latency_us, 0.0);
        EXPECT_GT(lm.bandwidth_gbps, 0.0);
    }

    // Verify second probe hits disk cache
    opts.force_reprobe = false;
    ProbedHardwareProfile prof2;
    ASSERT_TRUE(probe_hardware_profile(prof2, opts, "cpu", &err)) << err;
    EXPECT_TRUE(prof2.loaded_from_cache);
    EXPECT_EQ(prof1.fingerprint, prof2.fingerprint);
    EXPECT_EQ(prof2.primary.quant_profiles.size(), 7u);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(AotDpAndHeterogeneousTest, SeparatePrefillVsDecodeDpPlansAndHotFeedback) {
    const std::string arch = "test_sep_plans";
    const ModelIR ir = build_synthetic_transformer_ir(arch, /*n_layers=*/4);
    const auto pm    = create_synthetic_parsed_model(arch, 4, 64, 4, 2, 128, 96, 256);

    ProbedHardwareProfile hw;
    hw.primary.backend_id                = "cpu";
    hw.primary.device_name               = "SyntheticAccel";
    hw.primary.is_unified_memory         = true;
    hw.primary.free_vram_bytes           = 4ULL << 30;
    hw.primary.total_vram_bytes          = 4ULL << 30;
    hw.primary.total_ram_bytes           = 16ULL << 30;
    hw.primary.cpu_cores                 = 8;
    hw.primary.measured_read_bw_gbps     = 200.0;
    hw.primary.measured_gemm_tflops      = 20.0;
    hw.primary.kernel_launch_overhead_us = 3.5;
    hw.primary.hw_spec                   = {"SyntheticAccel", 240.0, 200.0, 20.0, 8, 4ULL << 30};
    hw.cpu                               = hw.primary;

    AotCompileOptions opts;
    opts.mode        = CompileMode::SingleGpu;
    opts.prefill_len = 256;
    opts.decode_ctx  = 64;
    opts.max_ctx     = 512;

    AotCompileResult res;
    std::string err;
    ASSERT_TRUE(compile_aot_graph(ir, pm.cfg, pm.weight_shapes, hw, opts, res, nullptr, nullptr, &err)) << err;

    const auto& pre = res.primary_artifact.prefill_plan;
    const auto& dec = res.primary_artifact.decode_plan;

    // 1. Structural & variant differences between prefill_plan and decode_plan
    EXPECT_EQ(pre.nominal_tokens, 256);
    EXPECT_EQ(dec.nominal_tokens, 1);
    EXPECT_GT(pre.compiled.prefill_last_token_slice_op, 0);
    EXPECT_EQ(dec.compiled.prefill_last_token_slice_op, -1);
    EXPECT_NE(pre.plan_hash, dec.plan_hash);
    // On CPU, decode_plan fuses QKV + GateUpSwiGLU + RopeCache + ResidualNorm while prefill keeps tiled GEMMs
    EXPECT_LT(dec.compiled.exec_plan.size(), pre.compiled.exec_plan.size());
    ASSERT_FALSE(dec.step_meta.empty());
    EXPECT_EQ(dec.step_meta.back().kernel_variant, "fused_lmhead_argmax");

    // 2. Verify -Opt=hot measured timing feedback refines DP cost estimates
    DpFeedbackProfile fb;
    fb.measured_decode_edge_us[DpFeedbackProfile::make_edge_key(0, 1)] = 42.5;
    AotCompileResult res_fb;
    ASSERT_TRUE(compile_aot_graph(ir, pm.cfg, pm.weight_shapes, hw, opts, res_fb, &fb, nullptr, &err)) << err;
    ASSERT_FALSE(res_fb.primary_artifact.decode_plan.step_meta.empty());
    EXPECT_NEAR(res_fb.primary_artifact.decode_plan.step_meta.front().estimated_latency_us, 42.5, 1e-6);
}

TEST(AotDpAndHeterogeneousTest, SixteenLayerSharedWeights4To12ColocatedOnGpu) {
    // 16-layer synthetic model where layers 4..12 (9 layers!) reuse the exact same weight tensors
    const std::string arch = "test_shared_16l";
    const ModelIR ir = build_synthetic_transformer_ir(arch, /*n_layers=*/16, /*shared_begin=*/4, /*shared_end=*/12);

    // Assign realistic multi-hundred-MB weight storage_bytes per unique layer (~200 MiB/layer)
    // Unique layers: 0,1,2,3 (4) + shared[4..12] (1) + 13,14,15 (3) = 8 unique layer weight sets * 200 MiB = 1.6 GiB
    ModelConfig cfg;
    cfg.set("arch", arch)
        .set("n_layer", 16)
        .set("n_embd", 2048)
        .set("n_head", 16)
        .set("n_head_kv", 4)
        .set("head_dim", 128)
        .set("n_ff", 8192)
        .set("n_vocab", 32000)
        .set("n_ctx", 2048);

    TensorShapeMap shapes;
    constexpr size_t kEmbBytes = 64ULL * 1024ULL * 1024ULL;
    shapes["token_embd.weight"]  = TensorShape{{2048, 32000}, DType::Q4_K, kEmbBytes};
    shapes["output_norm.weight"] = TensorShape{{2048}, DType::F32, 8192};
    shapes["output.weight"]      = TensorShape{{2048, 32000}, DType::Q4_K, kEmbBytes};

    auto register_block_shapes = [&](const std::string& pfx) {
        if (shapes.count(pfx + "attn_q.weight")) return;
        // Total per unique block = 200 MiB
        constexpr size_t kMiB = 1024ULL * 1024ULL;
        shapes[pfx + "attn_norm.weight"]   = TensorShape{{2048},       DType::F32,  8192};
        shapes[pfx + "attn_q.weight"]      = TensorShape{{2048, 2048}, DType::Q4_K, 24 * kMiB};
        shapes[pfx + "attn_k.weight"]      = TensorShape{{2048, 512},  DType::Q4_K,  8 * kMiB};
        shapes[pfx + "attn_v.weight"]      = TensorShape{{2048, 512},  DType::Q4_K,  8 * kMiB};
        shapes[pfx + "attn_output.weight"] = TensorShape{{2048, 2048}, DType::Q4_K, 24 * kMiB};
        shapes[pfx + "ffn_norm.weight"]    = TensorShape{{2048},       DType::F32,  8192};
        shapes[pfx + "ffn_gate.weight"]    = TensorShape{{2048, 8192}, DType::Q4_K, 45 * kMiB};
        shapes[pfx + "ffn_up.weight"]      = TensorShape{{2048, 8192}, DType::Q4_K, 45 * kMiB};
        shapes[pfx + "ffn_down.weight"]    = TensorShape{{8192, 2048}, DType::Q4_K, 46 * kMiB - 16384};
    };
    for (int l = 0; l < 16; ++l) {
        const std::string pfx = (l >= 4 && l <= 12) ? "blk.shared." : ("blk." + std::to_string(l) + ".");
        register_block_shapes(pfx);
    }

    // Verify shared-weight equivalence class detection finds reuse_count == 9 across layers 4..12
    const auto classes = analyze_shared_weight_classes(ir, shapes);
    ASSERT_GE(classes.size(), 7u);
    int found_reuse_9 = 0;
    for (const auto& sw : classes) {
        if (sw.weight_name.find("blk.shared.") == 0) {
            EXPECT_EQ(sw.reuse_count, 9) << sw.weight_name;
            const std::vector<int> expected_layers = {4, 5, 6, 7, 8, 9, 10, 11, 12};
            EXPECT_EQ(sw.layer_indices, expected_layers);
            ++found_reuse_9;
        }
    }
    EXPECT_EQ(found_reuse_9, 9);

    // Setup discrete GPU profile with tight VRAM: 550 MiB usable VRAM!
    // Notice: layers 0..3 alone require 4 * 200 MiB = 800 MiB (> 550 MiB)!
    // A naive prefix-only splitter could only fit 2 layers (0..1 = 400 MiB) on GPU!
    // Our shared-weight-aware DP recognizes layers 4..12 share 200 MiB across 9 layers (9x utility density!)
    // and co-locates ALL 9 layers 4..12 on gpu-slave!
    ProbedHardwareProfile hw;
    hw.primary.backend_id                = "cuda";
    hw.primary.device_name               = "DiscreteGPU-TightVRAM";
    hw.primary.is_unified_memory         = false;
    hw.primary.free_vram_bytes           = 550ULL * 1024ULL * 1024ULL;
    hw.primary.total_vram_bytes          = 550ULL * 1024ULL * 1024ULL;
    hw.primary.total_ram_bytes           = 32ULL << 30;
    hw.primary.measured_read_bw_gbps     = 320.0;
    hw.primary.measured_gemm_tflops      = 16.0;
    hw.primary.hw_spec                   = {"DiscreteGPU-TightVRAM", 360.0, 320.0, 16.0, 20, 550ULL << 20};

    hw.cpu.backend_id                = "cpu";
    hw.cpu.device_name               = "HostCPU";
    hw.cpu.is_unified_memory         = true;
    hw.cpu.measured_read_bw_gbps     = 45.0;
    hw.cpu.measured_gemm_tflops      = 1.2;
    hw.cpu.hw_spec                   = {"HostCPU", 60.0, 45.0, 1.2, 8, 0};
    hw.gpu_cpu_link                  = {"gpu-slave", "cpu-slave", "pinned_thread_shm", 4.0, 18.0, {}};

    AotCompileOptions opts;
    opts.mode                      = CompileMode::GpuCpu;
    opts.max_ctx                   = 512;
    opts.server_concurrency        = 1;
    opts.prefill_len               = 64;
    opts.vram_budget_bytes         = 550ULL * 1024ULL * 1024ULL;
    opts.vram_safety_reserve_bytes = 0;

    AotCompileResult res;
    std::string err;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res, nullptr, nullptr, &err)) << err;

    // Verify unique_new_weight_bytes == 0 on layers 5..12
    for (const auto& lm : res.layer_memory) {
        if (lm.layer_idx >= 5 && lm.layer_idx <= 12) {
            EXPECT_EQ(lm.unique_new_weight_bytes, 0u) << "Layer " << lm.layer_idx << " duplicated shared weights!";
            EXPECT_GT(lm.kv_cache_bytes, 0u);
        }
    }

    EXPECT_TRUE(res.primary_artifact.topology.is_split_active);
    EXPECT_LE(res.primary_artifact.theoretical.vram_used_bytes, opts.vram_budget_bytes);
    // Must achieve >= 9 layers on GPU (all of 4..12 co-located!) instead of <= 2 layers from naive prefix
    EXPECT_GE(res.primary_artifact.topology.gpu_layers, 9);

    for (const auto& sw : res.primary_artifact.shared_weights) {
        if (sw.weight_name.find("blk.shared.") == 0) {
            EXPECT_EQ(sw.assigned_slave_id, "gpu-slave")
                << "Shared weight " << sw.weight_name << " was not kept co-located on gpu-slave!";
        }
    }
}

TEST(AotDpAndHeterogeneousTest, KvCacheDrivenVramOverflowAndA1Policy) {
    // 32-layer model: 4.8 GiB total weights (150 MiB/layer) + 1.8 GiB KV cache = 6.6 GiB > 6.0 GiB VRAM!
    const std::string arch = "test_kv_overflow_32l";
    const ModelIR ir = build_synthetic_transformer_ir(arch, /*n_layers=*/32);

    // Choose KV dims so 32 layers * 2 caches (K+V) * concurrency(4) * max_ctx(36864) * kv_dim(1024) * 2B (F16)
    // Wait: simpler exact numbers:
    // n_head_kv = 8, head_dim = 128 => kv_dim = 1024 => K+V per tok per layer = 2 * 1024 * 2B = 4096 B (4 KiB).
    // At max_ctx = 3686, concurrency = 4: per layer KV = 4 * 3686 * 4096 B = ~57.6 MiB -> 32 layers = 1.80 GiB!
    ModelConfig cfg;
    cfg.set("arch", arch)
        .set("n_layer", 32)
        .set("n_embd", 4096)
        .set("n_head", 32)
        .set("n_head_kv", 8)
        .set("head_dim", 128)
        .set("n_ff", 11008)
        .set("n_vocab", 32000)
        .set("n_ctx", 3686);

    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kGiB = 1024ULL * kMiB;
    TensorShapeMap shapes;
    shapes["token_embd.weight"]  = TensorShape{{4096, 32000}, DType::Q4_K, 48 * kMiB};
    shapes["output_norm.weight"] = TensorShape{{4096},        DType::F32,  16384};
    shapes["output.weight"]      = TensorShape{{4096, 32000}, DType::Q4_K, 48 * kMiB};
    // 32 layers * 147 MiB + 96 MiB = 4,800 MiB (~4.69 GiB; ~4.8 GB decimal)
    for (int l = 0; l < 32; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        shapes[pfx + "attn_norm.weight"]   = TensorShape{{4096},        DType::F32,  16384};
        shapes[pfx + "attn_q.weight"]      = TensorShape{{4096, 4096},  DType::Q4_K, 16 * kMiB};
        shapes[pfx + "attn_k.weight"]      = TensorShape{{4096, 1024},  DType::Q4_K,  4 * kMiB};
        shapes[pfx + "attn_v.weight"]      = TensorShape{{4096, 1024},  DType::Q4_K,  4 * kMiB};
        shapes[pfx + "attn_output.weight"] = TensorShape{{4096, 4096},  DType::Q4_K, 16 * kMiB};
        shapes[pfx + "ffn_norm.weight"]    = TensorShape{{4096},        DType::F32,  16384};
        shapes[pfx + "ffn_gate.weight"]    = TensorShape{{4096, 11008}, DType::Q4_K, 35 * kMiB};
        shapes[pfx + "ffn_up.weight"]      = TensorShape{{4096, 11008}, DType::Q4_K, 35 * kMiB};
        shapes[pfx + "ffn_down.weight"]    = TensorShape{{11008, 4096}, DType::Q4_K, 37 * kMiB - 32768};
    }

    ProbedHardwareProfile hw;
    hw.primary.backend_id            = "cuda";
    hw.primary.device_name           = "GTX-1060-6GB";
    hw.primary.is_unified_memory     = false;
    hw.primary.free_vram_bytes       = 6ULL * kGiB;
    hw.primary.total_vram_bytes      = 6ULL * kGiB;
    hw.primary.total_ram_bytes       = 32ULL * kGiB;
    hw.primary.measured_read_bw_gbps = 192.0;
    hw.primary.measured_gemm_tflops  = 4.4;
    hw.primary.hw_spec               = {"GTX-1060-6GB", 192.0, 175.0, 4.4, 10, 6ULL * kGiB};

    hw.cpu.backend_id            = "cpu";
    hw.cpu.device_name           = "i5-8400";
    hw.cpu.is_unified_memory     = true;
    hw.cpu.measured_read_bw_gbps = 34.0;
    hw.cpu.measured_gemm_tflops  = 0.4;
    hw.cpu.hw_spec               = {"i5-8400", 38.0, 34.0, 0.4, 6, 0};
    hw.gpu_cpu_link              = {"gpu-slave", "cpu-slave", "pinned_thread_shm", 5.0, 12.0, {}};

    // Case 1: Large KV cache pushes 4.8 GiB weights + ~1.8 GiB KV > 5.75 GiB usable VRAM -> MUST split!
    AotCompileOptions opts;
    opts.mode                      = CompileMode::GpuCpu;
    opts.multithread               = true;
    opts.server_concurrency        = 4;
    opts.max_ctx                   = 3686;
    opts.kv_dtype                  = DType::F16;
    opts.prefill_len               = 128;
    opts.vram_safety_reserve_bytes = 256ULL * kMiB;

    AotCompileResult res_overflow;
    std::string err;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res_overflow, nullptr, nullptr, &err)) << err;

    const auto& art_ov = res_overflow.primary_artifact;
    EXPECT_LT(art_ov.theoretical.total_weight_bytes, 6ULL * kGiB);
    EXPECT_GT(art_ov.theoretical.total_kv_bytes, static_cast<size_t>(1.7 * static_cast<double>(kGiB)));
    EXPECT_GT(art_ov.theoretical.total_weight_bytes + art_ov.theoretical.total_kv_bytes, 6ULL * kGiB);
    EXPECT_TRUE(art_ov.topology.is_split_active);
    EXPECT_GT(art_ov.topology.gpu_layers, 20);
    EXPECT_GT(art_ov.topology.cpu_layers, 0);
    EXPECT_LE(art_ov.theoretical.vram_used_bytes, art_ov.platform.usable_vram_bytes);
    EXPECT_GT(art_ov.theoretical.ram_used_bytes, 0u);
    ASSERT_EQ(res_overflow.slave_artifacts.size(), 2u);
    EXPECT_GT(res_overflow.slave_artifacts[1].self_slave.kv_cache_bytes, 0u);

    // Case 2: Small context (max_ctx=256, concurrency=1) -> 4.8 GiB + 32 MiB KV fits in 5.75 GiB -> A1 keeps 100% on GPU!
    opts.server_concurrency = 1;
    opts.max_ctx            = 256;
    cfg.set("n_ctx", 256);
    AotCompileResult res_fit;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res_fit, nullptr, nullptr, &err)) << err;
    EXPECT_FALSE(res_fit.primary_artifact.topology.is_split_active);
    EXPECT_EQ(res_fit.primary_artifact.topology.gpu_layers, 32);
    EXPECT_EQ(res_fit.primary_artifact.topology.cpu_layers, 0);
    EXPECT_EQ(res_fit.primary_artifact.theoretical.ram_used_bytes, 0u);

    // Case 3: Unified Memory (Apple Silicon M5 Max) with concurrency=1 -> copy_bytes=0, zero-copy transport, 100% primary!
    hw.primary.is_unified_memory = true;
    hw.primary.backend_id        = "mlx";
    hw.primary.free_vram_bytes   = 48ULL * kGiB;
    hw.primary.total_vram_bytes  = 48ULL * kGiB;
    AotCompileResult res_um;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res_um, nullptr, nullptr, &err)) << err;
    EXPECT_EQ(res_um.primary_artifact.topology.transport.transport, "zero_copy_unified");
    EXPECT_FALSE(res_um.primary_artifact.topology.is_split_active);
}

TEST(AotDpAndHeterogeneousTest, ArtifactSaveLoadAndInfoJsonRoundTrip) {
    const auto dir   = make_temp_test_dir("roundtrip");
    const std::string arch = "test_art_rt";
    const ModelIR ir = build_synthetic_transformer_ir(arch, /*n_layers=*/4, 1, 2);
    const auto pm    = create_synthetic_parsed_model(arch, 4, 32, 4, 2, 64, 48, 128, 1, 2);

    ProbedHardwareProfile hw;
    hw.primary.backend_id            = "cpu";
    hw.primary.device_name           = "CPU";
    hw.primary.is_unified_memory     = false;
    hw.primary.free_vram_bytes       = 1ULL << 30;
    hw.primary.measured_read_bw_gbps = 80.0;
    hw.primary.measured_gemm_tflops  = 2.0;
    hw.cpu                           = hw.primary;

    AotCompileOptions opts;
    opts.mode        = CompileMode::GpuCpu;
    opts.force_split = true;
    opts.max_ctx     = 128;
    opts.prefill_len = 32;

    AotCompileResult res;
    std::string err;
    ASSERT_TRUE(compile_aot_graph(ir, pm.cfg, pm.weight_shapes, hw, opts, res, nullptr, nullptr, &err)) << err;

    const std::string out_base = (dir / "demo").string();
    ASSERT_TRUE(save_aot_compile_result(res, out_base, &err)) << err;
    ASSERT_EQ(res.written_paths.size(), 3u);

    for (const auto& wp : res.written_paths) {
        EXPECT_TRUE(is_aot_artifact_file(wp));
        const auto fsz = std::filesystem::file_size(wp);
        EXPECT_GT(fsz, 64u);
        EXPECT_LT(fsz, 1024ULL * 1024ULL) << "Artifact exceeded 1 MB lightweight budget!";
    }

    AotArtifact loaded_master;
    ASSERT_TRUE(load_aot_artifact(res.written_paths[0], loaded_master, &err)) << err;
    EXPECT_EQ(loaded_master.role, ArtifactRole::Master);
    EXPECT_EQ(loaded_master.compile_mode, CompileMode::GpuCpu);
    EXPECT_EQ(loaded_master.compute_plan_hash(), res.primary_artifact.compute_plan_hash());
    EXPECT_EQ(loaded_master.prefill_plan.compiled.ir.ops.size(),
              res.primary_artifact.prefill_plan.compiled.ir.ops.size());
    EXPECT_EQ(loaded_master.decode_plan.compiled.exec_plan.size(),
              res.primary_artifact.decode_plan.compiled.exec_plan.size());

    const std::string human_info = format_aot_artifact_info(loaded_master, /*as_json=*/false);
    EXPECT_NE(human_info.find("LLMOOC01"), std::string::npos);
    EXPECT_NE(human_info.find("Prefill Plan"), std::string::npos);

    const std::string json_info = format_aot_artifact_info(loaded_master, /*as_json=*/true);
    const auto parsed_info = nlohmann::json::parse(json_info);
    EXPECT_EQ(parsed_info.at("magic").get<std::string>(), "LLMOOC01");
    EXPECT_EQ(parsed_info.at("compile_mode").get<std::string>(), "gpu-cpu");
    EXPECT_GT(parsed_info.at("theoretical").at("theo_decode_sustained_tps").get<double>(), 0.0);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(AotDpAndHeterogeneousTest, EndToEndLogitEquivalenceSingleGpuVsThreadedGpuCpuVsLoopbackTcp) {
    set_disable_server_proxy(true);
    const auto dir = make_temp_test_dir("e2e_runtime");

    // Register a 6-layer Transformer where layers 2..3 share weights (tests residuals + KV caches + shared weights!)
    const std::string arch = "test_e2e_hetero_6l";
    ArchRegistry::instance().register_arch(arch, [arch](const ModelConfig&) {
        return build_synthetic_transformer_ir(arch, /*n_layers=*/6, /*shared_begin=*/2, /*shared_end=*/3);
    });

    const auto pm = create_synthetic_parsed_model(arch, /*n_layers=*/6, /*n_embd=*/32, /*n_head=*/4,
                                                  /*n_head_kv=*/2, /*n_ff=*/64, /*n_vocab=*/40,
                                                  /*max_ctx=*/64, /*shared_begin=*/2, /*shared_end=*/3, /*seed=*/2026);

    // Save real GGUF model file on disk
    std::vector<io::ExportTensorF32> export_tensors;
    for (const auto& rt : pm.tensors) {
        io::ExportTensorF32 et;
        et.name = rt.name;
        et.dims = rt.dims;
        ASSERT_TRUE(io::decode_tensor_f32(rt, et.data));
        export_tensors.push_back(std::move(et));
    }
    const std::string gguf_path = (dir / "synthetic_6l.gguf").string();
    std::string err;
    ASSERT_TRUE(io::save_model_file(gguf_path, io::ModelFileFormat::GGUF, pm.cfg, pm.vocab, export_tensors, &err)) << err;

    // 0. Reference uncompiled llmoo::Model (CPU backend) across Prefill (L=6) + 4 Decode steps (n_past=6..9)
    Model ref_model(create_cpu_backend());
    ASSERT_TRUE(ref_model.init(gguf_path.c_str(), 64)) << ref_model.last_error();

    const std::vector<int32_t> prompt_tokens = {1, 5, 9, 14, 22, 31};
    const std::vector<int32_t> decode_steps  = {7, 12, 19, 3};

    std::vector<float> ref_prefill_logits;
    ASSERT_TRUE(ref_model.forward_tokens(prompt_tokens, 0, ref_prefill_logits));
    ASSERT_EQ(ref_prefill_logits.size(), 40u);

    std::vector<std::vector<float>> ref_decode_logits(decode_steps.size());
    for (size_t s = 0; s < decode_steps.size(); ++s) {
        ASSERT_TRUE(ref_model.forward_tokens({decode_steps[s]},
                                             static_cast<int>(prompt_tokens.size() + s),
                                             ref_decode_logits[s]));
    }

    // 1. SingleGpu compiled .llmooc runtime (skips .oom & compile_ir!)
    AotCompileOptions single_opts;
    single_opts.mode              = CompileMode::SingleGpu;
    single_opts.max_ctx           = 64;
    single_opts.prefill_len       = 16;
    single_opts.decode_ctx        = 16;
    single_opts.preferred_backend = "cpu";
    single_opts.output_path       = (dir / "single.llmooc").string();

    AotCompileResult single_res;
    auto cpu_probe_b = create_cpu_backend();
    ASSERT_TRUE(compile_aot_model(gguf_path, single_opts, single_res, "", nullptr, cpu_probe_b.get(), &err)) << err;

    CompiledRunnerOptions run_opts;
    run_opts.preferred_backend = "cpu";
    run_opts.enable_profiling  = true;

    CompiledModelRunner single_runner;
    ASSERT_TRUE(single_runner.init(single_opts.output_path, "", run_opts)) << single_runner.last_error();

    std::vector<float> single_prefill_logits;
    ASSERT_TRUE(single_runner.forward_tokens(prompt_tokens, 0, single_prefill_logits));
    EXPECT_LT(max_abs_diff(ref_prefill_logits, single_prefill_logits), 1e-4f);

    for (size_t s = 0; s < decode_steps.size(); ++s) {
        std::vector<float> lg;
        ASSERT_TRUE(single_runner.forward_tokens({decode_steps[s]},
                                                 static_cast<int>(prompt_tokens.size() + s),
                                                 lg));
        EXPECT_LT(max_abs_diff(ref_decode_logits[s], lg), 1e-4f) << "SingleGpu decode mismatch at step " << s;
    }
    EXPECT_FALSE(single_runner.take_step_telemetry().empty());

    // 2. Threaded GpuCpu (master + gpu-slave + cpu-slave persistent worker threads + lock-free ring!)
    AotCompileOptions gpucpu_opts = single_opts;
    gpucpu_opts.mode              = CompileMode::GpuCpu;
    gpucpu_opts.force_split       = true;
    gpucpu_opts.overrides.forced_gpu_layer_count = 4; // Layers 0..3 (including shared 2..3!) on gpu-slave, 4..5 on cpu-slave
    gpucpu_opts.output_path       = (dir / "hetero").string();

    AotCompileResult gpucpu_res;
    ASSERT_TRUE(compile_aot_model(gguf_path, gpucpu_opts, gpucpu_res, "", nullptr, cpu_probe_b.get(), &err)) << err;
    ASSERT_TRUE(gpucpu_res.primary_artifact.topology.is_split_active);
    ASSERT_EQ(gpucpu_res.written_paths.size(), 3u);

    CompiledModelRunner gpucpu_runner;
    ASSERT_TRUE(gpucpu_runner.init(gpucpu_res.written_paths[0], "", run_opts)) << gpucpu_runner.last_error();

    // Verify per-slave filtered weight loading & compacted KV cache allocation (zero duplicate layer weights!)
    const auto sstats = gpucpu_runner.slave_runtime_stats();
    ASSERT_EQ(sstats.size(), 2u);
    EXPECT_LT(sstats[0].loaded_weight_count, pm.tensors.size());
    EXPECT_LT(sstats[1].loaded_weight_count, pm.tensors.size());
    // Layers [2,3] share 9 tensors; if the DP split cuts between layer 2 and layer 3, both shards load those 9 shared tensors.
    EXPECT_GE(sstats[0].loaded_weight_count + sstats[1].loaded_weight_count, pm.tensors.size());
    EXPECT_LE(sstats[0].loaded_weight_count + sstats[1].loaded_weight_count, pm.tensors.size() + 12u);
    EXPECT_GT(sstats[0].allocated_kv_bytes, 0u);
    EXPECT_GT(sstats[1].allocated_kv_bytes, 0u);

    std::vector<float> gc_prefill_logits;
    ASSERT_TRUE(gpucpu_runner.forward_tokens(prompt_tokens, 0, gc_prefill_logits)) << gpucpu_runner.last_error();
    EXPECT_LT(max_abs_diff(single_prefill_logits, gc_prefill_logits), 1e-4f);

    for (size_t s = 0; s < decode_steps.size(); ++s) {
        std::vector<float> lg;
        ASSERT_TRUE(gpucpu_runner.forward_tokens({decode_steps[s]},
                                                 static_cast<int>(prompt_tokens.size() + s),
                                                 lg)) << gpucpu_runner.last_error();
        EXPECT_LT(max_abs_diff(ref_decode_logits[s], lg), 1e-4f) << "GpuCpu decode mismatch at step " << s;
    }

    // Verify concurrent multi-request pipeline execution across Stage-0 and Stage-1 rings
    const std::vector<std::vector<int32_t>> pipe_prompts = {
        {1, 4, 8, 12},
        {2, 6, 10, 15, 20},
        {3, 7, 11},
    };
    std::vector<std::vector<float>> pipe_logits;
    gpucpu_runner.reset_caches();
    ASSERT_TRUE(gpucpu_runner.forward_pipeline_batch(pipe_prompts, {0, 0, 0}, pipe_logits)) << gpucpu_runner.last_error();
    ASSERT_EQ(pipe_logits.size(), 3u);
    for (size_t b = 0; b < pipe_prompts.size(); ++b) {
        single_runner.reset_caches();
        std::vector<float> expected_b;
        ASSERT_TRUE(single_runner.forward_tokens(pipe_prompts[b], 0, expected_b));
        EXPECT_LT(max_abs_diff(expected_b, pipe_logits[b]), 1e-4f) << "Pipeline batch mismatch at req " << b;
    }

    // 3. Loopback TCP MultiMachine (master + 2 slave TCP servers on 127.0.0.1!)
    AotCompileOptions mm_opts = single_opts;
    mm_opts.mode              = CompileMode::MultiMachine;
    mm_opts.slave_targets     = {"127.0.0.1:0", "127.0.0.1:0"};
    mm_opts.output_path       = (dir / "multimachine").string();

    AotCompileResult mm_res;
    ASSERT_TRUE(compile_aot_model(gguf_path, mm_opts, mm_res, "", nullptr, cpu_probe_b.get(), &err)) << err;
    ASSERT_EQ(mm_res.written_paths.size(), 3u);

    BackgroundSlaveServer slave_srv_0;
    BackgroundSlaveServer slave_srv_1;
    ASSERT_TRUE(slave_srv_0.start_from_files(mm_res.written_paths[1], gguf_path, "127.0.0.1", 0, "cpu", &err)) << err;
    ASSERT_TRUE(slave_srv_1.start_from_files(mm_res.written_paths[2], gguf_path, "127.0.0.1", 0, "cpu", &err)) << err;
    ASSERT_GT(slave_srv_0.bound_port(), 0);
    ASSERT_GT(slave_srv_1.bound_port(), 0);

    CompiledRunnerOptions mm_run_opts = run_opts;
    mm_run_opts.slave_endpoint_overrides = {
        "127.0.0.1:" + std::to_string(slave_srv_0.bound_port()),
        "127.0.0.1:" + std::to_string(slave_srv_1.bound_port()),
    };

    CompiledModelRunner mm_runner;
    ASSERT_TRUE(mm_runner.init(mm_res.written_paths[0], gguf_path, mm_run_opts)) << mm_runner.last_error();

    std::vector<float> mm_prefill_logits;
    ASSERT_TRUE(mm_runner.forward_tokens(prompt_tokens, 0, mm_prefill_logits)) << mm_runner.last_error();
    // Default MultiMachine TCP uses IEEE-754 FP16 boundary activation compression (2 B/elem, 50% wire savings)
    EXPECT_LT(max_abs_diff(single_prefill_logits, mm_prefill_logits), 2e-3f);
    EXPECT_EQ(std::max_element(single_prefill_logits.begin(), single_prefill_logits.end()) - single_prefill_logits.begin(),
              std::max_element(mm_prefill_logits.begin(), mm_prefill_logits.end()) - mm_prefill_logits.begin());

    for (size_t s = 0; s < decode_steps.size(); ++s) {
        std::vector<float> lg;
        ASSERT_TRUE(mm_runner.forward_tokens({decode_steps[s]},
                                             static_cast<int>(prompt_tokens.size() + s),
                                             lg)) << mm_runner.last_error();
        EXPECT_LT(max_abs_diff(ref_decode_logits[s], lg), 2e-3f) << "MultiMachine TCP FP16 decode mismatch at step " << s;
        EXPECT_EQ(std::max_element(ref_decode_logits[s].begin(), ref_decode_logits[s].end()) - ref_decode_logits[s].begin(),
                  std::max_element(lg.begin(), lg.end()) - lg.begin());
    }

    // 3b. Backward-compatible FP32 wire mode (LLMOO_RPC_FP32=1) preserves exact <1e-4f parity on same slave servers
#ifndef _WIN32
    ::setenv("LLMOO_RPC_FP32", "1", 1);
    mm_runner.reset_caches();
    std::vector<float> mm_fp32_prefill_logits;
    ASSERT_TRUE(mm_runner.forward_tokens(prompt_tokens, 0, mm_fp32_prefill_logits)) << mm_runner.last_error();
    EXPECT_LT(max_abs_diff(single_prefill_logits, mm_fp32_prefill_logits), 1e-4f);
    for (size_t s = 0; s < decode_steps.size(); ++s) {
        std::vector<float> lg;
        ASSERT_TRUE(mm_runner.forward_tokens({decode_steps[s]},
                                             static_cast<int>(prompt_tokens.size() + s),
                                             lg)) << mm_runner.last_error();
        EXPECT_LT(max_abs_diff(ref_decode_logits[s], lg), 1e-4f) << "MultiMachine TCP FP32 decode mismatch at step " << s;
    }
    ::unsetenv("LLMOO_RPC_FP32");
#endif

    // Verify Master loaded full tokenizer vocab with zero weight tensor loading
    EXPECT_EQ(mm_runner.vocab_size(), 40);
    ASSERT_GT(pm.vocab.tokens.size(), 5u);
    EXPECT_EQ(std::string(mm_runner.decode_token(5).c_str()), pm.vocab.tokens[5]);

    slave_srv_0.stop();
    slave_srv_1.stop();

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(AotDpAndHeterogeneousTest, RooflineGapDiagnosticsDetectionSerializationAndFormatting) {
    const auto dir = make_temp_test_dir("gap_diag");
    const std::string arch = "test_gap_diag_gemma_like";

    // Build a 2-layer Transformer IR with sandwich RMS_NORM, skinny attn_k/v (out_dim=128),
    // large vocab (n_vocab=65536), and final LOGIT_SOFTCAP after LMHead.
    GraphBuilder gb(arch);
    auto k_cache = gb.cached_var("k_cache", 0, DType::F16);
    auto v_cache = gb.cached_var("v_cache", 0, DType::F16);

    Slot x = gb.tokens >> embedding("token_embd.weight");
    gb.for_each_layer(2, [&](int l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        Slot h = x >> rmsnorm(pfx + "attn_norm.weight");
        Slot q = h >> linear(pfx + "attn_q.weight") >> rope_neox();
        Slot k = h >> linear(pfx + "attn_k.weight") >> rope_neox() >> cache_append(k_cache);
        Slot v = h >> linear(pfx + "attn_v.weight") >> cache_append(v_cache);
        Slot a = q >> gqa_attention(k, v) >> linear(pfx + "attn_output.weight") >> rmsnorm(pfx + "post_attn_norm.weight");
        x      = a >> ew_add(x);

        Slot f    = x >> rmsnorm(pfx + "ffn_norm.weight");
        Slot gate = f >> linear(pfx + "ffn_gate.weight");
        Slot up   = f >> linear(pfx + "ffn_up.weight");
        Slot down = up >> geglu(gate) >> linear(pfx + "ffn_down.weight") >> rmsnorm(pfx + "post_ffn_norm.weight");
        x         = down >> ew_add(x);
    });
    x >> rmsnorm("output_norm.weight") >> linear("output.weight") >> scale(1.0f / 30.0f) >> tanh() >> scale(30.0f) >> gb.logits;
    const ModelIR ir = gb.build();

    constexpr int kEmbd  = 1024;
    constexpr int kKvDim = 128;   // Skinny out_dim=128 on 68-SM GPU (128 < 4 * 68 = 272)
    constexpr int kFF    = 4096;
    constexpr int kVocab = 65536; // Large vocab triggering 3 * n_vocab * 4B LOGIT_SOFTCAP traffic

    ModelConfig cfg;
    cfg.set("arch", arch)
        .set("n_layer", 2)
        .set("n_embd", kEmbd)
        .set("n_head", 8)
        .set("n_head_kv", 1)
        .set("head_dim", 128)
        .set("n_ff", kFF)
        .set("n_vocab", kVocab)
        .set("n_ctx", 512)
        .set("rms_eps", 1e-6f)
        .set("rope_base", 10000.0f);

    TensorShapeMap shapes;
    shapes["token_embd.weight"]  = TensorShape{{kEmbd, kVocab}, DType::Q5_0};
    shapes["output_norm.weight"] = TensorShape{{kEmbd},         DType::F32};
    shapes["output.weight"]      = TensorShape{{kEmbd, kVocab}, DType::Q5_0};
    for (int l = 0; l < 2; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        shapes[pfx + "attn_norm.weight"]      = TensorShape{{kEmbd},         DType::F32};
        shapes[pfx + "post_attn_norm.weight"] = TensorShape{{kEmbd},         DType::F32};
        shapes[pfx + "attn_q.weight"]         = TensorShape{{kEmbd, kEmbd},  DType::Q5_0}; // Not in fast_quant_mask!
        shapes[pfx + "attn_k.weight"]         = TensorShape{{kEmbd, kKvDim}, DType::Q5_0}; // Skinny + Q5_0!
        shapes[pfx + "attn_v.weight"]         = TensorShape{{kEmbd, kKvDim}, DType::Q4_K}; // Mixed quant in QKV!
        shapes[pfx + "attn_output.weight"]    = TensorShape{{kEmbd, kEmbd},  DType::Q4_K};
        shapes[pfx + "ffn_norm.weight"]       = TensorShape{{kEmbd},         DType::F32};
        shapes[pfx + "post_ffn_norm.weight"]  = TensorShape{{kEmbd},         DType::F32};
        shapes[pfx + "ffn_gate.weight"]       = TensorShape{{kEmbd, kFF},    DType::Q5_0}; // Mixed quant in Gate+Up!
        shapes[pfx + "ffn_up.weight"]         = TensorShape{{kEmbd, kFF},    DType::Q4_K};
        shapes[pfx + "ffn_down.weight"]       = TensorShape{{kFF, kEmbd},    DType::Q4_K};
    }

    ProbedHardwareProfile hw;
    hw.primary.backend_id                = "cuda";
    hw.primary.device_name               = "Synthetic-Turing-68SM";
    hw.primary.is_unified_memory         = false;
    hw.primary.free_vram_bytes           = 16ULL << 30;
    hw.primary.total_vram_bytes          = 16ULL << 30;
    hw.primary.total_ram_bytes           = 32ULL << 30;
    hw.primary.measured_read_bw_gbps     = 280.0;
    hw.primary.measured_gemm_tflops      = 8.1; // << 0.5 * 65.0 TFLOPS -> COMPUTE_PRECISION_CEILING_GAP
    hw.primary.kernel_launch_overhead_us = 4.0;
    hw.primary.hw_spec                   = {"Synthetic-Turing-68SM", 320.0, 280.0, 65.0, 68, 16ULL << 30};

    auto& caps = hw.primary.target_caps;
    caps.target_name              = "CUDA(Synthetic-Turing,sm_75)";
    caps.compute_major            = 7;
    caps.compute_minor            = 5;
    caps.has_int8_dp4a            = true;
    caps.has_fp16_tensor_core     = true;
    caps.supports_cuda_graph      = false; // Forces unbatched launch floor
    caps.fuse_qkv                 = true;
    caps.fuse_gate_up_swiglu      = true;
    caps.fuse_gate_up_geglu       = true;
    caps.fuse_residual_norm       = true;
    caps.fuse_rope_cache          = true;
    caps.allow_mixed_quant_fusion = false;
    // Deliberately omit Q5_0 from fast_quant_mask!
    caps.fast_quant_mask = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) |
                           dtype_bit(DType::Q4_K) | dtype_bit(DType::Q6_K) |
                           dtype_bit(DType::F16)  | dtype_bit(DType::F32);
    hw.cpu = hw.primary;
    hw.cpu.backend_id = "cpu";

    AotCompileOptions opts;
    opts.mode        = CompileMode::SingleGpu;
    opts.prefill_len = 128;
    opts.decode_ctx  = 64;
    opts.max_ctx     = 512;

    AotCompileResult res;
    std::string err;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res, nullptr, nullptr, &err)) << err;

    const auto& diags = res.primary_artifact.bottleneck_diagnostics;
    ASSERT_FALSE(diags.empty());

    // Verify sorted descending by estimated_loss_us
    for (size_t i = 1; i < diags.size(); ++i) {
        EXPECT_GE(diags[i - 1].estimated_loss_us + 1e-6, diags[i].estimated_loss_us);
    }

    auto find_diag = [&](const std::string& cat) -> const BottleneckDiagnostic* {
        for (const auto& d : diags) {
            if (d.category == cat) return &d;
        }
        return nullptr;
    };

    // 1. MISSING_NATIVE_QUANT_KERNEL (Q5_0 inflating ~2.91x to F16)
    const auto* d_quant = find_diag("MISSING_NATIVE_QUANT_KERNEL");
    ASSERT_NE(d_quant, nullptr);
    EXPECT_FALSE(d_quant->tunable_by_schedule);
    EXPECT_GT(d_quant->affected_ops, 0);
    EXPECT_GT(d_quant->estimated_loss_us, 0.0);
    EXPECT_GT(d_quant->gap_share_pct, 0.0);
    EXPECT_NE(d_quant->summary.find("Q5_0"), std::string::npos);
    EXPECT_NE(d_quant->summary.find("2.91x"), std::string::npos);

    // 2. LOW_SM_OCCUPANCY_SKINNY_GEMV (attn_k / attn_v out_dim=128 on 68-SM GPU)
    const auto* d_skinny = find_diag("LOW_SM_OCCUPANCY_SKINNY_GEMV");
    ASSERT_NE(d_skinny, nullptr);
    EXPECT_FALSE(d_skinny->tunable_by_schedule);
    EXPECT_EQ(d_skinny->phase, "decode");
    EXPECT_GE(d_skinny->affected_ops, 4); // 2 layers * (attn_k + attn_v)
    EXPECT_GT(d_skinny->estimated_loss_us, 0.0);

    // 3. NON_MATMUL_LOGITS_NORM_ATTN (65536-vocab LOGIT_SOFTCAP + sandwich RMS_NORM + Attention)
    const auto* d_nonmm = find_diag("NON_MATMUL_LOGITS_NORM_ATTN");
    ASSERT_NE(d_nonmm, nullptr);
    EXPECT_FALSE(d_nonmm->tunable_by_schedule);
    EXPECT_EQ(d_nonmm->phase, "decode");
    EXPECT_GT(d_nonmm->affected_ops, 0);
    EXPECT_GT(d_nonmm->estimated_loss_us, 0.0);
    EXPECT_NE(d_nonmm->summary.find("LOGIT_SOFTCAP"), std::string::npos);
    EXPECT_NE(d_nonmm->summary.find("65536"), std::string::npos);

    // 4. Additional roofline categories also detected cleanly
    EXPECT_NE(find_diag("PREFILL_DEQUANT_DRAM_AMPLIFICATION"), nullptr);
    EXPECT_NE(find_diag("COMPUTE_PRECISION_CEILING_GAP"), nullptr);
    EXPECT_NE(find_diag("UNFUSED_MULTI_PROJECTION"), nullptr);
    EXPECT_NE(find_diag("KERNEL_LAUNCH_SYNC_FLOOR"), nullptr);
    EXPECT_NE(find_diag("HARDWARE_ROOFLINE_RIDGE_BOUND"), nullptr);

    // 5. Verify compile_log immediately renders the bottleneck diagnostics table
    EXPECT_NE(res.compile_log.find("[Roofline Gap & Unresolvable-by-Schedule Bottlenecks]"), std::string::npos);
    EXPECT_NE(res.compile_log.find("[CODE/HW - NOT TUNABLE BY SCHEDULE]"), std::string::npos);
    EXPECT_NE(res.compile_log.find("MISSING_NATIVE_QUANT_KERNEL"), std::string::npos);
    EXPECT_NE(res.compile_log.find("LOW_SM_OCCUPANCY_SKINNY_GEMV"), std::string::npos);
    EXPECT_NE(res.compile_log.find("NON_MATMUL_LOGITS_NORM_ATTN"), std::string::npos);

    // 6. Populate empirical measured fields and verify LLMOOC01 save/load round-trip
    res.primary_artifact.measured_prefill_tps     = 14500.0;
    res.primary_artifact.measured_decode_tps      = 120.5;
    res.primary_artifact.measured_prefill_eff_pct = 42.3;
    res.primary_artifact.measured_decode_eff_pct  = 31.8;

    const std::string art_path = (dir / "gap_diag.llmooc").string();
    ASSERT_TRUE(save_aot_artifact(res.primary_artifact, art_path, &err)) << err;

    AotArtifact loaded;
    ASSERT_TRUE(load_aot_artifact(art_path, loaded, &err)) << err;
    ASSERT_EQ(loaded.bottleneck_diagnostics.size(), diags.size());
    for (size_t i = 0; i < diags.size(); ++i) {
        EXPECT_EQ(loaded.bottleneck_diagnostics[i].category, diags[i].category);
        EXPECT_EQ(loaded.bottleneck_diagnostics[i].phase, diags[i].phase);
        EXPECT_EQ(loaded.bottleneck_diagnostics[i].tunable_by_schedule, diags[i].tunable_by_schedule);
        EXPECT_EQ(loaded.bottleneck_diagnostics[i].affected_ops, diags[i].affected_ops);
        EXPECT_NEAR(loaded.bottleneck_diagnostics[i].estimated_loss_us, diags[i].estimated_loss_us, 1e-6);
        EXPECT_NEAR(loaded.bottleneck_diagnostics[i].gap_share_pct, diags[i].gap_share_pct, 1e-6);
        EXPECT_EQ(loaded.bottleneck_diagnostics[i].summary, diags[i].summary);
        EXPECT_EQ(loaded.bottleneck_diagnostics[i].code_optimization_hint, diags[i].code_optimization_hint);
    }
    EXPECT_NEAR(loaded.measured_prefill_tps, 14500.0, 1e-6);
    EXPECT_NEAR(loaded.measured_decode_tps, 120.5, 1e-6);
    EXPECT_NEAR(loaded.measured_prefill_eff_pct, 42.3, 1e-6);
    EXPECT_NEAR(loaded.measured_decode_eff_pct, 31.8, 1e-6);

    // 7. Verify format_aot_artifact_info human & JSON output
    const std::string human_info = format_aot_artifact_info(loaded, /*as_json=*/false);
    EXPECT_NE(human_info.find("[Roofline Gap & Unresolvable-by-Schedule Bottlenecks]"), std::string::npos);
    EXPECT_NE(human_info.find("MISSING_NATIVE_QUANT_KERNEL"), std::string::npos);
    EXPECT_NE(human_info.find("LOW_SM_OCCUPANCY_SKINNY_GEMV"), std::string::npos);
    EXPECT_NE(human_info.find("NON_MATMUL_LOGITS_NORM_ATTN"), std::string::npos);
    EXPECT_NE(human_info.find("120.50 tok/s"), std::string::npos);

    const std::string json_info = format_aot_artifact_info(loaded, /*as_json=*/true);
    const auto parsed = nlohmann::json::parse(json_info);
    ASSERT_TRUE(parsed.contains("bottleneck_diagnostics") && parsed.at("bottleneck_diagnostics").is_array());
    ASSERT_EQ(parsed.at("bottleneck_diagnostics").size(), diags.size());
    EXPECT_NEAR(parsed.at("measured_decode_tps").get<double>(), 120.5, 1e-6);
    EXPECT_NEAR(parsed.at("measured_decode_eff_pct").get<double>(), 31.8, 1e-6);

    // 8. Verify backward-compatible JSON deserialization when new fields are absent
    nlohmann::json legacy_j = aot_artifact_to_json(loaded);
    legacy_j.erase("bottleneck_diagnostics");
    legacy_j.erase("measured_prefill_tps");
    legacy_j.erase("measured_decode_tps");
    legacy_j.erase("measured_prefill_eff_pct");
    legacy_j.erase("measured_decode_eff_pct");
    AotArtifact legacy_art;
    ASSERT_TRUE(aot_artifact_from_json(legacy_j, legacy_art, &err)) << err;
    EXPECT_TRUE(legacy_art.bottleneck_diagnostics.empty());
    EXPECT_DOUBLE_EQ(legacy_art.measured_decode_tps, 0.0);

    // 9. Closed-loop verification: adding Q5_0 to fast_quant_mask eliminates MISSING_NATIVE_QUANT_KERNEL!
    hw.primary.target_caps.fast_quant_mask |= dtype_bit(DType::Q5_0);
    AotCompileResult res_fixed;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res_fixed, nullptr, nullptr, &err)) << err;
    bool still_missing_quant = false;
    for (const auto& d : res_fixed.primary_artifact.bottleneck_diagnostics) {
        if (d.category == "MISSING_NATIVE_QUANT_KERNEL") still_missing_quant = true;
    }
    EXPECT_FALSE(still_missing_quant);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(AotDpAndHeterogeneousTest, MultiMachineAsymmetricVramBudgetSplit) {
    // 80-layer model (~48 GiB total weights) split across a 24 GiB slave-0 + large-RAM slave-1
    const std::string arch = "test_mm_asym_80l";
    const ModelIR ir = build_synthetic_transformer_ir(arch, /*n_layers=*/80);

    ModelConfig cfg;
    cfg.set("arch", arch)
        .set("n_layer", 80)
        .set("n_embd", 8192)
        .set("n_head", 64)
        .set("n_head_kv", 8)
        .set("head_dim", 128)
        .set("n_ff", 29568)
        .set("n_vocab", 152064)
        .set("n_ctx", 2048);

    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kGiB = 1024ULL * kMiB;
    TensorShapeMap shapes;
    shapes["token_embd.weight"]  = TensorShape{{8192, 152064}, DType::Q4_K, 700 * kMiB};
    shapes["output_norm.weight"] = TensorShape{{8192},         DType::F32,  32768};
    shapes["output.weight"]      = TensorShape{{8192, 152064}, DType::Q6_K, 980 * kMiB};
    for (int l = 0; l < 80; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        shapes[pfx + "attn_norm.weight"]   = TensorShape{{8192},        DType::F32,  32768};
        shapes[pfx + "attn_q.weight"]      = TensorShape{{8192, 8192},  DType::Q4_K, 36 * kMiB};
        shapes[pfx + "attn_k.weight"]      = TensorShape{{8192, 1024},  DType::Q4_K,  5 * kMiB};
        shapes[pfx + "attn_v.weight"]      = TensorShape{{8192, 1024},  DType::Q4_K,  5 * kMiB};
        shapes[pfx + "attn_output.weight"] = TensorShape{{8192, 8192},  DType::Q4_K, 36 * kMiB};
        shapes[pfx + "ffn_norm.weight"]    = TensorShape{{8192},        DType::F32,  32768};
        shapes[pfx + "ffn_gate.weight"]    = TensorShape{{8192, 29568}, DType::Q4_K, 150 * kMiB};
        shapes[pfx + "ffn_up.weight"]      = TensorShape{{8192, 29568}, DType::Q4_K, 150 * kMiB};
        shapes[pfx + "ffn_down.weight"]    = TensorShape{{29568, 8192}, DType::Q4_K, 150 * kMiB};
    }

    ProbedHardwareProfile hw;
    hw.primary.backend_id            = "rocm";
    hw.primary.device_name           = "Discrete-24GB";
    hw.primary.is_unified_memory     = false;
    hw.primary.free_vram_bytes       = 24ULL * kGiB;
    hw.primary.total_vram_bytes      = 24ULL * kGiB;
    hw.primary.total_ram_bytes       = 32ULL * kGiB;
    hw.primary.measured_read_bw_gbps = 800.0;
    hw.primary.measured_gemm_tflops  = 50.0;
    hw.primary.hw_spec               = {"Discrete-24GB", 890.0, 800.0, 50.0, 96, 24ULL * kGiB};
    hw.cpu = hw.primary;
    hw.cpu.backend_id = "cpu";

    AotCompileOptions opts;
    opts.mode                      = CompileMode::MultiMachine;
    opts.slave_targets             = {"192.168.3.11:19101", "127.0.0.1:19102"};
    opts.max_ctx                   = 2048;
    opts.server_concurrency        = 1;
    opts.vram_budget_bytes         = 19ULL * kGiB;
    opts.vram_safety_reserve_bytes = 512ULL * kMiB;

    AotCompileResult res;
    std::string err;
    ASSERT_TRUE(compile_aot_graph(ir, cfg, shapes, hw, opts, res, nullptr, nullptr, &err)) << err;
    ASSERT_EQ(res.primary_artifact.topology.slaves.size(), 2u);
    const auto& s0 = res.primary_artifact.topology.slaves[0];
    const auto& s1 = res.primary_artifact.topology.slaves[1];
    // slave-0 must fit strictly within its 18.5 GiB usable VRAM budget (~28-33 layers), slave-1 takes the rest!
    EXPECT_LE(s0.weight_bytes + s0.kv_cache_bytes + s0.workspace_bytes, 19ULL * kGiB);
    EXPECT_GE(s0.layer_end - s0.layer_begin + 1, 25);
    EXPECT_LE(s0.layer_end - s0.layer_begin + 1, 35);
    EXPECT_EQ(s0.op_end, s1.op_begin);
    EXPECT_GT(s1.layer_end - s1.layer_begin + 1, 45);
}

TEST(AotDpAndHeterogeneousTest, MultiMachineZeroDownloadTcpWeightStreamingLoopback) {
#ifndef _WIN32
    set_disable_server_proxy(true);
    const auto dir = make_temp_test_dir("mm_zero_download");

    const std::string arch = "test_zero_dl_6l";
    ArchRegistry::instance().register_arch(arch, [arch](const ModelConfig&) {
        return build_synthetic_transformer_ir(arch, /*n_layers=*/6, /*shared_begin=*/2, /*shared_end=*/3);
    });

    const auto pm = create_synthetic_parsed_model(arch, /*n_layers=*/6, /*n_embd=*/32, /*n_head=*/4,
                                                  /*n_head_kv=*/2, /*n_ff=*/64, /*n_vocab=*/40,
                                                  /*max_ctx=*/64, /*shared_begin=*/2, /*shared_end=*/3, /*seed=*/7777);

    std::vector<io::ExportTensorF32> export_tensors;
    for (const auto& rt : pm.tensors) {
        io::ExportTensorF32 et;
        et.name = rt.name;
        et.dims = rt.dims;
        ASSERT_TRUE(io::decode_tensor_f32(rt, et.data));
        export_tensors.push_back(std::move(et));
    }
    const std::string gguf_path = (dir / "zero_dl_6l.gguf").string();
    std::string err;
    ASSERT_TRUE(io::save_model_file(gguf_path, io::ModelFileFormat::GGUF, pm.cfg, pm.vocab, export_tensors, &err)) << err;

    // 1. Reference local model on CPU
    Model ref_model(create_cpu_backend());
    ASSERT_TRUE(ref_model.init(gguf_path.c_str(), 64)) << ref_model.last_error();

    const std::vector<int32_t> prompt_tokens = {1, 4, 11, 18, 25, 33};
    const std::vector<int32_t> decode_steps  = {6, 15, 21, 9};

    std::vector<float> ref_prefill_logits;
    ASSERT_TRUE(ref_model.forward_tokens(prompt_tokens, 0, ref_prefill_logits));
    ASSERT_EQ(ref_prefill_logits.size(), 40u);

    std::vector<std::vector<float>> ref_decode_logits(decode_steps.size());
    for (size_t s = 0; s < decode_steps.size(); ++s) {
        ASSERT_TRUE(ref_model.forward_tokens({decode_steps[s]},
                                             static_cast<int>(prompt_tokens.size() + s),
                                             ref_decode_logits[s]));
    }

    // 2. Compile MultiMachine master + 2 slave artifacts
    AotCompileOptions mm_opts;
    mm_opts.mode              = CompileMode::MultiMachine;
    mm_opts.max_ctx           = 64;
    mm_opts.prefill_len       = 16;
    mm_opts.decode_ctx        = 16;
    mm_opts.preferred_backend = "cpu";
    mm_opts.slave_targets     = {"127.0.0.1:0", "127.0.0.1:0"};
    mm_opts.output_path       = (dir / "zero_dl_mm").string();

    AotCompileResult mm_res;
    auto cpu_probe_b = create_cpu_backend();
    ASSERT_TRUE(compile_aot_model(gguf_path, mm_opts, mm_res, "", nullptr, cpu_probe_b.get(), &err)) << err;
    ASSERT_EQ(mm_res.written_paths.size(), 3u);

    // 3. Start Slave-0 with model_path="" (empty) and Slave-1 with a non-existent path -> BOTH awaiting_weights!
    BackgroundSlaveServer slave_srv_0;
    BackgroundSlaveServer slave_srv_1;
    ASSERT_TRUE(slave_srv_0.start_from_files(mm_res.written_paths[1], "", "127.0.0.1", 0, "cpu", &err)) << err;
    ASSERT_TRUE(slave_srv_1.start_from_files(mm_res.written_paths[2],
                                             (dir / "does_not_exist_on_slave.gguf").string(),
                                             "127.0.0.1", 0, "cpu", &err)) << err;
    ASSERT_GT(slave_srv_0.bound_port(), 0);
    ASSERT_GT(slave_srv_1.bound_port(), 0);

    EXPECT_TRUE(slave_srv_0.is_awaiting_weights());
    EXPECT_TRUE(slave_srv_1.is_awaiting_weights());
    EXPECT_EQ(slave_srv_0.runtime_stats().loaded_weight_count, 0u);
    EXPECT_EQ(slave_srv_0.runtime_stats().loaded_weight_bytes, 0u);
    EXPECT_EQ(slave_srv_1.runtime_stats().loaded_weight_count, 0u);
    EXPECT_EQ(slave_srv_1.runtime_stats().loaded_weight_bytes, 0u);

    // 4. Master connects -> detects loaded_weight_count == 0 -> streams ONLY each slave's shard over TCP!
    CompiledRunnerOptions mm_run_opts;
    mm_run_opts.preferred_backend = "cpu";
    mm_run_opts.slave_endpoint_overrides = {
        "127.0.0.1:" + std::to_string(slave_srv_0.bound_port()),
        "127.0.0.1:" + std::to_string(slave_srv_1.bound_port()),
    };

    CompiledModelRunner mm_runner;
    ASSERT_TRUE(mm_runner.init(mm_res.written_paths[0], gguf_path, mm_run_opts)) << mm_runner.last_error();

    EXPECT_FALSE(slave_srv_0.is_awaiting_weights());
    EXPECT_FALSE(slave_srv_1.is_awaiting_weights());

    const auto sstats = mm_runner.slave_runtime_stats();
    ASSERT_EQ(sstats.size(), 2u);
    EXPECT_GT(sstats[0].loaded_weight_count, 0u);
    EXPECT_GT(sstats[1].loaded_weight_count, 0u);
    EXPECT_LT(sstats[0].loaded_weight_count, pm.tensors.size());
    EXPECT_LT(sstats[1].loaded_weight_count, pm.tensors.size());
    // Layers [2,3] share 9 tensors; if the DP split cuts between layer 2 and layer 3, both shards load those 9 shared tensors.
    EXPECT_GE(sstats[0].loaded_weight_count + sstats[1].loaded_weight_count, pm.tensors.size());
    EXPECT_LE(sstats[0].loaded_weight_count + sstats[1].loaded_weight_count, pm.tensors.size() + 12u);
    EXPECT_GT(sstats[0].loaded_weight_bytes, 0u);
    EXPECT_GT(sstats[1].loaded_weight_bytes, 0u);

    // 5. Verify bit-exact logits & identical greedy tokens under FP32 wire mode!
    ::setenv("LLMOO_RPC_FP32", "1", 1);
    std::vector<float> mm_prefill_logits;
    ASSERT_TRUE(mm_runner.forward_tokens(prompt_tokens, 0, mm_prefill_logits)) << mm_runner.last_error();
    EXPECT_LT(max_abs_diff(ref_prefill_logits, mm_prefill_logits), 1e-5f);
    EXPECT_EQ(std::max_element(ref_prefill_logits.begin(), ref_prefill_logits.end()) - ref_prefill_logits.begin(),
              std::max_element(mm_prefill_logits.begin(), mm_prefill_logits.end()) - mm_prefill_logits.begin());

    for (size_t s = 0; s < decode_steps.size(); ++s) {
        std::vector<float> lg;
        ASSERT_TRUE(mm_runner.forward_tokens({decode_steps[s]},
                                             static_cast<int>(prompt_tokens.size() + s),
                                             lg)) << mm_runner.last_error();
        EXPECT_LT(max_abs_diff(ref_decode_logits[s], lg), 1e-5f) << "Zero-download decode mismatch at step " << s;
        EXPECT_EQ(std::max_element(ref_decode_logits[s].begin(), ref_decode_logits[s].end()) - ref_decode_logits[s].begin(),
                  std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
    ::unsetenv("LLMOO_RPC_FP32");

    slave_srv_0.stop();
    slave_srv_1.stop();

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
#endif
}

} // namespace
} // namespace llmoo
