// 底层算子目录 + 编译期自动择优（Pass 7）单元测试
#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/kernel_tuner.hpp"
#include "llmoo/ir/pass.hpp"

#include "../src/backend/plugins/plugin_bridge_common.hpp"

#include <gtest/gtest.h>

#include <climits>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace llmoo;

namespace {

// tokens -> embedding -> linear(q) / linear(o) -> logits，权重 Q8_0
CompiledIR make_two_linear_ir(TargetCapabilities caps = {}) {
    constexpr int K = 256, N = 512, V = 16;
    TensorShapeMap shapes;
    shapes["emb.weight"] = TensorShape{{K, V}, DType::F32, 0};
    shapes["a.weight"]   = TensorShape{{K, N}, DType::Q8_0, 0};
    shapes["b.weight"]   = TensorShape{{N, V}, DType::Q4_K, 0};
    GraphBuilder g("kt_test");
    Slot x = g.tokens >> embedding("emb.weight");
    Slot h = x >> linear("a.weight");
    h >> linear("b.weight") >> g.logits;
    g.ir.output_feature_dim = V;
    ModelConfig cfg;
    cfg.set("n_ctx", 64).set("n_vocab", V).set("n_embd", K);
    caps.fuse_qkv             = false;
    caps.fuse_parallel_linear = false;
    caps.fuse_linear_residual = false;
    CompiledIR c;
    std::string err;
    EXPECT_TRUE(compile_ir(g.build(), cfg, shapes, caps, c, &err)) << err;
    return c;
}

std::vector<KernelVariantDesc> test_catalog() {
    const uint32_t lin = kernel_op_class_bit(KernelOpClass::Linear);
    return {
        KernelVariantDesc{"t.fast_gemv", lin, dtype_bit(DType::Q8_0), 1, 1, 32},
        KernelVariantDesc{"t.tile", lin, dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_K), 2, INT_MAX, 32},
        KernelVariantDesc{"t.noise", lin, 0, 1, INT_MAX, 1},
    };
}

} // namespace

TEST(KernelSelectTest, VariantApplicabilityAndChoiceLookup) {
    const auto cat = test_catalog();
    EXPECT_TRUE(cat[0].applies(KernelOpClass::Linear, DType::Q8_0, 1, 256));
    EXPECT_FALSE(cat[0].applies(KernelOpClass::Linear, DType::Q8_0, 2, 256));   // M 超出范围
    EXPECT_FALSE(cat[0].applies(KernelOpClass::Linear, DType::Q4_K, 1, 256));   // dtype 不匹配
    EXPECT_FALSE(cat[0].applies(KernelOpClass::Linear, DType::Q8_0, 1, 250));   // K 未对齐
    EXPECT_FALSE(cat[0].applies(KernelOpClass::GateUp, DType::Q8_0, 1, 256));   // 类别不匹配
    EXPECT_TRUE(cat[2].applies(KernelOpClass::Linear, DType::F16, 7, 3));        // dtype_mask=0 表示任意

    std::vector<KernelChoice> ch{{1, "a"}, {45, ""}, {INT_MAX, "c"}};
    ASSERT_NE(select_kernel_choice(ch, 1), nullptr);
    EXPECT_EQ(*select_kernel_choice(ch, 1), "a");
    EXPECT_EQ(select_kernel_choice(ch, 16), nullptr); // 空 id -> 默认启发式
    ASSERT_NE(select_kernel_choice(ch, 512), nullptr);
    EXPECT_EQ(*select_kernel_choice(ch, 512), "c");
}

TEST(KernelSelectTest, SelectionPicksMeasuredWinnerOnlyAboveGainThreshold) {
    CompiledIR c   = make_two_linear_ir();
    const auto cat = test_catalog();

    LinearShapeKey sa, sb;
    int            lin_steps = 0;
    for (const auto& st : c.exec_plan) {
        LinearShapeKey k;
        if (!kernel_shape_for_step(c, st, k)) continue;
        (lin_steps == 0 ? sa : sb) = k;
        ++lin_steps;
    }
    ASSERT_EQ(lin_steps, 2);
    EXPECT_EQ(sa.dtype, DType::Q8_0);
    EXPECT_EQ(sa.K, 256);
    ASSERT_EQ(sa.N.size(), 1u);
    EXPECT_EQ(sa.N[0], 512);
    EXPECT_EQ(sb.dtype, DType::Q4_K);

    const auto shapes = collect_tunable_linear_shapes(c, cat);
    EXPECT_EQ(shapes.size(), 2u);

    KernelTuneCache cache;
    // shape a: M=1 -> fast_gemv 快 20%（采用）；M=16 -> tile 快 1%（低于 5% 阈值，不采用）；
    //          M=128/512 -> tile 快 30%（采用，且两个桶合并）；noise 永远更慢
    for (int m : {1, 16, 128, 512}) cache.put(KernelTuneCache::kDefaultId, sa, m, 100.0);
    cache.put("t.fast_gemv", sa, 1, 80.0);
    cache.put("t.tile", sa, 16, 99.0);
    cache.put("t.tile", sa, 128, 70.0);
    cache.put("t.tile", sa, 512, 70.0);
    for (int m : {1, 16, 128, 512}) cache.put("t.noise", sa, m, 150.0);
    // shape b：没有任何候选更快 -> 不标注
    for (int m : {1, 16, 128, 512}) cache.put(KernelTuneCache::kDefaultId, sb, m, 50.0);
    for (int m : {16, 128, 512}) cache.put("t.tile", sb, m, 60.0);

    const int n = select_kernels_from_cache(c, cat, cache);
    EXPECT_EQ(n, 1);
    const FusedExecStep* annotated = nullptr;
    for (const auto& st : c.exec_plan) {
        if (!st.kernel_choices.empty()) annotated = &st;
    }
    ASSERT_NE(annotated, nullptr);
    ASSERT_NE(annotated->kernel_for(1), nullptr);
    EXPECT_EQ(*annotated->kernel_for(1), "t.fast_gemv");
    EXPECT_EQ(annotated->kernel_for(16), nullptr);
    ASSERT_NE(annotated->kernel_for(100), nullptr);
    EXPECT_EQ(*annotated->kernel_for(100), "t.tile");
    ASSERT_NE(annotated->kernel_for(4096), nullptr);
    EXPECT_EQ(*annotated->kernel_for(4096), "t.tile");
    EXPECT_EQ(annotated->kernel_choices.back().m_max, INT_MAX);

    // 空缓存 -> 所有选择被清空（零回退）
    KernelTuneCache empty;
    EXPECT_EQ(select_kernels_from_cache(c, cat, empty), 0);
    for (const auto& st : c.exec_plan) EXPECT_TRUE(st.kernel_choices.empty());
}

TEST(KernelSelectTest, TuneCacheRoundTripAndFingerprint) {
    const auto dir = std::filesystem::temp_directory_path() / "llmoo_kt_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "cache.json").string();

    LinearShapeKey s{KernelOpClass::QKV, DType::Q8_0, 896, {896, 128, 128}};
    EXPECT_EQ(s.tag(), "qkv|Q8_0|896|896,128,128");

    KernelTuneCache a;
    a.fingerprint = "fp1";
    a.put("default", s, 16, 12.5);
    a.put("x", s, 16, -1.0);
    ASSERT_TRUE(a.save(path));

    KernelTuneCache b;
    b.fingerprint = "fp1";
    ASSERT_TRUE(b.load(path));
    ASSERT_TRUE(b.get("default", s, 16).has_value());
    EXPECT_DOUBLE_EQ(*b.get("default", s, 16), 12.5);
    EXPECT_TRUE(b.has("x", s, 16));
    EXPECT_FALSE(b.get("x", s, 16).has_value()); // 负值 = 已尝试不可用

    KernelTuneCache other;
    other.fingerprint = "fp2";
    EXPECT_FALSE(other.load(path)); // 指纹不同的缓存不得复用

    TargetCapabilities caps;
    caps.kernel_catalog = test_catalog();
    HardwareSpec hw;
    hw.device_name = "dev";
    const std::string f1 = KernelTuneCache::device_fingerprint("cpu", caps, hw);
    caps.kernel_catalog.pop_back();
    EXPECT_NE(f1, KernelTuneCache::device_fingerprint("cpu", caps, hw)); // 目录变化 -> 缓存失效
    std::filesystem::remove_all(dir);
}

TEST(KernelSelectTest, PluginCodecCarriesCatalogAndChoicesAndHashChanges) {
    TargetCapabilities caps;
    caps.kernel_catalog = test_catalog();
    CompiledIR c        = make_two_linear_ir(caps);
    const uint64_t h0   = plugin_codec::hash_compiled_ir(c);
    ASSERT_FALSE(c.exec_plan.empty());
    c.exec_plan.back().kernel_choices = {{1, "t.fast_gemv"}, {INT_MAX, ""}};
    const uint64_t h1 = plugin_codec::hash_compiled_ir(c);
    EXPECT_NE(h0, h1); // 选择变化必须使插件侧 IR 缓存失效

    const std::string js = plugin_codec::serialize_compiled_ir(c);
    CompiledIR        rt = plugin_codec::deserialize_compiled_ir(js.data(), js.size());
    ASSERT_EQ(rt.exec_plan.size(), c.exec_plan.size());
    EXPECT_EQ(rt.exec_plan.back().kernel_choices, c.exec_plan.back().kernel_choices);
    ASSERT_EQ(rt.target_caps.kernel_catalog.size(), caps.kernel_catalog.size());
    EXPECT_EQ(rt.target_caps.kernel_catalog[1].id, "t.tile");
    EXPECT_EQ(rt.target_caps.kernel_catalog[0].m_max, 1);
    EXPECT_EQ(plugin_codec::hash_compiled_ir(rt), h1);
}

TEST(KernelSelectTest, CpuBackendDeclaresCatalogAndAutotunesThroughExecute) {
    auto be = create_cpu_backend();
    ASSERT_TRUE(be);
    const TargetCapabilities caps = be->capabilities();
    ASSERT_FALSE(caps.kernel_catalog.empty());
    bool has_q8dot = false, has_rowdot = false;
    for (const auto& d : caps.kernel_catalog) {
        has_q8dot  = has_q8dot || d.id == "cpu.q8dot";
        has_rowdot = has_rowdot || d.id == "cpu.rowdot";
    }
    EXPECT_TRUE(has_q8dot);
    EXPECT_TRUE(has_rowdot);

    KernelTuneOptions opts;
    opts.m_points         = {1, 8};
    opts.rep_budget_bytes = 1u << 20;
    opts.max_reps         = 4;
    opts.target_ms        = 1.0;
    opts.min_iters        = 2;
    opts.max_iters        = 3;

    std::vector<LinearShapeKey> shapes{
        LinearShapeKey{KernelOpClass::Linear, DType::Q8_0, 128, {96}},
        LinearShapeKey{KernelOpClass::GateUp, DType::Q8_0, 128, {64}},
        LinearShapeKey{KernelOpClass::QKV, DType::Q8_0, 128, {64, 32, 32}},
    };
    KernelTuneCache cache;
    std::string     log;
    const int written = autotune_linear_kernels(*be, shapes, caps.kernel_catalog, cache, opts, &log);
    EXPECT_GT(written, 0) << log;
    for (const auto& s : shapes) {
        for (int m : opts.m_points) {
            EXPECT_TRUE(cache.get(KernelTuneCache::kDefaultId, s, m).has_value()) << s.tag() << " M=" << m << "\n" << log;
            EXPECT_TRUE(cache.has("cpu.q8dot", s, m)) << s.tag();
        }
    }
    EXPECT_TRUE(cache.get("cpu.rowdot", shapes[0], 1).has_value()) << log;
    EXPECT_FALSE(cache.has("cpu.rowdot", shapes[1], 1)); // rowdot 仅声明 Linear 类别
}
