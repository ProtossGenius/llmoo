#include "llmoo/llmoo.hpp"
#include "llmoo/core/json.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/dp_compiler.hpp"
#include "llmoo/ir/hw_prober.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/opt/hot_optimizer.hpp"
#include "llmoo/opt/mcp_opt_server.hpp"
#include "llmoo/opt/stress_workload.hpp"
#include "llmoo/server/model_pool.hpp"
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

std::string source_path(const char* rel) {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / rel).string();
#else
    return std::string(rel);
#endif
}

bool is_valid_utf8(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 0;
        if ((c & 0x80u) == 0) len = 1;
        else if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        else return false;
        if (i + len > s.size()) return false;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) return false;
        }
        i += len;
    }
    return true;
}

std::filesystem::path make_temp_dir(const char* tag) {
    namespace fs = std::filesystem;
    int pid = 0;
#ifndef _WIN32
    pid = static_cast<int>(::getpid());
#endif
    fs::path d = fs::temp_directory_path() / (std::string("llmoo_opt_test_") + tag + "_" + std::to_string(pid));
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
    return d;
}

} // namespace

// =============================================================================
// 1. Sample-Free Novel Slicer: Unique + Overlapping Repeated-Prefix Slices
// =============================================================================
TEST(OptModesAndMcpTest, SampleFreeNovelSlicerUniqueAndOverlappingPrefix) {
    const std::string novel_path = source_path("tests/fixtures/sample_novel.txt");
    ASSERT_TRUE(std::filesystem::exists(novel_path)) << "Missing fixture: " << novel_path;

    const auto file_bytes = std::filesystem::file_size(novel_path);
    EXPECT_GE(file_bytes, 15000u);
    EXPECT_LE(file_bytes, 30000u);

    llmoo::opt::NovelStressOptions nopts;
    nopts.total_requests      = 12;
    nopts.overlap_ratio       = 0.5;
    nopts.window_overlap_frac = 0.65;
    nopts.max_tokens          = 16;

    auto wl = llmoo::opt::build_novel_stress_workload(novel_path, nopts);
    ASSERT_EQ(wl.requests.size(), 12u);
    EXPECT_EQ(wl.unique_count, 6);
    EXPECT_EQ(wl.overlap_prefix_count, 6);

    std::set<std::string> unique_prompts;
    std::vector<const llmoo::opt::StressRequest*> overlap_reqs;

    for (const auto& r : wl.requests) {
        EXPECT_FALSE(r.prompt.empty());
        EXPECT_TRUE(is_valid_utf8(r.prompt)) << "UTF-8 split corrupted multibyte Chinese text";
        if (r.category == "unique") {
            EXPECT_TRUE(r.shared_prefix.empty());
            unique_prompts.insert(r.prompt);
        } else if (r.category == "overlap_prefix") {
            EXPECT_FALSE(r.shared_prefix.empty());
            EXPECT_EQ(r.prompt.rfind(r.shared_prefix, 0), 0u);
            overlap_reqs.push_back(&r);
        } else {
            FAIL() << "Unexpected category: " << r.category;
        }
    }

    // All unique chunks must be genuinely distinct
    EXPECT_EQ(unique_prompts.size(), 6u);

    // All overlapping chunks must share the EXACT same leading chapter prefix AND have 50%..75% sliding overlap
    ASSERT_EQ(overlap_reqs.size(), 6u);
    const std::string& common_prefix = overlap_reqs[0]->shared_prefix;
    EXPECT_GE(common_prefix.size(), 160u);
    for (size_t i = 0; i < overlap_reqs.size(); ++i) {
        EXPECT_EQ(overlap_reqs[i]->shared_prefix, common_prefix);
        if (i > 0) {
            EXPECT_GE(overlap_reqs[i]->overlap_fraction, 0.50);
            EXPECT_LE(overlap_reqs[i]->overlap_fraction, 0.75);
        }
    }
}

// =============================================================================
// 2. `llmoo server --record <trace.jsonl>` Schema + `/api/v1/record/{status,toggle}`
//    + Recorded Trace Loader + Multi-Threaded Stress Runner
// =============================================================================
TEST(OptModesAndMcpTest, ServerTraceRecorderJsonlSchemaToggleAndStressReplay) {
    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    ASSERT_TRUE(std::filesystem::exists(model_path));

    const auto tmp_dir = make_temp_dir("record");
    const std::string trace_path = (tmp_dir / "server_trace.jsonl").string();

    llmoo::set_disable_server_proxy(true);
    llmoo::ServerModelPool pool(/*default_ttl_seconds=*/600, /*start_sweeper=*/false);
    llmoo::ModelLoadRequest lreq;
    lreq.model_path = model_path;
    lreq.max_ctx    = 128;
    std::string loaded_id;
    bool reused = false;
    std::string lerr;
    ASSERT_TRUE(pool.load_model(lreq, loaded_id, reused, &lerr)) << lerr;

    llmoo::RequestTraceRecorder recorder(trace_path, /*enabled=*/true);
    httplib::Server svr;
    llmoo::register_server_pool_routes(svr, pool, &recorder);
    const int port = svr.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });

    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(30, 0);

    // 1. Check GET /api/v1/record/status
    {
        auto r = cli.Get("/api/v1/record/status");
        ASSERT_TRUE(r != nullptr && r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        EXPECT_TRUE(j.at("enabled").get<bool>());
        EXPECT_EQ(j.at("path").get<std::string>(), trace_path);
        EXPECT_EQ(j.at("recorded_count").get<uint64_t>(), 0u);
    }

    // 2. Fire requests across all 3 endpoints: /v1/completions, /v1/chat/completions, /v1/responses
    {
        auto r1 = cli.Post("/v1/completions",
                           R"({"prompt":"Once upon a time in Qinglan","max_tokens":6,"temperature":0.0,"top_p":0.95,"stream":false})",
                           "application/json");
        ASSERT_TRUE(r1 != nullptr && r1->status == 200) << (r1 ? r1->body : "null");

        auto r2 = cli.Post("/v1/chat/completions",
                           R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello starport"}],"max_tokens":6,"temperature":0.2,"top_p":0.9,"stream":false})",
                           "application/json");
        ASSERT_TRUE(r2 != nullptr && r2->status == 200) << (r2 ? r2->body : "null");

        auto r3 = cli.Post("/v1/responses",
                           R"({"input":"Explain the tide table.","max_output_tokens":6,"temperature":0.0,"top_p":1.0,"stream":false})",
                           "application/json");
        ASSERT_TRUE(r3 != nullptr && r3->status == 200) << (r3 ? r3->body : "null");
    }

    // 3. Toggle recording OFF via POST /api/v1/record/toggle -> next request MUST NOT be recorded!
    {
        auto rt = cli.Post("/api/v1/record/toggle", R"({"enabled":false})", "application/json");
        ASSERT_TRUE(rt != nullptr && rt->status == 200);
        auto tj = nlohmann::json::parse(rt->body);
        EXPECT_TRUE(tj.at("ok").get<bool>());
        EXPECT_FALSE(tj.at("enabled").get<bool>());
        EXPECT_EQ(tj.at("recorded_count").get<uint64_t>(), 3u);

        auto r4 = cli.Post("/v1/completions",
                           R"({"prompt":"Should NOT be recorded","max_tokens":4})",
                           "application/json");
        ASSERT_TRUE(r4 != nullptr && r4->status == 200);

        auto rs = cli.Get("/api/v1/record/status");
        ASSERT_TRUE(rs != nullptr && rs->status == 200);
        EXPECT_EQ(nlohmann::json::parse(rs->body).at("recorded_count").get<uint64_t>(), 3u);
    }

    svr.stop();
    srv_thread.join();

    // 4. Validate JSONL schema on disk
    std::ifstream ifs(trace_path);
    ASSERT_TRUE(ifs.is_open());
    std::vector<nlohmann::json> records;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        records.push_back(nlohmann::json::parse(line));
    }
    ASSERT_EQ(records.size(), 3u);

    const std::vector<std::string> expected_endpoints = {
        "/v1/completions", "/v1/chat/completions", "/v1/responses"
    };
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& rec = records[i];
        EXPECT_TRUE(rec.contains("t_offset_ms") && rec["t_offset_ms"].is_number_integer());
        EXPECT_EQ(rec.at("endpoint").get<std::string>(), expected_endpoints[i]);
        EXPECT_TRUE(rec.contains("prompt") && rec["prompt"].is_string() && !rec["prompt"].get<std::string>().empty());
        EXPECT_TRUE(rec.contains("messages") && rec["messages"].is_array());
        EXPECT_EQ(rec.at("max_tokens").get<int>(), 6);
        EXPECT_TRUE(rec.contains("temperature") && rec["temperature"].is_number());
        EXPECT_TRUE(rec.contains("top_p") && rec["top_p"].is_number());
        EXPECT_TRUE(rec.contains("stream") && rec["stream"].is_boolean());
        EXPECT_GE(rec.at("active_inflight").get<int>(), 1);
        EXPECT_EQ(rec.at("max_ctx").get<int>(), 128);
    }

    // 5. Load recorded trace and drive multi-threaded stress runner
    llmoo::opt::StressWorkload wl;
    std::string werr;
    ASSERT_TRUE(llmoo::opt::load_recorded_workload(trace_path, wl, &werr)) << werr;
    ASSERT_EQ(wl.requests.size(), 3u);
    EXPECT_EQ(wl.recorded_count, 3);

    llmoo::Model model;
    ASSERT_TRUE(model.init(model_path.c_str(), 128));
    llmoo::opt::StressRunOptions sopts;
    sopts.concurrency    = 2;
    sopts.max_ctx        = 128;
    sopts.kv_pages       = 64;
    sopts.page_size      = 8;
    sopts.kv_dtype       = llmoo::DType::F16;
    sopts.max_tokens_cap = 6;

    auto metrics = llmoo::opt::run_stress_workload(model, wl, sopts);
    EXPECT_EQ(metrics.succeeded_requests, 3);
    EXPECT_EQ(metrics.failed_requests, 0);
    EXPECT_GT(metrics.aggregate_prefill_tps, 0.0);
    EXPECT_GT(metrics.aggregate_decode_tps, 0.0);
    EXPECT_GE(metrics.p95_latency_ms, metrics.p50_latency_ms);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

// =============================================================================
// 3. Graph Degradation Assertion Catching Synthetic Q5_0 -> F16 Silent Fallback
// =============================================================================
TEST(OptModesAndMcpTest, DegradationAssertionCatchesSyntheticQ50ToF16Fallback) {
    llmoo::CompiledPhasePlan plan;
    plan.phase_name = "decode";

    llmoo::PlannedStepMeta s0;
    s0.step_idx              = 0;
    s0.op_begin              = 12;
    s0.op_end                = 13;
    s0.kind                  = llmoo::FusedStepKind::SingleOp;
    s0.primary_weight        = "blk.3.attn_q.weight";
    s0.expected_weight_dtype = llmoo::DType::Q5_0;
    s0.estimated_latency_us  = 40.0;

    llmoo::PlannedStepMeta s1;
    s1.step_idx              = 1;
    s1.op_begin              = 18;
    s1.op_end                = 21;
    s1.kind                  = llmoo::FusedStepKind::FusedGateUpGeGLU;
    s1.primary_weight        = "blk.3.ffn_gate.weight";
    s1.expected_weight_dtype = llmoo::DType::Q4_K;
    s1.estimated_latency_us  = 80.0;

    plan.step_meta = {s0, s1};

    // (a) Clean telemetry matching planned Q5_0 & fused Q4_K -> PASS
    {
        std::vector<llmoo::OpTelemetryEntry> clean = {
            {0, 12, 13, "SingleOp", "blk.3.attn_q.weight", llmoo::DType::Q5_0, llmoo::DType::Q5_0, true, 42.0, 220000},
            {1, 18, 21, "FusedGateUpGeGLU", "blk.3.ffn_gate.weight", llmoo::DType::Q4_K, llmoo::DType::Q4_K, true, 85.0, 400000},
        };
        auto rep = llmoo::opt::assert_no_dtype_degradation(plan, clean);
        EXPECT_TRUE(rep.passed);
        EXPECT_EQ(rep.dtype_degradation_count, 0);
        EXPECT_EQ(rep.unfused_fallback_count, 0);
        EXPECT_TRUE(rep.findings.empty());
    }

    // (b) Synthetic Q5_0 -> F16 silent fallback + unfused slow fallback -> FAIL with exact op/tensor/slowdown
    {
        std::vector<llmoo::OpTelemetryEntry> degraded = {
            {0, 12, 13, "SingleOp", "blk.3.attn_q.weight", llmoo::DType::Q5_0, llmoo::DType::F16, true, 140.0, 640000},
            {1, 18, 21, "SingleOp", "blk.3.ffn_gate.weight", llmoo::DType::Q4_K, llmoo::DType::Q4_K, false, 240.0, 400000},
        };
        auto rep = llmoo::opt::assert_no_dtype_degradation(plan, degraded);
        EXPECT_FALSE(rep.passed);
        EXPECT_EQ(rep.dtype_degradation_count, 1);
        EXPECT_EQ(rep.unfused_fallback_count, 1);
        ASSERT_EQ(rep.findings.size(), 2u);

        const auto& f0 = rep.findings[0];
        EXPECT_EQ(f0.kind, llmoo::opt::DegradationKind::DtypeDegradation);
        EXPECT_EQ(f0.op_begin, 12);
        EXPECT_EQ(f0.op_end, 13);
        EXPECT_EQ(f0.tensor_name, "blk.3.attn_q.weight");
        EXPECT_EQ(f0.planned_dtype, llmoo::DType::Q5_0);
        EXPECT_EQ(f0.executed_dtype, llmoo::DType::F16);
        EXPECT_NEAR(f0.slowdown_ratio, 3.5, 0.05);
        EXPECT_NE(f0.message.find("Q5_0"), std::string::npos);
        EXPECT_NE(f0.message.find("F16"), std::string::npos);
        EXPECT_NE(f0.message.find("blk.3.attn_q.weight"), std::string::npos);

        const auto& f1 = rep.findings[1];
        EXPECT_EQ(f1.kind, llmoo::opt::DegradationKind::UnfusedSlowFallback);
        EXPECT_EQ(f1.op_begin, 18);
        EXPECT_EQ(f1.op_end, 21);
        EXPECT_EQ(f1.tensor_name, "blk.3.ffn_gate.weight");
    }
}

// =============================================================================
// 4. All 4 `-Opt=hot` Stopping Criteria + Zero-Regression Guard
// =============================================================================
TEST(OptModesAndMcpTest, HotOptFourStoppingCriteriaAndZeroRegressionGuard) {
    // Baseline non-stopped state
    llmoo::opt::HotStopCheckInput base;
    base.round_index              = 1;
    base.max_rounds               = 8;
    base.has_degraded_or_opt_ops  = true;
    base.measured_prefill_tps     = 6000.0;
    base.measured_decode_tps      = 350.0;
    base.theo_prefill_tps         = 10000.0; // 40% gap
    base.theo_decode_tps          = 500.0;   // 30% gap
    base.target_gap_pct           = 12.0;
    base.consecutive_low_gain     = 1;
    base.low_gain_rounds_required = 2;
    base.prev_plan_hash           = "hash_r0";
    base.curr_plan_hash           = "hash_r1";
    EXPECT_EQ(llmoo::opt::evaluate_hot_stop_condition(base), llmoo::opt::HotStopReason::NotStopped);

    // Criterion (1): No degraded/optimizable ops left
    {
        auto in = base;
        in.has_degraded_or_opt_ops = false;
        EXPECT_EQ(llmoo::opt::evaluate_hot_stop_condition(in), llmoo::opt::HotStopReason::NoDegradedOpsLeft);
    }

    // Criterion (2): Measured throughput within target_gap_pct (default 12%) of theoretical wall
    {
        auto in = base;
        in.measured_prefill_tps = 9000.0; // 10% gap <= 12%
        in.measured_decode_tps  = 445.0;  // 11% gap <= 12%
        EXPECT_EQ(llmoo::opt::evaluate_hot_stop_condition(in), llmoo::opt::HotStopReason::WithinTheoreticalWall);
    }

    // Criterion (3): < 1.5% gain for 2 consecutive rounds
    {
        auto in = base;
        in.consecutive_low_gain = 2;
        EXPECT_EQ(llmoo::opt::evaluate_hot_stop_condition(in), llmoo::opt::HotStopReason::DiminishingReturns);
    }

    // Criterion (4): Graph plan hash unchanged (fixed-point)
    {
        auto in = base;
        in.prev_plan_hash = "same_plan_hash_abc";
        in.curr_plan_hash = "same_plan_hash_abc";
        EXPECT_EQ(llmoo::opt::evaluate_hot_stop_condition(in), llmoo::opt::HotStopReason::FixedPointPlanHash);
    }

    // Zero-Regression Guard
    EXPECT_TRUE(llmoo::opt::is_regression_vs_best(11500.0, 500.0, 12514.0, 490.0, 0.5));  // Prefill regressed
    EXPECT_TRUE(llmoo::opt::is_regression_vs_best(13000.0, 460.0, 12514.0, 490.0, 0.5));  // Decode regressed
    EXPECT_FALSE(llmoo::opt::is_regression_vs_best(13100.0, 495.0, 12514.0, 490.0, 0.5)); // Both improved
}

// =============================================================================
// 5. Interactive Multi-Thread Prompt Default Handling
// =============================================================================
TEST(OptModesAndMcpTest, InteractiveMultithreadPromptDefaultsAndOverrides) {
    // (a) Empty Enter accepts hardware defaults (Y, hw_default_threads, concurrency=4)
    {
        std::istringstream in("\n\n");
        std::ostringstream out;
        auto r = llmoo::opt::prompt_multithread_compile_config(in, out, /*hw_default_threads=*/8, /*default_concurrency=*/4, false);
        EXPECT_TRUE(r.prompted);
        EXPECT_TRUE(r.multithread);
        EXPECT_EQ(r.cpu_threads, 8);
        EXPECT_EQ(r.server_concurrency, 4);
        EXPECT_NE(out.str().find("Enable multi-threaded optimization? [Y/n]"), std::string::npos);
        EXPECT_NE(out.str().find("CPU threads (default: 8)"), std::string::npos);
    }

    // (b) Explicit "n" disables multi-threading
    {
        std::istringstream in("n\n");
        std::ostringstream out;
        auto r = llmoo::opt::prompt_multithread_compile_config(in, out, 8, 4, false);
        EXPECT_TRUE(r.prompted);
        EXPECT_FALSE(r.multithread);
        EXPECT_EQ(r.cpu_threads, 1);
        EXPECT_EQ(r.server_concurrency, 1);
    }

    // (c) Explicit "y" + custom threads & concurrency
    {
        std::istringstream in("y\n6 12\n");
        std::ostringstream out;
        auto r = llmoo::opt::prompt_multithread_compile_config(in, out, 8, 4, false);
        EXPECT_TRUE(r.prompted);
        EXPECT_TRUE(r.multithread);
        EXPECT_EQ(r.cpu_threads, 6);
        EXPECT_EQ(r.server_concurrency, 12);
    }

    // (d) --yes bypasses interactive input and uses defaults
    {
        std::istringstream in("n\n");
        std::ostringstream out;
        auto r = llmoo::opt::prompt_multithread_compile_config(in, out, 6, 4, /*assume_yes=*/true);
        EXPECT_FALSE(r.prompted);
        EXPECT_TRUE(r.multithread);
        EXPECT_EQ(r.cpu_threads, 6);
        EXPECT_EQ(r.server_concurrency, 4);
    }

    // (e) Non-TTY immediate EOF safely falls back to defaults without blocking
    {
        std::istringstream in("");
        std::ostringstream out;
        auto r = llmoo::opt::prompt_multithread_compile_config(in, out, 10, 4, false);
        EXPECT_TRUE(r.prompted);
        EXPECT_TRUE(r.multithread);
        EXPECT_EQ(r.cpu_threads, 10);
        EXPECT_EQ(r.server_concurrency, 4);
    }
}

// =============================================================================
// 6. MCP JSON-RPC 2.0 (`initialize`/`tools/list`/`tools/call`, ZERO code modification)
//    + End-to-End `-Opt=hot` & `-Opt=ai` Artifact Compilation Verification
// =============================================================================
TEST(OptModesAndMcpTest, McpJsonRpcRoundTripZeroCodeEditAndHotAiCompilation) {
    const std::string model_path = source_path("web/assets/llama2c/stories260K.bin");
    const std::string novel_path = source_path("tests/fixtures/sample_novel.txt");
    ASSERT_TRUE(std::filesystem::exists(model_path));
    ASSERT_TRUE(std::filesystem::exists(novel_path));

    const auto tmp_dir = make_temp_dir("mcp_hot");

    llmoo::set_disable_server_proxy(true);
    llmoo::io::ParsedModel parsed;
    std::string err;
    ASSERT_TRUE(llmoo::io::load_model_file(model_path, 128, parsed, &err)) << err;

    llmoo::ModelIR raw_ir;
    ASSERT_TRUE(llmoo::ArchRegistry::instance().build(parsed.cfg.arch, parsed.cfg, parsed.weight_shapes, raw_ir));

    llmoo::ProbedHardwareProfile hw;
    llmoo::HwProbeOptions popts;
    popts.cache_dir           = (tmp_dir / "hw_cache").string();
    popts.probe_cpu_companion = true;
    popts.warmup_iters        = 1;
    popts.bench_iters         = 2;
    ASSERT_TRUE(llmoo::probe_hardware_profile(hw, popts, "cpu", &err)) << err;

    llmoo::opt::NovelStressOptions nopts;
    nopts.total_requests = 4;
    nopts.overlap_ratio  = 0.5;
    nopts.max_tokens     = 6;
    nopts.max_ctx        = 128;
    auto wl = llmoo::opt::build_novel_stress_workload(novel_path, nopts);

    // ---- Part A: End-to-End `-Opt=hot` ----
    {
        const std::string hot_art_path = (tmp_dir / "stories_hot.llmooc").string();
        llmoo::opt::HotOptOptions hopts;
        hopts.model_path                      = model_path;
        hopts.compile_opts.mode               = llmoo::CompileMode::SingleGpu;
        hopts.compile_opts.opt_mode           = llmoo::OptMode::Hot;
        hopts.compile_opts.max_ctx            = 128;
        hopts.compile_opts.server_concurrency = 2;
        hopts.compile_opts.preferred_backend  = "cpu";
        hopts.compile_opts.output_path        = hot_art_path;
        hopts.max_rounds                      = 2;
        hopts.stress_opts.concurrency         = 2;
        hopts.stress_opts.max_ctx             = 128;
        hopts.stress_opts.max_tokens_cap      = 6;

        llmoo::opt::HotOptResult hres;
        ASSERT_TRUE(llmoo::opt::run_hot_optimization_in_memory(raw_ir, parsed.cfg, parsed, hw, hopts, wl, hres))
            << hres.error;
        EXPECT_TRUE(hres.ok);
        EXPECT_FALSE(hres.rounds.empty());
        EXPECT_NE(hres.stop_reason, llmoo::opt::HotStopReason::NotStopped);
        EXPECT_GE(hres.best_prefill_tps, hres.baseline_prefill_tps * 0.99);
        EXPECT_GE(hres.best_decode_tps, hres.baseline_decode_tps * 0.99);
        ASSERT_TRUE(std::filesystem::exists(hot_art_path));

        llmoo::AotArtifact loaded;
        ASSERT_TRUE(llmoo::load_aot_artifact(hot_art_path, loaded, &err)) << err;
        EXPECT_EQ(loaded.opt_mode, llmoo::OptMode::Hot);
        EXPECT_TRUE(loaded.opt_metadata.contains("hot_opt"));
    }

    // ---- Part B: MCP JSON-RPC 2.0 Protocol Round-Trip (NDJSON stdio + ZERO code modification) ----
    {
        const std::string ai_art_path = (tmp_dir / "stories_ai.llmooc").string();
        llmoo::opt::McpOptServerConfig mcfg;
        mcfg.model_path                      = model_path;
        mcfg.output_path                     = ai_art_path;
        mcfg.compile_opts.mode               = llmoo::CompileMode::SingleGpu;
        mcfg.compile_opts.opt_mode           = llmoo::OptMode::Ai;
        mcfg.compile_opts.max_ctx            = 128;
        mcfg.compile_opts.server_concurrency = 2;
        mcfg.compile_opts.preferred_backend  = "cpu";
        mcfg.stress_opts.concurrency         = 2;
        mcfg.stress_opts.max_ctx             = 128;
        mcfg.stress_opts.max_tokens_cap      = 6;

        llmoo::opt::McpOptServer server;
        ASSERT_TRUE(server.init_in_memory(raw_ir, parsed.cfg, parsed, hw, wl, mcfg, &err)) << err;

        // Exercise full MCP JSON-RPC 2.0 session over stdio stream
        std::ostringstream req_stream;
        req_stream
            << R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","clientInfo":{"name":"gtest","version":"1.0"}}})" << "\n"
            << R"({"jsonrpc":"2.0","method":"notifications/initialized","params":{}})" << "\n"
            << R"({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})" << "\n"
            << R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"edit_file","arguments":{"path":"src/foo.cpp"}}})" << "\n"
            << R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_hardware_and_model_profile","arguments":{}}})" << "\n"
            << R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"run_hot_diagnosis","arguments":{}}})" << "\n"
            << R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"list_tuning_knobs","arguments":{}}})" << "\n"
            << R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"propose_and_benchmark_schedule","arguments":{"label":"fused-test","overrides":{"prefill_fuse_qkv":true,"decode_fuse_lmhead_argmax":true}}}})" << "\n"
            << R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"get_optimization_history","arguments":{}}})" << "\n"
            << R"({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"commit_compiled_artifact","arguments":{}}})" << "\n";

        std::istringstream in(req_stream.str());
        std::ostringstream out;
        ASSERT_TRUE(server.serve_stdio(in, out));

        std::vector<nlohmann::json> replies;
        std::istringstream out_lines(out.str());
        std::string rline;
        while (std::getline(out_lines, rline)) {
            if (!rline.empty()) replies.push_back(nlohmann::json::parse(rline));
        }

        // 9 requests with IDs -> 9 replies (notifications/initialized produces 0 replies!)
        ASSERT_EQ(replies.size(), 9u);

        // id=1 initialize
        EXPECT_EQ(replies[0].at("id").get<int>(), 1);
        EXPECT_EQ(replies[0].at("result").at("protocolVersion").get<std::string>(), "2024-11-05");
        EXPECT_EQ(replies[0].at("result").at("serverInfo").at("name").get<std::string>(), "llmoo-mcp-opt");

        // id=2 tools/list -> EXACTLY 6 parametric tools, ZERO code-modification tools!
        EXPECT_EQ(replies[1].at("id").get<int>(), 2);
        const auto& tools = replies[1].at("result").at("tools");
        ASSERT_EQ(tools.size(), 6u);
        std::set<std::string> tool_names;
        for (const auto& t : tools) {
            const std::string tn = t.at("name").get<std::string>();
            tool_names.insert(tn);
            EXPECT_EQ(tn.find("edit"), std::string::npos);
            EXPECT_EQ(tn.find("write"), std::string::npos);
            EXPECT_EQ(tn.find("shell"), std::string::npos);
            EXPECT_EQ(tn.find("command"), std::string::npos);
            EXPECT_EQ(tn.find("patch"), std::string::npos);
        }
        const std::set<std::string> expected_tools = {
            "get_hardware_and_model_profile",
            "run_hot_diagnosis",
            "list_tuning_knobs",
            "propose_and_benchmark_schedule",
            "get_optimization_history",
            "commit_compiled_artifact",
        };
        EXPECT_EQ(tool_names, expected_tools);

        // id=3 disallowed edit_file tool -> JSON-RPC error -32602!
        EXPECT_EQ(replies[2].at("id").get<int>(), 3);
        ASSERT_TRUE(replies[2].contains("error"));
        EXPECT_EQ(replies[2].at("error").at("code").get<int>(), -32602);

        // id=4 profile
        const auto prof = replies[3].at("result").at("structuredContent");
        EXPECT_FALSE(prof.at("code_modification_allowed").get<bool>());
        EXPECT_EQ(prof.at("model").at("arch").get<std::string>(), "llama2c");

        // id=5 run_hot_diagnosis
        const auto diag = replies[4].at("result").at("structuredContent");
        EXPECT_TRUE(diag.at("ok").get<bool>());
        EXPECT_TRUE(diag.contains("prefill_diagnosis"));
        EXPECT_TRUE(diag.contains("decode_diagnosis"));

        // id=6 list_tuning_knobs
        const auto knobs = replies[5].at("result").at("structuredContent");
        EXPECT_FALSE(knobs.at("code_modification_allowed").get<bool>());
        EXPECT_GT(knobs.at("knobs").size(), 10u);

        // id=7 propose_and_benchmark_schedule -> verified numerical equivalence!
        const auto prop = replies[6].at("result").at("structuredContent");
        EXPECT_TRUE(prop.at("ok").get<bool>());
        EXPECT_TRUE(prop.at("numerical_equivalence").at("passed").get<bool>());
        EXPECT_TRUE(prop.at("numerical_equivalence").at("tokens_match").get<bool>());
        EXPECT_LT(prop.at("numerical_equivalence").at("max_logit_abs_diff").get<double>(), 1e-3);

        // id=8 get_optimization_history
        const auto hist = replies[7].at("result").at("structuredContent");
        EXPECT_GE(hist.at("trial_count").get<size_t>(), 2u);

        // id=9 commit_compiled_artifact
        const auto comm = replies[8].at("result").at("structuredContent");
        EXPECT_TRUE(comm.at("ok").get<bool>());
        ASSERT_TRUE(std::filesystem::exists(ai_art_path));

        llmoo::AotArtifact committed;
        ASSERT_TRUE(llmoo::load_aot_artifact(ai_art_path, committed, &err)) << err;
        EXPECT_EQ(committed.opt_mode, llmoo::OptMode::Ai);
        EXPECT_TRUE(committed.opt_metadata.contains("ai_opt"));
    }

    // ---- Part C: Built-in `--auto-ai-session` driver ----
    {
        const std::string auto_art_path = (tmp_dir / "stories_auto_ai.llmooc").string();
        llmoo::opt::McpOptServerConfig mcfg;
        mcfg.model_path                      = model_path;
        mcfg.output_path                     = auto_art_path;
        mcfg.compile_opts.mode               = llmoo::CompileMode::SingleGpu;
        mcfg.compile_opts.opt_mode           = llmoo::OptMode::Ai;
        mcfg.compile_opts.max_ctx            = 128;
        mcfg.compile_opts.server_concurrency = 2;
        mcfg.compile_opts.preferred_backend  = "cpu";
        mcfg.stress_opts.concurrency         = 2;
        mcfg.stress_opts.max_ctx             = 128;
        mcfg.stress_opts.max_tokens_cap      = 6;

        llmoo::opt::McpOptServer server;
        ASSERT_TRUE(server.init_in_memory(raw_ir, parsed.cfg, parsed, hw, wl, mcfg, &err)) << err;
        std::string summary;
        ASSERT_TRUE(llmoo::opt::run_auto_ai_mcp_session(server, auto_art_path, &summary, &err)) << err;
        EXPECT_NE(summary.find("ZERO code modification"), std::string::npos);
        ASSERT_TRUE(std::filesystem::exists(auto_art_path));
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}
