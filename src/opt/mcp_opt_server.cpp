#include "llmoo/opt/mcp_opt_server.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/oom/compiler.hpp"

#if __has_include("httplib.h")
#include "httplib.h"
#define LLMOO_MCP_HAS_HTTPLIB 1
#else
#define LLMOO_MCP_HAS_HTTPLIB 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>

namespace llmoo::opt {

struct McpOptServer::HttpState {
#if LLMOO_MCP_HAS_HTTPLIB
    std::unique_ptr<httplib::Server> server;
#endif
    std::atomic<bool> running{false};
};

namespace {

constexpr const char* kMcpProtocolVersion = "2024-11-05";
constexpr const char* kMcpServerName      = "llmoo-mcp-opt";
constexpr const char* kMcpServerVersion   = "0.1.0";

bool resolve_mcp_model_ir(const ModelConfig&    cfg,
                          const TensorShapeMap& weight_shapes,
                          const std::string&    model_path,
                          const std::string&    oom_path,
                          ModelIR&              out_ir,
                          std::string*          out_err) {
    namespace fs = std::filesystem;
    std::string chosen = oom_path;
    if (chosen.empty() && !model_path.empty()) {
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            fs::path local_oom = fs::path(model_path) / "model.oom";
            if (fs::exists(local_oom, ec)) chosen = local_oom.string();
        }
    }
    if (!chosen.empty()) {
        std::string err;
        if (!oom::compile_oom_file_to_ir(chosen, cfg, weight_shapes, out_ir, &err)) {
            if (out_err) *out_err = "Failed to compile .oom script '" + chosen + "': " + err;
            return false;
        }
        return true;
    }
    if (ArchRegistry::instance().build(cfg.arch, cfg, weight_shapes, out_ir)) {
        return true;
    }
    if (out_err) *out_err = "No built-in architecture registered for arch='" + cfg.arch + "'";
    return false;
}

nlohmann::json make_jsonrpc_result(const nlohmann::json& id, const nlohmann::json& result) {
    return nlohmann::json{
        {"jsonrpc", "2.0"},
        {"id", id},
        {"result", result},
    };
}

nlohmann::json make_jsonrpc_error(const nlohmann::json& id, int code, const std::string& message) {
    return nlohmann::json{
        {"jsonrpc", "2.0"},
        {"id", id},
        {"error", {
            {"code", code},
            {"message", message},
        }},
    };
}

void merge_schedule_overrides(ScheduleOverrides& dst, const nlohmann::json& j) {
    if (!j.is_object()) return;
    auto opt_bool = [&](const char* k, std::optional<bool>& field) {
        if (j.contains(k) && j.at(k).is_boolean()) field = j.at(k).get<bool>();
    };
    opt_bool("prefill_fuse_qkv", dst.prefill_fuse_qkv);
    opt_bool("prefill_fuse_gate_up", dst.prefill_fuse_gate_up);
    opt_bool("prefill_fuse_residual_norm", dst.prefill_fuse_residual_norm);
    opt_bool("prefill_fuse_rope_cache", dst.prefill_fuse_rope_cache);
    opt_bool("prefill_fuse_elem_chain", dst.prefill_fuse_elem_chain);
    opt_bool("decode_fuse_qkv", dst.decode_fuse_qkv);
    opt_bool("decode_fuse_gate_up", dst.decode_fuse_gate_up);
    opt_bool("decode_fuse_residual_norm", dst.decode_fuse_residual_norm);
    opt_bool("decode_fuse_rope_cache", dst.decode_fuse_rope_cache);
    opt_bool("decode_fuse_elem_chain", dst.decode_fuse_elem_chain);
    opt_bool("decode_fuse_lmhead_argmax", dst.decode_fuse_lmhead_argmax);

    if (j.contains("prefill_chunk_size") && j.at("prefill_chunk_size").is_number_integer()) {
        dst.prefill_chunk_size = std::max(0, j.at("prefill_chunk_size").get<int>());
    }
    if (j.contains("prefill_kernel_variant") && j.at("prefill_kernel_variant").is_string()) {
        dst.prefill_kernel_variant = j.at("prefill_kernel_variant").get<std::string>();
    }
    if (j.contains("decode_kernel_variant") && j.at("decode_kernel_variant").is_string()) {
        dst.decode_kernel_variant = j.at("decode_kernel_variant").get<std::string>();
    }
    if (j.contains("per_layer_prefill_variant") && j.at("per_layer_prefill_variant").is_object()) {
        for (auto it = j.at("per_layer_prefill_variant").begin(); it != j.at("per_layer_prefill_variant").end(); ++it) {
            if (it.value().is_string()) {
                dst.per_layer_prefill_variant[std::atoi(it.key().c_str())] = it.value().get<std::string>();
            }
        }
    }
    if (j.contains("per_layer_decode_variant") && j.at("per_layer_decode_variant").is_object()) {
        for (auto it = j.at("per_layer_decode_variant").begin(); it != j.at("per_layer_decode_variant").end(); ++it) {
            if (it.value().is_string()) {
                dst.per_layer_decode_variant[std::atoi(it.key().c_str())] = it.value().get<std::string>();
            }
        }
    }
    if (j.contains("per_dtype_prefill_variant") && j.at("per_dtype_prefill_variant").is_object()) {
        for (auto it = j.at("per_dtype_prefill_variant").begin(); it != j.at("per_dtype_prefill_variant").end(); ++it) {
            if (it.value().is_string()) {
                dst.per_dtype_prefill_variant[it.key()] = it.value().get<std::string>();
            }
        }
    }
    if (j.contains("per_dtype_decode_variant") && j.at("per_dtype_decode_variant").is_object()) {
        for (auto it = j.at("per_dtype_decode_variant").begin(); it != j.at("per_dtype_decode_variant").end(); ++it) {
            if (it.value().is_string()) {
                dst.per_dtype_decode_variant[it.key()] = it.value().get<std::string>();
            }
        }
    }
    if (j.contains("forced_gpu_layer_count") && j.at("forced_gpu_layer_count").is_number_integer()) {
        dst.forced_gpu_layer_count = j.at("forced_gpu_layer_count").get<int>();
    }
    if (j.contains("pinned_shared_weight_groups") && j.at("pinned_shared_weight_groups").is_object()) {
        for (auto it = j.at("pinned_shared_weight_groups").begin(); it != j.at("pinned_shared_weight_groups").end(); ++it) {
            if (it.value().is_string()) {
                dst.pinned_shared_weight_groups[it.key()] = it.value().get<std::string>();
            }
        }
    }
    if (j.contains("kv_dtype_override") && j.at("kv_dtype_override").is_string()) {
        DType dt = DType::F16;
        if (parse_dtype_str(j.at("kv_dtype_override").get<std::string>(), dt)) {
            dst.kv_dtype_override = dt;
        }
    }
    if (j.contains("kv_page_size_override") && j.at("kv_page_size_override").is_number_integer()) {
        dst.kv_page_size_override = std::max(0, j.at("kv_page_size_override").get<int>());
    }
    if (j.contains("cpu_threads_override") && j.at("cpu_threads_override").is_number_integer()) {
        dst.cpu_threads_override = std::max(0, j.at("cpu_threads_override").get<int>());
    }
}

} // namespace

nlohmann::json McpTrialRecord::to_json() const {
    return nlohmann::json{
        {"trial_id", trial_id},
        {"label", label},
        {"plan_hash", plan_hash},
        {"overrides", overrides.to_json()},
        {"prefill_tps", prefill_tps},
        {"decode_tps", decode_tps},
        {"p95_latency_ms", p95_latency_ms},
        {"prefix_hit_rate", prefix_hit_rate},
        {"max_logit_abs_diff", max_logit_abs_diff},
        {"tokens_match", tokens_match},
        {"degradation_count", degradation_count},
        {"accepted", accepted},
        {"rolled_back", rolled_back},
        {"decision_reason", decision_reason},
    };
}

McpOptServer::McpOptServer() : http_state_(std::make_unique<HttpState>()) {}
McpOptServer::~McpOptServer() { stop_http(); }

std::vector<std::string> McpOptServer::exposed_tool_names() {
    return {
        "get_hardware_and_model_profile",
        "run_hot_diagnosis",
        "list_tuning_knobs",
        "propose_and_benchmark_schedule",
        "get_optimization_history",
        "commit_compiled_artifact",
    };
}

bool McpOptServer::capture_reference_logits(CompiledModelRunner& runner,
                                            std::vector<float>&  out_logits,
                                            int32_t&             out_next_tok,
                                            std::string*         out_err) {
    out_logits.clear();
    out_next_tok = 0;
    if (equiv_probe_tokens_.empty()) {
        const int vcap = std::max(4, runner.vocab_size());
        equiv_probe_tokens_ = {
            1 % vcap,
            2 % vcap,
            3 % vcap,
            std::min(7, vcap - 1),
        };
    }
    runner.reset_caches();
    if (!runner.forward_tokens(equiv_probe_tokens_, 0, out_logits) || out_logits.empty()) {
        if (out_err) *out_err = "Failed to capture reference logits: " + runner.last_error();
        return false;
    }
    int32_t best = 0;
    for (size_t i = 1; i < out_logits.size(); ++i) {
        if (out_logits[i] > out_logits[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
    }
    out_next_tok = best;
    return true;
}

bool McpOptServer::init_baseline_locked(std::string* out_err) {
    manifest_ = build_model_manifest_from_shapes(
        model_cfg_, parsed_model_.weight_shapes, cfg_.model_path,
        static_cast<int>(parsed_model_.vocab.tokens.size()));

    AotCompileOptions base_opts = cfg_.compile_opts;
    base_opts.opt_mode = OptMode::Ai;
    if (!cfg_.output_path.empty()) {
        base_opts.output_path = cfg_.output_path;
    }

    std::string err;
    if (!compile_aot_graph(raw_ir_, model_cfg_, parsed_model_.weight_shapes, hw_,
                           base_opts, best_result_, nullptr, &manifest_, &err)) {
        if (out_err) *out_err = "MCP baseline compile_aot_graph failed: " + err;
        return false;
    }

    CompiledRunnerOptions ropts;
    ropts.preferred_backend = base_opts.preferred_backend;
    ropts.verify_manifest   = false;
    ropts.cpu_threads       = base_opts.cpu_threads;
    ropts.enable_profiling  = true;

    CompiledModelRunner runner;
    if (!runner.init_from_artifacts(best_result_.primary_artifact, best_result_.slave_artifacts, parsed_model_, ropts)) {
        if (out_err) *out_err = "MCP baseline runner init failed: " + runner.last_error();
        return false;
    }

    // Build deterministic probe tokens from first workload prompt (or small fallback sequence)
    if (!workload_.requests.empty()) {
        equiv_probe_tokens_ = runner.encode(String(workload_.requests.front().prompt));
        if (equiv_probe_tokens_.size() > 16u) equiv_probe_tokens_.resize(16u);
    }
    if (!capture_reference_logits(runner, ref_logits_, ref_next_token_, out_err)) {
        return false;
    }

    initialized_          = true;
    baseline_benchmarked_ = false;
    history_.clear();
    committed_paths_.clear();
    return true;
}

bool McpOptServer::init_in_memory(const ModelIR&               raw_ir,
                                  const ModelConfig&           model_cfg,
                                  const io::ParsedModel&       parsed_model,
                                  const ProbedHardwareProfile& hw,
                                  const StressWorkload&        workload,
                                  const McpOptServerConfig&    cfg,
                                  std::string*                 out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_          = cfg;
    raw_ir_       = raw_ir;
    model_cfg_    = model_cfg;
    parsed_model_ = parsed_model;
    hw_           = hw;
    workload_     = workload;
    if (workload_.empty()) {
        workload_ = build_novel_stress_workload(cfg.novel_path, cfg.novel_opts);
    }
    return init_baseline_locked(out_err);
}

bool McpOptServer::init(const McpOptServerConfig& cfg, std::string* out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    if (cfg_.model_path.empty()) {
        if (out_err) *out_err = "McpOptServer requires model_path";
        return false;
    }

    std::string err;
    if (!io::load_model_file(cfg_.model_path, cfg_.compile_opts.max_ctx, parsed_model_, &err)) {
        if (out_err) *out_err = "Failed to load model '" + cfg_.model_path + "': " + err;
        return false;
    }
    model_cfg_ = parsed_model_.cfg;
    if (!resolve_mcp_model_ir(model_cfg_, parsed_model_.weight_shapes, cfg_.model_path, cfg_.oom_path, raw_ir_, &err)) {
        if (out_err) *out_err = err;
        return false;
    }

    HwProbeOptions popts;
    popts.cpu_threads = cfg_.compile_opts.cpu_threads;
    if (!probe_hardware_profile(hw_, popts, cfg_.compile_opts.preferred_backend, &err)) {
        if (out_err) *out_err = "Hardware probe failed: " + err;
        return false;
    }

    if (!cfg_.workload_jsonl_path.empty()) {
        if (!load_recorded_workload(cfg_.workload_jsonl_path, workload_, &err)) {
            if (out_err) *out_err = err;
            return false;
        }
    } else {
        NovelStressOptions nopts = cfg_.novel_opts;
        nopts.max_ctx     = cfg_.compile_opts.max_ctx;
        nopts.concurrency = std::max(1, cfg_.compile_opts.server_concurrency);
        workload_ = build_novel_stress_workload(cfg_.novel_path, nopts);
    }

    return init_baseline_locked(out_err);
}

nlohmann::json McpOptServer::tool_definitions() const {
    return nlohmann::json::array({
        {
            {"name", "get_hardware_and_model_profile"},
            {"description", "Inspect probed hardware capabilities, inter-slave links, model tensor dtypes, shared-weight classes, theoretical Roofline walls, and VRAM/RAM/KV accounting. Read-only; zero code modification."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", nlohmann::json::object()},
                {"additionalProperties", false},
            }},
        },
        {
            {"name", "run_hot_diagnosis"},
            {"description", "Execute multi-threaded stress workload on the current compiled artifact with per-op telemetry and run Graph Degradation Assertions (catching silent Q5_0/Q4_K/Q8_0->F16/F32 fallbacks and unfused slow paths)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"max_requests", {{"type", "integer"}, {"description", "Optional cap on stress workload requests (0 = full workload)"}}},
                    {"concurrency", {{"type", "integer"}, {"description", "Optional worker concurrency override"}}},
                }},
                {"additionalProperties", false},
            }},
        },
        {
            {"name", "list_tuning_knobs"},
            {"description", "List all legal parametric ScheduleOverrides tuning knobs (fusion toggles, chunk size, kernel variants, per-dtype variants, GPU/CPU split, KV dtype/page size, CPU threads). Strictly parametric; code modification is prohibited."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", nlohmann::json::object()},
                {"additionalProperties", false},
            }},
        },
        {
            {"name", "propose_and_benchmark_schedule"},
            {"description", "Re-compile with proposed parametric ScheduleOverrides, verify logit/token numerical equivalence against baseline, benchmark Prefill & Decode throughput, run degradation assertions, and apply the Zero-Regression Guard (auto-rollback on any regression)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"label", {{"type", "string"}, {"description", "Short label describing this parametric hypothesis"}}},
                    {"overrides", {{"type", "object"}, {"description", "Parametric ScheduleOverrides JSON object"}}},
                    {"prefill_fuse_qkv", {{"type", "boolean"}}},
                    {"prefill_fuse_gate_up", {{"type", "boolean"}}},
                    {"prefill_fuse_residual_norm", {{"type", "boolean"}}},
                    {"prefill_fuse_rope_cache", {{"type", "boolean"}}},
                    {"prefill_fuse_elem_chain", {{"type", "boolean"}}},
                    {"decode_fuse_qkv", {{"type", "boolean"}}},
                    {"decode_fuse_gate_up", {{"type", "boolean"}}},
                    {"decode_fuse_residual_norm", {{"type", "boolean"}}},
                    {"decode_fuse_rope_cache", {{"type", "boolean"}}},
                    {"decode_fuse_elem_chain", {{"type", "boolean"}}},
                    {"decode_fuse_lmhead_argmax", {{"type", "boolean"}}},
                    {"prefill_chunk_size", {{"type", "integer"}}},
                    {"prefill_kernel_variant", {{"type", "string"}}},
                    {"decode_kernel_variant", {{"type", "string"}}},
                    {"per_layer_prefill_variant", {{"type", "object"}}},
                    {"per_layer_decode_variant", {{"type", "object"}}},
                    {"per_dtype_prefill_variant", {{"type", "object"}}},
                    {"per_dtype_decode_variant", {{"type", "object"}}},
                    {"forced_gpu_layer_count", {{"type", "integer"}}},
                    {"pinned_shared_weight_groups", {{"type", "object"}}},
                    {"kv_dtype_override", {{"type", "string"}}},
                    {"kv_page_size_override", {{"type", "integer"}}},
                    {"cpu_threads_override", {{"type", "integer"}}},
                }},
                {"additionalProperties", false},
            }},
        },
        {
            {"name", "get_optimization_history"},
            {"description", "Return baseline vs best-so-far Prefill/Decode throughput, active ScheduleOverrides, and full history of accepted and rolled-back schedule trials."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", nlohmann::json::object()},
                {"additionalProperties", false},
            }},
        },
        {
            {"name", "commit_compiled_artifact"},
            {"description", "Persist the current best verified compiled artifact (.llmooc, plus slave .llmooc files for gpu-cpu/multi-machine) to disk with full AI optimization metadata."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"output_path", {{"type", "string"}, {"description", "Optional destination .llmooc path (defaults to configured output_path)"}}},
                }},
                {"additionalProperties", false},
            }},
        },
    });
}

nlohmann::json McpOptServer::tool_get_hardware_and_model_profile() {
    std::map<std::string, int> dtype_counts;
    for (const auto& [_, ts] : parsed_model_.weight_shapes) {
        dtype_counts[dtype_name(ts.dtype)] += 1;
    }

    const auto& art = best_result_.primary_artifact;
    nlohmann::json shared_arr = nlohmann::json::array();
    for (const auto& sw : art.shared_weights) shared_arr.push_back(sw.to_json());

    return nlohmann::json{
        {"code_modification_allowed", false},
        {"compile_mode", compile_mode_name(art.compile_mode)},
        {"opt_mode", opt_mode_name(art.opt_mode)},
        {"plan_hash", art.compute_plan_hash()},
        {"hardware", {
            {"platform_summary", art.platform.to_json()},
            {"probed_profile", hw_.to_json()},
        }},
        {"model", {
            {"arch", model_cfg_.arch},
            {"model_path_hint", manifest_.model_path_hint},
            {"vocab_size", manifest_.vocab_size},
            {"total_weight_bytes", manifest_.total_weight_bytes},
            {"tensor_count", parsed_model_.weight_shapes.size()},
            {"dtype_histogram", dtype_counts},
            {"shared_weight_classes", shared_arr},
        }},
        {"theoretical", art.theoretical.to_json()},
        {"topology", art.topology.to_json()},
        {"workload", {
            {"source", workload_.source_name},
            {"total_requests", workload_.requests.size()},
            {"unique_count", workload_.unique_count},
            {"overlap_prefix_count", workload_.overlap_prefix_count},
            {"recorded_count", workload_.recorded_count},
        }},
    };
}

nlohmann::json McpOptServer::tool_run_hot_diagnosis(const nlohmann::json& args) {
    StressRunOptions s_opts = cfg_.stress_opts;
    s_opts.concurrency = std::max(1, cfg_.compile_opts.multithread ? std::max(1, cfg_.compile_opts.server_concurrency) : 1);
    s_opts.max_ctx     = cfg_.compile_opts.max_ctx;
    s_opts.page_size   = std::max(1, cfg_.compile_opts.kv_page_size);
    s_opts.kv_dtype    = cfg_.compile_opts.kv_dtype;
    s_opts.enable_op_telemetry = true;

    if (args.is_object()) {
        if (args.contains("max_requests") && args.at("max_requests").is_number_integer()) {
            s_opts.max_requests = std::max(0, args.at("max_requests").get<int>());
        }
        if (args.contains("concurrency") && args.at("concurrency").is_number_integer()) {
            s_opts.concurrency = std::max(1, args.at("concurrency").get<int>());
        }
    }

    CompiledRunnerOptions ropts;
    ropts.preferred_backend = cfg_.compile_opts.preferred_backend;
    ropts.verify_manifest   = false;
    ropts.cpu_threads       = cfg_.compile_opts.cpu_threads;
    ropts.enable_profiling  = true;

    CompiledModelRunner runner;
    if (!runner.init_from_artifacts(best_result_.primary_artifact, best_result_.slave_artifacts, parsed_model_, ropts)) {
        return nlohmann::json{{"ok", false}, {"error", "Runner init failed: " + runner.last_error()}};
    }

    last_stress_metrics_ = run_stress_workload(runner, workload_, s_opts);
    last_prefill_diag_   = assert_no_dtype_degradation(best_result_.primary_artifact.prefill_plan,
                                                       last_stress_metrics_.runner_telemetry,
                                                       cfg_.slowdown_threshold);
    last_decode_diag_    = assert_no_dtype_degradation(best_result_.primary_artifact.decode_plan,
                                                       last_stress_metrics_.runner_telemetry,
                                                       cfg_.slowdown_threshold);
    update_dp_feedback_from_telemetry(last_stress_metrics_.runner_telemetry, feedback_);

    if (!baseline_benchmarked_) {
        baseline_benchmarked_ = true;
        baseline_prefill_tps_ = last_stress_metrics_.aggregate_prefill_tps;
        baseline_decode_tps_  = last_stress_metrics_.aggregate_decode_tps;
        best_prefill_tps_     = baseline_prefill_tps_;
        best_decode_tps_      = baseline_decode_tps_;

        McpTrialRecord base_rec;
        base_rec.trial_id          = 0;
        base_rec.label             = "baseline";
        base_rec.plan_hash         = best_result_.primary_artifact.compute_plan_hash();
        base_rec.overrides         = best_result_.primary_artifact.schedule;
        base_rec.prefill_tps       = baseline_prefill_tps_;
        base_rec.decode_tps        = baseline_decode_tps_;
        base_rec.p95_latency_ms    = last_stress_metrics_.p95_latency_ms;
        base_rec.prefix_hit_rate   = last_stress_metrics_.prefix_hit_rate;
        base_rec.max_logit_abs_diff = 0.0;
        base_rec.tokens_match      = true;
        base_rec.degradation_count = static_cast<int>(last_prefill_diag_.findings.size() + last_decode_diag_.findings.size());
        base_rec.accepted          = true;
        base_rec.decision_reason   = "initial baseline";
        history_.push_back(std::move(base_rec));
    }

    // Collect top 10 slowest observed steps
    std::vector<RunnerStepTelemetry> sorted_tel = last_stress_metrics_.runner_telemetry;
    std::sort(sorted_tel.begin(), sorted_tel.end(),
              [](const RunnerStepTelemetry& a, const RunnerStepTelemetry& b) {
                  return a.latency_us > b.latency_us;
              });
    nlohmann::json top_slow = nlohmann::json::array();
    for (size_t i = 0; i < std::min<size_t>(sorted_tel.size(), 10u); ++i) {
        const auto& s = sorted_tel[i];
        top_slow.push_back({
            {"phase", s.phase},
            {"step_idx", s.step_idx},
            {"op_begin", s.op_begin},
            {"op_end", s.op_end},
            {"step_kind", s.step_kind},
            {"weight_name", s.weight_name},
            {"planned_dtype", dtype_name(s.planned_dtype)},
            {"executed_dtype", dtype_name(s.executed_dtype)},
            {"used_fast_path", s.used_fast_path},
            {"latency_us", s.latency_us},
            {"bytes_read", s.bytes_read},
        });
    }

    return nlohmann::json{
        {"ok", true},
        {"plan_hash", best_result_.primary_artifact.compute_plan_hash()},
        {"stress_metrics", nlohmann::json::parse(format_stress_metrics(last_stress_metrics_, /*as_json=*/true))},
        {"prefill_diagnosis", last_prefill_diag_.to_json()},
        {"decode_diagnosis", last_decode_diag_.to_json()},
        {"top_slow_ops", top_slow},
    };
}

nlohmann::json McpOptServer::tool_list_tuning_knobs() {
    const auto& cur = best_result_.primary_artifact.schedule;
    const int total_layers = std::max(1, model_cfg_.get_int("n_layer", 1));
    return nlohmann::json{
        {"code_modification_allowed", false},
        {"current_overrides", cur.to_json()},
        {"knobs", nlohmann::json::array({
            {{"name", "prefill_fuse_qkv"}, {"type", "bool"}, {"phase", "prefill"}, {"description", "Fuse Q/K/V parallel projections during Prefill"}},
            {{"name", "prefill_fuse_gate_up"}, {"type", "bool"}, {"phase", "prefill"}, {"description", "Fuse Gate+Up+SwiGLU/GeGLU during Prefill"}},
            {{"name", "prefill_fuse_residual_norm"}, {"type", "bool"}, {"phase", "prefill"}, {"description", "Fuse ResidualAdd+RmsNorm during Prefill"}},
            {{"name", "prefill_fuse_rope_cache"}, {"type", "bool"}, {"phase", "prefill"}, {"description", "Fuse RoPE+KVCache append/ring during Prefill"}},
            {{"name", "prefill_fuse_elem_chain"}, {"type", "bool"}, {"phase", "prefill"}, {"description", "Fuse elementwise op chains during Prefill"}},
            {{"name", "decode_fuse_qkv"}, {"type", "bool"}, {"phase", "decode"}, {"description", "Fuse Q/K/V parallel projections during Decode"}},
            {{"name", "decode_fuse_gate_up"}, {"type", "bool"}, {"phase", "decode"}, {"description", "Fuse Gate+Up+SwiGLU/GeGLU during Decode"}},
            {{"name", "decode_fuse_residual_norm"}, {"type", "bool"}, {"phase", "decode"}, {"description", "Fuse ResidualAdd+RmsNorm during Decode"}},
            {{"name", "decode_fuse_rope_cache"}, {"type", "bool"}, {"phase", "decode"}, {"description", "Fuse RoPE+KVCache append/ring during Decode"}},
            {{"name", "decode_fuse_elem_chain"}, {"type", "bool"}, {"phase", "decode"}, {"description", "Fuse elementwise op chains during Decode"}},
            {{"name", "decode_fuse_lmhead_argmax"}, {"type", "bool"}, {"phase", "decode"}, {"description", "Fuse LM head projection with argmax during greedy Decode"}},
            {{"name", "prefill_chunk_size"}, {"type", "int"}, {"allowed_values", {0, 128, 256, 512, 1024}}, {"description", "Prefill chunk size (0 = auto)"}},
            {{"name", "prefill_kernel_variant"}, {"type", "string"}, {"allowed_values", {"", "default", "tiled_qmm", "native_quant", "nax_qmm"}}, {"description", "Global Prefill kernel variant"}},
            {{"name", "decode_kernel_variant"}, {"type", "string"}, {"allowed_values", {"", "default", "fast_gemv", "native_quant", "direct_gemv"}}, {"description", "Global Decode kernel variant"}},
            {{"name", "per_dtype_prefill_variant"}, {"type", "map<dtype,string>"}, {"description", "Per-quant-dtype Prefill kernel variant override (e.g. Q5_0 -> native_quant)"}},
            {{"name", "per_dtype_decode_variant"}, {"type", "map<dtype,string>"}, {"description", "Per-quant-dtype Decode kernel variant override"}},
            {{"name", "per_layer_prefill_variant"}, {"type", "map<layer_idx,string>"}, {"description", "Per-layer Prefill kernel variant override"}},
            {{"name", "per_layer_decode_variant"}, {"type", "map<layer_idx,string>"}, {"description", "Per-layer Decode kernel variant override"}},
            {{"name", "forced_gpu_layer_count"}, {"type", "int"}, {"range", {-1, total_layers}}, {"description", "Override GPU layer count in gpu-cpu mode (-1 = auto DP)"}},
            {{"name", "pinned_shared_weight_groups"}, {"type", "map<weight_name,slave_id>"}, {"description", "Pin shared-weight class to a specific slave (e.g. gpu-slave)"}},
            {{"name", "kv_dtype_override"}, {"type", "string"}, {"allowed_values", {"F16", "Q8_0", "F32"}}, {"description", "KV cache storage dtype override"}},
            {{"name", "kv_page_size_override"}, {"type", "int"}, {"allowed_values", {0, 16, 32, 64}}, {"description", "Paged KV block size override"}},
            {{"name", "cpu_threads_override"}, {"type", "int"}, {"range", {0, 256}}, {"description", "CPU worker thread count override (0 = auto)"}},
        })},
    };
}

nlohmann::json McpOptServer::tool_propose_and_benchmark_schedule(const nlohmann::json& args, bool& out_is_error) {
    out_is_error = false;
    if (!baseline_benchmarked_) {
        (void)tool_run_hot_diagnosis(nlohmann::json::object());
    }

    ScheduleOverrides cand_ov = best_result_.primary_artifact.schedule;
    std::string label = "trial-" + std::to_string(history_.size());
    if (args.is_object()) {
        if (args.contains("label") && args.at("label").is_string() && !args.at("label").get<std::string>().empty()) {
            label = args.at("label").get<std::string>();
        }
        if (args.contains("overrides") && args.at("overrides").is_object()) {
            merge_schedule_overrides(cand_ov, args.at("overrides"));
        }
        merge_schedule_overrides(cand_ov, args);
    }

    AotCompileOptions cand_opts = cfg_.compile_opts;
    cand_opts.opt_mode  = OptMode::Ai;
    cand_opts.overrides = cand_ov;
    if (cand_ov.cpu_threads_override > 0) cand_opts.cpu_threads = cand_ov.cpu_threads_override;
    if (cand_ov.kv_dtype_override.has_value()) cand_opts.kv_dtype = *cand_ov.kv_dtype_override;
    if (cand_ov.kv_page_size_override > 0) cand_opts.kv_page_size = cand_ov.kv_page_size_override;

    AotCompileResult cand_cr;
    std::string err;
    if (!compile_aot_graph(raw_ir_, model_cfg_, parsed_model_.weight_shapes, hw_,
                           cand_opts, cand_cr, &feedback_, &manifest_, &err)) {
        out_is_error = true;
        return nlohmann::json{{"ok", false}, {"error", "Candidate compile_aot_graph failed: " + err}};
    }

    CompiledRunnerOptions ropts;
    ropts.preferred_backend = cand_opts.preferred_backend;
    ropts.verify_manifest   = false;
    ropts.cpu_threads       = cand_opts.cpu_threads;
    ropts.enable_profiling  = true;

    CompiledModelRunner runner;
    if (!runner.init_from_artifacts(cand_cr.primary_artifact, cand_cr.slave_artifacts, parsed_model_, ropts)) {
        out_is_error = true;
        return nlohmann::json{{"ok", false}, {"error", "Candidate runner init failed: " + runner.last_error()}};
    }

    // 1. Verify numerical logit/token equivalence against baseline!
    std::vector<float> cand_logits;
    int32_t cand_next_tok = 0;
    if (!capture_reference_logits(runner, cand_logits, cand_next_tok, &err)) {
        out_is_error = true;
        return nlohmann::json{{"ok", false}, {"error", err}};
    }

    double max_abs_diff = 0.0;
    bool   logits_size_ok = (cand_logits.size() == ref_logits_.size());
    if (logits_size_ok) {
        for (size_t i = 0; i < ref_logits_.size(); ++i) {
            if (!std::isfinite(cand_logits[i])) {
                max_abs_diff = 1e9;
                break;
            }
            max_abs_diff = std::max(max_abs_diff, static_cast<double>(std::fabs(cand_logits[i] - ref_logits_[i])));
        }
    } else {
        max_abs_diff = 1e9;
    }
    const bool tokens_match = logits_size_ok && (cand_next_tok == ref_next_token_);
    const bool equiv_ok     = tokens_match && (max_abs_diff <= cfg_.max_logit_abs_diff);

    // 2. Benchmark candidate via multi-threaded stress workload
    StressRunOptions s_opts = cfg_.stress_opts;
    s_opts.concurrency = std::max(1, cand_opts.multithread ? std::max(1, cand_opts.server_concurrency) : 1);
    s_opts.max_ctx     = cand_opts.max_ctx;
    s_opts.page_size   = std::max(1, cand_opts.kv_page_size);
    s_opts.kv_dtype    = cand_opts.kv_dtype;
    s_opts.enable_op_telemetry = true;

    StressRunMetrics sm = run_stress_workload(runner, workload_, s_opts);
    DegradationReport pre_diag = assert_no_dtype_degradation(cand_cr.primary_artifact.prefill_plan,
                                                             sm.runner_telemetry,
                                                             cfg_.slowdown_threshold);
    DegradationReport dec_diag = assert_no_dtype_degradation(cand_cr.primary_artifact.decode_plan,
                                                             sm.runner_telemetry,
                                                             cfg_.slowdown_threshold);
    update_dp_feedback_from_telemetry(sm.runner_telemetry, feedback_);

    McpTrialRecord rec;
    rec.trial_id           = static_cast<int>(history_.size());
    rec.label              = label;
    rec.plan_hash          = cand_cr.primary_artifact.compute_plan_hash();
    rec.overrides          = cand_ov;
    rec.prefill_tps        = sm.aggregate_prefill_tps;
    rec.decode_tps         = sm.aggregate_decode_tps;
    rec.p95_latency_ms     = sm.p95_latency_ms;
    rec.prefix_hit_rate    = sm.prefix_hit_rate;
    rec.max_logit_abs_diff = max_abs_diff;
    rec.tokens_match       = tokens_match;
    rec.degradation_count  = static_cast<int>(pre_diag.findings.size() + dec_diag.findings.size());

    const bool regressed = is_regression_vs_best(rec.prefill_tps, rec.decode_tps,
                                                 best_prefill_tps_, best_decode_tps_,
                                                 cfg_.regression_tolerance_pct);
    const bool improved = (rec.prefill_tps > best_prefill_tps_ || rec.decode_tps > best_decode_tps_);

    if (!equiv_ok) {
        rec.accepted        = false;
        rec.rolled_back     = true;
        rec.decision_reason = "rejected: numerical equivalence failed (max_logit_abs_diff=" +
                              std::to_string(max_abs_diff) + ", tokens_match=" + (tokens_match ? "true" : "false") + ")";
    } else if (regressed) {
        rec.accepted        = false;
        rec.rolled_back     = true;
        rec.decision_reason = "rolled back by Zero-Regression Guard (Prefill or Decode regressed vs best-so-far)";
    } else if (improved) {
        rec.accepted        = true;
        rec.rolled_back     = false;
        rec.decision_reason = "accepted: verified numerical equivalence + non-regressed throughput improvement";
        best_result_        = std::move(cand_cr);
        best_prefill_tps_   = std::max(best_prefill_tps_, rec.prefill_tps);
        best_decode_tps_    = std::max(best_decode_tps_, rec.decode_tps);
        last_prefill_diag_  = pre_diag;
        last_decode_diag_   = dec_diag;
        last_stress_metrics_ = sm;
    } else {
        rec.accepted        = false;
        rec.rolled_back     = true;
        rec.decision_reason = "kept previous best (no throughput improvement)";
    }

    history_.push_back(rec);

    return nlohmann::json{
        {"ok", true},
        {"trial", rec.to_json()},
        {"numerical_equivalence", {
            {"passed", equiv_ok},
            {"max_logit_abs_diff", max_abs_diff},
            {"tolerance", cfg_.max_logit_abs_diff},
            {"tokens_match", tokens_match},
            {"ref_next_token", ref_next_token_},
            {"cand_next_token", cand_next_tok},
        }},
        {"prefill_diagnosis", pre_diag.to_json()},
        {"decode_diagnosis", dec_diag.to_json()},
        {"best_prefill_tps", best_prefill_tps_},
        {"best_decode_tps", best_decode_tps_},
    };
}

nlohmann::json McpOptServer::tool_get_optimization_history() {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& h : history_) arr.push_back(h.to_json());
    return nlohmann::json{
        {"ok", true},
        {"trial_count", history_.size()},
        {"baseline_prefill_tps", baseline_prefill_tps_},
        {"baseline_decode_tps", baseline_decode_tps_},
        {"best_prefill_tps", best_prefill_tps_},
        {"best_decode_tps", best_decode_tps_},
        {"best_plan_hash", best_result_.primary_artifact.compute_plan_hash()},
        {"best_overrides", best_result_.primary_artifact.schedule.to_json()},
        {"trials", arr},
    };
}

nlohmann::json McpOptServer::tool_commit_compiled_artifact(const nlohmann::json& args, bool& out_is_error) {
    out_is_error = false;
    std::string out_path = cfg_.output_path;
    if (args.is_object() && args.contains("output_path") && args.at("output_path").is_string()) {
        const std::string p = args.at("output_path").get<std::string>();
        if (!p.empty()) out_path = p;
    }

    best_result_.primary_artifact.opt_mode = OptMode::Ai;
    for (auto& sl : best_result_.slave_artifacts) sl.opt_mode = OptMode::Ai;
    best_result_.primary_artifact.opt_metadata["ai_opt"] = tool_get_optimization_history();

    if (!out_path.empty()) {
        std::string err;
        if (!save_aot_compile_result(best_result_, out_path, &err)) {
            out_is_error = true;
            return nlohmann::json{{"ok", false}, {"error", "Failed to save AI-optimized artifact: " + err}};
        }
        committed_paths_ = best_result_.written_paths;
    }

    return nlohmann::json{
        {"ok", true},
        {"opt_mode", "ai"},
        {"plan_hash", best_result_.primary_artifact.compute_plan_hash()},
        {"written_paths", committed_paths_},
        {"best_prefill_tps", best_prefill_tps_},
        {"best_decode_tps", best_decode_tps_},
    };
}

nlohmann::json McpOptServer::call_tool_locked(const std::string& name, const nlohmann::json& args, bool& out_is_error) {
    out_is_error = false;
    if (!initialized_) {
        out_is_error = true;
        return nlohmann::json{{"ok", false}, {"error", "McpOptServer is not initialized"}};
    }
    if (name == "get_hardware_and_model_profile") {
        return tool_get_hardware_and_model_profile();
    }
    if (name == "run_hot_diagnosis") {
        return tool_run_hot_diagnosis(args);
    }
    if (name == "list_tuning_knobs") {
        return tool_list_tuning_knobs();
    }
    if (name == "propose_and_benchmark_schedule") {
        return tool_propose_and_benchmark_schedule(args, out_is_error);
    }
    if (name == "get_optimization_history") {
        return tool_get_optimization_history();
    }
    if (name == "commit_compiled_artifact") {
        return tool_commit_compiled_artifact(args, out_is_error);
    }
    out_is_error = true;
    return nlohmann::json{
        {"ok", false},
        {"error", "Unknown or disallowed tool '" + name + "' (MCP optimizer strictly prohibits code modification)"},
    };
}

std::optional<nlohmann::json> McpOptServer::handle_jsonrpc_object(const nlohmann::json& req) {
    if (!req.is_object()) {
        return make_jsonrpc_error(nullptr, -32600, "Invalid Request: expected JSON object");
    }
    const bool has_id = req.contains("id") && !req.at("id").is_null();
    const nlohmann::json id = has_id ? req.at("id") : nlohmann::json(nullptr);
    const std::string method = (req.contains("method") && req.at("method").is_string())
                                   ? req.at("method").get<std::string>()
                                   : "";
    if (method.empty()) {
        if (!has_id) return std::nullopt;
        return make_jsonrpc_error(id, -32600, "Invalid Request: missing method");
    }

    // Standard MCP notifications require no response
    if (method == "notifications/initialized" || method == "notifications/cancelled" ||
        method.rfind("notifications/", 0) == 0) {
        return std::nullopt;
    }

    if (method == "initialize") {
        nlohmann::json result = {
            {"protocolVersion", kMcpProtocolVersion},
            {"capabilities", {
                {"tools", {{"listChanged", false}}},
            }},
            {"serverInfo", {
                {"name", kMcpServerName},
                {"version", kMcpServerVersion},
            }},
            {"instructions",
             "llmoo MCP parametric optimization server. STRICT CONSTRAINT: ZERO CODE MODIFICATION. "
             "Use get_hardware_and_model_profile, run_hot_diagnosis, list_tuning_knobs, "
             "propose_and_benchmark_schedule, get_optimization_history, and commit_compiled_artifact."},
        };
        return make_jsonrpc_result(id, result);
    }

    if (method == "ping") {
        return make_jsonrpc_result(id, nlohmann::json::object());
    }

    if (method == "tools/list") {
        return make_jsonrpc_result(id, nlohmann::json{{"tools", tool_definitions()}});
    }

    if (method == "tools/call") {
        const nlohmann::json params = req.contains("params") && req.at("params").is_object()
                                          ? req.at("params")
                                          : nlohmann::json::object();
        const std::string tool_name = (params.contains("name") && params.at("name").is_string())
                                          ? params.at("name").get<std::string>()
                                          : "";
        const nlohmann::json tool_args = params.contains("arguments") && params.at("arguments").is_object()
                                             ? params.at("arguments")
                                             : nlohmann::json::object();
        if (tool_name.empty()) {
            return make_jsonrpc_error(id, -32602, "tools/call requires params.name");
        }

        // Reject any disallowed / unknown tool immediately with JSON-RPC -32602
        const auto allowed = exposed_tool_names();
        if (std::find(allowed.begin(), allowed.end(), tool_name) == allowed.end()) {
            return make_jsonrpc_error(
                id, -32602,
                "Disallowed or unknown tool '" + tool_name + "' (only 6 parametric optimization tools are exposed)");
        }

        std::lock_guard<std::mutex> lk(mu_);
        bool is_err = false;
        nlohmann::json payload = call_tool_locked(tool_name, tool_args, is_err);
        nlohmann::json result = {
            {"content", nlohmann::json::array({
                {{"type", "text"}, {"text", payload.dump()}},
            })},
            {"structuredContent", payload},
            {"isError", is_err},
        };
        return make_jsonrpc_result(id, result);
    }

    if (!has_id) return std::nullopt;
    return make_jsonrpc_error(id, -32601, "Method not found: " + method);
}

std::optional<std::string> McpOptServer::handle_jsonrpc_message(const std::string& raw_json) {
    nlohmann::json req;
    try {
        req = nlohmann::json::parse(raw_json);
    } catch (const std::exception& ex) {
        return make_jsonrpc_error(nullptr, -32700, std::string("Parse error: ") + ex.what()).dump();
    }
    auto resp = handle_jsonrpc_object(req);
    if (!resp.has_value()) return std::nullopt;
    return resp->dump();
}

bool McpOptServer::serve_stdio(std::istream& in, std::ostream& out) {
    std::string line;
    while (std::getline(in, line)) {
        // Strip trailing CR
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        // Auto-detect LSP-style Content-Length framing vs NDJSON
        if (line.rfind("Content-Length:", 0) == 0 || line.rfind("content-length:", 0) == 0) {
            const size_t content_len = static_cast<size_t>(std::strtoull(line.c_str() + 15, nullptr, 10));
            // Drain remaining header lines until blank line
            std::string hdr;
            while (std::getline(in, hdr)) {
                if (!hdr.empty() && hdr.back() == '\r') hdr.pop_back();
                if (hdr.empty()) break;
            }
            if (content_len == 0) continue;
            std::string body(content_len, '\0');
            if (!in.read(body.data(), static_cast<std::streamsize>(content_len))) break;
            auto reply = handle_jsonrpc_message(body);
            if (reply.has_value()) {
                out << "Content-Length: " << reply->size() << "\r\n\r\n" << *reply;
                out.flush();
            }
        } else {
            auto reply = handle_jsonrpc_message(line);
            if (reply.has_value()) {
                out << *reply << "\n";
                out.flush();
            }
        }
    }
    return true;
}

bool McpOptServer::serve_http(const std::string& host, int port, std::string* out_err) {
#if !LLMOO_MCP_HAS_HTTPLIB
    (void)host;
    (void)port;
    if (out_err) *out_err = "HTTP MCP transport unavailable (built without cpp-httplib)";
    return false;
#else
    auto svr = std::make_unique<httplib::Server>();
    svr->set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization"},
    });
    svr->Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) { res.status = 204; });

    svr->Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {
            {"status", "ok"},
            {"server", kMcpServerName},
            {"version", kMcpServerVersion},
            {"protocolVersion", kMcpProtocolVersion},
            {"initialized", initialized_},
            {"code_modification_allowed", false},
        };
        res.set_content(j.dump(), "application/json");
    });

    auto handle_rpc = [this](const httplib::Request& req, httplib::Response& res) {
        auto reply = handle_jsonrpc_message(req.body);
        if (!reply.has_value()) {
            res.status = 202;
            res.set_content("", "application/json");
            return;
        }
        res.status = 200;
        res.set_content(*reply, "application/json");
    };
    svr->Post("/mcp", handle_rpc);
    svr->Post("/rpc", handle_rpc);

    if (!svr->bind_to_port(host, port)) {
        if (out_err) *out_err = "Failed to bind MCP HTTP server on " + host + ":" + std::to_string(port);
        return false;
    }

    http_state_->server = std::move(svr);
    http_state_->running.store(true, std::memory_order_release);
    std::fprintf(stderr, "[llmoo mcp-opt] MCP HTTP server listening on http://%s:%d/mcp (ZERO code modification)\n",
                 host.c_str(), port);
    http_state_->server->listen_after_bind();
    http_state_->running.store(false, std::memory_order_release);
    return true;
#endif
}

void McpOptServer::stop_http() {
#if LLMOO_MCP_HAS_HTTPLIB
    if (http_state_ && http_state_->server && http_state_->running.load(std::memory_order_acquire)) {
        http_state_->server->stop();
    }
#endif
}

// ============================================================================
// Built-in Automated MCP Client/Driver (`llmoo compile -Opt=ai --auto-ai-session`)
// ============================================================================
bool run_auto_ai_mcp_session(McpOptServer&      server,
                             const std::string& output_path,
                             std::string*       out_summary,
                             std::string*       out_err) {
    int rpc_id = 1;
    auto rpc = [&](const std::string& method, const nlohmann::json& params, nlohmann::json& out_res) -> bool {
        nlohmann::json req = {
            {"jsonrpc", "2.0"},
            {"id", rpc_id++},
            {"method", method},
            {"params", params},
        };
        auto reply = server.handle_jsonrpc_object(req);
        if (!reply.has_value() || reply->contains("error")) {
            if (out_err) {
                *out_err = "MCP RPC '" + method + "' failed: " +
                           (reply.has_value() ? reply->dump() : std::string("no response"));
            }
            return false;
        }
        out_res = reply->at("result");
        return true;
    };

    auto call_tool = [&](const std::string& name, const nlohmann::json& args, nlohmann::json& out_payload) -> bool {
        nlohmann::json res;
        if (!rpc("tools/call", {{"name", name}, {"arguments", args}}, res)) return false;
        if (res.contains("structuredContent")) {
            out_payload = res.at("structuredContent");
        } else if (res.contains("content") && res.at("content").is_array() && !res.at("content").empty()) {
            out_payload = nlohmann::json::parse(res.at("content")[0].at("text").get<std::string>());
        }
        return !res.value("isError", false);
    };

    // 1. initialize + notifications/initialized
    nlohmann::json init_res;
    if (!rpc("initialize", {{"protocolVersion", kMcpProtocolVersion}, {"clientInfo", {{"name", "llmoo-auto-ai"}, {"version", "0.1.0"}}}}, init_res)) {
        return false;
    }
    (void)server.handle_jsonrpc_object({{"jsonrpc", "2.0"}, {"method", "notifications/initialized"}, {"params", nlohmann::json::object()}});

    // 2. tools/list
    nlohmann::json list_res;
    if (!rpc("tools/list", nlohmann::json::object(), list_res)) return false;

    // 3. get_hardware_and_model_profile
    nlohmann::json profile;
    if (!call_tool("get_hardware_and_model_profile", nlohmann::json::object(), profile)) {
        if (out_err) *out_err = "get_hardware_and_model_profile failed";
        return false;
    }

    // 4. run_hot_diagnosis
    nlohmann::json diag;
    if (!call_tool("run_hot_diagnosis", nlohmann::json::object(), diag)) {
        if (out_err) *out_err = "run_hot_diagnosis failed";
        return false;
    }

    // 5. list_tuning_knobs
    nlohmann::json knobs;
    if (!call_tool("list_tuning_knobs", nlohmann::json::object(), knobs)) {
        if (out_err) *out_err = "list_tuning_knobs failed";
        return false;
    }

    // 6. Propose targeted parametric schedules (zero code modification!)
    const std::vector<nlohmann::json> proposals = {
        {
            {"label", "ai-fused-prefill-decode"},
            {"overrides", {
                {"prefill_fuse_qkv", true},
                {"prefill_fuse_gate_up", true},
                {"decode_fuse_qkv", true},
                {"decode_fuse_gate_up", true},
                {"decode_fuse_residual_norm", true},
                {"decode_fuse_lmhead_argmax", true},
            }},
        },
        {
            {"label", "ai-tiled-chunk-256-fast-gemv"},
            {"overrides", {
                {"prefill_chunk_size", 256},
                {"prefill_kernel_variant", "tiled_qmm"},
                {"decode_kernel_variant", "fast_gemv"},
                {"decode_fuse_lmhead_argmax", true},
            }},
        },
    };
    for (const auto& prop : proposals) {
        nlohmann::json trial_res;
        (void)call_tool("propose_and_benchmark_schedule", prop, trial_res);
    }

    // 7. get_optimization_history
    nlohmann::json hist;
    if (!call_tool("get_optimization_history", nlohmann::json::object(), hist)) {
        if (out_err) *out_err = "get_optimization_history failed";
        return false;
    }

    // 8. commit_compiled_artifact
    nlohmann::json commit_args = nlohmann::json::object();
    if (!output_path.empty()) commit_args["output_path"] = output_path;
    nlohmann::json commit_res;
    if (!call_tool("commit_compiled_artifact", commit_args, commit_res)) {
        if (out_err) *out_err = "commit_compiled_artifact failed: " + commit_res.dump();
        return false;
    }

    if (out_summary) {
        std::ostringstream os;
        os << "[llmoo -Opt=ai] Completed automated MCP JSON-RPC 2.0 session ("
           << list_res["tools"].size() << " parametric tools, ZERO code modification)\n"
           << "  Baseline : prefill=" << hist.value("baseline_prefill_tps", 0.0)
           << " tok/s, decode=" << hist.value("baseline_decode_tps", 0.0) << " tok/s\n"
           << "  Best     : prefill=" << hist.value("best_prefill_tps", 0.0)
           << " tok/s, decode=" << hist.value("best_decode_tps", 0.0) << " tok/s\n"
           << "  Trials   : " << hist.value("trial_count", 0)
           << " | Plan Hash: " << commit_res.value("plan_hash", "") << "\n";
        if (commit_res.contains("written_paths") && commit_res["written_paths"].is_array() &&
            !commit_res["written_paths"].empty()) {
            os << "  Artifacts: ";
            for (size_t i = 0; i < commit_res["written_paths"].size(); ++i) {
                if (i > 0) os << ", ";
                os << commit_res["written_paths"][i].get<std::string>();
            }
            os << "\n";
        }
        *out_summary = os.str();
    }
    return true;
}

} // namespace llmoo::opt
