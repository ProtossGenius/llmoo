#pragma once

#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/dp_compiler.hpp"
#include "llmoo/ir/hw_prober.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/opt/hot_optimizer.hpp"
#include "llmoo/opt/stress_workload.hpp"

#include <atomic>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace llmoo::opt {

struct McpOptServerConfig {
    AotCompileOptions  compile_opts;
    std::string        model_path;
    std::string        oom_path;
    std::string        output_path;
    std::string        workload_jsonl_path;
    std::string        novel_path;
    StressRunOptions   stress_opts;
    NovelStressOptions novel_opts;
    double             max_logit_abs_diff       = 1e-3;
    double             regression_tolerance_pct = 0.5;
    double             slowdown_threshold       = 2.5;
};

struct McpTrialRecord {
    int               trial_id           = 0;
    std::string       label;
    std::string       plan_hash;
    ScheduleOverrides overrides;
    double            prefill_tps        = 0.0;
    double            decode_tps         = 0.0;
    double            p95_latency_ms     = 0.0;
    double            prefix_hit_rate    = 0.0;
    double            max_logit_abs_diff = 0.0;
    bool              tokens_match       = true;
    int               degradation_count  = 0;
    bool              accepted           = false;
    bool              rolled_back        = false;
    std::string       decision_reason;

    nlohmann::json to_json() const;
};

// Standard MCP JSON-RPC 2.0 Server for `-Opt=ai` parametric schedule optimization.
//
// STRICT SECURITY & ENGINEERING CONSTRAINT: ZERO CODE MODIFICATION!
// Exposes ONLY 6 parametric schedule/placement/kernel tools:
//   1. get_hardware_and_model_profile
//   2. run_hot_diagnosis
//   3. list_tuning_knobs
//   4. propose_and_benchmark_schedule (verifies logit/token equivalence + zero regression)
//   5. get_optimization_history
//   6. commit_compiled_artifact
class McpOptServer {
public:
    McpOptServer();
    ~McpOptServer();

    McpOptServer(const McpOptServer&)            = delete;
    McpOptServer& operator=(const McpOptServer&) = delete;

    // Initialize from model file on disk (probes hardware, compiles Round-0 baseline, captures reference logits).
    bool init(const McpOptServerConfig& cfg, std::string* out_err = nullptr);

    // In-memory initialization (ideal for unit tests without touching disk).
    bool init_in_memory(const ModelIR&               raw_ir,
                        const ModelConfig&           model_cfg,
                        const io::ParsedModel&       parsed_model,
                        const ProbedHardwareProfile& hw,
                        const StressWorkload&        workload,
                        const McpOptServerConfig&    cfg,
                        std::string*                 out_err = nullptr);

    bool is_initialized() const noexcept { return initialized_; }

    // Process one JSON-RPC 2.0 request/notification string.
    // Returns std::nullopt for notifications (e.g. `notifications/initialized`) where no reply must be emitted.
    std::optional<std::string> handle_jsonrpc_message(const std::string& raw_json);
    std::optional<nlohmann::json> handle_jsonrpc_object(const nlohmann::json& req);

    // Serve MCP JSON-RPC 2.0 over stdio (auto-detects NDJSON lines and Content-Length framing).
    // Works locally AND remotely over `ssh <host> ".../llmoo mcp-opt ..."`.
    bool serve_stdio(std::istream& in, std::ostream& out);

    // Serve MCP JSON-RPC 2.0 over HTTP (`POST /mcp`, `POST /rpc`, `GET /health`).
    bool serve_http(const std::string& host, int port, std::string* out_err = nullptr);
    void stop_http();

    const AotCompileResult&           best_compile_result() const noexcept { return best_result_; }
    const std::vector<McpTrialRecord>& history() const noexcept { return history_; }
    const std::vector<std::string>&    committed_paths() const noexcept { return committed_paths_; }

    static std::vector<std::string> exposed_tool_names();

private:
    bool init_baseline_locked(std::string* out_err);
    bool capture_reference_logits(CompiledModelRunner& runner,
                                  std::vector<float>&  out_logits,
                                  int32_t&             out_next_tok,
                                  std::string*         out_err);

    nlohmann::json tool_definitions() const;
    nlohmann::json call_tool_locked(const std::string& name, const nlohmann::json& args, bool& out_is_error);

    nlohmann::json tool_get_hardware_and_model_profile();
    nlohmann::json tool_run_hot_diagnosis(const nlohmann::json& args);
    nlohmann::json tool_list_tuning_knobs();
    nlohmann::json tool_propose_and_benchmark_schedule(const nlohmann::json& args, bool& out_is_error);
    nlohmann::json tool_get_optimization_history();
    nlohmann::json tool_commit_compiled_artifact(const nlohmann::json& args, bool& out_is_error);

    mutable std::mutex         mu_;
    bool                       initialized_ = false;
    McpOptServerConfig         cfg_;
    ModelIR                    raw_ir_;
    ModelConfig                model_cfg_;
    io::ParsedModel            parsed_model_;
    ModelManifest              manifest_;
    ProbedHardwareProfile      hw_;
    StressWorkload             workload_;
    DpFeedbackProfile          feedback_;

    AotCompileResult           best_result_;
    double                     baseline_prefill_tps_ = 0.0;
    double                     baseline_decode_tps_  = 0.0;
    double                     best_prefill_tps_     = 0.0;
    double                     best_decode_tps_      = 0.0;
    bool                       baseline_benchmarked_ = false;

    std::vector<int32_t>       equiv_probe_tokens_;
    std::vector<float>         ref_logits_;
    int32_t                    ref_next_token_       = 0;

    DegradationReport          last_prefill_diag_;
    DegradationReport          last_decode_diag_;
    StressRunMetrics           last_stress_metrics_;

    std::vector<McpTrialRecord> history_;
    std::vector<std::string>    committed_paths_;

    struct HttpState;
    std::unique_ptr<HttpState> http_state_;
};

// Automated self-contained MCP JSON-RPC 2.0 client/driver for `llmoo compile -Opt=ai --auto-ai-session`.
// Exercises the exact MCP protocol end-to-end:
//   initialize -> notifications/initialized -> tools/list -> get_hardware_and_model_profile
//   -> run_hot_diagnosis -> list_tuning_knobs -> propose_and_benchmark_schedule
//   -> get_optimization_history -> commit_compiled_artifact.
bool run_auto_ai_mcp_session(McpOptServer&      server,
                             const std::string& output_path = "",
                             std::string*       out_summary = nullptr,
                             std::string*       out_err     = nullptr);

} // namespace llmoo::opt
