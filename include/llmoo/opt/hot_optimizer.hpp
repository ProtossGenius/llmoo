#pragma once

#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/dp_compiler.hpp"
#include "llmoo/ir/hw_prober.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/opt/stress_workload.hpp"

#include <iosfwd>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace llmoo::opt {

// ============================================================================
// Interactive Multi-Thread Compile Prompt Helper
// ============================================================================
struct MultithreadPromptResult {
    bool prompted           = false;
    bool multithread        = true;
    int  cpu_threads        = 4;
    int  server_concurrency = 4;
};

// Interactive prompt required when neither --multithread/--threads/--concurrency nor --opt-config
// specifies multi-threading. Accepts empty Enter (or EOF / assume_yes) as hardware defaults.
MultithreadPromptResult prompt_multithread_compile_config(std::istream& in,
                                                          std::ostream& out,
                                                          int           hw_default_threads,
                                                          int           default_concurrency = 4,
                                                          bool          assume_yes          = false);

// ============================================================================
// Graph Degradation Assertions (Catches Silent Q5_0/Q4_K/Q8_0 -> F16/F32 Fallbacks)
// ============================================================================
enum class DegradationKind : uint8_t {
    DtypeDegradation    = 0, // Planned quantized weight silently ran as F16/F32/BF16
    UnfusedSlowFallback = 1, // Planned fused step or fast path fell back to slow unfused kernel
    SevereSlowdown      = 2, // Measured latency_us exceeded planned estimate by slowdown_threshold
};

const char* degradation_kind_name(DegradationKind k) noexcept;

struct DegradationFinding {
    DegradationKind kind           = DegradationKind::DtypeDegradation;
    std::string     phase;          // "prefill" | "decode"
    int             step_idx       = 0;
    int             op_begin       = 0;
    int             op_end         = 0;
    std::string     step_kind;
    std::string     tensor_name;
    DType           planned_dtype  = DType::UNKNOWN;
    DType           executed_dtype = DType::UNKNOWN;
    double          estimated_us   = 0.0;
    double          actual_us      = 0.0;
    double          slowdown_ratio = 1.0;
    std::string     message;

    nlohmann::json to_json() const;
};

struct DegradationReport {
    bool                            passed                  = true;
    int                             dtype_degradation_count = 0;
    int                             unfused_fallback_count  = 0;
    int                             severe_slowdown_count   = 0;
    std::vector<DegradationFinding> findings;
    std::string                     summary;

    nlohmann::json to_json() const;
};

// Compares every executed OpTelemetryEntry against CompiledPhasePlan:
//   - catches quantized (Q5_0 / Q4_K / Q8_0 / ...) weights silently running as F16 / F32 / BF16
//   - catches unfused / slow-path fallbacks (!used_fast_path or SingleOp when Fused planned)
//   - catches severe latency regressions vs planned estimate, reporting exact op index + tensor name + slowdown
DegradationReport assert_no_dtype_degradation(const CompiledPhasePlan&             plan,
                                              const std::vector<OpTelemetryEntry>& telemetry,
                                              double                               slowdown_threshold = 2.5);

DegradationReport assert_no_dtype_degradation(const CompiledPhasePlan&                plan,
                                              const std::vector<RunnerStepTelemetry>& telemetry,
                                              double                                  slowdown_threshold = 2.5);

// ============================================================================
// -Opt=hot 4 Stopping Criteria & Zero-Regression Guard
// ============================================================================
enum class HotStopReason : uint8_t {
    NotStopped            = 0,
    NoDegradedOpsLeft     = 1, // (1) No degraded/optimizable ops left
    WithinTheoreticalWall = 2, // (2) Measured throughput within target_gap_pct (default 12%) of theoretical wall
    DiminishingReturns    = 3, // (3) < 1.5% gain for 2 consecutive rounds
    FixedPointPlanHash    = 4, // (4) Graph plan hash unchanged (fixed-point)
    MaxRoundsReached      = 5,
};

const char* hot_stop_reason_name(HotStopReason r) noexcept;

struct HotStopCheckInput {
    int         round_index              = 0;
    int         max_rounds               = 6;
    bool        has_degraded_or_opt_ops  = false;
    double      measured_prefill_tps     = 0.0;
    double      measured_decode_tps      = 0.0;
    double      theo_prefill_tps         = 0.0;
    double      theo_decode_tps          = 0.0;
    double      target_gap_pct           = 12.0; // Default 12% of theoretical wall
    double      last_gain_pct            = 0.0;
    int         consecutive_low_gain     = 0;
    double      min_gain_pct             = 1.5;  // Default < 1.5% gain
    int         low_gain_rounds_required = 2;    // Default 2 consecutive rounds
    std::string prev_plan_hash;
    std::string curr_plan_hash;
};

HotStopReason evaluate_hot_stop_condition(const HotStopCheckInput& in) noexcept;

// Zero-Regression Guard: returns true if candidate regresses Prefill OR Decode vs best-so-far beyond tolerance_pct.
bool is_regression_vs_best(double cand_prefill_tps,
                           double cand_decode_tps,
                           double best_prefill_tps,
                           double best_decode_tps,
                           double tolerance_pct = 0.5) noexcept;

// Build/update DP measured timing feedback table from captured RunnerStepTelemetry.
void update_dp_feedback_from_telemetry(const std::vector<RunnerStepTelemetry>& telemetry,
                                       DpFeedbackProfile&                      io_feedback);

// ============================================================================
// Iterative `-Opt=hot` Optimizer
// ============================================================================
struct HotOptOptions {
    AotCompileOptions  compile_opts;
    std::string        model_path;
    std::string        oom_path;
    std::string        workload_jsonl_path; // Optional trace from `llmoo server --record`
    std::string        novel_path;          // Optional novel path (defaults to bundled sample_novel.txt)
    int                max_rounds                  = 6;
    double             target_gap_pct              = 12.0;
    double             min_gain_pct                = 1.5;
    int                consecutive_low_gain_rounds = 2;
    double             regression_tolerance_pct    = 0.5;
    double             slowdown_threshold          = 2.5;
    StressRunOptions   stress_opts;
    NovelStressOptions novel_opts;
    bool               verbose                     = true;
};

struct HotRoundRecord {
    int               round         = 0;
    std::string       plan_hash;
    std::string       mutation_desc;
    ScheduleOverrides overrides;
    StressRunMetrics  stress_metrics;
    DegradationReport prefill_diag;
    DegradationReport decode_diag;
    double            gain_pct      = 0.0;
    bool              accepted      = true;
    bool              rolled_back   = false;
    std::string       reject_reason;

    nlohmann::json to_json() const;
};

struct HotOptResult {
    bool                        ok                   = false;
    std::string                 error;
    AotCompileResult            best_compile_result;
    HotStopReason               stop_reason          = HotStopReason::NotStopped;
    std::vector<HotRoundRecord> rounds;
    double                      baseline_prefill_tps = 0.0;
    double                      baseline_decode_tps  = 0.0;
    double                      best_prefill_tps     = 0.0;
    double                      best_decode_tps      = 0.0;
    std::string                 report_log;

    nlohmann::json to_json() const;
};

// File-based `-Opt=hot` iterative compilation entrypoint (for `llmoo compile -Opt=hot`).
bool run_hot_optimization(const HotOptOptions& opts, HotOptResult& out_result);

// In-memory `-Opt=hot` entrypoint (ideal for unit tests & MCP server re-use without re-reading disk).
bool run_hot_optimization_in_memory(const ModelIR&               raw_ir,
                                    const ModelConfig&           cfg,
                                    const io::ParsedModel&       parsed_model,
                                    const ProbedHardwareProfile& hw,
                                    const HotOptOptions&         opts,
                                    const StressWorkload&        workload,
                                    HotOptResult&                out_result);

} // namespace llmoo::opt
