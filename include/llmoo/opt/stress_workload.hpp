#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace llmoo {

#ifndef LLMOO_HAS_OP_TELEMETRY
#define LLMOO_HAS_OP_TELEMETRY 1
struct OpTelemetryEntry {
    int         step_idx       = 0;
    int         op_begin       = 0;
    int         op_end         = 0;
    std::string step_kind;
    std::string weight_name;
    DType       planned_dtype  = DType::UNKNOWN;
    DType       executed_dtype = DType::UNKNOWN;
    bool        used_fast_path = true;
    double      latency_us     = 0.0;
    size_t      bytes_read     = 0;
};
#endif

namespace opt {

struct StressRequest {
    int64_t     t_offset_ms       = 0;
    std::string endpoint          = "/v1/completions";
    std::string prompt;
    std::string shared_prefix;          // Common leading prefix (non-empty for repeated-prefix / overlapping slices)
    std::string category          = "unique"; // "unique" | "overlap_prefix" | "recorded"
    int         max_tokens        = 24;
    double      temperature       = 0.0;
    double      top_p             = 1.0;
    bool        stream            = false;
    int         expected_inflight = 1;
    int         max_ctx           = 4096;
    double      overlap_fraction  = 0.0; // Sliding-window overlap with previous chunk in [0, 1]
};

struct NovelStressOptions {
    int    total_requests          = 16;
    double overlap_ratio           = 0.5;   // Fraction of requests using shared prefix + 50%..75% sliding window
    size_t unique_chunk_chars      = 600;
    size_t shared_prefix_chars     = 480;
    size_t overlap_window_chars    = 560;
    double window_overlap_frac     = 0.625; // Clamped to [0.50, 0.75]
    int    max_tokens              = 24;
    int    max_ctx                 = 4096;
    int    concurrency             = 4;
    bool   include_chinese_prompts = true;
};

struct StressWorkload {
    std::string                source_name;
    std::vector<StressRequest> requests;
    int                        unique_count         = 0;
    int                        overlap_prefix_count = 0;
    int                        recorded_count       = 0;

    bool empty() const noexcept { return requests.empty(); }
};

struct StressRunOptions {
    int   concurrency             = 4;
    int   max_ctx                 = 4096;
    int   kv_pages                = 256;
    int   page_size               = 16;
    DType kv_dtype                = DType::F16;
    int   max_tokens_cap          = 24;
    int   max_requests            = 0; // 0 => run all workload requests
    bool  enable_op_telemetry     = true;
    bool  respect_arrival_offsets = false;
};

struct StressRequestResult {
    int         request_index     = 0;
    std::string category;
    int         prompt_tokens     = 0;
    int         prefix_hit_tokens = 0;
    int         completion_tokens = 0;
    double      prefill_ms        = 0.0;
    double      decode_ms         = 0.0;
    double      total_ms          = 0.0;
    bool        ok                = false;
    std::string error;
    std::vector<OpTelemetryEntry>    op_telemetry;
    std::vector<RunnerStepTelemetry> runner_telemetry;
};

struct StressRunMetrics {
    int     total_requests          = 0;
    int     succeeded_requests      = 0;
    int     failed_requests         = 0;
    int     concurrency             = 1;
    int     max_ctx                 = 4096;
    int     kv_pages                = 256;
    int     page_size               = 16;
    DType   kv_dtype                = DType::F16;
    int64_t total_prompt_tokens     = 0;
    int64_t total_prefix_hit_tokens = 0;
    int64_t total_completion_tokens = 0;
    double  wall_time_ms            = 0.0;
    double  p50_latency_ms          = 0.0;
    double  p95_latency_ms          = 0.0;
    double  mean_latency_ms         = 0.0;
    double  aggregate_prefill_tps   = 0.0;
    double  aggregate_decode_tps    = 0.0;
    double  prefix_hit_rate         = 0.0; // [0.0, 1.0]
    std::vector<StressRequestResult> per_request;
    std::vector<OpTelemetryEntry>    op_telemetry;
    std::vector<RunnerStepTelemetry> runner_telemetry;
};

// Executor callback for generic stress runner (returns per-request timing + telemetry).
using StressRequestExecutor = std::function<StressRequestResult(int req_idx, const StressRequest& req)>;

// Locate default bundled sample novel (`tests/fixtures/sample_novel.txt`) if present.
std::string default_sample_novel_path();

// Sample-free novel stress generator from raw UTF-8 text (Chinese + English safe).
// Produces both:
//   (a) unique non-overlapping analytical chunks ("Analyze characters, events, and motivations...")
//   (b) overlapping / repeated-prefix chunks (shared chapter background prefix + 50%..75% sliding window)
StressWorkload build_novel_stress_workload_from_text(const std::string&        novel_text,
                                                     const NovelStressOptions& opts        = {},
                                                     const std::string&        source_name = "<memory>");

// Sample-free novel stress generator reading `novel_path` (falls back to default sample novel / built-in text if empty).
StressWorkload build_novel_stress_workload(const std::string&        novel_path = "",
                                           const NovelStressOptions& opts       = {});

// Recorded trace loader for JSONL traces written by `llmoo server --record <trace.jsonl>`.
bool load_recorded_workload(const std::string& jsonl_path,
                            StressWorkload&    out_workload,
                            std::string*       out_error = nullptr);

// Multi-threaded stress runner using a custom request execution callback.
StressRunMetrics run_stress_workload(const StressWorkload&        workload,
                                     const StressRunOptions&      opts,
                                     const StressRequestExecutor& executor);

// Multi-threaded stress runner driving a loaded `Model` with server KV parameters
// (max_ctx, kv_pages, page_size, kv_dtype) and Radix/block prefix hit tracking.
StressRunMetrics run_stress_workload(Model&                  model,
                                     const StressWorkload&   workload,
                                     const StressRunOptions& opts = {});

// Multi-threaded stress runner driving a `CompiledModelRunner` (`.llmooc` artifact)
// with per-op telemetry collection for `-Opt=hot` and `-Opt=ai` diagnosis.
StressRunMetrics run_stress_workload(CompiledModelRunner&    runner,
                                     const StressWorkload&   workload,
                                     const StressRunOptions& opts = {});

// Format StressRunMetrics as either a concise human report or RFC-8259 JSON.
std::string format_stress_metrics(const StressRunMetrics& metrics, bool as_json = false);

} // namespace opt
} // namespace llmoo
