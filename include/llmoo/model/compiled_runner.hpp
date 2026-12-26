#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/core/string.hpp"
#include "llmoo/core/types.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/model/model.hpp"
#include "llmoo/model/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llmoo {

struct CompiledRunnerOptions {
    std::string preferred_backend;      // "" => use artifact's platform.primary_backend or auto
    bool        verify_manifest = true; // Verify model file tensors match artifact ModelManifest
    int         cpu_threads     = 0;    // 0 => use artifact schedule/options cpu_threads
    bool        enable_profiling = false;
    // Optional TCP target overrides for MultiMachine (index-aligned with topology.slaves, e.g. {"127.0.0.1:19101", "127.0.0.1:19102"})
    std::vector<std::string> slave_endpoint_overrides;
};

struct RunnerStepTelemetry {
    int         step_idx       = 0;
    int         op_begin       = 0;
    int         op_end         = 0;
    std::string phase;         // "prefill" | "decode"
    std::string slave_id;      // "single" | "gpu-slave" | "cpu-slave" | "slave-k"
    std::string step_kind;
    std::string weight_name;
    DType       planned_dtype  = DType::UNKNOWN;
    DType       executed_dtype = DType::UNKNOWN;
    bool        used_fast_path = true;
    double      latency_us     = 0.0;
    size_t      bytes_read     = 0;

#ifdef LLMOO_HAS_OP_TELEMETRY
    OpTelemetryEntry to_op_telemetry() const {
        return OpTelemetryEntry{
            step_idx, op_begin, op_end, step_kind, weight_name,
            planned_dtype, executed_dtype, used_fast_path, latency_us, bytes_read
        };
    }
#endif
};

struct SlaveRuntimeStats {
    std::string slave_id;
    std::string backend_name;
    size_t      loaded_weight_count = 0;
    size_t      loaded_weight_bytes = 0;
    size_t      allocated_kv_bytes  = 0;
    int         op_begin            = 0;
    int         op_end              = 0;
};

// Direct Loadable Artifact Runtime:
// Skips .oom parsing & compile_ir completely; executes SingleGpu, threaded GpuCpu (lock-free zero-copy ring buffer
// with filtered per-slave weight loading), or TCP MultiMachine plans directly.
class CompiledModelRunner {
public:
    CompiledModelRunner();
    ~CompiledModelRunner();

    CompiledModelRunner(const CompiledModelRunner&)            = delete;
    CompiledModelRunner& operator=(const CompiledModelRunner&) = delete;
    CompiledModelRunner(CompiledModelRunner&&) noexcept;
    CompiledModelRunner& operator=(CompiledModelRunner&&) noexcept;

    // Load .llmooc (or *-master.llmooc + sibling *-slave.llmooc files) and bind weights from model_path_override
    // (or manifest.model_path_hint / bundled_weights_blob when model_path_override is empty).
    bool init(const std::string&           artifact_path,
              const std::string&           model_path_override = "",
              const CompiledRunnerOptions& opts                = {});

    // In-memory initialization (ideal for unit tests and hot/AI evaluation without re-reading GBs from disk)
    bool init_from_artifacts(const AotArtifact&              primary_artifact,
                             const std::vector<AotArtifact>& slave_artifacts,
                             const io::ParsedModel&          parsed_model,
                             const CompiledRunnerOptions&    opts             = {},
                             std::unique_ptr<Backend>        custom_primary   = nullptr,
                             std::unique_ptr<Backend>        custom_secondary = nullptr);

    bool               is_initialized() const noexcept;
    const std::string& last_error() const noexcept;

    const AotArtifact&      artifact() const noexcept;
    const ModelConfig&      config() const noexcept;
    const ByteBpeTokenizer& tokenizer() const noexcept;
    const char*             backend_name() const noexcept;

    std::vector<int32_t>     encode(const String& text) const;
    String                   decode_token(int32_t token_id) const;
    int                      vocab_size() const noexcept;
    bool                     is_stop_token(int32_t token_id) const noexcept;
    std::vector<std::string> llm_end_flags() const;

    void reset_caches();
    void truncate_caches(int n_past);

    // Phase-dispatched forward: uses prefill_plan when tokens.size() > 1 and decode_plan when tokens.size() == 1
    bool forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits);
    bool forward_tokens_greedy(const std::vector<int32_t>& tokens, int n_past, int32_t& out_next_token);
    bool decode_greedy_steps(int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens);

    // Concurrent multi-request pipeline execution: overlaps Stage-0 (request r+1) with Stage-1 (request r)
    bool forward_pipeline_batch(const std::vector<std::vector<int32_t>>& batch_tokens,
                                const std::vector<int>&                  batch_n_past,
                                std::vector<std::vector<float>>&         out_batch_logits);

    void          generate(const String& prompt, String& output, std::vector<int32_t>* out_tokens = nullptr);
    GenerateStats generate_stream(const String&              prompt,
                                  const GenerateOptions&     opts,
                                  const TokenStreamCallback& on_token);

    // Telemetry & diagnostics for -Opt=hot / -Opt=ai
    void                             set_profiling_enabled(bool enabled);
    std::vector<RunnerStepTelemetry> take_step_telemetry();
    std::vector<SlaveRuntimeStats>   slave_runtime_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Parse "host:port" (e.g. "0.0.0.0:19101", "127.0.0.1:19101", ":19101")
bool parse_host_port(const std::string& host_port, std::string& out_host, int& out_port);

// Blocking TCP slave daemon for `llmoo slave --artifact <slave.llmooc> [-m <model>] --listen <host:port>`
// When model_path is empty or does not exist locally, starts in zero-download awaiting_weights mode and
// receives only its assigned weight shard streamed from Master over TCP.
bool run_slave_server(const std::string& slave_artifact_path,
                      const std::string& model_path,
                      const std::string& listen_host,
                      int                listen_port,
                      const std::string& preferred_backend = "",
                      std::string*       out_err           = nullptr);

// Non-blocking background TCP slave server handle (for multi-machine loopback verification & embedded daemons)
class BackgroundSlaveServer {
public:
    BackgroundSlaveServer();
    ~BackgroundSlaveServer();

    BackgroundSlaveServer(const BackgroundSlaveServer&)            = delete;
    BackgroundSlaveServer& operator=(const BackgroundSlaveServer&) = delete;

    bool start(const AotArtifact&     slave_artifact,
               const io::ParsedModel& parsed_model,
               const std::string&     listen_host       = "127.0.0.1",
               int                    listen_port       = 0, // 0 => OS ephemeral port
               const std::string&     preferred_backend = "",
               std::string*           out_err           = nullptr);

    bool start_from_files(const std::string& slave_artifact_path,
                          const std::string& model_path,
                          const std::string& listen_host       = "127.0.0.1",
                          int                listen_port       = 0,
                          const std::string& preferred_backend = "",
                          std::string*       out_err           = nullptr);

    void              stop();
    bool              is_running() const noexcept;
    bool              is_awaiting_weights() const noexcept;
    int               bound_port() const noexcept;
    SlaveRuntimeStats runtime_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace llmoo
