#pragma once

#include "llmoo/backend/backend.hpp"
#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/hw_prober.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

// Optional measured timing feedback table from -Opt=hot / -Opt=ai stress runs
// Refines Level-1 hyper-edge DP costs and Level-2 inter-slave link costs directly from hardware telemetry.
struct DpFeedbackProfile {
    std::unordered_map<int, double>         measured_prefill_op_us;   // op_idx -> latency_us
    std::unordered_map<int, double>         measured_decode_op_us;    // op_idx -> latency_us
    std::unordered_map<std::string, double> measured_prefill_edge_us; // "op_begin:op_end[:variant]" -> latency_us
    std::unordered_map<std::string, double> measured_decode_edge_us;  // "op_begin:op_end[:variant]" -> latency_us
    double                                  measured_link_latency_us     = 0.0;
    double                                  measured_link_bandwidth_gbps = 0.0;

    static std::string make_edge_key(int op_begin, int op_end, const std::string& variant = "") {
        std::string k = std::to_string(op_begin) + ":" + std::to_string(op_end);
        if (!variant.empty()) {
            k.push_back(':');
            k += variant;
        }
        return k;
    }
};

struct LayerMemoryAccounting {
    int    layer_idx               = -1;
    int    op_begin                = 0;
    int    op_end                  = 0;
    size_t unique_new_weight_bytes = 0; // Weights first introduced at this layer (shared weights counted once)
    size_t total_ref_weight_bytes  = 0; // Total weight bytes referenced by ops in this layer
    size_t kv_cache_bytes          = 0; // Exact KV/state cache bytes for this layer at (max_ctx, concurrency, kv_dtype)
    size_t activation_workspace    = 0; // Per-layer activation workspace bytes

    size_t total_layer_bytes() const noexcept {
        return unique_new_weight_bytes + kv_cache_bytes + activation_workspace;
    }
};

struct AotCompileResult {
    // For SingleGpu: role == Single.
    // For GpuCpu / MultiMachine: role == Master, and slave_artifacts holds [gpu-slave, cpu-slave] or [slave-0..K-1].
    AotArtifact                        primary_artifact;
    std::vector<AotArtifact>           slave_artifacts;
    std::vector<std::string>           written_paths;
    std::vector<LayerMemoryAccounting> layer_memory;
    std::string                        compile_log;
};

// Detects shared-weight equivalence classes across ModelIR::ops (e.g., layers 4..12 reusing identical weights)
std::vector<SharedWeightClass> analyze_shared_weight_classes(const ModelIR&        ir,
                                                             const TensorShapeMap& weight_shapes);

// Computes exact per-layer unique_new_weight_bytes + kv_cache_bytes + activation_workspace
std::vector<LayerMemoryAccounting> compute_layer_memory_accounting(const CompiledIR&         compiled,
                                                                   const ModelConfig&        cfg,
                                                                   const TensorShapeMap&     weight_shapes,
                                                                   const AotCompileOptions&  opts);

// Derives output file paths:
// - SingleGpu: out_master_path = <path> (ensuring .llmooc), out_slave_paths = {}
// - GpuCpu:    <base>-master.llmooc, <base>-gpu-slave.llmooc, <base>-cpu-slave.llmooc
// - MultiMachine: <base>-master.llmooc, <base>-slave-0.llmooc .. <base>-slave-<K-1>.llmooc
void derive_artifact_output_paths(const std::string&        base_or_out_path,
                                  CompileMode               mode,
                                  int                       num_slaves,
                                  std::string&              out_master_path,
                                  std::vector<std::string>& out_slave_paths);

// Two-Level Model+Hardware-Aware Constrained DAG DP Compiler (in-memory graph entrypoint)
bool compile_aot_graph(const ModelIR&               raw_ir,
                       const ModelConfig&           cfg,
                       const TensorShapeMap&        weight_shapes,
                       const ProbedHardwareProfile& hw,
                       const AotCompileOptions&     opts,
                       AotCompileResult&            out_result,
                       const DpFeedbackProfile*     feedback      = nullptr,
                       const ModelManifest*         manifest_hint = nullptr,
                       std::string*                 out_err       = nullptr);

// Writes primary_artifact (and slave_artifacts for GpuCpu / MultiMachine) to disk and populates written_paths
bool save_aot_compile_result(AotCompileResult&  result,
                             const std::string& output_path,
                             std::string*       out_err = nullptr);

// High-level file entrypoint for `llmoo compile -m <model_path>`:
// Inspects model header metadata (< 5ms, ~0 MB weight RAM unless bundle_weights=true), resolves .oom architecture,
// probes hardware (cached under ~/.llmoo/hw_cache), runs Two-Level DP, and writes .llmooc artifact(s) if opts.output_path is set.
bool compile_aot_model(const std::string&       model_path,
                       const AotCompileOptions& opts,
                       AotCompileResult&        out_result,
                       const std::string&       oom_path       = "",
                       const DpFeedbackProfile* feedback       = nullptr,
                       Backend*                 active_backend = nullptr,
                       std::string*             out_err        = nullptr);

} // namespace llmoo
