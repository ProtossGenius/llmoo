#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/pass.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace llmoo {

inline constexpr const char* kAotArtifactMagic   = "LLMOOC01";
inline constexpr uint32_t    kAotArtifactVersion = 1;

enum class ArtifactRole : uint8_t {
    Single = 0,
    Master = 1,
    Slave  = 2,
};

enum class CompileMode : uint8_t {
    SingleGpu    = 0,
    GpuCpu       = 1,
    MultiMachine = 2,
};

enum class OptMode : uint8_t {
    Cold = 0,
    Hot  = 1,
    Ai   = 2,
};

const char*  artifact_role_name(ArtifactRole r) noexcept;
bool         parse_artifact_role(const std::string& s, ArtifactRole& out) noexcept;

const char*  compile_mode_name(CompileMode m) noexcept; // "single-gpu" | "gpu-cpu" | "multi-machine"
bool         parse_compile_mode(const std::string& s, CompileMode& out) noexcept;

const char*  opt_mode_name(OptMode m) noexcept;         // "cold" | "hot" | "ai"
bool         parse_opt_mode(const std::string& s, OptMode& out) noexcept;

bool         parse_dtype_str(const std::string& s, DType& out) noexcept;

// Mutable parametric knob table tuned by -Opt=hot & -Opt=ai WITHOUT modifying code
struct ScheduleOverrides {
    std::optional<bool> prefill_fuse_qkv;
    std::optional<bool> prefill_fuse_gate_up;
    std::optional<bool> prefill_fuse_residual_norm;
    std::optional<bool> prefill_fuse_rope_cache;
    std::optional<bool> prefill_fuse_elem_chain;

    std::optional<bool> decode_fuse_qkv;
    std::optional<bool> decode_fuse_gate_up;
    std::optional<bool> decode_fuse_residual_norm;
    std::optional<bool> decode_fuse_rope_cache;
    std::optional<bool> decode_fuse_elem_chain;
    std::optional<bool> decode_fuse_lmhead_argmax;

    int         prefill_chunk_size     = 0; // 0 => auto / full prompt
    std::string prefill_kernel_variant;     // "" => auto DP
    std::string decode_kernel_variant;      // "" => auto DP

    std::map<int, std::string>         per_layer_prefill_variant;
    std::map<int, std::string>         per_layer_decode_variant;
    std::map<std::string, std::string> per_dtype_prefill_variant; // e.g. "Q5_0" -> variant
    std::map<std::string, std::string> per_dtype_decode_variant;

    int                                forced_gpu_layer_count = -1; // -1 => auto DP
    std::map<std::string, std::string> pinned_shared_weight_groups; // weight_name -> slave_id

    std::optional<DType> kv_dtype_override;
    int                  kv_page_size_override = 0; // 0 => no override
    int                  cpu_threads_override  = 0; // 0 => no override

    nlohmann::json          to_json() const;
    static ScheduleOverrides from_json(const nlohmann::json& j);
};

struct AotCompileOptions {
    CompileMode              mode                      = CompileMode::SingleGpu;
    OptMode                  opt_mode                  = OptMode::Cold;
    bool                     multithread               = true;
    int                      cpu_threads               = 0;    // 0 => auto from hardware prober
    int                      server_concurrency        = 1;
    int                      max_ctx                   = 2048;
    DType                    kv_dtype                  = DType::F16;
    int                      kv_page_size              = 16;
    size_t                   vram_budget_bytes         = 0;    // 0 => auto (free_vram - safety_reserve)
    size_t                   vram_safety_reserve_bytes = 256ULL * 1024ULL * 1024ULL;
    bool                     force_split               = false;
    int                      prefill_len               = 512;
    int                      decode_ctx                = 64;
    bool                     bundle_weights            = false;
    std::string              preferred_backend;
    std::string              output_path;
    std::vector<std::string> slave_targets; // For MultiMachine: e.g. {"127.0.0.1:19101", "127.0.0.1:19102"}
    ScheduleOverrides        overrides;

    nlohmann::json          to_json() const;
    static AotCompileOptions from_json(const nlohmann::json& j);
};

struct TensorManifestEntry {
    std::string          name;
    std::vector<int64_t> dims;
    DType                dtype       = DType::F32;
    size_t               byte_size   = 0;
    uint64_t             file_offset = 0;

    nlohmann::json            to_json() const;
    static TensorManifestEntry from_json(const nlohmann::json& j);
};

struct ModelManifest {
    std::string                      model_path_hint;
    std::string                      arch_name;
    std::string                      format_name = "gguf";
    uint64_t                         file_size_bytes    = 0;
    std::string                      manifest_hash;
    size_t                           total_weight_bytes = 0;
    int                              vocab_size         = 0;
    ModelConfig                      model_config;
    std::vector<TensorManifestEntry> tensors;

    TensorShapeMap       to_shape_map() const;
    nlohmann::json       to_json() const;
    static ModelManifest from_json(const nlohmann::json& j);
};

struct PlatformCapabilitiesSummary {
    std::string primary_backend;
    std::string primary_device_name;
    std::string secondary_backend;
    std::string secondary_device_name;
    bool        is_unified_memory      = false;
    int         cpu_cores              = 1;
    int         configured_cpu_threads = 1;
    size_t      free_vram_bytes        = 0;
    size_t      usable_vram_bytes      = 0;
    size_t      total_ram_bytes        = 0;
    double      sustained_bw_gbps      = 0.0;
    double      peak_bw_gbps           = 0.0;
    double      peak_compute_tflops    = 0.0;
    double      cpu_sustained_bw_gbps  = 0.0;
    double      cpu_compute_tflops     = 0.0;
    std::string link_transport;
    double      link_latency_us        = 0.0;
    double      link_bandwidth_gbps    = 0.0;

    nlohmann::json                    to_json() const;
    static PlatformCapabilitiesSummary from_json(const nlohmann::json& j);
};

struct TheoreticalPerfSummary {
    double theo_prefill_tps             = 0.0;
    double theo_decode_sustained_tps    = 0.0;
    double theo_decode_peak_tps         = 0.0;
    double theo_concurrent_pipeline_tps = 0.0;
    double dp_estimated_prefill_us      = 0.0;
    double dp_estimated_decode_us       = 0.0;
    size_t total_weight_bytes           = 0;
    size_t active_weight_bytes_per_tok  = 0;
    size_t total_kv_bytes               = 0;
    size_t activation_workspace_bytes   = 0;
    size_t vram_used_bytes              = 0;
    size_t ram_used_bytes               = 0;
    double flops_per_tok                = 0.0;
    double arithmetic_intensity_decode  = 0.0;

    nlohmann::json               to_json() const;
    static TheoreticalPerfSummary from_json(const nlohmann::json& j);
};

// Per-step metadata aligned 1-to-1 with CompiledPhasePlan::compiled.exec_plan (for -Opt=hot degradation assertions)
struct PlannedStepMeta {
    int           step_idx              = 0;
    int           op_begin              = 0;
    int           op_end                = 0;
    FusedStepKind kind                  = FusedStepKind::SingleOp;
    std::string   primary_weight;
    DType         expected_weight_dtype = DType::UNKNOWN;
    std::string   kernel_variant        = "default";
    double        estimated_latency_us  = 0.0;
    size_t        estimated_bytes_read  = 0;
    double        estimated_flops       = 0.0;

    nlohmann::json        to_json() const;
    static PlannedStepMeta from_json(const nlohmann::json& j);
};

struct CompiledPhasePlan {
    std::string                  phase_name; // "prefill" | "decode"
    int                          nominal_tokens             = 1;
    CompiledIR                   compiled;
    std::vector<PlannedStepMeta> step_meta; // 1-to-1 with compiled.exec_plan
    double                       total_estimated_latency_us = 0.0;
    double                       estimated_tps              = 0.0;
    std::string                  plan_hash;

    nlohmann::json          to_json() const;
    static bool             from_json(const nlohmann::json& j, CompiledPhasePlan& out, std::string* out_err = nullptr);
};

struct SharedWeightClass {
    std::string      weight_name;
    int              reuse_count       = 0;
    std::vector<int> layer_indices;
    std::vector<int> op_indices;
    size_t           byte_size         = 0;
    DType            dtype             = DType::F32;
    double           utility_density   = 0.0; // saved_time_us / byte_size (scaled by reuse_count)
    std::string      assigned_slave_id;

    nlohmann::json          to_json() const;
    static SharedWeightClass from_json(const nlohmann::json& j);
};

struct TransportConfig {
    std::string transport       = "pinned_thread_shm"; // "zero_copy_unified" | "pinned_thread_shm" | "tcp_socket"
    size_t      ring_capacity   = 8;
    size_t      max_frame_bytes = 32ULL * 1024ULL * 1024ULL;
    bool        tcp_nodelay     = true;

    nlohmann::json        to_json() const;
    static TransportConfig from_json(const nlohmann::json& j);
};

struct SlaveSpec {
    std::string              slave_id;
    std::string              slave_artifact_path;
    std::string              target_machine = "local";
    std::string              backend_id;
    int                      op_begin        = 0;
    int                      op_end          = 0;
    int                      layer_begin     = -1;
    int                      layer_end       = -1;
    std::vector<std::string> boundary_in_slots;
    std::vector<std::string> boundary_out_slots;
    std::vector<std::string> assigned_weights;
    std::vector<std::string> assigned_caches;
    size_t                   weight_bytes     = 0;
    size_t                   kv_cache_bytes   = 0;
    size_t                   workspace_bytes  = 0;
    double                   stage_prefill_us = 0.0;
    double                   stage_decode_us  = 0.0;

    nlohmann::json  to_json() const;
    static SlaveSpec from_json(const nlohmann::json& j);
};

struct MasterTopology {
    std::vector<SlaveSpec> slaves;
    TransportConfig        transport;
    std::string            partition_policy = "A1";
    std::string            partition_rationale;
    bool                   is_split_active = false;
    int                    gpu_layers      = 0;
    int                    cpu_layers      = 0;
    double                 single_gpu_tps  = 0.0;
    double                 pipeline_tps    = 0.0;

    nlohmann::json       to_json() const;
    static MasterTopology from_json(const nlohmann::json& j);
};

struct BottleneckDiagnostic {
    std::string category;               // "MISSING_NATIVE_QUANT_KERNEL", "PREFILL_DEQUANT_DRAM_AMPLIFICATION",
                                        // "COMPUTE_PRECISION_CEILING_GAP", "UNFUSED_MULTI_PROJECTION",
                                        // "LOW_SM_OCCUPANCY_SKINNY_GEMV", "NON_MATMUL_LOGITS_NORM_ATTN",
                                        // "KERNEL_LAUNCH_SYNC_FLOOR", "HARDWARE_ROOFLINE_RIDGE_BOUND"
    std::string phase;                  // "prefill" | "decode" | "both"
    bool        tunable_by_schedule = false;
    int         affected_ops        = 0;
    double      estimated_loss_us   = 0.0;
    double      gap_share_pct       = 0.0;
    std::string summary;
    std::string code_optimization_hint;

    nlohmann::json             to_json() const;
    static BottleneckDiagnostic from_json(const nlohmann::json& j);
};

struct AotArtifact {
    uint32_t                    format_version  = kAotArtifactVersion;
    ArtifactRole                role            = ArtifactRole::Single;
    CompileMode                 compile_mode    = CompileMode::SingleGpu;
    OptMode                     opt_mode        = OptMode::Cold;
    std::string                 artifact_id;
    int64_t                     created_at_unix = 0;
    std::string                 compiler_log;

    ModelManifest               manifest;
    AotCompileOptions           options;
    ScheduleOverrides           schedule;
    PlatformCapabilitiesSummary platform;
    TheoreticalPerfSummary      theoretical;

    CompiledPhasePlan           prefill_plan;
    CompiledPhasePlan           decode_plan;

    std::vector<SharedWeightClass>    shared_weights;
    MasterTopology                    topology;
    SlaveSpec                         self_slave;
    nlohmann::json                    opt_metadata = nlohmann::json::object();

    std::vector<BottleneckDiagnostic> bottleneck_diagnostics;
    double                            measured_prefill_tps     = 0.0;
    double                            measured_decode_tps      = 0.0;
    double                            measured_prefill_eff_pct = 0.0;
    double                            measured_decode_eff_pct  = 0.0;

    // Populated only when options.bundle_weights == true (stored after JSON payload in binary .llmooc)
    std::vector<uint8_t>              bundled_weights_blob;

    std::string compute_plan_hash() const;
};

// Manifest helpers
std::string   compute_manifest_hash(const std::vector<TensorManifestEntry>& tensors, const std::string& arch_name);
ModelManifest build_model_manifest_from_shapes(const ModelConfig&    cfg,
                                               const TensorShapeMap& weight_shapes,
                                               const std::string&    path_hint  = "",
                                               int                   vocab_size = 0);
bool          build_model_manifest_from_file(const std::string& model_path,
                                             int                max_ctx,
                                             ModelManifest&     out_manifest,
                                             std::string*       out_err = nullptr);
bool          verify_model_manifest(const ModelManifest& manifest,
                                    const std::string&   model_path,
                                    std::string*         out_err = nullptr);

// CompiledIR JSON serialization
nlohmann::json serialize_compiled_ir_json(const CompiledIR& compiled);
bool           deserialize_compiled_ir_json(const nlohmann::json& j, CompiledIR& out, std::string* out_err = nullptr);

// AotArtifact file & JSON I/O (`LLMOOC01` + uint64_le json_len + json_bytes [+ optional bundled_weights_blob])
bool           is_aot_artifact_file(const std::string& path) noexcept;
nlohmann::json aot_artifact_to_json(const AotArtifact& art);
bool           aot_artifact_from_json(const nlohmann::json& j, AotArtifact& out, std::string* out_err = nullptr);

bool save_aot_artifact(const AotArtifact& art, const std::string& path, std::string* out_err = nullptr);
bool load_aot_artifact(const std::string& path, AotArtifact& out, std::string* out_err = nullptr);

// Formatted Roofline Gap & Unresolvable-by-Schedule Bottlenecks section
std::string format_bottleneck_diagnostics_section(const AotArtifact& art);

// Formatted report for `llmoo info <artifact.llmooc> [--json]`
std::string format_aot_artifact_info(const AotArtifact& art, bool as_json = false);

} // namespace llmoo
