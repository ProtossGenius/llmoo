#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/graph.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace llmoo::oom {

// Extensible value type for `dataset(...)` key=value attributes inside `fn train`
using TrainAttrVariant = std::variant<std::string, int64_t, double, bool, std::vector<std::string>>;

struct TrainAttrValue : TrainAttrVariant {
    using TrainAttrVariant::variant;
    using TrainAttrVariant::operator=;

    std::string              get_string(const std::string& def = "") const;
    int64_t                  get_int(int64_t def = 0) const;
    double                   get_double(double def = 0.0) const;
    bool                     get_bool(bool def = false) const;
    std::vector<std::string> get_string_list() const;
    std::vector<double>      get_double_list() const;
    std::vector<int64_t>     get_int_list() const;
};

// Compiled training specification extracted from optional `fn train(a: Arch, cfg: Config) -> TrainSpec`
struct CompiledTrainSpec {
    bool present = false;

    // Dataset spec (extensible to any format & custom key=value attributes)
    std::string                                     dataset_format;
    std::unordered_map<std::string, TrainAttrValue> dataset_attrs;

    // Optimizer spec
    std::string optimizer_type = "adamw";
    double      lr             = 0.001;
    double      weight_decay   = 0.0;
    double      beta1          = 0.9;
    double      beta2          = 0.999;
    double      grad_clip      = 1.0;
    std::string lr_schedule    = "constant";
    int         warmup_steps   = 0;

    // Training loop & logging
    std::string              loss_type   = "cross_entropy";
    int                      epochs      = 5;
    int                      batch_size  = 64;
    int                      seed        = 42;
    int                      log_every   = 10;
    std::string              log_format;
    std::vector<std::string> metrics;

    // Checkpoint spec
    std::string checkpoint_path;
    std::string checkpoint_format = "auto";
    bool        save_best         = true;
    int         save_every_epochs = 1;

    // Convenience typed accessors into `dataset_attrs`
    bool                     has_dataset_attr(const std::string& key) const;
    std::string              get_string(const std::string& key, const std::string& def = "") const;
    int64_t                  get_int(const std::string& key, int64_t def = 0) const;
    double                   get_double(const std::string& key, double def = 0.0) const;
    bool                     get_bool(const std::string& key, bool def = false) const;
    std::vector<std::string> get_string_list(const std::string& key) const;
};

// Render Rust/Clang-style multi-line human-readable diagnostics with source context, carets, and hints
std::string format_oom_diagnostics_human(const std::string&             source,
                                         const std::vector<Diagnostic>& diags,
                                         const std::string&             filename = "<script.oom>");

// Fast AST-level check for whether a `.oom` script defines `fn train(...)`
bool oom_has_train_fn(const std::string& source);

#define LLMOO_HAS_USE_SYNC_API 1
#define LLMOO_HAS_SHEBANG_AND_ARCH_ENV 1
#define LLMOO_HAS_OPTIMIZE_AST 1

// Extract and resolve the model path from `@use("...")` inside a `.oom` script
// Searches: exact/tilde path, relative to oom file dir, CWD, $LLMOO_MODELS, ~/.llmoo/models, web/assets
std::string resolve_oom_script_use_model_path(const std::string& oom_file_path,
                                              const std::string& oom_source = "");

// Returns the directories from $LLMOO_ARCH (colon-separated on POSIX)
std::vector<std::string> get_llmoo_arch_dirs();

// Custom header-only model metadata reader callback (used by Browser VFS / tests / LSP)
using ModelHeaderReadFn =
    std::function<bool(const std::string& resolved_path, io::ParsedModel& out_meta, std::string* err)>;

// Persistent `@use("...")` synchronization status (never deletes `@use(...)`)
enum class OomUseSyncStatus : uint8_t {
    NoUse = 0,          // No @use(...) in file
    InvalidPlacement,   // E055: @use(...) not directly above fn arch
    MissingTarget,      // Target path/dir does not exist -> ignored cleanly!
    InspectError,       // Target exists on disk/VFS, but corrupted header
    InSync,             // Target exists and current fn arch matches @use
    Inserted,           // Target exists and fn arch was missing/empty -> synthesized
    Conflict,           // E056: Target exists and current fn arch differs from @use
    Applied             // Target exists, differed, and apply_conflict=true overwrote fn arch (keeping @use!)
};

struct OomUseSyncResult {
    OomUseSyncStatus status = OomUseSyncStatus::NoUse;
    bool             ok     = true;
    bool             changed = false;
    std::string      use_path;
    std::string      current_arch;
    std::string      synthesized_arch;
    std::string      new_source;   // Full .oom source with @use(...) preserved directly above synthesized fn arch
    std::string      unified_diff; // Clean unified diff (- current fn arch / + @use fn arch)
    std::string      error_message;
};

// Synthesize an idiomatic, strongly-typed `fn arch(cfg: Config) -> Arch { ... }` from header-only model metadata
std::string synthesize_arch_fn_from_model(const io::ParsedModel& meta);

// Reverse-infer an idiomatic, strongly-typed `fn arch(cfg: Config) -> Arch { ... }` from `fn forward`
std::string synthesize_arch_fn_from_forward(const OomModule&   mod,
                                            const std::string& base_dir = "");

// Synchronize persistent `@use("path/to/model")` with `fn arch(cfg: Config) -> Arch { ... }` (never deletes `@use`)
OomUseSyncResult sync_oom_use_directive(const std::string&       source,
                                        bool                     apply_conflict = false,
                                        const std::string&       base_dir       = "",
                                        const ModelHeaderReadFn& custom_reader  = nullptr);

// Legacy helper: forwards to persistent non-deleting `sync_oom_use_directive(..., apply_conflict=true)`
bool expand_oom_use_directives(const std::string&       source,
                               std::string&             out_rewritten_source,
                               bool*                    out_changed,
                               std::string*             out_error     = nullptr,
                               const std::string&       base_dir      = "",
                               const ModelHeaderReadFn& custom_reader = nullptr);

// Default clean, zero-diagnostic 3-function `.oom` skeleton (`@arch`, `fn arch`, `fn forward`, `fn train`)
std::string default_oom_skeleton(const std::string& arch_name = "custom_model");

struct OomCompileOptions {
    bool              apply_use = false; // --apply-use: ignore E056 conflict and apply latest @use
    std::string       base_dir;
    std::string       source_name = "<script.oom>";
    ModelHeaderReadFn header_reader = nullptr;
    std::string*      out_applied_source = nullptr; // populated when apply_use or Inserted updates source
};

bool compile_oom_to_ir_ex(const std::string&       source,
                          const ModelConfig&       cfg,
                          const TensorShapeMap&    weight_shapes,
                          ModelIR&                 out_ir,
                          const OomCompileOptions& opts,
                          std::string*             out_error = nullptr);

bool compile_oom_file_to_ir_ex(const std::string&    file_path,
                               const ModelConfig&    cfg,
                               const TensorShapeMap& weight_shapes,
                               ModelIR&              out_ir,
                               bool                  apply_use = false,
                               std::string*          out_error = nullptr);

// Lower a `.oom` source script into `ModelIR` given runtime `ModelConfig` and loaded `TensorShapeMap`
bool compile_oom_to_ir(const std::string&    source,
                       const ModelConfig&    cfg,
                       const TensorShapeMap& weight_shapes,
                       ModelIR&              out_ir,
                       std::string*          out_error = nullptr,
                       const std::string&    base_dir  = "");

// Lower a `.oom` source file on disk into `ModelIR`
bool compile_oom_file_to_ir(const std::string&    file_path,
                            const ModelConfig&    cfg,
                            const TensorShapeMap& weight_shapes,
                            ModelIR&              out_ir,
                            std::string*          out_error = nullptr);

// Extract resolved `ParamSpec` list from `fn arch(cfg: Config) -> Arch` (replaces manual `ModelSpec`!)
bool extract_oom_param_specs(const std::string&      source,
                             const ModelConfig&      cfg,
                             std::vector<ParamSpec>& out_params,
                             std::string*            out_error = nullptr,
                             const std::string&      base_dir  = "");

// Extract resolved `CompiledTrainSpec` from optional `fn train(a: Arch, cfg: Config) -> TrainSpec`
bool extract_oom_train_spec(const std::string& source,
                            const ModelConfig& cfg,
                            CompiledTrainSpec& out_spec,
                            std::string*       out_error = nullptr,
                            const std::string& base_dir  = "");

// Extract `.oom`-schema-driven Safetensors weight layout & config-inference hints from a Normal `.oom` AST
bool extract_weight_load_hints(const OomModule&     mod,
                               const std::string&   base_dir,
                               io::WeightLoadHints& out_hints);

bool extract_weight_load_hints_from_source(const std::string&   source,
                                           const std::string&   base_dir,
                                           io::WeightLoadHints& out_hints);

// Match a Safetensors checkpoint's raw tensor names against registered Normal `.oom` schemas
// (via `io_arch` if already known, or by structural weight-pattern matching across `ArchRegistry` + `$LLMOO_ARCH`)
bool auto_match_oom_weight_load_hints(const std::vector<std::string>& raw_tensor_names,
                                      std::string&                    io_arch,
                                      io::WeightLoadHints&            out_hints);

// Test whether a tensor key matches a `.oom` weight pattern (where `{ident}` matches `[0-9]+`).
bool match_oom_weight_pattern(const std::string& pattern, const std::string& key);

} // namespace llmoo::oom
