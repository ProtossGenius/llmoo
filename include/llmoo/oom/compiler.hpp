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

// Custom header-only model metadata reader callback (used by Browser VFS / tests / LSP)
using ModelHeaderReadFn =
    std::function<bool(const std::string& resolved_path, io::ParsedModel& out_meta, std::string* err)>;

// Synthesize an idiomatic, strongly-typed `fn arch(cfg: Config) -> Arch { ... }` from header-only model metadata
std::string synthesize_arch_fn_from_model(const io::ParsedModel& meta);

// Expand `@use("path/to/model")` into a synthesized `fn arch(cfg: Config) -> Arch { ... }` and remove `@use(...)`
bool expand_oom_use_directives(const std::string&       source,
                               std::string&             out_rewritten_source,
                               bool*                    out_changed,
                               std::string*             out_error     = nullptr,
                               const std::string&       base_dir      = "",
                               const ModelHeaderReadFn& custom_reader = nullptr);

// Default clean, zero-diagnostic 3-function `.oom` skeleton (`@arch`, `fn arch`, `fn forward`, `fn train`)
std::string default_oom_skeleton(const std::string& arch_name = "custom_model");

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

} // namespace llmoo::oom
