#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/ir/ops.hpp"
#include "llmoo/oom/token.hpp"

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::oom {

struct Expr;
struct Stmt;
using ExprPtr = std::shared_ptr<Expr>;
using StmtPtr = std::shared_ptr<Stmt>;

struct DimExpr {
    bool    is_wildcard = false; // `_` (auto-inferred from weight / upstream)
    bool    is_ellipsis = false; // `..` (leading rank wildcard matching zero or more dims)
    ExprPtr expr;                // concrete or symbolic scalar expression
    ExprPtr default_expr;        // optional `_(default)` fallback for wildcard
    SourceSpan span;
};

struct TensorTypeNode {
    DType                dtype = DType::F32;
    std::string          dtype_text;
    std::vector<DimExpr> dims;
    SourceSpan           span;
};

struct NamedArg {
    std::string name; // empty for positional args
    SourceSpan  name_span;
    ExprPtr     value;
};

struct Expr {
    enum class Kind : uint8_t {
        IntLit,
        FloatLit,
        BoolLit,
        StringLit,
        Ident,
        Member,     // base.field
        Index,      // base[idx]
        Unary,      // -x, !x
        Binary,     // a + b, a == b, ...
        Ternary,    // cond ? a : b
        Call,       // fn(args...) or obj.method(args...)
        Pipe,       // lhs >> rhs_call
        ListLit,    // [a, b, ...]
        TupleLit,   // (a, b, ...)
        DictLit,    // { "k": v, ... }
    };

    Kind                    kind = Kind::IntLit;
    SourceSpan              span;
    int64_t                 int_val   = 0;
    double                  float_val = 0.0;
    bool                    bool_val  = false;
    std::string             str_val;    // StringLit / Ident / field / op / callee name
    TokenKind               op        = TokenKind::Eof;
    ExprPtr                 lhs;
    ExprPtr                 rhs;
    ExprPtr                 cond;
    std::vector<NamedArg>   args;
    std::vector<ExprPtr>    elements;
    std::vector<std::pair<std::string, ExprPtr>> dict_entries;
    std::vector<SourceSpan>                      dict_key_spans;
};

struct WeightDecl {
    std::string              name;
    SourceSpan               name_span;
    ExprPtr                  tensor_name_expr;
    TensorTypeNode           type;
    bool                     is_optional = false;
    bool                     is_frozen   = false;
    std::string              fallback_weight;
    SourceSpan               fallback_span;
    InitType                 init_type   = InitType::HeNormal;
    bool                     has_init    = false;
    SourceSpan               span;
};

struct PrefixDecl {
    std::string name;
    SourceSpan  name_span;
    ExprPtr     prefix_expr;
    SourceSpan  span;
};

struct CacheDecl {
    std::string name;
    SourceSpan  name_span;
    CacheMode   mode  = CacheMode::Append;
    DType       dtype = DType::F16;
    ExprPtr     len_expr;
    DimExpr     dim_expr;
    SourceSpan  span;
};

struct WeightMapEntry {
    std::string from;
    SourceSpan  from_span;
    std::string to;
    SourceSpan  to_span;
};

struct BlockDecl {
    std::string                 name;         // instance name (<inst_name>, or == import_alias in shorthand form)
    SourceSpan                  name_span;
    std::string                 import_alias; // <imported_alias>
    SourceSpan                  alias_span;
    bool                        is_shorthand = false; // true for `block <alias> ...;`
    ExprPtr                     prefix_expr;  // optional `("<sub_prefix>")`
    bool                        has_mapping  = false;
    std::vector<WeightMapEntry> mapping;
    SourceSpan                  span;
};

struct LayerDecl {
    std::string             name;
    SourceSpan              name_span;
    ExprPtr                 count_expr;
    ExprPtr                 prefix_expr;
    std::vector<WeightDecl> weights;
    std::vector<PrefixDecl> prefixes;
    std::vector<BlockDecl>  blocks;
    SourceSpan              span;
};

struct Stmt {
    enum class Kind : uint8_t {
        Let,         // let [mut] name [: Type] = expr;
        TupleLet,    // let (a, b, ...) = expr;
        Assign,      // name = expr;
        For,         // for var in start..end { body }
        While,       // while cond { body }
        If,          // if cond { then } else { else }
        Return,      // return expr;
        ExprStmt,    // expr; (e.g. side-effect op)
        // Arch-only declarations:
        Weight,
        Prefix,
        Cache,
        Layer,
        Block,
    };

    Kind                           kind = Kind::Let;
    SourceSpan                     span;
    std::string                    name;
    SourceSpan                     name_span;
    bool                           is_mut = false;
    std::optional<TensorTypeNode>  type_ann;
    std::string                    scalar_type_ann;  // Optional non-tensor annotation (e.g. DatasetSpec, int, float)
    SourceSpan                     scalar_type_span;
    std::vector<std::string>       tuple_names;
    std::vector<SourceSpan>        tuple_spans;
    ExprPtr                        expr;
    ExprPtr                        range_start;
    ExprPtr                        range_end;
    std::vector<StmtPtr>           body;
    std::vector<StmtPtr>           else_body;
    WeightDecl                     weight_decl;
    PrefixDecl                     prefix_decl;
    CacheDecl                      cache_decl;
    LayerDecl                      layer_decl;
    BlockDecl                      block_decl;
};

struct ForwardParam {
    std::string                   name;
    SourceSpan                    name_span;
    bool                          is_arch = false;
    SourceSpan                    arch_type_span;
    std::optional<TensorTypeNode> tensor_type;
    SourceSpan                    span;
};

struct ArchFn {
    bool                 present = false;
    std::string          cfg_param = "cfg";
    SourceSpan           cfg_param_span;
    SourceSpan           name_span;
    SourceSpan           span;
    std::vector<StmtPtr> body;
};

struct ForwardFn {
    bool                        present = false;
    SourceSpan                  name_span;
    SourceSpan                  span;
    std::vector<ForwardParam>   params;
    TensorTypeNode              return_type;
    std::vector<TensorTypeNode> tuple_return_types;
    bool                        has_return_type = false;
    std::vector<StmtPtr>        body;
};

struct TrainParam {
    std::string name;
    SourceSpan  name_span;
    bool        is_arch   = false;
    bool        is_config = false;
    std::string type_name;
    SourceSpan  type_span;
    SourceSpan  span;
};

struct TrainFn {
    bool                    present         = false;
    SourceSpan              name_span;
    SourceSpan              span;
    std::vector<TrainParam> params;
    bool                    has_return_type = false;
    std::string             return_type_name;
    SourceSpan              return_type_span;
    std::vector<StmtPtr>    body;
};

struct HelperParam {
    enum class Kind : uint8_t {
        Arch,
        Layer,
        Prefix,
        Tensor,
        Scalar,
    };
    Kind                          kind = Kind::Tensor;
    std::string                   name;
    SourceSpan                    name_span;
    std::string                   type_name;
    std::string                   layer_group; // e.g. "blk" in Layer<blk>, empty for shorthand Layer
    SourceSpan                    type_span;
    SourceSpan                    layer_group_span;
    std::optional<TensorTypeNode> tensor_type;
    SourceSpan                    span;
};

struct HelperFn {
    std::string                 name;
    SourceSpan                  name_span;
    SourceSpan                  span;
    std::vector<HelperParam>    params;
    TensorTypeNode              return_type;
    std::vector<TensorTypeNode> tuple_return_types;
    bool                        has_return_type = false;
    std::vector<StmtPtr>        body;
};

enum class ScheduleKind : uint8_t {
    Moe,
    Serving,
    Compute,
};

struct OptimizeParam {
    enum class Kind : uint8_t {
        MoeSchedule,
        ServingSchedule,
        ComputeSchedule,
        Arch,
        Unknown,
    };
    Kind        kind = Kind::Unknown;
    std::string name;
    SourceSpan  name_span;
    std::string type_name;
    SourceSpan  type_span;
    SourceSpan  span;
};

struct OptimizeFn {
    std::string                name;
    SourceSpan                 name_span;
    std::string                target_fn;
    SourceSpan                 target_fn_span;
    SourceSpan                 attr_span;
    ScheduleKind               schedule_kind = ScheduleKind::Moe;
    std::vector<OptimizeParam> params;
    std::vector<StmtPtr>       body;
    SourceSpan                 span;
};

struct ImportDecl {
    std::string                 path;
    SourceSpan                  path_span;
    std::string                 alias;
    SourceSpan                  alias_span;
    bool                        has_explicit_alias = false;
    bool                        has_mapping        = false;
    std::vector<WeightMapEntry> mapping;
    SourceSpan                  span;
};

struct ImportCppDecl {
    std::string spec;
    SourceSpan  spec_span;
    std::string alias;
    SourceSpan  alias_span;
    bool        has_explicit_alias = false;
    SourceSpan  span;
};

struct ServiceDirective {
    bool                  present = false;
    std::string           kind;     // e.g. "video" | "llm" | "image" | "tts" | "asr" | "embedding"
    SourceSpan            kind_span;
    std::string           endpoint; // e.g. "/v1/videos/generations"
    std::vector<NamedArg> args;
    SourceSpan            span;
};

struct BundleDirective {
    bool                     present = false;
    std::vector<std::string> match_globs;
    std::vector<SourceSpan>  match_spans;
    SourceSpan               span;
};

struct WeightsBindDecl {
    std::string           name;
    SourceSpan            name_span;
    ExprPtr               path_expr;
    std::vector<NamedArg> args; // optional, residency, lora, lora_strength, cfg_key, tokenizer
    SourceSpan            span;
};

struct ModuleInstDecl {
    std::string           name;
    SourceSpan            name_span;
    std::string           import_alias;
    SourceSpan            alias_span;
    std::vector<NamedArg> args; // weights=<handle>, config key=value overrides
    SourceSpan            span;
};

struct MainParam {
    std::string                   name;
    SourceSpan                    name_span;
    std::string                   type_name; // "Request" | "State" | "Config" | "int" | "float" | "bool" | "string" | "bytes" | "dict" | "tensor"
    SourceSpan                    type_span;
    std::optional<TensorTypeNode> tensor_type;
    ExprPtr                       default_expr;
    SourceSpan                    span;
};

struct MainFn {
    bool                          present = false;
    SourceSpan                    name_span;
    SourceSpan                    span;
    std::vector<MainParam>        params;
    bool                          has_return_type = false;
    std::string                   return_type_name;
    SourceSpan                    return_type_span;
    std::optional<TensorTypeNode> return_tensor_type;
    std::vector<StmtPtr>          body;
};

struct ConfigDirective {
    std::string              key;
    SourceSpan               key_span;
    std::vector<std::string> str_values;
    std::vector<SourceSpan>  value_spans;
    SourceSpan               span;
};

struct OomModule {
    std::vector<std::string>     arch_names;
    SourceSpan                   arch_attr_span;
    std::vector<std::string>     pipeline_names;
    SourceSpan                   pipeline_attr_span;
    ServiceDirective             service_decl;
    BundleDirective              bundle_decl;
    std::vector<ConfigDirective> config_directives;
    std::vector<std::string>     llm_end_flags;
    std::string                  encoder_plugin;
    std::string                  decoder_plugin;
    bool                         has_use_directive   = false;
    bool                         use_from_forward    = false;
    bool                         use_inside_arch     = false;
    bool                         use_valid_placement = true;
    std::string                  use_placement_error;
    std::string                  use_model_path;
    SourceSpan                   use_attr_span;
    SourceSpan                   use_path_span;
    std::vector<ImportDecl>      imports;
    std::vector<ImportCppDecl>   cpp_imports;
    std::vector<WeightsBindDecl> weights_decls;
    std::vector<ModuleInstDecl>  module_decls;
    ArchFn                       arch_fn;
    ForwardFn                    forward_fn;
    TrainFn                      train_fn;
    MainFn                       main_fn;
    std::vector<HelperFn>        helper_fns;
    std::vector<OptimizeFn>      optimize_fns;

    bool is_executable() const noexcept {
        return main_fn.present || !pipeline_names.empty() ||
               service_decl.present || bundle_decl.present;
    }

    bool has_pipeline_decls() const noexcept {
        return is_executable() || !cpp_imports.empty() ||
               !weights_decls.empty() || !module_decls.empty();
    }

    bool has_graph_decls() const noexcept {
        return arch_fn.present || forward_fn.present || train_fn.present;
    }
};

// Returns the directories from $LLMOO_ARCH (colon-separated on POSIX)
std::vector<std::string> get_llmoo_arch_dirs();

// Parse `.oom` source code into AST with rich source spans & diagnostics
bool parse_oom(const std::string& source, OomModule& out_mod, std::vector<Diagnostic>& out_diags);

// Virtual `.oom` file registry (populated by embedded arch/*.oom & unit tests) and import resolver
void register_virtual_oom_file(const std::string& virtual_path, std::string source);
void unregister_virtual_oom_file(const std::string& virtual_path);

// RAII thread-local virtual `.oom` file overlay (used by OomLspSession / Browser VFS without global pollution)
class ScopedVirtualOomOverlay {
public:
    explicit ScopedVirtualOomOverlay(const std::unordered_map<std::string, std::string>* files);
    ~ScopedVirtualOomOverlay();
    ScopedVirtualOomOverlay(const ScopedVirtualOomOverlay&) = delete;
    ScopedVirtualOomOverlay& operator=(const ScopedVirtualOomOverlay&) = delete;

private:
    const std::unordered_map<std::string, std::string>* prev_ = nullptr;
};

bool resolve_oom_import(const std::string& import_path,
                        const std::string& base_dir,
                        std::string&       out_source,
                        std::string&       out_resolved_id,
                        std::string*       out_disk_path = nullptr);

// Parse dtype keyword string (`f32`, `f16`, `bf16`, `i32`, `i64`, `q8_0`, `q4_0`, `q4_k`, `q6_k`)
std::optional<DType> parse_oom_dtype(const std::string& s);
std::string          oom_dtype_str(DType dt);

} // namespace llmoo::oom
