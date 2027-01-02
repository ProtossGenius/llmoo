#pragma once

#include "llmoo/oom/ast.hpp"

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::oom {

// Symbolic dimension value for static shape checking & automatic inference
struct SymDim {
    bool                    is_unknown  = true;
    bool                    is_ellipsis = false; // `..` matching zero or more leading dimensions
    std::optional<int64_t>  concrete;
    std::string             expr_str; // normalized symbolic expression (e.g. "a.n_embd", "B", "L", "a.n_head * a.head_dim")

    static SymDim unknown() { return SymDim{true, false, std::nullopt, "_"}; }
    static SymDim ellipsis() { return SymDim{false, true, std::nullopt, ".."}; }
    static SymDim constant(int64_t v) { return SymDim{false, false, v, std::to_string(v)}; }
    static SymDim symbol(std::string s) { return SymDim{false, false, std::nullopt, std::move(s)}; }

    std::string to_string() const {
        if (is_ellipsis) return "..";
        if (is_unknown) return "_";
        if (concrete.has_value()) return std::to_string(*concrete);
        return expr_str.empty() ? "_" : expr_str;
    }
};

struct OomType {
    enum class Kind : uint8_t {
        Unknown,
        Error,
        Int,
        Float,
        Bool,
        String,
        IntList,
        FloatList,
        StrList,
        Config,
        Arch,
        LayerRef,
        Weight,
        Prefix,
        Cache,
        Block,
        Tensor,
        Tuple,
        DatasetSpec,
        OptimizerSpec,
        CheckpointSpec,
        TrainSpec,
        MoeSchedule,
        ServingSchedule,
        ComputeSchedule,
        Request,
        State,
        Response,
        Bytes,
        Dict,
        WeightsHandle,
        ModuleHandle,
        CppCodecHandle,
    };

    Kind                 kind = Kind::Unknown;
    DType                dtype = DType::F32;
    CacheMode            cache_mode = CacheMode::Append;
    std::vector<SymDim>  dims;
    std::vector<OomType> tuple_elems;
    std::string          ref_name; // layer name / weight name / cache name

    static OomType scalar(Kind k) { OomType t; t.kind = k; return t; }
    static OomType tensor(DType dt, std::vector<SymDim> d) {
        OomType t;
        t.kind  = Kind::Tensor;
        t.dtype = dt;
        t.dims  = std::move(d);
        return t;
    }

    std::string to_string() const;
    std::string human_type_label() const;
    std::string human_detail() const;
};

struct SymbolInfo {
    enum class Kind : uint8_t {
        Function,
        Param,
        Variable,
        Weight,
        Prefix,
        Cache,
        Layer,
        Block,
        LoopVar,
        Weights,
        Module,
        CppCodec,
    };
    std::string name;
    std::string container; // "arch", "forward", or layer name
    Kind        kind = Kind::Variable;
    OomType     type;
    std::string detail;
    SourceSpan  def_span;
};

struct ReferenceInfo {
    SourceSpan span;
    size_t     symbol_idx    = 0; // index into TypeCheckResult::symbols
    bool       is_member_ref = false; // true for `a.foo` / `b.bar` Member expressions
};

struct HoverEntry {
    SourceSpan  span;
    std::string markdown;
};

struct InlayHintEntry {
    int         line = 0;
    int         col  = 0;
    std::string label; // e.g. ": f32[B, L, a.n_embd]"
};

struct BuiltinOpDoc {
    std::string name;
    std::string signature;
    std::string summary;
    std::string snippet;
    std::vector<std::string> params;
};

struct ImportLink {
    SourceSpan  span;
    std::string target_path;
    std::string raw_import_path;
    SourceSpan  target_span; // {0,0,0,0} for import path; imported `fn forward` name_span for calls/alias
};

struct ImportedWeightKeyDoc {
    std::string key;       // default key e.g. "ffn_norm.weight" or cache name "k_cache"
    std::string name;      // identifier in imported fn arch e.g. "ffn_norm"
    std::string shape_str; // e.g. "f32[n_embd]" or "Append<f16>[0, n_embd]"
    bool        is_cache = false;
};

struct ArchHighlightSymbol {
    std::string              id;             // unique id: e.g. "in_dim", "fc1", "blk.attn_q", "blk.swiglu_ffn"
    std::string              name;           // identifier name: e.g. "in_dim", "fc1", "attn_q", "swiglu_ffn"
    std::string              kind;           // "param" | "weight" | "cache" | "prefix" | "layer" | "block"
    std::string              dark_bg;        // resting subtle dark tint "#rrggbb"
    std::string              bright_bg;      // cursor-active vivid background "#rrggbb"
    std::string              bright_border;  // cursor-active crisp border "#rrggbb"
    std::string              bright_fg;      // cursor-active foreground "#ffffff"
    std::vector<std::string> related_ids;    // active bright symbol ids when cursor is on this symbol
    std::vector<SourceSpan>  ranges;         // all painted identifier occurrences across entire file
    std::vector<SourceSpan>  trigger_ranges; // all cursor trigger spans (ranges + tensor/prefix strings)
};

struct TypeCheckResult {
    bool                                                            ok = false;
    std::vector<Diagnostic>                                         diagnostics;
    std::vector<SymbolInfo>                                         symbols;
    std::vector<ReferenceInfo>                                      references;
    std::vector<HoverEntry>                                         hovers;
    std::vector<InlayHintEntry>                                     inlay_hints;
    std::vector<ArchHighlightSymbol>                                arch_highlights;
    std::unordered_map<std::string, SymbolInfo>                     arch_members;
    std::unordered_map<std::string, std::vector<SymbolInfo>>        layer_members;
    std::vector<BuiltinOpDoc>                                       imported_op_docs;
    std::vector<BuiltinOpDoc>                                       arch_block_docs;
    std::unordered_map<std::string, std::vector<ImportedWeightKeyDoc>> imported_block_keys;
    std::vector<BuiltinOpDoc>                                       helper_fn_docs;
    std::vector<ImportLink>                                         import_links;
    std::vector<std::pair<std::string, OomType>>                    forward_tensor_params;
    OomType                                                         forward_return_type;
    bool                                                            has_train_fn          = false;
    bool                                                            has_weights_or_caches = false;
    bool                                                            is_executable         = false;
    std::vector<BuiltinOpDoc>                                       cpp_codec_docs;
    std::vector<BuiltinOpDoc>                                       pipeline_module_docs;
    std::unordered_map<std::string, OomType>                        cfg_keys;
};

// Static strong type + symbolic shape inference & diagnostics (works without concrete weights, shared by LSP & compiler)
TypeCheckResult typecheck_oom(const OomModule& mod, const std::string& base_dir = "");

// Built-in operator documentation table (used by typechecker + oom-lsp completion/hover/signatureHelp)
const std::vector<BuiltinOpDoc>& oom_builtin_op_docs();

// Built-in `fn train` constructor documentation table (dataset, optimizer, checkpoint, train_spec)
const std::vector<BuiltinOpDoc>& oom_train_builtin_docs();

// Built-in `@optimize(...)` schedule method documentation tables
const std::vector<BuiltinOpDoc>& oom_moe_schedule_method_docs();
const std::vector<BuiltinOpDoc>& oom_serving_schedule_method_docs();
const std::vector<BuiltinOpDoc>& oom_compute_schedule_method_docs();

} // namespace llmoo::oom
