#include "llmoo/oom/typechecker.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <unordered_set>

namespace llmoo::oom {

std::string OomType::to_string() const {
    auto fmt_dims = [&](const std::vector<SymDim>& ds) {
        std::string s = "[";
        for (size_t i = 0; i < ds.size(); ++i) {
            if (i > 0) s += ", ";
            s += ds[i].to_string();
        }
        s += "]";
        return s;
    };

    switch (kind) {
        case Kind::Unknown:  return "unknown";
        case Kind::Error:    return "<error>";
        case Kind::Int:      return "int";
        case Kind::Float:    return "float";
        case Kind::Bool:     return "bool";
        case Kind::String:   return "string";
        case Kind::IntList:  return "int[]";
        case Kind::StrList:  return "string[]";
        case Kind::Config:   return "Config";
        case Kind::Arch:     return "Arch";
        case Kind::LayerRef: return "Layer<" + ref_name + ">";
        case Kind::Prefix:   return "prefix";
        case Kind::Weight:   return "weight<" + oom_dtype_str(dtype) + fmt_dims(dims) + ">";
        case Kind::Cache: {
            std::string s = std::string(cache_mode_name(cache_mode)) + "<" + oom_dtype_str(dtype) + ">";
            s += fmt_dims(dims);
            return s;
        }
        case Kind::Tensor:   return oom_dtype_str(dtype) + fmt_dims(dims);
        case Kind::Tuple: {
            std::string s = "(";
            for (size_t i = 0; i < tuple_elems.size(); ++i) {
                if (i > 0) s += ", ";
                s += tuple_elems[i].to_string();
            }
            s += ")";
            return s;
        }
    }
    return "unknown";
}

const std::vector<BuiltinOpDoc>& oom_builtin_op_docs() {
    static const std::vector<BuiltinOpDoc> kDocs = {
        {"embedding", "i32[B, L] >> embedding(weight: W[D, V]) -> f32[B, L, D]",
         "Token embedding table lookup.", "embedding(${1:a.token_embd})", {"weight"}},
        {"linear", "T[.., In] >> linear(weight: W[In, Out], bias?: W[Out]) -> T[.., Out]",
         "Matrix multiplication with optional bias.", "linear(${1:w})", {"weight", "bias"}},
        {"rmsnorm", "T[.., D] >> rmsnorm(weight?: W[D], eps?, add_one?, head_dim?) -> T[.., D]",
         "Root Mean Square Layer Normalization (supports Gemma add_one=true and per-head QK/V norm).",
         "rmsnorm(${1:w})", {"weight", "eps", "add_one", "head_dim"}},
        {"layernorm", "T[.., D] >> layernorm(weight: W[D], bias?: W[D], eps?) -> T[.., D]",
         "Standard Layer Normalization with optional bias.", "layernorm(${1:w}, ${2:b})", {"weight", "bias", "eps"}},
        {"rope_neox", "T[B, L, D] >> rope_neox(freqs?, n_head?, head_dim?, rope_base?, rotary_factor?, interleaved?) -> T[B, L, D]",
         "Rotary Positional Embedding (NeoX split-half default; set interleaved=true for Llama/Mistral).", "rope_neox()", {"freqs", "n_head", "head_dim", "rope_base", "rotary_factor", "interleaved"}},
        {"cache_append", "T[B, L, D] >> cache_append(cache: Append<C>[Len, D]) -> T[B, L_cache, D]",
         "Append current K/V tokens to a persistent sequential cache.", "cache_append(${1:a.k_cache})", {"cache"}},
        {"cache_ring", "T[B, L, D] >> cache_ring(cache: Ring<C>[Len, D], ring_len?) -> T[B, L_cache, D]",
         "Write current tokens into a fixed-length sliding-window ring cache.", "cache_ring(${1:a.k_swa_cache})", {"cache", "ring_len"}},
        {"cache_set", "T[B, L, D] >> cache_set(cache: Set<C>[Len, D]) -> T[B, L, D]",
         "Overwrite recurrent state cache (SSM/RNN).", "cache_set(${1:a.ssm_state})", {"cache"}},
        {"gqa_attention", "T[B, L, QDim] >> gqa_attention(k, v, n_head?, n_head_kv?, head_dim?, scale?, ring_len?) -> T[B, L, QDim]",
         "Causal Grouped-Query Attention (supports SWA ring_len and custom scale).",
         "gqa_attention(${1:k_all}, ${2:v_all})", {"k", "v", "n_head", "n_head_kv", "head_dim", "scale", "ring_len"}},
        {"bidir_attention", "T[B, L, QDim] >> bidir_attention(k, v, n_head?, head_dim?, scale?) -> T[B, L, QDim]",
         "Bidirectional Multi-Head Self-Attention (Vision / Encoder / Audio).",
         "bidir_attention(${1:k}, ${2:v})", {"k", "v", "n_head", "head_dim", "scale"}},
        {"cascade_gqa_attention", "T[B, L, QDim] >> cascade_gqa_attention(prefix_k, prefix_v, suffix_k, suffix_v) -> T[B, L, QDim]",
         "Two-stage shared-prefix Cascade GQA Attention.",
         "cascade_gqa_attention(${1:pk}, ${2:pv}, ${3:k}, ${4:v})", {"prefix_k", "prefix_v", "suffix_k", "suffix_v"}},
        {"cross_attention", "T[B, Lq, QDim] >> cross_attention(k, v, n_head?, n_head_kv?, head_dim?, scale?) -> T[B, Lq, QDim]",
         "Cross-Attention attending from decoder queries to encoder key/value tensors.",
         "cross_attention(${1:enc_k}, ${2:enc_v})", {"k", "v", "n_head", "n_head_kv", "head_dim", "scale"}},
        {"swiglu", "T[..S] >> swiglu(gate: T[..S]) -> T[..S]",
         "SiLU(gate) * up gated activation.", "swiglu(${1:gate})", {"gate"}},
        {"geglu", "T[..S] >> geglu(gate: T[..S]) -> T[..S]",
         "GELU(gate) * up gated activation.", "geglu(${1:gate})", {"gate"}},
        {"relu", "T[..S] >> relu() -> T[..S]", "Rectified Linear Unit activation.", "relu()", {}},
        {"gelu", "T[..S] >> gelu() -> T[..S]", "Gaussian Error Linear Unit activation.", "gelu()", {}},
        {"silu", "T[..S] >> silu() -> T[..S]", "Sigmoid Linear Unit (Swish) activation.", "silu()", {}},
        {"sigmoid", "T[..S] >> sigmoid() -> T[..S]", "Logistic sigmoid activation: 1 / (1 + exp(-x)).", "sigmoid()", {}},
        {"add", "T[..S] >> add(other: T[..S]) -> T[..S]",
         "Elementwise tensor addition (unified SSA & residual add).", "add(${1:x})", {"other"}},
        {"mul", "T[..S] >> mul(other: T[..S]) -> T[..S]",
         "Elementwise tensor multiplication.", "mul(${1:other})", {"other"}},
        {"scale", "T[..S] >> scale(factor_or_weight) -> T[..S]",
         "Multiply tensor by a scalar constant or learned scalar weight.", "scale(${1:1.0})", {"factor"}},
        {"logit_softcap", "T[..S] >> logit_softcap(cap: float) -> T[..S]",
         "Gemma-style tanh logit softcapping: cap * tanh(x / cap).", "logit_softcap(${1:30.0})", {"cap"}},
        {"slice", "T[.., D] >> slice(offset: int, len: int) -> T[.., len]",
         "Slice along the last feature dimension.", "slice(${1:0}, ${2:dim})", {"offset", "len"}},
        {"split", "T[.., D] >> split(n: int) -> (T[.., D/n], ...)",
         "Split tensor equally into N parts along the last dimension (e.g. QKV split).",
         "split(${1:3})", {"n"}},
        {"slice_qkv", "T[.., 3*D] >> slice_qkv() -> (T[.., D], T[.., D], T[.., D])",
         "Split fused QKV tensor into (q, k, v) tuple.", "slice_qkv()", {}},
        {"spatial_merge", "T[B, L, D] >> spatial_merge() -> T[B, L/4, D*4]",
         "2x2 spatial patch merger for Vision Transformers.", "spatial_merge()", {}},
        {"conv1d", "T[B, L, Cin] >> conv1d(weight: W[Cin, K, Cout], bias?, stride?, padding?, dilation?, groups?) -> T[B, L_out, Cout]",
         "1D Convolution over sequence dimension.", "conv1d(${1:w}, ${2:b}, stride=${3:1}, padding=${4:1})",
         {"weight", "bias", "stride", "padding", "dilation", "groups"}},
        {"mean_pool", "T[B, L, D] >> mean_pool() -> T[B, D]",
         "Mean pooling across the sequence dimension.", "mean_pool()", {}},
        {"l2_norm", "T[.., D] >> l2_norm(eps?) -> T[.., D]",
         "L2 normalization along the last dimension.", "l2_norm()", {"eps"}},
        {"transpose", "T[..S] >> transpose(dim0: int, dim1: int) -> T[..S']",
         "Swap two tensor axes.", "transpose(${1:1}, ${2:2})", {"dim0", "dim1"}},
        {"hc_expand", "T[B, L, D] >> hc_expand() -> T[B, L, D * hc_count]",
         "Expand hidden state into multi-stream Hyper-Connections.", "hc_expand()", {}},
        {"hc_pre_mix", "T[B, L, D*H] >> hc_pre_mix(prefix) -> (T[B, L, D], T[B, L, H])",
         "Hyper-Connection pre-branch mixer returning (mixed, inject_w).", "hc_pre_mix(${1:b.attn_hc})", {"prefix"}},
        {"hc_final_mix", "T[B, L, D*H] >> hc_final_mix(prefix) -> T[B, L, D]",
         "Final Hyper-Connection stream merger.", "hc_final_mix(${1:a.hc_mixer})", {"prefix"}},
        {"hc_inject", "T[B, L, D] >> hc_inject(target, inject_w) -> T[B, L, D*H]",
         "Inject branch output back into Hyper-Connection residual stream.",
         "hc_inject(${1:hyper}, ${2:inject_w})", {"target", "inject_w"}},
        {"ple_layer", "T[B, L, DH] >> ple_layer(prefix, tokens, tok_hist, conv_state) -> T[B, L, DH]",
         "Per-Layer N-gram Embedding update.", "ple_layer(${1:b.ple}, ${2:tokens}, ${3:a.ple_tok_hist}, ${4:a.ple_conv})",
         {"prefix", "tokens", "tok_hist", "conv_state"}},
        {"gated_deltanet", "T[B, L, D] >> gated_deltanet(prefix, conv_state, ssm_state) -> T[B, L, D]",
         "Gated DeltaNet linear attention block.", "gated_deltanet(${1:b.linear_attn}, ${2:a.ssm_conv}, ${3:a.ssm_state})",
         {"prefix", "conv_state", "ssm_state"}},
        {"qsa_attention", "T[B, L, D] >> qsa_attention(prefix, k_cache, v_cache, idx_k_cache) -> T[B, L, D]",
         "Qwen Sparse Attention block.", "qsa_attention(${1:b.self_attn}, ${2:a.k_cache}, ${3:a.v_cache}, ${4:a.idx_k_cache})",
         {"prefix", "k_cache", "v_cache", "idx_k_cache"}},
        {"sparse_moe", "T[B, L, D] >> sparse_moe(prefix) -> T[B, L, D]",
         "Top-K Sparse Mixture-of-Experts with optional shared expert.", "sparse_moe(${1:b.mlp})", {"prefix"}},
        {"exists", "exists(weight_or_slot) -> bool",
         "Check whether a weight tensor exists in the loaded checkpoint (or a mutable tensor slot is initialized).",
         "exists(${1:b.attn_k})", {"target"}},
        {"dim", "dim(weight, axis: int, fallback?: int) -> int",
         "Read concrete dimension of a loaded weight tensor at `axis` (returns `fallback` if absent).",
         "dim(${1:b.attn_q_norm}, ${2:0}, ${3:0})", {"weight", "axis", "fallback"}},
        {"uninit", "uninit() -> T[...]",
         "Create an uninitialized mutable tensor slot (requires explicit `: dtype[dims...]` type annotation).",
         "uninit()", {}},
        {"sqrt", "sqrt(x: int|float) -> float", "Square root of a scalar.", "sqrt(${1:x})", {"x"}},
        {"max", "max(a, b) -> int|float", "Maximum of two scalars.", "max(${1:a}, ${2:b})", {"a", "b"}},
        {"min", "min(a, b) -> int|float", "Minimum of two scalars.", "min(${1:a}, ${2:b})", {"a", "b"}},
    };
    return kDocs;
}

namespace {

bool is_float_dtype(DType dt) {
    return dt == DType::F32 || dt == DType::F16 || dt == DType::BF16;
}

bool is_int_dtype(DType dt) {
    return dt == DType::I32 || dt == DType::I64;
}

std::string trim_ws(std::string s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

struct VarBinding {
    OomType    type;
    bool       is_mut     = false;
    size_t     symbol_idx = 0;
    std::string sym_expr; // normalized symbolic expression if scalar
    std::optional<int64_t> const_int;
};

struct ImportedOpInfo {
    std::string                                  alias;
    std::string                                  path;
    std::string                                  disk_path;
    size_t                                       symbol_idx = 0;
    OomType                                      input_type;
    std::vector<std::pair<std::string, OomType>> extra_tensor_params;
    OomType                                      return_type;
    BuiltinOpDoc                                 doc;
};

class TypeChecker {
public:
    TypeChecker(const OomModule&         mod,
                std::string              base_dir     = "",
                std::vector<std::string> import_stack = {})
        : mod_(mod), base_dir_(std::move(base_dir)), import_stack_(std::move(import_stack)) {}

    TypeCheckResult run() {
        check_imports();

        if (!mod_.arch_fn.present) {
            error({0, 0, 0, 0}, "Missing required 'fn arch(cfg: Config) -> Arch' definition");
        }
        if (!mod_.forward_fn.present) {
            error({0, 0, 0, 0}, "Missing required 'fn forward(a: Arch, ...) -> dtype[dims...]' definition");
        }

        if (mod_.arch_fn.present) {
            check_arch_fn();
        }
        if (mod_.forward_fn.present) {
            check_forward_fn();
        }

        res_.ok = true;
        for (const auto& d : res_.diagnostics) {
            if (d.severity == Diagnostic::Severity::Error) {
                res_.ok = false;
                break;
            }
        }
        return std::move(res_);
    }

private:
    static bool is_builtin_op_name(const std::string& name) {
        for (const auto& doc : oom_builtin_op_docs()) {
            if (doc.name == name) return true;
        }
        return false;
    }

    void check_imports() {
        namespace fs = std::filesystem;
        for (const auto& imp : mod_.imports) {
            if (imp.alias.empty() || !is_valid_oom_ident(imp.alias)) {
                // Parser already emitted a diagnostic if alias is invalid.
                continue;
            }
            if (is_builtin_op_name(imp.alias)) {
                error(imp.alias_span, "Import alias '" + imp.alias + "' collides with built-in operator");
                continue;
            }
            if (imported_ops_.count(imp.alias)) {
                error(imp.alias_span, "Duplicate import alias '" + imp.alias + "'");
                continue;
            }

            std::string sub_src, resolved_id, disk_path;
            if (!resolve_oom_import(imp.path, base_dir_, sub_src, resolved_id, &disk_path)) {
                error(imp.path_span, "Cannot resolve imported .oom file '" + imp.path + "'");
                continue;
            }

            if (std::find(import_stack_.begin(), import_stack_.end(), resolved_id) != import_stack_.end()) {
                error(imp.path_span, "Circular import detected involving '" + imp.path + "'");
                continue;
            }

            OomModule sub_mod;
            std::vector<Diagnostic> sub_pdiags;
            if (!parse_oom(sub_src, sub_mod, sub_pdiags)) {
                std::string first_msg = sub_pdiags.empty() ? "syntax error" : sub_pdiags.front().message;
                error(imp.path_span, "Failed to parse imported .oom file '" + imp.path + "': " + first_msg);
                continue;
            }

            std::string sub_base_dir = base_dir_;
            if (!disk_path.empty()) {
                sub_base_dir = fs::path(disk_path).parent_path().string();
            }
            auto next_stack = import_stack_;
            next_stack.push_back(resolved_id);

            TypeChecker sub_tc(sub_mod, sub_base_dir, std::move(next_stack));
            TypeCheckResult sub_res = sub_tc.run();
            if (!sub_res.ok) {
                std::string first_msg = "type error";
                for (const auto& d : sub_res.diagnostics) {
                    if (d.severity == Diagnostic::Severity::Error) {
                        first_msg = d.message;
                        break;
                    }
                }
                error(imp.path_span, "Errors in imported .oom file '" + imp.path + "': " + first_msg);
                continue;
            }

            if (sub_res.forward_tensor_params.empty() ||
                sub_res.forward_return_type.kind != OomType::Kind::Tensor) {
                error(imp.path_span, "Imported .oom file '" + imp.path +
                                     "' must declare 'fn forward' with at least one tensor input and return tensor type");
                continue;
            }

            ImportedOpInfo info;
            info.alias       = imp.alias;
            info.path        = imp.path;
            info.disk_path   = disk_path;
            info.input_type  = sub_res.forward_tensor_params[0].second;
            info.return_type = sub_res.forward_return_type;

            std::string arg_sig;
            std::vector<std::string> param_names;
            for (size_t i = 1; i < sub_res.forward_tensor_params.size(); ++i) {
                info.extra_tensor_params.push_back(sub_res.forward_tensor_params[i]);
                if (!arg_sig.empty()) arg_sig += ", ";
                arg_sig += sub_res.forward_tensor_params[i].first + ": " +
                           sub_res.forward_tensor_params[i].second.to_string();
                param_names.push_back(sub_res.forward_tensor_params[i].first);
            }
            if (!arg_sig.empty()) arg_sig += ", ";
            arg_sig += "prefix?: Layer|string";
            param_names.push_back("prefix?");

            info.doc.name      = imp.alias;
            info.doc.signature = info.input_type.to_string() + " >> " + imp.alias + "(" + arg_sig + ") -> " +
                                 info.return_type.to_string();
            info.doc.summary   = "Imported .oom sub-graph operator from \"" + imp.path + "\"";
            info.doc.snippet   = imp.alias + "($0)";
            info.doc.params    = std::move(param_names);

            SymbolInfo sym{imp.alias, "", SymbolInfo::Kind::Function, info.return_type,
                           info.doc.summary + "\n```oom\n" + info.doc.signature + "\n```", imp.alias_span};
            info.symbol_idx = add_symbol(sym);
            add_hover(imp.path_span, "```oom\n" + info.doc.signature + "\n```\n" + info.doc.summary);
            if (!disk_path.empty()) {
                res_.import_links.push_back({imp.path_span, disk_path});
                if (imp.has_explicit_alias) {
                    res_.import_links.push_back({imp.alias_span, disk_path});
                }
            }
            res_.imported_op_docs.push_back(info.doc);
            imported_ops_[imp.alias] = std::move(info);
        }
    }
    void error(const SourceSpan& sp, const std::string& msg) {
        res_.diagnostics.push_back({Diagnostic::Severity::Error, sp, msg});
    }

    void warn(const SourceSpan& sp, const std::string& msg) {
        res_.diagnostics.push_back({Diagnostic::Severity::Warning, sp, msg});
    }

    size_t add_symbol(SymbolInfo sym) {
        size_t idx = res_.symbols.size();
        res_.hovers.push_back({sym.def_span, "```oom\n" + sym.name + ": " + sym.type.to_string() + "\n```" +
                                             (sym.detail.empty() ? "" : ("\n" + sym.detail))});
        res_.symbols.push_back(std::move(sym));
        return idx;
    }

    void add_ref(const SourceSpan& sp, size_t sym_idx) {
        if (sym_idx >= res_.symbols.size()) return;
        res_.references.push_back({sp, sym_idx});
        const auto& sym = res_.symbols[sym_idx];
        res_.hovers.push_back({sp, "```oom\n" + sym.name + ": " + sym.type.to_string() + "\n```" +
                                   (sym.detail.empty() ? "" : ("\n" + sym.detail))});
    }

    void add_hover(const SourceSpan& sp, const std::string& md) {
        res_.hovers.push_back({sp, md});
    }

    void add_inlay(const SourceSpan& name_span, const OomType& ty) {
        if (ty.kind == OomType::Kind::Error || ty.kind == OomType::Kind::Unknown) return;
        res_.inlay_hints.push_back({name_span.end_line, name_span.end_col, ": " + ty.to_string()});
    }

    void push_scope() { scopes_.emplace_back(); }
    void pop_scope()  { if (!scopes_.empty()) scopes_.pop_back(); }

    void define_var(const std::string& name, VarBinding vb) {
        if (scopes_.empty()) push_scope();
        scopes_.back()[name] = std::move(vb);
    }

    VarBinding* lookup_var(const std::string& name) {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            auto f = it->find(name);
            if (f != it->end()) return &f->second;
        }
        return nullptr;
    }

    // Format expression into canonical symbolic string (stripping `<arch_param>.` prefix)
    std::string expr_to_sym(const ExprPtr& e, std::optional<int64_t>* out_const = nullptr) {
        if (!e) return "_";
        switch (e->kind) {
            case Expr::Kind::IntLit:
                if (out_const) *out_const = e->int_val;
                return std::to_string(e->int_val);
            case Expr::Kind::Ident: {
                if (auto* vb = lookup_var(e->str_val)) {
                    if (out_const && vb->const_int.has_value()) *out_const = vb->const_int;
                }
                if (auto it = arch_const_ints_.find(e->str_val); it != arch_const_ints_.end()) {
                    if (out_const) *out_const = it->second;
                }
                return e->str_val;
            }
            case Expr::Kind::Member: {
                if (e->lhs && e->lhs->kind == Expr::Kind::Ident && e->lhs->str_val == arch_param_name_) {
                    if (auto it = arch_const_ints_.find(e->str_val); it != arch_const_ints_.end()) {
                        if (out_const) *out_const = it->second;
                    }
                    return e->str_val;
                }
                return expr_to_sym(e->lhs) + "." + e->str_val;
            }
            case Expr::Kind::Unary: {
                std::optional<int64_t> sub_c;
                std::string s = expr_to_sym(e->lhs, &sub_c);
                if (e->op == TokenKind::Minus) {
                    if (sub_c && out_const) *out_const = -(*sub_c);
                    return "-" + s;
                }
                return "!" + s;
            }
            case Expr::Kind::Binary: {
                std::optional<int64_t> lc, rc;
                std::string ls = expr_to_sym(e->lhs, &lc);
                std::string rs = expr_to_sym(e->rhs, &rc);
                if (lc && rc) {
                    int64_t v = 0;
                    bool valid = true;
                    switch (e->op) {
                        case TokenKind::Plus:    v = *lc + *rc; break;
                        case TokenKind::Minus:   v = *lc - *rc; break;
                        case TokenKind::Star:    v = *lc * *rc; break;
                        case TokenKind::Slash:   if (*rc != 0) v = *lc / *rc; else valid = false; break;
                        case TokenKind::Percent: if (*rc != 0) v = *lc % *rc; else valid = false; break;
                        default: valid = false; break;
                    }
                    if (valid) {
                        if (out_const) *out_const = v;
                        return std::to_string(v);
                    }
                }
                const char* ops = "?";
                switch (e->op) {
                    case TokenKind::Plus:    ops = " + "; break;
                    case TokenKind::Minus:   ops = " - "; break;
                    case TokenKind::Star:    ops = " * "; break;
                    case TokenKind::Slash:   ops = " / "; break;
                    case TokenKind::Percent: ops = " % "; break;
                    default: ops = " ? "; break;
                }
                return ls + ops + rs;
            }
            default:
                return "_";
        }
    }

    SymDim eval_dim_expr(const DimExpr& de, bool allow_free_dim_symbols) {
        if (de.is_wildcard) {
            if (de.default_expr) {
                (void)check_expr(de.default_expr);
            }
            return SymDim::unknown();
        }
        if (!de.expr) return SymDim::unknown();

        // Allow free symbolic dim identifiers like B, L in tensor type annotations
        if (de.expr->kind == Expr::Kind::Ident) {
            const std::string& nm = de.expr->str_val;
            if (auto* vb = lookup_var(nm)) {
                add_ref(de.expr->span, vb->symbol_idx);
                if (vb->type.kind != OomType::Kind::Int && vb->type.kind != OomType::Kind::Unknown) {
                    error(de.expr->span, "Tensor dimension '" + nm + "' must be int, got " + vb->type.to_string());
                }
                if (vb->const_int.has_value()) return SymDim::constant(*vb->const_int);
                return SymDim::symbol(nm);
            }
            if (auto ait = res_.arch_members.find(nm); ait != res_.arch_members.end()) {
                if (auto cit = arch_const_ints_.find(nm); cit != arch_const_ints_.end()) {
                    return SymDim::constant(cit->second);
                }
                return SymDim::symbol(nm);
            }
            if (allow_free_dim_symbols) {
                free_dim_symbols_.insert(nm);
                return SymDim::symbol(nm);
            }
        }

        // Check subexpression normally (with free_dim_symbols allowed)
        bool prev_allow = allow_free_dims_;
        allow_free_dims_ = allow_free_dim_symbols;
        OomType t = check_expr(de.expr);
        allow_free_dims_ = prev_allow;
        if (t.kind != OomType::Kind::Int && t.kind != OomType::Kind::Unknown && t.kind != OomType::Kind::Error) {
            error(de.span, "Tensor dimension expression must be int, got " + t.to_string());
        }

        std::optional<int64_t> cval;
        std::string sym = expr_to_sym(de.expr, &cval);
        if (cval.has_value()) return SymDim::constant(*cval);
        if (sym == "_") return SymDim::unknown();
        return SymDim::symbol(sym);
    }

    std::vector<SymDim> eval_tensor_dims(const TensorTypeNode& tt, bool allow_free_dim_symbols) {
        std::vector<SymDim> dims;
        dims.reserve(tt.dims.size());
        for (const auto& d : tt.dims) {
            dims.push_back(eval_dim_expr(d, allow_free_dim_symbols));
        }
        return dims;
    }

    std::string expand_sym(const std::string& s, int depth = 0) const {
        if (depth > 6) return s;
        auto it = arch_sym_aliases_.find(s);
        if (it != arch_sym_aliases_.end() && !it->second.empty() && it->second != s) {
            return expand_sym(it->second, depth + 1);
        }
        return s;
    }

    bool sym_dims_compatible(const SymDim& a, const SymDim& b) const {
        if (a.is_unknown || b.is_unknown) return true;
        if (a.concrete.has_value() && b.concrete.has_value()) {
            return *a.concrete == *b.concrete;
        }
        // If one is concrete and the other is a known constant symbol from arch, compare concretely
        if (a.concrete.has_value() && !b.concrete.has_value()) {
            auto it = arch_const_ints_.find(b.expr_str);
            if (it != arch_const_ints_.end()) return *a.concrete == it->second;
            // A concrete literal dim (e.g. 64) vs a runtime cfg symbolic dim (e.g. n_embd) is incompatible
            // unless the symbolic dim is a free sequence dim like B/L or derived from dim(...)
            if (free_dim_symbols_.count(b.expr_str)) return true;
            if (arch_dynamic_dims_.count(b.expr_str)) return true;
            return false;
        }
        if (b.concrete.has_value() && !a.concrete.has_value()) {
            auto it = arch_const_ints_.find(a.expr_str);
            if (it != arch_const_ints_.end()) return *b.concrete == it->second;
            if (free_dim_symbols_.count(a.expr_str)) return true;
            if (arch_dynamic_dims_.count(a.expr_str)) return true;
            return false;
        }
        if (a.expr_str == b.expr_str) return true;
        if (expand_sym(a.expr_str) == expand_sym(b.expr_str)) return true;
        // Handle commutative multiplication `x * y` == `y * x`
        auto split_mul = [](const std::string& e) -> std::pair<std::string, std::string> {
            auto p = e.find(" * ");
            if (p == std::string::npos) return {"", ""};
            return {trim_ws(e.substr(0, p)), trim_ws(e.substr(p + 3))};
        };
        auto ea = expand_sym(a.expr_str);
        auto eb = expand_sym(b.expr_str);
        auto [a1, a2] = split_mul(ea);
        auto [b1, b2] = split_mul(eb);
        if (!a1.empty() && !b1.empty() && ((a1 == b1 && a2 == b2) || (a1 == b2 && a2 == b1))) {
            return true;
        }
        // If either is derived from runtime `dim(...)` or loop-local dynamic variable, treat as compatible
        if (arch_dynamic_dims_.count(a.expr_str) || arch_dynamic_dims_.count(b.expr_str)) {
            return true;
        }
        return false;
    }

    SymDim unify_dim(const SymDim& a, const SymDim& b) const {
        if (a.is_unknown) return b;
        if (b.is_unknown) return a;
        if (a.concrete.has_value()) return a;
        if (b.concrete.has_value()) return b;
        return a;
    }

    bool tensors_compatible(const OomType& expected, const OomType& actual,
                            const SourceSpan& sp, const std::string& ctx, bool check_dtype = true) {
        if (expected.kind == OomType::Kind::Error || actual.kind == OomType::Kind::Error) return true;
        if (expected.kind == OomType::Kind::Unknown || actual.kind == OomType::Kind::Unknown) return true;
        if (expected.kind != OomType::Kind::Tensor || actual.kind != OomType::Kind::Tensor) {
            error(sp, ctx + ": expected " + expected.to_string() + ", got " + actual.to_string());
            return false;
        }
        if (check_dtype && expected.dtype != actual.dtype &&
            expected.dtype != DType::UNKNOWN && actual.dtype != DType::UNKNOWN) {
            error(sp, ctx + ": dtype mismatch (expected " + oom_dtype_str(expected.dtype) +
                      ", got " + oom_dtype_str(actual.dtype) + ")");
            return false;
        }
        if (expected.dims.size() != actual.dims.size()) {
            error(sp, ctx + ": tensor rank mismatch (expected " + std::to_string(expected.dims.size()) +
                      "D " + expected.to_string() + ", got " + std::to_string(actual.dims.size()) +
                      "D " + actual.to_string() + ")");
            return false;
        }
        for (size_t i = 0; i < expected.dims.size(); ++i) {
            if (!sym_dims_compatible(expected.dims[i], actual.dims[i])) {
                error(sp, ctx + ": dimension " + std::to_string(i) + " mismatch (expected " +
                          expected.dims[i].to_string() + ", got " + actual.dims[i].to_string() +
                          "; full types " + expected.to_string() + " vs " + actual.to_string() + ")");
                return false;
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // 1. Check `fn arch(cfg: Config) -> Arch`
    // ------------------------------------------------------------------------
    void check_arch_fn() {
        in_arch_ = true;
        push_scope();

        add_symbol({"arch", "", SymbolInfo::Kind::Function, OomType::scalar(OomType::Kind::Arch),
                    "Architecture specification", mod_.arch_fn.name_span});

        OomType cfg_ty = OomType::scalar(OomType::Kind::Config);
        size_t cfg_sym = add_symbol({mod_.arch_fn.cfg_param, "arch", SymbolInfo::Kind::Param, cfg_ty,
                                     "Runtime ModelConfig", mod_.arch_fn.cfg_param_span});
        define_var(mod_.arch_fn.cfg_param, {cfg_ty, false, cfg_sym, "", std::nullopt});

        for (const auto& st : mod_.arch_fn.body) {
            check_arch_stmt(st);
        }

        // Validate weight fallbacks after collecting all top-level weights
        for (const auto& st : mod_.arch_fn.body) {
            if (st->kind == Stmt::Kind::Weight && !st->weight_decl.fallback_weight.empty()) {
                auto it = res_.arch_members.find(st->weight_decl.fallback_weight);
                if (it == res_.arch_members.end() || it->second.type.kind != OomType::Kind::Weight) {
                    error(st->weight_decl.fallback_span,
                          "Fallback weight '" + st->weight_decl.fallback_weight + "' is not declared in fn arch");
                }
            }
        }

        pop_scope();
        in_arch_ = false;
    }

    void check_arch_stmt(const StmtPtr& st) {
        if (!st) return;
        switch (st->kind) {
            case Stmt::Kind::Let: {
                OomType val_ty = check_expr(st->expr);
                std::optional<int64_t> cval;
                std::string sym_str;
                if (val_ty.kind == OomType::Kind::Int) {
                    sym_str = expr_to_sym(st->expr, &cval);
                    if (cval.has_value()) {
                        arch_const_ints_[st->name] = *cval;
                    } else if (!sym_str.empty() && sym_str != "_") {
                        arch_sym_aliases_[st->name] = sym_str;
                    }
                    // If derived from `dim(...)` or ternary, mark as dynamic
                    if (expr_uses_dynamic_dim(st->expr)) {
                        arch_dynamic_dims_.insert(st->name);
                    }
                }
                SymbolInfo sym{st->name, "arch", SymbolInfo::Kind::Variable, val_ty, "", st->name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[st->name] = sym;
                arch_member_sym_idx_[st->name] = sidx;
                define_var(st->name, {val_ty, st->is_mut, sidx, sym_str, cval});
                add_inlay(st->name_span, val_ty);
                break;
            }
            case Stmt::Kind::Weight: {
                const auto& wd = st->weight_decl;
                OomType tn_ty = check_expr(wd.tensor_name_expr);
                if (tn_ty.kind != OomType::Kind::String && tn_ty.kind != OomType::Kind::Error) {
                    error(wd.tensor_name_expr->span, "Weight tensor name must be string, got " + tn_ty.to_string());
                }
                OomType wt;
                wt.kind     = OomType::Kind::Weight;
                wt.dtype    = wd.type.dtype;
                wt.dims     = eval_tensor_dims(wd.type, /*allow_free_dim_symbols=*/false);
                wt.ref_name = wd.name;

                std::string detail = wd.is_optional ? "optional weight" : "weight";
                if (!wd.fallback_weight.empty()) detail += ", fallback(" + wd.fallback_weight + ")";
                SymbolInfo sym{wd.name, "arch", SymbolInfo::Kind::Weight, wt, detail, wd.name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[wd.name] = sym;
                arch_member_sym_idx_[wd.name] = sidx;
                define_var(wd.name, {wt, false, sidx, "", std::nullopt});
                break;
            }
            case Stmt::Kind::Prefix: {
                const auto& pd = st->prefix_decl;
                OomType pt = check_expr(pd.prefix_expr);
                if (pt.kind != OomType::Kind::String && pt.kind != OomType::Kind::Error) {
                    error(pd.prefix_expr->span, "Prefix expression must be string, got " + pt.to_string());
                }
                OomType ty = OomType::scalar(OomType::Kind::Prefix);
                ty.ref_name = pd.name;
                SymbolInfo sym{pd.name, "arch", SymbolInfo::Kind::Prefix, ty, "weight module prefix", pd.name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[pd.name] = sym;
                arch_member_sym_idx_[pd.name] = sidx;
                define_var(pd.name, {ty, false, sidx, "", std::nullopt});
                break;
            }
            case Stmt::Kind::Cache: {
                const auto& cd = st->cache_decl;
                OomType lt = check_expr(cd.len_expr);
                if (lt.kind != OomType::Kind::Int && lt.kind != OomType::Kind::Error) {
                    error(cd.len_expr->span, "Cache length must be int, got " + lt.to_string());
                }
                std::optional<int64_t> len_c;
                std::string len_s = expr_to_sym(cd.len_expr, &len_c);
                SymDim len_dim = len_c.has_value() ? SymDim::constant(*len_c)
                                                   : (len_s == "_" ? SymDim::unknown() : SymDim::symbol(len_s));
                SymDim feat_dim = eval_dim_expr(cd.dim_expr, false);

                OomType ct;
                ct.kind       = OomType::Kind::Cache;
                ct.cache_mode = cd.mode;
                ct.dtype      = cd.dtype;
                ct.dims       = {len_dim, feat_dim};
                ct.ref_name   = cd.name;

                SymbolInfo sym{cd.name, "arch", SymbolInfo::Kind::Cache, ct, "persistent cache", cd.name_span};
                size_t sidx = add_symbol(sym);
                res_.arch_members[cd.name] = sym;
                arch_member_sym_idx_[cd.name] = sidx;
                define_var(cd.name, {ct, false, sidx, "", std::nullopt});
                break;
            }
            case Stmt::Kind::Layer: {
                const auto& ld = st->layer_decl;
                OomType cnt_t = check_expr(ld.count_expr);
                if (cnt_t.kind != OomType::Kind::Int && cnt_t.kind != OomType::Kind::Error) {
                    error(ld.count_expr->span, "Layer count must be int, got " + cnt_t.to_string());
                }
                OomType pfx_t = check_expr(ld.prefix_expr);
                if (pfx_t.kind != OomType::Kind::String && pfx_t.kind != OomType::Kind::Error) {
                    error(ld.prefix_expr->span, "Layer prefix pattern must be string, got " + pfx_t.to_string());
                }

                OomType lref;
                lref.kind     = OomType::Kind::LayerRef;
                lref.ref_name = ld.name;

                SymbolInfo lsym{ld.name, "arch", SymbolInfo::Kind::Layer, lref, "layer group", ld.name_span};
                size_t lsidx = add_symbol(lsym);
                res_.arch_members[ld.name] = lsym;
                arch_member_sym_idx_[ld.name] = lsidx;
                define_var(ld.name, {lref, false, lsidx, "", std::nullopt});

                auto& members = res_.layer_members[ld.name];
                auto& midx_map = layer_member_sym_idx_[ld.name];
                for (const auto& wd : ld.weights) {
                    OomType tn_ty = check_expr(wd.tensor_name_expr);
                    if (tn_ty.kind != OomType::Kind::String && tn_ty.kind != OomType::Kind::Error) {
                        error(wd.tensor_name_expr->span, "Weight tensor name must be string");
                    }
                    OomType wt;
                    wt.kind     = OomType::Kind::Weight;
                    wt.dtype    = wd.type.dtype;
                    wt.dims     = eval_tensor_dims(wd.type, false);
                    wt.ref_name = ld.name + "." + wd.name;
                    SymbolInfo wsym{wd.name, ld.name, SymbolInfo::Kind::Weight, wt,
                                    wd.is_optional ? "optional layer weight" : "layer weight", wd.name_span};
                    size_t wsidx = add_symbol(wsym);
                    members.push_back(wsym);
                    midx_map[wd.name] = wsidx;
                }
                for (const auto& pd : ld.prefixes) {
                    OomType pt = check_expr(pd.prefix_expr);
                    if (pt.kind != OomType::Kind::String && pt.kind != OomType::Kind::Error) {
                        error(pd.prefix_expr->span, "Prefix expression must be string");
                    }
                    OomType pty = OomType::scalar(OomType::Kind::Prefix);
                    pty.ref_name = ld.name + "." + pd.name;
                    SymbolInfo psym{pd.name, ld.name, SymbolInfo::Kind::Prefix, pty, "layer prefix", pd.name_span};
                    size_t psidx = add_symbol(psym);
                    members.push_back(psym);
                    midx_map[pd.name] = psidx;
                }
                break;
            }
            default:
                error(st->span, "Statement not permitted inside 'fn arch'");
                break;
        }
    }

    bool expr_uses_dynamic_dim(const ExprPtr& e) const {
        if (!e) return false;
        if (e->kind == Expr::Kind::Call && e->str_val == "dim") return true;
        if (e->kind == Expr::Kind::Ternary) return true;
        if (e->kind == Expr::Kind::Ident && arch_dynamic_dims_.count(e->str_val)) return true;
        return expr_uses_dynamic_dim(e->lhs) || expr_uses_dynamic_dim(e->rhs) || expr_uses_dynamic_dim(e->cond);
    }

    // ------------------------------------------------------------------------
    // 2. Check `fn forward(a: Arch, ...) -> dtype[dims...]`
    // ------------------------------------------------------------------------
    void check_forward_fn() {
        push_scope();

        bool has_arch_param = false;
        bool has_tensor_input = false;
        arch_param_name_.clear();

        for (const auto& p : mod_.forward_fn.params) {
            if (p.is_arch) {
                has_arch_param   = true;
                arch_param_name_ = p.name;
                OomType at = OomType::scalar(OomType::Kind::Arch);
                size_t sidx = add_symbol({p.name, "forward", SymbolInfo::Kind::Param, at,
                                          "Architecture instance", p.name_span});
                define_var(p.name, {at, false, sidx, "", std::nullopt});
            } else if (p.tensor_type.has_value()) {
                has_tensor_input = true;
                OomType tt = OomType::tensor(p.tensor_type->dtype,
                                             eval_tensor_dims(*p.tensor_type, /*allow_free_dim_symbols=*/true));
                res_.forward_tensor_params.push_back({p.name, tt});
                size_t sidx = add_symbol({p.name, "forward", SymbolInfo::Kind::Param, tt,
                                          "Model input tensor", p.name_span});
                define_var(p.name, {tt, false, sidx, "", std::nullopt});
            } else {
                error(p.span, "Parameter '" + p.name + "' in 'fn forward' must have an explicit tensor type");
            }
        }

        if (!has_arch_param) {
            error(mod_.forward_fn.name_span, "'fn forward' must accept an 'Arch' parameter (e.g. 'a: Arch')");
        }
        if (!has_tensor_input) {
            error(mod_.forward_fn.name_span, "'fn forward' must accept at least one typed input tensor parameter");
        }

        if (mod_.forward_fn.has_return_type) {
            expected_return_type_ = OomType::tensor(
                mod_.forward_fn.return_type.dtype,
                eval_tensor_dims(mod_.forward_fn.return_type, /*allow_free_dim_symbols=*/true));
            res_.forward_return_type = expected_return_type_;
            add_symbol({"forward", "", SymbolInfo::Kind::Function, expected_return_type_,
                        "Model forward computation", mod_.forward_fn.name_span});
        } else {
            expected_return_type_ = OomType::scalar(OomType::Kind::Error);
            error(mod_.forward_fn.name_span, "'fn forward' is missing an explicit output tensor type (`-> dtype[dims...]`)");
        }

        saw_return_ = false;
        for (const auto& st : mod_.forward_fn.body) {
            check_fwd_stmt(st);
        }

        if (!saw_return_) {
            error(mod_.forward_fn.name_span, "'fn forward' must end with a 'return' statement producing " +
                                             expected_return_type_.to_string());
        }

        pop_scope();
    }

    void check_fwd_stmt(const StmtPtr& st) {
        if (!st) return;
        switch (st->kind) {
            case Stmt::Kind::Let: {
                // Special case: `let mut x: dtype[dims...] = uninit();`
                if (st->expr && st->expr->kind == Expr::Kind::Call && st->expr->str_val == "uninit") {
                    if (!st->type_ann.has_value()) {
                        error(st->expr->span, "`uninit()` requires an explicit tensor type annotation, e.g. `let mut x: f32[B, _, _] = uninit();`");
                        OomType err_t = OomType::scalar(OomType::Kind::Error);
                        size_t sidx = add_symbol({st->name, "forward", SymbolInfo::Kind::Variable, err_t, "", st->name_span});
                        define_var(st->name, {err_t, st->is_mut, sidx, "", std::nullopt});
                        return;
                    }
                    OomType ann_ty = OomType::tensor(st->type_ann->dtype,
                                                     eval_tensor_dims(*st->type_ann, /*allow_free_dim_symbols=*/true));
                    size_t sidx = add_symbol({st->name, "forward", SymbolInfo::Kind::Variable, ann_ty,
                                              st->is_mut ? "mutable tensor" : "tensor", st->name_span});
                    define_var(st->name, {ann_ty, st->is_mut, sidx, "", std::nullopt});
                    return;
                }

                OomType val_ty = check_expr(st->expr);
                if (st->type_ann.has_value()) {
                    OomType ann_ty = OomType::tensor(st->type_ann->dtype,
                                                     eval_tensor_dims(*st->type_ann, /*allow_free_dim_symbols=*/true));
                    tensors_compatible(ann_ty, val_ty, st->span, "Type annotation for '" + st->name + "'");
                    val_ty = ann_ty;
                }
                std::optional<int64_t> cval;
                std::string sym_str;
                if (val_ty.kind == OomType::Kind::Int) {
                    sym_str = expr_to_sym(st->expr, &cval);
                    if (expr_uses_dynamic_dim(st->expr)) {
                        arch_dynamic_dims_.insert(st->name);
                    }
                }
                size_t sidx = add_symbol({st->name, "forward", SymbolInfo::Kind::Variable, val_ty,
                                          st->is_mut ? "mutable" : "", st->name_span});
                define_var(st->name, {val_ty, st->is_mut, sidx, sym_str, cval});
                if (!st->type_ann.has_value()) {
                    add_inlay(st->name_span, val_ty);
                }
                break;
            }
            case Stmt::Kind::TupleLet: {
                OomType val_ty = check_expr(st->expr);
                if (val_ty.kind == OomType::Kind::Error) {
                    for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                        OomType et = OomType::scalar(OomType::Kind::Error);
                        size_t sidx = add_symbol({st->tuple_names[i], "forward", SymbolInfo::Kind::Variable, et, "", st->tuple_spans[i]});
                        define_var(st->tuple_names[i], {et, false, sidx, "", std::nullopt});
                    }
                    return;
                }
                if (val_ty.kind != OomType::Kind::Tuple) {
                    error(st->span, "Cannot destructure non-tuple value of type " + val_ty.to_string() +
                                    " into " + std::to_string(st->tuple_names.size()) + " variables");
                    return;
                }
                if (val_ty.tuple_elems.size() != st->tuple_names.size()) {
                    error(st->span, "Tuple destructuring arity mismatch: expected " +
                                    std::to_string(val_ty.tuple_elems.size()) + " bindings, got " +
                                    std::to_string(st->tuple_names.size()));
                    return;
                }
                for (size_t i = 0; i < st->tuple_names.size(); ++i) {
                    const OomType& et = val_ty.tuple_elems[i];
                    size_t sidx = add_symbol({st->tuple_names[i], "forward", SymbolInfo::Kind::Variable, et, "", st->tuple_spans[i]});
                    define_var(st->tuple_names[i], {et, false, sidx, "", std::nullopt});
                    add_inlay(st->tuple_spans[i], et);
                }
                break;
            }
            case Stmt::Kind::Assign: {
                VarBinding* vb = lookup_var(st->name);
                if (!vb) {
                    error(st->name_span, "Assignment to undeclared variable '" + st->name + "'");
                    (void)check_expr(st->expr);
                    return;
                }
                add_ref(st->name_span, vb->symbol_idx);
                if (!vb->is_mut) {
                    error(st->name_span, "Cannot assign to immutable variable '" + st->name +
                                         "'; declare with 'let mut " + st->name + "'");
                }
                OomType rhs_ty = check_expr(st->expr);
                if (vb->type.kind == OomType::Kind::Tensor && rhs_ty.kind == OomType::Kind::Tensor) {
                    tensors_compatible(vb->type, rhs_ty, st->span, "Assignment to '" + st->name + "'");
                } else if (vb->type.kind != OomType::Kind::Error && rhs_ty.kind != OomType::Kind::Error &&
                           vb->type.kind != rhs_ty.kind) {
                    error(st->span, "Type mismatch assigning " + rhs_ty.to_string() +
                                    " to '" + st->name + "' of type " + vb->type.to_string());
                }
                break;
            }
            case Stmt::Kind::For: {
                OomType s_ty = check_expr(st->range_start);
                OomType e_ty = check_expr(st->range_end);
                if (s_ty.kind != OomType::Kind::Int && s_ty.kind != OomType::Kind::Error) {
                    error(st->range_start->span, "For-loop range start must be int, got " + s_ty.to_string());
                }
                if (e_ty.kind != OomType::Kind::Int && e_ty.kind != OomType::Kind::Error) {
                    error(st->range_end->span, "For-loop range end must be int, got " + e_ty.to_string());
                }
                push_scope();
                OomType lt = OomType::scalar(OomType::Kind::Int);
                size_t sidx = add_symbol({st->name, "forward", SymbolInfo::Kind::LoopVar, lt, "layer loop index", st->name_span});
                define_var(st->name, {lt, false, sidx, st->name, std::nullopt});
                arch_dynamic_dims_.insert(st->name);
                for (const auto& sub : st->body) {
                    check_fwd_stmt(sub);
                }
                pop_scope();
                break;
            }
            case Stmt::Kind::If: {
                OomType c_ty = check_expr(st->expr);
                if (c_ty.kind != OomType::Kind::Bool && c_ty.kind != OomType::Kind::Error) {
                    error(st->expr->span, "'if' condition must be bool, got " + c_ty.to_string());
                }
                push_scope();
                for (const auto& sub : st->body) check_fwd_stmt(sub);
                pop_scope();
                if (!st->else_body.empty()) {
                    push_scope();
                    for (const auto& sub : st->else_body) check_fwd_stmt(sub);
                    pop_scope();
                }
                break;
            }
            case Stmt::Kind::Return: {
                saw_return_ = true;
                OomType ret_ty = check_expr(st->expr);
                if (expected_return_type_.kind == OomType::Kind::Tensor) {
                    tensors_compatible(expected_return_type_, ret_ty, st->span, "Return value of 'fn forward'");
                }
                break;
            }
            case Stmt::Kind::ExprStmt: {
                (void)check_expr(st->expr);
                break;
            }
            default:
                error(st->span, "Declaration not allowed inside 'fn forward' (move to 'fn arch')");
                break;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Expression Type Checker
    // ------------------------------------------------------------------------
    OomType check_expr(const ExprPtr& e) {
        if (!e) return OomType::scalar(OomType::Kind::Error);

        switch (e->kind) {
            case Expr::Kind::IntLit:    return OomType::scalar(OomType::Kind::Int);
            case Expr::Kind::FloatLit:  return OomType::scalar(OomType::Kind::Float);
            case Expr::Kind::BoolLit:   return OomType::scalar(OomType::Kind::Bool);
            case Expr::Kind::StringLit: return OomType::scalar(OomType::Kind::String);
            case Expr::Kind::ListLit: {
                OomType::Kind elem_k = OomType::Kind::Unknown;
                for (const auto& el : e->elements) {
                    OomType et = check_expr(el);
                    if (elem_k == OomType::Kind::Unknown) elem_k = et.kind;
                }
                if (elem_k == OomType::Kind::String) return OomType::scalar(OomType::Kind::StrList);
                return OomType::scalar(OomType::Kind::IntList);
            }
            case Expr::Kind::Ident: {
                if (auto* vb = lookup_var(e->str_val)) {
                    add_ref(e->span, vb->symbol_idx);
                    return vb->type;
                }
                if (allow_free_dims_ || free_dim_symbols_.count(e->str_val)) {
                    free_dim_symbols_.insert(e->str_val);
                    return OomType::scalar(OomType::Kind::Int);
                }
                error(e->span, "Undeclared identifier '" + e->str_val + "'");
                return OomType::scalar(OomType::Kind::Error);
            }
            case Expr::Kind::Member: {
                OomType base = check_expr(e->lhs);
                if (base.kind == OomType::Kind::Error) return base;
                if (base.kind == OomType::Kind::Arch) {
                    auto it = res_.arch_members.find(e->str_val);
                    if (it == res_.arch_members.end()) {
                        error(e->span, "Architecture has no member '" + e->str_val + "'");
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    auto sit = arch_member_sym_idx_.find(e->str_val);
                    if (sit != arch_member_sym_idx_.end()) add_ref(e->span, sit->second);
                    return it->second.type;
                }
                if (base.kind == OomType::Kind::LayerRef) {
                    auto lit = res_.layer_members.find(base.ref_name);
                    if (lit != res_.layer_members.end()) {
                        for (const auto& m : lit->second) {
                            if (m.name == e->str_val) {
                                auto sit = layer_member_sym_idx_[base.ref_name].find(m.name);
                                if (sit != layer_member_sym_idx_[base.ref_name].end()) {
                                    add_ref(e->span, sit->second);
                                }
                                return m.type;
                            }
                        }
                    }
                    error(e->span, "Layer '" + base.ref_name + "' has no member '" + e->str_val + "'");
                    return OomType::scalar(OomType::Kind::Error);
                }
                error(e->span, "Cannot access member '." + e->str_val + "' on type " + base.to_string());
                return OomType::scalar(OomType::Kind::Error);
            }
            case Expr::Kind::Index: {
                OomType base = check_expr(e->lhs);
                OomType idx  = check_expr(e->rhs);
                if (idx.kind != OomType::Kind::Int && idx.kind != OomType::Kind::Error) {
                    error(e->rhs->span, "Index must be int, got " + idx.to_string());
                }
                if (base.kind == OomType::Kind::LayerRef) return base;
                if (base.kind == OomType::Kind::IntList)  return OomType::scalar(OomType::Kind::Int);
                if (base.kind == OomType::Kind::StrList)  return OomType::scalar(OomType::Kind::String);
                if (base.kind == OomType::Kind::Error)    return base;
                error(e->span, "Type " + base.to_string() + " is not indexable");
                return OomType::scalar(OomType::Kind::Error);
            }
            case Expr::Kind::Unary: {
                OomType sub = check_expr(e->lhs);
                if (sub.kind == OomType::Kind::Error) return sub;
                if (e->op == TokenKind::Bang) {
                    if (sub.kind != OomType::Kind::Bool) {
                        error(e->span, "Operator '!' requires bool, got " + sub.to_string());
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    return OomType::scalar(OomType::Kind::Bool);
                }
                if (e->op == TokenKind::Minus) {
                    if (sub.kind != OomType::Kind::Int && sub.kind != OomType::Kind::Float) {
                        error(e->span, "Unary '-' requires numeric operand, got " + sub.to_string());
                        return OomType::scalar(OomType::Kind::Error);
                    }
                    return sub;
                }
                return sub;
            }
            case Expr::Kind::Binary: {
                OomType lt = check_expr(e->lhs);
                OomType rt = check_expr(e->rhs);
                if (lt.kind == OomType::Kind::Error || rt.kind == OomType::Kind::Error) {
                    return OomType::scalar(OomType::Kind::Error);
                }
                if (e->op == TokenKind::AmpAmp || e->op == TokenKind::BarBar) {
                    if (lt.kind != OomType::Kind::Bool || rt.kind != OomType::Kind::Bool) {
                        error(e->span, "Logical operator requires bool operands");
                    }
                    return OomType::scalar(OomType::Kind::Bool);
                }
                if (e->op == TokenKind::EqEq || e->op == TokenKind::BangEq ||
                    e->op == TokenKind::Lt || e->op == TokenKind::LtEq ||
                    e->op == TokenKind::Gt || e->op == TokenKind::GtEq) {
                    return OomType::scalar(OomType::Kind::Bool);
                }
                // String concatenation `+`
                if (e->op == TokenKind::Plus && lt.kind == OomType::Kind::String && rt.kind == OomType::Kind::String) {
                    return OomType::scalar(OomType::Kind::String);
                }
                const bool lnum = (lt.kind == OomType::Kind::Int || lt.kind == OomType::Kind::Float);
                const bool rnum = (rt.kind == OomType::Kind::Int || rt.kind == OomType::Kind::Float);
                if (!lnum || !rnum) {
                    error(e->span, "Arithmetic operator requires numeric operands, got " +
                                   lt.to_string() + " and " + rt.to_string());
                    return OomType::scalar(OomType::Kind::Error);
                }
                if (lt.kind == OomType::Kind::Float || rt.kind == OomType::Kind::Float) {
                    return OomType::scalar(OomType::Kind::Float);
                }
                return OomType::scalar(OomType::Kind::Int);
            }
            case Expr::Kind::Ternary: {
                OomType ct = check_expr(e->cond);
                if (ct.kind != OomType::Kind::Bool && ct.kind != OomType::Kind::Error) {
                    error(e->cond->span, "Ternary condition must be bool, got " + ct.to_string());
                }
                OomType tt = check_expr(e->lhs);
                OomType ft = check_expr(e->rhs);
                if (tt.kind == OomType::Kind::Error) return ft;
                if (ft.kind == OomType::Kind::Error) return tt;
                if (tt.kind == OomType::Kind::Tensor && ft.kind == OomType::Kind::Tensor) {
                    if (tt.dims.size() != ft.dims.size()) {
                        error(e->span, "Ternary branch tensor rank mismatch: " + tt.to_string() + " vs " + ft.to_string());
                        return tt;
                    }
                    std::vector<SymDim> unified;
                    for (size_t i = 0; i < tt.dims.size(); ++i) {
                        unified.push_back(unify_dim(tt.dims[i], ft.dims[i]));
                    }
                    return OomType::tensor(tt.dtype, std::move(unified));
                }
                if ((tt.kind == OomType::Kind::Int && ft.kind == OomType::Kind::Float) ||
                    (tt.kind == OomType::Kind::Float && ft.kind == OomType::Kind::Int)) {
                    return OomType::scalar(OomType::Kind::Float);
                }
                return tt;
            }
            case Expr::Kind::Call: {
                return check_call(e);
            }
            case Expr::Kind::Pipe: {
                OomType lhs_ty = check_expr(e->lhs);
                if (!e->rhs || e->rhs->kind != Expr::Kind::Call) {
                    error(e->span, "Right-hand side of '>>' must be an operator call");
                    return OomType::scalar(OomType::Kind::Error);
                }
                return check_pipe_op(lhs_ty, e->rhs);
            }
        }
        return OomType::scalar(OomType::Kind::Error);
    }

    OomType check_call(const ExprPtr& call) {
        // Method call `obj.method(args...)`
        if (call->lhs && call->lhs->kind == Expr::Kind::Member) {
            OomType obj = check_expr(call->lhs->lhs);
            const std::string& m = call->lhs->str_val;
            for (const auto& a : call->args) (void)check_expr(a.value);

            if (obj.kind == OomType::Kind::Config) {
                if (m == "int")      return OomType::scalar(OomType::Kind::Int);
                if (m == "float")    return OomType::scalar(OomType::Kind::Float);
                if (m == "bool")     return OomType::scalar(OomType::Kind::Bool);
                if (m == "str")      return OomType::scalar(OomType::Kind::String);
                if (m == "int_list") return OomType::scalar(OomType::Kind::IntList);
                if (m == "str_list") return OomType::scalar(OomType::Kind::StrList);
                if (m == "has")      return OomType::scalar(OomType::Kind::Bool);
                error(call->span, "Unknown Config method '." + m + "(...)'");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (obj.kind == OomType::Kind::IntList || obj.kind == OomType::Kind::StrList) {
                if (m == "contains") return OomType::scalar(OomType::Kind::Bool);
                if (m == "len")      return OomType::scalar(OomType::Kind::Int);
                error(call->span, "Unknown list method '." + m + "(...)'");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (obj.kind == OomType::Kind::Error) return obj;
            error(call->span, "Type " + obj.to_string() + " has no method '." + m + "'");
            return OomType::scalar(OomType::Kind::Error);
        }

        const std::string& fn = call->str_val;
        if (fn == "exists") {
            if (call->args.size() != 1) {
                error(call->span, "'exists(...)' expects exactly 1 argument");
                return OomType::scalar(OomType::Kind::Bool);
            }
            OomType at = check_expr(call->args[0].value);
            if (at.kind != OomType::Kind::Weight && at.kind != OomType::Kind::Prefix &&
                at.kind != OomType::Kind::Tensor && at.kind != OomType::Kind::String &&
                at.kind != OomType::Kind::Error) {
                error(call->args[0].value->span, "'exists(...)' expects a weight, prefix, tensor, or string, got " + at.to_string());
            }
            return OomType::scalar(OomType::Kind::Bool);
        }
        if (fn == "dim") {
            if (call->args.size() < 2 || call->args.size() > 3) {
                error(call->span, "'dim(weight, axis, fallback?)' expects 2 or 3 arguments");
                return OomType::scalar(OomType::Kind::Int);
            }
            OomType wt = check_expr(call->args[0].value);
            if (wt.kind != OomType::Kind::Weight && wt.kind != OomType::Kind::Error) {
                error(call->args[0].value->span, "'dim(...)' first argument must be a weight, got " + wt.to_string());
            }
            OomType ax = check_expr(call->args[1].value);
            if (ax.kind != OomType::Kind::Int && ax.kind != OomType::Kind::Error) {
                error(call->args[1].value->span, "'dim(...)' axis must be int, got " + ax.to_string());
            }
            if (call->args.size() == 3) {
                (void)check_expr(call->args[2].value);
            }
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "sqrt") {
            if (call->args.size() != 1) error(call->span, "'sqrt(x)' expects 1 argument");
            else (void)check_expr(call->args[0].value);
            return OomType::scalar(OomType::Kind::Float);
        }
        if (fn == "max" || fn == "min") {
            if (call->args.size() != 2) {
                error(call->span, "'" + fn + "(a, b)' expects 2 arguments");
                return OomType::scalar(OomType::Kind::Int);
            }
            OomType a = check_expr(call->args[0].value);
            OomType b = check_expr(call->args[1].value);
            if (a.kind == OomType::Kind::Float || b.kind == OomType::Kind::Float) {
                return OomType::scalar(OomType::Kind::Float);
            }
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "float") {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Float);
        }
        if (fn == "int") {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Int);
        }
        if (fn == "uninit") {
            error(call->span, "`uninit()` may only be used as the initializer of a typed `let mut x: T = uninit();`");
            return OomType::scalar(OomType::Kind::Error);
        }

        error(call->span, "Unknown function '" + fn + "'");
        for (const auto& a : call->args) (void)check_expr(a.value);
        return OomType::scalar(OomType::Kind::Error);
    }

    const NamedArg* find_arg(const ExprPtr& call, size_t pos, const std::string& name) const {
        for (const auto& a : call->args) {
            if (!a.name.empty() && a.name == name) return &a;
        }
        size_t p = 0;
        for (const auto& a : call->args) {
            if (a.name.empty()) {
                if (p == pos) return &a;
                ++p;
            }
        }
        return nullptr;
    }

    OomType check_pipe_op(const OomType& in_ty, const ExprPtr& call) {
        const std::string& op = call->str_val;

        // Attach hover docs for operator call
        for (const auto& doc : oom_builtin_op_docs()) {
            if (doc.name == op && call->lhs) {
                add_hover(call->lhs->span, "```oom\n" + doc.signature + "\n```\n" + doc.summary);
                break;
            }
        }

        if (in_ty.kind == OomType::Kind::Error) {
            for (const auto& a : call->args) (void)check_expr(a.value);
            return in_ty;
        }
        if (in_ty.kind != OomType::Kind::Tensor) {
            error(call->span, "Operator '" + op + "' requires a tensor input on LHS of '>>', got " + in_ty.to_string());
            for (const auto& a : call->args) (void)check_expr(a.value);
            return OomType::scalar(OomType::Kind::Error);
        }

        // Check all arg expressions once
        std::vector<OomType> arg_tys;
        arg_tys.reserve(call->args.size());
        for (const auto& a : call->args) arg_tys.push_back(check_expr(a.value));

        auto arg_ty_for = [&](size_t pos, const std::string& name) -> std::optional<OomType> {
            for (size_t i = 0; i < call->args.size(); ++i) {
                if (!call->args[i].name.empty() && call->args[i].name == name) return arg_tys[i];
            }
            size_t p = 0;
            for (size_t i = 0; i < call->args.size(); ++i) {
                if (call->args[i].name.empty()) {
                    if (p == pos) return arg_tys[i];
                    ++p;
                }
            }
            return std::nullopt;
        };

        auto compute_float_dt = [&](DType dt) {
            return is_float_dtype(dt) ? dt : DType::F32;
        };

        if (op == "embedding") {
            if (!is_int_dtype(in_ty.dtype)) {
                error(call->span, "embedding() expects integer token tensor (i32/i64), got " + in_ty.to_string());
            }
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight) {
                error(call->span, "embedding() requires a weight argument of shape [D, V]");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (wt->dims.size() != 2) {
                error(call->span, "embedding() weight must be 2D [D, V], got " + wt->to_string());
                return OomType::scalar(OomType::Kind::Error);
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            out_dims.push_back(wt->dims[0]);
            return OomType::tensor(DType::F32, std::move(out_dims));
        }

        if (op == "linear") {
            if (!is_float_dtype(in_ty.dtype)) {
                error(call->span, "linear() expects floating-point tensor input, got " + in_ty.to_string());
            }
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight) {
                error(call->span, "linear() requires a weight argument of shape [In, Out]");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (wt->dims.size() != 2) {
                error(call->span, "linear() weight must be 2D [In, Out], got " + wt->to_string());
                return OomType::scalar(OomType::Kind::Error);
            }
            if (!in_ty.dims.empty() && !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                error(call->span, "linear() input feature dim mismatch: input has " + in_ty.dims.back().to_string() +
                                  ", but weight '" + wt->ref_name + "' expects " + wt->dims[0].to_string());
            }
            if (auto bt = arg_ty_for(1, "bias"); bt.has_value() && bt->kind != OomType::Kind::Error) {
                if (bt->kind != OomType::Kind::Weight || bt->dims.size() != 1) {
                    error(call->span, "linear() bias must be a 1D weight [Out], got " + bt->to_string());
                } else if (!sym_dims_compatible(bt->dims[0], wt->dims[1])) {
                    error(call->span, "linear() bias dim mismatch: bias has " + bt->dims[0].to_string() +
                                      ", weight output is " + wt->dims[1].to_string());
                }
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) out_dims.back() = wt->dims[1];
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "rmsnorm") {
            if (auto wt = arg_ty_for(0, "weight"); wt.has_value() && wt->kind != OomType::Kind::Error) {
                if (wt->kind != OomType::Kind::Weight || wt->dims.size() != 1) {
                    error(call->span, "rmsnorm() weight must be a 1D weight, got " + wt->to_string());
                }
            }
            return in_ty;
        }

        if (op == "layernorm") {
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight || wt->dims.size() != 1) {
                error(call->span, "layernorm() requires a 1D weight argument");
            } else if (!in_ty.dims.empty() && !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                error(call->span, "layernorm() dim mismatch: input " + in_ty.dims.back().to_string() +
                                  " vs weight " + wt->dims[0].to_string());
            }
            if (auto bt = arg_ty_for(1, "bias"); bt.has_value() && bt->kind != OomType::Kind::Error) {
                if (bt->kind != OomType::Kind::Weight || bt->dims.size() != 1) {
                    error(call->span, "layernorm() bias must be a 1D weight");
                }
            }
            return in_ty;
        }

        if (op == "rope_neox") {
            return in_ty;
        }

        if (op == "cache_append" || op == "cache_ring" || op == "cache_set") {
            auto ct = arg_ty_for(0, "cache");
            if (!ct.has_value() || ct->kind != OomType::Kind::Cache) {
                error(call->span, op + "() requires a declared cache variable from 'fn arch'");
                return OomType::scalar(OomType::Kind::Error);
            }
            CacheMode expected_mode = (op == "cache_append") ? CacheMode::Append
                                    : (op == "cache_ring")   ? CacheMode::Ring
                                                             : CacheMode::Set;
            if (ct->cache_mode != expected_mode) {
                error(call->span, op + "() used on cache '" + ct->ref_name + "' declared with mode " +
                                  std::string(cache_mode_name(ct->cache_mode)));
            }
            if (ct->dims.size() >= 2 && !in_ty.dims.empty() &&
                !sym_dims_compatible(ct->dims[1], in_ty.dims.back())) {
                error(call->span, op + "() feature dim mismatch: input " + in_ty.dims.back().to_string() +
                                  " vs cache '" + ct->ref_name + "' dim " + ct->dims[1].to_string());
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2 && op != "cache_set") {
                out_dims[out_dims.size() - 2] = SymDim::unknown(); // L_cache
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "gqa_attention" || op == "bidir_attention" || op == "cross_attention") {
            auto kt = arg_ty_for(0, "k");
            auto vt = arg_ty_for(1, "v");
            if (!kt.has_value() || kt->kind != OomType::Kind::Tensor ||
                !vt.has_value() || vt->kind != OomType::Kind::Tensor) {
                error(call->span, op + "(k, v) requires tensor K and V arguments");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (kt->dims.size() != in_ty.dims.size() || vt->dims.size() != in_ty.dims.size()) {
                error(call->span, op + "(k, v) Q/K/V tensor ranks must match");
            }
            return in_ty;
        }

        if (op == "cascade_gqa_attention") {
            auto pk = arg_ty_for(0, "prefix_k");
            auto pv = arg_ty_for(1, "prefix_v");
            auto sk = arg_ty_for(2, "suffix_k");
            auto sv = arg_ty_for(3, "suffix_v");
            if (!pk || pk->kind != OomType::Kind::Cache || !pv || pv->kind != OomType::Kind::Cache ||
                !sk || sk->kind != OomType::Kind::Tensor || !sv || sv->kind != OomType::Kind::Tensor) {
                error(call->span, "cascade_gqa_attention(prefix_k, prefix_v, suffix_k, suffix_v) invalid arguments");
            }
            return in_ty;
        }

        if (op == "add" || op == "mul" || op == "swiglu" || op == "geglu") {
            auto ot = arg_ty_for(0, (op == "swiglu" || op == "geglu") ? "gate" : "other");
            if (!ot.has_value() || ot->kind != OomType::Kind::Tensor) {
                error(call->span, op + "() requires a tensor argument");
                return OomType::scalar(OomType::Kind::Error);
            }
            tensors_compatible(in_ty, *ot, call->span, op + "()");
            std::vector<SymDim> unified;
            for (size_t i = 0; i < std::min(in_ty.dims.size(), ot->dims.size()); ++i) {
                unified.push_back(unify_dim(in_ty.dims[i], ot->dims[i]));
            }
            return OomType::tensor(in_ty.dtype, std::move(unified));
        }

        if (op == "relu" || op == "gelu" || op == "silu" || op == "sigmoid" || op == "logit_softcap" || op == "l2_norm") {
            return in_ty;
        }

        if (op == "scale") {
            auto ft = arg_ty_for(0, "factor");
            if (!ft.has_value()) {
                error(call->span, "scale() requires a scalar or weight argument");
            } else if (ft->kind != OomType::Kind::Float && ft->kind != OomType::Kind::Int &&
                       ft->kind != OomType::Kind::Weight && ft->kind != OomType::Kind::Error) {
                error(call->span, "scale() argument must be float, int, or weight, got " + ft->to_string());
            }
            return in_ty;
        }

        if (op == "slice") {
            const NamedArg* off_a = find_arg(call, 0, "offset");
            const NamedArg* len_a = find_arg(call, 1, "len");
            if (!off_a || !len_a) {
                error(call->span, "slice(offset, len) requires offset and len integer arguments");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::optional<int64_t> off_c, len_c;
            (void)expr_to_sym(off_a->value, &off_c);
            std::string len_s = expr_to_sym(len_a->value, &len_c);
            if (off_c && *off_c < 0) error(off_a->value->span, "slice() offset must be >= 0");
            if (len_c && *len_c <= 0) error(len_a->value->span, "slice() len must be > 0");

            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                out_dims.back() = len_c ? SymDim::constant(*len_c)
                                        : (len_s == "_" ? SymDim::unknown() : SymDim::symbol(len_s));
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "split" || op == "slice_qkv") {
            int64_t n_parts = 3;
            if (op == "split") {
                const NamedArg* na = find_arg(call, 0, "n");
                std::optional<int64_t> nc;
                if (na) (void)expr_to_sym(na->value, &nc);
                if (!nc.has_value() || *nc < 2) {
                    error(call->span, "split(n) requires a compile-time constant integer n >= 2");
                    return OomType::scalar(OomType::Kind::Error);
                }
                n_parts = *nc;
            }
            std::vector<SymDim> part_dims = in_ty.dims;
            if (!part_dims.empty() && !part_dims.back().is_unknown) {
                if (part_dims.back().concrete.has_value()) {
                    int64_t d = *part_dims.back().concrete;
                    if (d % n_parts != 0) {
                        error(call->span, op + "(): last dim " + std::to_string(d) +
                                          " is not divisible by " + std::to_string(n_parts));
                    } else {
                        part_dims.back() = SymDim::constant(d / n_parts);
                    }
                } else {
                    std::string ds = expand_sym(part_dims.back().expr_str);
                    std::string pfx1 = std::to_string(n_parts) + " * ";
                    std::string sfx1 = " * " + std::to_string(n_parts);
                    if (ds.rfind(pfx1, 0) == 0) {
                        part_dims.back() = SymDim::symbol(ds.substr(pfx1.size()));
                    } else if (ds.size() > sfx1.size() && ds.compare(ds.size() - sfx1.size(), sfx1.size(), sfx1) == 0) {
                        part_dims.back() = SymDim::symbol(ds.substr(0, ds.size() - sfx1.size()));
                    } else {
                        part_dims.back() = SymDim::symbol(part_dims.back().expr_str + " / " + std::to_string(n_parts));
                    }
                }
            }
            OomType tup;
            tup.kind = OomType::Kind::Tuple;
            for (int64_t i = 0; i < n_parts; ++i) {
                tup.tuple_elems.push_back(OomType::tensor(in_ty.dtype, part_dims));
            }
            return tup;
        }

        if (op == "spatial_merge") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2) {
                auto& ldim = out_dims[out_dims.size() - 2];
                auto& ddim = out_dims[out_dims.size() - 1];
                if (!ldim.is_unknown) {
                    ldim = ldim.concrete ? SymDim::constant(*ldim.concrete / 4) : SymDim::symbol(ldim.expr_str + " / 4");
                }
                if (!ddim.is_unknown) {
                    ddim = ddim.concrete ? SymDim::constant(*ddim.concrete * 4) : SymDim::symbol(ddim.expr_str + " * 4");
                }
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "conv1d") {
            auto wt = arg_ty_for(0, "weight");
            if (!wt.has_value() || wt->kind != OomType::Kind::Weight || (wt->dims.size() != 3 && wt->dims.size() != 2)) {
                error(call->span, "conv1d() requires weight of shape [Cin, K, Cout] or [Cin, Cout]");
                return OomType::scalar(OomType::Kind::Error);
            }
            if (!in_ty.dims.empty() && !sym_dims_compatible(in_ty.dims.back(), wt->dims[0])) {
                error(call->span, "conv1d() input channel mismatch: " + in_ty.dims.back().to_string() +
                                  " vs weight Cin " + wt->dims[0].to_string());
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            if (out_dims.size() >= 2) out_dims[out_dims.size() - 2] = SymDim::unknown();
            if (!out_dims.empty()) out_dims.back() = wt->dims.back();
            return OomType::tensor(compute_float_dt(in_ty.dtype), std::move(out_dims));
        }

        if (op == "mean_pool") {
            if (in_ty.dims.size() < 2) {
                error(call->span, "mean_pool() requires at least a 2D tensor [.., L, D]");
                return OomType::scalar(OomType::Kind::Error);
            }
            std::vector<SymDim> out_dims = in_ty.dims;
            out_dims.erase(out_dims.end() - 2);
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        if (op == "transpose") {
            const NamedArg* a0 = find_arg(call, 0, "dim0");
            const NamedArg* a1 = find_arg(call, 1, "dim1");
            std::optional<int64_t> d0, d1;
            if (a0) (void)expr_to_sym(a0->value, &d0);
            if (a1) (void)expr_to_sym(a1->value, &d1);
            std::vector<SymDim> out_dims = in_ty.dims;
            if (d0 && d1) {
                int64_t r = static_cast<int64_t>(out_dims.size());
                int64_t i0 = (*d0 < 0) ? r + *d0 : *d0;
                int64_t i1 = (*d1 < 0) ? r + *d1 : *d1;
                if (i0 < 0 || i0 >= r || i1 < 0 || i1 >= r) {
                    error(call->span, "transpose() axis out of range for rank " + std::to_string(r));
                } else {
                    std::swap(out_dims[static_cast<size_t>(i0)], out_dims[static_cast<size_t>(i1)]);
                }
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }

        // Qwen4 Hyper-Connection & hybrid composite operators
        if (op == "hc_expand") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                out_dims.back() = SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }
        if (op == "hc_pre_mix") {
            std::vector<SymDim> mixed_dims = in_ty.dims;
            std::vector<SymDim> inj_dims   = in_ty.dims;
            if (!mixed_dims.empty()) {
                mixed_dims.back() = res_.arch_members.count("n_embd") ? SymDim::symbol("n_embd") : SymDim::unknown();
                inj_dims.back()   = res_.arch_members.count("hc_count") ? SymDim::symbol("hc_count") : SymDim::unknown();
            }
            OomType tup;
            tup.kind = OomType::Kind::Tuple;
            tup.tuple_elems = {
                OomType::tensor(in_ty.dtype, std::move(mixed_dims)),
                OomType::tensor(in_ty.dtype, std::move(inj_dims)),
            };
            return tup;
        }
        if (op == "hc_final_mix") {
            std::vector<SymDim> out_dims = in_ty.dims;
            if (!out_dims.empty()) {
                out_dims.back() = res_.arch_members.count("n_embd") ? SymDim::symbol("n_embd") : SymDim::unknown();
            }
            return OomType::tensor(in_ty.dtype, std::move(out_dims));
        }
        if (op == "hc_inject") {
            auto tgt = arg_ty_for(0, "target");
            auto iw  = arg_ty_for(1, "inject_w");
            if (!tgt || tgt->kind != OomType::Kind::Tensor || !iw || iw->kind != OomType::Kind::Tensor) {
                error(call->span, "hc_inject(target, inject_w) expects tensor target and inject_w");
                return OomType::scalar(OomType::Kind::Error);
            }
            return *tgt;
        }
        if (op == "ple_layer" || op == "gated_deltanet" || op == "qsa_attention" || op == "sparse_moe") {
            return in_ty;
        }

        if (auto iit = imported_ops_.find(op); iit != imported_ops_.end()) {
            const auto& info = iit->second;
            if (call->lhs) {
                add_ref(call->lhs->span, info.symbol_idx);
                add_hover(call->lhs->span, "```oom\n" + info.doc.signature + "\n```\n" + info.doc.summary);
            }

            // 1. Validate primary pipeline input tensor against imported forward(a, input0, ...)
            const OomType& sub_in = info.input_type;
            if (in_ty.dtype != sub_in.dtype && sub_in.dtype != DType::UNKNOWN && in_ty.dtype != DType::UNKNOWN) {
                error(call->span, "Imported operator '" + op + "' expects input dtype " +
                                  oom_dtype_str(sub_in.dtype) + ", got " + oom_dtype_str(in_ty.dtype));
            }
            if (in_ty.dims.size() != sub_in.dims.size()) {
                error(call->span, "Imported operator '" + op + "' expects " +
                                  std::to_string(sub_in.dims.size()) + "D input (" + sub_in.to_string() +
                                  "), got " + std::to_string(in_ty.dims.size()) + "D (" + in_ty.to_string() + ")");
            }

            std::unordered_map<std::string, SymDim> dim_subst;
            const size_t min_rank = std::min(in_ty.dims.size(), sub_in.dims.size());
            for (size_t d = 0; d < min_rank; ++d) {
                const SymDim& exp_d = sub_in.dims[d];
                const SymDim& act_d = in_ty.dims[d];
                if (exp_d.is_unknown) continue;
                if (exp_d.concrete.has_value()) {
                    if (!sym_dims_compatible(exp_d, act_d)) {
                        error(call->span, "Imported operator '" + op + "' input dim " + std::to_string(d) +
                                          " mismatch: expected " + exp_d.to_string() + ", got " + act_d.to_string());
                    }
                } else if (!exp_d.expr_str.empty()) {
                    auto sit = dim_subst.find(exp_d.expr_str);
                    if (sit == dim_subst.end()) {
                        dim_subst[exp_d.expr_str] = act_d;
                    } else if (!sym_dims_compatible(sit->second, act_d)) {
                        error(call->span, "Imported operator '" + op + "' symbolic dim '" + exp_d.expr_str +
                                          "' mismatch: " + sit->second.to_string() + " vs " + act_d.to_string());
                    }
                }
            }

            // 2. Validate optional `prefix` / `layer` scope arg and any extra tensor arguments
            std::vector<OomType> extra_tensor_args;
            bool saw_prefix = false;
            for (size_t i = 0; i < call->args.size(); ++i) {
                const auto& a   = call->args[i];
                const auto& aty = arg_tys[i];
                if (a.name == "prefix" || a.name == "layer") {
                    saw_prefix = true;
                    if (aty.kind != OomType::Kind::String && aty.kind != OomType::Kind::Prefix &&
                        aty.kind != OomType::Kind::LayerRef && aty.kind != OomType::Kind::Error) {
                        error(a.value->span, "Imported operator '" + op + "' " + a.name +
                                             "= argument must be a layer, prefix, or string, got " + aty.to_string());
                    }
                } else if (a.name.empty() && !saw_prefix &&
                           (aty.kind == OomType::Kind::LayerRef || aty.kind == OomType::Kind::Prefix ||
                            aty.kind == OomType::Kind::String)) {
                    saw_prefix = true;
                } else if (a.name.empty()) {
                    extra_tensor_args.push_back(aty);
                } else {
                    // Named extra tensor parameter?
                    bool matched_param = false;
                    for (const auto& [pname, pty] : info.extra_tensor_params) {
                        if (pname == a.name) {
                            matched_param = true;
                            if (aty.kind != OomType::Kind::Tensor && aty.kind != OomType::Kind::Error) {
                                error(a.value->span, "Imported operator '" + op + "' parameter '" + pname +
                                                     "' expects tensor " + pty.to_string() + ", got " + aty.to_string());
                            }
                            break;
                        }
                    }
                    if (!matched_param) {
                        error(a.name_span, "Unknown named argument '" + a.name + "' for imported operator '" + op + "'");
                    }
                }
            }
            if (extra_tensor_args.size() > info.extra_tensor_params.size()) {
                error(call->span, "Too many positional tensor arguments for imported operator '" + op +
                                  "' (expected " + std::to_string(info.extra_tensor_params.size()) +
                                  ", got " + std::to_string(extra_tensor_args.size()) + ")");
            } else {
                for (size_t i = 0; i < extra_tensor_args.size(); ++i) {
                    const auto& act = extra_tensor_args[i];
                    const auto& exp = info.extra_tensor_params[i].second;
                    if (act.kind != OomType::Kind::Tensor && act.kind != OomType::Kind::Error) {
                        error(call->span, "Imported operator '" + op + "' argument " + std::to_string(i + 1) +
                                          " expects tensor " + exp.to_string() + ", got " + act.to_string());
                    } else if (act.kind == OomType::Kind::Tensor && act.dims.size() != exp.dims.size()) {
                        error(call->span, "Imported operator '" + op + "' argument " + std::to_string(i + 1) +
                                          " rank mismatch: expected " + exp.to_string() + ", got " + act.to_string());
                    }
                }
            }

            // 3. Substitute bound symbolic input dims into sub-module return shape
            std::vector<SymDim> out_dims;
            out_dims.reserve(info.return_type.dims.size());
            for (const auto& od : info.return_type.dims) {
                if (od.is_unknown || od.concrete.has_value()) {
                    out_dims.push_back(od);
                } else if (auto sit = dim_subst.find(od.expr_str); sit != dim_subst.end()) {
                    out_dims.push_back(sit->second);
                } else if (res_.arch_members.count(od.expr_str) || free_dim_symbols_.count(od.expr_str)) {
                    out_dims.push_back(od);
                } else {
                    // Sub-module private symbolic config dim (resolved concretely at compile time)
                    out_dims.push_back(SymDim::unknown());
                }
            }
            return OomType::tensor(info.return_type.dtype, std::move(out_dims));
        }

        error(call->span, "Unknown pipeline operator '" + op + "'");
        return OomType::scalar(OomType::Kind::Error);
    }

    const OomModule&                                                      mod_;
    std::string                                                           base_dir_;
    std::vector<std::string>                                              import_stack_;
    std::unordered_map<std::string, ImportedOpInfo>                       imported_ops_;
    TypeCheckResult                                                       res_;
    std::vector<std::unordered_map<std::string, VarBinding>>              scopes_;
    std::unordered_map<std::string, size_t>                               arch_member_sym_idx_;
    std::unordered_map<std::string, std::unordered_map<std::string, size_t>> layer_member_sym_idx_;
    std::unordered_map<std::string, int64_t>                              arch_const_ints_;
    std::unordered_map<std::string, std::string>                          arch_sym_aliases_;
    std::unordered_set<std::string>                                       arch_dynamic_dims_;
    std::unordered_set<std::string>                                       free_dim_symbols_;
    std::string                                                           arch_param_name_ = "a";
    OomType                                                               expected_return_type_;
    bool                                                                  in_arch_         = false;
    bool                                                                  allow_free_dims_ = false;
    bool                                                                  saw_return_      = false;
};

} // namespace

TypeCheckResult typecheck_oom(const OomModule& mod, const std::string& base_dir) {
    TypeChecker tc(mod, base_dir);
    return tc.run();
}

} // namespace llmoo::oom
