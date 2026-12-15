#include "llmoo/ir/pass.hpp"
#include <algorithm>
#include <unordered_set>

namespace llmoo {

namespace {

int lookup_weight_in_dim(const TensorShapeMap& shapes, const std::string& name) {
    auto it = shapes.find(name);
    if (it != shapes.end()) return static_cast<int>(it->second.in_features());
    if (name == "output.weight") {
        auto emb = shapes.find("token_embd.weight");
        if (emb != shapes.end()) return static_cast<int>(emb->second.in_features());
    }
    return 0;
}

int lookup_weight_out_dim(const TensorShapeMap& shapes, const std::string& name) {
    auto it = shapes.find(name);
    if (it != shapes.end()) return static_cast<int>(it->second.out_features());
    if (name == "output.weight") {
        auto emb = shapes.find("token_embd.weight");
        if (emb != shapes.end()) return static_cast<int>(emb->second.out_features());
    }
    return 0;
}

bool is_cache_op(OpType op) {
    return op == OpType::CACHE_APPEND || op == OpType::CACHE_RING || op == OpType::CACHE_SET;
}

CacheMode op_to_cache_mode(OpType op) {
    switch (op) {
        case OpType::CACHE_APPEND: return CacheMode::Append;
        case OpType::CACHE_RING:   return CacheMode::Ring;
        case OpType::CACHE_SET:    return CacheMode::Set;
        default:                   return CacheMode::Append;
    }
}

bool is_cross_token_or_stateful_op(OpType op) {
    return op == OpType::CACHE_APPEND   ||
           op == OpType::CACHE_RING     ||
           op == OpType::CACHE_SET      ||
           op == OpType::GQA_ATTENTION  ||
           op == OpType::ROPE_NEOX      ||
           op == OpType::EMBEDDING      ||
           op == OpType::PLE_LAYER      ||
           op == OpType::GATED_DELTANET ||
           op == OpType::QSA_ATTENTION  ||
           op == OpType::CASCADE_GQA_ATTENTION;
}

} // namespace

bool compile_ir(const ModelIR&        ir,
                const ModelConfig&    cfg,
                const TensorShapeMap& weight_shapes,
                CompiledIR&           out_compiled,
                std::string*          out_error) {
    CompiledIR result;
    result.ir = ir;

    auto fail = [&](const std::string& msg) {
        if (out_error) *out_error = msg;
        return false;
    };

    if (ir.ops.empty()) {
        return fail("ModelIR has no ops");
    }

    // 1. 登记所有 cached_var 声明，解析缓存长度（max_len == 0 时自动取 cfg.n_ctx）
    std::vector<bool> cache_mode_seen(ir.cached_vars.size(), false);
    std::vector<int>  cache_max_layer(ir.cached_vars.size(), -1);

    result.caches.reserve(ir.cached_vars.size());
    for (const auto& decl : ir.cached_vars) {
        if (result.cache_index.count(decl.name)) {
            return fail("Duplicate cached_var declaration: " + decl.name);
        }
        ResolvedCacheSpec spec;
        spec.name      = decl.name;
        spec.dtype     = decl.dtype;
        spec.length    = (decl.max_len > 0) ? decl.max_len : cfg.n_ctx;
        spec.n_layers  = 1;
        spec.per_layer = false;
        if (spec.length <= 0) {
            return fail("Resolved cache length <= 0 for cached_var '" + decl.name + "'");
        }
        result.cache_index[decl.name] = result.caches.size();
        result.caches.push_back(std::move(spec));
    }

    // 2. 沿 IR 算子流执行符号形状推导，自动推导每个 cached_var 的 feature_dim、layer 数与字节数
    auto& slot_dims = result.slot_feature_dims;
    if (cfg.input_dim > 0) {
        slot_dims["inputs"] = cfg.input_dim;
    }

    bool uses_tokens = false;
    int  last_cross_token_op = -1;

    for (size_t idx = 0; idx < ir.ops.size(); ++idx) {
        const OpNode& node = ir.ops[idx];
        if (node.in0 == "tokens") uses_tokens = true;
        if (is_cross_token_or_stateful_op(node.op)) {
            last_cross_token_op = static_cast<int>(idx);
        }

        switch (node.op) {
            case OpType::EMBEDDING: {
                int dim = lookup_weight_in_dim(weight_shapes, node.weight);
                if (dim <= 0) dim = cfg.n_embd;
                if (dim <= 0) return fail("Cannot infer embedding dim for weight: " + node.weight);
                slot_dims[node.out] = dim;
                break;
            }
            case OpType::LINEAR: {
                int out_dim = lookup_weight_out_dim(weight_shapes, node.weight);
                if (out_dim <= 0 && node.out == "logits") out_dim = cfg.n_vocab;
                if (out_dim <= 0) return fail("Cannot infer linear out_dim for weight: " + node.weight);
                slot_dims[node.out] = out_dim;
                break;
            }
            case OpType::RMS_NORM:
            case OpType::ROPE_NEOX:
            case OpType::RELU:
            case OpType::GELU:
            case OpType::SILU:
            case OpType::SWIGLU:
            case OpType::GQA_ATTENTION:
            case OpType::CASCADE_GQA_ATTENTION:
            case OpType::RESIDUAL_ADD:
            case OpType::HC_INJECT:
            case OpType::SPARSE_MOE: {
                auto it = slot_dims.find(node.in0);
                if (it != slot_dims.end()) {
                    slot_dims[node.out] = it->second;
                }
                break;
            }
            case OpType::HC_EXPAND: {
                auto it = slot_dims.find(node.in0);
                int d = (it != slot_dims.end()) ? it->second : cfg.n_embd;
                slot_dims[node.out] = d * std::max(1, cfg.hc_count);
                break;
            }
            case OpType::HC_PRE_MIX: {
                slot_dims[node.out] = cfg.n_embd;
                if (!node.out2.empty()) {
                    slot_dims[node.out2] = std::max(1, cfg.hc_count);
                }
                break;
            }
            case OpType::PLE_LAYER: {
                auto bind_cache = [&](const std::string& cname, CacheMode mode, int fdim) -> bool {
                    auto cit = result.cache_index.find(cname);
                    if (cit == result.cache_index.end()) {
                        return fail("PLE_LAYER references undeclared cached_var '" + cname + "'");
                    }
                    size_t cidx = cit->second;
                    auto& spec = result.caches[cidx];
                    spec.mode = mode;
                    cache_mode_seen[cidx] = true;
                    spec.feature_dim = fdim;
                    if (node.layer_idx >= 0) {
                        spec.per_layer = true;
                        cache_max_layer[cidx] = std::max(cache_max_layer[cidx], node.layer_idx);
                        spec.n_layers = cache_max_layer[cidx] + 1;
                    }
                    return true;
                };
                if (node.cache_refs.size() >= 2) {
                    if (!bind_cache(node.cache_refs[0], CacheMode::Ring, 1)) return false;
                    if (!bind_cache(node.cache_refs[1], CacheMode::Ring, cfg.n_embd * std::max(1, cfg.hc_count))) return false;
                }
                slot_dims[node.out] = cfg.n_embd * std::max(1, cfg.hc_count);
                break;
            }
            case OpType::GATED_DELTANET: {
                auto bind_cache = [&](const std::string& cname, CacheMode mode, int fdim) -> bool {
                    auto cit = result.cache_index.find(cname);
                    if (cit == result.cache_index.end()) {
                        return fail("GATED_DELTANET references undeclared cached_var '" + cname + "'");
                    }
                    size_t cidx = cit->second;
                    auto& spec = result.caches[cidx];
                    spec.mode = mode;
                    cache_mode_seen[cidx] = true;
                    spec.feature_dim = fdim;
                    if (node.layer_idx >= 0) {
                        spec.per_layer = true;
                        cache_max_layer[cidx] = std::max(cache_max_layer[cidx], node.layer_idx);
                        spec.n_layers = cache_max_layer[cidx] + 1;
                    }
                    return true;
                };
                const int key_dim   = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
                const int value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                const int conv_dim  = key_dim * 2 + value_dim;
                const int state_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim;
                if (node.cache_refs.size() >= 2) {
                    if (!bind_cache(node.cache_refs[0], CacheMode::Ring, conv_dim)) return false;
                    if (!bind_cache(node.cache_refs[1], CacheMode::Set,  state_dim)) return false;
                }
                slot_dims[node.out] = cfg.n_embd;
                break;
            }
            case OpType::QSA_ATTENTION: {
                auto bind_cache = [&](const std::string& cname, CacheMode mode, int fdim) -> bool {
                    auto cit = result.cache_index.find(cname);
                    if (cit == result.cache_index.end()) {
                        return fail("QSA_ATTENTION references undeclared cached_var '" + cname + "'");
                    }
                    size_t cidx = cit->second;
                    auto& spec = result.caches[cidx];
                    spec.mode = mode;
                    cache_mode_seen[cidx] = true;
                    spec.feature_dim = fdim;
                    if (node.layer_idx >= 0) {
                        spec.per_layer = true;
                        cache_max_layer[cidx] = std::max(cache_max_layer[cidx], node.layer_idx);
                        spec.n_layers = cache_max_layer[cidx] + 1;
                    }
                    return true;
                };
                const int hdim   = cfg.head_dim > 0 ? cfg.head_dim : (cfg.n_embd / std::max(1, cfg.n_head));
                const int kv_dim = cfg.n_head_kv * hdim;
                const int idx_d  = cfg.indexer_kv_heads * cfg.indexer_head_dim;
                if (node.cache_refs.size() >= 3) {
                    if (!bind_cache(node.cache_refs[0], CacheMode::Append, kv_dim)) return false;
                    if (!bind_cache(node.cache_refs[1], CacheMode::Append, kv_dim)) return false;
                    if (!bind_cache(node.cache_refs[2], CacheMode::Append, idx_d))  return false;
                }
                slot_dims[node.out] = cfg.n_embd;
                break;
            }
            case OpType::CACHE_APPEND:
            case OpType::CACHE_RING:
            case OpType::CACHE_SET: {
                auto cit = result.cache_index.find(node.weight);
                if (cit == result.cache_index.end()) {
                    return fail("Op " + std::string(op_type_name(node.op)) +
                                " references undeclared cached_var '" + node.weight + "'");
                }
                const size_t cidx = cit->second;
                auto& spec        = result.caches[cidx];
                const CacheMode m = op_to_cache_mode(node.op);
                if (cache_mode_seen[cidx] && spec.mode != m) {
                    return fail("Conflicting cache modes on cached_var '" + spec.name + "'");
                }
                spec.mode             = m;
                cache_mode_seen[cidx] = true;

                auto dit = slot_dims.find(node.in0);
                if (dit == slot_dims.end() || dit->second <= 0) {
                    return fail("Cannot infer feature_dim entering cached_var '" + spec.name +
                                "' from slot '" + node.in0 + "'");
                }
                if (spec.feature_dim == 0) {
                    spec.feature_dim = dit->second;
                } else if (spec.feature_dim != dit->second) {
                    return fail("Inconsistent feature_dim for cached_var '" + spec.name + "': " +
                                std::to_string(spec.feature_dim) + " vs " + std::to_string(dit->second));
                }

                if (node.layer_idx >= 0) {
                    spec.per_layer = true;
                    cache_max_layer[cidx] = std::max(cache_max_layer[cidx], node.layer_idx);
                    spec.n_layers = cache_max_layer[cidx] + 1;
                }
                slot_dims[node.out] = spec.feature_dim;
                break;
            }
        }
    }

    // 3. 汇总所有已解析缓存的总元素数与显存占用
    size_t total_bytes = 0;
    for (size_t i = 0; i < result.caches.size(); ++i) {
        auto& spec = result.caches[i];
        if (!cache_mode_seen[i] || spec.feature_dim <= 0) {
            return fail("Declared cached_var '" + spec.name + "' is never written by any cache op");
        }
        spec.total_elems = static_cast<size_t>(spec.n_layers) *
                           static_cast<size_t>(spec.feature_dim) *
                           static_cast<size_t>(spec.length);
        spec.total_bytes = spec.total_elems * dtype_size_bytes(spec.dtype);
        total_bytes += spec.total_bytes;
    }
    result.total_cache_bytes = total_bytes;

    // 4. 自动 Prefill 尾部单 token 切片分析（等价于 llama.cpp 最后一层 FFN/LM Head 仅算末 token）
    if (uses_tokens && last_cross_token_op >= 0 &&
        static_cast<size_t>(last_cross_token_op + 1) < ir.ops.size()) {
        const int slice_op = last_cross_token_op + 1;

        // 反向活跃变量分析：找出 [slice_op .. ops.size()) 读取但尚未在该段内覆写的槽位
        std::unordered_set<std::string> live;
        live.insert("logits");
        for (int i = static_cast<int>(ir.ops.size()) - 1; i >= slice_op; --i) {
            const OpNode& op = ir.ops[static_cast<size_t>(i)];
            if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT) {
                live.erase(op.out);
            }
            if (!op.out2.empty()) {
                live.erase(op.out2);
            }
            if (!op.in0.empty()) live.insert(op.in0);
            if (!op.in1.empty()) live.insert(op.in1);
            if (!op.in2.empty()) live.insert(op.in2);
        }
        live.erase("tokens");
        live.erase("inputs");

        if (!live.empty()) {
            result.prefill_last_token_slice_op = slice_op;
            result.slice_live_slots.assign(live.begin(), live.end());
            std::sort(result.slice_live_slots.begin(), result.slice_live_slots.end());
        }
    }

    out_compiled = std::move(result);
    return true;
}

} // namespace llmoo
