#include "llmoo/ir/shared_prefix.hpp"
#include <algorithm>
#include <unordered_map>

namespace llmoo {

bool compile_shared_prefix_ir(const ModelIR&            base_ir,
                              const ModelConfig&        cfg,
                              const TensorShapeMap&     weight_shapes,
                              const TargetCapabilities& caps,
                              int                       batch_size,
                              int                       prefix_len,
                              int                       suffix_capacity,
                              CompiledSharedPrefixIR&   out_compiled,
                              std::string*              out_error) {
    auto fail = [&](const std::string& msg) {
        if (out_error) *out_error = msg;
        return false;
    };

    if (batch_size <= 0) return fail("batch_size must be > 0");
    if (prefix_len <= 0) return fail("prefix_len must be > 0");
    if (suffix_capacity <= 0) return fail("suffix_capacity must be > 0");

    // 1. 构造 Phase 1 (Shared Prefix Graph): 缓存长度精准锁定为 prefix_len（不浪费多余 ctx 空间！）
    ModelIR prefix_ir = base_ir;
    prefix_ir.arch_name = base_ir.arch_name + "_shared_prefix_p1";
    for (auto& cv : prefix_ir.cached_vars) {
        if (cv.max_len <= 0) {
            cv.max_len = prefix_len;
        }
    }

    // 2. 构造 Phase 2 (Forked Multi-Suffix Cascade Graph):
    //    自动识别 `CACHE_APPEND(k_cache) -> k_all`, `CACHE_APPEND(v_cache) -> v_all`, `GQA_ATTENTION(q, k_all, v_all)`
    //    并将私有后缀缓存长度精准锁定为 suffix_capacity，同时将 GQA_ATTENTION 改写为 CASCADE_GQA_ATTENTION
    ModelIR suffix_ir;
    suffix_ir.arch_name = base_ir.arch_name + "_shared_prefix_p2";
    suffix_ir.params    = base_ir.params;

    std::unordered_map<std::string, std::string> prefix_to_suffix_cache;
    for (const auto& cv : base_ir.cached_vars) {
        CachedVarDecl priv = cv;
        priv.name = "suffix_" + cv.name;
        if (priv.max_len <= 0) {
            priv.max_len = suffix_capacity;
        }
        prefix_to_suffix_cache[cv.name] = priv.name;
        suffix_ir.cached_vars.push_back(std::move(priv));
    }

    // 跟踪每个 slot 最近一次由哪个原始 CACHE_APPEND 产出（用来关联共享前缀缓存名）
    std::unordered_map<std::string, std::string> slot_to_prefix_cache;
    bool has_cascade = false;

    for (const auto& node : base_ir.ops) {
        OpNode rewritten = node;
        if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
            auto it = prefix_to_suffix_cache.find(node.weight);
            if (it != prefix_to_suffix_cache.end()) {
                if (node.op == OpType::CACHE_APPEND) {
                    slot_to_prefix_cache[node.out] = node.weight;
                }
                rewritten.weight = it->second;
            }
            suffix_ir.ops.push_back(std::move(rewritten));
            continue;
        }

        if (node.op == OpType::GQA_ATTENTION) {
            auto kit = slot_to_prefix_cache.find(node.in1);
            auto vit = slot_to_prefix_cache.find(node.in2);
            if (kit != slot_to_prefix_cache.end() && vit != slot_to_prefix_cache.end()) {
                rewritten.op         = OpType::CASCADE_GQA_ATTENTION;
                rewritten.cache_refs = {kit->second, vit->second}; // 只读引用 Phase 1 的单份共享前缀 KV
                has_cascade          = true;
            }
            suffix_ir.ops.push_back(std::move(rewritten));
            continue;
        }

        if (!rewritten.cache_refs.empty()) {
            for (auto& ref : rewritten.cache_refs) {
                auto it = prefix_to_suffix_cache.find(ref);
                if (it != prefix_to_suffix_cache.end()) {
                    ref = it->second;
                }
            }
        }
        suffix_ir.ops.push_back(std::move(rewritten));
    }

    // 3. 复用标准 compile_ir Pass 分别编译两阶段图，自动完成维度推导与活跃性分析
    ModelConfig p_cfg = cfg;
    p_cfg.n_ctx = prefix_len;
    ModelConfig s_cfg = cfg;
    s_cfg.n_ctx = suffix_capacity;

    CompiledSharedPrefixIR res;
    res.batch_size             = batch_size;
    res.prefix_len             = prefix_len;
    res.suffix_capacity        = suffix_capacity;
    res.uses_cascade_attention = has_cascade && caps.supports_op(OpType::CASCADE_GQA_ATTENTION);

    if (!compile_ir(prefix_ir, p_cfg, weight_shapes, caps, res.prefix_compiled, out_error)) {
        return false;
    }
    if (!compile_ir(suffix_ir, s_cfg, weight_shapes, caps, res.suffix_compiled, out_error)) {
        return false;
    }

    // 4. 计算精确 KV 内存节省统计：
    //    - 共享前缀部分（Append 类缓存）全批次仅存 1 份，而固定状态类（Ring/Set）需按 B 份独立保存
    size_t shared_append_bytes = 0;
    size_t fixed_state_bytes   = 0;
    for (const auto& c : res.prefix_compiled.caches) {
        if (c.mode == CacheMode::Append) {
            shared_append_bytes += c.total_bytes;
        } else {
            fixed_state_bytes += c.total_bytes;
        }
    }

    size_t per_req_suffix_append_bytes = 0;
    for (const auto& c : res.suffix_compiled.caches) {
        if (c.mode == CacheMode::Append) {
            per_req_suffix_append_bytes += c.total_bytes;
        }
    }

    const size_t B = static_cast<size_t>(batch_size);
    res.shared_prefix_kv_bytes  = shared_append_bytes;
    res.private_suffix_kv_bytes = B * (per_req_suffix_append_bytes + fixed_state_bytes);
    res.total_shared_kv_bytes   = res.shared_prefix_kv_bytes + res.private_suffix_kv_bytes;
    res.independent_kv_bytes    = B * (shared_append_bytes + per_req_suffix_append_bytes + fixed_state_bytes);
    res.saved_kv_bytes          = (res.independent_kv_bytes > res.total_shared_kv_bytes)
                                      ? (res.independent_kv_bytes - res.total_shared_kv_bytes)
                                      : 0;
    res.kv_savings_pct = (res.independent_kv_bytes > 0)
                             ? (100.0 * static_cast<double>(res.saved_kv_bytes) /
                                static_cast<double>(res.independent_kv_bytes))
                             : 0.0;

    out_compiled = std::move(res);
    return true;
}

bool compile_shared_prefix_ir(const ModelIR&          base_ir,
                              const ModelConfig&      cfg,
                              const TensorShapeMap&   weight_shapes,
                              int                     batch_size,
                              int                     prefix_len,
                              int                     suffix_capacity,
                              CompiledSharedPrefixIR& out_compiled,
                              std::string*            out_error) {
    return compile_shared_prefix_ir(base_ir, cfg, weight_shapes, TargetCapabilities{},
                                    batch_size, prefix_len, suffix_capacity,
                                    out_compiled, out_error);
}

} // namespace llmoo
