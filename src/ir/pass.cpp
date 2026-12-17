#include "llmoo/ir/pass.hpp"
#include <algorithm>
#include <cmath>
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

// 判定算子是否必须保留完整序列 L（阻断 prefill 末 token 切片）：
// 仅写持久缓存的有状态算子、双向跨 token 混合算子及序列查表算子会阻断切片；
// ROPE_NEOX 与只读 KV Cache 的因果 GQA_ATTENTION 对最后 token 均逐 token 独立，允许在切片后以 cur_L=1 执行。
bool is_cross_token_or_stateful_op(OpType op) {
    return op == OpType::CACHE_APPEND    ||
           op == OpType::CACHE_RING      ||
           op == OpType::CACHE_SET       ||
           op == OpType::BIDIR_ATTENTION ||
           op == OpType::SPATIAL_MERGE   ||
           op == OpType::EMBEDDING       ||
           op == OpType::PLE_LAYER       ||
           op == OpType::GATED_DELTANET  ||
           op == OpType::QSA_ATTENTION;
}

} // namespace

namespace {

void build_fused_exec_plan(CompiledIR&               compiled,
                           const TensorShapeMap&     weight_shapes,
                           const TargetCapabilities& caps) {
    compiled.exec_plan.clear();
    const auto& ops = compiled.ir.ops;
    const int   n   = static_cast<int>(ops.size());
    const int   slice_op = compiled.prefill_last_token_slice_op;

    auto crosses_slice = [&](int begin, int end) {
        return slice_op > begin && slice_op < end;
    };

    auto lookup_weight_dtype = [&](const std::string& w) -> DType {
        if (w.empty()) return DType::UNKNOWN;
        auto it = weight_shapes.find(w);
        return (it != weight_shapes.end()) ? it->second.dtype : DType::UNKNOWN;
    };

    int i = 0;
    while (i < n) {
        // 1. FusedQKV: 同层连续 3 个共享输入 in0 的 LINEAR，且满足量化同构/混合融合策略
        if (caps.fuse_qkv && i + 2 < n && !crosses_slice(i, i + 3)) {
            const auto& a = ops[static_cast<size_t>(i)];
            const auto& b = ops[static_cast<size_t>(i + 1)];
            const auto& c = ops[static_cast<size_t>(i + 2)];
            if (a.op == OpType::LINEAR && b.op == OpType::LINEAR && c.op == OpType::LINEAR &&
                a.layer_idx == b.layer_idx && b.layer_idx == c.layer_idx &&
                !a.in0.empty() && a.in0 == b.in0 && b.in0 == c.in0 &&
                a.out != a.in0 && b.out != a.in0 && c.out != a.in0 &&
                a.out != b.out && a.out != c.out && b.out != c.out) {
                const DType da = lookup_weight_dtype(a.weight);
                const DType db = lookup_weight_dtype(b.weight);
                const DType dc = lookup_weight_dtype(c.weight);
                if (caps.can_fuse_quant(da, db) && caps.can_fuse_quant(da, dc) &&
                    caps.can_fuse_quant(db, dc)) {
                    const DType fused_dt = (da == db && da == dc) ? da : DType::UNKNOWN;
                    compiled.exec_plan.push_back({FusedStepKind::FusedQKV, i, i + 3, fused_dt});
                    i += 3;
                    continue;
                }
            }
        }

        // 2. FusedGateUpSwiGLU: LINEAR(gate) + LINEAR(up) + SWIGLU(gate, up)，校验量化兼容
        if (caps.fuse_gate_up_swiglu && i + 2 < n && !crosses_slice(i, i + 3)) {
            const auto& g = ops[static_cast<size_t>(i)];
            const auto& u = ops[static_cast<size_t>(i + 1)];
            const auto& s = ops[static_cast<size_t>(i + 2)];
            if (g.op == OpType::LINEAR && u.op == OpType::LINEAR && s.op == OpType::SWIGLU &&
                g.layer_idx == u.layer_idx && u.layer_idx == s.layer_idx &&
                !g.in0.empty() && g.in0 == u.in0 &&
                g.out != g.in0 && u.out != g.in0 && g.out != u.out &&
                s.in0 == g.out && s.in1 == u.out) {
                const DType dg = lookup_weight_dtype(g.weight);
                const DType du = lookup_weight_dtype(u.weight);
                if (caps.can_fuse_quant(dg, du)) {
                    const DType fused_dt = (dg == du) ? dg : DType::UNKNOWN;
                    compiled.exec_plan.push_back({FusedStepKind::FusedGateUpSwiGLU, i, i + 3, fused_dt});
                    i += 3;
                    continue;
                }
            }
        }

        // 2b. FusedGateUpGeGLU: LINEAR(gate) + LINEAR(up) + GEGLU(gate, up)，校验量化兼容
        if (caps.fuse_gate_up_geglu && i + 2 < n && !crosses_slice(i, i + 3)) {
            const auto& g = ops[static_cast<size_t>(i)];
            const auto& u = ops[static_cast<size_t>(i + 1)];
            const auto& s = ops[static_cast<size_t>(i + 2)];
            if (g.op == OpType::LINEAR && u.op == OpType::LINEAR && s.op == OpType::GEGLU &&
                g.layer_idx == u.layer_idx && u.layer_idx == s.layer_idx &&
                !g.in0.empty() && g.in0 == u.in0 &&
                g.out != g.in0 && u.out != g.in0 && g.out != u.out &&
                s.in0 == g.out && s.in1 == u.out) {
                const DType dg = lookup_weight_dtype(g.weight);
                const DType du = lookup_weight_dtype(u.weight);
                if (caps.can_fuse_quant(dg, du)) {
                    const DType fused_dt = (dg == du) ? dg : DType::UNKNOWN;
                    compiled.exec_plan.push_back({FusedStepKind::FusedGateUpGeGLU, i, i + 3, fused_dt});
                    i += 3;
                    continue;
                }
            }
        }

        // 3. FusedRopeCache: ROPE_NEOX + CACHE_APPEND（确保 r.out 未被后续算子再次读取）
        if (caps.fuse_rope_cache && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& r = ops[static_cast<size_t>(i)];
            const auto& c = ops[static_cast<size_t>(i + 1)];
            if (r.op == OpType::ROPE_NEOX && c.op == OpType::CACHE_APPEND &&
                r.layer_idx == c.layer_idx && r.out == c.in0) {
                bool r_out_used_later = false;
                for (int j = i + 2; j < n; ++j) {
                    const auto& later = ops[static_cast<size_t>(j)];
                    if (later.in0 == r.out || later.in1 == r.out || later.in2 == r.out) {
                        r_out_used_later = true;
                        break;
                    }
                    if (later.out == r.out || later.out2 == r.out) break;
                }
                if (!r_out_used_later) {
                    compiled.exec_plan.push_back({FusedStepKind::FusedRopeCache, i, i + 2, DType::UNKNOWN});
                    i += 2;
                    continue;
                }
            }
        }

        // 4. FusedResidualNorm: RESIDUAL_ADD(x, branch) + RMS_NORM(x)
        if (caps.fuse_residual_norm && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& r  = ops[static_cast<size_t>(i)];
            const auto& rn = ops[static_cast<size_t>(i + 1)];
            if (r.op == OpType::RESIDUAL_ADD && rn.op == OpType::RMS_NORM &&
                !rn.weight.empty() && r.out == rn.in0 && rn.out != r.out) {
                const DType drn = lookup_weight_dtype(rn.weight);
                compiled.exec_plan.push_back({FusedStepKind::FusedResidualNorm, i, i + 2, drn});
                i += 2;
                continue;
            }
        }

        const DType dw = lookup_weight_dtype(ops[static_cast<size_t>(i)].weight);
        compiled.exec_plan.push_back({FusedStepKind::SingleOp, i, i + 1, dw});
        i += 1;
    }
}

} // namespace

bool compile_ir(const ModelIR&        ir,
                const ModelConfig&    cfg,
                const TensorShapeMap& weight_shapes,
                CompiledIR&           out_compiled,
                std::string*          out_error) {
    TargetCapabilities default_caps;
    return compile_ir(ir, cfg, weight_shapes, default_caps, out_compiled, out_error);
}

bool compile_ir(const ModelIR&            ir,
                const ModelConfig&        cfg,
                const TensorShapeMap&     weight_shapes,
                const TargetCapabilities& caps,
                CompiledIR&               out_compiled,
                std::string*              out_error) {
    CompiledIR result;
    result.ir          = ir;
    result.target_caps = caps;

    auto fail = [&](const std::string& msg) {
        if (out_error) *out_error = msg;
        return false;
    };

    if (result.ir.ops.empty()) {
        return fail("ModelIR has no ops");
    }

    // 0a. 通用 IR 调度优化：同层同源无依赖 LINEAR 提升（Hoisting）
    //     将共享同一输入槽位且彼此无数据依赖的独立 LINEAR（如被 rmsnorm/rope 隔开的 Q/K/V）
    //     安全聚拢到相邻位置，使后续 FusedQKV 与激活量化复用在任意架构拓扑下自动生效。
    {
        auto& ops = result.ir.ops;
        auto reads_slot = [](const OpNode& op, const std::string& s) {
            return !s.empty() && (op.in0 == s || op.in1 == s || op.in2 == s);
        };
        auto writes_slot = [](const OpNode& op, const std::string& s) {
            if (s.empty()) return false;
            if (op.out == s || op.out2 == s) return true;
            for (const auto& eo : op.extra_outs) {
                if (eo == s) return true;
            }
            return false;
        };
        const size_t n_ops = ops.size();
        for (size_t i = 0; i < n_ops; ++i) {
            if (ops[i].op != OpType::LINEAR || ops[i].in0.empty() || ops[i].out == ops[i].in0) {
                continue;
            }
            const std::string base_in = ops[i].in0;
            const int         layer   = ops[i].layer_idx;
            size_t insert_pos = i + 1;
            int    grouped    = 1;
            for (size_t j = i + 1; j < n_ops && grouped < 3; ++j) {
                if (ops[j].layer_idx != layer) break;
                if (writes_slot(ops[j], base_in)) break;
                if (ops[j].op == OpType::GQA_ATTENTION || ops[j].op == OpType::CASCADE_GQA_ATTENTION ||
                    ops[j].op == OpType::BIDIR_ATTENTION) {
                    break;
                }
                if (ops[j].op == OpType::LINEAR && ops[j].in0 == base_in && ops[j].out != base_in) {
                    // 校验 ops[j].out 在 [insert_pos, j) 区间内既不被读取也不被写入，确保提升等价
                    bool safe = true;
                    for (size_t k = insert_pos; k < j; ++k) {
                        if (reads_slot(ops[k], ops[j].out) || writes_slot(ops[k], ops[j].out)) {
                            safe = false;
                            break;
                        }
                    }
                    if (safe) {
                        if (j > insert_pos) {
                            OpNode hoisted = std::move(ops[j]);
                            for (size_t k = j; k > insert_pos; --k) {
                                ops[k] = std::move(ops[k - 1]);
                            }
                            ops[insert_pos] = std::move(hoisted);
                        }
                        ++insert_pos;
                        ++grouped;
                    }
                }
            }
        }
    }

    // 0. 目标能力校验与自动降级（在编译期拦截不支持算子，避免运行期才命中 stub）
    for (auto& node : result.ir.ops) {
        if (!caps.supports_op(node.op)) {
            if (node.op == OpType::CASCADE_GQA_ATTENTION && caps.supports_op(OpType::GQA_ATTENTION)) {
                node.op = OpType::GQA_ATTENTION;
                node.cache_refs.clear();
                continue;
            }
            return fail("Target backend '" + caps.target_name + "' does not support op '" +
                        std::string(op_type_name(node.op)) + "'");
        }
    }

    const int   cfg_n_ctx     = cfg.get_int("n_ctx", 512);
    const int   cfg_n_embd    = cfg.get_int("n_embd", 0);
    const int   cfg_n_head    = cfg.get_int("n_head", 0);
    const int   cfg_n_head_kv = cfg.get_int("n_head_kv", 0);
    const int   cfg_head_dim  = cfg.get_int("head_dim", 0);
    const int   cfg_n_vocab   = cfg.get_any_or<int>({"n_vocab", "n_cls"}, 0);
    const float cfg_rope_base = cfg.get_float("rope_base", 1000000.0f);
    const float cfg_rms_eps   = cfg.get_float("rms_eps", 1e-6f);
    const int   cfg_hc_count  = std::max(1, cfg.get_int("hc_count", 1));

    // 1. 登记所有 cached_var 声明，解析缓存长度（max_len == 0 时自动取 cfg["n_ctx"]）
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
        spec.length    = (decl.max_len > 0) ? decl.max_len : cfg_n_ctx;
        spec.n_layers  = 1;
        spec.per_layer = false;
        if (spec.length <= 0) {
            return fail("Resolved cache length <= 0 for cached_var '" + decl.name + "'");
        }
        result.cache_index[decl.name] = result.caches.size();
        result.caches.push_back(std::move(spec));
    }

    // 2. 沿 IR 算子流执行精确 Per-Op 静态形状推导与合法性校验
    // cur_dims 记录当前执行点每个槽位的实时维度；slot_feature_dims 永远取 max 用于兼容物理分配
    std::unordered_map<std::string, int>    cur_dims;
    std::unordered_map<std::string, size_t> slot_to_cache;
    auto& max_slot_dims = result.slot_feature_dims;
    auto set_slot_dim = [&](const std::string& name, int dim) {
        if (name.empty() || dim <= 0) return;
        cur_dims[name] = dim;
        auto it = max_slot_dims.find(name);
        if (it == max_slot_dims.end() || dim > it->second) {
            max_slot_dims[name] = dim;
        }
    };
    auto get_cur_dim = [&](const std::string& name) -> int {
        auto it = cur_dims.find(name);
        return (it != cur_dims.end()) ? it->second : 0;
    };

    int cfg_input_dim = cfg.get_any_or<int>({"input_dim", "in_dim"}, 0);
    if (cfg_input_dim <= 0) {
        for (const auto& node : result.ir.ops) {
            if (node.in0 == "inputs" && node.op == OpType::LINEAR && !node.weight.empty()) {
                cfg_input_dim = lookup_weight_in_dim(weight_shapes, node.weight);
                if (cfg_input_dim > 0) break;
            }
        }
    }
    if (cfg_input_dim > 0) {
        set_slot_dim("inputs", cfg_input_dim);
    }

    const int default_hd = (cfg_head_dim > 0) ? cfg_head_dim : (cfg_n_embd / std::max(1, cfg_n_head));
    result.op_shapes.resize(result.ir.ops.size());

    bool uses_tokens = false;
    int  last_cross_token_op = -1;

    for (size_t idx = 0; idx < result.ir.ops.size(); ++idx) {
        const OpNode& node = result.ir.ops[idx];
        OpShapeInfo&  sh   = result.op_shapes[idx];
        sh.in0_dim   = get_cur_dim(node.in0);
        sh.in1_dim   = get_cur_dim(node.in1);
        sh.in2_dim   = get_cur_dim(node.in2);
        sh.n_head    = (node.attr.n_head > 0) ? node.attr.n_head : cfg_n_head;
        sh.n_head_kv = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : cfg_n_head_kv;
        sh.head_dim  = node.attr.head_dim;
        sh.rope_base = (node.attr.rope_base > 0.0f) ? node.attr.rope_base : cfg_rope_base;
        sh.eps       = (node.attr.eps > 0.0f) ? node.attr.eps : cfg_rms_eps;
        sh.softcap   = node.attr.softcap;
        sh.scale     = node.attr.scale;

        if (node.in0 == "tokens") uses_tokens = true;
        if (is_cross_token_or_stateful_op(node.op)) {
            last_cross_token_op = static_cast<int>(idx);
        }

        switch (node.op) {
            case OpType::EMBEDDING: {
                int dim = lookup_weight_in_dim(weight_shapes, node.weight);
                if (dim <= 0) dim = cfg_n_embd;
                if (dim <= 0) return fail("Cannot infer embedding dim for weight: " + node.weight);
                set_slot_dim(node.out, dim);
                sh.out_dim = dim;
                break;
            }
            case OpType::LINEAR: {
                int w_in = lookup_weight_in_dim(weight_shapes, node.weight);
                if (w_in > 0 && sh.in0_dim > 0 && sh.in0_dim != w_in) {
                    return fail("Op LINEAR #" + std::to_string(idx) + " (" + node.weight +
                                ") input dim mismatch: slot '" + node.in0 + "'=" +
                                std::to_string(sh.in0_dim) + " vs weight in_dim=" + std::to_string(w_in));
                }
                if (w_in > 0 && sh.in0_dim <= 0 && !node.in0.empty()) {
                    set_slot_dim(node.in0, w_in);
                    sh.in0_dim = w_in;
                }
                int out_dim = lookup_weight_out_dim(weight_shapes, node.weight);
                if (out_dim <= 0 && node.out == "logits") out_dim = cfg_n_vocab;
                if (out_dim <= 0) return fail("Cannot infer linear out_dim for weight: " + node.weight);
                set_slot_dim(node.out, out_dim);
                sh.out_dim = out_dim;
                break;
            }
            case OpType::ROPE_NEOX: {
                const int d = sh.in0_dim;
                int hd = node.attr.head_dim;
                int nh = 0;
                if (hd > 0 && d > 0) {
                    nh = d / hd;
                } else if (d > 0) {
                    if (node.attr.n_head > 0 && (d % node.attr.n_head) == 0) {
                        nh = node.attr.n_head;
                        hd = d / nh;
                    } else if (sh.n_head > 0 && (d % sh.n_head) == 0 && (d / sh.n_head) >= 32 &&
                               (d != sh.n_head_kv * default_hd || sh.n_head == sh.n_head_kv)) {
                        nh = sh.n_head;
                        hd = d / nh;
                    } else if (sh.n_head_kv > 0 && (d % sh.n_head_kv) == 0) {
                        nh = sh.n_head_kv;
                        hd = d / nh;
                    } else if (default_hd > 0 && (d % default_hd) == 0) {
                        hd = default_hd;
                        nh = d / hd;
                    }
                }
                if (d > 0 && (hd <= 0 || (hd & 1) != 0 || (d % hd) != 0)) {
                    return fail("Op ROPE_NEOX #" + std::to_string(idx) + " invalid head_dim=" +
                                std::to_string(hd) + " for in0_dim=" + std::to_string(d));
                }
                sh.head_dim = hd;
                sh.n_head   = nh;
                set_slot_dim(node.out, d);
                sh.out_dim  = d;
                break;
            }
            case OpType::GQA_ATTENTION:
            case OpType::CASCADE_GQA_ATTENTION: {
                int hd = node.attr.head_dim;
                int ring_len = 0;
                if (auto cit = slot_to_cache.find(node.in1); cit != slot_to_cache.end()) {
                    const auto& kspec = result.caches[cit->second];
                    if (hd <= 0 && sh.n_head_kv > 0 && kspec.feature_dim > 0) {
                        hd = kspec.feature_dim / sh.n_head_kv;
                    }
                    if (kspec.mode == CacheMode::Ring) {
                        ring_len = kspec.length;
                    }
                }
                if (hd <= 0 && sh.n_head > 0 && sh.in0_dim > 0) {
                    hd = sh.in0_dim / sh.n_head;
                }
                if (hd <= 0) hd = default_hd;
                if (sh.in0_dim > 0 && sh.n_head > 0 && sh.in0_dim != sh.n_head * hd) {
                    return fail("Op GQA_ATTENTION #" + std::to_string(idx) + " q_dim=" +
                                std::to_string(sh.in0_dim) + " != n_head(" + std::to_string(sh.n_head) +
                                ") * head_dim(" + std::to_string(hd) + ")");
                }
                sh.head_dim = hd;
                sh.ring_len = (node.attr.ring_len > 0) ? node.attr.ring_len : ring_len;
                sh.scale    = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(std::max(1, hd))));
                set_slot_dim(node.out, sh.in0_dim);
                sh.out_dim  = sh.in0_dim;
                break;
            }
            case OpType::BIDIR_ATTENTION: {
                const int d = sh.in0_dim;
                const int nh = std::max(1, sh.n_head);
                const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : (d / nh);
                sh.head_dim = hd;
                sh.scale    = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(std::max(1, hd))));
                set_slot_dim(node.out, d);
                sh.out_dim  = d;
                break;
            }
            case OpType::EW_MUL:
            case OpType::EW_ADD: {
                if (sh.in0_dim > 0 && sh.in1_dim > 0 && sh.in0_dim != sh.in1_dim) {
                    return fail("Op " + std::string(op_type_name(node.op)) + " #" + std::to_string(idx) +
                                " dim mismatch: " + std::to_string(sh.in0_dim) + " vs " + std::to_string(sh.in1_dim));
                }
                set_slot_dim(node.out, sh.in0_dim);
                sh.out_dim = sh.in0_dim;
                break;
            }
            case OpType::SLICE: {
                const int off = node.attr.slice_offset;
                const int len = node.attr.slice_len;
                if (off < 0 || len <= 0 || (sh.in0_dim > 0 && off + len > sh.in0_dim)) {
                    return fail("Op SLICE #" + std::to_string(idx) + " out of bounds: off=" +
                                std::to_string(off) + " len=" + std::to_string(len) +
                                " in0_dim=" + std::to_string(sh.in0_dim));
                }
                set_slot_dim(node.out, len);
                sh.out_dim = len;
                break;
            }
            case OpType::RMS_NORM:
            case OpType::LAYER_NORM:
            case OpType::RELU:
            case OpType::GELU:
            case OpType::SILU:
            case OpType::SWIGLU:
            case OpType::GEGLU:
            case OpType::SCALE:
            case OpType::LOGIT_SOFTCAP:
            case OpType::RESIDUAL_ADD:
            case OpType::HC_INJECT:
            case OpType::SPARSE_MOE: {
                if (sh.in0_dim > 0) {
                    set_slot_dim(node.out, sh.in0_dim);
                    sh.out_dim = sh.in0_dim;
                }
                break;
            }
            case OpType::SLICE_QKV: {
                if (sh.in0_dim > 0) {
                    if (sh.in0_dim % 3 != 0) {
                        return fail("Op SLICE_QKV #" + std::to_string(idx) + " in0_dim not divisible by 3");
                    }
                    const int d = sh.in0_dim / 3;
                    set_slot_dim(node.out, d);
                    sh.out_dim = d;
                    if (!node.extra_outs.empty()) {
                        for (const auto& eo : node.extra_outs) {
                            set_slot_dim(eo, d);
                            sh.extra_out_dims.push_back(d);
                        }
                    } else {
                        if (!node.out2.empty()) set_slot_dim(node.out2, d);
                        if (!node.bias.empty()) set_slot_dim(node.bias, d);
                    }
                }
                break;
            }
            case OpType::SPATIAL_MERGE: {
                if (sh.in0_dim > 0) {
                    set_slot_dim(node.out, sh.in0_dim * 4);
                    sh.out_dim = sh.in0_dim * 4;
                }
                break;
            }
            case OpType::HC_EXPAND: {
                int d = (sh.in0_dim > 0) ? sh.in0_dim : cfg_n_embd;
                set_slot_dim(node.out, d * cfg_hc_count);
                sh.out_dim = d * cfg_hc_count;
                break;
            }
            case OpType::HC_PRE_MIX: {
                set_slot_dim(node.out, cfg_n_embd);
                sh.out_dim = cfg_n_embd;
                if (!node.out2.empty()) {
                    set_slot_dim(node.out2, cfg_hc_count);
                    sh.extra_out_dims.push_back(cfg_hc_count);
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
                    if (!bind_cache(node.cache_refs[1], CacheMode::Ring, cfg_n_embd * cfg_hc_count)) return false;
                }
                set_slot_dim(node.out, cfg_n_embd * cfg_hc_count);
                sh.out_dim = cfg_n_embd * cfg_hc_count;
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
                const int lin_hk    = cfg.get_int("linear_num_key_heads", 0);
                const int lin_dk    = cfg.get_int("linear_key_head_dim", 0);
                const int lin_hv    = cfg.get_int("linear_num_value_heads", 0);
                const int lin_dv    = cfg.get_int("linear_value_head_dim", 0);
                const int key_dim   = lin_hk * lin_dk;
                const int value_dim = lin_hv * lin_dv;
                const int conv_dim  = key_dim * 2 + value_dim;
                const int state_dim = lin_hv * lin_dv * lin_dk;
                if (node.cache_refs.size() >= 2) {
                    if (!bind_cache(node.cache_refs[0], CacheMode::Ring, conv_dim)) return false;
                    if (!bind_cache(node.cache_refs[1], CacheMode::Set,  state_dim)) return false;
                }
                set_slot_dim(node.out, cfg_n_embd);
                sh.out_dim = cfg_n_embd;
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
                const int hdim   = cfg_head_dim > 0 ? cfg_head_dim : (cfg_n_embd / std::max(1, cfg_n_head));
                const int kv_dim = cfg_n_head_kv * hdim;
                const int idx_d  = cfg.get_int("indexer_kv_heads", 0) * cfg.get_int("indexer_head_dim", 0);
                if (node.cache_refs.size() >= 3) {
                    if (!bind_cache(node.cache_refs[0], CacheMode::Append, kv_dim)) return false;
                    if (!bind_cache(node.cache_refs[1], CacheMode::Append, kv_dim)) return false;
                    if (!bind_cache(node.cache_refs[2], CacheMode::Append, idx_d))  return false;
                }
                set_slot_dim(node.out, cfg_n_embd);
                sh.out_dim = cfg_n_embd;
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

                const int in_d = get_cur_dim(node.in0);
                if (in_d <= 0) {
                    return fail("Cannot infer feature_dim entering cached_var '" + spec.name +
                                "' from slot '" + node.in0 + "'");
                }
                if (spec.feature_dim == 0) {
                    spec.feature_dim = in_d;
                } else if (spec.feature_dim != in_d) {
                    return fail("Inconsistent feature_dim for cached_var '" + spec.name + "': " +
                                std::to_string(spec.feature_dim) + " vs " + std::to_string(in_d));
                }

                if (node.layer_idx >= 0) {
                    spec.per_layer = true;
                    cache_max_layer[cidx] = std::max(cache_max_layer[cidx], node.layer_idx);
                    spec.n_layers = cache_max_layer[cidx] + 1;
                }
                slot_to_cache[node.out] = cidx;
                set_slot_dim(node.out, spec.feature_dim);
                sh.out_dim  = spec.feature_dim;
                sh.ring_len = (m == CacheMode::Ring) ? ((node.attr.ring_len > 0) ? node.attr.ring_len : spec.length) : 0;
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
            for (const auto& eo : op.extra_outs) {
                if (!eo.empty()) live.erase(eo);
            }
            if (!op.in0.empty()) live.insert(op.in0);
            if (!op.in1.empty()) live.insert(op.in1);
            if (!op.in2.empty()) live.insert(op.in2);
        }
        live.erase("tokens");
        live.erase("inputs");
        for (const auto& kv : slot_to_cache) {
            live.erase(kv.first);
        }

        if (!live.empty()) {
            result.prefill_last_token_slice_op = slice_op;
            result.slice_live_slots.assign(live.begin(), live.end());
            std::sort(result.slice_live_slots.begin(), result.slice_live_slots.end());
        }
    }

    // 5. 根据目标后端能力生成量化感知融合执行计划（保持原 IR 朴素清晰，由后端按 exec_plan 加速执行）
    build_fused_exec_plan(result, weight_shapes, caps);

    // 6. IR v2 Liveness 区间分析与物理显存池着色（将 SSA 多逻辑槽位自动压缩映射到最小物理缓冲池）
    {
        struct LiveRange {
            std::string name;
            int         start = 1000000000;
            int         end   = -1;
            int         dim   = 0;
            bool        pinned = false;
        };
        std::unordered_map<std::string, LiveRange> ranges;
        auto touch = [&](const std::string& s, int op_i) {
            if (s.empty() || s == "tokens" || s == "inputs") return;
            auto dim_it = result.slot_feature_dims.find(s);
            if (dim_it == result.slot_feature_dims.end() || dim_it->second <= 0) return;
            auto& r = ranges[s];
            r.name  = s;
            r.dim   = dim_it->second;
            r.start = std::min(r.start, op_i);
            r.end   = std::max(r.end, op_i);
            if (s == "logits") r.pinned = true;
        };
        for (int i = 0; i < static_cast<int>(result.ir.ops.size()); ++i) {
            const auto& op = result.ir.ops[static_cast<size_t>(i)];
            touch(op.in0, i);
            touch(op.in1, i);
            touch(op.in2, i);
            touch(op.out, i);
            touch(op.out2, i);
            for (const auto& eo : op.extra_outs) touch(eo, i);
        }
        if (result.prefill_last_token_slice_op >= 0) {
            for (const auto& ls : result.slice_live_slots) {
                touch(ls, result.prefill_last_token_slice_op);
            }
        }
        std::vector<LiveRange> sorted;
        sorted.reserve(ranges.size());
        for (auto& kv : ranges) sorted.push_back(std::move(kv.second));
        std::sort(sorted.begin(), sorted.end(), [](const LiveRange& a, const LiveRange& b) {
            if (a.start != b.start) return a.start < b.start;
            return a.name < b.name;
        });

        std::vector<int> buf_last_end;
        std::vector<bool> buf_pinned;
        for (const auto& r : sorted) {
            int chosen = -1;
            if (!r.pinned) {
                // 优先复用已释放且维度最接近的物理槽，避免小槽被大槽无谓撑大
                int best_diff = 1000000000;
                for (int b = 0; b < static_cast<int>(buf_last_end.size()); ++b) {
                    if (!buf_pinned[static_cast<size_t>(b)] && buf_last_end[static_cast<size_t>(b)] < r.start) {
                        int diff = std::abs(result.phys_buf_dims[static_cast<size_t>(b)] - r.dim);
                        if (diff < best_diff) {
                            best_diff = diff;
                            chosen = b;
                        }
                    }
                }
            }
            if (chosen < 0) {
                chosen = static_cast<int>(result.phys_buf_dims.size());
                result.phys_buf_dims.push_back(r.dim);
                buf_last_end.push_back(r.end);
                buf_pinned.push_back(r.pinned);
            } else {
                result.phys_buf_dims[static_cast<size_t>(chosen)] =
                    std::max(result.phys_buf_dims[static_cast<size_t>(chosen)], r.dim);
                buf_last_end[static_cast<size_t>(chosen)] = r.end;
            }
            result.slot_to_phys_buf[r.name] = chosen;
        }
        size_t total_elems = 0;
        for (int d : result.phys_buf_dims) total_elems += static_cast<size_t>(d);
        result.total_phys_buf_elems_per_tok = total_elems;
    }

    out_compiled = std::move(result);
    return true;
}

} // namespace llmoo
