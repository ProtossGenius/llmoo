#include "llmoo/ir/dp_compiler.hpp"

#include "llmoo/core/roofline.hpp"
#include "llmoo/io/model_io.hpp"
#include "llmoo/ir/hw_prober.hpp"
#include "llmoo/ir/kernel_tuner.hpp"
#include "llmoo/ir/registry.hpp"
#include "llmoo/oom/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace llmoo {

namespace {

std::string fnv1a_128_dp(const std::string& data) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9E3779B97F4A7C15ULL;
    for (unsigned char c : data) {
        h1 ^= static_cast<uint64_t>(c);
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(c) + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2);
        h2 *= 1099511628211ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    return oss.str();
}

std::string fmt_mem(size_t b) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (b >= (1ULL << 30)) {
        oss << (static_cast<double>(b) / static_cast<double>(1ULL << 30)) << " GiB";
    } else if (b >= (1ULL << 20)) {
        oss << (static_cast<double>(b) / static_cast<double>(1ULL << 20)) << " MiB";
    } else if (b >= (1ULL << 10)) {
        oss << (static_cast<double>(b) / static_cast<double>(1ULL << 10)) << " KiB";
    } else {
        oss << b << " B";
    }
    return oss.str();
}

bool starts_with_pfx(const std::string& s, const std::string& pfx) {
    return !pfx.empty() && s.size() >= pfx.size() && s.compare(0, pfx.size(), pfx) == 0;
}

std::string canonical_weight_name(const std::string& raw, const TensorShapeMap& shapes) {
    if (raw.empty()) return {};
    if (shapes.count(raw)) return raw;
    if (raw == "output.weight" && shapes.count("token_embd.weight")) {
        return "token_embd.weight";
    }
    return raw;
}

const TensorShape* lookup_shape(const TensorShapeMap& shapes, const std::string& raw) {
    const std::string c = canonical_weight_name(raw, shapes);
    if (c.empty()) return nullptr;
    auto it = shapes.find(c);
    return (it != shapes.end()) ? &it->second : nullptr;
}

void collect_op_weights(const OpNode&               node,
                        const TensorShapeMap&       shapes,
                        std::vector<std::string>&   out_weights) {
    out_weights.clear();
    if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
        return;
    }
    if (node.op == OpType::HC_PRE_MIX || node.op == OpType::PLE_LAYER ||
        node.op == OpType::GATED_DELTANET || node.op == OpType::QSA_ATTENTION ||
        node.op == OpType::SPARSE_MOE) {
        if (!node.weight.empty()) {
            const std::string pfx = node.weight + ".";
            for (const auto& [wname, _] : shapes) {
                if (starts_with_pfx(wname, pfx)) {
                    out_weights.push_back(wname);
                }
            }
        }
        return;
    }
    if (node.op == OpType::MOE_DISPATCH) {
        if (!node.weight.empty()) {
            if (shapes.count(node.weight)) {
                out_weights.push_back(node.weight);
            } else {
                const std::string pfx = node.weight + ".";
                for (const auto& [wname, _] : shapes) {
                    if (starts_with_pfx(wname, pfx)) out_weights.push_back(wname);
                }
            }
        }
        for (const auto& cr : node.cache_refs) {
            const std::string c = canonical_weight_name(cr, shapes);
            if (!c.empty() && shapes.count(c)) out_weights.push_back(c);
        }
        return;
    }

    if (!node.weight.empty()) {
        const std::string c = canonical_weight_name(node.weight, shapes);
        if (!c.empty() && (shapes.empty() || shapes.count(c))) {
            out_weights.push_back(c);
        }
    }
    if (!node.bias.empty()) {
        const std::string b = canonical_weight_name(node.bias, shapes);
        if (!b.empty() && (shapes.empty() || shapes.count(b))) {
            out_weights.push_back(b);
        }
    }
    if (!node.aux_weight.empty()) {
        const std::string a1 = canonical_weight_name(node.aux_weight, shapes);
        if (!a1.empty() && (shapes.empty() || shapes.count(a1))) {
            out_weights.push_back(a1);
        }
    }
    if (!node.aux_weight2.empty()) {
        const std::string a2 = canonical_weight_name(node.aux_weight2, shapes);
        if (!a2.empty() && (shapes.empty() || shapes.count(a2))) {
            out_weights.push_back(a2);
        }
    }
}

void collect_op_caches(const OpNode& node, std::vector<std::string>& out_caches) {
    out_caches.clear();
    if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
        if (!node.weight.empty()) out_caches.push_back(node.weight);
        return;
    }
    if (node.op == OpType::PLE_LAYER || node.op == OpType::GATED_DELTANET ||
        node.op == OpType::QSA_ATTENTION || node.op == OpType::CASCADE_GQA_ATTENTION) {
        for (const auto& c : node.cache_refs) {
            if (!c.empty()) out_caches.push_back(c);
        }
    }
}

// Recover true logical transformer block layer index for every op (even after compile_ir compacts CACHE_* layer_idx)
std::vector<int> infer_logical_op_layers(const std::vector<OpNode>& ops) {
    const int n = static_cast<int>(ops.size());
    std::vector<int> layers(static_cast<size_t>(n), -1);
    int cur_layer = -1;
    for (int i = 0; i < n; ++i) {
        const auto& op = ops[static_cast<size_t>(i)];
        const bool is_cache_op = (op.op == OpType::CACHE_APPEND ||
                                  op.op == OpType::CACHE_RING ||
                                  op.op == OpType::CACHE_SET);
        if (!is_cache_op && op.layer_idx >= 0) {
            cur_layer = op.layer_idx;
            layers[static_cast<size_t>(i)] = cur_layer;
        } else if (is_cache_op && op.layer_idx >= 0) {
            // Inherit enclosing block's logical layer index if inside a block
            layers[static_cast<size_t>(i)] = (cur_layer >= 0) ? cur_layer : op.layer_idx;
        } else {
            layers[static_cast<size_t>(i)] = -1;
            if (cur_layer >= 0) {
                // Check if any later non-cache op still belongs to cur_layer
                bool more_in_layer = false;
                for (int j = i + 1; j < n; ++j) {
                    const auto& nj = ops[static_cast<size_t>(j)];
                    const bool jc = (nj.op == OpType::CACHE_APPEND || nj.op == OpType::CACHE_RING || nj.op == OpType::CACHE_SET);
                    if (!jc && nj.layer_idx >= 0) {
                        more_in_layer = (nj.layer_idx == cur_layer);
                        break;
                    }
                }
                if (!more_in_layer) cur_layer = -1;
            }
        }
    }
    return layers;
}

bool op_reads_slot(const OpNode& op, const std::string& s) {
    return !s.empty() && (op.in0 == s || op.in1 == s || op.in2 == s);
}

bool op_writes_slot(const OpNode& op, const std::string& s) {
    if (s.empty()) return false;
    if (op.out == s || op.out2 == s) return true;
    for (const auto& eo : op.extra_outs) {
        if (eo == s) return true;
    }
    return false;
}

bool is_slot_read_after(const std::vector<OpNode>& ops, int after_idx, const std::string& slot) {
    if (slot.empty()) return false;
    if (slot == "logits") return true;
    const int n = static_cast<int>(ops.size());
    for (int j = after_idx + 1; j < n; ++j) {
        const auto& op = ops[static_cast<size_t>(j)];
        if (op_reads_slot(op, slot)) return true;
        if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT && op_writes_slot(op, slot)) {
            return false;
        }
    }
    return false;
}

// Re-run Post-Fusion Liveness Interval Coloring on a custom DP-selected exec_plan
void recompute_phys_bufs_for_exec_plan(CompiledIR& compiled) {
    struct LiveRange {
        std::string name;
        int         start  = 1000000000;
        int         end    = -1;
        int         dim    = 0;
        bool        pinned = false;
    };

    const auto& ops  = compiled.ir.ops;
    const auto& plan = compiled.exec_plan;
    std::unordered_map<std::string, LiveRange> ranges;

    auto touch = [&](const std::string& s, int step_i) {
        if (s.empty() || s == "tokens" || s == "inputs") return;
        auto dim_it = compiled.slot_feature_dims.find(s);
        if (dim_it == compiled.slot_feature_dims.end() || dim_it->second <= 0) return;
        auto& r = ranges[s];
        r.name  = s;
        r.dim   = dim_it->second;
        r.start = std::min(r.start, step_i);
        r.end   = std::max(r.end, step_i);
        if (s == "logits") r.pinned = true;
    };

    struct CoalesceHint {
        std::string src;
        std::string dst;
        int         step_i = -1;
    };
    std::vector<CoalesceHint> coalesce_hints;

    int slice_step = -1;
    for (int si = 0; si < static_cast<int>(plan.size()); ++si) {
        const auto& step = plan[static_cast<size_t>(si)];
        if (compiled.prefill_last_token_slice_op >= 0 &&
            step.op_begin <= compiled.prefill_last_token_slice_op &&
            compiled.prefill_last_token_slice_op < step.op_end) {
            slice_step = si;
        }

        switch (step.kind) {
            case FusedStepKind::FusedGateUpSwiGLU:
            case FusedStepKind::FusedGateUpGeGLU: {
                const auto& a = ops[static_cast<size_t>(step.op_begin)];
                const auto& s = ops[static_cast<size_t>(step.op_begin + 2)];
                touch(a.in0, si);
                touch(s.out, si);
                break;
            }
            case FusedStepKind::FusedRopeCache: {
                const auto& r = ops[static_cast<size_t>(step.op_begin)];
                const auto& c = ops[static_cast<size_t>(step.op_begin + 1)];
                touch(r.in0, si);
                touch(c.out, si);
                break;
            }
            case FusedStepKind::FusedResidualNorm: {
                const auto& r  = ops[static_cast<size_t>(step.op_begin)];
                const auto& rn = ops[static_cast<size_t>(step.op_begin + 1)];
                touch(r.in0, si);
                touch(r.in1, si);
                touch(r.out, si);
                touch(rn.out, si);
                if (r.op == OpType::EW_ADD && r.out != r.in0 && !r.in0.empty() && !r.out.empty()) {
                    coalesce_hints.push_back({r.in0, r.out, si});
                }
                break;
            }
            case FusedStepKind::FusedLinearResidual: {
                const auto& lin = ops[static_cast<size_t>(step.op_begin)];
                const auto& add = ops[static_cast<size_t>(step.op_begin + 1)];
                touch(lin.in0, si);
                if (add.in0 != lin.out) touch(add.in0, si);
                if (add.in1 != lin.out) touch(add.in1, si);
                touch(add.out, si);
                const std::string& other = (add.in0 == lin.out) ? add.in1 : add.in0;
                if (add.op == OpType::EW_ADD && add.out != other && !other.empty() && !add.out.empty()) {
                    coalesce_hints.push_back({other, add.out, si});
                }
                break;
            }
            case FusedStepKind::FusedElemChain: {
                const auto& first = ops[static_cast<size_t>(step.op_begin)];
                const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
                touch(first.in0, si);
                touch(last.out, si);
                break;
            }
            case FusedStepKind::FusedMoeRouterTopK: {
                const auto& first = ops[static_cast<size_t>(step.op_begin)];
                const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
                touch(first.in0, si);
                touch(last.out, si);
                touch(last.out2, si);
                for (const auto& eo : last.extra_outs) touch(eo, si);
                break;
            }
            case FusedStepKind::FusedNormAdaLN:
            case FusedStepKind::FusedGateResidual:
            case FusedStepKind::FusedQKV:
            case FusedStepKind::FusedParallelLinear:
            case FusedStepKind::SingleOp: {
                for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                    const auto& op = ops[static_cast<size_t>(oi)];
                    touch(op.in0, si);
                    touch(op.in1, si);
                    touch(op.in2, si);
                    touch(op.out, si);
                    touch(op.out2, si);
                    for (const auto& eo : op.extra_outs) touch(eo, si);
                    if (op.op == OpType::EW_ADD && op.out != op.in0 && !op.in0.empty() && !op.out.empty()) {
                        coalesce_hints.push_back({op.in0, op.out, si});
                    }
                }
                break;
            }
        }
    }

    if (slice_step >= 0) {
        for (const auto& ls : compiled.slice_live_slots) {
            touch(ls, slice_step);
        }
    }

    std::unordered_map<std::string, std::string> coalesce_parent;
    auto find_root = [&](std::string s) {
        while (coalesce_parent.count(s)) s = coalesce_parent[s];
        return s;
    };
    std::unordered_set<std::string> already_extended;
    for (const auto& h : coalesce_hints) {
        auto sit = ranges.find(h.src);
        auto dit = ranges.find(h.dst);
        if (sit == ranges.end() || dit == ranges.end()) continue;
        if (sit->second.pinned || dit->second.pinned) continue;
        if (sit->second.dim != dit->second.dim) continue;
        if (sit->second.end != h.step_i || dit->second.start != h.step_i) continue;
        std::string root = find_root(h.src);
        if (root == h.dst || already_extended.count(h.src)) continue;
        already_extended.insert(h.src);
        coalesce_parent[h.dst] = root;
        ranges[root].end = std::max(ranges[root].end, dit->second.end);
    }

    std::vector<LiveRange> sorted;
    sorted.reserve(ranges.size());
    for (auto& kv : ranges) {
        if (coalesce_parent.count(kv.first)) continue;
        sorted.push_back(kv.second);
    }
    std::sort(sorted.begin(), sorted.end(), [](const LiveRange& a, const LiveRange& b) {
        if (a.start != b.start) return a.start < b.start;
        return a.name < b.name;
    });

    compiled.slot_to_phys_buf.clear();
    compiled.phys_buf_dims.clear();
    std::vector<int>  buf_last_end;
    std::vector<bool> buf_pinned;

    for (const auto& r : sorted) {
        int chosen = -1;
        if (!r.pinned) {
            int best_diff = 1000000000;
            for (int b = 0; b < static_cast<int>(buf_last_end.size()); ++b) {
                if (!buf_pinned[static_cast<size_t>(b)] && buf_last_end[static_cast<size_t>(b)] < r.start) {
                    int diff = std::abs(compiled.phys_buf_dims[static_cast<size_t>(b)] - r.dim);
                    if (diff < best_diff) {
                        best_diff = diff;
                        chosen    = b;
                    }
                }
            }
        }
        if (chosen < 0) {
            chosen = static_cast<int>(compiled.phys_buf_dims.size());
            compiled.phys_buf_dims.push_back(r.dim);
            buf_last_end.push_back(r.end);
            buf_pinned.push_back(r.pinned);
        } else {
            compiled.phys_buf_dims[static_cast<size_t>(chosen)] =
                std::max(compiled.phys_buf_dims[static_cast<size_t>(chosen)], r.dim);
            buf_last_end[static_cast<size_t>(chosen)] = r.end;
        }
        compiled.slot_to_phys_buf[r.name] = chosen;
    }

    for (const auto& kv : coalesce_parent) {
        std::string root = find_root(kv.first);
        auto it = compiled.slot_to_phys_buf.find(root);
        if (it != compiled.slot_to_phys_buf.end()) {
            compiled.slot_to_phys_buf[kv.first] = it->second;
        }
    }

    size_t total_elems = 0;
    for (int d : compiled.phys_buf_dims) total_elems += static_cast<size_t>(d);
    compiled.total_phys_buf_elems_per_tok = total_elems;
}

// ============================================================================
// Level-1 Hyper-Edge Shortest-Path DP Solver (Separate Prefill & Decode)
// ============================================================================
struct DpHyperEdge {
    int           op_begin     = 0;
    int           op_end       = 0;
    FusedStepKind kind         = FusedStepKind::SingleOp;
    DType         weight_dtype = DType::UNKNOWN;
    int           gate_op_idx  = -1;
    int           up_op_idx    = -1;
    std::string   primary_weight;
    std::string   kernel_variant = "default";
    double        cost_us        = 0.0;
    size_t        bytes_read     = 0;
    double        flops          = 0.0;
};

void estimate_single_op_work(const OpNode&         node,
                             const OpShapeInfo&    sh,
                             const TensorShapeMap& weight_shapes,
                             const CompiledIR&     base_compiled,
                             int                   M_eff,
                             int                   ctx_len,
                             DType                 eff_kv_dtype,
                             size_t&               out_weight_bytes,
                             size_t&               out_act_kv_bytes,
                             double&               out_flops,
                             DType&                out_dtype,
                             std::string&          out_primary_weight) {
    out_weight_bytes   = 0;
    out_act_kv_bytes   = 0;
    out_flops          = 0.0;
    out_dtype          = DType::UNKNOWN;
    out_primary_weight.clear();

    const size_t M = static_cast<size_t>(std::max(1, M_eff));

    if (node.op == OpType::EMBEDDING) {
        out_primary_weight = canonical_weight_name(node.weight, weight_shapes);
        if (const auto* w = lookup_shape(weight_shapes, node.weight)) {
            out_dtype = w->dtype;
            const size_t row_b = dtype_nbytes(w->dtype, static_cast<size_t>(std::max<int64_t>(1, w->in_features())));
            out_weight_bytes = M * row_b;
        }
        out_act_kv_bytes = M * static_cast<size_t>(std::max(1, sh.out_dim)) * sizeof(float);
        return;
    }

    if (node.op == OpType::LINEAR) {
        out_primary_weight = canonical_weight_name(node.weight, weight_shapes);
        if (const auto* w = lookup_shape(weight_shapes, node.weight)) {
            out_dtype        = w->dtype;
            out_weight_bytes = w->byte_size();
            out_flops        = 2.0 * static_cast<double>(M) *
                               static_cast<double>(std::max<int64_t>(1, w->in_features())) *
                               static_cast<double>(std::max<int64_t>(1, w->out_features()));
        } else {
            out_dtype = DType::F32;
            const size_t in_d  = static_cast<size_t>(std::max(1, sh.in0_dim));
            const size_t out_d = static_cast<size_t>(std::max(1, sh.out_dim));
            out_weight_bytes   = in_d * out_d * sizeof(float);
            out_flops          = 2.0 * static_cast<double>(M) * static_cast<double>(in_d) * static_cast<double>(out_d);
        }
        if (!node.bias.empty()) {
            if (const auto* b = lookup_shape(weight_shapes, node.bias)) {
                out_weight_bytes += b->byte_size();
            }
        }
        out_act_kv_bytes = M * static_cast<size_t>(std::max(1, sh.in0_dim) + std::max(1, sh.out_dim)) * sizeof(float);
        return;
    }

    if (node.op == OpType::GQA_ATTENTION || node.op == OpType::CASCADE_GQA_ATTENTION ||
        node.op == OpType::BIDIR_ATTENTION || node.op == OpType::CROSS_ATTENTION) {
        const int nh   = std::max(1, sh.n_head);
        const int nkv  = std::max(1, sh.n_head_kv > 0 ? sh.n_head_kv : nh);
        const int hd   = std::max(1, sh.head_dim);
        const int eff_k = (M_eff > 1) ? std::max(M_eff / 2, ctx_len) : std::max(1, ctx_len);
        const int rlen = (sh.ring_len > 0) ? std::min(eff_k, sh.ring_len) : eff_k;
        out_flops        = 4.0 * static_cast<double>(M) * static_cast<double>(nh) *
                           static_cast<double>(hd) * static_cast<double>(std::max(1, rlen));
        const size_t kv_step_b = dtype_nbytes(eff_kv_dtype, static_cast<size_t>(nkv * hd));
        out_act_kv_bytes = 2ULL * static_cast<size_t>(std::max(1, rlen)) * kv_step_b +
                           2ULL * M * static_cast<size_t>(nh * hd) * sizeof(float);
        out_dtype = eff_kv_dtype;
        return;
    }

    if (node.op == OpType::CACHE_APPEND || node.op == OpType::CACHE_RING || node.op == OpType::CACHE_SET) {
        DType cdt = eff_kv_dtype;
        if (const auto* rc = base_compiled.find_cache(node.weight)) {
            if (rc->mode == CacheMode::Set) cdt = rc->dtype;
        }
        out_dtype        = cdt;
        out_act_kv_bytes = M * dtype_nbytes(cdt, static_cast<size_t>(std::max(1, sh.out_dim))) +
                           M * static_cast<size_t>(std::max(1, sh.in0_dim)) * sizeof(float);
        return;
    }

    // Pointwise / Norm / Composite fallback
    std::vector<std::string> ws;
    collect_op_weights(node, weight_shapes, ws);
    if (!ws.empty()) {
        out_primary_weight = ws.front();
        for (const auto& wn : ws) {
            if (const auto* w = lookup_shape(weight_shapes, wn)) {
                if (out_dtype == DType::UNKNOWN) out_dtype = w->dtype;
                out_weight_bytes += w->byte_size();
                if (w->dims.size() >= 2) {
                    out_flops += 2.0 * static_cast<double>(M) * static_cast<double>(w->numel());
                }
            }
        }
    }
    if (out_dtype == DType::UNKNOWN) out_dtype = DType::F32;
    const size_t dim = static_cast<size_t>(std::max({1, sh.in0_dim, sh.out_dim}));
    out_act_kv_bytes = 2ULL * M * dim * sizeof(float);
    if (out_flops == 0.0) {
        out_flops = 4.0 * static_cast<double>(M) * static_cast<double>(dim);
    }
}

inline bool ov_flag_or(const std::optional<bool>& ov, bool def) {
    return ov.has_value() ? *ov : def;
}

CompiledPhasePlan solve_phase_hyperedge_dp(bool                       is_prefill,
                                           const CompiledIR&          base_compiled,
                                           const TensorShapeMap&      weight_shapes,
                                           const std::vector<int>&    logical_layers,
                                           const ProbedDeviceProfile& dev,
                                           const AotCompileOptions&   opts,
                                           const DpFeedbackProfile*   feedback) {
    CompiledPhasePlan plan;
    plan.phase_name     = is_prefill ? "prefill" : "decode";
    const int raw_p_len = std::max(2, opts.prefill_len);
    const int eff_p_len = (opts.overrides.prefill_chunk_size > 0)
                              ? std::min(raw_p_len, std::max(2, opts.overrides.prefill_chunk_size))
                              : raw_p_len;
    plan.nominal_tokens = is_prefill ? eff_p_len : 1;

    plan.compiled = base_compiled;
    if (!is_prefill) {
        // Decode operates on L=1 token: no last-token prefill slice op needed!
        plan.compiled.prefill_last_token_slice_op = -1;
        plan.compiled.slice_live_slots.clear();
    }

    const DType eff_kv_dtype = opts.overrides.kv_dtype_override.value_or(opts.kv_dtype);
    for (auto& rc : plan.compiled.caches) {
        if (rc.mode == CacheMode::Append || rc.mode == CacheMode::Ring) {
            rc.dtype       = eff_kv_dtype;
            rc.total_bytes = dtype_nbytes(rc.dtype, rc.total_elems);
        }
    }
    size_t sum_cache_b = 0;
    for (const auto& rc : plan.compiled.caches) sum_cache_b += rc.total_bytes;
    plan.compiled.total_cache_bytes = sum_cache_b;

    const auto& ops      = plan.compiled.ir.ops;
    const int   N        = static_cast<int>(ops.size());
    const int   slice_op = plan.compiled.prefill_last_token_slice_op;

    const bool backend_is_cpu = (dev.backend_id == "cpu");
    const auto& tc            = dev.target_caps;
    const auto& ov            = opts.overrides;

    // Determine effective per-phase fusion permissions
    // Note: CpuBackend executes any FusedStepKind safely (and mlx-cpu-perf accelerates FusedQKV/FusedGateUp on CPU!).
    // GPU backends (WGPU/MLX/CUDA) require TargetCapabilities support so we never emit an unsupported GPU fused step.
    auto allow_fusion = [&](bool tc_flag, const std::optional<bool>& ov_flag, bool cpu_supported) -> bool {
        const bool hw_capable = tc_flag || (backend_is_cpu && cpu_supported);
        if (ov_flag.has_value()) {
            return *ov_flag && hw_capable;
        }
        if (backend_is_cpu && cpu_supported) {
            // On CPU: at M=1 decode, fused QKV / GateUp / ResidualNorm improve L1 activation reuse;
            // at M>>1 prefill, keep large tiled GEMMs separate unless fuse_gate_up is beneficial.
            return !is_prefill;
        }
        return tc_flag;
    };

    const bool can_fuse_qkv           = allow_fusion(tc.fuse_qkv,
                                                     is_prefill ? ov.prefill_fuse_qkv : ov.decode_fuse_qkv,
                                                     /*cpu_supported=*/true);
    const bool can_fuse_par_lin       = allow_fusion(tc.fuse_parallel_linear,
                                                     is_prefill ? ov.prefill_fuse_qkv : ov.decode_fuse_qkv,
                                                     /*cpu_supported=*/true);
    const bool can_fuse_gate_up_swi   = allow_fusion(tc.fuse_gate_up_swiglu,
                                                     is_prefill ? ov.prefill_fuse_gate_up : ov.decode_fuse_gate_up,
                                                     /*cpu_supported=*/true);
    const bool can_fuse_gate_up_geg   = allow_fusion(tc.fuse_gate_up_geglu,
                                                     is_prefill ? ov.prefill_fuse_gate_up : ov.decode_fuse_gate_up,
                                                     /*cpu_supported=*/true);
    const bool can_fuse_res_norm      = allow_fusion(tc.fuse_residual_norm,
                                                     is_prefill ? ov.prefill_fuse_residual_norm : ov.decode_fuse_residual_norm,
                                                     /*cpu_supported=*/true);
    const bool can_fuse_rope_cache    = allow_fusion(tc.fuse_rope_cache,
                                                     is_prefill ? ov.prefill_fuse_rope_cache : ov.decode_fuse_rope_cache,
                                                     /*cpu_supported=*/true);
    const bool can_fuse_lin_res       = tc.fuse_linear_residual;
    const bool can_fuse_elem_chain    = ov_flag_or(is_prefill ? ov.prefill_fuse_elem_chain : ov.decode_fuse_elem_chain,
                                                   tc.fuse_elem_chain);
    const bool want_lmhead_argmax     = !is_prefill && ov.decode_fuse_lmhead_argmax.value_or(true);

    bool can_fuse_router_topk = false;
    if (tc.fuse_moe_router_topk) {
        for (const auto& ms : plan.compiled.moe_schedules) {
            if (ms.fuse_router_topk) { can_fuse_router_topk = true; break; }
        }
    }

    auto crosses_slice = [&](int begin, int end) {
        return slice_op > begin && slice_op < end;
    };

    auto lookup_dt = [&](const std::string& w) -> DType {
        if (const auto* s = lookup_shape(weight_shapes, w)) return s->dtype;
        return DType::UNKNOWN;
    };

    auto can_fuse_quants = [&](DType a, DType b) -> bool {
        if (tc.allow_mixed_quant_fusion || backend_is_cpu) return true;
        return a == b;
    };

    auto fast_quant_ok = [&](DType dt) -> bool {
        if (tc.fast_quant_mask == 0 || dt == DType::UNKNOWN) return true;
        return tc.has_fast_quant(dt);
    };

    auto is_res_or_add = [](const OpNode& op) {
        return op.op == OpType::RESIDUAL_ADD || (op.op == OpType::EW_ADD && !op.in1.empty());
    };

    auto is_elem_chain_op = [](const OpNode& op) -> bool {
        switch (op.op) {
            case OpType::TANH:
            case OpType::EXP:
            case OpType::LOG:
            case OpType::SQRT:
            case OpType::RSQRT:
            case OpType::SQR:
            case OpType::ABS:
            case OpType::NEG:
            case OpType::COS:
            case OpType::SIN:
            case OpType::CLAMP:
            case OpType::SOFTPLUS:
            case OpType::RELU:
            case OpType::GELU:
            case OpType::SILU:
            case OpType::SIGMOID:
            case OpType::ADD_SCALAR:
                return !op.in0.empty() && op.in1.empty();
            case OpType::SCALE:
                return !op.in0.empty() && op.in1.empty() && op.attr.cast_dtype < 0;
            case OpType::EW_ADD:
            case OpType::EW_SUB:
            case OpType::EW_MUL:
            case OpType::EW_DIV:
                return !op.in0.empty() && op.in1.empty() && !op.weight.empty();
            default:
                return false;
        }
    };

    auto is_router_score_op = [&](const OpNode& op) -> bool {
        if (is_elem_chain_op(op)) return true;
        if (op.op == OpType::SOFTMAX && (op.attr.axis == -1 || op.attr.axis == 1) && !op.in0.empty()) return true;
        if (op.op == OpType::LOGIT_SOFTCAP && !op.in0.empty()) return true;
        return false;
    };

    // Resolve candidate kernel variants for an edge
    auto candidate_variants_for = [&](int op_i, DType dt, bool is_final_lmhead) -> std::vector<std::string> {
        const int lidx = (op_i >= 0 && op_i < static_cast<int>(logical_layers.size()))
                             ? logical_layers[static_cast<size_t>(op_i)]
                             : -1;
        const auto& per_layer = is_prefill ? ov.per_layer_prefill_variant : ov.per_layer_decode_variant;
        if (lidx >= 0) {
            auto lit = per_layer.find(lidx);
            if (lit != per_layer.end() && !lit->second.empty()) return {lit->second};
        }
        const auto& per_dt = is_prefill ? ov.per_dtype_prefill_variant : ov.per_dtype_decode_variant;
        if (dt != DType::UNKNOWN) {
            auto dit = per_dt.find(dtype_name(dt));
            if (dit != per_dt.end() && !dit->second.empty()) return {dit->second};
        }
        const std::string& global_ov = is_prefill ? ov.prefill_kernel_variant : ov.decode_kernel_variant;
        if (!global_ov.empty()) return {global_ov};

        if (is_final_lmhead && want_lmhead_argmax) {
            return {"fused_lmhead_argmax"};
        }

        // 真实的底层算子选择由后端 kernel_catalog + 本机实测调优缓存在 DP 之后完成
        // （select_kernels_from_cache -> FusedExecStep::kernel_choices）。此处不再枚举
        // 任何后端都不识别的虚构变体名（旧版 "simd_nr2"/"nax_qmm_bm128" 等只是噪声）。
        (void)dt;
        return std::vector<std::string>{"default"};
    };

    // Score a candidate hyper-edge [begin, end) with variant
    auto score_hyperedge = [&](int begin,
                               int end,
                               FusedStepKind kind,
                               DType fused_dt,
                               int gate_idx,
                               int up_idx,
                               const std::string& variant) -> DpHyperEdge {
        DpHyperEdge e;
        e.op_begin       = begin;
        e.op_end         = end;
        e.kind           = kind;
        e.weight_dtype   = fused_dt;
        e.gate_op_idx    = gate_idx;
        e.up_op_idx      = up_idx;
        e.kernel_variant = variant;

        const int M_eff = (is_prefill && (slice_op < 0 || begin < slice_op)) ? eff_p_len : 1;
        const int ctx_l = is_prefill ? eff_p_len : std::max(1, opts.decode_ctx);

        size_t sum_w_bytes   = 0;
        size_t sum_act_bytes = 0;
        double sum_flops     = 0.0;
        for (int k = begin; k < end; ++k) {
            size_t wb = 0, ab = 0;
            double fl = 0.0;
            DType odt = DType::UNKNOWN;
            std::string pw;
            estimate_single_op_work(ops[static_cast<size_t>(k)],
                                    plan.compiled.op_shapes[static_cast<size_t>(k)],
                                    weight_shapes,
                                    plan.compiled,
                                    M_eff,
                                    ctx_l,
                                    eff_kv_dtype,
                                    wb, ab, fl, odt, pw);
            sum_w_bytes   += wb;
            sum_act_bytes += ab;
            sum_flops     += fl;
            if (e.primary_weight.empty() && !pw.empty()) e.primary_weight = pw;
            if (e.weight_dtype == DType::UNKNOWN && odt != DType::UNKNOWN && end - begin == 1) {
                e.weight_dtype = odt;
            }
        }

        // Fused steps eliminate intermediate activation write+read traffic & shared-input redundant reads
        const int span = end - begin;
        if (span > 1) {
            const int in_d = plan.compiled.op_shapes[static_cast<size_t>(begin)].in0_dim;
            const size_t saved_bytes = static_cast<size_t>(span - 1) *
                                       static_cast<size_t>(M_eff) *
                                       static_cast<size_t>(std::max(1, in_d)) * sizeof(float) * 2ULL;
            sum_act_bytes = (sum_act_bytes > saved_bytes) ? (sum_act_bytes - saved_bytes) : (sum_act_bytes / 2);
        }

        e.bytes_read = sum_w_bytes + sum_act_bytes;
        e.flops      = sum_flops;

        // 1. Check measured hardware feedback table first (-Opt=hot iterative refinement!)
        if (feedback) {
            const auto& edge_map = is_prefill ? feedback->measured_prefill_edge_us : feedback->measured_decode_edge_us;
            const std::string k_var = DpFeedbackProfile::make_edge_key(begin, end, variant);
            if (auto it = edge_map.find(k_var); it != edge_map.end() && it->second > 0.0) {
                e.cost_us = it->second;
                return e;
            }
            const std::string k_any = DpFeedbackProfile::make_edge_key(begin, end);
            if (auto it = edge_map.find(k_any); it != edge_map.end() && it->second > 0.0) {
                e.cost_us = it->second;
                return e;
            }
            if (span == 1) {
                const auto& op_map = is_prefill ? feedback->measured_prefill_op_us : feedback->measured_decode_op_us;
                if (auto it = op_map.find(begin); it != op_map.end() && it->second > 0.0) {
                    e.cost_us = it->second;
                    return e;
                }
            }
        }

        // 2. Probed Roofline + Launch Overhead + Format Cast Cost Model
        const DType prof_dt = (e.weight_dtype != DType::UNKNOWN) ? e.weight_dtype : DType::F32;
        const double bw_gbps = (M_eff <= 4)
                                   ? dev.effective_gemv_bw_gbps(prof_dt, variant)
                                   : std::max(dev.measured_read_bw_gbps, dev.effective_gemv_bw_gbps(prof_dt, variant));
        const double tflops  = dev.effective_gemm_tflops(prof_dt, variant);

        const double t_mem_us = (bw_gbps > 1e-6) ? (static_cast<double>(e.bytes_read) / (bw_gbps * 1e3)) : 0.0;
        const double t_cmp_us = (tflops > 1e-6)  ? (e.flops / (tflops * 1e6)) : 0.0;
        double body_us        = std::max(t_mem_us, t_cmp_us) + 0.12 * std::min(t_mem_us, t_cmp_us);

        // Format cast penalty if quantized dtype lacks native fast kernel on target device
        if (dtype_is_quantized(prof_dt) && !fast_quant_ok(prof_dt)) {
            body_us *= 1.45;
        }
        // Fused LMHead + Argmax saves materializing & reading back full vocab float buffer
        if (variant == "fused_lmhead_argmax") {
            const int out_v = plan.compiled.op_shapes[static_cast<size_t>(end - 1)].out_dim;
            const double saved_v_us = (bw_gbps > 1e-6)
                                          ? (static_cast<double>(std::max(0, out_v)) * 8.0 / (bw_gbps * 1e3))
                                          : 0.0;
            body_us = std::max(0.2, body_us - saved_v_us);
        }
        // Subtle deterministic tie-break favoring phase-specialized variants over generic "default"
        if (variant != "default") {
            body_us *= 0.985;
        }

        e.cost_us = dev.kernel_launch_overhead_us + body_us;
        return e;
    };

    // Shortest-path DAG DP over vertices 0..N
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double>      dp(static_cast<size_t>(N + 1), kInf);
    std::vector<DpHyperEdge> parent(static_cast<size_t>(N + 1));
    dp[0] = 0.0;

    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(dp[static_cast<size_t>(i)])) continue;

        auto relax = [&](const DpHyperEdge& edge) {
            const double cand = dp[static_cast<size_t>(i)] + edge.cost_us;
            if (cand < dp[static_cast<size_t>(edge.op_end)]) {
                dp[static_cast<size_t>(edge.op_end)]     = cand;
                parent[static_cast<size_t>(edge.op_end)] = edge;
            }
        };

        // Always evaluate SingleOp (i -> i+1) across candidate variants
        {
            const auto& op_i = ops[static_cast<size_t>(i)];
            const DType dt_i = lookup_dt(op_i.weight);
            const bool is_final_lmhead = (i == N - 1 && op_i.op == OpType::LINEAR && op_i.out == "logits");
            for (const auto& var : candidate_variants_for(i, dt_i, is_final_lmhead)) {
                relax(score_hyperedge(i, i + 1, FusedStepKind::SingleOp, dt_i, -1, -1, var));
            }
        }

        // Candidate 1: FusedGateUpSwiGLU / FusedGateUpGeGLU (i -> i+3)
        if (i + 2 < N && !crosses_slice(i, i + 3)) {
            const auto& a = ops[static_cast<size_t>(i)];
            const auto& b = ops[static_cast<size_t>(i + 1)];
            const auto& s = ops[static_cast<size_t>(i + 2)];
            const bool is_swi = (s.op == OpType::SWIGLU && can_fuse_gate_up_swi);
            const bool is_geg = (s.op == OpType::GEGLU  && can_fuse_gate_up_geg);
            if ((is_swi || is_geg) &&
                a.op == OpType::LINEAR && b.op == OpType::LINEAR &&
                a.layer_idx == b.layer_idx && b.layer_idx == s.layer_idx &&
                !a.in0.empty() && a.in0 == b.in0 &&
                a.out != a.in0 && b.out != a.in0 && a.out != b.out &&
                !is_slot_read_after(ops, i + 2, a.out) && !is_slot_read_after(ops, i + 2, b.out)) {
                int g_idx = -1, u_idx = -1;
                if (s.in0 == a.out && s.in1 == b.out) { g_idx = i; u_idx = i + 1; }
                else if (s.in0 == b.out && s.in1 == a.out) { g_idx = i + 1; u_idx = i; }
                if (g_idx >= 0) {
                    const DType da = lookup_dt(a.weight);
                    const DType db = lookup_dt(b.weight);
                    const DType fdt = (da == db) ? da : DType::UNKNOWN;
                    if (can_fuse_quants(da, db) && fast_quant_ok(fdt)) {
                        const auto kind = is_swi ? FusedStepKind::FusedGateUpSwiGLU : FusedStepKind::FusedGateUpGeGLU;
                        for (const auto& var : candidate_variants_for(i, fdt, false)) {
                            relax(score_hyperedge(i, i + 3, kind, fdt, g_idx, u_idx, var));
                        }
                    }
                }
            }
        }

        // Candidate 2: FusedQKV (i -> i+3) / FusedParallelLinear (i -> end)
        if ((can_fuse_qkv || can_fuse_par_lin) &&
            ops[static_cast<size_t>(i)].op == OpType::LINEAR &&
            !ops[static_cast<size_t>(i)].in0.empty() &&
            ops[static_cast<size_t>(i)].out != ops[static_cast<size_t>(i)].in0) {
            const auto& base = ops[static_cast<size_t>(i)];
            const DType d0   = lookup_dt(base.weight);
            DType fdt        = d0;
            std::unordered_set<std::string> outs{base.out};
            int end = i + 1;
            while (end < N && !crosses_slice(i, end + 1)) {
                const auto& cur = ops[static_cast<size_t>(end)];
                if (cur.op != OpType::LINEAR || cur.layer_idx != base.layer_idx ||
                    cur.in0 != base.in0 || cur.out == base.in0 || outs.count(cur.out)) {
                    break;
                }
                const DType dc = lookup_dt(cur.weight);
                if (!can_fuse_quants(d0, dc)) break;
                if (dc != fdt) fdt = DType::UNKNOWN;
                outs.insert(cur.out);
                ++end;
            }
            const int cnt = end - i;
            if (cnt == 3 && can_fuse_qkv) {
                for (const auto& var : candidate_variants_for(i, fdt, false)) {
                    relax(score_hyperedge(i, i + 3, FusedStepKind::FusedQKV, fdt, -1, -1, var));
                }
            } else if (cnt >= 2 && can_fuse_par_lin) {
                for (const auto& var : candidate_variants_for(i, fdt, false)) {
                    relax(score_hyperedge(i, end, FusedStepKind::FusedParallelLinear, fdt, -1, -1, var));
                }
            }
        }

        // Candidate 3: FusedRopeCache (i -> i+2)
        if (can_fuse_rope_cache && i + 1 < N && !crosses_slice(i, i + 2)) {
            const auto& r = ops[static_cast<size_t>(i)];
            const auto& c = ops[static_cast<size_t>(i + 1)];
            if (r.op == OpType::ROPE_NEOX && !r.attr.rope_2d && !r.attr.rope_3d &&
                (c.op == OpType::CACHE_APPEND || c.op == OpType::CACHE_RING) &&
                logical_layers[static_cast<size_t>(i)] == logical_layers[static_cast<size_t>(i + 1)] &&
                r.out == c.in0 && !is_slot_read_after(ops, i + 1, r.out)) {
                relax(score_hyperedge(i, i + 2, FusedStepKind::FusedRopeCache, eff_kv_dtype, -1, -1,
                                      is_prefill ? "fused_rope_kv_batch" : "fused_rope_kv_o1"));
            }
        }

        // Candidate 4: FusedResidualNorm (i -> i+2)
        if (can_fuse_res_norm && i + 1 < N && !crosses_slice(i, i + 2)) {
            const auto& r  = ops[static_cast<size_t>(i)];
            const auto& rn = ops[static_cast<size_t>(i + 1)];
            if (is_res_or_add(r) && rn.op == OpType::RMS_NORM &&
                !rn.weight.empty() && r.out == rn.in0 && rn.out != r.out) {
                const bool ew_ok = (r.op == OpType::RESIDUAL_ADD) ||
                                   (!is_slot_read_after(ops, i + 1, r.in0) &&
                                    r.in0 != "tokens" && r.in0 != "inputs" && r.out != "logits");
                if (ew_ok) {
                    const DType drn = lookup_dt(rn.weight);
                    relax(score_hyperedge(i, i + 2, FusedStepKind::FusedResidualNorm, drn, -1, -1, "fused_res_rmsnorm"));
                }
            }
        }

        // Candidate 5: FusedLinearResidual (i -> i+2)
        if (can_fuse_lin_res && i + 1 < N && !crosses_slice(i, i + 2)) {
            const auto& lin = ops[static_cast<size_t>(i)];
            const auto& add = ops[static_cast<size_t>(i + 1)];
            if (lin.op == OpType::LINEAR && is_res_or_add(add) &&
                lin.layer_idx == add.layer_idx &&
                (add.in0 == lin.out || add.in1 == lin.out) &&
                !is_slot_read_after(ops, i + 1, lin.out)) {
                const DType dl = lookup_dt(lin.weight);
                if (fast_quant_ok(dl)) {
                    for (const auto& var : candidate_variants_for(i, dl, false)) {
                        relax(score_hyperedge(i, i + 2, FusedStepKind::FusedLinearResidual, dl, -1, -1, var));
                    }
                }
            }
        }

        // Candidate 5b: FusedMoeRouterTopK
        if (can_fuse_router_topk && is_router_score_op(ops[static_cast<size_t>(i)])) {
            const auto& first = ops[static_cast<size_t>(i)];
            std::unordered_set<std::string> wset;
            if (!first.weight.empty()) wset.insert(first.weight);
            int end = i + 1;
            int topk_end = -1;
            while (end < N && !crosses_slice(i, end + 1)) {
                const auto& prev = ops[static_cast<size_t>(end - 1)];
                const auto& cur  = ops[static_cast<size_t>(end)];
                if (cur.layer_idx != first.layer_idx || cur.in0 != prev.out || prev.out == "logits") break;
                if (is_slot_read_after(ops, end, prev.out)) break;
                if (cur.op == OpType::TOPK) { topk_end = end + 1; break; }
                if (!is_router_score_op(cur)) break;
                if (!cur.weight.empty() && !wset.count(cur.weight) && wset.size() >= 4u) break;
                if (!cur.weight.empty()) wset.insert(cur.weight);
                ++end;
            }
            if (topk_end > i + 1) {
                relax(score_hyperedge(i, topk_end, FusedStepKind::FusedMoeRouterTopK, DType::F32, -1, -1, "fused_router_topk"));
            }
        }

        // Candidate 6: FusedElemChain
        if (can_fuse_elem_chain && is_elem_chain_op(ops[static_cast<size_t>(i)])) {
            const auto& first = ops[static_cast<size_t>(i)];
            std::unordered_set<std::string> wset;
            if (!first.weight.empty()) wset.insert(first.weight);
            int end = i + 1;
            while (end < N && !crosses_slice(i, end + 1)) {
                const auto& prev = ops[static_cast<size_t>(end - 1)];
                const auto& cur  = ops[static_cast<size_t>(end)];
                if (cur.layer_idx != first.layer_idx || !is_elem_chain_op(cur)) break;
                if (cur.in0 != prev.out || prev.out == "logits") break;
                if (is_slot_read_after(ops, end, prev.out)) break;
                if (!cur.weight.empty() && !wset.count(cur.weight) && wset.size() >= 4u) break;
                if (!cur.weight.empty()) wset.insert(cur.weight);
                ++end;
            }
            if (end - i >= 2) {
                relax(score_hyperedge(i, end, FusedStepKind::FusedElemChain, DType::F32, -1, -1, "fused_elem_chain"));
            }
        }
    }

    // Backtrack optimal hyper-path from N -> 0
    std::vector<DpHyperEdge> chosen_edges;
    int cur = N;
    while (cur > 0) {
        const auto& e = parent[static_cast<size_t>(cur)];
        if (e.op_end != cur || e.op_begin >= cur) {
            // Fallback guard
            DpHyperEdge fb;
            fb.op_begin = cur - 1;
            fb.op_end   = cur;
            chosen_edges.push_back(fb);
            cur -= 1;
        } else {
            chosen_edges.push_back(e);
            cur = e.op_begin;
        }
    }
    std::reverse(chosen_edges.begin(), chosen_edges.end());

    plan.compiled.exec_plan.clear();
    plan.step_meta.clear();
    plan.compiled.exec_plan.reserve(chosen_edges.size());
    plan.step_meta.reserve(chosen_edges.size());

    double sum_us = 0.0;
    std::ostringstream hash_ss;
    hash_ss << plan.phase_name << "|slice=" << plan.compiled.prefill_last_token_slice_op << "|";

    for (size_t si = 0; si < chosen_edges.size(); ++si) {
        const auto& e = chosen_edges[si];
        plan.compiled.exec_plan.push_back(FusedExecStep{
            e.kind, e.op_begin, e.op_end, e.weight_dtype, e.gate_op_idx, e.up_op_idx
        });
        plan.step_meta.push_back(PlannedStepMeta{
            static_cast<int>(si),
            e.op_begin,
            e.op_end,
            e.kind,
            e.primary_weight,
            e.weight_dtype,
            e.kernel_variant,
            e.cost_us,
            e.bytes_read,
            e.flops,
        });
        sum_us += e.cost_us;
        hash_ss << static_cast<int>(e.kind) << ":" << e.op_begin << ".." << e.op_end
                << ":" << e.kernel_variant << ":" << dtype_name(e.weight_dtype) << ";";
    }

    recompute_phys_bufs_for_exec_plan(plan.compiled);

    plan.total_estimated_latency_us = sum_us;
    plan.estimated_tps              = (sum_us > 1e-6)
                                          ? (static_cast<double>(plan.nominal_tokens) * 1e6 / sum_us)
                                          : 0.0;
    plan.plan_hash                  = fnv1a_128_dp(hash_ss.str());
    return plan;
}

// Compute live activation slots crossing op boundary `cut_idx`
std::vector<std::string> compute_live_slots_at_cut(const std::vector<OpNode>& ops, int cut_idx) {
    const int N = static_cast<int>(ops.size());
    if (cut_idx <= 0 || cut_idx >= N) return {};

    // A slot is live across `cut_idx` iff it is defined at `< cut_idx` and read at `>= cut_idx` before redefinition!
    std::unordered_set<std::string> defined_before;
    for (int i = 0; i < cut_idx; ++i) {
        const auto& op = ops[static_cast<size_t>(i)];
        if (!op.out.empty())  defined_before.insert(op.out);
        if (!op.out2.empty()) defined_before.insert(op.out2);
        for (const auto& eo : op.extra_outs) {
            if (!eo.empty()) defined_before.insert(eo);
        }
    }

    std::unordered_set<std::string> overwritten_after;
    std::set<std::string>           live_crossing;
    for (int j = cut_idx; j < N; ++j) {
        const auto& op = ops[static_cast<size_t>(j)];
        for (const std::string* inp : {&op.in0, &op.in1, &op.in2}) {
            if (inp->empty() || *inp == "tokens" || *inp == "inputs") continue;
            if (!overwritten_after.count(*inp) && defined_before.count(*inp)) {
                live_crossing.insert(*inp);
            }
        }
        if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT) {
            if (!op.out.empty())  overwritten_after.insert(op.out);
            if (!op.out2.empty()) overwritten_after.insert(op.out2);
            for (const auto& eo : op.extra_outs) {
                if (!eo.empty()) overwritten_after.insert(eo);
            }
        }
    }
    return std::vector<std::string>(live_crossing.begin(), live_crossing.end());
}

// ============================================================================
// First-Class Roofline Gap & Unresolvable-by-Schedule Bottleneck Diagnostics
// ============================================================================
std::vector<BottleneckDiagnostic> analyze_roofline_bottlenecks(
    const CompiledPhasePlan&           prefill_plan,
    const CompiledPhasePlan&           decode_plan,
    const ModelConfig&                 eff_cfg,
    const TensorShapeMap&              weight_shapes,
    const ProbedHardwareProfile&       hw,
    const AotCompileOptions&           opts,
    const PlatformCapabilitiesSummary& plat,
    const ModelTrafficStats&           wall) {
    std::vector<BottleneckDiagnostic> diags;

    const auto& tc         = hw.primary.target_caps;
    const auto& hw_spec    = hw.primary.hw_spec;
    const bool  is_cpu     = (hw.primary.backend_id == "cpu");
    const bool  is_gpu     = (hw.primary.backend_id == "cuda" || hw.primary.backend_id == "rocm" ||
                              hw.primary.backend_id == "wgpu" || hw.primary.backend_id == "mlx");
    const double sust_bw   = std::max(1e-3, plat.sustained_bw_gbps > 0.0
                                                ? plat.sustained_bw_gbps
                                                : (hw.primary.measured_read_bw_gbps > 0.0
                                                       ? hw.primary.measured_read_bw_gbps
                                                       : 1.0));
    const double bw_b_us   = sust_bw * 1e3; // 1 GB/s = 1000 B/us
    const double peak_tf   = plat.peak_compute_tflops;
    const double launch_us = std::max(0.1, hw.primary.kernel_launch_overhead_us);
    const int    prefill_L = std::max(2, prefill_plan.nominal_tokens);

    auto fast_quant_ok = [&](DType dt) -> bool {
        if (!dtype_is_quantized(dt)) return true;
        if (const auto* qp = hw.primary.find_quant_profile(dt)) {
            if (!qp->supported_native) return false;
        }
        if (tc.fast_quant_mask == 0u) return true;
        return tc.has_fast_quant(dt);
    };

    const auto& dec_ops    = decode_plan.compiled.ir.ops;
    const auto& dec_shapes = decode_plan.compiled.op_shapes;
    const auto& dec_plan   = decode_plan.compiled.exec_plan;
    const auto  dec_layers = infer_logical_op_layers(dec_ops);

    const auto& pre_ops    = prefill_plan.compiled.ir.ops;
    const auto& pre_shapes = prefill_plan.compiled.op_shapes;
    const auto& pre_plan   = prefill_plan.compiled.exec_plan;
    const auto  pre_layers = infer_logical_op_layers(pre_ops);
    const int   slice_op   = prefill_plan.compiled.prefill_last_token_slice_op;

    // ------------------------------------------------------------------------
    // 1. MISSING_NATIVE_QUANT_KERNEL (tunable_by_schedule = false)
    // ------------------------------------------------------------------------
    {
        struct MissingDtStats {
            int    ops            = 0;
            size_t native_bytes   = 0;
            size_t inflated_bytes = 0;
            size_t embed_vram_add = 0;
        };
        std::map<DType, MissingDtStats> missing_by_dt;
        int    total_missing_ops = 0;
        size_t total_extra_bytes = 0;

        for (size_t i = 0; i < dec_ops.size(); ++i) {
            const auto& op = dec_ops[i];
            if (op.op != OpType::LINEAR && op.op != OpType::EMBEDDING) continue;
            const auto* w = lookup_shape(weight_shapes, op.weight);
            if (!w || !dtype_is_quantized(w->dtype) || fast_quant_ok(w->dtype)) continue;

            auto& st = missing_by_dt[w->dtype];
            st.ops += 1;
            total_missing_ops += 1;

            if (op.op == OpType::LINEAR) {
                const size_t nat_b = w->byte_size();
                const size_t inf_b = std::max<size_t>(nat_b, static_cast<size_t>(std::max<int64_t>(0, w->numel())) * size_t{2});
                st.native_bytes   += nat_b;
                st.inflated_bytes += inf_b;
                total_extra_bytes += (inf_b - nat_b);
            } else {
                const size_t row_elems = static_cast<size_t>(std::max<int64_t>(1, w->in_features()));
                const size_t nat_row   = dtype_nbytes(w->dtype, row_elems);
                const size_t inf_row   = std::max<size_t>(nat_row, row_elems * size_t{2});
                st.native_bytes   += nat_row;
                st.inflated_bytes += inf_row;
                total_extra_bytes += (inf_row - nat_row);
                const size_t full_nat = w->byte_size();
                const size_t full_inf = std::max<size_t>(full_nat, static_cast<size_t>(std::max<int64_t>(0, w->numel())) * size_t{2});
                st.embed_vram_add += (full_inf - full_nat);
            }
        }

        if (total_missing_ops > 0) {
            BottleneckDiagnostic d;
            d.category            = "MISSING_NATIVE_QUANT_KERNEL";
            d.phase               = "both";
            d.tunable_by_schedule = false;
            d.affected_ops        = total_missing_ops;
            d.estimated_loss_us   = static_cast<double>(total_extra_bytes) / bw_b_us;

            std::ostringstream sum;
            sum << std::fixed << std::setprecision(2);
            sum << total_missing_ops << " op(s) use quantized dtype(s) absent from target fast_quant_mask: ";
            bool first = true;
            for (const auto& [dt, st] : missing_by_dt) {
                if (!first) sum << "; ";
                first = false;
                const double ratio = (st.native_bytes > 0)
                                         ? (static_cast<double>(st.inflated_bytes) / static_cast<double>(st.native_bytes))
                                         : (16.0 / std::max(1.0, 8.0 * static_cast<double>(dtype_block_bytes(dt)) /
                                                                     static_cast<double>(dtype_block_elems(dt))));
                sum << dtype_name(dt) << " (" << st.ops << " ops, " << ratio << "x F16 inflation, +"
                    << fmt_mem(st.inflated_bytes - st.native_bytes) << "/tok";
                if (st.embed_vram_add > 0) {
                    sum << ", +" << fmt_mem(st.embed_vram_add) << " embed VRAM bloat";
                }
                sum << ")";
            }
            sum << " -> +" << fmt_mem(total_extra_bytes) << "/tok extra DRAM reads (" << d.estimated_loss_us
                << " us/tok @ " << sust_bw << " GB/s).";
            d.summary = sum.str();
            d.code_optimization_hint =
                "Implement native zero-inflation quantized GEMV/MMQ + embedding kernels for missing dtype(s) "
                "(e.g., native Q5_0 __dp4a GEMV + dequant-to-F16 tile kernel) and add their bit(s) to "
                "TargetCapabilities::fast_quant_mask.";
            diags.push_back(std::move(d));
        }
    }

    // ------------------------------------------------------------------------
    // 2. UNFUSED_MULTI_PROJECTION (tunable_by_schedule = false when code/hw blocked)
    // ------------------------------------------------------------------------
    {
        struct UnfusedScan {
            int    affected_ops       = 0;
            int    unfused_qkv_groups = 0;
            int    unfused_gu_groups  = 0;
            int    extra_launches     = 0;
            size_t extra_dram_bytes   = 0;
            bool   blocked_by_mixed   = false;
            bool   blocked_by_quant   = false;
            bool   blocked_by_caps    = false;
            bool   blocked_by_order   = false;
            bool   blocked_by_dp_cost = false;
            bool   disabled_by_ov     = false;
        };

        auto scan_unfused_phase = [&](const CompiledPhasePlan& p,
                                      const std::vector<int>&  layers,
                                      bool                     is_prefill) -> UnfusedScan {
            UnfusedScan res;
            const auto& pops    = p.compiled.ir.ops;
            const auto& pshapes = p.compiled.op_shapes;
            const auto& pplan   = p.compiled.exec_plan;
            const int   S       = static_cast<int>(pplan.size());
            const int   pslice  = p.compiled.prefill_last_token_slice_op;
            const auto& ov      = opts.overrides;
            const auto  ov_qkv  = is_prefill ? ov.prefill_fuse_qkv : ov.decode_fuse_qkv;
            const auto  ov_gu   = is_prefill ? ov.prefill_fuse_gate_up : ov.decode_fuse_gate_up;

            auto op_dt = [&](int oi) -> DType {
                if (const auto* w = lookup_shape(weight_shapes, pops[static_cast<size_t>(oi)].weight)) {
                    return w->dtype;
                }
                return DType::UNKNOWN;
            };

            std::unordered_set<int> consumed_single_steps;

            // (a) Unfused Gate + Up + SwiGLU / GeGLU
            for (int si = 0; si + 2 < S; ++si) {
                if (pplan[static_cast<size_t>(si)].kind != FusedStepKind::SingleOp ||
                    pplan[static_cast<size_t>(si + 1)].kind != FusedStepKind::SingleOp ||
                    pplan[static_cast<size_t>(si + 2)].kind != FusedStepKind::SingleOp) {
                    continue;
                }
                const int i0 = pplan[static_cast<size_t>(si)].op_begin;
                const int i1 = pplan[static_cast<size_t>(si + 1)].op_begin;
                const int i2 = pplan[static_cast<size_t>(si + 2)].op_begin;
                const auto& a = pops[static_cast<size_t>(i0)];
                const auto& b = pops[static_cast<size_t>(i1)];
                const auto& s = pops[static_cast<size_t>(i2)];
                const bool is_swi = (s.op == OpType::SWIGLU);
                const bool is_geg = (s.op == OpType::GEGLU);
                if (!is_swi && !is_geg) continue;
                if (a.op != OpType::LINEAR || b.op != OpType::LINEAR) continue;
                if (a.layer_idx != b.layer_idx || b.layer_idx != s.layer_idx) continue;
                if (a.in0.empty() || a.in0 != b.in0) continue;
                const bool wired = (s.in0 == a.out && s.in1 == b.out) || (s.in0 == b.out && s.in1 == a.out);
                if (!wired) continue;

                consumed_single_steps.insert(si);
                consumed_single_steps.insert(si + 1);
                consumed_single_steps.insert(si + 2);

                const int M_eff = (is_prefill && (pslice < 0 || i0 < pslice)) ? prefill_L : 1;
                const size_t in_d  = static_cast<size_t>(std::max(1, pshapes[static_cast<size_t>(i0)].in0_dim));
                const size_t out_d = static_cast<size_t>(std::max(1, pshapes[static_cast<size_t>(i0)].out_dim));

                res.unfused_gu_groups += 1;
                res.affected_ops      += 3;
                res.extra_launches    += 2;
                // Extra read of shared input + write/read of both intermediate gate & up tensors
                res.extra_dram_bytes  += static_cast<size_t>(M_eff) * (in_d + 4ULL * out_d) * sizeof(float);

                const DType da = op_dt(i0);
                const DType db = op_dt(i1);
                if (da != db && !tc.allow_mixed_quant_fusion && !is_cpu) {
                    res.blocked_by_mixed = true;
                } else if (dtype_is_quantized(da) && !fast_quant_ok(da)) {
                    res.blocked_by_quant = true;
                } else if (dtype_is_quantized(db) && !fast_quant_ok(db)) {
                    res.blocked_by_quant = true;
                } else if ((!is_cpu) && ((is_swi && !tc.fuse_gate_up_swiglu) || (is_geg && !tc.fuse_gate_up_geglu))) {
                    res.blocked_by_caps = true;
                } else if ((ov_gu.has_value() && !*ov_gu) || (is_cpu && is_prefill && !ov_gu.has_value())) {
                    res.disabled_by_ov = true;
                } else {
                    res.blocked_by_dp_cost = true;
                }
            }

            // (b) Remaining unfused same-input LINEAR groups within same logical layer (e.g. QKV or K+V)
            struct LinearGrp {
                std::vector<int>   step_indices;
                std::vector<int>   op_indices;
                std::vector<DType> dtypes;
                int                in_dim = 0;
            };
            std::map<std::pair<int, std::string>, LinearGrp> by_layer_in0;
            for (int si = 0; si < S; ++si) {
                if (consumed_single_steps.count(si)) continue;
                if (pplan[static_cast<size_t>(si)].kind != FusedStepKind::SingleOp) continue;
                const int oi = pplan[static_cast<size_t>(si)].op_begin;
                const auto& op = pops[static_cast<size_t>(oi)];
                if (op.op != OpType::LINEAR || op.in0.empty() || op.out == op.in0) continue;
                const int lyr = layers[static_cast<size_t>(oi)];
                auto& g = by_layer_in0[{lyr, op.in0}];
                g.step_indices.push_back(si);
                g.op_indices.push_back(oi);
                g.dtypes.push_back(op_dt(oi));
                g.in_dim = std::max(g.in_dim, pshapes[static_cast<size_t>(oi)].in0_dim);
            }

            for (const auto& [key, g] : by_layer_in0) {
                if (g.op_indices.size() < 2) continue;
                const int cnt = static_cast<int>(g.op_indices.size());
                const int i0  = g.op_indices.front();
                const int M_eff = (is_prefill && (pslice < 0 || i0 < pslice)) ? prefill_L : 1;

                res.unfused_qkv_groups += 1;
                res.affected_ops       += cnt;
                res.extra_launches     += (cnt - 1);
                res.extra_dram_bytes   += static_cast<size_t>(cnt - 1) * static_cast<size_t>(M_eff) *
                                          static_cast<size_t>(std::max(1, g.in_dim)) * sizeof(float);

                bool mixed = false;
                bool non_fast = false;
                for (DType dt : g.dtypes) {
                    if (dt != g.dtypes.front()) mixed = true;
                    if (dtype_is_quantized(dt) && !fast_quant_ok(dt)) non_fast = true;
                }
                bool adjacent = true;
                for (size_t k = 1; k < g.op_indices.size(); ++k) {
                    if (g.op_indices[k] != g.op_indices[k - 1] + 1) { adjacent = false; break; }
                }

                if (mixed && !tc.allow_mixed_quant_fusion && !is_cpu) {
                    res.blocked_by_mixed = true;
                } else if (non_fast) {
                    res.blocked_by_quant = true;
                } else if (!is_cpu && !tc.fuse_qkv && !tc.fuse_parallel_linear) {
                    res.blocked_by_caps = true;
                } else if (!adjacent) {
                    res.blocked_by_order = true;
                } else if ((ov_qkv.has_value() && !*ov_qkv) || (is_cpu && is_prefill && !ov_qkv.has_value())) {
                    res.disabled_by_ov = true;
                } else {
                    res.blocked_by_dp_cost = true;
                }
            }
            return res;
        };

        const UnfusedScan dec_uf = scan_unfused_phase(decode_plan, dec_layers, /*is_prefill=*/false);
        const UnfusedScan pre_uf = scan_unfused_phase(prefill_plan, pre_layers, /*is_prefill=*/true);

        if (dec_uf.affected_ops > 0 || pre_uf.affected_ops > 0) {
            const bool has_dec = dec_uf.affected_ops > 0;
            const bool has_pre = pre_uf.affected_ops > 0;
            const auto& primary_uf = has_dec ? dec_uf : pre_uf;
            const bool any_hw_or_code_block =
                dec_uf.blocked_by_mixed || dec_uf.blocked_by_quant || dec_uf.blocked_by_caps || dec_uf.blocked_by_order ||
                pre_uf.blocked_by_mixed || pre_uf.blocked_by_quant || pre_uf.blocked_by_caps || pre_uf.blocked_by_order;
            const bool any_ov_disable = dec_uf.disabled_by_ov || pre_uf.disabled_by_ov;
            const bool any_dp_cost    = dec_uf.blocked_by_dp_cost || pre_uf.blocked_by_dp_cost;

            BottleneckDiagnostic d;
            d.category            = "UNFUSED_MULTI_PROJECTION";
            d.phase               = (has_dec && has_pre) ? "both" : (has_dec ? "decode" : "prefill");
            d.tunable_by_schedule = (!any_hw_or_code_block && any_ov_disable);
            d.affected_ops        = std::max(dec_uf.affected_ops, pre_uf.affected_ops);
            d.estimated_loss_us   = static_cast<double>(primary_uf.extra_launches) * launch_us +
                                    static_cast<double>(primary_uf.extra_dram_bytes) / bw_b_us;

            std::vector<std::string> reasons;
            if (dec_uf.blocked_by_mixed || pre_uf.blocked_by_mixed) reasons.push_back("mixed-quant dtypes with allow_mixed_quant_fusion=false");
            if (dec_uf.blocked_by_quant || pre_uf.blocked_by_quant) reasons.push_back("non-native quantized dtype missing fused kernel");
            if (dec_uf.blocked_by_caps  || pre_uf.blocked_by_caps)  reasons.push_back("missing backend fused multi-projection kernel");
            if (dec_uf.blocked_by_order || pre_uf.blocked_by_order) reasons.push_back("non-adjacent interleaved IR ops (e.g. QK-norm/RoPE)");
            if (any_dp_cost)                                        reasons.push_back("DP cost model / feedback preferred unfused steps");
            if (any_ov_disable)                                     reasons.push_back("disabled by ScheduleOverrides / default phase heuristic");

            std::ostringstream sum;
            sum << std::fixed << std::setprecision(2);
            sum << primary_uf.unfused_qkv_groups << " QKV/parallel group(s) & "
                << primary_uf.unfused_gu_groups << " Gate+Up+Act group(s) left unfused ("
                << primary_uf.extra_launches << " extra launches, +"
                << fmt_mem(primary_uf.extra_dram_bytes) << " activation/intermediate DRAM traffic";
            if (!reasons.empty()) {
                sum << "; causes: ";
                for (size_t ri = 0; ri < reasons.size(); ++ri) {
                    if (ri > 0) sum << ", ";
                    sum << reasons[ri];
                }
            }
            sum << ").";
            d.summary = sum.str();
            d.code_optimization_hint =
                d.tunable_by_schedule
                    ? "Enable decode_fuse_qkv / decode_fuse_gate_up (and prefill counterparts) in ScheduleOverrides."
                    : "Add fused quantized Gate+Up+SwiGLU/GeGLU and mixed-quant FusedQKV kernels in backend "
                      "(keeping gate/up intermediates in registers and setting allow_mixed_quant_fusion=true where supported).";
            diags.push_back(std::move(d));
        }
    }

    // ------------------------------------------------------------------------
    // 3. PREFILL_DEQUANT_DRAM_AMPLIFICATION (tunable_by_schedule = false, prefill)
    // ------------------------------------------------------------------------
    {
        const auto* f16_qp = hw.primary.find_quant_profile(DType::F16);
        int    dequant_ops        = 0;
        size_t roundtrip_bytes    = 0;
        std::set<std::string> affected_dts;

        for (size_t i = 0; i < pre_ops.size(); ++i) {
            if (slice_op >= 0 && static_cast<int>(i) >= slice_op) continue; // Runs at M=1, not L>1 Prefill
            const auto& op = pre_ops[i];
            if (op.op != OpType::LINEAR) continue;
            const auto* w = lookup_shape(weight_shapes, op.weight);
            if (!w || !dtype_is_quantized(w->dtype)) continue;

            const DType dt = w->dtype;
            bool lacks_fused_mmq = false;
            if (!fast_quant_ok(dt)) {
                lacks_fused_mmq = true;
            } else if (hw.primary.backend_id == "cuda" || hw.primary.backend_id == "rocm" ||
                       hw.primary.backend_id == "wgpu") {
                // CUDA/ROCm/WGPU lack native fused k-quant / 4-bit / 5-bit MMQ and dequantize tiles to FP16/FP32 scratch.
                // On Turing sm_7x, Q8_0 Prefill routed to FP16 TensorCore also performs tile dequant round-trip.
                if (dt != DType::Q8_0) {
                    lacks_fused_mmq = true;
                } else if (hw.primary.backend_id == "cuda" && tc.compute_major == 7) {
                    lacks_fused_mmq = true;
                }
            }
            if (!lacks_fused_mmq && f16_qp && f16_qp->gemm_tflops > 1e-6) {
                if (const auto* qp = hw.primary.find_quant_profile(dt)) {
                    if (qp->gemm_tflops > 1e-6 && qp->gemm_tflops < 0.70 * f16_qp->gemm_tflops) {
                        lacks_fused_mmq = true;
                    }
                }
            }

            if (lacks_fused_mmq) {
                const size_t w_elems = static_cast<size_t>(std::max<int64_t>(0, w->numel()));
                // 2 * sizeof(half) * weight_numel = write dequantized FP16 weight tile + read back in GEMM
                roundtrip_bytes += 2ULL * sizeof(uint16_t) * w_elems;
                dequant_ops     += 1;
                affected_dts.insert(dtype_name(dt));
            }
        }

        if (dequant_ops > 0 && roundtrip_bytes > 0) {
            BottleneckDiagnostic d;
            d.category            = "PREFILL_DEQUANT_DRAM_AMPLIFICATION";
            d.phase               = "prefill";
            d.tunable_by_schedule = false;
            d.affected_ops        = dequant_ops;
            d.estimated_loss_us   = static_cast<double>(roundtrip_bytes) / bw_b_us;

            std::ostringstream sum;
            sum << std::fixed << std::setprecision(2);
            sum << dequant_ops << " quantized Prefill (L=" << prefill_L << ") LINEAR op(s) [";
            bool first = true;
            for (const auto& dtn : affected_dts) {
                if (!first) sum << ",";
                first = false;
                sum << dtn;
            }
            sum << "] lack native fused quantized GEMM (MMQ) and dequantize weights into temporary FP16/FP32 buffers: "
                << "2*sizeof(half)*weight_numel = " << fmt_mem(roundtrip_bytes)
                << " extra DRAM round-trip per prefill (" << fmt_mem(roundtrip_bytes / static_cast<size_t>(prefill_L))
                << "/tok, " << d.estimated_loss_us << " us/prefill if scratch spills L2).";
            d.summary = sum.str();
            d.code_optimization_hint =
                "Implement fused on-the-fly dequant-in-SRAM MMQ (TensorCore/DP4A/NAX) OR dynamically clamp FP16 "
                "dequant tile scratch to <=60% of GPU L2 cache size so dequantized tiles remain L2-resident.";
            diags.push_back(std::move(d));
        }
    }

    // ------------------------------------------------------------------------
    // 4. COMPUTE_PRECISION_CEILING_GAP (tunable_by_schedule = false, prefill)
    // ------------------------------------------------------------------------
    if ((tc.has_fp16_tensor_core || tc.has_int8_dp4a) && peak_tf > 1e-3) {
        double total_pre_gemm_flops = 0.0;
        double weighted_inv_tflops  = 0.0;
        double covered_flops        = 0.0;
        int    pre_linear_ops       = 0;

        for (size_t i = 0; i < pre_ops.size(); ++i) {
            if (slice_op >= 0 && static_cast<int>(i) >= slice_op) continue;
            const auto& op = pre_ops[i];
            if (op.op != OpType::LINEAR) continue;
            const auto* w = lookup_shape(weight_shapes, op.weight);
            const double in_d  = w ? static_cast<double>(std::max<int64_t>(1, w->in_features()))
                                   : static_cast<double>(std::max(1, pre_shapes[i].in0_dim));
            const double out_d = w ? static_cast<double>(std::max<int64_t>(1, w->out_features()))
                                   : static_cast<double>(std::max(1, pre_shapes[i].out_dim));
            const double op_fl = 2.0 * static_cast<double>(prefill_L) * in_d * out_d;
            total_pre_gemm_flops += op_fl;
            pre_linear_ops       += 1;

            const DType dt = w ? w->dtype : DType::F32;
            if (const auto* qp = hw.primary.find_quant_profile(dt); qp && qp->gemm_tflops > 1e-6) {
                weighted_inv_tflops += op_fl / qp->gemm_tflops;
                covered_flops       += op_fl;
            }
        }

        double probed_gemm_tf = hw.primary.measured_gemm_tflops;
        if (covered_flops > 0.0 && weighted_inv_tflops > 1e-9) {
            const double model_weighted_tf = covered_flops / weighted_inv_tflops;
            probed_gemm_tf = (probed_gemm_tf > 0.0) ? std::min(probed_gemm_tf, model_weighted_tf) : model_weighted_tf;
        }

        if (probed_gemm_tf > 1e-6 && probed_gemm_tf < 0.5 * peak_tf && pre_linear_ops > 0) {
            const double t_peak_us   = total_pre_gemm_flops / (peak_tf * 1e6);
            const double t_probed_us = total_pre_gemm_flops / (probed_gemm_tf * 1e6);
            const double util_pct    = 100.0 * probed_gemm_tf / peak_tf;

            BottleneckDiagnostic d;
            d.category            = "COMPUTE_PRECISION_CEILING_GAP";
            d.phase               = "prefill";
            d.tunable_by_schedule = false;
            d.affected_ops        = pre_linear_ops;
            d.estimated_loss_us   = std::max(0.0, t_probed_us - t_peak_us);

            std::ostringstream sum;
            sum << std::fixed << std::setprecision(2);
            sum << "Probed GEMM achieves " << probed_gemm_tf << " TFLOPS vs " << peak_tf
                << " TFLOPS hardware ceiling (" << util_pct << "% utilization; <50% threshold) despite "
                << (tc.has_fp16_tensor_core ? "FP16 TensorCore/NAX/MXU" : "INT8 DP4A")
                << " support (" << t_probed_us << " us vs " << t_peak_us << " us ideal compute at L="
                << prefill_L << ").";
            d.summary = sum.str();
            d.code_optimization_hint =
                "Route Prefill (L>1) LINEAR ops through FP16/BF16 TensorCore (cublasGemmEx with "
                "CUBLAS_GEMM_DEFAULT_TENSOR_OP) or native INT8 MMA/NAX kernels instead of FP32 SIMT SGEMM.";
            diags.push_back(std::move(d));
        }
    }

    // ------------------------------------------------------------------------
    // 5. LOW_SM_OCCUPANCY_SKINNY_GEMV (tunable_by_schedule = false, decode)
    // ------------------------------------------------------------------------
    if (hw_spec.compute_units > 0) {
        const int cu = hw_spec.compute_units;
        int    skinny_ops      = 0;
        int    min_out_dim     = std::numeric_limits<int>::max();
        double skinny_loss_us  = 0.0;
        std::string sample_weight;

        for (size_t si = 0; si < dec_plan.size(); ++si) {
            const auto& st = dec_plan[si];
            int    eff_out_dim   = 0;
            size_t step_w_bytes  = 0;
            int    lin_ops_count = 0;
            std::string first_w;

            for (int oi = st.op_begin; oi < st.op_end && oi < static_cast<int>(dec_ops.size()); ++oi) {
                const auto& op = dec_ops[static_cast<size_t>(oi)];
                if (op.op != OpType::LINEAR) continue;
                const auto* w = lookup_shape(weight_shapes, op.weight);
                const int od  = w ? static_cast<int>(w->out_features())
                                  : dec_shapes[static_cast<size_t>(oi)].out_dim;
                const size_t wb = w ? w->byte_size()
                                    : (static_cast<size_t>(std::max(1, dec_shapes[static_cast<size_t>(oi)].in0_dim)) *
                                       static_cast<size_t>(std::max(1, od)) * sizeof(float));
                eff_out_dim   += std::max(0, od);
                step_w_bytes  += wb;
                lin_ops_count += 1;
                if (first_w.empty()) first_w = op.weight;
            }
            if (lin_ops_count == 0 || eff_out_dim <= 0) continue;

            // Skinny GEMV: out_dim < 4 * compute_units (severe under-occupancy < 4 warps/SM),
            // or discrete GPU >= 32 SMs with out_dim < 8 * compute_units (e.g., out_dim=256 on 40-SM T4 = 6.4 warps/SM).
            const bool severe_skinny = (eff_out_dim < 4 * cu);
            const bool gpu_skinny    = (!hw.primary.is_unified_memory && cu >= 32 && eff_out_dim < 8 * cu);
            if (!severe_skinny && !gpu_skinny) continue;

            skinny_ops += lin_ops_count;
            if (eff_out_dim < min_out_dim) {
                min_out_dim   = eff_out_dim;
                sample_weight = first_w;
            }
            const double warps_per_sm = static_cast<double>(eff_out_dim) / static_cast<double>(cu);
            const double eff          = std::clamp(warps_per_sm / 8.0, 0.20, 0.85);
            const double t_ideal_us   = static_cast<double>(step_w_bytes) / bw_b_us;
            const double loss_us      = std::min(4.0 * t_ideal_us, t_ideal_us * (1.0 / eff - 1.0));
            skinny_loss_us           += loss_us;
        }

        if (skinny_ops > 0) {
            BottleneckDiagnostic d;
            d.category            = "LOW_SM_OCCUPANCY_SKINNY_GEMV";
            d.phase               = "decode";
            d.tunable_by_schedule = false;
            d.affected_ops        = skinny_ops;
            d.estimated_loss_us   = skinny_loss_us;

            const double min_wps = static_cast<double>(min_out_dim) / static_cast<double>(cu);
            std::ostringstream sum;
            sum << std::fixed << std::setprecision(2);
            sum << skinny_ops << " decode LINEAR op(s) have skinny out_dim (min out_dim=" << min_out_dim;
            if (!sample_weight.empty()) sum << ", e.g. '" << sample_weight << "'";
            sum << ") on " << cu << " compute units (" << min_wps
                << " rows/SM < latency-hiding threshold), causing wave tail & low SM occupancy (+"
                << skinny_loss_us << " us/tok).";
            d.summary = sum.str();
            d.code_optimization_hint =
                "Use SM-count-aware warps_per_block (1-2 warps/block for small out_dim), split-K GEMV reduction "
                "across SMs, or fuse Q+K+V projections to widen total output rows per kernel launch.";
            diags.push_back(std::move(d));
        }
    }

    // ------------------------------------------------------------------------
    // 6. NON_MATMUL_LOGITS_NORM_ATTN (tunable_by_schedule = false, decode)
    // ------------------------------------------------------------------------
    {
        int n_vocab = eff_cfg.get_int("n_vocab", 0);
        bool has_logit_softcap = false;
        int  total_norms       = 0;
        int  standalone_norms  = 0;
        int  attn_ops          = 0;
        int  rope_cache_steps  = 0;
        size_t norm_dram_bytes = 0;
        size_t attn_act_bytes  = 0;

        for (size_t i = 0; i < dec_ops.size(); ++i) {
            const auto& op = dec_ops[i];
            if (op.op == OpType::LOGIT_SOFTCAP) {
                has_logit_softcap = true;
                n_vocab = std::max(n_vocab, dec_shapes[i].out_dim);
            } else if (op.op == OpType::LINEAR && (op.out == "logits" || op.weight == "output.weight")) {
                n_vocab = std::max(n_vocab, dec_shapes[i].out_dim);
            } else if (op.op == OpType::RMS_NORM || op.op == OpType::LAYER_NORM) {
                total_norms += 1;
            } else if (op.op == OpType::GQA_ATTENTION || op.op == OpType::CASCADE_GQA_ATTENTION ||
                       op.op == OpType::BIDIR_ATTENTION || op.op == OpType::QSA_ATTENTION) {
                attn_ops += 1;
                const size_t nh = static_cast<size_t>(std::max(1, dec_shapes[i].n_head));
                const size_t hd = static_cast<size_t>(std::max(1, dec_shapes[i].head_dim));
                attn_act_bytes += 2ULL * nh * hd * sizeof(float);
            }
        }

        bool lmhead_argmax_fused = false;
        if (!decode_plan.step_meta.empty()) {
            const auto& last_m = decode_plan.step_meta.back();
            lmhead_argmax_fused = (last_m.kernel_variant == "fused_lmhead_argmax") && !has_logit_softcap;
        }

        for (size_t si = 0; si < dec_plan.size(); ++si) {
            const auto& st = dec_plan[si];
            if (st.kind == FusedStepKind::SingleOp && st.op_begin < static_cast<int>(dec_ops.size())) {
                const auto& op = dec_ops[static_cast<size_t>(st.op_begin)];
                if (op.op == OpType::RMS_NORM || op.op == OpType::LAYER_NORM) {
                    standalone_norms += 1;
                    const size_t dim = static_cast<size_t>(std::max(1, dec_shapes[static_cast<size_t>(st.op_begin)].out_dim));
                    // Read activation + read norm weight + write normalized activation (FP32)
                    norm_dram_bytes += 3ULL * dim * sizeof(float);
                } else if (op.op == OpType::ROPE_NEOX || op.op == OpType::CACHE_APPEND || op.op == OpType::CACHE_RING) {
                    rope_cache_steps += 1;
                    const size_t dim = static_cast<size_t>(std::max(1, dec_shapes[static_cast<size_t>(st.op_begin)].out_dim));
                    attn_act_bytes += 2ULL * dim * sizeof(float);
                }
            } else if (st.kind == FusedStepKind::FusedRopeCache) {
                rope_cache_steps += 1;
            }
        }

        size_t logit_extra_bytes    = 0;
        int    logit_extra_launches = 0;
        if (n_vocab >= 65536 || has_logit_softcap) {
            const size_t v = static_cast<size_t>(std::max(0, n_vocab));
            if (has_logit_softcap) {
                // Unfused LMHead -> LOGIT_SOFTCAP -> argmax: 3 * n_vocab * 4B extra global DRAM traffic
                logit_extra_bytes    = 3ULL * v * sizeof(float);
                logit_extra_launches = 2;
            } else if (!lmhead_argmax_fused) {
                // Unfused LMHead -> argmax: write + read logits
                logit_extra_bytes    = 2ULL * v * sizeof(float);
                logit_extra_launches = 1;
            }
        }

        const int affected_non_matmul = (logit_extra_bytes > 0 ? (has_logit_softcap ? 2 : 1) : 0) +
                                        standalone_norms + attn_ops + rope_cache_steps;
        if (affected_non_matmul > 0) {
            const double logit_loss_us = static_cast<double>(logit_extra_bytes) / bw_b_us +
                                         static_cast<double>(logit_extra_launches) * launch_us;
            const double norm_loss_us  = static_cast<double>(norm_dram_bytes) / bw_b_us +
                                         static_cast<double>(standalone_norms) * launch_us;
            const double attn_loss_us  = static_cast<double>(attn_act_bytes) / bw_b_us +
                                         static_cast<double>(attn_ops + rope_cache_steps) * launch_us;
            const int n_layer = std::max(1, eff_cfg.get_int("n_layer", 1));

            BottleneckDiagnostic d;
            d.category            = "NON_MATMUL_LOGITS_NORM_ATTN";
            d.phase               = "decode";
            d.tunable_by_schedule = false;
            d.affected_ops        = affected_non_matmul;
            d.estimated_loss_us   = logit_loss_us + norm_loss_us + attn_loss_us;

            std::ostringstream sum;
            sum << std::fixed << std::setprecision(2);
            if (logit_extra_bytes > 0) {
                sum << "Large-vocab logits (n_vocab=" << n_vocab
                    << (has_logit_softcap ? ", unfused LOGIT_SOFTCAP+argmax: 3*n_vocab*4B=" : ", unfused argmax: 2*n_vocab*4B=")
                    << fmt_mem(logit_extra_bytes) << "/tok, +" << logit_loss_us << " us); ";
            }
            sum << total_norms << " RMS/LayerNorm op(s) (" << standalone_norms << " standalone, "
                << (static_cast<double>(total_norms) / static_cast<double>(n_layer)) << "/layer, +"
                << norm_loss_us << " us); "
                << attn_ops << " Attention + " << rope_cache_steps << " RoPE/KV steps (KV read="
                << fmt_mem(wall.kv_read_bytes_per_tok) << "/tok @ ctx=" << std::max(1, opts.decode_ctx)
                << ", non-matmul overhead=+" << attn_loss_us << " us).";
            d.summary = sum.str();
            d.code_optimization_hint =
                "Fuse LMHead + optional LOGIT_SOFTCAP + stage-1 argmax in registers (eliminates 3*n_vocab*4B "
                "global DRAM logits traffic), fuse sandwich RMS_NORM into residual/linear epilogues, and use "
                "fused RoPE+KV-cache + paged Flash-Decoding.";
            diags.push_back(std::move(d));
        }
    }

    // ------------------------------------------------------------------------
    // 7. KERNEL_LAUNCH_SYNC_FLOOR (tunable_by_schedule = false, decode)
    // ------------------------------------------------------------------------
    if (!dec_plan.empty()) {
        const int    steps          = static_cast<int>(dec_plan.size());
        const double raw_launch_us  = static_cast<double>(steps) * launch_us;
        const bool   has_graph_mode = tc.supports_cuda_graph || (hw.primary.backend_id == "mlx");
        const double floor_us       = has_graph_mode
                                          ? std::min(raw_launch_us, std::max(12.0, 0.15 * raw_launch_us))
                                          : raw_launch_us;

        BottleneckDiagnostic d;
        d.category            = "KERNEL_LAUNCH_SYNC_FLOOR";
        d.phase               = "decode";
        d.tunable_by_schedule = false;
        d.affected_ops        = steps;
        d.estimated_loss_us   = floor_us;

        std::ostringstream sum;
        sum << std::fixed << std::setprecision(2);
        if (!has_graph_mode) {
            sum << "CUDA Graph / single-encoder batching unavailable: " << steps << " decode steps x "
                << launch_us << " us/launch = " << floor_us << " us/tok residual launch+sync floor.";
        } else {
            sum << "Residual graph-replay & host-device sync floor across " << steps
                << " decode steps: ~" << floor_us << " us/tok with graph/single-encoder batching "
                << "(unbatched launch floor would be " << raw_launch_us << " us/tok at "
                << launch_us << " us/launch).";
        }
        d.summary = sum.str();
        d.code_optimization_hint =
            has_graph_mode
                ? "Maintain full steady-state CUDA Graph / single Metal encoder capture with zero mid-step host "
                  "syncs and batch multi-step greedy decode."
                : (is_gpu
                       ? "Implement CUDA Graph / command-buffer capture for steady-state decode and fuse remaining "
                         "single-op steps to reduce total kernel launches."
                       : "Fuse adjacent elementwise/norm/projection steps and keep steady-state decode on persistent "
                         "worker threads to minimize thread-barrier overhead.");
        diags.push_back(std::move(d));
    }

    // ------------------------------------------------------------------------
    // 8. HARDWARE_ROOFLINE_RIDGE_BOUND (tunable_by_schedule = false, prefill)
    // ------------------------------------------------------------------------
    if (peak_tf > 1e-3 && sust_bw > 1e-3) {
        const double ridge_ai = (peak_tf * 1e3) / sust_bw; // FLOPs/Byte = (TFLOP/s * 1e3) / (GB/s)
        const double n_layer  = static_cast<double>(std::max(1, eff_cfg.get_int("n_layer", 1)));
        const double n_head   = static_cast<double>(std::max(1, eff_cfg.get_int("n_head", 1)));
        const double hd       = static_cast<double>(std::max(
            1, eff_cfg.get_int("head_dim", eff_cfg.get_int("n_embd", 64) / std::max(1, eff_cfg.get_int("n_head", 1)))));
        const double prefill_attn_fl_per_tok = 2.0 * n_layer * n_head * hd * static_cast<double>(prefill_L);
        const double prefill_fl_total = (wall.flops_per_tok + prefill_attn_fl_per_tok) * static_cast<double>(prefill_L);

        // Estimate physical prefill bytes = weights + state + per-token FP16 activation/KV traffic
        size_t prefill_act_b_per_tok = 0;
        for (size_t i = 0; i < pre_ops.size(); ++i) {
            if (slice_op >= 0 && static_cast<int>(i) >= slice_op) continue;
            if (pre_ops[i].op == OpType::LINEAR) {
                prefill_act_b_per_tok += static_cast<size_t>(std::max(0, pre_shapes[i].in0_dim) +
                                                             std::max(0, pre_shapes[i].out_dim)) * 2ULL;
            }
        }
        const double prefill_bytes_total =
            static_cast<double>(wall.active_weight_bytes_per_tok + wall.state_rw_bytes_per_tok) +
            static_cast<double>(prefill_L) * static_cast<double>(prefill_act_b_per_tok);
        const double prefill_ai = (prefill_bytes_total > 1.0) ? (prefill_fl_total / prefill_bytes_total) : 0.0;
        const double l_ridge    = (wall.arithmetic_intensity_decode > 1e-6)
                                      ? (ridge_ai / wall.arithmetic_intensity_decode)
                                      : 0.0;
        const bool bw_bound     = (prefill_ai < ridge_ai);

        BottleneckDiagnostic d;
        d.category            = "HARDWARE_ROOFLINE_RIDGE_BOUND";
        d.phase               = "prefill";
        d.tunable_by_schedule = false;
        d.affected_ops        = static_cast<int>(pre_ops.size());
        d.estimated_loss_us   = 0.0; // Physical roofline ceiling itself (0 us below wall)

        std::ostringstream sum;
        sum << std::fixed << std::setprecision(1);
        sum << "Hardware ridge point = " << ridge_ai << " FLOPs/Byte (" << peak_tf << " TFLOPS / "
            << sust_bw << " GB/s); Prefill (L=" << prefill_L << ") arithmetic intensity = "
            << prefill_ai << " FLOPs/Byte -> ";
        if (bw_bound) {
            const double max_cmp_pct = (ridge_ai > 1e-6) ? (100.0 * prefill_ai / ridge_ai) : 0.0;
            sum << "BELOW ridge (MEMORY-BANDWIDTH-BOUND; compute utilization physically capped at <="
                << max_cmp_pct << "% of peak until L >= ~" << l_ridge << " tokens).";
        } else {
            sum << "AT/ABOVE ridge (COMPUTE-BOUND; throughput physically capped by " << peak_tf
                << " TFLOPS compute ceiling, ridge reached around L ~" << l_ridge << " tokens).";
        }
        d.summary = sum.str();
        d.code_optimization_hint =
            bw_bound
                ? "Physical DRAM bandwidth ceiling at current prefill_len: increase batch/prompt length past L_ridge "
                  "(~continuous batching / ragged prefill) or use tighter weight quantization to raise arithmetic intensity."
                : "Physical compute ceiling reached: only higher-throughput hardware precision (FP16/BF16/INT8/FP8 "
                  "TensorCore/NAX) or reduced FLOPs (speculative/sparse/MoE) can raise throughput further.";
        diags.push_back(std::move(d));
    }

    // Normalize gap_share_pct across diagnosed below-wall losses and sort descending by estimated_loss_us
    double total_loss_us = 0.0;
    for (const auto& d : diags) {
        if (d.estimated_loss_us > 0.0) total_loss_us += d.estimated_loss_us;
    }
    for (auto& d : diags) {
        d.gap_share_pct = (total_loss_us > 1e-9 && d.estimated_loss_us > 0.0)
                              ? (100.0 * d.estimated_loss_us / total_loss_us)
                              : 0.0;
    }
    std::sort(diags.begin(), diags.end(), [](const BottleneckDiagnostic& a, const BottleneckDiagnostic& b) {
        if (std::fabs(a.estimated_loss_us - b.estimated_loss_us) > 1e-6) {
            return a.estimated_loss_us > b.estimated_loss_us;
        }
        if (a.tunable_by_schedule != b.tunable_by_schedule) {
            return !a.tunable_by_schedule;
        }
        return a.category < b.category;
    });

    return diags;
}

} // namespace

// ============================================================================
// Shared-Weight Equivalence Class Analysis
// ============================================================================
std::vector<SharedWeightClass> analyze_shared_weight_classes(const ModelIR&        ir,
                                                             const TensorShapeMap& weight_shapes) {
    struct Accum {
        std::vector<int> op_indices;
        std::set<int>    layers;
    };
    std::unordered_map<std::string, Accum> by_weight;
    const auto logical_layers = infer_logical_op_layers(ir.ops);

    std::vector<std::string> op_ws;
    for (int i = 0; i < static_cast<int>(ir.ops.size()); ++i) {
        collect_op_weights(ir.ops[static_cast<size_t>(i)], weight_shapes, op_ws);
        for (const auto& wn : op_ws) {
            auto& acc = by_weight[wn];
            if (acc.op_indices.empty() || acc.op_indices.back() != i) {
                acc.op_indices.push_back(i);
            }
            const int l = logical_layers[static_cast<size_t>(i)];
            if (l >= 0) acc.layers.insert(l);
        }
    }

    std::vector<SharedWeightClass> classes;
    for (auto& [wname, acc] : by_weight) {
        const int reuse = static_cast<int>(acc.op_indices.size());
        if (reuse < 2) continue;
        SharedWeightClass sw;
        sw.weight_name   = wname;
        sw.reuse_count   = reuse;
        sw.layer_indices.assign(acc.layers.begin(), acc.layers.end());
        sw.op_indices    = std::move(acc.op_indices);
        if (const auto* sh = lookup_shape(weight_shapes, wname)) {
            sw.byte_size = sh->byte_size();
            sw.dtype     = sh->dtype;
        }
        const double mb = std::max(1e-3, static_cast<double>(sw.byte_size) / (1024.0 * 1024.0));
        sw.utility_density = static_cast<double>(reuse) / mb;
        classes.push_back(std::move(sw));
    }

    std::sort(classes.begin(), classes.end(), [](const SharedWeightClass& a, const SharedWeightClass& b) {
        if (a.reuse_count != b.reuse_count) return a.reuse_count > b.reuse_count;
        if (a.byte_size != b.byte_size)     return a.byte_size > b.byte_size;
        return a.weight_name < b.weight_name;
    });
    return classes;
}

// ============================================================================
// Exact Per-Layer Memory Accounting (Unique New Weights + KV Cache + Workspace)
// ============================================================================
std::vector<LayerMemoryAccounting> compute_layer_memory_accounting(const CompiledIR&        compiled,
                                                                   const ModelConfig&       /*cfg*/,
                                                                   const TensorShapeMap&    weight_shapes,
                                                                   const AotCompileOptions& opts) {
    const auto& ops           = compiled.ir.ops;
    const int   N             = static_cast<int>(ops.size());
    const auto  logical_layer = infer_logical_op_layers(ops);
    const DType eff_kv_dtype  = opts.overrides.kv_dtype_override.value_or(opts.kv_dtype);
    const int   concurrency   = std::max(1, opts.multithread ? opts.server_concurrency : 1);
    const int   max_ctx       = std::max(1, opts.max_ctx);
    const int   ws_tokens     = std::max(1, (opts.overrides.prefill_chunk_size > 0)
                                                ? opts.overrides.prefill_chunk_size
                                                : opts.prefill_len);

    // Group contiguous spans by logical layer (-1 prelude, 0..L-1 layers, -2 epilogue)
    struct Span {
        int layer_idx = -1;
        int begin     = 0;
        int end       = 0;
    };
    std::vector<Span> spans;
    int i = 0;
    bool seen_positive_layer = false;
    while (i < N) {
        int l = logical_layer[static_cast<size_t>(i)];
        if (l >= 0) seen_positive_layer = true;
        const int tag = (l < 0 && seen_positive_layer) ? -2 : l;
        int j = i + 1;
        while (j < N) {
            int lj = logical_layer[static_cast<size_t>(j)];
            int tj = (lj < 0 && seen_positive_layer) ? -2 : lj;
            if (tj != tag) break;
            ++j;
        }
        spans.push_back({l, i, j});
        i = j;
    }

    std::unordered_set<std::string> seen_weights_global;
    std::vector<LayerMemoryAccounting> out;
    out.reserve(spans.size());

    std::vector<std::string> op_ws;
    std::vector<std::string> op_cs;
    for (const auto& sp : spans) {
        LayerMemoryAccounting lm;
        lm.layer_idx = sp.layer_idx;
        lm.op_begin  = sp.begin;
        lm.op_end    = sp.end;

        std::unordered_set<std::string> seen_in_this_layer;
        int max_feat_dim = 0;

        for (int k = sp.begin; k < sp.end; ++k) {
            const auto& op = ops[static_cast<size_t>(k)];
            if (static_cast<size_t>(k) < compiled.op_shapes.size()) {
                const auto& sh = compiled.op_shapes[static_cast<size_t>(k)];
                max_feat_dim = std::max({max_feat_dim, sh.in0_dim, sh.out_dim});
            }

            collect_op_weights(op, weight_shapes, op_ws);
            for (const auto& wn : op_ws) {
                const size_t wb = lookup_shape(weight_shapes, wn) ? lookup_shape(weight_shapes, wn)->byte_size() : 0;
                if (seen_in_this_layer.insert(wn).second) {
                    lm.total_ref_weight_bytes += wb;
                }
                if (seen_weights_global.insert(wn).second) {
                    lm.unique_new_weight_bytes += wb;
                }
            }

            collect_op_caches(op, op_cs);
            for (const auto& cn : op_cs) {
                if (const auto* rc = compiled.find_cache(cn)) {
                    const DType cdt = (rc->mode == CacheMode::Append || rc->mode == CacheMode::Ring)
                                          ? eff_kv_dtype
                                          : rc->dtype;
                    int eff_len = max_ctx;
                    if (rc->mode == CacheMode::Ring) {
                        const int rlen = (op.attr.ring_len > 0) ? op.attr.ring_len : rc->length;
                        eff_len = std::min(max_ctx, std::max(1, rlen));
                    } else if (rc->mode == CacheMode::Set) {
                        eff_len = std::max(1, rc->length);
                    }
                    const size_t elems = static_cast<size_t>(concurrency) *
                                         static_cast<size_t>(eff_len) *
                                         static_cast<size_t>(std::max(1, rc->feature_dim));
                    lm.kv_cache_bytes += dtype_nbytes(cdt, elems);
                }
            }
        }

        // Epilogue (after prefill slice) runs on 1 token; earlier layers allocate workspace for ws_tokens
        const int eff_ws_tok = (compiled.prefill_last_token_slice_op >= 0 && sp.begin >= compiled.prefill_last_token_slice_op)
                                   ? 1
                                   : ws_tokens;
        lm.activation_workspace = static_cast<size_t>(std::max(1, max_feat_dim)) *
                                  static_cast<size_t>(eff_ws_tok) * sizeof(float) * 2ULL;
        out.push_back(lm);
    }
    return out;
}

// Universal discrete-GPU L=512 prefill workspace, activation/attention scratch, FP16 dequant tile,
// and runtime/BLAS context reserve (safe floor >= 384 MiB on discrete GPUs).
// Prevents `--mode gpu-cpu` from over-packing a discrete GPU and hitting L=512 scratch OOM.
size_t estimate_discrete_gpu_prefill_reserve_bytes(const ModelConfig&    cfg,
                                                   const CompiledIR&     compiled,
                                                   const TensorShapeMap& weight_shapes,
                                                   int                   prefill_len_hint) {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    const int n_embd   = std::max(1, cfg.get_int("n_embd", 0));
    const int n_ff     = std::max(n_embd, cfg.get_int("n_ff", n_embd * 4));
    const int n_head   = std::max(1, cfg.get_int("n_head", 1));
    int       head_dim = cfg.get_int("head_dim", 0);
    if (head_dim <= 0) {
        head_dim = std::max(1, n_embd / n_head);
    }
    const int n_vocab = std::max(0, cfg.get_int("n_vocab", 0));

    // Always protect at least L=512 prefill scratch (or prefill_len_hint if larger, capped at 2048 chunk).
    const size_t L_guard = static_cast<size_t>(std::clamp(std::max(512, prefill_len_hint), 512, 2048));

    // 1. Liveness-aliased FP32 activation slot buffers (phys_bufs_):
    size_t act_elems_per_tok = 0;
    for (int d : compiled.phys_buf_dims) {
        if (n_vocab > 0 && d >= n_vocab && compiled.prefill_last_token_slice_op >= 0) continue;
        act_elems_per_tok += static_cast<size_t>(std::max(0, d));
    }
    const size_t min_act_elems = static_cast<size_t>(4) * static_cast<size_t>(n_embd) +
                                 static_cast<size_t>(2) * static_cast<size_t>(n_ff);
    act_elems_per_tok = std::max(act_elems_per_tok, min_act_elems);
    const size_t act_buf_bytes = act_elems_per_tok * L_guard * sizeof(float);

    // 2. Q8_1 quantized activation scratch (d_act_qs_ + d_act_d_) + post-slice logits buffer (1 tok):
    const size_t max_hidden_dim = static_cast<size_t>(std::max({n_embd, n_ff, n_head * head_dim}));
    const size_t q8_act_bytes   = L_guard * max_hidden_dim * 2ULL;
    const size_t logits_bytes   = static_cast<size_t>(n_vocab) * sizeof(float);

    // 3. Prefill GQA/FlashAttention workspace (Q/O FP32/FP16 tiles + online softmax/LSE scratch):
    const size_t attn_scratch_bytes =
        L_guard * static_cast<size_t>(n_head) * static_cast<size_t>(head_dim) * sizeof(float) * 2ULL +
        static_cast<size_t>(n_head) * L_guard * 64ULL * sizeof(float);

    // 4. FP16 dequant tile budget (2-stream ping-pong dequant tiles, capped at 128 MiB) + runtime/BLAS context:
    size_t max_layer_2d_elems = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff);
    for (const auto& [wname, sh] : weight_shapes) {
        if (wname == "token_embd.weight" ||
            wname == "output.weight" ||
            wname == "per_layer_token_embd.weight") {
            continue;
        }
        if (sh.dims.size() >= 2) {
            max_layer_2d_elems = std::max(max_layer_2d_elems, static_cast<size_t>(sh.numel()));
        }
    }
    const size_t dequant_tile_bytes = std::min<size_t>(max_layer_2d_elems * sizeof(uint16_t), 128ULL * kMiB);
    const size_t runtime_blas_bytes = 224ULL * kMiB; // Driver/CUDA/HIP context + BLAS workspace + fragmentation

    const size_t dynamic_reserve =
        act_buf_bytes + q8_act_bytes + logits_bytes + attn_scratch_bytes + dequant_tile_bytes + runtime_blas_bytes;

    // Safe floor >= 384 MiB on discrete GPUs, aligned up to 16 MiB
    constexpr size_t kDiscreteFloor = 384ULL * kMiB;
    const size_t raw = std::max(kDiscreteFloor, dynamic_reserve);
    return ((raw + (16ULL * kMiB - 1ULL)) / (16ULL * kMiB)) * (16ULL * kMiB);
}

void derive_artifact_output_paths(const std::string&        base_or_out_path,
                                  CompileMode               mode,
                                  int                       num_slaves,
                                  std::string&              out_master_path,
                                  std::vector<std::string>& out_slave_paths) {
    out_slave_paths.clear();
    std::string base = base_or_out_path.empty() ? "model" : base_or_out_path;
    if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".llmooc") == 0) {
        base.resize(base.size() - 7);
    }
    if (base.size() >= 7 && base.compare(base.size() - 7, 7, "-master") == 0) {
        base.resize(base.size() - 7);
    }

    if (mode == CompileMode::SingleGpu) {
        out_master_path = base + ".llmooc";
        return;
    }
    out_master_path = base + "-master.llmooc";
    if (mode == CompileMode::GpuCpu) {
        out_slave_paths.push_back(base + "-gpu-slave.llmooc");
        out_slave_paths.push_back(base + "-cpu-slave.llmooc");
        return;
    }
    const int K = std::max(2, num_slaves);
    for (int k = 0; k < K; ++k) {
        out_slave_paths.push_back(base + "-slave-" + std::to_string(k) + ".llmooc");
    }
}

// ============================================================================
// Two-Level Model+Hardware-Aware Constrained DAG DP Compiler
// ============================================================================
namespace {

// 依据设备实测调优缓存为阶段计划写入 kernel_choices，并同步 step_meta.kernel_variant（便于 `llmoo info` 诊断）
void annotate_phase_plan_kernels(CompiledPhasePlan& plan, const ProbedDeviceProfile& dev) {
    if (dev.target_caps.kernel_catalog.empty()) return;
    const int n = apply_kernel_selection_from_cache(plan.compiled, dev.backend_id, dev.target_caps, dev.hw_spec);
    if (n <= 0) return;
    const int M = std::max(1, plan.nominal_tokens);
    for (size_t si = 0; si < plan.compiled.exec_plan.size() && si < plan.step_meta.size(); ++si) {
        if (const std::string* id = plan.compiled.exec_plan[si].kernel_for(M)) {
            plan.step_meta[si].kernel_variant = *id;
        }
    }
}

} // namespace

bool compile_aot_graph(const ModelIR&               raw_ir,
                       const ModelConfig&           cfg,
                       const TensorShapeMap&        weight_shapes,
                       const ProbedHardwareProfile& hw,
                       const AotCompileOptions&     opts,
                       AotCompileResult&            out_result,
                       const DpFeedbackProfile*     feedback,
                       const ModelManifest*         manifest_hint,
                       std::string*                 out_err) {
    out_result = AotCompileResult{};

    ModelConfig eff_cfg = cfg;
    if (opts.max_ctx > 0) eff_cfg.set("n_ctx", opts.max_ctx);
    ArchRegistry::apply_ir_config(raw_ir, eff_cfg);

    // Base front-end IR lowering & static shape propagation
    CompiledIR base_compiled;
    std::string ir_err;
    if (!compile_ir(raw_ir, eff_cfg, weight_shapes, hw.primary.target_caps, base_compiled, &ir_err)) {
        if (out_err) *out_err = "AOT front-end IR lowering failed: " + ir_err;
        return false;
    }

    const auto& ops            = base_compiled.ir.ops;
    const int   N              = static_cast<int>(ops.size());
    const auto  logical_layers = infer_logical_op_layers(ops);

    // 1. Level-1 DP: Separate Prefill and Decode optimal phase execution plans!
    CompiledPhasePlan prefill_plan = solve_phase_hyperedge_dp(
        /*is_prefill=*/true, base_compiled, weight_shapes, logical_layers, hw.primary, opts, feedback);
    CompiledPhasePlan decode_plan = solve_phase_hyperedge_dp(
        /*is_prefill=*/false, base_compiled, weight_shapes, logical_layers, hw.primary, opts, feedback);

    // 1b. Pass 7: per-platform kernel selection from measured autotune cache (no-op when absent)
    annotate_phase_plan_kernels(prefill_plan, hw.primary);
    annotate_phase_plan_kernels(decode_plan, hw.primary);

    // 2. Shared-Weight Equivalence Classes & Exact Per-Layer Memory Accounting
    auto shared_classes = analyze_shared_weight_classes(base_compiled.ir, weight_shapes);
    out_result.layer_memory = compute_layer_memory_accounting(decode_plan.compiled, eff_cfg, weight_shapes, opts);

    // Precompute per-op decode & prefill latencies on GPU vs CPU for Level-2 Partition DP
    std::vector<double> op_gpu_dec_us(static_cast<size_t>(N), 0.0);
    std::vector<double> op_gpu_pre_us(static_cast<size_t>(N), 0.0);
    for (const auto& sm : decode_plan.step_meta) {
        const int span = std::max(1, sm.op_end - sm.op_begin);
        for (int k = sm.op_begin; k < sm.op_end && k < N; ++k) {
            op_gpu_dec_us[static_cast<size_t>(k)] = sm.estimated_latency_us / span;
        }
    }
    for (const auto& sm : prefill_plan.step_meta) {
        const int span = std::max(1, sm.op_end - sm.op_begin);
        for (int k = sm.op_begin; k < sm.op_end && k < N; ++k) {
            op_gpu_pre_us[static_cast<size_t>(k)] = sm.estimated_latency_us / span;
        }
    }

    ProbedDeviceProfile cpu_dev = hw.cpu.backend_id.empty() ? hw.primary : hw.cpu;
    CompiledPhasePlan cpu_decode_plan = solve_phase_hyperedge_dp(
        /*is_prefill=*/false, base_compiled, weight_shapes, logical_layers, cpu_dev, opts, nullptr);
    CompiledPhasePlan cpu_prefill_plan = solve_phase_hyperedge_dp(
        /*is_prefill=*/true, base_compiled, weight_shapes, logical_layers, cpu_dev, opts, nullptr);
    annotate_phase_plan_kernels(cpu_decode_plan, cpu_dev);
    annotate_phase_plan_kernels(cpu_prefill_plan, cpu_dev);

    // In GpuCpu mode, ensure primary accelerator is modeled strictly faster than CPU fallback
    // even when unit-tested on a CPU-only machine with synthetic VRAM budgets!
    const double accel_speedup_guard =
        (hw.primary.backend_id == cpu_dev.backend_id &&
         hw.primary.measured_read_bw_gbps <= cpu_dev.measured_read_bw_gbps * 1.05)
            ? 3.0
            : 1.0;

    std::vector<double> op_cpu_dec_us(static_cast<size_t>(N), 0.0);
    std::vector<double> op_cpu_pre_us(static_cast<size_t>(N), 0.0);
    for (const auto& sm : cpu_decode_plan.step_meta) {
        const int span = std::max(1, sm.op_end - sm.op_begin);
        for (int k = sm.op_begin; k < sm.op_end && k < N; ++k) {
            op_cpu_dec_us[static_cast<size_t>(k)] = (sm.estimated_latency_us * accel_speedup_guard) / span;
        }
    }
    for (const auto& sm : cpu_prefill_plan.step_meta) {
        const int span = std::max(1, sm.op_end - sm.op_begin);
        for (int k = sm.op_begin; k < sm.op_end && k < N; ++k) {
            op_cpu_pre_us[static_cast<size_t>(k)] = (sm.estimated_latency_us * accel_speedup_guard) / span;
        }
    }

    // Compute exact memory footprint of an arbitrary set of op intervals on one device
    const DType eff_kv_dtype = opts.overrides.kv_dtype_override.value_or(opts.kv_dtype);
    const int   concurrency  = std::max(1, opts.multithread ? opts.server_concurrency : 1);
    const int   max_ctx      = std::max(1, opts.max_ctx);
    const int   ws_tokens    = std::max(1, (opts.overrides.prefill_chunk_size > 0)
                                               ? opts.overrides.prefill_chunk_size
                                               : opts.prefill_len);

    struct IntervalFootprint {
        std::vector<std::string> weights;
        std::vector<std::string> caches;
        size_t                   weight_bytes    = 0;
        size_t                   kv_cache_bytes  = 0;
        size_t                   workspace_bytes = 0;
        int                      layer_begin     = -1;
        int                      layer_end       = -1;
        int                      layer_count     = 0;
        size_t total_bytes() const noexcept { return weight_bytes + kv_cache_bytes + workspace_bytes; }
    };

    auto compute_intervals_footprint = [&](const std::vector<std::pair<int, int>>& intervals) -> IntervalFootprint {
        IntervalFootprint fp;
        std::set<std::string> wset;
        std::set<std::string> cset;
        std::set<int>         lset;
        int max_dim = 0;

        std::vector<std::string> op_ws;
        std::vector<std::string> op_cs;
        for (const auto& [b, e] : intervals) {
            for (int k = b; k < e; ++k) {
                const auto& op = ops[static_cast<size_t>(k)];
                const int l    = logical_layers[static_cast<size_t>(k)];
                if (l >= 0) lset.insert(l);
                if (static_cast<size_t>(k) < base_compiled.op_shapes.size()) {
                    const auto& sh = base_compiled.op_shapes[static_cast<size_t>(k)];
                    max_dim = std::max({max_dim, sh.in0_dim, sh.out_dim});
                }
                collect_op_weights(op, weight_shapes, op_ws);
                for (const auto& wn : op_ws) wset.insert(wn);

                collect_op_caches(op, op_cs);
                for (const auto& cn : op_cs) {
                    cset.insert(cn);
                    if (const auto* rc = base_compiled.find_cache(cn)) {
                        const DType cdt = (rc->mode == CacheMode::Append || rc->mode == CacheMode::Ring)
                                              ? eff_kv_dtype
                                              : rc->dtype;
                        int eff_len = max_ctx;
                        if (rc->mode == CacheMode::Ring) {
                            const int rlen = (op.attr.ring_len > 0) ? op.attr.ring_len : rc->length;
                            eff_len = std::min(max_ctx, std::max(1, rlen));
                        } else if (rc->mode == CacheMode::Set) {
                            eff_len = std::max(1, rc->length);
                        }
                        const size_t elems = static_cast<size_t>(concurrency) *
                                             static_cast<size_t>(eff_len) *
                                             static_cast<size_t>(std::max(1, rc->feature_dim));
                        fp.kv_cache_bytes += dtype_nbytes(cdt, elems);
                    }
                }
            }
        }
        for (const auto& wn : wset) {
            if (const auto* sh = lookup_shape(weight_shapes, wn)) {
                fp.weight_bytes += sh->byte_size();
            }
        }
        fp.weights.assign(wset.begin(), wset.end());
        fp.caches.assign(cset.begin(), cset.end());
        if (!lset.empty()) {
            fp.layer_begin = *lset.begin();
            fp.layer_end   = *lset.rbegin();
            fp.layer_count = static_cast<int>(lset.size());
        }
        if (!intervals.empty() && max_dim > 0) {
            fp.workspace_bytes = static_cast<size_t>(max_dim) * static_cast<size_t>(ws_tokens) * sizeof(float) * 2ULL;
        }
        return fp;
    };

    const IntervalFootprint full_fp = compute_intervals_footprint({{0, N}});

    // Usable VRAM calculation per A1 Policy:
    //   usable_vram = min(vram_budget_if_set, free_vram - eff_vram_reserve)
    // On discrete GPUs in GpuCpu mode, enforce a realistic universal L=512 prefill workspace,
    // activation/attention scratch, FP16 dequant tile, and driver/BLAS reserve (floor >= 384 MiB)
    // unless an explicit manual budget explicitly sets vram_safety_reserve_bytes == 0.
    size_t eff_vram_reserve = opts.vram_safety_reserve_bytes;
    if (!hw.primary.is_unified_memory && opts.mode == CompileMode::GpuCpu &&
        (opts.vram_safety_reserve_bytes > 0 || opts.vram_budget_bytes == 0)) {
        const size_t prefill_ws_reserve = estimate_discrete_gpu_prefill_reserve_bytes(
            eff_cfg, base_compiled, weight_shapes, ws_tokens);
        eff_vram_reserve = std::max(eff_vram_reserve, prefill_ws_reserve);
    }

    size_t free_after_reserve = 0;
    if (hw.primary.free_vram_bytes > eff_vram_reserve) {
        free_after_reserve = hw.primary.free_vram_bytes - eff_vram_reserve;
    } else {
        free_after_reserve = hw.primary.free_vram_bytes;
    }
    size_t usable_vram = free_after_reserve;
    if (opts.vram_budget_bytes > 0) {
        usable_vram = (free_after_reserve > 0) ? std::min(opts.vram_budget_bytes, free_after_reserve)
                                               : opts.vram_budget_bytes;
    }
    if (usable_vram == 0) {
        usable_vram = full_fp.total_bytes();
    }

    // Collect valid block/layer cut boundaries:
    // Every transformer block boundary (logical_layers[k-1] != logical_layers[k]) is ALWAYS a valid stage cut
    // (SlaveWorkerEngine::slice_core_plan automatically un-fuses a boundary FusedResidualNorm into SingleOps at the cut).
    std::vector<bool> inside_intra_layer_fused(static_cast<size_t>(N + 1), false);
    auto mark_intra_fused = [&](const CompiledIR& cir) {
        for (const auto& st : cir.exec_plan) {
            if (st.kind == FusedStepKind::FusedResidualNorm) continue; // safe to split across layer boundary
            for (int k = st.op_begin + 1; k < st.op_end; ++k) {
                if (logical_layers[static_cast<size_t>(k - 1)] == logical_layers[static_cast<size_t>(k)]) {
                    inside_intra_layer_fused[static_cast<size_t>(k)] = true;
                }
            }
        }
    };
    mark_intra_fused(prefill_plan.compiled);
    mark_intra_fused(decode_plan.compiled);

    std::vector<int> cuts;
    cuts.push_back(0);
    for (int k = 1; k < N; ++k) {
        if (logical_layers[static_cast<size_t>(k - 1)] != logical_layers[static_cast<size_t>(k)]) {
            cuts.push_back(k);
        }
    }
    if (cuts.back() != N) cuts.push_back(N);
    // If graph has no layer tags (e.g. flat MLP), allow all non-fused op boundaries
    if (cuts.size() <= 2 && N >= 2) {
        cuts.clear();
        for (int k = 0; k <= N; ++k) {
            if (!inside_intra_layer_fused[static_cast<size_t>(k)]) cuts.push_back(k);
        }
        if (cuts.back() != N) cuts.push_back(N);
    }

    LinkMetrics eff_link = hw.gpu_cpu_link;
    if (opts.mode == CompileMode::MultiMachine) {
        eff_link = !hw.tcp_loopback_link.samples.empty()
                       ? hw.tcp_loopback_link
                       : LinkMetrics{"slave-0", "slave-1", "tcp_socket", 35.0, 4.0, {}};
    } else if (eff_link.transport.empty()) {
        eff_link.transport      = hw.primary.is_unified_memory ? "zero_copy_unified" : "pinned_thread_shm";
        eff_link.latency_us     = hw.primary.is_unified_memory ? 0.5 : 3.0;
        eff_link.bandwidth_gbps = hw.primary.is_unified_memory ? 200.0 : 25.0;
    }
    if (feedback) {
        if (feedback->measured_link_latency_us > 0.0) eff_link.latency_us = feedback->measured_link_latency_us;
        if (feedback->measured_link_bandwidth_gbps > 0.0) eff_link.bandwidth_gbps = feedback->measured_link_bandwidth_gbps;
    }

    auto boundary_transfer_bytes = [&](int cut_op, int n_tok) -> size_t {
        if (cut_op <= 0 || cut_op >= N) return 0;
        if (hw.primary.is_unified_memory && opts.mode == CompileMode::GpuCpu) return 0; // copy_bytes = 0!
        const auto live = compute_live_slots_at_cut(ops, cut_op);
        size_t elems = 0;
        for (const auto& s : live) {
            auto it = base_compiled.slot_feature_dims.find(s);
            elems += static_cast<size_t>((it != base_compiled.slot_feature_dims.end() && it->second > 0) ? it->second : 1);
        }
        return elems * static_cast<size_t>(std::max(1, n_tok)) * sizeof(float);
    };

    const double single_gpu_dec_us = std::max(1e-3, std::accumulate(op_gpu_dec_us.begin(), op_gpu_dec_us.end(), 0.0));
    const double single_gpu_tps    = 1e6 / single_gpu_dec_us;

    MasterTopology topo;
    topo.partition_policy = "A1";
    topo.single_gpu_tps   = single_gpu_tps;
    topo.pipeline_tps     = single_gpu_tps;
    topo.transport.transport = (opts.mode == CompileMode::MultiMachine)
                                   ? "tcp_socket"
                                   : (hw.primary.is_unified_memory ? "zero_copy_unified" : "pinned_thread_shm");

    auto make_stage_spec = [&](const std::string& sid,
                               const std::string& backend_id,
                               const std::string& machine,
                               int op_b,
                               int op_e,
                               bool on_gpu) -> SlaveSpec {
        SlaveSpec ss;
        ss.slave_id       = sid;
        ss.backend_id     = backend_id;
        ss.target_machine = machine;
        ss.op_begin       = op_b;
        ss.op_end         = op_e;
        if (op_b < op_e) {
            const auto fp = compute_intervals_footprint({{op_b, op_e}});
            ss.layer_begin      = fp.layer_begin;
            ss.layer_end        = fp.layer_end;
            ss.assigned_weights = fp.weights;
            ss.assigned_caches  = fp.caches;
            ss.weight_bytes     = fp.weight_bytes;
            ss.kv_cache_bytes   = fp.kv_cache_bytes;
            ss.workspace_bytes  = fp.workspace_bytes;
            if (op_b > 0) ss.boundary_in_slots = compute_live_slots_at_cut(ops, op_b);
            if (op_e < N) ss.boundary_out_slots = compute_live_slots_at_cut(ops, op_e);
            else          ss.boundary_out_slots = {"logits"};
            for (int k = op_b; k < op_e; ++k) {
                ss.stage_decode_us  += on_gpu ? op_gpu_dec_us[static_cast<size_t>(k)] : op_cpu_dec_us[static_cast<size_t>(k)];
                ss.stage_prefill_us += on_gpu ? op_gpu_pre_us[static_cast<size_t>(k)] : op_cpu_pre_us[static_cast<size_t>(k)];
            }
        }
        return ss;
    };

    // 3. Level-2 Constrained Partition DP Execution
    size_t vram_used = full_fp.total_bytes();
    size_t ram_used  = 0;

    if (opts.mode == CompileMode::SingleGpu) {
        topo.is_split_active     = false;
        topo.gpu_layers          = full_fp.layer_count;
        topo.cpu_layers          = 0;
        topo.partition_rationale = "SingleGpu mode: 100% operators scheduled on primary backend.";
        for (auto& sw : shared_classes) sw.assigned_slave_id = "single";
        if (hw.primary.is_unified_memory) ram_used = vram_used;
    } else if (opts.mode == CompileMode::GpuCpu) {
        const bool is_unified      = hw.primary.is_unified_memory;
        const bool vram_overflow   = (!is_unified && full_fp.total_bytes() > usable_vram) ||
                                     (is_unified && opts.vram_budget_bytes > 0 && full_fp.total_bytes() > usable_vram);
        const int  forced_gpu_lyrs = opts.overrides.forced_gpu_layer_count;
        const bool has_pin_cpu     = std::any_of(opts.overrides.pinned_shared_weight_groups.begin(),
                                                 opts.overrides.pinned_shared_weight_groups.end(),
                                                 [](const auto& kv) { return kv.second == "cpu-slave"; });

        // Helper: solve optimal contiguous GPU interval [cuts[a], cuts[b]) subject to gpu_mem <= max_vram
        struct GpuIntervalChoice {
            int    cut_a           = 0;
            int    cut_b           = 0;
            double total_decode_us = 1e18;
            double pipeline_tps    = 0.0;
            size_t gpu_mem_bytes   = 0;
            bool   valid           = false;
        };

        auto solve_best_gpu_window = [&](size_t max_gpu_bytes, bool require_non_trivial_split) -> GpuIntervalChoice {
            const int M = static_cast<int>(cuts.size()) - 1;
            GpuIntervalChoice best;

            for (int a = 0; a <= M; ++a) {
                for (int b = a; b <= M; ++b) {
                    const int op_a = cuts[static_cast<size_t>(a)];
                    const int op_b = cuts[static_cast<size_t>(b)];
                    const bool is_all_gpu = (op_a == 0 && op_b == N);
                    const bool is_all_cpu = (op_a == op_b);
                    if (require_non_trivial_split && (is_all_gpu || is_all_cpu)) continue;

                    const auto gpu_fp = (op_a < op_b) ? compute_intervals_footprint({{op_a, op_b}}) : IntervalFootprint{};
                    if (gpu_fp.total_bytes() > max_gpu_bytes) continue;

                    if (forced_gpu_lyrs >= 0 && gpu_fp.layer_count != forced_gpu_lyrs) continue;

                    // Check pinned shared weight groups
                    bool pin_violated = false;
                    for (const auto& [wgrp, target_slave] : opts.overrides.pinned_shared_weight_groups) {
                        const bool in_gpu = std::binary_search(gpu_fp.weights.begin(), gpu_fp.weights.end(), wgrp);
                        if (target_slave == "gpu-slave" && !in_gpu) { pin_violated = true; break; }
                        if (target_slave == "cpu-slave" && in_gpu)  { pin_violated = true; break; }
                    }
                    if (pin_violated) continue;

                    double t_gpu = 0.0;
                    double t_cpu = 0.0;
                    for (int k = 0; k < N; ++k) {
                        if (k >= op_a && k < op_b) t_gpu += op_gpu_dec_us[static_cast<size_t>(k)];
                        else                       t_cpu += op_cpu_dec_us[static_cast<size_t>(k)];
                    }

                    double link_us = 0.0;
                    if (op_a > 0 && op_a < op_b) {
                        link_us += eff_link.estimate_transfer_us(boundary_transfer_bytes(op_a, 1));
                    }
                    if (op_b > op_a && op_b < N) {
                        link_us += eff_link.estimate_transfer_us(boundary_transfer_bytes(op_b, 1));
                    }

                    // Shared-weight co-location penalty: splitting a high-reuse weight class (e.g. reuse=9 across layers 4..12)
                    // across GPU and CPU wastes VRAM on duplicate weights and loses co-located accelerator utility!
                    double split_shared_penalty_us = 0.0;
                    for (const auto& sw : shared_classes) {
                        if (sw.reuse_count <= 2) continue; // Multi-layer shared block (reuse >= 3)
                        int uses_on_gpu = 0;
                        int uses_on_cpu = 0;
                        for (int oi : sw.op_indices) {
                            if (oi >= op_a && oi < op_b) ++uses_on_gpu;
                            else                         ++uses_on_cpu;
                        }
                        if (uses_on_gpu > 0 && uses_on_cpu > 0) {
                            split_shared_penalty_us += 25.0 * static_cast<double>(sw.reuse_count);
                        }
                    }

                    const double score_us = t_gpu + t_cpu + link_us + split_shared_penalty_us;

                    // Concurrent pipeline throughput across C requests (2-stage overlap when prefix/suffix split)
                    const int C = std::max(1, opts.multithread ? opts.server_concurrency : 1);
                    double pipe_tps = 1e6 / std::max(1e-3, t_gpu + t_cpu + link_us);
                    if (C > 1 && op_a == 0 && op_b > 0 && op_b < N) {
                        const double bottleneck_us = std::max(t_gpu + link_us * 0.5, t_cpu + link_us * 0.5);
                        const double fill_eff      = static_cast<double>(C) / static_cast<double>(C + 1);
                        pipe_tps = (1e6 / std::max(1e-3, bottleneck_us)) * fill_eff;
                    }

                    if (!best.valid || score_us < best.total_decode_us) {
                        best.valid           = true;
                        best.cut_a           = op_a;
                        best.cut_b           = op_b;
                        best.total_decode_us = score_us;
                        best.pipeline_tps    = pipe_tps;
                        best.gpu_mem_bytes   = gpu_fp.total_bytes();
                    }
                }
            }
            return best;
        };

        bool commit_split = false;
        GpuIntervalChoice chosen;

        if (forced_gpu_lyrs >= 0 || has_pin_cpu) {
            chosen = solve_best_gpu_window(usable_vram, /*require_non_trivial_split=*/false);
            if (!chosen.valid) chosen = solve_best_gpu_window( std::numeric_limits<size_t>::max(), false);
            commit_split = chosen.valid && !(chosen.cut_a == 0 && chosen.cut_b == N);
            topo.partition_rationale = "A1 Explicit ScheduleOverride (forced_gpu_layer_count / pinned_shared_weight_groups).";
        } else if (vram_overflow) {
            chosen = solve_best_gpu_window(usable_vram, /*require_non_trivial_split=*/true);
            if (!chosen.valid) {
                // Even 1 block exceeded usable_vram; fall back to all-CPU
                chosen.valid = true;
                chosen.cut_a = 0;
                chosen.cut_b = 0;
            }
            commit_split = true;
            std::ostringstream rat;
            rat << "A1 Discrete VRAM Overflow: model+KV+workspace (" << fmt_mem(full_fp.total_bytes())
                << ") > usable_vram (" << fmt_mem(usable_vram)
                << "); DP partitioned GPU window [" << chosen.cut_a << ", " << chosen.cut_b
                << ") (" << fmt_mem(chosen.gpu_mem_bytes) << ") maximizing shared-weight utility density.";
            topo.partition_rationale = rat.str();
        } else if (opts.force_split) {
            chosen = solve_best_gpu_window(usable_vram, /*require_non_trivial_split=*/true);
            commit_split = chosen.valid;
            topo.partition_rationale = "A1 Force-Split requested (force_split=true): DP selected minimum-latency GPU/CPU boundary.";
        } else if (opts.multithread && opts.server_concurrency > 1) {
            // Evaluate concurrent pipeline throughput across cut points
            GpuIntervalChoice best_pipe;
            const int M = static_cast<int>(cuts.size()) - 1;
            const int C = opts.server_concurrency;
            for (int b = 1; b < M; ++b) {
                const int cut_k = cuts[static_cast<size_t>(b)];
                const auto gpu_fp = compute_intervals_footprint({{0, cut_k}});
                if (!is_unified && gpu_fp.total_bytes() > usable_vram) continue;
                double t_gpu = 0.0, t_cpu = 0.0;
                for (int k = 0; k < cut_k; ++k) t_gpu += op_gpu_dec_us[static_cast<size_t>(k)];
                for (int k = cut_k; k < N; ++k) t_cpu += op_cpu_dec_us[static_cast<size_t>(k)];
                const double link_us = eff_link.estimate_transfer_us(boundary_transfer_bytes(cut_k, 1));
                const double stage_max = std::max(t_gpu + link_us * 0.5, t_cpu + link_us * 0.5);
                const double pipe_tps  = (1e6 / std::max(1e-3, stage_max)) * (static_cast<double>(C) / static_cast<double>(C + 1));
                if (!best_pipe.valid || pipe_tps > best_pipe.pipeline_tps) {
                    best_pipe.valid         = true;
                    best_pipe.cut_a         = 0;
                    best_pipe.cut_b         = cut_k;
                    best_pipe.pipeline_tps  = pipe_tps;
                    best_pipe.gpu_mem_bytes = gpu_fp.total_bytes();
                }
            }
            if (best_pipe.valid && best_pipe.pipeline_tps > 1.03 * single_gpu_tps) {
                chosen       = best_pipe;
                commit_split = true;
                topo.pipeline_tps = best_pipe.pipeline_tps;
                std::ostringstream rat;
                rat << std::fixed << std::setprecision(1)
                    << "A1 Concurrent Pipeline Gain: modeled pipeline " << best_pipe.pipeline_tps
                    << " tok/s > 1.03 * single-GPU " << single_gpu_tps << " tok/s (concurrency=" << C << ").";
                topo.partition_rationale = rat.str();
            } else {
                commit_split = false;
                std::ostringstream rat;
                rat << std::fixed << std::setprecision(1)
                    << "A1 Zero-Regression Guard: model+KV (" << fmt_mem(full_fp.total_bytes())
                    << ") fits in VRAM and best pipeline TPS (" << (best_pipe.valid ? best_pipe.pipeline_tps : 0.0)
                    << ") <= 1.03 * single-GPU TPS (" << single_gpu_tps << "); kept 100% stages on gpu-slave.";
                topo.partition_rationale = rat.str();
            }
        } else {
            commit_split = false;
            std::ostringstream rat;
            rat << "A1 Zero-Regression Policy (" << (is_unified ? "Unified Memory" : "Discrete GPU")
                << ", concurrency=1): model+KV+workspace (" << fmt_mem(full_fp.total_bytes())
                << ") fits within usable budget (" << fmt_mem(usable_vram)
                << "); assigned 100% stages to gpu-slave and 0 stages to cpu-slave.";
            topo.partition_rationale = rat.str();
        }

        const std::string gpu_bid = hw.primary.backend_id.empty() ? "gpu" : hw.primary.backend_id;
        const std::string cpu_bid = "cpu";

        if (!commit_split) {
            topo.is_split_active = false;
            topo.slaves.push_back(make_stage_spec("gpu-slave", gpu_bid, "local", 0, N, true));
            topo.slaves.push_back(make_stage_spec("cpu-slave", cpu_bid, "local", N, N, false));
            topo.gpu_layers = full_fp.layer_count;
            topo.cpu_layers = 0;
            vram_used       = full_fp.total_bytes();
            ram_used        = is_unified ? vram_used : 0;
            for (auto& sw : shared_classes) sw.assigned_slave_id = "gpu-slave";
        } else {
            topo.is_split_active = true;
            const int ga = chosen.cut_a;
            const int gb = chosen.cut_b;
            std::vector<std::pair<int, int>> gpu_ivs;
            std::vector<std::pair<int, int>> cpu_ivs;

            if (ga > 0) {
                topo.slaves.push_back(make_stage_spec("cpu-slave", cpu_bid, "local", 0, ga, false));
                cpu_ivs.emplace_back(0, ga);
            }
            if (gb > ga) {
                topo.slaves.push_back(make_stage_spec("gpu-slave", gpu_bid, "local", ga, gb, true));
                gpu_ivs.emplace_back(ga, gb);
            }
            if (gb < N) {
                topo.slaves.push_back(make_stage_spec("cpu-slave", cpu_bid, "local", gb, N, false));
                cpu_ivs.emplace_back(gb, N);
            }

            const auto gpu_fp = compute_intervals_footprint(gpu_ivs);
            const auto cpu_fp = compute_intervals_footprint(cpu_ivs);
            topo.gpu_layers   = gpu_fp.layer_count;
            topo.cpu_layers   = cpu_fp.layer_count;
            topo.pipeline_tps = (chosen.pipeline_tps > 0.0) ? chosen.pipeline_tps : (1e6 / std::max(1e-3, chosen.total_decode_us));
            vram_used         = gpu_fp.total_bytes();
            if (is_unified) {
                // Unified Memory: zero duplicate weight RAM overhead!
                ram_used = full_fp.total_bytes();
            } else {
                ram_used = cpu_fp.total_bytes();
            }

            for (auto& sw : shared_classes) {
                const bool on_g = std::binary_search(gpu_fp.weights.begin(), gpu_fp.weights.end(), sw.weight_name);
                const bool on_c = std::binary_search(cpu_fp.weights.begin(), cpu_fp.weights.end(), sw.weight_name);
                if (on_g && !on_c)      sw.assigned_slave_id = "gpu-slave";
                else if (on_c && !on_g) sw.assigned_slave_id = "cpu-slave";
                else if (on_g && on_c)  sw.assigned_slave_id = "gpu-slave+cpu-slave";
                else                    sw.assigned_slave_id = "none";
            }
        }
    } else if (opts.mode == CompileMode::MultiMachine) {
        const int K = std::max(2, static_cast<int>(opts.slave_targets.size()));
        const int M = static_cast<int>(cuts.size()) - 1;
        topo.is_split_active = true;

        // K-stage minimax bottleneck DP over cuts[0..M]
        std::vector<double> prefix_dec(static_cast<size_t>(M + 1), 0.0);
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int op_i = cuts[static_cast<size_t>(m)]; op_i < cuts[static_cast<size_t>(m + 1)]; ++op_i) {
                s += op_gpu_dec_us[static_cast<size_t>(op_i)];
            }
            prefix_dec[static_cast<size_t>(m + 1)] = prefix_dec[static_cast<size_t>(m)] + s;
        }

        const int eff_K = std::min(K, std::max(1, M));
        // Support heterogeneous capacity-constrained MultiMachine (e.g. smaller-VRAM slave-0 + large-RAM slave-1):
        // when forced_gpu_layer_count > 0 or vram_budget_bytes > 0, cap slave-0's cut to satisfy slave-0's budget!
        int slave0_max_cut_idx = M - std::max(0, eff_K - 1);
        int slave0_pin_cut_idx = -1;
        if (eff_K >= 2 && (opts.overrides.forced_gpu_layer_count > 0 || opts.vram_budget_bytes > 0)) {
            int best_m = 1;
            for (int m = 1; m <= slave0_max_cut_idx; ++m) {
                const auto fp0 = compute_intervals_footprint({{0, cuts[static_cast<size_t>(m)]}});
                if (opts.overrides.forced_gpu_layer_count > 0) {
                    if (fp0.layer_count <= opts.overrides.forced_gpu_layer_count) {
                        best_m = m;
                    }
                } else if (fp0.total_bytes() <= usable_vram) {
                    best_m = m;
                }
            }
            slave0_pin_cut_idx = best_m;
        }

        std::vector<std::vector<double>> dp_mm(static_cast<size_t>(eff_K + 1),
                                               std::vector<double>(static_cast<size_t>(M + 1), 1e18));
        std::vector<std::vector<int>>     split_mm(static_cast<size_t>(eff_K + 1),
                                                  std::vector<int>(static_cast<size_t>(M + 1), 0));
        dp_mm[0][0] = 0.0;
        for (int s = 1; s <= eff_K; ++s) {
            for (int j = s; j <= M; ++j) {
                if (s == 1 && slave0_pin_cut_idx > 0 && j != slave0_pin_cut_idx) continue;
                for (int prev = s - 1; prev < j; ++prev) {
                    if (s == 2 && slave0_pin_cut_idx > 0 && prev != slave0_pin_cut_idx) continue;
                    const double seg_us = prefix_dec[static_cast<size_t>(j)] - prefix_dec[static_cast<size_t>(prev)];
                    const double hop_us = (prev > 0)
                                              ? eff_link.estimate_transfer_us(boundary_transfer_bytes(cuts[static_cast<size_t>(prev)], 1))
                                              : 0.0;
                    const double cand = std::max(dp_mm[static_cast<size_t>(s - 1)][static_cast<size_t>(prev)], seg_us + hop_us);
                    if (cand < dp_mm[static_cast<size_t>(s)][static_cast<size_t>(j)]) {
                        dp_mm[static_cast<size_t>(s)][static_cast<size_t>(j)]    = cand;
                        split_mm[static_cast<size_t>(s)][static_cast<size_t>(j)] = prev;
                    }
                }
            }
        }

        std::vector<int> chosen_cuts(static_cast<size_t>(eff_K + 1), 0);
        int cur_m = M;
        for (int s = eff_K; s >= 1; --s) {
            chosen_cuts[static_cast<size_t>(s)] = cuts[static_cast<size_t>(cur_m)];
            cur_m = split_mm[static_cast<size_t>(s)][static_cast<size_t>(cur_m)];
        }
        chosen_cuts[0] = 0;

        const std::string bid = hw.primary.backend_id.empty() ? "cpu" : hw.primary.backend_id;
        double max_stage_us = 0.0;
        for (int s = 0; s < K; ++s) {
            const int ob = (s < eff_K) ? chosen_cuts[static_cast<size_t>(s)] : N;
            const int oe = (s < eff_K) ? chosen_cuts[static_cast<size_t>(s + 1)] : N;
            const std::string sid = "slave-" + std::to_string(s);
            const std::string tgt = (s < static_cast<int>(opts.slave_targets.size()) && !opts.slave_targets[static_cast<size_t>(s)].empty())
                                        ? opts.slave_targets[static_cast<size_t>(s)]
                                        : ("127.0.0.1:" + std::to_string(19100 + s));
            auto spec = make_stage_spec(sid, bid, tgt, ob, oe, true);
            max_stage_us = std::max(max_stage_us, spec.stage_decode_us);
            topo.slaves.push_back(std::move(spec));
        }
        topo.pipeline_tps        = (max_stage_us > 1e-6) ? (1e6 / max_stage_us) : single_gpu_tps;
        topo.partition_rationale = "MultiMachine Minimax-Bottleneck DP across " + std::to_string(K) + " TCP slaves.";
        for (auto& sw : shared_classes) {
            std::string owners;
            for (const auto& sl : topo.slaves) {
                if (std::find(sl.assigned_weights.begin(), sl.assigned_weights.end(), sw.weight_name) != sl.assigned_weights.end()) {
                    if (!owners.empty()) owners += "+";
                    owners += sl.slave_id;
                }
            }
            sw.assigned_slave_id = owners.empty() ? "none" : owners;
        }
    }

    // 4. Populate PlatformCapabilitiesSummary & TheoreticalPerfSummary
    PlatformCapabilitiesSummary plat;
    plat.primary_backend        = hw.primary.backend_id;
    plat.primary_device_name    = hw.primary.device_name;
    plat.secondary_backend      = (opts.mode == CompileMode::GpuCpu) ? "cpu" : "";
    plat.secondary_device_name  = (opts.mode == CompileMode::GpuCpu) ? cpu_dev.device_name : "";
    plat.is_unified_memory      = hw.primary.is_unified_memory;
    plat.cpu_cores              = std::max(1, hw.primary.cpu_cores);
    plat.configured_cpu_threads = (opts.overrides.cpu_threads_override > 0)
                                      ? opts.overrides.cpu_threads_override
                                      : ((opts.cpu_threads > 0) ? opts.cpu_threads : detect_recommended_cpu_threads());
    plat.free_vram_bytes        = hw.primary.free_vram_bytes;
    plat.usable_vram_bytes      = usable_vram;
    plat.total_ram_bytes        = hw.primary.total_ram_bytes;
    plat.sustained_bw_gbps      = hw.primary.hw_spec.sustained_bw_gbps > 0.0
                                      ? hw.primary.hw_spec.sustained_bw_gbps
                                      : hw.primary.measured_read_bw_gbps;
    plat.peak_bw_gbps           = std::max(plat.sustained_bw_gbps, hw.primary.hw_spec.peak_bw_gbps);
    plat.peak_compute_tflops    = std::max(hw.primary.measured_gemm_tflops, hw.primary.hw_spec.peak_compute_tflops);
    plat.cpu_sustained_bw_gbps  = cpu_dev.measured_read_bw_gbps;
    plat.cpu_compute_tflops     = std::max(cpu_dev.measured_gemm_tflops, cpu_dev.hw_spec.peak_compute_tflops);
    plat.link_transport         = topo.transport.transport;
    plat.link_latency_us        = eff_link.latency_us;
    plat.link_bandwidth_gbps    = eff_link.bandwidth_gbps;

    HardwareSpec roof_hw = hw.primary.hw_spec;
    roof_hw.sustained_bw_gbps   = plat.sustained_bw_gbps;
    roof_hw.peak_bw_gbps        = plat.peak_bw_gbps;
    roof_hw.peak_compute_tflops = plat.peak_compute_tflops;

    const ModelTrafficStats wall = compute_physical_wall(
        decode_plan.compiled, eff_cfg, weight_shapes, roof_hw,
        std::max(2, opts.prefill_len), std::max(1, opts.decode_ctx));

    TheoreticalPerfSummary theo;
    theo.theo_prefill_tps             = (wall.prefill_roofline_tps > 0.0) ? wall.prefill_roofline_tps : prefill_plan.estimated_tps;
    theo.theo_decode_sustained_tps    = (wall.decode_bw_wall_tps > 0.0)   ? wall.decode_bw_wall_tps   : decode_plan.estimated_tps;
    theo.theo_decode_peak_tps         = (wall.decode_peak_bw_wall_tps > 0.0) ? wall.decode_peak_bw_wall_tps : theo.theo_decode_sustained_tps;
    theo.theo_concurrent_pipeline_tps = topo.pipeline_tps;
    theo.dp_estimated_prefill_us      = prefill_plan.total_estimated_latency_us;
    theo.dp_estimated_decode_us       = decode_plan.total_estimated_latency_us;
    theo.total_weight_bytes           = full_fp.weight_bytes;
    theo.active_weight_bytes_per_tok  = wall.active_weight_bytes_per_tok;
    theo.total_kv_bytes               = full_fp.kv_cache_bytes;
    theo.activation_workspace_bytes   = full_fp.workspace_bytes;
    theo.vram_used_bytes              = vram_used;
    theo.ram_used_bytes               = ram_used;
    theo.flops_per_tok                = wall.flops_per_tok;
    theo.arithmetic_intensity_decode  = wall.arithmetic_intensity_decode;

    // 5. Assemble Primary & Slave Artifacts
    const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
    ModelManifest manifest = manifest_hint
                                 ? *manifest_hint
                                 : build_model_manifest_from_shapes(eff_cfg, weight_shapes, "", eff_cfg.get_int("n_vocab", 0));

    AotArtifact primary;
    primary.format_version  = kAotArtifactVersion;
    primary.role            = (opts.mode == CompileMode::SingleGpu) ? ArtifactRole::Single : ArtifactRole::Master;
    primary.compile_mode    = opts.mode;
    primary.opt_mode        = opts.opt_mode;
    primary.created_at_unix = now_ts;
    primary.manifest        = manifest;
    primary.options         = opts;
    primary.schedule        = opts.overrides;
    primary.platform        = plat;
    primary.theoretical     = theo;
    primary.prefill_plan    = std::move(prefill_plan);
    primary.decode_plan     = std::move(decode_plan);
    primary.shared_weights  = shared_classes;
    primary.topology        = topo;
    primary.artifact_id     = manifest.arch_name + "-" + compile_mode_name(opts.mode) + "-" +
                              primary.compute_plan_hash().substr(0, 12);

    // 5b. Roofline Gap & Unresolvable-by-Schedule Bottleneck Diagnostics (static + hardware-probed)
    primary.bottleneck_diagnostics = analyze_roofline_bottlenecks(
        primary.prefill_plan, primary.decode_plan, eff_cfg, weight_shapes, hw, opts, plat, wall);

    // Emit slave artifacts for GpuCpu (always [gpu-slave, cpu-slave]) and MultiMachine ([slave-0..K-1])
    if (opts.mode == CompileMode::GpuCpu) {
        for (const char* sid : {"gpu-slave", "cpu-slave"}) {
            AotArtifact sa;
            sa.format_version         = kAotArtifactVersion;
            sa.role                   = ArtifactRole::Slave;
            sa.compile_mode           = opts.mode;
            sa.opt_mode               = opts.opt_mode;
            sa.created_at_unix        = now_ts;
            sa.manifest               = manifest;
            sa.options                = opts;
            sa.schedule               = opts.overrides;
            sa.platform               = plat;
            sa.theoretical            = theo;
            sa.prefill_plan           = (std::string(sid) == "cpu-slave") ? cpu_prefill_plan : primary.prefill_plan;
            sa.decode_plan            = (std::string(sid) == "cpu-slave") ? cpu_decode_plan  : primary.decode_plan;
            sa.shared_weights         = shared_classes;
            sa.topology               = primary.topology;
            sa.bottleneck_diagnostics = primary.bottleneck_diagnostics;

            // Aggregate union of all stages assigned to `sid` (supports both 2-stage prefix & 3-stage window!)
            std::vector<std::pair<int, int>> my_ivs;
            SlaveSpec agg;
            agg.slave_id       = sid;
            agg.backend_id     = (std::string(sid) == "cpu-slave") ? "cpu" : plat.primary_backend;
            agg.target_machine = "local";
            agg.op_begin       = N;
            agg.op_end         = N;
            for (const auto& stg : primary.topology.slaves) {
                if (stg.slave_id == sid && stg.op_begin < stg.op_end) {
                    if (my_ivs.empty()) {
                        agg.op_begin          = stg.op_begin;
                        agg.boundary_in_slots = stg.boundary_in_slots;
                    }
                    agg.op_end             = stg.op_end;
                    agg.boundary_out_slots = stg.boundary_out_slots;
                    agg.stage_prefill_us  += stg.stage_prefill_us;
                    agg.stage_decode_us   += stg.stage_decode_us;
                    my_ivs.emplace_back(stg.op_begin, stg.op_end);
                }
            }
            if (!my_ivs.empty()) {
                const auto fp        = compute_intervals_footprint(my_ivs);
                agg.layer_begin      = fp.layer_begin;
                agg.layer_end        = fp.layer_end;
                agg.assigned_weights = fp.weights;
                agg.assigned_caches  = fp.caches;
                agg.weight_bytes     = fp.weight_bytes;
                agg.kv_cache_bytes   = fp.kv_cache_bytes;
                agg.workspace_bytes  = fp.workspace_bytes;
            }
            sa.self_slave  = std::move(agg);
            sa.artifact_id = primary.artifact_id + "-" + sid;
            out_result.slave_artifacts.push_back(std::move(sa));
        }
    } else if (opts.mode == CompileMode::MultiMachine) {
        for (const auto& stg : primary.topology.slaves) {
            AotArtifact sa;
            sa.format_version  = kAotArtifactVersion;
            sa.role            = ArtifactRole::Slave;
            sa.compile_mode    = opts.mode;
            sa.opt_mode        = opts.opt_mode;
            sa.created_at_unix = now_ts;
            sa.manifest        = manifest;
            sa.options         = opts;
            sa.schedule        = opts.overrides;
            sa.platform        = plat;
            sa.theoretical     = theo;
            sa.prefill_plan    = primary.prefill_plan;
            sa.decode_plan     = primary.decode_plan;
            sa.shared_weights         = shared_classes;
            sa.topology               = primary.topology;
            sa.bottleneck_diagnostics = primary.bottleneck_diagnostics;
            sa.self_slave             = stg;
            sa.artifact_id     = primary.artifact_id + "-" + stg.slave_id;
            out_result.slave_artifacts.push_back(std::move(sa));
        }
    }

    // 6. Rich Human-Readable Compile Log
    out_result.compile_log      = format_aot_artifact_info(primary, /*as_json=*/false);
    primary.compiler_log        = out_result.compile_log;
    out_result.primary_artifact = std::move(primary);
    return true;
}

bool save_aot_compile_result(AotCompileResult&  result,
                             const std::string& output_path,
                             std::string*       out_err) {
    result.written_paths.clear();
    std::string master_path;
    std::vector<std::string> slave_paths;
    derive_artifact_output_paths(output_path,
                                 result.primary_artifact.compile_mode,
                                 static_cast<int>(result.slave_artifacts.size()),
                                 master_path,
                                 slave_paths);

    // Map each slave_id -> relative filename (stored relative to master directory for portability!)
    std::unordered_map<std::string, std::string> sid_to_path;
    for (size_t i = 0; i < result.slave_artifacts.size() && i < slave_paths.size(); ++i) {
        const std::string& sid = result.slave_artifacts[i].self_slave.slave_id;
        const std::string fname = std::filesystem::path(slave_paths[i]).filename().string();
        sid_to_path[sid] = fname;
        result.slave_artifacts[i].self_slave.slave_artifact_path = fname;
    }
    for (auto& stg : result.primary_artifact.topology.slaves) {
        if (auto it = sid_to_path.find(stg.slave_id); it != sid_to_path.end()) {
            stg.slave_artifact_path = it->second;
        }
    }
    for (auto& sa : result.slave_artifacts) {
        sa.topology = result.primary_artifact.topology;
    }

    if (!save_aot_artifact(result.primary_artifact, master_path, out_err)) {
        return false;
    }
    result.written_paths.push_back(master_path);

    for (size_t i = 0; i < result.slave_artifacts.size() && i < slave_paths.size(); ++i) {
        if (!save_aot_artifact(result.slave_artifacts[i], slave_paths[i], out_err)) {
            return false;
        }
        result.written_paths.push_back(slave_paths[i]);
    }
    return true;
}

bool compile_aot_model(const std::string&       model_path,
                       const AotCompileOptions& opts,
                       AotCompileResult&        out_result,
                       const std::string&       oom_path,
                       const DpFeedbackProfile* feedback,
                       Backend*                 active_backend,
                       std::string*             out_err) {
    if (model_path.empty()) {
        if (out_err) *out_err = "compile_aot_model: model_path is empty";
        return false;
    }

    // 1. Fast header-only metadata & tensor directory inspection (< 5ms, ~0 MB weight RAM)
    io::ParsedModel meta;
    std::string io_err;
    if (!io::inspect_model_metadata_file(model_path, meta, &io_err)) {
        if (out_err) *out_err = "Failed to inspect model '" + model_path + "': " + io_err;
        return false;
    }
    if (opts.max_ctx > 0) {
        meta.cfg.set("n_ctx", opts.max_ctx);
    }

    // 2. Build ModelManifest
    std::error_code ec;
    const std::string canon_path = std::filesystem::exists(model_path, ec)
                                       ? std::filesystem::weakly_canonical(model_path, ec).string()
                                       : model_path;
    const int vsz = !meta.vocab.tokens.empty()
                        ? static_cast<int>(meta.vocab.tokens.size())
                        : meta.cfg.get_int("n_vocab", 0);
    ModelManifest manifest = build_model_manifest_from_shapes(meta.cfg, meta.weight_shapes, canon_path, vsz);
    manifest.format_name   = io::model_format_name(meta.format);
    if (std::filesystem::is_regular_file(model_path, ec)) {
        manifest.file_size_bytes = static_cast<uint64_t>(std::filesystem::file_size(model_path, ec));
    }

    // 3. Resolve .oom / registered ModelIR architecture
    ModelIR raw_ir;
    if (!oom_path.empty()) {
        std::string oom_err;
        if (!oom::compile_oom_file_to_ir(oom_path, meta.cfg, meta.weight_shapes, raw_ir, &oom_err)) {
            if (out_err) *out_err = "Failed to compile .oom '" + oom_path + "': " + oom_err;
            return false;
        }
    } else {
        bool loaded_local_oom = false;
        if (std::filesystem::is_directory(model_path, ec)) {
            const auto local_oom = std::filesystem::path(model_path) / "model.oom";
            if (std::filesystem::exists(local_oom, ec)) {
                std::string oom_err;
                if (!oom::compile_oom_file_to_ir(local_oom.string(), meta.cfg, meta.weight_shapes, raw_ir, &oom_err)) {
                    if (out_err) *out_err = "Failed to compile '" + local_oom.string() + "': " + oom_err;
                    return false;
                }
                loaded_local_oom = true;
            }
        }
        if (!loaded_local_oom && !ArchRegistry::instance().build(meta.cfg.arch, meta.cfg, meta.weight_shapes, raw_ir)) {
            if (out_err) *out_err = "Unregistered architecture '" + meta.cfg.arch + "'";
            return false;
        }
    }

    // 4. Probe hardware capabilities (cached on disk under ~/.llmoo/hw_cache/<fingerprint>.json)
    ProbedHardwareProfile hw;
    HwProbeOptions popts;
    popts.cpu_threads         = opts.cpu_threads;
    popts.probe_cpu_companion = (opts.mode == CompileMode::GpuCpu);
    popts.probe_tcp_loopback  = (opts.mode == CompileMode::MultiMachine);
    if (active_backend) {
        if (!probe_hardware_profile(active_backend, hw, popts, out_err)) return false;
    } else {
        if (!probe_hardware_profile(hw, popts, opts.preferred_backend, out_err)) return false;
    }

    // 4b. Autotune per-platform kernel variants on the model's real (dtype, K, N) shapes (one-time, cached
    //     under ~/.llmoo/kernel_cache; LLMOO_AUTOTUNE=0|cache|force). The DP below reads the cache.
    {
        const KernelAutotuneMode kmode = kernel_autotune_mode_from_env();
        if ((kmode == KernelAutotuneMode::Auto || kmode == KernelAutotuneMode::Force) &&
            !hw.primary.target_caps.kernel_catalog.empty()) {
            ModelConfig tune_cfg = meta.cfg;
            if (opts.max_ctx > 0) tune_cfg.set("n_ctx", opts.max_ctx);
            ArchRegistry::apply_ir_config(raw_ir, tune_cfg);
            CompiledIR tune_base;
            if (compile_ir(raw_ir, tune_cfg, meta.weight_shapes, hw.primary.target_caps, tune_base)) {
                std::unique_ptr<Backend> owned;
                Backend* tb = active_backend;
                if (!tb || normalize_backend_name(tb->name() ? tb->name() : "") != hw.primary.backend_id) {
                    owned = create_scratch_backend(hw.primary.backend_id);
                    tb    = owned.get();
                }
                if (tb) (void)apply_kernel_selection(*tb, tune_base, kmode);
            }
        }
    }

    // 5. Run Two-Level Constrained DAG DP Compiler
    if (!compile_aot_graph(raw_ir, meta.cfg, meta.weight_shapes, hw, opts, out_result, feedback, &manifest, out_err)) {
        return false;
    }

    // Optional: bundle raw model file bytes ONLY when explicitly requested
    if (opts.bundle_weights && std::filesystem::is_regular_file(model_path, ec)) {
        std::ifstream mifs(model_path, std::ios::binary | std::ios::ate);
        if (mifs.is_open()) {
            const auto sz = mifs.tellg();
            if (sz > 0) {
                out_result.primary_artifact.bundled_weights_blob.resize(static_cast<size_t>(sz));
                mifs.seekg(0);
                mifs.read(reinterpret_cast<char*>(out_result.primary_artifact.bundled_weights_blob.data()), sz);
            }
        }
    }

    // 6. Write output .llmooc artifact(s) if opts.output_path is non-empty
    if (!opts.output_path.empty()) {
        if (!save_aot_compile_result(out_result, opts.output_path, out_err)) {
            return false;
        }
    }
    return true;
}

} // namespace llmoo
