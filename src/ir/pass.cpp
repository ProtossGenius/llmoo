#include "llmoo/ir/pass.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_set>

namespace llmoo {

namespace {

int lookup_weight_in_dim(const TensorShapeMap& shapes, const std::string& name) {
    auto it = shapes.find(name);
    if (it != shapes.end()) return static_cast<int>(it->second.in_features());
    return 0;
}

int lookup_weight_out_dim(const TensorShapeMap& shapes, const std::string& name) {
    auto it = shapes.find(name);
    if (it != shapes.end()) return static_cast<int>(it->second.out_features());
    return 0;
}

CacheMode op_to_cache_mode(OpType op) {
    switch (op) {
        case OpType::CACHE_APPEND: return CacheMode::Append;
        case OpType::CACHE_RING:   return CacheMode::Ring;
        case OpType::CACHE_SET:    return CacheMode::Set;
        default:                   return CacheMode::Append;
    }
}

bool reads_slot(const OpNode& op, const std::string& s) {
    return !s.empty() && (op.in0 == s || op.in1 == s || op.in2 == s);
}

bool writes_slot(const OpNode& op, const std::string& s) {
    if (s.empty()) return false;
    if (op.out == s || op.out2 == s) return true;
    for (const auto& eo : op.extra_outs) {
        if (eo == s) return true;
    }
    return false;
}

bool is_pinned_output(const std::string& slot, const std::vector<std::string>* output_slots) {
    if (slot.empty()) return false;
    if (slot == "logits") return true;
    if (output_slots) {
        for (const auto& os : *output_slots) {
            if (slot == os) return true;
        }
    }
    return false;
}

// Check if `slot` is ever read by any op after index `after_idx` (before being overwritten)
bool slot_read_after(const std::vector<OpNode>& ops, int after_idx, const std::string& slot,
                     const std::vector<std::string>* output_slots = nullptr) {
    if (slot.empty()) return false;
    if (is_pinned_output(slot, output_slots)) return true;
    const int n = static_cast<int>(ops.size());
    for (int j = after_idx + 1; j < n; ++j) {
        const auto& op = ops[static_cast<size_t>(j)];
        if (reads_slot(op, slot)) return true;
        if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT && writes_slot(op, slot)) {
            return false;
        }
    }
    return false;
}

// ============================================================================
// Pass 1a: Identity SCALE(1.0) DCE
// ============================================================================
void pass_eliminate_identity_scale(std::vector<OpNode>& ops,
                                   const std::vector<std::string>& output_slots) {
    std::vector<OpNode> cleaned;
    cleaned.reserve(ops.size());
    std::unordered_map<std::string, std::string> alias;

    auto resolve_alias = [&](const std::string& s) -> std::string {
        std::string cur = s;
        int guard = 0;
        while (guard++ < 16) {
            auto it = alias.find(cur);
            if (it == alias.end()) break;
            cur = it->second;
        }
        return cur;
    };

    for (size_t i = 0; i < ops.size(); ++i) {
        OpNode node = ops[i];
        if (!node.in0.empty()) node.in0 = resolve_alias(node.in0);
        if (!node.in1.empty()) node.in1 = resolve_alias(node.in1);
        if (!node.in2.empty()) node.in2 = resolve_alias(node.in2);

        if (node.op == OpType::SCALE && node.weight.empty() &&
            node.attr.cast_dtype < 0 &&
            std::fabs(node.attr.scale - 1.0f) < 1e-7f &&
            !node.in0.empty() && !node.out.empty() && !is_pinned_output(node.out, &output_slots) &&
            !writes_slot(node, node.in0)) {
            bool safe = true;
            for (size_t j = i + 1; j < ops.size(); ++j) {
                if (writes_slot(ops[j], node.in0) &&
                    slot_read_after(ops, static_cast<int>(j) - 1, node.out, &output_slots)) {
                    safe = false;
                    break;
                }
            }
            if (safe) {
                alias[node.out] = node.in0;
                continue;
            }
        }
        alias.erase(node.out);
        cleaned.push_back(std::move(node));
    }
    ops = std::move(cleaned);
}

// ============================================================================
// Pass 1.5: Algebraic Custom-Block Subgraph Folding (Def-Use DAG Matcher)
// Folds variable-name & operand-order agnostic custom primitive subgraphs into
// native fused OpTypes (LayerNorm, RMSNorm, L2Norm, SwiGLU, GeGLU, SiLU).
// ============================================================================
void pass_fold_custom_blocks(std::vector<OpNode>&            ops,
                             std::vector<std::string>&       folded_log,
                             const std::vector<std::string>& output_slots) {
    bool changed = true;
    int  iter    = 0;
    while (changed && iter++ < 32) {
        changed = false;
        const int n = static_cast<int>(ops.size());

        auto find_def = [&](int before_idx, const std::string& slot) -> int {
            if (slot.empty()) return -1;
            for (int j = before_idx - 1; j >= 0; --j) {
                if (writes_slot(ops[static_cast<size_t>(j)], slot)) return j;
            }
            return -1;
        };

        auto is_axis_last = [](int axis) -> bool {
            return axis == -1 || axis == 1;
        };

        auto only_read_within = [&](int def_idx, const std::unordered_set<int>& S) -> bool {
            const std::string& s = ops[static_cast<size_t>(def_idx)].out;
            if (s.empty() || is_pinned_output(s, &output_slots)) return false;
            for (int j = def_idx + 1; j < n; ++j) {
                const auto& op = ops[static_cast<size_t>(j)];
                if (reads_slot(op, s) && !S.count(j)) return false;
                if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT && writes_slot(op, s)) {
                    break;
                }
            }
            return true;
        };

        auto validate_fold = [&](int root,
                                 const std::vector<int>& intermediates,
                                 const std::vector<std::string>& external_inputs) -> bool {
            std::unordered_set<int> S;
            S.insert(root);
            int min_idx = root;
            const int layer = ops[static_cast<size_t>(root)].layer_idx;
            for (int d : intermediates) {
                if (d < 0 || d >= root) return false;
                if (ops[static_cast<size_t>(d)].layer_idx != layer) return false;
                if (S.count(d)) return false;
                S.insert(d);
                min_idx = std::min(min_idx, d);
            }
            for (int d : intermediates) {
                if (!only_read_within(d, S)) return false;
            }
            for (const auto& inp : external_inputs) {
                if (inp.empty()) continue;
                for (int k = min_idx; k < root; ++k) {
                    if (writes_slot(ops[static_cast<size_t>(k)], inp)) return false;
                }
            }
            return true;
        };

        auto match_sqr = [&](int d, std::string& out_x, int& out_x_def) -> bool {
            if (d < 0) return false;
            const auto& op = ops[static_cast<size_t>(d)];
            if (op.op == OpType::SQR && !op.in0.empty()) {
                out_x     = op.in0;
                out_x_def = find_def(d, out_x);
                return true;
            }
            if (op.op == OpType::EW_MUL && !op.in0.empty() && !op.in1.empty()) {
                const int d0 = find_def(d, op.in0);
                const int d1 = find_def(d, op.in1);
                if (op.in0 == op.in1 || (d0 >= 0 && d0 == d1)) {
                    out_x     = op.in0;
                    out_x_def = d0;
                    return true;
                }
            }
            return false;
        };

        auto match_inv_stat = [&](int inv_idx,
                                  OpType reduce_op,
                                  bool expect_sqrt,
                                  std::string& out_x,
                                  int& out_x_def,
                                  float& out_eps,
                                  std::vector<int>& ids) -> bool {
            if (inv_idx < 0) return false;
            const auto& inv_n = ops[static_cast<size_t>(inv_idx)];
            if (inv_n.op != (expect_sqrt ? OpType::SQRT : OpType::RSQRT)) return false;
            const int d_add = find_def(inv_idx, inv_n.in0);
            if (d_add < 0 || ops[static_cast<size_t>(d_add)].op != OpType::ADD_SCALAR) return false;
            const float eps = ops[static_cast<size_t>(d_add)].attr.scalar;
            const int d_red = find_def(d_add, ops[static_cast<size_t>(d_add)].in0);
            if (d_red < 0) return false;
            const auto& red_n = ops[static_cast<size_t>(d_red)];
            if (red_n.op != reduce_op || !is_axis_last(red_n.attr.axis)) return false;
            const int d_sq = find_def(d_red, red_n.in0);
            if (!match_sqr(d_sq, out_x, out_x_def)) return false;
            out_eps = eps;
            ids.push_back(inv_idx);
            ids.push_back(d_add);
            ids.push_back(d_red);
            ids.push_back(d_sq);
            return true;
        };

        // Match centered x - mean(x)
        auto match_centered = [&](int d_sub,
                                  std::string& out_x,
                                  int& out_x_def,
                                  int& out_d_mu) -> bool {
            if (d_sub < 0) return false;
            const auto& sub_n = ops[static_cast<size_t>(d_sub)];
            if (sub_n.op != OpType::EW_SUB || sub_n.in0.empty() || sub_n.in1.empty()) return false;
            const int d_mu = find_def(d_sub, sub_n.in1);
            if (d_mu < 0) return false;
            const auto& mu_n = ops[static_cast<size_t>(d_mu)];
            if (mu_n.op != OpType::REDUCE_MEAN || !is_axis_last(mu_n.attr.axis)) return false;
            if (mu_n.in0 != sub_n.in0) return false;
            const int dx_sub = find_def(d_sub, sub_n.in0);
            const int dx_mu  = find_def(d_mu,  mu_n.in0);
            if (dx_sub != dx_mu) return false;
            out_x     = sub_n.in0;
            out_x_def = dx_sub;
            out_d_mu  = d_mu;
            return true;
        };

        // Match normalized core `c * inv` (either order) or `c / sd` for LayerNorm
        auto match_ln_norm = [&](int norm_idx,
                                 std::string& out_x,
                                 float& out_eps,
                                 std::string& out_w,
                                 std::vector<int>& ids) -> bool {
            if (norm_idx < 0) return false;
            const auto& nn = ops[static_cast<size_t>(norm_idx)];
            // Case 1: EW_DIV(c, SQRT(ADD_SCALAR(REDUCE_MEAN(SQR(c)), eps)))
            if (nn.op == OpType::EW_DIV && !nn.in0.empty() && !nn.in1.empty()) {
                const int d_sub = find_def(norm_idx, nn.in0);
                const int d_sd  = find_def(norm_idx, nn.in1);
                std::string c_slot;
                int c_def = -1;
                float eps = 0.0f;
                std::vector<int> inv_ids;
                if (d_sub >= 0 && match_inv_stat(d_sd, OpType::REDUCE_MEAN, true, c_slot, c_def, eps, inv_ids) &&
                    c_slot == nn.in0 && c_def == d_sub) {
                    std::string x_slot;
                    int x_def = -1, d_mu = -1;
                    if (match_centered(d_sub, x_slot, x_def, d_mu)) {
                        out_x   = x_slot;
                        out_eps = eps;
                        ids.insert(ids.end(), inv_ids.begin(), inv_ids.end());
                        ids.push_back(d_sub);
                        ids.push_back(d_mu);
                        return true;
                    }
                }
            }
            // Case 2: EW_MUL(a, b) where one is c and the other is inv OR (inv * w)
            if (nn.op == OpType::EW_MUL && !nn.in0.empty() && !nn.in1.empty()) {
                for (int swap_ab = 0; swap_ab < 2; ++swap_ab) {
                    const std::string& ca = swap_ab ? nn.in1 : nn.in0;
                    const std::string& ib = swap_ab ? nn.in0 : nn.in1;
                    const int d_sub = find_def(norm_idx, ca);
                    const int d_ib  = find_def(norm_idx, ib);
                    if (d_sub < 0 || d_ib < 0) continue;

                    std::string x_slot;
                    int x_def = -1, d_mu = -1;
                    if (!match_centered(d_sub, x_slot, x_def, d_mu)) continue;

                    // Direct c * inv
                    std::string c_slot;
                    int c_def = -1;
                    float eps = 0.0f;
                    std::vector<int> inv_ids;
                    if (match_inv_stat(d_ib, OpType::REDUCE_MEAN, false, c_slot, c_def, eps, inv_ids) &&
                        c_slot == ca && c_def == d_sub) {
                        out_x   = x_slot;
                        out_eps = eps;
                        ids.insert(ids.end(), inv_ids.begin(), inv_ids.end());
                        ids.push_back(d_sub);
                        ids.push_back(d_mu);
                        return true;
                    }
                    // Commuted c * (inv * w)
                    if (out_w.empty()) {
                        const auto& ib_n = ops[static_cast<size_t>(d_ib)];
                        if (ib_n.op == OpType::EW_MUL && ib_n.in1.empty() && !ib_n.weight.empty()) {
                            const int d_inv = find_def(d_ib, ib_n.in0);
                            inv_ids.clear();
                            if (match_inv_stat(d_inv, OpType::REDUCE_MEAN, false, c_slot, c_def, eps, inv_ids) &&
                                c_slot == ca && c_def == d_sub) {
                                out_x   = x_slot;
                                out_eps = eps;
                                out_w   = ib_n.weight;
                                ids.push_back(d_ib);
                                ids.insert(ids.end(), inv_ids.begin(), inv_ids.end());
                                ids.push_back(d_sub);
                                ids.push_back(d_mu);
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        };

        // Match RMSNorm core `x * inv` (either order) or `x / sd` or commuted `x * (inv * w)`
        auto match_rms_core = [&](int norm_idx,
                                  OpType reduce_op,
                                  std::string& out_x,
                                  float& out_eps,
                                  std::string& out_w,
                                  std::vector<int>& ids) -> bool {
            if (norm_idx < 0) return false;
            const auto& nn = ops[static_cast<size_t>(norm_idx)];
            if (nn.op == OpType::EW_DIV && !nn.in0.empty() && !nn.in1.empty()) {
                const int d_sd = find_def(norm_idx, nn.in1);
                std::string x_slot;
                int x_def = -1;
                float eps = 0.0f;
                std::vector<int> inv_ids;
                if (match_inv_stat(d_sd, reduce_op, true, x_slot, x_def, eps, inv_ids) &&
                    x_slot == nn.in0 && find_def(norm_idx, nn.in0) == x_def) {
                    out_x   = x_slot;
                    out_eps = eps;
                    ids.insert(ids.end(), inv_ids.begin(), inv_ids.end());
                    return true;
                }
            }
            if (nn.op == OpType::EW_MUL && !nn.in0.empty() && !nn.in1.empty()) {
                for (int swap_ab = 0; swap_ab < 2; ++swap_ab) {
                    const std::string& xa = swap_ab ? nn.in1 : nn.in0;
                    const std::string& ib = swap_ab ? nn.in0 : nn.in1;
                    const int d_xa = find_def(norm_idx, xa);
                    const int d_ib = find_def(norm_idx, ib);
                    if (d_ib < 0) continue;

                    std::string x_slot;
                    int x_def = -1;
                    float eps = 0.0f;
                    std::vector<int> inv_ids;
                    if (match_inv_stat(d_ib, reduce_op, false, x_slot, x_def, eps, inv_ids) &&
                        x_slot == xa && d_xa == x_def) {
                        out_x   = x_slot;
                        out_eps = eps;
                        ids.insert(ids.end(), inv_ids.begin(), inv_ids.end());
                        return true;
                    }
                    // Commuted x * (inv * w) for RMSNorm
                    if (reduce_op == OpType::REDUCE_MEAN && out_w.empty()) {
                        const auto& ib_n = ops[static_cast<size_t>(d_ib)];
                        if (ib_n.op == OpType::EW_MUL && ib_n.in1.empty() && !ib_n.weight.empty()) {
                            const int d_inv = find_def(d_ib, ib_n.in0);
                            inv_ids.clear();
                            if (match_inv_stat(d_inv, OpType::REDUCE_MEAN, false, x_slot, x_def, eps, inv_ids) &&
                                x_slot == xa && d_xa == x_def) {
                                out_x   = x_slot;
                                out_eps = eps;
                                out_w   = ib_n.weight;
                                ids.push_back(d_ib);
                                ids.insert(ids.end(), inv_ids.begin(), inv_ids.end());
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        };

        auto commit_fold = [&](int root,
                               const std::vector<int>& intermediates,
                               OpNode replacement,
                               const std::string& desc) {
            std::unordered_set<int> dead(intermediates.begin(), intermediates.end());
            ops[static_cast<size_t>(root)] = std::move(replacement);
            std::vector<OpNode> next_ops;
            next_ops.reserve(ops.size() - dead.size());
            for (int k = 0; k < n; ++k) {
                if (!dead.count(k)) next_ops.push_back(std::move(ops[static_cast<size_t>(k)]));
            }
            ops = std::move(next_ops);
            folded_log.push_back(desc);
            changed = true;
        };

        // Scan backwards from outermost consumers to inner producers so maximal
        // enclosing blocks (e.g., LayerNorm+w+b, RMSNorm+w, SwiGLU) fold first!
        for (int root = n - 1; root >= 0 && !changed; --root) {
            const OpNode& rn = ops[static_cast<size_t>(root)];

            // ----------------------------------------------------------------
            // Pattern (b): LayerNorm (with optional weight & bias)
            // ----------------------------------------------------------------
            {
                std::string ln_x, ln_w, ln_b;
                float ln_eps = 0.0f;
                std::vector<int> inter;
                bool matched_ln = false;

                int cur = root;
                if (rn.op == OpType::EW_ADD && rn.in1.empty() && !rn.weight.empty()) {
                    ln_b = rn.weight;
                    cur  = find_def(root, rn.in0);
                    if (cur >= 0) inter.push_back(cur);
                }
                if (cur >= 0) {
                    const OpNode& cn = ops[static_cast<size_t>(cur)];
                    if (cn.op == OpType::EW_MUL && cn.in1.empty() && !cn.weight.empty()) {
                        ln_w = cn.weight;
                        int core = find_def(cur, cn.in0);
                        if (core >= 0) {
                            std::vector<int> tmp_inter = inter;
                            tmp_inter.push_back(core);
                            if (match_ln_norm(core, ln_x, ln_eps, ln_w, tmp_inter) &&
                                validate_fold(root, tmp_inter, {ln_x})) {
                                inter = std::move(tmp_inter);
                                matched_ln = true;
                            }
                        }
                    }
                    if (!matched_ln) {
                        std::string tmp_w;
                        std::vector<int> tmp_inter = inter;
                        if (match_ln_norm(cur, ln_x, ln_eps, tmp_w, tmp_inter) &&
                            validate_fold(root, tmp_inter, {ln_x})) {
                            ln_w  = tmp_w;
                            inter = std::move(tmp_inter);
                            matched_ln = true;
                        }
                    }
                }
                if (matched_ln) {
                    OpNode rep;
                    rep.op        = OpType::LAYER_NORM;
                    rep.layer_idx = rn.layer_idx;
                    rep.in0       = ln_x;
                    rep.out       = rn.out;
                    rep.weight    = ln_w;
                    rep.bias      = ln_b;
                    rep.attr.eps  = ln_eps;
                    const int folded_cnt = static_cast<int>(inter.size()) + 1;
                    commit_fold(root, inter, std::move(rep),
                                "LayerNorm(" + std::to_string(folded_cnt) + " ops -> 1 LAYER_NORM)");
                    break;
                }
            }

            // ----------------------------------------------------------------
            // Pattern (a): RMSNorm (weighted, commuted, or scaleless)
            // ----------------------------------------------------------------
            {
                std::string rms_x, rms_w;
                float rms_eps = 0.0f;
                std::vector<int> inter;
                bool matched_rms = false;

                if (rn.op == OpType::EW_MUL && rn.in1.empty() && !rn.weight.empty()) {
                    rms_w = rn.weight;
                    const int core = find_def(root, rn.in0);
                    if (core >= 0) {
                        inter.push_back(core);
                        if (match_rms_core(core, OpType::REDUCE_MEAN, rms_x, rms_eps, rms_w, inter) &&
                            validate_fold(root, inter, {rms_x})) {
                            matched_rms = true;
                        }
                    }
                }
                if (!matched_rms && (rn.op == OpType::EW_MUL || rn.op == OpType::EW_DIV) && !rn.in1.empty()) {
                    inter.clear();
                    rms_w.clear();
                    if (match_rms_core(root, OpType::REDUCE_MEAN, rms_x, rms_eps, rms_w, inter) &&
                        validate_fold(root, inter, {rms_x})) {
                        matched_rms = true;
                    }
                }
                if (matched_rms) {
                    OpNode rep;
                    rep.op        = OpType::RMS_NORM;
                    rep.layer_idx = rn.layer_idx;
                    rep.in0       = rms_x;
                    rep.out       = rn.out;
                    rep.weight    = rms_w;
                    rep.attr.eps  = rms_eps;
                    const int folded_cnt = static_cast<int>(inter.size()) + 1;
                    commit_fold(root, inter, std::move(rep),
                                "RMSNorm(" + std::to_string(folded_cnt) + " ops -> 1 RMS_NORM)");
                    break;
                }
            }

            // ----------------------------------------------------------------
            // Pattern (f): L2Norm
            // ----------------------------------------------------------------
            if ((rn.op == OpType::EW_MUL || rn.op == OpType::EW_DIV) && !rn.in1.empty()) {
                std::string l2_x, dummy_w;
                float l2_eps = 0.0f;
                std::vector<int> inter;
                if (match_rms_core(root, OpType::REDUCE_SUM, l2_x, l2_eps, dummy_w, inter) &&
                    validate_fold(root, inter, {l2_x})) {
                    OpNode rep;
                    rep.op        = OpType::L2_NORM;
                    rep.layer_idx = rn.layer_idx;
                    rep.in0       = l2_x;
                    rep.out       = rn.out;
                    rep.attr.eps  = l2_eps;
                    const int folded_cnt = static_cast<int>(inter.size()) + 1;
                    commit_fold(root, inter, std::move(rep),
                                "L2Norm(" + std::to_string(folded_cnt) + " ops -> 1 L2_NORM)");
                    break;
                }
            }

            // ----------------------------------------------------------------
            // Pattern (c): SwiGLU — EW_MUL(SILU(gate) | EW_MUL(gate, SIGMOID(gate)), up)
            // ----------------------------------------------------------------
            if (rn.op == OpType::EW_MUL && !rn.in0.empty() && !rn.in1.empty()) {
                bool matched_swiglu = false;
                for (int swap_ab = 0; swap_ab < 2 && !matched_swiglu; ++swap_ab) {
                    const std::string& g_act = swap_ab ? rn.in1 : rn.in0;
                    const std::string& up_s  = swap_ab ? rn.in0 : rn.in1;
                    const int d_g = find_def(root, g_act);
                    if (d_g < 0) continue;
                    const OpNode& gn = ops[static_cast<size_t>(d_g)];

                    if (gn.op == OpType::SILU && !gn.in0.empty()) {
                        std::vector<int> inter = {d_g};
                        if (validate_fold(root, inter, {gn.in0, up_s})) {
                            OpNode rep;
                            rep.op        = OpType::SWIGLU;
                            rep.layer_idx = rn.layer_idx;
                            rep.in0       = gn.in0;
                            rep.in1       = up_s;
                            rep.out       = rn.out;
                            commit_fold(root, inter, std::move(rep), "SwiGLU(2 ops -> 1 SWIGLU)");
                            matched_swiglu = true;
                        }
                    } else if (gn.op == OpType::EW_MUL && !gn.in0.empty() && !gn.in1.empty()) {
                        for (int sw2 = 0; sw2 < 2 && !matched_swiglu; ++sw2) {
                            const std::string& raw_g = sw2 ? gn.in1 : gn.in0;
                            const std::string& sig_s = sw2 ? gn.in0 : gn.in1;
                            const int d_sig = find_def(d_g, sig_s);
                            if (d_sig < 0) continue;
                            const OpNode& sn = ops[static_cast<size_t>(d_sig)];
                            if (sn.op == OpType::SIGMOID && sn.in0 == raw_g &&
                                find_def(d_sig, raw_g) == find_def(d_g, raw_g)) {
                                std::vector<int> inter = {d_g, d_sig};
                                if (validate_fold(root, inter, {raw_g, up_s})) {
                                    OpNode rep;
                                    rep.op        = OpType::SWIGLU;
                                    rep.layer_idx = rn.layer_idx;
                                    rep.in0       = raw_g;
                                    rep.in1       = up_s;
                                    rep.out       = rn.out;
                                    commit_fold(root, inter, std::move(rep), "SwiGLU(3 ops -> 1 SWIGLU)");
                                    matched_swiglu = true;
                                }
                            }
                        }
                    }
                }
                if (matched_swiglu) break;
            }

            // ----------------------------------------------------------------
            // Pattern (d): GeGLU — EW_MUL(GELU(gate), up)
            // ----------------------------------------------------------------
            if (rn.op == OpType::EW_MUL && !rn.in0.empty() && !rn.in1.empty()) {
                bool matched_geglu = false;
                for (int swap_ab = 0; swap_ab < 2 && !matched_geglu; ++swap_ab) {
                    const std::string& g_act = swap_ab ? rn.in1 : rn.in0;
                    const std::string& up_s  = swap_ab ? rn.in0 : rn.in1;
                    const int d_g = find_def(root, g_act);
                    if (d_g < 0) continue;
                    const OpNode& gn = ops[static_cast<size_t>(d_g)];
                    if (gn.op == OpType::GELU && !gn.in0.empty()) {
                        std::vector<int> inter = {d_g};
                        if (validate_fold(root, inter, {gn.in0, up_s})) {
                            OpNode rep;
                            rep.op        = OpType::GEGLU;
                            rep.layer_idx = rn.layer_idx;
                            rep.in0       = gn.in0;
                            rep.in1       = up_s;
                            rep.out       = rn.out;
                            commit_fold(root, inter, std::move(rep), "GeGLU(2 ops -> 1 GEGLU)");
                            matched_geglu = true;
                        }
                    }
                }
                if (matched_geglu) break;
            }

            // ----------------------------------------------------------------
            // Pattern (e): SiLU — EW_MUL(x, SIGMOID(x))
            // ----------------------------------------------------------------
            if (rn.op == OpType::EW_MUL && !rn.in0.empty() && !rn.in1.empty()) {
                bool matched_silu = false;
                for (int swap_ab = 0; swap_ab < 2 && !matched_silu; ++swap_ab) {
                    const std::string& x_s   = swap_ab ? rn.in1 : rn.in0;
                    const std::string& sig_s = swap_ab ? rn.in0 : rn.in1;
                    const int d_sig = find_def(root, sig_s);
                    if (d_sig < 0) continue;
                    const OpNode& sn = ops[static_cast<size_t>(d_sig)];
                    if (sn.op == OpType::SIGMOID && sn.in0 == x_s &&
                        find_def(d_sig, x_s) == find_def(root, x_s)) {
                        std::vector<int> inter = {d_sig};
                        if (validate_fold(root, inter, {x_s})) {
                            OpNode rep;
                            rep.op        = OpType::SILU;
                            rep.layer_idx = rn.layer_idx;
                            rep.in0       = x_s;
                            rep.out       = rn.out;
                            commit_fold(root, inter, std::move(rep), "SiLU(2 ops -> 1 SILU)");
                            matched_silu = true;
                        }
                    }
                }
                if (matched_silu) break;
            }
        }
    }
}

// ============================================================================
// Pass 1b & 1c: Canonicalization & Target Capability Lowering
// ============================================================================
bool pass_canonicalize_and_lower(std::vector<OpNode>&            ops,
                                 const TargetCapabilities&       caps,
                                 std::string&                    out_err,
                                 const std::vector<std::string>& output_slots) {
    // Track slots produced by dim-1 reductions so we don't swap broadcast scalars into in0
    std::unordered_set<std::string> scalar_slots;
    for (const auto& op : ops) {
        if ((op.op == OpType::REDUCE_MEAN || op.op == OpType::REDUCE_SUM || op.op == OpType::REDUCE_MAX) &&
            (op.attr.axis == -1 || op.attr.axis == 1)) {
            scalar_slots.insert(op.out);
        } else {
            scalar_slots.erase(op.out);
        }
    }

    // 1b. Canonicalize commutative EW_ADD so a dying operand sits in in0 (enables in-place FusedResidualNorm & coalescing)
    for (int i = 0; i < static_cast<int>(ops.size()); ++i) {
        auto& node = ops[static_cast<size_t>(i)];
        if (node.op == OpType::EW_ADD && !node.in0.empty() && !node.in1.empty() &&
            !scalar_slots.count(node.in0) && !scalar_slots.count(node.in1)) {
            const bool in0_live = slot_read_after(ops, i, node.in0);
            const bool in1_live = slot_read_after(ops, i, node.in1);
            if (in0_live && !in1_live && node.in1 != "tokens" && node.in1 != "inputs") {
                std::swap(node.in0, node.in1);
            }
        }
    }

    // 1c. Target capability check & principled automatic lowering
    for (int i = 0; i < static_cast<int>(ops.size()); ++i) {
        auto& node = ops[static_cast<size_t>(i)];
        if (!caps.supports_op(node.op)) {
            if (node.op == OpType::CASCADE_GQA_ATTENTION && caps.supports_op(OpType::GQA_ATTENTION)) {
                node.op = OpType::GQA_ATTENTION;
                node.cache_refs.clear();
                continue;
            }
            if (node.op == OpType::EW_ADD && caps.supports_op(OpType::RESIDUAL_ADD) &&
                !node.in0.empty() && !node.in1.empty() &&
                !scalar_slots.count(node.in0) && !scalar_slots.count(node.in1) &&
                node.in0 != "tokens" && node.in0 != "inputs" &&
                !slot_read_after(ops, i, node.in0, &output_slots) && !is_pinned_output(node.out, &output_slots)) {
                const std::string old_out = node.out;
                node.op  = OpType::RESIDUAL_ADD;
                node.out = node.in0;
                // Rewrite downstream reads of old_out -> node.in0 until old_out is redefined
                for (int j = i + 1; j < static_cast<int>(ops.size()); ++j) {
                    auto& nxt = ops[static_cast<size_t>(j)];
                    if (nxt.in0 == old_out) nxt.in0 = node.in0;
                    if (nxt.in1 == old_out) nxt.in1 = node.in0;
                    if (nxt.in2 == old_out) nxt.in2 = node.in0;
                    if (writes_slot(nxt, old_out)) break;
                }
                continue;
            }
            out_err = "Target backend '" + caps.target_name + "' does not support op '" +
                      std::string(op_type_name(node.op)) + "'";
            return false;
        }
    }
    return true;
}

// ============================================================================
// Pass 2: General DAG Def-Use N-Way Same-Input LINEAR Hoisting (N >= 2, uncapped)
// ============================================================================
void pass_hoist_independent_linears(std::vector<OpNode>& ops) {
    const size_t n_ops = ops.size();
    for (size_t i = 0; i < n_ops; ++i) {
        if (ops[i].op != OpType::LINEAR || ops[i].in0.empty() || ops[i].out == ops[i].in0) {
            continue;
        }
        const std::string base_in = ops[i].in0;
        const int         layer   = ops[i].layer_idx;
        size_t            insert_pos = i + 1;

        for (size_t j = i + 1; j < n_ops; ++j) {
            if (ops[j].layer_idx != layer) break;
            if (writes_slot(ops[j], base_in)) break;
            if (ops[j].op == OpType::LINEAR && ops[j].in0 == base_in && ops[j].out != base_in) {
                // Verify hoisting ops[j] before [insert_pos, j) preserves exact Def-Use & WAW/WAR hazards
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
                }
            }
        }
    }
}

// ============================================================================
// Pass 5: Strategy-Driven Capability & Quantization-Aware Fusion Plan
// ============================================================================
void pass_build_fused_exec_plan(CompiledIR&               compiled,
                                const TensorShapeMap&     weight_shapes,
                                const TargetCapabilities& caps) {
    compiled.exec_plan.clear();
    const auto& ops      = compiled.ir.ops;
    const int   n        = static_cast<int>(ops.size());
    const int   slice_op = compiled.prefill_last_token_slice_op;

    auto crosses_slice = [&](int begin, int end) {
        return slice_op > begin && slice_op < end;
    };

    auto lookup_weight_dtype = [&](const std::string& w) -> DType {
        if (w.empty()) return DType::UNKNOWN;
        auto it = weight_shapes.find(w);
        return (it != weight_shapes.end()) ? it->second.dtype : DType::UNKNOWN;
    };

    auto is_residual_or_add = [](const OpNode& op) {
        return op.op == OpType::RESIDUAL_ADD ||
               (op.op == OpType::EW_ADD && !op.in1.empty());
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
        if (op.op == OpType::SOFTMAX && (op.attr.axis == -1 || op.attr.axis == 1) && !op.in0.empty()) {
            return true;
        }
        if (op.op == OpType::LOGIT_SOFTCAP && !op.in0.empty()) return true;
        return false;
    };

    bool want_fuse_router_topk = false;
    if (caps.fuse_moe_router_topk) {
        for (const auto& ms : compiled.moe_schedules) {
            if (ms.fuse_router_topk) {
                want_fuse_router_topk = true;
                break;
            }
        }
    }

    auto fast_quant_allows = [&](DType dt) {
        if (caps.fast_quant_mask == 0 || dt == DType::UNKNOWN) return true;
        return caps.has_fast_quant(dt);
    };

    int i = 0;
    while (i < n) {
        // 1. Order-independent FusedGateUpSwiGLU / FusedGateUpGeGLU:
        //    Matches [LINEAR(a), LINEAR(b), SWIGLU/GEGLU(gate, up)] in EITHER (gate, up) or (up, gate) order!
        if (i + 2 < n && !crosses_slice(i, i + 3)) {
            const auto& a = ops[static_cast<size_t>(i)];
            const auto& b = ops[static_cast<size_t>(i + 1)];
            const auto& s = ops[static_cast<size_t>(i + 2)];
            const bool is_swiglu = (s.op == OpType::SWIGLU && caps.fuse_gate_up_swiglu);
            const bool is_geglu  = (s.op == OpType::GEGLU  && caps.fuse_gate_up_geglu);
            if ((is_swiglu || is_geglu) &&
                a.op == OpType::LINEAR && b.op == OpType::LINEAR &&
                a.layer_idx == b.layer_idx && b.layer_idx == s.layer_idx &&
                !a.in0.empty() && a.in0 == b.in0 &&
                a.out != a.in0 && b.out != a.in0 && a.out != b.out &&
                !slot_read_after(ops, i + 2, a.out) && !slot_read_after(ops, i + 2, b.out)) {
                int gate_idx = -1, up_idx = -1;
                if (s.in0 == a.out && s.in1 == b.out) {
                    gate_idx = i;
                    up_idx   = i + 1;
                } else if (s.in0 == b.out && s.in1 == a.out) {
                    gate_idx = i + 1;
                    up_idx   = i;
                }
                if (gate_idx >= 0) {
                    const DType da = lookup_weight_dtype(a.weight);
                    const DType db = lookup_weight_dtype(b.weight);
                    const DType fused_dt = (da == db) ? da : DType::UNKNOWN;
                    if (caps.can_fuse_quant(da, db) && fast_quant_allows(fused_dt)) {
                        compiled.exec_plan.push_back({
                            is_swiglu ? FusedStepKind::FusedGateUpSwiGLU : FusedStepKind::FusedGateUpGeGLU,
                            i, i + 3, fused_dt, gate_idx, up_idx
                        });
                        i += 3;
                        continue;
                    }
                }
            }
        }

        // 2. General N-Way Parallel Same-Input LINEAR fusion (N=3 -> FusedQKV, N=2 or N>=4 -> FusedParallelLinear)
        if ((caps.fuse_qkv || caps.fuse_parallel_linear) &&
            ops[static_cast<size_t>(i)].op == OpType::LINEAR &&
            !ops[static_cast<size_t>(i)].in0.empty() &&
            ops[static_cast<size_t>(i)].out != ops[static_cast<size_t>(i)].in0) {
            const auto& base = ops[static_cast<size_t>(i)];
            const DType d0   = lookup_weight_dtype(base.weight);
            DType fused_dt   = d0;
            std::unordered_set<std::string> outs;
            outs.insert(base.out);

            int end = i + 1;
            while (end < n && !crosses_slice(i, end + 1)) {
                const auto& cur = ops[static_cast<size_t>(end)];
                if (cur.op != OpType::LINEAR || cur.layer_idx != base.layer_idx ||
                    cur.in0 != base.in0 || cur.out == base.in0 || outs.count(cur.out)) {
                    break;
                }
                const DType dc = lookup_weight_dtype(cur.weight);
                if (!caps.can_fuse_quant(d0, dc)) break;
                if (dc != fused_dt) fused_dt = DType::UNKNOWN;
                outs.insert(cur.out);
                ++end;
            }
            const int count = end - i;
            if (count == 3 && caps.fuse_qkv) {
                compiled.exec_plan.push_back({FusedStepKind::FusedQKV, i, i + 3, fused_dt, -1, -1});
                i += 3;
                continue;
            }
            if (count >= 2 && caps.fuse_parallel_linear) {
                compiled.exec_plan.push_back({FusedStepKind::FusedParallelLinear, i, end, fused_dt, -1, -1});
                i = end;
                continue;
            }
        }

        // 3. FusedRopeCache: ROPE_NEOX + (CACHE_APPEND | CACHE_RING) when r.out has no other consumers
        if (caps.fuse_rope_cache && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& r = ops[static_cast<size_t>(i)];
            const auto& c = ops[static_cast<size_t>(i + 1)];
            if (r.op == OpType::ROPE_NEOX && !r.attr.rope_2d && !r.attr.rope_3d &&
                (c.op == OpType::CACHE_APPEND || c.op == OpType::CACHE_RING) &&
                r.layer_idx == c.layer_idx && r.out == c.in0 &&
                !slot_read_after(ops, i + 1, r.out)) {
                compiled.exec_plan.push_back({FusedStepKind::FusedRopeCache, i, i + 2, DType::UNKNOWN, -1, -1});
                i += 2;
                continue;
            }
        }

        // 4. FusedResidualNorm: (RESIDUAL_ADD | EW_ADD) + RMS_NORM (including add_one_weight)
        if (caps.fuse_residual_norm && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& r  = ops[static_cast<size_t>(i)];
            const auto& rn = ops[static_cast<size_t>(i + 1)];
            if (is_residual_or_add(r) && rn.op == OpType::RMS_NORM &&
                !rn.weight.empty() && r.out == rn.in0 && rn.out != r.out) {
                // For EW_ADD, require in0 to die at step i (so Pass 6 coalesces r.out onto r.in0 in-place)
                const bool ew_inplace_ok = (r.op == OpType::RESIDUAL_ADD) ||
                                           (!slot_read_after(ops, i + 1, r.in0, &compiled.ir.output_slots) &&
                                            r.in0 != "tokens" && r.in0 != "inputs" &&
                                            !is_pinned_output(r.out, &compiled.ir.output_slots));
                if (ew_inplace_ok) {
                    const DType drn = lookup_weight_dtype(rn.weight);
                    compiled.exec_plan.push_back({FusedStepKind::FusedResidualNorm, i, i + 2, drn, -1, -1});
                    i += 2;
                    continue;
                }
            }
        }

        // 5. FusedLinearResidual: LINEAR + (RESIDUAL_ADD | EW_ADD) when LINEAR output is single-consumer
        if (caps.fuse_linear_residual && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& lin = ops[static_cast<size_t>(i)];
            const auto& add = ops[static_cast<size_t>(i + 1)];
            if (lin.op == OpType::LINEAR && is_residual_or_add(add) &&
                lin.layer_idx == add.layer_idx &&
                (add.in0 == lin.out || add.in1 == lin.out) &&
                !slot_read_after(ops, i + 1, lin.out)) {
                const DType dl = lookup_weight_dtype(lin.weight);
                if (fast_quant_allows(dl)) {
                    compiled.exec_plan.push_back({FusedStepKind::FusedLinearResidual, i, i + 2, dl, -1, -1});
                    i += 2;
                    continue;
                }
            }
        }

        // 5a. FusedNormAdaLN: (RMS_NORM | LAYER_NORM) + ADALN_MODULATE (scale/shift)
        if (caps.fuse_norm_adaln && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& nm  = ops[static_cast<size_t>(i)];
            const auto& ada = ops[static_cast<size_t>(i + 1)];
            if ((nm.op == OpType::RMS_NORM || nm.op == OpType::LAYER_NORM) &&
                ada.op == OpType::ADALN_MODULATE &&
                ada.attr.mod_shift_off >= 0 && ada.attr.mod_scale_off >= 0 &&
                nm.layer_idx == ada.layer_idx && nm.out == ada.in0 &&
                !slot_read_after(ops, i + 1, nm.out)) {
                compiled.exec_plan.push_back({FusedStepKind::FusedNormAdaLN, i, i + 2, DType::UNKNOWN, -1, -1});
                i += 2;
                continue;
            }
        }

        // 5a2. FusedGateResidual: ADALN_MODULATE(gate_scale) + (EW_ADD | RESIDUAL_ADD)
        if (caps.fuse_gate_residual && i + 1 < n && !crosses_slice(i, i + 2)) {
            const auto& gt  = ops[static_cast<size_t>(i)];
            const auto& add = ops[static_cast<size_t>(i + 1)];
            if (gt.op == OpType::ADALN_MODULATE && gt.attr.mod_shift_off == -2 &&
                is_residual_or_add(add) && gt.layer_idx == add.layer_idx &&
                (add.in0 == gt.out || add.in1 == gt.out) &&
                !slot_read_after(ops, i + 1, gt.out)) {
                compiled.exec_plan.push_back({FusedStepKind::FusedGateResidual, i, i + 2, DType::UNKNOWN, -1, -1});
                i += 2;
                continue;
            }
        }

        // 5b. FusedMoeRouterTopK: @optimize(moe) router scoring chain + TOPK fused in ONE kernel
        if (want_fuse_router_topk && is_router_score_op(ops[static_cast<size_t>(i)])) {
            const auto& first = ops[static_cast<size_t>(i)];
            std::unordered_set<std::string> wset;
            if (!first.weight.empty()) wset.insert(first.weight);
            int end = i + 1;
            int fused_topk_end = -1;
            while (end < n && !crosses_slice(i, end + 1)) {
                const auto& prev = ops[static_cast<size_t>(end - 1)];
                const auto& cur  = ops[static_cast<size_t>(end)];
                if (cur.layer_idx != first.layer_idx) break;
                if (cur.in0 != prev.out || is_pinned_output(prev.out, &compiled.ir.output_slots)) break;
                if (slot_read_after(ops, end, prev.out, &compiled.ir.output_slots)) break;
                if (cur.op == OpType::TOPK) {
                    fused_topk_end = end + 1;
                    break;
                }
                if (!is_router_score_op(cur)) break;
                if (!cur.weight.empty() && !wset.count(cur.weight) && wset.size() >= 4u) break;
                if (!cur.weight.empty()) wset.insert(cur.weight);
                ++end;
            }
            if (fused_topk_end > i + 1) {
                compiled.exec_plan.push_back({FusedStepKind::FusedMoeRouterTopK, i, fused_topk_end, DType::F32, -1, -1});
                i = fused_topk_end;
                continue;
            }
        }

        // 6. FusedElemChain: contiguous run (len >= 2) of pure single-input pointwise ops
        //    (including 1D-weight broadcast EW_ADD/EW_SUB/EW_MUL/EW_DIV & SCALE) with dying intermediates
        //    and at most 4 distinct weight buffers (fits cleanly within WebGPU's 8-storage-buffer limit).
        if (caps.fuse_elem_chain && is_elem_chain_op(ops[static_cast<size_t>(i)])) {
            const auto& first = ops[static_cast<size_t>(i)];
            std::unordered_set<std::string> wset;
            if (!first.weight.empty()) wset.insert(first.weight);
            int end = i + 1;
            while (end < n && !crosses_slice(i, end + 1)) {
                const auto& prev = ops[static_cast<size_t>(end - 1)];
                const auto& cur  = ops[static_cast<size_t>(end)];
                if (cur.layer_idx != first.layer_idx || !is_elem_chain_op(cur)) break;
                if (cur.in0 != prev.out || is_pinned_output(prev.out, &compiled.ir.output_slots)) break;
                if (slot_read_after(ops, end, prev.out, &compiled.ir.output_slots)) break;
                if (!cur.weight.empty() && !wset.count(cur.weight) && wset.size() >= 4u) break;
                if (!cur.weight.empty()) wset.insert(cur.weight);
                ++end;
            }
            if (end - i >= 2) {
                compiled.exec_plan.push_back({FusedStepKind::FusedElemChain, i, end, DType::F32, -1, -1});
                i = end;
                continue;
            }
        }

        const DType dw = lookup_weight_dtype(ops[static_cast<size_t>(i)].weight);
        compiled.exec_plan.push_back({FusedStepKind::SingleOp, i, i + 1, dw, -1, -1});
        i += 1;
    }
}

// ============================================================================
// Pass 6: Post-Fusion Liveness Interval Coloring & In-Place Coalescing
// ============================================================================
void pass_allocate_phys_bufs_post_fusion(CompiledIR& compiled) {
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

    std::unordered_set<std::string> pinned_outputs;
    pinned_outputs.insert("logits");
    for (const auto& os : compiled.ir.output_slots) {
        if (!os.empty()) pinned_outputs.insert(os);
    }

    auto touch = [&](const std::string& s, int step_i) {
        if (s.empty() || s == "tokens" || s == "inputs") return;
        auto dim_it = compiled.slot_feature_dims.find(s);
        if (dim_it == compiled.slot_feature_dims.end() || dim_it->second <= 0) return;
        auto& r = ranges[s];
        r.name  = s;
        r.dim   = dim_it->second;
        r.start = std::min(r.start, step_i);
        r.end   = std::max(r.end, step_i);
        if (compiled.ir.input_slot_dims.count(s)) {
            r.pinned = true;
            r.start  = 0;
        }
        if (pinned_outputs.count(s)) {
            r.pinned = true;
            r.end    = std::max(r.end, static_cast<int>(plan.size()));
        }
    };

    // Track coalescing candidates: (src_slot -> dst_slot) at step_i for EW_ADD in-place buffer sharing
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
                // Fused-away gate/up intermediate slots need ZERO physical buffers!
                const auto& a = ops[static_cast<size_t>(step.op_begin)];
                const auto& s = ops[static_cast<size_t>(step.op_begin + 2)];
                touch(a.in0, si);
                touch(s.out, si);
                break;
            }
            case FusedStepKind::FusedRopeCache: {
                // Fused-away rope output intermediate slot needs ZERO physical buffer!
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
                // Fused-away linear output intermediate slot needs ZERO physical buffer!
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
                // Fused-away pointwise intermediate slots need ZERO physical buffers!
                const auto& first = ops[static_cast<size_t>(step.op_begin)];
                const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
                touch(first.in0, si);
                touch(last.out, si);
                break;
            }
            case FusedStepKind::FusedMoeRouterTopK: {
                // Fused-away router score intermediates need ZERO physical buffers!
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

    // Build coalescing chains: dst inherits src's physical buffer when src dies at step_i & same dim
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
        // Merge dst into root's live range so both map to the exact same physical buffer!
        already_extended.insert(h.src);
        coalesce_parent[h.dst] = root;
        ranges[root].end = std::max(ranges[root].end, dit->second.end);
    }

    std::vector<LiveRange> sorted;
    sorted.reserve(ranges.size());
    for (auto& kv : ranges) {
        if (coalesce_parent.count(kv.first)) continue; // allocated via its coalesced root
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

    // Assign coalesced children the exact same physical buffer ID as their root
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
    result.ir               = ir;
    result.moe_schedules    = ir.moe_schedules;
    result.serving_schedule = ir.serving_schedule;
    result.compute_schedule = ir.compute_schedule;
    for (int eid : cfg.get_int_vec("eos_ids")) {
        if (eid >= 0 && std::find(result.eos_ids.begin(), result.eos_ids.end(), eid) == result.eos_ids.end()) {
            result.eos_ids.push_back(static_cast<int32_t>(eid));
        }
    }

    auto fail = [&](const std::string& msg) {
        if (out_error) *out_error = msg;
        return false;
    };

    if (result.compute_schedule.enabled) {
        if (result.compute_schedule.kv_precision.has_value()) {
            const DType kdt = *result.compute_schedule.kv_precision;
            if (kdt != DType::F16 && kdt != DType::BF16 && kdt != DType::F32) {
                return fail("ComputeSchedule kv_precision must be f16, bf16, or f32");
            }
        }
        if (result.compute_schedule.attn_block_k <= 0) {
            return fail("ComputeSchedule flash_attention block_k must be > 0");
        }
    }

    TargetCapabilities eff_caps = caps;
    if (result.compute_schedule.enabled) {
        if (result.compute_schedule.fuse_projections.has_value()) {
            const bool en = *result.compute_schedule.fuse_projections;
            eff_caps.fuse_qkv             = en;
            eff_caps.fuse_parallel_linear = en;
            eff_caps.fuse_gate_up_swiglu  = en;
            eff_caps.fuse_gate_up_geglu   = en;
        }
        if (result.compute_schedule.fuse_epilogues.has_value()) {
            const bool en = *result.compute_schedule.fuse_epilogues;
            eff_caps.fuse_residual_norm   = en;
            eff_caps.fuse_rope_cache      = en;
            eff_caps.fuse_linear_residual = en;
            eff_caps.fuse_elem_chain      = en;
            eff_caps.fuse_norm_adaln      = eff_caps.fuse_norm_adaln && en;
            eff_caps.fuse_gate_residual   = eff_caps.fuse_gate_residual && en;
        }
    }
    result.target_caps = eff_caps;

    if (result.ir.ops.empty()) {
        return fail("ModelIR has no ops");
    }

    result.raw_ops_before_opt = static_cast<int>(result.ir.ops.size());

    // Pass 1a: Identity SCALE(1.0) DCE
    pass_eliminate_identity_scale(result.ir.ops, result.ir.output_slots);

    // Pass 1.5: Algebraic Custom-Block Subgraph Folding (RMSNorm/LayerNorm/SwiGLU/GeGLU/SiLU/L2Norm)
    pass_fold_custom_blocks(result.ir.ops, result.folded_custom_blocks, result.ir.output_slots);

    // Pass 1b & 1c: Canonicalization & capability lowering
    {
        std::string pass_err;
        if (!pass_canonicalize_and_lower(result.ir.ops, eff_caps, pass_err, result.ir.output_slots)) {
            return fail(pass_err);
        }
    }

    // Pass 2: General DAG Def-Use N-Way same-input LINEAR hoisting (N >= 2)
    pass_hoist_independent_linears(result.ir.ops);

    // Pass 2b: Propagate @optimize(<moe_fn>) MoeScheduleSpec attributes onto MOE_DISPATCH nodes
    if (!result.moe_schedules.empty()) {
        const auto& default_sched = result.moe_schedules.front();
        for (auto& node : result.ir.ops) {
            if (node.op != OpType::MOE_DISPATCH) continue;
            const MoeScheduleSpec* matched = &default_sched;
            for (const auto& ms : result.moe_schedules) {
                if (!ms.target_fn.empty() && !node.weight.empty() &&
                    node.weight.find(ms.target_fn) != std::string::npos) {
                    matched = &ms;
                    break;
                }
            }
            if (matched->block_m > 0) {
                node.attr.moe_block_m = matched->block_m;
            }
            const bool is_ref = (matched->strategy == "reference" ||
                                 matched->strategy == "loop" ||
                                 matched->strategy == "naive");
            node.attr.moe_grouped_gemm  = !is_ref;
            node.attr.moe_fuse_gate_up  = matched->fuse_gate_up_act;
            if (matched->strategy.find("capacity_drop") != std::string::npos) {
                node.attr.moe_capacity_drop = true;
            }
        }
    }

    const int   cfg_n_ctx     = cfg.get_int("n_ctx", 512);
    const int   cfg_n_embd    = cfg.get_int("n_embd", 0);
    const int   cfg_n_head    = cfg.get_int("n_head", 0);
    const int   cfg_n_head_kv = cfg.get_int("n_head_kv", 0);
    const int   cfg_head_dim  = cfg.get_int("head_dim", 0);
    const int   cfg_n_vocab   = cfg.get_any_or<int>({"n_vocab", "n_cls"}, 0);
    const float cfg_rope_base = cfg.get_float("rope_base", 10000.0f);
    const float cfg_rms_eps   = cfg.get_float("rms_eps", 1e-6f);
    const int   cfg_hc_count  = std::max(1, cfg.get_int("hc_count", 1));

    // Register declared cached_vars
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

    // Pass 3: Deterministic Static Shape Propagation & Exact Cache Accounting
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

    int cfg_input_dim = (ir.input_feature_dim > 0)
                            ? ir.input_feature_dim
                            : cfg.get_any_or<int>({"input_dim", "in_dim", "n_mels"}, 0);
    if (cfg_input_dim <= 0) {
        int scalar_fallback = 0;
        for (const auto& node : result.ir.ops) {
            if (node.in0 == "inputs" && !node.weight.empty() &&
                (node.op == OpType::LINEAR || node.op == OpType::CONV1D ||
                 node.op == OpType::RMS_NORM || node.op == OpType::LAYER_NORM ||
                 node.op == OpType::GROUP_NORM || node.op == OpType::EW_MUL ||
                 node.op == OpType::EW_ADD)) {
                const int w_in = lookup_weight_in_dim(weight_shapes, node.weight);
                if (w_in > 1 || (w_in == 1 && node.op != OpType::EW_MUL && node.op != OpType::EW_ADD)) {
                    cfg_input_dim = w_in;
                    break;
                }
                if (w_in == 1 && scalar_fallback == 0) scalar_fallback = 1;
            }
        }
        if (cfg_input_dim <= 0 && scalar_fallback > 0) cfg_input_dim = scalar_fallback;
    }
    if (cfg_input_dim > 0) {
        set_slot_dim("inputs", cfg_input_dim);
    }
    for (const auto& [sname, sdim] : result.ir.input_slot_dims) {
        if (sdim > 0) set_slot_dim(sname, sdim);
    }

    const int default_hd = (cfg_head_dim > 0) ? cfg_head_dim : (cfg_n_embd / std::max(1, cfg_n_head));
    result.op_shapes.resize(result.ir.ops.size());

    bool uses_tokens         = false;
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
        if (!node.weight.empty()) {
            auto wit = weight_shapes.find(node.weight);
            if (wit != weight_shapes.end()) sh.weight_dtype = wit->second.dtype;
        }

        if (node.in0 == "tokens") uses_tokens = true;
        const bool axis_cross_token =
            (node.op == OpType::REDUCE_MEAN || node.op == OpType::REDUCE_SUM ||
             node.op == OpType::REDUCE_MAX || node.op == OpType::SOFTMAX ||
             node.op == OpType::CONCAT || node.op == OpType::REPEAT) &&
            (node.attr.axis == 0 || node.attr.axis == -2);
        bool is_op_cross_token = op_traits(node.op).is_cross_token || axis_cross_token;
        if ((node.op == OpType::GQA_ATTENTION || node.op == OpType::CASCADE_GQA_ATTENTION) &&
            slot_to_cache.count(node.in1) > 0 && slot_to_cache.count(node.in2) > 0) {
            // Both K and V are already-written cache views (e.g. Gemma-4 cross-layer KV sharing
            // or final-layer GQA after KV cache write): each query row is independent, so prefill
            // can slice Q and live activations down to L=1 before this op.
            is_op_cross_token = false;
        }
        if (is_op_cross_token) {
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
                if (out_dim <= 0 && node.out == "logits") {
                    out_dim = (ir.output_feature_dim > 0) ? ir.output_feature_dim : cfg_n_vocab;
                }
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
                    } else if (default_hd > 0 && sh.n_head > 0 && d == sh.n_head * default_hd) {
                        nh = sh.n_head;
                        hd = default_hd;
                    } else if (default_hd > 0 && sh.n_head_kv > 0 && d == sh.n_head_kv * default_hd) {
                        nh = sh.n_head_kv;
                        hd = default_hd;
                    } else if (default_hd > 0 && (d % default_hd) == 0) {
                        hd = default_hd;
                        nh = d / hd;
                    } else if (sh.n_head > 0 && (d % sh.n_head) == 0) {
                        nh = sh.n_head;
                        hd = d / nh;
                    } else if (sh.n_head_kv > 0 && (d % sh.n_head_kv) == 0) {
                        nh = sh.n_head_kv;
                        hd = d / nh;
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
                int hd       = node.attr.head_dim;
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
                sh.scale    = (node.attr.scale > 0.0f) ? node.attr.scale
                                                       : (1.0f / std::sqrt(static_cast<float>(std::max(1, hd))));
                set_slot_dim(node.out, sh.in0_dim);
                sh.out_dim  = sh.in0_dim;
                break;
            }
            case OpType::BIDIR_ATTENTION:
            case OpType::CROSS_ATTENTION: {
                const int d  = sh.in0_dim;
                const int nh = std::max(1, sh.n_head);
                const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim : (d / nh);
                sh.head_dim  = hd;
                sh.scale     = (node.attr.scale > 0.0f) ? node.attr.scale
                                                        : (1.0f / std::sqrt(static_cast<float>(std::max(1, hd))));
                set_slot_dim(node.out, d);
                sh.out_dim   = d;
                break;
            }
            case OpType::CONV1D: {
                int out_c = sh.in0_dim;
                auto wit = weight_shapes.find(node.weight);
                if (wit != weight_shapes.end() && wit->second.dims.size() >= 2) {
                    out_c = static_cast<int>(wit->second.dims.back());
                } else if (wit != weight_shapes.end() && wit->second.dims.size() == 1) {
                    out_c = static_cast<int>(wit->second.dims[0]);
                }
                if (out_c > 0) {
                    set_slot_dim(node.out, out_c);
                    sh.out_dim = out_c;
                }
                break;
            }
            case OpType::EW_MUL:
            case OpType::EW_ADD:
            case OpType::EW_SUB:
            case OpType::EW_DIV:
            case OpType::EW_MINMAX: {
                int rhs_dim = sh.in1_dim;
                if (node.in1.empty() && !node.weight.empty()) {
                    rhs_dim = lookup_weight_in_dim(weight_shapes, node.weight);
                }
                if (sh.in0_dim > 1 && rhs_dim > 1 && sh.in0_dim != rhs_dim) {
                    return fail("Op " + std::string(op_type_name(node.op)) + " #" + std::to_string(idx) +
                                " dim mismatch: " + std::to_string(sh.in0_dim) + " vs " + std::to_string(rhs_dim));
                }
                const int d = std::max(sh.in0_dim, rhs_dim);
                set_slot_dim(node.out, d);
                sh.out_dim = d;
                break;
            }
            case OpType::REDUCE_MEAN:
            case OpType::REDUCE_SUM:
            case OpType::REDUCE_MAX: {
                const int out_d = (node.attr.axis == 0 || node.attr.axis == -2)
                                      ? sh.in0_dim
                                      : 1;
                if (out_d > 0) {
                    set_slot_dim(node.out, out_d);
                    sh.out_dim = out_d;
                }
                break;
            }
            case OpType::MATMUL: {
                const int out_d = node.attr.transpose_b
                                      ? ((sh.in0_dim > 0) ? sh.in0_dim : std::max(1, sh.in1_dim))
                                      : ((sh.in1_dim > 0) ? sh.in1_dim : sh.in0_dim);
                if (out_d > 0) {
                    set_slot_dim(node.out, out_d);
                    sh.out_dim = out_d;
                }
                break;
            }
            case OpType::CONCAT: {
                int out_d = 0;
                if (node.attr.axis == 0 || node.attr.axis == -2) {
                    out_d = (sh.in0_dim > 0) ? sh.in0_dim : sh.in1_dim;
                } else {
                    out_d = sh.in0_dim + sh.in1_dim + (node.in2.empty() ? 0 : sh.in2_dim);
                }
                if (out_d > 0) {
                    set_slot_dim(node.out, out_d);
                    sh.out_dim = out_d;
                }
                break;
            }
            case OpType::REPEAT: {
                int out_d = sh.in0_dim;
                if (node.attr.repeats <= 0 && node.attr.reshape_dim > 0) {
                    out_d = node.attr.reshape_dim;
                } else if (node.attr.repeats == 1 && node.attr.reshape_dim > 0 && node.attr.reshape_dim != sh.in0_dim) {
                    out_d = node.attr.reshape_dim;
                } else if (node.attr.axis != 0 && node.attr.axis != -2 && sh.in0_dim > 0) {
                    out_d = sh.in0_dim * std::max(1, node.attr.repeats);
                }
                if (out_d > 0) {
                    set_slot_dim(node.out, out_d);
                    sh.out_dim = out_d;
                }
                break;
            }
            case OpType::WHERE: {
                const int out_d = std::max({sh.in0_dim, sh.in1_dim, sh.in2_dim});
                if (out_d > 0) {
                    set_slot_dim(node.out, out_d);
                    sh.out_dim = out_d;
                }
                break;
            }
            case OpType::CONV2D:
            case OpType::CONV3D:
            case OpType::CONV_TRANSPOSE_1D: {
                int out_c = sh.in0_dim;
                auto wit = weight_shapes.find(node.weight);
                if (wit != weight_shapes.end() && !wit->second.dims.empty()) {
                    out_c = static_cast<int>(wit->second.dims.back());
                }
                if (out_c > 0) {
                    set_slot_dim(node.out, out_c);
                    sh.out_dim = out_c;
                }
                break;
            }
            case OpType::DEPTH_TO_SPACE_3D: {
                const int up_prod = std::max(1, node.attr.up_t) * std::max(1, node.attr.up_h) * std::max(1, node.attr.up_w);
                if (sh.in0_dim > 0) {
                    const int out_c = std::max(1, sh.in0_dim / up_prod);
                    set_slot_dim(node.out, out_c);
                    sh.out_dim = out_c;
                }
                break;
            }
            case OpType::SLICE: {
                if (node.attr.axis == 0 || node.attr.axis == -2) {
                    if (sh.in0_dim > 0) {
                        set_slot_dim(node.out, sh.in0_dim);
                        sh.out_dim = sh.in0_dim;
                    }
                    break;
                }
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
            case OpType::SCALE: {
                int d = sh.in0_dim;
                if (node.in0.empty() && !node.weight.empty()) {
                    if (node.attr.reshape_dim > 0) {
                        d = node.attr.reshape_dim;
                    } else {
                        d = lookup_weight_in_dim(weight_shapes, node.weight);
                    }
                }
                if (d > 0) {
                    set_slot_dim(node.out, d);
                    sh.out_dim = d;
                }
                break;
            }
            case OpType::RMS_NORM:
            case OpType::LAYER_NORM:
            case OpType::GROUP_NORM:
            case OpType::SPATIAL_2D:
            case OpType::SNAKE_BETA:
            case OpType::APPLY_ROPE:
            case OpType::ADALN_MODULATE:
            case OpType::SOFTMAX:
            case OpType::RELU:
            case OpType::GELU:
            case OpType::SILU:
            case OpType::SIGMOID:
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
            case OpType::ADD_SCALAR:
            case OpType::MEAN_POOL:
            case OpType::L2_NORM:
            case OpType::TRANSPOSE:
            case OpType::SWIGLU:
            case OpType::GEGLU:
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
            case OpType::TOPK: {
                const int E = sh.in0_dim;
                const int K = (E > 0) ? std::clamp(node.attr.top_k, 1, E) : std::max(1, node.attr.top_k);
                set_slot_dim(node.out, K);
                sh.out_dim = K;
                const std::string idx_out = !node.out2.empty()
                                                ? node.out2
                                                : (!node.extra_outs.empty() ? node.extra_outs[0] : std::string());
                if (!idx_out.empty()) {
                    set_slot_dim(idx_out, K);
                    sh.extra_out_dims.push_back(K);
                }
                break;
            }
            case OpType::MOE_DISPATCH: {
                if (sh.in1_dim > 0 && sh.in2_dim > 0 && sh.in1_dim != sh.in2_dim) {
                    return fail("Op MOE_DISPATCH #" + std::to_string(idx) +
                                " top_k mismatch between probs (" + std::to_string(sh.in1_dim) +
                                ") and indices (" + std::to_string(sh.in2_dim) + ")");
                }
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
                    for (const auto& eo : node.extra_outs) {
                        set_slot_dim(eo, d);
                        sh.extra_out_dims.push_back(d);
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
                sh.ring_len = (m == CacheMode::Ring)
                                  ? ((node.attr.ring_len > 0) ? node.attr.ring_len : spec.length)
                                  : 0;
                break;
            }
        }
        // Maintain exact slot_to_cache membership: non-cache ops writing to a slot invalidate any
        // prior cache binding on that slot (preserving RESIDUAL_ADD / HC_INJECT in-place semantics).
        if (node.op != OpType::CACHE_APPEND && node.op != OpType::CACHE_RING && node.op != OpType::CACHE_SET) {
            if (node.op != OpType::RESIDUAL_ADD && node.op != OpType::HC_INJECT && !node.out.empty()) {
                slot_to_cache.erase(node.out);
            }
            if (!node.out2.empty()) slot_to_cache.erase(node.out2);
            for (const auto& eo : node.extra_outs) {
                if (!eo.empty()) slot_to_cache.erase(eo);
            }
        }
    }

    size_t total_bytes = 0;
    for (size_t i = 0; i < result.caches.size(); ++i) {
        auto& spec = result.caches[i];
        if (!cache_mode_seen[i] || spec.feature_dim <= 0) {
            return fail("Declared cached_var '" + spec.name + "' is never written by any cache op");
        }
        // Apply @optimize(forward) ComputeSchedule kv_precision override on float Append/Ring KV caches
        if (result.compute_schedule.enabled && result.compute_schedule.kv_precision.has_value() &&
            (spec.mode == CacheMode::Append || spec.mode == CacheMode::Ring) &&
            (spec.dtype == DType::F16 || spec.dtype == DType::BF16 || spec.dtype == DType::F32)) {
            spec.dtype = *result.compute_schedule.kv_precision;
        }
        spec.total_elems = static_cast<size_t>(spec.n_layers) *
                           static_cast<size_t>(spec.feature_dim) *
                           static_cast<size_t>(spec.length);
        spec.total_bytes = dtype_nbytes(spec.dtype, spec.total_elems);
        total_bytes += spec.total_bytes;
    }
    result.total_cache_bytes = total_bytes;

    // Pass 3b: Validate @optimize(forward) ServingSchedule cache-algebra soundness
    if (result.serving_schedule.enabled || !result.serving_schedule.cache_specs.empty()) {
        for (auto& vs : result.serving_schedule.cache_specs) {
            const ResolvedCacheSpec* rc = result.find_cache(vs.cache_name);
            if (!rc) {
                return fail("ServingSchedule references undeclared cached_var '" + vs.cache_name + "'");
            }
            if (vs.kind == VirtualCacheKind::PagedAppend) {
                if (rc->mode != CacheMode::Append) {
                    return fail("Cache-algebra soundness error: PagedAppend cannot be applied to cache '" +
                                vs.cache_name + "' with mode " + std::string(cache_mode_name(rc->mode)) +
                                " (requires Append; use PagedRing for Ring or SlotState for Set/Ring)");
                }
                if (vs.page_size <= 0) {
                    return fail("ServingSchedule PagedAppend cache '" + vs.cache_name + "' requires page_size > 0");
                }
            } else if (vs.kind == VirtualCacheKind::PagedRing) {
                if (rc->mode != CacheMode::Ring) {
                    return fail("Cache-algebra soundness error: PagedRing cannot be applied to cache '" +
                                vs.cache_name + "' with mode " + std::string(cache_mode_name(rc->mode)) +
                                " (requires Ring)");
                }
                if (vs.page_size <= 0) {
                    return fail("ServingSchedule PagedRing cache '" + vs.cache_name + "' requires page_size > 0");
                }
                if (vs.window <= 0) vs.window = rc->length;
            } else if (vs.kind == VirtualCacheKind::SlotState) {
                if (rc->mode != CacheMode::Set && rc->mode != CacheMode::Ring) {
                    return fail("Cache-algebra soundness error: SlotState cannot be applied to cache '" +
                                vs.cache_name + "' with mode " + std::string(cache_mode_name(rc->mode)) +
                                " (requires Set or Ring)");
                }
                if (vs.max_concurrent_seqs <= 0) {
                    return fail("ServingSchedule SlotState cache '" + vs.cache_name + "' requires max_concurrent_seqs > 0");
                }
            }
        }
    }

    // Pass 4: OpTraits-driven Prefill Last-Token Slice Analysis
    const bool allow_prefill_slice =
        !(result.compute_schedule.enabled &&
          result.compute_schedule.prefill_last_token_only.has_value() &&
          !*result.compute_schedule.prefill_last_token_only);
    if (allow_prefill_slice && uses_tokens && last_cross_token_op >= 0 &&
        static_cast<size_t>(last_cross_token_op + 1) < result.ir.ops.size()) {
        const int slice_op = last_cross_token_op + 1;

        std::unordered_set<std::string> live;
        live.insert("logits");
        for (const auto& os : result.ir.output_slots) {
            if (!os.empty()) live.insert(os);
        }
        for (int i = static_cast<int>(result.ir.ops.size()) - 1; i >= slice_op; --i) {
            const OpNode& op = result.ir.ops[static_cast<size_t>(i)];
            if (op.op != OpType::RESIDUAL_ADD && op.op != OpType::HC_INJECT) {
                live.erase(op.out);
            }
            if (!op.out2.empty()) live.erase(op.out2);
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

    // Pass 5: Capability & Quantization-Aware Fusion Plan
    pass_build_fused_exec_plan(result, weight_shapes, eff_caps);

    // Pass 6: Post-Fusion Liveness Coloring & In-Place Coalescing (zero buffers for fused-away temps)
    pass_allocate_phys_bufs_post_fusion(result);

    // Compact sparse per-cache layer indices (e.g. hybrid 3:1 SWA+Global or 5:1 Gemma-3)
    // so each CACHE_APPEND / CACHE_RING / CACHE_SET bank allocates only its actually-used layers.
    {
        std::vector<std::vector<int>> cache_used_layers(result.caches.size());
        for (const auto& node : result.ir.ops) {
            if ((node.op == OpType::CACHE_APPEND ||
                 node.op == OpType::CACHE_RING ||
                 node.op == OpType::CACHE_SET) &&
                node.layer_idx >= 0) {
                auto cit = result.cache_index.find(node.weight);
                if (cit != result.cache_index.end()) {
                    cache_used_layers[cit->second].push_back(node.layer_idx);
                }
            }
        }
        size_t compacted_total_bytes = 0;
        for (size_t cidx = 0; cidx < result.caches.size(); ++cidx) {
            auto& spec   = result.caches[cidx];
            auto& layers = cache_used_layers[cidx];
            if (!layers.empty() && spec.per_layer) {
                std::sort(layers.begin(), layers.end());
                layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
                spec.n_layers    = static_cast<int>(layers.size());
                spec.total_elems = static_cast<size_t>(spec.n_layers) *
                                   static_cast<size_t>(spec.feature_dim) *
                                   static_cast<size_t>(spec.length);
                spec.total_bytes = dtype_nbytes(spec.dtype, spec.total_elems);
            }
            compacted_total_bytes += spec.total_bytes;
        }
        result.total_cache_bytes = compacted_total_bytes;
        for (auto& node : result.ir.ops) {
            if ((node.op == OpType::CACHE_APPEND ||
                 node.op == OpType::CACHE_RING ||
                 node.op == OpType::CACHE_SET) &&
                node.layer_idx >= 0) {
                auto cit = result.cache_index.find(node.weight);
                if (cit != result.cache_index.end() && !cache_used_layers[cit->second].empty()) {
                    const auto& layers = cache_used_layers[cit->second];
                    auto it = std::lower_bound(layers.begin(), layers.end(), node.layer_idx);
                    if (it != layers.end() && *it == node.layer_idx) {
                        node.layer_idx = static_cast<int>(it - layers.begin());
                    }
                }
            }
        }
    }

    out_compiled = std::move(result);
    return true;
}

std::string format_compiled_ir_xray_json(const CompiledIR& compiled) {
    auto step_kind_name = [](FusedStepKind k) -> const char* {
        switch (k) {
            case FusedStepKind::SingleOp:            return "SingleOp";
            case FusedStepKind::FusedQKV:            return "FusedQKV";
            case FusedStepKind::FusedParallelLinear: return "FusedParallelLinear";
            case FusedStepKind::FusedGateUpSwiGLU:   return "FusedGateUpSwiGLU";
            case FusedStepKind::FusedGateUpGeGLU:    return "FusedGateUpGeGLU";
            case FusedStepKind::FusedRopeCache:      return "FusedRopeCache";
            case FusedStepKind::FusedResidualNorm:   return "FusedResidualNorm";
            case FusedStepKind::FusedLinearResidual: return "FusedLinearResidual";
            case FusedStepKind::FusedElemChain:      return "FusedElemChain";
            case FusedStepKind::FusedMoeRouterTopK:  return "FusedMoeRouterTopK";
            case FusedStepKind::FusedNormAdaLN:      return "FusedNormAdaLN";
            case FusedStepKind::FusedGateResidual:   return "FusedGateResidual";
        }
        return "Unknown";
    };

    nlohmann::json fused_counts = {
        {"SingleOp",            0},
        {"FusedQKV",            0},
        {"FusedParallelLinear", 0},
        {"FusedGateUpSwiGLU",   0},
        {"FusedGateUpGeGLU",    0},
        {"FusedRopeCache",      0},
        {"FusedResidualNorm",   0},
        {"FusedLinearResidual", 0},
        {"FusedElemChain",      0},
        {"FusedMoeRouterTopK",  0},
        {"FusedNormAdaLN",      0},
        {"FusedGateResidual",   0},
    };
    int total_fused_steps = 0;
    for (const auto& st : compiled.exec_plan) {
        const char* nm = step_kind_name(st.kind);
        fused_counts[nm] = fused_counts.value(nm, 0) + 1;
        if (st.kind != FusedStepKind::SingleOp) ++total_fused_steps;
    }

    const int raw_ops   = (compiled.raw_ops_before_opt > 0)
                              ? compiled.raw_ops_before_opt
                              : static_cast<int>(compiled.ir.ops.size());
    const int post_ops  = static_cast<int>(compiled.ir.ops.size());
    const int exec_cnt  = static_cast<int>(compiled.exec_plan.size());
    const int v_slots   = static_cast<int>(compiled.slot_feature_dims.size());
    const int p_bufs    = static_cast<int>(compiled.phys_buf_dims.size());
    const int n_folded  = static_cast<int>(compiled.folded_custom_blocks.size());

    std::ostringstream breakdown;
    bool first_b = true;
    for (const char* k : {"FusedQKV", "FusedParallelLinear", "FusedGateUpSwiGLU", "FusedGateUpGeGLU",
                          "FusedRopeCache", "FusedResidualNorm", "FusedLinearResidual",
                          "FusedElemChain", "FusedMoeRouterTopK", "FusedNormAdaLN", "FusedGateResidual"}) {
        const int c = fused_counts[k].get<int>();
        if (c > 0) {
            if (!first_b) breakdown << ", ";
            breakdown << k << "=" << c;
            first_b = false;
        }
    }

    std::ostringstream zh, en;
    zh << "=== 6-Pass 编译器 IR 全局融合透视 (X-Ray) ===\n"
       << "• 自定义块代数折叠: " << n_folded << " 次"
       << (n_folded > 0 ? (" [" + compiled.folded_custom_blocks.front() + (n_folded > 1 ? " 等]" : "]")) : "") << "\n"
       << "• 算子融合归并: " << raw_ops << " 原始算子 -> " << post_ops << " 折叠后算子 -> "
       << exec_cnt << " 执行步 (融合 " << total_fused_steps << " 步"
       << (breakdown.str().empty() ? "" : (": " + breakdown.str())) << ")\n"
       << "• Prefill 末 Token 自动切片点: op #" << compiled.prefill_last_token_slice_op << "\n"
       << "• Pass-6 活跃度显存着色: " << v_slots << " 虚拟槽 -> " << p_bufs << " 物理 GPU 缓冲区 ("
       << compiled.total_phys_buf_elems_per_tok << " floats/tok)，持久化缓存 "
       << compiled.total_cache_bytes << " B";

    en << "=== 6-Pass Compiler IR Fusion X-Ray ===\n"
       << "• Custom Block Algebraic Folds: " << n_folded
       << (n_folded > 0 ? (" [" + compiled.folded_custom_blocks.front() + (n_folded > 1 ? ", ...]" : "]")) : "") << "\n"
       << "• Kernel Fusion: " << raw_ops << " raw ops -> " << post_ops << " post-opt ops -> "
       << exec_cnt << " exec steps (" << total_fused_steps << " fused"
       << (breakdown.str().empty() ? "" : (": " + breakdown.str())) << ")\n"
       << "• Prefill Last-Token Slice Op: #" << compiled.prefill_last_token_slice_op << "\n"
       << "• Pass-6 Liveness Buffer Reduction: " << v_slots << " virtual slots -> " << p_bufs << " physical GPU buffers ("
       << compiled.total_phys_buf_elems_per_tok << " floats/tok), persistent cache "
       << compiled.total_cache_bytes << " B";

    nlohmann::json moe_sched_json = nlohmann::json::array();
    for (const auto& ms : compiled.moe_schedules) {
        moe_sched_json.push_back({
            {"target_fn",        ms.target_fn},
            {"strategy",         ms.strategy},
            {"block_m",          ms.block_m},
            {"fuse_router_topk", ms.fuse_router_topk},
            {"fuse_gate_up_act", ms.fuse_gate_up_act},
            {"combine_epilogue", ms.combine_epilogue},
        });
    }
    if (!compiled.moe_schedules.empty()) {
        const auto& ms0 = compiled.moe_schedules.front();
        zh << "\n• @optimize(moe) 调度: " << compiled.moe_schedules.size() << " 项 ("
           << ms0.strategy << ", block_m=" << ms0.block_m
           << ", fuse_router_topk=" << (ms0.fuse_router_topk ? "true" : "false") << ")";
        en << "\n• @optimize(moe) Schedules: " << compiled.moe_schedules.size() << " ("
           << ms0.strategy << ", block_m=" << ms0.block_m
           << ", fuse_router_topk=" << (ms0.fuse_router_topk ? "true" : "false") << ")";
    }

    nlohmann::json serving_json = nlohmann::json::object();
    serving_json["enabled"]            = compiled.serving_schedule.enabled;
    serving_json["ragged_batch"]       = compiled.serving_schedule.ragged_batch;
    serving_json["max_total_tokens"]   = compiled.serving_schedule.max_total_tokens;
    serving_json["explicit_pos_ids"]   = compiled.serving_schedule.explicit_pos_ids;
    serving_json["prefill_kernel"]     = compiled.serving_schedule.prefill_kernel;
    serving_json["decode_kernel"]      = compiled.serving_schedule.decode_kernel;
    serving_json["radix_prefix_cache"] = compiled.serving_schedule.radix_prefix_cache;
    nlohmann::json cache_specs_json    = nlohmann::json::array();
    for (const auto& cs : compiled.serving_schedule.cache_specs) {
        cache_specs_json.push_back({
            {"cache_name",          cs.cache_name},
            {"kind",                virtual_cache_kind_name(cs.kind)},
            {"page_size",           cs.page_size},
            {"window",              cs.window},
            {"max_concurrent_seqs", cs.max_concurrent_seqs},
        });
    }
    serving_json["cache_specs"] = cache_specs_json;
    if (compiled.serving_schedule.enabled) {
        zh << "\n• @optimize(forward) 推理调度: ragged_batch="
           << (compiled.serving_schedule.ragged_batch ? "true" : "false")
           << ", max_total_tokens=" << compiled.serving_schedule.max_total_tokens
           << ", radix_prefix_cache=" << (compiled.serving_schedule.radix_prefix_cache ? "true" : "false")
           << ", virtual_caches=" << compiled.serving_schedule.cache_specs.size();
        en << "\n• @optimize(forward) Serving Schedule: ragged_batch="
           << (compiled.serving_schedule.ragged_batch ? "true" : "false")
           << ", max_total_tokens=" << compiled.serving_schedule.max_total_tokens
           << ", radix_prefix_cache=" << (compiled.serving_schedule.radix_prefix_cache ? "true" : "false")
           << ", virtual_caches=" << compiled.serving_schedule.cache_specs.size();
    }

    auto kv_dtype_str = [](DType dt) -> const char* {
        switch (dt) {
            case DType::F16:  return "f16";
            case DType::BF16: return "bf16";
            case DType::F32:  return "f32";
            default:          return "auto";
        }
    };

    nlohmann::json compute_json = nlohmann::json::object();
    compute_json["enabled"] = compiled.compute_schedule.enabled;
    if (compiled.compute_schedule.kv_precision.has_value()) {
        compute_json["kv_precision"] = kv_dtype_str(*compiled.compute_schedule.kv_precision);
    } else {
        compute_json["kv_precision"] = nullptr;
    }
    if (compiled.compute_schedule.prefill_last_token_only.has_value()) {
        compute_json["prefill_last_token_only"] = *compiled.compute_schedule.prefill_last_token_only;
    } else {
        compute_json["prefill_last_token_only"] = nullptr;
    }
    if (compiled.compute_schedule.fuse_projections.has_value()) {
        compute_json["fuse_projections"] = *compiled.compute_schedule.fuse_projections;
    } else {
        compute_json["fuse_projections"] = nullptr;
    }
    if (compiled.compute_schedule.fuse_epilogues.has_value()) {
        compute_json["fuse_epilogues"] = *compiled.compute_schedule.fuse_epilogues;
    } else {
        compute_json["fuse_epilogues"] = nullptr;
    }
    if (compiled.compute_schedule.flash_attention.has_value()) {
        compute_json["flash_attention"] = *compiled.compute_schedule.flash_attention;
    } else {
        compute_json["flash_attention"] = nullptr;
    }
    compute_json["attn_block_k"]         = compiled.compute_schedule.attn_block_k;
    compute_json["ffn_chunk_tokens"]     = compiled.compute_schedule.ffn_chunk_tokens;
    compute_json["periodic_eval_layers"] = compiled.compute_schedule.periodic_eval_layers;
    compute_json["keep_fp32_weights"]    = compiled.compute_schedule.keep_fp32_weights;
    compute_json["cache_inputs"]         = compiled.compute_schedule.cache_inputs;

    if (compiled.compute_schedule.enabled) {
        std::ostringstream cparts;
        bool first_c = true;
        auto add_cp = [&](const std::string& s) {
            if (!first_c) cparts << ", ";
            cparts << s;
            first_c = false;
        };
        if (compiled.compute_schedule.kv_precision.has_value()) {
            add_cp(std::string("kv_precision=") + kv_dtype_str(*compiled.compute_schedule.kv_precision));
        }
        if (compiled.compute_schedule.prefill_last_token_only.has_value()) {
            add_cp(std::string("prefill_last_token_only=") + (*compiled.compute_schedule.prefill_last_token_only ? "true" : "false"));
        }
        if (compiled.compute_schedule.fuse_projections.has_value()) {
            add_cp(std::string("fuse_projections=") + (*compiled.compute_schedule.fuse_projections ? "true" : "false"));
        }
        if (compiled.compute_schedule.fuse_epilogues.has_value()) {
            add_cp(std::string("fuse_epilogues=") + (*compiled.compute_schedule.fuse_epilogues ? "true" : "false"));
        }
        if (compiled.compute_schedule.flash_attention.has_value()) {
            add_cp(std::string("flash_attention=") + (*compiled.compute_schedule.flash_attention ? "true" : "false") +
                   " (block_k=" + std::to_string(compiled.compute_schedule.attn_block_k) + ")");
        }
        if (compiled.compute_schedule.ffn_chunk_tokens > 0) {
            add_cp("ffn_chunk_tokens=" + std::to_string(compiled.compute_schedule.ffn_chunk_tokens));
        }
        if (compiled.compute_schedule.periodic_eval_layers > 0) {
            add_cp("periodic_eval_layers=" + std::to_string(compiled.compute_schedule.periodic_eval_layers));
        }
        if (compiled.compute_schedule.keep_fp32_weights) {
            add_cp("keep_fp32_weights=true");
        }
        if (!compiled.compute_schedule.cache_inputs.empty()) {
            std::string ci_s = "cache_inputs=[";
            for (size_t i = 0; i < compiled.compute_schedule.cache_inputs.size(); ++i) {
                if (i) ci_s += ",";
                ci_s += compiled.compute_schedule.cache_inputs[i];
            }
            ci_s += "]";
            add_cp(ci_s);
        }
        zh << "\n• @optimize(forward) 单机计算调度 (ComputeSchedule): "
           << (cparts.str().empty() ? "default" : cparts.str());
        en << "\n• @optimize(forward) Compute Schedule: "
           << (cparts.str().empty() ? "default" : cparts.str());
    }

    nlohmann::json j = nlohmann::json::object();
    j["raw_ops_before_opt"]           = raw_ops;
    j["post_opt_op_count"]            = post_ops;
    j["folded_custom_blocks"]         = compiled.folded_custom_blocks;
    j["exec_step_count"]              = exec_cnt;
    j["fused_counts"]                 = fused_counts;
    j["moe_schedules"]                = moe_sched_json;
    j["serving_schedule"]             = serving_json;
    j["compute_schedule"]             = compute_json;
    j["prefill_last_token_slice_op"]  = compiled.prefill_last_token_slice_op;
    j["virtual_slot_count"]           = v_slots;
    j["physical_buf_count"]           = p_bufs;
    j["total_phys_buf_elems_per_tok"] = compiled.total_phys_buf_elems_per_tok;
    j["total_cache_bytes"]            = compiled.total_cache_bytes;
    j["report_zh"]                    = zh.str();
    j["report_en"]                    = en.str();
    return j.dump();
}

std::string explain_ir_optimization(const CompiledIR& compiled) {
    const auto j = nlohmann::json::parse(format_compiled_ir_xray_json(compiled));
    return j.value("report_en", std::string());
}

} // namespace llmoo
