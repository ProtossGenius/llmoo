#include "llmoo/core/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace llmoo {

namespace {

const TensorShape* find_shape(const TensorShapeMap& shapes, const std::string& name) {
    auto it = shapes.find(name);
    if (it != shapes.end()) return &it->second;
    if (name == "output.weight") {
        auto emb = shapes.find("token_embd.weight");
        if (emb != shapes.end()) return &emb->second;
    }
    return nullptr;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return !prefix.empty() && s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

} // namespace

ModelTrafficStats compute_physical_wall(const CompiledIR&     compiled,
                                        const ModelConfig&    cfg,
                                        const TensorShapeMap& weight_shapes,
                                        const HardwareSpec&   hw,
                                        int                   prefill_len,
                                        int                   decode_ctx) {
    ModelTrafficStats st;

    // 1. 统计全模型参数总字节数
    for (const auto& [name, shape] : weight_shapes) {
        st.total_weight_bytes += shape.byte_size();
    }

    const int num_experts     = std::max(1, cfg.get_int("num_experts", 1));
    const int experts_per_tok = std::max(1, cfg.get_int("num_experts_per_tok", 1));
    const double moe_ratio    = std::min(1.0, static_cast<double>(experts_per_tok) / static_cast<double>(num_experts));

    // 2. 沿 IR 算子流精确累加单 token 活跃读取权重字节数、Prefill 激活读写流量与矩阵乘 FLOPs
    //    注意：嵌入查找（EMBEDDING）单 token 只读 1 行，几乎不消耗主带宽；
    //    稀疏 MoE（SPARSE_MOE）的路由专家按 top_k / num_experts 折算，共享专家与路由门控按 100% 计入。
    const int L = std::max(1, prefill_len);
    const int slice_op = compiled.prefill_last_token_slice_op;
    constexpr double kActMinBytes = 2.0; // Minimum physical FP16/BF16 activation element size (bytes)

    double prefill_act_rw_bytes_per_tok = 0.0;
    double prefill_linear_flops_per_tok = 0.0;
    double prefill_attn_flops_per_tok   = 0.0;
    bool   saw_explicit_attn_op         = false;

    std::unordered_set<std::string> visited_prefixes;
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        const auto& sh   = (i < compiled.op_shapes.size()) ? compiled.op_shapes[i] : OpShapeInfo{};
        const double prefill_tok_scale =
            (slice_op >= 0 && static_cast<int>(i) >= slice_op) ? (1.0 / static_cast<double>(L)) : 1.0;

        if (node.op == OpType::EMBEDDING) {
            if (const auto* w = find_shape(weight_shapes, node.weight)) {
                const int64_t row_elems = std::max<int64_t>(1, w->in_features());
                st.active_weight_bytes_per_tok += dtype_nbytes(w->dtype, static_cast<size_t>(row_elems));
                prefill_act_rw_bytes_per_tok   += static_cast<double>(row_elems) * kActMinBytes * prefill_tok_scale;
            }
            continue;
        }

        if (node.op == OpType::LINEAR) {
            if (const auto* w = find_shape(weight_shapes, node.weight)) {
                st.active_weight_bytes_per_tok += w->byte_size();
                const double in_d  = static_cast<double>(w->in_features());
                const double out_d = static_cast<double>(w->out_features());
                const double op_fl = 2.0 * in_d * out_d;
                st.flops_per_tok             += op_fl;
                prefill_linear_flops_per_tok += op_fl * prefill_tok_scale;
                prefill_act_rw_bytes_per_tok += (in_d + out_d) * kActMinBytes * prefill_tok_scale;
            }
            if (!node.bias.empty()) {
                if (const auto* b = find_shape(weight_shapes, node.bias)) {
                    st.active_weight_bytes_per_tok += b->byte_size();
                }
            }
            continue;
        }

        if (node.op == OpType::RMS_NORM || node.op == OpType::LAYER_NORM || node.op == OpType::SCALE) {
            if (!node.weight.empty()) {
                if (const auto* w = find_shape(weight_shapes, node.weight)) {
                    st.active_weight_bytes_per_tok += w->byte_size();
                }
            }
            if (!node.bias.empty()) {
                if (const auto* b = find_shape(weight_shapes, node.bias)) {
                    st.active_weight_bytes_per_tok += b->byte_size();
                }
            }
            continue;
        }

        // 复合算子按模块前缀汇总全部子权重（含 MoE 活跃比例）
        if (!node.weight.empty() &&
            (node.op == OpType::HC_PRE_MIX || node.op == OpType::PLE_LAYER ||
             node.op == OpType::GATED_DELTANET || node.op == OpType::QSA_ATTENTION ||
             node.op == OpType::SPARSE_MOE)) {
            const std::string pfx = node.weight + ".";
            if (!visited_prefixes.insert(pfx).second) continue;
            for (const auto& [wname, wshape] : weight_shapes) {
                if (!starts_with(wname, pfx)) continue;
                // 跳过超大 N-gram 查表分片（单 token 仅查 1 行）
                if (wname.find("ngram_embedding") != std::string::npos) {
                    const int ple_dim = std::max(1, cfg.get_int("ple_embed_dim", 2048));
                    st.active_weight_bytes_per_tok += static_cast<size_t>(ple_dim) * 2;
                    continue;
                }
                const bool is_routed_expert =
                    (node.op == OpType::SPARSE_MOE) &&
                    (wname.find("switch_mlp") != std::string::npos || wname.find(".experts.") != std::string::npos);
                const double scale_frac = is_routed_expert ? moe_ratio : 1.0;
                const size_t active_b   = static_cast<size_t>(std::llround(static_cast<double>(wshape.byte_size()) * scale_frac));
                st.active_weight_bytes_per_tok += active_b;
                if (wshape.dims.size() >= 2) {
                    const double op_fl = 2.0 * static_cast<double>(wshape.numel()) * scale_frac;
                    st.flops_per_tok             += op_fl;
                    prefill_linear_flops_per_tok += op_fl * prefill_tok_scale;
                }
            }
            const double act_elems = static_cast<double>(std::max(0, sh.in0_dim) + std::max(0, sh.out_dim));
            prefill_act_rw_bytes_per_tok += act_elems * kActMinBytes * prefill_tok_scale;
            continue;
        }

        // 注意力 FLOPs 估算（Decode: 4 * n_head * head_dim * ctx; Prefill 因果平均: 2 * n_head * head_dim * eff_L）
        if (node.op == OpType::GQA_ATTENTION || node.op == OpType::CASCADE_GQA_ATTENTION ||
            node.op == OpType::BIDIR_ATTENTION || node.op == OpType::CROSS_ATTENTION) {
            saw_explicit_attn_op = true;
            const double nh  = static_cast<double>(std::max(1, sh.n_head));
            const double hd  = static_cast<double>(std::max(1, sh.head_dim));
            const double ctx = static_cast<double>(std::max(1, decode_ctx));
            st.flops_per_tok += 4.0 * nh * hd * ctx;

            const int eff_L = (sh.ring_len > 0) ? std::min(L, sh.ring_len) : L;
            const double causal_factor = (node.op == OpType::BIDIR_ATTENTION) ? 4.0 : 2.0;
            prefill_attn_flops_per_tok   += causal_factor * nh * hd * static_cast<double>(eff_L) * prefill_tok_scale;
            prefill_act_rw_bytes_per_tok += 2.0 * nh * hd * kActMinBytes * prefill_tok_scale;
        }
    }

    // 3. 统计持久缓存流量（Decode 单步读取 KV + 读写 SSM/Conv 状态；Prefill 统计分块 FlashAttention KV 读写）
    const int eff_ctx = std::max(1, decode_ctx);
    double prefill_kv_bytes_per_tok = 0.0;
    constexpr double kFlashTileBr = 64.0;
    for (const auto& c : compiled.caches) {
        const size_t elem_b = dtype_nbytes(c.dtype, static_cast<size_t>(c.feature_dim));
        if (c.mode == CacheMode::Append) {
            const size_t read_len = static_cast<size_t>(std::min(eff_ctx, c.length));
            // 读 [0..read_len) + 写 1 个新位置
            st.kv_read_bytes_per_tok += static_cast<size_t>(c.n_layers) * (read_len + 1) * elem_b;
            const double eff_L = static_cast<double>(c.length > 0 ? std::min(L, c.length) : L);
            const double kv_step_b = static_cast<double>(c.n_layers) * static_cast<double>(elem_b);
            // 1x KV write per token + FlashAttention tiled causal K/V reads (~0.5 * L / Br)
            prefill_kv_bytes_per_tok += kv_step_b * (1.0 + 0.5 * eff_L / kFlashTileBr);
        } else if (c.mode == CacheMode::Ring) {
            const size_t read_len = static_cast<size_t>(std::min(eff_ctx, c.length));
            st.kv_read_bytes_per_tok += static_cast<size_t>(c.n_layers) * (read_len + 1) * elem_b;
            const double eff_L = static_cast<double>(c.length > 0 ? std::min(L, c.length) : L);
            const double kv_step_b = static_cast<double>(c.n_layers) * static_cast<double>(elem_b);
            prefill_kv_bytes_per_tok += kv_step_b * (1.0 + 0.5 * eff_L / kFlashTileBr);
        } else if (c.mode == CacheMode::Set) {
            // 递推状态每步全量读一次 + 写一次（例如 GDN SSM state: 2x）
            st.state_rw_bytes_per_tok += static_cast<size_t>(c.n_layers) * static_cast<size_t>(c.length) * elem_b * 2;
        }
    }

    const size_t total_decode_bytes =
        st.active_weight_bytes_per_tok + st.state_rw_bytes_per_tok + st.kv_read_bytes_per_tok;

    if (total_decode_bytes > 0) {
        st.arithmetic_intensity_decode = st.flops_per_tok / static_cast<double>(total_decode_bytes);
        const double sust_bps = (hw.sustained_bw_gbps > 0.0 ? hw.sustained_bw_gbps : hw.peak_bw_gbps) * 1e9;
        const double peak_bps = hw.peak_bw_gbps * 1e9;
        if (sust_bps > 0.0) {
            st.decode_bw_wall_tps = sust_bps / static_cast<double>(total_decode_bytes);
        }
        if (peak_bps > 0.0) {
            st.decode_peak_bw_wall_tps = peak_bps / static_cast<double>(total_decode_bytes);
        }
    }

    // 4. Prefill Roofline 吞吐极限（同时受算力屋顶与权重摊薄+激活读写+KV分块带宽屋顶约束）
    const double sust_bps   = (hw.sustained_bw_gbps > 0.0 ? hw.sustained_bw_gbps : hw.peak_bw_gbps) * 1e9;
    const double peak_flops = hw.peak_compute_tflops * 1e12;

    double bw_limit_tps      = 0.0;
    double compute_limit_tps = 0.0;
    const double prefill_bytes_per_tok =
        static_cast<double>(st.active_weight_bytes_per_tok) / static_cast<double>(L) +
        static_cast<double>(st.state_rw_bytes_per_tok) / static_cast<double>(L) +
        prefill_act_rw_bytes_per_tok +
        prefill_kv_bytes_per_tok;
    if (sust_bps > 0.0 && prefill_bytes_per_tok > 0.0) {
        bw_limit_tps = sust_bps / prefill_bytes_per_tok;
    }
    if (peak_flops > 0.0 && (prefill_linear_flops_per_tok > 0.0 || st.flops_per_tok > 0.0)) {
        if (!saw_explicit_attn_op) {
            const double n_layer = static_cast<double>(std::max(1, cfg.get_int("n_layer", 1)));
            const double n_head  = static_cast<double>(std::max(1, cfg.get_int("n_head", 1)));
            const double hd      = static_cast<double>(std::max(1, cfg.get_int("head_dim",
                                       cfg.get_int("n_embd", 64) / std::max(1, cfg.get_int("n_head", 1)))));
            prefill_attn_flops_per_tok = 2.0 * n_layer * n_head * hd * static_cast<double>(L);
        }
        const double base_prefill_flops =
            (prefill_linear_flops_per_tok > 0.0) ? prefill_linear_flops_per_tok : st.flops_per_tok;
        compute_limit_tps = peak_flops / (base_prefill_flops + prefill_attn_flops_per_tok);
    }

    if (bw_limit_tps > 0.0 && compute_limit_tps > 0.0) {
        st.prefill_roofline_tps = std::min(bw_limit_tps, compute_limit_tps);
    } else {
        st.prefill_roofline_tps = std::max(bw_limit_tps, compute_limit_tps);
    }

    return st;
}

} // namespace llmoo
