#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"
#include <algorithm>
#include <string>

namespace llmoo {

// ============================================================================
// Qwen4-MoE (Qwen4-35B-A3B / qwen4_moe / qwen4_exp) 声明式混合架构定义
//
// 特性：
// - 4-stream Gated Residual Hyper-Connections (hc_count=4, hc_lowrank=256)
// - 3:1 混合注意力：30 层 Gated DeltaNet + 10 层 Qwen Sparse Attention (QSA)
// - Per-Layer N-gram Embedding (PLE, layer_idx=1, 20B 128-shard N-gram table)
// - 256-expert Top-8 Sparse MoE + Gated Shared Expert
// - 所有状态缓存均通过 GraphBuilder::cached_var 声明并由 compile_ir 自动推导尺寸
// ============================================================================
static ModelIR build_qwen4_moe_graph(const ModelConfig& cfg) {
    GraphBuilder g(cfg.arch.empty() ? "qwen4_moe" : cfg.arch);

    // 声明所有持久化缓存（max_len == 0 自动绑定 cfg.n_ctx）
    auto k_cache      = g.cached_var("k_cache",      0, DType::BF16);
    auto v_cache      = g.cached_var("v_cache",      0, DType::BF16);
    auto idx_k_cache  = g.cached_var("idx_k_cache",  0, DType::BF16);
    const int linear_conv_kernel_dim  = cfg.get_int("linear_conv_kernel_dim", 4);
    const int ngram_size              = cfg.get_int("ngram_size", 3);
    const int ple_conv_kernel_size    = cfg.get_int("ple_conv_kernel_size", 4);
    const int n_layer                 = cfg.get_int("n_layer", 0);
    const int full_attention_interval = cfg.get_int("full_attention_interval", 0);
    const bool tie_word_embeddings    = cfg.get_bool("tie_word_embeddings", false);
    const auto ple_layer_ids          = cfg.get_int_vec("ple_layer_ids");
    const auto layer_types            = cfg.get_str_vec("layer_types");

    auto ssm_conv     = g.cached_var("ssm_conv",     std::max(1, linear_conv_kernel_dim - 1), DType::BF16);
    auto ssm_state    = g.cached_var("ssm_state",    1, DType::F32);

    const bool has_ple = !ple_layer_ids.empty();
    CachedVar ple_tok_hist;
    CachedVar ple_conv;
    if (has_ple) {
        ple_tok_hist = g.cached_var("ple_tok_hist", std::max(1, ngram_size - 1), DType::I64);
        ple_conv     = g.cached_var("ple_conv",
                                    std::max(1, (ple_conv_kernel_size - 1) * ngram_size),
                                    DType::BF16);
    }

    auto hyper    = g.var("hyper");
    auto mixed    = g.var("mixed");
    auto inject_w = g.var("inject_w");
    auto branch   = g.var("branch");

    // 1. Embedding -> 4-stream Hyper-Connection 初始态
    g.tokens >> embedding("language_model.model.embed_tokens.weight") >> hc_expand() >> hyper;

    // 2. 40 层混合 Decoder Stack
    g.for_each_layer(n_layer, [&](int l) {
        const std::string lp = "language_model.model.layers." + std::to_string(l) + ".";

        // 可选 Per-Layer N-gram Embedding (PLE, 1-indexed ple_layer_ids)
        if (has_ple && std::find(ple_layer_ids.begin(), ple_layer_ids.end(), l + 1) != ple_layer_ids.end()) {
            hyper >> ple_layer(lp + "ple", g.tokens, ple_tok_hist, ple_conv) >> hyper;
        }

        // Attention / Gated DeltaNet 分支（带 Gated Residual Hyper-Connection）
        hyper >> hc_pre_mix(lp + "attn_hyper_connection", inject_w) >> mixed;

        const bool is_linear = (static_cast<size_t>(l) < layer_types.size())
                                   ? (layer_types[static_cast<size_t>(l)] == "linear_attention")
                                   : (full_attention_interval > 0 && ((l + 1) % full_attention_interval != 0));
        if (is_linear) {
            mixed >> gated_deltanet(lp + "linear_attn", ssm_conv, ssm_state) >> branch;
        } else {
            mixed >> qsa_attention(lp + "self_attn", k_cache, v_cache, idx_k_cache) >> branch;
        }
        branch >> hc_inject(hyper, inject_w);

        // Sparse MoE + Shared Expert 分支（带 Gated Residual Hyper-Connection）
        hyper >> hc_pre_mix(lp + "mlp_hyper_connection", inject_w) >> mixed;
        mixed >> sparse_moe(lp + "mlp") >> branch;
        branch >> hc_inject(hyper, inject_w);
    });

    // 3. Final Hyper-Connection Mixer -> LM Head
    const std::string lm_head_w = tie_word_embeddings
                                      ? "language_model.model.embed_tokens.weight"
                                      : "language_model.lm_head.weight";
    hyper >> hc_final_mix("language_model.model.hyper_connection_mixer")
          >> linear(lm_head_w)
          >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("qwen4_moe", build_qwen4_moe_graph);
LLMOO_REGISTER_ARCH("qwen4_exp", build_qwen4_moe_graph);

} // namespace llmoo
