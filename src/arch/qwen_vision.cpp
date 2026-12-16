// FILE_PATH: /home/fakename/workspace/llmoo/src/arch/qwen_vision.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"
#include <string>

namespace llmoo {
namespace {

// ============================================================================
// Qwen 视觉/视频编码器 IR v2 SSA 架构定义 (Qwen3-VL / Qwen4-35B-A3B mmproj-f16)
// ============================================================================
ModelIR build_qwen_vision(const ModelConfig& cfg, const TensorShapeMap& weight_shapes) {
    GraphBuilder g(cfg.arch.empty() ? "qwen_vision" : cfg.arch);

    const int n_layer  = (cfg.n_layer > 0) ? cfg.n_layer : 27;
    const int n_head   = (cfg.n_head > 0) ? cfg.n_head : 16;
    const int head_dim = (cfg.head_dim > 0) ? cfg.head_dim : 72;

    const std::string patch_w = weight_shapes.count("v.patch_embd.weight") ? "v.patch_embd.weight" : "patch_embd.weight";
    const std::string patch_b = weight_shapes.count("v.patch_embd.bias") ? "v.patch_embd.bias"
                              : (weight_shapes.count("patch_embd.bias") ? "patch_embd.bias" : "");
    const std::string post_ln_w = weight_shapes.count("v.post_ln.weight") ? "v.post_ln.weight" : "post_ln.weight";
    const std::string post_ln_b = weight_shapes.count("v.post_ln.bias") ? "v.post_ln.bias"
                                : (weight_shapes.count("post_ln.bias") ? "post_ln.bias" : "");

    Slot x = ssa_linear(g.inputs, patch_w, patch_b);

    OpAttr rope_attr;
    rope_attr.n_head   = n_head;
    rope_attr.head_dim = head_dim;

    OpAttr bidir_attr;
    bidir_attr.n_head   = n_head;
    bidir_attr.head_dim = head_dim;

    g.for_each_layer(n_layer, [&](int l) {
        const std::string vp = "v.blk." + std::to_string(l) + ".";

        Slot h1 = ssa_layernorm(x, vp + "ln1.weight", vp + "ln1.bias");
        Slot qkv = ssa_linear(h1, vp + "attn_qkv.weight", vp + "attn_qkv.bias");
        auto qkv_parts = ssa_slice_qkv(qkv);
        Slot q = ssa_rope_neox(qkv_parts[0], rope_attr);
        Slot k = ssa_rope_neox(qkv_parts[1], rope_attr);
        Slot v = qkv_parts[2];

        Slot attn = ssa_bidir_attention(q, k, v, bidir_attr);
        attn      = ssa_linear(attn, vp + "attn_out.weight", vp + "attn_out.bias");
        x         = ssa_ew_add(x, attn);

        Slot h2 = ssa_layernorm(x, vp + "ln2.weight", vp + "ln2.bias");
        Slot ff = ssa_linear(h2, vp + "ffn_up.weight", vp + "ffn_up.bias");
        ff      = ssa_gelu(ff);
        ff      = ssa_linear(ff, vp + "ffn_down.weight", vp + "ffn_down.bias");
        x       = ssa_ew_add(x, ff);
    });

    Slot post   = ssa_layernorm(x, post_ln_w, post_ln_b);
    Slot merged = ssa_spatial_merge(post);
    Slot mm0    = ssa_gelu(ssa_linear(merged, "mm.0.weight", "mm.0.bias"));
    Slot mm2    = ssa_linear(mm0, "mm.2.weight", "mm.2.bias");
    // 兼容最终 logits 槽位命名
    g.emit({OpType::SCALE, -1, mm2.name, "", "", g.logits.name, "", "", "", {}});
    g.ir.ops.back().attr.scale = 1.0f;

    return g.build();
}

LLMOO_REGISTER_ARCH_WITH_SHAPES("qwen_vision", build_qwen_vision);
LLMOO_REGISTER_ARCH_WITH_SHAPES("clip", build_qwen_vision);

} // namespace
} // namespace llmoo
