// FILE_PATH: /home/fakename/workspace/llmoo/src/arch/qwen_vision.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"
#include <string>

namespace llmoo {
namespace {

// ============================================================================
// Qwen 视觉/视频编码器 >> 流式 SSA 架构定义 (Qwen3-VL / Qwen4-35B-A3B mmproj-f16)
// ============================================================================
ModelIR build_qwen_vision(const ModelConfig& cfg, const TensorShapeMap& weight_shapes) {
    GraphBuilder g(cfg.arch.empty() ? "qwen_vision" : cfg.arch);

    const int n_layer  = (cfg.get_int("n_layer", 0) > 0) ? cfg.get_int("n_layer", 0) : 27;
    const int n_head   = (cfg.get_int("n_head", 0) > 0) ? cfg.get_int("n_head", 0) : 16;
    const int head_dim = (cfg.get_int("head_dim", 0) > 0) ? cfg.get_int("head_dim", 0) : 72;

    const std::string patch_w = weight_shapes.count("v.patch_embd.weight") ? "v.patch_embd.weight" : "patch_embd.weight";
    const std::string patch_b = weight_shapes.count("v.patch_embd.bias") ? "v.patch_embd.bias"
                              : (weight_shapes.count("patch_embd.bias") ? "patch_embd.bias" : "");
    const std::string post_ln_w = weight_shapes.count("v.post_ln.weight") ? "v.post_ln.weight" : "post_ln.weight";
    const std::string post_ln_b = weight_shapes.count("v.post_ln.bias") ? "v.post_ln.bias"
                                : (weight_shapes.count("post_ln.bias") ? "post_ln.bias" : "");

    Slot x = g.inputs >> linear(patch_w, patch_b);

    OpAttr rope_attr;
    rope_attr.n_head   = n_head;
    rope_attr.head_dim = head_dim;

    OpAttr bidir_attr;
    bidir_attr.n_head   = n_head;
    bidir_attr.head_dim = head_dim;

    g.for_each_layer(n_layer, [&](int l) {
        const std::string vp = "v.blk." + std::to_string(l) + ".";

        Slot k_raw = g.temp_var();
        Slot v     = g.temp_var();
        Slot q_raw = x >> layernorm(vp + "ln1.weight", vp + "ln1.bias")
                       >> linear(vp + "attn_qkv.weight", vp + "attn_qkv.bias")
                       >> slice_qkv(k_raw, v);
        Slot q = q_raw >> rope_neox(rope_attr);
        Slot k = k_raw >> rope_neox(rope_attr);

        x = q >> bidir_attention(k, v, bidir_attr)
              >> linear(vp + "attn_out.weight", vp + "attn_out.bias")
              >> ew_add(x);

        x = x >> layernorm(vp + "ln2.weight", vp + "ln2.bias")
              >> linear(vp + "ffn_up.weight", vp + "ffn_up.bias")
              >> gelu()
              >> linear(vp + "ffn_down.weight", vp + "ffn_down.bias")
              >> ew_add(x);
    });

    x >> layernorm(post_ln_w, post_ln_b)
      >> spatial_merge()
      >> linear("mm.0.weight", "mm.0.bias")
      >> gelu()
      >> linear("mm.2.weight", "mm.2.bias")
      >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH_WITH_SHAPES("qwen_vision", build_qwen_vision);
LLMOO_REGISTER_ARCH_WITH_SHAPES("clip", build_qwen_vision);

} // namespace
} // namespace llmoo
