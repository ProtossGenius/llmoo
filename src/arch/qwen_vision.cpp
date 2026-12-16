// FILE_PATH: src/arch/qwen_vision.cpp
#include "llmoo/ir/graph.hpp"
#include "llmoo/ir/registry.hpp"
#include <string>

namespace llmoo {
namespace {

// ============================================================================
// Qwen 视觉/视频编码器声明式架构 (Qwen3-VL / Qwen4-35B-A3B mmproj-f16)
//
// 对应 GGUF (general.architecture = clip, clip.projector_type = qwen3vl_merger):
// - Patch Embed (视频时序 t=2 + 空间 16x16): patch_embd.weight -> 1152 维
// - 27 层 ViT Encoder (head_count=16, head_dim=72, ffn=4304, GELU):
//     v.blk.<i>.ln1 / attn_qkv (fused 3456) / attn_out / ln2 / ffn_up / ffn_down
// - 2x2 Spatial Merger -> LLM 空间 (4608 -> 2048):
//     mm.0.weight / mm.2.weight (+ deepstack_merger)
//
// 注：当前 IR 声明已完整表达编码器拓扑；若需在 CUDA/CPU 上端到端执行像素/视频帧，
//     后端尚需补齐 4 个视觉原语：PATCH_EMBED_3D、LAYER_NORM(带均值/bias)、
//     ROPE_2D + 双向 SELF_ATTENTION、SPATIAL_MERGE(2x2 拼接)。
// ============================================================================
ModelIR build_qwen_vision(const ModelConfig& cfg) {
    GraphBuilder g(cfg.arch.empty() ? "qwen_vision" : cfg.arch);

    const int n_layer = (cfg.n_layer > 0) ? cfg.n_layer : 27;

    auto x   = g.var("x");
    auto xb  = g.var("xb");
    auto qkv = g.var("qkv");
    auto q   = g.var("q");
    auto k   = g.var("k");
    auto v   = g.var("v");
    auto ff  = g.var("ff");

    // 视频/图像 Patch 投影入口（对应 patch_embd.weight，当前以线性投影占位表达）
    g.inputs >> linear("patch_embd.weight", "patch_embd.bias") >> x;

    g.for_each_layer(n_layer, [&](int l) {
        const std::string vp = "v.blk." + std::to_string(l) + ".";

        x   >> layernorm(vp + "ln1.weight", vp + "ln1.bias")        >> xb;
        xb  >> linear(vp + "attn_qkv.weight", vp + "attn_qkv.bias") >> qkv;
        qkv >> slice_qkv(k, v)                                      >> q;
        q   >> rope_neox()                                          >> q;
        k   >> rope_neox()                                          >> k;
        q   >> bidir_attention(k, v)                                >> xb;
        xb  >> linear(vp + "attn_out.weight", vp + "attn_out.bias") >> xb;
        xb  >> residual_add(x);

        x   >> layernorm(vp + "ln2.weight", vp + "ln2.bias")        >> xb;
        xb  >> linear(vp + "ffn_up.weight", vp + "ffn_up.bias")     >> ff;
        ff  >> gelu()                                               >> ff;
        ff  >> linear(vp + "ffn_down.weight", vp + "ffn_down.bias") >> xb;
        xb  >> residual_add(x);
    });

    // Qwen3-VL / Qwen4 2x2 Spatial Merger -> 投影至语言模型隐空间 (2048)
    x  >> layernorm("post_ln.weight", "post_ln.bias")   >> xb;
    xb >> spatial_merge()                               >> xb;
    xb >> linear("mm.0.weight", "mm.0.bias")            >> ff;
    ff >> gelu()                                        >> ff;
    ff >> linear("mm.2.weight", "mm.2.bias")            >> g.logits;

    return g.build();
}

LLMOO_REGISTER_ARCH("qwen_vision", build_qwen_vision);
LLMOO_REGISTER_ARCH("clip", build_qwen_vision);

} // namespace
} // namespace llmoo
