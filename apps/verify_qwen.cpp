#include "llmoo/llmoo.hpp"

#ifdef LLMOO_BACKEND_GGML
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef LLMOO_BACKEND_GGML
// 独立原生 GGML Qwen2.5 推理实现（与 llama.cpp 一致：F16 KV + FlashAttention + SwiGLU）
struct NativeGgmlQwen {
    ggml_backend_t        backend    = nullptr;
    ggml_context*         weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_context*         kv_ctx     = nullptr;
    ggml_backend_buffer_t kv_buf     = nullptr;
    ggml_gallocr_t        allocr     = nullptr;

    int   n_embd = 0, n_ff = 0, n_layer = 0, n_head = 0, n_head_kv = 0, n_vocab = 0, n_ctx = 512;
    float rms_eps = 1e-6f, rope_base = 1000000.0f;

    std::unordered_map<std::string, ggml_tensor*> w;
    std::vector<ggml_tensor*> k_cache, v_cache;

    bool init(const char* path, int max_ctx) {
        backend = ggml_backend_init_best();
        ggml_context* meta = nullptr;
        gguf_init_params gp = {true, &meta};
        gguf_context* gctx = gguf_init_from_file(path, gp);
        if (!gctx || !meta) return false;

        auto get_i = [&](const char* k, int d) {
            int64_t idx = gguf_find_key(gctx, k);
            if (idx < 0) return d;
            return gguf_get_kv_type(gctx, idx) == GGUF_TYPE_UINT32
                       ? static_cast<int>(gguf_get_val_u32(gctx, idx))
                       : gguf_get_val_i32(gctx, idx);
        };
        auto get_f = [&](const char* k, float d) {
            int64_t idx = gguf_find_key(gctx, k);
            return idx < 0 ? d : gguf_get_val_f32(gctx, idx);
        };

        n_embd    = get_i("qwen2.embedding_length", 896);
        n_ff      = get_i("qwen2.feed_forward_length", 4864);
        n_layer   = get_i("qwen2.block_count", 24);
        n_head    = get_i("qwen2.attention.head_count", 14);
        n_head_kv = get_i("qwen2.attention.head_count_kv", 2);
        rms_eps   = get_f("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
        rope_base = get_f("qwen2.rope.freq_base", 1000000.0f);
        n_ctx     = ((max_ctx + 31) / 32) * 32;

        int64_t tk = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        n_vocab    = tk >= 0 ? static_cast<int>(gguf_get_arr_n(gctx, tk)) : 151936;

        weight_ctx = meta;
        weight_buf = ggml_backend_alloc_ctx_tensors(weight_ctx, backend);

        FILE* fp = std::fopen(path, "rb");
        size_t data_off = gguf_get_data_offset(gctx);
        std::vector<uint8_t> buf;
        for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
            const char* name = gguf_get_tensor_name(gctx, i);
            ggml_tensor* t   = ggml_get_tensor(weight_ctx, name);
            buf.resize(ggml_nbytes(t));
            std::fseek(fp, static_cast<long>(data_off + gguf_get_tensor_offset(gctx, i)), SEEK_SET);
            if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
                std::fclose(fp);
                gguf_free(gctx);
                return false;
            }
            ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
            w[name] = t;
        }
        std::fclose(fp);
        gguf_free(gctx);

        int kv_dim = (n_embd / n_head) * n_head_kv;
        ggml_init_params kvp = {ggml_tensor_overhead() * static_cast<size_t>(n_layer * 2 + 4), nullptr, true};
        kv_ctx = ggml_init(kvp);
        k_cache.resize(n_layer);
        v_cache.resize(n_layer);
        for (int l = 0; l < n_layer; ++l) {
            k_cache[l] = ggml_new_tensor_2d(kv_ctx, GGML_TYPE_F16, kv_dim, n_ctx);
            v_cache[l] = ggml_new_tensor_2d(kv_ctx, GGML_TYPE_F16, kv_dim, n_ctx);
        }
        kv_buf = ggml_backend_alloc_ctx_tensors(kv_ctx, backend);
        ggml_backend_buffer_clear(kv_buf, 0);
        allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return true;
    }

    std::vector<float> forward(const std::vector<int32_t>& tokens, int n_past) {
        const int n_tok    = static_cast<int>(tokens.size());
        const int head_dim = n_embd / n_head;
        const int kv_dim   = head_dim * n_head_kv;
        const int n_kv     = std::min(n_ctx, std::max(256, ((n_past + n_tok + 255) / 256) * 256));

        const size_t max_nodes = static_cast<size_t>(n_layer) * 64 + 256;
        ggml_init_params gp = {
            ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
            nullptr, true
        };
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor* inp_tok  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
        ggml_tensor* inp_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
        ggml_tensor* inp_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tok);
        ggml_tensor* kq_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tok);
        ggml_set_input(inp_tok);
        ggml_set_input(inp_pos);
        ggml_set_input(inp_idxs);
        ggml_set_input(kq_mask);

        ggml_tensor* cur = ggml_get_rows(ctx, w["token_embd.weight"], inp_tok);

        for (int l = 0; l < n_layer; ++l) {
            auto L = [&](const char* s) { return "blk." + std::to_string(l) + "." + s; };
            ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, cur, rms_eps), w[L("attn_norm.weight")]);

            ggml_tensor* q = ggml_add(ctx, ggml_mul_mat(ctx, w[L("attn_q.weight")], norm), w[L("attn_q.bias")]);
            ggml_tensor* k = ggml_add(ctx, ggml_mul_mat(ctx, w[L("attn_k.weight")], norm), w[L("attn_k.bias")]);
            ggml_tensor* v = ggml_add(ctx, ggml_mul_mat(ctx, w[L("attn_v.weight")], norm), w[L("attn_v.bias")]);

            q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, q, head_dim, n_head, n_tok), inp_pos, nullptr,
                              head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, k, head_dim, n_head_kv, n_tok), inp_pos, nullptr,
                              head_dim, GGML_ROPE_TYPE_NEOX, 0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            ggml_tensor* k_flat = ggml_view_2d(ctx, k, kv_dim, n_tok, k->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache[l], k_flat, inp_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache[l], v, inp_idxs));

            ggml_tensor* k_all = ggml_permute(ctx, ggml_view_3d(ctx, k_cache[l], head_dim, n_head_kv, n_kv,
                                              ggml_row_size(GGML_TYPE_F16, head_dim), k_cache[l]->nb[1], 0), 0, 2, 1, 3);
            ggml_tensor* v_all = ggml_permute(ctx, ggml_view_3d(ctx, v_cache[l], head_dim, n_head_kv, n_kv,
                                              ggml_row_size(GGML_TYPE_F16, head_dim), v_cache[l]->nb[1], 0), 0, 2, 1, 3);
            ggml_tensor* q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);

            ggml_tensor* kqv = ggml_flash_attn_ext(ctx, q_perm, k_all, v_all, kq_mask,
                                                   1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f, 0.0f);
            ggml_prec_set_acc(kqv, GGML_PREC_F32);
            kqv = ggml_reshape_2d(ctx, kqv, n_embd, n_tok);

            if (l == n_layer - 1 && n_tok > 1) {
                kqv = ggml_view_2d(ctx, kqv, kqv->ne[0], 1, kqv->nb[1], static_cast<size_t>(n_tok - 1) * kqv->nb[1]);
                cur = ggml_view_2d(ctx, cur, cur->ne[0], 1, cur->nb[1], static_cast<size_t>(n_tok - 1) * cur->nb[1]);
            }

            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, w[L("attn_output.weight")], kqv));

            ggml_tensor* ffn_in = ggml_mul(ctx, ggml_rms_norm(ctx, cur, rms_eps), w[L("ffn_norm.weight")]);
            ggml_tensor* gate   = ggml_mul_mat(ctx, w[L("ffn_gate.weight")], ffn_in);
            ggml_tensor* up     = ggml_mul_mat(ctx, w[L("ffn_up.weight")], ffn_in);
            ggml_tensor* down   = ggml_mul_mat(ctx, w[L("ffn_down.weight")], ggml_swiglu_split(ctx, gate, up));
            cur = ggml_add(ctx, cur, down);
        }

        cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, rms_eps), w["output_norm.weight"]);
        ggml_tensor* lm_w = w.count("output.weight") ? w["output.weight"] : w["token_embd.weight"];
        ggml_tensor* logits_last = ggml_mul_mat(ctx, lm_w, cur);
        ggml_set_output(logits_last);
        ggml_build_forward_expand(gf, logits_last);

        ggml_gallocr_alloc_graph(allocr, gf);

        std::vector<int32_t> pos_data(n_tok);
        std::vector<int64_t> idx_data(n_tok);
        for (int i = 0; i < n_tok; ++i) {
            pos_data[i] = n_past + i;
            idx_data[i] = n_past + i;
        }
        const ggml_fp16_t z16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t m16 = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask_data(static_cast<size_t>(n_kv) * n_tok, m16);
        for (int i = 0; i < n_tok; ++i)
            for (int j = 0; j <= n_past + i; ++j)
                mask_data[static_cast<size_t>(i) * n_kv + j] = z16;

        ggml_backend_tensor_set(inp_tok, tokens.data(), 0, ggml_nbytes(inp_tok));
        ggml_backend_tensor_set(inp_pos, pos_data.data(), 0, ggml_nbytes(inp_pos));
        ggml_backend_tensor_set(inp_idxs, idx_data.data(), 0, ggml_nbytes(inp_idxs));
        ggml_backend_tensor_set(kq_mask, mask_data.data(), 0, ggml_nbytes(kq_mask));

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> out(n_vocab);
        ggml_backend_tensor_get(logits_last, out.data(), 0, static_cast<size_t>(n_vocab) * sizeof(float));
        ggml_free(ctx);
        return out;
    }

    ~NativeGgmlQwen() {
        if (allocr)     ggml_gallocr_free(allocr);
        if (kv_buf)     ggml_backend_buffer_free(kv_buf);
        if (kv_ctx)     ggml_free(kv_ctx);
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
        if (backend)    ggml_backend_free(backend);
    }
};
#endif

int main(int argc, char* argv[]) {
    bool use_mtp   = false;
    int  n_drafts  = 0; // 0 = 自适应 [1..3], >=1 = 固定草案步数
    std::string oom_path;
    std::vector<const char*> pos_args;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mtp") == 0) {
            use_mtp = true;
        } else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) {
            n_drafts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else {
            pos_args.push_back(argv[i]);
        }
    }
    if (pos_args.empty()) {
        std::fprintf(stderr, "Usage: %s [--oom script.oom] [--mtp] [--drafts K] <model> [prompt] [max_new_tokens]\n", argv[0]);
        return 1;
    }
    const char* gguf_path = pos_args[0];
    const char* prompt    = (pos_args.size() >= 2) ? pos_args[1] : "The capital of France is";
    int         max_new   = (pos_args.size() >= 3) ? std::atoi(pos_args[2]) : 128;

    llmoo::Model model;
    if (use_mtp) model.set_mtp_enabled(true, n_drafts);
    const bool init_ok = oom_path.empty()
                             ? model.init(gguf_path, std::max(512, max_new + 256))
                             : model.init_from_oom(gguf_path, oom_path.c_str(), std::max(512, max_new + 256));
    if (!init_ok) {
        std::fprintf(stderr, "Failed to init llmoo::Model\n");
        return 1;
    }
    model.set_generation_params(0.0f, max_new);
    std::printf("[llmoo] Backend: %s\n", model.backend_name());
    std::printf("[llmoo] Resolved caches (%zu, total %.2f MB):\n",
                model.compiled_ir().caches.size(),
                static_cast<double>(model.compiled_ir().total_cache_bytes) / (1024.0 * 1024.0));
    for (const auto& c : model.compiled_ir().caches) {
        std::printf("  - %-13s mode=%-6s dtype=%-4s layers=%d dim=%d len=%d (%.2f MB)\n",
                    c.name.c_str(), llmoo::cache_mode_name(c.mode), llmoo::dtype_name(c.dtype),
                    c.n_layers, c.feature_dim, c.length,
                    static_cast<double>(c.total_bytes) / (1024.0 * 1024.0));
    }

    llmoo::String prompt_str(prompt);
    std::vector<int32_t> prompt_ids = model.encode(prompt_str);
    std::printf("[Prefill] Prompt tokens (%zu):", prompt_ids.size());
    for (int32_t id : prompt_ids) std::printf(" %d", id);
    std::printf("\n");

    std::vector<float> logits_llmoo;
    model.reset_caches();
    model.forward_tokens(prompt_ids, 0, logits_llmoo);

    // 打印 Top-3 预测 token
    std::vector<int> idx(logits_llmoo.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(),
                      [&](int a, int b) { return logits_llmoo[a] > logits_llmoo[b]; });
    std::printf("[Prefill] Top-3 logits: %d(%.4f), %d(%.4f), %d(%.4f)\n",
                idx[0], logits_llmoo[idx[0]], idx[1], logits_llmoo[idx[1]], idx[2], logits_llmoo[idx[2]]);

    model.reset_mtp_stats();
    llmoo::String out_llmoo;
    std::vector<int32_t> out_toks;
    auto t0 = std::chrono::steady_clock::now();
    model.generate(prompt_str, out_llmoo, &out_toks);
    auto t1 = std::chrono::steady_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("\n--- llmoo output (%zu tokens, %.2f ms, %.2f tok/s) ---\n%s\n",
                out_toks.size(), gen_ms,
                (gen_ms > 0.0) ? (static_cast<double>(out_toks.size()) * 1000.0 / gen_ms) : 0.0,
                out_llmoo.c_str());
    if (model.has_mtp()) {
        auto st = model.mtp_stats();
        double accept_rate = (st.total_drafts > 0)
                                 ? (100.0 * static_cast<double>(st.total_accepted) / static_cast<double>(st.total_drafts))
                                 : 0.0;
        double avg_tok = (st.total_rounds > 0)
                             ? (static_cast<double>(st.total_emitted) / static_cast<double>(st.total_rounds))
                             : 0.0;
        std::printf("[MTP] rounds=%d drafts=%d accepted=%d (%.1f%%) avg_tok/round=%.2f\n",
                    st.total_rounds, st.total_drafts, st.total_accepted, accept_rate, avg_tok);
    }

#ifdef LLMOO_BACKEND_GGML
    NativeGgmlQwen native;
    if (!native.init(gguf_path, 512)) {
        std::fprintf(stderr, "Failed to init NativeGgmlQwen\n");
        return 1;
    }
    std::vector<float> logits_native = native.forward(prompt_ids, 0);

    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_llmoo.size(); ++i) {
        float d = std::fabs(logits_llmoo[i] - logits_native[i]);
        if (d > max_diff) max_diff = d;
    }
    std::printf("\n[Check 1] Prefill logits max_abs_diff vs NativeGGML = %.6e\n", max_diff);

    ggml_backend_buffer_clear(native.kv_buf, 0);
    std::vector<float> cur_logits = native.forward(prompt_ids, 0);
    int n_past = static_cast<int>(prompt_ids.size());
    llmoo::String out_native;

    auto argmax = [](const std::vector<float>& v) -> int32_t {
        int32_t best = 0;
        for (size_t i = 1; i < v.size(); ++i)
            if (v[i] > v[best]) best = static_cast<int32_t>(i);
        return best;
    };

    int32_t next_id = argmax(cur_logits);
    for (int step = 0; step < max_new; ++step) {
        if (next_id == model.config().get_int("eos_id", -1) || next_id == model.config().get_int("bos_id", -1)) break;
        llmoo::String piece = model.decode_token(next_id);
        out_native.append(piece.c_str(), piece.size());
        cur_logits = native.forward({next_id}, n_past);
        n_past += 1;
        next_id = argmax(cur_logits);
    }

    std::printf("\n--- native output ---\n%s\n", out_native.c_str());
    bool ok = (max_diff < 1e-4f) && (out_llmoo == out_native);
    std::printf("\n[Result] %s\n", ok ? "PASS: outputs match!" : "FAIL: mismatch detected!");
    return ok ? 0 : 1;
#else
    return 0;
#endif
}
