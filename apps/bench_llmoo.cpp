#include "llmoo/llmoo.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [n_prompt=128] [n_gen=64] [runs=3]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const int   n_prompt   = (argc >= 3) ? std::atoi(argv[2]) : 128;
    const int   n_gen      = (argc >= 4) ? std::atoi(argv[3]) : 64;
    const int   runs       = (argc >= 5) ? std::atoi(argv[4]) : 3;

    const int max_ctx = n_prompt + n_gen + 32;

    llmoo::Model model;
    if (!model.init(model_path, max_ctx)) {
        std::fprintf(stderr, "[bench_llmoo] Failed to init model: %s\n", model_path);
        return 1;
    }

    std::vector<int32_t> seed = model.encode(llmoo::String("The quick brown fox jumps over the lazy dog. "));
    if (seed.empty()) seed.push_back(1);
    std::vector<int32_t> prompt_ids(static_cast<size_t>(n_prompt));
    for (int i = 0; i < n_prompt; ++i) {
        prompt_ids[static_cast<size_t>(i)] = seed[static_cast<size_t>(i) % seed.size()];
    }

    int32_t next_id = 0;
    std::vector<int32_t> gen_tokens;

    // 完整预热：同时预热 Prefill（n_prompt）与 Decode（n_tokens=1 流水线）
    model.reset_caches();
    if (!model.forward_tokens_greedy(prompt_ids, 0, next_id)) {
        std::fprintf(stderr, "[bench_llmoo] Prefill warmup failed\n");
        return 1;
    }
    if (!model.decode_greedy_steps(next_id, n_prompt, 4, false, gen_tokens)) {
        std::fprintf(stderr, "[bench_llmoo] Decode warmup failed\n");
        return 1;
    }

    double total_prefill_ms = 0.0;
    double total_decode_ms  = 0.0;

    for (int r = 0; r < runs; ++r) {
        model.reset_caches();

        // 1. Prefill 计时
        auto t0 = std::chrono::steady_clock::now();
        model.forward_tokens_greedy(prompt_ids, 0, next_id);
        auto t1 = std::chrono::steady_clock::now();
        total_prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 2. Decode 计时（利用 KV Cache，从 n_past = 0 连续生成 n_gen 步，与 llama-bench -n N 对齐）
        model.reset_caches();
        auto t2 = std::chrono::steady_clock::now();
        model.decode_greedy_steps(prompt_ids[0], 0, n_gen, false, gen_tokens);
        auto t3 = std::chrono::steady_clock::now();
        total_decode_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    double avg_prefill_ms = total_prefill_ms / runs;
    double avg_decode_ms  = total_decode_ms / runs;
    double prefill_tps    = (n_prompt * 1000.0) / avg_prefill_ms;
    double decode_tps     = (n_gen * 1000.0) / avg_decode_ms;

    std::printf("BACKEND=%s\n", model.backend_name());
    std::printf("CACHE_BYTES=%zu\n", model.compiled_ir().total_cache_bytes);
    std::printf("PREFILL_TOKENS=%d PREFILL_MS=%.2f PREFILL_TPS=%.2f\n", n_prompt, avg_prefill_ms, prefill_tps);
    std::printf("DECODE_TOKENS=%d DECODE_MS=%.2f DECODE_TPS=%.2f\n", n_gen, avg_decode_ms, decode_tps);
    return 0;
}
