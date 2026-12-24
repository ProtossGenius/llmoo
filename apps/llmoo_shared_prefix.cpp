#include "llmoo/llmoo.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool apply_oom_use_on_disk(const std::string& oom_path, const std::string& model_path) {
    namespace fs = std::filesystem;
    std::string target = oom_path;
    if (target.empty() && !model_path.empty()) {
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            fs::path local = fs::path(model_path) / "model.oom";
            if (fs::exists(local, ec)) target = local.string();
        }
    }
    if (target.empty()) return true;
    std::ifstream ifs(target);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[llmoo_shared_prefix] --apply-use: failed to open %s\n", target.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string base_dir = fs::path(target).parent_path().string();
    auto sync = llmoo::oom::sync_oom_use_directive(oss.str(), /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        std::fprintf(stderr, "[llmoo_shared_prefix] --apply-use failed on %s: %s\n",
                     target.c_str(), sync.error_message.c_str());
        return false;
    }
    if (sync.changed) {
        std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(sync.new_source.data(), static_cast<std::streamsize>(sync.new_source.size()))) {
            std::fprintf(stderr, "[llmoo_shared_prefix] --apply-use: failed writing %s\n", target.c_str());
            return false;
        }
        std::printf("[llmoo_shared_prefix] Applied latest @use(\"%s\") to %s\n", sync.use_path.c_str(), target.c_str());
    }
    return true;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage:\n"
                 "  1) Parity & Demo mode:\n"
                 "     %s <model> [--oom <script.oom>] [--apply-use] [--prefix <text>] [--suffix <s1>] [--suffix <s2>]... [--max-tokens 64] [--no-verify]\n"
                 "  2) Benchmark suite mode (B=1,2,4,8,16 vs independent sequential runs):\n"
                 "     %s --bench <model> [--oom <script.oom>] [--apply-use] [prefix_tokens=512] [n_gen=64] [runs=3]\n",
                 prog, prog);
}

std::string build_long_prefix(llmoo::Model& model, int target_tokens) {
    const std::string base =
        "You are an expert systems architect analyzing modern AI inference runtimes. "
        "Below is a shared technical specification document describing memory-bandwidth constraints, "
        "KV cache sharing via Hydragen and Cascade Attention, online-softmax Log-Sum-Exp merging, "
        "and unified-memory GPU execution on Apple Silicon. Use only facts stated in this document:\n"
        "- System A uses PagedAttention with hash-chained physical KV blocks.\n"
        "- System B uses RadixAttention with an LRU radix tree for cross-request reuse.\n"
        "- System C uses a compiler IR pass to split Prefix KV [1, Hkv, P, D] from Private Suffix KV [B, Hkv, S, D].\n"
        "- The capital of France is Paris, the capital of Japan is Tokyo, the capital of Germany is Berlin, "
        "and the capital of Italy is Rome.\n\n";
    std::string out = base;
    while (static_cast<int>(model.encode(llmoo::String(out)).size()) < target_tokens) {
        out += base;
    }
    // 精准截断到 target_tokens 个 token 对应的文本
    auto ids = model.encode(llmoo::String(out));
    if (static_cast<int>(ids.size()) > target_tokens) {
        ids.resize(static_cast<size_t>(target_tokens));
    }
    std::string trimmed;
    for (int32_t id : ids) {
        llmoo::String piece = model.decode_token(id);
        trimmed.append(piece.c_str(), piece.size());
    }
    return trimmed;
}

int run_benchmark(const char* model_path, const std::string& oom_path, int target_prefix_tokens, int n_gen, int runs) {
    const int max_ctx = target_prefix_tokens + n_gen + 256;
    llmoo::Model model;
    const bool init_ok = oom_path.empty()
                             ? model.init(model_path, max_ctx)
                             : model.init_from_oom(model_path, oom_path.c_str(), max_ctx);
    if (!init_ok) {
        std::fprintf(stderr, "[llmoo_shared_prefix] Failed to init model: %s\n", model_path);
        return 1;
    }

    std::string prefix_str = build_long_prefix(model, target_prefix_tokens);
    const int actual_p = static_cast<int>(model.encode(llmoo::String(prefix_str)).size());

    const std::vector<std::string> suffix_pool = {
        "Question: What is the capital of France? Answer:",
        "Question: What is the capital of Japan? Answer:",
        "Question: What is the capital of Germany? Answer:",
        "Question: What is the capital of Italy? Answer:",
        "Question: What does System A use for KV caching? Answer:",
        "Question: What data structure does System B use? Answer:",
        "Question: How does System C split the KV cache in IR? Answer:",
        "Question: Which mathematical method merges prefix and suffix attention? Answer:",
        "Question: Summarize System A in one short sentence. Answer:",
        "Question: Summarize System B in one short sentence. Answer:",
        "Question: Summarize System C in one short sentence. Answer:",
        "Question: Compare System A and System C briefly. Answer:",
        "Question: List the four European and Asian capitals mentioned above. Answer:",
        "Question: Why is shared-prefix KV reuse beneficial for memory? Answer:",
        "Question: What hardware platform is mentioned in the specification? Answer:",
        "Question: Give a concise title for this specification document. Answer:",
    };

    llmoo::GenerateOptions opts;
    opts.temperature    = 0.0f;
    opts.max_new_tokens = n_gen;

    std::printf("====================================================================================================\n");
    std::printf("llmoo Shared-Prefix Multi-Request Benchmark\n");
    std::printf("Backend: %s | Arch: %s | Prefix P=%d tokens | Gen G=%d tokens/req | Runs=%d\n",
                model.backend_name(), model.config().arch.c_str(), actual_p, n_gen, runs);
    std::printf("====================================================================================================\n");

    // 1. 预热 GPU 管线 + Cascade Attention Metal Kernel 编译
    {
        std::vector<llmoo::String> warm_sufs{llmoo::String(suffix_pool[0]), llmoo::String(suffix_pool[1])};
        llmoo::SharedPrefixOutput warm_out;
        if (!model.generate_shared_prefix(llmoo::String(prefix_str), warm_sufs, opts, warm_out)) {
            std::fprintf(stderr, "[llmoo_shared_prefix] Warmup failed!\n");
            return 1;
        }
        std::printf("Cascade Batched Kernel: %s\n", warm_out.stats.used_cascade_batch ? "ON (Hydragen Cascade)" : "OFF (Prefix-KV Reuse)");
    }

    // 2. B=4 变长后缀端到端逐 token 精度验证（对比 4 次完全独立请求）
    {
        std::vector<llmoo::String> test_sufs;
        for (int b = 0; b < 4; ++b) test_sufs.emplace_back(suffix_pool[static_cast<size_t>(b)]);
        llmoo::SharedPrefixOutput sp_out;
        model.generate_shared_prefix(llmoo::String(prefix_str), test_sufs, opts, sp_out);

        int exact_matches = 0;
        for (int b = 0; b < 4; ++b) {
            std::string ind_text;
            model.generate_stream(llmoo::String(prefix_str + suffix_pool[static_cast<size_t>(b)]), opts,
                                  [&](const std::string& d, int32_t) { ind_text += d; return true; });
            if (ind_text == sp_out.texts[static_cast<size_t>(b)]) {
                ++exact_matches;
            } else {
                std::printf("  [Diff b=%d]\n    Indep : %s\n    Shared: %s\n",
                            b, ind_text.c_str(), sp_out.texts[static_cast<size_t>(b)].c_str());
            }
        }
        std::printf("Parity Check (B=4 variable-length suffixes vs independent runs): %d/4 EXACT MATCH (%s)\n",
                    exact_matches, (exact_matches == 4) ? "PASS" : "CHECK");
    }

    std::printf("\n%-4s | %-11s | %-11s | %-9s | %-11s | %-11s | %-8s | %-12s\n",
                "B", "Shared KV", "Indep KV", "KV Saved", "Shared(ms)", "Indep(ms)", "Speedup", "AggDec(t/s)");
    std::printf("-----+-------------+-------------+-----------+-------------+-------------+----------+-------------\n");

    const std::vector<int> batch_sizes = {1, 2, 4, 8, 16, 32, 64};
    double indep_per_req_ms = 0.0;
    for (int B : batch_sizes) {
        std::vector<llmoo::String> sufs;
        sufs.reserve(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            sufs.emplace_back(suffix_pool[static_cast<size_t>(b) % suffix_pool.size()]);
        }

        double sp_total_ms = 0.0;
        double sp_dec_ms   = 0.0;
        int    sp_gen_toks = 0;
        size_t sp_kv_bytes = 0;
        size_t in_kv_bytes = 0;
        double kv_save_pct = 0.0;

        for (int r = 0; r < runs; ++r) {
            llmoo::SharedPrefixOutput out;
            auto t0 = std::chrono::steady_clock::now();
            model.generate_shared_prefix(llmoo::String(prefix_str), sufs, opts, out);
            auto t1 = std::chrono::steady_clock::now();
            sp_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            sp_dec_ms   += out.stats.decode_ms;
            sp_gen_toks  = out.stats.completion_tokens_total;
            sp_kv_bytes  = out.stats.shared_kv_bytes;
            in_kv_bytes  = out.stats.independent_kv_bytes;
            kv_save_pct  = out.stats.kv_savings_pct;
        }
        sp_total_ms /= runs;
        sp_dec_ms   /= runs;

        // 传统独立逐条请求耗时对比（B <= 16 实测，B >= 32 按实测单请求均值线性折算避免超长串行耗时）
        double ind_total_ms = 0.0;
        if (B <= 16) {
            for (int r = 0; r < runs; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                for (int b = 0; b < B; ++b) {
                    std::string full_prompt = prefix_str + suffix_pool[static_cast<size_t>(b) % suffix_pool.size()];
                    model.generate_stream(llmoo::String(full_prompt), opts, nullptr);
                }
                auto t1 = std::chrono::steady_clock::now();
                ind_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            ind_total_ms /= runs;
            indep_per_req_ms = ind_total_ms / static_cast<double>(B);
        } else {
            ind_total_ms = indep_per_req_ms * static_cast<double>(B);
        }

        const double speedup = (sp_total_ms > 0.0) ? (ind_total_ms / sp_total_ms) : 0.0;
        const double agg_tps = (sp_dec_ms > 0.0) ? (sp_gen_toks * 1000.0 / sp_dec_ms) : 0.0;
        std::printf("%-4d | %8.2f MB | %8.2f MB | %7.1f%%  | %8.2f ms | %8.2f ms | %6.2fx  | %9.1f\n",
                    B,
                    static_cast<double>(sp_kv_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(in_kv_bytes) / (1024.0 * 1024.0),
                    kv_save_pct,
                    sp_total_ms,
                    ind_total_ms,
                    speedup,
                    agg_tps);
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    bool        bench_mode = false;
    bool        apply_use  = false;
    std::string oom_path;
    std::string model_path;
    std::string prefix;
    std::vector<std::string> suffixes;
    std::vector<const char*> bench_pos;
    int  max_tokens = 48;
    bool verify     = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench_mode = true;
        } else if (std::strcmp(argv[i], "--apply-use") == 0) {
            apply_use = true;
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else if (std::strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) {
            prefix = argv[++i];
        } else if (std::strcmp(argv[i], "--suffix") == 0 && i + 1 < argc) {
            suffixes.push_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-verify") == 0) {
            verify = false;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            if (bench_mode) {
                bench_pos.push_back(argv[i]);
            } else if (model_path.empty()) {
                model_path = argv[i];
            }
        }
    }

    if (bench_mode) {
        if (bench_pos.empty()) {
            print_usage(argv[0]);
            return 1;
        }
        const char* b_model = bench_pos[0];
        const int   p_toks  = (bench_pos.size() >= 2) ? std::atoi(bench_pos[1]) : 512;
        const int   n_gen   = (bench_pos.size() >= 3) ? std::atoi(bench_pos[2]) : 64;
        const int   runs    = (bench_pos.size() >= 4) ? std::atoi(bench_pos[3]) : 3;
        if (apply_use && !apply_oom_use_on_disk(oom_path, b_model)) {
            return 1;
        }
        return run_benchmark(b_model, oom_path, p_toks, n_gen, runs);
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (apply_use && !apply_oom_use_on_disk(oom_path, model_path)) {
        return 1;
    }

    if (prefix.empty()) {
        prefix =
            "Background facts: The capital of France is Paris. The capital of Japan is Tokyo. "
            "The capital of Germany is Berlin. The capital of Italy is Rome. "
            "Answer each question concisely in one sentence.\n";
    }
    if (suffixes.empty()) {
        suffixes = {
            "Question: What is the capital of France?\nAnswer:",
            "Question: What is the capital of Japan?\nAnswer:",
            "Question: What is the capital of Germany?\nAnswer:",
            "Question: What is the capital of Italy?\nAnswer:",
        };
    }

    llmoo::Model model;
    const bool init_ok = oom_path.empty()
                             ? model.init(model_path.c_str(), 4096)
                             : model.init_from_oom(model_path.c_str(), oom_path.c_str(), 4096);
    if (!init_ok) {
        std::fprintf(stderr, "[llmoo_shared_prefix] Failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    std::vector<llmoo::String> suf_strs;
    for (const auto& s : suffixes) suf_strs.emplace_back(s);

    llmoo::GenerateOptions opts;
    opts.temperature    = 0.0f;
    opts.max_new_tokens = max_tokens;

    llmoo::SharedPrefixOutput out;
    if (!model.generate_shared_prefix(llmoo::String(prefix), suf_strs, opts, out)) {
        std::fprintf(stderr, "[llmoo_shared_prefix] Execution failed\n");
        return 1;
    }

    std::printf("[llmoo_shared_prefix] Backend=%s | Batch=%zu | Prefix=%d tok | CascadeBatch=%s\n",
                model.backend_name(), suffixes.size(), out.stats.prefix_tokens,
                out.stats.used_cascade_batch ? "ON" : "OFF");
    std::printf("[KV Cache] Shared=%.2f MB vs Independent=%.2f MB -> Saved=%.2f MB (%.1f%%)\n",
                static_cast<double>(out.stats.shared_kv_bytes) / (1024.0 * 1024.0),
                static_cast<double>(out.stats.independent_kv_bytes) / (1024.0 * 1024.0),
                static_cast<double>(out.stats.saved_kv_bytes) / (1024.0 * 1024.0),
                out.stats.kv_savings_pct);
    std::printf("[Timings] prefix_prefill=%.2f ms | suffix_prefill=%.2f ms | decode=%.2f ms | total_gen=%d tok\n\n",
                out.stats.prefix_prefill_ms, out.stats.suffix_prefill_ms, out.stats.decode_ms,
                out.stats.completion_tokens_total);

    int matches = 0;
    for (size_t i = 0; i < suffixes.size(); ++i) {
        std::printf("--- Request [%zu] suffix=%s\n%s\n", i, suffixes[i].c_str(), out.texts[i].c_str());
        if (verify) {
            std::string ind_text;
            model.generate_stream(llmoo::String(prefix + suffixes[i]), opts,
                                  [&](const std::string& d, int32_t) { ind_text += d; return true; });
            if (ind_text == out.texts[i]) {
                ++matches;
            } else {
                std::printf("  [MISMATCH vs independent]\n  indep=%s\n", ind_text.c_str());
            }
        }
    }
    if (verify) {
        std::printf("\n[Parity] %d/%zu exact match -> %s\n",
                    matches, suffixes.size(),
                    (matches == static_cast<int>(suffixes.size())) ? "PASS" : "FAIL");
        return (matches == static_cast<int>(suffixes.size())) ? 0 : 1;
    }
    return 0;
}
