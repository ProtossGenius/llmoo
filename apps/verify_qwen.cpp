#include "llmoo/llmoo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool apply_oom_use_on_disk(const std::string& oom_path, const char* model_path) {
    namespace fs = std::filesystem;
    std::string target = oom_path;
    if (target.empty() && model_path && model_path[0] != '\0') {
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            fs::path local = fs::path(model_path) / "model.oom";
            if (fs::exists(local, ec)) target = local.string();
        }
    }
    if (target.empty()) return true;
    std::ifstream ifs(target);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[llmoo] --apply-use: failed to open %s\n", target.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string base_dir = fs::path(target).parent_path().string();
    auto sync = llmoo::oom::sync_oom_use_directive(oss.str(), /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        std::fprintf(stderr, "[llmoo] --apply-use failed on %s: %s\n", target.c_str(), sync.error_message.c_str());
        return false;
    }
    if (sync.changed) {
        std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(sync.new_source.data(), static_cast<std::streamsize>(sync.new_source.size()))) {
            std::fprintf(stderr, "[llmoo] --apply-use: failed writing %s\n", target.c_str());
            return false;
        }
        std::printf("[llmoo] Applied latest @use(\"%s\") to %s\n", sync.use_path.c_str(), target.c_str());
    }
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    bool use_mtp   = false;
    bool apply_use = false;
    int  n_drafts  = 0; // 0 = 自适应 [1..3], >=1 = 固定草案步数
    std::string oom_path;
    std::vector<const char*> pos_args;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mtp") == 0) {
            use_mtp = true;
        } else if (std::strcmp(argv[i], "--apply-use") == 0) {
            apply_use = true;
        } else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) {
            n_drafts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else {
            pos_args.push_back(argv[i]);
        }
    }
    if (pos_args.empty()) {
        std::fprintf(stderr, "Usage: %s [--oom script.oom] [--apply-use] [--mtp] [--drafts K] <model> [prompt] [max_new_tokens]\n", argv[0]);
        return 1;
    }
    const char* model_path = pos_args[0];
    const char* prompt     = (pos_args.size() >= 2) ? pos_args[1] : "The capital of France is";
    int         max_new    = (pos_args.size() >= 3) ? std::atoi(pos_args[2]) : 128;

    if (apply_use && !apply_oom_use_on_disk(oom_path, model_path)) {
        return 1;
    }

    llmoo::Model model;
    if (use_mtp) model.set_mtp_enabled(true, n_drafts);
    const bool init_ok = oom_path.empty()
                             ? model.init(model_path, std::max(512, max_new + 256))
                             : model.init_from_oom(model_path, oom_path.c_str(), std::max(512, max_new + 256));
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
    if (logits_llmoo.size() >= 3) {
        std::vector<int> idx(logits_llmoo.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
        std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(),
                          [&](int a, int b) { return logits_llmoo[a] > logits_llmoo[b]; });
        std::printf("[Prefill] Top-3 logits: %d(%.4f), %d(%.4f), %d(%.4f)\n",
                    idx[0], logits_llmoo[idx[0]], idx[1], logits_llmoo[idx[1]], idx[2], logits_llmoo[idx[2]]);
    }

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

    return 0;
}
