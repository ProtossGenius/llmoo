#include "llmoo/llmoo.hpp"
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

namespace {

httplib::Server* g_sp_server = nullptr;

void handle_signal(int) {
    if (g_sp_server) g_sp_server->stop();
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <path> [options]\n"
                 "Dedicated Shared-Prefix Multi-Request HTTP Server (Hydragen / Cascade Attention)\n"
                 "Options:\n"
                 "  -m, --model <path>        GGUF file or Safetensors model directory (required)\n"
                 "  --host <addr>             Listen host (default: 127.0.0.1)\n"
                 "  -p, --port <port>         Listen port (default: 8081)\n"
                 "  -c, --ctx <tokens>        Max context length (default: 4096)\n"
                 "  --model-name <id>         Exposed model ID (default: model basename)\n",
                 prog);
}

} // namespace

int main(int argc, char* argv[]) {
    std::string model_path;
    std::string host = "127.0.0.1";
    int         port = 8081;
    int         max_ctx = 4096;
    std::string model_name;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "-m") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if ((std::strcmp(argv[i], "--port") == 0 || std::strcmp(argv[i], "-p") == 0) && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--ctx") == 0 || std::strcmp(argv[i], "-c") == 0) && i + 1 < argc) {
            max_ctx = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            model_name = argv[++i];
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (model_path.empty() && argv[i][0] != '-') {
            model_path = argv[i];
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (model_name.empty()) {
        std::filesystem::path p(model_path);
        model_name = p.filename().empty() ? p.parent_path().filename().string() : p.filename().string();
        if (model_name.empty()) model_name = "llmoo-shared-prefix";
    }

    llmoo::Model model;
    std::printf("[llmoo_shared_prefix_server] Loading model '%s' (max_ctx=%d)...\n",
                model_path.c_str(), max_ctx);
    if (!model.init(model_path.c_str(), max_ctx)) {
        std::fprintf(stderr, "[llmoo_shared_prefix_server] Failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    // 预检验 IR 同头多请求两阶段图编译结果（输出典型 B=8, P=1024, S_cap=128 时的 KV 内存节省率）
    llmoo::CompiledSharedPrefixIR sample_sp;
    if (model.compile_shared_prefix(8, 1024, 128, sample_sp)) {
        std::printf("[llmoo_shared_prefix_server] IR Cascade Graph ready (cascade=%s): "
                    "example B=8, P=1024, S=128 -> Shared KV %.2f MB vs Indep %.2f MB (saves %.1f%%)\n",
                    sample_sp.uses_cascade_attention ? "ON" : "OFF",
                    static_cast<double>(sample_sp.total_shared_kv_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(sample_sp.independent_kv_bytes) / (1024.0 * 1024.0),
                    sample_sp.kv_savings_pct);
    }

    std::mutex model_mu;
    llmoo::OpenAiServerContext ctx{model, model_mu, model_name};

    httplib::Server svr;
    llmoo::register_shared_prefix_routes(svr, ctx, /*include_meta_routes=*/true);

    g_sp_server = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::printf("[llmoo_shared_prefix_server] Backend : %s\n", model.backend_name());
    std::printf("[llmoo_shared_prefix_server] Model ID: %s (arch=%s, n_ctx=%d)\n",
                model_name.c_str(), model.config().arch.c_str(), model.config().get_int("n_ctx", 0));
    std::printf("[llmoo_shared_prefix_server] Listening on http://%s:%d\n", host.c_str(), port);
    std::printf("[llmoo_shared_prefix_server] Endpoints: GET /health, GET /v1/models, "
                "POST /v1/shared_prefix/completions, POST /v1/shared_prefix/chat/completions\n");
    std::fflush(stdout);

    if (!svr.listen(host, port)) {
        std::fprintf(stderr, "[llmoo_shared_prefix_server] Failed to bind http://%s:%d\n", host.c_str(), port);
        return 1;
    }
    std::printf("\n[llmoo_shared_prefix_server] Server stopped cleanly.\n");
    return 0;
}
