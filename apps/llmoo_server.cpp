#include "llmoo/llmoo.hpp"
#include "llmoo/server/openai_api.hpp"
#include "httplib.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>

namespace {

httplib::Server* g_server = nullptr;

void handle_signal(int) {
    if (g_server) g_server->stop();
}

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
        std::fprintf(stderr, "[llmoo_server] --apply-use: failed to open %s\n", target.c_str());
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ifs.close();
    const std::string base_dir = fs::path(target).parent_path().string();
    auto sync = llmoo::oom::sync_oom_use_directive(oss.str(), /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        std::fprintf(stderr, "[llmoo_server] --apply-use failed on %s: %s\n", target.c_str(), sync.error_message.c_str());
        return false;
    }
    if (sync.changed) {
        std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(sync.new_source.data(), static_cast<std::streamsize>(sync.new_source.size()))) {
            std::fprintf(stderr, "[llmoo_server] --apply-use: failed writing %s\n", target.c_str());
            return false;
        }
        std::printf("[llmoo_server] Applied latest @use(\"%s\") to %s\n", sync.use_path.c_str(), target.c_str());
    }
    return true;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <path> [options]\n"
                 "Options:\n"
                 "  -m, --model <path>        GGUF file or Safetensors model directory (required)\n"
                 "  --oom <path.oom>          Optional external .oom model architecture script\n"
                 "  --apply-use               Ignore @use E056 conflict and apply latest @use to fn arch\n"
                 "  --host <addr>             Listen host (default: 127.0.0.1)\n"
                 "  -p, --port <port>         Listen port (default: 8080)\n"
                 "  -c, --ctx <tokens>        Max context length (default: 262144 on macOS / 4096 on Linux)\n"
                 "  --model-name <id>         Exposed OpenAI model ID (default: model basename)\n"
                 "  --mtp                     Enable MTP speculative decoding (Qwen4 MLX)\n"
                 "  --drafts <K>              MTP draft count (0=auto[1..3], 1..8=fixed)\n"
                 "  --kv-cache-dir <dir>      Prefix KV cache directory (default: /tmp/llmoo_kv_cache)\n"
                 "  --no-kv-cache             Disable disk prefix KV caching\n",
                 prog);
}

} // namespace

int main(int argc, char* argv[]) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::string model_path;
    std::string oom_path;
    std::string host = "127.0.0.1";
    int         port = 8080;
#ifdef __APPLE__
    int         max_ctx = 262144;
#else
    int         max_ctx = 4096;
#endif
    std::string model_name;
    bool        use_mtp   = false;
    bool        apply_use = false;
    int         n_drafts  = 0;
    std::string kv_cache_dir = "/tmp/llmoo_kv_cache";

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "-m") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else if (std::strcmp(argv[i], "--apply-use") == 0) {
            apply_use = true;
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if ((std::strcmp(argv[i], "--port") == 0 || std::strcmp(argv[i], "-p") == 0) && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--ctx") == 0 || std::strcmp(argv[i], "-c") == 0) && i + 1 < argc) {
            max_ctx = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            model_name = argv[++i];
        } else if (std::strcmp(argv[i], "--mtp") == 0) {
            use_mtp = true;
        } else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) {
            n_drafts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--kv-cache-dir") == 0 && i + 1 < argc) {
            kv_cache_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--no-kv-cache") == 0) {
            kv_cache_dir.clear();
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
        if (model_name.empty()) model_name = "llmoo-model";
    }

    if (apply_use && !apply_oom_use_on_disk(oom_path, model_path)) {
        return 1;
    }

    llmoo::Model model;
    if (use_mtp) model.set_mtp_enabled(true, n_drafts);
    if (!kv_cache_dir.empty()) model.set_kv_cache_dir(kv_cache_dir);
    std::printf("[llmoo_server] Loading model '%s' (max_ctx=%d, mtp=%s, kv_cache_dir=%s)...\n",
                model_path.c_str(), max_ctx, use_mtp ? "ON" : "OFF",
                kv_cache_dir.empty() ? "OFF" : kv_cache_dir.c_str());
    const bool init_ok = oom_path.empty()
                             ? model.init(model_path.c_str(), max_ctx)
                             : model.init_from_oom(model_path.c_str(), oom_path.c_str(), max_ctx);
    if (!init_ok) {
        std::fprintf(stderr, "[llmoo_server] Failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    std::mutex model_mu;
    llmoo::OpenAiServerContext ctx{model, model_mu, model_name};

    httplib::Server svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_idle_interval(0, 100000);
    llmoo::register_openai_routes(svr, ctx);

    g_server = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::printf("[llmoo_server] Backend : %s\n", model.backend_name());
    std::printf("[llmoo_server] Model ID: %s (arch=%s, n_ctx=%d, mtp=%s)\n",
                model_name.c_str(), model.config().arch.c_str(), model.config().get_int("n_ctx", 0),
                model.has_mtp() ? "ON" : "OFF");
    std::printf("[llmoo_server] Listening on http://%s:%d\n", host.c_str(), port);
    std::printf("[llmoo_server] Endpoints: GET /health, GET /v1/models, POST /v1/responses, POST /v1/chat/completions, POST /v1/completions\n");
    std::fflush(stdout);

    if (!svr.listen(host, port)) {
        std::fprintf(stderr, "[llmoo_server] Failed to bind http://%s:%d\n", host.c_str(), port);
        return 1;
    }
    std::printf("\n[llmoo_server] Server stopped cleanly.\n");
    return 0;
}
