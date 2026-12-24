#include "llmoo/llmoo.hpp"
#include "llmoo/server/model_pool.hpp"
#include "llmoo/server/openai_api.hpp"
#include "llmoo/server/remote_client.hpp"
#include "httplib.h"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

httplib::Server* g_server = nullptr;

void handle_signal(int) {
    if (g_server) g_server->stop();
}

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [options]\n"
        "\n"
        "llmoo_server — Multi-Model Zero-Cost Pool, 15-Min Idle Cache, OpenAI API & Control Dashboard\n"
        "\n"
        "Can start WITH or WITHOUT --model (empty pool loads models on demand via CLI/clients or dashboard).\n"
        "\n"
        "Options:\n"
        "  -m, --model <path>        Optional initial model (GGUF / Safetensors dir / Llama2C / .llmoo)\n"
        "                            May be passed multiple times to preload multiple models\n"
        "  --oom <path.oom>          Optional external .oom model architecture script for initial model\n"
        "  --apply-use               Ignore @use E056 conflict and apply latest @use to fn arch\n"
        "  --host <addr>             Listen host (default: 127.0.0.1)\n"
        "  -p, --port <port>         Listen port (default: 8080; 0 = ephemeral port)\n"
        "  -c, --ctx <tokens>        Max context length (default: 262144 on macOS / 4096 on Linux)\n"
        "  --model-name <id>         Exposed OpenAI model ID for the first --model\n"
        "  --cache-ttl <seconds>     Idle model cache TTL before auto-unload (default: 900 = 15 min)\n"
        "  --pin                     Pin initial preloaded model(s) (exempt from idle TTL unload)\n"
        "  --mtp                     Enable MTP speculative decoding (Qwen4 MLX)\n"
        "  --drafts <K>              MTP draft count (0=auto[1..3], 1..8=fixed)\n"
        "  --kv-cache-dir <dir>      Prefix KV cache directory (default: /tmp/llmoo_kv_cache)\n"
        "  --no-kv-cache             Disable disk prefix KV caching\n"
        "  --no-registry             Do not write $LLMOO_HOME/server.json (~/.llmoo/server.json)\n"
        "  -h, --help                Show this help message\n",
        prog);
}

} // namespace

int main(int argc, char* argv[]) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    llmoo::set_in_server_process(true);

    std::vector<std::string> model_paths;
    std::string oom_path;
    std::string host = "127.0.0.1";
    int         port = 8080;
#ifdef __APPLE__
    int         max_ctx = 262144;
#else
    int         max_ctx = 4096;
#endif
    std::string model_name;
    int         cache_ttl   = llmoo::ServerModelPool::kDefaultIdleTtlSeconds; // 900s = 15 min
    bool        pin_initial = false;
    bool        use_mtp     = false;
    bool        apply_use   = false;
    bool        no_registry = false;
    int         n_drafts    = 0;
    std::string kv_cache_dir = "/tmp/llmoo_kv_cache";

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "-m") == 0) && i + 1 < argc) {
            model_paths.emplace_back(argv[++i]);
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
        } else if (std::strcmp(argv[i], "--cache-ttl") == 0 && i + 1 < argc) {
            cache_ttl = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--pin") == 0) {
            pin_initial = true;
        } else if (std::strcmp(argv[i], "--mtp") == 0) {
            use_mtp = true;
        } else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) {
            n_drafts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--kv-cache-dir") == 0 && i + 1 < argc) {
            kv_cache_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--no-kv-cache") == 0) {
            kv_cache_dir.clear();
        } else if (std::strcmp(argv[i], "--no-registry") == 0) {
            no_registry = true;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            model_paths.emplace_back(argv[i]);
        }
    }

    llmoo::ServerModelPool pool(cache_ttl, /*start_sweeper=*/true);

    for (size_t idx = 0; idx < model_paths.size(); ++idx) {
        llmoo::ModelLoadRequest req;
        req.model_path   = model_paths[idx];
        req.oom_path     = (idx == 0) ? oom_path : std::string();
        req.model_id     = (idx == 0) ? model_name : std::string();
        req.max_ctx      = max_ctx;
        req.pin          = pin_initial;
        req.use_mtp      = use_mtp;
        req.n_drafts     = n_drafts;
        req.kv_cache_dir = kv_cache_dir;
        req.apply_use    = apply_use;
        req.ttl_seconds  = cache_ttl;

        std::string loaded_id;
        bool reused = false;
        std::string err;
        std::printf("[llmoo_server] Loading model '%s' (max_ctx=%d, mtp=%s, ttl=%ds, pin=%s)...\n",
                    req.model_path.c_str(), max_ctx, use_mtp ? "ON" : "OFF",
                    cache_ttl, pin_initial ? "true" : "false");
        if (!pool.load_model(req, loaded_id, reused, &err)) {
            std::fprintf(stderr, "[llmoo_server] Failed to load model '%s': %s\n",
                         req.model_path.c_str(), err.c_str());
            return 1;
        }
    }

    httplib::Server svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_idle_interval(0, 100000);
    llmoo::register_server_pool_routes(svr, pool);

    int bound_port = port;
    if (port == 0) {
        bound_port = svr.bind_to_any_port(host);
        if (bound_port <= 0) {
            std::fprintf(stderr, "[llmoo_server] Failed to bind ephemeral port on %s\n", host.c_str());
            return 1;
        }
    } else {
        if (!svr.bind_to_port(host, port)) {
            std::fprintf(stderr, "[llmoo_server] Failed to bind http://%s:%d\n", host.c_str(), port);
            return 1;
        }
    }

    pool.set_server_info(host, bound_port);
    const auto health = pool.health_snapshot();
    const std::string display_host = (host == "0.0.0.0" || host == "::") ? "127.0.0.1" : host;
    const std::string server_url   = "http://" + display_host + ":" + std::to_string(bound_port);

    int64_t my_pid = 0;
#ifndef _WIN32
    my_pid = static_cast<int64_t>(::getpid());
#endif
    if (!no_registry) {
        llmoo::ServerRegistryInfo reg;
        reg.pid         = my_pid;
        reg.host        = host;
        reg.port        = bound_port;
        reg.url         = server_url;
        reg.backend     = health.backend;
        reg.ttl_seconds = cache_ttl;
        reg.started_at  = health.started_at;
        if (llmoo::write_server_registry(reg)) {
            std::printf("[llmoo_server] Registry : %s\n", llmoo::server_registry_path().c_str());
        }
    }

    g_server = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::printf("[llmoo_server] Backend  : %s\n", health.backend.c_str());
    std::printf("[llmoo_server] Idle TTL : %ds (%dm %02ds)\n", cache_ttl, cache_ttl / 60, cache_ttl % 60);
    std::printf("[llmoo_server] Loaded   : %d model(s)\n", health.loaded_models);
    std::printf("[llmoo_server] Dashboard: %s/ (and %s/admin)\n", server_url.c_str(), server_url.c_str());
    std::printf("[llmoo_server] OpenAI   : %s/v1/{models,responses,chat/completions,completions,embeddings,audio/*,images/generations}\n",
                server_url.c_str());
    std::printf("[llmoo_server] Pool API : %s/api/v1/{health,models,models/load,models/unload,models/pin,models/ttl,sessions/*,arch_presets}\n",
                server_url.c_str());
    std::fflush(stdout);

    svr.listen_after_bind();

    g_server = nullptr;
    pool.stop_sweeper();
    if (!no_registry) {
        llmoo::remove_server_registry(my_pid);
    }
    std::printf("\n[llmoo_server] Server stopped cleanly.\n");
    return 0;
}
