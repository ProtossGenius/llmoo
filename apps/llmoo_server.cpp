#include "llmoo/llmoo.hpp"
#include "llmoo/ir/aot_artifact.hpp"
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

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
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
        "  -m, --model <path>        Optional initial model (GGUF / Safetensors / Llama2C / .llmoo / .llmooc)\n"
        "                            May be passed multiple times to preload multiple models\n"
        "  --artifact <file.llmooc>  Optional precompiled .llmooc artifact to preload into server pool\n"
        "  --oom <path.oom>          Optional external .oom model architecture script for initial model\n"
        "  --apply-use               Ignore @use E056 conflict and apply latest @use to fn arch\n"
        "  --backend <name>          Preferred compute backend (mlx|cuda|wgpu|cpu|rocm|tpu|auto)\n"
        "  --record <trace.jsonl>    Record incoming /v1/{chat/completions,completions,responses} traffic to JSONL\n"
        "                            (also controllable at runtime via /api/v1/record/{status,toggle})\n"
        "  --host <addr>             Listen host (default: 127.0.0.1)\n"
        "  -p, --port <port>         Listen port (default: 8080; 0 = ephemeral port)\n"
        "  -c, --ctx <tokens>        Max context length (default: 262144 on macOS / 4096 on Linux)\n"
        "  --model-name <id>         Exposed OpenAI model ID for the first --model\n"
        "  --models-dir <dir>        Local model catalog directory (.gguf / .safetensors / .llmooc)\n"
        "                            (default: $LLMOO_MODELS_DIR or $HOME/models/llmoo_bench if exists)\n"
        "  --max-prompt-tokens <N>   Global default max prompt tokens (default: 4096)\n"
        "  --model-prompt-len <id=N> Repeatable per-model max prompt token override (e.g. qwen2.5-14b=8192)\n"
        "  --cache-ttl <seconds>     Idle model cache TTL before auto-unload (default: 900 = 15 min)\n"
        "  --pin                     Pin initial preloaded model(s) (exempt from idle TTL unload)\n"
        "  --mtp                     Enable MTP speculative decoding (Qwen4 MLX)\n"
        "  --drafts <K>              MTP draft count (0=auto[1..3], 1..8=fixed)\n"
        "  --enable-kv-cache         Enable disk prefix KV cache (/tmp/llmoo_kv_cache; OFF by default)\n"
        "  --kv-cache-dir <dir>      Enable disk prefix KV cache at custom directory (default: OFF)\n"
        "  --no-kv-cache             Disable disk prefix KV caching (default)\n"
        "  --no-registry             Do not write $LLMOO_HOME/server.json (~/.llmoo/server.json)\n"
        "  -h, --help                Show this help message\n",
        prog);
}

std::string resolve_default_models_dir() {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (const char* env_md = std::getenv("LLMOO_MODELS_DIR"); env_md && env_md[0] != '\0') {
        if (fs::is_directory(env_md, ec)) return fs::weakly_canonical(env_md, ec).string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        const fs::path bench_dir = fs::path(home) / "models" / "llmoo_bench";
        if (fs::is_directory(bench_dir, ec)) return fs::weakly_canonical(bench_dir, ec).string();
    }
    return {};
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
    bool        ctx_explicit = false;
    std::string model_name;
    std::string models_dir;
    bool        models_dir_explicit = false;
    std::string preferred_backend;
    std::string record_jsonl_path;
    int         cache_ttl   = llmoo::ServerModelPool::kDefaultIdleTtlSeconds; // 900s = 15 min
    bool        pin_initial = false;
    bool        use_mtp     = false;
    bool        apply_use   = false;
    bool        no_registry = false;
    int         n_drafts    = 0;
    std::string kv_cache_dir = ""; // OFF by default!
    int         default_max_prompt_tokens = llmoo::PromptLimitController::kDefaultMaxPromptTokens; // 4096
    std::vector<std::pair<std::string, int>> model_prompt_overrides;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "-m") == 0 ||
             std::strcmp(argv[i], "--artifact") == 0) && i + 1 < argc) {
            model_paths.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) {
            oom_path = argv[++i];
        } else if (std::strcmp(argv[i], "--apply-use") == 0) {
            apply_use = true;
        } else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            preferred_backend = argv[++i];
        } else if (std::strcmp(argv[i], "--record") == 0 && i + 1 < argc) {
            record_jsonl_path = argv[++i];
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if ((std::strcmp(argv[i], "--port") == 0 || std::strcmp(argv[i], "-p") == 0) && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--ctx") == 0 || std::strcmp(argv[i], "-c") == 0) && i + 1 < argc) {
            max_ctx      = std::atoi(argv[++i]);
            ctx_explicit = true;
        } else if (std::strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            model_name = argv[++i];
        } else if (std::strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc) {
            models_dir          = argv[++i];
            models_dir_explicit = true;
        } else if (std::strcmp(argv[i], "--max-prompt-tokens") == 0 && i + 1 < argc) {
            default_max_prompt_tokens = std::max(64, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--model-prompt-len") == 0 && i + 1 < argc) {
            const std::string spec = argv[++i];
            const size_t eq = spec.find('=');
            if (eq != std::string::npos && eq > 0 && eq + 1 < spec.size()) {
                const std::string mid = spec.substr(0, eq);
                const int lim         = std::max(64, std::atoi(spec.substr(eq + 1).c_str()));
                model_prompt_overrides.emplace_back(mid, lim);
            } else {
                std::fprintf(stderr, "[llmoo_server] Invalid --model-prompt-len '%s' (expected <model_id>=<N>)\n",
                             spec.c_str());
                return 1;
            }
        } else if (std::strcmp(argv[i], "--cache-ttl") == 0 && i + 1 < argc) {
            cache_ttl = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--pin") == 0) {
            pin_initial = true;
        } else if (std::strcmp(argv[i], "--mtp") == 0) {
            use_mtp = true;
        } else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) {
            n_drafts = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--enable-kv-cache") == 0) {
            if (kv_cache_dir.empty()) kv_cache_dir = "/tmp/llmoo_kv_cache";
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

    if (!models_dir_explicit) {
        models_dir = resolve_default_models_dir();
    }

#ifndef _WIN32
    if (!preferred_backend.empty()) {
        ::setenv("LLMOO_BACKEND", preferred_backend.c_str(), 1);
    }
#endif

    llmoo::RequestTraceRecorder trace_recorder;
    if (!record_jsonl_path.empty()) {
        if (!trace_recorder.configure(record_jsonl_path, /*enabled=*/true, /*truncate=*/false)) {
            std::fprintf(stderr, "[llmoo_server] Failed to initialize --record trace file '%s'\n",
                         record_jsonl_path.c_str());
            return 1;
        }
    }

    llmoo::KvCacheController kv_controller;
    if (!kv_cache_dir.empty()) {
        kv_controller.configure(kv_cache_dir, /*enabled=*/true);
    }
    llmoo::PromptLimitController prompt_limits(default_max_prompt_tokens);
    for (const auto& [mid, lim] : model_prompt_overrides) {
        prompt_limits.set_model_limit(mid, lim);
    }

    llmoo::ServerModelPool pool(cache_ttl, /*start_sweeper=*/true);
    pool.apply_kv_cache_dir(kv_controller.cache_dir());
    llmoo::DedicatedVideoServerConfig dedicated_video_cfg;

    for (size_t idx = 0; idx < model_paths.size(); ++idx) {
        std::string resolved_model_path = model_paths[idx];
        int         resolved_max_ctx    = max_ctx;
        std::string resolved_model_id   = (idx == 0) ? model_name : std::string();

        // Detect LTX-2.5 / MiniMax-H3 dedicated video bundles (avoid loading 42-66 GB DiT into LLM pool)
        {
            llmoo::DedicatedVideoServerConfig dv_try;
            if (llmoo::detect_dedicated_video_bundle(resolved_model_path, dv_try, nullptr)) {
                if (!resolved_model_id.empty()) dv_try.model_id = resolved_model_id;
                dv_try.preferred_backend = preferred_backend;
                std::printf("[llmoo_server] Detected dedicated video model '%s' (engine=%s)\n"
                            "  DiT  : %s\n"
                            "  TE   : %s\n"
                            "  VVAE : %s\n"
                            "  AVAE : %s\n"
                            "  UP   : %s\n"
                            "  LoRA : %s\n",
                            dv_try.model_id.c_str(), dv_try.engine.c_str(),
                            dv_try.dit_path.c_str(),
                            dv_try.text_encoder_path.empty() ? "(none)" : dv_try.text_encoder_path.c_str(),
                            dv_try.video_vae_path.empty() ? "(none)" : dv_try.video_vae_path.c_str(),
                            dv_try.audio_vae_path.empty() ? "(none)" : dv_try.audio_vae_path.c_str(),
                            dv_try.upsampler_path.empty() ? "(none)" : dv_try.upsampler_path.c_str(),
                            dv_try.lora_path.empty() ? "(none)" : dv_try.lora_path.c_str());
                dedicated_video_cfg = std::move(dv_try);
                continue;
            }
        }

        // Support precompiled .llmooc artifacts directly on `llmoo server -m <artifact.llmooc>`
        if (ends_with(resolved_model_path, ".llmooc") || llmoo::is_aot_artifact_file(resolved_model_path)) {
            llmoo::AotArtifact art;
            std::string aerr;
            if (!llmoo::load_aot_artifact(resolved_model_path, art, &aerr)) {
                std::fprintf(stderr, "[llmoo_server] Failed to load .llmooc artifact '%s': %s\n",
                             resolved_model_path.c_str(), aerr.c_str());
                return 1;
            }
            if (!ctx_explicit && art.options.max_ctx > 0) {
                resolved_max_ctx = art.options.max_ctx;
            }
#ifndef _WIN32
            if (preferred_backend.empty() && !art.options.preferred_backend.empty()) {
                ::setenv("LLMOO_BACKEND", art.options.preferred_backend.c_str(), 1);
            }
#endif
            if (resolved_model_id.empty()) {
                resolved_model_id = std::filesystem::path(resolved_model_path).stem().string();
            }
            std::string bound_model = art.manifest.model_path_hint;
            if (!bound_model.empty() && !std::filesystem::exists(bound_model)) {
                auto rel = std::filesystem::path(resolved_model_path).parent_path() / bound_model;
                if (std::filesystem::exists(rel)) bound_model = rel.string();
            }
            if (bound_model.empty()) {
                std::fprintf(stderr, "[llmoo_server] Compiled artifact '%s' has no bound model path hint\n",
                             resolved_model_path.c_str());
                return 1;
            }
            std::printf("[llmoo_server] Artifact '%s' (role=%s, mode=%s, opt=%s, theo_prefill=%.1f tok/s, theo_decode=%.1f tok/s) -> model '%s'\n",
                        resolved_model_path.c_str(),
                        llmoo::artifact_role_name(art.role),
                        llmoo::compile_mode_name(art.compile_mode),
                        llmoo::opt_mode_name(art.opt_mode),
                        art.theoretical.theo_prefill_tps,
                        art.theoretical.theo_decode_sustained_tps,
                        bound_model.c_str());
            resolved_model_path = bound_model;
        }

        const std::string lim_key = !resolved_model_id.empty()
                                        ? resolved_model_id
                                        : std::filesystem::path(resolved_model_path).filename().string();
        const int min_prompt_ctx = prompt_limits.resolve_for_model(lim_key);
        if (!ctx_explicit && resolved_max_ctx < min_prompt_ctx) {
            resolved_max_ctx = min_prompt_ctx;
        }

        llmoo::ModelLoadRequest req;
        req.model_path   = resolved_model_path;
        req.oom_path     = (idx == 0) ? oom_path : std::string();
        req.model_id     = resolved_model_id;
        req.max_ctx      = resolved_max_ctx;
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
                    req.model_path.c_str(), resolved_max_ctx, use_mtp ? "ON" : "OFF",
                    cache_ttl, pin_initial ? "true" : "false");
        if (!pool.load_model(req, loaded_id, reused, &err)) {
            std::fprintf(stderr, "[llmoo_server] Failed to load model '%s': %s\n",
                         req.model_path.c_str(), err.c_str());
            return 1;
        }
    }

    httplib::Server svr;
    svr.set_read_timeout(1200, 0);
    svr.set_write_timeout(1200, 0);
    svr.set_idle_interval(0, 100000);
    llmoo::ServerPortalOptions portal_opts;
    portal_opts.models_dir      = models_dir;
    portal_opts.kv_cache        = &kv_controller;
    portal_opts.prompt_limits   = &prompt_limits;
    portal_opts.dedicated_video = dedicated_video_cfg;
    bool        dv_ok  = true;
    std::string dv_err;
    portal_opts.dedicated_video_ok  = &dv_ok;
    portal_opts.dedicated_video_err = &dv_err;
    llmoo::register_server_pool_routes(svr, pool, &trace_recorder, &portal_opts);
    if (dedicated_video_cfg.enabled() && !dv_ok) {
        std::fprintf(stderr, "[llmoo_server] Failed to initialize dedicated video engine '%s': %s\n",
                     dedicated_video_cfg.engine.c_str(), dv_err.c_str());
        return 1;
    }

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
    std::printf("[llmoo_server] KV Cache : %s%s\n",
                kv_controller.is_enabled() ? "ON -> " : "OFF (default)",
                kv_controller.is_enabled() ? kv_controller.cache_dir().c_str() : "");
    std::printf("[llmoo_server] PromptLim: %d tokens default (%zu per-model override(s))\n",
                prompt_limits.default_limit(), model_prompt_overrides.size());
    std::printf("[llmoo_server] ModelsDir: %s\n", models_dir.empty() ? "(none)" : models_dir.c_str());
    std::printf("[llmoo_server] Loaded   : %d model(s)\n", health.loaded_models);
    if (dedicated_video_cfg.enabled()) {
        std::printf("[llmoo_server] VideoEng : %s (model_id=%s, /v1/videos/generations, /api/v1/video/state)\n",
                    dedicated_video_cfg.engine.c_str(), dedicated_video_cfg.model_id.c_str());
    }
    if (trace_recorder.is_enabled()) {
        std::printf("[llmoo_server] Recording: ON -> %s\n", trace_recorder.output_path().c_str());
    }
    std::printf("[llmoo_server] Portal   : %s/ (and %s/chat)\n", server_url.c_str(), server_url.c_str());
    std::printf("[llmoo_server] Admin    : %s/admin\n", server_url.c_str());
    std::printf("[llmoo_server] OpenAI   : %s/v1/{models,responses,chat/completions,completions,embeddings,audio/*,images/generations,videos/generations}\n",
                server_url.c_str());
    std::printf("[llmoo_server] Pool API : %s/api/v1/{health,catalog,models,models/*,sessions/*,kv_cache/*,prompt_limits,media/*,arch_presets,record/*}\n",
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
