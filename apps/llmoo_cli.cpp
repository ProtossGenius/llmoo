#include "llmoo/llmoo.hpp"
#include "llmoo/core/json.hpp"
#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/server/chat_template.hpp"
#include "llmoo/server/remote_client.hpp"
#include "httplib.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

constexpr const char* kLlmooVersion = "0.1.0";

const char* compile_backend_name() {
#if defined(LLMOO_BACKEND_MLX)
    return "MLX";
#elif defined(LLMOO_BACKEND_CUDA)
    return "CUDA";
#elif defined(LLMOO_BACKEND_ROCM)
    return "ROCM";
#elif defined(LLMOO_BACKEND_TPU)
    return "TPU";
#elif defined(LLMOO_BACKEND_WGPU)
    return "WGPU";
#elif defined(LLMOO_BACKEND_CPU)
    return "CPU";
#else
    return "UNKNOWN";
#endif
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

std::string expand_tilde(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() == 1 || p[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home && home[0] != '\0') return std::string(home) + p.substr(1);
    }
    return p;
}

std::vector<std::string> get_arch_dirs() {
#ifdef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    return llmoo::oom::get_llmoo_arch_dirs();
#else
    std::vector<std::string> dirs;
    const char* env = std::getenv("LLMOO_ARCH");
    if (!env || env[0] == '\0') return dirs;
    std::string raw(env);
    size_t start = 0;
    while (start <= raw.size()) {
        size_t pos = raw.find(':', start);
        std::string item = (pos == std::string::npos) ? raw.substr(start) : raw.substr(start, pos - start);
        if (!item.empty()) dirs.push_back(expand_tilde(item));
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return dirs;
#endif
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

#ifndef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
std::string strip_hash_comments_for_parse(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false, in_blk = false, in_sl = false;
    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];
        char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_sl) {
            out.push_back(c);
            if (c == '\n') in_sl = false;
            continue;
        }
        if (in_blk) {
            out.push_back(c);
            if (c == '*' && next == '/') { out.push_back('/'); ++i; in_blk = false; }
            continue;
        }
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) out.push_back(src[++i]);
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; out.push_back(c); }
        else if (c == '/' && next == '/') { in_sl = true; out.push_back(c); out.push_back(next); ++i; }
        else if (c == '/' && next == '*') { in_blk = true; out.push_back(c); out.push_back(next); ++i; }
        else if (c == '#') {
            while (i < src.size() && src[i] != '\n') { out.push_back(' '); ++i; }
            if (i < src.size() && src[i] == '\n') out.push_back('\n');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string extract_raw_use_path_fallback(const std::string& src) {
    const std::string cleaned = strip_hash_comments_for_parse(src);
    bool in_str = false, in_blk = false, in_sl = false;
    for (size_t i = 0; i < cleaned.size(); ++i) {
        char c = cleaned[i];
        char next = (i + 1 < cleaned.size()) ? cleaned[i + 1] : '\0';
        if (in_sl) { if (c == '\n') in_sl = false; continue; }
        if (in_blk) { if (c == '*' && next == '/') { ++i; in_blk = false; } continue; }
        if (in_str) {
            if (c == '\\' && i + 1 < cleaned.size()) ++i;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '/' && next == '/') { in_sl = true; ++i; continue; }
        if (c == '/' && next == '*') { in_blk = true; ++i; continue; }
        if (c == '@' && cleaned.compare(i, 4, "@use") == 0) {
            size_t p = i + 4;
            while (p < cleaned.size() && (cleaned[p] == ' ' || cleaned[p] == '\t' || cleaned[p] == '\r' || cleaned[p] == '\n')) ++p;
            if (p >= cleaned.size() || cleaned[p] != '(') continue;
            ++p;
            while (p < cleaned.size() && (cleaned[p] == ' ' || cleaned[p] == '\t' || cleaned[p] == '\r' || cleaned[p] == '\n')) ++p;
            if (p >= cleaned.size() || cleaned[p] != '"') continue;
            ++p;
            std::string path;
            while (p < cleaned.size() && cleaned[p] != '"') {
                if (cleaned[p] == '\\' && p + 1 < cleaned.size()) {
                    ++p;
                }
                path.push_back(cleaned[p++]);
            }
            if (!path.empty()) return path;
        }
    }
    return {};
}
#endif

std::string resolve_oom_script_path(const std::string& input) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string exp = expand_tilde(input);
    if (fs::exists(exp, ec)) return exp;

    for (const auto& dir : get_arch_dirs()) {
        fs::path cand = fs::path(dir) / exp;
        if (fs::exists(cand, ec)) return cand.string();
    }
    fs::path local_arch = fs::path("arch") / exp;
    if (fs::exists(local_arch, ec)) return local_arch.string();
    return exp;
}

std::string resolve_use_model_from_oom(const std::string& oom_file_path, const std::string& oom_source) {
#ifdef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    std::string resolved = llmoo::oom::resolve_oom_script_use_model_path(oom_file_path, oom_source);
    if (!resolved.empty()) return resolved;
#endif
    namespace fs = std::filesystem;
    std::string raw_use;
#ifndef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    raw_use = extract_raw_use_path_fallback(oom_source);
#else
    (void)oom_source;
#endif
    if (raw_use.empty()) return {};

    const std::string expanded = expand_tilde(raw_use);
    std::error_code ec;
    auto try_cand = [&](const fs::path& p) -> std::string {
        if (!p.empty() && fs::exists(p, ec)) {
            return llmoo::canonicalize_model_path(p.string());
        }
        return {};
    };

    if (auto r = try_cand(expanded); !r.empty()) return r;

    // Strip leading "models/" convenience alias (e.g. "models/llama2c/stories260K.bin" -> "llama2c/stories260K.bin")
    std::string stripped = expanded;
    if (stripped.rfind("models/", 0) == 0) stripped = stripped.substr(7);
    const std::string base_name = fs::path(expanded).filename().string();

    fs::path script_dir = fs::path(oom_file_path).parent_path();
    if (!script_dir.empty()) {
        if (auto r = try_cand(script_dir / expanded); !r.empty()) return r;
        if (auto r = try_cand(script_dir / stripped); !r.empty()) return r;
        if (auto r = try_cand(script_dir / ".." / expanded); !r.empty()) return r;
        if (auto r = try_cand(script_dir / ".." / "web" / "assets" / stripped); !r.empty()) return r;
        if (auto r = try_cand(script_dir / ".." / "web" / "assets" / expanded); !r.empty()) return r;
    }

    if (auto r = try_cand(fs::current_path(ec) / expanded); !r.empty()) return r;

    if (const char* env_models = std::getenv("LLMOO_MODELS"); env_models && env_models[0] != '\0') {
        fs::path mdir(expand_tilde(env_models));
        if (auto r = try_cand(mdir / expanded); !r.empty()) return r;
        if (auto r = try_cand(mdir / stripped); !r.empty()) return r;
        if (auto r = try_cand(mdir / base_name); !r.empty()) return r;
    }

    {
        fs::path home_models = fs::path(llmoo::default_llmoo_home()) / "models";
        if (auto r = try_cand(home_models / expanded); !r.empty()) return r;
        if (auto r = try_cand(home_models / stripped); !r.empty()) return r;
        if (auto r = try_cand(home_models / base_name); !r.empty()) return r;
    }

    {
        fs::path web_assets = fs::path("web") / "assets";
        if (auto r = try_cand(web_assets / expanded); !r.empty()) return r;
        if (auto r = try_cand(web_assets / stripped); !r.empty()) return r;
    }

    return {};
}

bool apply_oom_use_on_disk(const std::string& oom_path) {
    namespace fs = std::filesystem;
    if (oom_path.empty()) return true;
    const std::string src = read_file_text(oom_path);
    if (src.empty()) {
        std::fprintf(stderr, "[llmoo] --apply-use: failed to open %s\n", oom_path.c_str());
        return false;
    }
    // Preserve leading #! shebang on Wave-1 standalone builds where lexer doesn't lex # yet
    std::string shebang_prefix;
    std::string body = src;
#ifndef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    if (body.rfind("#!", 0) == 0) {
        size_t nl = body.find('\n');
        if (nl != std::string::npos) {
            shebang_prefix = body.substr(0, nl + 1);
            body           = body.substr(nl + 1);
        }
    }
#endif
    const std::string base_dir = fs::path(oom_path).parent_path().string();
    auto sync = llmoo::oom::sync_oom_use_directive(body, /*apply_conflict=*/true, base_dir);
    if (!sync.ok) {
        std::fprintf(stderr, "[llmoo] --apply-use failed on %s: %s\n", oom_path.c_str(), sync.error_message.c_str());
        return false;
    }
    if (sync.changed) {
        const std::string final_src = shebang_prefix + sync.new_source;
        std::ofstream ofs(oom_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open() || !ofs.write(final_src.data(), static_cast<std::streamsize>(final_src.size()))) {
            std::fprintf(stderr, "[llmoo] --apply-use: failed writing %s\n", oom_path.c_str());
            return false;
        }
        std::fprintf(stderr, "[llmoo] Applied latest @use(\"%s\") to %s\n", sync.use_path.c_str(), oom_path.c_str());
    }
    return true;
}

std::string format_bytes(size_t b) {
    char buf[64];
    if (b >= (1ULL << 30)) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
    } else if (b >= (1ULL << 20)) {
        std::snprintf(buf, sizeof(buf), "%.2f MiB", static_cast<double>(b) / (1024.0 * 1024.0));
    } else if (b >= (1ULL << 10)) {
        std::snprintf(buf, sizeof(buf), "%.1f KiB", static_cast<double>(b) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%zu B", b);
    }
    return std::string(buf);
}

std::string format_mmss(int sec) {
    if (sec < 0) return "-";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d", sec / 60, sec % 60);
    return std::string(buf);
}

bool is_stdin_piped() {
#ifndef _WIN32
    return ::isatty(STDIN_FILENO) == 0;
#else
    return false;
#endif
}

std::string read_all_stdin() {
    std::ostringstream oss;
    oss << std::cin.rdbuf();
    return oss.str();
}

std::string trim_trailing_newlines(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

int exec_sibling_tool(const char* argv0, const char* tool_name, int argc, char* argv[], int start_idx) {
#ifndef _WIN32
    namespace fs = std::filesystem;
    std::vector<std::string> owned_args;
    std::string target = tool_name;
    if (argv0 && argv0[0] != '\0') {
        std::error_code ec;
        fs::path self_dir = fs::path(argv0).parent_path();
        if (!self_dir.empty()) {
            fs::path sibling = self_dir / tool_name;
            if (fs::exists(sibling, ec)) {
                target = sibling.string();
            }
        }
    }
    owned_args.push_back(target);
    for (int i = start_idx; i < argc; ++i) {
        owned_args.emplace_back(argv[i]);
    }
    std::vector<char*> cargs;
    cargs.reserve(owned_args.size() + 1);
    for (auto& a : owned_args) cargs.push_back(a.data());
    cargs.push_back(nullptr);

    if (target.find('/') != std::string::npos) {
        ::execv(target.c_str(), cargs.data());
    }
    ::execvp(tool_name, cargs.data());
    std::fprintf(stderr, "[llmoo] Failed to execute '%s': not found next to llmoo or on PATH\n", tool_name);
    return 127;
#else
    (void)argv0; (void)tool_name; (void)argc; (void)argv; (void)start_idx;
    return 1;
#endif
}

void print_help(const char* prog) {
    std::printf(
        "llmoo %s (backend: %s) — Unified CLI for .oom scripts, inference, training & server pool\n"
        "\n"
        "USAGE:\n"
        "  %s [options] <script.oom | model_path> [prompt...]\n"
        "  <script.oom> [options] [prompt...]          # Direct executable shebang (#!llmoo / #!/usr/bin/env llmoo)\n"
        "  %s <command> [command-options]\n"
        "\n"
        "DIRECT .OOM & STDIN EXAMPLES:\n"
        "  qwen4.oom \"为什么天空是蓝色的\"                 # Auto-loads model from @use(\"...\") in qwen4.oom\n"
        "  qwen4.oom -m /path/to/model.gguf \"Hello\"     # Override @use model checkpoint with -m\n"
        "  qwen4.oom < prompt.txt                       # Read prompt from stdin redirection\n"
        "  echo \"为什么天空是蓝色的\" | qwen4.oom          # Pipe prompt from stdin\n"
        "  cat foo.cpp | qwen4.oom \"解释这段代码\"        # Combine positional instruction + piped stdin\n"
        "  llmoo arch/llama2c.oom --raw -n 48 \"Once upon a time\"\n"
        "\n"
        "COMMANDS:\n"
        "  run [opts] <script.oom|model> [prompt...]    Run inference (default when no subcommand is given)\n"
        "  server [llmoo_server options...]             Start multi-model daemon + OpenAI API + HTML dashboard\n"
        "  status | ps [--server URL] [--json]          Show running llmoo_server models, VRAM & TTL countdown\n"
        "  load <model> [--oom FILE] [--pin] [--ctx N]  Preload a model into running llmoo_server\n"
        "  unload <model_id | --all-idle>               Unload a model (or all idle models) from llmoo_server\n"
        "  train <script.oom> [options]                 Run fn train(...) from a .oom script\n"
        "  bench [bench_llmoo options...]               Run Roofline Prefill/Decode benchmark (delegates to bench_llmoo)\n"
        "  inspect <script.oom | model_path>            Inspect .oom @arch/@use/IR or header-only model metadata\n"
        "  version                                      Print version and active compute backend\n"
        "  help                                         Show this help message\n"
        "\n"
        "RUN OPTIONS:\n"
        "  -m, --model <path>        Model checkpoint (GGUF / Safetensors dir / Llama2C .bin / .llmoo)\n"
        "                            Overrides @use(\"...\") when running a .oom script\n"
        "  --oom <path.oom>          External .oom architecture script\n"
        "  -p, --prompt <text>       Prompt text (alternative to positional args)\n"
        "  -f, --file <path>         Read prompt text from file\n"
        "  -n, --max-tokens <N>      Maximum new tokens to generate (default: 512)\n"
        "  --temp <float>            Sampling temperature (default: 0.0 greedy)\n"
        "  --top-p <float>           Nucleus sampling top-p (default: 1.0)\n"
        "  --seed <N>                RNG seed for sampling (default: 0 = random)\n"
        "  --system <text>           System prompt (enables chat template)\n"
        "  --raw                     Send prompt verbatim without chat template\n"
        "  --stream                  Stream generated tokens live to stdout (default)\n"
        "  --no-stream               Buffer output and print once complete\n"
        "  -c, --ctx <tokens>        Max context length (default: 4096)\n"
        "  --apply-use               Resolve @use E056 conflict by syncing latest model header to fn arch\n"
        "  --local                   Bypass llmoo_server auto-proxy and load weights locally\n"
        "  --server <url>            Explicit llmoo_server URL (e.g. http://127.0.0.1:8080)\n"
        "  --mtp                     Enable MTP speculative decoding (Qwen4 MLX)\n"
        "  --drafts <K>              MTP draft count (0=auto[1..3], 1..8=fixed)\n"
        "  --xray                    Compile 6-Pass IR X-Ray report + Roofline summary and exit\n"
        "  -v, --verbose             Print backend, server-reuse status, and tok/s timings to stderr\n"
        "  -h, --help                Show this help message\n"
        "  --version                 Show version info\n"
        "\n"
        "ENVIRONMENT VARIABLES:\n"
        "  LLMOO_ARCH                Colon-separated directories searched for .oom scripts & imports\n"
        "  LLMOO_MODELS              Default model search directory for @use(\"...\") resolution\n"
        "  LLMOO_HOME                Daemon state directory (default: ~/.llmoo; server.json lives here)\n"
        "  LLMOO_SERVER_URL          Explicit running llmoo_server URL for zero-cost cross-process reuse\n"
        "  LLMOO_NO_SERVER_PROXY=1   Disable automatic llmoo_server proxy and always load locally\n"
        "\n"
        "NOTE:\n"
        "  Use 'bench_llmoo --help' (or 'llmoo bench --help') for Roofline Prefill/Decode benchmarks.\n",
        kLlmooVersion, compile_backend_name(), prog, prog);
}

int cmd_status(int argc, char* argv[], int start_idx) {
    std::string server_url;
    bool as_json = false;
    for (int i = start_idx; i < argc; ++i) {
        if (std::strcmp(argv[i], "--server") == 0 && i + 1 < argc) server_url = argv[++i];
        else if (std::strcmp(argv[i], "--json") == 0) as_json = true;
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: llmoo status [--server <url>] [--json]\n");
            return 0;
        }
    }
    const std::string url = llmoo::discover_running_server_url(server_url);
    if (url.empty()) {
        std::fprintf(stderr, "[llmoo] No running llmoo_server found (checked --server, $LLMOO_SERVER_URL, and %s).\n",
                     llmoo::server_registry_path().c_str());
        std::fprintf(stderr, "Start one with: llmoo server\n");
        return 1;
    }

    std::string host;
    int port = 0;
    if (!llmoo::parse_http_url(url, host, port)) {
        std::fprintf(stderr, "[llmoo] Invalid server URL: %s\n", url.c_str());
        return 1;
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(10, 0);
    auto hres = cli.Get("/api/v1/health");
    auto mres = cli.Get("/api/v1/models");
    if (!hres || hres->status != 200 || !mres || mres->status != 200) {
        std::fprintf(stderr, "[llmoo] Failed to query llmoo_server at %s\n", url.c_str());
        return 1;
    }

    if (as_json) {
        std::printf("{\"health\":%s,\"models\":%s}\n", hres->body.c_str(), mres->body.c_str());
        return 0;
    }

    auto hj = llmoo::JsonValue::parse(hres->body);
    auto mj = llmoo::JsonValue::parse(mres->body);

    std::printf("llmoo_server @ %s\n", url.c_str());
    std::printf("  Backend : %s | PID: %lld | Uptime: %llds | Default TTL: %llds\n",
                hj["backend"].as_string().c_str(),
                static_cast<long long>(hj["pid"].as_int(0)),
                static_cast<long long>(hj["uptime_sec"].as_int(0)),
                static_cast<long long>(hj["default_ttl_seconds"].as_int(900)));
    std::printf("  Summary : %lld loaded (%lld active, %lld idle cached, %lld pinned) | Resident VRAM: %s\n\n",
                static_cast<long long>(hj["loaded_models"].as_int(0)),
                static_cast<long long>(hj["active_models"].as_int(0)),
                static_cast<long long>(hj["idle_models"].as_int(0)),
                static_cast<long long>(hj["pinned_models"].as_int(0)),
                format_bytes(static_cast<size_t>(hj["total_vram_bytes"].as_int(0))).c_str());

    const auto& models = mj["models"].as_array();
    if (models.empty()) {
        std::printf("  (No models currently loaded)\n");
        return 0;
    }

    std::printf("%-26s %-18s %-12s %-12s %-8s %s\n",
                "MODEL ID", "STATUS", "ARCH", "VRAM", "REQS", "CLIENT PIDS");
    std::printf("%-26s %-18s %-12s %-12s %-8s %s\n",
                "--------------------------", "------------------", "------------", "------------", "--------", "-----------");
    for (const auto& m : models) {
        const std::string status = m["status"].as_string();
        std::string status_str = status;
        if (status == "active") {
            status_str = "Active (" + std::to_string(m["active_leases"].as_int(0)) + ")";
        } else if (status == "idle_cached") {
            status_str = "Idle " + format_mmss(static_cast<int>(m["remaining_ttl_sec"].as_int(0)));
        } else if (status == "pinned") {
            status_str = "Pinned";
        }
        std::string pids;
        for (const auto& p : m["client_pids"].as_array()) {
            if (!pids.empty()) pids += ",";
            pids += std::to_string(p.as_int(0));
        }
        if (pids.empty()) pids = "-";
        std::printf("%-26.26s %-18.18s %-12.12s %-12.12s %-8lld %s\n",
                    m["model_id"].as_string().c_str(),
                    status_str.c_str(),
                    m["arch"].as_string().c_str(),
                    format_bytes(static_cast<size_t>(m["vram_bytes"].as_int(0))).c_str(),
                    static_cast<long long>(m["request_count"].as_int(0)),
                    pids.c_str());
    }
    return 0;
}

int cmd_load(int argc, char* argv[], int start_idx) {
    std::string model_path, oom_path, model_id, server_url;
    int max_ctx = 4096, n_drafts = 0, ttl = 0;
    bool pin = false, use_mtp = false, apply_use = false;

    for (int i = start_idx; i < argc; ++i) {
        if (std::strcmp(argv[i], "--oom") == 0 && i + 1 < argc) oom_path = argv[++i];
        else if (std::strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) model_id = argv[++i];
        else if ((std::strcmp(argv[i], "-c") == 0 || std::strcmp(argv[i], "--ctx") == 0) && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ttl") == 0 && i + 1 < argc) ttl = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--pin") == 0) pin = true;
        else if (std::strcmp(argv[i], "--mtp") == 0) use_mtp = true;
        else if (std::strcmp(argv[i], "--drafts") == 0 && i + 1 < argc) n_drafts = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--apply-use") == 0) apply_use = true;
        else if (std::strcmp(argv[i], "--server") == 0 && i + 1 < argc) server_url = argv[++i];
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: llmoo load <model_path> [--oom <file.oom>] [--model-name <id>] [--ctx N] [--pin] [--ttl S] [--mtp] [--server <url>]\n");
            return 0;
        } else if (model_path.empty() && argv[i][0] != '-') {
            model_path = argv[i];
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo load <model_path> [--oom <file.oom>] [--pin]\n");
        return 1;
    }

    const std::string url = llmoo::discover_running_server_url(server_url);
    std::string host;
    int port = 0;
    if (url.empty() || !llmoo::parse_http_url(url, host, port)) {
        std::fprintf(stderr, "[llmoo] No running llmoo_server found. Start one with: llmoo server\n");
        return 1;
    }

    std::ostringstream os;
    os << "{\"model_path\":" << llmoo::json_quote(llmoo::canonicalize_model_path(model_path))
       << ",\"oom_path\":" << llmoo::json_quote(oom_path.empty() ? std::string() : llmoo::canonicalize_model_path(oom_path))
       << ",\"model_id\":" << llmoo::json_quote(model_id)
       << ",\"max_ctx\":" << max_ctx
       << ",\"pin\":" << (pin ? "true" : "false")
       << ",\"use_mtp\":" << (use_mtp ? "true" : "false")
       << ",\"n_drafts\":" << n_drafts
       << ",\"apply_use\":" << (apply_use ? "true" : "false")
       << ",\"ttl_seconds\":" << ttl << "}";

    httplib::Client cli(host, port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);
    auto res = cli.Post("/api/v1/models/load", os.str(), "application/json");
    if (!res || res->status != 200) {
        std::fprintf(stderr, "[llmoo] Load failed: %s\n", res ? res->body.c_str() : "connection failed");
        return 1;
    }
    auto j = llmoo::JsonValue::parse(res->body);
    std::printf("[llmoo] %s model '%s' on %s (arch=%s, weights=%s, cache=%s, pinned=%s, ttl=%llds)\n",
                j["reused"].as_bool(false) ? "Reused cached" : "Loaded",
                j["model_id"].as_string().c_str(),
                url.c_str(),
                j["arch"].as_string().c_str(),
                format_bytes(static_cast<size_t>(j["weight_bytes"].as_int(0))).c_str(),
                format_bytes(static_cast<size_t>(j["cache_bytes"].as_int(0))).c_str(),
                j["pinned"].as_bool(false) ? "true" : "false",
                static_cast<long long>(j["ttl_seconds"].as_int(900)));
    return 0;
}

int cmd_unload(int argc, char* argv[], int start_idx) {
    std::string model_id, server_url;
    bool all_idle = false;
    bool force    = true;
    for (int i = start_idx; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all-idle") == 0) all_idle = true;
        else if (std::strcmp(argv[i], "--no-force") == 0) force = false;
        else if (std::strcmp(argv[i], "--server") == 0 && i + 1 < argc) server_url = argv[++i];
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: llmoo unload <model_id | --all-idle> [--server <url>]\n");
            return 0;
        } else if (model_id.empty() && argv[i][0] != '-') {
            model_id = argv[i];
        }
    }
    if (!all_idle && model_id.empty()) {
        std::fprintf(stderr, "Usage: llmoo unload <model_id | --all-idle>\n");
        return 1;
    }

    const std::string url = llmoo::discover_running_server_url(server_url);
    std::string host;
    int port = 0;
    if (url.empty() || !llmoo::parse_http_url(url, host, port)) {
        std::fprintf(stderr, "[llmoo] No running llmoo_server found.\n");
        return 1;
    }

    std::ostringstream os;
    if (all_idle) {
        os << "{\"all_idle\":true}";
    } else {
        os << "{\"model_id\":" << llmoo::json_quote(model_id) << ",\"force\":" << (force ? "true" : "false") << "}";
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(30, 0);
    auto res = cli.Post("/api/v1/models/unload", os.str(), "application/json");
    if (!res || res->status != 200) {
        std::fprintf(stderr, "[llmoo] Unload failed: %s\n", res ? res->body.c_str() : "connection failed");
        return 1;
    }
    auto j = llmoo::JsonValue::parse(res->body);
    std::printf("[llmoo] Unloaded %lld model(s)\n", static_cast<long long>(j["unloaded_count"].as_int(0)));
    return 0;
}

int cmd_inspect(int argc, char* argv[], int start_idx) {
    std::string target, override_model;
    bool print_xray = false;
    for (int i = start_idx; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            override_model = argv[++i];
        } else if (std::strcmp(argv[i], "--xray") == 0) {
            print_xray = true;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: llmoo inspect <script.oom | model_path> [-m <model_path>] [--xray]\n");
            return 0;
        } else if (target.empty() && argv[i][0] != '-') {
            target = argv[i];
        }
    }
    if (target.empty()) {
        std::fprintf(stderr, "Usage: llmoo inspect <script.oom | model_path>\n");
        return 1;
    }

    if (ends_with(target, ".oom")) {
        const std::string resolved_oom = resolve_oom_script_path(target);
        const std::string src = read_file_text(resolved_oom);
        if (src.empty()) {
            std::fprintf(stderr, "[llmoo] Failed to open .oom script: %s\n", resolved_oom.c_str());
            return 1;
        }
        std::string parse_src = src;
#ifndef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
        parse_src = strip_hash_comments_for_parse(src);
#endif
        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> diags;
        const bool parsed = llmoo::oom::parse_oom(parse_src, mod, diags);
        std::printf("OOM Script : %s\n", resolved_oom.c_str());
        if (parsed) {
            std::printf("Arch Names : ");
            for (size_t i = 0; i < mod.arch_names.size(); ++i) {
                if (i > 0) std::printf(", ");
                std::printf("%s", mod.arch_names[i].c_str());
            }
            std::printf("\n");
            std::printf("Has fn train: %s\n", llmoo::oom::oom_has_train_fn(parse_src) ? "yes" : "no");
        } else {
            std::fprintf(stderr, "%s\n", llmoo::oom::format_oom_diagnostics_human(parse_src, diags, resolved_oom).c_str());
        }
        const std::string resolved_model = !override_model.empty()
                                               ? llmoo::canonicalize_model_path(override_model)
                                               : resolve_use_model_from_oom(resolved_oom, src);
        std::printf("@use Model : %s\n", resolved_model.empty() ? "(not found on disk; pass -m <model>)" : resolved_model.c_str());

        if (!resolved_model.empty()) {
            llmoo::set_disable_server_proxy(true);
            llmoo::Model m;
            if (m.init_from_oom(resolved_model.c_str(), resolved_oom.c_str(), 512)) {
                std::printf("Compiled IR: %zu ops, %zu exec steps, %zu caches (%.2f MiB cache)\n",
                            m.compiled_ir().ir.ops.size(),
                            m.compiled_ir().exec_plan.size(),
                            m.compiled_ir().caches.size(),
                            static_cast<double>(m.compiled_ir().total_cache_bytes) / (1024.0 * 1024.0));
                if (print_xray) {
                    std::printf("\n%s\n", llmoo::format_compiled_ir_xray_json(m.compiled_ir()).c_str());
                }
            }
        }
        return parsed ? 0 : 1;
    }

    // Fast header-only model metadata inspection (< 5 ms, ~0 MB RAM)
    llmoo::io::ParsedModel meta;
    std::string err;
    const std::string model_p = expand_tilde(target);
    if (!llmoo::io::inspect_model_metadata_file(model_p, meta, &err)) {
        std::fprintf(stderr, "[llmoo] Failed to inspect '%s': %s\n", model_p.c_str(), err.c_str());
        return 1;
    }
    size_t total_bytes = 0;
    for (const auto& kv : meta.weight_shapes) total_bytes += kv.second.byte_size();

    std::printf("Model Path : %s\n", model_p.c_str());
    std::printf("Format     : %s\n", llmoo::io::model_format_name(meta.format));
    std::printf("Arch       : %s\n", meta.cfg.arch.c_str());
    std::printf("Tensors    : %zu (%s)\n", meta.weight_shapes.size(), format_bytes(total_bytes).c_str());
    std::printf("Vocab Size : %zu\n", meta.vocab.tokens.size());
    std::printf("Config     : %s\n", meta.cfg.to_json(2).c_str());
    return 0;
}

int cmd_train(int argc, char* argv[], int start_idx) {
    std::string oom_path, init_model_path, out_ckpt_path, save_fmt;
    int override_epochs = 0, override_bs = 0;
    float override_lr = 0.0f;
    bool apply_use = false;

    for (int i = start_idx; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) init_model_path = argv[++i];
        else if (std::strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) override_epochs = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) override_bs = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--lr") == 0 && i + 1 < argc) override_lr = std::strtof(argv[++i], nullptr);
        else if ((std::strcmp(argv[i], "-o") == 0 || std::strcmp(argv[i], "--output") == 0) && i + 1 < argc) out_ckpt_path = argv[++i];
        else if (std::strcmp(argv[i], "--format") == 0 && i + 1 < argc) save_fmt = argv[++i];
        else if (std::strcmp(argv[i], "--apply-use") == 0) apply_use = true;
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: llmoo train <script.oom> [--model <init_ckpt>] [--epochs N] [--batch-size N] [--lr F] [-o <ckpt>] [--format auto|gguf|safetensors|llama2c|llmoo]\n");
            return 0;
        } else if (oom_path.empty() && argv[i][0] != '-') {
            oom_path = argv[i];
        }
    }
    if (oom_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo train <script.oom> [options]\n");
        return 1;
    }

    llmoo::set_disable_server_proxy(true); // Training runs locally on GPU/CPU
    const std::string resolved_oom = resolve_oom_script_path(oom_path);
    if (apply_use && !apply_oom_use_on_disk(resolved_oom)) return 1;

    std::string src = read_file_text(resolved_oom);
    if (src.empty()) {
        std::fprintf(stderr, "[llmoo train] Failed to open %s\n", resolved_oom.c_str());
        return 1;
    }
    std::string parse_src = src;
#ifndef LLMOO_HAS_SHEBANG_AND_ARCH_ENV
    parse_src = strip_hash_comments_for_parse(src);
#endif

    llmoo::ModelConfig cfg;
    llmoo::oom::OomModule mod;
    std::vector<llmoo::oom::Diagnostic> diags;
    if (!llmoo::oom::parse_oom(parse_src, mod, diags)) {
        std::fprintf(stderr, "%s\n", llmoo::oom::format_oom_diagnostics_human(parse_src, diags, resolved_oom).c_str());
        return 1;
    }
    if (!mod.arch_names.empty()) cfg.arch = mod.arch_names.front();

    llmoo::oom::CompiledTrainSpec tspec;
    std::string err;
    const std::string base_dir = std::filesystem::path(resolved_oom).parent_path().string();
    if (!llmoo::oom::extract_oom_train_spec(parse_src, cfg, tspec, &err, base_dir) || !tspec.present) {
        std::fprintf(stderr, "[llmoo train] No valid fn train(...) in %s: %s\n", resolved_oom.c_str(), err.c_str());
        return 1;
    }
    if (override_epochs > 0) tspec.epochs = override_epochs;
    if (override_bs > 0) tspec.batch_size = override_bs;
    if (override_lr > 0.0f) tspec.lr = override_lr;
    if (!out_ckpt_path.empty()) tspec.checkpoint_path = out_ckpt_path;
    if (!save_fmt.empty()) tspec.checkpoint_format = save_fmt;

    llmoo::Model model;
    if (!init_model_path.empty()) {
        if (!model.init_from_oom(init_model_path.c_str(), resolved_oom.c_str(), 512)) {
            std::fprintf(stderr, "[llmoo train] Failed to load init checkpoint '%s'\n", init_model_path.c_str());
            return 1;
        }
    } else {
        if (!model.init_empty(cfg, static_cast<uint64_t>(tspec.seed), resolved_oom)) {
            std::fprintf(stderr, "[llmoo train] Failed to initialize empty model from '%s'\n", resolved_oom.c_str());
            return 1;
        }
    }

    llmoo::data::LoadedDataset ds;
    auto reader = llmoo::data::make_disk_file_reader(base_dir);
    if (!llmoo::data::DatasetLoaderRegistry::instance().load(tspec, reader, &model.tokenizer(), ds, &err)) {
        std::fprintf(stderr, "[llmoo train] Failed to load dataset (format='%s'): %s\n",
                     tspec.dataset_format.c_str(), err.c_str());
        return 1;
    }

    llmoo::TrainConfig tcfg;
    tcfg.epochs       = tspec.epochs;
    tcfg.batch_size   = tspec.batch_size;
    tcfg.lr           = static_cast<float>(tspec.lr);
    tcfg.weight_decay = static_cast<float>(tspec.weight_decay);
    tcfg.beta1        = static_cast<float>(tspec.beta1);
    tcfg.beta2        = static_cast<float>(tspec.beta2);
    tcfg.optimizer    = (tspec.optimizer_type == "sgd") ? llmoo::OptimizerType::SGD : llmoo::OptimizerType::AdamW;
    tcfg.seed         = static_cast<uint64_t>(tspec.seed);
    tcfg.save_format  = tspec.checkpoint_format;

    std::printf("[llmoo train] Backend=%s arch=%s format=%s epochs=%d batch=%d lr=%.5g\n",
                model.backend_name(), model.config().arch.c_str(), tspec.dataset_format.c_str(),
                tcfg.epochs, tcfg.batch_size, tcfg.lr);

    if (ds.is_token_sequence) {
        const int seq_len = std::max(2, ds.seq_len);
        const int n_seqs  = static_cast<int>(ds.train_y.size()) / seq_len;
        if (n_seqs <= 0) {
            std::fprintf(stderr, "[llmoo train] Empty token dataset\n");
            return 1;
        }
        for (int ep = 1; ep <= tcfg.epochs; ++ep) {
            auto t0 = std::chrono::steady_clock::now();
            double sum_loss = 0.0;
            int sum_corr = 0, sum_tot = 0;
            for (int s = 0; s < n_seqs; ++s) {
                const int off = s * seq_len;
                std::vector<int32_t> x(ds.train_y.begin() + off, ds.train_y.begin() + off + seq_len - 1);
                std::vector<int32_t> y(ds.train_y.begin() + off + 1, ds.train_y.begin() + off + seq_len);
                llmoo::TrainMetrics m;
                if (!model.train_step_tokens(x, y, tcfg, m, static_cast<float>(tspec.grad_clip))) {
                    std::fprintf(stderr, "[llmoo train] train_step_tokens failed on backend %s\n", model.backend_name());
                    return 1;
                }
                sum_loss += m.loss * m.total;
                sum_corr += m.correct;
                sum_tot  += m.total;
            }
            auto t1 = std::chrono::steady_clock::now();
            llmoo::TrainMetrics ep_m;
            ep_m.total    = sum_tot;
            ep_m.correct  = sum_corr;
            ep_m.loss     = sum_tot > 0 ? sum_loss / sum_tot : 0.0;
            ep_m.accuracy = sum_tot > 0 ? static_cast<double>(sum_corr) / sum_tot : 0.0;
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("%s\n", llmoo::data::format_train_log_line(
                                    tspec.log_format, ep, tcfg.epochs, n_seqs, n_seqs, ep_m, nullptr, tcfg.lr, ms)
                                    .c_str());
        }
    } else {
        llmoo::DatasetView train_view{ds.train_x.data(), ds.train_y.data(), ds.train_sample_count(), ds.feature_dim};
        llmoo::DatasetView val_view{ds.val_x.data(), ds.val_y.data(), ds.val_sample_count(), ds.feature_dim};
        const llmoo::DatasetView* val_ptr = (val_view.n_samples > 0) ? &val_view : nullptr;
        if (!model.train(train_view, tcfg, val_ptr,
                         [&](int ep, const llmoo::TrainMetrics& tr, const llmoo::TrainMetrics* va, double ms) {
                             std::printf("%s\n", llmoo::data::format_train_log_line(
                                                     tspec.log_format, ep, tcfg.epochs, 1, 1, tr, va, tcfg.lr, ms)
                                                     .c_str());
                         })) {
            std::fprintf(stderr, "[llmoo train] Training failed\n");
            return 1;
        }
    }

    if (!tspec.checkpoint_path.empty()) {
        const auto fmt = llmoo::io::parse_model_format(tspec.checkpoint_format);
        if (model.save(tspec.checkpoint_path.c_str(), fmt)) {
            std::printf("[llmoo train] Saved checkpoint: %s\n", tspec.checkpoint_path.c_str());
        } else {
            std::fprintf(stderr, "[llmoo train] Failed to save checkpoint: %s\n", tspec.checkpoint_path.c_str());
            return 1;
        }
    }
    return 0;
}

int cmd_run(int argc, char* argv[], int start_idx) {
    std::string model_path;
    std::string oom_path;
    std::string prompt_flag;
    std::string prompt_file;
    std::string system_prompt;
    std::string server_url;
    int         max_tokens = 512;
    int         max_ctx    = 4096;
    float       temp       = 0.0f;
    float       top_p      = 1.0f;
    uint64_t    seed       = 0;
    bool        raw_mode   = false;
    bool        stream     = true;
    bool        apply_use  = false;
    bool        local_only = false;
    bool        use_mtp    = false;
    int         n_drafts   = 0;
    bool        xray_mode  = false;
    bool        verbose    = false;

    std::vector<std::string> positionals;
    bool end_of_flags = false;

    for (int i = start_idx; i < argc; ++i) {
        const char* a = argv[i];
        if (!end_of_flags && std::strcmp(a, "--") == 0) {
            end_of_flags = true;
            continue;
        }
        if (!end_of_flags && a[0] == '-' && a[1] != '\0') {
            if ((std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0) && i + 1 < argc) {
                model_path = argv[++i];
            } else if (std::strcmp(a, "--oom") == 0 && i + 1 < argc) {
                oom_path = argv[++i];
            } else if ((std::strcmp(a, "-p") == 0 || std::strcmp(a, "--prompt") == 0) && i + 1 < argc) {
                prompt_flag = argv[++i];
            } else if ((std::strcmp(a, "-f") == 0 || std::strcmp(a, "--file") == 0) && i + 1 < argc) {
                prompt_file = argv[++i];
            } else if ((std::strcmp(a, "-n") == 0 || std::strcmp(a, "--max-tokens") == 0) && i + 1 < argc) {
                max_tokens = std::max(1, std::atoi(argv[++i]));
            } else if ((std::strcmp(a, "-c") == 0 || std::strcmp(a, "--ctx") == 0) && i + 1 < argc) {
                max_ctx = std::max(32, std::atoi(argv[++i]));
            } else if (std::strcmp(a, "--temp") == 0 && i + 1 < argc) {
                temp = std::strtof(argv[++i], nullptr);
            } else if (std::strcmp(a, "--top-p") == 0 && i + 1 < argc) {
                top_p = std::strtof(argv[++i], nullptr);
            } else if (std::strcmp(a, "--seed") == 0 && i + 1 < argc) {
                seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
            } else if (std::strcmp(a, "--system") == 0 && i + 1 < argc) {
                system_prompt = argv[++i];
            } else if (std::strcmp(a, "--raw") == 0) {
                raw_mode = true;
            } else if (std::strcmp(a, "--stream") == 0) {
                stream = true;
            } else if (std::strcmp(a, "--no-stream") == 0) {
                stream = false;
            } else if (std::strcmp(a, "--apply-use") == 0) {
                apply_use = true;
            } else if (std::strcmp(a, "--local") == 0) {
                local_only = true;
            } else if (std::strcmp(a, "--server") == 0 && i + 1 < argc) {
                server_url = argv[++i];
            } else if (std::strcmp(a, "--mtp") == 0) {
                use_mtp = true;
            } else if (std::strcmp(a, "--drafts") == 0 && i + 1 < argc) {
                n_drafts = std::atoi(argv[++i]);
            } else if (std::strcmp(a, "--xray") == 0) {
                xray_mode = true;
            } else if (std::strcmp(a, "-v") == 0 || std::strcmp(a, "--verbose") == 0) {
                verbose = true;
            } else if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
                print_help(argv[0]);
                return 0;
            } else if (std::strcmp(a, "--version") == 0) {
                std::printf("llmoo %s (backend: %s)\n", kLlmooVersion, compile_backend_name());
                return 0;
            } else {
                std::fprintf(stderr, "[llmoo] Unknown option: %s (run 'llmoo --help')\n", a);
                return 1;
            }
        } else {
            positionals.emplace_back(a);
        }
    }

    // Determine whether positional[0] is a .oom script or model path
    size_t prompt_pos_start = 0;
    if (!positionals.empty()) {
        const std::string& first = positionals[0];
        std::error_code ec;
        if (oom_path.empty() && ends_with(first, ".oom")) {
            oom_path = resolve_oom_script_path(first);
            prompt_pos_start = 1;
        } else if (model_path.empty() && oom_path.empty() &&
                   (std::filesystem::exists(expand_tilde(first), ec) ||
                    ends_with(first, ".gguf") || ends_with(first, ".safetensors") ||
                    ends_with(first, ".bin") || ends_with(first, ".llmoo"))) {
            model_path = expand_tilde(first);
            prompt_pos_start = 1;
        }
    } else if (!oom_path.empty()) {
        oom_path = resolve_oom_script_path(oom_path);
    }

    if (oom_path.empty() && model_path.empty()) {
        print_help(argv[0]);
        return 1;
    }

    if (!oom_path.empty()) {
        if (apply_use && !apply_oom_use_on_disk(oom_path)) return 1;
        if (model_path.empty()) {
            const std::string oom_src = read_file_text(oom_path);
            if (oom_src.empty()) {
                std::fprintf(stderr, "[llmoo] Failed to read .oom script: %s\n", oom_path.c_str());
                return 1;
            }
            model_path = resolve_use_model_from_oom(oom_path, oom_src);
            if (model_path.empty()) {
                std::fprintf(stderr,
                             "[llmoo] Could not resolve a model checkpoint from @use(\"...\") in '%s'.\n"
                             "        Pass one explicitly with: -m /path/to/model\n",
                             oom_path.c_str());
                return 1;
            }
        }
    }

    if (local_only || xray_mode) {
        llmoo::set_disable_server_proxy(true);
    } else if (!server_url.empty()) {
        llmoo::set_server_proxy_url(server_url);
    }

    llmoo::Model model;
    if (use_mtp) model.set_mtp_enabled(true, n_drafts);
    const bool ok = oom_path.empty()
                        ? model.init(model_path.c_str(), max_ctx)
                        : model.init_from_oom(model_path.c_str(), oom_path.c_str(), max_ctx);
    if (!ok) {
        std::fprintf(stderr, "[llmoo] Failed to load model '%s'%s%s\n",
                     model_path.c_str(),
                     oom_path.empty() ? "" : " with ",
                     oom_path.empty() ? "" : oom_path.c_str());
        return 1;
    }

    if (xray_mode) {
        const auto rf = model.compute_roofline(128, 64);
        std::printf("%s\n", llmoo::format_compiled_ir_xray_json(model.compiled_ir()).c_str());
        std::fprintf(stderr,
                     "[llmoo xray] backend=%s arch=%s ops=%zu exec_steps=%zu caches=%zu (%.2f MiB) "
                     "active_bytes/tok=%.2f MiB theo_decode_wall=%.1f tok/s\n",
                     model.backend_name(), model.config().arch.c_str(),
                     model.compiled_ir().ir.ops.size(), model.compiled_ir().exec_plan.size(),
                     model.compiled_ir().caches.size(),
                     static_cast<double>(model.compiled_ir().total_cache_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(rf.active_weight_bytes_per_tok) / (1024.0 * 1024.0),
                     rf.decode_bw_wall_tps);
        return 0;
    }

    if (verbose) {
        std::fprintf(stderr, "[llmoo] backend=%s arch=%s proxy=%s%s\n",
                     model.backend_name(),
                     model.config().arch.c_str(),
                     model.is_remote_proxied() ? "llmoo_server" : "local",
                     model.is_remote_proxied() ? (model.remote_reused() ? " (REUSED 0ms/0VRAM)" : " (fresh load)") : "");
    }

    // Build prompt from positional args, -p/--prompt, -f/--file, and piped/redirected stdin
    std::string instruction;
    if (!prompt_flag.empty()) {
        instruction = prompt_flag;
    }
    for (size_t i = prompt_pos_start; i < positionals.size(); ++i) {
        if (!instruction.empty()) instruction += ' ';
        instruction += positionals[i];
    }

    std::string extra_input;
    if (!prompt_file.empty()) {
        extra_input = read_file_text(expand_tilde(prompt_file));
        if (extra_input.empty()) {
            std::fprintf(stderr, "[llmoo] Warning: prompt file '%s' is empty or unreadable\n", prompt_file.c_str());
        }
    }
    if (is_stdin_piped()) {
        std::string piped = read_all_stdin();
        if (!piped.empty()) {
            if (!extra_input.empty()) extra_input += "\n\n";
            extra_input += piped;
        }
    }

    std::string user_prompt;
    if (!instruction.empty() && !extra_input.empty()) {
        user_prompt = instruction + "\n\n" + trim_trailing_newlines(extra_input);
    } else if (!instruction.empty()) {
        user_prompt = instruction;
    } else if (!extra_input.empty()) {
        user_prompt = trim_trailing_newlines(extra_input);
    }

    const std::string arch = model.config().arch;
    const bool default_raw_arch = (arch == "llama2c") && system_prompt.empty();
    const bool use_raw = raw_mode || default_raw_arch;

    auto run_one_prompt = [&](const std::string& raw_user_text) {
        std::string final_prompt = raw_user_text;
        llmoo::GenerateOptions opts;
        opts.max_new_tokens = max_tokens;
        opts.temperature    = temp;
        opts.top_p          = top_p;
        opts.seed           = seed;

        if (!use_raw) {
            std::vector<llmoo::ChatMessage> msgs;
            if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
            msgs.push_back({"user", raw_user_text});
            final_prompt = llmoo::format_model_chat_prompt(arch, msgs, /*add_generation_prompt=*/true);
            opts.stop_sequences = llmoo::default_chat_stop_sequences(arch);
        }
        for (const auto& flag : model.llm_end_flags()) {
            if (!flag.empty() &&
                std::find(opts.stop_sequences.begin(), opts.stop_sequences.end(), flag) == opts.stop_sequences.end()) {
                opts.stop_sequences.push_back(flag);
            }
        }

        std::string buffered;
        auto stats = model.generate_stream(
            llmoo::String(final_prompt), opts,
            [&](const std::string& delta, int32_t) -> bool {
                if (stream) {
                    std::fwrite(delta.data(), 1, delta.size(), stdout);
                    std::fflush(stdout);
                } else {
                    buffered += delta;
                }
                return true;
            });
        if (!stream) {
            std::fwrite(buffered.data(), 1, buffered.size(), stdout);
        }
        std::fputc('\n', stdout);
        std::fflush(stdout);

        if (verbose) {
            const double dec_tps = (stats.decode_ms > 0.0) ? (stats.completion_tokens * 1000.0 / stats.decode_ms) : 0.0;
            std::fprintf(stderr,
                         "[llmoo] prompt_tok=%d gen_tok=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) finish=%s\n",
                         stats.prompt_tokens, stats.completion_tokens,
                         stats.prefill_ms, stats.decode_ms, dec_tps, stats.finish_reason.c_str());
        }
    };

    if (!user_prompt.empty()) {
        run_one_prompt(user_prompt);
        return 0;
    }

    // Interactive REPL when invoked with no prompt on a TTY
    std::fprintf(stderr, "[llmoo] Interactive mode (%s, arch=%s). Type 'exit' or Ctrl-D to quit.\n",
                 model.backend_name(), arch.c_str());
    std::string line;
    while (true) {
        std::fprintf(stderr, ">>> ");
        std::fflush(stderr);
        if (!std::getline(std::cin, line)) break;
        if (line == "exit" || line == "quit" || line == "/exit" || line == "/quit") break;
        if (line.empty()) continue;
        run_one_prompt(line);
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_help(argv[0]);
        return 0;
    }

    const char* cmd = argv[1];
    if (std::strcmp(cmd, "-h") == 0 || std::strcmp(cmd, "--help") == 0 || std::strcmp(cmd, "help") == 0) {
        print_help(argv[0]);
        return 0;
    }
    if (std::strcmp(cmd, "--version") == 0 || std::strcmp(cmd, "version") == 0) {
        std::printf("llmoo %s (backend: %s)\n", kLlmooVersion, compile_backend_name());
        return 0;
    }
    if (std::strcmp(cmd, "run") == 0) {
        return cmd_run(argc, argv, 2);
    }
    if (std::strcmp(cmd, "server") == 0) {
        return exec_sibling_tool(argv[0], "llmoo_server", argc, argv, 2);
    }
    if (std::strcmp(cmd, "bench") == 0) {
        return exec_sibling_tool(argv[0], "bench_llmoo", argc, argv, 2);
    }
    if (std::strcmp(cmd, "status") == 0 || std::strcmp(cmd, "ps") == 0) {
        return cmd_status(argc, argv, 2);
    }
    if (std::strcmp(cmd, "load") == 0) {
        return cmd_load(argc, argv, 2);
    }
    if (std::strcmp(cmd, "unload") == 0) {
        return cmd_unload(argc, argv, 2);
    }
    if (std::strcmp(cmd, "train") == 0) {
        return cmd_train(argc, argv, 2);
    }
    if (std::strcmp(cmd, "inspect") == 0) {
        return cmd_inspect(argc, argv, 2);
    }

    // Default: direct execution (supports `#!llmoo` / `#!/usr/bin/env llmoo` shebang scripts & model paths)
    return cmd_run(argc, argv, 1);
}
