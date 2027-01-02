#include "llmoo/llmoo.hpp"
#include "llmoo/core/json.hpp"
#include "llmoo/data/dataset_registry.hpp"
#include "llmoo/ir/aot_artifact.hpp"
#include "llmoo/ir/dp_compiler.hpp"
#include "llmoo/ir/hw_prober.hpp"
#include "llmoo/media/outetts_pipeline.hpp"
#include "llmoo/media/video_io.hpp"
#include "llmoo/model/compiled_runner.hpp"
#include "llmoo/model/ltx25_pipeline.hpp"
#include "llmoo/model/minimax_h3_pipeline.hpp"
#include "llmoo/model/oom_pipeline_runner.hpp"
#include "llmoo/model/video_pipeline.hpp"
#include "llmoo/opt/hot_optimizer.hpp"
#include "llmoo/opt/mcp_opt_server.hpp"
#include "llmoo/opt/stress_workload.hpp"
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
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

constexpr const char* kLlmooVersion = "0.1.0";

const char* compile_backend_name() {
#if defined(LLMOO_HAS_BACKEND_PLUGINS)
    return "dynamic-plugins";
#elif defined(LLMOO_BACKEND_MLX)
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

bool parse_bool_str(const std::string& s, bool& out) {
    std::string low = s;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "true" || low == "1" || low == "yes" || low == "on" || low == "y") {
        out = true;
        return true;
    }
    if (low == "false" || low == "0" || low == "no" || low == "off" || low == "n") {
        out = false;
        return true;
    }
    return false;
}

void apply_backend_env(const std::string& preferred_backend) {
#ifndef _WIN32
    if (!preferred_backend.empty()) {
        ::setenv("LLMOO_BACKEND", preferred_backend.c_str(), 1);
    }
#else
    (void)preferred_backend;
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

bool is_stdin_piped(bool has_explicit_prompt = false) {
#ifndef _WIN32
    if (::isatty(STDIN_FILENO) != 0) return false;
    if (!has_explicit_prompt) return true;
    // When a prompt was already supplied via positional args / --prompt / --file,
    // never block waiting on an open non-TTY stdin (e.g. ssh without -n or a parent
    // holding a pipe write-end open). Only read stdin if it is a non-empty regular
    // file redirection (`< file`) or a pipe with unread bytes already buffered.
    struct stat st {};
    if (::fstat(STDIN_FILENO, &st) != 0) return false;
    if (S_ISREG(st.st_mode)) {
        return st.st_size > 0;
    }
    if (S_ISFIFO(st.st_mode)) {
        int avail = 0;
        return (::ioctl(STDIN_FILENO, FIONREAD, &avail) == 0 && avail > 0);
    }
    return false;
#else
    (void)has_explicit_prompt;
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
        "  %s [options] <script.oom | model_path | artifact.llmooc> [prompt...]\n"
        "  <script.oom> [options] [prompt...]          # Direct executable shebang (#!llmoo / #!/usr/bin/env llmoo)\n"
        "  %s <command> [command-options]\n"
        "\n"
        "DIRECT .OOM, .LLMOOC & STDIN EXAMPLES:\n"
        "  qwen4.oom \"为什么天空是蓝色的\"                 # Auto-loads model from @use(\"...\") in qwen4.oom\n"
        "  qwen4.oom -m /path/to/model.gguf \"Hello\"     # Override @use model checkpoint with -m\n"
        "  qwen4.oom < prompt.txt                       # Read prompt from stdin redirection\n"
        "  echo \"为什么天空是蓝色的\" | qwen4.oom          # Pipe prompt from stdin\n"
        "  cat foo.cpp | qwen4.oom \"解释这段代码\"        # Combine positional instruction + piped stdin\n"
        "  llmoo arch/llama2c.oom --raw -n 48 \"Once upon a time\"\n"
        "  llmoo model.llmooc \"Explain attention\"       # Direct zero-compile execution of .llmooc artifact\n"
        "\n"
        "COMMANDS:\n"
        "  run [opts] <script.oom|model|artifact.llmooc> [prompt...]  Run inference (default when no subcommand is given)\n"
        "  compile -m <model> [-o <out.llmooc>] [opts]                AOT compile model (-Opt=cold|hot|ai, single-gpu|gpu-cpu|multi-machine)\n"
        "  info <artifact.llmooc> [--json]                            Display compiled artifact capabilities, Roofline & partition summary\n"
        "  stress -m <model|artifact.llmooc> [opts]                   Run multi-threaded novel or recorded-trace stress test\n"
        "  slave --artifact <slave.llmooc> [-m <model>] --listen <H:P>  Start distributed TCP slave daemon (model optional; streams shard from master)\n"
        "  mcp-opt -m <model> [opts] [--http-port <P>]                Start MCP JSON-RPC 2.0 parametric optimizer (stdio / HTTP; zero code edit)\n"
        "  server [llmoo_server options...]                           Start multi-model daemon + OpenAI API + --record + HTML dashboard\n"
        "  status | ps [--server URL] [--json]                        Show running llmoo_server models, VRAM & TTL countdown\n"
        "  load <model> [--oom FILE] [--pin] [--ctx N]                Preload a model into running llmoo_server\n"
        "  unload <model_id | --all-idle>                             Unload a model (or all idle models) from llmoo_server\n"
        "  train <script.oom> [options]                               Run fn train(...) from a .oom script\n"
        "  video -m <dit> [-p <prompt>] [options] [-o out.mp4]        Text-to-Video & single-frame Text-to-Image (Wan2.1 / LTX-Video + TeaCache + Continuity)\n"
        "  tts -m <outetts.gguf> --vocoder <wavtok.gguf> --text \"...\" Neural Multi-Character TTS (OuteTTS-0.3 + WavTokenizer-75 + Speaker Profiles)\n"
        "  bench [bench_llmoo options...]                             Run Roofline Prefill/Decode benchmark (delegates to bench_llmoo)\n"
        "  inspect <script.oom | model_path>                          Inspect .oom @arch/@use/IR or header-only model metadata\n"
        "  version                                                    Print version and active compute backend\n"
        "  help                                                       Show this help message\n"
        "\n"
        "RUN OPTIONS:\n"
        "  -m, --model <path>        Model checkpoint (GGUF / Safetensors dir / Llama2C .bin / .llmoo / .llmooc)\n"
        "                            Overrides @use(\"...\") when running a .oom script, or overrides weights for .llmooc\n"
        "  --oom <path.oom>          External .oom architecture script\n"
        "  --backend <name>          Select compute backend (mlx|cuda|wgpu|cpu|rocm|tpu|auto)\n"
        "  --slave <host:port>       Override slave TCP endpoint for multi-machine .llmooc (repeatable)\n"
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
        "  --benchmark-json          Run Prefill/Decode micro-benchmark on .llmooc artifact and print JSON\n"
        "  -v, --verbose             Print backend, server-reuse status, and tok/s timings to stderr\n"
        "  -h, --help                Show this help message\n"
        "  --version                 Show version info\n"
        "\n"
        "ENVIRONMENT VARIABLES:\n"
        "  LLMOO_BACKEND             Preferred compute backend plugin (mlx|cuda|wgpu|cpu|rocm|tpu|auto)\n"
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

int cmd_info(int argc, char* argv[], int start_idx) {
    std::string artifact_path;
    bool as_json = false;
    for (int i = start_idx; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--json") == 0) {
            as_json = true;
        } else if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            std::printf("Usage: llmoo info <compiled_artifact.llmooc> [--json]\n");
            return 0;
        } else if (artifact_path.empty() && a[0] != '-') {
            artifact_path = expand_tilde(a);
        } else {
            std::fprintf(stderr, "[llmoo info] Unknown option: %s\n", a);
            return 1;
        }
    }
    if (artifact_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo info <compiled_artifact.llmooc> [--json]\n");
        return 1;
    }

    llmoo::AotArtifact art;
    std::string err;
    if (!llmoo::load_aot_artifact(artifact_path, art, &err)) {
        std::fprintf(stderr, "[llmoo info] Failed to load artifact '%s': %s\n", artifact_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("%s\n", llmoo::format_aot_artifact_info(art, as_json).c_str());
    return 0;
}

int cmd_slave(int argc, char* argv[], int start_idx) {
    std::string artifact_path;
    std::string model_path;
    std::string listen_addr = "127.0.0.1:19101";
    std::string preferred_backend;

    for (int i = start_idx; i < argc; ++i) {
        const char* a = argv[i];
        if ((std::strcmp(a, "--artifact") == 0 || std::strcmp(a, "-a") == 0) && i + 1 < argc) {
            artifact_path = expand_tilde(argv[++i]);
        } else if ((std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0) && i + 1 < argc) {
            model_path = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--listen") == 0 && i + 1 < argc) {
            listen_addr = argv[++i];
        } else if (std::strcmp(a, "--backend") == 0 && i + 1 < argc) {
            preferred_backend = argv[++i];
        } else if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            std::printf(
                "Usage: llmoo slave --artifact <slave.llmooc> [-m <model>] --listen <host:port> [--backend <name>]\n"
                "  -m, --model is optional: when omitted, slave starts awaiting weights streamed over TCP from master.\n");
            return 0;
        } else if (artifact_path.empty() && a[0] != '-') {
            artifact_path = expand_tilde(a);
        } else {
            std::fprintf(stderr, "[llmoo slave] Unknown option: %s\n", a);
            return 1;
        }
    }

    if (artifact_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo slave --artifact <slave.llmooc> [-m <model>] --listen <host:port>\n");
        return 1;
    }

    apply_backend_env(preferred_backend);
    llmoo::set_disable_server_proxy(true);

    std::string host;
    int port = 0;
    if (!llmoo::parse_host_port(listen_addr, host, port) || port <= 0) {
        std::fprintf(stderr, "[llmoo slave] Invalid --listen address '%s' (expected host:port)\n", listen_addr.c_str());
        return 1;
    }

    std::string err;
    std::fprintf(stderr, "[llmoo slave] Starting TCP slave daemon on %s:%d (artifact=%s, model=%s)\n",
                 host.c_str(), port, artifact_path.c_str(),
                 model_path.empty() ? "<awaiting-master-stream>" : model_path.c_str());
    if (!llmoo::run_slave_server(artifact_path, model_path, host, port, preferred_backend, &err)) {
        std::fprintf(stderr, "[llmoo slave] Failed: %s\n", err.c_str());
        return 1;
    }
    return 0;
}

int cmd_stress(int argc, char* argv[], int start_idx) {
    std::string target_path;
    std::string oom_path;
    std::string novel_path;
    std::string replay_jsonl;
    std::string preferred_backend;
    std::string kv_dtype_str = "f16";
    int  concurrency   = 4;
    int  max_ctx       = 4096;
    int  kv_pages      = 256;
    int  page_size     = 16;
    int  max_tokens    = 24;
    int  total_reqs    = 16;
    bool as_json       = false;

    for (int i = start_idx; i < argc; ++i) {
        const char* a = argv[i];
        if ((std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0 || std::strcmp(a, "--artifact") == 0) && i + 1 < argc) {
            target_path = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--oom") == 0 && i + 1 < argc) {
            oom_path = resolve_oom_script_path(argv[++i]);
        } else if (std::strcmp(a, "--novel") == 0 && i + 1 < argc) {
            novel_path = expand_tilde(argv[++i]);
        } else if ((std::strcmp(a, "--replay") == 0 || std::strcmp(a, "--workload") == 0) && i + 1 < argc) {
            replay_jsonl = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--concurrency") == 0 && i + 1 < argc) {
            concurrency = std::max(1, std::atoi(argv[++i]));
        } else if ((std::strcmp(a, "-c") == 0 || std::strcmp(a, "--ctx") == 0) && i + 1 < argc) {
            max_ctx = std::max(64, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--kv-pages") == 0 && i + 1 < argc) {
            kv_pages = std::max(1, std::atoi(argv[++i]));
        } else if ((std::strcmp(a, "--page-size") == 0 || std::strcmp(a, "--kv-page-size") == 0) && i + 1 < argc) {
            page_size = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--kv-dtype") == 0 && i + 1 < argc) {
            kv_dtype_str = argv[++i];
        } else if ((std::strcmp(a, "-n") == 0 || std::strcmp(a, "--max-tokens") == 0) && i + 1 < argc) {
            max_tokens = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--requests") == 0 && i + 1 < argc) {
            total_reqs = std::max(2, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--backend") == 0 && i + 1 < argc) {
            preferred_backend = argv[++i];
        } else if (std::strcmp(a, "--json") == 0) {
            as_json = true;
        } else if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            std::printf(
                "Usage: llmoo stress -m <model_or_artifact.llmooc> [options]\n"
                "Options:\n"
                "  --novel <txt>             Novel text for sample-free unique + overlapping-prefix stress\n"
                "  --replay <trace.jsonl>    Recorded trace JSONL from `llmoo server --record`\n"
                "  --concurrency <C>         Worker thread concurrency (default: 4)\n"
                "  -c, --ctx <N>             Max context length (default: 4096)\n"
                "  --kv-pages <P>            Server KV page budget (default: 256)\n"
                "  --page-size <S>           KV page size in tokens (default: 16)\n"
                "  --kv-dtype f16|q8_0|f32   KV cache dtype (default: f16)\n"
                "  -n, --max-tokens <T>      Max decode tokens per request (default: 24)\n"
                "  --requests <R>            Total requests for novel generator (default: 16)\n"
                "  --backend <name>          Preferred backend (mlx|cuda|wgpu|cpu|rocm|tpu|auto)\n"
                "  --json                    Print metrics as JSON\n");
            return 0;
        } else if (target_path.empty() && a[0] != '-') {
            target_path = expand_tilde(a);
        } else {
            std::fprintf(stderr, "[llmoo stress] Unknown option: %s\n", a);
            return 1;
        }
    }

    if (target_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo stress -m <model_or_artifact> [--novel <txt> | --replay <jsonl>] [--concurrency <C>] [--ctx <N>]\n");
        return 1;
    }

    apply_backend_env(preferred_backend);
    llmoo::set_disable_server_proxy(true);

    llmoo::DType kv_dt = llmoo::DType::F16;
    if (!llmoo::parse_dtype_str(kv_dtype_str, kv_dt)) {
        std::fprintf(stderr, "[llmoo stress] Invalid --kv-dtype '%s'\n", kv_dtype_str.c_str());
        return 1;
    }

    llmoo::opt::StressWorkload wl;
    std::string err;
    if (!replay_jsonl.empty()) {
        if (!llmoo::opt::load_recorded_workload(replay_jsonl, wl, &err)) {
            std::fprintf(stderr, "[llmoo stress] %s\n", err.c_str());
            return 1;
        }
    } else {
        llmoo::opt::NovelStressOptions nopts;
        nopts.total_requests = total_reqs;
        nopts.max_tokens     = max_tokens;
        nopts.max_ctx        = max_ctx;
        nopts.concurrency    = concurrency;
        wl = llmoo::opt::build_novel_stress_workload(novel_path, nopts);
    }

    llmoo::opt::StressRunOptions sopts;
    sopts.concurrency    = concurrency;
    sopts.max_ctx        = max_ctx;
    sopts.kv_pages       = kv_pages;
    sopts.page_size      = page_size;
    sopts.kv_dtype       = kv_dt;
    sopts.max_tokens_cap = max_tokens;

    llmoo::opt::StressRunMetrics metrics;
    if (ends_with(target_path, ".llmooc") || llmoo::is_aot_artifact_file(target_path)) {
        llmoo::CompiledRunnerOptions ropts;
        ropts.preferred_backend = preferred_backend;
        ropts.enable_profiling  = true;
        llmoo::CompiledModelRunner runner;
        if (!runner.init(target_path, "", ropts)) {
            std::fprintf(stderr, "[llmoo stress] Failed to load artifact '%s': %s\n",
                         target_path.c_str(), runner.last_error().c_str());
            return 1;
        }
        metrics = llmoo::opt::run_stress_workload(runner, wl, sopts);
        if (!as_json) {
            auto pre_diag = llmoo::opt::assert_no_dtype_degradation(runner.artifact().prefill_plan, metrics.runner_telemetry);
            auto dec_diag = llmoo::opt::assert_no_dtype_degradation(runner.artifact().decode_plan, metrics.runner_telemetry);
            std::printf("%s", llmoo::opt::format_stress_metrics(metrics, false).c_str());
            std::printf("  Prefill Diag    : %s\n", pre_diag.summary.c_str());
            std::printf("  Decode Diag     : %s\n", dec_diag.summary.c_str());
            return (metrics.succeeded_requests > 0) ? 0 : 1;
        }
    } else {
        llmoo::Model model;
#ifdef LLMOO_HAS_BACKEND_PLUGINS
        if (!preferred_backend.empty()) {
            if (auto b = llmoo::create_backend(preferred_backend)) {
                model.set_backend(std::move(b));
            }
        }
#endif
        const bool ok = oom_path.empty()
                            ? model.init(target_path.c_str(), max_ctx)
                            : model.init_from_oom(target_path.c_str(), oom_path.c_str(), max_ctx);
        if (!ok) {
            std::fprintf(stderr, "[llmoo stress] Failed to load model '%s'\n", target_path.c_str());
            return 1;
        }
        metrics = llmoo::opt::run_stress_workload(model, wl, sopts);
    }

    std::printf("%s\n", llmoo::opt::format_stress_metrics(metrics, as_json).c_str());
    return (metrics.succeeded_requests > 0) ? 0 : 1;
}

int cmd_mcp_opt(int argc, char* argv[], int start_idx) {
    llmoo::opt::McpOptServerConfig cfg;
    cfg.compile_opts.opt_mode = llmoo::OptMode::Ai;
    std::string http_host = "127.0.0.1";
    int         http_port = 0;

    for (int i = start_idx; i < argc; ++i) {
        const char* a = argv[i];
        if ((std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0) && i + 1 < argc) {
            cfg.model_path = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--oom") == 0 && i + 1 < argc) {
            cfg.oom_path = resolve_oom_script_path(argv[++i]);
        } else if ((std::strcmp(a, "-o") == 0 || std::strcmp(a, "--output") == 0) && i + 1 < argc) {
            cfg.output_path = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--mode") == 0 && i + 1 < argc) {
            if (!llmoo::parse_compile_mode(argv[++i], cfg.compile_opts.mode)) {
                std::fprintf(stderr, "[llmoo mcp-opt] Invalid --mode (expected single-gpu|gpu-cpu|multi-machine)\n");
                return 1;
            }
        } else if (std::strcmp(a, "--backend") == 0 && i + 1 < argc) {
            cfg.compile_opts.preferred_backend = argv[++i];
        } else if ((std::strcmp(a, "-c") == 0 || std::strcmp(a, "--ctx") == 0) && i + 1 < argc) {
            cfg.compile_opts.max_ctx = std::max(64, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--kv-dtype") == 0 && i + 1 < argc) {
            if (!llmoo::parse_dtype_str(argv[++i], cfg.compile_opts.kv_dtype)) {
                std::fprintf(stderr, "[llmoo mcp-opt] Invalid --kv-dtype\n");
                return 1;
            }
        } else if (std::strcmp(a, "--threads") == 0 && i + 1 < argc) {
            cfg.compile_opts.cpu_threads = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--concurrency") == 0 && i + 1 < argc) {
            cfg.compile_opts.server_concurrency = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(a, "--vram-budget") == 0 && i + 1 < argc) {
            cfg.compile_opts.vram_budget_bytes =
                static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10)) * 1024ULL * 1024ULL;
        } else if (std::strcmp(a, "--force-split") == 0) {
            cfg.compile_opts.force_split = true;
        } else if (std::strcmp(a, "--workload") == 0 && i + 1 < argc) {
            cfg.workload_jsonl_path = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--novel") == 0 && i + 1 < argc) {
            cfg.novel_path = expand_tilde(argv[++i]);
        } else if (std::strcmp(a, "--http-port") == 0 && i + 1 < argc) {
            http_port = std::atoi(argv[++i]);
        } else if (std::strcmp(a, "--host") == 0 && i + 1 < argc) {
            http_host = argv[++i];
        } else if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            std::printf(
                "Usage: llmoo mcp-opt -m <model> [--mode single-gpu|gpu-cpu|multi-machine] [-o <out.llmooc>] [--http-port <P>]\n"
                "Standard MCP JSON-RPC 2.0 parametric optimization server (STRICTLY ZERO CODE MODIFICATION).\n"
                "Defaults to stdio transport (compatible with local clients and remote `ssh host \".../llmoo mcp-opt ...\"`).\n");
            return 0;
        } else if (cfg.model_path.empty() && a[0] != '-') {
            cfg.model_path = expand_tilde(a);
        } else {
            std::fprintf(stderr, "[llmoo mcp-opt] Unknown option: %s\n", a);
            return 1;
        }
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo mcp-opt -m <model> [--mode ...] [--output <out.llmooc>] [--http-port <P>]\n");
        return 1;
    }
    if (cfg.output_path.empty()) {
        cfg.output_path = std::filesystem::path(cfg.model_path).stem().string() + ".llmooc";
    }
    cfg.compile_opts.output_path = cfg.output_path;

    apply_backend_env(cfg.compile_opts.preferred_backend);
    llmoo::set_disable_server_proxy(true);

    llmoo::opt::McpOptServer server;
    std::string err;
    if (!server.init(cfg, &err)) {
        std::fprintf(stderr, "[llmoo mcp-opt] Initialization failed: %s\n", err.c_str());
        return 1;
    }

    if (http_port > 0) {
        if (!server.serve_http(http_host, http_port, &err)) {
            std::fprintf(stderr, "[llmoo mcp-opt] HTTP server failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    std::fprintf(stderr, "[llmoo mcp-opt] Serving MCP JSON-RPC 2.0 over stdio (6 parametric tools, ZERO code modification)\n");
    std::fflush(stderr);
    return server.serve_stdio(std::cin, std::cout) ? 0 : 1;
}

int cmd_compile(int argc, char* argv[], int start_idx) {
    llmoo::AotCompileOptions opts;
    opts.mode               = llmoo::CompileMode::SingleGpu;
    opts.opt_mode           = llmoo::OptMode::Cold;
    opts.multithread        = true;
    opts.cpu_threads        = 0;
    opts.server_concurrency = 4;
    opts.max_ctx            = 2048;

    std::string model_path;
    std::string oom_path;
    std::string opt_config_arg;
    std::string workload_jsonl;
    std::string novel_path;
    std::string http_host     = "127.0.0.1";
    int         mcp_http_port = 0;
    bool        mcp_stdio     = false;
    bool        auto_ai       = false;
    bool        assume_yes    = false;
    bool        mt_specified  = false;

    for (int i = start_idx; i < argc; ++i) {
        const char* a = argv[i];
        std::string s(a);

        if ((s == "-m" || s == "--model") && i + 1 < argc) {
            model_path = expand_tilde(argv[++i]);
        } else if (s == "--oom" && i + 1 < argc) {
            oom_path = resolve_oom_script_path(argv[++i]);
        } else if ((s == "-o" || s == "--output") && i + 1 < argc) {
            opts.output_path = expand_tilde(argv[++i]);
        } else if (s == "--mode" && i + 1 < argc) {
            if (!llmoo::parse_compile_mode(argv[++i], opts.mode)) {
                std::fprintf(stderr, "[llmoo compile] Invalid --mode (expected single-gpu|gpu-cpu|multi-machine)\n");
                return 1;
            }
        } else if (s.rfind("-Opt=", 0) == 0 || s.rfind("-opt=", 0) == 0 || s.rfind("--opt=", 0) == 0) {
            const auto eq = s.find('=');
            if (!llmoo::parse_opt_mode(s.substr(eq + 1), opts.opt_mode)) {
                std::fprintf(stderr, "[llmoo compile] Invalid optimization mode '%s' (expected cold|hot|ai)\n", a);
                return 1;
            }
        } else if ((s == "--opt" || s == "-Opt") && i + 1 < argc) {
            if (!llmoo::parse_opt_mode(argv[++i], opts.opt_mode)) {
                std::fprintf(stderr, "[llmoo compile] Invalid --opt mode (expected cold|hot|ai)\n");
                return 1;
            }
        } else if (s == "--opt-config" && i + 1 < argc) {
            opt_config_arg = argv[++i];
        } else if (s.rfind("--multithread=", 0) == 0) {
            if (!parse_bool_str(s.substr(14), opts.multithread)) {
                std::fprintf(stderr, "[llmoo compile] Invalid --multithread value: %s\n", a);
                return 1;
            }
            mt_specified = true;
            if (!opts.multithread) {
                opts.cpu_threads        = 1;
                opts.server_concurrency = 1;
            }
        } else if (s == "--multithread") {
            mt_specified = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                bool parsed_mt = true;
                if (parse_bool_str(argv[i + 1], parsed_mt)) {
                    opts.multithread = parsed_mt;
                    ++i;
                } else {
                    opts.multithread = true;
                }
            } else {
                opts.multithread = true;
            }
            if (!opts.multithread) {
                opts.cpu_threads        = 1;
                opts.server_concurrency = 1;
            }
        } else if (s == "--no-multithread") {
            opts.multithread        = false;
            opts.cpu_threads        = 1;
            opts.server_concurrency = 1;
            mt_specified            = true;
        } else if (s == "--threads" && i + 1 < argc) {
            opts.cpu_threads = std::max(1, std::atoi(argv[++i]));
            opts.multithread = (opts.cpu_threads > 1) || (opts.server_concurrency > 1);
            mt_specified     = true;
        } else if (s == "--concurrency" && i + 1 < argc) {
            opts.server_concurrency = std::max(1, std::atoi(argv[++i]));
            if (opts.server_concurrency > 1) opts.multithread = true;
            mt_specified = true;
        } else if ((s == "-c" || s == "--ctx") && i + 1 < argc) {
            opts.max_ctx = std::max(64, std::atoi(argv[++i]));
        } else if (s == "--kv-dtype" && i + 1 < argc) {
            if (!llmoo::parse_dtype_str(argv[++i], opts.kv_dtype)) {
                std::fprintf(stderr, "[llmoo compile] Invalid --kv-dtype (expected f16|q8_0|f32)\n");
                return 1;
            }
        } else if (s == "--kv-page-size" && i + 1 < argc) {
            opts.kv_page_size = std::max(1, std::atoi(argv[++i]));
        } else if (s == "--vram-budget" && i + 1 < argc) {
            opts.vram_budget_bytes =
                static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10)) * 1024ULL * 1024ULL;
        } else if (s == "--force-split") {
            opts.force_split = true;
        } else if (s == "--slave" && i + 1 < argc) {
            opts.slave_targets.emplace_back(argv[++i]);
        } else if (s == "--workload" && i + 1 < argc) {
            workload_jsonl = expand_tilde(argv[++i]);
        } else if (s == "--novel" && i + 1 < argc) {
            novel_path = expand_tilde(argv[++i]);
        } else if (s == "--backend" && i + 1 < argc) {
            opts.preferred_backend = argv[++i];
        } else if (s == "--mcp-stdio") {
            mcp_stdio = true;
        } else if (s == "--mcp-http" && i + 1 < argc) {
            mcp_http_port = std::atoi(argv[++i]);
        } else if (s == "--host" && i + 1 < argc) {
            http_host = argv[++i];
        } else if (s == "--auto-ai-session") {
            auto_ai = true;
        } else if (s == "-y" || s == "--yes") {
            assume_yes = true;
        } else if (s == "-h" || s == "--help") {
            std::printf(
                "Usage: llmoo compile -m <model> [-o <out.llmooc>] [options]\n"
                "\n"
                "Options:\n"
                "  -m, --model <path>                 Model path (GGUF / Safetensors / Llama2C / .llmoo)\n"
                "  --oom <path.oom>                   Optional external .oom architecture script\n"
                "  -o, --output <out.llmooc>          Output compiled artifact path\n"
                "  --mode single-gpu|gpu-cpu|multi-machine  Target compilation topology (default: single-gpu)\n"
                "  -Opt=cold|-Opt=hot|-Opt=ai         Optimization mode (also --opt cold|hot|ai)\n"
                "  --opt-config <json_or_file>        JSON config overriding compile & schedule options\n"
                "  --multithread=true|false           Enable/disable multi-threaded optimization\n"
                "  --threads <N>                      CPU worker thread count\n"
                "  --concurrency <C>                  Concurrent request pipeline count\n"
                "  -c, --ctx <N>                      Max context length (default: 2048)\n"
                "  --kv-dtype f16|q8_0|f32            KV cache dtype (default: f16)\n"
                "  --kv-page-size <P>                 KV page size in tokens (default: 16)\n"
                "  --vram-budget <MB>                 Explicit VRAM budget in MiB\n"
                "  --force-split                      Force GPU/CPU split even if model fits in VRAM\n"
                "  --slave <host:port>                Multi-machine slave TCP endpoint (repeatable)\n"
                "  --workload <trace.jsonl>           Recorded server trace for -Opt=hot / -Opt=ai\n"
                "  --novel <novel.txt>                Novel text for sample-free stress in -Opt=hot / -Opt=ai\n"
                "  --backend <name>                   Preferred backend (mlx|cuda|wgpu|cpu|rocm|tpu|auto)\n"
                "  --mcp-stdio                        For -Opt=ai: serve MCP JSON-RPC 2.0 on stdio\n"
                "  --mcp-http <port>                  For -Opt=ai: serve MCP JSON-RPC 2.0 on HTTP port\n"
                "  --auto-ai-session                  For -Opt=ai: run automated self-contained MCP session\n"
                "  -y, --yes                          Accept interactive hardware defaults automatically\n");
            return 0;
        } else if (model_path.empty() && a[0] != '-') {
            model_path = expand_tilde(a);
        } else {
            std::fprintf(stderr, "[llmoo compile] Unknown option: %s\n", a);
            return 1;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: llmoo compile -m <model> [-o <out.llmooc>] [--mode single-gpu|gpu-cpu|multi-machine] [-Opt=cold|hot|ai]\n");
        return 1;
    }

    // Apply optional --opt-config JSON (file or inline JSON string)
    if (!opt_config_arg.empty()) {
        std::string raw_json = opt_config_arg;
        std::error_code ec;
        const std::string expanded_cfg = expand_tilde(opt_config_arg);
        if (std::filesystem::exists(expanded_cfg, ec) && std::filesystem::is_regular_file(expanded_cfg, ec)) {
            raw_json = read_file_text(expanded_cfg);
        }
        try {
            nlohmann::json cj = nlohmann::json::parse(raw_json);
            if (!cj.is_object()) {
                std::fprintf(stderr, "[llmoo compile] --opt-config must be a JSON object\n");
                return 1;
            }
            if (cj.contains("multithread") && cj["multithread"].is_boolean()) {
                opts.multithread = cj["multithread"].get<bool>();
                mt_specified     = true;
            }
            if (cj.contains("cpu_threads") && cj["cpu_threads"].is_number_integer()) {
                opts.cpu_threads = std::max(1, cj["cpu_threads"].get<int>());
                mt_specified     = true;
            } else if (cj.contains("threads") && cj["threads"].is_number_integer()) {
                opts.cpu_threads = std::max(1, cj["threads"].get<int>());
                mt_specified     = true;
            }
            if (cj.contains("server_concurrency") && cj["server_concurrency"].is_number_integer()) {
                opts.server_concurrency = std::max(1, cj["server_concurrency"].get<int>());
                mt_specified            = true;
            } else if (cj.contains("concurrency") && cj["concurrency"].is_number_integer()) {
                opts.server_concurrency = std::max(1, cj["concurrency"].get<int>());
                mt_specified            = true;
            }
            if (cj.contains("mode") && cj["mode"].is_string()) {
                (void)llmoo::parse_compile_mode(cj["mode"].get<std::string>(), opts.mode);
            }
            if (cj.contains("opt_mode") && cj["opt_mode"].is_string()) {
                (void)llmoo::parse_opt_mode(cj["opt_mode"].get<std::string>(), opts.opt_mode);
            }
            if (cj.contains("max_ctx") && cj["max_ctx"].is_number_integer()) {
                opts.max_ctx = std::max(64, cj["max_ctx"].get<int>());
            }
            if (cj.contains("kv_dtype") && cj["kv_dtype"].is_string()) {
                (void)llmoo::parse_dtype_str(cj["kv_dtype"].get<std::string>(), opts.kv_dtype);
            }
            if (cj.contains("kv_page_size") && cj["kv_page_size"].is_number_integer()) {
                opts.kv_page_size = std::max(1, cj["kv_page_size"].get<int>());
            }
            if (cj.contains("vram_budget_bytes") && cj["vram_budget_bytes"].is_number_unsigned()) {
                opts.vram_budget_bytes = cj["vram_budget_bytes"].get<size_t>();
            } else if (cj.contains("vram_budget_mb") && cj["vram_budget_mb"].is_number_unsigned()) {
                opts.vram_budget_bytes = cj["vram_budget_mb"].get<size_t>() * 1024ULL * 1024ULL;
            }
            if (cj.contains("force_split") && cj["force_split"].is_boolean()) {
                opts.force_split = cj["force_split"].get<bool>();
            }
            if (cj.contains("preferred_backend") && cj["preferred_backend"].is_string()) {
                opts.preferred_backend = cj["preferred_backend"].get<std::string>();
            } else if (cj.contains("backend") && cj["backend"].is_string()) {
                opts.preferred_backend = cj["backend"].get<std::string>();
            }
            if (cj.contains("overrides") && cj["overrides"].is_object()) {
                opts.overrides = llmoo::ScheduleOverrides::from_json(cj["overrides"]);
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[llmoo compile] Failed to parse --opt-config: %s\n", ex.what());
            return 1;
        }
    }

    // MANDATORY INTERACTIVE PROMPT RULE:
    // When NEITHER --multithread/--threads/--concurrency NOR --opt-config specifies multi-threading,
    // prompt interactively showing hardware defaults (safely accepts Enter / --yes / non-TTY EOF).
    const int hw_default_threads = std::max(1, llmoo::detect_recommended_cpu_threads());
    if (!mt_specified) {
        std::ostream& prompt_out = mcp_stdio ? std::cerr : std::cout;
        auto pr = llmoo::opt::prompt_multithread_compile_config(
            std::cin, prompt_out, hw_default_threads, /*default_concurrency=*/4, assume_yes);
        opts.multithread        = pr.multithread;
        opts.cpu_threads        = pr.cpu_threads;
        opts.server_concurrency = pr.server_concurrency;
    } else if (opts.cpu_threads <= 0) {
        opts.cpu_threads = opts.multithread ? hw_default_threads : 1;
    }

    if (opts.output_path.empty()) {
        std::filesystem::path mp(model_path);
        std::string stem = mp.stem().string();
        if (stem.empty()) stem = mp.filename().string();
        if (stem.empty()) stem = "compiled_model";
        opts.output_path = stem + ".llmooc";
    }

    apply_backend_env(opts.preferred_backend);
    llmoo::set_disable_server_proxy(true);

    // 1. -Opt=cold: Two-Level Hardware-Aware DP AOT Compilation
    if (opts.opt_mode == llmoo::OptMode::Cold) {
        llmoo::AotCompileResult result;
        std::string err;
        auto t0 = std::chrono::steady_clock::now();
        if (!llmoo::compile_aot_model(model_path, opts, result, oom_path, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[llmoo compile] Failed: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("%s\n", result.compile_log.c_str());
        std::printf("[llmoo compile] Completed (-Opt=cold, %.1f ms). Written artifact(s):\n", ms);
        for (const auto& p : result.written_paths) {
            std::printf("  - %s\n", p.c_str());
        }
        return 0;
    }

    // 2. -Opt=hot: Iterative Compile + Stress + Degradation Assertion + DP Feedback Refinement
    if (opts.opt_mode == llmoo::OptMode::Hot) {
        llmoo::opt::HotOptOptions hopts;
        hopts.compile_opts        = opts;
        hopts.model_path          = model_path;
        hopts.oom_path            = oom_path;
        hopts.workload_jsonl_path = workload_jsonl;
        hopts.novel_path          = novel_path;
        hopts.stress_opts.concurrency = opts.multithread ? std::max(1, opts.server_concurrency) : 1;
        hopts.stress_opts.max_ctx     = opts.max_ctx;
        hopts.stress_opts.page_size   = opts.kv_page_size;
        hopts.stress_opts.kv_dtype    = opts.kv_dtype;

        llmoo::opt::HotOptResult hres;
        if (!llmoo::opt::run_hot_optimization(hopts, hres)) {
            std::fprintf(stderr, "[llmoo compile -Opt=hot] Failed: %s\n", hres.error.c_str());
            return 1;
        }
        std::printf("%s\n", hres.report_log.c_str());
        std::printf("[llmoo compile -Opt=hot] Written artifact(s):\n");
        for (const auto& p : hres.best_compile_result.written_paths) {
            std::printf("  - %s\n", p.c_str());
        }
        return 0;
    }

    // 3. -Opt=ai: MCP JSON-RPC 2.0 Parametric Optimizer (stdio / HTTP / --auto-ai-session)
    llmoo::opt::McpOptServerConfig mcfg;
    mcfg.compile_opts        = opts;
    mcfg.model_path          = model_path;
    mcfg.oom_path            = oom_path;
    mcfg.output_path         = opts.output_path;
    mcfg.workload_jsonl_path = workload_jsonl;
    mcfg.novel_path          = novel_path;
    mcfg.stress_opts.concurrency = opts.multithread ? std::max(1, opts.server_concurrency) : 1;
    mcfg.stress_opts.max_ctx     = opts.max_ctx;
    mcfg.stress_opts.page_size   = opts.kv_page_size;
    mcfg.stress_opts.kv_dtype    = opts.kv_dtype;

    llmoo::opt::McpOptServer server;
    std::string err;
    if (!server.init(mcfg, &err)) {
        std::fprintf(stderr, "[llmoo compile -Opt=ai] MCP server init failed: %s\n", err.c_str());
        return 1;
    }

    if (mcp_http_port > 0) {
        if (!server.serve_http(http_host, mcp_http_port, &err)) {
            std::fprintf(stderr, "[llmoo compile -Opt=ai] MCP HTTP server failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    if (mcp_stdio) {
        std::fprintf(stderr, "[llmoo compile -Opt=ai] Serving MCP JSON-RPC 2.0 on stdio (ZERO code modification)\n");
        std::fflush(stderr);
        return server.serve_stdio(std::cin, std::cout) ? 0 : 1;
    }

    // Default or explicit --auto-ai-session: run automated MCP JSON-RPC 2.0 optimization & commit artifact
    (void)auto_ai;
    std::string summary;
    if (!llmoo::opt::run_auto_ai_mcp_session(server, opts.output_path, &summary, &err)) {
        std::fprintf(stderr, "[llmoo compile -Opt=ai] Automated MCP session failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("%s", summary.c_str());
    return 0;
}

int cmd_run(int argc, char* argv[], int start_idx) {
    std::string model_path;
    std::string artifact_path;
    std::string oom_path;
    std::string preferred_backend;
    std::string prompt_flag;
    std::string prompt_file;
    std::string system_prompt;
    std::string server_url;
    std::string output_path;
    std::vector<std::string> slave_overrides;
    int         max_tokens     = 512;
    int         max_ctx        = 4096;
    int         prefill_tokens = 128;
    int         bench_runs     = 3;
    float       temp           = 0.0f;
    float       top_p          = 1.0f;
    uint64_t    seed           = 0;
    bool        raw_mode       = false;
    bool        stream         = true;
    bool        apply_use      = false;
    bool        local_only     = false;
    bool        use_mtp        = false;
    int         n_drafts       = 0;
    bool        xray_mode      = false;
    bool        bench_json     = false;
    bool        verbose        = false;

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
                model_path = expand_tilde(argv[++i]);
            } else if (std::strcmp(a, "--artifact") == 0 && i + 1 < argc) {
                artifact_path = expand_tilde(argv[++i]);
            } else if (std::strcmp(a, "--oom") == 0 && i + 1 < argc) {
                oom_path = argv[++i];
            } else if (std::strcmp(a, "--backend") == 0 && i + 1 < argc) {
                preferred_backend = argv[++i];
            } else if (std::strcmp(a, "--slave") == 0 && i + 1 < argc) {
                slave_overrides.emplace_back(argv[++i]);
            } else if ((std::strcmp(a, "-p") == 0 || std::strcmp(a, "--prompt") == 0) && i + 1 < argc) {
                prompt_flag = argv[++i];
            } else if ((std::strcmp(a, "-f") == 0 || std::strcmp(a, "--file") == 0) && i + 1 < argc) {
                prompt_file = argv[++i];
            } else if ((std::strcmp(a, "-o") == 0 || std::strcmp(a, "--output") == 0) && i + 1 < argc) {
                output_path = expand_tilde(argv[++i]);
            } else if ((std::strcmp(a, "-n") == 0 || std::strcmp(a, "--max-tokens") == 0) && i + 1 < argc) {
                max_tokens = std::max(1, std::atoi(argv[++i]));
            } else if ((std::strcmp(a, "-c") == 0 || std::strcmp(a, "--ctx") == 0) && i + 1 < argc) {
                max_ctx = std::max(32, std::atoi(argv[++i]));
            } else if (std::strcmp(a, "--prefill-tokens") == 0 && i + 1 < argc) {
                prefill_tokens = std::max(1, std::atoi(argv[++i]));
            } else if (std::strcmp(a, "--runs") == 0 && i + 1 < argc) {
                bench_runs = std::max(1, std::atoi(argv[++i]));
            } else if (std::strcmp(a, "--benchmark-json") == 0) {
                bench_json = true;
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

    apply_backend_env(preferred_backend);

    // Auto-detect .llmooc compiled artifact from -m or positional[0]
    if (artifact_path.empty() && !model_path.empty() &&
        (ends_with(model_path, ".llmooc") || llmoo::is_aot_artifact_file(model_path))) {
        artifact_path = model_path;
        model_path.clear();
    }

    // Determine whether positional[0] is a .llmooc artifact, .oom script, or model path
    size_t prompt_pos_start = 0;
    if (!positionals.empty()) {
        const std::string& first = positionals[0];
        const std::string  exp   = expand_tilde(first);
        std::error_code ec;
        if (artifact_path.empty() && (ends_with(first, ".llmooc") || llmoo::is_aot_artifact_file(exp))) {
            artifact_path    = exp;
            prompt_pos_start = 1;
        } else if (oom_path.empty() && ends_with(first, ".oom")) {
            oom_path         = resolve_oom_script_path(first);
            prompt_pos_start = 1;
        } else if (artifact_path.empty() && model_path.empty() && oom_path.empty() &&
                   (std::filesystem::exists(exp, ec) ||
                    ends_with(first, ".gguf") || ends_with(first, ".safetensors") ||
                    ends_with(first, ".bin") || ends_with(first, ".llmoo"))) {
            model_path       = exp;
            prompt_pos_start = 1;
        }
    } else if (!oom_path.empty()) {
        oom_path = resolve_oom_script_path(oom_path);
    }

    // Direct execution of precompiled `.llmooc` artifact (skips .oom & compile_ir completely!)
    if (!artifact_path.empty()) {
        llmoo::set_disable_server_proxy(true);
        llmoo::CompiledRunnerOptions ropts;
        ropts.preferred_backend        = preferred_backend;
        ropts.slave_endpoint_overrides = slave_overrides;

        auto t_load0 = std::chrono::steady_clock::now();
        llmoo::CompiledModelRunner runner;
        if (!runner.init(artifact_path, model_path, ropts)) {
            std::fprintf(stderr, "[llmoo] Failed to load compiled artifact '%s': %s\n",
                         artifact_path.c_str(), runner.last_error().c_str());
            return 1;
        }
        auto t_load1 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

        if (bench_json) {
            const int n_p = std::min(prefill_tokens, std::max(4, runner.config().get_int("n_ctx", 512) - 8));
            const int n_g = std::min(max_tokens, std::max(1, runner.config().get_int("n_ctx", 512) - n_p - 2));
            std::vector<int32_t> seed_ids = runner.encode(llmoo::String("The quick brown fox jumps over the lazy dog. "));
            if (seed_ids.empty()) seed_ids.push_back(1);
            std::vector<int32_t> p_ids(static_cast<size_t>(n_p));
            for (int i = 0; i < n_p; ++i) p_ids[static_cast<size_t>(i)] = seed_ids[static_cast<size_t>(i) % seed_ids.size()];

            int32_t next_id = 0;
            std::vector<int32_t> gen_toks;
            // Warmup
            runner.reset_caches();
            if (!runner.forward_tokens_greedy(p_ids, 0, next_id) ||
                !runner.decode_greedy_steps(next_id, n_p, std::min(4, n_g), false, gen_toks)) {
                std::fprintf(stderr, "[llmoo] Compiled artifact benchmark warmup failed: %s\n", runner.last_error().c_str());
                return 1;
            }

            double tot_pre_ms = 0.0, tot_dec_ms = 0.0;
            for (int r = 0; r < bench_runs; ++r) {
                runner.reset_caches();
                auto tp0 = std::chrono::steady_clock::now();
                runner.forward_tokens_greedy(p_ids, 0, next_id);
                auto tp1 = std::chrono::steady_clock::now();
                tot_pre_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

                runner.reset_caches();
                auto td0 = std::chrono::steady_clock::now();
                runner.decode_greedy_steps(p_ids[0], 0, n_g, false, gen_toks);
                auto td1 = std::chrono::steady_clock::now();
                tot_dec_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
            }
            const double avg_pre_ms = tot_pre_ms / static_cast<double>(bench_runs);
            const double avg_dec_ms = tot_dec_ms / static_cast<double>(bench_runs);
            const double pre_tps    = (avg_pre_ms > 0.0) ? (n_p * 1000.0 / avg_pre_ms) : 0.0;
            const double dec_tps    = (avg_dec_ms > 0.0) ? (n_g * 1000.0 / avg_dec_ms) : 0.0;

            nlohmann::json out = {
                {"artifact", artifact_path},
                {"backend", runner.backend_name()},
                {"compile_mode", llmoo::compile_mode_name(runner.artifact().compile_mode)},
                {"opt_mode", llmoo::opt_mode_name(runner.artifact().opt_mode)},
                {"load_ms", load_ms},
                {"prefill_tokens", n_p},
                {"prefill_ms", avg_pre_ms},
                {"prefill_tps", pre_tps},
                {"decode_tokens", n_g},
                {"decode_ms", avg_dec_ms},
                {"decode_tps", dec_tps},
            };
            std::printf("%s\n", out.dump().c_str());
            return 0;
        }

        if (verbose) {
            std::fprintf(stderr, "[llmoo] artifact=%s backend=%s mode=%s opt=%s load=%.2fms (compile-skip)\n",
                         artifact_path.c_str(), runner.backend_name(),
                         llmoo::compile_mode_name(runner.artifact().compile_mode),
                         llmoo::opt_mode_name(runner.artifact().opt_mode), load_ms);
        }

        std::string instruction;
        if (!prompt_flag.empty()) instruction = prompt_flag;
        for (size_t i = prompt_pos_start; i < positionals.size(); ++i) {
            if (!instruction.empty()) instruction += ' ';
            instruction += positionals[i];
        }
        std::string extra_input;
        if (!prompt_file.empty()) extra_input = read_file_text(expand_tilde(prompt_file));
        if (is_stdin_piped(!instruction.empty() || !extra_input.empty())) {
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

        const std::string arch = runner.config().arch;
        const bool default_raw_arch = (arch == "llama2c") && system_prompt.empty();
        const bool use_raw = raw_mode || default_raw_arch;

        auto run_artifact_prompt = [&](const std::string& raw_user_text) {
            std::string final_prompt = raw_user_text;
            llmoo::GenerateOptions gopts;
            gopts.max_new_tokens = max_tokens;
            gopts.temperature    = temp;
            gopts.top_p          = top_p;
            gopts.seed           = seed;

            if (!use_raw) {
                std::vector<llmoo::ChatMessage> msgs;
                if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
                msgs.push_back({"user", raw_user_text});
                final_prompt = llmoo::format_model_chat_prompt(arch, msgs, /*add_generation_prompt=*/true);
                gopts.stop_sequences = llmoo::default_chat_stop_sequences(arch);
            }
            for (const auto& flag : runner.llm_end_flags()) {
                if (!flag.empty() &&
                    std::find(gopts.stop_sequences.begin(), gopts.stop_sequences.end(), flag) == gopts.stop_sequences.end()) {
                    gopts.stop_sequences.push_back(flag);
                }
            }

            std::string buffered;
            auto stats = runner.generate_stream(
                llmoo::String(final_prompt), gopts,
                [&](const std::string& delta, int32_t) -> bool {
                    if (stream) {
                        std::fwrite(delta.data(), 1, delta.size(), stdout);
                        std::fflush(stdout);
                    } else {
                        buffered += delta;
                    }
                    return true;
                });
            if (!stream) std::fwrite(buffered.data(), 1, buffered.size(), stdout);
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
            run_artifact_prompt(user_prompt);
            return 0;
        }

        std::fprintf(stderr, "[llmoo] Interactive compiled mode (%s, arch=%s, mode=%s). Type 'exit' or Ctrl-D to quit.\n",
                     runner.backend_name(), arch.c_str(), llmoo::compile_mode_name(runner.artifact().compile_mode));
        std::string line;
        while (true) {
            std::fprintf(stderr, ">>> ");
            std::fflush(stderr);
            if (!std::getline(std::cin, line)) break;
            if (line == "exit" || line == "quit" || line == "/exit" || line == "/quit") break;
            if (line.empty()) continue;
            run_artifact_prompt(line);
        }
        return 0;
    }

    if (oom_path.empty() && model_path.empty()) {
        print_help(argv[0]);
        return 1;
    }

    if (!oom_path.empty()) {
        const std::string oom_src = read_file_text(oom_path);
        if (oom_src.empty()) {
            std::fprintf(stderr, "[llmoo] Failed to read .oom script: %s\n", oom_path.c_str());
            return 1;
        }
        llmoo::oom::OomModule parsed_oom;
        std::vector<llmoo::oom::Diagnostic> parse_diags;
        if (llmoo::oom::parse_oom(oom_src, parsed_oom, parse_diags) && parsed_oom.is_executable()) {
            llmoo::OomPipelineRunner runner;
            std::string perr;
            const std::string bundle_root = model_path.empty()
                                                ? std::filesystem::path(oom_path).parent_path().string()
                                                : model_path;
            if (!runner.init_from_file(oom_path, bundle_root, preferred_backend, {}, &perr)) {
                std::fprintf(stderr, "[llmoo] Executable pipeline init failed:\n%s\n", perr.c_str());
                return 1;
            }
            std::string prompt_text = prompt_flag;
            if (prompt_text.empty() && !prompt_file.empty()) {
                prompt_text = read_file_text(prompt_file);
            }
            if (prompt_text.empty() && prompt_pos_start < positionals.size()) {
                for (size_t pi = prompt_pos_start; pi < positionals.size(); ++pi) {
                    if (!prompt_text.empty()) prompt_text.push_back(' ');
                    prompt_text += positionals[pi];
                }
            }
            llmoo::PipelineRequest preq;
            preq.params["prompt"]     = prompt_text;
            preq.params["max_tokens"] = max_tokens;
            preq.params["seed"]       = static_cast<int64_t>(seed);
            if (!output_path.empty()) preq.params["out_path"] = output_path;

            llmoo::PipelineResponse presp;
            if (!runner.run(preq, presp, &perr)) {
                std::fprintf(stderr, "[llmoo] Executable pipeline run failed: %s\n", perr.c_str());
                return 1;
            }
            if (!output_path.empty()) {
                const std::vector<uint8_t>* blob = nullptr;
                if (!presp.video_mp4.empty())      blob = &presp.video_mp4;
                else if (!presp.image_png.empty()) blob = &presp.image_png;
                else if (!presp.audio_wav.empty()) blob = &presp.audio_wav;
                if (blob) {
                    std::ofstream ofs(output_path, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char*>(blob->data()),
                              static_cast<std::streamsize>(blob->size()));
                    std::fprintf(stderr, "[llmoo] Wrote %zu bytes to %s\n", blob->size(), output_path.c_str());
                }
            }
            if (!presp.text.empty()) {
                std::printf("%s\n", presp.text.c_str());
            }
            return 0;
        }
        if (apply_use && !apply_oom_use_on_disk(oom_path)) return 1;
        if (model_path.empty()) {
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

    if (local_only || xray_mode || !preferred_backend.empty()) {
        llmoo::set_disable_server_proxy(true);
    } else if (!server_url.empty()) {
        llmoo::set_server_proxy_url(server_url);
    }

    llmoo::Model model;
#ifdef LLMOO_HAS_BACKEND_PLUGINS
    if (!preferred_backend.empty()) {
        if (auto b = llmoo::create_backend(preferred_backend)) {
            model.set_backend(std::move(b));
        }
    }
#endif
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
    if (is_stdin_piped(!instruction.empty() || !extra_input.empty())) {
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

int cmd_video(int argc, char* argv[], int start_idx) {
    std::string dit_path;
    std::string t5_path;
    std::string vae_path;
    std::string encoder_plugin;
    std::string decoder_plugin;
    std::string arch_opt          = "auto";
    std::string prompt;
    std::string neg_prompt;
    std::string out_path          = "out.mp4";
    std::string preferred_backend = "";
    std::string save_head_lat_path;
    std::string save_tail_lat_path;
    std::string save_final_lat_path;
    std::string init_first_lat_path;
    std::string init_last_lat_path;
    std::string init_noise_lat_path;
    std::string init_first_frame_path;
    std::string init_last_frame_path;
    std::string export_cond_path;
    std::string import_cond_path;
    std::vector<std::string> ref_image_paths;
    std::vector<std::string> chunk_prompts;
    std::string chunk_prompts_json_path;
    int         rolling_init_latents   = 0;
    int         rolling_prefix_latents = 4;
    int         rolling_extend_latents = 4;
    float       prefix_noise_aug       = 0.05f;
    int         tail_latent_frames     = 1;
    float       ref_guide_strength = 1.0f;
    float       boundary_strength = 0.92f;
    float       boundary_feather  = 0.25f;
    int         frames            = 17;
    int         width             = 480;
    int         height            = 832;
    int         steps             = 20;
    int         fps               = 16;
    float       cfg_scale         = 5.0f;
    float       flow_shift        = 0.0f; // 0 => architecture default
    float       teacache          = 0.15f;
    int         text_seq_len      = 0;    // 0 => auto/dynamic model-adaptive sizing
    int         max_prompt_tokens = 4096;
    uint64_t    seed              = 42;
    bool        synthetic         = false;
    bool        distilled         = false;
    bool        encode_only       = false;
    bool        verbose           = false;
    bool        has_size          = false;
    bool        has_frames        = false;
    bool        has_steps         = false;
    bool        has_fps           = false;
    bool        has_cfg           = false;
    bool        has_sched         = false;
    llmoo::FlowSchedulerKind sched = llmoo::FlowSchedulerKind::UniPC;

    auto print_video_help = []() {
        std::printf(
            "USAGE:\n"
            "  llmoo video -m <dit_model> [--t5 <umt5>] [--vae <vae>] -p \"<prompt>\" [options] [-o out.mp4]\n"
            "\n"
            "OPTIONS:\n"
            "  -m, --model <path>       Video DiT model: Wan2.1, LTX-Video, LTX-2.5, MiniMax H3, HunyuanVideo, CogVideoX\n"
            "  --arch <name>            auto | wan_t2v | ltx_video | ltx2_5 | minimax_h3 | hunyuan_video | cogvideox\n"
            "  --t5 <path>              Optional UMT5/T5 encoder or LLM/VLM conditioner (Qwen3-VL-32B / Gemma-12B)\n"
            "  --vae <path>             Optional 3D Causal Video VAE (4x8x8 or LTX 8x32x32)\n"
            "  --encoder-plugin <id|so> Optional encoder codec plugin ID or dynamic .so/.dylib path\n"
            "  --decoder-plugin <id|so> Optional decoder codec plugin ID or dynamic .so/.dylib path\n"
            "  -p, --prompt <text>      Positive text prompt\n"
            "  --negative-prompt <text> Negative prompt for CFG\n"
            "  --frames <N>             Number of output frames (default: 17 Wan2.1 / 25 LTX; 1 = T2I mode)\n"
            "  --size <WxH>             Output resolution (default: 480x832 Wan2.1 / 768x512 LTX)\n"
            "  --width <W>              Explicit output width\n"
            "  --height <H>             Explicit output height\n"
            "  --steps <N>              Denoising steps (default: 20, or 8 with --distilled)\n"
            "  --distilled              Enable LTX-Video 8-step distilled schedule (sets steps=8 if unset)\n"
            "  --fps <N>                Output frame rate (default: 16 Wan2.1 / 24 LTX)\n"
            "  --cfg <float>            Classifier-free guidance scale (default: 5.0 Wan2.1 / 3.0 LTX; <=1.0 disables)\n"
            "  --shift <float>          Flow-matching schedule shift (default: arch/dynamic)\n"
            "  --scheduler <name>       unipc | euler | ltx_distilled (default: unipc)\n"
            "  --teacache <float>       TeaCache adaptive skip threshold (default: 0.15; 0 disables)\n"
            "  --max-prompt-tokens <N>  Max prompt token ceiling for dynamic sizing (default: 4096)\n"
            "  --text-seq-len <N>       Fixed text seq len override (default: 0 = auto/dynamic)\n"
            "  --seed <N>               Random seed (default: 42)\n"
            "  --backend <name>         Compute backend (rocm|mlx|cuda|cpu|auto)\n"
            "  --save-head-latent <p>   Save t=0 boundary latent slice (.lat) for shot continuity\n"
            "  --save-tail-latent <p>   Save t=T-1 boundary latent slice (.lat) for shot chaining\n"
            "  --save-final-latent <p>  Save full denoised [T,H,W,C] float32 pre-VAE latent (.f32)\n"
            "  --init-first-latent <p>  Pin t=0 latent from previous shot's tail .lat file\n"
            "  --init-last-latent <p>   Pin t=T-1 latent from next shot's head .lat file (keep_ends)\n"
            "  --init-noise <p>         Inject exact initial noise z_T [T,H,W,C] float32 (.f32/.lat) for temp=0 parity\n"
            "  --init-first-frame <img|png> RGB PNG/JPG/PPM anchor for t=0 (real LTX 3D VAE encoder when --vae set)\n"
            "  --init-last-frame <img|png>  RGB PNG/JPG/PPM anchor for t=T-1 (real LTX 3D VAE encoder when --vae set)\n"
            "  --ref-image <path>       Reference image guide (repeatable; appended as clean LTX keyframe token)\n"
            "  --ref-strength <float>   Reference image guide conditioning strength [0..1] (default: 1.0)\n"
            "  --boundary-strength <f>  Rectified-flow boundary lock strength [0..1] (default: 0.92)\n"
            "  --boundary-feather <f>   Smooth temporal feather onto t=1 / t=T-2 [0..1] (default: 0.25)\n"
            "  --chunk-prompt <text>    Per-hop beat prompt for rolling extension (repeatable)\n"
            "  --chunk-prompts-json <p> JSON array file of per-hop beat prompts\n"
            "  --init-latents <N>       Enable rolling latent-prefix extension with N initial latent frames (e.g. 5)\n"
            "  --prefix-latents <N>     Previous latent frames reused as clean prefix per hop (default: 4)\n"
            "  --extend-latents <N>     New latent frames generated per rolling hop (default: 4; 3=+1s @ 24fps)\n"
            "  --prefix-noise-aug <f>   Per-token denoise_mask on multi-frame prefix latents [0..0.45] (default: 0.05)\n"
            "  --tail-latent-frames <N> Number of trailing latent frames saved to --save-tail-latent (default: 1)\n"
            "  --export-cond <path>     Save pre-computed text/VLM + keyframe conditioning bundle (.lmc, LMC1 format)\n"
            "  --cond-emb <path>        Load pre-computed conditioning bundle (.lmc) for zero-encoder remote DiT run\n"
            "  --encode-only            Run local text/VLM + keyframe encoder only and exit (for --export-cond)\n"
            "  --synthetic              Run lightweight synthetic Video DiT without model file\n"
            "  -o, --output <path>      Output file (.mp4|.avi|.gif|.y4m|.png, default: out.mp4)\n"
            "  -v, --verbose            Print per-step timing progress\n");
    };

    for (int i = start_idx; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[llmoo video] Missing argument after %s\n", flag);
                return {};
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_video_help();
            return 0;
        } else if (arg == "-m" || arg == "--model") {
            dit_path = need(arg.c_str());
        } else if (arg == "--arch") {
            arch_opt = need("--arch");
        } else if (arg == "--t5") {
            t5_path = need("--t5");
        } else if (arg == "--vae") {
            vae_path = need("--vae");
        } else if (arg == "--encoder-plugin") {
            encoder_plugin = need("--encoder-plugin");
        } else if (arg == "--decoder-plugin") {
            decoder_plugin = need("--decoder-plugin");
        } else if (arg == "-p" || arg == "--prompt") {
            prompt = need(arg.c_str());
        } else if (arg == "--negative-prompt") {
            neg_prompt = need("--negative-prompt");
        } else if (arg == "--frames") {
            frames = std::max(1, std::atoi(need("--frames").c_str()));
            has_frames = true;
        } else if (arg == "--size") {
            const std::string sz = need("--size");
            auto xpos = sz.find('x');
            if (xpos == std::string::npos) xpos = sz.find('*');
            if (xpos != std::string::npos) {
                width  = std::max(16, std::atoi(sz.substr(0, xpos).c_str()));
                height = std::max(16, std::atoi(sz.substr(xpos + 1).c_str()));
                has_size = true;
            }
        } else if (arg == "--width") {
            width = std::max(16, std::atoi(need("--width").c_str()));
            has_size = true;
        } else if (arg == "--height") {
            height = std::max(16, std::atoi(need("--height").c_str()));
            has_size = true;
        } else if (arg == "--steps") {
            steps = std::max(1, std::atoi(need("--steps").c_str()));
            has_steps = true;
        } else if (arg == "--distilled") {
            distilled = true;
        } else if (arg == "--fps") {
            fps = std::max(1, std::atoi(need("--fps").c_str()));
            has_fps = true;
        } else if (arg == "--cfg") {
            cfg_scale = static_cast<float>(std::atof(need("--cfg").c_str()));
            has_cfg = true;
        } else if (arg == "--shift") {
            flow_shift = static_cast<float>(std::atof(need("--shift").c_str()));
        } else if (arg == "--scheduler") {
            const std::string sc = need("--scheduler");
            has_sched = true;
            if (sc == "euler" || sc == "Euler") {
                sched = llmoo::FlowSchedulerKind::Euler;
            } else if (sc == "ltx_distilled" || sc == "distilled") {
                sched = llmoo::FlowSchedulerKind::LtxDistilled;
                distilled = true;
            } else {
                sched = llmoo::FlowSchedulerKind::UniPC;
            }
        } else if (arg == "--teacache") {
            teacache = static_cast<float>(std::atof(need("--teacache").c_str()));
        } else if (arg == "--max-prompt-tokens") {
            max_prompt_tokens = std::max(64, std::atoi(need("--max-prompt-tokens").c_str()));
        } else if (arg == "--text-seq-len") {
            text_seq_len = std::max(0, std::atoi(need("--text-seq-len").c_str()));
        } else if (arg == "--seed") {
            seed = static_cast<uint64_t>(std::strtoull(need("--seed").c_str(), nullptr, 10));
        } else if (arg == "--backend") {
            preferred_backend = need("--backend");
        } else if (arg == "--save-head-latent") {
            save_head_lat_path = need("--save-head-latent");
        } else if (arg == "--save-tail-latent") {
            save_tail_lat_path = need("--save-tail-latent");
        } else if (arg == "--save-final-latent") {
            save_final_lat_path = need("--save-final-latent");
        } else if (arg == "--init-first-latent") {
            init_first_lat_path = need("--init-first-latent");
        } else if (arg == "--init-last-latent") {
            init_last_lat_path = need("--init-last-latent");
        } else if (arg == "--init-noise" || arg == "--init-noise-latent") {
            init_noise_lat_path = need(arg.c_str());
        } else if (arg == "--init-first-frame") {
            init_first_frame_path = need("--init-first-frame");
        } else if (arg == "--init-last-frame") {
            init_last_frame_path = need("--init-last-frame");
        } else if (arg == "--ref-image") {
            std::string rp = expand_tilde(need("--ref-image"));
            if (!rp.empty()) ref_image_paths.push_back(std::move(rp));
        } else if (arg == "--ref-strength") {
            ref_guide_strength = static_cast<float>(std::atof(need("--ref-strength").c_str()));
        } else if (arg == "--boundary-strength") {
            boundary_strength = static_cast<float>(std::atof(need("--boundary-strength").c_str()));
        } else if (arg == "--boundary-feather") {
            boundary_feather = static_cast<float>(std::atof(need("--boundary-feather").c_str()));
        } else if (arg == "--chunk-prompt") {
            std::string cp = need("--chunk-prompt");
            if (!cp.empty()) chunk_prompts.push_back(std::move(cp));
        } else if (arg == "--chunk-prompts-json") {
            chunk_prompts_json_path = expand_tilde(need("--chunk-prompts-json"));
        } else if (arg == "--init-latents") {
            rolling_init_latents = std::max(0, std::atoi(need("--init-latents").c_str()));
        } else if (arg == "--prefix-latents") {
            rolling_prefix_latents = std::max(1, std::atoi(need("--prefix-latents").c_str()));
        } else if (arg == "--extend-latents") {
            rolling_extend_latents = std::max(1, std::atoi(need("--extend-latents").c_str()));
        } else if (arg == "--prefix-noise-aug") {
            prefix_noise_aug = static_cast<float>(std::atof(need("--prefix-noise-aug").c_str()));
        } else if (arg == "--tail-latent-frames") {
            tail_latent_frames = std::max(1, std::atoi(need("--tail-latent-frames").c_str()));
        } else if (arg == "--export-cond") {
            export_cond_path = expand_tilde(need("--export-cond"));
        } else if (arg == "--cond-emb" || arg == "--import-cond") {
            import_cond_path = expand_tilde(need(arg.c_str()));
        } else if (arg == "--encode-only") {
            encode_only = true;
        } else if (arg == "--synthetic") {
            synthetic = true;
        } else if (arg == "-o" || arg == "--output") {
            out_path = need(arg.c_str());
        } else if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        } else if (!arg.empty() && arg[0] != '-' && prompt.empty()) {
            prompt = arg;
        }
    }

    if (dit_path.empty() && !synthetic && !encode_only) {
        std::fprintf(stderr, "[llmoo video] Provide -m <video_dit_model>, --encode-only, or --synthetic\n");
        print_video_help();
        return 1;
    }
    if (prompt.empty()) {
        prompt = "A cinematic golden sunset over misty mountain peaks, smooth camera pan";
    }

    // Resolve architecture from --arch or filename hint (real model header overrides in init_dit!)
    llmoo::VideoArchSpec spec = llmoo::VideoArchSpec::wan21_t2v();
    if (arch_opt != "auto" && !arch_opt.empty()) {
        spec = llmoo::VideoArchSpec::from_arch_name(arch_opt);
    } else if (!dit_path.empty()) {
        spec = llmoo::VideoArchSpec::from_arch_name(dit_path);
    }

    apply_backend_env(preferred_backend);
    llmoo::VideoPipeline pipeline(spec);
    std::string err;

    if (encode_only && dit_path.empty() && !synthetic) {
        // Local encoder-only mode (e.g., Apple M5 Max running 51.5 GB Qwen3-VL-32B for remote G4 33B DiT):
        // skip loading/allocating DiT backbone weights completely.
    } else if (synthetic || dit_path.empty()) {
        llmoo::ModelConfig cfg;
        cfg.arch = spec.oom_arch;
        const int synth_patch_dim =
            spec.latent_channels * std::max(1, spec.patch_t * spec.patch_h * spec.patch_w);
        cfg.set("n_embd", 64);
        cfg.set("n_layer", 2);
        cfg.set("n_head", 4);
        cfg.set("head_dim", 16);
        cfg.set("n_ff", 128);
        cfg.set("patch_in_dim", synth_patch_dim);
        cfg.set("patch_out_dim", synth_patch_dim);
        cfg.set("time_dim", 64);
        cfg.set("text_dim", 64);
        cfg.set("rope_base", 10000.0);
        if (!pipeline.init_dit_synthetic(cfg, seed, preferred_backend, &err)) {
            std::fprintf(stderr, "[llmoo video] Synthetic DiT init failed: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!pipeline.init_dit(dit_path, preferred_backend, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to load DiT '%s': %s\n", dit_path.c_str(), err.c_str());
            return 1;
        }
    }

    // Apply architecture-native defaults for flags the user didn't explicitly set
    const auto a_kind = pipeline.arch_spec().kind;
    const bool is_ltx = pipeline.arch_spec().is_ltx_family();
    if (is_ltx) {
        if (!has_size)   { width = 768; height = 512; }
        if (!has_frames) { frames = 25; }
        if (!has_fps)    { fps = 24; }
        if (distilled && !has_steps) { steps = 8; }
        if (!has_cfg)    { cfg_scale = distilled ? 1.0f : 3.0f; }
        if (!has_sched && (distilled || steps == 8)) {
            sched     = llmoo::FlowSchedulerKind::LtxDistilled;
            distilled = true;
        }
    } else {
        if (!has_fps && (a_kind == llmoo::VideoArchKind::MiniMaxH3 || a_kind == llmoo::VideoArchKind::HunyuanVideo)) {
            fps = 24;
        }
        if (!has_cfg && a_kind != llmoo::VideoArchKind::Wan21_T2V) {
            cfg_scale = pipeline.arch_spec().default_cfg;
        }
        if (distilled && !has_steps) {
            steps = 8;
        }
    }

    if (!encoder_plugin.empty()) pipeline.set_encoder_plugin(encoder_plugin);
    if (!decoder_plugin.empty()) pipeline.set_decoder_plugin(decoder_plugin);

    if (!t5_path.empty() && !pipeline.init_t5(t5_path, &err)) {
        std::fprintf(stderr, "[llmoo video] Warning: T5/UMT5 load failed (%s), using deterministic fallback\n", err.c_str());
    }
    if (!vae_path.empty() && !pipeline.init_vae(vae_path, &err)) {
        std::fprintf(stderr, "[llmoo video] Warning: VAE load failed (%s), using analytic Causal 3D VAE\n", err.c_str());
    }

    llmoo::VideoGenerationRequest req;
    req.prompt                    = prompt;
    req.negative_prompt           = neg_prompt;
    req.frames                    = frames;
    req.width                     = width;
    req.height                    = height;
    req.steps                     = steps;
    req.fps                       = fps;
    req.cfg_scale                 = cfg_scale;
    req.flow_shift                = flow_shift;
    req.teacache_threshold        = teacache;
    req.scheduler                 = sched;
    req.distilled                 = distilled;
    req.text_seq_len              = text_seq_len;
    req.max_text_seq_len          = max_prompt_tokens;
    req.seed                      = seed;
    req.boundary_lock_strength    = boundary_strength;
    req.boundary_feather_strength = boundary_feather;
    req.reference_image_paths     = ref_image_paths;
    req.ref_guide_strength        = ref_guide_strength;
    req.rolling_init_latents      = rolling_init_latents;
    req.rolling_prefix_latents    = rolling_prefix_latents;
    req.rolling_extend_latents    = rolling_extend_latents;
    req.prefix_noise_aug          = prefix_noise_aug;
    req.tail_latent_frames        = tail_latent_frames;
    req.export_cond_path          = export_cond_path;
    req.import_cond_path          = import_cond_path;
    req.encode_only               = encode_only;
    if (!chunk_prompts_json_path.empty()) {
        std::ifstream jfs(chunk_prompts_json_path);
        if (jfs) {
            try {
                nlohmann::json jarr;
                jfs >> jarr;
                if (jarr.is_array()) {
                    for (const auto& el : jarr) {
                        if (el.is_string() && !el.get<std::string>().empty()) {
                            chunk_prompts.push_back(el.get<std::string>());
                        }
                    }
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[llmoo video] Warning: failed to parse --chunk-prompts-json '%s': %s\n",
                             chunk_prompts_json_path.c_str(), ex.what());
            }
        }
    }
    req.chunk_prompts = chunk_prompts;

    // Resolve exact aligned latent grid dimensions for init-frame encoding
    const auto& aspec = pipeline.arch_spec();
    const int align_h = std::max(1, aspec.vae_stride_h * aspec.patch_h);
    const int align_w = std::max(1, aspec.vae_stride_w * aspec.patch_w);
    const int out_w_a = std::max(align_w, ((width + align_w / 2) / align_w) * align_w);
    const int out_h_a = std::max(align_h, ((height + align_h / 2) / align_h) * align_h);

    if (!init_noise_lat_path.empty()) {
        if (!llmoo::VideoPipeline::load_latent_slice_file(init_noise_lat_path, req.init_noise_latent, nullptr, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to load --init-noise '%s': %s\n", init_noise_lat_path.c_str(), err.c_str());
            return 1;
        }
    }

    if (!init_first_lat_path.empty()) {
        if (!llmoo::VideoPipeline::load_latent_slice_file(init_first_lat_path, req.init_first_latent, nullptr, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to load --init-first-latent '%s': %s\n", init_first_lat_path.c_str(), err.c_str());
            return 1;
        }
    } else if (!init_first_frame_path.empty()) {
        std::vector<uint8_t> rgb;
        int iw = 0, ih = 0;
        if (!llmoo::VideoPipeline::load_rgb_image_file(init_first_frame_path, rgb, iw, ih, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to load --init-first-frame '%s': %s\n", init_first_frame_path.c_str(), err.c_str());
            return 1;
        }
        if (!pipeline.encode_image_to_latent(rgb, iw, ih, out_w_a, out_h_a, req.init_first_latent, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to encode --init-first-frame '%s': %s\n", init_first_frame_path.c_str(), err.c_str());
            return 1;
        }
    }

    if (!init_last_lat_path.empty()) {
        if (!llmoo::VideoPipeline::load_latent_slice_file(init_last_lat_path, req.init_last_latent, nullptr, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to load --init-last-latent '%s': %s\n", init_last_lat_path.c_str(), err.c_str());
            return 1;
        }
    } else if (!init_last_frame_path.empty()) {
        std::vector<uint8_t> rgb;
        int iw = 0, ih = 0;
        if (!llmoo::VideoPipeline::load_rgb_image_file(init_last_frame_path, rgb, iw, ih, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to load --init-last-frame '%s': %s\n", init_last_frame_path.c_str(), err.c_str());
            return 1;
        }
        if (!pipeline.encode_image_to_latent(rgb, iw, ih, out_w_a, out_h_a, req.init_last_latent, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to encode --init-last-frame '%s': %s\n", init_last_frame_path.c_str(), err.c_str());
            return 1;
        }
    }

    if (verbose) {
        req.on_progress = [](int step, int total, bool skipped, double ms) {
            std::fprintf(stderr, "  [step %2d/%2d] %s %.2f ms\n",
                         step + 1, total, skipped ? "TEACACHE_SKIP" : "DIT_FULL     ", ms);
        };
    }

    llmoo::VideoGenerationResult res;
    if (!pipeline.generate(req, res, &err)) {
        std::fprintf(stderr, "[llmoo video] Generation failed: %s\n", err.c_str());
        return 1;
    }

    if (res.stats.encode_only) {
        std::printf(
            "[llmoo video] ENCODE_ONLY arch=%s l_txt=%d llm_cond=%d lock_first=%d lock_last=%d T5_MS=%.1f EXPORT_COND=%s\n",
            res.stats.arch_name.c_str(),
            res.stats.resolved_text_seq_len,
            res.stats.used_llm_conditioner ? 1 : 0,
            res.stats.used_first_latent_lock ? 1 : 0,
            res.stats.used_last_latent_lock ? 1 : 0,
            res.stats.t5_encode_ms,
            export_cond_path.empty() ? "(memory)" : export_cond_path.c_str());
        return 0;
    }

    if (!save_head_lat_path.empty()) {
        if (!llmoo::VideoPipeline::save_latent_slice_file(save_head_lat_path, res.first_latent_slice,
                                                          res.latent_h, res.latent_w, res.latent_c, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to save --save-head-latent '%s': %s\n", save_head_lat_path.c_str(), err.c_str());
            return 1;
        }
    }
    if (!save_tail_lat_path.empty()) {
        if (!llmoo::VideoPipeline::save_latent_slice_file(save_tail_lat_path, res.last_latent_slice,
                                                          res.latent_h, res.latent_w, res.latent_c, &err)) {
            std::fprintf(stderr, "[llmoo video] Failed to save --save-tail-latent '%s': %s\n", save_tail_lat_path.c_str(), err.c_str());
            return 1;
        }
    }
    if (!save_final_lat_path.empty()) {
        std::ofstream lofs(save_final_lat_path, std::ios::binary);
        if (!lofs || !lofs.write(reinterpret_cast<const char*>(res.final_latents.data()),
                                 static_cast<std::streamsize>(res.final_latents.size() * sizeof(float)))) {
            std::fprintf(stderr, "[llmoo video] Failed to save --save-final-latent '%s'\n", save_final_lat_path.c_str());
            return 1;
        }
    }

    std::string actual_path;
    std::string save_status;
    if (!llmoo::media::save_video_file(out_path, res.frames_rgb, res.width, res.height, res.fps,
                                       llmoo::media::VideoFormat::Auto, &actual_path, &save_status)) {
        std::fprintf(stderr, "[llmoo video] Save failed: %s\n", save_status.c_str());
        return 1;
    }

    std::printf(
        "[llmoo video] arch=%s backend=%s size=%dx%d frames=%d fps=%d cfg_b2=%d distilled=%d lock_first=%d lock_last=%d ref_guides=%d per_tok_t=%d l_txt=%d\n"
        "TEACACHE_SKIPPED_STEPS=%d/%d VID_STEPS_PER_SEC=%.2f VID_FPS=%.2f "
        "T5_MS=%.1f DIT_MS=%.1f VAE_MS=%.1f TOTAL_MS=%.1f OUTPUT=%s (%s)\n",
        res.stats.arch_name.c_str(), res.stats.backend_name.c_str(),
        res.width, res.height, res.num_frames, res.fps,
        res.stats.used_cfg_batch2 ? 1 : 0, res.stats.used_distilled_sched ? 1 : 0,
        res.stats.used_first_latent_lock ? 1 : 0, res.stats.used_last_latent_lock ? 1 : 0,
        res.stats.num_reference_guides, res.stats.used_per_token_cond_t ? 1 : 0,
        res.stats.resolved_text_seq_len,
        res.stats.teacache_skipped_steps, res.stats.total_steps,
        res.stats.vid_steps_per_sec, res.stats.vid_fps,
        res.stats.t5_encode_ms, res.stats.dit_denoise_ms, res.stats.vae_decode_ms, res.stats.total_ms,
        actual_path.c_str(), save_status.c_str());
    return 0;
}

int cmd_tts(int argc, char* argv[], int start_idx) {
    std::string model_path;
    std::string vocoder_path;
    std::string encoder_plugin;
    std::string decoder_plugin;
    std::string text;
    std::string out_path             = "out.wav";
    std::string voice_preset         = "linxuan";
    std::string speaker_profile_path;
    std::string save_profile_path;
    std::string ref_wav_path;
    std::string voice_prompt;
    std::string preferred_backend;
    float       temp                 = 0.35f;
    int         top_k                = 40;
    float       top_p                = 0.90f;
    float       repeat_penalty       = 1.10f;
    uint64_t    seed                 = 42;
    float       speed                = 1.0f;
    int         max_tokens           = 1500;
    int         max_ctx              = 4096;
    bool        no_speaker           = false;
    bool        list_presets         = false;
    bool        verbose              = false;

    auto print_tts_help = []() {
        std::printf(
            "USAGE:\n"
            "  llmoo tts --model <outetts.gguf> --vocoder <wavtokenizer.gguf> --text \"...\" --out <out.wav> [options]\n"
            "\n"
            "OPTIONS:\n"
            "  -m, --model <path>              OuteTTS-0.3-500M GGUF LLM checkpoint\n"
            "  --vocoder <path>                WavTokenizer-Large-75-F16.gguf neural vocoder\n"
            "  --encoder-plugin <id|so>        Optional text-encoder codec plugin ID or .so/.dylib path\n"
            "  --decoder-plugin <id|so>        Optional vocoder decoder codec plugin ID or .so/.dylib path\n"
            "  --text, -p, --prompt <text>     Text to synthesize (Chinese / English)\n"
            "  --out, -o, --output <path>      Output 24 kHz PCM16 WAV file (default: out.wav)\n"
            "  --temp, --temperature <float>   Sampling temperature (default: 0.35)\n"
            "  --top-k <N>                     Top-K sampling (default: 40)\n"
            "  --top-p <float>                 Nucleus top-p sampling (default: 0.90)\n"
            "  --repeat-penalty <float>        Repetition penalty (default: 1.10)\n"
            "  --seed <N>                      Deterministic seed for synthesis & voice gacha (default: 42)\n"
            "  --speed <float>                 Speaking speed multiplier (default: 1.0)\n"
            "  --max-tokens <N>                Max audio code tokens (default: 1500 = 20s)\n"
            "  --backend <name>                Compute backend (rocm|mlx|cuda|cpu|auto)\n"
            "  --voice <preset>                Built-in Chinese drama voice preset (linxuan|shifu|wangmeifeng|\n"
            "                                  suqingxue|suzhennan|zhaomingcheng|yanqingcheng|crowd)\n"
            "  --speaker-profile <json>        Load persistent SpeakerProfile JSON for locked character voice\n"
            "  --ref-wav <wav>                 Extract SpeakerProfile from uploaded WAV audio (voice cloning)\n"
            "  --voice-prompt <desc>           Prompt-driven voice gacha sampling (uses --seed and --temp)\n"
            "  --save-speaker-profile <json>   Save active/extracted/gacha SpeakerProfile JSON for reuse\n"
            "  --no-speaker                    Disable speaker conditioning (zero-shot LLM voice)\n"
            "  --list-presets                  List all built-in character voice presets and exit\n"
            "  -v, --verbose                   Print detailed TTS stats\n");
    };

    for (int i = start_idx; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[llmoo tts] Missing argument after %s\n", flag);
                return {};
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_tts_help();
            return 0;
        } else if (arg == "--list-presets") {
            list_presets = true;
        } else if (arg == "-m" || arg == "--model") {
            model_path = need(arg.c_str());
        } else if (arg == "--vocoder") {
            vocoder_path = need("--vocoder");
        } else if (arg == "--encoder-plugin") {
            encoder_plugin = need("--encoder-plugin");
        } else if (arg == "--decoder-plugin") {
            decoder_plugin = need("--decoder-plugin");
        } else if (arg == "--text" || arg == "-p" || arg == "--prompt") {
            text = need(arg.c_str());
        } else if (arg == "--out" || arg == "-o" || arg == "--output") {
            out_path = need(arg.c_str());
        } else if (arg == "--temp" || arg == "--temperature") {
            temp = static_cast<float>(std::atof(need(arg.c_str()).c_str()));
        } else if (arg == "--top-k") {
            top_k = std::max(1, std::atoi(need("--top-k").c_str()));
        } else if (arg == "--top-p") {
            top_p = static_cast<float>(std::atof(need("--top-p").c_str()));
        } else if (arg == "--repeat-penalty" || arg == "--repetition-penalty") {
            repeat_penalty = static_cast<float>(std::atof(need(arg.c_str()).c_str()));
        } else if (arg == "--seed") {
            seed = static_cast<uint64_t>(std::strtoull(need("--seed").c_str(), nullptr, 10));
        } else if (arg == "--speed") {
            speed = static_cast<float>(std::atof(need("--speed").c_str()));
        } else if (arg == "--max-tokens" || arg == "-n") {
            max_tokens = std::max(32, std::atoi(need(arg.c_str()).c_str()));
        } else if (arg == "--ctx" || arg == "-c") {
            max_ctx = std::max(1024, std::atoi(need(arg.c_str()).c_str()));
        } else if (arg == "--backend") {
            preferred_backend = need("--backend");
        } else if (arg == "--voice") {
            voice_preset = need("--voice");
        } else if (arg == "--speaker-profile") {
            speaker_profile_path = need("--speaker-profile");
        } else if (arg == "--ref-wav") {
            ref_wav_path = need("--ref-wav");
        } else if (arg == "--voice-prompt") {
            voice_prompt = need("--voice-prompt");
        } else if (arg == "--save-speaker-profile") {
            save_profile_path = need("--save-speaker-profile");
        } else if (arg == "--no-speaker") {
            no_speaker = true;
        } else if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        } else if (!arg.empty() && arg[0] != '-' && text.empty()) {
            text = arg;
        }
    }

    if (list_presets) {
        for (const auto& name : llmoo::media::SpeakerProfile::builtin_preset_names()) {
            llmoo::media::SpeakerProfile sp;
            if (llmoo::media::SpeakerProfile::get_builtin_preset(name, sp)) {
                std::printf("  %-14s [%s] f0=%.0fHz pitch=%+.1fst rate=%.2fx  %s (%s)\n",
                            sp.profile_id.c_str(), sp.gender.c_str(), sp.f0_mean_hz,
                            sp.pitch_semitones, sp.speaking_rate, sp.name.c_str(), sp.description.c_str());
            }
        }
        return 0;
    }

    // Resolve SpeakerProfile priority: --speaker-profile > --ref-wav > --voice-prompt > --voice preset
    std::string err;
    llmoo::media::SpeakerProfile profile;
    if (!no_speaker) {
        if (!speaker_profile_path.empty()) {
            if (!llmoo::media::SpeakerProfile::load_file(speaker_profile_path, profile, &err)) {
                std::fprintf(stderr, "[llmoo tts] Failed to load --speaker-profile '%s': %s\n",
                             speaker_profile_path.c_str(), err.c_str());
                return 1;
            }
        } else if (!ref_wav_path.empty()) {
            if (!llmoo::media::OuteTtsPipeline::extract_speaker_profile_from_wav_file(ref_wav_path, profile, voice_preset, &err)) {
                std::fprintf(stderr, "[llmoo tts] Failed to extract profile from --ref-wav '%s': %s\n",
                             ref_wav_path.c_str(), err.c_str());
                return 1;
            }
        } else if (!voice_prompt.empty()) {
            profile = llmoo::media::OuteTtsPipeline::sample_speaker_profile_from_prompt(voice_prompt, seed, temp);
        } else {
            if (!llmoo::media::SpeakerProfile::get_builtin_preset(voice_preset, profile)) {
                profile = llmoo::media::OuteTtsPipeline::sample_speaker_profile_from_prompt(voice_preset, seed, temp);
            }
        }
    }

    if (!save_profile_path.empty()) {
        if (!profile.save_file(save_profile_path, &err)) {
            std::fprintf(stderr, "[llmoo tts] Failed to save --save-speaker-profile '%s': %s\n",
                         save_profile_path.c_str(), err.c_str());
            return 1;
        }
        if (verbose || text.empty()) {
            std::printf("[llmoo tts] Saved SpeakerProfile id=%s gender=%s f0=%.1fHz pitch=%+.2fst -> %s\n",
                        profile.profile_id.c_str(), profile.gender.c_str(), profile.f0_mean_hz,
                        profile.pitch_semitones, save_profile_path.c_str());
        }
        if (text.empty()) return 0; // profile-only extraction / gacha mode
    }

    if (text.empty()) {
        std::fprintf(stderr, "[llmoo tts] Provide --text \"...\" (or --save-speaker-profile for profile-only mode)\n");
        print_tts_help();
        return 1;
    }
    if (model_path.empty() || vocoder_path.empty()) {
        std::fprintf(stderr, "[llmoo tts] Both --model <outetts.gguf> and --vocoder <wavtokenizer.gguf> are required\n");
        print_tts_help();
        return 1;
    }

    apply_backend_env(preferred_backend);
    llmoo::media::OuteTtsPipeline tts;
    if (!encoder_plugin.empty()) tts.set_encoder_plugin(encoder_plugin);
    if (!decoder_plugin.empty()) tts.set_decoder_plugin(decoder_plugin);
    if (!tts.init_llm(model_path, max_ctx, preferred_backend, &err)) {
        std::fprintf(stderr, "[llmoo tts] Failed to initialize OuteTTS LLM: %s\n", err.c_str());
        return 1;
    }
    if (!tts.init_vocoder(vocoder_path, &err)) {
        std::fprintf(stderr, "[llmoo tts] Failed to initialize WavTokenizer vocoder: %s\n", err.c_str());
        return 1;
    }

    llmoo::media::TtsSynthesisRequest req;
    req.text                = text;
    req.speaker             = profile;
    req.use_speaker_profile = !no_speaker;
    req.temperature         = temp;
    req.top_k               = top_k;
    req.top_p               = top_p;
    req.repetition_penalty  = repeat_penalty;
    req.seed                = seed;
    req.max_audio_tokens    = max_tokens;
    req.speed               = speed;

    llmoo::media::TtsSynthesisResult res;
    if (!tts.synthesize(req, res, &err)) {
        std::fprintf(stderr, "[llmoo tts] Synthesis failed: %s\n", err.c_str());
        return 1;
    }

    {
        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "[llmoo tts] Failed to open output WAV for writing: %s\n", out_path.c_str());
            return 1;
        }
        ofs.write(res.wav_bytes.data(), static_cast<std::streamsize>(res.wav_bytes.size()));
    }

    const double dec_tps = (res.stats.llm_decode_ms > 0.0)
                               ? (static_cast<double>(res.stats.generated_tokens) * 1000.0 / res.stats.llm_decode_ms)
                               : 0.0;
    std::printf(
        "[llmoo tts] backend=%s profile=%s sr=%d codes=%d dur=%.2fs rms=%.4f peak=%.4f\n"
        "TTS_LLM_PREFILL_MS=%.1f TTS_LLM_DECODE_MS=%.1f TTS_DECODE_TPS=%.1f "
        "TTS_VOCODER_MS=%.1f TTS_TOTAL_MS=%.1f TTS_RTF=%.3f OUTPUT=%s\n",
        res.stats.backend_name.c_str(),
        no_speaker ? "none" : profile.profile_id.c_str(),
        res.sample_rate, res.stats.audio_codes_count, res.stats.audio_duration_sec,
        res.stats.rms, res.stats.peak,
        res.stats.llm_prefill_ms, res.stats.llm_decode_ms, dec_tps,
        res.stats.vocoder_ms, res.stats.total_ms, res.stats.rtf, out_path.c_str());
    return 0;
}

int cmd_ltx25(int argc, char* argv[], int start_idx) {
    llmoo::Ltx25ModelPaths paths;
    std::string manifest_path;
    std::string preferred_backend;
    std::string combined_mp4;
    std::string out_timings_json;
    int carry_px = 17;
    int blend_px = 17;

    auto need = [&](const char* opt, int& i) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "[llmoo ltx25] Missing argument for %s\n", opt);
            std::exit(1);
        }
        return argv[++i];
    };
    for (int i = start_idx; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dit" || a == "-m") paths.dit_path = need(a.c_str(), i);
        else if (a == "--vae") paths.video_vae_path = need(a.c_str(), i);
        else if (a == "--upsampler") paths.upsampler_path = need(a.c_str(), i);
        else if (a == "--audio-vae") paths.audio_vae_path = need(a.c_str(), i);
        else if (a == "--text-encoder") paths.text_encoder_path = need(a.c_str(), i);
        else if (a == "--manifest") manifest_path = need(a.c_str(), i);
        else if (a == "--backend") preferred_backend = need(a.c_str(), i);
        else if (a == "--out-mp4") combined_mp4 = need(a.c_str(), i);
        else if (a == "--timings-json") out_timings_json = need(a.c_str(), i);
        else if (a == "--carry-px") carry_px = std::atoi(need(a.c_str(), i).c_str());
        else if (a == "--blend-px") blend_px = std::atoi(need(a.c_str(), i).c_str());
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: llmoo ltx25 --dit <path> --vae <path> [--upsampler <path>] --manifest <chain.json> [--out-mp4 <path>] [--timings-json <path>]\n");
            return 0;
        }
    }
    if (paths.dit_path.empty() || manifest_path.empty()) {
        std::fprintf(stderr, "[llmoo ltx25] Required: --dit <path> and --manifest <chain.json>\n");
        return 1;
    }

    std::ifstream mfs(manifest_path);
    if (!mfs) {
        std::fprintf(stderr, "[llmoo ltx25] Cannot open manifest: %s\n", manifest_path.c_str());
        return 1;
    }
    nlohmann::json mj = nlohmann::json::parse(mfs);
    if (mj.contains("carry_video_px")) carry_px = mj["carry_video_px"].get<int>();
    if (mj.contains("blend_frames"))   blend_px = mj["blend_frames"].get<int>();
    if (combined_mp4.empty() && mj.contains("combined_mp4")) combined_mp4 = mj["combined_mp4"].get<std::string>();

    std::vector<llmoo::Ltx25ClipConfig> clips;
    for (const auto& cj : mj.at("clips")) {
        llmoo::Ltx25ClipConfig c;
        c.clip_name = cj.value("clip_name", "clip");
        c.prompt    = cj.value("prompt", "");
        c.seed      = cj.value("seed", static_cast<uint64_t>(1017));
        c.width     = cj.value("width", 768);
        c.height    = cj.value("height", 448);
        c.num_frames = cj.value("num_frames", 209);
        c.fps       = cj.value("fps", 24.0f);
        c.two_stage = cj.value("two_stage", true);
        c.temperature = cj.value("temperature", 0.0f);
        c.l_txt     = cj.value("l_txt", 1024);
        c.video_context_f32        = cj.value("video_context_f32", "");
        c.audio_context_f32        = cj.value("audio_context_f32", "");
        c.stage1_zT_video_ncthw_f32 = cj.value("stage1_zT_video_ncthw_f32", "");
        c.stage1_zT_audio_f32       = cj.value("stage1_zT_audio_f32", "");
        c.stage2_zT_video_ncthw_f32 = cj.value("stage2_zT_video_ncthw_f32", "");
        c.stage2_zT_audio_f32       = cj.value("stage2_zT_audio_f32", "");
        c.stage2_eps_video_ncthw_f32 = cj.value("stage2_eps_video_ncthw_f32", "");
        c.stage2_eps_audio_f32       = cj.value("stage2_eps_audio_f32", "");
        c.out_dir   = cj.value("out_dir", "");
        c.out_mp4   = cj.value("out_mp4", "");
        c.dump_stage1_mp4 = cj.value("dump_stage1_mp4", true);
        c.dump_latents    = cj.value("dump_latents", true);
        clips.push_back(std::move(c));
    }

    llmoo::Ltx25Pipeline pipe;
    std::string err;
    if (!pipe.init(paths, preferred_backend, &err)) {
        std::fprintf(stderr, "[llmoo ltx25] init failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<llmoo::Ltx25ClipTimings> timings;
    if (!pipe.generate_chain(clips, carry_px, blend_px, combined_mp4, timings, &err)) {
        std::fprintf(stderr, "[llmoo ltx25] generate_chain failed: %s\n", err.c_str());
        return 1;
    }

    if (!out_timings_json.empty()) {
        nlohmann::json tj;
        tj["backend"] = pipe.backend_name();
        tj["clips"] = nlohmann::json::array();
        for (size_t i = 0; i < timings.size(); ++i) {
            const auto& t = timings[i];
            tj["clips"].push_back({
                {"clip_name", clips[i].clip_name},
                {"stage1_sec", t.stage1_sec},
                {"upsample_sec", t.upsample_sec},
                {"stage2_sec", t.stage2_sec},
                {"vae_decode_sec", t.vae_decode_sec},
                {"encode_mp4_sec", t.encode_mp4_sec},
                {"total_sec", t.total_sec},
                {"vram_alloc_gb", t.vram_alloc_gb},
                {"vram_free_gb", t.vram_free_gb},
            });
        }
        std::ofstream tfs(out_timings_json);
        tfs << tj.dump(2) << "\n";
    }
    return 0;
}

int cmd_minimax_h3(int argc, char* argv[], int start_idx) {
    llmoo::MiniMaxH3ModelPaths paths;
    std::string manifest_path;
    std::string preferred_backend;
    std::string combined_mp4;
    std::string out_timings_json;

    auto need = [&](const char* opt, int& i) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "[llmoo minimax_h3] Missing argument for %s\n", opt);
            std::exit(1);
        }
        return argv[++i];
    };
    for (int i = start_idx; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dit" || a == "-m") paths.dit_path = need(a.c_str(), i);
        else if (a == "--lora") paths.lora_path = need(a.c_str(), i);
        else if (a == "--lora-strength") paths.lora_strength = std::strtof(need(a.c_str(), i).c_str(), nullptr);
        else if (a == "--video-vae" || a == "--vae") paths.video_vae_path = need(a.c_str(), i);
        else if (a == "--audio-vae") paths.audio_vae_path = need(a.c_str(), i);
        else if (a == "--manifest") manifest_path = need(a.c_str(), i);
        else if (a == "--backend") preferred_backend = need(a.c_str(), i);
        else if (a == "--out-mp4") combined_mp4 = need(a.c_str(), i);
        else if (a == "--timings-json") out_timings_json = need(a.c_str(), i);
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: llmoo minimax_h3 --dit <path> [--lora <path> --lora-strength 1.0] --video-vae <path> --audio-vae <path> --manifest <chain.json> [--out-mp4 <path>] [--timings-json <path>]\n");
            return 0;
        }
    }
    if (paths.dit_path.empty() || manifest_path.empty()) {
        std::fprintf(stderr, "[llmoo minimax_h3] Required: --dit <path> and --manifest <chain.json>\n");
        return 1;
    }

    std::ifstream mfs(manifest_path);
    if (!mfs) {
        std::fprintf(stderr, "[llmoo minimax_h3] Cannot open manifest: %s\n", manifest_path.c_str());
        return 1;
    }
    nlohmann::json mj = nlohmann::json::parse(mfs);
    if (combined_mp4.empty() && mj.contains("combined_mp4")) {
        combined_mp4 = mj["combined_mp4"].get<std::string>();
    }
    if (out_timings_json.empty() && mj.contains("timings_json")) {
        out_timings_json = mj["timings_json"].get<std::string>();
    }
    if (paths.lora_path.empty() && mj.contains("lora_path")) {
        paths.lora_path = mj["lora_path"].get<std::string>();
    }
    if (mj.contains("lora_strength")) {
        paths.lora_strength = mj["lora_strength"].get<float>();
    }

    std::vector<llmoo::MiniMaxH3ClipConfig> clips;
    for (const auto& cj : mj.at("clips")) {
        llmoo::MiniMaxH3ClipConfig c;
        c.clip_name             = cj.value("clip_name", "clip");
        c.out_dir               = cj.value("out_dir", "");
        c.width                 = cj.value("width", 768);
        c.height                = cj.value("height", 448);
        c.num_frames            = cj.value("num_frames", 124);
        c.fps                   = cj.value("fps", 24);
        c.steps                 = cj.value("steps", 4);
        c.sampler               = cj.value("sampler", "res_multistep");
        c.seed                  = cj.value("seed", static_cast<uint64_t>(1017));
        c.sigma_shift_video     = cj.value("sigma_shift_video", 12.0f);
        c.sigma_shift_audio     = cj.value("sigma_shift_audio", 3.0f);
        c.audio_scale           = cj.value("audio_scale", 4.0f);
        c.visual_cond_noise_aug = cj.value("visual_cond_noise_aug", 0.999f);
        if (cj.contains("sigmas") && cj["sigmas"].is_array()) {
            for (const auto& sv : cj["sigmas"]) c.sigmas.push_back(sv.get<float>());
        }
        c.cond_raw_f32          = cj.value("cond_raw_f32", "");
        c.token_tags_i32        = cj.value("token_tags_i32", "");
        c.init_noise_video_f32  = cj.value("init_noise_video_f32", "");
        c.init_noise_audio_f32  = cj.value("init_noise_audio_f32", "");
        c.keyframe_latent_f32   = cj.value("keyframe_latent_f32", "");
        c.chain_from_prev_tail  = cj.value("chain_from_prev_tail", false);
        c.dump_latents          = cj.value("dump_latents", true);
        clips.push_back(std::move(c));
    }

    llmoo::MiniMaxH3Pipeline pipe;
    std::string err;
    if (!pipe.init(paths, preferred_backend, &err)) {
        std::fprintf(stderr, "[llmoo minimax_h3] init failed: %s\n", err.c_str());
        return 1;
    }
    if (!pipe.generate_chain(clips, combined_mp4, out_timings_json, &err)) {
        std::fprintf(stderr, "[llmoo minimax_h3] generate_chain failed: %s\n", err.c_str());
        return 1;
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
    if (std::strcmp(cmd, "compile") == 0) {
        return cmd_compile(argc, argv, 2);
    }
    if (std::strcmp(cmd, "info") == 0) {
        return cmd_info(argc, argv, 2);
    }
    if (std::strcmp(cmd, "stress") == 0) {
        return cmd_stress(argc, argv, 2);
    }
    if (std::strcmp(cmd, "slave") == 0) {
        return cmd_slave(argc, argv, 2);
    }
    if (std::strcmp(cmd, "mcp-opt") == 0) {
        return cmd_mcp_opt(argc, argv, 2);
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
    if (std::strcmp(cmd, "video") == 0) {
        return cmd_video(argc, argv, 2);
    }
    if (std::strcmp(cmd, "ltx25") == 0) {
        return cmd_ltx25(argc, argv, 2);
    }
    if (std::strcmp(cmd, "minimax_h3") == 0 || std::strcmp(cmd, "minimax-h3") == 0 || std::strcmp(cmd, "h3") == 0) {
        return cmd_minimax_h3(argc, argv, 2);
    }
    if (std::strcmp(cmd, "tts") == 0) {
        return cmd_tts(argc, argv, 2);
    }
    if (std::strcmp(cmd, "inspect") == 0) {
        return cmd_inspect(argc, argv, 2);
    }

    // Default: direct execution (supports `#!llmoo` / `#!/usr/bin/env llmoo` shebang scripts & model paths)
    return cmd_run(argc, argv, 1);
}
