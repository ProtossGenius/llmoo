#include "llmoo/server/remote_client.hpp"
#include "llmoo/core/json.hpp"
#include "llmoo/media/image_io.hpp"

#ifndef __EMSCRIPTEN__
#include "httplib.h"
#endif

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifndef _WIN32
#include <csignal>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <crt_externs.h>
#endif

namespace llmoo {

namespace {

std::string expand_tilde(const std::string& p) {
    if (p.empty() || p[0] != '~') return p;
    if (p.size() == 1 || p[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home && home[0] != '\0') {
            return std::string(home) + p.substr(1);
        }
    }
    return p;
}

bool is_local_pid_alive(int64_t pid) {
    if (pid <= 0) return false;
#ifndef _WIN32
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno != ESRCH;
#else
    return true;
#endif
}

std::string encode_f32_b64(const std::vector<float>& vals) {
    if (vals.empty()) return {};
    std::string raw(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
    return media::base64_encode(raw);
}

bool decode_f32_b64(const std::string& b64, std::vector<float>& out) {
    out.clear();
    if (b64.empty()) return true;
    std::string raw;
    if (!media::base64_decode(b64, raw)) return false;
    if ((raw.size() % sizeof(float)) != 0) return false;
    out.resize(raw.size() / sizeof(float));
    if (!out.empty()) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    return true;
}

} // namespace

std::string default_llmoo_home() {
    if (const char* env = std::getenv("LLMOO_HOME"); env && env[0] != '\0') {
        return expand_tilde(env);
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (std::filesystem::path(home) / ".llmoo").string();
    }
    return ".llmoo";
}

std::string server_registry_path() {
    return (std::filesystem::path(default_llmoo_home()) / "server.json").string();
}

bool write_server_registry(const ServerRegistryInfo& info, const std::string& path_in) {
    namespace fs = std::filesystem;
    const std::string target = path_in.empty() ? server_registry_path() : path_in;
    std::error_code ec;
    fs::path tp(target);
    if (tp.has_parent_path() && !tp.parent_path().empty()) {
        fs::create_directories(tp.parent_path(), ec);
    }

    int64_t pid = info.pid;
#ifndef _WIN32
    if (pid <= 0) pid = static_cast<int64_t>(::getpid());
#endif
    const std::string tmp_path = target + ".tmp." + std::to_string(pid);
    std::ostringstream os;
    os << "{\n"
       << "  \"pid\": " << pid << ",\n"
       << "  \"host\": " << json_quote(info.host) << ",\n"
       << "  \"port\": " << info.port << ",\n"
       << "  \"url\": " << json_quote(info.url) << ",\n"
       << "  \"backend\": " << json_quote(info.backend) << ",\n"
       << "  \"ttl_seconds\": " << info.ttl_seconds << ",\n"
       << "  \"started_at\": " << info.started_at << "\n"
       << "}\n";

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        const std::string data = os.str();
        ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
        ofs.flush();
        if (!ofs.good()) return false;
    }

    fs::rename(tmp_path, target, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return false;
    }
    return true;
}

bool read_server_registry(ServerRegistryInfo& out, const std::string& path_in) {
    out = ServerRegistryInfo{};
    const std::string target = path_in.empty() ? server_registry_path() : path_in;
    std::ifstream ifs(target, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    try {
        JsonValue j = JsonValue::parse(ss.str());
        if (!j.is_object()) return false;
        out.pid         = j["pid"].as_int(0);
        out.host        = j["host"].as_string();
        out.port        = static_cast<int>(j["port"].as_int(0));
        out.url         = j["url"].as_string();
        out.backend     = j["backend"].as_string();
        out.ttl_seconds = static_cast<int>(j["ttl_seconds"].as_int(900));
        out.started_at  = j["started_at"].as_int(0);
        if (out.url.empty() && !out.host.empty() && out.port > 0) {
            const std::string connect_host = (out.host == "0.0.0.0" || out.host == "::") ? "127.0.0.1" : out.host;
            out.url = "http://" + connect_host + ":" + std::to_string(out.port);
        }
        return !out.url.empty() && out.port > 0;
    } catch (...) {
        return false;
    }
}

void remove_server_registry(int64_t expected_pid, const std::string& path_in) {
    namespace fs = std::filesystem;
    const std::string target = path_in.empty() ? server_registry_path() : path_in;
    if (expected_pid > 0) {
        ServerRegistryInfo cur;
        if (read_server_registry(cur, target) && cur.pid > 0 && cur.pid != expected_pid) {
            return; // Another server instance took over the registry file
        }
    }
    std::error_code ec;
    fs::remove(target, ec);
}

bool parse_http_url(const std::string& url, std::string& out_host, int& out_port) {
    out_host.clear();
    out_port = 80;
    if (url.empty()) return false;
    std::string s = url;
    if (s.rfind("http://", 0) == 0) {
        s = s.substr(7);
        out_port = 80;
    } else if (s.rfind("https://", 0) == 0) {
        s = s.substr(8);
        out_port = 443;
    }
    const size_t slash = s.find('/');
    if (slash != std::string::npos) {
        s = s.substr(0, slash);
    }
    if (s.empty()) return false;

    if (s.front() == '[') {
        const size_t rb = s.find(']');
        if (rb == std::string::npos) return false;
        out_host = s.substr(1, rb - 1);
        if (rb + 1 < s.size() && s[rb + 1] == ':') {
            out_port = std::atoi(s.substr(rb + 2).c_str());
        }
    } else {
        const size_t colon = s.rfind(':');
        if (colon != std::string::npos) {
            out_host = s.substr(0, colon);
            out_port = std::atoi(s.substr(colon + 1).c_str());
        } else {
            out_host = s;
        }
    }
    if (out_host == "0.0.0.0" || out_host == "::") out_host = "127.0.0.1";
    return !out_host.empty() && out_port > 0 && out_port <= 65535;
}

std::string discover_running_server_url(const std::string& override_url) {
    if (!override_url.empty()) return override_url;
    const std::string proc_url = get_server_proxy_url();
    if (!proc_url.empty()) return proc_url;
    if (const char* env_url = std::getenv("LLMOO_SERVER_URL"); env_url && env_url[0] != '\0') {
        return std::string(env_url);
    }
    ServerRegistryInfo reg;
    if (read_server_registry(reg)) {
        if (reg.pid > 0 && !is_local_pid_alive(reg.pid)) {
            return {};
        }
        return reg.url;
    }
    return {};
}

std::string canonicalize_model_path(const std::string& path) {
    if (path.empty()) return {};
    namespace fs = std::filesystem;
    std::string expanded = expand_tilde(path);
    std::error_code ec;
    fs::path p(expanded);
    fs::path wc = fs::weakly_canonical(p, ec);
    if (!ec && !wc.empty()) {
        return wc.string();
    }
    fs::path ab = fs::absolute(p, ec);
    if (!ec && !ab.empty()) {
        return ab.lexically_normal().string();
    }
    return p.lexically_normal().string();
}

std::string current_process_cmdline() {
#ifdef __APPLE__
    int*    argcp = _NSGetArgc();
    char*** argvp = _NSGetArgv();
    if (argcp && argvp && *argcp > 0 && *argvp) {
        std::string out;
        int n = std::min(*argcp, 6);
        for (int i = 0; i < n; ++i) {
            if (!(*argvp)[i]) continue;
            if (!out.empty()) out += ' ';
            if (i == 0) {
                std::filesystem::path p((*argvp)[i]);
                out += p.filename().string();
            } else {
                out += (*argvp)[i];
            }
        }
        if (out.size() > 160) out.resize(160);
        return out;
    }
#elif defined(__linux__)
    std::ifstream ifs("/proc/self/cmdline", std::ios::binary);
    if (ifs.is_open()) {
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::string out;
        size_t pos = 0;
        int idx = 0;
        while (pos < raw.size() && idx < 6) {
            size_t nul = raw.find('\0', pos);
            std::string arg = (nul == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nul - pos);
            if (!arg.empty()) {
                if (!out.empty()) out += ' ';
                out += (idx == 0) ? std::filesystem::path(arg).filename().string() : arg;
                ++idx;
            }
            if (nul == std::string::npos) break;
            pos = nul + 1;
        }
        if (out.size() > 160) out.resize(160);
        if (!out.empty()) return out;
    }
#endif
    return "llmoo-client";
}

#ifndef __EMSCRIPTEN__

RemoteModelClient::~RemoteModelClient() {
    release();
}

bool RemoteModelClient::acquire(const std::string& server_url,
                                const std::string& model_path,
                                const std::string& oom_path,
                                int                max_ctx,
                                bool               use_mtp,
                                int                n_drafts,
                                ModelConfig&       out_cfg,
                                std::string*       out_err) {
    release();
    std::string host;
    int port = 0;
    if (!parse_http_url(server_url, host, port)) {
        if (out_err) *out_err = "Invalid server URL: " + server_url;
        return false;
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(1, 0);
    cli.set_read_timeout(600, 0);
    cli.set_write_timeout(30, 0);

    int64_t pid = 0;
#ifndef _WIN32
    pid = static_cast<int64_t>(::getpid());
#endif

    const std::string canon_model = canonicalize_model_path(model_path);
    const std::string canon_oom   = oom_path.empty() ? std::string() : canonicalize_model_path(oom_path);

    std::ostringstream req_os;
    req_os << "{"
           << "\"model_path\":" << json_quote(canon_model)
           << ",\"oom_path\":" << json_quote(canon_oom)
           << ",\"max_ctx\":" << max_ctx
           << ",\"client_pid\":" << pid
           << ",\"client_cmd\":" << json_quote(current_process_cmdline())
           << ",\"use_mtp\":" << (use_mtp ? "true" : "false")
           << ",\"n_drafts\":" << n_drafts
           << "}";

    auto res = cli.Post("/api/v1/sessions/acquire", req_os.str(), "application/json");
    if (!res) {
        if (out_err) *out_err = "Failed to connect to llmoo_server at " + server_url;
        return false;
    }
    if (res->status != 200) {
        if (out_err) *out_err = "Server rejected session acquire (HTTP " + std::to_string(res->status) + "): " + res->body;
        return false;
    }

    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j.is_object() || !j["ok"].as_bool(false) || j["session_id"].as_string().empty()) {
            if (out_err) *out_err = "Invalid acquire response from llmoo_server";
            return false;
        }
        server_url_   = server_url;
        host_         = host;
        port_         = port;
        session_id_   = j["session_id"].as_string();
        model_id_     = j["model_id"].as_string();
        reused_       = j["reused"].as_bool(false);
        backend_name_ = j["backend"].as_string();
        if (backend_name_.empty()) backend_name_ = "REMOTE";
        has_mtp_      = j["has_mtp"].as_bool(false);
        vocab_size_   = static_cast<int>(j["vocab_size"].as_int(0));
        weight_bytes_ = static_cast<size_t>(std::max<int64_t>(0, j["weight_bytes"].as_int(0)));
        cache_bytes_  = static_cast<size_t>(std::max<int64_t>(0, j["cache_bytes"].as_int(0)));
        ttl_seconds_  = static_cast<int>(j["ttl_seconds"].as_int(900));

        out_cfg.clear();
        const std::string cfg_json = j["config_json"].as_string();
        if (!cfg_json.empty()) {
            out_cfg = ModelConfig::parse_json(cfg_json);
        }
        if (out_cfg.arch.empty() && !j["arch"].as_string().empty()) {
            out_cfg.arch = j["arch"].as_string();
            out_cfg.set("arch", out_cfg.arch);
        }
        if (!out_cfg.has("n_ctx") && j["n_ctx"].as_int(0) > 0) {
            out_cfg.set("n_ctx", static_cast<int>(j["n_ctx"].as_int(0)));
        }
        if (!out_cfg.has("n_vocab") && vocab_size_ > 0) {
            out_cfg.set("n_vocab", vocab_size_);
        }
        return true;
    } catch (const std::exception& ex) {
        if (out_err) *out_err = std::string("Failed to parse acquire response: ") + ex.what();
        return false;
    }
}

void RemoteModelClient::release() {
    if (session_id_.empty() || host_.empty() || port_ <= 0) {
        session_id_.clear();
        return;
    }
    const std::string sid = session_id_;
    session_id_.clear();
    try {
        httplib::Client cli(host_, port_);
        cli.set_connection_timeout(1, 0);
        cli.set_read_timeout(3, 0);
        cli.set_write_timeout(3, 0);
        std::string body = "{\"session_id\":" + json_quote(sid) + "}";
        (void)cli.Post("/api/v1/sessions/release", body, "application/json");
    } catch (...) {
    }
    {
        std::lock_guard<std::mutex> lk(tok_cache_mu_);
        tok_piece_cache_.clear();
    }
}

bool RemoteModelClient::reset_caches() {
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(30, 0);
    std::string body = "{\"session_id\":" + json_quote(session_id_) + ",\"mode\":\"reset_caches\"}";
    auto res = cli.Post("/api/v1/sessions/forward", body, "application/json");
    return res && res->status == 200;
}

bool RemoteModelClient::truncate_caches(int n_past) {
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(30, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"mode\":\"truncate_caches\",\"n_past\":" << n_past << "}";
    auto res = cli.Post("/api/v1/sessions/forward", os.str(), "application/json");
    return res && res->status == 200;
}

bool RemoteModelClient::encode(const std::string& text, std::vector<int32_t>& out_tokens) const {
    out_tokens.clear();
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(60, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"action\":\"encode\",\"text\":" << json_quote(text) << "}";
    auto res = cli.Post("/api/v1/sessions/encode", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j["tokens"].is_array()) return false;
        const auto& arr = j["tokens"].as_array();
        out_tokens.reserve(arr.size());
        for (const auto& item : arr) {
            out_tokens.push_back(static_cast<int32_t>(item.as_int(0)));
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::decode_token(int32_t token_id, std::string& out_piece) const {
    out_piece.clear();
    if (!is_connected()) return false;
    {
        std::lock_guard<std::mutex> lk(tok_cache_mu_);
        auto it = tok_piece_cache_.find(token_id);
        if (it != tok_piece_cache_.end()) {
            out_piece = it->second;
            return true;
        }
    }
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(30, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"action\":\"decode_token\",\"token_id\":" << token_id << "}";
    auto res = cli.Post("/api/v1/sessions/encode", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        out_piece = j["text"].as_string();
        std::lock_guard<std::mutex> lk(tok_cache_mu_);
        tok_piece_cache_[token_id] = out_piece;
        return true;
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::forward_tokens(const std::vector<int32_t>& tokens,
                                       int                         n_past,
                                       std::vector<float>&         out_logits) {
    out_logits.clear();
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"mode\":\"tokens\",\"n_past\":" << n_past << ",\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) os << ',';
        os << tokens[i];
    }
    os << "]}";
    auto res = cli.Post("/api/v1/sessions/forward", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j["ok"].as_bool(false)) return false;
        if (j["logits_f32_b64"].is_string()) {
            return decode_f32_b64(j["logits_f32_b64"].as_string(), out_logits);
        }
        if (j["logits"].is_array()) {
            const auto& arr = j["logits"].as_array();
            out_logits.reserve(arr.size());
            for (const auto& v : arr) out_logits.push_back(static_cast<float>(v.as_double(0.0)));
            return true;
        }
        return false;
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::forward_tokens_greedy(const std::vector<int32_t>& tokens,
                                              int                         n_past,
                                              int32_t&                    out_next_token) {
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"mode\":\"greedy\",\"n_past\":" << n_past << ",\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) os << ',';
        os << tokens[i];
    }
    os << "]}";
    auto res = cli.Post("/api/v1/sessions/forward", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j["ok"].as_bool(false)) return false;
        out_next_token = static_cast<int32_t>(j["next_token"].as_int(0));
        return true;
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::decode_greedy_steps(int32_t               first_token,
                                            int                   n_past,
                                            int                   n_steps,
                                            bool                  stop_on_eos,
                                            std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"mode\":\"decode_greedy_steps\""
       << ",\"first_token\":" << first_token
       << ",\"n_past\":" << n_past
       << ",\"n_steps\":" << n_steps
       << ",\"stop_on_eos\":" << (stop_on_eos ? "true" : "false")
       << "}";
    auto res = cli.Post("/api/v1/sessions/forward", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j["ok"].as_bool(false) || !j["tokens"].is_array()) return false;
        for (const auto& item : j["tokens"].as_array()) {
            out_tokens.push_back(static_cast<int32_t>(item.as_int(0)));
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::forward_batch(const std::vector<float>& inputs,
                                      int                       batch_size,
                                      std::vector<float>&       out_logits) {
    out_logits.clear();
    if (!is_connected()) return false;
    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);
    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"mode\":\"batch\",\"batch_size\":" << batch_size
       << ",\"inputs_f32_b64\":" << json_quote(encode_f32_b64(inputs)) << "}";
    auto res = cli.Post("/api/v1/sessions/forward", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j["ok"].as_bool(false)) return false;
        return decode_f32_b64(j["logits_f32_b64"].as_string(), out_logits);
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::generate(const std::string&    prompt,
                                 float                 temperature,
                                 int                   max_new_tokens,
                                 std::string&          out_text,
                                 std::vector<int32_t>* out_tokens) {
    out_text.clear();
    if (out_tokens) out_tokens->clear();
    if (!is_connected()) return false;

    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);

    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"prompt\":" << json_quote(prompt)
       << ",\"stream\":false"
       << ",\"temperature\":" << temperature
       << ",\"max_new_tokens\":" << max_new_tokens
       << "}";

    auto res = cli.Post("/api/v1/sessions/generate", os.str(), "application/json");
    if (!res || res->status != 200) return false;
    try {
        JsonValue j = JsonValue::parse(res->body);
        if (!j["ok"].as_bool(false)) return false;
        out_text = j["text"].as_string();
        if (out_tokens && j["token_ids"].is_array()) {
            for (const auto& t : j["token_ids"].as_array()) {
                out_tokens->push_back(static_cast<int32_t>(t.as_int(0)));
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool RemoteModelClient::generate_stream(const std::string&         prompt,
                                        const GenerateOptions&     opts,
                                        const TokenStreamCallback& on_token,
                                        GenerateStats&             out_stats) {
    out_stats = GenerateStats{};
    if (!is_connected()) return false;

    httplib::Client cli(host_, port_);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(600, 0);

    std::ostringstream os;
    os << "{\"session_id\":" << json_quote(session_id_)
       << ",\"prompt\":" << json_quote(prompt)
       << ",\"stream\":true"
       << ",\"max_new_tokens\":" << opts.max_new_tokens
       << ",\"temperature\":" << opts.temperature
       << ",\"top_p\":" << opts.top_p
       << ",\"seed\":" << opts.seed
       << ",\"stop_sequences\":[";
    for (size_t i = 0; i < opts.stop_sequences.size(); ++i) {
        if (i > 0) os << ',';
        os << json_quote(opts.stop_sequences[i]);
    }
    os << "]}";

    const std::string req_body = os.str();
    std::string sse_buf;
    bool ok_stream = false;
    bool aborted   = false;

    auto handle_line = [&](const std::string& line) -> bool {
        if (line.rfind("data:", 0) != 0) return true;
        std::string payload = line.substr(5);
        while (!payload.empty() && (payload.front() == ' ' || payload.front() == '\t')) {
            payload.erase(payload.begin());
        }
        if (payload.empty() || payload == "[DONE]") return true;
        try {
            JsonValue ev = JsonValue::parse(payload);
            const std::string type = ev["type"].as_string();
            if (type == "token") {
                const std::string delta = ev["delta"].as_string();
                const int32_t     tid   = static_cast<int32_t>(ev["token_id"].as_int(-1));
                if (on_token && !on_token(delta, tid)) {
                    aborted = true;
                    return false;
                }
            } else if (type == "done") {
                ok_stream = true;
                if (ev["stats"].is_object()) {
                    const auto& st = ev["stats"];
                    out_stats.prompt_tokens     = static_cast<int>(st["prompt_tokens"].as_int(0));
                    out_stats.completion_tokens = static_cast<int>(st["completion_tokens"].as_int(0));
                    out_stats.prefill_ms        = st["prefill_ms"].as_double(0.0);
                    out_stats.decode_ms         = st["decode_ms"].as_double(0.0);
                    out_stats.finish_reason     = st["finish_reason"].as_string();
                    if (out_stats.finish_reason.empty()) out_stats.finish_reason = "stop";
                }
            }
        } catch (...) {
        }
        return true;
    };

    httplib::Request req;
    req.method = "POST";
    req.path   = "/api/v1/sessions/generate";
    req.set_header("Content-Type", "application/json");
    req.body = req_body;
    req.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
        sse_buf.append(data, len);
        size_t pos = 0;
        while (true) {
            size_t nl = sse_buf.find('\n', pos);
            if (nl == std::string::npos) break;
            std::string line = sse_buf.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pos = nl + 1;
            if (!handle_line(line)) return false;
        }
        if (pos > 0) sse_buf.erase(0, pos);
        return true;
    };

    auto res = cli.send(req);
    if (!sse_buf.empty() && !aborted) {
        (void)handle_line(sse_buf);
    }
    return (res && res->status == 200) || ok_stream || aborted;
}

#endif // !__EMSCRIPTEN__

} // namespace llmoo
