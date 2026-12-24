#pragma once

#include "llmoo/core/types.hpp"
#include "llmoo/model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo {

struct ServerRegistryInfo {
    int64_t     pid         = 0;
    std::string host;
    int         port        = 0;
    std::string url;
    std::string backend;
    int         ttl_seconds = 900;
    int64_t     started_at  = 0;
};

// Daemon discovery registry: $LLMOO_HOME/server.json (default ~/.llmoo/server.json)
std::string default_llmoo_home();
std::string server_registry_path();
bool        write_server_registry(const ServerRegistryInfo& info, const std::string& path = "");
bool        read_server_registry(ServerRegistryInfo& out, const std::string& path = "");
void        remove_server_registry(int64_t expected_pid = 0, const std::string& path = "");

// Parse "http://host:port[/...]" into host and port
bool parse_http_url(const std::string& url, std::string& out_host, int& out_port);

// Resolve active llmoo_server URL:
//   1) explicit override_url (if non-empty)
//   2) process-level set_server_proxy_url(...) (if non-empty)
//   3) $LLMOO_SERVER_URL env var (if non-empty)
//   4) $LLMOO_HOME/server.json (verifying local PID is alive)
std::string discover_running_server_url(const std::string& override_url = "");

// Canonical path helper (expands ~ and resolves weakly_canonical)
std::string canonicalize_model_path(const std::string& path);

// Current process command-line summary (for server dashboard client display)
std::string current_process_cmdline();

#ifndef __EMSCRIPTEN__

// Transparent HTTP/SSE proxy client connecting llmoo::Model to a running llmoo_server daemon.
// Acquires a zero-cost cross-process session on init and releases it on destruction so the
// model remains cached on llmoo_server for its configured Idle TTL (default 900s = 15 min).
class RemoteModelClient {
public:
    RemoteModelClient() = default;
    ~RemoteModelClient();

    RemoteModelClient(const RemoteModelClient&)            = delete;
    RemoteModelClient& operator=(const RemoteModelClient&) = delete;

    bool acquire(const std::string& server_url,
                 const std::string& model_path,
                 const std::string& oom_path,
                 int                max_ctx,
                 bool               use_mtp,
                 int                n_drafts,
                 ModelConfig&       out_cfg,
                 std::string*       out_err = nullptr);

    void release();

    bool is_connected() const noexcept { return !session_id_.empty(); }
    bool reused() const noexcept { return reused_; }

    const std::string& server_url() const noexcept { return server_url_; }
    const std::string& session_id() const noexcept { return session_id_; }
    const std::string& model_id() const noexcept { return model_id_; }
    const std::string& backend_name() const noexcept { return backend_name_; }
    int                vocab_size() const noexcept { return vocab_size_; }
    size_t             weight_bytes() const noexcept { return weight_bytes_; }
    size_t             cache_bytes() const noexcept { return cache_bytes_; }
    int                ttl_seconds() const noexcept { return ttl_seconds_; }
    bool               has_mtp() const noexcept { return has_mtp_; }

    bool reset_caches();
    bool truncate_caches(int n_past);

    bool encode(const std::string& text, std::vector<int32_t>& out_tokens) const;
    bool decode_token(int32_t token_id, std::string& out_piece) const;

    bool forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits);
    bool forward_tokens_greedy(const std::vector<int32_t>& tokens, int n_past, int32_t& out_next_token);
    bool decode_greedy_steps(int32_t               first_token,
                             int                   n_past,
                             int                   n_steps,
                             bool                  stop_on_eos,
                             std::vector<int32_t>& out_tokens);
    bool forward_batch(const std::vector<float>& inputs, int batch_size, std::vector<float>& out_logits);

    bool generate(const std::string&    prompt,
                  float                 temperature,
                  int                   max_new_tokens,
                  std::string&          out_text,
                  std::vector<int32_t>* out_tokens = nullptr);

    bool generate_stream(const std::string&         prompt,
                         const GenerateOptions&     opts,
                         const TokenStreamCallback& on_token,
                         GenerateStats&             out_stats);

private:
    std::string server_url_;
    std::string host_;
    int         port_         = 0;
    std::string session_id_;
    std::string model_id_;
    std::string backend_name_ = "REMOTE";
    bool        reused_       = false;
    bool        has_mtp_      = false;
    int         vocab_size_   = 0;
    size_t      weight_bytes_ = 0;
    size_t      cache_bytes_  = 0;
    int         ttl_seconds_  = 900;

    mutable std::mutex                           tok_cache_mu_;
    mutable std::unordered_map<int32_t, std::string> tok_piece_cache_;
};

#endif // !__EMSCRIPTEN__

} // namespace llmoo
