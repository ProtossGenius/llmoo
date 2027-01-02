#pragma once

#include "llmoo/core/json.hpp"
#include "llmoo/model/model.hpp"
#include "llmoo/server/model_pool.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace httplib {
class Server;
}

namespace llmoo {

struct RecordedRequestEvent {
    int64_t     t_offset_ms     = -1; // < 0 => auto-filled by RequestTraceRecorder
    std::string endpoint;             // "/v1/chat/completions" | "/v1/completions" | "/v1/responses"
    std::string prompt;               // Prompt string sent to model
    std::string messages_json   = "[]"; // Raw JSON array string (e.g. OpenAI messages)
    int         max_tokens      = 128;
    double      temperature     = 0.0;
    double      top_p           = 1.0;
    bool        stream          = false;
    int         active_inflight = 1;
    int         max_ctx         = 4096;
};

struct RequestRecorderStatus {
    bool        enabled         = false;
    std::string output_path;
    uint64_t    recorded_count  = 0;
    int         active_inflight = 0;
    int64_t     uptime_ms       = 0;
};

// Thread-safe JSONL request trace recorder for `llmoo server --record <trace.jsonl>`
// and `/api/v1/record/{status,toggle}` admin routes.
class RequestTraceRecorder {
public:
    RequestTraceRecorder();
    explicit RequestTraceRecorder(const std::string& path, bool enabled = true);

    bool                  configure(const std::string& path, bool enabled, bool truncate = false);
    void                  set_enabled(bool enabled);
    bool                  is_enabled() const noexcept;
    std::string           output_path() const;
    RequestRecorderStatus status() const;

    int  enter_request() noexcept;
    void leave_request() noexcept;
    int  active_inflight() const noexcept;

    bool               record(const RecordedRequestEvent& ev);
    static std::string to_jsonl_line(const RecordedRequestEvent& ev);

private:
    mutable std::mutex                    mu_;
    std::string                           path_;
    std::atomic<bool>                     enabled_{false};
    std::atomic<int>                      inflight_{0};
    std::atomic<uint64_t>                 count_{0};
    std::chrono::steady_clock::time_point start_tp_;
};

struct KvCacheStatus {
    bool        enabled         = false; // OFF by default!
    bool        default_enabled = false;
    std::string cache_dir;               // Active dir when enabled, "" when OFF
    std::string configured_dir;          // Remembered dir (default "/tmp/llmoo_kv_cache")
};

// Thread-safe runtime KV prefix cache controller (OFF by default).
// Exposed via GET /api/v1/kv_cache/status and POST /api/v1/kv_cache/toggle.
class KvCacheController {
public:
    KvCacheController() = default;
    explicit KvCacheController(const std::string& cache_dir, bool enabled = false);

    void          configure(const std::string& cache_dir, bool enabled);
    void          set_enabled(bool enabled);
    bool          is_enabled() const noexcept;
    std::string   cache_dir() const;
    std::string   configured_dir() const;
    KvCacheStatus status() const;

private:
    mutable std::mutex mu_;
    std::string        dir_ = "/tmp/llmoo_kv_cache";
    std::atomic<bool>  enabled_{false};
};

struct PromptLimitsSnapshot {
    int                                  default_max_prompt_tokens = 4096;
    std::unordered_map<std::string, int> per_model;
};

// Thread-safe runtime per-model prompt token limit controller (default 4096).
// Exposed via GET /api/v1/prompt_limits and POST /api/v1/prompt_limits.
class PromptLimitController {
public:
    static constexpr int kDefaultMaxPromptTokens = 4096;

    explicit PromptLimitController(int default_max_prompt_tokens = kDefaultMaxPromptTokens);

    int                  default_limit() const noexcept;
    void                 set_default_limit(int max_tokens);
    void                 set_model_limit(const std::string& model_id, int max_tokens);
    void                 clear_model_limit(const std::string& model_id);
    int                  resolve_for_model(const std::string& model_id, int hard_native_cap = 0) const;
    PromptLimitsSnapshot snapshot() const;

private:
    static std::string                   normalize_key(const std::string& model_id);
    mutable std::mutex                   mu_;
    int                                  default_limit_ = kDefaultMaxPromptTokens;
    std::unordered_map<std::string, int> per_model_;
};

struct DedicatedVideoServerConfig {
    std::string engine; // "" | "ltx-2.5" | "minimax-h3"
    std::string model_id;
    std::string root_dir;
    std::string preferred_backend;
    std::string dit_path;
    std::string text_encoder_path;
    std::string video_vae_path;
    std::string audio_vae_path;
    std::string upsampler_path;
    std::string lora_path;
    float       lora_strength = 1.0f;

    bool enabled() const noexcept { return !engine.empty() && !dit_path.empty(); }
};

// Detect an LTX-2.5 or MiniMax-H3 model directory or DiT safetensors checkpoint and resolve companion files.
bool detect_dedicated_video_bundle(const std::string&          model_arg,
                                   DedicatedVideoServerConfig& out_cfg,
                                   std::string*                out_err = nullptr);

struct ServerPortalOptions {
    std::string                models_dir;               // --models-dir <dir> for /api/v1/catalog & companion auto-pairing
    std::string                media_temp_dir;           // optional temp dir for /api/v1/media/<name>
    KvCacheController*         kv_cache      = nullptr;  // optional runtime KV cache controller (OFF by default)
    PromptLimitController*     prompt_limits = nullptr;  // optional per-model prompt length controller (default 4096)
    DedicatedVideoServerConfig dedicated_video;          // optional dedicated LTX-2.5 / MiniMax-H3 video engine
    bool*                      dedicated_video_ok  = nullptr;
    std::string*               dedicated_video_err = nullptr;
};

// Classify a model filename/path/arch into: "llm" | "image" | "video" | "tts" | "helper"
std::string classify_model_category(const std::string& name_or_path, const std::string& arch = "");

struct OpenAiServerContext {
    Model&                 model;
    std::mutex&            mu;
    std::string            model_id;
    RequestTraceRecorder*  recorder      = nullptr;
    KvCacheController*     kv_cache      = nullptr;
    PromptLimitController* prompt_limits = nullptr;
};

struct ParsedResponseToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
    bool        is_custom = false;
    std::string custom_input;
};

// 解析模型输出中的工具调用（同时兼容 Qwen <tool_call> 与 Meta Muse-Glimmer ATEM <atem:function_calls>）
void parse_responses_model_output(const std::string&                    raw_in,
                                  const std::unordered_set<std::string>& custom_tools,
                                  std::string&                          out_text,
                                  std::vector<ParsedResponseToolCall>&  out_calls);

// 将 OpenAI messages 数组格式化为标准 ChatML 提示词（兼容 Qwen2.5 / Qwen4）
std::string format_chat_prompt(const JsonValue& messages, bool add_generation_prompt = true);

// 将标准 OpenAI 兼容路由挂载到 cpp-httplib Server：
// - GET  /health
// - GET  /v1/models
// - POST /v1/responses              (支持 tool calling、多模态 image_url/input_audio 与 SSE)
// - POST /v1/chat/completions       (支持 stream=false/true SSE、动态聊天模板与多模态内容)
// - POST /v1/completions            (支持 stream=false/true SSE)
// - POST /v1/embeddings             (文本向量提取与 L2 归一化)
// - POST /v1/audio/transcriptions   (Whisper / ASR 语音转文字，支持 multipart WAV 或 JSON base64)
// - POST /v1/audio/speech           (TTS 文本转语音，返回 PCM16 WAV)
// - POST /v1/audio/voice_conversion (变声器路由，音高与共振峰变换，返回 WAV 或 base64)
// - POST /v1/images/generations     (DiT / 文生图路由，返回标准 PNG base64)
// - POST /v1/shared_prefix/completions      (同头多请求批量补全)
// - POST /v1/shared_prefix/chat/completions (同头多请求批量对话)
void register_openai_routes(httplib::Server& svr, OpenAiServerContext& ctx);

// 仅挂载健康检查、模型查询与同头多请求专用路由（供独立 llmoo_shared_prefix_server 使用）
void register_shared_prefix_routes(httplib::Server& svr, OpenAiServerContext& ctx, bool include_meta_routes = true);

// 挂载多模型零拷贝池 OpenAI 兼容路由 + 管理/会话 API (/api/v1/*) + AI 多模态工作台 (GET /, GET /chat) + 管理后台 (GET /admin)
// 可选传入 RequestTraceRecorder 与 ServerPortalOptions (--models-dir, KV cache controller, media dir)
void register_server_pool_routes(httplib::Server&           svr,
                                 ServerModelPool&           pool,
                                 RequestTraceRecorder*      recorder    = nullptr,
                                 const ServerPortalOptions* portal_opts = nullptr);

} // namespace llmoo
