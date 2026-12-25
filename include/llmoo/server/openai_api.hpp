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

struct OpenAiServerContext {
    Model&                model;
    std::mutex&           mu;
    std::string           model_id;
    RequestTraceRecorder* recorder = nullptr;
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

// 挂载多模型零拷贝池 OpenAI 兼容路由 + 管理/会话 API (/api/v1/*) + HTML 控制面板 (GET /, GET /admin)
// 可选传入 RequestTraceRecorder 以启用 `--record <trace.jsonl>` 与 `/api/v1/record/{status,toggle}`
void register_server_pool_routes(httplib::Server&      svr,
                                 ServerModelPool&      pool,
                                 RequestTraceRecorder* recorder = nullptr);

} // namespace llmoo
