#pragma once

#include "llmoo/core/json.hpp"
#include "llmoo/model/model.hpp"
#include <mutex>
#include <string>

namespace httplib {
class Server;
}

namespace llmoo {

struct OpenAiServerContext {
    Model&      model;
    std::mutex& mu;
    std::string model_id;
};

// 将 OpenAI messages 数组格式化为标准 ChatML 提示词（兼容 Qwen2.5 / Qwen4）
std::string format_chat_prompt(const JsonValue& messages);

// 将标准 OpenAI 兼容路由挂载到 cpp-httplib Server：
// - GET  /health
// - GET  /v1/models
// - POST /v1/chat/completions (支持 stream=false 与 stream=true SSE)
// - POST /v1/completions      (支持 stream=false 与 stream=true SSE)
void register_openai_routes(httplib::Server& svr, OpenAiServerContext& ctx);

} // namespace llmoo
