#include "llmoo/server/openai_api.hpp"
#include "httplib.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace llmoo {

namespace {

int64_t unix_timestamp_now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

std::string next_request_id(const char* prefix) {
    static std::atomic<uint64_t> seq{1};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%lld-%llu",
                  prefix,
                  static_cast<long long>(unix_timestamp_now()),
                  static_cast<unsigned long long>(seq.fetch_add(1, std::memory_order_relaxed)));
    return std::string(buf);
}

std::string make_error_json(const std::string& message, const char* type = "invalid_request_error") {
    std::ostringstream os;
    os << "{\"error\":{\"message\":" << json_quote(message)
       << ",\"type\":" << json_quote(type)
       << ",\"param\":null,\"code\":null}}";
    return os.str();
}

GenerateOptions parse_generate_options(const JsonValue& body, int default_max_tokens = 256) {
    GenerateOptions opts;
    opts.max_new_tokens = static_cast<int>(body["max_tokens"].as_int(
        body["max_completion_tokens"].as_int(default_max_tokens)));
    opts.max_new_tokens = std::max(1, opts.max_new_tokens);
    opts.temperature    = static_cast<float>(body["temperature"].as_double(0.0));
    opts.top_p          = static_cast<float>(body["top_p"].as_double(1.0));
    opts.seed           = static_cast<uint64_t>(std::max<int64_t>(0, body["seed"].as_int(0)));

    if (body.contains("stop")) {
        const auto& st = body["stop"];
        if (st.is_string() && !st.as_string().empty()) {
            opts.stop_sequences.push_back(st.as_string());
        } else if (st.is_array()) {
            for (const auto& item : st.as_array()) {
                if (item.is_string() && !item.as_string().empty()) {
                    opts.stop_sequences.push_back(item.as_string());
                }
            }
        }
    }
    return opts;
}

std::string extract_message_content(const JsonValue& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string merged;
        for (const auto& part : content.as_array()) {
            if (part.is_object() && part["type"].as_string() == "text") {
                merged += part["text"].as_string();
            }
        }
        return merged;
    }
    return {};
}

std::string format_timings_json(const GenerateStats& st) {
    const double prefill_tps = (st.prefill_ms > 0.0) ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
    const double decode_tps  = (st.decode_ms > 0.0)  ? (st.completion_tokens * 1000.0 / st.decode_ms) : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f}",
                  st.prefill_ms, prefill_tps, st.decode_ms, decode_tps);
    return std::string(buf);
}

} // namespace

std::string format_chat_prompt(const JsonValue& messages) {
    std::string out;
    if (!messages.is_array()) return out;
    for (const auto& msg : messages.as_array()) {
        if (!msg.is_object()) continue;
        std::string role = msg["role"].as_string();
        if (role.empty()) role = "user";
        std::string content = extract_message_content(msg["content"]);
        out += "<|im_start|>";
        out += role;
        out += "\n";
        out += content;
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

void register_openai_routes(httplib::Server& svr, OpenAiServerContext& ctx) {
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization"}
    });

    svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });

    // GET /health
    svr.Get("/health", [&ctx](const httplib::Request&, httplib::Response& res) {
        std::ostringstream os;
        os << "{\"status\":\"ok\""
           << ",\"backend\":" << json_quote(ctx.model.backend_name())
           << ",\"model\":" << json_quote(ctx.model_id)
           << ",\"arch\":" << json_quote(ctx.model.config().arch)
           << ",\"n_ctx\":" << ctx.model.config().n_ctx
           << ",\"mtp\":" << (ctx.model.has_mtp() ? "true" : "false")
           << "}";
        res.set_content(os.str(), "application/json");
    });

    // GET /v1/models
    svr.Get("/v1/models", [&ctx](const httplib::Request&, httplib::Response& res) {
        const int64_t now = unix_timestamp_now();
        std::ostringstream os;
        os << "{\"object\":\"list\",\"data\":[{"
           << "\"id\":" << json_quote(ctx.model_id)
           << ",\"object\":\"model\""
           << ",\"created\":" << now
           << ",\"owned_by\":\"llmoo\""
           << "}]}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/chat/completions
    svr.Post("/v1/chat/completions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["messages"].is_array() || body["messages"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'messages' must be a non-empty array"), "application/json");
            return;
        }

        const std::string prompt  = format_chat_prompt(body["messages"]);
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 256);
        const std::string req_id  = next_request_id("chatcmpl");
        const int64_t     created = unix_timestamp_now();
        const std::string model_name = body["model"].is_string() && !body["model"].as_string().empty()
                                           ? body["model"].as_string()
                                           : ctx.model_id;

        if (!stream) {
            std::string full_text;
            GenerateStats stats;
            {
                std::lock_guard<std::mutex> lk(ctx.mu);
                stats = ctx.model.generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t) -> bool {
                        full_text += delta;
                        return true;
                    });
            }

            std::ostringstream os;
            os << "{\"id\":" << json_quote(req_id)
               << ",\"object\":\"chat.completion\""
               << ",\"created\":" << created
               << ",\"model\":" << json_quote(model_name)
               << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
               << json_quote(full_text)
               << "},\"finish_reason\":" << json_quote(stats.finish_reason) << "}]"
               << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
               << ",\"timings\":" << format_timings_json(stats)
               << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&ctx, prompt, opts, req_id, created, model_name](size_t, httplib::DataSink& sink) {
                auto send_sse = [&](const std::string& json_payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = "data: " + json_payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };

                // 首个 SSE chunk 发送 role="assistant"
                {
                    std::ostringstream os;
                    os << "{\"id\":" << json_quote(req_id)
                       << ",\"object\":\"chat.completion.chunk\""
                       << ",\"created\":" << created
                       << ",\"model\":" << json_quote(model_name)
                       << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}";
                    if (!send_sse(os.str())) {
                        sink.done();
                        return false;
                    }
                }

                GenerateStats stats;
                {
                    std::lock_guard<std::mutex> lk(ctx.mu);
                    stats = ctx.model.generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t) -> bool {
                            std::ostringstream os;
                            os << "{\"id\":" << json_quote(req_id)
                               << ",\"object\":\"chat.completion.chunk\""
                               << ",\"created\":" << created
                               << ",\"model\":" << json_quote(model_name)
                               << ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" << json_quote(delta)
                               << "},\"finish_reason\":null}]}";
                            return send_sse(os.str());
                        });
                }

                // 结束 chunk（带 finish_reason + usage + timings）
                {
                    std::ostringstream os;
                    os << "{\"id\":" << json_quote(req_id)
                       << ",\"object\":\"chat.completion.chunk\""
                       << ",\"created\":" << created
                       << ",\"model\":" << json_quote(model_name)
                       << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
                       << json_quote(stats.finish_reason) << "}]"
                       << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                       << ",\"completion_tokens\":" << stats.completion_tokens
                       << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
                       << ",\"timings\":" << format_timings_json(stats)
                       << "}";
                    send_sse(os.str());
                }
                if (sink.is_writable()) {
                    const char* done_frame = "data: [DONE]\n\n";
                    sink.write(done_frame, 14);
                }
                sink.done();
                return true;
            });
    });

    // POST /v1/completions
    svr.Post("/v1/completions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prompt"].is_string()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prompt' must be a string"), "application/json");
            return;
        }

        const std::string prompt  = body["prompt"].as_string();
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 128);
        const std::string req_id  = next_request_id("cmpl");
        const int64_t     created = unix_timestamp_now();
        const std::string model_name = body["model"].is_string() && !body["model"].as_string().empty()
                                           ? body["model"].as_string()
                                           : ctx.model_id;

        if (!stream) {
            std::string full_text;
            GenerateStats stats;
            {
                std::lock_guard<std::mutex> lk(ctx.mu);
                stats = ctx.model.generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t) -> bool {
                        full_text += delta;
                        return true;
                    });
            }

            std::ostringstream os;
            os << "{\"id\":" << json_quote(req_id)
               << ",\"object\":\"text_completion\""
               << ",\"created\":" << created
               << ",\"model\":" << json_quote(model_name)
               << ",\"choices\":[{\"index\":0,\"text\":" << json_quote(full_text)
               << ",\"logprobs\":null,\"finish_reason\":" << json_quote(stats.finish_reason) << "}]"
               << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
               << ",\"timings\":" << format_timings_json(stats)
               << "}";
            res.set_content(os.str(), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&ctx, prompt, opts, req_id, created, model_name](size_t, httplib::DataSink& sink) {
                auto send_sse = [&](const std::string& json_payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = "data: " + json_payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };

                GenerateStats stats;
                {
                    std::lock_guard<std::mutex> lk(ctx.mu);
                    stats = ctx.model.generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t) -> bool {
                            std::ostringstream os;
                            os << "{\"id\":" << json_quote(req_id)
                               << ",\"object\":\"text_completion\""
                               << ",\"created\":" << created
                               << ",\"model\":" << json_quote(model_name)
                               << ",\"choices\":[{\"index\":0,\"text\":" << json_quote(delta)
                               << ",\"logprobs\":null,\"finish_reason\":null}]}";
                            return send_sse(os.str());
                        });
                }

                {
                    std::ostringstream os;
                    os << "{\"id\":" << json_quote(req_id)
                       << ",\"object\":\"text_completion\""
                       << ",\"created\":" << created
                       << ",\"model\":" << json_quote(model_name)
                       << ",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":"
                       << json_quote(stats.finish_reason) << "}]"
                       << ",\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                       << ",\"completion_tokens\":" << stats.completion_tokens
                       << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
                       << ",\"timings\":" << format_timings_json(stats)
                       << "}";
                    send_sse(os.str());
                }
                if (sink.is_writable()) {
                    const char* done_frame = "data: [DONE]\n\n";
                    sink.write(done_frame, 14);
                }
                sink.done();
                return true;
            });
    });
}

} // namespace llmoo
