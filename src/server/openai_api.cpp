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

std::string format_chat_prompt(const JsonValue& messages, bool add_generation_prompt) {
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
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

namespace {

std::string format_shared_prefix_response(const std::string&       req_id,
                                          const char*              object_name,
                                          int64_t                  created,
                                          const std::string&       model_name,
                                          const SharedPrefixOutput& sp_out,
                                          bool                     as_chat) {
    const auto& st = sp_out.stats;
    const double total_ms = st.prefix_prefill_ms + st.suffix_prefill_ms + st.decode_ms;
    const double agg_dec_tps = (st.decode_ms > 0.0)
                                   ? (static_cast<double>(st.completion_tokens_total) * 1000.0 / st.decode_ms)
                                   : 0.0;
    char kv_buf[256];
    std::snprintf(kv_buf, sizeof(kv_buf),
                  "{\"shared_kv_bytes\":%zu,\"independent_kv_bytes\":%zu,\"saved_kv_bytes\":%zu,"
                  "\"savings_pct\":%.2f,\"used_cascade_batch\":%s}",
                  st.shared_kv_bytes, st.independent_kv_bytes, st.saved_kv_bytes,
                  st.kv_savings_pct, st.used_cascade_batch ? "true" : "false");

    char time_buf[256];
    std::snprintf(time_buf, sizeof(time_buf),
                  "{\"prefix_prefill_ms\":%.2f,\"suffix_prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                  "\"total_ms\":%.2f,\"aggregate_decode_tps\":%.2f}",
                  st.prefix_prefill_ms, st.suffix_prefill_ms, st.decode_ms, total_ms, agg_dec_tps);

    std::ostringstream os;
    os << "{\"id\":" << json_quote(req_id)
       << ",\"object\":" << json_quote(object_name)
       << ",\"created\":" << created
       << ",\"model\":" << json_quote(model_name)
       << ",\"choices\":[";
    for (size_t i = 0; i < sp_out.texts.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"index\":" << i;
        if (as_chat) {
            os << ",\"message\":{\"role\":\"assistant\",\"content\":" << json_quote(sp_out.texts[i]) << "}";
        } else {
            os << ",\"text\":" << json_quote(sp_out.texts[i]) << ",\"logprobs\":null";
        }
        os << ",\"finish_reason\":" << json_quote(sp_out.finish_reasons[i]) << "}";
    }
    os << "],\"usage\":{\"batch_size\":" << sp_out.texts.size()
       << ",\"prefix_tokens\":" << st.prefix_tokens
       << ",\"suffix_tokens\":" << st.suffix_tokens_total
       << ",\"completion_tokens\":" << st.completion_tokens_total
       << ",\"total_tokens\":" << (st.prefix_tokens + st.suffix_tokens_total + st.completion_tokens_total)
       << "},\"kv_cache\":" << kv_buf
       << ",\"timings\":" << time_buf
       << "}";
    return os.str();
}

} // namespace

void register_shared_prefix_routes(httplib::Server& svr, OpenAiServerContext& ctx, bool include_meta_routes) {
    if (include_meta_routes) {
        svr.set_default_headers({
            {"Access-Control-Allow-Origin", "*"},
            {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
            {"Access-Control-Allow-Headers", "Content-Type, Authorization"}
        });
        svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
            res.status = 204;
        });
        svr.Get("/health", [&ctx](const httplib::Request&, httplib::Response& res) {
            std::ostringstream os;
            os << "{\"status\":\"ok\",\"mode\":\"shared_prefix\""
               << ",\"backend\":" << json_quote(ctx.model.backend_name())
               << ",\"model\":" << json_quote(ctx.model_id)
               << ",\"arch\":" << json_quote(ctx.model.config().arch)
               << ",\"n_ctx\":" << ctx.model.config().get_int("n_ctx", 0)
               << ",\"mtp\":" << (ctx.model.has_mtp() ? "true" : "false")
               << "}";
            res.set_content(os.str(), "application/json");
        });
        svr.Get("/v1/models", [&ctx](const httplib::Request&, httplib::Response& res) {
            std::ostringstream os;
            os << "{\"object\":\"list\",\"data\":[{\"id\":" << json_quote(ctx.model_id)
               << ",\"object\":\"model\",\"created\":" << unix_timestamp_now()
               << ",\"owned_by\":\"llmoo\"}]}";
            res.set_content(os.str(), "application/json");
        });
    }

    // POST /v1/shared_prefix/completions
    // 请求体: {"prefix": "...", "suffixes": ["...", ...], "max_tokens": 64, "model": "..."}
    svr.Post("/v1/shared_prefix/completions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prefix"].is_string() || body["prefix"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prefix' must be a non-empty string"), "application/json");
            return;
        }
        if (!body["suffixes"].is_array() || body["suffixes"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'suffixes' must be a non-empty array of strings"), "application/json");
            return;
        }

        std::vector<String> suffixes;
        suffixes.reserve(body["suffixes"].as_array().size());
        for (const auto& item : body["suffixes"].as_array()) {
            if (!item.is_string()) {
                res.status = 400;
                res.set_content(make_error_json("Every element in 'suffixes' must be a string"), "application/json");
                return;
            }
            suffixes.emplace_back(item.as_string());
        }

        GenerateOptions opts = parse_generate_options(body, 64);
        const std::string model_name = body["model"].is_string() && !body["model"].as_string().empty()
                                           ? body["model"].as_string()
                                           : ctx.model_id;

        SharedPrefixOutput sp_out;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(ctx.mu);
            ok = ctx.model.generate_shared_prefix(String(body["prefix"].as_string()), suffixes, opts, sp_out);
        }
        if (!ok) {
            res.status = 500;
            res.set_content(make_error_json("Shared-prefix execution failed (check n_ctx limit)", "server_error"),
                            "application/json");
            return;
        }
        res.set_content(
            format_shared_prefix_response(next_request_id("spcmpl"), "shared_prefix.completion",
                                          unix_timestamp_now(), model_name, sp_out, /*as_chat=*/false),
            "application/json");
    });

    // POST /v1/shared_prefix/chat/completions
    // 请求体: {"shared_messages": [...], "requests": [{"messages": [...]}, ...], "max_tokens": 64}
    svr.Post("/v1/shared_prefix/chat/completions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["shared_messages"].is_array() || body["shared_messages"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'shared_messages' must be a non-empty array"), "application/json");
            return;
        }
        if (!body["requests"].is_array() || body["requests"].as_array().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'requests' must be a non-empty array"), "application/json");
            return;
        }

        const std::string shared_prefix = format_chat_prompt(body["shared_messages"], /*add_generation_prompt=*/false);
        std::vector<String> suffixes;
        suffixes.reserve(body["requests"].as_array().size());
        for (const auto& r : body["requests"].as_array()) {
            if (r.is_object() && r["messages"].is_array()) {
                suffixes.emplace_back(format_chat_prompt(r["messages"], /*add_generation_prompt=*/true));
            } else if (r.is_string()) {
                std::string one = "<|im_start|>user\n" + r.as_string() + "<|im_end|>\n<|im_start|>assistant\n";
                suffixes.emplace_back(std::move(one));
            } else {
                res.status = 400;
                res.set_content(make_error_json("Each element in 'requests' must be {\"messages\":[...]} or string"),
                                "application/json");
                return;
            }
        }

        GenerateOptions opts = parse_generate_options(body, 64);
        const std::string model_name = body["model"].is_string() && !body["model"].as_string().empty()
                                           ? body["model"].as_string()
                                           : ctx.model_id;

        SharedPrefixOutput sp_out;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(ctx.mu);
            ok = ctx.model.generate_shared_prefix(String(shared_prefix), suffixes, opts, sp_out);
        }
        if (!ok) {
            res.status = 500;
            res.set_content(make_error_json("Shared-prefix chat execution failed (check n_ctx limit)", "server_error"),
                            "application/json");
            return;
        }
        res.set_content(
            format_shared_prefix_response(next_request_id("spchat"), "shared_prefix.chat.completion",
                                          unix_timestamp_now(), model_name, sp_out, /*as_chat=*/true),
            "application/json");
    });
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
           << ",\"n_ctx\":" << ctx.model.config().get_int("n_ctx", 0)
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

    // 同时在主 OpenAI 服务上暴露同头多请求扩展路由
    register_shared_prefix_routes(svr, ctx, /*include_meta_routes=*/false);
}

} // namespace llmoo
