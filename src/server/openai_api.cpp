#include "llmoo/server/openai_api.hpp"
#include "llmoo/server/chat_template.hpp"
#include "llmoo/media/audio_dsp.hpp"
#include "llmoo/media/image_io.hpp"
#include "httplib.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <unordered_set>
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
    opts.max_new_tokens = static_cast<int>(body["max_output_tokens"].as_int(
        body["max_tokens"].as_int(
            body["max_completion_tokens"].as_int(default_max_tokens))));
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
            if (!part.is_object()) continue;
            const std::string ptype = part["type"].as_string();
            if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                merged += part["text"].as_string();
            } else if (ptype == "image_url" || ptype == "input_image") {
                std::string url;
                if (part["image_url"].is_object()) {
                    url = part["image_url"]["url"].as_string();
                } else if (part["image_url"].is_string()) {
                    url = part["image_url"].as_string();
                }
                const std::string b64_tag = "base64,";
                auto pos = url.find(b64_tag);
                if (pos != std::string::npos) {
                    std::string raw;
                    media::ImageInfo info;
                    if (media::base64_decode(url.substr(pos + b64_tag.size()), raw) &&
                        media::inspect_or_decode_image(raw, info)) {
                        merged += "[image:" + std::to_string(info.width) + "x" +
                                  std::to_string(info.height) + "x" + std::to_string(info.channels) + "]";
                    } else {
                        merged += "[image:base64]";
                    }
                } else if (!url.empty()) {
                    merged += "[image_url:" + url + "]";
                }
            } else if (ptype == "input_audio") {
                std::string data;
                if (part["input_audio"].is_object()) data = part["input_audio"]["data"].as_string();
                std::string raw;
                media::WavAudio wav;
                if (!data.empty() && media::base64_decode(data, raw) && media::read_wav_bytes(raw, wav, 16000)) {
                    int n_frames = 0;
                    (void)media::compute_log_mel_80(wav.samples, n_frames, wav.sample_rate);
                    merged += "[audio:" + std::to_string(wav.samples.size()) + "samples," +
                              std::to_string(n_frames) + "mel_frames]";
                } else {
                    merged += "[audio]";
                }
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

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
    bool        is_custom = false;
    std::string custom_input;
};

std::string serialize_json_value(const JsonValue& v) {
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_int()) return std::to_string(v.as_int());
    if (v.is_double()) {
        std::ostringstream os;
        os << v.as_double();
        return os.str();
    }
    if (v.is_string()) return json_quote(v.as_string());
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out += ",";
            out += serialize_json_value(arr[i]);
        }
        out += "]";
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& kv : v.as_object()) {
            if (!first) out += ",";
            first = false;
            out += json_quote(kv.first) + ":" + serialize_json_value(kv.second);
        }
        out += "}";
        return out;
    }
    return "null";
}

std::string resolve_reasoning_effort(const JsonValue& body) {
    std::string effort;
    if (body["reasoning"].is_object() && body["reasoning"]["effort"].is_string()) {
        effort = body["reasoning"]["effort"].as_string();
    } else if (body["reasoning_effort"].is_string()) {
        effort = body["reasoning_effort"].as_string();
    }
    if (effort == "none" || effort == "off" || effort == "minimal") return "off";
    if (effort == "low") return "low";
    if (effort == "medium" || effort == "high") return "high";
    if (effort == "xhigh") return "xhigh";
    // 默认按 off 处理（未显式开启 reasoning 时避免贪心解码陷入长 <think> 死循环）
    return "off";
}

std::string format_qwen4_tool_call_xml(const std::string& name, const std::string& args_json) {
    std::ostringstream os;
    os << "<tool_call>\n<function=" << name << ">\n";
    try {
        JsonValue j = JsonValue::parse(args_json);
        if (j.is_object()) {
            for (const auto& kv : j.as_object()) {
                os << "<parameter=" << kv.first << ">\n";
                if (kv.second.is_string()) {
                    os << kv.second.as_string();
                } else {
                    os << serialize_json_value(kv.second);
                }
                os << "\n</parameter>\n";
            }
        }
    } catch (...) {
        if (!args_json.empty()) {
            os << "<parameter=input>\n" << args_json << "\n</parameter>\n";
        }
    }
    os << "</function>\n</tool_call>";
    return os.str();
}

std::string format_tools_system_block(const JsonValue& tools, std::unordered_set<std::string>& out_custom_tools) {
    out_custom_tools.clear();
    if (!tools.is_array() || tools.as_array().empty()) return {};
    std::ostringstream os;
    os << "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
       << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& t : tools.as_array()) {
        if (!t.is_object()) continue;
        const std::string ttype = t["type"].as_string();
        if (ttype == "custom") {
            const std::string tname = t["name"].as_string();
            if (!tname.empty()) out_custom_tools.insert(tname);
            const std::string tdesc = t["description"].as_string();
            os << "{\"type\":\"function\",\"function\":{\"name\":" << json_quote(tname)
               << ",\"description\":" << json_quote(tdesc)
               << ",\"parameters\":{\"type\":\"object\",\"properties\":{\"input\":{\"type\":\"string\",\"description\":\"Raw freeform input payload for this tool\"}},\"required\":[\"input\"]}}}\n";
        } else if (ttype == "function" && t.contains("function")) {
            os << serialize_json_value(t) << "\n";
        } else if (ttype == "function") {
            // OpenAI Responses API 扁平格式: {"type":"function","name":...,"description":...,"parameters":...}
            os << "{\"type\":\"function\",\"function\":{\"name\":" << json_quote(t["name"].as_string())
               << ",\"description\":" << json_quote(t["description"].as_string());
            if (t.contains("parameters")) {
                os << ",\"parameters\":" << serialize_json_value(t["parameters"]);
            }
            os << "}}\n";
        } else {
            os << serialize_json_value(t) << "\n";
        }
    }
    os << "</tools>\n\n"
       << "If you choose to call a function, use exactly this format:\n"
       << "<tool_call>\n"
       << "<function={function-name}>\n"
       << "<parameter={parameter-name}>\n"
       << "{parameter-value}\n"
       << "</parameter>\n"
       << "</function>\n"
       << "</tool_call>";
    return os.str();
}

std::string extract_response_content(const JsonValue& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string merged;
        for (const auto& part : content.as_array()) {
            if (!part.is_object()) continue;
            const std::string t = part["type"].as_string();
            if (t == "text" || t == "input_text" || t == "output_text") {
                merged += part["text"].as_string();
            }
        }
        return merged;
    }
    return {};
}

std::string format_responses_prompt(const JsonValue& body, std::unordered_set<std::string>& out_custom_tools) {
    const std::string effort = resolve_reasoning_effort(body);
    std::string out;

    // 按 Qwen4 encoding_qwen4.py 规范：首条 system 消息承载 reasoning effort 指令与 tools 声明
    std::string lead_sys = "Reasoning effort is set to " + effort + ".";
    if (body.contains("tools")) {
        std::string tb = format_tools_system_block(body["tools"], out_custom_tools);
        if (!tb.empty()) {
            lead_sys += "\n\n" + tb;
        }
    }
    out += "<|im_start|>system\n" + lead_sys + "<|im_end|>\n";

    if (body["instructions"].is_string() && !body["instructions"].as_string().empty()) {
        out += "<|im_start|>system\n" + body["instructions"].as_string() + "<|im_end|>\n";
    }

    const auto& input = body["input"];
    if (input.is_string()) {
        out += "<|im_start|>user\n" + input.as_string() + "<|im_end|>\n";
    } else if (input.is_array()) {
        for (const auto& item : input.as_array()) {
            if (!item.is_object()) continue;
            const std::string type = item["type"].as_string();
            if (type == "function_call") {
                const std::string name = item["name"].as_string();
                const std::string args = item["arguments"].is_string()
                                             ? item["arguments"].as_string()
                                             : serialize_json_value(item["arguments"]);
                out += "<|im_start|>assistant\n<think></think>" + format_qwen4_tool_call_xml(name, args) + "<|im_end|>\n";
            } else if (type == "function_call_output" || type == "custom_tool_call_output") {
                const std::string output = item["output"].is_string()
                                               ? item["output"].as_string()
                                               : serialize_json_value(item["output"]);
                out += "<|im_start|>tool\n" + output + "\n<|im_end|>\n";
            } else if (type == "custom_tool_call") {
                const std::string name = item["name"].as_string();
                const std::string inp  = item["input"].is_string()
                                             ? item["input"].as_string()
                                             : serialize_json_value(item["input"]);
                out += "<|im_start|>assistant\n<think></think><tool_call>\n<function=" + name +
                       ">\n<parameter=input>\n" + inp + "\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
            } else if (type == "reasoning") {
                continue;
            } else {
                std::string role = item["role"].as_string();
                if (role.empty()) role = "user";
                if (role == "developer") role = "system";
                std::string text = extract_response_content(item["content"]);
                if (role == "assistant") {
                    out += "<|im_start|>assistant\n<think></think>" + text + "<|im_end|>\n";
                } else {
                    out += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
                }
            }
        }
    }

    // 按 encoding_qwen4.py: off 模式预填 <think></think>（无多余换行），否则预填 <think>
    if (effort == "off") {
        out += "<|im_start|>assistant\n<think></think>";
    } else {
        out += "<|im_start|>assistant\n<think>";
    }
    return out;
}

void parse_qwen_tool_calls(const std::string&                    raw_in,
                           const std::unordered_set<std::string>& custom_tools,
                           std::string&                          out_text,
                           std::vector<ParsedToolCall>&          out_calls) {
    out_text.clear();
    out_calls.clear();
    // 剥离模型输出的 <think>...</think> 块（或未带前缀 <think> 但以 </think> 闭合的思考前缀）
    std::string raw = raw_in;
    {
        size_t tc = raw.find("</think>");
        if (tc != std::string::npos) {
            size_t to = raw.find("<think>");
            if (to == std::string::npos || to < tc) {
                raw = raw.substr(tc + 8);
            }
        }
    }
    static const std::string kOpen  = "<tool_call>";
    static const std::string kClose = "</tool_call>";
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t o = raw.find(kOpen, pos);
        if (o == std::string::npos) {
            out_text += raw.substr(pos);
            break;
        }
        out_text += raw.substr(pos, o - pos);
        size_t c = raw.find(kClose, o + kOpen.size());
        if (c == std::string::npos) {
            out_text += raw.substr(o);
            break;
        }
        std::string payload = raw.substr(o + kOpen.size(), c - (o + kOpen.size()));
        bool parsed_ok = false;
        // 1) JSON format: {"name": "...", "arguments": {...}}
        try {
            JsonValue j = JsonValue::parse(payload);
            if (j.is_object() && j["name"].is_string() && !j["name"].as_string().empty()) {
                ParsedToolCall tc;
                tc.id   = next_request_id("call");
                tc.name = j["name"].as_string();
                if (j.contains("arguments")) {
                    tc.arguments_json = j["arguments"].is_string()
                                            ? j["arguments"].as_string()
                                            : serialize_json_value(j["arguments"]);
                } else {
                    tc.arguments_json = "{}";
                }
                out_calls.push_back(std::move(tc));
                parsed_ok = true;
            }
        } catch (...) {
        }
        // 2) Qwen3.5/Qwen4 native XML format: <function=NAME><parameter=KEY>VAL</parameter></function>
        if (!parsed_ok) {
            size_t fn_pos = payload.find("<function=");
            if (fn_pos != std::string::npos) {
                size_t fn_gt = payload.find('>', fn_pos + 10);
                if (fn_gt != std::string::npos) {
                    std::string fn_name = payload.substr(fn_pos + 10, fn_gt - (fn_pos + 10));
                    while (!fn_name.empty() && (fn_name.back() == ' ' || fn_name.back() == '\r' || fn_name.back() == '\n')) fn_name.pop_back();
                    size_t fn_end = payload.find("</function>", fn_gt + 1);
                    std::string fn_body = (fn_end != std::string::npos)
                                              ? payload.substr(fn_gt + 1, fn_end - (fn_gt + 1))
                                              : payload.substr(fn_gt + 1);
                    std::ostringstream args_os;
                    args_os << "{";
                    bool first_p = true;
                    size_t pcur = 0;
                    while (pcur < fn_body.size()) {
                        size_t ps = fn_body.find("<parameter=", pcur);
                        if (ps == std::string::npos) break;
                        size_t pgt = fn_body.find('>', ps + 11);
                        if (pgt == std::string::npos) break;
                        std::string pname = fn_body.substr(ps + 11, pgt - (ps + 11));
                        size_t pe = fn_body.find("</parameter>", pgt + 1);
                        if (pe == std::string::npos) break;
                        std::string pval = fn_body.substr(pgt + 1, pe - (pgt + 1));
                        if (!pval.empty() && pval.front() == '\n') pval.erase(pval.begin());
                        if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                        if (!first_p) args_os << ",";
                        first_p = false;
                        args_os << json_quote(pname) << ":";
                        // Preserve valid JSON literals (bool/number/array/object), otherwise quote as string
                        bool is_raw_json = false;
                        if (!pval.empty() && (pval[0] == '[' || pval[0] == '{' || pval == "true" || pval == "false" || pval == "null" ||
                                              (pval[0] >= '0' && pval[0] <= '9') || pval[0] == '-')) {
                            try {
                                (void)JsonValue::parse(pval);
                                is_raw_json = true;
                            } catch (...) {}
                        }
                        args_os << (is_raw_json ? pval : json_quote(pval));
                        pcur = pe + 12;
                    }
                    args_os << "}";
                    if (!fn_name.empty()) {
                        ParsedToolCall tc;
                        tc.id             = next_request_id("call");
                        tc.name           = fn_name;
                        tc.arguments_json = args_os.str();
                        out_calls.push_back(std::move(tc));
                        parsed_ok = true;
                    }
                }
            }
        }
        if (!parsed_ok) {
            out_text += raw.substr(o, (c + kClose.size()) - o);
        }
        pos = c + kClose.size();
    }
    // 对 type=="custom" 的工具（如 Codex 的 apply_patch），提取原始 freeform input 字符串
    for (auto& tc : out_calls) {
        if (custom_tools.count(tc.name) > 0) {
            tc.is_custom = true;
            try {
                JsonValue j = JsonValue::parse(tc.arguments_json);
                if (j.is_object() && j["input"].is_string()) {
                    tc.custom_input = j["input"].as_string();
                } else if (j.is_object() && j.as_object().size() == 1 && j.as_object().begin()->second.is_string()) {
                    tc.custom_input = j.as_object().begin()->second.as_string();
                } else {
                    tc.custom_input = tc.arguments_json;
                }
            } catch (...) {
                tc.custom_input = tc.arguments_json;
            }
        }
    }
    while (!out_text.empty() && (out_text.back() == ' ' || out_text.back() == '\n' || out_text.back() == '\r')) {
        out_text.pop_back();
    }
}

std::string build_responses_json(const std::string&                 resp_id,
                                 int64_t                            created,
                                 const std::string&                 model_name,
                                 const std::string&                 text,
                                 const std::vector<ParsedToolCall>& calls,
                                 const GenerateStats&               stats) {
    std::ostringstream os;
    os << "{\"id\":" << json_quote(resp_id)
       << ",\"object\":\"response\""
       << ",\"created_at\":" << created
       << ",\"status\":\"completed\""
       << ",\"model\":" << json_quote(model_name)
       << ",\"output\":[";
    bool first_item = true;
    if (!text.empty() || calls.empty()) {
        first_item = false;
        os << "{\"id\":" << json_quote(resp_id + "-msg")
           << ",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\""
           << ",\"content\":[{\"type\":\"output_text\",\"text\":" << json_quote(text)
           << ",\"annotations\":[]}]}";
    }
    for (const auto& tc : calls) {
        if (!first_item) os << ",";
        first_item = false;
        if (tc.is_custom) {
            os << "{\"id\":" << json_quote("ctc-" + tc.id)
               << ",\"type\":\"custom_tool_call\",\"status\":\"completed\""
               << ",\"call_id\":" << json_quote(tc.id)
               << ",\"name\":" << json_quote(tc.name)
               << ",\"input\":" << json_quote(tc.custom_input) << "}";
        } else {
            os << "{\"id\":" << json_quote("fc-" + tc.id)
               << ",\"type\":\"function_call\",\"status\":\"completed\""
               << ",\"call_id\":" << json_quote(tc.id)
               << ",\"name\":" << json_quote(tc.name)
               << ",\"arguments\":" << json_quote(tc.arguments_json) << "}";
        }
    }
    os << "],\"usage\":{\"input_tokens\":" << stats.prompt_tokens
       << ",\"output_tokens\":" << stats.completion_tokens
       << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}"
       << ",\"timings\":" << format_timings_json(stats)
       << "}";
    return os.str();
}

} // namespace

std::string format_chat_prompt(const JsonValue& messages, bool add_generation_prompt) {
    std::vector<ChatMessage> msgs;
    if (messages.is_array()) {
        for (const auto& msg : messages.as_array()) {
            if (!msg.is_object()) continue;
            std::string role = msg["role"].as_string();
            if (role.empty()) role = "user";
            msgs.push_back({std::move(role), extract_message_content(msg["content"])});
        }
    }
    return format_model_chat_prompt("qwen2", msgs, add_generation_prompt);
}

static std::string format_chat_prompt_for_arch(const std::string& arch,
                                               const JsonValue&   messages,
                                               bool               add_generation_prompt) {
    std::vector<ChatMessage> msgs;
    if (messages.is_array()) {
        for (const auto& msg : messages.as_array()) {
            if (!msg.is_object()) continue;
            std::string role = msg["role"].as_string();
            if (role.empty()) role = "user";
            msgs.push_back({std::move(role), extract_message_content(msg["content"])});
        }
    }
    return format_model_chat_prompt(arch, msgs, add_generation_prompt);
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

        const std::string arch = ctx.model.config().arch;
        const std::string shared_prefix = format_chat_prompt_for_arch(arch, body["shared_messages"], /*add_generation_prompt=*/false);
        std::vector<String> suffixes;
        suffixes.reserve(body["requests"].as_array().size());
        for (const auto& r : body["requests"].as_array()) {
            if (r.is_object() && r["messages"].is_array()) {
                suffixes.emplace_back(format_chat_prompt_for_arch(arch, r["messages"], /*add_generation_prompt=*/true));
            } else if (r.is_string()) {
                std::vector<ChatMessage> one_msg = {{"user", r.as_string()}};
                suffixes.emplace_back(format_model_chat_prompt(arch, one_msg, /*add_generation_prompt=*/true));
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

    // POST /v1/responses (OpenAI Responses API, compatible with Codex CLI + Qwen tool calls + MTP)
    svr.Post("/v1/responses", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object()) {
            res.status = 400;
            res.set_content(make_error_json("Request body must be a JSON object"), "application/json");
            return;
        }

        std::unordered_set<std::string> custom_tools;
        const std::string prompt  = format_responses_prompt(body, custom_tools);
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 65536);
        const std::string resp_id = next_request_id("resp");
        const int64_t     created = unix_timestamp_now();
        const std::string model_name = body["model"].is_string() && !body["model"].as_string().empty()
                                           ? body["model"].as_string()
                                           : ctx.model_id;

        std::printf("\n[llmoo/resp] START id=%s stream=%s effort=%s custom_tools=%zu prompt_bytes=%zu max_new=%d\n",
                    resp_id.c_str(), stream ? "true" : "false", resolve_reasoning_effort(body).c_str(),
                    custom_tools.size(), prompt.size(), opts.max_new_tokens);
        std::fflush(stdout);

        if (!stream) {
            std::string raw_text;
            GenerateStats stats;
            std::printf("[llmoo/resp] DECODE(%s) >>>\n", resp_id.c_str());
            {
                std::lock_guard<std::mutex> lk(ctx.mu);
                stats = ctx.model.generate_stream(
                    String(prompt), opts,
                    [&](const std::string& delta, int32_t) -> bool {
                        raw_text += delta;
                        std::fwrite(delta.data(), 1, delta.size(), stdout);
                        std::fflush(stdout);
                        return true;
                    });
            }
            std::string clean_text;
            std::vector<ParsedToolCall> calls;
            parse_qwen_tool_calls(raw_text, custom_tools, clean_text, calls);
            const double dec_tps = (stats.decode_ms > 0.0) ? (stats.completion_tokens * 1000.0 / stats.decode_ms) : 0.0;
            std::printf("\n<<< [llmoo/resp] DONE id=%s prompt_tok=%d gen_tok=%d prefill_ms=%.1f decode_ms=%.1f decode_tps=%.2f finish=%s tool_calls=%zu\n",
                        resp_id.c_str(), stats.prompt_tokens, stats.completion_tokens,
                        stats.prefill_ms, stats.decode_ms, dec_tps, stats.finish_reason.c_str(), calls.size());
            for (size_t i = 0; i < calls.size(); ++i) {
                std::printf("[llmoo/resp]   tool_call[%zu]: type=%s id=%s name=%s payload_bytes=%zu\n",
                            i, calls[i].is_custom ? "custom_tool_call" : "function_call",
                            calls[i].id.c_str(), calls[i].name.c_str(),
                            calls[i].is_custom ? calls[i].custom_input.size() : calls[i].arguments_json.size());
            }
            std::fflush(stdout);
            res.set_content(build_responses_json(resp_id, created, model_name, clean_text, calls, stats),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&ctx, prompt, opts, resp_id, created, model_name, custom_tools](size_t, httplib::DataSink& sink) {
                auto send_event = [&](const char* event_name, const std::string& json_payload) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string frame = std::string("event: ") + event_name + "\ndata: " + json_payload + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };

                {
                    std::ostringstream os;
                    os << "{\"type\":\"response.created\",\"response\":{\"id\":" << json_quote(resp_id)
                       << ",\"object\":\"response\",\"created_at\":" << created
                       << ",\"status\":\"in_progress\",\"model\":" << json_quote(model_name)
                       << ",\"output\":[]}}";
                    if (!send_event("response.created", os.str())) {
                        sink.done();
                        return false;
                    }
                }

                // 缓冲跨 token 截断的 UTF-8 多字节序列，防止发出非法 UTF-8 导致 Codex 报 error decoding response body
                auto take_valid_utf8_prefix = [](std::string& buf) -> std::string {
                    size_t n = buf.size();
                    if (n == 0) return {};
                    size_t tail = 0;
                    // 检查末尾最多 3 字节是否是一个未完结的 UTF-8 起始序列
                    for (size_t back = 1; back <= 3 && back <= n; ++back) {
                        unsigned char c = static_cast<unsigned char>(buf[n - back]);
                        if ((c & 0xC0) == 0x80) continue; // continuation byte
                        size_t expected = 1;
                        if ((c & 0xE0) == 0xC0)      expected = 2;
                        else if ((c & 0xF0) == 0xE0) expected = 3;
                        else if ((c & 0xF8) == 0xF0) expected = 4;
                        if (back < expected) {
                            tail = back;
                        }
                        break;
                    }
                    if (tail == n) return {};
                    std::string out = buf.substr(0, n - tail);
                    buf.erase(0, n - tail);
                    return out;
                };

                const std::string msg_item_id = resp_id + "-msg";
                bool msg_opened = false;
                std::string raw_text;
                std::string streamed_text;
                std::string utf8_pending;
                GenerateStats stats;
                auto last_sse_ping = std::chrono::steady_clock::now();
                std::printf("[llmoo/resp] DECODE(%s) >>>\n", resp_id.c_str());
                std::fflush(stdout);
                {
                    std::lock_guard<std::mutex> lk(ctx.mu);
                    stats = ctx.model.generate_stream(
                        String(prompt), opts,
                        [&](const std::string& delta, int32_t) -> bool {
                            raw_text += delta;
                            std::fwrite(delta.data(), 1, delta.size(), stdout);
                            std::fflush(stdout);
                            if (raw_text.find("<tool_call>") != std::string::npos) {
                                // 缓冲工具调用期间定期发送 SSE 心跳，防止客户端长时间收不到数据而断连
                                auto now = std::chrono::steady_clock::now();
                                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sse_ping).count() >= 2000) {
                                    last_sse_ping = now;
                                    if (!sink.is_writable()) return false;
                                    const char ping[] = ": keepalive\n\n";
                                    if (!sink.write(ping, sizeof(ping) - 1)) return false;
                                }
                                return true; // Defer tool_call XML until complete
                            }
                            utf8_pending += delta;
                            std::string safe_delta = take_valid_utf8_prefix(utf8_pending);
                            if (safe_delta.empty()) return true;
                            if (!msg_opened) {
                                msg_opened = true;
                                std::ostringstream oi;
                                oi << "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":"
                                   << json_quote(msg_item_id)
                                   << ",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
                                if (!send_event("response.output_item.added", oi.str())) return false;
                                std::ostringstream op;
                                op << "{\"type\":\"response.content_part.added\",\"item_id\":" << json_quote(msg_item_id)
                                   << ",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}";
                                if (!send_event("response.content_part.added", op.str())) return false;
                            }
                            streamed_text += safe_delta;
                            last_sse_ping = std::chrono::steady_clock::now();
                            std::ostringstream od;
                            od << "{\"type\":\"response.output_text.delta\",\"item_id\":" << json_quote(msg_item_id)
                               << ",\"output_index\":0,\"content_index\":0,\"delta\":" << json_quote(safe_delta) << "}";
                            return send_event("response.output_text.delta", od.str());
                        });
                }

                std::string clean_text;
                std::vector<ParsedToolCall> calls;
                parse_qwen_tool_calls(raw_text, custom_tools, clean_text, calls);
                const double dec_tps = (stats.decode_ms > 0.0) ? (stats.completion_tokens * 1000.0 / stats.decode_ms) : 0.0;
                std::printf("\n<<< [llmoo/resp] DONE id=%s prompt_tok=%d gen_tok=%d prefill_ms=%.1f decode_ms=%.1f decode_tps=%.2f finish=%s tool_calls=%zu\n",
                            resp_id.c_str(), stats.prompt_tokens, stats.completion_tokens,
                            stats.prefill_ms, stats.decode_ms, dec_tps, stats.finish_reason.c_str(), calls.size());
                for (size_t i = 0; i < calls.size(); ++i) {
                    std::printf("[llmoo/resp]   tool_call[%zu]: type=%s id=%s name=%s payload_bytes=%zu\n",
                                i, calls[i].is_custom ? "custom_tool_call" : "function_call",
                                calls[i].id.c_str(), calls[i].name.c_str(),
                                calls[i].is_custom ? calls[i].custom_input.size() : calls[i].arguments_json.size());
                }
                std::fflush(stdout);
                int next_idx = 0;

                if (msg_opened) {
                    std::ostringstream odone;
                    odone << "{\"type\":\"response.output_text.done\",\"item_id\":" << json_quote(msg_item_id)
                          << ",\"output_index\":0,\"content_index\":0,\"text\":" << json_quote(streamed_text) << "}";
                    send_event("response.output_text.done", odone.str());

                    std::ostringstream opdone;
                    opdone << "{\"type\":\"response.content_part.done\",\"item_id\":" << json_quote(msg_item_id)
                           << ",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":"
                           << json_quote(streamed_text) << ",\"annotations\":[]}}";
                    send_event("response.content_part.done", opdone.str());

                    std::ostringstream oidone;
                    oidone << "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":"
                           << json_quote(msg_item_id)
                           << ",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\""
                           << ",\"content\":[{\"type\":\"output_text\",\"text\":" << json_quote(streamed_text)
                           << ",\"annotations\":[]}]}}";
                    send_event("response.output_item.done", oidone.str());
                    next_idx = 1;
                }

                for (const auto& tc : calls) {
                    if (tc.is_custom) {
                        const std::string ctc_id = "ctc-" + tc.id;
                        std::ostringstream oa;
                        oa << "{\"type\":\"response.output_item.added\",\"output_index\":" << next_idx
                           << ",\"item\":{\"id\":" << json_quote(ctc_id)
                           << ",\"type\":\"custom_tool_call\",\"status\":\"in_progress\",\"call_id\":"
                           << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                           << ",\"input\":\"\"}}";
                        send_event("response.output_item.added", oa.str());

                        std::ostringstream oinp;
                        oinp << "{\"type\":\"response.custom_tool_call_input.done\",\"item_id\":" << json_quote(ctc_id)
                             << ",\"output_index\":" << next_idx
                             << ",\"input\":" << json_quote(tc.custom_input) << "}";
                        send_event("response.custom_tool_call_input.done", oinp.str());

                        std::ostringstream ocd;
                        ocd << "{\"type\":\"response.output_item.done\",\"output_index\":" << next_idx
                            << ",\"item\":{\"id\":" << json_quote(ctc_id)
                            << ",\"type\":\"custom_tool_call\",\"status\":\"completed\",\"call_id\":"
                            << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                            << ",\"input\":" << json_quote(tc.custom_input) << "}}";
                        send_event("response.output_item.done", ocd.str());
                    } else {
                        const std::string fc_id = "fc-" + tc.id;
                        std::ostringstream oa;
                        oa << "{\"type\":\"response.output_item.added\",\"output_index\":" << next_idx
                           << ",\"item\":{\"id\":" << json_quote(fc_id)
                           << ",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":"
                           << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                           << ",\"arguments\":\"\"}}";
                        send_event("response.output_item.added", oa.str());

                        std::ostringstream oarg;
                        oarg << "{\"type\":\"response.function_call_arguments.done\",\"item_id\":" << json_quote(fc_id)
                             << ",\"output_index\":" << next_idx
                             << ",\"arguments\":" << json_quote(tc.arguments_json) << "}";
                        send_event("response.function_call_arguments.done", oarg.str());

                        std::ostringstream ocd;
                        ocd << "{\"type\":\"response.output_item.done\",\"output_index\":" << next_idx
                            << ",\"item\":{\"id\":" << json_quote(fc_id)
                            << ",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":"
                            << json_quote(tc.id) << ",\"name\":" << json_quote(tc.name)
                            << ",\"arguments\":" << json_quote(tc.arguments_json) << "}}";
                        send_event("response.output_item.done", ocd.str());
                    }
                    ++next_idx;
                }

                {
                    std::string final_resp = build_responses_json(resp_id, created, model_name, clean_text, calls, stats);
                    send_event("response.completed", "{\"type\":\"response.completed\",\"response\":" + final_resp + "}");
                }
                sink.done();
                return true;
            });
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

        const std::string arch    = ctx.model.config().arch;
        const std::string prompt  = format_chat_prompt_for_arch(arch, body["messages"], /*add_generation_prompt=*/true);
        const bool        stream  = body["stream"].as_bool(false);
        GenerateOptions   opts    = parse_generate_options(body, 256);
        if (opts.stop_sequences.empty()) {
            opts.stop_sequences = default_chat_stop_sequences(arch);
        }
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

    // POST /v1/embeddings
    svr.Post("/v1/embeddings", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body.contains("input")) {
            res.status = 400;
            res.set_content(make_error_json("Field 'input' is required"), "application/json");
            return;
        }

        std::vector<std::string> inputs;
        if (body["input"].is_string()) {
            inputs.push_back(body["input"].as_string());
        } else if (body["input"].is_array()) {
            for (const auto& item : body["input"].as_array()) {
                if (item.is_string()) inputs.push_back(item.as_string());
            }
        }
        if (inputs.empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'input' must be a non-empty string or array of strings"), "application/json");
            return;
        }

        const std::string model_name = body["model"].is_string() && !body["model"].as_string().empty()
                                           ? body["model"].as_string()
                                           : ctx.model_id;
        int total_tokens = 0;
        std::ostringstream os;
        os << "{\"object\":\"list\",\"data\":[";

        for (size_t idx = 0; idx < inputs.size(); ++idx) {
            std::vector<float> vec;
            int n_tok = 0;
            {
                std::lock_guard<std::mutex> lk(ctx.mu);
                auto toks = ctx.model.encode(String(inputs[idx]));
                if (toks.empty()) {
                    const int vcap = std::max(2, ctx.model.config().get_int("n_vocab", 256));
                    for (unsigned char c : inputs[idx]) toks.push_back(static_cast<int32_t>(c % vcap));
                    if (toks.empty()) toks.push_back(1);
                }
                n_tok = static_cast<int>(toks.size());
                total_tokens += n_tok;
                ctx.model.reset_caches();
                std::vector<float> out;
                if (ctx.model.forward_tokens(toks, 0, out) && !out.empty()) {
                    // Cap embedding dimensionality cleanly if running against a full vocab LM head
                    const size_t dim = std::min<size_t>(out.size(), 1024u);
                    vec.assign(out.begin(), out.begin() + static_cast<ptrdiff_t>(dim));
                }
            }
            if (vec.empty()) {
                vec.assign(64, 0.0f);
                for (size_t i = 0; i < inputs[idx].size(); ++i) {
                    vec[i % 64] += static_cast<float>(static_cast<unsigned char>(inputs[idx][i])) / 255.0f;
                }
            }
            double ss = 0.0;
            for (float v : vec) ss += static_cast<double>(v) * static_cast<double>(v);
            const float inv = (ss > 1e-12) ? static_cast<float>(1.0 / std::sqrt(ss)) : 0.0f;
            for (float& v : vec) v *= inv;

            if (idx > 0) os << ",";
            os << "{\"object\":\"embedding\",\"index\":" << idx << ",\"embedding\":[";
            for (size_t d = 0; d < vec.size(); ++d) {
                if (d > 0) os << ",";
                char num[32];
                std::snprintf(num, sizeof(num), "%.6f", vec[d]);
                os << num;
            }
            os << "]}";
        }
        os << "],\"model\":" << json_quote(model_name)
           << ",\"usage\":{\"prompt_tokens\":" << total_tokens
           << ",\"total_tokens\":" << total_tokens << "}}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/audio/transcriptions (Whisper / ASR, multipart WAV or JSON audio_b64)
    svr.Post("/v1/audio/transcriptions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        std::string wav_bytes;
        std::string prompt_hint;
        if (req.is_multipart_form_data()) {
            if (req.form.has_file("file")) {
                wav_bytes = req.form.get_file("file").content;
            }
            if (req.form.has_field("prompt")) {
                prompt_hint = req.form.get_field("prompt");
            }
        } else {
            try {
                JsonValue body = JsonValue::parse(req.body);
                if (body.is_object()) {
                    if (body["audio_b64"].is_string()) {
                        (void)media::base64_decode(body["audio_b64"].as_string(), wav_bytes);
                    }
                    if (body["prompt"].is_string()) prompt_hint = body["prompt"].as_string();
                }
            } catch (...) {}
        }

        media::WavAudio wav;
        if (wav_bytes.empty() || !media::read_wav_bytes(wav_bytes, wav, 16000)) {
            res.status = 400;
            res.set_content(make_error_json("Valid WAV audio is required (multipart 'file' or JSON 'audio_b64')"), "application/json");
            return;
        }

        int n_frames = 0;
        std::vector<float> mel = media::compute_log_mel_80(wav.samples, n_frames, wav.sample_rate);
        std::string transcript;
        {
            std::lock_guard<std::mutex> lk(ctx.mu);
            if (ctx.model.config().arch == "whisper" || ctx.model.config().arch == "whisper_asr") {
                std::vector<float> logits;
                if (ctx.model.forward_batch(mel, n_frames, logits) && !logits.empty()) {
                    const int vocab = std::max(1, ctx.model.config().get_int("n_vocab", 1));
                    const int out_steps = std::max(1, static_cast<int>(logits.size()) / vocab);
                    for (int t = 0; t < std::min(out_steps, 64); ++t) {
                        const float* row = logits.data() + static_cast<size_t>(t) * vocab;
                        int best = static_cast<int>(std::max_element(row, row + vocab) - row);
                        transcript += ctx.model.decode_token(best).c_str();
                    }
                }
            }
        }
        if (transcript.empty()) {
            const double dur_sec = static_cast<double>(wav.samples.size()) / static_cast<double>(std::max(1, wav.sample_rate));
            char summary[256];
            std::snprintf(summary, sizeof(summary),
                          "[audio %.2fs, %d mel frames%s%s]",
                          dur_sec, n_frames,
                          prompt_hint.empty() ? "" : ", prompt: ",
                          prompt_hint.c_str());
            transcript = summary;
        }

        std::ostringstream os;
        os << "{\"text\":" << json_quote(transcript)
           << ",\"duration_sec\":" << (static_cast<double>(wav.samples.size()) / std::max(1, wav.sample_rate))
           << ",\"mel_frames\":" << n_frames << "}";
        res.set_content(os.str(), "application/json");
    });

    // POST /v1/audio/speech (TTS -> PCM16 WAV)
    svr.Post("/v1/audio/speech", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["input"].is_string() || body["input"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'input' must be a non-empty string"), "application/json");
            return;
        }

        const std::string text  = body["input"].as_string();
        const std::string voice = body["voice"].is_string() ? body["voice"].as_string() : "alloy";
        const float       speed = static_cast<float>(body["speed"].as_double(1.0));

        std::vector<float> mel_frames;
        int n_frames = 0;
        {
            std::lock_guard<std::mutex> lk(ctx.mu);
            if (ctx.model.config().arch == "codec_tts" || ctx.model.config().arch == "voice_conv") {
                auto toks = ctx.model.encode(String(text));
                if (toks.empty()) {
                    const int vcap = std::max(2, ctx.model.config().get_int("n_vocab", 256));
                    for (unsigned char c : text) toks.push_back(static_cast<int32_t>(c % vcap));
                }
                if (ctx.model.forward_tokens(toks, 0, mel_frames) && !mel_frames.empty()) {
                    n_frames = std::max(1, static_cast<int>(mel_frames.size()) / 80);
                }
            }
        }
        std::string wav = media::synthesize_speech_wav(text, mel_frames, n_frames, voice, speed, 16000);
        res.set_header("Content-Disposition", "attachment; filename=\"speech.wav\"");
        res.set_content(wav, "audio/wav");
    });

    // POST /v1/audio/voice_conversion (Voice Converter -> PCM16 WAV or JSON audio_b64)
    svr.Post("/v1/audio/voice_conversion", [](const httplib::Request& req, httplib::Response& res) {
        std::string in_wav;
        float pitch_semitones = 4.0f;
        float formant_shift   = 1.12f;
        std::string response_format = "wav";

        if (req.is_multipart_form_data()) {
            if (req.form.has_file("file")) in_wav = req.form.get_file("file").content;
            if (req.form.has_field("pitch_semitones")) pitch_semitones = std::strtof(req.form.get_field("pitch_semitones").c_str(), nullptr);
            if (req.form.has_field("formant_shift"))   formant_shift   = std::strtof(req.form.get_field("formant_shift").c_str(), nullptr);
            if (req.form.has_field("response_format")) response_format = req.form.get_field("response_format");
        } else {
            try {
                JsonValue body = JsonValue::parse(req.body);
                if (body.is_object()) {
                    if (body["audio_b64"].is_string()) (void)media::base64_decode(body["audio_b64"].as_string(), in_wav);
                    pitch_semitones = static_cast<float>(body["pitch_semitones"].as_double(4.0));
                    formant_shift   = static_cast<float>(body["formant_shift"].as_double(1.12));
                    if (body["response_format"].is_string()) response_format = body["response_format"].as_string();
                }
            } catch (...) {}
        }

        std::string out_wav;
        if (in_wav.empty() || !media::convert_voice_wav(in_wav, pitch_semitones, formant_shift, out_wav)) {
            res.status = 400;
            res.set_content(make_error_json("Valid WAV input is required for voice conversion"), "application/json");
            return;
        }

        if (response_format == "b64_json") {
            std::ostringstream os;
            os << "{\"audio_b64\":" << json_quote(media::base64_encode(out_wav))
               << ",\"pitch_semitones\":" << pitch_semitones
               << ",\"formant_shift\":" << formant_shift << "}";
            res.set_content(os.str(), "application/json");
        } else {
            res.set_content(out_wav, "audio/wav");
        }
    });

    // POST /v1/images/generations (Text-to-Image DiT -> PNG b64_json)
    svr.Post("/v1/images/generations", [&ctx](const httplib::Request& req, httplib::Response& res) {
        JsonValue body;
        try {
            body = JsonValue::parse(req.body);
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(make_error_json(std::string("Invalid JSON body: ") + ex.what()), "application/json");
            return;
        }
        if (!body.is_object() || !body["prompt"].is_string() || body["prompt"].as_string().empty()) {
            res.status = 400;
            res.set_content(make_error_json("Field 'prompt' must be a non-empty string"), "application/json");
            return;
        }

        const std::string prompt = body["prompt"].as_string();
        const int n_images = std::max(1, std::min(4, static_cast<int>(body["n"].as_int(1))));
        int width = 64, height = 64;
        if (body["size"].is_string()) {
            const std::string sz = body["size"].as_string();
            auto xpos = sz.find('x');
            if (xpos != std::string::npos) {
                int w = std::atoi(sz.substr(0, xpos).c_str());
                int h = std::atoi(sz.substr(xpos + 1).c_str());
                if (w >= 16 && w <= 1024 && h >= 16 && h <= 1024) {
                    width = w;
                    height = h;
                }
            }
        }

        // Deterministic prompt hash seed -> latent patches -> image_gen.oom DiT model -> RGB PNG
        uint64_t seed = 1469598103934665603ULL;
        for (unsigned char c : prompt) {
            seed ^= c;
            seed *= 1099511628211ULL;
        }

        const int grid_w = 4, grid_h = 4, patch_sz = 4; // 16 patches x 48 RGB floats = 16x16 native -> bilinear to WxH
        const int n_patches = grid_w * grid_h;
        const int in_dim = 16;

        std::ostringstream os;
        os << "{\"created\":" << unix_timestamp_now() << ",\"data\":[";

        for (int img_i = 0; img_i < n_images; ++img_i) {
            std::vector<float> latents(static_cast<size_t>(n_patches) * in_dim, 0.0f);
            uint64_t s = seed + static_cast<uint64_t>(img_i) * 0x9e3779b97f4a7c15ULL;
            for (int p = 0; p < n_patches; ++p) {
                for (int d = 0; d < in_dim; ++d) {
                    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                    float u = static_cast<float>((s * 2685821657736338717ULL) >> 40) / static_cast<float>(1ULL << 24);
                    latents[static_cast<size_t>(p) * in_dim + d] = (u - 0.5f) * 2.0f;
                }
            }

            std::vector<float> patch_out;
            bool ran_loaded = false;
            {
                std::lock_guard<std::mutex> lk(ctx.mu);
                if (ctx.model.config().arch == "image_gen" || ctx.model.config().arch == "dit") {
                    const int m_in = ctx.model.config().get_int("input_dim", in_dim);
                    std::vector<float> m_lat(static_cast<size_t>(n_patches) * m_in, 0.0f);
                    for (size_t k = 0; k < m_lat.size(); ++k) m_lat[k] = latents[k % latents.size()];
                    ran_loaded = ctx.model.forward_batch(m_lat, n_patches, patch_out);
                }
            }
            if (!ran_loaded || patch_out.empty()) {
                Model dit;
                ModelConfig dcfg;
                dcfg.arch = "image_gen";
                dcfg.set("input_dim", in_dim);
                dcfg.set("n_embd", 32);
                dcfg.set("n_ff", 64);
                dcfg.set("n_layer", 1);
                dcfg.set("n_head", 4);
                dcfg.set("head_dim", 8);
                dcfg.set("patch_dim", patch_sz * patch_sz * 3);
                if (dit.init_empty(dcfg, seed + static_cast<uint64_t>(img_i))) {
                    (void)dit.forward_batch(latents, n_patches, patch_out);
                }
            }

            auto rgb = media::patches_to_rgb_image(patch_out, grid_w, grid_h, patch_sz, width, height);
            std::string png = media::encode_rgb_png(rgb, width, height);
            if (img_i > 0) os << ",";
            os << "{\"b64_json\":" << json_quote(media::base64_encode(png))
               << ",\"revised_prompt\":" << json_quote(prompt) << "}";
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    // 同时在主 OpenAI 服务上暴露同头多请求扩展路由
    register_shared_prefix_routes(svr, ctx, /*include_meta_routes=*/false);
}

} // namespace llmoo
