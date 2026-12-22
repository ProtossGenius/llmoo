#include "llmoo/server/chat_template.hpp"

#include <algorithm>
#include <cctype>

namespace llmoo {

namespace {

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool starts_with(const std::string& s, const char* pfx) {
    return s.rfind(pfx, 0) == 0;
}

} // namespace

std::string format_model_chat_prompt(const std::string&              arch,
                                     const std::vector<ChatMessage>& messages,
                                     bool                            add_generation_prompt) {
    const std::string a = to_lower_copy(arch);
    std::string out;

    // 1. Gemma 2 / 3 / 4: <start_of_turn>{user|model}\n...\n<end_of_turn>\n
    if (starts_with(a, "gemma")) {
        std::string sys_prefix;
        for (const auto& m : messages) {
            if (m.role == "system") {
                if (!sys_prefix.empty()) sys_prefix += "\n";
                sys_prefix += m.content;
                continue;
            }
            const std::string grole = (m.role == "assistant" || m.role == "model") ? "model" : "user";
            out += "<start_of_turn>" + grole + "\n";
            if (grole == "user" && !sys_prefix.empty()) {
                out += sys_prefix + "\n\n";
                sys_prefix.clear();
            }
            out += m.content + "<end_of_turn>\n";
        }
        if (add_generation_prompt) {
            out += "<start_of_turn>model\n";
        }
        return out;
    }

    // 2. Llama 3 / 4: <|begin_of_text|><|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>
    if (starts_with(a, "llama")) {
        out += "<|begin_of_text|>";
        for (const auto& m : messages) {
            const std::string role = m.role.empty() ? "user" : m.role;
            out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
        }
        if (add_generation_prompt) {
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        return out;
    }

    // 3. Mistral / Ministral: [INST] ... [/INST]
    if (starts_with(a, "mistral") || starts_with(a, "ministral")) {
        std::string sys;
        for (const auto& m : messages) {
            if (m.role == "system") {
                if (!sys.empty()) sys += "\n";
                sys += m.content;
            } else if (m.role == "assistant") {
                out += " " + m.content + "</s>";
            } else {
                out += "[INST] ";
                if (!sys.empty()) {
                    out += sys + "\n\n";
                    sys.clear();
                }
                out += m.content + " [/INST]";
            }
        }
        return out;
    }

    // 4. DeepSeek (V2 / V3 / R1): <｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜>
    if (starts_with(a, "deepseek")) {
        for (const auto& m : messages) {
            if (m.role == "system") {
                out += m.content + "\n\n";
            } else if (m.role == "assistant") {
                out += "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>" + m.content + "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
            } else {
                out += "<\xef\xbd\x9c" "User\xef\xbd\x9c>" + m.content;
            }
        }
        if (add_generation_prompt) {
            out += "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
        }
        return out;
    }

    // 5. HunYuan Dense / HY-MT1.5: <|startoftext|><|extra_4|>{user}<|extra_0|>
    if (starts_with(a, "hunyuan")) {
        out += "<|startoftext|>";
        for (const auto& m : messages) {
            if (m.role == "system") {
                out += m.content + "<|extra_4|>";
            } else if (m.role == "assistant") {
                out += m.content + "<|eos|>";
            } else {
                out += m.content + "<|extra_0|>";
            }
        }
        return out;
    }

    // 6. Default: ChatML (Qwen2 / Qwen2.5 / Qwen3 / Qwen3.5 / Qwen4)
    for (const auto& m : messages) {
        const std::string role = m.role.empty() ? "user" : m.role;
        out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

std::vector<std::string> default_chat_stop_sequences(const std::string& arch) {
    const std::string a = to_lower_copy(arch);
    if (starts_with(a, "gemma"))     return {"<end_of_turn>", "<eos>"};
    if (starts_with(a, "llama"))     return {"<|eot_id|>", "<|end_of_text|>"};
    if (starts_with(a, "mistral") || starts_with(a, "ministral")) return {"</s>"};
    if (starts_with(a, "deepseek"))  return {"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"};
    if (starts_with(a, "hunyuan"))   return {"<|eos|>", "<|extra_0|>"};
    return {"<|im_end|>"};
}

} // namespace llmoo
