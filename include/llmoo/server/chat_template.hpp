#pragma once

#include <string>
#include <vector>

namespace llmoo {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Format chat conversation into the native prompt template of the loaded model family:
// Qwen/ChatML, Gemma 3/4, Llama 3/4, Mistral/Ministral, DeepSeek, HunYuan.
std::string format_model_chat_prompt(const std::string&              arch,
                                     const std::vector<ChatMessage>& messages,
                                     bool                            add_generation_prompt = true);

// Default end-of-turn stop sequences for the loaded model family.
std::vector<std::string> default_chat_stop_sequences(const std::string& arch);

} // namespace llmoo
