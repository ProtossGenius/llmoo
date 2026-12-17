// FILE_PATH: src/edit/context_manager.cpp
#include "llmoo/edit/context_manager.hpp"
#include "llmoo/edit/protocol.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace llmoo::edit {

namespace {

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
    }
    return lines;
}

std::string resolve_read_path(const std::string& workspace_root, const std::string& file_path) {
    std::filesystem::path p(file_path);
    if (p.is_absolute()) return p.string();
    return (std::filesystem::path(workspace_root) / p).string();
}

} // namespace

ContextManager::ContextManager()
    : system_protocol_(Protocol::system_protocol_prompt()) {}

void ContextManager::set_system_protocol(std::string protocol_text) {
    system_protocol_ = std::move(protocol_text);
}

std::vector<SectionInfo> ContextManager::scan_sections(const std::string& file_content) {
    std::vector<SectionInfo> sections;
    auto lines = split_lines(file_content);
    const std::string marker = "// === SECTION:";
    for (size_t i = 0; i < lines.size(); ++i) {
        size_t p = lines[i].find(marker);
        if (p != std::string::npos) {
            std::string rest = lines[i].substr(p + marker.size());
            size_t end_mark = rest.find("===");
            if (end_mark != std::string::npos) {
                rest = rest.substr(0, end_mark);
            }
            size_t b = 0;
            while (b < rest.size() && rest[b] == ' ') ++b;
            size_t e = rest.size();
            while (e > b && rest[e - 1] == ' ') --e;
            std::string name = rest.substr(b, e - b);
            if (!sections.empty()) {
                sections.back().end_line = static_cast<int>(i);
            }
            sections.push_back(SectionInfo{std::move(name), static_cast<int>(i + 1), static_cast<int>(lines.size())});
        }
    }
    return sections;
}

bool ContextManager::read_file_chunk(const std::string& workspace_root,
                                     const std::string& file_path,
                                     int                line_start,
                                     int                line_end,
                                     std::string&       out_ref_id,
                                     std::string*       out_error) {
    const std::string full_path = resolve_read_path(workspace_root, file_path);
    std::ifstream ifs(full_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Cannot open file for reading: " + full_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string content = oss.str();
    auto lines = split_lines(content);
    const int total = static_cast<int>(lines.size());

    int s = (line_start > 0) ? line_start : 1;
    int e = (line_end > 0) ? std::min(line_end, total) : total;
    if (total == 0) {
        s = 0;
        e = 0;
    } else if (s > total) {
        if (out_error) {
            *out_error = "Requested line_start " + std::to_string(s) +
                         " exceeds file line count " + std::to_string(total);
        }
        return false;
    }

    std::string ref_id = "file:" + file_path;
    if (line_start > 0 || line_end > 0) {
        ref_id += ":" + std::to_string(s) + "-" + std::to_string(e);
    }

    std::ostringstream formatted;
    auto sections = scan_sections(content);
    if (!sections.empty()) {
        formatted << "// Sections:";
        for (const auto& sec : sections) {
            formatted << " [" << sec.name << ":" << sec.start_line << "-" << sec.end_line << "]";
        }
        formatted << "\n";
    }
    for (int ln = s; ln <= e && ln > 0; ++ln) {
        formatted << ln << ": " << lines[static_cast<size_t>(ln - 1)] << "\n";
    }

    // 防止旧版本残留导致提示词膨胀：
    // - 全量读取时移除该文件的全部旧块（全量 + 分段）
    // - 分段读取时移除该文件的旧全量块以及同 ref_id 旧块
    const std::string full_ref   = "file:" + file_path;
    const std::string range_pref = full_ref + ":";
    const bool        is_full    = (line_start <= 0 && line_end <= 0);
    chunks_.erase(
        std::remove_if(chunks_.begin(), chunks_.end(),
                       [&](const ContextChunk& c) {
                           if (c.ref_id == ref_id || c.ref_id == full_ref) return true;
                           if (is_full && c.ref_id.rfind(range_pref, 0) == 0) return true;
                           return false;
                       }),
        chunks_.end());
    chunks_.push_back(ContextChunk{ref_id, "file", formatted.str()});
    out_ref_id = ref_id;
    return true;
}

std::string ContextManager::add_exec_chunk(const std::string& command,
                                           int                exit_code,
                                           const std::string& output,
                                           size_t             max_chars) {
    exec_counter_ += 1;
    std::string ref_id = "exec:" + std::to_string(exec_counter_);
    std::ostringstream oss;
    oss << "$ " << command << "\n"
        << "exit_code: " << exit_code << "\n";
    if (output.size() > max_chars) {
        oss << output.substr(0, max_chars / 2)
            << "\n... [truncated " << (output.size() - max_chars) << " chars] ...\n"
            << output.substr(output.size() - max_chars / 2);
    } else {
        oss << output;
    }
    if (!output.empty() && output.back() != '\n') oss << "\n";
    chunks_.push_back(ContextChunk{ref_id, "exec", oss.str()});
    return ref_id;
}

bool ContextManager::drop_chunk(const std::string& ref_id, std::string* out_error) {
    auto it = std::find_if(chunks_.begin(), chunks_.end(),
                           [&](const ContextChunk& c) { return c.ref_id == ref_id; });
    if (it == chunks_.end()) {
        if (out_error) *out_error = "Context ref not found (or not droppable): " + ref_id;
        return false;
    }
    chunks_.erase(it);
    return true;
}

size_t ContextManager::prune_for_budget(size_t max_chars) {
    size_t total = 0;
    for (const auto& c : chunks_) total += c.content.size() + c.ref_id.size() + 16;
    size_t dropped = 0;
    while (total > max_chars && chunks_.size() > 1) {
        // 优先淘汰最旧的 exec 块（尽量保留最新 2 个 exec 块），再淘汰最旧的 file 块
        size_t exec_count = 0;
        for (const auto& c : chunks_) {
            if (c.kind == "exec") ++exec_count;
        }
        auto victim = chunks_.end();
        if (exec_count > 2) {
            victim = std::find_if(chunks_.begin(), chunks_.end(),
                                  [](const ContextChunk& c) { return c.kind == "exec"; });
        }
        if (victim == chunks_.end()) {
            victim = chunks_.begin();
        }
        total -= (victim->content.size() + victim->ref_id.size() + 16);
        chunks_.erase(victim);
        ++dropped;
    }
    return dropped;
}

std::vector<std::string> ContextManager::loaded_refs() const {
    std::vector<std::string> refs;
    refs.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        refs.push_back(c.ref_id);
    }
    return refs;
}

std::string ContextManager::build_prompt(const TaskTree&    task_tree,
                                         const std::string& turn_input,
                                         const std::string& workspace_summary) const {
    std::ostringstream oss;
    // Layer 1: 固定系统协议
    oss << "=== SYSTEM PROTOCOL ===\n"
        << system_protocol_ << "\n";

    // Layer 2: 常驻文件/片段区（尽量尾部追加）
    oss << "=== CONTEXT BLOCKS ===\n";
    if (chunks_.empty()) {
        oss << "(empty)\n";
    } else {
        for (const auto& c : chunks_) {
            oss << "[REF: " << c.ref_id << "]\n"
                << c.content
                << "[/REF]\n";
        }
    }
    oss << "\n";

    if (!workspace_summary.empty()) {
        oss << "=== WORKSPACE FILES (already on disk; use <@@READ> + <@@REPLACE> to edit instead of recreating) ===\n"
            << workspace_summary << "\n";
    }

    // Layer 3: 常驻任务树（强制常驻不可删）
    oss << task_tree.render_for_prompt() << "\n";

    // Layer 4: 本轮指令/用户选择
    oss << "=== CURRENT TURN ===\n"
        << turn_input << "\n"
        << "=== ASSISTANT ===\n";
    return oss.str();
}

} // namespace llmoo::edit
