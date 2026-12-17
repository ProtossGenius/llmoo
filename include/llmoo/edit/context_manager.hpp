// FILE_PATH: include/llmoo/edit/context_manager.hpp
#pragma once

#include "llmoo/edit/task_tree.hpp"
#include <string>
#include <vector>

namespace llmoo::edit {

struct ContextChunk {
    std::string ref_id;   // 如 "file:compiler.cpp:1-120" 或 "exec:1"
    std::string kind;     // "file" | "exec" | "note"
    std::string content;
};

struct SectionInfo {
    std::string name;
    int         start_line = 0;
    int         end_line   = 0;
};

class ContextManager {
public:
    ContextManager();

    void set_system_protocol(std::string protocol_text);
    const std::string& system_protocol() const noexcept { return system_protocol_; }

    // 按需读取文件或行段（尾部追加到 Layer 2，保护 KV 前缀）
    bool read_file_chunk(const std::string& workspace_root,
                         const std::string& file_path,
                         int                line_start,
                         int                line_end,
                         std::string&       out_ref_id,
                         std::string*       out_error = nullptr);

    // 将 <@@EXEC> 执行结果作为可卸载上下文块追加到 Layer 2
    std::string add_exec_chunk(const std::string& command,
                               int                exit_code,
                               const std::string& output,
                               size_t             max_chars = 6000);

    // 卸载 Layer 2 指定上下文块（拒绝删除 Layer 1 与 Layer 3）
    bool drop_chunk(const std::string& ref_id, std::string* out_error = nullptr);

    // 按字符预算自动淘汰最旧的 exec/file 块（保留最近 exec 结果），防止上下文突破 max_ctx
    size_t prune_for_budget(size_t max_chars);

    // 返回所有可卸载的 Layer 2 ref_id（供 <@@DROP><@@REF> Trie 使用）
    std::vector<std::string> loaded_refs() const;

    // 扫描单文件内 `// === SECTION: <name> ===` 分区索引
    static std::vector<SectionInfo> scan_sections(const std::string& file_content);

    // 严格按 4 层稳定性组装 Prompt：
    // [1. 固定系统协议] -> [2. 常驻文件/片段区] -> [工作区目录索引] -> [3. 常驻任务树] -> [4. 本轮指令/用户选择]
    std::string build_prompt(const TaskTree&    task_tree,
                             const std::string& turn_input,
                             const std::string& workspace_summary = "") const;

    const std::vector<ContextChunk>& chunks() const noexcept { return chunks_; }

private:
    std::string               system_protocol_;
    std::vector<ContextChunk> chunks_;
    int                       exec_counter_ = 0;
};

} // namespace llmoo::edit
