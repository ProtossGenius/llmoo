// FILE_PATH: include/llmoo/edit/workspace_executor.hpp
#pragma once

#include <string>
#include <vector>

namespace llmoo::edit {

class WorkspaceExecutor {
public:
    explicit WorkspaceExecutor(std::string workspace_root);

    const std::string& workspace_root() const noexcept { return workspace_root_; }

    // 校验写/删目标路径是否严格位于 workspace_root 内（防路径穿越）
    bool is_writable_path(const std::string& rel_or_abs_path,
                          std::string&       out_resolved,
                          std::string*       out_error = nullptr) const;

    // 列出工作区内所有相对路径文件（供 <@@FILE> Token Trie 使用）
    std::vector<std::string> list_files(size_t max_files = 512) const;

    // 读取文件完整内容（供 <@@SEARCH> 原文滑窗投机使用）
    bool read_full_file(const std::string& path,
                        std::string&       out_content,
                        std::string*       out_error = nullptr) const;

    // 新建/覆写文件（仅限 workspace_root 内）
    bool create_file(const std::string& path,
                     const std::string& content,
                     std::string*       out_error = nullptr) const;

    // 精确替换（仅限 workspace_root 内；replace_all=false 时要求唯一命中，0 处或多处命中均报错）
    bool replace_in_file(const std::string& path,
                         const std::string& search,
                         const std::string& to,
                         std::string*       out_error   = nullptr,
                         bool               replace_all = false) const;

    // 在工作区目录内执行 Shell 命令，捕获 stdout + stderr 与退出码
    bool exec_command(const std::string& command,
                      int&               out_exit_code,
                      std::string&       out_output) const;

private:
    std::string workspace_root_;
};

} // namespace llmoo::edit
