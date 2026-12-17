// FILE_PATH: src/edit/workspace_executor.cpp
#include "llmoo/edit/workspace_executor.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <sys/wait.h>

namespace llmoo::edit {

namespace fs = std::filesystem;

WorkspaceExecutor::WorkspaceExecutor(std::string workspace_root) {
    std::error_code ec;
    fs::path p(workspace_root.empty() ? "." : workspace_root);
    fs::create_directories(p, ec);
    fs::path canonical = fs::weakly_canonical(p, ec);
    workspace_root_ = ec ? p.string() : canonical.string();
}

bool WorkspaceExecutor::is_writable_path(const std::string& rel_or_abs_path,
                                         std::string&       out_resolved,
                                         std::string*       out_error) const {
    if (rel_or_abs_path.empty()) {
        if (out_error) *out_error = "Empty file path";
        return false;
    }
    std::error_code ec;
    fs::path root(workspace_root_);
    fs::path target(rel_or_abs_path);
    if (!target.is_absolute()) {
        target = root / target;
    }
    fs::path norm_root   = fs::weakly_canonical(root, ec);
    fs::path norm_target = fs::weakly_canonical(target, ec);
    if (ec) {
        if (out_error) *out_error = "Failed to canonicalize path: " + ec.message();
        return false;
    }

    auto r_it = norm_root.begin();
    auto t_it = norm_target.begin();
    for (; r_it != norm_root.end(); ++r_it, ++t_it) {
        if (t_it == norm_target.end() || *r_it != *t_it) {
            if (out_error) {
                *out_error = "Write denied outside workspace root (" + norm_root.string() +
                             "): " + norm_target.string();
            }
            return false;
        }
    }
    out_resolved = norm_target.string();
    return true;
}

std::vector<std::string> WorkspaceExecutor::list_files(size_t max_files) const {
    std::vector<std::string> out;
    std::error_code ec;
    fs::path root(workspace_root_);
    if (!fs::exists(root, ec)) return out;

    for (auto it = fs::recursive_directory_iterator(
             root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (it->is_directory(ec)) {
            if (name == ".git" || name == "build" || name == "node_modules") {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (it->is_regular_file(ec)) {
            fs::path rel = fs::relative(it->path(), root, ec);
            if (!ec) {
                out.push_back(rel.generic_string());
                if (out.size() >= max_files) break;
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool WorkspaceExecutor::read_full_file(const std::string& path,
                                       std::string&       out_content,
                                       std::string*       out_error) const {
    fs::path target(path);
    if (!target.is_absolute()) {
        target = fs::path(workspace_root_) / target;
    }
    std::ifstream ifs(target, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_error) *out_error = "Cannot read file: " + target.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out_content = oss.str();
    return true;
}

bool WorkspaceExecutor::create_file(const std::string& path,
                                    const std::string& content,
                                    std::string*       out_error) const {
    std::string resolved;
    if (!is_writable_path(path, resolved, out_error)) return false;

    std::error_code ec;
    fs::path p(resolved);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(resolved, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (out_error) *out_error = "Failed to open file for writing: " + resolved;
        return false;
    }
    ofs << content;
    if (!content.empty() && content.back() != '\n') {
        ofs << '\n';
    }
    return ofs.good();
}

bool WorkspaceExecutor::replace_in_file(const std::string& path,
                                        const std::string& search,
                                        const std::string& to,
                                        std::string*       out_error,
                                        bool               replace_all) const {
    std::string resolved;
    if (!is_writable_path(path, resolved, out_error)) return false;

    std::string content;
    if (!read_full_file(resolved, content, out_error)) return false;

    auto is_blank = [](const std::string& s) {
        for (unsigned char c : s) {
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
        }
        return true;
    };
    if (is_blank(search)) {
        if (out_error) *out_error = path + " 替换失败，原因是 search 为空";
        return false;
    }
    size_t pos = content.find(search);
    if (pos == std::string::npos) {
        if (out_error) {
            *out_error = path + " 替换失败（" + (replace_all ? "replace_all" : "replace_one") +
                         "），未找到匹配的 <@@SEARCH> 片段";
        }
        return false;
    }
    std::string updated;
    if (!replace_all) {
        size_t next_pos = content.find(search, pos + 1);
        if (next_pos != std::string::npos) {
            size_t count = 1;
            size_t scan  = next_pos;
            while (scan != std::string::npos) {
                ++count;
                scan = content.find(search, scan + 1);
            }
            if (out_error) {
                *out_error = path + " 替换失败（replace_one），<@@SEARCH> 命中了 " +
                             std::to_string(count) +
                             " 处（必须唯一命中）；请补充更多上下文确保唯一匹配，或改用 <@@REPLACE_ALL>";
            }
            return false;
        }
        updated = content.substr(0, pos) + to + content.substr(pos + search.size());
    } else {
        updated.reserve(content.size());
        size_t cur = 0;
        while (pos != std::string::npos) {
            updated.append(content, cur, pos - cur);
            updated.append(to);
            cur = pos + search.size();
            pos = content.find(search, cur);
        }
        updated.append(content, cur, content.size() - cur);
    }
    std::ofstream ofs(resolved, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (out_error) *out_error = "Failed to write updated file: " + resolved;
        return false;
    }
    ofs << updated;
    return ofs.good();
}

bool WorkspaceExecutor::exec_command(const std::string& command,
                                     int&               out_exit_code,
                                     std::string&       out_output) const {
    out_output.clear();
    out_exit_code = -1;
    // 在工作区目录内执行，并将 stderr 合并到 stdout
    std::string full_cmd = "cd '" + workspace_root_ + "' && { " + command + "; } 2>&1";
    FILE* pipe = ::popen(full_cmd.c_str(), "r");
    if (!pipe) {
        out_output = "Failed to launch shell command";
        return false;
    }
    std::array<char, 4096> buf{};
    while (size_t n = std::fread(buf.data(), 1, buf.size(), pipe)) {
        out_output.append(buf.data(), n);
    }
    int status = ::pclose(pipe);
    if (WIFEXITED(status)) {
        out_exit_code = WEXITSTATUS(status);
    } else {
        out_exit_code = status;
    }
    return true;
}

} // namespace llmoo::edit
