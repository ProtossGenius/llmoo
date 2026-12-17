// FILE_PATH: include/llmoo/edit/task_tree.hpp
#pragma once

#include "llmoo/edit/protocol.hpp"
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmoo::edit {

enum class TaskStatus {
    PENDING,
    IN_PROGRESS,
    DONE,
    FAILED,
};

struct TaskNode {
    std::string              id;
    std::string              parent_id;
    std::string              title;
    std::string              description;
    TaskStatus               status = TaskStatus::PENDING;
    std::vector<std::string> children;
};

class TaskTree {
public:
    TaskTree();

    void init_root(const std::string& title, const std::string& description);

    bool apply(const EditBlock& task_block, std::string* out_error = nullptr);

    // 返回所有已有节点 ID（含 ROOT），供 <@@PARENT> Trie 约束使用
    std::vector<std::string> all_ids() const;

    // 深度优先查找下一个待办叶子节点；若全部完成则返回 std::nullopt
    std::optional<TaskNode> next_pending_leaf() const;

    // 是否所有节点均已完成
    bool all_done() const;

    // 渲染为 Layer 3 [常驻任务树] 文本（强制常驻，不可 <@@DROP>）
    std::string render_for_prompt() const;

    // 持久化序列化
    nlohmann::json to_json() const;
    bool           from_json(const nlohmann::json& j);

    const TaskNode* find(const std::string& id) const;

private:
    std::string                               root_id_ = "ROOT";
    std::unordered_map<std::string, TaskNode> nodes_;

    void render_node(const std::string& id, int depth, std::string& out) const;
    std::optional<TaskNode> find_next_leaf_dfs(const std::string& id) const;
    void propagate_parent_completion(const std::string& parent_id);
};

} // namespace llmoo::edit
