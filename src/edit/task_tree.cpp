// FILE_PATH: src/edit/task_tree.cpp
#include "llmoo/edit/task_tree.hpp"
#include <algorithm>
#include <sstream>

namespace llmoo::edit {

namespace {

const char* status_to_str(TaskStatus s) {
    switch (s) {
        case TaskStatus::PENDING:     return "pending";
        case TaskStatus::IN_PROGRESS: return "in_progress";
        case TaskStatus::DONE:        return "done";
        case TaskStatus::FAILED:      return "failed";
    }
    return "pending";
}

TaskStatus str_to_status(const std::string& s) {
    if (s == "done")        return TaskStatus::DONE;
    if (s == "in_progress") return TaskStatus::IN_PROGRESS;
    if (s == "failed")      return TaskStatus::FAILED;
    return TaskStatus::PENDING;
}

const char* status_badge(TaskStatus s) {
    switch (s) {
        case TaskStatus::PENDING:     return "[ ]";
        case TaskStatus::IN_PROGRESS: return "[/]";
        case TaskStatus::DONE:        return "[x]";
        case TaskStatus::FAILED:      return "[!]";
    }
    return "[ ]";
}

} // namespace

TaskTree::TaskTree() {
    init_root("Main Task", "");
}

void TaskTree::init_root(const std::string& title, const std::string& description) {
    nodes_.clear();
    root_id_ = "ROOT";
    TaskNode root;
    root.id          = root_id_;
    root.parent_id   = "";
    root.title       = title.empty() ? "Main Task" : title;
    root.description = description;
    root.status      = TaskStatus::PENDING;
    nodes_[root_id_] = std::move(root);
}

bool TaskTree::apply(const EditBlock& blk, std::string* out_error) {
    if (blk.type != BlockType::TASK) {
        if (out_error) *out_error = "Block is not a TASK block";
        return false;
    }
    if (blk.task_id.empty()) {
        if (out_error) *out_error = "Task ID is empty";
        return false;
    }

    if (blk.task_op == "add") {
        std::string parent_id = blk.task_parent.empty() ? root_id_ : blk.task_parent;
        auto pit = nodes_.find(parent_id);
        if (pit == nodes_.end()) {
            if (out_error) *out_error = "Unknown parent task ID: " + parent_id;
            return false;
        }
        if (nodes_.count(blk.task_id)) {
            // 若已存在则原地更新内容
            auto& existing = nodes_[blk.task_id];
            if (!blk.task_title.empty()) existing.title = blk.task_title;
            if (!blk.task_desc.empty())  existing.description = blk.task_desc;
            return true;
        }
        TaskNode node;
        node.id          = blk.task_id;
        node.parent_id   = parent_id;
        node.title       = blk.task_title.empty() ? blk.task_id : blk.task_title;
        node.description = blk.task_desc;
        node.status      = TaskStatus::PENDING;
        nodes_[blk.task_id] = std::move(node);
        pit->second.children.push_back(blk.task_id);
        if (pit->second.status == TaskStatus::DONE) {
            pit->second.status = TaskStatus::IN_PROGRESS;
        }
        return true;
    }

    auto it = nodes_.find(blk.task_id);
    if (it == nodes_.end()) {
        if (out_error) *out_error = "Unknown task ID: " + blk.task_id;
        return false;
    }

    if (blk.task_op == "done") {
        it->second.status = TaskStatus::DONE;
        if (!blk.task_desc.empty()) it->second.description = blk.task_desc;
        propagate_parent_completion(it->second.parent_id);
        return true;
    }
    if (blk.task_op == "fail") {
        it->second.status = TaskStatus::FAILED;
        if (!blk.task_desc.empty()) it->second.description = blk.task_desc;
        return true;
    }
    if (blk.task_op == "update") {
        if (!blk.task_title.empty()) it->second.title = blk.task_title;
        if (!blk.task_desc.empty())  it->second.description = blk.task_desc;
        if (it->second.status == TaskStatus::PENDING) {
            it->second.status = TaskStatus::IN_PROGRESS;
        }
        return true;
    }

    if (out_error) *out_error = "Unsupported task op: " + blk.task_op;
    return false;
}

void TaskTree::propagate_parent_completion(const std::string& parent_id) {
    if (parent_id.empty()) return;
    auto it = nodes_.find(parent_id);
    if (it == nodes_.end() || it->second.children.empty()) return;
    bool all_children_done = true;
    for (const auto& cid : it->second.children) {
        auto cit = nodes_.find(cid);
        if (cit == nodes_.end() || cit->second.status != TaskStatus::DONE) {
            all_children_done = false;
            break;
        }
    }
    if (all_children_done) {
        it->second.status = TaskStatus::DONE;
        propagate_parent_completion(it->second.parent_id);
    }
}

std::vector<std::string> TaskTree::all_ids() const {
    std::vector<std::string> ids;
    ids.reserve(nodes_.size());
    for (const auto& kv : nodes_) {
        ids.push_back(kv.first);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::optional<TaskNode> TaskTree::find_next_leaf_dfs(const std::string& id) const {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return std::nullopt;
    const TaskNode& node = it->second;
    if (node.status == TaskStatus::DONE) return std::nullopt;

    if (node.children.empty()) {
        if (node.status == TaskStatus::PENDING || node.status == TaskStatus::IN_PROGRESS) {
            return node;
        }
        return std::nullopt;
    }
    for (const auto& cid : node.children) {
        auto found = find_next_leaf_dfs(cid);
        if (found.has_value()) return found;
    }
    return std::nullopt;
}

std::optional<TaskNode> TaskTree::next_pending_leaf() const {
    return find_next_leaf_dfs(root_id_);
}

bool TaskTree::all_done() const {
    auto it = nodes_.find(root_id_);
    return it != nodes_.end() && it->second.status == TaskStatus::DONE;
}

void TaskTree::render_node(const std::string& id, int depth, std::string& out) const {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    const TaskNode& node = it->second;
    out.append(static_cast<size_t>(depth * 2), ' ');
    out += status_badge(node.status);
    out += " ";
    out += node.id;
    out += ": ";
    out += node.title;
    if (!node.description.empty()) {
        out += " — ";
        out += node.description;
    }
    out += "\n";
    for (const auto& cid : node.children) {
        render_node(cid, depth + 1, out);
    }
}

std::string TaskTree::render_for_prompt() const {
    std::string out = "=== TASK TREE (PERSISTENT) ===\n";
    render_node(root_id_, 0, out);
    return out;
}

const TaskNode* TaskTree::find(const std::string& id) const {
    auto it = nodes_.find(id);
    return (it == nodes_.end()) ? nullptr : &it->second;
}

nlohmann::json TaskTree::to_json() const {
    nlohmann::json j;
    j["root_id"] = root_id_;
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& kv : nodes_) {
        const auto& n = kv.second;
        arr.push_back({
            {"id", n.id},
            {"parent_id", n.parent_id},
            {"title", n.title},
            {"description", n.description},
            {"status", status_to_str(n.status)},
            {"children", n.children},
        });
    }
    j["nodes"] = std::move(arr);
    return j;
}

bool TaskTree::from_json(const nlohmann::json& j) {
    if (!j.is_object() || !j.contains("nodes") || !j["nodes"].is_array()) return false;
    nodes_.clear();
    root_id_ = j.value("root_id", "ROOT");
    for (const auto& item : j["nodes"]) {
        TaskNode n;
        n.id          = item.value("id", "");
        n.parent_id   = item.value("parent_id", "");
        n.title       = item.value("title", "");
        n.description = item.value("description", "");
        n.status      = str_to_status(item.value("status", "pending"));
        if (item.contains("children") && item["children"].is_array()) {
            for (const auto& c : item["children"]) {
                n.children.push_back(c.get<std::string>());
            }
        }
        if (!n.id.empty()) {
            nodes_[n.id] = std::move(n);
        }
    }
    return nodes_.count(root_id_) > 0;
}

} // namespace llmoo::edit
