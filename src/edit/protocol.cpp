// FILE_PATH: src/edit/protocol.cpp
#include "llmoo/edit/protocol.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>

namespace llmoo::edit {

namespace {

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// 去除代码体紧贴开/闭标签的首尾单个换行，保留代码自身缩进
std::string strip_edge_newline(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    if (b < e && s[b] == '\r') ++b;
    if (b < e && s[b] == '\n') ++b;
    if (e > b && s[e - 1] == '\n') --e;
    if (e > b && s[e - 1] == '\r') --e;
    return s.substr(b, e - b);
}

bool extract_subtag(const std::string& body,
                    const std::string& tag,
                    std::string&       out_val,
                    size_t             start_pos = 0,
                    size_t*            out_next_pos = nullptr) {
    const std::string open  = "<@@" + tag + ">";
    const std::string close = "</@@" + tag + ">";
    size_t p1 = body.find(open, start_pos);
    if (p1 == std::string::npos) return false;
    size_t content_start = p1 + open.size();
    size_t p2 = body.find(close, content_start);
    size_t close_len = close.size();
    if (p2 == std::string::npos) {
        // 容错小模型偶发漏写 @@ 的闭合子标签（如 </TITLE>、</DESC>）
        const std::string alt_close = "</" + tag + ">";
        p2 = body.find(alt_close, content_start);
        close_len = alt_close.size();
    }
    if (p2 == std::string::npos) return false;
    out_val = body.substr(content_start, p2 - content_start);
    if (out_next_pos) *out_next_pos = p2 + close_len;
    return true;
}

bool parse_line_range(const std::string& text, int& out_start, int& out_end) {
    std::string t = trim_copy(text);
    if (t.empty()) {
        out_start = 0;
        out_end   = 0;
        return true;
    }
    size_t dash = t.find('-');
    try {
        if (dash == std::string::npos) {
            int v = std::stoi(t);
            if (v <= 0) return false;
            out_start = v;
            out_end   = v;
            return true;
        }
        int s = std::stoi(trim_copy(t.substr(0, dash)));
        int e = std::stoi(trim_copy(t.substr(dash + 1)));
        if (s <= 0 || e < s) return false;
        out_start = s;
        out_end   = e;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

const std::vector<std::string>& Protocol::top_level_open_tags() {
    static const std::vector<std::string> kTags = {
        "<@@DESC>",
        "<@@REPLACE>",
        "<@@REPLACE_ALL>",
        "<@@CREATE>",
        "<@@READ>",
        "<@@DROP>",
        "<@@TASK>",
        "<@@EXEC>",
        "<@@SELECT>",
    };
    return kTags;
}

const std::vector<std::string>& Protocol::task_op_values() {
    static const std::vector<std::string> kOps = {
        "add",
        "done",
        "update",
        "fail",
    };
    return kOps;
}

std::string Protocol::system_protocol_prompt() {
    return
        "You are a structured code editing agent. Respond ONLY using paired <@@TAG>...</@@TAG> blocks.\n"
        "Allowed top-level blocks:\n"
        "1. <@@DESC>brief explanation</@@DESC>\n"
        "2. <@@READ><@@FILE>path</@@FILE>[<@@LINES>start-end</@@LINES>]</@@READ>\n"
        "3. <@@DROP><@@REF>context_ref_id</@@REF></@@DROP>\n"
        "4. <@@CREATE><@@FILE>path</@@FILE><@@CONTENT>\nfile content\n</@@CONTENT></@@CREATE>\n"
        "5. <@@REPLACE><@@FILE>path</@@FILE><@@SEARCH>\nexact unique original snippet\n</@@SEARCH><@@TO>\nreplacement snippet\n</@@TO></@@REPLACE>  (replace_one: fails if 0 or >1 matches)\n"
        "5b. <@@REPLACE_ALL><@@FILE>path</@@FILE><@@SEARCH>\nexact original snippet\n</@@SEARCH><@@TO>\nreplacement snippet\n</@@TO></@@REPLACE_ALL>  (replace_all: replaces all matches)\n"
        "6. <@@TASK><@@OP>add|done|update|fail</@@OP><@@ID>id</@@ID><@@PARENT>parent_id</@@PARENT>[<@@TITLE>title</@@TITLE>]<@@DESC>details</@@DESC></@@TASK>\n"
        "7. <@@EXEC>shell command</@@EXEC>\n"
        "8. <@@SELECT><@@QUESTION>question</@@QUESTION><@@OPT>opt1</@@OPT><@@OPT>opt2</@@OPT></@@SELECT>\n"
        "Rules:\n"
        "- NEVER use <@@CREATE> on a file that already appears in WORKSPACE FILES; always use <@@READ> (if needed) and <@@REPLACE> / <@@REPLACE_ALL> to edit existing files.\n"
        "- Keep tags minimal: emit at most 1 short <@@DESC> or <@@TASK> per turn, and spend most tokens on real code in <@@CREATE>/<@@REPLACE> and commands in <@@EXEC>.\n"
        "- Organize single-file sources with `// === SECTION: <name> ===` headers so you can <@@READ> by line range and <@@DROP> stale snippets.\n"
        "- <@@EXEC> runs automatically inside the sandbox; do NOT emit <@@SELECT> unless truly blocked.\n";
}

bool Protocol::parse(const std::string&      raw_output,
                     std::vector<EditBlock>& out_blocks,
                     std::string*            out_error) {
    out_blocks.clear();
    size_t pos = 0;
    const size_t n = raw_output.size();

    while (pos < n) {
        while (pos < n && std::isspace(static_cast<unsigned char>(raw_output[pos]))) ++pos;
        if (pos >= n) break;

        if (raw_output.compare(pos, 3, "<@@") != 0) {
            if (out_error) {
                *out_error = "Unexpected text outside <@@...> block at offset " + std::to_string(pos);
            }
            return false;
        }
        size_t gt = raw_output.find('>', pos + 3);
        if (gt == std::string::npos) {
            if (out_error) *out_error = "Unclosed opening tag at offset " + std::to_string(pos);
            return false;
        }
        std::string tag = raw_output.substr(pos + 3, gt - (pos + 3));
        std::string close_tag = "</@@" + tag + ">";
        size_t body_start = gt + 1;
        size_t close_pos  = raw_output.find(close_tag, body_start);
        if (close_pos == std::string::npos) {
            if (out_error) *out_error = "Missing closing tag " + close_tag;
            return false;
        }
        std::string body = raw_output.substr(body_start, close_pos - body_start);
        pos = close_pos + close_tag.size();

        EditBlock blk;
        if (tag == "DESC") {
            blk.type = BlockType::DESC;
            blk.text = trim_copy(body);
        } else if (tag == "EXEC") {
            blk.type = BlockType::EXEC;
            blk.text = trim_copy(body);
            if (blk.text.empty()) {
                if (out_error) *out_error = "<@@EXEC> command cannot be empty";
                return false;
            }
        } else if (tag == "DROP") {
            blk.type = BlockType::DROP;
            std::string ref;
            if (!extract_subtag(body, "REF", ref) || trim_copy(ref).empty()) {
                if (out_error) *out_error = "<@@DROP> requires non-empty <@@REF>";
                return false;
            }
            blk.ref = trim_copy(ref);
        } else if (tag == "READ") {
            blk.type = BlockType::READ;
            std::string file;
            if (!extract_subtag(body, "FILE", file) || trim_copy(file).empty()) {
                if (out_error) *out_error = "<@@READ> requires non-empty <@@FILE>";
                return false;
            }
            blk.file = trim_copy(file);
            std::string lines;
            if (extract_subtag(body, "LINES", lines)) {
                if (!parse_line_range(lines, blk.line_start, blk.line_end)) {
                    if (out_error) *out_error = "Invalid <@@LINES> range: " + lines;
                    return false;
                }
            }
        } else if (tag == "CREATE") {
            blk.type = BlockType::CREATE;
            std::string file, content;
            if (!extract_subtag(body, "FILE", file) || trim_copy(file).empty()) {
                if (out_error) *out_error = "<@@CREATE> requires non-empty <@@FILE>";
                return false;
            }
            if (!extract_subtag(body, "CONTENT", content)) {
                if (out_error) *out_error = "<@@CREATE> requires <@@CONTENT>";
                return false;
            }
            blk.file = trim_copy(file);
            blk.text = strip_edge_newline(content);
        } else if (tag == "REPLACE" || tag == "REPLACE_ALL") {
            blk.type        = BlockType::REPLACE;
            blk.replace_all = (tag == "REPLACE_ALL");
            std::string file, search, to;
            if (!extract_subtag(body, "FILE", file) || trim_copy(file).empty()) {
                if (out_error) *out_error = "<@@" + tag + "> requires non-empty <@@FILE>";
                return false;
            }
            if (!extract_subtag(body, "SEARCH", search)) {
                if (out_error) *out_error = "<@@" + tag + "> requires <@@SEARCH>";
                return false;
            }
            if (!extract_subtag(body, "TO", to)) {
                if (out_error) *out_error = "<@@" + tag + "> requires <@@TO>";
                return false;
            }
            blk.file   = trim_copy(file);
            blk.search = strip_edge_newline(search);
            blk.to     = strip_edge_newline(to);
        } else if (tag == "TASK") {
            blk.type = BlockType::TASK;
            std::string op, id, parent, title, desc;
            if (!extract_subtag(body, "OP", op)) {
                if (out_error) *out_error = "<@@TASK> requires <@@OP>";
                return false;
            }
            blk.task_op = trim_copy(op);
            const auto& valid_ops = task_op_values();
            if (std::find(valid_ops.begin(), valid_ops.end(), blk.task_op) == valid_ops.end()) {
                if (out_error) *out_error = "Invalid <@@TASK> <@@OP>: " + blk.task_op;
                return false;
            }
            if (!extract_subtag(body, "ID", id) || trim_copy(id).empty()) {
                if (out_error) *out_error = "<@@TASK> requires non-empty <@@ID>";
                return false;
            }
            blk.task_id = trim_copy(id);
            if (extract_subtag(body, "PARENT", parent)) {
                blk.task_parent = trim_copy(parent);
            }
            if (extract_subtag(body, "TITLE", title)) {
                blk.task_title = trim_copy(title);
            }
            if (extract_subtag(body, "DESC", desc)) {
                blk.task_desc = trim_copy(desc);
            }
        } else if (tag == "SELECT") {
            blk.type = BlockType::SELECT;
            std::string q;
            if (!extract_subtag(body, "QUESTION", q) || trim_copy(q).empty()) {
                if (out_error) *out_error = "<@@SELECT> requires non-empty <@@QUESTION>";
                return false;
            }
            blk.question = trim_copy(q);
            size_t cur = 0;
            std::string opt;
            while (extract_subtag(body, "OPT", opt, cur, &cur)) {
                std::string cleaned = trim_copy(opt);
                if (!cleaned.empty()) blk.options.push_back(std::move(cleaned));
            }
            if (blk.options.empty()) {
                if (out_error) *out_error = "<@@SELECT> requires at least one <@@OPT>";
                return false;
            }
        } else {
            if (out_error) *out_error = "Unknown top-level tag <@@" + tag + ">";
            return false;
        }
        out_blocks.push_back(std::move(blk));
    }

    return true;
}

} // namespace llmoo::edit
