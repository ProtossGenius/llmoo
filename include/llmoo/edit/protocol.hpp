// FILE_PATH: include/llmoo/edit/protocol.hpp
#pragma once

#include <string>
#include <vector>

namespace llmoo::edit {

enum class BlockType {
    DESC,
    REPLACE,
    CREATE,
    READ,
    DROP,
    TASK,
    EXEC,
    SELECT,
};

struct EditBlock {
    BlockType                type = BlockType::DESC;
    std::string              text;          // DESC / EXEC / CONTENT
    std::string              file;          // REPLACE / CREATE / READ
    std::string              search;        // REPLACE / REPLACE_ALL
    std::string              to;            // REPLACE / REPLACE_ALL
    bool                     replace_all = false; // false = replace_one (unique match), true = replace_all
    int                      line_start = 0; // READ (1-based, 0 means full file)
    int                      line_end   = 0; // READ (1-based inclusive)
    std::string              ref;           // DROP
    std::string              task_op;       // TASK: add | done | update | fail
    std::string              task_id;       // TASK
    std::string              task_parent;   // TASK
    std::string              task_title;    // TASK
    std::string              task_desc;     // TASK
    std::string              question;      // SELECT
    std::vector<std::string> options;       // SELECT
};

class Protocol {
public:
    static const std::vector<std::string>& top_level_open_tags();
    static const std::vector<std::string>& task_op_values();
    static std::string system_protocol_prompt();

    // 解析模型单轮完整输出中的成对 <@@...> 块；遇到未闭合或非法结构时返回 false 并填充 out_error
    static bool parse(const std::string&      raw_output,
                      std::vector<EditBlock>& out_blocks,
                      std::string*            out_error = nullptr);
};

} // namespace llmoo::edit
