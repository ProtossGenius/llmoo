// FILE_PATH: tests/test_edit_agent.cpp
#include "llmoo/edit/constrained_decoder.hpp"
#include "llmoo/edit/context_manager.hpp"
#include "llmoo/edit/protocol.hpp"
#include "llmoo/edit/task_tree.hpp"
#include "llmoo/edit/workspace_executor.hpp"
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace llmoo::edit;

// 确定性字节级 Mock 模型：用于无 GGUF 依赖的快速单测（校验 FSM、Trie、Fast-Forward、投机等价性与前缀复用）
class MockByteEditModel final : public IEditModel {
public:
    static constexpr int32_t kEosId     = 256;
    static constexpr int     kVocabSize = 257;

    explicit MockByteEditModel(std::string scripted_output)
        : scripted_(std::move(scripted_output)) {}

    // 可选注入“非法 token 偏好”，用于验证 FSM Logit Mask 能正确纠正模型输出
    void set_corrupt_at_offset(size_t offset, int32_t bad_token) {
        corrupt_offsets_[offset] = bad_token;
    }

    std::vector<int32_t> encode(const std::string& text) const override {
        std::vector<int32_t> out;
        out.reserve(text.size());
        for (unsigned char c : text) out.push_back(static_cast<int32_t>(c));
        return out;
    }

    std::string decode_token(int32_t token_id) const override {
        if (token_id < 0 || token_id >= 256) return "";
        return std::string(1, static_cast<char>(token_id));
    }

    int  vocab_size() const override { return kVocabSize; }
    bool is_stop_token(int32_t token_id) const override { return token_id == kEosId; }

    void reset_caches() override {
        kv_tokens_.clear();
        prompt_len_ = 0;
        reset_calls_ += 1;
    }

    void truncate_caches(int n_past) override {
        if (n_past >= 0 && static_cast<size_t>(n_past) < kv_tokens_.size()) {
            kv_tokens_.resize(static_cast<size_t>(n_past));
        }
        truncate_calls_ += 1;
    }

    bool forward_tokens(const std::vector<int32_t>& tokens,
                        int                         n_past,
                        std::vector<float>&         out_logits) override {
        forward_calls_ += 1;
        apply_kv(tokens, n_past);
        if (prompt_len_ == 0) {
            prompt_len_ = kv_tokens_.size();
        }
        fill_logits_for_pos(kv_tokens_.size() - prompt_len_, out_logits);
        return true;
    }

    bool forward_tokens_greedy(const std::vector<int32_t>& tokens,
                               int                         n_past,
                               int32_t&                    out_next_token) override {
        std::vector<float> logits;
        if (!forward_tokens(tokens, n_past, logits) || logits.empty()) return false;
        int32_t best = 0;
        for (int v = 1; v < kVocabSize; ++v) {
            if (logits[static_cast<size_t>(v)] > logits[static_cast<size_t>(best)]) best = v;
        }
        out_next_token = best;
        return true;
    }

    bool prefill_fast_forward(const std::vector<int32_t>& forced_tokens,
                              int                         n_past,
                              std::vector<float>&         out_logits) override {
        fast_forward_calls_ += 1;
        apply_kv(forced_tokens, n_past);
        fill_logits_for_pos(kv_tokens_.size() - prompt_len_, out_logits);
        return true;
    }

    bool verify_draft_tokens(int32_t                     anchor_token,
                             const std::vector<int32_t>& draft_tokens,
                             int                         n_past,
                             int&                        out_accepted,
                             int32_t&                    out_next_token,
                             std::vector<float>*         out_next_logits) override {
        verify_calls_ += 1;
        out_accepted = 0;
        std::vector<float> logits;
        const int K = static_cast<int>(draft_tokens.size());
        for (int i = 0; i <= K; ++i) {
            int32_t tok = (i == 0) ? anchor_token : draft_tokens[static_cast<size_t>(i - 1)];
            apply_kv({tok}, n_past + i);
            fill_logits_for_pos(kv_tokens_.size() - prompt_len_, logits);
            int32_t pred = 0;
            for (int v = 1; v < kVocabSize; ++v) {
                if (logits[static_cast<size_t>(v)] > logits[static_cast<size_t>(pred)]) pred = v;
            }
            if (i < K && pred == draft_tokens[static_cast<size_t>(i)]) {
                out_accepted += 1;
                continue;
            }
            out_next_token = pred;
            if (out_next_logits) *out_next_logits = std::move(logits);
            truncate_caches(n_past + out_accepted + 1);
            return true;
        }
        return true;
    }

    void reset_script(std::string s) {
        scripted_   = std::move(s);
        prompt_len_ = 0;
    }

    int forward_calls() const { return forward_calls_; }
    int fast_forward_calls() const { return fast_forward_calls_; }
    int verify_calls() const { return verify_calls_; }

private:
    std::string                          scripted_;
    std::vector<int32_t>                 kv_tokens_;
    size_t                               prompt_len_         = 0;
    std::unordered_map<size_t, int32_t>  corrupt_offsets_;
    int                                  forward_calls_      = 0;
    int                                  fast_forward_calls_ = 0;
    int                                  verify_calls_       = 0;
    int                                  reset_calls_        = 0;
    int                                  truncate_calls_     = 0;

    void apply_kv(const std::vector<int32_t>& tokens, int n_past) {
        if (n_past < 0) n_past = 0;
        if (static_cast<size_t>(n_past) < kv_tokens_.size()) {
            kv_tokens_.resize(static_cast<size_t>(n_past));
        }
        kv_tokens_.insert(kv_tokens_.end(), tokens.begin(), tokens.end());
    }

    void fill_logits_for_pos(size_t gen_offset, std::vector<float>& out_logits) const {
        out_logits.assign(kVocabSize, -10.0f);
        if (gen_offset < scripted_.size()) {
            int32_t target = static_cast<unsigned char>(scripted_[gen_offset]);
            out_logits[static_cast<size_t>(target)] = 5.0f;
            auto it = corrupt_offsets_.find(gen_offset);
            if (it != corrupt_offsets_.end() && it->second >= 0 && it->second < kVocabSize) {
                out_logits[static_cast<size_t>(it->second)] = 9.0f; // 故意压过合法 token
            }
        } else {
            out_logits[static_cast<size_t>(kEosId)] = 10.0f;
        }
    }
};

TEST(EditAgentTest, ProtocolParseAllBlocks) {
    const std::string raw =
        "<@@DESC>Inspect and edit</@@DESC>\n"
        "<@@READ><@@FILE>compiler.cpp</@@FILE><@@LINES>1-20</@@LINES></@@READ>\n"
        "<@@REPLACE><@@FILE>compiler.cpp</@@FILE><@@SEARCH>\nint a = 1;\n</@@SEARCH><@@TO>\nint a = 2;\n</@@TO></@@REPLACE>\n"
        "<@@TASK><@@OP>add</@@OP><@@ID>T1</@@ID><@@PARENT>ROOT</@@PARENT><@@TITLE>Lexer</@@TITLE><@@DESC>Build lexer</@@DESC></@@TASK>\n"
        "<@@DROP><@@REF>file:compiler.cpp:1-20</@@REF></@@DROP>\n"
        "<@@EXEC>echo ok</@@EXEC>\n"
        "<@@SELECT><@@QUESTION>Pick one?</@@QUESTION><@@OPT>A</@@OPT><@@OPT>B</@@OPT></@@SELECT>\n";

    std::vector<EditBlock> blocks;
    std::string err;
    ASSERT_TRUE(Protocol::parse(raw, blocks, &err)) << err;
    ASSERT_EQ(blocks.size(), 7u);
    EXPECT_EQ(blocks[0].type, BlockType::DESC);
    EXPECT_EQ(blocks[1].type, BlockType::READ);
    EXPECT_EQ(blocks[1].line_start, 1);
    EXPECT_EQ(blocks[1].line_end, 20);
    EXPECT_EQ(blocks[2].type, BlockType::REPLACE);
    EXPECT_EQ(blocks[2].search, "int a = 1;");
    EXPECT_EQ(blocks[2].to, "int a = 2;");
    EXPECT_EQ(blocks[3].type, BlockType::TASK);
    EXPECT_EQ(blocks[3].task_op, "add");
    EXPECT_EQ(blocks[3].task_parent, "ROOT");
    EXPECT_EQ(blocks[4].type, BlockType::DROP);
    EXPECT_EQ(blocks[4].ref, "file:compiler.cpp:1-20");
    EXPECT_EQ(blocks[5].type, BlockType::EXEC);
    EXPECT_EQ(blocks[6].type, BlockType::SELECT);
    ASSERT_EQ(blocks[6].options.size(), 2u);

    // 非法未闭合标签必须报错
    std::vector<EditBlock> bad;
    EXPECT_FALSE(Protocol::parse("<@@DESC>unclosed", bad, &err));
}

TEST(EditAgentTest, TaskTreeLifecycleAndAutoNext) {
    TaskTree tree;
    tree.init_root("Bootstrap", "Build C-Mod compiler");

    EditBlock add1;
    add1.type = BlockType::TASK;
    add1.task_op = "add";
    add1.task_id = "T1";
    add1.task_parent = "ROOT";
    add1.task_title = "Stage 0";
    add1.task_desc = "Write compiler.cpp";
    ASSERT_TRUE(tree.apply(add1));

    EditBlock add2 = add1;
    add2.task_id = "T2";
    add2.task_title = "Stage 1";
    add2.task_desc = "Write compiler.cm";
    ASSERT_TRUE(tree.apply(add2));

    auto leaf1 = tree.next_pending_leaf();
    ASSERT_TRUE(leaf1.has_value());
    EXPECT_EQ(leaf1->id, "T1");

    EditBlock done1;
    done1.type = BlockType::TASK;
    done1.task_op = "done";
    done1.task_id = "T1";
    ASSERT_TRUE(tree.apply(done1));

    auto leaf2 = tree.next_pending_leaf();
    ASSERT_TRUE(leaf2.has_value());
    EXPECT_EQ(leaf2->id, "T2");
    EXPECT_FALSE(tree.all_done());

    EditBlock done2 = done1;
    done2.task_id = "T2";
    ASSERT_TRUE(tree.apply(done2));
    EXPECT_TRUE(tree.all_done());

    // JSON 序列化往返一致
    TaskTree restored;
    ASSERT_TRUE(restored.from_json(tree.to_json()));
    EXPECT_TRUE(restored.all_done());
}

TEST(EditAgentTest, ContextManagerFourLayersAndWorkspaceSecurity) {
    auto tmp_dir = std::filesystem::temp_directory_path() / "llmoo_edit_test_ws";
    std::filesystem::remove_all(tmp_dir);
    WorkspaceExecutor exec(tmp_dir.string());

    // 越界写入必须被拒绝
    std::string err;
    EXPECT_FALSE(exec.create_file("../escape.txt", "bad", &err));
    EXPECT_FALSE(exec.create_file("/tmp/llmoo_outside_denied.txt", "bad", &err));

    // 合法写入 + 分区扫描 + 按行读取 + 精确替换 + 卸载
    const std::string src =
        "// === SECTION: lexer ===\n"
        "int lex() { return 1; }\n"
        "// === SECTION: parser ===\n"
        "int parse() { return 2; }\n";
    ASSERT_TRUE(exec.create_file("compiler.cpp", src, &err)) << err;
    ASSERT_TRUE(exec.replace_in_file("compiler.cpp", "return 1;", "return 42;", &err)) << err;

    ContextManager ctx;
    std::string ref_id;
    ASSERT_TRUE(ctx.read_file_chunk(exec.workspace_root(), "compiler.cpp", 1, 2, ref_id, &err)) << err;
    EXPECT_EQ(ref_id, "file:compiler.cpp:1-2");
    EXPECT_EQ(ctx.loaded_refs().size(), 1u);

    TaskTree tree;
    tree.init_root("Test", "Check 4-layer order");
    std::string prompt = ctx.build_prompt(tree, "Do next step");

    size_t p_sys  = prompt.find("=== SYSTEM PROTOCOL ===");
    size_t p_ctx  = prompt.find("=== CONTEXT BLOCKS ===");
    size_t p_task = prompt.find("=== TASK TREE (PERSISTENT) ===");
    size_t p_turn = prompt.find("=== CURRENT TURN ===");
    ASSERT_NE(p_sys, std::string::npos);
    EXPECT_LT(p_sys, p_ctx);
    EXPECT_LT(p_ctx, p_task);
    EXPECT_LT(p_task, p_turn);
    EXPECT_NE(prompt.find("[lexer:1-2]"), std::string::npos);
    EXPECT_NE(prompt.find("return 42;"), std::string::npos);

    ASSERT_TRUE(ctx.drop_chunk(ref_id, &err));
    EXPECT_TRUE(ctx.loaded_refs().empty());
    // 不可删除不存在或非 Layer 2 的块
    EXPECT_FALSE(ctx.drop_chunk("TASK_TREE", &err));

    // Shell 执行
    int exit_code = -1;
    std::string cmd_out;
    ASSERT_TRUE(exec.exec_command("echo hello_sandbox", exit_code, cmd_out));
    EXPECT_EQ(exit_code, 0);
    EXPECT_NE(cmd_out.find("hello_sandbox"), std::string::npos);

    std::filesystem::remove_all(tmp_dir);
}

TEST(EditAgentTest, ConstrainedDecoderFsmFastForwardAndSpeculation) {
    const std::string orig_file =
        "int compute_sum(int a, int b) {\n"
        "    int result = a + b;\n"
        "    return result;\n"
        "}\n";

    const std::string expected_output =
        "<@@REPLACE><@@FILE>compiler.cpp</@@FILE><@@SEARCH>\n"
        "int compute_sum(int a, int b) {\n"
        "    int result = a + b;\n"
        "    return result;\n"
        "}\n"
        "</@@SEARCH><@@TO>\n"
        "int compute_sum(int a, int b) {\n"
        "    int result = a + b + 1;\n"
        "    return result;\n"
        "}\n"
        "</@@TO></@@REPLACE>\n";

    MockByteEditModel model(expected_output);
    // 在偏移 0 注入非法字符 'X' 偏好，验证 FSM Logit Mask 强制纠正为 '<'
    model.set_corrupt_at_offset(0, static_cast<int32_t>('X'));

    ConstrainedEditDecoder decoder(model);

    EditConstraintsContext cctx;
    cctx.workspace_files = {"compiler.cpp"};
    cctx.file_loader     = [&](const std::string& p, std::string& content) {
        if (p == "compiler.cpp") {
            content = orig_file;
            return true;
        }
        return false;
    };

    EditDecoderOptions opts;
    opts.max_new_tokens   = 512;
    opts.max_draft_tokens = 8;
    opts.enable_fsm       = true;
    opts.enable_fast_fwd  = true;
    opts.enable_spec_edit = true;

    std::string    out1;
    EditSpeedStats stats1;
    ASSERT_TRUE(decoder.generate_turn("PREFIX_FIXED_PROTOCOL\nTURN_1", cctx, opts, out1, stats1));
    EXPECT_EQ(out1, expected_output);
    EXPECT_GT(stats1.fast_forward_tokens, 0);
    EXPECT_GT(stats1.search_accepted_tokens, 0);
    EXPECT_GT(stats1.diff_accepted_tokens, 0);
    EXPECT_GT(stats1.decode_tok_s(), 0.0);
    EXPECT_GT(stats1.e2e_tok_s(), 0.0);

    // 验证第二轮跨轮次 KV 前缀复用
    model.reset_script("<@@DESC>done</@@DESC>");
    std::string    out2;
    EditSpeedStats stats2;
    ASSERT_TRUE(decoder.generate_turn("PREFIX_FIXED_PROTOCOL\nTURN_2", cctx, opts, out2, stats2));
    EXPECT_GT(stats2.prefix_reused_tokens, 15);
    EXPECT_LT(stats2.prefill_tokens, stats2.prompt_tokens);
}

} // namespace
