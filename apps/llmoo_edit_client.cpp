// FILE_PATH: apps/llmoo_edit_client.cpp
#include "llmoo/edit/constrained_decoder.hpp"
#include "llmoo/edit/context_manager.hpp"
#include "llmoo/edit/protocol.hpp"
#include "llmoo/edit/task_tree.hpp"
#include "llmoo/edit/workspace_executor.hpp"
#include "llmoo/model/model.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace llmoo;
using namespace llmoo::edit;

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <gguf_or_dir> [options]\n"
                 "Options:\n"
                 "  --workspace <dir>   Writable workspace directory (default: .)\n"
                 "  --max-ctx <N>       Model context size (default: 8192)\n"
                 "  --max-new <N>       Max new tokens per turn (default: 1024)\n"
                 "  --max-draft <N>     Max speculative draft tokens per verify step (default: 32)\n"
                 "  --prefill-chunk <N> Prefill chunk size (0 = single-pass, default: 0 on macOS / 256 on Linux)\n"
                 "  --temp <F>          Sampling temperature (0 = greedy, default: 0.6)\n"
                 "  --top-p <F>         Top-P nucleus sampling cutoff (default: 0.9)\n"
                 "  --top-k <N>         Top-K sampling cutoff (default: 40)\n"
                 "  --rep-penalty <F>   Repetition penalty over recent tokens (default: 1.15)\n"
                 "  --seed <N>          RNG seed (0 = random)\n"
                 "  --max-turns <N>     Max auto-advance turns (0 = unlimited, default: 0)\n"
                 "  --task <text>       Initial root task description\n"
                 "  --task-file <path>  JSON file to persist task tree\n"
                 "  --verify-cmd <cmd>  Shell command that must exit 0 before completion is allowed\n"
                 "  --auto-exec         Auto-execute <@@EXEC> without prompting (for bwrap sandbox)\n"
                 "  --no-fsm            Disable FSM / Trie logit masking\n"
                 "  --no-ff             Disable single-branch Fast-Forward\n"
                 "  --no-spec           Disable <@@SEARCH>/<@@TO> speculative decoding\n"
                 "  --mtp               Enable MTP speculative decoding (Qwen4 MLX)\n"
                 "  --drafts <K>        MTP draft count (0=auto[1..3], 1..8=fixed)\n",
                 prog);
}

void save_task_tree(const TaskTree& tree, const std::string& path) {
    if (path.empty()) return;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (ofs.is_open()) {
        ofs << tree.to_json().dump(2) << "\n";
    }
}

void load_task_tree(TaskTree& tree, const std::string& path) {
    if (path.empty() || !std::filesystem::exists(path)) return;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return;
    try {
        nlohmann::json j = nlohmann::json::parse(ifs);
        tree.from_json(j);
    } catch (...) {
        // 忽略损坏的历史文件，保留默认树
    }
}

std::string prompt_user_select(const EditBlock& sel) {
    std::cout << "\n================ USER SELECT ================\n";
    std::cout << sel.question << "\n";
    for (size_t i = 0; i < sel.options.size(); ++i) {
        std::cout << "  [" << (i + 1) << "] " << sel.options[i] << "\n";
    }
    std::cout << "  [0] Custom input\n";
    std::cout << "Choose option number (or type custom response): " << std::flush;

    std::string line;
    if (!std::getline(std::cin, line)) {
        return "User selected default option 1: " + sel.options[0];
    }
    try {
        int idx = std::stoi(line);
        if (idx >= 1 && static_cast<size_t>(idx) <= sel.options.size()) {
            return "User selected option [" + std::to_string(idx) + "]: " +
                   sel.options[static_cast<size_t>(idx - 1)];
        }
        if (idx == 0) {
            std::cout << "Enter custom detail: " << std::flush;
            std::string custom;
            if (std::getline(std::cin, custom)) {
                return "User custom input: " + custom;
            }
        }
    } catch (...) {
        if (!line.empty()) {
            return "User custom input: " + line;
        }
    }
    return "User selected option [1]: " + sel.options[0];
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string        model_path;
    std::string        workspace = ".";
    std::string        initial_task;
    std::string        task_file;
    std::string        verify_cmd;
#ifdef __APPLE__
    int                max_ctx   = 262144;
#else
    int                max_ctx   = 8192;
#endif
    int                max_turns = 0;
    bool               auto_exec = false;
    bool               use_mtp   = false;
    int                n_drafts  = 0;
    EditDecoderOptions dec_opts;
#ifdef __APPLE__
    dec_opts.prefill_chunk_size = 0;
    dec_opts.max_new_tokens     = 16384;
#else
    dec_opts.prefill_chunk_size = 256;
#endif
    dec_opts.temperature        = 0.6f;
    dec_opts.top_p              = 0.9f;
    dec_opts.top_k              = 40;
    dec_opts.repetition_penalty = 1.15f;
    dec_opts.repeat_last_n      = 64;
    dec_opts.top_p              = 0.9f;
    dec_opts.top_k              = 40;
    dec_opts.repetition_penalty = 1.15f;
    dec_opts.repeat_last_n      = 64;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (arg == "--model") {
            if (!next_val(model_path)) { print_usage(argv[0]); return 1; }
        } else if (arg == "--workspace") {
            if (!next_val(workspace)) { print_usage(argv[0]); return 1; }
        } else if (arg == "--max-ctx") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            max_ctx = std::stoi(v);
        } else if (arg == "--max-new") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.max_new_tokens = std::stoi(v);
        } else if (arg == "--max-draft") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.max_draft_tokens = std::stoi(v);
        } else if (arg == "--prefill-chunk") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.prefill_chunk_size = std::stoi(v);
        } else if (arg == "--temp") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.temperature = std::stof(v);
        } else if (arg == "--top-p") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.top_p = std::stof(v);
        } else if (arg == "--top-k") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.top_k = std::stoi(v);
        } else if (arg == "--rep-penalty") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.repetition_penalty = std::stof(v);
        } else if (arg == "--seed") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            dec_opts.seed = static_cast<uint32_t>(std::stoul(v));
        } else if (arg == "--max-turns") {
            std::string v;
            if (!next_val(v)) { print_usage(argv[0]); return 1; }
            max_turns = std::stoi(v);
        } else if (arg == "--task") {
            if (!next_val(initial_task)) { print_usage(argv[0]); return 1; }
        } else if (arg == "--task-file") {
            if (!next_val(task_file)) { print_usage(argv[0]); return 1; }
        } else if (arg == "--verify-cmd") {
            if (!next_val(verify_cmd)) { print_usage(argv[0]); return 1; }
        } else if (arg == "--auto-exec") {
            auto_exec = true;
        } else if (arg == "--no-fsm") {
            dec_opts.enable_fsm = false;
        } else if (arg == "--no-ff") {
            dec_opts.enable_fast_fwd = false;
        } else if (arg == "--no-spec") {
            dec_opts.enable_spec_edit = false;
        } else if (arg == "--mtp") {
            use_mtp = true;
        } else if (arg == "--drafts") {
            std::string v;
            if (!next_val(v)) return 1;
            n_drafts = std::stoi(v);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    WorkspaceExecutor executor(workspace);
    if (task_file.empty()) {
        task_file = (std::filesystem::path(executor.workspace_root()) / ".llmoo_tasks.json").string();
    }

    Model model;
    if (use_mtp) model.set_mtp_enabled(true, n_drafts);
    std::printf("[llmoo_edit_client] Loading model: %s (max_ctx=%d, mtp=%s)\n",
                model_path.c_str(), max_ctx, use_mtp ? "ON" : "OFF");
    if (!model.init(model_path.c_str(), max_ctx)) {
        std::fprintf(stderr, "[llmoo_edit_client] Failed to initialize model: %s\n", model_path.c_str());
        return 1;
    }
    dec_opts.max_ctx = max_ctx;
    std::printf("[llmoo_edit_client] Backend: %s | Workspace: %s | auto_exec=%s | fast_fill=%s\n",
                model.backend_name(), executor.workspace_root().c_str(),
                auto_exec ? "ON" : "OFF",
                (dec_opts.enable_fast_fwd || dec_opts.enable_spec_edit) ? "ON" : "OFF");

    auto build_workspace_summary = [&]() -> std::string {
        auto files = executor.list_files();
        if (files.empty()) return "(no files yet)\n";
        std::ostringstream oss;
        for (const auto& f : files) {
            if (f == ".llmoo_tasks.json" || f == "session.log" || f == "run.log" ||
                (f.size() >= 4 && f.ends_with(".log"))) continue;
            std::filesystem::path full = std::filesystem::path(executor.workspace_root()) / f;
            std::error_code ec;
            auto fsz = std::filesystem::file_size(full, ec);
            oss << "- " << f << " (" << (ec ? 0 : fsz) << " bytes";
            const bool is_text = (f.size() >= 4 && (f.ends_with(".cpp") || f.ends_with(".hpp") ||
                                                    f.ends_with(".txt") || f.ends_with(".md"))) ||
                                 (f.size() >= 3 && (f.ends_with(".cm") || f.ends_with(".sh"))) ||
                                 (f.size() >= 2 && (f.ends_with(".c") || f.ends_with(".h") || f.ends_with(".s")));
            if (is_text && !ec && fsz < 512 * 1024) {
                std::string content;
                if (executor.read_full_file(f, content)) {
                    size_t lines = 0;
                    for (char ch : content) if (ch == '\n') ++lines;
                    if (!content.empty() && content.back() != '\n') ++lines;
                    oss << ", " << lines << " lines";
                    auto secs = ContextManager::scan_sections(content);
                    if (!secs.empty()) {
                        oss << ", sections:";
                        for (const auto& s : secs) {
                            oss << " [" << s.name << ":" << s.start_line << "-" << s.end_line << "]";
                        }
                    }
                }
            }
            oss << ")\n";
        }
        return oss.str();
    };

    LlmooEditModelAdapter  adapter(model);
    ConstrainedEditDecoder decoder(adapter);
    ContextManager         context;
    TaskTree               task_tree;
    load_task_tree(task_tree, task_file);

    std::string turn_input;
    if (!initial_task.empty()) {
        task_tree.init_root("Root Goal", initial_task);
        save_task_tree(task_tree, task_file);
        turn_input = initial_task;
    } else {
        std::cout << "\nEnter initial task (or press Enter to resume task tree): " << std::flush;
        std::string line;
        if (!std::getline(std::cin, line)) return 0;
        if (!line.empty()) {
            task_tree.init_root("Root Goal", line);
            save_task_tree(task_tree, task_file);
            turn_input = line;
        } else if (auto leaf = task_tree.next_pending_leaf()) {
            turn_input = "Continue task [" + leaf->id + "] " + leaf->title + ": " + leaf->description;
        } else {
            turn_input = "Inspect workspace and await instructions.";
        }
    }

    // 会话级累计统计
    int    session_gen_tokens = 0;
    double session_prefill_ms = 0.0;
    double session_decode_ms  = 0.0;
    int    turn               = 0;
    bool   disallow_create_next = false;

    while (max_turns <= 0 || turn < max_turns) {
        ++turn;
        std::printf("\n==================== TURN %d ====================\n", turn);
        const size_t ctx_char_budget = static_cast<size_t>(std::max(1024, max_ctx - dec_opts.max_new_tokens)) * 2;
        size_t pruned = context.prune_for_budget(ctx_char_budget);
        if (pruned > 0) {
            std::printf("[Context] Auto-pruned %zu old chunk(s) to stay within max_ctx=%d\n", pruned, max_ctx);
        }
        std::string ws_summary = build_workspace_summary();
        std::string prompt = context.build_prompt(task_tree, turn_input, ws_summary);
        const std::string arch_name = model.config().arch.c_str();
        if (arch_name.rfind("qwen", 0) == 0) {
            prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        }

        EditConstraintsContext cctx;
        for (const auto& f : executor.list_files()) {
            if (f == ".llmoo_tasks.json" || f == "session.log" || f == "run.log" ||
                (f.size() >= 4 && f.ends_with(".log"))) continue;
            cctx.workspace_files.push_back(f);
        }
        cctx.loaded_refs     = context.loaded_refs();
        cctx.task_ids        = task_tree.all_ids();
        cctx.disallow_create = disallow_create_next;
        disallow_create_next = false;
        cctx.file_loader     = [&](const std::string& p, std::string& content) {
            return executor.read_full_file(p, content);
        };

        std::string    output;
        EditSpeedStats stats;
        bool ok = decoder.generate_turn(
            prompt, cctx, dec_opts, output, stats,
            [](const std::string& delta) {
                std::cout << delta << std::flush;
            });
        std::cout << "\n";
        if (!ok) {
            if (context.prune_for_budget(1024) > 0) {
                std::fprintf(stderr, "[llmoo_edit_client] Prompt exceeded max_ctx=%d on turn %d; pruned context and retrying.\n",
                             max_ctx, turn);
                turn_input = "Previous prompt exceeded context limit; old chunks were pruned. Continue concisely using <@@READ> on needed sections and <@@REPLACE>.";
                continue;
            }
            std::fprintf(stderr, "[llmoo_edit_client] Generation failed on turn %d\n", turn);
            break;
        }

        session_gen_tokens += stats.generated_tokens;
        session_prefill_ms += stats.prefill_ms;
        session_decode_ms  += stats.decode_ms;

        std::cout << stats.format_summary() << "\n";

        std::vector<EditBlock> blocks;
        std::string            parse_err;
        if (!Protocol::parse(output, blocks, &parse_err)) {
            std::cout << "[Protocol Error] " << parse_err << "\n";
            turn_input = "Previous output had a protocol error: " + parse_err +
                         ". Please re-emit valid paired <@@...> blocks.";
            continue;
        }

        std::ostringstream feedback;
        bool               had_select = false;
        std::string        select_reply;

        for (const auto& blk : blocks) {
            std::string err;
            switch (blk.type) {
                case BlockType::DESC:
                    break;
                case BlockType::READ: {
                    std::string ref;
                    if (context.read_file_chunk(executor.workspace_root(), blk.file,
                                                blk.line_start, blk.line_end, ref, &err)) {
                        feedback << "[READ OK] Loaded " << ref << "\n";
                    } else {
                        feedback << "[READ ERR] " << err << "\n";
                    }
                    break;
                }
                case BlockType::DROP: {
                    if (context.drop_chunk(blk.ref, &err)) {
                        feedback << "[DROP OK] Dropped " << blk.ref << "\n";
                    } else {
                        feedback << "[DROP ERR] " << err << "\n";
                    }
                    break;
                }
                case BlockType::CREATE: {
                    std::filesystem::path target_p = std::filesystem::path(executor.workspace_root()) / blk.file;
                    std::error_code ec_exist;
                    if (std::filesystem::exists(target_p, ec_exist) && !ec_exist &&
                        std::filesystem::file_size(target_p, ec_exist) > 0 && !ec_exist) {
                        std::string msg = blk.file + " 已存在，禁止重复使用 <@@CREATE> 覆盖；下一轮已临时禁用 <@@CREATE>，请直接用 <@@READ> 或 <@@REPLACE> / <@@REPLACE_ALL> 精准修改。";
                        std::cout << "[CREATE SKIPPED] " << msg << "\n";
                        feedback << "[CREATE ERR] " << msg << "\n";
                        disallow_create_next = true;
                        break;
                    }
                    if (executor.create_file(blk.file, blk.text, &err)) {
                        feedback << "[CREATE OK] Created " << blk.file << "\n";
                    } else {
                        feedback << "[CREATE ERR] " << err << "\n";
                    }
                    break;
                }
                case BlockType::REPLACE: {
                    bool search_blank = true;
                    for (unsigned char c : blk.search) {
                        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                            search_blank = false;
                            break;
                        }
                    }
                    if (search_blank) {
                        std::string msg = blk.file + " 替换失败，原因是 search 为空，已跳过本次替换；请先 <@@READ> 目标文件并填写非空的精确 <@@SEARCH> 原文片段重新生成。";
                        std::cout << "[REPLACE SKIPPED] " << msg << "\n";
                        feedback << "[REPLACE ERR] " << msg << "\n";
                        break;
                    }
                    if (executor.replace_in_file(blk.file, blk.search, blk.to, &err, blk.replace_all)) {
                        feedback << (blk.replace_all ? "[REPLACE_ALL OK] Updated " : "[REPLACE OK] Updated ")
                                 << blk.file << "\n";
                    } else {
                        std::cout << "[REPLACE SKIPPED] " << err << "\n";
                        feedback << "[REPLACE ERR] " << err << "\n";
                    }
                    break;
                }
                case BlockType::TASK: {
                    if (task_tree.apply(blk, &err)) {
                        save_task_tree(task_tree, task_file);
                        feedback << "[TASK OK] " << blk.task_op << " " << blk.task_id << "\n";
                    } else {
                        feedback << "[TASK ERR] " << err << "\n";
                    }
                    break;
                }
                case BlockType::EXEC: {
                    bool allow = auto_exec;
                    if (!allow) {
                        std::cout << "\n[EXEC CONFIRM] Run command: " << blk.text << "\nAllow? [y/N]: " << std::flush;
                        std::string ans;
                        if (std::getline(std::cin, ans) && (!ans.empty() && (ans[0] == 'y' || ans[0] == 'Y'))) {
                            allow = true;
                        }
                    }
                    if (allow) {
                        int         exit_code = 0;
                        std::string cmd_out;
                        executor.exec_command(blk.text, exit_code, cmd_out);
                        std::string ref = context.add_exec_chunk(blk.text, exit_code, cmd_out);
                        std::cout << "[EXEC] exit=" << exit_code << " (saved to " << ref << ")\n";
                        feedback << "[EXEC DONE] ref=" << ref << " exit_code=" << exit_code << "\n";
                    } else {
                        feedback << "[EXEC SKIPPED] User declined command: " << blk.text << "\n";
                    }
                    break;
                }
                case BlockType::SELECT: {
                    had_select   = true;
                    select_reply = prompt_user_select(blk);
                    break;
                }
            }
        }

        if (had_select) {
            turn_input = select_reply + "\n" + feedback.str();
        } else if (task_tree.all_done()) {
            if (!verify_cmd.empty()) {
                int         v_exit = 0;
                std::string v_out;
                executor.exec_command(verify_cmd, v_exit, v_out);
                std::string v_ref = context.add_exec_chunk(verify_cmd, v_exit, v_out);
                if (v_exit == 0) {
                    std::cout << "\n[VERIFY PASSED] Verification command succeeded (exit=0, ref="
                              << v_ref << ").\n";
                    break;
                }
                std::cout << "\n[VERIFY FAILED] exit=" << v_exit << " (ref=" << v_ref
                          << ") — bootstrap not complete yet, continuing...\n";
                task_tree.init_root("Pass bootstrap verification",
                                    initial_task.empty() ? "Fix verification failure and retry."
                                                         : initial_task);
                save_task_tree(task_tree, task_file);
                turn_input = feedback.str() +
                             "[VERIFY FAILED] exit_code=" + std::to_string(v_exit) +
                             " (output saved in " + v_ref + ").\n"
                             "You MUST NOT stop until the verification command succeeds with exit_code=0. "
                             "Inspect the failure, fix compiler.cpp / compiler.cm, and continue.";
                continue;
            }
            std::cout << "\n[All tasks completed!]\n";
            std::cout << "Enter next instruction (or empty line to exit): " << std::flush;
            std::string next_user;
            if (!std::getline(std::cin, next_user) || next_user.empty()) break;
            task_tree.init_root("Follow-up Goal", next_user);
            save_task_tree(task_tree, task_file);
            turn_input = next_user;
        } else if (auto next_leaf = task_tree.next_pending_leaf()) {
            turn_input = feedback.str() +
                         "Proceed with next task [" + next_leaf->id + "] " +
                         next_leaf->title + ": " + next_leaf->description;
        } else {
            turn_input = feedback.str().empty() ? "Continue." : feedback.str();
        }
    }

    const double sess_decode_tps = (session_decode_ms > 0.0)
                                       ? (static_cast<double>(session_gen_tokens) * 1000.0 / session_decode_ms)
                                       : 0.0;
    const double sess_e2e_tps    = ((session_prefill_ms + session_decode_ms) > 0.0)
                                       ? (static_cast<double>(session_gen_tokens) * 1000.0 /
                                          (session_prefill_ms + session_decode_ms))
                                       : 0.0;
    std::printf("\n[Session Summary] turns=%d | total_gen=%d tok | "
                "Decode-only: %.2f tok/s | E2E(+prefill): %.2f tok/s\n",
                turn, session_gen_tokens, sess_decode_tps, sess_e2e_tps);
    return 0;
}
