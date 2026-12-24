#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using json = nlohmann::json;

namespace {

class LspClient {
public:
    bool start(const std::string& bin_path) {
        int in_pipe[2], out_pipe[2];
        if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) return false;
        pid_ = fork();
        if (pid_ < 0) return false;
        if (pid_ == 0) {
            dup2(in_pipe[0], STDIN_FILENO);
            dup2(out_pipe[1], STDOUT_FILENO);
            close(in_pipe[0]);  close(in_pipe[1]);
            close(out_pipe[0]); close(out_pipe[1]);
            execl(bin_path.c_str(), bin_path.c_str(), nullptr);
            _exit(127);
        }
        close(in_pipe[0]);
        close(out_pipe[1]);
        to_srv_   = in_pipe[1];
        from_srv_ = fdopen(out_pipe[0], "rb");
        return from_srv_ != nullptr;
    }

    void send(const json& msg) {
        std::string body = msg.dump();
        std::string frame = "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        size_t written = 0;
        while (written < frame.size()) {
            ssize_t n = write(to_srv_, frame.data() + written, frame.size() - written);
            if (n <= 0) break;
            written += static_cast<size_t>(n);
        }
    }

    bool recv(json& out) {
        size_t len = 0;
        char line[512];
        while (fgets(line, sizeof(line), from_srv_)) {
            if (std::strcmp(line, "\r\n") == 0 || std::strcmp(line, "\n") == 0) break;
            if (std::strncmp(line, "Content-Length:", 15) == 0) {
                len = static_cast<size_t>(std::strtoull(line + 15, nullptr, 10));
            }
        }
        if (len == 0) return false;
        std::string body(len, '\0');
        if (fread(body.data(), 1, len, from_srv_) != len) return false;
        out = json::parse(body);
        return true;
    }

    void stop() {
        if (pid_ > 0) {
            send({{"jsonrpc", "2.0"}, {"id", 999}, {"method", "shutdown"}, {"params", nullptr}});
            json resp;
            (void)recv(resp);
            send({{"jsonrpc", "2.0"}, {"method", "exit"}, {"params", nullptr}});
            close(to_srv_);
            if (from_srv_) fclose(from_srv_);
            int status = 0;
            waitpid(pid_, &status, 0);
            pid_ = -1;
        }
    }

    ~LspClient() { stop(); }

private:
    pid_t pid_      = -1;
    int   to_srv_   = -1;
    FILE* from_srv_ = nullptr;
};

} // namespace

TEST(OomLspTest, InitializeDiagnosticsHoverInlayHintsCompletionAndDefinition) {
    ASSERT_TRUE(std::filesystem::exists(OOM_LSP_BIN_PATH)) << "Missing binary: " << OOM_LSP_BIN_PATH;

    LspClient cli;
    ASSERT_TRUE(cli.start(OOM_LSP_BIN_PATH));

    // 1. initialize
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "initialize"},
        {"params", {{"processId", nullptr}, {"rootUri", nullptr}, {"capabilities", json::object()}}}
    });
    json init_resp;
    ASSERT_TRUE(cli.recv(init_resp));
    EXPECT_EQ(init_resp["id"], 1);
    EXPECT_TRUE(init_resp["result"]["capabilities"]["hoverProvider"].get<bool>());
    EXPECT_TRUE(init_resp["result"]["capabilities"]["inlayHintProvider"].get<bool>());

    // 2. didOpen valid .oom document
    const std::string valid_doc =
        "@arch(\"demo\")\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let d = cfg.int(\"d\", 64);\n"
        "    let v = cfg.int(\"v\", 128);\n"
        "    weight emb(\"emb.weight\"): f32[d, v];\n"
        "    weight out(\"out.weight\"): f32[d, v];\n"
        "}\n"
        "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.v] {\n"
        "    let x = tokens >> embedding(a.emb);\n"
        "    return x >> linear(a.out);\n"
        "}\n";

    cli.send({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", valid_doc}}}}}
    });
    json diag_notif;
    ASSERT_TRUE(cli.recv(diag_notif));
    EXPECT_EQ(diag_notif["method"], "textDocument/publishDiagnostics");
    EXPECT_TRUE(diag_notif["params"]["diagnostics"].empty());

    // 3. hover on `x` (line 8, col 8) -> shows inferred tensor shape f32[B, L, d]
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 2}, {"method", "textDocument/hover"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}}}, {"position", {{"line", 8}, {"character", 8}}}}}
    });
    json hover_resp;
    ASSERT_TRUE(cli.recv(hover_resp));
    ASSERT_FALSE(hover_resp["result"].is_null());
    std::string hover_md = hover_resp["result"]["contents"]["value"].get<std::string>();
    EXPECT_NE(hover_md.find("f32[B, L, d]"), std::string::npos) << hover_md;

    // 4. inlayHint
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 3}, {"method", "textDocument/inlayHint"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}}},
                    {"range", {{"start", {{"line", 0}, {"character", 0}}}, {"end", {{"line", 20}, {"character", 0}}}}}}}
    });
    json ih_resp;
    ASSERT_TRUE(cli.recv(ih_resp));
    bool found_shape_hint = false;
    for (const auto& h : ih_resp["result"]) {
        if (h["label"].get<std::string>().find("f32[B, L, d]") != std::string::npos) {
            found_shape_hint = true;
        }
    }
    EXPECT_TRUE(found_shape_hint);

    // 5. completion after `a.` (line 8, col 34 is inside `a.emb`)
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 4}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}}}, {"position", {{"line", 8}, {"character", 34}}}}}
    });
    json comp_resp;
    ASSERT_TRUE(cli.recv(comp_resp));
    bool found_emb = false;
    for (const auto& it : comp_resp["result"]) {
        if (it["label"] == "emb") found_emb = true;
    }
    EXPECT_TRUE(found_emb);

    // 6. definition on `x` usage at line 9, col 11 -> jumps to line 8
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 5}, {"method", "textDocument/definition"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}}}, {"position", {{"line", 9}, {"character", 11}}}}}
    });
    json def_resp;
    ASSERT_TRUE(cli.recv(def_resp));
    ASSERT_FALSE(def_resp["result"].is_null());
    EXPECT_EQ(def_resp["result"]["range"]["start"]["line"], 8);

    // 7. documentSymbol
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 6}, {"method", "textDocument/documentSymbol"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}}}}}
    });
    json sym_resp;
    ASSERT_TRUE(cli.recv(sym_resp));
    ASSERT_EQ(sym_resp["result"].size(), 2u);
    EXPECT_EQ(sym_resp["result"][0]["name"], "arch");
    EXPECT_EQ(sym_resp["result"][1]["name"], "forward");

    // 8. didChange with a static shape mismatch -> produces diagnostic error!
    const std::string broken_doc =
        "fn arch(cfg: Config) -> Arch {\n"
        "    weight w(\"w\"): f32[16, 8];\n"
        "}\n"
        "fn forward(a: Arch, x: f32[B, 32]) -> f32[B, 8] {\n"
        "    return x >> linear(a.w);\n"
        "}\n";
    cli.send({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didChange"},
        {"params", {{"textDocument", {{"uri", "file:///demo.oom"}, {"version", 2}}},
                    {"contentChanges", {{{"text", broken_doc}}}}}}
    });
    json err_notif;
    ASSERT_TRUE(cli.recv(err_notif));
    ASSERT_FALSE(err_notif["params"]["diagnostics"].empty());
    std::string msg = err_notif["params"]["diagnostics"][0]["message"].get<std::string>();
    EXPECT_NE(msg.find("mismatch"), std::string::npos) << msg;

    // 9. Import resolution, >> completion, hover, and cross-file textDocument/definition
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "llmoo_oom_lsp_import_test";
    fs::create_directories(tmp_dir);
    const fs::path sub_file  = tmp_dir / "my_ffn.oom";
    const fs::path main_file = tmp_dir / "main.oom";
    {
        std::ofstream ofs(sub_file);
        ofs << "fn arch(cfg: Config) -> Arch {\n"
            << "    let d = cfg.int(\"d\", 64);\n"
            << "    weight w(\"w.weight\"): f32[d, d];\n"
            << "}\n"
            << "fn forward(a: Arch, x: f32[B, L, a.d]) -> f32[B, L, a.d] {\n"
            << "    return x >> linear(a.w) >> add(x);\n"
            << "}\n";
    }
    const std::string import_doc =
        "import \"my_ffn.oom\" as ffn_op\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let d = cfg.int(\"d\", 64);\n"
        "    let v = cfg.int(\"v\", 128);\n"
        "    block ffn: ffn_op mapping {\"w.weight\": \"blk.0.w.weight\"};\n"
        "    weight emb(\"emb.weight\"): f32[d, v];\n"
        "    weight out(\"out.weight\"): f32[d, v];\n"
        "}\n"
        "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.v] {\n"
        "    let x = tokens >> embedding(a.emb) >> a.ffn();\n"
        "    return x >> linear(a.out);\n"
        "}\n";
    const std::string main_uri = "file://" + main_file.string();
    cli.send({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", main_uri}, {"languageId", "oom"}, {"version", 1}, {"text", import_doc}}}}}
    });
    json imp_diag;
    ASSERT_TRUE(cli.recv(imp_diag));
    EXPECT_TRUE(imp_diag["params"]["diagnostics"].empty()) << imp_diag.dump();

    // Completion after `>> ` on line 9 col 42 should include `ffn_op` and `ffn`
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 7}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", main_uri}}}, {"position", {{"line", 9}, {"character", 42}}}}}
    });
    json imp_comp;
    ASSERT_TRUE(cli.recv(imp_comp));
    bool found_ffn_op = false, found_ffn = false;
    for (const auto& item : imp_comp["result"]) {
        if (item["label"] == "ffn_op") found_ffn_op = true;
        if (item["label"] == "ffn")    found_ffn = true;
    }
    EXPECT_TRUE(found_ffn_op);
    EXPECT_TRUE(found_ffn);

    // Go-to-definition on `"my_ffn.oom"` (line 0, col 10) jumps to sub_file URI
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 8}, {"method", "textDocument/definition"},
        {"params", {{"textDocument", {{"uri", main_uri}}}, {"position", {{"line", 0}, {"character", 10}}}}}
    });
    json imp_def;
    ASSERT_TRUE(cli.recv(imp_def));
    ASSERT_FALSE(imp_def["result"].is_null());
    EXPECT_NE(imp_def["result"]["uri"].get<std::string>().find("my_ffn.oom"), std::string::npos) << imp_def.dump();

    // Go-to-definition on `ffn_op` alias in `block ffn: ffn_op ...` (line 4, col 16) jumps to sub_file URI
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 9}, {"method", "textDocument/definition"},
        {"params", {{"textDocument", {{"uri", main_uri}}}, {"position", {{"line", 4}, {"character", 16}}}}}
    });
    json alias_def;
    ASSERT_TRUE(cli.recv(alias_def));
    ASSERT_FALSE(alias_def["result"].is_null());
    EXPECT_NE(alias_def["result"]["uri"].get<std::string>().find("my_ffn.oom"), std::string::npos) << alias_def.dump();

    // Go-to-definition on `a.ffn` (line 9, col 45) jumps to `block ffn` at line 4 in main.oom
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 10}, {"method", "textDocument/definition"},
        {"params", {{"textDocument", {{"uri", main_uri}}}, {"position", {{"line", 9}, {"character", 45}}}}}
    });
    json block_def;
    ASSERT_TRUE(cli.recv(block_def));
    ASSERT_FALSE(block_def["result"].is_null());
    EXPECT_EQ(block_def["result"]["uri"], main_uri) << block_def.dump();
    EXPECT_EQ(block_def["result"]["range"]["start"]["line"], 4) << block_def.dump();

    // Hover on `a.ffn` (line 9, col 45) shows expanded mapped weight key `blk.0.w.weight`
    cli.send({
        {"jsonrpc", "2.0"}, {"id", 11}, {"method", "textDocument/hover"},
        {"params", {{"textDocument", {{"uri", main_uri}}}, {"position", {{"line", 9}, {"character", 45}}}}}
    });
    json block_hover;
    ASSERT_TRUE(cli.recv(block_hover));
    ASSERT_FALSE(block_hover["result"].is_null());
    EXPECT_NE(block_hover["result"]["contents"]["value"].get<std::string>().find("blk.0.w.weight"),
              std::string::npos) << block_hover.dump();

    fs::remove_all(tmp_dir);
    cli.stop();
}
