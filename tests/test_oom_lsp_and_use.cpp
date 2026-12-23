#include "llmoo/io/model_io.hpp"
#include "llmoo/llmoo.hpp"
#include "llmoo/oom/ast.hpp"
#include "llmoo/oom/compiler.hpp"
#include "llmoo/oom/lsp_session.hpp"
#include "llmoo/oom/typechecker.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string source_root() {
#ifdef LLMOO_SOURCE_DIR
    return std::string(LLMOO_SOURCE_DIR);
#else
    return ".";
#endif
}

std::string find_qwen_gguf_path() {
    std::vector<fs::path> cands = {
        fs::path(source_root()) / "models" / "qwen2.5-0.5b-instruct-q8_0.gguf",
        fs::path("models") / "qwen2.5-0.5b-instruct-q8_0.gguf",
        fs::path("/Users/suremoon/workspace/llmoo/models/qwen2.5-0.5b-instruct-q8_0.gguf"),
    };
    std::error_code ec;
    for (const auto& c : cands) {
        if (fs::is_regular_file(c, ec)) return c.string();
    }
    return "";
}

void assert_no_bad_completion_kinds(const json& items) {
    ASSERT_TRUE(items.is_array());
    for (const auto& it : items) {
        ASSERT_TRUE(it.contains("kind")) << it.dump();
        const int k = it["kind"].get<int>();
        EXPECT_NE(k, 8)  << "CompletionItemKind::Interface (8) leaked on: " << it.dump();
        EXPECT_NE(k, 13) << "CompletionItemKind::Enum (13) leaked on: " << it.dump();
    }
}

} // namespace

// ============================================================================
// 1. ALL 18 `arch/**/*.oom` Files -> 0 Errors AND 0 Warnings in OomLspSession
// ============================================================================

TEST(OomLspAndUseTest, AllEighteenArchOomFilesHaveZeroErrorsAndZeroWarnings) {
    const fs::path arch_root = fs::path(source_root()) / "arch";
    ASSERT_TRUE(fs::is_directory(arch_root)) << "Missing arch dir: " << arch_root;

    std::vector<fs::path> oom_files;
    for (const auto& ent : fs::recursive_directory_iterator(arch_root)) {
        if (ent.is_regular_file() && ent.path().extension() == ".oom") {
            oom_files.push_back(ent.path());
        }
    }
    std::sort(oom_files.begin(), oom_files.end());
    ASSERT_EQ(oom_files.size(), 18u) << "Expected all 18 arch/**/*.oom files";

    llmoo::oom::OomLspSession session;
    for (const auto& f : oom_files) {
        const std::string src = read_text_file(f);
        const std::string uri = "file://" + f.string();

        std::vector<std::string> notifs;
        (void)session.handle_message(json({
            {"jsonrpc", "2.0"},
            {"method",  "textDocument/didOpen"},
            {"params",  {{"textDocument", {{"uri", uri}, {"languageId", "oom"}, {"version", 1}, {"text", src}}}}},
        }).dump(), notifs);

        ASSERT_EQ(notifs.size(), 1u) << "File: " << f;
        json diag_notif = json::parse(notifs[0]);
        EXPECT_EQ(diag_notif["method"], "textDocument/publishDiagnostics");
        EXPECT_TRUE(diag_notif["params"]["diagnostics"].empty())
            << "Spurious diagnostic(s) on " << f.string() << ":\n"
            << diag_notif["params"]["diagnostics"].dump(2);

        auto direct = session.analyze_document(uri, src);
        EXPECT_TRUE(direct.ok) << "Failed analyze_document on " << f << "\n" << direct.formatted_diagnostics;
        EXPECT_TRUE(direct.diagnostics.empty())
            << "Non-empty diagnostics on " << f << ":\n" << direct.formatted_diagnostics;
    }
}

// ============================================================================
// 2. Fast Header-Only Inspection + @use(...) Auto-Synthesis & Auto-Removal
// ============================================================================

TEST(OomLspAndUseTest, FastHeaderInspectionAndUseExpansionOnLlama2CAndQwenGguf) {
    // 2a. Real stories260K.bin (llama2.c v0)
    const fs::path stories_path = fs::path(source_root()) / "web" / "assets" / "llama2c" / "stories260K.bin";
    ASSERT_TRUE(fs::is_regular_file(stories_path)) << "Missing: " << stories_path;

    {
        llmoo::io::ParsedModel meta;
        std::string err;
        auto t0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(llmoo::io::inspect_model_metadata_file(stories_path.string(), meta, &err)) << err;
        auto elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        EXPECT_LT(elapsed_ms, 50.0) << "Header inspection took " << elapsed_ms << " ms";
        EXPECT_EQ(meta.format, llmoo::io::ModelFileFormat::Llama2C);
        EXPECT_EQ(meta.cfg.arch, "llama2c");
        EXPECT_EQ(meta.cfg.get_int("n_layer"), 5);
        EXPECT_EQ(meta.cfg.get_int("n_embd"), 64);
        EXPECT_EQ(meta.cfg.get_int("n_vocab"), 512);
        EXPECT_FALSE(meta.tensors.empty());
        for (const auto& t : meta.tensors) {
            EXPECT_TRUE(t.bytes.empty()) << "Header-only inspect must leave tensor bytes empty: " << t.name;
        }
        EXPECT_EQ(meta.weight_shapes.size(), meta.tensors.size());
    }

    // Test all 3 natural @use(...) positions: (a) above fn arch, (b) standalone top-level, (c) inside fn arch
    const std::string fwd_tail =
        "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {\n"
        "    let mut x = tokens >> embedding(a.token_embd);\n"
        "    for l in 0..a.n_layer {\n"
        "        let b = a.blk[l];\n"
        "        let h = x >> rmsnorm(b.attn_norm);\n"
        "        let q = h >> linear(b.attn_q) >> rope_neox(n_head=a.n_head, head_dim=a.head_dim, interleaved=true);\n"
        "        let k = h >> linear(b.attn_k) >> rope_neox(n_head=a.n_head_kv, head_dim=a.head_dim, interleaved=true) >> cache_append(a.k_cache);\n"
        "        let v = h >> linear(b.attn_v) >> cache_append(a.v_cache);\n"
        "        x = q >> gqa_attention(k, v, n_head=a.n_head, n_head_kv=a.n_head_kv, head_dim=a.head_dim)\n"
        "              >> linear(b.attn_output) >> add(x);\n"
        "        let fh = x >> rmsnorm(b.ffn_norm);\n"
        "        x = (fh >> linear(b.ffn_up)) >> swiglu(fh >> linear(b.ffn_gate)) >> linear(b.ffn_down) >> add(x);\n"
        "    }\n"
        "    return x >> rmsnorm(a.output_norm) >> linear(a.token_embd);\n"
        "}\n";

    const std::vector<std::string> variants = {
        // (a) Above fn arch
        "@use(\"web/assets/llama2c/stories260K.bin\")\nfn arch(cfg: Config) -> Arch {}\n\n" + fwd_tail,
        // (b) Standalone top-level @use without fn arch stub
        "@use(\"web/assets/llama2c/stories260K.bin\")\n\n" + fwd_tail,
        // (c) Inside fn arch body (with optional semicolon)
        "fn arch(cfg: Config) -> Arch {\n    @use(\"web/assets/llama2c/stories260K.bin\");\n}\n\n" + fwd_tail,
    };

    for (size_t i = 0; i < variants.size(); ++i) {
        std::string rewritten, err;
        bool changed = false;
        ASSERT_TRUE(llmoo::oom::expand_oom_use_directives(
            variants[i], rewritten, &changed, &err, source_root()))
            << "Variant " << i << " failed: " << err;
        EXPECT_TRUE(changed);
        EXPECT_EQ(rewritten.find("@use"), std::string::npos) << "Variant " << i << " kept @use:\n" << rewritten;
        EXPECT_NE(rewritten.find("@arch(\"llama2c\")"), std::string::npos) << rewritten;
        EXPECT_NE(rewritten.find("layer blk[n_layer](\"blk.{l}.\")"), std::string::npos) << rewritten;

        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(rewritten, mod, pdiags)) << "Variant " << i << " parse failed:\n" << rewritten;
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_TRUE(tc.ok) << "Variant " << i << " typecheck failed:\n"
                           << llmoo::oom::format_oom_diagnostics_human(rewritten, tc.diagnostics);
        EXPECT_TRUE(tc.diagnostics.empty());
    }

    // 2b. compile_oom_file_to_ir rewrites temp .oom file on disk removing @use(...)!
    const fs::path tmp_dir = fs::temp_directory_path() / "llmoo_use_disk_rewrite_test";
    fs::create_directories(tmp_dir);
    const fs::path tmp_oom = tmp_dir / "llama2c_use.oom";
    {
        std::ofstream ofs(tmp_oom);
        ofs << "@use(\"" << stories_path.string() << "\")\n"
            << "fn arch(cfg: Config) -> Arch {}\n\n"
            << fwd_tail;
    }

    llmoo::ModelConfig cfg;
    cfg.arch = "llama2c";
    llmoo::ModelIR ir;
    std::string comp_err;
    ASSERT_TRUE(llmoo::oom::compile_oom_file_to_ir(tmp_oom.string(), cfg, {}, ir, &comp_err)) << comp_err;
    EXPECT_FALSE(ir.ops.empty());

    const std::string rewritten_on_disk = read_text_file(tmp_oom);
    EXPECT_EQ(rewritten_on_disk.find("@use"), std::string::npos) << rewritten_on_disk;
    EXPECT_NE(rewritten_on_disk.find("layer blk[n_layer](\"blk.{l}.\")"), std::string::npos) << rewritten_on_disk;
    EXPECT_NE(rewritten_on_disk.find("weight token_embd(\"token_embd.weight\")"), std::string::npos) << rewritten_on_disk;
    fs::remove_all(tmp_dir);

    // 2c. Real 645MB Qwen2.5-0.5B GGUF (if present on disk) -> verify < 50 ms header-only inspection & synthesis
    const std::string qwen_gguf = find_qwen_gguf_path();
    if (!qwen_gguf.empty()) {
        llmoo::io::ParsedModel qmeta;
        std::string qerr;
        auto t0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(llmoo::io::inspect_model_metadata_file(qwen_gguf, qmeta, &qerr)) << qerr;
        auto elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        EXPECT_LT(elapsed_ms, 50.0) << "645MB GGUF header-only inspection took " << elapsed_ms << " ms!";
        EXPECT_EQ(qmeta.format, llmoo::io::ModelFileFormat::GGUF);
        EXPECT_EQ(qmeta.cfg.arch, "qwen2");
        EXPECT_EQ(qmeta.cfg.get_int("n_layer"), 24);
        EXPECT_EQ(qmeta.cfg.get_int("n_embd"), 896);
        EXPECT_GT(qmeta.tensors.size(), 100u);
        for (const auto& t : qmeta.tensors) {
            EXPECT_TRUE(t.bytes.empty());
        }

        const std::string qsrc =
            "fn arch(cfg: Config) -> Arch {\n"
            "    @use(\"" + qwen_gguf + "\")\n"
            "}\n"
            "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_embd] {\n"
            "    return tokens >> embedding(a.token_embd) >> rmsnorm(a.output_norm);\n"
            "}\n";
        std::string qrewritten;
        bool qchanged = false;
        ASSERT_TRUE(llmoo::oom::expand_oom_use_directives(qsrc, qrewritten, &qchanged, &qerr)) << qerr;
        EXPECT_TRUE(qchanged);
        EXPECT_EQ(qrewritten.find("@use"), std::string::npos);
        EXPECT_NE(qrewritten.find("@arch(\"qwen2\")"), std::string::npos);
        EXPECT_NE(qrewritten.find("layer blk[n_layer](\"blk.{l}.\")"), std::string::npos);

        llmoo::oom::OomModule qmod;
        std::vector<llmoo::oom::Diagnostic> qdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(qrewritten, qmod, qdiags)) << qrewritten;
        auto qtc = llmoo::oom::typecheck_oom(qmod);
        EXPECT_TRUE(qtc.ok) << llmoo::oom::format_oom_diagnostics_human(qrewritten, qtc.diagnostics);
    }
}

TEST(OomLspAndUseTest, SyntheticSafetensorsAndLlmooNativeHeaderInspectOptionalLayerWeightsAndVfs) {
    // Build synthetic Safetensors with 3 layers where `extra_norm.weight` only exists in layer 1 (must become `optional`!)
    // plus custom `encoder.blocks.{l}.` group!
    llmoo::ModelConfig st_cfg;
    st_cfg.arch = "custom_enc";
    st_cfg.set("n_embd", 32);
    st_cfg.set("n_layer", 3);
    st_cfg.set("n_ff", 64);

    std::vector<llmoo::io::ExportTensorF32> st_tensors = {
        {"input_proj.weight", {16, 32}, std::vector<float>(16 * 32, 0.1f)},
        {"encoder.blocks.0.w1.weight", {32, 64}, std::vector<float>(32 * 64, 0.1f)},
        {"encoder.blocks.0.w2.weight", {64, 32}, std::vector<float>(64 * 32, 0.1f)},
        {"encoder.blocks.1.w1.weight", {32, 64}, std::vector<float>(32 * 64, 0.1f)},
        {"encoder.blocks.1.w2.weight", {64, 32}, std::vector<float>(64 * 32, 0.1f)},
        {"encoder.blocks.1.extra_norm.weight", {32}, std::vector<float>(32, 1.0f)},
        {"encoder.blocks.2.w1.weight", {32, 64}, std::vector<float>(32 * 64, 0.1f)},
        {"encoder.blocks.2.w2.weight", {64, 32}, std::vector<float>(64 * 32, 0.1f)},
        {"final_norm.weight", {32}, std::vector<float>(32, 1.0f)},
    };

    std::vector<uint8_t> st_bytes, nat_bytes;
    std::string err;
    ASSERT_TRUE(llmoo::io::save_model_memory(llmoo::io::ModelFileFormat::Safetensors, st_cfg, {}, st_tensors, st_bytes, &err)) << err;
    ASSERT_TRUE(llmoo::io::save_model_memory(llmoo::io::ModelFileFormat::LlmooNative, st_cfg, {}, st_tensors, nat_bytes, &err)) << err;

    // Inspect both in-memory buffers header-only
    for (const auto& [bytes, hint, expected_fmt] : std::vector<std::tuple<const std::vector<uint8_t>*, std::string, llmoo::io::ModelFileFormat>>{
             {&st_bytes,  "enc.safetensors", llmoo::io::ModelFileFormat::Safetensors},
             {&nat_bytes, "enc.llmoo",       llmoo::io::ModelFileFormat::LlmooNative},
         }) {
        llmoo::io::ParsedModel meta;
        ASSERT_TRUE(llmoo::io::inspect_model_metadata_memory(bytes->data(), bytes->size(), meta, &err, hint)) << err;
        EXPECT_EQ(meta.format, expected_fmt);
        EXPECT_EQ(meta.cfg.arch, "custom_enc");
        EXPECT_EQ(meta.tensors.size(), st_tensors.size());
        for (const auto& t : meta.tensors) {
            EXPECT_TRUE(t.bytes.empty());
        }

        const std::string arch_code = llmoo::oom::synthesize_arch_fn_from_model(meta);
        EXPECT_NE(arch_code.find("layer encoder_blocks[n_layer](\"encoder.blocks.{l}.\")"), std::string::npos) << arch_code;
        EXPECT_NE(arch_code.find("extra_norm(\"extra_norm.weight\"): f32[n_embd] optional;"), std::string::npos) << arch_code;

        const std::string full_src =
            "@use(\"models/" + hint + "\")\n"
            "fn arch(cfg: Config) -> Arch {}\n"
            "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, a.n_embd] {\n"
            "    let mut h = x >> linear(a.input_proj);\n"
            "    for l in 0..a.n_layer {\n"
            "        let b = a.encoder_blocks[l];\n"
            "        h = h >> linear(b.w1) >> relu() >> linear(b.w2) >> add(h);\n"
            "    }\n"
            "    return h >> rmsnorm(a.final_norm);\n"
            "}\n";

        // Expand via custom_reader (mirrors Browser VFS)
        std::string rewritten;
        bool changed = false;
        llmoo::oom::ModelHeaderReadFn vfs_reader = [&](const std::string& p, llmoo::io::ParsedModel& out, std::string* perr) -> bool {
            if (p.find(hint) != std::string::npos) {
                return llmoo::io::inspect_model_metadata_memory(bytes->data(), bytes->size(), out, perr, hint);
            }
            return false;
        };
        ASSERT_TRUE(llmoo::oom::expand_oom_use_directives(full_src, rewritten, &changed, &err, "", vfs_reader)) << err;
        EXPECT_TRUE(changed);
        EXPECT_EQ(rewritten.find("@use"), std::string::npos);

        llmoo::oom::OomModule mod;
        std::vector<llmoo::oom::Diagnostic> pdiags;
        ASSERT_TRUE(llmoo::oom::parse_oom(rewritten, mod, pdiags)) << rewritten;
        auto tc = llmoo::oom::typecheck_oom(mod);
        EXPECT_TRUE(tc.ok) << llmoo::oom::format_oom_diagnostics_human(rewritten, tc.diagnostics);
    }

    // Live virtual `@use(...)`, CodeAction, and custom RPC `oom/expandUse` in OomLspSession
    llmoo::oom::OomLspSession session;
    session.set_virtual_binary_file("models/demo_enc.llmoo", nat_bytes);

    const std::string live_doc =
        "@use(\"models/demo_enc.llmoo\")\n"
        "fn arch(cfg: Config) -> Arch {}\n"
        "fn forward(a: Arch, x: f32[B, 16]) -> f32[B, a.n_embd] {\n"
        "    let mut h = x >> linear(a.input_proj);\n"
        "    for l in 0..a.n_layer {\n"
        "        let b = a.encoder_blocks[l];\n"
        "        h = h >> linear(b.w1) >> relu() >> linear(b.w2) >> add(h);\n"
        "    }\n"
        "    return h >> rmsnorm(a.final_norm);\n"
        "}\n";

    std::vector<std::string> notifs;
    (void)session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///demo.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", live_doc}}}}}
    }).dump(), notifs);
    ASSERT_EQ(notifs.size(), 1u);
    json diag = json::parse(notifs[0]);
    EXPECT_TRUE(diag["params"]["diagnostics"].empty()) << diag.dump(2);

    // Live `b.` completion works before expanding @use! (line 6 col 26 is inside `b.w1`)
    auto b_comp_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 10}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///demo.oom"}}}, {"position", {{"line", 6}, {"character", 26}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(b_comp_opt.has_value());
    json b_comp = json::parse(*b_comp_opt)["result"];
    assert_no_bad_completion_kinds(b_comp);
    bool found_extra_norm = false;
    for (const auto& it : b_comp) {
        if (it["label"] == "extra_norm") found_extra_norm = true;
    }
    EXPECT_TRUE(found_extra_norm) << b_comp.dump(2);

    // CodeAction expands @use and removes @use
    auto ca_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 11}, {"method", "textDocument/codeAction"},
        {"params", {{"textDocument", {{"uri", "vfs:///demo.oom"}}},
                    {"range", {{"start", {{"line", 0}, {"character", 0}}}, {"end", {{"line", 0}, {"character", 10}}}}},
                    {"context", {{"diagnostics", json::array()}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(ca_opt.has_value());
    json ca_resp = json::parse(*ca_opt)["result"];
    ASSERT_EQ(ca_resp.size(), 1u);
    EXPECT_NE(ca_resp[0]["title"].get<std::string>().find("Expand @use"), std::string::npos);
    const std::string ca_new_text = ca_resp[0]["edit"]["changes"]["vfs:///demo.oom"][0]["newText"].get<std::string>();
    EXPECT_EQ(ca_new_text.find("@use"), std::string::npos);
    EXPECT_NE(ca_new_text.find("encoder_blocks"), std::string::npos);

    // Custom JSON-RPC `oom/expandUse`
    auto exp_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 12}, {"method", "oom/expandUse"},
        {"params", {{"textDocument", {{"uri", "vfs:///demo.oom"}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(exp_opt.has_value());
    json exp_resp = json::parse(*exp_opt)["result"];
    EXPECT_TRUE(exp_resp["ok"].get<bool>());
    EXPECT_TRUE(exp_resp["changed"].get<bool>());
    EXPECT_EQ(exp_resp["newText"].get<std::string>().find("@use"), std::string::npos);
    EXPECT_NE(exp_resp["newText"].get<std::string>().find("encoder_blocks"), std::string::npos);
}

// ============================================================================
// 3. Path Completion inside `@use("...")` & `import "..."` + Trigger Characters
// ============================================================================

TEST(OomLspAndUseTest, InitializeCapabilitiesAndPathCompletionForUseAndImport) {
    llmoo::oom::OomLspSession session;
    std::vector<std::string> notifs;

    // Check initialize triggerCharacters & codeActionProvider
    auto init_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "initialize"},
        {"params", {{"processId", nullptr}, {"rootUri", nullptr}, {"capabilities", json::object()}}}
    }).dump(), notifs);
    ASSERT_TRUE(init_opt.has_value());
    json caps = json::parse(*init_opt)["result"]["capabilities"];
    EXPECT_TRUE(caps["codeActionProvider"].get<bool>());
    auto triggers = caps["completionProvider"]["triggerCharacters"].get<std::vector<std::string>>();
    for (const std::string& ch : {".", ">", ":", "@", "(", "\"", "/"}) {
        EXPECT_NE(std::find(triggers.begin(), triggers.end(), ch), triggers.end()) << "Missing trigger: " << ch;
    }

    // Register VFS binary model & VFS .oom file
    session.set_virtual_binary_file("models/vfs_test.gguf", {'G', 'G', 'U', 'F', 3, 0, 0, 0});
    session.set_virtual_file("blocks/custom_blk.oom", "fn arch(cfg: Config) -> Arch {}\n");

    // 3a. `@use("` right at workspace root lists folders (e.g. `web/`, `models/`) & VFS model files
    const std::string use_root_uri = "file://" + (fs::path(source_root()) / "draft.oom").string();
    const std::string use_root_doc = "@use(\"\n";
    session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", use_root_uri}, {"languageId", "oom"}, {"version", 1}, {"text", use_root_doc}}}}}
    }).dump(), notifs);

    auto comp1 = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 2}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", use_root_uri}}}, {"position", {{"line", 0}, {"character", 6}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(comp1.has_value());
    json items1 = json::parse(*comp1)["result"];
    assert_no_bad_completion_kinds(items1);
    bool found_web_folder = false, found_vfs_gguf = false;
    for (const auto& it : items1) {
        if (it["label"] == "web/" && it["kind"] == 19 && it["data"]["oomTypeLabel"] == "Folder") {
            found_web_folder = true;
        }
        if (it["label"].get<std::string>().find("vfs_test.gguf") != std::string::npos &&
            it["kind"] == 17 && it["data"]["oomTypeLabel"] == "Model File") {
            found_vfs_gguf = true;
        }
    }
    EXPECT_TRUE(found_web_folder) << items1.dump(2);
    EXPECT_TRUE(found_vfs_gguf) << items1.dump(2);

    // 3b. `@use("web/assets/llama2c/` lists `stories260K.bin`
    const std::string use_sub_doc = "@use(\"web/assets/llama2c/\n";
    session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didChange"},
        {"params", {{"textDocument", {{"uri", use_root_uri}, {"version", 2}}},
                    {"contentChanges", {{{"text", use_sub_doc}}}}}}
    }).dump(), notifs);
    auto comp2 = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 3}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", use_root_uri}}}, {"position", {{"line", 0}, {"character", 25}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(comp2.has_value());
    json items2 = json::parse(*comp2)["result"];
    bool found_stories = false;
    for (const auto& it : items2) {
        if (it["label"] == "stories260K.bin" && it["kind"] == 17 && it["data"]["oomTypeLabel"] == "Model File") {
            found_stories = true;
        }
    }
    EXPECT_TRUE(found_stories) << items2.dump(2);

    // 3c. `import "blocks/` lists `.oom` files (`swiglu_ffn.oom` on disk + `custom_blk.oom` in VFS)
    const std::string imp_uri = "file://" + (fs::path(source_root()) / "arch" / "draft.oom").string();
    const std::string imp_doc = "import \"blocks/\n";
    session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", imp_uri}, {"languageId", "oom"}, {"version", 1}, {"text", imp_doc}}}}}
    }).dump(), notifs);
    auto comp3 = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 4}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", imp_uri}}}, {"position", {{"line", 0}, {"character", 15}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(comp3.has_value());
    json items3 = json::parse(*comp3)["result"];
    bool found_swiglu = false, found_custom_blk = false;
    for (const auto& it : items3) {
        if (it["label"] == "swiglu_ffn.oom") found_swiglu = true;
        if (it["label"] == "custom_blk.oom") found_custom_blk = true;
    }
    EXPECT_TRUE(found_swiglu) << items3.dump(2);
    EXPECT_TRUE(found_custom_blk) << items3.dump(2);
}

// ============================================================================
// 4. `init(` Completion with All 8 Initializers + 1-Line Descriptions & Execution
// ============================================================================

TEST(OomLspAndUseTest, InitCompletionReturnsAllEightInitializersAndBackendSupportsAllEight) {
    llmoo::oom::OomLspSession session;
    std::vector<std::string> notifs;

    const std::string doc =
        "fn arch(cfg: Config) -> Arch {\n"
        "    weight w(\"w.weight\"): f32[8, 8] init(\n"
        "}\n";

    session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///init_test.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", doc}}}}}
    }).dump(), notifs);

    // Cursor right after `init(` at line 1, col 41
    auto comp_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///init_test.oom"}}}, {"position", {{"line", 1}, {"character", 41}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(comp_opt.has_value());
    json items = json::parse(*comp_opt)["result"];
    assert_no_bad_completion_kinds(items);

    const std::set<std::string> expected = {
        "he_normal", "he_uniform", "xavier_uniform", "xavier_normal",
        "zeros", "ones", "normal", "uniform"
    };
    std::set<std::string> got;
    for (const auto& it : items) {
        const std::string lbl = it["label"].get<std::string>();
        got.insert(lbl);
        EXPECT_EQ(it["kind"].get<int>(), 12) << it.dump();
        EXPECT_EQ(it["labelDetails"]["description"], "Initializer") << it.dump();
        EXPECT_EQ(it["data"]["oomTypeLabel"], "Initializer") << it.dump();
        EXPECT_FALSE(it["detail"].get<std::string>().empty()) << it.dump();
        const std::string doc_s = it["documentation"].get<std::string>();
        EXPECT_FALSE(doc_s.empty()) << it.dump();
        EXPECT_EQ(doc_s.find('\n'), std::string::npos) << "Expected crisp 1-line description: " << doc_s;
    }
    EXPECT_EQ(got, expected);

    // Verify all 8 initializers parse, extract ParamSpec, and initialize cleanly on the active backend!
    const std::string all_inits_oom = R"oom(
@arch("all_inits")
fn arch(cfg: Config) -> Arch {
    weight w0("w0"): f32[8, 8] init(he_normal);
    weight w1("w1"): f32[8, 8] init(he_uniform);
    weight w2("w2"): f32[8, 8] init(xavier_uniform);
    weight w3("w3"): f32[8, 8] init(xavier_normal);
    weight w4("w4"): f32[8]    init(zeros);
    weight w5("w5"): f32[8]    init(ones);
    weight w6("w6"): f32[8, 8] init(normal);
    weight w7("w7"): f32[8, 8] init(uniform);
}
fn forward(a: Arch, x: f32[B, 8]) -> f32[B, 8] {
    let h = x >> linear(a.w0, a.w4) >> linear(a.w1) >> linear(a.w2) >> linear(a.w3);
    return h >> rmsnorm(a.w5) >> linear(a.w6) >> linear(a.w7);
}
)oom";

    std::vector<llmoo::ParamSpec> specs;
    std::string err;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(all_inits_oom, {}, specs, &err)) << err;
    ASSERT_EQ(specs.size(), 8u);
    EXPECT_EQ(specs[0].init, llmoo::InitType::HeNormal);
    EXPECT_EQ(specs[1].init, llmoo::InitType::HeUniform);
    EXPECT_EQ(specs[2].init, llmoo::InitType::XavierUniform);
    EXPECT_EQ(specs[3].init, llmoo::InitType::XavierNormal);
    EXPECT_EQ(specs[4].init, llmoo::InitType::Zeros);
    EXPECT_EQ(specs[5].init, llmoo::InitType::Ones);
    EXPECT_EQ(specs[6].init, llmoo::InitType::Normal);
    EXPECT_EQ(specs[7].init, llmoo::InitType::Uniform);

    const fs::path tmp_init_oom = fs::temp_directory_path() / "llmoo_all_inits_test.oom";
    {
        std::ofstream ofs(tmp_init_oom);
        ofs << all_inits_oom;
    }
    llmoo::Model model;
    llmoo::ModelConfig mcfg;
    mcfg.arch = "all_inits";
    ASSERT_TRUE(model.init_empty(mcfg, 42, tmp_init_oom.string()));
    std::vector<float> inp(8, 0.5f), out;
    ASSERT_TRUE(model.forward_batch(inp, 1, out));
    ASSERT_EQ(out.size(), 8u);
    for (float v : out) {
        EXPECT_TRUE(std::isfinite(v));
    }
    fs::remove(tmp_init_oom);
}

// ============================================================================
// 5. Dot Completion (`a.`, `b.`, `cfg.`), Concrete Domain Labels & Trailing-Dot AST Recovery
// ============================================================================

TEST(OomLspAndUseTest, DotCompletionConcreteDomainTypesAndTrailingDotAstRecovery) {
    llmoo::oom::OomLspSession session;
    std::vector<std::string> notifs;

    // Incomplete document with trailing dot `let h = x >> linear(b.)` inside `for` loop!
    const std::string incomplete_doc =
        "@arch(\"dot_recovery\")\n"
        "fn arch(cfg: Config) -> Arch {\n"
        "    let n_embd  = cfg.int(\"n_embd\", 64);\n"
        "    let n_layer = cfg.int(\"n_layer\", 4);\n"
        "    let n_vocab = cfg.int(\"n_vocab\", 512);\n"
        "    let d = cfg.\n"
        "    weight token_embd(\"token_embd.weight\"): q8_0[n_embd, n_vocab];\n"
        "    cache k_cache: Append<f16>[0, n_embd];\n"
        "    layer blk[n_layer](\"blk.{l}.\") {\n"
        "        weight attn_norm(\"attn_norm.weight\"): f32[n_embd];\n"
        "        weight attn_q(\"attn_q.weight\"): f32[n_embd, n_embd];\n"
        "    }\n"
        "}\n"
        "fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_embd] {\n"
        "    let mut x = tokens >> embedding(a.token_embd);\n"
        "    for l in 0..a.n_layer {\n"
        "        let b = a.blk[l];\n"
        "        let h = x >> linear(b.)\n"
        "        let y = a.\n"
        "    }\n"
        "    return x;\n"
        "}\n";

    session.handle_message(json({
        {"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
        {"params", {{"textDocument", {{"uri", "vfs:///dot.oom"}, {"languageId", "oom"}, {"version", 1}, {"text", incomplete_doc}}}}}
    }).dump(), notifs);

    // 5a. `b.` inside incomplete `let h = x >> linear(b.)` (line 17, col 30)
    auto b_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 1}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///dot.oom"}}}, {"position", {{"line", 17}, {"character", 30}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(b_opt.has_value());
    json b_items = json::parse(*b_opt)["result"];
    assert_no_bad_completion_kinds(b_items);
    bool saw_attn_q = false, saw_attn_norm = false;
    for (const auto& it : b_items) {
        if (it["label"] == "attn_q") {
            saw_attn_q = true;
            EXPECT_EQ(it["kind"].get<int>(), 5); // Field
            EXPECT_EQ(it["data"]["oomTypeLabel"], "2D Weight");
            EXPECT_EQ(it["labelDetails"]["description"], "2D Weight");
            EXPECT_NE(it["detail"].get<std::string>().find("2D Weight"), std::string::npos);
        }
        if (it["label"] == "attn_norm") {
            saw_attn_norm = true;
            EXPECT_EQ(it["data"]["oomTypeLabel"], "1D Weight");
        }
    }
    EXPECT_TRUE(saw_attn_q) << b_items.dump(2);
    EXPECT_TRUE(saw_attn_norm) << b_items.dump(2);

    // 5b. `a.` (line 18, col 18) -> Quant 2D Weight, KV Cache, LayerStack, int
    auto a_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 2}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///dot.oom"}}}, {"position", {{"line", 18}, {"character", 18}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(a_opt.has_value());
    json a_items = json::parse(*a_opt)["result"];
    assert_no_bad_completion_kinds(a_items);
    bool saw_quant_w = false, saw_kv = false, saw_layer = false, saw_int = false;
    for (const auto& it : a_items) {
        if (it["label"] == "token_embd") {
            saw_quant_w = true;
            EXPECT_EQ(it["data"]["oomTypeLabel"], "Quant 2D Weight");
        }
        if (it["label"] == "k_cache") {
            saw_kv = true;
            EXPECT_EQ(it["data"]["oomTypeLabel"], "KV Cache");
            EXPECT_NE(it["detail"].get<std::string>().find("KV Cache"), std::string::npos);
        }
        if (it["label"] == "blk") {
            saw_layer = true;
            EXPECT_EQ(it["data"]["oomTypeLabel"], "LayerStack");
            EXPECT_EQ(it["detail"], "LayerStack<blk>");
        }
        if (it["label"] == "n_embd") {
            saw_int = true;
            EXPECT_EQ(it["data"]["oomTypeLabel"], "int");
        }
    }
    EXPECT_TRUE(saw_quant_w) << a_items.dump(2);
    EXPECT_TRUE(saw_kv) << a_items.dump(2);
    EXPECT_TRUE(saw_layer) << a_items.dump(2);
    EXPECT_TRUE(saw_int) << a_items.dump(2);

    // 5c. `cfg.` (line 5, col 16)
    auto cfg_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 3}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///dot.oom"}}}, {"position", {{"line", 5}, {"character", 16}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(cfg_opt.has_value());
    json cfg_items = json::parse(*cfg_opt)["result"];
    assert_no_bad_completion_kinds(cfg_items);
    bool saw_cfg_int = false;
    for (const auto& it : cfg_items) {
        if (it["label"] == "int" && it["kind"] == 2) saw_cfg_int = true;
    }
    EXPECT_TRUE(saw_cfg_int) << cfg_items.dump(2);

    // 5d. General completion -> concrete tensor labels (`2D Token Tensor`, `3D Tensor`) & zero 8/13 kinds
    auto gen_opt = session.handle_message(json({
        {"jsonrpc", "2.0"}, {"id", 4}, {"method", "textDocument/completion"},
        {"params", {{"textDocument", {{"uri", "vfs:///dot.oom"}}}, {"position", {{"line", 20}, {"character", 11}}}}}
    }).dump(), notifs);
    ASSERT_TRUE(gen_opt.has_value());
    json gen_items = json::parse(*gen_opt)["result"];
    assert_no_bad_completion_kinds(gen_items);
    bool saw_tokens_2d = false, saw_x_3d = false;
    for (const auto& it : gen_items) {
        if (it["label"] == "tokens") {
            saw_tokens_2d = true;
            EXPECT_EQ(it["kind"].get<int>(), 6); // Variable
            EXPECT_EQ(it["data"]["oomTypeLabel"], "2D Token Tensor");
        }
        if (it["label"] == "x") {
            saw_x_3d = true;
            EXPECT_EQ(it["kind"].get<int>(), 6); // Variable
            EXPECT_EQ(it["data"]["oomTypeLabel"], "3D Tensor");
            EXPECT_NE(it["detail"].get<std::string>().find("3D Tensor"), std::string::npos);
        }
    }
    EXPECT_TRUE(saw_tokens_2d) << gen_items.dump(2);
    EXPECT_TRUE(saw_x_3d) << gen_items.dump(2);
}

// ============================================================================
// 6. `default_oom_skeleton()` Parses & Typechecks with 0 Diagnostics
// ============================================================================

TEST(OomLspAndUseTest, DefaultOomSkeletonIsValidZeroDiagnosticThreeFnTemplate) {
    const std::string skel = llmoo::oom::default_oom_skeleton("my_demo_net");
    EXPECT_NE(skel.find("@arch(\"my_demo_net\")"), std::string::npos);
    EXPECT_NE(skel.find("fn arch("), std::string::npos);
    EXPECT_NE(skel.find("fn forward("), std::string::npos);
    EXPECT_NE(skel.find("fn train("), std::string::npos);
    EXPECT_TRUE(llmoo::oom::oom_has_train_fn(skel));

    llmoo::oom::OomLspSession session;
    auto res = session.analyze_document("vfs:///my_demo_net.oom", skel);
    EXPECT_TRUE(res.ok) << res.formatted_diagnostics;
    EXPECT_TRUE(res.has_train_fn);
    EXPECT_TRUE(res.diagnostics.empty()) << res.formatted_diagnostics;

    llmoo::ModelIR ir;
    std::string err;
    ASSERT_TRUE(llmoo::oom::compile_oom_to_ir(skel, {}, {}, ir, &err)) << err;
    EXPECT_FALSE(ir.ops.empty());

    std::vector<llmoo::ParamSpec> params;
    ASSERT_TRUE(llmoo::oom::extract_oom_param_specs(skel, {}, params, &err)) << err;
    EXPECT_GE(params.size(), 4u);

    llmoo::oom::CompiledTrainSpec tspec;
    ASSERT_TRUE(llmoo::oom::extract_oom_train_spec(skel, {}, tspec, &err)) << err;
    EXPECT_TRUE(tspec.present);
}
